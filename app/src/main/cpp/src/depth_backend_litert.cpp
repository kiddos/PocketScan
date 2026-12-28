#include "depth_inference_backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "pocketscan_log.h"

#define LOGI(...) POCKETSCAN_LOGI("PocketScanDepth", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanDepth", __VA_ARGS__)
#define LOGE(...) POCKETSCAN_LOGE("PocketScanDepth", __VA_ARGS__)

namespace pocketscan {

namespace {

bool GetPrimarySubgraph(LiteRtModel model, LiteRtSubgraph* out_subgraph) {
    if (model == nullptr || out_subgraph == nullptr) {
        return false;
    }
    *out_subgraph = nullptr;
    LiteRtParamIndex num_sigs = 0;
    if (LiteRtGetNumModelSignatures(model, &num_sigs) == kLiteRtStatusOk && num_sigs > 0) {
        LiteRtSignature sig = nullptr;
        if (LiteRtGetModelSignature(model, 0, &sig) == kLiteRtStatusOk && sig != nullptr) {
            LiteRtGetSignatureSubgraph(sig, out_subgraph);
        }
    }
    if (*out_subgraph == nullptr) {
        LiteRtParamIndex main_idx = 0;
        if (LiteRtGetMainModelSubgraphIndex(model, &main_idx) != kLiteRtStatusOk ||
            LiteRtGetModelSubgraph(model, main_idx, out_subgraph) != kLiteRtStatusOk ||
            *out_subgraph == nullptr) {
            return false;
        }
    }
    return true;
}

DepthTensorDesc MakeTensorDesc(LiteRtTensor tensor, const LiteRtRankedTensorType& type) {
    DepthTensorDesc desc;
    const char* name_c = nullptr;
    if (LiteRtGetTensorName(tensor, &name_c) == kLiteRtStatusOk && name_c != nullptr) {
        desc.name = name_c;
    }
    desc.is_float32 = (type.element_type == kLiteRtElementTypeFloat32);
    desc.dims.reserve(type.layout.rank);
    size_t total_elems = 1;
    for (uint32_t k = 0; k < type.layout.rank; ++k) {
        const int32_t d = type.layout.dimensions[k];
        desc.dims.push_back(d);
        total_elems *= static_cast<size_t>(std::max<int32_t>(1, d));
    }
    desc.byte_size = desc.is_float32 ? (total_elems * sizeof(float)) : 0;
    return desc;
}

class LiteRtDepthBackend final : public DepthInferenceBackend {
public:
    ~LiteRtDepthBackend() override {
        Shutdown();
    }

    bool Initialize(
        const std::vector<uint8_t>& model_buffer,
        const std::string& cache_dir,
        const std::string& model_token,
        const DepthEstimatorOptions& options,
        const DepthCandidateValidator& validate_candidate) override {
        Shutdown();

        cache_dir_ = cache_dir;
        model_token_ = model_token.empty() ? DepthEstimator::kDefaultModelToken : model_token;
        model_buffer_size_ = model_buffer.size();

        std::vector<LiteRtEnvOption> env_opts;
        if (!cache_dir_.empty()) {
            LiteRtEnvOption cache_opt{};
            cache_opt.tag = kLiteRtEnvOptionTagCompilerCacheDir;
            cache_opt.value.type = kLiteRtAnyTypeString;
            cache_opt.value.str_value = cache_dir_.c_str();
            env_opts.push_back(cache_opt);
        }

        if (LiteRtCreateEnvironment(
                static_cast<int>(env_opts.size()),
                env_opts.empty() ? nullptr : env_opts.data(),
                &litert_env_) != kLiteRtStatusOk ||
            litert_env_ == nullptr) {
            LOGE("LiteRtCreateEnvironment failed");
            Shutdown();
            return false;
        }

        if (LiteRtCreateModelFromBuffer(
                litert_env_,
                model_buffer.data(),
                model_buffer.size(),
                &litert_model_) != kLiteRtStatusOk ||
            litert_model_ == nullptr) {
            LOGE("LiteRtCreateModelFromBuffer failed (size=%zu)", model_buffer.size());
            Shutdown();
            return false;
        }

        std::string gpu_status = options.enable_gpu_delegate ? "not_tried" : "disabled";
        std::string cpu_status = "not_tried";

        auto finalize_backend = [&](DepthBackendDelegate chosen) {
            active_backend_ = chosen;
            int input_w = 0;
            int input_h = 0;
            if (!input_tensors_.empty() && input_tensors_[0].dims.size() == 4) {
                const int d1 = input_tensors_[0].dims[1];
                const int d2 = input_tensors_[0].dims[2];
                const int d3 = input_tensors_[0].dims[3];
                if (d3 == 3 && d1 > 3 && d2 > 3) {
                    input_h = d1;
                    input_w = d2;
                } else if (d1 == 3 && d2 > 3 && d3 > 3) {
                    input_h = d2;
                    input_w = d3;
                }
            }
            char summary_buf[512];
            std::snprintf(
                summary_buf,
                sizeof(summary_buf),
                "active=%s (model=%s, %dx%d, threads=%d | gpu=%s, cpu=%s)",
                DepthEstimator::GetBackendName(chosen),
                model_token_.c_str(),
                input_w,
                input_h,
                options.num_cpu_threads,
                gpu_status.c_str(),
                cpu_status.c_str());
            last_backend_summary_ = summary_buf;
            LOGI("DepthEstimator backend decision: %s", last_backend_summary_.c_str());
        };

        // Attempt 1A: LiteRT 2.5 GPU (FP16 + FP32 accumulation) with automatic CPU fallback
        if (options.enable_gpu_delegate && !options.simulate_gpu_delegate_failure) {
            if (TryInitLiteRtAccelerator(
                    static_cast<LiteRtHwAcceleratorSet>(kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorCpu),
                    DepthBackendDelegate::kLiteRtGpu,
                    "LiteRT_GPU_FP16_FP32ACC",
                    /*require_gpu_delegation=*/true,
                    kLiteRtDelegatePrecisionFp16WithFp32Accum,
                    options,
                    validate_candidate,
                    &gpu_status)) {
                finalize_backend(DepthBackendDelegate::kLiteRtGpu);
                return true;
            }
            // Attempt 1B: LiteRT 2.5 GPU (full FP32 compute) if FP16+FP32Accum failed or diverged
            std::string gpu_fp32_status;
            if (TryInitLiteRtAccelerator(
                    static_cast<LiteRtHwAcceleratorSet>(kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorCpu),
                    DepthBackendDelegate::kLiteRtGpu,
                    "LiteRT_GPU_FP32",
                    /*require_gpu_delegation=*/true,
                    kLiteRtDelegatePrecisionFp32,
                    options,
                    validate_candidate,
                    &gpu_fp32_status)) {
                gpu_status += "|fp32:" + gpu_fp32_status;
                finalize_backend(DepthBackendDelegate::kLiteRtGpu);
                return true;
            }
            gpu_status += "|fp32:" + gpu_fp32_status;
        }

        // Attempt 2: LiteRT 2.5 CPU (XNNPACK)
        if (TryInitLiteRtAccelerator(
                static_cast<LiteRtHwAcceleratorSet>(kLiteRtHwAcceleratorCpu),
                DepthBackendDelegate::kLiteRtCpu,
                "LiteRT_CPU",
                /*require_gpu_delegation=*/false,
                kLiteRtDelegatePrecisionDefault,
                options,
                validate_candidate,
                &cpu_status)) {
            finalize_backend(DepthBackendDelegate::kLiteRtCpu);
            return true;
        }

        Shutdown();
        return false;
    }

    void Shutdown() override {
        DestroyLiteRtCompiledState();
        if (litert_model_ != nullptr) {
            LiteRtDestroyModel(litert_model_);
            litert_model_ = nullptr;
        }
        if (litert_env_ != nullptr) {
            LiteRtDestroyEnvironment(litert_env_);
            litert_env_ = nullptr;
        }
        active_backend_ = DepthBackendDelegate::kNone;
        last_backend_summary_.clear();
        diagnostics_ = DepthDelegateDiagnostics{};
    }

    bool IsInitialized() const noexcept override {
        return litert_compiled_model_ != nullptr;
    }

    const std::vector<DepthTensorDesc>& GetInputTensors() const noexcept override {
        return input_tensors_;
    }

    const std::vector<DepthTensorDesc>& GetOutputTensors() const noexcept override {
        return output_tensors_;
    }

    bool WriteInput(int index, const void* data, size_t byte_size) override {
        if (index < 0 || static_cast<size_t>(index) >= litert_input_buffers_.size() ||
            data == nullptr || input_tensors_[static_cast<size_t>(index)].byte_size != byte_size) {
            return false;
        }
        void* host_in = nullptr;
        if (LiteRtLockTensorBuffer(
                litert_input_buffers_[static_cast<size_t>(index)],
                &host_in,
                kLiteRtTensorBufferLockModeWrite) != kLiteRtStatusOk ||
            host_in == nullptr) {
            LOGE("PredictDisparity: LiteRtLockTensorBuffer(in) failed");
            return false;
        }
        std::memcpy(host_in, data, byte_size);
        LiteRtUnlockTensorBuffer(litert_input_buffers_[static_cast<size_t>(index)]);
        return true;
    }

    bool Invoke() override {
        if (litert_compiled_model_ == nullptr) {
            return false;
        }
        const LiteRtStatus invoke_status = LiteRtRunCompiledModel(
            litert_compiled_model_,
            0,
            litert_input_buffers_.size(),
            litert_input_buffers_.data(),
            litert_output_buffers_.size(),
            litert_output_buffers_.data());
        if (invoke_status != kLiteRtStatusOk) {
            LOGE("LiteRtRunCompiledModel failed with status %d", static_cast<int>(invoke_status));
            return false;
        }
        return true;
    }

    bool ReadOutput(int index, void* dst, size_t byte_size) const override {
        if (index < 0 || static_cast<size_t>(index) >= litert_output_buffers_.size() ||
            dst == nullptr || output_tensors_[static_cast<size_t>(index)].byte_size != byte_size) {
            return false;
        }
        void* host_out = nullptr;
        if (LiteRtLockTensorBuffer(
                litert_output_buffers_[static_cast<size_t>(index)],
                &host_out,
                kLiteRtTensorBufferLockModeRead) != kLiteRtStatusOk ||
            host_out == nullptr) {
            return false;
        }
        std::memcpy(dst, host_out, byte_size);
        LiteRtUnlockTensorBuffer(litert_output_buffers_[static_cast<size_t>(index)]);
        return true;
    }

    bool ComputeCpuReferenceOutput(
        const float* input_data,
        size_t input_bytes,
        std::vector<float>& out_disparity) const override {
        if (litert_env_ == nullptr || litert_model_ == nullptr ||
            input_data == nullptr || input_bytes == 0 || output_tensors_.empty()) {
            return false;
        }

        LiteRtOptions opts = nullptr;
        if (LiteRtCreateOptions(&opts) != kLiteRtStatusOk || opts == nullptr) {
            return false;
        }
        LiteRtSetOptionsHardwareAccelerators(opts, kLiteRtHwAcceleratorCpu);

        LiteRtCompiledModel cpu_cm = nullptr;
        const LiteRtStatus st = LiteRtCreateCompiledModel(litert_env_, litert_model_, opts, &cpu_cm);
        LiteRtDestroyOptions(opts);
        if (st != kLiteRtStatusOk || cpu_cm == nullptr) {
            if (cpu_cm != nullptr) LiteRtDestroyCompiledModel(cpu_cm);
            return false;
        }

        LiteRtSubgraph subgraph = nullptr;
        if (!GetPrimarySubgraph(litert_model_, &subgraph)) {
            LiteRtDestroyCompiledModel(cpu_cm);
            return false;
        }

        LiteRtTensor in_t = nullptr;
        LiteRtTensor out_t = nullptr;
        LiteRtRankedTensorType in_type{};
        LiteRtRankedTensorType out_type{};
        LiteRtTensorBufferRequirements in_reqs = nullptr;
        LiteRtTensorBufferRequirements out_reqs = nullptr;
        LiteRtTensorBuffer in_buf = nullptr;
        LiteRtTensorBuffer out_buf = nullptr;

        bool ok = false;
        if (LiteRtGetSubgraphInput(subgraph, 0, &in_t) == kLiteRtStatusOk &&
            LiteRtGetSubgraphOutput(subgraph, 0, &out_t) == kLiteRtStatusOk &&
            LiteRtGetRankedTensorType(in_t, &in_type) == kLiteRtStatusOk &&
            LiteRtGetRankedTensorType(out_t, &out_type) == kLiteRtStatusOk &&
            LiteRtGetCompiledModelInputBufferRequirements(cpu_cm, 0, 0, &in_reqs) == kLiteRtStatusOk &&
            LiteRtGetCompiledModelOutputBufferRequirements(cpu_cm, 0, 0, &out_reqs) == kLiteRtStatusOk &&
            LiteRtCreateManagedTensorBufferFromRequirements(litert_env_, &in_type, in_reqs, &in_buf) == kLiteRtStatusOk &&
            LiteRtCreateManagedTensorBufferFromRequirements(litert_env_, &out_type, out_reqs, &out_buf) == kLiteRtStatusOk) {
            void* host_in = nullptr;
            if (LiteRtLockTensorBuffer(in_buf, &host_in, kLiteRtTensorBufferLockModeWrite) == kLiteRtStatusOk &&
                host_in != nullptr) {
                std::memcpy(host_in, input_data, input_bytes);
                LiteRtUnlockTensorBuffer(in_buf);
                if (LiteRtRunCompiledModel(cpu_cm, 0, 1, &in_buf, 1, &out_buf) == kLiteRtStatusOk) {
                    const size_t out_bytes = output_tensors_[0].byte_size;
                    const size_t out_pixels = out_bytes / sizeof(float);
                    void* host_out = nullptr;
                    if (LiteRtLockTensorBuffer(out_buf, &host_out, kLiteRtTensorBufferLockModeRead) == kLiteRtStatusOk &&
                        host_out != nullptr) {
                        out_disparity.resize(out_pixels);
                        std::memcpy(out_disparity.data(), host_out, out_bytes);
                        LiteRtUnlockTensorBuffer(out_buf);
                        ok = true;
                    }
                }
            }
        }

        if (in_buf != nullptr) LiteRtDestroyTensorBuffer(in_buf);
        if (out_buf != nullptr) LiteRtDestroyTensorBuffer(out_buf);
        LiteRtDestroyCompiledModel(cpu_cm);
        return ok;
    }

    DepthBackendDelegate GetActiveBackend() const noexcept override {
        return active_backend_;
    }

    const std::string& GetLastBackendSummary() const noexcept override {
        return last_backend_summary_;
    }

    const DepthDelegateDiagnostics& GetDelegateDiagnostics() const noexcept override {
        return diagnostics_;
    }

private:
    void DestroyLiteRtCompiledState() {
        for (LiteRtTensorBuffer buf : litert_input_buffers_) {
            if (buf != nullptr) {
                LiteRtDestroyTensorBuffer(buf);
            }
        }
        litert_input_buffers_.clear();
        for (LiteRtTensorBuffer buf : litert_output_buffers_) {
            if (buf != nullptr) {
                LiteRtDestroyTensorBuffer(buf);
            }
        }
        litert_output_buffers_.clear();
        input_tensors_.clear();
        output_tensors_.clear();
        if (litert_compiled_model_ != nullptr) {
            LiteRtDestroyCompiledModel(litert_compiled_model_);
            litert_compiled_model_ = nullptr;
        }
    }

    bool AllocateLiteRtBuffers() {
        if (litert_env_ == nullptr || litert_model_ == nullptr || litert_compiled_model_ == nullptr) {
            return false;
        }

        LiteRtSubgraph subgraph = nullptr;
        if (!GetPrimarySubgraph(litert_model_, &subgraph)) {
            return false;
        }

        LiteRtParamIndex num_inputs = 0;
        LiteRtParamIndex num_outputs = 0;
        if (LiteRtGetNumSubgraphInputs(subgraph, &num_inputs) != kLiteRtStatusOk ||
            LiteRtGetNumSubgraphOutputs(subgraph, &num_outputs) != kLiteRtStatusOk ||
            num_inputs < 1 || num_outputs < 1) {
            return false;
        }

        std::vector<LiteRtRankedTensorType> in_types(num_inputs);
        input_tensors_.clear();
        input_tensors_.reserve(num_inputs);
        for (LiteRtParamIndex i = 0; i < num_inputs; ++i) {
            LiteRtTensor t = nullptr;
            if (LiteRtGetSubgraphInput(subgraph, i, &t) != kLiteRtStatusOk ||
                LiteRtGetRankedTensorType(t, &in_types[i]) != kLiteRtStatusOk) {
                return false;
            }
            input_tensors_.push_back(MakeTensorDesc(t, in_types[i]));
        }

        std::vector<LiteRtRankedTensorType> out_types(num_outputs);
        output_tensors_.clear();
        output_tensors_.reserve(num_outputs);
        for (LiteRtParamIndex i = 0; i < num_outputs; ++i) {
            LiteRtTensor t = nullptr;
            if (LiteRtGetSubgraphOutput(subgraph, i, &t) != kLiteRtStatusOk ||
                LiteRtGetRankedTensorType(t, &out_types[i]) != kLiteRtStatusOk) {
                return false;
            }
            output_tensors_.push_back(MakeTensorDesc(t, out_types[i]));
        }

        litert_input_buffers_.assign(num_inputs, nullptr);
        for (LiteRtParamIndex i = 0; i < num_inputs; ++i) {
            LiteRtTensorBufferRequirements reqs = nullptr;
            if (LiteRtGetCompiledModelInputBufferRequirements(litert_compiled_model_, 0, i, &reqs) != kLiteRtStatusOk ||
                LiteRtCreateManagedTensorBufferFromRequirements(
                    litert_env_, &in_types[i], reqs, &litert_input_buffers_[i]) != kLiteRtStatusOk) {
                LOGE("LiteRT failed creating input tensor buffer #%zu", static_cast<size_t>(i));
                return false;
            }
        }

        litert_output_buffers_.assign(num_outputs, nullptr);
        for (LiteRtParamIndex i = 0; i < num_outputs; ++i) {
            LiteRtTensorBufferRequirements reqs = nullptr;
            if (LiteRtGetCompiledModelOutputBufferRequirements(litert_compiled_model_, 0, i, &reqs) != kLiteRtStatusOk ||
                LiteRtCreateManagedTensorBufferFromRequirements(
                    litert_env_, &out_types[i], reqs, &litert_output_buffers_[i]) != kLiteRtStatusOk) {
                LOGE("LiteRT failed creating output tensor buffer #%zu", static_cast<size_t>(i));
                return false;
            }
        }

        return true;
    }

    bool TryInitLiteRtAccelerator(
        LiteRtHwAcceleratorSet accel_set,
        DepthBackendDelegate candidate_backend,
        const char* label,
        bool require_gpu_delegation,
        LiteRtDelegatePrecision gpu_precision,
        const DepthEstimatorOptions& options,
        const DepthCandidateValidator& validate_candidate,
        std::string* out_status) {
        DestroyLiteRtCompiledState();

        LiteRtOptions comp_opts = nullptr;
        if (LiteRtCreateOptions(&comp_opts) != kLiteRtStatusOk || comp_opts == nullptr) {
            if (out_status) *out_status = "fail(opts)";
            return false;
        }
        LiteRtSetOptionsHardwareAccelerators(comp_opts, accel_set);

        if (require_gpu_delegation) {
            auto sanitize_toml_str = [](const std::string& s) -> std::string {
                std::string out;
                out.reserve(s.size());
                for (char c : s) {
                    if (c != '"' && c != '\n' && c != '\r') {
                        out.push_back(c);
                    }
                }
                return out;
            };
            std::string gpu_toml;
            gpu_toml += "enable_infinite_float_capping = true\n";
            gpu_toml += "hint_waiting_for_completion = true\n";
            gpu_toml += "precision = " + std::to_string(static_cast<int>(gpu_precision)) + "\n";
            if (!cache_dir_.empty()) {
                const std::string clean_dir = sanitize_toml_str(cache_dir_);
                const std::string clean_key = sanitize_toml_str(model_token_) +
                    "_v3_s" + std::to_string(model_buffer_size_) +
                    "_p" + std::to_string(static_cast<int>(gpu_precision));
                gpu_toml += "serialization_dir = \"" + clean_dir + "\"\n";
                gpu_toml += "model_cache_key = \"" + clean_key + "\"\n";
                gpu_toml += "serialize_program_cache = true\n";
            }
            diagnostics_.gpu_fp16_enabled =
                (gpu_precision == kLiteRtDelegatePrecisionFp16WithFp32Accum ||
                 gpu_precision == kLiteRtDelegatePrecisionFp16);
            diagnostics_.gpu_fast_single_answer = true;
            diagnostics_.gpu_min_latency = true;
            diagnostics_.gpu_serialization_enabled = !cache_dir_.empty();
            diagnostics_.gpu_model_token = model_token_;

            char* payload = strdup(gpu_toml.c_str());
            if (payload != nullptr) {
                LiteRtOpaqueOptions gpu_opaque = nullptr;
                if (LiteRtCreateOpaqueOptions("gpu_options", payload, std::free, &gpu_opaque) == kLiteRtStatusOk &&
                    gpu_opaque != nullptr) {
                    LiteRtAddOpaqueOptions(comp_opts, gpu_opaque);
                } else {
                    std::free(payload);
                }
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        const LiteRtStatus st = LiteRtCreateCompiledModel(
            litert_env_, litert_model_, comp_opts, &litert_compiled_model_);
        const auto t1 = std::chrono::steady_clock::now();
        LiteRtDestroyOptions(comp_opts);

        const float compile_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        if (st != kLiteRtStatusOk || litert_compiled_model_ == nullptr) {
            LOGW("LiteRtCreateCompiledModel(%s) failed: status=%d (%.1f ms)",
                 label, static_cast<int>(st), compile_ms);
            DestroyLiteRtCompiledState();
            if (out_status) *out_status = "fail(compile=" + std::to_string(static_cast<int>(st)) + ")";
            return false;
        }

        // Inspect exact delegation metrics so logcat shows how many ops actually ran on GPU vs CPU.
        int total_nodes = 0;
        int gpu_delegated_nodes = 0;
        int gpu_partitions = 0;
        bool non_cpu_full = false;
        LiteRtCompiledModelIsNonCpuFullyAccelerated(litert_compiled_model_, &non_cpu_full);

        LiteRtDelegationMetricsConst metrics = nullptr;
        std::string metrics_detail;
        if (LiteRtCompiledModelGetDelegationMetrics(litert_compiled_model_, &metrics) == kLiteRtStatusOk &&
            metrics != nullptr) {
            LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total_nodes);
            LiteRtParamIndex num_acc = 0;
            LiteRtGetNumDelegationMetricsAccelerators(metrics, &num_acc);
            for (LiteRtParamIndex i = 0; i < num_acc; ++i) {
                LiteRtAcceleratorDelegationMetricsConst acc = nullptr;
                if (LiteRtGetDelegationMetricsAccelerator(metrics, i, &acc) == kLiteRtStatusOk && acc != nullptr) {
                    const char* acc_name = "unknown";
                    int del_nodes = 0;
                    int parts = 0;
                    LiteRtHwAcceleratorSet hw_type = kLiteRtHwAcceleratorNone;
                    LiteRtGetAcceleratorDelegationMetricsName(acc, &acc_name);
                    LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(acc, &del_nodes);
                    LiteRtGetAcceleratorDelegationMetricsPartitionCount(acc, &parts);
                    LiteRtGetAcceleratorDelegationMetricsHardwareType(acc, &hw_type);
                    if (!metrics_detail.empty()) metrics_detail += ", ";
                    char b[128];
                    std::snprintf(b, sizeof(b), "%s=%d/%d(%dp)", acc_name ? acc_name : "?", del_nodes, total_nodes, parts);
                    metrics_detail += b;
                    if ((hw_type & kLiteRtHwAcceleratorGpu) != 0) {
                        gpu_delegated_nodes += del_nodes;
                        gpu_partitions += parts;
                    }
                }
            }
        }

        LOGI("LiteRtCreateCompiledModel(%s) compiled in %.1f ms | full_non_cpu=%d | metrics=[%s]",
             label, compile_ms, non_cpu_full ? 1 : 0, metrics_detail.c_str());

        if (require_gpu_delegation && gpu_delegated_nodes <= 0) {
            LOGW("LiteRT GPU delegated 0/%d nodes; falling back to CPU.", total_nodes);
            DestroyLiteRtCompiledState();
            if (out_status) *out_status = "fail(0_gpu_nodes)";
            return false;
        }

        if (!AllocateLiteRtBuffers()) {
            LOGW("AllocateLiteRtBuffers(%s) failed.", label);
            DestroyLiteRtCompiledState();
            if (out_status) *out_status = "fail(buffers)";
            return false;
        }

        const bool run_warmup = require_gpu_delegation && options.enable_delegate_warmup_guard;
        std::string reason;
        if (validate_candidate &&
            !validate_candidate(
                candidate_backend, label, run_warmup, options.max_delegate_warmup_ms, reason)) {
            DestroyLiteRtCompiledState();
            if (out_status) {
                *out_status = run_warmup
                    ? (reason + "[" + std::to_string(gpu_delegated_nodes) + "/" +
                       std::to_string(total_nodes) + "]")
                    : "fail(dims)";
            }
            return false;
        }

        if (run_warmup) {
            if (out_status) {
                *out_status = reason + "[" + std::to_string(gpu_delegated_nodes) + "/" +
                              std::to_string(total_nodes) + "," + std::to_string(gpu_partitions) + "p]";
            }
            return true;
        }

        if (out_status) {
            *out_status = metrics_detail.empty() ? "ok" : ("ok[" + metrics_detail + "]");
        }
        return true;
    }

    std::string cache_dir_;
    std::string model_token_ = DepthEstimator::kDefaultModelToken;
    std::string last_backend_summary_;
    size_t model_buffer_size_ = 0;

    LiteRtEnvironment litert_env_ = nullptr;
    LiteRtModel litert_model_ = nullptr;
    LiteRtCompiledModel litert_compiled_model_ = nullptr;
    std::vector<LiteRtTensorBuffer> litert_input_buffers_;
    std::vector<LiteRtTensorBuffer> litert_output_buffers_;
    std::vector<DepthTensorDesc> input_tensors_;
    std::vector<DepthTensorDesc> output_tensors_;

    DepthBackendDelegate active_backend_ = DepthBackendDelegate::kNone;
    DepthDelegateDiagnostics diagnostics_{};
};

}  // namespace

std::unique_ptr<DepthInferenceBackend> CreatePlatformDepthBackend() {
    return std::make_unique<LiteRtDepthBackend>();
}

}  // namespace pocketscan

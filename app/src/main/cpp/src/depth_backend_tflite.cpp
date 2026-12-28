#include "depth_inference_backend.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "pocketscan_log.h"
#include "tflite_host_stub.h"

#define LOGI(...) POCKETSCAN_LOGI("PocketScanDepth", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanDepth", __VA_ARGS__)
#define LOGE(...) POCKETSCAN_LOGE("PocketScanDepth", __VA_ARGS__)

namespace pocketscan {

namespace {

DepthTensorDesc MakeTensorDesc(const TfLiteTensor* tensor) {
    DepthTensorDesc desc;
    if (tensor == nullptr) {
        return desc;
    }
    const char* name_c = TfLiteTensorName(tensor);
    if (name_c != nullptr) {
        desc.name = name_c;
    }
    desc.is_float32 = (TfLiteTensorType(tensor) == kTfLiteFloat32);
    const int nd = TfLiteTensorNumDims(tensor);
    if (nd > 0) {
        desc.dims.reserve(static_cast<size_t>(nd));
        for (int i = 0; i < nd; ++i) {
            desc.dims.push_back(TfLiteTensorDim(tensor, i));
        }
    }
    desc.byte_size = TfLiteTensorByteSize(tensor);
    return desc;
}

class TfLiteDepthBackend final : public DepthInferenceBackend {
public:
    ~TfLiteDepthBackend() override {
        Shutdown();
    }

    bool Initialize(
        const std::vector<uint8_t>& model_buffer,
        const std::string& cache_dir,
        const std::string& model_token,
        const DepthEstimatorOptions& options,
        const DepthCandidateValidator& validate_candidate) override {
        Shutdown();

        model_buffer_ = &model_buffer;
        cache_dir_ = cache_dir;
        model_token_ = model_token.empty() ? DepthEstimator::kDefaultModelToken : model_token;

        std::string gpu_status = options.enable_gpu_delegate ? "not_tried" : "disabled";
        std::string nnapi_status = options.enable_nnapi_fallback ? "not_tried" : "disabled";
        std::string xnnpack_status = options.enable_xnnpack_fallback ? "not_tried" : "disabled";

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
                "active=%s (model=%s, %dx%d, threads=%d | gpu=%s, nnapi=%s, xnnpack=%s)",
                DepthEstimator::GetBackendName(chosen),
                model_token_.c_str(),
                input_w,
                input_h,
                options.num_cpu_threads,
                gpu_status.c_str(),
                nnapi_status.c_str(),
                xnnpack_status.c_str());
            last_backend_summary_ = summary_buf;
            LOGI("DepthEstimator backend decision: %s", last_backend_summary_.c_str());
        };

        // Attempt 1: GPU Delegate V2 (FP16 + kernel serialization cache)
        if (options.enable_gpu_delegate) {
            if (ResetModel() &&
                TryInitWithGpuDelegate(cache_dir_, options, validate_candidate, &gpu_status)) {
                finalize_backend(DepthBackendDelegate::kGpuDelegateV2Fp16);
                model_buffer_ = nullptr;
                return true;
            }
        }

        // Attempt 2: NNAPI Hardware Accelerator (Tensor NPU / GPU)
        if (options.enable_nnapi_fallback) {
            if (ResetModel() &&
                TryInitWithNnapiDelegate(options, validate_candidate, &nnapi_status)) {
                finalize_backend(DepthBackendDelegate::kNnapi);
                model_buffer_ = nullptr;
                return true;
            }
        }

        // Attempt 3: XNNPACK Multi-Threaded CPU Delegate
        if (options.enable_xnnpack_fallback) {
            if (ResetModel() &&
                TryInitWithXnnpackDelegate(options, validate_candidate, &xnnpack_status)) {
                finalize_backend(DepthBackendDelegate::kXnnpackCpu);
                model_buffer_ = nullptr;
                return true;
            }
        }

        // Attempt 4: Default Multi-Threaded CPU Interpreter
        if (ResetModel() && TryInitWithDefaultCpu(options, validate_candidate)) {
            finalize_backend(DepthBackendDelegate::kDefaultCpu);
            model_buffer_ = nullptr;
            return true;
        }

        Shutdown();
        return false;
    }

    void Shutdown() override {
        DestroyInterpreterAndDelegates();
        if (model_ != nullptr) {
            TfLiteModelDelete(model_);
            model_ = nullptr;
        }
        model_buffer_ = nullptr;
        active_backend_ = DepthBackendDelegate::kNone;
        last_backend_summary_.clear();
        diagnostics_ = DepthDelegateDiagnostics{};
    }

    bool IsInitialized() const noexcept override {
        return interpreter_ != nullptr;
    }

    const std::vector<DepthTensorDesc>& GetInputTensors() const noexcept override {
        return input_tensors_;
    }

    const std::vector<DepthTensorDesc>& GetOutputTensors() const noexcept override {
        return output_tensors_;
    }

    bool WriteInput(int index, const void* data, size_t byte_size) override {
        if (interpreter_ == nullptr || data == nullptr) {
            return false;
        }
        TfLiteTensor* input_tensor = TfLiteInterpreterGetInputTensor(interpreter_, index);
        if (input_tensor == nullptr || TfLiteTensorByteSize(input_tensor) != byte_size) {
            return false;
        }
        if (TfLiteTensorCopyFromBuffer(input_tensor, data, byte_size) != kTfLiteOk) {
            LOGE("PredictDisparity: TfLiteTensorCopyFromBuffer failed");
            return false;
        }
        return true;
    }

    bool Invoke() override {
        if (interpreter_ == nullptr) {
            return false;
        }
        const TfLiteStatus invoke_status = TfLiteInterpreterInvoke(interpreter_);
        if (invoke_status != kTfLiteOk) {
            LOGE("TfLiteInterpreterInvoke failed with status %d", static_cast<int>(invoke_status));
            return false;
        }
        return true;
    }

    bool ReadOutput(int index, void* dst, size_t byte_size) const override {
        if (interpreter_ == nullptr || dst == nullptr) {
            return false;
        }
        const TfLiteTensor* output_tensor = TfLiteInterpreterGetOutputTensor(interpreter_, index);
        if (output_tensor == nullptr || TfLiteTensorByteSize(output_tensor) != byte_size) {
            return false;
        }
        if (TfLiteTensorCopyToBuffer(output_tensor, dst, byte_size) != kTfLiteOk) {
            LOGE("PredictDisparity: TfLiteTensorCopyToBuffer failed");
            return false;
        }
        return true;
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
    void DestroyInterpreterAndDelegates() {
        input_tensors_.clear();
        output_tensors_.clear();
        if (interpreter_ != nullptr) {
            TfLiteInterpreterDelete(interpreter_);
            interpreter_ = nullptr;
        }
        if (gpu_delegate_ != nullptr) {
            TfLiteGpuDelegateV2Delete(gpu_delegate_);
            gpu_delegate_ = nullptr;
        }
        if (nnapi_delegate_ != nullptr) {
            TfLiteNnapiDelegateDelete(nnapi_delegate_);
            nnapi_delegate_ = nullptr;
        }
        if (xnnpack_delegate_ != nullptr) {
            TfLiteXNNPackDelegateDelete(xnnpack_delegate_);
            xnnpack_delegate_ = nullptr;
        }
    }

    bool ResetModel() {
        DestroyInterpreterAndDelegates();
        if (model_ != nullptr) {
            TfLiteModelDelete(model_);
            model_ = nullptr;
        }
        if (model_buffer_ == nullptr || model_buffer_->empty()) {
            return false;
        }
        model_ = TfLiteModelCreate(model_buffer_->data(), model_buffer_->size());
        if (model_ == nullptr) {
            LOGE("TfLiteModelCreate failed (buffer size=%zu)", model_buffer_->size());
            return false;
        }
        return true;
    }

    bool CacheTensorDescs() {
        if (interpreter_ == nullptr) {
            return false;
        }
        const int in_count = TfLiteInterpreterGetInputTensorCount(interpreter_);
        const int out_count = TfLiteInterpreterGetOutputTensorCount(interpreter_);
        if (in_count < 1 || out_count < 1) {
            return false;
        }
        input_tensors_.clear();
        input_tensors_.reserve(static_cast<size_t>(in_count));
        for (int i = 0; i < in_count; ++i) {
            input_tensors_.push_back(MakeTensorDesc(TfLiteInterpreterGetInputTensor(interpreter_, i)));
        }
        output_tensors_.clear();
        output_tensors_.reserve(static_cast<size_t>(out_count));
        for (int i = 0; i < out_count; ++i) {
            output_tensors_.push_back(MakeTensorDesc(TfLiteInterpreterGetOutputTensor(interpreter_, i)));
        }
        return true;
    }

    bool TryInitWithGpuDelegate(
        const std::string& cache_dir,
        const DepthEstimatorOptions& options,
        const DepthCandidateValidator& validate_candidate,
        std::string* out_status) {
        if (options.simulate_gpu_delegate_failure) {
            LOGW("Simulating GPU delegate failure; falling back.");
            if (out_status) *out_status = "simulated_fail";
            return false;
        }

        if (options.skip_vit_gpu_nnapi &&
            (model_token_.find("depth_anything") != std::string::npos ||
             model_token_.find("distill_any_depth") != std::string::npos)) {
            LOGI("DINOv2 ViT depth model detected: skipping GPU delegate (skip_vit_gpu_nnapi=1).");
            if (out_status) *out_status = "skipped(vit)";
            return false;
        }

        bool alloc_failed = false;
        auto attempt_init = [&](bool enable_serialization) -> bool {
            TfLiteGpuDelegateOptionsV2 gpu_opts = TfLiteGpuDelegateOptionsV2Default();
            gpu_opts.is_precision_loss_allowed = 1;  // FP16 precision
            gpu_opts.inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER;
            gpu_opts.inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY;
            gpu_opts.inference_priority2 = TFLITE_GPU_INFERENCE_PRIORITY_AUTO;
            gpu_opts.inference_priority3 = TFLITE_GPU_INFERENCE_PRIORITY_AUTO;
            gpu_opts.experimental_flags = TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT;
            gpu_opts.max_delegated_partitions = 4;

            if (enable_serialization && !cache_dir.empty()) {
                gpu_opts.experimental_flags |= TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_SERIALIZATION;
                gpu_opts.serialization_dir = cache_dir_.c_str();
                gpu_opts.model_token = model_token_.c_str();
            }

            diagnostics_.gpu_fp16_enabled = (gpu_opts.is_precision_loss_allowed != 0);
            diagnostics_.gpu_fast_single_answer =
                (gpu_opts.inference_preference == TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER);
            diagnostics_.gpu_min_latency =
                (gpu_opts.inference_priority1 == TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY);
            diagnostics_.gpu_serialization_enabled =
                (gpu_opts.experimental_flags & TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_SERIALIZATION) != 0;
            diagnostics_.gpu_model_token = gpu_opts.model_token ? gpu_opts.model_token : "";

            gpu_delegate_ = TfLiteGpuDelegateV2Create(&gpu_opts);
            if (gpu_delegate_ == nullptr) {
                LOGW("TfLiteGpuDelegateV2Create returned nullptr");
                return false;
            }

            TfLiteInterpreterOptions* interp_opts = TfLiteInterpreterOptionsCreate();
            const int num_threads = std::max(1, options.num_cpu_threads);
            TfLiteInterpreterOptionsSetNumThreads(interp_opts, num_threads);
            TfLiteInterpreterOptionsAddDelegate(interp_opts, gpu_delegate_);

            interpreter_ = TfLiteInterpreterCreate(model_, interp_opts);
            TfLiteInterpreterOptionsDelete(interp_opts);

            if (interpreter_ == nullptr) {
                LOGW("TfLiteInterpreterCreate returned nullptr with GPU delegate");
                DestroyInterpreterAndDelegates();
                return false;
            }

            const TfLiteStatus alloc_status = TfLiteInterpreterAllocateTensors(interpreter_);
            if (alloc_status != kTfLiteOk) {
                LOGW("TfLiteInterpreterAllocateTensors failed with GPU delegate (status=%d)",
                     static_cast<int>(alloc_status));
                alloc_failed = true;
                DestroyInterpreterAndDelegates();
                return false;
            }

            if (!CacheTensorDescs()) {
                LOGW("CacheTensorDescs failed with GPU delegate");
                DestroyInterpreterAndDelegates();
                return false;
            }

            std::string dummy_reason;
            if (validate_candidate &&
                !validate_candidate(
                    DepthBackendDelegate::kGpuDelegateV2Fp16,
                    "GPU_Delegate_V2_FP16",
                    /*run_warmup=*/false,
                    options.max_delegate_warmup_ms,
                    dummy_reason)) {
                LOGW("Tensor layout validation failed with GPU delegate");
                DestroyInterpreterAndDelegates();
                return false;
            }

            return true;
        };

        bool gpu_ready = false;
        if (!cache_dir.empty()) {
            if (attempt_init(true)) {
                gpu_ready = true;
            } else {
                ResetModel();
                LOGW("GPU delegate with serialization cache failed; retrying without serialization...");
            }
        }

        if (!gpu_ready && attempt_init(false)) {
            LOGI("GPU delegate initialized without serialization.");
            gpu_ready = true;
        }

        if (!gpu_ready) {
            LOGW("GPU Delegate tensor allocation failed; falling back.");
            if (out_status) *out_status = alloc_failed ? "fail(alloc)" : "fail(init)";
            return false;
        }

        if (options.enable_delegate_warmup_guard) {
            std::string reason;
            if (validate_candidate &&
                !validate_candidate(
                    DepthBackendDelegate::kGpuDelegateV2Fp16,
                    "GPU_Delegate_V2_FP16",
                    /*run_warmup=*/true,
                    options.max_delegate_warmup_ms,
                    reason)) {
                if (out_status) *out_status = reason;
                ResetModel();
                return false;
            }
            if (out_status) *out_status = reason;
        } else {
            if (out_status) *out_status = "ok(no_warmup)";
        }
        return true;
    }

    bool TryInitWithNnapiDelegate(
        const DepthEstimatorOptions& options,
        const DepthCandidateValidator& validate_candidate,
        std::string* out_status) {
        if (options.simulate_nnapi_delegate_failure) {
            LOGW("Simulating NNAPI delegate failure; falling back.");
            if (out_status) *out_status = "simulated_fail";
            return false;
        }

        if (options.skip_vit_gpu_nnapi &&
            (model_token_.find("depth_anything") != std::string::npos ||
             model_token_.find("distill_any_depth") != std::string::npos)) {
            LOGI("DINOv2 ViT depth model detected: skipping NNAPI delegate (skip_vit_gpu_nnapi=1).");
            if (out_status) *out_status = "skipped(vit)";
            return false;
        }

        TfLiteNnapiDelegateOptions nnapi_opts = TfLiteNnapiDelegateOptionsDefault();
        nnapi_opts.execution_preference = TfLiteNnapiDelegateOptions::kFastSingleAnswer;
        nnapi_opts.allow_fp16 = 1;
        nnapi_opts.disallow_nnapi_cpu = 1;
        nnapi_opts.max_number_delegated_partitions = 3;

        nnapi_delegate_ = TfLiteNnapiDelegateCreate(&nnapi_opts);
        if (nnapi_delegate_ == nullptr) {
            LOGW("TfLiteNnapiDelegateCreate returned nullptr; falling back.");
            if (out_status) *out_status = "fail(create)";
            return false;
        }

        TfLiteInterpreterOptions* interp_opts = TfLiteInterpreterOptionsCreate();
        const int num_threads = std::max(1, options.num_cpu_threads);
        TfLiteInterpreterOptionsSetNumThreads(interp_opts, num_threads);
        TfLiteInterpreterOptionsAddDelegate(interp_opts, nnapi_delegate_);

        interpreter_ = TfLiteInterpreterCreate(model_, interp_opts);
        TfLiteInterpreterOptionsDelete(interp_opts);

        if (interpreter_ == nullptr) {
            LOGW("TfLiteInterpreterCreate returned nullptr with NNAPI delegate");
            DestroyInterpreterAndDelegates();
            if (out_status) *out_status = "fail(interp)";
            return false;
        }

        const TfLiteStatus alloc_status = TfLiteInterpreterAllocateTensors(interpreter_);
        if (alloc_status != kTfLiteOk) {
            LOGW("TfLiteInterpreterAllocateTensors failed with NNAPI delegate (status=%d)",
                 static_cast<int>(alloc_status));
            DestroyInterpreterAndDelegates();
            if (out_status) *out_status = "fail(alloc)";
            return false;
        }

        if (!CacheTensorDescs()) {
            LOGW("CacheTensorDescs failed with NNAPI delegate");
            DestroyInterpreterAndDelegates();
            if (out_status) *out_status = "fail(dims)";
            return false;
        }

        std::string reason;
        const bool run_warmup = options.enable_delegate_warmup_guard;
        if (validate_candidate &&
            !validate_candidate(
                DepthBackendDelegate::kNnapi,
                "NNAPI_NPU_GPU",
                run_warmup,
                options.max_delegate_warmup_ms,
                reason)) {
            if (out_status) *out_status = run_warmup ? reason : "fail(dims)";
            ResetModel();
            return false;
        }

        if (out_status) *out_status = run_warmup ? reason : "ok(no_warmup)";
        return true;
    }

    bool TryInitWithXnnpackDelegate(
        const DepthEstimatorOptions& options,
        const DepthCandidateValidator& validate_candidate,
        std::string* out_status) {
        TfLiteXNNPackDelegateOptions xnn_opts = TfLiteXNNPackDelegateOptionsDefault();
        xnn_opts.num_threads = std::max(1, options.num_cpu_threads);
        diagnostics_.xnnpack_num_threads = xnn_opts.num_threads;

        if (options.simulate_xnnpack_delegate_failure) {
            LOGW("Simulating XNNPACK delegate failure; falling back to default CPU.");
            if (out_status) *out_status = "simulated_fail";
            return false;
        }

        xnnpack_delegate_ = TfLiteXNNPackDelegateCreate(&xnn_opts);
        if (xnnpack_delegate_ == nullptr) {
            LOGW("TfLiteXNNPackDelegateCreate returned nullptr; falling back to default CPU.");
            if (out_status) *out_status = "fail(create)";
            return false;
        }

        TfLiteInterpreterOptions* interp_opts = TfLiteInterpreterOptionsCreate();
        TfLiteInterpreterOptionsSetNumThreads(interp_opts, xnn_opts.num_threads);
        TfLiteInterpreterOptionsAddDelegate(interp_opts, xnnpack_delegate_);

        interpreter_ = TfLiteInterpreterCreate(model_, interp_opts);
        TfLiteInterpreterOptionsDelete(interp_opts);

        std::string dummy_reason;
        if (interpreter_ == nullptr ||
            TfLiteInterpreterAllocateTensors(interpreter_) != kTfLiteOk ||
            !CacheTensorDescs() ||
            (validate_candidate &&
             !validate_candidate(
                 DepthBackendDelegate::kXnnpackCpu,
                 "XNNPACK_CPU",
                 /*run_warmup=*/false,
                 options.max_delegate_warmup_ms,
                 dummy_reason))) {
            DestroyInterpreterAndDelegates();
            if (out_status) *out_status = "fail(alloc)";
            return false;
        }

        if (out_status) *out_status = "ok";
        return true;
    }

    bool TryInitWithDefaultCpu(
        const DepthEstimatorOptions& options,
        const DepthCandidateValidator& validate_candidate) {
        TfLiteInterpreterOptions* interp_opts = TfLiteInterpreterOptionsCreate();
        const int num_threads = std::max(1, options.num_cpu_threads);
        TfLiteInterpreterOptionsSetNumThreads(interp_opts, num_threads);

        interpreter_ = TfLiteInterpreterCreate(model_, interp_opts);
        TfLiteInterpreterOptionsDelete(interp_opts);

        std::string dummy_reason;
        if (interpreter_ == nullptr ||
            TfLiteInterpreterAllocateTensors(interpreter_) != kTfLiteOk ||
            !CacheTensorDescs() ||
            (validate_candidate &&
             !validate_candidate(
                 DepthBackendDelegate::kDefaultCpu,
                 "Default_CPU",
                 /*run_warmup=*/false,
                 options.max_delegate_warmup_ms,
                 dummy_reason))) {
            DestroyInterpreterAndDelegates();
            return false;
        }

        return true;
    }

    const std::vector<uint8_t>* model_buffer_ = nullptr;
    std::string cache_dir_;
    std::string model_token_ = DepthEstimator::kDefaultModelToken;
    std::string last_backend_summary_;

    TfLiteModel* model_ = nullptr;
    TfLiteInterpreter* interpreter_ = nullptr;
    TfLiteDelegate* gpu_delegate_ = nullptr;
    TfLiteDelegate* nnapi_delegate_ = nullptr;
    TfLiteDelegate* xnnpack_delegate_ = nullptr;
    std::vector<DepthTensorDesc> input_tensors_;
    std::vector<DepthTensorDesc> output_tensors_;

    DepthBackendDelegate active_backend_ = DepthBackendDelegate::kNone;
    DepthDelegateDiagnostics diagnostics_{};
};

}  // namespace

std::unique_ptr<DepthInferenceBackend> CreatePlatformDepthBackend() {
    return std::make_unique<TfLiteDepthBackend>();
}

}  // namespace pocketscan

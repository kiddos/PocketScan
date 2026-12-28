#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "depth_estimator.h"

namespace pocketscan {

struct DepthTensorDesc {
    std::string name;
    std::vector<int32_t> dims;
    size_t byte_size = 0;
    bool is_float32 = false;
};

using DepthCandidateValidator = std::function<bool(
    DepthBackendDelegate candidate_backend,
    const char* delegate_name,
    bool run_warmup,
    float max_steady_ms,
    std::string& out_reason)>;

/**
 * Internal platform backend interface abstracting Android LiteRT 2.x CompiledModel
 * and host TFLite C API interpreter/delegate execution.
 */
class DepthInferenceBackend {
public:
    virtual ~DepthInferenceBackend() = default;

    virtual bool Initialize(
        const std::vector<uint8_t>& model_buffer,
        const std::string& cache_dir,
        const std::string& model_token,
        const DepthEstimatorOptions& options,
        const DepthCandidateValidator& validate_candidate) = 0;

    virtual void Shutdown() = 0;

    virtual bool IsInitialized() const noexcept = 0;

    virtual const std::vector<DepthTensorDesc>& GetInputTensors() const noexcept = 0;
    virtual const std::vector<DepthTensorDesc>& GetOutputTensors() const noexcept = 0;

    virtual bool WriteInput(int index, const void* data, size_t byte_size) = 0;
    virtual bool Invoke() = 0;
    virtual bool ReadOutput(int index, void* dst, size_t byte_size) const = 0;

    virtual bool ComputeCpuReferenceOutput(
        const float* input_data,
        size_t input_bytes,
        std::vector<float>& out_disparity) const {
        (void)input_data;
        (void)input_bytes;
        (void)out_disparity;
        return false;
    }

    virtual DepthBackendDelegate GetActiveBackend() const noexcept = 0;
    virtual const std::string& GetLastBackendSummary() const noexcept = 0;
    virtual const DepthDelegateDiagnostics& GetDelegateDiagnostics() const noexcept = 0;
};

std::unique_ptr<DepthInferenceBackend> CreatePlatformDepthBackend();

}  // namespace pocketscan

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#ifdef __ANDROID__
#include <android/asset_manager.h>
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#else
// Portable TFLite C API declarations for host (non-Android) unit testing.
// Mirrors the exact symbols implemented by the host stub in depth_estimator.cpp
// so host C++20 builds have zero dependency on legacy Android LiteRT 1.x headers.
struct AAssetManager;

extern "C" {

typedef enum TfLiteStatus {
    kTfLiteOk = 0,
    kTfLiteError = 1,
} TfLiteStatus;

typedef enum TfLiteType {
    kTfLiteNoType = 0,
    kTfLiteFloat32 = 1,
    kTfLiteInt32 = 2,
    kTfLiteUInt8 = 3,
    kTfLiteInt64 = 4,
    kTfLiteInt16 = 7,
    kTfLiteInt8 = 9,
    kTfLiteFloat16 = 10,
} TfLiteType;

typedef struct TfLiteModel TfLiteModel;
typedef struct TfLiteInterpreterOptions TfLiteInterpreterOptions;
typedef struct TfLiteInterpreter TfLiteInterpreter;
typedef struct TfLiteTensor TfLiteTensor;
typedef struct TfLiteDelegate {
    void* data_;
} TfLiteDelegate;
typedef TfLiteDelegate TfLiteOpaqueDelegate;

enum TfLiteGpuInferenceUsage {
    TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER = 0,
};

enum TfLiteGpuInferencePriority {
    TFLITE_GPU_INFERENCE_PRIORITY_AUTO = 0,
    TFLITE_GPU_INFERENCE_PRIORITY_MAX_PRECISION = 1,
    TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY = 2,
};

enum TfLiteGpuExperimentalFlags {
    TFLITE_GPU_EXPERIMENTAL_FLAGS_NONE = 0,
    TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT = 1 << 0,
    TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_SERIALIZATION = 1 << 2,
};

typedef struct TfLiteGpuDelegateOptionsV2 {
    int32_t is_precision_loss_allowed;
    int32_t inference_preference;
    int32_t inference_priority1;
    int32_t inference_priority2;
    int32_t inference_priority3;
    int64_t experimental_flags;
    int32_t max_delegated_partitions;
    const char* serialization_dir;
    const char* model_token;
} TfLiteGpuDelegateOptionsV2;

#define TFLITE_XNNPACK_DELEGATE_FLAG_QS8 0x00000001
#define TFLITE_XNNPACK_DELEGATE_FLAG_QU8 0x00000002

typedef struct TfLiteXNNPackDelegateOptions {
    int32_t num_threads;
    uint32_t flags;
    void* weights_cache;
    bool handle_variable_ops;
    const char* weight_cache_file_path;
} TfLiteXNNPackDelegateOptions;

typedef struct TfLiteNnapiDelegateOptions {
    enum ExecutionPreference {
        kUndefined = -1,
        kLowPower = 0,
        kFastSingleAnswer = 1,
        kSustainedSpeed = 2,
    };
    ExecutionPreference execution_preference;
    const char* accelerator_name;
    const char* cache_dir;
    const char* model_token;
    int disallow_nnapi_cpu;
    int max_number_delegated_partitions;
    int allow_fp16;
} TfLiteNnapiDelegateOptions;

const char* TfLiteVersion(void);
TfLiteModel* TfLiteModelCreate(const void* model_data, size_t model_size);
void TfLiteModelDelete(TfLiteModel* model);
TfLiteInterpreterOptions* TfLiteInterpreterOptionsCreate(void);
void TfLiteInterpreterOptionsDelete(TfLiteInterpreterOptions* options);
void TfLiteInterpreterOptionsSetNumThreads(TfLiteInterpreterOptions* options, int32_t num_threads);
void TfLiteInterpreterOptionsAddDelegate(TfLiteInterpreterOptions* options, TfLiteOpaqueDelegate* delegate);
TfLiteInterpreter* TfLiteInterpreterCreate(const TfLiteModel* model, const TfLiteInterpreterOptions* optional_options);
void TfLiteInterpreterDelete(TfLiteInterpreter* interpreter);
int32_t TfLiteInterpreterGetInputTensorCount(const TfLiteInterpreter* interpreter);
TfLiteTensor* TfLiteInterpreterGetInputTensor(const TfLiteInterpreter* interpreter, int32_t input_index);
TfLiteStatus TfLiteInterpreterResizeInputTensor(TfLiteInterpreter* interpreter, int32_t input_index, const int* input_dims, int32_t input_dims_size);
TfLiteStatus TfLiteInterpreterAllocateTensors(TfLiteInterpreter* interpreter);
TfLiteStatus TfLiteInterpreterInvoke(TfLiteInterpreter* interpreter);
int32_t TfLiteInterpreterGetOutputTensorCount(const TfLiteInterpreter* interpreter);
const TfLiteTensor* TfLiteInterpreterGetOutputTensor(const TfLiteInterpreter* interpreter, int32_t output_index);
TfLiteType TfLiteTensorType(const TfLiteTensor* tensor);
int32_t TfLiteTensorNumDims(const TfLiteTensor* tensor);
int32_t TfLiteTensorDim(const TfLiteTensor* tensor, int32_t dim_index);
size_t TfLiteTensorByteSize(const TfLiteTensor* tensor);
void* TfLiteTensorData(const TfLiteTensor* tensor);
const char* TfLiteTensorName(const TfLiteTensor* tensor);
TfLiteStatus TfLiteTensorCopyFromBuffer(TfLiteTensor* tensor, const void* input_data, size_t input_data_size);
TfLiteStatus TfLiteTensorCopyToBuffer(const TfLiteTensor* output_tensor, void* output_data, size_t output_data_size);

TfLiteGpuDelegateOptionsV2 TfLiteGpuDelegateOptionsV2Default(void);
TfLiteDelegate* TfLiteGpuDelegateV2Create(const TfLiteGpuDelegateOptionsV2* options);
void TfLiteGpuDelegateV2Delete(TfLiteDelegate* delegate);

TfLiteXNNPackDelegateOptions TfLiteXNNPackDelegateOptionsDefault(void);
TfLiteDelegate* TfLiteXNNPackDelegateCreate(const TfLiteXNNPackDelegateOptions* options);
void TfLiteXNNPackDelegateDelete(TfLiteDelegate* delegate);

TfLiteNnapiDelegateOptions TfLiteNnapiDelegateOptionsDefault(void);
TfLiteDelegate* TfLiteNnapiDelegateCreate(const TfLiteNnapiDelegateOptions* options);
void TfLiteNnapiDelegateDelete(TfLiteDelegate* delegate);

}  // extern "C"
#endif

namespace pocketscan {

/**
 * Active hardware execution delegate selected by DepthEstimator's fallback chain.
 */
enum class DepthBackendDelegate {
    kNone = 0,
    kGpuDelegateV2Fp16 = 1,
    kXnnpackCpu = 2,
    kDefaultCpu = 3,
    kNnapi = 4,
    kLiteRtGpu = 5,
    kLiteRtCpu = 6,
};

/**
 * Configuration options for DepthEstimator initialization and delegate selection.
 */
struct DepthEstimatorOptions {
    int num_cpu_threads = 4;
    bool enable_gpu_delegate = true;
    bool enable_xnnpack_fallback = true;
    bool enable_nnapi_fallback = false;
    bool simulate_gpu_delegate_failure = false;
    bool simulate_nnapi_delegate_failure = false;
    bool simulate_xnnpack_delegate_failure = false;
    bool skip_vit_gpu_nnapi = false;
    bool enable_delegate_warmup_guard = false;
    float max_delegate_warmup_ms = 1200.0f;
    bool output_is_direct_depth = false;
    std::string model_token = "pocketscan_depth_v2_fp16";
};

/**
 * Step 2: On-Device Monocular Depth Estimation Engine via LiteRT (TFLite C API).
 *
 * Supports Depth Anything V2 Small (518px), Distill-Any-Depth Small (518px),
 * MoGe-2 ViT-S (448px), and Depth Pro 2 Small (512px) .tflite models with an
 * automatic hardware delegate fallback chain:
 *   1. LiteRT GPU Delegate V2 (FP16, MIN_LATENCY, kernel serialization cache)
 *   2. XNNPACK Multi-Threaded CPU Delegate (4 threads)
 *   3. Multi-Threaded Default CPU Interpreter (4 threads)
 */
class DepthEstimator {
public:
    static constexpr const char* kDefaultModelToken = "pocketscan_depth_v2_fp16";
    static constexpr int kDefaultNumThreads = 4;

    DepthEstimator() = default;
    ~DepthEstimator();

    DepthEstimator(const DepthEstimator&) = delete;
    DepthEstimator& operator=(const DepthEstimator&) = delete;

    /**
     * Loads a .tflite model from Android's AAssetManager (using AASSET_MODE_BUFFER)
     * and initializes the LiteRT interpreter with the GPU -> XNNPACK -> CPU fallback chain.
     *
     * @param asset_mgr        Android AAssetManager pointer (or nullptr when falling back to path).
     * @param model_asset_path Relative asset path (e.g. "models/depth_anything_v2_small_fp16.tflite")
     *                         or filesystem path when asset_mgr is nullptr.
     * @param cache_dir        Directory for OpenCL/GPU delegate kernel serialization cache.
     * @param options          Optional delegate and thread configuration.
     * @return true if the model was loaded and tensors were allocated.
     */
    bool Initialize(
        AAssetManager* asset_mgr,
        const std::string& model_asset_path,
        const std::string& cache_dir = "",
        const DepthEstimatorOptions& options = {});

    /**
     * Loads a .tflite model directly from a filesystem path and initializes the
     * LiteRT interpreter with the GPU -> XNNPACK -> CPU fallback chain.
     */
    bool InitializeFromFile(
        const std::string& model_file_path,
        const std::string& cache_dir = "",
        const DepthEstimatorOptions& options = {});

    /**
     * Initializes the LiteRT interpreter from an in-memory .tflite FlatBuffer.
     */
    bool InitializeFromBuffer(
        const uint8_t* model_bytes,
        size_t model_size,
        const std::string& cache_dir = "",
        const DepthEstimatorOptions& options = {});

    /**
     * Releases the interpreter, hardware delegates, and model buffer.
     */
    void Shutdown();

    /**
     * Runs inference on a pre-normalized NHWC float32 input buffer [1, H_m, W_m, 3]
     * matching the model's native input dimensions (GetInputWidth() x GetInputHeight())
     * and copies the predicted affine-invariant inverse depth (disparity) [1, H_m, W_m, 1]
     * into out_disparity.
     *
     * @param normalized_rgb_nhwc Input float buffer of size GetInputWidth() * GetInputHeight() * 3.
     * @param out_disparity       Output float buffer of size GetInputWidth() * GetInputHeight().
     * @return true if inference succeeded.
     */
    bool PredictDisparity(
        const float* normalized_rgb_nhwc,
        float* out_disparity);

    /**
     * Runs inference on a pre-normalized NHWC float32 input buffer of arbitrary
     * resolution [1, height, width, 3]. If (width, height) matches the model's
     * input tensor dimensions, executes zero-resample copy; otherwise resamples
     * to the model tensor resolution and back to (width, height).
     */
    bool PredictDisparity(
        const float* normalized_rgb_nhwc,
        int width,
        int height,
        float* out_disparity);

    /**
     * Convenience wrapper that resizes & ImageNet-normalizes an RGB888 image
     * (src_w x src_h x 3) to (dst_w x dst_h) via ResizeAndNormalizeRgbNeon and
     * runs PredictDisparity to produce a (dst_w x dst_h) disparity map.
     * If dst_w <= 0 or dst_h <= 0, uses GetInputWidth() x GetInputHeight().
     */
    bool PreprocessAndPredictDisparity(
        const uint8_t* src_rgb,
        int src_w,
        int src_h,
        std::vector<float>& out_disparity,
        int dst_w = 0,
        int dst_h = 0,
        std::vector<uint8_t>* out_resized_rgb = nullptr);

    /**
     * Reads a .tflite asset from AAssetManager using AASSET_MODE_BUFFER.
     * If asset_mgr is nullptr (e.g. in host tests), falls back to LoadFileIntoBuffer.
     */
    static std::vector<uint8_t> LoadAssetIntoBuffer(
        AAssetManager* asset_mgr,
        const std::string& model_asset_path);

    /**
     * Reads a .tflite file from disk into a contiguous byte buffer.
     */
    static std::vector<uint8_t> LoadFileIntoBuffer(const std::string& file_path);

    /**
     * Inspects a TFLite FlatBuffer ('TFL3') model graph to detect whether
     * SubGraph 0 already applies ImageNet mean/std normalization internally on
     * [0, 1] RGB inputs (e.g. SUB([0.485,0.456,0.406]) + MUL(1/[0.229,0.224,0.225])).
     */
    static bool DetectBuiltinImageNetNormalization(const uint8_t* model_bytes, size_t model_size);

    /**
     * Computes an aspect-ratio-preserving depth output resolution bounded by the
     * depth model's native dimensions so that fx == fy (avoiding anisotropic squash
     * on portrait 9:16 or landscape 16:9/4:3 frames).
     */
    void ComputeAspectPreservingOutputSize(
        int src_w,
        int src_h,
        int& out_w,
        int& out_h) const noexcept;

#ifdef __ANDROID__
    bool IsInitialized() const noexcept { return litert_compiled_model_ != nullptr; }
#else
    bool IsInitialized() const noexcept { return interpreter_ != nullptr; }
#endif
    bool HasBuiltinImageNetNormalization() const noexcept { return has_builtin_imagenet_norm_; }
    bool IsInputNchw() const noexcept { return input_is_nchw_; }
    bool IsMogeMultiOutput() const noexcept { return is_moge_multi_output_; }
    bool IsDirectDepthOutput() const noexcept { return is_direct_depth_output_; }
    int GetInputWidth() const noexcept { return input_width_; }
    int GetInputHeight() const noexcept { return input_height_; }
    int GetInputChannels() const noexcept { return input_channels_; }
    int GetOutputWidth() const noexcept { return output_width_; }
    int GetOutputHeight() const noexcept { return output_height_; }
    float GetLastInferenceMs() const noexcept { return last_inference_ms_; }
    DepthBackendDelegate GetActiveBackend() const noexcept { return active_backend_; }
    static const char* GetBackendName(DepthBackendDelegate backend) noexcept;
    const char* GetActiveBackendName() const noexcept { return GetBackendName(active_backend_); }
    const std::string& GetLastBackendSummary() const noexcept { return last_backend_summary_; }
#ifndef __ANDROID__
    const TfLiteGpuDelegateOptionsV2& GetLastGpuDelegateOptions() const noexcept {
        return last_gpu_options_;
    }
    const TfLiteXNNPackDelegateOptions& GetLastXnnpackDelegateOptions() const noexcept {
        return last_xnnpack_options_;
    }
#endif

private:
    bool SetupInterpreterWithFallbackChain(
        const std::string& cache_dir,
        const DepthEstimatorOptions& options);
#ifdef __ANDROID__
    void DestroyLiteRtCompiledState();
    bool TryInitLiteRtAccelerator(
        LiteRtHwAcceleratorSet accel_set,
        DepthBackendDelegate candidate_backend,
        const char* label,
        bool require_gpu_delegation,
        LiteRtDelegatePrecision gpu_precision,
        const DepthEstimatorOptions& options,
        std::string* out_status);
    bool ValidateAndAllocateLiteRtBuffers();
    bool ComputeLiteRtCpuReferenceOutput(
        const std::vector<float>& input_nhwc,
        std::vector<float>& out_disparity) const;
#else
    bool ResetModel();
    bool TryInitWithGpuDelegate(
        const std::string& cache_dir,
        const DepthEstimatorOptions& options,
        std::string* out_status = nullptr);
    bool TryInitWithNnapiDelegate(
        const DepthEstimatorOptions& options,
        std::string* out_status = nullptr);
    bool TryInitWithXnnpackDelegate(
        const DepthEstimatorOptions& options,
        std::string* out_status = nullptr);
    bool TryInitWithDefaultCpu(const DepthEstimatorOptions& options);
    bool ValidateAndCacheTensorDims();
#endif
    bool ValidateDelegateWithWarmup(
        DepthBackendDelegate candidate_backend,
        const char* delegate_name,
        float max_steady_ms,
        std::string& out_reason);

    std::vector<uint8_t> model_buffer_;
    std::string cache_dir_;
    std::string model_token_ = kDefaultModelToken;
    std::string last_backend_summary_;

#ifdef __ANDROID__
    LiteRtEnvironment litert_env_ = nullptr;
    LiteRtModel litert_model_ = nullptr;
    LiteRtCompiledModel litert_compiled_model_ = nullptr;
    std::vector<LiteRtTensorBuffer> litert_input_buffers_;
    std::vector<LiteRtTensorBuffer> litert_output_buffers_;
    std::vector<size_t> litert_output_byte_sizes_;
    size_t litert_input_byte_size_ = 0;
#else
    TfLiteModel* model_ = nullptr;
    TfLiteInterpreter* interpreter_ = nullptr;
    TfLiteDelegate* gpu_delegate_ = nullptr;
    TfLiteDelegate* nnapi_delegate_ = nullptr;
    TfLiteDelegate* xnnpack_delegate_ = nullptr;
    TfLiteGpuDelegateOptionsV2 last_gpu_options_{};
    TfLiteXNNPackDelegateOptions last_xnnpack_options_{};
#endif

    DepthBackendDelegate active_backend_ = DepthBackendDelegate::kNone;

    int input_width_ = 0;
    int input_height_ = 0;
    int input_channels_ = 0;
    int output_width_ = 0;
    int output_height_ = 0;
    bool input_is_nchw_ = false;
    bool is_moge_multi_output_ = false;
    bool is_direct_depth_output_ = false;
    int moge_points_output_index_ = -1;
    int moge_alt_vec3_output_index_ = -1;
    int moge_mask_output_index_ = -1;
    int moge_scale_output_index_ = -1;
    bool has_builtin_imagenet_norm_ = false;
    float last_inference_ms_ = 0.0f;

    std::vector<float> scratch_input_nhwc_;
    std::vector<float> scratch_input_nchw_;
    std::vector<float> scratch_output_;
    std::vector<float> scratch_moge_vec3_a_;
    std::vector<float> scratch_moge_vec3_b_;
    std::vector<float> scratch_moge_mask_;
};

}  // namespace pocketscan

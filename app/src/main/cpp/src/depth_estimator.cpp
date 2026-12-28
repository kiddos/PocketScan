#include "depth_estimator.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>

#include "depth_inference_backend.h"
#include "image_preprocess_neon.h"
#include "pocketscan_log.h"
#include "tflite_flatbuffer_utils.h"

#ifdef __ANDROID__
#include <android/asset_manager.h>
#endif

#define LOGI(...) POCKETSCAN_LOGI("PocketScanDepth", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanDepth", __VA_ARGS__)
#define LOGE(...) POCKETSCAN_LOGE("PocketScanDepth", __VA_ARGS__)

namespace pocketscan {

namespace {

void BilinearResizeChannelsRoi(
    const float* src,
    int src_w,
    int src_h,
    int channels,
    float roi_x,
    float roi_y,
    float roi_w,
    float roi_h,
    float* dst,
    int dst_w,
    int dst_h) {
    if (roi_x == 0.0f && roi_y == 0.0f &&
        roi_w == static_cast<float>(src_w) && roi_h == static_cast<float>(src_h) &&
        src_w == dst_w && src_h == dst_h) {
        std::memcpy(
            dst,
            src,
            static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) *
                static_cast<size_t>(channels) * sizeof(float));
        return;
    }

    const float scale_x = roi_w / static_cast<float>(dst_w);
    const float scale_y = roi_h / static_cast<float>(dst_h);

    for (int dy = 0; dy < dst_h; ++dy) {
        const float fy = std::clamp(
            roi_y + (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f,
            0.0f,
            static_cast<float>(src_h - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = fy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;

        for (int dx = 0; dx < dst_w; ++dx) {
            const float fx = std::clamp(
                roi_x + (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f,
                0.0f,
                static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = fx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const float* p00 = src + (y0 * src_w + x0) * channels;
            const float* p01 = src + (y0 * src_w + x1) * channels;
            const float* p10 = src + (y1 * src_w + x0) * channels;
            const float* p11 = src + (y1 * src_w + x1) * channels;
            float* out_px = dst + (dy * dst_w + dx) * channels;

            for (int c = 0; c < channels; ++c) {
                out_px[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
}

void BilinearResizeChannels(
    const float* src,
    int src_w,
    int src_h,
    int channels,
    float* dst,
    int dst_w,
    int dst_h) {
    BilinearResizeChannelsRoi(
        src, src_w, src_h, channels,
        0.0f, 0.0f, static_cast<float>(src_w), static_cast<float>(src_h),
        dst, dst_w, dst_h);
}

bool DetectDirectDepthModelPath(const std::string& path) {
    std::string lower;
    lower.reserve(path.size());
    for (char ch : path) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return lower.find("da3") != std::string::npos ||
           lower.find("depth_anything_3") != std::string::npos;
}

void PackNhwcToNchw(
    const float* src_nhwc,
    size_t num_pixels,
    std::vector<float>& dst_nchw) {
    dst_nchw.resize(num_pixels * 3u);
    float* plane_r = dst_nchw.data();
    float* plane_g = plane_r + num_pixels;
    float* plane_b = plane_g + num_pixels;
    for (size_t i = 0; i < num_pixels; ++i) {
        plane_r[i] = src_nhwc[i * 3u + 0u];
        plane_g[i] = src_nhwc[i * 3u + 1u];
        plane_b[i] = src_nhwc[i * 3u + 2u];
    }
}

bool LooksLikeUnitNormals(const float* vec3, size_t output_pixels) {
    const size_t step = std::max<size_t>(1u, output_pixels / 64u);
    int samples = 0;
    float norm_err_sum = 0.0f;
    int neg_z = 0;
    for (size_t i = 0; i < output_pixels; i += step) {
        const float x = vec3[i * 3u + 0u];
        const float y = vec3[i * 3u + 1u];
        const float z = vec3[i * 3u + 2u];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        const float n = std::sqrt(x * x + y * y + z * z);
        norm_err_sum += std::abs(n - 1.0f);
        if (z < 0.0f) ++neg_z;
        ++samples;
    }
    if (samples == 0) return false;
    return (norm_err_sum / static_cast<float>(samples) < 0.05f) &&
           (neg_z > samples / 2);
}

}  // namespace

DepthEstimator::DepthEstimator() = default;

DepthEstimator::~DepthEstimator() {
    Shutdown();
}

bool DepthEstimator::IsInitialized() const noexcept {
    return backend_ != nullptr && backend_->IsInitialized();
}

const DepthDelegateDiagnostics& DepthEstimator::GetDelegateDiagnostics() const noexcept {
    static const DepthDelegateDiagnostics kEmpty{};
    return backend_ ? backend_->GetDelegateDiagnostics() : kEmpty;
}

void DepthEstimator::Shutdown() {
    if (backend_ != nullptr) {
        backend_->Shutdown();
        backend_.reset();
    }
    model_buffer_.clear();
    active_backend_ = DepthBackendDelegate::kNone;
    last_backend_summary_.clear();
    input_width_ = 0;
    input_height_ = 0;
    input_channels_ = 0;
    output_width_ = 0;
    output_height_ = 0;
    input_is_nchw_ = false;
    is_moge_multi_output_ = false;
    is_direct_depth_output_ = false;
    moge_points_output_index_ = -1;
    moge_alt_vec3_output_index_ = -1;
    moge_mask_output_index_ = -1;
    moge_scale_output_index_ = -1;
    has_builtin_imagenet_norm_ = false;
}

bool DepthEstimator::DetectBuiltinImageNetNormalization(
    const uint8_t* model_bytes,
    size_t model_size) {
    return pocketscan::DetectBuiltinImageNetNormalization(model_bytes, model_size);
}

void DepthEstimator::ComputeAspectPreservingOutputSize(
    int src_w,
    int src_h,
    int& out_w,
    int& out_h) const noexcept {
    const int max_w = (output_width_ > 0) ? output_width_ : input_width_;
    const int max_h = (output_height_ > 0) ? output_height_ : input_height_;
    if (src_w <= 0 || src_h <= 0 || max_w <= 0 || max_h <= 0) {
        out_w = max_w;
        out_h = max_h;
        return;
    }
    const float s = std::min(
        static_cast<float>(max_w) / static_cast<float>(src_w),
        static_cast<float>(max_h) / static_cast<float>(src_h));
    int w = static_cast<int>(std::lround(static_cast<float>(src_w) * s));
    int h = static_cast<int>(std::lround(static_cast<float>(src_h) * s));
    if (w > 16 && (w % 2) != 0) {
        w = (w + 1 <= max_w) ? (w + 1) : (w - 1);
    }
    if (h > 16 && (h % 2) != 0) {
        h = (h + 1 <= max_h) ? (h + 1) : (h - 1);
    }
    out_w = std::clamp(w, 1, max_w);
    out_h = std::clamp(h, 1, max_h);
}

std::vector<uint8_t> DepthEstimator::LoadFileIntoBuffer(const std::string& file_path) {
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return {};
    }
    const std::streamsize file_size = ifs.tellg();
    if (file_size <= 0) {
        return {};
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buffer(static_cast<size_t>(file_size));
    if (!ifs.read(reinterpret_cast<char*>(buffer.data()), file_size)) {
        return {};
    }
    return buffer;
}

std::vector<uint8_t> DepthEstimator::LoadAssetIntoBuffer(
    AAssetManager* asset_mgr,
    const std::string& model_asset_path) {
#ifdef __ANDROID__
    if (asset_mgr != nullptr) {
        AAsset* asset = AAssetManager_open(asset_mgr, model_asset_path.c_str(), AASSET_MODE_BUFFER);
        if (asset == nullptr) {
            LOGE("AAssetManager_open failed for asset: %s", model_asset_path.c_str());
            return {};
        }
        const off64_t length = AAsset_getLength64(asset);
        std::vector<uint8_t> buffer;
        if (length > 0) {
            buffer.resize(static_cast<size_t>(length));
            const void* asset_buf = AAsset_getBuffer(asset);
            if (asset_buf != nullptr) {
                std::memcpy(buffer.data(), asset_buf, static_cast<size_t>(length));
            } else {
                const int bytes_read = AAsset_read(asset, buffer.data(), static_cast<size_t>(length));
                if (bytes_read != static_cast<int>(length)) {
                    buffer.clear();
                }
            }
        }
        AAsset_close(asset);
        return buffer;
    }
#else
    (void)asset_mgr;
#endif
    return LoadFileIntoBuffer(model_asset_path);
}

bool DepthEstimator::Initialize(
    AAssetManager* asset_mgr,
    const std::string& model_asset_path,
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    Shutdown();

    model_buffer_ = LoadAssetIntoBuffer(asset_mgr, model_asset_path);
    if (model_buffer_.empty()) {
        LOGE("Failed to load model asset: %s", model_asset_path.c_str());
        return false;
    }

    is_direct_depth_output_ =
        options.output_is_direct_depth || DetectDirectDepthModelPath(model_asset_path);
    return SetupInterpreterWithFallbackChain(cache_dir, options);
}

bool DepthEstimator::InitializeFromFile(
    const std::string& model_file_path,
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    Shutdown();

    model_buffer_ = LoadFileIntoBuffer(model_file_path);
    if (model_buffer_.empty()) {
        LOGE("Failed to load model file: %s", model_file_path.c_str());
        return false;
    }

    is_direct_depth_output_ =
        options.output_is_direct_depth || DetectDirectDepthModelPath(model_file_path);
    return SetupInterpreterWithFallbackChain(cache_dir, options);
}

bool DepthEstimator::InitializeFromBuffer(
    const uint8_t* model_bytes,
    size_t model_size,
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    Shutdown();

    if (model_bytes == nullptr || model_size == 0) {
        return false;
    }
    model_buffer_.assign(model_bytes, model_bytes + model_size);
    is_direct_depth_output_ = options.output_is_direct_depth;
    return SetupInterpreterWithFallbackChain(cache_dir, options);
}

const char* DepthEstimator::GetBackendName(DepthBackendDelegate backend) noexcept {
    switch (backend) {
        case DepthBackendDelegate::kGpuDelegateV2Fp16: return "GPU_Delegate_V2_FP16";
        case DepthBackendDelegate::kNnapi: return "NNAPI_NPU_GPU";
        case DepthBackendDelegate::kXnnpackCpu: return "XNNPACK_CPU";
        case DepthBackendDelegate::kDefaultCpu: return "Default_CPU";
        case DepthBackendDelegate::kLiteRtGpu: return "LiteRT_GPU";
        case DepthBackendDelegate::kLiteRtCpu: return "LiteRT_CPU";
        default: return "None";
    }
}

bool DepthEstimator::ConfigureTensorLayoutFromBackend() {
    if (backend_ == nullptr) {
        return false;
    }
    const auto& inputs = backend_->GetInputTensors();
    const auto& outputs = backend_->GetOutputTensors();
    if (inputs.empty() || outputs.empty()) {
        return false;
    }

    const auto& in_desc = inputs[0];
    if (!in_desc.is_float32 || in_desc.dims.size() != 4) {
        return false;
    }

    const int d1 = in_desc.dims[1];
    const int d2 = in_desc.dims[2];
    const int d3 = in_desc.dims[3];
    if (d3 == 3 && d1 > 3 && d2 > 3) {
        input_is_nchw_ = false;
        input_height_ = d1;
        input_width_ = d2;
        input_channels_ = 3;
    } else if (d1 == 3 && d2 > 3 && d3 > 3) {
        input_is_nchw_ = true;
        input_channels_ = 3;
        input_height_ = d2;
        input_width_ = d3;
    } else {
        return false;
    }

    // Note: intentionally preserves is_direct_depth_output_ set during Initialize*.
    is_moge_multi_output_ = false;
    moge_points_output_index_ = -1;
    moge_alt_vec3_output_index_ = -1;
    moge_mask_output_index_ = -1;
    moge_scale_output_index_ = -1;

    if (outputs.size() == 1) {
        const auto& out_desc = outputs[0];
        if (!out_desc.is_float32) {
            return false;
        }
        const size_t out_dims = out_desc.dims.size();
        if (out_dims == 4) {
            const int od1 = out_desc.dims[1];
            const int od2 = out_desc.dims[2];
            if (od1 == 1 && od2 > 1 && out_desc.dims[3] > 1) {
                output_height_ = od2;
                output_width_ = out_desc.dims[3];
            } else {
                output_height_ = od1;
                output_width_ = od2;
            }
        } else if (out_dims == 3) {
            output_height_ = out_desc.dims[1];
            output_width_ = out_desc.dims[2];
        } else {
            return false;
        }
        return output_height_ > 0 && output_width_ > 0;
    }

    // Multi-output model (e.g. MoGe-2-LiteRT: points [1,H,W,3], normal [1,H,W,3],
    // mask [1,H,W,1], scale [1,1,1,1]).
    std::vector<int> vec3_indices;
    int vec3_h = 0;
    int vec3_w = 0;
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto& t = outputs[i];
        if (!t.is_float32) {
            return false;
        }
        const size_t nd = t.dims.size();
        size_t total_elems = 1;
        for (int32_t dim : t.dims) {
            total_elems *= static_cast<size_t>(std::max<int32_t>(1, dim));
        }
        if (total_elems == 1u) {
            moge_scale_output_index_ = static_cast<int>(i);
        } else if (nd == 4 && t.dims[3] == 3 && t.dims[1] > 1 && t.dims[2] > 1) {
            vec3_indices.push_back(static_cast<int>(i));
            vec3_h = t.dims[1];
            vec3_w = t.dims[2];
        } else if (nd == 4 && t.dims[3] == 1 && t.dims[1] > 1 && t.dims[2] > 1) {
            moge_mask_output_index_ = static_cast<int>(i);
        }
    }

    if (vec3_indices.empty() || vec3_h <= 0 || vec3_w <= 0) {
        return false;
    }

    is_moge_multi_output_ = true;
    output_height_ = vec3_h;
    output_width_ = vec3_w;
    // MoGe-2-LiteRT embeds ImageNet normalization inside the graph and expects [0, 1] RGB.
    has_builtin_imagenet_norm_ = true;

    moge_points_output_index_ = vec3_indices[0];
    if (vec3_indices.size() >= 2) {
        moge_alt_vec3_output_index_ = vec3_indices[1];
        for (int idx : vec3_indices) {
            const std::string& name = outputs[static_cast<size_t>(idx)].name;
            if (name.find("point") != std::string::npos || name.find(":0") != std::string::npos) {
                moge_points_output_index_ = idx;
                moge_alt_vec3_output_index_ =
                    (idx == vec3_indices[0]) ? vec3_indices[1] : vec3_indices[0];
                break;
            }
        }
    }

    LOGI("DepthEstimator multi-output MoGe-2 graph detected (%s input %dx%d -> output %dx%d, "
         "points_idx=%d, alt_vec3_idx=%d, mask_idx=%d, scale_idx=%d)",
         input_is_nchw_ ? "NCHW" : "NHWC",
         input_width_, input_height_, output_width_, output_height_,
         moge_points_output_index_, moge_alt_vec3_output_index_,
         moge_mask_output_index_, moge_scale_output_index_);
    return true;
}

bool DepthEstimator::ValidateDelegateWithWarmup(
    DepthBackendDelegate candidate_backend,
    const char* delegate_name,
    float max_steady_ms,
    std::string& out_reason) {
    if (!IsInitialized() || input_width_ <= 0 || input_height_ <= 0 ||
        output_width_ <= 0 || output_height_ <= 0) {
        out_reason = "invalid_dims";
        return false;
    }

    const size_t in_pixels =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_);
    const size_t in_count = in_pixels * 3u;
    const size_t out_count =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    std::vector<float> warmup_in(in_count, 0.0f);
    // Structured multi-scale geometric + gradient pattern so ViT produces strong depth structure
    for (int y = 0; y < input_height_; ++y) {
        const float ny = static_cast<float>(y) / static_cast<float>(std::max(1, input_height_ - 1));
        for (int x = 0; x < input_width_; ++x) {
            const float nx = static_cast<float>(x) / static_cast<float>(std::max(1, input_width_ - 1));
            const bool box = (nx > 0.25f && nx < 0.65f && ny > 0.20f && ny < 0.70f);
            const bool stripe = (((x / 24) + (y / 24)) % 2) == 0;
            const float r = std::clamp(0.15f + 0.55f * nx + (box ? 0.25f : 0.0f), 0.0f, 1.0f);
            const float g = std::clamp(0.15f + 0.55f * ny + (stripe ? 0.20f : 0.0f), 0.0f, 1.0f);
            const float b = std::clamp(0.20f + 0.50f * (1.0f - nx) + (box && stripe ? 0.25f : 0.0f), 0.0f, 1.0f);
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(input_width_) +
                                static_cast<size_t>(x)) * 3u;
            warmup_in[idx + 0] = r;
            warmup_in[idx + 1] = g;
            warmup_in[idx + 2] = b;
        }
    }
    std::vector<float> warmup_out(out_count, 0.0f);

    const DepthBackendDelegate prev_backend = active_backend_;
    active_backend_ = candidate_backend;

    auto check_finite = [&]() -> bool {
        for (float v : warmup_out) {
            if (!std::isfinite(v)) return false;
        }
        return true;
    };

    const float cold_limit_ms = std::max(max_steady_ms * 4.0f, 5000.0f);
    const bool ok1 = PredictDisparity(warmup_in.data(), warmup_out.data());
    const float t1_ms = last_inference_ms_;
    if (!ok1 || !check_finite()) {
        active_backend_ = prev_backend;
        out_reason = ok1 ? "nan_inf_warmup1" : "invoke1_fail";
        LOGW("Warmup guard rejected %s: %s", delegate_name, out_reason.c_str());
        return false;
    }
    if (t1_ms > cold_limit_ms) {
        active_backend_ = prev_backend;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "rejected(cold=%.0fms)", t1_ms);
        out_reason = buf;
        LOGW("Warmup guard rejected %s: cold=%.1fms > limit=%.1fms",
             delegate_name, t1_ms, cold_limit_ms);
        return false;
    }

    const bool ok2 = PredictDisparity(warmup_in.data(), warmup_out.data());
    const float t2_ms = last_inference_ms_;
    active_backend_ = prev_backend;
    if (!ok2 || !check_finite()) {
        out_reason = ok2 ? "nan_inf_warmup2" : "invoke2_fail";
        LOGW("Warmup guard rejected %s: %s", delegate_name, out_reason.c_str());
        return false;
    }
    if (t2_ms > max_steady_ms) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "rejected(steady=%.0fms)", t2_ms);
        out_reason = buf;
        LOGW("Warmup guard rejected %s: steady=%.1fms > limit=%.1fms (cold=%.1fms)",
             delegate_name, t2_ms, max_steady_ms, t1_ms);
        return false;
    }

    if (candidate_backend == DepthBackendDelegate::kLiteRtGpu && !is_moge_multi_output_) {
        std::vector<float> nchw_tmp;
        const float* ref_in = warmup_in.data();
        if (input_is_nchw_) {
            PackNhwcToNchw(warmup_in.data(), in_pixels, nchw_tmp);
            ref_in = nchw_tmp.data();
        }
        std::vector<float> cpu_ref;
        if (backend_->ComputeCpuReferenceOutput(
                ref_in, in_count * sizeof(float), cpu_ref) &&
            cpu_ref.size() == warmup_out.size() && !cpu_ref.empty()) {
            double sum_g = 0.0, sum_c = 0.0;
            float g_min = warmup_out[0], g_max = warmup_out[0];
            float c_min = cpu_ref[0], c_max = cpu_ref[0];
            for (size_t i = 0; i < warmup_out.size(); ++i) {
                const float g = warmup_out[i];
                const float c = cpu_ref[i];
                sum_g += g;
                sum_c += c;
                g_min = std::min(g_min, g);
                g_max = std::max(g_max, g);
                c_min = std::min(c_min, c);
                c_max = std::max(c_max, c);
            }
            const double n = static_cast<double>(warmup_out.size());
            const double mean_g = sum_g / n;
            const double mean_c = sum_c / n;
            double var_g = 0.0, var_c = 0.0, cov = 0.0;
            for (size_t i = 0; i < warmup_out.size(); ++i) {
                const double dg = static_cast<double>(warmup_out[i]) - mean_g;
                const double dc = static_cast<double>(cpu_ref[i]) - mean_c;
                var_g += dg * dg;
                var_c += dc * dc;
                cov += dg * dc;
            }
            const double std_g = std::sqrt(var_g / n);
            const double std_c = std::sqrt(var_c / n);
            const double denom = std::sqrt(var_g * var_c);
            const double corr = (denom > 1e-12) ? (cov / denom) : 0.0;
            LOGI("Warmup GPU vs CPU parity [%s]: corr=%.4f | gpu=[%.3f,%.3f](std=%.3f) | cpu=[%.3f,%.3f](std=%.3f)",
                 delegate_name, corr, g_min, g_max, std_g, c_min, c_max, std_c);
            if (std_g < 1e-4 || corr < 0.90) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "rejected(corr=%.3f)", corr);
                out_reason = buf;
                LOGW("Warmup guard rejected %s: GPU output diverged from CPU (corr=%.4f, std_g=%.4f)",
                     delegate_name, corr, std_g);
                return false;
            }
        }
    }

    char buf[64];
    std::snprintf(buf, sizeof(buf), "ok(cold=%.0fms,steady=%.0fms)", t1_ms, t2_ms);
    out_reason = buf;
    LOGI("Warmup guard accepted %s: cold=%.1fms, steady=%.1fms", delegate_name, t1_ms, t2_ms);
    return true;
}

bool DepthEstimator::SetupInterpreterWithFallbackChain(
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    cache_dir_ = cache_dir;
    model_token_ = options.model_token.empty() ? kDefaultModelToken : options.model_token;
    has_builtin_imagenet_norm_ =
        DetectBuiltinImageNetNormalization(model_buffer_.data(), model_buffer_.size());
    LOGI("DepthEstimator model normalization mode: %s",
         has_builtin_imagenet_norm_ ? "built-in ImageNet norm (feed [0, 1])"
                                    : "external ImageNet norm");

    backend_ = CreatePlatformDepthBackend();
    if (backend_ == nullptr) {
        Shutdown();
        return false;
    }

    const DepthCandidateValidator validator =
        [this](
            DepthBackendDelegate candidate_backend,
            const char* delegate_name,
            bool run_warmup,
            float max_steady_ms,
            std::string& out_reason) -> bool {
        if (!ConfigureTensorLayoutFromBackend()) {
            out_reason = "fail(dims)";
            return false;
        }
        if (run_warmup) {
            return ValidateDelegateWithWarmup(
                candidate_backend, delegate_name, max_steady_ms, out_reason);
        }
        return true;
    };

    if (!backend_->Initialize(model_buffer_, cache_dir_, model_token_, options, validator)) {
        Shutdown();
        return false;
    }

    active_backend_ = backend_->GetActiveBackend();
    last_backend_summary_ = backend_->GetLastBackendSummary();
    return true;
}

bool DepthEstimator::PredictDisparity(
    const float* normalized_rgb_nhwc,
    float* out_disparity) {
    if (!IsInitialized() || normalized_rgb_nhwc == nullptr || out_disparity == nullptr) {
        return false;
    }

    const size_t input_pixels =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_);
    const size_t input_bytes = input_pixels * 3u * sizeof(float);

    const auto t_start_copy_in = std::chrono::steady_clock::now();
    const float* input_src = normalized_rgb_nhwc;
    if (input_is_nchw_) {
        PackNhwcToNchw(normalized_rgb_nhwc, input_pixels, scratch_input_nchw_);
        input_src = scratch_input_nchw_.data();
    }

    if (!backend_->WriteInput(0, input_src, input_bytes)) {
        return false;
    }

    const auto t_start_invoke = std::chrono::steady_clock::now();
    const bool invoke_ok = backend_->Invoke();
    const auto t_end_invoke = std::chrono::steady_clock::now();
    last_inference_ms_ =
        std::chrono::duration<float, std::milli>(t_end_invoke - t_start_invoke).count();

    if (!invoke_ok) {
        return false;
    }

    const size_t output_pixels =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    const auto t_start_copy_out = std::chrono::steady_clock::now();

    if (!is_moge_multi_output_) {
        const size_t output_bytes = output_pixels * sizeof(float);
        if (!backend_->ReadOutput(0, out_disparity, output_bytes)) {
            LOGE("PredictDisparity: output read failed");
            return false;
        }
        for (size_t i = 0; i < output_pixels; ++i) {
            const float val = out_disparity[i];
            if (!std::isfinite(val) || val < 0.0f) {
                out_disparity[i] = 0.0f;
            } else if (is_direct_depth_output_) {
                out_disparity[i] = (val > 1e-3f) ? (1.0f / val) : 0.0f;
            }
        }
    } else {
        const size_t vec3_bytes = output_pixels * 3u * sizeof(float);
        scratch_moge_vec3_a_.resize(output_pixels * 3u);
        if (!backend_->ReadOutput(
                moge_points_output_index_, scratch_moge_vec3_a_.data(), vec3_bytes)) {
            LOGE("PredictDisparity: failed reading MoGe-2 points tensor");
            return false;
        }

        const float* points_xyz = scratch_moge_vec3_a_.data();

        // Guard against swapped points/normal output ordering: surface normals have unit L2 norm
        // (~1.0 everywhere) and negative/mixed Z, whereas MoGe-2 points have strictly positive Z.
        if (moge_alt_vec3_output_index_ >= 0 &&
            LooksLikeUnitNormals(points_xyz, output_pixels)) {
            scratch_moge_vec3_b_.resize(output_pixels * 3u);
            if (backend_->ReadOutput(
                    moge_alt_vec3_output_index_, scratch_moge_vec3_b_.data(), vec3_bytes)) {
                std::swap(moge_points_output_index_, moge_alt_vec3_output_index_);
                points_xyz = scratch_moge_vec3_b_.data();
            }
        }

        float metric_scale = 1.0f;
        if (moge_scale_output_index_ >= 0) {
            float s_val = 1.0f;
            if (backend_->ReadOutput(moge_scale_output_index_, &s_val, sizeof(float)) &&
                std::isfinite(s_val) && s_val > 1e-4f) {
                metric_scale = s_val;
            }
        }

        const float* mask_ptr = nullptr;
        if (moge_mask_output_index_ >= 0) {
            const size_t mask_bytes = output_pixels * sizeof(float);
            scratch_moge_mask_.resize(output_pixels);
            if (backend_->ReadOutput(
                    moge_mask_output_index_, scratch_moge_mask_.data(), mask_bytes)) {
                mask_ptr = scratch_moge_mask_.data();
            }
        }

        for (size_t i = 0; i < output_pixels; ++i) {
            if (mask_ptr != nullptr && (!std::isfinite(mask_ptr[i]) || mask_ptr[i] <= 0.5f)) {
                out_disparity[i] = 0.0f;
                continue;
            }
            const float z_metric = points_xyz[i * 3u + 2u] * metric_scale;
            out_disparity[i] = (!std::isfinite(z_metric) || z_metric <= 1e-3f)
                ? 0.0f
                : (1.0f / z_metric);
        }
    }

    const auto t_end_all = std::chrono::steady_clock::now();
    const float copy_in_ms =
        std::chrono::duration<float, std::milli>(t_start_invoke - t_start_copy_in).count();
    const float copy_out_ms =
        std::chrono::duration<float, std::milli>(t_end_all - t_start_copy_out).count();
    const float total_disparity_ms =
        std::chrono::duration<float, std::milli>(t_end_all - t_start_copy_in).count();

    LOGI("DepthEstimator::PredictDisparity [backend=%s] invoke=%.2f ms (copy_in=%.2f ms, copy_out=%.2f ms, total=%.2f ms, tensor=%dx%d)",
         GetBackendName(active_backend_), last_inference_ms_, copy_in_ms, copy_out_ms, total_disparity_ms, input_width_, input_height_);
    return true;
}

bool DepthEstimator::PredictDisparity(
    const float* normalized_rgb_nhwc,
    int width,
    int height,
    float* out_disparity) {
    if (!IsInitialized() || normalized_rgb_nhwc == nullptr || out_disparity == nullptr ||
        width <= 0 || height <= 0) {
        return false;
    }

    if (width == input_width_ && height == input_height_ &&
        width == output_width_ && height == output_height_) {
        return PredictDisparity(normalized_rgb_nhwc, out_disparity);
    }

    const auto t_resample_start = std::chrono::steady_clock::now();
    const size_t model_in_count =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_) * 3u;
    const size_t model_out_count =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    scratch_input_nhwc_.resize(model_in_count);
    scratch_output_.resize(model_out_count);

    BilinearResizeChannels(
        normalized_rgb_nhwc,
        width,
        height,
        3,
        scratch_input_nhwc_.data(),
        input_width_,
        input_height_);

    const auto t_after_in_resample = std::chrono::steady_clock::now();
    if (!PredictDisparity(scratch_input_nhwc_.data(), scratch_output_.data())) {
        return false;
    }
    const auto t_after_predict = std::chrono::steady_clock::now();

    BilinearResizeChannels(
        scratch_output_.data(),
        output_width_,
        output_height_,
        1,
        out_disparity,
        width,
        height);
    const auto t_end_resample = std::chrono::steady_clock::now();

    const float resample_in_ms =
        std::chrono::duration<float, std::milli>(t_after_in_resample - t_resample_start).count();
    const float resample_out_ms =
        std::chrono::duration<float, std::milli>(t_end_resample - t_after_predict).count();
    const float total_wrapper_ms =
        std::chrono::duration<float, std::milli>(t_end_resample - t_resample_start).count();
    LOGI("DepthEstimator::PredictDisparity (Resampled %dx%d <-> model %dx%d): resample_in=%.2f ms, resample_out=%.2f ms, total=%.2f ms",
         width, height, input_width_, input_height_, resample_in_ms, resample_out_ms, total_wrapper_ms);

    return true;
}

bool DepthEstimator::PreprocessAndPredictDisparity(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    std::vector<float>& out_disparity,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>* out_resized_rgb) {
    if (!IsInitialized() || src_rgb == nullptr || src_w <= 0 || src_h <= 0) {
        return false;
    }

    const auto t_prep_start = std::chrono::steady_clock::now();
    const int target_w = (dst_w > 0) ? dst_w : input_width_;
    const int target_h = (dst_h > 0) ? dst_h : input_height_;

    const size_t model_in_count =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_) * 3u;
    const size_t model_out_count =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    scratch_input_nhwc_.resize(model_in_count);
    scratch_output_.resize(model_out_count);

    float active_x = 0.0f;
    float active_y = 0.0f;
    float active_w = static_cast<float>(input_width_);
    float active_h = static_cast<float>(input_height_);

    // Single-pass aspect-preserving letterbox resize with neutral ImageNet-mean padding.
    // Skips external ImageNet normalization when the TFLite graph already embeds SUB+MUL/DIV
    // normalization ops on [0, 1] RGB inputs (preventing catastrophic double normalization).
    ResizeRgbLetterboxFloatNeon(
        src_rgb,
        src_w,
        src_h,
        input_width_,
        input_height_,
        /*apply_imagenet_norm=*/!has_builtin_imagenet_norm_,
        scratch_input_nhwc_.data(),
        &active_x,
        &active_y,
        &active_w,
        &active_h);

    if (out_resized_rgb != nullptr) {
        out_resized_rgb->resize(
            static_cast<size_t>(target_w) * static_cast<size_t>(target_h) * 3u);
        ResizeRgbBilinear(src_rgb, src_w, src_h, target_w, target_h, out_resized_rgb->data());
    }

    const auto t_after_neon = std::chrono::steady_clock::now();
    if (!PredictDisparity(scratch_input_nhwc_.data(), scratch_output_.data())) {
        return false;
    }

    out_disparity.resize(static_cast<size_t>(target_w) * static_cast<size_t>(target_h));
    const float out_scale_w = static_cast<float>(output_width_) / static_cast<float>(input_width_);
    const float out_scale_h = static_cast<float>(output_height_) / static_cast<float>(input_height_);
    BilinearResizeChannelsRoi(
        scratch_output_.data(),
        output_width_,
        output_height_,
        1,
        active_x * out_scale_w,
        active_y * out_scale_h,
        active_w * out_scale_w,
        active_h * out_scale_h,
        out_disparity.data(),
        target_w,
        target_h);

    const auto t_prep_end = std::chrono::steady_clock::now();

    const float neon_ms =
        std::chrono::duration<float, std::milli>(t_after_neon - t_prep_start).count();
    const float total_ms =
        std::chrono::duration<float, std::milli>(t_prep_end - t_prep_start).count();
    LOGI("DepthEstimator::PreprocessAndPredictDisparity [neon_letterbox=%.2f ms, total=%.2f ms, src=%dx%d -> model=%dx%d -> dst=%dx%d]",
         neon_ms, total_ms, src_w, src_h, input_width_, input_height_, target_w, target_h);

    return true;
}

}  // namespace pocketscan

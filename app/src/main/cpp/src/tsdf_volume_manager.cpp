#include "tsdf_volume_manager.h"
#include "pocketscan_log.h"

#include <Eigen/SVD>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <queue>
#include <system_error>
#include <unordered_map>
#ifdef __ANDROID__
#include <unistd.h>
#endif

#define LOGI(...) POCKETSCAN_LOGI("PocketScanTSDF", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanTSDF", __VA_ARGS__)
#define LOGE(...) POCKETSCAN_LOGE("PocketScanTSDF", __VA_ARGS__)

namespace pocketscan {

size_t TsdfVolumeManager::GetDefaultMaxMemoryBytes() noexcept {
#ifdef __ANDROID__
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        const size_t total_ram =
            static_cast<size_t>(pages) * static_cast<size_t>(page_size);
        constexpr size_t kMinBudget = 384u * 1024u * 1024u;
        constexpr size_t kMaxBudget = 1024u * 1024u * 1024u;
        return std::clamp(total_ram / 8u, kMinBudget, kMaxBudget);
    }
    return 512u * 1024u * 1024u;
#else
    return 0u;
#endif
}

TsdfVolumeManager::TsdfVolumeManager(
    float voxel_length,
    float sdf_trunc,
    int volume_unit_resolution,
    int depth_sampling_stride)
    : voxel_length_(voxel_length),
      sdf_trunc_(sdf_trunc),
      volume_unit_resolution_(volume_unit_resolution),
      depth_sampling_stride_(depth_sampling_stride),
      volume_(std::make_unique<open3d::pipelines::integration::ScalableTSDFVolume>(
          static_cast<double>(voxel_length),
          static_cast<double>(sdf_trunc),
          open3d::pipelines::integration::TSDFVolumeColorType::RGB8,
          volume_unit_resolution,
          depth_sampling_stride)),
      roi_box_world_(
          Eigen::Vector3f(-1.5f, -1.5f, -1.5f),
          Eigen::Vector3f(1.5f, 1.5f, 1.5f)),
      max_memory_bytes_(GetDefaultMaxMemoryBytes()) {
    volume_->SetMaxMemoryBytes(max_memory_bytes_);
}

void TsdfVolumeManager::Reset() {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (volume_) {
        volume_->Reset();
    }
    keyframe_window_.clear();
    spatial_ref_bank_.clear();
    integrated_keyframe_count_ = 0;
    logged_memory_budget_reached_ = false;
    last_integration_latency_ms_ = 0.0;
    last_consistency_rejected_pixels_ = 0;
    last_roi_accepted_pixels_ = 0;
}

void TsdfVolumeManager::ConfigureVolume(
    float voxel_length,
    float sdf_trunc,
    int volume_unit_resolution,
    int depth_sampling_stride) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (voxel_length > 0.0f) {
        voxel_length_ = voxel_length;
    }
    if (sdf_trunc > 0.0f) {
        sdf_trunc_ = sdf_trunc;
    }
    if (volume_unit_resolution > 0) {
        volume_unit_resolution_ = volume_unit_resolution;
    }
    if (depth_sampling_stride > 0) {
        depth_sampling_stride_ = depth_sampling_stride;
    }
    volume_ = std::make_unique<open3d::pipelines::integration::ScalableTSDFVolume>(
        static_cast<double>(voxel_length_),
        static_cast<double>(sdf_trunc_),
        open3d::pipelines::integration::TSDFVolumeColorType::RGB8,
        volume_unit_resolution_,
        depth_sampling_stride_);
    volume_->SetMaxMemoryBytes(max_memory_bytes_);
    keyframe_window_.clear();
    spatial_ref_bank_.clear();
    integrated_keyframe_count_ = 0;
    logged_memory_budget_reached_ = false;
    last_integration_latency_ms_ = 0.0;
    last_consistency_rejected_pixels_ = 0;
    last_roi_accepted_pixels_ = 0;
}

void TsdfVolumeManager::SetRoiBoundingBox(const Eigen::AlignedBox3f& roi_box_world) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    roi_box_world_ = roi_box_world;
}

void TsdfVolumeManager::SetRoiBoundingBox(
    float min_x, float min_y, float min_z,
    float max_x, float max_y, float max_z) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    const Eigen::Vector3f lo(
        std::min(min_x, max_x),
        std::min(min_y, max_y),
        std::min(min_z, max_z));
    const Eigen::Vector3f hi(
        std::max(min_x, max_x),
        std::max(min_y, max_y),
        std::max(min_z, max_z));
    roi_box_world_ = Eigen::AlignedBox3f(lo, hi);
}

Eigen::AlignedBox3f TsdfVolumeManager::GetRoiBoundingBox() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return roi_box_world_;
}

void TsdfVolumeManager::SetRoiClippingEnabled(bool enabled) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    roi_clipping_enabled_ = enabled;
}

bool TsdfVolumeManager::IsRoiClippingEnabled() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return roi_clipping_enabled_;
}

void TsdfVolumeManager::SetMultiViewConsistencyEnabled(bool enabled) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    multi_view_consistency_enabled_ = enabled;
}

bool TsdfVolumeManager::IsMultiViewConsistencyEnabled() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return multi_view_consistency_enabled_;
}

void TsdfVolumeManager::SetConsistencyWindowSize(size_t window_size) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    consistency_window_size_ = std::max<size_t>(1, window_size);
    while (keyframe_window_.size() > consistency_window_size_) {
        keyframe_window_.pop_front();
    }
}

size_t TsdfVolumeManager::GetConsistencyWindowSize() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return consistency_window_size_;
}

void TsdfVolumeManager::SetMaxRelativeDepthDiff(float max_rel_diff) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    max_rel_depth_diff_ = std::max(0.0f, max_rel_diff);
}

float TsdfVolumeManager::GetMaxRelativeDepthDiff() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return max_rel_depth_diff_;
}

void TsdfVolumeManager::SetMaxIntegrationDepthM(float max_depth_m) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    max_integration_depth_m_ = std::clamp(max_depth_m, min_integration_depth_m_ + 0.10f, 6.0f);
}

float TsdfVolumeManager::GetMaxIntegrationDepthM() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return max_integration_depth_m_;
}

void TsdfVolumeManager::SetMinIntegrationDepthM(float min_depth_m) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    min_integration_depth_m_ = std::clamp(min_depth_m, 0.02f, max_integration_depth_m_ - 0.10f);
}

float TsdfVolumeManager::GetMinIntegrationDepthM() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return min_integration_depth_m_;
}

void TsdfVolumeManager::SetPostProcessConfig(const TsdfPostProcessConfig& config) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    post_process_config_ = config;
}

TsdfPostProcessConfig TsdfVolumeManager::GetPostProcessConfig() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return post_process_config_;
}

void TsdfVolumeManager::SetVolumeConfig(const TsdfVolumeConfig& config) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    min_integration_depth_m_ = std::clamp(
        config.min_integration_depth_m, 0.05f, std::min(1.00f, max_integration_depth_m_ - 0.10f));
    multi_view_consistency_enabled_ = config.multi_view_consistency_enabled;
    consistency_window_size_ = std::min<size_t>(config.consistency_window_size, 8u);
    while (keyframe_window_.size() > consistency_window_size_) {
        keyframe_window_.pop_front();
    }
    max_spatial_ref_bank_size_ = std::min<size_t>(config.max_spatial_ref_bank_size, 64u);
    if (spatial_ref_bank_.size() > max_spatial_ref_bank_size_) {
        spatial_ref_bank_.resize(max_spatial_ref_bank_size_);
    }
    max_rel_depth_diff_ = std::clamp(config.max_rel_depth_diff, 0.01f, 0.30f);
    consistency_far_depth_start_m_ = std::clamp(config.consistency_far_depth_start_m, 0.5f, 5.0f);
    consistency_far_depth_slope_per_m_ = std::clamp(config.consistency_far_depth_slope_per_m, 0.0f, 0.15f);
    consistency_far_depth_max_boost_ = std::clamp(config.consistency_far_depth_max_boost, 0.0f, 0.20f);
    extract_weight_low_kf_threshold_ = std::clamp(config.extract_weight_low_kf_threshold, 1, 100);
    extract_weight_mid_kf_threshold_ = std::clamp(
        config.extract_weight_mid_kf_threshold, extract_weight_low_kf_threshold_, 200);
    extract_weight_low_kf_ = std::clamp(config.extract_weight_low_kf, 0.05f, 2.0f);
    extract_weight_mid_kf_ = std::clamp(config.extract_weight_mid_kf, 0.05f, 2.0f);
    extract_weight_high_kf_ = std::clamp(config.extract_weight_high_kf, 0.05f, 2.0f);
    extract_weight_large_scene_ = std::clamp(config.extract_weight_large_scene, 0.05f, 2.0f);
}

TsdfVolumeConfig TsdfVolumeManager::GetVolumeConfig() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    TsdfVolumeConfig cfg;
    cfg.min_integration_depth_m = min_integration_depth_m_;
    cfg.multi_view_consistency_enabled = multi_view_consistency_enabled_;
    cfg.consistency_window_size = consistency_window_size_;
    cfg.max_spatial_ref_bank_size = max_spatial_ref_bank_size_;
    cfg.max_rel_depth_diff = max_rel_depth_diff_;
    cfg.consistency_far_depth_start_m = consistency_far_depth_start_m_;
    cfg.consistency_far_depth_slope_per_m = consistency_far_depth_slope_per_m_;
    cfg.consistency_far_depth_max_boost = consistency_far_depth_max_boost_;
    cfg.extract_weight_low_kf_threshold = extract_weight_low_kf_threshold_;
    cfg.extract_weight_mid_kf_threshold = extract_weight_mid_kf_threshold_;
    cfg.extract_weight_low_kf = extract_weight_low_kf_;
    cfg.extract_weight_mid_kf = extract_weight_mid_kf_;
    cfg.extract_weight_high_kf = extract_weight_high_kf_;
    cfg.extract_weight_large_scene = extract_weight_large_scene_;
    return cfg;
}

void TsdfVolumeManager::SetExtractionMethod(
    open3d::pipelines::integration::MeshExtractionMethod method) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    extraction_method_ = method;
}

open3d::pipelines::integration::MeshExtractionMethod TsdfVolumeManager::GetExtractionMethod() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return extraction_method_;
}

void TsdfVolumeManager::SetMaxMemoryBytes(size_t max_bytes) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    max_memory_bytes_ = max_bytes;
    if (volume_) {
        volume_->SetMaxMemoryBytes(max_bytes);
        if (!volume_->IsMemoryBudgetReached()) {
            logged_memory_budget_reached_ = false;
        }
    }
}

size_t TsdfVolumeManager::GetMaxMemoryBytes() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return max_memory_bytes_;
}

bool TsdfVolumeManager::IsMemoryBudgetReached() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return volume_ ? volume_->IsMemoryBudgetReached() : false;
}

float TsdfVolumeManager::SampleReferenceDepth(
    const float* depth_map,
    int width,
    int height,
    float u,
    float v) {
    if (depth_map == nullptr || width <= 0 || height <= 0) {
        return 0.0f;
    }
    if (u < 0.0f || u > static_cast<float>(width - 1) ||
        v < 0.0f || v > static_cast<float>(height - 1)) {
        return 0.0f;
    }

    const int u0 = static_cast<int>(std::floor(u));
    const int v0 = static_cast<int>(std::floor(v));
    const int u1 = std::min(u0 + 1, width - 1);
    const int v1 = std::min(v0 + 1, height - 1);

    const float d00 = depth_map[v0 * width + u0];
    const float d10 = depth_map[v0 * width + u1];
    const float d01 = depth_map[v1 * width + u0];
    const float d11 = depth_map[v1 * width + u1];

    // If all 4 bilinear neighbors are valid positive depths, bilinearly interpolate
    if (d00 > 0.0f && d10 > 0.0f && d01 > 0.0f && d11 > 0.0f) {
        const float du = u - static_cast<float>(u0);
        const float dv = v - static_cast<float>(v0);
        const float top = d00 * (1.0f - du) + d10 * du;
        const float bot = d01 * (1.0f - du) + d11 * du;
        return top * (1.0f - dv) + bot * dv;
    }

    // Fallback to nearest pixel if straddling a masked boundary
    const int un = std::clamp(static_cast<int>(std::lround(u)), 0, width - 1);
    const int vn = std::clamp(static_cast<int>(std::lround(v)), 0, height - 1);
    return depth_map[vn * width + un];
}

void TsdfVolumeManager::PrepareFilteredDepthBuffer(
    const float* in_metric_depth,
    int width,
    int height,
    const Intrinsics& K,
    const Eigen::Matrix4f& T_wc,
    const Eigen::AlignedBox3f& roi_box_world,
    const std::deque<MetricKeyframe>& reference_window,
    bool enable_consistency_check,
    float max_rel_depth_diff,
    float* out_filtered_depth,
    size_t* out_consistency_rejected_count,
    size_t* out_roi_accepted_count) const {
    std::vector<const MetricKeyframe*> ref_ptrs;
    ref_ptrs.reserve(reference_window.size());
    for (const auto& rk : reference_window) {
        ref_ptrs.push_back(&rk);
    }
    const size_t seq_ref_count = keyframe_window_.size();
    const size_t bank_ref_used = ref_ptrs.size() - seq_ref_count;

    PrepareFilteredDepthBufferRefs(
        in_metric_depth, width, height, K, T_wc, roi_box_world,
        ref_ptrs, enable_consistency_check, max_rel_depth_diff,
        out_filtered_depth, out_consistency_rejected_count, out_roi_accepted_count);
}

void TsdfVolumeManager::PrepareFilteredDepthBufferRefs(
    const float* in_metric_depth,
    int width,
    int height,
    const Intrinsics& K,
    const Eigen::Matrix4f& T_wc,
    const Eigen::AlignedBox3f& roi_box_world,
    const std::vector<const MetricKeyframe*>& reference_frames,
    bool enable_consistency_check,
    float max_rel_depth_diff,
    float* out_filtered_depth,
    size_t* out_consistency_rejected_count,
    size_t* out_roi_accepted_count) const {
    if (out_filtered_depth == nullptr || width <= 0 || height <= 0) {
        if (out_consistency_rejected_count) *out_consistency_rejected_count = 0;
        if (out_roi_accepted_count) *out_roi_accepted_count = 0;
        return;
    }

    if (in_metric_depth == nullptr || K.fx <= 0.0f || K.fy <= 0.0f) {
        std::fill(out_filtered_depth, out_filtered_depth + static_cast<size_t>(width) * height, 0.0f);
        if (out_consistency_rejected_count) *out_consistency_rejected_count = 0;
        if (out_roi_accepted_count) *out_roi_accepted_count = 0;
        return;
    }

    struct RefCameraData {
        Eigen::Matrix3f R_cw;
        Eigen::Vector3f t_cw;
        Eigen::Matrix3f R_wc;
        Eigen::Vector3f t_wc;
        Intrinsics K;
        const float* depth_ptr = nullptr;
    };

    std::vector<RefCameraData> refs;
    if (enable_consistency_check && !reference_frames.empty()) {
        refs.reserve(reference_frames.size());
        for (const MetricKeyframe* ref_ptr : reference_frames) {
            if (ref_ptr == nullptr) continue;
            const auto& ref_kf = *ref_ptr;
            if (ref_kf.metric_depth_m.empty() ||
                ref_kf.depth_intrinsics.width <= 0 ||
                ref_kf.depth_intrinsics.height <= 0 ||
                ref_kf.depth_intrinsics.fx <= 0.0f ||
                ref_kf.depth_intrinsics.fy <= 0.0f) {
                continue;
            }
            const Eigen::Matrix4f T_cw_ref = ref_kf.T_wc.inverse();
            refs.push_back({
                T_cw_ref.block<3, 3>(0, 0),
                T_cw_ref.block<3, 1>(0, 3),
                ref_kf.T_wc.block<3, 3>(0, 0),
                ref_kf.T_wc.block<3, 1>(0, 3),
                ref_kf.depth_intrinsics,
                ref_kf.metric_depth_m.data()
            });
        }
    }

    const Eigen::Matrix3f R_wc = T_wc.block<3, 3>(0, 0);
    const Eigen::Vector3f t_wc = T_wc.block<3, 1>(0, 3);
    const float inv_fx = 1.0f / K.fx;
    const float inv_fy = 1.0f / K.fy;
    const Eigen::Matrix3f R_cw = R_wc.transpose();
    const Eigen::Vector3f t_cw = -R_cw * t_wc;
    // Max pixel distance (in the current image) between pixel (u, v) and the reprojection
    // of the reference surface point for a "behind the reference surface" observation to
    // count as a genuine conflict rather than an occlusion (scaled from a 256 px base).
    const float occlusion_px_thresh =
        std::max(1.5f, 2.0f * static_cast<float>(width) / 256.0f);
    const float occlusion_px_thresh_sq = occlusion_px_thresh * occlusion_px_thresh;

    size_t consistency_rejected = 0;
    size_t roi_accepted = 0;

#pragma omp parallel for schedule(static) reduction(+:consistency_rejected, roi_accepted)
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const int idx = v * width + u;
            const float z = in_metric_depth[idx];

            // 1. Valid depth range filter: z in [min_integration_depth_m_, max_integration_depth_m_]
            if (!std::isfinite(z) || z < min_integration_depth_m_ || z > max_integration_depth_m_) {
                out_filtered_depth[idx] = 0.0f;
                continue;
            }

            // 2. Unproject pixel (u, v) to 3D world coordinates X_w = R_wc * p_c + t_wc
            const Eigen::Vector3f p_c(
                (static_cast<float>(u) - K.cx) * z * inv_fx,
                (static_cast<float>(v) - K.cy) * z * inv_fy,
                z);
            const Eigen::Vector3f X_w = R_wc * p_c + t_wc;

            // 3. 3D ROI Bounding Box filter (when enabled)
            if (roi_clipping_enabled_ && !roi_box_world.contains(X_w)) {
                out_filtered_depth[idx] = 0.0f;
                continue;
            }

            // 4. Multi-View Geometric Consistency Check against sliding window (k-1, k-2)
            bool is_consistent = true;
            if (enable_consistency_check && !refs.empty()) {
                for (const auto& ref : refs) {
                const Eigen::Vector3f X_c_ref = ref.R_cw * X_w + ref.t_cw;
                const float z_proj = X_c_ref.z();
                if (z_proj <= 0.05f) {
                    continue;
                }

                const float u_ref = (ref.K.fx * X_c_ref.x() / z_proj) + ref.K.cx;
                const float v_ref = (ref.K.fy * X_c_ref.y() / z_proj) + ref.K.cy;
                if (u_ref < 0.0f || u_ref >= static_cast<float>(ref.K.width - 1) ||
                    v_ref < 0.0f || v_ref >= static_cast<float>(ref.K.height - 1)) {
                    continue;
                }

                const float d_ref = SampleReferenceDepth(
                    ref.depth_ptr, ref.K.width, ref.K.height, u_ref, v_ref);
                if (d_ref <= 0.05f) {
                    continue;
                }

                // Slope-aware 1-px neighborhood interval (continuous surface guard <= 12%
                // so occlusion cliffs do not widen the interval on silhouettes).
                float d_ref_min = d_ref;
                float d_ref_max = d_ref;
                const int uc = static_cast<int>(std::lround(u_ref));
                const int vc = static_cast<int>(std::lround(v_ref));
                const int v_lo = std::max(0, vc - 1);
                const int v_hi = std::min(ref.K.height - 1, vc + 1);
                const int u_lo = std::max(0, uc - 1);
                const int u_hi = std::min(ref.K.width - 1, uc + 1);
                const float cont_tol = 0.12f * d_ref;
                for (int nv = v_lo; nv <= v_hi; ++nv) {
                    for (int nu = u_lo; nu <= u_hi; ++nu) {
                        const float d_nb = ref.depth_ptr[nv * ref.K.width + nu];
                        if (d_nb > 0.05f && std::abs(d_nb - d_ref) <= cont_tol) {
                            d_ref_min = std::min(d_ref_min, d_nb);
                            d_ref_max = std::max(d_ref_max, d_nb);
                        }
                    }
                }

                const float eff_max_rel =
                    max_rel_depth_diff +
                    std::clamp(
                        (z - consistency_far_depth_start_m_) * consistency_far_depth_slope_per_m_,
                        0.0f,
                        consistency_far_depth_max_boost_);
                const float rel_diff_min = (z_proj - d_ref_min) / d_ref_min;
                if (rel_diff_min < -eff_max_rel) {
                    // X_w lies in front of the surface the reference camera observed:
                    // a free-space violation, which occlusion cannot explain.
                    is_consistent = false;
                    break;
                }
                const float rel_diff_max = (z_proj - d_ref_max) / d_ref_max;
                if (rel_diff_max > eff_max_rel) {
                    // X_w lies behind the reference surface. That is either a depth
                    // error or a surface that was simply occluded in the reference view
                    // (e.g. table revealed past an object's silhouette while orbiting).
                    // Disambiguate by reprojecting the reference surface point into the
                    // current view: only if it lands on this same pixel does the current
                    // camera "see through" an observed surface.
                    const Eigen::Vector3f p_ref_c(
                        (u_ref - ref.K.cx) * d_ref / ref.K.fx,
                        (v_ref - ref.K.cy) * d_ref / ref.K.fy,
                        d_ref);
                    const Eigen::Vector3f p_cur_c = R_cw * (ref.R_wc * p_ref_c + ref.t_wc) + t_cw;
                    if (p_cur_c.z() > 0.05f) {
                        const float du = (K.fx * p_cur_c.x() / p_cur_c.z() + K.cx) - static_cast<float>(u);
                        const float dv = (K.fy * p_cur_c.y() / p_cur_c.z() + K.cy) - static_cast<float>(v);
                        if (du * du + dv * dv <= occlusion_px_thresh_sq) {
                            is_consistent = false;
                            break;
                        }
                    }
                }
            }
            }

            if (!is_consistent) {
                out_filtered_depth[idx] = 0.0f;
                ++consistency_rejected;
                continue;
            }

            out_filtered_depth[idx] = z;
            ++roi_accepted;
        }
    }

    if (out_consistency_rejected_count) {
        *out_consistency_rejected_count = consistency_rejected;
    }
    if (out_roi_accepted_count) {
        *out_roi_accepted_count = roi_accepted;
    }
}

void TsdfVolumeManager::IntegrateKeyframe(
    const uint8_t* rgb_data,
    const float* metric_depth_data,
    int width,
    int height,
    const Intrinsics& K,
    const Eigen::Matrix4f& T_wc,
    const Eigen::AlignedBox3f& roi_box_world,
    float frame_weight) {
    if (metric_depth_data == nullptr || width <= 0 || height <= 0 || K.fx <= 0.0f || K.fy <= 0.0f) {
        return;
    }

    const auto t_start = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(volume_mutex_);

    // Populate RGBDImage directly without an intermediate Image->RGBDImage double-copy.
    open3d::geometry::RGBDImage rgbd;
    rgbd.color_.Prepare(width, height, 3, 1);
    if (rgb_data != nullptr) {
        std::memcpy(
            rgbd.color_.data_.data(),
            rgb_data,
            static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
    }

    rgbd.depth_.Prepare(width, height, 1, 4);  // Float32 in meters
    float* depth_ptr = reinterpret_cast<float*>(rgbd.depth_.data_.data());

    size_t consistency_rejected = 0;
    size_t roi_accepted = 0;
    std::vector<const MetricKeyframe*> ref_ptrs;
    ref_ptrs.reserve(keyframe_window_.size() + 2);
    for (const auto& rk : keyframe_window_) {
        ref_ptrs.push_back(&rk);
    }
    if (multi_view_consistency_enabled_ && !spatial_ref_bank_.empty()) {
        const Eigen::Vector3f cur_pos = T_wc.block<3, 1>(0, 3);
        const Eigen::Vector3f cur_fwd = T_wc.block<3, 1>(0, 2);
        const float min_ref_conf = std::max(0.50f, frame_weight);
        std::vector<std::pair<float, const MetricKeyframe*>> cands;
        cands.reserve(spatial_ref_bank_.size());
        for (const auto& ref : spatial_ref_bank_) {
            if (integrated_keyframe_count_ < static_cast<int>(ref.frame_id) + 4) continue;
            if (ref.alignment_confidence < min_ref_conf) continue;
            const Eigen::Vector3f ref_pos = ref.T_wc.block<3, 1>(0, 3);
            const Eigen::Vector3f ref_fwd = ref.T_wc.block<3, 1>(0, 2);
            if (cur_fwd.dot(ref_fwd) <= 0.25f) continue;
            const float dist = (cur_pos - ref_pos).norm();
            if (dist > 2.5f) continue;
            cands.emplace_back(dist, &ref);
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        const size_t n_add = std::min<size_t>(2, cands.size());
        for (size_t i = 0; i < n_add; ++i) {
            ref_ptrs.push_back(cands[i].second);
        }
    }

    const size_t seq_ref_count = keyframe_window_.size();
    const size_t bank_ref_used = ref_ptrs.size() - seq_ref_count;

    PrepareFilteredDepthBufferRefs(
        metric_depth_data,
        width,
        height,
        K,
        T_wc,
        roi_box_world,
        ref_ptrs,
        multi_view_consistency_enabled_,
        max_rel_depth_diff_,
        depth_ptr,
        &consistency_rejected,
        &roi_accepted);

    open3d::camera::PinholeCameraIntrinsic intrinsic(
        width, height, K.fx, K.fy, K.cx, K.cy);

    // Open3D Integrate expects Extrinsic = World-to-Camera (T_cw = T_wc^-1) in double precision
    const Eigen::Matrix4d extrinsic_T_cw = T_wc.cast<double>().inverse();
    volume_->Integrate(rgbd, intrinsic, extrinsic_T_cw, frame_weight);
    if (volume_->IsMemoryBudgetReached() && !logged_memory_budget_reached_) {
        logged_memory_budget_reached_ = true;
        LOGW("Integrate #%d: TSDF memory budget reached (blocks=%zu, alloc=%.1fMB, limit=%.1fMB, slabs=%zu); "
             "continuing to refine existing blocks without allocating new ones",
             integrated_keyframe_count_,
             volume_->AllocatedBlockCount(),
             static_cast<double>(volume_->AllocatedBytesEstimate()) / (1024.0 * 1024.0),
             static_cast<double>(max_memory_bytes_) / (1024.0 * 1024.0),
             volume_->SlabCount());
    }

    // Maintain lightweight depth-only spatial reference bank for non-sequential consistency
    if (frame_weight >= 0.45f && roi_accepted > 0 && spatial_ref_bank_.size() < max_spatial_ref_bank_size_) {
        bool spaced = spatial_ref_bank_.empty();
        if (!spaced) {
            const auto& last_ref = spatial_ref_bank_.back();
            const float trans_delta = (T_wc.block<3, 1>(0, 3) - last_ref.T_wc.block<3, 1>(0, 3)).norm();
            const float fwd_dot = T_wc.block<3, 1>(0, 2).dot(last_ref.T_wc.block<3, 1>(0, 2));
            spaced = (trans_delta >= 0.20f) || (fwd_dot < 0.94f);
        }
        if (spaced) {
            MetricKeyframe bank_kf;
            bank_kf.frame_id = static_cast<uint64_t>(integrated_keyframe_count_);
            bank_kf.T_wc = T_wc;
            bank_kf.depth_intrinsics = K;
            bank_kf.depth_intrinsics.width = width;
            bank_kf.depth_intrinsics.height = height;
            bank_kf.alignment_confidence = frame_weight;
            const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
            bank_kf.metric_depth_m.assign(depth_ptr, depth_ptr + n_px);
            spatial_ref_bank_.push_back(std::move(bank_kf));
        }
    }

    // Update sliding window of last M = 2 integrated keyframes
    MetricKeyframe stored_kf;
    stored_kf.frame_id = static_cast<uint64_t>(integrated_keyframe_count_);
    stored_kf.T_wc = T_wc;
    stored_kf.depth_intrinsics = K;
    stored_kf.depth_intrinsics.width = width;
    stored_kf.depth_intrinsics.height = height;
    stored_kf.alignment_confidence = frame_weight;
    const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    stored_kf.metric_depth_m.assign(depth_ptr, depth_ptr + num_pixels);
    if (rgb_data != nullptr) {
        stored_kf.rgb_aligned.assign(rgb_data, rgb_data + num_pixels * 3u);
    }

    keyframe_window_.push_back(std::move(stored_kf));
    while (keyframe_window_.size() > consistency_window_size_) {
        keyframe_window_.pop_front();
    }

    ++integrated_keyframe_count_;
    last_consistency_rejected_pixels_ = consistency_rejected;
    last_roi_accepted_pixels_ = roi_accepted;

    const auto t_end = std::chrono::steady_clock::now();
    last_integration_latency_ms_ =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const size_t total_px = roi_accepted + consistency_rejected;
    const float cons_rej_pct = total_px > 0
        ? (100.0f * static_cast<float>(consistency_rejected) / static_cast<float>(total_px))
        : 0.0f;
    LOGI("Integrate #%d: w=%.2f, %dx%d, roi_acc=%zu, cons_rej=%zu(%.1f%%), refs=%zu(seq=%zu,bank=%zu/%zu), blocks=%zu(%.1fMB), %.1fms",
         integrated_keyframe_count_ - 1, frame_weight, width, height,
         roi_accepted, consistency_rejected, cons_rej_pct,
         ref_ptrs.size(), seq_ref_count, bank_ref_used, spatial_ref_bank_.size(),
         volume_->AllocatedBlockCount(),
         static_cast<double>(volume_->AllocatedBytesEstimate()) / (1024.0 * 1024.0),
         last_integration_latency_ms_);
}

void TsdfVolumeManager::IntegrateKeyframe(
    const uint8_t* rgb_data,
    const float* metric_depth_data,
    int width,
    int height,
    const Intrinsics& K,
    const Eigen::Matrix4f& T_wc,
    float frame_weight) {
    Eigen::AlignedBox3f roi_snapshot;
    {
        std::lock_guard<std::mutex> lock(volume_mutex_);
        roi_snapshot = roi_box_world_;
    }
    IntegrateKeyframe(rgb_data, metric_depth_data, width, height, K, T_wc, roi_snapshot, frame_weight);
}

void TsdfVolumeManager::IntegrateKeyframe(const MetricKeyframe& keyframe) {
    if (keyframe.metric_depth_m.empty()) {
        return;
    }
    const int width = keyframe.depth_intrinsics.width;
    const int height = keyframe.depth_intrinsics.height;
    if (width <= 0 || height <= 0) {
        return;
    }
    const uint8_t* rgb_ptr =
        keyframe.rgb_aligned.empty() ? nullptr : keyframe.rgb_aligned.data();
    IntegrateKeyframe(
        rgb_ptr,
        keyframe.metric_depth_m.data(),
        width,
        height,
        keyframe.depth_intrinsics,
        keyframe.T_wc,
        keyframe.alignment_confidence);
}

namespace {
float ComputeAdaptiveMinExtractWeight(
    int integrated_keyframe_count,
    float max_integration_depth_m,
    int low_kf_threshold,
    int mid_kf_threshold,
    float low_kf_weight,
    float mid_kf_weight,
    float high_kf_weight,
    float large_scene_weight) {
    if (max_integration_depth_m > TsdfVolumeManager::kDefaultMaxIntegrationDepthM) {
        return (integrated_keyframe_count < low_kf_threshold)
            ? low_kf_weight
            : large_scene_weight;
    }
    if (integrated_keyframe_count < low_kf_threshold) {
        return low_kf_weight;
    }
    if (integrated_keyframe_count < mid_kf_threshold) {
        return mid_kf_weight;
    }
    return high_kf_weight;
}
}  // namespace

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::ExtractTriangleMesh() {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        return nullptr;
    }
    return volume_->ExtractTriangleMesh(
        extraction_method_,
        ComputeAdaptiveMinExtractWeight(
            integrated_keyframe_count_,
            max_integration_depth_m_,
            extract_weight_low_kf_threshold_,
            extract_weight_mid_kf_threshold_,
            extract_weight_low_kf_,
            extract_weight_mid_kf_,
            extract_weight_high_kf_,
            extract_weight_large_scene_));
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::ExtractTriangleMesh(
    open3d::pipelines::integration::MeshExtractionMethod method,
    int voxel_stride) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        return nullptr;
    }
    return volume_->ExtractTriangleMesh(
        method,
        ComputeAdaptiveMinExtractWeight(
            integrated_keyframe_count_,
            max_integration_depth_m_,
            extract_weight_low_kf_threshold_,
            extract_weight_mid_kf_threshold_,
            extract_weight_low_kf_,
            extract_weight_mid_kf_,
            extract_weight_high_kf_,
            extract_weight_large_scene_),
        voxel_stride);
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::ExtractPreviewTriangleMesh(
    int* out_stride) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        if (out_stride) *out_stride = 1;
        return nullptr;
    }
    const size_t blocks = volume_->AllocatedBlockCount();
    const size_t res = static_cast<size_t>(std::max(1, volume_->VolumeUnitResolution()));
    const size_t allocated_voxels = blocks * res * res * res;
    int stride = 1;
    if (allocated_voxels < 256u * 4096u) {
        stride = 1;
    } else if (allocated_voxels < 4000u * 4096u) {
        stride = 2;
    } else {
        stride = (sdf_trunc_ >= 3.5f * voxel_length_) ? 4 : 2;
    }
    if (out_stride) *out_stride = stride;
    return volume_->ExtractTriangleMesh(
        open3d::pipelines::integration::MeshExtractionMethod::SurfaceNets,
        ComputeAdaptiveMinExtractWeight(
            integrated_keyframe_count_,
            max_integration_depth_m_,
            extract_weight_low_kf_threshold_,
            extract_weight_mid_kf_threshold_,
            extract_weight_low_kf_,
            extract_weight_mid_kf_,
            extract_weight_high_kf_,
            extract_weight_large_scene_),
        stride);
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::PostProcessMesh(
    std::shared_ptr<open3d::geometry::TriangleMesh> mesh,
    size_t max_triangles) {
    TsdfPostProcessConfig cfg;
    cfg.max_mesh_triangles = (max_triangles > 0) ? max_triangles : kDefaultMaxMeshTriangles;
    if (max_triangles > 0 && max_triangles != kDefaultMaxMeshTriangles) {
        cfg.enable_area_scaled_triangle_budget = false;
    }
    return PostProcessMesh(std::move(mesh), cfg);
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::PostProcessMesh(
    std::shared_ptr<open3d::geometry::TriangleMesh> mesh,
    const TsdfPostProcessConfig& config,
    const std::vector<MetricKeyframe>* keyframes,
    const open3d::geometry::TriangleMesh* cached_envelope,
    std::shared_ptr<open3d::geometry::TriangleMesh>* out_built_envelope,
    bool roi_enabled,
    const Eigen::AlignedBox3f* roi_box) {
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        return mesh;
    }

    const auto t_pp_start = std::chrono::steady_clock::now();
    const size_t raw_verts = mesh->vertices_.size();
    const size_t raw_tris = mesh->triangles_.size();
    LOGI("PostProcessMesh start: raw=(%zu verts, %zu tris), export_mode=%d, smooth_mode=%d, max_tris=%zu, kfs=%zu, cached_env=%d, roi=%d, rss=%.1fMB",
         raw_verts, raw_tris,
         static_cast<int>(config.export_options.mode),
         static_cast<int>(config.smoothing_mode),
         config.max_mesh_triangles,
         keyframes ? keyframes->size() : 0u,
         cached_envelope ? 1 : 0,
         roi_enabled ? 1 : 0,
         pocketscan::log::GetProcessRssMb());

    // Stage 1 — Topology Cleanup: weld duplicate vertices & remove degenerate triangles
    const auto t_clean_start = std::chrono::steady_clock::now();
    mesh->RemoveDuplicatedVertices();
    mesh->RemoveDegenerateTriangles();
    mesh->RemoveUnreferencedVertices();
    const double clean_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_clean_start).count();
    LOGI("PostProcessMesh stage1 cleanup: (%zu -> %zu verts, %zu -> %zu tris) in %.1fms",
         raw_verts, mesh->vertices_.size(), raw_tris, mesh->triangles_.size(), clean_ms);
    if (mesh->vertices_.empty() || mesh->triangles_.empty()) {
        LOGW("PostProcessMesh: empty after topology cleanup");
        return mesh;
    }

    // Stage 2 — Connected-Component Floating Island Removal
    const auto t_island_start = std::chrono::steady_clock::now();
    auto [cluster_indices, cluster_n_triangles, cluster_area] =
        mesh->ClusterConnectedTriangles();

    size_t removed_island_tris = 0;
    size_t min_cluster_triangles = 0;
    if (!cluster_n_triangles.empty()) {
        const size_t max_tri = *std::max_element(cluster_n_triangles.begin(), cluster_n_triangles.end());
        // Remove tiny floating debris while preserving real furniture/wall sub-structures
        // on large room meshes.
        const size_t divisor = std::max<size_t>(1, config.cluster_removal_max_tri_divisor);
        min_cluster_triangles = std::min<size_t>(
            config.max_cluster_removal_triangles,
            std::max<size_t>(config.min_cluster_removal_triangles, max_tri / divisor));

        std::vector<size_t> triangles_to_remove;
        for (size_t i = 0; i < cluster_indices.size(); ++i) {
            const size_t cluster_id = static_cast<size_t>(cluster_indices[i]);
            if (cluster_n_triangles[cluster_id] < min_cluster_triangles) {
                triangles_to_remove.push_back(i);
            }
        }
        removed_island_tris = triangles_to_remove.size();
        if (!triangles_to_remove.empty()) {
            mesh->RemoveTrianglesByIndex(triangles_to_remove);
            mesh->RemoveUnreferencedVertices();
        }
    }
    const double island_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_island_start).count();
    LOGI("PostProcessMesh stage2 islands: (%zu verts, %zu tris), clusters=%zu, min_cluster_tris=%zu, removed_tris=%zu in %.1fms",
         mesh->vertices_.size(), mesh->triangles_.size(),
         cluster_n_triangles.size(), min_cluster_triangles, removed_island_tris, island_ms);
    if (mesh->vertices_.empty() || mesh->triangles_.empty()) {
        LOGW("PostProcessMesh: empty after island removal");
        return mesh;
    }

    // Stage 3 & Stage 4 — Dispatch via MeshReconstructorRegistry
    MeshExportContext ctx;
    ctx.options = config.export_options;
    ctx.smoothing.mode = config.smoothing_mode;
    ctx.smoothing.taubin_iterations = config.taubin_iterations;
    ctx.smoothing.taubin_lambda = config.taubin_lambda;
    ctx.smoothing.taubin_mu = config.taubin_mu;
    ctx.smoothing.bilaplacian_iterations = config.bilaplacian_iterations;
    ctx.smoothing.bilaplacian_lambda = config.bilaplacian_lambda;
    ctx.smoothing.sd_outer_iterations = config.sd_outer_iterations;
    ctx.smoothing.sd_lambda = config.sd_lambda;
    ctx.smoothing.sd_eta = config.sd_eta;
    ctx.smoothing.sd_mu = config.sd_mu;
    ctx.smoothing.sd_nu = config.sd_nu;
    ctx.smoothing.sd_vertex_update_iterations = config.sd_vertex_update_iterations;
    ctx.smoothing.sd_closeness_weight = config.sd_closeness_weight;
    ctx.max_triangles = config.max_mesh_triangles;
    if (config.enable_area_scaled_triangle_budget &&
        config.max_area_scaled_triangles > config.max_mesh_triangles) {
        double area_m2 = 0.0;
        for (const auto& tri : mesh->triangles_) {
            const Eigen::Vector3d& v0 = mesh->vertices_[static_cast<size_t>(tri(0))];
            const Eigen::Vector3d& v1 = mesh->vertices_[static_cast<size_t>(tri(1))];
            const Eigen::Vector3d& v2 = mesh->vertices_[static_cast<size_t>(tri(2))];
            area_m2 += 0.5 * (v1 - v0).cross(v2 - v0).norm();
        }
        const double area_span_m2 = config.area_scale_max_m2 - config.area_scale_min_m2;
        const double t = (area_span_m2 > 1e-6)
            ? std::clamp((area_m2 - config.area_scale_min_m2) / area_span_m2, 0.0, 1.0)
            : ((area_m2 >= config.area_scale_max_m2) ? 1.0 : 0.0);
        ctx.max_triangles = static_cast<size_t>(std::lround(
            static_cast<double>(config.max_mesh_triangles) +
            t * static_cast<double>(config.max_area_scaled_triangles - config.max_mesh_triangles)));
    }
    ctx.keyframes = keyframes;
    ctx.cached_envelope = cached_envelope;
    ctx.out_built_envelope = out_built_envelope;
    ctx.roi_enabled = roi_enabled;
    ctx.roi_box = roi_box;

    auto reconstructor = MeshReconstructorRegistry::Default().Find(ctx.options.mode);
    const char* mode_name = reconstructor ? reconstructor->Name() : "StandardTsdf";
    LOGI("PostProcessMesh stage3+4 dispatch: mode=%s, smooth_mode=%d, max_tris=%zu, kfs=%zu, cached_env=%d, roi=%d",
         mode_name, static_cast<int>(ctx.smoothing.mode), ctx.max_triangles,
         ctx.keyframes ? ctx.keyframes->size() : 0u,
         ctx.cached_envelope ? 1 : 0,
         ctx.roi_enabled ? 1 : 0);
    mesh = MeshReconstructorRegistry::Default().Reconstruct(std::move(mesh), ctx);
    const MeshWatertightStats final_topo =
        mesh ? InspectMeshTopology(*mesh) : MeshWatertightStats{};
    LOGI("PostProcessMesh done (%s) in %.1fms: (%zu verts, %zu tris), watertight=%d, boundary=%zu, non_manifold=%zu, rss=%.1fMB",
         mode_name,
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp_start).count(),
         mesh ? mesh->vertices_.size() : 0u,
         mesh ? mesh->triangles_.size() : 0u,
         final_topo.is_watertight ? 1 : 0,
         final_topo.boundary_edge_count,
         final_topo.non_manifold_edge_count,
         pocketscan::log::GetProcessRssMb());

    return mesh;
}

void TsdfVolumeManager::ApplyBiLaplacianSmoothing(
    open3d::geometry::TriangleMesh& mesh,
    int iterations,
    double lambda) {
    pocketscan::ApplyBiLaplacianSmoothing(mesh, iterations, lambda);
}

void TsdfVolumeManager::ApplySdNormalFiltering(
    open3d::geometry::TriangleMesh& mesh,
    const TsdfPostProcessConfig& config) {
    MeshSmoothingOptions opts;
    opts.mode = config.smoothing_mode;
    opts.taubin_iterations = config.taubin_iterations;
    opts.taubin_lambda = config.taubin_lambda;
    opts.taubin_mu = config.taubin_mu;
    opts.bilaplacian_iterations = config.bilaplacian_iterations;
    opts.bilaplacian_lambda = config.bilaplacian_lambda;
    opts.sd_outer_iterations = config.sd_outer_iterations;
    opts.sd_lambda = config.sd_lambda;
    opts.sd_eta = config.sd_eta;
    opts.sd_mu = config.sd_mu;
    opts.sd_nu = config.sd_nu;
    opts.sd_vertex_update_iterations = config.sd_vertex_update_iterations;
    opts.sd_closeness_weight = config.sd_closeness_weight;
    pocketscan::ApplySdNormalFiltering(mesh, opts);
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::ExtractPostProcessedMesh(
    size_t max_triangles) {
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh;
    TsdfPostProcessConfig cfg;
    {
        std::lock_guard<std::mutex> lock(volume_mutex_);
        if (!volume_) {
            return nullptr;
        }
        cfg = post_process_config_;
        raw_mesh = volume_->ExtractTriangleMesh(
            extraction_method_,
            ComputeAdaptiveMinExtractWeight(
                integrated_keyframe_count_,
                max_integration_depth_m_,
                extract_weight_low_kf_threshold_,
                extract_weight_mid_kf_threshold_,
                extract_weight_low_kf_,
                extract_weight_mid_kf_,
                extract_weight_high_kf_,
                extract_weight_large_scene_));
    }
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        return raw_mesh;
    }
    if (max_triangles > 0 && max_triangles != kDefaultMaxMeshTriangles) {
        cfg.max_mesh_triangles = max_triangles;
        cfg.enable_area_scaled_triangle_budget = false;
    }
    return PostProcessMesh(std::move(raw_mesh), cfg);
}

namespace {
MeshExportResult WritePostProcessedMeshFiles(
    const std::shared_ptr<open3d::geometry::TriangleMesh>& mesh,
    const std::string& output_glb_path,
    const std::string& output_obj_path) {
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        LOGW("WritePostProcessedMeshFiles: empty mesh (glb=\"%s\", obj=\"%s\")",
             output_glb_path.c_str(), output_obj_path.c_str());
        return {false, 0, 0, "Empty TSDF volume", false, 0};
    }

    auto ensure_parent_dir = [](const std::string& file_path) {
        const std::filesystem::path p(file_path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
    };

    auto get_file_kb = [](const std::string& file_path) -> double {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(file_path, ec);
        return ec ? -1.0 : (static_cast<double>(sz) / 1024.0);
    };

    const MeshWatertightStats topo = InspectMeshTopology(*mesh);

    bool glb_ok = true;
    double glb_ms = 0.0;
    double glb_kb = 0.0;
    if (!output_glb_path.empty()) {
        ensure_parent_dir(output_glb_path);
        const auto t0 = std::chrono::steady_clock::now();
        glb_ok = open3d::io::WriteTriangleMesh(
            output_glb_path,
            *mesh,
            /*write_ascii=*/false,
            /*compressed=*/false,
            /*write_vertex_normals=*/true,
            /*write_vertex_colors=*/true,
            /*write_triangle_uvs=*/true,
            /*print_progress=*/false,
            /*double_sided=*/!topo.is_watertight);
        glb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (glb_ok) {
            glb_kb = get_file_kb(output_glb_path);
        } else {
            LOGE("WritePostProcessedMeshFiles: failed to write GLB \"%s\"", output_glb_path.c_str());
        }
    }

    bool obj_ok = true;
    double obj_ms = 0.0;
    double obj_kb = 0.0;
    if (!output_obj_path.empty()) {
        ensure_parent_dir(output_obj_path);
        const auto t0 = std::chrono::steady_clock::now();
        obj_ok = open3d::io::WriteTriangleMesh(
            output_obj_path,
            *mesh,
            /*write_ascii=*/true,
            /*compressed=*/false,
            /*write_vertex_normals=*/true,
            /*write_vertex_colors=*/true);
        obj_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (obj_ok) {
            obj_kb = get_file_kb(output_obj_path);
        } else {
            LOGE("WritePostProcessedMeshFiles: failed to write OBJ \"%s\"", output_obj_path.c_str());
        }
    }

    LOGI("WritePostProcessedMeshFiles: glb=(ok=%d, %.1fKB, %.1fms), obj=(ok=%d, %.1fKB, %.1fms), "
         "double_sided=%d, watertight=%d, boundary=%zu, non_manifold=%zu",
         glb_ok ? 1 : 0, glb_kb, glb_ms,
         obj_ok ? 1 : 0, obj_kb, obj_ms,
         !topo.is_watertight ? 1 : 0,
         topo.is_watertight ? 1 : 0,
         topo.boundary_edge_count,
         topo.non_manifold_edge_count);

    if (!glb_ok || !obj_ok) {
        return {
            false,
            static_cast<int>(mesh->vertices_.size()),
            static_cast<int>(mesh->triangles_.size()),
            "Failed to write mesh output file",
            topo.is_watertight,
            static_cast<int>(topo.boundary_edge_count)
        };
    }

    return {
        true,
        static_cast<int>(mesh->vertices_.size()),
        static_cast<int>(mesh->triangles_.size()),
        "",
        topo.is_watertight,
        static_cast<int>(topo.boundary_edge_count)
    };
}
}  // namespace

MeshExportResult TsdfVolumeManager::ExtractAndExportMesh(
    const std::string& output_glb_path,
    const std::string& output_obj_path,
    size_t max_triangles,
    const std::string& raw_mesh_cache_path,
    const std::vector<MetricKeyframe>* keyframes) {
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh;
    TsdfPostProcessConfig cfg;
    bool roi_enabled_snap = false;
    Eigen::AlignedBox3f roi_box_snap;
    const auto t_extract_start = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(volume_mutex_);
        if (!volume_) {
            LOGW("ExtractAndExportMesh: TSDF volume is not initialized");
            return {false, 0, 0, "TSDF volume is not initialized", false, 0};
        }
        cfg = post_process_config_;
        roi_enabled_snap = roi_clipping_enabled_;
        roi_box_snap = roi_box_world_;
        LOGI("ExtractTriangleMesh start: extractor=%d, blocks=%zu, alloc_mb=%.1f, integrated_kfs=%d, roi=%d, kfs_for_export=%zu, rss=%.1fMB",
             static_cast<int>(extraction_method_),
             volume_->AllocatedBlockCount(),
             static_cast<double>(volume_->AllocatedBytesEstimate()) / (1024.0 * 1024.0),
             integrated_keyframe_count_,
             roi_enabled_snap ? 1 : 0,
             keyframes ? keyframes->size() : 0u,
             pocketscan::log::GetProcessRssMb());
        raw_mesh = volume_->ExtractTriangleMesh(
            extraction_method_,
            ComputeAdaptiveMinExtractWeight(
                integrated_keyframe_count_,
                max_integration_depth_m_,
                extract_weight_low_kf_threshold_,
                extract_weight_mid_kf_threshold_,
                extract_weight_low_kf_,
                extract_weight_mid_kf_,
                extract_weight_high_kf_,
                extract_weight_large_scene_));
    }
    const double extract_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_extract_start).count();
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        LOGW("ExtractTriangleMesh: empty TSDF volume (%.1fms)", extract_ms);
        return {false, 0, 0, "Empty TSDF volume", false, 0};
    }
    LOGI("ExtractTriangleMesh: raw_verts=%zu, raw_tris=%zu, %.1fms",
         raw_mesh->vertices_.size(), raw_mesh->triangles_.size(), extract_ms);
    bool raw_saved = false;
    if (!raw_mesh_cache_path.empty()) {
        const std::filesystem::path p(raw_mesh_cache_path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        const auto t_cache_start = std::chrono::steady_clock::now();
        raw_saved = SaveRawMeshBinary(raw_mesh_cache_path, *raw_mesh);
        const double raw_cache_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cache_start).count();
        std::error_code ec;
        const auto raw_sz = raw_saved ? std::filesystem::file_size(raw_mesh_cache_path, ec) : 0u;
        LOGI("ExtractAndExportMesh raw cache: path=\"%s\", ok=%d, %.1fKB, %.1fms",
             raw_mesh_cache_path.c_str(), raw_saved ? 1 : 0,
             static_cast<double>(raw_sz) / 1024.0, raw_cache_ms);
        if (keyframes != nullptr && !keyframes->empty()) {
            const auto t_cam_start = std::chrono::steady_clock::now();
            const bool cam_saved = SaveCameraVisibilitySidecar(
                raw_mesh_cache_path + ".cam", *keyframes, roi_enabled_snap, roi_box_snap);
            const double cam_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cam_start).count();
            LOGI("ExtractAndExportMesh cam sidecar: ok=%d, %.1fms", cam_saved ? 1 : 0, cam_ms);
        }
    }
    if (max_triangles > 0 && max_triangles != kDefaultMaxMeshTriangles) {
        cfg.max_mesh_triangles = max_triangles;
        cfg.enable_area_scaled_triangle_budget = false;
    }
    std::shared_ptr<open3d::geometry::TriangleMesh> built_env;
    auto mesh = PostProcessMesh(
        std::move(raw_mesh), cfg, keyframes, nullptr, &built_env,
        roi_enabled_snap, &roi_box_snap);
    if (!raw_mesh_cache_path.empty()) {
        if (!built_env && raw_saved &&
            cfg.export_options.mode != MeshExportMode::kTabletopSolid &&
            keyframes != nullptr && !keyframes->empty()) {
            // Reload raw mesh from disk cache after PostProcessMesh completes so we do not
            // hold a duplicate 1M+ triangle mesh in RAM alongside QEM decimation structures.
            auto raw_copy_for_env = LoadRawMeshBinary(raw_mesh_cache_path);
            if (raw_copy_for_env && !raw_copy_for_env->vertices_.empty() &&
                !raw_copy_for_env->triangles_.empty()) {
                const auto t_env_start = std::chrono::steady_clock::now();
                raw_copy_for_env->RemoveDuplicatedVertices();
                raw_copy_for_env->RemoveDegenerateTriangles();
                raw_copy_for_env->RemoveUnreferencedVertices();
                raw_copy_for_env->ComputeVertexNormals(true);
                SupportPlaneResult plane;
                if (cfg.export_options.auto_remove_tabletop) {
                    plane = DetectHorizontalSupportPlane(*raw_copy_for_env);
                    if (plane.found) {
                        RemoveSupportPlaneAndKeepObjects(*raw_copy_for_env, plane);
                    }
                }
                built_env = BuildVisibilityEnvelopeMesh(
                    *raw_copy_for_env, *keyframes, plane.found ? &plane : nullptr, /*max_grid_dim=*/48);
                const double env_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_env_start).count();
                LOGI("ExtractAndExportMesh fallback envelope built in %.1fms: (%zu verts, %zu tris)",
                     env_ms,
                     built_env ? built_env->vertices_.size() : 0u,
                     built_env ? built_env->triangles_.size() : 0u);
            }
        }
        if (built_env && !built_env->vertices_.empty() && !built_env->triangles_.empty()) {
            const bool env_saved = SaveRawMeshBinary(raw_mesh_cache_path + ".env", *built_env);
            LOGI("ExtractAndExportMesh env sidecar saved: ok=%d", env_saved ? 1 : 0);
        }
    }
    const auto t_write_start = std::chrono::steady_clock::now();
    const MeshExportResult res = WritePostProcessedMeshFiles(mesh, output_glb_path, output_obj_path);
    const double write_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_write_start).count();
    LOGI("WritePostProcessedMeshFiles total: success=%d, watertight=%d, boundary=%d, %.1fms",
         res.success ? 1 : 0, res.is_watertight ? 1 : 0, res.boundary_edge_count, write_ms);
    return res;
}

MeshExportResult TsdfVolumeManager::ReprocessRawMeshAndExport(
    const std::string& raw_mesh_path,
    const std::string& output_glb_path,
    const std::string& output_obj_path,
    const TsdfPostProcessConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    LOGI("ReprocessRawMeshAndExport start: raw=\"%s\", glb=\"%s\", obj=\"%s\", export_mode=%d, smooth_mode=%d, max_tris=%zu, rss=%.1fMB",
         raw_mesh_path.c_str(), output_glb_path.c_str(), output_obj_path.c_str(),
         static_cast<int>(config.export_options.mode),
         static_cast<int>(config.smoothing_mode),
         config.max_mesh_triangles,
         pocketscan::log::GetProcessRssMb());

    const auto t_load_raw = std::chrono::steady_clock::now();
    auto raw_mesh = LoadRawMeshBinary(raw_mesh_path);
    const double load_raw_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load_raw).count();
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        LOGW("ReprocessRawMeshAndExport: cached raw mesh not found or invalid (\"%s\", %.1fms)",
             raw_mesh_path.c_str(), load_raw_ms);
        return {false, 0, 0, "Cached raw mesh not found or invalid", false, 0};
    }
    LOGI("ReprocessRawMeshAndExport loaded raw: (%zu verts, %zu tris) in %.1fms",
         raw_mesh->vertices_.size(), raw_mesh->triangles_.size(), load_raw_ms);

    const auto t_load_env = std::chrono::steady_clock::now();
    auto cached_env = LoadRawMeshBinary(raw_mesh_path + ".env");
    const double load_env_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load_env).count();
    LOGI("ReprocessRawMeshAndExport env sidecar: hit=%d, verts=%zu, tris=%zu, %.1fms",
         cached_env ? 1 : 0,
         cached_env ? cached_env->vertices_.size() : 0u,
         cached_env ? cached_env->triangles_.size() : 0u,
         load_env_ms);

    const auto t_load_cam = std::chrono::steady_clock::now();
    std::vector<MetricKeyframe> sidecar_kfs;
    bool sidecar_roi_enabled = false;
    Eigen::AlignedBox3f sidecar_roi_box;
    const bool cam_loaded = LoadCameraVisibilitySidecar(
        raw_mesh_path + ".cam", sidecar_kfs, sidecar_roi_enabled, sidecar_roi_box);
    const double load_cam_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load_cam).count();
    LOGI("ReprocessRawMeshAndExport cam sidecar: hit=%d, kfs=%zu, roi=%d, %.1fms",
         cam_loaded ? 1 : 0, sidecar_kfs.size(), sidecar_roi_enabled ? 1 : 0, load_cam_ms);

    auto mesh = PostProcessMesh(
        std::move(raw_mesh),
        config,
        sidecar_kfs.empty() ? nullptr : &sidecar_kfs,
        cached_env.get(),
        nullptr,
        sidecar_roi_enabled,
        sidecar_roi_enabled ? &sidecar_roi_box : nullptr);
    const MeshExportResult res = WritePostProcessedMeshFiles(mesh, output_glb_path, output_obj_path);
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    LOGI("ReprocessRawMeshAndExport done in %.1fms: success=%d, verts=%d, tris=%d, watertight=%d, boundary=%d, rss=%.1fMB",
         total_ms, res.success ? 1 : 0, res.vertex_count, res.triangle_count,
         res.is_watertight ? 1 : 0, res.boundary_edge_count,
         pocketscan::log::GetProcessRssMb());
    return res;
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::ExtractVoxelMesh(
    float min_weight) const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        return nullptr;
    }
    return volume_->ExtractVoxelMesh(min_weight);
}

MeshExportResult TsdfVolumeManager::ExportVoxelMesh(
    const std::string& output_glb_path,
    const std::string& output_obj_path,
    float min_weight) {
    const auto t_start = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        LOGW("ExportVoxelMesh: TSDF volume is not initialized");
        return {false, 0, 0, "TSDF volume is not initialized"};
    }

    auto mesh = volume_->ExtractVoxelMesh(min_weight);
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        LOGW("ExportVoxelMesh: empty TSDF volume (min_weight=%.3f)", min_weight);
        return {false, 0, 0, "Empty TSDF volume"};
    }

    bool glb_ok = true;
    if (!output_glb_path.empty()) {
        glb_ok = open3d::io::WriteTriangleMesh(
            output_glb_path,
            *mesh,
            /*write_ascii=*/false,
            /*compressed=*/false,
            /*write_vertex_normals=*/true,
            /*write_vertex_colors=*/true);
    }

    bool obj_ok = true;
    if (!output_obj_path.empty()) {
        obj_ok = open3d::io::WriteTriangleMesh(
            output_obj_path,
            *mesh,
            /*write_ascii=*/true,
            /*compressed=*/false,
            /*write_vertex_normals=*/true,
            /*write_vertex_colors=*/true);
    }

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    LOGI("ExportVoxelMesh done in %.1fms: min_weight=%.3f, verts=%zu, tris=%zu, glb_ok=%d, obj_ok=%d",
         elapsed_ms, min_weight, mesh->vertices_.size(), mesh->triangles_.size(),
         glb_ok ? 1 : 0, obj_ok ? 1 : 0);

    if (!glb_ok || !obj_ok) {
        return {
            false,
            static_cast<int>(mesh->vertices_.size()),
            static_cast<int>(mesh->triangles_.size()),
            "Failed to write voxel mesh output file"
        };
    }

    return {
        true,
        static_cast<int>(mesh->vertices_.size()),
        static_cast<int>(mesh->triangles_.size()),
        ""
    };
}

bool TsdfVolumeManager::QueryTsdfAtWorldPoint(
    const Eigen::Vector3f& p_w,
    float& out_tsdf,
    float& out_weight,
    Eigen::Vector3f* out_color) const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        return false;
    }
    return volume_->QueryVoxelAtWorldPoint(p_w.cast<double>(), out_tsdf, out_weight, out_color);
}

int TsdfVolumeManager::GetIntegratedKeyframeCount() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return integrated_keyframe_count_;
}

size_t TsdfVolumeManager::GetAllocatedBlockCount() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return volume_ ? volume_->AllocatedBlockCount() : 0u;
}

size_t TsdfVolumeManager::GetActiveVoxelCount(float min_weight) const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return volume_ ? volume_->ActiveVoxelCount(min_weight) : 0u;
}

size_t TsdfVolumeManager::GetAllocatedBytesEstimate() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return volume_ ? volume_->AllocatedBytesEstimate() : 0u;
}

size_t TsdfVolumeManager::GetSlidingWindowSize() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return keyframe_window_.size();
}

std::deque<MetricKeyframe> TsdfVolumeManager::GetSlidingWindowSnapshot() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return keyframe_window_;
}

double TsdfVolumeManager::GetLastIntegrationLatencyMs() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return last_integration_latency_ms_;
}

size_t TsdfVolumeManager::GetLastConsistencyRejectedPixels() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return last_consistency_rejected_pixels_;
}

size_t TsdfVolumeManager::GetLastRoiAcceptedPixels() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return last_roi_accepted_pixels_;
}

}  // namespace pocketscan

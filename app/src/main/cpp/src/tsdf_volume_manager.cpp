#include "tsdf_volume_manager.h"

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
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PocketScanTSDF", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "PocketScanTSDF", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PocketScanTSDF", __VA_ARGS__)
#else
#define LOGI(...)
#define LOGW(...)
#define LOGE(...)
#endif

namespace pocketscan {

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
          Eigen::Vector3f(1.5f, 1.5f, 1.5f)) {}

void TsdfVolumeManager::Reset() {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (volume_) {
        volume_->Reset();
    }
    keyframe_window_.clear();
    spatial_ref_bank_.clear();
    integrated_keyframe_count_ = 0;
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
    keyframe_window_.clear();
    spatial_ref_bank_.clear();
    integrated_keyframe_count_ = 0;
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
    max_integration_depth_m_ = std::clamp(max_depth_m, min_integration_depth_m_ + 0.10f, 5.0f);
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

void TsdfVolumeManager::SetExtractionMethod(
    open3d::pipelines::integration::MeshExtractionMethod method) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    extraction_method_ = method;
}

open3d::pipelines::integration::MeshExtractionMethod TsdfVolumeManager::GetExtractionMethod() const {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    return extraction_method_;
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

                const float rel_diff_min = (z_proj - d_ref_min) / d_ref_min;
                if (rel_diff_min < -max_rel_depth_diff) {
                    // X_w lies in front of the surface the reference camera observed:
                    // a free-space violation, which occlusion cannot explain.
                    is_consistent = false;
                    break;
                }
                const float rel_diff_max = (z_proj - d_ref_max) / d_ref_max;
                if (rel_diff_max > max_rel_depth_diff) {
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

    // Construct Open3D RGB & Depth images wrapping/copying aligned buffers
    open3d::geometry::Image color_img;
    color_img.Prepare(width, height, 3, 1);
    if (rgb_data != nullptr) {
        std::memcpy(
            color_img.data_.data(),
            rgb_data,
            static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
    }

    open3d::geometry::Image depth_img;
    depth_img.Prepare(width, height, 1, 4);  // Float32 in meters
    float* depth_ptr = reinterpret_cast<float*>(depth_img.data_.data());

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

    auto rgbd = open3d::geometry::RGBDImage::CreateFromColorAndDepth(
        color_img,
        depth_img,
        /*depth_scale=*/1.0,
        /*depth_trunc=*/static_cast<double>(max_integration_depth_m_),
        /*convert_rgb_to_intensity=*/false);

    open3d::camera::PinholeCameraIntrinsic intrinsic(
        width, height, K.fx, K.fy, K.cx, K.cy);

    // Open3D Integrate expects Extrinsic = World-to-Camera (T_cw = T_wc^-1) in double precision
    const Eigen::Matrix4d extrinsic_T_cw = T_wc.cast<double>().inverse();
    volume_->Integrate(*rgbd, intrinsic, extrinsic_T_cw, frame_weight);

    // Maintain lightweight depth-only spatial reference bank for non-sequential consistency
    if (frame_weight >= 0.45f && roi_accepted > 0 && spatial_ref_bank_.size() < kMaxSpatialRefBankSize) {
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
#ifdef __ANDROID__
    const size_t total_px = roi_accepted + consistency_rejected;
    const float cons_rej_pct = total_px > 0
        ? (100.0f * static_cast<float>(consistency_rejected) / static_cast<float>(total_px))
        : 0.0f;
    LOGI("Integrate #%d: w=%.2f, %dx%d, roi_acc=%zu, cons_rej=%zu(%.1f%%), refs=%zu(seq=%zu,bank=%zu/%zu), blocks=%zu, %.1fms",
         integrated_keyframe_count_ - 1, frame_weight, width, height,
         roi_accepted, consistency_rejected, cons_rej_pct,
         ref_ptrs.size(), seq_ref_count, bank_ref_used, spatial_ref_bank_.size(),
         volume_->AllocatedBlockCount(), last_integration_latency_ms_);
#else
    (void)seq_ref_count;
    (void)bank_ref_used;
#endif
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

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::ExtractTriangleMesh() {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        return nullptr;
    }
    return volume_->ExtractTriangleMesh(extraction_method_);
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::ExtractTriangleMesh(
    open3d::pipelines::integration::MeshExtractionMethod method) {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        return nullptr;
    }
    return volume_->ExtractTriangleMesh(method);
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::PostProcessMesh(
    std::shared_ptr<open3d::geometry::TriangleMesh> mesh,
    size_t max_triangles) {
    TsdfPostProcessConfig cfg;
    cfg.max_mesh_triangles = max_triangles;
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
    LOGI("PostProcessMesh start: raw=(%zu verts, %zu tris), export_mode=%d, smooth_mode=%d, max_tris=%zu",
         mesh->vertices_.size(), mesh->triangles_.size(),
         static_cast<int>(config.export_options.mode),
         static_cast<int>(config.smoothing_mode),
         config.max_mesh_triangles);

    // Stage 1 — Topology Cleanup: weld duplicate vertices & remove degenerate triangles
    mesh->RemoveDuplicatedVertices();
    mesh->RemoveDegenerateTriangles();
    mesh->RemoveUnreferencedVertices();
    if (mesh->vertices_.empty() || mesh->triangles_.empty()) {
        LOGW("PostProcessMesh: empty after topology cleanup");
        return mesh;
    }

    // Stage 2 — Connected-Component Floating Island Removal
    auto [cluster_indices, cluster_n_triangles, cluster_area] =
        mesh->ClusterConnectedTriangles();

    size_t removed_island_tris = 0;
    if (!cluster_n_triangles.empty()) {
        const size_t max_tri = *std::max_element(cluster_n_triangles.begin(), cluster_n_triangles.end());
        // Remove tiny floating debris while preserving real multi-thousand-triangle sub-structures
        // (e.g. piano bench) on large 150k+ triangle meshes.
        const size_t min_cluster_triangles =
            std::min<size_t>(2500, std::max<size_t>(50, max_tri / 10));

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
    LOGI("PostProcessMesh after islands: (%zu verts, %zu tris), clusters=%zu, removed_tris=%zu",
         mesh->vertices_.size(), mesh->triangles_.size(),
         cluster_n_triangles.size(), removed_island_tris);
    if (mesh->vertices_.empty() || mesh->triangles_.empty()) {
        LOGW("PostProcessMesh: empty after island removal");
        return mesh;
    }

    // Stage 3 & Stage 4 — Branch by MeshExportMode
    const MeshExportOptions& export_opts = config.export_options;

    auto run_smoothing_and_decimation = [&](std::shared_ptr<open3d::geometry::TriangleMesh> m)
        -> std::shared_ptr<open3d::geometry::TriangleMesh> {
        if (!m || m->vertices_.empty() || m->triangles_.empty()) return m;
        if (config.smoothing_mode == MeshSmoothingMode::kSdNormalFilter) {
            if (config.max_mesh_triangles > 0 && m->triangles_.size() > config.max_mesh_triangles) {
                m = m->SimplifyQuadricDecimation(static_cast<int>(config.max_mesh_triangles));
            }
            ApplySdNormalFiltering(*m, config);
        } else if (config.smoothing_mode == MeshSmoothingMode::kBiLaplacian) {
            ApplyBiLaplacianSmoothing(*m, config.bilaplacian_iterations, config.bilaplacian_lambda);
            if (config.max_mesh_triangles > 0 && m->triangles_.size() > config.max_mesh_triangles) {
                m = m->SimplifyQuadricDecimation(static_cast<int>(config.max_mesh_triangles));
            }
        } else {
            if (config.taubin_iterations > 0) {
                m = m->FilterSmoothTaubin(
                    config.taubin_iterations,
                    config.taubin_lambda,
                    config.taubin_mu);
            }
            if (config.max_mesh_triangles > 0 && m->triangles_.size() > config.max_mesh_triangles) {
                m = m->SimplifyQuadricDecimation(static_cast<int>(config.max_mesh_triangles));
            }
        }
        return m;
    };

    if (export_opts.mode == MeshExportMode::kSolidifiedShell) {
        mesh = ReconstructSolidifiedShell(
            std::move(mesh), export_opts, config.max_mesh_triangles);
        LOGI("PostProcessMesh done (SolidifiedShell) in %.1fms: (%zu verts, %zu tris)",
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp_start).count(),
             mesh ? mesh->vertices_.size() : 0u,
             mesh ? mesh->triangles_.size() : 0u);
        return mesh;
    }

    if (export_opts.mode == MeshExportMode::kCutawaySolid) {
        mesh = ReconstructCutawaySolid(
            std::move(mesh), export_opts, config.max_mesh_triangles,
            keyframes, roi_enabled, roi_box);
        LOGI("PostProcessMesh done (CutawaySolid) in %.1fms: (%zu verts, %zu tris)",
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp_start).count(),
             mesh ? mesh->vertices_.size() : 0u,
             mesh ? mesh->triangles_.size() : 0u);
        return mesh;
    }

    if (export_opts.mode == MeshExportMode::kTabletopSolid) {
        mesh = ReconstructTabletopSolid(
            std::move(mesh),
            export_opts,
            config.max_mesh_triangles,
            keyframes,
            cached_envelope,
            out_built_envelope);
        LOGI("PostProcessMesh done (TabletopSolid) in %.1fms: (%zu verts, %zu tris)",
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp_start).count(),
             mesh ? mesh->vertices_.size() : 0u,
             mesh ? mesh->triangles_.size() : 0u);
        return mesh;
    }

    if (export_opts.mode == MeshExportMode::kScreenedPoisson) {
        double input_y_min = std::numeric_limits<double>::max();
        double input_y_max = std::numeric_limits<double>::lowest();
        for (const auto& v : mesh->vertices_) {
            input_y_min = std::min(input_y_min, v.y());
            input_y_max = std::max(input_y_max, v.y());
        }
        const double cut_ratio = std::clamp(static_cast<double>(export_opts.plane_cut_height_ratio), 0.0, 0.80);
        const double input_y_cut = input_y_min + cut_ratio * (input_y_max - input_y_min);

        mesh->ComputeVertexNormals(true);
        auto poisson_mesh = ReconstructScreenedPoisson(*mesh, export_opts);
        if (poisson_mesh && !poisson_mesh->vertices_.empty() && !poisson_mesh->triangles_.empty()) {
            mesh = std::move(poisson_mesh);
            if (config.max_mesh_triangles > 0 && mesh->triangles_.size() > config.max_mesh_triangles) {
                mesh = mesh->SimplifyQuadricDecimation(static_cast<int>(config.max_mesh_triangles));
            }
            RepairNonManifoldEdges(*mesh);
            if (export_opts.poisson_flat_base_cut) {
                ApplyHorizontalPlaneCutAndCap(*mesh, export_opts.plane_cut_height_ratio, input_y_cut);
            }
            RepairNonManifoldEdges(*mesh);
            const int hole_limit = export_opts.force_watertight ? 100000 : export_opts.max_hole_boundary_edges;
            for (int pass = 0; pass < 2; ++pass) {
                if (InspectMeshTopology(*mesh).boundary_edge_count == 0) {
                    break;
                }
                FillMeshHoles(
                    *mesh,
                    hole_limit,
                    export_opts.force_watertight,
                    pass == 0 ? export_opts.hole_fairing_iterations : 2);
                RepairNonManifoldEdges(*mesh);
            }
            EnsureOutwardWinding(*mesh);
            mesh->ComputeVertexNormals(true);
            LOGI("PostProcessMesh done (Poisson) in %.1fms: (%zu verts, %zu tris)",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp_start).count(),
                 mesh->vertices_.size(), mesh->triangles_.size());
            return mesh;
        }
        LOGW("PostProcessMesh: ScreenedPoisson failed or returned empty; falling back to PlaneCutCapFill");
        // Fallback to Plane Cut + Cap + Fill if Poisson fails on degenerate input
        mesh = run_smoothing_and_decimation(std::move(mesh));
        ApplyHorizontalPlaneCutAndCap(*mesh, export_opts.plane_cut_height_ratio);
        FillMeshHoles(
            *mesh,
            export_opts.max_hole_boundary_edges,
            export_opts.force_watertight,
            export_opts.hole_fairing_iterations);
        RepairNonManifoldEdges(*mesh);
        EnsureOutwardWinding(*mesh);
        mesh->ComputeVertexNormals(true);
        LOGI("PostProcessMesh done (Poisson fallback) in %.1fms: (%zu verts, %zu tris)",
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp_start).count(),
             mesh->vertices_.size(), mesh->triangles_.size());
        return mesh;
    }

    mesh = run_smoothing_and_decimation(std::move(mesh));
    if (export_opts.mode == MeshExportMode::kPlaneCutCapFill) {
        ApplyHorizontalPlaneCutAndCap(*mesh, export_opts.plane_cut_height_ratio);
        FillMeshHoles(
            *mesh,
            export_opts.max_hole_boundary_edges,
            export_opts.force_watertight,
            export_opts.hole_fairing_iterations);
        RepairNonManifoldEdges(*mesh);
        EnsureOutwardWinding(*mesh);
    }
    mesh->ComputeVertexNormals(true);
    LOGI("PostProcessMesh done in %.1fms: (%zu verts, %zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp_start).count(),
         mesh->vertices_.size(), mesh->triangles_.size());

    return mesh;
}

void TsdfVolumeManager::ApplyBiLaplacianSmoothing(
    open3d::geometry::TriangleMesh& mesh,
    int iterations,
    double lambda) {
    const size_t n_verts = mesh.vertices_.size();
    if (n_verts == 0 || mesh.triangles_.empty() || iterations <= 0) {
        return;
    }

    std::vector<std::vector<size_t>> adj(n_verts);
    for (const auto& tri : mesh.triangles_) {
        const size_t a = static_cast<size_t>(tri(0));
        const size_t b = static_cast<size_t>(tri(1));
        const size_t c = static_cast<size_t>(tri(2));
        if (a < n_verts && b < n_verts && c < n_verts) {
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
        }
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    Eigen::Vector3d aabb_min = mesh.vertices_[0];
    Eigen::Vector3d aabb_max = mesh.vertices_[0];
    for (const auto& v : mesh.vertices_) {
        aabb_min = aabb_min.cwiseMin(v);
        aabb_max = aabb_max.cwiseMax(v);
    }

    std::vector<Eigen::Vector3d> u1(n_verts, Eigen::Vector3d::Zero());
    for (int it = 0; it < iterations; ++it) {
        for (size_t i = 0; i < n_verts; ++i) {
            if (adj[i].empty()) {
                u1[i].setZero();
                continue;
            }
            Eigen::Vector3d avg = Eigen::Vector3d::Zero();
            for (size_t j : adj[i]) {
                avg += mesh.vertices_[j];
            }
            u1[i] = (avg / static_cast<double>(adj[i].size())) - mesh.vertices_[i];
        }
        for (size_t i = 0; i < n_verts; ++i) {
            if (adj[i].empty()) {
                continue;
            }
            Eigen::Vector3d avg_u1 = Eigen::Vector3d::Zero();
            double sum_inv_deg = 0.0;
            for (size_t j : adj[i]) {
                avg_u1 += u1[j];
                if (!adj[j].empty()) {
                    sum_inv_deg += 1.0 / static_cast<double>(adj[j].size());
                }
            }
            const double inv_deg_i = 1.0 / static_cast<double>(adj[i].size());
            const Eigen::Vector3d u2 = (avg_u1 * inv_deg_i) - u1[i];
            const double nu_i = 1.0 + sum_inv_deg * inv_deg_i;
            const Eigen::Vector3d cand = mesh.vertices_[i] - (lambda / nu_i) * u2;
            if ((cand.array() >= aabb_min.array()).all() &&
                (cand.array() <= aabb_max.array()).all()) {
                mesh.vertices_[i] = cand;
            }
        }
    }
}

void TsdfVolumeManager::ApplySdNormalFiltering(
    open3d::geometry::TriangleMesh& mesh,
    const TsdfPostProcessConfig& config) {
    const size_t n_verts = mesh.vertices_.size();
    const size_t n_faces = mesh.triangles_.size();
    if (n_verts < 4 || n_faces < 4 || config.sd_outer_iterations <= 0) {
        return;
    }

    // Normalize mesh to unit scale for scale-invariant spatial/closeness parameters
    Eigen::Vector3d bb_min = mesh.vertices_[0];
    Eigen::Vector3d bb_max = mesh.vertices_[0];
    for (const auto& v : mesh.vertices_) {
        bb_min = bb_min.cwiseMin(v);
        bb_max = bb_max.cwiseMax(v);
    }
    const Eigen::Vector3d bb_center = 0.5 * (bb_min + bb_max);
    const double scale = (bb_max - bb_min).maxCoeff();
    if (scale <= 1e-9) {
        return;
    }
    const double inv_scale = 1.0 / scale;

    Eigen::MatrixX3d X(n_verts, 3);
    for (size_t i = 0; i < n_verts; ++i) {
        X.row(static_cast<Eigen::Index>(i)) = (mesh.vertices_[i] - bb_center).transpose() * inv_scale;
    }
    const Eigen::MatrixX3d X0 = X;

    // Build vertex-to-face adjacency and face-to-face edge adjacency
    std::vector<std::vector<size_t>> v_faces(n_verts);
    for (size_t f = 0; f < n_faces; ++f) {
        const auto& tri = mesh.triangles_[f];
        v_faces[static_cast<size_t>(tri(0))].push_back(f);
        v_faces[static_cast<size_t>(tri(1))].push_back(f);
        v_faces[static_cast<size_t>(tri(2))].push_back(f);
    }

    std::vector<std::vector<size_t>> face_adj(n_faces);
    {
        std::unordered_map<uint64_t, size_t> edge_to_face;
        edge_to_face.reserve(n_faces * 2);
        for (size_t f = 0; f < n_faces; ++f) {
            const auto& tri = mesh.triangles_[f];
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = static_cast<uint32_t>(tri(e));
                const uint32_t v = static_cast<uint32_t>(tri((e + 1) % 3));
                const uint64_t key = (static_cast<uint64_t>(std::min(u, v)) << 32) |
                                     static_cast<uint64_t>(std::max(u, v));
                auto it = edge_to_face.find(key);
                if (it == edge_to_face.end()) {
                    edge_to_face.emplace(key, f);
                } else {
                    const size_t f2 = it->second;
                    if (f2 != f) {
                        face_adj[f].push_back(f2);
                        face_adj[f2].push_back(f);
                    }
                }
            }
        }
    }

    // Pre-factorize M = A^T A + w_c I via SimplicialLDLT (exact closed-form per-triangle entries)
    const double w_c = std::max(1e-6, config.sd_closeness_weight) *
                       (static_cast<double>(n_faces) / static_cast<double>(n_verts));
    Eigen::SparseMatrix<double> M(static_cast<Eigen::Index>(n_verts), static_cast<Eigen::Index>(n_verts));
    {
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(n_faces * 9 + n_verts);
        for (size_t f = 0; f < n_faces; ++f) {
            const auto& tri = mesh.triangles_[f];
            const int v0 = tri(0), v1 = tri(1), v2 = tri(2);
            triplets.emplace_back(v0, v0, 2.0 / 3.0);
            triplets.emplace_back(v1, v1, 2.0 / 3.0);
            triplets.emplace_back(v2, v2, 2.0 / 3.0);
            triplets.emplace_back(v0, v1, -1.0 / 3.0);
            triplets.emplace_back(v1, v0, -1.0 / 3.0);
            triplets.emplace_back(v1, v2, -1.0 / 3.0);
            triplets.emplace_back(v2, v1, -1.0 / 3.0);
            triplets.emplace_back(v2, v0, -1.0 / 3.0);
            triplets.emplace_back(v0, v2, -1.0 / 3.0);
        }
        for (size_t i = 0; i < n_verts; ++i) {
            triplets.emplace_back(static_cast<int>(i), static_cast<int>(i), w_c);
        }
        M.setFromTriplets(triplets.begin(), triplets.end());
    }
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
    ldlt.compute(M);
    if (ldlt.info() != Eigen::Success) {
        return;
    }

    std::vector<double> face_area(n_faces, 0.0);
    std::vector<Eigen::Vector3d> face_centroid(n_faces, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> face_normal_0(n_faces, Eigen::Vector3d::UnitZ());
    std::vector<Eigen::Vector3d> guidance_normal(n_faces, Eigen::Vector3d::UnitZ());
    std::vector<Eigen::Vector3d> patch_mean_normal(n_faces, Eigen::Vector3d::UnitZ());
    std::vector<double> patch_consistency(n_faces, 0.0);

    std::vector<int> seen_stamp(n_faces, 0);
    int cur_stamp = 1;
    std::vector<size_t> patch_faces;
    patch_faces.reserve(32);

    constexpr size_t kMaxBfsNeighbors = 24;
    struct NeighborEntry {
        size_t j;
        double w_static;
    };
    std::vector<std::vector<NeighborEntry>> neighborhoods(n_faces);

    const double two_mu_sq = 2.0 * std::max(1e-4, config.sd_mu) * std::max(1e-4, config.sd_mu);
    const double two_nu_sq = 2.0 * std::max(1e-4, config.sd_nu) * std::max(1e-4, config.sd_nu);
    const double stop_rms_sq = std::pow(2.0 * std::sin(0.2 * 3.14159265358979323846 / 180.0), 2);

    for (int outer = 0; outer < config.sd_outer_iterations; ++outer) {
        double total_area = 0.0;
        for (size_t f = 0; f < n_faces; ++f) {
            const auto& tri = mesh.triangles_[f];
            const Eigen::Vector3d p0 = X.row(tri(0)).transpose();
            const Eigen::Vector3d p1 = X.row(tri(1)).transpose();
            const Eigen::Vector3d p2 = X.row(tri(2)).transpose();
            face_centroid[f] = (p0 + p1 + p2) / 3.0;
            const Eigen::Vector3d cr = (p1 - p0).cross(p2 - p0);
            const double cr_norm = cr.norm();
            face_area[f] = 0.5 * cr_norm;
            face_normal_0[f] = (cr_norm > 1e-12) ? Eigen::Vector3d(cr / cr_norm) : Eigen::Vector3d(0.0, 0.0, 1.0);
            total_area += face_area[f];
        }
        const double inv_mean_area = (total_area > 1e-12) ? (static_cast<double>(n_faces) / total_area) : 1.0;
        for (size_t f = 0; f < n_faces; ++f) {
            face_area[f] *= inv_mean_area;
        }

        // Mean adjacent centroid distance
        double sum_edge_dist = 0.0;
        size_t edge_dist_cnt = 0;
        for (size_t f = 0; f < n_faces; ++f) {
            for (size_t f2 : face_adj[f]) {
                if (f < f2) {
                    sum_edge_dist += (face_centroid[f] - face_centroid[f2]).norm();
                    ++edge_dist_cnt;
                }
            }
        }
        const double mean_dc = (edge_dist_cnt > 0) ? (sum_edge_dist / static_cast<double>(edge_dist_cnt)) : 1e-3;
        const double eta_eff = std::max(1e-6, config.sd_eta * mean_dc);
        const double two_eta_sq = 2.0 * eta_eff * eta_eff;
        const double radius_sq = 9.0 * eta_eff * eta_eff;

        // 1. Zhang et al. 2015 patch-based guidance normals
        for (size_t f = 0; f < n_faces; ++f) {
            patch_faces.clear();
            const int stamp = ++cur_stamp;
            const auto& tri = mesh.triangles_[f];
            for (int k = 0; k < 3; ++k) {
                for (size_t pf : v_faces[static_cast<size_t>(tri(k))]) {
                    if (seen_stamp[pf] != stamp) {
                        seen_stamp[pf] = stamp;
                        patch_faces.push_back(pf);
                    }
                }
            }
            Eigen::Vector3d sum_n = Eigen::Vector3d::Zero();
            double max_edge_sal = 0.0;
            double sum_edge_sal = 0.0;
            double max_normal_diff = 0.0;
            for (size_t idx_a = 0; idx_a < patch_faces.size(); ++idx_a) {
                const size_t fa = patch_faces[idx_a];
                sum_n += face_area[fa] * face_normal_0[fa];
                for (size_t fb : face_adj[fa]) {
                    if (seen_stamp[fb] == stamp && fa < fb) {
                        const double se = (face_normal_0[fa] - face_normal_0[fb]).norm();
                        max_edge_sal = std::max(max_edge_sal, se);
                        sum_edge_sal += se;
                    }
                }
                for (size_t idx_b = idx_a + 1; idx_b < patch_faces.size(); ++idx_b) {
                    const size_t fb = patch_faces[idx_b];
                    max_normal_diff = std::max(max_normal_diff, (face_normal_0[fa] - face_normal_0[fb]).norm());
                }
            }
            patch_mean_normal[f] = (sum_n.norm() > 1e-12) ? sum_n.normalized() : face_normal_0[f];
            patch_consistency[f] = (max_edge_sal / (1e-9 + sum_edge_sal)) * max_normal_diff;
        }
        for (size_t f = 0; f < n_faces; ++f) {
            double best_c = patch_consistency[f];
            size_t best_f = f;
            const auto& tri = mesh.triangles_[f];
            for (int k = 0; k < 3; ++k) {
                for (size_t pf : v_faces[static_cast<size_t>(tri(k))]) {
                    if (patch_consistency[pf] < best_c) {
                        best_c = patch_consistency[pf];
                        best_f = pf;
                    }
                }
            }
            guidance_normal[f] = patch_mean_normal[best_f];
        }

        // 2. Collect spatial BFS neighborhoods & static weights
        double spatial_weight_sum = 0.0;
        for (size_t f = 0; f < n_faces; ++f) {
            neighborhoods[f].clear();
            const int stamp = ++cur_stamp;
            seen_stamp[f] = stamp;
            std::queue<size_t> q;
            for (size_t nb : face_adj[f]) {
                seen_stamp[nb] = stamp;
                q.push(nb);
            }
            while (!q.empty() && neighborhoods[f].size() < kMaxBfsNeighbors) {
                const size_t curr = q.front();
                q.pop();
                const double d2 = (face_centroid[f] - face_centroid[curr]).squaredNorm();
                if (d2 > radius_sq) {
                    continue;
                }
                const double w_sp = (face_area[f] + face_area[curr]) * std::exp(-d2 / two_eta_sq);
                const double g_d2 = (guidance_normal[f] - guidance_normal[curr]).squaredNorm();
                const double w_st = w_sp * std::exp(-g_d2 / two_mu_sq);
                neighborhoods[f].push_back({curr, w_st});
                spatial_weight_sum += w_sp;
                for (size_t nxt : face_adj[curr]) {
                    if (seen_stamp[nxt] != stamp) {
                        seen_stamp[nxt] = stamp;
                        q.push(nxt);
                    }
                }
            }
        }
        const double lambda_eff = (spatial_weight_sum > 1e-12)
            ? (config.sd_lambda * static_cast<double>(n_faces) / spatial_weight_sum)
            : config.sd_lambda;
        const double data_coeff = two_nu_sq / std::max(1e-6, lambda_eff);

        // 3. Fixed-point normal solver
        std::vector<Eigen::Vector3d> n_curr = face_normal_0;
        std::vector<Eigen::Vector3d> n_next(n_faces);
        for (int it = 0; it < 30; ++it) {
            double diff_sq_sum = 0.0;
#pragma omp parallel for reduction(+:diff_sq_sum) schedule(static)
            for (size_t f = 0; f < n_faces; ++f) {
                Eigen::Vector3d acc = (data_coeff * face_area[f]) * face_normal_0[f];
                for (const auto& nb : neighborhoods[f]) {
                    const double dn2 = (n_curr[f] - n_curr[nb.j]).squaredNorm();
                    const double w = nb.w_static * std::exp(-dn2 / two_nu_sq);
                    acc += w * n_curr[nb.j];
                }
                n_next[f] = (acc.norm() > 1e-12) ? acc.normalized() : n_curr[f];
                diff_sq_sum += face_area[f] * (n_next[f] - n_curr[f]).squaredNorm();
            }
            n_curr.swap(n_next);
            if (diff_sq_sum / static_cast<double>(n_faces) <= stop_rms_sq) {
                break;
            }
        }

        // 4. Local-Global ShapeUp vertex position update
        Eigen::MatrixX3d rhs(n_verts, 3);
        for (int it = 0; it < config.sd_vertex_update_iterations; ++it) {
            rhs = w_c * X0;
            for (size_t f = 0; f < n_faces; ++f) {
                const auto& tri = mesh.triangles_[f];
                const Eigen::Vector3d p0 = X.row(tri(0)).transpose();
                const Eigen::Vector3d p1 = X.row(tri(1)).transpose();
                const Eigen::Vector3d p2 = X.row(tri(2)).transpose();
                const Eigen::Vector3d c = (p0 + p1 + p2) / 3.0;
                const Eigen::Vector3d q0 = p0 - c;
                const Eigen::Vector3d q1 = p1 - c;
                const Eigen::Vector3d q2 = p2 - c;

                const Eigen::Vector3d& nt = n_curr[f];
                const Eigen::Vector3d n_cur = (p1 - p0).cross(p2 - p0);
                Eigen::Vector3d b0 = q0 - nt * nt.dot(q0);
                Eigen::Vector3d b1 = q1 - nt * nt.dot(q1);
                Eigen::Vector3d b2 = q2 - nt * nt.dot(q2);

                if (n_cur.dot(nt) < 0.0) {
                    Eigen::Matrix3d B_mat;
                    B_mat.col(0) = b0;
                    B_mat.col(1) = b1;
                    B_mat.col(2) = b2;
                    Eigen::JacobiSVD<Eigen::Matrix3d> svd(B_mat, Eigen::ComputeFullU);
                    const Eigen::Vector3d u_dir = svd.matrixU().col(0);
                    b0 = u_dir * u_dir.dot(b0);
                    b1 = u_dir * u_dir.dot(b1);
                    b2 = u_dir * u_dir.dot(b2);
                }

                rhs.row(tri(0)) += b0.transpose();
                rhs.row(tri(1)) += b1.transpose();
                rhs.row(tri(2)) += b2.transpose();
            }
            X = ldlt.solve(rhs);
        }
    }

    for (size_t i = 0; i < n_verts; ++i) {
        mesh.vertices_[i] = X.row(static_cast<Eigen::Index>(i)).transpose() * scale + bb_center;
    }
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
        raw_mesh = volume_->ExtractTriangleMesh(extraction_method_);
    }
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        return raw_mesh;
    }
    cfg.max_mesh_triangles = max_triangles;
    return PostProcessMesh(std::move(raw_mesh), cfg);
}

namespace {
MeshExportResult WritePostProcessedMeshFiles(
    const std::shared_ptr<open3d::geometry::TriangleMesh>& mesh,
    const std::string& output_glb_path,
    const std::string& output_obj_path) {
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        return {false, 0, 0, "Empty TSDF volume", false, 0};
    }

    auto ensure_parent_dir = [](const std::string& file_path) {
        const std::filesystem::path p(file_path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
    };

    const MeshWatertightStats topo = InspectMeshTopology(*mesh);

    bool glb_ok = true;
    if (!output_glb_path.empty()) {
        ensure_parent_dir(output_glb_path);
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
    }

    bool obj_ok = true;
    if (!output_obj_path.empty()) {
        ensure_parent_dir(output_obj_path);
        obj_ok = open3d::io::WriteTriangleMesh(
            output_obj_path,
            *mesh,
            /*write_ascii=*/true,
            /*compressed=*/false,
            /*write_vertex_normals=*/true,
            /*write_vertex_colors=*/true);
    }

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
            return {false, 0, 0, "TSDF volume is not initialized", false, 0};
        }
        cfg = post_process_config_;
        roi_enabled_snap = roi_clipping_enabled_;
        roi_box_snap = roi_box_world_;
        raw_mesh = volume_->ExtractTriangleMesh(extraction_method_);
    }
    const double extract_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_extract_start).count();
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        LOGW("ExtractTriangleMesh: empty TSDF volume (%.1fms)", extract_ms);
        return {false, 0, 0, "Empty TSDF volume", false, 0};
    }
    LOGI("ExtractTriangleMesh: raw_verts=%zu, raw_tris=%zu, %.1fms",
         raw_mesh->vertices_.size(), raw_mesh->triangles_.size(), extract_ms);
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_copy_for_env;
    if (!raw_mesh_cache_path.empty()) {
        const std::filesystem::path p(raw_mesh_cache_path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        SaveRawMeshBinary(raw_mesh_cache_path, *raw_mesh);
        if (keyframes != nullptr && !keyframes->empty()) {
            SaveCameraVisibilitySidecar(
                raw_mesh_cache_path + ".cam", *keyframes, roi_enabled_snap, roi_box_snap);
            if (cfg.export_options.mode != MeshExportMode::kTabletopSolid) {
                raw_copy_for_env = std::make_shared<open3d::geometry::TriangleMesh>(*raw_mesh);
            }
        }
    }
    cfg.max_mesh_triangles = max_triangles;
    std::shared_ptr<open3d::geometry::TriangleMesh> built_env;
    auto mesh = PostProcessMesh(
        std::move(raw_mesh), cfg, keyframes, nullptr, &built_env,
        roi_enabled_snap, &roi_box_snap);
    if (!raw_mesh_cache_path.empty()) {
        if (!built_env && raw_copy_for_env && keyframes != nullptr && !keyframes->empty()) {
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
        }
        if (built_env && !built_env->vertices_.empty() && !built_env->triangles_.empty()) {
            SaveRawMeshBinary(raw_mesh_cache_path + ".env", *built_env);
        }
    }
    const auto t_write_start = std::chrono::steady_clock::now();
    const MeshExportResult res = WritePostProcessedMeshFiles(mesh, output_glb_path, output_obj_path);
    const double write_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_write_start).count();
    LOGI("WritePostProcessedMeshFiles: success=%d, watertight=%d, boundary=%d, %.1fms",
         res.success ? 1 : 0, res.is_watertight ? 1 : 0, res.boundary_edge_count, write_ms);
    return res;
}

MeshExportResult TsdfVolumeManager::ReprocessRawMeshAndExport(
    const std::string& raw_mesh_path,
    const std::string& output_glb_path,
    const std::string& output_obj_path,
    const TsdfPostProcessConfig& config) {
    auto raw_mesh = LoadRawMeshBinary(raw_mesh_path);
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        return {false, 0, 0, "Cached raw mesh not found or invalid", false, 0};
    }
    auto cached_env = LoadRawMeshBinary(raw_mesh_path + ".env");
    std::vector<MetricKeyframe> sidecar_kfs;
    bool sidecar_roi_enabled = false;
    Eigen::AlignedBox3f sidecar_roi_box;
    LoadCameraVisibilitySidecar(
        raw_mesh_path + ".cam", sidecar_kfs, sidecar_roi_enabled, sidecar_roi_box);
    auto mesh = PostProcessMesh(
        std::move(raw_mesh),
        config,
        sidecar_kfs.empty() ? nullptr : &sidecar_kfs,
        cached_env.get(),
        nullptr,
        sidecar_roi_enabled,
        sidecar_roi_enabled ? &sidecar_roi_box : nullptr);
    return WritePostProcessedMeshFiles(mesh, output_glb_path, output_obj_path);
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
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        return {false, 0, 0, "TSDF volume is not initialized"};
    }

    auto mesh = volume_->ExtractVoxelMesh(min_weight);
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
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

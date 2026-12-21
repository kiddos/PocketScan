#include "tsdf_volume_manager.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <system_error>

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
    if (enable_consistency_check && !reference_window.empty()) {
        refs.reserve(reference_window.size());
        for (const auto& ref_kf : reference_window) {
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
    const Eigen::AlignedBox3f& roi_box_world) {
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
    PrepareFilteredDepthBuffer(
        metric_depth_data,
        width,
        height,
        K,
        T_wc,
        roi_box_world,
        keyframe_window_,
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
    volume_->Integrate(*rgbd, intrinsic, extrinsic_T_cw);

    // Update sliding window of last M = 2 integrated keyframes
    MetricKeyframe stored_kf;
    stored_kf.frame_id = static_cast<uint64_t>(integrated_keyframe_count_);
    stored_kf.T_wc = T_wc;
    stored_kf.depth_intrinsics = K;
    stored_kf.depth_intrinsics.width = width;
    stored_kf.depth_intrinsics.height = height;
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
}

void TsdfVolumeManager::IntegrateKeyframe(
    const uint8_t* rgb_data,
    const float* metric_depth_data,
    int width,
    int height,
    const Intrinsics& K,
    const Eigen::Matrix4f& T_wc) {
    Eigen::AlignedBox3f roi_snapshot;
    {
        std::lock_guard<std::mutex> lock(volume_mutex_);
        roi_snapshot = roi_box_world_;
    }
    IntegrateKeyframe(rgb_data, metric_depth_data, width, height, K, T_wc, roi_snapshot);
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
        keyframe.T_wc);
}

std::shared_ptr<open3d::geometry::TriangleMesh> TsdfVolumeManager::ExtractTriangleMesh() {
    std::lock_guard<std::mutex> lock(volume_mutex_);
    if (!volume_) {
        return nullptr;
    }
    return volume_->ExtractTriangleMesh();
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
    const TsdfPostProcessConfig& config) {
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        return mesh;
    }

    // Stage 1 — Topology Cleanup: weld duplicate vertices & remove degenerate triangles
    mesh->RemoveDuplicatedVertices();
    mesh->RemoveDegenerateTriangles();
    mesh->RemoveUnreferencedVertices();
    if (mesh->vertices_.empty() || mesh->triangles_.empty()) {
        return mesh;
    }

    // Stage 2 — Connected-Component Floating Island Removal
    auto [cluster_indices, cluster_n_triangles, cluster_area] =
        mesh->ClusterConnectedTriangles();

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
        if (!triangles_to_remove.empty()) {
            mesh->RemoveTrianglesByIndex(triangles_to_remove);
            mesh->RemoveUnreferencedVertices();
        }
    }
    if (mesh->vertices_.empty() || mesh->triangles_.empty()) {
        return mesh;
    }

    // Stage 3 — Volume-Preserving Taubin Smoothing
    if (config.taubin_iterations > 0) {
        mesh = mesh->FilterSmoothTaubin(
            config.taubin_iterations,
            config.taubin_lambda,
            config.taubin_mu);
    }

    // Stage 4 — Quadric Decimation & Normal Computation
    if (config.max_mesh_triangles > 0 && mesh->triangles_.size() > config.max_mesh_triangles) {
        mesh = mesh->SimplifyQuadricDecimation(static_cast<int>(config.max_mesh_triangles));
    }
    mesh->ComputeVertexNormals();

    return mesh;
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
        raw_mesh = volume_->ExtractTriangleMesh();
    }
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        return raw_mesh;
    }
    cfg.max_mesh_triangles = max_triangles;
    return PostProcessMesh(std::move(raw_mesh), cfg);
}

MeshExportResult TsdfVolumeManager::ExtractAndExportMesh(
    const std::string& output_glb_path,
    const std::string& output_obj_path,
    size_t max_triangles) {
    {
        std::lock_guard<std::mutex> lock(volume_mutex_);
        if (!volume_) {
            return {false, 0, 0, "TSDF volume is not initialized"};
        }
    }
    // 1. Extract raw triangle mesh via Surface Nets & run unified cleanup
    auto mesh = ExtractPostProcessedMesh(max_triangles);
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        return {false, 0, 0, "Empty TSDF volume"};
    }

    // 6. Export .glb and .obj files if non-empty paths are supplied
    auto ensure_parent_dir = [](const std::string& file_path) {
        const std::filesystem::path p(file_path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
    };

    bool glb_ok = true;
    if (!output_glb_path.empty()) {
        ensure_parent_dir(output_glb_path);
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
            "Failed to write mesh output file"
        };
    }

    return {
        true,
        static_cast<int>(mesh->vertices_.size()),
        static_cast<int>(mesh->triangles_.size()),
        ""
    };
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

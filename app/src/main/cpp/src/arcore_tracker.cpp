#include "arcore_tracker.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "image_preprocess_neon.h"

extern "C" {
#include "sift.h"
}

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PocketScanAR", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "PocketScanAR", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PocketScanAR", __VA_ARGS__)
#else
#define LOGI(...)
#define LOGW(...)
#define LOGE(...)
#endif

namespace pocketscan {

namespace {

#ifdef __ANDROID__
void CopyRawDepthPlane16Bits(
    const ArSession* session,
    const ArImage* depth_image,
    std::vector<uint16_t>& out_depth_mm,
    int& out_w,
    int& out_h) {
    int32_t width = 0;
    int32_t height = 0;
    int32_t row_stride = 0;
    const uint8_t* plane_data = nullptr;
    int32_t data_len = 0;

    ArImage_getWidth(session, depth_image, &width);
    ArImage_getHeight(session, depth_image, &height);
    ArImage_getPlaneRowStride(session, depth_image, 0, &row_stride);
    ArImage_getPlaneData(session, depth_image, 0, &plane_data, &data_len);

    if (!plane_data || width <= 0 || height <= 0 || row_stride <= 0) {
        out_depth_mm.clear();
        out_w = 0;
        out_h = 0;
        return;
    }

    out_w = static_cast<int>(width);
    out_h = static_cast<int>(height);
    out_depth_mm.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h));

    for (int r = 0; r < out_h; ++r) {
        const uint8_t* src_row = plane_data + r * row_stride;
        std::memcpy(
            out_depth_mm.data() + static_cast<size_t>(r) * static_cast<size_t>(out_w),
            src_row,
            static_cast<size_t>(out_w) * sizeof(uint16_t));
    }
}

void CopyRawDepthConfidencePlane8Bits(
    const ArSession* session,
    const ArImage* conf_image,
    std::vector<uint8_t>& out_conf,
    int expected_w,
    int expected_h) {
    int32_t width = 0;
    int32_t height = 0;
    int32_t row_stride = 0;
    const uint8_t* plane_data = nullptr;
    int32_t data_len = 0;

    ArImage_getWidth(session, conf_image, &width);
    ArImage_getHeight(session, conf_image, &height);
    ArImage_getPlaneRowStride(session, conf_image, 0, &row_stride);
    ArImage_getPlaneData(session, conf_image, 0, &plane_data, &data_len);

    if (!plane_data || width != expected_w || height != expected_h || row_stride <= 0) {
        out_conf.clear();
        return;
    }

    out_conf.resize(static_cast<size_t>(expected_w) * static_cast<size_t>(expected_h));
    for (int r = 0; r < expected_h; ++r) {
        const uint8_t* src_row = plane_data + r * row_stride;
        std::memcpy(
            out_conf.data() + static_cast<size_t>(r) * static_cast<size_t>(expected_w),
            src_row,
            static_cast<size_t>(expected_w));
    }
}
#endif

}  // namespace

ArCoreTracker::~ArCoreTracker() {
#ifdef __ANDROID__
    if (roi_anchor_ != nullptr) {
        if (session_ != nullptr) {
            ArAnchor_detach(session_, roi_anchor_);
        }
        ArAnchor_release(roi_anchor_);
        roi_anchor_ = nullptr;
    }
    if (frame_ != nullptr) {
        ArFrame_destroy(frame_);
        frame_ = nullptr;
    }
    if (session_ != nullptr) {
        ArSession_destroy(session_);
        session_ = nullptr;
    }
#endif
}

bool ArCoreTracker::OnResume(void* env, void* context, void* activity) {
#ifdef __ANDROID__
    if (session_ == nullptr) {
        if (context == nullptr) {
            return false;
        }
        ArAvailability availability = AR_AVAILABILITY_UNKNOWN_ERROR;
        ArCoreApk_checkAvailability(env, context, &availability);
        if (availability != AR_AVAILABILITY_SUPPORTED_INSTALLED) {
            LOGW("ARCore APK not installed or unsupported on this device/emulator (availability=%d)",
                 static_cast<int>(availability));
            return false;
        }
        if (activity != nullptr) {
            ArInstallStatus install_status = AR_INSTALL_STATUS_INSTALLED;
            const ArStatus install_res = ArCoreApk_requestInstall(
                env,
                activity,
                install_requested_ ? 0 : 1,
                &install_status);
            if (install_res != AR_SUCCESS) {
                LOGE("ArCoreApk_requestInstall failed with status %d", static_cast<int>(install_res));
                return false;
            }
            if (install_status == AR_INSTALL_STATUS_INSTALL_REQUESTED) {
                install_requested_ = true;
                return false;
            }
        }

        const ArStatus create_status = ArSession_create(env, context, &session_);
        if (create_status != AR_SUCCESS || session_ == nullptr) {
            LOGE("ArSession_create failed with status %d", static_cast<int>(create_status));
            session_ = nullptr;
            return false;
        }

        ArFrame_create(session_, &frame_);

        ArConfig* config = nullptr;
        ArConfig_create(session_, &config);

        // 1. Lock focus at infinity/hyper-focal distance so intrinsics remain constant
        ArConfig_setFocusMode(session_, config, AR_FOCUS_MODE_FIXED);

        // 2. Enable AUTOMATIC dense depth or RAW_DEPTH_ONLY if supported by device
        int32_t is_auto_depth_supported = 0;
        ArSession_isDepthModeSupported(session_, AR_DEPTH_MODE_AUTOMATIC, &is_auto_depth_supported);
        automatic_depth_supported_ = (is_auto_depth_supported != 0);

        int32_t is_raw_depth_supported = 0;
        ArSession_isDepthModeSupported(session_, AR_DEPTH_MODE_RAW_DEPTH_ONLY, &is_raw_depth_supported);
        raw_depth_supported_ = (is_raw_depth_supported != 0);

        LOGI("OnResume: isDepthModeSupported(AUTOMATIC)=%d, (RAW_DEPTH_ONLY)=%d",
             is_auto_depth_supported, is_raw_depth_supported);

        if (automatic_depth_supported_) {
            ArConfig_setDepthMode(session_, config, AR_DEPTH_MODE_AUTOMATIC);
        } else if (raw_depth_supported_) {
            ArConfig_setDepthMode(session_, config, AR_DEPTH_MODE_RAW_DEPTH_ONLY);
        } else {
            ArConfig_setDepthMode(session_, config, AR_DEPTH_MODE_DISABLED);
        }

        // 3. Detect horizontal planes for automatic tabletop ROI anchoring
        ArConfig_setPlaneFindingMode(session_, config, AR_PLANE_FINDING_MODE_HORIZONTAL);

        const ArStatus cfg_status = ArSession_configure(session_, config);
        ArConfig_destroy(config);

        if (cfg_status != AR_SUCCESS) {
            LOGE("ArSession_configure failed with status %d", static_cast<int>(cfg_status));
            return false;
        }

        if (viewport_width_ > 0 && viewport_height_ > 0) {
            ArSession_setDisplayGeometry(
                session_, display_rotation_, viewport_width_, viewport_height_);
        }
        if (camera_texture_id_ != 0) {
            ArSession_setCameraTextureName(session_, camera_texture_id_);
        }
    }

    const ArStatus resume_status = ArSession_resume(session_);
    if (resume_status != AR_SUCCESS) {
        LOGE("ArSession_resume failed with status %d", static_cast<int>(resume_status));
        return false;
    }
    return true;
#else
    (void)env;
    (void)context;
    (void)activity;
    return true;
#endif
}

void ArCoreTracker::OnPause() {
#ifdef __ANDROID__
    if (session_ != nullptr) {
        ArSession_pause(session_);
    }
#endif
}

void ArCoreTracker::OnSurfaceChanged(int rotation, int width, int height) {
    display_rotation_ = rotation;
    viewport_width_ = width;
    viewport_height_ = height;
#ifdef __ANDROID__
    if (session_ != nullptr && width > 0 && height > 0) {
        ArSession_setDisplayGeometry(session_, rotation, width, height);
    }
#endif
}

void ArCoreTracker::SetCameraTextureName(uint32_t texture_id) {
    camera_texture_id_ = texture_id;
#ifdef __ANDROID__
    if (session_ != nullptr && texture_id != 0) {
        ArSession_setCameraTextureName(session_, texture_id);
    }
#endif
}

void ArCoreTracker::SetInitialAnchorPoseGl(const Eigen::Matrix4f& T_wa_gl) {
    initial_anchor_T_wa_ = T_wa_gl;
    T_reloc_world_ = Eigen::Matrix4f::Identity();
    has_initial_anchor_pose_ = true;
    was_tracking_paused_ = false;
}

void ArCoreTracker::SetRoiBoundingBox(const Eigen::AlignedBox3f& roi_box_world) {
    roi_box_world_ = roi_box_world;
    const Eigen::Vector3f center = roi_box_world_.center();

    Eigen::Matrix4f anchor_pose_gl = Eigen::Matrix4f::Identity();
    anchor_pose_gl.block<3, 1>(0, 3) = center;
    SetInitialAnchorPoseGl(anchor_pose_gl);

#ifdef __ANDROID__
    if (session_ != nullptr) {
        if (roi_anchor_ != nullptr) {
            ArAnchor_detach(session_, roi_anchor_);
            ArAnchor_release(roi_anchor_);
            roi_anchor_ = nullptr;
        }

        // Convert ROI center to ArPose [qx, qy, qz, qw, tx, ty, tz]
        const float pose_raw[7] = {0.0f, 0.0f, 0.0f, 1.0f, center.x(), center.y(), center.z()};
        ArPose* ar_pose = nullptr;
        ArPose_create(session_, pose_raw, &ar_pose);
        if (ar_pose != nullptr) {
            ArAnchor* new_anchor = nullptr;
            if (ArSession_acquireNewAnchor(session_, ar_pose, &new_anchor) == AR_SUCCESS) {
                roi_anchor_ = new_anchor;
            }
            ArPose_destroy(ar_pose);
        }
    }
#endif
}

void ArCoreTracker::ResetKeyframeState() {
    has_previous_frame_ = false;
    prev_frame_timestamp_ns_ = 0;
    prev_frame_T_wc_ = Eigen::Matrix4f::Identity();
    last_angular_velocity_rad_s_ = 0.0f;
    last_linear_velocity_m_s_ = 0.0f;
    last_sharpness_score_ = 0.0f;
    running_sharpness_baseline_ = 0.0f;

    has_previous_keyframe_ = false;
    last_keyframe_T_wc_ = Eigen::Matrix4f::Identity();
    accepted_keyframe_count_ = 0;

    was_tracking_paused_ = false;
    T_reloc_world_ = Eigen::Matrix4f::Identity();
    last_valid_feature_points_ = 0;

    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    has_initial_pos_ = false;
    current_camera_pos_.setZero();
    current_pos_transition_.setZero();
    current_trans_distance_ = 0.0f;
    latest_point_cloud_.clear();
    auxiliary_world_pts_.clear();
    last_visible_sift_3d_points_ = 0;
    last_detected_sift_2d_points_ = 0;
    last_detected_sift_2d_ts_ns_ = 0;
    last_sift_probe_ts_ns_ = 0;
    last_frame_ts_ns_ = 0;
    has_camera_vp_matrix_ = false;
    camera_vp_matrix_ = Eigen::Matrix4f::Identity();
}

Eigen::Matrix4f ArCoreTracker::ConvertGlPoseToCvPose(const Eigen::Matrix4f& T_wc_gl) {
    Eigen::Matrix4f flip_yz = Eigen::Matrix4f::Identity();
    flip_yz(1, 1) = -1.0f;
    flip_yz(2, 2) = -1.0f;
    return T_wc_gl * flip_yz;
}

float ArCoreTracker::ComputeRotationAngleRad(
    const Eigen::Matrix3f& R_a,
    const Eigen::Matrix3f& R_b) {
    const Eigen::Matrix3f R_rel = R_a.transpose() * R_b;
    const float trace_val = std::clamp((R_rel.trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
    return std::acos(trace_val);
}

int ArCoreTracker::ComputeGravityUprightRotationCwDeg(
    const Eigen::Matrix4f& T_wc_cv,
    int fallback_display_rotation) {
    // Gravity-down in camera CV coordinates: R_wc^T * (0, -1, 0)^T
    const float gx = -T_wc_cv(1, 0);
    const float gy = -T_wc_cv(1, 1);
    if (std::hypot(gx, gy) >= 0.25f) {
        if (std::abs(gy) >= std::abs(gx)) {
            return (gy >= 0.0f) ? 0 : 180;
        }
        return (gx >= 0.0f) ? 90 : 270;
    }
    switch (fallback_display_rotation) {
        case 0: return 90;
        case 1: return 0;
        case 2: return 270;
        case 3: return 180;
        default: return 0;
    }
}

int ArCoreTracker::CountValidFeaturePoints(
    const std::vector<Eigen::Vector4f>& world_pts,
    float min_confidence) {
    int count = 0;
    for (const auto& pt : world_pts) {
        if (std::isfinite(pt.x()) && std::isfinite(pt.y()) && std::isfinite(pt.z()) &&
            pt.w() >= min_confidence) {
            ++count;
        }
    }
    return count;
}

void ArCoreTracker::GetCameraTextureUvs(float* out_uvs) const noexcept {
    if (out_uvs != nullptr) {
        std::memcpy(out_uvs, camera_texture_uvs_, sizeof(float) * 8);
    }
}

void ArCoreTracker::GetCpuImageTextureUvs(float* out_uvs) const noexcept {
    if (out_uvs != nullptr) {
        std::lock_guard<std::mutex> lock(telemetry_mutex_);
        std::memcpy(out_uvs, cpu_image_uvs_, sizeof(float) * 8);
    }
}

bool ArCoreTracker::GetCameraViewProjectionMatrix(float* out_16_floats) const noexcept {
    if (out_16_floats == nullptr) return false;
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    if (!has_camera_vp_matrix_) return false;
    std::memcpy(out_16_floats, camera_vp_matrix_.data(), sizeof(float) * 16);
    return true;
}

std::vector<Eigen::Vector4f> ArCoreTracker::GetLatestPointCloud() const {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    return latest_point_cloud_;
}

Eigen::Vector3f ArCoreTracker::GetCurrentPosition() const noexcept {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    return current_camera_pos_;
}

Eigen::Vector3f ArCoreTracker::GetPositionTransition() const noexcept {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    return current_pos_transition_;
}

float ArCoreTracker::GetPositionTransitionDistance() const noexcept {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    return current_trans_distance_;
}

Eigen::Matrix4f ArCoreTracker::ComputeAnchorRelocalizationDelta(
    const Eigen::Matrix4f& T_wa_initial,
    const Eigen::Matrix4f& T_wa_current) {
    // Orthogonal SE(3) inverse of T_wa_current = [R | t; 0 | 1] -> [R^T | -R^T * t; 0 | 1]
    const Eigen::Matrix3f R_curr = T_wa_current.block<3, 3>(0, 0);
    const Eigen::Vector3f t_curr = T_wa_current.block<3, 1>(0, 3);

    Eigen::Matrix4f T_aw_curr = Eigen::Matrix4f::Identity();
    T_aw_curr.block<3, 3>(0, 0) = R_curr.transpose();
    T_aw_curr.block<3, 1>(0, 3) = -R_curr.transpose() * t_curr;

    return T_wa_initial * T_aw_curr;
}

bool ArCoreTracker::ShouldSelectKeyframe(const Eigen::Matrix4f& T_wc_curr) const {
    if (!has_previous_keyframe_) {
        return true;
    }

    const Eigen::Vector3f t_prev = last_keyframe_T_wc_.block<3, 1>(0, 3);
    const Eigen::Vector3f t_curr = T_wc_curr.block<3, 1>(0, 3);
    const float translation_dist = (t_curr - t_prev).norm();
    if (translation_dist > gatekeeper_config_.min_translation_delta_m) {
        return true;
    }

    const Eigen::Matrix3f R_prev = last_keyframe_T_wc_.block<3, 3>(0, 0);
    const Eigen::Matrix3f R_curr = T_wc_curr.block<3, 3>(0, 0);
    const float angle_rad = ComputeRotationAngleRad(R_prev, R_curr);
    return angle_rad > gatekeeper_config_.min_rotation_delta_rad;
}

float ArCoreTracker::ComputeLuminanceSharpnessScore(
    const uint8_t* y_ptr,
    int width,
    int height,
    int y_row_stride) {
    if (y_ptr == nullptr || width < 8 || height < 8) {
        return -1.0f;
    }
    const int stride = (y_row_stride >= width) ? y_row_stride : width;
    // Scale Laplacian offset with resolution (~2 px at 1080p, 1 px at <=480p) so sensor
    // noise does not dominate high-res captures while motion blur attenuates sharply.
    const int d = std::max(1, std::min(width, height) / 480);
    const int step = std::max(1, std::min(width, height) / 120);
    if (width <= 2 * d || height <= 2 * d) {
        return -1.0f;
    }

    double sum = 0.0;
    double sum_sq = 0.0;
    size_t count = 0;
    for (int r = d; r < height - d; r += step) {
        const uint8_t* row_c = y_ptr + static_cast<size_t>(r) * static_cast<size_t>(stride);
        const uint8_t* row_u = y_ptr + static_cast<size_t>(r - d) * static_cast<size_t>(stride);
        const uint8_t* row_d = y_ptr + static_cast<size_t>(r + d) * static_cast<size_t>(stride);
        for (int c = d; c < width - d; c += step) {
            const int lap =
                static_cast<int>(row_u[c]) +
                static_cast<int>(row_d[c]) +
                static_cast<int>(row_c[c - d]) +
                static_cast<int>(row_c[c + d]) -
                4 * static_cast<int>(row_c[c]);
            const double lf = static_cast<double>(lap);
            sum += lf;
            sum_sq += lf * lf;
            ++count;
        }
    }
    if (count < 16) {
        return -1.0f;
    }
    const double mean = sum / static_cast<double>(count);
    const double var = std::max(0.0, (sum_sq / static_cast<double>(count)) - mean * mean);
    return static_cast<float>(var);
}

bool ArCoreTracker::EvaluateAndUpdateSharpnessGate(float frame_sharpness) {
    if (frame_sharpness < 0.0f || !std::isfinite(frame_sharpness)) {
        return false;
    }
    last_sharpness_score_ = frame_sharpness;

    if (running_sharpness_baseline_ <= 0.0f) {
        running_sharpness_baseline_ = frame_sharpness;
        return false;
    }

    bool rejected = false;
    const bool fast_motion =
        (last_linear_velocity_m_s_ >= gatekeeper_config_.motion_blur_linear_velocity_mps) ||
        (last_angular_velocity_rad_s_ >= gatekeeper_config_.motion_blur_angular_velocity_rad_ps);
    if (running_sharpness_baseline_ >= gatekeeper_config_.min_textured_sharpness_baseline) {
        const float ratio = frame_sharpness / running_sharpness_baseline_;
        const bool not_crisp = (frame_sharpness < gatekeeper_config_.guaranteed_crisp_sharpness);
        if ((fast_motion && not_crisp && ratio < gatekeeper_config_.motion_blur_sharpness_ratio) ||
            (not_crisp && ratio < gatekeeper_config_.severe_blur_sharpness_ratio && (fast_motion || frame_sharpness < 15.0f))) {
            rejected = true;
        }
    }

    // Asymmetric peak-tracking baseline: tracks crisp frames upward quickly, and adapts
    // downward smoothly on accepted frames so transitioning to smooth object sides does not stall.
    if (frame_sharpness >= running_sharpness_baseline_) {
        running_sharpness_baseline_ =
            0.35f * frame_sharpness + 0.65f * running_sharpness_baseline_;
    } else if (!rejected) {
        const float alpha = fast_motion ? 0.10f : 0.15f;
        running_sharpness_baseline_ =
            alpha * frame_sharpness + (1.0f - alpha) * running_sharpness_baseline_;
    }

    return rejected;
}

LiveSift2dStats ArCoreTracker::DetectSift2dFromLuminance(
    const uint8_t* y_ptr,
    int width,
    int height,
    int y_row_stride,
    int max_dim) {
    LiveSift2dStats stats;
    if (y_ptr == nullptr || width < 16 || height < 16 || max_dim < 16) {
        return stats;
    }
    const int stride = (y_row_stride >= width) ? y_row_stride : width;
    const int max_wh = std::max(width, height);
    const float ds_scale = (max_wh > max_dim)
        ? (static_cast<float>(max_dim) / static_cast<float>(max_wh))
        : 1.0f;
    const int gw = std::max(16, static_cast<int>(std::lround(static_cast<float>(width) * ds_scale)));
    const int gh = std::max(16, static_cast<int>(std::lround(static_cast<float>(height) * ds_scale)));

    std::vector<float> gray(static_cast<size_t>(gw) * static_cast<size_t>(gh));
    const float sx = static_cast<float>(width) / static_cast<float>(gw);
    const float sy = static_cast<float>(height) / static_cast<float>(gh);
    for (int gy = 0; gy < gh; ++gy) {
        const float fy = std::clamp((static_cast<float>(gy) + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(height - 1));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, height - 1);
        const float wy = fy - static_cast<float>(y0);
        const uint8_t* row0 = y_ptr + static_cast<size_t>(y0) * static_cast<size_t>(stride);
        const uint8_t* row1 = y_ptr + static_cast<size_t>(y1) * static_cast<size_t>(stride);
        float* dst_row = gray.data() + static_cast<size_t>(gy) * static_cast<size_t>(gw);
        for (int gx = 0; gx < gw; ++gx) {
            const float fx = std::clamp((static_cast<float>(gx) + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(width - 1));
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = std::min(x0 + 1, width - 1);
            const float wx = fx - static_cast<float>(x0);
            const float top = (1.0f - wx) * static_cast<float>(row0[x0]) + wx * static_cast<float>(row0[x1]);
            const float bot = (1.0f - wx) * static_cast<float>(row1[x0]) + wx * static_cast<float>(row1[x1]);
            dst_row[gx] = (1.0f - wy) * top + wy * bot;
        }
    }

    VlSiftFilt* filt = vl_sift_new(gw, gh, 3, 3, 0);
    if (filt == nullptr) {
        return stats;
    }
    vl_sift_set_peak_thresh(filt, 1.7);
    vl_sift_set_edge_thresh(filt, 10.0);

    uint16_t cell_mask = 0;
    int total_kps = 0;
    int oct_status = vl_sift_process_first_octave(filt, gray.data());
    while (oct_status != VL_ERR_EOF) {
        vl_sift_detect(filt);
        const VlSiftKeypoint* kps = vl_sift_get_keypoints(filt);
        const int nk = vl_sift_get_nkeypoints(filt);
        total_kps += nk;
        for (int i = 0; i < nk; ++i) {
            const int cx = std::clamp(static_cast<int>(kps[i].x * 4.0 / static_cast<double>(gw)), 0, 3);
            const int cy = std::clamp(static_cast<int>(kps[i].y * 4.0 / static_cast<double>(gh)), 0, 3);
            cell_mask |= static_cast<uint16_t>(1u << (cy * 4 + cx));
        }
        oct_status = vl_sift_process_next_octave(filt);
    }
    vl_sift_delete(filt);

    int occupied_cells = 0;
    for (int bit = 0; bit < 16; ++bit) {
        if ((cell_mask & static_cast<uint16_t>(1u << bit)) != 0) {
            ++occupied_cells;
        }
    }
    stats.keypoint_count = total_kps;
    stats.occupied_grid_cells = occupied_cells;
    return stats;
}

void ArCoreTracker::SetAuxiliaryWorldPoints(std::vector<Eigen::Vector4f> world_pts) {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    auxiliary_world_pts_ = std::move(world_pts);
}

int ArCoreTracker::CountVisibleAuxiliaryPoints(
    const Eigen::Matrix4f& T_wc_cv,
    const Intrinsics& intrinsics) const {
    std::vector<Eigen::Vector4f> aux_copy;
    {
        std::lock_guard<std::mutex> lock(telemetry_mutex_);
        if (auxiliary_world_pts_.empty()) {
            return 0;
        }
        aux_copy = auxiliary_world_pts_;
    }

    const Eigen::Matrix3f R_cw = T_wc_cv.block<3, 3>(0, 0).transpose();
    const Eigen::Vector3f t_cw = -R_cw * T_wc_cv.block<3, 1>(0, 3);
    const float min_conf = gatekeeper_config_.min_auxiliary_point_confidence;
    const float max_depth = gatekeeper_config_.max_auxiliary_point_depth_m;
    const bool has_intrinsics =
        (intrinsics.fx > 0.0f && intrinsics.fy > 0.0f &&
         intrinsics.width > 0 && intrinsics.height > 0);
    const float fw = static_cast<float>(intrinsics.width);
    const float fh = static_cast<float>(intrinsics.height);

    int visible = 0;
    for (const auto& pt : aux_copy) {
        if (!pt.allFinite() || pt.w() < min_conf) {
            continue;
        }
        const Eigen::Vector3f p_c = R_cw * pt.head<3>() + t_cw;
        if (p_c.z() < 0.10f || p_c.z() > max_depth) {
            continue;
        }
        if (has_intrinsics) {
            const float u = intrinsics.fx * (p_c.x() / p_c.z()) + intrinsics.cx;
            const float v = intrinsics.fy * (p_c.y() / p_c.z()) + intrinsics.cy;
            if (u >= 0.0f && u < fw && v >= 0.0f && v < fh) {
                ++visible;
            }
        } else {
            const float n = p_c.norm();
            if (n > 1e-4f && (p_c.z() / n) >= 0.70710678f) {
                ++visible;
            }
        }
    }
    return visible;
}

int ArCoreTracker::GetLastVisibleSift3dPoints() const noexcept {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    return last_visible_sift_3d_points_;
}

int ArCoreTracker::GetLastDetectedSift2dPoints() const noexcept {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    return last_detected_sift_2d_points_;
}

int ArCoreTracker::GetLastLiveSiftPoints() const noexcept {
    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    if (last_detected_sift_2d_ts_ns_ > 0 &&
        last_frame_ts_ns_ >= last_detected_sift_2d_ts_ns_ &&
        (last_frame_ts_ns_ - last_detected_sift_2d_ts_ns_) <= 1'000'000'000LL) {
        return std::max(last_visible_sift_3d_points_, last_detected_sift_2d_points_);
    }
    return last_visible_sift_3d_points_;
}

bool ArCoreTracker::EvaluateKeyframeGates(
    ArTrackingState tracking_state,
    const Eigen::Matrix4f& T_wc_curr,
    int64_t timestamp_ns,
    const std::vector<Eigen::Vector4f>& world_pts,
    int min_valid_points,
    float frame_sharpness,
    int visible_sift_3d_points,
    LiveSift2dStats live_sift_2d) {
    last_tracking_state_ = tracking_state;
    last_valid_feature_points_ = CountValidFeaturePoints(world_pts, gatekeeper_config_.min_point_confidence);
    {
        std::lock_guard<std::mutex> lock(telemetry_mutex_);
        last_visible_sift_3d_points_ = std::max(0, visible_sift_3d_points);
        last_frame_ts_ns_ = timestamp_ns;
        if (tracking_state != AR_TRACKING_STATE_TRACKING) {
            last_detected_sift_2d_points_ = 0;
            last_detected_sift_2d_ts_ns_ = 0;
        }
    }

    // Update instantaneous frame-to-frame angular and linear velocity before evaluating gates
    bool blur_rejected = false;
    if (tracking_state == AR_TRACKING_STATE_TRACKING) {
        if (has_previous_frame_ && timestamp_ns > prev_frame_timestamp_ns_) {
            const float dt_sec =
                static_cast<float>(timestamp_ns - prev_frame_timestamp_ns_) * 1e-9f;
            if (dt_sec > 1e-6f) {
                const float dtheta_frame = ComputeRotationAngleRad(
                    prev_frame_T_wc_.block<3, 3>(0, 0),
                    T_wc_curr.block<3, 3>(0, 0));
                const float dtrans_frame =
                    (T_wc_curr.block<3, 1>(0, 3) - prev_frame_T_wc_.block<3, 1>(0, 3)).norm();
                last_angular_velocity_rad_s_ = dtheta_frame / dt_sec;
                last_linear_velocity_m_s_ = dtrans_frame / dt_sec;
                if (last_angular_velocity_rad_s_ >= gatekeeper_config_.max_angular_velocity_rad_per_sec) {
                    blur_rejected = true;
                }
            }
        } else {
            last_angular_velocity_rad_s_ = 0.0f;
            last_linear_velocity_m_s_ = 0.0f;
        }
        prev_frame_T_wc_ = T_wc_curr;
        prev_frame_timestamp_ns_ = timestamp_ns;
        has_previous_frame_ = true;

        if (frame_sharpness >= 0.0f && EvaluateAndUpdateSharpnessGate(frame_sharpness)) {
            blur_rejected = true;
        }
    } else {
        has_previous_frame_ = false;
        last_angular_velocity_rad_s_ = 0.0f;
        last_linear_velocity_m_s_ = 0.0f;
    }

    // Gate 1: Tracking state and tiered ARCore + SIFT feature density
    if (tracking_state != AR_TRACKING_STATE_TRACKING) {
        return false;
    }
    const int required_3d =
        (min_valid_points == kMinValidFeaturePoints
             ? gatekeeper_config_.min_valid_feature_points
             : min_valid_points);
    const bool tier1_arcore = (last_valid_feature_points_ >= required_3d);
    const bool tier2_overlap_and_2d =
        gatekeeper_config_.enable_sift_gatekeeper &&
        ((last_valid_feature_points_ + std::max(0, visible_sift_3d_points)) >= required_3d) &&
        (live_sift_2d.keypoint_count >= gatekeeper_config_.min_sift_2d_keypoints_with_3d) &&
        (live_sift_2d.occupied_grid_cells >= gatekeeper_config_.min_sift_2d_grid_cells_with_3d);
    const bool tier3_bootstrap_2d =
        gatekeeper_config_.enable_sift_gatekeeper &&
        (live_sift_2d.keypoint_count >= gatekeeper_config_.min_sift_2d_bootstrap_keypoints) &&
        (live_sift_2d.occupied_grid_cells >= gatekeeper_config_.min_sift_2d_bootstrap_grid_cells);
    if (!tier1_arcore && !tier2_overlap_and_2d && !tier3_bootstrap_2d) {
        return false;
    }

    // Gate 2: Anti-blur angular velocity (< 1.2 rad/s)
    if (blur_rejected) {
        return false;
    }

    // Gate 3: SE(3) spatial motion baseline (> 5 cm translation OR > 10 deg rotation)
    if (!ShouldSelectKeyframe(T_wc_curr)) {
        return false;
    }

    last_keyframe_T_wc_ = T_wc_curr;
    has_previous_keyframe_ = true;
    ++accepted_keyframe_count_;
    LOGI("Keyframe accepted: #%llu (pts=%d, omega=%.2f rad/s)",
         static_cast<unsigned long long>(accepted_keyframe_count_),
         last_valid_feature_points_,
         last_angular_velocity_rad_s_);
    return true;
}

void ArCoreTracker::UpdateAnchorRelocalizationFromGlPose(
    ArTrackingState camera_tracking_state,
    bool has_anchor_pose,
    ArTrackingState anchor_tracking_state,
    const Eigen::Matrix4f& T_wa_gl_current) {
    if (camera_tracking_state == AR_TRACKING_STATE_PAUSED) {
        if (!was_tracking_paused_) {
            LOGW("Tracking paused; waiting for anchor relocalization");
        }
        was_tracking_paused_ = true;
        return;
    }

    if (camera_tracking_state == AR_TRACKING_STATE_TRACKING &&
        has_anchor_pose &&
        anchor_tracking_state == AR_TRACKING_STATE_TRACKING) {
        if (!has_initial_anchor_pose_) {
            initial_anchor_T_wa_ = T_wa_gl_current;
            has_initial_anchor_pose_ = true;
            T_reloc_world_ = Eigen::Matrix4f::Identity();
        } else if (was_tracking_paused_) {
            T_reloc_world_ = ComputeAnchorRelocalizationDelta(
                initial_anchor_T_wa_, T_wa_gl_current);
#ifdef __ANDROID__
            const float dt_mm = T_reloc_world_.block<3, 1>(0, 3).norm() * 1000.0f;
            const float dr_deg = ComputeRotationAngleRad(
                Eigen::Matrix3f::Identity(),
                T_reloc_world_.block<3, 3>(0, 0)) * (180.0f / 3.14159265f);
            LOGW("Anchor relocalization applied: dt=%.1fmm, dr=%.2fdeg", dt_mm, dr_deg);
#endif
            was_tracking_paused_ = false;
        }
    }
}

void ArCoreTracker::UpdateAnchorRelocalizationFromSession() {
#ifdef __ANDROID__
    if (session_ == nullptr || roi_anchor_ == nullptr) {
        return;
    }
    ArTrackingState anchor_state = AR_TRACKING_STATE_PAUSED;
    ArAnchor_getTrackingState(session_, roi_anchor_, &anchor_state);
    if (anchor_state != AR_TRACKING_STATE_TRACKING) {
        return;
    }

    ArPose* anchor_pose = nullptr;
    ArPose_create(session_, nullptr, &anchor_pose);
    ArAnchor_getPose(session_, roi_anchor_, anchor_pose);
    Eigen::Matrix4f T_wa_gl = Eigen::Matrix4f::Identity();
    ArPose_getMatrix(session_, anchor_pose, T_wa_gl.data());
    ArPose_destroy(anchor_pose);

    UpdateAnchorRelocalizationFromGlPose(
        last_tracking_state_, true, anchor_state, T_wa_gl);
#endif
}

bool ArCoreTracker::ProcessMockFrame(
    const MockArFrameInput& mock_frame,
    LockFreeRingBuffer<KeyframePacket, 4>& out_queue,
    KeyframePacket* out_captured_packet,
    bool capture_enabled) {
    UpdateAnchorRelocalizationFromGlPose(
        mock_frame.tracking_state,
        mock_frame.has_anchor_pose,
        mock_frame.anchor_tracking_state,
        mock_frame.T_wa_gl);

    // Transform OpenGL camera pose into canonical world space and convert to CV convention
    const Eigen::Matrix4f T_wc_gl_aligned = T_reloc_world_ * mock_frame.T_wc_gl;
    const Eigen::Matrix4f T_wc_cv = ConvertGlPoseToCvPose(T_wc_gl_aligned);

    // Transform world points by relocalization transform if active
    std::vector<Eigen::Vector4f> aligned_world_pts;
    aligned_world_pts.reserve(mock_frame.world_pts.size());
    const Eigen::Matrix3f R_reloc = T_reloc_world_.block<3, 3>(0, 0);
    const Eigen::Vector3f t_reloc = T_reloc_world_.block<3, 1>(0, 3);
    for (const auto& pt : mock_frame.world_pts) {
        const Eigen::Vector3f p_w = R_reloc * pt.head<3>() + t_reloc;
        aligned_world_pts.emplace_back(p_w.x(), p_w.y(), p_w.z(), pt.w());
    }

    const int visible_sift_3d =
        (mock_frame.tracking_state == AR_TRACKING_STATE_TRACKING &&
         gatekeeper_config_.enable_sift_gatekeeper)
            ? CountVisibleAuxiliaryPoints(T_wc_cv, mock_frame.cpu_intrinsics)
            : 0;
    const int valid_arcore_pts = CountValidFeaturePoints(
        aligned_world_pts, gatekeeper_config_.min_point_confidence);

    {
        std::lock_guard<std::mutex> lock(telemetry_mutex_);
        latest_point_cloud_ = aligned_world_pts;
        last_valid_feature_points_ = valid_arcore_pts;
        last_visible_sift_3d_points_ = visible_sift_3d;
        last_frame_ts_ns_ = mock_frame.timestamp_ns;
        const Eigen::Vector3f curr_pos = T_wc_cv.block<3, 1>(0, 3);
        current_camera_pos_ = curr_pos;
        if (!has_initial_pos_) {
            has_initial_pos_ = true;
            initial_camera_pos_ = curr_pos;
        }
        if (has_previous_keyframe_) {
            const Eigen::Vector3f prev_pos = last_keyframe_T_wc_.block<3, 1>(0, 3);
            current_pos_transition_ = curr_pos - prev_pos;
        } else {
            current_pos_transition_ = curr_pos - initial_camera_pos_;
        }
        current_trans_distance_ = current_pos_transition_.norm();
    }

    if (!capture_enabled) {
        return false;
    }

    const float frame_sharpness = ComputeLuminanceSharpnessScore(
        mock_frame.y_ptr,
        mock_frame.cpu_intrinsics.width,
        mock_frame.cpu_intrinsics.height,
        mock_frame.y_row_stride > 0 ? mock_frame.y_row_stride : mock_frame.cpu_intrinsics.width);

    LiveSift2dStats live_sift_2d;
    if (gatekeeper_config_.enable_sift_gatekeeper &&
        mock_frame.tracking_state == AR_TRACKING_STATE_TRACKING &&
        valid_arcore_pts < gatekeeper_config_.min_valid_feature_points &&
        mock_frame.y_ptr != nullptr) {
        live_sift_2d = DetectSift2dFromLuminance(
            mock_frame.y_ptr,
            mock_frame.cpu_intrinsics.width,
            mock_frame.cpu_intrinsics.height,
            mock_frame.y_row_stride > 0 ? mock_frame.y_row_stride : mock_frame.cpu_intrinsics.width,
            gatekeeper_config_.sift_2d_max_dim);
        std::lock_guard<std::mutex> lock(telemetry_mutex_);
        last_detected_sift_2d_points_ = live_sift_2d.keypoint_count;
        last_detected_sift_2d_ts_ns_ = mock_frame.timestamp_ns;
    }

    if (!EvaluateKeyframeGates(
            mock_frame.tracking_state,
            T_wc_cv,
            mock_frame.timestamp_ns,
            aligned_world_pts,
            kMinValidFeaturePoints,
            frame_sharpness,
            visible_sift_3d,
            live_sift_2d)) {
        return false;
    }

    KeyframePacket packet;
    packet.frame_id = mock_frame.frame_id;
    packet.timestamp_ns = mock_frame.timestamp_ns;
    packet.T_wc = T_wc_cv;
    packet.cpu_intrinsics = mock_frame.cpu_intrinsics;
    packet.world_pts = std::move(aligned_world_pts);

    const int width = mock_frame.cpu_intrinsics.width;
    const int height = mock_frame.cpu_intrinsics.height;
    if (mock_frame.y_ptr && mock_frame.u_ptr && mock_frame.v_ptr && width > 0 && height > 0) {
        packet.rgb_full.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
        Yuv420ToRgb888Neon(
            mock_frame.y_ptr,
            mock_frame.u_ptr,
            mock_frame.v_ptr,
            width,
            height,
            mock_frame.y_row_stride > 0 ? mock_frame.y_row_stride : width,
            mock_frame.uv_row_stride > 0 ? mock_frame.uv_row_stride : (width / 2),
            mock_frame.uv_pixel_stride > 0 ? mock_frame.uv_pixel_stride : 1,
            packet.rgb_full.data());
    }

    if (!mock_frame.raw_depth_mm.empty() && mock_frame.raw_depth_w > 0 && mock_frame.raw_depth_h > 0) {
        packet.raw_depth_mm = mock_frame.raw_depth_mm;
        packet.raw_depth_conf = mock_frame.raw_depth_conf;
        packet.raw_depth_w = mock_frame.raw_depth_w;
        packet.raw_depth_h = mock_frame.raw_depth_h;
    }

    if (!mock_frame.dense_depth_mm.empty() && mock_frame.dense_depth_w > 0 && mock_frame.dense_depth_h > 0) {
        packet.dense_depth_mm = mock_frame.dense_depth_mm;
        packet.dense_depth_w = mock_frame.dense_depth_w;
        packet.dense_depth_h = mock_frame.dense_depth_h;
    }

    if (out_captured_packet != nullptr) {
        *out_captured_packet = packet;
    }

    out_queue.PushDropOldest(std::move(packet));
    return true;
}

bool ArCoreTracker::UpdateAndCaptureKeyframe(
    uint32_t camera_texture_id,
    LockFreeRingBuffer<KeyframePacket, 4>& out_queue,
    bool capture_enabled) {
#ifdef __ANDROID__
    if (session_ == nullptr || frame_ == nullptr) {
        return false;
    }

    if (camera_texture_id != 0 && camera_texture_id != camera_texture_id_) {
        camera_texture_id_ = camera_texture_id;
        ArSession_setCameraTextureName(session_, camera_texture_id_);
    }

    if (ArSession_update(session_, frame_) != AR_SUCCESS) {
        return false;
    }

    // Transform OpenGL Normalized Device Coordinates (NDC) [-1, 1] quad to normalized camera
    // texture coordinates [0, 1], properly correcting device display rotation, sensor orientation,
    // and aspect-ratio letterboxing.
    static const float kQuadNdc[8] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };
    ArFrame_transformCoordinates2d(
        session_,
        frame_,
        AR_COORDINATES_2D_OPENGL_NORMALIZED_DEVICE_COORDINATES,
        4,
        kQuadNdc,
        AR_COORDINATES_2D_TEXTURE_NORMALIZED,
        camera_texture_uvs_);

    float temp_cpu_uvs[8] = {0.0f};
    ArFrame_transformCoordinates2d(
        session_,
        frame_,
        AR_COORDINATES_2D_OPENGL_NORMALIZED_DEVICE_COORDINATES,
        4,
        kQuadNdc,
        AR_COORDINATES_2D_IMAGE_NORMALIZED,
        temp_cpu_uvs);

    int64_t timestamp_ns = 0;
    ArFrame_getTimestamp(session_, frame_, &timestamp_ns);
    if (timestamp_ns <= 0) {
        return false;
    }

    // 1. Acquire ArCamera, read tracking state, OpenGL pose, and CPU image intrinsics
    ArCamera* camera = nullptr;
    ArFrame_acquireCamera(session_, frame_, &camera);
    if (camera == nullptr) {
        return false;
    }

    ArTrackingState tracking_state = AR_TRACKING_STATE_PAUSED;
    ArCamera_getTrackingState(session_, camera, &tracking_state);
    last_tracking_state_ = tracking_state;

    // Create default ROI anchor on first tracking frame if not yet created
    if (tracking_state == AR_TRACKING_STATE_TRACKING && roi_anchor_ == nullptr) {
        SetRoiBoundingBox(roi_box_world_);
    }

    UpdateAnchorRelocalizationFromSession();

    Eigen::Matrix4f T_wc_gl = Eigen::Matrix4f::Identity();
    Intrinsics cpu_intrinsics{};
    Eigen::Matrix4f camera_view_gl = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f camera_proj_gl = Eigen::Matrix4f::Identity();
    bool has_camera_matrices = false;
    if (tracking_state == AR_TRACKING_STATE_TRACKING) {
        ArPose* camera_pose = nullptr;
        ArPose_create(session_, nullptr, &camera_pose);
        ArCamera_getPose(session_, camera, camera_pose);
        ArPose_getMatrix(session_, camera_pose, T_wc_gl.data());
        ArPose_destroy(camera_pose);

        ArCamera_getViewMatrix(session_, camera, camera_view_gl.data());
        ArCamera_getProjectionMatrix(session_, camera, 0.05f, 50.0f, camera_proj_gl.data());
        has_camera_matrices = true;

        ArCameraIntrinsics* ar_intrinsics = nullptr;
        ArCameraIntrinsics_create(session_, &ar_intrinsics);
        ArCamera_getImageIntrinsics(session_, camera, ar_intrinsics);
        ArCameraIntrinsics_getFocalLength(
            session_, ar_intrinsics, &cpu_intrinsics.fx, &cpu_intrinsics.fy);
        ArCameraIntrinsics_getPrincipalPoint(
            session_, ar_intrinsics, &cpu_intrinsics.cx, &cpu_intrinsics.cy);
        ArCameraIntrinsics_getImageDimensions(
            session_, ar_intrinsics, &cpu_intrinsics.width, &cpu_intrinsics.height);
        ArCameraIntrinsics_destroy(ar_intrinsics);
    }

    ArCamera_release(camera);

    // 2. Acquire ArPointCloud, copy finite 4-float points, and immediately release handle
    std::vector<Eigen::Vector4f> world_pts;
    ArPointCloud* point_cloud = nullptr;
    if (ArFrame_acquirePointCloud(session_, frame_, &point_cloud) == AR_SUCCESS &&
        point_cloud != nullptr) {
        int32_t num_points = 0;
        ArPointCloud_getNumberOfPoints(session_, point_cloud, &num_points);
        last_point_cloud_point_count_ = num_points;
        if (num_points > 0) {
            const float* pt_data = nullptr;
            ArPointCloud_getData(session_, point_cloud, &pt_data);
            if (pt_data != nullptr) {
                world_pts.reserve(static_cast<size_t>(num_points));
                const Eigen::Matrix3f R_reloc = T_reloc_world_.block<3, 3>(0, 0);
                const Eigen::Vector3f t_reloc = T_reloc_world_.block<3, 1>(0, 3);
                for (int32_t i = 0; i < num_points; ++i) {
                    const float px = pt_data[i * 4 + 0];
                    const float py = pt_data[i * 4 + 1];
                    const float pz = pt_data[i * 4 + 2];
                    const float pw = pt_data[i * 4 + 3];
                    if (std::isfinite(px) && std::isfinite(py) && std::isfinite(pz) && std::isfinite(pw)) {
                        const Eigen::Vector3f p_raw(px, py, pz);
                        const Eigen::Vector3f p_aligned = R_reloc * p_raw + t_reloc;
                        world_pts.emplace_back(
                            p_aligned.x(), p_aligned.y(), p_aligned.z(), pw);
                    }
                }
            }
        }
        ArPointCloud_release(point_cloud);
    } else {
        last_point_cloud_point_count_ = 0;
    }

    const Eigen::Matrix4f T_wc_gl_aligned = T_reloc_world_ * T_wc_gl;
    const Eigen::Matrix4f T_wc_cv = ConvertGlPoseToCvPose(T_wc_gl_aligned);

    const int valid_arcore_pts = CountValidFeaturePoints(
        world_pts, gatekeeper_config_.min_point_confidence);
    const int visible_sift_3d =
        (tracking_state == AR_TRACKING_STATE_TRACKING &&
         gatekeeper_config_.enable_sift_gatekeeper)
            ? CountVisibleAuxiliaryPoints(T_wc_cv, cpu_intrinsics)
            : 0;
    last_valid_feature_points_ = valid_arcore_pts;

    {
        std::lock_guard<std::mutex> lock(telemetry_mutex_);
        std::memcpy(cpu_image_uvs_, temp_cpu_uvs, sizeof(float) * 8);
        latest_point_cloud_ = world_pts;
        last_visible_sift_3d_points_ = visible_sift_3d;
        last_frame_ts_ns_ = timestamp_ns;
        if (tracking_state != AR_TRACKING_STATE_TRACKING) {
            last_detected_sift_2d_points_ = 0;
            last_detected_sift_2d_ts_ns_ = 0;
        }
        if (has_camera_matrices) {
            const Eigen::Matrix4f V_aligned = camera_view_gl * T_reloc_world_.inverse();
            camera_vp_matrix_ = camera_proj_gl * V_aligned;
            has_camera_vp_matrix_ = true;

            const Eigen::Vector3f curr_pos = T_wc_cv.block<3, 1>(0, 3);
            current_camera_pos_ = curr_pos;
            if (!has_initial_pos_) {
                has_initial_pos_ = true;
                initial_camera_pos_ = curr_pos;
            }
            if (has_previous_keyframe_) {
                const Eigen::Vector3f prev_pos = last_keyframe_T_wc_.block<3, 1>(0, 3);
                current_pos_transition_ = curr_pos - prev_pos;
            } else {
                current_pos_transition_ = curr_pos - initial_camera_pos_;
            }
            current_trans_distance_ = current_pos_transition_.norm();
        } else {
            has_camera_vp_matrix_ = false;
        }
    }

    if (!capture_enabled) {
        return false;
    }

    // 3. Evaluate Keyframe Gatekeeper (Tracking + Tiered ARCore/SIFT Density + Anti-Blur + SE(3) Baseline)
    int min_points = gatekeeper_config_.live_min_valid_feature_points;
    if (raw_depth_supported_ || automatic_depth_supported_) {
        ArImage* raw_depth_image = nullptr;
        if (ArFrame_acquireRawDepthImage16Bits(session_, frame_, &raw_depth_image) == AR_SUCCESS &&
            raw_depth_image != nullptr) {
            ArImage* raw_conf_image = nullptr;
            const uint8_t* cdata = nullptr;
            int32_t clen = 0;
            if (ArFrame_acquireRawDepthConfidenceImage(session_, frame_, &raw_conf_image) == AR_SUCCESS &&
                raw_conf_image != nullptr) {
                ArImage_getPlaneData(session_, raw_conf_image, 0, &cdata, &clen);
            }

            int32_t rw = 0, rh = 0;
            const uint8_t* rdata = nullptr;
            int32_t rlen = 0;
            ArImage_getWidth(session_, raw_depth_image, &rw);
            ArImage_getHeight(session_, raw_depth_image, &rh);
            ArImage_getPlaneData(session_, raw_depth_image, 0, &rdata, &rlen);
            int valid_anchors = 0;
            if (rdata && rw > 0 && rh > 0) {
                const uint16_t* d16 = reinterpret_cast<const uint16_t*>(rdata);
                const int total_px = rw * rh;
                const int step = std::max(1, total_px / 64);
                const bool has_conf = (cdata != nullptr && clen >= total_px);
                for (int i = 0; i < total_px; i += step) {
                    if (d16[i] > 100 && d16[i] < 3000 && (!has_conf || cdata[i] >= 140)) {
                        valid_anchors++;
                    }
                }
            }
            if (raw_conf_image != nullptr) {
                ArImage_release(raw_conf_image);
            }
            ArImage_release(raw_depth_image);
            if (valid_anchors >= 12) {
                min_points = 0;
            }
        }
    }

    const bool tier1_satisfied = (min_points <= 0) || (valid_arcore_pts >= min_points);
    bool need_live_sift_check = false;
    int effective_min_points = min_points;
    if (!tier1_satisfied &&
        gatekeeper_config_.enable_sift_gatekeeper &&
        tracking_state == AR_TRACKING_STATE_TRACKING) {
        const bool probe_allowed =
            has_previous_keyframe_ ||
            (last_sift_probe_ts_ns_ == 0) ||
            ((timestamp_ns - last_sift_probe_ts_ns_) >= gatekeeper_config_.live_sift_probe_interval_ns);
        if (probe_allowed) {
            need_live_sift_check = true;
            effective_min_points = 0;
        }
    }

    const bool prev_has_keyframe = has_previous_keyframe_;
    const Eigen::Matrix4f prev_keyframe_pose = last_keyframe_T_wc_;
    const uint64_t prev_keyframe_count = accepted_keyframe_count_;

    if (!EvaluateKeyframeGates(
            tracking_state,
            T_wc_cv,
            timestamp_ns,
            world_pts,
            effective_min_points,
            -1.0f,
            visible_sift_3d)) {
        return false;
    }

    // 4. Acquire CPU camera image (YUV_420_888), verify adaptive sharpness, convert via NEON, and release immediately
    ArImage* ar_image = nullptr;
    const ArStatus img_status = ArFrame_acquireCameraImage(session_, frame_, &ar_image);
    if (img_status != AR_SUCCESS || ar_image == nullptr) {
        has_previous_keyframe_ = prev_has_keyframe;
        last_keyframe_T_wc_ = prev_keyframe_pose;
        accepted_keyframe_count_ = prev_keyframe_count;
        LOGW("ArFrame_acquireCameraImage failed with status=%d, ar_image=%p", (int)img_status, ar_image);
        return false;
    }

    int32_t img_w = 0;
    int32_t img_h = 0;
    int32_t y_row_stride = 0;
    int32_t uv_row_stride = 0;
    int32_t uv_pixel_stride = 0;
    const uint8_t* y_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    const uint8_t* v_ptr = nullptr;
    int32_t y_len = 0;
    int32_t u_len = 0;
    int32_t v_len = 0;

    ArImage_getWidth(session_, ar_image, &img_w);
    ArImage_getHeight(session_, ar_image, &img_h);
    ArImage_getPlaneRowStride(session_, ar_image, 0, &y_row_stride);
    ArImage_getPlaneRowStride(session_, ar_image, 1, &uv_row_stride);
    ArImage_getPlanePixelStride(session_, ar_image, 1, &uv_pixel_stride);
    ArImage_getPlaneData(session_, ar_image, 0, &y_ptr, &y_len);
    ArImage_getPlaneData(session_, ar_image, 1, &u_ptr, &u_len);
    ArImage_getPlaneData(session_, ar_image, 2, &v_ptr, &v_len);

    const float frame_sharpness =
        ComputeLuminanceSharpnessScore(y_ptr, img_w, img_h, y_row_stride);
    if (frame_sharpness >= 0.0f && EvaluateAndUpdateSharpnessGate(frame_sharpness)) {
        ArImage_release(ar_image);
        has_previous_keyframe_ = prev_has_keyframe;
        last_keyframe_T_wc_ = prev_keyframe_pose;
        accepted_keyframe_count_ = prev_keyframe_count;
        LOGI("Keyframe rejected by adaptive sharpness blur gate (score=%.1f, baseline=%.1f, v=%.2f m/s)",
             frame_sharpness, running_sharpness_baseline_, last_linear_velocity_m_s_);
        return false;
    }

    LiveSift2dStats live_sift_2d;
    if (need_live_sift_check) {
        last_sift_probe_ts_ns_ = timestamp_ns;
        live_sift_2d = DetectSift2dFromLuminance(
            y_ptr, img_w, img_h, y_row_stride, gatekeeper_config_.sift_2d_max_dim);
        {
            std::lock_guard<std::mutex> lock(telemetry_mutex_);
            last_detected_sift_2d_points_ = live_sift_2d.keypoint_count;
            last_detected_sift_2d_ts_ns_ = timestamp_ns;
        }
        const bool tier2_ok =
            ((valid_arcore_pts + visible_sift_3d) >= min_points) &&
            (live_sift_2d.keypoint_count >= gatekeeper_config_.min_sift_2d_keypoints_with_3d) &&
            (live_sift_2d.occupied_grid_cells >= gatekeeper_config_.min_sift_2d_grid_cells_with_3d);
        const bool tier3_ok =
            (live_sift_2d.keypoint_count >= gatekeeper_config_.min_sift_2d_bootstrap_keypoints) &&
            (live_sift_2d.occupied_grid_cells >= gatekeeper_config_.min_sift_2d_bootstrap_grid_cells);
        if (!tier2_ok && !tier3_ok) {
            ArImage_release(ar_image);
            has_previous_keyframe_ = prev_has_keyframe;
            last_keyframe_T_wc_ = prev_keyframe_pose;
            accepted_keyframe_count_ = prev_keyframe_count;
            LOGI("Keyframe rejected by SIFT gatekeeper (ar=%d, sift3d=%d, sift2d=%d, cells=%d/16)",
                 valid_arcore_pts, visible_sift_3d, live_sift_2d.keypoint_count, live_sift_2d.occupied_grid_cells);
            return false;
        }
    }

    KeyframePacket packet;
    packet.frame_id = accepted_keyframe_count_;
    packet.timestamp_ns = timestamp_ns;
    packet.T_wc = T_wc_cv;
    packet.cpu_intrinsics = cpu_intrinsics;
    if (packet.cpu_intrinsics.width <= 0 || packet.cpu_intrinsics.height <= 0) {
        packet.cpu_intrinsics.width = img_w;
        packet.cpu_intrinsics.height = img_h;
    }
    if (packet.cpu_intrinsics.fx <= 0.0f || packet.cpu_intrinsics.fy <= 0.0f) {
        const float default_focal = static_cast<float>(packet.cpu_intrinsics.width) * 0.85f;
        packet.cpu_intrinsics.fx = default_focal;
        packet.cpu_intrinsics.fy = default_focal;
        packet.cpu_intrinsics.cx = static_cast<float>(packet.cpu_intrinsics.width) * 0.5f;
        packet.cpu_intrinsics.cy = static_cast<float>(packet.cpu_intrinsics.height) * 0.5f;
    }
    packet.world_pts = std::move(world_pts);
    packet.depth_rotation_cw_deg =
        ComputeGravityUprightRotationCwDeg(T_wc_cv, display_rotation_);

    if (y_ptr && u_ptr && v_ptr && img_w > 0 && img_h > 0) {
        packet.rgb_full.resize(static_cast<size_t>(img_w) * static_cast<size_t>(img_h) * 3u);
        Yuv420ToRgb888Neon(
            y_ptr,
            u_ptr,
            v_ptr,
            img_w,
            img_h,
            y_row_stride,
            uv_row_stride,
            uv_pixel_stride,
            packet.rgb_full.data());
    }

    // Immediately release ArImage handle back to ARCore
    ArImage_release(ar_image);

    if (packet.rgb_full.empty()) {
        return false;
    }

    // 5. Optional Dense Depth 16-bit acquisition (when AUTOMATIC depth mode is active)
    int dense_status_code = -1;
    if (automatic_depth_supported_) {
        ArImage* dense_depth_image = nullptr;
        const ArStatus dense_status =
            ArFrame_acquireDepthImage16Bits(session_, frame_, &dense_depth_image);
        dense_status_code = static_cast<int>(dense_status);
        if (dense_status == AR_SUCCESS && dense_depth_image != nullptr) {
            CopyRawDepthPlane16Bits(
                session_,
                dense_depth_image,
                packet.dense_depth_mm,
                packet.dense_depth_w,
                packet.dense_depth_h);
            ArImage_release(dense_depth_image);
        }
    }

    // 6. Optional Raw Depth 16-bit & 8-bit Confidence acquisition
    int raw_depth_status_code = -1;
    int raw_conf_status_code = -1;
    if (raw_depth_supported_ || automatic_depth_supported_) {
        ArImage* raw_depth_image = nullptr;
        ArImage* raw_conf_image = nullptr;
        const ArStatus depth_status =
            ArFrame_acquireRawDepthImage16Bits(session_, frame_, &raw_depth_image);
        const ArStatus conf_status =
            ArFrame_acquireRawDepthConfidenceImage(session_, frame_, &raw_conf_image);
        raw_depth_status_code = static_cast<int>(depth_status);
        raw_conf_status_code = static_cast<int>(conf_status);

        if (depth_status == AR_SUCCESS && conf_status == AR_SUCCESS &&
            raw_depth_image != nullptr && raw_conf_image != nullptr) {
            CopyRawDepthPlane16Bits(
                session_,
                raw_depth_image,
                packet.raw_depth_mm,
                packet.raw_depth_w,
                packet.raw_depth_h);
            CopyRawDepthConfidencePlane8Bits(
                session_,
                raw_conf_image,
                packet.raw_depth_conf,
                packet.raw_depth_w,
                packet.raw_depth_h);
        }

        if (raw_depth_image != nullptr) {
            ArImage_release(raw_depth_image);
        }
        if (raw_conf_image != nullptr) {
            ArImage_release(raw_conf_image);
        }
    }

#ifdef __ANDROID__
    const uint64_t kf_id = packet.frame_id;
    const Eigen::Vector3f cam_pos = packet.T_wc.block<3, 1>(0, 3);
    const int pc_total = static_cast<int>(packet.world_pts.size());
    const int pc_valid = last_valid_feature_points_;
    const int dense_w = packet.dense_depth_w;
    const int dense_h = packet.dense_depth_h;
    const int raw_w = packet.raw_depth_w;
    const int raw_h = packet.raw_depth_h;
    const int rot_deg = packet.depth_rotation_cw_deg;
#else
    (void)dense_status_code;
    (void)raw_depth_status_code;
    (void)raw_conf_status_code;
#endif

    const bool pushed_clean = out_queue.PushDropOldest(std::move(packet));
#ifdef __ANDROID__
    LOGI("Captured KF #%llu: pos=(%.2f,%.2f,%.2f), rot=%d, pc=%d(valid=%d), sift3d=%d, sift2d=%d(%d/16), dense=%d(%dx%d), raw=%d/%d(%dx%d), q=%zu(drop=%zu)",
         static_cast<unsigned long long>(kf_id),
         cam_pos.x(), cam_pos.y(), cam_pos.z(), rot_deg,
         pc_total, pc_valid,
         visible_sift_3d, live_sift_2d.keypoint_count, live_sift_2d.occupied_grid_cells,
         dense_status_code, dense_w, dense_h,
         raw_depth_status_code, raw_conf_status_code, raw_w, raw_h,
         out_queue.Size(), out_queue.DroppedCount());
    if (!pushed_clean) {
        LOGW("capture_to_depth_queue dropped oldest keyframe (total_drops=%zu)", out_queue.DroppedCount());
    }
#else
    (void)pushed_clean;
#endif
    return true;
#else
    (void)camera_texture_id;
    (void)out_queue;
    return false;
#endif
}

}  // namespace pocketscan

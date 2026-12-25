#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <arcore_c_api.h>
#include <cstdint>
#include <mutex>
#include <vector>

#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"

namespace pocketscan {

/**
 * Mock ARCore frame input structure for deterministic unit testing and
 * offline simulation of Step 1 (ARCore C API Capture & Keyframe Gatekeeper).
 */
struct MockArFrameInput {
    uint64_t frame_id = 0;
    int64_t timestamp_ns = 0;
    ArTrackingState tracking_state = AR_TRACKING_STATE_TRACKING;

    // Camera-to-World pose in ARCore OpenGL convention (+X right, +Y up, -Z forward)
    Eigen::Matrix4f T_wc_gl = Eigen::Matrix4f::Identity();

    // CPU image intrinsics
    Intrinsics cpu_intrinsics{500.0f, 500.0f, 320.0f, 240.0f, 640, 480};

    // YUV_420_888 planes and strides
    const uint8_t* y_ptr = nullptr;
    const uint8_t* u_ptr = nullptr;
    const uint8_t* v_ptr = nullptr;
    int y_row_stride = 0;
    int uv_row_stride = 0;
    int uv_pixel_stride = 1;

    // Sparse 3D feature points in ARCore world space [x, y, z, confidence]^T
    std::vector<Eigen::Vector4f> world_pts;

    // Optional Raw Depth 16-bit (mm) and 8-bit confidence buffers
    std::vector<uint16_t> raw_depth_mm;
    std::vector<uint8_t> raw_depth_conf;
    int raw_depth_w = 0;
    int raw_depth_h = 0;

    // Optional Dense Hardware Depth 16-bit (mm) buffer
    std::vector<uint16_t> dense_depth_mm;
    int dense_depth_w = 0;
    int dense_depth_h = 0;

    // Optional updated ROI anchor pose in OpenGL world space (for relocalization tests)
    bool has_anchor_pose = false;
    ArTrackingState anchor_tracking_state = AR_TRACKING_STATE_TRACKING;
    Eigen::Matrix4f T_wa_gl = Eigen::Matrix4f::Identity();
};

struct LiveSift2dStats {
    int keypoint_count = 0;
    int occupied_grid_cells = 0;
};

/**
 * Runtime-tunable parameters for `ArCoreTracker`'s 3-stage keyframe gatekeeper.
 */
struct KeyframeGatekeeperConfig {
    int min_valid_feature_points = 25;
    int live_min_valid_feature_points = 12;
    float min_point_confidence = 0.2f;
    float max_angular_velocity_rad_per_sec = 1.2f;
    float min_translation_delta_m = 0.05f;
    float min_rotation_delta_rad = 10.0f * 3.14159265358979323846f / 180.0f;
    float min_textured_sharpness_baseline = 25.0f;
    float guaranteed_crisp_sharpness = 110.0f;
    float severe_blur_sharpness_ratio = 0.18f;
    float motion_blur_sharpness_ratio = 0.38f;
    float motion_blur_linear_velocity_mps = 0.08f;
    float motion_blur_angular_velocity_rad_ps = 0.35f;
    bool enable_sift_gatekeeper = true;
    float min_auxiliary_point_confidence = 0.15f;
    float max_auxiliary_point_depth_m = 4.50f;
    int sift_2d_max_dim = 240;
    int min_sift_2d_keypoints_with_3d = 20;
    int min_sift_2d_grid_cells_with_3d = 3;
    int min_sift_2d_bootstrap_keypoints = 40;
    int min_sift_2d_bootstrap_grid_cells = 5;
    int64_t live_sift_probe_interval_ns = 120'000'000LL;
};

/**
 * Step 1: Real-Time Capture, VIO Pose Tracking & Keyframe Gatekeeper via ARCore C API.
 *
 * Responsibilities:
 *   1. Manages native ArSession, ArConfig, ArFrame, and ROI ArAnchor lifecycle.
 *   2. Converts ARCore OpenGL camera poses (T_wc^gl) to Computer Vision convention (T_wc^cv).
 *   3. Handles tracking pause/resume relocalization relative to the 3D ROI anchor.
 *   4. Applies the 3-stage Keyframe Gatekeeper:
 *        - Gate 1: AR_TRACKING_STATE_TRACKING and >= 25 valid points (conf >= 0.4)
 *        - Gate 2: Anti-blur angular velocity omega < 1.2 rad/s
 *        - Gate 3: Translation baseline > 0.05 m (5 cm) OR rotation angle > 10 deg
 *   5. Acquires and immediately releases ArImage (YUV_420_888), ArPointCloud, and
 *      optional Raw Depth buffers with zero handle leaks, pushing KeyframePackets
 *      into the bounded SPSC LockFreeRingBuffer.
 */
class ArCoreTracker {
public:
    static constexpr int kMinValidFeaturePoints = 25;
    static constexpr float kMinPointConfidence = 0.2f;
    static constexpr float kMaxAngularVelocityRadPerSec = 1.2f;
    static constexpr float kMinTranslationDeltaMeters = 0.05f;
    static constexpr float kMinRotationDeltaRad = 10.0f * 3.14159265358979323846f / 180.0f;
    static constexpr float kMinTexturedSharpnessBaseline = 25.0f;
    static constexpr float kGuaranteedCrispSharpness = 110.0f;
    static constexpr float kSevereBlurSharpnessRatio = 0.18f;
    static constexpr float kMotionBlurSharpnessRatio = 0.38f;
    static constexpr float kMotionBlurLinearVelocityThresholdMps = 0.08f;
    static constexpr float kMotionBlurAngularVelocityThresholdRadPs = 0.35f;

    ArCoreTracker() = default;
    ~ArCoreTracker();

    ArCoreTracker(const ArCoreTracker&) = delete;
    ArCoreTracker& operator=(const ArCoreTracker&) = delete;

    /**
     * Creates (if needed), configures, and resumes the native ArSession.
     * Configures:
     *   - AR_FOCUS_MODE_FIXED
     *   - AR_DEPTH_MODE_RAW_DEPTH_ONLY (if supported) or AR_DEPTH_MODE_DISABLED
     *   - AR_PLANE_FINDING_MODE_HORIZONTAL
     */
    bool OnResume(void* env, void* context, void* activity);

    /**
     * Pauses the active ArSession.
     */
    void OnPause();

    /**
     * Updates the display rotation and viewport dimensions on the ArSession.
     */
    void OnSurfaceChanged(int rotation, int width, int height);

    /**
     * Binds the OpenGL ES external camera texture ID to the ArSession.
     */
    void SetCameraTextureName(uint32_t texture_id);

    /**
     * Sets or updates the 3D Region-of-Interest (ROI) bounding box in world coordinates,
     * anchoring an ArAnchor at the box center to support tracking relocalization.
     */
    void SetRoiBoundingBox(const Eigen::AlignedBox3f& roi_box_world);

    /**
     * Resets keyframe gatekeeper history and relocalization state for a new scan.
     */
    void ResetKeyframeState();

    /**
     * Steps the live ARCore session (ArSession_update) on the GL/AR thread and,
     * if the current frame passes all keyframe gates, extracts a KeyframePacket
     * and pushes it into out_queue using PushDropOldest.
     *
     * @return true if a new KeyframePacket was captured and enqueued.
     */
    bool UpdateAndCaptureKeyframe(
        uint32_t camera_texture_id,
        LockFreeRingBuffer<KeyframePacket, 4>& out_queue,
        bool capture_enabled = true);

    /**
     * Processes a mock ARCore frame through the exact same coordinate conversion,
     * anchor relocalization, 3-stage keyframe gatekeeper, NEON YUV->RGB888 conversion,
     * and lock-free queue insertion pipeline.
     *
     * @return true if the mock frame passed all gates and was enqueued.
     */
    bool ProcessMockFrame(
        const MockArFrameInput& mock_frame,
        LockFreeRingBuffer<KeyframePacket, 4>& out_queue,
        KeyframePacket* out_captured_packet = nullptr,
        bool capture_enabled = true);

    /**
     * Converts a 4x4 Camera-to-World pose from ARCore OpenGL convention
     * (+X right, +Y up, -Z forward) to Computer Vision convention
     * (+X right, +Y down, +Z forward):
     *   T_wc^cv = T_wc^gl * diag(1, -1, -1, 1)
     */
    static Eigen::Matrix4f ConvertGlPoseToCvPose(const Eigen::Matrix4f& T_wc_gl);

    /**
     * Computes the geodesic rotation angle in radians between two 3x3 rotation matrices
     * on SO(3): arccos(clamp((Tr(R_a^T * R_b) - 1) / 2, -1, 1)).
     */
    static float ComputeRotationAngleRad(const Eigen::Matrix3f& R_a, const Eigen::Matrix3f& R_b);

    /**
     * Computes the clockwise rotation (0, 90, 180, 270 degrees) needed to orient the
     * raw camera sensor image gravity-upright for monocular depth inference.
     */
    static int ComputeGravityUprightRotationCwDeg(
        const Eigen::Matrix4f& T_wc_cv,
        int fallback_display_rotation = -1);

    /**
     * Counts the number of sparse 3D points with confidence >= min_confidence.
     */
    static int CountValidFeaturePoints(
        const std::vector<Eigen::Vector4f>& world_pts,
        float min_confidence = kMinPointConfidence);

    /**
     * Computes the rigid world-space relocalization correction matrix
     *   T_reloc = T_wa_initial * (T_wa_current)^(-1)
     * that maps current world coordinates back into the initial canonical TSDF world frame.
     */
    static Eigen::Matrix4f ComputeAnchorRelocalizationDelta(
        const Eigen::Matrix4f& T_wa_initial,
        const Eigen::Matrix4f& T_wa_current);

    /**
     * Gate 3 check: returns true if no previous keyframe exists, or if the
     * SE(3) baseline from last_keyframe_T_wc_ exceeds 5 cm translation OR 10 degrees rotation.
     */
    bool ShouldSelectKeyframe(const Eigen::Matrix4f& T_wc_curr) const;

    /**
     * Computes a resolution-normalized strided Laplacian variance sharpness score
     * directly on the Y luminance plane (< 0.2 ms on 1080p mobile frames).
     * Returns -1.0f if the Y buffer is null or too small.
     */
    static float ComputeLuminanceSharpnessScore(
        const uint8_t* y_ptr,
        int width,
        int height,
        int y_row_stride);

    /**
     * Fast detection-only VLFeat SIFT on downsampled Y luminance plane (no descriptors)
     * plus 4x4 spatial-grid cell occupancy count.
     */
    static LiveSift2dStats DetectSift2dFromLuminance(
        const uint8_t* y_ptr,
        int width,
        int height,
        int y_row_stride,
        int max_dim = 240);

    /**
     * Stores auxiliary 3D world landmarks (e.g. recent 3D SIFT keypoints) used as a
     * visibility fallback when per-frame ARCore ArPointCloud is sparse.
     */
    void SetAuxiliaryWorldPoints(std::vector<Eigen::Vector4f> world_pts);

    /**
     * Counts auxiliary 3D world landmarks visible in the current camera frustum.
     */
    int CountVisibleAuxiliaryPoints(
        const Eigen::Matrix4f& T_wc_cv,
        const Intrinsics& intrinsics) const;

    /**
     * Full 3-stage keyframe gatekeeper evaluation (Gate 1 + Gate 2 + Gate 3).
     * Also updates frame-to-frame angular/linear velocity and adaptive visual
     * sharpness blur gate state when `frame_sharpness >= 0.0f`.
     */
    bool EvaluateKeyframeGates(
        ArTrackingState tracking_state,
        const Eigen::Matrix4f& T_wc_curr,
        int64_t timestamp_ns,
        const std::vector<Eigen::Vector4f>& world_pts,
        int min_valid_points = kMinValidFeaturePoints,
        float frame_sharpness = -1.0f,
        int visible_sift_3d_points = 0,
        LiveSift2dStats live_sift_2d = {});

    /**
     * Copies the 8-float transformed camera texture UV coordinates corresponding
     * to the 4 OpenGL NDC quad vertices [(-1, -1), (1, -1), (-1, 1), (1, 1)].
     */
    void GetCameraTextureUvs(float* out_uvs) const noexcept;

    /**
     * Copies the 8-float display-to-CPU-image transformed texture UV coordinates
     * for rotation-correct Picture-in-Picture depth heatmap rendering.
     */
    void GetCpuImageTextureUvs(float* out_uvs) const noexcept;

    /**
     * Copies the 16-float column-major OpenGL View-Projection matrix (proj * view)
     * of the active AR camera, aligning 3D world feature points directly with the camera image.
     */
    bool GetCameraViewProjectionMatrix(float* out_16_floats) const noexcept;

    /**
     * Returns the live 3D sparse feature point cloud acquired from ArPointCloud on the latest frame.
     */
    std::vector<Eigen::Vector4f> GetLatestPointCloud() const;

    /**
     * Camera position and position transition telemetry for on-screen debugging.
     */
    Eigen::Vector3f GetCurrentPosition() const noexcept;
    Eigen::Vector3f GetPositionTransition() const noexcept;
    float GetPositionTransitionDistance() const noexcept;

    /**
     * Manually sets the initial anchor pose in OpenGL world coordinates (used by
     * SetRoiBoundingBox and unit tests).
     */
    void SetInitialAnchorPoseGl(const Eigen::Matrix4f& T_wa_gl);

    void SetGatekeeperConfig(const KeyframeGatekeeperConfig& config) noexcept {
        gatekeeper_config_ = config;
    }
    const KeyframeGatekeeperConfig& GetGatekeeperConfig() const noexcept {
        return gatekeeper_config_;
    }

    ArTrackingState GetTrackingState() const noexcept { return last_tracking_state_; }
    uint64_t GetAcceptedKeyframeCount() const noexcept { return accepted_keyframe_count_; }
    int GetLastValidFeaturePoints() const noexcept { return last_valid_feature_points_; }
    int GetLastVisibleSift3dPoints() const noexcept;
    int GetLastDetectedSift2dPoints() const noexcept;
    int GetLastLiveSiftPoints() const noexcept;
    int GetLastPointCloudPointCount() const noexcept { return last_point_cloud_point_count_; }
    float GetLastAngularVelocityRadPerSec() const noexcept { return last_angular_velocity_rad_s_; }
    float GetLastLinearVelocityMetersPerSec() const noexcept { return last_linear_velocity_m_s_; }
    float GetLastSharpnessScore() const noexcept { return last_sharpness_score_; }
    float GetRunningSharpnessBaseline() const noexcept { return running_sharpness_baseline_; }
    bool IsRawDepthSupported() const noexcept { return raw_depth_supported_; }
    bool IsAutomaticDepthSupported() const noexcept { return automatic_depth_supported_; }
    bool HasActiveSession() const noexcept { return session_ != nullptr; }
    const Eigen::Matrix4f& GetLastKeyframePoseCv() const noexcept { return last_keyframe_T_wc_; }
    const Eigen::Matrix4f& GetRelocalizationTransform() const noexcept { return T_reloc_world_; }

private:
    bool EvaluateAndUpdateSharpnessGate(float frame_sharpness);

    void UpdateAnchorRelocalizationFromSession();
    void UpdateAnchorRelocalizationFromGlPose(
        ArTrackingState camera_tracking_state,
        bool has_anchor_pose,
        ArTrackingState anchor_tracking_state,
        const Eigen::Matrix4f& T_wa_gl_current);

    ArSession* session_ = nullptr;
    ArFrame* frame_ = nullptr;
    ArAnchor* roi_anchor_ = nullptr;

    bool install_requested_ = false;
    bool automatic_depth_supported_ = false;
    bool raw_depth_supported_ = false;
    int display_rotation_ = 0;
    int viewport_width_ = 0;
    int viewport_height_ = 0;
    uint32_t camera_texture_id_ = 0;

    Eigen::AlignedBox3f roi_box_world_{
        Eigen::Vector3f(-0.25f, -0.25f, -0.25f),
        Eigen::Vector3f(0.25f, 0.25f, 0.25f)};

    // Anchor relocalization state
    bool has_initial_anchor_pose_ = false;
    bool was_tracking_paused_ = false;
    Eigen::Matrix4f initial_anchor_T_wa_ = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f T_reloc_world_ = Eigen::Matrix4f::Identity();

    // Frame-to-frame angular/linear velocity & adaptive sharpness state (Gate 2)
    bool has_previous_frame_ = false;
    int64_t prev_frame_timestamp_ns_ = 0;
    Eigen::Matrix4f prev_frame_T_wc_ = Eigen::Matrix4f::Identity();
    float last_angular_velocity_rad_s_ = 0.0f;
    float last_linear_velocity_m_s_ = 0.0f;
    float last_sharpness_score_ = 0.0f;
    float running_sharpness_baseline_ = 0.0f;

    // Keyframe baseline state (Gate 3)
    KeyframeGatekeeperConfig gatekeeper_config_{};
    bool has_previous_keyframe_ = false;
    Eigen::Matrix4f last_keyframe_T_wc_ = Eigen::Matrix4f::Identity();
    uint64_t accepted_keyframe_count_ = 0;

    // Live telemetry & camera state
    mutable std::mutex telemetry_mutex_;
    Eigen::Vector3f current_camera_pos_{0.0f, 0.0f, 0.0f};
    Eigen::Vector3f current_pos_transition_{0.0f, 0.0f, 0.0f};
    float current_trans_distance_ = 0.0f;
    bool has_initial_pos_ = false;
    Eigen::Vector3f initial_camera_pos_{0.0f, 0.0f, 0.0f};

    std::vector<Eigen::Vector4f> latest_point_cloud_;
    std::vector<Eigen::Vector4f> auxiliary_world_pts_;
    bool has_camera_vp_matrix_ = false;
    Eigen::Matrix4f camera_vp_matrix_ = Eigen::Matrix4f::Identity();

    ArTrackingState last_tracking_state_ = AR_TRACKING_STATE_PAUSED;
    int last_valid_feature_points_ = 0;
    int last_visible_sift_3d_points_ = 0;
    int last_detected_sift_2d_points_ = 0;
    int64_t last_detected_sift_2d_ts_ns_ = 0;
    int64_t last_sift_probe_ts_ns_ = 0;
    int64_t last_frame_ts_ns_ = 0;
    int last_point_cloud_point_count_ = 0;

    // Display-transformed camera texture UV coordinates [u0,v0, u1,v1, u2,v2, u3,v3]
    float camera_texture_uvs_[8] = {
        0.0f, 1.0f,
        1.0f, 1.0f,
        0.0f, 0.0f,
        1.0f, 0.0f,
    };

    // Display-to-CPU image transformed texture UV coordinates
    float cpu_image_uvs_[8] = {
        0.0f, 1.0f,
        1.0f, 1.0f,
        0.0f, 0.0f,
        1.0f, 0.0f,
    };
};

}  // namespace pocketscan

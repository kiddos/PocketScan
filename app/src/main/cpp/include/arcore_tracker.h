#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <arcore_c_api.h>
#include <cstdint>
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
    static constexpr float kMinPointConfidence = 0.4f;
    static constexpr float kMaxAngularVelocityRadPerSec = 1.2f;
    static constexpr float kMinTranslationDeltaMeters = 0.05f;
    static constexpr float kMinRotationDeltaRad = 10.0f * 3.14159265358979323846f / 180.0f;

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
        LockFreeRingBuffer<KeyframePacket, 4>& out_queue);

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
        KeyframePacket* out_captured_packet = nullptr);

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
     * Full 3-stage keyframe gatekeeper evaluation (Gate 1 + Gate 2 + Gate 3).
     * Also updates frame-to-frame angular velocity tracking state.
     */
    bool EvaluateKeyframeGates(
        ArTrackingState tracking_state,
        const Eigen::Matrix4f& T_wc_curr,
        int64_t timestamp_ns,
        const std::vector<Eigen::Vector4f>& world_pts,
        int min_valid_points = kMinValidFeaturePoints);

    /**
     * Copies the 8-float transformed camera texture UV coordinates corresponding
     * to the 4 OpenGL NDC quad vertices [(-1, -1), (1, -1), (-1, 1), (1, 1)].
     */
    void GetCameraTextureUvs(float* out_uvs) const noexcept;

    /**
     * Manually sets the initial anchor pose in OpenGL world coordinates (used by
     * SetRoiBoundingBox and unit tests).
     */
    void SetInitialAnchorPoseGl(const Eigen::Matrix4f& T_wa_gl);

    ArTrackingState GetTrackingState() const noexcept { return last_tracking_state_; }
    uint64_t GetAcceptedKeyframeCount() const noexcept { return accepted_keyframe_count_; }
    int GetLastValidFeaturePoints() const noexcept { return last_valid_feature_points_; }
    int GetLastPointCloudPointCount() const noexcept { return last_point_cloud_point_count_; }
    float GetLastAngularVelocityRadPerSec() const noexcept { return last_angular_velocity_rad_s_; }
    bool IsRawDepthSupported() const noexcept { return raw_depth_supported_; }
    bool IsAutomaticDepthSupported() const noexcept { return automatic_depth_supported_; }
    bool HasActiveSession() const noexcept { return session_ != nullptr; }
    const Eigen::Matrix4f& GetLastKeyframePoseCv() const noexcept { return last_keyframe_T_wc_; }
    const Eigen::Matrix4f& GetRelocalizationTransform() const noexcept { return T_reloc_world_; }

private:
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

    // Frame-to-frame angular velocity state (Gate 2)
    bool has_previous_frame_ = false;
    int64_t prev_frame_timestamp_ns_ = 0;
    Eigen::Matrix4f prev_frame_T_wc_ = Eigen::Matrix4f::Identity();
    float last_angular_velocity_rad_s_ = 0.0f;

    // Keyframe baseline state (Gate 3)
    bool has_previous_keyframe_ = false;
    Eigen::Matrix4f last_keyframe_T_wc_ = Eigen::Matrix4f::Identity();
    uint64_t accepted_keyframe_count_ = 0;

    // Telemetry state
    ArTrackingState last_tracking_state_ = AR_TRACKING_STATE_PAUSED;
    int last_valid_feature_points_ = 0;
    int last_point_cloud_point_count_ = 0;

    // Display-transformed camera texture UV coordinates [u0,v0, u1,v1, u2,v2, u3,v3]
    float camera_texture_uvs_[8] = {
        0.0f, 1.0f,
        1.0f, 1.0f,
        0.0f, 0.0f,
        1.0f, 0.0f,
    };
};

}  // namespace pocketscan

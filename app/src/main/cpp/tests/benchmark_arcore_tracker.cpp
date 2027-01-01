#include "benchmark_arcore_tracker.h"

#include <utility>

#include "image_preprocess_neon.h"

namespace pocketscan {

bool BenchmarkArCoreTracker::ProcessMockFrame(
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
            kDefaultMinValidFeaturePoints,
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

std::vector<KeyframePacket> BenchmarkArCoreTracker::ProcessMockSequence(
    const std::vector<MockArFrameInput>& frames,
    bool capture_enabled) {
    LockFreeRingBuffer<KeyframePacket, 4> queue;
    std::vector<KeyframePacket> accepted;
    accepted.reserve(frames.size());
    for (const auto& frame : frames) {
        KeyframePacket captured;
        if (ProcessMockFrame(frame, queue, &captured, capture_enabled)) {
            KeyframePacket popped;
            queue.TryPop(popped);
            accepted.push_back(std::move(captured));
        }
    }
    return accepted;
}

}  // namespace pocketscan

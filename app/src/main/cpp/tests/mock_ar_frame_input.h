#pragma once

#include <Eigen/Dense>
#include <arcore_c_api.h>
#include <cstdint>
#include <vector>

#include "keyframe_packet.h"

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

}  // namespace pocketscan

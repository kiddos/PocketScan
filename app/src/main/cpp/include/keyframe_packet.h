#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <vector>

namespace pocketscan {

/**
 * Pinhole camera intrinsics for a specific image resolution.
 */
struct Intrinsics {
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    int width = 0;
    int height = 0;

    /**
     * Scales focal lengths (fx, fy) and principal point (cx, cy) from the
     * current resolution (width, height) to (target_w, target_h).
     */
    Intrinsics ScaleTo(int target_w, int target_h) const {
        if (width <= 0 || height <= 0 || target_w <= 0 || target_h <= 0) {
            return {0.0f, 0.0f, 0.0f, 0.0f, target_w, target_h};
        }
        const float sx = static_cast<float>(target_w) / static_cast<float>(width);
        const float sy = static_cast<float>(target_h) / static_cast<float>(height);
        return {fx * sx, fy * sy, cx * sx, cy * sy, target_w, target_h};
    }
};

/**
 * Per-keyframe packet captured on the 30 FPS ARCore thread and passed via
 * a lock-free SPSC ring buffer to the Depth Inference & Metric Alignment worker.
 */
struct KeyframePacket {
    uint64_t frame_id = 0;
    int64_t timestamp_ns = 0;

    // Camera-to-World pose in Computer Vision convention (+X right, +Y down, +Z forward)
    Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();

    // Intrinsics for the raw CPU image resolution (W_cpu x H_cpu)
    Intrinsics cpu_intrinsics{};

    // Contiguous W_cpu x H_cpu x 3 RGB888 image
    std::vector<uint8_t> rgb_full;

    // ARCore sparse 3D points in world coordinates: [x, y, z, confidence]^T
    std::vector<Eigen::Vector4f> world_pts;

    // Optional ARCore Raw Depth anchor data (16-bit millimeters + 8-bit confidence)
    std::vector<uint16_t> raw_depth_mm;
    std::vector<uint8_t> raw_depth_conf;
    int raw_depth_w = 0;
    int raw_depth_h = 0;

    // Optional ARCore Dense Hardware Depth data (16-bit millimeters)
    std::vector<uint16_t> dense_depth_mm;
    int dense_depth_w = 0;
    int dense_depth_h = 0;

    // Clockwise rotation (0, 90, 180, 270) to orient rgb_full gravity-upright for depth inference
    int depth_rotation_cw_deg = 0;
};

/**
 * Aligned metric RGB-D keyframe passed from the Depth Thread to the TSDF Thread.
 */
struct MetricKeyframe {
    uint64_t frame_id = 0;
    int64_t timestamp_ns = 0;

    // Camera-to-World pose in Computer Vision convention (+X right, +Y down, +Z forward)
    Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();

    // Intrinsics scaled to the depth model output resolution (W_m x H_m)
    Intrinsics depth_intrinsics{};

    // Downsampled RGB888 buffer matching depth resolution (W_m x H_m x 3)
    std::vector<uint8_t> rgb_aligned;

    // Per-keyframe depth alignment confidence in [0, 1] derived from fit residual
    float alignment_confidence = 1.0f;

    // Metric-aligned, filtered depth map in meters (W_m x H_m)
    std::vector<float> metric_depth_m;
};

}  // namespace pocketscan

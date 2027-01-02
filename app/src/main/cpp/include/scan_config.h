#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace pocketscan {

/**
 * Phase 5.3: Voxel quality presets matching Kotlin's `VoxelQualityPreset` in `ScanConfig.kt`.
 *   - High Detail: 4.0 mm voxel size, 20.0 mm SDF truncation
 *   - Balanced:    6.0 mm voxel size, 30.0 mm SDF truncation
 *   - Fast:        10.0 mm voxel size, 50.0 mm SDF truncation
 *   - Large Scale: 20.0 mm voxel size, 100.0 mm SDF truncation
 */
enum class VoxelQualityPreset : int {
    kHighDetail = 0,
    kBalanced = 1,
    kFast = 2,
    kLargeScale = 3,
};

/**
 * Phase 5.3: Monocular depth model selector matching Kotlin's `DepthModelType` in `ScanConfig.kt`.
 */
enum class DepthModelType : int {
    kDepthAnythingV2Small = 0,
    kDistillAnyDepthSmall = 1,
    kMoGe2VitS = 2,
    kDepthPro2Small = 3,
    kDepthAnything3Small = 4,
    kArcoreHardwareDepth = 5,
};

struct ScanConfigSpec {
    static constexpr float GetVoxelSizeMeters(VoxelQualityPreset preset) noexcept {
        switch (preset) {
            case VoxelQualityPreset::kHighDetail:
                return 0.0040f;
            case VoxelQualityPreset::kBalanced:
                return 0.0060f;
            case VoxelQualityPreset::kFast:
                return 0.0100f;
            case VoxelQualityPreset::kLargeScale:
                return 0.0200f;
            default:
                return 0.0060f;
        }
    }

    static constexpr float GetSdfTruncMeters(VoxelQualityPreset preset) noexcept {
        switch (preset) {
            case VoxelQualityPreset::kHighDetail:
                return 0.0200f;
            case VoxelQualityPreset::kBalanced:
                return 0.0300f;
            case VoxelQualityPreset::kFast:
                return 0.0500f;
            case VoxelQualityPreset::kLargeScale:
                return 0.1000f;
            default:
                return 0.0300f;
        }
    }

    static constexpr const char* GetModelAssetPath(DepthModelType model) noexcept {
        switch (model) {
            case DepthModelType::kDepthAnythingV2Small:
                return "models/depth_anything_v2_small_fp16.tflite";
            case DepthModelType::kDistillAnyDepthSmall:
                return "models/distill_any_depth_small_fp16.tflite";
            case DepthModelType::kMoGe2VitS:
                return "models/moge_2_vits_normal.tflite";
            case DepthModelType::kDepthPro2Small:
                return "models/depth_pro_2_small_512.tflite";
            case DepthModelType::kDepthAnything3Small:
                return "models/da3_small_504.tflite";
            case DepthModelType::kArcoreHardwareDepth:
                return "arcore_hardware_depth";
            default:
                return "models/depth_anything_v2_small_fp16.tflite";
        }
    }
};

/**
 * Generates the 12 wireframe edges (24 3D vertices = 72 floats) of a 3D Region-of-Interest
 * (ROI) axis-aligned bounding box for OpenGL ES 3.0 `GL_LINES` rendering in `ScanOverlayRenderer`.
 */
inline void BuildRoiWireframeVertices(
    const Eigen::AlignedBox3f& roi_box,
    std::vector<float>& out_vertices) {
    const Eigen::Vector3f lo = roi_box.min();
    const Eigen::Vector3f hi = roi_box.max();

    const Eigen::Vector3f corners[8] = {
        {lo.x(), lo.y(), lo.z()},
        {hi.x(), lo.y(), lo.z()},
        {hi.x(), hi.y(), lo.z()},
        {lo.x(), hi.y(), lo.z()},
        {lo.x(), lo.y(), hi.z()},
        {hi.x(), lo.y(), hi.z()},
        {hi.x(), hi.y(), hi.z()},
        {lo.x(), hi.y(), hi.z()},
    };

    constexpr int kEdges[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0},  // Near/back face
        {4, 5}, {5, 6}, {6, 7}, {7, 4},  // Far/front face
        {0, 4}, {1, 5}, {2, 6}, {3, 7},  // Connecting pillars
    };

    out_vertices.clear();
    out_vertices.reserve(12 * 2 * 3);
    for (int e = 0; e < 12; ++e) {
        for (int end_idx = 0; end_idx < 2; ++end_idx) {
            const Eigen::Vector3f& c = corners[kEdges[e][end_idx]];
            out_vertices.push_back(c.x());
            out_vertices.push_back(c.y());
            out_vertices.push_back(c.z());
        }
    }
}

/**
 * Maps a normalized value t in [0, 1] (0 = near / warm, 1 = far / cool) to an RGB color
 * using a high-contrast Turbo-inspired depth colormap.
 */
inline void MapNormalizedDepthToTurboRgb(
    float t_norm,
    uint8_t& out_r,
    uint8_t& out_g,
    uint8_t& out_b) noexcept {
    const float t = std::clamp(1.0f - t_norm, 0.0f, 1.0f);  // 1.0 = near (warm red/yellow), 0.0 = far (blue)
    const float r = std::clamp(1.5f - std::abs(4.0f * t - 3.0f), 0.0f, 1.0f);
    const float g = std::clamp(1.5f - std::abs(4.0f * t - 2.0f), 0.0f, 1.0f);
    const float b = std::clamp(1.5f - std::abs(4.0f * t - 1.0f), 0.0f, 1.0f);

    out_r = static_cast<uint8_t>(std::lround(r * 255.0f));
    out_g = static_cast<uint8_t>(std::lround(g * 255.0f));
    out_b = static_cast<uint8_t>(std::lround(b * 255.0f));
}

/**
 * Converts a Float32 metric depth map (in meters) into an RGBA8888 Picture-in-Picture (PiP)
 * heatmap image of dimensions `dst_w x dst_h` for `ScanOverlayRenderer`.
 * Pixels with depth <= 0 or outside `[min_depth_m, max_depth_m]` are rendered as dark slate.
 */
inline bool ConvertMetricDepthToRgbaHeatmap(
    const float* depth_m,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    float min_depth_m,
    float max_depth_m,
    std::vector<uint8_t>& out_rgba) {
    if (depth_m == nullptr || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 ||
        max_depth_m <= min_depth_m) {
        out_rgba.clear();
        return false;
    }

    out_rgba.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 4u);
    const float inv_range = 1.0f / (max_depth_m - min_depth_m);

    for (int y = 0; y < dst_h; ++y) {
        const int sy = std::clamp((y * src_h) / dst_h, 0, src_h - 1);
        for (int x = 0; x < dst_w; ++x) {
            const int sx = std::clamp((x * src_w) / dst_w, 0, src_w - 1);
            const float z = depth_m[sy * src_w + sx];
            const size_t out_idx = (static_cast<size_t>(y) * static_cast<size_t>(dst_w) +
                                    static_cast<size_t>(x)) * 4u;

            if (std::isfinite(z) && z >= min_depth_m && z <= max_depth_m) {
                const float t_norm = std::clamp((z - min_depth_m) * inv_range, 0.0f, 1.0f);
                uint8_t r = 0, g = 0, b = 0;
                MapNormalizedDepthToTurboRgb(t_norm, r, g, b);
                out_rgba[out_idx + 0] = r;
                out_rgba[out_idx + 1] = g;
                out_rgba[out_idx + 2] = b;
                out_rgba[out_idx + 3] = 235;
            } else {
                out_rgba[out_idx + 0] = 18;
                out_rgba[out_idx + 1] = 24;
                out_rgba[out_idx + 2] = 34;
                out_rgba[out_idx + 3] = 190;
            }
        }
    }
    return true;
}

}  // namespace pocketscan

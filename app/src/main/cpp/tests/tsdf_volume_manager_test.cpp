#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

#include "keyframe_packet.h"
#include "test_helpers.h"
#include "tsdf_volume_manager.h"

namespace pocketscan {
namespace {

// Helper to render a synthetic metric depth map of a sphere centered at `sphere_center_w`
// with radius `sphere_radius_m` from camera pose `T_wc` (CV convention).
std::vector<float> RenderSyntheticSphereDepth(
    int width,
    int height,
    const Intrinsics& K,
    const Eigen::Matrix4f& T_wc,
    const Eigen::Vector3f& sphere_center_w,
    float sphere_radius_m,
    float background_depth_m = 0.0f) {
    std::vector<float> depth(static_cast<size_t>(width * height), background_depth_m);
    const Eigen::Matrix3f R_wc = T_wc.block<3, 3>(0, 0);
    const Eigen::Vector3f cam_origin_w = T_wc.block<3, 1>(0, 3);

    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const Eigen::Vector3f ray_c(
                (static_cast<float>(u) - K.cx) / K.fx,
                (static_cast<float>(v) - K.cy) / K.fy,
                1.0f);
            const Eigen::Vector3f dir_w = (R_wc * ray_c).normalized();
            const Eigen::Vector3f oc = cam_origin_w - sphere_center_w;
            const float b = oc.dot(dir_w);
            const float c = oc.squaredNorm() - sphere_radius_m * sphere_radius_m;
            const float discriminant = b * b - c;
            if (discriminant > 0.0f) {
                const float t_hit = -b - std::sqrt(discriminant);
                if (t_hit > 0.05f) {
                    const Eigen::Vector3f hit_w = cam_origin_w + t_hit * dir_w;
                    const Eigen::Vector3f hit_c = R_wc.transpose() * (hit_w - cam_origin_w);
                    if (hit_c.z() > 0.05f) {
                        depth[static_cast<size_t>(v * width + u)] = hit_c.z();
                    }
                }
            }
        }
    }
    return depth;
}

// TC-P4-01: 3D ROI Box Point Cropping & Valid Depth Range [0.10 m, 1.50 m]
TEST(TsdfVolumeManagerTest, RoiBoxCroppingMasksOutBackgroundAndOutOfBoundsDepths) {
    TsdfVolumeManager manager(/*voxel_length=*/0.0025f, /*sdf_trunc=*/0.010f);
    // Set ROI box to [-0.2, -0.2, -0.2] to [0.2, 0.2, 0.2] in world space
    manager.SetRoiBoundingBox(-0.20f, -0.20f, -0.20f, 0.20f, 0.20f, 0.20f);

    const Eigen::AlignedBox3f roi = manager.GetRoiBoundingBox();
    EXPECT_NEAR(roi.min().x(), -0.20f, 1e-6f);
    EXPECT_NEAR(roi.max().z(), 0.20f, 1e-6f);

    constexpr int kWidth = 64;
    constexpr int kHeight = 64;
    const Intrinsics K{60.0f, 60.0f, 32.0f, 32.0f, kWidth, kHeight};

    // Place camera at z = -0.50 m looking along +Z toward origin (0, 0, 0)
    Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
    T_wc(2, 3) = -0.50f;

    std::vector<float> raw_depth(static_cast<size_t>(kWidth * kHeight), 0.0f);
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 180);

    size_t expected_inside_roi = 0;
    for (int v = 0; v < kHeight; ++v) {
        for (int u = 0; u < kWidth; ++u) {
            const int idx = v * kWidth + u;
            if (u >= 20 && u < 44 && v >= 20 && v < 44) {
                // Object surface at z_c = 0.50 m -> z_w = 0.0 m (inside ROI box)
                raw_depth[idx] = 0.50f;
                const float x_w = (static_cast<float>(u) - K.cx) * 0.50f / K.fx;
                const float y_w = (static_cast<float>(v) - K.cy) * 0.50f / K.fy;
                if (std::abs(x_w) <= 0.20f && std::abs(y_w) <= 0.20f) {
                    ++expected_inside_roi;
                }
            } else if (v < 10) {
                // Too close (< 0.10 m) -> must be masked out
                raw_depth[idx] = 0.05f;
            } else if (v >= 54) {
                // Too far (> 1.50 m) -> must be masked out
                raw_depth[idx] = 1.85f;
            } else {
                // Background wall at z_c = 1.10 m -> z_w = +0.60 m (outside ROI box z <= 0.20 m)
                raw_depth[idx] = 1.10f;
            }
        }
    }

    std::vector<float> filtered_depth(raw_depth.size(), -1.0f);
    size_t consistency_rejected = 0;
    size_t roi_accepted = 0;
    manager.PrepareFilteredDepthBuffer(
        raw_depth.data(),
        kWidth,
        kHeight,
        K,
        T_wc,
        roi,
        {},
        /*enable_consistency_check=*/true,
        /*max_rel_depth_diff=*/0.05f,
        filtered_depth.data(),
        &consistency_rejected,
        &roi_accepted);

    EXPECT_EQ(consistency_rejected, 0u);
    EXPECT_EQ(roi_accepted, expected_inside_roi);
    EXPECT_GT(roi_accepted, 0u);

    for (int v = 0; v < kHeight; ++v) {
        for (int u = 0; u < kWidth; ++u) {
            const int idx = v * kWidth + u;
            if (u >= 20 && u < 44 && v >= 20 && v < 44) {
                EXPECT_NEAR(filtered_depth[idx], 0.50f, 1e-6f);
            } else {
                EXPECT_EQ(filtered_depth[idx], 0.0f)
                    << "Out-of-ROI or out-of-range pixel (" << u << ", " << v << ") was not masked";
            }
        }
    }

    // Integrate into TSDF and verify background wall has zero allocated voxels
    manager.IntegrateKeyframe(rgb.data(), raw_depth.data(), kWidth, kHeight, K, T_wc);
    EXPECT_EQ(manager.GetIntegratedKeyframeCount(), 1);
    EXPECT_EQ(manager.GetLastRoiAcceptedPixels(), expected_inside_roi);

    float tsdf_val = 0.0f;
    float weight_val = 0.0f;
    EXPECT_TRUE(manager.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.0f), tsdf_val, weight_val));
    EXPECT_GT(weight_val, 0.0f);
    // Background wall at z_w = +0.60 m must not have allocated voxels
    EXPECT_FALSE(manager.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.60f), tsdf_val, weight_val));
}

// TC-P4-02: Multi-View Reprojection Consistency Filter (5% threshold & M = 2 sliding window)
TEST(TsdfVolumeManagerTest, MultiViewConsistencyFilterRejectsDepthDiscrepanciesOverFivePercent) {
    TsdfVolumeManager manager(/*voxel_length=*/0.0025f, /*sdf_trunc=*/0.010f);
    manager.SetRoiBoundingBox(-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.5f);

    constexpr int kWidth = 64;
    constexpr int kHeight = 64;
    const Intrinsics K{80.0f, 80.0f, 32.0f, 32.0f, kWidth, kHeight};
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 200);

    // Keyframe 0 at origin looking at a flat plane z_w = 0.60 m
    Eigen::Matrix4f T_wc_0 = Eigen::Matrix4f::Identity();
    std::vector<float> depth_0(static_cast<size_t>(kWidth * kHeight), 0.60f);
    manager.IntegrateKeyframe(rgb.data(), depth_0.data(), kWidth, kHeight, K, T_wc_0);
    EXPECT_EQ(manager.GetSlidingWindowSize(), 1u);
    EXPECT_EQ(manager.GetLastConsistencyRejectedPixels(), 0u);

    // Keyframe 1 translated by +4 cm along X (still viewing the z_w = 0.60 m plane)
    Eigen::Matrix4f T_wc_1 = Eigen::Matrix4f::Identity();
    T_wc_1(0, 3) = 0.04f;
    std::vector<float> depth_1(static_cast<size_t>(kWidth * kHeight), 0.60f);

    // Inject a 20% depth distortion (0.72 m instead of 0.60 m) in a 12x12 patch [26..37, 26..37]
    // and a 3% benign variation (0.618 m, within <= 5% threshold) at [14..17, 14..17]
    size_t injected_outliers = 0;
    for (int v = 26; v < 38; ++v) {
        for (int u = 26; u < 38; ++u) {
            depth_1[static_cast<size_t>(v * kWidth + u)] = 0.72f;  // +20% error (> 5%)
            ++injected_outliers;
        }
    }
    for (int v = 14; v < 18; ++v) {
        for (int u = 14; u < 18; ++u) {
            depth_1[static_cast<size_t>(v * kWidth + u)] = 0.618f;  // +3% variation (<= 5%)
        }
    }

    std::vector<float> filtered_1(depth_1.size(), 0.0f);
    size_t rejected_1 = 0;
    size_t accepted_1 = 0;
    manager.PrepareFilteredDepthBuffer(
        depth_1.data(),
        kWidth,
        kHeight,
        K,
        T_wc_1,
        manager.GetRoiBoundingBox(),
        manager.GetSlidingWindowSnapshot(),
        /*enable_consistency_check=*/true,
        /*max_rel_depth_diff=*/0.05f,
        filtered_1.data(),
        &rejected_1,
        &accepted_1);

    EXPECT_EQ(rejected_1, injected_outliers);
    for (int v = 26; v < 38; ++v) {
        for (int u = 26; u < 38; ++u) {
            EXPECT_EQ(filtered_1[static_cast<size_t>(v * kWidth + u)], 0.0f)
                << "Inconsistent pixel (" << u << ", " << v << ") was not masked to 0";
        }
    }
    for (int v = 14; v < 18; ++v) {
        for (int u = 14; u < 18; ++u) {
            EXPECT_NEAR(filtered_1[static_cast<size_t>(v * kWidth + u)], 0.618f, 1e-5f)
                << "Consistent pixel within 3% tolerance was unexpectedly rejected";
        }
    }

    // Integrate Keyframe 1 and verify sliding window grows to 2
    manager.IntegrateKeyframe(rgb.data(), depth_1.data(), kWidth, kHeight, K, T_wc_1);
    EXPECT_EQ(manager.GetSlidingWindowSize(), 2u);
    EXPECT_EQ(manager.GetLastConsistencyRejectedPixels(), injected_outliers);

    // Integrate Keyframes 2 and 3 to verify sliding window remains bounded at M = 2
    for (int k = 2; k <= 3; ++k) {
        Eigen::Matrix4f T_wc_k = Eigen::Matrix4f::Identity();
        T_wc_k(0, 3) = 0.04f * static_cast<float>(k);
        manager.IntegrateKeyframe(rgb.data(), depth_0.data(), kWidth, kHeight, K, T_wc_k);
        EXPECT_EQ(manager.GetSlidingWindowSize(), 2u);
    }
    const auto window = manager.GetSlidingWindowSnapshot();
    ASSERT_EQ(window.size(), 2u);
    EXPECT_EQ(window[0].frame_id, 2u);
    EXPECT_EQ(window[1].frame_id, 3u);
}

// TC-P4-03 & Phase 6.1.3: Synthetic 3D Sphere Integration (10 cm radius, 12 views) & Marching Cubes Export
TEST(TsdfVolumeManagerTest, SyntheticSphereIntegrationAndMarchingCubesSmokeTest) {
    TsdfVolumeManager manager(/*voxel_length=*/0.004f, /*sdf_trunc=*/0.016f);
    const Eigen::Vector3f sphere_center(0.0f, 0.0f, 0.0f);
    constexpr float kSphereRadiusM = 0.10f;  // 10 cm radius sphere
    constexpr float kOrbitRadiusM = 0.45f;

    manager.SetRoiBoundingBox(-0.18f, -0.18f, -0.18f, 0.18f, 0.18f, 0.18f);

    constexpr int kWidth = 96;
    constexpr int kHeight = 96;
    const Intrinsics K{110.0f, 110.0f, 48.0f, 48.0f, kWidth, kHeight};
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 0);
    for (size_t i = 0; i < static_cast<size_t>(kWidth * kHeight); ++i) {
        rgb[i * 3 + 0] = 220;
        rgb[i * 3 + 1] = 120;
        rgb[i * 3 + 2] = 60;
    }

    // Orbit 12 cameras around the 10 cm sphere in the X-Z plane looking at the origin
    constexpr int kNumViews = 12;
    for (int i = 0; i < kNumViews; ++i) {
        const float angle = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kNumViews);
        const Eigen::Vector3f cam_pos(
            kOrbitRadiusM * std::sin(angle),
            0.05f * std::sin(2.0f * angle),
            -kOrbitRadiusM * std::cos(angle));

        const Eigen::Vector3f z_axis = (sphere_center - cam_pos).normalized();
        const Eigen::Vector3f world_down(0.0f, 1.0f, 0.0f);
        const Eigen::Vector3f x_axis = world_down.cross(z_axis).normalized();
        const Eigen::Vector3f y_axis = z_axis.cross(x_axis).normalized();

        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc.block<3, 1>(0, 0) = x_axis;
        T_wc.block<3, 1>(0, 1) = y_axis;
        T_wc.block<3, 1>(0, 2) = z_axis;
        T_wc.block<3, 1>(0, 3) = cam_pos;

        const std::vector<float> depth = RenderSyntheticSphereDepth(
            kWidth, kHeight, K, T_wc, sphere_center, kSphereRadiusM, /*background_depth_m=*/1.20f);

        MetricKeyframe mkf;
        mkf.frame_id = static_cast<uint64_t>(i);
        mkf.timestamp_ns = static_cast<int64_t>(i) * 33'333'333LL;
        mkf.T_wc = T_wc;
        mkf.depth_intrinsics = K;
        mkf.rgb_aligned = rgb;
        mkf.metric_depth_m = depth;

        manager.IntegrateKeyframe(mkf);
    }

    EXPECT_EQ(manager.GetIntegratedKeyframeCount(), kNumViews);
    EXPECT_GT(manager.GetAllocatedBlockCount(), 0u);

    // Verify TSDF sign convention along +Z and -Z rays:
    // Outside sphere surface (r = 10.6 cm > 10.0 cm): TSDF > 0
    // Inside sphere surface (r = 9.4 cm < 10.0 cm): TSDF < 0
    float tsdf_outside = 0.0f;
    float weight_outside = 0.0f;
    Eigen::Vector3f color_sample = Eigen::Vector3f::Zero();
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(
        Eigen::Vector3f(0.0f, 0.0f, -0.106f), tsdf_outside, weight_outside, &color_sample));
    EXPECT_GT(tsdf_outside, 0.0f);
    EXPECT_GT(weight_outside, 0.0f);
    EXPECT_GT(color_sample.x(), 0.7f);

    float tsdf_inside = 0.0f;
    float weight_inside = 0.0f;
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(
        Eigen::Vector3f(0.0f, 0.0f, -0.094f), tsdf_inside, weight_inside));
    EXPECT_LT(tsdf_inside, 0.0f);
    EXPECT_GT(weight_inside, 0.0f);

    // Verify Marching Cubes extraction and export to .glb and .obj (Phase 6.1.3 smoke test)
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "pocketscan_phase4_test";
    std::filesystem::create_directories(tmp_dir);
    const std::string glb_path = (tmp_dir / "sphere_test.glb").string();
    const std::string obj_path = (tmp_dir / "sphere_test.obj").string();

    const MeshExportResult export_res = manager.ExtractAndExportMesh(glb_path, obj_path);
    ASSERT_TRUE(export_res.success) << export_res.error_message;
    EXPECT_GT(export_res.vertex_count, 100);
    EXPECT_GT(export_res.triangle_count, 100);
    EXPECT_TRUE(std::filesystem::exists(glb_path));
    EXPECT_TRUE(std::filesystem::exists(obj_path));
    EXPECT_GT(std::filesystem::file_size(glb_path), 100u);
    EXPECT_GT(std::filesystem::file_size(obj_path), 100u);

    // Verify extracted mesh vertices lie near the 10 cm sphere radius
    auto raw_mesh = manager.ExtractTriangleMesh();
    ASSERT_NE(raw_mesh, nullptr);
    ASSERT_FALSE(raw_mesh->vertices_.empty());
    double mean_radius = 0.0;
    for (const auto& v : raw_mesh->vertices_) {
        mean_radius += (v - sphere_center.cast<double>()).norm();
    }
    mean_radius /= static_cast<double>(raw_mesh->vertices_.size());
    EXPECT_NEAR(mean_radius, kSphereRadiusM, 0.012);
}

TEST(TsdfVolumeManagerTest, SyntheticSphereMarchingCubesOutwardWindingAndTopology) {
    TsdfVolumeManager manager(/*voxel_length=*/0.004f, /*sdf_trunc=*/0.016f);
    manager.SetExtractionMethod(open3d::pipelines::integration::MeshExtractionMethod::MarchingCubes);
    const Eigen::Vector3f sphere_center(0.0f, 0.0f, 0.0f);
    constexpr float kSphereRadiusM = 0.10f;
    constexpr float kOrbitRadiusM = 0.45f;

    manager.SetRoiBoundingBox(-0.18f, -0.18f, -0.18f, 0.18f, 0.18f, 0.18f);

    constexpr int kWidth = 96;
    constexpr int kHeight = 96;
    const Intrinsics K{110.0f, 110.0f, 48.0f, 48.0f, kWidth, kHeight};
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 0);
    for (size_t i = 0; i < static_cast<size_t>(kWidth * kHeight); ++i) {
        rgb[i * 3 + 0] = 220;
        rgb[i * 3 + 1] = 120;
        rgb[i * 3 + 2] = 60;
    }

    constexpr int kNumViews = 12;
    for (int i = 0; i < kNumViews; ++i) {
        const float angle = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kNumViews);
        const Eigen::Vector3f cam_pos(
            kOrbitRadiusM * std::sin(angle),
            0.05f * std::sin(2.0f * angle),
            -kOrbitRadiusM * std::cos(angle));

        const Eigen::Vector3f z_axis = (sphere_center - cam_pos).normalized();
        const Eigen::Vector3f world_down(0.0f, 1.0f, 0.0f);
        const Eigen::Vector3f x_axis = world_down.cross(z_axis).normalized();
        const Eigen::Vector3f y_axis = z_axis.cross(x_axis).normalized();

        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc.block<3, 1>(0, 0) = x_axis;
        T_wc.block<3, 1>(0, 1) = y_axis;
        T_wc.block<3, 1>(0, 2) = z_axis;
        T_wc.block<3, 1>(0, 3) = cam_pos;

        const std::vector<float> depth = RenderSyntheticSphereDepth(
            kWidth, kHeight, K, T_wc, sphere_center, kSphereRadiusM, /*background_depth_m=*/1.20f);

        MetricKeyframe mkf;
        mkf.frame_id = static_cast<uint64_t>(i);
        mkf.timestamp_ns = static_cast<int64_t>(i) * 33'333'333LL;
        mkf.T_wc = T_wc;
        mkf.depth_intrinsics = K;
        mkf.rgb_aligned = rgb;
        mkf.metric_depth_m = depth;

        manager.IntegrateKeyframe(mkf);
    }

    auto mc_mesh = manager.ExtractTriangleMesh();
    ASSERT_NE(mc_mesh, nullptr);
    EXPECT_GT(mc_mesh->vertices_.size(), 100u);
    EXPECT_GT(mc_mesh->triangles_.size(), 100u);
    EXPECT_EQ(mc_mesh->vertex_normals_.size(), mc_mesh->vertices_.size());
    EXPECT_EQ(mc_mesh->vertex_colors_.size(), mc_mesh->vertices_.size());

    double mean_radius = 0.0;
    double mean_normal_dot = 0.0;
    for (size_t i = 0; i < mc_mesh->vertices_.size(); ++i) {
        const Eigen::Vector3d radial = mc_mesh->vertices_[i] - sphere_center.cast<double>();
        mean_radius += radial.norm();
        if (radial.norm() > 1e-6 && mc_mesh->vertex_normals_[i].norm() > 1e-6) {
            mean_normal_dot += radial.normalized().dot(mc_mesh->vertex_normals_[i].normalized());
        }
    }
    mean_radius /= static_cast<double>(mc_mesh->vertices_.size());
    mean_normal_dot /= static_cast<double>(mc_mesh->vertices_.size());
    EXPECT_NEAR(mean_radius, kSphereRadiusM, 0.012);
    EXPECT_GT(mean_normal_dot, 0.80);

    const MeshWatertightStats topo = InspectMeshTopology(*mc_mesh);
    EXPECT_EQ(topo.non_manifold_edge_count, 0u);
    EXPECT_GT(topo.signed_volume, 0.0);
}

// TC-P4-04, TC-P4-05 & TC-P4-06: Spatial Voxel Hashing Memory Bound, Latency & Volume Reset
TEST(TsdfVolumeManagerTest, SpatialVoxelHashingMemoryBoundLatencyAndReset) {
    TsdfVolumeManager manager(/*voxel_length=*/0.0025f, /*sdf_trunc=*/0.010f);
    manager.SetRoiBoundingBox(-0.20f, -0.20f, -0.20f, 0.20f, 0.20f, 0.20f);

    constexpr int kWidth = 96;
    constexpr int kHeight = 96;
    const Intrinsics K{100.0f, 100.0f, 48.0f, 48.0f, kWidth, kHeight};
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 150);

    const Eigen::Vector3f sphere_center(0.0f, 0.0f, 0.0f);
    constexpr int kNumKeyframes = 20;
    double total_latency_ms = 0.0;
    size_t blocks_after_first_orbit = 0;

    for (int i = 0; i < kNumKeyframes; ++i) {
        const float angle = (2.0f * kPi * static_cast<float>(i % 10)) / 10.0f;
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc.block<3, 3>(0, 0) =
            Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitY()).toRotationMatrix();
        T_wc.block<3, 1>(0, 3) =
            T_wc.block<3, 3>(0, 0) * Eigen::Vector3f(0.0f, 0.0f, -0.45f);

        const std::vector<float> depth = RenderSyntheticSphereDepth(
            kWidth, kHeight, K, T_wc, sphere_center, 0.08f);

        manager.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, T_wc);
        total_latency_ms += manager.GetLastIntegrationLatencyMs();

        if (i == 9) {
            blocks_after_first_orbit = manager.GetAllocatedBlockCount();
        }
    }

    const double avg_latency_ms = total_latency_ms / static_cast<double>(kNumKeyframes);
    const size_t total_blocks = manager.GetAllocatedBlockCount();
    const size_t allocated_bytes = manager.GetAllocatedBytesEstimate();

    // Second pass over the same orbit should reuse existing spatial hash blocks (sub-linear growth)
    EXPECT_EQ(total_blocks, blocks_after_first_orbit);
    // Memory must stay well below the 65 MB ceiling
    EXPECT_LT(allocated_bytes, 65u * 1024u * 1024u);
    // Average per-keyframe TSDF integration latency must stay under 25 ms budget
    EXPECT_LT(avg_latency_ms, 25.0);

    // TC-P4-06: ResetVolume deallocates all voxel blocks and clears sliding window
    manager.Reset();
    EXPECT_EQ(manager.GetAllocatedBlockCount(), 0u);
    EXPECT_EQ(manager.GetAllocatedBytesEstimate(), 0u);
    EXPECT_EQ(manager.GetIntegratedKeyframeCount(), 0);
    EXPECT_EQ(manager.GetSlidingWindowSize(), 0u);
}

// Test: Voxel Running Weighted Average, Color Blending & Weight Clamping at 100
TEST(TsdfVolumeManagerTest, VoxelRunningWeightedAverageAndWeightClamping) {
    constexpr float kVoxelLength = 0.005f;  // 5 mm
    constexpr float kSdfTrunc = 0.020f;     // 20 mm
    TsdfVolumeManager manager(kVoxelLength, kSdfTrunc);

    constexpr int kWidth = 48;
    constexpr int kHeight = 48;
    const Intrinsics K{50.0f, 50.0f, 24.0f, 24.0f, kWidth, kHeight};
    const Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();

    // Frame 1: Surface at 0.50 m, pure Red (255, 0, 0)
    std::vector<float> depth_1(static_cast<size_t>(kWidth * kHeight), 0.50f);
    std::vector<uint8_t> rgb_red(static_cast<size_t>(kWidth * kHeight * 3), 0);
    for (size_t i = 0; i < depth_1.size(); ++i) {
        rgb_red[i * 3 + 0] = 255;
    }
    manager.IntegrateKeyframe(rgb_red.data(), depth_1.data(), kWidth, kHeight, K, T_wc);

    const Eigen::Vector3f query_pt(0.0f, 0.0f, 0.50f);
    float tsdf_1 = 0.0f;
    float weight_1 = 0.0f;
    Eigen::Vector3f color_1 = Eigen::Vector3f::Zero();
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(query_pt, tsdf_1, weight_1, &color_1));
    EXPECT_NEAR(weight_1, 1.0f, 1e-4f);
    EXPECT_NEAR(color_1.x(), 1.0f, 1e-3f);
    EXPECT_NEAR(color_1.y(), 0.0f, 1e-3f);
    EXPECT_NEAR(color_1.z(), 0.0f, 1e-3f);

    // Frame 2: Surface at 0.506 m (+6 mm offset), pure Green (0, 255, 0)
    // Relative depth difference is 0.006 / 0.50 = 1.2% (< 5% multi-view consistency threshold)
    std::vector<float> depth_2(static_cast<size_t>(kWidth * kHeight), 0.506f);
    std::vector<uint8_t> rgb_green(static_cast<size_t>(kWidth * kHeight * 3), 0);
    for (size_t i = 0; i < depth_2.size(); ++i) {
        rgb_green[i * 3 + 1] = 255;
    }
    manager.IntegrateKeyframe(rgb_green.data(), depth_2.data(), kWidth, kHeight, K, T_wc);

    float tsdf_2 = 0.0f;
    float weight_2 = 0.0f;
    Eigen::Vector3f color_2 = Eigen::Vector3f::Zero();
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(query_pt, tsdf_2, weight_2, &color_2));
    EXPECT_NEAR(weight_2, 2.0f, 1e-4f);
    // TSDF in frame 2 was (0.006 / 0.020) = +0.30 higher than in frame 1
    // The running average should be tsdf_1 + 0.15
    const float expected_tsdf_obs2 = tsdf_1 + (0.006f / kSdfTrunc);
    const float expected_avg_tsdf = 0.5f * (tsdf_1 + expected_tsdf_obs2);
    EXPECT_NEAR(tsdf_2, expected_avg_tsdf, 1e-3f);
    // Color should be blended 50/50: Red 0.5, Green 0.5, Blue 0.0 (Yellow)
    EXPECT_NEAR(color_2.x(), 0.5f, 0.05f);
    EXPECT_NEAR(color_2.y(), 0.5f, 0.05f);
    EXPECT_NEAR(color_2.z(), 0.0f, 0.05f);

    // Integrate 120 more frames to verify weight saturation at W_max = 100
    for (int k = 0; k < 120; ++k) {
        manager.IntegrateKeyframe(rgb_green.data(), depth_2.data(), kWidth, kHeight, K, T_wc);
    }
    float tsdf_final = 0.0f;
    float weight_final = 0.0f;
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(query_pt, tsdf_final, weight_final));
    EXPECT_EQ(weight_final, 100.0f);
}

// Test: Truncation Band & Behind-Surface Shadow Culling
TEST(TsdfVolumeManagerTest, VoxelTruncationBandAndBehindSurfaceShadowCulling) {
    constexpr float kVoxelLength = 0.005f;  // 5 mm
    constexpr float kSdfTrunc = 0.020f;     // 20 mm
    TsdfVolumeManager manager(kVoxelLength, kSdfTrunc);

    constexpr int kWidth = 48;
    constexpr int kHeight = 48;
    const Intrinsics K{50.0f, 50.0f, 24.0f, 24.0f, kWidth, kHeight};
    const Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();

    // Planar wall at z = 0.50 m
    std::vector<float> depth(static_cast<size_t>(kWidth * kHeight), 0.50f);
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 200);

    manager.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, T_wc);

    float tsdf_val = 0.0f;
    float weight_val = 0.0f;

    // 1. Point at z = 0.49 m (10 mm in front of wall): inside truncation band, TSDF > 0
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.49f), tsdf_val, weight_val));
    EXPECT_GT(tsdf_val, 0.0f);
    EXPECT_LT(tsdf_val, 1.0f);
    EXPECT_GT(weight_val, 0.0f);
    const float tsdf_front = tsdf_val;

    // 2. Point at z = 0.51 m (10 mm behind wall): inside truncation band, TSDF < 0
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.51f), tsdf_val, weight_val));
    EXPECT_LT(tsdf_val, 0.0f);
    EXPECT_GT(tsdf_val, -1.0f);
    EXPECT_GT(weight_val, 0.0f);
    const float tsdf_back = tsdf_val;

    // Monotonicity across surface: TSDF in front > TSDF behind
    EXPECT_GT(tsdf_front, tsdf_back);

    // 3. Point at z = 0.53 m (30 mm behind wall, sdf = -30 mm < -kSdfTrunc):
    // Behind-surface shadow culling must reject this voxel (not allocated/weighted)
    EXPECT_FALSE(manager.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.53f), tsdf_val, weight_val));

    // 4. Point at z = 0.35 m (150 mm in front of wall, far outside truncation band):
    // Unallocated block
    EXPECT_FALSE(manager.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.35f), tsdf_val, weight_val));
}

// Test: Voxel Resolution Presets & Boundary Discretization
TEST(TsdfVolumeManagerTest, VoxelResolutionPresetsDiscretization) {
    // High-detail preset: 1.5 mm voxel length, 6.0 mm truncation
    TsdfVolumeManager high_detail(/*voxel_length=*/0.0015f, /*sdf_trunc=*/0.0060f);
    EXPECT_NEAR(high_detail.GetVoxelLength(), 0.0015f, 1e-6f);
    EXPECT_NEAR(high_detail.GetSdfTrunc(), 0.0060f, 1e-6f);

    // Fast / Large-object preset: 4.0 mm voxel length, 16.0 mm truncation
    TsdfVolumeManager fast_mode(/*voxel_length=*/0.0040f, /*sdf_trunc=*/0.0160f);
    EXPECT_NEAR(fast_mode.GetVoxelLength(), 0.0040f, 1e-6f);
    EXPECT_NEAR(fast_mode.GetSdfTrunc(), 0.0160f, 1e-6f);

    constexpr int kWidth = 48;
    constexpr int kHeight = 48;
    const Intrinsics K{50.0f, 50.0f, 24.0f, 24.0f, kWidth, kHeight};
    const Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
    std::vector<float> depth(static_cast<size_t>(kWidth * kHeight), 0.50f);
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 180);

    high_detail.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, T_wc);
    fast_mode.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, T_wc);

    // Higher resolution creates more active voxels for the same physical area
    EXPECT_GT(high_detail.GetActiveVoxelCount(), fast_mode.GetActiveVoxelCount());

    // Sub-voxel query consistency: points within the same voxel return the exact same discrete voxel values.
    // For fast_mode (4 mm voxels), the cell containing z = 0.502 m spans [0.0, 0.004] x [0.0, 0.004] x [0.052, 0.056] in local block space.
    const Eigen::Vector3f voxel_pt_a(0.0020f, 0.0020f, 0.5020f);
    const Eigen::Vector3f voxel_pt_b(0.0025f, 0.0025f, 0.5025f);  // Still well inside the same 4 mm cell
    const Eigen::Vector3f next_voxel_pt(0.0020f, 0.0020f, 0.5060f); // 1 voxel step (+4 mm) into adjacent cell

    float tsdf_a = 0.0f, weight_a = 0.0f;
    float tsdf_b = 0.0f, weight_b = 0.0f;
    float tsdf_next = 0.0f, weight_next = 0.0f;

    ASSERT_TRUE(fast_mode.QueryTsdfAtWorldPoint(voxel_pt_a, tsdf_a, weight_a));
    ASSERT_TRUE(fast_mode.QueryTsdfAtWorldPoint(voxel_pt_b, tsdf_b, weight_b));
    EXPECT_EQ(tsdf_a, tsdf_b);
    EXPECT_EQ(weight_a, weight_b);

    ASSERT_TRUE(fast_mode.QueryTsdfAtWorldPoint(next_voxel_pt, tsdf_next, weight_next));
    EXPECT_NE(tsdf_a, tsdf_next);
    // Voxel further behind surface has more negative TSDF
    EXPECT_GT(tsdf_a, tsdf_next);
}

// Test: Export 3D File (.obj and .glb) representing the TSDF Voxel Grid
TEST(TsdfVolumeManagerTest, Export3DFileRepresentsVoxelGrid) {
    constexpr float kVoxelLength = 0.005f;  // 5 mm voxel cubes
    constexpr float kSdfTrunc = 0.020f;
    TsdfVolumeManager manager(kVoxelLength, kSdfTrunc);

    // Limit ROI to a compact bounding box to keep the test fast and bounded
    manager.SetRoiBoundingBox(-0.06f, -0.06f, 0.35f, 0.06f, 0.06f, 0.55f);

    constexpr int kWidth = 32;
    constexpr int kHeight = 32;
    const Intrinsics K{40.0f, 40.0f, 16.0f, 16.0f, kWidth, kHeight};
    const Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();

    std::vector<float> depth(static_cast<size_t>(kWidth * kHeight), 0.45f);
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 0);
    // Tint with recognizable RGB color (e.g., orange: 240, 140, 40)
    for (size_t i = 0; i < depth.size(); ++i) {
        rgb[i * 3 + 0] = 240;
        rgb[i * 3 + 1] = 140;
        rgb[i * 3 + 2] = 40;
    }

    manager.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, T_wc);

    const size_t active_voxels = manager.GetActiveVoxelCount();
    ASSERT_GT(active_voxels, 0u);

    // 1. Verify in-memory voxel mesh representation (each voxel is an axis-aligned 3D cube)
    auto voxel_mesh = manager.ExtractVoxelMesh();
    ASSERT_NE(voxel_mesh, nullptr);
    EXPECT_EQ(voxel_mesh->vertices_.size(), active_voxels * 8);
    EXPECT_EQ(voxel_mesh->triangles_.size(), active_voxels * 12);
    EXPECT_EQ(voxel_mesh->vertex_normals_.size(), active_voxels * 8);
    EXPECT_EQ(voxel_mesh->vertex_colors_.size(), active_voxels * 8);

    // Verify vertex colors match accumulated orange color
    ASSERT_FALSE(voxel_mesh->vertex_colors_.empty());
    EXPECT_NEAR(voxel_mesh->vertex_colors_[0].x(), 240.0 / 255.0, 0.02);
    EXPECT_NEAR(voxel_mesh->vertex_colors_[0].y(), 140.0 / 255.0, 0.02);
    EXPECT_NEAR(voxel_mesh->vertex_colors_[0].z(), 40.0 / 255.0, 0.02);

    // 2. Export 3D files (.obj and .glb) representing the voxel grid
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "pocketscan_tsdf_voxel_export_test";
    std::filesystem::create_directories(tmp_dir);
    const std::string glb_path = (tmp_dir / "voxel_representation.glb").string();
    const std::string obj_path = (tmp_dir / "voxel_representation.obj").string();

    const MeshExportResult export_res = manager.ExportVoxelMesh(glb_path, obj_path);
    ASSERT_TRUE(export_res.success) << export_res.error_message;
    EXPECT_EQ(export_res.vertex_count, static_cast<int>(active_voxels * 8));
    EXPECT_EQ(export_res.triangle_count, static_cast<int>(active_voxels * 12));

    // Verify both 3D files exist and have non-trivial size
    ASSERT_TRUE(std::filesystem::exists(obj_path));
    ASSERT_TRUE(std::filesystem::exists(glb_path));
    const size_t obj_size = std::filesystem::file_size(obj_path);
    const size_t glb_size = std::filesystem::file_size(glb_path);
    EXPECT_GT(obj_size, 500u);
    EXPECT_GT(glb_size, 500u);

    // 3. Inspect Wavefront .obj 3D file structure
    {
        std::ifstream obj_in(obj_path);
        ASSERT_TRUE(obj_in.is_open());
        std::string line;
        ASSERT_TRUE(std::getline(obj_in, line));
        EXPECT_EQ(line, "# PocketScan Open3D Export");

        size_t v_count = 0;
        size_t vn_count = 0;
        size_t f_count = 0;
        while (std::getline(obj_in, line)) {
            if (line.rfind("v ", 0) == 0) ++v_count;
            else if (line.rfind("vn ", 0) == 0) ++vn_count;
            else if (line.rfind("f ", 0) == 0) ++f_count;
        }
        EXPECT_EQ(v_count, active_voxels * 8);
        EXPECT_EQ(vn_count, active_voxels * 8);
        EXPECT_EQ(f_count, active_voxels * 12);
    }

    // 4. Inspect Binary glTF 2.0 (.glb) 3D file structure
    {
        std::ifstream glb_in(glb_path, std::ios::binary);
        ASSERT_TRUE(glb_in.is_open());
        uint32_t magic = 0;
        uint32_t version = 0;
        uint32_t total_length = 0;
        glb_in.read(reinterpret_cast<char*>(&magic), 4);
        glb_in.read(reinterpret_cast<char*>(&version), 4);
        glb_in.read(reinterpret_cast<char*>(&total_length), 4);

        EXPECT_EQ(magic, 0x46546C67u) << "Magic must be 'glTF' (0x46546C67)";
        EXPECT_EQ(version, 2u);
        EXPECT_EQ(total_length, static_cast<uint32_t>(glb_size));

        // Read JSON chunk header
        uint32_t json_chunk_len = 0;
        uint32_t json_chunk_type = 0;
        glb_in.read(reinterpret_cast<char*>(&json_chunk_len), 4);
        glb_in.read(reinterpret_cast<char*>(&json_chunk_type), 4);
        EXPECT_EQ(json_chunk_type, 0x4E4F534Au) << "First chunk must be JSON (0x4E4F534A)";

        std::string json_str(json_chunk_len, '\0');
        glb_in.read(json_str.data(), static_cast<std::streamsize>(json_chunk_len));
        EXPECT_NE(json_str.find("\"POSITION\":0"), std::string::npos);
        EXPECT_NE(json_str.find("PocketScan"), std::string::npos);

        // Read BIN chunk header
        uint32_t bin_chunk_len = 0;
        uint32_t bin_chunk_type = 0;
        glb_in.read(reinterpret_cast<char*>(&bin_chunk_len), 4);
        glb_in.read(reinterpret_cast<char*>(&bin_chunk_type), 4);
        EXPECT_EQ(bin_chunk_type, 0x004E4942u) << "Second chunk must be BIN (0x004E4942)";
        EXPECT_GT(bin_chunk_len, 0u);
    }

    // Cleanup generated temporary files
    std::filesystem::remove(glb_path);
    std::filesystem::remove(obj_path);
    std::filesystem::remove(tmp_dir);
}

TEST(TsdfVolumeManagerTest, CoarseStridedSurfaceNetsProducesValidSmallerPreviewMesh) {
    TsdfVolumeManager manager(/*voxel_length=*/0.004f, /*sdf_trunc=*/0.020f);
    manager.SetRoiBoundingBox(-0.25f, -0.25f, -0.25f, 0.25f, 0.25f, 0.25f);
    manager.SetMultiViewConsistencyEnabled(false);

    constexpr int kWidth = 96;
    constexpr int kHeight = 96;
    const Intrinsics K{100.0f, 100.0f, 48.0f, 48.0f, kWidth, kHeight};
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 180);
    const Eigen::Vector3f sphere_center(0.0f, 0.0f, 0.0f);

    for (int i = 0; i < 8; ++i) {
        const float angle = (2.0f * kPi * static_cast<float>(i)) / 8.0f;
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc.block<3, 3>(0, 0) =
            Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitY()).toRotationMatrix();
        T_wc.block<3, 1>(0, 3) =
            T_wc.block<3, 3>(0, 0) * Eigen::Vector3f(0.0f, 0.0f, -0.45f);
        const std::vector<float> depth = RenderSyntheticSphereDepth(
            kWidth, kHeight, K, T_wc, sphere_center, 0.10f);
        manager.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, T_wc);
    }

    auto fine_mesh = manager.ExtractTriangleMesh(
        open3d::pipelines::integration::MeshExtractionMethod::SurfaceNets, /*voxel_stride=*/1);
    auto coarse_mesh = manager.ExtractTriangleMesh(
        open3d::pipelines::integration::MeshExtractionMethod::SurfaceNets, /*voxel_stride=*/2);

    ASSERT_NE(fine_mesh, nullptr);
    ASSERT_NE(coarse_mesh, nullptr);
    ASSERT_GT(fine_mesh->triangles_.size(), 100u);
    ASSERT_GT(coarse_mesh->triangles_.size(), 20u);
    EXPECT_EQ(coarse_mesh->vertex_normals_.size(), coarse_mesh->vertices_.size());
    EXPECT_LT(
        coarse_mesh->triangles_.size(),
        fine_mesh->triangles_.size() / 2u);

    for (const auto& tri : coarse_mesh->triangles_) {
        EXPECT_GE(tri.x(), 0);
        EXPECT_GE(tri.y(), 0);
        EXPECT_GE(tri.z(), 0);
        EXPECT_LT(static_cast<size_t>(tri.x()), coarse_mesh->vertices_.size());
        EXPECT_LT(static_cast<size_t>(tri.y()), coarse_mesh->vertices_.size());
        EXPECT_LT(static_cast<size_t>(tri.z()), coarse_mesh->vertices_.size());
    }
}

TEST(TsdfVolumeManagerTest, MemoryBudgetCapsNewBlockAllocationsGracefully) {
    TsdfVolumeManager manager(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    manager.SetRoiClippingEnabled(false);
    manager.SetMultiViewConsistencyEnabled(false);

    constexpr int kWidth = 64;
    constexpr int kHeight = 64;
    const Intrinsics K{60.0f, 60.0f, 32.0f, 32.0f, kWidth, kHeight};
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 200);
    std::vector<float> depth_near(static_cast<size_t>(kWidth * kHeight), 0.60f);

    // Frame 1 allocates initial blocks at z = 0.60 m.
    const Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
    manager.IntegrateKeyframe(rgb.data(), depth_near.data(), kWidth, kHeight, K, T_wc);
    const size_t initial_blocks = manager.GetAllocatedBlockCount();
    const size_t initial_bytes = manager.GetAllocatedBytesEstimate();
    ASSERT_GT(initial_blocks, 0u);
    EXPECT_FALSE(manager.IsMemoryBudgetReached());

    float tsdf_before = 0.0f, weight_before = 0.0f;
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.60f), tsdf_before, weight_before));

    // Set memory cap right at the current allocation plus 2 blocks.
    const size_t per_block_bytes = initial_bytes / initial_blocks;
    const size_t cap_bytes = initial_bytes + 2u * per_block_bytes;
    manager.SetMaxMemoryBytes(cap_bytes);

    // Frame 2 attempts to allocate many new blocks at z = 1.80 m.
    std::vector<float> depth_far(static_cast<size_t>(kWidth * kHeight), 1.80f);
    manager.IntegrateKeyframe(rgb.data(), depth_far.data(), kWidth, kHeight, K, T_wc);

    EXPECT_TRUE(manager.IsMemoryBudgetReached());
    EXPECT_LE(manager.GetAllocatedBytesEstimate(), cap_bytes);
    EXPECT_LE(manager.GetAllocatedBlockCount(), initial_blocks + 2u);

    // Existing blocks at z = 0.60 m must still be refined even after the cap is hit.
    manager.IntegrateKeyframe(rgb.data(), depth_near.data(), kWidth, kHeight, K, T_wc);
    float tsdf_after = 0.0f, weight_after = 0.0f;
    ASSERT_TRUE(manager.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.60f), tsdf_after, weight_after));
    EXPECT_GT(weight_after, weight_before);

    // Reset clears memory budget flag and frees all blocks.
    manager.Reset();
    EXPECT_FALSE(manager.IsMemoryBudgetReached());
    EXPECT_EQ(manager.GetAllocatedBlockCount(), 0u);
    EXPECT_EQ(manager.GetAllocatedBytesEstimate(), 0u);
}

TEST(TsdfVolumeManagerTest, SlabAllocatedBlocksKeepLowMappingCountAndCompactFootprint) {
    open3d::pipelines::integration::ScalableTSDFVolume vol(
        /*voxel_length=*/0.004,
        /*sdf_trunc=*/0.020,
        open3d::pipelines::integration::TSDFVolumeColorType::RGB8,
        /*volume_unit_resolution=*/8,
        /*depth_sampling_stride=*/4);

    // Each 8^3 block of 12-byte compact voxels must be ~6 KiB (<< 64 KiB Scudo threshold).
    EXPECT_LE(vol.BytesPerBlockEstimate(), 7u * 1024u);

    constexpr int kWidth = 256;
    constexpr int kHeight = 256;
    open3d::geometry::RGBDImage rgbd;
    rgbd.color_.Prepare(kWidth, kHeight, 3, 1);
    rgbd.depth_.Prepare(kWidth, kHeight, 1, 4);
    float* d_ptr = reinterpret_cast<float*>(rgbd.depth_.data_.data());
    std::fill(d_ptr, d_ptr + static_cast<size_t>(kWidth * kHeight), 2.0f);

    open3d::camera::PinholeCameraIntrinsic intrinsic(kWidth, kHeight, 200.0, 200.0, 128.0, 128.0);
    vol.Integrate(rgbd, intrinsic, Eigen::Matrix4d::Identity(), 1.0f);

    const size_t blocks = vol.AllocatedBlockCount();
    const size_t slabs = vol.SlabCount();
    ASSERT_GT(blocks, 500u);
    // Hundreds of blocks are packed into each contiguous slab instead of 1 mmap per block.
    EXPECT_LE(slabs, (blocks / 100u) + 2u);
}

TEST(TsdfVolumeManagerTest, VolumeConfigRoundTripClampingAndExtractionWeight) {
    TsdfVolumeManager manager(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    manager.SetMaxIntegrationDepthM(2.0f);

    TsdfVolumeConfig cfg;
    cfg.min_integration_depth_m = 0.25f;
    cfg.multi_view_consistency_enabled = false;
    cfg.consistency_window_size = 5;
    cfg.max_spatial_ref_bank_size = 40;
    cfg.max_rel_depth_diff = 0.12f;
    cfg.consistency_far_depth_start_m = 2.2f;
    cfg.consistency_far_depth_slope_per_m = 0.04f;
    cfg.consistency_far_depth_max_boost = 0.08f;
    cfg.extract_weight_low_kf_threshold = 15;
    cfg.extract_weight_mid_kf_threshold = 45;
    cfg.extract_weight_low_kf = 0.15f;
    cfg.extract_weight_mid_kf = 0.30f;
    cfg.extract_weight_high_kf = 0.55f;
    cfg.extract_weight_large_scene = 0.22f;
    manager.SetVolumeConfig(cfg);

    const TsdfVolumeConfig readback = manager.GetVolumeConfig();
    EXPECT_FLOAT_EQ(readback.min_integration_depth_m, 0.25f);
    EXPECT_FALSE(readback.multi_view_consistency_enabled);
    EXPECT_EQ(readback.consistency_window_size, 5u);
    EXPECT_EQ(readback.max_spatial_ref_bank_size, 40u);
    EXPECT_FLOAT_EQ(readback.max_rel_depth_diff, 0.12f);
    EXPECT_FLOAT_EQ(readback.consistency_far_depth_start_m, 2.2f);
    EXPECT_FLOAT_EQ(readback.consistency_far_depth_slope_per_m, 0.04f);
    EXPECT_FLOAT_EQ(readback.consistency_far_depth_max_boost, 0.08f);
    EXPECT_EQ(readback.extract_weight_low_kf_threshold, 15);
    EXPECT_EQ(readback.extract_weight_mid_kf_threshold, 45);
    EXPECT_FLOAT_EQ(readback.extract_weight_low_kf, 0.15f);
    EXPECT_FLOAT_EQ(readback.extract_weight_mid_kf, 0.30f);
    EXPECT_FLOAT_EQ(readback.extract_weight_high_kf, 0.55f);
    EXPECT_FLOAT_EQ(readback.extract_weight_large_scene, 0.22f);

    // Out-of-range values clamp safely, and mid threshold stays >= low threshold.
    TsdfVolumeConfig bad;
    bad.min_integration_depth_m = 0.001f;
    bad.consistency_window_size = 99;
    bad.max_spatial_ref_bank_size = 999;
    bad.max_rel_depth_diff = 1.5f;
    bad.consistency_far_depth_start_m = 0.1f;
    bad.consistency_far_depth_slope_per_m = 2.0f;
    bad.consistency_far_depth_max_boost = 5.0f;
    bad.extract_weight_low_kf_threshold = 50;
    bad.extract_weight_mid_kf_threshold = 10;
    bad.extract_weight_low_kf = 0.0f;
    bad.extract_weight_high_kf = 9.0f;
    manager.SetVolumeConfig(bad);

    const TsdfVolumeConfig clamped = manager.GetVolumeConfig();
    EXPECT_FLOAT_EQ(clamped.min_integration_depth_m, 0.05f);
    EXPECT_EQ(clamped.consistency_window_size, 8u);
    EXPECT_EQ(clamped.max_spatial_ref_bank_size, 64u);
    EXPECT_FLOAT_EQ(clamped.max_rel_depth_diff, 0.30f);
    EXPECT_FLOAT_EQ(clamped.consistency_far_depth_start_m, 0.5f);
    EXPECT_FLOAT_EQ(clamped.consistency_far_depth_slope_per_m, 0.15f);
    EXPECT_FLOAT_EQ(clamped.consistency_far_depth_max_boost, 0.20f);
    EXPECT_EQ(clamped.extract_weight_low_kf_threshold, 50);
    EXPECT_EQ(clamped.extract_weight_mid_kf_threshold, 50);
    EXPECT_FLOAT_EQ(clamped.extract_weight_low_kf, 0.05f);
    EXPECT_FLOAT_EQ(clamped.extract_weight_high_kf, 2.0f);

    // Verify extraction weight threshold takes effect on a single low-weight frame.
    constexpr int kWidth = 48;
    constexpr int kHeight = 48;
    const Intrinsics K{50.0f, 50.0f, 24.0f, 24.0f, kWidth, kHeight};
    std::vector<float> depth(static_cast<size_t>(kWidth * kHeight), 0.60f);
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth * kHeight * 3), 200);
    manager.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, Eigen::Matrix4f::Identity(), 0.50f);

    TsdfVolumeConfig strict_w = manager.GetVolumeConfig();
    strict_w.extract_weight_low_kf = 1.50f;
    manager.SetVolumeConfig(strict_w);
    auto empty_mesh = manager.ExtractTriangleMesh();
    EXPECT_TRUE(!empty_mesh || empty_mesh->triangles_.empty());

    TsdfVolumeConfig permissive_w = manager.GetVolumeConfig();
    permissive_w.extract_weight_low_kf = 0.20f;
    manager.SetVolumeConfig(permissive_w);
    auto filled_mesh = manager.ExtractTriangleMesh();
    ASSERT_NE(filled_mesh, nullptr);
    EXPECT_GT(filled_mesh->triangles_.size(), 20u);
}

TEST(TsdfVolumeManagerTest, PostProcessAreaScaledBudgetUsesCustomBaseMaxTriangles) {
    // Build a planar grid covering 10 m x 10 m = 100 m^2 with many triangles.
    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    constexpr int kGrid = 40;  // 2 * 39 * 39 = 3042 triangles
    for (int y = 0; y < kGrid; ++y) {
        for (int x = 0; x < kGrid; ++x) {
            mesh->vertices_.emplace_back(x * (10.0 / (kGrid - 1)), y * (10.0 / (kGrid - 1)), 0.0);
        }
    }
    for (int y = 0; y < kGrid - 1; ++y) {
        for (int x = 0; x < kGrid - 1; ++x) {
            const int i0 = y * kGrid + x;
            mesh->triangles_.emplace_back(i0, i0 + 1, i0 + kGrid);
            mesh->triangles_.emplace_back(i0 + 1, i0 + kGrid + 1, i0 + kGrid);
        }
    }

    TsdfPostProcessConfig cfg;
    cfg.smoothing_mode = MeshSmoothingMode::kTaubin;
    cfg.taubin_iterations = 0;
    cfg.max_mesh_triangles = 500;
    cfg.enable_area_scaled_triangle_budget = true;
    cfg.area_scale_min_m2 = 6.0;
    cfg.area_scale_max_m2 = 22.0;
    cfg.max_area_scaled_triangles = 1800;

    auto scaled = TsdfVolumeManager::PostProcessMesh(mesh, cfg);
    ASSERT_NE(scaled, nullptr);
    // Because area (100 m^2) >= 22 m^2, budget scales up from 500 to 1800 instead of capping at 500.
    EXPECT_GT(scaled->triangles_.size(), 1000u);
    EXPECT_LE(scaled->triangles_.size(), 1850u);
}

}  // namespace
}  // namespace pocketscan

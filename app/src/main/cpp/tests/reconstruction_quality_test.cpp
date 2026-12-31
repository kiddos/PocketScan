#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <vector>

#include "arcore_tracker.h"
#include "depth_estimator.h"
#include "image_preprocess_neon.h"
#include "metric_depth_aligner.h"
#include "g2o_bundle_adjuster.h"
#include "loop_closure_icp_refiner.h"
#include "pose_graph.h"
#include "projective_icp.h"
#include "reconstruction_pipeline.h"
#include "test_helpers.h"
#include "tsdf_volume_manager.h"

namespace pocketscan {
namespace {

constexpr float kPiF = 3.14159265358979323846f;

MetricKeyframe RenderSyntheticSphereKeyframe(
    uint64_t frame_id,
    int64_t timestamp_ns,
    const Eigen::Matrix4f& T_wc_cv,
    const Eigen::Vector3f& sphere_center_w,
    float sphere_radius_m,
    int width,
    int height,
    const Intrinsics& intr) {
    MetricKeyframe kf;
    kf.frame_id = frame_id;
    kf.timestamp_ns = timestamp_ns;
    kf.T_wc = T_wc_cv;
    kf.depth_intrinsics = intr;
    kf.metric_depth_m.assign(static_cast<size_t>(width * height), 0.0f);
    kf.rgb_aligned.assign(static_cast<size_t>(width * height) * 3u, 180);

    const Eigen::Matrix3f R_wc = T_wc_cv.block<3, 3>(0, 0);
    const Eigen::Vector3f cam_pos = T_wc_cv.block<3, 1>(0, 3);
    const Eigen::Vector3f oc = cam_pos - sphere_center_w;
    const float c = oc.squaredNorm() - sphere_radius_m * sphere_radius_m;

    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const Eigen::Vector3f ray_c(
                (static_cast<float>(u) - intr.cx) / intr.fx,
                (static_cast<float>(v) - intr.cy) / intr.fy,
                1.0f);
            const Eigen::Vector3f ray_w = R_wc * ray_c;
            const float a = ray_w.squaredNorm();
            const float b_half = oc.dot(ray_w);
            const float disc = b_half * b_half - a * c;
            if (disc >= 0.0f && a > 1e-8f) {
                const float z_c = (-b_half - std::sqrt(disc)) / a;
                if (z_c >= 0.15f && z_c <= 1.45f) {
                    kf.metric_depth_m[static_cast<size_t>(v * width + u)] = z_c;
                }
            }
        }
    }
    return kf;
}

Eigen::Matrix4f BuildOrbitalCvPose(
    const Eigen::Vector3f& target,
    float yaw_rad,
    float pitch_offset_m,
    float orbit_radius_m,
    const Eigen::Vector3f& translation_bias = Eigen::Vector3f::Zero()) {
    const Eigen::Vector3f cam_pos(
        target.x() + orbit_radius_m * std::sin(yaw_rad) + translation_bias.x(),
        target.y() + pitch_offset_m + translation_bias.y(),
        target.z() + orbit_radius_m * std::cos(yaw_rad) + translation_bias.z());

    const Eigen::Vector3f z_cv = (target - cam_pos).normalized();
    Eigen::Vector3f up_hint(0.0f, -1.0f, 0.0f);
    if (std::abs(z_cv.dot(up_hint)) > 0.95f) {
        up_hint = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
    }
    const Eigen::Vector3f x_cv = up_hint.cross(z_cv).normalized();
    const Eigen::Vector3f y_cv = z_cv.cross(x_cv).normalized();

    Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
    T_wc.block<3, 1>(0, 0) = x_cv;
    T_wc.block<3, 1>(0, 1) = y_cv;
    T_wc.block<3, 1>(0, 2) = z_cv;
    T_wc.block<3, 1>(0, 3) = cam_pos;
    return T_wc;
}

float ComputeSphereSurfaceRmse(
    const open3d::geometry::TriangleMesh& mesh,
    const Eigen::Vector3f& center,
    float true_radius) {
    if (mesh.vertices_.empty()) {
        return 1e9f;
    }
    double sq_err_sum = 0.0;
    for (const auto& v : mesh.vertices_) {
        const float r = (v.cast<float>() - center).norm();
        const double diff = static_cast<double>(r - true_radius);
        sq_err_sum += diff * diff;
    }
    return static_cast<float>(std::sqrt(sq_err_sum / static_cast<double>(mesh.vertices_.size())));
}

TEST(ReconstructionQualityTest, LetterboxPreprocessingPreservesAspectRatioAndEdgeClamping) {
    constexpr int kSrcW = 320;
    constexpr int kSrcH = 240;
    constexpr int kDstW = 256;
    constexpr int kDstH = 256;

    std::vector<uint8_t> src_rgb(static_cast<size_t>(kSrcW * kSrcH) * 3u);
    for (int y = 0; y < kSrcH; ++y) {
        for (int x = 0; x < kSrcW; ++x) {
            const float dx = static_cast<float>(x) - 160.0f;
            const float dy = static_cast<float>(y) - 120.0f;
            const bool inside_circle = (dx * dx + dy * dy) <= (40.0f * 40.0f);
            const size_t idx = static_cast<size_t>(y * kSrcW + x) * 3u;
            if (inside_circle) {
                src_rgb[idx + 0] = 240;
                src_rgb[idx + 1] = 30;
                src_rgb[idx + 2] = 30;
            } else {
                src_rgb[idx + 0] = 40;
                src_rgb[idx + 1] = 100;
                src_rgb[idx + 2] = 200;
            }
        }
    }

    std::vector<float> norm(static_cast<size_t>(kDstW * kDstH) * 3u, 0.0f);
    float ax = -1.0f, ay = -1.0f, aw = -1.0f, ah = -1.0f;
    ResizeAndNormalizeRgbLetterboxNeon(
        src_rgb.data(), kSrcW, kSrcH, kDstW, kDstH, norm.data(), &ax, &ay, &aw, &ah);

    EXPECT_NEAR(ax, 0.0f, 1e-4f);
    EXPECT_NEAR(aw, 256.0f, 1e-4f);
    EXPECT_NEAR(ay, 32.0f, 1e-4f);
    EXPECT_NEAR(ah, 192.0f, 1e-4f);

    // Measure horizontal vs vertical bounding extent of red disk in normalized R channel
    int min_x = kDstW, max_x = -1, min_y = kDstH, max_y = -1;
    for (int y = 0; y < kDstH; ++y) {
        for (int x = 0; x < kDstW; ++x) {
            const float r_norm = norm[static_cast<size_t>(y * kDstW + x) * 3u + 0];
            if (r_norm > 0.5f) {
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
                min_y = std::min(min_y, y);
                max_y = std::max(max_y, y);
            }
        }
    }
    const int span_x = max_x - min_x + 1;
    const int span_y = max_y - min_y + 1;
    // Isotropic scale 0.8 * (80 px) = 64 px vertically AND horizontally (without 4:3 squash!)
    EXPECT_NEAR(static_cast<float>(span_x), static_cast<float>(span_y), 1.5f);
    EXPECT_GE(span_y, 60);

    // Verify top/bottom padding borders replicate clean edge blue instead of black (0, 0, 0)
    // For RGB(40, 100, 200), normalized B = ((200/255) - 0.406) / 0.225 ~ +1.68 (> +1.0, vs black -1.80)
    const float top_pad_b = norm[static_cast<size_t>(5 * kDstW + 128) * 3u + 2];
    const float bot_pad_b = norm[static_cast<size_t>(250 * kDstW + 128) * 3u + 2];
    EXPECT_GT(top_pad_b, 1.4f);
    EXPECT_GT(bot_pad_b, 1.4f);
}

TEST(ReconstructionQualityTest, SobelMaskPreservesValidNeighborsNextToZeroHole) {
    constexpr int kW = 16;
    constexpr int kH = 16;
    std::vector<float> depth(static_cast<size_t>(kW * kH), 0.50f);

    // Single invalid zero hole at (5, 5)
    depth[5 * kW + 5] = 0.0f;
    // Genuine foreground/background silhouette jump between col 11 (0.50m) and col 12 (1.00m)
    for (int y = 0; y < kH; ++y) {
        for (int x = 12; x < kW; ++x) {
            depth[static_cast<size_t>(y * kW + x)] = 1.00f;
        }
    }

    MetricDepthAligner::ApplySobelSilhouetteMask(depth.data(), kW, kH, 0.04f);

    // Valid pixels adjacent to the isolated hole at (5, 5) must NOT be eroded to zero
    EXPECT_NEAR(depth[5 * kW + 4], 0.50f, 1e-5f);
    EXPECT_NEAR(depth[5 * kW + 6], 0.50f, 1e-5f);
    EXPECT_NEAR(depth[4 * kW + 5], 0.50f, 1e-5f);
    EXPECT_NEAR(depth[6 * kW + 5], 0.50f, 1e-5f);

    // Real depth jump between cols 11 and 12 must still be masked
    EXPECT_EQ(depth[8 * kW + 11], 0.0f);
    EXPECT_EQ(depth[8 * kW + 12], 0.0f);
}

TEST(ReconstructionQualityTest, ProjectiveIcpAndLoopClosureReintegrationImproveGeometryAccuracy) {
    constexpr int kW = 160;
    constexpr int kH = 120;
    const Intrinsics intr{180.0f, 180.0f, 80.0f, 60.0f, kW, kH};
    const Eigen::Vector3f sphere_center(0.0f, 0.0f, 0.0f);
    constexpr float kTrueRadius = 0.090f;
    constexpr float kOrbitR = 0.45f;
    constexpr int kNumViews = 13;  // 0..360 deg (frame 0 and frame 12 overlap directly)

    std::vector<Eigen::Matrix4f> gt_poses(kNumViews);
    std::vector<Eigen::Matrix4f> drifted_poses(kNumViews);
    std::vector<MetricKeyframe> gt_depth_kfs(kNumViews);
    std::vector<MetricKeyframe> drifted_kfs(kNumViews);

    for (int i = 0; i < kNumViews; ++i) {
        const float yaw = (2.0f * kPiF * static_cast<float>(i)) / static_cast<float>(kNumViews - 1);
        const float pitch_y = 0.04f * std::sin(yaw * 2.0f);
        gt_poses[i] = BuildOrbitalCvPose(sphere_center, yaw, pitch_y, kOrbitR);

        // Render sensor depth at true GT pose, but tag frame with progressive VIO drift
        gt_depth_kfs[i] = RenderSyntheticSphereKeyframe(
            static_cast<uint64_t>(i + 1),
            1'000'000'000LL + static_cast<int64_t>(i) * 200'000'000LL,
            gt_poses[i],
            sphere_center,
            kTrueRadius,
            kW,
            kH,
            intr);

        // Drift accumulates smoothly from 0 cm at frame 0 to 4.2 cm at frame 12 (loop closure)
        const float drift_frac = static_cast<float>(i) / static_cast<float>(kNumViews - 1);
        const Eigen::Vector3f drift_vec(0.036f * drift_frac, -0.015f * drift_frac, 0.015f * drift_frac);
        drifted_poses[i] = BuildOrbitalCvPose(sphere_center, yaw, pitch_y, kOrbitR, drift_vec);

        drifted_kfs[i] = gt_depth_kfs[i];
        drifted_kfs[i].T_wc = drifted_poses[i];
    }

    // 1. Register into PoseGraph and verify ICP loop closure & pose correction
    PoseGraph pgo;
    LoopClosureIcpRefiner loop_refiner;
    G2oBundleAdjuster bundle_adjuster;
    loop_refiner.SetMinLoopSeparation(8);
    loop_refiner.SetMaxLoopTranslationM(0.25f);
    for (int i = 0; i < kNumViews; ++i) {
        const size_t idx = pgo.AddMetricKeyframe(drifted_kfs[i]);
        loop_refiner.ProcessNewKeyframe(pgo, idx);
    }
    EXPECT_TRUE(pgo.HasLoopClosure());

    const PoseGraphOptimizationResult opt = bundle_adjuster.OptimizePoseGraph(pgo, 20);
    EXPECT_TRUE(opt.converged);
    EXPECT_GT(opt.max_pose_correction_m, 0.01f);

    // 2. Compare raw drifted TSDF mesh vs Pose-Graph + ICP re-integrated TSDF mesh
    TsdfVolumeManager tsdf;
    tsdf.ConfigureVolume(0.004f, 0.016f, 16, 2);
    tsdf.SetRoiBoundingBox(-0.25f, -0.25f, -0.25f, 0.25f, 0.25f, 0.25f);
    tsdf.SetMultiViewConsistencyEnabled(false);
    for (const auto& kf : drifted_kfs) {
        tsdf.IntegrateKeyframe(kf);
    }
    auto drifted_mesh = tsdf.ExtractPostProcessedMesh(80000);
    ASSERT_NE(drifted_mesh, nullptr);
    ASSERT_GT(drifted_mesh->vertices_.size(), 100u);
    const float drifted_rmse = ComputeSphereSurfaceRmse(*drifted_mesh, sphere_center, kTrueRadius);

    std::vector<MetricKeyframe> corrected_kfs = drifted_kfs;
    ASSERT_EQ(pgo.ApplyOptimizedPosesToKeyframes(corrected_kfs), static_cast<size_t>(kNumViews));
    tsdf.Reset();
    for (const auto& kf : corrected_kfs) {
        tsdf.IntegrateKeyframe(kf);
    }
    auto corrected_mesh = tsdf.ExtractPostProcessedMesh(80000);
    ASSERT_NE(corrected_mesh, nullptr);
    ASSERT_GT(corrected_mesh->vertices_.size(), 100u);
    const float corrected_rmse = ComputeSphereSurfaceRmse(*corrected_mesh, sphere_center, kTrueRadius);

    EXPECT_LT(corrected_rmse, 0.008f);
    EXPECT_LT(corrected_rmse, drifted_rmse * 0.70f);
}

TEST(ReconstructionQualityTest, FreeSpaceCarvingRemovesSpuriousForegroundBlob) {
    constexpr int kW = 128;
    constexpr int kH = 128;
    const Intrinsics intr{160.0f, 160.0f, 64.0f, 64.0f, kW, kH};

    TsdfVolumeManager tsdf;
    tsdf.ConfigureVolume(0.005f, 0.020f, 16, 1);
    tsdf.SetRoiBoundingBox(-0.35f, -0.35f, 0.25f, 0.35f, 0.35f, 0.85f);
    tsdf.SetMultiViewConsistencyEnabled(false);

    // Frame 1: real background wall at z=0.70m PLUS transient foreground floating blob at z=0.42m
    MetricKeyframe kf_blob;
    kf_blob.frame_id = 1;
    kf_blob.timestamp_ns = 1000;
    kf_blob.T_wc = Eigen::Matrix4f::Identity();
    kf_blob.depth_intrinsics = intr;
    kf_blob.metric_depth_m.assign(kW * kH, 0.70f);
    kf_blob.rgb_aligned.assign(kW * kH * 3, 180);
    for (int y = 44; y < 84; ++y) {
        for (int x = 44; x < 84; ++x) {
            kf_blob.metric_depth_m[static_cast<size_t>(y * kW + x)] = 0.42f;
        }
    }
    tsdf.IntegrateKeyframe(kf_blob);

    // Frames 2 & 3: clean views of background wall only (free space at z=0.42m)
    MetricKeyframe kf_clean = kf_blob;
    std::fill(kf_clean.metric_depth_m.begin(), kf_clean.metric_depth_m.end(), 0.70f);
    kf_clean.frame_id = 2;
    tsdf.IntegrateKeyframe(kf_clean);
    kf_clean.frame_id = 3;
    tsdf.IntegrateKeyframe(kf_clean);

    auto mesh = tsdf.ExtractPostProcessedMesh(50000);
    ASSERT_NE(mesh, nullptr);
    ASSERT_GT(mesh->vertices_.size(), 20u);

    for (const auto& v : mesh->vertices_) {
        EXPECT_GT(v.z(), 0.58) << "Spurious foreground blob must be carved away by free-space rays";
    }
}

// Orbiting past an object's silhouette reveals background the reference keyframe could
// not see. Those pixels lie "behind" the reference surface but must not be rejected as
// inconsistent; points floating in front of an observed surface still must be.
TEST(ReconstructionQualityTest, ConsistencyFilterKeepsDisoccludedBackgroundButRejectsFloaters) {
    constexpr int kW = 128;
    constexpr int kH = 96;
    const Intrinsics K{100.0f, 100.0f, 64.0f, 48.0f, kW, kH};
    constexpr float kFgZ = 0.40f;  // foreground plane occupying world x < 0
    constexpr float kBgZ = 0.60f;  // background plane everywhere

    auto render = [&](float cam_x) {
        std::vector<float> depth(static_cast<size_t>(kW * kH), 0.0f);
        for (int v = 0; v < kH; ++v) {
            for (int u = 0; u < kW; ++u) {
                const float rx = (static_cast<float>(u) - K.cx) / K.fx;
                const float x_fg = cam_x + rx * kFgZ;
                depth[static_cast<size_t>(v * kW + u)] = (x_fg < 0.0f) ? kFgZ : kBgZ;
            }
        }
        return depth;
    };

    MetricKeyframe ref;
    ref.T_wc = Eigen::Matrix4f::Identity();
    ref.depth_intrinsics = K;
    ref.metric_depth_m = render(0.0f);
    std::deque<MetricKeyframe> window{ref};

    constexpr float kCamX = 0.05f;
    Eigen::Matrix4f T_wc_cur = Eigen::Matrix4f::Identity();
    T_wc_cur(0, 3) = kCamX;
    std::vector<float> cur = render(kCamX);

    // Inject a floating blob 15 cm in front of the background (seen by ref) on the right side.
    for (int v = 40; v < 56; ++v) {
        for (int u = 100; u < 116; ++u) {
            cur[static_cast<size_t>(v * kW + u)] = 0.45f;
        }
    }

    TsdfVolumeManager manager;
    const Eigen::AlignedBox3f roi(Eigen::Vector3f(-2.0f, -2.0f, 0.0f), Eigen::Vector3f(2.0f, 2.0f, 2.0f));
    std::vector<float> filtered(cur.size(), 0.0f);
    size_t rejected = 0;
    size_t accepted = 0;
    manager.PrepareFilteredDepthBuffer(
        cur.data(), kW, kH, K, T_wc_cur, roi, window,
        /*enable_consistency_check=*/true,
        TsdfVolumeManager::kDefaultMaxRelativeDepthDiff,
        filtered.data(), &rejected, &accepted);

    size_t disoccluded_total = 0;
    size_t disoccluded_kept = 0;
    size_t floater_kept = 0;
    for (int v = 0; v < kH; ++v) {
        for (int u = 0; u < kW; ++u) {
            const size_t idx = static_cast<size_t>(v * kW + u);
            const bool in_blob = v >= 40 && v < 56 && u >= 100 && u < 116;
            if (in_blob) {
                floater_kept += filtered[idx] > 0.0f ? 1u : 0u;
                continue;
            }
            // Background pixel whose world point has x < 0 was hidden behind the foreground in ref.
            const float x_w = kCamX + (static_cast<float>(u) - K.cx) / K.fx * cur[idx];
            if (cur[idx] == kBgZ && x_w < -0.002f) {
                ++disoccluded_total;
                disoccluded_kept += filtered[idx] > 0.0f ? 1u : 0u;
            }
        }
    }

    ASSERT_GT(disoccluded_total, 100u);
    EXPECT_GE(disoccluded_kept, disoccluded_total * 9 / 10);
    EXPECT_EQ(floater_kept, 0u);
}

TEST(ReconstructionQualityTest, DetectsBuiltinImageNetNormAndUsesNeutralMeanLetterbox) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());

    // 1. Both shipped TFLite models embed ImageNet SUB+MUL ops internally
    {
        DepthEstimator dad;
        ASSERT_TRUE(dad.InitializeFromFile(
            (models_dir / "distill_any_depth_small_fp16.tflite").string()));
        EXPECT_TRUE(dad.HasBuiltinImageNetNormalization());

        int out_w = 0, out_h = 0;
        dad.ComputeAspectPreservingOutputSize(1080, 1920, out_w, out_h);
        EXPECT_EQ(out_w, 292);
        EXPECT_EQ(out_h, 518);
    }
    {
        DepthEstimator da2;
        ASSERT_TRUE(da2.InitializeFromFile(
            (models_dir / "depth_anything_v2_small_fp16.tflite").string()));
        EXPECT_TRUE(da2.HasBuiltinImageNetNormalization());

        int out_w = 0, out_h = 0;
        da2.ComputeAspectPreservingOutputSize(1080, 1920, out_w, out_h);
        EXPECT_EQ(out_w, 292);
        EXPECT_EQ(out_h, 518);
    }

    // 2. Neutral ImageNet-mean letterbox padding in both [0,1] and external-ImageNet modes
    constexpr int kSrcW = 108;
    constexpr int kSrcH = 192;
    constexpr int kDstW = 256;
    constexpr int kDstH = 256;
    std::vector<uint8_t> src_rgb(static_cast<size_t>(kSrcW * kSrcH) * 3u);
    for (size_t i = 0; i < static_cast<size_t>(kSrcW * kSrcH); ++i) {
        src_rgb[i * 3 + 0] = 255;
        src_rgb[i * 3 + 1] = 128;
        src_rgb[i * 3 + 2] = 0;
    }

    std::vector<float> buf_01(static_cast<size_t>(kDstW * kDstH) * 3u, -1.0f);
    float ax = 0.0f, ay = 0.0f, aw = 0.0f, ah = 0.0f;
    ResizeRgbLetterboxFloatNeon(
        src_rgb.data(), kSrcW, kSrcH, kDstW, kDstH,
        /*apply_imagenet_norm=*/false, buf_01.data(), &ax, &ay, &aw, &ah);
    EXPECT_NEAR(ax, 56.0f, 1e-3f);
    EXPECT_NEAR(aw, 144.0f, 1e-3f);

    // Left padding bar (x = 10, y = 128) must be ImageNet mean [0.485, 0.456, 0.406]
    const size_t pad_px = static_cast<size_t>(128 * kDstW + 10) * 3u;
    EXPECT_NEAR(buf_01[pad_px + 0], 0.485f, 1e-4f);
    EXPECT_NEAR(buf_01[pad_px + 1], 0.456f, 1e-4f);
    EXPECT_NEAR(buf_01[pad_px + 2], 0.406f, 1e-4f);

    // Active center pixel (x = 128, y = 128) must be [1.0, 128/255, 0.0] in [0, 1]
    const size_t ctr_px = static_cast<size_t>(128 * kDstW + 128) * 3u;
    EXPECT_NEAR(buf_01[ctr_px + 0], 1.0f, 1e-3f);
    EXPECT_NEAR(buf_01[ctr_px + 1], 128.0f / 255.0f, 1e-3f);
    EXPECT_NEAR(buf_01[ctr_px + 2], 0.0f, 1e-3f);

    // External-ImageNet mode pads with exact [0, 0, 0]
    std::vector<float> buf_norm(static_cast<size_t>(kDstW * kDstH) * 3u, -1.0f);
    ResizeRgbLetterboxFloatNeon(
        src_rgb.data(), kSrcW, kSrcH, kDstW, kDstH,
        /*apply_imagenet_norm=*/true, buf_norm.data());
    EXPECT_NEAR(buf_norm[pad_px + 0], 0.0f, 1e-5f);
    EXPECT_NEAR(buf_norm[pad_px + 1], 0.0f, 1e-5f);
    EXPECT_NEAR(buf_norm[pad_px + 2], 0.0f, 1e-5f);
}

TEST(ReconstructionQualityTest, ScaleInvariantAlignerStabilizesHighMagnitudeDisparityAndRecovers) {
    // Verify identical temporal regularization behavior on MiDaS-scale (~500) and DA2-scale (~2.5)
    auto run_scale_sequence = [](float disparity_mult) -> float {
        MetricDepthAligner aligner;
        std::vector<Correspondence> kf0;
        for (int i = 0; i < 40; ++i) {
            const float d_metric = 1.5f + 0.03f * static_cast<float>(i);
            const float d_pred = (d_metric - 0.2f) * disparity_mult;
            kf0.push_back({d_pred, d_metric, 0.9f});
        }
        const auto r0 = aligner.SolveScaleAndShift(kf0);
        EXPECT_TRUE(r0.valid);
        EXPECT_NEAR(r0.scale, 1.0f / disparity_mult, (1.0f / disparity_mult) * 0.01f);

        // Next frame has fewer noisy correspondences with slight slope perturbation (+20%)
        std::vector<Correspondence> kf1;
        for (int i = 0; i < 16; ++i) {
            const float d_metric = 1.5f + 0.06f * static_cast<float>(i);
            const float d_pred = (d_metric - 0.2f) * (disparity_mult / 1.20f);
            kf1.push_back({d_pred, d_metric, 0.8f});
        }
        const auto r1 = aligner.SolveScaleAndShift(kf1);
        EXPECT_TRUE(r1.valid);
        return r1.scale / r0.scale;
    };

    const float ratio_da2 = run_scale_sequence(1.0f);
    const float ratio_midas = run_scale_sequence(500.0f);
    // Temporal regularization must produce the exact same relative ratio regardless of 500x disparity scale
    EXPECT_NEAR(ratio_da2, ratio_midas, 1e-3f);

    // Verify early poisoned initial scale does not permanently lock out subsequent consistent frames
    MetricDepthAligner recover_aligner;
    std::vector<Correspondence> bad_init;
    for (int i = 0; i < 20; ++i) {
        const float dp = 100.0f + 10.0f * static_cast<float>(i);
        bad_init.push_back({dp, 0.0002f * dp + 2.0f, 0.9f});
    }
    ASSERT_TRUE(recover_aligner.SolveScaleAndShift(bad_init).valid);

    std::vector<Correspondence> real_frames;
    for (int i = 0; i < 30; ++i) {
        const float dp = 100.0f + 10.0f * static_cast<float>(i);
        real_frames.push_back({dp, 0.0015f * dp + 2.0f, 0.9f});
    }
    EXPECT_FALSE(recover_aligner.SolveScaleAndShift(real_frames).valid);  // 1st jump rejected
    EXPECT_FALSE(recover_aligner.SolveScaleAndShift(real_frames).valid);  // 2nd jump rejected
    const auto recovered = recover_aligner.SolveScaleAndShift(real_frames);  // 3rd resets early history
    EXPECT_TRUE(recovered.valid);
    EXPECT_NEAR(recovered.scale, 0.0015f, 0.0002f);
}

TEST(ReconstructionQualityTest, DegeneracyAwareIcpPreventsPlanarSlidingOnNoisyTabletop) {
    constexpr int kW = 128;
    constexpr int kH = 128;
    const Intrinsics K{180.0f, 180.0f, 64.0f, 64.0f, kW, kH};

    // Build two views of a flat horizontal plane at z = 0.45 m with +/- 4 mm monocular ripple
    auto make_plane_kf = [&](uint64_t id, float phase) {
        MetricKeyframe kf;
        kf.frame_id = id;
        kf.T_wc = Eigen::Matrix4f::Identity();
        kf.depth_intrinsics = K;
        kf.metric_depth_m.resize(static_cast<size_t>(kW * kH), 0.45f);
        kf.rgb_aligned.assign(static_cast<size_t>(kW * kH) * 3u, 160);
        for (int v = 0; v < kH; ++v) {
            for (int u = 0; u < kW; ++u) {
                const float ripple = 0.004f * std::sin(0.08f * static_cast<float>(u) + phase) *
                                     std::cos(0.07f * static_cast<float>(v) - phase);
                kf.metric_depth_m[static_cast<size_t>(v * kW + u)] = 0.45f + ripple;
            }
        }
        return kf;
    };

    const auto cloud_a = BuildOrganizedSurfaceCloud(make_plane_kf(1, 0.0f));
    const auto cloud_b = BuildOrganizedSurfaceCloud(make_plane_kf(2, 1.2f));
    const IcpRefinementResult icp = RefineRelativePoseProjectiveIcp(
        cloud_a, cloud_b, Eigen::Matrix4f::Identity(), 0.20f, 0.015f, 0.015f, 10);

    // Degenerate planar-sliding axes (X, Y) must remain tightly anchored to the VIO prior (< 3 mm)
    const Eigen::Vector3f t_delta = icp.T_ij.block<3, 1>(0, 3);
    EXPECT_LT(std::hypot(t_delta.x(), t_delta.y()), 0.003f);
    EXPECT_LT(icp.delta_translation_m, 0.005f);
}

TEST(ReconstructionQualityTest, AdaptiveSharpnessGateRejectsMotionBlurDuringFastSweep) {
    BenchmarkArCoreTracker tracker;
    LockFreeRingBuffer<KeyframePacket, 4> queue;
    constexpr int kW = 128;
    constexpr int kH = 96;
    const auto pts = CreateMockPointCloud(35, 0.9f);

    // Sharp checkerboard YUV frame vs motion-blurred YUV frame
    std::vector<uint8_t> y_sharp(kW * kH, 0);
    std::vector<uint8_t> y_blur(kW * kH, 128);
    std::vector<uint8_t> uv_neutral((kW / 2) * (kH / 2), 128);
    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            y_sharp[static_cast<size_t>(r * kW + c)] = (((r / 2) + (c / 2)) % 2 == 0) ? 220 : 40;
            y_blur[static_cast<size_t>(r * kW + c)] =
                static_cast<uint8_t>(128 + (((r / 4) % 2 == 0) ? 3 : -3));
        }
    }

    auto make_frame = [&](uint64_t id, int64_t ts_ns, float x_m, const uint8_t* y_ptr) {
        MockArFrameInput f;
        f.frame_id = id;
        f.timestamp_ns = ts_ns;
        f.tracking_state = AR_TRACKING_STATE_TRACKING;
        f.T_wc_gl = Eigen::Matrix4f::Identity();
        f.T_wc_gl(0, 3) = x_m;
        f.cpu_intrinsics = {150.0f, 150.0f, 64.0f, 48.0f, kW, kH};
        f.y_ptr = y_ptr;
        f.u_ptr = uv_neutral.data();
        f.v_ptr = uv_neutral.data();
        f.y_row_stride = kW;
        f.uv_row_stride = kW / 2;
        f.uv_pixel_stride = 1;
        f.world_pts = pts;
        return f;
    };

    // Frame 0: crisp -> accepted and establishes sharp baseline
    EXPECT_TRUE(tracker.ProcessMockFrame(make_frame(0, 1'000'000'000LL, 0.00f, y_sharp.data()), queue));
    EXPECT_GT(tracker.GetRunningSharpnessBaseline(), ArCoreTracker::kMinTexturedSharpnessBaseline);

    // Frame 1: fast lateral translation (0.20 m/s, zero rotation!) + severe blur -> rejected
    EXPECT_FALSE(tracker.ProcessMockFrame(make_frame(1, 1'300'000'000LL, 0.06f, y_blur.data()), queue));
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 1u);

    // Frame 2: crisp frame after settling -> accepted cleanly
    EXPECT_TRUE(tracker.ProcessMockFrame(make_frame(2, 1'600'000'000LL, 0.08f, y_sharp.data()), queue));
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 2u);
}

TEST(ReconstructionQualityTest, TsdfColorWeightIsolationAndDecimationQuality) {
    constexpr int kW = 64;
    constexpr int kH = 64;
    const Intrinsics K{80.0f, 80.0f, 32.0f, 32.0f, kW, kH};
    TsdfVolumeManager tsdf(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    tsdf.SetMultiViewConsistencyEnabled(false);

    // Frame 1: pure RED surface at z = 0.50 m
    std::vector<float> depth_near(kW * kH, 0.50f);
    std::vector<uint8_t> rgb_red(kW * kH * 3, 0);
    for (int i = 0; i < kW * kH; ++i) rgb_red[static_cast<size_t>(i * 3 + 0)] = 255;
    tsdf.IntegrateKeyframe(rgb_red.data(), depth_near.data(), kW, kH, K, Eigen::Matrix4f::Identity());

    // Frame 2: BLUE background at z = 0.80 m (carves free space across z = 0.50 m without touching color)
    std::vector<float> depth_far(kW * kH, 0.80f);
    std::vector<uint8_t> rgb_blue(kW * kH * 3, 0);
    for (int i = 0; i < kW * kH; ++i) rgb_blue[static_cast<size_t>(i * 3 + 2)] = 255;
    tsdf.IntegrateKeyframe(rgb_blue.data(), depth_far.data(), kW, kH, K, Eigen::Matrix4f::Identity());

    // Frame 3: GREEN surface back at z = 0.50 m — color must blend 50/50 Red+Green (NOT diluted by frame 2's free-space weight!)
    std::vector<uint8_t> rgb_green(kW * kH * 3, 0);
    for (int i = 0; i < kW * kH; ++i) rgb_green[static_cast<size_t>(i * 3 + 1)] = 255;
    tsdf.IntegrateKeyframe(rgb_green.data(), depth_near.data(), kW, kH, K, Eigen::Matrix4f::Identity());

    float tsdf_v = 0.0f, weight_v = 0.0f;
    Eigen::Vector3f col = Eigen::Vector3f::Zero();
    ASSERT_TRUE(tsdf.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 0.50f), tsdf_v, weight_v, &col));
    EXPECT_NEAR(col.x(), 0.5f, 0.06f);
    EXPECT_NEAR(col.y(), 0.5f, 0.06f);
    EXPECT_NEAR(col.z(), 0.0f, 0.02f);
}

TEST(ReconstructionQualityTest, ExtendedDepthRangeAndDeadzoneCarvingPreserveConfirmedMidRangeSurface) {
    constexpr int kW = 96;
    constexpr int kH = 96;
    const Intrinsics K{120.0f, 120.0f, 48.0f, 48.0f, kW, kH};

    TsdfVolumeManager tsdf(/*voxel_length=*/0.008f, /*sdf_trunc=*/0.032f);
    tsdf.SetRoiBoundingBox(-1.2f, -1.2f, 0.2f, 1.2f, 1.2f, 2.3f);
    tsdf.SetMultiViewConsistencyEnabled(false);

    // 1. Confirmed mid-range surface at z = 1.85 m (> old 1.50 m cutoff), followed by +3% jitter (+5.5 cm)
    std::vector<float> depth_185(kW * kH, 1.85f);
    std::vector<uint8_t> rgb(kW * kH * 3, 200);
    tsdf.IntegrateKeyframe(rgb.data(), depth_185.data(), kW, kH, K, Eigen::Matrix4f::Identity());

    float tsdf_val = 0.0f, weight_val = 0.0f;
    ASSERT_TRUE(tsdf.QueryTsdfAtWorldPoint(Eigen::Vector3f(0.0f, 0.0f, 1.85f), tsdf_val, weight_val));
    EXPECT_GT(weight_val, 0.2f);

    std::vector<float> depth_jitter(kW * kH, 1.905f);  // +3% behind (inside dead-zone 0.04 * 1.85 = 7.4 cm)
    tsdf.IntegrateKeyframe(rgb.data(), depth_jitter.data(), kW, kH, K, Eigen::Matrix4f::Identity());
    tsdf.IntegrateKeyframe(rgb.data(), depth_jitter.data(), kW, kH, K, Eigen::Matrix4f::Identity());

    auto mesh = tsdf.ExtractPostProcessedMesh(50000);
    ASSERT_NE(mesh, nullptr);
    ASSERT_GT(mesh->vertices_.size(), 20u);

    // 2. True 30 cm foreground floater at z = 1.20 m IS carved away by background at z = 1.85 m
    TsdfVolumeManager carve_tsdf(/*voxel_length=*/0.008f, /*sdf_trunc=*/0.032f);
    carve_tsdf.SetRoiBoundingBox(-0.6f, -0.6f, 0.2f, 0.6f, 0.6f, 2.3f);
    carve_tsdf.SetMultiViewConsistencyEnabled(false);

    std::vector<float> depth_floater = depth_185;
    for (int y = 32; y < 64; ++y) {
        for (int x = 32; x < 64; ++x) {
            depth_floater[static_cast<size_t>(y * kW + x)] = 1.20f;
        }
    }
    carve_tsdf.IntegrateKeyframe(rgb.data(), depth_floater.data(), kW, kH, K, Eigen::Matrix4f::Identity());
    carve_tsdf.IntegrateKeyframe(rgb.data(), depth_185.data(), kW, kH, K, Eigen::Matrix4f::Identity());
    carve_tsdf.IntegrateKeyframe(rgb.data(), depth_185.data(), kW, kH, K, Eigen::Matrix4f::Identity());

    auto carve_mesh = carve_tsdf.ExtractPostProcessedMesh(50000);
    ASSERT_NE(carve_mesh, nullptr);
    ASSERT_GT(carve_mesh->vertices_.size(), 20u);
    for (const auto& v : carve_mesh->vertices_) {
        EXPECT_GT(v.z(), 1.55) << "Genuine foreground floater at 1.20 m must still be carved";
    }
}

TEST(ReconstructionQualityTest, LowReliefAlignerPreventsSlopeCollapseAndDownweightsDisparityEdges) {
    constexpr int kW = 64;
    constexpr int kH = 64;
    const Intrinsics K{80.0f, 80.0f, 32.0f, 32.0f, kW, kH};

    // Frame 0: wide disparity range establishing true scale s_true = 0.20, t_true = 0.30
    MetricDepthAligner aligner;
    std::vector<Correspondence> kf0;
    for (int i = 0; i < 40; ++i) {
        const float d_pred = 1.0f + 0.15f * static_cast<float>(i);
        kf0.push_back({d_pred, 0.20f * d_pred + 0.30f, 0.9f});
    }
    const auto r0 = aligner.SolveScaleAndShift(kf0);
    ASSERT_TRUE(r0.valid);
    EXPECT_NEAR(r0.scale, 0.20f, 1e-3f);

    // Frame 1: narrow low-relief disparity band (rel_spread < 0.05) with noisy slope perturbation
    std::vector<Correspondence> kf1;
    for (int i = 0; i < 20; ++i) {
        const float d_pred = 3.0f + 0.02f * static_cast<float>(i);
        const float noise = (i % 2 == 0) ? 0.03f : -0.03f;
        kf1.push_back({d_pred, 0.20f * d_pred + 0.30f + noise, 0.8f});
    }
    const auto r1 = aligner.SolveScaleAndShift(kf1);
    ASSERT_TRUE(r1.valid);
    EXPECT_NEAR(r1.scale, 0.20f, 0.20f * 0.08f);

    // Verify BuildCorrespondences downweights points on steep disparity edges
    std::vector<float> disp(kW * kH, 2.0f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 32; x < kW; ++x) {
            disp[static_cast<size_t>(y * kW + x)] = 6.0f;
        }
    }
    std::vector<Eigen::Vector4f> pts = {
        {0.0f, 0.0f, 1.0f, 0.9f},     // u = 32 (right on steep step edge)
        {-0.20f, 0.0f, 1.0f, 0.9f},   // u = 16 (smooth interior)
    };
    const auto corrs = MetricDepthAligner::BuildCorrespondences(
        disp.data(), kW, kH, K, Eigen::Matrix4f::Identity(), pts);
    ASSERT_EQ(corrs.size(), 2u);
    EXPECT_LT(corrs[0].weight, 0.10f);
    EXPECT_NEAR(corrs[1].weight, 0.90f, 1e-4f);
}

TEST(ReconstructionQualityTest, SlopeAwareConsistencyPreservesSlantedPianoLidSurface) {
    constexpr int kW = 128;
    constexpr int kH = 96;
    const Intrinsics K{120.0f, 120.0f, 64.0f, 48.0f, kW, kH};

    // Slanted ~45 deg plane: z_w(x_w) = 1.20 + 0.95 * x_w
    auto render_slanted = [&](float cam_x, float outlier_patch_scale) {
        std::vector<float> depth(kW * kH, 0.0f);
        for (int v = 0; v < kH; ++v) {
            for (int u = 0; u < kW; ++u) {
                const float rx = (static_cast<float>(u) - K.cx) / K.fx;
                const float denom = 1.0f - 0.95f * rx;
                if (denom > 0.15f) {
                    const float z = (1.20f + 0.95f * cam_x) / denom;
                    if (z >= 0.25f && z <= 2.30f) {
                        depth[static_cast<size_t>(v * kW + u)] = z;
                    }
                }
            }
        }
        if (outlier_patch_scale != 1.0f) {
            for (int v = 40; v < 52; ++v) {
                for (int u = 58; u < 70; ++u) {
                    depth[static_cast<size_t>(v * kW + u)] *= outlier_patch_scale;
                }
            }
        }
        return depth;
    };

    MetricKeyframe ref;
    ref.T_wc = Eigen::Matrix4f::Identity();
    ref.depth_intrinsics = K;
    ref.metric_depth_m = render_slanted(0.0f, 1.0f);
    std::deque<MetricKeyframe> window{ref};

    Eigen::Matrix4f T_wc_cur = Eigen::Matrix4f::Identity();
    T_wc_cur(0, 3) = 0.06f;
    std::vector<float> cur = render_slanted(0.06f, 0.80f);  // 20% foreground outlier patch

    TsdfVolumeManager manager;
    const Eigen::AlignedBox3f roi(Eigen::Vector3f(-2.0f, -2.0f, 0.1f), Eigen::Vector3f(2.0f, 2.0f, 2.4f));
    std::vector<float> filtered(cur.size(), 0.0f);
    size_t rejected = 0, accepted = 0;
    manager.PrepareFilteredDepthBuffer(
        cur.data(), kW, kH, K, T_wc_cur, roi, window,
        true, TsdfVolumeManager::kDefaultMaxRelativeDepthDiff,
        filtered.data(), &rejected, &accepted);

    size_t clean_total = 0, clean_kept = 0, outlier_kept = 0;
    for (int v = 0; v < kH; ++v) {
        for (int u = 0; u < kW; ++u) {
            const size_t idx = static_cast<size_t>(v * kW + u);
            if (cur[idx] <= 0.0f) continue;
            const bool in_patch = (v >= 40 && v < 52 && u >= 58 && u < 70);
            if (in_patch) {
                if (filtered[idx] > 0.0f) ++outlier_kept;
            } else {
                ++clean_total;
                if (filtered[idx] > 0.0f) ++clean_kept;
            }
        }
    }
    ASSERT_GT(clean_total, 2000u);
    EXPECT_GT(clean_kept, clean_total * 95 / 100);
    EXPECT_EQ(outlier_kept, 0u);
}

TEST(ReconstructionQualityTest, SharpnessGateAdaptsFromHighContrastToSmoothTextureWithoutStalling) {
    BenchmarkArCoreTracker tracker;
    LockFreeRingBuffer<KeyframePacket, 4> queue;
    constexpr int kW = 128;
    constexpr int kH = 96;
    const auto pts = CreateMockPointCloud(35, 1.5f);

    std::vector<uint8_t> y_high(kW * kH, 0);
    std::vector<uint8_t> y_smooth_crisp(kW * kH, 0);
    std::vector<uint8_t> y_blur(kW * kH, 128);
    std::vector<uint8_t> uv_neutral((kW / 2) * (kH / 2), 128);
    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            // High-contrast fine checkerboard (S > 8000)
            y_high[static_cast<size_t>(r * kW + c)] = (((r / 2) + (c / 2)) % 2 == 0) ? 230 : 25;
            // Crisp medium-contrast smooth pattern (S ~ 200..400, > kGuaranteedCrispSharpness)
            y_smooth_crisp[static_cast<size_t>(r * kW + c)] =
                static_cast<uint8_t>(128 + (((r / 4) + (c / 4)) % 2 == 0 ? 12 : -12));
            // Severe motion blur (S ~ 36, < kGuaranteedCrispSharpness)
            y_blur[static_cast<size_t>(r * kW + c)] =
                static_cast<uint8_t>(128 + (((r / 4) % 2 == 0) ? 3 : -3));
        }
    }

    auto make_frame = [&](uint64_t id, int64_t ts_ns, float x_m, const uint8_t* y_ptr) {
        MockArFrameInput f;
        f.frame_id = id;
        f.timestamp_ns = ts_ns;
        f.tracking_state = AR_TRACKING_STATE_TRACKING;
        f.T_wc_gl = Eigen::Matrix4f::Identity();
        f.T_wc_gl(0, 3) = x_m;
        f.cpu_intrinsics = {150.0f, 150.0f, 64.0f, 48.0f, kW, kH};
        f.y_ptr = y_ptr;
        f.u_ptr = uv_neutral.data();
        f.v_ptr = uv_neutral.data();
        f.y_row_stride = kW;
        f.uv_row_stride = kW / 2;
        f.uv_pixel_stride = 1;
        f.world_pts = pts;
        return f;
    };

    ASSERT_TRUE(tracker.ProcessMockFrame(make_frame(0, 1'000'000'000LL, 0.00f, y_high.data()), queue));
    const float initial_baseline = tracker.GetRunningSharpnessBaseline();

    // Steady walking speed (0.35 m/s) around smooth matte side must NOT stall
    EXPECT_TRUE(tracker.ProcessMockFrame(make_frame(1, 1'200'000'000LL, 0.07f, y_smooth_crisp.data()), queue));
    EXPECT_TRUE(tracker.ProcessMockFrame(make_frame(2, 1'400'000'000LL, 0.14f, y_smooth_crisp.data()), queue));
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 3u);
    EXPECT_LT(tracker.GetRunningSharpnessBaseline(), initial_baseline);

    // Genuine motion blur during fast motion must still be rejected
    EXPECT_FALSE(tracker.ProcessMockFrame(make_frame(3, 1'600'000'000LL, 0.21f, y_blur.data()), queue));
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 3u);

    // Sustained smooth matte wall/floor frames (lower contrast than desk texture,
    // not severe zero-texture blur) must gently decay the baseline and recover.
    std::vector<uint8_t> y_smooth_wall(kW * kH, 128);
    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            y_smooth_wall[static_cast<size_t>(r * kW + c)] =
                static_cast<uint8_t>(128 + (((r / 4) + (c / 4)) % 2 == 0 ? 5 : -5));
        }
    }
    bool recovered = false;
    const float baseline_before = tracker.GetRunningSharpnessBaseline();
    for (int i = 0; i < 60; ++i) {
        if (tracker.ProcessMockFrame(
                make_frame(4u + i, 1'800'000'000LL + i * 200'000'000LL, 0.28f + i * 0.07f, y_smooth_wall.data()),
                queue)) {
            recovered = true;
            break;
        }
    }
    EXPECT_LT(tracker.GetRunningSharpnessBaseline(), baseline_before);
    EXPECT_TRUE(recovered) << "Sharpness gate should recover on sustained smooth wall/floor sweep";
}

TEST(ReconstructionQualityTest, PlanarTiltAlignmentCorrectsMonocularDepthTiltAndPreservesZeroTilt) {
    constexpr int kW = 64;
    constexpr int kH = 64;
    const Intrinsics K{80.0f, 80.0f, 32.0f, 32.0f, kW, kH};

    std::vector<float> disp(kW * kH, 0.0f);
    for (int v = 0; v < kH; ++v) {
        for (int u = 0; u < kW; ++u) {
            const float dx = static_cast<float>(u) - 32.0f;
            const float dy = static_cast<float>(v) - 32.0f;
            disp[static_cast<size_t>(v * kW + u)] =
                2.0f + 1.5f * std::exp(-(dx * dx + dy * dy) / 320.0f);
        }
    }

    auto make_anchors = [&](float true_tu, float true_tv) {
        std::vector<Eigen::Vector4f> pts;
        for (int gv = 6; gv < kH - 6; gv += 8) {
            for (int gu = 6; gu < kW - 6; gu += 8) {
                const float d_pred = disp[static_cast<size_t>(gv * kW + gu)];
                const float u_norm = (static_cast<float>(gu) + 0.5f) / static_cast<float>(kW) - 0.5f;
                const float v_norm = (static_cast<float>(gv) + 0.5f) / static_cast<float>(kH) - 0.5f;
                const float d_metric = 0.30f * d_pred + 0.80f + true_tu * u_norm + true_tv * v_norm;
                const float z = 1.0f / d_metric;
                const float x = (static_cast<float>(gu) - K.cx) * z / K.fx;
                const float y = (static_cast<float>(gv) - K.cy) * z / K.fy;
                pts.emplace_back(x, y, z, 0.95f);
            }
        }
        return pts;
    };

    // 1. Planar tilt present: recovers tilt_u ~ 0.25, tilt_v ~ -0.35 and < 5 mm median depth error
    {
        MetricDepthAligner aligner;
        const auto pts = make_anchors(0.25f, -0.35f);
        std::vector<float> out_depth(kW * kH, 0.0f);
        const auto res = aligner.AlignDisparityToMetricDepth(
            disp.data(), kW, kH, K, Eigen::Matrix4f::Identity(), pts, out_depth.data());
        ASSERT_TRUE(res.valid);
        EXPECT_NEAR(res.tilt_u, 0.25f, 0.06f);
        EXPECT_NEAR(res.tilt_v, -0.35f, 0.06f);

        std::vector<float> abs_errs_mm;
        for (int v = 4; v < kH - 4; ++v) {
            for (int u = 4; u < kW - 4; ++u) {
                const float u_norm = (static_cast<float>(u) + 0.5f) / static_cast<float>(kW) - 0.5f;
                const float v_norm = (static_cast<float>(v) + 0.5f) / static_cast<float>(kH) - 0.5f;
                const float z_true = 1.0f / (0.30f * disp[static_cast<size_t>(v * kW + u)] + 0.80f +
                                             0.25f * u_norm - 0.35f * v_norm);
                const float z_est = out_depth[static_cast<size_t>(v * kW + u)];
                if (z_est > 0.05f) {
                    abs_errs_mm.push_back(std::abs(z_est - z_true) * 1000.0f);
                }
            }
        }
        ASSERT_GT(abs_errs_mm.size(), 1000u);
        std::sort(abs_errs_mm.begin(), abs_errs_mm.end());
        EXPECT_LT(abs_errs_mm[abs_errs_mm.size() / 2], 5.0f);
    }

    // 2. Zero-tilt affine frame: tilt parameters remain near zero
    {
        MetricDepthAligner aligner;
        const auto pts = make_anchors(0.0f, 0.0f);
        std::vector<float> out_depth(kW * kH, 0.0f);
        const auto res = aligner.AlignDisparityToMetricDepth(
            disp.data(), kW, kH, K, Eigen::Matrix4f::Identity(), pts, out_depth.data());
        ASSERT_TRUE(res.valid);
        EXPECT_LT(std::abs(res.tilt_u), 1e-3f);
        EXPECT_LT(std::abs(res.tilt_v), 1e-3f);
    }
}

TEST(ReconstructionQualityTest, ExtendedDepthReferencePoseUpdatePreservesFarSurface) {
    constexpr int kW = 64;
    constexpr int kH = 48;
    const Intrinsics K{80.0f, 80.0f, 32.0f, 24.0f, kW, kH};

    // Disparity corresponding to z = 3.80 m (> static kMaxRecoveredDepthM = 3.00 m)
    std::vector<float> disp(kW * kH, 0.0f);
    std::vector<Eigen::Vector4f> pts;
    for (int v = 0; v < kH; ++v) {
        for (int u = 0; u < kW; ++u) {
            const float u_norm = (static_cast<float>(u) + 0.5f) / static_cast<float>(kW) - 0.5f;
            const float z_true = 3.60f + 0.40f * u_norm;
            disp[static_cast<size_t>(v * kW + u)] = 1.0f / z_true;
        }
    }
    for (int gv = 4; gv < kH - 4; gv += 8) {
        for (int gu = 4; gu < kW - 4; gu += 8) {
            const float u_norm = (static_cast<float>(gu) + 0.5f) / static_cast<float>(kW) - 0.5f;
            const float z_true = 3.60f + 0.40f * u_norm;
            const float x = (static_cast<float>(gu) - K.cx) * z_true / K.fx;
            const float y = (static_cast<float>(gv) - K.cy) * z_true / K.fy;
            pts.emplace_back(x, y, z_true, 0.9f);
        }
    }

    MetricDepthAligner aligner;
    aligner.SetMaxDepthRangeM(4.50f, 5.10f);
    std::vector<float> out_depth(kW * kH, 0.0f);
    const auto res0 = aligner.AlignDisparityToMetricDepth(
        disp.data(), kW, kH, K, Eigen::Matrix4f::Identity(), pts, out_depth.data());
    ASSERT_TRUE(res0.valid);
    EXPECT_GT(out_depth[(kH / 2) * kW + (kW / 2)], 3.40f);

    // Apply BA affine update and verify fallback propagation still has > 3.0 m reference points
    aligner.UpdateReferenceKeyframePose(Eigen::Matrix4f::Identity(), 1.02f, 0.0f);
    std::vector<float> out_depth2(kW * kH, 0.0f);
    const auto res1 = aligner.AlignDisparityToMetricDepth(
        disp.data(), kW, kH, K, Eigen::Matrix4f::Identity(), {}, out_depth2.data());
    ASSERT_TRUE(res1.valid);
    EXPECT_GT(res1.num_correspondences, 10u);
    EXPECT_GT(out_depth2[(kH / 2) * kW + (kW / 2)], 3.20f);
}

TEST(ReconstructionQualityTest, ParameterizedConfigsOverrideDefaultsCleanly) {
    // 1. MetricDepthAlignerConfig: disable planar tilt
    {
        constexpr int kW = 64, kH = 48;
        const Intrinsics K{80.0f, 80.0f, 32.0f, 24.0f, kW, kH};
        std::vector<float> disp(kW * kH, 2.0f);
        std::vector<Eigen::Vector4f> pts;
        for (int gv = 4; gv < kH - 4; gv += 6) {
            for (int gu = 4; gu < kW - 4; gu += 6) {
                const float u_norm = (static_cast<float>(gu) + 0.5f) / static_cast<float>(kW) - 0.5f;
                const float v_norm = (static_cast<float>(gv) + 0.5f) / static_cast<float>(kH) - 0.5f;
                const float z = 1.0f / (1.40f + 0.25f * u_norm - 0.30f * v_norm);
                pts.emplace_back((static_cast<float>(gu) - K.cx) * z / K.fx,
                                 (static_cast<float>(gv) - K.cy) * z / K.fy, z, 0.9f);
            }
        }
        MetricDepthAligner aligner;
        MetricDepthAlignerConfig cfg = aligner.GetConfig();
        cfg.enable_planar_tilt = false;
        aligner.SetConfig(cfg);
        std::vector<float> out_depth(kW * kH, 0.0f);
        const auto res = aligner.AlignDisparityToMetricDepth(
            disp.data(), kW, kH, K, Eigen::Matrix4f::Identity(), pts, out_depth.data());
        ASSERT_TRUE(res.valid);
        EXPECT_EQ(res.tilt_u, 0.0f);
        EXPECT_EQ(res.tilt_v, 0.0f);
    }

    // 2. KeyframeGatekeeperConfig: override min_translation_delta_m
    {
        BenchmarkArCoreTracker tracker;
        KeyframeGatekeeperConfig gk = tracker.GetGatekeeperConfig();
        gk.min_translation_delta_m = 0.20f;
        tracker.SetGatekeeperConfig(gk);

        LockFreeRingBuffer<KeyframePacket, 4> queue;
        std::vector<uint8_t> y(64 * 48, 128);
        std::vector<uint8_t> uv(32 * 24, 128);
        const auto pts = CreateMockPointCloud(30, 0.9f);

        MockArFrameInput f;
        f.frame_id = 0;
        f.timestamp_ns = 1'000'000'000LL;
        f.tracking_state = AR_TRACKING_STATE_TRACKING;
        f.T_wc_gl = Eigen::Matrix4f::Identity();
        f.cpu_intrinsics = {80.0f, 80.0f, 32.0f, 24.0f, 64, 48};
        f.y_ptr = y.data();
        f.u_ptr = uv.data();
        f.v_ptr = uv.data();
        f.y_row_stride = 64;
        f.uv_row_stride = 32;
        f.uv_pixel_stride = 1;
        f.world_pts = pts;
        EXPECT_TRUE(tracker.ProcessMockFrame(f, queue));

        // 10 cm translation would pass default 5 cm gate, but must be rejected by 20 cm config
        f.frame_id = 1;
        f.timestamp_ns = 1'500'000'000LL;
        f.T_wc_gl(0, 3) = 0.10f;
        EXPECT_FALSE(tracker.ProcessMockFrame(f, queue));

        // 25 cm passes
        f.frame_id = 2;
        f.timestamp_ns = 2'000'000'000LL;
        f.T_wc_gl(0, 3) = 0.25f;
        EXPECT_TRUE(tracker.ProcessMockFrame(f, queue));
    }

    // 3. TsdfPostProcessConfig: override taubin_iterations
    {
        TsdfVolumeManager tsdf;
        TsdfPostProcessConfig pp = tsdf.GetPostProcessConfig();
        pp.taubin_iterations = 2;
        tsdf.SetPostProcessConfig(pp);
        EXPECT_EQ(tsdf.GetPostProcessConfig().taubin_iterations, 2);
    }
}

TEST(MultiViewDepthRefinerTest, TwoPassWeightedMedianConvergesAndIgnoresSingleOutlier) {
    constexpr int kW = 32;
    constexpr int kH = 32;
    const Intrinsics K{40.0f, 40.0f, 16.0f, 16.0f, kW, kH};

    auto make_kf = [&](uint64_t id, float tx, float depth_m, float conf) {
        MetricKeyframe kf;
        kf.frame_id = id;
        kf.T_wc = Eigen::Matrix4f::Identity();
        kf.T_wc(0, 3) = tx;
        kf.depth_intrinsics = K;
        kf.alignment_confidence = conf;
        kf.metric_depth_m.assign(kW * kH, depth_m);
        kf.rgb_aligned.assign(kW * kH * 3, 180);
        return kf;
    };

    // 3 views at true plane 1.50 m, 1 view offset +5% (1.575 m), 1 view outlier -5% (1.425 m).
    std::vector<MetricKeyframe> kfs;
    kfs.push_back(make_kf(0, 0.00f, 1.575f, 0.8f));
    kfs.push_back(make_kf(1, 0.05f, 1.500f, 0.8f));
    kfs.push_back(make_kf(2, -0.05f, 1.500f, 0.8f));
    kfs.push_back(make_kf(3, 0.10f, 1.500f, 0.8f));
    kfs.push_back(make_kf(4, -0.10f, 1.425f, 0.8f));

    ExportMultiViewRefinementConfig cfg;
    cfg.enabled = true;
    cfg.enable_consensus_fusion = true;
    cfg.max_fusion_shift_rel = 0.06f;
    cfg.consensus_passes = 2;
    std::vector<MetricKeyframe> refined_2p;
    RefineKeyframesMultiView(kfs, 0.10f, 4.50f, cfg, refined_2p);

    const float z0 = refined_2p[0].metric_depth_m[(kH / 2) * kW + (kW / 2)];
    EXPECT_NEAR(z0, 1.500f, 0.015f);
}

}  // namespace
}  // namespace pocketscan

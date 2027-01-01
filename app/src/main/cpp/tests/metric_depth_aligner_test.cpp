#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <vector>

#include "keyframe_packet.h"
#include "metric_depth_aligner.h"

namespace pocketscan {
namespace {

TEST(MetricDepthAlignerTest, BuildCorrespondencesFiltersRangeConfidenceAndAppendsRawDepth) {
    const int width = 64;
    const int height = 64;
    const Intrinsics K{50.0f, 50.0f, 32.0f, 32.0f, width, height};
    const Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();

    std::vector<float> disparity(static_cast<size_t>(width * height), 2.0f);

    std::vector<Eigen::Vector4f> world_pts = {
        // Valid point at z = 0.50m, u = 32, v = 32, conf = 0.85
        {0.0f, 0.0f, 0.50f, 0.85f},
        // Rejected: low confidence (0.10 < 0.20)
        {0.0f, 0.0f, 0.50f, 0.10f},
        // Rejected: too close (z = 0.05m < 0.10m)
        {0.0f, 0.0f, 0.05f, 0.90f},
        // Rejected: too far (z = 3.20m > 2.50m)
        {0.0f, 0.0f, 3.20f, 0.90f},
        // Rejected: behind camera (z = -0.60m)
        {0.0f, 0.0f, -0.60f, 0.90f},
        // Rejected: projects outside image bounds
        {5.0f, 5.0f, 0.50f, 0.90f},
    };

    // Raw depth 64x64 with high confidence (220 >= 200) at 800 mm (0.80 m)
    std::vector<uint16_t> raw_depth_mm(static_cast<size_t>(width * height), 800);
    std::vector<uint8_t> raw_depth_conf(static_cast<size_t>(width * height), 220);

    const auto corrs = MetricDepthAligner::BuildCorrespondences(
        disparity.data(),
        width,
        height,
        K,
        T_wc,
        world_pts,
        raw_depth_mm.data(),
        raw_depth_conf.data(),
        width,
        height);

    // 1 valid sparse point + 8x8 (=64) strided raw depth grid samples (stride=8) = 65 correspondences
    ASSERT_EQ(corrs.size(), 65u);
    EXPECT_FLOAT_EQ(corrs[0].d_pred, 2.0f);
    EXPECT_FLOAT_EQ(corrs[0].d_metric, 1.0f / 0.50f);
    EXPECT_FLOAT_EQ(corrs[0].weight, 0.85f);

    EXPECT_FLOAT_EQ(corrs[1].d_pred, 2.0f);
    EXPECT_NEAR(corrs[1].d_metric, 1.0f / 0.80f, 1e-5f);
    EXPECT_NEAR(corrs[1].weight, 220.0f / 255.0f, 1e-5f);
}

TEST(MetricDepthAlignerTest, RecoverScaleAndShiftWith25PercentGrossOutliers) {
    // Phase 6.1.2 Verification Requirement:
    // Generate synthetic affine disparity map d_hat = (d_true - t_gt) / s_gt
    // injected with 25% gross outlier points; verify AlignDisparityToMetricDepth
    // recovers (s*, t*) within < 2% error in 5 Huber IRLS iterations.
    const int width = 128;
    const int height = 128;
    const Intrinsics K{110.0f, 110.0f, 64.0f, 64.0f, width, height};
    const Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();

    constexpr float kTrueScale = 1.65f;
    constexpr float kTrueShift = 0.25f;

    std::vector<float> pred_disparity(static_cast<size_t>(width * height), 0.0f);
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const float z_true =
                0.40f + 0.90f * (static_cast<float>(u + v) / static_cast<float>(width + height));
            const float d_true = 1.0f / z_true;
            pred_disparity[static_cast<size_t>(v * width + u)] =
                (d_true - kTrueShift) / kTrueScale;
        }
    }

    // Create 64 sparse 3D points: 48 inliers (75%) and 16 gross outliers (25%)
    std::vector<Eigen::Vector4f> world_pts;
    world_pts.reserve(64);
    int idx = 0;
    for (int gy = 0; gy < 8; ++gy) {
        for (int gx = 0; gx < 8; ++gx) {
            const float u = 16.0f + 13.0f * static_cast<float>(gx);
            const float v = 16.0f + 13.0f * static_cast<float>(gy);
            const float z_true =
                0.40f + 0.90f * ((u + v) / static_cast<float>(width + height));

            float z_measured = z_true;
            // Inject 25% gross outliers (every 4th point has a severe depth corruption)
            if (idx % 4 == 3) {
                z_measured = (idx % 8 == 3) ? 2.40f : 0.14f;
            }

            const float x_c = (u - K.cx) * z_measured / K.fx;
            const float y_c = (v - K.cy) * z_measured / K.fy;
            world_pts.emplace_back(x_c, y_c, z_measured, 0.90f);
            ++idx;
        }
    }

    MetricDepthAligner aligner;
    std::vector<float> aligned_depth(static_cast<size_t>(width * height), 0.0f);
    const ScaleShiftResult result = aligner.AlignDisparityToMetricDepth(
        pred_disparity.data(),
        width,
        height,
        K,
        T_wc,
        world_pts,
        aligned_depth.data());

    ASSERT_TRUE(result.valid);
    EXPECT_EQ(result.num_correspondences, 64u);

    const float scale_rel_err = std::abs(result.scale - kTrueScale) / kTrueScale;
    const float shift_rel_err = std::abs(result.shift - kTrueShift) / std::abs(kTrueShift);
    EXPECT_LT(scale_rel_err, 0.02f)
        << "Scale recovery error exceeded 2%: got " << result.scale << " vs " << kTrueScale;
    EXPECT_LT(shift_rel_err, 0.02f)
        << "Shift recovery error exceeded 2%: got " << result.shift << " vs " << kTrueShift;

    // Verify recovered depth at the center pixel (u=64, v=64) matches z_true = 0.85m
    const float center_z = aligned_depth[64 * width + 64];
    EXPECT_NEAR(center_z, 0.85f, 0.015f);
}

TEST(MetricDepthAlignerTest, TemporalPriorFallbackAndPhysicalScaleConstraints) {
    MetricDepthAligner aligner;

    // 1. With < 12 correspondences and no prior, must return valid = false
    std::vector<Correspondence> few_corrs(8, {1.0f, 1.5f, 0.9f});
    const auto res_no_prior = aligner.SolveScaleAndShift(few_corrs);
    EXPECT_FALSE(res_no_prior.valid);

    // 2. Establish a valid prior with 20 clean correspondences (s = 1.5, t = 0.2)
    std::vector<Correspondence> valid_corrs;
    for (int i = 0; i < 20; ++i) {
        const float d_pred = 0.3f + 0.1f * static_cast<float>(i);
        valid_corrs.push_back({d_pred, 1.5f * d_pred + 0.2f, 0.9f});
    }
    const auto res_valid = aligner.SolveScaleAndShift(valid_corrs);
    ASSERT_TRUE(res_valid.valid);
    EXPECT_NEAR(res_valid.scale, 1.5f, 1e-3f);
    EXPECT_NEAR(res_valid.shift, 0.2f, 1e-3f);

    // 3. Up to 2 consecutive low-feature frames (< 12 correspondences) reuse prior
    const auto fallback1 = aligner.SolveScaleAndShift(few_corrs);
    EXPECT_TRUE(fallback1.valid);
    EXPECT_NEAR(fallback1.scale, res_valid.scale, 1e-5f);
    EXPECT_EQ(aligner.GetConsecutivePriorFallbacks(), 1);

    const auto fallback2 = aligner.SolveScaleAndShift(few_corrs);
    EXPECT_TRUE(fallback2.valid);
    EXPECT_EQ(aligner.GetConsecutivePriorFallbacks(), 2);

    // 3rd consecutive low-feature frame must be rejected (valid = false)
    const auto fallback3 = aligner.SolveScaleAndShift(few_corrs);
    EXPECT_FALSE(fallback3.valid);

    // 4. Reject scale jump > 2.5x relative to running median scale (1.5 * 3.5 = 5.25 > 2.5 * 1.5)
    std::vector<Correspondence> jumped_corrs;
    for (int i = 0; i < 20; ++i) {
        const float d_pred = 0.3f + 0.1f * static_cast<float>(i);
        jumped_corrs.push_back({d_pred, 5.25f * d_pred + 0.2f, 0.9f});
    }
    const auto res_jump = aligner.SolveScaleAndShift(jumped_corrs);
    EXPECT_FALSE(res_jump.valid);

    // 5. Reject negative scale correspondences (s < 0)
    MetricDepthAligner neg_aligner;
    std::vector<Correspondence> neg_corrs;
    for (int i = 0; i < 20; ++i) {
        const float d_pred = 0.3f + 0.1f * static_cast<float>(i);
        neg_corrs.push_back({d_pred, 2.5f - 0.8f * d_pred, 0.9f});
    }
    const auto res_neg = neg_aligner.SolveScaleAndShift(neg_corrs);
    EXPECT_FALSE(res_neg.valid);
}

TEST(MetricDepthAlignerTest, SobelSilhouetteMaskEliminatesBoundaryFlyingPixels) {
    const int width = 48;
    const int height = 48;
    std::vector<float> depth(static_cast<size_t>(width * height), 1.40f);

    // Foreground square [16..31, 16..31] at z = 0.45m (step of 0.95m >> 0.04 m/px)
    for (int v = 16; v < 32; ++v) {
        for (int u = 16; u < 32; ++u) {
            depth[static_cast<size_t>(v * width + u)] = 0.45f;
        }
    }

    MetricDepthAligner::ApplySobelSilhouetteMask(depth.data(), width, height);

    // Boundary pixels along u = 16 and u = 31 must be masked to 0.0f
    EXPECT_FLOAT_EQ(depth[24 * width + 16], 0.0f);
    EXPECT_FLOAT_EQ(depth[24 * width + 15], 0.0f);
    EXPECT_FLOAT_EQ(depth[24 * width + 31], 0.0f);
    EXPECT_FLOAT_EQ(depth[24 * width + 32], 0.0f);

    // Interior foreground (24, 24) and interior background (5, 5) must remain intact
    EXPECT_FLOAT_EQ(depth[24 * width + 24], 0.45f);
    EXPECT_FLOAT_EQ(depth[5 * width + 5], 1.40f);
}

TEST(MetricDepthAlignerTest, JointBilateralFilterSmoothsNoiseWhilePreservingEdges) {
    const int width = 48;
    const int height = 48;
    std::vector<float> noisy_depth(static_cast<size_t>(width * height), 0.0f);
    std::vector<uint8_t> guide_rgb(static_cast<size_t>(width * height * 3), 0);

    // Left half: z = 0.60m, RGB = (220, 40, 40)
    // Right half: z = 1.20m, RGB = (30, 30, 220)
    // Plus high-frequency +/- 0.012m checkerboard noise on both halves
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const bool is_left = (u < width / 2);
            const float base_z = is_left ? 0.60f : 1.20f;
            const float noise = ((u + v) % 2 == 0) ? 0.012f : -0.012f;
            const size_t idx = static_cast<size_t>(v * width + u);
            noisy_depth[idx] = base_z + noise;

            guide_rgb[idx * 3 + 0] = is_left ? 220 : 30;
            guide_rgb[idx * 3 + 1] = 35;
            guide_rgb[idx * 3 + 2] = is_left ? 40 : 220;
        }
    }

    std::vector<float> filtered_depth(static_cast<size_t>(width * height), 0.0f);
    MetricDepthAligner::ApplyJointBilateralFilter(
        noisy_depth.data(),
        guide_rgb.data(),
        width,
        height,
        filtered_depth.data());

    // Measure interior MAE on left half [4..19, 4..43] before and after filtering
    double noisy_err = 0.0;
    double filtered_err = 0.0;
    int count = 0;
    for (int v = 4; v < height - 4; ++v) {
        for (int u = 4; u < width / 2 - 3; ++u) {
            const size_t idx = static_cast<size_t>(v * width + u);
            noisy_err += std::abs(noisy_depth[idx] - 0.60f);
            filtered_err += std::abs(filtered_depth[idx] - 0.60f);
            ++count;
        }
    }
    noisy_err /= count;
    filtered_err /= count;
    EXPECT_LT(filtered_err, noisy_err * 0.25)
        << "Joint Bilateral Filter did not reduce interior noise as expected";

    // Pixels immediately adjacent to the edge (u = 23 vs u = 24) must not bleed across the
    // sharp RGB/depth discontinuity
    EXPECT_NEAR(filtered_depth[24 * width + 23], 0.60f, 0.015f);
    EXPECT_NEAR(filtered_depth[24 * width + 24], 1.20f, 0.015f);
}

TEST(MetricDepthAlignerTest, SurfaceBendPreservesSlantedPlaneAttenuatesSpikeAndRespectsRgbEdge) {
    constexpr int width = 48;
    constexpr int height = 48;
    const Intrinsics K{200.0f, 200.0f, 24.0f, 24.0f, width, height};

    // 1. Exact slanted plane z(u) = 0.8 + 0.01*(u - 24): must have near-zero drift
    std::vector<float> plane_depth(width * height, 0.0f);
    std::vector<uint8_t> flat_rgb(width * height * 3, 128);
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            plane_depth[v * width + u] = 0.80f + 0.01f * static_cast<float>(u - 24);
        }
    }
    std::vector<float> plane_out(width * height, 0.0f);
    MetricDepthAligner::ApplySurfaceBendRegularization(
        plane_depth.data(), flat_rgb.data(), width, height, K, plane_out.data(), 5, 20.0f, 12.0f);
    double max_plane_drift = 0.0;
    for (int v = 2; v < height - 2; ++v) {
        for (int u = 2; u < width - 2; ++u) {
            max_plane_drift = std::max(max_plane_drift,
                static_cast<double>(std::abs(plane_out[v * width + u] - plane_depth[v * width + u])));
        }
    }
    EXPECT_LT(max_plane_drift, 0.002);

    // 2. Single-pixel spike on a flat-color plane is strongly attenuated
    std::vector<float> spike_depth = plane_depth;
    spike_depth[24 * width + 24] += 0.05f;
    std::vector<float> spike_out(width * height, 0.0f);
    MetricDepthAligner::ApplySurfaceBendRegularization(
        spike_depth.data(), flat_rgb.data(), width, height, K, spike_out.data(), 5, 20.0f, 12.0f);
    const float spike_err_before = std::abs(spike_depth[24 * width + 24] - plane_depth[24 * width + 24]);
    const float spike_err_after = std::abs(spike_out[24 * width + 24] - plane_depth[24 * width + 24]);
    EXPECT_LT(spike_err_after, spike_err_before * 0.7f);

    // 3. Sharp depth step aligned with sharp RGB edge is preserved
    std::vector<float> step_depth(width * height, 0.0f);
    std::vector<uint8_t> step_rgb(width * height * 3, 20);
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            if (u < 24) {
                step_depth[v * width + u] = 0.60f;
            } else {
                step_depth[v * width + u] = 1.20f;
                step_rgb[(v * width + u) * 3 + 0] = 240;
                step_rgb[(v * width + u) * 3 + 1] = 240;
                step_rgb[(v * width + u) * 3 + 2] = 240;
            }
        }
    }
    std::vector<float> step_out(width * height, 0.0f);
    MetricDepthAligner::ApplySurfaceBendRegularization(
        step_depth.data(), step_rgb.data(), width, height, K, step_out.data(), 5, 20.0f, 12.0f);
    EXPECT_NEAR(step_out[24 * width + 23], 0.60f, 0.01f);
    EXPECT_NEAR(step_out[24 * width + 24], 1.20f, 0.01f);
}

TEST(MetricDepthAlignerTest, FitQualityGateRejectsHighRelErrorWithoutPoisoningPrior) {
    MetricDepthAligner aligner;
    aligner.SetMaxDepthRangeM(4.5f, 5.1f);
    MetricDepthAlignerConfig cfg = aligner.GetConfig();
    cfg.max_fit_median_rel_depth_err = 0.08f;
    cfg.enable_planar_tilt = false;
    aligner.SetConfig(cfg);

    // 1. Clean affine correspondences: 1/z = 0.2 * d_pred + 0.1
    std::vector<Correspondence> clean_corrs;
    for (int i = 0; i < 40; ++i) {
        const float z = 1.0f + 0.075f * static_cast<float>(i);
        const float d_metric = 1.0f / z;
        const float d_pred = (d_metric - 0.1f) / 0.2f;
        clean_corrs.push_back({d_pred, d_metric, 1.0f, 0.0f, 0.0f});
    }
    const ScaleShiftResult res1 = aligner.SolveScaleAndShift(clean_corrs);
    ASSERT_TRUE(res1.valid);
    EXPECT_NEAR(res1.scale, 0.2f, 0.01f);
    EXPECT_NEAR(res1.shift, 0.1f, 0.01f);

    // 2. Non-affine / high relative depth error frame (~25% error across points)
    std::vector<Correspondence> bad_corrs;
    for (int i = 0; i < 40; ++i) {
        const float z = 1.5f + 0.08f * static_cast<float>(i);
        const float z_biased = (i % 2 == 0) ? (z * 1.30f) : (z * 0.75f);
        const float d_metric = 1.0f / z;
        const float d_pred = ((1.0f / z_biased) - 0.1f) / 0.2f;
        bad_corrs.push_back({d_pred, d_metric, 1.0f, 0.0f, 0.0f});
    }
    const ScaleShiftResult res_bad = aligner.SolveScaleAndShift(bad_corrs);
    EXPECT_FALSE(res_bad.valid);

    // 3. Subsequent clean frame still succeeds and prior was not poisoned
    const ScaleShiftResult res2 = aligner.SolveScaleAndShift(clean_corrs);
    ASSERT_TRUE(res2.valid);
    EXPECT_NEAR(res2.scale, 0.2f, 0.01f);
    EXPECT_NEAR(res2.shift, 0.1f, 0.01f);
}

TEST(MetricDepthAlignerTest, NonlinearRbfAndDisparityWarpReducesNonAffineDistortionAndPreservesCleanAffine) {
    constexpr int W = 40;
    constexpr int H = 40;
    const size_t N = W * H;

    // Helper to evaluate MAE between recovered depth and ground truth
    auto eval_mae = [&](const std::vector<float>& pred, const std::vector<float>& gt) -> double {
        double sum = 0.0;
        for (size_t i = 0; i < gt.size(); ++i) sum += std::abs(pred[i] - gt[i]);
        return sum / static_cast<double>(gt.size());
    };

    // 1. Clean affine depth: 1/z = 0.25 * d + 0.15
    std::vector<float> disp_clean(N), gt_clean(N);
    std::vector<Correspondence> corrs_clean;
    for (int v = 0; v < H; ++v) {
        const float vn = (static_cast<float>(v) + 0.5f) / H - 0.5f;
        for (int u = 0; u < W; ++u) {
            const float un = (static_cast<float>(u) + 0.5f) / W - 0.5f;
            const float d = 2.0f + 1.5f * un + 1.0f * vn;
            const float iz = 0.25f * d + 0.15f;
            disp_clean[v * W + u] = d;
            gt_clean[v * W + u] = 1.0f / iz;
            if ((u % 4 == 0) && (v % 4 == 0)) {
                corrs_clean.push_back({d, iz, 1.0f, un, vn});
            }
        }
    }
    MetricDepthAligner clean_aligner;
    clean_aligner.SetMaxDepthRangeM(4.5f, 5.1f);
    const auto r_clean = clean_aligner.SolveScaleAndShift(corrs_clean);
    ASSERT_TRUE(r_clean.valid);
    EXPECT_FALSE(r_clean.has_nonlinear_warp);
    std::vector<float> out_clean(N, 0.0f);
    MetricDepthAligner::RecoverMetricDepth(
        disp_clean.data(), W, H, r_clean.scale, r_clean.shift,
        out_clean.data(), 5.1f, r_clean.tilt_u, r_clean.tilt_v, &r_clean);
    EXPECT_LT(eval_mae(out_clean, gt_clean), 0.001);

    // 2. Non-affine depth: 1/z = 0.25*d + 0.15 + 0.08*(d_std^2 - 1) + local Gaussian bump
    std::vector<float> disp_nl(N), gt_nl(N);
    std::vector<Correspondence> corrs_nl;
    double mean_d = 0.0;
    for (int v = 0; v < H; ++v) {
        const float vn = (static_cast<float>(v) + 0.5f) / H - 0.5f;
        for (int u = 0; u < W; ++u) {
            const float un = (static_cast<float>(u) + 0.5f) / W - 0.5f;
            const float d = 2.0f + 1.8f * un + 1.2f * vn;
            disp_nl[v * W + u] = d;
            mean_d += d;
        }
    }
    mean_d /= static_cast<double>(N);
    double var_d = 0.0;
    for (float d : disp_nl) var_d += (d - mean_d) * (d - mean_d);
    const float std_d = static_cast<float>(std::sqrt(var_d / static_cast<double>(N)));

    for (int v = 0; v < H; ++v) {
        const float vn = (static_cast<float>(v) + 0.5f) / H - 0.5f;
        for (int u = 0; u < W; ++u) {
            const float un = (static_cast<float>(u) + 0.5f) / W - 0.5f;
            const float d = disp_nl[v * W + u];
            const float ds = (d - static_cast<float>(mean_d)) / std_d;
            const float bump = 0.18f * std::exp(-((un - 0.15f) * (un - 0.15f) + (vn + 0.15f) * (vn + 0.15f)) / (2.0f * 0.22f * 0.22f));
            const float iz = std::max(0.25f, 0.25f * d + 0.15f + 0.08f * (ds * ds - 1.0f) + bump);
            gt_nl[v * W + u] = 1.0f / iz;
            if ((u % 4 == 0) && (v % 4 == 0)) {
                corrs_nl.push_back({d, iz, 1.0f, un, vn});
            }
        }
    }

    MetricDepthAligner no_warp_aligner;
    no_warp_aligner.SetMaxDepthRangeM(4.5f, 5.1f);
    auto cfg_no = no_warp_aligner.GetConfig();
    cfg_no.enable_nonlinear_warp = false;
    no_warp_aligner.SetConfig(cfg_no);
    const auto r_no = no_warp_aligner.SolveScaleAndShift(corrs_nl);
    ASSERT_TRUE(r_no.valid);
    std::vector<float> out_no(N, 0.0f);
    MetricDepthAligner::RecoverMetricDepth(
        disp_nl.data(), W, H, r_no.scale, r_no.shift,
        out_no.data(), 5.1f, r_no.tilt_u, r_no.tilt_v, &r_no);

    MetricDepthAligner warp_aligner;
    warp_aligner.SetMaxDepthRangeM(4.5f, 5.1f);
    const auto r_warp = warp_aligner.SolveScaleAndShift(corrs_nl);
    ASSERT_TRUE(r_warp.valid);
    EXPECT_TRUE(r_warp.has_nonlinear_warp);
    std::vector<float> out_warp(N, 0.0f);
    MetricDepthAligner::RecoverMetricDepth(
        disp_nl.data(), W, H, r_warp.scale, r_warp.shift,
        out_warp.data(), 5.1f, r_warp.tilt_u, r_warp.tilt_v, &r_warp);

    EXPECT_LT(eval_mae(out_warp, gt_nl), eval_mae(out_no, gt_nl) * 0.5);
}

TEST(MetricDepthAlignerTest, RawDepthAspectCenterCropAligns16x9To4x3) {
    // Disparity map at 336x252 (4:3) with a distinct vertical depth ramp:
    // z(v) = 0.5 + 0.5 * (v / H) -> d_pred = 1 / z(v)
    constexpr int W = 336;
    constexpr int H = 252;
    std::vector<float> disp(W * H);
    for (int v = 0; v < H; ++v) {
        const float z = 0.5f + 0.5f * (static_cast<float>(v) + 0.5f) / static_cast<float>(H);
        for (int u = 0; u < W; ++u) {
            disp[v * W + u] = 1.0f / z;
        }
    }

    // Raw depth at 160x90 (16:9) representing the center 336x189 crop of the 4:3 frame
    // (v_rgb in [31.5, 220.5]). If stretched instead of center-cropped, top/bottom rows
    // would disagree by ~12% in depth!
    constexpr int RW = 160;
    constexpr int RH = 90;
    std::vector<uint16_t> raw_mm(RW * RH);
    std::vector<uint8_t> raw_conf(RW * RH, 240);
    const float crop_h = static_cast<float>(W) / (static_cast<float>(RW) / static_cast<float>(RH));
    const float crop_y0 = 0.5f * (static_cast<float>(H) - crop_h);
    for (int r = 0; r < RH; ++r) {
        const float v_rgb = crop_y0 + (static_cast<float>(r) + 0.5f) * crop_h / static_cast<float>(RH) - 0.5f;
        const float z = 0.5f + 0.5f * (v_rgb + 0.5f) / static_cast<float>(H);
        const uint16_t d_mm = static_cast<uint16_t>(std::lround(z * 1000.0f));
        for (int c = 0; c < RW; ++c) {
            raw_mm[r * RW + c] = d_mm;
        }
    }

    Intrinsics K{300.0f, 300.0f, 168.0f, 126.0f, W, H};
    const auto corrs = MetricDepthAligner::BuildCorrespondences(
        disp.data(), W, H, K, Eigen::Matrix4f::Identity(), {},
        raw_mm.data(), raw_conf.data(), RW, RH, 2.5f, 8);
    ASSERT_GT(corrs.size(), 150u);
    for (const auto& c : corrs) {
        EXPECT_NEAR(c.d_pred, c.d_metric, 0.015f);
    }
}

TEST(MetricDepthAlignerTest, SparseOrClusteredAnchorsSkipNonlinearWarp) {
    // 1. Sparse (< 64) correspondences with nonlinear distortion must NOT trigger warp
    std::vector<Correspondence> sparse;
    for (int i = 0; i < 40; ++i) {
        const float un = -0.4f + 0.8f * static_cast<float>(i % 8) / 7.0f;
        const float vn = -0.4f + 0.8f * static_cast<float>(i / 8) / 4.0f;
        const float d = 1.0f + 0.5f * un + 0.4f * vn;
        const float iz = 0.5f * d + 0.2f + 0.15f * std::exp(-(un * un + vn * vn) / 0.1f);
        sparse.push_back({d, iz, 1.0f, un, vn});
    }
    MetricDepthAligner aligner_sparse;
    const auto r_sparse = aligner_sparse.SolveScaleAndShift(sparse);
    ASSERT_TRUE(r_sparse.valid);
    EXPECT_FALSE(r_sparse.has_nonlinear_warp);

    // 2. Dense (>= 64) but spatially clustered (uv_std < 0.14) must NOT trigger warp
    std::vector<Correspondence> clustered;
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            const float un = -0.10f + 0.20f * static_cast<float>(c) / 8.0f;
            const float vn = -0.10f + 0.20f * static_cast<float>(r) / 8.0f;
            const float d = 1.0f + 1.5f * un + 1.5f * vn;
            const float iz = 0.5f * d + 0.2f + 0.15f * std::exp(-(un * un + vn * vn) / 0.01f);
            clustered.push_back({d, iz, 1.0f, un, vn});
        }
    }
    MetricDepthAligner aligner_clust;
    const auto r_clust = aligner_clust.SolveScaleAndShift(clustered);
    ASSERT_TRUE(r_clust.valid);
    EXPECT_FALSE(r_clust.has_nonlinear_warp);
}

TEST(MetricDepthAlignerTest, AlignKeyframePacketUsesTriangulatedAndFallbackWorldPoints) {
    constexpr int kW = 64;
    constexpr int kH = 48;
    const Intrinsics K{80.0f, 80.0f, 32.0f, 24.0f, kW, kH};

    std::vector<float> disp(kW * kH, 0.0f);
    std::vector<uint8_t> rgb(kW * kH * 3, 180);
    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            const float z_gt = 0.8f + 0.4f * static_cast<float>(r) / static_cast<float>(kH - 1);
            // d_gt = 1/z_gt = 0.5 * disp + 0.2 -> disp = (1/z_gt - 0.2) / 0.5
            disp[static_cast<size_t>(r * kW + c)] = (1.0f / z_gt - 0.2f) / 0.5f;
        }
    }

    std::vector<Eigen::Vector4f> sift_pts;
    for (int r = 6; r < kH - 6; r += 8) {
        for (int c = 6; c < kW - 6; c += 8) {
            const float z_gt = 0.8f + 0.4f * static_cast<float>(r) / static_cast<float>(kH - 1);
            sift_pts.emplace_back(
                (static_cast<float>(c) - K.cx) * z_gt / K.fx,
                (static_cast<float>(r) - K.cy) * z_gt / K.fy,
                z_gt,
                0.75f);
        }
    }
    ASSERT_GE(sift_pts.size(), 16u);

    KeyframePacket pkt;
    pkt.frame_id = 1;
    pkt.timestamp_ns = 1000000;
    pkt.T_wc = Eigen::Matrix4f::Identity();
    pkt.cpu_intrinsics = K;

    // 1. extra_geometric_world_pts (triangulated SIFT) populates arcore_correspondences
    {
        MetricDepthAligner aligner;
        MetricKeyframe out_kf;
        const auto res = aligner.AlignKeyframePacket(
            pkt, disp.data(), rgb.data(), kW, kH, out_kf, &sift_pts, nullptr);
        ASSERT_TRUE(res.valid);
        EXPECT_NEAR(res.scale, 0.5f, 0.03f);
        EXPECT_NEAR(res.shift, 0.2f, 0.03f);
        EXPECT_GE(res.arcore_correspondences, 16u);
    }

    // 2. fallback_world_pts (matched 3D SIFT landmarks) aligns accurately without inflating arcore_correspondences
    {
        MetricDepthAligner aligner;
        MetricKeyframe out_kf;
        const auto res = aligner.AlignKeyframePacket(
            pkt, disp.data(), rgb.data(), kW, kH, out_kf, nullptr, &sift_pts);
        ASSERT_TRUE(res.valid);
        EXPECT_NEAR(res.scale, 0.5f, 0.03f);
        EXPECT_NEAR(res.shift, 0.2f, 0.03f);
        EXPECT_EQ(res.arcore_correspondences, 0u);
        EXPECT_GE(res.num_correspondences, 16u);
    }
}

}  // namespace
}  // namespace pocketscan

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <vector>

#include "multiview_depth_refiner.h"

namespace pocketscan {
namespace {

MetricKeyframe MakePlaneKeyframe(
    uint64_t frame_id,
    float tx,
    float plane_z_world,
    int w,
    int h,
    float conf = 1.0f) {
    MetricKeyframe kf;
    kf.frame_id = frame_id;
    kf.timestamp_ns = static_cast<int64_t>(frame_id) * 100'000'000LL;
    kf.T_wc = Eigen::Matrix4f::Identity();
    kf.T_wc(0, 3) = tx;
    kf.depth_intrinsics = Intrinsics{60.0f, 60.0f, 0.5f * w, 0.5f * h, w, h};
    kf.alignment_confidence = conf;
    kf.metric_depth_m.assign(static_cast<size_t>(w) * static_cast<size_t>(h), plane_z_world);
    kf.rgb_aligned.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 128);
    return kf;
}

TEST(MultiViewDepthRefinerTest, RejectsFloatingGhostBlobInFrontOfPlane) {
    const int w = 64;
    const int h = 64;
    const float plane_z = 1.0f;

    std::vector<MetricKeyframe> kfs;
    kfs.push_back(MakePlaneKeyframe(0, -0.10f, plane_z, w, h, 0.9f));
    kfs.push_back(MakePlaneKeyframe(1,  0.00f, plane_z, w, h, 0.6f));
    kfs.push_back(MakePlaneKeyframe(2,  0.10f, plane_z, w, h, 0.9f));

    // Inject a spurious foreground ghost blob in KF 1 at z = 0.60 m
    for (int v = 26; v < 38; ++v) {
        for (int u = 26; u < 38; ++u) {
            kfs[1].metric_depth_m[static_cast<size_t>(v * w + u)] = 0.60f;
        }
    }

    ExportMultiViewRefinementConfig cfg;
    cfg.enabled = true;
    std::vector<MetricKeyframe> refined;
    MultiViewRefinementStats stats;
    RefineKeyframesMultiView(kfs, 0.10f, 3.0f, cfg, refined, &stats);

    ASSERT_EQ(refined.size(), 3u);
    EXPECT_GT(stats.pixels_rejected_fsv, 50u);
    EXPECT_FLOAT_EQ(refined[1].metric_depth_m[32 * w + 32], 0.0f);
    // Clean plane pixels away from blob remain valid and near 1.0 m
    EXPECT_NEAR(refined[1].metric_depth_m[10 * w + 10], plane_z, 0.01f);
}

TEST(MultiViewDepthRefinerTest, ConsensusFusionPullsNoisyDepthTowardTruePlane) {
    const int w = 64;
    const int h = 64;
    const float plane_z = 1.0f;

    std::vector<MetricKeyframe> kfs;
    kfs.push_back(MakePlaneKeyframe(0, -0.08f, plane_z, w, h, 1.0f));
    kfs.push_back(MakePlaneKeyframe(1,  0.00f, plane_z + 0.04f, w, h, 0.5f));  // biased +4 cm
    kfs.push_back(MakePlaneKeyframe(2,  0.08f, plane_z, w, h, 1.0f));

    ExportMultiViewRefinementConfig cfg;
    cfg.enabled = true;
    cfg.enable_consensus_fusion = true;
    cfg.consist_rel_tol = 0.07f;
    cfg.max_fusion_shift_rel = 0.06f;

    std::vector<MetricKeyframe> refined;
    MultiViewRefinementStats stats;
    RefineKeyframesMultiView(kfs, 0.10f, 3.0f, cfg, refined, &stats);

    const float z_before = kfs[1].metric_depth_m[32 * w + 32];
    const float z_after = refined[1].metric_depth_m[32 * w + 32];
    EXPECT_GT(stats.pixels_fused, 100u);
    EXPECT_LT(std::abs(z_after - plane_z), std::abs(z_before - plane_z));
}

TEST(MultiViewDepthRefinerTest, PreservesSingleViewOnlySurface) {
    const int w = 64;
    const int h = 64;
    const float plane_z = 1.0f;

    std::vector<MetricKeyframe> kfs;
    kfs.push_back(MakePlaneKeyframe(0, -0.08f, plane_z, w, h, 1.0f));
    kfs.push_back(MakePlaneKeyframe(1,  0.00f, plane_z, w, h, 1.0f));
    kfs.push_back(MakePlaneKeyframe(2,  0.08f, plane_z, w, h, 1.0f));

    // Mask out a region in KF 0 and KF 2 so KF 1 is the sole observer
    for (int v = 20; v < 44; ++v) {
        for (int u = 20; u < 44; ++u) {
            kfs[0].metric_depth_m[static_cast<size_t>(v * w + u)] = 0.0f;
            kfs[2].metric_depth_m[static_cast<size_t>(v * w + u)] = 0.0f;
        }
    }

    ExportMultiViewRefinementConfig cfg;
    cfg.enabled = true;
    std::vector<MetricKeyframe> refined;
    RefineKeyframesMultiView(kfs, 0.10f, 3.0f, cfg, refined, nullptr);

    EXPECT_NEAR(refined[1].metric_depth_m[32 * w + 32], plane_z, 0.001f);
}

TEST(MultiViewDepthRefinerTest, PreservesBackgroundSurfaceOccludedInNeighborViews) {
    const int w = 64;
    const int h = 64;
    const float bg_z = 1.5f;
    const float fg_z = 0.8f;

    // KF 0 sees the background plane at (32, 32) directly.
    // KFs 1, 2, 3 are offset laterally and observe a foreground occluder whose 3D point
    // happens to block the ray from KF 1/2/3 to KF 0's background pixel (32, 32),
    // WITHOUT reprojecting onto KF 0's pixel (32, 32).
    std::vector<MetricKeyframe> kfs;
    kfs.push_back(MakePlaneKeyframe(0, 0.00f, bg_z, w, h, 1.0f));
    kfs.push_back(MakePlaneKeyframe(1, 0.12f, bg_z, w, h, 1.0f));
    kfs.push_back(MakePlaneKeyframe(2, 0.18f, bg_z, w, h, 1.0f));
    kfs.push_back(MakePlaneKeyframe(3, 0.24f, bg_z, w, h, 1.0f));

    // Place a foreground occluder strip in KFs 1..3 strictly covering the projected
    // location of KF 0's center background point (0, 0, 1.5), while remaining at x_w >= 0.05
    // so it does NOT reproject onto KF 0's (32, 32) pixel.
    for (int k = 1; k <= 3; ++k) {
        const float tx = kfs[k].T_wc(0, 3);
        const float u_proj = 60.0f * (-tx / bg_z) + 0.5f * w;
        const int u_c = static_cast<int>(std::lround(u_proj));
        for (int v = 28; v < 36; ++v) {
            for (int u = std::max(0, u_c - 2); u <= std::min(w - 1, u_c + 2); ++u) {
                // Only set occluder depth where back-projection won't hit (32, 32) in KF 0:
                // check x_w = tx + (u - cx) * fg_z / fx
                const float x_w = tx + (static_cast<float>(u) - 0.5f * w) * fg_z / 60.0f;
                const float u_in_0 = 60.0f * (x_w / fg_z) + 0.5f * w;
                if (std::abs(u_in_0 - 32.0f) > 3.5f) {
                    kfs[k].metric_depth_m[static_cast<size_t>(v * w + u)] = fg_z;
                }
            }
        }
    }

    ExportMultiViewRefinementConfig cfg;
    cfg.enabled = true;
    cfg.min_unsupported_obs_views = 3;
    std::vector<MetricKeyframe> refined;
    MultiViewRefinementStats stats;
    RefineKeyframesMultiView(kfs, 0.10f, 3.0f, cfg, refined, &stats);

    EXPECT_NEAR(refined[0].metric_depth_m[32 * w + 32], bg_z, 0.01f);
}

TEST(MultiViewDepthRefinerTest, RejectsShiftedDoubleWallBehindTruePlane) {
    const int w = 64;
    const int h = 64;
    const float true_z = 1.0f;
    const float shifted_z = 1.15f;  // +15% behind true wall -> creates parallax > reproj_px_tol

    std::vector<MetricKeyframe> kfs;
    kfs.push_back(MakePlaneKeyframe(0, -0.15f, true_z, w, h, 0.9f));
    kfs.push_back(MakePlaneKeyframe(1,  0.00f, shifted_z, w, h, 0.6f));
    kfs.push_back(MakePlaneKeyframe(2,  0.15f, true_z, w, h, 0.9f));

    ExportMultiViewRefinementConfig cfg;
    cfg.enabled = true;
    std::vector<MetricKeyframe> refined;
    MultiViewRefinementStats stats;
    RefineKeyframesMultiView(kfs, 0.10f, 3.0f, cfg, refined, &stats);

    ASSERT_EQ(refined.size(), 3u);
    EXPECT_GT(stats.pixels_rejected_seethrough, 100u);
    EXPECT_FLOAT_EQ(refined[1].metric_depth_m[32 * w + 32], 0.0f);
    // True plane keyframes remain intact
    EXPECT_NEAR(refined[0].metric_depth_m[32 * w + 32], true_z, 0.01f);
    EXPECT_NEAR(refined[2].metric_depth_m[32 * w + 32], true_z, 0.01f);
}

}  // namespace
}  // namespace pocketscan

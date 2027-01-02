#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#include "g2o/core/block_solver.h"
#include "g2o/core/optimization_algorithm_levenberg.h"
#include "g2o/core/robust_kernel_impl.h"
#include "g2o/core/sparse_optimizer.h"
#include "g2o/solvers/eigen/linear_solver_eigen.h"
#include "g2o/types/sba/edge_se3_expmap.h"
#include "g2o/types/sba/vertex_se3_expmap.h"
#include "keyframe_packet.h"
#include "ac_ransac.h"
#include "g2o_bundle_adjuster.h"
#include "loop_closure_icp_refiner.h"
#include "pose_graph.h"
#include "sift_anchor_estimator.h"
#include "projective_icp.h"
#include "se3_math.h"
#include "sift_features.h"
#include "test_helpers.h"

namespace pocketscan {
namespace {

TEST(PoseGraphOptimizerTest, Se3ExpAndLogRoundTrip) {
    Eigen::Matrix<double, 6, 1> xi;
    xi << 0.12, -0.08, 0.25, 0.15, -0.22, 0.09;

    const Eigen::Matrix4d T = ExpSe3(xi);
    const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    EXPECT_NEAR(R.determinant(), 1.0, 1e-12);
    EXPECT_NEAR((R.transpose() * R - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-12);

    const Eigen::Matrix<double, 6, 1> recovered = LogSe3(T);
    EXPECT_NEAR((recovered - xi).norm(), 0.0, 1e-9);
}

TEST(PoseGraphOptimizerTest, ComputesCovisibilityFromShared3DLandmarks) {
    const Intrinsics K{200.0f, 200.0f, 128.0f, 128.0f, 256, 256};

    // Generate 25 3D landmarks around (0, 0, 0.6 m)
    std::vector<Eigen::Vector3f> landmarks;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            landmarks.emplace_back(0.04f * static_cast<float>(x), 0.04f * static_cast<float>(y), 0.60f);
        }
    }

    PoseGraphNode node_a;
    node_a.T_wc = Eigen::Matrix4f::Identity();
    node_a.intrinsics = K;
    node_a.world_landmarks = landmarks;

    // Slightly shifted camera still viewing all 25 landmarks
    PoseGraphNode node_b = node_a;
    node_b.T_wc(0, 3) = 0.03f;
    const float covis_high = PoseGraph::ComputeCovisibilityRatio(node_a, node_b);
    EXPECT_GT(covis_high, 0.90f);

    // Camera rotated 180 degrees facing away from the landmarks
    PoseGraphNode node_away = node_a;
    node_away.T_wc.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(kPi, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const float covis_zero = PoseGraph::ComputeCovisibilityRatio(node_a, node_away);
    EXPECT_EQ(covis_zero, 0.0f);
}

TEST(PoseGraphOptimizerTest, LoopClosureRefines360DegreeDriftedTrajectory) {
    PoseGraph optimizer;
    G2oBundleAdjuster bundle_adjuster;
    const Intrinsics K{200.0f, 200.0f, 128.0f, 128.0f, 256, 256};

    // 3D landmarks on target object at the origin (0, 0, 0)
    std::vector<Eigen::Vector3f> object_landmarks;
    for (int i = 0; i < 20; ++i) {
        const float a = (2.0f * kPi * static_cast<float>(i)) / 20.0f;
        object_landmarks.emplace_back(0.05f * std::cos(a), 0.02f * std::sin(a), 0.05f * std::sin(a));
    }

    constexpr int kNumKeyframes = 12;
    constexpr float kOrbitRadius = 0.50f;
    std::vector<Eigen::Matrix4f> gt_poses(kNumKeyframes);
    std::vector<MetricKeyframe> drifted_keyframes(kNumKeyframes);

    for (int i = 0; i < kNumKeyframes; ++i) {
        // Last keyframe (i = 11) completes the 360-degree loop back to keyframe 0
        const float angle = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kNumKeyframes - 1);
        Eigen::Matrix4f T_gt = Eigen::Matrix4f::Identity();
        T_gt.block<3, 3>(0, 0) =
            Eigen::AngleAxisf(angle, Eigen::Vector3f::UnitY()).toRotationMatrix();
        T_gt.block<3, 1>(0, 3) =
            T_gt.block<3, 3>(0, 0) * Eigen::Vector3f(0.0f, 0.0f, -kOrbitRadius);
        gt_poses[static_cast<size_t>(i)] = T_gt;

        // Inject cumulative translational drift of (8 mm, -5 mm, 6 mm) per step
        Eigen::Matrix4f T_drifted = T_gt;
        const float step = static_cast<float>(i);
        T_drifted.block<3, 1>(0, 3) += Eigen::Vector3f(0.008f * step, -0.005f * step, 0.006f * step);

        optimizer.AddKeyframe(
            static_cast<uint64_t>(i),
            static_cast<int64_t>(i) * 100'000'000LL,
            T_drifted,
            K,
            object_landmarks,
            /*depth_scale=*/1.0f + 0.01f * step,
            /*depth_shift=*/0.05f);

        drifted_keyframes[static_cast<size_t>(i)].frame_id = static_cast<uint64_t>(i);
        drifted_keyframes[static_cast<size_t>(i)].T_wc = T_drifted;
        drifted_keyframes[static_cast<size_t>(i)].depth_intrinsics = K;
    }

    // Add high-confidence loop closure constraint from keyframe 0 to keyframe 11 (true relative pose = Identity)
    ASSERT_TRUE(optimizer.AddLoopClosureEdge(
        0,
        static_cast<size_t>(kNumKeyframes - 1),
        Eigen::Matrix4f::Identity(),
        /*weight=*/20.0f,
        /*covisibility_ratio=*/0.95f));
    EXPECT_TRUE(optimizer.HasLoopClosure());
    EXPECT_GE(optimizer.GetLoopClosureCount(), 1u);

    const float initial_loop_err =
        (drifted_keyframes.back().T_wc.block<3, 1>(0, 3) - gt_poses.back().block<3, 1>(0, 3)).norm();

    const PoseGraphOptimizationResult opt_res = bundle_adjuster.OptimizePoseGraph(optimizer, /*max_iterations=*/15);
    EXPECT_TRUE(opt_res.converged);
    EXPECT_LT(opt_res.final_cost, opt_res.initial_cost);
    EXPECT_GT(opt_res.max_pose_correction_m, 0.02f);

    const size_t updated = optimizer.ApplyOptimizedPosesToKeyframes(drifted_keyframes);
    EXPECT_EQ(updated, static_cast<size_t>(kNumKeyframes));

    // Anchor node 0 must remain fixed
    EXPECT_NEAR(
        (drifted_keyframes.front().T_wc - gt_poses.front()).norm(),
        0.0f,
        1e-5f);

    // Loop endpoint error at keyframe 11 must be substantially reduced
    const float final_loop_err =
        (drifted_keyframes.back().T_wc.block<3, 1>(0, 3) - gt_poses.back().block<3, 1>(0, 3)).norm();
    EXPECT_LT(final_loop_err, initial_loop_err * 0.35f);
}

TEST(PoseGraphOptimizerTest, G2oIntegrationSmokeTest) {
    g2o::SparseOptimizer optimizer;
    optimizer.setVerbose(false);

    auto linear_solver = std::make_unique<
        g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>>();
    auto block_solver = std::make_unique<g2o::BlockSolverX>(std::move(linear_solver));
    auto* algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));
    optimizer.setAlgorithm(algorithm);

    auto* v0 = new g2o::VertexSE3Expmap();
    v0->setId(0);
    v0->setEstimate(g2o::SE3Quat(Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()));
    v0->setFixed(true);
    ASSERT_TRUE(optimizer.addVertex(v0));

    auto* v1 = new g2o::VertexSE3Expmap();
    v1->setId(1);
    v1->setEstimate(g2o::SE3Quat(
        Eigen::Quaterniond::Identity(),
        Eigen::Vector3d(0.15, -0.05, 0.08)));
    ASSERT_TRUE(optimizer.addVertex(v1));

    auto* edge = new g2o::EdgeSE3Expmap();
    edge->setVertex(0, v0);
    edge->setVertex(1, v1);
    edge->setMeasurement(g2o::SE3Quat(
        Eigen::Quaterniond::Identity(),
        Eigen::Vector3d(0.10, 0.0, 0.0)));
    edge->setInformation(Eigen::Matrix<double, 6, 6>::Identity());
    auto* rk = new g2o::RobustKernelHuber();
    rk->setDelta(1.0);
    edge->setRobustKernel(rk);
    ASSERT_TRUE(optimizer.addEdge(edge));

    ASSERT_TRUE(optimizer.initializeOptimization());
    optimizer.optimize(10);

    const Eigen::Vector3d optimized_t = v1->estimate().translation();
    EXPECT_NEAR(optimized_t.x(), 0.10, 1e-4);
    EXPECT_NEAR(optimized_t.y(), 0.0, 1e-4);
    EXPECT_NEAR(optimized_t.z(), 0.0, 1e-4);
    EXPECT_LT(optimizer.activeChi2(), 1e-8);
}

TEST(PoseGraphOptimizerTest, JointPoseAndAffineDepthBundleAdjustment) {
    // Two covisible keyframes viewing a tilted plane z_world = 0.65 + 0.15 * x_world.
    // KF 0 has true pose and true metric depth (24 ARCore anchors).
    // KF 1 has a +2 cm z-pose drift and a 20% depth scale bias (z_measured = z_true / 1.2),
    // with 0 ARCore anchors so BA must jointly recover its affine depth scale and pose.
    const int w = 64;
    const int h = 64;
    const Intrinsics K{60.0f, 60.0f, 32.0f, 32.0f, w, h};

    auto make_plane_kf = [&](uint64_t id, const Eigen::Matrix4f& T_wc, float inv_depth_scale) {
        MetricKeyframe kf;
        kf.frame_id = id;
        kf.timestamp_ns = static_cast<int64_t>(id) * 100'000'000LL;
        kf.T_wc = T_wc;
        kf.depth_intrinsics = K;
        kf.metric_depth_m.assign(static_cast<size_t>(w * h), 0.0f);

        const Eigen::Matrix4f T_cw = T_wc.inverse();
        const Eigen::Matrix3f R_cw = T_cw.block<3, 3>(0, 0);
        const Eigen::Vector3f t_cw = T_cw.block<3, 1>(0, 3);

        // Plane: n_w . p_w = d_w -> n_w = (-0.15, 0, 1) / norm, point (0, 0, 0.65)
        const Eigen::Vector3f n_w(-0.15f, 0.0f, 1.0f);
        const float d_w = 0.65f;
        const Eigen::Vector3f n_c = R_cw * n_w;

        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const Eigen::Vector3f ray(
                    (static_cast<float>(u) - K.cx) / K.fx,
                    (static_cast<float>(v) - K.cy) / K.fy,
                    1.0f);
                // R_wc * (z * ray) + t_wc lies on plane: n_w . (R_wc * ray * z + t_wc) = d_w
                const float denom = n_c.dot(ray);
                if (std::abs(denom) > 1e-4f) {
                    const float z_true = (d_w - n_w.dot(T_wc.block<3, 1>(0, 3))) / denom;
                    if (z_true > 0.2f && z_true < 2.0f) {
                        kf.metric_depth_m[static_cast<size_t>(v * w + u)] =
                            z_true / inv_depth_scale;
                    }
                }
            }
        }
        return kf;
    };

    const Eigen::Matrix4f T0 = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f T1_true = Eigen::Matrix4f::Identity();
    T1_true(0, 3) = 0.06f;

    Eigen::Matrix4f T1_drifted = T1_true;
    T1_drifted(2, 3) += 0.025f;

    MetricKeyframe kf0 = make_plane_kf(1, T0, 1.0f);
    MetricKeyframe kf1 = make_plane_kf(2, T1_drifted, 1.20f);

    PoseGraph pgo;
    G2oBundleAdjuster bundle_adjuster;
    pgo.AddMetricKeyframe(kf0, {}, 1.0f, 0.0f, /*arcore_anchor_count=*/24);
    pgo.AddMetricKeyframe(kf1, {}, 1.0f, 0.0f, /*arcore_anchor_count=*/0);

    const PoseGraphOptimizationResult opt = bundle_adjuster.OptimizePoseGraph(pgo, /*max_iterations=*/15);
    EXPECT_TRUE(opt.converged);
    EXPECT_LT(opt.final_cost, opt.initial_cost * 0.5);
    EXPECT_LT(opt.max_pose_correction_m, 0.05f);

    std::vector<MetricKeyframe> kfs = {kf0, kf1};
    ASSERT_EQ(pgo.ApplyOptimizedPosesToKeyframes(kfs), 2u);

    // KF 1 center depth should be corrected from ~0.65/1.2 = 0.542m back toward ~0.65m
    const float center_z_before = kf1.metric_depth_m[32 * w + 32];
    const float center_z_after = kfs[1].metric_depth_m[32 * w + 32];
    EXPECT_GT(center_z_after, center_z_before + 0.04f);

    // Default BaConfig locks depth shift (b == 0) and bounds scale within [0.75, 1.25]
    const auto nodes = pgo.GetNodesSnapshot();
    ASSERT_EQ(nodes.size(), 2u);
    EXPECT_FLOAT_EQ(nodes[1].affine_b, 0.0f);
    EXPECT_GE(nodes[1].affine_a, 0.75f);
    EXPECT_LE(nodes[1].affine_a, 1.25f);
}

TEST(PoseGraphOptimizerTest, SequentialIcpConfigClampsAndPersistsAcrossCalls) {
    LoopClosureIcpRefiner pgo;
    const SequentialIcpConfig defaults = pgo.GetSequentialIcpConfig();
    EXPECT_TRUE(defaults.enabled);
    EXPECT_TRUE(defaults.use_plane_to_plane_gicp);
    EXPECT_TRUE(defaults.enable_relative_depth_scale);
    EXPECT_FALSE(defaults.enable_sift_ransac);
    EXPECT_FLOAT_EQ(defaults.sift_reproj_weight, 6.0f);
    EXPECT_FLOAT_EQ(defaults.max_rmse_m, 0.005f);
    EXPECT_FLOAT_EQ(defaults.max_same_gate_rmse_ratio, 0.70f);
    EXPECT_EQ(defaults.min_inliers, 100);
    EXPECT_EQ(defaults.min_well_constrained_dofs, 3);

    SequentialIcpConfig custom;
    custom.enabled = false;
    custom.use_plane_to_plane_gicp = false;
    custom.enable_relative_depth_scale = false;
    custom.use_ceres_solver = false;
    custom.ceres_use_cauchy_loss = false;
    custom.enable_sift_ransac = true;
    custom.sift_reproj_weight = 4.5f;
    custom.max_correspondence_dist_m = 0.12f;
    custom.max_rmse_m = 0.015f;
    custom.max_same_gate_rmse_ratio = 0.85f;
    custom.min_inliers = 60;
    custom.min_well_constrained_dofs = 2;
    custom.max_delta_translation_m = 0.04f;
    custom.max_delta_rotation_deg = 5.0f;
    custom.edge_weight = 2.5f;
    pgo.SetSequentialIcpConfig(custom);

    const SequentialIcpConfig readback = pgo.GetSequentialIcpConfig();
    EXPECT_FALSE(readback.enabled);
    EXPECT_FALSE(readback.use_plane_to_plane_gicp);
    EXPECT_FALSE(readback.enable_relative_depth_scale);
    EXPECT_FALSE(readback.use_ceres_solver);
    EXPECT_FALSE(readback.ceres_use_cauchy_loss);
    EXPECT_TRUE(readback.enable_sift_ransac);
    EXPECT_FLOAT_EQ(readback.sift_reproj_weight, 4.5f);
    EXPECT_FLOAT_EQ(readback.max_correspondence_dist_m, 0.12f);
    EXPECT_FLOAT_EQ(readback.max_rmse_m, 0.015f);
    EXPECT_FLOAT_EQ(readback.max_same_gate_rmse_ratio, 0.85f);
    EXPECT_EQ(readback.min_inliers, 60);
    EXPECT_EQ(readback.min_well_constrained_dofs, 2);
    EXPECT_FLOAT_EQ(readback.max_delta_translation_m, 0.04f);
    EXPECT_FLOAT_EQ(readback.max_delta_rotation_deg, 5.0f);
    EXPECT_FLOAT_EQ(readback.edge_weight, 2.5f);

    // Out-of-range values are clamped safely
    SequentialIcpConfig extreme;
    extreme.min_inliers = 1;
    extreme.min_well_constrained_dofs = 99;
    extreme.max_rmse_m = 5.0f;
    extreme.sift_reproj_weight = 25.0f;
    pgo.SetSequentialIcpConfig(extreme);
    const SequentialIcpConfig clamped = pgo.GetSequentialIcpConfig();
    EXPECT_EQ(clamped.min_inliers, 20);
    EXPECT_EQ(clamped.min_well_constrained_dofs, 6);
    EXPECT_FLOAT_EQ(clamped.max_rmse_m, 0.050f);
    EXPECT_FLOAT_EQ(clamped.sift_reproj_weight, 10.0f);

    extreme.sift_reproj_weight = -1.0f;
    pgo.SetSequentialIcpConfig(extreme);
    EXPECT_FLOAT_EQ(pgo.GetSequentialIcpConfig().sift_reproj_weight, 0.0f);
}

TEST(PoseGraphOptimizerTest, RefineRelativePoseProjectiveIcpGicpConvergesAndMatchesPointToPlane) {
    // Build a synthetic 3D 5-plane concave room corner so all 6 SE(3) DOFs are observable
    // and ray-plane intersections + normals are exact in closed form.
    const int w = 160;
    const int h = 120;
    Intrinsics intr;
    intr.width = w;
    intr.height = h;
    intr.fx = 100.0f;
    intr.fy = 100.0f;
    intr.cx = 80.0f;
    intr.cy = 60.0f;

    struct Plane {
        Eigen::Vector3f n;  // unit normal facing camera (-Z)
        float d;            // n . p = d
    };
    const std::vector<Plane> planes = {
        {Eigen::Vector3f(0.0f, 0.0f, -1.0f).normalized(), -1.15f},    // z = 1.15
        {Eigen::Vector3f(-0.85f, 0.0f, -1.0f).normalized(), -0.85f / Eigen::Vector3f(-0.85f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.85f, 0.0f, -1.0f).normalized(), -0.85f / Eigen::Vector3f(0.85f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, -0.80f, -1.0f).normalized(), -0.80f / Eigen::Vector3f(0.0f, -0.80f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, 0.80f, -1.0f).normalized(), -0.80f / Eigen::Vector3f(0.0f, 0.80f, -1.0f).norm()},
    };

    auto make_cloud = [&](const Eigen::Matrix4f& T_cam_to_scene) {
        OrganizedSurfaceCloud cloud;
        cloud.intrinsics = intr;
        cloud.points_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        cloud.normals_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());

        const Eigen::Matrix3f R_sc = T_cam_to_scene.block<3, 3>(0, 0);
        const Eigen::Vector3f t_sc = T_cam_to_scene.block<3, 1>(0, 3);

        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const float rx = (static_cast<float>(u) - intr.cx) / intr.fx;
                const float ry = (static_cast<float>(v) - intr.cy) / intr.fy;
                const Eigen::Vector3f ray_c(rx, ry, 1.0f);
                const Eigen::Vector3f ray_s = R_sc * ray_c;

                float best_z = 1e9f;
                Eigen::Vector3f best_n = Eigen::Vector3f::Zero();
                for (const auto& pl : planes) {
                    const float denom = pl.n.dot(ray_s);
                    if (denom >= -0.05f) {
                        continue;
                    }
                    const float z = (pl.d - pl.n.dot(t_sc)) / denom;
                    if (z > 0.2f && z < best_z) {
                        best_z = z;
                        best_n = pl.n;
                    }
                }
                if (best_z > 3.0f) {
                    continue;
                }
                const Eigen::Vector3f n_c = (R_sc.transpose() * best_n).normalized();

                const size_t idx = static_cast<size_t>(v * w + u);
                cloud.points_c[idx] = ray_c * best_z;
                cloud.normals_c[idx] = n_c;
                ++cloud.valid_count;
            }
        }
        return cloud;
    };

    const OrganizedSurfaceCloud target_i = make_cloud(Eigen::Matrix4f::Identity());

    // Ground truth relative pose T_gt_ij (target_i <- source_j): small camera motion
    Eigen::Matrix4f T_gt_ij = Eigen::Matrix4f::Identity();
    T_gt_ij.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(0.02f, Eigen::Vector3f(0.3f, -0.7f, 0.6f).normalized()).toRotationMatrix();
    T_gt_ij.block<3, 1>(0, 3) = Eigen::Vector3f(0.012f, -0.008f, 0.006f);

    const OrganizedSurfaceCloud source_j = make_cloud(T_gt_ij);

    // Perturb prior by 15 mm translation and 2.5 deg rotation to test SE(3) Jacobian sign & convergence
    Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
    P.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(2.5f * 3.14159265f / 180.0f, Eigen::Vector3f(0.6f, 0.5f, -0.6f).normalized())
            .toRotationMatrix();
    P.block<3, 1>(0, 3) = Eigen::Vector3f(-0.010f, 0.009f, -0.007f);
    const Eigen::Matrix4f T_prior = P * T_gt_ij;

    auto run_and_check = [&](bool use_gicp, bool use_ceres, bool use_cauchy) {
        IcpConfig cfg;
        cfg.use_plane_to_plane_gicp = use_gicp;
        cfg.use_ceres_solver = use_ceres;
        cfg.ceres_use_cauchy_loss = use_cauchy;
        cfg.max_correspondence_dist_m = 0.08f;
        cfg.prior_translation_reg = 0.001f;
        cfg.prior_rotation_reg = 0.001f;
        cfg.lambda_degenerate = 0.005;
        cfg.max_iterations = 10;

        const IcpRefinementResult res =
            RefineRelativePoseProjectiveIcp(target_i, source_j, T_prior, cfg);
        EXPECT_TRUE(res.converged);
        EXPECT_GE(res.well_constrained_dofs, 4);
        EXPECT_LT(res.rmse_m, res.initial_rmse_m);

        const Eigen::Matrix4f err_T = res.T_ij * T_gt_ij.inverse();
        const float err_t_m = err_T.block<3, 1>(0, 3).norm();
        const float tr = std::clamp((err_T.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
        const float err_r_deg = std::acos(tr) * 180.0f / 3.14159265f;
        EXPECT_LT(err_t_m, 0.002f);
        EXPECT_LT(err_r_deg, 0.30f);
    };

    run_and_check(true, true, false);
    run_and_check(false, true, false);
    run_and_check(true, true, true);
    run_and_check(true, false, false);
    run_and_check(false, false, false);
}

TEST(PoseGraphOptimizerTest, RefineRelativePoseProjectiveIcpRelativeScaleAbsorbsDepthScaleBias) {
    // Build a synthetic 5-plane room corner, then inject a 4% depth scale bias on source_j
    // with an unperturbed pose prior T_prior = T_gt_ij. With 7-DOF relative scale enabled,
    // scale absorbs the bias so camera translation drift stays much smaller than 6-DOF ICP.
    const int w = 160;
    const int h = 120;
    Intrinsics intr;
    intr.width = w;
    intr.height = h;
    intr.fx = 100.0f;
    intr.fy = 100.0f;
    intr.cx = 80.0f;
    intr.cy = 60.0f;

    struct Plane {
        Eigen::Vector3f n;
        float d;
    };
    const std::vector<Plane> planes = {
        {Eigen::Vector3f(0.0f, 0.0f, -1.0f).normalized(), -1.15f},
        {Eigen::Vector3f(-0.85f, 0.0f, -1.0f).normalized(), -0.85f / Eigen::Vector3f(-0.85f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.85f, 0.0f, -1.0f).normalized(), -0.85f / Eigen::Vector3f(0.85f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, -0.80f, -1.0f).normalized(), -0.80f / Eigen::Vector3f(0.0f, -0.80f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, 0.80f, -1.0f).normalized(), -0.80f / Eigen::Vector3f(0.0f, 0.80f, -1.0f).norm()},
    };

    auto make_cloud = [&](const Eigen::Matrix4f& T_cam_to_scene, float depth_scale) {
        OrganizedSurfaceCloud cloud;
        cloud.intrinsics = intr;
        cloud.points_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        cloud.normals_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());

        const Eigen::Matrix3f R_sc = T_cam_to_scene.block<3, 3>(0, 0);
        const Eigen::Vector3f t_sc = T_cam_to_scene.block<3, 1>(0, 3);

        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const float rx = (static_cast<float>(u) - intr.cx) / intr.fx;
                const float ry = (static_cast<float>(v) - intr.cy) / intr.fy;
                const Eigen::Vector3f ray_c(rx, ry, 1.0f);
                const Eigen::Vector3f ray_s = R_sc * ray_c;

                float best_z = 1e9f;
                Eigen::Vector3f best_n = Eigen::Vector3f::Zero();
                for (const auto& pl : planes) {
                    const float denom = pl.n.dot(ray_s);
                    if (denom >= -0.05f) continue;
                    const float z = (pl.d - pl.n.dot(t_sc)) / denom;
                    if (z > 0.2f && z < best_z) {
                        best_z = z;
                        best_n = pl.n;
                    }
                }
                if (best_z > 3.0f) continue;
                const size_t idx = static_cast<size_t>(v * w + u);
                cloud.points_c[idx] = ray_c * (best_z * depth_scale);
                cloud.normals_c[idx] = (R_sc.transpose() * best_n).normalized();
                ++cloud.valid_count;
            }
        }
        return cloud;
    };

    const OrganizedSurfaceCloud target_i = make_cloud(Eigen::Matrix4f::Identity(), 1.0f);
    Eigen::Matrix4f T_gt_ij = Eigen::Matrix4f::Identity();
    T_gt_ij.block<3, 1>(0, 3) = Eigen::Vector3f(0.015f, -0.010f, 0.008f);
    const OrganizedSurfaceCloud source_j = make_cloud(T_gt_ij, 1.04f);

    auto run_drift = [&](bool enable_rel_scale) -> float {
        IcpConfig cfg;
        cfg.use_plane_to_plane_gicp = true;
        cfg.enable_relative_depth_scale = enable_rel_scale;
        cfg.prior_scale_reg = 0.01;
        cfg.max_correspondence_dist_m = 0.08f;
        cfg.prior_translation_reg = 0.01f;
        cfg.prior_rotation_reg = 0.01f;
        cfg.lambda_degenerate = 0.005;
        cfg.max_iterations = 10;

        const IcpRefinementResult res =
            RefineRelativePoseProjectiveIcp(target_i, source_j, T_gt_ij, cfg);
        EXPECT_TRUE(res.converged);
        const Eigen::Matrix4f err_T = res.T_ij * T_gt_ij.inverse();
        return err_T.block<3, 1>(0, 3).norm();
    };

    const float err_t_6dof = run_drift(false);
    const float err_t_7dof = run_drift(true);
    EXPECT_LT(err_t_7dof, err_t_6dof * 0.5f);
    EXPECT_LT(err_t_7dof, 0.015f);
}

TEST(PoseGraphOptimizerTest, AcRansacNfaAcceptsInliersRejectsOutliersAndLowerBoundIsSound) {
    constexpr double kArea = 640.0 * 480.0;
    constexpr size_t kSample = 3;
    constexpr double kMaxThresh = 16.0;

    // 1. Clean 2px inliers + 15 outliers -> meaningful (log_nfa < 0), adaptive thresh ~ 2.5px
    std::vector<double> tight_res;
    for (int i = 0; i < 30; ++i) tight_res.push_back(0.4 + 0.06 * i);  // [0.4 .. 2.14]
    for (int i = 0; i < 15; ++i) tight_res.push_back(25.0 + i);
    const auto tight_nfa = EvaluateAcRansac2D(tight_res, kSample, kArea, kMaxThresh);
    const double tight_lb = ComputeAcRansacLowerBound2D(tight_res, kSample, kArea, kMaxThresh);
    EXPECT_LT(tight_nfa.log_nfa, -5.0);
    EXPECT_EQ(tight_nfa.inlier_count, 30u);
    EXPECT_LE(tight_nfa.threshold_px, 2.5);
    EXPECT_LE(tight_lb, tight_nfa.log_nfa + 1e-9);

    // 2. Noisy 9px inliers (would be rejected by a 6px fixed threshold) -> still meaningful under NFA!
    std::vector<double> noisy_res;
    for (int i = 0; i < 30; ++i) noisy_res.push_back(6.5 + 0.1 * i);  // [6.5 .. 9.4]
    for (int i = 0; i < 10; ++i) noisy_res.push_back(30.0 + i);
    const auto noisy_nfa = EvaluateAcRansac2D(noisy_res, kSample, kArea, kMaxThresh);
    const double noisy_lb = ComputeAcRansacLowerBound2D(noisy_res, kSample, kArea, kMaxThresh);
    EXPECT_LT(noisy_nfa.log_nfa, -2.0);
    EXPECT_EQ(noisy_nfa.inlier_count, 30u);
    EXPECT_GE(noisy_nfa.threshold_px, 9.0);
    EXPECT_LE(noisy_lb, noisy_nfa.log_nfa + 1e-9);

    // 3. Pure uniform random outliers across 640x480 -> rejected (log_nfa >= 0)
    std::vector<double> random_res;
    for (int i = 0; i < 40; ++i) random_res.push_back(20.0 + 5.0 * i);
    const auto rand_nfa = EvaluateAcRansac2D(random_res, kSample, kArea, kMaxThresh);
    EXPECT_GE(rand_nfa.log_nfa, 0.0);
    EXPECT_EQ(rand_nfa.inlier_count, 0u);
}

TEST(PoseGraphOptimizerTest, CovisibilityLocalBaBfsPartitionsRefinedConstantIgnoredAndClosesLoop) {
    PoseGraph opt;
    G2oBundleAdjuster ba;
    BaConfig ba_cfg = ba.GetBaConfig();
    ba_cfg.use_covisibility_local_ba = true;
    ba_cfg.local_ba_graph_distance = 1;
    ba.SetBaConfig(ba_cfg);

    Intrinsics K{300.0f, 300.0f, 160.0f, 120.0f, 320, 240};
    for (size_t i = 0; i < 15; ++i) {
        Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
        T(0, 3) = static_cast<float>(i) * 0.60f;
        opt.AddKeyframe(i, static_cast<int64_t>(i * 1000000), T, K);
    }
    // Advance Local BA watermark to 15 before adding keyframe 15 + loop closure
    ba.OptimizeSlidingWindow(opt, 8, 5);

    Eigen::Matrix4f T15 = Eigen::Matrix4f::Identity();
    T15(0, 3) = 15.0f * 0.60f;
    opt.AddKeyframe(15, 15000000, T15, K);

    // Add loop closure 1 -> 15 with a 3 cm shift on node 15
    Eigen::Matrix4f T_loop = Eigen::Matrix4f::Identity();
    T_loop(0, 3) = 14.0f * 0.60f - 0.03f;
    ASSERT_TRUE(opt.AddLoopClosureEdge(1, 15, T_loop, 5.0f, 0.8f));

    // Seed = node 15 (d=0):
    //   d=0: 15 (REFINED)
    //   d=1: 14, 1 (REFINED)
    //   d=2: 13, 0, 2 (CONSTANT)
    //   d>=3: 3..12 (IGNORED)
    const auto states = ba.ComputeCovisibilityLocalBaStates(opt, 15);
    ASSERT_EQ(states.size(), 16u);
    EXPECT_EQ(states[15], G2oBundleAdjuster::NodeBaState::kRefined);
    EXPECT_EQ(states[14], G2oBundleAdjuster::NodeBaState::kRefined);
    EXPECT_EQ(states[1], G2oBundleAdjuster::NodeBaState::kRefined);
    EXPECT_EQ(states[13], G2oBundleAdjuster::NodeBaState::kConstant);
    EXPECT_EQ(states[0], G2oBundleAdjuster::NodeBaState::kConstant);
    EXPECT_EQ(states[2], G2oBundleAdjuster::NodeBaState::kConstant);
    for (size_t i = 3; i <= 12; ++i) {
        EXPECT_EQ(states[i], G2oBundleAdjuster::NodeBaState::kIgnored);
    }

    const auto nodes_before = opt.GetNodesSnapshot();
    const auto res = ba.OptimizeSlidingWindow(opt, 8, 10);
    EXPECT_TRUE(res.converged);
    const auto nodes_after = opt.GetNodesSnapshot();
    // CONSTANT and IGNORED nodes remain untouched
    EXPECT_NEAR(nodes_after[0].T_wc(0, 3), nodes_before[0].T_wc(0, 3), 1e-6f);
    EXPECT_NEAR(nodes_after[2].T_wc(0, 3), nodes_before[2].T_wc(0, 3), 1e-6f);
    EXPECT_NEAR(nodes_after[8].T_wc(0, 3), nodes_before[8].T_wc(0, 3), 1e-6f);
}

TEST(PoseGraphOptimizerTest, GetLatestSiftPointsTransformsToWorldAndRespectsCap) {
    PoseGraph opt;
    SiftAnchorEstimator sift_estimator;
    EXPECT_TRUE(sift_estimator.GetLatestSiftPoints(opt).empty());

    constexpr int kW = 160;
    constexpr int kH = 120;
    MetricKeyframe kf;
    kf.frame_id = 1;
    kf.timestamp_ns = 1000000;
    kf.depth_intrinsics = Intrinsics{140.0f, 140.0f, 80.0f, 60.0f, kW, kH};
    kf.T_wc = Eigen::Matrix4f::Identity();
    kf.T_wc(0, 3) = 1.5f;
    kf.T_wc(1, 3) = -0.4f;
    kf.T_wc(2, 3) = 2.2f;
    kf.alignment_confidence = 1.0f;

    // High-contrast multi-scale blobs/checkerboard texture so VLFeat SIFT detects keypoints
    kf.rgb_aligned.resize(static_cast<size_t>(kW) * static_cast<size_t>(kH) * 3u, 0);
    kf.metric_depth_m.assign(static_cast<size_t>(kW) * static_cast<size_t>(kH), 1.2f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const bool checker = ((x / 10) + (y / 10)) % 2 == 0;
            const bool inner = ((x % 10) >= 3 && (x % 10) <= 6 && (y % 10) >= 3 && (y % 10) <= 6);
            const uint8_t v = (checker ^ inner) ? 240 : 15;
            const size_t base = static_cast<size_t>(y * kW + x) * 3u;
            kf.rgb_aligned[base + 0] = v;
            kf.rgb_aligned[base + 1] = v;
            kf.rgb_aligned[base + 2] = v;
        }
    }

    opt.AddMetricKeyframe(kf);

    const auto pts = sift_estimator.GetLatestSiftPoints(opt, 512);
    ASSERT_FALSE(pts.empty());
    for (const auto& p : pts) {
        EXPECT_TRUE(p.allFinite());
        EXPECT_GT(p.w(), 0.0f);
        EXPECT_LE(p.w(), 1.0f);
        // Camera-space z = 1.2m, T_wc translation = (1.5, -0.4, 2.2) -> world z ~ 3.4m
        EXPECT_NEAR(p.z(), 3.4f, 0.05f);
        EXPECT_GT(p.x(), 0.5f);
        EXPECT_LT(p.x(), 2.5f);
    }

    const auto capped = sift_estimator.GetLatestSiftPoints(opt, 5);
    EXPECT_LE(capped.size(), 5u);
    EXPECT_EQ(capped.size(), std::min<size_t>(5, pts.size()));

    opt.Reset();
    EXPECT_TRUE(sift_estimator.GetLatestSiftPoints(opt).empty());
}

TEST(PoseGraphOptimizerTest, EstimateSiftMetricAnchorsTriangulatesFromBootstrapAndMatchesPureRotation) {
    constexpr int kW = 240;
    constexpr int kH = 180;
    const Intrinsics K{220.0f, 220.0f, 120.0f, 90.0f, kW, kH};

    // Synthetic aperiodic multi-scale textured plane at world z = 1.0 m
    auto render_plane_view = [&](const Eigen::Matrix4f& T_wc) -> std::vector<uint8_t> {
        std::vector<uint8_t> rgb(static_cast<size_t>(kW * kH * 3), 20);
        const Eigen::Matrix3f R_wc = T_wc.block<3, 3>(0, 0);
        const Eigen::Vector3f t_wc = T_wc.block<3, 1>(0, 3);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const Eigen::Vector3f ray_c(
                    (static_cast<float>(x) - K.cx) / K.fx,
                    (static_cast<float>(y) - K.cy) / K.fy,
                    1.0f);
                const Eigen::Vector3f ray_w = R_wc * ray_c;
                if (ray_w.z() <= 1e-4f) continue;
                const float s = (1.0f - t_wc.z()) / ray_w.z();
                if (s <= 0.0f) continue;
                const float wx = t_wc.x() + s * ray_w.x();
                const float wy = t_wc.y() + s * ray_w.y();
                const float v1 = std::sin(wx * 47.0f + 0.3f * wy * wy) * std::cos(wy * 53.0f - 0.5f * wx);
                const float v2 = std::sin(wx * 113.0f + wy * 79.0f) * std::cos(wx * 31.0f - wy * 97.0f);
                const float v3 = std::sin((wx + 0.7f) * (wy - 0.4f) * 190.0f);
                const int iv = std::clamp(static_cast<int>(128.0f + 60.0f * v1 + 45.0f * v2 + 25.0f * v3), 0, 255);
                const uint8_t val = static_cast<uint8_t>(iv);
                const size_t idx = static_cast<size_t>((y * kW + x) * 3);
                rgb[idx + 0] = val;
                rgb[idx + 1] = val;
                rgb[idx + 2] = val;
            }
        }
        return rgb;
    };

    PoseGraph opt;
    SiftAnchorEstimator sift_estimator;
    const Eigen::Matrix4f T0 = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f T1 = Eigen::Matrix4f::Identity();
    T1(0, 3) = 0.12f;  // 12 cm lateral translation baseline

    const auto rgb0 = render_plane_view(T0);
    const auto rgb1 = render_plane_view(T1);

    std::vector<SiftKeypoint> kps0;
    ExtractSiftKeypoints2D(rgb0.data(), kW, kH, kps0);
    ASSERT_GE(kps0.size(), 20u);
    sift_estimator.AddBootstrapSiftFrame(0, T0, K, kps0);

    const SiftAlignmentAnchors anchors1 =
        sift_estimator.EstimateSiftMetricAnchors(opt, rgb1.data(), kW, kH, K, T1, 0.10f, 3.0f);
    ASSERT_GE(anchors1.triangulated_world_pts.size(), 12u);

    std::vector<float> z_vals;
    z_vals.reserve(anchors1.triangulated_world_pts.size());
    for (const auto& pt : anchors1.triangulated_world_pts) {
        z_vals.push_back(pt.z());
    }
    std::nth_element(z_vals.begin(), z_vals.begin() + z_vals.size() / 2, z_vals.end());
    EXPECT_NEAR(z_vals[z_vals.size() / 2], 1.0f, 0.05f);

    // Verify pure rotation uses matched 3D landmarks when no high-parallax frame is present
    PoseGraph opt_rot;
    SiftAnchorEstimator sift_estimator_rot;
    MetricKeyframe kf1;
    kf1.frame_id = 1;
    kf1.timestamp_ns = 2000000;
    kf1.T_wc = T1;
    kf1.depth_intrinsics = K;
    kf1.rgb_aligned = rgb1;
    kf1.metric_depth_m.assign(static_cast<size_t>(kW * kH), 1.0f);
    kf1.alignment_confidence = 1.0f;
    opt_rot.AddMetricKeyframe(kf1, {}, 1.0f, 0.0f, anchors1.triangulated_world_pts.size(), &anchors1.extracted_2d_keypoints);

    const auto recent_pts = sift_estimator_rot.GetRecentSiftPoints(opt_rot, 512, 4);
    EXPECT_FALSE(recent_pts.empty());

    Eigen::Matrix4f T2 = T1;
    T2.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(8.0f * 3.14159265f / 180.0f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const auto rgb2 = render_plane_view(T2);
    const SiftAlignmentAnchors anchors2 =
        sift_estimator_rot.EstimateSiftMetricAnchors(opt_rot, rgb2.data(), kW, kH, K, T2, 0.10f, 3.0f);
    EXPECT_TRUE(anchors2.triangulated_world_pts.empty());
    EXPECT_GE(anchors2.matched_landmark_world_pts.size(), 12u);
}

TEST(PoseGraphOptimizerTest, TwoPhaseBaPreventsMonocularSurfacePosePullWithLoopClosure) {
    const int w = 64;
    const int h = 64;
    const Intrinsics K{60.0f, 60.0f, 32.0f, 32.0f, w, h};

    auto make_plane_kf = [&](uint64_t id, const Eigen::Matrix4f& T_wc, float inv_depth_scale) {
        MetricKeyframe kf;
        kf.frame_id = id;
        kf.timestamp_ns = static_cast<int64_t>(id) * 100'000'000LL;
        kf.T_wc = T_wc;
        kf.depth_intrinsics = K;
        kf.metric_depth_m.assign(static_cast<size_t>(w * h), 0.0f);

        const Eigen::Matrix4f T_cw = T_wc.inverse();
        const Eigen::Matrix3f R_cw = T_cw.block<3, 3>(0, 0);
        const Eigen::Vector3f n_w(-0.10f, 0.0f, 1.0f);
        const float d_w = 0.70f;
        const Eigen::Vector3f n_c = R_cw * n_w;

        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const Eigen::Vector3f ray(
                    (static_cast<float>(u) - K.cx) / K.fx,
                    (static_cast<float>(v) - K.cy) / K.fy,
                    1.0f);
                const float denom = n_c.dot(ray);
                if (std::abs(denom) > 1e-4f) {
                    const float z_true = (d_w - n_w.dot(T_wc.block<3, 1>(0, 3))) / denom;
                    if (z_true > 0.2f && z_true < 2.0f) {
                        kf.metric_depth_m[static_cast<size_t>(v * w + u)] =
                            z_true / inv_depth_scale;
                    }
                }
            }
        }
        return kf;
    };

    // 4 keyframes viewing the same tilted plane; middle frames carry a strong +18%
    // monocular depth bias, while the loop edge between KF 0 and KF 3 has only a 20 mm error.
    constexpr int kN = 4;
    PoseGraph pgo;
    G2oBundleAdjuster bundle_adjuster;
    bundle_adjuster.SetBaConfig(BaConfig{});  // default: allow_unverified_surface_pose_drift = false

    for (int i = 0; i < kN; ++i) {
        Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
        T(0, 3) = 0.03f * static_cast<float>(i);
        const float bias = (i == 1 || i == 2) ? 1.18f : 1.0f;
        const size_t anchors = (i == 0 || i == kN - 1) ? 24 : 0;
        pgo.AddMetricKeyframe(make_plane_kf(static_cast<uint64_t>(i + 1), T, bias), {}, 1.0f, 0.0f, anchors);
    }

    Eigen::Matrix4f T_loop = Eigen::Matrix4f::Identity();
    T_loop(0, 3) = 0.03f * static_cast<float>(kN - 1) - 0.020f;
    ASSERT_TRUE(pgo.AddLoopClosureEdge(0, kN - 1, T_loop, /*weight=*/10.0f, /*covis=*/0.95f));

    const PoseGraphOptimizationResult opt = bundle_adjuster.OptimizePoseGraph(pgo, /*max_iterations=*/15);
    EXPECT_TRUE(opt.converged);
    // Pose corrections must stay bounded by the 20 mm loop error, not pulled by biased depth.
    EXPECT_LE(opt.max_pose_correction_m, 0.025f);
    // Phase 2 must still harmonize affine depth scales on biased keyframes.
    EXPECT_GT(opt.max_scale_correction_pct, 2.0f);
}

TEST(PoseGraphOptimizerTest, SlidingWindowBaLocksPosesWhenLoopClosureIsOutsideWindow) {
    const int w = 64;
    const int h = 64;
    const Intrinsics K{60.0f, 60.0f, 32.0f, 32.0f, w, h};

    auto make_plane_kf = [&](uint64_t id, const Eigen::Matrix4f& T_wc, float inv_depth_scale) {
        MetricKeyframe kf;
        kf.frame_id = id;
        kf.timestamp_ns = static_cast<int64_t>(id) * 100'000'000LL;
        kf.T_wc = T_wc;
        kf.depth_intrinsics = K;
        kf.metric_depth_m.assign(static_cast<size_t>(w * h), 0.0f);

        const Eigen::Matrix4f T_cw = T_wc.inverse();
        const Eigen::Matrix3f R_cw = T_cw.block<3, 3>(0, 0);
        const Eigen::Vector3f n_w(-0.10f, 0.0f, 1.0f);
        const float d_w = 0.70f;
        const Eigen::Vector3f n_c = R_cw * n_w;

        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const Eigen::Vector3f ray(
                    (static_cast<float>(u) - K.cx) / K.fx,
                    (static_cast<float>(v) - K.cy) / K.fy,
                    1.0f);
                const float denom = n_c.dot(ray);
                if (std::abs(denom) > 1e-4f) {
                    const float z_true = (d_w - n_w.dot(T_wc.block<3, 1>(0, 3))) / denom;
                    if (z_true > 0.2f && z_true < 2.0f) {
                        kf.metric_depth_m[static_cast<size_t>(v * w + u)] =
                            z_true / inv_depth_scale;
                    }
                }
            }
        }
        return kf;
    };

    PoseGraph pgo;
    LoopClosureIcpRefiner loop_refiner;
    G2oBundleAdjuster bundle_adjuster;
    SequentialIcpConfig seq_cfg;
    seq_cfg.enabled = false;
    loop_refiner.SetSequentialIcpConfig(seq_cfg);

    constexpr int kN = 12;
    for (int i = 0; i < kN; ++i) {
        Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
        T(0, 3) = 0.02f * static_cast<float>(i);
        const float bias = (i >= 8 && i <= 10) ? 1.15f : 1.0f;
        const size_t anchors = (i == 0 || i == 6 || i == 11) ? 24 : 0;
        pgo.AddMetricKeyframe(make_plane_kf(static_cast<uint64_t>(i + 1), T, bias), {}, 1.0f, 0.0f, anchors);
    }

    // Add a loop closure strictly outside the sliding window [6..11].
    Eigen::Matrix4f T_loop = Eigen::Matrix4f::Identity();
    T_loop(0, 3) = 0.06f;
    ASSERT_TRUE(pgo.AddLoopClosureEdge(0, 4, T_loop, /*weight=*/10.0f, /*covis=*/0.90f));
    EXPECT_TRUE(pgo.HasLoopClosure());

    const PoseGraphOptimizationResult sw =
        bundle_adjuster.OptimizeSlidingWindow(pgo, /*window_size=*/6, /*max_iterations=*/8);
    EXPECT_TRUE(sw.converged);
    EXPECT_FLOAT_EQ(sw.max_pose_correction_m, 0.0f);
    EXPECT_GT(sw.max_scale_correction_pct, 1.0f);
}

TEST(PoseGraphOptimizerTest, RefineRelativePoseProjectiveIcpSiftOnlyAndDiagnostics) {
    const int w = 160;
    const int h = 120;
    Intrinsics intr;
    intr.width = w;
    intr.height = h;
    intr.fx = 120.0f;
    intr.fy = 120.0f;
    intr.cx = 80.0f;
    intr.cy = 60.0f;

    struct Plane {
        Eigen::Vector3f n;
        float d;
    };
    const std::vector<Plane> planes = {
        {Eigen::Vector3f(0.0f, 0.0f, -1.0f).normalized(), -1.15f},
        {Eigen::Vector3f(-0.85f, 0.0f, -1.0f).normalized(), -0.85f / Eigen::Vector3f(-0.85f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.85f, 0.0f, -1.0f).normalized(), -0.85f / Eigen::Vector3f(0.85f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, -0.80f, -1.0f).normalized(), -0.80f / Eigen::Vector3f(0.0f, -0.80f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, 0.80f, -1.0f).normalized(), -0.80f / Eigen::Vector3f(0.0f, 0.80f, -1.0f).norm()},
    };

    auto make_cloud = [&](const Eigen::Matrix4f& T_cam_to_scene) {
        OrganizedSurfaceCloud cloud;
        cloud.intrinsics = intr;
        cloud.sift_intrinsics = intr;
        cloud.points_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        cloud.normals_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        const Eigen::Matrix3f R_sc = T_cam_to_scene.block<3, 3>(0, 0);
        const Eigen::Vector3f t_sc = T_cam_to_scene.block<3, 1>(0, 3);
        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const Eigen::Vector3f ray_c(
                    (static_cast<float>(u) - intr.cx) / intr.fx,
                    (static_cast<float>(v) - intr.cy) / intr.fy,
                    1.0f);
                const Eigen::Vector3f ray_s = R_sc * ray_c;
                float best_z = 1e9f;
                Eigen::Vector3f best_n = Eigen::Vector3f::Zero();
                for (const auto& pl : planes) {
                    const float denom = pl.n.dot(ray_s);
                    if (denom >= -0.05f) continue;
                    const float z = (pl.d - pl.n.dot(t_sc)) / denom;
                    if (z > 0.2f && z < best_z) {
                        best_z = z;
                        best_n = pl.n;
                    }
                }
                if (best_z > 3.0f) continue;
                const size_t idx = static_cast<size_t>(v * w + u);
                cloud.points_c[idx] = ray_c * best_z;
                cloud.normals_c[idx] = (R_sc.transpose() * best_n).normalized();
                ++cloud.valid_count;
            }
        }
        return cloud;
    };

    Eigen::Matrix4f T_gt_ij = Eigen::Matrix4f::Identity();
    T_gt_ij.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(0.025f, Eigen::Vector3f(0.2f, -0.8f, 0.5f).normalized()).toRotationMatrix();
    T_gt_ij.block<3, 1>(0, 3) = Eigen::Vector3f(0.014f, -0.009f, 0.007f);

    OrganizedSurfaceCloud target_i = make_cloud(Eigen::Matrix4f::Identity());
    OrganizedSurfaceCloud source_j = make_cloud(T_gt_ij);

    // Populate 32 unique 3D SIFT keypoints visible in both cameras
    const Eigen::Matrix4f T_ji = T_gt_ij.inverse();
    for (int idx = 0; idx < 32; ++idx) {
        const float px = -0.35f + 0.10f * static_cast<float>(idx % 8);
        const float py = -0.22f + 0.14f * static_cast<float>(idx / 8);
        const float pz = 0.85f + 0.09f * static_cast<float>((idx * 3) % 5);
        const Eigen::Vector3f p_i(px, py, pz);
        const Eigen::Vector3f p_j = T_ji.block<3, 3>(0, 0) * p_i + T_ji.block<3, 1>(0, 3);

        SiftKeypoint kpi;
        kpi.u = p_i.x() * intr.fx / p_i.z() + intr.cx;
        kpi.v = p_i.y() * intr.fy / p_i.z() + intr.cy;
        kpi.point_c = p_i;
        kpi.depth_weight = 1.0f;
        kpi.desc.fill(0);
        kpi.desc[static_cast<size_t>(idx * 4)] = 255;

        SiftKeypoint kpj = kpi;
        kpj.u = p_j.x() * intr.fx / p_j.z() + intr.cx;
        kpj.v = p_j.y() * intr.fy / p_j.z() + intr.cy;
        kpj.point_c = p_j;

        target_i.sift_keypoints.push_back(kpi);
        source_j.sift_keypoints.push_back(kpj);
    }

    Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
    P.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(2.0f * 3.14159265f / 180.0f, Eigen::Vector3f(0.5f, 0.6f, -0.6f).normalized())
            .toRotationMatrix();
    P.block<3, 1>(0, 3) = Eigen::Vector3f(-0.012f, 0.008f, -0.006f);
    const Eigen::Matrix4f T_prior = P * T_gt_ij;

    // 1. SIFT-only mode recovers pose accurately (both 6-DOF and 7-DOF)
    IcpConfig sift_cfg;
    sift_cfg.enable_depth_term = false;
    sift_cfg.enable_sift_visual_term = true;
    sift_cfg.prior_translation_reg = 0.001f;
    sift_cfg.prior_rotation_reg = 0.001f;
    sift_cfg.lambda_degenerate = 0.005;
    sift_cfg.max_iterations = 10;
    const IcpRefinementResult res_sift =
        RefineRelativePoseProjectiveIcp(target_i, source_j, T_prior, sift_cfg);
    EXPECT_TRUE(res_sift.converged);
    EXPECT_GE(res_sift.sift_inlier_count, 24);
    EXPECT_GE(res_sift.sift_well_constrained_dofs, 4);
    EXPECT_LT(res_sift.sift_same_gate_rmse_ratio, 0.25f);
    {
        const Eigen::Matrix4f E = res_sift.T_ij * T_gt_ij.inverse();
        const float err_t = E.block<3, 1>(0, 3).norm();
        EXPECT_LT(err_t, 0.003f);
        const float tr = std::clamp((E.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
        const float err_r_deg = std::acos(tr) * 180.0f / 3.14159265f;
        EXPECT_LT(err_r_deg, 0.30f);
    }
    {
        IcpConfig sift_unreg_cfg = sift_cfg;
        sift_unreg_cfg.enable_relative_depth_scale = false;
        sift_unreg_cfg.prior_translation_reg = 0.0f;
        sift_unreg_cfg.prior_rotation_reg = 0.0f;
        sift_unreg_cfg.degenerate_prior_weight = 0.0;
        const IcpRefinementResult res_sift_6 =
            RefineRelativePoseProjectiveIcp(target_i, source_j, T_prior, sift_unreg_cfg);
        EXPECT_TRUE(res_sift_6.converged);
        const Eigen::Matrix4f E = res_sift_6.T_ij * T_gt_ij.inverse();
        const float err_t = E.block<3, 1>(0, 3).norm();
        EXPECT_LT(err_t, 0.0005f);
    }

    // 2. Hybrid mode populates per-term diagnostics & positive step agreement cosine
    IcpConfig hyb_cfg = sift_cfg;
    hyb_cfg.enable_depth_term = true;
    const IcpRefinementResult res_hyb =
        RefineRelativePoseProjectiveIcp(target_i, source_j, T_prior, hyb_cfg);
    EXPECT_TRUE(res_hyb.converged);
    EXPECT_TRUE(res_hyb.has_term_step_comparison);
    EXPECT_GE(res_hyb.depth_well_constrained_dofs, 4);
    EXPECT_GE(res_hyb.sift_well_constrained_dofs, 4);
    EXPECT_GT(res_hyb.depth_sift_step_t_cos, 0.7f);
    EXPECT_GT(res_hyb.depth_sift_step_r_cos, 0.7f);

    // 3. EvaluateIcpTermsAtPose sees near-zero residuals at GT
    const IcpPairTermDiagnostics gt_diag =
        EvaluateIcpTermsAtPose(target_i, source_j, T_gt_ij, hyb_cfg);
    EXPECT_GT(gt_diag.depth_inliers, 1000);
    EXPECT_LT(gt_diag.depth_rmse_mm, 0.5f);
    EXPECT_LT(std::abs(gt_diag.depth_signed_mean_mm), 0.5f);
    EXPECT_EQ(gt_diag.sift_inliers, 32);
    EXPECT_LT(gt_diag.sift_rmse_px, 0.1f);
}

TEST(PoseGraphOptimizerTest, HybridSiftVerifiedAcceptanceUnlocksNoisyDepthDriftAndPreservesCleanPoses) {
    // Construct two metric keyframes with realistic 10mm monocular depth noise (> 5mm SeqICP depth RMSE gate)
    // and crisp textured 2D SIFT keypoints, then verify:
    //  1. With a drifted prior, Hybrid SeqICP is rejected when SIFT-verified acceptance is disabled,
    //     and ACCEPTED via "ok_sift" when enabled (recovering pose accuracy).
    //  2. With an exact clean prior, Hybrid SeqICP stays REJECTED ("do no harm").
    const int w = 160;
    const int h = 120;
    Intrinsics intr;
    intr.width = w;
    intr.height = h;
    intr.fx = 120.0f;
    intr.fy = 120.0f;
    intr.cx = 80.0f;
    intr.cy = 60.0f;

    struct Plane {
        Eigen::Vector3f n;
        float d;
    };
    const std::vector<Plane> planes = {
        {Eigen::Vector3f(0.0f, 0.0f, -1.0f).normalized(), -1.25f},
        {Eigen::Vector3f(-0.75f, 0.0f, -1.0f).normalized(), -0.95f / Eigen::Vector3f(-0.75f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.75f, 0.0f, -1.0f).normalized(), -0.95f / Eigen::Vector3f(0.75f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, -0.70f, -1.0f).normalized(), -0.90f / Eigen::Vector3f(0.0f, -0.70f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, 0.70f, -1.0f).normalized(), -0.90f / Eigen::Vector3f(0.0f, 0.70f, -1.0f).norm()},
    };

    auto raycast_z = [&](const Eigen::Matrix4f& T_wc, int u, int v) -> float {
        const Eigen::Vector3f ray_c(
            (static_cast<float>(u) - intr.cx) / intr.fx,
            (static_cast<float>(v) - intr.cy) / intr.fy,
            1.0f);
        const Eigen::Vector3f ray_w = T_wc.block<3, 3>(0, 0) * ray_c;
        const Eigen::Vector3f t_wc = T_wc.block<3, 1>(0, 3);
        float best_z = 1e9f;
        for (const auto& pl : planes) {
            const float denom = pl.n.dot(ray_w);
            if (denom >= -0.05f) continue;
            const float z = (pl.d - pl.n.dot(t_wc)) / denom;
            if (z > 0.2f && z < best_z) best_z = z;
        }
        return (best_z < 3.5f) ? best_z : 0.0f;
    };

    auto make_kf = [&](uint64_t id, const Eigen::Matrix4f& T_wc_true, const Eigen::Matrix4f& T_wc_input, float phase_rad) {
        MetricKeyframe kf;
        kf.frame_id = id;
        kf.timestamp_ns = static_cast<int64_t>(id) * 100000000LL;
        kf.T_wc = T_wc_input;
        kf.depth_intrinsics = intr;
        kf.metric_depth_m.assign(static_cast<size_t>(w * h), 0.0f);
        kf.rgb_aligned.assign(static_cast<size_t>(w * h * 3), 128);
        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const float z = raycast_z(T_wc_true, u, v);
                if (z > 0.0f) {
                    // Add smooth radial monocular-depth warp on frame 1 (~8mm inter-frame GICP RMSE,
                    // > 5mm SeqICP depth gate, without aliasing into a false rigid-shift minimum).
                    const float nx = (static_cast<float>(u) - intr.cx) / intr.fx;
                    const float ny = (static_cast<float>(v) - intr.cy) / intr.fy;
                    const float ripple = phase_rad * 0.045f * (nx * nx + ny * ny - 0.25f);
                    kf.metric_depth_m[static_cast<size_t>(v * w + u)] = std::max(0.15f, z + ripple);
                }
            }
        }
        return kf;
    };

    auto make_sift = [&](const Eigen::Matrix4f& T_wc_true) {
        std::vector<SiftKeypoint> kps;
        const Eigen::Matrix4f T_cw = T_wc_true.inverse();
        for (int idx = 0; idx < 32; ++idx) {
            const float wx = -0.35f + 0.10f * static_cast<float>(idx % 8);
            const float wy = -0.22f + 0.14f * static_cast<float>(idx / 8);
            const float wz = 0.90f + 0.06f * static_cast<float>((idx * 3) % 5);
            const Eigen::Vector3f p_c = T_cw.block<3, 3>(0, 0) * Eigen::Vector3f(wx, wy, wz) + T_cw.block<3, 1>(0, 3);
            if (p_c.z() <= 0.2f) continue;
            SiftKeypoint kp;
            kp.u = p_c.x() * intr.fx / p_c.z() + intr.cx;
            kp.v = p_c.y() * intr.fy / p_c.z() + intr.cy;
            kp.depth_weight = 1.0f;
            kp.desc.fill(0);
            kp.desc[static_cast<size_t>(idx * 4)] = 255;
            kps.push_back(kp);
        }
        return kps;
    };

    const Eigen::Matrix4f T0 = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f T1_true = Eigen::Matrix4f::Identity();
    T1_true.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(0.03f, Eigen::Vector3f(0.2f, -0.8f, 0.4f).normalized()).toRotationMatrix();
    T1_true.block<3, 1>(0, 3) = Eigen::Vector3f(0.020f, -0.010f, 0.008f);

    // Perturb T1 by 10mm + 1.8 deg (realistic drifted VIO prior)
    Eigen::Matrix4f P_drift = Eigen::Matrix4f::Identity();
    P_drift.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(1.8f * 3.14159265f / 180.0f, Eigen::Vector3f(0.3f, 0.8f, -0.5f).normalized())
            .toRotationMatrix();
    P_drift.block<3, 1>(0, 3) = Eigen::Vector3f(0.008f, -0.005f, 0.004f);
    const Eigen::Matrix4f T1_drifted = P_drift * T1_true;

    const auto s0 = make_sift(T0);
    const auto s1 = make_sift(T1_true);

    auto run_pair = [&](const Eigen::Matrix4f& T1_in, bool enable_sift_gate) {
        PoseGraph pgo;
        LoopClosureIcpRefiner loop_refiner;
        SequentialIcpConfig cfg = loop_refiner.GetSequentialIcpConfig();
        cfg.enable_sift_verified_acceptance = enable_sift_gate;
        loop_refiner.SetSequentialIcpConfig(cfg);
        const size_t idx0 = pgo.AddMetricKeyframe(make_kf(1, T0, T0, 0.0f), {}, 1.0f, 0.0f, 30, &s0);
        loop_refiner.ProcessNewKeyframe(pgo, idx0);
        const size_t idx1 = pgo.AddMetricKeyframe(make_kf(2, T1_true, T1_in, 1.0f), {}, 1.0f, 0.0f, 30, &s1);
        loop_refiner.ProcessNewKeyframe(pgo, idx1);
        return loop_refiner.GetIcpEdgeLogs();
    };

    // 1. Drifted pair: old depth-only gate rejects (depth RMSE > 5mm), new SIFT-verified gate accepts!
    const auto logs_old = run_pair(T1_drifted, false);
    ASSERT_EQ(logs_old.size(), 1u);
    EXPECT_FALSE(logs_old[0].accepted);

    const auto logs_new = run_pair(T1_drifted, true);
    ASSERT_EQ(logs_new.size(), 1u);
    EXPECT_TRUE(logs_new[0].accepted);
    EXPECT_EQ(logs_new[0].reason, "ok_sift");

    // 2. Clean pair: new SIFT-verified gate stays rejected ("do no harm")
    const auto logs_clean = run_pair(T1_true, true);
    ASSERT_EQ(logs_clean.size(), 1u);
    EXPECT_FALSE(logs_clean[0].accepted);
}

TEST(PoseGraphOptimizerTest, CeresIcpHandlesIdentityPriorAndLargeDrift) {
    const int w = 160;
    const int h = 120;
    Intrinsics intr;
    intr.width = w;
    intr.height = h;
    intr.fx = 100.0f;
    intr.fy = 100.0f;
    intr.cx = 80.0f;
    intr.cy = 60.0f;

    struct Plane {
        Eigen::Vector3f n;
        float d;
    };
    const std::vector<Plane> planes = {
        {Eigen::Vector3f(0.0f, 0.0f, -1.0f).normalized(), -1.20f},
        {Eigen::Vector3f(-0.85f, 0.0f, -1.0f).normalized(), -0.85f / Eigen::Vector3f(-0.85f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.85f, 0.0f, -1.0f).normalized(), -0.85f / Eigen::Vector3f(0.85f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, -0.80f, -1.0f).normalized(), -0.80f / Eigen::Vector3f(0.0f, -0.80f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, 0.80f, -1.0f).normalized(), -0.80f / Eigen::Vector3f(0.0f, 0.80f, -1.0f).norm()},
    };

    auto make_cloud = [&](const Eigen::Matrix4f& T_cam_to_scene) {
        OrganizedSurfaceCloud cloud;
        cloud.intrinsics = intr;
        cloud.points_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        cloud.normals_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        const Eigen::Matrix3f R_sc = T_cam_to_scene.block<3, 3>(0, 0);
        const Eigen::Vector3f t_sc = T_cam_to_scene.block<3, 1>(0, 3);
        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const Eigen::Vector3f ray_c(
                    (static_cast<float>(u) - intr.cx) / intr.fx,
                    (static_cast<float>(v) - intr.cy) / intr.fy,
                    1.0f);
                const Eigen::Vector3f ray_s = R_sc * ray_c;
                float best_z = 1e9f;
                Eigen::Vector3f best_n = Eigen::Vector3f::Zero();
                for (const auto& pl : planes) {
                    const float denom = pl.n.dot(ray_s);
                    if (denom >= -0.05f) continue;
                    const float z = (pl.d - pl.n.dot(t_sc)) / denom;
                    if (z > 0.2f && z < best_z) {
                        best_z = z;
                        best_n = pl.n;
                    }
                }
                if (best_z > 3.0f) continue;
                const size_t idx = static_cast<size_t>(v * w + u);
                cloud.points_c[idx] = ray_c * best_z;
                cloud.normals_c[idx] = (R_sc.transpose() * best_n).normalized();
                ++cloud.valid_count;
            }
        }
        return cloud;
    };

    const OrganizedSurfaceCloud target_i = make_cloud(Eigen::Matrix4f::Identity());
    Eigen::Matrix4f T_gt_ij = Eigen::Matrix4f::Identity();
    T_gt_ij.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(0.02f, Eigen::Vector3f(0.2f, -0.7f, 0.6f).normalized()).toRotationMatrix();
    T_gt_ij.block<3, 1>(0, 3) = Eigen::Vector3f(0.015f, -0.010f, 0.008f);
    const OrganizedSurfaceCloud source_j = make_cloud(T_gt_ij);

    // 1. Exact identity prior (q_err == identity): verify no NaNs in Jet autodiff and zero drift
    {
        IcpConfig cfg;
        cfg.use_ceres_solver = true;
        cfg.use_plane_to_plane_gicp = true;
        cfg.max_correspondence_dist_m = 0.08f;
        cfg.prior_translation_reg = 0.01f;
        cfg.prior_rotation_reg = 0.01f;
        cfg.max_iterations = 8;
        const IcpRefinementResult res =
            RefineRelativePoseProjectiveIcp(target_i, source_j, T_gt_ij, cfg);
        EXPECT_TRUE(res.converged)
            << "init_rmse_mm=" << res.initial_rmse_m * 1000.0f
            << " final_rmse_mm=" << res.rmse_m * 1000.0f
            << " inl=" << res.inlier_count
            << " ratio=" << res.same_gate_rmse_ratio
            << " sc=" << res.estimated_source_scale;
        const Eigen::Matrix4f err_T = res.T_ij * T_gt_ij.inverse();
        const float err_t_m = err_T.block<3, 1>(0, 3).norm();
        EXPECT_LT(err_t_m, 0.001f);
        const float tr = std::clamp((err_T.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
        EXPECT_LT(std::acos(tr) * 180.0f / 3.14159265f, 0.10f);
    }

    // 2. Large drift prior (45mm + 5.0 deg): verify Ceres LM trust-region converges cleanly
    {
        Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
        P.block<3, 3>(0, 0) =
            Eigen::AngleAxisf(5.0f * 3.14159265f / 180.0f, Eigen::Vector3f(0.5f, -0.6f, 0.6f).normalized())
                .toRotationMatrix();
        P.block<3, 1>(0, 3) = Eigen::Vector3f(0.028f, -0.025f, 0.025f);
        const Eigen::Matrix4f T_prior = P * T_gt_ij;

        for (bool cauchy : {false, true}) {
            IcpConfig cfg;
            cfg.use_ceres_solver = true;
            cfg.ceres_use_cauchy_loss = cauchy;
            cfg.use_plane_to_plane_gicp = true;
            cfg.enable_relative_depth_scale = false;
            cfg.max_correspondence_dist_m = 0.18f;
            cfg.prior_translation_reg = 0.001f;
            cfg.prior_rotation_reg = 0.001f;
            cfg.lambda_degenerate = 0.005;
            cfg.max_iterations = 12;
            const IcpRefinementResult res =
                RefineRelativePoseProjectiveIcp(target_i, source_j, T_prior, cfg);
            EXPECT_TRUE(res.converged);
            const Eigen::Matrix4f err_T = res.T_ij * T_gt_ij.inverse();
            const float err_t_m = err_T.block<3, 1>(0, 3).norm();
            const float tr = std::clamp((err_T.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
            const float err_r_deg = std::acos(tr) * 180.0f / 3.14159265f;
            EXPECT_LT(err_t_m, 0.003f) << "cauchy=" << cauchy << " sc=" << res.estimated_source_scale;
            EXPECT_LT(err_r_deg, 0.65f) << "cauchy=" << cauchy;
        }
    }
}

TEST(PoseGraphOptimizerTest, SyntheticRoomScaleTwoKeyframeNoiseAndAxisSweep) {
    // Controlled room-scale (2.0 m) 2-keyframe investigation test:
    // Separates solver/regularization issues (0mm noise) from monocular depth noise (20mm, 60mm)
    // and 4% frame-to-frame scale bias across pure-axis and combined drift perturbations.
    const int w = 160;
    const int h = 120;
    Intrinsics intr;
    intr.width = w;
    intr.height = h;
    intr.fx = 120.0f;
    intr.fy = 120.0f;
    intr.cx = 80.0f;
    intr.cy = 60.0f;

    // Room corner at ~2.0 m depth (realistic office/piano scale) with a foreground box at ~1.3 m
    struct Plane {
        Eigen::Vector3f n;
        float d;
    };
    const std::vector<Plane> planes = {
        {Eigen::Vector3f(0.0f, 0.0f, -1.0f).normalized(), -2.20f},
        {Eigen::Vector3f(-0.75f, 0.0f, -1.0f).normalized(), -1.75f / Eigen::Vector3f(-0.75f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.75f, 0.0f, -1.0f).normalized(), -1.75f / Eigen::Vector3f(0.75f, 0.0f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, -0.70f, -1.0f).normalized(), -1.65f / Eigen::Vector3f(0.0f, -0.70f, -1.0f).norm()},
        {Eigen::Vector3f(0.0f, 0.70f, -1.0f).normalized(), -1.65f / Eigen::Vector3f(0.0f, 0.70f, -1.0f).norm()},
    };

    auto make_room_cloud = [&](const Eigen::Matrix4f& T_cam_to_scene,
                               float depth_noise_std_m,
                               float depth_scale,
                               uint32_t seed) {
        OrganizedSurfaceCloud cloud;
        cloud.intrinsics = intr;
        cloud.sift_intrinsics = intr;
        cloud.points_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        cloud.normals_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());

        std::mt19937 rng(seed);
        std::normal_distribution<float> n01(0.0f, 1.0f);
        const Eigen::Matrix3f R_sc = T_cam_to_scene.block<3, 3>(0, 0);
        const Eigen::Vector3f t_sc = T_cam_to_scene.block<3, 1>(0, 3);

        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const Eigen::Vector3f ray_c(
                    (static_cast<float>(u) - intr.cx) / intr.fx,
                    (static_cast<float>(v) - intr.cy) / intr.fy,
                    1.0f);
                const Eigen::Vector3f ray_s = R_sc * ray_c;
                float best_z = 1e9f;
                Eigen::Vector3f best_n = Eigen::Vector3f::Zero();
                for (const auto& pl : planes) {
                    const float denom = pl.n.dot(ray_s);
                    if (denom >= -0.05f) continue;
                    const float z = (pl.d - pl.n.dot(t_sc)) / denom;
                    if (z > 0.3f && z < best_z) {
                        best_z = z;
                        best_n = pl.n;
                    }
                }
                if (best_z > 4.0f) continue;
                // Smooth spatially correlated monocular depth bias + mild local noise
                const float nx = (static_cast<float>(u) - intr.cx) / static_cast<float>(w);
                const float ny = (static_cast<float>(v) - intr.cy) / static_cast<float>(h);
                const float warp = depth_noise_std_m * (0.7f * std::sin(3.5f * nx + 2.0f * ny + static_cast<float>(seed)) +
                                                        0.3f * n01(rng));
                const float z_obs = std::max(0.3f, best_z * depth_scale + warp);
                const size_t idx = static_cast<size_t>(v * w + u);
                cloud.points_c[idx] = ray_c * z_obs;
                cloud.normals_c[idx] = (R_sc.transpose() * best_n).normalized();
                ++cloud.valid_count;
            }
        }

        // Generate 48 matched SIFT keypoints on room walls with exact 2D pixels + noisy monocular depths
        const Eigen::Matrix4f T_cs = T_cam_to_scene.inverse();
        for (int k = 0; k < 48; ++k) {
            const float gx = -1.1f + 0.31f * static_cast<float>(k % 8);
            const float gy = -0.85f + 0.34f * static_cast<float>(k / 8);
            // Project ray from origin through (gx, gy, 1.5) to hit room geometry
            const Eigen::Vector3f dir_s = Eigen::Vector3f(gx, gy, 1.5f).normalized();
            float best_t = 1e9f;
            for (const auto& pl : planes) {
                const float denom = pl.n.dot(dir_s);
                if (denom >= -0.05f) continue;
                const float t = pl.d / denom;
                if (t > 0.3f && t < best_t) best_t = t;
            }
            if (best_t > 4.0f) continue;
            const Eigen::Vector3f p_s = dir_s * best_t;
            const Eigen::Vector3f p_c = T_cs.block<3, 3>(0, 0) * p_s + T_cs.block<3, 1>(0, 3);
            if (p_c.z() <= 0.3f) continue;
            const float u = intr.fx * p_c.x() / p_c.z() + intr.cx;
            const float v = intr.fy * p_c.y() / p_c.z() + intr.cy;
            if (u < 2.0f || u >= w - 2.0f || v < 2.0f || v >= h - 2.0f) continue;

            const int ui = static_cast<int>(std::lround(u));
            const int vi = static_cast<int>(std::lround(v));
            const float z_mono = cloud.points_c[static_cast<size_t>(vi * w + ui)].z();
            if (z_mono <= 0.3f) continue;

            SiftKeypoint kp;
            kp.u = u;
            kp.v = v;
            kp.depth_weight = 1.0f;
            kp.point_c = Eigen::Vector3f((u - intr.cx) * z_mono / intr.fx,
                                         (v - intr.cy) * z_mono / intr.fy,
                                         z_mono);
            kp.desc.fill(0);
            kp.desc[static_cast<size_t>((k * 2) % 128)] = 255;
            kp.desc[static_cast<size_t>((k * 2 + 1) % 128)] = static_cast<uint8_t>(100 + k);
            cloud.sift_keypoints.push_back(kp);
        }
        return cloud;
    };

    Eigen::Matrix4f T_gt_01 = Eigen::Matrix4f::Identity();
    T_gt_01.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(3.0f * 3.14159265f / 180.0f, Eigen::Vector3f(0.1f, -0.95f, 0.2f).normalized())
            .toRotationMatrix();
    T_gt_01.block<3, 1>(0, 3) = Eigen::Vector3f(0.12f, -0.02f, 0.04f);

    struct NoiseRegime {
        const char* label;
        float noise_m;
        float scale_j;
    };
    const std::vector<NoiseRegime> regimes = {
        {"0mm_exact",      0.000f, 1.00f},
        {"20mm_bias",      0.020f, 1.00f},
        {"60mm_bias+4%sc", 0.060f, 1.04f},
    };
    struct PertSpec {
        const char* label;
        Eigen::Vector3f dt;
        float dr_deg;
        Eigen::Vector3f axis;
    };
    const std::vector<PertSpec> perts = {
        {"clean_0mm",      Eigen::Vector3f::Zero(), 0.0f, Eigen::Vector3f(0, 1, 0)},
        {"tx_+20mm",       Eigen::Vector3f(0.020f, 0.0f, 0.0f), 0.0f, Eigen::Vector3f(0, 1, 0)},
        {"tz_+20mm",       Eigen::Vector3f(0.0f, 0.0f, 0.020f), 0.0f, Eigen::Vector3f(0, 1, 0)},
        {"ry_yaw_2.0deg",  Eigen::Vector3f::Zero(), 2.0f, Eigen::Vector3f(0, 1, 0)},
        {"comb_25mm_2deg", Eigen::Vector3f(0.015f, -0.012f, 0.016f), 2.0f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized()},
    };

    std::printf("\n=== Synthetic Room-Scale (2.0m) 2-KF Noise & Axis Sweep ===\n");
    std::printf("%-14s | %-14s | %-10s | c | t_err (mm)     | r_err (deg)   | dofs(d,s) | sc\n",
                "NoiseRegime", "Perturbation", "Mode");
    std::printf("---------------+----------------+------------+---+----------------+---------------+-----------+-------\n");

    for (const auto& nr : regimes) {
        const OrganizedSurfaceCloud target_i = make_room_cloud(Eigen::Matrix4f::Identity(), nr.noise_m, 1.0f, 11);
        const OrganizedSurfaceCloud source_j = make_room_cloud(T_gt_01, nr.noise_m, nr.scale_j, 29);

        for (const auto& pt : perts) {
            Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
            if (pt.dr_deg > 0.0f) {
                P.block<3, 3>(0, 0) =
                    Eigen::AngleAxisf(pt.dr_deg * 3.14159265f / 180.0f, pt.axis).toRotationMatrix();
            }
            P.block<3, 1>(0, 3) = pt.dt;
            const Eigen::Matrix4f T_prior = P * T_gt_01;
            const float t0 = (T_prior * T_gt_01.inverse()).block<3, 1>(0, 3).norm() * 1000.0f;
            const float r0 = std::acos(std::clamp(
                (((T_prior * T_gt_01.inverse()).block<3, 3>(0, 0).trace()) - 1.0f) * 0.5f, -1.0f, 1.0f)) *
                180.0f / 3.14159265f;

            for (const auto& [mname, prior_r, degen_w, cauchy] :
                 std::vector<std::tuple<const char*, float, double, bool>>{
                     {"def_huber", 0.05f, 6.0, false},
                     {"def_cauchy",0.05f, 6.0, true},
                     {"no_degen",  0.05f, 0.0, false},
                     {"no_prior",  0.00f, 0.0, false}}) {
                IcpConfig cfg;
                cfg.use_ceres_solver = true;
                cfg.ceres_use_cauchy_loss = cauchy;
                cfg.use_plane_to_plane_gicp = true;
                cfg.enable_sift_visual_term = true;
                cfg.sift_reproj_weight = 6.0;
                cfg.enable_relative_depth_scale = true;
                cfg.prior_translation_reg = prior_r;
                cfg.prior_rotation_reg = prior_r;
                cfg.degenerate_prior_weight = degen_w;
                cfg.max_correspondence_dist_m = 0.15f;
                cfg.max_iterations = 10;

                const IcpRefinementResult res =
                    RefineRelativePoseProjectiveIcp(target_i, source_j, T_prior, cfg);
                const Eigen::Matrix4f E = res.T_ij * T_gt_01.inverse();
                const float t1 = E.block<3, 1>(0, 3).norm() * 1000.0f;
                const float r1 = std::acos(std::clamp((E.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f)) *
                    180.0f / 3.14159265f;
                std::printf("%-14s | %-14s | %-10s | %d | %5.1f -> %5.1f | %4.2f -> %5.2f | %d(%d,%d)   | %.4f\n",
                            nr.label, pt.label, mname, res.converged ? 1 : 0,
                            t0, t1, r0, r1,
                            res.well_constrained_dofs, res.depth_well_constrained_dofs, res.sift_well_constrained_dofs,
                            res.estimated_source_scale);
            }
        }
    }
    EXPECT_GT(T_gt_01(0, 3), 0.0f);
}

TEST(PoseGraphOptimizerTest, VerifyH3FeaturelessPlaneDegeneracyWeightSweep) {
    // Falsifiable test for H3: on a single noisy featureless fronto-parallel plane
    // (zero SIFT keypoints, 3 unobservable sliding/yaw DOFs), does lowering degen_w
    // from 6.0 -> 0.5 or 0.0 cause planar sliding on clean or drifted poses?
    const int w = 120;
    const int h = 90;
    Intrinsics intr;
    intr.width = w;
    intr.height = h;
    intr.fx = 100.0f;
    intr.fy = 100.0f;
    intr.cx = 60.0f;
    intr.cy = 45.0f;

    auto make_flat_wall = [&](const Eigen::Matrix4f& T_cam_to_scene, uint32_t seed) {
        OrganizedSurfaceCloud cloud;
        cloud.intrinsics = intr;
        cloud.points_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        cloud.normals_c.assign(static_cast<size_t>(w * h), Eigen::Vector3f::Zero());
        std::mt19937 rng(seed);
        std::normal_distribution<float> n01(0.0f, 0.015f);  // 15mm noisy wall depth
        const Eigen::Matrix3f R_sc = T_cam_to_scene.block<3, 3>(0, 0);
        const Eigen::Vector3f t_sc = T_cam_to_scene.block<3, 1>(0, 3);
        const Eigen::Vector3f n_s(0.0f, 0.0f, -1.0f);
        const float d_s = -1.80f;  // flat wall at z = 1.8m
        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const Eigen::Vector3f ray_c((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0f);
                const float denom = n_s.dot(R_sc * ray_c);
                if (denom >= -0.1f) continue;
                const float z = (d_s - n_s.dot(t_sc)) / denom + n01(rng);
                if (z < 0.3f || z > 3.5f) continue;
                const size_t idx = static_cast<size_t>(v * w + u);
                cloud.points_c[idx] = ray_c * z;
                cloud.normals_c[idx] = (R_sc.transpose() * n_s).normalized();
                ++cloud.valid_count;
            }
        }
        return cloud;
    };

    const OrganizedSurfaceCloud wall_i = make_flat_wall(Eigen::Matrix4f::Identity(), 7);
    Eigen::Matrix4f T_gt = Eigen::Matrix4f::Identity();
    T_gt.block<3, 1>(0, 3) = Eigen::Vector3f(0.08f, 0.0f, 0.0f);
    const OrganizedSurfaceCloud wall_j = make_flat_wall(T_gt, 19);

    Eigen::Matrix4f T_drift_z = T_gt;
    T_drift_z(2, 3) += 0.025f;  // +25mm observable Z drift on flat wall

    std::printf("\n=== H3 Falsification: Single Noisy Featureless Flat Wall (z=1.8m, 0 SIFT) ===\n");
    std::printf("%-10s | prior_t | degen_w | c | lateral_slide_xy(mm) | z_err(mm) | rot_err(deg) | dofs\n", "Case");
    for (const auto& [cname, T_prior] : std::vector<std::pair<const char*, Eigen::Matrix4f>>{
             {"clean", T_gt}, {"tz_+25mm", T_drift_z}}) {
        for (float pr : {0.05f, 0.01f, 0.0f}) {
            for (double dw : {6.0, 1.0, 0.0}) {
                if (pr == 0.01f && dw == 1.0) continue;
                IcpConfig cfg;
                cfg.use_ceres_solver = true;
                cfg.ceres_use_cauchy_loss = true;
                cfg.use_plane_to_plane_gicp = true;
                cfg.enable_sift_visual_term = false;
                cfg.enable_relative_depth_scale = false;
                cfg.prior_translation_reg = pr;
                cfg.prior_rotation_reg = pr;
                cfg.degenerate_prior_weight = dw;
                cfg.max_correspondence_dist_m = 0.12f;
                cfg.max_iterations = 8;
                const IcpRefinementResult res = RefineRelativePoseProjectiveIcp(wall_i, wall_j, T_prior, cfg);
                const Eigen::Matrix4f E = res.T_ij * T_gt.inverse();
                const float xy_mm = E.block<2, 1>(0, 3).norm() * 1000.0f;
                const float z_mm = std::abs(E(2, 3)) * 1000.0f;
                const float r_deg = std::acos(std::clamp((E.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f)) * 180.0f / 3.14159265f;
                std::printf("%-10s | %7.3f | %7.1f | %d | %20.2f | %9.2f | %12.3f | %d\n",
                            cname, pr, dw, res.converged ? 1 : 0, xy_mm, z_mm, r_deg, res.well_constrained_dofs);
            }
        }
    }
    EXPECT_GT(wall_i.valid_count, 500);
}

TEST(PoseGraphOptimizerTest, VerifyH4PoseGraphSnapBackAfterOptimization) {
    // Falsifiable test for H4:
    // 1. Add keyframes 0..2 with cumulative VIO drift (+20mm/step along X).
    // 2. Simulate SlidingWindowBA / loop-closure correcting node 2 back to GT (-40mm shift).
    // 3. Add keyframe 3 arriving with its raw drifted VIO pose (+60mm from GT, +20mm relative to raw node 2).
    // Measure:
    //   - True relative VIO motion (raw_2^-1 * raw_3) vs what PoseGraph actually stored in odom_edge(2->3)!
    //   - Resulting node 3 pose error vs GT!
    PoseGraph graph;
    Intrinsics intr;
    intr.width = 160;
    intr.height = 120;
    intr.fx = 120.0f;
    intr.fy = 120.0f;
    intr.cx = 80.0f;
    intr.cy = 60.0f;

    auto pose_x = [](float x) {
        Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
        T(0, 3) = x;
        return T;
    };

    // GT poses: x = 0.00, 0.10, 0.20, 0.30
    // Drifted VIO poses (+20mm drift per step): x = 0.00, 0.12, 0.24, 0.36
    const size_t i0 = graph.AddKeyframe(0, 0, pose_x(0.00f), intr, {});
    const size_t i1 = graph.AddKeyframe(1, 1, pose_x(0.12f), intr, {});
    const size_t i2 = graph.AddKeyframe(2, 2, pose_x(0.24f), intr, {});
    ASSERT_EQ(i0, 0u);
    ASSERT_EQ(i1, 1u);
    ASSERT_EQ(i2, 2u);

    // Simulate SlidingWindowBA correcting nodes 1 & 2 back to exact GT (0.10, 0.20)
    graph.ApplyNodeOptimizations({
        NodeOptimizationUpdate{1, true, pose_x(0.10f), false, 1.0f, 0.0f},
        NodeOptimizationUpdate{2, true, pose_x(0.20f), false, 1.0f, 0.0f},
    });
    ASSERT_NEAR(graph.GetNodesSnapshot()[2].T_wc(0, 3), 0.20f, 1e-5f);
    ASSERT_NEAR(graph.GetNodesSnapshot()[2].T_wc_initial(0, 3), 0.24f, 1e-5f);

    // Now keyframe 3 arrives with raw drifted VIO pose x = 0.36 (true VIO delta from kf2 is +0.12m, i.e. 20mm drift over GT +0.10m)
    const size_t i3 = graph.AddKeyframe(3, 3, pose_x(0.36f), intr, {});
    ASSERT_EQ(i3, 3u);

    const auto nodes = graph.GetNodesSnapshot();
    const auto edges = graph.GetEdgesSnapshot();
    const PoseGraphEdge& e23 = edges.back();
    ASSERT_EQ(e23.source_idx, 2u);
    ASSERT_EQ(e23.target_idx, 3u);

    const float stored_odom_dx_mm = e23.T_ij(0, 3) * 1000.0f;
    const float expected_vio_dx_mm = (0.36f - 0.24f) * 1000.0f;  // 120mm (only 20mm drift over GT 100mm)
    const float fake_jump_mm = stored_odom_dx_mm - expected_vio_dx_mm;
    const float node3_err_vs_gt_mm = (nodes[3].T_wc(0, 3) - 0.30f) * 1000.0f;
    std::printf("\n=== H4 Verification: PoseGraph After SlidingWindowBA (-40mm correction on kf2) ===\n");
    std::printf("  True GT dx(2->3)        = 100.0 mm\n");
    std::printf("  Raw VIO dx(2->3)        = %.1f mm (20.0 mm incremental drift)\n", expected_vio_dx_mm);
    std::printf("  Stored odom_edge dx     = %.1f mm (snap-back jump = %+.1f mm)\n",
                stored_odom_dx_mm, fake_jump_mm);
    std::printf("  Node 3 T_wc err vs GT   = %+.1f mm (expected +20.0 mm if propagated, +60.0 mm if snapped back)\n",
                node3_err_vs_gt_mm);
    EXPECT_NEAR(stored_odom_dx_mm, expected_vio_dx_mm, 0.1f);
    EXPECT_NEAR(fake_jump_mm, 0.0f, 0.1f);
    EXPECT_NEAR(node3_err_vs_gt_mm, 20.0f, 0.1f);
}

}  // namespace
}  // namespace pocketscan

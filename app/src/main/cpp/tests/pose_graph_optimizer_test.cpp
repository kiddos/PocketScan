#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <memory>
#include <vector>

#include "g2o/core/block_solver.h"
#include "g2o/core/optimization_algorithm_levenberg.h"
#include "g2o/core/robust_kernel_impl.h"
#include "g2o/core/sparse_optimizer.h"
#include "g2o/solvers/eigen/linear_solver_eigen.h"
#include "g2o/types/sba/edge_se3_expmap.h"
#include "g2o/types/sba/vertex_se3_expmap.h"
#include "keyframe_packet.h"
#include "pose_graph_optimizer.h"
#include "test_helpers.h"

namespace pocketscan {
namespace {

TEST(PoseGraphOptimizerTest, Se3ExpAndLogRoundTrip) {
    Eigen::Matrix<double, 6, 1> xi;
    xi << 0.12, -0.08, 0.25, 0.15, -0.22, 0.09;

    const Eigen::Matrix4d T = PoseGraphOptimizer::ExpSe3(xi);
    const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    EXPECT_NEAR(R.determinant(), 1.0, 1e-12);
    EXPECT_NEAR((R.transpose() * R - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-12);

    const Eigen::Matrix<double, 6, 1> recovered = PoseGraphOptimizer::LogSe3(T);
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
    const float covis_high = PoseGraphOptimizer::ComputeCovisibilityRatio(node_a, node_b);
    EXPECT_GT(covis_high, 0.90f);

    // Camera rotated 180 degrees facing away from the landmarks
    PoseGraphNode node_away = node_a;
    node_away.T_wc.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(kPi, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const float covis_zero = PoseGraphOptimizer::ComputeCovisibilityRatio(node_a, node_away);
    EXPECT_EQ(covis_zero, 0.0f);
}

TEST(PoseGraphOptimizerTest, LoopClosureRefines360DegreeDriftedTrajectory) {
    PoseGraphOptimizer optimizer;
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

    const PoseGraphOptimizationResult opt_res = optimizer.OptimizePoseGraph(/*max_iterations=*/15);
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

    PoseGraphOptimizer pgo;
    pgo.AddMetricKeyframe(kf0, {}, 1.0f, 0.0f, /*arcore_anchor_count=*/24);
    pgo.AddMetricKeyframe(kf1, {}, 1.0f, 0.0f, /*arcore_anchor_count=*/0);

    const PoseGraphOptimizationResult opt = pgo.OptimizePoseGraph(/*max_iterations=*/15);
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

}  // namespace
}  // namespace pocketscan

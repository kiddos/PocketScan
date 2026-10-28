#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <vector>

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

}  // namespace
}  // namespace pocketscan

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <vector>

#include "arcore_tracker.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "test_helpers.h"

namespace pocketscan {
namespace {

TEST(ArCoreTrackerTest, GlToCvPoseConversionPreservesProperRotationDeterminant) {
    Eigen::Matrix4f T_wc_gl = Eigen::Matrix4f::Identity();
    const Eigen::AngleAxisf rot_y(0.35f, Eigen::Vector3f::UnitY());
    const Eigen::AngleAxisf rot_x(-0.20f, Eigen::Vector3f::UnitX());
    T_wc_gl.block<3, 3>(0, 0) = (rot_y * rot_x).toRotationMatrix();
    T_wc_gl.block<3, 1>(0, 3) = Eigen::Vector3f(0.12f, -0.05f, 0.45f);

    const Eigen::Matrix4f T_wc_cv = ArCoreTracker::ConvertGlPoseToCvPose(T_wc_gl);
    const Eigen::Matrix3f R_cv = T_wc_gl.block<3, 3>(0, 0) *
                                 Eigen::Vector3f(1.0f, -1.0f, -1.0f).asDiagonal();

    EXPECT_NEAR((T_wc_cv.block<3, 3>(0, 0).determinant()), 1.0f, 1e-5f);
    EXPECT_TRUE((T_wc_cv.block<3, 3>(0, 0).isApprox(R_cv, 1e-6f)));
    EXPECT_TRUE((T_wc_cv.block<3, 1>(0, 3).isApprox(T_wc_gl.block<3, 1>(0, 3), 1e-6f)));
}

TEST(ArCoreTrackerTest, KeyframeGatekeeperEnforcesAllThreeGates) {
    BenchmarkArCoreTracker tracker;
    const auto valid_pts = CreateMockPointCloud(30, 0.85f);
    const auto sparse_pts = CreateMockPointCloud(18, 0.85f);  // < 25 points

    Eigen::Matrix4f pose0 = Eigen::Matrix4f::Identity();
    int64_t t0_ns = 1'000'000'000LL;

    // Gate 1a: Reject when tracking state is PAUSED
    EXPECT_FALSE(tracker.EvaluateKeyframeGates(
        AR_TRACKING_STATE_PAUSED, pose0, t0_ns, valid_pts));

    // Gate 1b: Reject when valid feature points < 25
    EXPECT_FALSE(tracker.EvaluateKeyframeGates(
        AR_TRACKING_STATE_TRACKING, pose0, t0_ns, sparse_pts));

    // First valid frame passes all gates and initializes baseline
    EXPECT_TRUE(tracker.EvaluateKeyframeGates(
        AR_TRACKING_STATE_TRACKING, pose0, t0_ns, valid_pts));
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 1u);

    // Gate 3 rejection: small translation (3 cm <= 5 cm) and small rotation (4 deg <= 10 deg)
    Eigen::Matrix4f pose_small = pose0;
    pose_small.block<3, 1>(0, 3) = Eigen::Vector3f(0.03f, 0.0f, 0.0f);
    pose_small.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(4.0f * kPi / 180.0f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const int64_t t1_ns = t0_ns + 100'000'000LL;  // +100 ms
    EXPECT_FALSE(tracker.EvaluateKeyframeGates(
        AR_TRACKING_STATE_TRACKING, pose_small, t1_ns, valid_pts));

    // Gate 2 rejection: fast angular velocity blur (5 deg in 33.3 ms -> ~2.61 rad/s >= 1.2 rad/s)
    // even when translation exceeds 5 cm!
    Eigen::Matrix4f pose_blur = pose_small;
    pose_blur.block<3, 1>(0, 3) = Eigen::Vector3f(0.10f, 0.0f, 0.0f);
    pose_blur.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(9.0f * kPi / 180.0f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const int64_t t2_ns = t1_ns + 33'333'333LL;  // +33.3 ms -> delta_theta = 5 deg -> 2.61 rad/s
    EXPECT_FALSE(tracker.EvaluateKeyframeGates(
        AR_TRACKING_STATE_TRACKING, pose_blur, t2_ns, valid_pts));
    EXPECT_GE(tracker.GetLastAngularVelocityRadPerSec(), 1.2f);

    // Gate 3a acceptance: translation > 5 cm (6 cm) with low angular velocity
    Eigen::Matrix4f pose_trans = pose0;
    pose_trans.block<3, 1>(0, 3) = Eigen::Vector3f(0.06f, 0.0f, 0.0f);
    const int64_t t3_ns = t2_ns + 250'000'000LL;  // +250 ms
    EXPECT_TRUE(tracker.EvaluateKeyframeGates(
        AR_TRACKING_STATE_TRACKING, pose_trans, t3_ns, valid_pts));
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 2u);

    // Gate 3b acceptance: rotation > 10 deg (12 deg) with zero translation and smooth angular speed
    Eigen::Matrix4f pose_rot = pose_trans;
    pose_rot.block<3, 3>(0, 0) =
        Eigen::AngleAxisf(12.0f * kPi / 180.0f, Eigen::Vector3f::UnitY()).toRotationMatrix();
    const int64_t t4_ns = t3_ns + 300'000'000LL;  // +300 ms -> ~0.70 rad/s < 1.2 rad/s
    EXPECT_TRUE(tracker.EvaluateKeyframeGates(
        AR_TRACKING_STATE_TRACKING, pose_rot, t4_ns, valid_pts));
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 3u);
}

TEST(ArCoreTrackerTest, AnchorRelocalizationCompensatesForWorldOriginJump) {
    BenchmarkArCoreTracker tracker;
    LockFreeRingBuffer<KeyframePacket, 4> queue;
    MockYuvImage yuv;
    yuv.AllocateI420(64, 48);

    // Initial ROI anchor at (0, 0, -0.5) in OpenGL world space
    Eigen::Matrix4f T_wa_initial = Eigen::Matrix4f::Identity();
    T_wa_initial.block<3, 1>(0, 3) = Eigen::Vector3f(0.0f, 0.0f, -0.5f);
    tracker.SetInitialAnchorPoseGl(T_wa_initial);

    // Frame 1: Tracking normally at origin
    MockArFrameInput frame1;
    frame1.frame_id = 1;
    frame1.timestamp_ns = 1'000'000'000LL;
    frame1.tracking_state = AR_TRACKING_STATE_TRACKING;
    frame1.T_wc_gl = Eigen::Matrix4f::Identity();
    frame1.cpu_intrinsics = {250.0f, 250.0f, 32.0f, 24.0f, 64, 48};
    frame1.y_ptr = yuv.y_plane.data();
    frame1.u_ptr = yuv.u_plane.data();
    frame1.v_ptr = yuv.v_plane.data();
    frame1.y_row_stride = yuv.y_stride;
    frame1.uv_row_stride = yuv.uv_stride;
    frame1.uv_pixel_stride = 1;
    frame1.world_pts = CreateMockPointCloud(30);
    frame1.has_anchor_pose = true;
    frame1.T_wa_gl = T_wa_initial;

    EXPECT_TRUE(tracker.ProcessMockFrame(frame1, queue));
    ASSERT_EQ(queue.Size(), 1u);
    const auto pkt1 = queue.Pop();
    ASSERT_TRUE(pkt1.has_value());

    // Frame 2: Tracking pauses
    MockArFrameInput frame_paused = frame1;
    frame_paused.frame_id = 2;
    frame_paused.timestamp_ns = 1'100'000'000LL;
    frame_paused.tracking_state = AR_TRACKING_STATE_PAUSED;
    EXPECT_FALSE(tracker.ProcessMockFrame(frame_paused, queue));

    // Frame 3: Tracking resumes, but ARCore's world origin shifted by (+1.0, -0.5, +0.25)
    // while the physical camera moved +0.08m along X relative to the ROI anchor.
    const Eigen::Vector3f world_drift(1.0f, -0.5f, 0.25f);
    Eigen::Matrix4f T_wa_drifted = T_wa_initial;
    T_wa_drifted.block<3, 1>(0, 3) += world_drift;

    MockArFrameInput frame3 = frame1;
    frame3.frame_id = 3;
    frame3.timestamp_ns = 1'500'000'000LL;
    frame3.tracking_state = AR_TRACKING_STATE_TRACKING;
    frame3.has_anchor_pose = true;
    frame3.T_wa_gl = T_wa_drifted;

    // Camera in drifted world space is at (0.08, 0, 0) + world_drift
    frame3.T_wc_gl = Eigen::Matrix4f::Identity();
    frame3.T_wc_gl.block<3, 1>(0, 3) = Eigen::Vector3f(0.08f, 0.0f, 0.0f) + world_drift;

    KeyframePacket captured_pkt3;
    EXPECT_TRUE(tracker.ProcessMockFrame(frame3, queue, &captured_pkt3));

    // After anchor relocalization, the world_drift must be cancelled out, leaving (0.08, 0, 0)
    const Eigen::Vector3f recovered_t = captured_pkt3.T_wc.block<3, 1>(0, 3);
    EXPECT_NEAR(recovered_t.x(), 0.08f, 1e-5f);
    EXPECT_NEAR(recovered_t.y(), 0.0f, 1e-5f);
    EXPECT_NEAR(recovered_t.z(), 0.0f, 1e-5f);
}

TEST(ArCoreTrackerTest, EndToEndMockScanTrajectoryPopulatesRingBuffer) {
    BenchmarkArCoreTracker tracker;
    LockFreeRingBuffer<KeyframePacket, 4> queue;
    MockYuvImage yuv;
    yuv.AllocateI420(64, 48);

    const auto pts = CreateMockPointCloud(35, 0.9f);
    int accepted_count = 0;

    // Simulate 10 frames at 10 Hz where camera moves 2 cm per frame along X:
    //   Frame 0 (x = 0.00 m) -> Accepted (#1)
    //   Frame 1 (x = 0.02 m) -> Rejected (2 cm <= 5 cm)
    //   Frame 2 (x = 0.04 m) -> Rejected (4 cm <= 5 cm)
    //   Frame 3 (x = 0.06 m) -> Accepted (#2, 6 cm > 5 cm from x=0.00)
    //   Frame 4 (x = 0.08 m) -> Rejected (2 cm <= 5 cm from x=0.06)
    //   Frame 5 (x = 0.10 m) -> Rejected (4 cm <= 5 cm from x=0.06)
    //   Frame 6 (x = 0.12 m) -> Accepted (#3, 6 cm > 5 cm from x=0.06)
    //   Frame 7 (x = 0.14 m) -> Rejected
    //   Frame 8 (x = 0.16 m) -> Rejected
    //   Frame 9 (x = 0.18 m) -> Accepted (#4, 6 cm > 5 cm from x=0.12)
    for (int i = 0; i < 10; ++i) {
        MockArFrameInput frame;
        frame.frame_id = static_cast<uint64_t>(i);
        frame.timestamp_ns = 1'000'000'000LL + static_cast<int64_t>(i) * 100'000'000LL;
        frame.tracking_state = AR_TRACKING_STATE_TRACKING;
        frame.T_wc_gl = Eigen::Matrix4f::Identity();
        frame.T_wc_gl(0, 3) = 0.02f * static_cast<float>(i);
        frame.cpu_intrinsics = {250.0f, 250.0f, 32.0f, 24.0f, 64, 48};
        frame.y_ptr = yuv.y_plane.data();
        frame.u_ptr = yuv.u_plane.data();
        frame.v_ptr = yuv.v_plane.data();
        frame.y_row_stride = yuv.y_stride;
        frame.uv_row_stride = yuv.uv_stride;
        frame.uv_pixel_stride = 1;
        frame.world_pts = pts;
        frame.raw_depth_w = 16;
        frame.raw_depth_h = 12;
        frame.raw_depth_mm.assign(16 * 12, 550);
        frame.raw_depth_conf.assign(16 * 12, 220);

        if (tracker.ProcessMockFrame(frame, queue)) {
            ++accepted_count;
        }
    }

    EXPECT_EQ(accepted_count, 4);
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 4u);
    EXPECT_EQ(queue.Size(), 4u);

    const std::vector<uint64_t> expected_ids = {0, 3, 6, 9};
    for (uint64_t expected_id : expected_ids) {
        auto pkt = queue.Pop();
        ASSERT_TRUE(pkt.has_value());
        EXPECT_EQ(pkt->frame_id, expected_id);
        EXPECT_EQ(pkt->rgb_full.size(), 64u * 48u * 3u);
        EXPECT_EQ(pkt->world_pts.size(), 35u);
        EXPECT_EQ(pkt->raw_depth_mm.size(), 16u * 12u);
        EXPECT_EQ(pkt->raw_depth_conf.size(), 16u * 12u);
    }
}

TEST(ArCoreTrackerTest, ComputeGravityUprightRotationHandlesAllOrientations) {
    // 1. Landscape upright: camera +Y down == world -Y down -> T_wc_cv(1,1) = -1 -> 0 deg
    Eigen::Matrix4f T_land = Eigen::Matrix4f::Identity();
    T_land(1, 1) = -1.0f;
    EXPECT_EQ(ArCoreTracker::ComputeGravityUprightRotationCwDeg(T_land), 0);

    // 2. Android portrait: sensor +X points world -Y down -> T_wc_cv(1,0) = -1 -> 90 deg CW
    Eigen::Matrix4f T_port = Eigen::Matrix4f::Identity();
    T_port(1, 0) = -1.0f;
    T_port(1, 1) = 0.0f;
    T_port(0, 0) = 0.0f;
    T_port(0, 1) = 1.0f;
    EXPECT_EQ(ArCoreTracker::ComputeGravityUprightRotationCwDeg(T_port), 90);

    // 3. Upside-down landscape: T_wc_cv(1,1) = +1 -> 180 deg
    Eigen::Matrix4f T_inv = Eigen::Matrix4f::Identity();
    T_inv(1, 1) = 1.0f;
    EXPECT_EQ(ArCoreTracker::ComputeGravityUprightRotationCwDeg(T_inv), 180);

    // 4. Reverse portrait: T_wc_cv(1,0) = +1 -> 270 deg CW
    Eigen::Matrix4f T_rport = Eigen::Matrix4f::Identity();
    T_rport(1, 0) = 1.0f;
    T_rport(1, 1) = 0.0f;
    EXPECT_EQ(ArCoreTracker::ComputeGravityUprightRotationCwDeg(T_rport), 270);

    // 5. Straight down: gx = gy = 0 -> uses display_rotation fallback
    Eigen::Matrix4f T_down = Eigen::Matrix4f::Identity();
    T_down(1, 0) = 0.0f;
    T_down(1, 1) = 0.0f;
    EXPECT_EQ(ArCoreTracker::ComputeGravityUprightRotationCwDeg(T_down, 0), 90);
    EXPECT_EQ(ArCoreTracker::ComputeGravityUprightRotationCwDeg(T_down, 1), 0);
    EXPECT_EQ(ArCoreTracker::ComputeGravityUprightRotationCwDeg(T_down, 2), 270);
    EXPECT_EQ(ArCoreTracker::ComputeGravityUprightRotationCwDeg(T_down, 3), 180);
}

TEST(ArCoreTrackerTest, DetectSift2dFromLuminanceCountsTexturedAndRejectsBlank) {
    constexpr int kW = 240;
    constexpr int kH = 180;
    std::vector<uint8_t> blank(static_cast<size_t>(kW * kH), 128);
    const auto blank_stats = ArCoreTracker::DetectSift2dFromLuminance(blank.data(), kW, kH, kW);
    EXPECT_EQ(blank_stats.keypoint_count, 0);
    EXPECT_EQ(blank_stats.occupied_grid_cells, 0);

    std::vector<uint8_t> textured(static_cast<size_t>(kW * kH), 20);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const bool checker = ((x / 12) + (y / 12)) % 2 == 0;
            const bool inner = ((x % 12) >= 3 && (x % 12) <= 8 && (y % 12) >= 3 && (y % 12) <= 8);
            textured[static_cast<size_t>(y * kW + x)] = (checker ^ inner) ? 235 : 25;
        }
    }
    const auto tex_stats = ArCoreTracker::DetectSift2dFromLuminance(textured.data(), kW, kH, kW);
    EXPECT_GE(tex_stats.keypoint_count, 40);
    EXPECT_GE(tex_stats.occupied_grid_cells, 5);
}

TEST(ArCoreTrackerTest, TieredGatekeeperHandlesSiftOverlapBootstrapAndClusteredCornerRejection) {
    constexpr int kW = 240;
    constexpr int kH = 180;
    MockYuvImage yuv_blank;
    yuv_blank.AllocateI420(kW, kH);
    std::fill(yuv_blank.y_plane.begin(), yuv_blank.y_plane.end(), 128);

    MockYuvImage yuv_tex;
    yuv_tex.AllocateI420(kW, kH);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const bool checker = ((x / 12) + (y / 12)) % 2 == 0;
            const bool inner = ((x % 12) >= 3 && (x % 12) <= 8 && (y % 12) >= 3 && (y % 12) <= 8);
            yuv_tex.y_plane[static_cast<size_t>(y * kW + x)] = (checker ^ inner) ? 235 : 25;
        }
    }

    // 1. Blank frame with 0 ARCore + 0 SIFT -> rejected
    {
        BenchmarkArCoreTracker tracker;
        LockFreeRingBuffer<KeyframePacket, 4> queue;
        MockArFrameInput f;
        f.frame_id = 0;
        f.timestamp_ns = 1'000'000'000LL;
        f.tracking_state = AR_TRACKING_STATE_TRACKING;
        f.cpu_intrinsics = {200.0f, 200.0f, 120.0f, 90.0f, kW, kH};
        f.y_ptr = yuv_blank.y_plane.data();
        f.u_ptr = yuv_blank.u_plane.data();
        f.v_ptr = yuv_blank.v_plane.data();
        f.y_row_stride = kW;
        f.uv_row_stride = kW / 2;
        EXPECT_FALSE(tracker.ProcessMockFrame(f, queue));
    }

    // 2. Tier 3 bootstrap: 0 ARCore + 0 3D SIFT + spread textured 2D SIFT -> accepted
    {
        BenchmarkArCoreTracker tracker;
        LockFreeRingBuffer<KeyframePacket, 4> queue;
        MockArFrameInput f;
        f.frame_id = 0;
        f.timestamp_ns = 1'000'000'000LL;
        f.tracking_state = AR_TRACKING_STATE_TRACKING;
        f.cpu_intrinsics = {200.0f, 200.0f, 120.0f, 90.0f, kW, kH};
        f.y_ptr = yuv_tex.y_plane.data();
        f.u_ptr = yuv_tex.u_plane.data();
        f.v_ptr = yuv_tex.v_plane.data();
        f.y_row_stride = kW;
        f.uv_row_stride = kW / 2;
        EXPECT_TRUE(tracker.ProcessMockFrame(f, queue));
        EXPECT_GE(tracker.GetLastLiveSiftPoints(), 40);
    }

    // 3. Clustered 2D SIFT in a single 4x4 cell -> rejected even if keypoint count is high
    {
        BenchmarkArCoreTracker tracker;
        const std::vector<Eigen::Vector4f> empty_ar;
        const Eigen::Matrix4f pose0 = Eigen::Matrix4f::Identity();
        EXPECT_FALSE(tracker.EvaluateKeyframeGates(
            AR_TRACKING_STATE_TRACKING,
            pose0,
            1'000'000'000LL,
            empty_ar,
            25,
            -1.0f,
            0,
            LiveSift2dStats{60, 1}));

        // Tier 2: 0 ARCore + 25 visible 3D SIFT + >=20 2D SIFT across >=3 cells -> accepted
        EXPECT_TRUE(tracker.EvaluateKeyframeGates(
            AR_TRACKING_STATE_TRACKING,
            pose0,
            1'100'000'000LL,
            empty_ar,
            25,
            -1.0f,
            25,
            LiveSift2dStats{22, 3}));
    }

    // 4. Auxiliary 3D SIFT frustum visibility ignores behind-camera points
    {
        BenchmarkArCoreTracker tracker;
        std::vector<Eigen::Vector4f> aux_pts;
        for (int i = 0; i < 30; ++i) {
            // In CV space at identity pose, +Z is forward and -Z is behind camera
            aux_pts.emplace_back(0.05f * static_cast<float>(i % 5 - 2), 0.0f, 1.0f, 0.8f);
            aux_pts.emplace_back(0.0f, 0.0f, -1.0f, 0.8f);  // behind camera
        }
        tracker.SetAuxiliaryWorldPoints(aux_pts);
        const Intrinsics K{200.0f, 200.0f, 120.0f, 90.0f, kW, kH};
        EXPECT_EQ(tracker.CountVisibleAuxiliaryPoints(Eigen::Matrix4f::Identity(), K), 30);
    }
}

}  // namespace
}  // namespace pocketscan

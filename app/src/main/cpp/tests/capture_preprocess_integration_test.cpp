#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

#include "arcore_tracker.h"
#include "image_preprocess_neon.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "test_helpers.h"

namespace pocketscan {
namespace {

TEST(CapturePreprocessIntegrationTest, LoadsCalibrationAndRgbManifestFromTableScene) {
    const auto scene_dir = GetTableSceneDir();
    ASSERT_FALSE(scene_dir.empty()) << "data/table_scene directory not found";

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    EXPECT_NEAR(calib.fx, 726.2874f, 1e-3f);
    EXPECT_NEAR(calib.fy, 726.2874f, 1e-3f);
    EXPECT_NEAR(calib.cx, 354.6497f, 1e-3f);
    EXPECT_NEAR(calib.cy, 186.4657f, 1e-3f);

    const auto manifest = LoadTableSceneRgbManifest(scene_dir);
    ASSERT_EQ(manifest.size(), 1116u);
    EXPECT_EQ(manifest.front().relative_rgb_path, "rgb/6352.529510.png");

    // Verify strictly increasing timestamps and ~27.1 Hz camera frame interval
    for (size_t i = 1; i < manifest.size(); ++i) {
        EXPECT_GT(manifest[i].timestamp_ns, manifest[i - 1].timestamp_ns);
        const double dt_sec = manifest[i].timestamp_sec - manifest[i - 1].timestamp_sec;
        EXPECT_GT(dt_sec, 0.010);
        EXPECT_LT(dt_sec, 0.100);
    }

    // Decode first PNG frame and bind dimensions to Intrinsics
    int w = 0;
    int h = 0;
    std::vector<uint8_t> rgb0;
    ASSERT_TRUE(DecodePngRgb888(scene_dir / manifest.front().relative_rgb_path, w, h, rgb0));
    EXPECT_EQ(w, 739);
    EXPECT_EQ(h, 458);
    EXPECT_EQ(rgb0.size(), static_cast<size_t>(739 * 458 * 3));

    calib.width = w;
    calib.height = h;

    // Verify scaling to Depth Anything V2 (384x384) and MiDaS (256x256)
    const Intrinsics k_384 = calib.ScaleTo(384, 384);
    EXPECT_EQ(k_384.width, 384);
    EXPECT_EQ(k_384.height, 384);
    EXPECT_NEAR(k_384.fx / 384.0f, calib.fx / 739.0f, 1e-6f);
    EXPECT_NEAR(k_384.fy / 384.0f, calib.fy / 458.0f, 1e-6f);
    EXPECT_NEAR(k_384.cx / 384.0f, calib.cx / 739.0f, 1e-6f);
    EXPECT_NEAR(k_384.cy / 384.0f, calib.cy / 458.0f, 1e-6f);

    const Intrinsics k_256 = calib.ScaleTo(256, 256);
    EXPECT_EQ(k_256.width, 256);
    EXPECT_EQ(k_256.height, 256);
    EXPECT_NEAR(k_256.fx / 256.0f, calib.fx / 739.0f, 1e-6f);
    EXPECT_NEAR(k_256.fy / 256.0f, calib.fy / 458.0f, 1e-6f);
}

TEST(CapturePreprocessIntegrationTest, Yuv420ToRgb888NeonMatchesScalarOnReal739x458Frames) {
    const auto scene_dir = GetTableSceneDir();
    ASSERT_FALSE(scene_dir.empty());
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 60);
    ASSERT_GE(manifest.size(), 51u);

    // Test frames 0 and 50 from data/table_scene (width=739 is 46*16 + 3, exercising both
    // 16-pixel SIMD chunks and the 3-pixel odd-width tail across all 458 scanlines)
    for (size_t frame_idx : {size_t{0}, size_t{50}}) {
        int w = 0;
        int h = 0;
        std::vector<uint8_t> gt_rgb;
        ASSERT_TRUE(DecodePngRgb888(scene_dir / manifest[frame_idx].relative_rgb_path, w, h, gt_rgb));
        ASSERT_EQ(w, 739);
        ASSERT_EQ(h, 458);

        // 1. Planar I420 with row stride padding
        const MockYuvImage yuv_i420 = ConvertRgb888ToMockI420(gt_rgb, w, h, /*pad_bytes=*/13);
        std::vector<uint8_t> rgb_neon(gt_rgb.size(), 0);
        std::vector<uint8_t> rgb_scalar(gt_rgb.size(), 0);

        Yuv420ToRgb888Neon(
            yuv_i420.y_plane.data(),
            yuv_i420.u_plane.data(),
            yuv_i420.v_plane.data(),
            w,
            h,
            yuv_i420.y_stride,
            yuv_i420.uv_stride,
            1,
            rgb_neon.data());

        Yuv420ToRgb888Scalar(
            yuv_i420.y_plane.data(),
            yuv_i420.u_plane.data(),
            yuv_i420.v_plane.data(),
            w,
            h,
            yuv_i420.y_stride,
            yuv_i420.uv_stride,
            1,
            rgb_scalar.data());

        EXPECT_EQ(rgb_neon, rgb_scalar);

        // Verify round-trip color fidelity against the original table_scene PNG
        double total_abs_err = 0.0;
        for (size_t i = 0; i < gt_rgb.size(); ++i) {
            total_abs_err += std::abs(static_cast<int>(rgb_neon[i]) - static_cast<int>(gt_rgb[i]));
        }
        const double mae = total_abs_err / static_cast<double>(gt_rgb.size());
        EXPECT_LT(mae, 4.0) << "Unexpectedly high YUV420 round-trip error on frame " << frame_idx;

        // 2. Semi-planar NV21 layout (interleaved VU, uv_pixel_stride = 2)
        const int uv_w = (w + 1) / 2;
        const int uv_h = (h + 1) / 2;
        std::vector<uint8_t> vu_interleaved(static_cast<size_t>(uv_w * 2 * uv_h), 128);
        for (int r = 0; r < uv_h; ++r) {
            for (int c = 0; c < uv_w; ++c) {
                vu_interleaved[static_cast<size_t>(r * (uv_w * 2) + c * 2 + 0)] =
                    yuv_i420.v_plane[static_cast<size_t>(r * yuv_i420.uv_stride + c)];
                vu_interleaved[static_cast<size_t>(r * (uv_w * 2) + c * 2 + 1)] =
                    yuv_i420.u_plane[static_cast<size_t>(r * yuv_i420.uv_stride + c)];
            }
        }

        std::vector<uint8_t> rgb_nv21_neon(gt_rgb.size(), 0);
        Yuv420ToRgb888Neon(
            yuv_i420.y_plane.data(),
            vu_interleaved.data() + 1,
            vu_interleaved.data(),
            w,
            h,
            yuv_i420.y_stride,
            uv_w * 2,
            2,
            rgb_nv21_neon.data());

        EXPECT_EQ(rgb_nv21_neon, rgb_scalar);
    }
}

TEST(CapturePreprocessIntegrationTest, ResizeAndNormalizeRgbNeonOnRealTableSceneFrames) {
    const auto scene_dir = GetTableSceneDir();
    ASSERT_FALSE(scene_dir.empty());
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 10);
    ASSERT_FALSE(manifest.empty());

    int src_w = 0;
    int src_h = 0;
    std::vector<uint8_t> src_rgb;
    ASSERT_TRUE(DecodePngRgb888(scene_dir / manifest[0].relative_rgb_path, src_w, src_h, src_rgb));

    constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

    for (const int target_dim : {384, 256}) {
        std::vector<float> norm_tensor(static_cast<size_t>(target_dim * target_dim * 3), 0.0f);
        std::vector<uint8_t> resized_rgb(static_cast<size_t>(target_dim * target_dim * 3), 0);

        ResizeAndNormalizeRgbNeon(
            src_rgb.data(),
            src_w,
            src_h,
            target_dim,
            target_dim,
            norm_tensor.data(),
            resized_rgb.data());

        float min_val = norm_tensor[0];
        float max_val = norm_tensor[0];
        double sum_val = 0.0;

        for (size_t i = 0; i < norm_tensor.size(); ++i) {
            const float v = norm_tensor[i];
            ASSERT_TRUE(std::isfinite(v));
            min_val = std::min(min_val, v);
            max_val = std::max(max_val, v);
            sum_val += v;

            // Verify consistency between normalized float tensor and resized uint8 RGB buffer
            const int ch = static_cast<int>(i % 3);
            const float expected_from_u8 =
                (static_cast<float>(resized_rgb[i]) / 255.0f - kMean[ch]) / kStd[ch];
            EXPECT_NEAR(v, expected_from_u8, 0.01f);
        }

        // Theoretical ImageNet bounds: min = (0 - 0.485)/0.229 = -2.118, max = (1 - 0.406)/0.225 = 2.640
        EXPECT_GE(min_val, -2.15f);
        EXPECT_LE(max_val, 2.66f);
        // Real tabletop scene must have substantial dynamic range across pixels
        EXPECT_GT(max_val - min_val, 2.0f);
    }
}

TEST(CapturePreprocessIntegrationTest, ArCoreTrackerKeyframeCaptureAndGatekeeperWithRealSequence) {
    const auto scene_dir = GetTableSceneDir();
    ASSERT_FALSE(scene_dir.empty());

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 12);
    ASSERT_EQ(manifest.size(), 12u);

    BenchmarkArCoreTracker tracker;
    LockFreeRingBuffer<KeyframePacket, 4> queue;

    Eigen::Matrix4f T_wa_initial = Eigen::Matrix4f::Identity();
    T_wa_initial.block<3, 1>(0, 3) = Eigen::Vector3f(0.0f, 0.0f, -0.6f);
    tracker.SetInitialAnchorPoseGl(T_wa_initial);

    const auto valid_pts = CreateMockPointCloud(40, 0.88f);
    std::vector<uint64_t> accepted_frame_ids;

    // Pre-decode first frame and convert to I420 so we test real 739x458 image data
    // while decoding additional frames on demand
    for (size_t i = 0; i < manifest.size(); ++i) {
        int w = 0;
        int h = 0;
        std::vector<uint8_t> rgb_png;
        ASSERT_TRUE(DecodePngRgb888(scene_dir / manifest[i].relative_rgb_path, w, h, rgb_png));
        const MockYuvImage yuv = ConvertRgb888ToMockI420(rgb_png, w, h);

        calib.width = w;
        calib.height = h;

        MockArFrameInput frame;
        frame.frame_id = static_cast<uint64_t>(i);
        frame.timestamp_ns = manifest[i].timestamp_ns;
        frame.tracking_state = AR_TRACKING_STATE_TRACKING;
        frame.cpu_intrinsics = calib;
        frame.y_ptr = yuv.y_plane.data();
        frame.u_ptr = yuv.u_plane.data();
        frame.v_ptr = yuv.v_plane.data();
        frame.y_row_stride = yuv.y_stride;
        frame.uv_row_stride = yuv.uv_stride;
        frame.uv_pixel_stride = 1;
        frame.world_pts = valid_pts;
        frame.has_anchor_pose = true;
        frame.T_wa_gl = T_wa_initial;

        // Trajectory design across the 12 real timestamps (~36.86 ms apart):
        //   i = 0: x = 0.00 m -> Accepted (#1)
        //   i = 1: x = 0.02 m -> Rejected (baseline 2 cm <= 5 cm)
        //   i = 2: x = 0.04 m -> Rejected (baseline 4 cm <= 5 cm)
        //   i = 3: x = 0.06 m -> Accepted (#2, baseline 6 cm > 5 cm)
        //   i = 4: x = 0.12 m, but sudden 6 deg rotation in 36.86 ms (~2.84 rad/s >= 1.2 rad/s)
        //          -> Rejected by Gate 2 (anti-blur)
        //   i = 5: x = 0.12 m, rotation settles (0 deg delta from i=4) -> Accepted (#3)
        //   i = 6: Tracking PAUSED -> Rejected by Gate 1
        //   i = 7: Tracking RESUMED with world origin drift (+0.5, -0.2, 0.1) and physical camera
        //          at x = 0.14 m (only 2 cm from i=5) -> Rejected by Gate 3 after relocalization
        //   i = 8..10: Small steps at x = 0.15, 0.16, 0.17 m -> Rejected by Gate 3
        //   i = 11: Physical camera at x = 0.19 m (7 cm from i=5) with drifted origin
        //          -> Accepted (#4) and relocalized to (0.19, 0, 0)
        Eigen::Vector3f cam_pos(0.02f * static_cast<float>(i), 0.0f, 0.0f);
        float yaw_deg = 0.0f;
        Eigen::Vector3f world_drift = Eigen::Vector3f::Zero();

        if (i == 4) {
            cam_pos.x() = 0.12f;
            yaw_deg = 6.0f;  // 6 deg in ~36.86 ms = 2.84 rad/s -> triggers Gate 2 blur rejection
        } else if (i == 5) {
            cam_pos.x() = 0.12f;
            yaw_deg = 6.0f;  // 0 deg change from frame 4 -> 0 rad/s, accepted!
        } else if (i == 6) {
            frame.tracking_state = AR_TRACKING_STATE_PAUSED;
        } else if (i >= 7) {
            world_drift = Eigen::Vector3f(0.5f, -0.2f, 0.1f);
            frame.T_wa_gl.block<3, 1>(0, 3) += world_drift;
            yaw_deg = 6.0f;
            cam_pos.x() = (i < 11) ? (0.12f + 0.01f * static_cast<float>(i - 5)) : 0.19f;
        }

        frame.T_wc_gl = Eigen::Matrix4f::Identity();
        frame.T_wc_gl.block<3, 3>(0, 0) =
            Eigen::AngleAxisf(yaw_deg * kPi / 180.0f, Eigen::Vector3f::UnitY()).toRotationMatrix();
        frame.T_wc_gl.block<3, 1>(0, 3) = cam_pos + world_drift;

        KeyframePacket captured;
        if (tracker.ProcessMockFrame(frame, queue, &captured)) {
            accepted_frame_ids.push_back(captured.frame_id);
            EXPECT_EQ(captured.rgb_full.size(), static_cast<size_t>(739 * 458 * 3));
            EXPECT_EQ(captured.cpu_intrinsics.width, 739);
            EXPECT_EQ(captured.cpu_intrinsics.height, 458);
            EXPECT_NEAR((captured.T_wc.block<3, 3>(0, 0).determinant()), 1.0f, 1e-5f);
            if (i == 11) {
                // Verify world_drift was removed by anchor relocalization
                EXPECT_NEAR(captured.T_wc(0, 3), 0.19f, 1e-5f);
                EXPECT_NEAR(captured.T_wc(1, 3), 0.0f, 1e-5f);
                EXPECT_NEAR(captured.T_wc(2, 3), 0.0f, 1e-5f);
            }
        }
    }

    const std::vector<uint64_t> expected_accepted = {0, 3, 5, 11};
    EXPECT_EQ(accepted_frame_ids, expected_accepted);
    EXPECT_EQ(tracker.GetAcceptedKeyframeCount(), 4u);
    EXPECT_EQ(queue.Size(), 4u);
}

TEST(CapturePreprocessIntegrationTest, ConcurrentCaptureAndPreprocessPipelineOnRealFrames) {
    const auto scene_dir = GetTableSceneDir();
    ASSERT_FALSE(scene_dir.empty());

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 8);
    ASSERT_EQ(manifest.size(), 8u);

    // Preload 8 real frames from data/table_scene into YUV420 buffers
    std::vector<MockYuvImage> yuv_frames;
    yuv_frames.reserve(manifest.size());
    for (const auto& entry : manifest) {
        int w = 0;
        int h = 0;
        std::vector<uint8_t> rgb;
        ASSERT_TRUE(DecodePngRgb888(scene_dir / entry.relative_rgb_path, w, h, rgb));
        yuv_frames.push_back(ConvertRgb888ToMockI420(rgb, w, h));
    }

    calib.width = yuv_frames[0].width;
    calib.height = yuv_frames[0].height;

    BenchmarkArCoreTracker tracker;
    LockFreeRingBuffer<KeyframePacket, 4> capture_to_depth_queue;
    std::atomic<bool> producer_finished{false};

    struct ProcessedKeyframeSummary {
        uint64_t frame_id = 0;
        int64_t timestamp_ns = 0;
        Intrinsics scaled_intrinsics{};
        float first_norm_pixel = 0.0f;
    };
    std::vector<ProcessedKeyframeSummary> processed;

    std::thread producer([&]() {
        const auto pts = CreateMockPointCloud(32, 0.9f);
        for (size_t i = 0; i < manifest.size(); ++i) {
            MockArFrameInput frame;
            frame.frame_id = static_cast<uint64_t>(i);
            frame.timestamp_ns = manifest[i].timestamp_ns;
            frame.tracking_state = AR_TRACKING_STATE_TRACKING;
            frame.T_wc_gl = Eigen::Matrix4f::Identity();
            // Move 6 cm per frame so every frame is a valid keyframe
            frame.T_wc_gl(0, 3) = 0.06f * static_cast<float>(i);
            frame.cpu_intrinsics = calib;
            frame.y_ptr = yuv_frames[i].y_plane.data();
            frame.u_ptr = yuv_frames[i].u_plane.data();
            frame.v_ptr = yuv_frames[i].v_plane.data();
            frame.y_row_stride = yuv_frames[i].y_stride;
            frame.uv_row_stride = yuv_frames[i].uv_stride;
            frame.uv_pixel_stride = 1;
            frame.world_pts = pts;

            tracker.ProcessMockFrame(frame, capture_to_depth_queue);
        }
        producer_finished.store(true, std::memory_order_release);
    });

    std::thread consumer([&]() {
        std::vector<float> norm_384(384 * 384 * 3, 0.0f);
        std::vector<uint8_t> rgb_384(384 * 384 * 3, 0);
        while (!producer_finished.load(std::memory_order_acquire) || !capture_to_depth_queue.Empty()) {
            KeyframePacket pkt;
            if (capture_to_depth_queue.TryPop(pkt)) {
                ResizeAndNormalizeRgbNeon(
                    pkt.rgb_full.data(),
                    pkt.cpu_intrinsics.width,
                    pkt.cpu_intrinsics.height,
                    384,
                    384,
                    norm_384.data(),
                    rgb_384.data());
                processed.push_back({
                    pkt.frame_id,
                    pkt.timestamp_ns,
                    pkt.cpu_intrinsics.ScaleTo(384, 384),
                    norm_384[0]});
            }
        }
    });

    producer.join();
    consumer.join();

    EXPECT_EQ(processed.size() + capture_to_depth_queue.DroppedCount(), manifest.size());
    EXPECT_FALSE(processed.empty());
    for (size_t i = 0; i < processed.size(); ++i) {
        EXPECT_EQ(processed[i].scaled_intrinsics.width, 384);
        EXPECT_EQ(processed[i].scaled_intrinsics.height, 384);
        EXPECT_TRUE(std::isfinite(processed[i].first_norm_pixel));
        if (i > 0) {
            EXPECT_GT(processed[i].frame_id, processed[i - 1].frame_id);
            EXPECT_GT(processed[i].timestamp_ns, processed[i - 1].timestamp_ns);
        }
    }
}

}  // namespace
}  // namespace pocketscan

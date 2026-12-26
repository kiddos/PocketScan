#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

#include "arcore_tracker.h"
#include "depth_estimator.h"
#include "image_preprocess_neon.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "metric_depth_aligner.h"
#include "test_helpers.h"

namespace pocketscan {
namespace {

TEST(DepthAlignmentIntegrationTest, DepthInferenceAndMetricAlignmentOnRealTableSceneFrames) {
    const auto scene_dir = GetTableSceneDir();
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(scene_dir.empty());
    ASSERT_FALSE(models_dir.empty());

    Intrinsics cpu_calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, cpu_calib));
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 5);
    ASSERT_EQ(manifest.size(), 5u);

    DepthEstimator estimator;
    ASSERT_TRUE(estimator.InitializeFromFile(
        (models_dir / "depth_anything_v2_small_fp16.tflite").string(),
        "/tmp/pocketscan_cache"));

    MetricDepthAligner aligner;
    constexpr int kDepthDim = 518;
    constexpr float kSimScale = 1.25f;
    constexpr float kSimShift = 0.30f;

    for (size_t frame_idx = 0; frame_idx < manifest.size(); ++frame_idx) {
        int src_w = 0;
        int src_h = 0;
        std::vector<uint8_t> rgb_full;
        ASSERT_TRUE(DecodePngRgb888(
            scene_dir / manifest[frame_idx].relative_rgb_path,
            src_w,
            src_h,
            rgb_full));

        cpu_calib.width = src_w;
        cpu_calib.height = src_h;
        const Intrinsics scaled_K = cpu_calib.ScaleTo(kDepthDim, kDepthDim);

        std::vector<float> pred_disparity;
        std::vector<uint8_t> resized_rgb;
        ASSERT_TRUE(estimator.PreprocessAndPredictDisparity(
            rgb_full.data(),
            src_w,
            src_h,
            pred_disparity,
            kDepthDim,
            kDepthDim,
            &resized_rgb));
        ASSERT_EQ(pred_disparity.size(), static_cast<size_t>(kDepthDim * kDepthDim));
        ASSERT_EQ(resized_rgb.size(), static_cast<size_t>(kDepthDim * kDepthDim * 3));

        // Camera pose moving 6 cm per frame along X
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc(0, 3) = 0.06f * static_cast<float>(frame_idx);

        // Generate 36 sparse ARCore 3D world feature points (with 20% outliers)
        std::vector<Eigen::Vector4f> world_pts;
        int pt_idx = 0;
        for (int gy = 0; gy < 6; ++gy) {
            for (int gx = 0; gx < 6; ++gx) {
                const float u = 32.0f + 38.0f * static_cast<float>(gx);
                const float v = 32.0f + 38.0f * static_cast<float>(gy);
                const float d_hat = MetricDepthAligner::BilinearSample(
                    pred_disparity.data(), kDepthDim, kDepthDim, u, v);
                float z_c = 1.0f / (kSimScale * d_hat + kSimShift);
                if (pt_idx % 5 == 4) {
                    z_c = 2.35f;  // 20% gross outliers
                }
                const Eigen::Vector3f p_c(
                    (u - scaled_K.cx) * z_c / scaled_K.fx,
                    (v - scaled_K.cy) * z_c / scaled_K.fy,
                    z_c);
                const Eigen::Vector3f p_w =
                    T_wc.block<3, 3>(0, 0) * p_c + T_wc.block<3, 1>(0, 3);
                world_pts.emplace_back(p_w.x(), p_w.y(), p_w.z(), 0.88f);
                ++pt_idx;
            }
        }

        std::vector<float> metric_depth(static_cast<size_t>(kDepthDim * kDepthDim), 0.0f);
        const ScaleShiftResult align_res = aligner.AlignDisparityToMetricDepth(
            pred_disparity.data(),
            kDepthDim,
            kDepthDim,
            scaled_K,
            T_wc,
            world_pts,
            metric_depth.data(),
            resized_rgb.data());

        ASSERT_TRUE(align_res.valid) << "Alignment failed on table_scene frame " << frame_idx;
        EXPECT_EQ(align_res.num_correspondences, 36u);
        EXPECT_NEAR(align_res.scale, kSimScale, 0.03f);
        EXPECT_NEAR(align_res.shift, kSimShift, 0.03f);

        int valid_depth_pixels = 0;
        for (float z : metric_depth) {
            ASSERT_TRUE(std::isfinite(z));
            if (z > 0.0f) {
                ++valid_depth_pixels;
                EXPECT_GE(z, 0.10f);
                EXPECT_LE(z, 3.00f);
            }
        }
        EXPECT_GT(valid_depth_pixels, (kDepthDim * kDepthDim) / 2);
    }
}

TEST(DepthAlignmentIntegrationTest, EndToEndMultiThreadCaptureToDepthToTsdfQueuePipeline) {
    const auto scene_dir = GetTableSceneDir();
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(scene_dir.empty());
    ASSERT_FALSE(models_dir.empty());

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 8);
    ASSERT_EQ(manifest.size(), 8u);

    // Preload 8 frames from data/table_scene
    struct PreloadedFrame {
        int width = 0;
        int height = 0;
        std::vector<uint8_t> y_plane;
        std::vector<uint8_t> u_plane;
        std::vector<uint8_t> v_plane;
    };
    std::vector<PreloadedFrame> frames(manifest.size());
    for (size_t i = 0; i < manifest.size(); ++i) {
        std::vector<uint8_t> rgb;
        ASSERT_TRUE(DecodePngRgb888(
            scene_dir / manifest[i].relative_rgb_path,
            frames[i].width,
            frames[i].height,
            rgb));
        const int w = frames[i].width;
        const int h = frames[i].height;
        frames[i].y_plane.resize(static_cast<size_t>(w * h));
        frames[i].u_plane.assign(static_cast<size_t>(((w + 1) / 2) * ((h + 1) / 2)), 128);
        frames[i].v_plane.assign(static_cast<size_t>(((w + 1) / 2) * ((h + 1) / 2)), 128);
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                const uint8_t* p = rgb.data() + static_cast<size_t>((r * w + c) * 3);
                frames[i].y_plane[static_cast<size_t>(r * w + c)] = static_cast<uint8_t>(
                    std::clamp(static_cast<int>(0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]), 0, 255));
            }
        }
    }

    calib.width = frames[0].width;
    calib.height = frames[0].height;

    BenchmarkArCoreTracker tracker;
    DepthEstimator depth_estimator;
    ASSERT_TRUE(depth_estimator.InitializeFromFile(
        (models_dir / "depth_anything_v2_small_fp16.tflite").string()));
    MetricDepthAligner aligner;

    LockFreeRingBuffer<KeyframePacket, 4> capture_to_depth_queue;
    LockFreeRingBuffer<MetricKeyframe, 4> depth_to_tsdf_queue;
    std::atomic<bool> capture_done{false};
    std::atomic<bool> depth_done{false};
    std::vector<MetricKeyframe> consumed_metric_keyframes;

    // Thread 1: ARCore Capture Worker (Step 1)
    std::thread ar_thread([&]() {
        for (size_t i = 0; i < manifest.size(); ++i) {
            MockArFrameInput frame;
            frame.frame_id = static_cast<uint64_t>(i);
            frame.timestamp_ns = manifest[i].timestamp_ns;
            frame.tracking_state = AR_TRACKING_STATE_TRACKING;
            frame.T_wc_gl = Eigen::Matrix4f::Identity();
            frame.T_wc_gl(0, 3) = 0.06f * static_cast<float>(i);
            frame.cpu_intrinsics = calib;
            frame.y_ptr = frames[i].y_plane.data();
            frame.u_ptr = frames[i].u_plane.data();
            frame.v_ptr = frames[i].v_plane.data();
            frame.y_row_stride = frames[i].width;
            frame.uv_row_stride = (frames[i].width + 1) / 2;
            frame.uv_pixel_stride = 1;

            // 30 valid 3D points in front of camera (OpenGL -Z -> CV +Z, OpenGL -Y -> CV +Y down)
            // Points lower in the image (y_w < 0 -> y_c > 0 -> larger v) are closer on the table
            const float x_cam = frame.T_wc_gl(0, 3);
            for (int py = 0; py < 5; ++py) {
                for (int px = 0; px < 6; ++px) {
                    const float x_w = x_cam + (static_cast<float>(px) - 2.5f) * 0.05f;
                    const float y_w = (2.0f - static_cast<float>(py)) * 0.04f;
                    const float z_w = -0.85f + 0.07f * static_cast<float>(py);
                    frame.world_pts.emplace_back(x_w, y_w, z_w, 0.90f);
                }
            }

            tracker.ProcessMockFrame(frame, capture_to_depth_queue);
        }
        capture_done.store(true, std::memory_order_release);
    });

    // Thread 2: Depth Inference & Metric Alignment Worker (Step 2 & Step 3)
    std::thread depth_thread([&]() {
        constexpr int kTargetDim = 384;
        std::vector<float> pred_disp;
        std::vector<uint8_t> resized_rgb;

        while (!capture_done.load(std::memory_order_acquire) || !capture_to_depth_queue.Empty()) {
            KeyframePacket pkt;
            if (capture_to_depth_queue.TryPop(pkt)) {
                ASSERT_TRUE(depth_estimator.PreprocessAndPredictDisparity(
                    pkt.rgb_full.data(),
                    pkt.cpu_intrinsics.width,
                    pkt.cpu_intrinsics.height,
                    pred_disp,
                    kTargetDim,
                    kTargetDim,
                    &resized_rgb));

                MetricKeyframe metric_kf;
                const ScaleShiftResult res = aligner.AlignKeyframePacket(
                    pkt,
                    pred_disp.data(),
                    resized_rgb.data(),
                    kTargetDim,
                    kTargetDim,
                    metric_kf);
                if (res.valid) {
                    depth_to_tsdf_queue.PushDropOldest(std::move(metric_kf));
                }
            }
        }
        depth_done.store(true, std::memory_order_release);
    });

    // Thread 3: TSDF Consumer Verification
    std::thread tsdf_thread([&]() {
        while (!depth_done.load(std::memory_order_acquire) || !depth_to_tsdf_queue.Empty()) {
            MetricKeyframe mkf;
            if (depth_to_tsdf_queue.TryPop(mkf)) {
                consumed_metric_keyframes.push_back(std::move(mkf));
            }
        }
    });

    ar_thread.join();
    depth_thread.join();
    tsdf_thread.join();

    ASSERT_FALSE(consumed_metric_keyframes.empty());
    for (size_t i = 0; i < consumed_metric_keyframes.size(); ++i) {
        const auto& mkf = consumed_metric_keyframes[i];
        EXPECT_EQ(mkf.depth_intrinsics.width, 384);
        EXPECT_EQ(mkf.depth_intrinsics.height, 384);
        EXPECT_EQ(mkf.rgb_aligned.size(), 384u * 384u * 3u);
        EXPECT_EQ(mkf.metric_depth_m.size(), 384u * 384u);
        if (i > 0) {
            EXPECT_GT(mkf.frame_id, consumed_metric_keyframes[i - 1].frame_id);
        }
    }
}

}  // namespace
}  // namespace pocketscan

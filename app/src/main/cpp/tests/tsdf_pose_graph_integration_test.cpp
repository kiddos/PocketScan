#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <thread>
#include <vector>

#include "arcore_tracker.h"
#include "depth_estimator.h"
#include "image_preprocess_neon.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "metric_depth_aligner.h"
#include "g2o_bundle_adjuster.h"
#include "loop_closure_icp_refiner.h"
#include "pose_graph.h"
#include "test_helpers.h"
#include "tsdf_volume_manager.h"

namespace pocketscan {
namespace {

TEST(TsdfPoseGraphIntegrationTest, MultiViewConsistencyAndRoiTsdfIntegrationOnRealTableSceneFrames) {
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
    TsdfVolumeManager tsdf_manager(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    // Set 3D ROI bounding box around the tabletop workspace in CV world coordinates
    tsdf_manager.SetRoiBoundingBox(-0.45f, -0.45f, 0.25f, 0.45f, 0.45f, 1.25f);
    tsdf_manager.SetMultiViewConsistencyEnabled(true);
    tsdf_manager.SetConsistencyWindowSize(2);
    tsdf_manager.SetMaxRelativeDepthDiff(0.05f);

    constexpr int kDepthDim = 518;
    constexpr float kSimScale = 1.25f;
    constexpr float kSimShift = 0.35f;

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

        // Camera translation along X (2 cm per frame so adjacent frames share high overlap)
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc(0, 3) = 0.02f * static_cast<float>(frame_idx);

        // Build 36 sparse ARCore 3D world feature points consistent with neural disparity
        std::vector<Eigen::Vector4f> world_pts;
        for (int gy = 0; gy < 6; ++gy) {
            for (int gx = 0; gx < 6; ++gx) {
                const float u = 32.0f + 38.0f * static_cast<float>(gx);
                const float v = 32.0f + 38.0f * static_cast<float>(gy);
                const float d_hat = MetricDepthAligner::BilinearSample(
                    pred_disparity.data(), kDepthDim, kDepthDim, u, v);
                const float z_c = 1.0f / (kSimScale * d_hat + kSimShift);
                const Eigen::Vector3f p_c(
                    (u - scaled_K.cx) * z_c / scaled_K.fx,
                    (v - scaled_K.cy) * z_c / scaled_K.fy,
                    z_c);
                const Eigen::Vector3f p_w =
                    T_wc.block<3, 3>(0, 0) * p_c + T_wc.block<3, 1>(0, 3);
                world_pts.emplace_back(p_w.x(), p_w.y(), p_w.z(), 0.90f);
            }
        }

        KeyframePacket pkt;
        pkt.frame_id = static_cast<uint64_t>(frame_idx);
        pkt.timestamp_ns = manifest[frame_idx].timestamp_ns;
        pkt.T_wc = T_wc;
        pkt.cpu_intrinsics = cpu_calib;
        pkt.rgb_full = std::move(rgb_full);
        pkt.world_pts = std::move(world_pts);

        MetricKeyframe metric_kf;
        const ScaleShiftResult align_res = aligner.AlignKeyframePacket(
            pkt,
            pred_disparity.data(),
            resized_rgb.data(),
            kDepthDim,
            kDepthDim,
            metric_kf);
        ASSERT_TRUE(align_res.valid);

        // On frame 2, inject a synthetic 25% depth hallucination patch in the center [118..137, 118..137]
        // and verify the multi-view consistency filter detects and masks it.
        if (frame_idx == 2) {
            for (int v = 118; v < 138; ++v) {
                for (int u = 118; u < 138; ++u) {
                    float& z_val = metric_kf.metric_depth_m[static_cast<size_t>(v * kDepthDim + u)];
                    if (z_val <= 0.15f || z_val > 1.10f) {
                        z_val = 0.65f;
                    }
                    z_val *= 1.25f;  // +25% depth spike (> 5% consistency threshold)
                }
            }
        }

        tsdf_manager.IntegrateKeyframe(metric_kf);

        if (frame_idx == 0) {
            EXPECT_EQ(tsdf_manager.GetSlidingWindowSize(), 1u);
            EXPECT_EQ(tsdf_manager.GetLastConsistencyRejectedPixels(), 0u);
        } else {
            EXPECT_EQ(tsdf_manager.GetSlidingWindowSize(), 2u);
        }
        if (frame_idx == 2) {
            EXPECT_GE(tsdf_manager.GetLastConsistencyRejectedPixels(), 100u);
        }
        EXPECT_GT(tsdf_manager.GetLastRoiAcceptedPixels(), 1000u);
    }

    EXPECT_EQ(tsdf_manager.GetIntegratedKeyframeCount(), 5);
    EXPECT_EQ(tsdf_manager.GetSlidingWindowSize(), 2u);
    EXPECT_GT(tsdf_manager.GetAllocatedBlockCount(), 0u);
    EXPECT_LT(tsdf_manager.GetAllocatedBytesEstimate(), 65u * 1024u * 1024u);

    // Export reconstructed table_scene surface mesh to .glb and .obj
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "pocketscan_table_scene_phase4";
    std::filesystem::create_directories(tmp_dir);
    const std::string glb_path = (tmp_dir / "table_scene_phase4.glb").string();
    const std::string obj_path = (tmp_dir / "table_scene_phase4.obj").string();

    const MeshExportResult export_res = tsdf_manager.ExtractAndExportMesh(glb_path, obj_path);
    ASSERT_TRUE(export_res.success) << export_res.error_message;
    EXPECT_GT(export_res.vertex_count, 50);
    EXPECT_GT(export_res.triangle_count, 50);
    EXPECT_TRUE(std::filesystem::exists(glb_path));
    EXPECT_TRUE(std::filesystem::exists(obj_path));
}

TEST(TsdfPoseGraphIntegrationTest, EndToEndMultiThreadCaptureToDepthToPoseGraphAndTsdfOnTableScene) {
    const auto scene_dir = GetTableSceneDir();
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(scene_dir.empty());
    ASSERT_FALSE(models_dir.empty());

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 6);
    ASSERT_EQ(manifest.size(), 6u);

    // Preload 6 real frames from data/table_scene into YUV_420_888 planes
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
    DepthEstimator depth_estimator;
    ASSERT_TRUE(depth_estimator.InitializeFromFile(
        (models_dir / "depth_anything_v2_small_fp16.tflite").string()));
    MetricDepthAligner aligner;
    PoseGraph pose_graph;
    LoopClosureIcpRefiner loop_refiner;
    G2oBundleAdjuster bundle_adjuster;
    TsdfVolumeManager tsdf_manager(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    // In ARCore GL->CV converted coordinates, T_wc_gl = Identity has CV camera looking along -Z_w
    tsdf_manager.SetRoiBoundingBox(-0.60f, -0.60f, -1.35f, 0.80f, 0.60f, -0.15f);

    LockFreeRingBuffer<KeyframePacket, 4> capture_to_depth_queue;
    LockFreeRingBuffer<MetricKeyframe, 4> depth_to_tsdf_queue;
    std::atomic<bool> capture_done{false};
    std::atomic<bool> depth_done{false};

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
            frame.y_ptr = yuv_frames[i].y_plane.data();
            frame.u_ptr = yuv_frames[i].u_plane.data();
            frame.v_ptr = yuv_frames[i].v_plane.data();
            frame.y_row_stride = yuv_frames[i].y_stride;
            frame.uv_row_stride = yuv_frames[i].uv_stride;
            frame.uv_pixel_stride = 1;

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
        constexpr int kTargetDim = 256;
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

    // Thread 3: Pose-Graph & TSDF Volumetric Integration Worker (Step 4)
    std::thread tsdf_thread([&]() {
        while (!depth_done.load(std::memory_order_acquire) || !depth_to_tsdf_queue.Empty()) {
            MetricKeyframe mkf;
            if (depth_to_tsdf_queue.TryPop(mkf)) {
                const size_t idx = pose_graph.AddMetricKeyframe(mkf);
                loop_refiner.ProcessNewKeyframe(pose_graph, idx);
                tsdf_manager.IntegrateKeyframe(mkf);
            }
        }
    });

    ar_thread.join();
    depth_thread.join();
    tsdf_thread.join();

    EXPECT_GE(tsdf_manager.GetIntegratedKeyframeCount(), 2);
    EXPECT_EQ(pose_graph.GetNodeCount(), static_cast<size_t>(tsdf_manager.GetIntegratedKeyframeCount()));
    EXPECT_GT(tsdf_manager.GetAllocatedBlockCount(), 0u);
    EXPECT_LE(tsdf_manager.GetSlidingWindowSize(), 2u);

    const PoseGraphOptimizationResult pg_res = bundle_adjuster.OptimizePoseGraph(pose_graph);
    EXPECT_TRUE(pg_res.converged);

    auto raw_mesh = tsdf_manager.ExtractTriangleMesh();
    ASSERT_NE(raw_mesh, nullptr);
    EXPECT_FALSE(raw_mesh->vertices_.empty());
    EXPECT_FALSE(raw_mesh->triangles_.empty());
}

}  // namespace
}  // namespace pocketscan

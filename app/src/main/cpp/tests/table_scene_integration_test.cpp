#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "arcore_tracker.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "mesh_reconstruction.h"
#include "metric_depth_aligner.h"
#include "g2o_bundle_adjuster.h"
#include "loop_closure_icp_refiner.h"
#include "pose_graph.h"
#include "sift_anchor_estimator.h"
#include "projective_icp.h"
#include "test_helpers.h"
#include "tsdf_volume_manager.h"

namespace pocketscan {
namespace {

constexpr float kDegToRad = kPi / 180.0f;

Eigen::Matrix4f ConvertCvPoseToGlPose(const Eigen::Matrix4f& T_wc_cv) {
    Eigen::Matrix4f T_wc_gl = T_wc_cv;
    T_wc_gl.col(1) = -T_wc_gl.col(1);
    T_wc_gl.col(2) = -T_wc_gl.col(2);
    return T_wc_gl;
}

float RotationErrorDeg(const Eigen::Matrix3f& R_a, const Eigen::Matrix3f& R_b) {
    const Eigen::Matrix3f R_diff = R_a.transpose() * R_b;
    const float cos_angle = std::clamp(0.5f * (R_diff.trace() - 1.0f), -1.0f, 1.0f);
    return std::acos(cos_angle) * (180.0f / kPi);
}

bool LoadAlignedTableSceneKeyframeFromCache(
    const std::filesystem::path& scene_dir,
    const std::filesystem::path& cache_dir,
    const std::string& model_key,
    const Intrinsics& base_calib,
    const TableScenePoseEntry& pose,
    size_t pose_idx,
    uint64_t frame_id,
    int64_t timestamp_ns,
    MetricDepthAligner& aligner,
    KeyframePacket& out_pkt,
    MetricKeyframe& out_mkf,
    ScaleShiftResult& out_align_res) {
    int src_w = 0;
    int src_h = 0;
    std::vector<uint8_t> rgb_full;
    if (!DecodePngRgb888(scene_dir / pose.relative_rgb_path, src_w, src_h, rgb_full)) {
        return false;
    }

    int target_w = 0;
    int target_h = 0;
    std::vector<float> pred_disp;
    if (!LoadCachedTableSceneDisparity(cache_dir, model_key, pose_idx, target_w, target_h, pred_disp)) {
        return false;
    }

    std::vector<uint8_t> resized_rgb;
    ResizeRgb888Bilinear(rgb_full.data(), src_w, src_h, target_w, target_h, resized_rgb);

    Intrinsics cpu_calib = base_calib;
    cpu_calib.width = src_w;
    cpu_calib.height = src_h;

    out_pkt = KeyframePacket{};
    out_pkt.frame_id = frame_id;
    out_pkt.timestamp_ns = timestamp_ns;
    out_pkt.T_wc = pose.T_wc_cv;
    out_pkt.cpu_intrinsics = cpu_calib;
    out_pkt.rgb_full = std::move(rgb_full);
    out_pkt.world_pts = LoadTableSceneSparsePoints(scene_dir, pose.relative_rgb_path);

    out_align_res = aligner.AlignKeyframePacket(
        out_pkt, pred_disp.data(), resized_rgb.data(), target_w, target_h, out_mkf);
    return true;
}

TEST(TableSceneIntegrationTest, FullLoopRealTrajectoryBaLoopClosureAndTsdfAccuracy) {
    const auto scene_dir = GetTableSceneDir();
    const auto cache_dir = GetTableSceneDepthCacheDir();
    if (scene_dir.empty()) {
        GTEST_SKIP() << "data/table_scene directory not found";
    }
    if (cache_dir.empty()) {
        GTEST_SKIP() << "Precomputed LiteRT depth cache not found. Run: "
                        "uv run python scripts/benchmark/prepare_table_scene_test_depth.py";
    }

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    Eigen::AlignedBox3f roi_box;
    if (!LoadTableSceneRoiBox(scene_dir, roi_box)) {
        GTEST_SKIP() << "Missing roi_box.txt in " << scene_dir;
    }
    const auto poses = LoadTableScenePoses(scene_dir);
    if (poses.size() < 40) {
        GTEST_SKIP() << "Insufficient poses in poses.txt";
    }
    std::vector<Eigen::Vector3f> sfm_pts;
    if (!LoadNpyFloat32Points3D(scene_dir / "sfm_points_metric.npy", sfm_pts)) {
        GTEST_SKIP() << "Missing or invalid sfm_points_metric.npy";
    }

    MetricDepthAligner aligner;
    auto align_cfg = aligner.GetConfig();
    align_cfg.enable_planar_tilt = true;
    aligner.SetConfig(align_cfg);

    BenchmarkArCoreTracker tracker;
    LockFreeRingBuffer<KeyframePacket, 4> capture_queue;
    PoseGraph pose_graph;
    LoopClosureIcpRefiner loop_refiner;
    G2oBundleAdjuster bundle_adjuster;
    TsdfVolumeManager tsdf(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    tsdf.SetRoiBoundingBox(roi_box);
    tsdf.SetMultiViewConsistencyEnabled(true);

    std::vector<size_t> selected_indices;
    const size_t stride = std::max<size_t>(1u, poses.size() / 20u);
    for (size_t i = 0; i < poses.size(); i += stride) {
        selected_indices.push_back(i);
    }
    selected_indices.push_back(0);
    selected_indices.push_back(1);

    std::vector<MetricKeyframe> aligned_keyframes;
    std::vector<float> frame_maes;

    for (size_t step_idx = 0; step_idx < selected_indices.size(); ++step_idx) {
        const size_t pose_idx = selected_indices[step_idx];
        const auto& pose = poses[pose_idx];
        int src_w = 0;
        int src_h = 0;
        std::vector<uint8_t> rgb_full;
        ASSERT_TRUE(DecodePngRgb888(scene_dir / pose.relative_rgb_path, src_w, src_h, rgb_full));

        calib.width = src_w;
        calib.height = src_h;
        const MockYuvImage yuv = ConvertRgb888ToMockI420(rgb_full, src_w, src_h);

        MockArFrameInput ar_input;
        ar_input.frame_id = static_cast<uint64_t>(step_idx);
        const bool is_closing_frame = (step_idx + 2 >= selected_indices.size());
        ar_input.timestamp_ns = is_closing_frame
            ? (poses.back().timestamp_ns +
               static_cast<int64_t>(step_idx + 3 - selected_indices.size()) * 5'000'000'000LL)
            : pose.timestamp_ns;
        ar_input.tracking_state = AR_TRACKING_STATE_TRACKING;
        ar_input.T_wc_gl = ConvertCvPoseToGlPose(pose.T_wc_cv);
        ar_input.cpu_intrinsics = calib;
        ar_input.y_ptr = yuv.y_plane.data();
        ar_input.u_ptr = yuv.u_plane.data();
        ar_input.v_ptr = yuv.v_plane.data();
        ar_input.y_row_stride = yuv.y_stride;
        ar_input.uv_row_stride = yuv.uv_stride;
        ar_input.uv_pixel_stride = yuv.uv_pixel_stride;
        ar_input.world_pts = LoadTableSceneSparsePoints(scene_dir, pose.relative_rgb_path);

        KeyframePacket pkt;
        const bool accepted = tracker.ProcessMockFrame(ar_input, capture_queue, &pkt);
        if (!accepted) {
            continue;
        }
        EXPECT_TRUE(pkt.T_wc.isApprox(pose.T_wc_cv, 1e-4f));

        int target_w = 0;
        int target_h = 0;
        std::vector<float> pred_disp;
        ASSERT_TRUE(LoadCachedTableSceneDisparity(
            cache_dir, "da2_518", pose_idx, target_w, target_h, pred_disp));

        std::vector<uint8_t> resized_rgb;
        ResizeRgb888Bilinear(pkt.rgb_full.data(), src_w, src_h, target_w, target_h, resized_rgb);

        MetricKeyframe mkf;
        const ScaleShiftResult align_res = aligner.AlignKeyframePacket(
            pkt, pred_disp.data(), resized_rgb.data(), target_w, target_h, mkf);
        if (!align_res.valid) {
            continue;
        }

        const float mae = ComputeAlignedDepthMaeAgainstSparsePoints(mkf, pkt.world_pts);
        if (std::isfinite(mae)) {
            frame_maes.push_back(mae);
        }

        if (is_closing_frame) {
            // Simulate accumulated VIO pose drift on loop return so LoopICP detects and corrects it.
            Eigen::Matrix4f T_drift = Eigen::Matrix4f::Identity();
            const Eigen::AngleAxisf r_drift(2.5f * kDegToRad, Eigen::Vector3f(0.2f, 1.0f, 0.1f).normalized());
            T_drift.block<3, 3>(0, 0) = r_drift.toRotationMatrix();
            T_drift.block<3, 1>(0, 3) = Eigen::Vector3f(0.025f, -0.015f, 0.015f);
            mkf.T_wc = mkf.T_wc * T_drift;
        }

        const size_t idx = pose_graph.AddMetricKeyframe(
            mkf, pkt.world_pts, align_res.scale, align_res.shift, pkt.world_pts.size());
        loop_refiner.ProcessNewKeyframe(pose_graph, idx);
        if (pose_graph.GetNodeCount() >= 5 && (pose_graph.GetNodeCount() % 5 == 0)) {
            bundle_adjuster.OptimizeSlidingWindow(pose_graph, 8, 8);
        }
        tsdf.IntegrateKeyframe(mkf);
        aligned_keyframes.push_back(std::move(mkf));
    }

    ASSERT_GE(aligned_keyframes.size(), 16u);
    ASSERT_FALSE(frame_maes.empty());
    std::sort(frame_maes.begin(), frame_maes.end());
    const float median_mae = frame_maes[frame_maes.size() / 2];
    EXPECT_LT(median_mae, 0.12f) << "Median aligned depth MAE against sparse_points too high";

    const PoseGraphOptimizationResult pg_res = bundle_adjuster.OptimizePoseGraph(pose_graph, 15);
    EXPECT_TRUE(pg_res.converged);
    EXPECT_GE(pose_graph.GetLoopClosureCount(), 1u);

    pose_graph.ApplyOptimizedPosesToKeyframes(aligned_keyframes);
    tsdf.Reset();
    tsdf.SetRoiBoundingBox(roi_box);
    tsdf.SetMultiViewConsistencyEnabled(true);
    for (const auto& kf : aligned_keyframes) {
        tsdf.IntegrateKeyframe(kf);
    }

    const std::filesystem::path out_dir =
        scene_dir.parent_path().parent_path() / "test-result" / "table_scene_integration" / "loop";
    std::filesystem::remove_all(out_dir);
    std::filesystem::create_directories(out_dir);
    const std::string glb_path = (out_dir / "loop_mesh.glb").string();
    const std::string obj_path = (out_dir / "loop_mesh.obj").string();

    const MeshExportResult export_res = tsdf.ExtractAndExportMesh(glb_path, obj_path);
    ASSERT_TRUE(export_res.success) << export_res.error_message;
    EXPECT_GT(export_res.vertex_count, 1000);
    EXPECT_GT(export_res.triangle_count, 1500);
    EXPECT_TRUE(std::filesystem::exists(glb_path));
    EXPECT_TRUE(std::filesystem::exists(obj_path));

    auto mesh = tsdf.ExtractTriangleMesh();
    ASSERT_NE(mesh, nullptr);
    const float median_sfm_dist =
        ComputeMedianSfmToMeshDistanceM(sfm_pts, roi_box, mesh->vertices_);
    EXPECT_LT(median_sfm_dist, 0.05f) << "Median SfM->Mesh distance exceeded 50 mm";
}

TEST(TableSceneIntegrationTest, SequentialGicpAndHybridRootSiftRecoversPosePerturbation) {
    const auto scene_dir = GetTableSceneDir();
    const auto cache_dir = GetTableSceneDepthCacheDir();
    if (scene_dir.empty()) {
        GTEST_SKIP() << "data/table_scene directory not found";
    }
    if (cache_dir.empty()) {
        GTEST_SKIP() << "Precomputed LiteRT depth cache not found. Run: "
                        "uv run python scripts/benchmark/prepare_table_scene_test_depth.py";
    }

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    const auto poses = LoadTableScenePoses(scene_dir);
    if (poses.size() < 8) {
        GTEST_SKIP() << "Insufficient poses in poses.txt";
    }

    MetricDepthAligner aligner;
    const std::vector<size_t> indices = {0, 2, 4, 6};
    std::vector<MetricKeyframe> keyframes;
    std::vector<OrganizedSurfaceCloud> clouds;

    for (size_t i = 0; i < indices.size(); ++i) {
        KeyframePacket pkt;
        MetricKeyframe mkf;
        ScaleShiftResult align_res;
        const size_t pose_idx = indices[i];
        const auto& pose = poses[pose_idx];
        ASSERT_TRUE(LoadAlignedTableSceneKeyframeFromCache(
            scene_dir, cache_dir, "da2_518", calib, pose, pose_idx,
            static_cast<uint64_t>(i), pose.timestamp_ns, aligner, pkt, mkf, align_res));
        ASSERT_TRUE(align_res.valid);

        OrganizedSurfaceCloud cloud = BuildOrganizedSurfaceCloud(mkf, /*max_dim=*/80);
        EXPECT_GE(cloud.valid_count, 100);
        EXPECT_GE(cloud.sift_keypoints.size(), 20u);
        clouds.push_back(std::move(cloud));
        keyframes.push_back(std::move(mkf));
    }

    IcpConfig icp_cfg;
    icp_cfg.use_plane_to_plane_gicp = true;
    icp_cfg.enable_relative_depth_scale = true;
    icp_cfg.enable_sift_visual_term = true;
    icp_cfg.prior_translation_reg = 0.01f;
    icp_cfg.prior_rotation_reg = 0.01f;

    Eigen::Matrix4f T_perturb = Eigen::Matrix4f::Identity();
    const Eigen::AngleAxisf rot_perturb(2.0f * kDegToRad, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized());
    T_perturb.block<3, 3>(0, 0) = rot_perturb.toRotationMatrix();
    T_perturb.block<3, 1>(0, 3) = Eigen::Vector3f(0.015f, -0.010f, 0.008f);

    int converged_count = 0;
    double sum_init_trans_err = 0.0;
    double sum_final_trans_err = 0.0;
    double sum_init_rot_err = 0.0;
    double sum_final_rot_err = 0.0;

    for (size_t i = 0; i + 1 < clouds.size(); ++i) {
        const Eigen::Matrix4f T_ij_gt = keyframes[i].T_wc.inverse() * keyframes[i + 1].T_wc;
        const Eigen::Matrix4f T_ij_prior = T_ij_gt * T_perturb;

        const IcpRefinementResult res =
            RefineRelativePoseProjectiveIcp(clouds[i], clouds[i + 1], T_ij_prior, icp_cfg);

        const float init_t_err = (T_ij_prior.block<3, 1>(0, 3) - T_ij_gt.block<3, 1>(0, 3)).norm();
        const float final_t_err = (res.T_ij.block<3, 1>(0, 3) - T_ij_gt.block<3, 1>(0, 3)).norm();
        const float init_r_err =
            RotationErrorDeg(T_ij_prior.block<3, 3>(0, 0), T_ij_gt.block<3, 3>(0, 0));
        const float final_r_err =
            RotationErrorDeg(res.T_ij.block<3, 3>(0, 0), T_ij_gt.block<3, 3>(0, 0));

        if (res.converged) {
            ++converged_count;
            EXPECT_GE(res.inlier_count, 40);
            EXPECT_GE(res.sift_inlier_count, 8);
            sum_init_trans_err += init_t_err;
            sum_final_trans_err += final_t_err;
            sum_init_rot_err += init_r_err;
            sum_final_rot_err += final_r_err;
        }
    }

    ASSERT_GE(converged_count, 2);
    EXPECT_LT(sum_final_trans_err / converged_count, sum_init_trans_err / converged_count);
    EXPECT_LT(sum_final_rot_err / converged_count, sum_init_rot_err / converged_count);
}

TEST(TableSceneIntegrationTest, TwoKeyframeIsolatedDriftRecovery) {
    const auto scene_dir = GetTableSceneDir();
    const auto cache_dir = GetTableSceneDepthCacheDir();
    if (scene_dir.empty()) {
        GTEST_SKIP() << "data/table_scene directory not found";
    }
    if (cache_dir.empty()) {
        GTEST_SKIP() << "Precomputed LiteRT depth cache not found. Run: "
                        "uv run python scripts/benchmark/prepare_table_scene_test_depth.py";
    }

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    const auto poses = LoadTableScenePoses(scene_dir);
    if (poses.size() < 4) {
        GTEST_SKIP() << "Insufficient poses in poses.txt";
    }

    MetricDepthAligner aligner;
    KeyframePacket pkt0, pkt1;
    MetricKeyframe kf0, kf1;
    ScaleShiftResult align0, align1;
    ASSERT_TRUE(LoadAlignedTableSceneKeyframeFromCache(
        scene_dir, cache_dir, "da2_518", calib, poses[0], 0,
        0, poses[0].timestamp_ns, aligner, pkt0, kf0, align0));
    ASSERT_TRUE(LoadAlignedTableSceneKeyframeFromCache(
        scene_dir, cache_dir, "da2_518", calib, poses[2], 2,
        1, poses[2].timestamp_ns, aligner, pkt1, kf1, align1));
    ASSERT_TRUE(align0.valid);
    ASSERT_TRUE(align1.valid);

    const OrganizedSurfaceCloud cloud0 = BuildOrganizedSurfaceCloud(kf0, /*max_dim=*/80);
    const OrganizedSurfaceCloud cloud1 = BuildOrganizedSurfaceCloud(kf1, /*max_dim=*/80);
    ASSERT_GE(cloud0.valid_count, 100);
    ASSERT_GE(cloud1.valid_count, 100);

    const Eigen::Matrix4f T_gt_01 = kf0.T_wc.inverse() * kf1.T_wc;

    struct DriftCase {
        const char* name;
        Eigen::Vector3f dt_m;
        float dr_deg;
        Eigen::Vector3f r_axis;
        float corr_dist_m;
        bool enable_ransac;
    };
    const std::vector<DriftCase> cases = {
        {"clean_0mm_0deg",     Eigen::Vector3f(0.0f, 0.0f, 0.0f),       0.0f, Eigen::Vector3f(0, 1, 0), 0.05f, false},
        {"pure_trans_15mm",    Eigen::Vector3f(0.010f, -0.008f, 0.008f),0.0f, Eigen::Vector3f(0, 1, 0), 0.08f, false},
        {"pure_rot_2.5deg",    Eigen::Vector3f(0.0f, 0.0f, 0.0f),       2.5f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized(), 0.08f, false},
        {"small_15mm_1.5deg",  Eigen::Vector3f(0.010f, -0.008f, 0.008f),1.5f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized(), 0.08f, false},
        {"med_35mm_3.5deg",    Eigen::Vector3f(0.022f, -0.018f, 0.020f),3.5f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized(), 0.14f, true},
        {"large_60mm_5.0deg",  Eigen::Vector3f(0.038f, -0.032f, 0.034f),5.0f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized(), 0.20f, true},
    };

    auto make_drifted_T01 = [&](const DriftCase& dc) -> Eigen::Matrix4f {
        Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
        if (dc.dr_deg > 0.0f) {
            P.block<3, 3>(0, 0) =
                Eigen::AngleAxisf(dc.dr_deg * kDegToRad, dc.r_axis).toRotationMatrix();
        }
        P.block<3, 1>(0, 3) = dc.dt_m;
        // Drift applied to keyframe 2 pose: T_wc_1_drifted = T_wc_0 * (P * T_gt_01)
        return P * T_gt_01;
    };

    auto pose_err = [](const Eigen::Matrix4f& T_est, const Eigen::Matrix4f& T_gt,
                       float& out_t_mm, float& out_r_deg) {
        const Eigen::Matrix4f E = T_est * T_gt.inverse();
        out_t_mm = E.block<3, 1>(0, 3).norm() * 1000.0f;
        out_r_deg = RotationErrorDeg(T_est.block<3, 3>(0, 0), T_gt.block<3, 3>(0, 0));
    };

    struct SolverSpec {
        const char* label;
        bool use_ceres;
        bool use_cauchy;
    };
    const std::vector<SolverSpec> solvers = {
        {"legacy",       false, false},
        {"ceres_huber",  true,  false},
        {"ceres_cauchy", true,  true},
    };

    std::printf("\n=== Isolated 2-Keyframe Drift Recovery (table_scene kf0 -> kf2, baseline=%.1fmm) ===\n",
                T_gt_01.block<3, 1>(0, 3).norm() * 1000.0f);
    std::printf("%-18s | %-12s | conv | t_err (mm)       | r_err (deg)      | inl  sift | rmse(mm)  spx    | sc\n",
                "Case", "Solver");
    std::printf("-------------------+--------------+------+------------------+------------------+-----------+------------------+-------\n");

    for (const auto& dc : cases) {
        const Eigen::Matrix4f T_prior = make_drifted_T01(dc);
        float init_t_mm = 0.0f, init_r_deg = 0.0f;
        pose_err(T_prior, T_gt_01, init_t_mm, init_r_deg);

        for (const auto& sp : solvers) {
            IcpConfig cfg;
            cfg.use_ceres_solver = sp.use_ceres;
            cfg.ceres_use_cauchy_loss = sp.use_cauchy;
            cfg.use_plane_to_plane_gicp = true;
            cfg.enable_relative_depth_scale = true;
            cfg.enable_sift_visual_term = true;
            cfg.sift_reproj_weight = 6.0;
            cfg.enable_sift_ransac = dc.enable_ransac;
            cfg.max_correspondence_dist_m = dc.corr_dist_m;
            cfg.prior_translation_reg = 0.05f;
            cfg.prior_rotation_reg = 0.05f;
            cfg.max_iterations = dc.enable_ransac ? 10 : 6;

            const IcpRefinementResult res =
                RefineRelativePoseProjectiveIcp(cloud0, cloud1, T_prior, cfg);
            float final_t_mm = init_t_mm, final_r_deg = init_r_deg;
            pose_err(res.T_ij, T_gt_01, final_t_mm, final_r_deg);

            std::printf("%-18s | %-12s |  %d   | %5.1f -> %5.1f   | %4.2f -> %4.2f     | %4d %4d | %5.2f->%5.2f %4.1f->%4.1f | %.4f\n",
                        dc.name, sp.label, res.converged ? 1 : 0,
                        init_t_mm, final_t_mm, init_r_deg, final_r_deg,
                        res.inlier_count, res.sift_inlier_count,
                        res.initial_rmse_m * 1000.0f, res.rmse_m * 1000.0f,
                        res.initial_sift_reproj_rmse_px, res.sift_reproj_rmse_px,
                        res.estimated_source_scale);

            if (sp.use_ceres && !sp.use_cauchy) {
                if (std::string(dc.name) == "clean_0mm_0deg") {
                    EXPECT_LT(final_t_mm, 5.0f) << dc.name;
                    EXPECT_LT(final_r_deg, 0.5f) << dc.name;
                } else {
                    EXPECT_TRUE(res.converged) << dc.name;
                    if (init_t_mm >= 10.0f) {
                        EXPECT_LT(final_t_mm, init_t_mm * 0.65f)
                            << dc.name << " failed to recover >=35% translation drift";
                    }
                    if (init_r_deg >= 1.0f) {
                        EXPECT_LT(final_r_deg, init_r_deg * 0.50f)
                            << dc.name << " failed to recover >=50% rotation drift";
                    }
                }
            }
        }
    }

    // Also test production LoopClosureIcpRefiner 2-keyframe acceptance on small drift (15mm/1.5deg)
    // and >20mm lateral translation drift (30mm) that requires the raised 50mm/5deg sequential delta cap.
    const std::vector<DriftCase> prod_cases = {
        cases[3],  // small_15mm_1.5deg
        {"trans_30mm_xy", Eigen::Vector3f(0.025f, -0.016f, 0.0f), 0.0f, Eigen::Vector3f(0, 1, 0), 0.08f, false},
    };
    for (const auto& dc : prod_cases) {
        MetricKeyframe kf1_drifted = kf1;
        kf1_drifted.T_wc = kf0.T_wc * make_drifted_T01(dc);

        PoseGraph graph;
        LoopClosureIcpRefiner refiner;
        const size_t idx0 = graph.AddMetricKeyframe(kf0, pkt0.world_pts, align0.scale, align0.shift, 30);
        refiner.ProcessNewKeyframe(graph, idx0);
        const size_t idx1 = graph.AddMetricKeyframe(kf1_drifted, pkt1.world_pts, align1.scale, align1.shift, 30);
        refiner.ProcessNewKeyframe(graph, idx1);

        const auto logs = refiner.GetIcpEdgeLogs();
        ASSERT_EQ(logs.size(), 1u);
        float init_t = 0.0f, init_r = 0.0f, final_t = 0.0f, final_r = 0.0f;
        pose_err(kf0.T_wc.inverse() * kf1_drifted.T_wc, T_gt_01, init_t, init_r);
        pose_err(logs[0].result.T_ij, T_gt_01, final_t, final_r);
        std::printf("\nProduction LoopClosureIcpRefiner (%s): accepted=%d reason=%s dt=%.1fmm dr=%.2fdeg t: %.1f->%.1fmm r: %.2f->%.2fdeg\n",
                    dc.name, logs[0].accepted ? 1 : 0, logs[0].reason.c_str(),
                    logs[0].result.delta_translation_m * 1000.0f, logs[0].result.delta_rotation_deg,
                    init_t, final_t, init_r, final_r);
        EXPECT_TRUE(logs[0].accepted) << dc.name << " reason=" << logs[0].reason;
        EXPECT_LT(final_t, init_t * 0.65f) << dc.name;
        if (init_r >= 1.0f) {
            EXPECT_LT(final_r, init_r * 0.50f) << dc.name;
        }
        if (std::string(dc.name) == "trans_30mm_xy") {
            EXPECT_GT(logs[0].result.delta_translation_m, 0.020f);
        }
    }
}

TEST(TableSceneIntegrationTest, TwoKeyframePerAxisAndComponentAblationInvestigation) {
    const auto scene_dir = GetTableSceneDir();
    const auto cache_dir = GetTableSceneDepthCacheDir();
    if (scene_dir.empty() || cache_dir.empty()) {
        GTEST_SKIP() << "table_scene data or depth cache not found";
    }

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    const auto poses = LoadTableScenePoses(scene_dir);
    if (poses.size() < 20) {
        GTEST_SKIP() << "Insufficient poses in poses.txt";
    }

    MetricDepthAligner aligner;
    auto load_cloud = [&](size_t pose_idx, uint64_t fid, MetricKeyframe& out_kf, OrganizedSurfaceCloud& out_cloud) {
        KeyframePacket pkt;
        ScaleShiftResult align_res;
        ASSERT_TRUE(LoadAlignedTableSceneKeyframeFromCache(
            scene_dir, cache_dir, "da2_518", calib, poses[pose_idx], pose_idx,
            fid, poses[pose_idx].timestamp_ns, aligner, pkt, out_kf, align_res));
        ASSERT_TRUE(align_res.valid);
        out_cloud = BuildOrganizedSurfaceCloud(out_kf, /*max_dim=*/80);
        ASSERT_GE(out_cloud.valid_count, 100);
    };

    // Find the closest cached loop-closure pair near pose 0 in the second half of the sequence
    size_t loop_idx = 6;
    float best_loop_dist = 1e9f;
    for (size_t k = poses.size() / 2; k < poses.size(); ++k) {
        int tw = 0, th = 0;
        std::vector<float> tmp_disp;
        if (!LoadCachedTableSceneDisparity(cache_dir, "da2_518", k, tw, th, tmp_disp)) {
            continue;
        }
        const float d = (poses[k].T_wc_cv.block<3, 1>(0, 3) - poses[0].T_wc_cv.block<3, 1>(0, 3)).norm();
        if (d < best_loop_dist) {
            best_loop_dist = d;
            loop_idx = k;
        }
    }

    MetricKeyframe kf0, kf2, kf6, kf_loop;
    OrganizedSurfaceCloud c0, c2, c6, c_loop;
    load_cloud(0, 0, kf0, c0);
    load_cloud(2, 1, kf2, c2);
    load_cloud(6, 2, kf6, c6);
    load_cloud(loop_idx, 3, kf_loop, c_loop);

    auto pose_err = [](const Eigen::Matrix4f& T_est, const Eigen::Matrix4f& T_gt,
                       float& out_t_mm, float& out_r_deg, Eigen::Vector3f& out_dt_mm) {
        const Eigen::Matrix4f E = T_est * T_gt.inverse();
        out_dt_mm = E.block<3, 1>(0, 3) * 1000.0f;
        out_t_mm = out_dt_mm.norm();
        out_r_deg = RotationErrorDeg(T_est.block<3, 3>(0, 0), T_gt.block<3, 3>(0, 0));
    };

    // 1. Per-axis drift isolation on kf0 -> kf2 (all 6 individual DOFs)
    struct AxisCase {
        const char* name;
        Eigen::Vector3f dt_m;
        float dr_deg;
        Eigen::Vector3f axis;
    };
    const std::vector<AxisCase> axis_cases = {
        {"tx_+15mm",   Eigen::Vector3f(0.015f, 0.0f, 0.0f), 0.0f, Eigen::Vector3f(1, 0, 0)},
        {"ty_+15mm",   Eigen::Vector3f(0.0f, 0.015f, 0.0f), 0.0f, Eigen::Vector3f(1, 0, 0)},
        {"tz_+15mm",   Eigen::Vector3f(0.0f, 0.0f, 0.015f), 0.0f, Eigen::Vector3f(1, 0, 0)},
        {"rx_pitch_2.5", Eigen::Vector3f::Zero(), 2.5f, Eigen::Vector3f(1, 0, 0)},
        {"ry_yaw_2.5",   Eigen::Vector3f::Zero(), 2.5f, Eigen::Vector3f(0, 1, 0)},
        {"rz_roll_2.5",  Eigen::Vector3f::Zero(), 2.5f, Eigen::Vector3f(0, 0, 1)},
        {"comb_15mm_1.5", Eigen::Vector3f(0.010f, -0.008f, 0.008f), 1.5f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized()},
        {"comb_35mm_3.5", Eigen::Vector3f(0.022f, -0.018f, 0.020f), 3.5f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized()},
    };

    struct AblationSpec {
        const char* name;
        bool use_ceres;
        bool use_cauchy;
        bool depth;
        bool gicp;
        bool sift;
        bool rel_scale;
        float prior_reg;
        double degen_w;
        bool ransac;
    };
    const std::vector<AblationSpec> ablations = {
        {"default_ceres",  true,  false, true,  true,  true,  true,  0.05f, 6.0, false},
        {"ceres_cauchy",   true,  true,  true,  true,  true,  true,  0.05f, 6.0, false},
        {"depth_only",     true,  false, true,  true,  false, true,  0.05f, 6.0, false},
        {"depth_p2pl",     true,  false, true,  false, false, true,  0.05f, 6.0, false},
        {"sift_only",      true,  false, false, true,  true,  true,  0.05f, 6.0, false},
        {"no_degen",       true,  false, true,  true,  true,  true,  0.05f, 0.0, false},
        {"weak_prior",     true,  false, true,  true,  true,  true,  0.005f,0.0, false},
        {"no_prior",       true,  false, true,  true,  true,  true,  0.0f,  0.0, false},
        {"6dof_no_scale",  true,  false, true,  true,  true,  false, 0.05f, 6.0, false},
        {"6dof_no_degen",  true,  false, true,  true,  true,  false, 0.005f,0.0, false},
        {"with_ransac",    true,  false, true,  true,  true,  true,  0.05f, 6.0, true},
    };

    const Eigen::Matrix4f T_gt_02 = kf0.T_wc.inverse() * kf2.T_wc;
    std::printf("\n=== [A] Per-Axis Drift Isolation on table_scene kf0 -> kf2 (baseline=%.1fmm) ===\n",
                T_gt_02.block<3, 1>(0, 3).norm() * 1000.0f);
    std::printf("%-14s | %-13s | c | t_err (mm)    | r_err (deg)  | residual_dt(x,y,z mm)     | dofs(d,s) | sc\n",
                "AxisCase", "Ablation");
    std::printf("---------------+---------------+---+---------------+--------------+---------------------------+-----------+-------\n");

    for (const auto& ac : axis_cases) {
        Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
        if (ac.dr_deg > 0.0f) {
            P.block<3, 3>(0, 0) = Eigen::AngleAxisf(ac.dr_deg * kDegToRad, ac.axis).toRotationMatrix();
        }
        P.block<3, 1>(0, 3) = ac.dt_m;
        const Eigen::Matrix4f T_prior = P * T_gt_02;
        float t0 = 0.0f, r0 = 0.0f;
        Eigen::Vector3f dt0_v;
        pose_err(T_prior, T_gt_02, t0, r0, dt0_v);

        // Run key ablations for every axis
        for (const auto& ab : ablations) {
            if (std::string(ac.name) != "ry_yaw_2.5" &&
                std::string(ac.name) != "tx_+15mm" &&
                std::string(ac.name) != "tz_+15mm" &&
                std::string(ac.name) != "comb_35mm_3.5" &&
                std::string(ab.name) != "default_ceres" &&
                std::string(ab.name) != "no_degen" &&
                std::string(ab.name) != "no_prior") {
                continue;
            }
            IcpConfig cfg;
            cfg.use_ceres_solver = ab.use_ceres;
            cfg.ceres_use_cauchy_loss = ab.use_cauchy;
            cfg.enable_depth_term = ab.depth;
            cfg.use_plane_to_plane_gicp = ab.gicp;
            cfg.enable_sift_visual_term = ab.sift;
            cfg.sift_reproj_weight = 6.0;
            cfg.enable_relative_depth_scale = ab.rel_scale;
            cfg.prior_translation_reg = ab.prior_reg;
            cfg.prior_rotation_reg = ab.prior_reg;
            cfg.degenerate_prior_weight = ab.degen_w;
            cfg.enable_sift_ransac = ab.ransac;
            cfg.max_correspondence_dist_m = (t0 > 20.0f) ? 0.14f : 0.08f;
            cfg.max_iterations = 10;

            const IcpRefinementResult res = RefineRelativePoseProjectiveIcp(c0, c2, T_prior, cfg);
            float t1 = t0, r1 = r0;
            Eigen::Vector3f dt1_v = dt0_v;
            pose_err(res.T_ij, T_gt_02, t1, r1, dt1_v);
            std::printf("%-14s | %-13s | %d | %4.1f -> %5.1f | %4.2f -> %4.2f | (%+5.1f,%+5.1f,%+5.1f) | %d(%d,%d)   | %.4f\n",
                        ac.name, ab.name, res.converged ? 1 : 0,
                        t0, t1, r0, r1, dt1_v.x(), dt1_v.y(), dt1_v.z(),
                        res.well_constrained_dofs, res.depth_well_constrained_dofs, res.sift_well_constrained_dofs,
                        res.estimated_source_scale);
        }
    }

    // 2. Multi-baseline comparison: kf0->kf2 (short), kf0->kf6 (medium), kf0->kf_loop (loop)
    struct PairSpec {
        const char* name;
        const MetricKeyframe* kf_a;
        const MetricKeyframe* kf_b;
        const OrganizedSurfaceCloud* cl_a;
        const OrganizedSurfaceCloud* cl_b;
    };
    const std::vector<PairSpec> pairs = {
        {"seq_kf0_kf2",  &kf0, &kf2,     &c0, &c2},
        {"mid_kf0_kf6",  &kf0, &kf6,     &c0, &c6},
        {"loop_kf0_end", &kf0, &kf_loop, &c0, &c_loop},
    };
    std::printf("\n=== [B] Multi-Baseline Pairs on table_scene (drift = 35mm / 3.5deg & 60mm / 5.0deg) ===\n");
    for (const auto& pr : pairs) {
        const Eigen::Matrix4f T_gt = pr.kf_a->T_wc.inverse() * pr.kf_b->T_wc;
        const float base_mm = T_gt.block<3, 1>(0, 3).norm() * 1000.0f;
        const float base_deg = RotationErrorDeg(T_gt.block<3, 3>(0, 0), Eigen::Matrix3f::Identity());
        for (const auto& [dlabel, dt_m, dr_deg] : std::vector<std::tuple<const char*, float, float>>{
                 {"0mm_0deg", 0.0f, 0.0f}, {"35mm_3.5deg", 0.035f, 3.5f}, {"60mm_5.0deg", 0.060f, 5.0f}}) {
            Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
            if (dr_deg > 0.0f) {
                P.block<3, 3>(0, 0) =
                    Eigen::AngleAxisf(dr_deg * kDegToRad, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized())
                        .toRotationMatrix();
            }
            P.block<3, 1>(0, 3) = Eigen::Vector3f(0.6f, -0.5f, 0.624f).normalized() * dt_m;
            const Eigen::Matrix4f T_prior = P * T_gt;
            float t0 = 0.0f, r0 = 0.0f;
            Eigen::Vector3f dt0_v;
            pose_err(T_prior, T_gt, t0, r0, dt0_v);

            for (const char* mode_name : {"default_ceres", "no_degen", "no_prior", "with_ransac"}) {
                const auto it = std::find_if(ablations.begin(), ablations.end(),
                    [&](const AblationSpec& a) { return std::string(a.name) == mode_name; });
                IcpConfig cfg;
                cfg.use_ceres_solver = true;
                cfg.enable_depth_term = it->depth;
                cfg.use_plane_to_plane_gicp = it->gicp;
                cfg.enable_sift_visual_term = it->sift;
                cfg.sift_reproj_weight = 6.0;
                cfg.enable_relative_depth_scale = it->rel_scale;
                cfg.prior_translation_reg = it->prior_reg;
                cfg.prior_rotation_reg = it->prior_reg;
                cfg.degenerate_prior_weight = it->degen_w;
                cfg.enable_sift_ransac = it->ransac;
                cfg.max_correspondence_dist_m = std::max(0.08f, dt_m * 3.0f);
                cfg.max_iterations = 10;

                const IcpRefinementResult res =
                    RefineRelativePoseProjectiveIcp(*pr.cl_a, *pr.cl_b, T_prior, cfg);
                float t1 = t0, r1 = r0;
                Eigen::Vector3f dt1_v;
                pose_err(res.T_ij, T_gt, t1, r1, dt1_v);
                std::printf("%-12s (b=%5.1fmm/%4.1fd) | %-11s | %-13s | c=%d | t:%4.1f->%5.1fmm r:%4.2f->%4.2fd | inl=%4d sift=%3d | rmse:%4.1f->%4.1f spx:%4.1f->%4.1f\n",
                            pr.name, base_mm, base_deg, dlabel, mode_name, res.converged ? 1 : 0,
                            t0, t1, r0, r1, res.inlier_count, res.sift_inlier_count,
                            res.initial_rmse_m * 1000.0f, res.rmse_m * 1000.0f,
                            res.initial_sift_reproj_rmse_px, res.sift_reproj_rmse_px);
            }
        }
    }
    EXPECT_GT(c0.valid_count, 100);
}

TEST(TableSceneIntegrationTest, ZeroArCoreSiftBootstrappingAndTrackingOnRealRgbFrames) {
    const auto scene_dir = GetTableSceneDir();
    const auto cache_dir = GetTableSceneDepthCacheDir();
    if (scene_dir.empty()) {
        GTEST_SKIP() << "data/table_scene directory not found";
    }
    if (cache_dir.empty()) {
        GTEST_SKIP() << "Precomputed LiteRT depth cache not found. Run: "
                        "uv run python scripts/benchmark/prepare_table_scene_test_depth.py";
    }

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    Eigen::AlignedBox3f roi_box;
    if (!LoadTableSceneRoiBox(scene_dir, roi_box)) {
        GTEST_SKIP() << "Missing roi_box.txt in " << scene_dir;
    }
    const auto poses = LoadTableScenePoses(scene_dir);
    if (poses.size() < 16) {
        GTEST_SKIP() << "Insufficient poses in poses.txt";
    }

    MetricDepthAligner aligner;
    PoseGraph pose_graph;
    SiftAnchorEstimator sift_estimator;
    TsdfVolumeManager tsdf(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    tsdf.SetRoiBoundingBox(roi_box);

    const std::vector<size_t> indices = {0, 2, 4, 6, 8, 10, 12, 14};
    int aligned_count = 0;
    int sift_triangulated_frames = 0;

    for (size_t i = 0; i < indices.size(); ++i) {
        const size_t pose_idx = indices[i];
        const auto& pose = poses[pose_idx];
        int src_w = 0;
        int src_h = 0;
        std::vector<uint8_t> rgb_full;
        ASSERT_TRUE(DecodePngRgb888(scene_dir / pose.relative_rgb_path, src_w, src_h, rgb_full));

        int target_w = 0;
        int target_h = 0;
        std::vector<float> pred_disp;
        ASSERT_TRUE(LoadCachedTableSceneDisparity(
            cache_dir, "da2_518", pose_idx, target_w, target_h, pred_disp));

        std::vector<uint8_t> resized_rgb;
        ResizeRgb888Bilinear(rgb_full.data(), src_w, src_h, target_w, target_h, resized_rgb);

        calib.width = src_w;
        calib.height = src_h;
        const Intrinsics scaled_K = calib.ScaleTo(target_w, target_h);

        KeyframePacket pkt;
        pkt.frame_id = static_cast<uint64_t>(i);
        pkt.timestamp_ns = pose.timestamp_ns;
        pkt.T_wc = pose.T_wc_cv;
        pkt.cpu_intrinsics = calib;
        pkt.rgb_full = std::move(rgb_full);
        // Empty world_pts to exercise zero-ARCore SIFT bootstrapping & triangulation.
        pkt.world_pts.clear();

        SiftAlignmentAnchors sift_anchors = sift_estimator.EstimateSiftMetricAnchors(
            pose_graph,
            resized_rgb.data(),
            target_w,
            target_h,
            scaled_K,
            pkt.T_wc,
            aligner.GetConfig().min_valid_depth_m,
            aligner.GetMaxValidDepthM());

        if (!sift_anchors.triangulated_world_pts.empty()) {
            ++sift_triangulated_frames;
        }

        MetricKeyframe mkf;
        const ScaleShiftResult align_res = aligner.AlignKeyframePacket(
            pkt,
            pred_disp.data(),
            resized_rgb.data(),
            target_w,
            target_h,
            mkf,
            &sift_anchors.triangulated_world_pts,
            &sift_anchors.matched_landmark_world_pts);

        if (!align_res.valid) {
            if (sift_anchors.extracted_2d_keypoints.size() >= 8) {
                sift_estimator.AddBootstrapSiftFrame(
                    pkt.frame_id,
                    pkt.T_wc,
                    scaled_K,
                    std::move(sift_anchors.extracted_2d_keypoints));
            }
            continue;
        }

        ++aligned_count;
        pose_graph.AddMetricKeyframe(
            mkf,
            sift_anchors.triangulated_world_pts,
            align_res.scale,
            align_res.shift,
            align_res.arcore_correspondences,
            &sift_anchors.extracted_2d_keypoints);
        tsdf.IntegrateKeyframe(mkf);
    }

    EXPECT_GE(sift_triangulated_frames, 2);
    EXPECT_GE(aligned_count, 4);
    EXPECT_GT(tsdf.GetAllocatedBlockCount(), 0u);

    const std::filesystem::path out_dir =
        scene_dir.parent_path().parent_path() / "test-result" / "table_scene_integration" / "zero_arcore_sift";
    std::filesystem::remove_all(out_dir);
    std::filesystem::create_directories(out_dir);
    const std::string glb_path = (out_dir / "sift_mesh.glb").string();
    const std::string obj_path = (out_dir / "sift_mesh.obj").string();

    const MeshExportResult export_res = tsdf.ExtractAndExportMesh(glb_path, obj_path);
    ASSERT_TRUE(export_res.success) << export_res.error_message;
    EXPECT_GT(export_res.vertex_count, 300);
    EXPECT_GT(export_res.triangle_count, 300);
    EXPECT_TRUE(std::filesystem::exists(glb_path));
    EXPECT_TRUE(std::filesystem::exists(obj_path));
}

TEST(TableSceneIntegrationTest, MultiModelLiteRtInferenceAndAlignmentConsistency) {
    const auto scene_dir = GetTableSceneDir();
    const auto cache_dir = GetTableSceneDepthCacheDir();
    if (scene_dir.empty()) {
        GTEST_SKIP() << "data/table_scene directory not found";
    }
    if (cache_dir.empty()) {
        GTEST_SKIP() << "Precomputed LiteRT depth cache not found. Run: "
                        "uv run python scripts/benchmark/prepare_table_scene_test_depth.py";
    }

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    const auto poses = LoadTableScenePoses(scene_dir);
    if (poses.size() < 85) {
        GTEST_SKIP() << "Insufficient poses in poses.txt";
    }

    const std::vector<const char*> model_keys = {
        "da2_518",
        "distill_any_depth_518",
        "moge_2_vits",
    };
    const std::vector<size_t> frame_indices = {0, 40, 80};
    int tested_models = 0;

    for (const char* model_key : model_keys) {
        if (!std::filesystem::exists(cache_dir / model_key / "manifest.txt")) {
            continue;
        }
        ++tested_models;
        std::vector<float> maes;

        for (size_t idx : frame_indices) {
            MetricDepthAligner aligner;
            const auto& pose = poses[idx];
            int src_w = 0;
            int src_h = 0;
            std::vector<uint8_t> rgb_full;
            ASSERT_TRUE(DecodePngRgb888(scene_dir / pose.relative_rgb_path, src_w, src_h, rgb_full));

            int target_w = 0;
            int target_h = 0;
            std::vector<float> pred_disp;
            ASSERT_TRUE(LoadCachedTableSceneDisparity(
                cache_dir, model_key, idx, target_w, target_h, pred_disp))
                << model_key << " frame " << idx;

            double sum = 0.0;
            double sq_sum = 0.0;
            size_t positive_count = 0;
            for (float d : pred_disp) {
                ASSERT_TRUE(std::isfinite(d));
                if (d > 0.0f) {
                    ++positive_count;
                    sum += d;
                    sq_sum += static_cast<double>(d) * static_cast<double>(d);
                }
            }
            ASSERT_GT(positive_count, pred_disp.size() / 4u) << model_key;
            const double mean = sum / static_cast<double>(positive_count);
            const double var = std::max(0.0, sq_sum / static_cast<double>(positive_count) - mean * mean);
            EXPECT_GT(std::sqrt(var), 1e-3) << "Degenerate disparity output for " << model_key;

            std::vector<uint8_t> resized_rgb;
            ResizeRgb888Bilinear(rgb_full.data(), src_w, src_h, target_w, target_h, resized_rgb);

            calib.width = src_w;
            calib.height = src_h;

            KeyframePacket pkt;
            pkt.frame_id = static_cast<uint64_t>(idx);
            pkt.timestamp_ns = pose.timestamp_ns;
            pkt.T_wc = pose.T_wc_cv;
            pkt.cpu_intrinsics = calib;
            pkt.rgb_full = std::move(rgb_full);
            pkt.world_pts = LoadTableSceneSparsePoints(scene_dir, pose.relative_rgb_path);

            MetricKeyframe mkf;
            const ScaleShiftResult align_res = aligner.AlignKeyframePacket(
                pkt, pred_disp.data(), resized_rgb.data(), target_w, target_h, mkf);
            EXPECT_TRUE(align_res.valid) << model_key << " frame " << idx;
            EXPECT_GT(align_res.scale, 0.0f) << model_key << " frame " << idx;

            const float mae = ComputeAlignedDepthMaeAgainstSparsePoints(mkf, pkt.world_pts);
            if (std::isfinite(mae)) {
                maes.push_back(mae);
            }
        }

        ASSERT_FALSE(maes.empty()) << model_key;
        std::sort(maes.begin(), maes.end());
        EXPECT_LT(maes[maes.size() / 2], 0.12f) << "High depth MAE for " << model_key;
    }

    if (tested_models == 0) {
        GTEST_SKIP() << "No precomputed LiteRT model caches found in " << cache_dir;
    }
}

TEST(TableSceneIntegrationTest, MeshPostProcessingAndReconstructionModesOnTableSceneTsdf) {
    const auto scene_dir = GetTableSceneDir();
    const auto cache_dir = GetTableSceneDepthCacheDir();
    if (scene_dir.empty()) {
        GTEST_SKIP() << "data/table_scene directory not found";
    }
    if (cache_dir.empty()) {
        GTEST_SKIP() << "Precomputed LiteRT depth cache not found. Run: "
                        "uv run python scripts/benchmark/prepare_table_scene_test_depth.py";
    }

    Intrinsics calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, calib));
    Eigen::AlignedBox3f roi_box;
    if (!LoadTableSceneRoiBox(scene_dir, roi_box)) {
        GTEST_SKIP() << "Missing roi_box.txt in " << scene_dir;
    }
    const auto poses = LoadTableScenePoses(scene_dir);
    if (poses.size() < 20) {
        GTEST_SKIP() << "Insufficient poses in poses.txt";
    }

    MetricDepthAligner aligner;
    TsdfVolumeManager tsdf(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    tsdf.SetRoiBoundingBox(roi_box);
    tsdf.SetMultiViewConsistencyEnabled(true);

    const size_t stride = std::max<size_t>(1u, poses.size() / 10u);
    int integrated = 0;
    for (size_t i = 0; i < poses.size() && integrated < 10; i += stride) {
        KeyframePacket pkt;
        MetricKeyframe mkf;
        ScaleShiftResult align_res;
        const auto& pose = poses[i];
        ASSERT_TRUE(LoadAlignedTableSceneKeyframeFromCache(
            scene_dir, cache_dir, "da2_518", calib, pose, i,
            static_cast<uint64_t>(integrated), pose.timestamp_ns, aligner, pkt, mkf, align_res));
        if (align_res.valid) {
            tsdf.IntegrateKeyframe(mkf);
            ++integrated;
        }
    }
    ASSERT_GE(integrated, 6);

    const std::filesystem::path out_dir =
        scene_dir.parent_path().parent_path() / "test-result" / "table_scene_integration" / "mesh_modes";
    std::filesystem::remove_all(out_dir);
    std::filesystem::create_directories(out_dir);

    auto run_export = [&](const char* tag, const TsdfPostProcessConfig& pp_cfg) -> MeshExportResult {
        tsdf.SetPostProcessConfig(pp_cfg);
        const std::string glb = (out_dir / (std::string(tag) + ".glb")).string();
        const std::string obj = (out_dir / (std::string(tag) + ".obj")).string();
        MeshExportResult res = tsdf.ExtractAndExportMesh(glb, obj);
        EXPECT_TRUE(res.success) << tag << ": " << res.error_message;
        EXPECT_GT(res.vertex_count, 300) << tag;
        EXPECT_GT(res.triangle_count, 300) << tag;
        EXPECT_TRUE(std::filesystem::exists(glb)) << tag;
        EXPECT_TRUE(std::filesystem::exists(obj)) << tag;
        return res;
    };

    TsdfPostProcessConfig taubin_cfg;
    taubin_cfg.smoothing_mode = MeshSmoothingMode::kTaubin;
    taubin_cfg.export_options.mode = MeshExportMode::kStandardTsdf;
    const MeshExportResult std_res = run_export("taubin_std", taubin_cfg);

    TsdfPostProcessConfig bilap_cfg;
    bilap_cfg.smoothing_mode = MeshSmoothingMode::kBiLaplacian;
    bilap_cfg.export_options.mode = MeshExportMode::kStandardTsdf;
    run_export("bilaplacian_std", bilap_cfg);

    TsdfPostProcessConfig sd_cfg;
    sd_cfg.smoothing_mode = MeshSmoothingMode::kSdNormalFilter;
    sd_cfg.export_options.mode = MeshExportMode::kStandardTsdf;
    run_export("sd_std", sd_cfg);

    TsdfPostProcessConfig tabletop_cfg;
    tabletop_cfg.export_options.mode = MeshExportMode::kTabletopSolid;
    tabletop_cfg.export_options.poisson_depth = 7;
    tabletop_cfg.export_options.auto_remove_tabletop = true;
    const MeshExportResult tabletop_res = run_export("tabletop_solid", tabletop_cfg);
    EXPECT_TRUE(tabletop_res.is_watertight);
    EXPECT_EQ(tabletop_res.boundary_edge_count, 0);

    TsdfPostProcessConfig shell_cfg;
    shell_cfg.export_options.mode = MeshExportMode::kSolidifiedShell;
    shell_cfg.export_options.shell_thickness_mm = 12.0f;
    shell_cfg.export_options.shell_closing_radius_mm = 6.0f;
    const MeshExportResult shell_res = run_export("solidified_shell", shell_cfg);
    EXPECT_TRUE(shell_res.is_watertight);
    EXPECT_EQ(shell_res.boundary_edge_count, 0);

    TsdfPostProcessConfig cutaway_cfg;
    cutaway_cfg.export_options.mode = MeshExportMode::kCutawaySolid;
    cutaway_cfg.export_options.cutaway_padding_mm = 20.0f;
    cutaway_cfg.export_options.cutaway_seal_pinholes = true;
    const MeshExportResult cutaway_res = run_export("cutaway_solid", cutaway_cfg);
    EXPECT_TRUE(cutaway_res.is_watertight);
    EXPECT_EQ(cutaway_res.boundary_edge_count, 0);
    (void)std_res;
}

}  // namespace
}  // namespace pocketscan

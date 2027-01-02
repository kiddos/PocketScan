#pragma once

#include <Eigen/Dense>
#include <vector>

#include "keyframe_packet.h"
#include "sift_features.h"

namespace pocketscan {

struct OrganizedSurfaceCloud {
    Intrinsics intrinsics{};
    std::vector<Eigen::Vector3f> points_c;
    std::vector<Eigen::Vector3f> normals_c;
    int valid_count = 0;

    Intrinsics sift_intrinsics{};
    std::vector<SiftKeypoint> sift_keypoints;
};

struct IcpConfig {
    // Cloud and correspondence gates
    bool enable_depth_term = true;
    int min_cloud_points = 60;
    int min_iter_inliers = 35;
    int min_final_inliers = 40;
    int min_fine_compare_inliers = 60;
    float max_correspondence_dist_m = 0.08f;
    float fine_gate_m = 0.045f;
    float max_plane_err_ratio = 0.85f;
    float min_normal_dot = 0.65f;
    double huber_delta_m = 0.01;

    // Iteration schedule and VIO prior regularization
    int max_iterations = 8;
    int coarse_iterations = 3;
    int coarse_min_total_iterations = 5;
    int coarse_step = 2;
    float prior_translation_reg = 0.02f;
    float prior_rotation_reg = 0.02f;

    // Degeneracy-aware eigen-regularization
    double lambda_degenerate = 0.04;
    double degenerate_prior_weight = 1.0;
    double min_range_scale_m = 0.2;
    double max_range_scale_m = 2.0;
    double damping_eps = 1e-4;

    // Step limits and convergence/verification gates
    double max_step_translation_m = 0.08;
    double max_step_rotation_rad = 0.25;
    double convergence_delta_norm = 1e-5;
    double max_final_rmse_m = 0.030;
    double min_coarse_inlier_retention = 0.70;
    double min_fine_inlier_retention = 0.80;
    double max_coarse_rmse_ratio = 1.02;

    // Hybrid VLFeat SIFT 2D reprojection term (complements depth ICP on lateral/yaw DOFs)
    bool enable_sift_visual_term = true;
    double sift_reproj_weight = 6.0;
    double sift_huber_px = 3.0;
    double sift_coarse_gate_px = 90.0;
    double sift_fine_gate_px = 10.0;
    double max_final_sift_rmse_px = 6.0;
    double min_sift_inlier_retention = 0.70;
    double max_sift_coarse_rmse_ratio = 1.05;
    double sift_inlier_ramp_count = 30.0;
    float sift_lowe_ratio = 0.75f;
    int sift_min_matches = 8;

    // 3-point Kabsch RANSAC with symmetric 2D reprojection scoring (AC-RANSAC NFA or MSAC)
    bool enable_sift_ransac = false;
    bool use_ac_ransac = true;
    double ac_ransac_max_error_px = 16.0;
    int sift_ransac_iterations = 120;
    double sift_ransac_inlier_px = 6.0;
    double sift_ransac_max_delta_t_m = 0.20;
    double sift_ransac_max_delta_r_deg = 20.0;
    int sift_ransac_min_warmstart_inliers = 12;
    float sift_ransac_min_depth_weight = 0.4f;
    size_t sift_ransac_min_clean_pool = 6;
    double sift_ransac_msac_improve_ratio = 0.85;
    double sift_ransac_ac_nfa_improve_margin = 0.5;
    unsigned int sift_ransac_seed = 42;

    // Verification slack when SIFT strongly improves alignment
    double sift_strong_improve_ratio = 0.85;
    double sift_strong_inlier_ret_scale = 0.85;
    double sift_strong_coarse_rmse_ratio = 1.25;
    double coarse_rmse_slack_m = 0.0002;

    // Plane-to-plane Generalized ICP (GICP, Segal et al. / g2o::EdgeGICP)
    bool use_plane_to_plane_gicp = true;
    double gicp_plane_epsilon = 0.01;

    // 7-DOF joint relative depth scale nuisance parameter (absorbs monocular scale jitter)
    bool enable_relative_depth_scale = true;
    double prior_scale_reg = 0.01;
    double max_relative_scale_deviation = 0.15;

    // Nonlinear solver backend (Ceres Trust-Region LM vs legacy hand-rolled Gauss-Newton)
    bool use_ceres_solver = true;
    bool ceres_use_cauchy_loss = true;
    int ceres_inner_iterations = 6;
    double ceres_function_tolerance = 1e-7;
    double ceres_gradient_tolerance = 1e-9;
    double ceres_parameter_tolerance = 1e-7;

    // Depth validity bounds for ICP correspondences
    float min_icp_depth_m = 0.08f;
    float max_icp_depth_m = 4.50f;
};

struct SequentialIcpConfig {
    bool enabled = true;
    bool enable_loop_icp = true;
    bool enable_depth_term = true;
    bool enable_sift_verified_acceptance = true;
    bool use_plane_to_plane_gicp = true;
    bool enable_relative_depth_scale = true;
    bool use_ceres_solver = true;
    bool ceres_use_cauchy_loss = true;
    bool enable_sift_ransac = false;
    bool enable_loop_sift_ransac = true;
    bool use_ac_ransac = true;
    float sift_reproj_weight = 6.0f;
    int min_cloud_points = 60;
    float min_covisibility = 0.25f;
    float max_correspondence_dist_m = 0.05f;
    float prior_translation_reg = 0.05f;
    float prior_rotation_reg = 0.05f;
    int max_iterations = 6;
    int min_inliers = 100;
    int min_sift_seq_inliers = 12;
    int sift_verified_min_depth_inliers = 60;
    int min_well_constrained_dofs = 3;
    float max_rmse_m = 0.005f;
    float max_sift_rmse_px = 3.0f;
    float min_sift_rmse_drop_px = 1.0f;
    float max_same_gate_rmse_ratio = 0.70f;
    float sift_verified_max_depth_ratio = 1.02f;
    float max_delta_translation_m = 0.050f;
    float max_delta_rotation_deg = 5.0f;
    int loop_min_sift_inliers = 12;
    float loop_max_sift_rmse_px = 4.0f;
    float loop_sift_max_delta_translation_m = 0.15f;
    float loop_sift_max_delta_rotation_deg = 12.0f;
    int loop_visual_veto_min_raw_matches = 8;
    int loop_visual_veto_max_inliers = 4;
    int min_sift_well_constrained_dofs = 2;
    float loop_covisibility_tie_epsilon = 0.05f;
    int loop_min_cloud_points = 60;
    float loop_min_correspondence_dist_m = 0.10f;
    float loop_prior_translation_reg = 0.015f;
    float loop_prior_rotation_reg = 0.015f;
    int loop_max_iterations = 10;
    int loop_min_depth_inliers = 60;
    int loop_min_well_constrained_dofs = 3;
    float loop_max_depth_rmse_m = 0.015f;
    float loop_max_same_gate_rmse_ratio = 0.75f;
    float loop_max_delta_translation_m = 0.05f;
    float loop_max_delta_rotation_deg = 8.0f;
    float loop_unrefined_edge_weight = 3.0f;
    float loop_refined_edge_weight = 0.5f;
    float edge_weight = 1.5f;
    float min_icp_depth_m = 0.08f;
};

struct IcpRefinementResult {
    bool converged = false;
    Eigen::Matrix4f T_ij = Eigen::Matrix4f::Identity();
    int inlier_count = 0;
    int sift_raw_matches = 0;
    int sift_inlier_count = 0;
    int well_constrained_dofs = 0;
    int depth_well_constrained_dofs = 0;
    int sift_well_constrained_dofs = 0;
    float initial_rmse_m = 0.0f;
    float rmse_m = 0.0f;
    float initial_sift_reproj_rmse_px = 0.0f;
    float sift_reproj_rmse_px = 0.0f;
    float same_gate_rmse_ratio = 1.0f;
    float sift_same_gate_rmse_ratio = 1.0f;
    float delta_translation_m = 0.0f;
    float delta_rotation_deg = 0.0f;
    float estimated_source_scale = 1.0f;
    bool has_term_step_comparison = false;
    float depth_step_t_mm = 0.0f;
    float depth_step_r_deg = 0.0f;
    float sift_step_t_mm = 0.0f;
    float sift_step_r_deg = 0.0f;
    float depth_sift_step_t_cos = 0.0f;
    float depth_sift_step_r_cos = 0.0f;
};

struct IcpPairTermDiagnostics {
    int depth_inliers = 0;
    float depth_rmse_mm = 0.0f;
    float depth_signed_mean_mm = 0.0f;
    int depth_dofs = 0;
    int sift_raw_matches = 0;
    int sift_inliers = 0;
    float sift_rmse_px = 0.0f;
    int sift_dofs = 0;
};

/**
 * Builds a compact organized camera-space surface point + normal cloud from a
 * metric keyframe for projective point-to-plane ICP registration.
 */
OrganizedSurfaceCloud BuildOrganizedSurfaceCloud(
    const MetricKeyframe& keyframe,
    int max_dim = 80,
    const std::vector<SiftKeypoint>* precomputed_2d_sift = nullptr,
    float min_icp_depth_m = 0.08f,
    float max_valid_depth_m = 4.50f);

/**
 * VIO-regularized 6-DoF / 7-DoF SE(3) projective ICP (Plane-to-Plane GICP or
 * Point-to-Plane) with optional hybrid RootSIFT 2D reprojection and Kabsch RANSAC.
 */
IcpRefinementResult RefineRelativePoseProjectiveIcp(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4f& T_ij_prior,
    const IcpConfig& config);

IcpRefinementResult RefineRelativePoseProjectiveIcp(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4f& T_ij_prior,
    float max_correspondence_dist_m = 0.08f,
    float prior_translation_reg = 0.02f,
    float prior_rotation_reg = 0.02f,
    int max_iterations = 8);

/**
 * Evaluates dense depth ICP and sparse SIFT reprojection residuals & observability
 * at a given relative pose T_ij (e.g., ground-truth pose for bias analysis).
 */
IcpPairTermDiagnostics EvaluateIcpTermsAtPose(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4f& T_ij,
    const IcpConfig& config);

}  // namespace pocketscan

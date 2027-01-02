#include "projective_icp.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "icp_ceres_solver.h"
#include "icp_depth_system.h"
#include "icp_sift_alignment.h"
#include "icp_types.h"
#include "icp_verification.h"
#include "se3_math.h"
#include "sift_features.h"

namespace pocketscan {

namespace {

using icp_detail::AccumulateDepthSystem;
using icp_detail::AccumulatePlaneToPlaneGicpSystem;
using icp_detail::AccumulatePointToPlaneSystem;
using icp_detail::AccumulateSiftReprojectionSystem;
using icp_detail::ComputeEigenObservability;
using icp_detail::DepthCorrespondence;
using icp_detail::EvaluateDepthBaseline;
using icp_detail::IcpDepthBaseline;
using icp_detail::IcpIterationSystem;
using icp_detail::IcpPoseState;
using icp_detail::IcpPriorContext;
using icp_detail::IcpSiftBaseline;
using icp_detail::IcpStepStatus;
using icp_detail::InitializeSiftBaseline;
using icp_detail::kPiD;
using icp_detail::Matrix6d;
using icp_detail::Matrix7d;
using icp_detail::SiftResidualObs;
using icp_detail::SolveCeresIteration;
using icp_detail::SolveIsolatedStep;
using icp_detail::Vector6d;
using icp_detail::Vector7d;
using icp_detail::VerifyAndFinalizeIcpResult;

constexpr double kMetersToMillimeters = 1000.0;
constexpr double kRadToDeg = 180.0 / kPiD;
constexpr double kCosDenomEps = 1e-12;
constexpr float kMinValidNormalSqNorm = 0.5f;
constexpr double kMinRelScaleDevClamp = 0.01;
constexpr double kMaxRelScaleDevClamp = 0.35;

bool BuildIterationSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const std::vector<std::pair<size_t, size_t>>& sift_matches,
    const IcpPoseState& state,
    int iter,
    bool is_coarse,
    bool use_depth,
    float max_corr_dist,
    float fine_gate,
    double sift_coarse_gate,
    double sift_fine_gate,
    const IcpConfig& config,
    IcpIterationSystem& out_sys,
    std::vector<DepthCorrespondence>& ceres_depth_corrs,
    std::vector<SiftResidualObs>& ceres_sift_obs,
    IcpRefinementResult& result) {
    const int step = is_coarse ? config.coarse_step : 1;
    const float dist_gate = is_coarse ? max_corr_dist : fine_gate;

    out_sys = IcpIterationSystem{};
    ceres_depth_corrs.clear();
    ceres_sift_obs.clear();

    Matrix7d H_depth;
    Vector7d b_depth;
    double sum_sq = 0.0;
    double sum_sq_range = 0.0;
    int obs_inliers = 0;
    double obs_range_sq = 0.0;

    if (use_depth) {
        AccumulateDepthSystem(
            target_i, source_j, state.T_ij, state.source_scale, step, dist_gate, config,
            H_depth, b_depth, out_sys.depth_inliers, sum_sq, sum_sq_range,
            config.use_ceres_solver ? &ceres_depth_corrs : nullptr);
        if (out_sys.depth_inliers < config.min_iter_inliers) {
            return false;
        }
        out_sys.L = std::clamp(
            std::sqrt(sum_sq_range / static_cast<double>(std::max(1, out_sys.depth_inliers))),
            config.min_range_scale_m,
            config.max_range_scale_m);
        out_sys.d_fwd << 1.0, 1.0, 1.0, out_sys.L, out_sys.L, out_sys.L, out_sys.L;
        out_sys.d_inv << 1.0, 1.0, 1.0, 1.0 / out_sys.L, 1.0 / out_sys.L, 1.0 / out_sys.L, 1.0 / out_sys.L;

        out_sys.H_combined = H_depth;
        out_sys.b_combined = b_depth;
        const double inv_n = 1.0 / static_cast<double>(std::max(1, out_sys.depth_inliers));
        out_sys.H_s_comb = inv_n * (out_sys.d_inv.asDiagonal() * H_depth * out_sys.d_inv.asDiagonal());
        out_sys.b_s_comb = inv_n * (out_sys.d_inv.asDiagonal() * b_depth);
        obs_inliers = out_sys.depth_inliers;
        obs_range_sq = sum_sq_range;
    }

    if (!sift_matches.empty()) {
        Matrix7d H_vis;
        Vector7d b_vis;
        int vis_inliers = 0;
        double vis_sum_sq_px = 0.0;
        double vis_range_sq = 0.0;
        const double reproj_gate = is_coarse ? sift_coarse_gate : sift_fine_gate;
        AccumulateSiftReprojectionSystem(
            target_i, source_j, sift_matches, state.T_ij, state.source_scale, reproj_gate, config,
            H_vis, b_vis, vis_inliers, vis_sum_sq_px, &vis_range_sq,
            config.use_ceres_solver ? &ceres_sift_obs : nullptr);

        if (!use_depth) {
            if (vis_inliers < config.sift_min_matches) {
                return false;
            }
            out_sys.L = std::clamp(
                std::sqrt(vis_range_sq / static_cast<double>(std::max(1, vis_inliers))),
                config.min_range_scale_m,
                config.max_range_scale_m);
            out_sys.d_fwd << 1.0, 1.0, 1.0, out_sys.L, out_sys.L, out_sys.L, out_sys.L;
            out_sys.d_inv << 1.0, 1.0, 1.0, 1.0 / out_sys.L, 1.0 / out_sys.L, 1.0 / out_sys.L, 1.0 / out_sys.L;

            const double inv_nv = 1.0 / static_cast<double>(vis_inliers);
            const double vis_w = (config.sift_reproj_weight > 0.0 ? config.sift_reproj_weight : 1.0) *
                std::min(1.0, static_cast<double>(vis_inliers) / config.sift_inlier_ramp_count);
            out_sys.H_s_comb = (vis_w * inv_nv) * (out_sys.d_inv.asDiagonal() * H_vis * out_sys.d_inv.asDiagonal());
            out_sys.b_s_comb = (vis_w * inv_nv) * (out_sys.d_inv.asDiagonal() * b_vis);
            out_sys.H_combined = vis_w * H_vis;
            out_sys.b_combined = vis_w * b_vis;
            obs_inliers = vis_inliers;
            obs_range_sq = vis_range_sq;
            out_sys.iter_vis_inliers = vis_inliers;
            out_sys.iter_vis_w = vis_w;
        } else if (vis_inliers >= config.sift_min_matches) {
            // Record first-iteration isolated Depth vs SIFT step agreement diagnostics.
            if (iter == 0 && !result.has_term_step_comparison) {
                Vector6d dxi_depth = Vector6d::Zero();
                Vector6d dxi_sift = Vector6d::Zero();
                if (SolveIsolatedStep(H_depth, b_depth, out_sys.depth_inliers, sum_sq_range, config, dxi_depth) &&
                    SolveIsolatedStep(H_vis, b_vis, vis_inliers, vis_range_sq, config, dxi_sift)) {
                    const Eigen::Vector3d dt_d = dxi_depth.head<3>();
                    const Eigen::Vector3d dr_d = dxi_depth.tail<3>();
                    const Eigen::Vector3d dt_s = dxi_sift.head<3>();
                    const Eigen::Vector3d dr_s = dxi_sift.tail<3>();
                    result.has_term_step_comparison = true;
                    result.depth_step_t_mm = static_cast<float>(dt_d.norm() * kMetersToMillimeters);
                    result.depth_step_r_deg = static_cast<float>(dr_d.norm() * kRadToDeg);
                    result.sift_step_t_mm = static_cast<float>(dt_s.norm() * kMetersToMillimeters);
                    result.sift_step_r_deg = static_cast<float>(dr_s.norm() * kRadToDeg);
                    const double nt = dt_d.norm() * dt_s.norm();
                    const double nr = dr_d.norm() * dr_s.norm();
                    result.depth_sift_step_t_cos = (nt > kCosDenomEps) ? static_cast<float>(dt_d.dot(dt_s) / nt) : 0.0f;
                    result.depth_sift_step_r_cos = (nr > kCosDenomEps) ? static_cast<float>(dr_d.dot(dr_s) / nr) : 0.0f;
                }
            }
            const double inv_nv = 1.0 / static_cast<double>(vis_inliers);
            const double vis_w = config.sift_reproj_weight *
                std::min(1.0, static_cast<double>(vis_inliers) / config.sift_inlier_ramp_count);
            out_sys.H_s_comb += (vis_w * inv_nv) * (out_sys.d_inv.asDiagonal() * H_vis * out_sys.d_inv.asDiagonal());
            out_sys.b_s_comb += (vis_w * inv_nv) * (out_sys.d_inv.asDiagonal() * b_vis);
            out_sys.H_combined += (vis_w * inv_nv * static_cast<double>(out_sys.depth_inliers)) * H_vis;
            out_sys.b_combined += (vis_w * inv_nv * static_cast<double>(out_sys.depth_inliers)) * b_vis;
            out_sys.iter_vis_inliers = vis_inliers;
            out_sys.iter_vis_w = vis_w;
        }
    } else if (!use_depth) {
        return false;
    }

    double L_unused = out_sys.L;
    Matrix6d P_degen;
    ComputeEigenObservability(
        out_sys.H_combined.topLeftCorner<6, 6>(), obs_inliers, obs_range_sq, config,
        L_unused, out_sys.H_s, P_degen);

    // Combine base VIO prior regularization with eigen-projected degeneracy lock
    // so unobservable planar-sliding or symmetry modes stay anchored to VIO prior.
    out_sys.P_total = P_degen;
    const double wt = static_cast<double>(config.prior_translation_reg);
    const double wr_scaled = static_cast<double>(config.prior_rotation_reg) / (out_sys.L * out_sys.L);
    for (int k = 0; k < 3; ++k) {
        out_sys.P_total(k, k) += wt;
        out_sys.P_total(k + 3, k + 3) += wr_scaled;
    }
    return true;
}

IcpStepStatus SolveGaussNewtonIteration(
    const IcpIterationSystem& sys,
    const IcpPriorContext& prior,
    const IcpConfig& config,
    IcpPoseState& state) {
    const Vector6d xi_err_s =
        sys.d_fwd.head<6>().asDiagonal() * LogSe3(state.T_ij * prior.T_prior_inv);

    Vector6d delta_xi;
    double delta_log_scale = 0.0;
    if (config.enable_relative_depth_scale) {
        Matrix7d H_total_s7 = 0.5 * (sys.H_s_comb + sys.H_s_comb.transpose());
        H_total_s7.topLeftCorner<6, 6>() += sys.P_total;
        H_total_s7(6, 6) += config.prior_scale_reg;
        H_total_s7 += config.damping_eps * Matrix7d::Identity();

        Vector7d b_total_s7 = sys.b_s_comb;
        b_total_s7.head<6>() -= sys.P_total * xi_err_s;
        b_total_s7(6) -= config.prior_scale_reg * (sys.L * state.log_scale);

        const Vector7d delta_xi_s7 = H_total_s7.ldlt().solve(b_total_s7);
        if (!delta_xi_s7.allFinite()) {
            return IcpStepStatus::kFailed;
        }
        delta_xi = sys.d_inv.head<6>().asDiagonal() * delta_xi_s7.head<6>();
        delta_log_scale = delta_xi_s7(6) / sys.L;
    } else {
        Matrix6d H_total_s = sys.H_s + sys.P_total + config.damping_eps * Matrix6d::Identity();
        const Vector6d b_total_s = sys.b_s_comb.head<6>() - sys.P_total * xi_err_s;

        const Vector6d delta_xi_s = H_total_s.ldlt().solve(b_total_s);
        if (!delta_xi_s.allFinite()) {
            return IcpStepStatus::kFailed;
        }
        delta_xi = sys.d_inv.head<6>().asDiagonal() * delta_xi_s;
    }

    // Cap per-iteration step size to stay inside local linearization basin.
    if (delta_xi.head<3>().norm() > config.max_step_translation_m ||
        delta_xi.tail<3>().norm() > config.max_step_rotation_rad) {
        return IcpStepStatus::kFailed;
    }

    state.T_ij = ExpSe3(delta_xi) * state.T_ij;
    if (config.enable_relative_depth_scale) {
        state.log_scale = std::clamp(
            state.log_scale + delta_log_scale, -prior.max_log_scale, prior.max_log_scale);
        state.source_scale = std::exp(state.log_scale);
    }
    return (delta_xi.norm() + std::abs(delta_log_scale) < config.convergence_delta_norm)
        ? IcpStepStatus::kConverged
        : IcpStepStatus::kContinue;
}

}  // namespace

IcpRefinementResult RefineRelativePoseProjectiveIcp(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4f& T_ij_prior,
    float max_correspondence_dist_m,
    float prior_translation_reg,
    float prior_rotation_reg,
    int max_iterations) {
    IcpConfig cfg;
    cfg.max_correspondence_dist_m = max_correspondence_dist_m;
    cfg.prior_translation_reg = prior_translation_reg;
    cfg.prior_rotation_reg = prior_rotation_reg;
    cfg.max_iterations = max_iterations;
    return RefineRelativePoseProjectiveIcp(target_i, source_j, T_ij_prior, cfg);
}

IcpRefinementResult RefineRelativePoseProjectiveIcp(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4f& T_ij_prior,
    const IcpConfig& config) {
    // Step 1: Validate inputs and active modalities (depth / SIFT).
    IcpRefinementResult result;
    const Eigen::Matrix4f clean_prior = OrthonormalizePose(T_ij_prior);
    result.T_ij = clean_prior;

    const bool use_depth = config.enable_depth_term;
    const bool use_sift = config.enable_sift_visual_term &&
        (config.sift_reproj_weight > 0.0 || !use_depth);
    if (!use_depth && !use_sift) {
        return result;
    }

    const bool valid_depth_clouds =
        target_i.valid_count >= config.min_cloud_points &&
        source_j.valid_count >= config.min_cloud_points &&
        target_i.intrinsics.width > 0 && target_i.intrinsics.height > 0 &&
        source_j.intrinsics.width > 0 && source_j.intrinsics.height > 0;
    if (use_depth && !valid_depth_clouds) {
        return result;
    }
    if (!use_depth &&
        (target_i.sift_keypoints.empty() || source_j.sift_keypoints.empty() ||
         target_i.sift_intrinsics.fx <= 0.0f || target_i.sift_intrinsics.fy <= 0.0f)) {
        return result;
    }

    // Step 2: Initialize optimization state and prior context.
    IcpPoseState state;
    state.T_ij = clean_prior.cast<double>();

    IcpPriorContext prior;
    prior.T_prior_d = state.T_ij;
    prior.T_prior_inv = state.T_ij.inverse();
    const Eigen::Quaterniond q_prior_inv_eig =
        Eigen::Quaterniond(prior.T_prior_d.block<3, 3>(0, 0)).normalized().conjugate();
    prior.q_prior_inv[0] = q_prior_inv_eig.w();
    prior.q_prior_inv[1] = q_prior_inv_eig.x();
    prior.q_prior_inv[2] = q_prior_inv_eig.y();
    prior.q_prior_inv[3] = q_prior_inv_eig.z();
    prior.t_prior[0] = prior.T_prior_d(0, 3);
    prior.t_prior[1] = prior.T_prior_d(1, 3);
    prior.t_prior[2] = prior.T_prior_d(2, 3);
    prior.max_log_scale = std::log(
        1.0 + std::clamp(config.max_relative_scale_deviation, kMinRelScaleDevClamp, kMaxRelScaleDevClamp));

    const float max_corr_dist = config.max_correspondence_dist_m;
    const float fine_gate = std::min(max_corr_dist, config.fine_gate_m);
    const double sift_coarse_gate = std::max(config.sift_coarse_gate_px, config.sift_fine_gate_px);
    const double sift_fine_gate = config.sift_fine_gate_px;

    // Step 3: Evaluate prior depth baseline at coarse and fine gates.
    IcpDepthBaseline depth_baseline;
    if (use_depth &&
        !EvaluateDepthBaseline(
            target_i, source_j, prior.T_prior_d, max_corr_dist, fine_gate,
            config, depth_baseline, result)) {
        return result;
    }

    // Step 4: Match SIFT features, optionally warm-start via RANSAC, and measure prior baseline.
    IcpSiftBaseline sift_baseline;
    if (use_sift) {
        InitializeSiftBaseline(
            target_i, source_j, prior.T_prior_d, sift_coarse_gate, sift_fine_gate,
            config, state, sift_baseline, result);
    }
    if (!use_depth &&
        static_cast<int>(sift_baseline.matches.size()) < config.sift_min_matches) {
        return result;
    }

    // Step 5: Run coarse-to-fine iterative optimization (Ceres or Gauss-Newton LDLT).
    std::vector<DepthCorrespondence> ceres_depth_corrs;
    std::vector<SiftResidualObs> ceres_sift_obs;
    IcpIterationSystem iter_sys;

    for (int iter = 0; iter < config.max_iterations; ++iter) {
        const bool is_coarse =
            (iter < config.coarse_iterations &&
             config.max_iterations >= config.coarse_min_total_iterations);

        if (!BuildIterationSystem(
                target_i, source_j, sift_baseline.matches, state, iter, is_coarse, use_depth,
                max_corr_dist, fine_gate, sift_coarse_gate, sift_fine_gate, config,
                iter_sys, ceres_depth_corrs, ceres_sift_obs, result)) {
            return result;
        }

        const IcpStepStatus step_status = config.use_ceres_solver
            ? SolveCeresIteration(
                  iter_sys, prior, ceres_depth_corrs, ceres_sift_obs, iter, is_coarse,
                  use_depth, config, state)
            : SolveGaussNewtonIteration(iter_sys, prior, config, state);

        if (step_status == IcpStepStatus::kFailed) {
            return result;
        }
        if (step_status == IcpStepStatus::kConverged) {
            break;
        }
    }

    // Step 6: Verify refined pose at fine/coarse gates and populate result diagnostics.
    VerifyAndFinalizeIcpResult(
        target_i, source_j, clean_prior, state, depth_baseline, sift_baseline,
        use_depth, valid_depth_clouds, max_corr_dist, fine_gate,
        sift_coarse_gate, sift_fine_gate, config, result);
    return result;
}

IcpPairTermDiagnostics EvaluateIcpTermsAtPose(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4f& T_ij,
    const IcpConfig& config) {
    IcpPairTermDiagnostics diag;
    const Eigen::Matrix4d T_d = OrthonormalizePose(T_ij).cast<double>();

    auto count_dofs = [&](const Matrix6d& H_raw, int n_inl, double rng_sq) -> int {
        if (n_inl <= 0) {
            return 0;
        }
        const double L = std::clamp(
            std::sqrt(rng_sq / static_cast<double>(n_inl)),
            config.min_range_scale_m,
            config.max_range_scale_m);
        Vector6d d_inv;
        d_inv << 1.0, 1.0, 1.0, 1.0 / L, 1.0 / L, 1.0 / L;
        Matrix6d H_s = (1.0 / static_cast<double>(n_inl)) * (d_inv.asDiagonal() * H_raw * d_inv.asDiagonal());
        H_s = 0.5 * (H_s + H_s.transpose());
        Eigen::SelfAdjointEigenSolver<Matrix6d> eig(H_s);
        if (eig.info() != Eigen::Success) {
            return 0;
        }
        int dofs = 0;
        for (int k = 0; k < 6; ++k) {
            if (eig.eigenvalues()(k) >= config.lambda_degenerate) {
                ++dofs;
            }
        }
        return dofs;
    };

    // 1. Dense depth residual & signed point-to-plane bias at T_ij
    if (target_i.valid_count >= config.min_cloud_points &&
        source_j.valid_count >= config.min_cloud_points &&
        target_i.intrinsics.width > 0 && target_i.intrinsics.height > 0 &&
        source_j.intrinsics.width > 0 && source_j.intrinsics.height > 0) {
        Matrix7d H_d;
        Vector7d b_d;
        int inl_d = 0;
        double ssq_d = 0.0;
        double rng_d = 0.0;
        if (config.use_plane_to_plane_gicp) {
            AccumulatePlaneToPlaneGicpSystem(
                target_i, source_j, T_d, 1.0, 1, config.max_correspondence_dist_m, config,
                H_d, b_d, inl_d, ssq_d, rng_d);
        } else {
            AccumulatePointToPlaneSystem(
                target_i, source_j, T_d, 1.0, 1, config.max_correspondence_dist_m, config,
                H_d, b_d, inl_d, ssq_d, rng_d);
        }
        diag.depth_inliers = inl_d;
        if (inl_d > 0) {
            diag.depth_rmse_mm = static_cast<float>(std::sqrt(ssq_d / static_cast<double>(inl_d)) * kMetersToMillimeters);
            diag.depth_dofs = count_dofs(H_d.topLeftCorner<6, 6>(), inl_d, rng_d);
        }

        // Signed point-to-plane mean residual to reveal systematic monocular depth bias
        const Eigen::Matrix3d R_ij = T_d.block<3, 3>(0, 0);
        const Eigen::Vector3d t_ij = T_d.block<3, 1>(0, 3);
        const double max_dist_sq = static_cast<double>(config.max_correspondence_dist_m) *
                                   static_cast<double>(config.max_correspondence_dist_m);
        const double max_plane_err = static_cast<double>(config.max_correspondence_dist_m) *
                                     static_cast<double>(config.max_plane_err_ratio);
        const double min_ndot = static_cast<double>(config.min_normal_dot);
        const int tw = target_i.intrinsics.width;
        const int th = target_i.intrinsics.height;
        const double fx = static_cast<double>(target_i.intrinsics.fx);
        const double fy = static_cast<double>(target_i.intrinsics.fy);
        const double cx = static_cast<double>(target_i.intrinsics.cx);
        const double cy = static_cast<double>(target_i.intrinsics.cy);
        const int sw = source_j.intrinsics.width;
        const int sh = source_j.intrinsics.height;
        double signed_sum = 0.0;
        int signed_cnt = 0;
        for (int sv = 1; sv < sh - 1; ++sv) {
            for (int su = 1; su < sw - 1; ++su) {
                const size_t s_idx = static_cast<size_t>(sv * sw + su);
                const Eigen::Vector3f& pj_f = source_j.points_c[s_idx];
                const Eigen::Vector3f& nj_f = source_j.normals_c[s_idx];
                if (pj_f.z() <= 0.0f || nj_f.squaredNorm() < kMinValidNormalSqNorm) continue;
                const Eigen::Vector3d p = R_ij * pj_f.cast<double>() + t_ij;
                if (p.z() < config.min_icp_depth_m || p.z() > config.max_icp_depth_m) continue;
                const int iu = static_cast<int>(std::floor(p.x() * fx / p.z() + cx));
                const int iv = static_cast<int>(std::floor(p.y() * fy / p.z() + cy));
                if (iu < 0 || iu >= tw || iv < 0 || iv >= th) continue;
                const size_t t_idx = static_cast<size_t>(iv * tw + iu);
                const Eigen::Vector3f& qi_f = target_i.points_c[t_idx];
                const Eigen::Vector3f& mi_f = target_i.normals_c[t_idx];
                if (qi_f.z() <= 0.0f || mi_f.squaredNorm() < kMinValidNormalSqNorm) continue;
                const Eigen::Vector3d n = (R_ij * nj_f.cast<double>()).normalized();
                const Eigen::Vector3d m = mi_f.cast<double>().normalized();
                if (n.dot(m) < min_ndot) continue;
                const Eigen::Vector3d diff = p - qi_f.cast<double>();
                if (diff.squaredNorm() > max_dist_sq) continue;
                const double r = m.dot(diff);
                if (std::abs(r) > max_plane_err) continue;
                signed_sum += r;
                ++signed_cnt;
            }
        }
        if (signed_cnt > 0) {
            diag.depth_signed_mean_mm = static_cast<float>((signed_sum / static_cast<double>(signed_cnt)) * kMetersToMillimeters);
        }
    }

    // 2. Sparse SIFT reprojection residual & observability at T_ij
    if (!target_i.sift_keypoints.empty() &&
        !source_j.sift_keypoints.empty() &&
        target_i.sift_intrinsics.fx > 0.0f &&
        target_i.sift_intrinsics.fy > 0.0f) {
        const auto matches = MatchSiftFeatures(
            target_i.sift_keypoints, source_j.sift_keypoints, config.sift_lowe_ratio);
        diag.sift_raw_matches = static_cast<int>(matches.size());
        if (!matches.empty()) {
            Matrix7d H_s;
            Vector7d b_s;
            int inl_s = 0;
            double ssq_px = 0.0;
            double rng_s = 0.0;
            AccumulateSiftReprojectionSystem(
                target_i, source_j, matches, T_d, 1.0, config.sift_fine_gate_px, config,
                H_s, b_s, inl_s, ssq_px, &rng_s);
            diag.sift_inliers = inl_s;
            if (inl_s > 0) {
                diag.sift_rmse_px = static_cast<float>(std::sqrt(ssq_px / static_cast<double>(inl_s)));
                if (inl_s >= config.sift_min_matches) {
                    diag.sift_dofs = count_dofs(H_s.topLeftCorner<6, 6>(), inl_s, rng_s);
                }
            }
        }
    }

    return diag;
}

}  // namespace pocketscan

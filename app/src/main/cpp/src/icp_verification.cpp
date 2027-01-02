#include "icp_verification.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

#include "icp_depth_system.h"
#include "icp_sift_alignment.h"
#include "se3_math.h"
#include "sift_features.h"

namespace pocketscan::icp_detail {

namespace {

constexpr double kDefaultRangeScaleM = 0.5;
constexpr float kFineGateDiffEpsF = 1e-4f;
constexpr double kGateDiffEps = 1e-4;
constexpr double kRmseEps = 1e-6;
constexpr double kSiftMissingRmseSentinel = 1e6;
constexpr float kRadToDegF = 180.0f / static_cast<float>(kPiD);

}  // namespace

int ComputeEigenObservability(
    const Matrix6d& H_raw,
    int n_inliers,
    double range_sq_sum,
    const IcpConfig& config,
    double& out_L,
    Matrix6d& out_H_s,
    Matrix6d& out_P_degen) {
    out_L = std::clamp(
        std::sqrt(range_sq_sum / static_cast<double>(std::max(1, n_inliers))),
        config.min_range_scale_m,
        config.max_range_scale_m);
    Vector6d d_inv;
    d_inv << 1.0, 1.0, 1.0, 1.0 / out_L, 1.0 / out_L, 1.0 / out_L;
    const double inv_n = 1.0 / static_cast<double>(std::max(1, n_inliers));
    out_H_s = inv_n * (d_inv.asDiagonal() * H_raw * d_inv.asDiagonal());
    out_H_s = 0.5 * (out_H_s + out_H_s.transpose());

    Eigen::SelfAdjointEigenSolver<Matrix6d> eig(out_H_s);
    out_P_degen.setZero();
    int well_constrained = 0;
    if (eig.info() != Eigen::Success) {
        out_P_degen = config.degenerate_prior_weight * Matrix6d::Identity();
        return 0;
    }
    const Vector6d evals = eig.eigenvalues();
    const Matrix6d evecs = eig.eigenvectors();
    for (int k = 0; k < 6; ++k) {
        const double lam = std::max(0.0, evals(k));
        if (lam >= config.lambda_degenerate) {
            ++well_constrained;
        } else {
            const double obs = lam / config.lambda_degenerate;
            const double w_d = config.degenerate_prior_weight * (1.0 - obs) * (1.0 - obs);
            out_P_degen += w_d * (evecs.col(k) * evecs.col(k).transpose());
        }
    }
    return well_constrained;
}

bool SolveIsolatedStep(
    const Matrix7d& H_raw,
    const Vector7d& b_raw,
    int n_inl,
    double rng_sq,
    const IcpConfig& config,
    Vector6d& out_delta_xi) {
    if (n_inl <= 0) {
        return false;
    }
    double L_iso = kDefaultRangeScaleM;
    Matrix6d H_s_iso;
    Matrix6d P_degen_iso;
    ComputeEigenObservability(
        H_raw.topLeftCorner<6, 6>(), n_inl, rng_sq, config, L_iso, H_s_iso, P_degen_iso);

    Vector7d d_inv_iso;
    d_inv_iso << 1.0, 1.0, 1.0, 1.0 / L_iso, 1.0 / L_iso, 1.0 / L_iso, 1.0 / L_iso;
    const double inv_n_iso = 1.0 / static_cast<double>(n_inl);
    Matrix7d H_s7 = inv_n_iso * (d_inv_iso.asDiagonal() * H_raw * d_inv_iso.asDiagonal());
    Vector7d b_s7 = inv_n_iso * (d_inv_iso.asDiagonal() * b_raw);

    Matrix6d P_tot = P_degen_iso;
    const double wt_iso = static_cast<double>(config.prior_translation_reg);
    const double wr_iso = static_cast<double>(config.prior_rotation_reg) / (L_iso * L_iso);
    for (int k = 0; k < 3; ++k) {
        P_tot(k, k) += wt_iso;
        P_tot(k + 3, k + 3) += wr_iso;
    }

    if (config.enable_relative_depth_scale) {
        Matrix7d H_sys = 0.5 * (H_s7 + H_s7.transpose());
        H_sys.topLeftCorner<6, 6>() += P_tot;
        H_sys(6, 6) += config.prior_scale_reg;
        H_sys += config.damping_eps * Matrix7d::Identity();
        const Vector7d sol = H_sys.ldlt().solve(b_s7);
        if (!sol.allFinite()) {
            return false;
        }
        out_delta_xi = d_inv_iso.head<6>().asDiagonal() * sol.head<6>();
    } else {
        Matrix6d H_sys = H_s_iso + P_tot + config.damping_eps * Matrix6d::Identity();
        const Vector6d sol = H_sys.ldlt().solve(b_s7.head<6>());
        if (!sol.allFinite()) {
            return false;
        }
        out_delta_xi = d_inv_iso.head<6>().asDiagonal() * sol;
    }
    return true;
}

bool EvaluateDepthBaseline(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_prior_d,
    float max_corr_dist,
    float fine_gate,
    const IcpConfig& config,
    IcpDepthBaseline& out_baseline,
    IcpRefinementResult& result) {
    Matrix7d H;
    Vector7d b;
    int inliers = 0;
    double sum_sq = 0.0;
    double sum_sq_range = 0.0;
    AccumulateDepthSystem(
        target_i, source_j, T_prior_d, 1.0, 1, max_corr_dist, config,
        H, b, inliers, sum_sq, sum_sq_range);
    if (inliers < config.min_iter_inliers) {
        return false;
    }

    out_baseline.initial_inliers_coarse = inliers;
    out_baseline.initial_rmse_coarse = std::sqrt(sum_sq / static_cast<double>(inliers));
    out_baseline.initial_inliers_fine = out_baseline.initial_inliers_coarse;
    out_baseline.initial_rmse_fine = out_baseline.initial_rmse_coarse;

    if (max_corr_dist > fine_gate + kFineGateDiffEpsF) {
        Matrix7d H_f;
        Vector7d b_f;
        double sum_sq_f = 0.0;
        double range_f = 0.0;
        AccumulateDepthSystem(
            target_i, source_j, T_prior_d, 1.0, 1, fine_gate, config,
            H_f, b_f, out_baseline.initial_inliers_fine, sum_sq_f, range_f);
        if (out_baseline.initial_inliers_fine >= config.min_iter_inliers) {
            out_baseline.initial_rmse_fine =
                std::sqrt(sum_sq_f / static_cast<double>(out_baseline.initial_inliers_fine));
        }
    }

    out_baseline.compare_at_fine_gate =
        (out_baseline.initial_inliers_fine >= config.min_fine_compare_inliers);
    result.initial_rmse_m = static_cast<float>(
        out_baseline.compare_at_fine_gate
            ? out_baseline.initial_rmse_fine
            : out_baseline.initial_rmse_coarse);
    return true;
}

void InitializeSiftBaseline(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_prior_d,
    double sift_coarse_gate,
    double sift_fine_gate,
    const IcpConfig& config,
    IcpPoseState& state,
    IcpSiftBaseline& out_sift,
    IcpRefinementResult& result) {
    if (target_i.sift_keypoints.empty() ||
        source_j.sift_keypoints.empty() ||
        target_i.sift_intrinsics.fx <= 0.0f ||
        target_i.sift_intrinsics.fy <= 0.0f) {
        return;
    }

    out_sift.matches = MatchSiftFeatures(
        target_i.sift_keypoints, source_j.sift_keypoints, config.sift_lowe_ratio);
    result.sift_raw_matches = static_cast<int>(out_sift.matches.size());

    if (config.enable_sift_ransac &&
        static_cast<int>(out_sift.matches.size()) >= config.sift_min_matches) {
        const SiftRansacResult ransac =
            EstimateSiftRansacPose(target_i, source_j, out_sift.matches, T_prior_d, config);
        if (static_cast<int>(ransac.inlier_matches.size()) >= config.sift_min_matches) {
            out_sift.matches = ransac.inlier_matches;
        }
        if (static_cast<int>(ransac.inlier_matches.size()) >= config.sift_ransac_min_warmstart_inliers &&
            ransac.improved_over_prior) {
            state.T_ij = ransac.T_ij;
        }
    }

    // Measure baseline SIFT reprojection error at T_prior on the exact active match set
    // (apples-to-apples with post-optimization SIFT verification).
    if (out_sift.matches.empty()) {
        return;
    }

    Matrix7d H_sc, H_sf;
    Vector7d b_sc, b_sf;
    double ssq_sc = 0.0;
    double ssq_sf = 0.0;
    AccumulateSiftReprojectionSystem(
        target_i, source_j, out_sift.matches, T_prior_d, 1.0, sift_coarse_gate, config,
        H_sc, b_sc, out_sift.initial_inliers_coarse, ssq_sc);
    if (out_sift.initial_inliers_coarse > 0) {
        out_sift.initial_rmse_coarse =
            std::sqrt(ssq_sc / static_cast<double>(out_sift.initial_inliers_coarse));
    }
    AccumulateSiftReprojectionSystem(
        target_i, source_j, out_sift.matches, T_prior_d, 1.0, sift_fine_gate, config,
        H_sf, b_sf, out_sift.initial_inliers_fine, ssq_sf);
    if (out_sift.initial_inliers_fine > 0) {
        out_sift.initial_rmse_fine =
            std::sqrt(ssq_sf / static_cast<double>(out_sift.initial_inliers_fine));
    }

    out_sift.compare_at_fine_gate = (out_sift.initial_inliers_fine >= config.sift_min_matches);
    if (out_sift.compare_at_fine_gate) {
        result.initial_sift_reproj_rmse_px = static_cast<float>(out_sift.initial_rmse_fine);
    } else if (out_sift.initial_inliers_coarse >= config.sift_min_matches) {
        result.initial_sift_reproj_rmse_px = static_cast<float>(out_sift.initial_rmse_coarse);
    } else {
        // Prior was outside sift_coarse_gate for most/all active matches.
        result.initial_sift_reproj_rmse_px = static_cast<float>(sift_coarse_gate);
    }
}

bool VerifyAndFinalizeIcpResult(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4f& clean_prior,
    const IcpPoseState& state,
    const IcpDepthBaseline& depth_baseline,
    const IcpSiftBaseline& sift_baseline,
    bool use_depth,
    bool valid_depth_clouds,
    float max_corr_dist,
    float fine_gate,
    double sift_coarse_gate,
    double sift_fine_gate,
    const IcpConfig& config,
    IcpRefinementResult& result) {
    Matrix7d H;
    Vector7d b;
    int inliers = 0;
    double sum_sq = 0.0;
    double sum_sq_range = 0.0;
    double final_rmse = 0.0;
    int depth_dofs = 0;

    if (use_depth || valid_depth_clouds) {
        AccumulateDepthSystem(
            target_i, source_j, state.T_ij, state.source_scale, 1, fine_gate, config,
            H, b, inliers, sum_sq, sum_sq_range);
        if (inliers > 0) {
            final_rmse = std::sqrt(sum_sq / static_cast<double>(inliers));
            double L_d = kDefaultRangeScaleM;
            Matrix6d H_sd, P_dd;
            depth_dofs = ComputeEigenObservability(
                H.topLeftCorner<6, 6>(), inliers, sum_sq_range, config, L_d, H_sd, P_dd);
        }
    }
    result.depth_well_constrained_dofs = depth_dofs;

    if (use_depth) {
        if (inliers < config.min_final_inliers) {
            return false;
        }
        if (!std::isfinite(final_rmse) || final_rmse > config.max_final_rmse_m) {
            return false;
        }
    }

    Matrix6d H_final_comb = use_depth ? Matrix6d(H.topLeftCorner<6, 6>()) : Matrix6d::Zero();
    int final_sift_inliers = 0;
    double final_sift_rmse_px = 0.0;
    double final_sift_range_sq = 0.0;
    int sift_dofs = 0;
    double sift_same_gate_ratio = 1.0;

    if (!sift_baseline.matches.empty()) {
        Matrix7d H_vis_f;
        Vector7d b_vis_f;
        double sum_sq_px_f = 0.0;
        AccumulateSiftReprojectionSystem(
            target_i, source_j, sift_baseline.matches, state.T_ij, state.source_scale,
            sift_fine_gate, config, H_vis_f, b_vis_f, final_sift_inliers, sum_sq_px_f,
            &final_sift_range_sq);
        if (final_sift_inliers > 0) {
            final_sift_rmse_px = std::sqrt(sum_sq_px_f / static_cast<double>(final_sift_inliers));
            if (final_sift_inliers >= config.sift_min_matches) {
                double L_s = kDefaultRangeScaleM;
                Matrix6d H_ss, P_ds;
                sift_dofs = ComputeEigenObservability(
                    H_vis_f.topLeftCorner<6, 6>(), final_sift_inliers, final_sift_range_sq,
                    config, L_s, H_ss, P_ds);
            }
        }
        if (use_depth) {
            if (final_sift_inliers >= config.sift_min_matches) {
                const double vis_w = config.sift_reproj_weight *
                    std::min(1.0, static_cast<double>(final_sift_inliers) / config.sift_inlier_ramp_count);
                H_final_comb += (vis_w * static_cast<double>(inliers) /
                                 static_cast<double>(final_sift_inliers)) *
                                H_vis_f.topLeftCorner<6, 6>();
            }
        } else {
            H_final_comb = H_vis_f.topLeftCorner<6, 6>();
        }

        // Compute apples-to-apples SIFT same-gate RMSE ratio.
        if (final_sift_inliers > 0) {
            if (sift_baseline.compare_at_fine_gate && sift_baseline.initial_rmse_fine > kGateDiffEps) {
                sift_same_gate_ratio = final_sift_rmse_px / sift_baseline.initial_rmse_fine;
            } else if (sift_baseline.initial_inliers_coarse < config.sift_min_matches &&
                       final_sift_inliers >= config.sift_min_matches) {
                // Prior was so far off that matches fell outside the coarse gate,
                // whereas optimization/RANSAC brought them inside the fine gate.
                sift_same_gate_ratio = final_sift_rmse_px / std::max(1.0, sift_coarse_gate);
            } else {
                sift_same_gate_ratio = 1.0;
            }
            if (sift_coarse_gate > sift_fine_gate + kGateDiffEps) {
                Matrix7d H_sc_f;
                Vector7d b_sc_f;
                int inl_sc_f = 0;
                double ssq_sc_f = 0.0;
                AccumulateSiftReprojectionSystem(
                    target_i, source_j, sift_baseline.matches, state.T_ij, state.source_scale,
                    sift_coarse_gate, config, H_sc_f, b_sc_f, inl_sc_f, ssq_sc_f);
                const double rmse_sc_f =
                    (inl_sc_f > 0) ? std::sqrt(ssq_sc_f / static_cast<double>(inl_sc_f)) : kSiftMissingRmseSentinel;
                if (sift_baseline.compare_at_fine_gate && sift_baseline.initial_rmse_coarse > kGateDiffEps) {
                    const double coarse_ratio = rmse_sc_f / sift_baseline.initial_rmse_coarse;
                    sift_same_gate_ratio = std::max(sift_same_gate_ratio, coarse_ratio);
                } else if (sift_baseline.initial_inliers_coarse >= config.sift_min_matches &&
                           sift_baseline.initial_rmse_coarse > kGateDiffEps) {
                    sift_same_gate_ratio = rmse_sc_f / sift_baseline.initial_rmse_coarse;
                }
                if (!use_depth) {
                    if (sift_baseline.initial_inliers_coarse >= config.sift_min_matches &&
                        inl_sc_f < static_cast<int>(config.min_sift_inlier_retention *
                                                    sift_baseline.initial_inliers_coarse)) {
                        return false;
                    }
                    if (sift_baseline.initial_inliers_coarse >= config.sift_min_matches &&
                        sift_baseline.initial_rmse_coarse > kGateDiffEps &&
                        (!std::isfinite(rmse_sc_f) ||
                         rmse_sc_f > sift_baseline.initial_rmse_coarse * config.max_sift_coarse_rmse_ratio)) {
                        return false;
                    }
                    if (sift_baseline.compare_at_fine_gate &&
                        final_sift_inliers < static_cast<int>(config.min_sift_inlier_retention *
                                                              sift_baseline.initial_inliers_fine)) {
                        return false;
                    }
                }
            }
        }
    }
    result.sift_well_constrained_dofs = sift_dofs;
    result.sift_same_gate_rmse_ratio = static_cast<float>(sift_same_gate_ratio);

    int well_constrained_dofs = 0;
    double same_gate_ratio = 1.0;

    if (!use_depth) {
        if (final_sift_inliers < config.sift_min_matches ||
            !std::isfinite(final_sift_rmse_px) ||
            final_sift_rmse_px > config.max_final_sift_rmse_px) {
            return false;
        }
        well_constrained_dofs = sift_dofs;
        same_gate_ratio = sift_same_gate_ratio;
    } else {
        double L_final = kDefaultRangeScaleM;
        Matrix6d H_s_final;
        Matrix6d P_degen_final;
        well_constrained_dofs = ComputeEigenObservability(
            H_final_comb, inliers, sum_sq_range, config, L_final, H_s_final, P_degen_final);

        // Apples-to-apples verification at the exact same gate as initial_rmse so ICP
        // cannot fake lower RMSE by discarding correspondences via a narrower gate.
        same_gate_ratio = (depth_baseline.initial_rmse_fine > kRmseEps)
            ? (final_rmse / depth_baseline.initial_rmse_fine)
            : 1.0;
        if (max_corr_dist > fine_gate + kFineGateDiffEpsF) {
            Matrix7d H_same;
            Vector7d b_same;
            int inliers_same = 0;
            double sum_sq_same = 0.0;
            double sum_sq_range_same = 0.0;
            AccumulateDepthSystem(
                target_i, source_j, state.T_ij, state.source_scale, 1, max_corr_dist, config,
                H_same, b_same, inliers_same, sum_sq_same, sum_sq_range_same);
            const bool sift_strongly_improved =
                final_sift_inliers >= config.sift_min_matches &&
                sift_same_gate_ratio < config.sift_strong_improve_ratio;
            const double eff_coarse_inlier_ret = sift_strongly_improved
                ? (config.min_coarse_inlier_retention * config.sift_strong_inlier_ret_scale)
                : config.min_coarse_inlier_retention;
            if (inliers_same < static_cast<int>(eff_coarse_inlier_ret * depth_baseline.initial_inliers_coarse)) {
                return false;
            }
            const double rmse_same = std::sqrt(sum_sq_same / static_cast<double>(std::max(1, inliers_same)));
            const double eff_coarse_rmse_ratio = sift_strongly_improved
                ? std::max(config.max_coarse_rmse_ratio, config.sift_strong_coarse_rmse_ratio)
                : config.max_coarse_rmse_ratio;
            const double max_allowed_coarse_rmse = std::max(
                depth_baseline.initial_rmse_coarse * eff_coarse_rmse_ratio,
                depth_baseline.initial_rmse_coarse + config.coarse_rmse_slack_m);
            if (!std::isfinite(rmse_same) || rmse_same > max_allowed_coarse_rmse) {
                return false;
            }
            if (depth_baseline.compare_at_fine_gate) {
                // Require genuine improvement at BOTH fine gate and coarse gate.
                const double coarse_ratio = (depth_baseline.initial_rmse_coarse > kRmseEps)
                    ? (rmse_same / depth_baseline.initial_rmse_coarse)
                    : 1.0;
                same_gate_ratio = std::max(same_gate_ratio, coarse_ratio);
                const double eff_fine_inlier_ret = sift_strongly_improved
                    ? (config.min_fine_inlier_retention * config.sift_strong_inlier_ret_scale)
                    : config.min_fine_inlier_retention;
                if (inliers < static_cast<int>(eff_fine_inlier_ret * depth_baseline.initial_inliers_fine)) {
                    return false;
                }
            } else {
                same_gate_ratio = (depth_baseline.initial_rmse_coarse > kRmseEps)
                    ? (rmse_same / depth_baseline.initial_rmse_coarse)
                    : 1.0;
            }
        }
    }

    const Eigen::Matrix4f refined_f = OrthonormalizePose(state.T_ij.cast<float>());
    const Eigen::Matrix4f delta_T = refined_f * clean_prior.inverse();
    const float delta_t_m = delta_T.block<3, 1>(0, 3).norm();
    const float trace_val = std::clamp((delta_T.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
    const float delta_rot_deg = std::acos(trace_val) * kRadToDegF;

    result.converged = true;
    result.T_ij = refined_f;
    result.inlier_count = inliers;
    result.sift_inlier_count = final_sift_inliers;
    result.well_constrained_dofs = well_constrained_dofs;
    result.rmse_m = static_cast<float>(final_rmse);
    result.sift_reproj_rmse_px = static_cast<float>(final_sift_rmse_px);
    result.same_gate_rmse_ratio = static_cast<float>(same_gate_ratio);
    result.delta_translation_m = delta_t_m;
    result.delta_rotation_deg = delta_rot_deg;
    result.estimated_source_scale = static_cast<float>(state.source_scale);
    return true;
}

}  // namespace pocketscan::icp_detail

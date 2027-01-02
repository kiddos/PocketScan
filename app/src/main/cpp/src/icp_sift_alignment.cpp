#include "icp_sift_alignment.h"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "ac_ransac.h"
#include "sift_features.h"

namespace pocketscan::icp_detail {

namespace {

constexpr double kFallbackSiftImgWidth = 640.0;
constexpr double kFallbackSiftImgHeight = 480.0;
constexpr size_t kAcRansacSampleSize = 3;
constexpr int kAcRansacIterReserveDivisor = 10;
constexpr double kMinTriangleCrossEps = 1e-4;
constexpr double kCostImproveEps = 1e-6;
constexpr double kRadToDeg = 180.0 / kPiD;

}  // namespace

SiftRansacResult EstimateSiftRansacPose(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const std::vector<std::pair<size_t, size_t>>& matches,
    const Eigen::Matrix4d& T_prior,
    const IcpConfig& config) {
    SiftRansacResult out;
    out.T_ij = T_prior;
    if (matches.empty() ||
        target_i.sift_intrinsics.fx <= 0.0f || target_i.sift_intrinsics.fy <= 0.0f ||
        source_j.sift_intrinsics.fx <= 0.0f || source_j.sift_intrinsics.fy <= 0.0f) {
        return out;
    }

    const double fx_i = static_cast<double>(target_i.sift_intrinsics.fx);
    const double fy_i = static_cast<double>(target_i.sift_intrinsics.fy);
    const double cx_i = static_cast<double>(target_i.sift_intrinsics.cx);
    const double cy_i = static_cast<double>(target_i.sift_intrinsics.cy);
    const double fx_j = static_cast<double>(source_j.sift_intrinsics.fx);
    const double fy_j = static_cast<double>(source_j.sift_intrinsics.fy);
    const double cx_j = static_cast<double>(source_j.sift_intrinsics.cx);
    const double cy_j = static_cast<double>(source_j.sift_intrinsics.cy);
    const double thresh = config.sift_ransac_inlier_px;
    const double thresh_sq = thresh * thresh;
    const double min_z = static_cast<double>(config.min_icp_depth_m);
    const double max_z = static_cast<double>(config.max_icp_depth_m);

    const double img_w = (target_i.sift_intrinsics.width > 0)
        ? static_cast<double>(target_i.sift_intrinsics.width) : kFallbackSiftImgWidth;
    const double img_h = (target_i.sift_intrinsics.height > 0)
        ? static_cast<double>(target_i.sift_intrinsics.height) : kFallbackSiftImgHeight;
    AcRansacTables ac_tables;
    if (config.use_ac_ransac) {
        ac_tables.Init(matches.size(), kAcRansacSampleSize, img_w * img_h);
    }
    std::vector<double> residuals_buf(matches.size(), std::numeric_limits<double>::infinity());
    std::vector<double> sorted_buf;
    sorted_buf.reserve(matches.size());

    auto compute_symmetric_residuals = [&](const Eigen::Matrix4d& T_cand) {
        const Eigen::Matrix3d R = T_cand.block<3, 3>(0, 0);
        const Eigen::Vector3d t = T_cand.block<3, 1>(0, 3);
        const Eigen::Matrix3d Rt = R.transpose();
        for (size_t idx = 0; idx < matches.size(); ++idx) {
            const auto& m = matches[idx];
            const SiftKeypoint& kp_i = target_i.sift_keypoints[m.first];
            const SiftKeypoint& kp_j = source_j.sift_keypoints[m.second];
            bool has_ji = false;
            bool has_ij = false;
            double err_ji = 0.0;
            double err_ij = 0.0;

            if (kp_j.point_c.z() > config.min_icp_depth_m) {
                const Eigen::Vector3d p = R * kp_j.point_c.cast<double>() + t;
                if (p.z() >= min_z && p.z() <= max_z) {
                    const double u_pred = fx_i * p.x() / p.z() + cx_i;
                    const double v_pred = fy_i * p.y() / p.z() + cy_i;
                    err_ji = std::hypot(u_pred - kp_i.u, v_pred - kp_i.v);
                    has_ji = true;
                }
            }
            if (kp_i.point_c.z() > config.min_icp_depth_m) {
                const Eigen::Vector3d q = Rt * (kp_i.point_c.cast<double>() - t);
                if (q.z() >= min_z && q.z() <= max_z) {
                    const double u_pred = fx_j * q.x() / q.z() + cx_j;
                    const double v_pred = fy_j * q.y() / q.z() + cy_j;
                    err_ij = std::hypot(u_pred - kp_j.u, v_pred - kp_j.v);
                    has_ij = true;
                }
            }
            if (!has_ji && !has_ij) {
                residuals_buf[idx] = std::numeric_limits<double>::infinity();
            } else {
                residuals_buf[idx] = (has_ji && has_ij)
                    ? std::max(err_ji, err_ij)
                    : (has_ji ? err_ji : err_ij);
            }
        }
    };

    auto eval_msac = [&](const Eigen::Matrix4d& T_cand,
                         std::vector<std::pair<size_t, size_t>>* out_inliers) -> double {
        compute_symmetric_residuals(T_cand);
        double cost = 0.0;
        if (out_inliers != nullptr) {
            out_inliers->clear();
        }
        for (size_t idx = 0; idx < matches.size(); ++idx) {
            const double err = residuals_buf[idx];
            if (!std::isfinite(err)) {
                cost += thresh_sq;
                continue;
            }
            cost += std::min(err * err, thresh_sq);
            if (err <= thresh && out_inliers != nullptr) {
                out_inliers->push_back(matches[idx]);
            }
        }
        return cost;
    };

    std::vector<std::pair<size_t, size_t>> prior_inliers;
    double best_ac_thresh_px = config.ac_ransac_max_error_px;
    if (config.use_ac_ransac) {
        compute_symmetric_residuals(T_prior);
        const auto prior_nfa = AcRansacBestNfa(
            residuals_buf, ac_tables, config.ac_ransac_max_error_px, sorted_buf);
        out.prior_cost = prior_nfa.log_nfa;
        out.best_cost = prior_nfa.log_nfa;
        if (prior_nfa.log_nfa < 0.0) {
            best_ac_thresh_px = prior_nfa.threshold_px;
            for (size_t idx = 0; idx < matches.size(); ++idx) {
                if (residuals_buf[idx] <= best_ac_thresh_px) {
                    prior_inliers.push_back(matches[idx]);
                }
            }
        }
        out.inlier_matches = prior_inliers;
    } else {
        out.prior_cost = eval_msac(T_prior, &prior_inliers);
        out.best_cost = out.prior_cost;
        out.inlier_matches = prior_inliers;
    }

    std::vector<size_t> valid_3d;
    std::vector<size_t> clean_3d;
    valid_3d.reserve(matches.size());
    clean_3d.reserve(matches.size());
    std::vector<int> match_to_pool_flag(matches.size(), 0);
    for (size_t k = 0; k < matches.size(); ++k) {
        const SiftKeypoint& kp_i = target_i.sift_keypoints[matches[k].first];
        const SiftKeypoint& kp_j = source_j.sift_keypoints[matches[k].second];
        if (kp_i.point_c.z() > config.min_icp_depth_m &&
            kp_j.point_c.z() > config.min_icp_depth_m) {
            valid_3d.push_back(k);
            match_to_pool_flag[k] = 1;
            if (std::min(kp_i.depth_weight, kp_j.depth_weight) >= config.sift_ransac_min_depth_weight) {
                clean_3d.push_back(k);
            }
        }
    }

    const std::vector<size_t>& base_pool =
        (clean_3d.size() >= config.sift_ransac_min_clean_pool) ? clean_3d : valid_3d;
    if (base_pool.size() < kAcRansacSampleSize) {
        return out;
    }

    std::vector<size_t> focused_pool;
    const std::vector<size_t>* active_pool = &base_pool;
    const int n_iter_reserve = std::max(1, config.sift_ransac_iterations / kAcRansacIterReserveDivisor);
    int max_iter = config.sift_ransac_iterations;
    bool focused_mode = false;
    auto enter_focused_mode = [&](int cur_iter) {
        if (!config.use_ac_ransac || focused_mode || out.best_cost >= 0.0) {
            return;
        }
        focused_pool.clear();
        for (size_t k = 0; k < matches.size(); ++k) {
            if (match_to_pool_flag[k] && residuals_buf[k] <= best_ac_thresh_px) {
                focused_pool.push_back(k);
            }
        }
        if (focused_pool.size() >= kAcRansacSampleSize) {
            active_pool = &focused_pool;
            focused_mode = true;
            max_iter = std::min(max_iter, cur_iter + 1 + n_iter_reserve);
        }
    };
    if (config.use_ac_ransac && out.best_cost < 0.0) {
        enter_focused_mode(-1);
    }

    const Eigen::Matrix4d T_prior_inv = T_prior.inverse();
    std::mt19937 rng(config.sift_ransac_seed);

    size_t best_inlier_cnt = prior_inliers.size();
    std::vector<std::pair<size_t, size_t>> cand_inliers;
    cand_inliers.reserve(matches.size());

    for (int iter = 0; iter < max_iter; ++iter) {
        std::uniform_int_distribution<size_t> dist(0, active_pool->size() - 1);
        const size_t s0 = dist(rng);
        size_t s1 = dist(rng);
        size_t s2 = dist(rng);
        if (s1 == s0 || s2 == s0 || s2 == s1) {
            continue;
        }
        const auto& m0 = matches[(*active_pool)[s0]];
        const auto& m1 = matches[(*active_pool)[s1]];
        const auto& m2 = matches[(*active_pool)[s2]];

        const Eigen::Vector3d pj0 = source_j.sift_keypoints[m0.second].point_c.cast<double>();
        const Eigen::Vector3d pj1 = source_j.sift_keypoints[m1.second].point_c.cast<double>();
        const Eigen::Vector3d pj2 = source_j.sift_keypoints[m2.second].point_c.cast<double>();
        if ((pj1 - pj0).cross(pj2 - pj0).norm() < kMinTriangleCrossEps) {
            continue;
        }

        const Eigen::Vector3d pi0 = target_i.sift_keypoints[m0.first].point_c.cast<double>();
        const Eigen::Vector3d pi1 = target_i.sift_keypoints[m1.first].point_c.cast<double>();
        const Eigen::Vector3d pi2 = target_i.sift_keypoints[m2.first].point_c.cast<double>();

        const Eigen::Vector3d cj = (pj0 + pj1 + pj2) / 3.0;
        const Eigen::Vector3d ci = (pi0 + pi1 + pi2) / 3.0;

        Eigen::Matrix3d H_k =
            (pj0 - cj) * (pi0 - ci).transpose() +
            (pj1 - cj) * (pi1 - ci).transpose() +
            (pj2 - cj) * (pi2 - ci).transpose();
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(H_k, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d U = svd.matrixU();
        Eigen::Matrix3d V = svd.matrixV();
        Eigen::Matrix3d R = V * U.transpose();
        if (R.determinant() < 0.0) {
            V.col(2) *= -1.0;
            R = V * U.transpose();
        }
        const Eigen::Vector3d t = ci - R * cj;

        Eigen::Matrix4d T_cand = Eigen::Matrix4d::Identity();
        T_cand.block<3, 3>(0, 0) = R;
        T_cand.block<3, 1>(0, 3) = t;

        const Eigen::Matrix4d dT = T_cand * T_prior_inv;
        const double dt = dT.block<3, 1>(0, 3).norm();
        const double tr = std::clamp((dT.block<3, 3>(0, 0).trace() - 1.0) * 0.5, -1.0, 1.0);
        const double dr_deg = std::acos(tr) * kRadToDeg;
        if (dt > config.sift_ransac_max_delta_t_m || dr_deg > config.sift_ransac_max_delta_r_deg) {
            continue;
        }

        if (config.use_ac_ransac) {
            compute_symmetric_residuals(T_cand);
            const double lb = AcRansacBestNfaLowerBound(
                residuals_buf, ac_tables, config.ac_ransac_max_error_px);
            if (lb >= out.best_cost - kCostImproveEps) {
                continue;
            }
            const auto cand_nfa = AcRansacBestNfa(
                residuals_buf, ac_tables, config.ac_ransac_max_error_px, sorted_buf);
            if (cand_nfa.log_nfa < out.best_cost - kCostImproveEps) {
                out.best_cost = cand_nfa.log_nfa;
                out.T_ij = T_cand;
                best_ac_thresh_px = cand_nfa.threshold_px;
                best_inlier_cnt = cand_nfa.inlier_count;
                out.inlier_matches.clear();
                if (cand_nfa.log_nfa < 0.0) {
                    for (size_t idx = 0; idx < matches.size(); ++idx) {
                        if (residuals_buf[idx] <= best_ac_thresh_px) {
                            out.inlier_matches.push_back(matches[idx]);
                        }
                    }
                    enter_focused_mode(iter);
                }
            }
        } else {
            const double cost = eval_msac(T_cand, &cand_inliers);
            if (cost < out.best_cost - kCostImproveEps ||
                (std::abs(cost - out.best_cost) <= kCostImproveEps && cand_inliers.size() > best_inlier_cnt)) {
                out.best_cost = cost;
                out.T_ij = T_cand;
                out.inlier_matches = cand_inliers;
                best_inlier_cnt = cand_inliers.size();
            }
        }
    }

    if (config.use_ac_ransac) {
        out.improved_over_prior = (out.best_cost < 0.0) &&
            (!std::isfinite(out.prior_cost) ||
             out.best_cost < out.prior_cost - config.sift_ransac_ac_nfa_improve_margin);
    } else {
        out.improved_over_prior =
            (out.best_cost < config.sift_ransac_msac_improve_ratio * out.prior_cost);
    }
    return out;
}

void AccumulateSiftReprojectionSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const std::vector<std::pair<size_t, size_t>>& matches,
    const Eigen::Matrix4d& T_ij,
    double source_scale,
    double reproj_gate_px,
    const IcpConfig& config,
    Matrix7d& out_H,
    Vector7d& out_b,
    int& out_inliers,
    double& out_sum_sq_px,
    double* out_sum_sq_range,
    std::vector<SiftResidualObs>* out_obs) {
    out_H.setZero();
    out_b.setZero();
    out_inliers = 0;
    out_sum_sq_px = 0.0;
    if (out_sum_sq_range != nullptr) {
        *out_sum_sq_range = 0.0;
    }
    if (out_obs != nullptr) {
        out_obs->clear();
    }

    if (matches.empty() ||
        target_i.sift_intrinsics.fx <= 0.0f ||
        target_i.sift_intrinsics.fy <= 0.0f) {
        return;
    }

    const Eigen::Matrix3d R_ij = T_ij.block<3, 3>(0, 0);
    const Eigen::Vector3d t_ij = T_ij.block<3, 1>(0, 3);
    const Eigen::Matrix3d Rt_ij = R_ij.transpose();
    const double fx_i = static_cast<double>(target_i.sift_intrinsics.fx);
    const double fy_i = static_cast<double>(target_i.sift_intrinsics.fy);
    const double cx_i = static_cast<double>(target_i.sift_intrinsics.cx);
    const double cy_i = static_cast<double>(target_i.sift_intrinsics.cy);
    const bool has_j_intr = (source_j.sift_intrinsics.fx > 0.0f && source_j.sift_intrinsics.fy > 0.0f);
    const double fx_j = has_j_intr ? static_cast<double>(source_j.sift_intrinsics.fx) : 0.0;
    const double fy_j = has_j_intr ? static_cast<double>(source_j.sift_intrinsics.fy) : 0.0;
    const double cx_j = has_j_intr ? static_cast<double>(source_j.sift_intrinsics.cx) : 0.0;
    const double cy_j = has_j_intr ? static_cast<double>(source_j.sift_intrinsics.cy) : 0.0;

    const double min_z = static_cast<double>(config.min_icp_depth_m);
    const double max_z = static_cast<double>(config.max_icp_depth_m);

    for (const auto& [idx_i, idx_j] : matches) {
        const SiftKeypoint& kp_i = target_i.sift_keypoints[idx_i];
        const SiftKeypoint& kp_j = source_j.sift_keypoints[idx_j];

        const bool try_fwd = (kp_j.point_c.z() > config.min_icp_depth_m && kp_j.depth_weight > 0.0f);
        const bool try_rev = (has_j_intr && kp_i.point_c.z() > config.min_icp_depth_m && kp_i.depth_weight > 0.0f);
        const double dir_scale = (try_fwd && try_rev) ? 0.5 : 1.0;
        bool matched_any = false;
        double err_px_acc = 0.0;
        double range_sq_acc = 0.0;
        int err_cnt = 0;

        if (try_fwd) {
            const Eigen::Vector3d p_rot = R_ij * (source_scale * kp_j.point_c.cast<double>());
            const Eigen::Vector3d p = p_rot + t_ij;
            if (p.z() >= min_z && p.z() <= max_z) {
                const double x_pred = p.x() / p.z();
                const double y_pred = p.y() / p.z();
                const double x_obs = (static_cast<double>(kp_i.u) - cx_i) / fx_i;
                const double y_obs = (static_cast<double>(kp_i.v) - cy_i) / fy_i;

                const double e_u = x_pred - x_obs;
                const double e_v = y_pred - y_obs;
                const double err_px = std::hypot(e_u * fx_i, e_v * fy_i);
                if (err_px <= reproj_gate_px) {
                    const double huber = (err_px <= config.sift_huber_px) ? 1.0 : (config.sift_huber_px / err_px);
                    const double w = dir_scale * static_cast<double>(kp_j.depth_weight) * huber;
                    const double r0 = p.z() * e_u;
                    const double r1 = p.z() * e_v;

                    Vector7d J0, J1;
                    J0 << 1.0, 0.0, -x_pred, -p.x() * y_pred, p.z() + p.x() * x_pred, -p.y(),
                          p_rot.x() - x_pred * p_rot.z();
                    J1 << 0.0, 1.0, -y_pred, -(p.z() + p.y() * y_pred), p.y() * x_pred, p.x(),
                          p_rot.y() - y_pred * p_rot.z();

                    out_H += w * (J0 * J0.transpose() + J1 * J1.transpose());
                    out_b -= w * (r0 * J0 + r1 * J1);
                    err_px_acc += err_px * err_px;
                    range_sq_acc += p.squaredNorm();
                    ++err_cnt;
                    matched_any = true;
                    if (out_obs != nullptr) {
                        const double f_avg = 0.5 * (fx_i + fy_i);
                        const double z_over_f = p.z() / std::max(1.0, f_avg);
                        SiftResidualObs obs;
                        obs.is_forward = true;
                        obs.pt_c = kp_j.point_c.cast<double>();
                        obs.u_obs = static_cast<double>(kp_i.u);
                        obs.v_obs = static_cast<double>(kp_i.v);
                        obs.fx = fx_i;
                        obs.fy = fy_i;
                        obs.cx = cx_i;
                        obs.cy = cy_i;
                        obs.metric_weight = dir_scale * static_cast<double>(kp_j.depth_weight) *
                                            (z_over_f * z_over_f);
                        out_obs->push_back(obs);
                    }
                }
            }
        }

        if (try_rev) {
            const Eigen::Vector3d p_i = kp_i.point_c.cast<double>();
            const Eigen::Vector3d q = Rt_ij * (p_i - t_ij);
            if (q.z() >= min_z && q.z() <= max_z) {
                const double x_pred_j = q.x() / q.z();
                const double y_pred_j = q.y() / q.z();
                const double x_obs_j = (static_cast<double>(kp_j.u) - cx_j) / fx_j;
                const double y_obs_j = (static_cast<double>(kp_j.v) - cy_j) / fy_j;

                const double e_u_j = x_pred_j - x_obs_j;
                const double e_v_j = y_pred_j - y_obs_j;
                const double err_px_j = std::hypot(e_u_j * fx_j, e_v_j * fy_j);
                if (err_px_j <= reproj_gate_px) {
                    const double huber = (err_px_j <= config.sift_huber_px) ? 1.0 : (config.sift_huber_px / err_px_j);
                    const double w = dir_scale * static_cast<double>(kp_i.depth_weight) * huber;
                    const double r0_j = q.z() * e_u_j;
                    const double r1_j = q.z() * e_v_j;

                    const Eigen::Vector3d g0 = R_ij * Eigen::Vector3d(1.0, 0.0, -x_pred_j);
                    const Eigen::Vector3d g1 = R_ij * Eigen::Vector3d(0.0, 1.0, -y_pred_j);
                    Vector7d J0_j, J1_j;
                    J0_j.head<3>() = -g0;
                    J0_j.segment<3>(3) = g0.cross(p_i);
                    J0_j(6) = 0.0;
                    J1_j.head<3>() = -g1;
                    J1_j.segment<3>(3) = g1.cross(p_i);
                    J1_j(6) = 0.0;

                    out_H += w * (J0_j * J0_j.transpose() + J1_j * J1_j.transpose());
                    out_b -= w * (r0_j * J0_j + r1_j * J1_j);
                    err_px_acc += err_px_j * err_px_j;
                    range_sq_acc += p_i.squaredNorm();
                    ++err_cnt;
                    matched_any = true;
                    if (out_obs != nullptr) {
                        const double f_avg = 0.5 * (fx_j + fy_j);
                        const double z_over_f = q.z() / std::max(1.0, f_avg);
                        SiftResidualObs obs;
                        obs.is_forward = false;
                        obs.pt_c = p_i;
                        obs.u_obs = static_cast<double>(kp_j.u);
                        obs.v_obs = static_cast<double>(kp_j.v);
                        obs.fx = fx_j;
                        obs.fy = fy_j;
                        obs.cx = cx_j;
                        obs.cy = cy_j;
                        obs.metric_weight = dir_scale * static_cast<double>(kp_i.depth_weight) *
                                            (z_over_f * z_over_f);
                        out_obs->push_back(obs);
                    }
                }
            }
        }

        if (matched_any) {
            ++out_inliers;
            out_sum_sq_px += err_px_acc / static_cast<double>(err_cnt);
            if (out_sum_sq_range != nullptr) {
                *out_sum_sq_range += range_sq_acc / static_cast<double>(err_cnt);
            }
        }
    }
}

}  // namespace pocketscan::icp_detail

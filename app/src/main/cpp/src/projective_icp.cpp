#include "projective_icp.h"

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PocketScanPoseGraph", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "PocketScanPoseGraph", __VA_ARGS__)
#else
#define LOGI(...)
#define LOGW(...)
#endif

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "ac_ransac.h"
#include "se3_math.h"
#include "sift_features.h"

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr float kMinIcpDepthM = 0.08f;
constexpr float kMaxValidDepthM = 4.50f;
constexpr float kCloudBinTolMinM = 0.04f;
constexpr float kCloudBinTolRel = 0.025f;
constexpr float kCloudNormalStepTolMinM = 0.05f;
constexpr float kCloudNormalStepTolRel = 0.035f;

}  // namespace

OrganizedSurfaceCloud BuildOrganizedSurfaceCloud(
    const MetricKeyframe& keyframe,
    int max_dim,
    const std::vector<SiftKeypoint>* precomputed_2d_sift) {
    OrganizedSurfaceCloud cloud;
    const int w = keyframe.depth_intrinsics.width;
    const int h = keyframe.depth_intrinsics.height;
    if (w <= 0 || h <= 0 ||
        keyframe.depth_intrinsics.fx <= 0.0f ||
        keyframe.depth_intrinsics.fy <= 0.0f ||
        keyframe.metric_depth_m.size() != static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return cloud;
    }

    const int stride = std::max(1, std::max(w, h) / std::max(16, max_dim));
    const int icp_w = w / stride;
    const int icp_h = h / stride;
    if (icp_w < 8 || icp_h < 8) {
        return cloud;
    }

    cloud.intrinsics = keyframe.depth_intrinsics.ScaleTo(icp_w, icp_h);
    const size_t total = static_cast<size_t>(icp_w) * static_cast<size_t>(icp_h);
    cloud.points_c.assign(total, Eigen::Vector3f::Zero());
    cloud.normals_c.assign(total, Eigen::Vector3f::Zero());

    // Block-average consistent depth samples per stride x stride bin to cut variance
    for (int iv = 0; iv < icp_h; ++iv) {
        const int v_start = iv * stride;
        const int v_end = std::min(h, v_start + stride);
        const int v_center = (v_start + v_end) / 2;
        for (int iu = 0; iu < icp_w; ++iu) {
            const int u_start = iu * stride;
            const int u_end = std::min(w, u_start + stride);
            const int u_center = (u_start + u_end) / 2;

            float z_ref = keyframe.metric_depth_m[static_cast<size_t>(v_center * w + u_center)];
            if (z_ref < kMinIcpDepthM || z_ref > kMaxValidDepthM || !std::isfinite(z_ref)) {
                z_ref = 0.0f;
                for (int y = v_start; y < v_end && z_ref == 0.0f; ++y) {
                    for (int x = u_start; x < u_end; ++x) {
                        const float candidate = keyframe.metric_depth_m[static_cast<size_t>(y * w + x)];
                        if (candidate >= kMinIcpDepthM && candidate <= kMaxValidDepthM && std::isfinite(candidate)) {
                            z_ref = candidate;
                            break;
                        }
                    }
                }
            }
            if (z_ref <= 0.0f) {
                continue;
            }

            double z_sum = 0.0;
            double u_sum = 0.0;
            double v_sum = 0.0;
            int cnt = 0;
            const float bin_tol = std::max(kCloudBinTolMinM, kCloudBinTolRel * z_ref);
            for (int y = v_start; y < v_end; ++y) {
                for (int x = u_start; x < u_end; ++x) {
                    const float z = keyframe.metric_depth_m[static_cast<size_t>(y * w + x)];
                    if (z >= kMinIcpDepthM && z <= kMaxValidDepthM && std::isfinite(z) && std::abs(z - z_ref) <= bin_tol) {
                        z_sum += static_cast<double>(z);
                        u_sum += static_cast<double>(x);
                        v_sum += static_cast<double>(y);
                        ++cnt;
                    }
                }
            }
            if (cnt == 0) {
                continue;
            }
            const float z_avg = static_cast<float>(z_sum / cnt);
            const float u_avg = static_cast<float>(u_sum / cnt);
            const float v_avg = static_cast<float>(v_sum / cnt);
            const size_t idx = static_cast<size_t>(iv * icp_w + iu);
            cloud.points_c[idx] = Eigen::Vector3f(
                (u_avg - keyframe.depth_intrinsics.cx) * z_avg / keyframe.depth_intrinsics.fx,
                (v_avg - keyframe.depth_intrinsics.cy) * z_avg / keyframe.depth_intrinsics.fy,
                z_avg);
        }
    }

    // Compute smooth central-difference surface normals facing camera (-Z)
    for (int iv = 1; iv < icp_h - 1; ++iv) {
        for (int iu = 1; iu < icp_w - 1; ++iu) {
            const size_t idx = static_cast<size_t>(iv * icp_w + iu);
            const Eigen::Vector3f& p = cloud.points_c[idx];
            if (p.z() <= 0.0f) {
                continue;
            }

            const Eigen::Vector3f& pl = cloud.points_c[idx - 1];
            const Eigen::Vector3f& pr = cloud.points_c[idx + 1];
            const Eigen::Vector3f& pu = cloud.points_c[idx - icp_w];
            const Eigen::Vector3f& pd = cloud.points_c[idx + icp_w];

            const float normal_step_tol = std::max(kCloudNormalStepTolMinM, kCloudNormalStepTolRel * p.z());
            auto diff_pair = [&p, normal_step_tol](const Eigen::Vector3f& neg, const Eigen::Vector3f& pos, Eigen::Vector3f& out) {
                const bool ok_neg = (neg.z() > 0.0f && std::abs(neg.z() - p.z()) <= normal_step_tol);
                const bool ok_pos = (pos.z() > 0.0f && std::abs(pos.z() - p.z()) <= normal_step_tol);
                if (ok_neg && ok_pos) {
                    out = pos - neg;
                    return true;
                }
                if (ok_pos) {
                    out = pos - p;
                    return true;
                }
                if (ok_neg) {
                    out = p - neg;
                    return true;
                }
                return false;
            };

            Eigen::Vector3f dp_du, dp_dv;
            if (!diff_pair(pl, pr, dp_du) || !diff_pair(pu, pd, dp_dv)) {
                continue;
            }

            Eigen::Vector3f n = dp_dv.cross(dp_du);
            const float norm_sq = n.squaredNorm();
            if (norm_sq < 1e-10f) {
                continue;
            }
            n /= std::sqrt(norm_sq);
            if (n.dot(-p) < 0.0f) {
                n = -n;
            }
            cloud.normals_c[idx] = n;
            ++cloud.valid_count;
        }
    }

    if (precomputed_2d_sift != nullptr) {
        cloud.sift_intrinsics = keyframe.depth_intrinsics;
        cloud.sift_keypoints = *precomputed_2d_sift;
        PopulateSiftKeypointDepths(keyframe, cloud.sift_keypoints);
    } else {
        ExtractSiftFeatures(
            keyframe, cloud.sift_intrinsics, cloud.sift_keypoints);
    }
    return cloud;
}


namespace {

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix7d = Eigen::Matrix<double, 7, 7>;
using Vector7d = Eigen::Matrix<double, 7, 1>;

void AccumulatePointToPlaneSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_ij,
    double source_scale,
    int step,
    float max_dist_m,
    const IcpConfig& config,
    Matrix7d& out_H,
    Vector7d& out_b,
    int& out_inliers,
    double& out_sum_sq_err,
    double& out_sum_sq_range) {
    out_H.setZero();
    out_b.setZero();
    out_inliers = 0;
    out_sum_sq_err = 0.0;
    out_sum_sq_range = 0.0;

    const Eigen::Matrix3d R_ij = T_ij.block<3, 3>(0, 0);
    const Eigen::Vector3d t_ij = T_ij.block<3, 1>(0, 3);
    const double max_dist_sq = static_cast<double>(max_dist_m) * static_cast<double>(max_dist_m);
    const double max_plane_err = static_cast<double>(max_dist_m) * static_cast<double>(config.max_plane_err_ratio);
    const double min_normal_dot = static_cast<double>(config.min_normal_dot);
    const double huber_delta_m = config.huber_delta_m;

    const int tw = target_i.intrinsics.width;
    const int th = target_i.intrinsics.height;
    const double fx = static_cast<double>(target_i.intrinsics.fx);
    const double fy = static_cast<double>(target_i.intrinsics.fy);
    const double cx = static_cast<double>(target_i.intrinsics.cx);
    const double cy = static_cast<double>(target_i.intrinsics.cy);

    const int sw = source_j.intrinsics.width;
    const int sh = source_j.intrinsics.height;

    for (int sv = 1; sv < sh - 1; sv += step) {
        for (int su = 1; su < sw - 1; su += step) {
            const size_t s_idx = static_cast<size_t>(sv * sw + su);
            const Eigen::Vector3f& pj_f = source_j.points_c[s_idx];
            const Eigen::Vector3f& nj_f = source_j.normals_c[s_idx];
            if (pj_f.z() <= 0.0f || nj_f.squaredNorm() < 0.5f) {
                continue;
            }

            const Eigen::Vector3d p_rot = R_ij * (source_scale * pj_f.cast<double>());
            const Eigen::Vector3d p = p_rot + t_ij;
            if (p.z() < static_cast<double>(kMinIcpDepthM) ||
                p.z() > static_cast<double>(kMaxValidDepthM)) {
                continue;
            }
            const Eigen::Vector3d n = R_ij * nj_f.cast<double>();

            const int iu = static_cast<int>(std::floor(p.x() * fx / p.z() + cx));
            const int iv = static_cast<int>(std::floor(p.y() * fy / p.z() + cy));
            if (iu < 0 || iu >= tw || iv < 0 || iv >= th) {
                continue;
            }

            const size_t t_idx = static_cast<size_t>(iv * tw + iu);
            const Eigen::Vector3f& qi_f = target_i.points_c[t_idx];
            const Eigen::Vector3f& mi_f = target_i.normals_c[t_idx];
            if (qi_f.z() <= 0.0f || mi_f.squaredNorm() < 0.5f) {
                continue;
            }

            const Eigen::Vector3d m = mi_f.cast<double>();
            if (n.dot(m) < min_normal_dot) {
                continue;
            }

            const Eigen::Vector3d diff = p - qi_f.cast<double>();
            if (diff.squaredNorm() > max_dist_sq) {
                continue;
            }

            const double r = m.dot(diff);
            if (std::abs(r) > max_plane_err) {
                continue;
            }

            const double abs_r = std::abs(r);
            const double w = (abs_r <= huber_delta_m) ? 1.0 : (huber_delta_m / abs_r);

            Vector7d J;
            J.head<3>() = m;
            J.segment<3>(3) = p.cross(m);
            J(6) = m.dot(p_rot);

            out_H += w * (J * J.transpose());
            out_b -= (w * r) * J;
            ++out_inliers;
            out_sum_sq_err += r * r;
            out_sum_sq_range += p.squaredNorm();
        }
    }
}

void AccumulatePlaneToPlaneGicpSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_ij,
    double source_scale,
    int step,
    float max_dist_m,
    const IcpConfig& config,
    Matrix7d& out_H,
    Vector7d& out_b,
    int& out_inliers,
    double& out_sum_sq_err,
    double& out_sum_sq_range) {
    out_H.setZero();
    out_b.setZero();
    out_inliers = 0;
    out_sum_sq_err = 0.0;
    out_sum_sq_range = 0.0;

    const Eigen::Matrix3d R_ij = T_ij.block<3, 3>(0, 0);
    const Eigen::Vector3d t_ij = T_ij.block<3, 1>(0, 3);
    const double max_dist_sq = static_cast<double>(max_dist_m) * static_cast<double>(max_dist_m);
    const double max_plane_err = static_cast<double>(max_dist_m) * static_cast<double>(config.max_plane_err_ratio);
    const double min_normal_dot = static_cast<double>(config.min_normal_dot);
    const double huber_delta_m = config.huber_delta_m;
    const double eps = std::clamp(config.gicp_plane_epsilon, 1e-4, 1.0);
    const double one_minus_eps = 1.0 - eps;

    const int tw = target_i.intrinsics.width;
    const int th = target_i.intrinsics.height;
    const double fx = static_cast<double>(target_i.intrinsics.fx);
    const double fy = static_cast<double>(target_i.intrinsics.fy);
    const double cx = static_cast<double>(target_i.intrinsics.cx);
    const double cy = static_cast<double>(target_i.intrinsics.cy);

    const int sw = source_j.intrinsics.width;
    const int sh = source_j.intrinsics.height;

    for (int sv = 1; sv < sh - 1; sv += step) {
        for (int su = 1; su < sw - 1; su += step) {
            const size_t s_idx = static_cast<size_t>(sv * sw + su);
            const Eigen::Vector3f& pj_f = source_j.points_c[s_idx];
            const Eigen::Vector3f& nj_f = source_j.normals_c[s_idx];
            if (pj_f.z() <= 0.0f || nj_f.squaredNorm() < 0.5f) {
                continue;
            }

            const Eigen::Vector3d p_rot = R_ij * (source_scale * pj_f.cast<double>());
            const Eigen::Vector3d p = p_rot + t_ij;
            if (p.z() < static_cast<double>(kMinIcpDepthM) ||
                p.z() > static_cast<double>(kMaxValidDepthM)) {
                continue;
            }
            const Eigen::Vector3d n = (R_ij * nj_f.cast<double>()).normalized();

            const int iu = static_cast<int>(std::floor(p.x() * fx / p.z() + cx));
            const int iv = static_cast<int>(std::floor(p.y() * fy / p.z() + cy));
            if (iu < 0 || iu >= tw || iv < 0 || iv >= th) {
                continue;
            }

            const size_t t_idx = static_cast<size_t>(iv * tw + iu);
            const Eigen::Vector3f& qi_f = target_i.points_c[t_idx];
            const Eigen::Vector3f& mi_f = target_i.normals_c[t_idx];
            if (qi_f.z() <= 0.0f || mi_f.squaredNorm() < 0.5f) {
                continue;
            }

            const Eigen::Vector3d m = mi_f.cast<double>().normalized();
            const double nm_dot = n.dot(m);
            if (nm_dot < min_normal_dot) {
                continue;
            }

            const Eigen::Vector3d diff = p - qi_f.cast<double>();
            if (diff.squaredNorm() > max_dist_sq) {
                continue;
            }

            // Combined plane-to-plane covariance C = Sigma_target + R_ij Sigma_source R_ij^T
            // where Sigma(v) = I - (1 - eps) v v^T (equivalent to g2o::EdgeGICP).
            // Scaling Omega by lambda_min(C) = 2 - (1 - eps)(1 + n.m) keeps unit normal
            // stiffness along the symmetric bisector normal even when n and m differ.
            const Eigen::Matrix3d C =
                2.0 * Eigen::Matrix3d::Identity() -
                one_minus_eps * (m * m.transpose() + n * n.transpose());
            const double lambda_min_C = 2.0 - one_minus_eps * (1.0 + nm_dot);
            const Eigen::Matrix3d Omega = lambda_min_C * C.inverse();

            const double d_sq = std::max(0.0, diff.dot(Omega * diff));
            const double d = std::sqrt(d_sq);
            if (!std::isfinite(d) || d > max_plane_err) {
                continue;
            }

            const double w = (d <= huber_delta_m) ? 1.0 : (huber_delta_m / d);

            // Left-SE(3) + log-scale Jacobian J_3x7 = [I_3, -[p]_x, p_rot]
            Eigen::Matrix<double, 3, 7> J;
            J.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
            J(0, 3) =  0.0;    J(0, 4) =  p.z(); J(0, 5) = -p.y();
            J(1, 3) = -p.z();  J(1, 4) =  0.0;   J(1, 5) =  p.x();
            J(2, 3) =  p.y();  J(2, 4) = -p.x(); J(2, 5) =  0.0;
            J.col(6) = p_rot;

            const Eigen::Matrix<double, 3, 7> Omega_J = Omega * J;
            out_H += w * (J.transpose() * Omega_J);
            out_b -= w * (Omega_J.transpose() * diff);
            ++out_inliers;
            out_sum_sq_err += d_sq;
            out_sum_sq_range += p.squaredNorm();
        }
    }
}

}  // namespace

namespace {

struct SiftRansacResult {
    Eigen::Matrix4d T_ij = Eigen::Matrix4d::Identity();
    std::vector<std::pair<size_t, size_t>> inlier_matches;
    double best_cost = std::numeric_limits<double>::infinity();
    double prior_cost = std::numeric_limits<double>::infinity();
    bool improved_over_prior = false;
};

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
    const double min_z = static_cast<double>(kMinIcpDepthM);
    const double max_z = static_cast<double>(kMaxValidDepthM);

    const double img_w = (target_i.sift_intrinsics.width > 0)
        ? static_cast<double>(target_i.sift_intrinsics.width) : 640.0;
    const double img_h = (target_i.sift_intrinsics.height > 0)
        ? static_cast<double>(target_i.sift_intrinsics.height) : 480.0;
    AcRansacTables ac_tables;
    if (config.use_ac_ransac) {
        ac_tables.Init(matches.size(), 3, img_w * img_h);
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

            if (kp_j.point_c.z() > kMinIcpDepthM) {
                const Eigen::Vector3d p = R * kp_j.point_c.cast<double>() + t;
                if (p.z() >= min_z && p.z() <= max_z) {
                    const double u_pred = fx_i * p.x() / p.z() + cx_i;
                    const double v_pred = fy_i * p.y() / p.z() + cy_i;
                    err_ji = std::hypot(u_pred - kp_i.u, v_pred - kp_i.v);
                    has_ji = true;
                }
            }
            if (kp_i.point_c.z() > kMinIcpDepthM) {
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
        if (kp_i.point_c.z() > kMinIcpDepthM &&
            kp_j.point_c.z() > kMinIcpDepthM) {
            valid_3d.push_back(k);
            match_to_pool_flag[k] = 1;
            if (std::min(kp_i.depth_weight, kp_j.depth_weight) >= 0.4f) {
                clean_3d.push_back(k);
            }
        }
    }

    const std::vector<size_t>& base_pool = (clean_3d.size() >= 6) ? clean_3d : valid_3d;
    if (base_pool.size() < 3) {
        return out;
    }

    std::vector<size_t> focused_pool;
    const std::vector<size_t>* active_pool = &base_pool;
    const int n_iter_reserve = std::max(1, config.sift_ransac_iterations / 10);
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
        if (focused_pool.size() >= 3) {
            active_pool = &focused_pool;
            focused_mode = true;
            max_iter = std::min(max_iter, cur_iter + 1 + n_iter_reserve);
        }
    };
    if (config.use_ac_ransac && out.best_cost < 0.0) {
        enter_focused_mode(-1);
    }

    const Eigen::Matrix4d T_prior_inv = T_prior.inverse();
    std::mt19937 rng(42);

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
        if ((pj1 - pj0).cross(pj2 - pj0).norm() < 1e-4) {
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
        const double dr_deg = std::acos(tr) * 180.0 / kPiD;
        if (dt > config.sift_ransac_max_delta_t_m || dr_deg > config.sift_ransac_max_delta_r_deg) {
            continue;
        }

        if (config.use_ac_ransac) {
            compute_symmetric_residuals(T_cand);
            const double lb = AcRansacBestNfaLowerBound(
                residuals_buf, ac_tables, config.ac_ransac_max_error_px);
            if (lb >= out.best_cost - 1e-6) {
                continue;
            }
            const auto cand_nfa = AcRansacBestNfa(
                residuals_buf, ac_tables, config.ac_ransac_max_error_px, sorted_buf);
            if (cand_nfa.log_nfa < out.best_cost - 1e-6) {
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
            if (cost < out.best_cost - 1e-6 ||
                (std::abs(cost - out.best_cost) <= 1e-6 && cand_inliers.size() > best_inlier_cnt)) {
                out.best_cost = cost;
                out.T_ij = T_cand;
                out.inlier_matches = cand_inliers;
                best_inlier_cnt = cand_inliers.size();
            }
        }
    }

    if (config.use_ac_ransac) {
        out.improved_over_prior = (out.best_cost < 0.0) &&
            (!std::isfinite(out.prior_cost) || out.best_cost < out.prior_cost - 0.5);
    } else {
        out.improved_over_prior = (out.best_cost < 0.85 * out.prior_cost);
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
    double& out_sum_sq_px) {
    out_H.setZero();
    out_b.setZero();
    out_inliers = 0;
    out_sum_sq_px = 0.0;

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

    const double min_z = static_cast<double>(kMinIcpDepthM);
    const double max_z = static_cast<double>(kMaxValidDepthM);

    for (const auto& [idx_i, idx_j] : matches) {
        const SiftKeypoint& kp_i = target_i.sift_keypoints[idx_i];
        const SiftKeypoint& kp_j = source_j.sift_keypoints[idx_j];

        const bool try_fwd = (kp_j.point_c.z() > kMinIcpDepthM && kp_j.depth_weight > 0.0f);
        const bool try_rev = (has_j_intr && kp_i.point_c.z() > kMinIcpDepthM && kp_i.depth_weight > 0.0f);
        const double dir_scale = (try_fwd && try_rev) ? 0.5 : 1.0;
        bool matched_any = false;
        double err_px_acc = 0.0;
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
                    ++err_cnt;
                    matched_any = true;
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
                    ++err_cnt;
                    matched_any = true;
                }
            }
        }

        if (matched_any) {
            ++out_inliers;
            out_sum_sq_px += err_px_acc / static_cast<double>(err_cnt);
        }
    }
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
    IcpRefinementResult result;
    const Eigen::Matrix4f clean_prior = OrthonormalizePose(T_ij_prior);
    result.T_ij = clean_prior;

    if (target_i.valid_count < config.min_cloud_points ||
        source_j.valid_count < config.min_cloud_points ||
        target_i.intrinsics.width <= 0 || target_i.intrinsics.height <= 0 ||
        source_j.intrinsics.width <= 0 || source_j.intrinsics.height <= 0) {
        return result;
    }

    Eigen::Matrix4d T_ij = clean_prior.cast<double>();
    const Eigen::Matrix4d T_prior_inv = T_ij.inverse();
    double log_scale = 0.0;
    double source_scale = 1.0;
    const double max_log_scale = std::log(1.0 + std::clamp(config.max_relative_scale_deviation, 0.01, 0.35));

    Matrix7d H;
    Vector7d b;
    int inliers = 0;
    double sum_sq = 0.0;
    double sum_sq_range = 0.0;

    auto accumulate_depth = [&](const Eigen::Matrix4d& T,
                                double s_scale,
                                int step,
                                float gate_m,
                                Matrix7d& out_H,
                                Vector7d& out_b,
                                int& out_inl,
                                double& out_ssq,
                                double& out_rng) {
        if (config.use_plane_to_plane_gicp) {
            AccumulatePlaneToPlaneGicpSystem(
                target_i, source_j, T, s_scale, step, gate_m, config,
                out_H, out_b, out_inl, out_ssq, out_rng);
        } else {
            AccumulatePointToPlaneSystem(
                target_i, source_j, T, s_scale, step, gate_m, config,
                out_H, out_b, out_inl, out_ssq, out_rng);
        }
    };

    // Evaluate baseline prior RMSE at both coarse and fine gates before iterations
    const float max_corr_dist = config.max_correspondence_dist_m;
    const float fine_gate = std::min(max_corr_dist, config.fine_gate_m);
    accumulate_depth(T_ij, 1.0, 1, max_corr_dist, H, b, inliers, sum_sq, sum_sq_range);
    if (inliers < config.min_iter_inliers) {
        return result;
    }
    const int initial_inliers_coarse = inliers;
    const double initial_rmse_coarse = std::sqrt(sum_sq / static_cast<double>(inliers));

    int initial_inliers_fine = initial_inliers_coarse;
    double initial_rmse_fine = initial_rmse_coarse;
    if (max_corr_dist > fine_gate + 1e-4f) {
        Matrix7d H_f;
        Vector7d b_f;
        double sum_sq_f = 0.0;
        double range_f = 0.0;
        accumulate_depth(T_ij, 1.0, 1, fine_gate, H_f, b_f, initial_inliers_fine, sum_sq_f, range_f);
        if (initial_inliers_fine >= config.min_iter_inliers) {
            initial_rmse_fine = std::sqrt(sum_sq_f / static_cast<double>(initial_inliers_fine));
        }
    }
    const bool compare_at_fine_gate = (initial_inliers_fine >= config.min_fine_compare_inliers);
    result.initial_rmse_m = static_cast<float>(
        compare_at_fine_gate ? initial_rmse_fine : initial_rmse_coarse);

    // Degeneracy-aware eigen-regularization threshold (dimensionless normalized Hessian)
    auto compute_eigen_observability = [&](const Matrix6d& H_raw,
                                           int n_inliers,
                                           double range_sq_sum,
                                           double& out_L,
                                           Matrix6d& out_H_s,
                                           Matrix6d& out_P_degen) -> int {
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
    };

    std::vector<std::pair<size_t, size_t>> sift_matches;
    if (config.enable_sift_visual_term &&
        config.sift_reproj_weight > 0.0 &&
        !target_i.sift_keypoints.empty() &&
        !source_j.sift_keypoints.empty() &&
        target_i.sift_intrinsics.fx > 0.0f &&
        target_i.sift_intrinsics.fy > 0.0f) {
        sift_matches = MatchSiftFeatures(
            target_i.sift_keypoints, source_j.sift_keypoints, config.sift_lowe_ratio);
        if (config.enable_sift_ransac &&
            static_cast<int>(sift_matches.size()) >= config.sift_min_matches) {
            const SiftRansacResult ransac =
                EstimateSiftRansacPose(target_i, source_j, sift_matches, T_ij, config);
            if (static_cast<int>(ransac.inlier_matches.size()) >= config.sift_min_matches) {
                sift_matches = ransac.inlier_matches;
            }
            if (static_cast<int>(ransac.inlier_matches.size()) >= config.sift_ransac_min_warmstart_inliers &&
                ransac.improved_over_prior) {
                T_ij = ransac.T_ij;
            }
        }
    }

    for (int iter = 0; iter < config.max_iterations; ++iter) {
        const bool is_coarse =
            (iter < config.coarse_iterations &&
             config.max_iterations >= config.coarse_min_total_iterations);
        const int step = is_coarse ? config.coarse_step : 1;
        const float dist_gate = is_coarse ? max_corr_dist : fine_gate;

        accumulate_depth(T_ij, source_scale, step, dist_gate, H, b, inliers, sum_sq, sum_sq_range);
        if (inliers < config.min_iter_inliers) {
            return result;
        }

        const double L = std::clamp(
            std::sqrt(sum_sq_range / static_cast<double>(std::max(1, inliers))),
            config.min_range_scale_m,
            config.max_range_scale_m);
        Vector7d d_fwd;
        d_fwd << 1.0, 1.0, 1.0, L, L, L, L;
        Vector7d d_inv;
        d_inv << 1.0, 1.0, 1.0, 1.0 / L, 1.0 / L, 1.0 / L, 1.0 / L;

        Matrix7d H_combined = H;
        Vector7d b_combined = b;
        const double inv_n = 1.0 / static_cast<double>(std::max(1, inliers));
        Matrix7d H_s_comb = inv_n * (d_inv.asDiagonal() * H * d_inv.asDiagonal());
        Vector7d b_s_comb = inv_n * (d_inv.asDiagonal() * b);

        if (!sift_matches.empty()) {
            Matrix7d H_vis;
            Vector7d b_vis;
            int vis_inliers = 0;
            double vis_sum_sq_px = 0.0;
            const double reproj_gate = is_coarse ? config.sift_coarse_gate_px : config.sift_fine_gate_px;
            AccumulateSiftReprojectionSystem(
                target_i, source_j, sift_matches, T_ij, source_scale, reproj_gate, config,
                H_vis, b_vis, vis_inliers, vis_sum_sq_px);
            if (vis_inliers >= config.sift_min_matches) {
                const double inv_nv = 1.0 / static_cast<double>(vis_inliers);
                const double vis_w = config.sift_reproj_weight *
                    std::min(1.0, static_cast<double>(vis_inliers) / 30.0);
                H_s_comb += (vis_w * inv_nv) * (d_inv.asDiagonal() * H_vis * d_inv.asDiagonal());
                b_s_comb += (vis_w * inv_nv) * (d_inv.asDiagonal() * b_vis);
                H_combined += (vis_w * inv_nv * static_cast<double>(inliers)) * H_vis;
                b_combined += (vis_w * inv_nv * static_cast<double>(inliers)) * b_vis;
            }
        }

        double L_unused = L;
        Matrix6d H_s;
        Matrix6d P_degen;
        compute_eigen_observability(H_combined.topLeftCorner<6, 6>(), inliers, sum_sq_range, L_unused, H_s, P_degen);

        const Vector6d xi_err_s = d_fwd.head<6>().asDiagonal() * LogSe3(T_ij * T_prior_inv);

        // Combine base VIO prior regularization with eigen-projected degeneracy lock
        // so unobservable planar-sliding or symmetry modes stay anchored to VIO prior.
        Matrix6d P_total = P_degen;
        const double wt = static_cast<double>(config.prior_translation_reg);
        const double wr_scaled = static_cast<double>(config.prior_rotation_reg) / (L * L);
        for (int k = 0; k < 3; ++k) {
            P_total(k, k) += wt;
            P_total(k + 3, k + 3) += wr_scaled;
        }

        Vector6d delta_xi;
        double delta_log_scale = 0.0;
        if (config.enable_relative_depth_scale) {
            Matrix7d H_total_s7 = 0.5 * (H_s_comb + H_s_comb.transpose());
            H_total_s7.topLeftCorner<6, 6>() += P_total;
            H_total_s7(6, 6) += config.prior_scale_reg;
            H_total_s7 += config.damping_eps * Matrix7d::Identity();

            Vector7d b_total_s7 = b_s_comb;
            b_total_s7.head<6>() -= P_total * xi_err_s;
            b_total_s7(6) -= config.prior_scale_reg * (L * log_scale);

            const Vector7d delta_xi_s7 = H_total_s7.ldlt().solve(b_total_s7);
            if (!delta_xi_s7.allFinite()) {
                return result;
            }
            delta_xi = d_inv.head<6>().asDiagonal() * delta_xi_s7.head<6>();
            delta_log_scale = delta_xi_s7(6) / L;
        } else {
            Matrix6d H_total_s = H_s + P_total + config.damping_eps * Matrix6d::Identity();
            const Vector6d b_total_s = b_s_comb.head<6>() - P_total * xi_err_s;

            const Vector6d delta_xi_s = H_total_s.ldlt().solve(b_total_s);
            if (!delta_xi_s.allFinite()) {
                return result;
            }
            delta_xi = d_inv.head<6>().asDiagonal() * delta_xi_s;
        }

        // Cap per-iteration step size to stay inside local linearization basin
        if (delta_xi.head<3>().norm() > config.max_step_translation_m ||
            delta_xi.tail<3>().norm() > config.max_step_rotation_rad) {
            return result;
        }

        T_ij = ExpSe3(delta_xi) * T_ij;
        if (config.enable_relative_depth_scale) {
            log_scale = std::clamp(log_scale + delta_log_scale, -max_log_scale, max_log_scale);
            source_scale = std::exp(log_scale);
        }
        if (delta_xi.norm() + std::abs(delta_log_scale) < config.convergence_delta_norm) {
            break;
        }
    }

    accumulate_depth(T_ij, source_scale, 1, fine_gate, H, b, inliers, sum_sq, sum_sq_range);
    if (inliers < config.min_final_inliers) {
        return result;
    }

    const double final_rmse = std::sqrt(sum_sq / static_cast<double>(inliers));
    if (!std::isfinite(final_rmse) || final_rmse > config.max_final_rmse_m) {
        return result;
    }

    Matrix6d H_final_comb = H.topLeftCorner<6, 6>();
    int final_sift_inliers = 0;
    double final_sift_rmse_px = 0.0;
    if (!sift_matches.empty()) {
        Matrix7d H_vis_f;
        Vector7d b_vis_f;
        double sum_sq_px_f = 0.0;
        AccumulateSiftReprojectionSystem(
            target_i, source_j, sift_matches, T_ij, source_scale, config.sift_fine_gate_px, config,
            H_vis_f, b_vis_f, final_sift_inliers, sum_sq_px_f);
        if (final_sift_inliers > 0) {
            final_sift_rmse_px = std::sqrt(sum_sq_px_f / static_cast<double>(final_sift_inliers));
        }
        if (final_sift_inliers >= config.sift_min_matches) {
            const double vis_w = config.sift_reproj_weight *
                std::min(1.0, static_cast<double>(final_sift_inliers) / 30.0);
            H_final_comb += (vis_w * static_cast<double>(inliers) / static_cast<double>(final_sift_inliers)) * H_vis_f.topLeftCorner<6, 6>();
        }
    }

    double L_final = 0.5;
    Matrix6d H_s_final;
    Matrix6d P_degen_final;
    const int well_constrained_dofs =
        compute_eigen_observability(H_final_comb, inliers, sum_sq_range, L_final, H_s_final, P_degen_final);

    // Apples-to-apples verification at the exact same gate as initial_rmse so ICP
    // cannot fake lower RMSE by discarding correspondences via a narrower gate.
    double same_gate_ratio = (initial_rmse_fine > 1e-6) ? (final_rmse / initial_rmse_fine) : 1.0;
    if (max_corr_dist > fine_gate + 1e-4f) {
        Matrix7d H_same;
        Vector7d b_same;
        int inliers_same = 0;
        double sum_sq_same = 0.0;
        double sum_sq_range_same = 0.0;
        accumulate_depth(T_ij, source_scale, 1, max_corr_dist, H_same, b_same, inliers_same, sum_sq_same, sum_sq_range_same);
        if (inliers_same < static_cast<int>(config.min_coarse_inlier_retention * initial_inliers_coarse)) {
            return result;
        }
        const double rmse_same = std::sqrt(sum_sq_same / static_cast<double>(std::max(1, inliers_same)));
        if (!std::isfinite(rmse_same) || rmse_same > initial_rmse_coarse * config.max_coarse_rmse_ratio) {
            return result;
        }
        if (compare_at_fine_gate) {
            // Require genuine improvement at BOTH fine gate and coarse gate
            const double coarse_ratio =
                (initial_rmse_coarse > 1e-6) ? (rmse_same / initial_rmse_coarse) : 1.0;
            same_gate_ratio = std::max(same_gate_ratio, coarse_ratio);
            if (inliers < static_cast<int>(config.min_fine_inlier_retention * initial_inliers_fine)) {
                return result;
            }
        } else {
            same_gate_ratio =
                (initial_rmse_coarse > 1e-6) ? (rmse_same / initial_rmse_coarse) : 1.0;
        }
    }

    const Eigen::Matrix4f refined_f = OrthonormalizePose(T_ij.cast<float>());
    const Eigen::Matrix4f delta_T = refined_f * clean_prior.inverse();
    const float delta_t_m = delta_T.block<3, 1>(0, 3).norm();
    const float trace_val = std::clamp((delta_T.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
    const float delta_rot_deg = std::acos(trace_val) * 180.0f / static_cast<float>(kPiD);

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
    return result;
}


}  // namespace pocketscan

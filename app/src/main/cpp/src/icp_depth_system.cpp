#include "icp_depth_system.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

namespace pocketscan::icp_detail {

namespace {

constexpr float kMinValidNormalSqNorm = 0.5f;
constexpr double kMinGicpPlaneEps = 1e-4;

}  // namespace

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
    double& out_sum_sq_range,
    std::vector<DepthCorrespondence>* out_corrs) {
    out_H.setZero();
    out_b.setZero();
    out_inliers = 0;
    out_sum_sq_err = 0.0;
    out_sum_sq_range = 0.0;
    if (out_corrs != nullptr) {
        out_corrs->clear();
    }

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
            if (pj_f.z() <= 0.0f || nj_f.squaredNorm() < kMinValidNormalSqNorm) {
                continue;
            }

            const Eigen::Vector3d p_rot = R_ij * (source_scale * pj_f.cast<double>());
            const Eigen::Vector3d p = p_rot + t_ij;
            if (p.z() < static_cast<double>(config.min_icp_depth_m) ||
                p.z() > static_cast<double>(config.max_icp_depth_m)) {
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
            if (qi_f.z() <= 0.0f || mi_f.squaredNorm() < kMinValidNormalSqNorm) {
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
            if (out_corrs != nullptr) {
                DepthCorrespondence corr;
                corr.pj = pj_f.cast<double>();
                corr.qi = qi_f.cast<double>();
                corr.mi = m;
                out_corrs->push_back(corr);
            }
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
    double& out_sum_sq_range,
    std::vector<DepthCorrespondence>* out_corrs) {
    out_H.setZero();
    out_b.setZero();
    out_inliers = 0;
    out_sum_sq_err = 0.0;
    out_sum_sq_range = 0.0;
    if (out_corrs != nullptr) {
        out_corrs->clear();
    }

    const Eigen::Matrix3d R_ij = T_ij.block<3, 3>(0, 0);
    const Eigen::Vector3d t_ij = T_ij.block<3, 1>(0, 3);
    const double max_dist_sq = static_cast<double>(max_dist_m) * static_cast<double>(max_dist_m);
    const double max_plane_err = static_cast<double>(max_dist_m) * static_cast<double>(config.max_plane_err_ratio);
    const double min_normal_dot = static_cast<double>(config.min_normal_dot);
    const double huber_delta_m = config.huber_delta_m;
    const double eps = std::clamp(config.gicp_plane_epsilon, kMinGicpPlaneEps, 1.0);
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
            if (pj_f.z() <= 0.0f || nj_f.squaredNorm() < kMinValidNormalSqNorm) {
                continue;
            }

            const Eigen::Vector3d p_rot = R_ij * (source_scale * pj_f.cast<double>());
            const Eigen::Vector3d p = p_rot + t_ij;
            if (p.z() < static_cast<double>(config.min_icp_depth_m) ||
                p.z() > static_cast<double>(config.max_icp_depth_m)) {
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
            if (qi_f.z() <= 0.0f || mi_f.squaredNorm() < kMinValidNormalSqNorm) {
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
            if (out_corrs != nullptr) {
                const Eigen::Matrix3d Omega_sym = 0.5 * (Omega + Omega.transpose());
                Eigen::LLT<Eigen::Matrix3d> llt(Omega_sym);
                if (llt.info() == Eigen::Success) {
                    DepthCorrespondence corr;
                    corr.pj = pj_f.cast<double>();
                    corr.qi = qi_f.cast<double>();
                    corr.mi = m;
                    corr.U_omega = llt.matrixU();
                    out_corrs->push_back(corr);
                }
            }
        }
    }
}

void AccumulateDepthSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T,
    double source_scale,
    int step,
    float gate_m,
    const IcpConfig& config,
    Matrix7d& out_H,
    Vector7d& out_b,
    int& out_inliers,
    double& out_sum_sq,
    double& out_range_sq,
    std::vector<DepthCorrespondence>* out_corrs) {
    if (config.use_plane_to_plane_gicp) {
        AccumulatePlaneToPlaneGicpSystem(
            target_i, source_j, T, source_scale, step, gate_m, config,
            out_H, out_b, out_inliers, out_sum_sq, out_range_sq, out_corrs);
    } else {
        AccumulatePointToPlaneSystem(
            target_i, source_j, T, source_scale, step, gate_m, config,
            out_H, out_b, out_inliers, out_sum_sq, out_range_sq, out_corrs);
    }
}

}  // namespace pocketscan::icp_detail

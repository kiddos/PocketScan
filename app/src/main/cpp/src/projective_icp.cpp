#include "projective_icp.h"
#include "pocketscan_log.h"

#define LOGI(...) POCKETSCAN_LOGI("PocketScanPoseGraph", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanPoseGraph", __VA_ARGS__)

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "ac_ransac.h"
#include "se3_math.h"
#include "sift_features.h"

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr float kCloudBinTolMinM = 0.04f;
constexpr float kCloudBinTolRel = 0.025f;
constexpr float kCloudNormalStepTolMinM = 0.05f;
constexpr float kCloudNormalStepTolRel = 0.035f;

}  // namespace

OrganizedSurfaceCloud BuildOrganizedSurfaceCloud(
    const MetricKeyframe& keyframe,
    int max_dim,
    const std::vector<SiftKeypoint>* precomputed_2d_sift,
    float min_icp_depth_m,
    float max_valid_depth_m) {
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
            if (z_ref < min_icp_depth_m || z_ref > max_valid_depth_m || !std::isfinite(z_ref)) {
                z_ref = 0.0f;
                for (int y = v_start; y < v_end && z_ref == 0.0f; ++y) {
                    for (int x = u_start; x < u_end; ++x) {
                        const float candidate = keyframe.metric_depth_m[static_cast<size_t>(y * w + x)];
                        if (candidate >= min_icp_depth_m && candidate <= max_valid_depth_m && std::isfinite(candidate)) {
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
                    if (z >= min_icp_depth_m && z <= max_valid_depth_m && std::isfinite(z) && std::abs(z - z_ref) <= bin_tol) {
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

struct DepthCorrespondence {
    Eigen::Vector3d pj = Eigen::Vector3d::Zero();
    Eigen::Vector3d qi = Eigen::Vector3d::Zero();
    Eigen::Vector3d mi = Eigen::Vector3d::Zero();
    Eigen::Matrix3d U_omega = Eigen::Matrix3d::Identity();
};

struct SiftResidualObs {
    bool is_forward = true;  // true: source_j 3D -> target_i 2D; false: target_i 3D -> source_j 2D
    Eigen::Vector3d pt_c = Eigen::Vector3d::Zero();
    double u_obs = 0.0;
    double v_obs = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double metric_weight = 1.0;  // dir_scale * depth_weight * (z_ref / f_avg)^2
};

struct GicpCostFunctor {
    Eigen::Vector3d pj;
    Eigen::Vector3d qi;
    Eigen::Matrix3d U_omega;

    template <typename T>
    bool operator()(const T* const q, const T* const t, const T* const log_s, T* res) const {
        const T s = ceres::exp(log_s[0]);
        const T pj_s[3] = {s * T(pj.x()), s * T(pj.y()), s * T(pj.z())};
        T p_rot[3];
        ceres::QuaternionRotatePoint(q, pj_s, p_rot);
        const T dx = p_rot[0] + t[0] - T(qi.x());
        const T dy = p_rot[1] + t[1] - T(qi.y());
        const T dz = p_rot[2] + t[2] - T(qi.z());
        res[0] = T(U_omega(0, 0)) * dx + T(U_omega(0, 1)) * dy + T(U_omega(0, 2)) * dz;
        res[1] = T(U_omega(1, 0)) * dx + T(U_omega(1, 1)) * dy + T(U_omega(1, 2)) * dz;
        res[2] = T(U_omega(2, 0)) * dx + T(U_omega(2, 1)) * dy + T(U_omega(2, 2)) * dz;
        return true;
    }
};

struct PointToPlaneCostFunctor {
    Eigen::Vector3d pj;
    Eigen::Vector3d qi;
    Eigen::Vector3d mi;

    template <typename T>
    bool operator()(const T* const q, const T* const t, const T* const log_s, T* res) const {
        const T s = ceres::exp(log_s[0]);
        const T pj_s[3] = {s * T(pj.x()), s * T(pj.y()), s * T(pj.z())};
        T p_rot[3];
        ceres::QuaternionRotatePoint(q, pj_s, p_rot);
        const T dx = p_rot[0] + t[0] - T(qi.x());
        const T dy = p_rot[1] + t[1] - T(qi.y());
        const T dz = p_rot[2] + t[2] - T(qi.z());
        res[0] = T(mi.x()) * dx + T(mi.y()) * dy + T(mi.z()) * dz;
        return true;
    }
};

struct SiftForwardReprojFunctor {
    Eigen::Vector3d pj;
    double u_obs = 0.0;
    double v_obs = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;

    template <typename T>
    bool operator()(const T* const q, const T* const t, const T* const log_s, T* res) const {
        const T s = ceres::exp(log_s[0]);
        const T pj_s[3] = {s * T(pj.x()), s * T(pj.y()), s * T(pj.z())};
        T p_rot[3];
        ceres::QuaternionRotatePoint(q, pj_s, p_rot);
        const T px = p_rot[0] + t[0];
        const T py = p_rot[1] + t[1];
        const T pz = p_rot[2] + t[2];
        if (pz <= T(1e-4)) {
            return false;
        }
        res[0] = T(fx) * (px / pz) + T(cx) - T(u_obs);
        res[1] = T(fy) * (py / pz) + T(cy) - T(v_obs);
        return true;
    }
};

struct SiftReverseReprojFunctor {
    Eigen::Vector3d pi;
    double u_obs = 0.0;
    double v_obs = 0.0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;

    template <typename T>
    bool operator()(const T* const q, const T* const t, T* res) const {
        const T q_inv[4] = {q[0], -q[1], -q[2], -q[3]};
        const T diff[3] = {T(pi.x()) - t[0], T(pi.y()) - t[1], T(pi.z()) - t[2]};
        T pt_j[3];
        ceres::QuaternionRotatePoint(q_inv, diff, pt_j);
        if (pt_j[2] <= T(1e-4)) {
            return false;
        }
        res[0] = T(fx) * (pt_j[0] / pt_j[2]) + T(cx) - T(u_obs);
        res[1] = T(fy) * (pt_j[1] / pt_j[2]) + T(cy) - T(v_obs);
        return true;
    }
};

struct Se3PriorDegeneracyFunctor {
    double q_prior_inv[4];  // Hamilton (w, x, y, z) of R_prior^T
    double t_prior[3];
    Matrix6d U_prior;       // U_prior^T * U_prior = D_fwd * P_total * D_fwd

    template <typename T>
    bool operator()(const T* const q, const T* const t, T* res) const {
        const T qp_inv[4] = {
            T(q_prior_inv[0]), T(q_prior_inv[1]), T(q_prior_inv[2]), T(q_prior_inv[3])};
        T q_err[4];
        ceres::QuaternionProduct(q, qp_inv, q_err);
        if (q_err[0] < T(0.0)) {
            q_err[0] = -q_err[0];
            q_err[1] = -q_err[1];
            q_err[2] = -q_err[2];
            q_err[3] = -q_err[3];
        }
        const T q_vec_sq = q_err[1] * q_err[1] + q_err[2] * q_err[2] + q_err[3] * q_err[3];
        T dw[3];
        if (q_vec_sq < T(1e-12)) {
            const T inv_qw = T(1.0) / q_err[0];
            const T scale = T(2.0) * inv_qw * (T(1.0) - q_vec_sq * inv_qw * inv_qw / T(3.0));
            dw[0] = scale * q_err[1];
            dw[1] = scale * q_err[2];
            dw[2] = scale * q_err[3];
        } else {
            const T sin_theta = ceres::sqrt(q_vec_sq);
            const T scale = T(2.0) * ceres::atan2(sin_theta, q_err[0]) / sin_theta;
            dw[0] = scale * q_err[1];
            dw[1] = scale * q_err[2];
            dw[2] = scale * q_err[3];
        }

        const T tp[3] = {T(t_prior[0]), T(t_prior[1]), T(t_prior[2])};
        T R_err_tp[3];
        ceres::QuaternionRotatePoint(q_err, tp, R_err_tp);
        const T te[3] = {t[0] - R_err_tp[0], t[1] - R_err_tp[1], t[2] - R_err_tp[2]};

        const T wx_te[3] = {
            dw[1] * te[2] - dw[2] * te[1],
            dw[2] * te[0] - dw[0] * te[2],
            dw[0] * te[1] - dw[1] * te[0]};
        const T w2_te[3] = {
            dw[1] * wx_te[2] - dw[2] * wx_te[1],
            dw[2] * wx_te[0] - dw[0] * wx_te[2],
            dw[0] * wx_te[1] - dw[1] * wx_te[0]};
        const T theta2 = dw[0] * dw[0] + dw[1] * dw[1] + dw[2] * dw[2];
        T c;
        if (theta2 < T(1e-8)) {
            c = T(1.0 / 12.0);
        } else {
            const T theta = ceres::sqrt(theta2);
            const T half = T(0.5) * theta;
            c = (T(1.0) - half * ceres::cos(half) / ceres::sin(half)) / theta2;
        }
        const T xi[6] = {
            te[0] - T(0.5) * wx_te[0] + c * w2_te[0],
            te[1] - T(0.5) * wx_te[1] + c * w2_te[1],
            te[2] - T(0.5) * wx_te[2] + c * w2_te[2],
            dw[0],
            dw[1],
            dw[2]};

        for (int r = 0; r < 6; ++r) {
            T acc = T(0.0);
            for (int k = 0; k < 6; ++k) {
                acc += T(U_prior(r, k)) * xi[k];
            }
            res[r] = acc;
        }
        return true;
    }
};

struct ScalePriorFunctor {
    double sqrt_w_L = 0.0;

    template <typename T>
    bool operator()(const T* const log_s, T* res) const {
        res[0] = T(sqrt_w_L) * log_s[0];
        return true;
    }
};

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
    std::vector<DepthCorrespondence>* out_corrs = nullptr) {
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
            if (pj_f.z() <= 0.0f || nj_f.squaredNorm() < 0.5f) {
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
    std::vector<DepthCorrespondence>* out_corrs = nullptr) {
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
    const double min_z = static_cast<double>(config.min_icp_depth_m);
    const double max_z = static_cast<double>(config.max_icp_depth_m);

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
    double& out_sum_sq_px,
    double* out_sum_sq_range = nullptr,
    std::vector<SiftResidualObs>* out_obs = nullptr) {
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

struct IcpPriorContext {
    Eigen::Matrix4d T_prior_d = Eigen::Matrix4d::Identity();
    Eigen::Matrix4d T_prior_inv = Eigen::Matrix4d::Identity();
    double q_prior_inv[4] = {1.0, 0.0, 0.0, 0.0};
    double t_prior[3] = {0.0, 0.0, 0.0};
    double max_log_scale = 0.0;
};

struct IcpPoseState {
    Eigen::Matrix4d T_ij = Eigen::Matrix4d::Identity();
    double log_scale = 0.0;
    double source_scale = 1.0;
};

struct IcpDepthBaseline {
    int initial_inliers_coarse = 0;
    double initial_rmse_coarse = 0.0;
    int initial_inliers_fine = 0;
    double initial_rmse_fine = 0.0;
    bool compare_at_fine_gate = false;
};

struct IcpSiftBaseline {
    std::vector<std::pair<size_t, size_t>> matches;
    int initial_inliers_coarse = 0;
    double initial_rmse_coarse = 0.0;
    int initial_inliers_fine = 0;
    double initial_rmse_fine = 0.0;
    bool compare_at_fine_gate = false;
};

struct IcpIterationSystem {
    Matrix7d H_combined = Matrix7d::Zero();
    Vector7d b_combined = Vector7d::Zero();
    Matrix7d H_s_comb = Matrix7d::Zero();
    Vector7d b_s_comb = Vector7d::Zero();
    Matrix6d H_s = Matrix6d::Zero();
    Matrix6d P_total = Matrix6d::Zero();
    double L = 0.5;
    Vector7d d_fwd = Vector7d::Ones();
    Vector7d d_inv = Vector7d::Ones();
    int depth_inliers = 0;
    int iter_vis_inliers = 0;
    double iter_vis_w = 0.0;
};

enum class IcpStepStatus {
    kContinue,
    kConverged,
    kFailed,
};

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
    std::vector<DepthCorrespondence>* out_corrs = nullptr) {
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

// Degeneracy-aware eigen-regularization threshold (dimensionless normalized Hessian).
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

// Solves a single regularized Gauss-Newton step from a normalized 7x7 system.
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
    double L_iso = 0.5;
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

    if (max_corr_dist > fine_gate + 1e-4f) {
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
                std::min(1.0, static_cast<double>(vis_inliers) / 30.0);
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
                    result.depth_step_t_mm = static_cast<float>(dt_d.norm() * 1000.0);
                    result.depth_step_r_deg = static_cast<float>(dr_d.norm() * 180.0 / kPiD);
                    result.sift_step_t_mm = static_cast<float>(dt_s.norm() * 1000.0);
                    result.sift_step_r_deg = static_cast<float>(dr_s.norm() * 180.0 / kPiD);
                    const double nt = dt_d.norm() * dt_s.norm();
                    const double nr = dr_d.norm() * dr_s.norm();
                    result.depth_sift_step_t_cos = (nt > 1e-12) ? static_cast<float>(dt_d.dot(dt_s) / nt) : 0.0f;
                    result.depth_sift_step_r_cos = (nr > 1e-12) ? static_cast<float>(dr_d.dot(dr_s) / nr) : 0.0f;
                }
            }
            const double inv_nv = 1.0 / static_cast<double>(vis_inliers);
            const double vis_w = config.sift_reproj_weight *
                std::min(1.0, static_cast<double>(vis_inliers) / 30.0);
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

IcpStepStatus SolveCeresIteration(
    const IcpIterationSystem& sys,
    const IcpPriorContext& prior,
    const std::vector<DepthCorrespondence>& ceres_depth_corrs,
    const std::vector<SiftResidualObs>& ceres_sift_obs,
    int iter,
    bool is_coarse,
    bool use_depth,
    const IcpConfig& config,
    IcpPoseState& state) {
    const Eigen::Matrix4d T_old = state.T_ij;
    const double log_scale_old = state.log_scale;

    Eigen::Quaterniond q_cur(state.T_ij.block<3, 3>(0, 0));
    q_cur.normalize();
    double q_param[4] = {q_cur.w(), q_cur.x(), q_cur.y(), q_cur.z()};
    double t_param[3] = {state.T_ij(0, 3), state.T_ij(1, 3), state.T_ij(2, 3)};
    double log_s_param = state.log_scale;

    ceres::Problem::Options prob_opts;
    prob_opts.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(prob_opts);

    problem.AddParameterBlock(q_param, 4, new ceres::QuaternionManifold());
    problem.AddParameterBlock(t_param, 3);
    problem.AddParameterBlock(&log_s_param, 1);
    if (config.enable_relative_depth_scale) {
        problem.SetParameterLowerBound(&log_s_param, 0, -prior.max_log_scale);
        problem.SetParameterUpperBound(&log_s_param, 0, prior.max_log_scale);
    } else {
        problem.SetParameterBlockConstant(&log_s_param);
    }

    // Stack-owned robust loss functions (lifetime exceeds problem).
    // Use Huber on coarse iterations so large drift (40-90px / 50mm+) keeps a
    // strong linear pull into the convergence basin, and Cauchy on fine iterations
    // (when enabled) to aggressively suppress monocular depth and SIFT outliers.
    const bool use_cauchy_this_iter = config.ceres_use_cauchy_loss && !is_coarse;
    std::unique_ptr<ceres::LossFunction> depth_base_loss;
    std::unique_ptr<ceres::ScaledLoss> depth_scaled_loss;
    if (use_depth && !ceres_depth_corrs.empty()) {
        if (use_cauchy_this_iter) {
            depth_base_loss = std::make_unique<ceres::CauchyLoss>(config.huber_delta_m);
        } else {
            depth_base_loss = std::make_unique<ceres::HuberLoss>(config.huber_delta_m);
        }
        const double w_depth_norm = 1.0 / static_cast<double>(ceres_depth_corrs.size());
        depth_scaled_loss = std::make_unique<ceres::ScaledLoss>(
            depth_base_loss.get(), w_depth_norm, ceres::DO_NOT_TAKE_OWNERSHIP);

        for (const auto& corr : ceres_depth_corrs) {
            if (config.use_plane_to_plane_gicp) {
                auto* cost = new ceres::AutoDiffCostFunction<GicpCostFunctor, 3, 4, 3, 1>(
                    new GicpCostFunctor{corr.pj, corr.qi, corr.U_omega});
                problem.AddResidualBlock(cost, depth_scaled_loss.get(), q_param, t_param, &log_s_param);
            } else {
                auto* cost = new ceres::AutoDiffCostFunction<PointToPlaneCostFunctor, 1, 4, 3, 1>(
                    new PointToPlaneCostFunctor{corr.pj, corr.qi, corr.mi});
                problem.AddResidualBlock(cost, depth_scaled_loss.get(), q_param, t_param, &log_s_param);
            }
        }
    }

    std::unique_ptr<ceres::LossFunction> sift_base_loss;
    std::deque<ceres::ScaledLoss> sift_scaled_losses;
    if (sys.iter_vis_inliers >= config.sift_min_matches && !ceres_sift_obs.empty()) {
        if (use_cauchy_this_iter) {
            sift_base_loss = std::make_unique<ceres::CauchyLoss>(config.sift_huber_px);
        } else {
            sift_base_loss = std::make_unique<ceres::HuberLoss>(config.sift_huber_px);
        }
        const double inv_nv = 1.0 / static_cast<double>(sys.iter_vis_inliers);
        for (const auto& obs : ceres_sift_obs) {
            const double w_eff = sys.iter_vis_w * inv_nv * obs.metric_weight;
            if (w_eff <= 0.0 || !std::isfinite(w_eff)) {
                continue;
            }
            sift_scaled_losses.emplace_back(
                sift_base_loss.get(), w_eff, ceres::DO_NOT_TAKE_OWNERSHIP);
            ceres::LossFunction* loss_ptr = &sift_scaled_losses.back();
            if (obs.is_forward) {
                auto* cost = new ceres::AutoDiffCostFunction<SiftForwardReprojFunctor, 2, 4, 3, 1>(
                    new SiftForwardReprojFunctor{
                        obs.pt_c, obs.u_obs, obs.v_obs, obs.fx, obs.fy, obs.cx, obs.cy});
                problem.AddResidualBlock(cost, loss_ptr, q_param, t_param, &log_s_param);
            } else {
                auto* cost = new ceres::AutoDiffCostFunction<SiftReverseReprojFunctor, 2, 4, 3>(
                    new SiftReverseReprojFunctor{
                        obs.pt_c, obs.u_obs, obs.v_obs, obs.fx, obs.fy, obs.cx, obs.cy});
                problem.AddResidualBlock(cost, loss_ptr, q_param, t_param);
            }
        }
    }

    // VIO prior + per-outer-iteration eigen-projected degeneracy lock.
    Matrix6d P_reg = 0.5 * (sys.P_total + sys.P_total.transpose()) +
                     config.damping_eps * Matrix6d::Identity();
    Matrix6d Q_unscaled = sys.d_fwd.head<6>().asDiagonal() * P_reg * sys.d_fwd.head<6>().asDiagonal();
    Q_unscaled = 0.5 * (Q_unscaled + Q_unscaled.transpose());
    Eigen::LLT<Matrix6d> prior_llt(Q_unscaled);
    if (prior_llt.info() == Eigen::Success) {
        auto* functor = new Se3PriorDegeneracyFunctor();
        for (int k = 0; k < 4; ++k) functor->q_prior_inv[k] = prior.q_prior_inv[k];
        for (int k = 0; k < 3; ++k) functor->t_prior[k] = prior.t_prior[k];
        functor->U_prior = prior_llt.matrixU();
        auto* cost = new ceres::AutoDiffCostFunction<Se3PriorDegeneracyFunctor, 6, 4, 3>(functor);
        problem.AddResidualBlock(cost, nullptr, q_param, t_param);
    }

    if (config.enable_relative_depth_scale && config.prior_scale_reg > 0.0) {
        auto* scale_cost = new ceres::AutoDiffCostFunction<ScalePriorFunctor, 1, 1>(
            new ScalePriorFunctor{std::sqrt(config.prior_scale_reg) * sys.L});
        problem.AddResidualBlock(scale_cost, nullptr, &log_s_param);
    }

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    options.max_num_iterations = std::max(1, config.ceres_inner_iterations);
    options.function_tolerance = 1e-7;
    options.gradient_tolerance = 1e-9;
    options.parameter_tolerance = 1e-7;
    options.num_threads = 1;
    options.minimizer_progress_to_stdout = false;
    options.logging_type = ceres::SILENT;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    if (summary.termination_type == ceres::FAILURE ||
        !std::isfinite(q_param[0]) || !std::isfinite(q_param[1]) ||
        !std::isfinite(q_param[2]) || !std::isfinite(q_param[3]) ||
        !std::isfinite(t_param[0]) || !std::isfinite(t_param[1]) ||
        !std::isfinite(t_param[2]) || !std::isfinite(log_s_param)) {
        LOGW("Ceres ICP solve failed at iter %d: %s", iter, summary.message.c_str());
        return IcpStepStatus::kFailed;
    }

    Eigen::Quaterniond q_new(q_param[0], q_param[1], q_param[2], q_param[3]);
    if (q_new.norm() < 1e-6) {
        return IcpStepStatus::kFailed;
    }
    q_new.normalize();
    state.T_ij.setIdentity();
    state.T_ij.block<3, 3>(0, 0) = q_new.toRotationMatrix();
    state.T_ij.block<3, 1>(0, 3) = Eigen::Vector3d(t_param[0], t_param[1], t_param[2]);
    if (config.enable_relative_depth_scale) {
        state.log_scale = std::clamp(log_s_param, -prior.max_log_scale, prior.max_log_scale);
        state.source_scale = std::exp(state.log_scale);
    }

    const Vector6d outer_delta_xi = LogSe3(state.T_ij * T_old.inverse());
    const double outer_delta_s = std::abs(state.log_scale - log_scale_old);
    return (outer_delta_xi.norm() + outer_delta_s < config.convergence_delta_norm)
        ? IcpStepStatus::kConverged
        : IcpStepStatus::kContinue;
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
            double L_d = 0.5;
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
                double L_s = 0.5;
                Matrix6d H_ss, P_ds;
                sift_dofs = ComputeEigenObservability(
                    H_vis_f.topLeftCorner<6, 6>(), final_sift_inliers, final_sift_range_sq,
                    config, L_s, H_ss, P_ds);
            }
        }
        if (use_depth) {
            if (final_sift_inliers >= config.sift_min_matches) {
                const double vis_w = config.sift_reproj_weight *
                    std::min(1.0, static_cast<double>(final_sift_inliers) / 30.0);
                H_final_comb += (vis_w * static_cast<double>(inliers) /
                                 static_cast<double>(final_sift_inliers)) *
                                H_vis_f.topLeftCorner<6, 6>();
            }
        } else {
            H_final_comb = H_vis_f.topLeftCorner<6, 6>();
        }

        // Compute apples-to-apples SIFT same-gate RMSE ratio.
        if (final_sift_inliers > 0) {
            if (sift_baseline.compare_at_fine_gate && sift_baseline.initial_rmse_fine > 1e-4) {
                sift_same_gate_ratio = final_sift_rmse_px / sift_baseline.initial_rmse_fine;
            } else if (sift_baseline.initial_inliers_coarse < config.sift_min_matches &&
                       final_sift_inliers >= config.sift_min_matches) {
                // Prior was so far off that matches fell outside the coarse gate,
                // whereas optimization/RANSAC brought them inside the fine gate.
                sift_same_gate_ratio = final_sift_rmse_px / std::max(1.0, sift_coarse_gate);
            } else {
                sift_same_gate_ratio = 1.0;
            }
            if (sift_coarse_gate > sift_fine_gate + 1e-4) {
                Matrix7d H_sc_f;
                Vector7d b_sc_f;
                int inl_sc_f = 0;
                double ssq_sc_f = 0.0;
                AccumulateSiftReprojectionSystem(
                    target_i, source_j, sift_baseline.matches, state.T_ij, state.source_scale,
                    sift_coarse_gate, config, H_sc_f, b_sc_f, inl_sc_f, ssq_sc_f);
                const double rmse_sc_f =
                    (inl_sc_f > 0) ? std::sqrt(ssq_sc_f / static_cast<double>(inl_sc_f)) : 1e6;
                if (sift_baseline.compare_at_fine_gate && sift_baseline.initial_rmse_coarse > 1e-4) {
                    const double coarse_ratio = rmse_sc_f / sift_baseline.initial_rmse_coarse;
                    sift_same_gate_ratio = std::max(sift_same_gate_ratio, coarse_ratio);
                } else if (sift_baseline.initial_inliers_coarse >= config.sift_min_matches &&
                           sift_baseline.initial_rmse_coarse > 1e-4) {
                    sift_same_gate_ratio = rmse_sc_f / sift_baseline.initial_rmse_coarse;
                }
                if (!use_depth) {
                    if (sift_baseline.initial_inliers_coarse >= config.sift_min_matches &&
                        inl_sc_f < static_cast<int>(config.min_sift_inlier_retention *
                                                    sift_baseline.initial_inliers_coarse)) {
                        return false;
                    }
                    if (sift_baseline.initial_inliers_coarse >= config.sift_min_matches &&
                        sift_baseline.initial_rmse_coarse > 1e-4 &&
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
        double L_final = 0.5;
        Matrix6d H_s_final;
        Matrix6d P_degen_final;
        well_constrained_dofs = ComputeEigenObservability(
            H_final_comb, inliers, sum_sq_range, config, L_final, H_s_final, P_degen_final);

        // Apples-to-apples verification at the exact same gate as initial_rmse so ICP
        // cannot fake lower RMSE by discarding correspondences via a narrower gate.
        same_gate_ratio = (depth_baseline.initial_rmse_fine > 1e-6)
            ? (final_rmse / depth_baseline.initial_rmse_fine)
            : 1.0;
        if (max_corr_dist > fine_gate + 1e-4f) {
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
                sift_same_gate_ratio < 0.85;
            const double eff_coarse_inlier_ret = sift_strongly_improved
                ? (config.min_coarse_inlier_retention * 0.85)
                : config.min_coarse_inlier_retention;
            if (inliers_same < static_cast<int>(eff_coarse_inlier_ret * depth_baseline.initial_inliers_coarse)) {
                return false;
            }
            const double rmse_same = std::sqrt(sum_sq_same / static_cast<double>(std::max(1, inliers_same)));
            const double eff_coarse_rmse_ratio = sift_strongly_improved
                ? std::max(config.max_coarse_rmse_ratio, 1.25)
                : config.max_coarse_rmse_ratio;
            const double max_allowed_coarse_rmse = std::max(
                depth_baseline.initial_rmse_coarse * eff_coarse_rmse_ratio,
                depth_baseline.initial_rmse_coarse + 0.0002);
            if (!std::isfinite(rmse_same) || rmse_same > max_allowed_coarse_rmse) {
                return false;
            }
            if (depth_baseline.compare_at_fine_gate) {
                // Require genuine improvement at BOTH fine gate and coarse gate.
                const double coarse_ratio = (depth_baseline.initial_rmse_coarse > 1e-6)
                    ? (rmse_same / depth_baseline.initial_rmse_coarse)
                    : 1.0;
                same_gate_ratio = std::max(same_gate_ratio, coarse_ratio);
                const double eff_fine_inlier_ret = sift_strongly_improved
                    ? (config.min_fine_inlier_retention * 0.85)
                    : config.min_fine_inlier_retention;
                if (inliers < static_cast<int>(eff_fine_inlier_ret * depth_baseline.initial_inliers_fine)) {
                    return false;
                }
            } else {
                same_gate_ratio = (depth_baseline.initial_rmse_coarse > 1e-6)
                    ? (rmse_same / depth_baseline.initial_rmse_coarse)
                    : 1.0;
            }
        }
    }

    const Eigen::Matrix4f refined_f = OrthonormalizePose(state.T_ij.cast<float>());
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
    result.estimated_source_scale = static_cast<float>(state.source_scale);
    return true;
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
    prior.max_log_scale = std::log(1.0 + std::clamp(config.max_relative_scale_deviation, 0.01, 0.35));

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
            diag.depth_rmse_mm = static_cast<float>(std::sqrt(ssq_d / static_cast<double>(inl_d)) * 1000.0);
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
                if (pj_f.z() <= 0.0f || nj_f.squaredNorm() < 0.5f) continue;
                const Eigen::Vector3d p = R_ij * pj_f.cast<double>() + t_ij;
                if (p.z() < config.min_icp_depth_m || p.z() > config.max_icp_depth_m) continue;
                const int iu = static_cast<int>(std::floor(p.x() * fx / p.z() + cx));
                const int iv = static_cast<int>(std::floor(p.y() * fy / p.z() + cy));
                if (iu < 0 || iu >= tw || iv < 0 || iv >= th) continue;
                const size_t t_idx = static_cast<size_t>(iv * tw + iu);
                const Eigen::Vector3f& qi_f = target_i.points_c[t_idx];
                const Eigen::Vector3f& mi_f = target_i.normals_c[t_idx];
                if (qi_f.z() <= 0.0f || mi_f.squaredNorm() < 0.5f) continue;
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
            diag.depth_signed_mean_mm = static_cast<float>((signed_sum / static_cast<double>(signed_cnt)) * 1000.0);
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

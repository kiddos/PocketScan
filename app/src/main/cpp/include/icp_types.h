#ifndef POCKETSCAN_ICP_TYPES_H
#define POCKETSCAN_ICP_TYPES_H

#include <Eigen/Core>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace pocketscan::icp_detail {

constexpr double kPiD = 3.14159265358979323846;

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

struct SiftRansacResult {
    Eigen::Matrix4d T_ij = Eigen::Matrix4d::Identity();
    std::vector<std::pair<size_t, size_t>> inlier_matches;
    double best_cost = std::numeric_limits<double>::infinity();
    double prior_cost = std::numeric_limits<double>::infinity();
    bool improved_over_prior = false;
};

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

}  // namespace pocketscan::icp_detail

#endif  // POCKETSCAN_ICP_TYPES_H

#include "icp_ceres_solver.h"

#include <Eigen/Cholesky>
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <memory>

#include "pocketscan_log.h"
#include "se3_math.h"

#define LOGW(...) POCKETSCAN_LOGW("PocketScanPoseGraph", __VA_ARGS__)

namespace pocketscan::icp_detail {

namespace {

constexpr double kMinProjDepthEps = 1e-4;
constexpr double kSmallQuatVecSqEps = 1e-12;
constexpr double kSmallQuatThird = 3.0;
constexpr double kSmallAngleSqEps = 1e-8;
constexpr double kSmallAngleSeriesC = 1.0 / 12.0;
constexpr double kMinQuatNormEps = 1e-6;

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
        if (pz <= T(kMinProjDepthEps)) {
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
        if (pt_j[2] <= T(kMinProjDepthEps)) {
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
        if (q_vec_sq < T(kSmallQuatVecSqEps)) {
            const T inv_qw = T(1.0) / q_err[0];
            const T scale = T(2.0) * inv_qw * (T(1.0) - q_vec_sq * inv_qw * inv_qw / T(kSmallQuatThird));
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
        if (theta2 < T(kSmallAngleSqEps)) {
            c = T(kSmallAngleSeriesC);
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

}  // namespace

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
    options.function_tolerance = config.ceres_function_tolerance;
    options.gradient_tolerance = config.ceres_gradient_tolerance;
    options.parameter_tolerance = config.ceres_parameter_tolerance;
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
    if (q_new.norm() < kMinQuatNormEps) {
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

}  // namespace pocketscan::icp_detail

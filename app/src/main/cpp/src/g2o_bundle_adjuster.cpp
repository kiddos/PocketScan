#include "g2o_bundle_adjuster.h"
#include "pocketscan_log.h"

#define LOGI(...) POCKETSCAN_LOGI("PocketScanPoseGraph", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanPoseGraph", __VA_ARGS__)

#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

#include "g2o/core/base_fixed_sized_edge.h"
#include "g2o/core/base_unary_edge.h"
#include "g2o/core/base_vertex.h"
#include "g2o/core/block_solver.h"
#include "g2o/core/optimization_algorithm_levenberg.h"
#include "g2o/core/robust_kernel_impl.h"
#include "g2o/core/sparse_optimizer.h"
#include "g2o/solvers/eigen/linear_solver_eigen.h"
#include "g2o/types/sba/edge_se3_expmap.h"
#include "g2o/types/sba/vertex_se3_expmap.h"
#include "se3_math.h"

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr double kDefaultMinAffineScale = 0.4;
constexpr double kDefaultMaxAffineScale = 2.5;
constexpr double kDefaultMaxAffineShift = 1.5;

// Internal numerical floors and scaling constants
constexpr double kAnchorInvDepthScaleFloor = 0.20;
constexpr double kMinSurfaceZScaleM = 0.25;
constexpr double kMinProjectedDepthM = 0.10;
constexpr double kMinSurfaceInvDepthScale = 0.20;
constexpr double kLockedShiftPriorInfo = 1e4;
constexpr float kMinSurfacePointZM = 0.10f;
constexpr float kMinValidNormalSqNorm = 0.5f;
constexpr double kCostConvergenceEps = 1e-6;
constexpr float kMetersToMillimeters = 1000.0f;
constexpr float kFractionToPercent = 100.0f;
constexpr float kInitialMinAffineSentinel = 10.0f;

// SetBaConfig clamping bounds
constexpr int kMinLocalBaGraphDistance = 0;
constexpr int kMaxLocalBaGraphDistance = 3;
constexpr float kMinLocalBaCovisibility = 0.05f;
constexpr float kMaxLocalBaCovisibility = 0.90f;
constexpr float kMaxScaleDeviationLimit = 0.60f;
constexpr float kMinSurfaceWeightScale = 0.05f;
constexpr float kMaxSurfaceWeightScale = 10.0f;
constexpr float kMinVioPriorScale = 0.1f;
constexpr float kMaxVioPriorScale = 10.0f;
constexpr int kMinSlidingWindowInterval = 0;
constexpr int kMaxSlidingWindowInterval = 60;
constexpr int kMinSlidingWindowSize = 4;
constexpr int kMaxSlidingWindowSize = 30;
constexpr int kMinGlobalIterations = 1;
constexpr int kMaxGlobalIterations = 50;
constexpr size_t kMinLoopSeparationFloor = 2;
constexpr float kMinLoopTranslationMFloor = 0.01f;

g2o::SE3Quat Matrix4fToSe3Quat(const Eigen::Matrix4f& T) {
    Eigen::Matrix3d R = T.block<3, 3>(0, 0).cast<double>();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
    R = svd.matrixU() * svd.matrixV().transpose();
    if (R.determinant() < 0.0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1.0;
        R = U * svd.matrixV().transpose();
    }
    const Eigen::Vector3d t = T.block<3, 1>(0, 3).cast<double>();
    return g2o::SE3Quat(Eigen::Quaterniond(R).normalized(), t);
}

Eigen::Matrix4f Se3QuatToMatrix4f(const g2o::SE3Quat& q) {
    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
    T.block<3, 3>(0, 0) = q.rotation().toRotationMatrix().cast<float>();
    T.block<3, 1>(0, 3) = q.translation().cast<float>();
    return T;
}

class VertexAffineInvDepth : public g2o::BaseVertex<2, Eigen::Vector2d> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    VertexAffineInvDepth(
        double min_a = kDefaultMinAffineScale,
        double max_a = kDefaultMaxAffineScale,
        double max_b = kDefaultMaxAffineShift,
        bool lock_shift = false)
        : min_a_(min_a), max_a_(max_a), max_b_(max_b), lock_shift_(lock_shift) {
        setToOriginImpl();
    }

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    void setToOriginImpl() override { _estimate << 1.0, 0.0; }

    void oplusImpl(const double* update) override {
        _estimate[0] = std::clamp(_estimate[0] + update[0], min_a_, max_a_);
        if (lock_shift_) {
            _estimate[1] = 0.0;
        } else {
            _estimate[1] = std::clamp(_estimate[1] + update[1], -max_b_, max_b_);
        }
    }

private:
    double min_a_;
    double max_a_;
    double max_b_;
    bool lock_shift_;
};

class EdgeAffinePrior
    : public g2o::BaseUnaryEdge<2, Eigen::Vector2d, VertexAffineInvDepth> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    void computeError() override {
        const auto* v = static_cast<const VertexAffineInvDepth*>(_vertices[0]);
        _error = v->estimate() - _measurement;
    }

    void linearizeOplus() override {
        _jacobianOplusXi = Eigen::Matrix2d::Identity();
    }
};

class EdgeMetricDepthAnchor
    : public g2o::BaseUnaryEdge<1, double, VertexAffineInvDepth> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit EdgeMetricDepthAnchor(double d_kf) : d_kf_(d_kf) {}

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    void computeError() override {
        const auto* v = static_cast<const VertexAffineInvDepth*>(_vertices[0]);
        const double inv_scale = 1.0 / std::max(kAnchorInvDepthScaleFloor, _measurement);
        _error[0] = ((v->estimate()[0] * d_kf_ + v->estimate()[1]) - _measurement) * inv_scale;
    }

    void linearizeOplus() override {
        const double inv_scale = 1.0 / std::max(kAnchorInvDepthScaleFloor, _measurement);
        _jacobianOplusXi(0, 0) = d_kf_ * inv_scale;
        _jacobianOplusXi(0, 1) = inv_scale;
    }

private:
    double d_kf_;
};

class EdgePosePrior
    : public g2o::BaseUnaryEdge<6, g2o::SE3Quat, g2o::VertexSE3Expmap> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    void computeError() override {
        const auto* v = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        _error = (_measurement.inverse() * v->estimate()).log();
    }
};

class EdgeMultiViewSurface
    : public g2o::BaseFixedSizedEdge<
          2,
          Eigen::Vector2d,
          g2o::VertexSE3Expmap,
          VertexAffineInvDepth,
          g2o::VertexSE3Expmap,
          VertexAffineInvDepth> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    EdgeMultiViewSurface(
        const Eigen::Vector3d& ray_i,
        double d_i,
        const Eigen::Vector3d& ray_j,
        double d_j,
        const Eigen::Vector3d& normal_j,
        double min_inv_depth_m = PoseGraph::kDefaultMinInvDepthM)
        : ray_i_(ray_i), d_i_(d_i), ray_j_(ray_j), d_j_(d_j), normal_j_(normal_j),
          min_inv_depth_m_(min_inv_depth_m) {
        setMeasurement(Eigen::Vector2d::Zero());
    }

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    void computeError() override {
        const auto* v_pose_i = static_cast<const g2o::VertexSE3Expmap*>(_vertices[0]);
        const auto* v_aff_i = static_cast<const VertexAffineInvDepth*>(_vertices[1]);
        const auto* v_pose_j = static_cast<const g2o::VertexSE3Expmap*>(_vertices[2]);
        const auto* v_aff_j = static_cast<const VertexAffineInvDepth*>(_vertices[3]);

        const double d_i_corr = std::max(
            v_aff_i->estimate()[0] * d_i_ + v_aff_i->estimate()[1],
            min_inv_depth_m_);
        const double d_j_corr = std::max(
            v_aff_j->estimate()[0] * d_j_ + v_aff_j->estimate()[1],
            min_inv_depth_m_);

        const Eigen::Vector3d p_i_c = ray_i_ / d_i_corr;
        const Eigen::Vector3d p_j_c = ray_j_ / d_j_corr;

        const g2o::SE3Quat T_wc_i = v_pose_i->estimate().inverse();
        const g2o::SE3Quat& T_cw_j = v_pose_j->estimate();
        const Eigen::Vector3d p_in_j = T_cw_j.map(T_wc_i.map(p_i_c));

        const double z_scale = std::max(kMinSurfaceZScaleM, 0.5 * (p_i_c.z() + p_j_c.z()));
        _error[0] = normal_j_.dot(p_in_j - p_j_c) / z_scale;
        const double d_in_j = 1.0 / std::max(p_in_j.z(), kMinProjectedDepthM);
        const double d_scale = std::max(kMinSurfaceInvDepthScale, 0.5 * (d_in_j + d_j_corr));
        _error[1] = (d_in_j - d_j_corr) / d_scale;
    }

private:
    Eigen::Vector3d ray_i_;
    double d_i_;
    Eigen::Vector3d ray_j_;
    double d_j_;
    Eigen::Vector3d normal_j_;
    double min_inv_depth_m_;
};

bool PairTouchesRefinedAndActive(
    size_t idx_i,
    size_t idx_j,
    size_t total_n,
    const std::vector<int>& node_to_local,
    const std::vector<G2oBundleAdjuster::NodeBaState>& node_states) {
    if (idx_i >= total_n || idx_j >= total_n) {
        return false;
    }
    if (node_to_local[idx_i] < 0 || node_to_local[idx_j] < 0) {
        return false;
    }
    return (node_states[idx_i] == G2oBundleAdjuster::NodeBaState::kRefined ||
            node_states[idx_j] == G2oBundleAdjuster::NodeBaState::kRefined);
}

void AddAffineAnchorAndPriorEdges(
    g2o::SparseOptimizer& optimizer,
    VertexAffineInvDepth* v_aff,
    const PoseGraphNode& node,
    const BaConfig& cfg,
    size_t* metric_anchor_edges_added) {
    if (!node.metric_anchors.empty()) {
        const double anchor_var = cfg.metric_anchor_sigma * cfg.metric_anchor_sigma;
        const double anchor_norm =
            (1.0 / static_cast<double>(node.metric_anchors.size())) * (1.0 / anchor_var);
        for (const auto& a : node.metric_anchors) {
            auto* anchor_edge = new EdgeMetricDepthAnchor(1.0 / static_cast<double>(a.z_kf_m));
            anchor_edge->setVertex(0, v_aff);
            anchor_edge->setMeasurement(1.0 / static_cast<double>(a.z_arcore_m));
            Eigen::Matrix<double, 1, 1> info;
            info(0, 0) = anchor_norm * std::max(cfg.min_metric_anchor_weight, static_cast<double>(a.weight));
            anchor_edge->setInformation(info);
            auto* rk = new g2o::RobustKernelHuber();
            rk->setDelta(cfg.metric_anchor_huber_delta);
            anchor_edge->setRobustKernel(rk);
            optimizer.addEdge(anchor_edge);
            if (metric_anchor_edges_added != nullptr) {
                ++(*metric_anchor_edges_added);
            }
        }
    }

    auto* prior_edge = new EdgeAffinePrior();
    prior_edge->setVertex(0, v_aff);
    prior_edge->setMeasurement(Eigen::Vector2d(1.0, 0.0));
    const double anchor_w =
        !node.metric_anchors.empty() ? cfg.affine_prior_strong_weight
        : (node.arcore_anchor_count >= cfg.affine_prior_strong_anchor_count
               ? cfg.affine_prior_strong_weight
               : (node.arcore_anchor_count > 0 ? cfg.affine_prior_weak_weight
                                               : cfg.affine_prior_unanchored_weight));
    Eigen::Matrix2d prior_info = Eigen::Matrix2d::Zero();
    prior_info(0, 0) = anchor_w;
    prior_info(1, 1) = cfg.lock_depth_shift ? kLockedShiftPriorInfo : (anchor_w * 0.5);
    prior_edge->setInformation(prior_info);
    optimizer.addEdge(prior_edge);
}

size_t AddSe3Edges(
    g2o::SparseOptimizer& optimizer,
    const std::vector<PoseGraphEdge>& edges,
    size_t total_n,
    const std::vector<int>& node_to_local,
    const std::vector<G2oBundleAdjuster::NodeBaState>& node_states,
    const std::vector<g2o::VertexSE3Expmap*>& pose_vertices,
    const BaConfig& cfg,
    double vio_scale) {
    size_t pose_edges_added = 0;
    for (const auto& e : edges) {
        if (!PairTouchesRefinedAndActive(e.source_idx, e.target_idx, total_n, node_to_local, node_states)) {
            continue;
        }
        const size_t li = static_cast<size_t>(node_to_local[e.source_idx]);
        const size_t lj = static_cast<size_t>(node_to_local[e.target_idx]);

        auto* se3_edge = new g2o::EdgeSE3Expmap();
        se3_edge->setVertex(0, pose_vertices[li]);
        se3_edge->setVertex(1, pose_vertices[lj]);
        // EdgeSE3Expmap error = log(v2^-1 * C * v1) = log(T_wc_j * C * T_cw_i) -> C = T_ij^-1
        se3_edge->setMeasurement(Matrix4fToSe3Quat(e.T_ij).inverse());

        Eigen::Matrix<double, 6, 6> info = Eigen::Matrix<double, 6, 6>::Zero();
        const double w = static_cast<double>(e.weight) * vio_scale;
        // SE3Quat::log() ordering: [0..2] = omega (rot), [3..5] = upsilon (trans)
        info.block<3, 3>(0, 0) = (cfg.se3_edge_rot_info * w) * Eigen::Matrix3d::Identity();
        info.block<3, 3>(3, 3) = (cfg.se3_edge_trans_info * w) * Eigen::Matrix3d::Identity();
        se3_edge->setInformation(info);

        auto* rk = new g2o::RobustKernelHuber();
        rk->setDelta(e.is_loop_closure ? cfg.se3_loop_huber_delta : cfg.se3_odom_huber_delta);
        se3_edge->setRobustKernel(rk);
        optimizer.addEdge(se3_edge);
        ++pose_edges_added;
    }
    return pose_edges_added;
}

void AddSurfaceFactors(
    g2o::SparseOptimizer& optimizer,
    const std::vector<PoseGraphNode>& nodes,
    const std::vector<int>& node_to_local,
    const std::vector<G2oBundleAdjuster::NodeBaState>& node_states,
    const std::vector<g2o::VertexSE3Expmap*>& pose_vertices,
    const std::vector<VertexAffineInvDepth*>& affine_vertices,
    double surface_scale,
    size_t idx_i,
    size_t idx_j,
    bool is_loop,
    size_t& surface_edges_added,
    size_t& loop_surface_pairs,
    const BaConfig& cfg,
    float min_valid_depth_m,
    float max_valid_depth_m,
    const Eigen::Matrix4f* refined_T_ij = nullptr) {
    if (!PairTouchesRefinedAndActive(idx_i, idx_j, nodes.size(), node_to_local, node_states)) {
        return;
    }
    const PoseGraphNode& ni = nodes[idx_i];
    const PoseGraphNode& nj = nodes[idx_j];
    if (ni.icp_cloud.valid_count < cfg.surface_min_cloud_points ||
        nj.icp_cloud.valid_count < cfg.surface_min_cloud_points) {
        return;
    }
    if (ni.icp_cloud.intrinsics.width <= 0 || nj.icp_cloud.intrinsics.width <= 0) {
        return;
    }

    const Eigen::Matrix4f T_ji = (refined_T_ij != nullptr)
        ? refined_T_ij->inverse().eval()
        : (nj.T_wc.inverse() * ni.T_wc).eval();
    const Eigen::Matrix3f R_ji = T_ji.block<3, 3>(0, 0);
    const Eigen::Vector3f t_ji = T_ji.block<3, 1>(0, 3);

    const int wi = ni.icp_cloud.intrinsics.width;
    const int hi = ni.icp_cloud.intrinsics.height;
    const int wj = nj.icp_cloud.intrinsics.width;
    const int hj = nj.icp_cloud.intrinsics.height;
    const Intrinsics& Kj = nj.icp_cloud.intrinsics;

    const size_t li = static_cast<size_t>(node_to_local[idx_i]);
    const size_t lj = static_cast<size_t>(node_to_local[idx_j]);

    const int step = std::max(1, std::min(wi, hi) / std::max(1, cfg.surface_grid_divisions));
    const size_t max_factors_per_pair = cfg.surface_max_factors_per_pair;
    struct SurfaceCorr {
        Eigen::Vector3d ray_i;
        double d_i;
        Eigen::Vector3d ray_j;
        double d_j;
        Eigen::Vector3d normal_j;
    };
    std::vector<SurfaceCorr> pair_corrs;
    pair_corrs.reserve(max_factors_per_pair);

    for (int v = step / 2; v < hi && pair_corrs.size() < max_factors_per_pair; v += step) {
        for (int u = step / 2; u < wi && pair_corrs.size() < max_factors_per_pair; u += step) {
            const size_t idx_src = static_cast<size_t>(v * wi + u);
            const Eigen::Vector3f& p_i = ni.icp_cloud.points_c[idx_src];
            const Eigen::Vector3f& n_i = ni.icp_cloud.normals_c[idx_src];
            if (p_i.z() <= kMinSurfacePointZM || n_i.squaredNorm() < kMinValidNormalSqNorm) {
                continue;
            }

            const Eigen::Vector3f p_i_scaled = p_i / std::max(cfg.min_affine_scale, ni.affine_a);
            const Eigen::Vector3f p_proj = R_ji * p_i_scaled + t_ji;
            if (p_proj.z() < min_valid_depth_m || p_proj.z() > max_valid_depth_m) {
                continue;
            }

            const int uj = static_cast<int>(std::lround((Kj.fx * p_proj.x() / p_proj.z()) + Kj.cx));
            const int vj = static_cast<int>(std::lround((Kj.fy * p_proj.y() / p_proj.z()) + Kj.cy));
            if (uj < 0 || uj >= wj || vj < 0 || vj >= hj) {
                continue;
            }

            const size_t idx_dst = static_cast<size_t>(vj * wj + uj);
            const Eigen::Vector3f& p_j = nj.icp_cloud.points_c[idx_dst];
            const Eigen::Vector3f& n_j = nj.icp_cloud.normals_c[idx_dst];
            if (p_j.z() <= kMinSurfacePointZM || n_j.squaredNorm() < kMinValidNormalSqNorm) {
                continue;
            }

            const float depth_gate = std::max(
                cfg.surface_depth_gate_min_m,
                cfg.surface_depth_gate_rel * p_proj.z());
            if (std::abs(p_proj.z() - p_j.z() / std::max(cfg.min_affine_scale, nj.affine_a)) > depth_gate) {
                continue;
            }
            const Eigen::Vector3f n_i_in_j = R_ji * n_i;
            if (n_i_in_j.dot(n_j) < cfg.surface_min_normal_cos) {
                continue;
            }

            pair_corrs.push_back({
                Eigen::Vector3d(p_i.x() / p_i.z(), p_i.y() / p_i.z(), 1.0),
                1.0 / static_cast<double>(p_i.z()),
                Eigen::Vector3d(p_j.x() / p_j.z(), p_j.y() / p_j.z(), 1.0),
                1.0 / static_cast<double>(p_j.z()),
                n_j.cast<double>().normalized()});
        }
    }

    if (!pair_corrs.empty()) {
        const double pair_conf = std::clamp(
            static_cast<double>(std::min(ni.alignment_confidence, nj.alignment_confidence)),
            cfg.surface_min_pair_confidence, 1.0);
        const double pair_norm = (surface_scale * pair_conf) / static_cast<double>(pair_corrs.size());
        Eigen::Matrix2d info = Eigen::Matrix2d::Zero();
        info(0, 0) = pair_norm * (1.0 / (cfg.surface_plane_sigma_m * cfg.surface_plane_sigma_m));
        info(1, 1) = pair_norm * (1.0 / (cfg.surface_inv_depth_sigma * cfg.surface_inv_depth_sigma));

        for (const auto& c : pair_corrs) {
            const double z_mean = 0.5 * ((1.0 / std::max(cfg.min_inv_depth_m, c.d_i)) +
                                         (1.0 / std::max(cfg.min_inv_depth_m, c.d_j)));
            const double z_factor = cfg.surface_depth_weight_ref_m /
                                    std::max(cfg.surface_depth_weight_ref_m, z_mean);
            const Eigen::Matrix2d c_info = info * (z_factor * z_factor);
            auto* surf_edge = new EdgeMultiViewSurface(
                c.ray_i, c.d_i, c.ray_j, c.d_j, c.normal_j, cfg.min_inv_depth_m);
            surf_edge->setVertex(0, pose_vertices[li]);
            surf_edge->setVertex(1, affine_vertices[li]);
            surf_edge->setVertex(2, pose_vertices[lj]);
            surf_edge->setVertex(3, affine_vertices[lj]);
            surf_edge->setInformation(c_info);

            if (is_loop) {
                auto* rk = new g2o::RobustKernelDCS();
                rk->setDelta(cfg.surface_loop_dcs_delta);
                surf_edge->setRobustKernel(rk);
            } else {
                auto* rk = new g2o::RobustKernelHuber();
                rk->setDelta(cfg.surface_huber_delta);
                surf_edge->setRobustKernel(rk);
            }
            optimizer.addEdge(surf_edge);
            ++surface_edges_added;
        }
        if (is_loop) {
            ++loop_surface_pairs;
        }
    }
}

void AddNonAdjacentCovisibleSurfacePairs(
    g2o::SparseOptimizer& optimizer,
    const std::vector<PoseGraphNode>& nodes,
    const std::vector<int>& node_to_local,
    const std::vector<G2oBundleAdjuster::NodeBaState>& node_states,
    const std::vector<g2o::VertexSE3Expmap*>& pose_vertices,
    const std::vector<VertexAffineInvDepth*>& affine_vertices,
    double surface_scale,
    size_t& surface_edges_added,
    size_t& loop_surface_pairs,
    const BaConfig& cfg,
    float min_valid_depth_m,
    float max_valid_depth_m) {
    const size_t total_n = nodes.size();
    const size_t min_non_adj_gap = cfg.local_surface_neighbor_span + 1;
    for (size_t i = 0; i < total_n; ++i) {
        if (node_to_local[i] < 0 || nodes[i].icp_cloud.valid_count < cfg.surface_min_cloud_points) {
            continue;
        }
        const Eigen::Vector3f fwd_i = nodes[i].T_wc.block<3, 1>(0, 2).normalized();
        std::vector<std::pair<float, size_t>> partners;
        for (size_t j = 0; j < i; ++j) {
            if (i < j + min_non_adj_gap || node_to_local[j] < 0 ||
                nodes[j].icp_cloud.valid_count < cfg.surface_min_cloud_points) {
                continue;
            }
            if (!PairTouchesRefinedAndActive(j, i, total_n, node_to_local, node_states)) {
                continue;
            }
            const Eigen::Vector3f fwd_j = nodes[j].T_wc.block<3, 1>(0, 2).normalized();
            if (fwd_i.dot(fwd_j) < cfg.non_adjacent_surface_min_dir_cos) {
                continue;
            }
            const float covis = 0.5f * (
                PoseGraph::ComputeCovisibilityRatio(nodes[j], nodes[i], min_valid_depth_m, max_valid_depth_m) +
                PoseGraph::ComputeCovisibilityRatio(nodes[i], nodes[j], min_valid_depth_m, max_valid_depth_m));
            if (covis >= cfg.non_adjacent_surface_min_covisibility) {
                partners.emplace_back(covis, j);
            }
        }
        std::sort(partners.begin(), partners.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t n_add = std::min(cfg.non_adjacent_surface_max_partners, partners.size());
        for (size_t p = 0; p < n_add; ++p) {
            AddSurfaceFactors(
                optimizer, nodes, node_to_local, node_states,
                pose_vertices, affine_vertices, surface_scale,
                partners[p].second, i, /*is_loop=*/false,
                surface_edges_added, loop_surface_pairs,
                cfg, min_valid_depth_m, max_valid_depth_m);
        }
    }
}

}  // namespace

void G2oBundleAdjuster::Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    last_local_ba_node_count_ = 0;
}

void G2oBundleAdjuster::SetBaConfig(const BaConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    ba_config_ = config;
    ba_config_.local_ba_graph_distance = std::clamp(
        ba_config_.local_ba_graph_distance, kMinLocalBaGraphDistance, kMaxLocalBaGraphDistance);
    ba_config_.local_ba_min_covisibility = std::clamp(
        ba_config_.local_ba_min_covisibility, kMinLocalBaCovisibility, kMaxLocalBaCovisibility);
    ba_config_.max_scale_deviation = std::clamp(
        ba_config_.max_scale_deviation, 0.0f, kMaxScaleDeviationLimit);
    ba_config_.surface_weight_scale = std::clamp(
        ba_config_.surface_weight_scale, kMinSurfaceWeightScale, kMaxSurfaceWeightScale);
    ba_config_.vio_prior_scale = std::clamp(
        ba_config_.vio_prior_scale, kMinVioPriorScale, kMaxVioPriorScale);
    ba_config_.sliding_window_interval = std::clamp(
        ba_config_.sliding_window_interval, kMinSlidingWindowInterval, kMaxSlidingWindowInterval);
    ba_config_.sliding_window_size = std::clamp(
        ba_config_.sliding_window_size, kMinSlidingWindowSize, kMaxSlidingWindowSize);
    ba_config_.global_iterations = std::clamp(
        ba_config_.global_iterations, kMinGlobalIterations, kMaxGlobalIterations);
}

BaConfig G2oBundleAdjuster::GetBaConfig() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ba_config_;
}

void G2oBundleAdjuster::SetMinLoopSeparation(size_t min_sep) {
    std::lock_guard<std::mutex> lock(mutex_);
    min_loop_separation_ = std::max(kMinLoopSeparationFloor, min_sep);
}

void G2oBundleAdjuster::SetMaxLoopTranslationM(float max_trans_m) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_loop_translation_m_ = std::max(kMinLoopTranslationMFloor, max_trans_m);
}

std::vector<G2oBundleAdjuster::NodeBaState> G2oBundleAdjuster::ComputeCovisibilityLocalBaStates(
    const PoseGraph& graph,
    size_t seed_start_idx) const {
    BaConfig cfg;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cfg = ba_config_;
    }

    const std::vector<PoseGraphNode> nodes = graph.GetNodesSnapshot();
    const std::vector<PoseGraphEdge> edges = graph.GetEdgesSnapshot();
    const size_t n = nodes.size();
    std::vector<NodeBaState> states(n, NodeBaState::kIgnored);
    if (n == 0) {
        return states;
    }

    // Build undirected covisibility graph over [0, n)
    std::vector<std::vector<size_t>> adj(n);
    auto add_undirected = [&](size_t u, size_t v) {
        if (u < n && v < n && u != v) {
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
    };
    for (const auto& e : edges) {
        add_undirected(e.source_idx, e.target_idx);
    }
    const float min_covis = cfg.local_ba_min_covisibility;
    constexpr float kCos45Deg = 0.70710678f;
    for (size_t i = 0; i < n; ++i) {
        const Eigen::Vector3f fwd_i = nodes[i].T_wc.block<3, 1>(0, 2).normalized();
        for (size_t j = i + 1; j < n; ++j) {
            const Eigen::Vector3f fwd_j = nodes[j].T_wc.block<3, 1>(0, 2).normalized();
            if (fwd_i.dot(fwd_j) < kCos45Deg) {
                continue;
            }
            const float sym_covis = 0.5f * (
                PoseGraph::ComputeCovisibilityRatio(nodes[i], nodes[j]) +
                PoseGraph::ComputeCovisibilityRatio(nodes[j], nodes[i]));
            if (sym_covis >= min_covis) {
                add_undirected(i, j);
            }
        }
    }

    // Multi-source BFS from newly added keyframes (d = 0)
    std::vector<int> dist(n, -1);
    std::vector<size_t> queue;
    queue.reserve(n);
    const size_t clamped_seed = std::min(seed_start_idx, n - 1);
    for (size_t i = clamped_seed; i < n; ++i) {
        dist[i] = 0;
        queue.push_back(i);
    }

    const int D = std::max(0, cfg.local_ba_graph_distance);
    size_t head = 0;
    while (head < queue.size()) {
        const size_t u = queue[head++];
        if (dist[u] >= D + 1) {
            continue;
        }
        for (size_t v : adj[u]) {
            if (dist[v] == -1) {
                dist[v] = dist[u] + 1;
                queue.push_back(v);
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (dist[i] >= 0 && dist[i] <= D) {
            states[i] = NodeBaState::kRefined;
        } else if (dist[i] == D + 1) {
            states[i] = NodeBaState::kConstant;
        } else {
            states[i] = NodeBaState::kIgnored;
        }
    }
    return states;
}

PoseGraphOptimizationResult G2oBundleAdjuster::OptimizePoseGraph(
    PoseGraph& graph,
    int max_iterations) {
    BaConfig cfg;
    size_t min_loop_sep = LoopClosureIcpRefiner::kDefaultMinLoopSeparation;
    float max_loop_trans_m = LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cfg = ba_config_;
        min_loop_sep = min_loop_separation_;
        max_loop_trans_m = max_loop_translation_m_;
    }

    const std::vector<PoseGraphNode> nodes = graph.GetNodesSnapshot();
    const std::vector<PoseGraphEdge> edges = graph.GetEdgesSnapshot();
    const size_t loop_closure_count = graph.GetLoopClosureCount();
    const bool has_refined_edges = graph.HasRefinedEdges();
    std::vector<NodeBaState> states(nodes.size(), NodeBaState::kRefined);
    return OptimizeSubsetG2o(
        graph, nodes, edges, loop_closure_count, has_refined_edges,
        states, cfg, min_loop_sep, max_loop_trans_m, max_iterations, "GlobalBA");
}

PoseGraphOptimizationResult G2oBundleAdjuster::OptimizeSlidingWindow(
    PoseGraph& graph,
    size_t window_size,
    int max_iterations) {
    BaConfig cfg;
    size_t prev_local_ba_count = 0;
    size_t min_loop_sep = LoopClosureIcpRefiner::kDefaultMinLoopSeparation;
    float max_loop_trans_m = LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cfg = ba_config_;
        prev_local_ba_count = last_local_ba_node_count_;
        min_loop_sep = min_loop_separation_;
        max_loop_trans_m = max_loop_translation_m_;
    }

    const std::vector<PoseGraphNode> nodes = graph.GetNodesSnapshot();
    const std::vector<PoseGraphEdge> edges = graph.GetEdgesSnapshot();
    const size_t loop_closure_count = graph.GetLoopClosureCount();
    const bool has_refined_edges = graph.HasRefinedEdges();
    const size_t n = nodes.size();

    if (cfg.use_covisibility_local_ba && n >= 2) {
        const size_t seed_start = std::min(prev_local_ba_count, n - 1);
        const std::vector<NodeBaState> states = ComputeCovisibilityLocalBaStates(graph, seed_start);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            last_local_ba_node_count_ = n;
        }
        return OptimizeSubsetG2o(
            graph, nodes, edges, loop_closure_count, has_refined_edges,
            states, cfg, min_loop_sep, max_loop_trans_m, max_iterations, "CovisLocalBA");
    }

    std::vector<NodeBaState> states(n, NodeBaState::kIgnored);
    const size_t start_idx = (n > window_size) ? (n - window_size) : 0;
    for (size_t i = start_idx; i < n; ++i) {
        states[i] = NodeBaState::kRefined;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        last_local_ba_node_count_ = n;
    }
    return OptimizeSubsetG2o(
        graph, nodes, edges, loop_closure_count, has_refined_edges,
        states, cfg, min_loop_sep, max_loop_trans_m, max_iterations, "SlidingWindowBA");
}

PoseGraphOptimizationResult G2oBundleAdjuster::OptimizeSubsetG2o(
    PoseGraph& graph,
    const std::vector<PoseGraphNode>& nodes_in,
    const std::vector<PoseGraphEdge>& edges,
    size_t loop_closure_count,
    bool has_refined_edges,
    const std::vector<NodeBaState>& node_states,
    const BaConfig& cfg,
    size_t min_loop_separation,
    float max_loop_translation_m,
    int max_iterations,
    const char* mode_label) {
    const auto t_start = std::chrono::steady_clock::now();

    std::vector<PoseGraphNode> nodes = nodes_in;
    PoseGraphOptimizationResult result;
    const size_t total_n = nodes.size();
    result.num_loop_closures = loop_closure_count;

    std::vector<size_t> active_indices;
    active_indices.reserve(total_n);
    std::vector<int> node_to_local(total_n, -1);
    size_t num_refined = 0;
    size_t num_constant = 0;
    for (size_t i = 0; i < total_n && i < node_states.size(); ++i) {
        if (node_states[i] != NodeBaState::kIgnored) {
            node_to_local[i] = static_cast<int>(active_indices.size());
            active_indices.push_back(i);
            if (node_states[i] == NodeBaState::kRefined) {
                ++num_refined;
            } else {
                ++num_constant;
            }
        }
    }

    const size_t active_n = active_indices.size();
    result.num_nodes = num_refined;

    if (!cfg.enabled || active_n < 2 || num_refined == 0) {
        result.converged = true;
        return result;
    }

    const double scale_dev = std::clamp(
        static_cast<double>(cfg.max_scale_deviation), 0.0, static_cast<double>(kMaxScaleDeviationLimit));
    const double min_a_bound = std::clamp(1.0 - scale_dev, static_cast<double>(cfg.min_affine_scale), 1.0);
    const double max_a_bound = std::clamp(1.0 + scale_dev, 1.0, static_cast<double>(cfg.max_affine_scale));
    const double surface_scale = std::clamp(
        static_cast<double>(cfg.surface_weight_scale),
        static_cast<double>(kMinSurfaceWeightScale),
        static_cast<double>(kMaxSurfaceWeightScale));
    const double vio_scale = std::clamp(
        static_cast<double>(cfg.vio_prior_scale),
        static_cast<double>(kMinVioPriorScale),
        static_cast<double>(kMaxVioPriorScale));

    bool subset_has_verified_pose_edges = false;
    for (const auto& e : edges) {
        if ((e.is_loop_closure || e.is_refined) &&
            PairTouchesRefinedAndActive(e.source_idx, e.target_idx, total_n, node_to_local, node_states)) {
            subset_has_verified_pose_edges = true;
            break;
        }
    }

    // Default mode: True 2-phase solve so monocular EdgeMultiViewSurface residuals can
    // never pull SE(3) poses away from VIO / verified ICP loop edges.
    if (!cfg.allow_unverified_surface_pose_drift) {
        size_t pose_edges_added = 0;
        double p1_initial_cost = 0.0;
        double p1_final_cost = 0.0;
        int p1_iters = 0;
        bool p1_converged = true;
        float max_pose_corr = 0.0f;
        std::vector<NodeOptimizationUpdate> updates;
        updates.reserve(active_n);

        if (subset_has_verified_pose_edges) {
            g2o::SparseOptimizer p1_opt;
            p1_opt.setVerbose(false);
            auto p1_linear =
                std::make_unique<g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>>();
            auto p1_block = std::make_unique<g2o::BlockSolverX>(std::move(p1_linear));
            auto* p1_algo = new g2o::OptimizationAlgorithmLevenberg(std::move(p1_block));
            p1_opt.setAlgorithm(p1_algo);

            std::vector<g2o::VertexSE3Expmap*> p1_poses(active_n, nullptr);
            bool anchored_first_refined = false;
            for (size_t k = 0; k < active_n; ++k) {
                const size_t gi = active_indices[k];
                const PoseGraphNode& node = nodes[gi];
                const bool is_constant = (node_states[gi] == NodeBaState::kConstant);

                auto* v_pose = new g2o::VertexSE3Expmap();
                v_pose->setId(static_cast<int>(k));
                v_pose->setEstimate(Matrix4fToSe3Quat(node.T_wc).inverse());
                if (is_constant || (num_constant == 0 && !anchored_first_refined)) {
                    v_pose->setFixed(true);
                    if (!is_constant) {
                        anchored_first_refined = true;
                    }
                }
                p1_opt.addVertex(v_pose);
                p1_poses[k] = v_pose;
            }

            pose_edges_added = AddSe3Edges(
                p1_opt, edges, total_n, node_to_local, node_states, p1_poses, cfg, vio_scale);

            if (pose_edges_added > 0) {
                if (!p1_opt.initializeOptimization()) {
                    LOGW("%s: Phase 1 SE(3) initializeOptimization failed (active=%zu)", mode_label, active_n);
                    return result;
                }
                p1_opt.computeActiveErrors();
                p1_initial_cost = p1_opt.activeRobustChi2();
                p1_iters = std::max(0, p1_opt.optimize(std::max(1, max_iterations)));
                p1_opt.computeActiveErrors();
                p1_final_cost = p1_opt.activeRobustChi2();
                p1_converged = (p1_final_cost <= p1_initial_cost + kCostConvergenceEps);

                for (size_t k = 0; k < active_n; ++k) {
                    const size_t gi = active_indices[k];
                    if (node_states[gi] != NodeBaState::kRefined) {
                        continue;
                    }
                    PoseGraphNode& node = nodes[gi];
                    const Eigen::Matrix4f updated =
                        OrthonormalizePose(Se3QuatToMatrix4f(p1_poses[k]->estimate().inverse()));
                    const float pose_corr =
                        (updated.block<3, 1>(0, 3) - node.T_wc_initial.block<3, 1>(0, 3)).norm();
                    max_pose_corr = std::max(max_pose_corr, pose_corr);
                    node.T_wc = updated;
                    NodeOptimizationUpdate u;
                    u.node_idx = gi;
                    u.update_pose = true;
                    u.T_wc = updated;
                    updates.push_back(u);
                }
            }
        }

        // Phase 2: Affine-only inverse-depth harmonization with all SE(3) poses fixed
        g2o::SparseOptimizer p2_opt;
        p2_opt.setVerbose(false);
        auto p2_linear =
            std::make_unique<g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>>();
        auto p2_block = std::make_unique<g2o::BlockSolverX>(std::move(p2_linear));
        auto* p2_algo = new g2o::OptimizationAlgorithmLevenberg(std::move(p2_block));
        p2_opt.setAlgorithm(p2_algo);

        std::vector<g2o::VertexSE3Expmap*> p2_poses(active_n, nullptr);
        std::vector<VertexAffineInvDepth*> p2_affines(active_n, nullptr);
        size_t metric_anchor_edges_added = 0;

        for (size_t k = 0; k < active_n; ++k) {
            const size_t gi = active_indices[k];
            const PoseGraphNode& node = nodes[gi];
            const bool is_constant = (node_states[gi] == NodeBaState::kConstant);

            auto* v_pose = new g2o::VertexSE3Expmap();
            v_pose->setId(static_cast<int>(2 * k));
            v_pose->setEstimate(Matrix4fToSe3Quat(node.T_wc).inverse());
            v_pose->setFixed(true);
            p2_opt.addVertex(v_pose);
            p2_poses[k] = v_pose;

            auto* v_aff = new VertexAffineInvDepth(
                min_a_bound, max_a_bound, cfg.max_affine_shift, cfg.lock_depth_shift);
            v_aff->setId(static_cast<int>(2 * k + 1));
            const double init_a = std::clamp(static_cast<double>(node.affine_a), min_a_bound, max_a_bound);
            const double init_b = cfg.lock_depth_shift ? 0.0 : static_cast<double>(node.affine_b);
            v_aff->setEstimate(Eigen::Vector2d(init_a, init_b));
            if (is_constant || (gi == 0 && node.arcore_anchor_count >= cfg.affine_prior_strong_anchor_count)) {
                v_aff->setFixed(true);
            }
            p2_opt.addVertex(v_aff);
            p2_affines[k] = v_aff;

            if (is_constant) {
                continue;
            }
            AddAffineAnchorAndPriorEdges(p2_opt, v_aff, node, cfg, &metric_anchor_edges_added);
        }

        size_t surface_edges_added = 0;
        size_t loop_surface_pairs = 0;

        // Local covisible surface pairs (i -> i+1..i+span)
        const float min_valid_depth_m = graph.GetMinValidDepthM();
        const float max_valid_depth_m = graph.GetMaxValidDepthM();
        for (size_t i = 0; i < total_n; ++i) {
            if (node_to_local[i] < 0) {
                continue;
            }
            const size_t max_j = std::min(total_n, i + cfg.local_surface_neighbor_span + 1);
            for (size_t j = i + 1; j < max_j; ++j) {
                if (PairTouchesRefinedAndActive(i, j, total_n, node_to_local, node_states) &&
                    PoseGraph::ComputeCovisibilityRatio(nodes[i], nodes[j], min_valid_depth_m, max_valid_depth_m) >=
                        cfg.local_surface_min_covisibility) {
                    AddSurfaceFactors(
                        p2_opt, nodes, node_to_local, node_states,
                        p2_poses, p2_affines, surface_scale,
                        i, j, /*is_loop=*/false, surface_edges_added, loop_surface_pairs,
                        cfg, min_valid_depth_m, max_valid_depth_m);
                }
            }
        }

        // Explicit loop-closure surface pairs
        for (const auto& e : edges) {
            if (e.is_loop_closure &&
                PairTouchesRefinedAndActive(e.source_idx, e.target_idx, total_n, node_to_local, node_states)) {
                AddSurfaceFactors(
                    p2_opt, nodes, node_to_local, node_states,
                    p2_poses, p2_affines, surface_scale,
                    e.source_idx, e.target_idx, /*is_loop=*/true,
                    surface_edges_added, loop_surface_pairs,
                    cfg, min_valid_depth_m, max_valid_depth_m, &e.T_ij);
            }
        }

        // Up to 4 best non-adjacent covisible partners per node
        AddNonAdjacentCovisibleSurfacePairs(
            p2_opt, nodes, node_to_local, node_states,
            p2_poses, p2_affines, surface_scale,
            surface_edges_added, loop_surface_pairs,
            cfg, min_valid_depth_m, max_valid_depth_m);

        double p2_initial_cost = 0.0;
        double p2_final_cost = 0.0;
        int p2_iters = 0;
        bool p2_converged = true;
        float max_scale_corr_pct = 0.0f;
        float min_a_opt = kInitialMinAffineSentinel;
        float max_a_opt = 0.0f;
        float max_abs_b = 0.0f;

        if (surface_edges_added > 0 || metric_anchor_edges_added > 0) {
            if (!p2_opt.initializeOptimization()) {
                LOGW("%s: Phase 2 affine initializeOptimization failed (active=%zu)", mode_label, active_n);
                graph.ApplyNodeOptimizations(updates);
                return result;
            }
            p2_opt.computeActiveErrors();
            p2_initial_cost = p2_opt.activeRobustChi2();
            p2_iters = std::max(0, p2_opt.optimize(std::max(1, max_iterations)));
            p2_opt.computeActiveErrors();
            p2_final_cost = p2_opt.activeRobustChi2();
            p2_converged = (p2_final_cost <= p2_initial_cost + kCostConvergenceEps);

            for (size_t k = 0; k < active_n; ++k) {
                const size_t gi = active_indices[k];
                if (node_states[gi] != NodeBaState::kRefined) {
                    continue;
                }
                const float new_a = static_cast<float>(p2_affines[k]->estimate()[0]);
                const float new_b = cfg.lock_depth_shift ? 0.0f : static_cast<float>(p2_affines[k]->estimate()[1]);
                min_a_opt = std::min(min_a_opt, new_a);
                max_a_opt = std::max(max_a_opt, new_a);
                max_abs_b = std::max(max_abs_b, std::abs(new_b));
                max_scale_corr_pct = std::max(max_scale_corr_pct, std::abs(new_a - 1.0f) * kFractionToPercent);
                NodeOptimizationUpdate u;
                u.node_idx = gi;
                u.update_affine = true;
                u.affine_a = new_a;
                u.affine_b = new_b;
                updates.push_back(u);
            }
        } else {
            min_a_opt = 1.0f;
            max_a_opt = 1.0f;
        }

        graph.ApplyNodeOptimizations(updates);

        result.num_edges = pose_edges_added + surface_edges_added;
        result.initial_cost = p1_initial_cost + p2_initial_cost;
        result.final_cost = p1_final_cost + p2_final_cost;
        result.iterations_run = p1_iters + p2_iters;
        result.max_pose_correction_m = max_pose_corr;
        result.max_scale_correction_pct = max_scale_corr_pct;
        result.converged = p1_converged && p2_converged;
        result.solve_time_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

        LOGI("%s [2-phase]: refined=%zu constant=%zu, p1(se3=%zu, verified=%d, iters=%d, chi2=%.3f->%.3f, max_pose_corr=%.1fmm), "
             "p2(surf=%zu, loop_pairs=%zu, anchors=%zu, iters=%d, chi2=%.3f->%.3f, a=[%.3f, %.3f], max_|b|=%.3f, max_scale_corr=%.1f%%), "
             "lock_b=%d, time=%.1fms",
             mode_label, num_refined, num_constant,
             pose_edges_added, subset_has_verified_pose_edges ? 1 : 0, p1_iters, p1_initial_cost, p1_final_cost,
             result.max_pose_correction_m * kMetersToMillimeters,
             surface_edges_added, loop_surface_pairs, metric_anchor_edges_added, p2_iters, p2_initial_cost, p2_final_cost,
             min_a_opt, max_a_opt, max_abs_b, result.max_scale_correction_pct,
             cfg.lock_depth_shift ? 1 : 0, result.solve_time_ms);

        return result;
    }

    const bool lock_poses_to_vio =
        (!cfg.allow_unverified_surface_pose_drift && loop_closure_count == 0 && !has_refined_edges);

    g2o::SparseOptimizer optimizer;
    optimizer.setVerbose(false);
    auto linear_solver =
        std::make_unique<g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>>();
    auto block_solver = std::make_unique<g2o::BlockSolverX>(std::move(linear_solver));
    auto* algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));
    optimizer.setAlgorithm(algorithm);

    std::vector<g2o::VertexSE3Expmap*> pose_vertices(active_n, nullptr);
    std::vector<VertexAffineInvDepth*> affine_vertices(active_n, nullptr);

    // 1. Add 6-DOF pose (T_cw) and 2-DOF affine inverse-depth (a, b) vertices for REFINED + CONSTANT
    bool anchored_first_refined = false;
    for (size_t k = 0; k < active_n; ++k) {
        const size_t gi = active_indices[k];
        const PoseGraphNode& node = nodes[gi];
        const bool is_constant = (node_states[gi] == NodeBaState::kConstant);

        auto* v_pose = new g2o::VertexSE3Expmap();
        v_pose->setId(static_cast<int>(2 * k));
        v_pose->setEstimate(Matrix4fToSe3Quat(node.T_wc).inverse());
        if (lock_poses_to_vio || is_constant || (num_constant == 0 && !anchored_first_refined)) {
            v_pose->setFixed(true);
            if (!is_constant) {
                anchored_first_refined = true;
            }
        }
        optimizer.addVertex(v_pose);
        pose_vertices[k] = v_pose;

        auto* v_aff = new VertexAffineInvDepth(
            min_a_bound, max_a_bound, cfg.max_affine_shift, cfg.lock_depth_shift);
        v_aff->setId(static_cast<int>(2 * k + 1));
        const double init_a = std::clamp(static_cast<double>(node.affine_a), min_a_bound, max_a_bound);
        const double init_b = cfg.lock_depth_shift ? 0.0 : static_cast<double>(node.affine_b);
        v_aff->setEstimate(Eigen::Vector2d(init_a, init_b));
        if (is_constant || (gi == 0 && node.arcore_anchor_count >= cfg.affine_prior_strong_anchor_count)) {
            v_aff->setFixed(true);
        }
        optimizer.addVertex(v_aff);
        affine_vertices[k] = v_aff;

        if (is_constant) {
            continue;
        }
        AddAffineAnchorAndPriorEdges(optimizer, v_aff, node, cfg, nullptr);
    }

    // 2. Add sequential VIO odometry & loop-closure SE(3) constraints touching REFINED nodes
    const size_t pose_edges_added = AddSe3Edges(
        optimizer, edges, total_n, node_to_local, node_states, pose_vertices, cfg, vio_scale);

    size_t surface_edges_added = 0;
    size_t loop_surface_pairs = 0;

    // 3. Local covisible surface pairs (i -> i+1..i+span) touching REFINED nodes
    const float min_valid_depth_m = graph.GetMinValidDepthM();
    const float max_valid_depth_m = graph.GetMaxValidDepthM();
    for (size_t i = 0; i < total_n; ++i) {
        if (node_to_local[i] < 0) {
            continue;
        }
        const size_t max_j = std::min(total_n, i + cfg.local_surface_neighbor_span + 1);
        for (size_t j = i + 1; j < max_j; ++j) {
            if (PairTouchesRefinedAndActive(i, j, total_n, node_to_local, node_states) &&
                PoseGraph::ComputeCovisibilityRatio(nodes[i], nodes[j], min_valid_depth_m, max_valid_depth_m) >=
                    cfg.local_surface_min_covisibility) {
                AddSurfaceFactors(
                    optimizer, nodes, node_to_local, node_states,
                    pose_vertices, affine_vertices, surface_scale,
                    i, j, /*is_loop=*/false, surface_edges_added, loop_surface_pairs,
                    cfg, min_valid_depth_m, max_valid_depth_m);
            }
        }
    }

    // Loop-closure surface pairs touching REFINED nodes
    std::vector<bool> has_explicit_loop_target(total_n, false);
    for (const auto& e : edges) {
        if (e.is_loop_closure &&
            PairTouchesRefinedAndActive(e.source_idx, e.target_idx, total_n, node_to_local, node_states)) {
            AddSurfaceFactors(
                optimizer, nodes, node_to_local, node_states,
                pose_vertices, affine_vertices, surface_scale,
                e.source_idx, e.target_idx, /*is_loop=*/true,
                surface_edges_added, loop_surface_pairs,
                cfg, min_valid_depth_m, max_valid_depth_m, &e.T_ij);
            has_explicit_loop_target[e.target_idx] = true;
        }
    }

    // Long-baseline covisible loop surface pairs for 360-deg ARCore-anchored large-object scans
    if (lock_poses_to_vio) {
        AddNonAdjacentCovisibleSurfacePairs(
            optimizer, nodes, node_to_local, node_states,
            pose_vertices, affine_vertices, surface_scale,
            surface_edges_added, loop_surface_pairs,
            cfg, min_valid_depth_m, max_valid_depth_m);
    } else if (!has_refined_edges) {
        const float cos_max_loop_angle =
            std::cos(cfg.loop_surface_max_angle_deg * static_cast<float>(kPiD) / 180.0f);
        for (size_t i = min_loop_separation; i < total_n; ++i) {
            if (node_to_local[i] < 0 || has_explicit_loop_target[i] ||
                nodes[i].arcore_anchor_count < cfg.loop_surface_min_anchors) {
                continue;
            }
            const Eigen::Vector3f fwd_i = nodes[i].T_wc.block<3, 1>(0, 2).normalized();
            size_t best_j = i;
            float best_covis = 0.0f;
            for (size_t j = 0; j + min_loop_separation <= i; ++j) {
                if (!PairTouchesRefinedAndActive(j, i, total_n, node_to_local, node_states) ||
                    nodes[j].arcore_anchor_count < cfg.loop_surface_min_anchors) {
                    continue;
                }
                const float trans_dist =
                    (nodes[i].T_wc.block<3, 1>(0, 3) - nodes[j].T_wc.block<3, 1>(0, 3)).norm();
                if (trans_dist > max_loop_translation_m) {
                    continue;
                }
                const Eigen::Vector3f fwd_j = nodes[j].T_wc.block<3, 1>(0, 2).normalized();
                if (fwd_i.dot(fwd_j) < cos_max_loop_angle) {
                    continue;
                }
                const float covis_ab = PoseGraph::ComputeCovisibilityRatio(nodes[j], nodes[i], min_valid_depth_m, max_valid_depth_m);
                const float covis_ba = PoseGraph::ComputeCovisibilityRatio(nodes[i], nodes[j], min_valid_depth_m, max_valid_depth_m);
                const float covis = 0.5f * (covis_ab + covis_ba);
                if (covis >= cfg.loop_surface_min_covisibility && covis > best_covis) {
                    best_covis = covis;
                    best_j = j;
                }
            }
            if (best_j < i) {
                AddSurfaceFactors(
                    optimizer, nodes, node_to_local, node_states,
                    pose_vertices, affine_vertices, surface_scale,
                    best_j, i, /*is_loop=*/true, surface_edges_added, loop_surface_pairs,
                    cfg, min_valid_depth_m, max_valid_depth_m);
            }
        }
    }

    // Soft per-node ARCore VIO pose prior on REFINED nodes when surface edges are present
    if (!lock_poses_to_vio && surface_edges_added > 0) {
        Eigen::Matrix<double, 6, 6> prior_pose_info = Eigen::Matrix<double, 6, 6>::Zero();
        prior_pose_info.block<3, 3>(0, 0) = (cfg.vio_pose_prior_rot_info * vio_scale) * Eigen::Matrix3d::Identity();
        prior_pose_info.block<3, 3>(3, 3) = (cfg.vio_pose_prior_trans_info * vio_scale) * Eigen::Matrix3d::Identity();
        for (size_t k = 0; k < active_n; ++k) {
            const size_t gi = active_indices[k];
            if (node_states[gi] != NodeBaState::kRefined || pose_vertices[k]->fixed()) {
                continue;
            }
            auto* p_prior = new EdgePosePrior();
            p_prior->setVertex(0, pose_vertices[k]);
            p_prior->setMeasurement(Matrix4fToSe3Quat(nodes[gi].T_wc_initial).inverse());
            p_prior->setInformation(prior_pose_info);
            optimizer.addEdge(p_prior);
        }
    }

    result.num_edges = pose_edges_added + surface_edges_added;

    if (!optimizer.initializeOptimization()) {
        LOGW("%s: g2o initializeOptimization failed (active=%zu)", mode_label, active_n);
        return result;
    }

    optimizer.computeActiveErrors();
    result.initial_cost = optimizer.activeRobustChi2();

    const int iters = optimizer.optimize(std::max(1, max_iterations));
    result.iterations_run = std::max(0, iters);
    optimizer.computeActiveErrors();
    result.final_cost = optimizer.activeRobustChi2();

    float max_pose_corr = 0.0f;
    float max_scale_corr_pct = 0.0f;
    float min_a_opt = kInitialMinAffineSentinel;
    float max_a_opt = 0.0f;
    float max_abs_b = 0.0f;
    std::vector<NodeOptimizationUpdate> updates;
    updates.reserve(active_n);
    for (size_t k = 0; k < active_n; ++k) {
        const size_t gi = active_indices[k];
        if (node_states[gi] != NodeBaState::kRefined) {
            continue;
        }
        const PoseGraphNode& node = nodes[gi];
        const Eigen::Matrix4f updated =
            OrthonormalizePose(Se3QuatToMatrix4f(pose_vertices[k]->estimate().inverse()));
        const float pose_corr =
            (updated.block<3, 1>(0, 3) - node.T_wc_initial.block<3, 1>(0, 3)).norm();
        max_pose_corr = std::max(max_pose_corr, pose_corr);

        const float new_a = static_cast<float>(affine_vertices[k]->estimate()[0]);
        const float new_b = cfg.lock_depth_shift ? 0.0f : static_cast<float>(affine_vertices[k]->estimate()[1]);
        min_a_opt = std::min(min_a_opt, new_a);
        max_a_opt = std::max(max_a_opt, new_a);
        max_abs_b = std::max(max_abs_b, std::abs(new_b));
        max_scale_corr_pct = std::max(max_scale_corr_pct, std::abs(new_a - 1.0f) * kFractionToPercent);

        NodeOptimizationUpdate u;
        u.node_idx = gi;
        u.update_pose = true;
        u.T_wc = updated;
        u.update_affine = true;
        u.affine_a = new_a;
        u.affine_b = new_b;
        updates.push_back(u);
    }

    graph.ApplyNodeOptimizations(updates);

    result.max_pose_correction_m = max_pose_corr;
    result.max_scale_correction_pct = max_scale_corr_pct;
    result.converged = (result.final_cost <= result.initial_cost + kCostConvergenceEps);
    result.solve_time_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

    LOGI("%s: refined=%zu constant=%zu, se3_edges=%zu, surf_edges=%zu (loop_pairs=%zu), iters=%d, "
         "chi2=%.3f->%.3f, max_pose_corr=%.1fmm, a=[%.3f, %.3f], max_|b|=%.3f, "
         "max_scale_corr=%.1f%%, lock_b=%d, time=%.1fms",
         mode_label, num_refined, num_constant, pose_edges_added, surface_edges_added, loop_surface_pairs,
         result.iterations_run, result.initial_cost, result.final_cost,
         result.max_pose_correction_m * 1000.0f, min_a_opt, max_a_opt, max_abs_b,
         result.max_scale_correction_pct, cfg.lock_depth_shift ? 1 : 0,
         result.solve_time_ms);

    return result;
}

}  // namespace pocketscan

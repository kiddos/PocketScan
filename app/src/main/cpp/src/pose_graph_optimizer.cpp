#include "pose_graph_optimizer.h"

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
#include <chrono>
#include <cmath>
#include <memory>
#include <random>
#include <unordered_map>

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

extern "C" {
#include "sift.h"
}

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;

Eigen::Matrix3d SkewSymmetric(const Eigen::Vector3d& w) {
    Eigen::Matrix3d S;
    S << 0.0, -w.z(), w.y(),
         w.z(), 0.0, -w.x(),
        -w.y(), w.x(), 0.0;
    return S;
}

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

    VertexAffineInvDepth(double min_a = 0.4, double max_a = 2.5, bool lock_shift = false)
        : min_a_(min_a), max_a_(max_a), lock_shift_(lock_shift) {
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
            _estimate[1] = std::clamp(_estimate[1] + update[1], -1.5, 1.5);
        }
    }

private:
    double min_a_;
    double max_a_;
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
        _error[0] = (v->estimate()[0] * d_kf_ + v->estimate()[1]) - _measurement;
    }

    void linearizeOplus() override {
        _jacobianOplusXi(0, 0) = d_kf_;
        _jacobianOplusXi(0, 1) = 1.0;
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
        const Eigen::Vector3d& normal_j)
        : ray_i_(ray_i), d_i_(d_i), ray_j_(ray_j), d_j_(d_j), normal_j_(normal_j) {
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
            PoseGraphOptimizer::kMinInvDepthM);
        const double d_j_corr = std::max(
            v_aff_j->estimate()[0] * d_j_ + v_aff_j->estimate()[1],
            PoseGraphOptimizer::kMinInvDepthM);

        const Eigen::Vector3d p_i_c = ray_i_ / d_i_corr;
        const Eigen::Vector3d p_j_c = ray_j_ / d_j_corr;

        const g2o::SE3Quat T_wc_i = v_pose_i->estimate().inverse();
        const g2o::SE3Quat& T_cw_j = v_pose_j->estimate();
        const Eigen::Vector3d p_in_j = T_cw_j.map(T_wc_i.map(p_i_c));

        _error[0] = normal_j_.dot(p_in_j - p_j_c);
        _error[1] = (1.0 / std::max(p_in_j.z(), 0.10)) - d_j_corr;
    }

private:
    Eigen::Vector3d ray_i_;
    double d_i_;
    Eigen::Vector3d ray_j_;
    double d_j_;
    Eigen::Vector3d normal_j_;
};

}  // namespace

void PoseGraphOptimizer::Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    nodes_.clear();
    edges_.clear();
    bootstrap_sift_frames_.clear();
    loop_closure_count_ = 0;
    last_local_ba_node_count_ = 0;
    has_refined_edges_ = false;
}

Eigen::Matrix4d PoseGraphOptimizer::ExpSe3(const Eigen::Matrix<double, 6, 1>& xi) {
    const Eigen::Vector3d v = xi.head<3>();
    const Eigen::Vector3d w = xi.tail<3>();
    const double theta = w.norm();

    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d V = Eigen::Matrix3d::Identity();

    if (theta > 1e-8) {
        const Eigen::Matrix3d W = SkewSymmetric(w);
        const Eigen::Matrix3d W2 = W * W;
        const double sin_t = std::sin(theta);
        const double cos_t = std::cos(theta);
        const double theta2 = theta * theta;
        const double theta3 = theta2 * theta;

        R += (sin_t / theta) * W + ((1.0 - cos_t) / theta2) * W2;
        V += ((1.0 - cos_t) / theta2) * W + ((theta - sin_t) / theta3) * W2;
    } else {
        const Eigen::Matrix3d W = SkewSymmetric(w);
        R += W;
        V += 0.5 * W;
    }

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = R;
    T.block<3, 1>(0, 3) = V * v;
    return T;
}

Eigen::Matrix<double, 6, 1> PoseGraphOptimizer::LogSe3(const Eigen::Matrix4d& T) {
    const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    const Eigen::Vector3d t = T.block<3, 1>(0, 3);

    const double trace_val = std::clamp((R.trace() - 1.0) * 0.5, -1.0, 1.0);
    const double theta = std::acos(trace_val);

    Eigen::Vector3d w = Eigen::Vector3d::Zero();
    Eigen::Matrix3d V_inv = Eigen::Matrix3d::Identity();

    if (theta > 1e-7) {
        const double factor = theta / (2.0 * std::sin(theta));
        w = Eigen::Vector3d(
            R(2, 1) - R(1, 2),
            R(0, 2) - R(2, 0),
            R(1, 0) - R(0, 1)) * factor;

        const Eigen::Matrix3d W = SkewSymmetric(w);
        const double half_theta = 0.5 * theta;
        const double cot_half = std::cos(half_theta) / std::sin(half_theta);
        V_inv += -0.5 * W + (1.0 - theta * cot_half / 2.0) / (theta * theta) * (W * W);
    } else {
        w = 0.5 * Eigen::Vector3d(
            R(2, 1) - R(1, 2),
            R(0, 2) - R(2, 0),
            R(1, 0) - R(0, 1));
        V_inv -= 0.5 * SkewSymmetric(w);
    }

    Eigen::Matrix<double, 6, 1> xi;
    xi.head<3>() = V_inv * t;
    xi.tail<3>() = w;
    return xi;
}

Eigen::Matrix4f PoseGraphOptimizer::OrthonormalizePose(const Eigen::Matrix4f& T) {
    Eigen::Matrix4f out = Eigen::Matrix4f::Identity();
    Eigen::JacobiSVD<Eigen::Matrix3f> svd(
        T.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3f R = svd.matrixU() * svd.matrixV().transpose();
    if (R.determinant() < 0.0f) {
        Eigen::Matrix3f U = svd.matrixU();
        U.col(2) *= -1.0f;
        R = U * svd.matrixV().transpose();
    }
    out.block<3, 3>(0, 0) = R;
    out.block<3, 1>(0, 3) = T.block<3, 1>(0, 3);
    return out;
}

float PoseGraphOptimizer::ComputeCovisibilityRatio(
    const PoseGraphNode& node_a,
    const PoseGraphNode& node_b) {
    // 1. If node_a has 3D landmarks, compute fraction visible inside node_b's frustum
    if (!node_a.world_landmarks.empty() &&
        node_b.intrinsics.width > 0 &&
        node_b.intrinsics.height > 0 &&
        node_b.intrinsics.fx > 0.0f &&
        node_b.intrinsics.fy > 0.0f) {
        const Eigen::Matrix4f T_cw_b = node_b.T_wc.inverse();
        const Eigen::Matrix3f R_cw_b = T_cw_b.block<3, 3>(0, 0);
        const Eigen::Vector3f t_cw_b = T_cw_b.block<3, 1>(0, 3);

        size_t visible_count = 0;
        for (const auto& pt_w : node_a.world_landmarks) {
            const Eigen::Vector3f p_c = R_cw_b * pt_w + t_cw_b;
            if (p_c.z() < kMinValidDepthM || p_c.z() > kMaxValidDepthM) {
                continue;
            }
            const float u = (node_b.intrinsics.fx * p_c.x() / p_c.z()) + node_b.intrinsics.cx;
            const float v = (node_b.intrinsics.fy * p_c.y() / p_c.z()) + node_b.intrinsics.cy;
            if (u >= 0.0f && u < static_cast<float>(node_b.intrinsics.width) &&
                v >= 0.0f && v < static_cast<float>(node_b.intrinsics.height)) {
                ++visible_count;
            }
        }
        return static_cast<float>(visible_count) /
               static_cast<float>(node_a.world_landmarks.size());
    }

    // 2. Fallback frustum overlap estimate based on optical center proxy at z = 0.55 m
    const Eigen::Vector3f center_a =
        node_a.T_wc.block<3, 3>(0, 0) * Eigen::Vector3f(0.0f, 0.0f, 0.55f) +
        node_a.T_wc.block<3, 1>(0, 3);
    const Eigen::Vector3f center_b =
        node_b.T_wc.block<3, 3>(0, 0) * Eigen::Vector3f(0.0f, 0.0f, 0.55f) +
        node_b.T_wc.block<3, 1>(0, 3);

    const float lookat_dist = (center_a - center_b).norm();
    const Eigen::Vector3f fwd_a = node_a.T_wc.block<3, 1>(0, 2).normalized();
    const Eigen::Vector3f fwd_b = node_b.T_wc.block<3, 1>(0, 2).normalized();
    const float cos_angle = std::clamp(fwd_a.dot(fwd_b), -1.0f, 1.0f);
    if (cos_angle <= 0.0f || lookat_dist > 0.50f) {
        return 0.0f;
    }
    return std::clamp(cos_angle * (1.0f - lookat_dist / 0.50f), 0.0f, 1.0f);
}

size_t PoseGraphOptimizer::AddKeyframe(
    uint64_t frame_id,
    int64_t timestamp_ns,
    const Eigen::Matrix4f& T_wc,
    const Intrinsics& intrinsics,
    const std::vector<Eigen::Vector3f>& world_landmarks,
    float depth_scale,
    float depth_shift) {
    return AddKeyframeImpl(
        frame_id, timestamp_ns, T_wc, intrinsics, world_landmarks,
        depth_scale, depth_shift, 0, nullptr);
}

size_t PoseGraphOptimizer::AddKeyframeImpl(
    uint64_t frame_id,
    int64_t timestamp_ns,
    const Eigen::Matrix4f& T_wc,
    const Intrinsics& intrinsics,
    const std::vector<Eigen::Vector3f>& world_landmarks,
    float depth_scale,
    float depth_shift,
    size_t arcore_anchor_count,
    OrganizedSurfaceCloud* surface_cloud) {
    OrganizedSurfaceCloud moved_cloud;
    if (surface_cloud != nullptr) {
        moved_cloud = std::move(*surface_cloud);
    }

    // Grab snapshot of candidate reference nodes outside or sequentially under mutex
    std::lock_guard<std::mutex> lock(mutex_);

    const Eigen::Matrix4f clean_T_wc = OrthonormalizePose(T_wc);
    const size_t curr_idx = nodes_.size();

    PoseGraphNode node;
    node.frame_id = frame_id;
    node.timestamp_ns = timestamp_ns;
    node.T_wc = clean_T_wc;
    node.T_wc_initial = clean_T_wc;
    node.intrinsics = intrinsics;
    node.depth_scale = depth_scale;
    node.depth_shift = depth_shift;
    node.arcore_anchor_count = arcore_anchor_count;
    node.world_landmarks = world_landmarks;
    node.icp_cloud = std::move(moved_cloud);
    nodes_.push_back(std::move(node));

    // 1. Add sequential odometry edge (k-1 -> k)
    if (curr_idx > 0) {
        const size_t prev_idx = curr_idx - 1;
        PoseGraphEdge odom_edge;
        odom_edge.source_idx = prev_idx;
        odom_edge.target_idx = curr_idx;
        const Eigen::Matrix4f prior_T_ij = nodes_[prev_idx].T_wc.inverse() * clean_T_wc;
        odom_edge.T_ij = prior_T_ij;
        odom_edge.weight = 1.0f;
        odom_edge.covisibility_ratio = ComputeCovisibilityRatio(nodes_[prev_idx], nodes_[curr_idx]);
        odom_edge.is_loop_closure = false;

        // Tighten sequential edge via VIO-regularized Projective ICP only when strong
        // 3D geometric observability exists and ICP clearly cuts error (prevents noisy
        // monocular depth on planar scenes from corrupting VIO).
        const SequentialIcpConfig& seq_cfg = seq_icp_config_;
        if (seq_cfg.enabled &&
            nodes_[prev_idx].icp_cloud.valid_count >= seq_cfg.min_cloud_points &&
            nodes_[curr_idx].icp_cloud.valid_count >= seq_cfg.min_cloud_points &&
            odom_edge.covisibility_ratio >= seq_cfg.min_covisibility) {
            IcpConfig seq_icp_cfg;
            seq_icp_cfg.min_cloud_points = seq_cfg.min_cloud_points;
            seq_icp_cfg.max_correspondence_dist_m = seq_cfg.max_correspondence_dist_m;
            seq_icp_cfg.prior_translation_reg = seq_cfg.prior_translation_reg;
            seq_icp_cfg.prior_rotation_reg = seq_cfg.prior_rotation_reg;
            seq_icp_cfg.max_iterations = seq_cfg.max_iterations;
            seq_icp_cfg.use_plane_to_plane_gicp = seq_cfg.use_plane_to_plane_gicp;
            seq_icp_cfg.enable_relative_depth_scale = seq_cfg.enable_relative_depth_scale;
            seq_icp_cfg.enable_sift_visual_term = (seq_cfg.sift_reproj_weight > 0.0f);
            seq_icp_cfg.sift_reproj_weight = static_cast<double>(seq_cfg.sift_reproj_weight);
            seq_icp_cfg.enable_sift_ransac = seq_cfg.enable_sift_ransac;
            seq_icp_cfg.use_ac_ransac = seq_cfg.use_ac_ransac;
            const IcpRefinementResult icp = RefineRelativePoseProjectiveIcp(
                nodes_[prev_idx].icp_cloud,
                nodes_[curr_idx].icp_cloud,
                prior_T_ij,
                seq_icp_cfg);
            const bool accepted =
                icp.converged &&
                icp.inlier_count >= seq_cfg.min_inliers &&
                icp.well_constrained_dofs >= seq_cfg.min_well_constrained_dofs &&
                icp.rmse_m < seq_cfg.max_rmse_m &&
                icp.same_gate_rmse_ratio < seq_cfg.max_same_gate_rmse_ratio &&
                icp.delta_translation_m <= seq_cfg.max_delta_translation_m &&
                icp.delta_rotation_deg <= seq_cfg.max_delta_rotation_deg;
#ifdef __ANDROID__
            std::string seq_reason = "ok";
            if (!accepted) {
                seq_reason.clear();
                auto append_reason = [&](const char* r) {
                    if (!seq_reason.empty()) seq_reason += '+';
                    seq_reason += r;
                };
                if (!icp.converged) append_reason("no_conv");
                if (icp.inlier_count < seq_cfg.min_inliers) append_reason("inl");
                if (icp.well_constrained_dofs < seq_cfg.min_well_constrained_dofs) append_reason("dofs");
                if (icp.rmse_m >= seq_cfg.max_rmse_m) append_reason("rmse");
                if (icp.same_gate_rmse_ratio >= seq_cfg.max_same_gate_rmse_ratio) append_reason("ratio");
                if (icp.delta_translation_m > seq_cfg.max_delta_translation_m) append_reason("dt");
                if (icp.delta_rotation_deg > seq_cfg.max_delta_rotation_deg) append_reason("dr");
            }
            LOGI("SeqICP [%zu->%zu] %s (%s): rmse=%.2f->%.2fmm (ratio=%.3f), inl=%d, sift=%d(%.2fpx), dofs=%d, dt=%.1fmm, dr=%.2fdeg, reason=%s",
                 prev_idx, curr_idx,
                 accepted ? "ACCEPTED" : (icp.converged ? "REJECTED" : "NO_CONV"),
                 seq_icp_cfg.use_plane_to_plane_gicp ? "GICP" : "P2PL",
                 icp.initial_rmse_m * 1000.0f, icp.rmse_m * 1000.0f, icp.same_gate_rmse_ratio,
                 icp.inlier_count, icp.sift_inlier_count, icp.sift_reproj_rmse_px,
                 icp.well_constrained_dofs, icp.delta_translation_m * 1000.0f, icp.delta_rotation_deg,
                 seq_reason.c_str());
#endif
            if (accepted) {
                odom_edge.T_ij = icp.T_ij;
                odom_edge.weight = seq_cfg.edge_weight;
                has_refined_edges_ = true;
            }
        } else if (seq_cfg.enabled) {
            LOGI("SeqICP [%zu->%zu] SKIPPED: cloud=(%d,%d), covis=%.2f",
                 prev_idx, curr_idx,
                 nodes_[prev_idx].icp_cloud.valid_count,
                 nodes_[curr_idx].icp_cloud.valid_count,
                 odom_edge.covisibility_ratio);
        }
        edges_.push_back(odom_edge);
    }

    // 2. Search earlier keyframes (j + min_loop_separation_ <= curr_idx) for 360-deg loop closure
    if (curr_idx >= min_loop_separation_) {
        const Eigen::Vector3f t_curr = clean_T_wc.block<3, 1>(0, 3);
        const Eigen::Matrix3f R_curr = clean_T_wc.block<3, 3>(0, 0);
        const float max_angle_rad = max_loop_angle_deg_ * static_cast<float>(kPiD) / 180.0f;

        size_t best_cand_idx = curr_idx;
        float best_covis = 0.0f;
        float best_dist = max_loop_translation_m_;

        for (size_t j = 0; j + min_loop_separation_ <= curr_idx; ++j) {
            const Eigen::Vector3f t_j = nodes_[j].T_wc.block<3, 1>(0, 3);
            const float dist = (t_curr - t_j).norm();
            if (dist > max_loop_translation_m_) {
                continue;
            }

            const Eigen::Matrix3f R_rel = nodes_[j].T_wc.block<3, 3>(0, 0).transpose() * R_curr;
            const float trace_val = std::clamp((R_rel.trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
            const float angle_rad = std::acos(trace_val);
            if (angle_rad > max_angle_rad) {
                continue;
            }

            const float covis_ab = ComputeCovisibilityRatio(nodes_[j], nodes_[curr_idx]);
            const float covis_ba = ComputeCovisibilityRatio(nodes_[curr_idx], nodes_[j]);
            const float covis = 0.5f * (covis_ab + covis_ba);
            if (covis >= min_covisibility_ratio_ &&
                (covis > best_covis || (std::abs(covis - best_covis) < 0.05f && dist < best_dist))) {
                best_covis = covis;
                best_dist = dist;
                best_cand_idx = j;
            }
        }

        if (best_cand_idx < curr_idx) {
            const Eigen::Matrix4f T_ij_prior = nodes_[best_cand_idx].T_wc.inverse() * clean_T_wc;
            const bool both_have_clouds =
                nodes_[best_cand_idx].icp_cloud.valid_count >= 60 &&
                nodes_[curr_idx].icp_cloud.valid_count >= 60;

            bool add_edge = !both_have_clouds;
            Eigen::Matrix4f measured_T_ij = T_ij_prior;
            float edge_weight = 3.0f;

            if (both_have_clouds) {
                IcpConfig loop_icp_cfg;
                loop_icp_cfg.max_correspondence_dist_m = std::max(0.10f, max_loop_translation_m_);
                loop_icp_cfg.prior_translation_reg = 0.015f;
                loop_icp_cfg.prior_rotation_reg = 0.015f;
                loop_icp_cfg.max_iterations = 10;
                loop_icp_cfg.use_plane_to_plane_gicp = seq_icp_config_.use_plane_to_plane_gicp;
                loop_icp_cfg.enable_relative_depth_scale = seq_icp_config_.enable_relative_depth_scale;
                loop_icp_cfg.enable_sift_visual_term = (seq_icp_config_.sift_reproj_weight > 0.0f);
                loop_icp_cfg.sift_reproj_weight = static_cast<double>(seq_icp_config_.sift_reproj_weight);
                loop_icp_cfg.enable_sift_ransac = seq_icp_config_.enable_loop_sift_ransac;
                loop_icp_cfg.use_ac_ransac = seq_icp_config_.use_ac_ransac;
                const IcpRefinementResult loop_icp = RefineRelativePoseProjectiveIcp(
                    nodes_[best_cand_idx].icp_cloud,
                    nodes_[curr_idx].icp_cloud,
                    T_ij_prior,
                    loop_icp_cfg);
                // Accept loop closure ICP only when it achieves an honest apples-to-apples
                // error reduction (>= 25% drop at the same correspondence gate), preventing
                // monocular depth noise from introducing spurious drift on accurate poses.
                const bool clear_error_reduction =
                    (loop_icp.same_gate_rmse_ratio < 0.75f);
                const bool accepted =
                    loop_icp.converged &&
                    loop_icp.inlier_count >= 60 &&
                    loop_icp.well_constrained_dofs >= 2 &&
                    loop_icp.rmse_m <= 0.015f &&
                    clear_error_reduction &&
                    loop_icp.delta_translation_m <= std::min(max_loop_translation_m_, 0.05f) &&
                    loop_icp.delta_rotation_deg <= std::min(max_loop_angle_deg_, 8.0f);
#ifdef __ANDROID__
                std::string loop_reason = "ok";
                if (!accepted) {
                    loop_reason.clear();
                    auto append_reason = [&](const char* r) {
                        if (!loop_reason.empty()) loop_reason += '+';
                        loop_reason += r;
                    };
                    if (!loop_icp.converged) append_reason("no_conv");
                    if (loop_icp.inlier_count < 60) append_reason("inl");
                    if (loop_icp.well_constrained_dofs < 2) append_reason("dofs");
                    if (loop_icp.rmse_m > 0.015f) append_reason("rmse");
                    if (!clear_error_reduction) append_reason("ratio");
                    if (loop_icp.delta_translation_m > std::min(max_loop_translation_m_, 0.05f)) append_reason("dt");
                    if (loop_icp.delta_rotation_deg > std::min(max_loop_angle_deg_, 8.0f)) append_reason("dr");
                }
                LOGI("LoopICP [%zu->%zu] %s (%s): rmse=%.2f->%.2fmm (ratio=%.3f), inl=%d, sift=%d(%.2fpx), dofs=%d, dt=%.1fmm, dr=%.2fdeg, reason=%s",
                     best_cand_idx, curr_idx,
                     accepted ? "ACCEPTED" : (loop_icp.converged ? "REJECTED" : "NO_CONV"),
                     loop_icp_cfg.use_plane_to_plane_gicp ? "GICP" : "P2PL",
                     loop_icp.initial_rmse_m * 1000.0f, loop_icp.rmse_m * 1000.0f, loop_icp.same_gate_rmse_ratio,
                     loop_icp.inlier_count, loop_icp.sift_inlier_count, loop_icp.sift_reproj_rmse_px,
                     loop_icp.well_constrained_dofs, loop_icp.delta_translation_m * 1000.0f, loop_icp.delta_rotation_deg,
                     loop_reason.c_str());
#endif
                if (accepted) {
                    measured_T_ij = loop_icp.T_ij;
                    edge_weight = 0.5f;
                    add_edge = true;
                    has_refined_edges_ = true;
                }
            }

            if (add_edge) {
                PoseGraphEdge loop_edge;
                loop_edge.source_idx = best_cand_idx;
                loop_edge.target_idx = curr_idx;
                loop_edge.T_ij = measured_T_ij;
                loop_edge.weight = edge_weight;
                loop_edge.covisibility_ratio = best_covis;
                loop_edge.is_loop_closure = true;
                edges_.push_back(loop_edge);
                ++loop_closure_count_;
            }
        }
    }

    return curr_idx;
}

size_t PoseGraphOptimizer::AddMetricKeyframe(
    const MetricKeyframe& keyframe,
    const std::vector<Eigen::Vector4f>& world_pts_4d,
    float depth_scale,
    float depth_shift,
    size_t arcore_anchor_count,
    const std::vector<SiftKeypoint>* precomputed_2d_sift) {
    std::vector<Eigen::Vector3f> landmarks;
    if (!world_pts_4d.empty()) {
        landmarks.reserve(world_pts_4d.size());
        for (const auto& p : world_pts_4d) {
            if (p.w() >= 0.4f) {
                landmarks.emplace_back(p.x(), p.y(), p.z());
            }
        }
    } else if (!keyframe.metric_depth_m.empty() &&
               keyframe.depth_intrinsics.width > 0 &&
               keyframe.depth_intrinsics.height > 0 &&
               keyframe.depth_intrinsics.fx > 0.0f &&
               keyframe.depth_intrinsics.fy > 0.0f) {
        // Sample strided 3D surface points from the metric depth map for covisibility
        const int w = keyframe.depth_intrinsics.width;
        const int h = keyframe.depth_intrinsics.height;
        const int stride = std::max(8, std::min(w, h) / 16);
        const Eigen::Matrix3f R_wc = keyframe.T_wc.block<3, 3>(0, 0);
        const Eigen::Vector3f t_wc = keyframe.T_wc.block<3, 1>(0, 3);
        for (int v = stride / 2; v < h; v += stride) {
            for (int u = stride / 2; u < w; u += stride) {
                const float z = keyframe.metric_depth_m[static_cast<size_t>(v * w + u)];
                if (z >= kMinValidDepthM && z <= kMaxValidDepthM) {
                    const Eigen::Vector3f p_c(
                        (static_cast<float>(u) - keyframe.depth_intrinsics.cx) * z / keyframe.depth_intrinsics.fx,
                        (static_cast<float>(v) - keyframe.depth_intrinsics.cy) * z / keyframe.depth_intrinsics.fy,
                        z);
                    landmarks.push_back(R_wc * p_c + t_wc);
                }
            }
        }
    }

    OrganizedSurfaceCloud cloud = BuildOrganizedSurfaceCloud(keyframe, 80, precomputed_2d_sift);
    const size_t idx = AddKeyframeImpl(
        keyframe.frame_id,
        keyframe.timestamp_ns,
        keyframe.T_wc,
        keyframe.depth_intrinsics,
        landmarks,
        depth_scale,
        depth_shift,
        arcore_anchor_count,
        &cloud);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (idx < nodes_.size()) {
            nodes_[idx].alignment_confidence = std::clamp(keyframe.alignment_confidence, 0.05f, 1.0f);
        }
    }

    if (!world_pts_4d.empty() &&
        !keyframe.metric_depth_m.empty() &&
        keyframe.depth_intrinsics.width > 2 &&
        keyframe.depth_intrinsics.height > 2 &&
        keyframe.depth_intrinsics.fx > 0.0f &&
        keyframe.depth_intrinsics.fy > 0.0f) {
        const Eigen::Matrix4f T_cw = keyframe.T_wc.inverse();
        const Eigen::Matrix3f R_cw = T_cw.block<3, 3>(0, 0);
        const Eigen::Vector3f t_cw = T_cw.block<3, 1>(0, 3);
        const int w = keyframe.depth_intrinsics.width;
        const int h = keyframe.depth_intrinsics.height;

        std::vector<MetricDepthAnchor> anchors;
        anchors.reserve(std::min<size_t>(world_pts_4d.size(), 64));
        for (const auto& pt : world_pts_4d) {
            if (anchors.size() >= 64) {
                break;
            }
            if (pt.w() < 0.2f || !std::isfinite(pt.x()) || !std::isfinite(pt.y()) || !std::isfinite(pt.z())) {
                continue;
            }
            const Eigen::Vector3f p_c = R_cw * pt.head<3>() + t_cw;
            if (p_c.z() < kMinValidDepthM || p_c.z() > kMaxValidDepthM) {
                continue;
            }
            const int u = static_cast<int>(std::lround((keyframe.depth_intrinsics.fx * p_c.x() / p_c.z()) + keyframe.depth_intrinsics.cx));
            const int v = static_cast<int>(std::lround((keyframe.depth_intrinsics.fy * p_c.y() / p_c.z()) + keyframe.depth_intrinsics.cy));
            if (u < 0 || u >= w || v < 0 || v >= h) {
                continue;
            }
            const float z_kf = keyframe.metric_depth_m[static_cast<size_t>(v * w + u)];
            if (std::isfinite(z_kf) && z_kf >= kMinValidDepthM && z_kf <= kMaxValidDepthM) {
                anchors.push_back({z_kf, p_c.z(), pt.w()});
            }
        }
        if (!anchors.empty()) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (idx < nodes_.size()) {
                nodes_[idx].metric_anchors = std::move(anchors);
            }
        }
    }

    return idx;
}

bool PoseGraphOptimizer::AddLoopClosureEdge(
    size_t source_idx,
    size_t target_idx,
    const Eigen::Matrix4f& T_ij,
    float weight,
    float covisibility_ratio) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (source_idx >= nodes_.size() || target_idx >= nodes_.size() || source_idx == target_idx) {
        return false;
    }

    PoseGraphEdge edge;
    edge.source_idx = source_idx;
    edge.target_idx = target_idx;
    edge.T_ij = OrthonormalizePose(T_ij);
    edge.weight = std::max(0.1f, weight);
    edge.covisibility_ratio = std::clamp(covisibility_ratio, 0.0f, 1.0f);
    edge.is_loop_closure = true;
    edges_.push_back(edge);
    ++loop_closure_count_;
    return true;
}

PoseGraphOptimizationResult PoseGraphOptimizer::OptimizePoseGraph(int max_iterations) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<NodeBaState> states(nodes_.size(), NodeBaState::kRefined);
    return OptimizeSubsetG2o(states, max_iterations, "GlobalBA");
}

void PoseGraphOptimizer::SetBaConfig(const BaConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    ba_config_ = config;
    ba_config_.local_ba_graph_distance = std::clamp(ba_config_.local_ba_graph_distance, 0, 3);
    ba_config_.local_ba_min_covisibility = std::clamp(ba_config_.local_ba_min_covisibility, 0.05f, 0.90f);
    ba_config_.max_scale_deviation = std::clamp(ba_config_.max_scale_deviation, 0.0f, 0.60f);
    ba_config_.surface_weight_scale = std::clamp(ba_config_.surface_weight_scale, 0.05f, 10.0f);
    ba_config_.vio_prior_scale = std::clamp(ba_config_.vio_prior_scale, 0.1f, 10.0f);
    ba_config_.sliding_window_interval = std::clamp(ba_config_.sliding_window_interval, 0, 60);
    ba_config_.sliding_window_size = std::clamp(ba_config_.sliding_window_size, 4, 30);
    ba_config_.global_iterations = std::clamp(ba_config_.global_iterations, 1, 50);
}

BaConfig PoseGraphOptimizer::GetBaConfig() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ba_config_;
}

void PoseGraphOptimizer::SetSequentialIcpConfig(const SequentialIcpConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    seq_icp_config_ = config;
    seq_icp_config_.min_cloud_points = std::clamp(seq_icp_config_.min_cloud_points, 20, 500);
    seq_icp_config_.min_covisibility = std::clamp(seq_icp_config_.min_covisibility, 0.05f, 0.95f);
    seq_icp_config_.max_correspondence_dist_m = std::clamp(seq_icp_config_.max_correspondence_dist_m, 0.01f, 0.30f);
    seq_icp_config_.prior_translation_reg = std::clamp(seq_icp_config_.prior_translation_reg, 0.0f, 1.0f);
    seq_icp_config_.prior_rotation_reg = std::clamp(seq_icp_config_.prior_rotation_reg, 0.0f, 1.0f);
    seq_icp_config_.max_iterations = std::clamp(seq_icp_config_.max_iterations, 1, 25);
    seq_icp_config_.min_inliers = std::clamp(seq_icp_config_.min_inliers, 20, 1000);
    seq_icp_config_.min_well_constrained_dofs = std::clamp(seq_icp_config_.min_well_constrained_dofs, 1, 6);
    seq_icp_config_.max_rmse_m = std::clamp(seq_icp_config_.max_rmse_m, 0.001f, 0.050f);
    seq_icp_config_.max_same_gate_rmse_ratio = std::clamp(seq_icp_config_.max_same_gate_rmse_ratio, 0.30f, 1.05f);
    seq_icp_config_.max_delta_translation_m = std::clamp(seq_icp_config_.max_delta_translation_m, 0.002f, 0.150f);
    seq_icp_config_.max_delta_rotation_deg = std::clamp(seq_icp_config_.max_delta_rotation_deg, 0.5f, 15.0f);
    seq_icp_config_.edge_weight = std::clamp(seq_icp_config_.edge_weight, 0.1f, 10.0f);
    seq_icp_config_.enable_sift_ransac = config.enable_sift_ransac;
    seq_icp_config_.enable_loop_sift_ransac = config.enable_loop_sift_ransac;
    seq_icp_config_.use_ac_ransac = config.use_ac_ransac;
    seq_icp_config_.sift_reproj_weight = std::clamp(seq_icp_config_.sift_reproj_weight, 0.0f, 10.0f);
}

SequentialIcpConfig PoseGraphOptimizer::GetSequentialIcpConfig() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return seq_icp_config_;
}

std::vector<PoseGraphOptimizer::NodeBaState> PoseGraphOptimizer::ComputeCovisibilityLocalBaStates(
    size_t seed_start_idx) const {
    const size_t n = nodes_.size();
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
    for (const auto& e : edges_) {
        add_undirected(e.source_idx, e.target_idx);
    }
    const float min_covis = ba_config_.local_ba_min_covisibility;
    constexpr float kCos45Deg = 0.70710678f;
    for (size_t i = 0; i < n; ++i) {
        const Eigen::Vector3f fwd_i = nodes_[i].T_wc.block<3, 1>(0, 2).normalized();
        for (size_t j = i + 1; j < n; ++j) {
            const Eigen::Vector3f fwd_j = nodes_[j].T_wc.block<3, 1>(0, 2).normalized();
            if (fwd_i.dot(fwd_j) < kCos45Deg) {
                continue;
            }
            const float sym_covis = 0.5f * (
                ComputeCovisibilityRatio(nodes_[i], nodes_[j]) +
                ComputeCovisibilityRatio(nodes_[j], nodes_[i]));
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

    const int D = std::max(0, ba_config_.local_ba_graph_distance);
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

PoseGraphOptimizationResult PoseGraphOptimizer::OptimizeSlidingWindow(
    size_t window_size,
    int max_iterations) {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t n = nodes_.size();
    if (ba_config_.use_covisibility_local_ba && n >= 2) {
        const size_t seed_start = std::min(last_local_ba_node_count_, n - 1);
        const std::vector<NodeBaState> states = ComputeCovisibilityLocalBaStates(seed_start);
        last_local_ba_node_count_ = n;
        return OptimizeSubsetG2o(states, max_iterations, "CovisLocalBA");
    }
    std::vector<NodeBaState> states(n, NodeBaState::kIgnored);
    const size_t start_idx = (n > window_size) ? (n - window_size) : 0;
    for (size_t i = start_idx; i < n; ++i) {
        states[i] = NodeBaState::kRefined;
    }
    last_local_ba_node_count_ = n;
    return OptimizeSubsetG2o(states, max_iterations, "SlidingWindowBA");
}

bool PoseGraphOptimizer::GetLatestNodeState(
    Eigen::Matrix4f& out_T_wc,
    float& out_affine_a,
    float& out_affine_b) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (nodes_.empty()) {
        return false;
    }
    const auto& back = nodes_.back();
    out_T_wc = back.T_wc;
    out_affine_a = back.affine_a;
    out_affine_b = back.affine_b;
    return true;
}

PoseGraphOptimizationResult PoseGraphOptimizer::OptimizeSubsetG2o(
    const std::vector<NodeBaState>& node_states,
    int max_iterations,
    const char* mode_label) {
    const auto t_start = std::chrono::steady_clock::now();

    PoseGraphOptimizationResult result;
    const size_t total_n = nodes_.size();
    result.num_loop_closures = loop_closure_count_;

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

    const BaConfig cfg = ba_config_;
    if (!cfg.enabled || active_n < 2 || num_refined == 0) {
        result.converged = true;
        return result;
    }

    const double scale_dev = std::clamp(static_cast<double>(cfg.max_scale_deviation), 0.0, 0.60);
    const double min_a_bound = std::clamp(1.0 - scale_dev, 0.4, 1.0);
    const double max_a_bound = std::clamp(1.0 + scale_dev, 1.0, 2.5);
    const double surface_scale = std::clamp(static_cast<double>(cfg.surface_weight_scale), 0.05, 10.0);
    const double vio_scale = std::clamp(static_cast<double>(cfg.vio_prior_scale), 0.1, 10.0);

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
        const PoseGraphNode& node = nodes_[gi];
        const bool is_constant = (node_states[gi] == NodeBaState::kConstant);

        auto* v_pose = new g2o::VertexSE3Expmap();
        v_pose->setId(static_cast<int>(2 * k));
        v_pose->setEstimate(Matrix4fToSe3Quat(node.T_wc).inverse());
        if (is_constant || (num_constant == 0 && !anchored_first_refined)) {
            v_pose->setFixed(true);
            if (!is_constant) {
                anchored_first_refined = true;
            }
        }
        optimizer.addVertex(v_pose);
        pose_vertices[k] = v_pose;

        auto* v_aff = new VertexAffineInvDepth(min_a_bound, max_a_bound, cfg.lock_depth_shift);
        v_aff->setId(static_cast<int>(2 * k + 1));
        const double init_a = std::clamp(static_cast<double>(node.affine_a), min_a_bound, max_a_bound);
        const double init_b = cfg.lock_depth_shift ? 0.0 : static_cast<double>(node.affine_b);
        v_aff->setEstimate(Eigen::Vector2d(init_a, init_b));
        if (is_constant || (gi == 0 && node.arcore_anchor_count >= 12)) {
            v_aff->setFixed(true);
        }
        optimizer.addVertex(v_aff);
        affine_vertices[k] = v_aff;

        if (is_constant) {
            continue;
        }

        // Direct ARCore metric-depth observation edges when available, plus soft prior
        if (!node.metric_anchors.empty()) {
            const double anchor_norm =
                (1.0 / static_cast<double>(node.metric_anchors.size())) * (1.0 / (0.12 * 0.12));
            for (const auto& a : node.metric_anchors) {
                auto* anchor_edge = new EdgeMetricDepthAnchor(1.0 / static_cast<double>(a.z_kf_m));
                anchor_edge->setVertex(0, v_aff);
                anchor_edge->setMeasurement(1.0 / static_cast<double>(a.z_arcore_m));
                Eigen::Matrix<double, 1, 1> info;
                info(0, 0) = anchor_norm * std::max(0.2, static_cast<double>(a.weight));
                anchor_edge->setInformation(info);
                auto* rk = new g2o::RobustKernelHuber();
                rk->setDelta(0.15);
                anchor_edge->setRobustKernel(rk);
                optimizer.addEdge(anchor_edge);
            }
        }

        // Unary metric anchor prior on (a_k, b_k) toward (1, 0)
        auto* prior_edge = new EdgeAffinePrior();
        prior_edge->setVertex(0, v_aff);
        prior_edge->setMeasurement(Eigen::Vector2d(1.0, 0.0));
        const double anchor_w =
            !node.metric_anchors.empty() ? 2.0
            : (node.arcore_anchor_count >= 12 ? 25.0
               : (node.arcore_anchor_count > 0 ? 6.0 : 1.5));
        Eigen::Matrix2d prior_info = Eigen::Matrix2d::Zero();
        prior_info(0, 0) = anchor_w;
        prior_info(1, 1) = cfg.lock_depth_shift ? 1e4 : (anchor_w * 0.5);
        prior_edge->setInformation(prior_info);
        optimizer.addEdge(prior_edge);
    }

    size_t pose_edges_added = 0;
    size_t surface_edges_added = 0;
    size_t loop_surface_pairs = 0;

    auto pair_touches_refined_and_active = [&](size_t idx_i, size_t idx_j) -> bool {
        if (idx_i >= total_n || idx_j >= total_n) {
            return false;
        }
        if (node_to_local[idx_i] < 0 || node_to_local[idx_j] < 0) {
            return false;
        }
        return (node_states[idx_i] == NodeBaState::kRefined ||
                node_states[idx_j] == NodeBaState::kRefined);
    };

    // 2. Add sequential VIO odometry & loop-closure SE(3) constraints touching REFINED nodes
    for (const auto& e : edges_) {
        if (!pair_touches_refined_and_active(e.source_idx, e.target_idx)) {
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
        info.block<3, 3>(0, 0) = (1500.0 * w) * Eigen::Matrix3d::Identity();
        info.block<3, 3>(3, 3) = (4400.0 * w) * Eigen::Matrix3d::Identity();
        se3_edge->setInformation(info);

        if (e.is_loop_closure) {
            auto* rk = new g2o::RobustKernelHuber();
            rk->setDelta(2.0);
            se3_edge->setRobustKernel(rk);
        } else {
            auto* rk = new g2o::RobustKernelHuber();
            rk->setDelta(0.5);
            se3_edge->setRobustKernel(rk);
        }
        optimizer.addEdge(se3_edge);
        ++pose_edges_added;
    }

    // Helper to add projective multi-view surface + inverse-depth factors between covisible KFs
    auto add_surface_factors = [&](size_t idx_i, size_t idx_j, bool is_loop, const Eigen::Matrix4f* refined_T_ij = nullptr) {
        if (!pair_touches_refined_and_active(idx_i, idx_j)) {
            return;
        }
        const PoseGraphNode& ni = nodes_[idx_i];
        const PoseGraphNode& nj = nodes_[idx_j];
        if (ni.icp_cloud.valid_count < 60 || nj.icp_cloud.valid_count < 60) {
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

        const int step = std::max(1, std::min(wi, hi) / 10);
        constexpr size_t kMaxFactorsPerPair = 24;
        struct SurfaceCorr {
            Eigen::Vector3d ray_i;
            double d_i;
            Eigen::Vector3d ray_j;
            double d_j;
            Eigen::Vector3d normal_j;
        };
        std::vector<SurfaceCorr> pair_corrs;
        pair_corrs.reserve(kMaxFactorsPerPair);

        for (int v = step / 2; v < hi && pair_corrs.size() < kMaxFactorsPerPair; v += step) {
            for (int u = step / 2; u < wi && pair_corrs.size() < kMaxFactorsPerPair; u += step) {
                const size_t idx_src = static_cast<size_t>(v * wi + u);
                const Eigen::Vector3f& p_i = ni.icp_cloud.points_c[idx_src];
                const Eigen::Vector3f& n_i = ni.icp_cloud.normals_c[idx_src];
                if (p_i.z() <= 0.10f || n_i.squaredNorm() < 0.5f) {
                    continue;
                }

                const Eigen::Vector3f p_i_scaled = p_i / std::max(kMinAffineScale, ni.affine_a);
                const Eigen::Vector3f p_proj = R_ji * p_i_scaled + t_ji;
                if (p_proj.z() < kMinValidDepthM || p_proj.z() > kMaxValidDepthM) {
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
                if (p_j.z() <= 0.10f || n_j.squaredNorm() < 0.5f) {
                    continue;
                }

                const float depth_gate = std::max(kSurfaceDepthGateMinM, kSurfaceDepthGateRel * p_proj.z());
                if (std::abs(p_proj.z() - p_j.z() / std::max(kMinAffineScale, nj.affine_a)) > depth_gate) {
                    continue;
                }
                const Eigen::Vector3f n_i_in_j = R_ji * n_i;
                if (n_i_in_j.dot(n_j) < 0.5f) {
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
                0.05, 1.0);
            const double pair_norm = (surface_scale * pair_conf) / static_cast<double>(pair_corrs.size());
            Eigen::Matrix2d info = Eigen::Matrix2d::Zero();
            info(0, 0) = pair_norm * (1.0 / (0.03 * 0.03));
            info(1, 1) = pair_norm * (1.0 / (0.15 * 0.15));

            for (const auto& c : pair_corrs) {
                const double z_mean = 0.5 * ((1.0 / std::max(kMinInvDepthM, c.d_i)) +
                                             (1.0 / std::max(kMinInvDepthM, c.d_j)));
                const double z_factor = kSurfaceDepthWeightRefM / std::max(kSurfaceDepthWeightRefM, z_mean);
                const Eigen::Matrix2d c_info = info * (z_factor * z_factor);
                auto* surf_edge = new EdgeMultiViewSurface(c.ray_i, c.d_i, c.ray_j, c.d_j, c.normal_j);
                surf_edge->setVertex(0, pose_vertices[li]);
                surf_edge->setVertex(1, affine_vertices[li]);
                surf_edge->setVertex(2, pose_vertices[lj]);
                surf_edge->setVertex(3, affine_vertices[lj]);
                surf_edge->setInformation(c_info);

                if (is_loop) {
                    auto* rk = new g2o::RobustKernelDCS();
                    rk->setDelta(0.08);
                    surf_edge->setRobustKernel(rk);
                } else {
                    auto* rk = new g2o::RobustKernelHuber();
                    rk->setDelta(0.05);
                    surf_edge->setRobustKernel(rk);
                }
                optimizer.addEdge(surf_edge);
                ++surface_edges_added;
            }
            if (is_loop) {
                ++loop_surface_pairs;
            }
        }
    };

    // 3. Local covisible surface pairs (i -> i+1..i+3) touching REFINED nodes
    for (size_t i = 0; i < total_n; ++i) {
        if (node_to_local[i] < 0) {
            continue;
        }
        const size_t max_j = std::min(total_n, i + 4);
        for (size_t j = i + 1; j < max_j; ++j) {
            if (pair_touches_refined_and_active(i, j) &&
                ComputeCovisibilityRatio(nodes_[i], nodes_[j]) >= 0.25f) {
                add_surface_factors(i, j, false);
            }
        }
    }

    // Loop-closure surface pairs touching REFINED nodes
    std::vector<bool> has_explicit_loop_target(total_n, false);
    for (const auto& e : edges_) {
        if (e.is_loop_closure && pair_touches_refined_and_active(e.source_idx, e.target_idx)) {
            add_surface_factors(e.source_idx, e.target_idx, true, &e.T_ij);
            has_explicit_loop_target[e.target_idx] = true;
        }
    }

    // Long-baseline covisible loop surface pairs for 360-deg ARCore-anchored large-object scans
    if (!has_refined_edges_) {
        const float cos_max_loop_angle =
            std::cos(kLoopSurfaceMaxAngleDeg * static_cast<float>(kPiD) / 180.0f);
        for (size_t i = min_loop_separation_; i < total_n; ++i) {
            if (node_to_local[i] < 0 || has_explicit_loop_target[i] ||
                nodes_[i].arcore_anchor_count < kLoopSurfaceMinAnchors) {
                continue;
            }
            const Eigen::Vector3f fwd_i = nodes_[i].T_wc.block<3, 1>(0, 2).normalized();
            size_t best_j = i;
            float best_covis = 0.0f;
            for (size_t j = 0; j + min_loop_separation_ <= i; ++j) {
                if (!pair_touches_refined_and_active(j, i) ||
                    nodes_[j].arcore_anchor_count < kLoopSurfaceMinAnchors) {
                    continue;
                }
                const float trans_dist =
                    (nodes_[i].T_wc.block<3, 1>(0, 3) - nodes_[j].T_wc.block<3, 1>(0, 3)).norm();
                if (trans_dist > max_loop_translation_m_) {
                    continue;
                }
                const Eigen::Vector3f fwd_j = nodes_[j].T_wc.block<3, 1>(0, 2).normalized();
                if (fwd_i.dot(fwd_j) < cos_max_loop_angle) {
                    continue;
                }
                const float covis_ab = ComputeCovisibilityRatio(nodes_[j], nodes_[i]);
                const float covis_ba = ComputeCovisibilityRatio(nodes_[i], nodes_[j]);
                const float covis = 0.5f * (covis_ab + covis_ba);
                if (covis >= kLoopSurfaceMinCovisibility && covis > best_covis) {
                    best_covis = covis;
                    best_j = j;
                }
            }
            if (best_j < i) {
                add_surface_factors(best_j, i, /*is_loop=*/true);
            }
        }
    }

    // Soft per-node ARCore VIO pose prior on REFINED nodes when surface edges are present
    if (surface_edges_added > 0) {
        Eigen::Matrix<double, 6, 6> prior_pose_info = Eigen::Matrix<double, 6, 6>::Zero();
        prior_pose_info.block<3, 3>(0, 0) = (100.0 * vio_scale) * Eigen::Matrix3d::Identity();
        prior_pose_info.block<3, 3>(3, 3) = (400.0 * vio_scale) * Eigen::Matrix3d::Identity();
        for (size_t k = 0; k < active_n; ++k) {
            const size_t gi = active_indices[k];
            if (node_states[gi] != NodeBaState::kRefined || pose_vertices[k]->fixed()) {
                continue;
            }
            auto* p_prior = new EdgePosePrior();
            p_prior->setVertex(0, pose_vertices[k]);
            p_prior->setMeasurement(Matrix4fToSe3Quat(nodes_[gi].T_wc_initial).inverse());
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
    float min_a_opt = 10.0f;
    float max_a_opt = 0.0f;
    float max_abs_b = 0.0f;
    for (size_t k = 0; k < active_n; ++k) {
        const size_t gi = active_indices[k];
        if (node_states[gi] != NodeBaState::kRefined) {
            continue;
        }
        PoseGraphNode& node = nodes_[gi];
        const Eigen::Matrix4f updated =
            OrthonormalizePose(Se3QuatToMatrix4f(pose_vertices[k]->estimate().inverse()));
        const float pose_corr =
            (updated.block<3, 1>(0, 3) - node.T_wc_initial.block<3, 1>(0, 3)).norm();
        max_pose_corr = std::max(max_pose_corr, pose_corr);
        node.T_wc = updated;

        const float new_a = static_cast<float>(affine_vertices[k]->estimate()[0]);
        const float new_b = cfg.lock_depth_shift ? 0.0f : static_cast<float>(affine_vertices[k]->estimate()[1]);
        min_a_opt = std::min(min_a_opt, new_a);
        max_a_opt = std::max(max_a_opt, new_a);
        max_abs_b = std::max(max_abs_b, std::abs(new_b));
        max_scale_corr_pct = std::max(max_scale_corr_pct, std::abs(new_a - 1.0f) * 100.0f);
        node.affine_a = new_a;
        node.affine_b = new_b;
    }

    result.max_pose_correction_m = max_pose_corr;
    result.max_scale_correction_pct = max_scale_corr_pct;
    result.converged = (result.final_cost <= result.initial_cost + 1e-6);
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

size_t PoseGraphOptimizer::ApplyOptimizedPosesToKeyframes(
    std::vector<MetricKeyframe>& keyframes) const {
    std::lock_guard<std::mutex> lock(mutex_);
    struct OptState {
        Eigen::Matrix4f T_wc;
        float affine_a;
        float affine_b;
    };
    std::unordered_map<uint64_t, OptState> state_map;
    state_map.reserve(nodes_.size());
    for (const auto& node : nodes_) {
        state_map[node.frame_id] = {node.T_wc, node.affine_a, node.affine_b};
    }

    size_t updated_count = 0;
    for (auto& kf : keyframes) {
        auto it = state_map.find(kf.frame_id);
        if (it != state_map.end()) {
            kf.T_wc = it->second.T_wc;
            const float a = it->second.affine_a;
            const float b = it->second.affine_b;
            if (std::abs(a - 1.0f) > 1e-4f || std::abs(b) > 1e-4f) {
                for (float& z : kf.metric_depth_m) {
                    if (z > 0.0f && std::isfinite(z)) {
                        const float d_new = a * (1.0f / z) + b;
                        z = (d_new > 1.0f / kMaxRecoveredDepthM)
                                ? std::clamp(1.0f / d_new, kMinValidDepthM, kMaxRecoveredDepthM)
                                : 0.0f;
                    }
                }
            }
            ++updated_count;
        }
    }
    return updated_count;
}

size_t PoseGraphOptimizer::GetNodeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return nodes_.size();
}

size_t PoseGraphOptimizer::GetEdgeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return edges_.size();
}

size_t PoseGraphOptimizer::GetLoopClosureCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loop_closure_count_;
}

bool PoseGraphOptimizer::HasLoopClosure() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loop_closure_count_ > 0;
}

bool PoseGraphOptimizer::HasRefinedEdges() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return has_refined_edges_;
}

namespace {

void PopulateSiftKeypointDepths(
    const MetricKeyframe& keyframe,
    std::vector<SiftKeypoint>& keypoints) {
    const int w = keyframe.depth_intrinsics.width;
    const int h = keyframe.depth_intrinsics.height;
    if (w < 16 || h < 16 ||
        keyframe.depth_intrinsics.fx <= 0.0f ||
        keyframe.depth_intrinsics.fy <= 0.0f ||
        keyframe.metric_depth_m.size() != static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return;
    }

    for (auto& skp : keypoints) {
        const int ui = std::clamp(static_cast<int>(std::lround(skp.u)), 0, w - 1);
        const int vi = std::clamp(static_cast<int>(std::lround(skp.v)), 0, h - 1);

        float z = keyframe.metric_depth_m[static_cast<size_t>(vi * w + ui)];
        if (z < PoseGraphOptimizer::kMinIcpDepthM || z > PoseGraphOptimizer::kMaxValidDepthM || !std::isfinite(z)) {
            z = 0.0f;
            for (int dy = -1; dy <= 1 && z == 0.0f; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = std::clamp(ui + dx, 0, w - 1);
                    const int ny = std::clamp(vi + dy, 0, h - 1);
                    const float cand = keyframe.metric_depth_m[static_cast<size_t>(ny * w + nx)];
                    if (cand >= PoseGraphOptimizer::kMinIcpDepthM &&
                        cand <= PoseGraphOptimizer::kMaxValidDepthM &&
                        std::isfinite(cand)) {
                        z = cand;
                        break;
                    }
                }
            }
        }

        skp.depth_weight = 0.0f;
        skp.point_c = Eigen::Vector3f::Zero();
        if (z >= PoseGraphOptimizer::kMinIcpDepthM &&
            z <= PoseGraphOptimizer::kMaxValidDepthM &&
            std::isfinite(z)) {
            skp.point_c = Eigen::Vector3f(
                (skp.u - keyframe.depth_intrinsics.cx) * z / keyframe.depth_intrinsics.fx,
                (skp.v - keyframe.depth_intrinsics.cy) * z / keyframe.depth_intrinsics.fy,
                z);
            const int xl = std::max(0, ui - 1);
            const int xr = std::min(w - 1, ui + 1);
            const int yu = std::max(0, vi - 1);
            const int yd = std::min(h - 1, vi + 1);
            auto sample_or_z = [&](int px, int py) -> float {
                const float cand = keyframe.metric_depth_m[static_cast<size_t>(py * w + px)];
                return (cand >= PoseGraphOptimizer::kMinIcpDepthM &&
                        cand <= PoseGraphOptimizer::kMaxValidDepthM &&
                        std::isfinite(cand))
                    ? cand
                    : z;
            };
            const float gx = 0.5f * (sample_or_z(xr, vi) - sample_or_z(xl, vi));
            const float gy = 0.5f * (sample_or_z(ui, yd) - sample_or_z(ui, yu));
            const float rel_grad = std::hypot(gx, gy) / std::max(z, 1e-3f);
            const float ratio = rel_grad / 0.08f;
            skp.depth_weight = 1.0f / (1.0f + ratio * ratio);
        }
    }
}

void ExtractSiftFeatures(
    const MetricKeyframe& keyframe,
    Intrinsics& out_intrinsics,
    std::vector<SiftKeypoint>& out_keypoints,
    int max_sift_dim = 320,
    int max_keypoints = 400);

}  // namespace

OrganizedSurfaceCloud PoseGraphOptimizer::BuildOrganizedSurfaceCloud(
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
            if (p.z() < static_cast<double>(PoseGraphOptimizer::kMinIcpDepthM) ||
                p.z() > static_cast<double>(PoseGraphOptimizer::kMaxValidDepthM)) {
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
            if (p.z() < static_cast<double>(PoseGraphOptimizer::kMinIcpDepthM) ||
                p.z() > static_cast<double>(PoseGraphOptimizer::kMaxValidDepthM)) {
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

void PoseGraphOptimizer::ExtractSiftKeypoints2D(
    const uint8_t* rgb,
    int width,
    int height,
    std::vector<SiftKeypoint>& out_keypoints,
    int max_sift_dim,
    int max_keypoints) {
    out_keypoints.clear();
    if (rgb == nullptr || width < 16 || height < 16 || max_sift_dim < 16 || max_keypoints <= 0) {
        return;
    }

    const int max_wh = std::max(width, height);
    const float ds_scale = (max_wh > max_sift_dim)
        ? (static_cast<float>(max_sift_dim) / static_cast<float>(max_wh))
        : 1.0f;
    const int gw = std::max(16, static_cast<int>(std::lround(static_cast<float>(width) * ds_scale)));
    const int gh = std::max(16, static_cast<int>(std::lround(static_cast<float>(height) * ds_scale)));

    std::vector<float> gray(static_cast<size_t>(gw) * static_cast<size_t>(gh));
    const float sx = static_cast<float>(width) / static_cast<float>(gw);
    const float sy = static_cast<float>(height) / static_cast<float>(gh);
    for (int gy = 0; gy < gh; ++gy) {
        const float fy = std::clamp((static_cast<float>(gy) + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(height - 1));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, height - 1);
        const float wy = fy - static_cast<float>(y0);
        for (int gx = 0; gx < gw; ++gx) {
            const float fx = std::clamp((static_cast<float>(gx) + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(width - 1));
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = std::min(x0 + 1, width - 1);
            const float wx = fx - static_cast<float>(x0);
            auto luma = [&](int px, int py) -> float {
                const uint8_t* p = rgb + (static_cast<size_t>(py * width + px) * 3u);
                return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
            };
            const float top = (1.0f - wx) * luma(x0, y0) + wx * luma(x1, y0);
            const float bot = (1.0f - wx) * luma(x0, y1) + wx * luma(x1, y1);
            gray[static_cast<size_t>(gy * gw + gx)] = (1.0f - wy) * top + wy * bot;
        }
    }

    VlSiftFilt* filt = vl_sift_new(gw, gh, 4, 3, 0);
    if (filt == nullptr) {
        return;
    }
    vl_sift_set_peak_thresh(filt, 1.7);
    vl_sift_set_edge_thresh(filt, 10.0);

    std::vector<SiftKeypoint> candidates;
    candidates.reserve(600);

    const float ux_scale = static_cast<float>(width) / static_cast<float>(gw);
    const float vy_scale = static_cast<float>(height) / static_cast<float>(gh);

    int oct_status = vl_sift_process_first_octave(filt, gray.data());
    while (oct_status != VL_ERR_EOF) {
        vl_sift_detect(filt);
        const VlSiftKeypoint* kps = vl_sift_get_keypoints(filt);
        const int nk = vl_sift_get_nkeypoints(filt);
        for (int i = 0; i < nk; ++i) {
            double angles[4];
            const int nangles = vl_sift_calc_keypoint_orientations(filt, angles, &kps[i]);
            for (int a = 0; a < nangles; ++a) {
                vl_sift_pix raw_desc[128];
                vl_sift_calc_keypoint_descriptor(filt, raw_desc, &kps[i], angles[a]);

                // RootSIFT: L1 normalize -> sqrt -> L2 normalize -> uint8 quantization
                double l1 = 0.0;
                for (int d = 0; d < 128; ++d) {
                    l1 += std::max(0.0, static_cast<double>(raw_desc[d]));
                }
                if (l1 <= 1e-12) {
                    continue;
                }
                double root_vals[128];
                double l2_sq = 0.0;
                for (int d = 0; d < 128; ++d) {
                    const double v = std::sqrt(std::max(0.0, static_cast<double>(raw_desc[d])) / l1);
                    root_vals[d] = v;
                    l2_sq += v * v;
                }
                const double inv_l2 = (l2_sq > 1e-12) ? (1.0 / std::sqrt(l2_sq)) : 0.0;

                SiftKeypoint skp;
                skp.u = kps[i].x * ux_scale;
                skp.v = kps[i].y * vy_scale;
                skp.scale = kps[i].sigma * ux_scale;
                skp.depth_weight = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    const int q = static_cast<int>(std::lround(512.0 * root_vals[d] * inv_l2));
                    skp.desc[d] = static_cast<uint8_t>(std::clamp(q, 0, 255));
                }
                candidates.push_back(skp);
            }
        }
        oct_status = vl_sift_process_next_octave(filt);
    }

    vl_sift_delete(filt);

    // 4x4 spatial grid bucketing so SIFT matches spread across the entire frame
    if (static_cast<int>(candidates.size()) > max_keypoints) {
        constexpr int kGrid = 4;
        constexpr int kCells = kGrid * kGrid;
        std::array<std::vector<SiftKeypoint>, kCells> buckets;
        for (const auto& kp : candidates) {
            const int cx = std::clamp(static_cast<int>(kp.u * kGrid / std::max(1, width)), 0, kGrid - 1);
            const int cy = std::clamp(static_cast<int>(kp.v * kGrid / std::max(1, height)), 0, kGrid - 1);
            buckets[static_cast<size_t>(cy * kGrid + cx)].push_back(kp);
        }

        const size_t per_cell_cap = static_cast<size_t>(std::max(1, max_keypoints / kCells));
        std::vector<SiftKeypoint> selected;
        selected.reserve(static_cast<size_t>(max_keypoints));
        std::vector<SiftKeypoint> leftover;
        leftover.reserve(candidates.size());

        for (auto& cell : buckets) {
            std::sort(cell.begin(), cell.end(), [](const SiftKeypoint& a, const SiftKeypoint& b) {
                return a.scale > b.scale;
            });
            const size_t take = std::min(cell.size(), per_cell_cap);
            selected.insert(selected.end(), cell.begin(), cell.begin() + static_cast<ptrdiff_t>(take));
            if (cell.size() > take) {
                leftover.insert(leftover.end(), cell.begin() + static_cast<ptrdiff_t>(take), cell.end());
            }
        }

        if (static_cast<int>(selected.size()) < max_keypoints && !leftover.empty()) {
            const size_t need = static_cast<size_t>(max_keypoints) - selected.size();
            if (leftover.size() > need) {
                std::nth_element(
                    leftover.begin(),
                    leftover.begin() + static_cast<ptrdiff_t>(need),
                    leftover.end(),
                    [](const SiftKeypoint& a, const SiftKeypoint& b) {
                        return a.scale > b.scale;
                    });
                leftover.resize(need);
            }
            selected.insert(selected.end(), leftover.begin(), leftover.end());
        }
        out_keypoints = std::move(selected);
    } else {
        out_keypoints = std::move(candidates);
    }
}

namespace {

void ExtractSiftFeatures(
    const MetricKeyframe& keyframe,
    Intrinsics& out_intrinsics,
    std::vector<SiftKeypoint>& out_keypoints,
    int max_sift_dim,
    int max_keypoints) {
    out_keypoints.clear();
    out_intrinsics = keyframe.depth_intrinsics;

    const int w = keyframe.depth_intrinsics.width;
    const int h = keyframe.depth_intrinsics.height;
    if (w < 16 || h < 16 ||
        keyframe.depth_intrinsics.fx <= 0.0f ||
        keyframe.depth_intrinsics.fy <= 0.0f ||
        keyframe.rgb_aligned.size() != static_cast<size_t>(w) * static_cast<size_t>(h) * 3u ||
        keyframe.metric_depth_m.size() != static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return;
    }

    PoseGraphOptimizer::ExtractSiftKeypoints2D(
        keyframe.rgb_aligned.data(),
        w,
        h,
        out_keypoints,
        max_sift_dim,
        max_keypoints);
    PopulateSiftKeypointDepths(keyframe, out_keypoints);
}

std::vector<std::pair<size_t, size_t>> MatchSiftFeatures(
    const std::vector<SiftKeypoint>& kps_i,
    const std::vector<SiftKeypoint>& kps_j,
    float lowe_ratio) {
    std::vector<std::pair<size_t, size_t>> matches;
    if (kps_i.size() < 2 || kps_j.size() < 2) {
        return matches;
    }

    const float ratio_sq = lowe_ratio * lowe_ratio;
    auto desc_dist_sq = [](const std::array<uint8_t, 128>& a, const std::array<uint8_t, 128>& b) -> int32_t {
        int32_t sum = 0;
        for (size_t d = 0; d < 128; ++d) {
            const int32_t diff = static_cast<int32_t>(a[d]) - static_cast<int32_t>(b[d]);
            sum += diff * diff;
        }
        return sum;
    };

    const size_t ni = kps_i.size();
    const size_t nj = kps_j.size();
    std::vector<int> best_j_for_i(ni, -1);

    for (size_t i = 0; i < ni; ++i) {
        int32_t best1 = std::numeric_limits<int32_t>::max();
        int32_t best2 = std::numeric_limits<int32_t>::max();
        int best_j = -1;
        for (size_t j = 0; j < nj; ++j) {
            const int32_t dist = desc_dist_sq(kps_i[i].desc, kps_j[j].desc);
            if (dist < best1) {
                best2 = best1;
                best1 = dist;
                best_j = static_cast<int>(j);
            } else if (dist < best2) {
                best2 = dist;
            }
        }
        if (best_j >= 0 && best2 > 0 && static_cast<float>(best1) < ratio_sq * static_cast<float>(best2)) {
            best_j_for_i[i] = best_j;
        }
    }

    std::vector<int> best_i_for_j(nj, -1);
    for (size_t j = 0; j < nj; ++j) {
        int32_t best1 = std::numeric_limits<int32_t>::max();
        int best_i = -1;
        for (size_t i = 0; i < ni; ++i) {
            const int32_t dist = desc_dist_sq(kps_i[i].desc, kps_j[j].desc);
            if (dist < best1) {
                best1 = dist;
                best_i = static_cast<int>(i);
            }
        }
        best_i_for_j[j] = best_i;
    }

    matches.reserve(std::min(ni, nj));
    for (size_t i = 0; i < ni; ++i) {
        const int j = best_j_for_i[i];
        if (j >= 0 && best_i_for_j[static_cast<size_t>(j)] == static_cast<int>(i)) {
            matches.emplace_back(i, static_cast<size_t>(j));
        }
    }
    return matches;
}

namespace {

struct AcRansacTables {
    size_t n = 0;
    size_t s = 3;
    double loge0 = 0.0;
    double logalpha0 = 0.0;
    std::vector<double> logc_n;
    std::vector<double> logc_k;

    void Init(size_t num_samples, size_t sample_size, double image_area_px2) {
        n = num_samples;
        s = sample_size;
        logc_n.assign(n + 1, 0.0);
        logc_k.assign(n + 1, 0.0);
        if (n <= s) {
            return;
        }
        for (size_t k = 1; k <= n; ++k) {
            logc_n[k] = logc_n[k - 1] +
                        std::log10(static_cast<double>(n - k + 1) / static_cast<double>(k));
        }
        for (size_t k = s + 1; k <= n; ++k) {
            logc_k[k] = logc_k[k - 1] +
                        std::log10(static_cast<double>(k) / static_cast<double>(k - s));
        }
        loge0 = std::log10(static_cast<double>(n - s));
        const double area = std::max(1.0, image_area_px2);
        logalpha0 = std::log10(kPiD / area);
    }
};

inline int FrexpBinIndex(double val) {
    int exp_val = 0;
    const double mant = std::frexp(std::max(val, 1e-12), &exp_val);
    const int sub = std::clamp(static_cast<int>(mant * 32.0 - 16.0), 0, 15);
    return (exp_val << 4) + sub;
}

double AcRansacBestNfaLowerBound(
    const std::vector<double>& residuals_px,
    const AcRansacTables& tables,
    double max_threshold_px) {
    const size_t n = tables.n;
    const size_t s = tables.s;
    if (n <= s || residuals_px.size() != n) {
        return std::numeric_limits<double>::infinity();
    }

    double min_r = std::numeric_limits<double>::infinity();
    double max_r = -1.0;
    size_t valid_count = 0;
    for (double r : residuals_px) {
        if (std::isfinite(r) && r <= max_threshold_px) {
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            ++valid_count;
        }
    }
    if (valid_count <= s) {
        return std::numeric_limits<double>::infinity();
    }

    const int bin_min = FrexpBinIndex(min_r);
    const int bin_max = FrexpBinIndex(max_r);
    const int max_bins = static_cast<int>(std::max<size_t>(n, 64));
    int shift = 0;
    while (((bin_max >> shift) - (bin_min >> shift) + 1) > max_bins && shift < 24) {
        ++shift;
    }
    const int base_bin = bin_min >> shift;
    const int num_bins = (bin_max >> shift) - base_bin + 1;

    std::vector<size_t> counts(static_cast<size_t>(num_bins), 0);
    std::vector<double> bin_min_val(static_cast<size_t>(num_bins), std::numeric_limits<double>::infinity());
    for (double r : residuals_px) {
        if (!std::isfinite(r) || r > max_threshold_px) {
            continue;
        }
        const int b = (FrexpBinIndex(r) >> shift) - base_bin;
        const size_t bu = static_cast<size_t>(std::clamp(b, 0, num_bins - 1));
        counts[bu]++;
        if (r < bin_min_val[bu]) {
            bin_min_val[bu] = r;
        }
    }

    double best_lb = std::numeric_limits<double>::infinity();
    size_t k_cum = 0;
    for (int b = 0; b < num_bins; ++b) {
        const size_t cnt = counts[static_cast<size_t>(b)];
        if (cnt == 0) {
            continue;
        }
        const size_t k_prev = k_cum;
        k_cum += cnt;
        if (k_cum <= s) {
            continue;
        }
        const size_t k_lo = std::max(k_prev + 1, s + 1);
        const double log_comb_lo = tables.logc_n[k_lo] + tables.logc_k[k_lo];
        const double log_comb_hi = tables.logc_n[k_cum] + tables.logc_k[k_cum];
        const double log_comb_min = std::min(log_comb_lo, log_comb_hi);

        const double logalpha = tables.logalpha0 + 2.0 * std::log10(bin_min_val[static_cast<size_t>(b)] + 1e-6);
        const size_t k_alpha = (logalpha < 0.0) ? k_cum : k_lo;
        const double nfa_lb = tables.loge0 + logalpha * static_cast<double>(k_alpha - s) + log_comb_min;
        if (nfa_lb < best_lb) {
            best_lb = nfa_lb;
        }
    }
    return best_lb;
}

PoseGraphOptimizer::AcRansacNfaResult AcRansacBestNfa(
    const std::vector<double>& residuals_px,
    const AcRansacTables& tables,
    double max_threshold_px,
    std::vector<double>& scratch_sorted) {
    PoseGraphOptimizer::AcRansacNfaResult res;
    const size_t n = tables.n;
    const size_t s = tables.s;
    if (n <= s || residuals_px.size() != n) {
        return res;
    }

    scratch_sorted.clear();
    for (double r : residuals_px) {
        if (std::isfinite(r) && r <= max_threshold_px) {
            scratch_sorted.push_back(r);
        }
    }
    if (scratch_sorted.size() <= s) {
        return res;
    }
    std::sort(scratch_sorted.begin(), scratch_sorted.end());

    for (size_t k = s + 1; k <= scratch_sorted.size(); ++k) {
        const double r = scratch_sorted[k - 1];
        const double logalpha = tables.logalpha0 + 2.0 * std::log10(r + 1e-6);
        const double nfa = tables.loge0 + logalpha * static_cast<double>(k - s) +
                           tables.logc_n[k] + tables.logc_k[k];
        if (nfa < res.log_nfa) {
            res.log_nfa = nfa;
            res.inlier_count = k;
            res.threshold_px = r;
        }
    }
    return res;
}

}  // namespace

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
    const double min_z = static_cast<double>(PoseGraphOptimizer::kMinIcpDepthM);
    const double max_z = static_cast<double>(PoseGraphOptimizer::kMaxValidDepthM);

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

            if (kp_j.point_c.z() > PoseGraphOptimizer::kMinIcpDepthM) {
                const Eigen::Vector3d p = R * kp_j.point_c.cast<double>() + t;
                if (p.z() >= min_z && p.z() <= max_z) {
                    const double u_pred = fx_i * p.x() / p.z() + cx_i;
                    const double v_pred = fy_i * p.y() / p.z() + cy_i;
                    err_ji = std::hypot(u_pred - kp_i.u, v_pred - kp_i.v);
                    has_ji = true;
                }
            }
            if (kp_i.point_c.z() > PoseGraphOptimizer::kMinIcpDepthM) {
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
        if (kp_i.point_c.z() > PoseGraphOptimizer::kMinIcpDepthM &&
            kp_j.point_c.z() > PoseGraphOptimizer::kMinIcpDepthM) {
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

    const double min_z = static_cast<double>(PoseGraphOptimizer::kMinIcpDepthM);
    const double max_z = static_cast<double>(PoseGraphOptimizer::kMaxValidDepthM);

    for (const auto& [idx_i, idx_j] : matches) {
        const SiftKeypoint& kp_i = target_i.sift_keypoints[idx_i];
        const SiftKeypoint& kp_j = source_j.sift_keypoints[idx_j];

        const bool try_fwd = (kp_j.point_c.z() > PoseGraphOptimizer::kMinIcpDepthM && kp_j.depth_weight > 0.0f);
        const bool try_rev = (has_j_intr && kp_i.point_c.z() > PoseGraphOptimizer::kMinIcpDepthM && kp_i.depth_weight > 0.0f);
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

IcpRefinementResult PoseGraphOptimizer::RefineRelativePoseProjectiveIcp(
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

IcpRefinementResult PoseGraphOptimizer::RefineRelativePoseProjectiveIcp(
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

std::vector<PoseGraphNode> PoseGraphOptimizer::GetNodesSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return nodes_;
}

std::vector<PoseGraphEdge> PoseGraphOptimizer::GetEdgesSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return edges_;
}

bool PoseGraphOptimizer::GetOptimizedPose(
    uint64_t frame_id,
    Eigen::Matrix4f& out_T_wc) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& node : nodes_) {
        if (node.frame_id == frame_id) {
            out_T_wc = node.T_wc;
            return true;
        }
    }
    return false;
}

std::vector<Eigen::Vector4f> PoseGraphOptimizer::GetLatestSiftPoints(
    size_t max_points) const {
    std::vector<Eigen::Vector4f> out;
    if (max_points == 0) {
        return out;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (nodes_.empty()) {
        return out;
    }

    size_t checked = 0;
    for (auto it = nodes_.rbegin(); it != nodes_.rend() && checked < 3; ++it, ++checked) {
        const auto& node = *it;
        if (node.icp_cloud.sift_keypoints.empty()) {
            continue;
        }
        const Eigen::Matrix3f R_wc = node.T_wc.block<3, 3>(0, 0);
        const Eigen::Vector3f t_wc = node.T_wc.block<3, 1>(0, 3);
        out.reserve(std::min(max_points, node.icp_cloud.sift_keypoints.size()));
        for (const auto& kp : node.icp_cloud.sift_keypoints) {
            if (kp.point_c.z() > 0.0f && kp.depth_weight > 0.0f && kp.point_c.allFinite()) {
                const Eigen::Vector3f p_w = R_wc * kp.point_c + t_wc;
                out.emplace_back(
                    p_w.x(),
                    p_w.y(),
                    p_w.z(),
                    std::clamp(kp.depth_weight, 0.0f, 1.0f));
                if (out.size() >= max_points) {
                    break;
                }
            }
        }
        if (!out.empty()) {
            break;
        }
    }
    return out;
}

std::vector<Eigen::Vector4f> PoseGraphOptimizer::GetRecentSiftPoints(
    size_t max_points,
    size_t max_keyframes) const {
    std::vector<Eigen::Vector4f> out;
    if (max_points == 0 || max_keyframes == 0) {
        return out;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (nodes_.empty()) {
        return out;
    }

    out.reserve(max_points);
    size_t kf_used = 0;
    for (auto it = nodes_.rbegin(); it != nodes_.rend() && kf_used < max_keyframes && out.size() < max_points; ++it) {
        const auto& node = *it;
        if (node.icp_cloud.sift_keypoints.empty()) {
            continue;
        }
        ++kf_used;
        const Eigen::Matrix3f R_wc = node.T_wc.block<3, 3>(0, 0);
        const Eigen::Vector3f t_wc = node.T_wc.block<3, 1>(0, 3);
        for (const auto& kp : node.icp_cloud.sift_keypoints) {
            if (kp.point_c.z() > 0.0f && kp.depth_weight > 0.0f && kp.point_c.allFinite()) {
                const Eigen::Vector3f p_w = R_wc * kp.point_c + t_wc;
                out.emplace_back(
                    p_w.x(),
                    p_w.y(),
                    p_w.z(),
                    std::clamp(kp.depth_weight, 0.0f, 1.0f));
                if (out.size() >= max_points) {
                    break;
                }
            }
        }
    }
    return out;
}

void PoseGraphOptimizer::AddBootstrapSiftFrame(
    uint64_t frame_id,
    const Eigen::Matrix4f& T_wc,
    const Intrinsics& intrinsics,
    std::vector<SiftKeypoint> keypoints_2d) {
    if (keypoints_2d.empty() || intrinsics.fx <= 0.0f || intrinsics.fy <= 0.0f) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (bootstrap_sift_frames_.size() >= 4) {
        bootstrap_sift_frames_.erase(bootstrap_sift_frames_.begin());
    }
    BootstrapSiftFrame bf;
    bf.frame_id = frame_id;
    bf.T_wc = OrthonormalizePose(T_wc);
    bf.intrinsics = intrinsics;
    bf.keypoints = std::move(keypoints_2d);
    bootstrap_sift_frames_.push_back(std::move(bf));
}

SiftAlignmentAnchors PoseGraphOptimizer::EstimateSiftMetricAnchors(
    const uint8_t* rgb,
    int width,
    int height,
    const Intrinsics& scaled_K,
    const Eigen::Matrix4f& T_wc_curr,
    float min_depth_m,
    float max_depth_m,
    size_t target_triangulated_count) const {
    SiftAlignmentAnchors result;
    if (rgb == nullptr || width < 16 || height < 16 ||
        scaled_K.fx <= 0.0f || scaled_K.fy <= 0.0f) {
        return result;
    }

    ExtractSiftKeypoints2D(rgb, width, height, result.extracted_2d_keypoints);
    if (result.extracted_2d_keypoints.size() < 4) {
        return result;
    }

    struct RefSnapshot {
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        Intrinsics intrinsics{};
        std::vector<SiftKeypoint> keypoints;
        bool is_aligned_node = false;
        float baseline_m = 0.0f;
    };

    std::vector<RefSnapshot> refs;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const Eigen::Vector3f t_curr = T_wc_curr.block<3, 1>(0, 3);
        const Eigen::Vector3f fwd_curr = T_wc_curr.block<3, 1>(0, 2).normalized();
        constexpr float kMinCosAngle = 0.42261826f;  // cos(65 deg)

        size_t node_count = 0;
        for (auto it = nodes_.rbegin(); it != nodes_.rend() && node_count < 6; ++it) {
            const auto& node = *it;
            if (node.icp_cloud.sift_keypoints.empty() ||
                node.icp_cloud.sift_intrinsics.fx <= 0.0f ||
                node.icp_cloud.sift_intrinsics.fy <= 0.0f) {
                continue;
            }
            const Eigen::Vector3f fwd_ref = node.T_wc.block<3, 1>(0, 2).normalized();
            if (fwd_curr.dot(fwd_ref) < kMinCosAngle) {
                continue;
            }
            RefSnapshot snap;
            snap.T_wc = node.T_wc;
            snap.intrinsics = node.icp_cloud.sift_intrinsics;
            snap.keypoints = node.icp_cloud.sift_keypoints;
            snap.is_aligned_node = true;
            snap.baseline_m = (t_curr - node.T_wc.block<3, 1>(0, 3)).norm();
            refs.push_back(std::move(snap));
            ++node_count;
        }
        for (auto it = bootstrap_sift_frames_.rbegin(); it != bootstrap_sift_frames_.rend(); ++it) {
            const Eigen::Vector3f fwd_ref = it->T_wc.block<3, 1>(0, 2).normalized();
            if (fwd_curr.dot(fwd_ref) < kMinCosAngle) {
                continue;
            }
            RefSnapshot snap;
            snap.T_wc = it->T_wc;
            snap.intrinsics = it->intrinsics;
            snap.keypoints = it->keypoints;
            snap.is_aligned_node = false;
            snap.baseline_m = (t_curr - it->T_wc.block<3, 1>(0, 3)).norm();
            refs.push_back(std::move(snap));
        }
    }

    if (refs.empty()) {
        return result;
    }

    // Prioritize frames with sufficient translation parallax (>= 3 cm, preferring ~0.15-0.35 m)
    // before low-parallax aligned frames used for pure-rotation landmark matching.
    std::sort(refs.begin(), refs.end(), [](const RefSnapshot& a, const RefSnapshot& b) {
        const bool a_has_base = a.baseline_m >= 0.03f;
        const bool b_has_base = b.baseline_m >= 0.03f;
        if (a_has_base != b_has_base) {
            return a_has_base;
        }
        if (a_has_base) {
            return std::min(a.baseline_m, 0.35f) > std::min(b.baseline_m, 0.35f);
        }
        return a.is_aligned_node && !b.is_aligned_node;
    });

    const size_t n_curr = result.extracted_2d_keypoints.size();
    struct TriangulatedObs {
        bool valid = false;
        Eigen::Vector3f p_w = Eigen::Vector3f::Zero();
        float conf = 0.0f;
        float score = 0.0f;
    };
    struct MatchedLandmarkObs {
        bool valid = false;
        Eigen::Vector3f p_w = Eigen::Vector3f::Zero();
        float conf = 0.0f;
        float reproj_err_px = std::numeric_limits<float>::infinity();
    };

    std::vector<TriangulatedObs> best_tri(n_curr);
    std::vector<MatchedLandmarkObs> best_lm(n_curr);
    size_t triangulated_count = 0;

    const Eigen::Matrix3d R_wc_curr = T_wc_curr.block<3, 3>(0, 0).cast<double>();
    const Eigen::Vector3d t_wc_curr = T_wc_curr.block<3, 1>(0, 3).cast<double>();
    const Eigen::Matrix3d R_cw_curr = R_wc_curr.transpose();
    const Eigen::Vector3d t_cw_curr = -R_cw_curr * t_wc_curr;

    constexpr double kMinParallaxRad = 2.0 * 3.14159265358979323846 / 180.0;
    constexpr double kMaxParallaxRad = 65.0 * 3.14159265358979323846 / 180.0;
    constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

    for (const auto& ref : refs) {
        if (triangulated_count >= target_triangulated_count) {
            break;
        }
        const auto matches = MatchSiftFeatures(ref.keypoints, result.extracted_2d_keypoints, 0.75f);
        if (matches.empty()) {
            continue;
        }

        const Eigen::Matrix3d R_wc_ref = ref.T_wc.block<3, 3>(0, 0).cast<double>();
        const Eigen::Vector3d t_wc_ref = ref.T_wc.block<3, 1>(0, 3).cast<double>();
        const Eigen::Matrix3d R_cw_ref = R_wc_ref.transpose();
        const Eigen::Vector3d t_cw_ref = -R_cw_ref * t_wc_ref;

        // T_rc = T_wc_ref^-1 * T_wc_curr
        const Eigen::Matrix3d R_rc = R_cw_ref * R_wc_curr;
        const Eigen::Vector3d t_rc = R_cw_ref * t_wc_curr + t_cw_ref;
        const Eigen::Vector3d O_r_in_c = -R_rc.transpose() * t_rc;

        for (const auto& m : matches) {
            const SiftKeypoint& kp_r = ref.keypoints[m.first];
            const SiftKeypoint& kp_c = result.extracted_2d_keypoints[m.second];

            // 1. Two-view VIO midpoint triangulation
            const Eigen::Vector3d d_r = Eigen::Vector3d(
                (static_cast<double>(kp_r.u) - ref.intrinsics.cx) / ref.intrinsics.fx,
                (static_cast<double>(kp_r.v) - ref.intrinsics.cy) / ref.intrinsics.fy,
                1.0).normalized();
            const Eigen::Vector3d d_c = Eigen::Vector3d(
                (static_cast<double>(kp_c.u) - scaled_K.cx) / scaled_K.fx,
                (static_cast<double>(kp_c.v) - scaled_K.cy) / scaled_K.fy,
                1.0).normalized();

            const Eigen::Vector3d d_r_in_c = R_rc.transpose() * d_r;
            const double e = std::clamp(d_c.dot(d_r_in_c), -1.0, 1.0);
            const double parallax_rad = std::acos(e);
            const double det = 1.0 - e * e;

            if (parallax_rad >= kMinParallaxRad &&
                parallax_rad <= kMaxParallaxRad &&
                det >= 1e-4) {
                const double rhs0 = d_c.dot(O_r_in_c);
                const double rhs1 = -d_r_in_c.dot(O_r_in_c);
                const double s_c = (rhs0 + e * rhs1) / det;
                const double s_r = (e * rhs0 + rhs1) / det;
                if (s_c > static_cast<double>(min_depth_m) &&
                    s_r > static_cast<double>(min_depth_m)) {
                    const Eigen::Vector3d p_c =
                        0.5 * (s_c * d_c + (O_r_in_c + s_r * d_r_in_c));
                    const Eigen::Vector3d p_r = R_rc * p_c + t_rc;
                    if (p_c.z() >= static_cast<double>(min_depth_m) &&
                        p_c.z() <= static_cast<double>(max_depth_m) &&
                        p_r.z() >= static_cast<double>(min_depth_m) &&
                        p_r.z() <= static_cast<double>(max_depth_m)) {
                        const double uc = scaled_K.fx * (p_c.x() / p_c.z()) + scaled_K.cx;
                        const double vc = scaled_K.fy * (p_c.y() / p_c.z()) + scaled_K.cy;
                        const double ur = ref.intrinsics.fx * (p_r.x() / p_r.z()) + ref.intrinsics.cx;
                        const double vr = ref.intrinsics.fy * (p_r.y() / p_r.z()) + ref.intrinsics.cy;
                        const double err_c = std::hypot(uc - kp_c.u, vc - kp_c.v);
                        const double err_r = std::hypot(ur - kp_r.u, vr - kp_r.v);
                        if (err_c <= 3.0 && err_r <= 3.0) {
                            const double parallax_deg = parallax_rad * kRadToDeg;
                            const float score = static_cast<float>(
                                parallax_deg / (1.0 + err_c + err_r));
                            const float conf = std::clamp(
                                static_cast<float>(parallax_deg / 8.0) *
                                    std::clamp(static_cast<float>(1.0 / (1.0 + 0.5 * (err_c + err_r))), 0.45f, 1.0f),
                                0.25f, 0.80f);
                            auto& slot = best_tri[m.second];
                            if (!slot.valid) {
                                ++triangulated_count;
                            }
                            if (!slot.valid || score > slot.score) {
                                slot.valid = true;
                                slot.p_w = (R_wc_curr * p_c + t_wc_curr).cast<float>();
                                slot.conf = conf;
                                slot.score = score;
                            }
                            continue;
                        }
                    }
                }
            }

            // 2. Pure-rotation / low-parallax fallback: project aligned node's 3D SIFT landmark
            if (ref.is_aligned_node &&
                kp_r.point_c.z() >= min_depth_m &&
                kp_r.point_c.z() <= max_depth_m &&
                kp_r.depth_weight >= 0.2f &&
                kp_r.point_c.allFinite()) {
                const Eigen::Vector3d p_w = R_wc_ref * kp_r.point_c.cast<double>() + t_wc_ref;
                const Eigen::Vector3d p_c = R_cw_curr * p_w + t_cw_curr;
                if (p_c.z() >= static_cast<double>(min_depth_m) &&
                    p_c.z() <= static_cast<double>(max_depth_m)) {
                    const double uc = scaled_K.fx * (p_c.x() / p_c.z()) + scaled_K.cx;
                    const double vc = scaled_K.fy * (p_c.y() / p_c.z()) + scaled_K.cy;
                    const float err_px = static_cast<float>(std::hypot(uc - kp_c.u, vc - kp_c.v));
                    if (err_px <= 12.0f) {
                        const float conf = std::clamp(0.45f * kp_r.depth_weight, 0.20f, 0.55f);
                        auto& lm_slot = best_lm[m.second];
                        if (!lm_slot.valid ||
                            conf > lm_slot.conf ||
                            (conf == lm_slot.conf && err_px < lm_slot.reproj_err_px)) {
                            lm_slot.valid = true;
                            lm_slot.p_w = p_w.cast<float>();
                            lm_slot.conf = conf;
                            lm_slot.reproj_err_px = err_px;
                        }
                    }
                }
            }
        }
    }

    result.triangulated_world_pts.reserve(triangulated_count);
    for (size_t i = 0; i < n_curr; ++i) {
        if (best_tri[i].valid) {
            result.triangulated_world_pts.emplace_back(
                best_tri[i].p_w.x(), best_tri[i].p_w.y(), best_tri[i].p_w.z(), best_tri[i].conf);
        } else if (best_lm[i].valid) {
            result.matched_landmark_world_pts.emplace_back(
                best_lm[i].p_w.x(), best_lm[i].p_w.y(), best_lm[i].p_w.z(), best_lm[i].conf);
        }
    }

    return result;
}

void PoseGraphOptimizer::SetMinLoopSeparation(size_t min_sep) {
    std::lock_guard<std::mutex> lock(mutex_);
    min_loop_separation_ = std::max<size_t>(2, min_sep);
}

void PoseGraphOptimizer::SetMaxLoopTranslationM(float max_trans_m) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_loop_translation_m_ = std::max(0.01f, max_trans_m);
}

void PoseGraphOptimizer::SetMaxLoopAngleDeg(float max_angle_deg) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_loop_angle_deg_ = std::clamp(max_angle_deg, 1.0f, 180.0f);
}

void PoseGraphOptimizer::SetMinCovisibilityRatio(float min_covis) {
    std::lock_guard<std::mutex> lock(mutex_);
    min_covisibility_ratio_ = std::clamp(min_covis, 0.0f, 1.0f);
}

PoseGraphOptimizer::AcRansacNfaResult PoseGraphOptimizer::EvaluateAcRansac2D(
    const std::vector<double>& residuals_px,
    size_t sample_size,
    double image_area_px2,
    double max_threshold_px) {
    AcRansacTables tables;
    tables.Init(residuals_px.size(), sample_size, image_area_px2);
    std::vector<double> scratch;
    return AcRansacBestNfa(residuals_px, tables, max_threshold_px, scratch);
}

double PoseGraphOptimizer::ComputeAcRansacLowerBound2D(
    const std::vector<double>& residuals_px,
    size_t sample_size,
    double image_area_px2,
    double max_threshold_px) {
    AcRansacTables tables;
    tables.Init(residuals_px.size(), sample_size, image_area_px2);
    return AcRansacBestNfaLowerBound(residuals_px, tables, max_threshold_px);
}

}  // namespace pocketscan

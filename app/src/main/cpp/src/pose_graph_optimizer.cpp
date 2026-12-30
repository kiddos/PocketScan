#include "pose_graph_optimizer.h"
#include "pocketscan_log.h"

#define LOGI(...) POCKETSCAN_LOGI("PocketScanPoseGraph", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanPoseGraph", __VA_ARGS__)

#include <Eigen/SVD>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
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
#include "projective_icp.h"
#include "se3_math.h"
#include "sift_features.h"

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;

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
        const double inv_scale = 1.0 / std::max(0.20, _measurement);
        _error[0] = ((v->estimate()[0] * d_kf_ + v->estimate()[1]) - _measurement) * inv_scale;
    }

    void linearizeOplus() override {
        const double inv_scale = 1.0 / std::max(0.20, _measurement);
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

        const double z_scale = std::max(0.25, 0.5 * (p_i_c.z() + p_j_c.z()));
        _error[0] = normal_j_.dot(p_in_j - p_j_c) / z_scale;
        const double d_in_j = 1.0 / std::max(p_in_j.z(), 0.10);
        const double d_scale = std::max(0.20, 0.5 * (d_in_j + d_j_corr));
        _error[1] = (d_in_j - d_j_corr) / d_scale;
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
    icp_edge_logs_.clear();
    bootstrap_sift_frames_.clear();
    loop_closure_count_ = 0;
    last_local_ba_node_count_ = 0;
    has_refined_edges_ = false;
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
        const bool seq_clouds_ready = seq_cfg.enable_depth_term
            ? (nodes_[prev_idx].icp_cloud.valid_count >= seq_cfg.min_cloud_points &&
               nodes_[curr_idx].icp_cloud.valid_count >= seq_cfg.min_cloud_points)
            : (!nodes_[prev_idx].icp_cloud.sift_keypoints.empty() &&
               !nodes_[curr_idx].icp_cloud.sift_keypoints.empty());
        if (seq_cfg.enabled &&
            seq_clouds_ready &&
            odom_edge.covisibility_ratio >= seq_cfg.min_covisibility) {
            IcpConfig seq_icp_cfg;
            seq_icp_cfg.enable_depth_term = seq_cfg.enable_depth_term;
            seq_icp_cfg.min_cloud_points = seq_cfg.min_cloud_points;
            seq_icp_cfg.max_correspondence_dist_m = seq_cfg.max_correspondence_dist_m;
            seq_icp_cfg.prior_translation_reg = seq_cfg.prior_translation_reg;
            seq_icp_cfg.prior_rotation_reg = seq_cfg.prior_rotation_reg;
            seq_icp_cfg.max_iterations = seq_cfg.max_iterations;
            seq_icp_cfg.use_plane_to_plane_gicp = seq_cfg.use_plane_to_plane_gicp;
            seq_icp_cfg.enable_relative_depth_scale = seq_cfg.enable_relative_depth_scale;
            seq_icp_cfg.enable_sift_visual_term = (!seq_cfg.enable_depth_term || seq_cfg.sift_reproj_weight > 0.0f);
            seq_icp_cfg.sift_reproj_weight = static_cast<double>(seq_cfg.sift_reproj_weight);
            seq_icp_cfg.enable_sift_ransac = seq_cfg.enable_sift_ransac;
            seq_icp_cfg.use_ac_ransac = seq_cfg.use_ac_ransac;
            const IcpRefinementResult icp = RefineRelativePoseProjectiveIcp(
                nodes_[prev_idx].icp_cloud,
                nodes_[curr_idx].icp_cloud,
                prior_T_ij,
                seq_icp_cfg);
            const bool ok_delta =
                icp.delta_translation_m <= seq_cfg.max_delta_translation_m &&
                icp.delta_rotation_deg <= seq_cfg.max_delta_rotation_deg;
            const bool depth_ok =
                seq_cfg.enable_depth_term &&
                icp.inlier_count >= seq_cfg.min_inliers &&
                icp.well_constrained_dofs >= seq_cfg.min_well_constrained_dofs &&
                icp.rmse_m < seq_cfg.max_rmse_m &&
                icp.same_gate_rmse_ratio < seq_cfg.max_same_gate_rmse_ratio;
            const bool depth_non_regressing =
                !seq_cfg.enable_depth_term ||
                (icp.inlier_count >= seq_cfg.sift_verified_min_depth_inliers &&
                 icp.same_gate_rmse_ratio <= seq_cfg.sift_verified_max_depth_ratio);
            const float sift_rmse_drop_px =
                icp.initial_sift_reproj_rmse_px - icp.sift_reproj_rmse_px;
            const bool sift_verified_allowed =
                seq_icp_cfg.enable_sift_visual_term &&
                (!seq_cfg.enable_depth_term || seq_cfg.enable_sift_verified_acceptance);
            const bool sift_ok =
                sift_verified_allowed &&
                icp.sift_inlier_count >= seq_cfg.min_sift_seq_inliers &&
                icp.well_constrained_dofs >= seq_cfg.min_well_constrained_dofs &&
                icp.sift_well_constrained_dofs >= 2 &&
                icp.sift_reproj_rmse_px < seq_cfg.max_sift_rmse_px &&
                icp.sift_same_gate_rmse_ratio < seq_cfg.max_same_gate_rmse_ratio &&
                sift_rmse_drop_px >= seq_cfg.min_sift_rmse_drop_px &&
                depth_non_regressing;
            const bool accepted = icp.converged && ok_delta && (depth_ok || sift_ok);
            std::string seq_reason;
            if (accepted) {
                seq_reason = (depth_ok && sift_ok) ? "ok_both" : (depth_ok ? "ok_depth" : "ok_sift");
            } else {
                auto append_reason = [&](const char* r) {
                    if (!seq_reason.empty()) seq_reason += '+';
                    seq_reason += r;
                };
                if (!icp.converged) append_reason("no_conv");
                if (seq_cfg.enable_depth_term) {
                    if (icp.inlier_count < seq_cfg.min_inliers) append_reason("inl");
                    if (icp.well_constrained_dofs < seq_cfg.min_well_constrained_dofs) append_reason("dofs");
                    if (icp.rmse_m >= seq_cfg.max_rmse_m) append_reason("rmse");
                    if (icp.same_gate_rmse_ratio >= seq_cfg.max_same_gate_rmse_ratio) append_reason("ratio");
                    if (sift_verified_allowed) {
                        if (icp.sift_inlier_count < seq_cfg.min_sift_seq_inliers) append_reason("s_inl");
                        if (icp.sift_well_constrained_dofs < 2) append_reason("s_dof");
                        if (icp.sift_reproj_rmse_px >= seq_cfg.max_sift_rmse_px) append_reason("s_rmse");
                        if (icp.sift_same_gate_rmse_ratio >= seq_cfg.max_same_gate_rmse_ratio) append_reason("s_ratio");
                        if (sift_rmse_drop_px < seq_cfg.min_sift_rmse_drop_px) append_reason("s_drop");
                        if (!depth_non_regressing) append_reason("d_veto");
                    }
                } else {
                    if (icp.sift_inlier_count < seq_cfg.min_sift_seq_inliers) append_reason("inl");
                    if (icp.well_constrained_dofs < seq_cfg.min_well_constrained_dofs) append_reason("dofs");
                    if (icp.sift_reproj_rmse_px >= seq_cfg.max_sift_rmse_px) append_reason("rmse");
                    if (icp.sift_same_gate_rmse_ratio >= seq_cfg.max_same_gate_rmse_ratio) append_reason("ratio");
                    if (sift_rmse_drop_px < seq_cfg.min_sift_rmse_drop_px) append_reason("s_drop");
                }
                if (icp.delta_translation_m > seq_cfg.max_delta_translation_m) append_reason("dt");
                if (icp.delta_rotation_deg > seq_cfg.max_delta_rotation_deg) append_reason("dr");
            }
            const char* mode_tag = !seq_icp_cfg.enable_depth_term
                ? "SIFT"
                : (seq_icp_cfg.use_plane_to_plane_gicp ? "GICP" : "P2PL");
            LOGI("SeqICP [%zu->%zu] %s (%s): rmse=%.2f->%.2fmm (ratio=%.3f), inl=%d, sift=%d/%d(%.2f->%.2fpx,sr=%.3f), dofs=%d(d=%d,s=%d), dt=%.1fmm, dr=%.2fdeg, sc=%.3f, cos=(%.2f,%.2f), reason=%s",
                 prev_idx, curr_idx,
                 accepted ? "ACCEPTED" : (icp.converged ? "REJECTED" : "NO_CONV"),
                 mode_tag,
                 icp.initial_rmse_m * 1000.0f, icp.rmse_m * 1000.0f, icp.same_gate_rmse_ratio,
                 icp.inlier_count, icp.sift_inlier_count, icp.sift_raw_matches,
                 icp.initial_sift_reproj_rmse_px, icp.sift_reproj_rmse_px, icp.sift_same_gate_rmse_ratio,
                 icp.well_constrained_dofs, icp.depth_well_constrained_dofs, icp.sift_well_constrained_dofs,
                 icp.delta_translation_m * 1000.0f, icp.delta_rotation_deg,
                 icp.estimated_source_scale,
                 icp.has_term_step_comparison ? icp.depth_sift_step_t_cos : 0.0f,
                 icp.has_term_step_comparison ? icp.depth_sift_step_r_cos : 0.0f,
                 seq_reason.c_str());
            icp_edge_logs_.push_back(IcpEdgeLogEntry{
                false, prev_idx, curr_idx, odom_edge.covisibility_ratio, accepted, seq_reason, icp});
            if (accepted) {
                odom_edge.T_ij = icp.T_ij;
                odom_edge.weight = seq_cfg.edge_weight;
                odom_edge.is_refined = true;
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
            const bool both_have_clouds = seq_icp_config_.enable_depth_term
                ? (nodes_[best_cand_idx].icp_cloud.valid_count >= 60 &&
                   nodes_[curr_idx].icp_cloud.valid_count >= 60)
                : (!nodes_[best_cand_idx].icp_cloud.sift_keypoints.empty() &&
                   !nodes_[curr_idx].icp_cloud.sift_keypoints.empty());

            bool add_edge = !both_have_clouds;
            Eigen::Matrix4f measured_T_ij = T_ij_prior;
            float edge_weight = 3.0f;

            if (both_have_clouds && seq_icp_config_.enable_loop_icp) {
                IcpConfig loop_icp_cfg;
                loop_icp_cfg.enable_depth_term = seq_icp_config_.enable_depth_term;
                loop_icp_cfg.max_correspondence_dist_m = std::max(0.10f, max_loop_translation_m_);
                loop_icp_cfg.prior_translation_reg = 0.015f;
                loop_icp_cfg.prior_rotation_reg = 0.015f;
                loop_icp_cfg.max_iterations = 10;
                loop_icp_cfg.use_plane_to_plane_gicp = seq_icp_config_.use_plane_to_plane_gicp;
                loop_icp_cfg.enable_relative_depth_scale = seq_icp_config_.enable_relative_depth_scale;
                loop_icp_cfg.enable_sift_visual_term =
                    (!seq_icp_config_.enable_depth_term || seq_icp_config_.sift_reproj_weight > 0.0f);
                loop_icp_cfg.sift_reproj_weight = static_cast<double>(seq_icp_config_.sift_reproj_weight);
                loop_icp_cfg.enable_sift_ransac = seq_icp_config_.enable_loop_sift_ransac;
                loop_icp_cfg.use_ac_ransac = seq_icp_config_.use_ac_ransac;
                const IcpRefinementResult loop_icp = RefineRelativePoseProjectiveIcp(
                    nodes_[best_cand_idx].icp_cloud,
                    nodes_[curr_idx].icp_cloud,
                    T_ij_prior,
                    loop_icp_cfg);
                // Accept loop closure ICP when either:
                //   (a) Dense depth achieves an honest >= 25% same-gate RMSE drop within 50mm/8deg, OR
                //   (b) SIFT achieves a clear >= 25% same-gate reprojection drop (>= min_sift_rmse_drop_px)
                //       without dense depth regressing (tiered up to loop_sift_max_delta_translation_m / deg).
                const float depth_max_dt = std::min(max_loop_translation_m_, 0.05f);
                const float depth_max_dr = std::min(max_loop_angle_deg_, 8.0f);
                const float sift_max_dt = std::min(
                    max_loop_translation_m_, seq_icp_config_.loop_sift_max_delta_translation_m);
                const float sift_max_dr = std::min(
                    max_loop_angle_deg_, seq_icp_config_.loop_sift_max_delta_rotation_deg);
                const bool depth_ok =
                    loop_icp_cfg.enable_depth_term &&
                    loop_icp.inlier_count >= 60 &&
                    loop_icp.well_constrained_dofs >= 2 &&
                    loop_icp.rmse_m <= 0.015f &&
                    loop_icp.same_gate_rmse_ratio < 0.75f &&
                    loop_icp.delta_translation_m <= depth_max_dt &&
                    loop_icp.delta_rotation_deg <= depth_max_dr;
                const bool depth_non_regressing =
                    !loop_icp_cfg.enable_depth_term ||
                    (loop_icp.inlier_count >= seq_icp_config_.sift_verified_min_depth_inliers &&
                     loop_icp.same_gate_rmse_ratio <= seq_icp_config_.sift_verified_max_depth_ratio);
                const float loop_sift_drop_px =
                    loop_icp.initial_sift_reproj_rmse_px - loop_icp.sift_reproj_rmse_px;
                const bool loop_sift_allowed =
                    loop_icp_cfg.enable_sift_visual_term &&
                    (!loop_icp_cfg.enable_depth_term || seq_icp_config_.enable_sift_verified_acceptance);
                const bool sift_ok =
                    loop_sift_allowed &&
                    loop_icp.sift_inlier_count >= seq_icp_config_.loop_min_sift_inliers &&
                    loop_icp.well_constrained_dofs >= 2 &&
                    loop_icp.sift_well_constrained_dofs >= 2 &&
                    loop_icp.sift_reproj_rmse_px <= seq_icp_config_.loop_max_sift_rmse_px &&
                    loop_icp.sift_same_gate_rmse_ratio < 0.75f &&
                    loop_sift_drop_px >= seq_icp_config_.min_sift_rmse_drop_px &&
                    depth_non_regressing &&
                    loop_icp.delta_translation_m <= sift_max_dt &&
                    loop_icp.delta_rotation_deg <= sift_max_dr;
                const bool accepted = loop_icp.converged && (depth_ok || sift_ok);
                std::string loop_reason;
                if (accepted) {
                    loop_reason = (depth_ok && sift_ok) ? "ok_both" : (depth_ok ? "ok_depth" : "ok_sift");
                } else {
                    auto append_reason = [&](const char* r) {
                        if (!loop_reason.empty()) loop_reason += '+';
                        loop_reason += r;
                    };
                    if (!loop_icp.converged) append_reason("no_conv");
                    if (loop_icp_cfg.enable_depth_term) {
                        if (loop_icp.inlier_count < 60) append_reason("inl");
                        if (loop_icp.well_constrained_dofs < 2) append_reason("dofs");
                        if (loop_icp.rmse_m > 0.015f) append_reason("rmse");
                        if (loop_icp.same_gate_rmse_ratio >= 0.75f) append_reason("ratio");
                        if (loop_icp.delta_translation_m > depth_max_dt) append_reason("dt");
                        if (loop_icp.delta_rotation_deg > depth_max_dr) append_reason("dr");
                        if (loop_sift_allowed) {
                            if (loop_icp.sift_inlier_count < seq_icp_config_.loop_min_sift_inliers) append_reason("s_inl");
                            if (loop_icp.sift_well_constrained_dofs < 2) append_reason("s_dof");
                            if (loop_icp.sift_reproj_rmse_px > seq_icp_config_.loop_max_sift_rmse_px) append_reason("s_rmse");
                            if (loop_icp.sift_same_gate_rmse_ratio >= 0.75f) append_reason("s_ratio");
                            if (loop_sift_drop_px < seq_icp_config_.min_sift_rmse_drop_px) append_reason("s_drop");
                            if (!depth_non_regressing) append_reason("d_veto");
                            if (loop_icp.delta_translation_m > sift_max_dt) append_reason("s_dt");
                            if (loop_icp.delta_rotation_deg > sift_max_dr) append_reason("s_dr");
                        }
                    } else {
                        if (loop_icp.sift_inlier_count < seq_icp_config_.loop_min_sift_inliers) append_reason("inl");
                        if (loop_icp.well_constrained_dofs < 2) append_reason("dofs");
                        if (loop_icp.sift_reproj_rmse_px > seq_icp_config_.loop_max_sift_rmse_px) append_reason("rmse");
                        if (loop_icp.sift_same_gate_rmse_ratio >= 0.75f) append_reason("ratio");
                        if (loop_sift_drop_px < seq_icp_config_.min_sift_rmse_drop_px) append_reason("s_drop");
                        if (loop_icp.delta_translation_m > sift_max_dt) append_reason("dt");
                        if (loop_icp.delta_rotation_deg > sift_max_dr) append_reason("dr");
                    }
                }
                const char* mode_tag = !loop_icp_cfg.enable_depth_term
                    ? "SIFT"
                    : (loop_icp_cfg.use_plane_to_plane_gicp ? "GICP" : "P2PL");
                LOGI("LoopICP [%zu->%zu] %s (%s): rmse=%.2f->%.2fmm (ratio=%.3f), inl=%d, sift=%d/%d(%.2f->%.2fpx,sr=%.3f), dofs=%d(d=%d,s=%d), dt=%.1fmm, dr=%.2fdeg, sc=%.3f, cos=(%.2f,%.2f), reason=%s",
                     best_cand_idx, curr_idx,
                     accepted ? "ACCEPTED" : (loop_icp.converged ? "REJECTED" : "NO_CONV"),
                     mode_tag,
                     loop_icp.initial_rmse_m * 1000.0f, loop_icp.rmse_m * 1000.0f, loop_icp.same_gate_rmse_ratio,
                     loop_icp.inlier_count, loop_icp.sift_inlier_count, loop_icp.sift_raw_matches,
                     loop_icp.initial_sift_reproj_rmse_px, loop_icp.sift_reproj_rmse_px, loop_icp.sift_same_gate_rmse_ratio,
                     loop_icp.well_constrained_dofs, loop_icp.depth_well_constrained_dofs, loop_icp.sift_well_constrained_dofs,
                     loop_icp.delta_translation_m * 1000.0f, loop_icp.delta_rotation_deg,
                     loop_icp.estimated_source_scale,
                     loop_icp.has_term_step_comparison ? loop_icp.depth_sift_step_t_cos : 0.0f,
                     loop_icp.has_term_step_comparison ? loop_icp.depth_sift_step_r_cos : 0.0f,
                     loop_reason.c_str());
                icp_edge_logs_.push_back(IcpEdgeLogEntry{
                    true, best_cand_idx, curr_idx, best_covis, accepted, loop_reason, loop_icp});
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
                loop_edge.is_refined = true;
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
        anchors.reserve(std::min<size_t>(world_pts_4d.size(), 150));
        for (const auto& pt : world_pts_4d) {
            if (anchors.size() >= 150) {
                break;
            }
            if (pt.w() < 0.2f || !std::isfinite(pt.x()) || !std::isfinite(pt.y()) || !std::isfinite(pt.z())) {
                continue;
            }
            const Eigen::Vector3f p_c = R_cw * pt.head<3>() + t_cw;
            if (p_c.z() < kMinValidDepthM || p_c.z() > kMaxValidDepthM) {
                continue;
            }
            const float uf = (keyframe.depth_intrinsics.fx * p_c.x() / p_c.z()) + keyframe.depth_intrinsics.cx;
            const float vf = (keyframe.depth_intrinsics.fy * p_c.y() / p_c.z()) + keyframe.depth_intrinsics.cy;
            if (uf < 0.0f || uf >= static_cast<float>(w - 1) ||
                vf < 0.0f || vf >= static_cast<float>(h - 1)) {
                continue;
            }
            const int u0 = static_cast<int>(std::floor(uf));
            const int v0 = static_cast<int>(std::floor(vf));
            const int u1 = std::min(u0 + 1, w - 1);
            const int v1 = std::min(v0 + 1, h - 1);
            const float d00 = keyframe.metric_depth_m[static_cast<size_t>(v0 * w + u0)];
            const float d10 = keyframe.metric_depth_m[static_cast<size_t>(v0 * w + u1)];
            const float d01 = keyframe.metric_depth_m[static_cast<size_t>(v1 * w + u0)];
            const float d11 = keyframe.metric_depth_m[static_cast<size_t>(v1 * w + u1)];
            float z_kf = 0.0f;
            if (std::isfinite(d00) && std::isfinite(d10) && std::isfinite(d01) && std::isfinite(d11) &&
                d00 >= kMinValidDepthM && d10 >= kMinValidDepthM &&
                d01 >= kMinValidDepthM && d11 >= kMinValidDepthM &&
                d00 <= kMaxValidDepthM && d10 <= kMaxValidDepthM &&
                d01 <= kMaxValidDepthM && d11 <= kMaxValidDepthM) {
                const float du = uf - static_cast<float>(u0);
                const float dv = vf - static_cast<float>(v0);
                z_kf = (1.0f - dv) * ((1.0f - du) * d00 + du * d10) +
                       dv * ((1.0f - du) * d01 + du * d11);
            } else {
                const int un = std::clamp(static_cast<int>(std::lround(uf)), 0, w - 1);
                const int vn = std::clamp(static_cast<int>(std::lround(vf)), 0, h - 1);
                z_kf = keyframe.metric_depth_m[static_cast<size_t>(vn * w + un)];
            }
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
    edge.is_refined = true;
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
    seq_icp_config_.enable_loop_icp = config.enable_loop_icp;
    seq_icp_config_.enable_depth_term = config.enable_depth_term;
    seq_icp_config_.enable_sift_verified_acceptance = config.enable_sift_verified_acceptance;
    seq_icp_config_.min_sift_seq_inliers = std::clamp(seq_icp_config_.min_sift_seq_inliers, 6, 200);
    seq_icp_config_.sift_verified_min_depth_inliers =
        std::clamp(seq_icp_config_.sift_verified_min_depth_inliers, 20, 500);
    seq_icp_config_.max_sift_rmse_px = std::clamp(seq_icp_config_.max_sift_rmse_px, 0.5f, 15.0f);
    seq_icp_config_.min_sift_rmse_drop_px = std::clamp(seq_icp_config_.min_sift_rmse_drop_px, 0.0f, 10.0f);
    seq_icp_config_.sift_verified_max_depth_ratio =
        std::clamp(seq_icp_config_.sift_verified_max_depth_ratio, 0.50f, 1.25f);
    seq_icp_config_.loop_min_sift_inliers = std::clamp(seq_icp_config_.loop_min_sift_inliers, 6, 200);
    seq_icp_config_.loop_max_sift_rmse_px = std::clamp(seq_icp_config_.loop_max_sift_rmse_px, 0.5f, 15.0f);
    seq_icp_config_.loop_sift_max_delta_translation_m =
        std::clamp(seq_icp_config_.loop_sift_max_delta_translation_m, 0.02f, 0.40f);
    seq_icp_config_.loop_sift_max_delta_rotation_deg =
        std::clamp(seq_icp_config_.loop_sift_max_delta_rotation_deg, 2.0f, 30.0f);
    seq_icp_config_.enable_sift_ransac = config.enable_sift_ransac;
    seq_icp_config_.enable_loop_sift_ransac = config.enable_loop_sift_ransac;
    seq_icp_config_.use_ac_ransac = config.use_ac_ransac;
    seq_icp_config_.sift_reproj_weight = std::clamp(seq_icp_config_.sift_reproj_weight, 0.0f, 10.0f);
}

SequentialIcpConfig PoseGraphOptimizer::GetSequentialIcpConfig() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return seq_icp_config_;
}

std::vector<IcpEdgeLogEntry> PoseGraphOptimizer::GetIcpEdgeLogs() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return icp_edge_logs_;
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

    bool subset_has_verified_pose_edges = false;
    for (const auto& e : edges_) {
        if ((e.is_loop_closure || e.is_refined) &&
            pair_touches_refined_and_active(e.source_idx, e.target_idx)) {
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
                const PoseGraphNode& node = nodes_[gi];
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

            for (const auto& e : edges_) {
                if (!pair_touches_refined_and_active(e.source_idx, e.target_idx)) {
                    continue;
                }
                const size_t li = static_cast<size_t>(node_to_local[e.source_idx]);
                const size_t lj = static_cast<size_t>(node_to_local[e.target_idx]);

                auto* se3_edge = new g2o::EdgeSE3Expmap();
                se3_edge->setVertex(0, p1_poses[li]);
                se3_edge->setVertex(1, p1_poses[lj]);
                se3_edge->setMeasurement(Matrix4fToSe3Quat(e.T_ij).inverse());

                Eigen::Matrix<double, 6, 6> info = Eigen::Matrix<double, 6, 6>::Zero();
                const double w = static_cast<double>(e.weight) * vio_scale;
                info.block<3, 3>(0, 0) = (1500.0 * w) * Eigen::Matrix3d::Identity();
                info.block<3, 3>(3, 3) = (4400.0 * w) * Eigen::Matrix3d::Identity();
                se3_edge->setInformation(info);

                auto* rk = new g2o::RobustKernelHuber();
                rk->setDelta(e.is_loop_closure ? 2.0 : 0.5);
                se3_edge->setRobustKernel(rk);
                p1_opt.addEdge(se3_edge);
                ++pose_edges_added;
            }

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
                p1_converged = (p1_final_cost <= p1_initial_cost + 1e-6);

                for (size_t k = 0; k < active_n; ++k) {
                    const size_t gi = active_indices[k];
                    if (node_states[gi] != NodeBaState::kRefined) {
                        continue;
                    }
                    PoseGraphNode& node = nodes_[gi];
                    const Eigen::Matrix4f updated =
                        OrthonormalizePose(Se3QuatToMatrix4f(p1_poses[k]->estimate().inverse()));
                    const float pose_corr =
                        (updated.block<3, 1>(0, 3) - node.T_wc_initial.block<3, 1>(0, 3)).norm();
                    max_pose_corr = std::max(max_pose_corr, pose_corr);
                    node.T_wc = updated;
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
            const PoseGraphNode& node = nodes_[gi];
            const bool is_constant = (node_states[gi] == NodeBaState::kConstant);

            auto* v_pose = new g2o::VertexSE3Expmap();
            v_pose->setId(static_cast<int>(2 * k));
            v_pose->setEstimate(Matrix4fToSe3Quat(node.T_wc).inverse());
            v_pose->setFixed(true);
            p2_opt.addVertex(v_pose);
            p2_poses[k] = v_pose;

            auto* v_aff = new VertexAffineInvDepth(min_a_bound, max_a_bound, cfg.lock_depth_shift);
            v_aff->setId(static_cast<int>(2 * k + 1));
            const double init_a = std::clamp(static_cast<double>(node.affine_a), min_a_bound, max_a_bound);
            const double init_b = cfg.lock_depth_shift ? 0.0 : static_cast<double>(node.affine_b);
            v_aff->setEstimate(Eigen::Vector2d(init_a, init_b));
            if (is_constant || (gi == 0 && node.arcore_anchor_count >= 12)) {
                v_aff->setFixed(true);
            }
            p2_opt.addVertex(v_aff);
            p2_affines[k] = v_aff;

            if (is_constant) {
                continue;
            }

            if (!node.metric_anchors.empty()) {
                const double anchor_norm =
                    (1.0 / static_cast<double>(node.metric_anchors.size())) * (1.0 / (0.05 * 0.05));
                for (const auto& a : node.metric_anchors) {
                    auto* anchor_edge = new EdgeMetricDepthAnchor(1.0 / static_cast<double>(a.z_kf_m));
                    anchor_edge->setVertex(0, v_aff);
                    anchor_edge->setMeasurement(1.0 / static_cast<double>(a.z_arcore_m));
                    Eigen::Matrix<double, 1, 1> info;
                    info(0, 0) = anchor_norm * std::max(0.2, static_cast<double>(a.weight));
                    anchor_edge->setInformation(info);
                    auto* rk = new g2o::RobustKernelHuber();
                    rk->setDelta(0.08);
                    anchor_edge->setRobustKernel(rk);
                    p2_opt.addEdge(anchor_edge);
                    ++metric_anchor_edges_added;
                }
            }

            auto* prior_edge = new EdgeAffinePrior();
            prior_edge->setVertex(0, v_aff);
            prior_edge->setMeasurement(Eigen::Vector2d(1.0, 0.0));
            const double anchor_w =
                !node.metric_anchors.empty() ? 25.0
                : (node.arcore_anchor_count >= 12 ? 25.0
                   : (node.arcore_anchor_count > 0 ? 6.0 : 1.5));
            Eigen::Matrix2d prior_info = Eigen::Matrix2d::Zero();
            prior_info(0, 0) = anchor_w;
            prior_info(1, 1) = cfg.lock_depth_shift ? 1e4 : (anchor_w * 0.5);
            prior_edge->setInformation(prior_info);
            p2_opt.addEdge(prior_edge);
        }

        size_t surface_edges_added = 0;
        size_t loop_surface_pairs = 0;

        auto add_p2_surface_factors = [&](size_t idx_i, size_t idx_j, bool is_loop, const Eigen::Matrix4f* refined_T_ij = nullptr) {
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
                info(0, 0) = pair_norm * (1.0 / (0.04 * 0.04));
                info(1, 1) = pair_norm * (1.0 / (0.06 * 0.06));

                for (const auto& c : pair_corrs) {
                    const double z_mean = 0.5 * ((1.0 / std::max(kMinInvDepthM, c.d_i)) +
                                                 (1.0 / std::max(kMinInvDepthM, c.d_j)));
                    const double z_factor = kSurfaceDepthWeightRefM / std::max(kSurfaceDepthWeightRefM, z_mean);
                    const Eigen::Matrix2d c_info = info * (z_factor * z_factor);
                    auto* surf_edge = new EdgeMultiViewSurface(c.ray_i, c.d_i, c.ray_j, c.d_j, c.normal_j);
                    surf_edge->setVertex(0, p2_poses[li]);
                    surf_edge->setVertex(1, p2_affines[li]);
                    surf_edge->setVertex(2, p2_poses[lj]);
                    surf_edge->setVertex(3, p2_affines[lj]);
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
                    p2_opt.addEdge(surf_edge);
                    ++surface_edges_added;
                }
                if (is_loop) {
                    ++loop_surface_pairs;
                }
            }
        };

        // Local covisible surface pairs (i -> i+1..i+3)
        for (size_t i = 0; i < total_n; ++i) {
            if (node_to_local[i] < 0) {
                continue;
            }
            const size_t max_j = std::min(total_n, i + 4);
            for (size_t j = i + 1; j < max_j; ++j) {
                if (pair_touches_refined_and_active(i, j) &&
                    ComputeCovisibilityRatio(nodes_[i], nodes_[j]) >= 0.25f) {
                    add_p2_surface_factors(i, j, false);
                }
            }
        }

        // Explicit loop-closure surface pairs
        for (const auto& e : edges_) {
            if (e.is_loop_closure && pair_touches_refined_and_active(e.source_idx, e.target_idx)) {
                add_p2_surface_factors(e.source_idx, e.target_idx, true, &e.T_ij);
            }
        }

        // Up to 4 best non-adjacent covisible partners per node
        for (size_t i = 0; i < total_n; ++i) {
            if (node_to_local[i] < 0 || nodes_[i].icp_cloud.valid_count < 60) {
                continue;
            }
            const Eigen::Vector3f fwd_i = nodes_[i].T_wc.block<3, 1>(0, 2).normalized();
            std::vector<std::pair<float, size_t>> partners;
            for (size_t j = 0; j < i; ++j) {
                if (i < j + 4 || node_to_local[j] < 0 || nodes_[j].icp_cloud.valid_count < 60) {
                    continue;
                }
                if (!pair_touches_refined_and_active(j, i)) {
                    continue;
                }
                const Eigen::Vector3f fwd_j = nodes_[j].T_wc.block<3, 1>(0, 2).normalized();
                if (fwd_i.dot(fwd_j) < 0.50f) {
                    continue;
                }
                const float covis = 0.5f * (
                    ComputeCovisibilityRatio(nodes_[j], nodes_[i]) +
                    ComputeCovisibilityRatio(nodes_[i], nodes_[j]));
                if (covis >= 0.35f) {
                    partners.emplace_back(covis, j);
                }
            }
            std::sort(partners.begin(), partners.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            const size_t n_add = std::min<size_t>(4, partners.size());
            for (size_t p = 0; p < n_add; ++p) {
                add_p2_surface_factors(partners[p].second, i, /*is_loop=*/false);
            }
        }

        double p2_initial_cost = 0.0;
        double p2_final_cost = 0.0;
        int p2_iters = 0;
        bool p2_converged = true;
        float max_scale_corr_pct = 0.0f;
        float min_a_opt = 10.0f;
        float max_a_opt = 0.0f;
        float max_abs_b = 0.0f;

        if (surface_edges_added > 0 || metric_anchor_edges_added > 0) {
            if (!p2_opt.initializeOptimization()) {
                LOGW("%s: Phase 2 affine initializeOptimization failed (active=%zu)", mode_label, active_n);
                return result;
            }
            p2_opt.computeActiveErrors();
            p2_initial_cost = p2_opt.activeRobustChi2();
            p2_iters = std::max(0, p2_opt.optimize(std::max(1, max_iterations)));
            p2_opt.computeActiveErrors();
            p2_final_cost = p2_opt.activeRobustChi2();
            p2_converged = (p2_final_cost <= p2_initial_cost + 1e-6);

            for (size_t k = 0; k < active_n; ++k) {
                const size_t gi = active_indices[k];
                if (node_states[gi] != NodeBaState::kRefined) {
                    continue;
                }
                PoseGraphNode& node = nodes_[gi];
                const float new_a = static_cast<float>(p2_affines[k]->estimate()[0]);
                const float new_b = cfg.lock_depth_shift ? 0.0f : static_cast<float>(p2_affines[k]->estimate()[1]);
                min_a_opt = std::min(min_a_opt, new_a);
                max_a_opt = std::max(max_a_opt, new_a);
                max_abs_b = std::max(max_abs_b, std::abs(new_b));
                max_scale_corr_pct = std::max(max_scale_corr_pct, std::abs(new_a - 1.0f) * 100.0f);
                node.affine_a = new_a;
                node.affine_b = new_b;
            }
        } else {
            min_a_opt = 1.0f;
            max_a_opt = 1.0f;
        }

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
             result.max_pose_correction_m * 1000.0f,
             surface_edges_added, loop_surface_pairs, metric_anchor_edges_added, p2_iters, p2_initial_cost, p2_final_cost,
             min_a_opt, max_a_opt, max_abs_b, result.max_scale_correction_pct,
             cfg.lock_depth_shift ? 1 : 0, result.solve_time_ms);

        return result;
    }

    const bool lock_poses_to_vio =
        (!cfg.allow_unverified_surface_pose_drift && loop_closure_count_ == 0 && !has_refined_edges_);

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
        if (lock_poses_to_vio || is_constant || (num_constant == 0 && !anchored_first_refined)) {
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
                (1.0 / static_cast<double>(node.metric_anchors.size())) * (1.0 / (0.05 * 0.05));
            for (const auto& a : node.metric_anchors) {
                auto* anchor_edge = new EdgeMetricDepthAnchor(1.0 / static_cast<double>(a.z_kf_m));
                anchor_edge->setVertex(0, v_aff);
                anchor_edge->setMeasurement(1.0 / static_cast<double>(a.z_arcore_m));
                Eigen::Matrix<double, 1, 1> info;
                info(0, 0) = anchor_norm * std::max(0.2, static_cast<double>(a.weight));
                anchor_edge->setInformation(info);
                auto* rk = new g2o::RobustKernelHuber();
                rk->setDelta(0.08);
                anchor_edge->setRobustKernel(rk);
                optimizer.addEdge(anchor_edge);
            }
        }

        // Unary metric anchor prior on (a_k, b_k) toward (1, 0)
        auto* prior_edge = new EdgeAffinePrior();
        prior_edge->setVertex(0, v_aff);
        prior_edge->setMeasurement(Eigen::Vector2d(1.0, 0.0));
        const double anchor_w =
            !node.metric_anchors.empty() ? 25.0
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
            info(0, 0) = pair_norm * (1.0 / (0.04 * 0.04));
            info(1, 1) = pair_norm * (1.0 / (0.06 * 0.06));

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
    if (lock_poses_to_vio) {
        // Harmonize affine depth scales across up to 4 best non-adjacent covisible partners
        // per node (poses remain fixed to VIO, so this cannot introduce pose drift).
        for (size_t i = 0; i < total_n; ++i) {
            if (node_to_local[i] < 0 || nodes_[i].icp_cloud.valid_count < 60) {
                continue;
            }
            const Eigen::Vector3f fwd_i = nodes_[i].T_wc.block<3, 1>(0, 2).normalized();
            std::vector<std::pair<float, size_t>> partners;
            for (size_t j = 0; j < i; ++j) {
                if (i < j + 4 || node_to_local[j] < 0 || nodes_[j].icp_cloud.valid_count < 60) {
                    continue;
                }
                if (!pair_touches_refined_and_active(j, i)) {
                    continue;
                }
                const Eigen::Vector3f fwd_j = nodes_[j].T_wc.block<3, 1>(0, 2).normalized();
                if (fwd_i.dot(fwd_j) < 0.50f) {
                    continue;
                }
                const float covis = 0.5f * (
                    ComputeCovisibilityRatio(nodes_[j], nodes_[i]) +
                    ComputeCovisibilityRatio(nodes_[i], nodes_[j]));
                if (covis >= 0.35f) {
                    partners.emplace_back(covis, j);
                }
            }
            std::sort(partners.begin(), partners.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            const size_t n_add = std::min<size_t>(4, partners.size());
            for (size_t p = 0; p < n_add; ++p) {
                add_surface_factors(partners[p].second, i, /*is_loop=*/false);
            }
        }
    } else if (!has_refined_edges_) {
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
    if (!lock_poses_to_vio && surface_edges_added > 0) {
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


}  // namespace pocketscan

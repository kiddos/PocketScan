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
    loop_closure_count_ = 0;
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
        // 3D geometric observability exists (>= 3 well-constrained DOFs) and ICP clearly
        // cuts error (prevents noisy monocular depth on planar scenes from corrupting VIO).
        if (nodes_[prev_idx].icp_cloud.valid_count >= 60 &&
            nodes_[curr_idx].icp_cloud.valid_count >= 60 &&
            odom_edge.covisibility_ratio >= 0.25f) {
            const IcpRefinementResult icp = RefineRelativePoseProjectiveIcp(
                nodes_[prev_idx].icp_cloud,
                nodes_[curr_idx].icp_cloud,
                prior_T_ij,
                0.05f,
                0.05f,
                0.05f,
                6);
            if (icp.converged &&
                icp.inlier_count >= 100 &&
                icp.well_constrained_dofs >= 3 &&
                icp.rmse_m < 0.005f &&
                icp.same_gate_rmse_ratio < 0.70f &&
                icp.delta_translation_m <= 0.020f &&
                icp.delta_rotation_deg <= 2.5f) {
                odom_edge.T_ij = icp.T_ij;
                odom_edge.weight = 1.5f;
                has_refined_edges_ = true;
            }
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
                const IcpRefinementResult loop_icp = RefineRelativePoseProjectiveIcp(
                    nodes_[best_cand_idx].icp_cloud,
                    nodes_[curr_idx].icp_cloud,
                    T_ij_prior,
                    std::max(0.10f, max_loop_translation_m_),
                    0.015f,
                    0.015f,
                    10);
                // Accept loop closure ICP only when it achieves an honest apples-to-apples
                // error reduction (>= 25% drop at the same correspondence gate), preventing
                // monocular depth noise from introducing spurious drift on accurate poses.
                const bool clear_error_reduction =
                    (loop_icp.same_gate_rmse_ratio < 0.75f);
                if (loop_icp.converged &&
                    loop_icp.inlier_count >= 60 &&
                    loop_icp.well_constrained_dofs >= 2 &&
                    loop_icp.rmse_m <= 0.015f &&
                    clear_error_reduction &&
                    loop_icp.delta_translation_m <= std::min(max_loop_translation_m_, 0.05f) &&
                    loop_icp.delta_rotation_deg <= std::min(max_loop_angle_deg_, 8.0f)) {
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
    size_t arcore_anchor_count) {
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

    OrganizedSurfaceCloud cloud = BuildOrganizedSurfaceCloud(keyframe);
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
    return OptimizeRangeG2o(0, nodes_.size(), max_iterations, "GlobalBA");
}

void PoseGraphOptimizer::SetBaConfig(const BaConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    ba_config_ = config;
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

PoseGraphOptimizationResult PoseGraphOptimizer::OptimizeSlidingWindow(
    size_t window_size,
    int max_iterations) {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t n = nodes_.size();
    const size_t start_idx = (n > window_size) ? (n - window_size) : 0;
    return OptimizeRangeG2o(start_idx, n, max_iterations, "SlidingWindowBA");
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

PoseGraphOptimizationResult PoseGraphOptimizer::OptimizeRangeG2o(
    size_t start_idx,
    size_t end_idx,
    int max_iterations,
    const char* mode_label) {
    const auto t_start = std::chrono::steady_clock::now();

    PoseGraphOptimizationResult result;
    const size_t window_n = (end_idx > start_idx) ? (end_idx - start_idx) : 0;
    result.num_nodes = window_n;
    result.num_loop_closures = loop_closure_count_;

    const BaConfig cfg = ba_config_;
    if (!cfg.enabled || window_n < 2) {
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

    std::vector<g2o::VertexSE3Expmap*> pose_vertices(window_n, nullptr);
    std::vector<VertexAffineInvDepth*> affine_vertices(window_n, nullptr);

    // 1. Add 6-DOF pose (T_cw) and 2-DOF affine inverse-depth (a, b) vertices
    for (size_t k = 0; k < window_n; ++k) {
        const PoseGraphNode& node = nodes_[start_idx + k];

        auto* v_pose = new g2o::VertexSE3Expmap();
        v_pose->setId(static_cast<int>(2 * k));
        v_pose->setEstimate(Matrix4fToSe3Quat(node.T_wc).inverse());
        if (k == 0) {
            v_pose->setFixed(true);
        }
        optimizer.addVertex(v_pose);
        pose_vertices[k] = v_pose;

        auto* v_aff = new VertexAffineInvDepth(min_a_bound, max_a_bound, cfg.lock_depth_shift);
        v_aff->setId(static_cast<int>(2 * k + 1));
        const double init_a = std::clamp(static_cast<double>(node.affine_a), min_a_bound, max_a_bound);
        const double init_b = cfg.lock_depth_shift ? 0.0 : static_cast<double>(node.affine_b);
        v_aff->setEstimate(Eigen::Vector2d(init_a, init_b));
        if (start_idx == 0 && k == 0 && node.arcore_anchor_count >= 12) {
            v_aff->setFixed(true);
        }
        optimizer.addVertex(v_aff);
        affine_vertices[k] = v_aff;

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

    // 2. Add sequential VIO odometry & loop-closure SE(3) constraints within [start_idx, end_idx)
    for (const auto& e : edges_) {
        if (e.source_idx < start_idx || e.source_idx >= end_idx ||
            e.target_idx < start_idx || e.target_idx >= end_idx) {
            continue;
        }
        const size_t li = e.source_idx - start_idx;
        const size_t lj = e.target_idx - start_idx;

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

        const size_t li = idx_i - start_idx;
        const size_t lj = idx_j - start_idx;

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
            const double pair_norm = surface_scale / static_cast<double>(pair_corrs.size());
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

    // 3. Local sliding-window covisible surface pairs (i -> i+1..i+3)
    for (size_t i = start_idx; i < end_idx; ++i) {
        const size_t max_j = std::min(end_idx, i + 4);
        for (size_t j = i + 1; j < max_j; ++j) {
            if (ComputeCovisibilityRatio(nodes_[i], nodes_[j]) >= 0.25f) {
                add_surface_factors(i, j, false);
            }
        }
    }

    // Loop-closure surface pairs within [start_idx, end_idx)
    std::vector<bool> has_explicit_loop_target(end_idx, false);
    for (const auto& e : edges_) {
        if (e.is_loop_closure &&
            e.source_idx >= start_idx && e.source_idx < end_idx &&
            e.target_idx >= start_idx && e.target_idx < end_idx) {
            add_surface_factors(e.source_idx, e.target_idx, true, &e.T_ij);
            has_explicit_loop_target[e.target_idx] = true;
        }
    }

    // Long-baseline covisible loop surface pairs for 360-deg ARCore-anchored large-object scans
    if (!has_refined_edges_) {
        const float cos_max_loop_angle =
            std::cos(kLoopSurfaceMaxAngleDeg * static_cast<float>(kPiD) / 180.0f);
        for (size_t i = start_idx + min_loop_separation_; i < end_idx; ++i) {
            if (has_explicit_loop_target[i] || nodes_[i].arcore_anchor_count < kLoopSurfaceMinAnchors) {
                continue;
            }
            const Eigen::Vector3f fwd_i = nodes_[i].T_wc.block<3, 1>(0, 2).normalized();
            size_t best_j = i;
            float best_covis = 0.0f;
            for (size_t j = start_idx; j + min_loop_separation_ <= i; ++j) {
                if (nodes_[j].arcore_anchor_count < kLoopSurfaceMinAnchors) {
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

    // Soft per-node ARCore VIO pose prior when surface edges are present (~5 cm / ~5.7 deg std)
    if (surface_edges_added > 0) {
        Eigen::Matrix<double, 6, 6> prior_pose_info = Eigen::Matrix<double, 6, 6>::Zero();
        prior_pose_info.block<3, 3>(0, 0) = (100.0 * vio_scale) * Eigen::Matrix3d::Identity();
        prior_pose_info.block<3, 3>(3, 3) = (400.0 * vio_scale) * Eigen::Matrix3d::Identity();
        for (size_t k = 1; k < window_n; ++k) {
            auto* p_prior = new EdgePosePrior();
            p_prior->setVertex(0, pose_vertices[k]);
            p_prior->setMeasurement(Matrix4fToSe3Quat(nodes_[start_idx + k].T_wc_initial).inverse());
            p_prior->setInformation(prior_pose_info);
            optimizer.addEdge(p_prior);
        }
    }

    result.num_edges = pose_edges_added + surface_edges_added;

    if (!optimizer.initializeOptimization()) {
        LOGW("%s: g2o initializeOptimization failed (nodes=%zu)", mode_label, window_n);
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
    for (size_t k = 0; k < window_n; ++k) {
        PoseGraphNode& node = nodes_[start_idx + k];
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

    LOGI("%s: nodes=%zu, se3_edges=%zu, surf_edges=%zu (loop_pairs=%zu), iters=%d, "
         "chi2=%.3f->%.3f, max_pose_corr=%.1fmm, a=[%.3f, %.3f], max_|b|=%.3f, "
         "max_scale_corr=%.1f%%, lock_b=%d, time=%.1fms",
         mode_label, window_n, pose_edges_added, surface_edges_added, loop_surface_pairs,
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

OrganizedSurfaceCloud PoseGraphOptimizer::BuildOrganizedSurfaceCloud(
    const MetricKeyframe& keyframe,
    int max_dim) {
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

    return cloud;
}

namespace {

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;

void AccumulatePointToPlaneSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_ij,
    int step,
    float max_dist_m,
    double huber_delta_m,
    Matrix6d& out_H,
    Vector6d& out_b,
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
    const double max_plane_err = static_cast<double>(max_dist_m) * 0.85;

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

            const Eigen::Vector3d p = R_ij * pj_f.cast<double>() + t_ij;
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
            if (n.dot(m) < 0.65) {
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

            Vector6d J;
            J.head<3>() = m;
            J.tail<3>() = p.cross(m);

            out_H += w * (J * J.transpose());
            out_b -= (w * r) * J;
            ++out_inliers;
            out_sum_sq_err += r * r;
            out_sum_sq_range += p.squaredNorm();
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
    IcpRefinementResult result;
    const Eigen::Matrix4f clean_prior = OrthonormalizePose(T_ij_prior);
    result.T_ij = clean_prior;

    if (target_i.valid_count < 60 || source_j.valid_count < 60 ||
        target_i.intrinsics.width <= 0 || target_i.intrinsics.height <= 0 ||
        source_j.intrinsics.width <= 0 || source_j.intrinsics.height <= 0) {
        return result;
    }

    Eigen::Matrix4d T_ij = clean_prior.cast<double>();
    const Eigen::Matrix4d T_prior_inv = T_ij.inverse();

    Matrix6d H;
    Vector6d b;
    int inliers = 0;
    double sum_sq = 0.0;
    double sum_sq_range = 0.0;

    // Evaluate baseline prior RMSE at both coarse and fine gates before iterations
    const float fine_gate = std::min(max_correspondence_dist_m, 0.045f);
    AccumulatePointToPlaneSystem(
        target_i, source_j, T_ij, 1, max_correspondence_dist_m, 0.01,
        H, b, inliers, sum_sq, sum_sq_range);
    if (inliers < 35) {
        return result;
    }
    const int initial_inliers_coarse = inliers;
    const double initial_rmse_coarse = std::sqrt(sum_sq / static_cast<double>(inliers));

    int initial_inliers_fine = initial_inliers_coarse;
    double initial_rmse_fine = initial_rmse_coarse;
    if (max_correspondence_dist_m > fine_gate + 1e-4f) {
        Matrix6d H_f;
        Vector6d b_f;
        double sum_sq_f = 0.0;
        double range_f = 0.0;
        AccumulatePointToPlaneSystem(
            target_i, source_j, T_ij, 1, fine_gate, 0.01,
            H_f, b_f, initial_inliers_fine, sum_sq_f, range_f);
        if (initial_inliers_fine >= 35) {
            initial_rmse_fine = std::sqrt(sum_sq_f / static_cast<double>(initial_inliers_fine));
        }
    }
    const bool compare_at_fine_gate = (initial_inliers_fine >= 60);
    result.initial_rmse_m = static_cast<float>(
        compare_at_fine_gate ? initial_rmse_fine : initial_rmse_coarse);

    // Degeneracy-aware eigen-regularization threshold (dimensionless normalized Hessian)
    constexpr double kLambdaDegenerate = 0.04;
    constexpr double kDegeneratePriorWeight = 6.0;

    auto compute_eigen_observability = [&](const Matrix6d& H_raw,
                                           int n_inliers,
                                           double range_sq_sum,
                                           double& out_L,
                                           Matrix6d& out_H_s,
                                           Matrix6d& out_P_degen) -> int {
        out_L = std::clamp(
            std::sqrt(range_sq_sum / static_cast<double>(std::max(1, n_inliers))),
            0.2,
            2.0);
        Vector6d d_inv;
        d_inv << 1.0, 1.0, 1.0, 1.0 / out_L, 1.0 / out_L, 1.0 / out_L;
        const double inv_n = 1.0 / static_cast<double>(std::max(1, n_inliers));
        out_H_s = inv_n * (d_inv.asDiagonal() * H_raw * d_inv.asDiagonal());
        out_H_s = 0.5 * (out_H_s + out_H_s.transpose());

        Eigen::SelfAdjointEigenSolver<Matrix6d> eig(out_H_s);
        out_P_degen.setZero();
        int well_constrained = 0;
        if (eig.info() != Eigen::Success) {
            out_P_degen = kDegeneratePriorWeight * Matrix6d::Identity();
            return 0;
        }
        const Vector6d evals = eig.eigenvalues();
        const Matrix6d evecs = eig.eigenvectors();
        for (int k = 0; k < 6; ++k) {
            const double lam = std::max(0.0, evals(k));
            if (lam >= kLambdaDegenerate) {
                ++well_constrained;
            } else {
                const double obs = lam / kLambdaDegenerate;
                const double w_d = kDegeneratePriorWeight * (1.0 - obs) * (1.0 - obs);
                out_P_degen += w_d * (evecs.col(k) * evecs.col(k).transpose());
            }
        }
        return well_constrained;
    };

    for (int iter = 0; iter < max_iterations; ++iter) {
        const bool is_coarse = (iter < 3 && max_iterations >= 5);
        const int step = is_coarse ? 2 : 1;
        const float dist_gate = is_coarse
            ? max_correspondence_dist_m
            : std::min(max_correspondence_dist_m, 0.045f);

        AccumulatePointToPlaneSystem(
            target_i, source_j, T_ij, step, dist_gate, 0.01,
            H, b, inliers, sum_sq, sum_sq_range);
        if (inliers < 35) {
            return result;
        }

        double L = 0.5;
        Matrix6d H_s;
        Matrix6d P_degen;
        compute_eigen_observability(H, inliers, sum_sq_range, L, H_s, P_degen);

        Vector6d d_fwd;
        d_fwd << 1.0, 1.0, 1.0, L, L, L;
        Vector6d d_inv;
        d_inv << 1.0, 1.0, 1.0, 1.0 / L, 1.0 / L, 1.0 / L;

        const Vector6d b_s = (1.0 / static_cast<double>(inliers)) * (d_inv.asDiagonal() * b);
        const Vector6d xi_err_s = d_fwd.asDiagonal() * LogSe3(T_ij * T_prior_inv);

        // Combine base VIO prior regularization with eigen-projected degeneracy lock
        // so unobservable planar-sliding or symmetry modes stay anchored to VIO prior.
        Matrix6d P_total = P_degen;
        const double wt = static_cast<double>(prior_translation_reg);
        const double wr_scaled = static_cast<double>(prior_rotation_reg) / (L * L);
        for (int k = 0; k < 3; ++k) {
            P_total(k, k) += wt;
            P_total(k + 3, k + 3) += wr_scaled;
        }

        Matrix6d H_total_s = H_s + P_total + 1e-4 * Matrix6d::Identity();
        const Vector6d b_total_s = b_s - P_total * xi_err_s;

        const Vector6d delta_xi_s = H_total_s.ldlt().solve(b_total_s);
        if (!delta_xi_s.allFinite()) {
            return result;
        }
        const Vector6d delta_xi = d_inv.asDiagonal() * delta_xi_s;

        // Cap per-iteration step size to stay inside local linearization basin
        if (delta_xi.head<3>().norm() > 0.08 || delta_xi.tail<3>().norm() > 0.25) {
            return result;
        }

        T_ij = ExpSe3(delta_xi) * T_ij;
        if (delta_xi.norm() < 1e-5) {
            break;
        }
    }

    AccumulatePointToPlaneSystem(
        target_i, source_j, T_ij, 1, fine_gate, 0.01,
        H, b, inliers, sum_sq, sum_sq_range);
    if (inliers < 40) {
        return result;
    }

    const double final_rmse = std::sqrt(sum_sq / static_cast<double>(inliers));
    if (!std::isfinite(final_rmse) || final_rmse > 0.030) {
        return result;
    }

    double L_final = 0.5;
    Matrix6d H_s_final;
    Matrix6d P_degen_final;
    const int well_constrained_dofs =
        compute_eigen_observability(H, inliers, sum_sq_range, L_final, H_s_final, P_degen_final);

    // Apples-to-apples verification at the exact same gate as initial_rmse so ICP
    // cannot fake lower RMSE by discarding correspondences via a narrower gate.
    double same_gate_ratio = (initial_rmse_fine > 1e-6) ? (final_rmse / initial_rmse_fine) : 1.0;
    if (max_correspondence_dist_m > fine_gate + 1e-4f) {
        Matrix6d H_same;
        Vector6d b_same;
        int inliers_same = 0;
        double sum_sq_same = 0.0;
        double sum_sq_range_same = 0.0;
        AccumulatePointToPlaneSystem(
            target_i, source_j, T_ij, 1, max_correspondence_dist_m, 0.01,
            H_same, b_same, inliers_same, sum_sq_same, sum_sq_range_same);
        if (inliers_same < static_cast<int>(0.70 * initial_inliers_coarse)) {
            return result;
        }
        const double rmse_same = std::sqrt(sum_sq_same / static_cast<double>(std::max(1, inliers_same)));
        if (!std::isfinite(rmse_same) || rmse_same > initial_rmse_coarse * 1.02) {
            return result;
        }
        if (compare_at_fine_gate) {
            // Require genuine improvement at BOTH fine gate and coarse gate
            const double coarse_ratio =
                (initial_rmse_coarse > 1e-6) ? (rmse_same / initial_rmse_coarse) : 1.0;
            same_gate_ratio = std::max(same_gate_ratio, coarse_ratio);
            if (inliers < static_cast<int>(0.80 * initial_inliers_fine)) {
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
    result.well_constrained_dofs = well_constrained_dofs;
    result.rmse_m = static_cast<float>(final_rmse);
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

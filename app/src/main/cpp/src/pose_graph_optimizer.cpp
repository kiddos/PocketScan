#include "pose_graph_optimizer.h"

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <unordered_map>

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

}  // namespace

void PoseGraphOptimizer::Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    nodes_.clear();
    edges_.clear();
    loop_closure_count_ = 0;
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
            if (p_c.z() < 0.10f || p_c.z() > 2.50f) {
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
    node.world_landmarks = world_landmarks;
    nodes_.push_back(node);

    // 1. Add sequential odometry edge (k-1 -> k)
    if (curr_idx > 0) {
        const size_t prev_idx = curr_idx - 1;
        PoseGraphEdge odom_edge;
        odom_edge.source_idx = prev_idx;
        odom_edge.target_idx = curr_idx;
        odom_edge.T_ij = nodes_[prev_idx].T_wc.inverse() * clean_T_wc;
        odom_edge.weight = 1.0f;
        odom_edge.covisibility_ratio = ComputeCovisibilityRatio(nodes_[prev_idx], nodes_[curr_idx]);
        odom_edge.is_loop_closure = false;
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
                (covis > best_covis || ( std::abs(covis - best_covis) < 0.05f && dist < best_dist))) {
                best_covis = covis;
                best_dist = dist;
                best_cand_idx = j;
            }
        }

        if (best_cand_idx < curr_idx) {
            PoseGraphEdge loop_edge;
            loop_edge.source_idx = best_cand_idx;
            loop_edge.target_idx = curr_idx;
            loop_edge.T_ij = nodes_[best_cand_idx].T_wc.inverse() * clean_T_wc;
            loop_edge.weight = 3.0f;
            loop_edge.covisibility_ratio = best_covis;
            loop_edge.is_loop_closure = true;
            edges_.push_back(loop_edge);
            ++loop_closure_count_;
        }
    }

    return curr_idx;
}

size_t PoseGraphOptimizer::AddMetricKeyframe(
    const MetricKeyframe& keyframe,
    const std::vector<Eigen::Vector4f>& world_pts_4d,
    float depth_scale,
    float depth_shift) {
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
                if (z >= 0.10f && z <= 1.50f) {
                    const Eigen::Vector3f p_c(
                        (static_cast<float>(u) - keyframe.depth_intrinsics.cx) * z / keyframe.depth_intrinsics.fx,
                        (static_cast<float>(v) - keyframe.depth_intrinsics.cy) * z / keyframe.depth_intrinsics.fy,
                        z);
                    landmarks.push_back(R_wc * p_c + t_wc);
                }
            }
        }
    }

    return AddKeyframe(
        keyframe.frame_id,
        keyframe.timestamp_ns,
        keyframe.T_wc,
        keyframe.depth_intrinsics,
        landmarks,
        depth_scale,
        depth_shift);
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

    PoseGraphOptimizationResult result;
    result.num_nodes = nodes_.size();
    result.num_edges = edges_.size();
    result.num_loop_closures = loop_closure_count_;

    if (nodes_.size() < 2 || edges_.empty()) {
        result.converged = true;
        return result;
    }

    const size_t n = nodes_.size();
    std::vector<Eigen::Vector3d> p(n);
    std::vector<Eigen::Matrix3d> R(n);
    for (size_t i = 0; i < n; ++i) {
        p[i] = nodes_[i].T_wc.block<3, 1>(0, 3).cast<double>();
        R[i] = nodes_[i].T_wc.block<3, 3>(0, 0).cast<double>();
    }

    auto compute_cost = [&](const std::vector<Eigen::Vector3d>& pos,
                            const std::vector<Eigen::Matrix3d>& rot) {
        double total = 0.0;
        for (const auto& e : edges_) {
            const Eigen::Matrix3d R_ij = e.T_ij.block<3, 3>(0, 0).cast<double>();
            const Eigen::Vector3d t_ij = e.T_ij.block<3, 1>(0, 3).cast<double>();
            const double w = static_cast<double>(e.weight);

            // Translation error in world frame: (p_j - p_i) - R_i * t_ij
            const Eigen::Vector3d e_t = (pos[e.target_idx] - pos[e.source_idx]) - rot[e.source_idx] * t_ij;
            // Rotation error in SO(3): log(R_ij^T * R_i^T * R_j)
            Eigen::Matrix4d dT = Eigen::Matrix4d::Identity();
            dT.block<3, 3>(0, 0) = R_ij.transpose() * rot[e.source_idx].transpose() * rot[e.target_idx];
            const Eigen::Vector3d e_r = LogSe3(dT).tail<3>();

            total += w * (e_t.squaredNorm() + 0.5 * e_r.squaredNorm());
        }
        return total;
    };

    result.initial_cost = compute_cost(p, R);
    double current_cost = result.initial_cost;
    double lambda = 1e-3;

    // 1. Optimize rotations on SO(3) and positions in R^3 via damped Gauss-Newton
    // Node 0 is anchored fixed (6*(n-1) free variables)
    const int free_nodes = static_cast<int>(n) - 1;
    const int dim = 3 * free_nodes;

    for (int iter = 0; iter < max_iterations; ++iter) {
        result.iterations_run = iter + 1;

        // Step A: Rotation update in so(3) tangent space (delta_omega_i for i = 1..n-1)
        Eigen::MatrixXd H_rot = Eigen::MatrixXd::Zero(dim, dim);
        Eigen::VectorXd b_rot = Eigen::VectorXd::Zero(dim);

        for (const auto& e : edges_) {
            const int i = static_cast<int>(e.source_idx);
            const int j = static_cast<int>(e.target_idx);
            const double w = static_cast<double>(e.weight);

            const Eigen::Matrix3d R_ij = e.T_ij.block<3, 3>(0, 0).cast<double>();
            Eigen::Matrix4d dT = Eigen::Matrix4d::Identity();
            dT.block<3, 3>(0, 0) = R_ij.transpose() * R[e.source_idx].transpose() * R[e.target_idx];
            // Residual r_rot = log((R_i * R_ij)^T * R_j) in target local frame
            // Express residual in world frame: e_r_w = R_j * e_r
            const Eigen::Vector3d e_r_w = R[e.target_idx] * LogSe3(dT).tail<3>();

            // Jacobian wrt world-frame right perturbation: d(e_r_w)/d(phi_j) ≈ +I, d(e_r_w)/d(phi_i) ≈ -I
            if (i > 0) {
                const int idx_i = 3 * (i - 1);
                H_rot.block<3, 3>(idx_i, idx_i) += w * Eigen::Matrix3d::Identity();
                b_rot.segment<3>(idx_i) += w * e_r_w;
            }
            if (j > 0) {
                const int idx_j = 3 * (j - 1);
                H_rot.block<3, 3>(idx_j, idx_j) += w * Eigen::Matrix3d::Identity();
                b_rot.segment<3>(idx_j) -= w * e_r_w;
            }
            if (i > 0 && j > 0) {
                const int idx_i = 3 * (i - 1);
                const int idx_j = 3 * (j - 1);
                H_rot.block<3, 3>(idx_i, idx_j) -= w * Eigen::Matrix3d::Identity();
                H_rot.block<3, 3>(idx_j, idx_i) -= w * Eigen::Matrix3d::Identity();
            }
        }

        for (int d = 0; d < dim; ++d) {
            H_rot(d, d) += lambda;
        }
        const Eigen::VectorXd delta_rot = H_rot.ldlt().solve(b_rot);

        std::vector<Eigen::Matrix3d> R_cand = R;
        for (size_t k = 1; k < n; ++k) {
            Eigen::Matrix<double, 6, 1> xi = Eigen::Matrix<double, 6, 1>::Zero();
            xi.tail<3>() = delta_rot.segment<3>(3 * static_cast<int>(k - 1));
            R_cand[k] = ExpSe3(xi).block<3, 3>(0, 0) * R[k];
        }

        // Step B: Solve linear least-squares for positions p_1..p_{n-1} given updated R_cand
        Eigen::MatrixXd H_pos = Eigen::MatrixXd::Zero(dim, dim);
        Eigen::VectorXd b_pos = Eigen::VectorXd::Zero(dim);

        for (const auto& e : edges_) {
            const int i = static_cast<int>(e.source_idx);
            const int j = static_cast<int>(e.target_idx);
            const double w = static_cast<double>(e.weight);
            const Eigen::Vector3d t_ij = e.T_ij.block<3, 1>(0, 3).cast<double>();
            const Eigen::Vector3d d_ij_w = R_cand[e.source_idx] * t_ij;
            // Residual: e_t = (p_j - p_i) - d_ij_w
            const Eigen::Vector3d r_t = (p[e.target_idx] - p[e.source_idx]) - d_ij_w;

            if (i > 0) {
                const int idx_i = 3 * (i - 1);
                H_pos.block<3, 3>(idx_i, idx_i) += w * Eigen::Matrix3d::Identity();
                b_pos.segment<3>(idx_i) += w * r_t;
            }
            if (j > 0) {
                const int idx_j = 3 * (j - 1);
                H_pos.block<3, 3>(idx_j, idx_j) += w * Eigen::Matrix3d::Identity();
                b_pos.segment<3>(idx_j) -= w * r_t;
            }
            if (i > 0 && j > 0) {
                const int idx_i = 3 * (i - 1);
                const int idx_j = 3 * (j - 1);
                H_pos.block<3, 3>(idx_i, idx_j) -= w * Eigen::Matrix3d::Identity();
                H_pos.block<3, 3>(idx_j, idx_i) -= w * Eigen::Matrix3d::Identity();
            }
        }

        for (int d = 0; d < dim; ++d) {
            H_pos(d, d) += 1e-6;
        }
        const Eigen::VectorXd delta_pos = H_pos.ldlt().solve(b_pos);

        std::vector<Eigen::Vector3d> p_cand = p;
        for (size_t k = 1; k < n; ++k) {
            p_cand[k] += delta_pos.segment<3>(3 * static_cast<int>(k - 1));
        }

        const double cand_cost = compute_cost(p_cand, R_cand);
        if (cand_cost <= current_cost + 1e-12) {
            p = std::move(p_cand);
            R = std::move(R_cand);
            const double step_norm = std::sqrt(delta_rot.squaredNorm() + delta_pos.squaredNorm());
            current_cost = cand_cost;
            lambda = std::max(1e-6, lambda * 0.5);
            if (step_norm < 1e-6) {
                result.converged = true;
                break;
            }
        } else {
            lambda *= 4.0;
        }
    }

    // 2. Smooth depth scale/shift across covisible edges (Laplacian regularization)
    if (loop_closure_count_ > 0) {
        std::vector<float> next_scales(n);
        std::vector<float> next_shifts(n);
        for (size_t i = 0; i < n; ++i) {
            next_scales[i] = nodes_[i].depth_scale;
            next_shifts[i] = nodes_[i].depth_shift;
        }
        for (const auto& e : edges_) {
            if (e.covisibility_ratio > 0.2f) {
                const float alpha = 0.15f * e.covisibility_ratio;
                const float avg_s = 0.5f * (nodes_[e.source_idx].depth_scale + nodes_[e.target_idx].depth_scale);
                const float avg_t = 0.5f * (nodes_[e.source_idx].depth_shift + nodes_[e.target_idx].depth_shift);
                if (e.source_idx > 0) {
                    next_scales[e.source_idx] = (1.0f - alpha) * next_scales[e.source_idx] + alpha * avg_s;
                    next_shifts[e.source_idx] = (1.0f - alpha) * next_shifts[e.source_idx] + alpha * avg_t;
                }
                if (e.target_idx > 0) {
                    next_scales[e.target_idx] = (1.0f - alpha) * next_scales[e.target_idx] + alpha * avg_s;
                    next_shifts[e.target_idx] = (1.0f - alpha) * next_shifts[e.target_idx] + alpha * avg_t;
                }
            }
        }
        for (size_t i = 1; i < n; ++i) {
            nodes_[i].depth_scale = next_scales[i];
            nodes_[i].depth_shift = next_shifts[i];
        }
    }

    float max_correction = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        Eigen::Matrix4f updated = Eigen::Matrix4f::Identity();
        updated.block<3, 3>(0, 0) = R[i].cast<float>();
        updated.block<3, 1>(0, 3) = p[i].cast<float>();
        updated = OrthonormalizePose(updated);

        const float corr =
            (updated.block<3, 1>(0, 3) - nodes_[i].T_wc_initial.block<3, 1>(0, 3)).norm();
        max_correction = std::max(max_correction, corr);
        nodes_[i].T_wc = updated;
    }

    result.final_cost = current_cost;
    result.max_pose_correction_m = max_correction;
    if (!result.converged) {
        result.converged = (result.final_cost <= result.initial_cost + 1e-9);
    }
    return result;
}

size_t PoseGraphOptimizer::ApplyOptimizedPosesToKeyframes(
    std::vector<MetricKeyframe>& keyframes) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::unordered_map<uint64_t, Eigen::Matrix4f> pose_map;
    pose_map.reserve(nodes_.size());
    for (const auto& node : nodes_) {
        pose_map[node.frame_id] = node.T_wc;
    }

    size_t updated_count = 0;
    for (auto& kf : keyframes) {
        auto it = pose_map.find(kf.frame_id);
        if (it != pose_map.end()) {
            kf.T_wc = it->second;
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

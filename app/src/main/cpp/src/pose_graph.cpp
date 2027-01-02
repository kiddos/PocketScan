#include "pose_graph.h"

#include <algorithm>
#include <cmath>

#include "absl/container/flat_hash_map.h"
#include "se3_math.h"

namespace pocketscan {

namespace {

constexpr float kMinMaxDepthFloorM = 0.15f;
constexpr float kMinValidDepthFloorM = 0.02f;
constexpr float kDepthRangeMinSpanM = 0.05f;
constexpr float kDefaultRecoveredDepthMarginM = 0.50f;
constexpr float kProxyLookatDepthM = 0.55f;
constexpr float kMaxProxyLookatDistM = 0.50f;
constexpr float kPoseDeltaTransEpsM = 1e-4f;
constexpr float kPoseDeltaTraceEps = 2.9999f;
constexpr float kMinLandmarkConfidence = 0.4f;
constexpr float kMinAnchorConfidence = 0.2f;
constexpr int kMinLandmarkStride = 8;
constexpr int kLandmarkGridDivisions = 16;
constexpr size_t kMaxMetricAnchorsPerNode = 150;
constexpr int kIcpCloudMaxDim = 80;
constexpr float kMinAlignmentConfidence = 0.05f;
constexpr float kMinLoopEdgeWeight = 0.1f;
constexpr float kAffineChangeEps = 1e-4f;

}  // namespace

void PoseGraph::Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    nodes_.clear();
    edges_.clear();
    loop_closure_count_ = 0;
    has_refined_edges_ = false;
}

void PoseGraph::SetDepthRangeM(
    float min_valid_depth_m,
    float max_valid_depth_m,
    float max_recovered_depth_m) {
    const float max_valid = std::max(kMinMaxDepthFloorM, max_valid_depth_m);
    const float min_valid = std::clamp(min_valid_depth_m, kMinValidDepthFloorM, max_valid - kDepthRangeMinSpanM);
    const float max_rec =
        (max_recovered_depth_m > max_valid) ? max_recovered_depth_m : (max_valid + kDefaultRecoveredDepthMarginM);
    std::lock_guard<std::mutex> lock(mutex_);
    min_valid_depth_m_ = min_valid;
    max_valid_depth_m_ = max_valid;
    max_recovered_depth_m_ = max_rec;
}

float PoseGraph::GetMinValidDepthM() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return min_valid_depth_m_;
}

float PoseGraph::GetMaxValidDepthM() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_valid_depth_m_;
}

float PoseGraph::GetMaxRecoveredDepthM() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_recovered_depth_m_;
}

float PoseGraph::ComputeCovisibilityRatio(
    const PoseGraphNode& node_a,
    const PoseGraphNode& node_b,
    float min_valid_depth_m,
    float max_valid_depth_m) {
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
            if (p_c.z() < min_valid_depth_m || p_c.z() > max_valid_depth_m) {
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

    // 2. Fallback frustum overlap estimate based on optical center proxy
    const Eigen::Vector3f center_a =
        node_a.T_wc.block<3, 3>(0, 0) * Eigen::Vector3f(0.0f, 0.0f, kProxyLookatDepthM) +
        node_a.T_wc.block<3, 1>(0, 3);
    const Eigen::Vector3f center_b =
        node_b.T_wc.block<3, 3>(0, 0) * Eigen::Vector3f(0.0f, 0.0f, kProxyLookatDepthM) +
        node_b.T_wc.block<3, 1>(0, 3);

    const float lookat_dist = (center_a - center_b).norm();
    const Eigen::Vector3f fwd_a = node_a.T_wc.block<3, 1>(0, 2).normalized();
    const Eigen::Vector3f fwd_b = node_b.T_wc.block<3, 1>(0, 2).normalized();
    const float cos_angle = std::clamp(fwd_a.dot(fwd_b), -1.0f, 1.0f);
    if (cos_angle <= 0.0f || lookat_dist > kMaxProxyLookatDistM) {
        return 0.0f;
    }
    return std::clamp(cos_angle * (1.0f - lookat_dist / kMaxProxyLookatDistM), 0.0f, 1.0f);
}

size_t PoseGraph::AddKeyframe(
    uint64_t frame_id,
    int64_t timestamp_ns,
    const Eigen::Matrix4f& T_wc,
    const Intrinsics& intrinsics,
    const std::vector<Eigen::Vector3f>& world_landmarks,
    float depth_scale,
    float depth_shift) {
    return AddKeyframeImpl(
        frame_id, timestamp_ns, T_wc, intrinsics, world_landmarks,
        depth_scale, depth_shift, 0, 1.0f, nullptr, nullptr);
}

size_t PoseGraph::AddKeyframeImpl(
    uint64_t frame_id,
    int64_t timestamp_ns,
    const Eigen::Matrix4f& T_wc,
    const Intrinsics& intrinsics,
    const std::vector<Eigen::Vector3f>& world_landmarks,
    float depth_scale,
    float depth_shift,
    size_t arcore_anchor_count,
    float alignment_confidence,
    std::vector<MetricDepthAnchor>* metric_anchors,
    OrganizedSurfaceCloud* surface_cloud) {
    OrganizedSurfaceCloud moved_cloud;
    if (surface_cloud != nullptr) {
        moved_cloud = std::move(*surface_cloud);
    }
    std::vector<MetricDepthAnchor> moved_anchors;
    if (metric_anchors != nullptr) {
        moved_anchors = std::move(*metric_anchors);
    }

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
    node.alignment_confidence = alignment_confidence;
    node.arcore_anchor_count = arcore_anchor_count;
    node.metric_anchors = std::move(moved_anchors);
    node.world_landmarks = world_landmarks;
    node.icp_cloud = std::move(moved_cloud);

    // Propagate prior pose-graph optimization smoothly using consecutive raw VIO
    // odometry so SlidingWindowBA corrections on (k-1) do not inject a snap-back
    // discontinuity into edge (k-1 -> k) or node k's initial pose.
    Eigen::Matrix4f odom_T_ij = Eigen::Matrix4f::Identity();
    if (curr_idx > 0) {
        const size_t prev_idx = curr_idx - 1;
        odom_T_ij = OrthonormalizePose(nodes_[prev_idx].T_wc_initial.inverse() * clean_T_wc);
        node.T_wc = OrthonormalizePose(nodes_[prev_idx].T_wc * odom_T_ij);

        // Keep world landmarks consistent with the propagated optimized world frame
        const Eigen::Matrix4f T_opt_delta = node.T_wc * clean_T_wc.inverse();
        const float delta_t = T_opt_delta.block<3, 1>(0, 3).norm();
        const float delta_tr = T_opt_delta.block<3, 3>(0, 0).trace();
        if (delta_t > kPoseDeltaTransEpsM || delta_tr < kPoseDeltaTraceEps) {
            const Eigen::Matrix3f R_d = T_opt_delta.block<3, 3>(0, 0);
            const Eigen::Vector3f t_d = T_opt_delta.block<3, 1>(0, 3);
            for (auto& pt : node.world_landmarks) {
                pt = R_d * pt + t_d;
            }
        }
    }

    nodes_.push_back(std::move(node));

    // Register initial unrefined sequential odometry edge (k-1 -> k)
    if (curr_idx > 0) {
        const size_t prev_idx = curr_idx - 1;
        PoseGraphEdge odom_edge;
        odom_edge.source_idx = prev_idx;
        odom_edge.target_idx = curr_idx;
        odom_edge.T_ij = odom_T_ij;
        odom_edge.weight = 1.0f;
        odom_edge.covisibility_ratio = ComputeCovisibilityRatio(nodes_[prev_idx], nodes_[curr_idx]);
        odom_edge.is_loop_closure = false;
        odom_edge.is_refined = false;
        edges_.push_back(odom_edge);
    }

    return curr_idx;
}

size_t PoseGraph::AddMetricKeyframe(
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
            if (p.w() >= kMinLandmarkConfidence) {
                landmarks.emplace_back(p.x(), p.y(), p.z());
            }
        }
    } else if (!keyframe.metric_depth_m.empty() &&
               keyframe.depth_intrinsics.width > 0 &&
               keyframe.depth_intrinsics.height > 0 &&
               keyframe.depth_intrinsics.fx > 0.0f &&
               keyframe.depth_intrinsics.fy > 0.0f) {
        float min_valid_depth_m = kDefaultMinValidDepthM;
        float max_valid_depth_m = kDefaultMaxValidDepthM;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            min_valid_depth_m = min_valid_depth_m_;
            max_valid_depth_m = max_valid_depth_m_;
        }
        // Sample strided 3D surface points from the metric depth map for covisibility
        const int w = keyframe.depth_intrinsics.width;
        const int h = keyframe.depth_intrinsics.height;
        const int stride = std::max(kMinLandmarkStride, std::min(w, h) / kLandmarkGridDivisions);
        const Eigen::Matrix3f R_wc = keyframe.T_wc.block<3, 3>(0, 0);
        const Eigen::Vector3f t_wc = keyframe.T_wc.block<3, 1>(0, 3);
        for (int v = stride / 2; v < h; v += stride) {
            for (int u = stride / 2; u < w; u += stride) {
                const float z = keyframe.metric_depth_m[static_cast<size_t>(v * w + u)];
                if (z >= min_valid_depth_m && z <= max_valid_depth_m) {
                    const Eigen::Vector3f p_c(
                        (static_cast<float>(u) - keyframe.depth_intrinsics.cx) * z / keyframe.depth_intrinsics.fx,
                        (static_cast<float>(v) - keyframe.depth_intrinsics.cy) * z / keyframe.depth_intrinsics.fy,
                        z);
                    landmarks.push_back(R_wc * p_c + t_wc);
                }
            }
        }
    }

    std::vector<MetricDepthAnchor> anchors;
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

        float min_valid_depth_m = kDefaultMinValidDepthM;
        float max_valid_depth_m = kDefaultMaxValidDepthM;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            min_valid_depth_m = min_valid_depth_m_;
            max_valid_depth_m = max_valid_depth_m_;
        }
        anchors.reserve(std::min(world_pts_4d.size(), kMaxMetricAnchorsPerNode));
        for (const auto& pt : world_pts_4d) {
            if (anchors.size() >= kMaxMetricAnchorsPerNode) {
                break;
            }
            if (pt.w() < kMinAnchorConfidence || !std::isfinite(pt.x()) || !std::isfinite(pt.y()) || !std::isfinite(pt.z())) {
                continue;
            }
            const Eigen::Vector3f p_c = R_cw * pt.head<3>() + t_cw;
            if (p_c.z() < min_valid_depth_m || p_c.z() > max_valid_depth_m) {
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
                d00 >= min_valid_depth_m && d10 >= min_valid_depth_m &&
                d01 >= min_valid_depth_m && d11 >= min_valid_depth_m &&
                d00 <= max_valid_depth_m && d10 <= max_valid_depth_m &&
                d01 <= max_valid_depth_m && d11 <= max_valid_depth_m) {
                const float du = uf - static_cast<float>(u0);
                const float dv = vf - static_cast<float>(v0);
                z_kf = (1.0f - dv) * ((1.0f - du) * d00 + du * d10) +
                       dv * ((1.0f - du) * d01 + du * d11);
            } else {
                const int un = std::clamp(static_cast<int>(std::lround(uf)), 0, w - 1);
                const int vn = std::clamp(static_cast<int>(std::lround(vf)), 0, h - 1);
                z_kf = keyframe.metric_depth_m[static_cast<size_t>(vn * w + un)];
            }
            if (std::isfinite(z_kf) && z_kf >= min_valid_depth_m && z_kf <= max_valid_depth_m) {
                anchors.push_back({z_kf, p_c.z(), pt.w()});
            }
        }
    }

    OrganizedSurfaceCloud cloud = BuildOrganizedSurfaceCloud(
        keyframe, kIcpCloudMaxDim, precomputed_2d_sift, kDefaultMinIcpDepthM, GetMaxValidDepthM());
    const float alignment_conf = std::clamp(keyframe.alignment_confidence, kMinAlignmentConfidence, 1.0f);
    return AddKeyframeImpl(
        keyframe.frame_id,
        keyframe.timestamp_ns,
        keyframe.T_wc,
        keyframe.depth_intrinsics,
        landmarks,
        depth_scale,
        depth_shift,
        arcore_anchor_count,
        alignment_conf,
        anchors.empty() ? nullptr : &anchors,
        &cloud);
}

bool PoseGraph::AddLoopClosureEdge(
    size_t source_idx,
    size_t target_idx,
    const Eigen::Matrix4f& T_ij,
    float weight,
    float covisibility_ratio,
    bool is_refined) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (source_idx >= nodes_.size() || target_idx >= nodes_.size() || source_idx == target_idx) {
        return false;
    }

    PoseGraphEdge edge;
    edge.source_idx = source_idx;
    edge.target_idx = target_idx;
    edge.T_ij = OrthonormalizePose(T_ij);
    edge.weight = std::max(kMinLoopEdgeWeight, weight);
    edge.covisibility_ratio = std::clamp(covisibility_ratio, 0.0f, 1.0f);
    edge.is_loop_closure = true;
    edge.is_refined = is_refined;
    edges_.push_back(edge);
    ++loop_closure_count_;
    if (is_refined) {
        has_refined_edges_ = true;
    }
    return true;
}

bool PoseGraph::UpdateSequentialEdge(
    size_t source_idx,
    size_t target_idx,
    const Eigen::Matrix4f& T_ij,
    float weight,
    bool is_refined) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = edges_.rbegin(); it != edges_.rend(); ++it) {
        if (!it->is_loop_closure &&
            it->source_idx == source_idx &&
            it->target_idx == target_idx) {
            it->T_ij = OrthonormalizePose(T_ij);
            it->weight = weight;
            it->is_refined = is_refined;
            if (is_refined) {
                has_refined_edges_ = true;
            }
            return true;
        }
    }
    return false;
}

void PoseGraph::ApplyNodeOptimizations(
    const std::vector<NodeOptimizationUpdate>& updates) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& u : updates) {
        if (u.node_idx >= nodes_.size()) {
            continue;
        }
        PoseGraphNode& node = nodes_[u.node_idx];
        if (u.update_pose) {
            node.T_wc = u.T_wc;
        }
        if (u.update_affine) {
            node.affine_a = u.affine_a;
            node.affine_b = u.affine_b;
        }
    }
}

size_t PoseGraph::ApplyOptimizedPosesToKeyframes(
    std::vector<MetricKeyframe>& keyframes) const {
    std::lock_guard<std::mutex> lock(mutex_);
    struct OptState {
        Eigen::Matrix4f T_wc;
        float affine_a;
        float affine_b;
    };
    absl::flat_hash_map<uint64_t, OptState> state_map;
    state_map.reserve(nodes_.size());
    for (const auto& node : nodes_) {
        state_map[node.frame_id] = {node.T_wc, node.affine_a, node.affine_b};
    }

    const float min_valid_depth_m = min_valid_depth_m_;
    const float max_recovered_depth_m = max_recovered_depth_m_;

    size_t updated_count = 0;
    for (auto& kf : keyframes) {
        auto it = state_map.find(kf.frame_id);
        if (it != state_map.end()) {
            kf.T_wc = it->second.T_wc;
            const float a = it->second.affine_a;
            const float b = it->second.affine_b;
            if (std::abs(a - 1.0f) > kAffineChangeEps || std::abs(b) > kAffineChangeEps) {
                for (float& z : kf.metric_depth_m) {
                    if (z > 0.0f && std::isfinite(z)) {
                        const float d_new = a * (1.0f / z) + b;
                        z = (d_new > 1.0f / max_recovered_depth_m)
                                ? std::clamp(1.0f / d_new, min_valid_depth_m, max_recovered_depth_m)
                                : 0.0f;
                    }
                }
            }
            ++updated_count;
        }
    }
    return updated_count;
}

bool PoseGraph::GetLatestNodeState(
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

size_t PoseGraph::GetNodeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return nodes_.size();
}

size_t PoseGraph::GetEdgeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return edges_.size();
}

size_t PoseGraph::GetLoopClosureCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loop_closure_count_;
}

bool PoseGraph::HasLoopClosure() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loop_closure_count_ > 0;
}

bool PoseGraph::HasRefinedEdges() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return has_refined_edges_;
}

std::vector<PoseGraphNode> PoseGraph::GetNodesSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return nodes_;
}

std::vector<PoseGraphEdge> PoseGraph::GetEdgesSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return edges_;
}

std::vector<SiftNodeSnapshot> PoseGraph::GetRecentSiftNodeSnapshots(
    size_t max_nodes,
    bool skip_empty_sift) const {
    std::vector<SiftNodeSnapshot> out;
    if (max_nodes == 0) {
        return out;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    out.reserve(std::min(max_nodes, nodes_.size()));
    size_t count = 0;
    for (auto it = nodes_.rbegin(); it != nodes_.rend() && count < max_nodes; ++it) {
        if (skip_empty_sift && it->icp_cloud.sift_keypoints.empty()) {
            continue;
        }
        SiftNodeSnapshot snap;
        snap.T_wc = it->T_wc;
        snap.sift_intrinsics = it->icp_cloud.sift_intrinsics;
        snap.sift_keypoints = it->icp_cloud.sift_keypoints;
        out.push_back(std::move(snap));
        ++count;
    }
    return out;
}

bool PoseGraph::GetOptimizedPose(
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

}  // namespace pocketscan

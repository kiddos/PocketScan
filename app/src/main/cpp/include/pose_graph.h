#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "keyframe_packet.h"
#include "projective_icp.h"
#include "sift_features.h"

namespace pocketscan {

struct MetricDepthAnchor {
    float z_kf_m = 0.0f;
    float z_arcore_m = 0.0f;
    float weight = 1.0f;
};

/**
 * Node in the keyframe pose graph representing a single keyframe's SE(3) camera
 * pose (T_wc in CV convention), affine inverse-depth parameters (scale, shift),
 * and observed 3D world landmarks for covisibility / loop-closure verification.
 */
struct PoseGraphNode {
    uint64_t frame_id = 0;
    int64_t timestamp_ns = 0;
    Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f T_wc_initial = Eigen::Matrix4f::Identity();
    Intrinsics intrinsics{};
    float depth_scale = 1.0f;
    float depth_shift = 0.0f;
    float affine_a = 1.0f;
    float affine_b = 0.0f;
    float alignment_confidence = 1.0f;
    size_t arcore_anchor_count = 0;
    std::vector<MetricDepthAnchor> metric_anchors;
    std::vector<Eigen::Vector3f> world_landmarks;
    OrganizedSurfaceCloud icp_cloud;
};

/**
 * Constraint edge between two keyframe nodes (source i -> target j), where
 * T_ij approximates (T_wc_i)^-1 * T_wc_j.
 */
struct PoseGraphEdge {
    size_t source_idx = 0;
    size_t target_idx = 0;
    Eigen::Matrix4f T_ij = Eigen::Matrix4f::Identity();
    float weight = 1.0f;
    float covisibility_ratio = 0.0f;
    bool is_loop_closure = false;
    bool is_refined = false;
};

/**
 * Lightweight optimization update payload applied back onto PoseGraph nodes.
 */
struct NodeOptimizationUpdate {
    size_t node_idx = 0;
    bool update_pose = false;
    Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
    bool update_affine = false;
    float affine_a = 1.0f;
    float affine_b = 0.0f;
};

/**
 * Lightweight snapshot of a node's SIFT keypoints and pose for anchor estimation
 * without copying dense surface clouds.
 */
struct SiftNodeSnapshot {
    Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
    Intrinsics sift_intrinsics{};
    std::vector<SiftKeypoint> sift_keypoints;
};

/**
 * Thread-safe keyframe pose-graph container storing nodes, sequential odometry
 * edges, and loop-closure edges. Optimization, ICP/loop refinement, and SIFT
 * anchoring are handled by G2oBundleAdjuster, LoopClosureIcpRefiner, and
 * SiftAnchorEstimator respectively.
 */
class PoseGraph {
public:
    static constexpr float kDefaultMinValidDepthM = 0.10f;
    static constexpr float kDefaultMaxValidDepthM = 4.50f;
    static constexpr float kDefaultMaxRecoveredDepthM = 5.00f;
    static constexpr double kDefaultMinInvDepthM = 0.18;
    static constexpr float kDefaultMinIcpDepthM = 0.08f;
    static constexpr float kDefaultMinAffineScale = 0.4f;

    PoseGraph() = default;
    ~PoseGraph() = default;

    /**
     * Clears all pose-graph nodes, edges, and status flags.
     */
    void Reset();

    void SetDepthRangeM(
        float min_valid_depth_m,
        float max_valid_depth_m,
        float max_recovered_depth_m = 0.0f);
    float GetMinValidDepthM() const;
    float GetMaxValidDepthM() const;
    float GetMaxRecoveredDepthM() const;

    /**
     * Computes the covisibility ratio in [0, 1] between two keyframe nodes:
     * fraction of node_a's 3D landmarks that project inside node_b's frustum
     * with positive depth z_c in [min_valid_depth_m, max_valid_depth_m]
     * (combined with frustum ray convergence if landmarks are sparse).
     */
    static float ComputeCovisibilityRatio(
        const PoseGraphNode& node_a,
        const PoseGraphNode& node_b,
        float min_valid_depth_m = kDefaultMinValidDepthM,
        float max_valid_depth_m = kDefaultMaxValidDepthM);

    /**
     * Adds a keyframe node to the pose graph and registers the initial unrefined
     * sequential odometry edge from the previous keyframe. Does not run ICP or
     * loop-closure detection (call LoopClosureIcpRefiner::ProcessNewKeyframe).
     *
     * @return Index of the newly added node.
     */
    size_t AddKeyframe(
        uint64_t frame_id,
        int64_t timestamp_ns,
        const Eigen::Matrix4f& T_wc,
        const Intrinsics& intrinsics,
        const std::vector<Eigen::Vector3f>& world_landmarks = {},
        float depth_scale = 1.0f,
        float depth_shift = 0.0f);

    /**
     * Convenience overload accepting a MetricKeyframe and optional sparse 3D points.
     * Builds OrganizedSurfaceCloud, sets alignment_confidence, and samples
     * bilinear metric depth anchors before inserting into the graph.
     */
    size_t AddMetricKeyframe(
        const MetricKeyframe& keyframe,
        const std::vector<Eigen::Vector4f>& world_pts_4d = {},
        float depth_scale = 1.0f,
        float depth_shift = 0.0f,
        size_t arcore_anchor_count = 0,
        const std::vector<SiftKeypoint>* precomputed_2d_sift = nullptr);

    /**
     * Explicitly adds a loop-closure constraint edge between source_idx and target_idx
     * with measured relative transform T_ij = (T_wc_source)^-1 * T_wc_target.
     */
    bool AddLoopClosureEdge(
        size_t source_idx,
        size_t target_idx,
        const Eigen::Matrix4f& T_ij,
        float weight = 5.0f,
        float covisibility_ratio = 1.0f,
        bool is_refined = true);

    /**
     * Updates an existing non-loop sequential odometry edge (source_idx -> target_idx).
     * Sets has_refined_edges_ when is_refined is true.
     */
    bool UpdateSequentialEdge(
        size_t source_idx,
        size_t target_idx,
        const Eigen::Matrix4f& T_ij,
        float weight,
        bool is_refined);

    /**
     * Applies optimized SE(3) poses and/or affine inverse-depth parameters back onto
     * the pose-graph nodes under lock.
     */
    void ApplyNodeOptimizations(const std::vector<NodeOptimizationUpdate>& updates);

    /**
     * Applies the optimized T_wc poses and affine inverse-depth parameters from the
     * pose graph back onto a sequence of MetricKeyframes (matched by frame_id).
     *
     * @return Number of keyframes updated.
     */
    size_t ApplyOptimizedPosesToKeyframes(std::vector<MetricKeyframe>& keyframes) const;

    /**
     * Returns the latest keyframe's optimized pose and affine inverse-depth correction.
     */
    bool GetLatestNodeState(
        Eigen::Matrix4f& out_T_wc,
        float& out_affine_a,
        float& out_affine_b) const;

    size_t GetNodeCount() const;
    size_t GetEdgeCount() const;
    size_t GetLoopClosureCount() const;
    bool HasLoopClosure() const;
    bool HasRefinedEdges() const;

    std::vector<PoseGraphNode> GetNodesSnapshot() const;
    std::vector<PoseGraphEdge> GetEdgesSnapshot() const;
    std::vector<SiftNodeSnapshot> GetRecentSiftNodeSnapshots(
        size_t max_nodes,
        bool skip_empty_sift = true) const;
    bool GetOptimizedPose(uint64_t frame_id, Eigen::Matrix4f& out_T_wc) const;

private:
    size_t AddKeyframeImpl(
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
        OrganizedSurfaceCloud* surface_cloud);

    mutable std::mutex mutex_;
    std::vector<PoseGraphNode> nodes_;
    std::vector<PoseGraphEdge> edges_;
    size_t loop_closure_count_ = 0;
    bool has_refined_edges_ = false;
    float min_valid_depth_m_ = kDefaultMinValidDepthM;
    float max_valid_depth_m_ = kDefaultMaxValidDepthM;
    float max_recovered_depth_m_ = kDefaultMaxRecoveredDepthM;
};

}  // namespace pocketscan

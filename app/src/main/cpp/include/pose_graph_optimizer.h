#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "keyframe_packet.h"
#include "projective_icp.h"
#include "sift_features.h"

namespace pocketscan {

struct BaConfig {
    bool enabled = true;
    bool enable_global_ba = true;
    bool lock_depth_shift = true;
    bool use_covisibility_local_ba = false;
    bool allow_unverified_surface_pose_drift = false;
    int local_ba_graph_distance = 1;
    float local_ba_min_covisibility = 0.50f;
    float max_scale_deviation = 0.25f;
    float surface_weight_scale = 1.0f;
    float vio_prior_scale = 1.0f;
    int sliding_window_interval = 5;
    int sliding_window_size = 8;
    int global_iterations = 15;
};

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

struct IcpEdgeLogEntry {
    bool is_loop = false;
    size_t source_idx = 0;
    size_t target_idx = 0;
    float covisibility = 0.0f;
    bool accepted = false;
    std::string reason;
    IcpRefinementResult result;
};

/**
 * Summary of a PoseGraphOptimizer::OptimizePoseGraph() run.
 */
struct PoseGraphOptimizationResult {
    bool converged = false;
    int iterations_run = 0;
    size_t num_nodes = 0;
    size_t num_edges = 0;
    size_t num_loop_closures = 0;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    float max_pose_correction_m = 0.0f;
    float max_scale_correction_pct = 0.0f;
    double solve_time_ms = 0.0;
};

/**
 * Pose-Graph & Scale-Shift Optimizer for 360-Degree Object Scans.
 *
 * Responsibilities:
 *   1. Tracks keyframe nodes, sequential VIO odometry edges (k-1 -> k), and
 *      covisibility overlap across keyframes using unprojected 3D landmarks
 *      and camera frustum intersection.
 *   2. Detects loop closures when a new keyframe returns to the vicinity and
 *      viewing direction of an earlier keyframe with sufficient covisibility,
 *      refining relative transforms via projective ICP.
 *   3. Solves sliding-window and global g2o Levenberg-Marquardt optimization
 *      on SE(3) poses and affine inverse-depth parameters.
 *   4. Maintains bounded bootstrap SIFT frames and estimates metric 3D SIFT
 *      anchors against recent aligned keyframes.
 */
class PoseGraphOptimizer {
public:
    static constexpr size_t kDefaultMinLoopSeparation = 15;
    static constexpr float kDefaultMaxLoopTranslationM = 0.25f;
    static constexpr float kDefaultMaxLoopAngleDeg = 35.0f;
    static constexpr float kDefaultMinCovisibilityRatio = 0.30f;

    static constexpr float kMinValidDepthM = 0.10f;
    static constexpr float kMaxValidDepthM = 4.50f;
    static constexpr float kMaxRecoveredDepthM = 5.00f;
    static constexpr double kMinInvDepthM = 0.18;
    static constexpr float kMinIcpDepthM = 0.08f;
    static constexpr float kMinAffineScale = 0.4f;
    static constexpr float kSurfaceDepthGateMinM = 0.15f;
    static constexpr float kSurfaceDepthGateRel = 0.08f;
    static constexpr double kSurfaceDepthWeightRefM = 0.85;
    static constexpr float kLoopSurfaceMaxAngleDeg = 45.0f;
    static constexpr float kLoopSurfaceMinCovisibility = 0.38f;
    static constexpr size_t kLoopSurfaceMinAnchors = 12;

    PoseGraphOptimizer() = default;
    ~PoseGraphOptimizer() = default;

    /**
     * Clears all pose-graph nodes and edges.
     */
    void Reset();

    /**
     * Computes the covisibility ratio in [0, 1] between two keyframe nodes:
     * fraction of node_a's 3D landmarks that project inside node_b's frustum
     * with positive depth z_c in [0.10 m, 4.50 m] (combined with frustum ray
     * convergence if landmarks are sparse).
     */
    static float ComputeCovisibilityRatio(
        const PoseGraphNode& node_a,
        const PoseGraphNode& node_b);

    /**
     * Adds a keyframe node to the pose graph, registers the sequential odometry
     * edge from the previous keyframe, and searches earlier non-adjacent keyframes
     * for loop-closure candidates.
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
     */
    size_t AddMetricKeyframe(
        const MetricKeyframe& keyframe,
        const std::vector<Eigen::Vector4f>& world_pts_4d = {},
        float depth_scale = 1.0f,
        float depth_shift = 0.0f,
        size_t arcore_anchor_count = 0,
        const std::vector<SiftKeypoint>* precomputed_2d_sift = nullptr);

    /**
     * Estimates metric 3D SIFT anchors for a candidate frame by two-view VIO
     * triangulation (against recent aligned nodes and bootstrap frames) and
     * matched 3D SIFT landmarks (for pure-rotation / low-parallax motion).
     */
    SiftAlignmentAnchors EstimateSiftMetricAnchors(
        const uint8_t* rgb,
        int width,
        int height,
        const Intrinsics& scaled_K,
        const Eigen::Matrix4f& T_wc_curr,
        float min_depth_m = kMinValidDepthM,
        float max_depth_m = 2.50f,
        size_t target_triangulated_count = 48) const;

    /**
     * Caches an unaligned 2D SIFT bootstrap frame (bounded ring of 4) so the
     * next translated keyframe can triangulate metric 3D SIFT anchors.
     */
    void AddBootstrapSiftFrame(
        uint64_t frame_id,
        const Eigen::Matrix4f& T_wc,
        const Intrinsics& intrinsics,
        std::vector<SiftKeypoint> keypoints_2d);

    /**
     * Explicitly adds a loop-closure constraint edge between source_idx and target_idx
     * with measured relative transform T_ij = (T_wc_source)^-1 * T_wc_target.
     */
    bool AddLoopClosureEdge(
        size_t source_idx,
        size_t target_idx,
        const Eigen::Matrix4f& T_ij,
        float weight = 5.0f,
        float covisibility_ratio = 1.0f);

    /**
     * Optimizes the SE(3) pose graph using Levenberg-Marquardt on the se(3)
     * tangent space (anchoring node 0 fixed) and refines depth scale/shift
     * consistency across covisible edges.
     */
    PoseGraphOptimizationResult OptimizePoseGraph(int max_iterations = 15);

    /**
     * Optimizes a sliding window of the most recent `window_size` keyframes
     * (anchoring the oldest keyframe in the window fixed) using g2o Levenberg-Marquardt.
     */
    PoseGraphOptimizationResult OptimizeSlidingWindow(
        size_t window_size = 15,
        int max_iterations = 8);

    /**
     * Returns the latest keyframe's optimized pose and affine inverse-depth correction.
     */
    bool GetLatestNodeState(
        Eigen::Matrix4f& out_T_wc,
        float& out_affine_a,
        float& out_affine_b) const;

    /**
     * Applies the optimized T_wc poses from the pose graph back onto a sequence
     * of MetricKeyframes (matched by frame_id).
     *
     * @return Number of keyframes updated.
     */
    size_t ApplyOptimizedPosesToKeyframes(std::vector<MetricKeyframe>& keyframes) const;

    size_t GetNodeCount() const;
    size_t GetEdgeCount() const;
    size_t GetLoopClosureCount() const;
    bool HasLoopClosure() const;
    bool HasRefinedEdges() const;

    std::vector<PoseGraphNode> GetNodesSnapshot() const;
    std::vector<PoseGraphEdge> GetEdgesSnapshot() const;
    std::vector<IcpEdgeLogEntry> GetIcpEdgeLogs() const;
    bool GetOptimizedPose(uint64_t frame_id, Eigen::Matrix4f& out_T_wc) const;
    std::vector<Eigen::Vector4f> GetLatestSiftPoints(size_t max_points = 512) const;
    std::vector<Eigen::Vector4f> GetRecentSiftPoints(
        size_t max_points = 512,
        size_t max_keyframes = 4) const;

    void SetMinLoopSeparation(size_t min_sep);
    void SetMaxLoopTranslationM(float max_trans_m);
    void SetMaxLoopAngleDeg(float max_angle_deg);
    void SetMinCovisibilityRatio(float min_covis);

    void SetBaConfig(const BaConfig& config);
    BaConfig GetBaConfig() const;

    void SetSequentialIcpConfig(const SequentialIcpConfig& config);
    SequentialIcpConfig GetSequentialIcpConfig() const;

    enum class NodeBaState {
        kRefined = 0,
        kConstant = 1,
        kIgnored = 2
    };

    std::vector<NodeBaState> ComputeCovisibilityLocalBaStates(size_t seed_start_idx) const;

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
        OrganizedSurfaceCloud* surface_cloud);
    PoseGraphOptimizationResult OptimizeSubsetG2o(
        const std::vector<NodeBaState>& node_states,
        int max_iterations,
        const char* mode_label);

    struct BootstrapSiftFrame {
        uint64_t frame_id = 0;
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        Intrinsics intrinsics{};
        std::vector<SiftKeypoint> keypoints;
    };

    mutable std::mutex mutex_;
    std::vector<PoseGraphNode> nodes_;
    std::vector<PoseGraphEdge> edges_;
    std::vector<IcpEdgeLogEntry> icp_edge_logs_;
    std::vector<BootstrapSiftFrame> bootstrap_sift_frames_;
    size_t loop_closure_count_ = 0;
    size_t last_local_ba_node_count_ = 0;
    bool has_refined_edges_ = false;

    size_t min_loop_separation_ = kDefaultMinLoopSeparation;
    float max_loop_translation_m_ = kDefaultMaxLoopTranslationM;
    float max_loop_angle_deg_ = kDefaultMaxLoopAngleDeg;
    float min_covisibility_ratio_ = kDefaultMinCovisibilityRatio;
    BaConfig ba_config_{};
    SequentialIcpConfig seq_icp_config_{};
};

}  // namespace pocketscan

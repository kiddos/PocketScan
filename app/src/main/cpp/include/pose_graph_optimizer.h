#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "keyframe_packet.h"

namespace pocketscan {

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
    std::vector<Eigen::Vector3f> world_landmarks;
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
};

/**
 * Step 4.2.3: Pose-Graph & Scale-Shift Optimizer for 360-Degree Object Scans.
 *
 * Responsibilities:
 *   1. Tracks keyframe nodes, sequential VIO odometry edges (k-1 -> k), and
 *      covisibility overlap across keyframes using unprojected 3D landmarks
 *      and camera frustum intersection.
 *   2. Detects 360-degree loop closures when a new keyframe k returns to the
 *      vicinity and viewing direction of an earlier keyframe j (k - j >= 5)
 *      with sufficient covisibility, estimating the relative SE(3) loop
 *      constraint via SVD rigid point alignment (or anchor constraint).
 *   3. Solves iterative damped Gauss-Newton / Levenberg-Marquardt optimization
 *      on the SE(3) pose graph (anchoring node 0) and smooths scale/shift drift
 *      across covisible keyframes prior to final TSDF surface extraction.
 */
class PoseGraphOptimizer {
public:
    static constexpr size_t kDefaultMinLoopSeparation = 5;
    static constexpr float kDefaultMaxLoopTranslationM = 0.25f;
    static constexpr float kDefaultMaxLoopAngleDeg = 35.0f;
    static constexpr float kDefaultMinCovisibilityRatio = 0.30f;

    PoseGraphOptimizer() = default;
    ~PoseGraphOptimizer() = default;

    /**
     * Clears all pose-graph nodes and edges.
     */
    void Reset();

    /**
     * Computes the covisibility ratio in [0, 1] between two keyframe nodes:
     * fraction of node_a's 3D landmarks that project inside node_b's frustum
     * with positive depth z_c in [0.10 m, 2.50 m] (combined with frustum ray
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
        float depth_shift = 0.0f);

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

    std::vector<PoseGraphNode> GetNodesSnapshot() const;
    std::vector<PoseGraphEdge> GetEdgesSnapshot() const;
    bool GetOptimizedPose(uint64_t frame_id, Eigen::Matrix4f& out_T_wc) const;

    void SetMinLoopSeparation(size_t min_sep);
    void SetMaxLoopTranslationM(float max_trans_m);
    void SetMaxLoopAngleDeg(float max_angle_deg);
    void SetMinCovisibilityRatio(float min_covis);

    /**
     * Exponential map exp(xi) from se(3) [tx, ty, tz, rx, ry, rz]^T to SE(3) (4x4 double).
     */
    static Eigen::Matrix4d ExpSe3(const Eigen::Matrix<double, 6, 1>& xi);

    /**
     * Logarithm map log(T) from SE(3) (4x4 double) to se(3) [tx, ty, tz, rx, ry, rz]^T.
     */
    static Eigen::Matrix<double, 6, 1> LogSe3(const Eigen::Matrix4d& T);

private:
    static Eigen::Matrix4f OrthonormalizePose(const Eigen::Matrix4f& T);

    mutable std::mutex mutex_;
    std::vector<PoseGraphNode> nodes_;
    std::vector<PoseGraphEdge> edges_;
    size_t loop_closure_count_ = 0;

    size_t min_loop_separation_ = kDefaultMinLoopSeparation;
    float max_loop_translation_m_ = kDefaultMaxLoopTranslationM;
    float max_loop_angle_deg_ = kDefaultMaxLoopAngleDeg;
    float min_covisibility_ratio_ = kDefaultMinCovisibilityRatio;
};

}  // namespace pocketscan

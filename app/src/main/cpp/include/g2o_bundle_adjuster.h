#pragma once

#include <cstddef>
#include <mutex>
#include <vector>

#include "loop_closure_icp_refiner.h"
#include "pose_graph.h"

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
    float surface_depth_gate_min_m = 0.15f;
    float surface_depth_gate_rel = 0.08f;
    double surface_depth_weight_ref_m = 0.85;
    float loop_surface_max_angle_deg = 45.0f;
    float loop_surface_min_covisibility = 0.38f;
    size_t loop_surface_min_anchors = 12;
    float min_affine_scale = 0.4f;
    float max_affine_scale = 2.5f;
    double max_affine_shift = 1.5;
    double min_inv_depth_m = 0.18;

    // Metric anchor & affine prior parameters
    double metric_anchor_sigma = 0.05;
    double min_metric_anchor_weight = 0.2;
    double metric_anchor_huber_delta = 0.08;
    double affine_prior_strong_weight = 25.0;
    size_t affine_prior_strong_anchor_count = 12;
    double affine_prior_weak_weight = 6.0;
    double affine_prior_unanchored_weight = 1.5;

    // SE(3) edge & VIO pose prior parameters
    double se3_edge_rot_info = 1500.0;
    double se3_edge_trans_info = 4400.0;
    double se3_loop_huber_delta = 2.0;
    double se3_odom_huber_delta = 0.5;
    double vio_pose_prior_rot_info = 100.0;
    double vio_pose_prior_trans_info = 400.0;

    // Multi-view surface factor parameters
    size_t surface_min_cloud_points = 60;
    int surface_grid_divisions = 10;
    size_t surface_max_factors_per_pair = 24;
    float surface_min_normal_cos = 0.5f;
    double surface_min_pair_confidence = 0.05;
    double surface_plane_sigma_m = 0.04;
    double surface_inv_depth_sigma = 0.06;
    double surface_loop_dcs_delta = 0.08;
    double surface_huber_delta = 0.05;

    // Surface pairing parameters
    size_t local_surface_neighbor_span = 3;
    float local_surface_min_covisibility = 0.25f;
    float non_adjacent_surface_min_dir_cos = 0.50f;
    float non_adjacent_surface_min_covisibility = 0.35f;
    size_t non_adjacent_surface_max_partners = 4;
};

/**
 * Summary of a G2oBundleAdjuster optimization run.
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
 * g2o Levenberg-Marquardt pose-graph and affine inverse-depth bundle adjuster
 * operating on a PoseGraph.
 */
class G2oBundleAdjuster {
public:
    static constexpr float kDefaultSurfaceDepthGateMinM = 0.15f;
    static constexpr float kDefaultSurfaceDepthGateRel = 0.08f;
    static constexpr double kDefaultSurfaceDepthWeightRefM = 0.85;
    static constexpr float kDefaultLoopSurfaceMaxAngleDeg = 45.0f;
    static constexpr float kDefaultLoopSurfaceMinCovisibility = 0.38f;
    static constexpr size_t kDefaultLoopSurfaceMinAnchors = 12;
    static constexpr int kDefaultGlobalIterations = 15;
    static constexpr size_t kDefaultSlidingWindowSize = 15;
    static constexpr int kDefaultSlidingWindowIterations = 8;

    enum class NodeBaState {
        kRefined = 0,
        kConstant = 1,
        kIgnored = 2
    };

    G2oBundleAdjuster() = default;
    ~G2oBundleAdjuster() = default;

    /**
     * Resets sliding-window bookkeeping state.
     */
    void Reset();

    void SetBaConfig(const BaConfig& config);
    BaConfig GetBaConfig() const;

    void SetMinLoopSeparation(size_t min_sep);
    void SetMaxLoopTranslationM(float max_trans_m);

    /**
     * Partitions pose-graph nodes into kRefined / kConstant / kIgnored using
     * multi-source BFS over the covisibility graph starting from seed_start_idx.
     */
    std::vector<NodeBaState> ComputeCovisibilityLocalBaStates(
        const PoseGraph& graph,
        size_t seed_start_idx) const;

    /**
     * Optimizes all pose-graph nodes using g2o Levenberg-Marquardt.
     */
    PoseGraphOptimizationResult OptimizePoseGraph(
        PoseGraph& graph,
        int max_iterations = kDefaultGlobalIterations);

    /**
     * Optimizes a sliding window (or covisibility local neighborhood) of recent
     * keyframes using g2o Levenberg-Marquardt.
     */
    PoseGraphOptimizationResult OptimizeSlidingWindow(
        PoseGraph& graph,
        size_t window_size = kDefaultSlidingWindowSize,
        int max_iterations = kDefaultSlidingWindowIterations);

private:
    PoseGraphOptimizationResult OptimizeSubsetG2o(
        PoseGraph& graph,
        const std::vector<PoseGraphNode>& nodes,
        const std::vector<PoseGraphEdge>& edges,
        size_t loop_closure_count,
        bool has_refined_edges,
        const std::vector<NodeBaState>& node_states,
        const BaConfig& cfg,
        size_t min_loop_separation,
        float max_loop_translation_m,
        int max_iterations,
        const char* mode_label);

    mutable std::mutex mutex_;
    BaConfig ba_config_{};
    size_t last_local_ba_node_count_ = 0;
    size_t min_loop_separation_ = LoopClosureIcpRefiner::kDefaultMinLoopSeparation;
    float max_loop_translation_m_ = LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM;
};

}  // namespace pocketscan

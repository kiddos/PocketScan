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
    static constexpr float kSurfaceDepthGateMinM = 0.15f;
    static constexpr float kSurfaceDepthGateRel = 0.08f;
    static constexpr double kSurfaceDepthWeightRefM = 0.85;
    static constexpr float kLoopSurfaceMaxAngleDeg = 45.0f;
    static constexpr float kLoopSurfaceMinCovisibility = 0.38f;
    static constexpr size_t kLoopSurfaceMinAnchors = 12;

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
        int max_iterations = 15);

    /**
     * Optimizes a sliding window (or covisibility local neighborhood) of recent
     * keyframes using g2o Levenberg-Marquardt.
     */
    PoseGraphOptimizationResult OptimizeSlidingWindow(
        PoseGraph& graph,
        size_t window_size = 15,
        int max_iterations = 8);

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

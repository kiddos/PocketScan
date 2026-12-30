#pragma once

#include <cstddef>
#include <mutex>
#include <string>
#include <vector>

#include "pose_graph.h"
#include "projective_icp.h"

namespace pocketscan {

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
 * Sequential odometry ICP refiner and 360-degree loop-closure detector/refiner
 * operating on a PoseGraph.
 */
class LoopClosureIcpRefiner {
public:
    static constexpr size_t kDefaultMinLoopSeparation = 15;
    static constexpr float kDefaultMaxLoopTranslationM = 0.25f;
    static constexpr float kDefaultMaxLoopAngleDeg = 35.0f;
    static constexpr float kDefaultMinCovisibilityRatio = 0.30f;

    LoopClosureIcpRefiner() = default;
    ~LoopClosureIcpRefiner() = default;

    /**
     * Clears recorded ICP edge diagnostic logs.
     */
    void Reset();

    /**
     * Refines the sequential odometry edge (curr_idx - 1 -> curr_idx) via
     * VIO-regularized projective ICP and searches earlier keyframes for
     * loop-closure candidates, updating/adding accepted edges on `graph`.
     */
    void ProcessNewKeyframe(PoseGraph& graph, size_t curr_idx);

    std::vector<IcpEdgeLogEntry> GetIcpEdgeLogs() const;

    void SetSequentialIcpConfig(const SequentialIcpConfig& config);
    SequentialIcpConfig GetSequentialIcpConfig() const;

    void SetMinLoopSeparation(size_t min_sep);
    size_t GetMinLoopSeparation() const;

    void SetMaxLoopTranslationM(float max_trans_m);
    float GetMaxLoopTranslationM() const;

    void SetMaxLoopAngleDeg(float max_angle_deg);
    float GetMaxLoopAngleDeg() const;

    void SetMinCovisibilityRatio(float min_covis);
    float GetMinCovisibilityRatio() const;

private:
    mutable std::mutex mutex_;
    std::vector<IcpEdgeLogEntry> icp_edge_logs_;
    size_t min_loop_separation_ = kDefaultMinLoopSeparation;
    float max_loop_translation_m_ = kDefaultMaxLoopTranslationM;
    float max_loop_angle_deg_ = kDefaultMaxLoopAngleDeg;
    float min_covisibility_ratio_ = kDefaultMinCovisibilityRatio;
    SequentialIcpConfig seq_icp_config_{};
};

}  // namespace pocketscan

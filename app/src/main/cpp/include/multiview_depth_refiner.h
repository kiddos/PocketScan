#pragma once

#include <cstddef>
#include <vector>

#include "keyframe_packet.h"

namespace pocketscan {

/**
 * Runtime-tunable parameters for export-time bidirectional all-view multi-view
 * depth consistency filtering and consensus fusion over cached keyframes.
 */
struct ExportMultiViewRefinementConfig {
    bool enabled = true;
    int max_neighbors = 6;
    float min_baseline_m = 0.03f;
    float max_neighbor_dist_m = 2.5f;
    float min_view_cos = 0.25f;
    float fsv_rel_tol = 0.065f;
    float consist_rel_tol = 0.075f;
    float reproj_px_tol_256 = 2.5f;
    int min_fsv_reject_views = 2;
    int min_unsupported_obs_views = 3;
    bool enable_consensus_fusion = true;
    float max_fusion_shift_rel = 0.06f;
    float min_valid_depth_m = 0.05f;
    float cont_depth_rel_tol = 0.12f;
    float covis_overlap_rel_tol = 0.25f;
    float min_covisibility_score = 0.15f;
    float min_alignment_confidence = 0.05f;
    float strong_fsv_conf_margin = 0.10f;
    int min_seethrough_reject_views = 2;
    // Maximum relative behind-surface depth discrepancy treated as a shifted
    // double-wall conflict (larger gaps are more likely genuine foreground occluders).
    float max_double_wall_rel_diff = 0.35f;
    // Minimum frame index separation for diverse (non-adjacent) neighbor slots
    // so consecutive drifted keyframes cannot solely validate each other.
    int min_diverse_frame_gap = 4;
};

struct MultiViewRefinementStats {
    size_t keyframes_processed = 0;
    size_t total_valid_pixels = 0;
    size_t pixels_rejected_fsv = 0;
    size_t pixels_rejected_seethrough = 0;
    size_t pixels_rejected_unsupported = 0;
    size_t pixels_fused = 0;
    double elapsed_ms = 0.0;
};

/**
 * Refines a cached sequence of posed metric keyframes using bidirectional
 * multi-view geometric consistency checks (COLMAP/OpenMVS-inspired) and
 * bounded confidence-weighted consensus depth fusion.
 *
 * Reads strictly from `input_kfs` so results are independent of keyframe order
 * and parallelizes safely across keyframes / pixels.
 */
void RefineKeyframesMultiView(
    const std::vector<MetricKeyframe>& input_kfs,
    float min_depth_m,
    float max_depth_m,
    const ExportMultiViewRefinementConfig& cfg,
    std::vector<MetricKeyframe>& out_refined_kfs,
    MultiViewRefinementStats* out_stats = nullptr);

}  // namespace pocketscan

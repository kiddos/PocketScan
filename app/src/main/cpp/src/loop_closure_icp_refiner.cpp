#include "loop_closure_icp_refiner.h"
#include "pocketscan_log.h"

#define LOGI(...) POCKETSCAN_LOGI("PocketScanPoseGraph", __VA_ARGS__)

#include <algorithm>
#include <cmath>
#include <string>

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;

struct IcpAcceptanceThresholds {
    int min_depth_inliers = 60;
    int min_well_constrained_dofs = 2;
    float max_depth_rmse_m = 0.015f;
    bool depth_rmse_strict_lt = true;
    float max_same_gate_rmse_ratio = 0.75f;
    float depth_max_dt = 0.05f;
    float depth_max_dr = 8.0f;

    bool sift_verified_allowed = false;
    int min_sift_inliers = 12;
    float max_sift_rmse_px = 4.0f;
    bool sift_rmse_strict_lt = true;
    float min_sift_rmse_drop_px = 0.5f;
    int sift_verified_min_depth_inliers = 60;
    float sift_verified_max_depth_ratio = 1.05f;
    float sift_max_dt = 0.05f;
    float sift_max_dr = 8.0f;
};

IcpEdgeLogEntry EvaluateIcpAcceptanceAndLog(
    bool is_loop,
    size_t source_idx,
    size_t target_idx,
    float covisibility,
    const IcpConfig& icp_cfg,
    const IcpAcceptanceThresholds& th,
    const IcpRefinementResult& icp) {
    const bool depth_rmse_ok = th.depth_rmse_strict_lt
        ? (icp.rmse_m < th.max_depth_rmse_m)
        : (icp.rmse_m <= th.max_depth_rmse_m);
    const bool loop_visual_veto =
        is_loop && icp_cfg.enable_sift_visual_term &&
        icp.sift_raw_matches >= 8 && icp.sift_inlier_count < 4;
    const bool depth_ok =
        icp_cfg.enable_depth_term &&
        !loop_visual_veto &&
        icp.inlier_count >= th.min_depth_inliers &&
        icp.well_constrained_dofs >= th.min_well_constrained_dofs &&
        depth_rmse_ok &&
        icp.same_gate_rmse_ratio < th.max_same_gate_rmse_ratio &&
        (!is_loop || (icp.delta_translation_m <= th.depth_max_dt &&
                      icp.delta_rotation_deg <= th.depth_max_dr));

    const bool depth_non_regressing =
        !icp_cfg.enable_depth_term ||
        (icp.inlier_count >= th.sift_verified_min_depth_inliers &&
         icp.same_gate_rmse_ratio <= th.sift_verified_max_depth_ratio);

    const float sift_rmse_drop_px =
        icp.initial_sift_reproj_rmse_px - icp.sift_reproj_rmse_px;
    const bool sift_rmse_ok = th.sift_rmse_strict_lt
        ? (icp.sift_reproj_rmse_px < th.max_sift_rmse_px)
        : (icp.sift_reproj_rmse_px <= th.max_sift_rmse_px);
    const bool sift_ok =
        th.sift_verified_allowed &&
        icp.sift_inlier_count >= th.min_sift_inliers &&
        icp.well_constrained_dofs >= th.min_well_constrained_dofs &&
        icp.sift_well_constrained_dofs >= 2 &&
        sift_rmse_ok &&
        icp.sift_same_gate_rmse_ratio < th.max_same_gate_rmse_ratio &&
        sift_rmse_drop_px >= th.min_sift_rmse_drop_px &&
        depth_non_regressing &&
        (!is_loop || (icp.delta_translation_m <= th.sift_max_dt &&
                      icp.delta_rotation_deg <= th.sift_max_dr));

    const bool ok_delta_shared = is_loop || (
        icp.delta_translation_m <= th.depth_max_dt &&
        icp.delta_rotation_deg <= th.depth_max_dr);
    const bool accepted = icp.converged && ok_delta_shared && (depth_ok || sift_ok);

    std::string reason;
    if (accepted) {
        reason = (depth_ok && sift_ok) ? "ok_both" : (depth_ok ? "ok_depth" : "ok_sift");
    } else {
        auto append_reason = [&](const char* r) {
            if (!reason.empty()) reason += '+';
            reason += r;
        };
        if (!icp.converged) append_reason("no_conv");
        if (icp_cfg.enable_depth_term) {
            if (icp.inlier_count < th.min_depth_inliers) append_reason("inl");
            if (icp.well_constrained_dofs < th.min_well_constrained_dofs) append_reason("dofs");
            if (!depth_rmse_ok) append_reason("rmse");
            if (icp.same_gate_rmse_ratio >= th.max_same_gate_rmse_ratio) append_reason("ratio");
            if (is_loop) {
                if (icp.delta_translation_m > th.depth_max_dt) append_reason("dt");
                if (icp.delta_rotation_deg > th.depth_max_dr) append_reason("dr");
            }
            if (th.sift_verified_allowed) {
                if (icp.sift_inlier_count < th.min_sift_inliers) append_reason("s_inl");
                if (icp.sift_well_constrained_dofs < 2) append_reason("s_dof");
                if (!sift_rmse_ok) append_reason("s_rmse");
                if (icp.sift_same_gate_rmse_ratio >= th.max_same_gate_rmse_ratio) append_reason("s_ratio");
                if (sift_rmse_drop_px < th.min_sift_rmse_drop_px) append_reason("s_drop");
                if (!depth_non_regressing) append_reason("d_veto");
                if (is_loop) {
                    if (icp.delta_translation_m > th.sift_max_dt) append_reason("s_dt");
                    if (icp.delta_rotation_deg > th.sift_max_dr) append_reason("s_dr");
                }
            }
        } else {
            if (icp.sift_inlier_count < th.min_sift_inliers) append_reason("inl");
            if (icp.well_constrained_dofs < th.min_well_constrained_dofs) append_reason("dofs");
            if (!sift_rmse_ok) append_reason("rmse");
            if (icp.sift_same_gate_rmse_ratio >= th.max_same_gate_rmse_ratio) append_reason("ratio");
            if (sift_rmse_drop_px < th.min_sift_rmse_drop_px) append_reason("s_drop");
            if (is_loop) {
                if (icp.delta_translation_m > th.sift_max_dt) append_reason("dt");
                if (icp.delta_rotation_deg > th.sift_max_dr) append_reason("dr");
            }
        }
        if (!is_loop) {
            if (icp.delta_translation_m > th.depth_max_dt) append_reason("dt");
            if (icp.delta_rotation_deg > th.depth_max_dr) append_reason("dr");
        }
    }

    const char* mode_tag = !icp_cfg.enable_depth_term
        ? "SIFT"
        : (icp_cfg.use_plane_to_plane_gicp ? "GICP" : "P2PL");
    LOGI("%s [%zu->%zu] %s (%s): rmse=%.2f->%.2fmm (ratio=%.3f), inl=%d, sift=%d/%d(%.2f->%.2fpx,sr=%.3f), dofs=%d(d=%d,s=%d), dt=%.1fmm, dr=%.2fdeg, sc=%.3f, cos=(%.2f,%.2f), reason=%s",
         is_loop ? "LoopICP" : "SeqICP",
         source_idx, target_idx,
         accepted ? "ACCEPTED" : (icp.converged ? "REJECTED" : "NO_CONV"),
         mode_tag,
         icp.initial_rmse_m * 1000.0f, icp.rmse_m * 1000.0f, icp.same_gate_rmse_ratio,
         icp.inlier_count, icp.sift_inlier_count, icp.sift_raw_matches,
         icp.initial_sift_reproj_rmse_px, icp.sift_reproj_rmse_px, icp.sift_same_gate_rmse_ratio,
         icp.well_constrained_dofs, icp.depth_well_constrained_dofs, icp.sift_well_constrained_dofs,
         icp.delta_translation_m * 1000.0f, icp.delta_rotation_deg,
         icp.estimated_source_scale,
         icp.has_term_step_comparison ? icp.depth_sift_step_t_cos : 0.0f,
         icp.has_term_step_comparison ? icp.depth_sift_step_r_cos : 0.0f,
         reason.c_str());

    return IcpEdgeLogEntry{is_loop, source_idx, target_idx, covisibility, accepted, reason, icp};
}

}  // namespace

void LoopClosureIcpRefiner::Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    icp_edge_logs_.clear();
}

void LoopClosureIcpRefiner::ProcessNewKeyframe(PoseGraph& graph, size_t curr_idx) {
    SequentialIcpConfig seq_cfg;
    size_t min_loop_sep = kDefaultMinLoopSeparation;
    float max_loop_trans_m = kDefaultMaxLoopTranslationM;
    float max_loop_angle_deg = kDefaultMaxLoopAngleDeg;
    float min_covis = kDefaultMinCovisibilityRatio;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        seq_cfg = seq_icp_config_;
        min_loop_sep = min_loop_separation_;
        max_loop_trans_m = max_loop_translation_m_;
        max_loop_angle_deg = max_loop_angle_deg_;
        min_covis = min_covisibility_ratio_;
    }

    const std::vector<PoseGraphNode> nodes = graph.GetNodesSnapshot();
    if (curr_idx >= nodes.size()) {
        return;
    }

    const Eigen::Matrix4f clean_T_wc = nodes[curr_idx].T_wc;

    // 1. Tighten sequential odometry edge (k-1 -> k) via VIO-regularized Projective ICP
    if (curr_idx > 0) {
        const size_t prev_idx = curr_idx - 1;
        const Eigen::Matrix4f prior_T_ij = nodes[prev_idx].T_wc.inverse() * clean_T_wc;
        const float covis = PoseGraph::ComputeCovisibilityRatio(nodes[prev_idx], nodes[curr_idx]);

        const bool seq_clouds_ready = seq_cfg.enable_depth_term
            ? (nodes[prev_idx].icp_cloud.valid_count >= seq_cfg.min_cloud_points &&
               nodes[curr_idx].icp_cloud.valid_count >= seq_cfg.min_cloud_points)
            : (!nodes[prev_idx].icp_cloud.sift_keypoints.empty() &&
               !nodes[curr_idx].icp_cloud.sift_keypoints.empty());

        if (seq_cfg.enabled &&
            seq_clouds_ready &&
            covis >= seq_cfg.min_covisibility) {
            IcpConfig seq_icp_cfg;
            seq_icp_cfg.enable_depth_term = seq_cfg.enable_depth_term;
            seq_icp_cfg.min_cloud_points = seq_cfg.min_cloud_points;
            seq_icp_cfg.max_correspondence_dist_m = seq_cfg.max_correspondence_dist_m;
            seq_icp_cfg.prior_translation_reg = seq_cfg.prior_translation_reg;
            seq_icp_cfg.prior_rotation_reg = seq_cfg.prior_rotation_reg;
            seq_icp_cfg.max_iterations = seq_cfg.max_iterations;
            seq_icp_cfg.use_plane_to_plane_gicp = seq_cfg.use_plane_to_plane_gicp;
            seq_icp_cfg.enable_relative_depth_scale = seq_cfg.enable_relative_depth_scale;
            seq_icp_cfg.use_ceres_solver = seq_cfg.use_ceres_solver;
            seq_icp_cfg.ceres_use_cauchy_loss = seq_cfg.ceres_use_cauchy_loss;
            seq_icp_cfg.enable_sift_visual_term =
                (!seq_cfg.enable_depth_term || seq_cfg.sift_reproj_weight > 0.0f);
            seq_icp_cfg.sift_reproj_weight = static_cast<double>(seq_cfg.sift_reproj_weight);
            seq_icp_cfg.enable_sift_ransac = seq_cfg.enable_sift_ransac;
            seq_icp_cfg.use_ac_ransac = seq_cfg.use_ac_ransac;
            seq_icp_cfg.min_icp_depth_m = seq_cfg.min_icp_depth_m;
            seq_icp_cfg.max_icp_depth_m = graph.GetMaxValidDepthM();

            const IcpRefinementResult icp = RefineRelativePoseProjectiveIcp(
                nodes[prev_idx].icp_cloud,
                nodes[curr_idx].icp_cloud,
                prior_T_ij,
                seq_icp_cfg);

            IcpAcceptanceThresholds th;
            th.min_depth_inliers = seq_cfg.min_inliers;
            th.min_well_constrained_dofs = seq_cfg.min_well_constrained_dofs;
            th.max_depth_rmse_m = seq_cfg.max_rmse_m;
            th.depth_rmse_strict_lt = true;
            th.max_same_gate_rmse_ratio = seq_cfg.max_same_gate_rmse_ratio;
            th.depth_max_dt = seq_cfg.max_delta_translation_m;
            th.depth_max_dr = seq_cfg.max_delta_rotation_deg;
            th.sift_verified_allowed =
                seq_icp_cfg.enable_sift_visual_term &&
                (!seq_cfg.enable_depth_term || seq_cfg.enable_sift_verified_acceptance);
            th.min_sift_inliers = seq_cfg.min_sift_seq_inliers;
            th.max_sift_rmse_px = seq_cfg.max_sift_rmse_px;
            th.sift_rmse_strict_lt = true;
            th.min_sift_rmse_drop_px = seq_cfg.min_sift_rmse_drop_px;
            th.sift_verified_min_depth_inliers = seq_cfg.sift_verified_min_depth_inliers;
            th.sift_verified_max_depth_ratio = seq_cfg.sift_verified_max_depth_ratio;

            IcpEdgeLogEntry entry = EvaluateIcpAcceptanceAndLog(
                /*is_loop=*/false, prev_idx, curr_idx, covis, seq_icp_cfg, th, icp);
            const bool accepted = entry.accepted;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                icp_edge_logs_.push_back(std::move(entry));
            }
            if (accepted) {
                graph.UpdateSequentialEdge(
                    prev_idx, curr_idx, icp.T_ij, seq_cfg.edge_weight, /*is_refined=*/true);
            }
        } else if (seq_cfg.enabled) {
            LOGI("SeqICP [%zu->%zu] SKIPPED: cloud=(%d,%d), covis=%.2f",
                 prev_idx, curr_idx,
                 nodes[prev_idx].icp_cloud.valid_count,
                 nodes[curr_idx].icp_cloud.valid_count,
                 covis);
        }
    }

    // 2. Search earlier keyframes (j + min_loop_sep <= curr_idx) for 360-deg loop closure
    if (curr_idx >= min_loop_sep) {
        const Eigen::Vector3f t_curr = clean_T_wc.block<3, 1>(0, 3);
        const Eigen::Matrix3f R_curr = clean_T_wc.block<3, 3>(0, 0);
        const float max_angle_rad = max_loop_angle_deg * static_cast<float>(kPiD) / 180.0f;

        size_t best_cand_idx = curr_idx;
        float best_covis = 0.0f;
        float best_dist = max_loop_trans_m;

        for (size_t j = 0; j + min_loop_sep <= curr_idx; ++j) {
            const Eigen::Vector3f t_j = nodes[j].T_wc.block<3, 1>(0, 3);
            const float dist = (t_curr - t_j).norm();
            if (dist > max_loop_trans_m) {
                continue;
            }

            const Eigen::Matrix3f R_rel = nodes[j].T_wc.block<3, 3>(0, 0).transpose() * R_curr;
            const float trace_val = std::clamp((R_rel.trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
            const float angle_rad = std::acos(trace_val);
            if (angle_rad > max_angle_rad) {
                continue;
            }

            const float covis_ab = PoseGraph::ComputeCovisibilityRatio(nodes[j], nodes[curr_idx]);
            const float covis_ba = PoseGraph::ComputeCovisibilityRatio(nodes[curr_idx], nodes[j]);
            const float covis = 0.5f * (covis_ab + covis_ba);
            if (covis >= min_covis &&
                (covis > best_covis || (std::abs(covis - best_covis) < 0.05f && dist < best_dist))) {
                best_covis = covis;
                best_dist = dist;
                best_cand_idx = j;
            }
        }

        if (best_cand_idx < curr_idx) {
            const Eigen::Matrix4f T_ij_prior = nodes[best_cand_idx].T_wc.inverse() * clean_T_wc;
            const bool both_have_clouds = seq_cfg.enable_depth_term
                ? (nodes[best_cand_idx].icp_cloud.valid_count >= 60 &&
                   nodes[curr_idx].icp_cloud.valid_count >= 60)
                : (!nodes[best_cand_idx].icp_cloud.sift_keypoints.empty() &&
                   !nodes[curr_idx].icp_cloud.sift_keypoints.empty());

            bool add_edge = !both_have_clouds;
            Eigen::Matrix4f measured_T_ij = T_ij_prior;
            float edge_weight = 3.0f;

            if (both_have_clouds && seq_cfg.enable_loop_icp) {
                IcpConfig loop_icp_cfg;
                loop_icp_cfg.enable_depth_term = seq_cfg.enable_depth_term;
                loop_icp_cfg.max_correspondence_dist_m = std::max(0.10f, max_loop_trans_m);
                loop_icp_cfg.prior_translation_reg = 0.015f;
                loop_icp_cfg.prior_rotation_reg = 0.015f;
                loop_icp_cfg.max_iterations = 10;
                loop_icp_cfg.use_plane_to_plane_gicp = seq_cfg.use_plane_to_plane_gicp;
                loop_icp_cfg.enable_relative_depth_scale = seq_cfg.enable_relative_depth_scale;
                loop_icp_cfg.use_ceres_solver = seq_cfg.use_ceres_solver;
                loop_icp_cfg.ceres_use_cauchy_loss = seq_cfg.ceres_use_cauchy_loss;
                loop_icp_cfg.enable_sift_visual_term =
                    (!seq_cfg.enable_depth_term || seq_cfg.sift_reproj_weight > 0.0f);
                loop_icp_cfg.sift_reproj_weight = static_cast<double>(seq_cfg.sift_reproj_weight);
                loop_icp_cfg.enable_sift_ransac = seq_cfg.enable_loop_sift_ransac;
                loop_icp_cfg.use_ac_ransac = seq_cfg.use_ac_ransac;
                loop_icp_cfg.min_icp_depth_m = seq_cfg.min_icp_depth_m;
                loop_icp_cfg.max_icp_depth_m = graph.GetMaxValidDepthM();

                const IcpRefinementResult loop_icp = RefineRelativePoseProjectiveIcp(
                    nodes[best_cand_idx].icp_cloud,
                    nodes[curr_idx].icp_cloud,
                    T_ij_prior,
                    loop_icp_cfg);

                IcpAcceptanceThresholds th;
                th.min_depth_inliers = 60;
                th.min_well_constrained_dofs = 3;
                th.max_depth_rmse_m = 0.015f;
                th.depth_rmse_strict_lt = false;
                th.max_same_gate_rmse_ratio = 0.75f;
                th.depth_max_dt = std::min(max_loop_trans_m, 0.05f);
                th.depth_max_dr = std::min(max_loop_angle_deg, 8.0f);
                th.sift_verified_allowed =
                    loop_icp_cfg.enable_sift_visual_term &&
                    (!loop_icp_cfg.enable_depth_term || seq_cfg.enable_sift_verified_acceptance);
                th.min_sift_inliers = seq_cfg.loop_min_sift_inliers;
                th.max_sift_rmse_px = seq_cfg.loop_max_sift_rmse_px;
                th.sift_rmse_strict_lt = false;
                th.min_sift_rmse_drop_px = seq_cfg.min_sift_rmse_drop_px;
                th.sift_verified_min_depth_inliers = seq_cfg.sift_verified_min_depth_inliers;
                th.sift_verified_max_depth_ratio = seq_cfg.sift_verified_max_depth_ratio;
                th.sift_max_dt = std::min(max_loop_trans_m, seq_cfg.loop_sift_max_delta_translation_m);
                th.sift_max_dr = std::min(max_loop_angle_deg, seq_cfg.loop_sift_max_delta_rotation_deg);

                IcpEdgeLogEntry entry = EvaluateIcpAcceptanceAndLog(
                    /*is_loop=*/true, best_cand_idx, curr_idx, best_covis, loop_icp_cfg, th, loop_icp);
                const bool accepted = entry.accepted;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    icp_edge_logs_.push_back(std::move(entry));
                }
                if (accepted) {
                    measured_T_ij = loop_icp.T_ij;
                    edge_weight = 0.5f;
                    add_edge = true;
                }
            }

            if (add_edge) {
                graph.AddLoopClosureEdge(
                    best_cand_idx,
                    curr_idx,
                    measured_T_ij,
                    edge_weight,
                    best_covis,
                    /*is_refined=*/true);
            }
        }
    }
}

std::vector<IcpEdgeLogEntry> LoopClosureIcpRefiner::GetIcpEdgeLogs() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return icp_edge_logs_;
}

void LoopClosureIcpRefiner::SetSequentialIcpConfig(const SequentialIcpConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    seq_icp_config_ = config;
    seq_icp_config_.min_cloud_points = std::clamp(seq_icp_config_.min_cloud_points, 20, 500);
    seq_icp_config_.min_covisibility = std::clamp(seq_icp_config_.min_covisibility, 0.05f, 0.95f);
    seq_icp_config_.max_correspondence_dist_m = std::clamp(seq_icp_config_.max_correspondence_dist_m, 0.01f, 0.30f);
    seq_icp_config_.prior_translation_reg = std::clamp(seq_icp_config_.prior_translation_reg, 0.0f, 1.0f);
    seq_icp_config_.prior_rotation_reg = std::clamp(seq_icp_config_.prior_rotation_reg, 0.0f, 1.0f);
    seq_icp_config_.max_iterations = std::clamp(seq_icp_config_.max_iterations, 1, 25);
    seq_icp_config_.min_inliers = std::clamp(seq_icp_config_.min_inliers, 20, 1000);
    seq_icp_config_.min_well_constrained_dofs = std::clamp(seq_icp_config_.min_well_constrained_dofs, 1, 6);
    seq_icp_config_.max_rmse_m = std::clamp(seq_icp_config_.max_rmse_m, 0.001f, 0.050f);
    seq_icp_config_.max_same_gate_rmse_ratio = std::clamp(seq_icp_config_.max_same_gate_rmse_ratio, 0.30f, 1.05f);
    seq_icp_config_.max_delta_translation_m = std::clamp(seq_icp_config_.max_delta_translation_m, 0.002f, 0.150f);
    seq_icp_config_.max_delta_rotation_deg = std::clamp(seq_icp_config_.max_delta_rotation_deg, 0.5f, 15.0f);
    seq_icp_config_.edge_weight = std::clamp(seq_icp_config_.edge_weight, 0.1f, 10.0f);
    seq_icp_config_.enable_loop_icp = config.enable_loop_icp;
    seq_icp_config_.enable_depth_term = config.enable_depth_term;
    seq_icp_config_.enable_sift_verified_acceptance = config.enable_sift_verified_acceptance;
    seq_icp_config_.min_sift_seq_inliers = std::clamp(seq_icp_config_.min_sift_seq_inliers, 6, 200);
    seq_icp_config_.sift_verified_min_depth_inliers =
        std::clamp(seq_icp_config_.sift_verified_min_depth_inliers, 20, 500);
    seq_icp_config_.max_sift_rmse_px = std::clamp(seq_icp_config_.max_sift_rmse_px, 0.5f, 15.0f);
    seq_icp_config_.min_sift_rmse_drop_px = std::clamp(seq_icp_config_.min_sift_rmse_drop_px, 0.0f, 10.0f);
    seq_icp_config_.sift_verified_max_depth_ratio =
        std::clamp(seq_icp_config_.sift_verified_max_depth_ratio, 0.50f, 1.25f);
    seq_icp_config_.loop_min_sift_inliers = std::clamp(seq_icp_config_.loop_min_sift_inliers, 6, 200);
    seq_icp_config_.loop_max_sift_rmse_px = std::clamp(seq_icp_config_.loop_max_sift_rmse_px, 0.5f, 15.0f);
    seq_icp_config_.loop_sift_max_delta_translation_m =
        std::clamp(seq_icp_config_.loop_sift_max_delta_translation_m, 0.02f, 0.40f);
    seq_icp_config_.loop_sift_max_delta_rotation_deg =
        std::clamp(seq_icp_config_.loop_sift_max_delta_rotation_deg, 2.0f, 30.0f);
    seq_icp_config_.enable_sift_ransac = config.enable_sift_ransac;
    seq_icp_config_.enable_loop_sift_ransac = config.enable_loop_sift_ransac;
    seq_icp_config_.use_ac_ransac = config.use_ac_ransac;
    seq_icp_config_.use_ceres_solver = config.use_ceres_solver;
    seq_icp_config_.ceres_use_cauchy_loss = config.ceres_use_cauchy_loss;
    seq_icp_config_.sift_reproj_weight = std::clamp(seq_icp_config_.sift_reproj_weight, 0.0f, 10.0f);
}

SequentialIcpConfig LoopClosureIcpRefiner::GetSequentialIcpConfig() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return seq_icp_config_;
}

void LoopClosureIcpRefiner::SetMinLoopSeparation(size_t min_sep) {
    std::lock_guard<std::mutex> lock(mutex_);
    min_loop_separation_ = std::max<size_t>(2, min_sep);
}

size_t LoopClosureIcpRefiner::GetMinLoopSeparation() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return min_loop_separation_;
}

void LoopClosureIcpRefiner::SetMaxLoopTranslationM(float max_trans_m) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_loop_translation_m_ = std::max(0.01f, max_trans_m);
}

float LoopClosureIcpRefiner::GetMaxLoopTranslationM() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_loop_translation_m_;
}

void LoopClosureIcpRefiner::SetMaxLoopAngleDeg(float max_angle_deg) {
    std::lock_guard<std::mutex> lock(mutex_);
    max_loop_angle_deg_ = std::clamp(max_angle_deg, 1.0f, 180.0f);
}

float LoopClosureIcpRefiner::GetMaxLoopAngleDeg() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return max_loop_angle_deg_;
}

void LoopClosureIcpRefiner::SetMinCovisibilityRatio(float min_covis) {
    std::lock_guard<std::mutex> lock(mutex_);
    min_covisibility_ratio_ = std::clamp(min_covis, 0.0f, 1.0f);
}

float LoopClosureIcpRefiner::GetMinCovisibilityRatio() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return min_covisibility_ratio_;
}

}  // namespace pocketscan

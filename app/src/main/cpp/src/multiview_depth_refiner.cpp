#include "multiview_depth_refiner.h"
#include "pocketscan_log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <Eigen/Dense>

#define LOGI(...) POCKETSCAN_LOGI("PocketScanMVRefine", __VA_ARGS__)

namespace pocketscan {

namespace {

constexpr float kMinSampleDepthM = 0.05f;
constexpr float kDefaultContDepthRelTol = 0.12f;
constexpr float kDefaultCovisOverlapRelTol = 0.25f;
constexpr int kCovisGridDivisions = 12;
constexpr float kMaxNeighborDistDepthFactor = 0.75f;
constexpr float kFarDepthThresholdM = 1.5f;
constexpr float kReprojBaseWidthPx = 256.0f;
constexpr float kMinReprojPxTol = 1.5f;
constexpr size_t kNeighborCandReserve = 32;
constexpr float kScoreDirBaseWeight = 0.5f;
constexpr float kScoreConfBaseWeight = 0.4f;
constexpr float kScoreConfScaleWeight = 0.6f;
constexpr double kFusionWeightEps = 1e-6;
constexpr double kFractionToPercent = 100.0;

float SampleDepthBilinearOrNearest(
    const float* depth_map,
    int width,
    int height,
    float u,
    float v,
    float min_valid_depth_m = kMinSampleDepthM,
    float cont_depth_rel_tol = kDefaultContDepthRelTol) {
    if (depth_map == nullptr || width <= 0 || height <= 0) {
        return 0.0f;
    }
    if (u < 0.0f || u > static_cast<float>(width - 1) ||
        v < 0.0f || v > static_cast<float>(height - 1)) {
        return 0.0f;
    }
    const int u0 = static_cast<int>(std::floor(u));
    const int v0 = static_cast<int>(std::floor(v));
    const int u1 = std::min(u0 + 1, width - 1);
    const int v1 = std::min(v0 + 1, height - 1);

    const float d00 = depth_map[v0 * width + u0];
    const float d10 = depth_map[v0 * width + u1];
    const float d01 = depth_map[v1 * width + u0];
    const float d11 = depth_map[v1 * width + u1];

    if (d00 > min_valid_depth_m && d10 > min_valid_depth_m &&
        d01 > min_valid_depth_m && d11 > min_valid_depth_m) {
        const float d_min = std::min(std::min(d00, d01), std::min(d10, d11));
        const float d_max = std::max(std::max(d00, d01), std::max(d10, d11));
        const float d_ref = 0.25f * (d00 + d10 + d01 + d11);
        if ((d_max - d_min) <= cont_depth_rel_tol * d_ref) {
            const float du = u - static_cast<float>(u0);
            const float dv = v - static_cast<float>(v0);
            return (1.0f - dv) * ((1.0f - du) * d00 + du * d10) +
                   dv * ((1.0f - du) * d01 + du * d11);
        }
    }

    const int un = std::clamp(static_cast<int>(std::lround(u)), 0, width - 1);
    const int vn = std::clamp(static_cast<int>(std::lround(v)), 0, height - 1);
    return depth_map[vn * width + un];
}

struct PreparedView {
    const MetricKeyframe* kf = nullptr;
    Eigen::Matrix3f R_wc = Eigen::Matrix3f::Identity();
    Eigen::Vector3f t_wc = Eigen::Vector3f::Zero();
    Eigen::Matrix3f R_cw = Eigen::Matrix3f::Identity();
    Eigen::Vector3f t_cw = Eigen::Vector3f::Zero();
    Eigen::Vector3f fwd_w = Eigen::Vector3f::UnitZ();
    Intrinsics K{};
    float conf = 1.0f;
    bool valid = false;
};

float EstimateCovisibilityScore(
    const PreparedView& src,
    const PreparedView& dst,
    float min_depth_m,
    float max_depth_m,
    float min_valid_depth_m = kMinSampleDepthM,
    float overlap_rel_tol = kDefaultCovisOverlapRelTol) {
    const int w = src.K.width;
    const int h = src.K.height;
    const int step_x = std::max(1, w / kCovisGridDivisions);
    const int step_y = std::max(1, h / kCovisGridDivisions);
    const float* d_src = src.kf->metric_depth_m.data();
    const float* d_dst = dst.kf->metric_depth_m.data();
    const float inv_fx = 1.0f / src.K.fx;
    const float inv_fy = 1.0f / src.K.fy;

    int tested = 0;
    int overlap = 0;
    for (int v = step_y / 2; v < h; v += step_y) {
        for (int u = step_x / 2; u < w; u += step_x) {
            const float z = d_src[v * w + u];
            if (!std::isfinite(z) || z < min_depth_m || z > max_depth_m) {
                continue;
            }
            ++tested;
            const Eigen::Vector3f p_c(
                (static_cast<float>(u) - src.K.cx) * z * inv_fx,
                (static_cast<float>(v) - src.K.cy) * z * inv_fy,
                z);
            const Eigen::Vector3f X_w = src.R_wc * p_c + src.t_wc;
            const Eigen::Vector3f X_d = dst.R_cw * X_w + dst.t_cw;
            if (X_d.z() < min_depth_m || X_d.z() > max_depth_m) {
                continue;
            }
            const float ud = dst.K.fx * (X_d.x() / X_d.z()) + dst.K.cx;
            const float vd = dst.K.fy * (X_d.y() / X_d.z()) + dst.K.cy;
            if (ud >= 0.0f && ud < static_cast<float>(dst.K.width - 1) &&
                vd >= 0.0f && vd < static_cast<float>(dst.K.height - 1)) {
                const int udi = static_cast<int>(std::lround(ud));
                const int vdi = static_cast<int>(std::lround(vd));
                const float zd = d_dst[vdi * dst.K.width + udi];
                if (zd > min_valid_depth_m && std::abs(X_d.z() - zd) <= overlap_rel_tol * zd) {
                    ++overlap;
                }
            }
        }
    }
    if (tested == 0 || overlap == 0) {
        return 0.0f;
    }
    return static_cast<float>(overlap) / static_cast<float>(tested);
}

}  // namespace

void RefineKeyframesMultiView(
    const std::vector<MetricKeyframe>& input_kfs,
    float min_depth_m,
    float max_depth_m,
    const ExportMultiViewRefinementConfig& cfg,
    std::vector<MetricKeyframe>& out_refined_kfs,
    MultiViewRefinementStats* out_stats) {
    const auto t_start = std::chrono::steady_clock::now();
    out_refined_kfs = input_kfs;
    MultiViewRefinementStats stats;
    if (!cfg.enabled || input_kfs.size() < 2 || cfg.max_neighbors <= 0) {
        if (out_stats) *out_stats = stats;
        return;
    }

    const size_t n = input_kfs.size();
    std::vector<PreparedView> views(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& kf = input_kfs[i];
        if (kf.metric_depth_m.empty() ||
            kf.depth_intrinsics.width <= 0 ||
            kf.depth_intrinsics.height <= 0 ||
            kf.depth_intrinsics.fx <= 0.0f ||
            kf.depth_intrinsics.fy <= 0.0f ||
            kf.metric_depth_m.size() !=
                static_cast<size_t>(kf.depth_intrinsics.width) *
                    static_cast<size_t>(kf.depth_intrinsics.height)) {
            continue;
        }
        PreparedView& pv = views[i];
        pv.kf = &kf;
        pv.R_wc = kf.T_wc.block<3, 3>(0, 0);
        pv.t_wc = kf.T_wc.block<3, 1>(0, 3);
        const Eigen::Matrix4f T_cw = kf.T_wc.inverse();
        pv.R_cw = T_cw.block<3, 3>(0, 0);
        pv.t_cw = T_cw.block<3, 1>(0, 3);
        pv.fwd_w = pv.R_wc.col(2).normalized();
        pv.K = kf.depth_intrinsics;
        pv.conf = std::clamp(kf.alignment_confidence, cfg.min_alignment_confidence, 1.0f);
        pv.valid = true;
    }

    const float eff_max_dist = std::max(cfg.max_neighbor_dist_m, kMaxNeighborDistDepthFactor * max_depth_m);
    const int max_nb = std::max(1, cfg.max_neighbors);

    size_t total_valid = 0;
    size_t rej_fsv = 0;
    size_t rej_fsv_multi = 0;
    size_t rej_fsv_strong1 = 0;
    size_t rej_seethrough = 0;
    size_t rej_unsup = 0;
    size_t fused_px = 0;
    size_t valid_near = 0;
    size_t rej_near = 0;
    size_t valid_far = 0;
    size_t rej_far = 0;
    double max_kf_rej_pct = 0.0;
    size_t max_kf_rej_idx = 0;
    size_t kfs_done = 0;

    for (size_t k = 0; k < n; ++k) {
        const PreparedView& cur = views[k];
        if (!cur.valid) {
            continue;
        }

        // Select up to max_neighbors diverse covisible neighbors (preferring mix of
        // earlier & later views, and reserving slots for non-adjacent views so
        // consecutive drifted keyframes cannot solely validate each other).
        struct Cand {
            size_t idx = 0;
            float score = 0.0f;
            bool earlier = false;
            bool diverse = false;
        };
        std::vector<Cand> cands;
        cands.reserve(kNeighborCandReserve);

        const size_t min_gap = static_cast<size_t>(std::max(1, cfg.min_diverse_frame_gap));
        for (size_t m = 0; m < n; ++m) {
            if (m == k || !views[m].valid) {
                continue;
            }
            const float cos_ang = cur.fwd_w.dot(views[m].fwd_w);
            if (cos_ang < cfg.min_view_cos) {
                continue;
            }
            const float dist = (cur.t_wc - views[m].t_wc).norm();
            if (dist < cfg.min_baseline_m || dist > eff_max_dist) {
                continue;
            }
            const float covis = EstimateCovisibilityScore(
                cur, views[m], min_depth_m, max_depth_m,
                cfg.min_valid_depth_m, cfg.covis_overlap_rel_tol);
            if (covis < cfg.min_covisibility_score) {
                continue;
            }
            const float score = covis *
                                (kScoreDirBaseWeight + kScoreDirBaseWeight * cos_ang) *
                                (kScoreConfBaseWeight + kScoreConfScaleWeight * views[m].conf);
            const size_t gap = (m > k) ? (m - k) : (k - m);
            cands.push_back({m, score, m < k, gap >= min_gap});
        }

        if (cands.empty()) {
            continue;
        }

        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.score > b.score; });

        std::vector<size_t> selected;
        selected.reserve(static_cast<size_t>(max_nb));
        std::vector<bool> picked(cands.size(), false);

        // Pass 1: reserve up to 2 diverse earlier + 2 diverse later neighbors (when max_nb >= 4)
        const int half_nb = max_nb / 2;
        const int target_diverse_per_side = std::max(0, half_nb - 1);
        int n_earlier = 0;
        int n_later = 0;
        int n_div_earlier = 0;
        int n_div_later = 0;
        for (size_t ci = 0; ci < cands.size() && selected.size() < static_cast<size_t>(max_nb); ++ci) {
            if (!cands[ci].diverse) {
                continue;
            }
            if (cands[ci].earlier && n_div_earlier < target_diverse_per_side) {
                selected.push_back(cands[ci].idx);
                picked[ci] = true;
                ++n_div_earlier;
                ++n_earlier;
            } else if (!cands[ci].earlier && n_div_later < target_diverse_per_side) {
                selected.push_back(cands[ci].idx);
                picked[ci] = true;
                ++n_div_later;
                ++n_later;
            }
        }
        // Pass 2: fill remaining earlier/later quota with highest-scoring candidates
        for (size_t ci = 0; ci < cands.size() && selected.size() < static_cast<size_t>(max_nb); ++ci) {
            if (picked[ci]) {
                continue;
            }
            if (cands[ci].earlier && n_earlier < half_nb) {
                selected.push_back(cands[ci].idx);
                picked[ci] = true;
                ++n_earlier;
            } else if (!cands[ci].earlier && n_later < half_nb) {
                selected.push_back(cands[ci].idx);
                picked[ci] = true;
                ++n_later;
            }
        }
        // Pass 3: fill any leftover slots by score
        for (size_t ci = 0; ci < cands.size() && selected.size() < static_cast<size_t>(max_nb); ++ci) {
            if (!picked[ci]) {
                selected.push_back(cands[ci].idx);
            }
        }

        if (selected.empty()) {
            continue;
        }

        const int w = cur.K.width;
        const int h = cur.K.height;
        const float inv_fx = 1.0f / cur.K.fx;
        const float inv_fy = 1.0f / cur.K.fy;
        const float* d_cur = cur.kf->metric_depth_m.data();
        float* d_out = out_refined_kfs[k].metric_depth_m.data();
        const float reproj_px_tol =
            std::max(kMinReprojPxTol, cfg.reproj_px_tol_256 * static_cast<float>(w) / kReprojBaseWidthPx);
        const float reproj_px_tol_sq = reproj_px_tol * reproj_px_tol;

        size_t kf_valid = 0;
        size_t kf_rej_fsv = 0;
        size_t kf_rej_fsv_multi = 0;
        size_t kf_rej_fsv_strong1 = 0;
        size_t kf_rej_st = 0;
        size_t kf_rej_unsup = 0;
        size_t kf_fused = 0;
        size_t kf_valid_near = 0;
        size_t kf_rej_near = 0;
        size_t kf_valid_far = 0;
        size_t kf_rej_far = 0;

#pragma omp parallel for schedule(static) reduction(+:kf_valid, kf_rej_fsv, kf_rej_fsv_multi, kf_rej_fsv_strong1, kf_rej_st, kf_rej_unsup, kf_fused, kf_valid_near, kf_rej_near, kf_valid_far, kf_rej_far)
        for (int v = 0; v < h; ++v) {
            for (int u = 0; u < w; ++u) {
                const int idx = v * w + u;
                const float z_k = d_cur[idx];
                if (!std::isfinite(z_k) || z_k < min_depth_m || z_k > max_depth_m) {
                    d_out[idx] = 0.0f;
                    continue;
                }
                ++kf_valid;
                const bool is_far = (z_k >= kFarDepthThresholdM);
                if (is_far) ++kf_valid_far;
                else ++kf_valid_near;

                const Eigen::Vector3f p_c(
                    (static_cast<float>(u) - cur.K.cx) * z_k * inv_fx,
                    (static_cast<float>(v) - cur.K.cy) * z_k * inv_fy,
                    z_k);
                const Eigen::Vector3f X_w = cur.R_wc * p_c + cur.t_wc;

                int observing_views = 0;
                int consistent_views = 0;
                int fsv_views = 0;
                int strong_fsv = 0;
                int seethrough_conflicts = 0;
                float consistent_w_sum = 0.0f;
                float fsv_w_sum = 0.0f;
                float seethrough_w_sum = 0.0f;

                const float w_k = cur.conf;
                double fuse_w_sum = static_cast<double>(w_k);
                double fuse_z_sum = static_cast<double>(w_k) * static_cast<double>(z_k);

                for (size_t nb_idx : selected) {
                    const PreparedView& ref = views[nb_idx];
                    const Eigen::Vector3f X_c_ref = ref.R_cw * X_w + ref.t_cw;
                    const float z_proj = X_c_ref.z();
                    if (z_proj <= cfg.min_valid_depth_m) {
                        continue;
                    }
                    const float u_ref = (ref.K.fx * X_c_ref.x() / z_proj) + ref.K.cx;
                    const float v_ref = (ref.K.fy * X_c_ref.y() / z_proj) + ref.K.cy;
                    if (u_ref < 0.0f || u_ref >= static_cast<float>(ref.K.width - 1) ||
                        v_ref < 0.0f || v_ref >= static_cast<float>(ref.K.height - 1)) {
                        continue;
                    }

                    const float* d_ref_ptr = ref.kf->metric_depth_m.data();
                    const float d_ref = SampleDepthBilinearOrNearest(
                        d_ref_ptr, ref.K.width, ref.K.height, u_ref, v_ref,
                        cfg.min_valid_depth_m, cfg.cont_depth_rel_tol);
                    if (d_ref <= cfg.min_valid_depth_m || !std::isfinite(d_ref)) {
                        continue;
                    }

                    // Slope-guarded 3x3 continuous depth interval
                    float d_min = d_ref;
                    float d_max = d_ref;
                    const int uc = static_cast<int>(std::lround(u_ref));
                    const int vc = static_cast<int>(std::lround(v_ref));
                    const int v_lo = std::max(0, vc - 1);
                    const int v_hi = std::min(ref.K.height - 1, vc + 1);
                    const int u_lo = std::max(0, uc - 1);
                    const int u_hi = std::min(ref.K.width - 1, uc + 1);
                    const float cont_tol = cfg.cont_depth_rel_tol * d_ref;
                    for (int nv = v_lo; nv <= v_hi; ++nv) {
                        for (int nu = u_lo; nu <= u_hi; ++nu) {
                            const float d_nb = d_ref_ptr[nv * ref.K.width + nu];
                            if (d_nb > cfg.min_valid_depth_m && std::abs(d_nb - d_ref) <= cont_tol) {
                                d_min = std::min(d_min, d_nb);
                                d_max = std::max(d_max, d_nb);
                            }
                        }
                    }

                    const float rel_min = (z_proj - d_min) / d_min;
                    const float rel_max = (z_proj - d_max) / d_max;

                    if (rel_min < -cfg.fsv_rel_tol) {
                        ++observing_views;
                        ++fsv_views;
                        fsv_w_sum += ref.conf;
                        if (d_ref < z_k && ref.conf >= cur.conf + cfg.strong_fsv_conf_margin) {
                            ++strong_fsv;
                        }
                        continue;
                    }

                    if (rel_max > cfg.consist_rel_tol) {
                        const Eigen::Vector3f p_ref_c(
                            (u_ref - ref.K.cx) * d_ref / ref.K.fx,
                            (v_ref - ref.K.cy) * d_ref / ref.K.fy,
                            d_ref);
                        const Eigen::Vector3f p_cur_c =
                            cur.R_cw * (ref.R_wc * p_ref_c + ref.t_wc) + cur.t_cw;
                        if (p_cur_c.z() > cfg.min_valid_depth_m) {
                            const float u_back = cur.K.fx * p_cur_c.x() / p_cur_c.z() + cur.K.cx;
                            const float v_back = cur.K.fy * p_cur_c.y() / p_cur_c.z() + cur.K.cy;
                            const float du = u_back - static_cast<float>(u);
                            const float dv = v_back - static_cast<float>(v);
                            bool is_conflict = (du * du + dv * dv <= reproj_px_tol_sq);
                            if (!is_conflict && rel_max <= cfg.max_double_wall_rel_diff) {
                                // Parallax-aware behind-surface double-wall check:
                                // If ref's surface projects into cur onto the same continuous
                                // surface as (u, v) AND cur sees right through ref's surface
                                // there too, cur is shifted behind ref (a double wall) rather
                                // than viewing a background behind a foreground occluder.
                                const float d_cur_back = SampleDepthBilinearOrNearest(
                                    d_cur, w, h, u_back, v_back,
                                    cfg.min_valid_depth_m, cfg.cont_depth_rel_tol);
                                if (d_cur_back > cfg.min_valid_depth_m &&
                                    std::abs(d_cur_back - z_k) <= cfg.cont_depth_rel_tol * z_k &&
                                    d_cur_back > p_cur_c.z() * (1.0f + cfg.fsv_rel_tol)) {
                                    is_conflict = true;
                                }
                            }
                            if (is_conflict) {
                                ++observing_views;
                                ++seethrough_conflicts;
                                seethrough_w_sum += ref.conf;
                            }
                        }
                        continue;
                    }

                    if (rel_min >= -cfg.consist_rel_tol && rel_max <= cfg.consist_rel_tol) {
                        ++observing_views;
                        ++consistent_views;
                        consistent_w_sum += ref.conf;
                        if (cfg.enable_consensus_fusion) {
                            const Eigen::Vector3f p_ref_c(
                                (u_ref - ref.K.cx) * d_ref / ref.K.fx,
                                (v_ref - ref.K.cy) * d_ref / ref.K.fy,
                                d_ref);
                            const Eigen::Vector3f p_cur_c =
                                cur.R_cw * (ref.R_wc * p_ref_c + ref.t_wc) + cur.t_cw;
                            if (p_cur_c.z() >= min_depth_m && p_cur_c.z() <= max_depth_m) {
                                const float du =
                                    (cur.K.fx * p_cur_c.x() / p_cur_c.z() + cur.K.cx) - static_cast<float>(u);
                                const float dv =
                                    (cur.K.fy * p_cur_c.y() / p_cur_c.z() + cur.K.cy) - static_cast<float>(v);
                                if (du * du + dv * dv <= reproj_px_tol_sq) {
                                    const float w_m = ref.conf;
                                    fuse_w_sum += static_cast<double>(w_m);
                                    fuse_z_sum += static_cast<double>(w_m) * static_cast<double>(p_cur_c.z());
                                }
                            }
                        }
                    }
                }

                if (observing_views == 0) {
                    d_out[idx] = z_k;
                    continue;
                }

                // Confidence-weighted consensus rejection: low-confidence far frames
                // should not punch holes in well-supported high-confidence surfaces,
                // while high-confidence neighbors should override drifted adjacent frames.
                if ((fsv_views >= cfg.min_fsv_reject_views &&
                     (consistent_views == 0 || fsv_w_sum > consistent_w_sum)) ||
                    (strong_fsv >= 1 && consistent_views == 0)) {
                    d_out[idx] = 0.0f;
                    ++kf_rej_fsv;
                    if (fsv_views >= cfg.min_fsv_reject_views) ++kf_rej_fsv_multi;
                    else ++kf_rej_fsv_strong1;
                    if (is_far) ++kf_rej_far;
                    else ++kf_rej_near;
                    continue;
                }
                if (seethrough_conflicts >= cfg.min_seethrough_reject_views &&
                    (consistent_views == 0 || seethrough_w_sum > consistent_w_sum)) {
                    d_out[idx] = 0.0f;
                    ++kf_rej_st;
                    if (is_far) ++kf_rej_far;
                    else ++kf_rej_near;
                    continue;
                }
                if (observing_views >= cfg.min_unsupported_obs_views && consistent_views == 0) {
                    d_out[idx] = 0.0f;
                    ++kf_rej_unsup;
                    if (is_far) ++kf_rej_far;
                    else ++kf_rej_near;
                    continue;
                }

                if (cfg.enable_consensus_fusion && consistent_views >= 1 &&
                    fuse_w_sum > static_cast<double>(w_k) + kFusionWeightEps) {
                    const float z_fused = static_cast<float>(fuse_z_sum / fuse_w_sum);
                    const float lo = z_k * (1.0f - cfg.max_fusion_shift_rel);
                    const float hi = z_k * (1.0f + cfg.max_fusion_shift_rel);
                    d_out[idx] = std::clamp(z_fused, lo, hi);
                    ++kf_fused;
                } else {
                    d_out[idx] = z_k;
                }
            }
        }

        total_valid += kf_valid;
        rej_fsv += kf_rej_fsv;
        rej_fsv_multi += kf_rej_fsv_multi;
        rej_fsv_strong1 += kf_rej_fsv_strong1;
        rej_seethrough += kf_rej_st;
        rej_unsup += kf_rej_unsup;
        fused_px += kf_fused;
        valid_near += kf_valid_near;
        rej_near += kf_rej_near;
        valid_far += kf_valid_far;
        rej_far += kf_rej_far;
        if (kf_valid > 0) {
            const double kf_rej_pct =
                kFractionToPercent * static_cast<double>(kf_rej_fsv + kf_rej_st + kf_rej_unsup) /
                static_cast<double>(kf_valid);
            if (kf_rej_pct > max_kf_rej_pct) {
                max_kf_rej_pct = kf_rej_pct;
                max_kf_rej_idx = k;
            }
        }
        ++kfs_done;
    }

    stats.keyframes_processed = kfs_done;
    stats.total_valid_pixels = total_valid;
    stats.pixels_rejected_fsv = rej_fsv;
    stats.pixels_rejected_seethrough = rej_seethrough;
    stats.pixels_rejected_unsupported = rej_unsup;
    stats.pixels_fused = fused_px;
    stats.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

    if (total_valid > 0) {
        const double inv = kFractionToPercent / static_cast<double>(total_valid);
        const double near_pct = valid_near > 0
            ? (kFractionToPercent * static_cast<double>(rej_near) / static_cast<double>(valid_near))
            : 0.0;
        const double far_pct = valid_far > 0
            ? (kFractionToPercent * static_cast<double>(rej_far) / static_cast<double>(valid_far))
            : 0.0;
        LOGI("RefineKeyframesMultiView: kfs=%zu, rej_fsv=%.1f%%(multi=%.1f%%,strong1=%.1f%%), rej_st=%.1f%%, rej_unsup=%.1f%%, "
             "rej_near=%.1f%%, rej_far=%.1f%%, max_kf=#%zu(%.1f%%), fused=%.1f%%, %.1fms",
             kfs_done,
             static_cast<double>(rej_fsv) * inv,
             static_cast<double>(rej_fsv_multi) * inv,
             static_cast<double>(rej_fsv_strong1) * inv,
             static_cast<double>(rej_seethrough) * inv,
             static_cast<double>(rej_unsup) * inv,
             near_pct, far_pct, max_kf_rej_idx, max_kf_rej_pct,
             static_cast<double>(fused_px) * inv,
             stats.elapsed_ms);
    }

    if (out_stats) {
        *out_stats = stats;
    }
}

}  // namespace pocketscan

#include "multiview_depth_refiner.h"
#include "pocketscan_log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <Eigen/Dense>

#define LOGI(...) POCKETSCAN_LOGI("PocketScanMVRefine", __VA_ARGS__)

namespace pocketscan {

namespace {

float SampleDepthBilinearOrNearest(
    const float* depth_map,
    int width,
    int height,
    float u,
    float v) {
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

    if (d00 > 0.05f && d10 > 0.05f && d01 > 0.05f && d11 > 0.05f) {
        const float d_min = std::min(std::min(d00, d01), std::min(d10, d11));
        const float d_max = std::max(std::max(d00, d01), std::max(d10, d11));
        const float d_ref = 0.25f * (d00 + d10 + d01 + d11);
        if ((d_max - d_min) <= 0.12f * d_ref) {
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
    float max_depth_m) {
    const int w = src.K.width;
    const int h = src.K.height;
    const int step_x = std::max(1, w / 12);
    const int step_y = std::max(1, h / 12);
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
                if (zd > 0.05f && std::abs(X_d.z() - zd) <= 0.25f * zd) {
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

float ComputeWeightedMedian(std::vector<std::pair<float, float>>& samples) {
    if (samples.empty()) {
        return 0.0f;
    }
    if (samples.size() == 1) {
        return samples[0].first;
    }
    std::sort(samples.begin(), samples.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    float total_w = 0.0f;
    for (const auto& s : samples) {
        total_w += s.second;
    }
    if (total_w <= 1e-9f) {
        return samples[samples.size() / 2].first;
    }
    float cum_w = 0.0f;
    for (const auto& s : samples) {
        cum_w += s.second;
        if (cum_w >= 0.5f * total_w) {
            return s.first;
        }
    }
    return samples.back().first;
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
    const int num_passes = cfg.enable_consensus_fusion
        ? std::clamp(cfg.consensus_passes, 1, 3)
        : 1;

    // Precompute view poses and neighbor lists once from input_kfs so both passes share
    // identical neighbor topology while Pass 2 reads Pass 1's converged depth maps.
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
        pv.conf = std::clamp(kf.alignment_confidence, 0.05f, 1.0f);
        pv.valid = true;
    }

    const float eff_max_dist = std::max(cfg.max_neighbor_dist_m, 0.75f * max_depth_m);
    const int max_nb = std::max(1, cfg.max_neighbors);

    std::vector<std::vector<size_t>> neighbor_lists(n);
    for (size_t k = 0; k < n; ++k) {
        const PreparedView& cur = views[k];
        if (!cur.valid) {
            continue;
        }
        struct Cand {
            size_t idx = 0;
            float score = 0.0f;
            bool earlier = false;
        };
        std::vector<Cand> cands;
        cands.reserve(32);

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
            const float covis = EstimateCovisibilityScore(cur, views[m], min_depth_m, max_depth_m);
            if (covis < 0.15f) {
                continue;
            }
            const float score = covis * (0.5f + 0.5f * cos_ang) * (0.4f + 0.6f * views[m].conf);
            cands.push_back({m, score, m < k});
        }
        if (cands.empty()) {
            continue;
        }
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.score > b.score; });

        auto& selected = neighbor_lists[k];
        selected.reserve(static_cast<size_t>(max_nb));
        std::vector<bool> picked(cands.size(), false);
        const int half_nb = max_nb / 2;
        int n_earlier = 0;
        int n_later = 0;
        for (size_t ci = 0; ci < cands.size() && selected.size() < static_cast<size_t>(max_nb); ++ci) {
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
        for (size_t ci = 0; ci < cands.size() && selected.size() < static_cast<size_t>(max_nb); ++ci) {
            if (!picked[ci]) {
                selected.push_back(cands[ci].idx);
            }
        }
    }

    // src_kfs holds the read-only input for the current pass; out_refined_kfs holds the write buffer.
    std::vector<MetricKeyframe> src_kfs = input_kfs;

    size_t total_valid = 0;
    size_t rej_fsv = 0;
    size_t rej_seethrough = 0;
    size_t rej_unsup = 0;
    size_t fused_px = 0;
    size_t kfs_done = 0;

    for (int pass = 0; pass < num_passes; ++pass) {
        const bool is_final_pass = (pass == num_passes - 1);
        if (pass > 0) {
            src_kfs.swap(out_refined_kfs);
            for (size_t i = 0; i < n; ++i) {
                views[i].kf = &src_kfs[i];
            }
        }

        size_t pass_valid = 0;
        size_t pass_rej_fsv = 0;
        size_t pass_rej_st = 0;
        size_t pass_rej_unsup = 0;
        size_t pass_fused = 0;
        size_t pass_kfs = 0;

        for (size_t k = 0; k < n; ++k) {
            const PreparedView& cur = views[k];
            const auto& selected = neighbor_lists[k];
            if (!cur.valid || selected.empty()) {
                if (pass > 0 && cur.valid) {
                    out_refined_kfs[k].metric_depth_m = src_kfs[k].metric_depth_m;
                }
                continue;
            }

            const int w = cur.K.width;
            const int h = cur.K.height;
            const float inv_fx = 1.0f / cur.K.fx;
            const float inv_fy = 1.0f / cur.K.fy;
            const float* d_cur = src_kfs[k].metric_depth_m.data();
            float* d_out = out_refined_kfs[k].metric_depth_m.data();
            const float reproj_px_tol =
                std::max(1.5f, cfg.reproj_px_tol_256 * static_cast<float>(w) / 256.0f);
            const float reproj_px_tol_sq = reproj_px_tol * reproj_px_tol;

            size_t kf_valid = 0;
            size_t kf_rej_fsv = 0;
            size_t kf_rej_st = 0;
            size_t kf_rej_unsup = 0;
            size_t kf_fused = 0;

#pragma omp parallel for schedule(static) reduction(+:kf_valid, kf_rej_fsv, kf_rej_st, kf_rej_unsup, kf_fused)
            for (int v = 0; v < h; ++v) {
                std::vector<std::pair<float, float>> fuse_samples;
                fuse_samples.reserve(static_cast<size_t>(max_nb) + 1u);
                for (int u = 0; u < w; ++u) {
                    const int idx = v * w + u;
                    const float z_k = d_cur[idx];
                    if (!std::isfinite(z_k) || z_k < min_depth_m || z_k > max_depth_m) {
                        d_out[idx] = 0.0f;
                        continue;
                    }
                    ++kf_valid;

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

                    fuse_samples.clear();
                    const float w_k = cur.conf;
                    fuse_samples.emplace_back(z_k, w_k);

                    for (size_t nb_idx : selected) {
                        const PreparedView& ref = views[nb_idx];
                        const Eigen::Vector3f X_c_ref = ref.R_cw * X_w + ref.t_cw;
                        const float z_proj = X_c_ref.z();
                        if (z_proj <= 0.05f) {
                            continue;
                        }
                        const float u_ref = (ref.K.fx * X_c_ref.x() / z_proj) + ref.K.cx;
                        const float v_ref = (ref.K.fy * X_c_ref.y() / z_proj) + ref.K.cy;
                        if (u_ref < 0.0f || u_ref >= static_cast<float>(ref.K.width - 1) ||
                            v_ref < 0.0f || v_ref >= static_cast<float>(ref.K.height - 1)) {
                            continue;
                        }

                        const float* d_ref_ptr = src_kfs[nb_idx].metric_depth_m.data();
                        const float d_ref = SampleDepthBilinearOrNearest(
                            d_ref_ptr, ref.K.width, ref.K.height, u_ref, v_ref);
                        if (d_ref <= 0.05f || !std::isfinite(d_ref)) {
                            continue;
                        }

                        // Slope-guarded 3x3 continuous depth interval (<= 12% continuity tolerance)
                        float d_min = d_ref;
                        float d_max = d_ref;
                        const int uc = static_cast<int>(std::lround(u_ref));
                        const int vc = static_cast<int>(std::lround(v_ref));
                        const int v_lo = std::max(0, vc - 1);
                        const int v_hi = std::min(ref.K.height - 1, vc + 1);
                        const int u_lo = std::max(0, uc - 1);
                        const int u_hi = std::min(ref.K.width - 1, uc + 1);
                        const float cont_tol = 0.12f * d_ref;
                        for (int nv = v_lo; nv <= v_hi; ++nv) {
                            for (int nu = u_lo; nu <= u_hi; ++nu) {
                                const float d_nb = d_ref_ptr[nv * ref.K.width + nu];
                                if (d_nb > 0.05f && std::abs(d_nb - d_ref) <= cont_tol) {
                                    d_min = std::min(d_min, d_nb);
                                    d_max = std::max(d_max, d_nb);
                                }
                            }
                        }

                        const float depth_tol_boost = std::clamp((z_k - 1.8f) * 0.020f, 0.0f, 0.045f);
                        const float eff_fsv_tol = cfg.fsv_rel_tol + depth_tol_boost;
                        const float eff_consist_tol = (is_final_pass ? 1.0f : 1.15f) *
                            (cfg.consist_rel_tol + depth_tol_boost);
                        const float rel_min = (z_proj - d_min) / d_min;
                        const float rel_max = (z_proj - d_max) / d_max;

                        if (is_final_pass && rel_min < -eff_fsv_tol) {
                            ++observing_views;
                            ++fsv_views;
                            if (rel_min < -1.8f * eff_fsv_tol && d_ref < z_k && ref.conf >= cur.conf + 0.10f) {
                                ++strong_fsv;
                            }
                            continue;
                        }

                        if (is_final_pass && rel_max > eff_consist_tol) {
                            const Eigen::Vector3f p_ref_c(
                                (u_ref - ref.K.cx) * d_ref / ref.K.fx,
                                (v_ref - ref.K.cy) * d_ref / ref.K.fy,
                                d_ref);
                            const Eigen::Vector3f p_cur_c =
                                cur.R_cw * (ref.R_wc * p_ref_c + ref.t_wc) + cur.t_cw;
                            if (p_cur_c.z() > 0.05f) {
                                const float du =
                                    (cur.K.fx * p_cur_c.x() / p_cur_c.z() + cur.K.cx) - static_cast<float>(u);
                                const float dv =
                                    (cur.K.fy * p_cur_c.y() / p_cur_c.z() + cur.K.cy) - static_cast<float>(v);
                                if (du * du + dv * dv <= reproj_px_tol_sq) {
                                    ++observing_views;
                                    ++seethrough_conflicts;
                                }
                            }
                            continue;
                        }

                        if (rel_min >= -eff_consist_tol && rel_max <= eff_consist_tol) {
                            ++observing_views;
                            ++consistent_views;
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
                                        fuse_samples.emplace_back(p_cur_c.z(), ref.conf);
                                    }
                                }
                            }
                        }
                    }

                    if (is_final_pass) {
                        if (observing_views == 0) {
                            d_out[idx] = z_k;
                            continue;
                        }
                        if (fsv_views >= cfg.min_fsv_reject_views ||
                            (strong_fsv >= 1 && consistent_views == 0)) {
                            d_out[idx] = 0.0f;
                            ++kf_rej_fsv;
                            continue;
                        }
                        if (seethrough_conflicts >= 2 && consistent_views == 0) {
                            d_out[idx] = 0.0f;
                            ++kf_rej_st;
                            continue;
                        }
                        if (observing_views >= cfg.min_unsupported_obs_views && consistent_views == 0) {
                            d_out[idx] = 0.0f;
                            ++kf_rej_unsup;
                            continue;
                        }
                    }

                    if (cfg.enable_consensus_fusion && consistent_views >= 1 && fuse_samples.size() >= 2u) {
                        const float z_med = ComputeWeightedMedian(fuse_samples);
                        const float lo = z_k * (1.0f - cfg.max_fusion_shift_rel);
                        const float hi = z_k * (1.0f + cfg.max_fusion_shift_rel);
                        d_out[idx] = std::clamp(z_med, lo, hi);
                        ++kf_fused;
                    } else {
                        d_out[idx] = z_k;
                    }
                }
            }

            pass_valid += kf_valid;
            pass_rej_fsv += kf_rej_fsv;
            pass_rej_st += kf_rej_st;
            pass_rej_unsup += kf_rej_unsup;
            pass_fused += kf_fused;
            ++pass_kfs;
        }

        if (is_final_pass) {
            total_valid = pass_valid;
            rej_fsv = pass_rej_fsv;
            rej_seethrough = pass_rej_st;
            rej_unsup = pass_rej_unsup;
            fused_px = pass_fused;
            kfs_done = pass_kfs;
        }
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
        const double inv = 100.0 / static_cast<double>(total_valid);
        LOGI("RefineKeyframesMultiView (%d passes): kfs=%zu, rej_fsv=%.1f%%, rej_st=%.1f%%, rej_unsup=%.1f%%, fused=%.1f%%, %.1fms",
             num_passes,
             kfs_done,
             static_cast<double>(rej_fsv) * inv,
             static_cast<double>(rej_seethrough) * inv,
             static_cast<double>(rej_unsup) * inv,
             static_cast<double>(fused_px) * inv,
             stats.elapsed_ms);
    }

    if (out_stats) {
        *out_stats = stats;
    }
}

}  // namespace pocketscan

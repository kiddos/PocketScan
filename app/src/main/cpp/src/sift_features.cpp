#include "sift_features.h"

#include <algorithm>
#include <cmath>
#include <limits>

extern "C" {
#include "sift.h"
}

namespace pocketscan {

namespace {

constexpr int kSiftDescriptorDim = 128;
constexpr int kSiftMaxOrientations = 4;
constexpr size_t kSiftCandidateReserve = 600;
constexpr double kRootSiftQuantScale = 512.0;
constexpr double kNormEps = 1e-12;
constexpr float kMinDepthDenomEps = 1e-3f;
constexpr float kLumaR = 0.299f;
constexpr float kLumaG = 0.587f;
constexpr float kLumaB = 0.114f;

}  // namespace

void PopulateSiftKeypointDepths(
    const MetricKeyframe& keyframe,
    std::vector<SiftKeypoint>& keypoints,
    float min_depth_m,
    float max_depth_m) {
    const SiftFeatureConfig cfg{};
    const int w = keyframe.depth_intrinsics.width;
    const int h = keyframe.depth_intrinsics.height;
    if (w < cfg.min_image_dim || h < cfg.min_image_dim ||
        keyframe.depth_intrinsics.fx <= 0.0f ||
        keyframe.depth_intrinsics.fy <= 0.0f ||
        keyframe.metric_depth_m.size() != static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return;
    }

    for (auto& skp : keypoints) {
        const int ui = std::clamp(static_cast<int>(std::lround(skp.u)), 0, w - 1);
        const int vi = std::clamp(static_cast<int>(std::lround(skp.v)), 0, h - 1);

        float z = keyframe.metric_depth_m[static_cast<size_t>(vi * w + ui)];
        if (z < min_depth_m || z > max_depth_m || !std::isfinite(z)) {
            z = 0.0f;
            for (int dy = -1; dy <= 1 && z == 0.0f; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = std::clamp(ui + dx, 0, w - 1);
                    const int ny = std::clamp(vi + dy, 0, h - 1);
                    const float cand = keyframe.metric_depth_m[static_cast<size_t>(ny * w + nx)];
                    if (cand >= min_depth_m &&
                        cand <= max_depth_m &&
                        std::isfinite(cand)) {
                        z = cand;
                        break;
                    }
                }
            }
        }

        skp.depth_weight = 0.0f;
        skp.point_c = Eigen::Vector3f::Zero();
        if (z >= min_depth_m &&
            z <= max_depth_m &&
            std::isfinite(z)) {
            skp.point_c = Eigen::Vector3f(
                (skp.u - keyframe.depth_intrinsics.cx) * z / keyframe.depth_intrinsics.fx,
                (skp.v - keyframe.depth_intrinsics.cy) * z / keyframe.depth_intrinsics.fy,
                z);
            const int xl = std::max(0, ui - 1);
            const int xr = std::min(w - 1, ui + 1);
            const int yu = std::max(0, vi - 1);
            const int yd = std::min(h - 1, vi + 1);
            auto sample_or_z = [&](int px, int py) -> float {
                const float cand = keyframe.metric_depth_m[static_cast<size_t>(py * w + px)];
                return (cand >= min_depth_m &&
                        cand <= max_depth_m &&
                        std::isfinite(cand))
                    ? cand
                    : z;
            };
            const float gx = 0.5f * (sample_or_z(xr, vi) - sample_or_z(xl, vi));
            const float gy = 0.5f * (sample_or_z(ui, yd) - sample_or_z(ui, yu));
            const float rel_grad = std::hypot(gx, gy) / std::max(z, kMinDepthDenomEps);
            const float ratio = rel_grad / cfg.edge_grad_ref_rel;
            skp.depth_weight = 1.0f / (1.0f + ratio * ratio);
        }
    }
}

void ExtractSiftKeypoints2D(
    const uint8_t* rgb,
    int width,
    int height,
    std::vector<SiftKeypoint>& out_keypoints,
    int max_sift_dim,
    int max_keypoints) {
    const SiftFeatureConfig cfg{};
    out_keypoints.clear();
    if (rgb == nullptr || width < cfg.min_image_dim || height < cfg.min_image_dim ||
        max_sift_dim < cfg.min_image_dim || max_keypoints <= 0) {
        return;
    }

    const int max_wh = std::max(width, height);
    const float ds_scale = (max_wh > max_sift_dim)
        ? (static_cast<float>(max_sift_dim) / static_cast<float>(max_wh))
        : 1.0f;
    const int gw = std::max(cfg.min_image_dim, static_cast<int>(std::lround(static_cast<float>(width) * ds_scale)));
    const int gh = std::max(cfg.min_image_dim, static_cast<int>(std::lround(static_cast<float>(height) * ds_scale)));

    std::vector<float> gray(static_cast<size_t>(gw) * static_cast<size_t>(gh));
    const float sx = static_cast<float>(width) / static_cast<float>(gw);
    const float sy = static_cast<float>(height) / static_cast<float>(gh);
    for (int gy = 0; gy < gh; ++gy) {
        const float fy = std::clamp((static_cast<float>(gy) + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(height - 1));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, height - 1);
        const float wy = fy - static_cast<float>(y0);
        for (int gx = 0; gx < gw; ++gx) {
            const float fx = std::clamp((static_cast<float>(gx) + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(width - 1));
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = std::min(x0 + 1, width - 1);
            const float wx = fx - static_cast<float>(x0);
            auto luma = [&](int px, int py) -> float {
                const uint8_t* p = rgb + (static_cast<size_t>(py * width + px) * 3u);
                return kLumaR * p[0] + kLumaG * p[1] + kLumaB * p[2];
            };
            const float top = (1.0f - wx) * luma(x0, y0) + wx * luma(x1, y0);
            const float bot = (1.0f - wx) * luma(x0, y1) + wx * luma(x1, y1);
            gray[static_cast<size_t>(gy * gw + gx)] = (1.0f - wy) * top + wy * bot;
        }
    }

    VlSiftFilt* filt = vl_sift_new(gw, gh, cfg.num_octaves, cfg.num_levels, cfg.first_octave);
    if (filt == nullptr) {
        return;
    }
    vl_sift_set_peak_thresh(filt, cfg.peak_thresh);
    vl_sift_set_edge_thresh(filt, cfg.edge_thresh);

    std::vector<SiftKeypoint> candidates;
    candidates.reserve(kSiftCandidateReserve);

    const float ux_scale = static_cast<float>(width) / static_cast<float>(gw);
    const float vy_scale = static_cast<float>(height) / static_cast<float>(gh);

    int oct_status = vl_sift_process_first_octave(filt, gray.data());
    while (oct_status != VL_ERR_EOF) {
        vl_sift_detect(filt);
        const VlSiftKeypoint* kps = vl_sift_get_keypoints(filt);
        const int nk = vl_sift_get_nkeypoints(filt);
        for (int i = 0; i < nk; ++i) {
            double angles[kSiftMaxOrientations];
            const int nangles = vl_sift_calc_keypoint_orientations(filt, angles, &kps[i]);
            for (int a = 0; a < nangles; ++a) {
                vl_sift_pix raw_desc[kSiftDescriptorDim];
                vl_sift_calc_keypoint_descriptor(filt, raw_desc, &kps[i], angles[a]);

                // RootSIFT: L1 normalize -> sqrt -> L2 normalize -> uint8 quantization
                double l1 = 0.0;
                for (int d = 0; d < kSiftDescriptorDim; ++d) {
                    l1 += std::max(0.0, static_cast<double>(raw_desc[d]));
                }
                if (l1 <= kNormEps) {
                    continue;
                }
                double root_vals[kSiftDescriptorDim];
                double l2_sq = 0.0;
                for (int d = 0; d < kSiftDescriptorDim; ++d) {
                    const double v = std::sqrt(std::max(0.0, static_cast<double>(raw_desc[d])) / l1);
                    root_vals[d] = v;
                    l2_sq += v * v;
                }
                const double inv_l2 = (l2_sq > kNormEps) ? (1.0 / std::sqrt(l2_sq)) : 0.0;

                SiftKeypoint skp;
                skp.u = kps[i].x * ux_scale;
                skp.v = kps[i].y * vy_scale;
                skp.scale = kps[i].sigma * ux_scale;
                skp.depth_weight = 0.0f;
                for (int d = 0; d < kSiftDescriptorDim; ++d) {
                    const int q = static_cast<int>(std::lround(kRootSiftQuantScale * root_vals[d] * inv_l2));
                    skp.desc[d] = static_cast<uint8_t>(std::clamp(q, 0, 255));
                }
                candidates.push_back(skp);
            }
        }
        oct_status = vl_sift_process_next_octave(filt);
    }

    vl_sift_delete(filt);

    // 4x4 spatial grid bucketing so SIFT matches spread across the entire frame
    if (static_cast<int>(candidates.size()) > max_keypoints) {
        constexpr int kGrid = 4;
        constexpr int kCells = kGrid * kGrid;
        std::array<std::vector<SiftKeypoint>, kCells> buckets;
        for (const auto& kp : candidates) {
            const int cx = std::clamp(static_cast<int>(kp.u * kGrid / std::max(1, width)), 0, kGrid - 1);
            const int cy = std::clamp(static_cast<int>(kp.v * kGrid / std::max(1, height)), 0, kGrid - 1);
            buckets[static_cast<size_t>(cy * kGrid + cx)].push_back(kp);
        }

        const size_t per_cell_cap = static_cast<size_t>(std::max(1, max_keypoints / kCells));
        std::vector<SiftKeypoint> selected;
        selected.reserve(static_cast<size_t>(max_keypoints));
        std::vector<SiftKeypoint> leftover;
        leftover.reserve(candidates.size());

        for (auto& cell : buckets) {
            std::sort(cell.begin(), cell.end(), [](const SiftKeypoint& a, const SiftKeypoint& b) {
                return a.scale > b.scale;
            });
            const size_t take = std::min(cell.size(), per_cell_cap);
            selected.insert(selected.end(), cell.begin(), cell.begin() + static_cast<ptrdiff_t>(take));
            if (cell.size() > take) {
                leftover.insert(leftover.end(), cell.begin() + static_cast<ptrdiff_t>(take), cell.end());
            }
        }

        if (static_cast<int>(selected.size()) < max_keypoints && !leftover.empty()) {
            const size_t need = static_cast<size_t>(max_keypoints) - selected.size();
            if (leftover.size() > need) {
                std::nth_element(
                    leftover.begin(),
                    leftover.begin() + static_cast<ptrdiff_t>(need),
                    leftover.end(),
                    [](const SiftKeypoint& a, const SiftKeypoint& b) {
                        return a.scale > b.scale;
                    });
                leftover.resize(need);
            }
            selected.insert(selected.end(), leftover.begin(), leftover.end());
        }
        out_keypoints = std::move(selected);
    } else {
        out_keypoints = std::move(candidates);
    }
}


void ExtractSiftFeatures(
    const MetricKeyframe& keyframe,
    Intrinsics& out_intrinsics,
    std::vector<SiftKeypoint>& out_keypoints,
    int max_sift_dim,
    int max_keypoints) {
    out_keypoints.clear();
    out_intrinsics = keyframe.depth_intrinsics;

    const SiftFeatureConfig cfg{};
    const int w = keyframe.depth_intrinsics.width;
    const int h = keyframe.depth_intrinsics.height;
    if (w < cfg.min_image_dim || h < cfg.min_image_dim ||
        keyframe.depth_intrinsics.fx <= 0.0f ||
        keyframe.depth_intrinsics.fy <= 0.0f ||
        keyframe.rgb_aligned.size() != static_cast<size_t>(w) * static_cast<size_t>(h) * 3u ||
        keyframe.metric_depth_m.size() != static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return;
    }

    ExtractSiftKeypoints2D(
        keyframe.rgb_aligned.data(),
        w,
        h,
        out_keypoints,
        max_sift_dim,
        max_keypoints);
    PopulateSiftKeypointDepths(keyframe, out_keypoints);
}

std::vector<std::pair<size_t, size_t>> MatchSiftFeatures(
    const std::vector<SiftKeypoint>& kps_i,
    const std::vector<SiftKeypoint>& kps_j,
    float lowe_ratio) {
    std::vector<std::pair<size_t, size_t>> matches;
    if (kps_i.size() < 2 || kps_j.size() < 2) {
        return matches;
    }

    const float ratio_sq = lowe_ratio * lowe_ratio;
    auto desc_dist_sq = [](const std::array<uint8_t, kSiftDescriptorDim>& a,
                           const std::array<uint8_t, kSiftDescriptorDim>& b) -> int32_t {
        int32_t sum = 0;
        for (size_t d = 0; d < kSiftDescriptorDim; ++d) {
            const int32_t diff = static_cast<int32_t>(a[d]) - static_cast<int32_t>(b[d]);
            sum += diff * diff;
        }
        return sum;
    };

    const size_t ni = kps_i.size();
    const size_t nj = kps_j.size();
    std::vector<int> best_j_for_i(ni, -1);

    for (size_t i = 0; i < ni; ++i) {
        int32_t best1 = std::numeric_limits<int32_t>::max();
        int32_t best2 = std::numeric_limits<int32_t>::max();
        int best_j = -1;
        for (size_t j = 0; j < nj; ++j) {
            const int32_t dist = desc_dist_sq(kps_i[i].desc, kps_j[j].desc);
            if (dist < best1) {
                best2 = best1;
                best1 = dist;
                best_j = static_cast<int>(j);
            } else if (dist < best2) {
                best2 = dist;
            }
        }
        if (best_j >= 0 && best2 > 0 && static_cast<float>(best1) < ratio_sq * static_cast<float>(best2)) {
            best_j_for_i[i] = best_j;
        }
    }

    std::vector<int> best_i_for_j(nj, -1);
    for (size_t j = 0; j < nj; ++j) {
        int32_t best1 = std::numeric_limits<int32_t>::max();
        int best_i = -1;
        for (size_t i = 0; i < ni; ++i) {
            const int32_t dist = desc_dist_sq(kps_i[i].desc, kps_j[j].desc);
            if (dist < best1) {
                best1 = dist;
                best_i = static_cast<int>(i);
            }
        }
        best_i_for_j[j] = best_i;
    }

    matches.reserve(std::min(ni, nj));
    for (size_t i = 0; i < ni; ++i) {
        const int j = best_j_for_i[i];
        if (j >= 0 && best_i_for_j[static_cast<size_t>(j)] == static_cast<int>(i)) {
            matches.emplace_back(i, static_cast<size_t>(j));
        }
    }
    return matches;
}

}  // namespace pocketscan

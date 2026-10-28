#include "metric_depth_aligner.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace pocketscan {

void MetricDepthAligner::Reset() {
    has_prior_ = false;
    prev_s_ = 1.0f;
    prev_t_ = 0.0f;
    consecutive_prior_fallbacks_ = 0;
    scale_history_.clear();
}

float MetricDepthAligner::GetRunningMedianScale() const {
    if (scale_history_.empty()) {
        return prev_s_;
    }
    std::vector<float> sorted = scale_history_;
    const size_t mid = sorted.size() / 2;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<ptrdiff_t>(mid), sorted.end());
    if (sorted.size() % 2 == 1) {
        return sorted[mid];
    }
    const float upper = sorted[mid];
    const auto max_lower_it = std::max_element(sorted.begin(), sorted.begin() + static_cast<ptrdiff_t>(mid));
    return 0.5f * (*max_lower_it + upper);
}

float MetricDepthAligner::BilinearSample(
    const float* img,
    int width,
    int height,
    float u,
    float v) {
    if (img == nullptr || width <= 0 || height <= 0) {
        return 0.0f;
    }

    const float u_clamped = std::clamp(u, 0.0f, static_cast<float>(width - 1));
    const float v_clamped = std::clamp(v, 0.0f, static_cast<float>(height - 1));

    const int u0 = static_cast<int>(std::floor(u_clamped));
    const int v0 = static_cast<int>(std::floor(v_clamped));
    const int u1 = std::min(u0 + 1, width - 1);
    const int v1 = std::min(v0 + 1, height - 1);

    const float wu = u_clamped - static_cast<float>(u0);
    const float wv = v_clamped - static_cast<float>(v0);

    const float p00 = img[v0 * width + u0];
    const float p10 = img[v0 * width + u1];
    const float p01 = img[v1 * width + u0];
    const float p11 = img[v1 * width + u1];

    const float top = (1.0f - wu) * p00 + wu * p10;
    const float bot = (1.0f - wu) * p01 + wu * p11;
    return (1.0f - wv) * top + wv * bot;
}

std::vector<Correspondence> MetricDepthAligner::BuildCorrespondences(
    const float* pred_disparity,
    int width,
    int height,
    const Intrinsics& scaled_K,
    const Eigen::Matrix4f& T_wc,
    const std::vector<Eigen::Vector4f>& world_points,
    const uint16_t* raw_depth_mm,
    const uint8_t* raw_depth_conf,
    int raw_depth_w,
    int raw_depth_h) {
    std::vector<Correspondence> corrs;
    if (pred_disparity == nullptr || width <= 2 || height <= 2) {
        return corrs;
    }

    corrs.reserve(world_points.size() + 64u);

    // Rigid SE(3) inverse T_cw = (T_wc)^(-1)
    const Eigen::Matrix3f R_wc = T_wc.block<3, 3>(0, 0);
    const Eigen::Vector3f t_wc = T_wc.block<3, 1>(0, 3);
    const Eigen::Matrix3f R_cw = R_wc.transpose();
    const Eigen::Vector3f t_cw = -R_cw * t_wc;

    // 1. Project ARCore 3D world feature points into current CV camera frame
    for (const auto& pt_w : world_points) {
        const float confidence = pt_w.w();
        if (confidence < kMinPointConfidence ||
            !std::isfinite(pt_w.x()) ||
            !std::isfinite(pt_w.y()) ||
            !std::isfinite(pt_w.z())) {
            continue;
        }

        const Eigen::Vector3f p_c = R_cw * pt_w.head<3>() + t_cw;
        const float z_c = p_c.z();
        if (z_c < kMinValidDepthM || z_c > kMaxValidDepthM) {
            continue;
        }

        const float u = (scaled_K.fx * p_c.x() / z_c) + scaled_K.cx;
        const float v = (scaled_K.fy * p_c.y() / z_c) + scaled_K.cy;

        if (u >= 1.0f && u < static_cast<float>(width - 2) &&
            v >= 1.0f && v < static_cast<float>(height - 2)) {
            const float d_pred = BilinearSample(pred_disparity, width, height, u, v);
            if (std::isfinite(d_pred) && d_pred > 1e-6f) {
                corrs.push_back({d_pred, 1.0f / z_c, confidence});
            }
        }
    }

    // 2. Append strided 16x16 high-confidence (>= 200/255) ArRawDepth 16-bit anchors
    if (raw_depth_mm != nullptr && raw_depth_conf != nullptr &&
        raw_depth_w > 0 && raw_depth_h > 0) {
        const int step_x = (raw_depth_w >= 64) ? kRawDepthGridStride : std::max(1, raw_depth_w / 4);
        const int step_y = (raw_depth_h >= 64) ? kRawDepthGridStride : std::max(1, raw_depth_h / 4);

        for (int r = step_y / 2; r < raw_depth_h; r += step_y) {
            for (int c = step_x / 2; c < raw_depth_w; c += step_x) {
                const size_t raw_idx =
                    static_cast<size_t>(r) * static_cast<size_t>(raw_depth_w) + static_cast<size_t>(c);
                const uint8_t conf = raw_depth_conf[raw_idx];
                if (conf < kMinRawDepthConfidence) {
                    continue;
                }

                const uint16_t depth_mm = raw_depth_mm[raw_idx];
                const float z_raw = static_cast<float>(depth_mm) * 1e-3f;
                if (z_raw < kMinValidDepthM || z_raw > kMaxValidDepthM) {
                    continue;
                }

                const float u =
                    (static_cast<float>(c) + 0.5f) * static_cast<float>(width) /
                        static_cast<float>(raw_depth_w) -
                    0.5f;
                const float v =
                    (static_cast<float>(r) + 0.5f) * static_cast<float>(height) /
                        static_cast<float>(raw_depth_h) -
                    0.5f;

                if (u >= 1.0f && u < static_cast<float>(width - 2) &&
                    v >= 1.0f && v < static_cast<float>(height - 2)) {
                    const float d_pred = BilinearSample(pred_disparity, width, height, u, v);
                    if (std::isfinite(d_pred) && d_pred > 1e-6f) {
                        const float w = static_cast<float>(conf) / 255.0f;
                        corrs.push_back({d_pred, 1.0f / z_raw, w});
                    }
                }
            }
        }
    }

    return corrs;
}

std::pair<float, float> MetricDepthAligner::ComputeRansacWarmStart(
    const std::vector<Correspondence>& corrs,
    bool has_prior,
    float prior_s,
    float prior_t) {
    float best_s = has_prior ? prior_s : 1.0f;
    float best_t = has_prior ? prior_t : 0.0f;
    float best_loss = std::numeric_limits<float>::infinity();

    auto evaluate_loss = [&](float cand_s, float cand_t) -> float {
        if (!std::isfinite(cand_s) || !std::isfinite(cand_t) || cand_s <= kMinPhysicalScale) {
            return std::numeric_limits<float>::infinity();
        }
        float total_loss = 0.0f;
        for (const auto& c : corrs) {
            const float res = std::abs(cand_s * c.d_pred + cand_t - c.d_metric);
            // Truncated L1 / Huber-like RANSAC consensus cost
            total_loss += c.weight * std::min(res, kHuberDeltaInvM);
        }
        return total_loss;
    };

    if (has_prior) {
        best_loss = evaluate_loss(prior_s, prior_t);
    }

    const size_t n = corrs.size();
    const size_t stride = std::max<size_t>(1, n / 24);
    for (size_t i = 0; i < n; i += stride) {
        for (size_t j = i + 1; j < n; j += stride) {
            const float dd = corrs[j].d_pred - corrs[i].d_pred;
            if (std::abs(dd) < 1e-5f) {
                continue;
            }
            const float cand_s = (corrs[j].d_metric - corrs[i].d_metric) / dd;
            if (cand_s <= kMinPhysicalScale || !std::isfinite(cand_s)) {
                continue;
            }
            const float cand_t = corrs[i].d_metric - cand_s * corrs[i].d_pred;
            const float loss = evaluate_loss(cand_s, cand_t);
            if (loss < best_loss) {
                best_loss = loss;
                best_s = cand_s;
                best_t = cand_t;
            }
        }
    }

    return {best_s, best_t};
}

ScaleShiftResult MetricDepthAligner::SolveScaleAndShift(
    const std::vector<Correspondence>& corrs) {
    // Low-correspondence handling: reuse stable temporal prior for at most 2 consecutive frames
    if (corrs.size() < kMinCorrespondences) {
        if (has_prior_ && consecutive_prior_fallbacks_ < kMaxConsecutivePriorFallbacks) {
            ++consecutive_prior_fallbacks_;
            return {prev_s_, prev_t_, true, corrs.size()};
        }
        return {1.0f, 0.0f, false, corrs.size()};
    }

    // 1. 2-Point RANSAC warm-start to resist >= 25% gross outliers
    auto [s, t] = ComputeRansacWarmStart(corrs, has_prior_, prev_s_, prev_t_);

    // 2. 5-Iteration 2x2 Weighted IRLS with Huber Loss (delta = 0.15 m^-1)
    for (int iter = 0; iter < kIrlsIterations; ++iter) {
        Eigen::Matrix2f A = Eigen::Matrix2f::Zero();
        Eigen::Vector2f b = Eigen::Vector2f::Zero();

        for (const auto& c : corrs) {
            float w = c.weight;
            const float residual = std::abs(s * c.d_pred + t - c.d_metric);
            if (residual > 3.0f * kHuberDeltaInvM) {
                // Gross outlier beyond 3*delta from RANSAC/IRLS consensus
                const float ratio = kHuberDeltaInvM / residual;
                w *= ratio * ratio * ratio;
            } else if (residual > kHuberDeltaInvM) {
                w *= (kHuberDeltaInvM / residual);
            }

            A(0, 0) += w * c.d_pred * c.d_pred;
            A(0, 1) += w * c.d_pred;
            A(1, 0) += w * c.d_pred;
            A(1, 1) += w;

            b(0) += w * c.d_pred * c.d_metric;
            b(1) += w * c.d_metric;
        }

        // Weak temporal regularization (lambda_temp = 0.5) when a valid prior exists
        if (has_prior_) {
            A(0, 0) += kTemporalRegLambda;
            A(1, 1) += kTemporalRegLambda;
            b(0) += kTemporalRegLambda * prev_s_;
            b(1) += kTemporalRegLambda * prev_t_;
        }

        const Eigen::Vector2f sol = A.ldlt().solve(b);
        s = sol(0);
        t = sol(1);
    }

    // 3. Validate physical scale constraints:
    //    - Reject if s <= 1e-5 or non-finite
    //    - Reject if s jumps by > 2.5x relative to the running median scale
    if (!std::isfinite(s) || !std::isfinite(t) || s <= kMinPhysicalScale) {
        return {s, t, false, corrs.size()};
    }

    if (!scale_history_.empty()) {
        const float median_s = GetRunningMedianScale();
        if (median_s > kMinPhysicalScale) {
            if (s > kMaxScaleJumpRatio * median_s || s < (median_s / kMaxScaleJumpRatio)) {
                return {s, t, false, corrs.size()};
            }
        }
    }

    prev_s_ = s;
    prev_t_ = t;
    has_prior_ = true;
    consecutive_prior_fallbacks_ = 0;
    scale_history_.push_back(s);

    return {s, t, true, corrs.size()};
}

void MetricDepthAligner::RecoverMetricDepth(
    const float* pred_disparity,
    int width,
    int height,
    float scale,
    float shift,
    float* out_metric_depth) {
    if (pred_disparity == nullptr || out_metric_depth == nullptr || width <= 0 || height <= 0) {
        return;
    }

    const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < total_pixels; ++i) {
        const float d_hat = pred_disparity[i];
        if (!std::isfinite(d_hat) || d_hat <= 0.0f) {
            out_metric_depth[i] = 0.0f;
            continue;
        }
        const float inv_z = std::max(scale * d_hat + shift, kMinRecoveredInvDepthM);
        out_metric_depth[i] = 1.0f / inv_z;
    }
}

void MetricDepthAligner::ApplySobelSilhouetteMask(
    float* depth_map,
    int width,
    int height,
    float max_grad_m_per_px) {
    if (depth_map == nullptr || width < 3 || height < 3) {
        return;
    }

    const std::vector<float> src(
        depth_map,
        depth_map + static_cast<size_t>(width) * static_cast<size_t>(height));
    const float max_grad_sq = max_grad_m_per_px * max_grad_m_per_px;

#pragma omp parallel for schedule(static)
    for (int v = 1; v < height - 1; ++v) {
        for (int u = 1; u < width - 1; ++u) {
            const int idx = v * width + u;
            if (src[idx] <= 0.0f) {
                continue;
            }

            const float z00 = src[(v - 1) * width + (u - 1)];
            const float z10 = src[(v - 1) * width + u];
            const float z20 = src[(v - 1) * width + (u + 1)];
            const float z01 = src[v * width + (u - 1)];
            const float z21 = src[v * width + (u + 1)];
            const float z02 = src[(v + 1) * width + (u - 1)];
            const float z12 = src[(v + 1) * width + u];
            const float z22 = src[(v + 1) * width + (u + 1)];

            if (z00 <= 0.0f || z10 <= 0.0f || z20 <= 0.0f ||
                z01 <= 0.0f || z21 <= 0.0f ||
                z02 <= 0.0f || z12 <= 0.0f || z22 <= 0.0f) {
                depth_map[idx] = 0.0f;
                continue;
            }

            // Normalized 3x3 Sobel gradient in meters/pixel
            const float grad_u = 0.125f * ((z20 + 2.0f * z21 + z22) - (z00 + 2.0f * z01 + z02));
            const float grad_v = 0.125f * ((z02 + 2.0f * z12 + z22) - (z00 + 2.0f * z10 + z20));
            const float grad_mag_sq = grad_u * grad_u + grad_v * grad_v;

            if (grad_mag_sq > max_grad_sq) {
                depth_map[idx] = 0.0f;
            }
        }
    }
}

void MetricDepthAligner::ApplyJointBilateralFilter(
    const float* in_depth,
    const uint8_t* guide_rgb,
    int width,
    int height,
    float* out_depth) {
    if (in_depth == nullptr || out_depth == nullptr || width <= 0 || height <= 0) {
        return;
    }

    // Support in-place filtering safely
    std::vector<float> src_copy;
    const float* src = in_depth;
    if (in_depth == out_depth) {
        src_copy.assign(
            in_depth,
            in_depth + static_cast<size_t>(width) * static_cast<size_t>(height));
        src = src_copy.data();
    }

    // Precompute 5x5 spatial Gaussian kernel (sigma_s = 2.0 px)
    constexpr int kDiameter = 2 * kBilateralRadius + 1;
    float spatial_weights[kDiameter][kDiameter];
    constexpr float kInvTwoSigmaSpatialSq =
        1.0f / (2.0f * kBilateralSigmaSpatialPx * kBilateralSigmaSpatialPx);
    for (int dv = -kBilateralRadius; dv <= kBilateralRadius; ++dv) {
        for (int du = -kBilateralRadius; du <= kBilateralRadius; ++du) {
            const float dist_sq = static_cast<float>(du * du + dv * dv);
            spatial_weights[dv + kBilateralRadius][du + kBilateralRadius] =
                std::exp(-dist_sq * kInvTwoSigmaSpatialSq);
        }
    }

    constexpr float kInvTwoSigmaDepthSq =
        1.0f / (2.0f * kBilateralSigmaDepthM * kBilateralSigmaDepthM);
    constexpr float kInvTwoSigmaColorSq =
        1.0f / (2.0f * kBilateralSigmaColor * kBilateralSigmaColor);
    constexpr float kInv255 = 1.0f / 255.0f;

#pragma omp parallel for schedule(static)
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const int center_idx = v * width + u;
            const float z_center = src[center_idx];
            if (z_center <= 0.0f || !std::isfinite(z_center)) {
                out_depth[center_idx] = 0.0f;
                continue;
            }

            float r0 = 0.0f;
            float g0 = 0.0f;
            float b0 = 0.0f;
            if (guide_rgb != nullptr) {
                const uint8_t* rgb_c = guide_rgb + center_idx * 3;
                r0 = static_cast<float>(rgb_c[0]) * kInv255;
                g0 = static_cast<float>(rgb_c[1]) * kInv255;
                b0 = static_cast<float>(rgb_c[2]) * kInv255;
            }

            float weighted_sum = 0.0f;
            float weight_total = 0.0f;

            const int dv_min = std::max(-kBilateralRadius, -v);
            const int dv_max = std::min(kBilateralRadius, height - 1 - v);
            const int du_min = std::max(-kBilateralRadius, -u);
            const int du_max = std::min(kBilateralRadius, width - 1 - u);

            for (int dv = dv_min; dv <= dv_max; ++dv) {
                const int nv = v + dv;
                for (int du = du_min; du <= du_max; ++du) {
                    const int nu = u + du;
                    const int n_idx = nv * width + nu;
                    const float z_n = src[n_idx];
                    if (z_n <= 0.0f || !std::isfinite(z_n)) {
                        continue;
                    }

                    const float w_s =
                        spatial_weights[dv + kBilateralRadius][du + kBilateralRadius];
                    const float dz = z_n - z_center;
                    float exp_arg = -(dz * dz) * kInvTwoSigmaDepthSq;

                    if (guide_rgb != nullptr) {
                        const uint8_t* rgb_n = guide_rgb + n_idx * 3;
                        const float dr = static_cast<float>(rgb_n[0]) * kInv255 - r0;
                        const float dg = static_cast<float>(rgb_n[1]) * kInv255 - g0;
                        const float db = static_cast<float>(rgb_n[2]) * kInv255 - b0;
                        const float color_dist_sq = dr * dr + dg * dg + db * db;
                        exp_arg -= color_dist_sq * kInvTwoSigmaColorSq;
                    }

                    if (exp_arg < -9.0f) {
                        continue;
                    }

                    const float w = w_s * std::exp(exp_arg);
                    weighted_sum += w * z_n;
                    weight_total += w;
                }
            }

            out_depth[center_idx] = (weight_total > 1e-8f) ? (weighted_sum / weight_total) : z_center;
        }
    }
}

void MetricDepthAligner::ApplyScaleShiftAndMaskEdges(
    const float* pred_disparity,
    int width,
    int height,
    float scale,
    float shift,
    float* out_metric_depth,
    const uint8_t* guide_rgb) {
    if (pred_disparity == nullptr || out_metric_depth == nullptr || width <= 0 || height <= 0) {
        return;
    }

    RecoverMetricDepth(pred_disparity, width, height, scale, shift, out_metric_depth);
    ApplySobelSilhouetteMask(out_metric_depth, width, height, kMaxSilhouetteGradientMetersPerPx);
    ApplyJointBilateralFilter(out_metric_depth, guide_rgb, width, height, out_metric_depth);
}

ScaleShiftResult MetricDepthAligner::AlignDisparityToMetricDepth(
    const float* pred_disparity,
    int width,
    int height,
    const Intrinsics& scaled_K,
    const Eigen::Matrix4f& T_wc,
    const std::vector<Eigen::Vector4f>& world_points,
    float* out_metric_depth,
    const uint8_t* guide_rgb,
    const uint16_t* raw_depth_mm,
    const uint8_t* raw_depth_conf,
    int raw_depth_w,
    int raw_depth_h) {
    if (pred_disparity == nullptr || out_metric_depth == nullptr || width <= 0 || height <= 0) {
        return {1.0f, 0.0f, false, 0};
    }

    const std::vector<Correspondence> corrs = BuildCorrespondences(
        pred_disparity,
        width,
        height,
        scaled_K,
        T_wc,
        world_points,
        raw_depth_mm,
        raw_depth_conf,
        raw_depth_w,
        raw_depth_h);

    const ScaleShiftResult res = SolveScaleAndShift(corrs);
    if (!res.valid) {
        std::fill(
            out_metric_depth,
            out_metric_depth + static_cast<size_t>(width) * static_cast<size_t>(height),
            0.0f);
        return res;
    }

    ApplyScaleShiftAndMaskEdges(
        pred_disparity,
        width,
        height,
        res.scale,
        res.shift,
        out_metric_depth,
        guide_rgb);

    return res;
}

ScaleShiftResult MetricDepthAligner::AlignKeyframePacket(
    const KeyframePacket& packet,
    const float* pred_disparity,
    const uint8_t* resized_rgb,
    int depth_w,
    int depth_h,
    MetricKeyframe& out_metric_keyframe) {
    out_metric_keyframe.frame_id = packet.frame_id;
    out_metric_keyframe.timestamp_ns = packet.timestamp_ns;
    out_metric_keyframe.T_wc = packet.T_wc;
    out_metric_keyframe.depth_intrinsics = packet.cpu_intrinsics.ScaleTo(depth_w, depth_h);

    const size_t num_pixels = static_cast<size_t>(depth_w) * static_cast<size_t>(depth_h);
    if (resized_rgb != nullptr) {
        out_metric_keyframe.rgb_aligned.assign(resized_rgb, resized_rgb + num_pixels * 3u);
    } else {
        out_metric_keyframe.rgb_aligned.clear();
    }
    out_metric_keyframe.metric_depth_m.resize(num_pixels, 0.0f);

    const uint16_t* raw_mm_ptr =
        packet.raw_depth_mm.empty() ? nullptr : packet.raw_depth_mm.data();
    const uint8_t* raw_conf_ptr =
        packet.raw_depth_conf.empty() ? nullptr : packet.raw_depth_conf.data();

    return AlignDisparityToMetricDepth(
        pred_disparity,
        depth_w,
        depth_h,
        out_metric_keyframe.depth_intrinsics,
        packet.T_wc,
        packet.world_pts,
        out_metric_keyframe.metric_depth_m.data(),
        resized_rgb,
        raw_mm_ptr,
        raw_conf_ptr,
        packet.raw_depth_w,
        packet.raw_depth_h);
}

}  // namespace pocketscan

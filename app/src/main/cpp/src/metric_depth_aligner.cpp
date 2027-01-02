#include "metric_depth_aligner.h"
#include "pocketscan_log.h"

#define LOGI(...) POCKETSCAN_LOGI("PocketScanAligner", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanAligner", __VA_ARGS__)
#define LOGE(...) POCKETSCAN_LOGE("PocketScanAligner", __VA_ARGS__)

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace pocketscan {

namespace {

constexpr float kMinMaxValidDepthM = 0.50f;
constexpr float kMaxValidDepthM = 10.0f;
constexpr float kMaxRecoveredDepthCeilingM = 12.0f;
constexpr float kDefaultRecoveredDepthMarginM = 0.50f;
constexpr float kMinMinValidDepthM = 0.02f;
constexpr float kMaxMinValidDepthM = 2.0f;
constexpr float kAffineChangeEps = 1e-4f;
constexpr float kCorrEdgeGradRelScale = 0.12f;
constexpr float kRawDepthAspectRatioHi = 1.01f;
constexpr float kRawDepthAspectRatioLo = 0.99f;
constexpr int kMinRawDepthGridDim = 64;
constexpr size_t kRansacTargetPairs = 24;
constexpr double kTemporalAlphaMult = 3.0;
constexpr double kTemporalBetaMult = 0.5;
constexpr double kLowSpreadRelThresh = 0.18;
constexpr double kLowSpreadRelFloor = 0.03;
constexpr double kLowSpreadAlphaWeight = 0.20;
constexpr double kLowSpreadAlphaMaxMult = 16.0;
constexpr double kLowSpreadBetaWeight = 0.05;
constexpr size_t kScaleTransitionMinCorrs = 32;
constexpr double kScaleTransitionMinInlierFrac = 0.70;
constexpr double kScaleTransitionMaxRelErr = 0.08;
constexpr int kMaxConsecutiveScaleJumpRejects = 3;
constexpr int kTiltMaxIrlsIters = 4;
constexpr double kTiltLossAcceptRatio = 0.98;
constexpr int kWarpMaxIrlsIters = 5;
constexpr double kWarpLossAcceptRatio = 0.98;
constexpr double kWarpMinLossWeightRatio = 1e-5;
constexpr double kWarpRelDepthHuberFrac = 0.08;
constexpr double kWarpRelWeightMin = 0.25;
constexpr double kWarpRelWeightMax = 4.0;
constexpr double kWarpMinRbfSigma = 0.05;
constexpr double kWarpDispPercentileLo = 0.02;
constexpr double kWarpDispPercentileHi = 0.98;
constexpr int kBilateralMaxRadius = 4;
constexpr float kBilateralMinExpArg = -9.0f;
constexpr int kSurfaceBendMaxIters = 30;
constexpr float kSurfaceBendLumaR = 0.299f;
constexpr float kSurfaceBendLumaG = 0.587f;
constexpr float kSurfaceBendLumaB = 0.114f;
constexpr float kSurfaceBendMinColDeg = 5.0f;
constexpr float kSurfaceBendColSpanDeg = 25.0f;
constexpr float kSurfaceBendColSlope = 10.0f;
constexpr float kSurfaceBendColScale = 40.0f;
constexpr float kSurfaceBendFlatScale = 30.0f;
constexpr float kSurfaceBendAnchorScale = 6.0f;
constexpr float kRampTrimMinTolM = 0.015f;
constexpr float kRampTrimRelTol = 0.022f;
constexpr size_t kMaxPropagatedPrevKfCorrs = 64;
constexpr float kPrevKfFallbackWeight = 0.25f;
constexpr int kAlignConfWarpDofMinCorrs = 20;
constexpr int kAlignConfWarpDofParams = 18;
constexpr float kAlignConfAnchorNorm = 32.0f;
constexpr float kAlignConfMinAnchorFactor = 0.40f;
constexpr float kAlignConfRelErrSigma = 0.060f;
constexpr float kAlignConfMinScore = 0.02f;

}  // namespace

void MetricDepthAligner::SetMaxDepthRangeM(
    float max_valid_depth_m,
    float max_recovered_depth_m) {
    max_valid_depth_m_ = std::clamp(max_valid_depth_m, kMinMaxValidDepthM, kMaxValidDepthM);
    max_recovered_depth_m_ = (max_recovered_depth_m > max_valid_depth_m_)
        ? std::min(max_recovered_depth_m, kMaxRecoveredDepthCeilingM)
        : (max_valid_depth_m_ + kDefaultRecoveredDepthMarginM);
    config_.max_valid_depth_m = max_valid_depth_m_;
    config_.max_recovered_depth_m = max_recovered_depth_m_;
}

void MetricDepthAligner::SetConfig(const MetricDepthAlignerConfig& config) {
    config_ = config;
    config_.min_valid_depth_m = std::clamp(config_.min_valid_depth_m, kMinMinValidDepthM, kMaxMinValidDepthM);
    SetMaxDepthRangeM(config_.max_valid_depth_m, config_.max_recovered_depth_m);
}

void MetricDepthAligner::Reset() {
    has_prior_ = false;
    prev_s_ = 1.0f;
    prev_t_ = 0.0f;
    consecutive_prior_fallbacks_ = 0;
    consecutive_scale_jump_rejects_ = 0;
    scale_history_.clear();

    std::lock_guard<std::mutex> lock(ref_mutex_);
    has_ref_keyframe_ = false;
    ref_T_wc_ = Eigen::Matrix4f::Identity();
    ref_K_ = {};
    ref_depth_m_.clear();
}

void MetricDepthAligner::UpdateReferenceKeyframePose(
    const Eigen::Matrix4f& T_wc,
    float affine_a,
    float affine_b) {
    std::lock_guard<std::mutex> lock(ref_mutex_);
    if (!has_ref_keyframe_) {
        return;
    }
    ref_T_wc_ = T_wc;
    if (std::abs(affine_a - 1.0f) > kAffineChangeEps || std::abs(affine_b) > kAffineChangeEps) {
        const float min_valid = config_.min_valid_depth_m;
        const float max_rec = std::max(kMinMaxValidDepthM, max_recovered_depth_m_);
        const float min_inv_depth = 1.0f / max_rec;
        for (float& z : ref_depth_m_) {
            if (z >= min_valid && z <= max_rec) {
                const float d_new = affine_a * (1.0f / z) + affine_b;
                z = (d_new > min_inv_depth)
                        ? std::clamp(1.0f / d_new, min_valid, max_rec)
                        : 0.0f;
            }
        }
    }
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
    int raw_depth_h,
    float max_valid_depth_m,
    int raw_depth_grid_stride,
    float min_valid_depth_m) {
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
    int rej_conf = 0, rej_depth = 0, rej_bounds = 0;
    for (const auto& pt_w : world_points) {
        const float confidence = pt_w.w();
        if (confidence < kDefaultMinPointConfidence ||
            !std::isfinite(pt_w.x()) ||
            !std::isfinite(pt_w.y()) ||
            !std::isfinite(pt_w.z())) {
            ++rej_conf;
            continue;
        }

        const Eigen::Vector3f p_c = R_cw * pt_w.head<3>() + t_cw;
        const float z_c = p_c.z();
        if (z_c < min_valid_depth_m || z_c > max_valid_depth_m) {
            ++rej_depth;
            continue;
        }

        const float u = (scaled_K.fx * p_c.x() / z_c) + scaled_K.cx;
        const float v = (scaled_K.fy * p_c.y() / z_c) + scaled_K.cy;

        if (u >= 1.0f && u < static_cast<float>(width - 2) &&
            v >= 1.0f && v < static_cast<float>(height - 2)) {
            const float d_pred = BilinearSample(pred_disparity, width, height, u, v);
            if (std::isfinite(d_pred) && d_pred > 1e-6f) {
                const float d_xp = BilinearSample(pred_disparity, width, height, u + 1.0f, v);
                const float d_xm = BilinearSample(pred_disparity, width, height, u - 1.0f, v);
                const float d_yp = BilinearSample(pred_disparity, width, height, u, v + 1.0f);
                const float d_ym = BilinearSample(pred_disparity, width, height, u, v - 1.0f);
                const float gx = 0.5f * (d_xp - d_xm);
                const float gy = 0.5f * (d_yp - d_ym);
                const float d_ref = std::max(std::min({d_pred, d_xp, d_xm, d_yp, d_ym}), 1e-3f);
                const float rel_grad = std::hypot(gx, gy) / d_ref;
                const float edge_w = 1.0f / (1.0f + (rel_grad / kCorrEdgeGradRelScale) * (rel_grad / kCorrEdgeGradRelScale));
                const float u_norm = (u + 0.5f) / static_cast<float>(width) - 0.5f;
                const float v_norm = (v + 0.5f) / static_cast<float>(height) - 0.5f;
                corrs.push_back({d_pred, 1.0f / z_c, confidence * edge_w, u_norm, v_norm});
            }
        } else {
            ++rej_bounds;
        }
    }

    if (corrs.empty() && !world_points.empty()) {
        LOGW("BuildCorrespondences: %zu world_points -> 0 corrs (rej_conf=%d, rej_depth=%d, rej_bounds=%d, K={fx=%.1f, fy=%.1f, cx=%.1f, cy=%.1f, %dx%d})",
             world_points.size(), rej_conf, rej_depth, rej_bounds,
             scaled_K.fx, scaled_K.fy, scaled_K.cx, scaled_K.cy, width, height);
    }

    // 2. Append strided high-confidence ArRawDepth 16-bit anchors with aspect-preserving center-crop mapping
    if (raw_depth_mm != nullptr && raw_depth_conf != nullptr &&
        raw_depth_w > 0 && raw_depth_h > 0) {
        const int stride_base = std::max(1, raw_depth_grid_stride);
        const int step_x = (raw_depth_w >= kMinRawDepthGridDim) ? stride_base : std::max(1, raw_depth_w / 4);
        const int step_y = (raw_depth_h >= kMinRawDepthGridDim) ? stride_base : std::max(1, raw_depth_h / 4);

        const float aspect_rgb = static_cast<float>(width) / static_cast<float>(height);
        const float aspect_raw = static_cast<float>(raw_depth_w) / static_cast<float>(raw_depth_h);
        float crop_x0 = 0.0f;
        float crop_y0 = 0.0f;
        float crop_w = static_cast<float>(width);
        float crop_h = static_cast<float>(height);
        if (aspect_raw > aspect_rgb * kRawDepthAspectRatioHi) {
            crop_h = static_cast<float>(width) / aspect_raw;
            crop_y0 = 0.5f * (static_cast<float>(height) - crop_h);
        } else if (aspect_raw < aspect_rgb * kRawDepthAspectRatioLo) {
            crop_w = static_cast<float>(height) * aspect_raw;
            crop_x0 = 0.5f * (static_cast<float>(width) - crop_w);
        }

        for (int r = step_y / 2; r < raw_depth_h; r += step_y) {
            for (int c = step_x / 2; c < raw_depth_w; c += step_x) {
                const size_t raw_idx =
                    static_cast<size_t>(r) * static_cast<size_t>(raw_depth_w) + static_cast<size_t>(c);
                const uint8_t conf = raw_depth_conf[raw_idx];
                if (conf < kDefaultMinRawDepthConfidence) {
                    continue;
                }

                const uint16_t depth_mm = raw_depth_mm[raw_idx];
                const float z_raw = static_cast<float>(depth_mm) * 1e-3f;
                if (z_raw < min_valid_depth_m || z_raw > max_valid_depth_m) {
                    continue;
                }

                const float u =
                    crop_x0 +
                    (static_cast<float>(c) + 0.5f) * crop_w / static_cast<float>(raw_depth_w) -
                    0.5f;
                const float v =
                    crop_y0 +
                    (static_cast<float>(r) + 0.5f) * crop_h / static_cast<float>(raw_depth_h) -
                    0.5f;

                if (u >= 1.0f && u < static_cast<float>(width - 2) &&
                    v >= 1.0f && v < static_cast<float>(height - 2)) {
                    const float d_pred = BilinearSample(pred_disparity, width, height, u, v);
                    if (std::isfinite(d_pred) && d_pred > 1e-6f) {
                        const float d_xp = BilinearSample(pred_disparity, width, height, u + 1.0f, v);
                        const float d_xm = BilinearSample(pred_disparity, width, height, u - 1.0f, v);
                        const float d_yp = BilinearSample(pred_disparity, width, height, u, v + 1.0f);
                        const float d_ym = BilinearSample(pred_disparity, width, height, u, v - 1.0f);
                        const float gx = 0.5f * (d_xp - d_xm);
                        const float gy = 0.5f * (d_yp - d_ym);
                        const float d_ref = std::max(std::min({d_pred, d_xp, d_xm, d_yp, d_ym}), 1e-3f);
                        const float rel_grad = std::hypot(gx, gy) / d_ref;
                        const float edge_w = 1.0f / (1.0f + (rel_grad / kCorrEdgeGradRelScale) * (rel_grad / kCorrEdgeGradRelScale));
                        const float w = (static_cast<float>(conf) / 255.0f) * edge_w;
                        const float u_norm = (u + 0.5f) / static_cast<float>(width) - 0.5f;
                        const float v_norm = (v + 0.5f) / static_cast<float>(height) - 0.5f;
                        corrs.push_back({d_pred, 1.0f / z_raw, w, u_norm, v_norm});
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
    float prior_t,
    float huber_delta_inv_m,
    float min_physical_scale) {
    float best_s = has_prior ? prior_s : 1.0f;
    float best_t = has_prior ? prior_t : 0.0f;
    float best_loss = std::numeric_limits<float>::infinity();

    auto evaluate_loss = [&](float cand_s, float cand_t) -> float {
        if (!std::isfinite(cand_s) || !std::isfinite(cand_t) || cand_s <= min_physical_scale) {
            return std::numeric_limits<float>::infinity();
        }
        float total_loss = 0.0f;
        for (const auto& c : corrs) {
            const float res = std::abs(cand_s * c.d_pred + cand_t - c.d_metric);
            // Truncated L1 / Huber-like RANSAC consensus cost
            total_loss += c.weight * std::min(res, huber_delta_inv_m);
        }
        return total_loss;
    };

    if (has_prior) {
        best_loss = evaluate_loss(prior_s, prior_t);
    }

    const size_t n = corrs.size();
    const size_t stride = std::max<size_t>(1, n / kRansacTargetPairs);
    for (size_t i = 0; i < n; i += stride) {
        for (size_t j = i + 1; j < n; j += stride) {
            const float dd = corrs[j].d_pred - corrs[i].d_pred;
            if (std::abs(dd) < 1e-5f) {
                continue;
            }
            const float cand_s = (corrs[j].d_metric - corrs[i].d_metric) / dd;
            if (cand_s <= min_physical_scale || !std::isfinite(cand_s)) {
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
    // Low-correspondence handling: reuse stable temporal prior for at most max_consecutive_prior_fallbacks frames
    if (corrs.size() < config_.min_correspondences) {
        if (has_prior_ && consecutive_prior_fallbacks_ < config_.max_consecutive_prior_fallbacks) {
            ++consecutive_prior_fallbacks_;
            LOGW("Solve prior_fallback: corrs=%zu < %zu, fallbacks=%d/%d, s=%.4f, t=%.3f",
                 corrs.size(), config_.min_correspondences,
                 consecutive_prior_fallbacks_, config_.max_consecutive_prior_fallbacks,
                 prev_s_, prev_t_);
            return {prev_s_, prev_t_, true, corrs.size()};
        }
        LOGW("Solve rejected (low_corrs): corrs=%zu < %zu (has_prior=%d, fallbacks=%d)",
             corrs.size(), config_.min_correspondences,
             has_prior_ ? 1 : 0, consecutive_prior_fallbacks_);
        return {1.0f, 0.0f, false, corrs.size()};
    }

    // Check for degenerate zero-variance disparity before 2-DOF IRLS when no temporal prior exists
    if (!has_prior_) {
        float d_min = std::numeric_limits<float>::infinity();
        float d_max = -std::numeric_limits<float>::infinity();
        for (const auto& c : corrs) {
            d_min = std::min(d_min, c.d_pred);
            d_max = std::max(d_max, c.d_pred);
        }
        if ((d_max - d_min) < 1e-5f) {
            // 1 equation, 2 unknowns: fit pure scale (t = 0) instead of unstable rank-1 LDLT
            double num = 0.0;
            double den = 0.0;
            for (const auto& c : corrs) {
                const double w = static_cast<double>(c.weight);
                const double dp = static_cast<double>(c.d_pred);
                num += w * dp * static_cast<double>(c.d_metric);
                den += w * dp * dp;
            }
            const float s_only = (den > 1e-12) ? static_cast<float>(num / den) : 0.0f;
            if (!std::isfinite(s_only) || s_only <= config_.min_physical_scale) {
                LOGW("Solve rejected (zero_var_disp): s_only=%.5f (corrs=%zu)", s_only, corrs.size());
                return {s_only, 0.0f, false, corrs.size()};
            }
            prev_s_ = s_only;
            prev_t_ = 0.0f;
            has_prior_ = true;
            consecutive_prior_fallbacks_ = 0;
            scale_history_.push_back(s_only);
            LOGI("Solve pure_scale (zero_var_disp): corrs=%zu, s=%.4f, t=0.000", corrs.size(), s_only);
            return {s_only, 0.0f, true, corrs.size()};
        }
    }

    // 1. Compute weighted disparity mean and spread for scale-invariant standardized IRLS
    double sum_w0 = 0.0;
    double sum_wd = 0.0;
    for (const auto& c : corrs) {
        const double w = std::max(0.0, static_cast<double>(c.weight));
        sum_w0 += w;
        sum_wd += w * static_cast<double>(c.d_pred);
    }
    if (sum_w0 <= 1e-12) {
        LOGW("Solve rejected: zero total correspondence weight (corrs=%zu)", corrs.size());
        return {1.0f, 0.0f, false, corrs.size()};
    }
    const double mu_d = sum_wd / sum_w0;
    double sum_wvar = 0.0;
    for (const auto& c : corrs) {
        const double w = std::max(0.0, static_cast<double>(c.weight));
        const double dd = static_cast<double>(c.d_pred) - mu_d;
        sum_wvar += w * dd * dd;
    }
    double sigma_d = std::sqrt(std::max(0.0, sum_wvar / sum_w0));
    const double min_sigma = 1e-3 * std::max(1.0, std::abs(mu_d));
    if (sigma_d < min_sigma) {
        sigma_d = min_sigma;
    }

    // 2. 2-Point RANSAC warm-start to resist >= 25% gross outliers
    auto [s, t] = ComputeRansacWarmStart(
        corrs, has_prior_, prev_s_, prev_t_,
        config_.huber_delta_inv_m, config_.min_physical_scale);
    double alpha = static_cast<double>(s) * sigma_d;
    double beta = static_cast<double>(s) * mu_d + static_cast<double>(t);
    const double s_ref = has_prior_ ? static_cast<double>(GetRunningMedianScale()) : static_cast<double>(prev_s_);
    const double alpha_prev = s_ref * sigma_d;
    const double beta_prev = static_cast<double>(prev_s_) * mu_d + static_cast<double>(prev_t_);

    // 3. 5-Iteration 2x2 Weighted IRLS with Huber Loss in
    //    standardized disparity coordinates u = (d_pred - mu_d) / sigma_d (double precision).
    //    This makes temporal regularization strictly invariant to model disparity scale
    //    (e.g. MiDaS ~500 vs Depth Anything V2 ~2.5) and numerically well-conditioned.
    const double rel_spread = sigma_d / std::max(std::abs(mu_d), 1e-3);
    const double lambda_alpha = kTemporalAlphaMult * static_cast<double>(config_.temporal_reg_lambda);
    const double lambda_beta = kTemporalBetaMult * static_cast<double>(config_.temporal_reg_lambda);
    double lambda_alpha_eff = lambda_alpha;
    double lambda_beta_eff = lambda_beta;
    if (has_prior_ && rel_spread < kLowSpreadRelThresh) {
        const double ratio = kLowSpreadRelThresh / std::max(rel_spread, kLowSpreadRelFloor);
        lambda_alpha_eff = std::max(lambda_alpha, kLowSpreadAlphaWeight * sum_w0 * std::min(kLowSpreadAlphaMaxMult, ratio * ratio));
        lambda_beta_eff = std::max(lambda_beta, kLowSpreadBetaWeight * sum_w0);
    }
    const double huber_delta = static_cast<double>(config_.huber_delta_inv_m);
    for (int iter = 0; iter < config_.irls_iterations; ++iter) {
        Eigen::Matrix2d A = Eigen::Matrix2d::Zero();
        Eigen::Vector2d b = Eigen::Vector2d::Zero();

        for (const auto& c : corrs) {
            const double u = (static_cast<double>(c.d_pred) - mu_d) / sigma_d;
            const double d_m = static_cast<double>(c.d_metric);
            double w = std::max(0.0, static_cast<double>(c.weight));
            const double residual = std::abs(alpha * u + beta - d_m);
            if (residual > 3.0 * huber_delta) {
                // Gross outlier beyond 3*delta from RANSAC/IRLS consensus
                const double ratio = huber_delta / residual;
                w *= ratio * ratio * ratio;
            } else if (residual > huber_delta) {
                w *= (huber_delta / residual);
            }

            A(0, 0) += w * u * u;
            A(0, 1) += w * u;
            A(1, 0) += w * u;
            A(1, 1) += w;

            b(0) += w * u * d_m;
            b(1) += w * d_m;
        }

        // Scale-invariant temporal regularization in inverse-depth (m^-1) units
        if (has_prior_) {
            A(0, 0) += lambda_alpha_eff;
            A(1, 1) += lambda_beta_eff;
            b(0) += lambda_alpha_eff * alpha_prev;
            b(1) += lambda_beta_eff * beta_prev;
        } else {
            A(0, 0) += 1e-9;
            A(1, 1) += 1e-9;
        }

        const Eigen::Vector2d sol = A.ldlt().solve(b);
        alpha = sol(0);
        beta = sol(1);
    }

    const double s_d = alpha / sigma_d;
    const double t_d = beta - s_d * mu_d;
    s = static_cast<float>(s_d);
    t = static_cast<float>(t_d);

    // 4. Validate physical scale constraints and consensus inlier quality:
    //    - Reject if s <= 1e-5 or non-finite
    //    - Reject if weighted inlier fraction is below threshold (corrupted/uncorrelated depth)
    //    - Reject if s jumps by > 2.5x relative to the running median scale
    if (!std::isfinite(s) || !std::isfinite(t) || s <= config_.min_physical_scale) {
        LOGW("Solve rejected: invalid scale s=%.5f, t=%.3f (corrs=%zu)", s, t, corrs.size());
        return {s, t, false, corrs.size()};
    }

    double inlier_w = 0.0;
    const double inlier_tol = 3.0 * huber_delta;
    for (const auto& c : corrs) {
        const double res = std::abs(s_d * static_cast<double>(c.d_pred) + t_d - static_cast<double>(c.d_metric));
        if (res <= inlier_tol) {
            inlier_w += std::max(0.0, static_cast<double>(c.weight));
        }
    }
    const double inlier_frac = inlier_w / sum_w0;
    if (inlier_frac < static_cast<double>(config_.min_inlier_weight_fraction)) {
        LOGW("Solve rejected: low inlier frac %.3f < %.3f (corrs=%zu, s=%.4f, t=%.3f)",
             inlier_frac, config_.min_inlier_weight_fraction, corrs.size(), s, t);
        return {s, t, false, corrs.size()};
    }

    if (config_.max_fit_median_rel_depth_err > 0.0f) {
        std::vector<std::pair<double, double>> rel_errs;
        rel_errs.reserve(corrs.size());
        double total_rel_w = 0.0;
        const double min_inv_d = 1.0 / static_cast<double>(std::max(max_recovered_depth_m_, 0.5f));
        for (const auto& c : corrs) {
            if (c.d_metric <= 1e-6f || c.weight <= 0.0f) {
                continue;
            }
            const double d_hat = std::max(s_d * static_cast<double>(c.d_pred) + t_d, min_inv_d);
            const double z_gt = 1.0 / static_cast<double>(c.d_metric);
            const double z_hat = 1.0 / d_hat;
            const double rel_err = std::abs(z_hat - z_gt) / z_gt;
            const double w = static_cast<double>(c.weight);
            rel_errs.emplace_back(rel_err, w);
            total_rel_w += w;
        }
        if (!rel_errs.empty() && total_rel_w > 1e-12) {
            std::sort(rel_errs.begin(), rel_errs.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            double cum_w = 0.0;
            double weighted_med_rel_err = rel_errs.back().first;
            for (const auto& rw : rel_errs) {
                cum_w += rw.second;
                if (cum_w >= 0.5 * total_rel_w) {
                    weighted_med_rel_err = rw.first;
                    break;
                }
            }
            if (weighted_med_rel_err > static_cast<double>(config_.max_fit_median_rel_depth_err)) {
                LOGW("Solve rejected: fit_err=%.1f%% > gate=%.1f%% (corrs=%zu, s=%.4f, t=%.3f)",
                     weighted_med_rel_err * 100.0,
                     static_cast<double>(config_.max_fit_median_rel_depth_err) * 100.0,
                     corrs.size(), s, t);
                return {s, t, false, corrs.size()};
            }
        }
    }

    const float median_s_log = !scale_history_.empty() ? GetRunningMedianScale() : s;
    if (!scale_history_.empty()) {
        const float median_s = median_s_log;
        if (median_s > config_.min_physical_scale) {
            if (s > config_.max_scale_jump_ratio * median_s ||
                s < (median_s / config_.max_scale_jump_ratio)) {
                double affine_med_rel_err = 1.0;
                if (corrs.size() >= kScaleTransitionMinCorrs && inlier_frac >= kScaleTransitionMinInlierFrac) {
                    std::vector<std::pair<double, double>> rel_errs;
                    rel_errs.reserve(corrs.size());
                    double total_rel_w = 0.0;
                    const double min_inv_d = 1.0 / static_cast<double>(std::max(max_recovered_depth_m_, kMinMaxValidDepthM));
                    for (const auto& c : corrs) {
                        if (c.d_metric <= 1e-6f || c.weight <= 0.0f) continue;
                        const double d_hat = std::max(s_d * static_cast<double>(c.d_pred) + t_d, min_inv_d);
                        const double z_gt = 1.0 / static_cast<double>(c.d_metric);
                        const double z_hat = 1.0 / d_hat;
                        const double w = static_cast<double>(c.weight);
                        rel_errs.emplace_back(std::abs(z_hat - z_gt) / z_gt, w);
                        total_rel_w += w;
                    }
                    if (!rel_errs.empty() && total_rel_w > 1e-12) {
                        std::sort(rel_errs.begin(), rel_errs.end(),
                                  [](const auto& a, const auto& b) { return a.first < b.first; });
                        double cum_w = 0.0;
                        affine_med_rel_err = rel_errs.back().first;
                        for (const auto& rw : rel_errs) {
                            cum_w += rw.second;
                            if (cum_w >= 0.5 * total_rel_w) {
                                affine_med_rel_err = rw.first;
                                break;
                            }
                        }
                    }
                }
                const float ratio = (s > median_s) ? (s / median_s) : (median_s / s);
                if (corrs.size() >= kScaleTransitionMinCorrs &&
                    inlier_frac >= kScaleTransitionMinInlierFrac &&
                    affine_med_rel_err <= kScaleTransitionMaxRelErr) {
                    LOGI("Solve scale transition accepted: s=%.4f vs med=%.4f (ratio=%.2fx, corrs=%zu, inl=%.2f, fit=%.1f%%)",
                         s, median_s, ratio, corrs.size(), inlier_frac, affine_med_rel_err * 100.0);
                    scale_history_.clear();
                    consecutive_scale_jump_rejects_ = 0;
                } else {
                    ++consecutive_scale_jump_rejects_;
                    // Recover cleanly after consecutive rejects even if history was poisoned earlier
                    if (consecutive_scale_jump_rejects_ >= kMaxConsecutiveScaleJumpRejects) {
                        LOGW("Solve scale jump: s=%.4f vs med=%.4f (ratio=%.2fx, rejects=%d -> history reset)",
                             s, median_s, ratio, consecutive_scale_jump_rejects_);
                        scale_history_.clear();
                        consecutive_scale_jump_rejects_ = 0;
                    } else {
                        LOGW("Solve scale jump: s=%.4f vs med=%.4f (ratio=%.2fx, rejects=%d -> rejected)",
                             s, median_s, ratio, consecutive_scale_jump_rejects_);
                        return {s, t, false, corrs.size()};
                    }
                }
            }
        }
    }

    prev_s_ = s;
    prev_t_ = t;
    has_prior_ = true;
    consecutive_prior_fallbacks_ = 0;
    consecutive_scale_jump_rejects_ = 0;
    scale_history_.push_back(s);
    if (scale_history_.size() > config_.scale_history_window) {
        scale_history_.erase(scale_history_.begin());
    }

    float out_tilt_u = 0.0f;
    float out_tilt_v = 0.0f;
    if (config_.enable_planar_tilt && corrs.size() >= config_.min_tilt_correspondences) {
        double mean_u = 0.0;
        double mean_v = 0.0;
        for (const auto& c : corrs) {
            const double w = std::max(0.0, static_cast<double>(c.weight));
            mean_u += w * static_cast<double>(c.u_norm);
            mean_v += w * static_cast<double>(c.v_norm);
        }
        mean_u /= sum_w0;
        mean_v /= sum_w0;

        double var_u = 0.0;
        double var_v = 0.0;
        std::vector<float> d_metrics;
        d_metrics.reserve(corrs.size());
        for (const auto& c : corrs) {
            const double w = std::max(0.0, static_cast<double>(c.weight));
            const double du_c = static_cast<double>(c.u_norm) - mean_u;
            const double dv_c = static_cast<double>(c.v_norm) - mean_v;
            var_u += w * du_c * du_c;
            var_v += w * dv_c * dv_c;
            d_metrics.push_back(c.d_metric);
        }
        var_u /= sum_w0;
        var_v /= sum_w0;

        if (var_u >= static_cast<double>(config_.min_tilt_spatial_variance) &&
            var_v >= static_cast<double>(config_.min_tilt_spatial_variance)) {
            const double delta = huber_delta;
            auto eval_huber_loss = [&](double dt_c, double tu_c, double tv_c) -> double {
                double loss = 0.0;
                for (const auto& c : corrs) {
                    const double w = std::max(0.0, static_cast<double>(c.weight));
                    const double r_base =
                        static_cast<double>(c.d_metric) - (s_d * static_cast<double>(c.d_pred) + t_d);
                    const double err = std::abs(
                        r_base - (dt_c + tu_c * static_cast<double>(c.u_norm) +
                                  tv_c * static_cast<double>(c.v_norm)));
                    if (err <= delta) {
                        loss += 0.5 * w * err * err;
                    } else {
                        loss += w * delta * (err - 0.5 * delta);
                    }
                }
                return loss;
            };

            const double loss_before = eval_huber_loss(0.0, 0.0, 0.0);
            double dt_res = 0.0;
            double tu = 0.0;
            double tv = 0.0;
            const double reg_dt = 0.01 * sum_w0;
            const double reg_tilt = static_cast<double>(config_.tilt_ridge_lambda) * sum_w0;

            for (int iter = 0; iter < kTiltMaxIrlsIters; ++iter) {
                Eigen::Matrix3d A3 = Eigen::Matrix3d::Zero();
                Eigen::Vector3d b3 = Eigen::Vector3d::Zero();
                for (const auto& c : corrs) {
                    const double w0 = std::max(0.0, static_cast<double>(c.weight));
                    const double r_base =
                        static_cast<double>(c.d_metric) - (s_d * static_cast<double>(c.d_pred) + t_d);
                    const double u_i = static_cast<double>(c.u_norm);
                    const double v_i = static_cast<double>(c.v_norm);
                    const double res = std::abs(r_base - (dt_res + tu * u_i + tv * v_i));
                    double w = w0;
                    if (res > 3.0 * delta) {
                        const double ratio = delta / res;
                        w *= ratio * ratio * ratio;
                    } else if (res > delta) {
                        w *= (delta / res);
                    }

                    const Eigen::Vector3d row(1.0, u_i, v_i);
                    A3.noalias() += w * (row * row.transpose());
                    b3.noalias() += (w * r_base) * row;
                }
                A3(0, 0) += reg_dt;
                A3(1, 1) += reg_tilt;
                A3(2, 2) += reg_tilt;
                const Eigen::Vector3d sol3 = A3.ldlt().solve(b3);
                if (sol3.allFinite()) {
                    dt_res = sol3(0);
                    tu = sol3(1);
                    tv = sol3(2);
                }
            }

            std::nth_element(d_metrics.begin(), d_metrics.begin() + d_metrics.size() / 2, d_metrics.end());
            const double med_dm = static_cast<double>(d_metrics[d_metrics.size() / 2]);
            const double max_tilt = static_cast<double>(config_.max_tilt_inv_depth_fraction) * med_dm;
            tu = std::clamp(tu, -max_tilt, max_tilt);
            tv = std::clamp(tv, -max_tilt, max_tilt);

            const double loss_after = eval_huber_loss(dt_res, tu, tv);
            if (std::isfinite(loss_after) && loss_after < loss_before * kTiltLossAcceptRatio) {
                t += static_cast<float>(dt_res);
                out_tilt_u = static_cast<float>(tu);
                out_tilt_v = static_cast<float>(tv);
            }
        }
    }

    ScaleShiftResult out;
    out.scale = s;
    out.shift = t;
    out.valid = true;
    out.num_correspondences = corrs.size();
    out.tilt_u = out_tilt_u;
    out.tilt_v = out_tilt_v;
    out.disp_mean = static_cast<float>(mu_d);
    out.disp_std = static_cast<float>(sigma_d);
    {
        std::vector<double> ds_vals;
        ds_vals.reserve(corrs.size());
        for (const auto& c : corrs) {
            ds_vals.push_back((static_cast<double>(c.d_pred) - mu_d) / sigma_d);
        }
        if (!ds_vals.empty()) {
            std::sort(ds_vals.begin(), ds_vals.end());
            const size_t lo_idx = static_cast<size_t>(std::floor(kWarpDispPercentileLo * static_cast<double>(ds_vals.size() - 1)));
            const size_t hi_idx = static_cast<size_t>(std::ceil(kWarpDispPercentileHi * static_cast<double>(ds_vals.size() - 1)));
            out.disp_std_min = static_cast<float>(std::max(-3.0, ds_vals[lo_idx]));
            out.disp_std_max = static_cast<float>(std::min(3.0, ds_vals[hi_idx]));
        }
    }
    out.warp_rbf_sigma = config_.warp_rbf_sigma;
    out.max_warp_inv_depth_fraction = config_.max_warp_inv_depth_fraction;

    double z_min_anc = std::numeric_limits<double>::infinity();
    double z_max_anc = 0.0;
    double u_std = 0.0;
    double v_std = 0.0;
    {
        double u_sum = 0.0, v_sum = 0.0, u2_sum = 0.0, v2_sum = 0.0;
        size_t z_cnt = 0;
        for (const auto& c : corrs) {
            if (c.d_metric > 1e-6f) {
                const double z = 1.0 / static_cast<double>(c.d_metric);
                z_min_anc = std::min(z_min_anc, z);
                z_max_anc = std::max(z_max_anc, z);
                ++z_cnt;
            }
            const double un = static_cast<double>(c.u_norm);
            const double vn = static_cast<double>(c.v_norm);
            u_sum += un;
            v_sum += vn;
            u2_sum += un * un;
            v2_sum += vn * vn;
        }
        const double inv_n = corrs.empty() ? 0.0 : (1.0 / static_cast<double>(corrs.size()));
        const double u_mean = u_sum * inv_n;
        const double v_mean = v_sum * inv_n;
        u_std = std::sqrt(std::max(0.0, u2_sum * inv_n - u_mean * u_mean));
        v_std = std::sqrt(std::max(0.0, v2_sum * inv_n - v_mean * v_mean));
        if (z_cnt == 0) z_min_anc = 0.0;
    }

    double warp_loss_before = 0.0;
    double warp_loss_after = 0.0;
    const bool warp_spatial_ok =
        (u_std >= static_cast<double>(config_.min_warp_uv_std)) &&
        (v_std >= static_cast<double>(config_.min_warp_uv_std));
    if (config_.enable_nonlinear_warp &&
        corrs.size() >= config_.min_warp_correspondences &&
        warp_spatial_ok) {
        constexpr std::array<double, 4> kCenters = {-0.4, -0.4 / 3.0, 0.4 / 3.0, 0.4};
        const double sigma = std::max(kWarpMinRbfSigma, static_cast<double>(config_.warp_rbf_sigma));
        const double inv_2sig2 = 0.5 / (sigma * sigma);

        std::vector<double> dm_vals;
        dm_vals.reserve(corrs.size());
        for (const auto& c : corrs) {
            if (c.d_metric > 1e-6f) dm_vals.push_back(static_cast<double>(c.d_metric));
        }
        double med_iz = 1.0;
        if (!dm_vals.empty()) {
            std::nth_element(dm_vals.begin(), dm_vals.begin() + dm_vals.size() / 2, dm_vals.end());
            med_iz = dm_vals[dm_vals.size() / 2];
        }

        const double delta_w = config_.use_relative_depth_warp_weights
            ? std::max(1e-3, kWarpRelDepthHuberFrac * med_iz)
            : huber_delta;

        const size_t nc = corrs.size();
        std::vector<Eigen::Matrix<double, 18, 1>> phi(nc);
        std::vector<double> r_post_tilt(nc);
        std::vector<double> base_w(nc);
        double sw_tot = 0.0;

        for (size_t i = 0; i < nc; ++i) {
            const auto& c = corrs[i];
            const double un = static_cast<double>(c.u_norm);
            const double vn = static_cast<double>(c.v_norm);
            const double ds = (static_cast<double>(c.d_pred) - mu_d) / sigma_d;
            const double base_pred = static_cast<double>(s) * static_cast<double>(c.d_pred) +
                                     static_cast<double>(t) +
                                     static_cast<double>(out_tilt_u) * un +
                                     static_cast<double>(out_tilt_v) * vn;
            r_post_tilt[i] = static_cast<double>(c.d_metric) - base_pred;

            double rw = 1.0;
            if (config_.use_relative_depth_warp_weights) {
                const double ratio = med_iz / std::max(static_cast<double>(c.d_metric), 0.1);
                rw = std::clamp(ratio * ratio, kWarpRelWeightMin, kWarpRelWeightMax);
            }
            base_w[i] = std::max(0.0, static_cast<double>(c.weight)) * rw;
            sw_tot += base_w[i];

            double gu[4];
            double gv[4];
            for (int a = 0; a < 4; ++a) {
                const double du_a = un - kCenters[a];
                const double dv_a = vn - kCenters[a];
                gu[a] = std::exp(-(du_a * du_a) * inv_2sig2);
                gv[a] = std::exp(-(dv_a * dv_a) * inv_2sig2);
            }
            for (int b = 0; b < 4; ++b) {
                for (int a = 0; a < 4; ++a) {
                    phi[i](b * 4 + a) = gu[a] * gv[b];
                }
            }
            phi[i](16) = std::clamp(ds * ds - 1.0, -2.0, 4.0);
            phi[i](17) = std::clamp(ds * ds * ds - 3.0 * ds, -6.0, 6.0);
        }

        if (sw_tot > 1e-12) {
            auto eval_warp_loss = [&](const Eigen::Matrix<double, 18, 1>& beta) -> double {
                double loss = 0.0;
                for (size_t i = 0; i < nc; ++i) {
                    const double err = std::abs(r_post_tilt[i] - phi[i].dot(beta));
                    if (err <= delta_w) {
                        loss += 0.5 * base_w[i] * err * err;
                    } else {
                        loss += base_w[i] * delta_w * (err - 0.5 * delta_w);
                    }
                }
                return loss;
            };

            const Eigen::Matrix<double, 18, 1> zero_beta = Eigen::Matrix<double, 18, 1>::Zero();
            const double loss_before = eval_warp_loss(zero_beta);
            Eigen::Matrix<double, 18, 1> beta = zero_beta;
            const double reg_rbf = static_cast<double>(config_.warp_rbf_ridge_lambda) * sw_tot;
            const double reg_d2 = static_cast<double>(config_.warp_d2_ridge_lambda) * sw_tot;
            const double reg_d3 = static_cast<double>(config_.warp_d3_ridge_lambda) * sw_tot;

            for (int iter = 0; iter < kWarpMaxIrlsIters; ++iter) {
                Eigen::Matrix<double, 18, 18> A18 = Eigen::Matrix<double, 18, 18>::Zero();
                Eigen::Matrix<double, 18, 1> b18 = Eigen::Matrix<double, 18, 1>::Zero();
                for (size_t i = 0; i < nc; ++i) {
                    double w = base_w[i];
                    if (w <= 0.0) continue;
                    const double res = std::abs(r_post_tilt[i] - phi[i].dot(beta));
                    if (res > 3.0 * delta_w) {
                        const double ratio = delta_w / res;
                        w *= ratio * ratio * ratio;
                    } else if (res > delta_w) {
                        w *= (delta_w / res);
                    }
                    A18.noalias() += w * (phi[i] * phi[i].transpose());
                    b18.noalias() += (w * r_post_tilt[i]) * phi[i];
                }
                for (int j = 0; j < 16; ++j) A18(j, j) += reg_rbf;
                A18(16, 16) += reg_d2;
                A18(17, 17) += reg_d3;
                const Eigen::Matrix<double, 18, 1> sol18 = A18.ldlt().solve(b18);
                if (sol18.allFinite()) {
                    beta = sol18;
                } else {
                    break;
                }
            }

            const double loss_after = eval_warp_loss(beta);
            warp_loss_before = loss_before;
            warp_loss_after = loss_after;
            if (loss_before > kWarpMinLossWeightRatio * sw_tot && beta.allFinite() &&
                std::isfinite(loss_after) && loss_after < loss_before * kWarpLossAcceptRatio) {
                for (int j = 0; j < 16; ++j) {
                    out.rbf_weights[static_cast<size_t>(j)] = static_cast<float>(beta(j));
                }
                out.disp_quad = static_cast<float>(beta(16));
                out.disp_cubic = static_cast<float>(beta(17));
                out.has_nonlinear_warp = true;
            }
        }
    }

    // Compute weighted median relative depth error after final (s, t, tilt, warp)
    {
        std::vector<std::pair<double, double>> rel_errs;
        rel_errs.reserve(corrs.size());
        double total_rel_w = 0.0;
        const double min_inv_d = 1.0 / static_cast<double>(std::max(max_recovered_depth_m_, 0.5f));
        const double max_warp_frac = static_cast<double>(std::max(0.0f, config_.max_warp_inv_depth_fraction));
        constexpr std::array<double, 4> kCenters = {-0.4, -0.4 / 3.0, 0.4 / 3.0, 0.4};
        const double sigma = std::max(0.05, static_cast<double>(out.warp_rbf_sigma));
        const double inv_2sig2 = 0.5 / (sigma * sigma);

        for (const auto& c : corrs) {
            if (c.d_metric <= 1e-6f || c.weight <= 0.0f) continue;
            const double un = static_cast<double>(c.u_norm);
            const double vn = static_cast<double>(c.v_norm);
            const double base_inv = static_cast<double>(out.scale) * static_cast<double>(c.d_pred) +
                                    static_cast<double>(out.shift) +
                                    static_cast<double>(out.tilt_u) * un +
                                    static_cast<double>(out.tilt_v) * vn;
            double delta_inv = 0.0;
            if (out.has_nonlinear_warp) {
                double gu[4], gv[4];
                for (int a = 0; a < 4; ++a) {
                    const double du_a = un - kCenters[a];
                    const double dv_a = vn - kCenters[a];
                    gu[a] = std::exp(-(du_a * du_a) * inv_2sig2);
                    gv[a] = std::exp(-(dv_a * dv_a) * inv_2sig2);
                }
                for (int b = 0; b < 4; ++b) {
                    for (int a = 0; a < 4; ++a) {
                        delta_inv += static_cast<double>(out.rbf_weights[static_cast<size_t>(b * 4 + a)]) * gu[a] * gv[b];
                    }
                }
                const double ds_raw = (static_cast<double>(c.d_pred) - mu_d) / sigma_d;
                const double ds = std::clamp(ds_raw, static_cast<double>(out.disp_std_min), static_cast<double>(out.disp_std_max));
                const double d2 = std::clamp(ds * ds - 1.0, -2.0, 4.0);
                const double d3 = std::clamp(ds * ds * ds - 3.0 * ds, -6.0, 6.0);
                delta_inv += static_cast<double>(out.disp_quad) * d2 + static_cast<double>(out.disp_cubic) * d3;
                const double cap = max_warp_frac * std::max(base_inv, min_inv_d);
                delta_inv = std::clamp(delta_inv, -cap, cap);
            }
            const double d_hat = std::max(base_inv + delta_inv, min_inv_d);
            const double z_gt = 1.0 / static_cast<double>(c.d_metric);
            const double z_hat = 1.0 / d_hat;
            const double rel_err = std::abs(z_hat - z_gt) / z_gt;
            const double w = static_cast<double>(c.weight);
            rel_errs.emplace_back(rel_err, w);
            total_rel_w += w;
        }
        if (!rel_errs.empty() && total_rel_w > 1e-12) {
            std::sort(rel_errs.begin(), rel_errs.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            double cum_w = 0.0;
            out.fit_med_rel_err = static_cast<float>(rel_errs.back().first);
            for (const auto& rw : rel_errs) {
                cum_w += rw.second;
                if (cum_w >= 0.5 * total_rel_w) {
                    out.fit_med_rel_err = static_cast<float>(rw.first);
                    break;
                }
            }
        }
    }
#ifdef __ANDROID__
    LOGI("Solve: corrs=%zu, s=%.4f(med=%.4f), t=%.3f, inl=%.2f, spread=%.3f, tilt=(%.3f,%.3f), warp=%d(%.3g->%.3g, d2=%.3f, d3=%.3f, ds=[%.2f,%.2f]), fit_err=%.1f%%, z_anc=[%.2f,%.2f]m, uv_std=(%.2f,%.2f)",
         corrs.size(), out.scale, median_s_log, out.shift, inlier_frac, rel_spread,
         out.tilt_u, out.tilt_v,
         out.has_nonlinear_warp ? 1 : 0, warp_loss_before, warp_loss_after,
         out.disp_quad, out.disp_cubic, out.disp_std_min, out.disp_std_max,
         out.fit_med_rel_err * 100.0f, z_min_anc, z_max_anc, u_std, v_std);
#else
    (void)median_s_log;
    (void)warp_loss_before;
    (void)warp_loss_after;
    (void)z_min_anc;
    (void)z_max_anc;
#endif
    return out;
}

void MetricDepthAligner::RecoverMetricDepth(
    const float* pred_disparity,
    int width,
    int height,
    float scale,
    float shift,
    float* out_metric_depth,
    float max_recovered_depth_m,
    float tilt_u,
    float tilt_v,
    const ScaleShiftResult* warp) {
    if (pred_disparity == nullptr || out_metric_depth == nullptr || width <= 0 || height <= 0) {
        return;
    }

    const float min_inv_depth =
        1.0f / std::max(0.50f, max_recovered_depth_m);
    const bool use_warp = (warp != nullptr && warp->has_nonlinear_warp && warp->disp_std > 1e-6f);
    if (!use_warp && tilt_u == 0.0f && tilt_v == 0.0f) {
        const size_t total_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < total_pixels; ++i) {
            const float d_hat = pred_disparity[i];
            if (!std::isfinite(d_hat) || d_hat <= 0.0f) {
                out_metric_depth[i] = 0.0f;
                continue;
            }
            const float inv_z = std::max(scale * d_hat + shift, min_inv_depth);
            out_metric_depth[i] = 1.0f / inv_z;
        }
        return;
    }

    const float inv_w = 1.0f / static_cast<float>(width);
    const float inv_h = 1.0f / static_cast<float>(height);
    if (!use_warp) {
#pragma omp parallel for schedule(static)
        for (int v = 0; v < height; ++v) {
            const float v_norm = (static_cast<float>(v) + 0.5f) * inv_h - 0.5f;
            const float row_tilt = shift + tilt_v * v_norm;
            const size_t row_off = static_cast<size_t>(v) * static_cast<size_t>(width);
            for (int u = 0; u < width; ++u) {
                const size_t idx = row_off + static_cast<size_t>(u);
                const float d_hat = pred_disparity[idx];
                if (!std::isfinite(d_hat) || d_hat <= 0.0f) {
                    out_metric_depth[idx] = 0.0f;
                    continue;
                }
                const float u_norm = (static_cast<float>(u) + 0.5f) * inv_w - 0.5f;
                const float inv_z = std::max(scale * d_hat + row_tilt + tilt_u * u_norm, min_inv_depth);
                out_metric_depth[idx] = 1.0f / inv_z;
            }
        }
        return;
    }

    // Separable 4x4 Gaussian RBF basis tables + clipped quadratic/cubic disparity warp
    constexpr std::array<float, 4> kCenters = {-0.4f, -0.4f / 3.0f, 0.4f / 3.0f, 0.4f};
    const float sigma = std::max(0.05f, warp->warp_rbf_sigma);
    const float inv_2sig2 = 0.5f / (sigma * sigma);
    std::array<std::vector<float>, 4> gu;
    std::array<std::vector<float>, 4> gv;
    for (int a = 0; a < 4; ++a) {
        gu[static_cast<size_t>(a)].resize(static_cast<size_t>(width));
        gv[static_cast<size_t>(a)].resize(static_cast<size_t>(height));
        for (int u = 0; u < width; ++u) {
            const float un = (static_cast<float>(u) + 0.5f) * inv_w - 0.5f;
            const float du_a = un - kCenters[static_cast<size_t>(a)];
            gu[static_cast<size_t>(a)][static_cast<size_t>(u)] = std::exp(-(du_a * du_a) * inv_2sig2);
        }
        for (int v = 0; v < height; ++v) {
            const float vn = (static_cast<float>(v) + 0.5f) * inv_h - 0.5f;
            const float dv_a = vn - kCenters[static_cast<size_t>(a)];
            gv[static_cast<size_t>(a)][static_cast<size_t>(v)] = std::exp(-(dv_a * dv_a) * inv_2sig2);
        }
    }

    const float mu_d = warp->disp_mean;
    const float inv_sig_d = 1.0f / warp->disp_std;
    const float ds_min = warp->disp_std_min;
    const float ds_max = warp->disp_std_max;
    const float q_w = warp->disp_quad;
    const float c_w = warp->disp_cubic;
    const float max_warp_frac = std::max(0.0f, warp->max_warp_inv_depth_fraction);
    const auto& rw = warp->rbf_weights;

#pragma omp parallel for schedule(static)
    for (int v = 0; v < height; ++v) {
        const float v_norm = (static_cast<float>(v) + 0.5f) * inv_h - 0.5f;
        const float row_tilt = shift + tilt_v * v_norm;
        const size_t row_off = static_cast<size_t>(v) * static_cast<size_t>(width);
        const float gv0 = gv[0][static_cast<size_t>(v)];
        const float gv1 = gv[1][static_cast<size_t>(v)];
        const float gv2 = gv[2][static_cast<size_t>(v)];
        const float gv3 = gv[3][static_cast<size_t>(v)];
        const float row_rbf_0 = gv0 * rw[0] + gv1 * rw[4] + gv2 * rw[8] + gv3 * rw[12];
        const float row_rbf_1 = gv0 * rw[1] + gv1 * rw[5] + gv2 * rw[9] + gv3 * rw[13];
        const float row_rbf_2 = gv0 * rw[2] + gv1 * rw[6] + gv2 * rw[10] + gv3 * rw[14];
        const float row_rbf_3 = gv0 * rw[3] + gv1 * rw[7] + gv2 * rw[11] + gv3 * rw[15];

        for (int u = 0; u < width; ++u) {
            const size_t idx = row_off + static_cast<size_t>(u);
            const float d_hat = pred_disparity[idx];
            if (!std::isfinite(d_hat) || d_hat <= 0.0f) {
                out_metric_depth[idx] = 0.0f;
                continue;
            }
            const float u_norm = (static_cast<float>(u) + 0.5f) * inv_w - 0.5f;
            const float base_inv = scale * d_hat + row_tilt + tilt_u * u_norm;
            const float rbf_val = row_rbf_0 * gu[0][static_cast<size_t>(u)] +
                                  row_rbf_1 * gu[1][static_cast<size_t>(u)] +
                                  row_rbf_2 * gu[2][static_cast<size_t>(u)] +
                                  row_rbf_3 * gu[3][static_cast<size_t>(u)];
            const float ds = std::clamp((d_hat - mu_d) * inv_sig_d, ds_min, ds_max);
            const float d2 = std::clamp(ds * ds - 1.0f, -2.0f, 4.0f);
            const float d3 = std::clamp(ds * ds * ds - 3.0f * ds, -6.0f, 6.0f);
            const float cap = max_warp_frac * std::max(base_inv, min_inv_depth);
            const float delta_inv = std::clamp(rbf_val + q_w * d2 + c_w * d3, -cap, cap);
            const float inv_z = std::max(base_inv + delta_inv, min_inv_depth);
            out_metric_depth[idx] = 1.0f / inv_z;
        }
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
            const float center = src[idx];
            if (center <= 0.0f || !std::isfinite(center)) {
                depth_map[idx] = 0.0f;
                continue;
            }

            // Substitute missing/zero neighbors with center depth instead of eroding
            // valid object boundaries next to pre-masked holes.
            auto sample_or_center = [center](float z) -> float {
                return (z > 0.0f && std::isfinite(z)) ? z : center;
            };
            const float z00 = sample_or_center(src[(v - 1) * width + (u - 1)]);
            const float z10 = sample_or_center(src[(v - 1) * width + u]);
            const float z20 = sample_or_center(src[(v - 1) * width + (u + 1)]);
            const float z01 = sample_or_center(src[v * width + (u - 1)]);
            const float z21 = sample_or_center(src[v * width + (u + 1)]);
            const float z02 = sample_or_center(src[(v + 1) * width + (u - 1)]);
            const float z12 = sample_or_center(src[(v + 1) * width + u]);
            const float z22 = sample_or_center(src[(v + 1) * width + (u + 1)]);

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
    ApplyJointBilateralFilter(
        in_depth, guide_rgb, width, height, out_depth,
        kDefaultBilateralRadius, kDefaultBilateralSigmaSpatialPx,
        kDefaultBilateralSigmaColor, kDefaultBilateralSigmaDepthM);
}

void MetricDepthAligner::ApplyJointBilateralFilter(
    const float* in_depth,
    const uint8_t* guide_rgb,
    int width,
    int height,
    float* out_depth,
    int radius,
    float sigma_spatial_px,
    float sigma_color,
    float sigma_depth_m) {
    if (in_depth == nullptr || out_depth == nullptr || width <= 0 || height <= 0) {
        return;
    }
    const int rad = std::clamp(radius, 0, kBilateralMaxRadius);
    if (rad == 0) {
        if (in_depth != out_depth) {
            std::copy(in_depth, in_depth + static_cast<size_t>(width) * static_cast<size_t>(height), out_depth);
        }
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

    // Precompute spatial Gaussian kernel
    float spatial_weights[9][9];
    const float inv_two_sigma_spatial_sq =
        1.0f / (2.0f * std::max(0.1f, sigma_spatial_px) * std::max(0.1f, sigma_spatial_px));
    for (int dv = -rad; dv <= rad; ++dv) {
        for (int du = -rad; du <= rad; ++du) {
            const float dist_sq = static_cast<float>(du * du + dv * dv);
            spatial_weights[dv + rad][du + rad] =
                std::exp(-dist_sq * inv_two_sigma_spatial_sq);
        }
    }

    const float inv_two_sigma_depth_sq =
        1.0f / (2.0f * std::max(1e-4f, sigma_depth_m) * std::max(1e-4f, sigma_depth_m));
    constexpr float kInv255 = 1.0f / 255.0f;
    const float inv_two_sigma_color_sq_norm =
        (1.0f / (2.0f * std::max(1e-4f, sigma_color) * std::max(1e-4f, sigma_color))) * kInv255 * kInv255;

#pragma omp parallel for schedule(static)
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const int center_idx = v * width + u;
            const float z_center = src[center_idx];
            if (z_center <= 0.0f || !std::isfinite(z_center)) {
                out_depth[center_idx] = 0.0f;
                continue;
            }

            int r0_i = 0;
            int g0_i = 0;
            int b0_i = 0;
            if (guide_rgb != nullptr) {
                const uint8_t* rgb_c = guide_rgb + center_idx * 3;
                r0_i = static_cast<int>(rgb_c[0]);
                g0_i = static_cast<int>(rgb_c[1]);
                b0_i = static_cast<int>(rgb_c[2]);
            }

            float weighted_sum = 0.0f;
            float weight_total = 0.0f;

            const int dv_min = std::max(-rad, -v);
            const int dv_max = std::min(rad, height - 1 - v);
            const int du_min = std::max(-rad, -u);
            const int du_max = std::min(rad, width - 1 - u);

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
                        spatial_weights[dv + rad][du + rad];
                    const float dz = z_n - z_center;
                    float exp_arg = -(dz * dz) * inv_two_sigma_depth_sq;

                    if (guide_rgb != nullptr) {
                        const uint8_t* rgb_n = guide_rgb + n_idx * 3;
                        const int dr = static_cast<int>(rgb_n[0]) - r0_i;
                        const int dg = static_cast<int>(rgb_n[1]) - g0_i;
                        const int db = static_cast<int>(rgb_n[2]) - b0_i;
                        const float color_dist_sq = static_cast<float>(dr * dr + dg * dg + db * db);
                        exp_arg -= color_dist_sq * inv_two_sigma_color_sq_norm;
                    }

                    if (exp_arg < kBilateralMinExpArg) {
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

void MetricDepthAligner::ApplySurfaceBendRegularization(
    const float* in_depth,
    const uint8_t* guide_rgb,
    int width,
    int height,
    const Intrinsics& K,
    float* out_depth,
    int iterations,
    float color_grad_mid,
    float max_drift_px_size) {
    if (in_depth == nullptr || out_depth == nullptr || width <= 0 || height <= 0) {
        return;
    }
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (iterations <= 0 || width < 3 || height < 3 || K.fx <= 0.0f || K.fy <= 0.0f) {
        if (in_depth != out_depth) {
            std::copy(in_depth, in_depth + n_px, out_depth);
        }
        return;
    }

    const std::vector<float> z0(in_depth, in_depth + n_px);
    std::vector<float> z_curr = z0;
    std::vector<float> z_next = z0;

    std::vector<float> grad_l(n_px, 0.0f);
    if (guide_rgb != nullptr) {
        auto luma = [&](int idx) -> float {
            const uint8_t* rgb = guide_rgb + idx * 3;
            return kSurfaceBendLumaR * static_cast<float>(rgb[0]) +
                   kSurfaceBendLumaG * static_cast<float>(rgb[1]) +
                   kSurfaceBendLumaB * static_cast<float>(rgb[2]);
        };
#pragma omp parallel for schedule(static)
        for (int v = 1; v < height - 1; ++v) {
            for (int u = 1; u < width - 1; ++u) {
                const int idx = v * width + u;
                const float gx = luma(idx + 1) - luma(idx - 1);
                const float gy = luma(idx + width) - luma(idx - width);
                grad_l[idx] = std::sqrt(gx * gx + gy * gy);
            }
        }
    }

    const float inv_fx = 1.0f / K.fx;
    const float inv_fy = 1.0f / K.fy;
    const float max_f = std::max(K.fx, K.fy);
    constexpr float kRadToDeg = 180.0f / 3.14159265358979323846f;

    auto backproject = [&](int u, int v, float z) -> Eigen::Vector3f {
        return Eigen::Vector3f(
            (static_cast<float>(u) - K.cx) * inv_fx * z,
            (static_cast<float>(v) - K.cy) * inv_fy * z,
            z);
    };

    const int n_iters = std::clamp(iterations, 1, kSurfaceBendMaxIters);
    for (int it = 0; it < n_iters; ++it) {
#pragma omp parallel for schedule(static)
        for (int v = 1; v < height - 1; ++v) {
            for (int u = 1; u < width - 1; ++u) {
                const int idx = v * width + u;
                const float z_init = z0[idx];
                const float z_c = z_curr[idx];
                if (z_init <= 0.0f || !std::isfinite(z_init) ||
                    z_c <= 0.0f || !std::isfinite(z_c)) {
                    z_next[idx] = 0.0f;
                    continue;
                }

                const float z_l = z_curr[idx - 1];
                const float z_r = z_curr[idx + 1];
                const float z_u = z_curr[idx - width];
                const float z_b = z_curr[idx + width];

                const bool ok_l = (z_l > 0.0f && std::isfinite(z_l));
                const bool ok_r = (z_r > 0.0f && std::isfinite(z_r));
                const bool ok_u = (z_u > 0.0f && std::isfinite(z_u));
                const bool ok_b = (z_b > 0.0f && std::isfinite(z_b));

                Eigen::Vector3f cg = Eigen::Vector3f::Zero();
                int valid_nb = 0;
                Eigen::Vector3f p_l, p_r, p_u, p_b;
                if (ok_l) { p_l = backproject(u - 1, v, z_l); cg += p_l; ++valid_nb; }
                if (ok_r) { p_r = backproject(u + 1, v, z_r); cg += p_r; ++valid_nb; }
                if (ok_u) { p_u = backproject(u, v - 1, z_u); cg += p_u; ++valid_nb; }
                if (ok_b) { p_b = backproject(u, v + 1, z_b); cg += p_b; ++valid_nb; }

                if (valid_nb < 2 || (!ok_l && !ok_r) || (!ok_u && !ok_b)) {
                    z_next[idx] = z_c;
                    continue;
                }
                if (!(ok_l && ok_r) && !(ok_u && ok_b)) {
                    z_next[idx] = z_c;
                    continue;
                }

                cg /= static_cast<float>(valid_nb);
                const Eigen::Vector3f p0 = backproject(u, v, z_c);
                const Eigen::Vector3f r_hat = p0.normalized();
                const Eigen::Vector3f p_s = cg.dot(r_hat) * r_hat;
                const float z_smooth = p_s.z();

                const float delta = std::max(1e-4f, z_init / max_f);
                const float step_cap = 1.5f * delta;
                const float dz_smooth = std::clamp(z_smooth - z_c, -step_cap, step_cap);

                float bend_deg = 0.0f;
                if (ok_l && ok_r) {
                    const Eigen::Vector3f dl = (p_l - p0).normalized();
                    const Eigen::Vector3f dr = (p_r - p0).normalized();
                    const float angle_lr = std::acos(std::clamp(dl.dot(dr), -1.0f, 1.0f)) * kRadToDeg;
                    bend_deg = std::max(bend_deg, 180.0f - angle_lr);
                }
                if (ok_u && ok_b) {
                    const Eigen::Vector3f du = (p_u - p0).normalized();
                    const Eigen::Vector3f db = (p_b - p0).normalized();
                    const float angle_ub = std::acos(std::clamp(du.dot(db), -1.0f, 1.0f)) * kRadToDeg;
                    bend_deg = std::max(bend_deg, 180.0f - angle_ub);
                }

                const float g_l = grad_l[idx];
                const float w_col = kSurfaceBendMinColDeg + kSurfaceBendColSpanDeg / (1.0f + std::exp(-kSurfaceBendColSlope * (g_l - color_grad_mid) / kSurfaceBendColScale));
                const float w_flat = 1.0f / (1.0f + std::exp(kSurfaceBendColSlope * (bend_deg - w_col) / kSurfaceBendFlatScale));
                const float w_edge_stop = 1.0f / (1.0f + std::exp(kSurfaceBendColSlope * (g_l - 2.0f * color_grad_mid) / kSurfaceBendColScale));
                const float drift_norm = std::abs(z_init - z_c) / delta;
                const float w_anchor =
                    1.0f - 1.0f / (1.0f + std::exp(kSurfaceBendColSlope * (drift_norm - max_drift_px_size) / kSurfaceBendAnchorScale));

                const float dz_anchor = z_init - z_c;
                z_next[idx] = std::max(
                    1e-4f,
                    z_c + w_anchor * dz_anchor + (1.0f - w_anchor) * w_edge_stop * (1.0f - w_flat) * dz_smooth);
            }
        }
        z_curr.swap(z_next);
    }

    std::copy(z_curr.begin(), z_curr.end(), out_depth);
}

void MetricDepthAligner::ApplyScaleShiftAndMaskEdges(
    const float* pred_disparity,
    int width,
    int height,
    float scale,
    float shift,
    float* out_metric_depth,
    const uint8_t* guide_rgb,
    float max_recovered_depth_m,
    float tilt_u,
    float tilt_v,
    float max_silhouette_grad_m_per_px,
    int bilateral_radius,
    float bilateral_sigma_spatial_px,
    float bilateral_sigma_color,
    float bilateral_sigma_depth_m,
    const ScaleShiftResult* warp) {
    if (pred_disparity == nullptr || out_metric_depth == nullptr || width <= 0 || height <= 0) {
        return;
    }

    RecoverMetricDepth(
        pred_disparity, width, height, scale, shift, out_metric_depth,
        max_recovered_depth_m, tilt_u, tilt_v, warp);
    ApplySobelSilhouetteMask(out_metric_depth, width, height, max_silhouette_grad_m_per_px);
    if (width >= 3 && height >= 3) {
        std::vector<float> pre_trim(
            out_metric_depth,
            out_metric_depth + static_cast<size_t>(width) * static_cast<size_t>(height));
        for (int v = 1; v < height - 1; ++v) {
            for (int u = 1; u < width - 1; ++u) {
                const int idx = v * width + u;
                const float z = pre_trim[idx];
                if (z <= 0.0f || !std::isfinite(z)) {
                    continue;
                }
                const float zl = pre_trim[idx - 1];
                const float zr = pre_trim[idx + 1];
                const float zu = pre_trim[idx - width];
                const float zd = pre_trim[idx + width];
                const float ramp_tol = std::max(kRampTrimMinTolM, kRampTrimRelTol * z);
                const bool tail_u =
                    (zl == 0.0f && zr > 0.0f && std::abs(z - zr) > ramp_tol) ||
                    (zr == 0.0f && zl > 0.0f && std::abs(z - zl) > ramp_tol);
                const bool tail_v =
                    (zu == 0.0f && zd > 0.0f && std::abs(z - zd) > ramp_tol) ||
                    (zd == 0.0f && zu > 0.0f && std::abs(z - zu) > ramp_tol);
                if (tail_u || tail_v) {
                    out_metric_depth[idx] = 0.0f;
                }
            }
        }
    }
    ApplyJointBilateralFilter(
        out_metric_depth, guide_rgb, width, height, out_metric_depth,
        bilateral_radius, bilateral_sigma_spatial_px,
        bilateral_sigma_color, bilateral_sigma_depth_m);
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
    int raw_depth_h,
    float max_valid_depth_m,
    const std::vector<Eigen::Vector4f>* fallback_world_points) {
    if (pred_disparity == nullptr || out_metric_depth == nullptr || width <= 0 || height <= 0) {
        return {1.0f, 0.0f, false, 0};
    }

    std::vector<Correspondence> corrs = BuildCorrespondences(
        pred_disparity,
        width,
        height,
        scaled_K,
        T_wc,
        world_points,
        raw_depth_mm,
        raw_depth_conf,
        raw_depth_w,
        raw_depth_h,
        max_valid_depth_m_,
        config_.raw_depth_grid_stride,
        config_.min_valid_depth_m);
    const size_t arcore_corr_count = corrs.size();

    if (corrs.size() < config_.min_correspondences &&
        fallback_world_points != nullptr &&
        !fallback_world_points->empty()) {
        std::vector<Correspondence> fb_corrs = BuildCorrespondences(
            pred_disparity,
            width,
            height,
            scaled_K,
            T_wc,
            *fallback_world_points,
            nullptr,
            nullptr,
            0,
            0,
            max_valid_depth_m_,
            config_.raw_depth_grid_stride,
            config_.min_valid_depth_m);
        corrs.insert(
            corrs.end(),
            std::make_move_iterator(fb_corrs.begin()),
            std::make_move_iterator(fb_corrs.end()));
    }

    // Only propagate dense metric depth from the previous keyframe as a fallback when
    // primary + fallback landmarks still provide fewer than min_correspondences anchors;
    // chaining prev-KF fits on top of dense real anchors causes errors-in-variables slope collapse.
    if (corrs.size() < config_.min_correspondences) {
        std::lock_guard<std::mutex> lock(ref_mutex_);
        if (has_ref_keyframe_ &&
            ref_K_.width > 2 && ref_K_.height > 2 &&
            ref_K_.fx > 0.0f && ref_K_.fy > 0.0f &&
            scaled_K.fx > 0.0f && scaled_K.fy > 0.0f &&
            ref_depth_m_.size() == static_cast<size_t>(ref_K_.width) * static_cast<size_t>(ref_K_.height)) {
            const Eigen::Matrix3f R_wc = T_wc.block<3, 3>(0, 0);
            const Eigen::Vector3f t_wc = T_wc.block<3, 1>(0, 3);
            const Eigen::Matrix3f R_cw = R_wc.transpose();
            const Eigen::Vector3f t_cw = -R_cw * t_wc;

            const Eigen::Matrix3f R_rel = R_cw * ref_T_wc_.block<3, 3>(0, 0);
            const Eigen::Vector3f t_rel = R_cw * ref_T_wc_.block<3, 1>(0, 3) + t_cw;

            const int step_x = std::max(1, ref_K_.width / 12);
            const int step_y = std::max(1, ref_K_.height / 8);
            size_t added = 0;

            for (int r = step_y / 2; r < ref_K_.height && added < kMaxPropagatedPrevKfCorrs; r += step_y) {
                for (int c = step_x / 2; c < ref_K_.width && added < kMaxPropagatedPrevKfCorrs; c += step_x) {
                    const float z_ref = ref_depth_m_[static_cast<size_t>(r) * static_cast<size_t>(ref_K_.width) + static_cast<size_t>(c)];
                    if (!std::isfinite(z_ref) || z_ref < config_.min_valid_depth_m || z_ref > max_valid_depth_m_) {
                        continue;
                    }
                    const Eigen::Vector3f p_ref(
                        (static_cast<float>(c) - ref_K_.cx) * z_ref / ref_K_.fx,
                        (static_cast<float>(r) - ref_K_.cy) * z_ref / ref_K_.fy,
                        z_ref);
                    const Eigen::Vector3f p_curr = R_rel * p_ref + t_rel;
                    if (p_curr.z() < config_.min_valid_depth_m || p_curr.z() > max_valid_depth_m_) {
                        continue;
                    }
                    const float u = (scaled_K.fx * p_curr.x() / p_curr.z()) + scaled_K.cx;
                    const float v = (scaled_K.fy * p_curr.y() / p_curr.z()) + scaled_K.cy;
                    if (u >= 1.0f && u < static_cast<float>(width - 2) &&
                        v >= 1.0f && v < static_cast<float>(height - 2)) {
                        const float d_pred = BilinearSample(pred_disparity, width, height, u, v);
                        if (std::isfinite(d_pred) && d_pred > 1e-6f) {
                            const float u_norm = (u + 0.5f) / static_cast<float>(width) - 0.5f;
                            const float v_norm = (v + 0.5f) / static_cast<float>(height) - 0.5f;
                            corrs.push_back({d_pred, 1.0f / p_curr.z(), kPrevKfFallbackWeight, u_norm, v_norm});
                            ++added;
                        }
                    }
                }
            }
            LOGW("Align: sparse anchors (%zu < %zu), propagated %zu prev-KF corrs",
                 arcore_corr_count, config_.min_correspondences, added);
        }
    }

    ScaleShiftResult res = SolveScaleAndShift(corrs);
    res.arcore_correspondences = arcore_corr_count;
    if (!res.valid) {
        std::fill(
            out_metric_depth,
            out_metric_depth + static_cast<size_t>(width) * static_cast<size_t>(height),
            0.0f);
        return res;
    }

    if (config_.refinement_mode == DepthRefinementMode::kJointBilateral) {
        ApplyScaleShiftAndMaskEdges(
            pred_disparity,
            width,
            height,
            res.scale,
            res.shift,
            out_metric_depth,
            guide_rgb,
            max_recovered_depth_m_,
            res.tilt_u,
            res.tilt_v,
            config_.max_silhouette_gradient_m_per_px,
            config_.bilateral_radius,
            config_.bilateral_sigma_spatial_px,
            config_.bilateral_sigma_color,
            config_.bilateral_sigma_depth_m,
            &res);
    } else {
        ApplyScaleShiftAndMaskEdges(
            pred_disparity,
            width,
            height,
            res.scale,
            res.shift,
            out_metric_depth,
            guide_rgb,
            max_recovered_depth_m_,
            res.tilt_u,
            res.tilt_v,
            config_.max_silhouette_gradient_m_per_px,
            /*bilateral_radius=*/0,
            config_.bilateral_sigma_spatial_px,
            config_.bilateral_sigma_color,
            config_.bilateral_sigma_depth_m,
            &res);
        if (config_.refinement_mode == DepthRefinementMode::kSurfaceBend) {
            ApplySurfaceBendRegularization(
                out_metric_depth,
                guide_rgb,
                width,
                height,
                scaled_K,
                out_metric_depth,
                config_.surface_bend_iterations,
                config_.surface_bend_color_grad_mid,
                config_.surface_bend_max_drift_px_size);
        }
    }

#ifdef __ANDROID__
    {
        std::vector<float> z_samples;
        const size_t total_px = static_cast<size_t>(width) * static_cast<size_t>(height);
        z_samples.reserve(total_px / 16u + 1u);
        size_t sampled = 0;
        for (int r = 0; r < height; r += 4) {
            const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(width);
            for (int c = 0; c < width; c += 4) {
                ++sampled;
                const float z = out_metric_depth[row_off + static_cast<size_t>(c)];
                if (std::isfinite(z) && z > 0.05f) {
                    z_samples.push_back(z);
                }
            }
        }
        const float valid_pct = sampled > 0
            ? (100.0f * static_cast<float>(z_samples.size()) / static_cast<float>(sampled))
            : 0.0f;
        float p10 = 0.0f, p50 = 0.0f, p90 = 0.0f;
        if (!z_samples.empty()) {
            std::sort(z_samples.begin(), z_samples.end());
            p10 = z_samples[static_cast<size_t>(0.10 * static_cast<double>(z_samples.size() - 1))];
            p50 = z_samples[z_samples.size() / 2];
            p90 = z_samples[static_cast<size_t>(0.90 * static_cast<double>(z_samples.size() - 1))];
        }
        LOGI("DepthOut: %dx%d, valid=%.1f%%, z[p10/p50/p90]=[%.2f/%.2f/%.2f]m, ref_mode=%d, raw_d=%dx%d",
             width, height, valid_pct, p10, p50, p90,
             static_cast<int>(config_.refinement_mode), raw_depth_w, raw_depth_h);
    }
#endif

    {
        std::lock_guard<std::mutex> lock(ref_mutex_);
        has_ref_keyframe_ = true;
        ref_T_wc_ = T_wc;
        ref_K_ = scaled_K;
        ref_depth_m_.assign(
            out_metric_depth,
            out_metric_depth + static_cast<size_t>(width) * static_cast<size_t>(height));
    }

    return res;
}

ScaleShiftResult MetricDepthAligner::AlignKeyframePacket(
    const KeyframePacket& packet,
    const float* pred_disparity,
    const uint8_t* resized_rgb,
    int depth_w,
    int depth_h,
    MetricKeyframe& out_metric_keyframe,
    const std::vector<Eigen::Vector4f>* extra_geometric_world_pts,
    const std::vector<Eigen::Vector4f>* fallback_world_pts) {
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

    std::vector<Eigen::Vector4f> combined_world_pts;
    const std::vector<Eigen::Vector4f>* primary_world_pts = &packet.world_pts;
    if (extra_geometric_world_pts != nullptr && !extra_geometric_world_pts->empty()) {
        combined_world_pts.reserve(packet.world_pts.size() + extra_geometric_world_pts->size());
        combined_world_pts.insert(
            combined_world_pts.end(), packet.world_pts.begin(), packet.world_pts.end());
        combined_world_pts.insert(
            combined_world_pts.end(),
            extra_geometric_world_pts->begin(),
            extra_geometric_world_pts->end());
        primary_world_pts = &combined_world_pts;
    }

    const ScaleShiftResult res = AlignDisparityToMetricDepth(
        pred_disparity,
        depth_w,
        depth_h,
        out_metric_keyframe.depth_intrinsics,
        packet.T_wc,
        *primary_world_pts,
        out_metric_keyframe.metric_depth_m.data(),
        resized_rgb,
        raw_mm_ptr,
        raw_conf_ptr,
        packet.raw_depth_w,
        packet.raw_depth_h,
        kDefaultMaxValidDepthM,
        fallback_world_pts);
    float err = res.fit_med_rel_err;
    if (res.has_nonlinear_warp && res.num_correspondences > kAlignConfWarpDofMinCorrs) {
        const float dof_scale = std::sqrt(
            static_cast<float>(res.num_correspondences) /
            static_cast<float>(res.num_correspondences - kAlignConfWarpDofParams));
        err *= dof_scale;
    }
    const float anchor_factor = std::clamp(
        static_cast<float>(res.arcore_correspondences) / kAlignConfAnchorNorm,
        kAlignConfMinAnchorFactor, 1.0f);
    out_metric_keyframe.alignment_confidence = (res.valid && err > 0.0f)
        ? (std::clamp(std::exp(-(err / kAlignConfRelErrSigma) * (err / kAlignConfRelErrSigma)),
                      kAlignConfMinScore, 1.0f) * anchor_factor)
        : (res.valid ? anchor_factor : 0.0f);
    return res;
}

}  // namespace pocketscan

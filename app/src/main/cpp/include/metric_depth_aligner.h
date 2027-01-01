#pragma once

#include <Eigen/Dense>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "keyframe_packet.h"

namespace pocketscan {

/**
 * Single correspondence between predicted neural disparity d_pred and
 * metric inverse depth d_metric = 1 / z_c with confidence weight.
 */
struct Correspondence {
    float d_pred = 0.0f;
    float d_metric = 0.0f;
    float weight = 1.0f;
    float u_norm = 0.0f;
    float v_norm = 0.0f;
};

/**
 * Result of per-keyframe affine inverse-depth alignment (d_metric = s * d_pred + t).
 */
struct ScaleShiftResult {
    float scale = 1.0f;
    float shift = 0.0f;
    bool valid = false;
    size_t num_correspondences = 0;
    size_t arcore_correspondences = 0;
    float tilt_u = 0.0f;
    float tilt_v = 0.0f;
    float disp_mean = 0.0f;
    float disp_std = 1.0f;
    float disp_std_min = -2.0f;
    float disp_std_max = 2.0f;
    float disp_quad = 0.0f;
    float disp_cubic = 0.0f;
    float warp_rbf_sigma = 0.25f;
    float max_warp_inv_depth_fraction = 0.22f;
    std::array<float, 16> rbf_weights{};
    bool has_nonlinear_warp = false;
    float fit_med_rel_err = 0.0f;
};

enum class DepthRefinementMode : int {
    kJointBilateral = 0,
    kSurfaceBend = 1,
    kNone = 2
};

/**
 * Runtime-tunable parameters for `MetricDepthAligner`.
 * Defaults match the `static constexpr` baseline constants on `MetricDepthAligner`.
 */
struct MetricDepthAlignerConfig {
    float min_valid_depth_m = 0.10f;
    float max_valid_depth_m = 2.50f;
    float max_recovered_depth_m = 3.00f;
    float min_point_confidence = 0.2f;
    uint8_t min_raw_depth_confidence = 140;
    int raw_depth_grid_stride = 8;
    float prev_keyframe_corr_weight = 0.35f;

    size_t min_correspondences = 12;
    int max_consecutive_prior_fallbacks = 2;
    int irls_iterations = 5;
    float huber_delta_inv_m = 0.15f;
    float temporal_reg_lambda = 0.5f;
    float min_physical_scale = 1e-5f;
    float max_scale_jump_ratio = 2.5f;
    size_t scale_history_window = 15;
    float min_inlier_weight_fraction = 0.40f;
    float max_fit_median_rel_depth_err = 0.0f;

    bool enable_planar_tilt = true;
    size_t min_tilt_correspondences = 24;
    float min_tilt_spatial_variance = 0.015f;
    float tilt_ridge_lambda = 0.005f;
    float max_tilt_inv_depth_fraction = 0.30f;

    bool enable_nonlinear_warp = true;
    size_t min_warp_correspondences = 64;
    float min_warp_uv_std = 0.14f;
    float warp_rbf_ridge_lambda = 0.05f;
    float warp_d2_ridge_lambda = 0.08f;
    float warp_d3_ridge_lambda = 0.20f;
    float warp_rbf_sigma = 0.25f;
    float max_warp_inv_depth_fraction = 0.22f;
    bool use_relative_depth_warp_weights = true;

    float max_silhouette_gradient_m_per_px = 0.04f;
    DepthRefinementMode refinement_mode = DepthRefinementMode::kSurfaceBend;
    int bilateral_radius = 2;
    float bilateral_sigma_spatial_px = 2.0f;
    float bilateral_sigma_color = 0.10f;
    float bilateral_sigma_depth_m = 0.03f;
    int surface_bend_iterations = 5;
    float surface_bend_color_grad_mid = 20.0f;
    float surface_bend_max_drift_px_size = 12.0f;
};

/**
 * Step 3: Metric Scale & Shift Aligner (Fixing Monocular Scale/Shift Ambiguity).
 *
 * Responsibilities:
 *   1. Projects ARCore 3D world feature points (ArPointCloud) into the current
 *      CV camera frame, filters to z_c in [0.10m, 2.50m] and confidence >= 0.4,
 *      and bilinearly samples predicted disparity d_hat(u, v).
 *   2. Appends strided 16x16 high-confidence (>= 200/255) ArRawDepth 16-bit anchors
 *      when available.
 *   3. Solves for metric scale (s > 0) and shift (t) via a 2-Point RANSAC warm-start
 *      followed by 5 iterations of 2x2 Weighted Huber IRLS (delta = 0.15 m^-1,
 *      lambda_temp = 0.5) using Eigen::LDLT.
 *   4. Enforces physical scale positivity (s > 1e-5) and rejects scale jumps > 2.5x
 *      relative to the running median scale; allows up to 2 consecutive low-feature
 *      keyframes (|C| < 12) to reuse a stable temporal prior.
 *   5. Recovers metric depth Z_aligned = 1 / max(s * d_hat + t, 1 / 3.0m), masks
 *      object boundary flying pixels via 3x3 Sobel silhouette gradient masking
 *      (||grad Z||_2 > 0.04 m/px), and refines interior surfaces with an OpenMP-
 *      parallelized 5x5 Joint Bilateral Filter.
 */
class MetricDepthAligner {
public:
    static constexpr float kDefaultMinPointConfidence = 0.2f;
    static constexpr uint8_t kDefaultMinRawDepthConfidence = 140;
    static constexpr float kDefaultPrevKeyframeCorrWeight = 0.35f;
    static constexpr int kDefaultRawDepthGridStride = 8;
    static constexpr float kDefaultMinValidDepthM = 0.10f;
    static constexpr float kDefaultMaxValidDepthM = 2.50f;
    static constexpr float kDefaultMaxRecoveredDepthM = 3.00f;
    static constexpr float kDefaultMinRecoveredInvDepthM = 1.0f / kDefaultMaxRecoveredDepthM;

    static constexpr size_t kDefaultMinCorrespondences = 12;
    static constexpr int kDefaultMaxConsecutivePriorFallbacks = 2;
    static constexpr int kDefaultIrlsIterations = 5;
    static constexpr float kDefaultHuberDeltaInvM = 0.15f;
    static constexpr float kDefaultTemporalRegLambda = 0.5f;
    static constexpr float kDefaultMinPhysicalScale = 1e-5f;
    static constexpr float kDefaultMaxScaleJumpRatio = 2.5f;
    static constexpr size_t kDefaultScaleHistoryWindow = 15;
    static constexpr float kDefaultMinInlierWeightFraction = 0.40f;
    static constexpr size_t kDefaultMinTiltCorrespondences = 24;
    static constexpr float kDefaultMinTiltSpatialVariance = 0.015f;
    static constexpr float kDefaultTiltRidgeLambda = 0.005f;
    static constexpr float kDefaultMaxTiltInvDepthFraction = 0.30f;

    static constexpr float kDefaultMaxSilhouetteGradientMetersPerPx = 0.04f;
    static constexpr int kDefaultBilateralRadius = 2;  // 5x5 window
    static constexpr float kDefaultBilateralSigmaSpatialPx = 2.0f;
    static constexpr float kDefaultBilateralSigmaColor = 0.10f;
    static constexpr float kDefaultBilateralSigmaDepthM = 0.03f;

    MetricDepthAligner() = default;

    /**
     * Resets temporal prior and running scale history for a new scan session.
     */
    void Reset();

    /**
     * Configures the valid anchor depth range and maximum recovered depth for
     * large-object or room-scale scans without altering static small-object defaults.
     */
    void SetMaxDepthRangeM(float max_valid_depth_m, float max_recovered_depth_m = 0.0f);
    float GetMaxValidDepthM() const noexcept { return max_valid_depth_m_; }
    float GetMaxRecoveredDepthM() const noexcept { return max_recovered_depth_m_; }

    void SetConfig(const MetricDepthAlignerConfig& config);
    const MetricDepthAlignerConfig& GetConfig() const noexcept { return config_; }

    /**
     * Bilinearly samples a single-channel float image at subpixel coordinates (u, v).
     */
    static float BilinearSample(
        const float* img,
        int width,
        int height,
        float u,
        float v);

    /**
     * Extracts metric inverse-depth correspondences from sparse ArPointCloud world
     * points and optional strided 16x16 high-confidence ArRawDepth anchors.
     */
    static std::vector<Correspondence> BuildCorrespondences(
        const float* pred_disparity,
        int width,
        int height,
        const Intrinsics& scaled_K,
        const Eigen::Matrix4f& T_wc,
        const std::vector<Eigen::Vector4f>& world_points,
        const uint16_t* raw_depth_mm = nullptr,
        const uint8_t* raw_depth_conf = nullptr,
        int raw_depth_w = 0,
        int raw_depth_h = 0,
        float max_valid_depth_m = kDefaultMaxValidDepthM,
        int raw_depth_grid_stride = kDefaultRawDepthGridStride,
        float min_valid_depth_m = kDefaultMinValidDepthM);

    /**
     * Solves for optimal scale (s) and shift (t) from a correspondence set using
     * a 2-Point RANSAC warm-start and 5-iteration 2x2 Weighted Huber IRLS solver,
     * updating temporal prior and running median scale state.
     */
    ScaleShiftResult SolveScaleAndShift(const std::vector<Correspondence>& corrs);

    /**
     * Converts raw disparity map to metric depth in meters:
     *   Z_aligned(u, v) = 1.0f / max(s * d_hat(u, v) + t, 1.0f / 3.0f)
     */
    static void RecoverMetricDepth(
        const float* pred_disparity,
        int width,
        int height,
        float scale,
        float shift,
        float* out_metric_depth,
        float max_recovered_depth_m = kDefaultMaxRecoveredDepthM,
        float tilt_u = 0.0f,
        float tilt_v = 0.0f,
        const ScaleShiftResult* warp = nullptr);

    /**
     * Computes 3x3 Sobel depth gradients (grad_u Z, grad_v Z) and masks pixels
     * (sets Z = 0) wherever ||grad Z||_2 > max_grad_m_per_px (default 0.04 m/px)
     * to eliminate flying pixels at object silhouettes.
     */
    static void ApplySobelSilhouetteMask(
        float* depth_map,
        int width,
        int height,
        float max_grad_m_per_px = kDefaultMaxSilhouetteGradientMetersPerPx);

    /**
     * Applies a 5x5 Joint Bilateral Filter over valid interior depths (Z > 0)
     * using spatial Gaussian sigma_s = 2.0 px, RGB range sigma_color = 0.1,
     * and depth range sigma_depth = 0.03 m (parallelized with OpenMP).
     *
     * @param in_depth   Input metric depth buffer (width * height floats).
     * @param guide_rgb  Optional RGB888 guide image (width * height * 3 bytes).
     *                   If nullptr, color range weights default to 1.0.
     * @param width      Image width in pixels.
     * @param height     Image height in pixels.
     * @param out_depth  Output filtered metric depth buffer (width * height floats).
     */
    static void ApplyJointBilateralFilter(
        const float* in_depth,
        const uint8_t* guide_rgb,
        int width,
        int height,
        float* out_depth);

    static void ApplyJointBilateralFilter(
        const float* in_depth,
        const uint8_t* guide_rgb,
        int width,
        int height,
        float* out_depth,
        int radius,
        float sigma_spatial_px,
        float sigma_color,
        float sigma_depth_m);

    /**
     * Color-gradient-gated 3D surface bend regularization (adapted from AliceVision's
     * optimize_depthSimMap_kernel). Preserves slanted planes (zero bend angle) and
     * sharp color-aligned depth discontinuities while flattening interior spikes.
     */
    static void ApplySurfaceBendRegularization(
        const float* in_depth,
        const uint8_t* guide_rgb,
        int width,
        int height,
        const Intrinsics& K,
        float* out_depth,
        int iterations = 5,
        float color_grad_mid = 20.0f,
        float max_drift_px_size = 12.0f);

    /**
     * Combined helper: recovers metric depth from (s, t), applies 3x3 Sobel
     * silhouette gradient masking, and refines interior depths with the 5x5
     * Joint Bilateral Filter.
     */
    static void ApplyScaleShiftAndMaskEdges(
        const float* pred_disparity,
        int width,
        int height,
        float scale,
        float shift,
        float* out_metric_depth,
        const uint8_t* guide_rgb = nullptr,
        float max_recovered_depth_m = kDefaultMaxRecoveredDepthM,
        float tilt_u = 0.0f,
        float tilt_v = 0.0f,
        float max_silhouette_grad_m_per_px = kDefaultMaxSilhouetteGradientMetersPerPx,
        int bilateral_radius = kDefaultBilateralRadius,
        float bilateral_sigma_spatial_px = kDefaultBilateralSigmaSpatialPx,
        float bilateral_sigma_color = kDefaultBilateralSigmaColor,
        float bilateral_sigma_depth_m = kDefaultBilateralSigmaDepthM,
        const ScaleShiftResult* warp = nullptr);

    /**
     * Full Step 3 pipeline matching DESIGN.md Section 3.3.4:
     *   1. Builds correspondences from world_points (and optional raw_depth_mm).
     *   2. Solves 2-point RANSAC + 5-iteration Huber IRLS for (s*, t*).
     *   3. Recovers metric depth, masks silhouette edges, and applies the
     *      5x5 Joint Bilateral Filter.
     */
    ScaleShiftResult AlignDisparityToMetricDepth(
        const float* pred_disparity,
        int width,
        int height,
        const Intrinsics& scaled_K,
        const Eigen::Matrix4f& T_wc,
        const std::vector<Eigen::Vector4f>& world_points,
        float* out_metric_depth,
        const uint8_t* guide_rgb = nullptr,
        const uint16_t* raw_depth_mm = nullptr,
        const uint8_t* raw_depth_conf = nullptr,
        int raw_depth_w = 0,
        int raw_depth_h = 0,
        float max_valid_depth_m = kDefaultMaxValidDepthM,
        const std::vector<Eigen::Vector4f>* fallback_world_points = nullptr);

    /**
     * Aligns a KeyframePacket + predicted disparity map into a complete
     * MetricKeyframe ready for Step 4 TSDF integration.
     */
    ScaleShiftResult AlignKeyframePacket(
        const KeyframePacket& packet,
        const float* pred_disparity,
        const uint8_t* resized_rgb,
        int depth_w,
        int depth_h,
        MetricKeyframe& out_metric_keyframe,
        const std::vector<Eigen::Vector4f>* extra_geometric_world_pts = nullptr,
        const std::vector<Eigen::Vector4f>* fallback_world_pts = nullptr);

    bool HasPrior() const noexcept { return has_prior_; }
    float GetLastScale() const noexcept { return prev_s_; }
    float GetLastShift() const noexcept { return prev_t_; }
    int GetConsecutivePriorFallbacks() const noexcept { return consecutive_prior_fallbacks_; }
    float GetRunningMedianScale() const;

    /**
     * Updates the cached reference keyframe pose and applies optional affine
     * inverse-depth correction after sliding-window bundle adjustment.
     */
    void UpdateReferenceKeyframePose(
        const Eigen::Matrix4f& T_wc,
        float affine_a = 1.0f,
        float affine_b = 0.0f);

private:
    static std::pair<float, float> ComputeRansacWarmStart(
        const std::vector<Correspondence>& corrs,
        bool has_prior,
        float prior_s,
        float prior_t,
        float huber_delta_inv_m = kDefaultHuberDeltaInvM,
        float min_physical_scale = kDefaultMinPhysicalScale);

    MetricDepthAlignerConfig config_{};
    float max_valid_depth_m_ = kDefaultMaxValidDepthM;
    float max_recovered_depth_m_ = kDefaultMaxRecoveredDepthM;

    bool has_prior_ = false;
    float prev_s_ = 1.0f;
    float prev_t_ = 0.0f;
    int consecutive_prior_fallbacks_ = 0;
    int consecutive_scale_jump_rejects_ = 0;
    std::vector<float> scale_history_;

    mutable std::mutex ref_mutex_;
    bool has_ref_keyframe_ = false;
    Eigen::Matrix4f ref_T_wc_ = Eigen::Matrix4f::Identity();
    Intrinsics ref_K_{};
    std::vector<float> ref_depth_m_;
};

}  // namespace pocketscan

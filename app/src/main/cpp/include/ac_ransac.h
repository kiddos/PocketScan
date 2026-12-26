#pragma once

#include <cstddef>
#include <limits>
#include <vector>

namespace pocketscan {

struct AcRansacNfaResult {
    double log_nfa = std::numeric_limits<double>::infinity();
    size_t inlier_count = 0;
    double threshold_px = 0.0;
};

struct AcRansacTables {
    size_t n = 0;
    size_t s = 3;
    double loge0 = 0.0;
    double logalpha0 = 0.0;
    std::vector<double> logc_n;
    std::vector<double> logc_k;

    void Init(size_t num_samples, size_t sample_size, double image_area_px2);
};

double AcRansacBestNfaLowerBound(
    const std::vector<double>& residuals_px,
    const AcRansacTables& tables,
    double max_threshold_px);

AcRansacNfaResult AcRansacBestNfa(
    const std::vector<double>& residuals_px,
    const AcRansacTables& tables,
    double max_threshold_px,
    std::vector<double>& scratch_sorted);

/**
 * Evaluates A-Contrario Number of False Alarms (log10 NFA) for 2D pixel
 * reprojection residuals (dimension d = 2) with sample size s and image area.
 */
AcRansacNfaResult EvaluateAcRansac2D(
    const std::vector<double>& residuals_px,
    size_t sample_size,
    double image_area_px2,
    double max_threshold_px);

/**
 * Computes a linear-time lower bound on log10 NFA without sorting using
 * AliceVision's frexp 16-bin-per-octave bucketing.
 */
double ComputeAcRansacLowerBound2D(
    const std::vector<double>& residuals_px,
    size_t sample_size,
    double image_area_px2,
    double max_threshold_px);

}  // namespace pocketscan

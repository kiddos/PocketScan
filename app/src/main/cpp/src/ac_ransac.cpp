#include "ac_ransac.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace pocketscan {

namespace {
constexpr double kPiD = 3.14159265358979323846;

inline int FrexpBinIndex(double val) {
    int exp_val = 0;
    const double mant = std::frexp(std::max(val, 1e-12), &exp_val);
    const int sub = std::clamp(static_cast<int>(mant * 32.0 - 16.0), 0, 15);
    return (exp_val << 4) + sub;
}
}  // namespace

void AcRansacTables::Init(size_t num_samples, size_t sample_size, double image_area_px2) {
    n = num_samples;
    s = sample_size;
    logc_n.assign(n + 1, 0.0);
    logc_k.assign(n + 1, 0.0);
    if (n <= s) {
        return;
    }
    for (size_t k = 1; k <= n; ++k) {
        logc_n[k] = logc_n[k - 1] +
                    std::log10(static_cast<double>(n - k + 1) / static_cast<double>(k));
    }
    for (size_t k = s + 1; k <= n; ++k) {
        logc_k[k] = logc_k[k - 1] +
                    std::log10(static_cast<double>(k) / static_cast<double>(k - s));
    }
    loge0 = std::log10(static_cast<double>(n - s));
    const double area = std::max(1.0, image_area_px2);
    logalpha0 = std::log10(kPiD / area);
}

double AcRansacBestNfaLowerBound(
    const std::vector<double>& residuals_px,
    const AcRansacTables& tables,
    double max_threshold_px) {
    const size_t n = tables.n;
    const size_t s = tables.s;
    if (n <= s || residuals_px.size() != n) {
        return std::numeric_limits<double>::infinity();
    }

    double min_r = std::numeric_limits<double>::infinity();
    double max_r = -1.0;
    size_t valid_count = 0;
    for (double r : residuals_px) {
        if (std::isfinite(r) && r <= max_threshold_px) {
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            ++valid_count;
        }
    }
    if (valid_count <= s) {
        return std::numeric_limits<double>::infinity();
    }

    const int bin_min = FrexpBinIndex(min_r);
    const int bin_max = FrexpBinIndex(max_r);
    const int max_bins = static_cast<int>(std::max<size_t>(n, 64));
    int shift = 0;
    while (((bin_max >> shift) - (bin_min >> shift) + 1) > max_bins && shift < 24) {
        ++shift;
    }
    const int base_bin = bin_min >> shift;
    const int num_bins = (bin_max >> shift) - base_bin + 1;

    std::vector<size_t> counts(static_cast<size_t>(num_bins), 0);
    std::vector<double> bin_min_val(static_cast<size_t>(num_bins), std::numeric_limits<double>::infinity());
    for (double r : residuals_px) {
        if (!std::isfinite(r) || r > max_threshold_px) {
            continue;
        }
        const int b = (FrexpBinIndex(r) >> shift) - base_bin;
        const size_t bu = static_cast<size_t>(std::clamp(b, 0, num_bins - 1));
        counts[bu]++;
        if (r < bin_min_val[bu]) {
            bin_min_val[bu] = r;
        }
    }

    double best_lb = std::numeric_limits<double>::infinity();
    size_t k_cum = 0;
    for (int b = 0; b < num_bins; ++b) {
        const size_t cnt = counts[static_cast<size_t>(b)];
        if (cnt == 0) {
            continue;
        }
        const size_t k_prev = k_cum;
        k_cum += cnt;
        if (k_cum <= s) {
            continue;
        }
        const size_t k_lo = std::max(k_prev + 1, s + 1);
        const double log_comb_lo = tables.logc_n[k_lo] + tables.logc_k[k_lo];
        const double log_comb_hi = tables.logc_n[k_cum] + tables.logc_k[k_cum];
        const double log_comb_min = std::min(log_comb_lo, log_comb_hi);

        const double logalpha = tables.logalpha0 + 2.0 * std::log10(bin_min_val[static_cast<size_t>(b)] + 1e-6);
        const size_t k_alpha = (logalpha < 0.0) ? k_cum : k_lo;
        const double nfa_lb = tables.loge0 + logalpha * static_cast<double>(k_alpha - s) + log_comb_min;
        if (nfa_lb < best_lb) {
            best_lb = nfa_lb;
        }
    }
    return best_lb;
}

AcRansacNfaResult AcRansacBestNfa(
    const std::vector<double>& residuals_px,
    const AcRansacTables& tables,
    double max_threshold_px,
    std::vector<double>& scratch_sorted) {
    AcRansacNfaResult res;
    const size_t n = tables.n;
    const size_t s = tables.s;
    if (n <= s || residuals_px.size() != n) {
        return res;
    }

    scratch_sorted.clear();
    for (double r : residuals_px) {
        if (std::isfinite(r) && r <= max_threshold_px) {
            scratch_sorted.push_back(r);
        }
    }
    if (scratch_sorted.size() <= s) {
        return res;
    }
    std::sort(scratch_sorted.begin(), scratch_sorted.end());

    for (size_t k = s + 1; k <= scratch_sorted.size(); ++k) {
        const double r = scratch_sorted[k - 1];
        const double logalpha = tables.logalpha0 + 2.0 * std::log10(r + 1e-6);
        const double nfa = tables.loge0 + logalpha * static_cast<double>(k - s) +
                           tables.logc_n[k] + tables.logc_k[k];
        if (nfa < res.log_nfa) {
            res.log_nfa = nfa;
            res.inlier_count = k;
            res.threshold_px = r;
        }
    }
    return res;
}

AcRansacNfaResult EvaluateAcRansac2D(
    const std::vector<double>& residuals_px,
    size_t sample_size,
    double image_area_px2,
    double max_threshold_px) {
    AcRansacTables tables;
    tables.Init(residuals_px.size(), sample_size, image_area_px2);
    std::vector<double> scratch;
    return AcRansacBestNfa(residuals_px, tables, max_threshold_px, scratch);
}

double ComputeAcRansacLowerBound2D(
    const std::vector<double>& residuals_px,
    size_t sample_size,
    double image_area_px2,
    double max_threshold_px) {
    AcRansacTables tables;
    tables.Init(residuals_px.size(), sample_size, image_area_px2);
    return AcRansacBestNfaLowerBound(residuals_px, tables, max_threshold_px);
}


}  // namespace pocketscan

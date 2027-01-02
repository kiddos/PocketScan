#ifndef POCKETSCAN_ICP_VERIFICATION_H
#define POCKETSCAN_ICP_VERIFICATION_H

#include "icp_types.h"
#include "projective_icp.h"

namespace pocketscan::icp_detail {

// Degeneracy-aware eigen-regularization threshold (dimensionless normalized Hessian).
int ComputeEigenObservability(
    const Matrix6d& H_raw,
    int n_inliers,
    double range_sq_sum,
    const IcpConfig& config,
    double& out_L,
    Matrix6d& out_H_s,
    Matrix6d& out_P_degen);

// Solves a single regularized Gauss-Newton step from a normalized 7x7 system.
bool SolveIsolatedStep(
    const Matrix7d& H_raw,
    const Vector7d& b_raw,
    int n_inl,
    double rng_sq,
    const IcpConfig& config,
    Vector6d& out_delta_xi);

bool EvaluateDepthBaseline(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_prior_d,
    float max_corr_dist,
    float fine_gate,
    const IcpConfig& config,
    IcpDepthBaseline& out_baseline,
    IcpRefinementResult& result);

void InitializeSiftBaseline(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_prior_d,
    double sift_coarse_gate,
    double sift_fine_gate,
    const IcpConfig& config,
    IcpPoseState& state,
    IcpSiftBaseline& out_sift,
    IcpRefinementResult& result);

bool VerifyAndFinalizeIcpResult(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4f& clean_prior,
    const IcpPoseState& state,
    const IcpDepthBaseline& depth_baseline,
    const IcpSiftBaseline& sift_baseline,
    bool use_depth,
    bool valid_depth_clouds,
    float max_corr_dist,
    float fine_gate,
    double sift_coarse_gate,
    double sift_fine_gate,
    const IcpConfig& config,
    IcpRefinementResult& result);

}  // namespace pocketscan::icp_detail

#endif  // POCKETSCAN_ICP_VERIFICATION_H

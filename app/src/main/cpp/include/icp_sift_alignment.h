#ifndef POCKETSCAN_ICP_SIFT_ALIGNMENT_H
#define POCKETSCAN_ICP_SIFT_ALIGNMENT_H

#include <cstddef>
#include <utility>
#include <vector>

#include "icp_types.h"
#include "projective_icp.h"

namespace pocketscan::icp_detail {

SiftRansacResult EstimateSiftRansacPose(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const std::vector<std::pair<size_t, size_t>>& matches,
    const Eigen::Matrix4d& T_prior,
    const IcpConfig& config);

void AccumulateSiftReprojectionSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const std::vector<std::pair<size_t, size_t>>& matches,
    const Eigen::Matrix4d& T_ij,
    double source_scale,
    double reproj_gate_px,
    const IcpConfig& config,
    Matrix7d& out_H,
    Vector7d& out_b,
    int& out_inliers,
    double& out_sum_sq_px,
    double* out_sum_sq_range = nullptr,
    std::vector<SiftResidualObs>* out_obs = nullptr);

}  // namespace pocketscan::icp_detail

#endif  // POCKETSCAN_ICP_SIFT_ALIGNMENT_H

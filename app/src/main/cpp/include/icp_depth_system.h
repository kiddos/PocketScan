#ifndef POCKETSCAN_ICP_DEPTH_SYSTEM_H
#define POCKETSCAN_ICP_DEPTH_SYSTEM_H

#include <vector>

#include "icp_types.h"
#include "projective_icp.h"

namespace pocketscan::icp_detail {

void AccumulatePointToPlaneSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_ij,
    double source_scale,
    int step,
    float max_dist_m,
    const IcpConfig& config,
    Matrix7d& out_H,
    Vector7d& out_b,
    int& out_inliers,
    double& out_sum_sq_err,
    double& out_sum_sq_range,
    std::vector<DepthCorrespondence>* out_corrs = nullptr);

void AccumulatePlaneToPlaneGicpSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T_ij,
    double source_scale,
    int step,
    float max_dist_m,
    const IcpConfig& config,
    Matrix7d& out_H,
    Vector7d& out_b,
    int& out_inliers,
    double& out_sum_sq_err,
    double& out_sum_sq_range,
    std::vector<DepthCorrespondence>* out_corrs = nullptr);

void AccumulateDepthSystem(
    const OrganizedSurfaceCloud& target_i,
    const OrganizedSurfaceCloud& source_j,
    const Eigen::Matrix4d& T,
    double source_scale,
    int step,
    float gate_m,
    const IcpConfig& config,
    Matrix7d& out_H,
    Vector7d& out_b,
    int& out_inliers,
    double& out_sum_sq,
    double& out_range_sq,
    std::vector<DepthCorrespondence>* out_corrs = nullptr);

}  // namespace pocketscan::icp_detail

#endif  // POCKETSCAN_ICP_DEPTH_SYSTEM_H

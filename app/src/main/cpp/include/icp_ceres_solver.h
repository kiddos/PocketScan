#ifndef POCKETSCAN_ICP_CERES_SOLVER_H
#define POCKETSCAN_ICP_CERES_SOLVER_H

#include <vector>

#include "icp_types.h"
#include "projective_icp.h"

namespace pocketscan::icp_detail {

IcpStepStatus SolveCeresIteration(
    const IcpIterationSystem& sys,
    const IcpPriorContext& prior,
    const std::vector<DepthCorrespondence>& ceres_depth_corrs,
    const std::vector<SiftResidualObs>& ceres_sift_obs,
    int iter,
    bool is_coarse,
    bool use_depth,
    const IcpConfig& config,
    IcpPoseState& state);

}  // namespace pocketscan::icp_detail

#endif  // POCKETSCAN_ICP_CERES_SOLVER_H

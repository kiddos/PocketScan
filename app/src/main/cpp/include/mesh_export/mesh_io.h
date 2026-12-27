#pragma once

#include <Eigen/Geometry>
#include <open3d/Open3D.h>

#include <memory>
#include <string>
#include <vector>

#include "keyframe_packet.h"

namespace pocketscan {

/**
 * Saves a compact subsampled camera visibility & ROI sidecar ("PSCM" v1) for
 * reproducing Cutaway Solid reconstruction in the 3D Viewer without re-scanning.
 */
bool SaveCameraVisibilitySidecar(
    const std::string& path,
    const std::vector<MetricKeyframe>& keyframes,
    bool roi_enabled,
    const Eigen::AlignedBox3f& roi_box);

/**
 * Loads a camera visibility & ROI sidecar previously saved by SaveCameraVisibilitySidecar().
 */
bool LoadCameraVisibilitySidecar(
    const std::string& path,
    std::vector<MetricKeyframe>& out_keyframes,
    bool& out_roi_enabled,
    Eigen::AlignedBox3f& out_roi_box);

/**
 * Serializes a TriangleMesh to a compact binary cache file ("PSMS" v1) for
 * fast non-blocking mode re-processing in the 3D viewer.
 */
bool SaveRawMeshBinary(
    const std::string& path,
    const open3d::geometry::TriangleMesh& mesh);

/**
 * Loads a TriangleMesh previously saved by SaveRawMeshBinary().
 */
std::shared_ptr<open3d::geometry::TriangleMesh> LoadRawMeshBinary(
    const std::string& path);

}  // namespace pocketscan

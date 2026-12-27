#pragma once

#include <open3d/Open3D.h>

#include <memory>

#include "mesh_export/mesh_reconstructor.h"

namespace pocketscan {

/**
 * Runs Kazhdan Screened Poisson Surface Reconstruction in-memory from the input
 * mesh's oriented vertices and colors, optionally constrained by an outward-oriented
 * visibility `envelope_mesh`. Returns nullptr if input has too few valid
 * oriented points or reconstruction fails.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructScreenedPoisson(
    const open3d::geometry::TriangleMesh& input_mesh,
    const MeshExportOptions& options,
    const open3d::geometry::TriangleMesh* envelope_mesh = nullptr);

}  // namespace pocketscan

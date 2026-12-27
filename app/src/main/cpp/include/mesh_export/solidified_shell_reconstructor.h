#pragma once

#include <open3d/Open3D.h>

#include <cstddef>
#include <memory>

#include "mesh_export/mesh_reconstructor.h"

namespace pocketscan {

/**
 * Volumetric UDF Shell Solidification + Morphological Closing reconstructor on a sparse
 * 8^3 block-hashed grid, extracting a closed manifold shell via Kuhn 6-tet Marching Tetrahedra.
 */
class SolidifiedShellReconstructor : public IMeshReconstructor {
public:
    MeshExportMode Mode() const override { return MeshExportMode::kSolidifiedShell; }
    const char* Name() const override { return "SolidifiedShell"; }

    std::shared_ptr<open3d::geometry::TriangleMesh> Reconstruct(
        std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
        const MeshExportContext& ctx) const override;
};

/**
 * Backward-compatible free function wrapper for SolidifiedShellReconstructor.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructSolidifiedShell(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles);

}  // namespace pocketscan

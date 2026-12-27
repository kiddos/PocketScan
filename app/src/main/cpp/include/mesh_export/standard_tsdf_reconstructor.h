#pragma once

#include <open3d/Open3D.h>

#include <memory>

#include "mesh_export/mesh_reconstructor.h"

namespace pocketscan {

void ApplyBiLaplacianSmoothing(
    open3d::geometry::TriangleMesh& mesh,
    int iterations = 8,
    double lambda = 0.5);

void ApplySdNormalFiltering(
    open3d::geometry::TriangleMesh& mesh,
    const MeshSmoothingOptions& config);

/**
 * Default open-surface TSDF post-processing reconstructor (smoothing + quadric decimation).
 */
class StandardTsdfReconstructor : public IMeshReconstructor {
public:
    MeshExportMode Mode() const override { return MeshExportMode::kStandardTsdf; }
    const char* Name() const override { return "StandardTsdf"; }

    std::shared_ptr<open3d::geometry::TriangleMesh> Reconstruct(
        std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
        const MeshExportContext& ctx) const override;
};

}  // namespace pocketscan

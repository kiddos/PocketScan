#pragma once

#include <Eigen/Geometry>
#include <open3d/Open3D.h>

#include <cstddef>
#include <memory>
#include <vector>

#include "keyframe_packet.h"
#include "mesh_export/mesh_reconstructor.h"

namespace pocketscan {

/**
 * Camera-Flooded TSDF + ROI Box Closure reconstructor on a padded scan/ROI grid,
 * extracting a solid architectural cutaway block via Kuhn 6-tet Marching Tetrahedra.
 * Observed interior faces preserve scanned RGB; flat cutaway walls use neutral gray.
 */
class CutawaySolidReconstructor : public IMeshReconstructor {
public:
    MeshExportMode Mode() const override { return MeshExportMode::kCutawaySolid; }
    const char* Name() const override { return "CutawaySolid"; }

    std::shared_ptr<open3d::geometry::TriangleMesh> Reconstruct(
        std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
        const MeshExportContext& ctx) const override;
};

/**
 * Backward-compatible free function wrapper for CutawaySolidReconstructor.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructCutawaySolid(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles,
    const std::vector<MetricKeyframe>* keyframes = nullptr,
    bool roi_enabled = false,
    const Eigen::AlignedBox3f* roi_box = nullptr);

}  // namespace pocketscan

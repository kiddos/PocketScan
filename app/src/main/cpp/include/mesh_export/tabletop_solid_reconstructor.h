#pragma once

#include <Eigen/Dense>
#include <open3d/Open3D.h>

#include <cstddef>
#include <memory>
#include <vector>

#include "keyframe_packet.h"
#include "mesh_export/mesh_reconstructor.h"

namespace pocketscan {

/**
 * Result of gravity-aligned horizontal support-plane (tabletop) detection.
 * Plane equation: normal.dot(p) + d == 0, with normal.y() > 0.
 */
struct SupportPlaneResult {
    bool found = false;
    Eigen::Vector3d normal = Eigen::Vector3d::UnitY();
    double d = 0.0;
    size_t inlier_count = 0;
    double inlier_ratio = 0.0;
};

/**
 * Detects the dominant horizontal support plane (tabletop) in the lower half
 * of a gravity-aligned (+Y up) mesh using seeded RANSAC + SVD refinement.
 */
SupportPlaneResult DetectHorizontalSupportPlane(
    const open3d::geometry::TriangleMesh& mesh,
    double max_tilt_deg = 15.0,
    double inlier_dist_m = 0.010);

/**
 * Removes triangles lying on or below the fitted support plane and prunes
 * flat leftover scraps, keeping all significant 3D object clusters above it.
 * Returns the number of triangles removed.
 */
size_t RemoveSupportPlaneAndKeepObjects(
    open3d::geometry::TriangleMesh& mesh,
    const SupportPlaneResult& plane,
    double plane_margin_m = 0.008);

/**
 * Builds a coarse, closed, outward-oriented visibility envelope mesh around
 * `object_mesh` using camera free-space ray checks from `keyframes` and
 * optional below-table clamping from `support_plane`.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> BuildVisibilityEnvelopeMesh(
    const open3d::geometry::TriangleMesh& object_mesh,
    const std::vector<MetricKeyframe>& keyframes,
    const SupportPlaneResult* support_plane = nullptr,
    int max_grid_dim = 64);

/**
 * 5-stage Tabletop Solid (3D Print) reconstructor:
 *   1. Gravity-aligned horizontal tabletop plane detection & removal.
 *   2. Coarse free-space visibility envelope & camera-consistent normal orientation.
 *   3. Visibility-constrained Screened Poisson reconstruction.
 *   4. Precision flat-base plane cut & cap on the fitted tabletop plane.
 *   5. Debris cleanup, hole filling, manifold-safe quadric decimation & outward winding.
 */
class TabletopSolidReconstructor : public IMeshReconstructor {
public:
    MeshExportMode Mode() const override { return MeshExportMode::kTabletopSolid; }
    const char* Name() const override { return "TabletopSolid"; }

    std::shared_ptr<open3d::geometry::TriangleMesh> Reconstruct(
        std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
        const MeshExportContext& ctx) const override;
};

/**
 * Backward-compatible free function wrapper for TabletopSolidReconstructor.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructTabletopSolid(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles,
    const std::vector<MetricKeyframe>* keyframes = nullptr,
    const open3d::geometry::TriangleMesh* cached_envelope = nullptr,
    std::shared_ptr<open3d::geometry::TriangleMesh>* out_built_envelope = nullptr);

}  // namespace pocketscan

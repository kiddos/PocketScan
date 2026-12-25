#pragma once

#include <open3d/Open3D.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <string>

namespace pocketscan {

/**
 * Mesh export reconstruction mode.
 *
 * - kStandardTsdf: Default open-surface TSDF smoothing + decimation.
 * - kPlaneCutCapFill: Horizontal base plane cut, flat base cap, and hole filling.
 * - kScreenedPoisson: In-memory Screened Poisson surface reconstruction (+ optional flat base cut).
 */
enum class MeshExportMode : int {
    kStandardTsdf = 0,
    kPlaneCutCapFill = 1,
    kScreenedPoisson = 2
};

/**
 * Options controlling 3D-print-ready mesh export and surface reconstruction.
 */
struct MeshExportOptions {
    MeshExportMode mode = MeshExportMode::kStandardTsdf;
    float plane_cut_height_ratio = 0.01f;
    int max_hole_boundary_edges = 500;
    bool force_watertight = false;
    int hole_fairing_iterations = 5;
    int poisson_depth = 9;
    float poisson_point_weight = 4.0f;
    float poisson_samples_per_node = 1.5f;
    float poisson_scale = 1.10f;
    bool poisson_flat_base_cut = true;
    bool poisson_dirichlet_boundary = false;
};

/**
 * Topology and watertightness inspection summary for a TriangleMesh.
 */
struct MeshWatertightStats {
    bool is_watertight = false;
    bool is_manifold = false;
    size_t boundary_edge_count = 0;
    size_t non_manifold_edge_count = 0;
    double signed_volume = 0.0;
    size_t holes_filled = 0;
    size_t cap_triangles_added = 0;
};

/**
 * Inspects edge manifoldness, boundary edge count, and signed volume.
 */
MeshWatertightStats InspectMeshTopology(const open3d::geometry::TriangleMesh& mesh);

/**
 * Deduplicates identical triangles and removes excess triangles incident to
 * non-manifold edges (edges shared by > 2 triangles), then prunes unreferenced vertices.
 * Returns the number of triangles removed.
 */
size_t RepairNonManifoldEdges(open3d::geometry::TriangleMesh& mesh);

/**
 * Propagates consistent triangle winding across manifold edges per connected
 * component and flips components with negative signed volume so normals point outward.
 * Returns true if any triangle was flipped.
 */
bool EnsureOutwardWinding(open3d::geometry::TriangleMesh& mesh);

/**
 * Clips the mesh against a horizontal plane y >= y_min + height_ratio * (y_max - y_min),
 * caps closed cross-section loops on y = y_cut with downward (-Y) normals (including
 * nested inner holes), and returns the number of cap triangles added.
 */
size_t ApplyHorizontalPlaneCutAndCap(
    open3d::geometry::TriangleMesh& mesh,
    float height_ratio,
    double y_cut_override = std::numeric_limits<double>::quiet_NaN());

/**
 * Traces open boundary loops and fills loops with size <= max_boundary_edges
 * (or all loops when force_watertight is true) using advancing-front ear-clipping
 * followed by interior midpoint subdivision and Laplacian fairing.
 * Returns the number of holes filled.
 */
size_t FillMeshHoles(
    open3d::geometry::TriangleMesh& mesh,
    int max_boundary_edges,
    bool force_watertight,
    int fairing_iterations = 5);

/**
 * Runs Kazhdan Screened Poisson Surface Reconstruction in-memory from the input
 * mesh's oriented vertices and colors. Returns nullptr if input has too few valid
 * oriented points or reconstruction fails.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructScreenedPoisson(
    const open3d::geometry::TriangleMesh& input_mesh,
    const MeshExportOptions& options);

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

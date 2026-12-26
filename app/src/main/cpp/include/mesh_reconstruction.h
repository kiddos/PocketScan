#pragma once

#include <open3d/Open3D.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <string>

#include "keyframe_packet.h"

namespace pocketscan {

/**
 * Mesh export reconstruction mode.
 *
 * - kStandardTsdf: Default open-surface TSDF smoothing + decimation.
 * - kPlaneCutCapFill: Horizontal base plane cut, flat base cap, and hole filling.
 * - kScreenedPoisson: In-memory Screened Poisson surface reconstruction (+ optional flat base cut).
 * - kTabletopSolid: 5-stage 3D-print solid pipeline (tabletop RANSAC removal, visibility-envelope
 *   Screened Poisson, flat base cut & cap, and manifold-safe decimation).
 * - kSolidifiedShell: Sparse narrow-band UDF morphological close + shell offset (thickened closed
 *   shell for arbitrary open/partial room & desk scans).
 * - kCutawaySolid: Camera-flooded TSDF/visibility occupancy closed to the padded scan/ROI box
 *   (solid architectural cutaway diorama with flat neutral-gray cutaway walls).
 */
enum class MeshExportMode : int {
    kStandardTsdf = 0,
    kPlaneCutCapFill = 1,
    kScreenedPoisson = 2,
    kTabletopSolid = 3,
    kSolidifiedShell = 4,
    kCutawaySolid = 5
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
    bool auto_remove_tabletop = true;
    float shell_thickness_mm = 12.0f;
    float shell_closing_radius_mm = 6.0f;
    float cutaway_padding_mm = 20.0f;
    bool cutaway_seal_pinholes = true;
};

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
 * Orients mesh vertex normals consistently toward observing keyframe cameras.
 * Returns the number of normals flipped.
 */
size_t OrientNormalsTowardCameras(
    open3d::geometry::TriangleMesh& mesh,
    const std::vector<MetricKeyframe>& keyframes);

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
 * Runs Kazhdan Screened Poisson Surface Reconstruction in-memory from the input
 * mesh's oriented vertices and colors, optionally constrained by an outward-oriented
 * visibility `envelope_mesh`. Returns nullptr if input has too few valid
 * oriented points or reconstruction fails.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructScreenedPoisson(
    const open3d::geometry::TriangleMesh& input_mesh,
    const MeshExportOptions& options,
    const open3d::geometry::TriangleMesh* envelope_mesh = nullptr);

/**
 * Runs the 5-stage Tabletop Solid (3D Print) pipeline:
 *   1. Gravity-aligned horizontal tabletop plane detection & removal.
 *   2. Coarse free-space visibility envelope & camera-consistent normal orientation.
 *   3. Visibility-constrained Screened Poisson reconstruction.
 *   4. Precision flat-base plane cut & cap on the fitted tabletop plane.
 *   5. Debris cleanup, hole filling, manifold-safe quadric decimation & outward winding.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructTabletopSolid(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles,
    const std::vector<MetricKeyframe>* keyframes = nullptr,
    const open3d::geometry::TriangleMesh* cached_envelope = nullptr,
    std::shared_ptr<open3d::geometry::TriangleMesh>* out_built_envelope = nullptr);

/**
 * Runs Volumetric UDF Shell Solidification + Morphological Closing on a sparse
 * 8^3 block-hashed grid and extracts a closed manifold shell via Kuhn 6-tet
 * Marching Tetrahedra.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructSolidifiedShell(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles);

/**
 * Runs Camera-Flooded TSDF + ROI Box Closure on a padded scan/ROI grid and
 * extracts a solid architectural cutaway block via Kuhn 6-tet Marching Tetrahedra.
 * Observed interior faces preserve scanned RGB; flat cutaway walls use neutral gray.
 */
std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructCutawaySolid(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles,
    const std::vector<MetricKeyframe>* keyframes = nullptr,
    bool roi_enabled = false,
    const Eigen::AlignedBox3f* roi_box = nullptr);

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

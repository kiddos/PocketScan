#pragma once

#include <open3d/Open3D.h>

#include <cstddef>
#include <limits>
#include <vector>

#include "keyframe_packet.h"

namespace pocketscan {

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
    int fairing_iterations = 5,
    double max_hole_diameter_m = 0.0);

/**
 * Orients mesh vertex normals consistently toward observing keyframe cameras.
 * Returns the number of normals flipped.
 */
size_t OrientNormalsTowardCameras(
    open3d::geometry::TriangleMesh& mesh,
    const std::vector<MetricKeyframe>& keyframes);

}  // namespace pocketscan

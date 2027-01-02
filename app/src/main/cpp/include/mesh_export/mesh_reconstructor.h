#pragma once

#include <Eigen/Geometry>
#include <open3d/Open3D.h>

#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "keyframe_packet.h"

namespace pocketscan {

/**
 * Mesh export reconstruction mode.
 *
 * - kStandardTsdf: Default open-surface TSDF smoothing + decimation.
 * - kTabletopSolid: 5-stage 3D-print solid pipeline (tabletop RANSAC removal, visibility-envelope
 *   Screened Poisson, flat base cut & cap, and manifold-safe decimation).
 * - kSolidifiedShell: Sparse narrow-band UDF morphological close + shell offset (thickened closed
 *   shell for arbitrary open/partial room & desk scans).
 * - kCutawaySolid: Camera-flooded TSDF/visibility occupancy closed to the padded scan/ROI box
 *   (solid architectural cutaway diorama with flat neutral-gray cutaway walls).
 */
enum class MeshExportMode : int {
    kStandardTsdf = 0,
    kTabletopSolid = 1,
    kSolidifiedShell = 2,
    kCutawaySolid = 3
};

enum class MeshSmoothingMode : int {
    kTaubin = 0,
    kBiLaplacian = 1,
    kSdNormalFilter = 2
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
    // Conservative interior hole filling for Standard TSDF open-surface exports
    bool standard_fill_small_holes = true;
    int standard_max_hole_edges = 96;
    float standard_max_hole_diameter_m = 0.12f;
};

/**
 * Smoothing parameters for standard TSDF open-surface post-processing.
 */
struct MeshSmoothingOptions {
    MeshSmoothingMode mode = MeshSmoothingMode::kBiLaplacian;
    int taubin_iterations = 8;
    double taubin_lambda = 0.5;
    double taubin_mu = -0.53;
    int bilaplacian_iterations = 8;
    double bilaplacian_lambda = 0.5;
    int sd_outer_iterations = 3;
    double sd_lambda = 1.5;
    double sd_eta = 1.5;
    double sd_mu = 1.5;
    double sd_nu = 0.3;
    int sd_vertex_update_iterations = 15;
    double sd_closeness_weight = 0.005;
};

/**
 * Unified input context passed to every IMeshReconstructor implementation.
 */
struct MeshExportContext {
    MeshExportOptions options{};
    MeshSmoothingOptions smoothing{};
    size_t max_triangles = 150000;
    const std::vector<MetricKeyframe>* keyframes = nullptr;
    const open3d::geometry::TriangleMesh* cached_envelope = nullptr;
    std::shared_ptr<open3d::geometry::TriangleMesh>* out_built_envelope = nullptr;
    bool roi_enabled = false;
    const Eigen::AlignedBox3f* roi_box = nullptr;
};

/**
 * Polymorphic interface for mesh export reconstruction strategies.
 */
class IMeshReconstructor {
public:
    virtual ~IMeshReconstructor() = default;

    virtual MeshExportMode Mode() const = 0;
    virtual const char* Name() const = 0;
    virtual std::shared_ptr<open3d::geometry::TriangleMesh> Reconstruct(
        std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
        const MeshExportContext& ctx) const = 0;
};

/**
 * Thread-safe registry mapping MeshExportMode values to IMeshReconstructor instances.
 */
class MeshReconstructorRegistry {
public:
    MeshReconstructorRegistry() = default;

    /**
     * Returns the process-wide default registry pre-populated with all built-in modes.
     */
    static MeshReconstructorRegistry& Default();

    /**
     * Registers or replaces the reconstructor for reconstructor->Mode().
     */
    void Register(std::shared_ptr<const IMeshReconstructor> reconstructor);

    /**
     * Returns the reconstructor registered for mode, or nullptr if none is registered.
     */
    std::shared_ptr<const IMeshReconstructor> Find(MeshExportMode mode) const;

    /**
     * Dispatches reconstruction for ctx.options.mode. Falls back to kStandardTsdf
     * if ctx.options.mode is not registered.
     */
    std::shared_ptr<open3d::geometry::TriangleMesh> Reconstruct(
        std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
        const MeshExportContext& ctx) const;

private:
    mutable std::mutex mutex_;
    absl::flat_hash_map<MeshExportMode, std::shared_ptr<const IMeshReconstructor>> reconstructors_;
};

}  // namespace pocketscan

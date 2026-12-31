#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <open3d/Open3D.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "keyframe_packet.h"
#include "mesh_reconstruction.h"

namespace pocketscan {

/**
 * Summary returned by Marching Cubes extraction and mesh post-processing/export.
 */
struct MeshExportResult {
    bool success = false;
    int vertex_count = 0;
    int triangle_count = 0;
    std::string error_message;
    bool is_watertight = false;
    int boundary_edge_count = 0;
};

/**
 * Runtime-tunable volume, online multi-view consistency, and adaptive extraction
 * weight parameters for TsdfVolumeManager.
 */
struct TsdfVolumeConfig {
    float min_integration_depth_m = 0.10f;
    bool multi_view_consistency_enabled = true;
    size_t consistency_window_size = 2;
    size_t max_spatial_ref_bank_size = 24;
    float max_rel_depth_diff = 0.08f;
    float consistency_far_depth_start_m = 1.8f;
    float consistency_far_depth_slope_per_m = 0.025f;
    float consistency_far_depth_max_boost = 0.05f;
    int extract_weight_low_kf_threshold = 20;
    int extract_weight_mid_kf_threshold = 60;
    float extract_weight_low_kf = 0.25f;
    float extract_weight_mid_kf = 0.35f;
    float extract_weight_high_kf = 0.45f;
    float extract_weight_large_scene = 0.28f;
};

/**
 * Runtime-tunable parameters for 4-stage TSDF mesh post-processing.
 */
struct TsdfPostProcessConfig {
    MeshSmoothingMode smoothing_mode = MeshSmoothingMode::kBiLaplacian;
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
    size_t max_mesh_triangles = 150000;
    size_t min_cluster_removal_triangles = 50;
    size_t max_cluster_removal_triangles = 1000;
    size_t cluster_removal_max_tri_divisor = 15;
    bool enable_area_scaled_triangle_budget = true;
    double area_scale_min_m2 = 6.0;
    double area_scale_max_m2 = 22.0;
    size_t max_area_scaled_triangles = 250000;
    MeshExportOptions export_options{};
};

/**
 * Step 4: Spatial Voxel Hashed TSDF Volume Manager & Multi-View Consistency Filter.
 *
 * Responsibilities:
 *   1. Maintains a sliding window (std::deque<MetricKeyframe>) of the last M = 2
 *      integrated keyframes and applies a COLMAP-inspired multi-view geometric
 *      consistency check: pixels whose unprojected 3D point lands > 8% in front of
 *      a previous keyframe's surface (free-space violation) are masked to 0; points
 *      > 8% behind it are masked only if the reference surface reprojects onto the
 *      same pixel (otherwise it is treated as an occlusion and kept).
 *   2. Maintains a 3D Region-of-Interest (ROI) bounding box in world coordinates
 *      (roi_box_world_) and masks out any pixel whose depth z is outside
 *      [0.10 m, 1.50 m] or whose unprojected 3D world point falls outside the ROI box.
 *   3. Integrates aligned RGB888 + masked Float32 metric depth frames into an
 *      Open3D ScalableTSDFVolume (voxel_length = 2.5 mm, sdf_trunc = 10.0 mm,
 *      RGB8 color accumulation, 16^3 voxel blocks, stride = 4) using double-precision
 *      world-to-camera extrinsics T_cw = (T_wc)^-1.
 *   4. Extracts the zero-level iso-surface via Marching Cubes and runs 4-stage
 *      mesh post-processing (topology cleanup, floating island removal, Taubin
 *      smoothing, quadric decimation) and exports .glb / .obj meshes.
 */
class TsdfVolumeManager {
public:
    static constexpr float kDefaultVoxelLengthM = 0.0025f;  // 2.5 mm
    static constexpr float kDefaultSdfTruncM = 0.010f;      // 10.0 mm
    static constexpr int kDefaultVolumeUnitResolution = 8;
    static constexpr int kDefaultDepthSamplingStride = 4;

    static constexpr float kDefaultMinIntegrationDepthM = 0.10f;
    static constexpr float kDefaultMaxIntegrationDepthM = 2.50f;
    static constexpr size_t kDefaultConsistencyWindowSize = 2;
    static constexpr size_t kDefaultMaxSpatialRefBankSize = 24;
    // 8%: monocular depth after per-frame scale/shift alignment routinely disagrees by
    // 5-7% across views; a 5% gate discarded large fractions of valid surface.
    static constexpr float kDefaultMaxRelativeDepthDiff = 0.08f;
    static constexpr float kDefaultConsistencyFarDepthStartM = 1.8f;
    static constexpr float kDefaultConsistencyFarDepthSlopePerM = 0.025f;
    static constexpr float kDefaultConsistencyFarDepthMaxBoost = 0.05f;

    // Adaptive Marching Cubes minimum extraction weight thresholds
    static constexpr int kDefaultExtractWeightLowKfThreshold = 20;
    static constexpr int kDefaultExtractWeightMidKfThreshold = 60;
    static constexpr float kDefaultExtractWeightLowKf = 0.25f;
    static constexpr float kDefaultExtractWeightLargeScene = 0.28f;
    static constexpr float kDefaultExtractWeightMidKf = 0.35f;
    static constexpr float kDefaultExtractWeightHighKf = 0.45f;

    // Phase 5.1: 4-Stage Mesh Post-Processing Constants
    static constexpr int kDefaultTaubinIterations = 8;
    static constexpr double kDefaultTaubinLambda = 0.5;
    static constexpr double kDefaultTaubinMu = -0.53;
    static constexpr size_t kDefaultMaxMeshTriangles = 150000;

    explicit TsdfVolumeManager(
        float voxel_length = kDefaultVoxelLengthM,
        float sdf_trunc = kDefaultSdfTruncM,
        int volume_unit_resolution = kDefaultVolumeUnitResolution,
        int depth_sampling_stride = kDefaultDepthSamplingStride);

    ~TsdfVolumeManager() = default;

    /**
     * Resets the TSDF volume, clears the M = 2 keyframe sliding window, and
     * zeroes all integration counters.
     */
    void Reset();

    /**
     * Reconfigures the TSDF voxel size, truncation distance, block resolution,
     * and sampling stride, resetting the underlying ScalableTSDFVolume.
     */
    void ConfigureVolume(
        float voxel_length,
        float sdf_trunc,
        int volume_unit_resolution = kDefaultVolumeUnitResolution,
        int depth_sampling_stride = kDefaultDepthSamplingStride);

    /**
     * Configures the 3D Region-of-Interest (ROI) bounding box in world space.
     */
    void SetRoiBoundingBox(const Eigen::AlignedBox3f& roi_box_world);
    void SetRoiBoundingBox(
        float min_x, float min_y, float min_z,
        float max_x, float max_y, float max_z);
    Eigen::AlignedBox3f GetRoiBoundingBox() const;
    void SetRoiClippingEnabled(bool enabled);
    bool IsRoiClippingEnabled() const;

    /**
     * Enables/disables and configures the multi-view geometric consistency check.
     */
    void SetMultiViewConsistencyEnabled(bool enabled);
    bool IsMultiViewConsistencyEnabled() const;
    void SetConsistencyWindowSize(size_t window_size);
    size_t GetConsistencyWindowSize() const;
    void SetMaxRelativeDepthDiff(float max_rel_diff);
    float GetMaxRelativeDepthDiff() const;
    void SetMaxIntegrationDepthM(float max_depth_m);
    float GetMaxIntegrationDepthM() const;
    void SetMinIntegrationDepthM(float min_depth_m);
    float GetMinIntegrationDepthM() const;
    void SetPostProcessConfig(const TsdfPostProcessConfig& config);
    TsdfPostProcessConfig GetPostProcessConfig() const;
    void SetVolumeConfig(const TsdfVolumeConfig& config);
    TsdfVolumeConfig GetVolumeConfig() const;
    void SetExtractionMethod(open3d::pipelines::integration::MeshExtractionMethod method);
    open3d::pipelines::integration::MeshExtractionMethod GetExtractionMethod() const;

    /**
     * Configures an upper memory budget (in bytes) for TSDF voxel block allocations
     * (0 = unlimited). When reached, existing blocks continue to be updated while new
     * block allocations are gracefully skipped instead of throwing std::bad_alloc.
     */
    static size_t GetDefaultMaxMemoryBytes() noexcept;
    void SetMaxMemoryBytes(size_t max_bytes);
    size_t GetMaxMemoryBytes() const;
    bool IsMemoryBudgetReached() const;

    /**
     * Prepares the masked depth buffer for keyframe k by applying:
     *   1. Valid depth range filtering: z in [0.10 m, 1.50 m].
     *   2. 3D ROI bounding box filtering: unprojected world point p_w in roi_box_world.
     *   3. Multi-view geometric consistency check against the sliding window of
     *      the last M = 2 integrated keyframes (invalidates D_k(u, v) = 0 if
     *      |z_proj - D_ref(u', v')| / D_ref(u', v') > 0.05).
     */
    void PrepareFilteredDepthBuffer(
        const float* in_metric_depth,
        int width,
        int height,
        const Intrinsics& K,
        const Eigen::Matrix4f& T_wc,
        const Eigen::AlignedBox3f& roi_box_world,
        const std::deque<MetricKeyframe>& reference_window,
        bool enable_consistency_check,
        float max_rel_depth_diff,
        float* out_filtered_depth,
        size_t* out_consistency_rejected_count = nullptr,
        size_t* out_roi_accepted_count = nullptr) const;

    void PrepareFilteredDepthBufferRefs(
        const float* in_metric_depth,
        int width,
        int height,
        const Intrinsics& K,
        const Eigen::Matrix4f& T_wc,
        const Eigen::AlignedBox3f& roi_box_world,
        const std::vector<const MetricKeyframe*>& reference_frames,
        bool enable_consistency_check,
        float max_rel_depth_diff,
        float* out_filtered_depth,
        size_t* out_consistency_rejected_count = nullptr,
        size_t* out_roi_accepted_count = nullptr) const;

    /**
     * Integrates a posed RGB-D keyframe into the ScalableTSDFVolume using an
     * explicit 3D ROI bounding box, updating the M = 2 sliding window.
     */
    void IntegrateKeyframe(
        const uint8_t* rgb_data,
        const float* metric_depth_data,
        int width,
        int height,
        const Intrinsics& K,
        const Eigen::Matrix4f& T_wc,
        const Eigen::AlignedBox3f& roi_box_world,
        float frame_weight = 1.0f);

    /**
     * Integrates a posed RGB-D keyframe using the currently configured roi_box_world_.
     */
    void IntegrateKeyframe(
        const uint8_t* rgb_data,
        const float* metric_depth_data,
        int width,
        int height,
        const Intrinsics& K,
        const Eigen::Matrix4f& T_wc,
        float frame_weight = 1.0f);

    /**
     * Integrates a MetricKeyframe produced by Step 3 (MetricDepthAligner).
     */
    void IntegrateKeyframe(const MetricKeyframe& keyframe);

    /**
     * Extracts the raw zero-crossing iso-surface mesh using the configured extraction method.
     */
    std::shared_ptr<open3d::geometry::TriangleMesh> ExtractTriangleMesh();

    /**
     * Extracts the raw zero-crossing iso-surface mesh using an explicit extraction method.
     */
    std::shared_ptr<open3d::geometry::TriangleMesh> ExtractTriangleMesh(
        open3d::pipelines::integration::MeshExtractionMethod method,
        int voxel_stride = 1);

    /**
     * Extracts a fast SurfaceNets preview mesh with an adaptive voxel stride
     * chosen from allocated block count and SDF truncation band.
     */
    std::shared_ptr<open3d::geometry::TriangleMesh> ExtractPreviewTriangleMesh(
        int* out_stride = nullptr);

    /**
     * Applies the 4-stage mesh post-processing pipeline (Phase 5.1) to a TriangleMesh:
     *   Stage 1: Topology Cleanup (RemoveDuplicatedVertices, RemoveDegenerateTriangles, RemoveUnreferencedVertices).
     *   Stage 2: Connected-Component Floating Island Removal (ClusterConnectedTriangles, retain largest cluster).
     *   Stage 3: Volume-Preserving Taubin Smoothing (iterations = 8, lambda = 0.5, mu = -0.53).
     *   Stage 4: Quadric Decimation (if triangles > max_triangles) & Vertex Normal Computation.
     */
    static std::shared_ptr<open3d::geometry::TriangleMesh> PostProcessMesh(
        std::shared_ptr<open3d::geometry::TriangleMesh> mesh,
        size_t max_triangles = kDefaultMaxMeshTriangles);

    static std::shared_ptr<open3d::geometry::TriangleMesh> PostProcessMesh(
        std::shared_ptr<open3d::geometry::TriangleMesh> mesh,
        const TsdfPostProcessConfig& config,
        const std::vector<MetricKeyframe>* keyframes = nullptr,
        const open3d::geometry::TriangleMesh* cached_envelope = nullptr,
        std::shared_ptr<open3d::geometry::TriangleMesh>* out_built_envelope = nullptr,
        bool roi_enabled = false,
        const Eigen::AlignedBox3f* roi_box = nullptr);

    static void ApplyBiLaplacianSmoothing(
        open3d::geometry::TriangleMesh& mesh,
        int iterations = 8,
        double lambda = 0.5);

    static void ApplySdNormalFiltering(
        open3d::geometry::TriangleMesh& mesh,
        const TsdfPostProcessConfig& config);

    /**
     * Extracts the zero-crossing iso-surface mesh via Marching Cubes and applies
     * the 4-stage mesh post-processing pipeline. Passing `max_triangles == 0`
     * uses `post_process_config_.max_mesh_triangles` (with area scaling if enabled).
     */
    std::shared_ptr<open3d::geometry::TriangleMesh> ExtractPostProcessedMesh(
        size_t max_triangles = 0);

    /**
     * Extracts all allocated voxels with weight > min_weight as 3D cubes.
     * Each voxel is represented as an axis-aligned 3D box of size voxel_length_.
     */
    std::shared_ptr<open3d::geometry::TriangleMesh> ExtractVoxelMesh(
        float min_weight = 0.0f) const;

    /**
     * Runs Marching Cubes extraction, 4-stage post-processing (or 3D-print modes:
     * plane cut + cap + hole fill, or Screened Poisson), and exports binary
     * glTF 2.0 (.glb) and Wavefront (.obj) files. Optionally saves the raw
     * pre-processed mesh to `raw_mesh_cache_path` for fast mode re-processing.
     */
    MeshExportResult ExtractAndExportMesh(
        const std::string& output_glb_path,
        const std::string& output_obj_path,
        size_t max_triangles = 0,
        const std::string& raw_mesh_cache_path = "",
        const std::vector<MetricKeyframe>* keyframes = nullptr);

    /**
     * Re-runs post-processing and export on a previously cached raw mesh binary
     * (`SaveRawMeshBinary` / `raw_mesh_cache_path`) without re-scanning.
     */
    static MeshExportResult ReprocessRawMeshAndExport(
        const std::string& raw_mesh_path,
        const std::string& output_glb_path,
        const std::string& output_obj_path,
        const TsdfPostProcessConfig& config);

    /**
     * Exports active TSDF voxels as a 3D mesh (.glb and .obj) representing the voxel grid.
     */
    MeshExportResult ExportVoxelMesh(
        const std::string& output_glb_path,
        const std::string& output_obj_path,
        float min_weight = 0.0f);

    /**
     * Queries the TSDF value, cumulative weight, and RGB color at a 3D world point.
     * Returns true if the containing voxel block is allocated and has weight > 0.
     */
    bool QueryTsdfAtWorldPoint(
        const Eigen::Vector3f& p_w,
        float& out_tsdf,
        float& out_weight,
        Eigen::Vector3f* out_color = nullptr) const;

    int GetIntegratedKeyframeCount() const;
    size_t GetAllocatedBlockCount() const;
    size_t GetActiveVoxelCount(float min_weight = 0.0f) const;
    size_t GetAllocatedBytesEstimate() const;
    size_t GetSlidingWindowSize() const;
    std::deque<MetricKeyframe> GetSlidingWindowSnapshot() const;

    double GetLastIntegrationLatencyMs() const;
    size_t GetLastConsistencyRejectedPixels() const;
    size_t GetLastRoiAcceptedPixels() const;

    float GetVoxelLength() const noexcept { return voxel_length_; }
    float GetSdfTrunc() const noexcept { return sdf_trunc_; }

private:
    static float SampleReferenceDepth(
        const float* depth_map,
        int width,
        int height,
        float u,
        float v);

    float voxel_length_ = kDefaultVoxelLengthM;
    float sdf_trunc_ = kDefaultSdfTruncM;
    int volume_unit_resolution_ = kDefaultVolumeUnitResolution;
    int depth_sampling_stride_ = kDefaultDepthSamplingStride;

    mutable std::mutex volume_mutex_;
    std::unique_ptr<open3d::pipelines::integration::ScalableTSDFVolume> volume_;

    Eigen::AlignedBox3f roi_box_world_;
    bool roi_clipping_enabled_ = true;
    std::deque<MetricKeyframe> keyframe_window_;
    std::vector<MetricKeyframe> spatial_ref_bank_;
    bool multi_view_consistency_enabled_ = true;
    size_t consistency_window_size_ = kDefaultConsistencyWindowSize;
    size_t max_spatial_ref_bank_size_ = kDefaultMaxSpatialRefBankSize;
    float max_rel_depth_diff_ = kDefaultMaxRelativeDepthDiff;
    float consistency_far_depth_start_m_ = kDefaultConsistencyFarDepthStartM;
    float consistency_far_depth_slope_per_m_ = kDefaultConsistencyFarDepthSlopePerM;
    float consistency_far_depth_max_boost_ = kDefaultConsistencyFarDepthMaxBoost;
    int extract_weight_low_kf_threshold_ = kDefaultExtractWeightLowKfThreshold;
    int extract_weight_mid_kf_threshold_ = kDefaultExtractWeightMidKfThreshold;
    float extract_weight_low_kf_ = kDefaultExtractWeightLowKf;
    float extract_weight_mid_kf_ = kDefaultExtractWeightMidKf;
    float extract_weight_high_kf_ = kDefaultExtractWeightHighKf;
    float extract_weight_large_scene_ = kDefaultExtractWeightLargeScene;
    float min_integration_depth_m_ = kDefaultMinIntegrationDepthM;
    float max_integration_depth_m_ = kDefaultMaxIntegrationDepthM;
    TsdfPostProcessConfig post_process_config_{};
    open3d::pipelines::integration::MeshExtractionMethod extraction_method_ =
        open3d::pipelines::integration::MeshExtractionMethod::MarchingCubes;

    int integrated_keyframe_count_ = 0;
    size_t max_memory_bytes_ = 0;
    bool logged_memory_budget_reached_ = false;
    double last_integration_latency_ms_ = 0.0;
    size_t last_consistency_rejected_pixels_ = 0;
    size_t last_roi_accepted_pixels_ = 0;
};

}  // namespace pocketscan

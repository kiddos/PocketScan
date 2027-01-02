#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "arcore_tracker.h"
#include "depth_estimator.h"
#include "keyframe_packet.h"
#include "keyframe_recorder.h"
#include "lock_free_ring_buffer.h"
#include "g2o_bundle_adjuster.h"
#include "loop_closure_icp_refiner.h"
#include "metric_depth_aligner.h"
#include "multiview_depth_refiner.h"
#include "pose_graph.h"
#include "scan_config.h"
#include "sift_anchor_estimator.h"
#include "tsdf_volume_manager.h"

namespace pocketscan {

/**
 * Lock-free telemetry snapshot returned on every GL render frame (OnDrawFrame)
 * matching Kotlin's `app.kiddos.pocketscan.engine.ScanProgress`.
 */
struct ScanProgress {
    int keyframe_count = 0;
    float last_inference_ms = 0.0f;
    float last_scale_factor = 1.0f;
    int matched_sparse_points = 0;
    int tracking_state = static_cast<int>(AR_TRACKING_STATE_PAUSED);
    float pos_x = 0.0f;
    float pos_y = 0.0f;
    float pos_z = 0.0f;
    float trans_x = 0.0f;
    float trans_y = 0.0f;
    float trans_z = 0.0f;
    float trans_distance = 0.0f;
    int live_arcore_points = 0;
    int live_sift_points = 0;
    float tsdf_memory_mb = 0.0f;
    float tsdf_memory_limit_mb = 0.0f;
    float process_rss_mb = 0.0f;
    bool tsdf_memory_budget_reached = false;
};

/**
 * Mesh extraction and file export summary matching Kotlin's
 * `app.kiddos.pocketscan.engine.MeshExportSummary`.
 */
struct MeshExportSummary {
    bool success = false;
    int vertex_count = 0;
    int triangle_count = 0;
    std::string glb_path;
    std::string obj_path;
    std::string error_message;
    bool is_watertight = false;
    int boundary_edge_count = 0;
};

/**
 * Snapshot of the live reconstructed TSDF triangle mesh for AR world-space preview rendering.
 * `vertices` stores 9 interleaved floats per vertex: [x, y, z, nx, ny, nz, r, g, b].
 * `indices` stores 3 vertex indices per triangle.
 */
struct PreviewMeshSnapshot {
    uint64_t version = 0;
    std::vector<float> vertices;
    std::vector<int32_t> indices;
};

/**
 * Configuration parameters for initializing `ReconstructionPipeline`.
 */
struct PipelineConfig {
    AAssetManager* asset_manager = nullptr;
    std::string cache_dir;
    std::string model_asset_path =
        ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthAnythingV2Small);
    std::string hardware_depth_fallback_model_path =
        ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthAnythingV2Small);
    float voxel_size_meters = TsdfVolumeManager::kDefaultVoxelLengthM;
    float sdf_trunc_meters = TsdfVolumeManager::kDefaultSdfTruncM;
    int volume_unit_resolution = TsdfVolumeManager::kDefaultVolumeUnitResolution;
    int depth_sampling_stride = TsdfVolumeManager::kDefaultDepthSamplingStride;
    int target_depth_width = 0;
    int target_depth_height = 0;
    DepthEstimatorOptions depth_options{};
};

/**
 * Queue payload sent from `depth_worker_` to `tsdf_worker_`.
 * Keeps PoseGraph inputs off `MetricKeyframe` so the cached re-integration
 * vector stays lightweight.
 */
struct TsdfQueueItem {
    MetricKeyframe metric_kf;
    bool add_to_pose_graph = false;
    std::vector<Eigen::Vector4f> pgo_world_pts;
    float depth_scale = 1.0f;
    float depth_shift = 0.0f;
    size_t arcore_anchor_count = 0;
    std::vector<SiftKeypoint> precomputed_2d_sift;

    TsdfQueueItem() = default;
    TsdfQueueItem(MetricKeyframe&& kf) : metric_kf(std::move(kf)) {}
    TsdfQueueItem(const MetricKeyframe& kf) : metric_kf(kf) {}
};

/**
 * Phase 5.2: Multi-Threaded End-to-End 3D Reconstruction Pipeline Orchestrator.
 *
 * Responsibilities:
 *   1. Owns `ArCoreTracker`, `DepthEstimator`, `MetricDepthAligner`,
 *      `TsdfVolumeManager`, `PoseGraph`, `LoopClosureIcpRefiner`,
 *      `G2oBundleAdjuster`, `SiftAnchorEstimator`, and two bounded SPSC lock-free
 *      ring buffers (`capture_to_depth_queue_`, `depth_to_tsdf_queue_`).
 *   2. Spawns two dedicated background threads (`depth_worker_`, `tsdf_worker_`)
 *      on `Init()` and joins them cleanly on `Shutdown()`.
 *   3. Exposes lock-free atomic telemetry (`keyframe_count_`, `last_inference_ms_`,
 *      `last_scale_factor_`, `matched_sparse_points_`, `tracking_state_`) read by
 *      `OnDrawFrame()` with zero lock contention.
 *   4. Coordinates queue draining (`FlushInFlightQueues`), volume resets
 *      (`ResetVolume`), and Marching Cubes + 4-stage post-processing mesh export
 *      (`ExtractAndExportMesh`).
 */
class ReconstructionPipeline {
public:
    static constexpr size_t kQueueCapacity = 4;
    static constexpr size_t kDepthToTsdfQueueCapacity = 16;
    static constexpr size_t kDefaultMaxCachedKeyframesForReintegration = 240;
    static constexpr size_t kDefaultPreviewMeshMaxTriangles = 50000;
    static constexpr int kDefaultPreviewMeshKeyframeInterval = 3;
    static constexpr int64_t kDefaultPreviewMeshMinIntervalMs = 2000;

    ReconstructionPipeline();
    virtual ~ReconstructionPipeline();

    ReconstructionPipeline(const ReconstructionPipeline&) = delete;
    ReconstructionPipeline& operator=(const ReconstructionPipeline&) = delete;

    /**
     * Initializes the LiteRT depth estimator, configures the Open3D TSDF volume,
     * resets pipeline state, and spawns the background `depth_worker_` and
     * `tsdf_worker_` threads.
     */
    bool Init(
        AAssetManager* asset_manager,
        const std::string& cache_dir,
        const std::string& model_asset_path =
            ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthAnythingV2Small),
        float voxel_size_meters = TsdfVolumeManager::kDefaultVoxelLengthM,
        float sdf_trunc_meters = TsdfVolumeManager::kDefaultSdfTruncM,
        const DepthEstimatorOptions& depth_options = {},
        const std::string& hardware_depth_fallback_model_path =
            ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthAnythingV2Small));

    /**
     * Overload accepting a full `PipelineConfig` struct.
     */
    bool Init(const PipelineConfig& config);

    /**
     * Dynamically reconfigures the depth estimation model and/or TSDF volume parameters
     * without tearing down the ARCore session or stopping background worker threads.
     * Pauses workers, drains in-flight items, re-initializes LiteRT interpreter with the
     * requested model, reconfigures the TSDF volume, and resumes processing.
     */
    bool Reconfigure(
        AAssetManager* asset_manager,
        const std::string& cache_dir,
        const std::string& model_asset_path =
            ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthAnythingV2Small),
        float voxel_size_meters = TsdfVolumeManager::kDefaultVoxelLengthM,
        float sdf_trunc_meters = TsdfVolumeManager::kDefaultSdfTruncM,
        const DepthEstimatorOptions& depth_options = {},
        const std::string& hardware_depth_fallback_model_path =
            ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthAnythingV2Small));

    bool Reconfigure(const PipelineConfig& config);

    /**
     * Signals background worker threads to stop, joins `depth_worker_` and
     * `tsdf_worker_`, clears in-flight queues, and releases LiteRT resources.
     */
    void Shutdown();

    /**
     * Resumes the underlying ARCore session.
     */
    bool OnResume(void* env, void* app_context, void* activity);

    /**
     * Pauses the underlying ARCore session.
     */
    void OnPause();

    /**
     * Updates the display rotation and viewport dimensions on the ARCore session.
     */
    void OnSurfaceChanged(int display_rotation, int width, int height);

    /**
     * Configures the 3D Region-of-Interest (ROI) bounding box in world coordinates
     * on both `ArCoreTracker` (for ROI anchor relocalization) and `TsdfVolumeManager`.
     */
    void SetRoiBoundingBox(
        float min_x, float min_y, float min_z,
        float max_x, float max_y, float max_z);

    void SetRoiBoundingBox(const Eigen::AlignedBox3f& roi_box_world);
    void SetRoiClippingEnabled(bool enabled);
    void SetMaxDepthMeters(float max_depth_m);

    /**
     * Optional override for the depth inference/alignment resolution (0 = use
     * model's native input dimensions).
     */
    void SetTargetDepthResolution(int width, int height);

    /**
     * Updates g2o Bundle Adjustment parameters (thread-safe, applies live to
     * subsequent sliding-window and export-time global BA runs).
     */
    void SetMinDepthMeters(float min_depth_m);
    float GetMinDepthMeters() const noexcept;
    void SetMaxCachedKeyframesForReintegration(size_t max_keyframes) noexcept;
    size_t GetMaxCachedKeyframesForReintegration() const noexcept;
    void SetPreviewMeshConfig(
        size_t max_triangles,
        int keyframe_interval,
        int64_t min_interval_ms) noexcept;
    size_t GetPreviewMeshMaxTriangles() const noexcept;
    int GetPreviewMeshKeyframeInterval() const noexcept;
    int64_t GetPreviewMeshMinIntervalMs() const noexcept;
    void SetMaxSpatialRefBankSize(size_t max_size);
    size_t GetMaxSpatialRefBankSize() const;

    void SetBaConfig(const BaConfig& config);
    BaConfig GetBaConfig() const;

    void SetSequentialIcpConfig(const SequentialIcpConfig& config);
    SequentialIcpConfig GetSequentialIcpConfig() const;

    void SetAlignerConfig(const MetricDepthAlignerConfig& config);
    const MetricDepthAlignerConfig& GetAlignerConfig() const noexcept;
    void SetGatekeeperConfig(const KeyframeGatekeeperConfig& config) noexcept;
    const KeyframeGatekeeperConfig& GetGatekeeperConfig() const noexcept;
    void SetPostProcessConfig(const TsdfPostProcessConfig& config);
    TsdfPostProcessConfig GetPostProcessConfig() const;

    void SetDepthRefinementMode(DepthRefinementMode mode);
    void SetMeshSmoothingMode(MeshSmoothingMode mode);
    void SetExportOptions(const MeshExportOptions& options);
    MeshExportOptions GetExportOptions() const;
    void SetExportMultiViewRefinementConfig(const ExportMultiViewRefinementConfig& config) noexcept {
        export_mv_config_ = config;
    }
    const ExportMultiViewRefinementConfig& GetExportMultiViewRefinementConfig() const noexcept {
        return export_mv_config_;
    }
    void SetMeshExtractionMethod(open3d::pipelines::integration::MeshExtractionMethod method);
    open3d::pipelines::integration::MeshExtractionMethod GetMeshExtractionMethod() const;

    /**
     * Steps the ARCore session on the 60 FPS OpenGL render thread, enqueues a
     * `KeyframePacket` into `capture_to_depth_queue_` if the 3-stage keyframe
     * gatekeeper triggers, and returns atomic `ScanProgress` telemetry with
     * zero lock contention.
     */
    ScanProgress OnDrawFrame(uint32_t camera_texture_id);

    /**
     * Directly enqueues a captured `KeyframePacket` into `capture_to_depth_queue_`
     * and wakes `depth_worker_`.
     */
    bool EnqueueKeyframePacket(KeyframePacket&& packet);
    bool EnqueueKeyframePacket(const KeyframePacket& packet);

    /**
     * Waits until both `capture_to_depth_queue_` and `depth_to_tsdf_queue_` are
     * empty and neither `depth_worker_` nor `tsdf_worker_` has an item in flight.
     */
    bool FlushInFlightQueues(int timeout_ms = 10000);

    /**
     * Clears in-flight queues, resets the TSDF volume, keyframe gatekeeper,
     * metric depth aligner, pose graph optimizer, and zeroes telemetry counters.
     */
    void ResetVolume();

    /**
     * Stops capturing and depth inference immediately, drops queued un-inferred raw
     * keyframes, unloads the LiteRT model/delegate to free RAM/VRAM, and drains only
     * already-inferred keyframes in `depth_to_tsdf_queue_` (skipping live preview mesh
     * updates) so reconstruction can use all available compute and memory.
     */
    void StopDepthInferenceForReconstruction(int tsdf_drain_timeout_ms = 10000);

    bool IsDepthInferenceStopped() const noexcept {
        return depth_stopped_.load(std::memory_order_acquire);
    }

    /**
     * Flushes all in-flight keyframes in `capture_to_depth_queue_` and
     * `depth_to_tsdf_queue_`, runs Marching Cubes + 4-stage mesh cleanup,
     * exports `.glb` and `.obj` files, and returns a `MeshExportSummary`.
     */
    MeshExportSummary ExtractAndExportMesh(
        const std::string& output_glb_path,
        const std::string& output_obj_path,
        size_t max_triangles = TsdfVolumeManager::kDefaultMaxMeshTriangles,
        const std::string& raw_mesh_cache_path = "");

    /**
     * Lock-free read of the 5 atomic telemetry counters.
     */
    ScanProgress GetScanProgress() const noexcept;

    /**
     * Phase 5.3 Overlay Helpers:
     *   - `GetLatestSparsePoints`: Returns the latest sparse 3D feature points
     *     (`[x, y, z, confidence]^T`) for `ScanOverlayRenderer`.
     *   - `GetLatestDepthHeatmapRgba`: Generates a Picture-in-Picture (PiP) RGBA8888
     *     metric depth heatmap of size `dst_w x dst_h` from the latest aligned depth frame.
     *   - `GetRoiWireframeVertices`: Generates the 12 wireframe edges (24 vertices = 72 floats)
     *     of the currently configured 3D ROI bounding box.
     */

    std::vector<Eigen::Vector4f> GetLatestSparsePoints(size_t max_points = 256) const;
    std::vector<Eigen::Vector4f> GetLatestSiftPoints(size_t max_points = 512) const;
    void GetCameraTextureUvs(float* out_uvs) const noexcept;
    void GetCpuImageTextureUvs(float* out_uvs) const noexcept;
    bool GetCameraViewProjectionMatrix(float* out_16_floats) const noexcept;
    bool GetLatestDepthHeatmapRgba(
        int dst_w,
        int dst_h,
        std::vector<uint8_t>& out_rgba,
        float min_depth_m = TsdfVolumeManager::kDefaultMinIntegrationDepthM,
        float max_depth_m = TsdfVolumeManager::kDefaultMaxIntegrationDepthM) const;
    void GetRoiWireframeVertices(std::vector<float>& out_vertices) const;

    /**
     * Live 3D mesh preview controls & snapshot accessors for AR world-space overlay rendering.
     */
    void SetMeshPreviewEnabled(bool enabled) noexcept;
    bool IsMeshPreviewEnabled() const noexcept {
        return mesh_preview_enabled_.load(std::memory_order_relaxed);
    }
    void SetKeyframeRecordingConfig(bool enabled, const std::string& output_dir);
    int GetRecordedKeyframeCount() const noexcept {
        return keyframe_recorder_.GetRecordedKeyframeCount();
    }
    void FlushKeyframeRecorder() { keyframe_recorder_.Flush(); }
    void SetCaptureEnabled(bool enabled) noexcept;
    bool IsCaptureEnabled() const noexcept {
        return capture_enabled_.load(std::memory_order_acquire);
    }
    uint64_t GetPreviewMeshVersion() const noexcept {
        return preview_mesh_version_.load(std::memory_order_acquire);
    }
    bool CopyPreviewMesh(PreviewMeshSnapshot& out_snapshot) const;

    bool IsRunning() const noexcept { return running_.load(std::memory_order_acquire); }
    int GetKeyframeCount() const noexcept { return keyframe_count_.load(std::memory_order_relaxed); }
    float GetLastInferenceMs() const noexcept { return last_inference_ms_.load(std::memory_order_relaxed); }
    float GetLastScaleFactor() const noexcept { return last_scale_factor_.load(std::memory_order_relaxed); }
    int GetMatchedSparsePoints() const noexcept { return matched_sparse_points_.load(std::memory_order_relaxed); }
    int GetTrackingState() const noexcept { return tracking_state_.load(std::memory_order_relaxed); }

    LockFreeRingBuffer<KeyframePacket, kQueueCapacity>& GetCaptureToDepthQueue() noexcept {
        return capture_to_depth_queue_;
    }
    const LockFreeRingBuffer<KeyframePacket, kQueueCapacity>& GetCaptureToDepthQueue() const noexcept {
        return capture_to_depth_queue_;
    }

    LockFreeRingBuffer<TsdfQueueItem, kDepthToTsdfQueueCapacity>& GetDepthToTsdfQueue() noexcept {
        return depth_to_tsdf_queue_;
    }
    const LockFreeRingBuffer<TsdfQueueItem, kDepthToTsdfQueueCapacity>& GetDepthToTsdfQueue() const noexcept {
        return depth_to_tsdf_queue_;
    }

    ArCoreTracker& GetArCoreTracker() noexcept { return arcore_tracker_; }
    const ArCoreTracker& GetArCoreTracker() const noexcept { return arcore_tracker_; }

    DepthEstimator& GetDepthEstimator() noexcept { return depth_estimator_; }
    const DepthEstimator& GetDepthEstimator() const noexcept { return depth_estimator_; }

    MetricDepthAligner& GetMetricDepthAligner() noexcept { return metric_aligner_; }
    const MetricDepthAligner& GetMetricDepthAligner() const noexcept { return metric_aligner_; }

    TsdfVolumeManager& GetTsdfVolumeManager() noexcept { return tsdf_manager_; }
    const TsdfVolumeManager& GetTsdfVolumeManager() const noexcept { return tsdf_manager_; }

    PoseGraph& GetPoseGraph() noexcept { return pose_graph_; }
    const PoseGraph& GetPoseGraph() const noexcept { return pose_graph_; }

    LoopClosureIcpRefiner& GetLoopClosureIcpRefiner() noexcept { return loop_icp_refiner_; }
    const LoopClosureIcpRefiner& GetLoopClosureIcpRefiner() const noexcept { return loop_icp_refiner_; }

    G2oBundleAdjuster& GetBundleAdjuster() noexcept { return bundle_adjuster_; }
    const G2oBundleAdjuster& GetBundleAdjuster() const noexcept { return bundle_adjuster_; }

    SiftAnchorEstimator& GetSiftAnchorEstimator() noexcept { return sift_anchor_estimator_; }
    const SiftAnchorEstimator& GetSiftAnchorEstimator() const noexcept { return sift_anchor_estimator_; }

protected:
    void ProcessMetricKeyframeOnTsdfWorker(const MetricKeyframe& metric_kf);
    void ClearCachedKeyframes();

    // Owned pipeline components
    ArCoreTracker arcore_tracker_;
    DepthEstimator depth_estimator_;
    MetricDepthAligner metric_aligner_;
    TsdfVolumeManager tsdf_manager_;
    PoseGraph pose_graph_;
    LoopClosureIcpRefiner loop_icp_refiner_;
    G2oBundleAdjuster bundle_adjuster_;
    SiftAnchorEstimator sift_anchor_estimator_;
    ExportMultiViewRefinementConfig export_mv_config_{};
    KeyframeRecorder keyframe_recorder_;

    // Bounded SPSC lock-free ring buffers
    LockFreeRingBuffer<KeyframePacket, kQueueCapacity> capture_to_depth_queue_;
    LockFreeRingBuffer<TsdfQueueItem, kDepthToTsdfQueueCapacity> depth_to_tsdf_queue_;

    std::atomic<bool> capture_enabled_{true};
    std::atomic<int> keyframe_count_{0};
    std::atomic<float> last_scale_factor_{1.0f};
    std::atomic<int> matched_sparse_points_{0};
    std::atomic<int> tracking_state_{static_cast<int>(AR_TRACKING_STATE_PAUSED)};

    std::condition_variable depth_cv_;

    mutable std::mutex integrated_keyframes_mutex_;
    std::vector<MetricKeyframe> integrated_keyframes_;
    // Keyframes integrated into the TSDF but not cached (cache full). When non-zero,
    // post-optimization re-integration is skipped: resetting the volume and replaying
    // only the cached subset would silently delete the uncached surface observations.
    size_t uncached_integrated_keyframes_ = 0;

private:
    void DepthWorkerLoop();
    void TsdfWorkerLoop();
    void ProcessKeyframeOnDepthWorker(KeyframePacket&& packet);
    void ProcessHardwareDepthKeyframe(KeyframePacket&& packet);
    void ProcessTsdfQueueItem(TsdfQueueItem&& item);
    bool AreQueuesAndWorkersIdle() const noexcept;
    void ClearPreviewMesh();
    void MaybeUpdatePreviewMesh(int integrated_keyframes);
    void RefreshMemoryTelemetry() noexcept;

    // Dedicated background worker threads
    std::thread depth_worker_;
    std::thread tsdf_worker_;

    std::atomic<bool> running_{false};
    std::atomic<bool> depth_stopped_{false};
    std::atomic<bool> pausing_workers_{false};
    std::atomic<bool> depth_in_flight_{false};
    std::atomic<bool> tsdf_in_flight_{false};

    std::atomic<bool> is_hardware_depth_mode_{false};
    std::atomic<int> target_depth_width_{0};
    std::atomic<int> target_depth_height_{0};

    // Lock-free atomic telemetry read by OnDrawFrame() with zero lock contention
    alignas(64) std::atomic<float> last_inference_ms_{0.0f};
    std::atomic<float> tsdf_memory_mb_{0.0f};
    std::atomic<float> tsdf_memory_limit_mb_{0.0f};
    std::atomic<float> process_rss_mb_{0.0f};
    std::atomic<bool> tsdf_memory_budget_reached_{false};

    // Condition variables for low-power background worker wakeup and queue draining
    mutable std::mutex worker_mutex_;
    mutable std::mutex depth_estimator_mutex_;
    std::condition_variable tsdf_cv_;
    std::condition_variable idle_cv_;

    // Phase 5.3 overlay snapshot state
    mutable std::mutex overlay_mutex_;
    std::vector<Eigen::Vector4f> latest_sparse_points_;
    std::vector<float> latest_metric_depth_;
    int latest_depth_w_ = 0;
    int latest_depth_h_ = 0;

    // Live 3D preview mesh state (produced by tsdf_worker_, consumed by GL thread via JNI)
    std::atomic<bool> mesh_preview_enabled_{true};
    std::atomic<size_t> max_cached_keyframes_for_reintegration_{kDefaultMaxCachedKeyframesForReintegration};
    std::atomic<size_t> preview_mesh_max_triangles_{kDefaultPreviewMeshMaxTriangles};
    std::atomic<int> preview_mesh_keyframe_interval_{kDefaultPreviewMeshKeyframeInterval};
    std::atomic<int64_t> preview_mesh_min_interval_ms_{kDefaultPreviewMeshMinIntervalMs};
    std::atomic<float> min_depth_m_{TsdfVolumeManager::kDefaultMinIntegrationDepthM};
    std::atomic<uint64_t> preview_mesh_version_{0};
    mutable std::mutex preview_mesh_mutex_;
    PreviewMeshSnapshot latest_preview_mesh_;
    int last_preview_keyframe_count_ = 0;
    std::chrono::steady_clock::time_point last_preview_extract_time_{};
};

}  // namespace pocketscan

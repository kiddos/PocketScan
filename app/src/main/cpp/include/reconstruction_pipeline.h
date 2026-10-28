#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "arcore_tracker.h"
#include "depth_estimator.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "metric_depth_aligner.h"
#include "pose_graph_optimizer.h"
#include "scan_config.h"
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
};

/**
 * Configuration parameters for initializing `ReconstructionPipeline`.
 */
struct PipelineConfig {
    AAssetManager* asset_manager = nullptr;
    std::string cache_dir;
    std::string model_asset_path = "models/depth_anything_v2_small_fp16.tflite";
    float voxel_size_meters = TsdfVolumeManager::kDefaultVoxelLengthM;
    float sdf_trunc_meters = TsdfVolumeManager::kDefaultSdfTruncM;
    int volume_unit_resolution = TsdfVolumeManager::kDefaultVolumeUnitResolution;
    int depth_sampling_stride = TsdfVolumeManager::kDefaultDepthSamplingStride;
    int target_depth_width = 0;
    int target_depth_height = 0;
    DepthEstimatorOptions depth_options{};
};

/**
 * Phase 5.2: Multi-Threaded End-to-End 3D Reconstruction Pipeline Orchestrator.
 *
 * Responsibilities:
 *   1. Owns `ArCoreTracker`, `DepthEstimator`, `MetricDepthAligner`,
 *      `TsdfVolumeManager`, `PoseGraphOptimizer`, and two bounded SPSC lock-free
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

    ReconstructionPipeline();
    ~ReconstructionPipeline();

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
        const std::string& model_asset_path = "models/depth_anything_v2_small_fp16.tflite",
        float voxel_size_meters = TsdfVolumeManager::kDefaultVoxelLengthM,
        float sdf_trunc_meters = TsdfVolumeManager::kDefaultSdfTruncM,
        const DepthEstimatorOptions& depth_options = {});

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
        const std::string& model_asset_path = "models/depth_anything_v2_small_fp16.tflite",
        float voxel_size_meters = TsdfVolumeManager::kDefaultVoxelLengthM,
        float sdf_trunc_meters = TsdfVolumeManager::kDefaultSdfTruncM,
        const DepthEstimatorOptions& depth_options = {});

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

    /**
     * Optional override for the depth inference/alignment resolution (0 = use
     * model's native input dimensions).
     */
    void SetTargetDepthResolution(int width, int height);

    /**
     * Steps the ARCore session on the 60 FPS OpenGL render thread, enqueues a
     * `KeyframePacket` into `capture_to_depth_queue_` if the 3-stage keyframe
     * gatekeeper triggers, and returns atomic `ScanProgress` telemetry with
     * zero lock contention.
     */
    ScanProgress OnDrawFrame(uint32_t camera_texture_id);

    /**
     * Feeds a `MockArFrameInput` through `ArCoreTracker` into `capture_to_depth_queue_`
     * for deterministic unit and integration testing, returning current `ScanProgress`.
     */
    ScanProgress ProcessMockFrame(const MockArFrameInput& mock_frame);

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
     * Flushes all in-flight keyframes in `capture_to_depth_queue_` and
     * `depth_to_tsdf_queue_`, runs Marching Cubes + 4-stage mesh cleanup,
     * exports `.glb` and `.obj` files, and returns a `MeshExportSummary`.
     */
    MeshExportSummary ExtractAndExportMesh(
        const std::string& output_glb_path,
        const std::string& output_obj_path,
        size_t max_triangles = TsdfVolumeManager::kDefaultMaxMeshTriangles);

    /**
     * Lock-free read of the 5 atomic telemetry counters.
     */
    ScanProgress GetScanProgress() const noexcept;

    /**
     * Phase 5.3 Overlay & Emulator Simulation Helpers:
     *   - `SetSyntheticScanEnabled`: Enables synthetic keyframe generation during
     *     `OnDrawFrame` when running on an emulator or device without an active
     *     ARCore session.
     *   - `StepSyntheticScanFrame`: Feeds one synthetic keyframe viewing the center
     *     of the active 3D ROI bounding box through `ProcessMockFrame`.
     *   - `GetLatestSparsePoints`: Returns the latest sparse 3D feature points
     *     (`[x, y, z, confidence]^T`) for `ScanOverlayRenderer`.
     *   - `GetLatestDepthHeatmapRgba`: Generates a Picture-in-Picture (PiP) RGBA8888
     *     metric depth heatmap of size `dst_w x dst_h` from the latest aligned depth frame.
     *   - `GetRoiWireframeVertices`: Generates the 12 wireframe edges (24 vertices = 72 floats)
     *     of the currently configured 3D ROI bounding box.
     */
    void SetSyntheticScanEnabled(bool enabled) noexcept;
    bool IsSyntheticScanEnabled() const noexcept {
        return synthetic_scan_enabled_.load(std::memory_order_relaxed);
    }
    bool StepSyntheticScanFrame();

    std::vector<Eigen::Vector4f> GetLatestSparsePoints(size_t max_points = 256) const;
    void GetCameraTextureUvs(float* out_uvs) const noexcept;
    bool GetLatestDepthHeatmapRgba(
        int dst_w,
        int dst_h,
        std::vector<uint8_t>& out_rgba,
        float min_depth_m = TsdfVolumeManager::kMinIntegrationDepthM,
        float max_depth_m = TsdfVolumeManager::kMaxIntegrationDepthM) const;
    void GetRoiWireframeVertices(std::vector<float>& out_vertices) const;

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

    LockFreeRingBuffer<MetricKeyframe, kQueueCapacity>& GetDepthToTsdfQueue() noexcept {
        return depth_to_tsdf_queue_;
    }
    const LockFreeRingBuffer<MetricKeyframe, kQueueCapacity>& GetDepthToTsdfQueue() const noexcept {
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

    PoseGraphOptimizer& GetPoseGraphOptimizer() noexcept { return pose_graph_optimizer_; }
    const PoseGraphOptimizer& GetPoseGraphOptimizer() const noexcept { return pose_graph_optimizer_; }

private:
    void DepthWorkerLoop();
    void TsdfWorkerLoop();
    void ProcessKeyframeOnDepthWorker(KeyframePacket&& packet);
    void ProcessHardwareDepthKeyframe(KeyframePacket&& packet);
    void ProcessMetricKeyframeOnTsdfWorker(const MetricKeyframe& metric_kf);
    bool AreQueuesAndWorkersIdle() const noexcept;

    // Owned pipeline components
    ArCoreTracker arcore_tracker_;
    DepthEstimator depth_estimator_;
    MetricDepthAligner metric_aligner_;
    TsdfVolumeManager tsdf_manager_;
    PoseGraphOptimizer pose_graph_optimizer_;

    // Bounded SPSC lock-free ring buffers (capacity = 4)
    LockFreeRingBuffer<KeyframePacket, kQueueCapacity> capture_to_depth_queue_;
    LockFreeRingBuffer<MetricKeyframe, kQueueCapacity> depth_to_tsdf_queue_;

    // Dedicated background worker threads
    std::thread depth_worker_;
    std::thread tsdf_worker_;

    std::atomic<bool> running_{false};
    std::atomic<bool> pausing_workers_{false};
    std::atomic<bool> depth_in_flight_{false};
    std::atomic<bool> tsdf_in_flight_{false};

    std::atomic<bool> is_hardware_depth_mode_{false};
    std::atomic<int> target_depth_width_{0};
    std::atomic<int> target_depth_height_{0};

    // Lock-free atomic telemetry read by OnDrawFrame() with zero lock contention
    alignas(64) std::atomic<int> keyframe_count_{0};
    std::atomic<float> last_inference_ms_{0.0f};
    std::atomic<float> last_scale_factor_{1.0f};
    std::atomic<int> matched_sparse_points_{0};
    std::atomic<int> tracking_state_{static_cast<int>(AR_TRACKING_STATE_PAUSED)};

    // Condition variables for low-power background worker wakeup and queue draining
    mutable std::mutex worker_mutex_;
    std::condition_variable depth_cv_;
    std::condition_variable tsdf_cv_;
    std::condition_variable idle_cv_;

    // Phase 5.3 overlay snapshot & synthetic emulator scan state
    mutable std::mutex overlay_mutex_;
    std::vector<Eigen::Vector4f> latest_sparse_points_;
    std::vector<float> latest_metric_depth_;
    int latest_depth_w_ = 0;
    int latest_depth_h_ = 0;

    std::atomic<bool> synthetic_scan_enabled_{false};
    std::atomic<uint64_t> synthetic_draw_frame_tick_{0};
    std::atomic<uint64_t> synthetic_keyframes_emitted_{0};
};

}  // namespace pocketscan

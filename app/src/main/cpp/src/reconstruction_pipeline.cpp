#include "reconstruction_pipeline.h"
#include "image_preprocess_neon.h"
#include "pocketscan_log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"

#ifdef __ANDROID__
#include <pthread.h>
#include <sys/resource.h>
#endif

#define LOGI(...) POCKETSCAN_LOGI("PocketScanPipeline", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanPipeline", __VA_ARGS__)
#define LOGE(...) POCKETSCAN_LOGE("PocketScanPipeline", __VA_ARGS__)

namespace pocketscan {

namespace {

void SetBackgroundWorkerThreadPriority(const char* name) {
#ifdef __ANDROID__
    if (name != nullptr) {
        pthread_setname_np(pthread_self(), name);
    }
    // Matches Android Process.THREAD_PRIORITY_BACKGROUND so heavy compute
    // yields CPU to the UI thread, RenderThread, and GL thread.
    setpriority(PRIO_PROCESS, 0, 10);
#else
    (void)name;
#endif
}

constexpr int kWorkerPauseTimeoutMs = 5000;
constexpr int kDefaultNumCpuThreads = 4;
constexpr float kMaxDelegateWarmupMs = 2500.0f;
constexpr float kRoiLargeDiagThreshM = 2.60f;
constexpr float kRoiLargeDepthDiagFactor = 0.80f;
constexpr float kRoiLargeDepthMinM = 2.50f;
constexpr float kRoiLargeDepthMaxM = 4.50f;
constexpr float kRecoveredDepthMarginM = 0.60f;
constexpr float kLoopTransRoiDiagFactor = 0.18f;
constexpr float kLoopTransDepthFactor = 0.20f;
constexpr float kLoopTransMaxM = 0.90f;
constexpr float kMinMaxDepthSettingM = 0.50f;
constexpr float kMaxMaxDepthSettingM = 10.00f;
constexpr float kMinMinDepthSettingM = 0.02f;
constexpr float kMinDepthRangeSpanM = 0.10f;
constexpr float kDefaultMaxAuxPointDepthM = 4.50f;
constexpr size_t kMinPreviewTriangles = 1000;
constexpr int kPreviewClusterMaxAttempts = 3;
constexpr double kPreviewClusterGrowthFactor = 1.45;
constexpr uint16_t kHwDepthMinMm = 100;
constexpr uint16_t kHwDepthMaxMm = 3000;
constexpr float kHwDepthSilhouetteGradMPerPx = 0.04f;
constexpr float kReintPoseCorrThreshM = 0.002f;
constexpr float kReintScaleCorrThreshPct = 0.5f;
constexpr int kSlidingWindowMinSize = 4;
constexpr int kSlidingWindowMaxIters = 8;
constexpr size_t kAuxSiftMaxPoints = 512;
constexpr size_t kAuxSiftRecentKfs = 4;
constexpr size_t kMinBootstrapSift2dKps = 8;

std::string DeriveModelToken(const std::string& model_asset_path, const std::string& current_token) {
    if (!current_token.empty() && current_token != DepthEstimator::kDefaultModelToken) {
        return current_token;
    }
    std::string stem = model_asset_path;
    const size_t slash = stem.find_last_of("/\\");
    if (slash != std::string::npos) {
        stem = stem.substr(slash + 1);
    }
    const size_t dot = stem.find_last_of('.');
    if (dot != std::string::npos) {
        stem = stem.substr(0, dot);
    }
    return "pocketscan_" + stem;
}

/**
 * Converts relative (affine-invariant) disparity into a pseudo-metric depth map spanning
 * `[min_depth_m, max_depth_m]` for the PiP preview. Used when metric scale/shift alignment
 * fails (e.g., too few sparse ARCore correspondences) so the depth preview is still visible.
 * Uses robust 2nd/98th percentiles so outliers do not flatten the color range.
 */
std::vector<float> BuildRelativeDepthPreview(
    const std::vector<float>& disparity,
    float min_depth_m,
    float max_depth_m) {
    std::vector<float> out(disparity.size(), 0.0f);
    std::vector<float> samples;
    samples.reserve(disparity.size() / 4 + 1);
    for (size_t i = 0; i < disparity.size(); i += 4) {
        if (std::isfinite(disparity[i])) {
            samples.push_back(disparity[i]);
        }
    }
    if (samples.size() < 2) {
        return out;
    }
    const size_t lo_idx = samples.size() * 2 / 100;
    const size_t hi_idx = std::min(samples.size() - 1, samples.size() * 98 / 100);
    std::nth_element(samples.begin(), samples.begin() + lo_idx, samples.end());
    const float d_lo = samples[lo_idx];
    std::nth_element(samples.begin(), samples.begin() + hi_idx, samples.end());
    const float d_hi = samples[hi_idx];
    const float range = d_hi - d_lo;
    if (!(range > 1e-6f)) {
        return out;
    }
    const float span = max_depth_m - min_depth_m;
    for (size_t i = 0; i < disparity.size(); ++i) {
        const float d = disparity[i];
        if (!std::isfinite(d)) {
            continue;
        }
        // High disparity = near -> min depth; low disparity = far -> max depth
        const float t = std::clamp((d - d_lo) / range, 0.0f, 1.0f);
        out[i] = max_depth_m - t * span;
    }
    return out;
}

}  // namespace

namespace {

bool ResolveDepthModelConfig(
    const PipelineConfig& config,
    std::string& out_model_path,
    DepthEstimatorOptions& out_opts) {
    const bool is_hw_depth =
        (config.model_asset_path ==
         ScanConfigSpec::GetModelAssetPath(DepthModelType::kArcoreHardwareDepth));
    out_model_path =
        is_hw_depth ? config.hardware_depth_fallback_model_path : config.model_asset_path;

    out_opts = config.depth_options;
    out_opts.model_token =
        DeriveModelToken(out_model_path, out_opts.model_token);
    out_opts.num_cpu_threads = kDefaultNumCpuThreads;
#ifdef __ANDROID__
    // LiteRT 2.5 CompiledModel GPU (OpenCL/GL MLDrift) natively accelerates ViT ops
    // (BATCH_MATMUL, GELU, LayerNorm); warmup guard falls back to CPU if GPU is slow.
    out_opts.enable_gpu_delegate = true;
    out_opts.enable_nnapi_fallback = false;
    out_opts.enable_xnnpack_fallback = true;
    out_opts.skip_vit_gpu_nnapi = false;
    out_opts.enable_delegate_warmup_guard = true;
    out_opts.max_delegate_warmup_ms = kMaxDelegateWarmupMs;
#else
    out_opts.enable_gpu_delegate = false;
    out_opts.enable_nnapi_fallback = false;
    out_opts.enable_xnnpack_fallback = true;
#endif
    return is_hw_depth;
}

}  // namespace

ReconstructionPipeline::ReconstructionPipeline() = default;

ReconstructionPipeline::~ReconstructionPipeline() {
    Shutdown();
}

bool ReconstructionPipeline::Init(
    AAssetManager* asset_manager,
    const std::string& cache_dir,
    const std::string& model_asset_path,
    float voxel_size_meters,
    float sdf_trunc_meters,
    const DepthEstimatorOptions& depth_options,
    const std::string& hardware_depth_fallback_model_path) {
    PipelineConfig config;
    config.asset_manager = asset_manager;
    config.cache_dir = cache_dir;
    config.model_asset_path = model_asset_path;
    config.hardware_depth_fallback_model_path = hardware_depth_fallback_model_path;
    config.voxel_size_meters = voxel_size_meters;
    config.sdf_trunc_meters = sdf_trunc_meters;
    config.depth_options = depth_options;
    return Init(config);
}

bool ReconstructionPipeline::Init(const PipelineConfig& config) {
    Shutdown();

    std::string actual_model_path;
    DepthEstimatorOptions depth_opts;
    const bool is_hw_depth =
        ResolveDepthModelConfig(config, actual_model_path, depth_opts);
    is_hardware_depth_mode_.store(is_hw_depth, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> depth_lock(depth_estimator_mutex_);
        if (!depth_estimator_.Initialize(
                config.asset_manager,
                actual_model_path,
                config.cache_dir,
                depth_opts)) {
            LOGE("ReconstructionPipeline::Init failed to initialize DepthEstimator (%s)",
                 actual_model_path.c_str());
            return false;
        }
    }

    tsdf_manager_.ConfigureVolume(
        config.voxel_size_meters,
        config.sdf_trunc_meters,
        config.volume_unit_resolution,
        config.depth_sampling_stride);

    target_depth_width_.store(config.target_depth_width, std::memory_order_relaxed);
    target_depth_height_.store(config.target_depth_height, std::memory_order_relaxed);

    arcore_tracker_.ResetKeyframeState();
    metric_aligner_.Reset();
    pose_graph_.Reset();
    loop_icp_refiner_.Reset();
    bundle_adjuster_.Reset();
    sift_anchor_estimator_.Reset();
    ClearCachedKeyframes();
    keyframe_recorder_.Reset();
    ClearPreviewMesh();

    capture_to_depth_queue_.Clear();
    depth_to_tsdf_queue_.Clear();

    keyframe_count_.store(0, std::memory_order_relaxed);
    last_inference_ms_.store(0.0f, std::memory_order_relaxed);
    last_scale_factor_.store(1.0f, std::memory_order_relaxed);
    matched_sparse_points_.store(0, std::memory_order_relaxed);
    tracking_state_.store(static_cast<int>(AR_TRACKING_STATE_PAUSED), std::memory_order_relaxed);
    RefreshMemoryTelemetry();

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_.clear();
        latest_metric_depth_.clear();
        latest_depth_w_ = 0;
        latest_depth_h_ = 0;
    }

    capture_enabled_.store(true, std::memory_order_release);
    depth_stopped_.store(false, std::memory_order_release);
    pausing_workers_.store(false, std::memory_order_release);
    depth_in_flight_.store(false, std::memory_order_release);
    tsdf_in_flight_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);

    depth_worker_ = std::thread(&ReconstructionPipeline::DepthWorkerLoop, this);
    tsdf_worker_ = std::thread(&ReconstructionPipeline::TsdfWorkerLoop, this);

    LOGI("ReconstructionPipeline initialized (backend=%s, voxel=%.4fm, sdf_trunc=%.4fm)",
         is_hw_depth ? "ARCore_Hardware_Depth" : depth_estimator_.GetActiveBackendName(),
         static_cast<double>(config.voxel_size_meters),
         static_cast<double>(config.sdf_trunc_meters));
    return true;
}

bool ReconstructionPipeline::Reconfigure(
    AAssetManager* asset_manager,
    const std::string& cache_dir,
    const std::string& model_asset_path,
    float voxel_size_meters,
    float sdf_trunc_meters,
    const DepthEstimatorOptions& depth_options,
    const std::string& hardware_depth_fallback_model_path) {
    PipelineConfig config;
    config.asset_manager = asset_manager;
    config.cache_dir = cache_dir;
    config.model_asset_path = model_asset_path;
    config.hardware_depth_fallback_model_path = hardware_depth_fallback_model_path;
    config.voxel_size_meters = voxel_size_meters;
    config.sdf_trunc_meters = sdf_trunc_meters;
    config.depth_options = depth_options;
    return Reconfigure(config);
}

bool ReconstructionPipeline::Reconfigure(const PipelineConfig& config) {
    if (!running_.load(std::memory_order_acquire)) {
        return Init(config);
    }

    // 1. Pause workers cleanly without tearing down the ARCore session or worker threads
    pausing_workers_.store(true, std::memory_order_seq_cst);
    capture_to_depth_queue_.Clear();
    depth_to_tsdf_queue_.Clear();
    depth_cv_.notify_all();
    tsdf_cv_.notify_all();

    {
        std::unique_lock<std::mutex> lock(worker_mutex_);
        const bool paused_idle = idle_cv_.wait_for(
            lock,
            std::chrono::milliseconds(kWorkerPauseTimeoutMs),
            [this]() {
                return (!depth_in_flight_.load(std::memory_order_seq_cst) &&
                        !tsdf_in_flight_.load(std::memory_order_seq_cst)) ||
                       !running_.load(std::memory_order_acquire);
            });
        if (!paused_idle) {
            LOGW("Reconfigure: timed out waiting for workers to become idle (depth_in_flight=%d, tsdf_in_flight=%d)",
                 depth_in_flight_.load(std::memory_order_seq_cst) ? 1 : 0,
                 tsdf_in_flight_.load(std::memory_order_seq_cst) ? 1 : 0);
        }
    }

    capture_to_depth_queue_.Clear();
    depth_to_tsdf_queue_.Clear();

    // 2. Ensure model_token is unique per model to prevent GPU delegate serialization collisions
    std::string actual_model_path;
    DepthEstimatorOptions depth_opts;
    const bool is_hw_depth =
        ResolveDepthModelConfig(config, actual_model_path, depth_opts);
    is_hardware_depth_mode_.store(is_hw_depth, std::memory_order_relaxed);

    // 3. Re-initialize depth estimator with the new model (mutex-guarded against DepthWorker)
    {
        std::lock_guard<std::mutex> depth_lock(depth_estimator_mutex_);
        if (!depth_estimator_.Initialize(
                config.asset_manager,
                actual_model_path,
                config.cache_dir,
                depth_opts)) {
            LOGE("ReconstructionPipeline::Reconfigure failed to load DepthEstimator (%s)",
                 actual_model_path.c_str());
            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                pausing_workers_.store(false, std::memory_order_seq_cst);
            }
            depth_cv_.notify_all();
            tsdf_cv_.notify_all();
            return false;
        }
    }

    // 4. Reconfigure TSDF volume parameters
    tsdf_manager_.ConfigureVolume(
        config.voxel_size_meters,
        config.sdf_trunc_meters,
        config.volume_unit_resolution,
        config.depth_sampling_stride);

    // Reset target depth dimensions so depth worker adapts to the new model's resolution
    if (config.target_depth_width > 0 && config.target_depth_height > 0) {
        target_depth_width_.store(config.target_depth_width, std::memory_order_relaxed);
        target_depth_height_.store(config.target_depth_height, std::memory_order_relaxed);
    } else {
        target_depth_width_.store(0, std::memory_order_relaxed);
        target_depth_height_.store(0, std::memory_order_relaxed);
    }

    arcore_tracker_.SetAuxiliaryWorldPoints({});
    metric_aligner_.Reset();
    pose_graph_.Reset();
    loop_icp_refiner_.Reset();
    bundle_adjuster_.Reset();
    sift_anchor_estimator_.Reset();
    ClearCachedKeyframes();
    keyframe_recorder_.Reset();
    ClearPreviewMesh();

    keyframe_count_.store(0, std::memory_order_relaxed);
    last_inference_ms_.store(0.0f, std::memory_order_relaxed);
    last_scale_factor_.store(1.0f, std::memory_order_relaxed);
    matched_sparse_points_.store(0, std::memory_order_relaxed);
    RefreshMemoryTelemetry();

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_.clear();
        latest_metric_depth_.clear();
        latest_depth_w_ = 0;
        latest_depth_h_ = 0;
    }
    ClearPreviewMesh();

    // 5. Unpause workers while preserving the caller's capture_enabled_ state
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        depth_stopped_.store(false, std::memory_order_seq_cst);
        pausing_workers_.store(false, std::memory_order_seq_cst);
    }
    if (running_.load(std::memory_order_acquire) && !depth_worker_.joinable()) {
        depth_worker_ = std::thread(&ReconstructionPipeline::DepthWorkerLoop, this);
    }
    depth_cv_.notify_all();
    tsdf_cv_.notify_all();

    LOGI("ReconstructionPipeline reconfigured successfully (model=%s, backend=%s, voxel=%.4fm, sdf_trunc=%.4fm)",
         config.model_asset_path.c_str(),
         is_hw_depth ? "ARCore_Hardware_Depth" : depth_estimator_.GetActiveBackendName(),
         static_cast<double>(config.voxel_size_meters),
         static_cast<double>(config.sdf_trunc_meters));
    return true;
}

void ReconstructionPipeline::ClearCachedKeyframes() {
    std::lock_guard<std::mutex> lock(integrated_keyframes_mutex_);
    integrated_keyframes_.clear();
    uncached_integrated_keyframes_ = 0;
}

void ReconstructionPipeline::Shutdown() {
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        running_.store(false, std::memory_order_release);
        depth_stopped_.store(false, std::memory_order_release);
        capture_enabled_.store(true, std::memory_order_release);
        pausing_workers_.store(false, std::memory_order_release);
    }
    depth_cv_.notify_all();
    tsdf_cv_.notify_all();
    idle_cv_.notify_all();

    if (depth_worker_.joinable()) {
        depth_worker_.join();
    }
    if (tsdf_worker_.joinable()) {
        tsdf_worker_.join();
    }

    depth_in_flight_.store(false, std::memory_order_release);
    tsdf_in_flight_.store(false, std::memory_order_release);
    capture_to_depth_queue_.Clear();
    depth_to_tsdf_queue_.Clear();
    ClearCachedKeyframes();
    keyframe_recorder_.Shutdown();
    depth_estimator_.Shutdown();
}

bool ReconstructionPipeline::OnResume(void* env, void* app_context, void* activity) {
    const bool ok = arcore_tracker_.OnResume(env, app_context, activity);
    tracking_state_.store(
        static_cast<int>(arcore_tracker_.GetTrackingState()),
        std::memory_order_relaxed);
    return ok;
}

void ReconstructionPipeline::OnPause() {
    arcore_tracker_.OnPause();
    tracking_state_.store(
        static_cast<int>(AR_TRACKING_STATE_PAUSED),
        std::memory_order_relaxed);
}

void ReconstructionPipeline::OnSurfaceChanged(int display_rotation, int width, int height) {
    arcore_tracker_.OnSurfaceChanged(display_rotation, width, height);
}

void ReconstructionPipeline::SetRoiBoundingBox(
    float min_x, float min_y, float min_z,
    float max_x, float max_y, float max_z) {
    const Eigen::Vector3f lo(
        std::min(min_x, max_x),
        std::min(min_y, max_y),
        std::min(min_z, max_z));
    const Eigen::Vector3f hi(
        std::max(min_x, max_x),
        std::max(min_y, max_y),
        std::max(min_z, max_z));
    SetRoiBoundingBox(Eigen::AlignedBox3f(lo, hi));
}

void ReconstructionPipeline::SetRoiBoundingBox(const Eigen::AlignedBox3f& roi_box_world) {
    arcore_tracker_.SetRoiBoundingBox(roi_box_world);
    tsdf_manager_.SetRoiBoundingBox(roi_box_world);
    if (!roi_box_world.isEmpty()) {
        const float roi_diag = roi_box_world.sizes().norm();
        if (roi_diag > kRoiLargeDiagThreshM) {
            const float max_valid = std::clamp(
                roi_diag * kRoiLargeDepthDiagFactor, kRoiLargeDepthMinM, kRoiLargeDepthMaxM);
            tsdf_manager_.SetMaxIntegrationDepthM(max_valid);
            metric_aligner_.SetMaxDepthRangeM(max_valid, max_valid + kRecoveredDepthMarginM);
            pose_graph_.SetDepthRangeM(
                min_depth_m_.load(std::memory_order_relaxed),
                max_valid,
                max_valid + kRecoveredDepthMarginM);
            const float max_loop_trans = std::clamp(
                roi_diag * kLoopTransRoiDiagFactor,
                LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM,
                kLoopTransMaxM);
            loop_icp_refiner_.SetMaxLoopTranslationM(max_loop_trans);
            bundle_adjuster_.SetMaxLoopTranslationM(max_loop_trans);
            KeyframeGatekeeperConfig gk_cfg = arcore_tracker_.GetGatekeeperConfig();
            gk_cfg.max_auxiliary_point_depth_m = max_valid;
            arcore_tracker_.SetGatekeeperConfig(gk_cfg);
        } else {
            tsdf_manager_.SetMaxIntegrationDepthM(TsdfVolumeManager::kDefaultMaxIntegrationDepthM);
            metric_aligner_.SetMaxDepthRangeM(
                MetricDepthAligner::kDefaultMaxValidDepthM,
                MetricDepthAligner::kDefaultMaxRecoveredDepthM);
            pose_graph_.SetDepthRangeM(
                min_depth_m_.load(std::memory_order_relaxed),
                PoseGraph::kDefaultMaxValidDepthM,
                PoseGraph::kDefaultMaxRecoveredDepthM);
            loop_icp_refiner_.SetMaxLoopTranslationM(
                LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM);
            bundle_adjuster_.SetMaxLoopTranslationM(
                LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM);
            KeyframeGatekeeperConfig gk_cfg = arcore_tracker_.GetGatekeeperConfig();
            gk_cfg.max_auxiliary_point_depth_m = kDefaultMaxAuxPointDepthM;
            arcore_tracker_.SetGatekeeperConfig(gk_cfg);
        }
        LOGI("SetRoiBoundingBox: min=(%.2f,%.2f,%.2f), max=(%.2f,%.2f,%.2f), diag=%.2fm",
             roi_box_world.min().x(), roi_box_world.min().y(), roi_box_world.min().z(),
             roi_box_world.max().x(), roi_box_world.max().y(), roi_box_world.max().z(),
             roi_diag);
    }
}

void ReconstructionPipeline::SetRoiClippingEnabled(bool enabled) {
    tsdf_manager_.SetRoiClippingEnabled(enabled);
    LOGI("SetRoiClippingEnabled: enabled=%d", enabled ? 1 : 0);
}

void ReconstructionPipeline::SetMaxDepthMeters(float max_depth_m) {
    const float clamped = std::clamp(max_depth_m, kMinMaxDepthSettingM, kMaxMaxDepthSettingM);
    tsdf_manager_.SetMaxIntegrationDepthM(clamped);
    metric_aligner_.SetMaxDepthRangeM(clamped, clamped + kRecoveredDepthMarginM);
    pose_graph_.SetDepthRangeM(
        min_depth_m_.load(std::memory_order_relaxed),
        clamped,
        clamped + kRecoveredDepthMarginM);
    const float max_loop_trans = std::clamp(
        clamped * kLoopTransDepthFactor,
        LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM,
        kLoopTransMaxM);
    loop_icp_refiner_.SetMaxLoopTranslationM(max_loop_trans);
    bundle_adjuster_.SetMaxLoopTranslationM(max_loop_trans);
    KeyframeGatekeeperConfig gk_cfg = arcore_tracker_.GetGatekeeperConfig();
    gk_cfg.max_auxiliary_point_depth_m = clamped;
    arcore_tracker_.SetGatekeeperConfig(gk_cfg);
    LOGI("SetMaxDepthMeters: max_depth=%.2fm", clamped);
}

void ReconstructionPipeline::SetMinDepthMeters(float min_depth_m) {
    const float max_d = tsdf_manager_.GetMaxIntegrationDepthM();
    const float clamped = std::clamp(
        min_depth_m,
        kMinMinDepthSettingM,
        std::max(0.05f, max_d - kMinDepthRangeSpanM));
    min_depth_m_.store(clamped, std::memory_order_relaxed);
    tsdf_manager_.SetMinIntegrationDepthM(clamped);
    MetricDepthAlignerConfig cfg = metric_aligner_.GetConfig();
    cfg.min_valid_depth_m = clamped;
    metric_aligner_.SetConfig(cfg);
    pose_graph_.SetDepthRangeM(clamped, max_d, max_d + kRecoveredDepthMarginM);
    LOGI("SetMinDepthMeters: min_depth=%.2fm", clamped);
}

float ReconstructionPipeline::GetMinDepthMeters() const noexcept {
    return min_depth_m_.load(std::memory_order_relaxed);
}

void ReconstructionPipeline::SetMaxCachedKeyframesForReintegration(size_t max_keyframes) noexcept {
    max_cached_keyframes_for_reintegration_.store(
        std::max<size_t>(1, max_keyframes), std::memory_order_relaxed);
}

size_t ReconstructionPipeline::GetMaxCachedKeyframesForReintegration() const noexcept {
    return max_cached_keyframes_for_reintegration_.load(std::memory_order_relaxed);
}

void ReconstructionPipeline::SetPreviewMeshConfig(
    size_t max_triangles,
    int keyframe_interval,
    int64_t min_interval_ms) noexcept {
    preview_mesh_max_triangles_.store(
        std::max(kMinPreviewTriangles, max_triangles), std::memory_order_relaxed);
    preview_mesh_keyframe_interval_.store(
        std::max(1, keyframe_interval), std::memory_order_relaxed);
    preview_mesh_min_interval_ms_.store(
        std::max<int64_t>(0, min_interval_ms), std::memory_order_relaxed);
}

size_t ReconstructionPipeline::GetPreviewMeshMaxTriangles() const noexcept {
    return preview_mesh_max_triangles_.load(std::memory_order_relaxed);
}

int ReconstructionPipeline::GetPreviewMeshKeyframeInterval() const noexcept {
    return preview_mesh_keyframe_interval_.load(std::memory_order_relaxed);
}

int64_t ReconstructionPipeline::GetPreviewMeshMinIntervalMs() const noexcept {
    return preview_mesh_min_interval_ms_.load(std::memory_order_relaxed);
}

void ReconstructionPipeline::SetMaxSpatialRefBankSize(size_t max_size) {
    tsdf_manager_.SetMaxSpatialRefBankSize(max_size);
}

size_t ReconstructionPipeline::GetMaxSpatialRefBankSize() const {
    return tsdf_manager_.GetMaxSpatialRefBankSize();
}

void ReconstructionPipeline::SetTargetDepthResolution(int width, int height) {
    target_depth_width_.store(width, std::memory_order_relaxed);
    target_depth_height_.store(height, std::memory_order_relaxed);
}

void ReconstructionPipeline::SetBaConfig(const BaConfig& config) {
    bundle_adjuster_.SetBaConfig(config);
}

BaConfig ReconstructionPipeline::GetBaConfig() const {
    return bundle_adjuster_.GetBaConfig();
}

void ReconstructionPipeline::SetSequentialIcpConfig(const SequentialIcpConfig& config) {
    loop_icp_refiner_.SetSequentialIcpConfig(config);
}

SequentialIcpConfig ReconstructionPipeline::GetSequentialIcpConfig() const {
    return loop_icp_refiner_.GetSequentialIcpConfig();
}

void ReconstructionPipeline::SetAlignerConfig(const MetricDepthAlignerConfig& config) {
    metric_aligner_.SetConfig(config);
}

void ReconstructionPipeline::SetDepthRefinementMode(DepthRefinementMode mode) {
    MetricDepthAlignerConfig cfg = metric_aligner_.GetConfig();
    cfg.refinement_mode = mode;
    metric_aligner_.SetConfig(cfg);
}

void ReconstructionPipeline::SetMeshSmoothingMode(MeshSmoothingMode mode) {
    TsdfPostProcessConfig cfg = tsdf_manager_.GetPostProcessConfig();
    cfg.smoothing_mode = mode;
    tsdf_manager_.SetPostProcessConfig(cfg);
}

const MetricDepthAlignerConfig& ReconstructionPipeline::GetAlignerConfig() const noexcept {
    return metric_aligner_.GetConfig();
}

void ReconstructionPipeline::SetGatekeeperConfig(const KeyframeGatekeeperConfig& config) noexcept {
    arcore_tracker_.SetGatekeeperConfig(config);
}

const KeyframeGatekeeperConfig& ReconstructionPipeline::GetGatekeeperConfig() const noexcept {
    return arcore_tracker_.GetGatekeeperConfig();
}

void ReconstructionPipeline::SetPostProcessConfig(const TsdfPostProcessConfig& config) {
    tsdf_manager_.SetPostProcessConfig(config);
}

TsdfPostProcessConfig ReconstructionPipeline::GetPostProcessConfig() const {
    return tsdf_manager_.GetPostProcessConfig();
}

void ReconstructionPipeline::SetExportOptions(const MeshExportOptions& options) {
    TsdfPostProcessConfig cfg = tsdf_manager_.GetPostProcessConfig();
    cfg.export_options = options;
    tsdf_manager_.SetPostProcessConfig(cfg);
}

MeshExportOptions ReconstructionPipeline::GetExportOptions() const {
    return tsdf_manager_.GetPostProcessConfig().export_options;
}

void ReconstructionPipeline::SetMeshExtractionMethod(
    open3d::pipelines::integration::MeshExtractionMethod method) {
    tsdf_manager_.SetExtractionMethod(method);
}

open3d::pipelines::integration::MeshExtractionMethod
ReconstructionPipeline::GetMeshExtractionMethod() const {
    return tsdf_manager_.GetExtractionMethod();
}

ScanProgress ReconstructionPipeline::OnDrawFrame(uint32_t camera_texture_id) {
    bool captured = arcore_tracker_.UpdateAndCaptureKeyframe(
        camera_texture_id,
        capture_to_depth_queue_,
        capture_enabled_.load(std::memory_order_acquire));
    tracking_state_.store(
        static_cast<int>(arcore_tracker_.GetTrackingState()),
        std::memory_order_relaxed);
    const int valid_pts = arcore_tracker_.GetLastValidFeaturePoints();
    if (matched_sparse_points_.load(std::memory_order_relaxed) == 0 && valid_pts > 0) {
        matched_sparse_points_.store(valid_pts, std::memory_order_relaxed);
    }
    if (captured) {
        depth_cv_.notify_one();
    }
    return GetScanProgress();
}

bool ReconstructionPipeline::EnqueueKeyframePacket(KeyframePacket&& packet) {
    if (depth_stopped_.load(std::memory_order_acquire)) {
        return false;
    }
    const bool inserted_without_drop =
        capture_to_depth_queue_.PushDropOldest(std::move(packet));
    depth_cv_.notify_one();
    return inserted_without_drop;
}

bool ReconstructionPipeline::EnqueueKeyframePacket(const KeyframePacket& packet) {
    KeyframePacket copy(packet);
    return EnqueueKeyframePacket(std::move(copy));
}

bool ReconstructionPipeline::AreQueuesAndWorkersIdle() const noexcept {
    return capture_to_depth_queue_.Empty() &&
           !depth_in_flight_.load(std::memory_order_seq_cst) &&
           depth_to_tsdf_queue_.Empty() &&
           !tsdf_in_flight_.load(std::memory_order_seq_cst);
}

bool ReconstructionPipeline::FlushInFlightQueues(int timeout_ms) {
    if (!running_.load(std::memory_order_acquire)) {
        // If background threads are not running, drain any queued packets synchronously
        if (depth_estimator_.IsInitialized()) {
            KeyframePacket pkt;
            while (capture_to_depth_queue_.TryPop(pkt)) {
                ProcessKeyframeOnDepthWorker(std::move(pkt));
            }
        }
        TsdfQueueItem item;
        while (depth_to_tsdf_queue_.TryPop(item)) {
            ProcessTsdfQueueItem(std::move(item));
        }
        return AreQueuesAndWorkersIdle();
    }

    depth_cv_.notify_all();
    tsdf_cv_.notify_all();

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    std::unique_lock<std::mutex> lock(worker_mutex_);
    while (!AreQueuesAndWorkersIdle()) {
        depth_cv_.notify_all();
        tsdf_cv_.notify_all();
        if (idle_cv_.wait_until(
                lock,
                std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(2)),
                [this]() { return AreQueuesAndWorkersIdle() || !running_.load(std::memory_order_acquire); })) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            const bool idle = AreQueuesAndWorkersIdle();
            if (!idle) {
                LOGW("FlushInFlightQueues: timed out after %dms (cap_empty=%d, depth_in_flight=%d, tsdf_empty=%d, tsdf_in_flight=%d)",
                     timeout_ms,
                     capture_to_depth_queue_.Empty() ? 1 : 0,
                     depth_in_flight_.load(std::memory_order_seq_cst) ? 1 : 0,
                     depth_to_tsdf_queue_.Empty() ? 1 : 0,
                     tsdf_in_flight_.load(std::memory_order_seq_cst) ? 1 : 0);
            }
            return idle;
        }
    }
    return AreQueuesAndWorkersIdle();
}

void ReconstructionPipeline::ResetVolume() {
    pausing_workers_.store(true, std::memory_order_seq_cst);
    capture_to_depth_queue_.Clear();
    depth_to_tsdf_queue_.Clear();
    depth_cv_.notify_all();
    tsdf_cv_.notify_all();

    if (running_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lock(worker_mutex_);
        idle_cv_.wait_for(
            lock,
            std::chrono::milliseconds(kWorkerPauseTimeoutMs),
            [this]() {
                return (!depth_in_flight_.load(std::memory_order_seq_cst) &&
                        !tsdf_in_flight_.load(std::memory_order_seq_cst)) ||
                       !running_.load(std::memory_order_acquire);
            });
    }

    capture_to_depth_queue_.Clear();
    depth_to_tsdf_queue_.Clear();
    arcore_tracker_.ResetKeyframeState();
    metric_aligner_.Reset();
    pose_graph_.Reset();
    loop_icp_refiner_.Reset();
    bundle_adjuster_.Reset();
    sift_anchor_estimator_.Reset();
    ClearCachedKeyframes();
    keyframe_recorder_.Reset();
    ClearPreviewMesh();
    tsdf_manager_.Reset();

    keyframe_count_.store(0, std::memory_order_relaxed);
    last_inference_ms_.store(0.0f, std::memory_order_relaxed);
    last_scale_factor_.store(1.0f, std::memory_order_relaxed);
    matched_sparse_points_.store(0, std::memory_order_relaxed);
    RefreshMemoryTelemetry();

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_.clear();
        latest_metric_depth_.clear();
        latest_depth_w_ = 0;
        latest_depth_h_ = 0;
    }
    ClearPreviewMesh();

    capture_enabled_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        pausing_workers_.store(false, std::memory_order_seq_cst);
    }
    depth_cv_.notify_all();
    tsdf_cv_.notify_all();
    LOGI("ResetVolume: cleared queues, tracker, aligner, pose graph, and TSDF volume");
}

void ReconstructionPipeline::StopDepthInferenceForReconstruction(int tsdf_drain_timeout_ms) {
    const auto t_start = std::chrono::steady_clock::now();

    // 1. Stop accepting new captures and discard all queued un-inferred raw keyframes.
    capture_enabled_.store(false, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        depth_stopped_.store(true, std::memory_order_seq_cst);
    }
    capture_to_depth_queue_.Clear();
    depth_cv_.notify_all();

    // 2. Wait for any single active depth inference to exit cleanly, then stop depth_worker_.
    if (depth_worker_.joinable()) {
        depth_worker_.join();
    }
    depth_in_flight_.store(false, std::memory_order_seq_cst);
    capture_to_depth_queue_.Clear();

    // 3. Unload LiteRT model, delegate, and tensor buffers to free RAM/VRAM.
    {
        std::lock_guard<std::mutex> depth_lock(depth_estimator_mutex_);
        depth_estimator_.Shutdown();
    }

    // 4. Drain only already-inferred keyframes in depth_to_tsdf_queue_ without live preview work.
    const bool prev_preview = mesh_preview_enabled_.exchange(false, std::memory_order_seq_cst);
    if (!running_.load(std::memory_order_acquire)) {
        TsdfQueueItem item;
        while (depth_to_tsdf_queue_.TryPop(item)) {
            ProcessTsdfQueueItem(std::move(item));
        }
    } else {
        tsdf_cv_.notify_all();
        const auto deadline =
            std::chrono::steady_clock::now() +
            std::chrono::milliseconds(std::max(1, tsdf_drain_timeout_ms));
        std::unique_lock<std::mutex> lock(worker_mutex_);
        while (!(depth_to_tsdf_queue_.Empty() &&
                 !tsdf_in_flight_.load(std::memory_order_seq_cst)) &&
               running_.load(std::memory_order_acquire)) {
            tsdf_cv_.notify_all();
            if (idle_cv_.wait_until(
                    lock,
                    std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(5)),
                    [this]() {
                        return (depth_to_tsdf_queue_.Empty() &&
                                !tsdf_in_flight_.load(std::memory_order_seq_cst)) ||
                               !running_.load(std::memory_order_acquire);
                    })) {
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                LOGW("StopDepthInferenceForReconstruction: timed out draining depth_to_tsdf_queue_");
                break;
            }
        }
    }
    mesh_preview_enabled_.store(prev_preview, std::memory_order_release);

    const float elapsed_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    LOGI("StopDepthInferenceForReconstruction complete in %.1fms (integrated_kfs=%d, depth_init=%d)",
         elapsed_ms,
         keyframe_count_.load(std::memory_order_relaxed),
         depth_estimator_.IsInitialized() ? 1 : 0);
}

MeshExportSummary ReconstructionPipeline::ExtractAndExportMesh(
    const std::string& output_glb_path,
    const std::string& output_obj_path,
    size_t max_triangles,
    const std::string& raw_mesh_cache_path) {
    const auto t_export_start = std::chrono::steady_clock::now();
    // Stop capturing new keyframes while draining in-flight keyframes and reconstructing.
    const bool prev_capture_enabled =
        capture_enabled_.exchange(false, std::memory_order_seq_cst);

    // Drain all currently queued & in-flight keyframes cleanly first
    const auto t_flush_start = std::chrono::steady_clock::now();
    const bool flush_ok = FlushInFlightQueues();
    const float flush_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_flush_start).count();
    if (!flush_ok) {
        LOGW("ExtractAndExportMesh: FlushInFlightQueues did not drain completely in %.1fms", flush_ms);
    }

    // Pause workers during GlobalBA + TSDF re-integration + Marching Cubes export
    pausing_workers_.store(true, std::memory_order_seq_cst);
    depth_cv_.notify_all();
    tsdf_cv_.notify_all();
    if (running_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lock(worker_mutex_);
        const bool paused_ok = idle_cv_.wait_for(
            lock,
            std::chrono::milliseconds(kWorkerPauseTimeoutMs),
            [this]() {
                return (!depth_in_flight_.load(std::memory_order_seq_cst) &&
                        !tsdf_in_flight_.load(std::memory_order_seq_cst)) ||
                       !running_.load(std::memory_order_acquire);
            });
        if (!paused_ok) {
            LOGW("ExtractAndExportMesh: timed out waiting for workers to pause (depth_in_flight=%d, tsdf_in_flight=%d)",
                 depth_in_flight_.load(std::memory_order_seq_cst) ? 1 : 0,
                 tsdf_in_flight_.load(std::memory_order_seq_cst) ? 1 : 0);
        }
    }

    std::vector<MetricKeyframe> keyframes_local;
    struct ExportStateGuard {
        ReconstructionPipeline* self;
        bool prev_capture;
        std::vector<MetricKeyframe>* swapped_kfs = nullptr;
        ~ExportStateGuard() {
            if (swapped_kfs != nullptr && !swapped_kfs->empty()) {
                std::lock_guard<std::mutex> lock(self->integrated_keyframes_mutex_);
                if (self->integrated_keyframes_.empty()) {
                    self->integrated_keyframes_.swap(*swapped_kfs);
                }
            }
            {
                std::lock_guard<std::mutex> lock(self->worker_mutex_);
                self->pausing_workers_.store(false, std::memory_order_seq_cst);
            }
            self->capture_enabled_.store(prev_capture, std::memory_order_release);
            self->depth_cv_.notify_all();
            self->tsdf_cv_.notify_all();
        }
    } export_guard{this, prev_capture_enabled, &keyframes_local};

    MeshExportSummary summary;
    summary.glb_path = output_glb_path;
    summary.obj_path = output_obj_path;

    try {
    const size_t node_count = pose_graph_.GetNodeCount();
    const BaConfig ba_cfg = bundle_adjuster_.GetBaConfig();
    const TsdfPostProcessConfig pp_cfg = tsdf_manager_.GetPostProcessConfig();
    const double alloc_mb = static_cast<double>(tsdf_manager_.GetAllocatedBytesEstimate()) / (1024.0 * 1024.0);
    {
        std::lock_guard<std::mutex> lock(integrated_keyframes_mutex_);
        LOGI("ExtractAndExportMesh start: glb=\"%s\", obj=\"%s\", raw_cache=\"%s\", max_tris=%zu, "
             "extractor=%d, export_mode=%d, smooth_mode=%d, nodes=%zu, cached=%zu, uncached=%zu, "
             "integrated_kfs=%d, blocks=%zu, alloc_mb=%.1f, ba=%d(global=%d), q_drop=(%zu,%zu), flush=%.1fms, rss=%.1fMB",
             output_glb_path.empty() ? "<empty>" : output_glb_path.c_str(),
             output_obj_path.empty() ? "<empty>" : output_obj_path.c_str(),
             raw_mesh_cache_path.empty() ? "<empty>" : raw_mesh_cache_path.c_str(),
             max_triangles,
             static_cast<int>(tsdf_manager_.GetExtractionMethod()),
             static_cast<int>(pp_cfg.export_options.mode),
             static_cast<int>(pp_cfg.smoothing_mode),
             node_count, integrated_keyframes_.size(), uncached_integrated_keyframes_,
             tsdf_manager_.GetIntegratedKeyframeCount(),
             tsdf_manager_.GetAllocatedBlockCount(), alloc_mb,
             ba_cfg.enabled ? 1 : 0, ba_cfg.enable_global_ba ? 1 : 0,
             capture_to_depth_queue_.DroppedCount(), depth_to_tsdf_queue_.DroppedCount(),
             flush_ms, pocketscan::log::GetProcessRssMb());
    }
    float ba_ms = 0.0f;
    float reint_ms = 0.0f;
    if (ba_cfg.enabled && ba_cfg.enable_global_ba && node_count >= 2) {
        const auto t_ba_start = std::chrono::steady_clock::now();
        const PoseGraphOptimizationResult opt =
            bundle_adjuster_.OptimizePoseGraph(pose_graph_, ba_cfg.global_iterations);
        ba_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_ba_start).count();
        const bool will_reintegrate = opt.converged &&
            (opt.max_pose_correction_m > kReintPoseCorrThreshM ||
             opt.max_scale_correction_pct > kReintScaleCorrThreshPct);
        LOGI("ExtractAndExportMesh GlobalBA: converged=%d, loops=%zu, max_pose_corr=%.1fmm, max_scale_corr=%.1f%%, will_reintegrate=%d, %.1fms",
             opt.converged ? 1 : 0, opt.num_loop_closures,
             opt.max_pose_correction_m * 1000.0f, opt.max_scale_correction_pct,
             will_reintegrate ? 1 : 0, ba_ms);
        if (will_reintegrate) {
            std::lock_guard<std::mutex> lock(integrated_keyframes_mutex_);
            if (uncached_integrated_keyframes_ > 0) {
                LOGW("ExtractAndExportMesh: skipping re-integration (%zu keyframes were not cached; "
                     "replaying only %zu would drop surface data)",
                     uncached_integrated_keyframes_, integrated_keyframes_.size());
            } else if (!integrated_keyframes_.empty()) {
                const size_t updated =
                    pose_graph_.ApplyOptimizedPosesToKeyframes(integrated_keyframes_);
                if (updated == 0) {
                    LOGW("ExtractAndExportMesh: ApplyOptimizedPosesToKeyframes updated 0 of %zu keyframes; skipping re-integration",
                         integrated_keyframes_.size());
                } else {
                    const auto t_reint_start = std::chrono::steady_clock::now();
                    std::vector<MetricKeyframe> refined_kfs;
                    const std::vector<MetricKeyframe>* kfs_to_integrate = &integrated_keyframes_;
                    bool disable_causal_consistency = false;
                    if (export_mv_config_.enabled && integrated_keyframes_.size() >= 3) {
                        MultiViewRefinementStats mv_stats;
                        RefineKeyframesMultiView(
                            integrated_keyframes_,
                            tsdf_manager_.GetMinIntegrationDepthM(),
                            tsdf_manager_.GetMaxIntegrationDepthM(),
                            export_mv_config_,
                            refined_kfs,
                            &mv_stats);
                        kfs_to_integrate = &refined_kfs;
                        disable_causal_consistency = true;
                    }
                    const bool prev_mv_consistency = tsdf_manager_.IsMultiViewConsistencyEnabled();
                    if (disable_causal_consistency) {
                        tsdf_manager_.SetMultiViewConsistencyEnabled(false);
                    }
                    tsdf_manager_.Reset();
                    for (const auto& kf : *kfs_to_integrate) {
                        tsdf_manager_.IntegrateKeyframe(kf);
                    }
                    if (disable_causal_consistency) {
                        tsdf_manager_.SetMultiViewConsistencyEnabled(prev_mv_consistency);
                    }
                    reint_ms =
                        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_reint_start).count();
                    LOGI("ExtractAndExportMesh: re-integrated %zu keyframes after g2o BA in %.1fms "
                         "(loop_closures=%zu, max_pose_corr=%.4fm, max_scale_corr=%.1f%%, mv_refine=%d)",
                         kfs_to_integrate->size(), reint_ms,
                         opt.num_loop_closures,
                         opt.max_pose_correction_m,
                         opt.max_scale_correction_pct,
                         disable_causal_consistency ? 1 : 0);
                }
            }
        }
    }

    // Even when BA did not trigger re-integration, run export-time all-view refinement if enabled
    if (reint_ms == 0.0f && export_mv_config_.enabled) {
        std::lock_guard<std::mutex> lock(integrated_keyframes_mutex_);
        if (uncached_integrated_keyframes_ == 0 && integrated_keyframes_.size() >= 3) {
            const auto t_reint_start = std::chrono::steady_clock::now();
            std::vector<MetricKeyframe> refined_kfs;
            MultiViewRefinementStats mv_stats;
            RefineKeyframesMultiView(
                integrated_keyframes_,
                tsdf_manager_.GetMinIntegrationDepthM(),
                tsdf_manager_.GetMaxIntegrationDepthM(),
                export_mv_config_,
                refined_kfs,
                &mv_stats);
            const bool prev_mv_consistency = tsdf_manager_.IsMultiViewConsistencyEnabled();
            tsdf_manager_.SetMultiViewConsistencyEnabled(false);
            tsdf_manager_.Reset();
            for (const auto& kf : refined_kfs) {
                tsdf_manager_.IntegrateKeyframe(kf);
            }
            tsdf_manager_.SetMultiViewConsistencyEnabled(prev_mv_consistency);
            reint_ms =
                std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_reint_start).count();
            LOGI("ExtractAndExportMesh: export-time MV refinement re-integrated %zu keyframes in %.1fms",
                 refined_kfs.size(), reint_ms);
        }
    }

    // Temporarily swap integrated_keyframes_ out (zero-copy) while workers are paused
    // instead of duplicating up to ~340 MB of cached RGB/depth buffers during export.
    {
        std::lock_guard<std::mutex> lock(integrated_keyframes_mutex_);
        keyframes_local.swap(integrated_keyframes_);
    }

    const auto t_tsdf_export_start = std::chrono::steady_clock::now();
    const MeshExportResult res = tsdf_manager_.ExtractAndExportMesh(
        output_glb_path,
        output_obj_path,
        max_triangles,
        raw_mesh_cache_path,
        keyframes_local.empty() ? nullptr : &keyframes_local);
    const float tsdf_export_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_tsdf_export_start).count();

    summary.success = res.success;
    summary.vertex_count = res.vertex_count;
    summary.triangle_count = res.triangle_count;
    summary.error_message = res.error_message;
    summary.is_watertight = res.is_watertight;
    summary.boundary_edge_count = res.boundary_edge_count;

    const float export_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_export_start).count();
    if (keyframe_recorder_.IsEnabled()) {
        keyframe_recorder_.WriteOptimizedPoses(pose_graph_);
    }
    LOGI("ExtractAndExportMesh done in %.1fms (flush=%.1fms, ba=%.1fms, reint=%.1fms, tsdf_export=%.1fms): "
         "success=%d, verts=%d, tris=%d, watertight=%d, boundary=%d, rss=%.1fMB, err=\"%s\"",
         export_ms, flush_ms, ba_ms, reint_ms, tsdf_export_ms,
         summary.success ? 1 : 0, summary.vertex_count, summary.triangle_count,
         summary.is_watertight ? 1 : 0, summary.boundary_edge_count,
         pocketscan::log::GetProcessRssMb(), summary.error_message.c_str());
    } catch (const std::bad_alloc&) {
        ClearPreviewMesh();
        summary.success = false;
        summary.error_message = "Out of memory during mesh export";
        LOGE("ExtractAndExportMesh aborted with std::bad_alloc (rss=%.1fMB)",
             pocketscan::log::GetProcessRssMb());
    }
    RefreshMemoryTelemetry();
    return summary;
}

void ReconstructionPipeline::RefreshMemoryTelemetry() noexcept {
    constexpr float kBytesToMiB = 1.0f / (1024.0f * 1024.0f);
    tsdf_memory_mb_.store(
        static_cast<float>(tsdf_manager_.GetAllocatedBytesEstimate()) * kBytesToMiB,
        std::memory_order_relaxed);
    tsdf_memory_limit_mb_.store(
        static_cast<float>(tsdf_manager_.GetMaxMemoryBytes()) * kBytesToMiB,
        std::memory_order_relaxed);
    process_rss_mb_.store(
        static_cast<float>(pocketscan::log::GetProcessRssMb()),
        std::memory_order_relaxed);
    tsdf_memory_budget_reached_.store(
        tsdf_manager_.IsMemoryBudgetReached(),
        std::memory_order_relaxed);
}

ScanProgress ReconstructionPipeline::GetScanProgress() const noexcept {
    ScanProgress progress;
    progress.keyframe_count = keyframe_count_.load(std::memory_order_relaxed);
    progress.last_inference_ms = last_inference_ms_.load(std::memory_order_relaxed);
    progress.last_scale_factor = last_scale_factor_.load(std::memory_order_relaxed);
    progress.matched_sparse_points = matched_sparse_points_.load(std::memory_order_relaxed);
    progress.tracking_state = tracking_state_.load(std::memory_order_relaxed);

    const Eigen::Vector3f pos = arcore_tracker_.GetCurrentPosition();
    const Eigen::Vector3f trans = arcore_tracker_.GetPositionTransition();
    progress.pos_x = pos.x();
    progress.pos_y = pos.y();
    progress.pos_z = pos.z();
    progress.trans_x = trans.x();
    progress.trans_y = trans.y();
    progress.trans_z = trans.z();
    progress.trans_distance = arcore_tracker_.GetPositionTransitionDistance();
    progress.live_arcore_points = arcore_tracker_.GetLastValidFeaturePoints();
    progress.live_sift_points = arcore_tracker_.GetLastLiveSiftPoints();
    progress.tsdf_memory_mb = tsdf_memory_mb_.load(std::memory_order_relaxed);
    progress.tsdf_memory_limit_mb = tsdf_memory_limit_mb_.load(std::memory_order_relaxed);
    progress.process_rss_mb = process_rss_mb_.load(std::memory_order_relaxed);
    progress.tsdf_memory_budget_reached = tsdf_memory_budget_reached_.load(std::memory_order_relaxed);
    return progress;
}

std::vector<Eigen::Vector4f> ReconstructionPipeline::GetLatestSparsePoints(
    size_t max_points) const {
    if (arcore_tracker_.HasActiveSession()) {
        const std::vector<Eigen::Vector4f> tracker_pts = arcore_tracker_.GetLatestPointCloud();
        if (!tracker_pts.empty()) {
            if (tracker_pts.size() <= max_points) {
                return tracker_pts;
            }
            return std::vector<Eigen::Vector4f>(
                tracker_pts.begin(),
                tracker_pts.begin() + static_cast<std::ptrdiff_t>(max_points));
        }
    }
    std::lock_guard<std::mutex> lock(overlay_mutex_);
    if (latest_sparse_points_.size() <= max_points) {
        return latest_sparse_points_;
    }
    return std::vector<Eigen::Vector4f>(
        latest_sparse_points_.begin(),
        latest_sparse_points_.begin() + static_cast<std::ptrdiff_t>(max_points));
}

std::vector<Eigen::Vector4f> ReconstructionPipeline::GetLatestSiftPoints(
    size_t max_points) const {
    return sift_anchor_estimator_.GetLatestSiftPoints(pose_graph_, max_points);
}

void ReconstructionPipeline::GetCameraTextureUvs(float* out_uvs) const noexcept {
    arcore_tracker_.GetCameraTextureUvs(out_uvs);
}

void ReconstructionPipeline::GetCpuImageTextureUvs(float* out_uvs) const noexcept {
    arcore_tracker_.GetCpuImageTextureUvs(out_uvs);
}

bool ReconstructionPipeline::GetCameraViewProjectionMatrix(float* out_16_floats) const noexcept {
    return arcore_tracker_.GetCameraViewProjectionMatrix(out_16_floats);
}

bool ReconstructionPipeline::GetLatestDepthHeatmapRgba(
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& out_rgba,
    float min_depth_m,
    float max_depth_m) const {
    std::vector<float> depth_copy;
    int src_w = 0;
    int src_h = 0;
    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        if (latest_metric_depth_.empty() || latest_depth_w_ <= 0 || latest_depth_h_ <= 0) {
            out_rgba.clear();
            return false;
        }
        depth_copy = latest_metric_depth_;
        src_w = latest_depth_w_;
        src_h = latest_depth_h_;
    }
    return ConvertMetricDepthToRgbaHeatmap(
        depth_copy.data(),
        src_w,
        src_h,
        dst_w,
        dst_h,
        min_depth_m,
        max_depth_m,
        out_rgba);
}

void ReconstructionPipeline::GetRoiWireframeVertices(
    std::vector<float>& out_vertices) const {
    BuildRoiWireframeVertices(tsdf_manager_.GetRoiBoundingBox(), out_vertices);
}

void ReconstructionPipeline::SetMeshPreviewEnabled(bool enabled) noexcept {
    const bool prev = mesh_preview_enabled_.exchange(enabled, std::memory_order_relaxed);
    if (enabled && !prev) {
        std::lock_guard<std::mutex> lock(preview_mesh_mutex_);
        last_preview_keyframe_count_ = 0;
        last_preview_extract_time_ = {};
    }
}

void ReconstructionPipeline::SetKeyframeRecordingConfig(
    bool enabled,
    const std::string& output_dir) {
    keyframe_recorder_.Configure(enabled, output_dir);
}

void ReconstructionPipeline::SetCaptureEnabled(bool enabled) noexcept {
    capture_enabled_.store(enabled, std::memory_order_release);
}

bool ReconstructionPipeline::CopyPreviewMesh(PreviewMeshSnapshot& out_snapshot) const {
    std::lock_guard<std::mutex> lock(preview_mesh_mutex_);
    out_snapshot = latest_preview_mesh_;
    return !out_snapshot.vertices.empty() && !out_snapshot.indices.empty();
}

void ReconstructionPipeline::ClearPreviewMesh() {
    std::lock_guard<std::mutex> lock(preview_mesh_mutex_);
    latest_preview_mesh_.vertices.clear();
    latest_preview_mesh_.indices.clear();
    const uint64_t next_ver =
        preview_mesh_version_.load(std::memory_order_relaxed) + 1u;
    latest_preview_mesh_.version = next_ver;
    last_preview_keyframe_count_ = 0;
    last_preview_extract_time_ = {};
    preview_mesh_version_.store(next_ver, std::memory_order_release);
}

void ReconstructionPipeline::MaybeUpdatePreviewMesh(int integrated_keyframes) {
    if (!mesh_preview_enabled_.load(std::memory_order_relaxed)) {
        return;
    }
    if (!depth_to_tsdf_queue_.Empty()) {
        return;
    }
    const size_t max_preview_tris = preview_mesh_max_triangles_.load(std::memory_order_relaxed);
    const int preview_kf_interval = preview_mesh_keyframe_interval_.load(std::memory_order_relaxed);
    const int64_t preview_min_ms = preview_mesh_min_interval_ms_.load(std::memory_order_relaxed);
    if (integrated_keyframes < preview_kf_interval) {
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(preview_mesh_mutex_);
        const bool is_first_extract = (last_preview_keyframe_count_ == 0);
        if (!is_first_extract) {
            if (integrated_keyframes - last_preview_keyframe_count_ < preview_kf_interval) {
                return;
            }
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - last_preview_extract_time_).count();
            if (elapsed_ms < preview_min_ms) {
                return;
            }
        }
    }

    int preview_stride = 1;
    auto mesh = tsdf_manager_.ExtractPreviewTriangleMesh(&preview_stride);
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        return;
    }
    if (mesh->vertex_normals_.size() != mesh->vertices_.size()) {
        mesh->ComputeVertexNormals();
    }

    const bool has_colors = mesh->vertex_colors_.size() == mesh->vertices_.size();
    const bool has_normals = mesh->vertex_normals_.size() == mesh->vertices_.size();
    const size_t total_tris = mesh->triangles_.size();

    auto append_vertex = [&](std::vector<float>& out_verts, size_t idx) {
        const Eigen::Vector3d& v = mesh->vertices_[idx];
        const Eigen::Vector3d n =
            has_normals ? mesh->vertex_normals_[idx] : Eigen::Vector3d(0.0, 1.0, 0.0);
        const Eigen::Vector3d c =
            has_colors ? mesh->vertex_colors_[idx] : Eigen::Vector3d(0.75, 0.80, 0.88);
        out_verts.push_back(static_cast<float>(v.x()));
        out_verts.push_back(static_cast<float>(v.y()));
        out_verts.push_back(static_cast<float>(v.z()));
        out_verts.push_back(static_cast<float>(n.x()));
        out_verts.push_back(static_cast<float>(n.y()));
        out_verts.push_back(static_cast<float>(n.z()));
        out_verts.push_back(static_cast<float>(std::clamp(c.x(), 0.0, 1.0)));
        out_verts.push_back(static_cast<float>(std::clamp(c.y(), 0.0, 1.0)));
        out_verts.push_back(static_cast<float>(std::clamp(c.z(), 0.0, 1.0)));
    };

    std::vector<float> packed_vertices;
    std::vector<int32_t> packed_indices;

    if (total_tris <= max_preview_tris) {
        packed_vertices.reserve(mesh->vertices_.size() * 9u);
        for (size_t i = 0; i < mesh->vertices_.size(); ++i) {
            append_vertex(packed_vertices, i);
        }
        packed_indices.reserve(total_tris * 3u);
        for (const Eigen::Vector3i& tri : mesh->triangles_) {
            if (tri.x() < 0 || static_cast<size_t>(tri.x()) >= mesh->vertices_.size() ||
                tri.y() < 0 || static_cast<size_t>(tri.y()) >= mesh->vertices_.size() ||
                tri.z() < 0 || static_cast<size_t>(tri.z()) >= mesh->vertices_.size()) {
                continue;
            }
            packed_indices.push_back(static_cast<int32_t>(tri.x()));
            packed_indices.push_back(static_cast<int32_t>(tri.y()));
            packed_indices.push_back(static_cast<int32_t>(tri.z()));
        }
    } else {
        // Fast spatial vertex-clustering decimation to keep the live preview watertight
        // and within the rendering triangle budget without stalling TSDF fusion.
        Eigen::Vector3d min_b(
            std::numeric_limits<double>::max(),
            std::numeric_limits<double>::max(),
            std::numeric_limits<double>::max());
        Eigen::Vector3d max_b(
            std::numeric_limits<double>::lowest(),
            std::numeric_limits<double>::lowest(),
            std::numeric_limits<double>::lowest());
        for (const Eigen::Vector3d& v : mesh->vertices_) {
            min_b = min_b.cwiseMin(v);
            max_b = max_b.cwiseMax(v);
        }
        const Eigen::Vector3d extent = (max_b - min_b).cwiseMax(Eigen::Vector3d::Constant(1e-4));
        const double max_extent = extent.maxCoeff();
        // Estimate average vertex spacing from total_tris vs bounding box surface/extent
        const double target_grid_res = std::max(
            4.0, std::sqrt(static_cast<double>(max_preview_tris) * 0.5));
        double cell_size = std::max(1e-4, max_extent / target_grid_res);

        struct ClusterAccum {
            Eigen::Vector3d pos_sum = Eigen::Vector3d::Zero();
            Eigen::Vector3d norm_sum = Eigen::Vector3d::Zero();
            Eigen::Vector3d color_sum = Eigen::Vector3d::Zero();
            int count = 0;
            int32_t out_index = -1;
        };

        auto pack_cell = [](int64_t ix, int64_t iy, int64_t iz) -> uint64_t {
            constexpr int64_t kBias = 1LL << 20;
            constexpr uint64_t kMask = (1ULL << 21) - 1ULL;
            const uint64_t ux = static_cast<uint64_t>(ix + kBias) & kMask;
            const uint64_t uy = static_cast<uint64_t>(iy + kBias) & kMask;
            const uint64_t uz = static_cast<uint64_t>(iz + kBias) & kMask;
            return (ux << 42) | (uy << 21) | uz;
        };

        std::vector<int32_t> vert_to_cluster(mesh->vertices_.size(), -1);
        std::vector<ClusterAccum> clusters;
        std::vector<int32_t> candidate_indices;

        for (int attempt = 0; attempt < kPreviewClusterMaxAttempts; ++attempt) {
            clusters.clear();
            candidate_indices.clear();
            absl::flat_hash_map<uint64_t, int32_t> cell_map;
            cell_map.reserve(std::min<size_t>(mesh->vertices_.size(), max_preview_tris));

            const double inv_cell = 1.0 / cell_size;
            for (size_t i = 0; i < mesh->vertices_.size(); ++i) {
                const Eigen::Vector3d& v = mesh->vertices_[i];
                const int64_t ix = static_cast<int64_t>(std::floor((v.x() - min_b.x()) * inv_cell));
                const int64_t iy = static_cast<int64_t>(std::floor((v.y() - min_b.y()) * inv_cell));
                const int64_t iz = static_cast<int64_t>(std::floor((v.z() - min_b.z()) * inv_cell));
                const uint64_t key = pack_cell(ix, iy, iz);

                auto [it, inserted] = cell_map.emplace(key, static_cast<int32_t>(clusters.size()));
                if (inserted) {
                    ClusterAccum acc;
                    acc.out_index = static_cast<int32_t>(clusters.size());
                    clusters.push_back(acc);
                }
                ClusterAccum& acc = clusters[static_cast<size_t>(it->second)];
                acc.pos_sum += v;
                acc.norm_sum += has_normals ? mesh->vertex_normals_[i] : Eigen::Vector3d(0.0, 1.0, 0.0);
                acc.color_sum += has_colors ? mesh->vertex_colors_[i] : Eigen::Vector3d(0.75, 0.80, 0.88);
                acc.count += 1;
                vert_to_cluster[i] = acc.out_index;
            }

            candidate_indices.reserve(std::min(total_tris, max_preview_tris) * 3u);
            for (const Eigen::Vector3i& tri : mesh->triangles_) {
                if (tri.x() < 0 || static_cast<size_t>(tri.x()) >= mesh->vertices_.size() ||
                    tri.y() < 0 || static_cast<size_t>(tri.y()) >= mesh->vertices_.size() ||
                    tri.z() < 0 || static_cast<size_t>(tri.z()) >= mesh->vertices_.size()) {
                    continue;
                }
                const int32_t c0 = vert_to_cluster[static_cast<size_t>(tri.x())];
                const int32_t c1 = vert_to_cluster[static_cast<size_t>(tri.y())];
                const int32_t c2 = vert_to_cluster[static_cast<size_t>(tri.z())];
                if (c0 == c1 || c1 == c2 || c0 == c2 || c0 < 0 || c1 < 0 || c2 < 0) {
                    continue;
                }
                candidate_indices.push_back(c0);
                candidate_indices.push_back(c1);
                candidate_indices.push_back(c2);
            }

            if (candidate_indices.size() / 3u <= max_preview_tris) {
                break;
            }
            cell_size *= kPreviewClusterGrowthFactor;
        }

        if (candidate_indices.size() / 3u > max_preview_tris) {
            candidate_indices.resize(max_preview_tris * 3u);
        }

        packed_vertices.reserve(clusters.size() * 9u);
        for (const ClusterAccum& acc : clusters) {
            const double inv_cnt = 1.0 / static_cast<double>(std::max(1, acc.count));
            const Eigen::Vector3d pos = acc.pos_sum * inv_cnt;
            Eigen::Vector3d norm = acc.norm_sum * inv_cnt;
            const double n_len = norm.norm();
            if (n_len > 1e-6) {
                norm /= n_len;
            } else {
                norm = Eigen::Vector3d(0.0, 1.0, 0.0);
            }
            const Eigen::Vector3d col = acc.color_sum * inv_cnt;
            packed_vertices.push_back(static_cast<float>(pos.x()));
            packed_vertices.push_back(static_cast<float>(pos.y()));
            packed_vertices.push_back(static_cast<float>(pos.z()));
            packed_vertices.push_back(static_cast<float>(norm.x()));
            packed_vertices.push_back(static_cast<float>(norm.y()));
            packed_vertices.push_back(static_cast<float>(norm.z()));
            packed_vertices.push_back(static_cast<float>(std::clamp(col.x(), 0.0, 1.0)));
            packed_vertices.push_back(static_cast<float>(std::clamp(col.y(), 0.0, 1.0)));
            packed_vertices.push_back(static_cast<float>(std::clamp(col.z(), 0.0, 1.0)));
        }
        packed_indices = std::move(candidate_indices);
    }

    const size_t preview_tris = packed_indices.size() / 3u;
    const bool was_clustered = (total_tris > max_preview_tris);
    const auto finish_time = std::chrono::steady_clock::now();
    const float preview_ms =
        std::chrono::duration<float, std::milli>(finish_time - now).count();
    {
        std::lock_guard<std::mutex> lock(preview_mesh_mutex_);
        const uint64_t next_ver =
            preview_mesh_version_.load(std::memory_order_relaxed) + 1u;
        latest_preview_mesh_.version = next_ver;
        latest_preview_mesh_.vertices = std::move(packed_vertices);
        latest_preview_mesh_.indices = std::move(packed_indices);
        last_preview_keyframe_count_ = integrated_keyframes;
        last_preview_extract_time_ = finish_time;
        preview_mesh_version_.store(next_ver, std::memory_order_release);
    }
    LOGI("MaybeUpdatePreviewMesh: kf=%d, stride=%d, raw_tris=%zu -> preview_tris=%zu, clustered=%d, %.1fms",
         integrated_keyframes, preview_stride, total_tris, preview_tris, was_clustered ? 1 : 0, preview_ms);
}

void ReconstructionPipeline::ProcessHardwareDepthKeyframe(KeyframePacket&& packet) {
    if (depth_stopped_.load(std::memory_order_acquire)) {
        return;
    }
    const auto t_start = std::chrono::steady_clock::now();

    const bool has_dense =
        !packet.dense_depth_mm.empty() && packet.dense_depth_w > 0 && packet.dense_depth_h > 0;
    const int depth_w = has_dense ? packet.dense_depth_w : packet.raw_depth_w;
    const int depth_h = has_dense ? packet.dense_depth_h : packet.raw_depth_h;
    const uint16_t* depth_mm_ptr =
        has_dense ? packet.dense_depth_mm.data() : packet.raw_depth_mm.data();

    if (depth_w <= 0 || depth_h <= 0 || depth_mm_ptr == nullptr) {
        return;
    }

    const size_t num_pixels = static_cast<size_t>(depth_w) * static_cast<size_t>(depth_h);
    std::vector<float> metric_depth(num_pixels, 0.0f);
    int valid_points = 0;

    for (size_t i = 0; i < num_pixels; ++i) {
        const uint16_t d_mm = depth_mm_ptr[i];
        if (d_mm >= kHwDepthMinMm && d_mm <= kHwDepthMaxMm) {
            metric_depth[i] = static_cast<float>(d_mm) * 0.001f;
            valid_points++;
        }
    }

    MetricDepthAligner::ApplySobelSilhouetteMask(
        metric_depth.data(), depth_w, depth_h, kHwDepthSilhouetteGradMPerPx);

    std::vector<uint8_t> resized_rgb(num_pixels * 3u, 0);
    if (!packet.rgb_full.empty() && packet.cpu_intrinsics.width > 0 && packet.cpu_intrinsics.height > 0) {
        ResizeRgbBilinear(
            packet.rgb_full.data(),
            packet.cpu_intrinsics.width,
            packet.cpu_intrinsics.height,
            depth_w,
            depth_h,
            resized_rgb.data());
    }

    MetricKeyframe metric_kf;
    metric_kf.frame_id = packet.frame_id;
    metric_kf.timestamp_ns = packet.timestamp_ns;
    metric_kf.T_wc = packet.T_wc;
    metric_kf.depth_intrinsics = packet.cpu_intrinsics.ScaleTo(depth_w, depth_h);
    metric_kf.metric_depth_m = std::move(metric_depth);
    metric_kf.rgb_aligned = std::move(resized_rgb);

    const auto t_end = std::chrono::steady_clock::now();
    const float elapsed_ms =
        std::chrono::duration<float, std::milli>(t_end - t_start).count();
    last_inference_ms_.store(elapsed_ms, std::memory_order_relaxed);
    last_scale_factor_.store(1.0f, std::memory_order_relaxed);
    matched_sparse_points_.store(valid_points, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_ = packet.world_pts;
        latest_metric_depth_ = metric_kf.metric_depth_m;
        latest_depth_w_ = depth_w;
        latest_depth_h_ = depth_h;
    }

    const uint64_t hw_frame_id = metric_kf.frame_id;
    if (keyframe_recorder_.IsEnabled()) {
        keyframe_recorder_.EnqueueRawKeyframe(packet);
        keyframe_recorder_.EnqueueMetricDepth(
            metric_kf.frame_id,
            metric_kf.depth_intrinsics,
            metric_kf.metric_depth_m);
    }
    TsdfQueueItem item;
    item.metric_kf = std::move(metric_kf);
    item.add_to_pose_graph = true;
    item.pgo_world_pts = std::move(packet.world_pts);
    item.depth_scale = 1.0f;
    item.depth_shift = 0.0f;
    item.arcore_anchor_count = 0;
    const bool tsdf_pushed = depth_to_tsdf_queue_.PushDropOldest(std::move(item));
    LOGI("DepthWorker HW Depth KF #%llu [backend=ARCore_Hardware_Depth]: %dx%d, dense=%d, valid_pts=%d, %.1fms, q_drop=(%zu,%zu)",
         static_cast<unsigned long long>(hw_frame_id),
         depth_w, depth_h, has_dense ? 1 : 0, valid_points, elapsed_ms,
         capture_to_depth_queue_.DroppedCount(), depth_to_tsdf_queue_.DroppedCount());
    if (!tsdf_pushed) {
        LOGW("depth_to_tsdf_queue dropped oldest keyframe on HW depth KF #%llu",
             static_cast<unsigned long long>(hw_frame_id));
    }
}

void ReconstructionPipeline::ProcessKeyframeOnDepthWorker(KeyframePacket&& packet) {
    if (depth_stopped_.load(std::memory_order_acquire)) {
        return;
    }
    if (packet.rgb_full.empty() ||
        packet.cpu_intrinsics.width <= 0 ||
        packet.cpu_intrinsics.height <= 0) {
        return;
    }

    if (is_hardware_depth_mode_.load(std::memory_order_relaxed) &&
        (!packet.dense_depth_mm.empty() || !packet.raw_depth_mm.empty())) {
        ProcessHardwareDepthKeyframe(std::move(packet));
        return;
    }

    if (keyframe_recorder_.IsEnabled()) {
        keyframe_recorder_.EnqueueRawKeyframe(packet);
    }

    int dst_w = target_depth_width_.load(std::memory_order_relaxed);
    int dst_h = target_depth_height_.load(std::memory_order_relaxed);

    const auto t_kf_depth_start = std::chrono::steady_clock::now();
    std::vector<float> pred_disparity;
    std::vector<uint8_t> resized_rgb;
    float invoke_ms = 0.0f;
    const char* backend_name = "None";
    const int depth_rot_cw = ((packet.depth_rotation_cw_deg % 360) + 360) % 360;
    {
        std::lock_guard<std::mutex> depth_lock(depth_estimator_mutex_);
        if (!depth_estimator_.IsInitialized()) {
            LOGW("DepthWorker: skipping frame #%llu (DepthEstimator not initialized)",
                 static_cast<unsigned long long>(packet.frame_id));
            return;
        }
        backend_name = depth_estimator_.GetActiveBackendName();
        if (dst_w <= 0 || dst_h <= 0) {
            depth_estimator_.ComputeAspectPreservingOutputSize(
                packet.cpu_intrinsics.width,
                packet.cpu_intrinsics.height,
                dst_w,
                dst_h);
        }
        if (dst_w <= 0 || dst_h <= 0) {
            LOGW("DepthWorker: skipping frame #%llu (invalid target depth size %dx%d)",
                 static_cast<unsigned long long>(packet.frame_id), dst_w, dst_h);
            return;
        }
        if (depth_rot_cw != 0) {
            std::vector<uint8_t> rot_rgb;
            int rot_src_w = 0;
            int rot_src_h = 0;
            RotateRgb888Cw(
                packet.rgb_full.data(),
                packet.cpu_intrinsics.width,
                packet.cpu_intrinsics.height,
                depth_rot_cw,
                rot_rgb,
                rot_src_w,
                rot_src_h);
            const bool swap_dims = (depth_rot_cw == 90 || depth_rot_cw == 270);
            const int rot_dst_w = swap_dims ? dst_h : dst_w;
            const int rot_dst_h = swap_dims ? dst_w : dst_h;
            std::vector<float> rot_disparity;
            if (!depth_estimator_.PreprocessAndPredictDisparity(
                    rot_rgb.data(),
                    rot_src_w,
                    rot_src_h,
                    rot_disparity,
                    rot_dst_w,
                    rot_dst_h,
                    nullptr)) {
                LOGE("DepthWorker: PreprocessAndPredictDisparity failed for frame #%llu", static_cast<unsigned long long>(packet.frame_id));
                return;
            }
            UnrotateFloatMapCw(
                rot_disparity.data(),
                rot_dst_w,
                rot_dst_h,
                depth_rot_cw,
                pred_disparity,
                dst_w,
                dst_h);
            resized_rgb.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u);
            ResizeRgbBilinear(
                packet.rgb_full.data(),
                packet.cpu_intrinsics.width,
                packet.cpu_intrinsics.height,
                dst_w,
                dst_h,
                resized_rgb.data());
        } else {
            if (!depth_estimator_.PreprocessAndPredictDisparity(
                    packet.rgb_full.data(),
                    packet.cpu_intrinsics.width,
                    packet.cpu_intrinsics.height,
                    pred_disparity,
                    dst_w,
                    dst_h,
                    &resized_rgb)) {
                LOGE("DepthWorker: PreprocessAndPredictDisparity failed for frame #%llu", static_cast<unsigned long long>(packet.frame_id));
                return;
            }
        }
        invoke_ms = depth_estimator_.GetLastInferenceMs();
    }

    if (depth_stopped_.load(std::memory_order_acquire)) {
        return;
    }

    const auto t_after_depth = std::chrono::steady_clock::now();
    last_inference_ms_.store(invoke_ms, std::memory_order_relaxed);

    const auto t_align_start = std::chrono::steady_clock::now();
    const Intrinsics scaled_K = packet.cpu_intrinsics.ScaleTo(dst_w, dst_h);
    const uint16_t* raw_mm_ptr =
        packet.raw_depth_mm.empty() ? nullptr : packet.raw_depth_mm.data();
    const uint8_t* raw_conf_ptr =
        packet.raw_depth_conf.empty() ? nullptr : packet.raw_depth_conf.data();
    const size_t prelim_primary_corrs = MetricDepthAligner::BuildCorrespondences(
        pred_disparity.data(),
        dst_w,
        dst_h,
        scaled_K,
        packet.T_wc,
        packet.world_pts,
        raw_mm_ptr,
        raw_conf_ptr,
        packet.raw_depth_w,
        packet.raw_depth_h,
        metric_aligner_.GetMaxValidDepthM(),
        metric_aligner_.GetConfig().raw_depth_grid_stride).size();

    bool used_sift_fallback = false;
    SiftAlignmentAnchors sift_anchors;
    if (prelim_primary_corrs < metric_aligner_.GetConfig().min_correspondences) {
        used_sift_fallback = true;
        sift_anchors = sift_anchor_estimator_.EstimateSiftMetricAnchors(
            pose_graph_,
            resized_rgb.data(),
            dst_w,
            dst_h,
            scaled_K,
            packet.T_wc,
            metric_aligner_.GetConfig().min_valid_depth_m,
            metric_aligner_.GetMaxValidDepthM());
    }

    MetricKeyframe metric_kf;
    const ScaleShiftResult align_res = metric_aligner_.AlignKeyframePacket(
        packet,
        pred_disparity.data(),
        resized_rgb.data(),
        dst_w,
        dst_h,
        metric_kf,
        used_sift_fallback ? &sift_anchors.triangulated_world_pts : nullptr,
        used_sift_fallback ? &sift_anchors.matched_landmark_world_pts : nullptr);
    const auto t_align_end = std::chrono::steady_clock::now();

    const float depth_ms =
        std::chrono::duration<float, std::milli>(t_after_depth - t_kf_depth_start).count();
    const float align_ms =
        std::chrono::duration<float, std::milli>(t_align_end - t_align_start).count();
    const float total_kf_ms =
        std::chrono::duration<float, std::milli>(t_align_end - t_kf_depth_start).count();

    LOGI("DepthWorker: Keyframe #%llu [backend=%s, rot=%d] pipeline complete in %.2f ms (depth_est=%.2f ms [invoke=%.2f ms], metric_align=%.2f ms, valid=%d, pts=%zu, arcore_pts=%zu, sift_tri=%zu, sift_lm=%zu, s=%.3f, t=%.3f, conf=%.2f, fit_err=%.1f%%, warp=%d, tilt=(%.2f,%.2f), q_drop=(%zu,%zu))",
         static_cast<unsigned long long>(packet.frame_id), backend_name, depth_rot_cw,
         total_kf_ms, depth_ms, invoke_ms,
         align_ms, align_res.valid ? 1 : 0, align_res.num_correspondences, align_res.arcore_correspondences,
         sift_anchors.triangulated_world_pts.size(), sift_anchors.matched_landmark_world_pts.size(),
         align_res.scale, align_res.shift,
         metric_kf.alignment_confidence, align_res.fit_med_rel_err * 100.0f,
         align_res.has_nonlinear_warp ? 1 : 0, align_res.tilt_u, align_res.tilt_v,
         capture_to_depth_queue_.DroppedCount(), depth_to_tsdf_queue_.DroppedCount());
#ifndef __ANDROID__
    (void)backend_name;
#endif

    matched_sparse_points_.store(
        static_cast<int>(align_res.num_correspondences),
        std::memory_order_relaxed);

    if (!align_res.valid) {
        if (used_sift_fallback && sift_anchors.extracted_2d_keypoints.size() >= kMinBootstrapSift2dKps) {
            sift_anchor_estimator_.AddBootstrapSiftFrame(
                packet.frame_id,
                packet.T_wc,
                scaled_K,
                std::move(sift_anchors.extracted_2d_keypoints));
        }
        LOGW("DepthWorker: Keyframe #%llu skipped TSDF (alignment invalid, pts=%zu, arcore_pts=%zu)",
             static_cast<unsigned long long>(packet.frame_id),
             align_res.num_correspondences, align_res.arcore_correspondences);
        // Still publish a relative depth preview so the PiP heatmap is visible even when
        // metric alignment fails (low texture / too few sparse correspondences).
        std::vector<float> preview = BuildRelativeDepthPreview(
            pred_disparity,
            TsdfVolumeManager::kDefaultMinIntegrationDepthM,
            TsdfVolumeManager::kDefaultMaxIntegrationDepthM);
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_ = packet.world_pts;
        latest_metric_depth_ = std::move(preview);
        latest_depth_w_ = dst_w;
        latest_depth_h_ = dst_h;
        return;
    }

    last_scale_factor_.store(align_res.scale, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_ = packet.world_pts;
        latest_metric_depth_ = metric_kf.metric_depth_m;
        latest_depth_w_ = metric_kf.depth_intrinsics.width;
        latest_depth_h_ = metric_kf.depth_intrinsics.height;
    }

    const uint64_t kf_id = packet.frame_id;
    if (keyframe_recorder_.IsEnabled()) {
        keyframe_recorder_.EnqueueMetricDepth(
            metric_kf.frame_id,
            metric_kf.depth_intrinsics,
            metric_kf.metric_depth_m);
    }
    TsdfQueueItem item;
    item.metric_kf = std::move(metric_kf);
    item.add_to_pose_graph = true;
    item.depth_scale = align_res.scale;
    item.depth_shift = align_res.shift;
    item.arcore_anchor_count = align_res.arcore_correspondences;
    if (used_sift_fallback) {
        item.pgo_world_pts = std::move(packet.world_pts);
        item.pgo_world_pts.insert(
            item.pgo_world_pts.end(),
            sift_anchors.triangulated_world_pts.begin(),
            sift_anchors.triangulated_world_pts.end());
        item.precomputed_2d_sift = std::move(sift_anchors.extracted_2d_keypoints);
    } else {
        item.pgo_world_pts = std::move(packet.world_pts);
    }
    const bool tsdf_pushed = depth_to_tsdf_queue_.PushDropOldest(std::move(item));
    if (!tsdf_pushed) {
        LOGW("depth_to_tsdf_queue dropped oldest keyframe on KF #%llu (total_drops=%zu)",
             static_cast<unsigned long long>(kf_id), depth_to_tsdf_queue_.DroppedCount());
    }
}

void ReconstructionPipeline::ProcessTsdfQueueItem(TsdfQueueItem&& item) {
    if (item.add_to_pose_graph) {
        const size_t idx = pose_graph_.AddMetricKeyframe(
            item.metric_kf,
            item.pgo_world_pts,
            item.depth_scale,
            item.depth_shift,
            item.arcore_anchor_count,
            item.precomputed_2d_sift.empty() ? nullptr : &item.precomputed_2d_sift);
        loop_icp_refiner_.ProcessNewKeyframe(pose_graph_, idx);
        arcore_tracker_.SetAuxiliaryWorldPoints(
            sift_anchor_estimator_.GetRecentSiftPoints(pose_graph_, kAuxSiftMaxPoints, kAuxSiftRecentKfs));
    }
    ProcessMetricKeyframeOnTsdfWorker(item.metric_kf);
}

void ReconstructionPipeline::ProcessMetricKeyframeOnTsdfWorker(const MetricKeyframe& metric_kf) {
    tsdf_manager_.IntegrateKeyframe(metric_kf);
    RefreshMemoryTelemetry();
    {
        std::lock_guard<std::mutex> lock(integrated_keyframes_mutex_);
        const size_t max_cached =
            max_cached_keyframes_for_reintegration_.load(std::memory_order_relaxed);
        if (integrated_keyframes_.size() < max_cached) {
            try {
                integrated_keyframes_.push_back(metric_kf);
            } catch (const std::bad_alloc&) {
                ++uncached_integrated_keyframes_;
                LOGW("TsdfWorker: std::bad_alloc caching keyframe #%llu (cached=%zu, rss=%.1fMB); skipping cache",
                     static_cast<unsigned long long>(metric_kf.frame_id),
                     integrated_keyframes_.size(),
                     pocketscan::log::GetProcessRssMb());
            }
        } else {
            ++uncached_integrated_keyframes_;
            if (uncached_integrated_keyframes_ == 1) {
                LOGW("TsdfWorker: reached keyframe cache cap (%zu); subsequent keyframes will not be cached for BA re-integration",
                     max_cached);
            }
        }
    }
    const int integrated_count = tsdf_manager_.GetIntegratedKeyframeCount();
    keyframe_count_.store(integrated_count, std::memory_order_relaxed);

    const BaConfig ba_cfg = bundle_adjuster_.GetBaConfig();
    if (ba_cfg.enabled &&
        ba_cfg.sliding_window_interval > 0 &&
        integrated_count >= ba_cfg.sliding_window_interval &&
        (integrated_count % ba_cfg.sliding_window_interval == 0)) {
        const PoseGraphOptimizationResult sw_opt =
            bundle_adjuster_.OptimizeSlidingWindow(
                pose_graph_,
                static_cast<size_t>(std::max(kSlidingWindowMinSize, ba_cfg.sliding_window_size)),
                /*max_iterations=*/kSlidingWindowMaxIters);
        if (sw_opt.converged) {
            LOGI("TsdfWorker: sliding-window BA converged at kf=%d (max_pose_corr=%.1fmm, max_scale_corr=%.1f%%, loops=%zu)",
                 integrated_count, sw_opt.max_pose_correction_m * 1000.0f,
                 sw_opt.max_scale_correction_pct, sw_opt.num_loop_closures);
            Eigen::Matrix4f latest_T_wc = Eigen::Matrix4f::Identity();
            float latest_a = 1.0f;
            float latest_b = 0.0f;
            if (pose_graph_.GetLatestNodeState(latest_T_wc, latest_a, latest_b)) {
                metric_aligner_.UpdateReferenceKeyframePose(latest_T_wc, latest_a, latest_b);
            }
            arcore_tracker_.SetAuxiliaryWorldPoints(
                sift_anchor_estimator_.GetRecentSiftPoints(pose_graph_, kAuxSiftMaxPoints, kAuxSiftRecentKfs));
        } else {
            LOGW("TsdfWorker: sliding-window BA did not converge at kf=%d", integrated_count);
        }
    }

    MaybeUpdatePreviewMesh(integrated_count);
}

void ReconstructionPipeline::DepthWorkerLoop() {
    SetBackgroundWorkerThreadPriority("ps_depth_wrk");
    while (running_.load(std::memory_order_acquire) &&
           !depth_stopped_.load(std::memory_order_acquire)) {
        if (pausing_workers_.load(std::memory_order_acquire)) {
            depth_in_flight_.store(false, std::memory_order_seq_cst);
            idle_cv_.notify_all();
            std::unique_lock<std::mutex> lock(worker_mutex_);
            depth_cv_.wait(lock, [this]() {
                return !pausing_workers_.load(std::memory_order_acquire) ||
                       !running_.load(std::memory_order_acquire) ||
                       depth_stopped_.load(std::memory_order_acquire);
            });
            continue;
        }

        depth_in_flight_.store(true, std::memory_order_seq_cst);
        KeyframePacket packet;
        if (pausing_workers_.load(std::memory_order_acquire) ||
            depth_stopped_.load(std::memory_order_acquire) ||
            !capture_to_depth_queue_.TryPop(packet)) {
            depth_in_flight_.store(false, std::memory_order_seq_cst);
            idle_cv_.notify_all();

            std::unique_lock<std::mutex> lock(worker_mutex_);
            if (!running_.load(std::memory_order_acquire) ||
                depth_stopped_.load(std::memory_order_acquire)) {
                break;
            }
            if (capture_to_depth_queue_.Empty() ||
                pausing_workers_.load(std::memory_order_acquire)) {
                depth_cv_.wait_for(lock, std::chrono::milliseconds(1));
            }
            continue;
        }

        try {
            ProcessKeyframeOnDepthWorker(std::move(packet));
        } catch (const std::bad_alloc&) {
            LOGE("DepthWorker: caught std::bad_alloc on keyframe; dropping frame (rss=%.1fMB)",
                 pocketscan::log::GetProcessRssMb());
        }
        depth_in_flight_.store(false, std::memory_order_seq_cst);
        tsdf_cv_.notify_one();
        idle_cv_.notify_all();
    }

    depth_in_flight_.store(false, std::memory_order_seq_cst);
    idle_cv_.notify_all();
}

void ReconstructionPipeline::TsdfWorkerLoop() {
    SetBackgroundWorkerThreadPriority("ps_tsdf_wrk");
    while (running_.load(std::memory_order_acquire)) {
        if (pausing_workers_.load(std::memory_order_acquire)) {
            tsdf_in_flight_.store(false, std::memory_order_seq_cst);
            idle_cv_.notify_all();
            std::unique_lock<std::mutex> lock(worker_mutex_);
            tsdf_cv_.wait(lock, [this]() {
                return !pausing_workers_.load(std::memory_order_acquire) ||
                       !running_.load(std::memory_order_acquire);
            });
            continue;
        }

        tsdf_in_flight_.store(true, std::memory_order_seq_cst);
        TsdfQueueItem item;
        if (pausing_workers_.load(std::memory_order_acquire) ||
            !depth_to_tsdf_queue_.TryPop(item)) {
            tsdf_in_flight_.store(false, std::memory_order_seq_cst);
            idle_cv_.notify_all();

            std::unique_lock<std::mutex> lock(worker_mutex_);
            if (!running_.load(std::memory_order_acquire)) {
                break;
            }
            if (depth_to_tsdf_queue_.Empty() ||
                pausing_workers_.load(std::memory_order_acquire)) {
                tsdf_cv_.wait_for(lock, std::chrono::milliseconds(1));
            }
            continue;
        }

        try {
            ProcessTsdfQueueItem(std::move(item));
        } catch (const std::bad_alloc&) {
            ClearPreviewMesh();
            LOGE("TsdfWorker: caught std::bad_alloc integrating keyframe; cleared preview mesh (blocks=%zu, rss=%.1fMB)",
                 tsdf_manager_.GetAllocatedBlockCount(),
                 pocketscan::log::GetProcessRssMb());
        }
        tsdf_in_flight_.store(false, std::memory_order_seq_cst);
        idle_cv_.notify_all();
    }

    tsdf_in_flight_.store(false, std::memory_order_seq_cst);
    idle_cv_.notify_all();
}

}  // namespace pocketscan

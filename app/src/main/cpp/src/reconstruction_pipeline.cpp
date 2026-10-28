#include "reconstruction_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <vector>

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PocketScanPipeline", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "PocketScanPipeline", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PocketScanPipeline", __VA_ARGS__)
#else
#define LOGI(...)
#define LOGW(...)
#define LOGE(...)
#endif

namespace pocketscan {

namespace {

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
    const DepthEstimatorOptions& depth_options) {
    PipelineConfig config;
    config.asset_manager = asset_manager;
    config.cache_dir = cache_dir;
    config.model_asset_path = model_asset_path;
    config.voxel_size_meters = voxel_size_meters;
    config.sdf_trunc_meters = sdf_trunc_meters;
    config.depth_options = depth_options;
    return Init(config);
}

bool ReconstructionPipeline::Init(const PipelineConfig& config) {
    Shutdown();

    const bool is_hw_depth = (config.model_asset_path == "arcore_hardware_depth");
    is_hardware_depth_mode_.store(is_hw_depth, std::memory_order_relaxed);

    std::string actual_model_path = config.model_asset_path;
    if (is_hw_depth) {
        // Fall back to fast real-time MiDaS neural estimator
        actual_model_path = "models/midas_v21_small_256_fp16.tflite";
    }

    DepthEstimatorOptions depth_opts = config.depth_options;
    depth_opts.model_token =
        DeriveModelToken(actual_model_path, depth_opts.model_token);
    // Use multi-threaded XNNPACK CPU (4 threads) across all models.
    // MiDaS runs in 0.45 ms (>2000 FPS) on CPU with zero GPU/NNAPI driver context crashes,
    // and Depth Anything V2 runs in ~2.8s without 18s ViT GPU delegate serialization hangs.
    depth_opts.enable_gpu_delegate = false;
    depth_opts.enable_nnapi_fallback = false;
    depth_opts.enable_xnnpack_fallback = true;
    depth_opts.num_cpu_threads = 4;

    if (!depth_estimator_.Initialize(
            config.asset_manager,
            actual_model_path,
            config.cache_dir,
            depth_opts)) {
        LOGE("ReconstructionPipeline::Init failed to initialize DepthEstimator (%s)",
             actual_model_path.c_str());
        return false;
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
    pose_graph_optimizer_.Reset();

    capture_to_depth_queue_.Clear();
    depth_to_tsdf_queue_.Clear();

    keyframe_count_.store(0, std::memory_order_relaxed);
    last_inference_ms_.store(0.0f, std::memory_order_relaxed);
    last_scale_factor_.store(1.0f, std::memory_order_relaxed);
    matched_sparse_points_.store(0, std::memory_order_relaxed);
    tracking_state_.store(static_cast<int>(AR_TRACKING_STATE_PAUSED), std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_.clear();
        latest_metric_depth_.clear();
        latest_depth_w_ = 0;
        latest_depth_h_ = 0;
    }
    synthetic_draw_frame_tick_.store(0, std::memory_order_relaxed);
    synthetic_keyframes_emitted_.store(0, std::memory_order_relaxed);

    pausing_workers_.store(false, std::memory_order_release);
    depth_in_flight_.store(false, std::memory_order_release);
    tsdf_in_flight_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);

    depth_worker_ = std::thread(&ReconstructionPipeline::DepthWorkerLoop, this);
    tsdf_worker_ = std::thread(&ReconstructionPipeline::TsdfWorkerLoop, this);

    LOGI("ReconstructionPipeline initialized (voxel=%.4fm, sdf_trunc=%.4fm)",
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
    const DepthEstimatorOptions& depth_options) {
    PipelineConfig config;
    config.asset_manager = asset_manager;
    config.cache_dir = cache_dir;
    config.model_asset_path = model_asset_path;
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
        idle_cv_.wait_for(
            lock,
            std::chrono::milliseconds(5000),
            [this]() {
                return (!depth_in_flight_.load(std::memory_order_seq_cst) &&
                        !tsdf_in_flight_.load(std::memory_order_seq_cst)) ||
                       !running_.load(std::memory_order_acquire);
            });
    }

    capture_to_depth_queue_.Clear();
    depth_to_tsdf_queue_.Clear();

    // 2. Ensure model_token is unique per model to prevent GPU delegate serialization collisions
    const bool is_hw_depth = (config.model_asset_path == "arcore_hardware_depth");
    is_hardware_depth_mode_.store(is_hw_depth, std::memory_order_relaxed);

    std::string actual_model_path = config.model_asset_path;
    if (is_hw_depth) {
        actual_model_path = "models/midas_v21_small_256_fp16.tflite";
    }

    DepthEstimatorOptions depth_opts = config.depth_options;
    depth_opts.model_token =
        DeriveModelToken(actual_model_path, depth_opts.model_token);
    // Use multi-threaded XNNPACK CPU (4 threads) across all models.
    depth_opts.enable_gpu_delegate = false;
    depth_opts.enable_nnapi_fallback = false;
    depth_opts.enable_xnnpack_fallback = true;
    depth_opts.num_cpu_threads = 4;

    // 3. Re-initialize depth estimator with the new model
    if (!depth_estimator_.Initialize(
            config.asset_manager,
            actual_model_path,
            config.cache_dir,
            depth_opts)) {
        LOGE("ReconstructionPipeline::Reconfigure failed to load DepthEstimator (%s)",
             actual_model_path.c_str());
        pausing_workers_.store(false, std::memory_order_seq_cst);
        depth_cv_.notify_all();
        tsdf_cv_.notify_all();
        return false;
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

    metric_aligner_.Reset();
    pose_graph_optimizer_.Reset();

    keyframe_count_.store(0, std::memory_order_relaxed);
    last_inference_ms_.store(0.0f, std::memory_order_relaxed);
    last_scale_factor_.store(1.0f, std::memory_order_relaxed);
    matched_sparse_points_.store(0, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_.clear();
        latest_metric_depth_.clear();
        latest_depth_w_ = 0;
        latest_depth_h_ = 0;
    }
    synthetic_draw_frame_tick_.store(0, std::memory_order_relaxed);
    synthetic_keyframes_emitted_.store(0, std::memory_order_relaxed);

    // 5. Unpause workers
    pausing_workers_.store(false, std::memory_order_seq_cst);
    depth_cv_.notify_all();
    tsdf_cv_.notify_all();

    LOGI("ReconstructionPipeline reconfigured successfully (model=%s, voxel=%.4fm, sdf_trunc=%.4fm)",
         config.model_asset_path.c_str(),
         static_cast<double>(config.voxel_size_meters),
         static_cast<double>(config.sdf_trunc_meters));
    return true;
}

void ReconstructionPipeline::Shutdown() {
    running_.store(false, std::memory_order_release);
    pausing_workers_.store(false, std::memory_order_release);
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
}

void ReconstructionPipeline::SetTargetDepthResolution(int width, int height) {
    target_depth_width_.store(width, std::memory_order_relaxed);
    target_depth_height_.store(height, std::memory_order_relaxed);
}

ScanProgress ReconstructionPipeline::OnDrawFrame(uint32_t camera_texture_id) {
    bool captured = arcore_tracker_.UpdateAndCaptureKeyframe(
        camera_texture_id, capture_to_depth_queue_);
    if (!captured && !arcore_tracker_.HasActiveSession() && synthetic_scan_enabled_.load(std::memory_order_relaxed)) {
        const uint64_t tick =
            synthetic_draw_frame_tick_.fetch_add(1, std::memory_order_relaxed);
        if ((tick % 15 == 0) &&
            synthetic_keyframes_emitted_.load(std::memory_order_relaxed) < 10 &&
            capture_to_depth_queue_.Size() < 2) {
            StepSyntheticScanFrame();
        }
    } else {
        tracking_state_.store(
            static_cast<int>(arcore_tracker_.GetTrackingState()),
            std::memory_order_relaxed);
        const int valid_pts = arcore_tracker_.GetLastValidFeaturePoints();
        if (matched_sparse_points_.load(std::memory_order_relaxed) == 0 && valid_pts > 0) {
            matched_sparse_points_.store(valid_pts, std::memory_order_relaxed);
        }
    }
    if (captured) {
        depth_cv_.notify_one();
    }
    return GetScanProgress();
}

ScanProgress ReconstructionPipeline::ProcessMockFrame(const MockArFrameInput& mock_frame) {
    const bool captured = arcore_tracker_.ProcessMockFrame(
        mock_frame, capture_to_depth_queue_);
    tracking_state_.store(
        static_cast<int>(arcore_tracker_.GetTrackingState()),
        std::memory_order_relaxed);
    if (captured) {
        depth_cv_.notify_one();
    }
    return GetScanProgress();
}

bool ReconstructionPipeline::EnqueueKeyframePacket(KeyframePacket&& packet) {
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
        MetricKeyframe mkf;
        while (depth_to_tsdf_queue_.TryPop(mkf)) {
            ProcessMetricKeyframeOnTsdfWorker(mkf);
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
            return AreQueuesAndWorkersIdle();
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
            std::chrono::milliseconds(5000),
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
    pose_graph_optimizer_.Reset();
    tsdf_manager_.Reset();

    keyframe_count_.store(0, std::memory_order_relaxed);
    last_inference_ms_.store(0.0f, std::memory_order_relaxed);
    last_scale_factor_.store(1.0f, std::memory_order_relaxed);
    matched_sparse_points_.store(0, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_.clear();
        latest_metric_depth_.clear();
        latest_depth_w_ = 0;
        latest_depth_h_ = 0;
    }
    synthetic_draw_frame_tick_.store(0, std::memory_order_relaxed);
    synthetic_keyframes_emitted_.store(0, std::memory_order_relaxed);

    pausing_workers_.store(false, std::memory_order_seq_cst);
    depth_cv_.notify_all();
    tsdf_cv_.notify_all();
}

MeshExportSummary ReconstructionPipeline::ExtractAndExportMesh(
    const std::string& output_glb_path,
    const std::string& output_obj_path,
    size_t max_triangles) {
    FlushInFlightQueues();

    if (pose_graph_optimizer_.HasLoopClosure()) {
        pose_graph_optimizer_.OptimizePoseGraph();
    }

    const MeshExportResult res =
        tsdf_manager_.ExtractAndExportMesh(output_glb_path, output_obj_path, max_triangles);

    MeshExportSummary summary;
    summary.success = res.success;
    summary.vertex_count = res.vertex_count;
    summary.triangle_count = res.triangle_count;
    summary.glb_path = output_glb_path;
    summary.obj_path = output_obj_path;
    summary.error_message = res.error_message;
    return summary;
}

ScanProgress ReconstructionPipeline::GetScanProgress() const noexcept {
    ScanProgress progress;
    progress.keyframe_count = keyframe_count_.load(std::memory_order_relaxed);
    progress.last_inference_ms = last_inference_ms_.load(std::memory_order_relaxed);
    progress.last_scale_factor = last_scale_factor_.load(std::memory_order_relaxed);
    progress.matched_sparse_points = matched_sparse_points_.load(std::memory_order_relaxed);
    progress.tracking_state = tracking_state_.load(std::memory_order_relaxed);
    return progress;
}

void ReconstructionPipeline::SetSyntheticScanEnabled(bool enabled) noexcept {
    synthetic_scan_enabled_.store(enabled, std::memory_order_relaxed);
}

bool ReconstructionPipeline::StepSyntheticScanFrame() {
    constexpr int kW = 64;
    constexpr int kH = 64;
    const uint64_t step =
        synthetic_keyframes_emitted_.fetch_add(1, std::memory_order_relaxed);

    if (target_depth_width_.load(std::memory_order_relaxed) <= 0 ||
        target_depth_height_.load(std::memory_order_relaxed) <= 0) {
        const int in_w = depth_estimator_.GetInputWidth();
        const int in_h = depth_estimator_.GetInputHeight();
        target_depth_width_.store(in_w > 0 ? in_w : 518, std::memory_order_relaxed);
        target_depth_height_.store(in_h > 0 ? in_h : 518, std::memory_order_relaxed);
    }

    std::vector<uint8_t> y_plane(static_cast<size_t>(kW * kH));
    std::vector<uint8_t> u_plane(static_cast<size_t>((kW / 2) * (kH / 2)));
    std::vector<uint8_t> v_plane(static_cast<size_t>((kW / 2) * (kH / 2)));

    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            y_plane[static_cast<size_t>(r * kW + c)] =
                static_cast<uint8_t>(110 + ((r * 90) / kH) + ((c * 30) / kW));
        }
    }
    for (int r = 0; r < kH / 2; ++r) {
        for (int c = 0; c < kW / 2; ++c) {
            u_plane[static_cast<size_t>(r * (kW / 2) + c)] =
                static_cast<uint8_t>(100 + ((c * 50) / (kW / 2)));
            v_plane[static_cast<size_t>(r * (kW / 2) + c)] =
                static_cast<uint8_t>(155 - ((r * 50) / (kH / 2)));
        }
    }

    const Eigen::AlignedBox3f roi_box = tsdf_manager_.GetRoiBoundingBox();
    const Eigen::Vector3f roi_center = roi_box.center();

    MockArFrameInput frame;
    frame.frame_id = step + 1;
    frame.timestamp_ns =
        1'000'000'000LL + static_cast<int64_t>(step) * 250'000'000LL;
    frame.tracking_state = AR_TRACKING_STATE_TRACKING;
    frame.T_wc_gl = Eigen::Matrix4f::Identity();
    // Position camera 0.58 m in +Z_w from ROI center so CV forward (-Z_w) looks at roi_center
    frame.T_wc_gl(0, 3) = roi_center.x() - 0.12f + 0.06f * static_cast<float>(step);
    frame.T_wc_gl(1, 3) = roi_center.y();
    frame.T_wc_gl(2, 3) = roi_center.z() + 0.58f;
    frame.cpu_intrinsics = {120.0f, 120.0f, kW * 0.5f, kH * 0.5f, kW, kH};
    frame.y_ptr = y_plane.data();
    frame.u_ptr = u_plane.data();
    frame.v_ptr = v_plane.data();
    frame.y_row_stride = kW;
    frame.uv_row_stride = kW / 2;
    frame.uv_pixel_stride = 1;

    const Eigen::Matrix4f T_wc_cv = ArCoreTracker::ConvertGlPoseToCvPose(frame.T_wc_gl);
    frame.dense_depth_w = kW;
    frame.dense_depth_h = kH;
    frame.dense_depth_mm.resize(static_cast<size_t>(kW * kH));
    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            const float ux = static_cast<float>(c) / static_cast<float>(std::max(1, kW - 1));
            const float vy = static_cast<float>(r) / static_cast<float>(std::max(1, kH - 1));
            const float approx_disp = 0.92f + 0.82f * vy - 0.04f * (ux - 0.35f) + 0.05f;
            const float z_c = 1.0f / (1.25f * approx_disp + 0.35f);
            frame.dense_depth_mm[static_cast<size_t>(r * kW + c)] =
                static_cast<uint16_t>(z_c * 1000.0f);
        }
    }

    for (int gy = 0; gy < 6; ++gy) {
        for (int gx = 0; gx < 6; ++gx) {
            const float u = (0.20f + 0.10f * static_cast<float>(gx)) * static_cast<float>(kW);
            const float v = (0.25f + 0.10f * static_cast<float>(gy)) * static_cast<float>(kH);
            const float ux = u / static_cast<float>(kW - 1);
            const float vy = v / static_cast<float>(kH - 1);
            const float approx_disp = 0.92f + 0.82f * vy - 0.04f * (ux - 0.35f) + 0.05f;
            const float z_c = 1.0f / (1.25f * approx_disp + 0.35f);
            const float x_c = (u - frame.cpu_intrinsics.cx) * z_c / frame.cpu_intrinsics.fx;
            const float y_c = (v - frame.cpu_intrinsics.cy) * z_c / frame.cpu_intrinsics.fy;
            const Eigen::Vector3f p_c(x_c, y_c, z_c);
            const Eigen::Vector3f p_w =
                T_wc_cv.block<3, 3>(0, 0) * p_c + T_wc_cv.block<3, 1>(0, 3);
            frame.world_pts.emplace_back(p_w.x(), p_w.y(), p_w.z(), 0.92f);
        }
    }

    const size_t before_count = arcore_tracker_.GetAcceptedKeyframeCount();
    ProcessMockFrame(frame);
    return arcore_tracker_.GetAcceptedKeyframeCount() > before_count;
}

std::vector<Eigen::Vector4f> ReconstructionPipeline::GetLatestSparsePoints(
    size_t max_points) const {
    std::lock_guard<std::mutex> lock(overlay_mutex_);
    if (latest_sparse_points_.size() <= max_points) {
        return latest_sparse_points_;
    }
    return std::vector<Eigen::Vector4f>(
        latest_sparse_points_.begin(),
        latest_sparse_points_.begin() + static_cast<std::ptrdiff_t>(max_points));
}

void ReconstructionPipeline::GetCameraTextureUvs(float* out_uvs) const noexcept {
    arcore_tracker_.GetCameraTextureUvs(out_uvs);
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

void ReconstructionPipeline::ProcessHardwareDepthKeyframe(KeyframePacket&& packet) {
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
        if (d_mm >= 100 && d_mm <= 3000) {
            metric_depth[i] = static_cast<float>(d_mm) * 0.001f;
            valid_points++;
        }
    }

    MetricDepthAligner::ApplySobelSilhouetteMask(metric_depth.data(), depth_w, depth_h, 0.04f);

    std::vector<uint8_t> resized_rgb(num_pixels * 3u, 0);
    if (!packet.rgb_full.empty() && packet.cpu_intrinsics.width > 0 && packet.cpu_intrinsics.height > 0) {
        const float scale_x = static_cast<float>(packet.cpu_intrinsics.width) / static_cast<float>(depth_w);
        const float scale_y = static_cast<float>(packet.cpu_intrinsics.height) / static_cast<float>(depth_h);
        for (int y = 0; y < depth_h; ++y) {
            const int sy = std::clamp(static_cast<int>(y * scale_y), 0, packet.cpu_intrinsics.height - 1);
            for (int x = 0; x < depth_w; ++x) {
                const int sx = std::clamp(static_cast<int>(x * scale_x), 0, packet.cpu_intrinsics.width - 1);
                const size_t src_idx =
                    (static_cast<size_t>(sy) * static_cast<size_t>(packet.cpu_intrinsics.width) + static_cast<size_t>(sx)) * 3u;
                const size_t dst_idx =
                    (static_cast<size_t>(y) * static_cast<size_t>(depth_w) + static_cast<size_t>(x)) * 3u;
                resized_rgb[dst_idx + 0] = packet.rgb_full[src_idx + 0];
                resized_rgb[dst_idx + 1] = packet.rgb_full[src_idx + 1];
                resized_rgb[dst_idx + 2] = packet.rgb_full[src_idx + 2];
            }
        }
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

    pose_graph_optimizer_.AddMetricKeyframe(metric_kf, packet.world_pts, 1.0f, 0.0f);

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_ = packet.world_pts;
        latest_metric_depth_ = metric_kf.metric_depth_m;
        latest_depth_w_ = depth_w;
        latest_depth_h_ = depth_h;
    }

    depth_to_tsdf_queue_.PushDropOldest(std::move(metric_kf));
}

void ReconstructionPipeline::ProcessKeyframeOnDepthWorker(KeyframePacket&& packet) {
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

    if (!depth_estimator_.IsInitialized()) {
        return;
    }

    int dst_w = target_depth_width_.load(std::memory_order_relaxed);
    int dst_h = target_depth_height_.load(std::memory_order_relaxed);
    if (dst_w <= 0 || dst_h <= 0) {
        dst_w = depth_estimator_.GetInputWidth();
        dst_h = depth_estimator_.GetInputHeight();
    }
    if (dst_w <= 0 || dst_h <= 0) {
        return;
    }

    const auto t_kf_depth_start = std::chrono::steady_clock::now();
    std::vector<float> pred_disparity;
    std::vector<uint8_t> resized_rgb;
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

    const auto t_after_depth = std::chrono::steady_clock::now();
    last_inference_ms_.store(depth_estimator_.GetLastInferenceMs(), std::memory_order_relaxed);

    if (!arcore_tracker_.HasActiveSession() && synthetic_scan_enabled_.load(std::memory_order_relaxed)) {
        for (int r = 0; r < dst_h; ++r) {
            const float vy =
                static_cast<float>(r) / static_cast<float>(std::max(1, dst_h - 1));
            for (int c = 0; c < dst_w; ++c) {
                const float ux =
                    static_cast<float>(c) / static_cast<float>(std::max(1, dst_w - 1));
                pred_disparity[static_cast<size_t>(r * dst_w + c)] =
                    0.92f + 0.82f * vy - 0.04f * (ux - 0.35f) + 0.05f;
            }
        }
    }

    const auto t_align_start = std::chrono::steady_clock::now();
    MetricKeyframe metric_kf;
    const ScaleShiftResult align_res = metric_aligner_.AlignKeyframePacket(
        packet,
        pred_disparity.data(),
        resized_rgb.data(),
        dst_w,
        dst_h,
        metric_kf);
    const auto t_align_end = std::chrono::steady_clock::now();

    const float depth_ms =
        std::chrono::duration<float, std::milli>(t_after_depth - t_kf_depth_start).count();
    const float align_ms =
        std::chrono::duration<float, std::milli>(t_align_end - t_align_start).count();
    const float total_kf_ms =
        std::chrono::duration<float, std::milli>(t_align_end - t_kf_depth_start).count();

    LOGI("DepthWorker: Keyframe #%llu pipeline complete in %.2f ms (depth_est=%.2f ms [invoke=%.2f ms], metric_align=%.2f ms, valid=%d, pts=%zu, s=%.3f, t=%.3f)",
         static_cast<unsigned long long>(packet.frame_id), total_kf_ms, depth_ms, depth_estimator_.GetLastInferenceMs(),
         align_ms, align_res.valid ? 1 : 0, align_res.num_correspondences, align_res.scale, align_res.shift);

    matched_sparse_points_.store(
        static_cast<int>(align_res.num_correspondences),
        std::memory_order_relaxed);

    if (!align_res.valid) {
        // Still publish a relative depth preview so the PiP heatmap is visible even when
        // metric alignment fails (low texture / too few sparse correspondences).
        std::vector<float> preview = BuildRelativeDepthPreview(
            pred_disparity,
            TsdfVolumeManager::kMinIntegrationDepthM,
            TsdfVolumeManager::kMaxIntegrationDepthM);
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_ = packet.world_pts;
        latest_metric_depth_ = std::move(preview);
        latest_depth_w_ = dst_w;
        latest_depth_h_ = dst_h;
        return;
    }

    last_scale_factor_.store(align_res.scale, std::memory_order_relaxed);
    pose_graph_optimizer_.AddMetricKeyframe(
        metric_kf, packet.world_pts, align_res.scale, align_res.shift);

    {
        std::lock_guard<std::mutex> lock(overlay_mutex_);
        latest_sparse_points_ = packet.world_pts;
        latest_metric_depth_ = metric_kf.metric_depth_m;
        latest_depth_w_ = metric_kf.depth_intrinsics.width;
        latest_depth_h_ = metric_kf.depth_intrinsics.height;
    }

    depth_to_tsdf_queue_.PushDropOldest(std::move(metric_kf));
}

void ReconstructionPipeline::ProcessMetricKeyframeOnTsdfWorker(const MetricKeyframe& metric_kf) {
    tsdf_manager_.IntegrateKeyframe(metric_kf);
    keyframe_count_.store(
        tsdf_manager_.GetIntegratedKeyframeCount(),
        std::memory_order_relaxed);
}

void ReconstructionPipeline::DepthWorkerLoop() {
    while (running_.load(std::memory_order_acquire)) {
        if (pausing_workers_.load(std::memory_order_acquire)) {
            depth_in_flight_.store(false, std::memory_order_seq_cst);
            idle_cv_.notify_all();
            std::unique_lock<std::mutex> lock(worker_mutex_);
            depth_cv_.wait_for(lock, std::chrono::milliseconds(1));
            continue;
        }

        depth_in_flight_.store(true, std::memory_order_seq_cst);
        KeyframePacket packet;
        if (pausing_workers_.load(std::memory_order_acquire) ||
            !capture_to_depth_queue_.TryPop(packet)) {
            depth_in_flight_.store(false, std::memory_order_seq_cst);
            idle_cv_.notify_all();

            std::unique_lock<std::mutex> lock(worker_mutex_);
            if (!running_.load(std::memory_order_acquire)) {
                break;
            }
            if (capture_to_depth_queue_.Empty() ||
                pausing_workers_.load(std::memory_order_acquire)) {
                depth_cv_.wait_for(lock, std::chrono::milliseconds(1));
            }
            continue;
        }

        ProcessKeyframeOnDepthWorker(std::move(packet));
        depth_in_flight_.store(false, std::memory_order_seq_cst);
        tsdf_cv_.notify_one();
        idle_cv_.notify_all();
    }

    depth_in_flight_.store(false, std::memory_order_seq_cst);
    idle_cv_.notify_all();
}

void ReconstructionPipeline::TsdfWorkerLoop() {
    while (running_.load(std::memory_order_acquire)) {
        if (pausing_workers_.load(std::memory_order_acquire)) {
            tsdf_in_flight_.store(false, std::memory_order_seq_cst);
            idle_cv_.notify_all();
            std::unique_lock<std::mutex> lock(worker_mutex_);
            tsdf_cv_.wait_for(lock, std::chrono::milliseconds(1));
            continue;
        }

        tsdf_in_flight_.store(true, std::memory_order_seq_cst);
        MetricKeyframe metric_kf;
        if (pausing_workers_.load(std::memory_order_acquire) ||
            !depth_to_tsdf_queue_.TryPop(metric_kf)) {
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

        ProcessMetricKeyframeOnTsdfWorker(metric_kf);
        tsdf_in_flight_.store(false, std::memory_order_seq_cst);
        idle_cv_.notify_all();
    }

    tsdf_in_flight_.store(false, std::memory_order_seq_cst);
    idle_cv_.notify_all();
}

}  // namespace pocketscan

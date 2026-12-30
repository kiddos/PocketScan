#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "benchmark_arcore_tracker.h"
#include "mock_ar_frame_input.h"
#include "reconstruction_pipeline.h"

namespace pocketscan {

/**
 * Host/testing subclass of `ReconstructionPipeline` providing deterministic
 * mock-frame and cached-disparity offline execution helpers for unit tests
 * and `pocketscan_pipeline_runner`.
 */
class BenchmarkReconstructionPipeline : public ReconstructionPipeline {
public:
    using ReconstructionPipeline::ReconstructionPipeline;

    struct OfflineKeyframeResult {
        bool align_valid = false;
        ScaleShiftResult align_result{};
        MetricKeyframe metric_keyframe{};
        size_t roi_accepted_pixels = 0;
        size_t consistency_rejected_pixels = 0;
        size_t allocated_blocks = 0;
    };

    struct GlobalOptResult {
        bool ran = false;
        bool converged = false;
        int num_loop_closures = 0;
        float max_pose_correction_m = 0.0f;
        float max_scale_correction_pct = 0.0f;
        bool reintegrated = false;
        size_t cached_keyframes = 0;
        size_t uncached_keyframes = 0;
    };

    /**
     * Feeds a `MockArFrameInput` through `BenchmarkArCoreTracker` into
     * `capture_to_depth_queue_` for async worker-thread tests.
     */
    ScanProgress ProcessMockFrame(const MockArFrameInput& mock_frame);

    std::vector<ScanProgress> ProcessMockSequence(
        const std::vector<MockArFrameInput>& frames);

    /**
     * Synchronously aligns a captured `KeyframePacket` against a precomputed
     * disparity map, and optionally inserts it into `PoseGraph`, runs
     * `LoopClosureIcpRefiner`, integrates it into `TsdfVolumeManager`, and runs
     * sliding-window BA via `G2oBundleAdjuster`.
     */
    OfflineKeyframeResult ProcessMockFrameWithDisparity(
        const KeyframePacket& pkt,
        const float* pred_disparity,
        const uint8_t* resized_rgb,
        int target_w,
        int target_h,
        bool integrate = true,
        bool respect_cache_cap = true);

    std::vector<OfflineKeyframeResult> ProcessMockSequenceWithDisparities(
        const std::vector<KeyframePacket>& packets,
        const std::vector<std::vector<float>>& disparities,
        const std::vector<std::vector<uint8_t>>& rgbs,
        int target_w,
        int target_h,
        bool integrate = true,
        bool respect_cache_cap = true);

    /**
     * Direct synchronous wrapper around `ReconstructionPipeline::ProcessMetricKeyframeOnTsdfWorker`.
     */
    void ProcessMetricKeyframe(const MetricKeyframe& metric_kf);

    /**
     * Runs export-time global BA (when enabled and >= 2 nodes) and re-integrates
     * cached keyframes when corrections exceed threshold.
     */
    GlobalOptResult RunGlobalOptimizationAndReintegrate(bool respect_cache_cap = true);

    const std::vector<MetricKeyframe>& GetCachedMetricKeyframes() const noexcept {
        return integrated_keyframes_;
    }

    size_t GetUncachedKeyframeCount() const noexcept {
        return uncached_integrated_keyframes_;
    }

    BenchmarkArCoreTracker& GetMockTracker() noexcept { return mock_tracker_; }
    const BenchmarkArCoreTracker& GetMockTracker() const noexcept { return mock_tracker_; }

private:
    BenchmarkArCoreTracker mock_tracker_;
};

}  // namespace pocketscan

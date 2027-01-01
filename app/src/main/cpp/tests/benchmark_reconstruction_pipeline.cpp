#include "benchmark_reconstruction_pipeline.h"

#include <algorithm>

namespace pocketscan {

ScanProgress BenchmarkReconstructionPipeline::ProcessMockFrame(
    const MockArFrameInput& mock_frame) {
    mock_tracker_.SetGatekeeperConfig(arcore_tracker_.GetGatekeeperConfig());
    const bool captured = mock_tracker_.ProcessMockFrame(
        mock_frame,
        capture_to_depth_queue_,
        nullptr,
        capture_enabled_.load(std::memory_order_acquire));
    arcore_tracker_.CopyTelemetryFrom(mock_tracker_);
    tracking_state_.store(
        static_cast<int>(mock_tracker_.GetTrackingState()),
        std::memory_order_relaxed);
    if (captured) {
        depth_cv_.notify_one();
    }
    return GetScanProgress();
}

std::vector<ScanProgress> BenchmarkReconstructionPipeline::ProcessMockSequence(
    const std::vector<MockArFrameInput>& frames) {
    std::vector<ScanProgress> results;
    results.reserve(frames.size());
    for (const auto& frame : frames) {
        results.push_back(ProcessMockFrame(frame));
    }
    return results;
}

BenchmarkReconstructionPipeline::OfflineKeyframeResult
BenchmarkReconstructionPipeline::ProcessMockFrameWithDisparity(
    const KeyframePacket& pkt,
    const float* pred_disparity,
    const uint8_t* resized_rgb,
    int target_w,
    int target_h,
    bool integrate,
    bool respect_cache_cap) {
    OfflineKeyframeResult out;
    out.align_result = metric_aligner_.AlignKeyframePacket(
        pkt, pred_disparity, resized_rgb, target_w, target_h, out.metric_keyframe);
    out.align_valid = out.align_result.valid;

    if (!out.align_valid) {
        return out;
    }

    last_scale_factor_.store(out.align_result.scale, std::memory_order_relaxed);
    matched_sparse_points_.store(
        out.align_result.num_correspondences, std::memory_order_relaxed);

    if (integrate) {
        const size_t idx = pose_graph_.AddMetricKeyframe(
            out.metric_keyframe,
            pkt.world_pts,
            out.align_result.scale,
            out.align_result.shift,
            out.align_result.arcore_correspondences);
        loop_icp_refiner_.ProcessNewKeyframe(pose_graph_, idx);
        tsdf_manager_.IntegrateKeyframe(out.metric_keyframe);
    }

    {
        std::lock_guard<std::mutex> lock(integrated_keyframes_mutex_);
        if (!respect_cache_cap ||
            integrated_keyframes_.size() < kDefaultMaxCachedKeyframesForReintegration) {
            integrated_keyframes_.push_back(out.metric_keyframe);
        } else {
            ++uncached_integrated_keyframes_;
        }
    }

    if (integrate) {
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
                    static_cast<size_t>(std::max(4, ba_cfg.sliding_window_size)),
                    /*max_iterations=*/8);
            if (sw_opt.converged) {
                Eigen::Matrix4f latest_T_wc = Eigen::Matrix4f::Identity();
                float latest_a = 1.0f;
                float latest_b = 0.0f;
                if (pose_graph_.GetLatestNodeState(latest_T_wc, latest_a, latest_b)) {
                    metric_aligner_.UpdateReferenceKeyframePose(latest_T_wc, latest_a, latest_b);
                }
            }
        }
    }

    out.roi_accepted_pixels = tsdf_manager_.GetLastRoiAcceptedPixels();
    out.consistency_rejected_pixels = tsdf_manager_.GetLastConsistencyRejectedPixels();
    out.allocated_blocks = tsdf_manager_.GetAllocatedBlockCount();
    return out;
}

std::vector<BenchmarkReconstructionPipeline::OfflineKeyframeResult>
BenchmarkReconstructionPipeline::ProcessMockSequenceWithDisparities(
    const std::vector<KeyframePacket>& packets,
    const std::vector<std::vector<float>>& disparities,
    const std::vector<std::vector<uint8_t>>& rgbs,
    int target_w,
    int target_h,
    bool integrate,
    bool respect_cache_cap) {
    const size_t n = std::min({packets.size(), disparities.size(), rgbs.size()});
    std::vector<OfflineKeyframeResult> results;
    results.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        results.push_back(ProcessMockFrameWithDisparity(
            packets[i],
            disparities[i].data(),
            rgbs[i].data(),
            target_w,
            target_h,
            integrate,
            respect_cache_cap));
    }
    return results;
}

void BenchmarkReconstructionPipeline::ProcessMetricKeyframe(const MetricKeyframe& metric_kf) {
    ProcessMetricKeyframeOnTsdfWorker(metric_kf);
}

BenchmarkReconstructionPipeline::GlobalOptResult
BenchmarkReconstructionPipeline::RunGlobalOptimizationAndReintegrate(bool respect_cache_cap) {
    GlobalOptResult res;
    std::lock_guard<std::mutex> lock(integrated_keyframes_mutex_);
    res.cached_keyframes = integrated_keyframes_.size();
    res.uncached_keyframes = uncached_integrated_keyframes_;

    const BaConfig ba_cfg = bundle_adjuster_.GetBaConfig();
    if (!ba_cfg.enabled || !ba_cfg.enable_global_ba || pose_graph_.GetNodeCount() < 2) {
        return res;
    }

    res.ran = true;
    const PoseGraphOptimizationResult opt =
        bundle_adjuster_.OptimizePoseGraph(pose_graph_, ba_cfg.global_iterations);
    res.converged = opt.converged;
    res.num_loop_closures = opt.num_loop_closures;
    res.max_pose_correction_m = opt.max_pose_correction_m;
    res.max_scale_correction_pct = opt.max_scale_correction_pct;

    const bool cache_ok = !respect_cache_cap || (uncached_integrated_keyframes_ == 0);
    const bool ba_needs_reint = opt.converged &&
        (opt.max_pose_correction_m > 0.002f || opt.max_scale_correction_pct > 0.5f);
    if (cache_ok && !integrated_keyframes_.empty() &&
        (ba_needs_reint || (export_mv_config_.enabled && integrated_keyframes_.size() >= 3))) {
        if (ba_needs_reint) {
            pose_graph_.ApplyOptimizedPosesToKeyframes(integrated_keyframes_);
        }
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
        res.reintegrated = true;
    }
    return res;
}

}  // namespace pocketscan

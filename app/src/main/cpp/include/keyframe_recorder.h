#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "keyframe_packet.h"
#include "pose_graph.h"

namespace pocketscan {

/**
 * Asynchronous disk recorder that persists accepted keyframes and metadata in
 * host `pocketscan_pipeline_runner`-compatible format:
 *
 *   output_dir/
 *     calibration.txt              ("fx fy cx cy")
 *     poses.txt                    ("# frame_idx timestamp_sec image_name sharpness T_wc_cv(16 row-major floats)")
 *     rgb.txt                      ("timestamp_sec rgb/frame_XXXX.png")
 *     rgb/frame_XXXX.png           (lossless 8-bit RGB PNG)
 *     sparse_points/frame_XXXX.txt ("x y z confidence")
 *     raw_depth/frame_XXXX.png     (optional 16-bit mm grayscale PNG)
 *     raw_depth_conf/frame_XXXX.png(optional 8-bit grayscale PNG)
 *     metric_depth/frame_XXXX.png  (16-bit mm grayscale PNG of aligned metric depth)
 *     metric_depth_intrinsics.txt  ("fx fy cx cy w h")
 *     optimized_poses.txt          (written at export time after BA/ICP)
 */
class KeyframeRecorder {
public:
    KeyframeRecorder();
    ~KeyframeRecorder();

    KeyframeRecorder(const KeyframeRecorder&) = delete;
    KeyframeRecorder& operator=(const KeyframeRecorder&) = delete;

    /**
     * Enables/disables recording and sets the target directory.
     * Creates subdirectories and starts the background writer thread when enabled.
     */
    void Configure(bool enabled, const std::string& output_dir);

    bool IsEnabled() const noexcept {
        return enabled_.load(std::memory_order_acquire);
    }

    std::string GetOutputDir() const;

    /**
     * Enqueues a raw keyframe (RGB888, pose, intrinsics, sparse points, optional raw depth)
     * for asynchronous disk writing on the background I/O thread.
     */
    void EnqueueRawKeyframe(const KeyframePacket& packet);

    /**
     * Enqueues an aligned metric depth map (converted to 16-bit millimeter grayscale PNG)
     * for asynchronous disk writing on the background I/O thread.
     */
    void EnqueueMetricDepth(
        uint64_t frame_id,
        const Intrinsics& depth_intrinsics,
        const std::vector<float>& metric_depth_m);

    /**
     * Flushes queued writes and writes `optimized_poses.txt`.
     */
    void WriteOptimizedPoses(const PoseGraph& pose_graph);

    /**
     * Blocks until all currently queued write tasks have been written to disk.
     */
    void Flush();

    /**
     * Drops pending writes, closes open text streams, and resets per-scan counters.
     */
    void Reset();

    /**
     * Flushes/stops and joins the background writer thread.
     */
    void Shutdown();

    /**
     * Number of raw keyframes successfully written to disk in the current session.
     */
    int GetRecordedKeyframeCount() const noexcept {
        return recorded_count_.load(std::memory_order_relaxed);
    }

private:
    struct RawKeyframeWriteTask {
        uint64_t frame_id = 0;
        int64_t timestamp_ns = 0;
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        Intrinsics cpu_intrinsics{};
        std::vector<uint8_t> rgb_full;
        std::vector<Eigen::Vector4f> world_pts;
        std::vector<uint16_t> raw_depth_mm;
        std::vector<uint8_t> raw_depth_conf;
        int raw_depth_w = 0;
        int raw_depth_h = 0;
        int depth_rotation_cw_deg = 0;
    };

    struct MetricDepthWriteTask {
        uint64_t frame_id = 0;
        Intrinsics depth_intrinsics{};
        std::vector<float> metric_depth_m;
    };

    using WriteTask = std::variant<RawKeyframeWriteTask, MetricDepthWriteTask>;

    void EnsureWorkerStartedLocked();
    void WorkerLoop();
    void ProcessRawTask(const RawKeyframeWriteTask& task, const std::string& dir);
    void ProcessMetricDepthTask(const MetricDepthWriteTask& task, const std::string& dir);
    void CloseTextStreamsLocked();

    std::atomic<bool> enabled_{false};
    std::atomic<int> recorded_count_{0};

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;

    std::string output_dir_;
    std::deque<WriteTask> queue_;
    std::thread worker_thread_;
    bool stop_requested_ = false;
    bool task_in_flight_ = false;

    // Accessed only on writer thread (or while writer is stopped/idle under mutex_).
    std::ofstream poses_stream_;
    std::ofstream rgb_list_stream_;
    std::ofstream rotations_stream_;
    bool calibration_written_ = false;
    bool metric_intrinsics_written_ = false;
    bool has_first_timestamp_ = false;
    int64_t first_timestamp_ns_ = 0;
    std::string open_streams_dir_;
};

}  // namespace pocketscan

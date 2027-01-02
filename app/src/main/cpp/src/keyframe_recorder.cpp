#include "keyframe_recorder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <sstream>

#include "pocketscan_log.h"

#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace fs = std::filesystem;

namespace pocketscan {

namespace {

constexpr const char* kTag = "KeyframeRecorder";

uint32_t Crc32Update(uint32_t crc, const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static bool initialized = false;
    if (!initialized) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            table[i] = c;
        }
        initialized = true;
    }
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
    }
    return crc;
}

void AppendBe32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void AppendPngChunk(
    std::vector<uint8_t>& png,
    const char type[4],
    const uint8_t* data,
    size_t len) {
    AppendBe32(png, static_cast<uint32_t>(len));
    const size_t type_offset = png.size();
    png.push_back(static_cast<uint8_t>(type[0]));
    png.push_back(static_cast<uint8_t>(type[1]));
    png.push_back(static_cast<uint8_t>(type[2]));
    png.push_back(static_cast<uint8_t>(type[3]));
    if (len > 0 && data != nullptr) {
        png.insert(png.end(), data, data + len);
    }
    uint32_t crc = 0xFFFFFFFFu;
    crc = Crc32Update(crc, png.data() + type_offset, 4 + len);
    crc ^= 0xFFFFFFFFu;
    AppendBe32(png, crc);
}

bool WriteGray16Png(const std::string& path, int width, int height, const uint16_t* pixels) {
    if (width <= 0 || height <= 0 || pixels == nullptr) {
        return false;
    }

    const size_t row_bytes = 1u + static_cast<size_t>(width) * 2u;
    std::vector<uint8_t> raw(row_bytes * static_cast<size_t>(height), 0);
    for (int y = 0; y < height; ++y) {
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * row_bytes;
        dst[0] = 0;  // filter type: None
        const uint16_t* src = pixels + static_cast<size_t>(y) * static_cast<size_t>(width);
        for (int x = 0; x < width; ++x) {
            const uint16_t val = src[x];
            dst[1 + x * 2] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
            dst[2 + x * 2] = static_cast<uint8_t>(val & 0xFFu);
        }
    }

    int zlen = 0;
    unsigned char* zdata = stbi_zlib_compress(
        raw.data(),
        static_cast<int>(raw.size()),
        &zlen,
        6);
    if (zdata == nullptr || zlen <= 0) {
        if (zdata != nullptr) {
            STBIW_FREE(zdata);
        }
        return false;
    }

    static const uint8_t kPngSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> png;
    png.reserve(64 + static_cast<size_t>(zlen));
    png.insert(png.end(), kPngSig, kPngSig + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13);
    AppendBe32(ihdr, static_cast<uint32_t>(width));
    AppendBe32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(16);  // bit depth: 16
    ihdr.push_back(0);   // color type: grayscale
    ihdr.push_back(0);   // compression: deflate
    ihdr.push_back(0);   // filter: adaptive
    ihdr.push_back(0);   // interlace: none
    AppendPngChunk(png, "IHDR", ihdr.data(), ihdr.size());
    AppendPngChunk(png, "IDAT", zdata, static_cast<size_t>(zlen));
    AppendPngChunk(png, "IEND", nullptr, 0);

    STBIW_FREE(zdata);

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return ofs.good();
}

std::string FormatFrameStem(uint64_t frame_id) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "frame_%04llu", static_cast<unsigned long long>(frame_id));
    return std::string(buf);
}

void EnsureDirExists(const fs::path& dir) {
    std::error_code ec;
    fs::create_directories(dir, ec);
}

}  // namespace

KeyframeRecorder::KeyframeRecorder() = default;

KeyframeRecorder::~KeyframeRecorder() {
    Shutdown();
}

void KeyframeRecorder::Configure(bool enabled, const std::string& output_dir) {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool dir_changed = (output_dir_ != output_dir);
    output_dir_ = output_dir;

    if (dir_changed) {
        CloseTextStreamsLocked();
        calibration_written_ = false;
        metric_intrinsics_written_ = false;
        has_first_timestamp_ = false;
        first_timestamp_ns_ = 0;
        recorded_count_.store(0, std::memory_order_relaxed);
    }

    if (enabled && !output_dir.empty()) {
        const fs::path root(output_dir);
        EnsureDirExists(root);
        EnsureDirExists(root / "rgb");
        EnsureDirExists(root / "sparse_points");
        EnsureDirExists(root / "metric_depth");
        EnsureDirExists(root / "raw_depth");
        EnsureDirExists(root / "raw_depth_conf");
        EnsureWorkerStartedLocked();
        enabled_.store(true, std::memory_order_release);
        POCKETSCAN_LOGI(kTag, "Keyframe recording ENABLED -> %s", output_dir.c_str());
    } else {
        enabled_.store(false, std::memory_order_release);
        POCKETSCAN_LOGI(kTag, "Keyframe recording DISABLED");
    }
}

std::string KeyframeRecorder::GetOutputDir() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return output_dir_;
}

void KeyframeRecorder::EnqueueRawKeyframe(const KeyframePacket& packet) {
    if (!enabled_.load(std::memory_order_acquire)) {
        return;
    }
    if (packet.rgb_full.empty() ||
        packet.cpu_intrinsics.width <= 0 ||
        packet.cpu_intrinsics.height <= 0) {
        return;
    }

    RawKeyframeWriteTask task;
    task.frame_id = packet.frame_id;
    task.timestamp_ns = packet.timestamp_ns;
    task.T_wc = packet.T_wc;
    task.cpu_intrinsics = packet.cpu_intrinsics;
    task.rgb_full = packet.rgb_full;
    task.world_pts = packet.world_pts;
    task.raw_depth_mm = packet.raw_depth_mm;
    task.raw_depth_conf = packet.raw_depth_conf;
    task.raw_depth_w = packet.raw_depth_w;
    task.raw_depth_h = packet.raw_depth_h;
    task.depth_rotation_cw_deg = packet.depth_rotation_cw_deg;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enabled_.load(std::memory_order_acquire) || output_dir_.empty()) {
            return;
        }
        EnsureWorkerStartedLocked();
        queue_.push_back(std::move(task));
    }
    cv_.notify_one();
}

void KeyframeRecorder::EnqueueMetricDepth(
    uint64_t frame_id,
    const Intrinsics& depth_intrinsics,
    const std::vector<float>& metric_depth_m) {
    if (!enabled_.load(std::memory_order_acquire)) {
        return;
    }
    if (metric_depth_m.empty() || depth_intrinsics.width <= 0 || depth_intrinsics.height <= 0) {
        return;
    }

    MetricDepthWriteTask task;
    task.frame_id = frame_id;
    task.depth_intrinsics = depth_intrinsics;
    task.metric_depth_m = metric_depth_m;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!enabled_.load(std::memory_order_acquire) || output_dir_.empty()) {
            return;
        }
        EnsureWorkerStartedLocked();
        queue_.push_back(std::move(task));
    }
    cv_.notify_one();
}

void KeyframeRecorder::WriteOptimizedPoses(const PoseGraph& pose_graph) {
    if (!enabled_.load(std::memory_order_acquire)) {
        return;
    }

    Flush();

    std::string dir;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        dir = output_dir_;
    }
    if (dir.empty()) {
        return;
    }

    const fs::path root(dir);
    EnsureDirExists(root);

    const auto nodes = pose_graph.GetNodesSnapshot();
    {
        std::ofstream ofs(root / "optimized_poses.txt");
        if (ofs.is_open()) {
            ofs << "# frame_id depth_scale depth_shift T_wc_cv(16 row-major floats)\n";
            ofs << std::fixed << std::setprecision(8);
            for (const auto& node : nodes) {
                ofs << node.frame_id << ' ' << node.depth_scale << ' ' << node.depth_shift;
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        ofs << ' ' << node.T_wc(r, c);
                    }
                }
                ofs << '\n';
            }
        }
    }

    POCKETSCAN_LOGI(
        kTag,
        "Wrote optimized_poses.txt (%zu nodes) to %s",
        nodes.size(),
        dir.c_str());
}

void KeyframeRecorder::Flush() {
    std::unique_lock<std::mutex> lock(mutex_);
    idle_cv_.wait(lock, [this]() {
        return queue_.empty() && !task_in_flight_;
    });
    if (poses_stream_.is_open()) {
        poses_stream_.flush();
    }
    if (rgb_list_stream_.is_open()) {
        rgb_list_stream_.flush();
    }
    if (rotations_stream_.is_open()) {
        rotations_stream_.flush();
    }
}

void KeyframeRecorder::Reset() {
    {
        std::unique_lock<std::mutex> lock(mutex_);
        queue_.clear();
        idle_cv_.wait(lock, [this]() {
            return !task_in_flight_;
        });
        CloseTextStreamsLocked();
        calibration_written_ = false;
        metric_intrinsics_written_ = false;
        has_first_timestamp_ = false;
        first_timestamp_ns_ = 0;
        recorded_count_.store(0, std::memory_order_relaxed);
    }
}

void KeyframeRecorder::Shutdown() {
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        enabled_.store(false, std::memory_order_release);
        stop_requested_ = true;
        if (worker_thread_.joinable()) {
            to_join = std::move(worker_thread_);
        }
    }
    cv_.notify_all();
    if (to_join.joinable()) {
        to_join.join();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    CloseTextStreamsLocked();
    queue_.clear();
    task_in_flight_ = false;
}

void KeyframeRecorder::EnsureWorkerStartedLocked() {
    if (!worker_thread_.joinable()) {
        stop_requested_ = false;
        worker_thread_ = std::thread(&KeyframeRecorder::WorkerLoop, this);
    }
}

void KeyframeRecorder::CloseTextStreamsLocked() {
    if (poses_stream_.is_open()) {
        poses_stream_.flush();
        poses_stream_.close();
    }
    if (rgb_list_stream_.is_open()) {
        rgb_list_stream_.flush();
        rgb_list_stream_.close();
    }
    if (rotations_stream_.is_open()) {
        rotations_stream_.flush();
        rotations_stream_.close();
    }
    open_streams_dir_.clear();
}

void KeyframeRecorder::WorkerLoop() {
    for (;;) {
        WriteTask task;
        std::string dir;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this]() {
                return stop_requested_ || !queue_.empty();
            });
            if (queue_.empty() && stop_requested_) {
                break;
            }
            task = std::move(queue_.front());
            queue_.pop_front();
            dir = output_dir_;
            task_in_flight_ = true;
        }

        if (!dir.empty()) {
            if (auto* raw = std::get_if<RawKeyframeWriteTask>(&task)) {
                ProcessRawTask(*raw, dir);
            } else if (auto* metric = std::get_if<MetricDepthWriteTask>(&task)) {
                ProcessMetricDepthTask(*metric, dir);
            }
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            task_in_flight_ = false;
            if (queue_.empty()) {
                idle_cv_.notify_all();
            }
        }
    }
}

void KeyframeRecorder::ProcessRawTask(const RawKeyframeWriteTask& task, const std::string& dir) {
    const fs::path root(dir);
    EnsureDirExists(root / "rgb");
    EnsureDirExists(root / "sparse_points");

    const std::string stem = FormatFrameStem(task.frame_id);
    const std::string rel_rgb_path = "rgb/" + stem + ".png";
    const fs::path abs_rgb_path = root / rel_rgb_path;

    const int w = task.cpu_intrinsics.width;
    const int h = task.cpu_intrinsics.height;
    const int png_ok = stbi_write_png(
        abs_rgb_path.string().c_str(),
        w,
        h,
        3,
        task.rgb_full.data(),
        w * 3);
    if (!png_ok) {
        POCKETSCAN_LOGW(kTag, "Failed to write RGB PNG: %s", abs_rgb_path.string().c_str());
        return;
    }

    // Write sparse_points/frame_XXXX.txt
    {
        const fs::path pts_path = root / "sparse_points" / (stem + ".txt");
        std::ofstream ofs(pts_path);
        if (ofs.is_open()) {
            ofs << std::fixed << std::setprecision(6);
            for (const auto& pt : task.world_pts) {
                ofs << pt.x() << ' ' << pt.y() << ' ' << pt.z() << ' ' << pt.w() << '\n';
            }
        }
    }

    // Optional ARCore raw depth & confidence PNGs
    if (!task.raw_depth_mm.empty() && task.raw_depth_w > 0 && task.raw_depth_h > 0 &&
        task.raw_depth_mm.size() >= static_cast<size_t>(task.raw_depth_w) * static_cast<size_t>(task.raw_depth_h)) {
        EnsureDirExists(root / "raw_depth");
        const fs::path raw_d_path = root / "raw_depth" / (stem + ".png");
        WriteGray16Png(raw_d_path.string(), task.raw_depth_w, task.raw_depth_h, task.raw_depth_mm.data());
    }
    if (!task.raw_depth_conf.empty() && task.raw_depth_w > 0 && task.raw_depth_h > 0 &&
        task.raw_depth_conf.size() >= static_cast<size_t>(task.raw_depth_w) * static_cast<size_t>(task.raw_depth_h)) {
        EnsureDirExists(root / "raw_depth_conf");
        const fs::path raw_c_path = root / "raw_depth_conf" / (stem + ".png");
        stbi_write_png(
            raw_c_path.string().c_str(),
            task.raw_depth_w,
            task.raw_depth_h,
            1,
            task.raw_depth_conf.data(),
            task.raw_depth_w);
    }

    // Write calibration.txt once and append to poses.txt / rgb.txt
    if (!calibration_written_ || open_streams_dir_ != dir) {
        const fs::path calib_path = root / "calibration.txt";
        std::ofstream calib_ofs(calib_path);
        if (calib_ofs.is_open()) {
            calib_ofs << std::fixed << std::setprecision(6)
                      << task.cpu_intrinsics.fx << ' '
                      << task.cpu_intrinsics.fy << ' '
                      << task.cpu_intrinsics.cx << ' '
                      << task.cpu_intrinsics.cy << '\n';
        }
        calibration_written_ = true;
    }

    if (!poses_stream_.is_open() || open_streams_dir_ != dir) {
        if (poses_stream_.is_open()) poses_stream_.close();
        if (rgb_list_stream_.is_open()) rgb_list_stream_.close();
        if (rotations_stream_.is_open()) rotations_stream_.close();
        open_streams_dir_ = dir;
        poses_stream_.open(root / "poses.txt", std::ios::out | std::ios::trunc);
        if (poses_stream_.is_open()) {
            poses_stream_ << "# frame_idx timestamp_sec image_name sharpness T_wc_cv(16 row-major floats)\n";
        }
        rgb_list_stream_.open(root / "rgb.txt", std::ios::out | std::ios::trunc);
        rotations_stream_.open(root / "rotations.txt", std::ios::out | std::ios::trunc);
        if (rotations_stream_.is_open()) {
            rotations_stream_ << "# frame_idx depth_rotation_cw_deg\n";
        }
    }

    if (!has_first_timestamp_) {
        first_timestamp_ns_ = task.timestamp_ns;
        has_first_timestamp_ = true;
    }
    const double timestamp_sec =
        static_cast<double>(task.timestamp_ns - first_timestamp_ns_) * 1e-9;

    if (poses_stream_.is_open()) {
        poses_stream_ << task.frame_id << ' '
                      << std::fixed << std::setprecision(6) << timestamp_sec << ' '
                      << rel_rgb_path << ' '
                      << 0.0f;
        poses_stream_ << std::setprecision(8);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                poses_stream_ << ' ' << task.T_wc(r, c);
            }
        }
        poses_stream_ << '\n';
    }
    if (rgb_list_stream_.is_open()) {
        rgb_list_stream_ << std::fixed << std::setprecision(6)
                         << timestamp_sec << ' ' << rel_rgb_path << '\n';
    }
    if (rotations_stream_.is_open()) {
        rotations_stream_ << task.frame_id << ' ' << task.depth_rotation_cw_deg << '\n';
    }

    recorded_count_.fetch_add(1, std::memory_order_relaxed);
}

void KeyframeRecorder::ProcessMetricDepthTask(
    const MetricDepthWriteTask& task,
    const std::string& dir) {
    const fs::path root(dir);
    EnsureDirExists(root / "metric_depth");

    const int w = task.depth_intrinsics.width;
    const int h = task.depth_intrinsics.height;
    const size_t expected = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (w <= 0 || h <= 0 || task.metric_depth_m.size() < expected) {
        return;
    }

    if (!metric_intrinsics_written_) {
        std::ofstream ofs(root / "metric_depth_intrinsics.txt");
        if (ofs.is_open()) {
            ofs << std::fixed << std::setprecision(6)
                << task.depth_intrinsics.fx << ' '
                << task.depth_intrinsics.fy << ' '
                << task.depth_intrinsics.cx << ' '
                << task.depth_intrinsics.cy << ' '
                << w << ' ' << h << '\n';
        }
        metric_intrinsics_written_ = true;
    }

    std::vector<uint16_t> depth_mm(expected, 0);
    for (size_t i = 0; i < expected; ++i) {
        const float z_m = task.metric_depth_m[i];
        if (std::isfinite(z_m) && z_m > 0.0f) {
            const float mm = z_m * 1000.0f;
            depth_mm[i] = static_cast<uint16_t>(std::clamp(std::lround(mm), 0L, 65535L));
        }
    }

    const std::string stem = FormatFrameStem(task.frame_id);
    const fs::path path = root / "metric_depth" / (stem + ".png");
    if (!WriteGray16Png(path.string(), w, h, depth_mm.data())) {
        POCKETSCAN_LOGW(kTag, "Failed to write metric depth PNG: %s", path.string().c_str());
    }
}

}  // namespace pocketscan

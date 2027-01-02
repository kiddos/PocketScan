#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "keyframe_recorder.h"
#include "pocketscan_log.h"
#include "pose_graph.h"

namespace fs = std::filesystem;

namespace {

std::vector<uint8_t> ReadAllBytes(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    return std::vector<uint8_t>(
        std::istreambuf_iterator<char>(ifs),
        std::istreambuf_iterator<char>());
}

std::string ReadAllText(const fs::path& path) {
    std::ifstream ifs(path);
    return std::string(
        std::istreambuf_iterator<char>(ifs),
        std::istreambuf_iterator<char>());
}

bool HasPngSignature(const std::vector<uint8_t>& bytes) {
    static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (bytes.size() < 33) {
        return false;
    }
    for (size_t i = 0; i < 8; ++i) {
        if (bytes[i] != kSig[i]) {
            return false;
        }
    }
    return true;
}

uint32_t ReadBe32(const std::vector<uint8_t>& b, size_t off) {
    return (static_cast<uint32_t>(b[off]) << 24u) |
           (static_cast<uint32_t>(b[off + 1]) << 16u) |
           (static_cast<uint32_t>(b[off + 2]) << 8u) |
           static_cast<uint32_t>(b[off + 3]);
}

}  // namespace

TEST(KeyframeRecorderTest, LogFileSinkTeesMessages) {
    const fs::path tmp_dir = fs::temp_directory_path() / "pocketscan_log_sink_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const fs::path log_file = tmp_dir / "native.log";
    ASSERT_TRUE(pocketscan::log::SetLogFilePath(log_file.string()));
    POCKETSCAN_LOGI("TestTag", "info message %d", 42);
    POCKETSCAN_LOGW("TestTag", "warn message");
    POCKETSCAN_LOGE("TestTag", "error message");
    pocketscan::log::CloseLogFile();

    const std::string content = ReadAllText(log_file);
    EXPECT_NE(content.find("[I][TestTag] info message 42"), std::string::npos);
    EXPECT_NE(content.find("[W][TestTag] warn message"), std::string::npos);
    EXPECT_NE(content.find("[E][TestTag] error message"), std::string::npos);

    fs::remove_all(tmp_dir, ec);
}

TEST(KeyframeRecorderTest, WritesRawAndMetricKeyframesAndOptimizedPoses) {
    const fs::path tmp_dir = fs::temp_directory_path() / "pocketscan_kf_recorder_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);

    pocketscan::KeyframeRecorder recorder;
    recorder.Configure(true, tmp_dir.string());

    pocketscan::KeyframePacket pkt;
    pkt.frame_id = 1;
    pkt.timestamp_ns = 1'000'000'000LL;
    pkt.T_wc = Eigen::Matrix4f::Identity();
    pkt.T_wc(0, 3) = 0.25f;
    pkt.cpu_intrinsics = {500.0f, 500.0f, 8.0f, 6.0f, 16, 12};
    pkt.rgb_full.assign(16 * 12 * 3, 120);
    pkt.world_pts.emplace_back(0.1f, 0.2f, 1.5f, 0.9f);
    pkt.raw_depth_w = 4;
    pkt.raw_depth_h = 3;
    pkt.raw_depth_mm.assign(12, 1500);
    pkt.raw_depth_conf.assign(12, 200);

    recorder.EnqueueRawKeyframe(pkt);

    pocketscan::Intrinsics depth_k = {250.0f, 250.0f, 4.0f, 3.0f, 8, 6};
    std::vector<float> metric_depth(48, 1.25f);
    metric_depth[0] = 0.0f;
    metric_depth[1] = -1.0f;
    recorder.EnqueueMetricDepth(pkt.frame_id, depth_k, metric_depth);

    pocketscan::PoseGraph pg;
    pocketscan::MetricKeyframe mkf;
    mkf.frame_id = pkt.frame_id;
    mkf.timestamp_ns = pkt.timestamp_ns;
    mkf.T_wc = pkt.T_wc;
    mkf.depth_intrinsics = depth_k;
    mkf.metric_depth_m = metric_depth;
    pg.AddMetricKeyframe(mkf, pkt.world_pts, 1.02f, 0.01f);

    recorder.WriteOptimizedPoses(pg);
    recorder.Shutdown();

    EXPECT_EQ(recorder.GetRecordedKeyframeCount(), 1);
    EXPECT_TRUE(fs::exists(tmp_dir / "calibration.txt"));
    EXPECT_TRUE(fs::exists(tmp_dir / "poses.txt"));
    EXPECT_TRUE(fs::exists(tmp_dir / "rgb.txt"));
    EXPECT_TRUE(fs::exists(tmp_dir / "sparse_points" / "frame_0001.txt"));
    EXPECT_TRUE(fs::exists(tmp_dir / "metric_depth_intrinsics.txt"));
    EXPECT_TRUE(fs::exists(tmp_dir / "optimized_poses.txt"));
    EXPECT_FALSE(fs::exists(tmp_dir / "roi_box.txt"));

    const auto rgb_bytes = ReadAllBytes(tmp_dir / "rgb" / "frame_0001.png");
    EXPECT_TRUE(HasPngSignature(rgb_bytes));
    EXPECT_EQ(ReadBe32(rgb_bytes, 16), 16u);
    EXPECT_EQ(ReadBe32(rgb_bytes, 20), 12u);
    EXPECT_EQ(rgb_bytes[24], 8u);  // 8-bit
    EXPECT_EQ(rgb_bytes[25], 2u);  // RGB

    const auto depth_bytes = ReadAllBytes(tmp_dir / "metric_depth" / "frame_0001.png");
    EXPECT_TRUE(HasPngSignature(depth_bytes));
    EXPECT_EQ(ReadBe32(depth_bytes, 16), 8u);
    EXPECT_EQ(ReadBe32(depth_bytes, 20), 6u);
    EXPECT_EQ(depth_bytes[24], 16u);  // 16-bit grayscale
    EXPECT_EQ(depth_bytes[25], 0u);

    const auto raw_d_bytes = ReadAllBytes(tmp_dir / "raw_depth" / "frame_0001.png");
    EXPECT_TRUE(HasPngSignature(raw_d_bytes));
    EXPECT_EQ(raw_d_bytes[24], 16u);

    const auto raw_c_bytes = ReadAllBytes(tmp_dir / "raw_depth_conf" / "frame_0001.png");
    EXPECT_TRUE(HasPngSignature(raw_c_bytes));
    EXPECT_EQ(raw_c_bytes[24], 8u);

    const std::string poses = ReadAllText(tmp_dir / "poses.txt");
    EXPECT_NE(poses.find("rgb/frame_0001.png"), std::string::npos);

    const std::string opt_poses = ReadAllText(tmp_dir / "optimized_poses.txt");
    EXPECT_NE(opt_poses.find("\n1 1.0"), std::string::npos);
    EXPECT_NE(opt_poses.find("0.25000000"), std::string::npos);

    fs::remove_all(tmp_dir, ec);
}

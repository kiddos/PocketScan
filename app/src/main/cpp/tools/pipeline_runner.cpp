#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "arcore_tracker.h"
#include "depth_estimator.h"
#include "image_preprocess_neon.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "metric_depth_aligner.h"
#include "pose_graph_optimizer.h"
#include "reconstruction_pipeline.h"
#include "tsdf_volume_manager.h"

namespace fs = std::filesystem;
using namespace pocketscan;

namespace {

constexpr float kPiF = 3.14159265358979323846f;

struct PoseEntry {
    int orig_idx = 0;
    double timestamp_sec = 0.0;
    std::string rel_image_path;
    float sharpness = 0.0f;
    Eigen::Matrix4f T_wc_cv = Eigen::Matrix4f::Identity();
};

bool LoadCalibration(const fs::path& calib_path, Intrinsics& out_K) {
    std::ifstream ifs(calib_path);
    if (!ifs.is_open()) return false;
    return static_cast<bool>(ifs >> out_K.fx >> out_K.fy >> out_K.cx >> out_K.cy);
}

bool LoadRoiBox(const fs::path& roi_path, Eigen::AlignedBox3f& out_roi) {
    std::ifstream ifs(roi_path);
    if (!ifs.is_open()) return false;
    float x0, y0, z0, x1, y1, z1;
    if (!(ifs >> x0 >> y0 >> z0 >> x1 >> y1 >> z1)) return false;
    out_roi = Eigen::AlignedBox3f(
        Eigen::Vector3f(std::min(x0, x1), std::min(y0, y1), std::min(z0, z1)),
        Eigen::Vector3f(std::max(x0, x1), std::max(y0, y1), std::max(z0, z1)));
    return true;
}

std::vector<PoseEntry> LoadPoses(const fs::path& poses_path) {
    std::vector<PoseEntry> entries;
    std::ifstream ifs(poses_path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        PoseEntry e;
        if (!(iss >> e.orig_idx >> e.timestamp_sec >> e.rel_image_path >> e.sharpness)) {
            continue;
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                iss >> e.T_wc_cv(r, c);
            }
        }
        entries.push_back(e);
    }
    return entries;
}

std::vector<Eigen::Vector4f> LoadSparsePoints(const fs::path& txt_path) {
    std::vector<Eigen::Vector4f> pts;
    std::ifstream ifs(txt_path);
    float x, y, z, w;
    while (ifs >> x >> y >> z >> w) {
        pts.emplace_back(x, y, z, w);
    }
    return pts;
}

bool DecodePngRgb(const fs::path& path, int& out_w, int& out_h, std::vector<uint8_t>& out_rgb) {
    int w = 0, h = 0, ch = 0;
    stbi_uc* data = stbi_load(path.string().c_str(), &w, &h, &ch, STBI_rgb);
    if (!data || w <= 0 || h <= 0) {
        if (data) stbi_image_free(data);
        return false;
    }
    out_w = w;
    out_h = h;
    out_rgb.assign(data, data + static_cast<size_t>(w) * h * 3u);
    stbi_image_free(data);
    return true;
}

struct MockYuv {
    int w = 0, h = 0;
    std::vector<uint8_t> y, u, v;
};

MockYuv RgbToI420(const std::vector<uint8_t>& rgb, int w, int h) {
    MockYuv yuv;
    yuv.w = w;
    yuv.h = h;
    yuv.y.resize(static_cast<size_t>(w) * h);
    const int uv_w = (w + 1) / 2;
    const int uv_h = (h + 1) / 2;
    yuv.u.resize(static_cast<size_t>(uv_w) * uv_h, 128);
    yuv.v.resize(static_cast<size_t>(uv_w) * uv_h, 128);

    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            const uint8_t* p = rgb.data() + static_cast<size_t>(r * w + c) * 3u;
            const int yv = std::clamp(
                static_cast<int>(std::lround(0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2])), 0, 255);
            yuv.y[static_cast<size_t>(r * w + c)] = static_cast<uint8_t>(yv);
        }
    }
    for (int ur = 0; ur < uv_h; ++ur) {
        for (int uc = 0; uc < uv_w; ++uc) {
            int su = 0, sv = 0, cnt = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int r = std::min(ur * 2 + dy, h - 1);
                    const int c = std::min(uc * 2 + dx, w - 1);
                    const uint8_t* p = rgb.data() + static_cast<size_t>(r * w + c) * 3u;
                    const float yf = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                    su += std::clamp(static_cast<int>(std::lround((p[2] - yf) * (64.0f / 113.0f) + 128.0f)), 0, 255);
                    sv += std::clamp(static_cast<int>(std::lround((p[0] - yf) * (64.0f / 90.0f) + 128.0f)), 0, 255);
                    ++cnt;
                }
            }
            yuv.u[static_cast<size_t>(ur * uv_w + uc)] = static_cast<uint8_t>((su + cnt / 2) / cnt);
            yuv.v[static_cast<size_t>(ur * uv_w + uc)] = static_cast<uint8_t>((sv + cnt / 2) / cnt);
        }
    }
    return yuv;
}

void UnletterboxDisparity(
    const float* src, int src_w, int src_h,
    float roi_x, float roi_y, float roi_w, float roi_h,
    float* dst, int dst_w, int dst_h) {
    const float scale_x = roi_w / static_cast<float>(dst_w);
    const float scale_y = roi_h / static_cast<float>(dst_h);
    for (int dy = 0; dy < dst_h; ++dy) {
        const float fy = std::clamp(
            roi_y + (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f,
            0.0f, static_cast<float>(src_h - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = fy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;
        for (int dx = 0; dx < dst_w; ++dx) {
            const float fx = std::clamp(
                roi_x + (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f,
                0.0f, static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = fx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;
            const float p00 = src[y0 * src_w + x0];
            const float p01 = src[y0 * src_w + x1];
            const float p10 = src[y1 * src_w + x0];
            const float p11 = src[y1 * src_w + x1];
            dst[dy * dst_w + dx] = wy0 * (wx0 * p00 + wx1 * p01) + wy1 * (wx0 * p10 + wx1 * p11);
        }
    }
}

bool WriteFloatBin(const fs::path& path, const std::vector<float>& data) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    return ofs.good();
}

bool ReadFloatBin(const fs::path& path, std::vector<float>& data, size_t expected_count) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    data.resize(expected_count);
    ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(expected_count * sizeof(float)));
    return ifs.good();
}

struct DepthEvalMetrics {
    int n_eval = 0;
    float mae_mm = 0.0f;
    float rmse_mm = 0.0f;
    float med_abs_err_mm = 0.0f;
    float valid_frac = 0.0f;
};

DepthEvalMetrics EvaluateDepthAgainstPoints(
    const float* depth_m, int w, int h, const Intrinsics& K,
    const Eigen::Matrix4f& T_wc, const std::vector<Eigen::Vector4f>& eval_pts,
    float max_eval_depth = 2.50f) {
    DepthEvalMetrics m;
    const Eigen::Matrix3f R_cw = T_wc.block<3, 3>(0, 0).transpose();
    const Eigen::Vector3f t_cw = -R_cw * T_wc.block<3, 1>(0, 3);

    int total_proj = 0;
    std::vector<float> abs_errs;
    double sum_sq = 0.0;
    double sum_abs = 0.0;
    for (const auto& pt : eval_pts) {
        const Eigen::Vector3f pc = R_cw * pt.head<3>() + t_cw;
        if (pc.z() < 0.10f || pc.z() > max_eval_depth) continue;
        const float u = K.fx * pc.x() / pc.z() + K.cx;
        const float v = K.fy * pc.y() / pc.z() + K.cy;
        if (u < 1.0f || u >= w - 2.0f || v < 1.0f || v >= h - 2.0f) continue;
        ++total_proj;
        const int ui = static_cast<int>(std::lround(u));
        const int vi = static_cast<int>(std::lround(v));
        const float z_est = depth_m[vi * w + ui];
        if (z_est <= 0.05f || !std::isfinite(z_est)) continue;
        const float err_mm = std::abs(z_est - pc.z()) * 1000.0f;
        abs_errs.push_back(err_mm);
        sum_abs += err_mm;
        sum_sq += static_cast<double>(err_mm) * err_mm;
    }
    if (!abs_errs.empty()) {
        std::sort(abs_errs.begin(), abs_errs.end());
        m.n_eval = static_cast<int>(abs_errs.size());
        m.mae_mm = static_cast<float>(sum_abs / abs_errs.size());
        m.rmse_mm = static_cast<float>(std::sqrt(sum_sq / abs_errs.size()));
        m.med_abs_err_mm = abs_errs[abs_errs.size() / 2];
    }
    m.valid_frac = (total_proj > 0) ? (static_cast<float>(abs_errs.size()) / total_proj) : 0.0f;
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "dump";
    std::string data_dir = "data/table2";
    std::string cache_dir = "build-host/pipeline_cache/table2_da2_336";
    std::string out_dir = "test-result/pipeline_eval/table2/da2_336";
    std::string model_path = "app/src/main/assets/models/depth_anything_v2_small_336_fp16.tflite";
    int model_dim = 0;
    int target_w = 0;
    int target_h = 0;
    float target_scale = 1.0f;
    float voxel_size = 0.004f;
    float sdf_trunc = 0.016f;
    float max_depth_override = -1.0f;
    int roi_clipping = 1;
    int respect_cache_cap = 1;
    int enable_tilt = 1;
    float tilt_lambda = MetricDepthAligner::kTiltRidgeLambda;
    float silhouette_grad = MetricDepthAligner::kMaxSilhouetteGradientMetersPerPx;
    float max_rel_diff = TsdfVolumeManager::kDefaultMaxRelativeDepthDiff;
    int ba_enabled = 1;
    float min_trans_delta = ArCoreTracker::kMinTranslationDeltaMeters;
    float min_rot_deg = 10.0f;

    bool has_cli_roi = false;
    Eigen::AlignedBox3f cli_roi(
        Eigen::Vector3f(-1.5f, -0.5f, -1.5f),
        Eigen::Vector3f(1.5f, 1.5f, 1.5f));

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : "";
        };
        if (arg == "--mode") mode = next_val();
        else if (arg == "--data-dir") data_dir = next_val();
        else if (arg == "--cache-dir") cache_dir = next_val();
        else if (arg == "--out-dir") out_dir = next_val();
        else if (arg == "--model-path") model_path = next_val();
        else if (arg == "--model-dim") model_dim = std::stoi(next_val());
        else if (arg == "--target-w") target_w = std::stoi(next_val());
        else if (arg == "--target-h") target_h = std::stoi(next_val());
        else if (arg == "--target-scale") target_scale = std::stof(next_val());
        else if (arg == "--voxel") voxel_size = std::stof(next_val());
        else if (arg == "--trunc") sdf_trunc = std::stof(next_val());
        else if (arg == "--max-depth") max_depth_override = std::stof(next_val());
        else if (arg == "--roi-clipping") roi_clipping = std::stoi(next_val());
        else if (arg == "--respect-cache-cap") respect_cache_cap = std::stoi(next_val());
        else if (arg == "--enable-tilt") enable_tilt = std::stoi(next_val());
        else if (arg == "--tilt-lambda") tilt_lambda = std::stof(next_val());
        else if (arg == "--silhouette-grad") silhouette_grad = std::stof(next_val());
        else if (arg == "--max-rel-diff") max_rel_diff = std::stof(next_val());
        else if (arg == "--ba-enabled") ba_enabled = std::stoi(next_val());
        else if (arg == "--min-trans-delta") min_trans_delta = std::stof(next_val());
        else if (arg == "--min-rot-deg") min_rot_deg = std::stof(next_val());
        else if (arg == "--roi" && i + 6 < argc) {
            float x0 = std::stof(next_val());
            float y0 = std::stof(next_val());
            float z0 = std::stof(next_val());
            float x1 = std::stof(next_val());
            float y1 = std::stof(next_val());
            float z1 = std::stof(next_val());
            cli_roi = Eigen::AlignedBox3f(
                Eigen::Vector3f(std::min(x0, x1), std::min(y0, y1), std::min(z0, z1)),
                Eigen::Vector3f(std::max(x0, x1), std::max(y0, y1), std::max(z0, z1)));
            has_cli_roi = true;
        }
    }

    DepthEstimator depth_estimator;
    if (!depth_estimator.InitializeFromFile(model_path)) {
        std::cerr << "Failed to initialize DepthEstimator on " << model_path << "\n";
        return 1;
    }
    if (model_dim <= 0) {
        model_dim = depth_estimator.GetInputWidth();
    }
    const bool has_builtin_norm = depth_estimator.HasBuiltinImageNetNormalization();

    fs::create_directories(cache_dir);
    fs::create_directories(out_dir);

    Intrinsics full_K{};
    if (!LoadCalibration(fs::path(data_dir) / "calibration.txt", full_K)) {
        std::cerr << "Failed to load calibration.txt\n";
        return 1;
    }
    Eigen::AlignedBox3f roi_box = cli_roi;
    if (!has_cli_roi) {
        if (!LoadRoiBox(fs::path(data_dir) / "roi_box.txt", roi_box)) {
            std::cerr << "Warning: roi_box.txt not found, disabling ROI clipping\n";
            roi_clipping = 0;
        }
    }

    const auto poses = LoadPoses(fs::path(data_dir) / "poses.txt");
    if (poses.empty()) {
        std::cerr << "No poses loaded!\n";
        return 1;
    }

    {
        int w0 = 0, h0 = 0;
        std::vector<uint8_t> tmp;
        if (!DecodePngRgb(fs::path(data_dir) / poses[0].rel_image_path, w0, h0, tmp)) {
            std::cerr << "Failed to decode first frame\n";
            return 1;
        }
        if (target_w <= 0 || target_h <= 0) {
            depth_estimator.ComputeAspectPreservingOutputSize(w0, h0, target_w, target_h);
            if (target_scale > 1.0f) {
                int sw = static_cast<int>(std::lround(target_w * target_scale));
                int sh = static_cast<int>(std::lround(target_h * target_scale));
                target_w = (sw / 2) * 2;
                target_h = (sh / 2) * 2;
            }
        }
    }

    std::cout << "Loaded " << poses.size() << " poses. Mode=" << mode
              << " model=" << model_path
              << " builtin_norm=" << (has_builtin_norm ? 1 : 0)
              << " model_dim=" << model_dim << " target=" << target_w << "x" << target_h
              << " voxel=" << voxel_size << " trunc=" << sdf_trunc
              << " roi_clip=" << roi_clipping
              << " ROI=[" << roi_box.min().transpose() << "]..[" << roi_box.max().transpose() << "]\n";

    ArCoreTracker tracker;
    KeyframeGatekeeperConfig gk_cfg = tracker.GetGatekeeperConfig();
    gk_cfg.min_translation_delta_m = min_trans_delta;
    gk_cfg.min_rotation_delta_rad = min_rot_deg * kPiF / 180.0f;
    tracker.SetGatekeeperConfig(gk_cfg);

    LockFreeRingBuffer<KeyframePacket, 4> cap_queue;
    std::vector<KeyframePacket> accepted_packets;
    std::vector<std::vector<Eigen::Vector4f>> heldout_eval_pts;
    std::vector<PoseEntry> accepted_meta;

    for (size_t i = 0; i < poses.size(); ++i) {
        const auto& pe = poses[i];
        int w = 0, h = 0;
        std::vector<uint8_t> rgb;
        if (!DecodePngRgb(fs::path(data_dir) / pe.rel_image_path, w, h, rgb)) {
            std::cerr << "Failed to decode " << pe.rel_image_path << "\n";
            return 1;
        }
        full_K.width = w;
        full_K.height = h;
        MockYuv yuv = RgbToI420(rgb, w, h);

        const std::string stem = fs::path(pe.rel_image_path).stem().string();
        const auto all_vis = LoadSparsePoints(fs::path(data_dir) / "sparse_points" / (stem + ".txt"));
        std::vector<Eigen::Vector4f> align_pts;
        std::vector<Eigen::Vector4f> eval_pts;
        for (size_t pi = 0; pi < all_vis.size(); ++pi) {
            if (pi % 10 < 3) eval_pts.push_back(all_vis[pi]);
            else align_pts.push_back(all_vis[pi]);
        }
        if (align_pts.size() > 150) {
            std::vector<Eigen::Vector4f> sub;
            sub.reserve(150);
            const double step = static_cast<double>(align_pts.size()) / 150.0;
            for (int k = 0; k < 150; ++k) {
                sub.push_back(align_pts[static_cast<size_t>(k * step)]);
            }
            align_pts = std::move(sub);
        }

        MockArFrameInput mock;
        mock.frame_id = static_cast<uint64_t>(pe.orig_idx);
        mock.timestamp_ns = static_cast<int64_t>(std::llround(pe.timestamp_sec * 1e9));
        mock.tracking_state = AR_TRACKING_STATE_TRACKING;
        mock.T_wc_gl = ArCoreTracker::ConvertGlPoseToCvPose(pe.T_wc_cv);
        mock.cpu_intrinsics = full_K;
        mock.y_ptr = yuv.y.data();
        mock.u_ptr = yuv.u.data();
        mock.v_ptr = yuv.v.data();
        mock.y_row_stride = w;
        mock.uv_row_stride = (w + 1) / 2;
        mock.uv_pixel_stride = 1;
        mock.world_pts = std::move(align_pts);

        KeyframePacket captured;
        if (tracker.ProcessMockFrame(mock, cap_queue, &captured)) {
            KeyframePacket popped;
            cap_queue.TryPop(popped);
            accepted_packets.push_back(std::move(captured));
            heldout_eval_pts.push_back(std::move(eval_pts));
            accepted_meta.push_back(pe);
        }
    }

    std::cout << "ArCoreTracker accepted " << accepted_packets.size() << " / " << poses.size() << " keyframes.\n";

    if (mode == "dump") {
        std::ofstream manifest(fs::path(cache_dir) / "manifest.txt");
        std::vector<float> input_nhwc(static_cast<size_t>(model_dim) * model_dim * 3u);
        for (size_t k = 0; k < accepted_packets.size(); ++k) {
            const auto& pkt = accepted_packets[k];
            float ax = 0, ay = 0, aw = static_cast<float>(model_dim), ah = static_cast<float>(model_dim);
            ResizeRgbLetterboxFloatNeon(
                pkt.rgb_full.data(),
                pkt.cpu_intrinsics.width,
                pkt.cpu_intrinsics.height,
                model_dim,
                model_dim,
                /*apply_imagenet_norm=*/!has_builtin_norm,
                input_nhwc.data(),
                &ax, &ay, &aw, &ah);
            char fname[64];
            std::snprintf(fname, sizeof(fname), "kf_%04zu_in.bin", k);
            WriteFloatBin(fs::path(cache_dir) / fname, input_nhwc);
            manifest << k << " " << pkt.frame_id << " " << accepted_meta[k].rel_image_path
                     << " " << ax << " " << ay << " " << aw << " " << ah << "\n";
        }
        std::cout << "Dumped " << accepted_packets.size() << " preprocessed input tensors to " << cache_dir << "\n";
        return 0;
    }

    struct ManifestRow {
        size_t k;
        uint64_t frame_id;
        std::string rel_path;
        float ax, ay, aw, ah;
    };
    std::vector<ManifestRow> rows;
    {
        std::ifstream ifs(fs::path(cache_dir) / "manifest.txt");
        ManifestRow r;
        while (ifs >> r.k >> r.frame_id >> r.rel_path >> r.ax >> r.ay >> r.aw >> r.ah) {
            rows.push_back(r);
        }
    }
    if (rows.size() != accepted_packets.size()) {
        std::cerr << "Manifest mismatch: " << rows.size() << " vs " << accepted_packets.size() << "\n";
        return 1;
    }

    MetricDepthAligner aligner;
    MetricDepthAlignerConfig align_cfg = aligner.GetConfig();
    align_cfg.enable_planar_tilt = (enable_tilt != 0);
    align_cfg.tilt_ridge_lambda = tilt_lambda;
    align_cfg.max_silhouette_gradient_m_per_px = silhouette_grad;
    aligner.SetConfig(align_cfg);

    PoseGraphOptimizer pose_graph;
    BaConfig ba_cfg = pose_graph.GetBaConfig();
    ba_cfg.enabled = (ba_enabled != 0);
    pose_graph.SetBaConfig(ba_cfg);

    TsdfVolumeManager tsdf(voxel_size, sdf_trunc, 16, 4);
    tsdf.SetRoiBoundingBox(roi_box);
    tsdf.SetRoiClippingEnabled(roi_clipping != 0);
    tsdf.SetMaxRelativeDepthDiff(max_rel_diff);

    const float roi_diag = roi_box.sizes().norm();
    const float max_valid_depth = (max_depth_override > 0.0f)
        ? max_depth_override
        : ((roi_diag > 2.60f)
            ? std::clamp(roi_diag * 0.80f, 2.50f, 4.50f)
            : TsdfVolumeManager::kMaxIntegrationDepthM);
    aligner.SetMaxDepthRangeM(max_valid_depth, max_valid_depth + 0.60f);
    tsdf.SetMaxIntegrationDepthM(max_valid_depth);
    if (max_valid_depth > 2.50f || roi_diag > 2.60f) {
        pose_graph.SetMaxLoopTranslationM(
            std::clamp(std::max(roi_diag * 0.18f, max_valid_depth * 0.20f),
                       PoseGraphOptimizer::kDefaultMaxLoopTranslationM, 0.90f));
    }

    std::ofstream csv(fs::path(out_dir) / "keyframe_metrics.csv");
    csv << "kf_idx,frame_id,image,sharpness,world_pts,corrs,align_valid,scale,shift,"
        << "raw_valid_pct,eval_mae_mm,eval_rmse_mm,eval_med_mm,eval_cov,"
        << "roi_accepted,consist_rejected,consist_rej_pct,alloc_blocks\n";

    std::vector<MetricKeyframe> cached_kfs;
    size_t uncached_kfs = 0;
    const size_t total_px = static_cast<size_t>(target_w) * target_h;

    for (size_t k = 0; k < accepted_packets.size(); ++k) {
        const auto& pkt = accepted_packets[k];
        const auto& r = rows[k];

        char out_fname[64];
        std::snprintf(out_fname, sizeof(out_fname), "kf_%04zu_out.bin", k);
        std::vector<float> raw_model_out;
        if (!ReadFloatBin(fs::path(cache_dir) / out_fname, raw_model_out, static_cast<size_t>(model_dim) * model_dim)) {
            std::cerr << "Missing TFLite output " << out_fname << "\n";
            return 1;
        }
        for (float& d : raw_model_out) {
            if (!std::isfinite(d) || d < 0.0f) d = 0.0f;
        }

        std::vector<float> pred_disparity(total_px, 0.0f);
        UnletterboxDisparity(
            raw_model_out.data(), model_dim, model_dim,
            r.ax, r.ay, r.aw, r.ah,
            pred_disparity.data(), target_w, target_h);

        std::vector<uint8_t> resized_rgb(total_px * 3u, 0);
        ResizeRgbBilinear(
            pkt.rgb_full.data(), pkt.cpu_intrinsics.width, pkt.cpu_intrinsics.height,
            target_w, target_h, resized_rgb.data());

        MetricKeyframe mkf;
        const ScaleShiftResult align_res = aligner.AlignKeyframePacket(
            pkt, pred_disparity.data(), resized_rgb.data(), target_w, target_h, mkf);

        size_t valid_px = 0;
        for (float z : mkf.metric_depth_m) {
            if (z > 0.05f && std::isfinite(z)) ++valid_px;
        }
        const float raw_valid_pct = 100.0f * static_cast<float>(valid_px) / static_cast<float>(total_px);

        DepthEvalMetrics eval_m{};
        if (align_res.valid) {
            eval_m = EvaluateDepthAgainstPoints(
                mkf.metric_depth_m.data(), target_w, target_h,
                mkf.depth_intrinsics, accepted_meta[k].T_wc_cv, heldout_eval_pts[k], max_valid_depth);

            pose_graph.AddMetricKeyframe(
                mkf, pkt.world_pts, align_res.scale, align_res.shift, align_res.arcore_correspondences);
            tsdf.IntegrateKeyframe(mkf);
            if (!respect_cache_cap || cached_kfs.size() < ReconstructionPipeline::kMaxCachedKeyframesForReintegration) {
                cached_kfs.push_back(mkf);
            } else {
                ++uncached_kfs;
            }

            const int integrated_count = tsdf.GetIntegratedKeyframeCount();
            if (ba_cfg.enabled &&
                ba_cfg.sliding_window_interval > 0 &&
                integrated_count >= ba_cfg.sliding_window_interval &&
                (integrated_count % ba_cfg.sliding_window_interval == 0)) {
                const PoseGraphOptimizationResult sw_opt =
                    pose_graph.OptimizeSlidingWindow(
                        static_cast<size_t>(std::max(4, ba_cfg.sliding_window_size)), 8);
                if (sw_opt.converged) {
                    Eigen::Matrix4f latest_T_wc = Eigen::Matrix4f::Identity();
                    float latest_a = 1.0f, latest_b = 0.0f;
                    if (pose_graph.GetLatestNodeState(latest_T_wc, latest_a, latest_b)) {
                        aligner.UpdateReferenceKeyframePose(latest_T_wc, latest_a, latest_b);
                    }
                }
            }
        }

        const size_t roi_acc = align_res.valid ? tsdf.GetLastRoiAcceptedPixels() : 0;
        const size_t cons_rej = align_res.valid ? tsdf.GetLastConsistencyRejectedPixels() : 0;
        const float cons_rej_pct = (roi_acc + cons_rej > 0)
            ? (100.0f * static_cast<float>(cons_rej) / static_cast<float>(roi_acc + cons_rej))
            : 0.0f;

        if (k == 0 || k == accepted_packets.size() / 4 || k == accepted_packets.size() / 2 ||
            k == (3 * accepted_packets.size()) / 4 || k + 1 == accepted_packets.size()) {
            char dfname[128];
            std::snprintf(dfname, sizeof(dfname), "debug_kf_%04zu_disp_%dx%d.bin", k, target_w, target_h);
            WriteFloatBin(fs::path(out_dir) / dfname, pred_disparity);
            std::snprintf(dfname, sizeof(dfname), "debug_kf_%04zu_depth_%dx%d.bin", k, target_w, target_h);
            WriteFloatBin(fs::path(out_dir) / dfname, mkf.metric_depth_m);
            std::snprintf(dfname, sizeof(dfname), "debug_kf_%04zu_rgb.png", k);
            stbi_write_png((fs::path(out_dir) / dfname).string().c_str(), target_w, target_h, 3, resized_rgb.data(), target_w * 3);
        }

        csv << k << "," << pkt.frame_id << "," << accepted_meta[k].rel_image_path << ","
            << std::fixed << std::setprecision(2) << accepted_meta[k].sharpness << ","
            << pkt.world_pts.size() << "," << align_res.num_correspondences << ","
            << (align_res.valid ? 1 : 0) << ","
            << std::setprecision(6) << align_res.scale << "," << align_res.shift << ","
            << std::setprecision(2) << raw_valid_pct << ","
            << eval_m.mae_mm << "," << eval_m.rmse_mm << "," << eval_m.med_abs_err_mm << ","
            << std::setprecision(3) << eval_m.valid_frac << ","
            << roi_acc << "," << cons_rej << "," << std::setprecision(2) << cons_rej_pct << ","
            << tsdf.GetAllocatedBlockCount() << "\n";
    }

    std::cout << "Integrated " << tsdf.GetIntegratedKeyframeCount() << " keyframes. "
              << "PoseGraph nodes=" << pose_graph.GetNodeCount()
              << " edges=" << pose_graph.GetEdgeCount()
              << " loops=" << pose_graph.GetLoopClosureCount()
              << " refined_edges=" << (pose_graph.HasRefinedEdges() ? 1 : 0)
              << " cached=" << cached_kfs.size() << " uncached=" << uncached_kfs << "\n";

    if (ba_cfg.enabled && ba_cfg.enable_global_ba && pose_graph.GetNodeCount() >= 2) {
        const auto opt = pose_graph.OptimizePoseGraph(ba_cfg.global_iterations);
        std::cout << "PoseGraph opt: converged=" << opt.converged
                  << " loops=" << opt.num_loop_closures
                  << " max_corr=" << (opt.max_pose_correction_m * 1000.0f) << " mm"
                  << " max_scale_corr=" << opt.max_scale_correction_pct << "%\n";
        if (uncached_kfs == 0 && opt.converged &&
            (opt.max_pose_correction_m > 0.002f || opt.max_scale_correction_pct > 1.0f) &&
            !cached_kfs.empty()) {
            pose_graph.ApplyOptimizedPosesToKeyframes(cached_kfs);
            tsdf.Reset();
            for (const auto& kf : cached_kfs) {
                tsdf.IntegrateKeyframe(kf);
            }
            std::cout << "Re-integrated " << cached_kfs.size() << " keyframes with optimized poses.\n";
        } else if (uncached_kfs > 0) {
            std::cout << "Skipped re-integration because uncached_kfs=" << uncached_kfs << " (> 0)\n";
        }
    }

    auto raw_mesh = tsdf.ExtractTriangleMesh();
    if (raw_mesh) {
        auto [cids, ccnts, careas] = raw_mesh->ClusterConnectedTriangles();
        std::cout << "Raw mesh: verts=" << raw_mesh->vertices_.size()
                  << " tris=" << raw_mesh->triangles_.size()
                  << " clusters=" << ccnts.size() << "\n";
        open3d::io::WriteTriangleMesh((fs::path(out_dir) / "raw_mesh.obj").string(), *raw_mesh, true, false, true, true);
    }

    const std::string glb_path = (fs::path(out_dir) / "model.glb").string();
    const std::string obj_path = (fs::path(out_dir) / "model.obj").string();
    const MeshExportResult exp_res = tsdf.ExtractAndExportMesh(glb_path, obj_path);
    std::cout << "Post-processed export: success=" << exp_res.success
              << " verts=" << exp_res.vertex_count
              << " tris=" << exp_res.triangle_count
              << " err=\"" << exp_res.error_message << "\"\n";

    return exp_res.success ? 0 : 2;
}

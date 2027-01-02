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
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "arcore_tracker.h"
#include "benchmark_arcore_tracker.h"
#include "benchmark_reconstruction_pipeline.h"
#include "depth_estimator.h"
#include "image_preprocess_neon.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "metric_depth_aligner.h"
#include "pocketscan_log.h"
#include "g2o_bundle_adjuster.h"
#include "loop_closure_icp_refiner.h"
#include "pose_graph.h"
#include "projective_icp.h"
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

std::map<uint64_t, int> LoadRotations(const fs::path& rot_path) {
    std::map<uint64_t, int> rotations;
    std::ifstream ifs(rot_path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        uint64_t frame_id = 0;
        int rot_deg = 0;
        if (iss >> frame_id >> rot_deg) {
            rotations[frame_id] = ((rot_deg % 360) + 360) % 360;
        }
    }
    return rotations;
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
    int probe_src_kf = -1;
    int probe_dst_kf = -1;
    std::string data_dir = "data/video/table2";
    std::string cache_dir = "build-host/pipeline_cache/table2_da2_518";
    std::string out_dir = "test-result/pipeline_eval/table2/da2_518";
    std::string model_path = "app/src/main/assets/models/depth_anything_v2_small_fp16.tflite";
    int model_dim = 0;
    int target_w = 0;
    int target_h = 0;
    int depth_rot_cw_override = -1;
    float target_scale = 1.0f;
    float voxel_size = 0.004f;
    float sdf_trunc = 0.016f;
    float max_depth_override = -1.0f;
    int roi_clipping = 0;
    int respect_cache_cap = 1;
    int enable_tilt = 1;
    int enable_warp = 1;
    float tilt_lambda = MetricDepthAligner::kDefaultTiltRidgeLambda;
    float silhouette_grad = MetricDepthAligner::kDefaultMaxSilhouetteGradientMetersPerPx;
    float max_fit_rel_err = 0.0f;
    std::string depth_refinement = "bend";
    float max_rel_diff = TsdfVolumeManager::kDefaultMaxRelativeDepthDiff;
    std::string mesh_smoothing = "bilaplacian";
    std::string extractor_str = "marching_cubes";
    std::string export_mode_str = "standard";
    float plane_cut_ratio = 0.01f;
    int max_hole_edges = 500;
    int force_watertight = 0;
    int poisson_depth = 9;
    int poisson_flat_base = 1;
    float poisson_point_weight = 4.0f;
    float poisson_samples_per_node = 1.5f;
    float poisson_scale = 1.10f;
    int hole_fairing_iters = 5;
    std::string poisson_boundary = "neumann";
    int auto_remove_tabletop = 1;
    float shell_thickness_mm = 12.0f;
    float shell_closing_mm = 6.0f;
    float cutaway_padding_mm = 20.0f;
    int cutaway_seal_pinholes = 1;
    std::string raw_mesh_path;
    int save_raw_mesh = 0;
    int ba_enabled = 1;
    int covis_local_ba = 0;
    int ba_surface_pose_drift = 0;
    int mv_refine = 1;
    int mv_neighbors = 6;
    float mv_consist_tol = 0.075f;
    float mv_fsv_tol = 0.065f;
    int mv_fuse = 1;
    int icp_enabled = 1;
    int icp_depth_term = 1;
    int icp_sift_verified_gate = 1;
    int icp_gicp = 1;
    std::string icp_solver = "ceres";
    int icp_cauchy = 1;
    int sift_ransac = 0;
    int loop_sift_ransac = 1;
    int ac_ransac = 1;
    float icp_prior_reg_override = -1.0f;
    float icp_degen_weight_override = -1.0f;
    int icp_rel_scale = 1;
    float icp_scale_reg = 0.01f;
    float icp_sift_weight = -1.0f;
    float pose_drift_t_mm = 0.0f;
    float pose_drift_r_deg = 0.0f;
    int pose_drift_seed = 42;
    float min_trans_delta = ArCoreTracker::kDefaultMinTranslationDeltaMeters;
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
        else if (arg == "--probe-src") probe_src_kf = std::stoi(next_val());
        else if (arg == "--probe-dst") probe_dst_kf = std::stoi(next_val());
        else if (arg == "--verbose" || arg == "-v") pocketscan::log::SetHostLoggingEnabled(true);
        else if (arg == "--data-dir") data_dir = next_val();
        else if (arg == "--cache-dir") cache_dir = next_val();
        else if (arg == "--out-dir") out_dir = next_val();
        else if (arg == "--model-path") model_path = next_val();
        else if (arg == "--model-dim") model_dim = std::stoi(next_val());
        else if (arg == "--target-w") target_w = std::stoi(next_val());
        else if (arg == "--target-h") target_h = std::stoi(next_val());
        else if (arg == "--depth-rot-cw") depth_rot_cw_override = std::stoi(next_val());
        else if (arg == "--target-scale") target_scale = std::stof(next_val());
        else if (arg == "--voxel") voxel_size = std::stof(next_val());
        else if (arg == "--trunc") sdf_trunc = std::stof(next_val());
        else if (arg == "--max-depth") max_depth_override = std::stof(next_val());
        else if (arg == "--roi-clipping") roi_clipping = std::stoi(next_val());
        else if (arg == "--respect-cache-cap") respect_cache_cap = std::stoi(next_val());
        else if (arg == "--enable-tilt") enable_tilt = std::stoi(next_val());
        else if (arg == "--enable-warp") enable_warp = std::stoi(next_val());
        else if (arg == "--tilt-lambda") tilt_lambda = std::stof(next_val());
        else if (arg == "--silhouette-grad") silhouette_grad = std::stof(next_val());
        else if (arg == "--max-fit-rel-err") max_fit_rel_err = std::stof(next_val());
        else if (arg == "--depth-refinement") depth_refinement = next_val();
        else if (arg == "--max-rel-diff") max_rel_diff = std::stof(next_val());
        else if (arg == "--mesh-smoothing") mesh_smoothing = next_val();
        else if (arg == "--extractor") extractor_str = next_val();
        else if (arg == "--export-mode") export_mode_str = next_val();
        else if (arg == "--plane-cut-ratio") plane_cut_ratio = std::stof(next_val());
        else if (arg == "--max-hole-edges") max_hole_edges = std::stoi(next_val());
        else if (arg == "--force-watertight") force_watertight = std::stoi(next_val());
        else if (arg == "--poisson-depth") poisson_depth = std::stoi(next_val());
        else if (arg == "--poisson-flat-base") poisson_flat_base = std::stoi(next_val());
        else if (arg == "--poisson-point-weight") poisson_point_weight = std::stof(next_val());
        else if (arg == "--poisson-samples-per-node") poisson_samples_per_node = std::stof(next_val());
        else if (arg == "--poisson-scale") poisson_scale = std::stof(next_val());
        else if (arg == "--hole-fairing-iters") hole_fairing_iters = std::stoi(next_val());
        else if (arg == "--poisson-boundary") poisson_boundary = next_val();
        else if (arg == "--auto-remove-tabletop") auto_remove_tabletop = std::stoi(next_val());
        else if (arg == "--shell-thickness-mm") shell_thickness_mm = std::stof(next_val());
        else if (arg == "--shell-closing-mm") shell_closing_mm = std::stof(next_val());
        else if (arg == "--cutaway-padding-mm") cutaway_padding_mm = std::stof(next_val());
        else if (arg == "--cutaway-seal-pinholes") cutaway_seal_pinholes = std::stoi(next_val());
        else if (arg == "--raw-mesh") raw_mesh_path = next_val();
        else if (arg == "--save-raw-mesh") save_raw_mesh = std::stoi(next_val());
        else if (arg == "--ba-enabled") ba_enabled = std::stoi(next_val());
        else if (arg == "--covis-local-ba") covis_local_ba = std::stoi(next_val());
        else if (arg == "--ba-surface-pose-drift") ba_surface_pose_drift = std::stoi(next_val());
        else if (arg == "--mv-refine") mv_refine = std::stoi(next_val());
        else if (arg == "--mv-neighbors") mv_neighbors = std::stoi(next_val());
        else if (arg == "--mv-consist-tol") mv_consist_tol = std::stof(next_val());
        else if (arg == "--mv-fsv-tol") mv_fsv_tol = std::stof(next_val());
        else if (arg == "--mv-fuse") mv_fuse = std::stoi(next_val());
        else if (arg == "--icp-enabled") icp_enabled = std::stoi(next_val());
        else if (arg == "--icp-depth-term") icp_depth_term = std::stoi(next_val());
        else if (arg == "--icp-sift-verified-gate") icp_sift_verified_gate = std::stoi(next_val());
        else if (arg == "--icp-gicp") icp_gicp = std::stoi(next_val());
        else if (arg == "--icp-solver") icp_solver = next_val();
        else if (arg == "--icp-cauchy") icp_cauchy = std::stoi(next_val());
        else if (arg == "--sift-ransac") sift_ransac = std::stoi(next_val());
        else if (arg == "--loop-sift-ransac") loop_sift_ransac = std::stoi(next_val());
        else if (arg == "--ac-ransac") ac_ransac = std::stoi(next_val());
        else if (arg == "--icp-prior-reg") icp_prior_reg_override = std::stof(next_val());
        else if (arg == "--icp-degen-weight") icp_degen_weight_override = std::stof(next_val());
        else if (arg == "--icp-rel-scale") icp_rel_scale = std::stoi(next_val());
        else if (arg == "--icp-scale-reg") icp_scale_reg = std::stof(next_val());
        else if (arg == "--icp-sift-weight") icp_sift_weight = std::stof(next_val());
        else if (arg == "--pose-drift-t-mm") pose_drift_t_mm = std::stof(next_val());
        else if (arg == "--pose-drift-r-deg") pose_drift_r_deg = std::stof(next_val());
        else if (arg == "--pose-drift-seed") pose_drift_seed = std::stoi(next_val());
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

    if (mode == "reprocess") {
        if (raw_mesh_path.empty()) {
            std::cerr << "--raw-mesh is required for --mode reprocess\n";
            return 1;
        }
        fs::create_directories(out_dir);

        std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh;
        if (fs::path(raw_mesh_path).extension() == ".psms") {
            raw_mesh = LoadRawMeshBinary(raw_mesh_path);
        } else {
            std::ifstream ifs(raw_mesh_path);
            if (ifs.is_open()) {
                raw_mesh = std::make_shared<open3d::geometry::TriangleMesh>();
                std::string line;
                while (std::getline(ifs, line)) {
                    if (line.size() < 2) continue;
                    if (line[0] == 'v' && line[1] == ' ') {
                        std::istringstream iss(line.substr(2));
                        double x = 0, y = 0, z = 0, r = 0.7, g = 0.7, b = 0.7;
                        if (iss >> x >> y >> z) {
                            raw_mesh->vertices_.emplace_back(x, y, z);
                            if (iss >> r >> g >> b) {
                                raw_mesh->vertex_colors_.emplace_back(r, g, b);
                            } else {
                                raw_mesh->vertex_colors_.emplace_back(0.7, 0.7, 0.7);
                            }
                        }
                    } else if (line[0] == 'f' && line[1] == ' ') {
                        std::istringstream iss(line.substr(2));
                        std::string tok[3];
                        if (iss >> tok[0] >> tok[1] >> tok[2]) {
                            int idx[3] = {0, 0, 0};
                            for (int k = 0; k < 3; ++k) {
                                const size_t slash = tok[k].find('/');
                                idx[k] = std::stoi(tok[k].substr(0, slash)) - 1;
                            }
                            raw_mesh->triangles_.emplace_back(idx[0], idx[1], idx[2]);
                        }
                    }
                }
            }
        }
        if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
            std::cerr << "Failed to load raw mesh from " << raw_mesh_path << "\n";
            return 1;
        }

        TsdfPostProcessConfig pp_cfg;
        if (mesh_smoothing == "taubin") {
            pp_cfg.smoothing_mode = MeshSmoothingMode::kTaubin;
        } else if (mesh_smoothing == "bilaplacian") {
            pp_cfg.smoothing_mode = MeshSmoothingMode::kBiLaplacian;
        } else {
            pp_cfg.smoothing_mode = MeshSmoothingMode::kSdNormalFilter;
        }
        if (export_mode_str == "tabletop_solid") {
            pp_cfg.export_options.mode = MeshExportMode::kTabletopSolid;
        } else if (export_mode_str == "solidified_shell") {
            pp_cfg.export_options.mode = MeshExportMode::kSolidifiedShell;
        } else if (export_mode_str == "cutaway_solid") {
            pp_cfg.export_options.mode = MeshExportMode::kCutawaySolid;
        } else {
            pp_cfg.export_options.mode = MeshExportMode::kStandardTsdf;
        }
        pp_cfg.export_options.plane_cut_height_ratio = plane_cut_ratio;
        pp_cfg.export_options.max_hole_boundary_edges = max_hole_edges;
        pp_cfg.export_options.force_watertight = (force_watertight != 0);
        pp_cfg.export_options.poisson_depth = poisson_depth;
        pp_cfg.export_options.poisson_flat_base_cut = (poisson_flat_base != 0);
        pp_cfg.export_options.poisson_point_weight = poisson_point_weight;
        pp_cfg.export_options.poisson_samples_per_node = poisson_samples_per_node;
        pp_cfg.export_options.poisson_scale = poisson_scale;
        pp_cfg.export_options.hole_fairing_iterations = hole_fairing_iters;
        pp_cfg.export_options.poisson_dirichlet_boundary = (poisson_boundary == "dirichlet");
        pp_cfg.export_options.auto_remove_tabletop = (auto_remove_tabletop != 0);
        pp_cfg.export_options.shell_thickness_mm = shell_thickness_mm;
        pp_cfg.export_options.shell_closing_radius_mm = shell_closing_mm;
        pp_cfg.export_options.cutaway_padding_mm = cutaway_padding_mm;
        pp_cfg.export_options.cutaway_seal_pinholes = (cutaway_seal_pinholes != 0);

        const auto t0 = std::chrono::steady_clock::now();
        auto cached_env = LoadRawMeshBinary(raw_mesh_path + ".env");
        std::vector<MetricKeyframe> sidecar_kfs;
        bool sidecar_roi_enabled = false;
        Eigen::AlignedBox3f sidecar_roi_box;
        LoadCameraVisibilitySidecar(
            raw_mesh_path + ".cam", sidecar_kfs, sidecar_roi_enabled, sidecar_roi_box);
        auto out_mesh = TsdfVolumeManager::PostProcessMesh(
            std::move(raw_mesh), pp_cfg,
            sidecar_kfs.empty() ? nullptr : &sidecar_kfs,
            cached_env.get(), nullptr,
            sidecar_roi_enabled,
            sidecar_roi_enabled ? &sidecar_roi_box : nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (!out_mesh || out_mesh->vertices_.empty() || out_mesh->triangles_.empty()) {
            std::cout << "Post-processed export: success=0 verts=0 tris=0 watertight=0 boundary_edges=0 time_ms=" << ms << " err=\"Empty output\"\n";
            return 2;
        }

        const std::string glb_path = (fs::path(out_dir) / "model.glb").string();
        const std::string obj_path = (fs::path(out_dir) / "model.obj").string();
        const bool glb_ok = open3d::io::WriteTriangleMesh(glb_path, *out_mesh, false, false, true, true);
        const bool obj_ok = open3d::io::WriteTriangleMesh(obj_path, *out_mesh, true, false, true, true);
        const MeshWatertightStats topo = InspectMeshTopology(*out_mesh);
        const bool ok = glb_ok && obj_ok;
        std::cout << "Post-processed export: success=" << (ok ? 1 : 0)
                  << " verts=" << out_mesh->vertices_.size()
                  << " tris=" << out_mesh->triangles_.size()
                  << " watertight=" << (topo.is_watertight ? 1 : 0)
                  << " boundary_edges=" << topo.boundary_edge_count
                  << " time_ms=" << std::fixed << std::setprecision(1) << ms
                  << " err=\"" << (ok ? "" : "Write failed") << "\"\n";
        return ok ? 0 : 2;
    }

    DepthEstimator depth_estimator;
    if (!depth_estimator.InitializeFromFile(model_path)) {
        std::cerr << "Failed to initialize DepthEstimator on " << model_path << "\n";
        return 1;
    }
    int model_w = depth_estimator.GetInputWidth();
    int model_h = depth_estimator.GetInputHeight();
    int model_out_w = depth_estimator.GetOutputWidth();
    int model_out_h = depth_estimator.GetOutputHeight();
    if (model_dim > 0) {
        model_w = model_dim;
        model_h = model_dim;
        model_out_w = model_dim;
        model_out_h = model_dim;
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
              << " model_in=" << model_w << "x" << model_h
              << " model_out=" << model_out_w << "x" << model_out_h
              << " target=" << target_w << "x" << target_h
              << " voxel=" << voxel_size << " trunc=" << sdf_trunc
              << " roi_clip=" << roi_clipping;
    if (roi_clipping != 0) {
        std::cout << " ROI=[" << roi_box.min().transpose() << "]..[" << roi_box.max().transpose() << "]";
    }
    std::cout << "\n";

    BenchmarkArCoreTracker tracker;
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

    const std::map<uint64_t, int> frame_rotations = LoadRotations(fs::path(data_dir) / "rotations.txt");
    auto get_depth_rot_cw = [&](uint64_t frame_id) -> int {
        if (depth_rot_cw_override >= 0) {
            return ((depth_rot_cw_override % 360) + 360) % 360;
        }
        auto it = frame_rotations.find(frame_id);
        if (it != frame_rotations.end()) {
            return it->second;
        }
        return 0;
    };

    if (mode == "dump") {
        std::ofstream manifest(fs::path(cache_dir) / "manifest.txt");
        std::vector<float> input_nhwc(static_cast<size_t>(model_w) * model_h * 3u);
        for (size_t k = 0; k < accepted_packets.size(); ++k) {
            const auto& pkt = accepted_packets[k];
            const int rot_cw = get_depth_rot_cw(pkt.frame_id);
            float ax = 0, ay = 0, aw = static_cast<float>(model_w), ah = static_cast<float>(model_h);
            if (rot_cw != 0) {
                std::vector<uint8_t> rot_rgb;
                int rot_src_w = 0, rot_src_h = 0;
                RotateRgb888Cw(
                    pkt.rgb_full.data(),
                    pkt.cpu_intrinsics.width,
                    pkt.cpu_intrinsics.height,
                    rot_cw,
                    rot_rgb,
                    rot_src_w,
                    rot_src_h);
                ResizeRgbLetterboxFloatNeon(
                    rot_rgb.data(),
                    rot_src_w,
                    rot_src_h,
                    model_w,
                    model_h,
                    /*apply_imagenet_norm=*/!has_builtin_norm,
                    input_nhwc.data(),
                    &ax, &ay, &aw, &ah);
            } else {
                ResizeRgbLetterboxFloatNeon(
                    pkt.rgb_full.data(),
                    pkt.cpu_intrinsics.width,
                    pkt.cpu_intrinsics.height,
                    model_w,
                    model_h,
                    /*apply_imagenet_norm=*/!has_builtin_norm,
                    input_nhwc.data(),
                    &ax, &ay, &aw, &ah);
            }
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

    BenchmarkReconstructionPipeline pipeline;
    auto& aligner = pipeline.GetMetricDepthAligner();
    MetricDepthAlignerConfig align_cfg = aligner.GetConfig();
    align_cfg.enable_planar_tilt = (enable_tilt != 0);
    align_cfg.enable_nonlinear_warp = (enable_warp != 0);
    align_cfg.tilt_ridge_lambda = tilt_lambda;
    align_cfg.max_silhouette_gradient_m_per_px = silhouette_grad;
    align_cfg.max_fit_median_rel_depth_err = max_fit_rel_err;
    if (depth_refinement == "bilateral") {
        align_cfg.refinement_mode = DepthRefinementMode::kJointBilateral;
    } else if (depth_refinement == "none") {
        align_cfg.refinement_mode = DepthRefinementMode::kNone;
    } else {
        align_cfg.refinement_mode = DepthRefinementMode::kSurfaceBend;
    }
    aligner.SetConfig(align_cfg);

    auto& pose_graph = pipeline.GetPoseGraph();
    auto& loop_refiner = pipeline.GetLoopClosureIcpRefiner();
    auto& bundle_adjuster = pipeline.GetBundleAdjuster();
    BaConfig ba_cfg = bundle_adjuster.GetBaConfig();
    ba_cfg.enabled = (ba_enabled != 0);
    ba_cfg.use_covisibility_local_ba = (covis_local_ba != 0);
    ba_cfg.allow_unverified_surface_pose_drift = (ba_surface_pose_drift != 0);
    bundle_adjuster.SetBaConfig(ba_cfg);

    ExportMultiViewRefinementConfig mv_cfg = pipeline.GetExportMultiViewRefinementConfig();
    mv_cfg.enabled = (mv_refine != 0);
    mv_cfg.max_neighbors = mv_neighbors;
    mv_cfg.consist_rel_tol = mv_consist_tol;
    mv_cfg.fsv_rel_tol = mv_fsv_tol;
    mv_cfg.enable_consensus_fusion = (mv_fuse != 0);
    pipeline.SetExportMultiViewRefinementConfig(mv_cfg);
    SequentialIcpConfig seq_icp_cfg = loop_refiner.GetSequentialIcpConfig();
    seq_icp_cfg.enabled = (icp_enabled != 0);
    seq_icp_cfg.enable_loop_icp = (icp_enabled != 0);
    seq_icp_cfg.enable_depth_term = (icp_depth_term != 0);
    seq_icp_cfg.enable_sift_verified_acceptance = (icp_sift_verified_gate != 0);
    seq_icp_cfg.use_plane_to_plane_gicp = (icp_gicp != 0);
    seq_icp_cfg.enable_relative_depth_scale = (icp_rel_scale != 0);
    seq_icp_cfg.use_ceres_solver = (icp_solver != "legacy");
    seq_icp_cfg.ceres_use_cauchy_loss = (icp_cauchy != 0);
    seq_icp_cfg.enable_sift_ransac = (sift_ransac != 0);
    seq_icp_cfg.enable_loop_sift_ransac = (loop_sift_ransac != 0);
    seq_icp_cfg.use_ac_ransac = (ac_ransac != 0);
    if (icp_sift_weight >= 0.0f) {
        seq_icp_cfg.sift_reproj_weight = icp_sift_weight;
    }
    if (icp_prior_reg_override >= 0.0f) {
        seq_icp_cfg.prior_translation_reg = icp_prior_reg_override;
        seq_icp_cfg.prior_rotation_reg = icp_prior_reg_override;
    }
    loop_refiner.SetSequentialIcpConfig(seq_icp_cfg);

    // Optional synthetic cumulative VIO random-walk drift injection on accepted keyframes
    // (keeps keyframe 0 anchored at GT and transforms each frame's sparse points into its
    // drifted VIO frame so local depth alignment stays physically consistent while trajectory drifts).
    std::vector<Eigen::Matrix4f> initial_input_poses_cv;
    initial_input_poses_cv.reserve(accepted_packets.size());
    if ((pose_drift_t_mm > 0.0f || pose_drift_r_deg > 0.0f) && mode != "eval_icp" && mode != "probe_pair" && mode != "verify_hypotheses") {
        std::mt19937 drift_rng(static_cast<uint32_t>(pose_drift_seed));
        std::normal_distribution<float> n01(0.0f, 1.0f);
        const float sigma_t_axis = (pose_drift_t_mm * 0.001f) / std::sqrt(3.0f);
        const float sigma_r_axis = (pose_drift_r_deg * kPiF / 180.0f) / std::sqrt(3.0f);

        Eigen::Matrix4f T_vio_prev = accepted_packets[0].T_wc;
        initial_input_poses_cv.push_back(T_vio_prev);
        for (size_t k = 1; k < accepted_packets.size(); ++k) {
            const Eigen::Matrix4f T_gt_rel =
                accepted_meta[k - 1].T_wc_cv.inverse() * accepted_meta[k].T_wc_cv;
            Eigen::Vector3f dt(n01(drift_rng) * sigma_t_axis,
                               n01(drift_rng) * sigma_t_axis,
                               n01(drift_rng) * sigma_t_axis);
            Eigen::Vector3f dr(n01(drift_rng) * sigma_r_axis,
                               n01(drift_rng) * sigma_r_axis,
                               n01(drift_rng) * sigma_r_axis);
            Eigen::Matrix4f dP = Eigen::Matrix4f::Identity();
            const float ang = dr.norm();
            if (ang > 1e-6f) {
                dP.block<3, 3>(0, 0) = Eigen::AngleAxisf(ang, dr / ang).toRotationMatrix();
            }
            dP.block<3, 1>(0, 3) = dt;

            const Eigen::Matrix4f T_vio_k = T_vio_prev * (dP * T_gt_rel);
            const Eigen::Matrix4f T_world_drift = T_vio_k * accepted_meta[k].T_wc_cv.inverse();
            const Eigen::Matrix3f R_wd = T_world_drift.block<3, 3>(0, 0);
            const Eigen::Vector3f t_wd = T_world_drift.block<3, 1>(0, 3);

            accepted_packets[k].T_wc = T_vio_k;
            for (auto& pt : accepted_packets[k].world_pts) {
                const Eigen::Vector3f p_drifted = R_wd * pt.head<3>() + t_wd;
                pt.head<3>() = p_drifted;
            }
            T_vio_prev = T_vio_k;
            initial_input_poses_cv.push_back(T_vio_k);
        }
        std::cout << "Injected synthetic VIO drift: step_t=" << pose_drift_t_mm
                  << "mm step_r=" << pose_drift_r_deg << "deg seed=" << pose_drift_seed << "\n";
    } else {
        for (const auto& pkt : accepted_packets) {
            initial_input_poses_cv.push_back(pkt.T_wc);
        }
    }

    auto& tsdf = pipeline.GetTsdfVolumeManager();
    tsdf.ConfigureVolume(voxel_size, sdf_trunc, 16, 4);
    if (extractor_str == "marching_cubes" || extractor_str == "mc") {
        tsdf.SetExtractionMethod(open3d::pipelines::integration::MeshExtractionMethod::MarchingCubes);
    } else {
        tsdf.SetExtractionMethod(open3d::pipelines::integration::MeshExtractionMethod::SurfaceNets);
    }
    TsdfPostProcessConfig pp_cfg = tsdf.GetPostProcessConfig();
    if (mesh_smoothing == "taubin") {
        pp_cfg.smoothing_mode = MeshSmoothingMode::kTaubin;
    } else if (mesh_smoothing == "bilaplacian") {
        pp_cfg.smoothing_mode = MeshSmoothingMode::kBiLaplacian;
    } else {
        pp_cfg.smoothing_mode = MeshSmoothingMode::kSdNormalFilter;
    }
    if (export_mode_str == "tabletop_solid") {
        pp_cfg.export_options.mode = MeshExportMode::kTabletopSolid;
    } else if (export_mode_str == "solidified_shell") {
        pp_cfg.export_options.mode = MeshExportMode::kSolidifiedShell;
    } else if (export_mode_str == "cutaway_solid") {
        pp_cfg.export_options.mode = MeshExportMode::kCutawaySolid;
    } else {
        pp_cfg.export_options.mode = MeshExportMode::kStandardTsdf;
    }
    pp_cfg.export_options.plane_cut_height_ratio = plane_cut_ratio;
    pp_cfg.export_options.max_hole_boundary_edges = max_hole_edges;
    pp_cfg.export_options.force_watertight = (force_watertight != 0);
    pp_cfg.export_options.poisson_depth = poisson_depth;
    pp_cfg.export_options.poisson_flat_base_cut = (poisson_flat_base != 0);
    pp_cfg.export_options.poisson_point_weight = poisson_point_weight;
    pp_cfg.export_options.poisson_samples_per_node = poisson_samples_per_node;
    pp_cfg.export_options.poisson_scale = poisson_scale;
    pp_cfg.export_options.hole_fairing_iterations = hole_fairing_iters;
    pp_cfg.export_options.poisson_dirichlet_boundary = (poisson_boundary == "dirichlet");
    pp_cfg.export_options.auto_remove_tabletop = (auto_remove_tabletop != 0);
    pp_cfg.export_options.shell_thickness_mm = shell_thickness_mm;
    pp_cfg.export_options.shell_closing_radius_mm = shell_closing_mm;
    pp_cfg.export_options.cutaway_padding_mm = cutaway_padding_mm;
    pp_cfg.export_options.cutaway_seal_pinholes = (cutaway_seal_pinholes != 0);
    tsdf.SetPostProcessConfig(pp_cfg);
    tsdf.SetRoiBoundingBox(roi_box);
    tsdf.SetRoiClippingEnabled(roi_clipping != 0);
    tsdf.SetMaxRelativeDepthDiff(max_rel_diff);

    const float roi_diag = roi_box.sizes().norm();
    const float max_valid_depth = (max_depth_override > 0.0f)
        ? max_depth_override
        : ((roi_diag > 2.60f)
            ? std::clamp(roi_diag * 0.80f, 2.50f, 4.50f)
            : TsdfVolumeManager::kDefaultMaxIntegrationDepthM);
    aligner.SetMaxDepthRangeM(max_valid_depth, max_valid_depth + 0.60f);
    tsdf.SetMaxIntegrationDepthM(max_valid_depth);
    if (max_valid_depth > 2.50f || roi_diag > 2.60f) {
        const float max_loop_trans =
            std::clamp(std::max(roi_diag * 0.18f, max_valid_depth * 0.20f),
                       LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM, 0.90f);
        loop_refiner.SetMaxLoopTranslationM(max_loop_trans);
        bundle_adjuster.SetMaxLoopTranslationM(max_loop_trans);
    }

    std::ofstream csv(fs::path(out_dir) / "keyframe_metrics.csv");
    csv << "kf_idx,frame_id,image,sharpness,world_pts,corrs,align_valid,scale,shift,"
        << "raw_valid_pct,eval_mae_mm,eval_rmse_mm,eval_med_mm,eval_cov,"
        << "roi_accepted,consist_rejected,consist_rej_pct,alloc_blocks\n";

    const size_t total_px = static_cast<size_t>(target_w) * target_h;

    for (size_t k = 0; k < accepted_packets.size(); ++k) {
        const auto& pkt = accepted_packets[k];
        const auto& r = rows[k];

        char out_fname[64];
        std::snprintf(out_fname, sizeof(out_fname), "kf_%04zu_out.bin", k);
        std::vector<float> raw_model_out;
        if (!ReadFloatBin(fs::path(cache_dir) / out_fname, raw_model_out, static_cast<size_t>(model_out_w) * model_out_h)) {
            std::cerr << "Missing TFLite output " << out_fname << "\n";
            return 1;
        }
        for (float& d : raw_model_out) {
            if (!std::isfinite(d) || d < 0.0f) d = 0.0f;
        }

        const float out_scale_w = static_cast<float>(model_out_w) / static_cast<float>(model_w);
        const float out_scale_h = static_cast<float>(model_out_h) / static_cast<float>(model_h);
        const int rot_cw = get_depth_rot_cw(pkt.frame_id);
        std::vector<float> pred_disparity(total_px, 0.0f);
        if (rot_cw != 0) {
            const bool swap_dims = (rot_cw == 90 || rot_cw == 270);
            const int rot_dst_w = swap_dims ? target_h : target_w;
            const int rot_dst_h = swap_dims ? target_w : target_h;
            std::vector<float> rot_disparity(static_cast<size_t>(rot_dst_w) * static_cast<size_t>(rot_dst_h), 0.0f);
            UnletterboxDisparity(
                raw_model_out.data(), model_out_w, model_out_h,
                r.ax * out_scale_w, r.ay * out_scale_h, r.aw * out_scale_w, r.ah * out_scale_h,
                rot_disparity.data(), rot_dst_w, rot_dst_h);
            UnrotateFloatMapCw(
                rot_disparity.data(), rot_dst_w, rot_dst_h,
                rot_cw,
                pred_disparity, target_w, target_h);
        } else {
            UnletterboxDisparity(
                raw_model_out.data(), model_out_w, model_out_h,
                r.ax * out_scale_w, r.ay * out_scale_h, r.aw * out_scale_w, r.ah * out_scale_h,
                pred_disparity.data(), target_w, target_h);
        }

        std::vector<uint8_t> resized_rgb(total_px * 3u, 0);
        ResizeRgbBilinear(
            pkt.rgb_full.data(), pkt.cpu_intrinsics.width, pkt.cpu_intrinsics.height,
            target_w, target_h, resized_rgb.data());

        const auto kf_res = pipeline.ProcessMockFrameWithDisparity(
            pkt,
            pred_disparity.data(),
            resized_rgb.data(),
            target_w,
            target_h,
            /*integrate=*/(mode != "eval_icp" && mode != "probe_pair" && mode != "verify_hypotheses"),
            /*respect_cache_cap=*/respect_cache_cap);
        const ScaleShiftResult& align_res = kf_res.align_result;
        const MetricKeyframe& mkf = kf_res.metric_keyframe;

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
        }

        const size_t roi_acc = align_res.valid ? kf_res.roi_accepted_pixels : 0;
        const size_t cons_rej = align_res.valid ? kf_res.consistency_rejected_pixels : 0;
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

    const auto& cached_kfs = pipeline.GetCachedMetricKeyframes();
    const size_t uncached_kfs = pipeline.GetUncachedKeyframeCount();
    std::cout << "Integrated " << tsdf.GetIntegratedKeyframeCount() << " keyframes. "
              << "PoseGraph nodes=" << pose_graph.GetNodeCount()
              << " edges=" << pose_graph.GetEdgeCount()
              << " loops=" << pose_graph.GetLoopClosureCount()
              << " refined_edges=" << (pose_graph.HasRefinedEdges() ? 1 : 0)
              << " cached=" << cached_kfs.size() << " uncached=" << uncached_kfs << "\n";

    if (mode == "verify_hypotheses") {
        // Builds clouds for all cached keyframes, automatically selects 3 diverse pairs:
        //   (1) high_sift_seq (median/rich texture sequential pair)
        //   (2) low_sift_seq  (lowest SIFT match sequential pair, stressing planar walls)
        //   (3) loop_pair     (non-adjacent loop-closure candidate with highest covisibility)
        // and runs isolated sweeps for H1 (sift_coarse_gate_px), H2 (max_coarse_rmse_ratio),
        // H3 (degenerate_prior_weight), and H5 (asymmetric prior_t vs prior_r).
        if (cached_kfs.size() < 4) {
            std::cerr << "Need >= 4 keyframes for verify_hypotheses\n";
            return 1;
        }
        std::vector<OrganizedSurfaceCloud> clouds;
        clouds.reserve(cached_kfs.size());
        std::vector<PoseGraphNode> eval_nodes;
        eval_nodes.reserve(cached_kfs.size());
        for (size_t k = 0; k < cached_kfs.size(); ++k) {
            clouds.push_back(BuildOrganizedSurfaceCloud(cached_kfs[k]));
            PoseGraphNode nd;
            nd.frame_id = cached_kfs[k].frame_id;
            nd.T_wc = cached_kfs[k].T_wc;
            nd.intrinsics = cached_kfs[k].depth_intrinsics;
            const Eigen::Matrix3f R_wc = nd.T_wc.block<3, 3>(0, 0);
            const Eigen::Vector3f t_wc = nd.T_wc.block<3, 1>(0, 3);
            const auto& cl = clouds[k];
            const int stride = std::max(1, std::min(cl.intrinsics.width, cl.intrinsics.height) / 12);
            for (int v = 0; v < cl.intrinsics.height; v += stride) {
                for (int u = 0; u < cl.intrinsics.width; u += stride) {
                    const Eigen::Vector3f& p_c = cl.points_c[static_cast<size_t>(v * cl.intrinsics.width + u)];
                    if (p_c.z() > 0.08f) nd.world_landmarks.push_back(R_wc * p_c + t_wc);
                }
            }
            eval_nodes.push_back(std::move(nd));
        }

        // Rank sequential pairs by raw SIFT match count
        struct SeqCand { size_t i; size_t j; int sift_raw; };
        std::vector<SeqCand> seq_cands;
        for (size_t k = 1; k < cached_kfs.size(); ++k) {
            const auto m = MatchSiftFeatures(clouds[k - 1].sift_keypoints, clouds[k].sift_keypoints, 0.75f);
            if (clouds[k - 1].valid_count >= 100 && clouds[k].valid_count >= 100) {
                seq_cands.push_back({k - 1, k, static_cast<int>(m.size())});
            }
        }
        std::sort(seq_cands.begin(), seq_cands.end(),
                  [](const SeqCand& a, const SeqCand& b) { return a.sift_raw < b.sift_raw; });

        struct TestPair { std::string tag; size_t i; size_t j; int sift_raw; };
        std::vector<TestPair> selected;
        if (!seq_cands.empty()) {
            const auto& hi = seq_cands[seq_cands.size() * 3 / 4];
            selected.push_back({"hi_sift_seq", hi.i, hi.j, hi.sift_raw});
            const auto& lo = seq_cands[std::min<size_t>(seq_cands.size() / 8, seq_cands.size() - 1)];
            if (lo.i != hi.i) {
                selected.push_back({"lo_sift_seq", lo.i, lo.j, lo.sift_raw});
            }
        }
        // Best loop pair (sep >= 10, or >= 4 fallback)
        const size_t min_sep = (cached_kfs.size() >= 20) ? 10 : 4;
        size_t best_li = 0, best_lj = 0;
        float best_lcov = -1.0f;
        for (size_t k = min_sep; k < cached_kfs.size(); ++k) {
            for (size_t j = 0; j + min_sep <= k; ++j) {
                const float d = (cached_kfs[k].T_wc.block<3, 1>(0, 3) - cached_kfs[j].T_wc.block<3, 1>(0, 3)).norm();
                if (d > 0.65f) continue;
                const Eigen::Matrix3f Rr = cached_kfs[j].T_wc.block<3, 3>(0, 0).transpose() * cached_kfs[k].T_wc.block<3, 3>(0, 0);
                const float ang = std::acos(std::clamp((Rr.trace() - 1.0f) * 0.5f, -1.0f, 1.0f)) * 180.0f / kPiF;
                if (ang > 35.0f) continue;
                const float cov = 0.5f * (PoseGraph::ComputeCovisibilityRatio(eval_nodes[j], eval_nodes[k]) +
                                          PoseGraph::ComputeCovisibilityRatio(eval_nodes[k], eval_nodes[j]));
                if (cov > best_lcov) {
                    best_lcov = cov;
                    best_li = j;
                    best_lj = k;
                }
            }
        }
        if (best_lcov >= 0.25f) {
            const int sm = static_cast<int>(MatchSiftFeatures(clouds[best_li].sift_keypoints, clouds[best_lj].sift_keypoints, 0.75f).size());
            selected.push_back({"loop_pair", best_li, best_lj, sm});
        }

        auto pose_err = [](const Eigen::Matrix4f& T_est, const Eigen::Matrix4f& T_ref,
                           float& out_t_mm, float& out_r_deg) {
            const Eigen::Matrix4f E = T_est * T_ref.inverse();
            out_t_mm = E.block<3, 1>(0, 3).norm() * 1000.0f;
            out_r_deg = std::acos(std::clamp((E.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f)) * 180.0f / kPiF;
        };
        auto make_pert = [](Eigen::Vector3f dt, float dr_deg, Eigen::Vector3f ax) {
            Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
            if (dr_deg > 0.0f) P.block<3, 3>(0, 0) = Eigen::AngleAxisf(dr_deg * kPiF / 180.0f, ax.normalized()).toRotationMatrix();
            P.block<3, 1>(0, 3) = dt;
            return P;
        };

        std::ofstream out_csv(fs::path(out_dir) / "hypotheses_sweep.csv");
        out_csv << "dataset,pair_tag,src,dst,sift_raw,pert,hyp,cfg_name,conv,t0_mm,t1_mm,r0_deg,r1_deg,inl,sift_inl,d_rmse0,d_rmse1,spx0,spx1,dofs\n";

        struct PertSpec { const char* name; Eigen::Vector3f dt; float dr; Eigen::Vector3f ax; };
        const std::vector<PertSpec> perts = {
            {"clean",     Eigen::Vector3f::Zero(), 0.0f, Eigen::Vector3f(0, 1, 0)},
            {"tx_20",     Eigen::Vector3f(0.020f, 0, 0), 0.0f, Eigen::Vector3f(0, 1, 0)},
            {"yaw_2",     Eigen::Vector3f::Zero(), 2.0f, Eigen::Vector3f(0, 1, 0)},
            {"c20_2",     Eigen::Vector3f(0.012f, -0.010f, 0.012f), 2.0f, Eigen::Vector3f(0.3f, 0.9f, 0.2f)},
            {"c50_4",     Eigen::Vector3f(0.030f, -0.025f, 0.030f), 4.0f, Eigen::Vector3f(0.3f, 0.9f, 0.2f)},
        };

        auto run_case = [&](const TestPair& tp, const PertSpec& pt, const char* hyp, const char* cname, IcpConfig cfg) {
            const Eigen::Matrix4f T_gt = cached_kfs[tp.i].T_wc.inverse() * cached_kfs[tp.j].T_wc;
            const Eigen::Matrix4f T_prior = make_pert(pt.dt, pt.dr, pt.ax) * T_gt;
            float t0 = 0, r0 = 0, t1 = 0, r1 = 0;
            pose_err(T_prior, T_gt, t0, r0);
            cfg.max_correspondence_dist_m = std::max(0.08f, t0 * 0.003f);
            cfg.max_iterations = 10;
            const IcpRefinementResult res = RefineRelativePoseProjectiveIcp(clouds[tp.i], clouds[tp.j], T_prior, cfg);
            pose_err(res.T_ij, T_gt, t1, r1);
            out_csv << fs::path(data_dir).filename().string() << "," << tp.tag << "," << tp.i << "," << tp.j << "," << tp.sift_raw << ","
                    << pt.name << "," << hyp << "," << cname << "," << (res.converged ? 1 : 0) << ","
                    << std::fixed << std::setprecision(2) << t0 << "," << t1 << "," << r0 << "," << r1 << ","
                    << res.inlier_count << "," << res.sift_inlier_count << ","
                    << (res.initial_rmse_m * 1000.0f) << "," << (res.rmse_m * 1000.0f) << ","
                    << res.initial_sift_reproj_rmse_px << "," << res.sift_reproj_rmse_px << ","
                    << res.well_constrained_dofs << "\n";
        };

        IcpConfig base;
        base.use_ceres_solver = true;
        base.ceres_use_cauchy_loss = true;
        base.use_plane_to_plane_gicp = true;
        base.enable_sift_visual_term = true;
        base.sift_reproj_weight = 6.0;
        base.prior_translation_reg = 0.05f;
        base.prior_rotation_reg = 0.05f;
        base.degenerate_prior_weight = 6.0;

        for (const auto& tp : selected) {
            std::cout << "[VERIFY_HYP] " << fs::path(data_dir).filename().string()
                      << " " << tp.tag << " [" << tp.i << "->" << tp.j << "] sift_raw=" << tp.sift_raw << "\n";
            for (const auto& pt : perts) {
                // H1: sift_coarse_gate_px sweep vs RANSAC (on clean, c20_2, c50_4)
                if (std::string(pt.name) == "clean" || std::string(pt.name) == "c20_2" || std::string(pt.name) == "c50_4") {
                    for (double g : {30.0, 80.0, 160.0}) {
                        IcpConfig c = base;
                        c.sift_coarse_gate_px = g;
                        std::string lbl = "gate_" + std::to_string(static_cast<int>(g));
                        run_case(tp, pt, "H1_gate", lbl.c_str(), c);
                    }
                    IcpConfig cr = base;
                    cr.enable_sift_ransac = true;
                    run_case(tp, pt, "H1_gate", "ransac_30", cr);
                }
                // H2: max_coarse_rmse_ratio sweep (on clean, tx_20, yaw_2, c20_2)
                if (std::string(pt.name) != "c50_4") {
                    for (double rr : {1.02, 1.15, 1.50}) {
                        IcpConfig c = base;
                        c.max_coarse_rmse_ratio = rr;
                        char lbl[32];
                        std::snprintf(lbl, sizeof(lbl), "ratio_%.2f", rr);
                        run_case(tp, pt, "H2_rmse_veto", lbl, c);
                    }
                }
                // H3: degenerate_prior_weight sweep (on all perts)
                for (double dw : {6.0, 2.0, 0.5, 0.0}) {
                    IcpConfig c = base;
                    c.degenerate_prior_weight = dw;
                    char lbl[32];
                    std::snprintf(lbl, sizeof(lbl), "degen_%.1f", dw);
                    run_case(tp, pt, "H3_degen", lbl, c);
                }
                // H5: symmetric vs asymmetric (prior_t, prior_r) sweep with degen=0.5 (on clean, tx_20, yaw_2, c20_2)
                if (std::string(pt.name) != "c50_4") {
                    for (const auto& [pname, pt_reg, pr_reg] : std::vector<std::tuple<const char*, float, float>>{
                             {"sym_0.05_0.05", 0.05f, 0.05f},
                             {"sym_0.01_0.01", 0.01f, 0.01f},
                             {"asym_0.05_0.005", 0.05f, 0.005f},
                             {"asym_0.10_0.005", 0.10f, 0.005f},
                             {"asym_0.02_0.002", 0.02f, 0.002f}}) {
                        IcpConfig c = base;
                        c.degenerate_prior_weight = 0.5;
                        c.prior_translation_reg = pt_reg;
                        c.prior_rotation_reg = pr_reg;
                        run_case(tp, pt, "H5_prior", pname, c);
                    }
                }
            }
        }
        return 0;
    }

    if (mode == "probe_pair") {
        if (cached_kfs.size() < 2) {
            std::cerr << "Need at least 2 cached keyframes for probe_pair\n";
            return 1;
        }
        const size_t si = (probe_src_kf >= 0 && static_cast<size_t>(probe_src_kf) < cached_kfs.size())
            ? static_cast<size_t>(probe_src_kf) : 0;
        const size_t di = (probe_dst_kf >= 0 && static_cast<size_t>(probe_dst_kf) < cached_kfs.size())
            ? static_cast<size_t>(probe_dst_kf) : std::min<size_t>(si + 1, cached_kfs.size() - 1);

        const OrganizedSurfaceCloud cl_i = BuildOrganizedSurfaceCloud(cached_kfs[si]);
        const OrganizedSurfaceCloud cl_j = BuildOrganizedSurfaceCloud(cached_kfs[di]);
        const Eigen::Matrix4f T_gt = cached_kfs[si].T_wc.inverse() * cached_kfs[di].T_wc;
        const float base_mm = T_gt.block<3, 1>(0, 3).norm() * 1000.0f;
        const float base_deg = std::acos(std::clamp((T_gt.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f)) *
            180.0f / kPiF;

        auto pose_err = [](const Eigen::Matrix4f& T_est, const Eigen::Matrix4f& T_ref,
                           float& out_t_mm, float& out_r_deg) {
            const Eigen::Matrix4f E = T_est * T_ref.inverse();
            out_t_mm = E.block<3, 1>(0, 3).norm() * 1000.0f;
            out_r_deg = std::acos(std::clamp((E.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f)) *
                180.0f / kPiF;
        };

        IcpConfig gt_cfg;
        gt_cfg.max_correspondence_dist_m = 0.12f;
        const IcpPairTermDiagnostics gt_d = EvaluateIcpTermsAtPose(cl_i, cl_j, T_gt, gt_cfg);
        std::printf("\n=== PROBE PAIR %s [%zu -> %zu] base=%.1fmm/%.1fdeg | GT: d_inl=%d d_rmse=%.1fmm(bias=%+.1fmm) d_dof=%d | sift=%d/%d(%.2fpx,dof=%d) ===\n",
                    data_dir.c_str(), si, di, base_mm, base_deg,
                    gt_d.depth_inliers, gt_d.depth_rmse_mm, gt_d.depth_signed_mean_mm, gt_d.depth_dofs,
                    gt_d.sift_inliers, gt_d.sift_raw_matches, gt_d.sift_rmse_px, gt_d.sift_dofs);

        struct Pert {
            const char* name;
            Eigen::Vector3f dt;
            float dr_deg;
            Eigen::Vector3f axis;
        };
        const std::vector<Pert> perts = {
            {"clean_0mm",      Eigen::Vector3f::Zero(), 0.0f, Eigen::Vector3f(0, 1, 0)},
            {"tx_+20mm",       Eigen::Vector3f(0.020f, 0.0f, 0.0f), 0.0f, Eigen::Vector3f(0, 1, 0)},
            {"tz_+20mm",       Eigen::Vector3f(0.0f, 0.0f, 0.020f), 0.0f, Eigen::Vector3f(0, 1, 0)},
            {"ry_yaw_2.0deg",  Eigen::Vector3f::Zero(), 2.0f, Eigen::Vector3f(0, 1, 0)},
            {"comb_20mm_2deg", Eigen::Vector3f(0.012f, -0.010f, 0.012f), 2.0f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized()},
            {"comb_50mm_4deg", Eigen::Vector3f(0.030f, -0.025f, 0.030f), 4.0f, Eigen::Vector3f(0.3f, 0.9f, 0.2f).normalized()},
        };
        struct ModeSpec {
            const char* name;
            bool depth;
            bool sift;
            bool cauchy;
            bool rel_scale;
            float prior_reg;
            double degen_w;
            bool ransac;
        };
        const std::vector<ModeSpec> modes = {
            {"def_huber",  true,  true,  false, true,  0.05f, 6.0, false},
            {"def_cauchy", true,  true,  true,  true,  0.05f, 6.0, false},
            {"depth_only", true,  false, true,  true,  0.05f, 6.0, false},
            {"sift_only",  false, true,  true,  true,  0.05f, 6.0, false},
            {"no_degen",   true,  true,  true,  true,  0.05f, 0.0, false},
            {"no_prior",   true,  true,  true,  true,  0.00f, 0.0, false},
            {"6dof_ndeg",  true,  true,  true,  false, 0.005f,0.0, false},
            {"ransac_hyb", true,  true,  true,  true,  0.05f, 6.0, true},
        };

        std::printf("%-14s | %-10s | c | t_err (mm)     | r_err (deg)   | inl  sift | d_rmse(mm)  spx(px)    | dofs(d,s) | sc\n",
                    "Pert", "Mode");
        std::printf("---------------+------------+---+----------------+---------------+-----------+------------------------+-----------+-------\n");
        for (const auto& pt : perts) {
            Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
            if (pt.dr_deg > 0.0f) {
                P.block<3, 3>(0, 0) = Eigen::AngleAxisf(pt.dr_deg * kPiF / 180.0f, pt.axis).toRotationMatrix();
            }
            P.block<3, 1>(0, 3) = pt.dt;
            const Eigen::Matrix4f T_prior = P * T_gt;
            float t0 = 0.0f, r0 = 0.0f;
            pose_err(T_prior, T_gt, t0, r0);

            for (const auto& m : modes) {
                IcpConfig cfg;
                cfg.use_ceres_solver = (icp_solver != "legacy");
                cfg.ceres_use_cauchy_loss = m.cauchy;
                cfg.enable_depth_term = m.depth;
                cfg.use_plane_to_plane_gicp = (icp_gicp != 0);
                cfg.enable_sift_visual_term = m.sift;
                cfg.sift_reproj_weight = 6.0;
                cfg.enable_relative_depth_scale = m.rel_scale;
                cfg.prior_translation_reg = m.prior_reg;
                cfg.prior_rotation_reg = m.prior_reg;
                cfg.degenerate_prior_weight = m.degen_w;
                cfg.enable_sift_ransac = m.ransac;
                cfg.max_correspondence_dist_m = std::max(0.08f, t0 * 0.003f);
                cfg.max_iterations = 10;

                const IcpRefinementResult res = RefineRelativePoseProjectiveIcp(cl_i, cl_j, T_prior, cfg);
                float t1 = t0, r1 = r0;
                pose_err(res.T_ij, T_gt, t1, r1);
                std::printf("%-14s | %-10s | %d | %5.1f -> %5.1f | %4.2f -> %5.2f | %4d %4d | %5.1f->%5.1f %4.1f->%4.1f | %d(%d,%d)   | %.4f\n",
                            pt.name, m.name, res.converged ? 1 : 0,
                            t0, t1, r0, r1, res.inlier_count, res.sift_inlier_count,
                            res.initial_rmse_m * 1000.0f, res.rmse_m * 1000.0f,
                            res.initial_sift_reproj_rmse_px, res.sift_reproj_rmse_px,
                            res.well_constrained_dofs, res.depth_well_constrained_dofs, res.sift_well_constrained_dofs,
                            res.estimated_source_scale);
            }
        }
        return 0;
    }

    if (mode == "eval_icp") {
        std::vector<OrganizedSurfaceCloud> clouds;
        clouds.reserve(cached_kfs.size());
        for (const auto& kf : cached_kfs) {
            clouds.push_back(BuildOrganizedSurfaceCloud(kf));
        }

        const SequentialIcpConfig seq_cfg = loop_refiner.GetSequentialIcpConfig();
        // Build lightweight PoseGraphNodes directly from cached keyframes + clouds for
        // covisibility computation (since mode=="eval_icp" skips TSDF/pose-graph integration).
        std::vector<PoseGraphNode> eval_nodes;
        eval_nodes.reserve(cached_kfs.size());
        for (size_t k = 0; k < cached_kfs.size(); ++k) {
            PoseGraphNode nd;
            nd.frame_id = cached_kfs[k].frame_id;
            nd.T_wc = cached_kfs[k].T_wc;
            nd.intrinsics = cached_kfs[k].depth_intrinsics;
            const Eigen::Matrix3f R_wc = nd.T_wc.block<3, 3>(0, 0);
            const Eigen::Vector3f t_wc = nd.T_wc.block<3, 1>(0, 3);
            const auto& cl = clouds[k];
            const int stride = std::max(1, std::min(cl.intrinsics.width, cl.intrinsics.height) / 12);
            for (int v = 0; v < cl.intrinsics.height; v += stride) {
                for (int u = 0; u < cl.intrinsics.width; u += stride) {
                    const Eigen::Vector3f& p_c = cl.points_c[static_cast<size_t>(v * cl.intrinsics.width + u)];
                    if (p_c.z() > 0.08f) {
                        nd.world_landmarks.push_back(R_wc * p_c + t_wc);
                    }
                }
            }
            eval_nodes.push_back(std::move(nd));
        }

        auto pose_err = [](const Eigen::Matrix4f& T_est, const Eigen::Matrix4f& T_gt,
                           float& out_dt_mm, float& out_dr_deg) {
            const Eigen::Matrix4f E = T_est * T_gt.inverse();
            out_dt_mm = E.block<3, 1>(0, 3).norm() * 1000.0f;
            const float tr = std::clamp((E.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
            out_dr_deg = std::acos(tr) * 180.0f / kPiF;
        };

        auto make_perturbation = [](float dt_m, float dr_deg, size_t seed_idx) -> Eigen::Matrix4f {
            const float a = static_cast<float>(seed_idx) * 1.6180339f;
            Eigen::Vector3f t_dir(std::cos(a), std::sin(a * 0.7f), std::cos(a * 1.3f));
            if (t_dir.norm() < 1e-4f) t_dir = Eigen::Vector3f(1, 0, 0);
            t_dir.normalize();
            Eigen::Vector3f r_axis(std::sin(a * 1.1f), std::cos(a * 0.9f), std::sin(a * 0.5f));
            if (r_axis.norm() < 1e-4f) r_axis = Eigen::Vector3f(0, 1, 0);
            r_axis.normalize();
            Eigen::Matrix4f P = Eigen::Matrix4f::Identity();
            P.block<3, 3>(0, 0) = Eigen::AngleAxisf(dr_deg * kPiF / 180.0f, r_axis).toRotationMatrix();
            P.block<3, 1>(0, 3) = t_dir * dt_m;
            return P;
        };

        struct EvalPair {
            std::string pair_type;  // "seq" or "loop"
            size_t src_idx = 0;
            size_t dst_idx = 0;
            float covis = 0.0f;
        };
        std::vector<EvalPair> seq_pairs;
        for (size_t k = 1; k < cached_kfs.size(); ++k) {
            const float covis = PoseGraph::ComputeCovisibilityRatio(eval_nodes[k - 1], eval_nodes[k]);
            seq_pairs.push_back({"seq", k - 1, k, covis});
        }

        // Build loop-closure pairs using LoopClosureIcpRefiner's candidate selection criteria
        std::vector<EvalPair> loop_pairs;
        const float loop_max_trans = (max_valid_depth > 2.50f || roi_diag > 2.60f)
            ? std::clamp(std::max(roi_diag * 0.18f, max_valid_depth * 0.20f),
                         LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM, 0.90f)
            : LoopClosureIcpRefiner::kDefaultMaxLoopTranslationM;
        const float loop_max_ang_rad = LoopClosureIcpRefiner::kDefaultMaxLoopAngleDeg * kPiF / 180.0f;
        const size_t min_sep = LoopClosureIcpRefiner::kDefaultMinLoopSeparation;
        for (size_t k = min_sep; k < cached_kfs.size(); ++k) {
            const Eigen::Vector3f t_curr = cached_kfs[k].T_wc.block<3, 1>(0, 3);
            const Eigen::Matrix3f R_curr = cached_kfs[k].T_wc.block<3, 3>(0, 0);
            size_t best_j = k;
            float best_covis = 0.0f;
            float best_dist = loop_max_trans;
            for (size_t j = 0; j + min_sep <= k; ++j) {
                const float dist = (t_curr - cached_kfs[j].T_wc.block<3, 1>(0, 3)).norm();
                if (dist > loop_max_trans) continue;
                const Eigen::Matrix3f R_rel = cached_kfs[j].T_wc.block<3, 3>(0, 0).transpose() * R_curr;
                const float tr = std::clamp((R_rel.trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
                if (std::acos(tr) > loop_max_ang_rad) continue;
                const float covis = 0.5f * (
                    PoseGraph::ComputeCovisibilityRatio(eval_nodes[j], eval_nodes[k]) +
                    PoseGraph::ComputeCovisibilityRatio(eval_nodes[k], eval_nodes[j]));
                if (covis >= LoopClosureIcpRefiner::kDefaultMinCovisibilityRatio &&
                    (covis > best_covis || (std::abs(covis - best_covis) < 0.05f && dist < best_dist))) {
                    best_covis = covis;
                    best_dist = dist;
                    best_j = j;
                }
            }
            if (best_j < k) {
                loop_pairs.push_back({"loop", best_j, k, best_covis});
            }
        }
        // Fallback for short scans (e.g. phone with 13 KFs): gather wider-baseline pairs (sep >= 4)
        if (loop_pairs.size() < 5 && cached_kfs.size() >= 6) {
            const size_t wide_sep = 4;
            for (size_t k = wide_sep; k < cached_kfs.size(); ++k) {
                size_t best_j = k;
                float best_covis = 0.0f;
                for (size_t j = 0; j + wide_sep <= k; ++j) {
                    const float dist = (cached_kfs[k].T_wc.block<3, 1>(0, 3) -
                                        cached_kfs[j].T_wc.block<3, 1>(0, 3)).norm();
                    if (dist > std::max(0.45f, loop_max_trans)) continue;
                    const float covis = 0.5f * (
                        PoseGraph::ComputeCovisibilityRatio(eval_nodes[j], eval_nodes[k]) +
                        PoseGraph::ComputeCovisibilityRatio(eval_nodes[k], eval_nodes[j]));
                    if (covis >= 0.30f && covis > best_covis) {
                        best_covis = covis;
                        best_j = j;
                    }
                }
                if (best_j < k) {
                    loop_pairs.push_back({"loop_wide", best_j, k, best_covis});
                }
            }
        }

        // Dump GT-pose term residual diagnostics for every sequential and loop pair
        std::ofstream gt_csv(fs::path(out_dir) / "icp_gt_diag.csv");
        gt_csv << "pair_type,src_idx,dst_idx,covis,baseline_mm,angle_deg,"
               << "depth_inliers,depth_rmse_mm,depth_signed_mean_mm,depth_dofs,"
               << "sift_raw,sift_inliers,sift_rmse_px,sift_dofs\n";
        auto dump_gt_diag = [&](const std::vector<EvalPair>& pairs, float corr_dist) {
            IcpConfig gt_cfg;
            gt_cfg.max_correspondence_dist_m = corr_dist;
            gt_cfg.use_plane_to_plane_gicp = (icp_gicp != 0);
            for (const auto& pr : pairs) {
                const Eigen::Matrix4f T_gt_ij =
                    cached_kfs[pr.src_idx].T_wc.inverse() * cached_kfs[pr.dst_idx].T_wc;
                const float base_mm = T_gt_ij.block<3, 1>(0, 3).norm() * 1000.0f;
                const float tr = std::clamp((T_gt_ij.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
                const float ang_deg = std::acos(tr) * 180.0f / kPiF;
                const IcpPairTermDiagnostics d =
                    EvaluateIcpTermsAtPose(clouds[pr.src_idx], clouds[pr.dst_idx], T_gt_ij, gt_cfg);
                gt_csv << pr.pair_type << "," << pr.src_idx << "," << pr.dst_idx << ","
                       << std::fixed << std::setprecision(3) << pr.covis << ","
                       << std::setprecision(2) << base_mm << "," << ang_deg << ","
                       << d.depth_inliers << "," << d.depth_rmse_mm << ","
                       << d.depth_signed_mean_mm << "," << d.depth_dofs << ","
                       << d.sift_raw_matches << "," << d.sift_inliers << ","
                       << d.sift_rmse_px << "," << d.sift_dofs << "\n";
            }
        };
        dump_gt_diag(seq_pairs, seq_cfg.max_correspondence_dist_m);
        dump_gt_diag(loop_pairs, std::max(0.10f, loop_max_trans));
        std::cout << "[ICP_EVAL] seq_pairs=" << seq_pairs.size()
                  << " loop_pairs=" << loop_pairs.size() << "\n";

        struct Regime {
            const char* name;
            const char* pair_group;   // "seq" or "loop"
            const char* pert_label;
            const char* variant;
            float pert_t_m;
            float pert_r_deg;
            float corr_dist_m;
            int max_iters;
            float prior_reg;
            bool enable_depth;
            bool use_gicp;
            bool enable_sift;
            double sift_weight;
            bool enable_ransac;
        };
        const float seq_cd = seq_cfg.max_correspondence_dist_m;
        const int seq_it = seq_cfg.max_iterations;
        const float seq_pr = seq_cfg.prior_translation_reg;
        const float loop_cd = std::max(0.12f, loop_max_trans);
        const std::vector<Regime> regimes = {
            // Sequential: unperturbed (0mm, 0deg)
            {"seq_0mm_depth_only",       "seq",  "0mm_0deg",   "depth_only",       0.000f, 0.0f, seq_cd, seq_it, seq_pr, true,  true, false, 0.0,  false},
            {"seq_0mm_sift_w1",          "seq",  "0mm_0deg",   "sift_only_w1",     0.000f, 0.0f, seq_cd, seq_it, seq_pr, false, true, true,  1.0,  false},
            {"seq_0mm_sift_w3",          "seq",  "0mm_0deg",   "sift_only_w3",     0.000f, 0.0f, seq_cd, seq_it, seq_pr, false, true, true,  3.0,  false},
            {"seq_0mm_sift_w10",         "seq",  "0mm_0deg",   "sift_only_w10",    0.000f, 0.0f, seq_cd, seq_it, seq_pr, false, true, true,  10.0, false},
            {"seq_0mm_sift_ransac",      "seq",  "0mm_0deg",   "sift_only_ransac", 0.000f, 0.0f, seq_cd, seq_it, seq_pr, false, true, true,  3.0,  true},
            {"seq_0mm_hybrid_w1",        "seq",  "0mm_0deg",   "hybrid_w1",        0.000f, 0.0f, seq_cd, seq_it, seq_pr, true,  true, true,  1.0,  false},
            {"seq_0mm_hybrid_w3",        "seq",  "0mm_0deg",   "hybrid_w3",        0.000f, 0.0f, seq_cd, seq_it, seq_pr, true,  true, true,  3.0,  false},
            {"seq_0mm_hybrid_w10",       "seq",  "0mm_0deg",   "hybrid_w10",       0.000f, 0.0f, seq_cd, seq_it, seq_pr, true,  true, true,  10.0, false},
            // Sequential: moderate drift (15mm, 1.5deg)
            {"seq_15mm_depth_only",      "seq",  "15mm_1.5deg","depth_only",       0.015f, 1.5f, seq_cd, seq_it, seq_pr, true,  true, false, 0.0,  false},
            {"seq_15mm_sift_w1",         "seq",  "15mm_1.5deg","sift_only_w1",     0.015f, 1.5f, seq_cd, seq_it, seq_pr, false, true, true,  1.0,  false},
            {"seq_15mm_sift_w3",         "seq",  "15mm_1.5deg","sift_only_w3",     0.015f, 1.5f, seq_cd, seq_it, seq_pr, false, true, true,  3.0,  false},
            {"seq_15mm_sift_w10",        "seq",  "15mm_1.5deg","sift_only_w10",    0.015f, 1.5f, seq_cd, seq_it, seq_pr, false, true, true,  10.0, false},
            {"seq_15mm_sift_ransac",     "seq",  "15mm_1.5deg","sift_only_ransac", 0.015f, 1.5f, seq_cd, seq_it, seq_pr, false, true, true,  3.0,  true},
            {"seq_15mm_hybrid_w1",       "seq",  "15mm_1.5deg","hybrid_w1",        0.015f, 1.5f, seq_cd, seq_it, seq_pr, true,  true, true,  1.0,  false},
            {"seq_15mm_hybrid_w3",       "seq",  "15mm_1.5deg","hybrid_w3",        0.015f, 1.5f, seq_cd, seq_it, seq_pr, true,  true, true,  3.0,  false},
            {"seq_15mm_hybrid_w10",      "seq",  "15mm_1.5deg","hybrid_w10",       0.015f, 1.5f, seq_cd, seq_it, seq_pr, true,  true, true,  10.0, false},
            // Sequential: larger drift (35mm, 3.5deg)
            {"seq_35mm_depth_only",      "seq",  "35mm_3.5deg","depth_only",       0.035f, 3.5f, 0.12f,  10,     0.015f, true,  true, false, 0.0,  false},
            {"seq_35mm_sift_w1",         "seq",  "35mm_3.5deg","sift_only_w1",     0.035f, 3.5f, 0.12f,  10,     0.015f, false, true, true,  1.0,  false},
            {"seq_35mm_sift_w3",         "seq",  "35mm_3.5deg","sift_only_w3",     0.035f, 3.5f, 0.12f,  10,     0.015f, false, true, true,  3.0,  false},
            {"seq_35mm_sift_w10",        "seq",  "35mm_3.5deg","sift_only_w10",    0.035f, 3.5f, 0.12f,  10,     0.015f, false, true, true,  10.0, false},
            {"seq_35mm_sift_ransac",     "seq",  "35mm_3.5deg","sift_only_ransac", 0.035f, 3.5f, 0.12f,  10,     0.015f, false, true, true,  3.0,  true},
            {"seq_35mm_hybrid_w1",       "seq",  "35mm_3.5deg","hybrid_w1",        0.035f, 3.5f, 0.12f,  10,     0.015f, true,  true, true,  1.0,  false},
            {"seq_35mm_hybrid_w3",       "seq",  "35mm_3.5deg","hybrid_w3",        0.035f, 3.5f, 0.12f,  10,     0.015f, true,  true, true,  3.0,  false},
            {"seq_35mm_hybrid_w10",      "seq",  "35mm_3.5deg","hybrid_w10",       0.035f, 3.5f, 0.12f,  10,     0.015f, true,  true, true,  10.0, false},
            {"seq_35mm_hybrid_w3_ransac","seq",  "35mm_3.5deg","hybrid_w3_ransac", 0.035f, 3.5f, 0.12f,  10,     0.015f, true,  true, true,  3.0,  true},
            // Loop-closure pairs: unperturbed (0mm, 0deg)
            {"loop_0mm_depth_only",      "loop", "0mm_0deg",   "depth_only",       0.000f, 0.0f, loop_cd, 10,    0.015f, true,  true, false, 0.0,  false},
            {"loop_0mm_sift_w1",         "loop", "0mm_0deg",   "sift_only_w1",     0.000f, 0.0f, loop_cd, 10,    0.015f, false, true, true,  1.0,  false},
            {"loop_0mm_sift_w3",         "loop", "0mm_0deg",   "sift_only_w3",     0.000f, 0.0f, loop_cd, 10,    0.015f, false, true, true,  3.0,  false},
            {"loop_0mm_sift_w10",        "loop", "0mm_0deg",   "sift_only_w10",    0.000f, 0.0f, loop_cd, 10,    0.015f, false, true, true,  10.0, false},
            {"loop_0mm_sift_ransac",     "loop", "0mm_0deg",   "sift_only_ransac", 0.000f, 0.0f, loop_cd, 10,    0.015f, false, true, true,  3.0,  true},
            {"loop_0mm_hybrid_w1",       "loop", "0mm_0deg",   "hybrid_w1",        0.000f, 0.0f, loop_cd, 10,    0.015f, true,  true, true,  1.0,  true},
            {"loop_0mm_hybrid_w3",       "loop", "0mm_0deg",   "hybrid_w3",        0.000f, 0.0f, loop_cd, 10,    0.015f, true,  true, true,  3.0,  true},
            {"loop_0mm_hybrid_w10",      "loop", "0mm_0deg",   "hybrid_w10",       0.000f, 0.0f, loop_cd, 10,    0.015f, true,  true, true,  10.0, true},
            // Loop-closure pairs: moderate drift (35mm, 3.5deg)
            {"loop_35mm_depth_only",     "loop", "35mm_3.5deg","depth_only",       0.035f, 3.5f, loop_cd, 10,    0.015f, true,  true, false, 0.0,  false},
            {"loop_35mm_sift_w1",        "loop", "35mm_3.5deg","sift_only_w1",     0.035f, 3.5f, loop_cd, 10,    0.015f, false, true, true,  1.0,  false},
            {"loop_35mm_sift_w3",        "loop", "35mm_3.5deg","sift_only_w3",     0.035f, 3.5f, loop_cd, 10,    0.015f, false, true, true,  3.0,  false},
            {"loop_35mm_sift_w10",       "loop", "35mm_3.5deg","sift_only_w10",    0.035f, 3.5f, loop_cd, 10,    0.015f, false, true, true,  10.0, false},
            {"loop_35mm_sift_ransac",    "loop", "35mm_3.5deg","sift_only_ransac", 0.035f, 3.5f, loop_cd, 10,    0.015f, false, true, true,  3.0,  true},
            {"loop_35mm_hybrid_w1",      "loop", "35mm_3.5deg","hybrid_w1",        0.035f, 3.5f, loop_cd, 10,    0.015f, true,  true, true,  1.0,  true},
            {"loop_35mm_hybrid_w3",      "loop", "35mm_3.5deg","hybrid_w3",        0.035f, 3.5f, loop_cd, 10,    0.015f, true,  true, true,  3.0,  true},
            {"loop_35mm_hybrid_w10",     "loop", "35mm_3.5deg","hybrid_w10",       0.035f, 3.5f, loop_cd, 10,    0.015f, true,  true, true,  10.0, true},
            // Loop-closure pairs: large drift (80mm, 6.0deg)
            {"loop_80mm_depth_only",     "loop", "80mm_6.0deg","depth_only",       0.080f, 6.0f, std::max(0.18f, loop_cd), 10, 0.015f, true,  true, false, 0.0,  false},
            {"loop_80mm_sift_w1",        "loop", "80mm_6.0deg","sift_only_w1",     0.080f, 6.0f, std::max(0.18f, loop_cd), 10, 0.015f, false, true, true,  1.0,  false},
            {"loop_80mm_sift_w3",        "loop", "80mm_6.0deg","sift_only_w3",     0.080f, 6.0f, std::max(0.18f, loop_cd), 10, 0.015f, false, true, true,  3.0,  false},
            {"loop_80mm_sift_w10",       "loop", "80mm_6.0deg","sift_only_w10",    0.080f, 6.0f, std::max(0.18f, loop_cd), 10, 0.015f, false, true, true,  10.0, false},
            {"loop_80mm_sift_ransac",    "loop", "80mm_6.0deg","sift_only_ransac", 0.080f, 6.0f, std::max(0.18f, loop_cd), 10, 0.015f, false, true, true,  3.0,  true},
            {"loop_80mm_hybrid_w1",      "loop", "80mm_6.0deg","hybrid_w1",        0.080f, 6.0f, std::max(0.18f, loop_cd), 10, 0.015f, true,  true, true,  1.0,  true},
            {"loop_80mm_hybrid_w3",      "loop", "80mm_6.0deg","hybrid_w3",        0.080f, 6.0f, std::max(0.18f, loop_cd), 10, 0.015f, true,  true, true,  3.0,  true},
            {"loop_80mm_hybrid_w10",     "loop", "80mm_6.0deg","hybrid_w10",       0.080f, 6.0f, std::max(0.18f, loop_cd), 10, 0.015f, true,  true, true,  10.0, true},
        };

        std::ofstream icp_csv(fs::path(out_dir) / "icp_eval.csv");
        icp_csv << "pair_group,pair_type,pert_label,variant,regime,src_idx,dst_idx,valid_i,valid_j,"
                << "converged,accepted,inliers,sift_raw,sift_inliers,dofs,depth_dofs,sift_dofs,"
                << "init_rmse_mm,final_rmse_mm,init_sift_px,final_sift_px,same_gate_ratio,sift_same_gate_ratio,"
                << "err_t_before_mm,err_t_after_mm,err_r_before_deg,err_r_after_deg,"
                << "delta_t_mm,delta_r_deg,est_scale,has_step_cmp,"
                << "depth_step_t_mm,depth_step_r_deg,sift_step_t_mm,sift_step_r_deg,step_t_cos,step_r_cos\n";

        for (const auto& reg : regimes) {
            const bool is_loop_group = (std::string(reg.pair_group) == "loop");
            const auto& pairs = is_loop_group ? loop_pairs : seq_pairs;
            if (pairs.empty()) continue;

            int total_pairs = 0, converged = 0, accepted_cnt = 0, improved_t = 0, improved_r = 0;
            std::vector<float> rmses, ratios, dt_before, dt_after, dr_before, dr_after, sift_pxs;
            std::vector<int> dofs_list, inliers_list, sift_inls_list;

            for (size_t pidx = 0; pidx < pairs.size(); ++pidx) {
                const auto& pr = pairs[pidx];
                ++total_pairs;
                const Eigen::Matrix4f T_gt_ij =
                    cached_kfs[pr.src_idx].T_wc.inverse() * cached_kfs[pr.dst_idx].T_wc;
                const Eigen::Matrix4f P = (reg.pert_t_m > 0.0f || reg.pert_r_deg > 0.0f)
                    ? make_perturbation(reg.pert_t_m, reg.pert_r_deg, pr.dst_idx * 31u + pr.src_idx + 1u)
                    : Eigen::Matrix4f::Identity();
                const Eigen::Matrix4f T_prior = P * T_gt_ij;

                IcpConfig cfg;
                cfg.enable_depth_term = reg.enable_depth;
                cfg.max_correspondence_dist_m = reg.corr_dist_m;
                const float eff_prior_reg = (icp_prior_reg_override >= 0.0f)
                    ? icp_prior_reg_override
                    : reg.prior_reg;
                cfg.prior_translation_reg = eff_prior_reg;
                cfg.prior_rotation_reg = eff_prior_reg;
                if (icp_degen_weight_override >= 0.0f) {
                    cfg.degenerate_prior_weight = static_cast<double>(icp_degen_weight_override);
                }
                cfg.enable_relative_depth_scale = (icp_rel_scale != 0);
                cfg.prior_scale_reg = static_cast<double>(icp_scale_reg);
                cfg.sift_reproj_weight = reg.sift_weight;
                cfg.max_iterations = reg.max_iters;
                cfg.use_plane_to_plane_gicp = reg.use_gicp;
                cfg.use_ceres_solver = (icp_solver != "legacy");
                cfg.ceres_use_cauchy_loss = (icp_cauchy != 0);
                cfg.enable_sift_visual_term = reg.enable_sift;
                cfg.enable_sift_ransac = reg.enable_ransac;
                cfg.use_ac_ransac = (ac_ransac != 0);

                const IcpRefinementResult res = RefineRelativePoseProjectiveIcp(
                    clouds[pr.src_idx], clouds[pr.dst_idx], T_prior, cfg);

                float et0 = 0.0f, er0 = 0.0f, et1 = 0.0f, er1 = 0.0f;
                pose_err(T_prior, T_gt_ij, et0, er0);
                pose_err(res.T_ij, T_gt_ij, et1, er1);

                bool acc = false;
                if (res.converged) {
                    ++converged;
                    rmses.push_back(res.rmse_m * 1000.0f);
                    ratios.push_back(res.same_gate_rmse_ratio);
                    dofs_list.push_back(res.well_constrained_dofs);
                    inliers_list.push_back(res.inlier_count);
                    sift_inls_list.push_back(res.sift_inlier_count);
                    sift_pxs.push_back(res.sift_reproj_rmse_px);
                    dt_before.push_back(et0);
                    dt_after.push_back(et1);
                    dr_before.push_back(er0);
                    dr_after.push_back(er1);
                    if (et1 < et0) ++improved_t;
                    if (er1 < er0) ++improved_r;

                    if (is_loop_group) {
                        const float d_max_dt = std::min(loop_max_trans, 0.05f);
                        const float d_max_dr = 8.0f;
                        const float s_max_dt = std::min(loop_max_trans, seq_cfg.loop_sift_max_delta_translation_m);
                        const float s_max_dr = seq_cfg.loop_sift_max_delta_rotation_deg;
                        const bool depth_ok = reg.enable_depth &&
                              res.inlier_count >= 60 &&
                              res.well_constrained_dofs >= 2 &&
                              res.rmse_m <= 0.015f &&
                              res.same_gate_rmse_ratio < 0.75f &&
                              res.delta_translation_m <= d_max_dt &&
                              res.delta_rotation_deg <= d_max_dr;
                        const bool d_non_reg = !reg.enable_depth ||
                              (res.inlier_count >= seq_cfg.sift_verified_min_depth_inliers &&
                               res.same_gate_rmse_ratio <= seq_cfg.sift_verified_max_depth_ratio);
                        const bool sift_ok = reg.enable_sift &&
                              (!reg.enable_depth || seq_cfg.enable_sift_verified_acceptance) &&
                              res.sift_inlier_count >= seq_cfg.loop_min_sift_inliers &&
                              res.well_constrained_dofs >= 2 &&
                              res.sift_well_constrained_dofs >= 2 &&
                              res.sift_reproj_rmse_px <= seq_cfg.loop_max_sift_rmse_px &&
                              res.sift_same_gate_rmse_ratio < 0.75f &&
                              (res.initial_sift_reproj_rmse_px - res.sift_reproj_rmse_px) >= seq_cfg.min_sift_rmse_drop_px &&
                              d_non_reg &&
                              res.delta_translation_m <= s_max_dt &&
                              res.delta_rotation_deg <= s_max_dr;
                        acc = depth_ok || sift_ok;
                    } else {
                        const bool ok_delta =
                              res.delta_translation_m <= seq_cfg.max_delta_translation_m &&
                              res.delta_rotation_deg <= seq_cfg.max_delta_rotation_deg;
                        const bool depth_ok = reg.enable_depth &&
                              res.inlier_count >= seq_cfg.min_inliers &&
                              res.well_constrained_dofs >= seq_cfg.min_well_constrained_dofs &&
                              res.rmse_m < seq_cfg.max_rmse_m &&
                              res.same_gate_rmse_ratio < seq_cfg.max_same_gate_rmse_ratio;
                        const bool d_non_reg = !reg.enable_depth ||
                              (res.inlier_count >= seq_cfg.sift_verified_min_depth_inliers &&
                               res.same_gate_rmse_ratio <= seq_cfg.sift_verified_max_depth_ratio);
                        const bool sift_ok = reg.enable_sift &&
                              (!reg.enable_depth || seq_cfg.enable_sift_verified_acceptance) &&
                              res.sift_inlier_count >= seq_cfg.min_sift_seq_inliers &&
                              res.well_constrained_dofs >= seq_cfg.min_well_constrained_dofs &&
                              res.sift_well_constrained_dofs >= 2 &&
                              res.sift_reproj_rmse_px < seq_cfg.max_sift_rmse_px &&
                              res.sift_same_gate_rmse_ratio < seq_cfg.max_same_gate_rmse_ratio &&
                              (res.initial_sift_reproj_rmse_px - res.sift_reproj_rmse_px) >= seq_cfg.min_sift_rmse_drop_px &&
                              d_non_reg;
                        acc = ok_delta && (depth_ok || sift_ok);
                    }
                    if (acc) ++accepted_cnt;
                }

                icp_csv << reg.pair_group << "," << pr.pair_type << ","
                        << reg.pert_label << "," << reg.variant << "," << reg.name << ","
                        << pr.src_idx << "," << pr.dst_idx << ","
                        << clouds[pr.src_idx].valid_count << "," << clouds[pr.dst_idx].valid_count << ","
                        << (res.converged ? 1 : 0) << "," << (acc ? 1 : 0) << ","
                        << res.inlier_count << "," << res.sift_raw_matches << "," << res.sift_inlier_count << ","
                        << res.well_constrained_dofs << "," << res.depth_well_constrained_dofs << ","
                        << res.sift_well_constrained_dofs << ","
                        << std::fixed << std::setprecision(2)
                        << (res.initial_rmse_m * 1000.0f) << "," << (res.rmse_m * 1000.0f) << ","
                        << res.initial_sift_reproj_rmse_px << "," << res.sift_reproj_rmse_px << ","
                        << std::setprecision(3) << res.same_gate_rmse_ratio << ","
                        << res.sift_same_gate_rmse_ratio << ","
                        << std::setprecision(2) << et0 << "," << et1 << ","
                        << er0 << "," << er1 << ","
                        << (res.delta_translation_m * 1000.0f) << "," << res.delta_rotation_deg << ","
                        << std::setprecision(4) << res.estimated_source_scale << ","
                        << (res.has_term_step_comparison ? 1 : 0) << ","
                        << std::setprecision(2) << res.depth_step_t_mm << "," << res.depth_step_r_deg << ","
                        << res.sift_step_t_mm << "," << res.sift_step_r_deg << ","
                        << std::setprecision(3) << res.depth_sift_step_t_cos << "," << res.depth_sift_step_r_cos << "\n";
            }

            auto med_f = [](std::vector<float> v) -> float {
                if (v.empty()) return 0.0f;
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            auto med_i = [](std::vector<int> v) -> int {
                if (v.empty()) return 0;
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };

            std::cout << "[ICP_EVAL] " << reg.name
                      << " pairs=" << total_pairs
                      << " conv=" << converged
                      << " acc=" << accepted_cnt
                      << " med_inl=" << med_i(inliers_list)
                      << " med_sift=" << med_i(sift_inls_list)
                      << "(" << std::fixed << std::setprecision(2) << med_f(sift_pxs) << "px)"
                      << " med_dofs=" << med_i(dofs_list)
                      << " med_rmse=" << med_f(rmses) << "mm"
                      << " med_ratio=" << std::setprecision(3) << med_f(ratios)
                      << " err_t=" << std::setprecision(2) << med_f(dt_before) << "->" << med_f(dt_after) << "mm"
                      << " (imp=" << improved_t << "/" << converged << ")"
                      << " err_r=" << med_f(dr_before) << "->" << med_f(dr_after) << "deg"
                      << " (imp=" << improved_r << "/" << converged << ")\n";
        }
        return 0;
    }

    const auto global_opt = pipeline.RunGlobalOptimizationAndReintegrate(respect_cache_cap);
    if (global_opt.ran) {
        std::cout << "PoseGraph opt: converged=" << global_opt.converged
                  << " loops=" << global_opt.num_loop_closures
                  << " max_corr=" << (global_opt.max_pose_correction_m * 1000.0f) << " mm"
                  << " max_scale_corr=" << global_opt.max_scale_correction_pct << "%\n";
        if (global_opt.reintegrated) {
            std::cout << "Re-integrated " << global_opt.cached_keyframes << " keyframes with optimized poses.\n";
        } else if (respect_cache_cap && global_opt.uncached_keyframes > 0) {
            std::cout << "Skipped re-integration because uncached_kfs=" << global_opt.uncached_keyframes << " (> 0)\n";
        }
    }

    // Export structured ICP edge log (every SeqICP & LoopICP evaluation during the scan)
    {
        const auto icp_logs = loop_refiner.GetIcpEdgeLogs();
        std::ofstream edge_csv(fs::path(out_dir) / "icp_edges_log.csv");
        edge_csv << "edge_type,src_idx,dst_idx,covis,accepted,converged,reason,"
                 << "inliers,sift_raw,sift_inliers,dofs,depth_dofs,sift_dofs,"
                 << "init_rmse_mm,final_rmse_mm,init_sift_px,final_sift_px,"
                 << "same_gate_ratio,sift_same_gate_ratio,delta_t_mm,delta_r_deg,"
                 << "est_scale,has_step_cmp,depth_step_t_mm,depth_step_r_deg,"
                 << "sift_step_t_mm,sift_step_r_deg,step_t_cos,step_r_cos\n";
        int seq_tot = 0, seq_acc = 0, loop_tot = 0, loop_acc = 0;
        for (const auto& e : icp_logs) {
            if (e.is_loop) {
                ++loop_tot;
                if (e.accepted) ++loop_acc;
            } else {
                ++seq_tot;
                if (e.accepted) ++seq_acc;
            }
            const auto& r = e.result;
            edge_csv << (e.is_loop ? "loop" : "seq") << ","
                     << e.source_idx << "," << e.target_idx << ","
                     << std::fixed << std::setprecision(3) << e.covisibility << ","
                     << (e.accepted ? 1 : 0) << "," << (r.converged ? 1 : 0) << "," << e.reason << ","
                     << r.inlier_count << "," << r.sift_raw_matches << "," << r.sift_inlier_count << ","
                     << r.well_constrained_dofs << "," << r.depth_well_constrained_dofs << ","
                     << r.sift_well_constrained_dofs << ","
                     << std::setprecision(2) << (r.initial_rmse_m * 1000.0f) << ","
                     << (r.rmse_m * 1000.0f) << ","
                     << r.initial_sift_reproj_rmse_px << "," << r.sift_reproj_rmse_px << ","
                     << std::setprecision(3) << r.same_gate_rmse_ratio << ","
                     << r.sift_same_gate_rmse_ratio << ","
                     << std::setprecision(2) << (r.delta_translation_m * 1000.0f) << ","
                     << r.delta_rotation_deg << ","
                     << std::setprecision(4) << r.estimated_source_scale << ","
                     << (r.has_term_step_comparison ? 1 : 0) << ","
                     << std::setprecision(2) << r.depth_step_t_mm << "," << r.depth_step_r_deg << ","
                     << r.sift_step_t_mm << "," << r.sift_step_r_deg << ","
                     << std::setprecision(3) << r.depth_sift_step_t_cos << "," << r.depth_sift_step_r_cos << "\n";
        }
        std::cout << "[ICP_EDGES] seq=" << seq_acc << "/" << seq_tot
                  << " loop=" << loop_acc << "/" << loop_tot << "\n";
    }

    // Export trajectory evaluation (ATE & RPE of input VIO poses vs final optimized poses against GT)
    {
        std::ofstream traj_csv(fs::path(out_dir) / "trajectory_eval.csv");
        traj_csv << "kf_idx,frame_id,ate_in_t_mm,ate_in_r_deg,ate_opt_t_mm,ate_opt_r_deg,"
                 << "rpe_in_t_mm,rpe_in_r_deg,rpe_opt_t_mm,rpe_opt_r_deg\n";
        auto pose_err_tr = [](const Eigen::Matrix4f& T_est, const Eigen::Matrix4f& T_gt,
                              float& out_t_mm, float& out_r_deg) {
            const Eigen::Matrix4f E = T_est * T_gt.inverse();
            out_t_mm = E.block<3, 1>(0, 3).norm() * 1000.0f;
            const float tr = std::clamp((E.block<3, 3>(0, 0).trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
            out_r_deg = std::acos(tr) * 180.0f / kPiF;
        };
        std::vector<Eigen::Matrix4f> opt_poses_cv;
        opt_poses_cv.reserve(accepted_packets.size());
        for (size_t k = 0; k < accepted_packets.size(); ++k) {
            Eigen::Matrix4f T_opt = initial_input_poses_cv[k];
            pose_graph.GetOptimizedPose(accepted_packets[k].frame_id, T_opt);
            opt_poses_cv.push_back(T_opt);
        }
        double ate_in_t_sq = 0.0, ate_opt_t_sq = 0.0;
        double ate_in_r_sq = 0.0, ate_opt_r_sq = 0.0;
        double rpe_in_t_sq = 0.0, rpe_opt_t_sq = 0.0;
        double rpe_in_r_sq = 0.0, rpe_opt_r_sq = 0.0;
        int n_ate = 0, n_rpe = 0;
        for (size_t k = 0; k < accepted_packets.size(); ++k) {
            float ate_in_t = 0.0f, ate_in_r = 0.0f, ate_opt_t = 0.0f, ate_opt_r = 0.0f;
            pose_err_tr(initial_input_poses_cv[k], accepted_meta[k].T_wc_cv, ate_in_t, ate_in_r);
            pose_err_tr(opt_poses_cv[k], accepted_meta[k].T_wc_cv, ate_opt_t, ate_opt_r);
            ate_in_t_sq += ate_in_t * ate_in_t;
            ate_opt_t_sq += ate_opt_t * ate_opt_t;
            ate_in_r_sq += ate_in_r * ate_in_r;
            ate_opt_r_sq += ate_opt_r * ate_opt_r;
            ++n_ate;

            float rpe_in_t = 0.0f, rpe_in_r = 0.0f, rpe_opt_t = 0.0f, rpe_opt_r = 0.0f;
            if (k > 0) {
                const Eigen::Matrix4f T_gt_rel =
                    accepted_meta[k - 1].T_wc_cv.inverse() * accepted_meta[k].T_wc_cv;
                const Eigen::Matrix4f T_in_rel =
                    initial_input_poses_cv[k - 1].inverse() * initial_input_poses_cv[k];
                const Eigen::Matrix4f T_opt_rel =
                    opt_poses_cv[k - 1].inverse() * opt_poses_cv[k];
                pose_err_tr(T_in_rel, T_gt_rel, rpe_in_t, rpe_in_r);
                pose_err_tr(T_opt_rel, T_gt_rel, rpe_opt_t, rpe_opt_r);
                rpe_in_t_sq += rpe_in_t * rpe_in_t;
                rpe_opt_t_sq += rpe_opt_t * rpe_opt_t;
                rpe_in_r_sq += rpe_in_r * rpe_in_r;
                rpe_opt_r_sq += rpe_opt_r * rpe_opt_r;
                ++n_rpe;
            }
            traj_csv << k << "," << accepted_packets[k].frame_id << ","
                     << std::fixed << std::setprecision(3)
                     << ate_in_t << "," << ate_in_r << "," << ate_opt_t << "," << ate_opt_r << ","
                     << rpe_in_t << "," << rpe_in_r << "," << rpe_opt_t << "," << rpe_opt_r << "\n";
        }
        const double ate_in_t_rmse = std::sqrt(ate_in_t_sq / std::max(1, n_ate));
        const double ate_opt_t_rmse = std::sqrt(ate_opt_t_sq / std::max(1, n_ate));
        const double ate_in_r_rmse = std::sqrt(ate_in_r_sq / std::max(1, n_ate));
        const double ate_opt_r_rmse = std::sqrt(ate_opt_r_sq / std::max(1, n_ate));
        const double rpe_in_t_rmse = std::sqrt(rpe_in_t_sq / std::max(1, n_rpe));
        const double rpe_opt_t_rmse = std::sqrt(rpe_opt_t_sq / std::max(1, n_rpe));
        const double rpe_in_r_rmse = std::sqrt(rpe_in_r_sq / std::max(1, n_rpe));
        const double rpe_opt_r_rmse = std::sqrt(rpe_opt_r_sq / std::max(1, n_rpe));
        std::cout << "[TRAJ_EVAL] ATE_t=" << std::fixed << std::setprecision(2)
                  << ate_in_t_rmse << "->" << ate_opt_t_rmse << "mm"
                  << " ATE_r=" << ate_in_r_rmse << "->" << ate_opt_r_rmse << "deg"
                  << " RPE_t=" << rpe_in_t_rmse << "->" << rpe_opt_t_rmse << "mm"
                  << " RPE_r=" << rpe_in_r_rmse << "->" << rpe_opt_r_rmse << "deg\n";
    }

    const auto t_raw_extract_start = std::chrono::steady_clock::now();
    auto raw_mesh = tsdf.ExtractTriangleMesh();
    const double raw_extract_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_raw_extract_start).count();
    if (raw_mesh) {
        auto [cids, ccnts, careas] = raw_mesh->ClusterConnectedTriangles();
        const MeshWatertightStats raw_topo = InspectMeshTopology(*raw_mesh);
        std::cout << "Raw mesh (" << extractor_str << "): verts=" << raw_mesh->vertices_.size()
                  << " tris=" << raw_mesh->triangles_.size()
                  << " clusters=" << ccnts.size()
                  << " non_manifold=" << raw_topo.non_manifold_edge_count
                  << " boundary=" << raw_topo.boundary_edge_count
                  << " extract_ms=" << std::fixed << std::setprecision(1) << raw_extract_ms << "\n";
        if (save_raw_mesh) {
            open3d::io::WriteTriangleMesh((fs::path(out_dir) / "raw_mesh.obj").string(), *raw_mesh, true, false, true, true);
            SaveRawMeshBinary((fs::path(out_dir) / "raw_mesh.psms").string(), *raw_mesh);
        }
    }

    const std::string glb_path = (fs::path(out_dir) / "model.glb").string();
    const std::string obj_path = (fs::path(out_dir) / "model.obj").string();
    const std::string raw_psms_path = save_raw_mesh
        ? (fs::path(out_dir) / "raw_mesh.psms").string()
        : std::string();
    const auto t_exp0 = std::chrono::steady_clock::now();
    const MeshExportResult exp_res = tsdf.ExtractAndExportMesh(
        glb_path,
        obj_path,
        TsdfVolumeManager::kDefaultMaxMeshTriangles,
        raw_psms_path,
        pipeline.GetCachedMetricKeyframes().empty() ? nullptr : &pipeline.GetCachedMetricKeyframes());
    const double exp_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_exp0).count();
    std::cout << "Post-processed export: success=" << exp_res.success
              << " verts=" << exp_res.vertex_count
              << " tris=" << exp_res.triangle_count
              << " watertight=" << exp_res.is_watertight
              << " boundary_edges=" << exp_res.boundary_edge_count
              << " time_ms=" << std::fixed << std::setprecision(1) << exp_ms
              << " err=\"" << exp_res.error_message << "\"\n";

    return exp_res.success ? 0 : 2;
}

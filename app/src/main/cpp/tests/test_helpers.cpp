#include "test_helpers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace pocketscan {

void MockYuvImage::AllocateI420(int w, int h, int pad_bytes) {
    width = w;
    height = h;
    y_stride = w + pad_bytes;
    uv_stride = (w + 1) / 2 + pad_bytes;
    uv_pixel_stride = 1;
    y_plane.resize(static_cast<size_t>(y_stride * h), 0);
    u_plane.resize(static_cast<size_t>(uv_stride * ((h + 1) / 2)), 128);
    v_plane.resize(static_cast<size_t>(uv_stride * ((h + 1) / 2)), 128);

    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            y_plane[static_cast<size_t>(r * y_stride + c)] =
                static_cast<uint8_t>((r * 5 + c * 3) & 0xFF);
        }
    }
    for (int r = 0; r < (h + 1) / 2; ++r) {
        for (int c = 0; c < (w + 1) / 2; ++c) {
            u_plane[static_cast<size_t>(r * uv_stride + c)] =
                static_cast<uint8_t>(40 + ((r * 7 + c * 11) % 180));
            v_plane[static_cast<size_t>(r * uv_stride + c)] =
                static_cast<uint8_t>(30 + ((r * 13 + c * 5) % 190));
        }
    }
}

std::vector<Eigen::Vector4f> CreateMockPointCloud(int count, float confidence) {
    std::vector<Eigen::Vector4f> pts;
    pts.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const float angle = static_cast<float>(i) * 0.2f;
        pts.emplace_back(
            0.1f * std::cos(angle),
            0.1f * std::sin(angle),
            -0.5f - 0.01f * static_cast<float>(i % 5),
            confidence);
    }
    return pts;
}

std::filesystem::path GetTableSceneDir() {
#ifdef POCKETSCAN_TEST_DATA_DIR
    std::filesystem::path configured(POCKETSCAN_TEST_DATA_DIR);
    if (std::filesystem::exists(configured / "calibration.txt")) {
        return configured;
    }
#endif
    for (const auto& candidate : {
             std::filesystem::path("data/table_scene"),
             std::filesystem::path("../data/table_scene"),
             std::filesystem::path("../../../../data/table_scene")}) {
        if (std::filesystem::exists(candidate / "calibration.txt")) {
            return std::filesystem::canonical(candidate);
        }
    }
    return {};
}

std::filesystem::path GetModelsDir() {
#ifdef POCKETSCAN_MODELS_DIR
    std::filesystem::path configured(POCKETSCAN_MODELS_DIR);
    if (std::filesystem::exists(configured / "depth_anything_v2_small_fp16.tflite")) {
        return configured;
    }
#endif
    for (const auto& candidate : {
             std::filesystem::path("app/src/main/assets/models"),
             std::filesystem::path("../app/src/main/assets/models"),
             std::filesystem::path("../../../../app/src/main/assets/models")}) {
        if (std::filesystem::exists(candidate / "depth_anything_v2_small_fp16.tflite")) {
            return std::filesystem::canonical(candidate);
        }
    }
    return {};
}

bool LoadTableSceneCalibration(const std::filesystem::path& scene_dir, Intrinsics& out_intrinsics) {
    std::ifstream ifs(scene_dir / "calibration.txt");
    if (!ifs.is_open()) {
        return false;
    }
    if (!(ifs >> out_intrinsics.fx >> out_intrinsics.fy >> out_intrinsics.cx >> out_intrinsics.cy)) {
        return false;
    }
    return true;
}

std::vector<TableSceneFrameEntry> LoadTableSceneRgbManifest(
    const std::filesystem::path& scene_dir,
    size_t max_entries) {
    std::vector<TableSceneFrameEntry> entries;
    std::ifstream ifs(scene_dir / "rgb.txt");
    if (!ifs.is_open()) {
        return entries;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        TableSceneFrameEntry entry;
        if (iss >> entry.timestamp_sec >> entry.relative_rgb_path) {
            entry.timestamp_ns = static_cast<int64_t>(std::llround(entry.timestamp_sec * 1e9));
            entries.push_back(std::move(entry));
            if (max_entries > 0 && entries.size() >= max_entries) {
                break;
            }
        }
    }
    return entries;
}

std::vector<TableScenePoseEntry> LoadTableScenePoses(
    const std::filesystem::path& scene_dir) {
    std::vector<TableScenePoseEntry> entries;
    std::ifstream ifs(scene_dir / "poses.txt");
    if (!ifs.is_open()) {
        return entries;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        TableScenePoseEntry e;
        if (!(iss >> e.orig_idx >> e.timestamp_sec >> e.relative_rgb_path >> e.sharpness)) {
            continue;
        }
        bool ok = true;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                if (!(iss >> e.T_wc_cv(r, c))) {
                    ok = false;
                }
            }
        }
        if (!ok) {
            continue;
        }
        e.timestamp_ns = static_cast<int64_t>(std::llround(e.timestamp_sec * 1e9));
        entries.push_back(std::move(e));
    }
    return entries;
}

bool LoadTableSceneRoiBox(
    const std::filesystem::path& scene_dir,
    Eigen::AlignedBox3f& out_roi) {
    std::ifstream ifs(scene_dir / "roi_box.txt");
    if (!ifs.is_open()) {
        return false;
    }
    float x0 = 0.0f, y0 = 0.0f, z0 = 0.0f, x1 = 0.0f, y1 = 0.0f, z1 = 0.0f;
    if (!(ifs >> x0 >> y0 >> z0 >> x1 >> y1 >> z1)) {
        return false;
    }
    out_roi = Eigen::AlignedBox3f(
        Eigen::Vector3f(std::min(x0, x1), std::min(y0, y1), std::min(z0, z1)),
        Eigen::Vector3f(std::max(x0, x1), std::max(y0, y1), std::max(z0, z1)));
    return true;
}

std::vector<Eigen::Vector4f> LoadTableSceneSparsePoints(
    const std::filesystem::path& scene_dir,
    const std::string& relative_rgb_path) {
    std::vector<Eigen::Vector4f> pts;
    const std::string stem = std::filesystem::path(relative_rgb_path).stem().string();
    std::ifstream ifs(scene_dir / "sparse_points" / (stem + ".txt"));
    if (!ifs.is_open()) {
        return pts;
    }
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    while (ifs >> x >> y >> z >> w) {
        pts.emplace_back(x, y, z, w);
    }
    return pts;
}

bool LoadNpyFloat32Points3D(
    const std::filesystem::path& npy_path,
    std::vector<Eigen::Vector3f>& out_points) {
    out_points.clear();
    std::ifstream ifs(npy_path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }

    uint8_t prefix[8]{};
    if (!ifs.read(reinterpret_cast<char*>(prefix), 8)) {
        return false;
    }
    if (std::memcmp(prefix, "\x93NUMPY", 6) != 0) {
        return false;
    }
    const uint8_t major = prefix[6];
    uint32_t header_len = 0;
    if (major == 1) {
        uint8_t len_bytes[2]{};
        if (!ifs.read(reinterpret_cast<char*>(len_bytes), 2)) {
            return false;
        }
        header_len = static_cast<uint32_t>(len_bytes[0]) |
                     (static_cast<uint32_t>(len_bytes[1]) << 8);
    } else if (major == 2) {
        uint8_t len_bytes[4]{};
        if (!ifs.read(reinterpret_cast<char*>(len_bytes), 4)) {
            return false;
        }
        header_len = static_cast<uint32_t>(len_bytes[0]) |
                     (static_cast<uint32_t>(len_bytes[1]) << 8) |
                     (static_cast<uint32_t>(len_bytes[2]) << 16) |
                     (static_cast<uint32_t>(len_bytes[3]) << 24);
    } else {
        return false;
    }
    if (header_len == 0 || header_len > 65536u) {
        return false;
    }

    std::string header(header_len, '\0');
    if (!ifs.read(header.data(), header_len)) {
        return false;
    }
    if (header.find("<f4") == std::string::npos ||
        header.find("'fortran_order': True") != std::string::npos) {
        return false;
    }
    const size_t shape_pos = header.find("'shape':");
    if (shape_pos == std::string::npos) {
        return false;
    }
    const size_t lparen = header.find('(', shape_pos);
    const size_t rparen = header.find(')', lparen);
    if (lparen == std::string::npos || rparen == std::string::npos) {
        return false;
    }
    std::string shape_str = header.substr(lparen + 1, rparen - lparen - 1);
    std::replace(shape_str.begin(), shape_str.end(), ',', ' ');
    std::istringstream shape_iss(shape_str);
    size_t rows = 0;
    size_t cols = 0;
    if (!(shape_iss >> rows >> cols) || cols != 3 || rows == 0) {
        return false;
    }

    std::vector<float> raw(rows * 3u);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()),
                  static_cast<std::streamsize>(raw.size() * sizeof(float)))) {
        return false;
    }
    out_points.reserve(rows);
    for (size_t i = 0; i < rows; ++i) {
        out_points.emplace_back(raw[i * 3u + 0u], raw[i * 3u + 1u], raw[i * 3u + 2u]);
    }
    return true;
}

float ComputeAlignedDepthMaeAgainstSparsePoints(
    const MetricKeyframe& kf,
    const std::vector<Eigen::Vector4f>& world_pts) {
    const int w = kf.depth_intrinsics.width;
    const int h = kf.depth_intrinsics.height;
    if (w <= 1 || h <= 1 ||
        kf.metric_depth_m.size() < static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return std::numeric_limits<float>::infinity();
    }

    const Eigen::Matrix4f T_cw = kf.T_wc.inverse();
    const Eigen::Matrix3f R_cw = T_cw.block<3, 3>(0, 0);
    const Eigen::Vector3f t_cw = T_cw.block<3, 1>(0, 3);

    double err_sum = 0.0;
    size_t count = 0;
    for (const auto& pt : world_pts) {
        if (pt.w() < 0.2f) {
            continue;
        }
        const Eigen::Vector3f p_c = R_cw * pt.head<3>() + t_cw;
        if (p_c.z() <= 0.10f || p_c.z() > 4.50f) {
            continue;
        }
        const float u = kf.depth_intrinsics.fx * (p_c.x() / p_c.z()) + kf.depth_intrinsics.cx;
        const float v = kf.depth_intrinsics.fy * (p_c.y() / p_c.z()) + kf.depth_intrinsics.cy;
        if (u < 0.0f || u >= static_cast<float>(w - 1) ||
            v < 0.0f || v >= static_cast<float>(h - 1)) {
            continue;
        }
        const int u0 = static_cast<int>(std::floor(u));
        const int v0 = static_cast<int>(std::floor(v));
        const float z00 = kf.metric_depth_m[static_cast<size_t>(v0 * w + u0)];
        const float z10 = kf.metric_depth_m[static_cast<size_t>(v0 * w + (u0 + 1))];
        const float z01 = kf.metric_depth_m[static_cast<size_t>((v0 + 1) * w + u0)];
        const float z11 = kf.metric_depth_m[static_cast<size_t>((v0 + 1) * w + (u0 + 1))];
        if (z00 <= 0.0f || z10 <= 0.0f || z01 <= 0.0f || z11 <= 0.0f) {
            continue;
        }
        const float du = u - static_cast<float>(u0);
        const float dv = v - static_cast<float>(v0);
        const float z_pred = (1.0f - du) * (1.0f - dv) * z00 +
                             du * (1.0f - dv) * z10 +
                             (1.0f - du) * dv * z01 +
                             du * dv * z11;
        if (!std::isfinite(z_pred) || z_pred <= 0.0f) {
            continue;
        }
        err_sum += std::abs(static_cast<double>(z_pred) - static_cast<double>(p_c.z()));
        ++count;
    }

    if (count == 0) {
        return std::numeric_limits<float>::infinity();
    }
    return static_cast<float>(err_sum / static_cast<double>(count));
}

float ComputeMedianSfmToMeshDistanceM(
    const std::vector<Eigen::Vector3f>& sfm_pts,
    const Eigen::AlignedBox3f& roi_box,
    const std::vector<Eigen::Vector3d>& mesh_vertices,
    size_t max_sfm_samples) {
    if (sfm_pts.empty() || mesh_vertices.empty()) {
        return std::numeric_limits<float>::infinity();
    }

    std::vector<Eigen::Vector3f> roi_pts;
    roi_pts.reserve(sfm_pts.size());
    for (const auto& p : sfm_pts) {
        if (roi_box.contains(p)) {
            roi_pts.push_back(p);
        }
    }
    if (roi_pts.empty()) {
        return std::numeric_limits<float>::infinity();
    }

    std::vector<Eigen::Vector3f> sampled;
    if (max_sfm_samples > 0 && roi_pts.size() > max_sfm_samples) {
        sampled.reserve(max_sfm_samples);
        const double step = static_cast<double>(roi_pts.size()) / static_cast<double>(max_sfm_samples);
        for (size_t i = 0; i < max_sfm_samples; ++i) {
            sampled.push_back(roi_pts[static_cast<size_t>(std::floor(static_cast<double>(i) * step))]);
        }
    } else {
        sampled = std::move(roi_pts);
    }

    std::vector<float> min_dists(sampled.size(), std::numeric_limits<float>::infinity());
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < sampled.size(); ++i) {
        const Eigen::Vector3d p = sampled[i].cast<double>();
        double best_sq = std::numeric_limits<double>::infinity();
        for (const auto& v : mesh_vertices) {
            const double d_sq = (p - v).squaredNorm();
            if (d_sq < best_sq) {
                best_sq = d_sq;
            }
        }
        min_dists[i] = static_cast<float>(std::sqrt(best_sq));
    }

    const size_t mid = min_dists.size() / 2;
    std::nth_element(min_dists.begin(), min_dists.begin() + static_cast<std::ptrdiff_t>(mid), min_dists.end());
    return min_dists[mid];
}

std::filesystem::path GetTableSceneDepthCacheDir() {
#ifdef POCKETSCAN_TEST_DEPTH_CACHE_DIR
    std::filesystem::path configured(POCKETSCAN_TEST_DEPTH_CACHE_DIR);
    if (std::filesystem::exists(configured / "da2_518" / "manifest.txt")) {
        return configured;
    }
#endif
    for (const auto& candidate : {
             std::filesystem::path("build-host/test_depth_cache/table_scene"),
             std::filesystem::path("test_depth_cache/table_scene"),
             std::filesystem::path("../test_depth_cache/table_scene")}) {
        if (std::filesystem::exists(candidate / "da2_518" / "manifest.txt")) {
            return std::filesystem::canonical(candidate);
        }
    }
    return {};
}

bool LoadCachedTableSceneDisparity(
    const std::filesystem::path& cache_dir,
    const std::string& model_key,
    size_t pose_idx,
    int& out_width,
    int& out_height,
    std::vector<float>& out_disparity) {
    out_width = 0;
    out_height = 0;
    out_disparity.clear();
    const std::filesystem::path model_dir = cache_dir / model_key;
    std::ifstream manifest_ifs(model_dir / "manifest.txt");
    if (!manifest_ifs.is_open()) {
        return false;
    }

    size_t idx = 0;
    std::string rel_path;
    int w = 0;
    int h = 0;
    std::string bin_name;
    bool found = false;
    while (manifest_ifs >> idx >> rel_path >> w >> h >> bin_name) {
        if (idx == pose_idx) {
            found = true;
            break;
        }
    }
    if (!found || w <= 0 || h <= 0) {
        return false;
    }

    const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::ifstream bin_ifs(model_dir / bin_name, std::ios::binary);
    if (!bin_ifs.is_open()) {
        return false;
    }
    out_disparity.resize(count);
    if (!bin_ifs.read(reinterpret_cast<char*>(out_disparity.data()),
                      static_cast<std::streamsize>(count * sizeof(float)))) {
        out_disparity.clear();
        return false;
    }
    for (float d : out_disparity) {
        if (!std::isfinite(d)) {
            out_disparity.clear();
            return false;
        }
    }
    out_width = w;
    out_height = h;
    return true;
}

void ResizeRgb888Bilinear(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& out_rgb) {
    out_rgb.clear();
    if (src_rgb == nullptr || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }
    out_rgb.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u);
    const float sx = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(src_h) / static_cast<float>(dst_h);

    for (int y = 0; y < dst_h; ++y) {
        const float fy = std::clamp((static_cast<float>(y) + 0.5f) * sy - 0.5f, 0.0f, static_cast<float>(src_h - 1));
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy = fy - static_cast<float>(y0);
        for (int x = 0; x < dst_w; ++x) {
            const float fx = std::clamp((static_cast<float>(x) + 0.5f) * sx - 0.5f, 0.0f, static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx = fx - static_cast<float>(x0);

            const size_t i00 = (static_cast<size_t>(y0) * static_cast<size_t>(src_w) + static_cast<size_t>(x0)) * 3u;
            const size_t i10 = (static_cast<size_t>(y0) * static_cast<size_t>(src_w) + static_cast<size_t>(x1)) * 3u;
            const size_t i01 = (static_cast<size_t>(y1) * static_cast<size_t>(src_w) + static_cast<size_t>(x0)) * 3u;
            const size_t i11 = (static_cast<size_t>(y1) * static_cast<size_t>(src_w) + static_cast<size_t>(x1)) * 3u;
            const size_t out_i = (static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)) * 3u;

            for (int c = 0; c < 3; ++c) {
                const float v = (1.0f - wx) * (1.0f - wy) * static_cast<float>(src_rgb[i00 + c]) +
                                wx * (1.0f - wy) * static_cast<float>(src_rgb[i10 + c]) +
                                (1.0f - wx) * wy * static_cast<float>(src_rgb[i01 + c]) +
                                wx * wy * static_cast<float>(src_rgb[i11 + c]);
                out_rgb[out_i + c] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
            }
        }
    }
}

bool DecodePngRgb888(
    const std::filesystem::path& png_path,
    int& out_width,
    int& out_height,
    std::vector<uint8_t>& out_rgb) {
    int width = 0;
    int height = 0;
    int channels_in_file = 0;
    stbi_uc* decoded = stbi_load(
        png_path.string().c_str(),
        &width,
        &height,
        &channels_in_file,
        STBI_rgb);
    if (decoded == nullptr || width <= 0 || height <= 0) {
        if (decoded != nullptr) {
            stbi_image_free(decoded);
        }
        return false;
    }

    out_width = width;
    out_height = height;
    const size_t num_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    out_rgb.assign(decoded, decoded + num_bytes);
    stbi_image_free(decoded);
    return true;
}

namespace {

inline void FloatToTurboRgb(float x, uint8_t& r, uint8_t& g, uint8_t& b) {
    x = std::clamp(x, 0.0f, 1.0f);
    const float r_val = 0.13572138f + x * ( 4.61539260f + x * (-42.66032258f + x * (132.13108234f + x * (-152.94239396f + x * 59.28637943f))));
    const float g_val = 0.09140261f + x * ( 2.19418839f + x * (  4.84296658f + x * (-14.18503327f + x * (   4.27729857f + x *  2.82956604f))));
    const float b_val = 0.10667330f + x * (12.64194608f + x * (-60.58204836f + x * (110.36275817f + x * ( -89.90310912f + x * 27.34824973f))));
    r = static_cast<uint8_t>(std::clamp(std::round(r_val * 255.0f), 0.0f, 255.0f));
    g = static_cast<uint8_t>(std::clamp(std::round(g_val * 255.0f), 0.0f, 255.0f));
    b = static_cast<uint8_t>(std::clamp(std::round(b_val * 255.0f), 0.0f, 255.0f));
}

}  // namespace

bool SavePngRgb888(
    const std::filesystem::path& png_path,
    int width,
    int height,
    const std::vector<uint8_t>& rgb) {
    if (width <= 0 || height <= 0 || rgb.size() < static_cast<size_t>(width * height * 3)) {
        return false;
    }
    if (png_path.has_parent_path()) {
        std::filesystem::create_directories(png_path.parent_path());
    }
    return stbi_write_png(
               png_path.string().c_str(),
               width,
               height,
               3,
               rgb.data(),
               width * 3) != 0;
}

bool SavePngGrayscale8(
    const std::filesystem::path& png_path,
    int width,
    int height,
    const std::vector<uint8_t>& gray) {
    if (width <= 0 || height <= 0 || gray.size() < static_cast<size_t>(width * height)) {
        return false;
    }
    if (png_path.has_parent_path()) {
        std::filesystem::create_directories(png_path.parent_path());
    }
    return stbi_write_png(
               png_path.string().c_str(),
               width,
               height,
               1,
               gray.data(),
               width) != 0;
}

void ColorizeDisparityTurbo(
    const float* disparity,
    int width,
    int height,
    std::vector<uint8_t>& out_rgb) {
    if (disparity == nullptr || width <= 0 || height <= 0) {
        out_rgb.clear();
        return;
    }
    const size_t num_pixels = static_cast<size_t>(width * height);
    out_rgb.resize(num_pixels * 3u);

    float min_d = std::numeric_limits<float>::infinity();
    float max_d = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < num_pixels; ++i) {
        if (std::isfinite(disparity[i])) {
            min_d = std::min(min_d, disparity[i]);
            max_d = std::max(max_d, disparity[i]);
        }
    }
    const float range = (max_d > min_d) ? (max_d - min_d) : 1.0f;

    for (size_t i = 0; i < num_pixels; ++i) {
        const float d = disparity[i];
        const float norm = std::isfinite(d) ? std::clamp((d - min_d) / range, 0.0f, 1.0f) : 0.0f;
        uint8_t r = 0;
        uint8_t g = 0;
        uint8_t b = 0;
        FloatToTurboRgb(norm, r, g, b);
        out_rgb[i * 3 + 0] = r;
        out_rgb[i * 3 + 1] = g;
        out_rgb[i * 3 + 2] = b;
    }
}

void NormalizeDisparityToGrayscale(
    const float* disparity,
    int width,
    int height,
    std::vector<uint8_t>& out_gray) {
    if (disparity == nullptr || width <= 0 || height <= 0) {
        out_gray.clear();
        return;
    }
    const size_t num_pixels = static_cast<size_t>(width * height);
    out_gray.resize(num_pixels);

    float min_d = std::numeric_limits<float>::infinity();
    float max_d = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < num_pixels; ++i) {
        if (std::isfinite(disparity[i])) {
            min_d = std::min(min_d, disparity[i]);
            max_d = std::max(max_d, disparity[i]);
        }
    }
    const float range = (max_d > min_d) ? (max_d - min_d) : 1.0f;

    for (size_t i = 0; i < num_pixels; ++i) {
        const float d = disparity[i];
        const float norm = std::isfinite(d) ? std::clamp((d - min_d) / range, 0.0f, 1.0f) : 0.0f;
        out_gray[i] = static_cast<uint8_t>(std::clamp(std::round(norm * 255.0f), 0.0f, 255.0f));
    }
}

MockYuvImage ConvertRgb888ToMockI420(
    const std::vector<uint8_t>& rgb,
    int width,
    int height,
    int pad_bytes) {
    MockYuvImage yuv;
    yuv.width = width;
    yuv.height = height;
    yuv.y_stride = width + pad_bytes;
    yuv.uv_stride = (width + 1) / 2 + pad_bytes;
    yuv.uv_pixel_stride = 1;
    yuv.y_plane.assign(static_cast<size_t>(yuv.y_stride * height), 0);
    yuv.u_plane.assign(static_cast<size_t>(yuv.uv_stride * ((height + 1) / 2)), 128);
    yuv.v_plane.assign(static_cast<size_t>(yuv.uv_stride * ((height + 1) / 2)), 128);

    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            const uint8_t* p = rgb.data() + static_cast<size_t>((r * width + c) * 3);
            const int y_val = std::clamp(
                static_cast<int>(std::lround(0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2])),
                0,
                255);
            yuv.y_plane[static_cast<size_t>(r * yuv.y_stride + c)] = static_cast<uint8_t>(y_val);
        }
    }

    const int uv_h = (height + 1) / 2;
    const int uv_w = (width + 1) / 2;
    for (int ur = 0; ur < uv_h; ++ur) {
        for (int uc = 0; uc < uv_w; ++uc) {
            int sum_u = 0;
            int sum_v = 0;
            int count = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const int r = std::min(ur * 2 + dy, height - 1);
                    const int c = std::min(uc * 2 + dx, width - 1);
                    const uint8_t* p = rgb.data() + static_cast<size_t>((r * width + c) * 3);
                    const float y_f = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                    const int u_val = std::clamp(
                        static_cast<int>(std::lround((static_cast<float>(p[2]) - y_f) * (64.0f / 113.0f) + 128.0f)),
                        0,
                        255);
                    const int v_val = std::clamp(
                        static_cast<int>(std::lround((static_cast<float>(p[0]) - y_f) * (64.0f / 90.0f) + 128.0f)),
                        0,
                        255);
                    sum_u += u_val;
                    sum_v += v_val;
                    ++count;
                }
            }
            yuv.u_plane[static_cast<size_t>(ur * yuv.uv_stride + uc)] =
                static_cast<uint8_t>((sum_u + count / 2) / count);
            yuv.v_plane[static_cast<size_t>(ur * yuv.uv_stride + uc)] =
                static_cast<uint8_t>((sum_v + count / 2) / count);
        }
    }
    return yuv;
}

}  // namespace pocketscan

#include "test_helpers.h"

#include <algorithm>
#include <cmath>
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
    if (std::filesystem::exists(configured / "midas_v21_small_256_fp16.tflite")) {
        return configured;
    }
#endif
    for (const auto& candidate : {
             std::filesystem::path("app/src/main/assets/models"),
             std::filesystem::path("../app/src/main/assets/models"),
             std::filesystem::path("../../../../app/src/main/assets/models")}) {
        if (std::filesystem::exists(candidate / "midas_v21_small_256_fp16.tflite")) {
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

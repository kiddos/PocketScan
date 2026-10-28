#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "keyframe_packet.h"

namespace pocketscan {

constexpr float kPi = 3.14159265358979323846f;

struct TableSceneFrameEntry {
    double timestamp_sec = 0.0;
    int64_t timestamp_ns = 0;
    std::string relative_rgb_path;
};

struct MockYuvImage {
    int width = 64;
    int height = 48;
    int y_stride = 64;
    int uv_stride = 32;
    int uv_pixel_stride = 1;
    std::vector<uint8_t> y_plane;
    std::vector<uint8_t> u_plane;
    std::vector<uint8_t> v_plane;

    void AllocateI420(int w, int h, int pad_bytes = 0);
};

std::vector<Eigen::Vector4f> CreateMockPointCloud(int count, float confidence = 0.85f);

std::filesystem::path GetTableSceneDir();

std::filesystem::path GetModelsDir();

bool LoadTableSceneCalibration(const std::filesystem::path& scene_dir, Intrinsics& out_intrinsics);

std::vector<TableSceneFrameEntry> LoadTableSceneRgbManifest(
    const std::filesystem::path& scene_dir,
    size_t max_entries = 0);

bool DecodePngRgb888(
    const std::filesystem::path& png_path,
    int& out_width,
    int& out_height,
    std::vector<uint8_t>& out_rgb);

bool SavePngRgb888(
    const std::filesystem::path& png_path,
    int width,
    int height,
    const std::vector<uint8_t>& rgb);

bool SavePngGrayscale8(
    const std::filesystem::path& png_path,
    int width,
    int height,
    const std::vector<uint8_t>& gray);

void ColorizeDisparityTurbo(
    const float* disparity,
    int width,
    int height,
    std::vector<uint8_t>& out_rgb);

void NormalizeDisparityToGrayscale(
    const float* disparity,
    int width,
    int height,
    std::vector<uint8_t>& out_gray);

MockYuvImage ConvertRgb888ToMockI420(
    const std::vector<uint8_t>& rgb,
    int width,
    int height,
    int pad_bytes = 0);

}  // namespace pocketscan

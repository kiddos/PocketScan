#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "benchmark_arcore_tracker.h"
#include "benchmark_reconstruction_pipeline.h"
#include "keyframe_packet.h"
#include "mock_ar_frame_input.h"

namespace pocketscan {

constexpr float kPi = 3.14159265358979323846f;

struct TableSceneFrameEntry {
    double timestamp_sec = 0.0;
    int64_t timestamp_ns = 0;
    std::string relative_rgb_path;
};

struct TableScenePoseEntry {
    int orig_idx = 0;
    double timestamp_sec = 0.0;
    int64_t timestamp_ns = 0;
    std::string relative_rgb_path;
    float sharpness = 0.0f;
    Eigen::Matrix4f T_wc_cv = Eigen::Matrix4f::Identity();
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

std::vector<TableScenePoseEntry> LoadTableScenePoses(
    const std::filesystem::path& scene_dir);

bool LoadTableSceneRoiBox(
    const std::filesystem::path& scene_dir,
    Eigen::AlignedBox3f& out_roi);

std::vector<Eigen::Vector4f> LoadTableSceneSparsePoints(
    const std::filesystem::path& scene_dir,
    const std::string& relative_rgb_path);

bool LoadNpyFloat32Points3D(
    const std::filesystem::path& npy_path,
    std::vector<Eigen::Vector3f>& out_points);

float ComputeAlignedDepthMaeAgainstSparsePoints(
    const MetricKeyframe& kf,
    const std::vector<Eigen::Vector4f>& world_pts);

float ComputeMedianSfmToMeshDistanceM(
    const std::vector<Eigen::Vector3f>& sfm_pts,
    const Eigen::AlignedBox3f& roi_box,
    const std::vector<Eigen::Vector3d>& mesh_vertices,
    size_t max_sfm_samples = 1500);

std::filesystem::path GetTableSceneDepthCacheDir();

bool LoadCachedTableSceneDisparity(
    const std::filesystem::path& cache_dir,
    const std::string& model_key,
    size_t pose_idx,
    int& out_width,
    int& out_height,
    std::vector<float>& out_disparity);

void ResizeRgb888Bilinear(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>& out_rgb);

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

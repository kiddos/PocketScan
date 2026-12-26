#pragma once

#include <Eigen/Dense>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "keyframe_packet.h"

namespace pocketscan {

struct SiftKeypoint {
    float u = 0.0f;
    float v = 0.0f;
    float scale = 0.0f;
    float depth_weight = 1.0f;
    Eigen::Vector3f point_c = Eigen::Vector3f::Zero();
    std::array<uint8_t, 128> desc{};
};

struct SiftAlignmentAnchors {
    std::vector<Eigen::Vector4f> triangulated_world_pts;
    std::vector<Eigen::Vector4f> matched_landmark_world_pts;
    std::vector<SiftKeypoint> extracted_2d_keypoints;
};

/**
 * Extracts 2D RootSIFT keypoints and descriptors from an RGB888 image using VLFeat.
 */
void ExtractSiftKeypoints2D(
    const uint8_t* rgb,
    int width,
    int height,
    std::vector<SiftKeypoint>& out_keypoints,
    int max_sift_dim = 320,
    int max_keypoints = 400);

/**
 * Associates metric camera-space 3D points and edge-aware depth weights to
 * already-extracted 2D SIFT keypoints from a MetricKeyframe's depth map.
 */
void PopulateSiftKeypointDepths(
    const MetricKeyframe& keyframe,
    std::vector<SiftKeypoint>& keypoints,
    float min_depth_m = 0.08f,
    float max_depth_m = 4.50f);

/**
 * Extracts RootSIFT keypoints from a MetricKeyframe and populates their 3D
 * camera-space positions and depth weights.
 */
void ExtractSiftFeatures(
    const MetricKeyframe& keyframe,
    Intrinsics& out_intrinsics,
    std::vector<SiftKeypoint>& out_keypoints,
    int max_sift_dim = 320,
    int max_keypoints = 400);

/**
 * Mutual nearest-neighbor descriptor matching with Lowe's ratio test.
 */
std::vector<std::pair<size_t, size_t>> MatchSiftFeatures(
    const std::vector<SiftKeypoint>& kps_i,
    const std::vector<SiftKeypoint>& kps_j,
    float lowe_ratio = 0.75f);

}  // namespace pocketscan

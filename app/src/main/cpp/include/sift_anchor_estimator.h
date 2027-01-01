#pragma once

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "keyframe_packet.h"
#include "pose_graph.h"
#include "sift_features.h"

namespace pocketscan {

/**
 * Maintains bounded bootstrap 2D SIFT frames and estimates metric 3D SIFT
 * alignment anchors against recent aligned PoseGraph keyframes.
 */
class SiftAnchorEstimator {
public:
    SiftAnchorEstimator() = default;
    ~SiftAnchorEstimator() = default;

    /**
     * Clears cached bootstrap 2D SIFT frames.
     */
    void Reset();

    /**
     * Caches an unaligned 2D SIFT bootstrap frame (bounded ring of 4) so the
     * next translated keyframe can triangulate metric 3D SIFT anchors.
     */
    void AddBootstrapSiftFrame(
        uint64_t frame_id,
        const Eigen::Matrix4f& T_wc,
        const Intrinsics& intrinsics,
        std::vector<SiftKeypoint> keypoints_2d);

    /**
     * Estimates metric 3D SIFT anchors for a candidate frame by two-view VIO
     * triangulation (against recent aligned nodes and bootstrap frames) and
     * matched 3D SIFT landmarks (for pure-rotation / low-parallax motion).
     */
    SiftAlignmentAnchors EstimateSiftMetricAnchors(
        const PoseGraph& graph,
        const uint8_t* rgb,
        int width,
        int height,
        const Intrinsics& scaled_K,
        const Eigen::Matrix4f& T_wc_curr,
        float min_depth_m = PoseGraph::kDefaultMinValidDepthM,
        float max_depth_m = 2.50f,
        size_t target_triangulated_count = 48) const;

    /**
     * Returns world-space 3D SIFT points from the most recent aligned keyframe
     * (checking up to the last 3 nodes).
     */
    std::vector<Eigen::Vector4f> GetLatestSiftPoints(
        const PoseGraph& graph,
        size_t max_points = 512) const;

    /**
     * Returns world-space 3D SIFT points aggregated from up to max_keyframes
     * recent aligned keyframes with SIFT features.
     */
    std::vector<Eigen::Vector4f> GetRecentSiftPoints(
        const PoseGraph& graph,
        size_t max_points = 512,
        size_t max_keyframes = 4) const;

private:
    struct BootstrapSiftFrame {
        uint64_t frame_id = 0;
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        Intrinsics intrinsics{};
        std::vector<SiftKeypoint> keypoints;
    };

    mutable std::mutex mutex_;
    std::vector<BootstrapSiftFrame> bootstrap_sift_frames_;
};

}  // namespace pocketscan

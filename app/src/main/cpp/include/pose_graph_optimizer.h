#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "keyframe_packet.h"

namespace pocketscan {

/**
 * Node in the keyframe pose graph representing a single keyframe's SE(3) camera
 * pose (T_wc in CV convention), affine inverse-depth parameters (scale, shift),
 * and observed 3D world landmarks for covisibility / loop-closure verification.
 */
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

struct OrganizedSurfaceCloud {
    Intrinsics intrinsics{};
    std::vector<Eigen::Vector3f> points_c;
    std::vector<Eigen::Vector3f> normals_c;
    int valid_count = 0;

    Intrinsics sift_intrinsics{};
    std::vector<SiftKeypoint> sift_keypoints;
};

struct IcpConfig {
    // Cloud and correspondence gates
    int min_cloud_points = 60;
    int min_iter_inliers = 35;
    int min_final_inliers = 40;
    int min_fine_compare_inliers = 60;
    float max_correspondence_dist_m = 0.08f;
    float fine_gate_m = 0.045f;
    float max_plane_err_ratio = 0.85f;
    float min_normal_dot = 0.65f;
    double huber_delta_m = 0.01;

    // Iteration schedule and VIO prior regularization
    int max_iterations = 8;
    int coarse_iterations = 3;
    int coarse_min_total_iterations = 5;
    int coarse_step = 2;
    float prior_translation_reg = 0.02f;
    float prior_rotation_reg = 0.02f;

    // Degeneracy-aware eigen-regularization
    double lambda_degenerate = 0.04;
    double degenerate_prior_weight = 6.0;
    double min_range_scale_m = 0.2;
    double max_range_scale_m = 2.0;
    double damping_eps = 1e-4;

    // Step limits and convergence/verification gates
    double max_step_translation_m = 0.08;
    double max_step_rotation_rad = 0.25;
    double convergence_delta_norm = 1e-5;
    double max_final_rmse_m = 0.030;
    double min_coarse_inlier_retention = 0.70;
    double min_fine_inlier_retention = 0.80;
    double max_coarse_rmse_ratio = 1.02;

    // Hybrid VLFeat SIFT 2D reprojection term (complements depth ICP on lateral/yaw DOFs)
    bool enable_sift_visual_term = true;
    double sift_reproj_weight = 3.0;
    double sift_huber_px = 3.0;
    double sift_coarse_gate_px = 30.0;
    double sift_fine_gate_px = 10.0;
    float sift_lowe_ratio = 0.75f;
    int sift_min_matches = 8;

    // 3-point Kabsch RANSAC with symmetric 2D reprojection scoring (AC-RANSAC NFA or MSAC)
    bool enable_sift_ransac = false;
    bool use_ac_ransac = true;
    double ac_ransac_max_error_px = 16.0;
    int sift_ransac_iterations = 120;
    double sift_ransac_inlier_px = 6.0;
    double sift_ransac_max_delta_t_m = 0.20;
    double sift_ransac_max_delta_r_deg = 20.0;
    int sift_ransac_min_warmstart_inliers = 12;

    // Plane-to-plane Generalized ICP (GICP, Segal et al. / g2o::EdgeGICP)
    bool use_plane_to_plane_gicp = true;
    double gicp_plane_epsilon = 0.01;

    // 7-DOF joint relative depth scale nuisance parameter (absorbs monocular scale jitter)
    bool enable_relative_depth_scale = true;
    double prior_scale_reg = 0.01;
    double max_relative_scale_deviation = 0.15;
};

struct SequentialIcpConfig {
    bool enabled = true;
    bool use_plane_to_plane_gicp = true;
    bool enable_relative_depth_scale = true;
    bool enable_sift_ransac = false;
    bool enable_loop_sift_ransac = true;
    bool use_ac_ransac = true;
    float sift_reproj_weight = 3.0f;
    int min_cloud_points = 60;
    float min_covisibility = 0.25f;
    float max_correspondence_dist_m = 0.05f;
    float prior_translation_reg = 0.05f;
    float prior_rotation_reg = 0.05f;
    int max_iterations = 6;
    int min_inliers = 100;
    int min_well_constrained_dofs = 3;
    float max_rmse_m = 0.005f;
    float max_same_gate_rmse_ratio = 0.70f;
    float max_delta_translation_m = 0.020f;
    float max_delta_rotation_deg = 2.5f;
    float edge_weight = 1.5f;
};

struct IcpRefinementResult {
    bool converged = false;
    Eigen::Matrix4f T_ij = Eigen::Matrix4f::Identity();
    int inlier_count = 0;
    int sift_inlier_count = 0;
    int well_constrained_dofs = 0;
    float initial_rmse_m = 0.0f;
    float rmse_m = 0.0f;
    float sift_reproj_rmse_px = 0.0f;
    float same_gate_rmse_ratio = 1.0f;
    float delta_translation_m = 0.0f;
    float delta_rotation_deg = 0.0f;
};

struct BaConfig {
    bool enabled = true;
    bool enable_global_ba = true;
    bool lock_depth_shift = true;
    bool use_covisibility_local_ba = false;
    int local_ba_graph_distance = 1;
    float local_ba_min_covisibility = 0.50f;
    float max_scale_deviation = 0.25f;
    float surface_weight_scale = 1.0f;
    float vio_prior_scale = 1.0f;
    int sliding_window_interval = 5;
    int sliding_window_size = 8;
    int global_iterations = 15;
};

struct MetricDepthAnchor {
    float z_kf_m = 0.0f;
    float z_arcore_m = 0.0f;
    float weight = 1.0f;
};

struct PoseGraphNode {
    uint64_t frame_id = 0;
    int64_t timestamp_ns = 0;
    Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f T_wc_initial = Eigen::Matrix4f::Identity();
    Intrinsics intrinsics{};
    float depth_scale = 1.0f;
    float depth_shift = 0.0f;
    float affine_a = 1.0f;
    float affine_b = 0.0f;
    float alignment_confidence = 1.0f;
    size_t arcore_anchor_count = 0;
    std::vector<MetricDepthAnchor> metric_anchors;
    std::vector<Eigen::Vector3f> world_landmarks;
    OrganizedSurfaceCloud icp_cloud;
};

/**
 * Constraint edge between two keyframe nodes (source i -> target j), where
 * T_ij approximates (T_wc_i)^-1 * T_wc_j.
 */
struct PoseGraphEdge {
    size_t source_idx = 0;
    size_t target_idx = 0;
    Eigen::Matrix4f T_ij = Eigen::Matrix4f::Identity();
    float weight = 1.0f;
    float covisibility_ratio = 0.0f;
    bool is_loop_closure = false;
};

/**
 * Summary of a PoseGraphOptimizer::OptimizePoseGraph() run.
 */
struct PoseGraphOptimizationResult {
    bool converged = false;
    int iterations_run = 0;
    size_t num_nodes = 0;
    size_t num_edges = 0;
    size_t num_loop_closures = 0;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    float max_pose_correction_m = 0.0f;
    float max_scale_correction_pct = 0.0f;
    double solve_time_ms = 0.0;
};

/**
 * Step 4.2.3: Pose-Graph & Scale-Shift Optimizer for 360-Degree Object Scans.
 *
 * Responsibilities:
 *   1. Tracks keyframe nodes, sequential VIO odometry edges (k-1 -> k), and
 *      covisibility overlap across keyframes using unprojected 3D landmarks
 *      and camera frustum intersection.
 *   2. Detects 360-degree loop closures when a new keyframe k returns to the
 *      vicinity and viewing direction of an earlier keyframe j (k - j >= 5)
 *      with sufficient covisibility, estimating the relative SE(3) loop
 *      constraint via SVD rigid point alignment (or anchor constraint).
 *   3. Solves iterative damped Gauss-Newton / Levenberg-Marquardt optimization
 *      on the SE(3) pose graph (anchoring node 0) and smooths scale/shift drift
 *      across covisible keyframes prior to final TSDF surface extraction.
 */
class PoseGraphOptimizer {
public:
    static constexpr size_t kDefaultMinLoopSeparation = 15;
    static constexpr float kDefaultMaxLoopTranslationM = 0.25f;
    static constexpr float kDefaultMaxLoopAngleDeg = 35.0f;
    static constexpr float kDefaultMinCovisibilityRatio = 0.30f;

    static constexpr float kMinValidDepthM = 0.10f;
    static constexpr float kMaxValidDepthM = 4.50f;
    static constexpr float kMaxRecoveredDepthM = 5.00f;
    static constexpr double kMinInvDepthM = 0.18;
    static constexpr float kMinIcpDepthM = 0.08f;
    static constexpr float kMinAffineScale = 0.4f;
    static constexpr float kSurfaceDepthGateMinM = 0.15f;
    static constexpr float kSurfaceDepthGateRel = 0.08f;
    static constexpr double kSurfaceDepthWeightRefM = 0.85;
    static constexpr float kLoopSurfaceMaxAngleDeg = 45.0f;
    static constexpr float kLoopSurfaceMinCovisibility = 0.38f;
    static constexpr size_t kLoopSurfaceMinAnchors = 12;
    static constexpr float kCloudBinTolMinM = 0.04f;
    static constexpr float kCloudBinTolRel = 0.025f;
    static constexpr float kCloudNormalStepTolMinM = 0.05f;
    static constexpr float kCloudNormalStepTolRel = 0.035f;

    PoseGraphOptimizer() = default;
    ~PoseGraphOptimizer() = default;

    /**
     * Clears all pose-graph nodes and edges.
     */
    void Reset();

    /**
     * Computes the covisibility ratio in [0, 1] between two keyframe nodes:
     * fraction of node_a's 3D landmarks that project inside node_b's frustum
     * with positive depth z_c in [0.10 m, 4.50 m] (combined with frustum ray
     * convergence if landmarks are sparse).
     */
    static float ComputeCovisibilityRatio(
        const PoseGraphNode& node_a,
        const PoseGraphNode& node_b);

    /**
     * Adds a keyframe node to the pose graph, registers the sequential odometry
     * edge from the previous keyframe, and searches earlier non-adjacent keyframes
     * for loop-closure candidates.
     *
     * @return Index of the newly added node.
     */
    size_t AddKeyframe(
        uint64_t frame_id,
        int64_t timestamp_ns,
        const Eigen::Matrix4f& T_wc,
        const Intrinsics& intrinsics,
        const std::vector<Eigen::Vector3f>& world_landmarks = {},
        float depth_scale = 1.0f,
        float depth_shift = 0.0f);

    /**
     * Convenience overload accepting a MetricKeyframe and optional sparse 3D points.
     */
    size_t AddMetricKeyframe(
        const MetricKeyframe& keyframe,
        const std::vector<Eigen::Vector4f>& world_pts_4d = {},
        float depth_scale = 1.0f,
        float depth_shift = 0.0f,
        size_t arcore_anchor_count = 0,
        const std::vector<SiftKeypoint>* precomputed_2d_sift = nullptr);

    /**
     * Extracts 2D RootSIFT keypoints and descriptors from an RGB888 image.
     */
    static void ExtractSiftKeypoints2D(
        const uint8_t* rgb,
        int width,
        int height,
        std::vector<SiftKeypoint>& out_keypoints,
        int max_sift_dim = 320,
        int max_keypoints = 400);

    /**
     * Estimates metric 3D SIFT anchors for a candidate frame by two-view VIO
     * triangulation (against recent aligned nodes and bootstrap frames) and
     * matched 3D SIFT landmarks (for pure-rotation / low-parallax motion).
     */
    SiftAlignmentAnchors EstimateSiftMetricAnchors(
        const uint8_t* rgb,
        int width,
        int height,
        const Intrinsics& scaled_K,
        const Eigen::Matrix4f& T_wc_curr,
        float min_depth_m = kMinValidDepthM,
        float max_depth_m = 2.50f,
        size_t target_triangulated_count = 48) const;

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
     * Explicitly adds a loop-closure constraint edge between source_idx and target_idx
     * with measured relative transform T_ij = (T_wc_source)^-1 * T_wc_target.
     */
    bool AddLoopClosureEdge(
        size_t source_idx,
        size_t target_idx,
        const Eigen::Matrix4f& T_ij,
        float weight = 5.0f,
        float covisibility_ratio = 1.0f);

    /**
     * Optimizes the SE(3) pose graph using Levenberg-Marquardt on the se(3)
     * tangent space (anchoring node 0 fixed) and refines depth scale/shift
     * consistency across covisible edges.
     */
    PoseGraphOptimizationResult OptimizePoseGraph(int max_iterations = 15);

    /**
     * Optimizes a sliding window of the most recent `window_size` keyframes
     * (anchoring the oldest keyframe in the window fixed) using g2o Levenberg-Marquardt.
     */
    PoseGraphOptimizationResult OptimizeSlidingWindow(
        size_t window_size = 15,
        int max_iterations = 8);

    /**
     * Returns the latest keyframe's optimized pose and affine inverse-depth correction.
     */
    bool GetLatestNodeState(
        Eigen::Matrix4f& out_T_wc,
        float& out_affine_a,
        float& out_affine_b) const;

    /**
     * Applies the optimized T_wc poses from the pose graph back onto a sequence
     * of MetricKeyframes (matched by frame_id).
     *
     * @return Number of keyframes updated.
     */
    size_t ApplyOptimizedPosesToKeyframes(std::vector<MetricKeyframe>& keyframes) const;

    size_t GetNodeCount() const;
    size_t GetEdgeCount() const;
    size_t GetLoopClosureCount() const;
    bool HasLoopClosure() const;
    bool HasRefinedEdges() const;

    /**
     * Builds a compact organized camera-space surface point + normal cloud from a
     * metric keyframe for projective point-to-plane ICP registration.
     */
    static OrganizedSurfaceCloud BuildOrganizedSurfaceCloud(
        const MetricKeyframe& keyframe,
        int max_dim = 80,
        const std::vector<SiftKeypoint>* precomputed_2d_sift = nullptr);

    /**
     * VIO-regularized 6-DoF SE(3) projective point-to-plane ICP estimating
     * T_ij = (T_wc_i)^-1 * T_wc_j around T_ij_prior with Huber loss.
     */
    static IcpRefinementResult RefineRelativePoseProjectiveIcp(
        const OrganizedSurfaceCloud& target_i,
        const OrganizedSurfaceCloud& source_j,
        const Eigen::Matrix4f& T_ij_prior,
        const IcpConfig& config);

    static IcpRefinementResult RefineRelativePoseProjectiveIcp(
        const OrganizedSurfaceCloud& target_i,
        const OrganizedSurfaceCloud& source_j,
        const Eigen::Matrix4f& T_ij_prior,
        float max_correspondence_dist_m = 0.08f,
        float prior_translation_reg = 0.02f,
        float prior_rotation_reg = 0.02f,
        int max_iterations = 8);

    std::vector<PoseGraphNode> GetNodesSnapshot() const;
    std::vector<PoseGraphEdge> GetEdgesSnapshot() const;
    bool GetOptimizedPose(uint64_t frame_id, Eigen::Matrix4f& out_T_wc) const;
    std::vector<Eigen::Vector4f> GetLatestSiftPoints(size_t max_points = 512) const;
    std::vector<Eigen::Vector4f> GetRecentSiftPoints(
        size_t max_points = 512,
        size_t max_keyframes = 4) const;

    void SetMinLoopSeparation(size_t min_sep);
    void SetMaxLoopTranslationM(float max_trans_m);
    void SetMaxLoopAngleDeg(float max_angle_deg);
    void SetMinCovisibilityRatio(float min_covis);

    void SetBaConfig(const BaConfig& config);
    BaConfig GetBaConfig() const;

    void SetSequentialIcpConfig(const SequentialIcpConfig& config);
    SequentialIcpConfig GetSequentialIcpConfig() const;

    /**
     * Exponential map exp(xi) from se(3) [tx, ty, tz, rx, ry, rz]^T to SE(3) (4x4 double).
     */
    static Eigen::Matrix4d ExpSe3(const Eigen::Matrix<double, 6, 1>& xi);

    /**
     * Logarithm map log(T) from SE(3) (4x4 double) to se(3) [tx, ty, tz, rx, ry, rz]^T.
     */
    static Eigen::Matrix<double, 6, 1> LogSe3(const Eigen::Matrix4d& T);

    struct AcRansacNfaResult {
        double log_nfa = std::numeric_limits<double>::infinity();
        size_t inlier_count = 0;
        double threshold_px = 0.0;
    };

    enum class NodeBaState {
        kRefined = 0,
        kConstant = 1,
        kIgnored = 2
    };

    std::vector<NodeBaState> ComputeCovisibilityLocalBaStates(size_t seed_start_idx) const;

    /**
     * Evaluates A-Contrario Number of False Alarms (log10 NFA) for 2D pixel
     * reprojection residuals (dimension d = 2) with sample size s and image area.
     */
    static AcRansacNfaResult EvaluateAcRansac2D(
        const std::vector<double>& residuals_px,
        size_t sample_size,
        double image_area_px2,
        double max_threshold_px);

    /**
     * Computes a linear-time lower bound on log10 NFA without sorting using
     * AliceVision's frexp 16-bin-per-octave bucketing.
     */
    static double ComputeAcRansacLowerBound2D(
        const std::vector<double>& residuals_px,
        size_t sample_size,
        double image_area_px2,
        double max_threshold_px);

private:
    static Eigen::Matrix4f OrthonormalizePose(const Eigen::Matrix4f& T);
    size_t AddKeyframeImpl(
        uint64_t frame_id,
        int64_t timestamp_ns,
        const Eigen::Matrix4f& T_wc,
        const Intrinsics& intrinsics,
        const std::vector<Eigen::Vector3f>& world_landmarks,
        float depth_scale,
        float depth_shift,
        size_t arcore_anchor_count,
        OrganizedSurfaceCloud* surface_cloud);
    PoseGraphOptimizationResult OptimizeSubsetG2o(
        const std::vector<NodeBaState>& node_states,
        int max_iterations,
        const char* mode_label);

    struct BootstrapSiftFrame {
        uint64_t frame_id = 0;
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        Intrinsics intrinsics{};
        std::vector<SiftKeypoint> keypoints;
    };

    mutable std::mutex mutex_;
    std::vector<PoseGraphNode> nodes_;
    std::vector<PoseGraphEdge> edges_;
    std::vector<BootstrapSiftFrame> bootstrap_sift_frames_;
    size_t loop_closure_count_ = 0;
    size_t last_local_ba_node_count_ = 0;
    bool has_refined_edges_ = false;

    size_t min_loop_separation_ = kDefaultMinLoopSeparation;
    float max_loop_translation_m_ = kDefaultMaxLoopTranslationM;
    float max_loop_angle_deg_ = kDefaultMaxLoopAngleDeg;
    float min_covisibility_ratio_ = kDefaultMinCovisibilityRatio;
    BaConfig ba_config_{};
    SequentialIcpConfig seq_icp_config_{};
};

}  // namespace pocketscan

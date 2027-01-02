#include "sift_anchor_estimator.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "se3_math.h"

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr double kDegToRadD = kPiD / 180.0;
constexpr double kRadToDegD = 180.0 / kPiD;
constexpr float kMinCosAngle = 0.42261826f;  // cos(65 deg)
constexpr double kMinParallaxRad = 2.0 * kDegToRadD;
constexpr double kMaxParallaxRad = 65.0 * kDegToRadD;
constexpr double kTriangulationDetEps = 1e-4;

}  // namespace

void SiftAnchorEstimator::Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    bootstrap_sift_frames_.clear();
}

void SiftAnchorEstimator::AddBootstrapSiftFrame(
    uint64_t frame_id,
    const Eigen::Matrix4f& T_wc,
    const Intrinsics& intrinsics,
    std::vector<SiftKeypoint> keypoints_2d) {
    if (keypoints_2d.empty() || intrinsics.fx <= 0.0f || intrinsics.fy <= 0.0f) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const SiftAnchorConfig cfg{};
    if (bootstrap_sift_frames_.size() >= cfg.max_bootstrap_frames) {
        bootstrap_sift_frames_.erase(bootstrap_sift_frames_.begin());
    }
    BootstrapSiftFrame bf;
    bf.frame_id = frame_id;
    bf.T_wc = OrthonormalizePose(T_wc);
    bf.intrinsics = intrinsics;
    bf.keypoints = std::move(keypoints_2d);
    bootstrap_sift_frames_.push_back(std::move(bf));
}

SiftAlignmentAnchors SiftAnchorEstimator::EstimateSiftMetricAnchors(
    const PoseGraph& graph,
    const uint8_t* rgb,
    int width,
    int height,
    const Intrinsics& scaled_K,
    const Eigen::Matrix4f& T_wc_curr,
    float min_depth_m,
    float max_depth_m,
    size_t target_triangulated_count) const {
    const SiftAnchorConfig cfg{};
    SiftAlignmentAnchors result;
    if (rgb == nullptr || width < cfg.min_image_dim || height < cfg.min_image_dim ||
        scaled_K.fx <= 0.0f || scaled_K.fy <= 0.0f) {
        return result;
    }

    ExtractSiftKeypoints2D(rgb, width, height, result.extracted_2d_keypoints);
    if (result.extracted_2d_keypoints.size() < cfg.min_keypoints_2d) {
        return result;
    }

    struct RefSnapshot {
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        Intrinsics intrinsics{};
        std::vector<SiftKeypoint> keypoints;
        bool is_aligned_node = false;
        float baseline_m = 0.0f;
    };

    const Eigen::Vector3f t_curr = T_wc_curr.block<3, 1>(0, 3);
    const Eigen::Vector3f fwd_curr = T_wc_curr.block<3, 1>(0, 2).normalized();
    std::vector<RefSnapshot> refs;
    const std::vector<SiftNodeSnapshot> recent_nodes =
        graph.GetRecentSiftNodeSnapshots(cfg.max_recent_nodes, /*skip_empty_sift=*/true);
    for (const auto& node : recent_nodes) {
        if (node.sift_keypoints.empty() ||
            node.sift_intrinsics.fx <= 0.0f ||
            node.sift_intrinsics.fy <= 0.0f) {
            continue;
        }
        const Eigen::Vector3f fwd_ref = node.T_wc.block<3, 1>(0, 2).normalized();
        if (fwd_curr.dot(fwd_ref) < kMinCosAngle) {
            continue;
        }
        RefSnapshot snap;
        snap.T_wc = node.T_wc;
        snap.intrinsics = node.sift_intrinsics;
        snap.keypoints = node.sift_keypoints;
        snap.is_aligned_node = true;
        snap.baseline_m = (t_curr - node.T_wc.block<3, 1>(0, 3)).norm();
        refs.push_back(std::move(snap));
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it = bootstrap_sift_frames_.rbegin(); it != bootstrap_sift_frames_.rend(); ++it) {
            const Eigen::Vector3f fwd_ref = it->T_wc.block<3, 1>(0, 2).normalized();
            if (fwd_curr.dot(fwd_ref) < kMinCosAngle) {
                continue;
            }
            RefSnapshot snap;
            snap.T_wc = it->T_wc;
            snap.intrinsics = it->intrinsics;
            snap.keypoints = it->keypoints;
            snap.is_aligned_node = false;
            snap.baseline_m = (t_curr - it->T_wc.block<3, 1>(0, 3)).norm();
            refs.push_back(std::move(snap));
        }
    }

    if (refs.empty()) {
        return result;
    }

    // Prioritize frames with sufficient translation parallax (>= 3 cm, preferring ~0.15-0.35 m)
    // before low-parallax aligned frames used for pure-rotation landmark matching.
    std::sort(refs.begin(), refs.end(), [&cfg](const RefSnapshot& a, const RefSnapshot& b) {
        const bool a_has_base = a.baseline_m >= cfg.min_baseline_m;
        const bool b_has_base = b.baseline_m >= cfg.min_baseline_m;
        if (a_has_base != b_has_base) {
            return a_has_base;
        }
        if (a_has_base) {
            return std::min(a.baseline_m, cfg.preferred_baseline_cap_m) >
                   std::min(b.baseline_m, cfg.preferred_baseline_cap_m);
        }
        return a.is_aligned_node && !b.is_aligned_node;
    });

    const size_t n_curr = result.extracted_2d_keypoints.size();
    struct TriangulatedObs {
        bool valid = false;
        Eigen::Vector3f p_w = Eigen::Vector3f::Zero();
        float conf = 0.0f;
        float score = 0.0f;
    };
    struct MatchedLandmarkObs {
        bool valid = false;
        Eigen::Vector3f p_w = Eigen::Vector3f::Zero();
        float conf = 0.0f;
        float reproj_err_px = std::numeric_limits<float>::infinity();
    };

    std::vector<TriangulatedObs> best_tri(n_curr);
    std::vector<MatchedLandmarkObs> best_lm(n_curr);
    size_t triangulated_count = 0;

    const Eigen::Matrix3d R_wc_curr = T_wc_curr.block<3, 3>(0, 0).cast<double>();
    const Eigen::Vector3d t_wc_curr = T_wc_curr.block<3, 1>(0, 3).cast<double>();
    const Eigen::Matrix3d R_cw_curr = R_wc_curr.transpose();
    const Eigen::Vector3d t_cw_curr = -R_cw_curr * t_wc_curr;

    for (const auto& ref : refs) {
        if (triangulated_count >= target_triangulated_count) {
            break;
        }
        const auto matches = MatchSiftFeatures(ref.keypoints, result.extracted_2d_keypoints, cfg.lowe_ratio);
        if (matches.empty()) {
            continue;
        }

        const Eigen::Matrix3d R_wc_ref = ref.T_wc.block<3, 3>(0, 0).cast<double>();
        const Eigen::Vector3d t_wc_ref = ref.T_wc.block<3, 1>(0, 3).cast<double>();
        const Eigen::Matrix3d R_cw_ref = R_wc_ref.transpose();
        const Eigen::Vector3d t_cw_ref = -R_cw_ref * t_wc_ref;

        // T_rc = T_wc_ref^-1 * T_wc_curr
        const Eigen::Matrix3d R_rc = R_cw_ref * R_wc_curr;
        const Eigen::Vector3d t_rc = R_cw_ref * t_wc_curr + t_cw_ref;
        const Eigen::Vector3d O_r_in_c = -R_rc.transpose() * t_rc;

        for (const auto& m : matches) {
            const SiftKeypoint& kp_r = ref.keypoints[m.first];
            const SiftKeypoint& kp_c = result.extracted_2d_keypoints[m.second];

            // 1. Two-view VIO midpoint triangulation
            const Eigen::Vector3d d_r = Eigen::Vector3d(
                (static_cast<double>(kp_r.u) - ref.intrinsics.cx) / ref.intrinsics.fx,
                (static_cast<double>(kp_r.v) - ref.intrinsics.cy) / ref.intrinsics.fy,
                1.0).normalized();
            const Eigen::Vector3d d_c = Eigen::Vector3d(
                (static_cast<double>(kp_c.u) - scaled_K.cx) / scaled_K.fx,
                (static_cast<double>(kp_c.v) - scaled_K.cy) / scaled_K.fy,
                1.0).normalized();

            const Eigen::Vector3d d_r_in_c = R_rc.transpose() * d_r;
            const double e = std::clamp(d_c.dot(d_r_in_c), -1.0, 1.0);
            const double parallax_rad = std::acos(e);
            const double det = 1.0 - e * e;

            if (parallax_rad >= kMinParallaxRad &&
                parallax_rad <= kMaxParallaxRad &&
                det >= kTriangulationDetEps) {
                const double rhs0 = d_c.dot(O_r_in_c);
                const double rhs1 = -d_r_in_c.dot(O_r_in_c);
                const double s_c = (rhs0 + e * rhs1) / det;
                const double s_r = (e * rhs0 + rhs1) / det;
                if (s_c > static_cast<double>(min_depth_m) &&
                    s_r > static_cast<double>(min_depth_m)) {
                    const Eigen::Vector3d p_c =
                        0.5 * (s_c * d_c + (O_r_in_c + s_r * d_r_in_c));
                    const Eigen::Vector3d p_r = R_rc * p_c + t_rc;
                    if (p_c.z() >= static_cast<double>(min_depth_m) &&
                        p_c.z() <= static_cast<double>(max_depth_m) &&
                        p_r.z() >= static_cast<double>(min_depth_m) &&
                        p_r.z() <= static_cast<double>(max_depth_m)) {
                        const double uc = scaled_K.fx * (p_c.x() / p_c.z()) + scaled_K.cx;
                        const double vc = scaled_K.fy * (p_c.y() / p_c.z()) + scaled_K.cy;
                        const double ur = ref.intrinsics.fx * (p_r.x() / p_r.z()) + ref.intrinsics.cx;
                        const double vr = ref.intrinsics.fy * (p_r.y() / p_r.z()) + ref.intrinsics.cy;
                        const double err_c = std::hypot(uc - kp_c.u, vc - kp_c.v);
                        const double err_r = std::hypot(ur - kp_r.u, vr - kp_r.v);
                        if (err_c <= cfg.max_tri_reproj_err_px && err_r <= cfg.max_tri_reproj_err_px) {
                            const double parallax_deg = parallax_rad * kRadToDegD;
                            const float score = static_cast<float>(
                                parallax_deg / (1.0 + err_c + err_r));
                            const float conf = std::clamp(
                                static_cast<float>(parallax_deg / cfg.tri_conf_parallax_norm_deg) *
                                    std::clamp(static_cast<float>(1.0 / (1.0 + 0.5 * (err_c + err_r))),
                                               cfg.tri_err_conf_min, 1.0f),
                                cfg.tri_conf_min, cfg.tri_conf_max);
                            auto& slot = best_tri[m.second];
                            if (!slot.valid) {
                                ++triangulated_count;
                            }
                            if (!slot.valid || score > slot.score) {
                                slot.valid = true;
                                slot.p_w = (R_wc_curr * p_c + t_wc_curr).cast<float>();
                                slot.conf = conf;
                                slot.score = score;
                            }
                            continue;
                        }
                    }
                }
            }

            // 2. Pure-rotation / low-parallax fallback: project aligned node's 3D SIFT landmark
            if (ref.is_aligned_node &&
                kp_r.point_c.z() >= min_depth_m &&
                kp_r.point_c.z() <= max_depth_m &&
                kp_r.depth_weight >= cfg.landmark_min_depth_weight &&
                kp_r.point_c.allFinite()) {
                const Eigen::Vector3d p_w = R_wc_ref * kp_r.point_c.cast<double>() + t_wc_ref;
                const Eigen::Vector3d p_c = R_cw_curr * p_w + t_cw_curr;
                if (p_c.z() >= static_cast<double>(min_depth_m) &&
                    p_c.z() <= static_cast<double>(max_depth_m)) {
                    const double uc = scaled_K.fx * (p_c.x() / p_c.z()) + scaled_K.cx;
                    const double vc = scaled_K.fy * (p_c.y() / p_c.z()) + scaled_K.cy;
                    const float err_px = static_cast<float>(std::hypot(uc - kp_c.u, vc - kp_c.v));
                    if (err_px <= cfg.landmark_max_reproj_err_px) {
                        const float conf = std::clamp(
                            cfg.landmark_conf_scale * kp_r.depth_weight,
                            cfg.landmark_conf_min, cfg.landmark_conf_max);
                        auto& lm_slot = best_lm[m.second];
                        if (!lm_slot.valid ||
                            conf > lm_slot.conf ||
                            (conf == lm_slot.conf && err_px < lm_slot.reproj_err_px)) {
                            lm_slot.valid = true;
                            lm_slot.p_w = p_w.cast<float>();
                            lm_slot.conf = conf;
                            lm_slot.reproj_err_px = err_px;
                        }
                    }
                }
            }
        }
    }

    result.triangulated_world_pts.reserve(triangulated_count);
    for (size_t i = 0; i < n_curr; ++i) {
        if (best_tri[i].valid) {
            result.triangulated_world_pts.emplace_back(
                best_tri[i].p_w.x(), best_tri[i].p_w.y(), best_tri[i].p_w.z(), best_tri[i].conf);
        } else if (best_lm[i].valid) {
            result.matched_landmark_world_pts.emplace_back(
                best_lm[i].p_w.x(), best_lm[i].p_w.y(), best_lm[i].p_w.z(), best_lm[i].conf);
        }
    }

    return result;
}

std::vector<Eigen::Vector4f> SiftAnchorEstimator::GetLatestSiftPoints(
    const PoseGraph& graph,
    size_t max_points) const {
    std::vector<Eigen::Vector4f> out;
    if (max_points == 0) {
        return out;
    }

    const SiftAnchorConfig cfg{};
    const std::vector<SiftNodeSnapshot> recent =
        graph.GetRecentSiftNodeSnapshots(cfg.latest_sift_search_nodes, /*skip_empty_sift=*/false);
    for (const auto& node : recent) {
        if (node.sift_keypoints.empty()) {
            continue;
        }
        const Eigen::Matrix3f R_wc = node.T_wc.block<3, 3>(0, 0);
        const Eigen::Vector3f t_wc = node.T_wc.block<3, 1>(0, 3);
        out.reserve(std::min(max_points, node.sift_keypoints.size()));
        for (const auto& kp : node.sift_keypoints) {
            if (kp.point_c.z() > 0.0f && kp.depth_weight > 0.0f && kp.point_c.allFinite()) {
                const Eigen::Vector3f p_w = R_wc * kp.point_c + t_wc;
                out.emplace_back(
                    p_w.x(),
                    p_w.y(),
                    p_w.z(),
                    std::clamp(kp.depth_weight, 0.0f, 1.0f));
                if (out.size() >= max_points) {
                    break;
                }
            }
        }
        if (!out.empty()) {
            break;
        }
    }
    return out;
}

std::vector<Eigen::Vector4f> SiftAnchorEstimator::GetRecentSiftPoints(
    const PoseGraph& graph,
    size_t max_points,
    size_t max_keyframes) const {
    std::vector<Eigen::Vector4f> out;
    if (max_points == 0 || max_keyframes == 0) {
        return out;
    }

    const std::vector<SiftNodeSnapshot> recent =
        graph.GetRecentSiftNodeSnapshots(max_keyframes, /*skip_empty_sift=*/true);
    out.reserve(max_points);
    for (const auto& node : recent) {
        if (out.size() >= max_points) {
            break;
        }
        const Eigen::Matrix3f R_wc = node.T_wc.block<3, 3>(0, 0);
        const Eigen::Vector3f t_wc = node.T_wc.block<3, 1>(0, 3);
        for (const auto& kp : node.sift_keypoints) {
            if (kp.point_c.z() > 0.0f && kp.depth_weight > 0.0f && kp.point_c.allFinite()) {
                const Eigen::Vector3f p_w = R_wc * kp.point_c + t_wc;
                out.emplace_back(
                    p_w.x(),
                    p_w.y(),
                    p_w.z(),
                    std::clamp(kp.depth_weight, 0.0f, 1.0f));
                if (out.size() >= max_points) {
                    break;
                }
            }
        }
    }
    return out;
}

}  // namespace pocketscan

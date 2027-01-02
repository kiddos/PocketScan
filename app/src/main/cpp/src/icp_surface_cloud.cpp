#include "projective_icp.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "sift_features.h"

namespace pocketscan {

namespace {

constexpr float kCloudBinTolMinM = 0.04f;
constexpr float kCloudBinTolRel = 0.025f;
constexpr float kCloudNormalStepTolMinM = 0.05f;
constexpr float kCloudNormalStepTolRel = 0.035f;
constexpr int kMinCloudMaxDim = 16;
constexpr int kMinCloudDim = 8;
constexpr float kMinNormalSqNormEps = 1e-10f;

}  // namespace

OrganizedSurfaceCloud BuildOrganizedSurfaceCloud(
    const MetricKeyframe& keyframe,
    int max_dim,
    const std::vector<SiftKeypoint>* precomputed_2d_sift,
    float min_icp_depth_m,
    float max_valid_depth_m) {
    OrganizedSurfaceCloud cloud;
    const int w = keyframe.depth_intrinsics.width;
    const int h = keyframe.depth_intrinsics.height;
    if (w <= 0 || h <= 0 ||
        keyframe.depth_intrinsics.fx <= 0.0f ||
        keyframe.depth_intrinsics.fy <= 0.0f ||
        keyframe.metric_depth_m.size() != static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return cloud;
    }

    const int stride = std::max(1, std::max(w, h) / std::max(kMinCloudMaxDim, max_dim));
    const int icp_w = w / stride;
    const int icp_h = h / stride;
    if (icp_w < kMinCloudDim || icp_h < kMinCloudDim) {
        return cloud;
    }

    cloud.intrinsics = keyframe.depth_intrinsics.ScaleTo(icp_w, icp_h);
    const size_t total = static_cast<size_t>(icp_w) * static_cast<size_t>(icp_h);
    cloud.points_c.assign(total, Eigen::Vector3f::Zero());
    cloud.normals_c.assign(total, Eigen::Vector3f::Zero());

    // Block-average consistent depth samples per stride x stride bin to cut variance
    for (int iv = 0; iv < icp_h; ++iv) {
        const int v_start = iv * stride;
        const int v_end = std::min(h, v_start + stride);
        const int v_center = (v_start + v_end) / 2;
        for (int iu = 0; iu < icp_w; ++iu) {
            const int u_start = iu * stride;
            const int u_end = std::min(w, u_start + stride);
            const int u_center = (u_start + u_end) / 2;

            float z_ref = keyframe.metric_depth_m[static_cast<size_t>(v_center * w + u_center)];
            if (z_ref < min_icp_depth_m || z_ref > max_valid_depth_m || !std::isfinite(z_ref)) {
                z_ref = 0.0f;
                for (int y = v_start; y < v_end && z_ref == 0.0f; ++y) {
                    for (int x = u_start; x < u_end; ++x) {
                        const float candidate = keyframe.metric_depth_m[static_cast<size_t>(y * w + x)];
                        if (candidate >= min_icp_depth_m && candidate <= max_valid_depth_m && std::isfinite(candidate)) {
                            z_ref = candidate;
                            break;
                        }
                    }
                }
            }
            if (z_ref <= 0.0f) {
                continue;
            }

            double z_sum = 0.0;
            double u_sum = 0.0;
            double v_sum = 0.0;
            int cnt = 0;
            const float bin_tol = std::max(kCloudBinTolMinM, kCloudBinTolRel * z_ref);
            for (int y = v_start; y < v_end; ++y) {
                for (int x = u_start; x < u_end; ++x) {
                    const float z = keyframe.metric_depth_m[static_cast<size_t>(y * w + x)];
                    if (z >= min_icp_depth_m && z <= max_valid_depth_m && std::isfinite(z) && std::abs(z - z_ref) <= bin_tol) {
                        z_sum += static_cast<double>(z);
                        u_sum += static_cast<double>(x);
                        v_sum += static_cast<double>(y);
                        ++cnt;
                    }
                }
            }
            if (cnt == 0) {
                continue;
            }
            const float z_avg = static_cast<float>(z_sum / cnt);
            const float u_avg = static_cast<float>(u_sum / cnt);
            const float v_avg = static_cast<float>(v_sum / cnt);
            const size_t idx = static_cast<size_t>(iv * icp_w + iu);
            cloud.points_c[idx] = Eigen::Vector3f(
                (u_avg - keyframe.depth_intrinsics.cx) * z_avg / keyframe.depth_intrinsics.fx,
                (v_avg - keyframe.depth_intrinsics.cy) * z_avg / keyframe.depth_intrinsics.fy,
                z_avg);
        }
    }

    // Compute smooth central-difference surface normals facing camera (-Z)
    for (int iv = 1; iv < icp_h - 1; ++iv) {
        for (int iu = 1; iu < icp_w - 1; ++iu) {
            const size_t idx = static_cast<size_t>(iv * icp_w + iu);
            const Eigen::Vector3f& p = cloud.points_c[idx];
            if (p.z() <= 0.0f) {
                continue;
            }

            const Eigen::Vector3f& pl = cloud.points_c[idx - 1];
            const Eigen::Vector3f& pr = cloud.points_c[idx + 1];
            const Eigen::Vector3f& pu = cloud.points_c[idx - icp_w];
            const Eigen::Vector3f& pd = cloud.points_c[idx + icp_w];

            const float normal_step_tol = std::max(kCloudNormalStepTolMinM, kCloudNormalStepTolRel * p.z());
            auto diff_pair = [&p, normal_step_tol](const Eigen::Vector3f& neg, const Eigen::Vector3f& pos, Eigen::Vector3f& out) {
                const bool ok_neg = (neg.z() > 0.0f && std::abs(neg.z() - p.z()) <= normal_step_tol);
                const bool ok_pos = (pos.z() > 0.0f && std::abs(pos.z() - p.z()) <= normal_step_tol);
                if (ok_neg && ok_pos) {
                    out = pos - neg;
                    return true;
                }
                if (ok_pos) {
                    out = pos - p;
                    return true;
                }
                if (ok_neg) {
                    out = p - neg;
                    return true;
                }
                return false;
            };

            Eigen::Vector3f dp_du, dp_dv;
            if (!diff_pair(pl, pr, dp_du) || !diff_pair(pu, pd, dp_dv)) {
                continue;
            }

            Eigen::Vector3f n = dp_dv.cross(dp_du);
            const float norm_sq = n.squaredNorm();
            if (norm_sq < kMinNormalSqNormEps) {
                continue;
            }
            n /= std::sqrt(norm_sq);
            if (n.dot(-p) < 0.0f) {
                n = -n;
            }
            cloud.normals_c[idx] = n;
            ++cloud.valid_count;
        }
    }

    if (precomputed_2d_sift != nullptr) {
        cloud.sift_intrinsics = keyframe.depth_intrinsics;
        cloud.sift_keypoints = *precomputed_2d_sift;
        PopulateSiftKeypointDepths(keyframe, cloud.sift_keypoints);
    } else {
        ExtractSiftFeatures(
            keyframe, cloud.sift_intrinsics, cloud.sift_keypoints);
    }
    return cloud;
}

}  // namespace pocketscan

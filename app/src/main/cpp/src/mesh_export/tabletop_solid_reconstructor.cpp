#include "mesh_export/tabletop_solid_reconstructor.h"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <random>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "mesh_export/mesh_export_log.h"
#include "mesh_export/mesh_topology.h"
#include "mesh_export/screened_poisson.h"

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr double kDegToRadD = kPiD / 180.0;
constexpr double kBboxSentinel = 1e9;
constexpr double kMinExtentEps = 1e-4;
constexpr double kMinNormalNormEps = 1e-8;
constexpr double kMinFaceNormalNormEps = 1e-12;
constexpr double kCutRatioEps = 1e-6;
constexpr uint64_t kCellKeyShiftX = 40;
constexpr uint64_t kCellKeyShiftY = 20;

struct TabletopSolidConfig {
    // Support plane detection
    size_t min_mesh_verts = 100;
    double dist_thresh_y_span_ratio = 0.015;
    double min_dist_thresh_m = 0.005;
    double max_dist_thresh_m = 0.015;
    double min_tilt_deg = 1.0;
    double max_tilt_deg = 45.0;
    double y_candidate_fraction = 0.55;
    double min_candidate_ny = 0.70;
    size_t min_candidates = 30;
    size_t max_ransac_candidates = 4000;
    size_t max_all_subsample = 2000;
    unsigned int ransac_seed = 42;
    int ransac_iterations = 250;
    double above_plane_band_factor = 2.5;
    size_t min_above_plane_pct = 55;
    size_t min_best_score = 20;
    size_t min_inliers_cap = 200;
    size_t min_inliers_floor = 30;
    size_t min_inliers_vert_divisor = 20;
    double min_inlier_ratio = 0.08;
    size_t min_above_obj_divisor = 25;

    // Support plane removal
    double min_plane_margin_m = 0.004;
    double flat_face_ny_thresh = 0.85;
    size_t min_kept_tris = 32;
    size_t min_keep_cluster_cap = 1200;
    size_t min_keep_cluster_floor = 80;
    size_t min_keep_cluster_divisor = 20;

    // Visibility envelope mesh
    double env_pad_ratio = 0.06;
    double min_env_pad_m = 0.02;
    double max_env_pad_m = 0.08;
    int min_grid_dim_cap = 20;
    int max_grid_dim_cap = 80;
    int min_grid_dim_floor = 16;
    double min_env_voxel_m = 0.006;
    double below_plane_voxel_factor = -1.25;
    size_t max_camera_views = 32;
    size_t few_views_threshold = 4;
    double min_free_clearance_m = 0.025;
    double free_clearance_voxel_factor = 1.5;
    double min_valid_depth_m = 0.05;
    double surface_nets_near_w = 0.4;
    double surface_nets_far_w = 0.6;
    int env_max_grid_dim = 64;
    int env_taubin_iterations = 3;
    double taubin_lambda = 0.5;
    double taubin_mu = -0.53;

    // Tabletop reconstruction & cleanup
    double max_cut_ratio = 0.80;
    double min_object_height_m = 0.01;
    double min_trim_offset_m = 0.0015;
    double default_trim_offset_m = 0.0005;
    size_t debris_min_keep_cap = 500;
    size_t debris_min_keep_floor = 20;
    size_t debris_max_tri_divisor = 50;
    int hole_fill_passes = 2;
    int hole_fill_max_edges = 100000;
    int hole_fill_retry_fairing_iters = 2;
    int hole_fill_post_decimate_fairing_iters = 1;
};

}  // namespace

SupportPlaneResult DetectHorizontalSupportPlane(
    const open3d::geometry::TriangleMesh& mesh,
    double max_tilt_deg,
    double inlier_dist_m) {
    const TabletopSolidConfig cfg{};
    SupportPlaneResult result;
    const size_t n_verts = mesh.vertices_.size();
    if (n_verts < cfg.min_mesh_verts || mesh.triangles_.empty()) {
        return result;
    }

    open3d::geometry::TriangleMesh tmp;
    const std::vector<Eigen::Vector3d>* normals_ptr = &mesh.vertex_normals_;
    if (mesh.vertex_normals_.size() != n_verts) {
        tmp.vertices_ = mesh.vertices_;
        tmp.triangles_ = mesh.triangles_;
        tmp.ComputeVertexNormals(true);
        normals_ptr = &tmp.vertex_normals_;
    }

    double y_min = std::numeric_limits<double>::max();
    double y_max = std::numeric_limits<double>::lowest();
    for (const auto& v : mesh.vertices_) {
        if (!v.allFinite()) continue;
        y_min = std::min(y_min, v.y());
        y_max = std::max(y_max, v.y());
    }
    const double y_span = y_max - y_min;
    if (y_span < kMinExtentEps) {
        return result;
    }

    const double dist_thresh = std::clamp(
        std::max(inlier_dist_m, cfg.dist_thresh_y_span_ratio * y_span),
        cfg.min_dist_thresh_m, cfg.max_dist_thresh_m);
    const double min_ny = std::cos(std::clamp(max_tilt_deg, cfg.min_tilt_deg, cfg.max_tilt_deg) * kDegToRadD);
    const double y_cand_max = y_min + cfg.y_candidate_fraction * y_span;

    std::vector<size_t> cand_indices;
    cand_indices.reserve(n_verts / 2);
    for (size_t i = 0; i < n_verts; ++i) {
        const auto& v = mesh.vertices_[i];
        const auto& n = (*normals_ptr)[i];
        if (!v.allFinite() || !n.allFinite()) continue;
        if (v.y() <= y_cand_max && std::abs(n.y()) >= cfg.min_candidate_ny) {
            cand_indices.push_back(i);
        }
    }
    if (cand_indices.size() < cfg.min_candidates) {
        return result;
    }

    // Subsample deterministically for fast RANSAC scoring
    std::vector<Eigen::Vector3d> cands;
    const size_t max_cands = cfg.max_ransac_candidates;
    const size_t stride = std::max<size_t>(1, cand_indices.size() / max_cands);
    cands.reserve(std::min(max_cands, cand_indices.size()));
    for (size_t i = 0; i < cand_indices.size(); i += stride) {
        cands.push_back(mesh.vertices_[cand_indices[i]]);
    }
    if (cands.size() < cfg.min_candidates) {
        return result;
    }

    // Subsample all mesh vertices to verify supporting-plane property
    std::vector<Eigen::Vector3d> all_sub;
    const size_t all_stride = std::max<size_t>(1, n_verts / cfg.max_all_subsample);
    all_sub.reserve(std::min(cfg.max_all_subsample, n_verts));
    for (size_t i = 0; i < n_verts; i += all_stride) {
        if (mesh.vertices_[i].allFinite()) {
            all_sub.push_back(mesh.vertices_[i]);
        }
    }

    std::mt19937 rng(cfg.ransac_seed);
    std::uniform_int_distribution<size_t> dist(0, cands.size() - 1);

    size_t best_score = 0;
    Eigen::Vector3d best_n = Eigen::Vector3d::UnitY();
    double best_d = 0.0;

    for (int iter = 0; iter < cfg.ransac_iterations; ++iter) {
        const size_t i0 = dist(rng);
        const size_t i1 = dist(rng);
        const size_t i2 = dist(rng);
        if (i0 == i1 || i1 == i2 || i2 == i0) continue;

        const Eigen::Vector3d& p0 = cands[i0];
        const Eigen::Vector3d& p1 = cands[i1];
        const Eigen::Vector3d& p2 = cands[i2];
        Eigen::Vector3d n = (p1 - p0).cross(p2 - p0);
        const double n_len = n.norm();
        if (n_len < kMinNormalNormEps) continue;
        n /= n_len;
        if (n.y() < 0.0) n = -n;
        if (n.y() < min_ny) continue;

        const double d = -n.dot(p0);

        size_t inliers = 0;
        for (const auto& p : cands) {
            if (std::abs(n.dot(p) + d) <= dist_thresh) {
                ++inliers;
            }
        }
        if (inliers <= best_score) continue;

        // Require sufficient fraction of overall scene vertices to lie on or above this plane
        size_t above_or_on = 0;
        for (const auto& p : all_sub) {
            if (n.dot(p) + d >= -cfg.above_plane_band_factor * dist_thresh) {
                ++above_or_on;
            }
        }
        if (above_or_on * 100 < all_sub.size() * cfg.min_above_plane_pct) {
            continue;
        }

        best_score = inliers;
        best_n = n;
        best_d = d;
    }

    if (best_score < cfg.min_best_score) {
        return result;
    }

    // Refine plane via PCA on all full-mesh inliers
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> inlier_pts;
    inlier_pts.reserve(n_verts / 4);
    for (size_t i = 0; i < n_verts; ++i) {
        const auto& v = mesh.vertices_[i];
        if (!v.allFinite()) continue;
        if (std::abs(best_n.dot(v) + best_d) <= dist_thresh) {
            inlier_pts.push_back(v);
            mean += v;
        }
    }

    const size_t min_inliers = std::min(
        cfg.min_inliers_cap,
        std::max(cfg.min_inliers_floor, n_verts / cfg.min_inliers_vert_divisor));
    const double ratio = static_cast<double>(inlier_pts.size()) / static_cast<double>(n_verts);
    if (inlier_pts.size() < min_inliers || ratio < cfg.min_inlier_ratio) {
        return result;
    }

    mean /= static_cast<double>(inlier_pts.size());
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (const auto& p : inlier_pts) {
        const Eigen::Vector3d q = p - mean;
        cov.noalias() += q * q.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cov);
    Eigen::Vector3d refined_n = eig.eigenvectors().col(0);
    if (refined_n.y() < 0.0) refined_n = -refined_n;
    if (refined_n.y() >= min_ny) {
        best_n = refined_n.normalized();
        best_d = -best_n.dot(mean);
    }

    // Verify substantial 3D object geometry exists above the table plane
    size_t above_obj_verts = 0;
    for (const auto& v : mesh.vertices_) {
        if (v.allFinite() && (best_n.dot(v) + best_d) > cfg.above_plane_band_factor * dist_thresh) {
            ++above_obj_verts;
        }
    }
    if (above_obj_verts < std::max(cfg.min_inliers_floor, n_verts / cfg.min_above_obj_divisor)) {
        return result;
    }

    result.found = true;
    result.normal = best_n;
    result.d = best_d;
    result.inlier_count = inlier_pts.size();
    result.inlier_ratio = ratio;
    POCKETSCAN_MESH_LOGI("DetectHorizontalSupportPlane: found n=(%.3f,%.3f,%.3f) d=%.4f inliers=%zu (%.1f%%)",
         result.normal.x(), result.normal.y(), result.normal.z(), result.d,
         result.inlier_count, result.inlier_ratio * 100.0);
    return result;
}

size_t RemoveSupportPlaneAndKeepObjects(
    open3d::geometry::TriangleMesh& mesh,
    const SupportPlaneResult& plane,
    double plane_margin_m) {
    if (!plane.found || mesh.vertices_.empty() || mesh.triangles_.empty()) {
        return 0;
    }

    const size_t orig_tri_count = mesh.triangles_.size();
    const std::vector<Eigen::Vector3d> orig_verts = mesh.vertices_;
    const std::vector<Eigen::Vector3d> orig_cols = mesh.vertex_colors_;
    const std::vector<Eigen::Vector3d> orig_nrms = mesh.vertex_normals_;
    const std::vector<Eigen::Vector3i> orig_tris = mesh.triangles_;

    const TabletopSolidConfig cfg{};
    const double margin = std::max(cfg.min_plane_margin_m, plane_margin_m);
    std::vector<double> heights(mesh.vertices_.size(), 0.0);
    for (size_t i = 0; i < mesh.vertices_.size(); ++i) {
        heights[i] = plane.normal.dot(mesh.vertices_[i]) + plane.d;
    }

    std::vector<Eigen::Vector3i> kept_tris;
    kept_tris.reserve(orig_tri_count);
    for (const auto& t : mesh.triangles_) {
        const double h0 = heights[static_cast<size_t>(t.x())];
        const double h1 = heights[static_cast<size_t>(t.y())];
        const double h2 = heights[static_cast<size_t>(t.z())];
        if (h0 <= margin && h1 <= margin && h2 <= margin) {
            continue;
        }
        const double h_cent = (h0 + h1 + h2) / 3.0;
        if (h_cent <= 0.5 * margin) {
            const Eigen::Vector3d& p0 = mesh.vertices_[static_cast<size_t>(t.x())];
            const Eigen::Vector3d& p1 = mesh.vertices_[static_cast<size_t>(t.y())];
            const Eigen::Vector3d& p2 = mesh.vertices_[static_cast<size_t>(t.z())];
            const Eigen::Vector3d fn = (p1 - p0).cross(p2 - p0);
            const double fn_len = fn.norm();
            if (fn_len > kMinFaceNormalNormEps && std::abs(fn.dot(plane.normal)) / fn_len > cfg.flat_face_ny_thresh) {
                continue;
            }
        }
        kept_tris.push_back(t);
    }

    if (kept_tris.size() < cfg.min_kept_tris) {
        return 0;
    }

    mesh.triangles_ = std::move(kept_tris);
    mesh.RemoveUnreferencedVertices();

    // Keep all significant 3D object clusters above the table plane
    auto [cids, ccounts, careas] = mesh.ClusterConnectedTriangles();
    if (ccounts.size() > 1) {
        std::vector<double> cluster_max_h(ccounts.size(), -kBboxSentinel);
        for (size_t ti = 0; ti < mesh.triangles_.size(); ++ti) {
            const size_t cid = static_cast<size_t>(cids[ti]);
            const auto& t = mesh.triangles_[ti];
            for (int k = 0; k < 3; ++k) {
                const double h = plane.normal.dot(mesh.vertices_[static_cast<size_t>(t[k])]) + plane.d;
                cluster_max_h[cid] = std::max(cluster_max_h[cid], h);
            }
        }

        size_t max_tri = 0;
        for (size_t c = 0; c < ccounts.size(); ++c) {
            if (cluster_max_h[c] > cfg.above_plane_band_factor * margin) {
                max_tri = std::max(max_tri, ccounts[c]);
            }
        }
        const size_t min_keep = std::min(
            cfg.min_keep_cluster_cap,
            std::max(cfg.min_keep_cluster_floor, max_tri / cfg.min_keep_cluster_divisor));
        std::vector<size_t> to_remove;
        for (size_t ti = 0; ti < cids.size(); ++ti) {
            const size_t cid = static_cast<size_t>(cids[ti]);
            if (ccounts[cid] < min_keep || cluster_max_h[cid] <= cfg.above_plane_band_factor * margin) {
                to_remove.push_back(ti);
            }
        }
        if (to_remove.size() < mesh.triangles_.size()) {
            mesh.RemoveTrianglesByIndex(to_remove);
            mesh.RemoveUnreferencedVertices();
        }
    }

    if (mesh.vertices_.size() < cfg.min_kept_tris || mesh.triangles_.size() < cfg.min_kept_tris) {
        mesh.vertices_ = orig_verts;
        mesh.vertex_colors_ = orig_cols;
        mesh.vertex_normals_ = orig_nrms;
        mesh.triangles_ = orig_tris;
        return 0;
    }

    mesh.ComputeVertexNormals(true);
    const size_t removed = orig_tri_count - mesh.triangles_.size();
    POCKETSCAN_MESH_LOGI("RemoveSupportPlaneAndKeepObjects: removed=%zu tris, remaining=(%zu verts, %zu tris)",
         removed, mesh.vertices_.size(), mesh.triangles_.size());
    return removed;
}


std::shared_ptr<open3d::geometry::TriangleMesh> BuildVisibilityEnvelopeMesh(
    const open3d::geometry::TriangleMesh& object_mesh,
    const std::vector<MetricKeyframe>& keyframes,
    const SupportPlaneResult* support_plane,
    int max_grid_dim) {
    if (object_mesh.vertices_.empty()) {
        return nullptr;
    }

    const TabletopSolidConfig cfg{};
    Eigen::Vector3d bb_min(kBboxSentinel, kBboxSentinel, kBboxSentinel);
    Eigen::Vector3d bb_max(-kBboxSentinel, -kBboxSentinel, -kBboxSentinel);
    for (const auto& v : object_mesh.vertices_) {
        if (!v.allFinite()) continue;
        bb_min = bb_min.cwiseMin(v);
        bb_max = bb_max.cwiseMax(v);
    }
    const Eigen::Vector3d extent = bb_max - bb_min;
    const double max_ext = extent.maxCoeff();
    if (max_ext < kMinExtentEps) {
        return nullptr;
    }

    const double pad = std::clamp(cfg.env_pad_ratio * max_ext, cfg.min_env_pad_m, cfg.max_env_pad_m);
    bb_min -= Eigen::Vector3d::Constant(pad);
    bb_max += Eigen::Vector3d::Constant(pad);
    const Eigen::Vector3d padded_ext = bb_max - bb_min;

    const int clamped_max_dim = std::clamp(max_grid_dim, cfg.min_grid_dim_cap, cfg.max_grid_dim_cap);
    const double h = std::max(cfg.min_env_voxel_m, padded_ext.maxCoeff() / static_cast<double>(clamped_max_dim - 2));
    const int nx = std::clamp(static_cast<int>(std::ceil(padded_ext.x() / h)) + 2, cfg.min_grid_dim_floor, clamped_max_dim);
    const int ny = std::clamp(static_cast<int>(std::ceil(padded_ext.y() / h)) + 2, cfg.min_grid_dim_floor, clamped_max_dim);
    const int nz = std::clamp(static_cast<int>(std::ceil(padded_ext.z() / h)) + 2, cfg.min_grid_dim_floor, clamped_max_dim);

    auto grid_idx = [nx, ny](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
               static_cast<size_t>(nx) + static_cast<size_t>(x);
    };

    enum VoxelState : uint8_t {
        kUnknown = 0,
        kSurfaceProtected = 1,
        kFree = 2,
        kExterior = 3
    };
    std::vector<uint8_t> state(static_cast<size_t>(nx) * ny * nz, kUnknown);

    // 1. Protect 1-voxel neighborhood around observed object vertices
    for (const auto& v : object_mesh.vertices_) {
        if (!v.allFinite()) continue;
        const int gx = static_cast<int>(std::floor((v.x() - bb_min.x()) / h));
        const int gy = static_cast<int>(std::floor((v.y() - bb_min.y()) / h));
        const int gz = static_cast<int>(std::floor((v.z() - bb_min.z()) / h));
        for (int dz = -1; dz <= 1; ++dz) {
            const int z = gz + dz;
            if (z <= 0 || z >= nz - 1) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                const int y = gy + dy;
                if (y <= 0 || y >= ny - 1) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    const int x = gx + dx;
                    if (x <= 0 || x >= nx - 1) continue;
                    state[grid_idx(x, y, z)] = kSurfaceProtected;
                }
            }
        }
    }

    // 2. Mark voxels strictly below the fitted tabletop plane as FREE
    if (support_plane != nullptr && support_plane->found) {
        const double below_thresh = cfg.below_plane_voxel_factor * h;
        for (int z = 1; z < nz - 1; ++z) {
            const double wz = bb_min.z() + (z + 0.5) * h;
            for (int y = 1; y < ny - 1; ++y) {
                const double wy = bb_min.y() + (y + 0.5) * h;
                for (int x = 1; x < nx - 1; ++x) {
                    const size_t id = grid_idx(x, y, z);
                    if (state[id] == kSurfaceProtected) continue;
                    const double wx = bb_min.x() + (x + 0.5) * h;
                    if (support_plane->normal.dot(Eigen::Vector3d(wx, wy, wz)) + support_plane->d < below_thresh) {
                        state[id] = kFree;
                    }
                }
            }
        }
    }

    // 3. Ray-carve FREE voxels using subsampled keyframes
    struct CamView {
        Eigen::Matrix3d R_cw;
        Eigen::Vector3d t_cw;
        Intrinsics K;
        const float* depth = nullptr;
    };
    std::vector<CamView> views;
    if (!keyframes.empty()) {
        const size_t max_kfs = cfg.max_camera_views;
        const size_t kf_stride = std::max<size_t>(1, keyframes.size() / max_kfs);
        views.reserve(max_kfs);
        for (size_t i = 0; i < keyframes.size(); i += kf_stride) {
            const auto& kf = keyframes[i];
            if (kf.metric_depth_m.empty() || kf.depth_intrinsics.width <= 0 || kf.depth_intrinsics.height <= 0) {
                continue;
            }
            CamView cv;
            const Eigen::Matrix4d T_cw = kf.T_wc.cast<double>().inverse();
            cv.R_cw = T_cw.block<3, 3>(0, 0);
            cv.t_cw = T_cw.block<3, 1>(0, 3);
            cv.K = kf.depth_intrinsics;
            cv.depth = kf.metric_depth_m.data();
            views.push_back(cv);
        }
    }

    if (!views.empty()) {
        const int min_free_votes = (views.size() <= cfg.few_views_threshold) ? 1 : 2;
        const double clearance = std::max(cfg.min_free_clearance_m, cfg.free_clearance_voxel_factor * h);
        for (int z = 1; z < nz - 1; ++z) {
            const double wz = bb_min.z() + (z + 0.5) * h;
            for (int y = 1; y < ny - 1; ++y) {
                const double wy = bb_min.y() + (y + 0.5) * h;
                for (int x = 1; x < nx - 1; ++x) {
                    const size_t id = grid_idx(x, y, z);
                    if (state[id] != kUnknown) continue;
                    const Eigen::Vector3d pw(bb_min.x() + (x + 0.5) * h, wy, wz);
                    int free_votes = 0;
                    int occ_votes = 0;
                    for (const auto& cam : views) {
                        const Eigen::Vector3d pc = cam.R_cw * pw + cam.t_cw;
                        if (pc.z() <= cfg.min_valid_depth_m) continue;
                        const int u = static_cast<int>(std::round(pc.x() * cam.K.fx / pc.z() + cam.K.cx));
                        const int v = static_cast<int>(std::round(pc.y() * cam.K.fy / pc.z() + cam.K.cy));
                        if (u < 0 || u >= cam.K.width || v < 0 || v >= cam.K.height) continue;
                        const float d = cam.depth[v * cam.K.width + u];
                        if (d <= static_cast<float>(cfg.min_valid_depth_m)) continue;
                        if (pc.z() < static_cast<double>(d) - clearance) {
                            ++free_votes;
                        } else {
                            ++occ_votes;
                        }
                    }
                    if (free_votes >= min_free_votes && free_votes > occ_votes) {
                        state[id] = kFree;
                    }
                }
            }
        }
    }

    // 4. Exterior 6-connected BFS flood fill from the outer boundary
    std::queue<std::tuple<int, int, int>> bfs;
    for (int z = 0; z < nz; ++z) {
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1 || z == 0 || z == nz - 1) {
                    const size_t id = grid_idx(x, y, z);
                    state[id] = kExterior;
                    bfs.emplace(x, y, z);
                }
            }
        }
    }
    const bool flood_through_unknown = views.empty();
    const int dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    while (!bfs.empty()) {
        const auto [x, y, z] = bfs.front();
        bfs.pop();
        for (const auto& d : dirs) {
            const int nx_i = x + d[0];
            const int ny_i = y + d[1];
            const int nz_i = z + d[2];
            if (nx_i < 0 || nx_i >= nx || ny_i < 0 || ny_i >= ny || nz_i < 0 || nz_i >= nz) {
                continue;
            }
            const size_t nid = grid_idx(nx_i, ny_i, nz_i);
            const uint8_t st = state[nid];
            if (st == kFree || (flood_through_unknown && st == kUnknown)) {
                state[nid] = kExterior;
                bfs.emplace(nx_i, ny_i, nz_i);
            }
        }
    }

    // 5. Extract closed dual SurfaceNets mesh between Interior (!= kExterior) and Exterior (== kExterior)
    struct DualAccum {
        Eigen::Vector3d pos_sum = Eigen::Vector3d::Zero();
        int count = 0;
        int v_idx = -1;
    };
    absl::flat_hash_map<uint64_t, DualAccum> dual_cells;
    auto cell_key = [](int cx, int cy, int cz) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << kCellKeyShiftX) |
               (static_cast<uint64_t>(static_cast<uint32_t>(cy)) << kCellKeyShiftY) |
               static_cast<uint64_t>(static_cast<uint32_t>(cz));
    };
    struct Quad {
        uint64_t c[4];
        bool flip;
    };
    std::vector<Quad> quads;
    const int ax_nbrs[3][3] = {{1,0,0},{0,1,0},{0,0,1}};

    for (int z = 0; z < nz - 1; ++z) {
        for (int y = 0; y < ny - 1; ++y) {
            for (int x = 0; x < nx - 1; ++x) {
                const bool ext0 = (state[grid_idx(x, y, z)] == kExterior);
                for (int axis = 0; axis < 3; ++axis) {
                    const int x1 = x + ax_nbrs[axis][0];
                    const int y1 = y + ax_nbrs[axis][1];
                    const int z1 = z + ax_nbrs[axis][2];
                    const bool ext1 = (state[grid_idx(x1, y1, z1)] == kExterior);
                    if (ext0 == ext1) continue;

                    const Eigen::Vector3d p0 = bb_min + Eigen::Vector3d(x + 0.5, y + 0.5, z + 0.5) * h;
                    const Eigen::Vector3d p1 = bb_min + Eigen::Vector3d(x1 + 0.5, y1 + 0.5, z1 + 0.5) * h;
                    const Eigen::Vector3d crossing = ext0
                        ? (cfg.surface_nets_near_w * p0 + cfg.surface_nets_far_w * p1)
                        : (cfg.surface_nets_far_w * p0 + cfg.surface_nets_near_w * p1);

                    Quad q;
                    q.flip = ext0;
                    if (axis == 0) {
                        q.c[0] = cell_key(x, y - 1, z - 1);
                        q.c[1] = cell_key(x, y,     z - 1);
                        q.c[2] = cell_key(x, y,     z);
                        q.c[3] = cell_key(x, y - 1, z);
                    } else if (axis == 1) {
                        q.c[0] = cell_key(x - 1, y, z - 1);
                        q.c[1] = cell_key(x - 1, y, z);
                        q.c[2] = cell_key(x,     y, z);
                        q.c[3] = cell_key(x,     y, z - 1);
                    } else {
                        q.c[0] = cell_key(x - 1, y - 1, z);
                        q.c[1] = cell_key(x,     y - 1, z);
                        q.c[2] = cell_key(x,     y,     z);
                        q.c[3] = cell_key(x - 1, y,     z);
                    }
                    for (int k = 0; k < 4; ++k) {
                        auto& acc = dual_cells[q.c[k]];
                        acc.pos_sum += crossing;
                        acc.count += 1;
                    }
                    quads.push_back(q);
                }
            }
        }
    }

    if (quads.empty()) {
        return nullptr;
    }

    auto env = std::make_shared<open3d::geometry::TriangleMesh>();
    env->vertices_.reserve(dual_cells.size());
    for (auto& kv : dual_cells) {
        kv.second.v_idx = static_cast<int>(env->vertices_.size());
        env->vertices_.push_back(kv.second.pos_sum / static_cast<double>(std::max(1, kv.second.count)));
    }
    env->triangles_.reserve(quads.size() * 2);
    for (const auto& q : quads) {
        const int i0 = dual_cells[q.c[0]].v_idx;
        const int i1 = dual_cells[q.c[1]].v_idx;
        const int i2 = dual_cells[q.c[2]].v_idx;
        const int i3 = dual_cells[q.c[3]].v_idx;
        if (!q.flip) {
            env->triangles_.emplace_back(i0, i1, i2);
            env->triangles_.emplace_back(i0, i2, i3);
        } else {
            env->triangles_.emplace_back(i0, i2, i1);
            env->triangles_.emplace_back(i0, i3, i2);
        }
    }

    env->RemoveDuplicatedVertices();
    env->RemoveDegenerateTriangles();
    env->RemoveUnreferencedVertices();
    RepairNonManifoldEdges(*env);
    if (InspectMeshTopology(*env).boundary_edge_count > 0) {
        FillMeshHoles(*env, cfg.hole_fill_max_edges, /*force_watertight=*/true,
                      /*fairing_iterations=*/cfg.hole_fill_post_decimate_fairing_iters);
    }
    EnsureOutwardWinding(*env);
    env = env->FilterSmoothTaubin(cfg.env_taubin_iterations, cfg.taubin_lambda, cfg.taubin_mu);
    EnsureOutwardWinding(*env);
    env->ComputeVertexNormals(true);

    POCKETSCAN_MESH_LOGI("BuildVisibilityEnvelopeMesh: grid=%dx%dx%d h=%.4fm views=%zu -> (%zu verts, %zu tris)",
         nx, ny, nz, h, views.size(), env->vertices_.size(), env->triangles_.size());
    return env;
}


std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructTabletopSolid(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles,
    const std::vector<MetricKeyframe>* keyframes,
    const open3d::geometry::TriangleMesh* cached_envelope,
    std::shared_ptr<open3d::geometry::TriangleMesh>* out_built_envelope) {
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        return raw_mesh;
    }

    const TabletopSolidConfig cfg{};
    const auto t_start = std::chrono::steady_clock::now();
    POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid start: in=(%zu verts, %zu tris), auto_table=%d, cut_ratio=%.3f, poisson_depth=%d, flat_base=%d, kfs=%zu, cached_env=%d, max_tris=%zu",
         raw_mesh->vertices_.size(), raw_mesh->triangles_.size(),
         options.auto_remove_tabletop ? 1 : 0, options.plane_cut_height_ratio,
         options.poisson_depth, options.poisson_flat_base_cut ? 1 : 0,
         keyframes ? keyframes->size() : 0u, cached_envelope ? 1 : 0, max_triangles);

    // Stage 1 — Gravity-aligned horizontal tabletop plane detection & removal
    const auto t_s1 = std::chrono::steady_clock::now();
    raw_mesh->ComputeVertexNormals(true);
    SupportPlaneResult plane;
    if (options.auto_remove_tabletop) {
        plane = DetectHorizontalSupportPlane(*raw_mesh);
        if (plane.found) {
            RemoveSupportPlaneAndKeepObjects(*raw_mesh, plane);
        } else {
            POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid stage1: no horizontal support plane found");
        }
    }
    POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid stage1 done in %.1fms: plane_found=%d, (%zu verts, %zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s1).count(),
         plane.found ? 1 : 0, raw_mesh->vertices_.size(), raw_mesh->triangles_.size());

    // Stage 2 — Camera-consistent normals & coarse free-space visibility envelope
    const auto t_s2 = std::chrono::steady_clock::now();
    if (keyframes != nullptr && !keyframes->empty()) {
        OrientNormalsTowardCameras(*raw_mesh, *keyframes);
    }

    std::shared_ptr<open3d::geometry::TriangleMesh> built_env;
    const open3d::geometry::TriangleMesh* env_ptr = cached_envelope;
    const bool used_cached_env = (env_ptr != nullptr);
    if (env_ptr == nullptr && keyframes != nullptr && !keyframes->empty()) {
        built_env = BuildVisibilityEnvelopeMesh(
            *raw_mesh, *keyframes, plane.found ? &plane : nullptr, /*max_grid_dim=*/cfg.env_max_grid_dim);
        if (built_env) {
            env_ptr = built_env.get();
            if (out_built_envelope != nullptr) {
                *out_built_envelope = built_env;
            }
        }
    }
    POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid stage2 done in %.1fms: env=%s (%zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s2).count(),
         env_ptr ? (used_cached_env ? "cached" : "built") : "none",
         env_ptr ? env_ptr->triangles_.size() : 0u);

    // Stage 3 — Visibility-constrained Screened Poisson reconstruction
    double input_y_min = std::numeric_limits<double>::max();
    double input_y_max = std::numeric_limits<double>::lowest();
    for (const auto& v : raw_mesh->vertices_) {
        input_y_min = std::min(input_y_min, v.y());
        input_y_max = std::max(input_y_max, v.y());
    }
    const double cut_ratio = std::clamp(static_cast<double>(options.plane_cut_height_ratio), 0.0, cfg.max_cut_ratio);
    const double input_y_cut = input_y_min + cut_ratio * (input_y_max - input_y_min);

    const auto t_s3 = std::chrono::steady_clock::now();
    auto mesh = ReconstructScreenedPoisson(*raw_mesh, options, env_ptr);
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        POCKETSCAN_MESH_LOGW("ReconstructTabletopSolid: Poisson failed; falling back to PlaneCutCapFill");
        mesh = raw_mesh;
    }
    POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid stage3 done in %.1fms: (%zu verts, %zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s3).count(),
         mesh->vertices_.size(), mesh->triangles_.size());

    // Stage 4 — Precision flat-base plane cut & cap on the fitted tabletop plane
    const auto t_s4 = std::chrono::steady_clock::now();
    const size_t pre_cut_tris = mesh->triangles_.size();
    RepairNonManifoldEdges(*mesh);
    if (plane.found) {
        const Eigen::Matrix3d R_align =
            Eigen::Quaterniond::FromTwoVectors(plane.normal, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_inv = R_align.transpose();
        const Eigen::Vector3d p_on_plane = -plane.d * plane.normal;
        const double y_table_rot = (R_align * p_on_plane).y();

        double y_max_rot = -kBboxSentinel;
        for (auto& v : mesh->vertices_) {
            v = R_align * v;
            y_max_rot = std::max(y_max_rot, v.y());
        }
        for (auto& n : mesh->vertex_normals_) {
            n = R_align * n;
        }
        const double obj_height = std::max(cfg.min_object_height_m, y_max_rot - y_table_rot);
        const double trim_offset = (cut_ratio > kCutRatioEps)
            ? std::max(cfg.min_trim_offset_m, cut_ratio * obj_height)
            : cfg.default_trim_offset_m;
        ApplyHorizontalPlaneCutAndCap(*mesh, options.plane_cut_height_ratio, y_table_rot + trim_offset);

        for (auto& v : mesh->vertices_) {
            v = R_inv * v;
        }
        for (auto& n : mesh->vertex_normals_) {
            n = R_inv * n;
        }
    } else if (options.poisson_flat_base_cut) {
        ApplyHorizontalPlaneCutAndCap(*mesh, options.plane_cut_height_ratio, input_y_cut);
    }
    POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid stage4 cut+cap done in %.1fms: %zu -> %zu tris (mode=%s)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s4).count(),
         pre_cut_tris, mesh->triangles_.size(),
         plane.found ? "table_plane" : (options.poisson_flat_base_cut ? "y_cut" : "skipped"));

    // Stage 5 — Debris cleanup, watertight guarantee & manifold-safe quadric decimation
    {
        auto [cids, ccounts, careas] = mesh->ClusterConnectedTriangles();
        if (ccounts.size() > 1) {
            const size_t max_tri = *std::max_element(ccounts.begin(), ccounts.end());
            const size_t min_keep = std::min(
                cfg.debris_min_keep_cap,
                std::max(cfg.debris_min_keep_floor, max_tri / cfg.debris_max_tri_divisor));
            std::vector<size_t> to_remove;
            for (size_t i = 0; i < cids.size(); ++i) {
                if (ccounts[static_cast<size_t>(cids[i])] < min_keep) {
                    to_remove.push_back(i);
                }
            }
            if (!to_remove.empty() && to_remove.size() < mesh->triangles_.size()) {
                mesh->RemoveTrianglesByIndex(to_remove);
                mesh->RemoveUnreferencedVertices();
                POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid stage5 debris: clusters=%zu, removed=%zu tris (min_keep=%zu)",
                     ccounts.size(), to_remove.size(), min_keep);
            }
        }
    }

    RepairNonManifoldEdges(*mesh);
    for (int pass = 0; pass < cfg.hole_fill_passes; ++pass) {
        const size_t b_before = InspectMeshTopology(*mesh).boundary_edge_count;
        if (b_before == 0) {
            break;
        }
        FillMeshHoles(*mesh, cfg.hole_fill_max_edges, /*force_watertight=*/true,
                      pass == 0 ? options.hole_fairing_iterations : cfg.hole_fill_retry_fairing_iters);
        RepairNonManifoldEdges(*mesh);
        const size_t b_after = InspectMeshTopology(*mesh).boundary_edge_count;
        POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid hole-fill pass %d: boundary %zu -> %zu", pass, b_before, b_after);
    }

    if (max_triangles > 0 && mesh->triangles_.size() > max_triangles) {
        const size_t pre_dec = mesh->triangles_.size();
        const auto t_dec = std::chrono::steady_clock::now();
        mesh = mesh->SimplifyQuadricDecimation(static_cast<int>(max_triangles));
        POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid decimate: %zu -> %zu tris in %.1fms",
             pre_dec, mesh->triangles_.size(),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec).count());
    }

    RepairNonManifoldEdges(*mesh);
    if (InspectMeshTopology(*mesh).boundary_edge_count > 0) {
        FillMeshHoles(*mesh, cfg.hole_fill_max_edges, /*force_watertight=*/true,
                      /*fairing_iterations=*/cfg.hole_fill_post_decimate_fairing_iters);
        RepairNonManifoldEdges(*mesh);
    }
    EnsureOutwardWinding(*mesh);
    mesh->ComputeVertexNormals(true);

    const MeshWatertightStats final_topo = InspectMeshTopology(*mesh);
    POCKETSCAN_MESH_LOGI("ReconstructTabletopSolid done in %.1fms: (%zu verts, %zu tris), watertight=%d, boundary=%zu, non_manifold=%zu, rss=%.1fMB",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(),
         mesh->vertices_.size(), mesh->triangles_.size(),
         final_topo.is_watertight ? 1 : 0, final_topo.boundary_edge_count,
         final_topo.non_manifold_edge_count, pocketscan::log::GetProcessRssMb());
    return mesh;
}


std::shared_ptr<open3d::geometry::TriangleMesh> TabletopSolidReconstructor::Reconstruct(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportContext& ctx) const {
    return ReconstructTabletopSolid(
        std::move(raw_mesh),
        ctx.options,
        ctx.max_triangles,
        ctx.keyframes,
        ctx.cached_envelope,
        ctx.out_built_envelope);
}

}  // namespace pocketscan

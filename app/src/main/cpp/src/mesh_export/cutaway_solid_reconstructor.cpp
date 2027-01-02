#include "mesh_export/cutaway_solid_reconstructor.h"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "mesh_export/mesh_export_log.h"
#include "mesh_export/mesh_topology.h"
#include "mesh_export/volumetric_utils.h"

namespace pocketscan {

namespace {

constexpr double kBboxSentinel = 1e9;
constexpr double kMillimetersToMeters = 0.001;
constexpr double kMinVolumeEps = 1e-6;
constexpr double kBytesPerMiB = 1024.0 * 1024.0;
constexpr float kMinFaceNormalLenEps = 1e-10f;
constexpr double kRayParallelEps = 1e-9;
constexpr float kEdgeInterpDenomEps = 1e-8f;
constexpr double kEdgeInterpClampEps = 1e-3;

struct CutawaySolidConfig {
    double max_padding_mm = 80.0;
    double roi_mesh_margin_m = 0.004;
    double target_voxel_count = 3500000.0;
    double min_voxel_size_m = 0.005;
    double max_voxel_size_m = 0.018;
    double max_grid_dim_ratio = 220.0;
    int min_grid_dim = 8;
    uint8_t default_gray_u8 = 184;
    float default_gray_f = 0.7f;
    double cutaway_gray_d = 0.72;
    double surface_hit_voxel_factor = 0.95;
    size_t max_camera_views = 32;
    size_t few_views_threshold = 4;
    double min_free_clearance_m = 0.025;
    double occ_pad_voxel_factor = 1.5;
    double min_valid_depth_m = 0.05;
    int ray_seed_grid_x = 16;
    int ray_seed_grid_y = 12;
    size_t min_island_voxels = 64;
    size_t island_max_comp_divisor = 50;
    double min_surface_dist_voxel_factor = 0.05;
    int blur_passes = 2;
    float blur_side_weight = 0.25f;
    float blur_center_weight = 0.50f;
    int taubin_iterations = 5;
    double taubin_lambda = 0.5;
    double taubin_mu = -0.53;
    int hole_fill_max_edges = 100000;
    int hole_fill_fairing_iterations = 1;
};

}  // namespace

std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructCutawaySolid(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles,
    const std::vector<MetricKeyframe>* keyframes,
    bool roi_enabled,
    const Eigen::AlignedBox3f* roi_box) {
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        return raw_mesh;
    }

    const auto t_start = std::chrono::steady_clock::now();

    if (keyframes != nullptr && !keyframes->empty()) {
        OrientNormalsTowardCameras(*raw_mesh, *keyframes);
    } else if (raw_mesh->vertex_normals_.size() != raw_mesh->vertices_.size()) {
        raw_mesh->ComputeVertexNormals(true);
    }

    const CutawaySolidConfig cfg{};
    Eigen::Vector3d mesh_min(kBboxSentinel, kBboxSentinel, kBboxSentinel);
    Eigen::Vector3d mesh_max(-kBboxSentinel, -kBboxSentinel, -kBboxSentinel);
    for (const auto& v : raw_mesh->vertices_) {
        if (!v.allFinite()) continue;
        mesh_min = mesh_min.cwiseMin(v);
        mesh_max = mesh_max.cwiseMax(v);
    }
    const double pad_m = std::clamp(static_cast<double>(options.cutaway_padding_mm), 0.0, cfg.max_padding_mm) * kMillimetersToMeters;
    Eigen::Vector3d cut_min = mesh_min - Eigen::Vector3d::Constant(pad_m);
    Eigen::Vector3d cut_max = mesh_max + Eigen::Vector3d::Constant(pad_m);

    if (roi_enabled && roi_box != nullptr && !roi_box->isEmpty()) {
        const Eigen::Vector3d rmin = roi_box->min().cast<double>();
        const Eigen::Vector3d rmax = roi_box->max().cast<double>();
        for (int a = 0; a < 3; ++a) {
            cut_min[a] = std::min(std::max(cut_min[a], rmin[a]), mesh_min[a] - cfg.roi_mesh_margin_m);
            cut_max[a] = std::max(std::min(cut_max[a], rmax[a]), mesh_max[a] + cfg.roi_mesh_margin_m);
        }
    }

    const Eigen::Vector3d cut_ext = cut_max - cut_min;
    const double vol = std::max(kMinVolumeEps, cut_ext.x() * cut_ext.y() * cut_ext.z());
    double h = std::clamp(std::cbrt(vol / cfg.target_voxel_count), cfg.min_voxel_size_m, cfg.max_voxel_size_m);
    const double max_ext = cut_ext.maxCoeff();
    if (max_ext / h > cfg.max_grid_dim_ratio) {
        h = max_ext / cfg.max_grid_dim_ratio;
    }

    // 2-voxel exterior air padding on all 6 sides: cut_box spans [2 .. n-3]
    const int nx = std::max(cfg.min_grid_dim, static_cast<int>(std::ceil(cut_ext.x() / h)) + 4);
    const int ny = std::max(cfg.min_grid_dim, static_cast<int>(std::ceil(cut_ext.y() / h)) + 4);
    const int nz = std::max(cfg.min_grid_dim, static_cast<int>(std::ceil(cut_ext.z() / h)) + 4);
    const Eigen::Vector3d origin = cut_min - Eigen::Vector3d::Constant(2.0 * h);
    const size_t total = static_cast<size_t>(nx) * ny * nz;
    const double grid_mb = (static_cast<double>(total) * (4.0 + 4.0 + 1.0 + 1.0 + 3.0)) / kBytesPerMiB;
    POCKETSCAN_MESH_LOGI("ReconstructCutawaySolid start: in=(%zu verts, %zu tris), grid=%dx%dx%d, h=%.4fm, grid_mb=%.1f, kfs=%zu, roi=%d, pad=%.1fmm, seal=%d, max_tris=%zu",
         raw_mesh->vertices_.size(), raw_mesh->triangles_.size(),
         nx, ny, nz, h, grid_mb, keyframes ? keyframes->size() : 0u,
         roi_enabled ? 1 : 0, options.cutaway_padding_mm,
         options.cutaway_seal_pinholes ? 1 : 0, max_triangles);

    auto gidx = [nx, ny](int x, int y, int z) -> size_t {
        return (static_cast<size_t>(z) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
               static_cast<size_t>(nx) + static_cast<size_t>(x);
    };
    auto vpos = [&](int x, int y, int z) -> Eigen::Vector3d {
        return origin + Eigen::Vector3d(x + 0.5, y + 0.5, z + 0.5) * h;
    };

    enum CellState : uint8_t {
        kUnknown = 0,
        kSurface = 1,
        kBarrier = 2,
        kRayFree = 3,
        kExterior = 4
    };

    std::vector<float> surf_dist(total, std::numeric_limits<float>::infinity());
    std::vector<float> surf_signed(total, static_cast<float>(h));
    std::vector<uint8_t> state(total, kUnknown);
    std::vector<uint8_t> has_color(total, 0);
    std::vector<uint8_t> rgb(total * 3u, cfg.default_gray_u8);

    const bool mesh_has_colors = (raw_mesh->vertex_colors_.size() == raw_mesh->vertices_.size());
    const float inv_h = static_cast<float>(1.0 / h);
    const float raster_pad = static_cast<float>(2.0 * h);

    // Pass 1: Rasterize triangles into surface barrier + sub-voxel distance
    for (const auto& tri : raw_mesh->triangles_) {
        const Eigen::Vector3f a = raw_mesh->vertices_[static_cast<size_t>(tri.x())].cast<float>();
        const Eigen::Vector3f b = raw_mesh->vertices_[static_cast<size_t>(tri.y())].cast<float>();
        const Eigen::Vector3f c = raw_mesh->vertices_[static_cast<size_t>(tri.z())].cast<float>();
        if (!a.allFinite() || !b.allFinite() || !c.allFinite()) continue;

        Eigen::Vector3f fn = (b - a).cross(c - a);
        const float fn_len = fn.norm();
        if (fn_len < kMinFaceNormalLenEps) continue;
        fn /= fn_len;
        // Align face normal with averaged vertex normal (already camera-oriented)
        if (raw_mesh->vertex_normals_.size() == raw_mesh->vertices_.size()) {
            const Eigen::Vector3f vn_avg = (raw_mesh->vertex_normals_[static_cast<size_t>(tri.x())] +
                                            raw_mesh->vertex_normals_[static_cast<size_t>(tri.y())] +
                                            raw_mesh->vertex_normals_[static_cast<size_t>(tri.z())]).cast<float>();
            if (fn.dot(vn_avg) < 0.0f) fn = -fn;
        }

        const Eigen::Vector3f default_col = Eigen::Vector3f::Constant(cfg.default_gray_f);
        const Eigen::Vector3f ca = mesh_has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.x())].cast<float>() : default_col;
        const Eigen::Vector3f cb = mesh_has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.y())].cast<float>() : default_col;
        const Eigen::Vector3f cc = mesh_has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.z())].cast<float>() : default_col;

        const Eigen::Vector3f tmin = a.cwiseMin(b).cwiseMin(c) - Eigen::Vector3f::Constant(raster_pad);
        const Eigen::Vector3f tmax = a.cwiseMax(b).cwiseMax(c) + Eigen::Vector3f::Constant(raster_pad);
        const Eigen::Vector3f org_f = origin.cast<float>();
        const int x0 = std::max(2, static_cast<int>(std::floor((tmin.x() - org_f.x()) * inv_h)));
        const int y0 = std::max(2, static_cast<int>(std::floor((tmin.y() - org_f.y()) * inv_h)));
        const int z0 = std::max(2, static_cast<int>(std::floor((tmin.z() - org_f.z()) * inv_h)));
        const int x1 = std::min(nx - 3, static_cast<int>(std::floor((tmax.x() - org_f.x()) * inv_h)));
        const int y1 = std::min(ny - 3, static_cast<int>(std::floor((tmax.y() - org_f.y()) * inv_h)));
        const int z1 = std::min(nz - 3, static_cast<int>(std::floor((tmax.z() - org_f.z()) * inv_h)));

        for (int z = z0; z <= z1; ++z) {
            for (int y = y0; y <= y1; ++y) {
                for (int x = x0; x <= x1; ++x) {
                    const Eigen::Vector3f p = org_f + Eigen::Vector3f(x + 0.5f, y + 0.5f, z + 0.5f) * static_cast<float>(h);
                    float bu, bv, bw;
                    const Eigen::Vector3f q = ClosestPointOnTriangle(p, a, b, c, bu, bv, bw);
                    const float d = (p - q).norm();
                    if (d > raster_pad) continue;
                    const size_t id = gidx(x, y, z);
                    if (d < surf_dist[id]) {
                        surf_dist[id] = d;
                        surf_signed[id] = (p - q).dot(fn);
                        const Eigen::Vector3f col = bu * ca + bv * cb + bw * cc;
                        rgb[id * 3u + 0] = static_cast<uint8_t>(std::clamp(col.x() * 255.0f, 0.0f, 255.0f));
                        rgb[id * 3u + 1] = static_cast<uint8_t>(std::clamp(col.y() * 255.0f, 0.0f, 255.0f));
                        rgb[id * 3u + 2] = static_cast<uint8_t>(std::clamp(col.z() * 255.0f, 0.0f, 255.0f));
                        has_color[id] = 1;
                        if (d <= static_cast<float>(cfg.surface_hit_voxel_factor * h)) {
                            state[id] = kSurface;
                        }
                    }
                }
            }
        }
    }

    // Optional 1-voxel dilated pinhole-sealing barrier around kSurface
    if (options.cutaway_seal_pinholes) {
        std::vector<size_t> barrier_ids;
        for (int z = 2; z < nz - 2; ++z) {
            for (int y = 2; y < ny - 2; ++y) {
                for (int x = 2; x < nx - 2; ++x) {
                    if (state[gidx(x, y, z)] != kSurface) continue;
                    for (int dz = -1; dz <= 1; ++dz) {
                        for (int dy = -1; dy <= 1; ++dy) {
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                const int nx_i = x + dx;
                                const int ny_i = y + dy;
                                const int nz_i = z + dz;
                                if (nx_i < 2 || nx_i >= nx - 2 ||
                                    ny_i < 2 || ny_i >= ny - 2 ||
                                    nz_i < 2 || nz_i >= nz - 2) continue;
                                const size_t nid = gidx(nx_i, ny_i, nz_i);
                                if (state[nid] == kUnknown) {
                                    barrier_ids.push_back(nid);
                                }
                            }
                        }
                    }
                }
            }
        }
        for (size_t id : barrier_ids) {
            state[id] = kBarrier;
        }
    }

    // Pass 2: Camera-ray visibility voting & camera-seeded Exterior BFS
    struct CamView {
        Eigen::Matrix3d R_cw;
        Eigen::Vector3d t_cw;
        Eigen::Matrix3d R_wc;
        Eigen::Vector3d cam_pos;
        Intrinsics K;
        const float* depth = nullptr;
    };
    std::vector<CamView> views;
    if (keyframes != nullptr && !keyframes->empty()) {
        const size_t max_kfs = cfg.max_camera_views;
        const size_t stride = std::max<size_t>(1, keyframes->size() / max_kfs);
        views.reserve(max_kfs);
        for (size_t i = 0; i < keyframes->size(); i += stride) {
            const auto& kf = (*keyframes)[i];
            if (kf.metric_depth_m.empty() || kf.depth_intrinsics.width <= 0 || kf.depth_intrinsics.height <= 0) {
                continue;
            }
            CamView cv;
            const Eigen::Matrix4d T_wc = kf.T_wc.cast<double>();
            const Eigen::Matrix4d T_cw = T_wc.inverse();
            cv.R_wc = T_wc.block<3, 3>(0, 0);
            cv.cam_pos = T_wc.block<3, 1>(0, 3);
            cv.R_cw = T_cw.block<3, 3>(0, 0);
            cv.t_cw = T_cw.block<3, 1>(0, 3);
            cv.K = kf.depth_intrinsics;
            cv.depth = kf.metric_depth_m.data();
            views.push_back(cv);
        }
    }

    std::vector<uint8_t> occ_votes(total, 0);
    std::queue<std::tuple<int, int, int>> bfs;

    if (!views.empty()) {
        const int min_free_votes = (views.size() <= cfg.few_views_threshold) ? 1 : 2;
        const double clearance = std::max(cfg.min_free_clearance_m, 2.0 * h);
        const double occ_pad = cfg.occ_pad_voxel_factor * h;

#pragma omp parallel for schedule(static)
        for (int z = 2; z < nz - 2; ++z) {
            const double wz = origin.z() + (z + 0.5) * h;
            for (int y = 2; y < ny - 2; ++y) {
                const double wy = origin.y() + (y + 0.5) * h;
                for (int x = 2; x < nx - 2; ++x) {
                    const size_t id = gidx(x, y, z);
                    const uint8_t st = state[id];
                    if (st == kSurface || st == kBarrier) continue;
                    const Eigen::Vector3d pw(origin.x() + (x + 0.5) * h, wy, wz);
                    int f_cnt = 0;
                    int o_cnt = 0;
                    for (const auto& cam : views) {
                        const Eigen::Vector3d pc = cam.R_cw * pw + cam.t_cw;
                        if (pc.z() <= cfg.min_valid_depth_m) continue;
                        const int u = static_cast<int>(std::round(pc.x() * cam.K.fx / pc.z() + cam.K.cx));
                        const int v = static_cast<int>(std::round(pc.y() * cam.K.fy / pc.z() + cam.K.cy));
                        if (u < 0 || u >= cam.K.width || v < 0 || v >= cam.K.height) continue;
                        const float d = cam.depth[v * cam.K.width + u];
                        if (d <= static_cast<float>(cfg.min_valid_depth_m)) continue;
                        if (pc.z() < static_cast<double>(d) - clearance) {
                            ++f_cnt;
                        } else if (pc.z() >= static_cast<double>(d) - occ_pad) {
                            ++o_cnt;
                        }
                    }
                    occ_votes[id] = static_cast<uint8_t>(std::min(255, o_cnt));
                    if (f_cnt >= min_free_votes && f_cnt > o_cnt) {
                        state[id] = kRayFree;
                    }
                }
            }
        }

        // Seed exterior BFS strictly from camera positions & rays entering cut_box
        auto try_seed = [&](int x, int y, int z) {
            if (x < 2 || x >= nx - 2 || y < 2 || y >= ny - 2 || z < 2 || z >= nz - 2) return;
            const size_t id = gidx(x, y, z);
            if (state[id] == kRayFree || (state[id] == kUnknown && occ_votes[id] == 0)) {
                state[id] = kExterior;
                bfs.emplace(x, y, z);
            }
        };

        for (const auto& cam : views) {
            // 1. Camera origin if inside cut_box
            const int cx = static_cast<int>(std::floor((cam.cam_pos.x() - origin.x()) / h));
            const int cy = static_cast<int>(std::floor((cam.cam_pos.y() - origin.y()) / h));
            const int cz = static_cast<int>(std::floor((cam.cam_pos.z() - origin.z()) / h));
            try_seed(cx, cy, cz);

            // 2. Slab ray-box entry points for a coarse grid of rays into cut_box
            const int rx_n = cfg.ray_seed_grid_x;
            const int ry_n = cfg.ray_seed_grid_y;
            for (int ry = 0; ry < ry_n; ++ry) {
                const int v = (ry * (cam.K.height - 1)) / std::max(1, ry_n - 1);
                for (int rx = 0; rx < rx_n; ++rx) {
                    const int u = (rx * (cam.K.width - 1)) / std::max(1, rx_n - 1);
                    const float d = cam.depth[v * cam.K.width + u];
                    if (d <= static_cast<float>(cfg.min_valid_depth_m)) continue;
                    const Eigen::Vector3d dir_c(
                        (u - cam.K.cx) / cam.K.fx,
                        (v - cam.K.cy) / cam.K.fy,
                        1.0);
                    const double z_scale = 1.0;
                    const Eigen::Vector3d dir_w = cam.R_wc * (dir_c * z_scale);
                    double tmin_r = cfg.min_valid_depth_m;
                    double tmax_r = static_cast<double>(d) - clearance;
                    if (tmax_r <= tmin_r) continue;
                    bool hit = true;
                    for (int a = 0; a < 3; ++a) {
                        if (std::abs(dir_w[a]) < kRayParallelEps) {
                            if (cam.cam_pos[a] < cut_min[a] || cam.cam_pos[a] > cut_max[a]) {
                                hit = false;
                                break;
                            }
                        } else {
                            double t1 = (cut_min[a] - cam.cam_pos[a]) / dir_w[a];
                            double t2 = (cut_max[a] - cam.cam_pos[a]) / dir_w[a];
                            if (t1 > t2) std::swap(t1, t2);
                            tmin_r = std::max(tmin_r, t1);
                            tmax_r = std::min(tmax_r, t2);
                            if (tmin_r > tmax_r) {
                                hit = false;
                                break;
                            }
                        }
                    }
                    if (!hit) continue;
                    const double t_seed = std::min(tmax_r, tmin_r + 1.5 * h);
                    const Eigen::Vector3d p_seed = cam.cam_pos + t_seed * dir_w;
                    try_seed(
                        static_cast<int>(std::floor((p_seed.x() - origin.x()) / h)),
                        static_cast<int>(std::floor((p_seed.y() - origin.y()) / h)),
                        static_cast<int>(std::floor((p_seed.z() - origin.z()) / h)));
                }
            }
        }
    }

    // Fallback when no camera seeds landed inside the box: seed +Y top face & front-normal cells
    if (bfs.empty()) {
        for (int z = 2; z < nz - 2; ++z) {
            for (int x = 2; x < nx - 2; ++x) {
                const size_t id = gidx(x, ny - 3, z);
                if (state[id] != kSurface && state[id] != kBarrier) {
                    state[id] = kExterior;
                    bfs.emplace(x, ny - 3, z);
                }
            }
        }
        for (int z = 2; z < nz - 2; ++z) {
            for (int y = 2; y < ny - 2; ++y) {
                for (int x = 2; x < nx - 2; ++x) {
                    const size_t id = gidx(x, y, z);
                    if (state[id] == kUnknown && has_color[id] && surf_signed[id] > static_cast<float>(0.5 * h)) {
                        state[id] = kExterior;
                        bfs.emplace(x, y, z);
                    }
                }
            }
        }
    }

    // Run 6-connected BFS strictly inside [2..nx-3] x [2..ny-3] x [2..nz-3]
    const int dirs6[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    while (!bfs.empty()) {
        const auto [x, y, z] = bfs.front();
        bfs.pop();
        for (const auto& d : dirs6) {
            const int xi = x + d[0];
            const int yi = y + d[1];
            const int zi = z + d[2];
            if (xi < 2 || xi >= nx - 2 || yi < 2 || yi >= ny - 2 || zi < 2 || zi >= nz - 2) {
                continue;
            }
            const size_t nid = gidx(xi, yi, zi);
            const uint8_t st = state[nid];
            if (st == kRayFree || (st == kUnknown && occ_votes[nid] == 0)) {
                state[nid] = kExterior;
                bfs.emplace(xi, yi, zi);
            }
        }
    }

    // Relax kBarrier voxels adjacent to kExterior unconditionally to peel off the 1-voxel dilation shell
    // while keeping 1-voxel pinholes inside kSurface sealed.
    if (options.cutaway_seal_pinholes) {
        std::vector<size_t> relax_ids;
        for (int z = 2; z < nz - 2; ++z) {
            for (int y = 2; y < ny - 2; ++y) {
                for (int x = 2; x < nx - 2; ++x) {
                    const size_t id = gidx(x, y, z);
                    if (state[id] != kBarrier) continue;
                    bool adj_ext = false;
                    for (const auto& d : dirs6) {
                        if (state[gidx(x + d[0], y + d[1], z + d[2])] == kExterior) {
                            adj_ext = true;
                            break;
                        }
                    }
                    if (adj_ext) relax_ids.push_back(id);
                }
            }
        }
        for (size_t id : relax_ids) {
            state[id] = kExterior;
        }
    }

    // Prune small disconnected solid interior islands inside [2..n-3]^3
    {
        std::vector<int32_t> comp_id(total, -1);
        std::vector<size_t> comp_sizes;
        std::queue<std::tuple<int, int, int>> cq;
        int32_t cur_c = 0;
        for (int z = 2; z < nz - 2; ++z) {
            for (int y = 2; y < ny - 2; ++y) {
                for (int x = 2; x < nx - 2; ++x) {
                    const size_t start_id = gidx(x, y, z);
                    if (state[start_id] == kExterior || comp_id[start_id] != -1) continue;
                    comp_id[start_id] = cur_c;
                    cq.emplace(x, y, z);
                    size_t cnt = 0;
                    while (!cq.empty()) {
                        const auto [cx, cy, cz] = cq.front();
                        cq.pop();
                        ++cnt;
                        for (const auto& d : dirs6) {
                            const int xi = cx + d[0];
                            const int yi = cy + d[1];
                            const int zi = cz + d[2];
                            if (xi < 2 || xi >= nx - 2 || yi < 2 || yi >= ny - 2 || zi < 2 || zi >= nz - 2) {
                                continue;
                            }
                            const size_t nid = gidx(xi, yi, zi);
                            if (state[nid] != kExterior && comp_id[nid] == -1) {
                                comp_id[nid] = cur_c;
                                cq.emplace(xi, yi, zi);
                            }
                        }
                    }
                    comp_sizes.push_back(cnt);
                    ++cur_c;
                }
            }
        }
        if (comp_sizes.size() > 1) {
            const size_t max_comp = *std::max_element(comp_sizes.begin(), comp_sizes.end());
            const size_t min_keep = std::max(cfg.min_island_voxels, max_comp / cfg.island_max_comp_divisor);
            for (int z = 2; z < nz - 2; ++z) {
                for (int y = 2; y < ny - 2; ++y) {
                    for (int x = 2; x < nx - 2; ++x) {
                        const size_t id = gidx(x, y, z);
                        const int32_t cid = comp_id[id];
                        if (cid >= 0 && comp_sizes[static_cast<size_t>(cid)] < min_keep) {
                            state[id] = kExterior;
                        }
                    }
                }
            }
        }
    }

    // Build continuous scalar field and apply 2 separable Gaussian blur passes strictly inside [2..n-3]^3
    std::vector<float> phi_grid(total, static_cast<float>(h));
    for (int z = 2; z < nz - 2; ++z) {
        for (int y = 2; y < ny - 2; ++y) {
            for (int x = 2; x < nx - 2; ++x) {
                const size_t id = gidx(x, y, z);
                const float mag = has_color[id]
                    ? std::clamp(surf_dist[id], static_cast<float>(cfg.min_surface_dist_voxel_factor * h), static_cast<float>(h))
                    : static_cast<float>(h);
                phi_grid[id] = (state[id] == kExterior) ? mag : -mag;
            }
        }
    }
    {
        std::vector<float> phi_tmp(total, static_cast<float>(h));
        for (int pass = 0; pass < cfg.blur_passes; ++pass) {
            // X pass
            for (int z = 2; z < nz - 2; ++z) {
                for (int y = 2; y < ny - 2; ++y) {
                    for (int x = 2; x < nx - 2; ++x) {
                        const size_t id = gidx(x, y, z);
                        phi_tmp[id] = cfg.blur_side_weight * phi_grid[id - 1] +
                                      cfg.blur_center_weight * phi_grid[id] +
                                      cfg.blur_side_weight * phi_grid[id + 1];
                    }
                }
            }
            // Y pass
            const size_t sy = static_cast<size_t>(nx);
            for (int z = 2; z < nz - 2; ++z) {
                for (int y = 2; y < ny - 2; ++y) {
                    for (int x = 2; x < nx - 2; ++x) {
                        const size_t id = gidx(x, y, z);
                        phi_grid[id] = cfg.blur_side_weight * phi_tmp[id - sy] +
                                       cfg.blur_center_weight * phi_tmp[id] +
                                       cfg.blur_side_weight * phi_tmp[id + sy];
                    }
                }
            }
            // Z pass
            const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
            for (int z = 2; z < nz - 2; ++z) {
                for (int y = 2; y < ny - 2; ++y) {
                    for (int x = 2; x < nx - 2; ++x) {
                        const size_t id = gidx(x, y, z);
                        phi_tmp[id] = cfg.blur_side_weight * phi_grid[id - sz] +
                                      cfg.blur_center_weight * phi_grid[id] +
                                      cfg.blur_side_weight * phi_grid[id + sz];
                    }
                }
            }
            phi_grid.swap(phi_tmp);
            // Keep outer 2-voxel border clamped to +h so flat cutaway faces stay razor-flat
            for (int z = 0; z < nz; ++z) {
                for (int y = 0; y < ny; ++y) {
                    for (int x = 0; x < nx; ++x) {
                        if (x < 2 || x >= nx - 2 || y < 2 || y >= ny - 2 || z < 2 || z >= nz - 2) {
                            phi_grid[gidx(x, y, z)] = static_cast<float>(h);
                        }
                    }
                }
            }
        }
    }

    // Pass 3: Extract solid cutaway block via Kuhn 6-tetrahedra Marching Tetrahedra
    const Eigen::Vector3d kCutawayGray = Eigen::Vector3d::Constant(cfg.cutaway_gray_d);
    auto out_mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    std::vector<bool> locked_verts;
    absl::flat_hash_map<GridEdgeKey, int> edge_verts;

    auto eval_cell = [&](int x, int y, int z, MtCorner& out) {
        out.gx = x;
        out.gy = y;
        out.gz = z;
        out.pos = vpos(x, y, z);
        if (x < 2 || x >= nx - 2 || y < 2 || y >= ny - 2 || z < 2 || z >= nz - 2) {
            out.phi = static_cast<float>(h);
            out.color = kCutawayGray;
            out.has_color = false;
            out.is_cutaway = true;
            return;
        }
        const size_t id = gidx(x, y, z);
        out.phi = phi_grid[id];
        if (has_color[id]) {
            out.color = Eigen::Vector3d(
                rgb[id * 3u + 0] / 255.0,
                rgb[id * 3u + 1] / 255.0,
                rgb[id * 3u + 2] / 255.0);
            out.has_color = true;
            out.is_cutaway = false;
        } else {
            out.color = kCutawayGray;
            out.has_color = false;
            out.is_cutaway = true;
        }
    };

    auto get_or_create_edge_vert = [&](const MtCorner& a, const MtCorner& b, Eigen::Vector3d& out_pos) -> int {
        const GridEdgeKey ek = MakeCanonicalGridEdgeKey(a.gx, a.gy, a.gz, b.gx, b.gy, b.gz);
        auto it = edge_verts.find(ek);
        if (it != edge_verts.end()) {
            out_pos = out_mesh->vertices_[static_cast<size_t>(it->second)];
            return it->second;
        }
        const float denom = b.phi - a.phi;
        const double mu = (std::abs(denom) > kEdgeInterpDenomEps)
                              ? std::clamp(static_cast<double>(-a.phi / denom), kEdgeInterpClampEps, 1.0 - kEdgeInterpClampEps)
                              : 0.5;
        out_pos = a.pos + mu * (b.pos - a.pos);
        const bool on_box_face =
            (a.gx < 2 || a.gx >= nx - 2 || b.gx < 2 || b.gx >= nx - 2 ||
             a.gy < 2 || a.gy >= ny - 2 || b.gy < 2 || b.gy >= ny - 2 ||
             a.gz < 2 || a.gz >= nz - 2 || b.gz < 2 || b.gz >= nz - 2);
        const bool use_gray = on_box_face || (!a.has_color && !b.has_color);
        Eigen::Vector3d col = kCutawayGray;
        if (!use_gray) {
            if (a.has_color && b.has_color) col = a.color + mu * (b.color - a.color);
            else if (a.has_color) col = a.color;
            else if (b.has_color) col = b.color;
        }
        const int idx = static_cast<int>(out_mesh->vertices_.size());
        out_mesh->vertices_.push_back(out_pos);
        out_mesh->vertex_colors_.emplace_back(
            std::clamp(col.x(), 0.0, 1.0),
            std::clamp(col.y(), 0.0, 1.0),
            std::clamp(col.z(), 0.0, 1.0));
        locked_verts.push_back(on_box_face);
        edge_verts.emplace(ek, idx);
        return idx;
    };

    for (int z = 1; z < nz - 2; ++z) {
        for (int y = 1; y < ny - 2; ++y) {
            for (int x = 1; x < nx - 2; ++x) {
                MtCorner corners[8];
                bool has_in = false;
                bool has_out = false;
                for (int c = 0; c < 8; ++c) {
                    eval_cell(
                        x + kCubeCornerOffsets[c][0],
                        y + kCubeCornerOffsets[c][1],
                        z + kCubeCornerOffsets[c][2],
                        corners[c]);
                    if (corners[c].phi < 0.0f) has_in = true;
                    else has_out = true;
                }
                if (!has_in || !has_out) continue;
                EmitKuhnCube(corners, get_or_create_edge_vert, out_mesh->triangles_);
            }
        }
    }

    if (out_mesh->vertices_.empty() || out_mesh->triangles_.empty()) {
        POCKETSCAN_MESH_LOGW("ReconstructCutawaySolid: empty mesh");
        return raw_mesh;
    }

    const size_t extracted_verts = out_mesh->vertices_.size();
    const size_t extracted_tris = out_mesh->triangles_.size();
    const auto t_pp = std::chrono::steady_clock::now();
    ApplyMaskedTaubinSmoothing(*out_mesh, locked_verts, cfg.taubin_iterations, cfg.taubin_lambda, cfg.taubin_mu);
    out_mesh->RemoveDuplicatedVertices();
    out_mesh->RemoveDegenerateTriangles();
    out_mesh->RemoveUnreferencedVertices();
    RepairNonManifoldEdges(*out_mesh);
    const size_t b_before = InspectMeshTopology(*out_mesh).boundary_edge_count;
    if (b_before > 0) {
        FillMeshHoles(*out_mesh, cfg.hole_fill_max_edges, /*force_watertight=*/true,
                      /*fairing_iterations=*/cfg.hole_fill_fairing_iterations);
        RepairNonManifoldEdges(*out_mesh);
        POCKETSCAN_MESH_LOGI("ReconstructCutawaySolid hole-fill: boundary %zu -> %zu",
             b_before, InspectMeshTopology(*out_mesh).boundary_edge_count);
    }
    if (max_triangles > 0 && out_mesh->triangles_.size() > max_triangles) {
        const size_t pre_dec = out_mesh->triangles_.size();
        const auto t_dec = std::chrono::steady_clock::now();
        out_mesh = out_mesh->SimplifyQuadricDecimation(static_cast<int>(max_triangles));
        POCKETSCAN_MESH_LOGI("ReconstructCutawaySolid decimate: %zu -> %zu tris in %.1fms",
             pre_dec, out_mesh->triangles_.size(),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec).count());
    }
    EnsureOutwardWinding(*out_mesh);
    out_mesh->ComputeVertexNormals(true);

    const MeshWatertightStats final_topo = InspectMeshTopology(*out_mesh);
    POCKETSCAN_MESH_LOGI("ReconstructCutawaySolid done in %.1fms (post=%.1fms): grid=%dx%dx%d h=%.4fm views=%zu extracted=(%zu,%zu) -> (%zu verts, %zu tris), watertight=%d, boundary=%zu, non_manifold=%zu, rss=%.1fMB",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(),
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pp).count(),
         nx, ny, nz, h, views.size(), extracted_verts, extracted_tris,
         out_mesh->vertices_.size(), out_mesh->triangles_.size(),
         final_topo.is_watertight ? 1 : 0, final_topo.boundary_edge_count,
         final_topo.non_manifold_edge_count, pocketscan::log::GetProcessRssMb());
    return out_mesh;
}


std::shared_ptr<open3d::geometry::TriangleMesh> CutawaySolidReconstructor::Reconstruct(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportContext& ctx) const {
    return ReconstructCutawaySolid(
        std::move(raw_mesh),
        ctx.options,
        ctx.max_triangles,
        ctx.keyframes,
        ctx.roi_enabled,
        ctx.roi_box);
}

}  // namespace pocketscan

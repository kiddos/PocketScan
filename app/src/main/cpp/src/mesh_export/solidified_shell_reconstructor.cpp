#include "mesh_export/solidified_shell_reconstructor.h"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <unordered_map>
#include <vector>

#include "mesh_export/mesh_export_log.h"
#include "mesh_export/mesh_topology.h"
#include "mesh_export/volumetric_utils.h"

namespace pocketscan {

std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructSolidifiedShell(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportOptions& options,
    size_t max_triangles) {
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        return raw_mesh;
    }

    const auto t_start = std::chrono::steady_clock::now();

    const float half_t = 0.5f * std::clamp(options.shell_thickness_mm, 4.0f, 30.0f) * 0.001f;
    const float r_close = std::clamp(options.shell_closing_radius_mm, 0.0f, 20.0f) * 0.001f;

    double surf_area = 0.0;
    for (const auto& tri : raw_mesh->triangles_) {
        const auto& a = raw_mesh->vertices_[static_cast<size_t>(tri.x())];
        const auto& b = raw_mesh->vertices_[static_cast<size_t>(tri.y())];
        const auto& c = raw_mesh->vertices_[static_cast<size_t>(tri.z())];
        surf_area += 0.5 * ((b - a).cross(c - a)).norm();
    }

    Eigen::Vector3d bb_min(1e9, 1e9, 1e9);
    Eigen::Vector3d bb_max(-1e9, -1e9, -1e9);
    for (const auto& v : raw_mesh->vertices_) {
        if (!v.allFinite()) continue;
        bb_min = bb_min.cwiseMin(v);
        bb_max = bb_max.cwiseMax(v);
    }
    const double max_ext = (bb_max - bb_min).maxCoeff();
    if (max_ext < 1e-4) {
        return raw_mesh;
    }

    const float h_area = static_cast<float>(std::sqrt(std::max(1e-4, surf_area) / 220000.0));
    const float h = std::clamp(std::max(half_t * 0.65f, h_area), 0.003f, 0.012f);
    const float eff_half_t = std::max(half_t, 1.15f * h);
    const float R = eff_half_t + r_close;
    const float inv_h = 1.0f / h;
    const float band = R + 2.0f * h;
    const bool has_colors = (raw_mesh->vertex_colors_.size() == raw_mesh->vertices_.size());
    POCKETSCAN_MESH_LOGI("ReconstructSolidifiedShell start: in=(%zu verts, %zu tris), h=%.4fm, thickness=%.1fmm, closing=%.1fmm, band=%.4fm, max_tris=%zu",
         raw_mesh->vertices_.size(), raw_mesh->triangles_.size(), h,
         options.shell_thickness_mm, options.shell_closing_radius_mm, band, max_triangles);

    // Sparse 8^3 block-hashed narrow-band UDF grid
    constexpr int kBlk = 8;
    constexpr int kBlkVol = kBlk * kBlk * kBlk;

    struct BlockKey {
        int32_t x, y, z;
        bool operator==(const BlockKey& o) const noexcept {
            return x == o.x && y == o.y && z == o.z;
        }
    };
    struct BlockKeyHash {
        size_t operator()(const BlockKey& k) const noexcept {
            return static_cast<size_t>(
                (static_cast<uint64_t>(static_cast<uint32_t>(k.x)) * 73856093ULL) ^
                (static_cast<uint64_t>(static_cast<uint32_t>(k.y)) * 19349663ULL) ^
                (static_cast<uint64_t>(static_cast<uint32_t>(k.z)) * 83492791ULL));
        }
    };
    struct UdfVoxel {
        float dist = std::numeric_limits<float>::infinity();
        float d_ext = std::numeric_limits<float>::infinity();
        Eigen::Vector3f nearest_p = Eigen::Vector3f::Zero();
        Eigen::Vector3f color = Eigen::Vector3f(0.7f, 0.7f, 0.7f);
        uint8_t flags = 0;  // bit 0 = seeded, bit 1 = in_dilated
    };

    std::unordered_map<BlockKey, std::vector<UdfVoxel>, BlockKeyHash> blocks;
    auto get_or_alloc_voxel = [&](int gx, int gy, int gz) -> UdfVoxel& {
        const int bx = FloorDiv(gx, kBlk);
        const int by = FloorDiv(gy, kBlk);
        const int bz = FloorDiv(gz, kBlk);
        auto& blk = blocks[{bx, by, bz}];
        if (blk.empty()) {
            blk.resize(kBlkVol);
        }
        const int lx = gx - bx * kBlk;
        const int ly = gy - by * kBlk;
        const int lz = gz - bz * kBlk;
        return blk[static_cast<size_t>((lz * kBlk + ly) * kBlk + lx)];
    };
    auto get_voxel_const = [&](int gx, int gy, int gz) -> const UdfVoxel* {
        const int bx = FloorDiv(gx, kBlk);
        const int by = FloorDiv(gy, kBlk);
        const int bz = FloorDiv(gz, kBlk);
        auto it = blocks.find({bx, by, bz});
        if (it == blocks.end() || it->second.empty()) return nullptr;
        const int lx = gx - bx * kBlk;
        const int ly = gy - by * kBlk;
        const int lz = gz - bz * kBlk;
        return &it->second[static_cast<size_t>((lz * kBlk + ly) * kBlk + lx)];
    };
    auto voxel_center = [h](int gx, int gy, int gz) -> Eigen::Vector3f {
        return Eigen::Vector3f((gx + 0.5f) * h, (gy + 0.5f) * h, (gz + 0.5f) * h);
    };

    // Pass 1: 1-voxel triangle shell rasterization
    struct SeedCoord {
        int32_t gx, gy, gz;
    };
    std::vector<SeedCoord> queue_a;
    queue_a.reserve(raw_mesh->triangles_.size() * 2);
    const float raster_pad = 1.25f * h;

    for (const auto& tri : raw_mesh->triangles_) {
        const Eigen::Vector3f a = raw_mesh->vertices_[static_cast<size_t>(tri.x())].cast<float>();
        const Eigen::Vector3f b = raw_mesh->vertices_[static_cast<size_t>(tri.y())].cast<float>();
        const Eigen::Vector3f c = raw_mesh->vertices_[static_cast<size_t>(tri.z())].cast<float>();
        if (!a.allFinite() || !b.allFinite() || !c.allFinite()) continue;

        const Eigen::Vector3f ca = has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.x())].cast<float>() : Eigen::Vector3f(0.7f, 0.7f, 0.7f);
        const Eigen::Vector3f cb = has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.y())].cast<float>() : Eigen::Vector3f(0.7f, 0.7f, 0.7f);
        const Eigen::Vector3f cc = has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.z())].cast<float>() : Eigen::Vector3f(0.7f, 0.7f, 0.7f);

        const Eigen::Vector3f tmin = a.cwiseMin(b).cwiseMin(c) - Eigen::Vector3f::Constant(raster_pad);
        const Eigen::Vector3f tmax = a.cwiseMax(b).cwiseMax(c) + Eigen::Vector3f::Constant(raster_pad);
        const int gx0 = static_cast<int>(std::floor(tmin.x() * inv_h));
        const int gy0 = static_cast<int>(std::floor(tmin.y() * inv_h));
        const int gz0 = static_cast<int>(std::floor(tmin.z() * inv_h));
        const int gx1 = static_cast<int>(std::floor(tmax.x() * inv_h));
        const int gy1 = static_cast<int>(std::floor(tmax.y() * inv_h));
        const int gz1 = static_cast<int>(std::floor(tmax.z() * inv_h));

        const float skip_dist = 0.15f * h;
        for (int gz = gz0; gz <= gz1; ++gz) {
            for (int gy = gy0; gy <= gy1; ++gy) {
                for (int gx = gx0; gx <= gx1; ++gx) {
                    const UdfVoxel* existing = get_voxel_const(gx, gy, gz);
                    if (existing && existing->dist < skip_dist) continue;
                    const Eigen::Vector3f p = voxel_center(gx, gy, gz);
                    float bu, bv, bw;
                    const Eigen::Vector3f q = ClosestPointOnTriangle(p, a, b, c, bu, bv, bw);
                    const float d = (p - q).norm();
                    if (d > raster_pad) continue;
                    UdfVoxel& vox = get_or_alloc_voxel(gx, gy, gz);
                    if (d < vox.dist) {
                        vox.dist = d;
                        vox.nearest_p = q;
                        vox.color = bu * ca + bv * cb + bw * cc;
                        if ((vox.flags & 1u) == 0u) {
                            vox.flags |= 1u;
                            queue_a.push_back({gx, gy, gz});
                        }
                    }
                }
            }
        }
    }

    // Pass 2: 26-neighbor Euclidean wavefront propagation out to band = R + 2h
    const auto t_p1_end = std::chrono::steady_clock::now();
    POCKETSCAN_MESH_LOGI("ReconstructSolidifiedShell pass1 raster: seeds=%zu, blks=%zu, %.1fms",
         queue_a.size(), blocks.size(),
         std::chrono::duration<double, std::milli>(t_p1_end - t_start).count());
    std::vector<SeedCoord> queue_b;
    queue_b.reserve(queue_a.size());
    const int max_rings = std::min(16, static_cast<int>(std::ceil(band * inv_h)) + 2);
    for (int ring = 0; ring < max_rings && !queue_a.empty(); ++ring) {
        queue_b.clear();
        for (const auto& sc : queue_a) {
            const UdfVoxel* cur_ptr = get_voxel_const(sc.gx, sc.gy, sc.gz);
            if (!cur_ptr) continue;
            const Eigen::Vector3f src_p = cur_ptr->nearest_p;
            const Eigen::Vector3f src_c = cur_ptr->color;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        const int nx = sc.gx + dx;
                        const int ny = sc.gy + dy;
                        const int nz = sc.gz + dz;
                        const Eigen::Vector3f np = voxel_center(nx, ny, nz);
                        const float d_cand = (np - src_p).norm();
                        if (d_cand > band) continue;
                        UdfVoxel& nv = get_or_alloc_voxel(nx, ny, nz);
                        if (d_cand + 1e-6f < nv.dist) {
                            nv.dist = d_cand;
                            nv.nearest_p = src_p;
                            nv.color = src_c;
                            queue_b.push_back({nx, ny, nz});
                        }
                    }
                }
            }
        }
        queue_a.swap(queue_b);
    }

    // Pass 3: Exact morphological erosion via Dijkstra inside S_dil = { dist <= R }
    const bool do_closing = (r_close > 1e-4f);
    if (do_closing) {
        struct HeapNode {
            float d_ext;
            int32_t gx, gy, gz;
            bool operator>(const HeapNode& o) const noexcept { return d_ext > o.d_ext; }
        };
        std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> pq;
        const int nbr6[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};

        for (auto& kv : blocks) {
            const int base_x = kv.first.x * kBlk;
            const int base_y = kv.first.y * kBlk;
            const int base_z = kv.first.z * kBlk;
            auto& blk = kv.second;
            for (int lz = 0; lz < kBlk; ++lz) {
                for (int ly = 0; ly < kBlk; ++ly) {
                    for (int lx = 0; lx < kBlk; ++lx) {
                        UdfVoxel& vox = blk[static_cast<size_t>((lz * kBlk + ly) * kBlk + lx)];
                        if (vox.dist > R) continue;
                        vox.flags |= 2u;
                        const int gx = base_x + lx;
                        const int gy = base_y + ly;
                        const int gz = base_z + lz;
                        bool on_boundary = false;
                        for (const auto& d : nbr6) {
                            const UdfVoxel* nb = get_voxel_const(gx + d[0], gy + d[1], gz + d[2]);
                            if (!nb || nb->dist > R) {
                                on_boundary = true;
                                break;
                            }
                        }
                        if (on_boundary) {
                            vox.d_ext = std::max(0.0f, R - vox.dist);
                            pq.push({vox.d_ext, gx, gy, gz});
                        }
                    }
                }
            }
        }

        const float max_d_ext = r_close + 2.0f * h;
        while (!pq.empty()) {
            const HeapNode cur = pq.top();
            pq.pop();
            if (cur.d_ext > max_d_ext) break;
            const UdfVoxel* cv = get_voxel_const(cur.gx, cur.gy, cur.gz);
            if (!cv || cur.d_ext > cv->d_ext + 1e-6f) continue;

            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        const int nx = cur.gx + dx;
                        const int ny = cur.gy + dy;
                        const int nz = cur.gz + dz;
                        const UdfVoxel* nv_c = get_voxel_const(nx, ny, nz);
                        if (!nv_c || (nv_c->flags & 2u) == 0u) continue;
                        const float step_len = h * std::sqrt(static_cast<float>(dx * dx + dy * dy + dz * dz));
                        const float nd = cur.d_ext + step_len;
                        if (nd + 1e-6f < nv_c->d_ext) {
                            UdfVoxel& nv = get_or_alloc_voxel(nx, ny, nz);
                            nv.d_ext = nd;
                            pq.push({nd, nx, ny, nz});
                        }
                    }
                }
            }
        }
    }

    auto eval_phi = [&](int gx, int gy, int gz, Eigen::Vector3d& out_col) -> float {
        const UdfVoxel* v = get_voxel_const(gx, gy, gz);
        if (!v || !std::isfinite(v->dist)) {
            out_col = Eigen::Vector3d(0.7, 0.7, 0.7);
            return 2.0f * h;
        }
        out_col = v->color.cast<double>();
        if (do_closing) {
            if ((v->flags & 2u) != 0u) {
                const float de = std::isfinite(v->d_ext) ? v->d_ext : (r_close + 2.0f * h);
                return r_close - de;
            }
            return (v->dist - R) + r_close;
        }
        return v->dist - eff_half_t;
    };

    // Pass 4: Kuhn 6-tetrahedra extraction across all allocated blocks
    std::vector<BlockKey> blk_keys;
    blk_keys.reserve(blocks.size());
    for (const auto& kv : blocks) {
        blk_keys.push_back(kv.first);
    }

    auto out_mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    std::unordered_map<GridEdgeKey, int, GridEdgeKeyHash> edge_verts;
    edge_verts.reserve(blk_keys.size() * 64);

    auto get_or_create_edge_vert = [&](const MtCorner& a, const MtCorner& b, Eigen::Vector3d& out_pos) -> int {
        const GridEdgeKey ek = MakeCanonicalGridEdgeKey(a.gx, a.gy, a.gz, b.gx, b.gy, b.gz);
        auto it = edge_verts.find(ek);
        if (it != edge_verts.end()) {
            out_pos = out_mesh->vertices_[static_cast<size_t>(it->second)];
            return it->second;
        }
        const float denom = b.phi - a.phi;
        const double mu = (std::abs(denom) > 1e-8f)
                              ? std::clamp(static_cast<double>(-a.phi / denom), 1e-3, 1.0 - 1e-3)
                              : 0.5;
        out_pos = a.pos + mu * (b.pos - a.pos);
        const Eigen::Vector3d col = a.color + mu * (b.color - a.color);
        const int idx = static_cast<int>(out_mesh->vertices_.size());
        out_mesh->vertices_.push_back(out_pos);
        out_mesh->vertex_colors_.emplace_back(
            std::clamp(col.x(), 0.0, 1.0),
            std::clamp(col.y(), 0.0, 1.0),
            std::clamp(col.z(), 0.0, 1.0));
        edge_verts.emplace(ek, idx);
        return idx;
    };

    for (const auto& bk : blk_keys) {
        const int base_x = bk.x * kBlk;
        const int base_y = bk.y * kBlk;
        const int base_z = bk.z * kBlk;
        for (int lz = 0; lz < kBlk; ++lz) {
            for (int ly = 0; ly < kBlk; ++ly) {
                for (int lx = 0; lx < kBlk; ++lx) {
                    const int gx = base_x + lx;
                    const int gy = base_y + ly;
                    const int gz = base_z + lz;
                    MtCorner corners[8];
                    bool has_in = false;
                    bool has_out = false;
                    for (int c = 0; c < 8; ++c) {
                        const int cx = gx + kCubeCornerOffsets[c][0];
                        const int cy = gy + kCubeCornerOffsets[c][1];
                        const int cz = gz + kCubeCornerOffsets[c][2];
                        corners[c].gx = cx;
                        corners[c].gy = cy;
                        corners[c].gz = cz;
                        corners[c].pos = voxel_center(cx, cy, cz).cast<double>();
                        corners[c].phi = eval_phi(cx, cy, cz, corners[c].color);
                        corners[c].has_color = true;
                        corners[c].is_cutaway = false;
                        if (corners[c].phi < 0.0f) has_in = true;
                        else has_out = true;
                    }
                    if (!has_in || !has_out) continue;
                    EmitKuhnCube(corners, get_or_create_edge_vert, out_mesh->triangles_);
                }
            }
        }
    }

    if (out_mesh->vertices_.empty() || out_mesh->triangles_.empty()) {
        POCKETSCAN_MESH_LOGW("ReconstructSolidifiedShell: empty mesh");
        return raw_mesh;
    }

    const size_t extracted_verts = out_mesh->vertices_.size();
    const size_t extracted_tris = out_mesh->triangles_.size();
    out_mesh->RemoveDuplicatedVertices();
    out_mesh->RemoveDegenerateTriangles();
    out_mesh->RemoveUnreferencedVertices();
    out_mesh = out_mesh->FilterSmoothTaubin(3, 0.5, -0.53);
    RepairNonManifoldEdges(*out_mesh);
    const size_t b_before = InspectMeshTopology(*out_mesh).boundary_edge_count;
    if (b_before > 0) {
        FillMeshHoles(*out_mesh, 100000, /*force_watertight=*/true, /*fairing_iterations=*/1);
        RepairNonManifoldEdges(*out_mesh);
        POCKETSCAN_MESH_LOGI("ReconstructSolidifiedShell hole-fill: boundary %zu -> %zu",
             b_before, InspectMeshTopology(*out_mesh).boundary_edge_count);
    }
    if (max_triangles > 0 && out_mesh->triangles_.size() > max_triangles) {
        const size_t pre_dec = out_mesh->triangles_.size();
        const auto t_dec = std::chrono::steady_clock::now();
        out_mesh = out_mesh->SimplifyQuadricDecimation(static_cast<int>(max_triangles));
        POCKETSCAN_MESH_LOGI("ReconstructSolidifiedShell decimate: %zu -> %zu tris in %.1fms",
             pre_dec, out_mesh->triangles_.size(),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec).count());
    }
    EnsureOutwardWinding(*out_mesh);
    out_mesh->ComputeVertexNormals(true);

    const double blk_mb = (static_cast<double>(blocks.size()) * static_cast<double>(kBlkVol) *
                           static_cast<double>(sizeof(UdfVoxel))) / (1024.0 * 1024.0);
    const MeshWatertightStats final_topo = InspectMeshTopology(*out_mesh);
    POCKETSCAN_MESH_LOGI("ReconstructSolidifiedShell done in %.1fms: h=%.4fm t=%.1fmm close=%.1fmm blks=%zu(%.1fMB) extracted=(%zu,%zu) -> (%zu verts, %zu tris), watertight=%d, boundary=%zu, non_manifold=%zu, rss=%.1fMB",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(),
         h, options.shell_thickness_mm, options.shell_closing_radius_mm,
         blocks.size(), blk_mb, extracted_verts, extracted_tris,
         out_mesh->vertices_.size(), out_mesh->triangles_.size(),
         final_topo.is_watertight ? 1 : 0, final_topo.boundary_edge_count,
         final_topo.non_manifold_edge_count, pocketscan::log::GetProcessRssMb());
    return out_mesh;
}


std::shared_ptr<open3d::geometry::TriangleMesh> SolidifiedShellReconstructor::Reconstruct(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportContext& ctx) const {
    return ReconstructSolidifiedShell(
        std::move(raw_mesh),
        ctx.options,
        ctx.max_triangles);
}

}  // namespace pocketscan

#include "mesh_export/mesh_topology.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "mesh_export/mesh_export_log.h"

namespace pocketscan {

namespace {

constexpr uint64_t kEdgeKeyShiftBits = 32;
constexpr double kGeomEps = 1e-12;
constexpr double kRayIntersectDenomEps = 1e-30;
constexpr double kMinNormalNormEps = 1e-9;
constexpr double kMinSpanEps = 1e-6;
constexpr double kOnPlaneTolScale = 1e-5;
constexpr double kScoreSentinel = 1e30;
constexpr double kDegenerateEarScore = 1e20;
constexpr double kVolumeDivisor = 6.0;
constexpr size_t kEarClipGuardPadding = 16;

struct TriKey {
    int a, b, c;
    bool operator==(const TriKey& o) const noexcept {
        return a == o.a && b == o.b && c == o.c;
    }
    template <typename H>
    friend H AbslHashValue(H h, const TriKey& k) {
        return H::combine(std::move(h), k.a, k.b, k.c);
    }
};

struct MeshTopologyConfig {
    int non_manifold_repair_passes = 3;
    double max_plane_cut_ratio = 0.80;
    size_t debris_min_keep_cap = 500;
    size_t debris_min_keep_floor = 20;
    size_t debris_max_tri_divisor = 50;
    double hole_orient_bonus = 2.0;
    double hole_manifold_penalty = -4.0;
    size_t hole_fairing_min_loop = 6;
    size_t hole_fairing_max_new_verts = 512;
    int hole_fairing_subdivision_passes = 2;
    double hole_split_edge_factor = 1.5;
    size_t normal_orient_max_kfs = 24;
    double normal_orient_min_depth_m = 0.05;
    double normal_orient_depth_rel_tol = 0.08;
    double normal_orient_flip_vote_ratio = -0.25;
};

inline uint64_t MakeUndirectedEdgeKey(int a, int b) noexcept {
    const uint32_t lo = static_cast<uint32_t>(std::min(a, b));
    const uint32_t hi = static_cast<uint32_t>(std::max(a, b));
    return (static_cast<uint64_t>(lo) << kEdgeKeyShiftBits) | static_cast<uint64_t>(hi);
}

inline uint64_t MakeDirectedEdgeKey(int u, int v) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(u)) << kEdgeKeyShiftBits) |
           static_cast<uint64_t>(static_cast<uint32_t>(v));
}

inline double TriangleArea2D(
    const Eigen::Vector2d& a,
    const Eigen::Vector2d& b,
    const Eigen::Vector2d& c) noexcept {
    return (b.x() - a.x()) * (c.y() - a.y()) - (b.y() - a.y()) * (c.x() - a.x());
}

bool PointInTriangle2D(
    const Eigen::Vector2d& p,
    const Eigen::Vector2d& a,
    const Eigen::Vector2d& b,
    const Eigen::Vector2d& c) noexcept {
    const double d1 = TriangleArea2D(p, a, b);
    const double d2 = TriangleArea2D(p, b, c);
    const double d3 = TriangleArea2D(p, c, a);
    const bool has_neg = (d1 < -kGeomEps) || (d2 < -kGeomEps) || (d3 < -kGeomEps);
    const bool has_pos = (d1 > kGeomEps) || (d2 > kGeomEps) || (d3 > kGeomEps);
    return !(has_neg && has_pos);
}

bool PointInPolygon2D(
    const Eigen::Vector2d& p,
    const std::vector<Eigen::Vector2d>& poly) noexcept {
    bool inside = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const double xi = poly[i].x(), yi = poly[i].y();
        const double xj = poly[j].x(), yj = poly[j].y();
        const bool intersect = ((yi > p.y()) != (yj > p.y())) &&
                               (p.x() < (xj - xi) * (p.y() - yi) / ((yj - yi) + kRayIntersectDenomEps) + xi);
        if (intersect) {
            inside = !inside;
        }
    }
    return inside;
}

bool SegmentsIntersect2D(
    const Eigen::Vector2d& a1,
    const Eigen::Vector2d& a2,
    const Eigen::Vector2d& b1,
    const Eigen::Vector2d& b2) noexcept {
    auto orient = [](const Eigen::Vector2d& p, const Eigen::Vector2d& q, const Eigen::Vector2d& r) {
        return (q.x() - p.x()) * (r.y() - p.y()) - (q.y() - p.y()) * (r.x() - p.x());
    };
    const double o1 = orient(a1, a2, b1);
    const double o2 = orient(a1, a2, b2);
    const double o3 = orient(b1, b2, a1);
    const double o4 = orient(b1, b2, a2);
    return ((o1 > kGeomEps && o2 < -kGeomEps) || (o1 < -kGeomEps && o2 > kGeomEps)) &&
           ((o3 > kGeomEps && o4 < -kGeomEps) || (o3 < -kGeomEps && o4 > kGeomEps));
}

double SignedArea2D(const std::vector<Eigen::Vector2d>& poly) noexcept {
    double area2 = 0.0;
    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& a = poly[i];
        const auto& b = poly[(i + 1) % n];
        area2 += a.x() * b.y() - b.x() * a.y();
    }
    return 0.5 * area2;
}

void TriangulateSimplePolygon2D(
    std::vector<int> poly_indices,
    const std::vector<Eigen::Vector3d>& vertices,
    std::vector<Eigen::Vector3i>& out_tris) {
    if (poly_indices.size() < 3) {
        return;
    }

    auto to2d = [&](int idx) -> Eigen::Vector2d {
        const auto& p = vertices[static_cast<size_t>(idx)];
        return Eigen::Vector2d(p.x(), p.z());
    };

    // Ensure CCW in (x, z) for consistent ear-clipping convexity check
    std::vector<Eigen::Vector2d> pts2d;
    pts2d.reserve(poly_indices.size());
    for (int idx : poly_indices) {
        pts2d.push_back(to2d(idx));
    }
    if (SignedArea2D(pts2d) < 0.0) {
        std::reverse(poly_indices.begin(), poly_indices.end());
    }

    auto emit_downward_tri = [&](int i0, int i1, int i2) {
        if (i0 == i1 || i1 == i2 || i2 == i0) return;
        const auto& p0 = vertices[static_cast<size_t>(i0)];
        const auto& p1 = vertices[static_cast<size_t>(i1)];
        const auto& p2 = vertices[static_cast<size_t>(i2)];
        const double ny = (p1.z() - p0.z()) * (p2.x() - p0.x()) -
                          (p1.x() - p0.x()) * (p2.z() - p0.z());
        if (ny > 0.0) {
            out_tris.emplace_back(i0, i2, i1);
        } else {
            out_tris.emplace_back(i0, i1, i2);
        }
    };

    size_t guard = 0;
    const size_t max_iters = poly_indices.size() * poly_indices.size() + kEarClipGuardPadding;
    while (poly_indices.size() > 3 && guard++ < max_iters) {
        const size_t n = poly_indices.size();
        bool ear_found = false;
        size_t best_ear = 0;
        double best_score = -kScoreSentinel;

        for (size_t i = 0; i < n; ++i) {
            const size_t prev = (i + n - 1) % n;
            const size_t next = (i + 1) % n;
            const int i_prev = poly_indices[prev];
            const int i_curr = poly_indices[i];
            const int i_next = poly_indices[next];

            const Eigen::Vector2d a = to2d(i_prev);
            const Eigen::Vector2d b = to2d(i_curr);
            const Eigen::Vector2d c = to2d(i_next);

            const double cross = TriangleArea2D(a, b, c);
            if (cross <= kGeomEps) {
                continue;
            }

            bool contains_other = false;
            for (size_t j = 0; j < n; ++j) {
                if (j == prev || j == i || j == next) continue;
                const int i_other = poly_indices[j];
                if (i_other == i_prev || i_other == i_curr || i_other == i_next) continue;
                if (PointInTriangle2D(to2d(i_other), a, b, c)) {
                    contains_other = true;
                    break;
                }
            }
            if (contains_other) {
                continue;
            }

            // Prefer well-shaped ears (large minimum angle / area-to-perimeter^2)
            const double l0 = (b - a).norm();
            const double l1 = (c - b).norm();
            const double l2 = (a - c).norm();
            const double perim = l0 + l1 + l2 + kGeomEps;
            const double score = cross / (perim * perim);
            if (!ear_found || score > best_score) {
                ear_found = true;
                best_score = score;
                best_ear = i;
            }
        }

        if (!ear_found) {
            // Degenerate fallback: pick vertex with largest positive cross (or any non-collinear)
            double max_cross = -kScoreSentinel;
            for (size_t i = 0; i < n; ++i) {
                const size_t prev = (i + n - 1) % n;
                const size_t next = (i + 1) % n;
                const double c = TriangleArea2D(
                    to2d(poly_indices[prev]),
                    to2d(poly_indices[i]),
                    to2d(poly_indices[next]));
                if (c > max_cross) {
                    max_cross = c;
                    best_ear = i;
                }
            }
        }

        const size_t prev = (best_ear + n - 1) % n;
        const size_t next = (best_ear + 1) % n;
        emit_downward_tri(poly_indices[prev], poly_indices[best_ear], poly_indices[next]);
        poly_indices.erase(poly_indices.begin() + static_cast<std::ptrdiff_t>(best_ear));
    }

    if (poly_indices.size() == 3) {
        emit_downward_tri(poly_indices[0], poly_indices[1], poly_indices[2]);
    }
}

}  // namespace

MeshWatertightStats InspectMeshTopology(const open3d::geometry::TriangleMesh& mesh) {
    MeshWatertightStats stats;
    const size_t n_verts = mesh.vertices_.size();
    if (n_verts == 0 || mesh.triangles_.empty()) {
        return stats;
    }

    absl::flat_hash_map<uint64_t, int> edge_counts;
    edge_counts.reserve(mesh.triangles_.size() * 2);

    double vol6 = 0.0;
    for (const auto& tri : mesh.triangles_) {
        const int i0 = tri.x();
        const int i1 = tri.y();
        const int i2 = tri.z();
        if (i0 < 0 || i1 < 0 || i2 < 0 ||
            static_cast<size_t>(i0) >= n_verts ||
            static_cast<size_t>(i1) >= n_verts ||
            static_cast<size_t>(i2) >= n_verts ||
            i0 == i1 || i1 == i2 || i2 == i0) {
            continue;
        }
        ++edge_counts[MakeUndirectedEdgeKey(i0, i1)];
        ++edge_counts[MakeUndirectedEdgeKey(i1, i2)];
        ++edge_counts[MakeUndirectedEdgeKey(i2, i0)];

        const auto& v0 = mesh.vertices_[static_cast<size_t>(i0)];
        const auto& v1 = mesh.vertices_[static_cast<size_t>(i1)];
        const auto& v2 = mesh.vertices_[static_cast<size_t>(i2)];
        vol6 += v0.dot(v1.cross(v2));
    }

    for (const auto& kv : edge_counts) {
        if (kv.second == 1) {
            ++stats.boundary_edge_count;
        } else if (kv.second > 2) {
            ++stats.non_manifold_edge_count;
        }
    }

    stats.signed_volume = vol6 / kVolumeDivisor;
    stats.is_manifold = (!mesh.triangles_.empty() && stats.non_manifold_edge_count == 0);
    stats.is_watertight = (stats.is_manifold && stats.boundary_edge_count == 0);
    return stats;
}

size_t RepairNonManifoldEdges(open3d::geometry::TriangleMesh& mesh) {
    size_t total_removed = 0;
    const size_t n_verts = mesh.vertices_.size();
    if (n_verts == 0 || mesh.triangles_.empty()) {
        return 0;
    }

    // 1. Deduplicate identical triangles (same sorted 3 vertex indices)
    {
        absl::flat_hash_set<TriKey> seen;
        std::vector<Eigen::Vector3i> unique_tris;
        unique_tris.reserve(mesh.triangles_.size());
        for (const auto& t : mesh.triangles_) {
            if (t.x() == t.y() || t.y() == t.z() || t.z() == t.x()) {
                ++total_removed;
                continue;
            }
            int s[3] = {t.x(), t.y(), t.z()};
            std::sort(s, s + 3);
            TriKey key{s[0], s[1], s[2]};
            if (seen.insert(key).second) {
                unique_tris.push_back(t);
            } else {
                ++total_removed;
            }
        }
        mesh.triangles_ = std::move(unique_tris);
    }

    const MeshTopologyConfig cfg{};
    // 2. Iteratively trim excess triangles on edges with > 2 incident faces
    for (int pass = 0; pass < cfg.non_manifold_repair_passes; ++pass) {
        const size_t n_tris = mesh.triangles_.size();
        if (n_tris == 0) break;

        struct EdgeTriRef {
            size_t tri_idx;
            int u, v;  // directed edge in this triangle
            double area;
        };
        absl::flat_hash_map<uint64_t, std::vector<EdgeTriRef>> edge_tris;
        edge_tris.reserve(n_tris * 2);

        for (size_t ti = 0; ti < n_tris; ++ti) {
            const auto& t = mesh.triangles_[ti];
            const auto& p0 = mesh.vertices_[static_cast<size_t>(t.x())];
            const auto& p1 = mesh.vertices_[static_cast<size_t>(t.y())];
            const auto& p2 = mesh.vertices_[static_cast<size_t>(t.z())];
            const double area = 0.5 * ((p1 - p0).cross(p2 - p0)).norm();
            const int idx[3] = {t.x(), t.y(), t.z()};
            for (int e = 0; e < 3; ++e) {
                const int u = idx[e];
                const int v = idx[(e + 1) % 3];
                edge_tris[MakeUndirectedEdgeKey(u, v)].push_back({ti, u, v, area});
            }
        }

        std::vector<bool> remove_mask(n_tris, false);
        size_t pass_removed = 0;

        for (auto& kv : edge_tris) {
            auto& refs = kv.second;
            if (refs.size() <= 2) continue;

            // Sort largest area first
            std::sort(refs.begin(), refs.end(), [](const EdgeTriRef& a, const EdgeTriRef& b) {
                return a.area > b.area;
            });

            // Keep best primary triangle, plus best opposite-oriented partner if one exists
            size_t keep_a = refs[0].tri_idx;
            size_t keep_b = refs[1].tri_idx;
            for (size_t k = 1; k < refs.size(); ++k) {
                if (refs[k].u == refs[0].v && refs[k].v == refs[0].u) {
                    keep_b = refs[k].tri_idx;
                    break;
                }
            }

            for (const auto& r : refs) {
                if (r.tri_idx != keep_a && r.tri_idx != keep_b && !remove_mask[r.tri_idx]) {
                    remove_mask[r.tri_idx] = true;
                    ++pass_removed;
                }
            }
        }

        if (pass_removed == 0) {
            break;
        }
        std::vector<Eigen::Vector3i> kept;
        kept.reserve(n_tris - pass_removed);
        for (size_t ti = 0; ti < n_tris; ++ti) {
            if (!remove_mask[ti]) kept.push_back(mesh.triangles_[ti]);
        }
        mesh.triangles_ = std::move(kept);
        total_removed += pass_removed;
    }

    if (total_removed > 0) {
        mesh.RemoveUnreferencedVertices();
    }
    return total_removed;
}

bool EnsureOutwardWinding(open3d::geometry::TriangleMesh& mesh) {
    const size_t n_tris = mesh.triangles_.size();
    const size_t n_verts = mesh.vertices_.size();
    if (n_tris == 0 || n_verts == 0) {
        return false;
    }

    struct AdjEntry {
        size_t tri_idx;
        int u;
        int v;
    };
    absl::flat_hash_map<uint64_t, std::vector<AdjEntry>> edge_map;
    edge_map.reserve(n_tris * 2);

    for (size_t ti = 0; ti < n_tris; ++ti) {
        const auto& t = mesh.triangles_[ti];
        const int idx[3] = {t.x(), t.y(), t.z()};
        for (int e = 0; e < 3; ++e) {
            const int u = idx[e];
            const int v = idx[(e + 1) % 3];
            edge_map[MakeUndirectedEdgeKey(u, v)].push_back({ti, u, v});
        }
    }

    std::vector<bool> visited(n_tris, false);
    bool any_flipped = false;

    for (size_t start = 0; start < n_tris; ++start) {
        if (visited[start]) continue;

        std::vector<size_t> comp;
        std::queue<size_t> q;
        visited[start] = true;
        q.push(start);

        while (!q.empty()) {
            const size_t curr = q.front();
            q.pop();
            comp.push_back(curr);

            const auto& ct = mesh.triangles_[curr];
            const int cidx[3] = {ct.x(), ct.y(), ct.z()};
            for (int e = 0; e < 3; ++e) {
                const int u = cidx[e];
                const int v = cidx[(e + 1) % 3];
                const auto it = edge_map.find(MakeUndirectedEdgeKey(u, v));
                if (it == edge_map.end() || it->second.size() != 2) continue;

                const auto& pair = it->second;
                const AdjEntry& other = (pair[0].tri_idx == curr) ? pair[1] : pair[0];
                if (visited[other.tri_idx]) continue;

                // Consistent manifold winding requires opposite directed traversal (other.u == v)
                if (other.u == u && other.v == v) {
                    auto& nt = mesh.triangles_[other.tri_idx];
                    std::swap(nt.y(), nt.z());
                    any_flipped = true;
                }
                visited[other.tri_idx] = true;
                q.push(other.tri_idx);
            }
        }

        double comp_vol6 = 0.0;
        for (size_t ti : comp) {
            const auto& t = mesh.triangles_[ti];
            const auto& v0 = mesh.vertices_[static_cast<size_t>(t.x())];
            const auto& v1 = mesh.vertices_[static_cast<size_t>(t.y())];
            const auto& v2 = mesh.vertices_[static_cast<size_t>(t.z())];
            comp_vol6 += v0.dot(v1.cross(v2));
        }

        if (comp_vol6 < -kGeomEps) {
            for (size_t ti : comp) {
                std::swap(mesh.triangles_[ti].y(), mesh.triangles_[ti].z());
            }
            any_flipped = true;
        }
    }

    mesh.ComputeVertexNormals(true);
    return any_flipped;
}

size_t ApplyHorizontalPlaneCutAndCap(
    open3d::geometry::TriangleMesh& mesh,
    float height_ratio,
    double y_cut_override) {
    if (mesh.vertices_.empty() || mesh.triangles_.empty()) {
        return 0;
    }

    double y_min = std::numeric_limits<double>::max();
    double y_max = std::numeric_limits<double>::lowest();
    for (const auto& v : mesh.vertices_) {
        y_min = std::min(y_min, v.y());
        y_max = std::max(y_max, v.y());
    }
    const MeshTopologyConfig cfg{};
    const double y_span = y_max - y_min;
    if (y_span < kMinSpanEps) {
        return 0;
    }

    const double ratio = std::clamp(static_cast<double>(height_ratio), 0.0, cfg.max_plane_cut_ratio);
    const double snap_eps = kMinSpanEps * y_span;
    const double y_cut = std::isfinite(y_cut_override) ? y_cut_override : (y_min + ratio * y_span);
    if (std::isfinite(y_cut_override) && (y_cut <= y_min + snap_eps || y_cut >= y_max - snap_eps)) {
        return 0;
    }

    const bool has_colors = (mesh.vertex_colors_.size() == mesh.vertices_.size());
    const bool has_normals = (mesh.vertex_normals_.size() == mesh.vertices_.size());

    // Snap near-plane vertices directly onto y_cut to avoid sliver triangles
    for (auto& v : mesh.vertices_) {
        if (std::abs(v.y() - y_cut) <= snap_eps) {
            v.y() = y_cut;
        }
    }

    absl::flat_hash_map<uint64_t, int> edge_cut_cache;
    edge_cut_cache.reserve(mesh.triangles_.size() / 4);

    auto get_or_create_cut_vertex = [&](int u, int v) -> int {
        const uint64_t key = MakeUndirectedEdgeKey(u, v);
        auto it = edge_cut_cache.find(key);
        if (it != edge_cut_cache.end()) {
            return it->second;
        }
        const auto& pu = mesh.vertices_[static_cast<size_t>(u)];
        const auto& pv = mesh.vertices_[static_cast<size_t>(v)];
        const double denom = pv.y() - pu.y();
        const double t = (std::abs(denom) > kGeomEps)
                             ? std::clamp((y_cut - pu.y()) / denom, 0.0, 1.0)
                             : 0.5;
        Eigen::Vector3d p_new = pu + t * (pv - pu);
        p_new.y() = y_cut;
        const int new_idx = static_cast<int>(mesh.vertices_.size());
        mesh.vertices_.push_back(p_new);
        if (has_colors) {
            const auto& cu = mesh.vertex_colors_[static_cast<size_t>(u)];
            const auto& cv = mesh.vertex_colors_[static_cast<size_t>(v)];
            mesh.vertex_colors_.push_back(cu + t * (cv - cu));
        }
        if (has_normals) {
            const auto& nu = mesh.vertex_normals_[static_cast<size_t>(u)];
            const auto& nv = mesh.vertex_normals_[static_cast<size_t>(v)];
            Eigen::Vector3d n_new = nu + t * (nv - nu);
            if (n_new.norm() > kMinNormalNormEps) n_new.normalize();
            mesh.vertex_normals_.push_back(n_new);
        }
        edge_cut_cache.emplace(key, new_idx);
        return new_idx;
    };

    std::vector<Eigen::Vector3i> clipped_tris;
    clipped_tris.reserve(mesh.triangles_.size());

    for (const auto& tri : mesh.triangles_) {
        const int idx[3] = {tri.x(), tri.y(), tri.z()};
        const bool above[3] = {
            mesh.vertices_[static_cast<size_t>(idx[0])].y() >= y_cut,
            mesh.vertices_[static_cast<size_t>(idx[1])].y() >= y_cut,
            mesh.vertices_[static_cast<size_t>(idx[2])].y() >= y_cut
        };
        const int n_above = (above[0] ? 1 : 0) + (above[1] ? 1 : 0) + (above[2] ? 1 : 0);

        if (n_above == 0) {
            continue;
        }
        if (n_above == 3) {
            clipped_tris.push_back(tri);
            continue;
        }

        // Rotate indices so a single vertex is the odd-one-out at position 0
        int rot = 0;
        if (n_above == 1) {
            rot = above[0] ? 0 : (above[1] ? 1 : 2);
        } else {
            rot = !above[0] ? 0 : (!above[1] ? 1 : 2);
        }
        const int v0 = idx[rot];
        const int v1 = idx[(rot + 1) % 3];
        const int v2 = idx[(rot + 2) % 3];

        const int c01 = get_or_create_cut_vertex(v0, v1);
        const int c02 = get_or_create_cut_vertex(v0, v2);

        if (n_above == 1) {
            if (v0 != c01 && c01 != c02 && c02 != v0) {
                clipped_tris.emplace_back(v0, c01, c02);
            }
        } else {
            // v1, v2 are above; v0 is below -> quad (v1, v2, c02, c01)
            if (v1 != v2 && v2 != c02 && c02 != v1) {
                clipped_tris.emplace_back(v1, v2, c02);
            }
            if (v1 != c02 && c02 != c01 && c01 != v1) {
                clipped_tris.emplace_back(v1, c02, c01);
            }
        }
    }

    mesh.triangles_ = std::move(clipped_tris);
    mesh.RemoveDegenerateTriangles();
    mesh.RemoveUnreferencedVertices();
    RepairNonManifoldEdges(mesh);

    if (mesh.vertices_.empty() || mesh.triangles_.empty()) {
        return 0;
    }

    // Prune tiny disconnected debris left behind by the cut
    {
        auto [cids, ccounts, careas] = mesh.ClusterConnectedTriangles();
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
            if (!to_remove.empty()) {
                mesh.RemoveTrianglesByIndex(to_remove);
                mesh.RemoveUnreferencedVertices();
            }
        }
    }

    // Collect boundary half-edges lying on y = y_cut and chain closed loops
    const double on_plane_tol = kOnPlaneTolScale * std::max(1.0, y_span);
    absl::flat_hash_set<uint64_t> dir_edges;
    dir_edges.reserve(mesh.triangles_.size() * 3);
    for (const auto& t : mesh.triangles_) {
        dir_edges.insert(MakeDirectedEdgeKey(t.x(), t.y()));
        dir_edges.insert(MakeDirectedEdgeKey(t.y(), t.z()));
        dir_edges.insert(MakeDirectedEdgeKey(t.z(), t.x()));
    }

    absl::flat_hash_map<int, std::vector<int>> plane_adj;
    absl::flat_hash_set<uint64_t> plane_half_edges;
    for (const auto& t : mesh.triangles_) {
        const int idx[3] = {t.x(), t.y(), t.z()};
        for (int e = 0; e < 3; ++e) {
            const int u = idx[e];
            const int v = idx[(e + 1) % 3];
            if (dir_edges.find(MakeDirectedEdgeKey(v, u)) != dir_edges.end()) {
                continue;
            }
            const double yu = mesh.vertices_[static_cast<size_t>(u)].y();
            const double yv = mesh.vertices_[static_cast<size_t>(v)].y();
            if (std::abs(yu - y_cut) <= on_plane_tol && std::abs(yv - y_cut) <= on_plane_tol) {
                plane_adj[u].push_back(v);
                plane_half_edges.insert(MakeDirectedEdgeKey(u, v));
            }
        }
    }

    if (plane_half_edges.empty()) {
        return 0;
    }

    // Chain closed loops on y = y_cut
    std::vector<std::vector<int>> closed_loops;
    absl::flat_hash_set<uint64_t> used_edges;
    for (const auto& kv : plane_adj) {
        const int start_u = kv.first;
        for (int first_v : kv.second) {
            const uint64_t first_key = MakeDirectedEdgeKey(start_u, first_v);
            if (used_edges.find(first_key) != used_edges.end()) continue;

            std::vector<int> chain;
            chain.push_back(start_u);
            used_edges.insert(first_key);
            int curr = first_v;
            bool closed = false;

            for (size_t step = 0; step <= plane_half_edges.size(); ++step) {
                if (curr == start_u) {
                    closed = true;
                    break;
                }
                chain.push_back(curr);
                auto it = plane_adj.find(curr);
                if (it == plane_adj.end()) break;
                int next_v = -1;
                for (int cand : it->second) {
                    if (used_edges.find(MakeDirectedEdgeKey(curr, cand)) == used_edges.end()) {
                        next_v = cand;
                        break;
                    }
                }
                if (next_v < 0) break;
                used_edges.insert(MakeDirectedEdgeKey(curr, next_v));
                curr = next_v;
            }

            if (closed && chain.size() >= 3) {
                closed_loops.push_back(std::move(chain));
            }
        }
    }

    if (closed_loops.empty()) {
        return 0;
    }

    // Project loops to 2D (x, z) and classify outer contours vs nested inner holes
    struct Loop2D {
        std::vector<int> indices;
        std::vector<Eigen::Vector2d> pts;
        double abs_area = 0.0;
        int depth = 0;
        int parent = -1;
    };

    std::vector<Loop2D> loops;
    loops.reserve(closed_loops.size());
    for (auto& c : closed_loops) {
        Loop2D l;
        l.pts.reserve(c.size());
        for (int idx : c) {
            const auto& p = mesh.vertices_[static_cast<size_t>(idx)];
            l.pts.emplace_back(p.x(), p.z());
        }
        l.abs_area = std::abs(SignedArea2D(l.pts));
        if (l.abs_area > kGeomEps) {
            l.indices = std::move(c);
            loops.push_back(std::move(l));
        }
    }

    // Sort descending by area so outer loops precede inner holes
    std::sort(loops.begin(), loops.end(), [](const Loop2D& a, const Loop2D& b) {
        return a.abs_area > b.abs_area;
    });

    for (size_t i = 0; i < loops.size(); ++i) {
        const Eigen::Vector2d probe = loops[i].pts[0];
        for (size_t j = 0; j < i; ++j) {
            if (PointInPolygon2D(probe, loops[j].pts)) {
                ++loops[i].depth;
                loops[i].parent = static_cast<int>(j);
            }
        }
    }

    // Even depth => outer boundary; odd depth => inner hole inside loops[parent]
    std::vector<Eigen::Vector3i> cap_tris;
    for (size_t i = 0; i < loops.size(); ++i) {
        if (loops[i].depth % 2 != 0) continue;

        // Ensure outer loop is CCW in (x, z)
        std::vector<int> outer = loops[i].indices;
        if (SignedArea2D(loops[i].pts) < 0.0) {
            std::reverse(outer.begin(), outer.end());
        }

        // Collect direct child holes (depth == loops[i].depth + 1 and parent == i)
        std::vector<size_t> child_holes;
        for (size_t h = i + 1; h < loops.size(); ++h) {
            if (loops[h].parent == static_cast<int>(i) && loops[h].depth == loops[i].depth + 1) {
                child_holes.push_back(h);
            }
        }

        // Sort holes by max-x descending for standard Eberly hole bridging
        std::sort(child_holes.begin(), child_holes.end(), [&](size_t a, size_t b) {
            double max_xa = -kScoreSentinel, max_xb = -kScoreSentinel;
            for (const auto& p : loops[a].pts) max_xa = std::max(max_xa, p.x());
            for (const auto& p : loops[b].pts) max_xb = std::max(max_xb, p.x());
            return max_xa > max_xb;
        });

        for (size_t h_idx : child_holes) {
            std::vector<int> hole = loops[h_idx].indices;
            if (SignedArea2D(loops[h_idx].pts) > 0.0) {
                std::reverse(hole.begin(), hole.end());  // CW for hole
            }

            // Pick rightmost vertex in hole
            size_t hole_best = 0;
            double max_x = -kScoreSentinel;
            for (size_t k = 0; k < hole.size(); ++k) {
                const double x = mesh.vertices_[static_cast<size_t>(hole[k])].x();
                if (x > max_x) {
                    max_x = x;
                    hole_best = k;
                }
            }
            const Eigen::Vector2d h_pt(
                mesh.vertices_[static_cast<size_t>(hole[hole_best])].x(),
                mesh.vertices_[static_cast<size_t>(hole[hole_best])].z());

            // Find closest visible vertex on outer polygon (preferring x >= h_pt.x)
            size_t outer_best = 0;
            double best_dist = kScoreSentinel;
            for (size_t ok = 0; ok < outer.size(); ++ok) {
                const auto& op3 = mesh.vertices_[static_cast<size_t>(outer[ok])];
                const Eigen::Vector2d op(op3.x(), op3.z());
                const double d = (op - h_pt).squaredNorm();
                // Check segment visibility against outer edges
                bool blocked = false;
                for (size_t e = 0; e < outer.size(); ++e) {
                    const size_t e_next = (e + 1) % outer.size();
                    if (e == ok || e_next == ok) continue;
                    const auto& a3 = mesh.vertices_[static_cast<size_t>(outer[e])];
                    const auto& b3 = mesh.vertices_[static_cast<size_t>(outer[e_next])];
                    if (SegmentsIntersect2D(
                            h_pt, op,
                            Eigen::Vector2d(a3.x(), a3.z()),
                            Eigen::Vector2d(b3.x(), b3.z()))) {
                        blocked = true;
                        break;
                    }
                }
                if (!blocked && d < best_dist) {
                    best_dist = d;
                    outer_best = ok;
                }
            }

            // Splice hole into outer polygon at (outer_best <-> hole_best)
            std::vector<int> merged;
            merged.reserve(outer.size() + hole.size() + 2);
            for (size_t k = 0; k <= outer_best; ++k) {
                merged.push_back(outer[k]);
            }
            for (size_t k = 0; k < hole.size(); ++k) {
                merged.push_back(hole[(hole_best + k) % hole.size()]);
            }
            merged.push_back(hole[hole_best]);
            for (size_t k = outer_best; k < outer.size(); ++k) {
                merged.push_back(outer[k]);
            }
            outer = std::move(merged);
        }

        TriangulateSimplePolygon2D(std::move(outer), mesh.vertices_, cap_tris);
    }

    const size_t added = cap_tris.size();
    mesh.triangles_.insert(mesh.triangles_.end(), cap_tris.begin(), cap_tris.end());
    mesh.RemoveDegenerateTriangles();
    EnsureOutwardWinding(mesh);
    return added;
}

size_t FillMeshHoles(
    open3d::geometry::TriangleMesh& mesh,
    int max_boundary_edges,
    bool force_watertight,
    int fairing_iterations,
    double max_hole_diameter_m) {
    if (mesh.vertices_.empty() || mesh.triangles_.empty()) {
        return 0;
    }

    const MeshTopologyConfig cfg{};
    const int max_edges = std::max(3, max_boundary_edges);
    const bool has_colors = (mesh.vertex_colors_.size() == mesh.vertices_.size());
    const bool has_normals = (mesh.vertex_normals_.size() == mesh.vertices_.size());

    absl::flat_hash_set<uint64_t> dir_edges;
    dir_edges.reserve(mesh.triangles_.size() * 3);
    for (const auto& t : mesh.triangles_) {
        dir_edges.insert(MakeDirectedEdgeKey(t.x(), t.y()));
        dir_edges.insert(MakeDirectedEdgeKey(t.y(), t.z()));
        dir_edges.insert(MakeDirectedEdgeKey(t.z(), t.x()));
    }

    absl::flat_hash_map<int, std::vector<int>> boundary_adj;
    std::vector<std::pair<int, int>> boundary_edges;
    for (const auto& t : mesh.triangles_) {
        const int idx[3] = {t.x(), t.y(), t.z()};
        for (int e = 0; e < 3; ++e) {
            const int u = idx[e];
            const int v = idx[(e + 1) % 3];
            if (dir_edges.find(MakeDirectedEdgeKey(v, u)) == dir_edges.end()) {
                boundary_adj[u].push_back(v);
                boundary_edges.emplace_back(u, v);
            }
        }
    }

    if (boundary_edges.empty()) {
        return 0;
    }

    absl::flat_hash_set<uint64_t> visited_edges;
    visited_edges.reserve(boundary_edges.size());

    size_t holes_filled = 0;

    for (const auto& be : boundary_edges) {
        const uint64_t start_key = MakeDirectedEdgeKey(be.first, be.second);
        if (visited_edges.find(start_key) != visited_edges.end()) {
            continue;
        }

        std::vector<int> loop;
        loop.push_back(be.first);
        visited_edges.insert(start_key);

        int prev = be.first;
        int curr = be.second;
        bool closed = false;

        for (size_t step = 0; step <= boundary_edges.size(); ++step) {
            if (curr == be.first) {
                closed = true;
                break;
            }
            loop.push_back(curr);
            auto it = boundary_adj.find(curr);
            if (it == boundary_adj.end()) break;

            // Choose unvisited outgoing edge; if pinch vertex, pick straightest continuation
            int best_next = -1;
            double best_cos = -2.0;
            const Eigen::Vector3d d_in = (mesh.vertices_[static_cast<size_t>(curr)] -
                                          mesh.vertices_[static_cast<size_t>(prev)]).normalized();
            for (int cand : it->second) {
                if (visited_edges.find(MakeDirectedEdgeKey(curr, cand)) != visited_edges.end()) {
                    continue;
                }
                const Eigen::Vector3d d_out = (mesh.vertices_[static_cast<size_t>(cand)] -
                                               mesh.vertices_[static_cast<size_t>(curr)]).normalized();
                const double c = d_in.dot(d_out);
                if (c > best_cos) {
                    best_cos = c;
                    best_next = cand;
                }
            }
            if (best_next < 0) break;
            visited_edges.insert(MakeDirectedEdgeKey(curr, best_next));
            prev = curr;
            curr = best_next;
        }

        if (!closed || loop.size() < 3) {
            continue;
        }
        if (!force_watertight && static_cast<int>(loop.size()) > max_edges) {
            continue;
        }
        if (!force_watertight && max_hole_diameter_m > 0.0) {
            Eigen::Vector3d lo = mesh.vertices_[static_cast<size_t>(loop[0])];
            Eigen::Vector3d hi = lo;
            for (size_t i = 1; i < loop.size(); ++i) {
                const auto& p = mesh.vertices_[static_cast<size_t>(loop[i])];
                lo = lo.cwiseMin(p);
                hi = hi.cwiseMax(p);
            }
            if ((hi - lo).norm() > max_hole_diameter_m) {
                continue;
            }
        }

        // Reverse loop so emitted triangles traverse twin half-edges cleanly
        std::vector<int> poly(loop.rbegin(), loop.rend());

        // Compute Newell loop normal and average boundary edge length
        Eigen::Vector3d newell = Eigen::Vector3d::Zero();
        double edge_len_sum = 0.0;
        for (size_t i = 0; i < poly.size(); ++i) {
            const auto& a = mesh.vertices_[static_cast<size_t>(poly[i])];
            const auto& b = mesh.vertices_[static_cast<size_t>(poly[(i + 1) % poly.size()])];
            newell.x() += (a.y() - b.y()) * (a.z() + b.z());
            newell.y() += (a.z() - b.z()) * (a.x() + b.x());
            newell.z() += (a.x() - b.x()) * (a.y() + b.y());
            edge_len_sum += (b - a).norm();
        }
        const double avg_edge = edge_len_sum / static_cast<double>(poly.size());
        if (newell.norm() > kGeomEps) {
            newell.normalize();
        } else {
            newell = Eigen::Vector3d::UnitY();
        }

        // Greedy minimum-angle advancing-front ear-clipping
        std::vector<Eigen::Vector3i> patch_tris;
        patch_tris.reserve(poly.size() - 2);

        while (poly.size() > 3) {
            const size_t n = poly.size();
            size_t best_i = 0;
            double best_score = -kScoreSentinel;

            for (size_t i = 0; i < n; ++i) {
                const size_t p_idx = (i + n - 1) % n;
                const size_t n_idx = (i + 1) % n;
                const int vp = poly[p_idx];
                const int vi = poly[i];
                const int vn = poly[n_idx];

                const Eigen::Vector3d e1 = mesh.vertices_[static_cast<size_t>(vp)] -
                                           mesh.vertices_[static_cast<size_t>(vi)];
                const Eigen::Vector3d e2 = mesh.vertices_[static_cast<size_t>(vn)] -
                                           mesh.vertices_[static_cast<size_t>(vi)];
                const double l1 = e1.norm();
                const double l2 = e2.norm();
                if (l1 < kGeomEps || l2 < kGeomEps) {
                    best_i = i;
                    best_score = kDegenerateEarScore;
                    break;
                }

                // Smaller angle => larger dot product
                const double cos_ang = std::clamp(e1.dot(e2) / (l1 * l2), -1.0, 1.0);
                const Eigen::Vector3d cr = e1.cross(e2);
                const double orient_bonus = (cr.dot(newell) >= 0.0) ? cfg.hole_orient_bonus : 0.0;
                const bool edge_exists =
                    (dir_edges.find(MakeDirectedEdgeKey(vp, vn)) != dir_edges.end());
                const double manifold_penalty = edge_exists ? cfg.hole_manifold_penalty : 0.0;
                const double score = orient_bonus + manifold_penalty + cos_ang;
                if (score > best_score) {
                    best_score = score;
                    best_i = i;
                }
            }

            const size_t p_idx = (best_i + n - 1) % n;
            const size_t n_idx = (best_i + 1) % n;
            const int vp = poly[p_idx];
            const int vi = poly[best_i];
            const int vn = poly[n_idx];
            if (vp != vi && vi != vn && vn != vp) {
                patch_tris.emplace_back(vp, vi, vn);
                dir_edges.insert(MakeDirectedEdgeKey(vp, vi));
                dir_edges.insert(MakeDirectedEdgeKey(vi, vn));
                dir_edges.insert(MakeDirectedEdgeKey(vn, vp));
            }
            poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(best_i));
        }

        if (poly.size() == 3 && poly[0] != poly[1] && poly[1] != poly[2] && poly[2] != poly[0]) {
            patch_tris.emplace_back(poly[0], poly[1], poly[2]);
        }

        // Optional interior midpoint subdivision + Laplacian fairing for larger holes
        if (fairing_iterations > 0 && loop.size() >= cfg.hole_fairing_min_loop &&
            avg_edge > kMinNormalNormEps && !patch_tris.empty()) {
            absl::flat_hash_set<int> boundary_set(loop.begin(), loop.end());
            std::vector<int> interior_verts;
            const size_t max_new_verts = std::min(loop.size() * 2, cfg.hole_fairing_max_new_verts);

            for (int sub_pass = 0; sub_pass < cfg.hole_fairing_subdivision_passes && interior_verts.size() < max_new_verts; ++sub_pass) {
                // Find longest interior edge in patch_tris
                absl::flat_hash_map<uint64_t, int> split_mid;
                std::vector<Eigen::Vector3i> next_patch;
                next_patch.reserve(patch_tris.size() * 2);
                bool any_split = false;

                for (const auto& pt : patch_tris) {
                    const int tv[3] = {pt.x(), pt.y(), pt.z()};
                    int best_e = -1;
                    double best_len = cfg.hole_split_edge_factor * avg_edge;
                    for (int e = 0; e < 3; ++e) {
                        const int a = tv[e];
                        const int b = tv[(e + 1) % 3];
                        // Never split a boundary edge (keeps seam watertight)
                        if (boundary_set.count(a) && boundary_set.count(b)) continue;
                        const double len = (mesh.vertices_[static_cast<size_t>(b)] -
                                            mesh.vertices_[static_cast<size_t>(a)]).norm();
                        if (len > best_len) {
                            best_len = len;
                            best_e = e;
                        }
                    }

                    if (best_e < 0 || interior_verts.size() >= max_new_verts) {
                        next_patch.push_back(pt);
                        continue;
                    }

                    const int a = tv[best_e];
                    const int b = tv[(best_e + 1) % 3];
                    const int c = tv[(best_e + 2) % 3];
                    const uint64_t ek = MakeUndirectedEdgeKey(a, b);
                    int mid_idx = -1;
                    auto mit = split_mid.find(ek);
                    if (mit != split_mid.end()) {
                        mid_idx = mit->second;
                    } else {
                        mid_idx = static_cast<int>(mesh.vertices_.size());
                        mesh.vertices_.push_back(
                            0.5 * (mesh.vertices_[static_cast<size_t>(a)] +
                                   mesh.vertices_[static_cast<size_t>(b)]));
                        if (has_colors) {
                            mesh.vertex_colors_.push_back(
                                0.5 * (mesh.vertex_colors_[static_cast<size_t>(a)] +
                                       mesh.vertex_colors_[static_cast<size_t>(b)]));
                        }
                        if (has_normals) {
                            Eigen::Vector3d n_mid = 0.5 * (mesh.vertex_normals_[static_cast<size_t>(a)] +
                                                           mesh.vertex_normals_[static_cast<size_t>(b)]);
                            if (n_mid.norm() > kMinNormalNormEps) n_mid.normalize();
                            mesh.vertex_normals_.push_back(n_mid);
                        }
                        split_mid.emplace(ek, mid_idx);
                        interior_verts.push_back(mid_idx);
                    }
                    next_patch.emplace_back(a, mid_idx, c);
                    next_patch.emplace_back(mid_idx, b, c);
                    any_split = true;
                }
                patch_tris = std::move(next_patch);
                if (!any_split) break;
            }

            if (!interior_verts.empty()) {
                absl::flat_hash_map<int, std::vector<int>> patch_adj;
                for (const auto& pt : patch_tris) {
                    const int tv[3] = {pt.x(), pt.y(), pt.z()};
                    for (int e = 0; e < 3; ++e) {
                        const int a = tv[e];
                        const int b = tv[(e + 1) % 3];
                        patch_adj[a].push_back(b);
                        patch_adj[b].push_back(a);
                    }
                }
                for (int it = 0; it < fairing_iterations; ++it) {
                    std::vector<Eigen::Vector3d> new_pos(interior_verts.size());
                    std::vector<Eigen::Vector3d> new_col(interior_verts.size());
                    for (size_t idx = 0; idx < interior_verts.size(); ++idx) {
                        const int v_id = interior_verts[idx];
                        const auto& nbs = patch_adj[v_id];
                        if (nbs.empty()) {
                            new_pos[idx] = mesh.vertices_[static_cast<size_t>(v_id)];
                            if (has_colors) new_col[idx] = mesh.vertex_colors_[static_cast<size_t>(v_id)];
                            continue;
                        }
                        Eigen::Vector3d p_sum = Eigen::Vector3d::Zero();
                        Eigen::Vector3d c_sum = Eigen::Vector3d::Zero();
                        for (int nb : nbs) {
                            p_sum += mesh.vertices_[static_cast<size_t>(nb)];
                            if (has_colors) c_sum += mesh.vertex_colors_[static_cast<size_t>(nb)];
                        }
                        const double inv_n = 1.0 / static_cast<double>(nbs.size());
                        new_pos[idx] = 0.5 * mesh.vertices_[static_cast<size_t>(v_id)] + 0.5 * (p_sum * inv_n);
                        if (has_colors) {
                            new_col[idx] = 0.5 * mesh.vertex_colors_[static_cast<size_t>(v_id)] + 0.5 * (c_sum * inv_n);
                        }
                    }
                    for (size_t idx = 0; idx < interior_verts.size(); ++idx) {
                        const int v_id = interior_verts[idx];
                        mesh.vertices_[static_cast<size_t>(v_id)] = new_pos[idx];
                        if (has_colors) mesh.vertex_colors_[static_cast<size_t>(v_id)] = new_col[idx];
                    }
                }
            }
        }

        mesh.triangles_.insert(mesh.triangles_.end(), patch_tris.begin(), patch_tris.end());
        ++holes_filled;
    }

    if (holes_filled > 0) {
        mesh.RemoveDegenerateTriangles();
        RepairNonManifoldEdges(mesh);
        EnsureOutwardWinding(mesh);
    }
    return holes_filled;
}


size_t OrientNormalsTowardCameras(
    open3d::geometry::TriangleMesh& mesh,
    const std::vector<MetricKeyframe>& keyframes) {
    if (mesh.vertices_.empty() || keyframes.empty()) {
        return 0;
    }
    if (mesh.vertex_normals_.size() != mesh.vertices_.size()) {
        mesh.ComputeVertexNormals(true);
    }

    const MeshTopologyConfig cfg{};
    const size_t max_kfs = cfg.normal_orient_max_kfs;
    const size_t kf_stride = std::max<size_t>(1, keyframes.size() / max_kfs);
    struct CamView {
        Eigen::Matrix3d R_cw;
        Eigen::Vector3d t_cw;
        Eigen::Vector3d cam_pos;
        Intrinsics K;
        const float* depth = nullptr;
    };
    std::vector<CamView> views;
    views.reserve(max_kfs);
    for (size_t i = 0; i < keyframes.size(); i += kf_stride) {
        const auto& kf = keyframes[i];
        if (kf.metric_depth_m.empty() || kf.depth_intrinsics.width <= 0 || kf.depth_intrinsics.height <= 0) {
            continue;
        }
        CamView v;
        const Eigen::Matrix4d T_wc = kf.T_wc.cast<double>();
        const Eigen::Matrix4d T_cw = T_wc.inverse();
        v.R_cw = T_cw.block<3, 3>(0, 0);
        v.t_cw = T_cw.block<3, 1>(0, 3);
        v.cam_pos = T_wc.block<3, 1>(0, 3);
        v.K = kf.depth_intrinsics;
        v.depth = kf.metric_depth_m.data();
        views.push_back(v);
    }
    if (views.empty()) {
        return 0;
    }

    size_t flipped = 0;
    for (size_t vi = 0; vi < mesh.vertices_.size(); ++vi) {
        const Eigen::Vector3d& p = mesh.vertices_[vi];
        Eigen::Vector3d& n = mesh.vertex_normals_[vi];
        if (!p.allFinite() || !n.allFinite() || n.norm() < kMinSpanEps) continue;

        double vote = 0.0;
        double weight_sum = 0.0;
        for (const auto& cam : views) {
            const Eigen::Vector3d pc = cam.R_cw * p + cam.t_cw;
            if (pc.z() <= cfg.normal_orient_min_depth_m) continue;
            const int u = static_cast<int>(std::round(pc.x() * cam.K.fx / pc.z() + cam.K.cx));
            const int v = static_cast<int>(std::round(pc.y() * cam.K.fy / pc.z() + cam.K.cy));
            if (u < 0 || u >= cam.K.width || v < 0 || v >= cam.K.height) continue;
            const float d = cam.depth[v * cam.K.width + u];
            if (d <= static_cast<float>(cfg.normal_orient_min_depth_m) ||
                std::abs(pc.z() - static_cast<double>(d)) > cfg.normal_orient_depth_rel_tol * pc.z()) {
                continue;
            }
            const Eigen::Vector3d dir = (cam.cam_pos - p).normalized();
            const double w = 1.0 / (pc.z() * pc.z());
            vote += w * n.dot(dir);
            weight_sum += w;
        }
        if (weight_sum > 0.0 && vote < cfg.normal_orient_flip_vote_ratio * weight_sum) {
            n = -n;
            ++flipped;
        }
    }
    return flipped;
}


}  // namespace pocketscan

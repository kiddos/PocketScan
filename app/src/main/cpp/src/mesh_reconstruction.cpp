#include "mesh_reconstruction.h"

#include <Eigen/Dense>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "Reconstructors.h"

#ifdef __ANDROID__
#include <android/log.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PocketScanMesh", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "PocketScanMesh", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PocketScanMesh", __VA_ARGS__)
#else
#define LOGI(...)
#define LOGW(...)
#define LOGE(...)
#endif

namespace pocketscan {

namespace {

inline uint64_t MakeUndirectedEdgeKey(int a, int b) noexcept {
    const uint32_t lo = static_cast<uint32_t>(std::min(a, b));
    const uint32_t hi = static_cast<uint32_t>(std::max(a, b));
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

inline uint64_t MakeDirectedEdgeKey(int u, int v) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32) |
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
    const bool has_neg = (d1 < -1e-12) || (d2 < -1e-12) || (d3 < -1e-12);
    const bool has_pos = (d1 > 1e-12) || (d2 > 1e-12) || (d3 > 1e-12);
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
                               (p.x() < (xj - xi) * (p.y() - yi) / ((yj - yi) + 1e-30) + xi);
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
    return ((o1 > 1e-12 && o2 < -1e-12) || (o1 < -1e-12 && o2 > 1e-12)) &&
           ((o3 > 1e-12 && o4 < -1e-12) || (o3 < -1e-12 && o4 > 1e-12));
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
    const size_t max_iters = poly_indices.size() * poly_indices.size() + 16;
    while (poly_indices.size() > 3 && guard++ < max_iters) {
        const size_t n = poly_indices.size();
        bool ear_found = false;
        size_t best_ear = 0;
        double best_score = -1e30;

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
            if (cross <= 1e-12) {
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
            const double perim = l0 + l1 + l2 + 1e-12;
            const double score = cross / (perim * perim);
            if (!ear_found || score > best_score) {
                ear_found = true;
                best_score = score;
                best_ear = i;
            }
        }

        if (!ear_found) {
            // Degenerate fallback: pick vertex with largest positive cross (or any non-collinear)
            double max_cross = -1e30;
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

// ============================================================================
// In-Memory Streams for Kazhdan PoissonRecon
// ============================================================================

class MemoryOrientedSampleStream
    : public PoissonRecon::Reconstructor::InputOrientedSampleStream<
          float, 3, PoissonRecon::Point<float, 3>> {
public:
    using Position = PoissonRecon::Reconstructor::Position<float, 3>;
    using Normal = PoissonRecon::Reconstructor::Normal<float, 3>;
    using Color = PoissonRecon::Point<float, 3>;

    MemoryOrientedSampleStream(
        const std::vector<Eigen::Vector3d>& positions,
        const std::vector<Eigen::Vector3d>& normals,
        const std::vector<Eigen::Vector3d>& colors)
        : positions_(positions), normals_(normals), colors_(colors), cursor_(0) {}

    void reset() override { cursor_.store(0, std::memory_order_release); }

    bool read(Position& p, Normal& n, Color& c) override {
        return read(0u, p, n, c);
    }

    bool read(unsigned int /*thread*/, Position& p, Normal& n, Color& c) override {
        const size_t idx = cursor_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= positions_.size()) {
            return false;
        }
        const auto& pos = positions_[idx];
        const auto& nrm = normals_[idx];
        const auto& col = colors_[idx];
        p = Position(static_cast<float>(pos.x()), static_cast<float>(pos.y()), static_cast<float>(pos.z()));
        n = Normal(static_cast<float>(nrm.x()), static_cast<float>(nrm.y()), static_cast<float>(nrm.z()));
        c = Color(static_cast<float>(col.x()), static_cast<float>(col.y()), static_cast<float>(col.z()));
        return true;
    }

private:
    const std::vector<Eigen::Vector3d>& positions_;
    const std::vector<Eigen::Vector3d>& normals_;
    const std::vector<Eigen::Vector3d>& colors_;
    std::atomic<size_t> cursor_;
};

class MemoryLevelSetVertexStream
    : public PoissonRecon::Reconstructor::OutputLevelSetVertexStream<
          float, 3, PoissonRecon::Point<float, 3>> {
public:
    using Position = PoissonRecon::Reconstructor::Position<float, 3>;
    using Gradient = PoissonRecon::Reconstructor::Gradient<float, 3>;
    using Weight = PoissonRecon::Reconstructor::Weight<float>;
    using Color = PoissonRecon::Point<float, 3>;

    MemoryLevelSetVertexStream(
        std::vector<Eigen::Vector3d>& out_vertices,
        std::vector<Eigen::Vector3d>& out_colors)
        : out_vertices_(out_vertices), out_colors_(out_colors) {}

    size_t size() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return out_vertices_.size();
    }

    size_t write(
        const Position& p,
        const Gradient& g,
        const Weight& w,
        const Color& c) override {
        return write(0u, p, g, w, c);
    }

    size_t write(
        unsigned int /*thread*/,
        const Position& p,
        const Gradient& /*g*/,
        const Weight& /*w*/,
        const Color& c) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t idx = out_vertices_.size();
        out_vertices_.emplace_back(p[0], p[1], p[2]);
        out_colors_.emplace_back(
            std::clamp(static_cast<double>(c[0]), 0.0, 1.0),
            std::clamp(static_cast<double>(c[1]), 0.0, 1.0),
            std::clamp(static_cast<double>(c[2]), 0.0, 1.0));
        return idx;
    }

private:
    mutable std::mutex mutex_;
    std::vector<Eigen::Vector3d>& out_vertices_;
    std::vector<Eigen::Vector3d>& out_colors_;
};

class MemoryFaceStream : public PoissonRecon::Reconstructor::OutputFaceStream<2> {
public:
    explicit MemoryFaceStream(std::vector<Eigen::Vector3i>& out_triangles)
        : out_triangles_(out_triangles) {}

    size_t size() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return out_triangles_.size();
    }

    size_t write(const PoissonRecon::Reconstructor::Face<2>& f) override {
        return write(0u, f);
    }

    size_t write(unsigned int /*thread*/, const PoissonRecon::Reconstructor::Face<2>& f) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t idx = out_triangles_.size();
        if (f.size() >= 3) {
            const int v0 = static_cast<int>(f[0]);
            for (size_t k = 1; k + 1 < f.size(); ++k) {
                const int v1 = static_cast<int>(f[k]);
                const int v2 = static_cast<int>(f[k + 1]);
                if (v0 != v1 && v1 != v2 && v2 != v0) {
                    out_triangles_.emplace_back(v0, v1, v2);
                }
            }
        }
        return idx;
    }

private:
    mutable std::mutex mutex_;
    std::vector<Eigen::Vector3i>& out_triangles_;
};

std::mutex& GetPoissonReconMutex() {
    static std::mutex mtx;
    return mtx;
}

}  // namespace

MeshWatertightStats InspectMeshTopology(const open3d::geometry::TriangleMesh& mesh) {
    MeshWatertightStats stats;
    const size_t n_verts = mesh.vertices_.size();
    if (n_verts == 0 || mesh.triangles_.empty()) {
        return stats;
    }

    std::unordered_map<uint64_t, int> edge_counts;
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

    stats.signed_volume = vol6 / 6.0;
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
        struct TriKey {
            int a, b, c;
            bool operator<(const TriKey& o) const {
                if (a != o.a) return a < o.a;
                if (b != o.b) return b < o.b;
                return c < o.c;
            }
        };
        std::map<TriKey, bool> seen;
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
            if (seen.find(key) == seen.end()) {
                seen[key] = true;
                unique_tris.push_back(t);
            } else {
                ++total_removed;
            }
        }
        mesh.triangles_ = std::move(unique_tris);
    }

    // 2. Iteratively trim excess triangles on edges with > 2 incident faces
    for (int pass = 0; pass < 3; ++pass) {
        const size_t n_tris = mesh.triangles_.size();
        if (n_tris == 0) break;

        struct EdgeTriRef {
            size_t tri_idx;
            int u, v;  // directed edge in this triangle
            double area;
        };
        std::unordered_map<uint64_t, std::vector<EdgeTriRef>> edge_tris;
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
    std::unordered_map<uint64_t, std::vector<AdjEntry>> edge_map;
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

        if (comp_vol6 < -1e-12) {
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
    const double y_span = y_max - y_min;
    if (y_span < 1e-6) {
        return 0;
    }

    const double ratio = std::clamp(static_cast<double>(height_ratio), 0.0, 0.80);
    const double snap_eps = 1e-6 * y_span;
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

    std::unordered_map<uint64_t, int> edge_cut_cache;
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
        const double t = (std::abs(denom) > 1e-12)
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
            if (n_new.norm() > 1e-9) n_new.normalize();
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
            const size_t min_keep = std::min<size_t>(500, std::max<size_t>(20, max_tri / 50));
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
    const double on_plane_tol = 1e-5 * std::max(1.0, y_span);
    std::unordered_set<uint64_t> dir_edges;
    dir_edges.reserve(mesh.triangles_.size() * 3);
    for (const auto& t : mesh.triangles_) {
        dir_edges.insert(MakeDirectedEdgeKey(t.x(), t.y()));
        dir_edges.insert(MakeDirectedEdgeKey(t.y(), t.z()));
        dir_edges.insert(MakeDirectedEdgeKey(t.z(), t.x()));
    }

    std::unordered_map<int, std::vector<int>> plane_adj;
    std::unordered_set<uint64_t> plane_half_edges;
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
    std::unordered_set<uint64_t> used_edges;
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
        if (l.abs_area > 1e-12) {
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
            double max_xa = -1e30, max_xb = -1e30;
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
            double max_x = -1e30;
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
            double best_dist = 1e30;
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
    int fairing_iterations) {
    if (mesh.vertices_.empty() || mesh.triangles_.empty()) {
        return 0;
    }

    const int max_edges = std::max(3, max_boundary_edges);
    const bool has_colors = (mesh.vertex_colors_.size() == mesh.vertices_.size());
    const bool has_normals = (mesh.vertex_normals_.size() == mesh.vertices_.size());

    std::unordered_set<uint64_t> dir_edges;
    dir_edges.reserve(mesh.triangles_.size() * 3);
    for (const auto& t : mesh.triangles_) {
        dir_edges.insert(MakeDirectedEdgeKey(t.x(), t.y()));
        dir_edges.insert(MakeDirectedEdgeKey(t.y(), t.z()));
        dir_edges.insert(MakeDirectedEdgeKey(t.z(), t.x()));
    }

    std::unordered_map<int, std::vector<int>> boundary_adj;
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

    std::unordered_set<uint64_t> visited_edges;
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
        if (newell.norm() > 1e-12) {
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
            double best_score = -1e30;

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
                if (l1 < 1e-12 || l2 < 1e-12) {
                    best_i = i;
                    best_score = 1e20;
                    break;
                }

                // Smaller angle => larger dot product
                const double cos_ang = std::clamp(e1.dot(e2) / (l1 * l2), -1.0, 1.0);
                const Eigen::Vector3d cr = e1.cross(e2);
                const double orient_bonus = (cr.dot(newell) >= 0.0) ? 2.0 : 0.0;
                const bool edge_exists =
                    (dir_edges.find(MakeDirectedEdgeKey(vp, vn)) != dir_edges.end());
                const double manifold_penalty = edge_exists ? -4.0 : 0.0;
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
        if (fairing_iterations > 0 && loop.size() >= 6 && avg_edge > 1e-9 && !patch_tris.empty()) {
            std::unordered_set<int> boundary_set(loop.begin(), loop.end());
            std::vector<int> interior_verts;
            const size_t max_new_verts = std::min<size_t>(loop.size() * 2, 512);

            for (int sub_pass = 0; sub_pass < 2 && interior_verts.size() < max_new_verts; ++sub_pass) {
                // Find longest interior edge in patch_tris
                std::unordered_map<uint64_t, int> split_mid;
                std::vector<Eigen::Vector3i> next_patch;
                next_patch.reserve(patch_tris.size() * 2);
                bool any_split = false;

                for (const auto& pt : patch_tris) {
                    const int tv[3] = {pt.x(), pt.y(), pt.z()};
                    int best_e = -1;
                    double best_len = 1.5 * avg_edge;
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
                            if (n_mid.norm() > 1e-9) n_mid.normalize();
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
                std::unordered_map<int, std::vector<int>> patch_adj;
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

SupportPlaneResult DetectHorizontalSupportPlane(
    const open3d::geometry::TriangleMesh& mesh,
    double max_tilt_deg,
    double inlier_dist_m) {
    SupportPlaneResult result;
    const size_t n_verts = mesh.vertices_.size();
    if (n_verts < 100 || mesh.triangles_.empty()) {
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
    if (y_span < 1e-4) {
        return result;
    }

    const double dist_thresh = std::clamp(
        std::max(inlier_dist_m, 0.015 * y_span),
        0.005, 0.015);
    const double min_ny = std::cos(std::clamp(max_tilt_deg, 1.0, 45.0) * 3.14159265358979323846 / 180.0);
    const double y_cand_max = y_min + 0.55 * y_span;

    std::vector<size_t> cand_indices;
    cand_indices.reserve(n_verts / 2);
    for (size_t i = 0; i < n_verts; ++i) {
        const auto& v = mesh.vertices_[i];
        const auto& n = (*normals_ptr)[i];
        if (!v.allFinite() || !n.allFinite()) continue;
        if (v.y() <= y_cand_max && std::abs(n.y()) >= 0.70) {
            cand_indices.push_back(i);
        }
    }
    if (cand_indices.size() < 30) {
        return result;
    }

    // Subsample deterministically to <= 4000 points for fast RANSAC scoring
    std::vector<Eigen::Vector3d> cands;
    const size_t max_cands = 4000;
    const size_t stride = std::max<size_t>(1, cand_indices.size() / max_cands);
    cands.reserve(std::min(max_cands, cand_indices.size()));
    for (size_t i = 0; i < cand_indices.size(); i += stride) {
        cands.push_back(mesh.vertices_[cand_indices[i]]);
    }
    if (cands.size() < 30) {
        return result;
    }

    // Also subsample all mesh vertices to verify supporting-plane property (>= 60% above/on plane)
    std::vector<Eigen::Vector3d> all_sub;
    const size_t all_stride = std::max<size_t>(1, n_verts / 2000);
    all_sub.reserve(std::min<size_t>(2000, n_verts));
    for (size_t i = 0; i < n_verts; i += all_stride) {
        if (mesh.vertices_[i].allFinite()) {
            all_sub.push_back(mesh.vertices_[i]);
        }
    }

    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, cands.size() - 1);

    size_t best_score = 0;
    Eigen::Vector3d best_n = Eigen::Vector3d::UnitY();
    double best_d = 0.0;

    for (int iter = 0; iter < 250; ++iter) {
        const size_t i0 = dist(rng);
        const size_t i1 = dist(rng);
        const size_t i2 = dist(rng);
        if (i0 == i1 || i1 == i2 || i2 == i0) continue;

        const Eigen::Vector3d& p0 = cands[i0];
        const Eigen::Vector3d& p1 = cands[i1];
        const Eigen::Vector3d& p2 = cands[i2];
        Eigen::Vector3d n = (p1 - p0).cross(p2 - p0);
        const double n_len = n.norm();
        if (n_len < 1e-8) continue;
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

        // Require at least 55% of overall scene vertices to lie on or above this plane
        size_t above_or_on = 0;
        for (const auto& p : all_sub) {
            if (n.dot(p) + d >= -2.5 * dist_thresh) {
                ++above_or_on;
            }
        }
        if (above_or_on * 100 < all_sub.size() * 55) {
            continue;
        }

        best_score = inliers;
        best_n = n;
        best_d = d;
    }

    if (best_score < 20) {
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

    const size_t min_inliers = std::min<size_t>(200, std::max<size_t>(30, n_verts / 20));
    const double ratio = static_cast<double>(inlier_pts.size()) / static_cast<double>(n_verts);
    if (inlier_pts.size() < min_inliers || ratio < 0.08) {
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
        if (v.allFinite() && (best_n.dot(v) + best_d) > 2.5 * dist_thresh) {
            ++above_obj_verts;
        }
    }
    if (above_obj_verts < std::max<size_t>(30, n_verts / 25)) {
        return result;
    }

    result.found = true;
    result.normal = best_n;
    result.d = best_d;
    result.inlier_count = inlier_pts.size();
    result.inlier_ratio = ratio;
    LOGI("DetectHorizontalSupportPlane: found n=(%.3f,%.3f,%.3f) d=%.4f inliers=%zu (%.1f%%)",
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

    const double margin = std::max(0.004, plane_margin_m);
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
            if (fn_len > 1e-12 && std::abs(fn.dot(plane.normal)) / fn_len > 0.85) {
                continue;
            }
        }
        kept_tris.push_back(t);
    }

    if (kept_tris.size() < 32) {
        return 0;
    }

    mesh.triangles_ = std::move(kept_tris);
    mesh.RemoveUnreferencedVertices();

    // Keep all significant 3D object clusters above the table plane
    auto [cids, ccounts, careas] = mesh.ClusterConnectedTriangles();
    if (ccounts.size() > 1) {
        std::vector<double> cluster_max_h(ccounts.size(), -1e9);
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
            if (cluster_max_h[c] > 2.5 * margin) {
                max_tri = std::max(max_tri, ccounts[c]);
            }
        }
        const size_t min_keep = std::min<size_t>(1200, std::max<size_t>(80, max_tri / 20));
        std::vector<size_t> to_remove;
        for (size_t ti = 0; ti < cids.size(); ++ti) {
            const size_t cid = static_cast<size_t>(cids[ti]);
            if (ccounts[cid] < min_keep || cluster_max_h[cid] <= 2.5 * margin) {
                to_remove.push_back(ti);
            }
        }
        if (to_remove.size() < mesh.triangles_.size()) {
            mesh.RemoveTrianglesByIndex(to_remove);
            mesh.RemoveUnreferencedVertices();
        }
    }

    if (mesh.vertices_.size() < 32 || mesh.triangles_.size() < 32) {
        mesh.vertices_ = orig_verts;
        mesh.vertex_colors_ = orig_cols;
        mesh.vertex_normals_ = orig_nrms;
        mesh.triangles_ = orig_tris;
        return 0;
    }

    mesh.ComputeVertexNormals(true);
    const size_t removed = orig_tri_count - mesh.triangles_.size();
    LOGI("RemoveSupportPlaneAndKeepObjects: removed=%zu tris, remaining=(%zu verts, %zu tris)",
         removed, mesh.vertices_.size(), mesh.triangles_.size());
    return removed;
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

    const size_t max_kfs = 24;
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
        if (!p.allFinite() || !n.allFinite() || n.norm() < 1e-6) continue;

        double vote = 0.0;
        double weight_sum = 0.0;
        for (const auto& cam : views) {
            const Eigen::Vector3d pc = cam.R_cw * p + cam.t_cw;
            if (pc.z() <= 0.05) continue;
            const int u = static_cast<int>(std::round(pc.x() * cam.K.fx / pc.z() + cam.K.cx));
            const int v = static_cast<int>(std::round(pc.y() * cam.K.fy / pc.z() + cam.K.cy));
            if (u < 0 || u >= cam.K.width || v < 0 || v >= cam.K.height) continue;
            const float d = cam.depth[v * cam.K.width + u];
            if (d <= 0.05f || std::abs(pc.z() - static_cast<double>(d)) > 0.08 * pc.z()) {
                continue;
            }
            const Eigen::Vector3d dir = (cam.cam_pos - p).normalized();
            const double w = 1.0 / (pc.z() * pc.z());
            vote += w * n.dot(dir);
            weight_sum += w;
        }
        if (weight_sum > 0.0 && vote < -0.25 * weight_sum) {
            n = -n;
            ++flipped;
        }
    }
    return flipped;
}

std::shared_ptr<open3d::geometry::TriangleMesh> BuildVisibilityEnvelopeMesh(
    const open3d::geometry::TriangleMesh& object_mesh,
    const std::vector<MetricKeyframe>& keyframes,
    const SupportPlaneResult* support_plane,
    int max_grid_dim) {
    if (object_mesh.vertices_.empty()) {
        return nullptr;
    }

    Eigen::Vector3d bb_min(1e9, 1e9, 1e9);
    Eigen::Vector3d bb_max(-1e9, -1e9, -1e9);
    for (const auto& v : object_mesh.vertices_) {
        if (!v.allFinite()) continue;
        bb_min = bb_min.cwiseMin(v);
        bb_max = bb_max.cwiseMax(v);
    }
    const Eigen::Vector3d extent = bb_max - bb_min;
    const double max_ext = extent.maxCoeff();
    if (max_ext < 1e-4) {
        return nullptr;
    }

    const double pad = std::clamp(0.06 * max_ext, 0.02, 0.08);
    bb_min -= Eigen::Vector3d::Constant(pad);
    bb_max += Eigen::Vector3d::Constant(pad);
    const Eigen::Vector3d padded_ext = bb_max - bb_min;

    const int clamped_max_dim = std::clamp(max_grid_dim, 20, 80);
    const double h = std::max(0.006, padded_ext.maxCoeff() / static_cast<double>(clamped_max_dim - 2));
    const int nx = std::clamp(static_cast<int>(std::ceil(padded_ext.x() / h)) + 2, 16, clamped_max_dim);
    const int ny = std::clamp(static_cast<int>(std::ceil(padded_ext.y() / h)) + 2, 16, clamped_max_dim);
    const int nz = std::clamp(static_cast<int>(std::ceil(padded_ext.z() / h)) + 2, 16, clamped_max_dim);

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
        const double below_thresh = -1.25 * h;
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
        const size_t max_kfs = 32;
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
        const int min_free_votes = (views.size() <= 4) ? 1 : 2;
        const double clearance = std::max(0.025, 1.5 * h);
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
                        if (pc.z() <= 0.05) continue;
                        const int u = static_cast<int>(std::round(pc.x() * cam.K.fx / pc.z() + cam.K.cx));
                        const int v = static_cast<int>(std::round(pc.y() * cam.K.fy / pc.z() + cam.K.cy));
                        if (u < 0 || u >= cam.K.width || v < 0 || v >= cam.K.height) continue;
                        const float d = cam.depth[v * cam.K.width + u];
                        if (d <= 0.05f) continue;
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
    std::unordered_map<uint64_t, DualAccum> dual_cells;
    auto cell_key = [](int cx, int cy, int cz) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(cx)) << 40) |
               (static_cast<uint64_t>(static_cast<uint32_t>(cy)) << 20) |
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
                    const Eigen::Vector3d crossing = ext0 ? (0.4 * p0 + 0.6 * p1) : (0.6 * p0 + 0.4 * p1);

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
        FillMeshHoles(*env, 100000, /*force_watertight=*/true, /*fairing_iterations=*/1);
    }
    EnsureOutwardWinding(*env);
    env = env->FilterSmoothTaubin(3, 0.5, -0.53);
    EnsureOutwardWinding(*env);
    env->ComputeVertexNormals(true);

    LOGI("BuildVisibilityEnvelopeMesh: grid=%dx%dx%d h=%.4fm views=%zu -> (%zu verts, %zu tris)",
         nx, ny, nz, h, views.size(), env->vertices_.size(), env->triangles_.size());
    return env;
}

std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructScreenedPoisson(
    const open3d::geometry::TriangleMesh& input_mesh,
    const MeshExportOptions& options,
    const open3d::geometry::TriangleMesh* envelope_mesh) {
    if (input_mesh.vertices_.size() < 16 || input_mesh.triangles_.empty()) {
        return nullptr;
    }

    // Ensure valid vertex normals
    open3d::geometry::TriangleMesh prepared = input_mesh;
    if (prepared.vertex_normals_.size() != prepared.vertices_.size()) {
        prepared.ComputeVertexNormals(true);
    }

    const bool has_colors = (prepared.vertex_colors_.size() == prepared.vertices_.size());
    std::vector<Eigen::Vector3d> pts;
    std::vector<Eigen::Vector3d> nrms;
    std::vector<Eigen::Vector3d> cols;
    pts.reserve(prepared.vertices_.size());
    nrms.reserve(prepared.vertices_.size());
    cols.reserve(prepared.vertices_.size());

    for (size_t i = 0; i < prepared.vertices_.size(); ++i) {
        const auto& p = prepared.vertices_[i];
        const auto& n = prepared.vertex_normals_[i];
        if (!p.allFinite() || !n.allFinite()) continue;
        const double n_len = n.norm();
        if (n_len <= 1e-6) continue;
        pts.push_back(p);
        nrms.push_back(n / n_len);
        if (has_colors) {
            const auto& c = prepared.vertex_colors_[i];
            cols.emplace_back(
                std::clamp(c.x(), 0.0, 1.0),
                std::clamp(c.y(), 0.0, 1.0),
                std::clamp(c.z(), 0.0, 1.0));
        } else {
            cols.emplace_back(0.7, 0.7, 0.7);
        }
    }

    if (pts.size() < 16) {
        return nullptr;
    }

    std::lock_guard<std::mutex> poisson_lock(GetPoissonReconMutex());

    const unsigned int hw_threads = std::thread::hardware_concurrency();
    const unsigned int num_threads = std::max(1u, std::min(4u, hw_threads == 0 ? 2u : hw_threads));
    PoissonRecon::ThreadPool::SetNumThreads(num_threads);
    if (num_threads > 1) {
        PoissonRecon::ThreadPool::ParallelizationType = PoissonRecon::ThreadPool::ASYNC;
    } else {
        PoissonRecon::ThreadPool::ParallelizationType = PoissonRecon::ThreadPool::NONE;
    }

    auto out_mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    const auto t_poisson_start = std::chrono::steady_clock::now();
    LOGI("ReconstructScreenedPoisson start: pts=%zu, depth=%d, threads=%u, boundary=%s",
         pts.size(), options.poisson_depth, num_threads,
         options.poisson_dirichlet_boundary ? "dirichlet" : "neumann");
    try {
        using namespace PoissonRecon;
        constexpr unsigned int kDim = 3;
        constexpr unsigned int kDegree = Reconstructor::Poisson::DefaultFEMDegree;
        using ColorAux = Point<float, 3>;

        const bool use_envelope =
            (envelope_mesh != nullptr &&
             envelope_mesh->vertices_.size() >= 8 &&
             envelope_mesh->triangles_.size() >= 8);

        Reconstructor::Poisson::SolutionParameters<float> s_params;
        s_params.depth = static_cast<unsigned int>(std::clamp(options.poisson_depth, 5, 11));
        s_params.fullDepth = std::min<unsigned int>(5u, s_params.depth);
        s_params.pointWeight = std::max(0.0f, options.poisson_point_weight);
        s_params.samplesPerNode = std::max(1.0f, options.poisson_samples_per_node);
        s_params.scale = std::max(use_envelope ? 1.15f : 1.01f, options.poisson_scale);
        if (use_envelope) {
            s_params.dirichletErode = true;
            s_params.envelopeDepth = std::min<unsigned int>(6u, s_params.depth);
        }
        s_params.verbose = false;

        Reconstructor::Poisson::EnvelopeMesh<float, kDim> pr_env;
        if (use_envelope) {
            pr_env.vertices.reserve(envelope_mesh->vertices_.size());
            for (const auto& v : envelope_mesh->vertices_) {
                pr_env.vertices.emplace_back(
                    static_cast<float>(v.x()),
                    static_cast<float>(v.y()),
                    static_cast<float>(v.z()));
            }
            pr_env.simplices.reserve(envelope_mesh->triangles_.size());
            for (const auto& t : envelope_mesh->triangles_) {
                SimplexIndex<kDim - 1, node_index_type> s;
                s[0] = static_cast<node_index_type>(t.x());
                s[1] = static_cast<node_index_type>(t.y());
                s[2] = static_cast<node_index_type>(t.z());
                pr_env.simplices.push_back(s);
            }
        }

        Reconstructor::LevelSetExtractionParameters me_params;
        me_params.linearFit = false;
        me_params.outputGradients = false;
        me_params.forceManifold = true;
        me_params.polygonMesh = false;
        me_params.gridCoordinates = false;
        me_params.outputDensity = false;
        me_params.verbose = false;

        auto solve_with_boundary = [&](auto btype_tag, const Reconstructor::Poisson::EnvelopeMesh<float, kDim>* env_ptr) -> bool {
            constexpr BoundaryType kBType = decltype(btype_tag)::value;
            using FEMSigPack = IsotropicUIntPack<kDim, FEMDegreeAndBType<kDegree, kBType>::Signature>;
            MemoryOrientedSampleStream sample_stream(pts, nrms, cols);
            const auto t_solve_start = std::chrono::steady_clock::now();
            auto* raw_implicit = Reconstructor::Poisson::Solver<float, kDim, FEMSigPack, ColorAux>::Solve(
                sample_stream,
                s_params,
                ColorAux(0.0f, 0.0f, 0.0f),
                env_ptr);
            std::unique_ptr<std::remove_pointer_t<decltype(raw_implicit)>> implicit(raw_implicit);
            const double solve_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_solve_start).count();
            if (!implicit) {
                LOGW("ReconstructScreenedPoisson: Solver returned nullptr (%.1fms)", solve_ms);
                return false;
            }
            const auto t_lvl_start = std::chrono::steady_clock::now();
            // Extract level set single-threaded to avoid OpenMP terminate/async static-futures races
            PoissonRecon::ThreadPool::ParallelizationType = PoissonRecon::ThreadPool::NONE;
            auto extract_once = [&](bool force_manifold) {
                out_mesh->vertices_.clear();
                out_mesh->vertex_colors_.clear();
                out_mesh->triangles_.clear();
                me_params.forceManifold = force_manifold;
                MemoryLevelSetVertexStream vertex_stream(out_mesh->vertices_, out_mesh->vertex_colors_);
                MemoryFaceStream face_stream(out_mesh->triangles_);
                implicit->extractLevelSet(vertex_stream, face_stream, me_params);
            };
            try {
                extract_once(true);
            } catch (const std::exception& e) {
                LOGW("ReconstructScreenedPoisson extractLevelSet(forceManifold=1) failed: %s; retrying with forceManifold=0",
                     e.what());
                extract_once(false);
            }
            const double lvl_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lvl_start).count();
            LOGI("ReconstructScreenedPoisson solved: solve=%.1fms, extract=%.1fms, raw=(%zu verts, %zu tris)",
                 solve_ms, lvl_ms, out_mesh->vertices_.size(), out_mesh->triangles_.size());
            return true;
        };

        const Reconstructor::Poisson::EnvelopeMesh<float, kDim>* env_ptr =
            use_envelope ? &pr_env : nullptr;
        bool ok = false;
        try {
            ok = options.poisson_dirichlet_boundary
                ? solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_DIRICHLET>{}, env_ptr)
                : solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_NEUMANN>{}, env_ptr);
        } catch (const std::exception& e) {
            if (env_ptr != nullptr) {
                LOGW("ReconstructScreenedPoisson with EnvelopeMesh failed (%s); retrying without envelope", e.what());
                ok = options.poisson_dirichlet_boundary
                    ? solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_DIRICHLET>{}, nullptr)
                    : solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_NEUMANN>{}, nullptr);
            } else {
                throw;
            }
        }
        if (!ok && env_ptr != nullptr) {
            LOGW("ReconstructScreenedPoisson with EnvelopeMesh returned empty; retrying without envelope");
            ok = options.poisson_dirichlet_boundary
                ? solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_DIRICHLET>{}, nullptr)
                : solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_NEUMANN>{}, nullptr);
        }
        if (!ok) {
            return nullptr;
        }
    } catch (const std::exception& e) {
        LOGE("ReconstructScreenedPoisson exception: %s", e.what());
        return nullptr;
    } catch (...) {
        LOGE("ReconstructScreenedPoisson unknown exception");
        return nullptr;
    }

    if (out_mesh->vertices_.empty() || out_mesh->triangles_.empty()) {
        LOGW("ReconstructScreenedPoisson produced empty mesh");
        return nullptr;
    }

    out_mesh->RemoveDuplicatedVertices();
    out_mesh->RemoveDegenerateTriangles();
    out_mesh->RemoveUnreferencedVertices();
    RepairNonManifoldEdges(*out_mesh);
    if (InspectMeshTopology(*out_mesh).boundary_edge_count > 0) {
        FillMeshHoles(*out_mesh, 100000, /*force_watertight=*/true, /*fairing_iterations=*/2);
    }
    EnsureOutwardWinding(*out_mesh);
    out_mesh->ComputeVertexNormals(true);
    LOGI("ReconstructScreenedPoisson done in %.1fms: (%zu verts, %zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_poisson_start).count(),
         out_mesh->vertices_.size(), out_mesh->triangles_.size());
    return out_mesh;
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

    const auto t_start = std::chrono::steady_clock::now();

    // Stage 1 — Gravity-aligned horizontal tabletop plane detection & removal
    raw_mesh->ComputeVertexNormals(true);
    SupportPlaneResult plane;
    if (options.auto_remove_tabletop) {
        plane = DetectHorizontalSupportPlane(*raw_mesh);
        if (plane.found) {
            RemoveSupportPlaneAndKeepObjects(*raw_mesh, plane);
        }
    }

    // Stage 2 — Camera-consistent normals & coarse free-space visibility envelope
    if (keyframes != nullptr && !keyframes->empty()) {
        OrientNormalsTowardCameras(*raw_mesh, *keyframes);
    }

    std::shared_ptr<open3d::geometry::TriangleMesh> built_env;
    const open3d::geometry::TriangleMesh* env_ptr = cached_envelope;
    if (env_ptr == nullptr) {
        static const std::vector<MetricKeyframe> kEmptyKfs;
        const std::vector<MetricKeyframe>& kf_ref =
            (keyframes != nullptr) ? *keyframes : kEmptyKfs;
        built_env = BuildVisibilityEnvelopeMesh(
            *raw_mesh, kf_ref, plane.found ? &plane : nullptr, /*max_grid_dim=*/64);
        if (built_env) {
            env_ptr = built_env.get();
            if (out_built_envelope != nullptr) {
                *out_built_envelope = built_env;
            }
        }
    }

    // Stage 3 — Visibility-constrained Screened Poisson reconstruction
    double input_y_min = std::numeric_limits<double>::max();
    double input_y_max = std::numeric_limits<double>::lowest();
    for (const auto& v : raw_mesh->vertices_) {
        input_y_min = std::min(input_y_min, v.y());
        input_y_max = std::max(input_y_max, v.y());
    }
    const double cut_ratio = std::clamp(static_cast<double>(options.plane_cut_height_ratio), 0.0, 0.80);
    const double input_y_cut = input_y_min + cut_ratio * (input_y_max - input_y_min);

    auto mesh = ReconstructScreenedPoisson(*raw_mesh, options, env_ptr);
    if (!mesh || mesh->vertices_.empty() || mesh->triangles_.empty()) {
        LOGW("ReconstructTabletopSolid: Poisson failed; falling back to PlaneCutCapFill");
        mesh = raw_mesh;
    }

    // Stage 4 — Precision flat-base plane cut & cap on the fitted tabletop plane
    RepairNonManifoldEdges(*mesh);
    if (plane.found) {
        const Eigen::Matrix3d R_align =
            Eigen::Quaterniond::FromTwoVectors(plane.normal, Eigen::Vector3d::UnitY()).toRotationMatrix();
        const Eigen::Matrix3d R_inv = R_align.transpose();
        const Eigen::Vector3d p_on_plane = -plane.d * plane.normal;
        const double y_table_rot = (R_align * p_on_plane).y();

        double y_max_rot = -1e9;
        for (auto& v : mesh->vertices_) {
            v = R_align * v;
            y_max_rot = std::max(y_max_rot, v.y());
        }
        for (auto& n : mesh->vertex_normals_) {
            n = R_align * n;
        }
        const double obj_height = std::max(0.01, y_max_rot - y_table_rot);
        const double trim_offset = (cut_ratio > 1e-6)
            ? std::max(0.0015, cut_ratio * obj_height)
            : 0.0005;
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

    // Stage 5 — Debris cleanup, watertight guarantee & manifold-safe quadric decimation
    {
        auto [cids, ccounts, careas] = mesh->ClusterConnectedTriangles();
        if (ccounts.size() > 1) {
            const size_t max_tri = *std::max_element(ccounts.begin(), ccounts.end());
            const size_t min_keep = std::min<size_t>(500, std::max<size_t>(20, max_tri / 50));
            std::vector<size_t> to_remove;
            for (size_t i = 0; i < cids.size(); ++i) {
                if (ccounts[static_cast<size_t>(cids[i])] < min_keep) {
                    to_remove.push_back(i);
                }
            }
            if (!to_remove.empty() && to_remove.size() < mesh->triangles_.size()) {
                mesh->RemoveTrianglesByIndex(to_remove);
                mesh->RemoveUnreferencedVertices();
            }
        }
    }

    RepairNonManifoldEdges(*mesh);
    for (int pass = 0; pass < 2; ++pass) {
        if (InspectMeshTopology(*mesh).boundary_edge_count == 0) {
            break;
        }
        FillMeshHoles(*mesh, 100000, /*force_watertight=*/true, pass == 0 ? options.hole_fairing_iterations : 2);
        RepairNonManifoldEdges(*mesh);
    }

    if (max_triangles > 0 && mesh->triangles_.size() > max_triangles) {
        mesh = mesh->SimplifyQuadricDecimation(static_cast<int>(max_triangles));
    }

    RepairNonManifoldEdges(*mesh);
    if (InspectMeshTopology(*mesh).boundary_edge_count > 0) {
        FillMeshHoles(*mesh, 100000, /*force_watertight=*/true, /*fairing_iterations=*/1);
        RepairNonManifoldEdges(*mesh);
    }
    EnsureOutwardWinding(*mesh);
    mesh->ComputeVertexNormals(true);

    LOGI("ReconstructTabletopSolid done in %.1fms: (%zu verts, %zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(),
         mesh->vertices_.size(), mesh->triangles_.size());
    return mesh;
}

namespace {

// Exact Ericson Voronoi-region closest point on triangle (a, b, c) with barycentric weights.
inline Eigen::Vector3f ClosestPointOnTriangle(
    const Eigen::Vector3f& p,
    const Eigen::Vector3f& a,
    const Eigen::Vector3f& b,
    const Eigen::Vector3f& c,
    float& u,
    float& v,
    float& w) noexcept {
    const Eigen::Vector3f ab = b - a;
    const Eigen::Vector3f ac = c - a;
    const Eigen::Vector3f ap = p - a;
    const float d1 = ab.dot(ap);
    const float d2 = ac.dot(ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        u = 1.0f; v = 0.0f; w = 0.0f;
        return a;
    }

    const Eigen::Vector3f bp = p - b;
    const float d3 = ab.dot(bp);
    const float d4 = ac.dot(bp);
    if (d3 >= 0.0f && d4 <= d3) {
        u = 0.0f; v = 1.0f; w = 0.0f;
        return b;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float denom = d1 - d3;
        v = (denom > 1e-12f) ? (d1 / denom) : 0.0f;
        u = 1.0f - v; w = 0.0f;
        return a + v * ab;
    }

    const Eigen::Vector3f cp = p - c;
    const float d5 = ab.dot(cp);
    const float d6 = ac.dot(cp);
    if (d6 >= 0.0f && d5 <= d6) {
        u = 0.0f; v = 0.0f; w = 1.0f;
        return c;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float denom = d2 - d6;
        w = (denom > 1e-12f) ? (d2 / denom) : 0.0f;
        u = 1.0f - w; v = 0.0f;
        return a + w * ac;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float denom = (d4 - d3) + (d5 - d6);
        w = (denom > 1e-12f) ? ((d4 - d3) / denom) : 0.0f;
        u = 0.0f; v = 1.0f - w;
        return b + w * (c - b);
    }

    const float denom = va + vb + vc;
    const float inv_denom = (denom > 1e-12f) ? (1.0f / denom) : 0.0f;
    v = vb * inv_denom;
    w = vc * inv_denom;
    u = 1.0f - v - w;
    return a + ab * v + ac * w;
}

struct GridEdgeKey {
    int32_t x0, y0, z0;
    int32_t x1, y1, z1;
    bool operator==(const GridEdgeKey& o) const noexcept {
        return x0 == o.x0 && y0 == o.y0 && z0 == o.z0 &&
               x1 == o.x1 && y1 == o.y1 && z1 == o.z1;
    }
};

struct GridEdgeKeyHash {
    size_t operator()(const GridEdgeKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x0)) * 73856093ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y0)) * 19349663ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z0)) * 83492791ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.x1)) * 2654435761ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y1)) * 1597334677ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z1)) * 3812015801ULL;
        return static_cast<size_t>(h);
    }
};

inline GridEdgeKey MakeCanonicalGridEdgeKey(
    int32_t ax, int32_t ay, int32_t az,
    int32_t bx, int32_t by, int32_t bz) noexcept {
    const bool swap = (ax > bx) ||
                      (ax == bx && ay > by) ||
                      (ax == bx && ay == by && az > bz);
    if (swap) {
        return {bx, by, bz, ax, ay, az};
    }
    return {ax, ay, az, bx, by, bz};
}

// Consistent Kuhn 6-tetrahedra decomposition sharing diagonal (0,0,0) -> (1,1,1).
// All 6 tetrahedra have positive orientation det(v1-v0, v2-v0, v3-v0) == +1.
constexpr int kKuhnTets[6][4] = {
    {0, 1, 3, 7},
    {0, 3, 2, 7},
    {0, 2, 6, 7},
    {0, 6, 4, 7},
    {0, 4, 5, 7},
    {0, 5, 1, 7}
};

constexpr int kCubeCornerOffsets[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}
};

struct MtCorner {
    int32_t gx, gy, gz;
    Eigen::Vector3d pos;
    float phi;
    Eigen::Vector3d color;
    bool has_color;
    bool is_cutaway;
};

template <typename EmitVertFn>
inline void EmitKuhnCube(
    const MtCorner corners[8],
    EmitVertFn&& get_or_create_edge_vert,
    std::vector<Eigen::Vector3i>& out_tris) {
    for (int t = 0; t < 6; ++t) {
        const int* tet = kKuhnTets[t];
        int in_idx[4];
        int out_idx[4];
        int n_in = 0;
        int n_out = 0;
        for (int k = 0; k < 4; ++k) {
            if (corners[tet[k]].phi < 0.0f) {
                in_idx[n_in++] = tet[k];
            } else {
                out_idx[n_out++] = tet[k];
            }
        }
        if (n_in == 0 || n_in == 4) {
            continue;
        }

        auto emit_oriented_tri = [&](int v0, int v1, int v2,
                                     const Eigen::Vector3d& p0,
                                     const Eigen::Vector3d& p1,
                                     const Eigen::Vector3d& p2,
                                     const Eigen::Vector3d& outward_dir) {
            if (v0 == v1 || v1 == v2 || v2 == v0) return;
            const Eigen::Vector3d n = (p1 - p0).cross(p2 - p0);
            if (n.dot(outward_dir) >= 0.0) {
                out_tris.emplace_back(v0, v1, v2);
            } else {
                out_tris.emplace_back(v0, v2, v1);
            }
        };

        if (n_in == 1) {
            const MtCorner& ci = corners[in_idx[0]];
            const MtCorner& co0 = corners[out_idx[0]];
            const MtCorner& co1 = corners[out_idx[1]];
            const MtCorner& co2 = corners[out_idx[2]];
            Eigen::Vector3d p0, p1, p2;
            const int v0 = get_or_create_edge_vert(ci, co0, p0);
            const int v1 = get_or_create_edge_vert(ci, co1, p1);
            const int v2 = get_or_create_edge_vert(ci, co2, p2);
            const Eigen::Vector3d outward = (co0.pos + co1.pos + co2.pos) / 3.0 - ci.pos;
            emit_oriented_tri(v0, v1, v2, p0, p1, p2, outward);
        } else if (n_in == 3) {
            const MtCorner& co = corners[out_idx[0]];
            const MtCorner& ci0 = corners[in_idx[0]];
            const MtCorner& ci1 = corners[in_idx[1]];
            const MtCorner& ci2 = corners[in_idx[2]];
            Eigen::Vector3d p0, p1, p2;
            const int v0 = get_or_create_edge_vert(ci0, co, p0);
            const int v1 = get_or_create_edge_vert(ci1, co, p1);
            const int v2 = get_or_create_edge_vert(ci2, co, p2);
            const Eigen::Vector3d outward = co.pos - (ci0.pos + ci1.pos + ci2.pos) / 3.0;
            emit_oriented_tri(v0, v1, v2, p0, p1, p2, outward);
        } else {
            // n_in == 2, n_out == 2 -> quad (v00, v01, v11, v10)
            const MtCorner& ci0 = corners[in_idx[0]];
            const MtCorner& ci1 = corners[in_idx[1]];
            const MtCorner& co0 = corners[out_idx[0]];
            const MtCorner& co1 = corners[out_idx[1]];
            Eigen::Vector3d p00, p01, p10, p11;
            const int v00 = get_or_create_edge_vert(ci0, co0, p00);
            const int v01 = get_or_create_edge_vert(ci0, co1, p01);
            const int v10 = get_or_create_edge_vert(ci1, co0, p10);
            const int v11 = get_or_create_edge_vert(ci1, co1, p11);
            const Eigen::Vector3d outward = 0.5 * (co0.pos + co1.pos) - 0.5 * (ci0.pos + ci1.pos);
            emit_oriented_tri(v00, v01, v11, p00, p01, p11, outward);
            emit_oriented_tri(v00, v11, v10, p00, p11, p10, outward);
        }
    }
}

void ApplyMaskedTaubinSmoothing(
    open3d::geometry::TriangleMesh& mesh,
    const std::vector<bool>& locked,
    int iterations,
    double lambda = 0.5,
    double mu = -0.53) {
    const size_t n_verts = mesh.vertices_.size();
    if (n_verts == 0 || mesh.triangles_.empty() || iterations <= 0) return;

    std::vector<std::vector<int>> adj(n_verts);
    for (const auto& t : mesh.triangles_) {
        const int idx[3] = {t.x(), t.y(), t.z()};
        for (int e = 0; e < 3; ++e) {
            const int u = idx[e];
            const int v = idx[(e + 1) % 3];
            if (u != v) {
                adj[static_cast<size_t>(u)].push_back(v);
                adj[static_cast<size_t>(v)].push_back(u);
            }
        }
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    auto step = [&](double factor) {
        std::vector<Eigen::Vector3d> next_v = mesh.vertices_;
        for (size_t i = 0; i < n_verts; ++i) {
            if (i < locked.size() && locked[i]) continue;
            if (adj[i].empty()) continue;
            Eigen::Vector3d avg = Eigen::Vector3d::Zero();
            for (int nb : adj[i]) {
                avg += mesh.vertices_[static_cast<size_t>(nb)];
            }
            avg /= static_cast<double>(adj[i].size());
            next_v[i] = mesh.vertices_[i] + factor * (avg - mesh.vertices_[i]);
        }
        mesh.vertices_ = std::move(next_v);
    };

    for (int it = 0; it < iterations; ++it) {
        step(lambda);
        step(mu);
    }
}

inline int FloorDiv(int a, int b) noexcept {
    int d = a / b;
    int r = a % b;
    if (r != 0 && ((a < 0) ^ (b < 0))) --d;
    return d;
}

}  // namespace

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
        LOGW("ReconstructSolidifiedShell: empty mesh");
        return raw_mesh;
    }

    out_mesh->RemoveDuplicatedVertices();
    out_mesh->RemoveDegenerateTriangles();
    out_mesh->RemoveUnreferencedVertices();
    out_mesh = out_mesh->FilterSmoothTaubin(3, 0.5, -0.53);
    RepairNonManifoldEdges(*out_mesh);
    if (InspectMeshTopology(*out_mesh).boundary_edge_count > 0) {
        FillMeshHoles(*out_mesh, 100000, /*force_watertight=*/true, /*fairing_iterations=*/1);
        RepairNonManifoldEdges(*out_mesh);
    }
    if (max_triangles > 0 && out_mesh->triangles_.size() > max_triangles) {
        out_mesh = out_mesh->SimplifyQuadricDecimation(static_cast<int>(max_triangles));
    }
    EnsureOutwardWinding(*out_mesh);
    out_mesh->ComputeVertexNormals(true);

    LOGI("ReconstructSolidifiedShell done in %.1fms: h=%.4fm t=%.1fmm close=%.1fmm blks=%zu -> (%zu verts, %zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(),
         h, options.shell_thickness_mm, options.shell_closing_radius_mm,
         blocks.size(), out_mesh->vertices_.size(), out_mesh->triangles_.size());
    return out_mesh;
}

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

    Eigen::Vector3d mesh_min(1e9, 1e9, 1e9);
    Eigen::Vector3d mesh_max(-1e9, -1e9, -1e9);
    for (const auto& v : raw_mesh->vertices_) {
        if (!v.allFinite()) continue;
        mesh_min = mesh_min.cwiseMin(v);
        mesh_max = mesh_max.cwiseMax(v);
    }
    const double pad_m = std::clamp(static_cast<double>(options.cutaway_padding_mm), 0.0, 80.0) * 0.001;
    Eigen::Vector3d cut_min = mesh_min - Eigen::Vector3d::Constant(pad_m);
    Eigen::Vector3d cut_max = mesh_max + Eigen::Vector3d::Constant(pad_m);

    if (roi_enabled && roi_box != nullptr && !roi_box->isEmpty()) {
        const Eigen::Vector3d rmin = roi_box->min().cast<double>();
        const Eigen::Vector3d rmax = roi_box->max().cast<double>();
        for (int a = 0; a < 3; ++a) {
            cut_min[a] = std::min(std::max(cut_min[a], rmin[a]), mesh_min[a] - 0.004);
            cut_max[a] = std::max(std::min(cut_max[a], rmax[a]), mesh_max[a] + 0.004);
        }
    }

    const Eigen::Vector3d cut_ext = cut_max - cut_min;
    const double vol = std::max(1e-6, cut_ext.x() * cut_ext.y() * cut_ext.z());
    double h = std::clamp(std::cbrt(vol / 3500000.0), 0.005, 0.018);
    const double max_ext = cut_ext.maxCoeff();
    if (max_ext / h > 220.0) {
        h = max_ext / 220.0;
    }

    // 2-voxel exterior air padding on all 6 sides: cut_box spans [2 .. n-3]
    const int nx = std::max(8, static_cast<int>(std::ceil(cut_ext.x() / h)) + 4);
    const int ny = std::max(8, static_cast<int>(std::ceil(cut_ext.y() / h)) + 4);
    const int nz = std::max(8, static_cast<int>(std::ceil(cut_ext.z() / h)) + 4);
    const Eigen::Vector3d origin = cut_min - Eigen::Vector3d::Constant(2.0 * h);
    const size_t total = static_cast<size_t>(nx) * ny * nz;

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
    std::vector<uint8_t> rgb(total * 3u, 184);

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
        if (fn_len < 1e-10f) continue;
        fn /= fn_len;
        // Align face normal with averaged vertex normal (already camera-oriented)
        if (raw_mesh->vertex_normals_.size() == raw_mesh->vertices_.size()) {
            const Eigen::Vector3f vn_avg = (raw_mesh->vertex_normals_[static_cast<size_t>(tri.x())] +
                                            raw_mesh->vertex_normals_[static_cast<size_t>(tri.y())] +
                                            raw_mesh->vertex_normals_[static_cast<size_t>(tri.z())]).cast<float>();
            if (fn.dot(vn_avg) < 0.0f) fn = -fn;
        }

        const Eigen::Vector3f ca = mesh_has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.x())].cast<float>() : Eigen::Vector3f(0.7f, 0.7f, 0.7f);
        const Eigen::Vector3f cb = mesh_has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.y())].cast<float>() : Eigen::Vector3f(0.7f, 0.7f, 0.7f);
        const Eigen::Vector3f cc = mesh_has_colors ? raw_mesh->vertex_colors_[static_cast<size_t>(tri.z())].cast<float>() : Eigen::Vector3f(0.7f, 0.7f, 0.7f);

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
                        if (d <= static_cast<float>(0.95 * h)) {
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
        const size_t max_kfs = 32;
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
        const int min_free_votes = (views.size() <= 4) ? 1 : 2;
        const double clearance = std::max(0.025, 2.0 * h);
        const double occ_pad = 1.5 * h;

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
                        if (pc.z() <= 0.05) continue;
                        const int u = static_cast<int>(std::round(pc.x() * cam.K.fx / pc.z() + cam.K.cx));
                        const int v = static_cast<int>(std::round(pc.y() * cam.K.fy / pc.z() + cam.K.cy));
                        if (u < 0 || u >= cam.K.width || v < 0 || v >= cam.K.height) continue;
                        const float d = cam.depth[v * cam.K.width + u];
                        if (d <= 0.05f) continue;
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
            const int rx_n = 16;
            const int ry_n = 12;
            for (int ry = 0; ry < ry_n; ++ry) {
                const int v = (ry * (cam.K.height - 1)) / std::max(1, ry_n - 1);
                for (int rx = 0; rx < rx_n; ++rx) {
                    const int u = (rx * (cam.K.width - 1)) / std::max(1, rx_n - 1);
                    const float d = cam.depth[v * cam.K.width + u];
                    if (d <= 0.05f) continue;
                    const Eigen::Vector3d dir_c(
                        (u - cam.K.cx) / cam.K.fx,
                        (v - cam.K.cy) / cam.K.fy,
                        1.0);
                    const double z_scale = 1.0;
                    const Eigen::Vector3d dir_w = cam.R_wc * (dir_c * z_scale);
                    double tmin_r = 0.05;
                    double tmax_r = static_cast<double>(d) - clearance;
                    if (tmax_r <= tmin_r) continue;
                    bool hit = true;
                    for (int a = 0; a < 3; ++a) {
                        if (std::abs(dir_w[a]) < 1e-9) {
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
            const size_t min_keep = std::max<size_t>(64, max_comp / 50);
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
                    ? std::clamp(surf_dist[id], static_cast<float>(0.05 * h), static_cast<float>(h))
                    : static_cast<float>(h);
                phi_grid[id] = (state[id] == kExterior) ? mag : -mag;
            }
        }
    }
    {
        std::vector<float> phi_tmp(total, static_cast<float>(h));
        for (int pass = 0; pass < 2; ++pass) {
            // X pass
            for (int z = 2; z < nz - 2; ++z) {
                for (int y = 2; y < ny - 2; ++y) {
                    for (int x = 2; x < nx - 2; ++x) {
                        const size_t id = gidx(x, y, z);
                        phi_tmp[id] = 0.25f * phi_grid[id - 1] + 0.50f * phi_grid[id] + 0.25f * phi_grid[id + 1];
                    }
                }
            }
            // Y pass
            const size_t sy = static_cast<size_t>(nx);
            for (int z = 2; z < nz - 2; ++z) {
                for (int y = 2; y < ny - 2; ++y) {
                    for (int x = 2; x < nx - 2; ++x) {
                        const size_t id = gidx(x, y, z);
                        phi_grid[id] = 0.25f * phi_tmp[id - sy] + 0.50f * phi_tmp[id] + 0.25f * phi_tmp[id + sy];
                    }
                }
            }
            // Z pass
            const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
            for (int z = 2; z < nz - 2; ++z) {
                for (int y = 2; y < ny - 2; ++y) {
                    for (int x = 2; x < nx - 2; ++x) {
                        const size_t id = gidx(x, y, z);
                        phi_tmp[id] = 0.25f * phi_grid[id - sz] + 0.50f * phi_grid[id] + 0.25f * phi_grid[id + sz];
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
    const Eigen::Vector3d kCutawayGray(0.72, 0.72, 0.72);
    auto out_mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    std::vector<bool> locked_verts;
    std::unordered_map<GridEdgeKey, int, GridEdgeKeyHash> edge_verts;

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
        const double mu = (std::abs(denom) > 1e-8f)
                              ? std::clamp(static_cast<double>(-a.phi / denom), 1e-3, 1.0 - 1e-3)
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
        LOGW("ReconstructCutawaySolid: empty mesh");
        return raw_mesh;
    }

    ApplyMaskedTaubinSmoothing(*out_mesh, locked_verts, 5, 0.5, -0.53);
    out_mesh->RemoveDuplicatedVertices();
    out_mesh->RemoveDegenerateTriangles();
    out_mesh->RemoveUnreferencedVertices();
    RepairNonManifoldEdges(*out_mesh);
    if (InspectMeshTopology(*out_mesh).boundary_edge_count > 0) {
        FillMeshHoles(*out_mesh, 100000, /*force_watertight=*/true, /*fairing_iterations=*/1);
        RepairNonManifoldEdges(*out_mesh);
    }
    if (max_triangles > 0 && out_mesh->triangles_.size() > max_triangles) {
        out_mesh = out_mesh->SimplifyQuadricDecimation(static_cast<int>(max_triangles));
    }
    EnsureOutwardWinding(*out_mesh);
    out_mesh->ComputeVertexNormals(true);

    LOGI("ReconstructCutawaySolid done in %.1fms: grid=%dx%dx%d h=%.4fm views=%zu -> (%zu verts, %zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(),
         nx, ny, nz, h, views.size(), out_mesh->vertices_.size(), out_mesh->triangles_.size());
    return out_mesh;
}

bool SaveCameraVisibilitySidecar(
    const std::string& path,
    const std::vector<MetricKeyframe>& keyframes,
    bool roi_enabled,
    const Eigen::AlignedBox3f& roi_box) {
    if (path.empty() || keyframes.empty()) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        return false;
    }

    const size_t max_kfs = 32;
    const size_t stride = std::max<size_t>(1, keyframes.size() / max_kfs);
    std::vector<const MetricKeyframe*> selected;
    selected.reserve(max_kfs);
    for (size_t i = 0; i < keyframes.size() && selected.size() < max_kfs; i += stride) {
        const auto& kf = keyframes[i];
        if (!kf.metric_depth_m.empty() && kf.depth_intrinsics.width > 0 && kf.depth_intrinsics.height > 0) {
            selected.push_back(&kf);
        }
    }
    if (selected.empty()) {
        return false;
    }

    const char magic[4] = {'P', 'S', 'C', 'M'};
    const uint32_t version = 1;
    const uint32_t roi_flag = (roi_enabled && !roi_box.isEmpty()) ? 1u : 0u;
    const Eigen::Vector3f rmin = roi_flag ? roi_box.min() : Eigen::Vector3f::Zero();
    const Eigen::Vector3f rmax = roi_flag ? roi_box.max() : Eigen::Vector3f::Zero();
    const uint32_t num_kfs = static_cast<uint32_t>(selected.size());

    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&version), sizeof(version));
    ofs.write(reinterpret_cast<const char*>(&roi_flag), sizeof(roi_flag));
    ofs.write(reinterpret_cast<const char*>(rmin.data()), 3 * sizeof(float));
    ofs.write(reinterpret_cast<const char*>(rmax.data()), 3 * sizeof(float));
    ofs.write(reinterpret_cast<const char*>(&num_kfs), sizeof(num_kfs));

    for (const MetricKeyframe* kf : selected) {
        const int src_w = kf->depth_intrinsics.width;
        const int src_h = kf->depth_intrinsics.height;
        const int max_dim = std::max(src_w, src_h);
        const float scale = (max_dim > 96) ? (96.0f / static_cast<float>(max_dim)) : 1.0f;
        const int dst_w = std::max(1, static_cast<int>(std::lround(src_w * scale)));
        const int dst_h = std::max(1, static_cast<int>(std::lround(src_h * scale)));
        const Intrinsics dst_K = kf->depth_intrinsics.ScaleTo(dst_w, dst_h);

        ofs.write(reinterpret_cast<const char*>(kf->T_wc.data()), 16 * sizeof(float));
        const float k_arr[4] = {dst_K.fx, dst_K.fy, dst_K.cx, dst_K.cy};
        ofs.write(reinterpret_cast<const char*>(k_arr), 4 * sizeof(float));
        const int32_t wh[2] = {dst_w, dst_h};
        ofs.write(reinterpret_cast<const char*>(wh), 2 * sizeof(int32_t));

        std::vector<uint16_t> depth_mm(static_cast<size_t>(dst_w) * dst_h, 0);
        for (int dy = 0; dy < dst_h; ++dy) {
            const int sy = std::min(src_h - 1, (dy * src_h) / dst_h);
            for (int dx = 0; dx < dst_w; ++dx) {
                const int sx = std::min(src_w - 1, (dx * src_w) / dst_w);
                const float d = kf->metric_depth_m[static_cast<size_t>(sy * src_w + sx)];
                if (std::isfinite(d) && d > 0.05f && d < 65.0f) {
                    depth_mm[static_cast<size_t>(dy * dst_w + dx)] =
                        static_cast<uint16_t>(std::lround(d * 1000.0f));
                }
            }
        }
        ofs.write(reinterpret_cast<const char*>(depth_mm.data()),
                  static_cast<std::streamsize>(depth_mm.size() * sizeof(uint16_t)));
    }
    return ofs.good();
}

bool LoadCameraVisibilitySidecar(
    const std::string& path,
    std::vector<MetricKeyframe>& out_keyframes,
    bool& out_roi_enabled,
    Eigen::AlignedBox3f& out_roi_box) {
    out_keyframes.clear();
    out_roi_enabled = false;
    out_roi_box.setEmpty();
    if (path.empty()) return false;

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;

    char magic[4] = {};
    uint32_t version = 0, roi_flag = 0, num_kfs = 0;
    float rmin[3] = {}, rmax[3] = {};
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&version), sizeof(version));
    ifs.read(reinterpret_cast<char*>(&roi_flag), sizeof(roi_flag));
    ifs.read(reinterpret_cast<char*>(rmin), 3 * sizeof(float));
    ifs.read(reinterpret_cast<char*>(rmax), 3 * sizeof(float));
    ifs.read(reinterpret_cast<char*>(&num_kfs), sizeof(num_kfs));
    if (!ifs.good() || magic[0] != 'P' || magic[1] != 'S' || magic[2] != 'C' || magic[3] != 'M' ||
        version != 1 || num_kfs == 0 || num_kfs > 256u) {
        return false;
    }

    out_roi_enabled = (roi_flag != 0u);
    if (out_roi_enabled) {
        out_roi_box = Eigen::AlignedBox3f(
            Eigen::Vector3f(rmin[0], rmin[1], rmin[2]),
            Eigen::Vector3f(rmax[0], rmax[1], rmax[2]));
    }

    out_keyframes.reserve(num_kfs);
    for (uint32_t i = 0; i < num_kfs; ++i) {
        MetricKeyframe kf;
        kf.frame_id = i;
        float k_arr[4] = {};
        int32_t wh[2] = {};
        ifs.read(reinterpret_cast<char*>(kf.T_wc.data()), 16 * sizeof(float));
        ifs.read(reinterpret_cast<char*>(k_arr), 4 * sizeof(float));
        ifs.read(reinterpret_cast<char*>(wh), 2 * sizeof(int32_t));
        if (!ifs.good() || wh[0] <= 0 || wh[1] <= 0 || wh[0] > 2048 || wh[1] > 2048) {
            out_keyframes.clear();
            return false;
        }
        kf.depth_intrinsics = {k_arr[0], k_arr[1], k_arr[2], k_arr[3], wh[0], wh[1]};
        const size_t n_px = static_cast<size_t>(wh[0]) * static_cast<size_t>(wh[1]);
        std::vector<uint16_t> depth_mm(n_px);
        ifs.read(reinterpret_cast<char*>(depth_mm.data()),
                 static_cast<std::streamsize>(n_px * sizeof(uint16_t)));
        if (!ifs.good()) {
            out_keyframes.clear();
            return false;
        }
        kf.metric_depth_m.resize(n_px);
        for (size_t p = 0; p < n_px; ++p) {
            kf.metric_depth_m[p] = (depth_mm[p] > 0) ? (static_cast<float>(depth_mm[p]) * 0.001f) : 0.0f;
        }
        out_keyframes.push_back(std::move(kf));
    }
    return true;
}

bool SaveRawMeshBinary(
    const std::string& path,
    const open3d::geometry::TriangleMesh& mesh) {
    if (path.empty() || mesh.vertices_.empty() || mesh.triangles_.empty()) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        return false;
    }

    const char magic[4] = {'P', 'S', 'M', 'S'};
    const uint32_t version = 1;
    const uint32_t n_verts = static_cast<uint32_t>(mesh.vertices_.size());
    const uint32_t n_tris = static_cast<uint32_t>(mesh.triangles_.size());
    const bool has_normals = (mesh.vertex_normals_.size() == mesh.vertices_.size());
    const bool has_colors = (mesh.vertex_colors_.size() == mesh.vertices_.size());
    const uint32_t flags = (has_normals ? 1u : 0u) | (has_colors ? 2u : 0u);

    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char*>(&version), sizeof(version));
    ofs.write(reinterpret_cast<const char*>(&n_verts), sizeof(n_verts));
    ofs.write(reinterpret_cast<const char*>(&n_tris), sizeof(n_tris));
    ofs.write(reinterpret_cast<const char*>(&flags), sizeof(flags));

    std::vector<float> buf(static_cast<size_t>(n_verts) * 3u);
    auto write_vec3 = [&](const std::vector<Eigen::Vector3d>& src) {
        for (size_t i = 0; i < n_verts; ++i) {
            buf[i * 3 + 0] = static_cast<float>(src[i].x());
            buf[i * 3 + 1] = static_cast<float>(src[i].y());
            buf[i * 3 + 2] = static_cast<float>(src[i].z());
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
    };

    write_vec3(mesh.vertices_);
    if (has_normals) write_vec3(mesh.vertex_normals_);
    if (has_colors) write_vec3(mesh.vertex_colors_);

    std::vector<uint32_t> tri_buf(static_cast<size_t>(n_tris) * 3u);
    for (size_t i = 0; i < n_tris; ++i) {
        tri_buf[i * 3 + 0] = static_cast<uint32_t>(mesh.triangles_[i].x());
        tri_buf[i * 3 + 1] = static_cast<uint32_t>(mesh.triangles_[i].y());
        tri_buf[i * 3 + 2] = static_cast<uint32_t>(mesh.triangles_[i].z());
    }
    ofs.write(reinterpret_cast<const char*>(tri_buf.data()), static_cast<std::streamsize>(tri_buf.size() * sizeof(uint32_t)));
    return ofs.good();
}

std::shared_ptr<open3d::geometry::TriangleMesh> LoadRawMeshBinary(
    const std::string& path) {
    if (path.empty()) return nullptr;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return nullptr;

    char magic[4] = {};
    uint32_t version = 0, n_verts = 0, n_tris = 0, flags = 0;
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(&version), sizeof(version));
    ifs.read(reinterpret_cast<char*>(&n_verts), sizeof(n_verts));
    ifs.read(reinterpret_cast<char*>(&n_tris), sizeof(n_tris));
    ifs.read(reinterpret_cast<char*>(&flags), sizeof(flags));
    if (!ifs.good() || magic[0] != 'P' || magic[1] != 'S' || magic[2] != 'M' || magic[3] != 'S' ||
        version != 1 || n_verts == 0 || n_tris == 0 || n_verts > 20000000u || n_tris > 40000000u) {
        return nullptr;
    }

    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    std::vector<float> buf(static_cast<size_t>(n_verts) * 3u);
    auto read_vec3 = [&](std::vector<Eigen::Vector3d>& dst) -> bool {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
        if (!ifs.good()) return false;
        dst.resize(n_verts);
        for (size_t i = 0; i < n_verts; ++i) {
            dst[i] = Eigen::Vector3d(buf[i * 3 + 0], buf[i * 3 + 1], buf[i * 3 + 2]);
        }
        return true;
    };

    if (!read_vec3(mesh->vertices_)) return nullptr;
    if ((flags & 1u) != 0u && !read_vec3(mesh->vertex_normals_)) return nullptr;
    if ((flags & 2u) != 0u && !read_vec3(mesh->vertex_colors_)) return nullptr;

    std::vector<uint32_t> tri_buf(static_cast<size_t>(n_tris) * 3u);
    ifs.read(reinterpret_cast<char*>(tri_buf.data()), static_cast<std::streamsize>(tri_buf.size() * sizeof(uint32_t)));
    if (!ifs.good()) return nullptr;

    mesh->triangles_.resize(n_tris);
    for (size_t i = 0; i < n_tris; ++i) {
        const uint32_t a = tri_buf[i * 3 + 0];
        const uint32_t b = tri_buf[i * 3 + 1];
        const uint32_t c = tri_buf[i * 3 + 2];
        if (a >= n_verts || b >= n_verts || c >= n_verts) {
            return nullptr;
        }
        mesh->triangles_[i] = Eigen::Vector3i(static_cast<int>(a), static_cast<int>(b), static_cast<int>(c));
    }
    return mesh;
}

}  // namespace pocketscan

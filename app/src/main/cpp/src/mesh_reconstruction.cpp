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

std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructScreenedPoisson(
    const open3d::geometry::TriangleMesh& input_mesh,
    const MeshExportOptions& options) {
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

        Reconstructor::Poisson::SolutionParameters<float> s_params;
        s_params.depth = static_cast<unsigned int>(std::clamp(options.poisson_depth, 5, 11));
        s_params.fullDepth = std::min<unsigned int>(5u, s_params.depth);
        s_params.pointWeight = std::max(0.0f, options.poisson_point_weight);
        s_params.samplesPerNode = std::max(1.0f, options.poisson_samples_per_node);
        s_params.scale = std::max(1.01f, options.poisson_scale);
        s_params.verbose = false;

        Reconstructor::LevelSetExtractionParameters me_params;
        me_params.linearFit = false;
        me_params.outputGradients = false;
        me_params.forceManifold = true;
        me_params.polygonMesh = false;
        me_params.gridCoordinates = false;
        me_params.outputDensity = false;
        me_params.verbose = false;

        auto solve_with_boundary = [&](auto btype_tag) -> bool {
            constexpr BoundaryType kBType = decltype(btype_tag)::value;
            using FEMSigPack = IsotropicUIntPack<kDim, FEMDegreeAndBType<kDegree, kBType>::Signature>;
            MemoryOrientedSampleStream sample_stream(pts, nrms, cols);
            const auto t_solve_start = std::chrono::steady_clock::now();
            auto* raw_implicit = Reconstructor::Poisson::Solver<float, kDim, FEMSigPack, ColorAux>::Solve(
                sample_stream,
                s_params,
                ColorAux(0.0f, 0.0f, 0.0f));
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

        const bool ok = options.poisson_dirichlet_boundary
            ? solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_DIRICHLET>{})
            : solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_NEUMANN>{});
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

#include "open3d/Open3D.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <new>
#include <queue>
#include <unordered_set>

namespace open3d {

namespace geometry {

std::shared_ptr<RGBDImage> RGBDImage::CreateFromColorAndDepth(
    const Image& color,
    const Image& depth,
    double depth_scale,
    double depth_trunc,
    bool /*convert_rgb_to_intensity*/) {
    auto rgbd = std::make_shared<RGBDImage>();
    rgbd->color_ = color;
    rgbd->depth_.Prepare(depth.width_, depth.height_, 1, 4);

    const int n = depth.width_ * depth.height_;
    float* dst = reinterpret_cast<float*>(rgbd->depth_.data_.data());
    if (depth.bytes_per_channel_ == 4) {
        const float* src = reinterpret_cast<const float*>(depth.data_.data());
        for (int i = 0; i < n; ++i) {
            const double d = static_cast<double>(src[i]) / depth_scale;
            dst[i] = (d > 0.0 && d <= depth_trunc) ? static_cast<float>(d) : 0.0f;
        }
    } else if (depth.bytes_per_channel_ == 2) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(depth.data_.data());
        for (int i = 0; i < n; ++i) {
            const double d = static_cast<double>(src[i]) / depth_scale;
            dst[i] = (d > 0.0 && d <= depth_trunc) ? static_cast<float>(d) : 0.0f;
        }
    }
    return rgbd;
}

TriangleMesh& TriangleMesh::RemoveDuplicatedVertices(double eps) {
    if (vertices_.empty()) return *this;
    const double inv_eps = (eps > 0.0) ? (1.0 / eps) : 1e12;
    struct GridKey {
        int64_t x, y, z;
        bool operator<(const GridKey& o) const {
            if (x != o.x) return x < o.x;
            if (y != o.y) return y < o.y;
            return z < o.z;
        }
    };
    std::map<GridKey, int> key_to_new_idx;
    std::vector<int> old_to_new(vertices_.size(), -1);
    std::vector<Eigen::Vector3d> new_verts;
    std::vector<Eigen::Vector3d> new_colors;
    std::vector<Eigen::Vector3d> new_normals;
    const bool has_colors = (vertex_colors_.size() == vertices_.size());
    const bool has_normals = (vertex_normals_.size() == vertices_.size());

    for (size_t i = 0; i < vertices_.size(); ++i) {
        const auto& v = vertices_[i];
        GridKey key{
            static_cast<int64_t>(std::llround(v.x() * inv_eps)),
            static_cast<int64_t>(std::llround(v.y() * inv_eps)),
            static_cast<int64_t>(std::llround(v.z() * inv_eps))
        };
        auto it = key_to_new_idx.find(key);
        if (it == key_to_new_idx.end()) {
            int new_idx = static_cast<int>(new_verts.size());
            key_to_new_idx[key] = new_idx;
            old_to_new[i] = new_idx;
            new_verts.push_back(v);
            if (has_colors) new_colors.push_back(vertex_colors_[i]);
            if (has_normals) new_normals.push_back(vertex_normals_[i]);
        } else {
            old_to_new[i] = it->second;
        }
    }

    for (auto& tri : triangles_) {
        tri.x() = old_to_new[tri.x()];
        tri.y() = old_to_new[tri.y()];
        tri.z() = old_to_new[tri.z()];
    }
    vertices_ = std::move(new_verts);
    if (has_colors) vertex_colors_ = std::move(new_colors);
    if (has_normals) vertex_normals_ = std::move(new_normals);
    return *this;
}

TriangleMesh& TriangleMesh::RemoveDegenerateTriangles() {
    std::vector<Eigen::Vector3i> valid;
    valid.reserve(triangles_.size());
    for (const auto& t : triangles_) {
        if (t.x() != t.y() && t.y() != t.z() && t.z() != t.x()) {
            valid.push_back(t);
        }
    }
    triangles_ = std::move(valid);
    return *this;
}

TriangleMesh& TriangleMesh::RemoveUnreferencedVertices() {
    std::vector<int> old_to_new(vertices_.size(), -1);
    std::vector<Eigen::Vector3d> new_verts;
    std::vector<Eigen::Vector3d> new_colors;
    std::vector<Eigen::Vector3d> new_normals;
    const bool has_colors = (vertex_colors_.size() == vertices_.size());
    const bool has_normals = (vertex_normals_.size() == vertices_.size());

    for (auto& t : triangles_) {
        for (int k = 0; k < 3; ++k) {
            int old_idx = t[k];
            if (old_to_new[old_idx] == -1) {
                old_to_new[old_idx] = static_cast<int>(new_verts.size());
                new_verts.push_back(vertices_[old_idx]);
                if (has_colors) new_colors.push_back(vertex_colors_[old_idx]);
                if (has_normals) new_normals.push_back(vertex_normals_[old_idx]);
            }
            t[k] = old_to_new[old_idx];
        }
    }
    vertices_ = std::move(new_verts);
    if (has_colors) vertex_colors_ = std::move(new_colors);
    if (has_normals) vertex_normals_ = std::move(new_normals);
    return *this;
}

void TriangleMesh::RemoveTrianglesByIndex(const std::vector<size_t>& triangle_indices) {
    std::vector<bool> remove_mask(triangles_.size(), false);
    for (size_t idx : triangle_indices) {
        if (idx < remove_mask.size()) remove_mask[idx] = true;
    }
    std::vector<Eigen::Vector3i> kept;
    for (size_t i = 0; i < triangles_.size(); ++i) {
        if (!remove_mask[i]) kept.push_back(triangles_[i]);
    }
    triangles_ = std::move(kept);
}

std::tuple<std::vector<int>, std::vector<size_t>, std::vector<double>>
TriangleMesh::ClusterConnectedTriangles() const {
    const size_t n_tris = triangles_.size();
    std::vector<int> cluster_ids(n_tris, -1);
    std::vector<size_t> cluster_counts;
    std::vector<double> cluster_areas;
    if (n_tris == 0) return {cluster_ids, cluster_counts, cluster_areas};

    std::vector<std::vector<size_t>> vert_to_tris(vertices_.size());
    for (size_t i = 0; i < n_tris; ++i) {
        vert_to_tris[triangles_[i].x()].push_back(i);
        vert_to_tris[triangles_[i].y()].push_back(i);
        vert_to_tris[triangles_[i].z()].push_back(i);
    }

    int current_cluster = 0;
    std::queue<size_t> q;
    for (size_t i = 0; i < n_tris; ++i) {
        if (cluster_ids[i] != -1) continue;
        cluster_ids[i] = current_cluster;
        q.push(i);
        size_t count = 0;
        double area = 0.0;
        while (!q.empty()) {
            size_t t_idx = q.front();
            q.pop();
            count++;
            const auto& tri = triangles_[t_idx];
            const Eigen::Vector3d& v0 = vertices_[tri.x()];
            const Eigen::Vector3d& v1 = vertices_[tri.y()];
            const Eigen::Vector3d& v2 = vertices_[tri.z()];
            area += 0.5 * ((v1 - v0).cross(v2 - v0)).norm();

            for (int k = 0; k < 3; ++k) {
                for (size_t nbr : vert_to_tris[tri[k]]) {
                    if (cluster_ids[nbr] == -1) {
                        cluster_ids[nbr] = current_cluster;
                        q.push(nbr);
                    }
                }
            }
        }
        cluster_counts.push_back(count);
        cluster_areas.push_back(area);
        current_cluster++;
    }
    return {cluster_ids, cluster_counts, cluster_areas};
}

std::shared_ptr<TriangleMesh> TriangleMesh::FilterSmoothTaubin(
    int number_of_iterations,
    double lambda,
    double mu) const {
    auto out = std::make_shared<TriangleMesh>(*this);
    if (out->vertices_.empty() || out->triangles_.empty()) return out;

    std::vector<std::vector<int>> adj(out->vertices_.size());
    for (const auto& t : out->triangles_) {
        int idx[3] = {t.x(), t.y(), t.z()};
        for (int i = 0; i < 3; ++i) {
            int u = idx[i];
            int v = idx[(i + 1) % 3];
            if (u != v) {
                adj[u].push_back(v);
                adj[v].push_back(u);
            }
        }
    }
    for (auto& nbrs : adj) {
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
    }

    auto step = [&](double factor) {
        std::vector<Eigen::Vector3d> next_v = out->vertices_;
        for (size_t i = 0; i < out->vertices_.size(); ++i) {
            if (adj[i].empty()) continue;
            Eigen::Vector3d avg = Eigen::Vector3d::Zero();
            for (int nbr : adj[i]) avg += out->vertices_[nbr];
            avg /= static_cast<double>(adj[i].size());
            next_v[i] = out->vertices_[i] + factor * (avg - out->vertices_[i]);
        }
        out->vertices_ = std::move(next_v);
    };

    for (int it = 0; it < number_of_iterations; ++it) {
        step(lambda);
        step(mu);
    }
    return out;
}

std::shared_ptr<TriangleMesh> TriangleMesh::SimplifyQuadricDecimation(
    int target_number_of_triangles) const {
    auto out = std::make_shared<TriangleMesh>(*this);
    if (static_cast<int>(out->triangles_.size()) <= target_number_of_triangles ||
        target_number_of_triangles <= 0) {
        return out;
    }

    const size_t n_verts = out->vertices_.size();
    const size_t n_tris = out->triangles_.size();
    const bool has_colors = (out->vertex_colors_.size() == n_verts);

    // 1. Compute fundamental Garland-Heckbert 4x4 error quadric Q_v for each vertex
    std::vector<Eigen::Matrix4d> quadrics(n_verts, Eigen::Matrix4d::Zero());
    std::vector<std::vector<size_t>> vert_tris(n_verts);
    std::vector<bool> tri_alive(n_tris, true);
    int alive_tris = static_cast<int>(n_tris);

    for (size_t ti = 0; ti < n_tris; ++ti) {
        const auto& t = out->triangles_[ti];
        if (t.x() == t.y() || t.y() == t.z() || t.z() == t.x()) {
            tri_alive[ti] = false;
            --alive_tris;
            continue;
        }
        vert_tris[t.x()].push_back(ti);
        vert_tris[t.y()].push_back(ti);
        vert_tris[t.z()].push_back(ti);

        const Eigen::Vector3d& v0 = out->vertices_[t.x()];
        const Eigen::Vector3d& v1 = out->vertices_[t.y()];
        const Eigen::Vector3d& v2 = out->vertices_[t.z()];
        Eigen::Vector3d normal = (v1 - v0).cross(v2 - v0);
        const double area2 = normal.norm();
        if (area2 > 1e-12) {
            normal /= area2;
        } else {
            normal = Eigen::Vector3d::UnitZ();
        }
        const double d = -normal.dot(v0);
        const Eigen::Vector4d plane(normal.x(), normal.y(), normal.z(), d);
        const Eigen::Matrix4d Kp = plane * plane.transpose();
        quadrics[t.x()] += Kp;
        quadrics[t.y()] += Kp;
        quadrics[t.z()] += Kp;
    }

    std::vector<int> vert_version(n_verts, 0);
    std::vector<bool> vert_alive(n_verts, true);

    struct EdgeCandidate {
        double cost = 0.0;
        int u = -1;
        int v = -1;
        int ver_u = 0;
        int ver_v = 0;
        Eigen::Vector3d opt_pos = Eigen::Vector3d::Zero();
        double blend_t = 0.5;
        bool operator>(const EdgeCandidate& other) const {
            return cost > other.cost;
        }
    };

    auto eval_quadric = [](const Eigen::Matrix4d& Q, const Eigen::Vector3d& p) -> double {
        const Eigen::Vector4d ph(p.x(), p.y(), p.z(), 1.0);
        return std::max(0.0, ph.dot(Q * ph));
    };

    auto make_candidate = [&](int u, int v) -> EdgeCandidate {
        if (u > v) std::swap(u, v);
        EdgeCandidate cand;
        cand.u = u;
        cand.v = v;
        cand.ver_u = vert_version[u];
        cand.ver_v = vert_version[v];

        const Eigen::Matrix4d Q = quadrics[u] + quadrics[v];
        const Eigen::Vector3d& pu = out->vertices_[u];
        const Eigen::Vector3d& pv = out->vertices_[v];
        const Eigen::Vector3d pmid = 0.5 * (pu + pv);

        const double cost_u = eval_quadric(Q, pu);
        const double cost_v = eval_quadric(Q, pv);
        const double cost_mid = eval_quadric(Q, pmid);

        cand.cost = cost_mid;
        cand.opt_pos = pmid;
        cand.blend_t = 0.5;
        if (cost_u < cand.cost) {
            cand.cost = cost_u;
            cand.opt_pos = pu;
            cand.blend_t = 0.0;
        }
        if (cost_v < cand.cost) {
            cand.cost = cost_v;
            cand.opt_pos = pv;
            cand.blend_t = 1.0;
        }

        // Also test analytic QEM optimum if well-conditioned and near segment
        Eigen::Matrix3d A = Q.block<3, 3>(0, 0);
        const Eigen::Vector3d b = -Q.block<3, 1>(0, 3);
        const double det = A.determinant();
        if (std::abs(det) > 1e-9) {
            const Eigen::Vector3d p_opt = A.ldlt().solve(b);
            const double edge_len2 = (pv - pu).squaredNorm();
            if (p_opt.allFinite() && (p_opt - pmid).squaredNorm() <= 4.0 * edge_len2) {
                const double cost_opt = eval_quadric(Q, p_opt);
                if (cost_opt < cand.cost) {
                    cand.cost = cost_opt;
                    cand.opt_pos = p_opt;
                    cand.blend_t = 0.5;
                }
            }
        }
        // Regularize by squared edge length so planar regions decimate uniformly
        // instead of collapsing into oversized slivers before shorter flat edges.
        cand.cost += 1e-4 * (pv - pu).squaredNorm();
        return cand;
    };

    std::priority_queue<EdgeCandidate, std::vector<EdgeCandidate>, std::greater<EdgeCandidate>> pq;
    struct EdgePair {
        int u, v;
        bool operator<(const EdgePair& o) const {
            return (u != o.u) ? (u < o.u) : (v < o.v);
        }
        bool operator==(const EdgePair& o) const {
            return u == o.u && v == o.v;
        }
    };
    std::vector<EdgePair> initial_edges;
    initial_edges.reserve(n_tris * 3);
    for (size_t ti = 0; ti < n_tris; ++ti) {
        if (!tri_alive[ti]) continue;
        const auto& t = out->triangles_[ti];
        int idx[3] = {t.x(), t.y(), t.z()};
        for (int k = 0; k < 3; ++k) {
            int a = idx[k];
            int b = idx[(k + 1) % 3];
            if (a > b) std::swap(a, b);
            initial_edges.push_back({a, b});
        }
    }
    std::sort(initial_edges.begin(), initial_edges.end());
    initial_edges.erase(std::unique(initial_edges.begin(), initial_edges.end()), initial_edges.end());
    for (const auto& e : initial_edges) {
        pq.push(make_candidate(e.u, e.v));
    }

    while (alive_tris > target_number_of_triangles && !pq.empty()) {
        const EdgeCandidate cand = pq.top();
        pq.pop();

        const int u = cand.u;
        const int v = cand.v;
        if (!vert_alive[u] || !vert_alive[v]) continue;
        if (vert_version[u] != cand.ver_u || vert_version[v] != cand.ver_v) continue;

        // Guard against triangle normal inversion / fold-over on surviving incident faces
        auto causes_normal_flip = [&](int moved_vert) -> bool {
            for (size_t ti : vert_tris[moved_vert]) {
                if (!tri_alive[ti]) continue;
                const auto& t = out->triangles_[ti];
                const bool has_u = (t.x() == u || t.y() == u || t.z() == u);
                const bool has_v = (t.x() == v || t.y() == v || t.z() == v);
                if (has_u && has_v) continue;  // Triangle will be removed by this collapse

                const Eigen::Vector3d& p0 = out->vertices_[t.x()];
                const Eigen::Vector3d& p1 = out->vertices_[t.y()];
                const Eigen::Vector3d& p2 = out->vertices_[t.z()];
                const Eigen::Vector3d n_old = (p1 - p0).cross(p2 - p0);
                const double old_norm2 = n_old.squaredNorm();
                if (old_norm2 <= 1e-18) continue;

                const Eigen::Vector3d& q0 = (t.x() == u || t.x() == v) ? cand.opt_pos : p0;
                const Eigen::Vector3d& q1 = (t.y() == u || t.y() == v) ? cand.opt_pos : p1;
                const Eigen::Vector3d& q2 = (t.z() == u || t.z() == v) ? cand.opt_pos : p2;
                const Eigen::Vector3d n_new = (q1 - q0).cross(q2 - q0);
                const double new_norm2 = n_new.squaredNorm();
                if (new_norm2 <= 1e-18) {
                    return true;
                }
                if (n_old.dot(n_new) <= 0.2 * std::sqrt(old_norm2 * new_norm2)) {
                    return true;
                }
            }
            return false;
        };
        if (causes_normal_flip(u) || causes_normal_flip(v)) {
            continue;
        }

        // Topological link-condition check to preserve 2-manifoldness & watertightness
        auto satisfies_link_condition = [&]() -> bool {
            std::vector<int> nu, nv, opp;
            nu.reserve(16);
            nv.reserve(16);
            opp.reserve(4);

            auto collect_ring_and_boundary = [&](int center, std::vector<int>& ring, bool& is_bnd) {
                std::vector<int> edge_nbrs;
                edge_nbrs.reserve(16);
                for (size_t ti : vert_tris[center]) {
                    if (!tri_alive[ti]) continue;
                    const auto& t = out->triangles_[ti];
                    for (int k = 0; k < 3; ++k) {
                        if (t[k] != center && vert_alive[t[k]]) {
                            ring.push_back(t[k]);
                            edge_nbrs.push_back(t[k]);
                        }
                    }
                }
                std::sort(edge_nbrs.begin(), edge_nbrs.end());
                is_bnd = false;
                for (size_t i = 0; i < edge_nbrs.size();) {
                    size_t j = i + 1;
                    while (j < edge_nbrs.size() && edge_nbrs[j] == edge_nbrs[i]) ++j;
                    if ((j - i) == 1) {
                        is_bnd = true;
                        break;
                    }
                    i = j;
                }
                std::sort(ring.begin(), ring.end());
                ring.erase(std::unique(ring.begin(), ring.end()), ring.end());
            };

            bool bnd_u = false;
            bool bnd_v = false;
            collect_ring_and_boundary(u, nu, bnd_u);
            collect_ring_and_boundary(v, nv, bnd_v);

            for (size_t ti : vert_tris[u]) {
                if (!tri_alive[ti]) continue;
                const auto& t = out->triangles_[ti];
                const bool has_u = (t.x() == u || t.y() == u || t.z() == u);
                const bool has_v = (t.x() == v || t.y() == v || t.z() == v);
                if (!has_u || !has_v) continue;
                for (int k = 0; k < 3; ++k) {
                    if (t[k] != u && t[k] != v) {
                        opp.push_back(t[k]);
                    }
                }
            }

            if (opp.empty() || opp.size() > 2) {
                return false;
            }
            if (opp.size() == 2 && opp[0] == opp[1]) {
                return false;
            }
            if (opp.size() == 2 && bnd_u && bnd_v) {
                // Interior edge connecting two boundary vertices would pinch the manifold
                return false;
            }

            // Intersection N(u) \cap N(v) must equal Opp(u, v)
            std::sort(opp.begin(), opp.end());
            size_t iu = 0, iv = 0;
            while (iu < nu.size() && iv < nv.size()) {
                if (nu[iu] < nv[iv]) {
                    ++iu;
                } else if (nv[iv] < nu[iu]) {
                    ++iv;
                } else {
                    const int w = nu[iu];
                    if (w != u && w != v &&
                        !std::binary_search(opp.begin(), opp.end(), w)) {
                        return false;
                    }
                    ++iu;
                    ++iv;
                }
            }
            return true;
        };
        if (!satisfies_link_condition()) {
            continue;
        }

        // Collapse v into u
        out->vertices_[u] = cand.opt_pos;
        if (has_colors) {
            out->vertex_colors_[u] =
                (1.0 - cand.blend_t) * out->vertex_colors_[u] +
                cand.blend_t * out->vertex_colors_[v];
        }
        quadrics[u] += quadrics[v];
        vert_alive[v] = false;
        vert_version[u]++;

        for (size_t ti : vert_tris[v]) {
            if (!tri_alive[ti]) continue;
            auto& tri = out->triangles_[ti];
            if (tri.x() == v) tri.x() = u;
            if (tri.y() == v) tri.y() = u;
            if (tri.z() == v) tri.z() = u;

            if (tri.x() == tri.y() || tri.y() == tri.z() || tri.z() == tri.x()) {
                tri_alive[ti] = false;
                --alive_tris;
            } else {
                vert_tris[u].push_back(ti);
            }
        }
        vert_tris[v].clear();

        // Deduplicate incident triangle list on u and push updated incident edges
        auto& u_tris = vert_tris[u];
        std::sort(u_tris.begin(), u_tris.end());
        u_tris.erase(std::unique(u_tris.begin(), u_tris.end()), u_tris.end());

        std::vector<int> nbrs;
        for (size_t ti : u_tris) {
            if (!tri_alive[ti]) continue;
            const auto& tri = out->triangles_[ti];
            for (int k = 0; k < 3; ++k) {
                if (tri[k] != u && vert_alive[tri[k]]) {
                    nbrs.push_back(tri[k]);
                }
            }
        }
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
        for (int nbr : nbrs) {
            pq.push(make_candidate(u, nbr));
        }
    }

    std::vector<Eigen::Vector3i> surviving;
    surviving.reserve(static_cast<size_t>(std::max(0, alive_tris)));
    for (size_t ti = 0; ti < n_tris; ++ti) {
        if (tri_alive[ti]) {
            const auto& t = out->triangles_[ti];
            if (t.x() != t.y() && t.y() != t.z() && t.z() != t.x()) {
                surviving.push_back(t);
            }
        }
    }
    out->triangles_ = std::move(surviving);
    out->RemoveUnreferencedVertices();
    return out;
}

TriangleMesh& TriangleMesh::ComputeVertexNormals(bool normalized) {
    vertex_normals_.assign(vertices_.size(), Eigen::Vector3d::Zero());
    for (const auto& t : triangles_) {
        const Eigen::Vector3d& v0 = vertices_[t.x()];
        const Eigen::Vector3d& v1 = vertices_[t.y()];
        const Eigen::Vector3d& v2 = vertices_[t.z()];
        Eigen::Vector3d n = (v1 - v0).cross(v2 - v0);
        vertex_normals_[t.x()] += n;
        vertex_normals_[t.y()] += n;
        vertex_normals_[t.z()] += n;
    }
    if (normalized) {
        for (auto& n : vertex_normals_) {
            double len = n.norm();
            if (len > 1e-12) n /= len;
            else n = Eigen::Vector3d(0.0, 1.0, 0.0);
        }
    }
    return *this;
}

} // namespace geometry

namespace pipelines {
namespace integration {

ScalableTSDFVolume::ScalableTSDFVolume(
    double voxel_length,
    double sdf_trunc,
    TSDFVolumeColorType color_type,
    int volume_unit_resolution,
    int depth_sampling_stride)
    : voxel_length_(voxel_length),
      sdf_trunc_(sdf_trunc),
      color_type_(color_type),
      volume_unit_resolution_(std::max(1, volume_unit_resolution)),
      depth_sampling_stride_(depth_sampling_stride) {
    const size_t r = static_cast<size_t>(volume_unit_resolution_);
    voxels_per_block_ = r * r * r;
    const size_t block_bytes = voxels_per_block_ * sizeof(Voxel);
    // Target ~1.5-3.0 MiB contiguous slabs so tens of thousands of blocks use only
    // a few dozen OS mappings instead of one mmap/VMA per block.
    constexpr size_t kTargetSlabBytes = 2u * 1024u * 1024u;
    blocks_per_slab_ = std::clamp<size_t>(
        kTargetSlabBytes / std::max<size_t>(1u, block_bytes), 16u, 512u);
}

ScalableTSDFVolume::~ScalableTSDFVolume() = default;

void ScalableTSDFVolume::Reset() {
    std::unordered_map<BlockCoord, uint32_t, BlockCoordHash>().swap(blocks_);
    block_slabs_.clear();
    next_block_slot_ = 0;
    memory_budget_reached_ = false;
}

ScalableTSDFVolume::Voxel* ScalableTSDFVolume::GetOrAllocateBlock(const BlockCoord& bc) {
    auto it = blocks_.find(bc);
    if (it != blocks_.end()) {
        return GetBlockPtr(it->second);
    }
    if (memory_budget_reached_) {
        return nullptr;
    }
    if (max_memory_bytes_ > 0 &&
        (blocks_.size() + 1u) * BytesPerBlockEstimate() > max_memory_bytes_) {
        memory_budget_reached_ = true;
        return nullptr;
    }
    if (next_block_slot_ >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        memory_budget_reached_ = true;
        return nullptr;
    }

    const size_t slot = next_block_slot_;
    const bool need_new_slab = (slot % blocks_per_slab_ == 0);
    try {
        if (need_new_slab) {
            block_slabs_.emplace_back(blocks_per_slab_ * voxels_per_block_);
        }
        blocks_.emplace(bc, static_cast<uint32_t>(slot));
    } catch (const std::bad_alloc&) {
        if (need_new_slab && !block_slabs_.empty() &&
            slot / blocks_per_slab_ == block_slabs_.size() - 1u) {
            block_slabs_.pop_back();
        }
        memory_budget_reached_ = true;
        return nullptr;
    }

    ++next_block_slot_;
    return GetBlockPtr(static_cast<uint32_t>(slot));
}

void ScalableTSDFVolume::Integrate(
    const geometry::RGBDImage& image,
    const camera::PinholeCameraIntrinsic& intrinsic,
    const Eigen::Matrix4d& extrinsic,
    float frame_weight) {
    const float fw = std::clamp(frame_weight, 0.05f, 2.0f);
    const int width = image.depth_.width_;
    const int height = image.depth_.height_;
    if (width <= 0 || height <= 0 || image.depth_.data_.empty()) return;

    const float* depth_data = reinterpret_cast<const float*>(image.depth_.data_.data());
    const uint8_t* color_data = image.color_.data_.empty() ? nullptr : image.color_.data_.data();

    const Eigen::Matrix4d T_wc = extrinsic.inverse();
    const Eigen::Matrix3d R_wc = T_wc.block<3, 3>(0, 0);
    const Eigen::Vector3d t_wc = T_wc.block<3, 1>(0, 3);
    const Eigen::Matrix3d R_cw = extrinsic.block<3, 3>(0, 0);
    const Eigen::Vector3d t_cw = extrinsic.block<3, 1>(0, 3);

    const double unit_len = voxel_length_ * volume_unit_resolution_;
    std::unordered_set<BlockCoord, BlockCoordHash> touched_blocks;
    auto compute_trunc = [this](double z_m) -> double {
        return std::min(2.5 * sdf_trunc_, std::max(sdf_trunc_, 0.025 * std::max(0.0, z_m - 0.55)));
    };

    int stride = std::clamp(std::min(width, height) / 96, 1, std::max(1, depth_sampling_stride_));
    const double min_f = std::min(intrinsic.fx_, intrinsic.fy_);
    if (min_f > 1e-6 && unit_len > 0.0) {
        // Keep lateral ray spacing at far range <= 0.75 * unit_len so smaller 8^3 blocks
        // are never skipped between strided ray probes.
        const int max_safe_stride =
            std::max(1, static_cast<int>(std::floor(0.75 * unit_len * min_f / 4.5)));
        stride = std::min(stride, max_safe_stride);
    }
    for (int v = 0; v < height; v += stride) {
        for (int u = 0; u < width; u += stride) {
            const float d = depth_data[v * width + u];
            if (d <= 0.05f) continue;

            const double trunc_d = compute_trunc(static_cast<double>(d));
            const int n_steps = std::max(1, static_cast<int>(std::ceil(trunc_d / (0.5 * unit_len))));
            for (int s = -n_steps; s <= n_steps; ++s) {
                const double delta = (trunc_d * static_cast<double>(s)) / static_cast<double>(n_steps);
                const double z = std::max(0.05, static_cast<double>(d) + delta);
                Eigen::Vector3d p_c(
                    (u - intrinsic.cx_) * z / intrinsic.fx_,
                    (v - intrinsic.cy_) * z / intrinsic.fy_,
                    z);
                Eigen::Vector3d p_w = R_wc * p_c + t_wc;
                BlockCoord bc{
                    static_cast<int>(std::floor(p_w.x() / unit_len)),
                    static_cast<int>(std::floor(p_w.y() / unit_len)),
                    static_cast<int>(std::floor(p_w.z() / unit_len))
                };
                touched_blocks.insert(bc);
            }
        }
    }

    const int res = volume_unit_resolution_;

    // Precompute per-pixel confidence weights (smooth frontal interior = 1.0f;
    // grazing incidence theta > 60 deg, steep depth edges, and outer image borders
    // attenuated smoothly to suppress monocular border bowing and frustum seams).
    std::vector<float> weight_map(static_cast<size_t>(width) * static_cast<size_t>(height), 0.25f);
    size_t diag_valid_px = 0;
    size_t diag_low_w_px = 0;
    size_t diag_far_px = 0;
    const double inv_fx = (intrinsic.fx_ > 1e-6) ? (1.0 / intrinsic.fx_) : 0.0;
    const double inv_fy = (intrinsic.fy_ > 1e-6) ? (1.0 / intrinsic.fy_) : 0.0;
    const float half_w = 0.5f * static_cast<float>(width);
    const float half_h = 0.5f * static_cast<float>(height);
    for (int py = 0; py < height; ++py) {
        const float ny_border = std::abs((static_cast<float>(py) + 0.5f - half_h) / std::max(1.0f, half_h));
        for (int px = 0; px < width; ++px) {
            const size_t idx = static_cast<size_t>(py * width + px);
            const float d = depth_data[idx];
            if (d <= 0.05f || !std::isfinite(d)) {
                weight_map[idx] = 0.0f;
                continue;
            }
            const bool interior = (px > 0 && px < width - 1 && py > 0 && py < height - 1);
            float w_obs = 1.0f;
            if (interior) {
                const float dl = depth_data[idx - 1];
                const float dr = depth_data[idx + 1];
                const float du = depth_data[idx - width];
                const float dd = depth_data[idx + width];

                float dz_du = 0.0f;
                bool has_u = false;
                if (dl > 0.05f && dr > 0.05f) {
                    dz_du = 0.5f * (dr - dl);
                    has_u = true;
                } else if (dr > 0.05f) {
                    dz_du = dr - d;
                    has_u = true;
                } else if (dl > 0.05f) {
                    dz_du = d - dl;
                    has_u = true;
                }

                float dz_dv = 0.0f;
                bool has_v = false;
                if (du > 0.05f && dd > 0.05f) {
                    dz_dv = 0.5f * (dd - du);
                    has_v = true;
                } else if (dd > 0.05f) {
                    dz_dv = dd - d;
                    has_v = true;
                } else if (du > 0.05f) {
                    dz_dv = d - du;
                    has_v = true;
                }

                if (has_u && has_v && inv_fx > 0.0 && inv_fy > 0.0) {
                    const float rel_grad = std::max(std::abs(dz_du), std::abs(dz_dv)) / d;
                    if (rel_grad > 0.025f) {
                        const float excess = (rel_grad - 0.025f) / 0.05f;
                        w_obs *= std::clamp(1.0f - 0.80f * excess, 0.20f, 1.0f);
                    }

                    const double nx = (static_cast<double>(px) - intrinsic.cx_) * inv_fx;
                    const double ny = (static_cast<double>(py) - intrinsic.cy_) * inv_fy;
                    const double gx = static_cast<double>(dz_du) * intrinsic.fx_ / static_cast<double>(d);
                    const double gy = static_cast<double>(dz_dv) * intrinsic.fy_ / static_cast<double>(d);
                    const double nz = 1.0 + nx * gx + ny * gy;
                    const double n_len = std::sqrt(gx * gx + gy * gy + nz * nz);
                    const double v_len = std::sqrt(nx * nx + ny * ny + 1.0);
                    const double cos_theta = std::abs(nz) / std::max(1e-9, n_len * v_len);
                    if (cos_theta < 0.50) {
                        const float angle_factor = static_cast<float>(std::clamp(cos_theta / 0.50, 0.15, 1.0));
                        w_obs *= angle_factor;
                    }
                }
            }

            // Smooth outer-border vignette (central 70% full weight 1.0; outer 15%
            // tapers smoothly down to 0.25 so central views dominate overlapping borders).
            const float nx_border = std::abs((static_cast<float>(px) + 0.5f - half_w) / std::max(1.0f, half_w));
            const float border_dist = std::max(nx_border, ny_border);
            if (border_dist > 0.70f) {
                const float t = std::clamp((border_dist - 0.70f) / 0.30f, 0.0f, 1.0f);
                const float smooth_t = t * t * (3.0f - 2.0f * t);
                w_obs *= (1.0f - 0.75f * smooth_t);
            }

            // Depth noise of monocular / ToF depth grows ~z^2: down-weight far
            // observations relative to close-range ones (full weight at <= 0.85 m).
            const float z_ratio = 0.85f / d;
            w_obs *= std::clamp(z_ratio * z_ratio, 0.12f, 1.0f);
            const float final_w = std::max(0.02f, w_obs * fw);
            weight_map[idx] = final_w;
            ++diag_valid_px;
            if (final_w < 0.15f) ++diag_low_w_px;
            if (d >= 2.0f) ++diag_far_px;
        }
    }

    // Collect newly allocated surface-band blocks plus existing allocated frustum
    // blocks (for free-space carving of transient foreground blobs without
    // allocating blocks in empty space).
    std::vector<std::pair<BlockCoord, Voxel*>> active_blocks;
    active_blocks.reserve(touched_blocks.size() + 64);
    for (const auto& bc : touched_blocks) {
        Voxel* voxels = GetOrAllocateBlock(bc);
        if (voxels != nullptr) {
            active_blocks.emplace_back(bc, voxels);
        }
    }

    const double half_diag = 0.5 * std::sqrt(3.0) * unit_len;
    for (const auto& kv : blocks_) {
        const BlockCoord& bc = kv.first;
        if (touched_blocks.find(bc) != touched_blocks.end()) {
            continue;
        }
        const Eigen::Vector3d c_w(
            (bc.x + 0.5) * unit_len,
            (bc.y + 0.5) * unit_len,
            (bc.z + 0.5) * unit_len);
        const Eigen::Vector3d c_c = R_cw * c_w + t_cw;
        if (c_c.z() + half_diag <= 0.05 || c_c.z() - half_diag >= 5.0) {
            continue;
        }
        const double z_safe = std::max(0.10, c_c.z());
        const double uc = c_c.x() * intrinsic.fx_ / z_safe + intrinsic.cx_;
        const double vc = c_c.y() * intrinsic.fy_ / z_safe + intrinsic.cy_;
        const double um = half_diag * intrinsic.fx_ / z_safe + 2.0;
        const double vm = half_diag * intrinsic.fy_ / z_safe + 2.0;
        if (uc + um < 0.0 || uc - um >= static_cast<double>(width) ||
            vc + vm < 0.0 || vc - vm >= static_cast<double>(height)) {
            continue;
        }
        active_blocks.emplace_back(bc, GetBlockPtr(kv.second));
    }

    size_t diag_carved_touched = 0;
    size_t diag_carved_erased = 0;

#pragma omp parallel for schedule(dynamic) reduction(+:diag_carved_touched, diag_carved_erased)
    for (int b_idx = 0; b_idx < static_cast<int>(active_blocks.size()); ++b_idx) {
        const BlockCoord bc = active_blocks[static_cast<size_t>(b_idx)].first;
        Voxel* voxels = active_blocks[static_cast<size_t>(b_idx)].second;
        const Eigen::Vector3d block_origin(
            bc.x * unit_len, bc.y * unit_len, bc.z * unit_len);

        for (int vz = 0; vz < res; ++vz) {
            for (int vy = 0; vy < res; ++vy) {
                for (int vx = 0; vx < res; ++vx) {
                    Eigen::Vector3d x_w = block_origin + Eigen::Vector3d(
                        (vx + 0.5) * voxel_length_,
                        (vy + 0.5) * voxel_length_,
                        (vz + 0.5) * voxel_length_);
                    Eigen::Vector3d x_c = R_cw * x_w + t_cw;
                    if (x_c.z() <= 0.05) continue;

                    const double uf = x_c.x() * intrinsic.fx_ / x_c.z() + intrinsic.cx_;
                    const double vf = x_c.y() * intrinsic.fy_ / x_c.z() + intrinsic.cy_;
                    const int u = static_cast<int>(std::round(uf));
                    const int v = static_cast<int>(std::round(vf));
                    if (u < 0 || u >= width || v < 0 || v >= height) continue;

                    const float d_nn = depth_data[v * width + u];
                    if (d_nn <= 0.05f) continue;

                    // Smoothness-guarded bilinear depth lookup to prevent staircase aliasing
                    // while avoiding foreground-background blending across depth discontinuities.
                    float d = d_nn;
                    const int u0 = static_cast<int>(std::floor(uf));
                    const int v0 = static_cast<int>(std::floor(vf));
                    if (u0 >= 0 && u0 + 1 < width && v0 >= 0 && v0 + 1 < height) {
                        const float d00 = depth_data[v0 * width + u0];
                        const float d01 = depth_data[v0 * width + (u0 + 1)];
                        const float d10 = depth_data[(v0 + 1) * width + u0];
                        const float d11 = depth_data[(v0 + 1) * width + (u0 + 1)];
                        if (d00 > 0.05f && d01 > 0.05f && d10 > 0.05f && d11 > 0.05f) {
                            const float d_min = std::min(std::min(d00, d01), std::min(d10, d11));
                            const float d_max = std::max(std::max(d00, d01), std::max(d10, d11));
                            if ((d_max - d_min) <= 0.03f * d_nn) {
                                const float tx = static_cast<float>(uf - u0);
                                const float ty = static_cast<float>(vf - v0);
                                d = (1.0f - ty) * ((1.0f - tx) * d00 + tx * d01) +
                                    ty * ((1.0f - tx) * d10 + tx * d11);
                            }
                        }
                    }

                    const double trunc_eff = compute_trunc(x_c.z());
                    const double sdf = static_cast<double>(d) - x_c.z();
                    if (sdf < -trunc_eff) continue;

                    Voxel& vox = voxels[(vz * res + vy) * res + vx];
                    // Free-space carving only updates previously observed occupied voxels
                    if (sdf > trunc_eff && vox.weight_q == 0) {
                        continue;
                    }

                    const float tsdf_val = static_cast<float>(std::min(1.0, sdf / trunc_eff));
                    const float w_obs = weight_map[static_cast<size_t>(v * width + u)];
                    if (w_obs <= 0.0f) continue;
                    float w_eff = w_obs;
                    if (sdf > trunc_eff) {
                        const float r_surf = 0.85f / std::max(0.10f, d);
                        const float wz_surf = std::clamp(r_surf * r_surf, 0.12f, 1.0f);
                        const float r_vox = 0.85f / std::max(0.10f, static_cast<float>(x_c.z()));
                        const float wz_vox = std::clamp(r_vox * r_vox, 0.12f, 1.0f);
                        w_eff = std::min(fw, w_obs * (wz_vox / wz_surf));
                    }

                    const float old_w = vox.Weight();
                    const float old_tsdf = vox.Tsdf();
                    const float w_new = std::min(old_w + w_eff, 100.0f);
                    const float new_tsdf = (old_tsdf * old_w + tsdf_val * w_eff) / (old_w + w_eff);
                    if (sdf > trunc_eff) {
                        ++diag_carved_touched;
                        if (old_tsdf < 0.0f && new_tsdf >= 0.0f) {
                            ++diag_carved_erased;
                        }
                    }
                    vox.SetTsdf(new_tsdf);
                    const double color_trunc = std::min(trunc_eff, 2.0 * sdf_trunc_);
                    if (color_data && color_type_ == TSDFVolumeColorType::RGB8 &&
                        std::abs(sdf) <= color_trunc) {
                        // Track color_weight independently from TSDF weight (so free-space carving
                        // never dilutes color) and weight near-surface rays highest to limit color bleed.
                        const float norm_sdf = static_cast<float>(sdf / color_trunc);
                        const float w_band = std::exp(-3.5f * norm_sdf * norm_sdf);
                        const float w_col = w_obs * w_band;
                        if (w_col > 1e-4f) {
                            const float uf_c = std::clamp(static_cast<float>(uf), 0.0f, static_cast<float>(width - 1));
                            const float vf_c = std::clamp(static_cast<float>(vf), 0.0f, static_cast<float>(height - 1));
                            const int cu0 = static_cast<int>(std::floor(uf_c));
                            const int cv0 = static_cast<int>(std::floor(vf_c));
                            const int cu1 = std::min(cu0 + 1, width - 1);
                            const int cv1 = std::min(cv0 + 1, height - 1);
                            const float tx_c = uf_c - static_cast<float>(cu0);
                            const float ty_c = vf_c - static_cast<float>(cv0);
                            const float cw00 = (1.0f - tx_c) * (1.0f - ty_c);
                            const float cw01 = tx_c * (1.0f - ty_c);
                            const float cw10 = (1.0f - tx_c) * ty_c;
                            const float cw11 = tx_c * ty_c;
                            const uint8_t* p00 = color_data + (cv0 * width + cu0) * 3;
                            const uint8_t* p01 = color_data + (cv0 * width + cu1) * 3;
                            const uint8_t* p10 = color_data + (cv1 * width + cu0) * 3;
                            const uint8_t* p11 = color_data + (cv1 * width + cu1) * 3;
                            Eigen::Vector3f c_obs(
                                (cw00 * p00[0] + cw01 * p01[0] + cw10 * p10[0] + cw11 * p11[0]) / 255.0f,
                                (cw00 * p00[1] + cw01 * p01[1] + cw10 * p10[1] + cw11 * p11[1]) / 255.0f,
                                (cw00 * p00[2] + cw01 * p01[2] + cw10 * p10[2] + cw11 * p11[2]) / 255.0f);
                            const float old_cw = vox.ColorWeight();
                            const float cw_sum = old_cw + w_col;
                            vox.SetColor((vox.Color() * old_cw + c_obs * w_col) / cw_sum);
                            vox.SetColorWeight(std::min(cw_sum, 100.0f));
                        }
                    }
                    vox.SetWeight(w_new);
                }
            }
        }
    }

    last_integration_diag_.valid_depth_px = diag_valid_px;
    last_integration_diag_.low_weight_px = diag_low_w_px;
    last_integration_diag_.far_depth_px = diag_far_px;
    last_integration_diag_.carved_touched_voxels = diag_carved_touched;
    last_integration_diag_.carved_erased_voxels = diag_carved_erased;
}

bool ScalableTSDFVolume::QueryVoxelAtWorldPoint(
    const Eigen::Vector3d& p_w,
    float& out_tsdf,
    float& out_weight,
    Eigen::Vector3f* out_color) const {
    const int res = volume_unit_resolution_;
    const double unit_len = voxel_length_ * res;
    const BlockCoord bc{
        static_cast<int>(std::floor(p_w.x() / unit_len)),
        static_cast<int>(std::floor(p_w.y() / unit_len)),
        static_cast<int>(std::floor(p_w.z() / unit_len))
    };

    auto it = blocks_.find(bc);
    if (it == blocks_.end()) {
        return false;
    }

    const Eigen::Vector3d local = p_w - Eigen::Vector3d(bc.x * unit_len, bc.y * unit_len, bc.z * unit_len);
    const int vx = std::clamp(static_cast<int>(std::floor(local.x() / voxel_length_)), 0, res - 1);
    const int vy = std::clamp(static_cast<int>(std::floor(local.y() / voxel_length_)), 0, res - 1);
    const int vz = std::clamp(static_cast<int>(std::floor(local.z() / voxel_length_)), 0, res - 1);

    const Voxel& vox = GetBlockPtr(it->second)[static_cast<size_t>((vz * res + vy) * res + vx)];
    if (vox.weight_q == 0) {
        return false;
    }

    out_tsdf = vox.Tsdf();
    out_weight = vox.Weight();
    if (out_color != nullptr) {
        *out_color = vox.Color();
    }
    return true;
}

namespace {

// Paul Bourke Marching Cubes 256-entry edge and triangle lookup tables.
// Corners: 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0),
//          4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1).
// Edges:   0:(0,1), 1:(1,2), 2:(2,3), 3:(3,0), 4:(4,5), 5:(5,6),
//          6:(6,7), 7:(7,4), 8:(0,4), 9:(1,5), 10:(2,6), 11:(3,7).
static constexpr int kMcEdgeTable[256] = {
    0x0  , 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
    0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    0x190, 0x99 , 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
    0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
    0x230, 0x339, 0x33 , 0x13a, 0x636, 0x73f, 0x435, 0x53c,
    0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
    0x3a0, 0x2a9, 0x1a3, 0xaa , 0x7a6, 0x6af, 0x5a5, 0x4ac,
    0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
    0x460, 0x569, 0x663, 0x76a, 0x66 , 0x16f, 0x265, 0x36c,
    0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
    0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0xff , 0x3f5, 0x2fc,
    0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
    0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55 , 0x15c,
    0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
    0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc ,
    0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
    0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc,
    0xcc , 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
    0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c,
    0x15c, 0x55 , 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
    0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
    0x2fc, 0x3f5, 0xff , 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
    0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c,
    0x36c, 0x265, 0x16f, 0x66 , 0x76a, 0x663, 0x569, 0x460,
    0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac,
    0x4ac, 0x5a5, 0x6af, 0x7a6, 0xaa , 0x1a3, 0x2a9, 0x3a0,
    0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
    0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33 , 0x339, 0x230,
    0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c,
    0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x99 , 0x190,
    0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c,
    0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x0
};

static constexpr int8_t kMcTriTable[256][16] = {
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1},
    {3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1},
    {3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    {3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1},
    {9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
    {2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1},
    {8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
    {4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1},
    {3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1},
    {1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1},
    {4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1},
    {4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
    {5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1},
    {2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1},
    {9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
    {0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
    {2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1},
    {10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1},
    {5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1},
    {5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1},
    {9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1},
    {1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1},
    {10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1},
    {8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1},
    {2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1},
    {7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1},
    {2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1},
    {11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1},
    {5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1},
    {11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1},
    {11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1},
    {9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1},
    {2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1},
    {6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1},
    {3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1},
    {6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
    {10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1},
    {6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1},
    {8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1},
    {7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1},
    {3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
    {5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1},
    {0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1},
    {9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1},
    {8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1},
    {5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1},
    {0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1},
    {6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1},
    {10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1},
    {10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1},
    {8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1},
    {1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1},
    {0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1},
    {10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1},
    {3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1},
    {6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1},
    {9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1},
    {8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1},
    {3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1},
    {6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1},
    {0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1},
    {10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1},
    {10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1},
    {2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1},
    {7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1},
    {7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1},
    {2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1},
    {1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1},
    {11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1},
    {8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1},
    {0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1},
    {7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
    {10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
    {2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
    {6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1},
    {7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1},
    {2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1},
    {1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1},
    {10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1},
    {10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1},
    {0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1},
    {7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1},
    {6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1},
    {8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1},
    {9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1},
    {6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1},
    {4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1},
    {10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1},
    {8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1},
    {0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1},
    {1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1},
    {8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1},
    {10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1},
    {4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1},
    {10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
    {5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
    {11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1},
    {9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
    {6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1},
    {7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1},
    {3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1},
    {7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1},
    {3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1},
    {6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1},
    {9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1},
    {1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1},
    {4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1},
    {7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1},
    {6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1},
    {3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1},
    {0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1},
    {6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1},
    {0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1},
    {11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1},
    {6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1},
    {5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1},
    {9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1},
    {1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1},
    {1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1},
    {10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1},
    {0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1},
    {5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1},
    {10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1},
    {11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1},
    {9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1},
    {7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1},
    {2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1},
    {8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1},
    {9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1},
    {9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1},
    {1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1},
    {9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1},
    {9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1},
    {5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1},
    {0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1},
    {10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1},
    {2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1},
    {0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1},
    {0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1},
    {9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1},
    {5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1},
    {3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1},
    {5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1},
    {8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1},
    {0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1},
    {9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    {0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1},
    {1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1},
    {3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1},
    {4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1},
    {9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1},
    {11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1},
    {11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1},
    {2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1},
    {9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1},
    {3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1},
    {1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1},
    {4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1},
    {4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1},
    {0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1},
    {3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1},
    {3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1},
    {0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1},
    {9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1},
    {1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
    {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}
};

}  // namespace

std::shared_ptr<geometry::TriangleMesh> ScalableTSDFVolume::ExtractTriangleMesh(
    MeshExtractionMethod method,
    float min_voxel_weight,
    int voxel_stride) {
    auto mesh = std::make_shared<geometry::TriangleMesh>();
    const int res = volume_unit_resolution_;

    auto floor_div = [](int a, int b) {
        int d = a / b;
        int r = a % b;
        if (r != 0 && ((a < 0) ^ (b < 0))) --d;
        return d;
    };

    const float kMinExtractVoxelWeight = min_voxel_weight;
    ExtractionDiag extract_diag{};
    extract_diag.min_voxel_weight = kMinExtractVoxelWeight;
    auto get_voxel = [&](int gx, int gy, int gz) -> const Voxel* {
        const int bx = floor_div(gx, res);
        const int by = floor_div(gy, res);
        const int bz = floor_div(gz, res);
        auto it = blocks_.find(BlockCoord{bx, by, bz});
        if (it == blocks_.end()) return nullptr;
        const int lx = gx - bx * res;
        const int ly = gy - by * res;
        const int lz = gz - bz * res;
        const Voxel& v = GetBlockPtr(it->second)[static_cast<size_t>((lz * res + ly) * res + lx)];
        return (v.Weight() >= kMinExtractVoxelWeight) ? &v : nullptr;
    };

    if (method == MeshExtractionMethod::MarchingCubes) {
        constexpr int kCornerOffsets[8][3] = {
            {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
            {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
        };
        constexpr int kEdgeCorners[12][2] = {
            {0, 1}, {1, 2}, {2, 3}, {3, 0},
            {4, 5}, {5, 6}, {6, 7}, {7, 4},
            {0, 4}, {1, 5}, {2, 6}, {3, 7}
        };
        // Canonical edge key: base voxel coord + axis (0:+X, 1:+Y, 2:+Z)
        constexpr int kEdgeBaseCorner[12] = {0, 1, 3, 0, 4, 5, 7, 4, 0, 1, 2, 3};
        constexpr int kEdgeAxis[12]       = {0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2};

        struct EdgeKey {
            int x, y, z, axis;
            bool operator==(const EdgeKey& o) const noexcept {
                return x == o.x && y == o.y && z == o.z && axis == o.axis;
            }
        };
        struct EdgeKeyHash {
            size_t operator()(const EdgeKey& k) const noexcept {
                const uint64_t h =
                    (static_cast<uint64_t>(k.x) * 73856093ULL) ^
                    (static_cast<uint64_t>(k.y) * 19349663ULL) ^
                    (static_cast<uint64_t>(k.z) * 83492791ULL) ^
                    (static_cast<uint64_t>(k.axis) * 2654435761ULL);
                return static_cast<size_t>(h);
            }
        };

        std::unordered_map<EdgeKey, int, EdgeKeyHash> edge_to_vertex;

        for (const auto& kv : blocks_) {
            const BlockCoord& bc = kv.first;
            const Voxel* voxels = GetBlockPtr(kv.second);

            const int base_gx = bc.x * res;
            const int base_gy = bc.y * res;
            const int base_gz = bc.z * res;

            for (int vz = 0; vz < res; ++vz) {
                for (int vy = 0; vy < res; ++vy) {
                    for (int vx = 0; vx < res; ++vx) {
                        const Voxel& v0 = voxels[static_cast<size_t>((vz * res + vy) * res + vx)];
                        if (v0.weight_q == 0) continue;
                        if (v0.Weight() < kMinExtractVoxelWeight) {
                            ++extract_diag.voxels_below_min_weight;
                            continue;
                        }
                        ++extract_diag.voxels_above_min_weight;

                        const int gx = base_gx + vx;
                        const int gy = base_gy + vy;
                        const int gz = base_gz + vz;

                        const Voxel* corners[8];
                        corners[0] = &v0;
                        bool all_valid = true;
                        for (int c = 1; c < 8; ++c) {
                            const int nvx = vx + kCornerOffsets[c][0];
                            const int nvy = vy + kCornerOffsets[c][1];
                            const int nvz = vz + kCornerOffsets[c][2];
                            if (nvx < res && nvy < res && nvz < res) {
                                const Voxel& cand = voxels[static_cast<size_t>((nvz * res + nvy) * res + nvx)];
                                corners[c] = (cand.Weight() >= kMinExtractVoxelWeight) ? &cand : nullptr;
                            } else {
                                corners[c] = get_voxel(
                                    gx + kCornerOffsets[c][0],
                                    gy + kCornerOffsets[c][1],
                                    gz + kCornerOffsets[c][2]);
                            }
                            if (corners[c] == nullptr) {
                                all_valid = false;
                                break;
                            }
                        }
                        if (!all_valid) {
                            if (std::abs(v0.Tsdf()) < 0.6f) {
                                ++extract_diag.surface_cells_skipped_low_weight;
                            }
                            continue;
                        }

                        int cube_index = 0;
                        for (int c = 0; c < 8; ++c) {
                            if (corners[c]->tsdf_q < 0) {
                                cube_index |= (1 << c);
                            }
                        }
                        const int edge_mask = kMcEdgeTable[cube_index];
                        if (edge_mask == 0) continue;

                        int vert_indices[12];
                        for (int e = 0; e < 12; ++e) {
                            if ((edge_mask & (1 << e)) == 0) continue;
                            const int bc_idx = kEdgeBaseCorner[e];
                            const EdgeKey ekey{
                                gx + kCornerOffsets[bc_idx][0],
                                gy + kCornerOffsets[bc_idx][1],
                                gz + kCornerOffsets[bc_idx][2],
                                kEdgeAxis[e]};
                            auto it = edge_to_vertex.find(ekey);
                            if (it != edge_to_vertex.end()) {
                                vert_indices[e] = it->second;
                                continue;
                            }

                            const int ca = kEdgeCorners[e][0];
                            const int cb = kEdgeCorners[e][1];
                            const Voxel& va = *corners[ca];
                            const Voxel& vb = *corners[cb];
                            const float ta = va.Tsdf();
                            const float tb = vb.Tsdf();
                            const double denom = static_cast<double>(tb - ta);
                            const double mu = (std::abs(denom) > 1e-6)
                                ? std::clamp(static_cast<double>(-ta) / denom, 0.0, 1.0)
                                : 0.5;

                            const Eigen::Vector3d pa(
                                (gx + kCornerOffsets[ca][0] + 0.5) * voxel_length_,
                                (gy + kCornerOffsets[ca][1] + 0.5) * voxel_length_,
                                (gz + kCornerOffsets[ca][2] + 0.5) * voxel_length_);
                            const Eigen::Vector3d pb(
                                (gx + kCornerOffsets[cb][0] + 0.5) * voxel_length_,
                                (gy + kCornerOffsets[cb][1] + 0.5) * voxel_length_,
                                (gz + kCornerOffsets[cb][2] + 0.5) * voxel_length_);
                            const Eigen::Vector3d pos = pa + mu * (pb - pa);

                            Eigen::Vector3d col;
                            if (va.color_weight_q > 0 && vb.color_weight_q > 0) {
                                const Eigen::Vector3f ca_col = va.Color();
                                const Eigen::Vector3f cb_col = vb.Color();
                                col = (ca_col + static_cast<float>(mu) * (cb_col - ca_col)).cast<double>();
                            } else if (va.color_weight_q > 0) {
                                col = va.Color().cast<double>();
                            } else {
                                col = vb.Color().cast<double>();
                            }

                            const int v_idx = static_cast<int>(mesh->vertices_.size());
                            mesh->vertices_.push_back(pos);
                            mesh->vertex_colors_.push_back(col);
                            edge_to_vertex.emplace(ekey, v_idx);
                            vert_indices[e] = v_idx;
                        }

                        // Reverse Bourke winding (v0, v2, v1) so normals point outward
                        // when bit c is set for inside (tsdf < 0).
                        for (int t = 0; kMcTriTable[cube_index][t] != -1; t += 3) {
                            const int i0 = vert_indices[kMcTriTable[cube_index][t + 0]];
                            const int i1 = vert_indices[kMcTriTable[cube_index][t + 1]];
                            const int i2 = vert_indices[kMcTriTable[cube_index][t + 2]];
                            if (i0 != i1 && i1 != i2 && i2 != i0) {
                                mesh->triangles_.emplace_back(i0, i2, i1);
                            }
                        }
                    }
                }
            }
        }

        last_extraction_diag_ = extract_diag;
        mesh->ComputeVertexNormals();
        return mesh;
    }

    struct DualCellAccum {
        Eigen::Vector3d pos_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d col_sum = Eigen::Vector3d::Zero();
        int count = 0;
        int vertex_idx = -1;
    };

    struct CrossingQuad {
        BlockCoord cells[4];
        bool flip_winding = false;
    };

    std::unordered_map<BlockCoord, DualCellAccum, BlockCoordHash> dual_cells;
    std::vector<CrossingQuad> quads;

    int stride = std::max(1, voxel_stride);
    while (stride > 1 && (res % stride) != 0) {
        --stride;
    }

    const int nbrs[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    for (const auto& kv : blocks_) {
        const BlockCoord& bc = kv.first;
        const Voxel* voxels = GetBlockPtr(kv.second);

        const int base_gx = bc.x * res;
        const int base_gy = bc.y * res;
        const int base_gz = bc.z * res;

        for (int vz = 0; vz < res; vz += stride) {
            for (int vy = 0; vy < res; vy += stride) {
                for (int vx = 0; vx < res; vx += stride) {
                    const Voxel& v0 = voxels[static_cast<size_t>((vz * res + vy) * res + vx)];
                    if (v0.weight_q == 0) continue;
                    if (v0.Weight() < kMinExtractVoxelWeight) {
                        ++extract_diag.voxels_below_min_weight;
                        continue;
                    }
                    ++extract_diag.voxels_above_min_weight;

                    const int gx = base_gx + vx;
                    const int gy = base_gy + vy;
                    const int gz = base_gz + vz;
                    const int cx = floor_div(gx, stride);
                    const int cy = floor_div(gy, stride);
                    const int cz = floor_div(gz, stride);

                    for (int axis = 0; axis < 3; ++axis) {
                        const int nvx = vx + stride * nbrs[axis][0];
                        const int nvy = vy + stride * nbrs[axis][1];
                        const int nvz = vz + stride * nbrs[axis][2];
                        const int ngx = base_gx + nvx;
                        const int ngy = base_gy + nvy;
                        const int ngz = base_gz + nvz;

                        const Voxel* v1_ptr = nullptr;
                        if (nvx >= 0 && nvx < res && nvy >= 0 && nvy < res && nvz >= 0 && nvz < res) {
                            const Voxel& cand = voxels[static_cast<size_t>((nvz * res + nvy) * res + nvx)];
                            if (cand.Weight() >= kMinExtractVoxelWeight) {
                                v1_ptr = &cand;
                            }
                        } else {
                            v1_ptr = get_voxel(ngx, ngy, ngz);
                        }
                        if (v1_ptr == nullptr) {
                            if (std::abs(v0.Tsdf()) < 0.6f) {
                                ++extract_diag.surface_cells_skipped_low_weight;
                            }
                            continue;
                        }
                        const Voxel& v1 = *v1_ptr;

                        if ((v0.tsdf_q < 0 && v1.tsdf_q >= 0) ||
                            (v0.tsdf_q >= 0 && v1.tsdf_q < 0)) {
                            const float t0 = v0.Tsdf();
                            const float t1 = v1.Tsdf();
                            const double denom = static_cast<double>(t1 - t0);
                            const double mu = (std::abs(denom) > 1e-6)
                                ? std::clamp(static_cast<double>(-t0) / denom, 0.0, 1.0)
                                : 0.5;

                            const Eigen::Vector3d p0(
                                (gx + 0.5) * voxel_length_,
                                (gy + 0.5) * voxel_length_,
                                (gz + 0.5) * voxel_length_);
                            const Eigen::Vector3d p1(
                                (ngx + 0.5) * voxel_length_,
                                (ngy + 0.5) * voxel_length_,
                                (ngz + 0.5) * voxel_length_);
                            const Eigen::Vector3d crossing_pos = p0 + mu * (p1 - p0);
                            Eigen::Vector3d crossing_col;
                            if (v0.color_weight_q > 0 && v1.color_weight_q > 0) {
                                const Eigen::Vector3f c0 = v0.Color();
                                const Eigen::Vector3f c1 = v1.Color();
                                crossing_col =
                                    (c0 + static_cast<float>(mu) * (c1 - c0)).cast<double>();
                            } else if (v0.color_weight_q > 0) {
                                crossing_col = v0.Color().cast<double>();
                            } else {
                                crossing_col = v1.Color().cast<double>();
                            }

                            CrossingQuad quad;
                            quad.flip_winding = (v0.tsdf_q >= 0);
                            if (axis == 0) {
                                quad.cells[0] = {cx, cy - 1, cz - 1};
                                quad.cells[1] = {cx, cy, cz - 1};
                                quad.cells[2] = {cx, cy, cz};
                                quad.cells[3] = {cx, cy - 1, cz};
                            } else if (axis == 1) {
                                quad.cells[0] = {cx - 1, cy, cz - 1};
                                quad.cells[1] = {cx - 1, cy, cz};
                                quad.cells[2] = {cx, cy, cz};
                                quad.cells[3] = {cx, cy, cz - 1};
                            } else {
                                quad.cells[0] = {cx - 1, cy - 1, cz};
                                quad.cells[1] = {cx, cy - 1, cz};
                                quad.cells[2] = {cx, cy, cz};
                                quad.cells[3] = {cx - 1, cy, cz};
                            }

                            for (int c = 0; c < 4; ++c) {
                                DualCellAccum& cell = dual_cells[quad.cells[c]];
                                cell.pos_sum += crossing_pos;
                                cell.col_sum += crossing_col;
                                cell.count += 1;
                            }
                            quads.push_back(quad);
                        }
                    }
                }
            }
        }
    }

    mesh->vertices_.reserve(dual_cells.size());
    mesh->vertex_colors_.reserve(dual_cells.size());
    for (auto& kv : dual_cells) {
        DualCellAccum& cell = kv.second;
        cell.vertex_idx = static_cast<int>(mesh->vertices_.size());
        const double inv_count = 1.0 / static_cast<double>(std::max(1, cell.count));
        mesh->vertices_.push_back(cell.pos_sum * inv_count);
        mesh->vertex_colors_.push_back(cell.col_sum * inv_count);
    }

    mesh->triangles_.reserve(quads.size() * 2);
    for (const auto& q : quads) {
        const int i0 = dual_cells[q.cells[0]].vertex_idx;
        const int i1 = dual_cells[q.cells[1]].vertex_idx;
        const int i2 = dual_cells[q.cells[2]].vertex_idx;
        const int i3 = dual_cells[q.cells[3]].vertex_idx;
        if (!q.flip_winding) {
            mesh->triangles_.emplace_back(i0, i1, i2);
            mesh->triangles_.emplace_back(i0, i2, i3);
        } else {
            mesh->triangles_.emplace_back(i0, i2, i1);
            mesh->triangles_.emplace_back(i0, i3, i2);
        }
    }

    last_extraction_diag_ = extract_diag;
    mesh->ComputeVertexNormals();
    return mesh;
}

size_t ScalableTSDFVolume::ActiveVoxelCount(float min_weight) const {
    size_t count = 0;
    for (const auto& kv : blocks_) {
        const Voxel* voxels = GetBlockPtr(kv.second);
        for (size_t i = 0; i < voxels_per_block_; ++i) {
            if (voxels[i].Weight() > min_weight) {
                ++count;
            }
        }
    }
    return count;
}

std::shared_ptr<geometry::TriangleMesh> ScalableTSDFVolume::ExtractVoxelMesh(float min_weight) const {
    auto mesh = std::make_shared<geometry::TriangleMesh>();
    const int res = volume_unit_resolution_;
    const double unit_len = voxel_length_ * res;
    const double h = voxel_length_ * 0.5;

    const size_t active_voxels = ActiveVoxelCount(min_weight);
    if (active_voxels == 0) {
        return mesh;
    }

    mesh->vertices_.reserve(active_voxels * 8);
    mesh->vertex_colors_.reserve(active_voxels * 8);
    mesh->triangles_.reserve(active_voxels * 12);

    for (const auto& kv : blocks_) {
        const BlockCoord& bc = kv.first;
        const Voxel* voxels = GetBlockPtr(kv.second);

        const Eigen::Vector3d block_origin(
            bc.x * unit_len, bc.y * unit_len, bc.z * unit_len);

        for (int vz = 0; vz < res; ++vz) {
            for (int vy = 0; vy < res; ++vy) {
                for (int vx = 0; vx < res; ++vx) {
                    const Voxel& vox = voxels[static_cast<size_t>((vz * res + vy) * res + vx)];
                    if (vox.Weight() <= min_weight) continue;

                    const Eigen::Vector3d center = block_origin + Eigen::Vector3d(
                        (vx + 0.5) * voxel_length_,
                        (vy + 0.5) * voxel_length_,
                        (vz + 0.5) * voxel_length_);

                    const int b = static_cast<int>(mesh->vertices_.size());

                    mesh->vertices_.push_back(center + Eigen::Vector3d(-h, -h, -h));
                    mesh->vertices_.push_back(center + Eigen::Vector3d( h, -h, -h));
                    mesh->vertices_.push_back(center + Eigen::Vector3d( h,  h, -h));
                    mesh->vertices_.push_back(center + Eigen::Vector3d(-h,  h, -h));
                    mesh->vertices_.push_back(center + Eigen::Vector3d(-h, -h,  h));
                    mesh->vertices_.push_back(center + Eigen::Vector3d( h, -h,  h));
                    mesh->vertices_.push_back(center + Eigen::Vector3d( h,  h,  h));
                    mesh->vertices_.push_back(center + Eigen::Vector3d(-h,  h,  h));

                    Eigen::Vector3d col = vox.Color().cast<double>();
                    if (col.isZero()) {
                        const float tsdf_val = vox.Tsdf();
                        if (tsdf_val < 0.0f) {
                            const double t = std::clamp(static_cast<double>(-tsdf_val), 0.0, 1.0);
                            col = Eigen::Vector3d(0.8 * t + 0.2, 0.2, 0.2);
                        } else {
                            const double t = std::clamp(static_cast<double>(tsdf_val), 0.0, 1.0);
                            col = Eigen::Vector3d(0.2, 0.2, 0.8 * t + 0.2);
                        }
                    }
                    for (int k = 0; k < 8; ++k) {
                        mesh->vertex_colors_.push_back(col);
                    }

                    // -Z back face
                    mesh->triangles_.emplace_back(b + 0, b + 2, b + 1);
                    mesh->triangles_.emplace_back(b + 0, b + 3, b + 2);
                    // +Z front face
                    mesh->triangles_.emplace_back(b + 4, b + 5, b + 6);
                    mesh->triangles_.emplace_back(b + 4, b + 6, b + 7);
                    // -Y bottom face
                    mesh->triangles_.emplace_back(b + 0, b + 1, b + 5);
                    mesh->triangles_.emplace_back(b + 0, b + 5, b + 4);
                    // +Y top face
                    mesh->triangles_.emplace_back(b + 3, b + 6, b + 2);
                    mesh->triangles_.emplace_back(b + 3, b + 7, b + 6);
                    // -X left face
                    mesh->triangles_.emplace_back(b + 0, b + 4, b + 7);
                    mesh->triangles_.emplace_back(b + 0, b + 7, b + 3);
                    // +X right face
                    mesh->triangles_.emplace_back(b + 1, b + 2, b + 6);
                    mesh->triangles_.emplace_back(b + 1, b + 6, b + 5);
                }
            }
        }
    }

    mesh->ComputeVertexNormals();
    return mesh;
}

} // namespace integration
} // namespace pipelines

namespace io {

bool WriteTriangleMesh(
    const std::string& filename,
    const geometry::TriangleMesh& mesh,
    bool /*write_ascii*/,
    bool /*compressed*/,
    bool write_vertex_normals,
    bool write_vertex_colors,
    bool /*write_triangle_uvs*/,
    bool /*print_progress*/,
    bool double_sided) {
    if (mesh.vertices_.empty() || mesh.triangles_.empty()) return false;

    if (filename.size() >= 4 && filename.substr(filename.size() - 4) == ".obj") {
        std::ofstream ofs(filename);
        if (!ofs.is_open()) return false;
        ofs << "# PocketScan Open3D Export\n";
        const bool has_colors = write_vertex_colors && (mesh.vertex_colors_.size() == mesh.vertices_.size());
        for (size_t i = 0; i < mesh.vertices_.size(); ++i) {
            const auto& v = mesh.vertices_[i];
            ofs << "v " << v.x() << " " << v.y() << " " << v.z();
            if (has_colors) {
                const auto& c = mesh.vertex_colors_[i];
                ofs << " " << c.x() << " " << c.y() << " " << c.z();
            }
            ofs << "\n";
        }
        const bool has_normals = write_vertex_normals && (mesh.vertex_normals_.size() == mesh.vertices_.size());
        if (has_normals) {
            for (const auto& n : mesh.vertex_normals_) {
                ofs << "vn " << n.x() << " " << n.y() << " " << n.z() << "\n";
            }
        }
        for (const auto& t : mesh.triangles_) {
            int i0 = t.x() + 1, i1 = t.y() + 1, i2 = t.z() + 1;
            if (has_normals) {
                ofs << "f " << i0 << "//" << i0 << " " << i1 << "//" << i1 << " " << i2 << "//" << i2 << "\n";
            } else {
                ofs << "f " << i0 << " " << i1 << " " << i2 << "\n";
            }
        }
        return true;
    }

    // Binary glTF 2.0 (.glb) writer with POSITION, NORMAL, and COLOR_0 support
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs.is_open()) return false;

    const size_t n_verts = mesh.vertices_.size();
    const size_t n_tris = mesh.triangles_.size();
    const bool has_normals = write_vertex_normals && (mesh.vertex_normals_.size() == n_verts);
    const bool has_colors = write_vertex_colors && (mesh.vertex_colors_.size() == n_verts);

    std::vector<float> pos_buf(n_verts * 3);
    Eigen::Vector3f min_p(1e9f, 1e9f, 1e9f), max_p(-1e9f, -1e9f, -1e9f);
    for (size_t i = 0; i < n_verts; ++i) {
        Eigen::Vector3f p = mesh.vertices_[i].cast<float>();
        pos_buf[i * 3 + 0] = p.x();
        pos_buf[i * 3 + 1] = p.y();
        pos_buf[i * 3 + 2] = p.z();
        min_p = min_p.cwiseMin(p);
        max_p = max_p.cwiseMax(p);
    }

    std::vector<float> norm_buf;
    if (has_normals) {
        norm_buf.resize(n_verts * 3);
        for (size_t i = 0; i < n_verts; ++i) {
            Eigen::Vector3f n = mesh.vertex_normals_[i].cast<float>();
            const float len = n.norm();
            if (len > 1e-6f) {
                n /= len;
            } else {
                n = Eigen::Vector3f(0.0f, 1.0f, 0.0f);
            }
            norm_buf[i * 3 + 0] = n.x();
            norm_buf[i * 3 + 1] = n.y();
            norm_buf[i * 3 + 2] = n.z();
        }
    }

    std::vector<float> col_buf;
    if (has_colors) {
        col_buf.resize(n_verts * 3);
        auto srgb_to_linear = [](float c) -> float {
            c = std::clamp(c, 0.0f, 1.0f);
            return (c <= 0.04045f)
                       ? (c / 12.92f)
                       : std::pow((c + 0.055f) / 1.055f, 2.4f);
        };
        for (size_t i = 0; i < n_verts; ++i) {
            Eigen::Vector3f c = mesh.vertex_colors_[i].cast<float>();
            col_buf[i * 3 + 0] = srgb_to_linear(c.x());
            col_buf[i * 3 + 1] = srgb_to_linear(c.y());
            col_buf[i * 3 + 2] = srgb_to_linear(c.z());
        }
    }

    std::vector<uint32_t> idx_buf(n_tris * 3);
    for (size_t i = 0; i < n_tris; ++i) {
        idx_buf[i * 3 + 0] = static_cast<uint32_t>(mesh.triangles_[i].x());
        idx_buf[i * 3 + 1] = static_cast<uint32_t>(mesh.triangles_[i].y());
        idx_buf[i * 3 + 2] = static_cast<uint32_t>(mesh.triangles_[i].z());
    }

    const size_t pos_bytes = pos_buf.size() * sizeof(float);
    const size_t norm_bytes = norm_buf.size() * sizeof(float);
    const size_t col_bytes = col_buf.size() * sizeof(float);
    const size_t idx_bytes = idx_buf.size() * sizeof(uint32_t);
    const size_t bin_bytes = pos_bytes + norm_bytes + col_bytes + idx_bytes;

    // Build dynamic bufferViews, accessors, and primitive attributes
    std::string attrs_json = "\"POSITION\":0";
    std::string views_json =
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":" + std::to_string(pos_bytes) + ",\"target\":34962}";
    std::string accessors_json =
        "{\"bufferView\":0,\"componentType\":5126,\"count\":" + std::to_string(n_verts) + ",\"type\":\"VEC3\","
        "\"min\":[" + std::to_string(min_p.x()) + "," + std::to_string(min_p.y()) + "," + std::to_string(min_p.z()) + "],"
        "\"max\":[" + std::to_string(max_p.x()) + "," + std::to_string(max_p.y()) + "," + std::to_string(max_p.z()) + "]}";

    size_t current_offset = pos_bytes;
    int next_view_idx = 1;

    if (has_normals) {
        attrs_json += ",\"NORMAL\":" + std::to_string(next_view_idx);
        views_json +=
            ",{\"buffer\":0,\"byteOffset\":" + std::to_string(current_offset) +
            ",\"byteLength\":" + std::to_string(norm_bytes) + ",\"target\":34962}";
        accessors_json +=
            ",{\"bufferView\":" + std::to_string(next_view_idx) +
            ",\"componentType\":5126,\"count\":" + std::to_string(n_verts) + ",\"type\":\"VEC3\"}";
        current_offset += norm_bytes;
        ++next_view_idx;
    }

    if (has_colors) {
        attrs_json += ",\"COLOR_0\":" + std::to_string(next_view_idx);
        views_json +=
            ",{\"buffer\":0,\"byteOffset\":" + std::to_string(current_offset) +
            ",\"byteLength\":" + std::to_string(col_bytes) + ",\"target\":34962}";
        accessors_json +=
            ",{\"bufferView\":" + std::to_string(next_view_idx) +
            ",\"componentType\":5126,\"count\":" + std::to_string(n_verts) + ",\"type\":\"VEC3\"}";
        current_offset += col_bytes;
        ++next_view_idx;
    }

    const int indices_accessor_idx = next_view_idx;
    views_json +=
        ",{\"buffer\":0,\"byteOffset\":" + std::to_string(current_offset) +
        ",\"byteLength\":" + std::to_string(idx_bytes) + ",\"target\":34963}";
    accessors_json +=
        ",{\"bufferView\":" + std::to_string(indices_accessor_idx) +
        ",\"componentType\":5125,\"count\":" + std::to_string(n_tris * 3) + ",\"type\":\"SCALAR\"}";

    const std::string double_sided_str = double_sided ? "true" : "false";
    std::string json =
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"PocketScan\"},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
        "\"nodes\":[{\"mesh\":0}],"
        "\"materials\":[{\"doubleSided\":" + double_sided_str + ",\"pbrMetallicRoughness\":{\"baseColorFactor\":[1.0,1.0,1.0,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.85}}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{" + attrs_json + "},\"indices\":" + std::to_string(indices_accessor_idx) + ",\"material\":0}]}],"
        "\"buffers\":[{\"byteLength\":" + std::to_string(bin_bytes) + "}],"
        "\"bufferViews\":[" + views_json + "],"
        "\"accessors\":[" + accessors_json + "]}";
    while (json.size() % 4 != 0) json.push_back(' ');

    const uint32_t magic = 0x46546C67; // "glTF"
    const uint32_t version = 2;
    const uint32_t total_len = static_cast<uint32_t>(12 + 8 + json.size() + 8 + bin_bytes);
    const uint32_t json_len = static_cast<uint32_t>(json.size());
    const uint32_t json_type = 0x4E4F534A; // "JSON"
    const uint32_t bin_len = static_cast<uint32_t>(bin_bytes);
    const uint32_t bin_type = 0x004E4942; // "BIN\0"

    ofs.write(reinterpret_cast<const char*>(&magic), 4);
    ofs.write(reinterpret_cast<const char*>(&version), 4);
    ofs.write(reinterpret_cast<const char*>(&total_len), 4);
    ofs.write(reinterpret_cast<const char*>(&json_len), 4);
    ofs.write(reinterpret_cast<const char*>(&json_type), 4);
    ofs.write(json.data(), static_cast<std::streamsize>(json.size()));
    ofs.write(reinterpret_cast<const char*>(&bin_len), 4);
    ofs.write(reinterpret_cast<const char*>(&bin_type), 4);
    ofs.write(reinterpret_cast<const char*>(pos_buf.data()), static_cast<std::streamsize>(pos_bytes));
    if (has_normals) {
        ofs.write(reinterpret_cast<const char*>(norm_buf.data()), static_cast<std::streamsize>(norm_bytes));
    }
    if (has_colors) {
        ofs.write(reinterpret_cast<const char*>(col_buf.data()), static_cast<std::streamsize>(col_bytes));
    }
    ofs.write(reinterpret_cast<const char*>(idx_buf.data()), static_cast<std::streamsize>(idx_bytes));
    return ofs.good();
}

} // namespace io

} // namespace open3d

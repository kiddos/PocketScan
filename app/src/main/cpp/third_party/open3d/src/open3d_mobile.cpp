#include "open3d/Open3D.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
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
        // Slight tie-breaking regularization by squared edge length for uniform triangle sizing
        cand.cost += 1e-7 * (pv - pu).squaredNorm();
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
    if (static_cast<int>(surviving.size()) > target_number_of_triangles) {
        surviving.resize(static_cast<size_t>(target_number_of_triangles));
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
      volume_unit_resolution_(volume_unit_resolution),
      depth_sampling_stride_(depth_sampling_stride) {}

ScalableTSDFVolume::~ScalableTSDFVolume() = default;

void ScalableTSDFVolume::Reset() {
    blocks_.clear();
}

void ScalableTSDFVolume::Integrate(
    const geometry::RGBDImage& image,
    const camera::PinholeCameraIntrinsic& intrinsic,
    const Eigen::Matrix4d& extrinsic) {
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

    const int stride = std::max(1, depth_sampling_stride_);
    for (int v = 0; v < height; v += stride) {
        for (int u = 0; u < width; u += stride) {
            const float d = depth_data[v * width + u];
            if (d <= 0.05f) continue;

            for (double delta : {-sdf_trunc_, 0.0, sdf_trunc_}) {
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
    const size_t block_size = static_cast<size_t>(res) * res * res;

    std::vector<std::pair<BlockCoord, std::vector<Voxel>*>> active_blocks;
    active_blocks.reserve(touched_blocks.size());
    for (const auto& bc : touched_blocks) {
        auto& voxels = blocks_[bc];
        if (voxels.empty()) {
            voxels.resize(block_size);
        }
        active_blocks.emplace_back(bc, &voxels);
    }

#pragma omp parallel for schedule(dynamic)
    for (int b_idx = 0; b_idx < static_cast<int>(active_blocks.size()); ++b_idx) {
        const BlockCoord bc = active_blocks[static_cast<size_t>(b_idx)].first;
        auto& voxels = *active_blocks[static_cast<size_t>(b_idx)].second;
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

                    const int u = static_cast<int>(std::round(x_c.x() * intrinsic.fx_ / x_c.z() + intrinsic.cx_));
                    const int v = static_cast<int>(std::round(x_c.y() * intrinsic.fy_ / x_c.z() + intrinsic.cy_));
                    if (u < 0 || u >= width || v < 0 || v >= height) continue;

                    const float d = depth_data[v * width + u];
                    if (d <= 0.05f) continue;

                    const double sdf = static_cast<double>(d) - x_c.z();
                    if (sdf < -sdf_trunc_) continue;

                    const float tsdf_val = static_cast<float>(std::min(1.0, sdf / sdf_trunc_));
                    const float w_obs = 1.0f;

                    Voxel& vox = voxels[(vz * res + vy) * res + vx];
                    const float w_new = std::min(vox.weight + w_obs, 100.0f);
                    vox.tsdf = (vox.tsdf * vox.weight + tsdf_val * w_obs) / (vox.weight + w_obs);
                    if (color_data && color_type_ == TSDFVolumeColorType::RGB8) {
                        const int c_idx = (v * width + u) * 3;
                        Eigen::Vector3f c_obs(
                            color_data[c_idx] / 255.0f,
                            color_data[c_idx + 1] / 255.0f,
                            color_data[c_idx + 2] / 255.0f);
                        vox.color = (vox.color * vox.weight + c_obs * w_obs) / (vox.weight + w_obs);
                    }
                    vox.weight = w_new;
                }
            }
        }
    }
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
    if (it == blocks_.end() || it->second.empty()) {
        return false;
    }

    const Eigen::Vector3d local = p_w - Eigen::Vector3d(bc.x * unit_len, bc.y * unit_len, bc.z * unit_len);
    const int vx = std::clamp(static_cast<int>(std::floor(local.x() / voxel_length_)), 0, res - 1);
    const int vy = std::clamp(static_cast<int>(std::floor(local.y() / voxel_length_)), 0, res - 1);
    const int vz = std::clamp(static_cast<int>(std::floor(local.z() / voxel_length_)), 0, res - 1);

    const Voxel& vox = it->second[static_cast<size_t>((vz * res + vy) * res + vx)];
    if (vox.weight <= 0.0f) {
        return false;
    }

    out_tsdf = vox.tsdf;
    out_weight = vox.weight;
    if (out_color != nullptr) {
        *out_color = vox.color;
    }
    return true;
}

std::shared_ptr<geometry::TriangleMesh> ScalableTSDFVolume::ExtractTriangleMesh() {
    auto mesh = std::make_shared<geometry::TriangleMesh>();
    const int res = volume_unit_resolution_;

    auto floor_div = [](int a, int b) {
        int d = a / b;
        int r = a % b;
        if (r != 0 && ((a < 0) ^ (b < 0))) --d;
        return d;
    };

    auto get_voxel = [&](int gx, int gy, int gz) -> const Voxel* {
        const int bx = floor_div(gx, res);
        const int by = floor_div(gy, res);
        const int bz = floor_div(gz, res);
        auto it = blocks_.find(BlockCoord{bx, by, bz});
        if (it == blocks_.end() || it->second.empty()) return nullptr;
        const int lx = gx - bx * res;
        const int ly = gy - by * res;
        const int lz = gz - bz * res;
        const Voxel& v = it->second[static_cast<size_t>((lz * res + ly) * res + lx)];
        return (v.weight > 0.0f) ? &v : nullptr;
    };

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

    const int nbrs[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    for (const auto& kv : blocks_) {
        const BlockCoord& bc = kv.first;
        const auto& voxels = kv.second;
        if (voxels.empty()) continue;

        const int base_gx = bc.x * res;
        const int base_gy = bc.y * res;
        const int base_gz = bc.z * res;

        for (int vz = 0; vz < res; ++vz) {
            for (int vy = 0; vy < res; ++vy) {
                for (int vx = 0; vx < res; ++vx) {
                    const Voxel& v0 = voxels[static_cast<size_t>((vz * res + vy) * res + vx)];
                    if (v0.weight <= 0.0f) continue;

                    const int gx = base_gx + vx;
                    const int gy = base_gy + vy;
                    const int gz = base_gz + vz;

                    for (int axis = 0; axis < 3; ++axis) {
                        const int ngx = gx + nbrs[axis][0];
                        const int ngy = gy + nbrs[axis][1];
                        const int ngz = gz + nbrs[axis][2];
                        const Voxel* v1_ptr = get_voxel(ngx, ngy, ngz);
                        if (v1_ptr == nullptr) continue;
                        const Voxel& v1 = *v1_ptr;

                        if ((v0.tsdf < 0.0f && v1.tsdf >= 0.0f) ||
                            (v0.tsdf >= 0.0f && v1.tsdf < 0.0f)) {
                            const double denom = static_cast<double>(v1.tsdf - v0.tsdf);
                            const double mu = (std::abs(denom) > 1e-6)
                                ? std::clamp(static_cast<double>(-v0.tsdf) / denom, 0.0, 1.0)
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
                            const Eigen::Vector3d crossing_col =
                                (v0.color + static_cast<float>(mu) * (v1.color - v0.color)).cast<double>();

                            CrossingQuad quad;
                            quad.flip_winding = (v0.tsdf >= 0.0f);
                            if (axis == 0) {
                                quad.cells[0] = {gx, gy - 1, gz - 1};
                                quad.cells[1] = {gx, gy, gz - 1};
                                quad.cells[2] = {gx, gy, gz};
                                quad.cells[3] = {gx, gy - 1, gz};
                            } else if (axis == 1) {
                                quad.cells[0] = {gx - 1, gy, gz - 1};
                                quad.cells[1] = {gx - 1, gy, gz};
                                quad.cells[2] = {gx, gy, gz};
                                quad.cells[3] = {gx, gy, gz - 1};
                            } else {
                                quad.cells[0] = {gx - 1, gy - 1, gz};
                                quad.cells[1] = {gx, gy - 1, gz};
                                quad.cells[2] = {gx, gy, gz};
                                quad.cells[3] = {gx - 1, gy, gz};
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

    mesh->ComputeVertexNormals();
    return mesh;
}

size_t ScalableTSDFVolume::ActiveVoxelCount(float min_weight) const {
    size_t count = 0;
    for (const auto& kv : blocks_) {
        for (const auto& vox : kv.second) {
            if (vox.weight > min_weight) {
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
        const auto& voxels = kv.second;
        if (voxels.empty()) continue;

        const Eigen::Vector3d block_origin(
            bc.x * unit_len, bc.y * unit_len, bc.z * unit_len);

        for (int vz = 0; vz < res; ++vz) {
            for (int vy = 0; vy < res; ++vy) {
                for (int vx = 0; vx < res; ++vx) {
                    const Voxel& vox = voxels[static_cast<size_t>((vz * res + vy) * res + vx)];
                    if (vox.weight <= min_weight) continue;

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

                    Eigen::Vector3d col = vox.color.cast<double>();
                    if (col.isZero()) {
                        if (vox.tsdf < 0.0f) {
                            const double t = std::clamp(static_cast<double>(-vox.tsdf), 0.0, 1.0);
                            col = Eigen::Vector3d(0.8 * t + 0.2, 0.2, 0.2);
                        } else {
                            const double t = std::clamp(static_cast<double>(vox.tsdf), 0.0, 1.0);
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
    bool /*print_progress*/) {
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
        for (size_t i = 0; i < n_verts; ++i) {
            Eigen::Vector3f c = mesh.vertex_colors_[i].cast<float>();
            col_buf[i * 3 + 0] = std::clamp(c.x(), 0.0f, 1.0f);
            col_buf[i * 3 + 1] = std::clamp(c.y(), 0.0f, 1.0f);
            col_buf[i * 3 + 2] = std::clamp(c.z(), 0.0f, 1.0f);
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

    std::string json =
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"PocketScan\"},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
        "\"nodes\":[{\"mesh\":0}],"
        "\"materials\":[{\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[1.0,1.0,1.0,1.0],\"metallicFactor\":0.05,\"roughnessFactor\":0.65}}],"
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

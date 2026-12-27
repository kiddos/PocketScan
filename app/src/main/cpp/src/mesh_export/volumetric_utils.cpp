#include "mesh_export/volumetric_utils.h"

#include <algorithm>
#include <vector>

namespace pocketscan {

void ApplyMaskedTaubinSmoothing(
    open3d::geometry::TriangleMesh& mesh,
    const std::vector<bool>& locked,
    int iterations,
    double lambda,
    double mu) {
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

}  // namespace pocketscan

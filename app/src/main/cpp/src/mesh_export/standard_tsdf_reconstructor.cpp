#include "mesh_export/standard_tsdf_reconstructor.h"
#include "mesh_export/mesh_export_log.h"
#include "mesh_export/mesh_topology.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>

#include "absl/container/flat_hash_map.h"

namespace pocketscan {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr double kDegToRadD = kPiD / 180.0;
constexpr double kMinMeshScaleEps = 1e-9;
constexpr double kMinNormalNormEps = 1e-12;
constexpr double kMinClosenessWeightEps = 1e-6;
constexpr double kMinSdParamEps = 1e-4;
constexpr double kMinEdgeDistFallback = 1e-3;
constexpr double kMinAreaEps = 1e-6;
constexpr double kEdgeSalienceEps = 1e-9;
constexpr double kFractionToPercent = 100.0;
constexpr uint64_t kEdgeKeyShiftBits = 32;

struct SdNormalFilterConfig {
    size_t min_verts_faces = 4;
    size_t patch_reserve = 32;
    size_t max_bfs_neighbors = 24;
    int max_normal_solver_iterations = 30;
    double normal_stop_angle_deg = 0.2;
    double spatial_radius_sigma_sq = 9.0;
};

}  // namespace

void ApplyBiLaplacianSmoothing(
    open3d::geometry::TriangleMesh& mesh,
    int iterations,
    double lambda) {
    const size_t n_verts = mesh.vertices_.size();
    if (n_verts == 0 || mesh.triangles_.empty() || iterations <= 0) {
        return;
    }

    std::vector<std::vector<size_t>> adj(n_verts);
    for (const auto& tri : mesh.triangles_) {
        const size_t a = static_cast<size_t>(tri(0));
        const size_t b = static_cast<size_t>(tri(1));
        const size_t c = static_cast<size_t>(tri(2));
        if (a < n_verts && b < n_verts && c < n_verts) {
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[b].push_back(c);
            adj[c].push_back(a); adj[c].push_back(b);
        }
    }
    for (auto& nb : adj) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    Eigen::Vector3d aabb_min = mesh.vertices_[0];
    Eigen::Vector3d aabb_max = mesh.vertices_[0];
    for (const auto& v : mesh.vertices_) {
        aabb_min = aabb_min.cwiseMin(v);
        aabb_max = aabb_max.cwiseMax(v);
    }

    std::vector<Eigen::Vector3d> u1(n_verts, Eigen::Vector3d::Zero());
    for (int it = 0; it < iterations; ++it) {
        for (size_t i = 0; i < n_verts; ++i) {
            if (adj[i].empty()) {
                u1[i].setZero();
                continue;
            }
            Eigen::Vector3d avg = Eigen::Vector3d::Zero();
            for (size_t j : adj[i]) {
                avg += mesh.vertices_[j];
            }
            u1[i] = (avg / static_cast<double>(adj[i].size())) - mesh.vertices_[i];
        }
        for (size_t i = 0; i < n_verts; ++i) {
            if (adj[i].empty()) {
                continue;
            }
            Eigen::Vector3d avg_u1 = Eigen::Vector3d::Zero();
            double sum_inv_deg = 0.0;
            for (size_t j : adj[i]) {
                avg_u1 += u1[j];
                if (!adj[j].empty()) {
                    sum_inv_deg += 1.0 / static_cast<double>(adj[j].size());
                }
            }
            const double inv_deg_i = 1.0 / static_cast<double>(adj[i].size());
            const Eigen::Vector3d u2 = (avg_u1 * inv_deg_i) - u1[i];
            const double nu_i = 1.0 + sum_inv_deg * inv_deg_i;
            const Eigen::Vector3d cand = mesh.vertices_[i] - (lambda / nu_i) * u2;
            if ((cand.array() >= aabb_min.array()).all() &&
                (cand.array() <= aabb_max.array()).all()) {
                mesh.vertices_[i] = cand;
            }
        }
    }
}

void ApplySdNormalFiltering(
    open3d::geometry::TriangleMesh& mesh,
    const MeshSmoothingOptions& config) {
    const size_t n_verts = mesh.vertices_.size();
    const size_t n_faces = mesh.triangles_.size();
    const SdNormalFilterConfig sd_cfg{};
    if (n_verts < sd_cfg.min_verts_faces || n_faces < sd_cfg.min_verts_faces || config.sd_outer_iterations <= 0) {
        return;
    }

    // Normalize mesh to unit scale for scale-invariant spatial/closeness parameters
    Eigen::Vector3d bb_min = mesh.vertices_[0];
    Eigen::Vector3d bb_max = mesh.vertices_[0];
    for (const auto& v : mesh.vertices_) {
        bb_min = bb_min.cwiseMin(v);
        bb_max = bb_max.cwiseMax(v);
    }
    const Eigen::Vector3d bb_center = 0.5 * (bb_min + bb_max);
    const double scale = (bb_max - bb_min).maxCoeff();
    if (scale <= kMinMeshScaleEps) {
        return;
    }
    const double inv_scale = 1.0 / scale;

    Eigen::MatrixX3d X(n_verts, 3);
    for (size_t i = 0; i < n_verts; ++i) {
        X.row(static_cast<Eigen::Index>(i)) = (mesh.vertices_[i] - bb_center).transpose() * inv_scale;
    }
    const Eigen::MatrixX3d X0 = X;

    // Build vertex-to-face adjacency and face-to-face edge adjacency
    std::vector<std::vector<size_t>> v_faces(n_verts);
    for (size_t f = 0; f < n_faces; ++f) {
        const auto& tri = mesh.triangles_[f];
        v_faces[static_cast<size_t>(tri(0))].push_back(f);
        v_faces[static_cast<size_t>(tri(1))].push_back(f);
        v_faces[static_cast<size_t>(tri(2))].push_back(f);
    }

    std::vector<std::vector<size_t>> face_adj(n_faces);
    {
        absl::flat_hash_map<uint64_t, size_t> edge_to_face;
        edge_to_face.reserve(n_faces * 2);
        for (size_t f = 0; f < n_faces; ++f) {
            const auto& tri = mesh.triangles_[f];
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = static_cast<uint32_t>(tri(e));
                const uint32_t v = static_cast<uint32_t>(tri((e + 1) % 3));
                const uint64_t key = (static_cast<uint64_t>(std::min(u, v)) << kEdgeKeyShiftBits) |
                                     static_cast<uint64_t>(std::max(u, v));
                auto it = edge_to_face.find(key);
                if (it == edge_to_face.end()) {
                    edge_to_face.emplace(key, f);
                } else {
                    const size_t f2 = it->second;
                    if (f2 != f) {
                        face_adj[f].push_back(f2);
                        face_adj[f2].push_back(f);
                    }
                }
            }
        }
    }

    // Pre-factorize M = A^T A + w_c I via SimplicialLDLT (exact closed-form per-triangle entries)
    const double w_c = std::max(kMinClosenessWeightEps, config.sd_closeness_weight) *
                       (static_cast<double>(n_faces) / static_cast<double>(n_verts));
    Eigen::SparseMatrix<double> M(static_cast<Eigen::Index>(n_verts), static_cast<Eigen::Index>(n_verts));
    {
        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(n_faces * 9 + n_verts);
        for (size_t f = 0; f < n_faces; ++f) {
            const auto& tri = mesh.triangles_[f];
            const int v0 = tri(0), v1 = tri(1), v2 = tri(2);
            triplets.emplace_back(v0, v0, 2.0 / 3.0);
            triplets.emplace_back(v1, v1, 2.0 / 3.0);
            triplets.emplace_back(v2, v2, 2.0 / 3.0);
            triplets.emplace_back(v0, v1, -1.0 / 3.0);
            triplets.emplace_back(v1, v0, -1.0 / 3.0);
            triplets.emplace_back(v1, v2, -1.0 / 3.0);
            triplets.emplace_back(v2, v1, -1.0 / 3.0);
            triplets.emplace_back(v2, v0, -1.0 / 3.0);
            triplets.emplace_back(v0, v2, -1.0 / 3.0);
        }
        for (size_t i = 0; i < n_verts; ++i) {
            triplets.emplace_back(static_cast<int>(i), static_cast<int>(i), w_c);
        }
        M.setFromTriplets(triplets.begin(), triplets.end());
    }
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
    ldlt.compute(M);
    if (ldlt.info() != Eigen::Success) {
        POCKETSCAN_MESH_LOGW("ApplySdNormalFiltering: SimplicialLDLT factorization failed (verts=%zu, faces=%zu)",
                             n_verts, n_faces);
        return;
    }

    std::vector<double> face_area(n_faces, 0.0);
    std::vector<Eigen::Vector3d> face_centroid(n_faces, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> face_normal_0(n_faces, Eigen::Vector3d::UnitZ());
    std::vector<Eigen::Vector3d> guidance_normal(n_faces, Eigen::Vector3d::UnitZ());
    std::vector<Eigen::Vector3d> patch_mean_normal(n_faces, Eigen::Vector3d::UnitZ());
    std::vector<double> patch_consistency(n_faces, 0.0);

    std::vector<int> seen_stamp(n_faces, 0);
    int cur_stamp = 1;
    std::vector<size_t> patch_faces;
    patch_faces.reserve(sd_cfg.patch_reserve);

    struct NeighborEntry {
        size_t j;
        double w_static;
    };
    std::vector<std::vector<NeighborEntry>> neighborhoods(n_faces);

    const double mu_eff = std::max(kMinSdParamEps, config.sd_mu);
    const double nu_eff = std::max(kMinSdParamEps, config.sd_nu);
    const double two_mu_sq = 2.0 * mu_eff * mu_eff;
    const double two_nu_sq = 2.0 * nu_eff * nu_eff;
    const double stop_rms_sq = std::pow(2.0 * std::sin(sd_cfg.normal_stop_angle_deg * kDegToRadD), 2);

    for (int outer = 0; outer < config.sd_outer_iterations; ++outer) {
        double total_area = 0.0;
        for (size_t f = 0; f < n_faces; ++f) {
            const auto& tri = mesh.triangles_[f];
            const Eigen::Vector3d p0 = X.row(tri(0)).transpose();
            const Eigen::Vector3d p1 = X.row(tri(1)).transpose();
            const Eigen::Vector3d p2 = X.row(tri(2)).transpose();
            face_centroid[f] = (p0 + p1 + p2) / 3.0;
            const Eigen::Vector3d cr = (p1 - p0).cross(p2 - p0);
            const double cr_norm = cr.norm();
            face_area[f] = 0.5 * cr_norm;
            face_normal_0[f] = (cr_norm > kMinNormalNormEps) ? Eigen::Vector3d(cr / cr_norm) : Eigen::Vector3d(0.0, 0.0, 1.0);
            total_area += face_area[f];
        }
        const double inv_mean_area = (total_area > kMinNormalNormEps) ? (static_cast<double>(n_faces) / total_area) : 1.0;
        for (size_t f = 0; f < n_faces; ++f) {
            face_area[f] *= inv_mean_area;
        }

        // Mean adjacent centroid distance
        double sum_edge_dist = 0.0;
        size_t edge_dist_cnt = 0;
        for (size_t f = 0; f < n_faces; ++f) {
            for (size_t f2 : face_adj[f]) {
                if (f < f2) {
                    sum_edge_dist += (face_centroid[f] - face_centroid[f2]).norm();
                    ++edge_dist_cnt;
                }
            }
        }
        const double mean_dc = (edge_dist_cnt > 0) ? (sum_edge_dist / static_cast<double>(edge_dist_cnt)) : kMinEdgeDistFallback;
        const double eta_eff = std::max(kMinClosenessWeightEps, config.sd_eta * mean_dc);
        const double two_eta_sq = 2.0 * eta_eff * eta_eff;
        const double radius_sq = sd_cfg.spatial_radius_sigma_sq * eta_eff * eta_eff;

        // 1. Zhang et al. 2015 patch-based guidance normals
        for (size_t f = 0; f < n_faces; ++f) {
            patch_faces.clear();
            const int stamp = ++cur_stamp;
            const auto& tri = mesh.triangles_[f];
            for (int k = 0; k < 3; ++k) {
                for (size_t pf : v_faces[static_cast<size_t>(tri(k))]) {
                    if (seen_stamp[pf] != stamp) {
                        seen_stamp[pf] = stamp;
                        patch_faces.push_back(pf);
                    }
                }
            }
            Eigen::Vector3d sum_n = Eigen::Vector3d::Zero();
            double max_edge_sal = 0.0;
            double sum_edge_sal = 0.0;
            double max_normal_diff = 0.0;
            for (size_t idx_a = 0; idx_a < patch_faces.size(); ++idx_a) {
                const size_t fa = patch_faces[idx_a];
                sum_n += face_area[fa] * face_normal_0[fa];
                for (size_t fb : face_adj[fa]) {
                    if (seen_stamp[fb] == stamp && fa < fb) {
                        const double se = (face_normal_0[fa] - face_normal_0[fb]).norm();
                        max_edge_sal = std::max(max_edge_sal, se);
                        sum_edge_sal += se;
                    }
                }
                for (size_t idx_b = idx_a + 1; idx_b < patch_faces.size(); ++idx_b) {
                    const size_t fb = patch_faces[idx_b];
                    max_normal_diff = std::max(max_normal_diff, (face_normal_0[fa] - face_normal_0[fb]).norm());
                }
            }
            patch_mean_normal[f] = (sum_n.norm() > kMinNormalNormEps) ? sum_n.normalized() : face_normal_0[f];
            patch_consistency[f] = (max_edge_sal / (kEdgeSalienceEps + sum_edge_sal)) * max_normal_diff;
        }
        for (size_t f = 0; f < n_faces; ++f) {
            double best_c = patch_consistency[f];
            size_t best_f = f;
            const auto& tri = mesh.triangles_[f];
            for (int k = 0; k < 3; ++k) {
                for (size_t pf : v_faces[static_cast<size_t>(tri(k))]) {
                    if (patch_consistency[pf] < best_c) {
                        best_c = patch_consistency[pf];
                        best_f = pf;
                    }
                }
            }
            guidance_normal[f] = patch_mean_normal[best_f];
        }

        // 2. Collect spatial BFS neighborhoods & static weights
        double spatial_weight_sum = 0.0;
        for (size_t f = 0; f < n_faces; ++f) {
            neighborhoods[f].clear();
            const int stamp = ++cur_stamp;
            seen_stamp[f] = stamp;
            std::queue<size_t> q;
            for (size_t nb : face_adj[f]) {
                seen_stamp[nb] = stamp;
                q.push(nb);
            }
            while (!q.empty() && neighborhoods[f].size() < sd_cfg.max_bfs_neighbors) {
                const size_t curr = q.front();
                q.pop();
                const double d2 = (face_centroid[f] - face_centroid[curr]).squaredNorm();
                if (d2 > radius_sq) {
                    continue;
                }
                const double w_sp = (face_area[f] + face_area[curr]) * std::exp(-d2 / two_eta_sq);
                const double g_d2 = (guidance_normal[f] - guidance_normal[curr]).squaredNorm();
                const double w_st = w_sp * std::exp(-g_d2 / two_mu_sq);
                neighborhoods[f].push_back({curr, w_st});
                spatial_weight_sum += w_sp;
                for (size_t nxt : face_adj[curr]) {
                    if (seen_stamp[nxt] != stamp) {
                        seen_stamp[nxt] = stamp;
                        q.push(nxt);
                    }
                }
            }
        }
        const double lambda_eff = (spatial_weight_sum > kMinNormalNormEps)
            ? (config.sd_lambda * static_cast<double>(n_faces) / spatial_weight_sum)
            : config.sd_lambda;
        const double data_coeff = two_nu_sq / std::max(kMinClosenessWeightEps, lambda_eff);

        // 3. Fixed-point normal solver
        std::vector<Eigen::Vector3d> n_curr = face_normal_0;
        std::vector<Eigen::Vector3d> n_next(n_faces);
        for (int it = 0; it < sd_cfg.max_normal_solver_iterations; ++it) {
            double diff_sq_sum = 0.0;
#pragma omp parallel for reduction(+:diff_sq_sum) schedule(static)
            for (size_t f = 0; f < n_faces; ++f) {
                Eigen::Vector3d acc = (data_coeff * face_area[f]) * face_normal_0[f];
                for (const auto& nb : neighborhoods[f]) {
                    const double dn2 = (n_curr[f] - n_curr[nb.j]).squaredNorm();
                    const double w = nb.w_static * std::exp(-dn2 / two_nu_sq);
                    acc += w * n_curr[nb.j];
                }
                n_next[f] = (acc.norm() > kMinNormalNormEps) ? acc.normalized() : n_curr[f];
                diff_sq_sum += face_area[f] * (n_next[f] - n_curr[f]).squaredNorm();
            }
            n_curr.swap(n_next);
            if (diff_sq_sum / static_cast<double>(n_faces) <= stop_rms_sq) {
                break;
            }
        }

        // 4. Local-Global ShapeUp vertex position update
        Eigen::MatrixX3d rhs(n_verts, 3);
        for (int it = 0; it < config.sd_vertex_update_iterations; ++it) {
            rhs = w_c * X0;
            for (size_t f = 0; f < n_faces; ++f) {
                const auto& tri = mesh.triangles_[f];
                const Eigen::Vector3d p0 = X.row(tri(0)).transpose();
                const Eigen::Vector3d p1 = X.row(tri(1)).transpose();
                const Eigen::Vector3d p2 = X.row(tri(2)).transpose();
                const Eigen::Vector3d c = (p0 + p1 + p2) / 3.0;
                const Eigen::Vector3d q0 = p0 - c;
                const Eigen::Vector3d q1 = p1 - c;
                const Eigen::Vector3d q2 = p2 - c;

                const Eigen::Vector3d& nt = n_curr[f];
                const Eigen::Vector3d n_cur = (p1 - p0).cross(p2 - p0);
                Eigen::Vector3d b0 = q0 - nt * nt.dot(q0);
                Eigen::Vector3d b1 = q1 - nt * nt.dot(q1);
                Eigen::Vector3d b2 = q2 - nt * nt.dot(q2);

                if (n_cur.dot(nt) < 0.0) {
                    Eigen::Matrix3d B_mat;
                    B_mat.col(0) = b0;
                    B_mat.col(1) = b1;
                    B_mat.col(2) = b2;
                    Eigen::JacobiSVD<Eigen::Matrix3d> svd(B_mat, Eigen::ComputeFullU);
                    const Eigen::Vector3d u_dir = svd.matrixU().col(0);
                    b0 = u_dir * u_dir.dot(b0);
                    b1 = u_dir * u_dir.dot(b1);
                    b2 = u_dir * u_dir.dot(b2);
                }

                rhs.row(tri(0)) += b0.transpose();
                rhs.row(tri(1)) += b1.transpose();
                rhs.row(tri(2)) += b2.transpose();
            }
            X = ldlt.solve(rhs);
        }
    }

    for (size_t i = 0; i < n_verts; ++i) {
        mesh.vertices_[i] = X.row(static_cast<Eigen::Index>(i)).transpose() * scale + bb_center;
    }
}


std::shared_ptr<open3d::geometry::TriangleMesh> StandardTsdfReconstructor::Reconstruct(
    std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
    const MeshExportContext& ctx) const {
    if (!raw_mesh || raw_mesh->vertices_.empty() || raw_mesh->triangles_.empty()) {
        return raw_mesh;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const MeshSmoothingOptions& smoothing = ctx.smoothing;
    auto m = std::move(raw_mesh);
    const size_t in_verts = m->vertices_.size();
    const size_t in_tris = m->triangles_.size();

    auto compute_area_m2 = [](const open3d::geometry::TriangleMesh& mesh) -> double {
        double area = 0.0;
        const size_t nv = mesh.vertices_.size();
        for (const auto& t : mesh.triangles_) {
            if (t.x() < 0 || t.y() < 0 || t.z() < 0 ||
                static_cast<size_t>(t.x()) >= nv ||
                static_cast<size_t>(t.y()) >= nv ||
                static_cast<size_t>(t.z()) >= nv) {
                continue;
            }
            const auto& v0 = mesh.vertices_[static_cast<size_t>(t.x())];
            const auto& v1 = mesh.vertices_[static_cast<size_t>(t.y())];
            const auto& v2 = mesh.vertices_[static_cast<size_t>(t.z())];
            area += 0.5 * (v1 - v0).cross(v2 - v0).norm();
        }
        return area;
    };

    auto run_decimate = [&](const char* label) {
        if (ctx.max_triangles > 0 && m && m->triangles_.size() > ctx.max_triangles) {
            const size_t before = m->triangles_.size();
            const double area_before = compute_area_m2(*m);
            const auto t_dec = std::chrono::steady_clock::now();
            m = m->SimplifyQuadricDecimation(static_cast<int>(ctx.max_triangles));
            const double dec_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec).count();
            const double area_after = m ? compute_area_m2(*m) : 0.0;
            const double area_delta_pct = area_before > kMinAreaEps
                ? (kFractionToPercent * (area_after - area_before) / area_before)
                : 0.0;
            POCKETSCAN_MESH_LOGI("StandardTsdfReconstructor decimate (%s): %zu -> %zu tris (target=%zu), area=%.2f->%.2fm2 (%.1f%%) in %.1fms",
                                 label, before, m ? m->triangles_.size() : 0u, ctx.max_triangles,
                                 area_before, area_after, area_delta_pct, dec_ms);
        }
    };

    auto run_hole_fill = [&]() {
        if (m && ctx.options.standard_fill_small_holes && ctx.options.standard_max_hole_edges >= 3) {
            const auto t_hole = std::chrono::steady_clock::now();
            const size_t tris_before = m->triangles_.size();
            const size_t filled = FillMeshHoles(
                *m,
                ctx.options.standard_max_hole_edges,
                /*force_watertight=*/false,
                /*fairing_iterations=*/3,
                static_cast<double>(ctx.options.standard_max_hole_diameter_m));
            if (filled > 0) {
                POCKETSCAN_MESH_LOGI("StandardTsdfReconstructor hole_fill: filled=%zu loops (+%zu tris, max_edges=%d, max_diam=%.2fm) in %.1fms",
                                     filled, m->triangles_.size() - tris_before,
                                     ctx.options.standard_max_hole_edges,
                                     ctx.options.standard_max_hole_diameter_m,
                                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hole).count());
            }
        }
    };

    if (smoothing.mode == MeshSmoothingMode::kSdNormalFilter) {
        run_hole_fill();
        run_decimate("pre-SD");
        const double area_before = compute_area_m2(*m);
        const auto t_sm = std::chrono::steady_clock::now();
        ApplySdNormalFiltering(*m, smoothing);
        const double area_after = compute_area_m2(*m);
        POCKETSCAN_MESH_LOGI("StandardTsdfReconstructor smoothing=SdNormalFilter (outer=%d, v_iters=%d), area=%.2f->%.2fm2 in %.1fms",
                             smoothing.sd_outer_iterations, smoothing.sd_vertex_update_iterations,
                             area_before, area_after,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sm).count());
    } else if (smoothing.mode == MeshSmoothingMode::kBiLaplacian) {
        const double area_before = compute_area_m2(*m);
        const auto t_sm = std::chrono::steady_clock::now();
        ApplyBiLaplacianSmoothing(*m, smoothing.bilaplacian_iterations, smoothing.bilaplacian_lambda);
        const double area_after = compute_area_m2(*m);
        POCKETSCAN_MESH_LOGI("StandardTsdfReconstructor smoothing=BiLaplacian (iters=%d, lambda=%.3f), area=%.2f->%.2fm2 in %.1fms",
                             smoothing.bilaplacian_iterations, smoothing.bilaplacian_lambda,
                             area_before, area_after,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sm).count());
        run_hole_fill();
        run_decimate("post-BiLaplacian");
    } else {
        if (smoothing.taubin_iterations > 0) {
            const double area_before = compute_area_m2(*m);
            const auto t_sm = std::chrono::steady_clock::now();
            m = m->FilterSmoothTaubin(
                smoothing.taubin_iterations,
                smoothing.taubin_lambda,
                smoothing.taubin_mu);
            const double area_after = m ? compute_area_m2(*m) : 0.0;
            POCKETSCAN_MESH_LOGI("StandardTsdfReconstructor smoothing=Taubin (iters=%d, lambda=%.3f, mu=%.3f), area=%.2f->%.2fm2 in %.1fms",
                                 smoothing.taubin_iterations, smoothing.taubin_lambda, smoothing.taubin_mu,
                                 area_before, area_after,
                                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sm).count());
        }
        run_hole_fill();
        run_decimate("post-Taubin");
    }
    if (m) {
        m->ComputeVertexNormals(true);
    }
    POCKETSCAN_MESH_LOGI("StandardTsdfReconstructor done in %.1fms: (%zu -> %zu verts, %zu -> %zu tris), rss=%.1fMB",
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(),
                         in_verts, m ? m->vertices_.size() : 0u,
                         in_tris, m ? m->triangles_.size() : 0u,
                         pocketscan::log::GetProcessRssMb());
    return m;
}

}  // namespace pocketscan

#include "mesh_export/screened_poisson.h"

#include <Eigen/Dense>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "Reconstructors.h"
#include "mesh_export/mesh_export_log.h"
#include "mesh_export/mesh_topology.h"

namespace pocketscan {

namespace {

struct ScreenedPoissonConfig {
    size_t min_input_points = 16;
    unsigned int max_threads = 4u;
    unsigned int fallback_threads = 2u;
    size_t min_envelope_vertices = 8;
    size_t min_envelope_triangles = 8;
    int min_depth = 5;
    int max_depth = 11;
    unsigned int max_full_depth = 5u;
    unsigned int max_envelope_depth = 6u;
    float min_scale_with_envelope = 1.15f;
    float min_scale_no_envelope = 1.01f;
    int hole_fill_max_edges = 100000;
    int hole_fill_fairing_iterations = 2;
    double default_gray = 0.7;
};

constexpr double kMinNormalLenEps = 1e-6;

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

std::shared_ptr<open3d::geometry::TriangleMesh> ReconstructScreenedPoisson(
    const open3d::geometry::TriangleMesh& input_mesh,
    const MeshExportOptions& options,
    const open3d::geometry::TriangleMesh* envelope_mesh) {
    const ScreenedPoissonConfig cfg{};
    if (input_mesh.vertices_.size() < cfg.min_input_points || input_mesh.triangles_.empty()) {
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
        if (n_len <= kMinNormalLenEps) continue;
        pts.push_back(p);
        nrms.push_back(n / n_len);
        if (has_colors) {
            const auto& c = prepared.vertex_colors_[i];
            cols.emplace_back(
                std::clamp(c.x(), 0.0, 1.0),
                std::clamp(c.y(), 0.0, 1.0),
                std::clamp(c.z(), 0.0, 1.0));
        } else {
            cols.emplace_back(cfg.default_gray, cfg.default_gray, cfg.default_gray);
        }
    }

    if (pts.size() < cfg.min_input_points) {
        return nullptr;
    }

    std::lock_guard<std::mutex> poisson_lock(GetPoissonReconMutex());

    const unsigned int hw_threads = std::thread::hardware_concurrency();
    const unsigned int num_threads = std::max(
        1u, std::min(cfg.max_threads, hw_threads == 0 ? cfg.fallback_threads : hw_threads));
    PoissonRecon::ThreadPool::SetNumThreads(num_threads);
    if (num_threads > 1) {
        PoissonRecon::ThreadPool::ParallelizationType = PoissonRecon::ThreadPool::ASYNC;
    } else {
        PoissonRecon::ThreadPool::ParallelizationType = PoissonRecon::ThreadPool::NONE;
    }

    auto out_mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    const auto t_poisson_start = std::chrono::steady_clock::now();
    POCKETSCAN_MESH_LOGI("ReconstructScreenedPoisson start: pts=%zu, depth=%d, threads=%u, boundary=%s",
         pts.size(), options.poisson_depth, num_threads,
         options.poisson_dirichlet_boundary ? "dirichlet" : "neumann");
    try {
        using namespace PoissonRecon;
        constexpr unsigned int kDim = 3;
        constexpr unsigned int kDegree = Reconstructor::Poisson::DefaultFEMDegree;
        using ColorAux = Point<float, 3>;

        const bool use_envelope =
            (envelope_mesh != nullptr &&
             envelope_mesh->vertices_.size() >= cfg.min_envelope_vertices &&
             envelope_mesh->triangles_.size() >= cfg.min_envelope_triangles);

        Reconstructor::Poisson::SolutionParameters<float> s_params;
        s_params.depth = static_cast<unsigned int>(std::clamp(options.poisson_depth, cfg.min_depth, cfg.max_depth));
        s_params.fullDepth = std::min<unsigned int>(cfg.max_full_depth, s_params.depth);
        s_params.pointWeight = std::max(0.0f, options.poisson_point_weight);
        s_params.samplesPerNode = std::max(1.0f, options.poisson_samples_per_node);
        s_params.scale = std::max(
            use_envelope ? cfg.min_scale_with_envelope : cfg.min_scale_no_envelope,
            options.poisson_scale);
        if (use_envelope) {
            s_params.dirichletErode = true;
            s_params.envelopeDepth = std::min<unsigned int>(cfg.max_envelope_depth, s_params.depth);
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
                POCKETSCAN_MESH_LOGW("ReconstructScreenedPoisson: Solver returned nullptr (%.1fms)", solve_ms);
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
                POCKETSCAN_MESH_LOGW("ReconstructScreenedPoisson extractLevelSet(forceManifold=1) failed: %s; retrying with forceManifold=0",
                     e.what());
                extract_once(false);
            }
            const double lvl_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lvl_start).count();
            POCKETSCAN_MESH_LOGI("ReconstructScreenedPoisson solved: solve=%.1fms, extract=%.1fms, raw=(%zu verts, %zu tris)",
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
                POCKETSCAN_MESH_LOGW("ReconstructScreenedPoisson with EnvelopeMesh failed (%s); retrying without envelope", e.what());
                ok = options.poisson_dirichlet_boundary
                    ? solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_DIRICHLET>{}, nullptr)
                    : solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_NEUMANN>{}, nullptr);
            } else {
                throw;
            }
        }
        if (!ok && env_ptr != nullptr) {
            POCKETSCAN_MESH_LOGW("ReconstructScreenedPoisson with EnvelopeMesh returned empty; retrying without envelope");
            ok = options.poisson_dirichlet_boundary
                ? solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_DIRICHLET>{}, nullptr)
                : solve_with_boundary(std::integral_constant<BoundaryType, BOUNDARY_NEUMANN>{}, nullptr);
        }
        if (!ok) {
            return nullptr;
        }
    } catch (const std::exception& e) {
        POCKETSCAN_MESH_LOGE("ReconstructScreenedPoisson exception: %s", e.what());
        return nullptr;
    } catch (...) {
        POCKETSCAN_MESH_LOGE("ReconstructScreenedPoisson unknown exception");
        return nullptr;
    }

    if (out_mesh->vertices_.empty() || out_mesh->triangles_.empty()) {
        POCKETSCAN_MESH_LOGW("ReconstructScreenedPoisson produced empty mesh");
        return nullptr;
    }

    out_mesh->RemoveDuplicatedVertices();
    out_mesh->RemoveDegenerateTriangles();
    out_mesh->RemoveUnreferencedVertices();
    RepairNonManifoldEdges(*out_mesh);
    if (InspectMeshTopology(*out_mesh).boundary_edge_count > 0) {
        FillMeshHoles(*out_mesh, cfg.hole_fill_max_edges, /*force_watertight=*/true,
                      /*fairing_iterations=*/cfg.hole_fill_fairing_iterations);
    }
    EnsureOutwardWinding(*out_mesh);
    out_mesh->ComputeVertexNormals(true);
    POCKETSCAN_MESH_LOGI("ReconstructScreenedPoisson done in %.1fms: (%zu verts, %zu tris)",
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_poisson_start).count(),
         out_mesh->vertices_.size(), out_mesh->triangles_.size());
    return out_mesh;
}


}  // namespace pocketscan

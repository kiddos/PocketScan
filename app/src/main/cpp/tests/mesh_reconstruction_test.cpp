#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <memory>
#include <vector>

#include "mesh_reconstruction.h"
#include "tsdf_volume_manager.h"

namespace pocketscan {
namespace {

std::shared_ptr<open3d::geometry::TriangleMesh> MakeUnitCubeMesh(bool open_bottom) {
    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    mesh->vertices_ = {
        {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 1.0}, {0.0, 0.0, 1.0},
        {0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {1.0, 1.0, 1.0}, {0.0, 1.0, 1.0}
    };
    mesh->vertex_colors_.assign(8, {0.2, 0.6, 0.9});
    mesh->triangles_ = {
        // Top (+Y)
        {4, 7, 6}, {4, 6, 5},
        // Front (+Z)
        {3, 2, 6}, {3, 6, 7},
        // Back (-Z)
        {0, 4, 5}, {0, 5, 1},
        // Left (-X)
        {0, 3, 7}, {0, 7, 4},
        // Right (+X)
        {1, 5, 6}, {1, 6, 2}
    };
    if (!open_bottom) {
        mesh->triangles_.push_back({0, 1, 2});
        mesh->triangles_.push_back({0, 2, 3});
    }
    mesh->ComputeVertexNormals(true);
    return mesh;
}

std::shared_ptr<open3d::geometry::TriangleMesh> MakeUvSphereMesh(
    int rings,
    int sectors,
    double radius,
    bool open_bottom_ring = false) {
    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    constexpr double kPi = 3.14159265358979323846;

    const int max_r = open_bottom_ring ? (rings - 2) : rings;
    for (int r = 0; r <= max_r; ++r) {
        const double phi = kPi * static_cast<double>(r) / static_cast<double>(rings);
        const double y = radius * std::cos(phi);
        const double sin_phi = std::sin(phi);
        for (int s = 0; s < sectors; ++s) {
            const double theta = 2.0 * kPi * static_cast<double>(s) / static_cast<double>(sectors);
            const double x = radius * sin_phi * std::cos(theta);
            const double z = radius * sin_phi * std::sin(theta);
            mesh->vertices_.emplace_back(x, y, z);
            mesh->vertex_colors_.emplace_back(0.5 + 0.4 * std::cos(theta), 0.5 + 0.4 * std::cos(phi), 0.7);
        }
    }

    for (int r = 0; r < max_r; ++r) {
        for (int s = 0; s < sectors; ++s) {
            const int s_next = (s + 1) % sectors;
            const int i0 = r * sectors + s;
            const int i1 = r * sectors + s_next;
            const int i2 = (r + 1) * sectors + s_next;
            const int i3 = (r + 1) * sectors + s;
            mesh->triangles_.emplace_back(i0, i2, i1);
            mesh->triangles_.emplace_back(i0, i3, i2);
        }
    }
    mesh->RemoveDuplicatedVertices(1e-7);
    mesh->RemoveDegenerateTriangles();
    mesh->RemoveUnreferencedVertices();
    mesh->ComputeVertexNormals(true);
    return mesh;
}

std::shared_ptr<open3d::geometry::TriangleMesh> MakeTorusMesh(
    double major_r,
    double minor_r,
    int major_segs,
    int minor_segs) {
    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    constexpr double kPi = 3.14159265358979323846;

    for (int i = 0; i < major_segs; ++i) {
        const double u = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(major_segs);
        const double cu = std::cos(u), su = std::sin(u);
        for (int j = 0; j < minor_segs; ++j) {
            const double v = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(minor_segs);
            const double cv = std::cos(v), sv = std::sin(v);
            const double x = (major_r + minor_r * cv) * cu;
            const double z = (major_r + minor_r * cv) * su;
            const double y = minor_r * sv;
            mesh->vertices_.emplace_back(x, y, z);
            mesh->vertex_colors_.emplace_back(0.8, 0.4, 0.2);
        }
    }

    for (int i = 0; i < major_segs; ++i) {
        const int i_next = (i + 1) % major_segs;
        for (int j = 0; j < minor_segs; ++j) {
            const int j_next = (j + 1) % minor_segs;
            const int a = i * minor_segs + j;
            const int b = i_next * minor_segs + j;
            const int c = i_next * minor_segs + j_next;
            const int d = i * minor_segs + j_next;
            mesh->triangles_.emplace_back(a, b, c);
            mesh->triangles_.emplace_back(a, c, d);
        }
    }
    mesh->ComputeVertexNormals(true);
    return mesh;
}

TEST(MeshReconstructionTest, TopologyInspectionAndOutwardWinding) {
    auto closed = MakeUnitCubeMesh(/*open_bottom=*/false);
    const MeshWatertightStats closed_stats = InspectMeshTopology(*closed);
    EXPECT_TRUE(closed_stats.is_watertight);
    EXPECT_TRUE(closed_stats.is_manifold);
    EXPECT_EQ(closed_stats.boundary_edge_count, 0u);
    EXPECT_EQ(closed_stats.non_manifold_edge_count, 0u);
    EXPECT_NEAR(closed_stats.signed_volume, 1.0, 1e-5);

    auto open = MakeUnitCubeMesh(/*open_bottom=*/true);
    const MeshWatertightStats open_stats = InspectMeshTopology(*open);
    EXPECT_FALSE(open_stats.is_watertight);
    EXPECT_TRUE(open_stats.is_manifold);
    EXPECT_EQ(open_stats.boundary_edge_count, 4u);

    // Invert all triangles and verify EnsureOutwardWinding restores positive signed volume
    for (auto& t : closed->triangles_) {
        std::swap(t.y(), t.z());
    }
    EXPECT_LT(InspectMeshTopology(*closed).signed_volume, -0.9);
    EXPECT_TRUE(EnsureOutwardWinding(*closed));
    EXPECT_NEAR(InspectMeshTopology(*closed).signed_volume, 1.0, 1e-5);
}

TEST(MeshReconstructionTest, PlaneCutAndCapOpenDome) {
    auto dome = MakeUvSphereMesh(16, 24, 0.5, /*open_bottom_ring=*/true);
    ASSERT_FALSE(InspectMeshTopology(*dome).is_watertight);

    const size_t cap_tris = ApplyHorizontalPlaneCutAndCap(*dome, 0.15f);
    EXPECT_GT(cap_tris, 0u);

    const MeshWatertightStats stats = InspectMeshTopology(*dome);
    EXPECT_TRUE(stats.is_manifold);
    EXPECT_TRUE(stats.is_watertight);
    EXPECT_EQ(stats.boundary_edge_count, 0u);
    EXPECT_GT(stats.signed_volume, 0.1);

    // Verify all vertices lie at or above y_cut
    double y_min = 1e9;
    for (const auto& v : dome->vertices_) {
        y_min = std::min(y_min, v.y());
    }
    EXPECT_GT(y_min, -0.45);
    EXPECT_EQ(dome->vertex_colors_.size(), dome->vertices_.size());
}

TEST(MeshReconstructionTest, PlaneCutAndCapTorusWithInnerHole) {
    // Torus lying in XZ plane, cut horizontally near y = 0 -> annular cross section with inner hole
    auto torus = MakeTorusMesh(0.6, 0.25, 24, 16);
    ASSERT_TRUE(InspectMeshTopology(*torus).is_watertight);

    const size_t cap_tris = ApplyHorizontalPlaneCutAndCap(*torus, 0.50f);
    EXPECT_GT(cap_tris, 0u);

    const MeshWatertightStats stats = InspectMeshTopology(*torus);
    EXPECT_TRUE(stats.is_manifold);
    EXPECT_TRUE(stats.is_watertight);
    EXPECT_EQ(stats.boundary_edge_count, 0u);
    EXPECT_GT(stats.signed_volume, 0.01);
}

TEST(MeshReconstructionTest, HoleFillingThresholdAndForceWatertight) {
    auto sphere = MakeUvSphereMesh(16, 24, 0.5, /*open_bottom_ring=*/false);
    // Remove 1 small patch (2 tris -> 4 boundary edges) and 1 larger polar cap
    std::vector<size_t> to_remove;
    for (size_t i = 0; i < sphere->triangles_.size(); ++i) {
        const auto& t = sphere->triangles_[i];
        const double cy = (sphere->vertices_[t.x()].y() +
                           sphere->vertices_[t.y()].y() +
                           sphere->vertices_[t.z()].y()) / 3.0;
        if (cy < -0.42) {
            to_remove.push_back(i);
        }
    }
    ASSERT_GT(to_remove.size(), 4u);
    sphere->RemoveTrianglesByIndex(to_remove);
    sphere->RemoveUnreferencedVertices();

    const size_t initial_boundary = InspectMeshTopology(*sphere).boundary_edge_count;
    ASSERT_GT(initial_boundary, 10u);

    // Threshold below boundary size should skip the hole
    EXPECT_EQ(FillMeshHoles(*sphere, /*max_boundary_edges=*/5, /*force_watertight=*/false, 3), 0u);
    EXPECT_FALSE(InspectMeshTopology(*sphere).is_watertight);

    // Force watertight fills the hole completely
    EXPECT_GE(FillMeshHoles(*sphere, /*max_boundary_edges=*/5, /*force_watertight=*/true, 3), 1u);
    const MeshWatertightStats stats = InspectMeshTopology(*sphere);
    EXPECT_TRUE(stats.is_manifold);
    EXPECT_TRUE(stats.is_watertight);
    EXPECT_EQ(stats.boundary_edge_count, 0u);
    EXPECT_GT(stats.signed_volume, 0.2);
}

TEST(MeshReconstructionTest, ScreenedPoissonSphereAndFlatBaseAndReentrancy) {
    auto sphere = MakeUvSphereMesh(20, 32, 0.4, /*open_bottom_ring=*/true);

    MeshExportOptions opts_a;
    opts_a.mode = MeshExportMode::kScreenedPoisson;
    opts_a.poisson_depth = 7;
    opts_a.poisson_flat_base_cut = false;

    auto recon_a = ReconstructScreenedPoisson(*sphere, opts_a);
    ASSERT_NE(recon_a, nullptr);
    EXPECT_GT(recon_a->vertices_.size(), 100u);
    EXPECT_GT(recon_a->triangles_.size(), 100u);
    const MeshWatertightStats stats_a = InspectMeshTopology(*recon_a);
    EXPECT_TRUE(stats_a.is_manifold) << "non_manifold=" << stats_a.non_manifold_edge_count;
    EXPECT_TRUE(stats_a.is_watertight)
        << "boundary=" << stats_a.boundary_edge_count
        << " non_manifold=" << stats_a.non_manifold_edge_count
        << " verts=" << recon_a->vertices_.size()
        << " tris=" << recon_a->triangles_.size();
    EXPECT_GT(stats_a.signed_volume, 0.1);
    for (const auto& c : recon_a->vertex_colors_) {
        EXPECT_GE(c.x(), 0.0);
        EXPECT_LE(c.x(), 1.0);
        EXPECT_GE(c.y(), 0.0);
        EXPECT_LE(c.y(), 1.0);
        EXPECT_GE(c.z(), 0.0);
        EXPECT_LE(c.z(), 1.0);
    }

    // Second call in same process (re-entrancy) with depth 8 + flat base cut via PostProcessMesh
    TsdfPostProcessConfig pp_cfg;
    pp_cfg.export_options.mode = MeshExportMode::kScreenedPoisson;
    pp_cfg.export_options.poisson_depth = 8;
    pp_cfg.export_options.poisson_flat_base_cut = true;
    pp_cfg.export_options.plane_cut_height_ratio = 0.10f;
    pp_cfg.max_mesh_triangles = 50000;

    auto recon_b = TsdfVolumeManager::PostProcessMesh(sphere, pp_cfg);
    ASSERT_NE(recon_b, nullptr);
    const MeshWatertightStats stats_b = InspectMeshTopology(*recon_b);
    EXPECT_TRUE(stats_b.is_manifold);
    EXPECT_TRUE(stats_b.is_watertight);
    EXPECT_GT(stats_b.signed_volume, 0.1);
}

TEST(MeshReconstructionTest, RawMeshBinaryRoundTripAndReprocess) {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "pocketscan_mesh_recon_test";
    fs::create_directories(tmp_dir);
    const fs::path raw_path = tmp_dir / "raw_mesh.bin";
    const fs::path glb_path = tmp_dir / "model.glb";
    const fs::path obj_path = tmp_dir / "model.obj";

    auto dome = MakeUvSphereMesh(14, 20, 0.4, /*open_bottom_ring=*/true);
    ASSERT_TRUE(SaveRawMeshBinary(raw_path.string(), *dome));

    auto loaded = LoadRawMeshBinary(raw_path.string());
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(loaded->vertices_.size(), dome->vertices_.size());
    EXPECT_EQ(loaded->triangles_.size(), dome->triangles_.size());
    EXPECT_EQ(loaded->vertex_colors_.size(), dome->vertex_colors_.size());

    // Reprocess in Plane Cut mode
    TsdfPostProcessConfig cfg;
    cfg.export_options.mode = MeshExportMode::kPlaneCutCapFill;
    cfg.export_options.plane_cut_height_ratio = 0.10f;
    cfg.export_options.force_watertight = true;
    const MeshExportResult res = TsdfVolumeManager::ReprocessRawMeshAndExport(
        raw_path.string(), glb_path.string(), obj_path.string(), cfg);
    EXPECT_TRUE(res.success);
    EXPECT_TRUE(res.is_watertight);
    EXPECT_EQ(res.boundary_edge_count, 0);
    EXPECT_TRUE(fs::exists(glb_path));
    EXPECT_TRUE(fs::exists(obj_path));

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}

}  // namespace
}  // namespace pocketscan

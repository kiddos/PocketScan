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
    // Diameter guard should also skip holes wider than max_hole_diameter_m
    EXPECT_EQ(FillMeshHoles(*sphere, /*max_boundary_edges=*/100, /*force_watertight=*/false, 3, /*max_hole_diameter_m=*/0.001), 0u);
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
    opts_a.mode = MeshExportMode::kTabletopSolid;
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
    pp_cfg.export_options.mode = MeshExportMode::kTabletopSolid;
    pp_cfg.export_options.auto_remove_tabletop = false;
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

    // Reprocess in Solidified Shell mode
    TsdfPostProcessConfig cfg;
    cfg.export_options.mode = MeshExportMode::kSolidifiedShell;
    cfg.export_options.shell_thickness_mm = 12.0f;
    cfg.export_options.shell_closing_radius_mm = 4.0f;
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

TEST(MeshReconstructionTest, SimplifyQuadricDecimationPreservesWatertightManifold) {
    auto sphere = MakeUvSphereMesh(20, 32, 0.5, /*open_bottom_ring=*/false);
    ASSERT_TRUE(InspectMeshTopology(*sphere).is_watertight);
    const size_t target_tris = sphere->triangles_.size() / 2;

    auto decimated = sphere->SimplifyQuadricDecimation(static_cast<int>(target_tris));
    ASSERT_NE(decimated, nullptr);
    const MeshWatertightStats stats = InspectMeshTopology(*decimated);
    EXPECT_TRUE(stats.is_manifold) << "non_manifold=" << stats.non_manifold_edge_count;
    EXPECT_TRUE(stats.is_watertight) << "boundary=" << stats.boundary_edge_count;
    EXPECT_EQ(stats.boundary_edge_count, 0u);
    EXPECT_EQ(stats.non_manifold_edge_count, 0u);
    EXPECT_LT(decimated->triangles_.size(), sphere->triangles_.size());
}

TEST(MeshReconstructionTest, TabletopPlaneDetectionAndRemoval) {
    // Build a synthetic tabletop scene: slightly tilted (3 deg) horizontal table at y ~ 0
    // plus an open-bottom dome and an open-bottom box resting on it.
    auto scene = std::make_shared<open3d::geometry::TriangleMesh>();
    const double tilt = 3.0 * 3.14159265358979323846 / 180.0;
    const Eigen::Matrix3d R_tilt =
        Eigen::AngleAxisd(tilt, Eigen::Vector3d::UnitX()).toRotationMatrix();

    // 20x20 grid table spanning [-0.6, 0.6]^2
    const int grid_n = 21;
    for (int iz = 0; iz < grid_n; ++iz) {
        for (int ix = 0; ix < grid_n; ++ix) {
            const double x = -0.6 + 1.2 * static_cast<double>(ix) / (grid_n - 1);
            const double z = -0.6 + 1.2 * static_cast<double>(iz) / (grid_n - 1);
            scene->vertices_.push_back(R_tilt * Eigen::Vector3d(x, 0.0, z));
            scene->vertex_colors_.emplace_back(0.6, 0.5, 0.4);
        }
    }
    for (int iz = 0; iz < grid_n - 1; ++iz) {
        for (int ix = 0; ix < grid_n - 1; ++ix) {
            const int a = iz * grid_n + ix;
            const int b = a + 1;
            const int c = (iz + 1) * grid_n + ix + 1;
            const int d = (iz + 1) * grid_n + ix;
            scene->triangles_.emplace_back(a, c, b);
            scene->triangles_.emplace_back(a, d, c);
        }
    }

    auto append_mesh = [&](const open3d::geometry::TriangleMesh& src, const Eigen::Vector3d& offset) {
        const int base = static_cast<int>(scene->vertices_.size());
        for (size_t i = 0; i < src.vertices_.size(); ++i) {
            scene->vertices_.push_back(R_tilt * (src.vertices_[i] + offset));
            scene->vertex_colors_.push_back(
                i < src.vertex_colors_.size() ? src.vertex_colors_[i] : Eigen::Vector3d(0.5, 0.5, 0.5));
        }
        for (const auto& t : src.triangles_) {
            scene->triangles_.emplace_back(base + t.x(), base + t.y(), base + t.z());
        }
    };

    auto dome = MakeUvSphereMesh(14, 24, 0.14, /*open_bottom_ring=*/true);
    append_mesh(*dome, Eigen::Vector3d(-0.22, 0.12, 0.0));

    auto dome2 = MakeUvSphereMesh(12, 16, 0.11, /*open_bottom_ring=*/true);
    append_mesh(*dome2, Eigen::Vector3d(0.22, 0.10, -0.08));
    scene->ComputeVertexNormals(true);

    const SupportPlaneResult plane = DetectHorizontalSupportPlane(*scene);
    ASSERT_TRUE(plane.found);
    const Eigen::Vector3d expected_n = R_tilt * Eigen::Vector3d::UnitY();
    const double angle_err_deg =
        std::acos(std::clamp(plane.normal.dot(expected_n), -1.0, 1.0)) * 180.0 / 3.14159265358979323846;
    EXPECT_LT(angle_err_deg, 1.5);
    EXPECT_NEAR(plane.d, 0.0, 0.004);

    const size_t removed = RemoveSupportPlaneAndKeepObjects(*scene, plane);
    EXPECT_GT(removed, 100u);
    auto [cids, ccounts, careas] = scene->ClusterConnectedTriangles();
    EXPECT_EQ(ccounts.size(), 2u);
}

TEST(MeshReconstructionTest, TabletopSolidEndToEndAndEnvelopeSidecar) {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "pocketscan_tabletop_solid_test";
    fs::create_directories(tmp_dir);
    const fs::path raw_path = tmp_dir / "raw_mesh.psms";
    const fs::path env_path = tmp_dir / "raw_mesh.psms.env";
    const fs::path glb_path = tmp_dir / "model.glb";
    const fs::path obj_path = tmp_dir / "model.obj";

    // Build a synthetic table + open-bottom dome resting on y = 0
    auto scene = std::make_shared<open3d::geometry::TriangleMesh>();
    const int grid_n = 17;
    for (int iz = 0; iz < grid_n; ++iz) {
        for (int ix = 0; ix < grid_n; ++ix) {
            const double x = -0.5 + 1.0 * static_cast<double>(ix) / (grid_n - 1);
            const double z = -0.5 + 1.0 * static_cast<double>(iz) / (grid_n - 1);
            scene->vertices_.emplace_back(x, 0.0, z);
            scene->vertex_colors_.emplace_back(0.5, 0.4, 0.3);
        }
    }
    for (int iz = 0; iz < grid_n - 1; ++iz) {
        for (int ix = 0; ix < grid_n - 1; ++ix) {
            const int a = iz * grid_n + ix;
            const int b = a + 1;
            const int c = (iz + 1) * grid_n + ix + 1;
            const int d = (iz + 1) * grid_n + ix;
            scene->triangles_.emplace_back(a, c, b);
            scene->triangles_.emplace_back(a, d, c);
        }
    }

    auto dome = MakeUvSphereMesh(18, 28, 0.18, /*open_bottom_ring=*/true);
    const int base = static_cast<int>(scene->vertices_.size());
    for (size_t i = 0; i < dome->vertices_.size(); ++i) {
        scene->vertices_.push_back(dome->vertices_[i] + Eigen::Vector3d(0.0, 0.16, 0.0));
        scene->vertex_colors_.push_back(dome->vertex_colors_[i]);
    }
    for (const auto& t : dome->triangles_) {
        scene->triangles_.emplace_back(base + t.x(), base + t.y(), base + t.z());
    }
    scene->ComputeVertexNormals(true);

    // Synthesize 4 overhead/side camera keyframes looking at (0, 0.12, 0)
    std::vector<MetricKeyframe> keyframes;
    const int kw = 160, kh = 120;
    const Intrinsics K{140.0f, 140.0f, 80.0f, 60.0f, kw, kh};
    const Eigen::Vector3d target(0.0, 0.12, 0.0);
    for (int k = 0; k < 4; ++k) {
        const double ang = k * (3.14159265358979323846 * 0.5);
        const Eigen::Vector3d cam_pos(0.65 * std::cos(ang), 0.45, 0.65 * std::sin(ang));
        const Eigen::Vector3d fwd = (target - cam_pos).normalized();
        const Eigen::Vector3d right = fwd.cross(Eigen::Vector3d::UnitY()).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();

        MetricKeyframe kf;
        kf.frame_id = static_cast<uint64_t>(k);
        kf.T_wc = Eigen::Matrix4f::Identity();
        kf.T_wc.block<3, 1>(0, 0) = right.cast<float>();
        kf.T_wc.block<3, 1>(0, 1) = down.cast<float>();
        kf.T_wc.block<3, 1>(0, 2) = fwd.cast<float>();
        kf.T_wc.block<3, 1>(0, 3) = cam_pos.cast<float>();
        kf.depth_intrinsics = K;
        kf.metric_depth_m.assign(static_cast<size_t>(kw) * kh, 0.70f);
        keyframes.push_back(std::move(kf));
    }

    ASSERT_TRUE(SaveRawMeshBinary(raw_path.string(), *scene));

    MeshExportOptions opts;
    opts.mode = MeshExportMode::kTabletopSolid;
    opts.poisson_depth = 7;
    opts.plane_cut_height_ratio = 0.01f;
    opts.auto_remove_tabletop = true;

    std::shared_ptr<open3d::geometry::TriangleMesh> built_env;
    auto recon = ReconstructTabletopSolid(
        std::make_shared<open3d::geometry::TriangleMesh>(*scene),
        opts,
        /*max_triangles=*/20000,
        &keyframes,
        nullptr,
        &built_env);
    ASSERT_NE(recon, nullptr);
    ASSERT_NE(built_env, nullptr);

    const MeshWatertightStats stats = InspectMeshTopology(*recon);
    EXPECT_TRUE(stats.is_manifold) << "non_manifold=" << stats.non_manifold_edge_count;
    EXPECT_TRUE(stats.is_watertight) << "boundary=" << stats.boundary_edge_count;
    EXPECT_EQ(stats.boundary_edge_count, 0u);
    EXPECT_EQ(stats.non_manifold_edge_count, 0u);
    EXPECT_GT(stats.signed_volume, 0.005);

    double y_min = 1e9;
    for (const auto& v : recon->vertices_) {
        y_min = std::min(y_min, v.y());
    }
    EXPECT_GT(y_min, -0.003);  // No under-table ballooning

    // Save sidecar .env and verify ReprocessRawMeshAndExport loads it and succeeds
    ASSERT_TRUE(SaveRawMeshBinary(env_path.string(), *built_env));
    TsdfPostProcessConfig pp_cfg;
    pp_cfg.export_options = opts;
    pp_cfg.max_mesh_triangles = 20000;
    const MeshExportResult rep_res = TsdfVolumeManager::ReprocessRawMeshAndExport(
        raw_path.string(), glb_path.string(), obj_path.string(), pp_cfg);
    EXPECT_TRUE(rep_res.success);
    EXPECT_TRUE(rep_res.is_watertight);
    EXPECT_EQ(rep_res.boundary_edge_count, 0);
    EXPECT_TRUE(fs::exists(glb_path));
    EXPECT_TRUE(fs::exists(obj_path));

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}

TEST(MeshReconstructionTest, SolidifiedShellClosesOpenFlatSheetAndBridgesGap) {
    // Two separate flat horizontal sheets separated by an 8 mm gap along X.
    auto sheets = std::make_shared<open3d::geometry::TriangleMesh>();
    auto add_quad_sheet = [&](double x0, double x1, double z0, double z1,
                              const Eigen::Vector3d& col) {
        const int base = static_cast<int>(sheets->vertices_.size());
        const int nx = 5, nz = 5;
        for (int iz = 0; iz < nz; ++iz) {
            for (int ix = 0; ix < nx; ++ix) {
                const double x = x0 + (x1 - x0) * static_cast<double>(ix) / (nx - 1);
                const double z = z0 + (z1 - z0) * static_cast<double>(iz) / (nz - 1);
                sheets->vertices_.emplace_back(x, 0.0, z);
                sheets->vertex_colors_.push_back(col);
            }
        }
        for (int iz = 0; iz < nz - 1; ++iz) {
            for (int ix = 0; ix < nx - 1; ++ix) {
                const int a = base + iz * nx + ix;
                const int b = a + 1;
                const int c = base + (iz + 1) * nx + ix + 1;
                const int d = base + (iz + 1) * nx + ix;
                sheets->triangles_.emplace_back(a, c, b);
                sheets->triangles_.emplace_back(a, d, c);
            }
        }
    };
    add_quad_sheet(-0.10, -0.004, -0.08, 0.08, Eigen::Vector3d(0.85, 0.25, 0.20));
    add_quad_sheet( 0.004,  0.10, -0.08, 0.08, Eigen::Vector3d(0.20, 0.55, 0.85));
    sheets->ComputeVertexNormals(true);

    MeshExportOptions opts;
    opts.mode = MeshExportMode::kSolidifiedShell;
    opts.shell_thickness_mm = 12.0f;
    opts.shell_closing_radius_mm = 6.0f;

    auto shell = ReconstructSolidifiedShell(sheets, opts, /*max_triangles=*/50000);
    ASSERT_NE(shell, nullptr);
    const MeshWatertightStats stats = InspectMeshTopology(*shell);
    EXPECT_TRUE(stats.is_manifold) << "non_manifold=" << stats.non_manifold_edge_count;
    EXPECT_TRUE(stats.is_watertight) << "boundary=" << stats.boundary_edge_count;
    EXPECT_EQ(stats.boundary_edge_count, 0u);
    EXPECT_EQ(stats.non_manifold_edge_count, 0u);
    EXPECT_GT(stats.signed_volume, 0.0001);

    auto [cids, ccounts, careas] = shell->ClusterConnectedTriangles();
    EXPECT_EQ(ccounts.size(), 1u);  // 8 mm gap bridged into one closed shell

    // Verify scanned RGB colors were transferred (not all uniform gray)
    double r_min = 1.0, r_max = 0.0;
    for (const auto& c : shell->vertex_colors_) {
        r_min = std::min(r_min, c.x());
        r_max = std::max(r_max, c.x());
    }
    EXPECT_GT(r_max - r_min, 0.3);
}

TEST(MeshReconstructionTest, CutawaySolidClosesPartialRoomCornerAndSidecarRoundTrip) {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "pocketscan_cutaway_solid_test";
    fs::create_directories(tmp_dir);
    const fs::path raw_path = tmp_dir / "raw_mesh.psms";
    const fs::path cam_path = tmp_dir / "raw_mesh.psms.cam";
    const fs::path glb_path = tmp_dir / "model.glb";
    const fs::path obj_path = tmp_dir / "model.obj";

    // Synthetic open L-shaped corner (floor y=0 + back wall z=-0.25 + left wall x=-0.25)
    auto corner = std::make_shared<open3d::geometry::TriangleMesh>();
    auto add_grid = [&](std::function<Eigen::Vector3d(double, double)> pt_fn,
                        const Eigen::Vector3d& col,
                        bool punch_pinhole) {
        const int n = 13;
        const int base = static_cast<int>(corner->vertices_.size());
        for (int v = 0; v < n; ++v) {
            for (int u = 0; u < n; ++u) {
                corner->vertices_.push_back(
                    pt_fn(static_cast<double>(u) / (n - 1), static_cast<double>(v) / (n - 1)));
                corner->vertex_colors_.push_back(col);
            }
        }
        for (int v = 0; v < n - 1; ++v) {
            for (int u = 0; u < n - 1; ++u) {
                if (punch_pinhole && u == 6 && v == 6) continue;
                const int a = base + v * n + u;
                const int b = a + 1;
                const int c = base + (v + 1) * n + u + 1;
                const int d = base + (v + 1) * n + u;
                corner->triangles_.emplace_back(a, c, b);
                corner->triangles_.emplace_back(a, d, c);
            }
        }
    };
    add_grid([](double u, double v) { return Eigen::Vector3d(-0.25 + 0.5 * u, 0.0, -0.25 + 0.5 * v); },
             Eigen::Vector3d(0.2, 0.7, 0.3), false);
    add_grid([](double u, double v) { return Eigen::Vector3d(-0.25 + 0.5 * u, 0.4 * v, -0.25); },
             Eigen::Vector3d(0.85, 0.35, 0.2), true);
    add_grid([](double u, double v) { return Eigen::Vector3d(-0.25, 0.4 * v, -0.25 + 0.5 * u); },
             Eigen::Vector3d(0.2, 0.4, 0.85), false);
    corner->RemoveDuplicatedVertices(1e-6);
    corner->ComputeVertexNormals(true);

    // 2 inside-room camera keyframes looking toward the corner
    std::vector<MetricKeyframe> kfs;
    const int kw = 120, kh = 90;
    const Intrinsics K{100.0f, 100.0f, 60.0f, 45.0f, kw, kh};
    const Eigen::Vector3d look_at(-0.08, 0.14, -0.08);
    const std::vector<Eigen::Vector3d> cam_positions = {
        {0.20, 0.32, 0.22},
        {0.22, 0.28, 0.08}
    };
    for (size_t k = 0; k < cam_positions.size(); ++k) {
        const Eigen::Vector3d cam_pos = cam_positions[k];
        const Eigen::Vector3d fwd = (look_at - cam_pos).normalized();
        const Eigen::Vector3d right = fwd.cross(Eigen::Vector3d::UnitY()).normalized();
        const Eigen::Vector3d down = fwd.cross(right).normalized();
        MetricKeyframe kf;
        kf.frame_id = static_cast<uint64_t>(k);
        kf.T_wc = Eigen::Matrix4f::Identity();
        kf.T_wc.block<3, 1>(0, 0) = right.cast<float>();
        kf.T_wc.block<3, 1>(0, 1) = down.cast<float>();
        kf.T_wc.block<3, 1>(0, 2) = fwd.cast<float>();
        kf.T_wc.block<3, 1>(0, 3) = cam_pos.cast<float>();
        kf.depth_intrinsics = K;
        kf.metric_depth_m.assign(static_cast<size_t>(kw) * kh, 0.55f);
        kfs.push_back(std::move(kf));
    }

    const Eigen::AlignedBox3f roi_box(
        Eigen::Vector3f(-0.30f, -0.05f, -0.30f),
        Eigen::Vector3f( 0.30f,  0.45f,  0.30f));

    ASSERT_TRUE(SaveRawMeshBinary(raw_path.string(), *corner));
    ASSERT_TRUE(SaveCameraVisibilitySidecar(cam_path.string(), kfs, true, roi_box));

    TsdfPostProcessConfig cfg;
    cfg.export_options.mode = MeshExportMode::kCutawaySolid;
    cfg.export_options.cutaway_padding_mm = 25.0f;
    cfg.export_options.cutaway_seal_pinholes = true;
    cfg.max_mesh_triangles = 60000;

    const MeshExportResult res = TsdfVolumeManager::ReprocessRawMeshAndExport(
        raw_path.string(), glb_path.string(), obj_path.string(), cfg);
    EXPECT_TRUE(res.success);
    EXPECT_TRUE(res.is_watertight);
    EXPECT_EQ(res.boundary_edge_count, 0);
    EXPECT_TRUE(fs::exists(glb_path));
    EXPECT_TRUE(fs::exists(obj_path));

    auto loaded_kfs = std::vector<MetricKeyframe>{};
    bool loaded_roi_en = false;
    Eigen::AlignedBox3f loaded_roi;
    ASSERT_TRUE(LoadCameraVisibilitySidecar(cam_path.string(), loaded_kfs, loaded_roi_en, loaded_roi));
    EXPECT_EQ(loaded_kfs.size(), kfs.size());
    EXPECT_TRUE(loaded_roi_en);

    // Check neutral gray cutaway vertices and scanned RGB vertices are both present
    auto direct = ReconstructCutawaySolid(
        std::make_shared<open3d::geometry::TriangleMesh>(*corner),
        cfg.export_options, 60000, &loaded_kfs, loaded_roi_en, &loaded_roi);
    ASSERT_NE(direct, nullptr);
    const MeshWatertightStats d_stats = InspectMeshTopology(*direct);
    EXPECT_TRUE(d_stats.is_manifold);
    EXPECT_TRUE(d_stats.is_watertight);
    EXPECT_GT(d_stats.signed_volume, 0.001);

    size_t gray_count = 0, colored_count = 0;
    for (const auto& c : direct->vertex_colors_) {
        if (std::abs(c.x() - 0.72) < 0.02 &&
            std::abs(c.y() - 0.72) < 0.02 &&
            std::abs(c.z() - 0.72) < 0.02) {
            ++gray_count;
        } else {
            ++colored_count;
        }
    }
    EXPECT_GT(gray_count, 10u);
    EXPECT_GT(colored_count, 10u);

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}

TEST(MeshReconstructionTest, RegistryBuiltinsAndCustomReconstructorDispatch) {
    auto& default_reg = MeshReconstructorRegistry::Default();
    const MeshExportMode all_modes[] = {
        MeshExportMode::kStandardTsdf,
        MeshExportMode::kTabletopSolid,
        MeshExportMode::kSolidifiedShell,
        MeshExportMode::kCutawaySolid
    };
    for (MeshExportMode mode : all_modes) {
        auto rec = default_reg.Find(mode);
        ASSERT_NE(rec, nullptr);
        EXPECT_EQ(rec->Mode(), mode);
        ASSERT_NE(rec->Name(), nullptr);
        EXPECT_GT(std::strlen(rec->Name()), 0u);
    }

    class StubCustomReconstructor : public IMeshReconstructor {
    public:
        explicit StubCustomReconstructor(bool* called) : called_(called) {}
        MeshExportMode Mode() const override { return static_cast<MeshExportMode>(99); }
        const char* Name() const override { return "StubCustom"; }
        std::shared_ptr<open3d::geometry::TriangleMesh> Reconstruct(
            std::shared_ptr<open3d::geometry::TriangleMesh> raw_mesh,
            const MeshExportContext& /*ctx*/) const override {
            if (called_) *called_ = true;
            return raw_mesh;
        }
    private:
        bool* called_;
    };

    bool custom_called = false;
    MeshReconstructorRegistry custom_reg;
    custom_reg.Register(std::make_shared<StubCustomReconstructor>(&custom_called));

    MeshExportContext ctx;
    ctx.options.mode = static_cast<MeshExportMode>(99);
    auto dummy = std::make_shared<open3d::geometry::TriangleMesh>();
    auto out = custom_reg.Reconstruct(dummy, ctx);
    EXPECT_TRUE(custom_called);
    EXPECT_EQ(out, dummy);
}

}  // namespace
}  // namespace pocketscan

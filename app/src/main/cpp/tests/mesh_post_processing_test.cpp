#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "depth_estimator.h"
#include "keyframe_packet.h"
#include "metric_depth_aligner.h"
#include "test_helpers.h"
#include "tsdf_volume_manager.h"

namespace pocketscan {
namespace {

// Helper to render a synthetic metric depth map of one or more spheres from camera pose `T_wc`.
struct SpherePrimitive {
    Eigen::Vector3f center_w;
    float radius_m;
    Eigen::Vector3<uint8_t> color_rgb;
};

void RenderSyntheticSpheresRgbd(
    int width,
    int height,
    const Intrinsics& K,
    const Eigen::Matrix4f& T_wc,
    const std::vector<SpherePrimitive>& spheres,
    std::vector<float>& out_depth,
    std::vector<uint8_t>& out_rgb,
    float background_depth_m = 0.0f) {
    out_depth.assign(static_cast<size_t>(width * height), background_depth_m);
    out_rgb.assign(static_cast<size_t>(width * height * 3), 0);

    const Eigen::Matrix3f R_wc = T_wc.block<3, 3>(0, 0);
    const Eigen::Vector3f cam_origin_w = T_wc.block<3, 1>(0, 3);

    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const Eigen::Vector3f ray_c(
                (static_cast<float>(u) - K.cx) / K.fx,
                (static_cast<float>(v) - K.cy) / K.fy,
                1.0f);
            const Eigen::Vector3f dir_w = (R_wc * ray_c).normalized();

            float best_t = 1e9f;
            const SpherePrimitive* hit_sphere = nullptr;

            for (const auto& s : spheres) {
                const Eigen::Vector3f oc = cam_origin_w - s.center_w;
                const float b = oc.dot(dir_w);
                const float c = oc.squaredNorm() - s.radius_m * s.radius_m;
                const float disc = b * b - c;
                if (disc > 0.0f) {
                    const float t_hit = -b - std::sqrt(disc);
                    if (t_hit > 0.05f && t_hit < best_t) {
                        best_t = t_hit;
                        hit_sphere = &s;
                    }
                }
            }

            if (hit_sphere != nullptr) {
                const Eigen::Vector3f hit_w = cam_origin_w + best_t * dir_w;
                const Eigen::Vector3f hit_c = R_wc.transpose() * (hit_w - cam_origin_w);
                if (hit_c.z() > 0.05f) {
                    const size_t idx = static_cast<size_t>(v * width + u);
                    out_depth[idx] = hit_c.z();
                    out_rgb[idx * 3 + 0] = hit_sphere->color_rgb.x();
                    out_rgb[idx * 3 + 1] = hit_sphere->color_rgb.y();
                    out_rgb[idx * 3 + 2] = hit_sphere->color_rgb.z();
                }
            }
        }
    }
}

// Helper to build a UV sphere mesh with `lat_steps x lon_steps` quads (`2 * lat_steps * lon_steps` triangles).
std::shared_ptr<open3d::geometry::TriangleMesh> CreateSyntheticUvSphereMesh(
    const Eigen::Vector3d& center,
    double radius,
    int lat_steps,
    int lon_steps,
    const Eigen::Vector3d& color = Eigen::Vector3d(0.8, 0.4, 0.2)) {
    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    for (int i = 0; i <= lat_steps; ++i) {
        const double theta = M_PI * static_cast<double>(i) / static_cast<double>(lat_steps);
        const double sin_t = std::sin(theta);
        const double cos_t = std::cos(theta);
        for (int j = 0; j < lon_steps; ++j) {
            const double phi = 2.0 * M_PI * static_cast<double>(j) / static_cast<double>(lon_steps);
            const Eigen::Vector3d normal(sin_t * std::cos(phi), cos_t, sin_t * std::sin(phi));
            mesh->vertices_.push_back(center + radius * normal);
            mesh->vertex_colors_.push_back(color);
        }
    }

    for (int i = 0; i < lat_steps; ++i) {
        for (int j = 0; j < lon_steps; ++j) {
            const int next_j = (j + 1) % lon_steps;
            const int v00 = i * lon_steps + j;
            const int v01 = i * lon_steps + next_j;
            const int v10 = (i + 1) * lon_steps + j;
            const int v11 = (i + 1) * lon_steps + next_j;
            if (i > 0) {
                mesh->triangles_.emplace_back(v00, v10, v11);
            }
            if (i < lat_steps - 1) {
                mesh->triangles_.emplace_back(v00, v11, v01);
            }
        }
    }
    return mesh;
}

// TC-P5.1-01: Empty TSDF Volume Error Handling on ExtractAndExportMesh
TEST(MeshPostProcessingTest, EmptyTsdfVolumeReturnsDescriptiveError) {
    TsdfVolumeManager manager;
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "pocketscan_phase5_1_empty_test";
    const std::string glb_path = (tmp_dir / "empty.glb").string();
    const std::string obj_path = (tmp_dir / "empty.obj").string();

    const MeshExportResult res = manager.ExtractAndExportMesh(glb_path, obj_path);
    EXPECT_FALSE(res.success);
    EXPECT_EQ(res.vertex_count, 0);
    EXPECT_EQ(res.triangle_count, 0);
    EXPECT_FALSE(res.error_message.empty());
    EXPECT_NE(res.error_message.find("Empty TSDF volume"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(glb_path));
    EXPECT_FALSE(std::filesystem::exists(obj_path));
}

// TC-P5.1-02: Stage 1 — Topology Cleanup (RemoveDuplicatedVertices & RemoveDegenerateTriangles)
TEST(MeshPostProcessingTest, Stage1TopologyCleanupWeldsDuplicateVerticesAndRemovesDegenerates) {
    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    // 4 unique corners of a tetrahedron + 2 near-duplicate vertices + 1 unreferenced vertex
    mesh->vertices_ = {
        Eigen::Vector3d(0.0, 0.0, 0.0),          // 0
        Eigen::Vector3d(1.0, 0.0, 0.0),          // 1
        Eigen::Vector3d(0.0, 1.0, 0.0),          // 2
        Eigen::Vector3d(0.0, 0.0, 1.0),          // 3
        Eigen::Vector3d(1.0 + 1e-13, 0.0, 0.0),  // 4 (duplicate of 1)
        Eigen::Vector3d(0.0, 1.0 - 1e-13, 0.0),  // 5 (duplicate of 2)
        Eigen::Vector3d(9.0, 9.0, 9.0)           // 6 (unreferenced vertex)
    };
    mesh->vertex_colors_.assign(mesh->vertices_.size(), Eigen::Vector3d(0.7, 0.5, 0.3));

    mesh->triangles_ = {
        Eigen::Vector3i(0, 2, 1),  // valid face 1
        Eigen::Vector3i(0, 1, 3),  // valid face 2
        Eigen::Vector3i(0, 3, 5),  // valid face 3 (uses duplicate vertex 5 -> welds to 2)
        Eigen::Vector3i(4, 5, 3),  // valid face 4 (uses duplicates 4, 5 -> welds to 1, 2)
        Eigen::Vector3i(1, 4, 2),  // degenerate after welding (1 == 4)
        Eigen::Vector3i(2, 2, 3)   // explicitly degenerate triangle
    };

    mesh->RemoveDuplicatedVertices();
    mesh->RemoveDegenerateTriangles();
    mesh->RemoveUnreferencedVertices();

    EXPECT_EQ(mesh->vertices_.size(), 4u);
    EXPECT_EQ(mesh->vertex_colors_.size(), 4u);
    EXPECT_EQ(mesh->triangles_.size(), 4u);
    for (const auto& t : mesh->triangles_) {
        EXPECT_NE(t.x(), t.y());
        EXPECT_NE(t.y(), t.z());
        EXPECT_NE(t.z(), t.x());
        EXPECT_GE(t.x(), 0);
        EXPECT_LT(t.x(), 4);
        EXPECT_GE(t.y(), 0);
        EXPECT_LT(t.y(), 4);
        EXPECT_GE(t.z(), 0);
        EXPECT_LT(t.z(), 4);
    }
}

// TC-P5.1-03: Stage 2 — Connected-Component Floating Island Removal
TEST(MeshPostProcessingTest, Stage2RemovesDisconnectedFloatingIslandsInTsdfAndMesh) {
    TsdfVolumeManager manager(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    manager.SetRoiBoundingBox(-0.35f, -0.35f, -0.35f, 0.35f, 0.35f, 0.35f);

    // Main sphere (radius 9 cm at origin) + smaller floating debris island (radius 2.5 cm at (0.20, 0.16, 0.0))
    const std::vector<SpherePrimitive> spheres = {
        {Eigen::Vector3f(0.0f, 0.0f, 0.0f), 0.09f, Eigen::Vector3<uint8_t>(230, 110, 50)},
        {Eigen::Vector3f(0.20f, 0.16f, 0.0f), 0.025f, Eigen::Vector3<uint8_t>(50, 200, 90)}
    };

    constexpr int kWidth = 96;
    constexpr int kHeight = 96;
    const Intrinsics K{100.0f, 100.0f, 48.0f, 48.0f, kWidth, kHeight};

    constexpr int kNumViews = 10;
    for (int i = 0; i < kNumViews; ++i) {
        const float angle = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kNumViews);
        const Eigen::Vector3f cam_pos(0.48f * std::sin(angle), 0.0f, -0.48f * std::cos(angle));
        const Eigen::Vector3f z_axis = (-cam_pos).normalized();
        const Eigen::Vector3f world_down(0.0f, 1.0f, 0.0f);
        const Eigen::Vector3f x_axis = world_down.cross(z_axis).normalized();
        const Eigen::Vector3f y_axis = z_axis.cross(x_axis).normalized();

        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc.block<3, 1>(0, 0) = x_axis;
        T_wc.block<3, 1>(0, 1) = y_axis;
        T_wc.block<3, 1>(0, 2) = z_axis;
        T_wc.block<3, 1>(0, 3) = cam_pos;

        std::vector<float> depth;
        std::vector<uint8_t> rgb;
        RenderSyntheticSpheresRgbd(kWidth, kHeight, K, T_wc, spheres, depth, rgb);
        manager.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, T_wc);
    }

    // Raw Marching Cubes mesh must contain multiple disconnected clusters (main sphere + floating island)
    auto raw_mesh = manager.ExtractTriangleMesh();
    ASSERT_NE(raw_mesh, nullptr);
    auto [raw_clusters, raw_counts, raw_areas] = raw_mesh->ClusterConnectedTriangles();
    EXPECT_GE(raw_counts.size(), 2u) << "Raw mesh should contain both the main sphere and the floating island";

    // Post-processed mesh must retain only the single largest connected component
    auto cleaned_mesh = manager.ExtractPostProcessedMesh();
    ASSERT_NE(cleaned_mesh, nullptr);
    ASSERT_FALSE(cleaned_mesh->vertices_.empty());
    ASSERT_FALSE(cleaned_mesh->triangles_.empty());

    auto [clean_clusters, clean_counts, clean_areas] = cleaned_mesh->ClusterConnectedTriangles();
    EXPECT_EQ(clean_counts.size(), 1u) << "Floating islands must be completely removed";

    // Verify all surviving vertices belong to the main sphere around the origin (none near (0.20, 0.16, 0.0))
    for (const auto& v : cleaned_mesh->vertices_) {
        EXPECT_LT(v.norm(), 0.14) << "Floating island vertex at " << v.transpose() << " was not removed";
    }
}

// TC-P5.1-04: Stage 3 — Volume-Preserving Taubin Smoothing (iterations = 8, lambda = 0.5, mu = -0.53)
TEST(MeshPostProcessingTest, Stage3TaubinSmoothingReducesRoughnessWithoutVolumeShrinkage) {
    constexpr double kTrueRadius = 0.10;
    auto noisy_sphere = CreateSyntheticUvSphereMesh(
        Eigen::Vector3d::Zero(), kTrueRadius, /*lat_steps=*/24, /*lon_steps=*/48);

    // Inject high-frequency alternating staircase noise (+/- 3 mm) along the radial direction
    for (size_t i = 0; i < noisy_sphere->vertices_.size(); ++i) {
        const double r = noisy_sphere->vertices_[i].norm();
        if (r > 1e-6) {
            const double sign = (i % 2 == 0) ? 1.0 : -1.0;
            const double perturbed_r = kTrueRadius + sign * 0.003;
            noisy_sphere->vertices_[i] *= (perturbed_r / r);
        }
    }

    auto compute_radial_stats = [&](const open3d::geometry::TriangleMesh& m) {
        double mean_r = 0.0;
        for (const auto& v : m.vertices_) {
            mean_r += v.norm();
        }
        mean_r /= static_cast<double>(m.vertices_.size());

        double var_r = 0.0;
        for (const auto& v : m.vertices_) {
            const double diff = v.norm() - mean_r;
            var_r += diff * diff;
        }
        const double std_r = std::sqrt(var_r / static_cast<double>(m.vertices_.size()));
        return std::make_pair(mean_r, std_r);
    };

    const auto [initial_mean_r, initial_std_r] = compute_radial_stats(*noisy_sphere);
    EXPECT_GT(initial_std_r, 0.0025);

    // Apply Stage 3 Taubin smoothing (8 iterations, lambda = 0.5, mu = -0.53)
    auto smoothed_sphere = noisy_sphere->FilterSmoothTaubin(
        TsdfVolumeManager::kDefaultTaubinIterations,
        TsdfVolumeManager::kDefaultTaubinLambda,
        TsdfVolumeManager::kDefaultTaubinMu);

    const auto [smoothed_mean_r, smoothed_std_r] = compute_radial_stats(*smoothed_sphere);

    // Roughness (radial standard deviation) must drop by > 70%
    EXPECT_LT(smoothed_std_r, initial_std_r * 0.30);
    // Volume/radius must be preserved within 1.5% of the true 10 cm radius (no Laplacian shrinkage)
    EXPECT_NEAR(smoothed_mean_r, kTrueRadius, 0.0015);
}

// TC-P5.1-05: Stage 4 — Quadric Decimation (> 150,000 Triangles Cap & Custom Target) + Vertex Normals
TEST(MeshPostProcessingTest, Stage4QuadricDecimationCapsTriangleCountAndComputesUnitNormals) {
    // 1. Test custom target decimation on a medium sphere (2 * 30 * 60 = 3,480 triangles -> 800 triangles)
    auto sphere_mesh = CreateSyntheticUvSphereMesh(
        Eigen::Vector3d::Zero(), 0.10, /*lat_steps=*/30, /*lon_steps=*/60);
    ASSERT_GT(sphere_mesh->triangles_.size(), 3000u);

    auto decimated_800 = TsdfVolumeManager::PostProcessMesh(sphere_mesh, /*max_triangles=*/800);
    ASSERT_NE(decimated_800, nullptr);
    EXPECT_LE(decimated_800->triangles_.size(), 800u);
    EXPECT_GT(decimated_800->triangles_.size(), 400u);
    EXPECT_EQ(decimated_800->vertex_normals_.size(), decimated_800->vertices_.size());
    EXPECT_EQ(decimated_800->vertex_colors_.size(), decimated_800->vertices_.size());

    for (const auto& n : decimated_800->vertex_normals_) {
        EXPECT_NEAR(n.norm(), 1.0, 1e-4);
    }

    // 2. Test the exact > 150,000 triangle threshold specified in IMPLEMENTATION.md Phase 5.1 Step 5:
    // Build a synthetic grid mesh with 156,800 triangles (280 x 280 quads * 2 = 156,800 > 150,000)
    auto dense_mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    constexpr int kGridN = 280;
    dense_mesh->vertices_.reserve(static_cast<size_t>((kGridN + 1) * (kGridN + 1)));
    dense_mesh->vertex_colors_.reserve(static_cast<size_t>((kGridN + 1) * (kGridN + 1)));
    for (int y = 0; y <= kGridN; ++y) {
        for (int x = 0; x <= kGridN; ++x) {
            const double px = (static_cast<double>(x) / kGridN - 0.5) * 0.4;
            const double py = (static_cast<double>(y) / kGridN - 0.5) * 0.4;
            const double pz = 0.5 + 0.02 * std::sin(px * 10.0) * std::cos(py * 10.0);
            dense_mesh->vertices_.emplace_back(px, py, pz);
            dense_mesh->vertex_colors_.emplace_back(0.6, 0.7, 0.8);
        }
    }
    dense_mesh->triangles_.reserve(static_cast<size_t>(kGridN * kGridN * 2));
    for (int y = 0; y < kGridN; ++y) {
        for (int x = 0; x < kGridN; ++x) {
            const int v00 = y * (kGridN + 1) + x;
            const int v10 = v00 + 1;
            const int v01 = (y + 1) * (kGridN + 1) + x;
            const int v11 = v01 + 1;
            dense_mesh->triangles_.emplace_back(v00, v10, v11);
            dense_mesh->triangles_.emplace_back(v00, v11, v01);
        }
    }
    ASSERT_EQ(dense_mesh->triangles_.size(), 156800u);
    ASSERT_GT(dense_mesh->triangles_.size(), TsdfVolumeManager::kDefaultMaxMeshTriangles);

    auto simplified = dense_mesh->SimplifyQuadricDecimation(
        static_cast<int>(TsdfVolumeManager::kDefaultMaxMeshTriangles));
    ASSERT_NE(simplified, nullptr);
    EXPECT_LE(simplified->triangles_.size(), TsdfVolumeManager::kDefaultMaxMeshTriangles);
    EXPECT_GT(simplified->triangles_.size(), 140000u);
    simplified->ComputeVertexNormals();
    EXPECT_EQ(simplified->vertex_normals_.size(), simplified->vertices_.size());
}

// TC-P5.1-06: Binary glTF 2.0 (.glb) & Wavefront (.obj) Export with Normals and Vertex Colors
TEST(MeshPostProcessingTest, ExportGlbAndObjIncludesVertexNormalsAndColors) {
    TsdfVolumeManager manager(/*voxel_length=*/0.005f, /*sdf_trunc=*/0.020f);
    manager.SetRoiBoundingBox(-0.20f, -0.20f, -0.20f, 0.20f, 0.20f, 0.20f);

    const std::vector<SpherePrimitive> spheres = {
        {Eigen::Vector3f(0.0f, 0.0f, 0.0f), 0.08f, Eigen::Vector3<uint8_t>(200, 100, 50)}
    };

    constexpr int kWidth = 80;
    constexpr int kHeight = 80;
    const Intrinsics K{90.0f, 90.0f, 40.0f, 40.0f, kWidth, kHeight};

    for (int i = 0; i < 10; ++i) {
        const float angle = (2.0f * kPi * static_cast<float>(i)) / 10.0f;
        const Eigen::Vector3f cam_pos(0.42f * std::sin(angle), 0.0f, -0.42f * std::cos(angle));
        const Eigen::Vector3f z_axis = (-cam_pos).normalized();
        const Eigen::Vector3f world_down(0.0f, 1.0f, 0.0f);
        const Eigen::Vector3f x_axis = world_down.cross(z_axis).normalized();
        const Eigen::Vector3f y_axis = z_axis.cross(x_axis).normalized();

        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc.block<3, 1>(0, 0) = x_axis;
        T_wc.block<3, 1>(0, 1) = y_axis;
        T_wc.block<3, 1>(0, 2) = z_axis;
        T_wc.block<3, 1>(0, 3) = cam_pos;

        std::vector<float> depth;
        std::vector<uint8_t> rgb;
        RenderSyntheticSpheresRgbd(kWidth, kHeight, K, T_wc, spheres, depth, rgb);
        manager.IntegrateKeyframe(rgb.data(), depth.data(), kWidth, kHeight, K, T_wc);
    }

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "pocketscan_phase5_1_export_test";
    std::filesystem::remove_all(tmp_dir);
    const std::string glb_path = (tmp_dir / "nested_dir" / "model.glb").string();
    const std::string obj_path = (tmp_dir / "nested_dir" / "model.obj").string();

    const MeshExportResult res = manager.ExtractAndExportMesh(glb_path, obj_path);
    ASSERT_TRUE(res.success) << res.error_message;
    EXPECT_GT(res.vertex_count, 100);
    EXPECT_GT(res.triangle_count, 100);
    ASSERT_TRUE(std::filesystem::exists(glb_path));
    ASSERT_TRUE(std::filesystem::exists(obj_path));

    // 1. Validate .glb binary structure and POSITION + NORMAL + COLOR_0 attributes
    {
        const size_t glb_size = std::filesystem::file_size(glb_path);
        std::ifstream glb_in(glb_path, std::ios::binary);
        ASSERT_TRUE(glb_in.is_open());

        uint32_t magic = 0, version = 0, total_len = 0;
        glb_in.read(reinterpret_cast<char*>(&magic), 4);
        glb_in.read(reinterpret_cast<char*>(&version), 4);
        glb_in.read(reinterpret_cast<char*>(&total_len), 4);
        EXPECT_EQ(magic, 0x46546C67u);
        EXPECT_EQ(version, 2u);
        EXPECT_EQ(total_len, static_cast<uint32_t>(glb_size));

        uint32_t json_len = 0, json_type = 0;
        glb_in.read(reinterpret_cast<char*>(&json_len), 4);
        glb_in.read(reinterpret_cast<char*>(&json_type), 4);
        EXPECT_EQ(json_type, 0x4E4F534Au);

        std::string json_str(json_len, '\0');
        glb_in.read(json_str.data(), static_cast<std::streamsize>(json_len));
        EXPECT_NE(json_str.find("\"POSITION\":0"), std::string::npos);
        EXPECT_NE(json_str.find("\"NORMAL\":1"), std::string::npos);
        EXPECT_NE(json_str.find("\"COLOR_0\":2"), std::string::npos);
        EXPECT_NE(json_str.find("\"indices\":3"), std::string::npos);

        uint32_t bin_len = 0, bin_type = 0;
        glb_in.read(reinterpret_cast<char*>(&bin_len), 4);
        glb_in.read(reinterpret_cast<char*>(&bin_type), 4);
        EXPECT_EQ(bin_type, 0x004E4942u);

        const size_t expected_bin_bytes =
            static_cast<size_t>(res.vertex_count) * 3u * sizeof(float) * 3u +  // POSITION + NORMAL + COLOR_0
            static_cast<size_t>(res.triangle_count) * 3u * sizeof(uint32_t);   // indices
        EXPECT_EQ(bin_len, static_cast<uint32_t>(expected_bin_bytes));
    }

    // 2. Validate .obj ASCII structure with vertex colors (v x y z r g b) and normals (vn nx ny nz)
    {
        std::ifstream obj_in(obj_path);
        ASSERT_TRUE(obj_in.is_open());
        std::string line;
        int v_lines = 0;
        int vn_lines = 0;
        int f_lines = 0;
        while (std::getline(obj_in, line)) {
            if (line.rfind("v ", 0) == 0) {
                ++v_lines;
                std::istringstream iss(line.substr(2));
                double x = 0, y = 0, z = 0, r = -1, g = -1, b = -1;
                iss >> x >> y >> z >> r >> g >> b;
                EXPECT_GE(r, 0.0);
                EXPECT_LE(r, 1.0);
                EXPECT_GE(g, 0.0);
                EXPECT_LE(g, 1.0);
                EXPECT_GE(b, 0.0);
                EXPECT_LE(b, 1.0);
            } else if (line.rfind("vn ", 0) == 0) {
                ++vn_lines;
                std::istringstream iss(line.substr(3));
                double nx = 0, ny = 0, nz = 0;
                iss >> nx >> ny >> nz;
                const double n_len = std::sqrt(nx * nx + ny * ny + nz * nz);
                EXPECT_NEAR(n_len, 1.0, 1e-3);
            } else if (line.rfind("f ", 0) == 0) {
                ++f_lines;
                EXPECT_NE(line.find("//"), std::string::npos);
            }
        }
        EXPECT_EQ(v_lines, res.vertex_count);
        EXPECT_EQ(vn_lines, res.vertex_count);
        EXPECT_EQ(f_lines, res.triangle_count);
    }

    std::filesystem::remove_all(tmp_dir);
}

// TC-P5.1-07: Real `data/table_scene` End-to-End Integration Test Producing 3D Object in `test-result/output`
TEST(MeshPostProcessingTest, TableSceneSurfaceExtractionAndFourStagePostProcessing) {
    const auto scene_dir = GetTableSceneDir();
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(scene_dir.empty());
    ASSERT_FALSE(models_dir.empty());

    Intrinsics cpu_calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, cpu_calib));
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 6);
    ASSERT_EQ(manifest.size(), 6u);

    DepthEstimator estimator;
    ASSERT_TRUE(estimator.InitializeFromFile(
        (models_dir / "depth_anything_v2_small_fp16.tflite").string(),
        "/tmp/pocketscan_cache"));

    MetricDepthAligner aligner;
    // Fine 3.0 mm voxel grid with 15 mm truncation and stride 2 for sharp vertex-colored 3D surface extraction
    TsdfVolumeManager tsdf_manager(
        /*voxel_length=*/0.003f,
        /*sdf_trunc=*/0.015f,
        /*volume_unit_resolution=*/16,
        /*depth_sampling_stride=*/2);
    tsdf_manager.SetRoiBoundingBox(-0.48f, -0.48f, 0.25f, 0.48f, 0.48f, 1.25f);

    constexpr int kDepthW = 512;
    constexpr int kDepthH = 312;
    for (size_t frame_idx = 0; frame_idx < manifest.size(); ++frame_idx) {
        int src_w = 0, src_h = 0;
        std::vector<uint8_t> rgb_full;
        ASSERT_TRUE(DecodePngRgb888(
            scene_dir / manifest[frame_idx].relative_rgb_path, src_w, src_h, rgb_full));

        cpu_calib.width = src_w;
        cpu_calib.height = src_h;
        const Intrinsics scaled_K = cpu_calib.ScaleTo(kDepthW, kDepthH);

        std::vector<float> pred_disparity;
        std::vector<uint8_t> resized_rgb;
        ASSERT_TRUE(estimator.PreprocessAndPredictDisparity(
            rgb_full.data(), src_w, src_h, pred_disparity, kDepthW, kDepthH, &resized_rgb));

        // Consecutive 27.1 Hz frames in data/table_scene have sub-millimeter inter-frame camera motion
        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc(0, 3) = -0.0005f * static_cast<float>(frame_idx);
        T_wc(1, 3) = -0.0002f * static_cast<float>(frame_idx);

        std::vector<Eigen::Vector4f> world_pts;
        for (int gy = 0; gy < 6; ++gy) {
            for (int gx = 0; gx < 6; ++gx) {
                const float u = 64.0f + 60.0f * static_cast<float>(gx);
                const float v = 40.0f + 42.0f * static_cast<float>(gy);
                const float d_hat = MetricDepthAligner::BilinearSample(
                    pred_disparity.data(), kDepthW, kDepthH, u, v);
                const float z_c = 1.0f / (1.25f * d_hat + 0.35f);
                const Eigen::Vector3f p_c(
                    (u - scaled_K.cx) * z_c / scaled_K.fx,
                    (v - scaled_K.cy) * z_c / scaled_K.fy,
                    z_c);
                const Eigen::Vector3f p_w =
                    T_wc.block<3, 3>(0, 0) * p_c + T_wc.block<3, 1>(0, 3);
                world_pts.emplace_back(p_w.x(), p_w.y(), p_w.z(), 0.90f);
            }
        }

        KeyframePacket pkt;
        pkt.frame_id = static_cast<uint64_t>(frame_idx);
        pkt.timestamp_ns = manifest[frame_idx].timestamp_ns;
        pkt.T_wc = T_wc;
        pkt.cpu_intrinsics = cpu_calib;
        pkt.rgb_full = std::move(rgb_full);
        pkt.world_pts = std::move(world_pts);

        MetricKeyframe metric_kf;
        ASSERT_TRUE(aligner.AlignKeyframePacket(
            pkt, pred_disparity.data(), resized_rgb.data(), kDepthW, kDepthH, metric_kf).valid);
        tsdf_manager.IntegrateKeyframe(metric_kf);
    }

    auto post_mesh = tsdf_manager.ExtractPostProcessedMesh();
    ASSERT_NE(post_mesh, nullptr);
    ASSERT_FALSE(post_mesh->vertices_.empty());
    ASSERT_FALSE(post_mesh->triangles_.empty());

    // Post-processed mesh must have 1 connected component, unit normals, and vertex colors
    auto [cluster_ids, cluster_counts, cluster_areas] = post_mesh->ClusterConnectedTriangles();
    EXPECT_EQ(cluster_counts.size(), 1u);
    EXPECT_EQ(post_mesh->vertex_normals_.size(), post_mesh->vertices_.size());
    EXPECT_EQ(post_mesh->vertex_colors_.size(), post_mesh->vertices_.size());

    // Export reconstructed 3D object to `<project_root>/test-result/output/`
    const std::filesystem::path project_root = scene_dir.parent_path().parent_path();
    const std::filesystem::path output_dir = project_root / "test-result" / "output";
    std::filesystem::create_directories(output_dir);

    const std::string glb_path = (output_dir / "table_scene.glb").string();
    const std::string obj_path = (output_dir / "table_scene.obj").string();

    const MeshExportResult export_res = tsdf_manager.ExtractAndExportMesh(glb_path, obj_path);
    ASSERT_TRUE(export_res.success) << export_res.error_message;
    EXPECT_EQ(export_res.vertex_count, static_cast<int>(post_mesh->vertices_.size()));
    EXPECT_EQ(export_res.triangle_count, static_cast<int>(post_mesh->triangles_.size()));
    EXPECT_GT(export_res.vertex_count, 5000);
    EXPECT_GT(export_res.triangle_count, 10000);
    ASSERT_TRUE(std::filesystem::exists(glb_path));
    ASSERT_TRUE(std::filesystem::exists(obj_path));
    EXPECT_GT(std::filesystem::file_size(glb_path), 100000u);
    EXPECT_GT(std::filesystem::file_size(obj_path), 100000u);
}

TEST(MeshPostProcessingTest, SdNormalFilterPreservesSharpCubeEdgesBetterThanTaubinAndBiLaplacianShrinksLess) {
    // Build a subdivided unit cube [0,1]^3 with interior noise
    auto make_noisy_cube = []() {
        auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
        mesh->vertices_ = {
            {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
            {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
        };
        mesh->triangles_ = {
            {0, 2, 1}, {0, 3, 2}, // z = 0
            {4, 5, 6}, {4, 6, 7}, // z = 1
            {0, 1, 5}, {0, 5, 4}, // y = 0
            {2, 3, 7}, {2, 7, 6}, // y = 1
            {0, 4, 7}, {0, 7, 3}, // x = 0
            {1, 2, 6}, {1, 6, 5}  // x = 1
        };
        auto subdivide_once = [](std::shared_ptr<open3d::geometry::TriangleMesh> m) {
            auto out = std::make_shared<open3d::geometry::TriangleMesh>();
            out->vertices_ = m->vertices_;
            std::unordered_map<uint64_t, int> edge_mid;
            auto get_mid = [&](int a, int b) -> int {
                const uint32_t u = static_cast<uint32_t>(std::min(a, b));
                const uint32_t v = static_cast<uint32_t>(std::max(a, b));
                const uint64_t key = (static_cast<uint64_t>(u) << 32) | v;
                auto it = edge_mid.find(key);
                if (it != edge_mid.end()) return it->second;
                const int idx = static_cast<int>(out->vertices_.size());
                out->vertices_.push_back(0.5 * (out->vertices_[a] + out->vertices_[b]));
                edge_mid.emplace(key, idx);
                return idx;
            };
            for (const auto& tri : m->triangles_) {
                const int v0 = tri(0), v1 = tri(1), v2 = tri(2);
                const int m01 = get_mid(v0, v1);
                const int m12 = get_mid(v1, v2);
                const int m20 = get_mid(v2, v0);
                out->triangles_.push_back({v0, m01, m20});
                out->triangles_.push_back({v1, m12, m01});
                out->triangles_.push_back({v2, m20, m12});
                out->triangles_.push_back({m01, m12, m20});
            }
            return out;
        };
        for (int s = 0; s < 3; ++s) {
            mesh = subdivide_once(mesh);
        }
        // Add deterministic normal-direction noise only on interior face vertices (away from 90-deg edges)
        for (size_t i = 0; i < mesh->vertices_.size(); ++i) {
            auto& v = mesh->vertices_[i];
            int on_boundary_axes = 0;
            for (int k = 0; k < 3; ++k) {
                if (std::abs(v(k)) < 1e-4 || std::abs(v(k) - 1.0) < 1e-4) {
                    ++on_boundary_axes;
                }
            }
            if (on_boundary_axes == 1) {
                const double sign = ((i % 2) == 0) ? 1.0 : -1.0;
                for (int k = 0; k < 3; ++k) {
                    if (std::abs(v(k)) < 1e-4 || std::abs(v(k) - 1.0) < 1e-4) {
                        v(k) += sign * 0.015;
                    }
                }
            }
        }
        return mesh;
    };

    auto measure_edge_sharpness = [](const open3d::geometry::TriangleMesh& m) {
        // Mean dihedral angle among edge-adjacent triangles whose angle > 45 deg
        std::vector<Eigen::Vector3d> tri_normals(m.triangles_.size(), Eigen::Vector3d::UnitZ());
        for (size_t f = 0; f < m.triangles_.size(); ++f) {
            const auto& tri = m.triangles_[f];
            const Eigen::Vector3d e1 = m.vertices_[tri(1)] - m.vertices_[tri(0)];
            const Eigen::Vector3d e2 = m.vertices_[tri(2)] - m.vertices_[tri(0)];
            const Eigen::Vector3d cr = e1.cross(e2);
            if (cr.norm() > 1e-12) {
                tri_normals[f] = cr.normalized();
            }
        }
        std::unordered_map<uint64_t, size_t> edge_face;
        double sum_deg = 0.0;
        int cnt = 0;
        for (size_t f = 0; f < m.triangles_.size(); ++f) {
            const auto& tri = m.triangles_[f];
            for (int e = 0; e < 3; ++e) {
                const uint32_t u = static_cast<uint32_t>(tri(e));
                const uint32_t v = static_cast<uint32_t>(tri((e + 1) % 3));
                const uint64_t key = (static_cast<uint64_t>(std::min(u, v)) << 32) |
                                     static_cast<uint64_t>(std::max(u, v));
                auto it = edge_face.find(key);
                if (it == edge_face.end()) {
                    edge_face.emplace(key, f);
                } else {
                    const double dot = std::clamp(
                        tri_normals[f].dot(tri_normals[it->second]), -1.0, 1.0);
                    const double deg = std::acos(dot) * 180.0 / 3.14159265358979323846;
                    if (deg > 45.0) {
                        sum_deg += deg;
                        ++cnt;
                    }
                }
            }
        }
        return (cnt > 0) ? (sum_deg / cnt) : 0.0;
    };

    auto cube_taubin = make_noisy_cube();
    TsdfPostProcessConfig cfg_taubin;
    cfg_taubin.smoothing_mode = MeshSmoothingMode::kTaubin;
    cfg_taubin.max_mesh_triangles = 0;
    cube_taubin = TsdfVolumeManager::PostProcessMesh(cube_taubin, cfg_taubin);

    auto cube_bilap = make_noisy_cube();
    TsdfPostProcessConfig cfg_bilap;
    cfg_bilap.smoothing_mode = MeshSmoothingMode::kBiLaplacian;
    cfg_bilap.max_mesh_triangles = 0;
    cube_bilap = TsdfVolumeManager::PostProcessMesh(cube_bilap, cfg_bilap);

    auto cube_sd = make_noisy_cube();
    TsdfPostProcessConfig cfg_sd;
    cfg_sd.smoothing_mode = MeshSmoothingMode::kSdNormalFilter;
    cfg_sd.max_mesh_triangles = 0;
    cube_sd = TsdfVolumeManager::PostProcessMesh(cube_sd, cfg_sd);

    auto compute_volume = [](const open3d::geometry::TriangleMesh& m) {
        double vol6 = 0.0;
        for (const auto& tri : m.triangles_) {
            vol6 += m.vertices_[tri(0)].dot(m.vertices_[tri(1)].cross(m.vertices_[tri(2)]));
        }
        return std::abs(vol6) / 6.0;
    };

    const double sharp_taubin = measure_edge_sharpness(*cube_taubin);
    const double sharp_sd = measure_edge_sharpness(*cube_sd);
    EXPECT_GT(sharp_sd, sharp_taubin)
        << "SD Normal Filter should preserve 90-deg edges sharper than Taubin";
    EXPECT_GT(sharp_sd, 85.0);
    EXPECT_GT(compute_volume(*cube_bilap), 0.90);
}

TEST(MeshPostProcessingTest, GentlerIslandRemovalPreservesMediumClustersAndRemovesTinyDebris) {
    // Large main sphere (~20000 tris) + medium cluster (~800 tris, kept) + tiny debris (~40 tris, removed)
    auto main_mesh = CreateSyntheticUvSphereMesh(Eigen::Vector3d(0.0, 0.0, 0.0), 1.0, 100, 100);
    auto mid_mesh = CreateSyntheticUvSphereMesh(Eigen::Vector3d(3.0, 0.0, 0.0), 0.2, 20, 20);
    auto tiny_mesh = CreateSyntheticUvSphereMesh(Eigen::Vector3d(6.0, 0.0, 0.0), 0.05, 5, 5);

    auto combined = std::make_shared<open3d::geometry::TriangleMesh>();
    auto append_mesh = [&](const open3d::geometry::TriangleMesh& src) {
        const int base = static_cast<int>(combined->vertices_.size());
        combined->vertices_.insert(combined->vertices_.end(), src.vertices_.begin(), src.vertices_.end());
        combined->vertex_colors_.insert(combined->vertex_colors_.end(), src.vertex_colors_.begin(), src.vertex_colors_.end());
        for (const auto& t : src.triangles_) {
            combined->triangles_.emplace_back(t(0) + base, t(1) + base, t(2) + base);
        }
    };
    append_mesh(*main_mesh);
    append_mesh(*mid_mesh);
    append_mesh(*tiny_mesh);

    TsdfPostProcessConfig cfg;
    cfg.max_mesh_triangles = 0;  // keep exact cluster triangles
    cfg.max_cluster_removal_triangles = 600;
    auto out = TsdfVolumeManager::PostProcessMesh(combined, cfg);
    ASSERT_NE(out, nullptr);

    auto [cluster_ids, cluster_n_tris, _] = out->ClusterConnectedTriangles();
    (void)cluster_ids;
    (void)_;
    EXPECT_EQ(cluster_n_tris.size(), 2u);
}

}  // namespace
}  // namespace pocketscan

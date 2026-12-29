#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace open3d {

namespace camera {

class PinholeCameraIntrinsic {
public:
    int width_ = 0;
    int height_ = 0;
    double fx_ = 0.0;
    double fy_ = 0.0;
    double cx_ = 0.0;
    double cy_ = 0.0;
    Eigen::Matrix3d intrinsic_matrix_ = Eigen::Matrix3d::Identity();

    PinholeCameraIntrinsic() = default;
    PinholeCameraIntrinsic(int width, int height, double fx, double fy, double cx, double cy)
        : width_(width), height_(height), fx_(fx), fy_(fy), cx_(cx), cy_(cy) {
        intrinsic_matrix_ << fx, 0.0, cx,
                             0.0, fy, cy,
                             0.0, 0.0, 1.0;
    }
};

} // namespace camera

namespace geometry {

class Image {
public:
    int width_ = 0;
    int height_ = 0;
    int num_of_channels_ = 0;
    int bytes_per_channel_ = 0;
    std::vector<uint8_t> data_;

    Image& Prepare(int width, int height, int num_of_channels, int bytes_per_channel) {
        width_ = width;
        height_ = height;
        num_of_channels_ = num_of_channels;
        bytes_per_channel_ = bytes_per_channel;
        data_.assign(static_cast<size_t>(width) * height * num_of_channels * bytes_per_channel, 0);
        return *this;
    }
};

class RGBDImage {
public:
    Image color_;
    Image depth_;

    static std::shared_ptr<RGBDImage> CreateFromColorAndDepth(
        const Image& color,
        const Image& depth,
        double depth_scale = 1000.0,
        double depth_trunc = 3.0,
        bool convert_rgb_to_intensity = false);
};

class TriangleMesh {
public:
    std::vector<Eigen::Vector3d> vertices_;
    std::vector<Eigen::Vector3d> vertex_normals_;
    std::vector<Eigen::Vector3d> vertex_colors_;
    std::vector<Eigen::Vector3i> triangles_;
    std::vector<Eigen::Vector3d> triangle_normals_;

    TriangleMesh& RemoveDuplicatedVertices(double eps = 1e-12);
    TriangleMesh& RemoveDegenerateTriangles();
    TriangleMesh& RemoveUnreferencedVertices();
    void RemoveTrianglesByIndex(const std::vector<size_t>& triangle_indices);

    std::tuple<std::vector<int>, std::vector<size_t>, std::vector<double>>
    ClusterConnectedTriangles() const;

    std::shared_ptr<TriangleMesh> FilterSmoothTaubin(
        int number_of_iterations = 1,
        double lambda = 0.5,
        double mu = -0.53) const;

    std::shared_ptr<TriangleMesh> SimplifyQuadricDecimation(
        int target_number_of_triangles) const;

    TriangleMesh& ComputeVertexNormals(bool normalized = true);
};

} // namespace geometry

namespace pipelines {
namespace integration {

enum class TSDFVolumeColorType {
    NoColor = 0,
    RGB8 = 1,
    Gray32 = 2,
};

enum class MeshExtractionMethod {
    SurfaceNets = 0,
    MarchingCubes = 1,
};

class ScalableTSDFVolume {
public:
    ScalableTSDFVolume(
        double voxel_length,
        double sdf_trunc,
        TSDFVolumeColorType color_type,
        int volume_unit_resolution = 16,
        int depth_sampling_stride = 4);

    ~ScalableTSDFVolume();

    void Reset();

    void Integrate(
        const geometry::RGBDImage& image,
        const camera::PinholeCameraIntrinsic& intrinsic,
        const Eigen::Matrix4d& extrinsic,
        float frame_weight = 1.0f);

    std::shared_ptr<geometry::TriangleMesh> ExtractTriangleMesh(
        MeshExtractionMethod method = MeshExtractionMethod::SurfaceNets,
        float min_voxel_weight = 0.50f,
        int voxel_stride = 1);

    std::shared_ptr<geometry::TriangleMesh> ExtractVoxelMesh(
        float min_weight = 0.0f) const;

    size_t ActiveVoxelCount(float min_weight = 0.0f) const;

    size_t AllocatedBlockCount() const noexcept { return blocks_.size(); }

    size_t AllocatedBytesEstimate() const noexcept {
        const size_t voxels_per_block =
            static_cast<size_t>(volume_unit_resolution_) *
            static_cast<size_t>(volume_unit_resolution_) *
            static_cast<size_t>(volume_unit_resolution_);
        return blocks_.size() * (voxels_per_block * sizeof(Voxel) + sizeof(BlockCoord) + 32u);
    }

    bool QueryVoxelAtWorldPoint(
        const Eigen::Vector3d& p_w,
        float& out_tsdf,
        float& out_weight,
        Eigen::Vector3f* out_color = nullptr) const;

private:
    struct Voxel {
        float tsdf = 0.0f;
        float weight = 0.0f;
        float color_weight = 0.0f;
        Eigen::Vector3f color = Eigen::Vector3f::Zero();
    };

    struct BlockCoord {
        int x, y, z;
        bool operator==(const BlockCoord& o) const {
            return x == o.x && y == o.y && z == o.z;
        }
    };

    struct BlockCoordHash {
        size_t operator()(const BlockCoord& c) const {
            const uint64_t p1 = 73856093ULL;
            const uint64_t p2 = 19349663ULL;
            const uint64_t p3 = 83492791ULL;
            return static_cast<size_t>(
                (static_cast<uint64_t>(c.x) * p1) ^
                (static_cast<uint64_t>(c.y) * p2) ^
                (static_cast<uint64_t>(c.z) * p3));
        }
    };

    double voxel_length_;
    double sdf_trunc_;
    TSDFVolumeColorType color_type_;
    int volume_unit_resolution_;
    int depth_sampling_stride_;
    std::unordered_map<BlockCoord, std::vector<Voxel>, BlockCoordHash> blocks_;
};

} // namespace integration
} // namespace pipelines

namespace io {

bool WriteTriangleMesh(
    const std::string& filename,
    const geometry::TriangleMesh& mesh,
    bool write_ascii = false,
    bool compressed = false,
    bool write_vertex_normals = true,
    bool write_vertex_colors = true,
    bool write_triangle_uvs = true,
    bool print_progress = false,
    bool double_sided = true);

} // namespace io

} // namespace open3d

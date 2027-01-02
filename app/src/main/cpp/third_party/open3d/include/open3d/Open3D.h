#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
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
        int volume_unit_resolution = 8,
        int depth_sampling_stride = 4);

    ~ScalableTSDFVolume();

    void Reset();

    void SetMaxMemoryBytes(size_t max_bytes) noexcept {
        max_memory_bytes_ = max_bytes;
        if (max_bytes == 0 || AllocatedBytesEstimate() < max_bytes) {
            memory_budget_reached_ = false;
        }
    }
    size_t GetMaxMemoryBytes() const noexcept { return max_memory_bytes_; }
    bool IsMemoryBudgetReached() const noexcept { return memory_budget_reached_; }
    int VolumeUnitResolution() const noexcept { return volume_unit_resolution_; }
    size_t SlabCount() const noexcept { return block_slabs_.size(); }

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

    size_t BytesPerBlockEstimate() const noexcept {
        return voxels_per_block_ * sizeof(Voxel) + sizeof(BlockCoord) + 32u;
    }

    size_t AllocatedBytesEstimate() const noexcept {
        return blocks_.size() * BytesPerBlockEstimate();
    }

    struct IntegrationDiag {
        size_t valid_depth_px = 0;
        size_t low_weight_px = 0;          // w_obs < 0.15
        size_t far_depth_px = 0;           // d >= 2.0m
        size_t carved_touched_voxels = 0;  // sdf > trunc_eff on weight_q > 0
        size_t carved_erased_voxels = 0;   // old_tsdf < 0 -> new_tsdf >= 0
    };

    struct ExtractionDiag {
        float min_voxel_weight = 0.0f;
        size_t voxels_above_min_weight = 0;
        size_t voxels_below_min_weight = 0;  // 0 < weight < min_voxel_weight
        size_t surface_cells_skipped_low_weight = 0;
    };

    const IntegrationDiag& LastIntegrationDiag() const noexcept { return last_integration_diag_; }
    const ExtractionDiag& LastExtractionDiag() const noexcept { return last_extraction_diag_; }

    bool QueryVoxelAtWorldPoint(
        const Eigen::Vector3d& p_w,
        float& out_tsdf,
        float& out_weight,
        Eigen::Vector3f* out_color = nullptr) const;

private:
    struct Voxel {
        static constexpr float kTsdfScale = 32767.0f;
        static constexpr float kInvTsdfScale = 1.0f / 32767.0f;
        static constexpr float kWeightScale = 512.0f;
        static constexpr float kInvWeightScale = 1.0f / 512.0f;
        static constexpr float kColorScale = 65535.0f;
        static constexpr float kInvColorScale = 1.0f / 65535.0f;

        int16_t tsdf_q = 0;
        uint16_t weight_q = 0;
        uint16_t color_weight_q = 0;
        uint16_t color_r = 0;
        uint16_t color_g = 0;
        uint16_t color_b = 0;

        float Tsdf() const noexcept {
            return static_cast<float>(tsdf_q) * kInvTsdfScale;
        }
        void SetTsdf(float v) noexcept {
            const float c = std::clamp(v, -1.0f, 1.0f);
            tsdf_q = static_cast<int16_t>(std::lround(c * kTsdfScale));
        }

        float Weight() const noexcept {
            return static_cast<float>(weight_q) * kInvWeightScale;
        }
        void SetWeight(float w) noexcept {
            if (w <= 0.0f) {
                weight_q = 0;
                return;
            }
            const float c = std::clamp(w, 0.0f, 127.0f);
            const long q = std::lround(c * kWeightScale);
            weight_q = static_cast<uint16_t>(std::clamp<long>(q, 1L, 65535L));
        }

        float ColorWeight() const noexcept {
            return static_cast<float>(color_weight_q) * kInvWeightScale;
        }
        void SetColorWeight(float cw) noexcept {
            if (cw <= 0.0f) {
                color_weight_q = 0;
                return;
            }
            const float c = std::clamp(cw, 0.0f, 127.0f);
            const long q = std::lround(c * kWeightScale);
            color_weight_q = static_cast<uint16_t>(std::clamp<long>(q, 1L, 65535L));
        }

        Eigen::Vector3f Color() const noexcept {
            return Eigen::Vector3f(
                static_cast<float>(color_r) * kInvColorScale,
                static_cast<float>(color_g) * kInvColorScale,
                static_cast<float>(color_b) * kInvColorScale);
        }
        void SetColor(const Eigen::Vector3f& col) noexcept {
            color_r = static_cast<uint16_t>(std::lround(std::clamp(col.x(), 0.0f, 1.0f) * kColorScale));
            color_g = static_cast<uint16_t>(std::lround(std::clamp(col.y(), 0.0f, 1.0f) * kColorScale));
            color_b = static_cast<uint16_t>(std::lround(std::clamp(col.z(), 0.0f, 1.0f) * kColorScale));
        }
    };
    static_assert(sizeof(Voxel) == 12, "Compact TSDF Voxel must be 12 bytes");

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

    Voxel* GetBlockPtr(uint32_t block_idx) noexcept {
        const size_t slab_idx = static_cast<size_t>(block_idx) / blocks_per_slab_;
        const size_t local_idx = static_cast<size_t>(block_idx) % blocks_per_slab_;
        return block_slabs_[slab_idx].data() + local_idx * voxels_per_block_;
    }

    const Voxel* GetBlockPtr(uint32_t block_idx) const noexcept {
        const size_t slab_idx = static_cast<size_t>(block_idx) / blocks_per_slab_;
        const size_t local_idx = static_cast<size_t>(block_idx) % blocks_per_slab_;
        return block_slabs_[slab_idx].data() + local_idx * voxels_per_block_;
    }

    Voxel* GetOrAllocateBlock(const BlockCoord& bc);

    double voxel_length_;
    double sdf_trunc_;
    TSDFVolumeColorType color_type_;
    int volume_unit_resolution_;
    int depth_sampling_stride_;
    size_t voxels_per_block_ = 0;
    size_t blocks_per_slab_ = 256;
    size_t max_memory_bytes_ = 0;
    bool memory_budget_reached_ = false;
    size_t next_block_slot_ = 0;
    std::deque<std::vector<Voxel>> block_slabs_;
    std::unordered_map<BlockCoord, uint32_t, BlockCoordHash> blocks_;
    IntegrationDiag last_integration_diag_{};
    ExtractionDiag last_extraction_diag_{};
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

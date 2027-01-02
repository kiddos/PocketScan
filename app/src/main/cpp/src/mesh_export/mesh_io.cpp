#include "mesh_export/mesh_io.h"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <system_error>
#include <vector>

#include "mesh_export/mesh_export_log.h"

namespace pocketscan {

namespace {

constexpr size_t kSidecarMagicLen = 4;
constexpr uint32_t kSidecarFormatVersion = 1;
constexpr size_t kSidecarMaxKeyframes = 32;
constexpr int kSidecarMaxDim = 96;
constexpr float kSidecarMinDepthM = 0.05f;
constexpr float kSidecarMaxDepthM = 65.0f;
constexpr float kMetersToMillimeters = 1000.0f;
constexpr float kMillimetersToMeters = 0.001f;
constexpr uint32_t kSidecarMaxNumKeyframes = 256u;
constexpr int32_t kSidecarMaxResolution = 2048;
constexpr size_t kRawMeshMagicLen = 4;
constexpr uint32_t kRawMeshFormatVersion = 1;
constexpr uint32_t kRawMeshMaxVertices = 20000000u;
constexpr uint32_t kRawMeshMaxTriangles = 40000000u;
constexpr double kBytesPerKiB = 1024.0;
constexpr size_t kPoseFloatCount = 16;
constexpr size_t kIntrinsicsFloatCount = 4;

}  // namespace

bool SaveCameraVisibilitySidecar(
    const std::string& path,
    const std::vector<MetricKeyframe>& keyframes,
    bool roi_enabled,
    const Eigen::AlignedBox3f& roi_box) {
    const auto t_start = std::chrono::steady_clock::now();
    if (path.empty() || keyframes.empty()) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        POCKETSCAN_MESH_LOGW("SaveCameraVisibilitySidecar: failed to open \"%s\" for write", path.c_str());
        return false;
    }

    const size_t max_kfs = kSidecarMaxKeyframes;
    const size_t stride = std::max<size_t>(1, keyframes.size() / max_kfs);
    std::vector<const MetricKeyframe*> selected;
    selected.reserve(max_kfs);
    for (size_t i = 0; i < keyframes.size() && selected.size() < max_kfs; i += stride) {
        const auto& kf = keyframes[i];
        if (!kf.metric_depth_m.empty() && kf.depth_intrinsics.width > 0 && kf.depth_intrinsics.height > 0) {
            selected.push_back(&kf);
        }
    }
    if (selected.empty()) {
        return false;
    }

    const char magic[kSidecarMagicLen] = {'P', 'S', 'C', 'M'};
    const uint32_t version = kSidecarFormatVersion;
    const uint32_t roi_flag = (roi_enabled && !roi_box.isEmpty()) ? 1u : 0u;
    const Eigen::Vector3f rmin = roi_flag ? roi_box.min() : Eigen::Vector3f::Zero();
    const Eigen::Vector3f rmax = roi_flag ? roi_box.max() : Eigen::Vector3f::Zero();
    const uint32_t num_kfs = static_cast<uint32_t>(selected.size());

    ofs.write(magic, kSidecarMagicLen);
    ofs.write(reinterpret_cast<const char*>(&version), sizeof(version));
    ofs.write(reinterpret_cast<const char*>(&roi_flag), sizeof(roi_flag));
    ofs.write(reinterpret_cast<const char*>(rmin.data()), 3 * sizeof(float));
    ofs.write(reinterpret_cast<const char*>(rmax.data()), 3 * sizeof(float));
    ofs.write(reinterpret_cast<const char*>(&num_kfs), sizeof(num_kfs));

    for (const MetricKeyframe* kf : selected) {
        const int src_w = kf->depth_intrinsics.width;
        const int src_h = kf->depth_intrinsics.height;
        const int max_dim = std::max(src_w, src_h);
        const float scale = (max_dim > kSidecarMaxDim)
            ? (static_cast<float>(kSidecarMaxDim) / static_cast<float>(max_dim))
            : 1.0f;
        const int dst_w = std::max(1, static_cast<int>(std::lround(src_w * scale)));
        const int dst_h = std::max(1, static_cast<int>(std::lround(src_h * scale)));
        const Intrinsics dst_K = kf->depth_intrinsics.ScaleTo(dst_w, dst_h);

        ofs.write(reinterpret_cast<const char*>(kf->T_wc.data()), kPoseFloatCount * sizeof(float));
        const float k_arr[kIntrinsicsFloatCount] = {dst_K.fx, dst_K.fy, dst_K.cx, dst_K.cy};
        ofs.write(reinterpret_cast<const char*>(k_arr), kIntrinsicsFloatCount * sizeof(float));
        const int32_t wh[2] = {dst_w, dst_h};
        ofs.write(reinterpret_cast<const char*>(wh), 2 * sizeof(int32_t));

        std::vector<uint16_t> depth_mm(static_cast<size_t>(dst_w) * dst_h, 0);
        for (int dy = 0; dy < dst_h; ++dy) {
            const int sy = std::min(src_h - 1, (dy * src_h) / dst_h);
            for (int dx = 0; dx < dst_w; ++dx) {
                const int sx = std::min(src_w - 1, (dx * src_w) / dst_w);
                const float d = kf->metric_depth_m[static_cast<size_t>(sy * src_w + sx)];
                if (std::isfinite(d) && d > kSidecarMinDepthM && d < kSidecarMaxDepthM) {
                    depth_mm[static_cast<size_t>(dy * dst_w + dx)] =
                        static_cast<uint16_t>(std::lround(d * kMetersToMillimeters));
                }
            }
        }
        ofs.write(reinterpret_cast<const char*>(depth_mm.data()),
                  static_cast<std::streamsize>(depth_mm.size() * sizeof(uint16_t)));
    }
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
        POCKETSCAN_MESH_LOGW("SaveCameraVisibilitySidecar: write error for \"%s\"", path.c_str());
    } else {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        POCKETSCAN_MESH_LOGI("SaveCameraVisibilitySidecar: saved %zu kfs (roi=%d, %.1fKB) in %.1fms",
                             selected.size(), roi_flag ? 1 : 0,
                             ec ? -1.0 : static_cast<double>(sz) / kBytesPerKiB,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count());
    }
    return ok;
}

bool LoadCameraVisibilitySidecar(
    const std::string& path,
    std::vector<MetricKeyframe>& out_keyframes,
    bool& out_roi_enabled,
    Eigen::AlignedBox3f& out_roi_box) {
    const auto t_start = std::chrono::steady_clock::now();
    out_keyframes.clear();
    out_roi_enabled = false;
    out_roi_box.setEmpty();
    if (path.empty()) return false;

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        POCKETSCAN_MESH_LOGW("LoadCameraVisibilitySidecar: cannot open \"%s\"", path.c_str());
        return false;
    }

    char magic[kSidecarMagicLen] = {};
    uint32_t version = 0, roi_flag = 0, num_kfs = 0;
    float rmin[3] = {}, rmax[3] = {};
    ifs.read(magic, kSidecarMagicLen);
    ifs.read(reinterpret_cast<char*>(&version), sizeof(version));
    ifs.read(reinterpret_cast<char*>(&roi_flag), sizeof(roi_flag));
    ifs.read(reinterpret_cast<char*>(rmin), 3 * sizeof(float));
    ifs.read(reinterpret_cast<char*>(rmax), 3 * sizeof(float));
    ifs.read(reinterpret_cast<char*>(&num_kfs), sizeof(num_kfs));
    if (!ifs.good() || magic[0] != 'P' || magic[1] != 'S' || magic[2] != 'C' || magic[3] != 'M' ||
        version != kSidecarFormatVersion || num_kfs == 0 || num_kfs > kSidecarMaxNumKeyframes) {
        POCKETSCAN_MESH_LOGW("LoadCameraVisibilitySidecar: invalid header in \"%s\" (ver=%u, num_kfs=%u)",
                             path.c_str(), version, num_kfs);
        return false;
    }

    out_roi_enabled = (roi_flag != 0u);
    if (out_roi_enabled) {
        out_roi_box = Eigen::AlignedBox3f(
            Eigen::Vector3f(rmin[0], rmin[1], rmin[2]),
            Eigen::Vector3f(rmax[0], rmax[1], rmax[2]));
    }

    out_keyframes.reserve(num_kfs);
    for (uint32_t i = 0; i < num_kfs; ++i) {
        MetricKeyframe kf;
        kf.frame_id = i;
        float k_arr[kIntrinsicsFloatCount] = {};
        int32_t wh[2] = {};
        ifs.read(reinterpret_cast<char*>(kf.T_wc.data()), kPoseFloatCount * sizeof(float));
        ifs.read(reinterpret_cast<char*>(k_arr), kIntrinsicsFloatCount * sizeof(float));
        ifs.read(reinterpret_cast<char*>(wh), 2 * sizeof(int32_t));
        if (!ifs.good() || wh[0] <= 0 || wh[1] <= 0 ||
            wh[0] > kSidecarMaxResolution || wh[1] > kSidecarMaxResolution) {
            out_keyframes.clear();
            return false;
        }
        kf.depth_intrinsics = {k_arr[0], k_arr[1], k_arr[2], k_arr[3], wh[0], wh[1]};
        const size_t n_px = static_cast<size_t>(wh[0]) * static_cast<size_t>(wh[1]);
        std::vector<uint16_t> depth_mm(n_px);
        ifs.read(reinterpret_cast<char*>(depth_mm.data()),
                 static_cast<std::streamsize>(n_px * sizeof(uint16_t)));
        if (!ifs.good()) {
            out_keyframes.clear();
            return false;
        }
        kf.metric_depth_m.resize(n_px);
        for (size_t p = 0; p < n_px; ++p) {
            kf.metric_depth_m[p] = (depth_mm[p] > 0)
                ? (static_cast<float>(depth_mm[p]) * kMillimetersToMeters)
                : 0.0f;
        }
        out_keyframes.push_back(std::move(kf));
    }
    POCKETSCAN_MESH_LOGI("LoadCameraVisibilitySidecar: loaded %zu kfs (roi=%d) from \"%s\" in %.1fms",
                         out_keyframes.size(), out_roi_enabled ? 1 : 0, path.c_str(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count());
    return true;
}

bool SaveRawMeshBinary(
    const std::string& path,
    const open3d::geometry::TriangleMesh& mesh) {
    const auto t_start = std::chrono::steady_clock::now();
    if (path.empty() || mesh.vertices_.empty() || mesh.triangles_.empty()) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        POCKETSCAN_MESH_LOGW("SaveRawMeshBinary: failed to open \"%s\" for write", path.c_str());
        return false;
    }

    const char magic[kRawMeshMagicLen] = {'P', 'S', 'M', 'S'};
    const uint32_t version = kRawMeshFormatVersion;
    const uint32_t n_verts = static_cast<uint32_t>(mesh.vertices_.size());
    const uint32_t n_tris = static_cast<uint32_t>(mesh.triangles_.size());
    const bool has_normals = (mesh.vertex_normals_.size() == mesh.vertices_.size());
    const bool has_colors = (mesh.vertex_colors_.size() == mesh.vertices_.size());
    const uint32_t flags = (has_normals ? 1u : 0u) | (has_colors ? 2u : 0u);

    ofs.write(magic, kSidecarMagicLen);
    ofs.write(reinterpret_cast<const char*>(&version), sizeof(version));
    ofs.write(reinterpret_cast<const char*>(&n_verts), sizeof(n_verts));
    ofs.write(reinterpret_cast<const char*>(&n_tris), sizeof(n_tris));
    ofs.write(reinterpret_cast<const char*>(&flags), sizeof(flags));

    std::vector<float> buf(static_cast<size_t>(n_verts) * 3u);
    auto write_vec3 = [&](const std::vector<Eigen::Vector3d>& src) {
        for (size_t i = 0; i < n_verts; ++i) {
            buf[i * 3 + 0] = static_cast<float>(src[i].x());
            buf[i * 3 + 1] = static_cast<float>(src[i].y());
            buf[i * 3 + 2] = static_cast<float>(src[i].z());
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
    };

    write_vec3(mesh.vertices_);
    if (has_normals) write_vec3(mesh.vertex_normals_);
    if (has_colors) write_vec3(mesh.vertex_colors_);

    std::vector<uint32_t> tri_buf(static_cast<size_t>(n_tris) * 3u);
    for (size_t i = 0; i < n_tris; ++i) {
        tri_buf[i * 3 + 0] = static_cast<uint32_t>(mesh.triangles_[i].x());
        tri_buf[i * 3 + 1] = static_cast<uint32_t>(mesh.triangles_[i].y());
        tri_buf[i * 3 + 2] = static_cast<uint32_t>(mesh.triangles_[i].z());
    }
    ofs.write(reinterpret_cast<const char*>(tri_buf.data()), static_cast<std::streamsize>(tri_buf.size() * sizeof(uint32_t)));
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
        POCKETSCAN_MESH_LOGW("SaveRawMeshBinary: write error for \"%s\"", path.c_str());
    } else {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        POCKETSCAN_MESH_LOGI("SaveRawMeshBinary: saved (%u verts, %u tris, flags=%u, %.1fKB) in %.1fms",
                             n_verts, n_tris, flags,
                             ec ? -1.0 : static_cast<double>(sz) / kBytesPerKiB,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count());
    }
    return ok;
}

std::shared_ptr<open3d::geometry::TriangleMesh> LoadRawMeshBinary(
    const std::string& path) {
    const auto t_start = std::chrono::steady_clock::now();
    if (path.empty()) return nullptr;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        POCKETSCAN_MESH_LOGW("LoadRawMeshBinary: cannot open \"%s\"", path.c_str());
        return nullptr;
    }

    char magic[kRawMeshMagicLen] = {};
    uint32_t version = 0, n_verts = 0, n_tris = 0, flags = 0;
    ifs.read(magic, kRawMeshMagicLen);
    ifs.read(reinterpret_cast<char*>(&version), sizeof(version));
    ifs.read(reinterpret_cast<char*>(&n_verts), sizeof(n_verts));
    ifs.read(reinterpret_cast<char*>(&n_tris), sizeof(n_tris));
    ifs.read(reinterpret_cast<char*>(&flags), sizeof(flags));
    if (!ifs.good() || magic[0] != 'P' || magic[1] != 'S' || magic[2] != 'M' || magic[3] != 'S' ||
        version != kRawMeshFormatVersion || n_verts == 0 || n_tris == 0 ||
        n_verts > kRawMeshMaxVertices || n_tris > kRawMeshMaxTriangles) {
        POCKETSCAN_MESH_LOGW("LoadRawMeshBinary: invalid header in \"%s\" (ver=%u, v=%u, t=%u)",
                             path.c_str(), version, n_verts, n_tris);
        return nullptr;
    }

    auto mesh = std::make_shared<open3d::geometry::TriangleMesh>();
    std::vector<float> buf(static_cast<size_t>(n_verts) * 3u);
    auto read_vec3 = [&](std::vector<Eigen::Vector3d>& dst) -> bool {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
        if (!ifs.good()) return false;
        dst.resize(n_verts);
        for (size_t i = 0; i < n_verts; ++i) {
            dst[i] = Eigen::Vector3d(buf[i * 3 + 0], buf[i * 3 + 1], buf[i * 3 + 2]);
        }
        return true;
    };

    if (!read_vec3(mesh->vertices_)) return nullptr;
    if ((flags & 1u) != 0u && !read_vec3(mesh->vertex_normals_)) return nullptr;
    if ((flags & 2u) != 0u && !read_vec3(mesh->vertex_colors_)) return nullptr;

    std::vector<uint32_t> tri_buf(static_cast<size_t>(n_tris) * 3u);
    ifs.read(reinterpret_cast<char*>(tri_buf.data()), static_cast<std::streamsize>(tri_buf.size() * sizeof(uint32_t)));
    if (!ifs.good()) return nullptr;

    mesh->triangles_.resize(n_tris);
    for (size_t i = 0; i < n_tris; ++i) {
        const uint32_t a = tri_buf[i * 3 + 0];
        const uint32_t b = tri_buf[i * 3 + 1];
        const uint32_t c = tri_buf[i * 3 + 2];
        if (a >= n_verts || b >= n_verts || c >= n_verts) {
            return nullptr;
        }
        mesh->triangles_[i] = Eigen::Vector3i(static_cast<int>(a), static_cast<int>(b), static_cast<int>(c));
    }
    POCKETSCAN_MESH_LOGI("LoadRawMeshBinary: loaded (%u verts, %u tris, flags=%u) from \"%s\" in %.1fms",
                         n_verts, n_tris, flags, path.c_str(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count());
    return mesh;
}

}  // namespace pocketscan

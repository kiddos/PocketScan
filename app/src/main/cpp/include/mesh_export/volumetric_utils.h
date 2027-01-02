#pragma once

#include <Eigen/Dense>
#include <open3d/Open3D.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pocketscan {

// Numerical and hashing constants
constexpr float kClosestPointDenomEps = 1e-12f;
constexpr uint64_t kGridHashPrimeX0 = 73856093ULL;
constexpr uint64_t kGridHashPrimeY0 = 19349663ULL;
constexpr uint64_t kGridHashPrimeZ0 = 83492791ULL;
constexpr uint64_t kGridHashPrimeX1 = 2654435761ULL;
constexpr uint64_t kGridHashPrimeY1 = 1597334677ULL;
constexpr uint64_t kGridHashPrimeZ1 = 3812015801ULL;
constexpr double kDefaultMaskedTaubinLambda = 0.5;
constexpr double kDefaultMaskedTaubinMu = -0.53;

// Exact Ericson Voronoi-region closest point on triangle (a, b, c) with barycentric weights.
inline Eigen::Vector3f ClosestPointOnTriangle(
    const Eigen::Vector3f& p,
    const Eigen::Vector3f& a,
    const Eigen::Vector3f& b,
    const Eigen::Vector3f& c,
    float& u,
    float& v,
    float& w) noexcept {
    const Eigen::Vector3f ab = b - a;
    const Eigen::Vector3f ac = c - a;
    const Eigen::Vector3f ap = p - a;
    const float d1 = ab.dot(ap);
    const float d2 = ac.dot(ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        u = 1.0f; v = 0.0f; w = 0.0f;
        return a;
    }

    const Eigen::Vector3f bp = p - b;
    const float d3 = ab.dot(bp);
    const float d4 = ac.dot(bp);
    if (d3 >= 0.0f && d4 <= d3) {
        u = 0.0f; v = 1.0f; w = 0.0f;
        return b;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float denom = d1 - d3;
        v = (denom > kClosestPointDenomEps) ? (d1 / denom) : 0.0f;
        u = 1.0f - v; w = 0.0f;
        return a + v * ab;
    }

    const Eigen::Vector3f cp = p - c;
    const float d5 = ab.dot(cp);
    const float d6 = ac.dot(cp);
    if (d6 >= 0.0f && d5 <= d6) {
        u = 0.0f; v = 0.0f; w = 1.0f;
        return c;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float denom = d2 - d6;
        w = (denom > kClosestPointDenomEps) ? (d2 / denom) : 0.0f;
        u = 1.0f - w; v = 0.0f;
        return a + w * ac;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float denom = (d4 - d3) + (d5 - d6);
        w = (denom > kClosestPointDenomEps) ? ((d4 - d3) / denom) : 0.0f;
        u = 0.0f; v = 1.0f - w;
        return b + w * (c - b);
    }

    const float denom = va + vb + vc;
    const float inv_denom = (denom > kClosestPointDenomEps) ? (1.0f / denom) : 0.0f;
    v = vb * inv_denom;
    w = vc * inv_denom;
    u = 1.0f - v - w;
    return a + ab * v + ac * w;
}

struct GridEdgeKey {
    int32_t x0, y0, z0;
    int32_t x1, y1, z1;
    bool operator==(const GridEdgeKey& o) const noexcept {
        return x0 == o.x0 && y0 == o.y0 && z0 == o.z0 &&
               x1 == o.x1 && y1 == o.y1 && z1 == o.z1;
    }
};

struct GridEdgeKeyHash {
    size_t operator()(const GridEdgeKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.x0)) * kGridHashPrimeX0;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y0)) * kGridHashPrimeY0;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z0)) * kGridHashPrimeZ0;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.x1)) * kGridHashPrimeX1;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.y1)) * kGridHashPrimeY1;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.z1)) * kGridHashPrimeZ1;
        return static_cast<size_t>(h);
    }
};

inline GridEdgeKey MakeCanonicalGridEdgeKey(
    int32_t ax, int32_t ay, int32_t az,
    int32_t bx, int32_t by, int32_t bz) noexcept {
    const bool swap = (ax > bx) ||
                      (ax == bx && ay > by) ||
                      (ax == bx && ay == by && az > bz);
    if (swap) {
        return {bx, by, bz, ax, ay, az};
    }
    return {ax, ay, az, bx, by, bz};
}

// Consistent Kuhn 6-tetrahedra decomposition sharing diagonal (0,0,0) -> (1,1,1).
// All 6 tetrahedra have positive orientation det(v1-v0, v2-v0, v3-v0) == +1.
constexpr int kKuhnTets[6][4] = {
    {0, 1, 3, 7},
    {0, 3, 2, 7},
    {0, 2, 6, 7},
    {0, 6, 4, 7},
    {0, 4, 5, 7},
    {0, 5, 1, 7}
};

constexpr int kCubeCornerOffsets[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}
};

struct MtCorner {
    int32_t gx, gy, gz;
    Eigen::Vector3d pos;
    float phi;
    Eigen::Vector3d color;
    bool has_color;
    bool is_cutaway;
};

template <typename EmitVertFn>
inline void EmitKuhnCube(
    const MtCorner corners[8],
    EmitVertFn&& get_or_create_edge_vert,
    std::vector<Eigen::Vector3i>& out_tris) {
    for (int t = 0; t < 6; ++t) {
        const int* tet = kKuhnTets[t];
        int in_idx[4];
        int out_idx[4];
        int n_in = 0;
        int n_out = 0;
        for (int k = 0; k < 4; ++k) {
            if (corners[tet[k]].phi < 0.0f) {
                in_idx[n_in++] = tet[k];
            } else {
                out_idx[n_out++] = tet[k];
            }
        }
        if (n_in == 0 || n_in == 4) {
            continue;
        }

        auto emit_oriented_tri = [&](int v0, int v1, int v2,
                                     const Eigen::Vector3d& p0,
                                     const Eigen::Vector3d& p1,
                                     const Eigen::Vector3d& p2,
                                     const Eigen::Vector3d& outward_dir) {
            if (v0 == v1 || v1 == v2 || v2 == v0) return;
            const Eigen::Vector3d n = (p1 - p0).cross(p2 - p0);
            if (n.dot(outward_dir) >= 0.0) {
                out_tris.emplace_back(v0, v1, v2);
            } else {
                out_tris.emplace_back(v0, v2, v1);
            }
        };

        if (n_in == 1) {
            const MtCorner& ci = corners[in_idx[0]];
            const MtCorner& co0 = corners[out_idx[0]];
            const MtCorner& co1 = corners[out_idx[1]];
            const MtCorner& co2 = corners[out_idx[2]];
            Eigen::Vector3d p0, p1, p2;
            const int v0 = get_or_create_edge_vert(ci, co0, p0);
            const int v1 = get_or_create_edge_vert(ci, co1, p1);
            const int v2 = get_or_create_edge_vert(ci, co2, p2);
            const Eigen::Vector3d outward = (co0.pos + co1.pos + co2.pos) / 3.0 - ci.pos;
            emit_oriented_tri(v0, v1, v2, p0, p1, p2, outward);
        } else if (n_in == 3) {
            const MtCorner& co = corners[out_idx[0]];
            const MtCorner& ci0 = corners[in_idx[0]];
            const MtCorner& ci1 = corners[in_idx[1]];
            const MtCorner& ci2 = corners[in_idx[2]];
            Eigen::Vector3d p0, p1, p2;
            const int v0 = get_or_create_edge_vert(ci0, co, p0);
            const int v1 = get_or_create_edge_vert(ci1, co, p1);
            const int v2 = get_or_create_edge_vert(ci2, co, p2);
            const Eigen::Vector3d outward = co.pos - (ci0.pos + ci1.pos + ci2.pos) / 3.0;
            emit_oriented_tri(v0, v1, v2, p0, p1, p2, outward);
        } else {
            // n_in == 2, n_out == 2 -> quad (v00, v01, v11, v10)
            const MtCorner& ci0 = corners[in_idx[0]];
            const MtCorner& ci1 = corners[in_idx[1]];
            const MtCorner& co0 = corners[out_idx[0]];
            const MtCorner& co1 = corners[out_idx[1]];
            Eigen::Vector3d p00, p01, p10, p11;
            const int v00 = get_or_create_edge_vert(ci0, co0, p00);
            const int v01 = get_or_create_edge_vert(ci0, co1, p01);
            const int v10 = get_or_create_edge_vert(ci1, co0, p10);
            const int v11 = get_or_create_edge_vert(ci1, co1, p11);
            const Eigen::Vector3d outward = 0.5 * (co0.pos + co1.pos) - 0.5 * (ci0.pos + ci1.pos);
            emit_oriented_tri(v00, v01, v11, p00, p01, p11, outward);
            emit_oriented_tri(v00, v11, v10, p00, p11, p10, outward);
        }
    }
}

inline int FloorDiv(int a, int b) noexcept {
    int d = a / b;
    int r = a % b;
    if (r != 0 && ((a < 0) ^ (b < 0))) --d;
    return d;
}

void ApplyMaskedTaubinSmoothing(
    open3d::geometry::TriangleMesh& mesh,
    const std::vector<bool>& locked,
    int iterations,
    double lambda = kDefaultMaskedTaubinLambda,
    double mu = kDefaultMaskedTaubinMu);

}  // namespace pocketscan

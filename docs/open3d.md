# Open3D Architecture, Pipelines & PocketScan `open3d_mobile` Comparison Notes

**Reference Repository:** [`reference/open3d`](../reference/open3d) (`v0.20.0`, `main` commit `d40a92d1f`)  
**PocketScan Custom Implementation:** [`app/src/main/cpp/third_party/open3d/include/open3d/Open3D.h`](../app/src/main/cpp/third_party/open3d/include/open3d/Open3D.h) (203 LOC) & [`app/src/main/cpp/third_party/open3d/src/open3d_mobile.cpp`](../app/src/main/cpp/third_party/open3d/src/open3d_mobile.cpp) (1,887 LOC)  
**Related PocketScan Targets:** [`app/src/main/cpp/src/tsdf_volume_manager.cpp`](../app/src/main/cpp/src/tsdf_volume_manager.cpp), [`app/src/main/cpp/src/mesh_export/`](../app/src/main/cpp/src/mesh_export/), [`app/src/main/cpp/src/pose_graph.cpp`](../app/src/main/cpp/src/pose_graph.cpp)

## Table of Contents

1. [Overview, Licensing, Build Backends & Android NDK Feasibility](#1-overview-licensing-build-backends--android-ndk-feasibility)
2. [Core Tensor Engine (`cpp/open3d/core/`)](#2-core-tensor-engine-cppopen3dcore)
3. [Legacy vs. Tensor Geometry (`geometry/` vs. `t/geometry/`)](#3-legacy-vs-tensor-geometry-geometry-vs-tgeometry)
4. [Volumetric TSDF Integration: Legacy `ScalableTSDFVolume` vs. Tensor `VoxelBlockGrid`](#4-volumetric-tsdf-integration-legacy-scalabletsdfvolume-vs-tensor-voxelblockgrid)
5. [Pipelines: Registration, PoseGraph, Odometry, Color Map Optimization, SLAM & SLAC](#5-pipelines-registration-posegraph-odometry-color-map-optimization-slam--slac)
6. [Visualization (`Filament`/Vulkan/3DGS) & 3D ML Ops](#6-visualization-filamentvulkan3dgs--3d-ml-ops)
7. [Side-by-Side Comparison: PocketScan `open3d_mobile` vs. Upstream Open3D](#7-side-by-side-comparison-pocketscan-open3d_mobile-vs-upstream-open3d)
8. [Actionable Upgrades for PocketScan & Source-Verified Pitfalls](#8-actionable-upgrades-for-pocketscan--source-verified-pitfalls)

---

## 1. Overview, Licensing, Build Backends & Android NDK Feasibility

Open3D (`v0.20.0`, [`cpp/open3d/version.txt`](../reference/open3d/cpp/open3d/version.txt)) is a C++17 / Python 3D data processing library spanning two parallel API generations inside a single monolithic library (`Open3D::Open3D`):
- **Legacy API (`open3d::{camera, geometry, io, pipelines}`)**: CPU-only, Eigen `double`-backed containers (`std::vector<Eigen::Vector3d>`), historically parallelized with OpenMP and migrated to **oneTBB**.
- **Tensor API (`open3d::{core, t::geometry, t::io, t::pipelines}`)**: Device-agnostic, PyTorch/NumPy-style `core::Tensor` and `TensorMap` architecture targeting **CPU (oneTBB / MKL / OpenBLAS / IPP / ISPC)**, **CUDA**, and **Intel SYCL (oneAPI)** via unified `ParallelFor` and device hash maps.

### Licensing & Third-Party Dependencies ([`LICENSE`](../reference/open3d/LICENSE), [`3rdparty/README.md`](../reference/open3d/3rdparty/README.md), [`CMakeLists.txt`](../reference/open3d/CMakeLists.txt))
- **Core Open3D license:** **MIT** (`Copyright 2018–2026 www.open3d.org`).
- **Third-party licenses:** Mostly permissive (MIT, BSD, Apache-2.0, zlib, Boost, MPL-2.0 for Eigen 3.4), with one copyleft package (`libzmq 4.3.3`, **LGPLv3 + static link exception**) and optional proprietary Intel binaries (**MKL**, **IPP**).
- **Monolithic CMake target (`cpp/open3d/CMakeLists.txt:67-118`):** Aggregates 16+ internal object libraries (`camera`, `core`, `core_impl`, `data`, `geometry`, `tgeometry`, `tgeometry_kernel`, `io`, `tio`, `ml_contrib`, `pipelines`, `tpipelines`, `tpipelines_kernel`, `utility`, `visualization`, `visualization_impl`, plus optional `GUI` and `webrtc_server`) into one `Open3D` target (`BUILD_SHARED_LIBS=ON` default, Release symbol visibility restricted to `*open3d*`).
- **Compute & Rendering Backends:**
  - **CPU:** oneTBB (`>= 2021.4.0`, public header dependency), Eigen 3.4, Intel MKL ILP64 (x86_64) or OpenBLAS + LAPACKE (ARM64), Intel IPP (x86_64 image ops), Embree 4.4.0 (BVH raycasting), optional ISPC SIMD (`x86_64` only).
  - **CUDA (`BUILD_CUDA_MODULE`):** CUDA `>= 11.5`, cuBLAS, cuSOLVER, cuSPARSE, NPP, CUB, CUTLASS, `stdgpu`, Thrust.
  - **SYCL (`BUILD_SYCL_MODULE`):** Mutually exclusive with CUDA/ISPC; uses IntelLLVM/DPC++, oneMKL SYCL, oneDPL, `sycl_tla`, SYCL Embree, and in-tree `SYCLHashBackend`.
  - **Rendering:** Google Filament (Vulkan default on Linux/Windows, Metal on macOS, legacy OpenGL fallback), Vulkan+VMA / Metal compute for 3D Gaussian Splatting, GLFW 3.4 + GLEW 2.3.1 + EGL/X11, Dear ImGui, WebRTC + CivetWeb.

### Why Upstream Open3D Cannot Be Linked Directly on Android NDK
1. **Unconditional desktop graphics:** [`cpp/open3d/CMakeLists.txt:171-183`](../reference/open3d/cpp/open3d/CMakeLists.txt#L171-L183) executes `find_package(OpenGL COMPONENTS EGL REQUIRED)` on non-Apple Unix and links `visualization` (GLFW, GLEW, X11, `tinyfiledialogs`) into `libOpen3D` with no headless/core-only CMake split.
2. **Fortran & BLAS hard requirement on ARM64:** [`CMakeLists.txt:291-293`](../reference/open3d/CMakeLists.txt#L291-L293) forces `USE_BLAS=ON` on ARM64, and [`3rdparty/find_dependencies.cmake:1985-2055`](../reference/open3d/3rdparty/find_dependencies.cmake#L1985-L2055) requires `gfortran` + `libgfortran` to build OpenBLAS/LAPACK from source — absent in Android NDK.
3. **Heavy public & bundled dependencies (~45 packages in `3rdparty/`):** oneTBB (exposed in public headers), VTK 9.1 (built from source on ARM64 for Tensor `TriangleMesh`), Embree 4.4.0, Assimp 5.4.2, libcurl + BoringSSL/OpenSSL, ZeroMQ + msgpack, Qhull, UVAtlas (DirectXMath), Filament, and WebRTC.
4. **Host-arch build assumptions:** [`CMakeLists.txt:13-22`](../reference/open3d/CMakeLists.txt#L13-L22) inspects host `uname -m` rather than cross-compile target ABI, and features like `ProjectImagesToAlbedo` gate on x86_64-only Intel IPP (`Image::HAVE_IPP`).

> **Why PocketScan built `open3d_mobile.cpp`:** PocketScan bypasses all ~45 desktop dependencies with a clean-room 2-file C++20 implementation (`2,090` total LOC) depending solely on **Eigen 3.4 + Abseil (`flat_hash_map`/`flat_hash_set`) + OpenMP + STL**.

---

## 2. Core Tensor Engine (`cpp/open3d/core/`)

### `Tensor`, `Blob`, `Device`, `Dtype`
- **`Device`** ([`core/Device.h:18-115`](../reference/open3d/cpp/open3d/core/Device.h#L18-L115)): `{CPU = 0, CUDA = 1, SYCL = 2}` + `device_id_` (default `"CPU:0"`).
- **`Dtype`** ([`core/Dtype.h:19-143`](../reference/open3d/cpp/open3d/core/Dtype.h#L19-L143)): Runtime descriptor (`Float32/64`, `Int8/16/32/64`, `UInt8/16/32/64`, `Bool`, plus custom POD `Object` types for hash-map values).
- **`Blob` & `Tensor`** ([`core/Blob.h:39-89`](../reference/open3d/cpp/open3d/core/Blob.h#L39-L89), [`core/Tensor.h:30-1502`](../reference/open3d/cpp/open3d/core/Tensor.h#L30-L1502)): Strided view (`shape_`, `strides_`, `data_ptr_`, `std::shared_ptr<Blob>`) with NumPy broadcasting (`Indexer.h`), zero-copy **DLPack** interop (`ToDLPack`/`FromDLPack`), and Eigen converters (`EigenConverter.h`). Lvalue assignment (`a = b`) is shallow; rvalue slice assignment (`a[0] = b`) deep-copies.

### `MemoryManager` & `ParallelFor`
- **`MemoryManager`** ([`core/MemoryManager.h:20-206`](../reference/open3d/cpp/open3d/core/MemoryManager.h#L20-L206), [`MemoryManagerCached.cpp:25-200`](../reference/open3d/cpp/open3d/core/MemoryManagerCached.cpp#L25-L200)): Routes `Malloc`/`Free`/`Memcpy` to `MemoryManagerCPU`, `MemoryManagerCUDA`, or `MemoryManagerSYCL` (`malloc_device` or USM `malloc_shared`). On Unix CUDA, `MemoryManagerCached` wraps allocations in a PyTorch-style caching pool subdividing `RealBlock`s into 8-byte-aligned `VirtualBlock`s with $O(\log N)$ best-fit lookup (`SizeOrder`) and coalescing (`PointerOrder`).
- **`core::ParallelFor`** ([`core/ParallelFor.h:37-246`](../reference/open3d/cpp/open3d/core/ParallelFor.h#L37-L246)):
  - **CPU:** `tbb::parallel_for` over `tbb::blocked_range<int64_t>`.
  - **CUDA:** Grid-stride `ElementWiseKernel_<128, 4>` (512 items/block) on `core::cuda::GetStream()`.
  - **SYCL:** `sycl::nd_range<1>` with event-dependency overloads for out-of-order queues.

### `HashMap`, Nearest Neighbor Search & Linear Algebra
- **`core::HashMap`** ([`core/hashmap/HashMap.h:20-262`](../reference/open3d/cpp/open3d/core/hashmap/HashMap.h#L20-L262)): Structure-of-Arrays (SoA) parallel hash table mapping key tensors to `Int32` `buf_indices` into contiguous `key_buffer` + `value_buffers` (`Insert`, `Activate`, `Find`, `Erase`, `GetActiveIndices`, `Reserve` rehash at ~0.5 load factor, `.npz` Save/Load):
  - **CPU:** `TBBHashBackend` (`tbb::concurrent_unordered_map`, parallelized with grain 64).
  - **CUDA:** `StdGPUHashBackend` (default; `stdgpu::unordered_map` over cached `MemoryManager`) or `SlabHashBackend` (warp-cooperative linked slabs with `SlabNodeManager` pool).
  - **SYCL:** In-tree `SYCLHashBackend` (open-addressing, fingerprints, linear probing, tombstones).
- **`core::nns::NearestNeighborSearch`** ([`core/nns/NearestNeighborSearch.h:29-141`](../reference/open3d/cpp/open3d/core/nns/NearestNeighborSearch.h#L29-L141)): `KnnSearch`, `FixedRadiusSearch` (CSR prefix-sum output), `MultiRadiusSearch`, and `HybridSearch`, returning **squared L2** distances. Backed by `NanoFlannIndex` on CPU; brute-force (`dim < 8, k <= 32`) or tiled BLAS `AddMM(-2 Q P^T) + ||p||^2` + FAISS/heap top-k (`KnnIndex`) and CSR uniform spatial hashing (`FixedRadiusIndex`, cell size $2r$, 8 neighbor bins) on CUDA/SYCL.
- **`core::linalg`**: `Matmul`/`AddMM`, `Solve` (LU), `LeastSquares` (QR/GELSD), `Inverse`, `SVD`, `Det` dispatched to MKL/OpenBLAS, cuBLAS/cuSOLVER, or oneMKL SYCL.

---

## 3. Legacy vs. Tensor Geometry (`geometry/` vs. `t/geometry/`)

| Aspect | Legacy (`open3d::geometry`) | Tensor (`open3d::t::geometry`) |
| :--- | :--- | :--- |
| **Storage** | CPU-only `std::vector<Eigen::Vector3d>` / `Vector3i` (`double`) | Device-agnostic `TensorMap` (`unordered_map<string, Tensor>`, `t/geometry/TensorMap.h`) with arbitrary attributes & dtypes |
| **PointCloud** | `points_`, `normals_`, `colors_`, `covariances_`; `KDTreeFlann`, voxel/FPS downsample, RANSAC planes, DBSCAN, ISS keypoints | `point_attr_` `TensorMap` (supports intensity, Doppler, labels); CPU/CUDA/SYCL kernels; `FromLegacy`/`ToLegacy` |
| **TriangleMesh** | `vertices_`, `triangles_`, `vertex_{normals,colors}_`, `triangle_{normals,uvs}_`, `textures_`; smoothing (Simple/Laplacian/Taubin), Loop/Midpoint subdivision, VertexClustering & QEM simplification, ARAP, Poisson/BPA/AlphaShape | `vertex_attr_` + `triangle_attr_` `TensorMap`s + Filament PBR `Material`; VTK-backed Booleans, `FillHoles`, QEM, Extrude; `ComputeUVAtlas`, `ProjectImagesToAlbedo`, `ComputeTangentSpace` |
| **Image / RGBDImage** | Raw `uint8_t` buffer (`width_`, `height_`, `num_of_channels_`, `bytes_per_channel_`); Gaussian/Sobel filters | `H×W×C` `core::Tensor`; accelerated by Intel IPP (x86_64) and NVIDIA NPP (CUDA) |
| **Volumetric / Spatial** | `VoxelGrid`, pointer-based `Octree`, `ScalableTSDFVolume` | `VoxelBlockGrid` (SoA hashed blocks), `RaycastingScene` (Embree 4.4 BVH) |

### Notable Geometry Algorithms in Upstream Open3D
- **Surface Reconstruction** ([`geometry/TriangleMesh.h:535-605`](../reference/open3d/cpp/open3d/geometry/TriangleMesh.h#L535-L605)):
  - **Screened Poisson** (`SurfaceReconstructionPoisson.cpp`, Kazhdan & Hoppe 2013, `3rdparty/possionrecon` v12.0): `depth=8, scale=1.1, full_depth=5, samples_per_node=1.5, point_weight=2.0`, returning `(mesh, vertex_densities)` for low-density boundary trimming. *(PocketScan already vendors PoissonRecon separately in `third_party/poisson_recon`.)*
  - **Ball Pivoting (BPA)** (`SurfaceReconstructionBallPivoting.cpp`, Bernardini et al. 1999) and **Alpha Shapes** (`SurfaceReconstructionAlphaShape.cpp`, Qhull 3D Delaunay).
- **ARAP Deformation** ([`geometry/TriangleMeshDeformation.cpp:20-205`](../reference/open3d/cpp/open3d/geometry/TriangleMeshDeformation.cpp#L20-L205)): Pre-factorizes cotangent Laplacian via `Eigen::SparseLU` and alternates per-vertex $SO(3)$ SVD (with optional `Smoothed` rotation regularizer $\alpha = 0.01$) and sparse linear solves.
- **`HalfEdgeTriangleMesh`** ([`geometry/HalfEdgeTriangleMesh.h:24-116`](../reference/open3d/cpp/open3d/geometry/HalfEdgeTriangleMesh.h#L24-L116)): Manifold-only half-edge topology (`next_`, `twin_`, CCW `ordered_half_edge_from_vertex_`, boundary loop extraction).
- **`RaycastingScene`** ([`t/geometry/RaycastingScene.h:29-265`](../reference/open3d/cpp/open3d/t/geometry/RaycastingScene.h#L29-L265)): Intel Embree 4.4 BVH supporting `CastRays`, `TestOcclusions`, `ComputeClosestPoints`, `ComputeDistance`, and odd-`nsamples` parity `ComputeSignedDistance`/`ComputeOccupancy`.
- **UV Unwrapping & Texture Baking** ([`t/geometry/kernel/UVUnwrapping.cpp`](../reference/open3d/cpp/open3d/t/geometry/kernel/UVUnwrapping.cpp), [`t/geometry/TriangleMesh.cpp:1516-2245`](../reference/open3d/cpp/open3d/t/geometry/TriangleMesh.cpp#L1516-L2245)): Wraps Microsoft `UVAtlas` (`ComputeUVAtlas`), Embree occlusion-checked softmax albedo projection ($w = |\mathbf{n}\cdot\hat{\mathbf{d}}|/z^2$, currently gated on `Image::HAVE_IPP`), and `mikktspace.c` tangent-space generation.

---

## 4. Volumetric TSDF Integration: Legacy `ScalableTSDFVolume` vs. Tensor `VoxelBlockGrid`

Upstream Open3D contains **two completely different TSDF engines**, both important benchmarks for PocketScan:

### 4.1 Legacy `ScalableTSDFVolume` ([`pipelines/integration/ScalableTSDFVolume.{h,cpp}`](../reference/open3d/cpp/open3d/pipelines/integration/ScalableTSDFVolume.cpp), [`UniformTSDFVolume.{h,cpp}`](../reference/open3d/cpp/open3d/pipelines/integration/UniformTSDFVolume.cpp))
- **Memory layout:** `std::unordered_map<Eigen::Vector3i, VolumeUnit>` (Boost `hash_combine`) storing `std::shared_ptr<UniformTSDFVolume>` blocks of $R^3$ voxels (`volume_unit_resolution = 16`, x-major `x*R^2 + y*R + z`). Each `TSDFVoxel` inherits `geometry::Voxel`, carrying an unused `Eigen::Vector3i grid_index_` (12 B + 4 B pad) + `Eigen::Vector3d color_` (24 B) + `float tsdf_` + `float weight_` = **48 bytes/voxel** (`192 KiB/block`).
- **Integration (`IntegrateWithDepthToCameraDistanceMultiplier`, [`UniformTSDFVolume.cpp:397-492`](../reference/open3d/cpp/open3d/pipelines/integration/UniformTSDFVolume.cpp#L397-L492)):**
  - Block discovery unprojects strided pixels (`depth_sampling_stride = 4`) via `PointCloud::CreateFromDepthImage`, allocates blocks overlapping `[p - sdf_trunc, p + sdf_trunc]`, and loops over blocks **serially** (each block runs `tbb::parallel_for` over `(x, y)` with serial `z`).
  - Voxel center `origin + (x + 0.5, y + 0.5, z + 0.5) * voxel_length`; nearest-neighbor lookup `int(uf + 0.5f)`.
  - **Ray-distance SDF:** $\text{sdf} = (d - z_c)\cdot M(u,v)$ where $M(u,v) = \sqrt{((u-c_x)/f_x)^2 + ((v-c_y)/f_y)^2 + 1}$ (`CreateDepthToCameraDistanceMultiplierFloatImage`).
  - Rejects `sdf <= -sdf_trunc`; truncates `tsdf = min(1.0f, sdf / sdf_trunc)`. No upper cutoff on `sdf`, so voxels in front of the surface inside touched blocks get `tsdf = +1.0` and `weight += 1.0`, **also updating `color_` in free space** (color bleed ahead of surfaces).
  - Constant weight `1.0f` per observation, unbounded `weight_`, `RGB8` stored as `[0, 255]` `double`.
- **Extraction (`ScalableTSDFVolume.cpp:193-336`):**
  - **Single-threaded** Marching Cubes (Paul Bourke tables in [`MarchingCubesConst.h`](../reference/open3d/cpp/open3d/pipelines/integration/MarchingCubesConst.h)), skipping any cube with a corner `weight == 0.0f` (hardcoded, no threshold parameter).
  - Deduplicates vertices globally via `std::unordered_map<Eigen::Vector4i, int>` keyed on `(gx, gy, gz, axis)`.
  - Reverses Bourke winding `(v0, v2, v1)` for outward orientation; leaves **`vertex_normals_` empty**.
  - `ExtractPointCloud` guards zero-crossings with `tsdf ∈ [-0.98, 0.98)` and computes smooth normals via central finite differences (`half_gap = 0.99 * voxel_length`) over trilinearly interpolated TSDF (`GetTSDFAt`).

### 4.2 Modern Tensor `VoxelBlockGrid` ([`t/geometry/VoxelBlockGrid.{h,cpp}`](../reference/open3d/cpp/open3d/t/geometry/VoxelBlockGrid.cpp), [`kernel/VoxelBlockGridImpl.h`](../reference/open3d/cpp/open3d/t/geometry/kernel/VoxelBlockGridImpl.h))
- **SoA Memory Layout:** `core::HashMap` (`Int32[3]` keys → `buf_indices`) indexing flat tensors `(capacity, R, R, R, *C)` in z-y-x order (`(z*R + y)*R + x`, default `block_resolution = 16`, `voxel_size = 0.0058`).
  - **Compact SLAM mode:** `tsdf: Float32(1)`, `weight: UInt16(1)`, `color: UInt16(3)` = **12 bytes/voxel** (`48 KiB/block`, 4× smaller than Legacy).
  - **Accurate / differentiable mode:** `Float32` for all three = **20 bytes/voxel**.
- **`GetUniqueBlockCoordinates` (`VoxelBlockGridCPU.cpp:117-199`):** Subsamples depth by `down_factor = 4`, marches each valid ray across `[max(d - trunc, 0), min(d + trunc, depth_max)]` in 3 intervals (4 samples) where `trunc = voxel_size * trunc_voxel_multiplier` (default `8.0`), inserting block coords into `tbb::concurrent_unordered_set`.
- **`Integrate` (`VoxelBlockGridImpl.h:151-315`):** Flat `ParallelFor` over `num_active_blocks * R^3` voxels; **no `+0.5` voxel-center offset**; truncating cast `int(u)` (nearest-neighbor); **z-difference SDF** `sdf = depth - zc` (drops ray multiplier $M(u,v)$); supports separate `color_intrinsic`; constant weight `1.0`, implicit free-space `+1.0` inside active blocks.
- **`RayCast` (`VoxelBlockGridImpl.h:318-996`):** 2-pass sphere-traced raycaster: Pass 1 (`EstimateRange`) projects active block AABBs into `16×16` tiles at `1/8` resolution for per-tile `[z_min, z_max]`; Pass 2 marches rays with a 1-entry `MiniVecCache`, stepping by `block_size` in empty blocks and `max(voxel_size, tsdf * sdf_trunc)` in occupied blocks, finding zero-crossings with `weight >= weight_threshold` (`3.0f`) and trilinearly interpolating color and analytic TSDF-gradient normals.
- **Parallel 4-Pass `ExtractTriangleMesh` (`VoxelBlockGrid.cpp:427-463`, `VoxelBlockGridImpl.h:1229-1785`):**
  1. Precomputes a **27-neighbor block index table** (`BufferRadiusNeighbors`) via batched `HashMap::Find`, eliminating hash lookups inside voxel loops.
  2. Allocates dense `mesh_structure(n_blocks, R, R, R, 4)` (3 owned-edge vertex slots + `table_idx`).
  3. **Pass 0:** Parallel cube classification (`weight > weight_threshold`, default `3.0f`) flagging needed `+x/+y/+z` edges as `-1`.
  4. **Pass 1–2:** Atomic edge count + parallel vertex allocation with linear interpolation and **analytic TSDF central-difference vertex normals** (`DeviceGetNormal`: `tsdf(x+1) - tsdf(x-1)` interpolated across the edge).
  5. **Pass 3:** Parallel triangle emission with reversed winding (`triangle_ptr[2 - v]`), then slices to actual count.

---

## 5. Pipelines: Registration, PoseGraph, Odometry, Color Map Optimization, SLAM & SLAC

### 5.1 Registration & Global Optimization ([`pipelines/registration/`](../reference/open3d/cpp/open3d/pipelines/registration/), [`t/pipelines/registration/`](../reference/open3d/cpp/open3d/t/pipelines/registration/))
- **ICP Variants** (`max_iteration = 30`, `relative_fitness = relative_rmse = 1e-6`):
  - **Point-to-Point:** Closed-form Umeyama/Kabsch SVD (`with_scaling = false` default).
  - **Point-to-Plane & Symmetric ICP:** Linearized 6-DOF Gauss–Newton minimizing $\sum \rho((Tp_s - q_t)^\top n_t)$ or $\sum \rho((p-q)^\top(n_p + n_q))$ with pluggable `RobustKernel`.
  - **Colored ICP (`ColoredICP.{h,cpp}`, Park et al. ICCV 2017):** Jointly optimizes $E = \lambda E_G + (1 - \lambda) E_C$ (`lambda_geometric = 0.968`) using precomputed tangent-plane color gradients $\mathbf{d}_q$.
  - **Generalized ICP (`GeneralizedICP.{h,cpp}`, Segal et al. RSS 2009):** Builds planar covariances $C = R_n \operatorname{diag}(\varepsilon, 1, 1) R_n^\top$ ($\varepsilon = 10^{-3}$), forms $W = (C_t + C_s)^{-1/2}$, and solves IRLS with $J = W[-[v_s]_\times \mid I_3]$.
  - **Doppler ICP (`t/pipelines/registration/TransformationEstimation.h:352-498`, Hexsel et al. RSS 2022):** Tensor-only joint geometric + radial-velocity objective for FMCW LiDAR.
  - **3D NDT (`NormalDistributionsTransform.h`):** Voxelized Gaussian target distributions (`voxel_size = 1.0`, `min_points_per_voxel = 6`, 7-voxel lookup).
- **Robust Kernels (`RobustKernel.h:40-193`):** `L2`, `L1`, `Huber(k)`, `Cauchy(k)` ($w = 1/(1+(r/k)^2)$), `GemanMcClure(k)` ($w = k/(k+r^2)^2$), `Tukey(k)` ($w = (1-(r/k)^2)^2$ for $|r| \le k$).
- **Global Registration:** 33-D `ComputeFPFHFeature` + `RegistrationRANSACBasedOnFeatureMatching` (adaptive iteration bound with `EdgeLength`/`Distance`/`Normal` checkers) and **Fast Global Registration** (`FastGlobalRegistration.h`, Zhou et al. ECCV 2016: reciprocal + tuple compatibility + 64-iter GNC Geman–McClure shrinking $\mu$ by `1.4`).
- **PoseGraph Global Optimization ([`GlobalOptimization.cpp:25-250`](../reference/open3d/cpp/open3d/pipelines/registration/GlobalOptimization.cpp#L25-L250), Choi et al. CVPR 2015):**
  Optimizes poses $\mathbf{T}$ and per-edge line-process confidences $l_{pq} \in [0, 1]$ on uncertain loop closures:
  $$E(\mathbf{T}, \mathbf{l}) = \sum_{(p,q)} l_{pq}\,\boldsymbol{\zeta}_{pq}^\top \Lambda_{pq} \boldsymbol{\zeta}_{pq} + \sum_{\text{uncertain}} \mu (\sqrt{l_{pq}} - 1)^2, \qquad l_{pq} = \left(\frac{\mu}{\mu + \boldsymbol{\zeta}_{pq}^\top \Lambda_{pq} \boldsymbol{\zeta}_{pq}}\right)^2$$
  via `GlobalOptimizationLevenbergMarquardt` (defaults: `max_correspondence_distance = 0.075`, `edge_prune_threshold = 0.25`, `max_iteration = 100`), pruning loop closures with $l_{pq} < 0.25$.

### 5.2 RGB-D Odometry ([`pipelines/odometry/`](../reference/open3d/cpp/open3d/pipelines/odometry/), [`t/pipelines/odometry/`](../reference/open3d/cpp/open3d/t/pipelines/odometry/))
- **Legacy:** Coarse-to-fine 3-level pyramid (`{20, 10, 5}` iters, `depth_diff_max = 0.03`, `depth_max = 4.0`) with `ColorTerm` (Steinbrücker 2011) and `HybridTerm` (Park 2017, $\lambda_{\text{depth}} = 0.968$).
- **Tensor (`RGBDOdometryMultiScale`):** Adds `Method::PointToPlane` alongside `Intensity` and `Hybrid`, plus explicit Huber robust losses (`depth_outlier_trunc = 0.07`, `depth_huber_delta = 0.05`, `intensity_huber_delta = 0.1`).

### 5.3 Color Map Optimization ([`pipelines/color_map/`](../reference/open3d/cpp/open3d/pipelines/color_map/))
Implements **Zhou & Koltun (ECCV 2014)** to sharpen vertex colors on reconstructed meshes despite residual pose/depth/lens distortion:
1. **Preprocessing (`ColorMapUtils.cpp`):** Builds Gaussian-3 smoothed float grayscale + Sobel gradients, dilated depth-discontinuity masks (`threshold = 0.1 m`, `half_dilation = 3 px`), and bidirectional vertex↔image visibility (`depth <= 2.5 m`, `|z_mesh - z_depth| <= 0.03 m`).
2. **Non-Rigid Warping (`NonRigidOptimizer.cpp:133-436`, `ImageWarpingField.h`):** Attaches a 2D bilinear anchor grid $F_c(u, v)$ (`number_of_vertical_anchors = 16`) per camera and alternates:
   - **Proxy intensity step:** Sets per-vertex grayscale $C(v)$ to the mean warped intensity across visible cameras.
   - **Per-camera joint pose + warp step (embarrassingly parallel across cameras):** Each visible vertex contributes a **14-entry sparse Jacobian** (`6` pose DOFs + `8` surrounding 2D anchor DOFs), regularized by $w^2 \|F_c - F_{c,\text{init}}\|^2$ (`non_rigid_anchor_point_weight = 0.316`), updating $T_c \leftarrow \exp(\delta\xi_c) T_c$ and $F_c$.
3. **Final Coloring:** Averages warped RGB samples per vertex; invisible vertices inherit colors from `3`-NN visible vertices.

### 5.4 Tensor SLAM & SLAC ([`t/pipelines/slam/`](../reference/open3d/cpp/open3d/t/pipelines/slam/), [`t/pipelines/slac/`](../reference/open3d/cpp/open3d/t/pipelines/slac/))
- **Tensor SLAM (`slam::Model`):** Wraps `VoxelBlockGrid` (`block_resolution = 16`, `block_count = 1000`) in a KinectFusion loop: `SynthesizeModelFrame` (raycast) → `TrackFrameToModel` (multi-scale `PointToPlane` RGB-D odometry `{6, 3, 1}`) → `UpdateFramePose` → `Integrate` → `ExtractTriangleMesh` (`weight_threshold = 3.0`).
- **Tensor SLAC (`slac::ControlGrid`, `SLACOptimizer` — Zhou & Koltun CVPR 2014):** Spatially hashed 3D camera-space deformation lattice (`grid_size = 0.375 m`, trilinear 8-corner embedding) jointly optimizing $6 N_{\text{fragments}} + 3 N_{\text{grid\_nodes}}$ variables via dense normal equations (`AtA.Solve(-Atb)`) to remove systematic depth-camera warp across loop-closed fragments.

---

## 6. Visualization (`Filament`/Vulkan/3DGS) & 3D ML Ops

- **Visualization ([`cpp/open3d/visualization/`](../reference/open3d/cpp/open3d/visualization/)):** Combines legacy OpenGL/GLFW `Visualizer` with a modern **Google Filament PBR renderer** (`Vulkan` default on Linux/Win, `Metal` on macOS), **Dear ImGui** retained-mode GUI (`ImguiFilamentBridge`), remote browser streaming via **WebRTC + CivetWeb**, and a dedicated Vulkan/Metal compute **3D Gaussian Splatting** renderer (`rendering/gaussian_splat/`, `.spz` compressed splat I/O).
- **3D ML Ops ([`cpp/open3d/ml/`](../reference/open3d/cpp/open3d/ml/)):** Shared CPU/CUDA/SYCL kernels (`continuous_conv`, `sparse_conv`, `KnnSearch`/`RadiusSearch`/`FixedRadiusSearch`, `VoxelPooling`, `GridSubsampling`, `BallQuery`, FPS, PVCNN `TrilinearDevoxelize`, 3D BEV IoU & NMS) wrapped as zero-copy custom ops for **PyTorch** and **TensorFlow**.

---

## 7. Side-by-Side Comparison: PocketScan `open3d_mobile` vs. Upstream Open3D

### 7.1 Architectural Relationship & Dependency Footprint

PocketScan's `app/src/main/cpp/third_party/open3d/` is **not** a patched fork of upstream Open3D source files; it is a **clean-room mobile reimplementation** (`Open3D.h`, 203 LOC + `open3d_mobile.cpp`, 1,887 LOC) preserving Open3D's exact C++ namespaces and primary signatures (`open3d::camera::PinholeCameraIntrinsic`, `open3d::geometry::{Image, RGBDImage, TriangleMesh}`, `open3d::pipelines::integration::ScalableTSDFVolume`, `open3d::io::WriteTriangleMesh`) while heavily customizing TSDF integration, mesh extraction, decimation, and GLB export for monocular/ARCore mobile scanning.

| Dimension | PocketScan `open3d_mobile` | Upstream Legacy Open3D (`v0.20.0`) | Upstream Tensor Open3D (`v0.20.0`) |
| :--- | :--- | :--- | :--- |
| **Source footprint** | 2 files (`2,090` LOC total) | Hundreds of files across 16+ modules | Hundreds of files + CPU/CUDA/SYCL kernels |
| **Dependencies** | Eigen 3.4, Abseil (`flat_hash_{map,set}`), OpenMP, STL | oneTBB, Eigen, BLAS/LAPACK, Assimp, tinygltf, rply, Qhull, OpenGL/GLFW/Filament/VTK (~45 deps) | Same + CUDA/SYCL/IPP/NPP/Embree/UVAtlas |
| **Android NDK ready** | Yes (`arm64-v8a`, `x86_64`, Linux host) | No (EGL/GLFW/gfortran/TBB/VTK blockers) | No |
| **Threading model** | OpenMP (`#pragma omp parallel for schedule(dynamic)`) on TSDF block loop; serial extraction/mesh ops | oneTBB (`tbb::parallel_for`) on inner `(x,y)` block loops, Taubin, clustering; serial MC extraction | `core::ParallelFor` (TBB / CUDA / SYCL) across all TSDF, MC, and raycast passes |

### 7.2 `PinholeCameraIntrinsic`, `Image` & `RGBDImage`

| Component | PocketScan (`Open3D.h`, `open3d_mobile.cpp:15-40`) | Upstream Open3D (`camera/`, `geometry/`) |
| :--- | :--- | :--- |
| **`PinholeCameraIntrinsic`** | `width_=0, height_=0`; stores **public scalars `fx_, fy_, cx_, cy_`** alongside `intrinsic_matrix_` (zero skew, fast hot-loop access). No presets or getters. | `width_=-1, height_=-1`; stores only `intrinsic_matrix_` (supports skew `(0,1)`), `PrimeSense`/`Kinect2` presets, `SetIntrinsics`/`GetFocalLength`/`GetPrincipalPoint`/`IsValid`. |
| **`Image::Prepare`** | `data_.assign(static_cast<size_t>(w)*h*ch*bpc, 0)` — **zero-initialized** and `size_t` overflow-safe. | `data_.resize(w * h * ch * bpc)` — unzeroed, signed `int` multiplication before conversion. |
| **`RGBDImage::CreateFromColorAndDepth` default `convert_rgb_to_intensity`** | Default **`false`** (parameter ignored; always keeps raw `color` copy). | Default **`true`** (converts 3-ch RGB to BT.601 float32 grayscale unless explicitly set `false`). |
| **Depth scaling & validity filter** | `(d > 0.0 && d <= depth_trunc) ? float(d) : 0.0f` — explicitly filters `<= 0` and **`NaN`**; inclusive upper bound `<=`. | `if (*p >= depth_trunc) *p = 0.0f` (`Image.cpp:89-101`) — exclusive upper bound `>=`; **does not clear negative or `NaN` depth values**. |
| **Image helpers** | Minimal (`Prepare` only). | `PointerAt`, bilinear `FloatValueAt`, `CreateFloatImage`, `CreateDepthToCameraDistanceMultiplierFloatImage`, Gaussian/Sobel filters, Redwood/TUM/SUN3D/NYU factories. |

### 7.3 `ScalableTSDFVolume` — Data Structures & Memory Footprint

| Aspect | PocketScan (`Open3D.h:112-186`) | Upstream Legacy (`ScalableTSDFVolume.h`, `UniformTSDFVolume.h`) | Upstream Tensor (`VoxelBlockGrid`) |
| :--- | :--- | :--- | :--- |
| **Voxel representation** | AoS `Voxel { float tsdf, weight, color_weight; Vector3f color; }` | AoS `TSDFVoxel : Voxel { Vector3i grid_index_ [unused]; Vector3d color_; float tsdf_, weight_; }` | SoA tensors `(cap, R, R, R, C)` (`tsdf`, `weight`, `color`) |
| **Bytes / voxel ($16^3$ block)** | **24 B** (`96 KiB/block`) | **48 B** (`192 KiB/block`, 2× larger) | **12 B** (`Float32/UInt16/UInt16`) or **20 B** (`Float32` all) |
| **Block container** | `absl::flat_hash_map<BlockCoord, std::vector<Voxel>>` (SwissTable, `AbslHashValue`, no `shared_ptr` indirection) | `std::unordered_map<Vector3i, VolumeUnit>` (node-based, `shared_ptr<UniformTSDFVolume>` indirection, Boost `hash_combine`) | `core::HashMap` (`TBB` / `StdGPU` / `Slab` / `SYCL`) |
| **Voxel indexing order** | z-major `(vz * R + vy) * R + vx` (x-contiguous) | x-major `(x * R + y) * R + z` (z-contiguous) | z-major `(z * R + y) * R + x` (x-contiguous) |
| **Extra introspection / debug APIs** | `ActiveVoxelCount(min_w)`, `AllocatedBlockCount()`, `AllocatedBytesEstimate()`, `QueryVoxelAtWorldPoint(p_w, ...)`, `ExtractVoxelMesh(min_w)` | `ExtractPointCloud()`, `ExtractVoxelPointCloud()` (point cloud, not cube mesh); no `QueryVoxelAtWorldPoint` or memory estimator | `RayCast()`, `ExtractPointCloud()`, `GetAttribute()`, `HashMap::Size()` |

> **Pointer-stability note in PocketScan:** Because `absl::flat_hash_map` invalidates value pointers on rehash, [`open3d_mobile.cpp:777-817`](../app/src/main/cpp/third_party/open3d/src/open3d_mobile.cpp#L777-L817) explicitly calls `blocks_.reserve(blocks_.size() + touched_blocks.size())` and completes all insertions *before* collecting `std::vector<Voxel>*` pointers into `active_blocks` for the parallel OpenMP loop.

### 7.4 `ScalableTSDFVolume::Integrate` — Deep Algorithmic Comparison

This is the single largest area where PocketScan diverges from and substantially extends upstream Open3D to handle noisy monocular depth (`Depth Anything V2/3`, `MoGe-2`, `Depth Pro 2`) and ARCore VIO drift:

| Feature | PocketScan (`open3d_mobile.cpp:624-905`) | Upstream Legacy (`ScalableTSDFVolume.cpp:34-97`, `UniformTSDFVolume.cpp:397-492`) | Upstream Tensor (`VoxelBlockGridImpl.h:151-315`) |
| :--- | :--- | :--- | :--- |
| **Signature** | Adds `float frame_weight = 1.0f` (clamped `[0.05, 2.0]`) for per-keyframe alignment confidence | No frame weight | No frame weight |
| **Block discovery** | Adaptive stride `clamp(min(W,H)/96, 1, stride)`; ray-steps `[-trunc_d, +trunc_d]` with `ceil(trunc_d / (0.5*unit_len))` steps **plus** scans all existing frustum blocks (`c_c.z ∈ (0.05, 5.0)`) for carving | Unprojects strided depth via `PointCloud::CreateFromDepthImage(..., 1000.0, 1000.0)` (**broken in `v0.20.0`** — see §8!) and inserts AABB `[p ± sdf_trunc]` | Stride 4; ray-steps `[d - trunc, d + trunc]` in 3 intervals (4 samples) |
| **Parallelism** | **Outer block-level OpenMP** (`schedule(dynamic)`) over `active_blocks` | Serial across blocks; inner TBB over `(x, y)` per block | Flat `ParallelFor` over `num_active_blocks * R^3` |
| **Voxel-center & projection** | `+0.5` voxel center; `std::round(uf)` + **smoothness-guarded bilinear depth** (2×2 bilinear if all 4 taps $> 0.05\text{ m}$ and $(d_{\max}-d_{\min}) \le 0.03\,d_{\text{nn}}$) | `+0.5` voxel center; nearest-neighbor `int(uf + 0.5f)` | **No `+0.5` voxel center**; nearest-neighbor `int(u)` |
| **SDF metric** | Z-difference `d - x_c.z` | Projective ray distance `(d - z_c) * M(u, v)` | Z-difference `d - z_c` |
| **Truncation band $\tau$** | **Depth-adaptive:** $\tau(z) = \min(2.5\tau_0, \max(\tau_0, 0.025\max(0, z - 0.55)))$ | Constant `sdf_trunc_` | Constant `voxel_size * trunc_voxel_multiplier` |
| **Observation weighting** | **4-factor per-pixel confidence `weight_map`:** (1) depth-edge attenuation (`rel_grad > 0.025` → down to `0.20`), (2) grazing-angle attenuation ($\cos\theta < 0.50 \implies \theta > 60^\circ$ → down to `0.15`), (3) smoothstep border vignette (central 70% full, outer tapers to `0.25`), (4) inverse-square range decay $\text{clamp}((0.85/d)^2, 0.12, 1.0)$; × `frame_weight`; TSDF weight **capped at `100.0`** | Constant `1.0` per voxel, **unbounded** | Constant `1.0` per voxel, **unbounded** (`UInt16` wraps after 65,535 frames) |
| **Free-space carving** | Explicit carving of *existing* occupied voxels (`vox.weight > 0`) across **all frustum-visible allocated blocks** (no empty-space allocation); rescales carving weight from surface depth `d` to voxel depth `x_c.z` via `w_obs * (wz_vox / wz_surf)` (capped at `fw`) so background rays cleanly erase foreground ghosts | Implicit `+1.0` only inside blocks touched near the surface; does **not** carve foreground blocks along the ray | Implicit `+1.0` only inside active blocks |
| **Color fusion** | **Independent `color_weight`** (capped `100.0`); updates only inside `|sdf| <= min(trunc_eff, 2*sdf_trunc_)` with **Gaussian band weight** $\exp(-3.5(\text{sdf}/\text{color\_trunc})^2)$; **bilinear RGB sampling** in `[0, 1]` `Vector3f` | Coupled to TSDF `weight_`; nearest-neighbor RGB in `[0, 255]` `Vector3d`; **contaminates color in free space** (`sdf > trunc`) | Coupled to TSDF `weight`; nearest-neighbor RGB in `[0, 255]` `UInt16`/`Float32`; updates color in free space |

### 7.5 `ExtractTriangleMesh` & `ExtractVoxelMesh`

| Aspect | PocketScan (`open3d_mobile.cpp:1265-1677`) | Upstream Legacy (`ScalableTSDFVolume.cpp:193-336`) | Upstream Tensor (`VoxelBlockGridImpl.h:1229-1785`) |
| :--- | :--- | :--- | :--- |
| **Extractors** | **Dual:** `MeshExtractionMethod::SurfaceNets` (default in header) **and** `MarchingCubes` (default in `TsdfVolumeManager`) | `MarchingCubes` only | `MarchingCubes` only |
| **Surface Nets (`open3d_mobile.cpp:1428-1586`)** | Dual contouring averaging zero-crossings per dual cell, emitting 2 tris/crossing edge; supports **`voxel_stride`** (e.g., `stride = 2` for fast live AR preview meshes) | **Not available** | **Not available** |
| **Weight threshold** | Configurable `min_voxel_weight` (default `0.50f`, checks `>=`) | Hardcoded `w == 0.0f` reject (no threshold param) | Configurable `weight_threshold` (default `3.0f`, checks `>`) |
| **Marching Cubes dedup & parallelism** | Single-threaded; `absl::flat_hash_map<EdgeKey, int>` (`AbslHashOf(x, y, z, axis)`); same Bourke tables & outward `(i0, i2, i1)` winding | Single-threaded; `std::unordered_map<Vector4i, int>`; same Bourke tables & outward `(v0, v2, v1)` winding | **Parallel 4-pass** using precomputed 27-neighbor table + dense `(n_blocks, R, R, R, 4)` `mesh_structure` tensor (no hash map) |
| **Color interpolation** | Checks `color_weight > 0` on both endpoints (falls back to valid endpoint so uncolored carved neighbors never darken vertices) | Unconditional linear blend of `c0, c1` | Unconditional linear blend of `c0, c1` |
| **Vertex normals** | Calls `ComputeVertexNormals()` (area-weighted mesh face cross products) | **Not computed** (`vertex_normals_` left empty) | **Analytic TSDF central-difference gradient normals** interpolated along edge |
| **Voxel visualization** | `ExtractVoxelMesh(min_weight)`: builds 8-vert/12-tri colored cubes per active voxel (with blue/red TSDF fallback if uncolored) | `ExtractVoxelPointCloud()`: emits point cloud of voxel centers where `tsdf ∈ [-0.98, 0.98)` | `ExtractPointCloud()` (zero-crossing surface points) |

### 7.6 `TriangleMesh` Cleanup, Smoothing & QEM Simplification

| Method | PocketScan (`open3d_mobile.cpp:42-606`) | Upstream Open3D (`TriangleMesh.cpp`, `TriangleMeshSimplification.cpp`) |
| :--- | :--- | :--- |
| **`RemoveDuplicatedVertices`** | Spatial hash quantization with **`double eps = 1e-12`** (`llround(v / eps)` in `absl::flat_hash_map`); keeps first vertex's color/normal. | Exact `(x, y, z)` tuple equality (no `eps`); separate KD-tree `MergeCloseVertices(eps)` averages attributes. |
| **`RemoveDegenerateTriangles` / `RemoveUnreferencedVertices` / `RemoveTrianglesByIndex`** | Index-only degeneracy check; compacts `vertices_`, `vertex_colors_`, `vertex_normals_`. Does not maintain `triangle_normals_`, `triangle_uvs_`, or `adjacency_list_`. | Same core logic; also compacts `triangle_normals_` and (in `RemoveTrianglesByIndex`) `triangle_uvs_`, and refreshes `adjacency_list_`. |
| **`ClusterConnectedTriangles`** | **Vertex-connected** BFS (`vert_to_tris`, `open3d_mobile.cpp:154-180`): triangles sharing a single pinch vertex are merged into one cluster. | **Edge-connected** BFS (`GetEdgeToTrianglesMap()`, `TriangleMesh.cpp:1499-1561`): pinch-vertex-only touches stay separate clusters. |
| **`ComputeVertexNormals`** | Area-weighted `(v1-v0) × (v2-v0)`; zero-length fallback **`(0, 1, 0)`**; does not fill `triangle_normals_`. | Area-weighted via `ComputeTriangleNormals(false)`; zero-length fallback **`(0, 0, 1)`**; fills `triangle_normals_`. |
| **`FilterSmoothTaubin`** | Single-threaded; **uniform combinatorial weights** ($1/|\mathcal{N}(i)|$); vertex positions only (no `FilterScope`). | TBB-parallel; **inverse-edge-length weights** $w_{ij} = 1/(\|p_i - p_j\| + 10^{-12})$ recomputed every pass; supports `FilterScope {All, Color, Normal, Vertex}`. |
| **`SimplifyQuadricDecimation`** | • **Unweighted** unit-plane quadrics (`Kp = p p^T`), **no boundary-plane penalty**.<br>• Adds **$10^{-4}\|p_v - p_u\|^2$ edge-length regularizer** so flat regions decimate uniformly without slivers.<br>• Evaluates `pu`, `pv`, `pmid` + analytic `A.ldlt().solve(b)` (`|det| > 1e-9`) **clamped to within $2\times$ edge length of `pmid`** (prevents spikes).<br>• **Exact Link Condition** ($N(u) \cap N(v) = \text{Opp}(u,v)$ + blocks interior edge between two boundary vertices) to strictly preserve 2-manifoldness & watertightness.<br>• Stricter normal-flip guard: $\cos\theta \le 0.2$ ($\approx 78.5^\circ$).<br>• Blends vertex colors by `blend_t ∈ {0, 0.5, 1}` matching chosen placement; stops only at `target_number_of_triangles`. | • **Area-weighted** plane quadrics + **perpendicular boundary-plane penalty** (`boundary_weight = 1.0`) preserving open-mesh borders.<br>• No edge-length regularizer.<br>• Uses analytic `-A.ldlt().solve(b)` whenever `|det| > 1e-4` (**no distance bound**), else best of `v0, v1, vmid`.<br>• 1-ring occurrence heuristic (`vert_count >= 2`) instead of exact link condition.<br>• Normal-flip guard `< 0` ($90^\circ$) + sliver area guard `area_after < 0.001 * area_before`.<br>• Fixed `0.5` midpoint blend on colors & normals (normals left unnormalized); supports `maximum_error` early stop. |

### 7.7 Mesh I/O (`WriteTriangleMesh`)

| Feature | PocketScan (`open3d_mobile.cpp:1682-1883`) | Upstream Open3D (`TriangleMeshIO.cpp`, `FileOBJ.cpp`, `FileGLTF.cpp`) |
| :--- | :--- | :--- |
| **Supported formats** | Write-only `.obj` and binary `.glb` (any path not ending in `.obj` writes `.glb`) | Read + write `ply`, `stl`, `obj`, `off`, `gltf`, `glb` (+ `fbx` read via Assimp) |
| **`.obj` writer** | `v x y z [r g b]`, `vn`, `f i//i` (no `.mtl` / UVs / textures) | Same `v`/`vn` plus `vt`, `mtllib`, `usemtl`, companion `.mtl` + flipped `.png` textures |
| **`.glb` writer engine** | Zero-dependency hand-written glTF 2.0 binary serializer (~150 LOC) | `tinygltf` + `nlohmann_json` |
| **glTF `COLOR_0` color space** | **Spec-compliant IEC 61966-2-1 sRGB → linear conversion** (`open3d_mobile.cpp:1787-1792`) | **Raw sRGB floats written directly** (`FileGLTF.cpp:526-540`) — appears washed-out in spec-compliant PBR viewers |
| **glTF PBR material & `doubleSided`** | Explicit PBR material (`metallic = 0.0`, `roughness = 0.85`) with configurable **`bool double_sided = true`** parameter (essential for open TSDF shells) | No material emitted (`doubleSided = false` default, back-face culled); no `double_sided` parameter |
| **glTF indices & alignment** | Always 4-byte aligned `UNSIGNED_INT` (`5125`) + 4-byte JSON space padding | `UNSIGNED_SHORT` for `<= 65536` verts (hits WebGL `65535` primitive-restart at 65,536, sets wrong `indices.maxValues = 3*n_tris - 1`, and misaligns `bufferViews[1]` to 2 bytes on odd triangle counts!) |

---

## 8. Actionable Upgrades for PocketScan & Source-Verified Pitfalls

### Actionable Upgrades Inspired by Upstream Open3D
1. **Parallel 27-Neighbor Marching Cubes + Analytic TSDF Normals (`t/geometry/VoxelBlockGrid`):**
   PocketScan's `ExtractTriangleMesh` is currently single-threaded and hashes every crossed edge into `absl::flat_hash_map`. Precomputing a 27-neighbor block table (`BufferRadiusNeighbors`) and using a parallel 2-pass/4-pass OpenMP extractor with analytic central-difference TSDF gradient normals (`tsdf(x+1) - tsdf(x-1)`) would both speed up export/preview extraction and produce smoother surface normals than face-averaged cross products.
2. **Compact 12–16 B/Voxel Memory Layout (`t/geometry/VoxelBlockGrid`):**
   PocketScan currently uses `24 B/voxel` (`96 KiB` per $16^3$ block). Storing `tsdf` as `int16_t` (normalized `[-1, 1]`) and `color` as `uint8_t[3]` (or `uint16_t[3]`) alongside `float`/`uint16_t` weights can cut TSDF RAM by ~40–50% for large multi-room scans (`piano`, `office`).
3. **Boundary-Plane Penalty & Area Weighting in QEM (`TriangleMeshSimplification.cpp:286-311`):**
   Adding upstream's area-weighted triangle quadrics and perpendicular boundary-edge penalty quadrics (`boundary_weight`) into PocketScan's link-condition-safe `SimplifyQuadricDecimation` would keep open-shell borders sharp during decimation without sacrificing PocketScan's watertightness guarantees or spike-prevention clamp.
4. **Zhou & Koltun Non-Rigid Color Map Optimization (`pipelines/color_map/`):**
   Because PocketScan relies on monocular depth + ARCore VIO, residual pose/depth misalignment softens TSDF-averaged vertex colors. Upstream's MIT-licensed `NonRigidOptimizer` (16-anchor bilinear 2D warp per keyframe + 14-entry sparse Jacobian, parallel per camera) is lightweight, Eigen-native, and an ideal post-export color-sharpening pass.
5. **Inverse-Edge-Length Weights in `FilterSmoothTaubin` (`TriangleMesh.cpp:375-381`):**
   Switching PocketScan's uniform combinatorial weights ($1/|\mathcal{N}(i)|$) to inverse-edge-length weights $w_{ij} = 1/(\|p_i - p_j\| + 10^{-12})$ (plus parallelizing the Jacobi pass with OpenMP) reduces tangential drift on uneven triangulations.

### Source-Verified Bugs & Caveats Found During Audit

#### In Upstream Open3D (`v0.20.0`, commit `d40a92d1f`)
1. **Broken `ScalableTSDFVolume::Integrate` block discovery ([`ScalableTSDFVolume.cpp:72-74`](../reference/open3d/cpp/open3d/pipelines/integration/ScalableTSDFVolume.cpp#L72-L74) + [`PointCloudFactory.cpp:143-148`](../reference/open3d/cpp/open3d/geometry/PointCloudFactory.cpp#L143-L148)):** Commit `fb693b6c9` (PR #7540) made `PointCloud::CreateFromDepthImage` divide 4-byte `float` depth images by `depth_scale`, while `ScalableTSDFVolume::Integrate` still passes `depth_scale = 1000.0` on an already-metric float depth image — shrinking unprojected block-discovery points by $1000\times$! *(PocketScan is unaffected.)*
2. **glTF exporter spec violations ([`FileGLTF.cpp:400-455, 526-540`](../reference/open3d/cpp/open3d/io/file_format/FileGLTF.cpp#L400-L455)):** Writes raw sRGB floats to `COLOR_0` without sRGB→linear conversion; writes `indices_accessor.maxValues = 3 * n_tris - 1` instead of max vertex index; uses `uint16_t` at `65536` vertices (hitting `0xFFFF` primitive restart); and can leave `bufferViews[1]` 2-byte aligned on odd `uint16_t` triangle counts.
3. **Free-space color contamination (`UniformTSDFVolume.cpp:469-484`, `VoxelBlockGridImpl.h:290-303`):** Both Legacy and Tensor TSDF update voxel colors even when `sdf >= sdf_trunc`, mixing foreground ray colors into empty-space voxels.
4. **Silent `NaN`/negative depth passthrough (`Image.cpp:89-101`):** `ConvertDepthToFloatImage` only zeros pixels where `*p >= depth_trunc`, letting negative or `NaN` depths survive.
5. **Unnormalized normals after smoothing/decimation (`TriangleMesh.cpp:349-413`, `TriangleMeshSimplification.cpp:486-490`):** Neither `FilterSmoothTaubin` nor `SimplifyQuadricDecimation` re-normalizes `vertex_normals_`.

#### Minor Gaps & Caveats in PocketScan's `open3d_mobile.cpp`
1. **Hardcoded `5.0 m` far cutoff in free-space carving ([`open3d_mobile.cpp:801`](../app/src/main/cpp/third_party/open3d/src/open3d_mobile.cpp#L801)):** Existing allocated blocks with `c_c.z() - half_diag >= 5.0` are skipped for free-space carving, even if `max_integration_depth_m_` is configured $> 5.0\text{ m}$.
2. **`voxel_stride` ignored in `MarchingCubes` mode ([`open3d_mobile.cpp:1291-1425`](../app/src/main/cpp/third_party/open3d/src/open3d_mobile.cpp#L1291-L1425)):** Only the `SurfaceNets` branch honors `voxel_stride`; `MarchingCubes` always steps by `1`.
3. **Vertex-connected vs. edge-connected `ClusterConnectedTriangles` ([`open3d_mobile.cpp:154-180`](../app/src/main/cpp/third_party/open3d/src/open3d_mobile.cpp#L154-L180)):** Merges components touching at a single non-manifold pinch vertex (upstream requires a shared edge).
4. **GLB JSON float formatting & extension dispatch ([`open3d_mobile.cpp:1696, 1825-1826`](../app/src/main/cpp/third_party/open3d/src/open3d_mobile.cpp#L1696)):** Any filename not ending in `.obj` silently writes binary `.glb`; `std::to_string(min_p/max_p)` is locale-dependent and assumes finite vertex bounds (non-finite coords would emit invalid JSON `nan`/`inf`).

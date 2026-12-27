# OpenMVS Architecture & Multi-View Stereo Pipeline Notes

**Reference Repository:** [`reference/openmvs`](../reference/openmvs) (`v2.4.0` / `v2.3.0-359-g663dfe4`, `develop` commit `663dfe4`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/tsdf_volume_manager.h`](../app/src/main/cpp/include/tsdf_volume_manager.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](../app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/pose_graph_optimizer.h`](../app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](../app/src/main/cpp/include/reconstruction_pipeline.h)

## Table of Contents

1. [Overview, Licensing, Build Backends & Architecture](#1-overview-licensing-build-backends--architecture)
2. [Core Infrastructure, Math Primitives, Camera Models & Scene Data Model](#2-core-infrastructure-math-primitives-camera-models--scene-data-model)
3. [Dense MVS: PatchMatch Stereo (CPU, CUDA, HIP & Metal)](#3-dense-mvs-patchmatch-stereo-cpu-cuda-hip--metal)
4. [Depth-Map Confidence Recalibration, Multi-View tSGM & Depth-Map Fusion](#4-depth-map-confidence-recalibration-multi-view-tsgm--depth-map-fusion)
5. [3D Delaunay Graph-Cut Reconstruction (`TetraFlow`) & Half-Edge Mesh Cleaning (`halfmesh`)](#5-3d-delaunay-graph-cut-reconstruction-tetraflow--half-edge-mesh-cleaning-halfmesh)
6. [Variational Photometric Mesh Refinement (CPU & CUDA/HIP)](#6-variational-photometric-mesh-refinement-cpu--cudahip)
7. [Multi-View Texture Mapping, Seam Leveling & Footprint Atlas Packing](#7-multi-view-texture-mapping-seam-leveling--footprint-atlas-packing)
8. [Large-Scene Partitioning, Tower Handling & Format Interfaces](#8-large-scene-partitioning-tower-handling--format-interfaces)
9. [Actionable Takeaways for PocketScan & Source-Verified Pitfalls](#9-actionable-takeaways-for-pocketscan--source-verified-pitfalls)

---

## 1. Overview, Licensing, Build Backends & Architecture

OpenMVS (*open Multi-View Stereo*, `v2.4.0` in CMake) is a C++17 dense photogrammetric reconstruction library and executable suite covering the entire downstream pipeline from sparse SfM poses to a textured 3D mesh: **Dense Depth Estimation** (CPU Shen / GPU ACMH PatchMatch Stereo + calibrated posterior confidence + alternative CPU multi-view tSGM), **Depth-Map Fusion**, **3D Delaunay Graph-Cut Meshing** (CGAL + custom 64-byte-node `TetraFlow` IBFS max-flow), **Half-Edge Mesh Cleaning** (`halfmesh`), **Variational Photometric Mesh Refinement** (Vu et al. 2012 on CPU and CUDA/HIP), and **MRF/LBP Multi-View Texturing** (Waechter et al. 2014 global/local seam leveling + non-rectangular footprint packing).

### Licensing & Dependencies ([`COPYRIGHT.md`](../reference/openmvs/COPYRIGHT.md), [`CMakeLists.txt`](../reference/openmvs/CMakeLists.txt), [`vcpkg.json`](../reference/openmvs/vcpkg.json))
- **Core OpenMVS license:** **AGPL-3.0** (with Additional Terms preserving legal notices/attribution) across `libs/MVS/`, `apps/`, `RobustNorms.h`, and `SimilarityTransform.*`.
- **Permissive & third-party components:**
  - `SEACAVE` (`libs/Common/`, `libs/IO/`, most of `libs/Math/`): **Boost-1.0**.
  - `halfmesh` (`v0.5.1`, vcpkg overlay in [`ports/halfmesh/`](../reference/openmvs/ports/halfmesh/)): **MIT**.
  - `CGAL`: **GPL / LGPL** (3D Delaunay tetrahedralization and K-NN).
  - `Eigen ≥ 3.4` (**MPL-2.0** — note `COPYRIGHT.md:43` claims `EIGEN_MPL2_ONLY`, though CMake never defines it), `OpenCV 4/5` (BSD), `Boost` (`iostreams`, `program_options`, `serialization`, `exception`, optional `python` — Boost-1.0), `LMFit` (BSD-2), `LBP` (BSD-3), `LeastAbsoluteDeviationSolver` (BSD, from COLMAP), `BS::thread_pool v5.1.0` (MIT), `ACRANSAC`/`histogram` (MPL-2.0), `nanoflann`, `nlohmann-json`, `tinygltf`, `libpng`/`libjxl`/`libheif`/`tiff`, optional `Ceres` (`OpenMVS_USE_CERES=OFF` default) and `SuiteSparse::CHOLMOD`.
- **No neural networks:** 100% classical multi-view geometry, photometric correlation, variational PDEs, graph cuts, and graphical models.

> **Android NDK Implication:** Because OpenMVS's core is **AGPL-3.0** and depends on CGAL (GPL/LGPL), OpenCV, Boost.Serialization, and desktop CUDA/HIP/Metal backends, it cannot be linked into a non-AGPL `libpocketscan.so`. Its greatest value for PocketScan is as a **reference blueprint** for clean-room C++20 ports of calibrated confidence posteriors, contradiction-guarded depth fusion, pixel-footprint-bounded QEM decimation, cavity-capping mesh pruning, and multi-view texturing.

### Library Layering, GPU Backends & Pipeline Executables ([`libs/CMakeLists.txt`](../reference/openmvs/libs/CMakeLists.txt), [`apps/CMakeLists.txt`](../reference/openmvs/apps/CMakeLists.txt))
- **Libraries (bottom → top):** `Common` (`SEACAVE`, OpenMP, Boost, Eigen, OpenCV, nanoflann, GPU runtime) → `Math` (camera models, `TetraFlow`, `LBP`, ADMM LAD, `RobustNorms`, `LMFit`, optional CHOLMOD) & `IO` (`Interface.h` standalone binary `.mvs`/`.dmap`, image codecs, JSON) → `MVS` (core pipeline, CGAL, `halfmesh`, optional Ceres) → optional `pyOpenMVS` (`Boost.Python`).
- **Three GPU Backends:**
  - **CUDA (`OpenMVS_USE_CUDA=ON`):** First-class CMake C++17 CUDA (`--expt-relaxed-constexpr`, separable compilation) powering PatchMatch, Confidence, and Mesh Refinement.
  - **HIP (`OpenMVS_USE_HIP=ON`, [`docs/design/HIPBackend.md`](../reference/openmvs/docs/design/HIPBackend.md)):** Compiles the **exact same `.cu` files** with `hipcc` (`PROPERTIES LANGUAGE HIP`) via a zero-macro, type-checked C++ shim in [`libs/Common/UtilCUDARuntime.h`](../reference/openmvs/libs/Common/UtilCUDARuntime.h) (`using cudaStream_t = hipStream_t`, `CUdeviceptr = unsigned long long`, `HIP_SYMBOL` wrappers).
  - **Metal (`APPLE`, [`PatchMatchMetal.mm`](../reference/openmvs/libs/MVS/PatchMatchMetal.mm)):** Embedded MSL shaders (`PatchMatchMetal.metal` + `ConfidenceMetal.metal`) with function-constant specialization (`GEOM`, `MODEL`), single command buffer per scale, and a test-verified `MetalModelMathTest` hand-mirror of C++ camera math. (PatchMatch + Confidence only; RefineMesh is CPU/CUDA/HIP.)
- **Standard Pipeline:**
  ```
  Interface{COLMAP|OpenMVG|Metashape|MVSNet|Polycam}
    → DensifyPointCloud (PatchMatch/tSGM + Confidence + DenseFuse)
    → ReconstructMesh (CGAL 3D Delaunay + TetraFlow IBFS + halfmesh Clean)
    → RefineMesh (Multi-Scale Photometric Gradient Flow + Adaptive Remesh)
    → TextureMesh (LBP MRF View Selection + Global/Local Seam Leveling + Footprint Packing)
  ```

---

## 2. Core Infrastructure, Math Primitives, Camera Models & Scene Data Model

### Coordinate Conventions & `SEACAVE` Types ([`libs/Common/Types.h`](../reference/openmvs/libs/Common/Types.h), [`libs/MVS/Camera.h`](../reference/openmvs/libs/MVS/Camera.h#L42-L96))
- **Projection & Pose:** $P = K R [I \mid -\mathbf{C}] = K[R \mid \mathbf{t}]$ with $\mathbf{t} = -R\mathbf{C}$, where $R \in SO(3)$ is world-to-camera and $\mathbf{C} \in \mathbb{R}^3$ is the **world camera center**. Camera frame is right-handed CV (`+X` right, `+Y` down, `+Z` forward).
- **Pixel-center convention:** Integer coordinates `(0, 0)` sit at the **center** of the top-left pixel covering `[-0.5, 0.5]²` (unlike COLMAP's `(0.5, 0.5)`). Rescaling preserves pixel centers via $x' = (x + 0.5)s - 0.5$.
- **Core types:** `TPoint2/3` and row-major `TMatrix<T,m,n>` inherit from OpenCV `cv::Point_`/`cv::Matx` with seamless zero-copy Eigen maps (`EVecMap`/`EMatMap`); `TPixel<T>` uses **BGR** channel layout (`c[0]=b, c[1]=g, c[2]=r`); `cList` provides chunked dynamic arrays with optional POD/`memcpy` reallocation and statistics; `PairIdx` packs two `uint32_t` IDs into a single `uint64_t` with `std::hash`; concurrency combines OpenMP, `BS::light_thread_pool` v5.1.0, and `EventQueue`/`EventThreadPool`.

### Shared Host/Device Camera Models ([`libs/Math/Camera/CameraModels.h`](../reference/openmvs/libs/Math/Camera/CameraModels.h), [`CameraUndistort.cpp`](../reference/openmvs/libs/Math/Camera/CameraUndistort.cpp))
All camera math is templated on scalar `T` (supporting `float`, `double`, and `ceres::Jet`) and annotated `HOST_DEVICE` so CPU, CUDA, and HIP share identical implementations:
1. **`Pinhole<T>` (`PINHOLE = 0`):** Skew-free `{fx, fy, cx, cy}`, `Ray(x) = ((x-cx)/fx, (y-cy)/fy, 1)`, `Depth(X) = X.z`, exact `RayFrame` and `PixelHomography = K`.
2. **`BrownDistortion<T>` (`BROWN = 1`):** OpenCV 8-parameter rational radial ($k_1..k_6$) + tangential ($p_1, p_2$); analytic $2\times 2$ Jacobian; Newton undistortion (`tol = 1e-12`, max `20` iters). Images are undistorted **lazily on read** using a 1 GiB process-wide LRU `CameraUndistortCache` with fixed `UNDISTORT_ALPHA = 0.6` (`cv::getOptimalNewCameraMatrix`) so images and depth maps share an exact deterministic target `K'`.
3. **`Spherical<T>` (`SPHERICAL = 2`):** 360°×180° equirectangular ($f_x = W/(2\pi)$, $f_y = H/\pi$, $c_x = (W-1)/2$, $c_y = (H-1)/2$), unit ray $(\cos\text{el}\sin\text{lon}, -\sin\text{el}, \cos\text{el}\cos\text{lon})$, `Depth(X) = ||X||`, degree-15 minimax `FastAtan2` (max error `1.3e-7` rad), analytic `RayFrame` + gnomonic tangent `PixelHomography`. Also includes `SphereCubeMap` converting panoramas into $N \in \{4,6,8,12,20\}$ overlapping tangent pinholes.

### Key Math Primitives ([`libs/Math/`](../reference/openmvs/libs/Math/))
- **`RobustNorms.h`:** `Identity`, `L1`, `Exp`, `BlakeZisserman`, `Huber`, `PseudoHuber`, `GemanMcClure`, `Cauchy`, `Tukey`, plus `robustincc(x) = x / sqrt(0.3 + x^2)`.
- **`LeastAbsoluteDeviationSolver`:** ADMM solver for $\min_x \|Ax - b\|_1$ (`rho = 1`, `alpha = 1`, `SimplicialLLT` / optional CHOLMOD).
- **`SimilarityTransform`:** Umeyama 7-DoF alignment + `EstimateRotationAlignment` (Tukey biweight IRLS on $SO(3)$).
- **`ConfidenceInterval.h`:** Student's $t$ CI + Hampel X84 MAD outlier filter (`|x - med| < 5.2 * MAD`, $\hat{\sigma} = 1.4826\cdot\text{MAD}$).
- **`GeodeticTransforms`:** WGS84 ↔ ECEF (Bowring) ↔ ENU.
- **`LBP.h` & `TetraFlow.h`:** Detailed in §5 and §7 below.

### `MVS::Scene` Data Model & Caches ([`libs/MVS/Scene.h`](../reference/openmvs/libs/MVS/Scene.h), [`Platform.h`](../reference/openmvs/libs/MVS/Platform.h), [`ImageCache.cpp`](../reference/openmvs/libs/MVS/ImageCache.cpp), [`DMapCache.cpp`](../reference/openmvs/libs/MVS/DMapCache.cpp))
- **`Platform` → `Camera` & `Pose`:** Multi-camera rig composition $R_{\text{abs}} = R_{\text{cam}} R_{\text{pose}}$, $\mathbf{C}_{\text{abs}} = R_{\text{pose}}^\top \mathbf{C}_{\text{cam}} + \mathbf{C}_{\text{pose}}$.
- **`Image`:** Links `(platformID, cameraID, poseID)`, caches `Camera`, working resolution, `neighbors` (`ViewScoreArr`), lazy pixel decode (`ReadPixels`), uniform scaling (`ResizeUniform`, rounding equirectangular widths even for red-black PatchMatch), and `ObservationMap` (distorted↔undistorted 2D observation mapping).
- **`PointCloud` & `Mesh`:** `PointCloud` stores parallel `points`, sorted `pointViews`, optional `pointWeights`, `pointObservations`, `normals`, `colors` (BGR). `Mesh` enforces the library-wide invariant that `faceTexcoords` always stores **3 pixel-space UVs per face** (`faceTexindices` 1/face).
- **Serialization:** Native Boost `.mvs` (`PROJECT_VER = 3`); standalone dependency-free Interface `.mvs` (`"MVSI"`, `v8`, adds `BROWN` lens params + `HAS_OBSERVATIONS`); compact `.dmap` (`"D2"`, **11 bytes/pixel**: exponent-shifted `fp16` depth with max rel error `4.9e-4`, `2×int16` octahedral normal, `uint8` confidence).
- **Caches & ROI:** Thread-safe LRU `ImageCache` (placeholder + `condition_variable` concurrent decode) and `DMapCache` (tracks byte snapshots as entries grow in-place). `SceneROI.cpp` estimates gravity by cross-checking camera roll consensus ($\ge 60\%$) against a RANSAC ground plane ($\ge 20\%$) and computes an OBB ROI via weighted density/proximity/depth cues + X84 thresholding + 2-pass gap-connected growth.

---

## 3. Dense MVS: PatchMatch Stereo (CPU, CUDA, HIP & Metal)

**Core files:** [`SceneDensify.cpp`](../reference/openmvs/libs/MVS/SceneDensify.cpp), [`DepthMap.cpp`](../reference/openmvs/libs/MVS/DepthMap.cpp), [`SceneNeighbors.cpp`](../reference/openmvs/libs/MVS/SceneNeighbors.cpp), [`PatchMatchCUDA.cu`](../reference/openmvs/libs/MVS/PatchMatchCUDA.cu), [`PatchMatchMetal.metal`](../reference/openmvs/libs/MVS/PatchMatchMetal.metal), [`docs/design/PatchMatchSmoothness.md`](../reference/openmvs/docs/design/PatchMatchSmoothness.md), [`docs/design/SphericalPatchMatch.md`](../reference/openmvs/docs/design/SphericalPatchMatch.md).

### 3.1 Orchestration & Neighbor View Selection
- **Defaults (CLI `DensifyPointCloud.cpp` vs library `OPTDENSE`):** `--resolution-level 1`, `--max-resolution 2560`, `--min-resolution 640`, `--sub-resolution-levels 2`, `--number-views 8` (GPU) / `5` (CPU), `--iters 4` (GPU) / `3` (CPU), `--geometric-iters 2`, `--patch-match-cuda-instances 4`, `--postprocess-dmaps 4` (`ADJUST_CONFIDENCE_AUTO`).
- **View Selection (`SelectNeighborViews`, [`SceneNeighbors.cpp:270-445`](../reference/openmvs/libs/MVS/SceneNeighbors.cpp#L270-L445)):** Goesele-style scoring over shared sparse points (weighted `0.7` inside ROI / `0.3` outside):
  - Asymmetric Gaussian on triangulation angle ($\theta_{\text{opt}} = 12^\circ$, $\sigma = 0.38\theta_{\text{opt}}$ below / $0.70\theta_{\text{opt}}$ above, floor `0.1`).
  - Scale-ratio penalty on image footprints $r = (f_i/d_1)/(f_j/d_2)$ (`1` in $[1, 1.6]$, $(1.6/r)^2$ above, $r^2$ below), multiplied by $16\times 16$ grid coverage area ($\ge 0.01$).
  - Keeps `10%`-trimmed mean `scale` (resizing neighbor if $|s - 1| \ge 0.15$). `FilterNeighborViews` bounds area $\ge 0.05$, scale $\in [0.2, 3.2]$, angle $\in [3^\circ, 65^\circ]$, capped at `max(nMaxViews=12, nNumViews)` ($\le 31$).
- **View Locality Scheduling (`SortImagesByViewLocality`):** Greedily orders images by maximum shared estimation views to maximize `ImageCache` LRU hits.
- **Pass Structure:** Runs full photometric pass (coarse-to-fine pyramid over `nSubResolutionLevels = 2`, writing `depthXXXX.dmap`), followed by `2` full-resolution **geometric-consistency passes** (Jacobi-style via `.geo.dmap` → atomic rename, `nEstimationIters = 1` per pass).

### 3.2 Plane Parameterization, Weighted ZNCC & Geometric Cost
- **Plane representation:** Per-pixel depth $\lambda > 0$ along model ray $\mathbf{r}_0$ ($\mathbf{X} = \lambda\mathbf{r}_0$) and camera-space unit normal $\mathbf{n}$ with $\mathbf{n}\cdot\mathbf{r}_0 < 0$.
  - **Pinhole homography:** $\mathbf{H}_{ji} = \mathbf{K}_j\big(\mathbf{R}_{ji} + \frac{\mathbf{t}_{ji}\mathbf{n}^\top}{\mathbf{n}^\top\mathbf{X}}\big)\mathbf{K}_i^{-1}$.
  - **Plane propagation ($q \to p$):** $\lambda_p = \lambda_q \frac{\mathbf{n}_q \cdot \mathbf{r}_q}{\mathbf{n}_q \cdot \mathbf{r}_p}$.
- **Bilateral Weighted ZNCC (`DENSE_NCC_WEIGHTED`, $9\times 9$ window strided by 2 → 25 texels):**
  $$w(\Delta) = \exp\!\left(-\frac{(I_0(\mathbf{x}_0+\Delta) - I_0(\mathbf{x}_0))^2}{2\sigma_c^2} - \frac{\|\Delta\|^2}{2 \cdot 3^2}\right), \qquad c_{\text{photo}} = 1 - \text{NCC} \in [0, 2]$$
  ($\sigma_c = 0.1$ CPU, $25/255$ GPU; invalid/out-of-bounds returns `thRobust = 1.2`).
- **Geometric Consistency Term (when neighbor depth maps loaded):** Projects $\mathbf{X}_i$ into neighbor $j$, edge-aware bilinearly samples $d_1$ (taps within `3%` of expected depth), back-projects to reference pixel $\mathbf{x}_b$, and adds $0.1\cdot\min(\sqrt{\delta(\delta+2)}, 4.0)$ ($\delta = \|\mathbf{x}_0 - \mathbf{x}_b\|$) to per-view cost.
- **Spherical PatchMatch ([`SphericalPatchMatch.md`](../reference/openmvs/docs/design/SphericalPatchMatch.md), [`DepthMap.cpp:748-904`](../reference/openmvs/libs/MVS/DepthMap.cpp#L748-L904)):** Uses precomputed row/col trig tables and a hybrid two-method warp: **gnomonic tangent-plane homography** $\mathbf{M} = \mathbf{P}\mathbf{H}\mathbf{F}$ for $|\text{el}| \le 70^\circ$ (99th-pct error `0.140 px`), falling back to **exact per-texel ray-plane intersection + `FastAtan2`** near the poles ($> 70^\circ$), plus a per-pixel $3^\circ$ triangulation-angle gate with an epipole fairness guard (if every view is gated, none is gated).

### 3.3 CPU vs. GPU PatchMatch Algorithms & Texture-Gated Smoothness
| Aspect | CPU (`DepthMap.cpp`, Shen 2013) | GPU (`PatchMatchCUDA.cu` / `PatchMatchMetal.metal`, ACMH Xu & Tao 2018) |
| :--- | :--- | :--- |
| **Init** | Sparse 2D Delaunay $2\times 2$ splat (pinhole) / $5\times 5$ (spherical); uninitialized pixels draw uniform $\sqrt{d}$ + random normal. | Linear uniform $d \in [d_{\min}, d_{\max}]$ + Marsaglia sphere normal; initial cost = mean of top `min(3, nNumViews)` views. |
| **Propagation** | Lock-free **zigzag anti-diagonal** scanlines in 64-row stripes; alternates `LT→RB` / `RB→LT` from 2 causal neighbors. | **Red-Black checkerboard**: 8 asymmetric odd-parity patterns (4 near 7-sample V-cones + 4 far 11-sample arms out to 23 px). |
| **View Selection** | Mean of **2 lowest** per-view scores (`DENSE_AGGNCC_MINMEAN`). | **Multi-Hypothesis Joint View Selection**: 4-neighbor `selectedViews` bitmask prior (`0.9`/`0.1`) + iteration-tightening $\tau(\text{iter}) = 0.8 e^{-\text{iter}^2/32}$ → Monte-Carlo PDF sampling (`32` samples) into `viewWeights`. |
| **Smoothness Prior** | Multiplicative per-neighbor factor inside `ScorePatch` across 4-neighbors ($b_d = 0.07, b_n = 0.0672$, $\sigma_d = 0.02, \sigma_n = 13^\circ$). | **Texture-gated single smoothed plane** from 4 opposite-color neighbors: $t = e^{-\text{varRef}/0.0025}$, $\text{factor} = 1 - 0.2\exp\!\big(-\frac{d^2}{2(0.02)^2} - t\frac{1 - \mathbf{n}_s\cdot\mathbf{n}}{(13^\circ)^2}\big)$. Suppressing normal pull on textured patches prevents bad points from passing fusion's normal gate (+0.0145 ETH3D F@2cm at ~0% overhead). |
| **Refinement** | Global re-init escape if `conf >= 0.99`; 6 local trials (`depthRatio = 0.003`, `16°/10°`), halving radius only on improvement. | 4 fixed-perturbation candidates ($\pm 0.5\%$ depth, $\pm 0.9^\circ$ normal, full random normal, and **4-neighbor depth-gradient surface normal**). |
| **GPU Execution** | Multi-threaded OpenMP; 2-worker IO/compute overlap. | CUDA: `32×8` blocks, `__launch_bounds__(256,2)` (128 regs), `RefPatchCache` in registers, `__ldg()` planes, `cudaTextureObject_t`, double-precision origin centering, 4 streams sharing `__constant__` cameras via `cudaEvent_t` + pinned H2D staging ($\ge 1.5\text{ MP}$). Metal: per-command-buffer shared `MTLBuffer`s, zero mutex. |

---

## 4. Depth-Map Confidence Recalibration, Multi-View tSGM & Depth-Map Fusion

### 4.1 Calibrated Posterior Confidence (`ConfidenceRefine.h`, [`docs/design/DepthMapConfidence.md`](../reference/openmvs/docs/design/DepthMapConfidence.md))
Replaces raw photometric `1 - cost` (pooled ROC-AUC `0.847`) with a calibrated fusion-survival posterior (**ROC-AUC `0.930`**, completeness at $\le 1\%$ contamination `34.7% → 59.9%`):
1. **Intra-map Geometric Prior $p_{\text{geo}}$:** Fits a $3\times 3$ local depth plane (`FitDepthGradient`, neighbors within `3%`, $n \ge 3$ non-collinear); counts inliers within `band = 0.015` ($n_{\text{inl}} \ge 3$):
   $$p_{\text{geo}} = \operatorname{clamp}_{[0,1]}\!\left(\exp\!\left(-\frac{1}{n_{\text{inl}}}\sum\left(\frac{e_i}{0.015}\right)^2\right)\cdot\max(0, \mathbf{n}_{\text{grad}}\cdot\mathbf{n}_{\text{stored}})\cdot\left(1 - e^{-n_{\text{inl}}/4}\right)\right)$$
   *(The normal-agreement factor $\mathbf{n}_{\text{grad}}\cdot\mathbf{n}_{\text{stored}}$ is a decisive "burst discriminator" against textureless/repetitive mismatches.)*
2. **Single-Pass Jacobi One-Hop Multi-View Confirmation:** Projects each pixel into every neighbor's *raw* (unrecalibrated) `.dmap`. Counts hard free-space violations $V$ when nearest neighbor depth $> 1.01\,q_z$ (closer = occlusion = neutral), and accumulates $K_f \mathrel{+}= w$, $P_{\text{conf}} \mathrel{+}= w\,c_N$ (for $w > 0.05$) using four continuous gates $w = w_D w_R w_N w_C$:
   - **G1 (Depth):** $w_D = \exp\!\big(-((q_z - d_N)/(0.0025\,q_z))^2\big)$ ($\tau_d = 0.005$, edge-aware bilinear $d_N$).
   - **G2 (Triangulation-angle independence):** $w_R = \min(1, \sin\theta / \sin 20^\circ)$ (avoids penalizing wide baselines unlike pixel reprojection error).
   - **G3 (Normal):** $w_N = \max(0, (R_{\text{rel}}\mathbf{n}_{\text{ref}})\cdot\mathbf{n}_N)$.
   - **G4 (Neighbor raw confidence):** Hermite smoothstep around $c_{\min} = 0.1 \pm 0.05$.
3. **Posterior Fusion** ($s = 2.0, \tau = 1.5, k_{\text{prior}} = 0.3, w_0 = 0.7, \lambda_V = 2.0, c_{\text{floor}} = 0.03$):
   $$\text{conf} = \operatorname{clamp}_{[0,1]}\!\left(\frac{s\,p_{\text{geo}} + P_{\text{conf}}}{s + P_{\text{conf}} + \lambda_V V}\cdot\left(1 - e^{-(K_f + k_{\text{prior}}p_{\text{geo}})/\tau}\right)\cdot\big(w_0 + (1-w_0)\,\text{conf}_{\text{photo}}\big)\right)$$
   with floor $\max(\text{conf}, 0.03\,\text{conf}_{\text{photo}})$ when $K_f \ge 1$. On GPU, runs fused right after the final geometric PatchMatch pass directly on resident device buffers (`RunConfidenceFusedCUDA` / Metal `RunConfidence`).

### 4.2 Multi-View Plane-Sweep tSGM ([`SemiGlobalMatcher.cpp`](../reference/openmvs/libs/MVS/SemiGlobalMatcher.cpp), [`docs/design/SemiGlobalMatching.md`](../reference/openmvs/docs/design/SemiGlobalMatching.md))
Selected via `--fusion-mode -2` (CPU pinhole-only alternative to PatchMatch; `--fusion-mode -1` exports rectified pair `.dimap`s):
- **Hierarchical inverse-depth sweep:** Full-res step `step0` sets 1 sample $\le 1\text{ px}$ epipolar motion in the widest-baseline neighbor (median over $3\times 3$ grid). Coarsest pyramid level ($\ge 320$ px wide) searches full `[0.9*dMin, 1.1*dMax]` + `cv::filterSpeckles(100, 5)`. Finer levels fit $7\times 7$ disparity slopes (`FitSlopes`, clamped $\pm 4$) to slant matching patches and restrict per-pixel variable-length ranges to width `[5, 32]` (or `64` if invalid).
- **Slanted WZNCC cost:** $7\times 7$ BGR bilateral weights ($\sigma_c = 76.5, \sigma_s = 2.8$), strided 16-texel SoA SIMD (`TexelsCost`), analytic convex corner visibility interval (`InsideRange`), aggregated as mean of the **2 lowest** neighbor costs (`uint8_t` `[0, 255]`).
- **8-Path DP Aggregation:** $P_1 = 9$, adaptive edge-aware $P_2(\Delta I) = \operatorname{round}(12(1 + 14 e^{-\Delta I^2/(2\cdot 38^2)})) \in [12, 180]$ (256-entry LUT), accumulated in `uint16_t` via branch-free `AccumulateInterior`.
- **Two-stage sub-pixel & confidence:** (1) Linear–cosine blend (`SUBPIXEL_LC_BLEND`) on aggregated costs to quarter-sample; (2) 2-step parabolic refinement ($\delta = 0.5, 0.25$) on full 49-texel float WZNCC of the 2 best views; confidence $= \sqrt{1 - \text{best}/\text{second\_non\_adjacent}}$.

### 4.3 Contradiction-Guarded Depth-Map Fusion ([`SceneDensify.cpp`](../reference/openmvs/libs/MVS/SceneDensify.cpp), [`docs/design/DepthMapFusion.md`](../reference/openmvs/docs/design/DepthMapFusion.md))
Default `--fusion-filter 2` (`DenseFuseDepthMaps`; `0` = merge, `1` = basic fuse):
- **Dynamic Cache Re-Budgeting:** Releases GPU pools first; picks next unfused map maximizing already-resident cached neighbors (`FetchBestNextDMapIndex`) and re-budgets `DMapCache` after every map (capped at 4 working sets, shrinking gracefully as the point cloud grows).
- **Seed-Anchored DFS Graph Walk (`FusePoint`):**
  1. **Seed:** Unconsumed pixel (`useMask`) above confidence floor (`FUSE_MIN_CONF = 0.07` recalibrated, else `1 - 0.9 = 0.1`).
  2. **Grow:** Walks up to `nMaxViewsFuse = 32` neighbors (`nMaxFuseDepth = 100`, `nMaxPointsFuse = 1000`). **Every candidate is checked against the cluster's seed** (never the arrival neighbor, preventing chain drift): relative depth diff $\le 1\%$ (`0.01`), lateral reprojection error $\le 0.6\text{ px}$, normal angle $\le 25^\circ$.
  3. **Contradiction tracking:** Records a contradicting view if neighbor depth lies $> 1 + 2(0.01) = 1.02\times$ behind the seed projection (free-space violation), or if depth+reprojection pass while normal fails (`fusedNormViews`).
  4. **Keep rule with Virtual-Support Rescue & Contradiction Guard:** Requires $\ge 5$ pixels (`nMinPixelsFuse`) and $\ge 2$ distinct views (`nMinViewsFuse`), adding `fFusePriorWeight * p_geo` (`4.0 * p_geo`) as fractional virtual support. **Contradiction guard (`nFuseViolationMax = 0`):** any point kept *only* via prior rescue is rejected if contradicted by $> 0$ views; any point kept on real support is rejected if normal contradictions outnumber supporting views (+0.015 mean F1 on Tanks & Temples).
  5. **Emit:** **Component-wise median** of member 3D coordinates (robust to single bad joins), normalized sum of normals, mean color, and per-view weight = `max` confidence across same-view members.

---

## 5. 3D Delaunay Graph-Cut Reconstruction (`TetraFlow`) & Half-Edge Mesh Cleaning (`halfmesh`)

**Core files:** [`SceneReconstruct.cpp`](../reference/openmvs/libs/MVS/SceneReconstruct.cpp), [`TetraFlow.h`](../reference/openmvs/libs/Math/TetraFlow.h), [`MeshHalfMesh.cpp`](../reference/openmvs/libs/MVS/MeshHalfMesh.cpp), [`docs/design/DelaunayMeshReconstruction.md`](../reference/openmvs/docs/design/DelaunayMeshReconstruction.md).

### 5.1 Adaptive Point Insertion, Canonical Rescaling & Visibility Graph-Cut
1. **Spatial Sort & Pixel-Space Deduplication:** Hilbert/BRIO sorts points (`CGAL::spatial_sort`) into CGAL `Delaunay_triangulation_3` (EPICK kernel, `Compact_location`). With `distInsert = 1.5` px (CLI default; `2.0` struct default), merges a candidate into its nearest existing vertex unless at least one viewing camera sees relative depth diff $\ge 1\%$ or 2D distance $> d_{\text{insert}}$. Re-numbers cells by $\max_{v\in c}\text{idx}(v)$ along the Hilbert curve and frees the point cloud before allocating `TetraFlow` (caps peak RAM at ~313 B/cell).
2. **Canonical Power-of-Two Rescale & Adaptive $\sigma_v$:** If $|\log_2(\text{medianEdge})| > 10$, rescales vertices by exact $2^{-k}$ so the fixed `1e-12` determinant epsilon in custom ray-walk `orientation()` stays well-scaled without retriangulating. Per-vertex uncertainty $\sigma_v = \operatorname{clamp}(k_\sigma \cdot \operatorname{median}_{e\ni v}\|e\|,\; 0.25\sigma, 4.0\sigma)$ ($k_\sigma = 1.0$).
3. **Soft Visibility Graph-Cut (Labatut–Pons–Keriven 2009 / Vu et al. 2012):**
   - **Hard source t-links ($D_{\text{out}}$):** Camera-containing cells (or frustum-visible convex-hull infinite cells) receive $c_{\text{src}} = k_{\text{Inf}} = \text{INT\_MAX}/8 \approx 2.68 \times 10^8$.
   - **Ray walks ($D_{\text{in}}$):** For every vertex $p$ and observing camera $(v, \alpha_{\text{vis}})$ (unit $\alpha_{\text{vis}} = 1$ under CLI default `--constant-weight true`):
     - Camera-to-$p$ walk: adds $w(d) = \alpha_{\text{vis}}\big(1 - \exp(-d^2/(2\sigma_v^2))\big)$ to every crossed facet directed camera → $p$.
     - Behind-surface walk ($p_{\text{end}} = p + \sigma_v \hat{d} \to p$): adds unattenuated $\alpha_{\text{vis}}$ to `SinkCapacity(endCell)` and $w(d)$ to mirrored facets directed $p \to p_{\text{end}}$.
   - **Optional Weakly Supported Surfaces (`--free-space-support`, CLI default `false`, Jancosek–Pajdla 2015):** Measures max free-space inflow $\beta$ in front ($3\sigma_v$) vs $\gamma$ behind ($4\sigma_v$); if $\gamma/\beta < 0.1 \land (\beta - \gamma) > 1000 \land \gamma < 400$, boosts `SinkCapacity(endCell) *= (beta - gamma)`.
   - **Facet Quality (`kQual = 1.0`):** Adds $q(c_i, c_j) = k_{\text{qual}}\big(1 - \min(\cos\phi_1, \cos\phi_2)\big)$ symmetrically to both arcs ($\phi_k$ = angle between facet normal and circumcenter vector), favoring well-shaped Delaunay surface triangles.

### 5.2 Custom `TetraFlow` IBFS Max-Flow Solver ([`libs/Math/TetraFlow.h`](../reference/openmvs/libs/Math/TetraFlow.h))
Clean-room **Incremental Breadth-First Search (IBFS)** (Goldberg et al. ESA 2011) specialized to 4-regular tetrahedral dual graphs:
- **Strict 64-byte cache-line node (`alignas(64) Node`, `static_assert(sizeof(Node) == 64)`):** Packs `rcap[4]`, `head[4]`, `excess`, `label`, intrusive pointers, `parent`, `deficit`, and reverse-residual bitmasks into one cache line; supports slot-addressed in-place construction eliminating intermediate weight arrays (`MAX_NODES = 2^31 - 1`).
- **Optimizations:** Batched source-side **deficit settlement** (deepest-level-first sweep pulls deficits down $S$ once per pass), **three-pass bucket adoption** when `numOrphans >= 3 * numUniq`, balanced tree growth (grows tree with fewer unique orphans), and `PREFETCH_DIST = 4` software prefetching. Achieves **~1.7–2× faster solves and ~2.8–3× lower peak RAM** vs legacy IBFS (e.g., 18.4M cells in 17.0s / 1.25 GB vs 29.6s / 3.51 GB) with a byte-identical cut.

### 5.3 Half-Edge Mesh Cleaning (`halfmesh v0.5.1`, [`MeshHalfMesh.cpp`](../reference/openmvs/libs/MVS/MeshHalfMesh.cpp))
All topology/geometry processing delegates to MIT-licensed `cdcseacave/halfmesh` via zero-double-residency consuming move interop (`ImportMesh(std::move(*this))`). `Mesh::Clean` runs up to 8 stages on a single half-edge instance:
1. **Cavity-capping / webbing gate (`RemoveLongEdgeFacesCapped(maxEdgeScale=2.0, reach=2.0, cone=0.2)`):** For faces with longest edge $> 2\times$ median, casts probes along $\pm\mathbf{n}$ at $0.5, 1, 2\times\ell_{\max}$ and drops faces whose BVH nearest-surface hit lies inside a $0.2\times d_{\text{probe}}$ cone—removing Delaunay cavity lids while sparing coarsely sampled real walls.
2. **Global spurious filter (`spuriousFactor = 20.0`):** `RemoveLongEdgeFaces` + `RemoveSpuriousComponents`.
3. **Spike removal (`maxSpikeIterations = 100`):** Removes degree-$\le 1$ vertices.
4. **QEM Decimation (`Simplify`):** Keep-ratio / face-count target, or **per-vertex squared-error-bounded QEM** (`vertexMaxError`, used by RefineMesh).
5. **Hole closing (`maxHoleEdges = 30`).**
6. **Taubin $\lambda|\mu$ Smoothing (`smoothIterations = 10`, $\lambda = 0.65, \mu = -0.69$).**
7. **Isotropic Remeshing (`edgeLength`, optional per-vertex `vertexSizing`).**
8. **Finalize:** `RemoveDegenerateFaces(10, 1e-10)` → `RemoveUnreferencedVertices` → `FixNonManifold(0.01)`.
- Optional `Scene::RemoveUnseenMeshFaces(nMinViews)`: z-buffer rasterizes mesh into pinhole cameras + sub-pixel centroid probe (`1%` relative depth tolerance) to cull unobserved faces.

---

## 6. Variational Photometric Mesh Refinement (CPU & CUDA/HIP)

**Core files:** [`SceneRefineCommon.{h,cpp}`](../reference/openmvs/libs/MVS/SceneRefineCommon.h), [`SceneRefine.cpp`](../reference/openmvs/libs/MVS/SceneRefine.cpp), [`SceneRefineCUDA.{cpp,cu}`](../reference/openmvs/libs/MVS/SceneRefineCUDA.cu), [`docs/design/MeshRefinement.md`](../reference/openmvs/docs/design/MeshRefinement.md).

Minimizes $E(S) = E_{\text{photo}}(S) + w\,E_{\text{smooth}}(S)$ (Vu et al. PAMI 2012) over mesh vertices across `--scales 2` (`0.5×` with $\sigma = 0.51$, then `1.0×` with $\sigma = 0.33$), pairing each view with up to `--max-views 8` neighbors ($\theta \in [2.5^\circ, 45^\circ]$, scale $\in [0.2, 3.2]$):
- **Warp & Masked $7\times 7$ ZNCC:** Rasterizes front-facing mesh in views $(A, B)$, warps $B \to A$ using one-sided occlusion check $1.0002\,d_B(\text{ir}) \ge z_B$, and evaluates masked $7\times 7$ ZNCC gated by valid count $n \ge 25$, $|\mu_A - \mu_B| \le 0.4$, variance ratio $\le 8.0$, and variance floor $10^{-4}$:
  $$r = \frac{\min(\sigma_A^2, \sigma_B^2)}{\min(\sigma_A^2, \sigma_B^2) + 0.0015}, \qquad S = \frac{\sum r(1 - \text{ZNCC})}{\sum r}, \qquad \text{dzncc} = -r\,\frac{\partial\text{ZNCC}}{\partial I_B}\cdot\frac{49}{n}$$
- **Surface-Normal Photometric Gradient:** For pixels with $\mathbf{N}\cdot\mathbf{d}_A \le -0.1$ (non-grazing), computes central-difference gradient $\mathbf{g}_B$ on-the-fly from bilinear $I_B$ and distributes barycentrically to face vertices:
  $$g_p = \frac{\bar{d}_A \bar{d}_B}{f_A f_B}\cdot\text{dzncc}\cdot\frac{\mathbf{g}_B^\top (J_B \mathbf{d}_A)}{\mathbf{N}\cdot\mathbf{d}_A}, \qquad \nabla_{X_v} E_{\text{photo}} \mathrel{+}= \mathbf{N}\,(g_p b_v)$$
- **Fairness Regularization (`regularityWeight` $w = 0.2$, `rigidityElasticityRatio` $\rho = 0.9$):** Combines umbrella Laplacian $L(v)$ (elasticity) and Hernandez normalized bi-Laplacian $L_2(v)$ (thin-plate rigidity): $R_v = \rho L_2(v) - (1 - \rho) L(v)$ (zeroed on boundaries).
- **Adaptive Remeshing & Pixel-Space Bold-Driver Stepper (`MeshRefineStep`):**
  - Pre-scale `PrepareRefineMesh` computes tightest-pair seen face area, grades isotropic remeshing to per-vertex equilateral targets (`10` iters), and 1-to-4 subdivides faces exceeding `2 * maxFaceArea` (`maxFaceArea = 16 px²`).
  - Normalizes photometric gradients once per scale by median pixel-scaled magnitude $m = \operatorname{median}_{c_v \ge 2}(\|\text{photoGrad}_v / c_v\| / s_v)$ (`footprint` $s_v = \min(d_A/f_A)$):
    $$D_v = -\eta\left(\frac{\text{photoGrad}_v}{c_v \cdot 2m} + w\,R_v\right)$$
  - Bold-driver schedule ($\eta_0 = 0.5\text{ px}$, grow $1.05\times$ up to $1.0\text{ px}$, reject halves step + rewinds half of prior step, stops at `4` rejects, `3` stalled steps $\Delta S / S \le 10^{-3}$, or median step $< 0.05\text{ px}$): Phase A at caller's $\rho = 0.9$, followed by Phase B (`max(3, 3*acceptedA/7)` evals) at pure elasticity $\rho = 1.0$. (Optional CPU `--use-ceres` L-BFGS arm uses exact $L^\top L$ + multi-window ZNCC derivative.)
  - Post-refinement `SimplifyRefinedMesh` runs **pixel-footprint-bounded QEM** with per-vertex bound $b_v = (0.25\text{ px} / \text{pixelFactor}_v)^2$, cutting face count by 32–65% with zero accuracy loss.
- **CUDA/HIP Architecture (`SceneRefineCUDA.cu`):** Stores only `faceMap` + `image` (~9 B/px/view), uses a 2-pass `atomicMin` 64-bit `(depth<<32)|faceId` deterministic rasterizer, tile-sorts owned faces into $64\times 8$ buckets, evaluates $7\times 7$ ZNCC in $22\times 22$ shared memory, gathers over fixed incident-face order for **bit-reproducible atomic-free accumulation**, and replays the entire per-eval pipeline via **`cudaGraphExec_t`**.

---

## 7. Multi-View Texture Mapping, Seam Leveling & Footprint Atlas Packing

**Core files:** [`SceneTexture.cpp`](../reference/openmvs/libs/MVS/SceneTexture.cpp), [`LBP.h`](../reference/openmvs/libs/Math/LBP.h), [`docs/design/MeshTexturing.md`](../reference/openmvs/docs/design/MeshTexturing.md).

1. **Full-Res Visibility & YCbCr Gaussian Outlier Removal:** Frustum-culls via face-centroid octree, rasterizes at native image resolution with auto flood-fill black-border masking (`upDiff = 3`). Quality $q_{f,v} = v_f$ (visible pixel count), penalized $0.1\times$ if partially occluded ($v_f < 0.9\,p_f \land p_f - v_f > 2$). `FaceOutlierDetection` (`--outlier-threshold 0.06`, $> 4$ views) iteratively fits a 3D YCbCr Gaussian (up to 10 iters) and rejects views with $\exp(-\frac{1}{2}(\mathbf{c}-\boldsymbol{\mu})^\top\Sigma^{-1}(\mathbf{c}-\boldsymbol{\mu})) \le 0.06$.
2. **MRF View Selection via $O(L)$ Potts Loopy Belief Propagation (`LBP.h`):**
   - Drops candidate views with $q_{f,v} < 0.2\,q_{f,\max}$. Data cost $D_f(v) = (1 - q_{f,v}/q_{f,\max})\cdot \text{MaxEnergy}\cdot(A_f/\bar{A})$ (CLI `--cost-smoothness-ratio 0.1`, lib default `0.3`).
   - Pairwise Potts cost across shared edge $e$: $(0.5 + \ell_e/\bar{\ell})\cdot\mathbb{I}[l_1 \ne l_2 \lor l_1 = 0]$.
   - `LBPInference` runs OpenMP min-sum BP with an **$O(L)$ Potts fast path** (eliminating $O(L_1 L_2)$ message loops bit-identically), stopping at 100 iters, $\Delta E = 0$, $> 3$ consecutive increases, or $> 5$ total increases. Connected equal-label face components become `texturePatches`.
3. **Global + Local Seam Leveling (Waechter et al. ECCV 2014):**
   - **Global (`GlobalSeamLeveling`, YCbCr):** Solves $(A^\top A + \Gamma^\top \Gamma)\mathbf{g} = A^\top \mathbf{b}$ per channel in parallel via `Eigen::ConjugateGradient` (`tol = 1e-4`, Tikhonov $\lambda = 0.1$ on interior patch edges) for additive per-(vertex, patch) offsets matching seam-edge color samples, then subtracts mean gauge.
   - **Local (`LocalSeamLeveling`, RGB):** Draws seam-averaged border colors, erodes a **20-px exterior strip** (`ProcessMask`), and solves the 4-neighbor discrete Poisson equation $\Delta u = \Delta I_{\text{orig}}$ inside that strip via `Eigen::SparseLU<COLAMDOrdering>`.
4. **Spatial Partitioning, Non-Rectangular Footprint Packing & Push-Pull Bleed:**
   - Sorts patches by 3D centroid along longest AABB axis into localized atlas pages ($\le 85\%$ of `8192²`, verified by `halfmesh::PackRectangles`).
   - Rasterizes + dilates ($5\times 5$) binary patch silhouettes and packs interlocking footprints via **`halfmesh::PackFootprints`** ($4\times 4$ block grid, $90^\circ$ rotation — roughly halving atlas megapixels vs rectangle packing), crops pages to power-of-two, and fills uncovered mipmap gutters with **`halfmesh::PushPullFill`**.

---

## 8. Large-Scene Partitioning, Tower Handling & Format Interfaces

- **Memory-Budget Spatial Partitioning ([`SceneSplit.cpp`](../reference/openmvs/libs/MVS/SceneSplit.cpp), [`docs/design/SceneSplit.md`](../reference/openmvs/docs/design/SceneSplit.md)):**
  - Empirical peak-RAM model: $\text{Mem}_{\text{fusion}} = 3.8 + 0.026 M_{\text{depths}} + 0.18 M_{\text{points}}$ GB, $\text{Mem}_{\text{mesh}} = 1.7 + 0.35 M_{\text{points}}$ GB.
  - Subsamples `.dmap`s (stride `8`), finds smallest part count $K$ via balanced recursive bisection along longest sample extent so every chunk fits the RAM budget, assigns images contributing $\ge 30\%$ of max per-chunk share (pruning redundant assignments where a larger chunk owns $> 90\%$), and exports compact `scene_XXXX.mvs` sub-scenes merged by half-open box ownership (no stitching) before a single global `TextureMesh` pass.
- **Tower-Like Scene Synthesis ([`SceneTower.cpp`](../reference/openmvs/libs/MVS/SceneTower.cpp)):** Detects cylindrical camera trajectories ($\ge 20$ cams, eigenvalue ratios $\le 0.6$ / $\ge 0.8$, within $30^\circ$ of vertical) and synthesizes horizontal visibility rings (`10 rings/m`) to bootstrap neighbor selection on sparse tower/mast scans.
- **Format Bridges ([`apps/Interface*/`](../reference/openmvs/apps/)):**
  - **`InterfaceCOLMAP`:** Bidirectional `.bin`/`.txt` ↔ Interface v8 `.mvs`; converts `(0.5, 0.5) ↔ (0, 0)` pixel centers; passes `SIMPLE_RADIAL`/`RADIAL`/`OPENCV`/`FULL_OPENCV` natively as `BROWN` (lazy undistortion, no eager rewrite; rejects fisheye/FOV); imports `points3D` observations, `fused.ply`+`.vis`, and COLMAP `.geometric.bin`/`.photometric.bin` depth/normal maps.
  - **`InterfaceOpenMVG`:** BAF + optional JSON (`-D_USE_OPENMVG`, not in root `apps/CMakeLists.txt`); eagerly undistorts images into `PINHOLE` cameras.
  - **`InterfacePolycam`:** Imports ARKit `corrected_*` poses (180° X-flip to OpenCV) and 16-bit mm PNG depth maps → `.dmap`.
  - **`InterfaceMVSNet`:** Auto-detects MVSNet/GigaVision, Nerfstudio (`transforms.json`, OpenGL→OpenCV + range→z-depth `RangeToDepthMap`), and RTMV EXR scenes.

---

## 9. Actionable Takeaways for PocketScan & Source-Verified Pitfalls

### Actionable Takeaways for PocketScan
1. **Pixel-Footprint-Bounded QEM Decimation (`SimplifyRefinedMesh`, [`SceneRefineCommon.h:328-346`](../reference/openmvs/libs/MVS/SceneRefineCommon.h#L328-L346)):**
   PocketScan's `TsdfVolumeManager` currently uses a fixed triangle budget (`max_mesh_triangles = 150000`). Computing per-vertex squared world error bounds $b_v = (\tau_{\text{px}} / \text{pixelFactor}_v)^2$ ($\tau_{\text{px}} \approx 0.25\text{–}0.5$ px) allocates triangles proportional to camera resolution—preserving close-range fine detail (`phone`) while aggressively simplifying distant backgrounds (`piano`, `office`).
2. **Contradiction-Guarded Multi-View Fusion & Calibrated Confidence (`ConfidenceRefine.h`, [`DepthMapFusion.md`](../reference/openmvs/docs/design/DepthMapFusion.md)):**
   - OpenMVS's **normal-agreement burst discriminator** ($\mathbf{n}_{\text{grad}}\cdot\mathbf{n}_{\text{stored}}$) and **free-space vs. occlusion asymmetry** (neighbor depth behind projection = contradiction; closer = neutral occlusion) directly strengthen PocketScan's `TsdfVolumeManager` multi-view geometric consistency filter on glossy/specular surfaces (`piano`).
   - Keeping **seed-anchored consistency checks** and rejecting points whose normal contradictions outnumber supporting views prevents surface thickening and double walls without sacrificing weakly-observed geometry.
3. **Cavity-Capping / Webbing Filter & Unseen-Face Culling (`RemoveLongEdgeFacesCapped`, `RemoveUnseenMeshFaces`):**
   Multi-depth normal-axis BVH probing (reach $2\times$, cone $0.2\times$) and z-buffer unseen-face culling (`1%` relative depth tolerance) are compact geometric post-passes well-suited to PocketScan's $\le 150\text{k}$-triangle meshes for stripping stray back-faces and depth-jump bridges.
4. **Compact 11-Byte `.dmap` Quantization (`Interface.h:901-959`):**
   Exponent-shifted `fp16` depth + octahedral `2×int16` normals + `uint8` confidence (11 B/px vs 16–20 B/px raw float) is a clean pattern if PocketScan expands its export-time keyframe re-integration cache beyond `kMaxCachedKeyframesForReintegration = 240` under mobile RAM constraints.
5. **Texture Mapping Blueprint (`SceneTexture.cpp` + `LBP.h`):**
   If PocketScan adds UV-textured `.glb` export beyond vertex colors, OpenMVS's $O(L)$ Potts LBP + YCbCr `Eigen::ConjugateGradient` global seam leveling + push-pull gutter bleed is modular, Eigen-native, and runs on CPU without GPU shaders.
6. **Why PocketScan's TSDF Still Fits Mobile Better Than Delaunay Graph-Cut:**
   OpenMVS's CGAL Delaunay + `TetraFlow` requires ~2 kB/vertex (~313 B/cell) and global offline tetrahedralization over the entire cloud; PocketScan's streaming `ScalableTSDFVolume` + Marching Cubes stays bounded-memory, real-time, and naturally averages noisy monocular depth predictions.

### Source-Verified Bugs & Pitfalls in Upstream OpenMVS (`663dfe4`)
1. **OpenMP in-place image data races in seam leveling ([`SceneTexture.cpp:1710-1756, 1990-2106`](../reference/openmvs/libs/MVS/SceneTexture.cpp#L1710-L1756)):** Both `GlobalSeamLeveling` and `LocalSeamLeveling` parallelize over patches and mutate `images[label].image` in-place while same-view overlapping patch ROIs (merged only *after* line 2258) and neighbor-patch reads in `LocalSeamLeveling` access the same image concurrently.
2. **Unchecked border indexing & zero-length seam division (`SceneTexture.cpp:1824-1836, 2054`):** `ProcessMask` indexes `mask(r±1, c±1)` over `0..rows-1, 0..cols-1` without bounds checks (relying solely on prior erosion + 2-px padding); `RasterPatch` divides by `length` without guarding `length == 0`.
3. **NaN bypass in Delaunay sink-capacity clamp (`SceneReconstruct.cpp:712, 732, 1170`):** Degenerate coplanar tetrahedra can yield `NaN` circumcenters that bypass `ctLenSq == 0.f` and `if (t > maxCap) t = maxCap`.
4. **Hardcoded 3-px border in `TRasterMeshBase::ProjectVertex` (`Mesh.h:417`):** Silently drops triangles touching the 3-px border unless overridden.
5. **CLI vs. Library default divergences:** `ReconstructMesh` CLI uses `distInsert = 1.5, bUseFreeSpaceSupport = false` vs struct defaults `2.0, true` (`Scene.h:221`); `TextureMesh` CLI uses `fRatioDataSmoothness = 0.1` vs library `0.3` (`Scene.h:270`); `DensifyPointCloud` CLI overrides `--max-resolution 2560`, `--number-views 8/5`, `--iters 4/3` vs `OPTDENSE` `3200 / 0 / 3`; `Mesh::Subdivide` splits faces $> 2 \cdot \text{maxArea}$ (`MeshHalfMesh.cpp:259`), not `maxArea`.
6. **Undocumented `EIGEN_MPL2_ONLY` discrepancy (`COPYRIGHT.md:43`):** Claimed in `COPYRIGHT.md` but never defined in `CMakeLists.txt` or headers.
7. **Convex-hull opening on inward-facing Delaunay scans:** Assigning `SourceCapacity = kInf` to all frustum-visible hull-adjacent infinite cells cancels behind-surface $D_{\text{in}}$ votes that cross out of the convex hull.

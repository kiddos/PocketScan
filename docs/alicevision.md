# AliceVision Architecture & 3D Reconstruction Pipeline Notes

**Reference Repository:** [`reference/alicevision`](../reference/alicevision) (`v3.4.0-develop`, commit `ef5d42bf3`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/pose_graph_optimizer.h`](../app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](../app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/tsdf_volume_manager.h`](../app/src/main/cpp/include/tsdf_volume_manager.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](../app/src/main/cpp/include/reconstruction_pipeline.h)

## Table of Contents

1. [Overview, Licensing, Dependencies & Pipeline Architecture](#1-overview-licensing-dependencies--pipeline-architecture)
2. [Core Data Model, Coordinate Conventions & Camera / Distortion Mathematics](#2-core-data-model-coordinate-conventions--camera--distortion-mathematics)
3. [Front-End: Features, Retrieval, Matching, KVLD & Robust Estimation](#3-front-end-features-retrieval-matching-kvld--robust-estimation)
4. [Multiview Solvers, Incremental/Modular SfM & Global SfM](#4-multiview-solvers-incrementalmodular-sfm--global-sfm)
5. [Ceres Bundle Adjustment & Local BA Graph](#5-ceres-bundle-adjustment--local-ba-graph)
6. [Dense MVS: Depth Map Estimation (Plane Sweeping, SGM, Refinement) & Filtering](#6-dense-mvs-depth-map-estimation-plane-sweeping-sgm-refinement--filtering)
7. [Volumetric Meshing: Point Cloud Fusion & 3D Delaunay Graph-Cut (`fuseCut`)](#7-volumetric-meshing-point-cloud-fusion--3d-delaunay-graph-cut-fusecut)
8. [Mesh Cleaning, Smoothing, Denoising, Decimation, UV & Multi-Band Texturing](#8-mesh-cleaning-smoothing-denoising-decimation-uv--multi-band-texturing)
9. [Actionable Takeaways for PocketScan](#9-actionable-takeaways-for-pocketscan)

---

## 1. Overview, Licensing, Dependencies & Pipeline Architecture

AliceVision is a C++20 photogrammetric 3D reconstruction framework (backing the Meshroom node-graph UI) unifying an **openMVG + libmv**-derived Structure-from-Motion (SfM) engine with a **CMPMVS** (Jancosek & Pajdla, CTU Prague)-derived Multi-View Stereo (MVS), Delaunay Graph-Cut meshing, normal-filtering denoising, and multi-band texturing pipeline.

### Licensing & Build Footprint ([`COPYING.md`](../reference/alicevision/COPYING.md), [`src/CMakeLists.txt`](../reference/alicevision/src/CMakeLists.txt))
- **License:** **MPL-2.0** core (with MIT portions in `multiview`/`robustEstimation` from `libmv`, BSD-2-Clause `matching/kvld`, and `EIGEN_MPL2_ONLY`).
- **Required dependencies:** C++20 (`CMake >= 3.30`), Boost ≥ 1.76 (including BGL for Boykov-Kolmogorov max-flow), Eigen3, OpenEXR ≥ 2.5, OpenImageIO ≥ 3.0, Assimp, internal `nonFree/vlsift`.
- **SfM dependencies (`ALICEVISION_BUILD_SFM=ON`):** Ceres Solver (`SuiteSparse` / `AccelerateSparse`), FLANN + LZ4, Nanoflann, CoinUtils + Clp + Osi (LP solvers), LEMON (graph/BFS/Union-Find).
- **MVS dependencies (`ALICEVISION_BUILD_MVS=ON`):** Geogram (`BDEL` 3D Delaunay, `ABF`/`LSCM` UV unwrapping, CVT remeshing), OpenMesh (QEM decimation), internal `MeshSDFilter` (Static/Dynamic normal denoising).
- **GPU Backends (`ALICEVISION_DEPTHMAP_BACKEND`):**
  - **CUDA** (`src/aliceVision/depthMap/`): default on Linux/Windows; uses `cudaMipmappedArray_t` hardware trilinear `fp16` textures and `__constant__` memory (`100` camera param slots).
  - **SYCL** (`src/aliceVision/depthMap_sycl/`): AdaptiveCpp (`ACPP_TARGETS=generic`) portable CPU/NVIDIA/AMD/Intel backend with identical math, software trilinear mipmaps over flat pitched buffers, and no 100-camera constant-memory cap.
- **Optional modules:** PopSift (CUDA SIFT), CCTag / AprilTag, OpenCV, ONNXRuntime, Embree 4, Alembic, USD, LiDAR (`E57Format`), HDR, Panorama, Photometric Stereo.

> **Android NDK Implication:** Like COLMAP, AliceVision's full dependency tree (Boost, Ceres + SuiteSparse, OpenImageIO/OpenEXR, Clp/Osi, Geogram, OpenMesh, CUDA/SYCL) prevents direct linking into `libpocketscan.so`. However, its **mathematical formulations**—notably A-Contrario RANSAC, camera-frame SE(3) BA manifolds, covisibility Local BA with focal-stability graph cutting, occlusion-robust 2nd-best SGM cost fusion, color-guided depth refinement, Delaunay Graph-Cut visibility carving, and Static/Dynamic normal denoising—are clean blueprints for selective C++20 porting.

### Standard 18-Node Photogrammetry Pipeline ([`meshroom/photogrammetry.mgt`](../reference/alicevision/meshroom/photogrammetry.mgt#L2520-L2746))
```
CameraInit → FeatureExtraction → ImageMatching → FeatureMatching
  → TracksBuilding → RelativePoseEstimating → SfMBootStrapping → SfMExpanding
  → SfMTransform → SfMColorizing → IntrinsicsTransforming → ExportImages
  → DepthMap (SGM + Refine) → DepthMapFilter → Meshing (FuseCut)
  → MeshFiltering (Clean + Bi-Laplacian) → Texturing (UV + Multi-Band) → CopyFiles
```
*(Legacy single-node `IncrementalSfM` / `GlobalSfM` + `PrepareDenseScene` executables also remain in [`src/software/pipeline/`](../reference/alicevision/src/software/pipeline/).)*

---

## 2. Core Data Model, Coordinate Conventions & Camera / Distortion Mathematics

### Rigid Poses & Rig Composition ([`Pose3.hpp`](../reference/alicevision/src/aliceVision/geometry/Pose3.hpp#L18-L92), [`SfMData.hpp`](../reference/alicevision/src/aliceVision/sfmData/SfMData.hpp#L518-L533), [`CameraPose.hpp`](../reference/alicevision/src/aliceVision/sfmData/CameraPose.hpp#L122-L137))
- **`geometry::Pose3`** stores the **world-to-camera** rigid transform in CV coordinates ($+X$ right, $+Y$ down, $+Z$ forward) parameterized by rotation $R = {^c R_w} \in SO(3)$ and world camera center $\mathbf{C} = {^w\mathbf{c}}$:
  $$T_{cw} = \begin{bmatrix} R & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}, \qquad \mathbf{t} = -R\,\mathbf{C}, \qquad P(\mathbf{X}) = R(\mathbf{X} - \mathbf{C}) = R\mathbf{X} + \mathbf{t}$$
  with depth $z = (R(\mathbf{X} - \mathbf{C}))_z$, inverse $T_{wc} = \text{Pose3}(R^\top, \mathbf{t})$, and similarity action $\mathbf{X}' = S R_s \mathbf{X} + \mathbf{t}_s \implies (R', \mathbf{C}') = (R R_s^\top,\; S R_s \mathbf{C} + \mathbf{t}_s)$.
- **`CameraPose`** encodes 6-DoF estimator state as $[\boldsymbol{\theta}^\top, \mathbf{C}^\top]$ ($R = \exp([\boldsymbol{\theta}]_\times)$ and **camera center** $\mathbf{C}$, not $\mathbf{t}$).
- **Multi-camera Rigs ([`Rig.hpp`](../reference/alicevision/src/aliceVision/sfmData/Rig.hpp#L25-L207)):** Shared rig pose ID is `hash_combine(rigId, frameId)`; view extrinsics compose by left-multiplication:
  $$T_{\text{view}} = T_{\text{subPose}} \cdot T_{\text{rigPose}} \implies \mathbf{X}_{\text{cam}} = R_{\text{sub}}\!\left(R_{\text{rig}}(\mathbf{X} - \mathbf{C}_{\text{rig}}) - \mathbf{C}_{\text{sub}}\right)$$
- **`SfMData` entities:** `Views` (`View` → `ImageInfo` EXIF/resolution), `Poses`, `Intrinsics`, `Landmarks` (3D $\mathbf{X}$, optional `referenceView`, `parallaxRobust` flag, and `Observations` carrying 2D pixel coords, scale, weight, and optional `_depth`), `Rigs`, `Constraints2D`, `ConstraintsPoint`, `SurveyPoints`, and `RotationPriors`.

### Camera Projection & Dual Distortion / Undistortion Pipeline ([`camera/`](../reference/alicevision/src/aliceVision/camera/))
Class hierarchy: `IntrinsicBase` → `IntrinsicScaleOffset` → `IntrinsicScaleOffsetDisto` → `{Pinhole, Equidistant, Equirectangular}`.

- **Principal Point & Scale ([`IntrinsicScaleOffset.hpp`](../reference/alicevision/src/aliceVision/camera/IntrinsicScaleOffset.hpp#L46-L167)):**
  Stores scale $(f_x, f_y)$ and center offset $(\delta_x, \delta_y)$, giving principal point $\mathbf{c} = (w/2 + \delta_x,\; h/2 + \delta_y)$ and pixel aspect ratio $\text{PAR} = f_y / f_x$:
  $$\mathbf{u} = \text{cam2ima}(\mathbf{p}) = \begin{pmatrix} f_x p_x + c_x \\ f_y p_y + c_y \end{pmatrix}, \qquad \mathbf{p} = \text{ima2cam}(\mathbf{u}) = \begin{pmatrix} (u_x - c_x)/f_x \\ (u_y - c_y)/f_y \end{pmatrix}$$
- **Projection Models:**
  1. **`Pinhole`** ([`Pinhole.cpp`](../reference/alicevision/src/aliceVision/camera/Pinhole.cpp#L14-L248)): $\mathbf{p} = (X/Z, Y/Z)^\top$; unit-sphere lift $\hat{\mathbf{x}} = (p_x, p_y, 1)^\top / \sqrt{p_x^2 + p_y^2 + 1}$.
  2. **`Equidistant`** ([`Equidistant.cpp`](../reference/alicevision/src/aliceVision/camera/Equidistant.cpp#L17-L300)): overrides `cam2ima(p) = R_c p + c` ($R_c = \frac{1}{2}\min(w,h)$); with $\text{fov} = \min(W_s, H_s) / f_{\text{mm}}$:
     $$\theta = \operatorname{atan2}(\sqrt{X^2+Y^2}, Z), \quad \phi = \operatorname{atan2}(Y, X), \quad r = \frac{\theta}{0.5\,\text{fov}}, \quad \mathbf{p} = (r\cos\phi, r\sin\phi)^\top$$
     and inverse $\theta = 0.5\,\text{fov}\|\mathbf{p}\|$, $\hat{\mathbf{x}} = (\cos\phi\sin\theta, \sin\phi\sin\theta, \cos\theta)^\top$.
  3. **`Equirectangular`** ([`Equirectangular.cpp`](../reference/alicevision/src/aliceVision/camera/Equirectangular.cpp#L19-L172)): $\mathbf{p} = (\operatorname{atan2}(\hat{x}, \hat{z}),\; \arcsin(\hat{y}))^\top$, inverse $\hat{\mathbf{x}} = (\cos\varphi\sin\lambda,\; \sin\varphi,\; \cos\varphi\cos\lambda)^\top$.
- **Dual Distortion (`Distortion*`) + Undistortion (`Undistortion*`) Composition ([`IntrinsicScaleOffsetDisto.hpp`](../reference/alicevision/src/aliceVision/camera/IntrinsicScaleOffsetDisto.hpp#L108-L141)):**
  An intrinsic supports a normalized-plane forward distortion $D$ and/or a pixel-space VFX undistortion $U$:
  $$\text{addDistortion}(\mathbf{p}) = \text{ima2cam}\!\Big(U^{-1}\big(\text{cam2ima}(D(\mathbf{p}))\big)\Big), \qquad \text{removeDistortion}(\mathbf{p}) = D^{-1}\!\Big(\text{ima2cam}\big(U(\text{cam2ima}(\mathbf{p}))\big)\Big)$$
  All inverse derivatives use the exact implicit function theorem: $\frac{\partial D^{-1}}{\partial \mathbf{p}} = \big(\frac{\partial D}{\partial \mathbf{q}}\big)^{-1}$ and $\frac{\partial D^{-1}}{\partial \boldsymbol{\theta}} = -\big(\frac{\partial D}{\partial \mathbf{q}}\big)^{-1}\frac{\partial D}{\partial \boldsymbol{\theta}}$ at $\mathbf{q} = D^{-1}(\mathbf{p})$.
- **Normalized-Plane Distortion Models ($r^2 = x^2 + y^2$):**
  - `DistortionRadialK1` / `K3` / `K3PT`: $\mathbf{p}(1 + k_1 r^2 + k_2 r^4 + k_3 r^6)$ (divided by $1+k_1+k_2+k_3$ for `K3PT`); inverted by bisection ($\epsilon = 10^{-8}$ / $10^{-12}$).
  - `DistortionBrown` ([`DistortionBrown.cpp`](../reference/alicevision/src/aliceVision/camera/DistortionBrown.cpp#L13-L125)): radial $(k_1, k_2, k_3)$ + tangential $x_d = x(\dots) + t_2(r^2 + 2x^2) + 2t_1 xy$, $y_d = y(\dots) + t_1(r^2 + 2y^2) + 2t_2 xy$; inverted by Newton-Raphson (max 10 iters, $\epsilon = 10^{-8}$).
  - `DistortionFisheye` (Kannala-Brandt 4-param, [`DistortionFisheye.cpp`](../reference/alicevision/src/aliceVision/camera/DistortionFisheye.cpp#L12-L158)): $\theta = \arctan(r)$, $\theta_d = \theta + k_1\theta^3 + k_2\theta^5 + k_3\theta^7 + k_4\theta^9$, $\mathbf{p}_d = (\theta_d / r)\mathbf{p}$; inverted via 20 fixed-point iterations $\theta \leftarrow \theta_d / (1 + k_1\theta^2 + \dots + k_4\theta^8)$.
  - `DistortionFisheye1` (Devernay-Faugeras FOV): $\mathbf{p}\frac{\arctan(2r\tan(k_1/2))}{k_1 r}$ with closed-form inverse $\mathbf{p}\frac{\tan(rk_1)}{2r\tan(k_1/2)}$.
- **Pixel-Space VFX Undistortion Models** (normalized by half-diagonal $D = \frac{1}{2}\sqrt{w^2 + (h/\text{pa}_{\text{eff}})^2}$; inverted by Newton-Raphson):
  - `UndistortionRadialK3`, `Undistortion3DEClassicLD` (5-param anamorphic), `Undistortion3DERadial4` (8-param decentered radial + cylindrical bending $R(\phi')\operatorname{diag}(q, 1/q)R(-\phi')$), `Undistortion3DEAnamorphic4` ([`Undistortion3DEA4.cpp`](../reference/alicevision/src/aliceVision/camera/Undistortion3DEA4.cpp#L32-L316), 13-param rotated degree-4 Fourier harmonics $\cos 2\theta, \cos 4\theta$ + squeeze), and `Undistortion3DEAnamorphic4Fisheye` (adds rectilinear step $\mathbf{u}\frac{F\tan(\|\mathbf{u}\|/F)}{\|\mathbf{u}\|}$ with Jacobian residual scaling).

---

## 3. Front-End: Features, Retrieval, Matching, KVLD & Robust Estimation

### Feature Extraction ([`src/aliceVision/feature/`](../reference/alicevision/src/aliceVision/feature/))
- **SIFT / RootSIFT / PopSift** ([`SIFT.hpp`](../reference/alicevision/src/aliceVision/feature/sift/SIFT.hpp#L32-L107)): VLFeat CPU (`SIFT`, `SIFT_FLOAT`, `SIFT_UPRIGHT`) and CUDA PopSift. Default RootSIFT applies $d_k = \lfloor 512\sqrt{s_k / \sum_j s_j} \rfloor$ (`maxTotalKeypoints = 10000`, `GridSort` by $\sigma \cdot \text{peak}$ across $4\times 4$ grid, auto 2× upscaling `_firstOctave = -1` for images $\le 3000\times 2000$).
- **DSP-SIFT** ([`ImageDescriber_DSPSIFT_vlfeat.cpp`](../reference/alicevision/src/aliceVision/feature/sift/ImageDescriber_DSPSIFT_vlfeat.cpp#L25-L379)): Domain-Size Pooling over VLFeat `vl_covdet` (DoG), averaging raw SIFT descriptors across `dspNumScales` scales in $[1/6, 3.0]$ before RootSIFT normalization.
- **AKAZE & Markers:** Fast Explicit Diffusion (`PM_G2`) with `AKAZE` (64-D MSURF), `AKAZE_LIOP` (144-D), and `AKAZE_MLDB` (486-bit binary); optional `CCTAG3/4` and `APRILTAG16H5` fiducials (weighted `1.0` vs `0.14` for local features in strong-support checks).

### Image Retrieval ([`voctree/`](../reference/alicevision/src/aliceVision/voctree/), [`imageMatching/`](../reference/alicevision/src/aliceVision/imageMatching/))
- Quantizes descriptors greedily top-down under squared L2 to leaf visual words with IDF weights $w_{\text{idf}}(i) = \ln(N / N_i)$.
- Default similarity score in `Database::find` ([`VocabularyTree.cpp`](../reference/alicevision/src/aliceVision/voctree/VocabularyTree.cpp#L114-L158)) is **`strongCommonPoints`**:
  $$S_{\text{strong}}(v_1, v_2) = -\sum_{w \in v_1 \cap v_2} \mathbb{I}\!\big[c_1(w) = 1 \;\land\; c_2(w) = 1\big]$$
  counting words appearing *uniquely once* in both images (more robust to repetitive structures than standard TF-IDF). Pair generators support `EXHAUSTIVE`, `VOCABULARYTREE`, `SEQUENTIAL`, `SEQUENTIAL_AND_VOCABULARYTREE`, `FRUSTUM`, `MIRROR`, and `KEYFRAMES_WINDOW`.

### Matching & KVLD ([`matching/`](../reference/alicevision/src/aliceVision/matching/))
- **Backends:** `BRUTE_FORCE_L2` (SSE/vectorized), `BRUTE_FORCE_HAMMING`, `ANN_L2` (FLANN 4 randomized KD-trees, 128 checks), and **`FAST_CASCADE_HASHING_L2`** ([`CascadeHasher.hpp`](../reference/alicevision/src/aliceVision/matching/CascadeHasher.hpp#L63-L323)):
  - Zero-centers descriptors $\tilde{\mathbf{d}} = \mathbf{d} - \boldsymbol{\mu}$, projects onto 128-bit primary binary hash $h_j = \mathbb{I}[(P_1 \tilde{\mathbf{d}})_j > 0]$ and `6` secondary bucket tables of `10` bits each ($1024$ buckets/group). Retrieves union of colliding buckets, bucket-sorts by Hamming distance on $h$, and runs exact squared L2 on the top `10` candidates.
  - Filtered by Lowe's ratio test ($d_1^2 < r^2 d_2^2$) and optional mutual cross-check.
- **KVLD — K-Virtual Line Descriptor ([`kvld.cpp`](../reference/alicevision/src/aliceVision/matching/kvld/kvld.cpp#L102-L360)):** For each candidate pair of matches $(m_1, m_2)$ within radius $\sqrt{3WH / (0.04 N \pi)}$, tests local similarity-transform vector consistency ($< 0.5$) and compares 10 circular disks along the connecting virtual line (8-bin gradient histograms + 24-bin dominant orientations):
  $$\Delta_{\text{VLD}} = 0.36 \sum_{i=0}^{9}\sum_{j=0}^{7} |D_{1,ij} - D_{2,ij}| + \frac{0.64}{24}\sum_{i=0}^{9} \min(|\Delta\phi_i|, 24 - |\Delta\phi_i|)(w_{1,i} + w_{2,i}) < 0.35$$
  iteratively pruning matches with $< K = 3$ consistent neighbors.

### A-Contrario RANSAC & LO-RANSAC ([`ACRansac.hpp`](../reference/alicevision/src/aliceVision/robustEstimation/ACRansac.hpp#L24-L413), [`NACRansac.hpp`](../reference/alicevision/src/aliceVision/robustEstimation/NACRansac.hpp#L22-L233), [`LORansac.hpp`](../reference/alicevision/src/aliceVision/robustEstimation/LORansac.hpp#L43-L411))
Instead of a hand-tuned inlier threshold, **AC-RANSAC** (Moisan, Moulon & Monasse) automatically selects the error threshold minimizing the **Number of False Alarms (NFA)** — an upper bound on the expected number of accidental $k$-inlier models under a uniform background hypothesis:
- Given $n$ matches, minimal sample size $s$, max models per sample $N_{\text{out}}$, error dimension $d$, and sorted residuals $r_{(1)} \le \dots \le r_{(n)}$ (where $r_{(k)} = \sqrt{e_{(k)}} + \varepsilon$ in `ACRANSAC`, or unsquared $e_{(k)} + \varepsilon$ in `NACRANSAC`):
  $$\log_{10}\alpha(r_k) = \log_{10}\alpha_0 + d\cdot\log_{10}(r_k)$$
  $$\log_{10}\text{NFA}(k) = \log_{10}\!\big(N_{\text{out}}(n - s)\big) + (k - s)\log_{10}\alpha(r_k) + \log_{10}\binom{n}{k} + \log_{10}\binom{k}{s}$$
- **Kernel $\log_{10}\alpha_0$ & $d$:**
  - Fundamental (point-to-line, conditioned by $N_2 = 1/\sqrt{w_2 h_2}$): $\log_{10}\alpha_0 = \log_{10}\!\big(\frac{2D}{A \cdot N_2}\big)$, $d = 1$.
  - Homography (point-to-point): $\log_{10}\alpha_0 = \log_{10}\!\big(\frac{\pi}{A \cdot N_2^2}\big)$, $d = 2$.
  - Spherical Essential (`RelativeSphericalKernel`, angular error $e_i = |\arcsin(\hat{\mathbf{x}}_2^\top \widehat{E\hat{\mathbf{x}}_1})|$ in `NACRANSAC`): $\log_{10}\alpha_0 = \log_{10}(2\cdot\text{pixelProbability}_2)$, $d = 1$.
- **Accelerations & Stopping:**
  - **Linear-time sort-skip (`bestNFALowerBound`, [`ACRansac.hpp`](../reference/alicevision/src/aliceVision/robustEstimation/ACRansac.hpp#L136-L222)):** buckets unsorted errors into power-of-2 + 4-bit mantissa bins (`16` bins/octave via `std::frexp`) and computes an exact NFA lower bound; skips $O(n\log n)$ sorting whenever `lowerBound >= minNFA`.
  - **Focused refinement:** reserves 10% of iterations; once a meaningful model ($\log_{10}\text{NFA} < 0 \iff \text{NFA} < 1$) is found, restricts sampling to the current inlier set for the 10% reserve. Rejects all models if $\min\log_{10}\text{NFA} \ge 0$.
- **LO-RANSAC (Lebeda-Matas-Chum BMVC 2012, [`LORansac.hpp`](../reference/alicevision/src/aliceVision/robustEstimation/LORansac.hpp#L172-L411)):** Adaptive stopping $N_{\max} = \min(4096, \lfloor \ln(\eta)/\ln(1-\varepsilon^s)\rfloor)$ ($\eta = 0.01$); whenever a new best model is found, draws `10` inner subsets from expanded inliers ($m_\theta \theta$, $m_\theta = \sqrt{2}$) and runs `4` iterations of IRLS (`fitLS` with weights $w_i = 1/\max(10^{-3}, e_i)^2$) while linearly shrinking the threshold from $\sqrt{2}\theta_0 \to \theta_0$.

---

## 4. Multiview Solvers, Incremental/Modular SfM & Global SfM

### Minimal Solvers & Triangulation ([`src/aliceVision/multiview/`](../reference/alicevision/src/aliceVision/multiview/))
- **5-Pt Essential (Nistér / Stewénius, [`Essential5PSolver.cpp`](../reference/alicevision/src/aliceVision/multiview/relativePose/Essential5PSolver.cpp#L65-L196)):** Extracts 4D nullspace $E(x,y,z) = x E_1 + y E_2 + z E_3 + E_4$ via SVD, builds 10 cubic constraints ($\det E = 0$ and $E E^\top E - \frac{1}{2}\operatorname{tr}(E E^\top)E = 0$) in 20 graded monomials, reduces $C = [C_1 \mid C_2] \to M = C_1^{-1}C_2$ via `FullPivLU`, and extracts up to 10 real solutions from the $10\times 10$ action matrix eigendecomposition; disambiguated across the 4 twisted pairs $(UWV^\top, \pm \mathbf{u}_3), (UW^\top V^\top, \pm \mathbf{u}_3)$ by positive cheirality.
- **7/8-Pt Fundamental & 4-Pt Homography:** 7-pt solves cubic $\det(F_1 + \alpha F_2) = 0$; 8-pt enforces $\operatorname{rank}(F)=2$ via SVD; 4-pt DLT (planar or spherical $[\mathbf{p}_2]_\times H \mathbf{p}_1 = 0$). Also includes Kukelova 10-pt radial-distortion Fundamental (`Fundamental10PSolver`).
- **Resection / PnP:** Kneip CVPR 2011 **P3P** (closed-form Ferrari quartic in $\cos\theta$, [`P3PSolver.cpp`](../reference/alicevision/src/aliceVision/multiview/resection/P3PSolver.cpp#L16-L289)), **EPnP** (4 PCA control points + linearized $\boldsymbol{\beta}$ + Horn quaternion orientation), **6-pt DLT** (shifted by $-\mathbf{X}_0$, nullspace ratio $> 10^{-5}$), plus `P4Pf` and `P5Pfr`.
- **Triangulation ([`Triangulation.cpp`](../reference/alicevision/src/aliceVision/multiview/triangulation/Triangulation.cpp#L19-L147)):**
  - 2-view DLT & Spherical DLT (stacking $[\mathbf{v}_k]_\times(\mathbf{X} - \mathbf{c}_k) = 0$); N-view homogeneous/algebraic/spherical DLT.
  - **Iterated Reweighted Linear Triangulation (`Triangulation::compute`, 3 iters):** solves weighted normal equations $A^\top A \mathbf{X} = A^\top \mathbf{b}$ starting at $w_i = 1$ and reweighting $w_i \leftarrow 1 / (P_i \tilde{\mathbf{X}})_3$ to approximate true pixel reprojection error.
  - **N-View LO-RANSAC Triangulation:** minimal 2-view algebraic/spherical solver + IRLS refinement ($w_i = 1/\max(10^{-3}, e_i)^2$, default `8.0` px threshold, $\ge 3^\circ$ parallax, spherical cheirality $\hat{\mathbf{d}}_{\text{obs}} \cdot \widehat{R(\mathbf{X}-\mathbf{c})} > 0$).

### Track Building ([`TracksBuilder.cpp`](../reference/alicevision/src/aliceVision/track/TracksBuilder.cpp#L49-L154))
- Builds connected components over `(viewId, (descType, featIndex))` via `lemon::UnionFindEnum`.
- **Conflict ("fork") filtering:** if two distinct features from the *same* view fall into the same connected component (`distinctViews != componentSize`), the entire track is discarded rather than split.

### Classic Incremental SfM vs. Modern Modular Pipeline (`bootstrapping` + `expanding`)
1. **Classic `ReconstructionEngine_sequentialSfM`** ([`ReconstructionEngine_sequentialSfM.cpp`](../reference/alicevision/src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp#L235-L2086)):
   - **Initial pair:** No H-vs-F ratio test; runs 5-pt E AC-RANSAC (`> 100` inliers), triangulates to get median parallax $\theta_{\text{med}}$, and ranks by $\theta_{\text{med}} \cdot \min(S_{\text{pyr}}(I), S_{\text{pyr}}(J))$ (inverting score to $-1/\text{score}$ when $\theta_{\text{med}} \notin [5^\circ, 40^\circ]$).
   - **Next-Best-View Pyramid Scoring:** 5-level grid ($2\times 2$ to $32\times 32$) with **coarse-heavy weights** $w_l = 2^{L - (l+1)} \in \{16, 8, 4, 2, 1\}$ (unlike COLMAP's fine-heavy weights), scoring $\sum_l w_l |\text{occupiedCells}_l|$ against threshold $0.2\sum_l w_l (2^{l+1})^2$. Processes single views while $|\text{poses}| < 30$, then batches up to `30` views (breaking on newly seen intrinsics).
   - **Resection, Rig Calibration & Pruning:** P3P AC-RANSAC/LO-RANSAC + single-view Ceres refinement; calibrates rigs once $\ge 20$ independent views exist per sub-pose ($T_{\text{sub}} = T_{\text{indep}} T_{\text{rig}}^{-1}$); post-BA loop strips observations with depth $< 0$ or residual $> 4$ px, landmarks with $< 2$ views or max angle $< 2^\circ$, and poses with $< 30$ points, repeating BA while outliers $> 50$.
2. **Modern Modular Pipeline (`tracksBuilding` → `relativePoseEstimating` → `sfmBootstrapping` → `sfmExpanding`)** ([`ExpansionProcess.cpp`](../reference/alicevision/src/aliceVision/sfm/pipeline/expanding/ExpansionProcess.cpp#L40-L89)):
   - **Camera-agnostic spherical geometry throughout:** `RelativeSphericalKernel` (5-pt E + `NACRANSAC`), `ResectionSphericalKernel` (P3P on unit sphere), and `TriangulationSphericalKernel` natively support Pinhole, Equidistant fisheye, and Equirectangular 360° cameras.
   - **Multi-modal bootstrapping:** supports `classic` pair scoring, `mesh` / `mesh_single` (ray-mesh intersection via `MeshPointFetcher` creating `parallaxRobust` landmarks), and `depth` (back-projecting track depth priors).
   - **Two-phase expansion & rollback:** runs `EXPANSION_STRICT` ($2\times$ `minPointsPerPose`) until stalled, then `EXPANSION_PERMISSIVE`; supports pluggable `ExpansionPolicyLegacy` (quadtree pyramid) and `ExpansionPolicySequence` (video frame-distance priority); rolls back weak resections ($< 100$ inliers) when a batch contains stronger views so they retry once more 3D structure exists; optionally applies **kNN 2D observation density weighting** ($K=15$, $w_i \propto \operatorname{clamp}(d_{i,K}^2, 1, 5\cdot\text{Area}/N)$) so dense texture clusters cannot dominate BA.

### Global SfM ([`ReconstructionEngine_globalSfM.cpp`](../reference/alicevision/src/aliceVision/sfm/pipeline/global/ReconstructionEngine_globalSfM.cpp), [`rotationAveraging/`](../reference/alicevision/src/aliceVision/multiview/rotationAveraging/), [`translationAveraging/`](../reference/alicevision/src/aliceVision/multiview/translationAveraging/), [`GlobalPositioning.cpp`](../reference/alicevision/src/aliceVision/sfm/pipeline/positioning/GlobalPositioning.cpp))
1. **Bi-Edge Pruning & Triplet Cycle Consistency:** Keeps largest 2-edge-connected component, lists all 3-cycles $(I,J,K)$, composes $R_{\text{cycle}} = R_{IJ} R_{JK} R_{KI}$, and rejects triplets with `getRotationMagnitude` $\ge 5.0^\circ$ (implementation note: `numeric.cpp:39-45` evaluates $\arccos(\operatorname{tr}(R)/3) \approx \sqrt{2/3}\,\theta$).
2. **Global Rotation Averaging:**
   - **L1RA + IRLS — Chatterjee & Govindu ICCV 2013 (`ROTATION_AVERAGING_L1`, [`l1.cpp`](../reference/alicevision/src/aliceVision/multiview/rotationAveraging/l1.cpp#L529-L720)):** Initializes via Kruskal MST ($R_j = R_{ij} R_i$), linearizes edge residuals on $\mathfrak{so}(3)$ with gauge fixed at `nMainViewID`:
     $$\mathbf{b}_{ij} = w_{ij}\log\!\big(R_j^\top R_{ij} R_i\big), \qquad R_i \leftarrow R_i \exp([\Delta\boldsymbol{\omega}_i]_\times)$$
     Phase 1 solves $\min_{\mathbf{x}} \|\mathbf{b} - A\mathbf{x}\|_1$ via primal-dual interior-point LP (`LDLT`); Phase 2 runs Cauchy/Lorentzian IRLS ($w_k = \frac{\sigma^2}{e_k^2 + \sigma^2}$, $\sigma = 5^\circ$) and filters outlier edges by Hampel's X84 rule ($\operatorname{med}(e) + 5.2\cdot\operatorname{MAD}(e)$).
   - **L2 Spectral Chordal + Ceres Refinement (`ROTATION_AVERAGING_L2`, default, [`l2.cpp`](../reference/alicevision/src/aliceVision/multiview/rotationAveraging/l2.cpp#L73-L283)):** Minimizes $\sum_{(i,j)} \|w_{ij}(\mathbf{r}_j - R_{ij}\mathbf{r}_i)\|_2^2$ via 3 smallest eigenvectors of $A^\top A$ + closest-SVD projection $R_i = UV^\top$ (Martinec 2008), followed by Ceres `SoftLOneLoss(0.03 w)` refinement on $\|\log(R_j R_i^\top R_{ij}^\top)\|_2$.
3. **Global Translation Averaging:**
   - **Trifocal edge coverage:** Covers pose-graph edges with triplets via AC-RANSAC 4-pt **Kahl & Hartley $L_\infty$ known-rotation LP** (`BisectionLP` over Clp): $(R_i \mathbf{X}_j + \mathbf{t}_i)_3 \ge 1$ and $|(R_i \mathbf{X}_j + \mathbf{t}_i)_{1,2} - u_{ij}(R_i \mathbf{X}_j + \mathbf{t}_i)_3| \le \sigma (R_i \mathbf{X}_j + \mathbf{t}_i)_3$, yielding scale-consistent triplet motions $(R_{ij}, \mathbf{t}_{ij})$.
   - **Fusion backends:**
     - `TRANSLATION_AVERAGING_SOFTL1` (default, [`solverL1Soft.cpp`](../reference/alicevision/src/aliceVision/multiview/translationAveraging/solverL1Soft.cpp#L25-L192)): Ceres `SPARSE_NORMAL_CHOLESKY` over camera translations $\mathbf{t}_i$ and per-triplet scales $s_m$:
       $$\min_{\{\mathbf{t}_i\}, \{s_m\}} \sum_k \rho_{\text{SoftL1}(0.01)}\!\big(\|\mathbf{t}_j - R_{ij}\mathbf{t}_i - s_m \mathbf{t}_{ij}\|_2\big) + \sum_m \max(0, 1 - s_m)^2$$
     - `TRANSLATION_AVERAGING_L1` (Moulon ICCV 2013 **$L_\infty$ minimax LP**, [`global_translations_fromTriplets.hpp`](../reference/alicevision/src/aliceVision/linearProgramming/lInfinityCV/global_translations_fromTriplets.hpp#L39-L203)): minimizes $\gamma \ge 0$ subject to $-\gamma \le (\mathbf{T}_j - R_{ij}\mathbf{T}_i - \lambda_m \mathbf{t}_{ij})_\ell \le \gamma$ ($\lambda_m \ge 1$, $\mathbf{T}_0 = \mathbf{0}$) via Clp.
     - `TRANSLATION_AVERAGING_L2_DISTANCE_CHORDAL` (1DSfM, [`solverL2Chordal.cpp`](../reference/alicevision/src/aliceVision/multiview/translationAveraging/solverL2Chordal.cpp#L31-L148)): minimizes $\sum_{(i,j)} w_{ij}^2 \left\|\frac{\mathbf{c}_j - \mathbf{c}_i}{\|\mathbf{c}_j - \mathbf{c}_i\|_2} - \mathbf{u}_{ij}\right\|_2^2$ with $\mathbf{u}_{ij} = -R_j^\top \hat{\mathbf{t}}_{ij}$.
   - **Modern GLOMAP-Style `GlobalPositioning`** ([`GlobalPositioning.cpp`](../reference/alicevision/src/aliceVision/sfm/pipeline/positioning/GlobalPositioning.cpp#L20-L282)): Given global rotations $R_i$ and rotated unit bearings $\mathbf{d}_{ij} = R_i^\top \hat{\mathbf{u}}_{ij}$, jointly optimizes camera centers $\mathbf{c}_i$, 3D points $\mathbf{X}_j$, and ray scales $s_{ij} \ge 10^{-12}$ in Ceres (`SPARSE_SCHUR`, Huber loss):
     $$\mathbf{e}_{ij}(\mathbf{c}_i, \mathbf{X}_j, s_{ij}) = \mathbf{d}_{ij} - s_{ij}(\mathbf{X}_j - \mathbf{c}_i)$$
     iteratively pruning observations exceeding `_maxAngle` until $< 0.1\%$ are removed.

---

## 5. Ceres Bundle Adjustment & Local BA Graph

### `BundleAdjustmentCeres` ([`BundleAdjustmentCeres.cpp`](../reference/alicevision/src/aliceVision/sfm/bundle/BundleAdjustmentCeres.cpp), [`manifolds/pose.hpp`](../reference/alicevision/src/aliceVision/sfm/bundle/manifolds/pose.hpp))
- **Camera-Frame Pose Manifold (`PoseCameraFrameManifold`, [`pose.hpp`](../reference/alicevision/src/aliceVision/sfm/bundle/manifolds/pose.hpp#L31-L232)):**
  Parameter blocks store $[\boldsymbol{\theta}^\top, \mathbf{c}^\top]$ ($R = \exp([\boldsymbol{\theta}]_\times)$), updated by tangent steps $[\boldsymbol{\omega}, \mathbf{v}]$ expressed in the **camera frame**:
  $$R' = \exp([\boldsymbol{\omega}]_\times)\, R, \qquad \mathbf{c}' = \mathbf{c} + R^\top \mathbf{v}$$
  making LM steps origin-invariant and cleanly separating optical-axis depth from lateral camera motion. Its analytic `PlusJacobian` uses the $SO(3)$ inverse left Jacobian:
  $$J_l^{-1}(\boldsymbol{\theta}) = I - \frac{1}{2}[\boldsymbol{\theta}]_\times + \frac{1 - (\|\boldsymbol{\theta}\|/2)\cot(\|\boldsymbol{\theta}\|/2)}{\|\boldsymbol{\theta}\|^2}[\boldsymbol{\theta}]_\times^2$$
  and $R^\top$ for $\mathbf{c}$.
- **Intrinsics Parameterization & Bounds:** Separate scale/offset and distortion blocks synced via `ceres::EvaluationCallback::PrepareForEvaluation`; focal prior clamps $f_y$ within $\pm 0.2\max(w,h)$; optical center refines only when `usageCount >= 3` and is bounded to $\pm 5\%$ of image dimensions.
- **Residual Functors (`sfm/bundle/costfunctions/`):**
  - **Reprojection (`ProjectionErrorFunctor<withSubPose>` + `CostIntrinsicsProject`):** Analytic derivatives via `IntrinsicBase`; residual $\mathbf{r} = W(\hat{\mathbf{u}} - \mathbf{u}_{\text{obs}}) / \text{scale}$, where $W = J_{\text{undist}}^{-1}$ when an `Undistortion` model is present (else $I_2$).
  - **Auxiliary constraints:** `ProjectionMeshErrorFunctor` (2D bearing in reference view intersected with external mesh), `DepthErrorFunctor` ($(X_{c,z} - d_{\text{meas}})/0.1$), `RotationPriorErrorFunctor` ($\frac{180}{\pi}\log(R_2 R_1^\top R_{2\leftarrow 1}^\top)$), `ConstraintPointErrorFunctor` ($100(\mathbf{n}^\top \mathbf{X} - \mathbf{n}^\top \mathbf{X}_0)$), `Constraint2dErrorFunctor` (spherical rotation-only constraint), `SurveyErrorFunctor` (deadzone hinge), and `TemporalConstraintFunctor` (4-frame $C^0/C^1/C^2$ video trajectory smoothness).
- **Loss & Solver Configuration:** Uses **Huber loss only** (`HuberLoss(16.0)`, wrapped in `ScaledLoss` for non-unit weights). Linear solver switches between `DENSE_SCHUR` ($\le 100$ poses or $\le 20$ Local BA poses) and `SPARSE_SCHUR` (`SUITE_SPARSE > CX_SPARSE > EIGEN_SPARSE`), with explicit elimination ordering: Group `0` = landmarks, Group `1` = poses & rig sub-poses, Group `2` = intrinsics & distortions.

### Local Bundle Adjustment Graph ([`LocalBundleAdjustmentGraph.cpp`](../reference/alicevision/src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp#L224-L768), [`LbaPolicyConnexity.cpp`](../reference/alicevision/src/aliceVision/sfm/pipeline/expanding/LbaPolicyConnexity.cpp))
Activated once reconstruction exceeds `100` poses to keep per-step BA cost roughly $O(1)$ instead of $O(N)$:
1. **Graph Topology:** Nodes are reconstructed views connected by: (a) covisibility edges for pairs sharing $\ge 50$ landmarks (guaranteeing at least `10` strongest neighbors/view), (b) rig edges within the same rig, and (c) **intrinsic clique edges** linking all views sharing a non-constant intrinsic.
2. **Focal-Length Stability Criterion ([`LocalBundleAdjustmentGraph.cpp`](../reference/alicevision/src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp#L523-L603)):** Tracks `(nbPoses, focal)` history per intrinsic. Once an intrinsic spans $W = 25$ poses with normalized standard deviation:
   $$\sigma_{\text{norm}} = \frac{\operatorname{stddev}(f_{[t-W:t]})}{\max(f_{\text{all}}) - \min(f_{\text{all}})} \le 0.01 \quad (1\%)$$
   the intrinsic is permanently locked to `CONSTANT` and its clique edges are deleted, severing the global coupling.
3. **Multi-Source BFS State Partition (limit $D = 1$ from newly added views):**
   - **Poses:** $0 \le d \le D \implies$ `REFINED`; $d = D + 1 \implies$ `CONSTANT` (1-hop gauge-fixing boundary shell); $d \ge D + 2$ or unreached $\implies$ `IGNORED`.
   - **Landmarks:** `IGNORED` if no observing view is `REFINED` **or** if *any* observing view is `IGNORED` (prevents cut-boundary bias); otherwise `REFINED`.

---

## 6. Dense MVS: Depth Map Estimation (Plane Sweeping, SGM, Refinement) & Filtering

### MVS Geometry & Ray-Distance Convention ([`MultiViewParams.cpp`](../reference/alicevision/src/aliceVision/mvsUtils/MultiViewParams.cpp#L269-L672))
- `PrepareDenseScene` / `ExportImages` undistorts images into linear EXR (optionally scaling RGB by $\text{EVComp} = \text{exposure}_{\text{med}} / \text{exposure}_i$) and writes $P = K[R \mid t]$.
- `MultiViewParams` scales rows 0–1 of $P$ by $1/s_i$, runs RQ decomposition on $H = KR$ to obtain $C = -H^{-1}p_4 = -R^\top t$ and $iP = R^{-1}K^{-1}$.
- **Crucial Depth Convention:** AliceVision depth maps store **Euclidean distance along the viewing ray** $d = \|X - C\|_2$, not optical-axis $Z$:
  $$\mathbf{X}(u, v, d) = \mathbf{C} + \frac{iP[u, v, 1]^\top}{\|iP[u, v, 1]^\top\|_2}\cdot d$$
  (SGM sweeps fronto-parallel $Z$-planes and converts $z_{\text{fp}} \to d_{\text{ray}}$ on output.)
- **3D Pixel Size & Epipolar Step:**
  - Single-view pixel size: $\delta_c(\mathbf{x}_0, d) = \|\hat{\mathbf{v}}_{u+d, v} \times (\mathbf{C}_c - \mathbf{x}_0)\|_2$.
  - Two-view plane-sweep pixel size: $\delta_{\text{PS}}(\mathbf{p}, rc, tc) = \frac{1}{2}\big(\delta_{rc,tc}^{\text{epi}}(\mathbf{p}) + \delta_{rc}(\mathbf{p})\big)$, where $\delta_{rc,tc}^{\text{epi}}$ triangulates a pixel offset along `tc`'s epipolar line.
- **Two-Stage Target Camera (`tc`) Selection:**
  1. Global (`maxTCams = 10`): counts shared SfM landmarks with ray angle $\theta \in [2^\circ, 70^\circ]$ (`> 20` shared).
  2. Per-tile (`sgmMaxTCamsPerTile = 4`, `refineMaxTCamsPerTile = 4`, tile buffer $1024\times 1024$ with $64$ px padding blended via bilinear ramps): scores landmarks inside the tile ROI by a trapezoidal angle plateau $w(\theta) = \operatorname{plateau}(1^\circ, 10^\circ, 50^\circ, 150^\circ; \theta)$ (peak `1.0` in $[10^\circ, 50^\circ]$).

### Depth Discretization & Plane-Sweeping Similarity Volume ([`SgmDepthList.cpp`](../reference/alicevision/src/aliceVision/depthMap/SgmDepthList.cpp#L47-L653), [`Patch.cuh`](../reference/alicevision/src/aliceVision/depthMap/cuda/device/Patch.cuh#L111-L773), [`SimStat.cuh`](../reference/alicevision/src/aliceVision/depthMap/cuda/device/SimStat.cuh#L74-L155))
1. **Depth List (`SgmDepthList`):** Computes $[Q_{0.001}, Q_{0.999}]$ plane depths of `rc`'s SfM landmarks inflated by `seedsRangeInflate = 0.2`. For each `tc`, steps along `tc`'s epipolar line by $\max(1, \text{sgmScale})$ pixels and triangulates depths (falling back to geometric stepping $z_{k+1} = z_k + \delta_{rc}(z_k, 6\cdot\text{sgmScale})$ if $< 10$ samples). Merges T-camera depth lists by stepping by the finest local step $\Delta z(z) = \min_c |d_{c, i+1} - d_{c, i}|$, rescaling if count exceeds `maxDepths = 1500`.
2. **CIELAB Mipmaps:** Linear RGB is Gaussian-downscaled, converted in-place to CIELAB $(L^*, a^*, b^*) \times 2.55$ in `fp16` `CudaRGBA`, and mipmapped (+6 levels) with consistent-scale mipmap level selection $\ell_T = \ell_R + \log_2(\delta_{rc}/\delta_{tc})$.
3. **Epipolar-Bisector Tilted Patch & Weighted ZNCC:**
   - At plane intersection $\mathbf{p}$, builds a tangent frame tilted to the bisector of viewing rays:
     $$\mathbf{v}_1 = \widehat{\mathbf{C}_r - \mathbf{p}}, \quad \mathbf{v}_2 = \widehat{\mathbf{C}_t - \mathbf{p}}, \quad \hat{\mathbf{y}}_p = \widehat{\mathbf{v}_1 \times \mathbf{v}_2}, \quad \hat{\mathbf{n}}_p = \widehat{\frac{\mathbf{v}_1 + \mathbf{v}_2}{2}}, \quad \hat{\mathbf{x}}_p = \widehat{\hat{\mathbf{y}}_p \times \hat{\mathbf{n}}_p}$$
     generating 3D patch samples $P(x_p, y_p) = \mathbf{p} + d x_p \hat{\mathbf{x}}_p + d y_p \hat{\mathbf{y}}_p$ projected explicitly into both views.
   - **Yoon–Kweon adaptive support weights** over CIELAB $(L^*, a^*, b^*)$ ($\gamma_C = 5.5$ SGM / $15.5$ Refine, $\gamma_P = 8.0$):
     $$w_R(x_p, y_p) = \exp\!\left(-\frac{\|c_R(0,0) - c_R(x_p, y_p)\|_2}{\gamma_C} - \frac{\sqrt{x_p^2 + y_p^2}}{\gamma_P}\right), \qquad w = w_R \cdot w_T$$
   - **Negated Weighted ZNCC** on CIELAB $L^*$ ($x_i = L^*_R, y_i = L^*_T$, $W = \sum_i w_i$):
     $$\text{sim} = -\frac{\operatorname{Cov}_w(X, Y)}{\sqrt{\operatorname{Var}_w(X)\operatorname{Var}_w(Y)}} \in [-1, 1] \qquad (-1 = \text{perfect match})$$
     *(Optionally uses multi-scale `CustomPatchPattern` combining up to 4 circular/square mipmap subparts.)*
4. **Occlusion-Robust 2nd-Best Order-Statistic Volume ([`Sgm.cpp`](../reference/alicevision/src/aliceVision/depthMap/Sgm.cpp#L214-L293), [`deviceSimilarityVolumeKernels.cuh`](../reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolumeKernels.cuh#L197-L232)):**
   - Quantizes $\text{sim} \in [-1, 1] \to c = \operatorname{clamp}(\frac{\text{sim}+1}{2}, 0, 1)\cdot 254 \in [0, 254]$ (`uint8`, `255` = invalid).
   - Tracks both **1st-best** and **2nd-best** lowest costs across `sgmTCams`, replaces uninitialized `255` entries in 2nd-best with 1st-best, and feeds the **2nd-best volume** into SGM — rejecting single-view accidental matches and occluded views without corrupting the cost by averaging.

### Semi-Global Matching (SGM) Cost Aggregation ([`deviceSimilarityVolume.cu`](../reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolume.cu#L262-L426), [`deviceSimilarityVolumeKernels.cuh`](../reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolumeKernels.cuh#L393-L744))
- Aggregates along **4 cardinal paths** ($+Y, -Y, +X, -X$) with $m(x) = \min_z L_r(p - r, z)$:
  $$L_r(p, z) = C(p, z) + \min\!\Big(L_r(p-r, z),\; L_r(p-r, z-1) + P_1,\; L_r(p-r, z+1) + P_1,\; m(x) + P_2(\Delta C)\Big) - m(x)$$
  with constant $P_1 = 10$ and **CIELAB-edge-adaptive $P_2$** ($\Delta C = \|I_R(p) - I_R(p-r)\|_2$, `p2Weighting = 100.0`):
  $$P_2(\Delta C) = 80 + \frac{175}{1 + \exp\!\left(10\cdot\frac{\Delta C - 100}{80}\right)} \in [80, 255]$$
  averaged across the 4 paths. Winner-Takes-All selects $z^* = \arg\min_z S(x,y,z)$, converts $(z^*-1, z^*, z^*+1)$ to ray depths $(d_{-1}, d_0, d_{+1})$, and outputs `(depth, thickness)` with $\text{thickness} = \max(d_{+1}-d_0, d_0-d_{-1})(1 + \text{inflate})$.

### Depth Map Refinement ([`Refine.cpp`](../reference/alicevision/src/aliceVision/depthMap/Refine.cpp#L96-L241), [`deviceDepthSimilarityMapKernels.cuh`](../reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceDepthSimilarityMapKernels.cuh#L25-L608))
1. **Thickness smoothing & upscaling:** Smooths SGM thickness over 3×3 clamped neighbor depth differences, upscales to Refine resolution (`scale = 1, stepXY = 1`), and sets refine step $\delta_{\text{sgm}} = \text{thickness} / H$ ($H = \text{halfNbDepths} = 15$).
2. **Local Half-Depth Sweep (`31` slices) & Sliding Gaussian Sub-Sample Extraction:**
   - Evaluates weighted ZNCC (`wsh = 3`) along the ray at $p(k) = p_{\text{sgm}} + k\delta_{\text{sgm}}\widehat{p_{\text{sgm}}-C_r}$ ($k \in [-15, +15]$), maps similarity through sigmoid $s_{\text{inv}}(\text{sim}) = \big(1 + \exp(10\frac{\text{sim}+0.7}{0.7})\big)^{-1} \in (0,1)$, and **sums** across `refineTCams` into `fp16` volume $V(x, y, k)$.
   - Evaluates $S = 10$ sub-samples per slice ($s \in [-150, +150]$, $\sigma = 15.0$):
     $$E(s) = \sum_{k=-15}^{15} \big(-V(x,y,k)\big)\exp\!\left(-\frac{(k S - s)^2}{2\sigma^2}\right), \qquad d_{\text{ref}} = d_{\text{sgm}} + s^*\frac{\delta_{\text{sgm}}}{S}$$
3. **100-Iteration Color-Guided Gradient Descent (`optimize_depthSimMap_kernel`):**
   - Starting from $z^{(0)} = d_{\text{sgm}}$, computes CIELAB $L^*$ gradient magnitude $g_L$, 4-neighbor centroid projection step $\Delta z_{\text{smooth}}$, and surface bend angle $e = \max(180^\circ - \angle(p_L p_0 p_R), 180^\circ - \angle(p_U p_0 p_B))$.
   - Combines fine data fidelity ($\Delta z_{\text{fine}} = d_{\text{ref}} - z$), smoothness ($\Delta z_{\text{smooth}}$), and coarse anchor ($\Delta z_{\text{rough}} = d_{\text{sgm}} - z$) using 4 sigmoids ($w_{\text{col}}(g_L) \in [5^\circ, 30^\circ]$, $w_{\text{fine}}(\text{sim}_{\text{ref}})$, $w_{\text{flat}}(e; w_{\text{col}})$, $w_{\text{rough}}(|\Delta z_{\text{rough}}| / \delta_{\text{sgm}})$):
     $$z^{(t+1)} = z^{(t)} + w_{\text{rough}}\Delta z_{\text{rough}} + (1 - w_{\text{rough}})\Big(w_{\text{flat}} w_{\text{fine}}\Delta z_{\text{fine}} + (1 - w_{\text{flat}})\Delta z_{\text{smooth}}\Big)$$

### Multi-View Depth Map Filtering ([`Fuser.cpp`](../reference/alicevision/src/aliceVision/fuseCut/Fuser.cpp#L66-L293))
Two-pass CPU filter (binary keep/reject — no depth averaging or free-space carving here):
- **Pass 1 (`filterGroupsRC`):** Backprojects valid pixels from `nNearestCams = 10` neighbor depth maps `tc` into `rc` and counts distinct consistent cameras `nmod` where $|\|\mathbf{C}_r - \mathbf{p}\|_2 - D_{rc}| < \text{pixToleranceFactor}\cdot\delta_{\text{PS}}(\mathbf{p}, rc, tc)$ (`pixToleranceFactor = 2.0`).
- **Pass 2 (`filterDepthMapsRC`):** Promotes Weakly Supported Points (`sim >= 1.0`) to Strongly Supported (`sim -= 2.0`) if $\text{nmod} \ge 3$ (`minNumOfConsistentCamsWithLowSimilarity - 1`); rejects WSP if $\text{nmod} \le 1$ and SSP (`sim < 1.0`) if $\text{nmod} < 2$ (`minNumOfConsistentCams - 1 = 3 - 1`, i.e., requires $\ge 3$ views total including `rc`).

---

## 7. Volumetric Meshing: Point Cloud Fusion & 3D Delaunay Graph-Cut (`fuseCut`)

Rather than voxelized TSDF + Marching Cubes (as in PocketScan), AliceVision reconstructs watertight adaptive-resolution surfaces via **3D Delaunay Tetrahedralization + s-t Min-Cut** (Labatut-Pons-Keriven + Jancosek-Pajdla IJCV).

### 1. Bounding Box & Pixel-Size Point Cloud Fusion ([`Fuser.cpp`](../reference/alicevision/src/aliceVision/fuseCut/Fuser.cpp#L389-L620), [`PointCloud.cpp`](../reference/alicevision/src/aliceVision/fuseCut/PointCloud.cpp#L122-L994))
- **Reconstruction Hexahedron (`hexah`):** Built from 99.9% quantiles (+5% margin) of SfM landmarks (`>= 3` obs, `>= 10°` angle) or PCA-oriented 99.9% quantiles of depth-map points.
- **Tiled Subsampling & KD-Tree Deduplication (`PointCloud::fuseFromDepthMaps`):**
  1. Subsamples each depth map in $\text{step}\times\text{step}$ tiles ($\text{step} = \max(2, \lfloor\sqrt{\sum W_c H_c / 50\times 10^6}\rfloor)$), picking the best pixel maximizing $\text{numOfModals}_{2\times 2} + 1 / (1 + \max(0, \text{sim})\cdot 15)$.
  2. Builds a 3D `nanoflann` KD-tree and suppresses vertex $i$ if any neighbor $j$ within $R_i^2 = 2.0\, s_{\text{sim},i}\delta_i^2$ has strictly better weighted pixel area $s_{\text{sim},j}\delta_j^2 < s_{\text{sim},i}\delta_i^2$.
  3. **Online multi-view fusion (`createVerticesWithVisibilities`):** For every valid depth pixel $\mathbf{p}$ across all cameras, finds 1-NN vertex $v$: adds camera $c$ to `v.cams` if $\|\mathbf{p}-\mathbf{v}\|^2 < 4.0\max(\tau_I^2, \tau_V^2)$, and updates vertex position via running mean $\mathbf{v} \leftarrow \frac{\text{nrc}\cdot\mathbf{v} + \mathbf{p}}{\text{nrc}+1}$ if $\|\mathbf{p}-\mathbf{v}\|^2 < 2.0\tau_V^2$.
  4. Prunes vertices with $|v.\text{cams}| < 2$ or max triangulation angle $\theta_{\max} < 0.1^\circ$, modulates score by $(1 + 15/\theta_{\max})$, and iteratively raises the deduplication radius by $1.5\times$ until $|V| < \text{maxPoints}$ (`5,000,000`).
- **Virtual Helper Points (`nrc = 0`, `cams = {}`):** Inserts camera centers $\mathbf{C}_c$, jittered $11^3$ grid helper points over `inflate(hexah, 1.3)`, 6 outer face-singularity guards, and optional silhouette mask helper points (`pixSize = 0` so they cast empty-space rays only).

### 2. 3D Delaunay Tetrahedralization & Ray-Casting Graph-Cut ([`Tetrahedralization.cpp`](../reference/alicevision/src/aliceVision/fuseCut/Tetrahedralization.cpp#L18-L367), [`GraphFiller.cpp`](../reference/alicevision/src/aliceVision/fuseCut/GraphFiller.cpp#L52-L553), [`Intersections.cpp`](../reference/alicevision/src/aliceVision/fuseCut/Intersections.cpp#L13-L418), [`MaxFlow_AdjList.hpp`](../reference/alicevision/src/aliceVision/fuseCut/MaxFlow_AdjList.hpp#L70-L140))
- **Tetrahedralization:** Geogram parallel 3D Delaunay (`GEO::Delaunay::create(3, "BDEL")`). Graph nodes = tetrahedra $c$; Source $S$ = **EMPTY** (free space), Sink $T$ = **FULL** (solid). Every infinite cell is anchored with $w_S(c) = \text{INT\_MAX}$.
- **Multi-View Ray Voting (`fillGraph` + `TetrahedronsRayMarching`):** For each real vertex $v$ (weight $w_v = \text{float}(v.\text{nrc})$) and each observing camera $c \in v.\text{cams}$:
  1. **Free-space ray (`rayMarchingGraphEmpty`, $v \to \mathbf{C}_c$):** For every crossed tetrahedron facet `prevFacet` (exiting toward $\mathbf{C}_c$), increments `emptinessScore(cell)` $\mathrel{+}= w_v$ and `gEdgeVisWeight(prevFacet)` $\mathrel{+}= w_v$. Any cell within $0.2\|\mathbf{C}_c - \mathbf{v}\|$ of the camera gets hard-clamped $w_S(c) = \text{INT\_MAX}$.
  2. **Behind-surface solid ray (`rayMarchingGraphFull`, $v$ away from $\mathbf{C}_c$):** Marches behind $v$ up to $d_{\max} = \text{nPixelSizeBehind}\cdot\delta_v$ (default $4.0\,\delta_v$), adding $w_{\text{full}} = w_v\cdot\text{fullWeight}$ to `gEdgeVisWeight(enteringFacet)` and adding $w_T(c_{\text{last}}) \mathrel{+}= w_{\text{full}}$ to the farthest intersected cell.
- **Weakly-Supported Surface Gradient Forcing (Jancosek & Pajdla IJCV Eq. 6, [`GraphFiller.cpp`](../reference/alicevision/src/aliceVision/fuseCut/GraphFiller.cpp#L267-L475)):**
  With $\sigma = 4\delta_c(\mathbf{v})$, measures max `emptinessScore` $B$ in $(2\sigma, 6\sigma]$ in front of $v$, max `emptinessScore` $\text{maxSilent}$ within $\pm 2\sigma$ of $v$, and first behind-point cell `emptinessScore` $g$. Whenever a sharp free-space drop occurs:
  $$\frac{g}{B} < 0.1 \;\land\; (B - g) > 10^4 \;\land\; \text{maxSilent} < 100 \implies \text{on}(c_{\text{last}}) \mathrel{+}= (B - g)$$
  boosting sink weight $w_T(c) \leftarrow \max\!\big(w_T(c), \min(10^6, \max(1, w_T(c))\cdot\text{on}(c))\big)$ so weakly-textured surfaces backed by strong free-space visibility are not carved away.
- **Labatut-Pons-Keriven Facet Quality & Directed Edge Capacities ([`Tetrahedralization.cpp`](../reference/alicevision/src/aliceVision/fuseCut/Tetrahedralization.cpp#L293-L367), [`GraphFiller.cpp`](../reference/alicevision/src/aliceVision/fuseCut/GraphFiller.cpp#L510-L541)):**
  For shared facet $f = (A, B, C)$ with unit normal $\mathbf{n}$ between finite tetrahedra $c_1, c_2$ having circumsphere centers $\mathbf{s}_1, \mathbf{s}_2$:
  $$a_k = \min\!\big(\angle(\mathbf{n}, A - \mathbf{s}_k),\; \pi - \angle(\mathbf{n}, A - \mathbf{s}_k)\big), \qquad w_f(f) = 1 - \min(\cos a_1, \cos a_2) \in [0, 1]$$
  (well-shaped surface triangles have $a_k \to 0 \implies w_f \to 0$, cheap to cut; sliver facets have $w_f \to 1$, expensive to cut). Directed capacities with $\alpha_{\text{VIS}} = 1.0, \alpha_{\text{PHOTO}} = 5.0$:
  $$w(u \to v) = \text{gEdgeVisWeight}(f_v)\cdot\alpha_{\text{VIS}} + w_f(f_v)\cdot\alpha_{\text{PHOTO}}$$
  *(Note: `binarize()` loops over all cells and adds both `(u,v)` and `(v,u)` into BGL's `vecS` adjacency list, creating parallel edges that scale finite inter-cell capacities by $2\times$.)*
- **Max-Flow Solver:** Boost Graph Library **Boykov-Kolmogorov** (`boost::boykov_kolmogorov_max_flow`), folding $s$/$t$ links via `score = ws - wt`.

### 3. Tetrahedral Post-Processing & Surface Extraction ([`Mesher.cpp`](../reference/alicevision/src/aliceVision/fuseCut/Mesher.cpp#L30-L682))
1. `removeBubbles()`: flips enclosed EMPTY components containing no virtual vertex to FULL; forces camera-incident cells to EMPTY.
2. `removeDust()` (`< 10` FULL cells), `invertFullStatusForSmallLabels()` (`< 100` cells), and `10` rounds of majority-neighbor flipping ($\ge 3$ of 4 neighbors opposite).
3. **Solid-angle spike/pinhole filtering (`cellsStatusFilteringBySolidAngleRatio`, 2 iters):** Sums incident FULL-tetrahedra solid angle per surface vertex via **Van Oosterom–Strackee (1983)**:
   $$\Omega(\mathbf{a}, \mathbf{b}, \mathbf{c}) = \left|2\operatorname{atan2}\!\Big(\mathbf{a}\cdot(\mathbf{b}\times\mathbf{c}),\; abc + (\mathbf{a}\cdot\mathbf{b})c + (\mathbf{a}\cdot\mathbf{c})b + (\mathbf{b}\cdot\mathbf{c})a\Big)\right|$$
   inverting incident FULL cells if $\Omega_{\text{full}} < 0.2\cdot 4\pi$ (spike) or incident EMPTY cells if $\Omega_{\text{full}} > 0.8\cdot 4\pi$ (pinhole).
4. **Surface Extraction (`createMesh`):** Emits every facet separating a FULL cell from a finite EMPTY cell, oriented outward from the FULL opposite vertex, dropping triangles incident to helper-point connected components larger than `maxNbConnectedHelperPoints = 50`.

---

## 8. Mesh Cleaning, Smoothing, Denoising, Decimation, UV & Multi-Band Texturing

- **Topological Manifold Cleaning ([`MeshClean.cpp`](../reference/alicevision/src/aliceVision/mesh/MeshClean.cpp#L194-L885)):** Chains consistently-oriented 1-ring triangle fans per vertex; resolves non-manifold pinch vertices by duplicating vertices and reassigning disconnected fans/cycles while preserving camera visibilities (up to `10` passes).
- **Kobbelt–Campagna Normalized Bi-Laplacian Smoothing ([`MeshAnalyze.cpp`](../reference/alicevision/src/aliceVision/mesh/MeshAnalyze.cpp#L153-L232), [`MeshEnergyOpt.cpp`](../reference/alicevision/src/aliceVision/mesh/MeshEnergyOpt.cpp#L22-L105)):**
  Used in `MeshFiltering` (default `10` iters, $\lambda = 1.0$, alongside large-edge filtering $\ell_{\max} \ge 60\bar{\ell}$ and elongation filtering). Applies the uniform umbrella $U_1(\mathbf{p}_i) = \frac{1}{|N(i)|}\sum_{j\in N(i)} \mathbf{p}_j - \mathbf{p}_i$ twice and normalizes to avoid shrinkage:
  $$U_2(\mathbf{p}_i) = \frac{1}{|N(i)|}\sum_{j\in N(i)} U_1(\mathbf{p}_j) - U_1(\mathbf{p}_i), \qquad \nu_i = 1 + \frac{1}{|N(i)|}\sum_{j\in N(i)}\frac{1}{|N(j)|}, \qquad \mathbf{p}_i^{(k+1)} = \mathbf{p}_i^{(k)} - \frac{\lambda}{\nu_i} U_2(\mathbf{p}_i^{(k)})$$
  clamped to remain inside the initial mesh AABB.
- **Static/Dynamic (SD) Normal Denoising (Deng et al. IEEE TVCG 2018 + Zhang et al. 2015, [`main_meshDenoising.cpp`](../reference/alicevision/src/software/pipeline/main_meshDenoising.cpp), [`SDFilter.h`](../reference/alicevision/src/dependencies/MeshSDFilter/SDFilter.h#L371-L706), [`MeshNormalFilter.h`](../reference/alicevision/src/dependencies/MeshSDFilter/MeshNormalFilter.h#L379-L650)):**
  In `5` outer iterations on the unit-normalized mesh ($\lambda=2.0, \eta=1.5, \mu=1.5, \nu=0.3$):
  1. **Patch Guidance Normals:** For each face patch $P_i$ (union of 1-rings of its 3 vertices), picks the area-weighted mean normal $\mathbf{g}_i = \bar{\mathbf{n}}_{P_{j^*}}$ minimizing patch saliency-consistency $C(P_j) = \frac{\max_{e\in E_j} s_e}{\epsilon + \sum_{e\in E_j} s_e}\max_{a,b\in P_j}\|\mathbf{n}_a^0 - \mathbf{n}_b^0\|_2$ ($s_e = \|\mathbf{n}_{f_1}^0 - \mathbf{n}_{f_2}^0\|_2$).
  2. **SD Normal Energy & Majorization-Minimization:** With static weights $w_{ij}^{\text{static}} = (a_i+a_j)\exp\!\big(-\frac{\|\mathbf{c}_i-\mathbf{c}_j\|^2}{2\eta_{\text{eff}}^2} - \frac{\|\mathbf{g}_i-\mathbf{g}_j\|^2}{2\mu^2}\big)$ over BFS neighborhood $r = 3\eta_{\text{eff}}$:
     $$E(\{\mathbf{n}_i\}) = \sum_i a_i\|\mathbf{n}_i - \mathbf{n}_i^0\|_2^2 + \lambda_{\text{eff}}\sum_{(i,j)\in\mathcal{N}} w_{ij}^{\text{static}}\!\left(1 - \exp\!\left(-\frac{\|\mathbf{n}_i - \mathbf{n}_j\|_2^2}{2\nu^2}\right)\right)$$
     solved via fixed-point updates $\mathbf{n}_i^{(t+1)} = \operatorname{normalize}\!\left(\frac{2\nu^2}{\lambda_{\text{eff}}}a_i\mathbf{n}_i^0 + \sum_j w_{ij}^{(t)}\mathbf{n}_j^{(t)}\right)$.
  3. **Vertex Reconstruction (`ITERATIVE_UPDATE`, 20 iters):** Local-global ShapeUp alternating triangle projection onto target normal planes (with SVD 1D line projection to unfold flipped faces) and sparse Cholesky solves $(\mathbf{A}^\top\mathbf{A} + w_c\mathbf{I})\mathbf{X} = \mathbf{A}^\top\mathbf{B} + w_c\mathbf{X}_0$ (`SimplicialLDLT`, $w_c = 10^{-3}|F|/|V|$); also supports Wang et al. `POISSON_UPDATE`.
- **Decimation & Resampling:**
  - `main_meshDecimate.cpp` uses OpenMesh's Garland-Heckbert `ModQuadricT`; LiDAR decimation (`ModQuadricMetricT.hpp`) uses **count-normalized QEM** $\text{err}(v_0 \to v_1) = \frac{\tilde{\mathbf{p}}_1^\top(\mathbf{Q}_{v_0}+\mathbf{Q}_{v_1})\tilde{\mathbf{p}}_1}{\text{count}(\mathbf{Q}_{v_0})+\text{count}(\mathbf{Q}_{v_1})}$ so `max_err` equals squared RMS geometric error in meters.
  - `main_meshResampling.cpp` runs Geogram isotropic Centroidal Voronoi Tessellation remeshing (`GEO::remesh_smooth`, `40` Lloyd iterations).
- **UV Unwrapping & Cascaded Multi-Band Laplacian Texturing ([`UVAtlas.cpp`](../reference/alicevision/src/aliceVision/mesh/UVAtlas.cpp#L35-L380), [`Texturing.cpp`](../reference/alicevision/src/aliceVision/mesh/Texturing.cpp#L287-L1300)):**
  - **Visibility transfer:** `PullPush` (1-NN KD-tree pull + `MeshFacetsAABB` push within mean edge length) or ray-traced `MeshItself`, with optional adaptive midpoint subdivision (`subdivisionTargetRatio = 0.8`).
  - **UV Methods:** Geogram `ABF++` / `SPECTRAL_LSCM` ($45^\circ$ chart cuts), or visibility-driven **`Basic` (`UVAtlas`)** which greedily merges adjacent triangles with non-empty camera intersection via Union-Find, projects each chart from its max-diagonal reference camera, and packs charts into UDIM atlases using a 2D BSP guillotine tree.
  - **Best-view scoring & Multi-Band Blending (`multiBandNbContrib = {1, 5, 10}`, `downscale = 4`):**
    - Scores visible views (angle $\le 90^\circ$) by $\text{score}(t, c) = A_{\text{proj}}(t, c)\cdot\text{verticesSupport}(t, c)$ (cutoff `< 0.1 * maxScore`).
    - Decomposes EV-compensated images into a $B$-level Laplacian pyramid $L_b = I_b - \operatorname{upsample}(I_{b+1})$ ($L_{B-1} = I_{B-1}$).
    - **Cascaded band accumulation:** Rank `0` (top 1 view) contributes to *all* bands $\{0,1,2\}$ (sharp high frequencies); ranks `1..5` contribute to $\{1,2\}$; ranks `6..15` contribute to band `2` (smooth global illumination):
      $$T(\mathbf{u}) = \sum_{b=0}^{B-1} \frac{\sum_{c \in \mathcal{C}_b} w_{t,c}\, L_b\!\big(\pi_c(\mathbf{X}(\mathbf{u})) / 4^b\big)}{\sum_{c \in \mathcal{C}_b} w_{t,c}}$$
    - Finished with two-pass Manhattan gutter dilation (`3 * padding` px) or OpenImageIO `fillholes_pushpull`.

---

## 9. Actionable Takeaways for PocketScan

Compared to COLMAP (GPU PatchMatch + Poisson/Delaunay) and OpenSfM (compact CPU PatchMatch + Ceres BA), AliceVision contributes several distinct, directly transferable mathematical ideas for PocketScan:

1. **Camera-Frame SE(3) Manifold & Local BA Graph Cutting (from [`pose.hpp`](../reference/alicevision/src/aliceVision/sfm/bundle/manifolds/pose.hpp#L31-L232) & [`LocalBundleAdjustmentGraph.cpp`](../reference/alicevision/src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp#L362-L603)):** Updating poses in the camera frame ($R' = \exp([\boldsymbol{\omega}]_\times)R$, $\mathbf{c}' = \mathbf{c} + R^\top\mathbf{v}$) decouples optical-axis depth drift from lateral error during LM damping; similarly, AliceVision's strict boundary-landmark exclusion (ignoring landmarks touching any `IGNORED` view) and rolling-window stability locking ($W=25, \sigma_{\text{norm}} \le 1\%$) provide clean patterns for `PoseGraphOptimizer`'s sliding-window / covisibility BA.
2. **A-Contrario NFA & Linear-Time Lower Bound (from [`ACRansac.hpp`](../reference/alicevision/src/aliceVision/robustEstimation/ACRansac.hpp#L83-L222)):** Parameter-free NFA scoring eliminates brittle fixed pixel/depth thresholds in `PoseGraphOptimizer`'s SIFT-RANSAC loop-closure and relative-pose verification, while the `frexp` 16-bin/octave lower-bound sort-skip keeps NFA evaluation $O(n)$ on mobile CPU.
3. **Color-Guided Depth Refinement & 2nd-Best Occlusion Fusion (from [`deviceDepthSimilarityMapKernels.cuh`](../reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceDepthSimilarityMapKernels.cuh#L531-L608) & [`Sgm.cpp`](../reference/alicevision/src/aliceVision/depthMap/Sgm.cpp#L214-L293)):** AliceVision's CIELAB-gradient-gated surface bend energy ($e = \max(180^\circ - \angle(p_L p_0 p_R), 180^\circ - \angle(p_U p_0 p_B))$ vs. $w_{\text{col}}(g_L)$) is a lightweight geometric regularizer that preserves sharp depth discontinuities along color edges while flattening noisy monocular depth interiors (`MetricDepthAligner`), and its 2nd-best order-statistic consistency criterion motivates robust multi-view rejection on specular surfaces (`piano`).
4. **Edge-Preserving Mesh Post-Processing (from [`MeshAnalyze.cpp`](../reference/alicevision/src/aliceVision/mesh/MeshAnalyze.cpp#L195-L232) & [`SDFilter.h`](../reference/alicevision/src/dependencies/MeshSDFilter/SDFilter.h#L606-L706)):** Replacing or augmenting Taubin smoothing in `TsdfVolumeManager` (`TsdfPostProcessConfig`) with **Kobbelt–Campagna normalized Bi-Laplacian** smoothing (zero-dependency, shrinkage-resistant) or **Static/Dynamic normal filtering + local-global vertex projection** (Eigen `SimplicialLDLT`, already in PocketScan) can sharpen planar/glossy edges while eliminating Marching Cubes staircase noise.
5. **Count-Normalized QEM & Multi-Band Texture Baking (from [`ModQuadricMetricT.hpp`](../reference/alicevision/src/aliceVision/mesh/ModQuadricMetricT.hpp#L107-L119) & [`Texturing.cpp`](../reference/alicevision/src/aliceVision/mesh/Texturing.cpp#L660-L865)):** Dividing the Garland-Heckbert quadric error by accumulated face count gives a scale-meaningful meter-squared RMS decimation budget for `TsdfVolumeManager`, and the cascaded Laplacian-pyramid multi-band blender is a clean blueprint if PocketScan adds UV-textured `.glb` export beyond vertex colors.

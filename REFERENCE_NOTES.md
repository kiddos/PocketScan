# PocketScan — Reference Library Notes (g2o, COLMAP & OpenSfM)

Consolidated architecture and integration notes for the reference repositories under `reference/`:
- **Part 1:** [g2o Architecture & Bundle Adjustment Notes](#part-1-g2o-architecture--bundle-adjustment-notes) (`reference/g2o`)
- **Part 2:** [COLMAP Architecture & Codebase Notes](#part-2-colmap-architecture--codebase-notes) (`reference/colmap`)
- **Part 3:** [OpenSfM Architecture & Codebase Notes](#part-3-opensfm-architecture--codebase-notes) (`reference/opensfm`)

---

## Part 1: g2o Architecture & Bundle Adjustment Notes

**Reference Repository:** [`reference/g2o`](file:///home/kiddos/projects/android/PocketScan/reference/g2o)  
**Target Integration:** [`app/src/main/cpp/src/pose_graph_optimizer.cpp`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/src/pose_graph_optimizer.cpp)

### 1.1 Overview & Licensing (Android NDK Relevance)

`g2o` (General Graph Optimization) is a C++ framework for solving sparse nonlinear least-squares problems on manifolds—specifically pose-graph SLAM, bundle adjustment (SBA), Sim(3) drift correction, and ICP alignment.

#### Licensing Split in [`CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/CMakeLists.txt)
- **BSD-2-Clause:** `g2o/core`, `g2o/stuff`, `g2o/autodiff`, `solvers/eigen`, `solvers/dense`, `solvers/pcg`, `solvers/structure_only`, `types/slam3d`, `types/sba`, `types/sim3`, `types/icp`.
- **LGPL:** `solvers/csparse` and `solvers/cholmod` (controlled by `G2O_USE_LGPL_LIBS`, `G2O_USE_CSPARSE`, `G2O_USE_CHOLMOD` in [`CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/CMakeLists.txt#L106-L146)).

For static linking into PocketScan's `libpocketscan.so` on Android NDK:
- Disable LGPL/SuiteSparse solvers (`G2O_USE_LGPL_LIBS=OFF`, `G2O_USE_CHOLMOD=OFF`, `G2O_USE_CSPARSE=OFF`).
- Use `LinearSolverEigen`, which relies solely on Eigen 3 (already fetched by [`app/src/main/cpp/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/CMakeLists.txt#L20-L28)).

### 1.2 Core Architecture & Extension Model

#### Graph Hierarchy
`HyperGraph` → `OptimizableGraph` → `SparseOptimizer`

#### Vertices (`BaseVertex<D, T>`)
- Parameterize an optimization variable of C++ type `T` with tangent-space dimension `D`.
- Key methods to implement:
  - `oplusImpl(const double* update)`: manifold retraction (e.g., $\mathbf{T} \leftarrow \exp(\xi^\wedge)\,\mathbf{T}$ or additive update).
  - `setToOriginImpl()`: reset estimate.
- Built-in controls:
  - `setFixed(true)`: anchors gauge freedom (e.g., keyframe #0).
  - `setMarginalized(true)`: marks landmark/point vertices for Schur complement elimination.
- **State Rollback Stack:** `push()`, `pop()`, and `discardTop()` allow Levenberg–Marquardt to trial-step and revert rejected updates without recomputing from scratch.

#### Edges (`BaseFixedSizedEdge<D, E, VertexTypes...>`)
- Represent an error term of dimension `D` with measurement type `E` and information matrix `_information` ($\Omega = \Sigma^{-1}$).
- Variants include `BaseUnaryEdge`, `BaseBinaryEdge`, `BaseMultiEdge`, and `BaseVariableSizedEdge`.
- Key methods:
  - `computeError()`: computes residual vector `_error`.
  - `linearizeOplus()` (optional): analytic Jacobians; falls back to numeric differentiation if omitted.
  - **Automatic Differentiation:** [`auto_differentiation.h`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/core/auto_differentiation.h) + [`jet.h`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/autodiff/jet.h) provide Ceres-derived dual-number autodiff (`EstimateAccessor` / `EstimateAccessorGet`) when implementing `operator()`.

### 1.3 Optimization Algorithms & Linear Solvers

#### Levenberg–Marquardt ([`optimization_algorithm_levenberg.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/core/optimization_algorithm_levenberg.cpp))
1. On iteration 0 (offline), builds the compressed column storage (CCS) sparsity structure once via `_solver.buildStructure()`.
2. Evaluates active residuals (`computeActiveErrors()`), robustified $\chi^2$ (`activeRobustChi2()`), and assembles the normal equations $H \Delta x = -b$ (`_solver.buildSystem()`).
3. Initializes damping $\lambda_0 = \tau \cdot \max_k H_{kk}$ ($\tau = 10^{-5}$, or user-supplied `initialLambda`).
4. **Trial Loop:**
   - Calls `_optimizer->push()`, augments diagonal (`_solver.setLambda(_currentLambda, true)`), solves for $\Delta x$, applies `_optimizer->update(_solver.x())`, restores diagonal, and recomputes $\chi^2_{\text{trial}}$.
   - Gain ratio: $\rho = (\chi^2_{\text{curr}} - \chi^2_{\text{trial}}) / (\text{computeScale}() + 10^{-3})$.
   - **Accepted ($\rho > 0$):** Nielsen damping update:
     $$\lambda \leftarrow \lambda \cdot \max\!\left(\frac{1}{3},\, \min\!\left(\frac{2}{3},\, 1 - (2\rho - 1)^3\right)\right), \quad \nu \leftarrow 2$$
     and calls `_optimizer->discardTop()`.
   - **Rejected:** $\lambda \leftarrow \lambda \cdot \nu$, $\nu \leftarrow 2\nu$, calls `_optimizer->pop()`, up to `maxTrialsAfterFailure` (default `10`).

Other available algorithms: `OptimizationAlgorithmGaussNewton` and `OptimizationAlgorithmDogleg`.

#### Block Solvers & Schur Complement ([`block_solver.h`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/core/block_solver.h))
- `BlockSolver<BlockSolverTraits<PoseDim, LandmarkDim>>` operates on block matrices:
  - Fixed-size traits (e.g., `BlockSolver_6_3` for 6-DOF poses + 3-DOF landmarks, `BlockSolver_7_3` for Sim(3) + landmarks) enable compile-time Eigen fixed-size block math.
  - `BlockSolverX` (`BlockSolverTraits<Eigen::Dynamic, Eigen::Dynamic>`) supports heterogeneous vertex dimensions (e.g., mixing 6-DOF poses, 2-DOF scale/shift vertices, or 8-DOF combined vertices).
- When `marginalized()` vertices are present, `BlockSolver` eliminates them via the **Schur complement** into a reduced camera-only system before invoking the linear solver.

#### Linear Solvers (`g2o/solvers/`)
- **`LinearSolverEigen`** ([`linear_solver_eigen.h`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/solvers/eigen/linear_solver_eigen.h)): Uses `Eigen::SimplicialLLT<SparseMatrix, Eigen::Upper>` with fill-reducing permutation ordering (`analyzePatternWithPermutation`). Zero external dependencies beyond Eigen; performance comparable to CSparse.
- **`LinearSolverDense`**: Dense Cholesky for small graphs.
- **`LinearSolverPCG`**: Preconditioned Conjugate Gradient for large/iterative solves.
- **`LinearSolverCSparse` / `LinearSolverCholmod`**: SuiteSparse-backed (LGPL).

### 1.4 Robust Kernels ([`robust_kernel_impl.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/core/robust_kernel_impl.cpp) & [`base_fixed_sized_edge.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/core/base_fixed_sized_edge.hpp))

- **Built-in Kernels:** `Huber`, `PseudoHuber`, `Cauchy`, `GemanMcClure`, `Welsch`, `Fair`, `Tukey`, `Saturated`, `DCS` (Dynamic Covariance Scaling — designed for rejecting false loop closures), plus `RobustKernelScaleDelta`.
- **Quadratic Form Application (`constructQuadraticForm()`):**
  Given squared Mahalanobis error $e^2 = r^T \Omega r$, `robustify(e^2, rho)` returns $\rho = [\rho(e^2),\; \rho'(e^2),\; \rho''(e^2)]$:
  - Weighted gradient: $-\rho'(e^2)\,\Omega\,r$
  - Robustified information matrix `robustInformation(rho)` incorporating $\rho'$ and $\rho''$ so Gauss-Newton / LM steps stay consistent with the robustified cost.

### 1.5 Built-In Types Relevant to PocketScan

| Module | Key Types | Purpose / Relevance |
| :--- | :--- | :--- |
| `types/sba` | `VertexSE3Expmap`, `EdgeSE3Expmap`, `EdgeProjectXYZ2UV`, `EdgeProjectPSI2UV` | 6-DOF Lie-algebra poses, monocular reprojection BA, and anchored inverse-depth BA (`examples/ba_anchored_inverse_depth`). |
| `types/sim3` | [`VertexSim3Expmap`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/types/sim3/types_seven_dof_expmap.h#L68-L110), `EdgeSim3` | 7-DOF pose + scale (with `_fix_scale` toggle) for resolving scale drift across keyframes. |
| `types/icp` | [`EdgeGICP`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/types/icp/types_icp.h#L57), `Edge_V_V_GICP` | Point-to-plane / generalized ICP residuals between 6-DOF pose vertices. See [`gicp_sba_demo.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/g2o/g2o/examples/icp/gicp_sba_demo.cpp) combining GICP + SBA with `BlockSolverX` + `LinearSolverEigen`. |
| `types/slam3d` | `VertexSE3`, `EdgeSE3`, `VertexPointXYZ` | Standard 3D pose-graph vertices and relative-pose constraints. |

### 1.6 Applying g2o to PocketScan's Bundle Adjustment

PocketScan integrates BSD-only static g2o targets (`core`, `stuff`, `solver_eigen`, `types_slam3d`, `types_sba`, `types_icp`, `types_sim3`) directly via [`app/src/main/cpp/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/CMakeLists.txt#L53-L88) with `BUILD_SHARED_LIBS=OFF`, `G2O_USE_LGPL_LIBS=OFF`, `G2O_USE_CHOLMOD=OFF`, `G2O_USE_CSPARSE=OFF`, `G2O_BUILD_APPS=OFF`, `G2O_BUILD_EXAMPLES=OFF`, `G2O_USE_OPENGL=OFF`, reusing PocketScan's Eigen 3.4:

- **Vertex Parameterization:** Separate `VertexSE3Expmap` (6-DOF) + `VertexScaleShift` (2-DOF) vertices (or combined 8-DOF keyframe vertex) solved via `BlockSolverX` + `LinearSolverEigen`.
- **Edges & Robust Kernels:**
  - **Sequential ARCore VIO odometry prior:** `EdgeSE3Expmap` between $k-1 \to k$.
  - **Metric depth anchor prior:** Unary edge on `(s_i, t_i)` from ARCore sparse/raw-depth correspondences to lock global metric scale.
  - **Multi-view depth / point-to-plane surface consistency:** Binary edge between covisible keyframes $(i, j)$ (using `EdgeGICP`-style surface residuals or inverse-depth reprojection) with `RobustKernelHuber` / `RobustKernelCauchy` (and `RobustKernelDCS` on loop closures).
  - **Optional 2D visual reprojection:** `EdgeProjectXYZ2UV` / `EdgeProjectPSI2UV` with `setMarginalized(true)` on 3D landmarks for Schur complement elimination.

---

## Part 2: COLMAP Architecture & Codebase Notes

**Reference Repository:** [`reference/colmap`](file:///home/kiddos/projects/android/PocketScan/reference/colmap) (`v4.3.0.dev0`, commit `d8ab7077`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/pose_graph_optimizer.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/reconstruction_pipeline.h), [`app/src/main/cpp/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/CMakeLists.txt)

### 2.1 Overview, Build System & Dependency Footprint

COLMAP is a C++17 Structure-from-Motion (SfM) and Multi-View Stereo (MVS) library, CLI (`colmap`), Qt GUI, and Python binding suite (`pycolmap`). This checkout (`4.3.0.dev0`) integrates **GLOMAP** (`GlobalMapper`), a multi-sensor **Rig/Frame** data model, **ONNX neural features/matchers** (ALIKED, LOMA, LightGlue, FlexGlue), **learned single-view calibration** (`AnyCalib`), **IMU preintegration**, and an experimental GPU **SymForce-Caspar** bundle adjustment backend.

#### Licensing & Dependencies ([`CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/CMakeLists.txt), [`cmake/FindDependencies.cmake`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/cmake/FindDependencies.cmake))
- **COLMAP core:** `BSD-3-Clause` (SPDX headers across `src/colmap/`).
- **Required external dependencies:** Eigen3, Ceres Solver, Boost, glog, SQLite3, OpenImageIO, CHOLMOD (SuiteSparse — LGPL/GPL depending on modules), Metis, PoseLib (fetched or system), FAISS (fetched or system), OpenMP.
- **Optional dependencies (feature-gated):** CUDA or HIP/ROCm (`CUDA_ENABLED` / `HIP_ENABLED`), ONNX Runtime (`ONNX_ENABLED`), Qt5/6 (`GUI_ENABLED`), OpenGL/GLEW (`OPENGL_ENABLED`), CGAL (`CGAL_ENABLED` — GPL/LGPL for Delaunay meshing), CURL/OpenSSL (`DOWNLOAD_ENABLED`), SymForce-Caspar (`CASPAR_ENABLED`).
- **Bundled in [`src/thirdparty/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/thirdparty/):** `VLFeat` (CPU SIFT), `SiftGPU`, `PoissonRecon`, `LSD`, `Symforce-Caspar`.

> **Android NDK Implication:** Unlike `g2o` (which builds cleanly as a BSD-only Eigen-backed static library in [`app/src/main/cpp/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/CMakeLists.txt#L53-L88)), COLMAP's core dependency tree (Ceres + CHOLMOD + Boost + OpenImageIO + FAISS + Metis) and CUDA/HIP-only PatchMatch MVS make direct static linking into `libpocketscan.so` impractical. Its highest value for PocketScan is as a **host-side reference/ground-truth tool** (`pycolmap` in `scripts/benchmark/sfm/`) and a **source of proven geometric/optimization algorithms to port selectively**.

### 2.2 Module Dependency Layers (Bottom → Top)

Configured in [`src/colmap/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/CMakeLists.txt):

| Layer / Module | Location | Responsibilities |
| :--- | :--- | :--- |
| `util/` | [`src/colmap/util/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/util/) | Thread pools, LRU cache, cooperative cancellation, PLY I/O, logging, `FlatHashMap`/`NodeHashMap` aliases, CUDA/HIP/ONNX/OpenGL wrappers. |
| `math/` | [`src/colmap/math/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/math/) | PRNG, polynomial root finders, graph cuts (Metis), union-find, spanning trees, connected components. |
| `geometry/` | [`src/colmap/geometry/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/) | `Rigid3d`, `Sim3d`, `PosePrior`, essential/homography decomposition, triangulation, GPS (WGS84 ↔ ENU/ECEF). |
| `sensor/` | [`src/colmap/sensor/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/) | 19 camera models + analytic Jacobians, `Rig`, `ImuCalibration`/`ImuMeasurement`, `Bitmap` (OpenImageIO + EXIF), camera sensor width DB. |
| `feature/` | [`src/colmap/feature/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/) | SIFT, ALIKED, LOMA extractors; brute-force/FAISS, LightGlue, FlexGlue matchers; `FeatureKeypoint` & descriptor types. |
| `optim/` | [`src/colmap/optim/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/optim/) | RANSAC, LO-RANSAC, SPRT, samplers (random, progressive, combination, two-group), LAD (ADMM), sparse Cholesky, `TinySolver`. |
| `scene/` | [`src/colmap/scene/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/) | `Reconstruction`, `Camera`, `Frame`, `Image`, `Point2D`/`Point3D`, `Track`, `CorrespondenceGraph`, `PoseGraph`, `Database` (SQLite), `DatabaseCache`. |
| `inertial/` | [`src/colmap/inertial/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/inertial/) | `ImuPreintegrator` (Midpoint & RK4), `PreintegratedImuData`, Ceres inertial cost functor. |
| `calibration/` | [`src/colmap/calibration/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/calibration/) | Learned single-view calibration (`AnyCalib` ONNX), dense ray fitting, multi-image median aggregation. |
| `estimators/` | [`src/colmap/estimators/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/) | Ceres & Caspar BA, pose/two-view/triangulation/alignment estimators, rotation averaging, global positioning, gravity refinement, BA covariance, PoseLib solvers. |
| `sfm/` | [`src/colmap/sfm/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/) | `IncrementalMapper`, `GlobalMapper`, `IncrementalTriangulator`, `ObservationManager`. |
| `retrieval/` | [`src/colmap/retrieval/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/retrieval/) | `VisualIndex` (vocabulary tree + Hamming embedding + inverted index), Vote-and-Verify spatial reranking. |
| `mvs/` | [`src/colmap/mvs/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/) | CUDA/HIP PatchMatch stereo, depth/normal maps, `StereoFusion`, Poisson/Delaunay/Advancing-Front meshing, simplification, texture mapping. |
| `image/` | [`src/colmap/image/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/image/) | Image undistortion, warping, pyramids, LSD line detection. |
| `controllers/` | [`src/colmap/controllers/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/) | `AutomaticReconstructionController`, `IncrementalPipeline`, `GlobalPipeline`, `HierarchicalPipeline`, pair generators, `OptionManager`. |
| `exe/` & `ui/` | [`src/colmap/exe/colmap.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/exe/colmap.cc) | Single CLI subcommand dispatcher (40+ commands) and Qt/OpenGL GUI; Python bindings in [`src/pycolmap/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/pycolmap/). |

### 2.3 Core Data Model & Coordinate Conventions

#### Transforms & Uncertainty ([`geometry/rigid3.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/rigid3.h))
- **Naming convention:** Transforms always read `target_from_source` (e.g., `cam_from_world`, `rig_from_world`, `sensor_from_rig`); points read `x_in_y` (e.g., `point3D_in_world`).
- **`Rigid3d` storage:** Contiguous `Eigen::Vector7d params` laid out as `[qx, qy, qz, qw, tx, ty, tz]` (matching Eigen's quaternion coefficient order), applying $x_b = R x_a + t$.
- **Lie-group covariance:** Follows the **left-perturbation convention** (unlike GTSAM's right convention), exposing `Adjoint()`, `AdjointInverse()`, `GetCovarianceForRigid3dInverse()`, and `GetCovarianceForComposedRigid3d()` directly on `Rigid3d`.
- **`Sim3d`:** 7-DoF similarity transform (`scale`, `rotation`, `translation`) used for scene normalization (`Reconstruction::Normalize`), sub-model merging, and alignment to metric `PosePrior` frames.

#### Multi-Sensor Hierarchy: `Rig` → `Frame` → `Image` → `Camera`
Modern COLMAP decouples camera exposures from poses via rigs and frames:
- **[`Rig`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/rig.h):** Collection of rigidly mounted sensors (cameras, IMUs) sharing one **reference sensor** (`ref_sensor_id_`, identity pose in rig frame to avoid a per-rig 6-DoF gauge freedom) plus `sensor_from_rig` transforms for non-reference sensors.
- **[`Frame`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/frame.h):** A posed instantiation of a `Rig`, holding `std::optional<Rigid3d> rig_from_world_` and a finalized `std::set<data_t>` of captured sensor measurements.
- **[`Image`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/image.h):** A single camera exposure linked to a `Camera` (intrinsics) and a `Frame` (pose). Its world pose is composed on demand: `CamFromWorld() = sensor_from_rig * rig_from_world` (or just `rig_from_world` if it is the reference sensor). Standard monocular datasets use trivial 1-sensor rigs/frames (`AddCameraWithTrivialRig`, `AddImageWithTrivialFrame`).
- **[`Reconstruction`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/reconstruction.h):** Stores `rigs_`, `cameras_`, `frames_`, `images_`, and `points3D_` in reference-stable `NodeHashMap`s so raw pointers (`CameraPtr()`, `FramePtr()`, `RigPtr()`) remain valid across insertions/erasures. Tracks `has_metric_scale_` in memory (set on metric prior alignment, cleared by non-unit `Transform`).

#### Camera Models ([`sensor/models.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models.h), [`sensor/models/base.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/base.h))
- **19 models** (`CameraModelId` 0–18): `SimplePinhole`, `Pinhole`, `SimpleRadial`, `Radial`, `OpenCV`, `OpenCVFisheye`, `FullOpenCV`, `FOV`, `SimpleRadialFisheye`, `RadialFisheye`, `ThinPrismFisheye`, `RadTanThinPrismFisheye`, `SimpleDivision`, `Division`, `SimpleFisheye`, `Fisheye`, `EUCM`, `Equirectangular`, `SkewedPinhole`.
- **Pixel convention:** Upper-left image corner is `(0, 0)`, upper-left pixel center is `(0.5, 0.5)`, lower-right pixel center is `(w - 0.5, h - 0.5)`.
- **Grouped parameters:** Stored consecutively as `[focal, principal_point, extra_distortion, metadata]` so BA can freeze individual groups via `SubsetManifold`. All models provide `ImgFromCam`, `CamFromImg`, `CamFromImgThreshold`, and analytic `ImgFromCamWithJac` ([`sensor/models/jacobian.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/jacobian.h)).

#### Persistence & In-Memory Graphs
- **SQLite [`Database`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/database_sqlite.cc#L2155-L2310):** 11 tables — `rigs`, `rig_sensors`, `cameras`, `frames`, `frame_data`, `images`, `pose_priors`, `keypoints`, `descriptors`, `matches`, `two_view_geometries`.
- **[`CorrespondenceGraph`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/correspondence_graph.h):** Loaded into `DatabaseCache` for fast feature-to-feature lookup (`FindCorrespondences`), transitive track traversal (`ExtractTransitiveCorrespondences`), and two-view geometry queries.
- **[`PoseGraph`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/pose_graph.h):** Relative-pose view graph used by `GlobalMapper`, storing per-edge `TwoViewGeometry`, inlier match counts, and optional relative rotation covariances.

### 2.4 Front-End: Features, Matching, Retrieval & Calibration

#### Feature Extraction & Matching ([`feature/extractor.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/extractor.h), [`feature/matcher.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/matcher.h))
- **Extractors (`FeatureExtractor::Create`):**
  - `SIFT`: VLFeat (CPU) or SiftGPU (OpenGL/CUDA).
  - `ALIKED` & `LOMA` (`LOMA`, `LOMA128`): ONNX Runtime neural local features.
- **Matchers (`FeatureMatcher::Create`):**
  - `SIFT_BRUTEFORCE` / FAISS ANN index (`feature/index.h`).
  - Learned ONNX matchers: `LightGlue` (for ALIKED/SIFT), `LOMA`, and `FlexGlue` (operates directly on image pixels + keypoints without descriptors: `UsesDescriptors() == false`).
  - Supports `MatchGuided()` (epipolar/homography-guided rematching) and `rig_verification` (multi-camera generalized relative pose verification).

#### Image Pair Generation & Retrieval ([`controllers/pairing.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/pairing.h), [`retrieval/visual_index.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/retrieval/visual_index.h))
- **Exhaustive:** Block-wise all-pairs matching (`block_size = 50`, bounded LRU cache `2 * block_size`).
- **Sequential:** Matches `overlap` adjacent frames + `quadratic_overlap` (exponentially spaced neighbors) + optional rig expansion + periodic **vocabulary-tree loop detection** (`loop_detection_period = 10`, configurable `loop_detection_min_index_distance`).
- **VocabTree (`retrieval::VisualIndex`):** Quantizes descriptors into visual words (default `256 * 256`) with Hamming embedding and optional Vote-and-Verify fast spatial reranking.
- **Spatial / Transitive / Imported:** KNN over GPS/prior positions (`ignore_z`, `max_distance`), transitive closure of verified pairs, or explicit pair list.

#### Geometric Verification & Minimal Solvers ([`estimators/two_view_geometry.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/two_view_geometry.h), [`estimators/solvers/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/solvers/))
- `EstimateTwoViewGeometry` classifies pairs into calibrated (`E`), uncalibrated (`F`), planar/panoramic (`H`), watermark, or multiple-model configurations:
  - Validates camera calibration by checking `E_inliers / F_inliers >= 0.95`.
  - Flags degenerate planar / pure-rotation pairs when `H_inliers / epipolar_inliers >= 0.8`.
  - Detects border watermarks (pure 2D translation in outer 10% border) and optional stationary vehicle/mount matches.
  - Supports **DEGENSAC** (robust to dominant planes) and **rank-2 nonlinear Sampson refinement** (enabled by default).
- Minimal solvers delegate heavily to **PoseLib** (P3P, 5-pt Essential, 7/8-pt Fundamental, shared/one-sided focal relative pose, generalized absolute/relative pose for rigs) wrapped inside `optim/loransac.h` + `optim/sprt.h`.
- Relative pose scoring uses **pixel-unit tangent Sampson error** via `CamRayWithJac` (`Camera::CamRayFromImgWithJac`) rather than unit-bearing angular error.

#### Learned Single-View Calibration ([`calibration/single_view_calibrator.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/calibration/single_view_calibrator.h))
- Runs `AnyCalib` (ONNX) per image to predict camera rays/intrinsics (replaces noisy EXIF priors before matching/SfM), fits the target COLMAP camera model (`ray_fitting.h`), validates round-trip projection + plausibility bounds, and aggregates shared-camera intrinsics via **coefficient-wise median** with fallback to the closest valid single-image calibration.

### 2.5 Structure-from-Motion Engines

COLMAP provides three high-level SfM pipelines selectable via [`AutomaticReconstructionController`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/automatic_reconstruction.h): `INCREMENTAL`, `GLOBAL`, and `HIERARCHICAL`.

#### A. Incremental SfM ([`sfm/incremental_mapper.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/incremental_mapper.h), [`controllers/incremental_pipeline.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/incremental_pipeline.h))
1. **Initialization (`FindInitialImagePair`):** Picks a well-connected pair passing `init_min_num_inliers = 100`, `init_max_forward_motion = 0.95`, and `init_min_tri_angle = 16°`.
2. **Next-Best-View (`FindNextImages`):** Default `MIN_UNCERTAINTY` scores candidates using [`ObservationManager`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/observation_manager.h)'s **6-level multi-resolution visibility pyramid** so images with spatially well-distributed 2D–3D observations register first.
3. **Registration:** P3P LO-RANSAC + nonlinear pose refinement (`EstimateAbsolutePose` / `RefineAbsolutePose`, optionally refining focal length/distortion and soft position prior). Falls back to **structure-less 2D–2D resectioning** (`RegisterNextStructureLessImage`) when 2D–3D registration fails.
4. **Triangulation (`IncrementalTriangulator`):** Transitive correspondence lookup → multi-view RANSAC triangulation (`EstimateTriangulation`) → track continuation, completion (`complete_max_transitivity = 5`), and track merging. Under-reconstructed pairs (`tri_ratio < 0.2`) trigger `Retriangulate()` to heal accumulated drift.
5. **Local & Global Refinement:**
   - **Local BA:** Optimizes the newly registered image + its `ba_local_num_images = 6` most covisible neighbors, interleaved with track merge/completion/outlier filtering (`IterativeLocalRefinement`).
   - **Global BA:** Triggered geometrically whenever registered frames or 3D points grow by `1.1×` (or every 500 frames / 250k points), with optional redundant-3D-point pruning (`ba_global_ignore_redundant_points3D`, keeping points that add coverage gain `>= 0.05` and solving remaining points afterward with poses fixed).
   - **Multi-model & Hierarchical:** Disconnected scenes spawn multiple sub-models (`ReconstructionManager`); [`HierarchicalPipeline`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/hierarchical_pipeline.h) partitions huge scenes via Metis graph cuts, maps clusters in parallel, and merges via Sim(3).

#### B. Global SfM — GLOMAP ([`sfm/global_mapper.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/global_mapper.h), [`sfm/global_mapper.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/global_mapper.cc))
Solves all cameras jointly in one shot instead of incrementally:
1. **Two-Pass Rotation Averaging ([`estimators/rotation_averaging.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/rotation_averaging.h)):**
   - **Backends:** `L1_IRLS` (ADMM L1 regression + IRLS with CHOLMOD; supports **gravity priors** with stratified 1-DoF yaw → 3-DoF solving) or `CERES` (nonlinear SO(3) optimization supporting `UNIFORM`, `INLIER_MATCH_COUNT`, or **covariance-whitened** edge weights from `two_view_rotation_covariance.cc`).
   - Pass 1 solves on all frames, prunes edges with rotation error `> 10°`, keeps the largest connected component; Pass 2 re-solves on the surviving subgraph.
2. **Track Establishment (`EstablishTracks`):** Union-Find over verified matches enforcing intra-image consistency (`<= 10 px`) and view-count bounds (`3..100` views), keeping longest tracks first if capped.
3. **Global Positioning ([`estimators/global_positioning.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/global_positioning.h)):** Jointly optimizes camera centers, 3D point positions, and per-observation depth scales with Huber loss (default `0.1 rad`, or whitened pixel stddev) using Ceres Schur ordering.
4. **Two-Stage Iterative BA + Retriangulation:** Runs `ba_num_iterations = 3` rounds; each round defaults to **Stage 1: fixed-rotation BA** (refining translations + points + intrinsics) followed by **Stage 2: full joint BA**, then filters outliers and runs `IterativeRetriangulateAndRefine()`.

### 2.6 Bundle Adjustment, Priors, Covariance & Inertial

#### Ceres Bundle Adjuster ([`estimators/bundle_adjustment_ceres.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/bundle_adjustment_ceres.h), [`bundle_adjustment_ceres.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/bundle_adjustment_ceres.cc))
- **Cost functors ([`cost_functions/reprojection_error.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/reprojection_error.h)):** Uses `AnalyticalReprojErrorCostFunction` (and constant-pose / rig variants) backed by per-model `ImgFromCamWithJac`, including seam wrapping for `Equirectangular` cameras.
- **Parameterization & Manifolds:** Unit-normalized quaternions use `ProductManifold(EigenQuaternionManifold, EuclideanManifold<3>)`; `constant_rig_from_world_rotation` freezes indices `{0,1,2,3}` via `SubsetManifold`. Non-reference rig extrinsics are automatically frozen if the rig's reference sensor is absent from the BA problem.
- **Auto Solver Selection (`CreateSolverOptions`):**
  - CPU: `DENSE_SCHUR` ($\le 50$ images) → `SPARSE_SCHUR` ($\le 1000$) → `ITERATIVE_SCHUR` + `SCHUR_JACOBI` ($> 1000$).
  - GPU (Ceres CUDA/cuDSS, activated when `num_images >= 50`): `DENSE_SCHUR` ($\le 200$) → `SPARSE_SCHUR` ($\le 4000$) → `ITERATIVE_SCHUR`, with automatic CPU fallback on CUDA/non-numeric failure.
  - CPU multithreading is disabled below `50,000` residuals to avoid thread overhead.
- **Gauge / Low-Parallax Regularization:** Caps `solver_options.max_trust_region_radius = 1e8` so LM always retains a minimum diagonal damping floor, preventing free-scale collapse in low-parallax scenes even when the gauge is unfixed.
- **Metric Pose Priors ([`cost_functions/pose_prior.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/pose_prior.h)):**
  - Converts WGS84 priors to local ENU, aligns via Sim(3) RANSAC (`AlignReconstructionToPosePriors`), and wraps BA construction + `Solve()` in **`Normalize(fixed_scale=true)` + `RestoreMetricGuard`** so residuals are evaluated near the origin (avoiding precision loss at large metric/UTM coordinates) while restoring metric coordinates on exit.
  - Whitens 3-DoF position priors via `CovarianceWeightedCostFunctor` with optional robust loss scaled at $\sqrt{\chi^2_{0.95, 3}} \approx 2.795$.

#### Caspar Experimental GPU BA ([`estimators/bundle_adjustment_caspar.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/bundle_adjustment_caspar.h))
- Code-generated GPU solver (`thirdparty/Symforce-Caspar`) supporting `float32` or `float64` (`CASPAR_USE_DOUBLE`), dispatching observations across `15` (`2^4 - 1`) `FactorVariant` specializations based on which subset of `(pose, focal/extra, principal_point, point3D)` is fixed, solved via GPU PCG-LM with minimum damping floor (`1e-6` f32 / `1e-8` f64).

#### Covariance Estimation ([`estimators/covariance.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/covariance.h))
- `EstimateBACovariance` exploits the Schur complement structure of a gauge-fixed Ceres BA problem (with damping `1e-8`) to compute per-point covariances, camera pose covariances (`GetCamCovFromWorld`), cross-covariances (`GetCamCrossCovFromWorld`), and left-SE(3) relative pose covariances (`GetCam2CovFromCam1`).

#### IMU Preintegration ([`inertial/preintegration.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/inertial/preintegration.h))
- Implements `ImuPreintegrator` with stateless `MIDPOINT` (fast, high-rate 200–1000 Hz) and `RK4` (default, closed-form rotation integrals + analytical bias Jacobians, better for `<200 Hz`) integrators.
- Uses left-multiply integration ($\Delta R = R_{j \leftarrow w} R_{w \leftarrow i}$) with right-perturbation bias Jacobians (`dR_dbg`, `dp_dbg`, `dv_dbg`, `dp_dba`, `dv_dba`), propagates a `15×15` covariance over `[R, p, v, bg, ba]`, and computes `sqrt_info` via eigendecomposition with optional `max_condition_number` clamping so ill-conditioned blocks cannot dominate optimization.

### 2.7 Multi-View Stereo & Meshing (`mvs/`)

1. **PatchMatch Stereo ([`mvs/patch_match.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match.h), [`patch_match_options.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match_options.h)):**
   - CUDA/HIP-only per-pixel depth + normal estimation via 4-sweep red-black/checkerboard coordinate descent (`num_iterations = 5`, `num_samples = 15`).
   - Combines **bilaterally weighted NCC** photometric consistency (`window_radius = 5`) with a **geometric consistency** forward-backward reprojection term (`geom_consistency_regularizer = 0.3`, `max_cost = 3.0 px`) and pixelwise view selection probabilities.
   - Filters pixels requiring `>= 2` geometrically & photometrically consistent source views (`filter_min_ncc = 0.1`, `filter_min_triangulation_angle = 3°`, `filter_geom_consistency_max_cost = 1.0 px`).
2. **Depth-Map Fusion ([`mvs/fusion.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/fusion.h)):**
   - `StereoFusion` traverses the multi-view consistency graph across overlapping images (default up to `50` neighbors, `max_traversal_depth = 100`), fusing pixels that agree within:
     - Reprojection error $\le 2.0\text{ px}$
     - Relative depth error $\le 1\%$ (`max_depth_error = 0.01`)
     - Normal angle $\le 10^\circ$
     - Support count `min_num_pixels = 5`
   - Outputs a fused PLY point cloud with normals/colors and a binary `.vis` per-point visibility list.
3. **Meshing & Texturing:**
   - **Poisson (`poisson_meshing.h`):** Screened Poisson surface reconstruction (bundled `PoissonRecon`) from oriented fused points.
   - **Delaunay (`delaunay_meshing.h`, CGAL):** Visibility-guided 3D Delaunay graph-cut (uses `.vis` free-space rays to carve empty space and close surfaces).
   - **Advancing Front (`advancing_front_meshing.h`):** Direct surface meshing, plus `mesh_simplification.h` and `texture_mapping.cc`.

### 2.8 Actionable Takeaways for PocketScan

Since PocketScan runs on Android NDK (C++20, Eigen 3.4, Open3D mobile TSDF, LiteRT monocular depth, ARCore VIO, and BSD-only `g2o`), COLMAP fits into PocketScan in **two high-leverage ways**:

1. **Host-Side Evaluation & Ground-Truth Pipeline:** Run `pycolmap` offline on captured scenes in `data/` (implemented in `scripts/benchmark/sfm/`) to produce high-precision camera poses and sparse/dense reference geometry for benchmarking `PoseGraphOptimizer` and `ReconstructionPipeline`.
2. **Algorithms & Numerical Patterns Worth Porting:**
   - **Multi-View Depth Consistency Pre-Filtering (from [`mvs/fusion.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/fusion.h#L31-L48)):** Cross-view reprojection, relative depth agreement, and surface normal checks before TSDF integration in `TsdfVolumeManager`.
   - **Numerical Stability & Two-Stage BA (from [`bundle_adjustment_ceres.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/bundle_adjustment_ceres.cc#L72-L78) & [`global_mapper.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/global_mapper.h#L92-L103)):** Scene centering (`Normalize(fixed_scale=true)` + RAII restore), LM minimum damping floor, two-stage optimization (fixed rotations first, then full joint BA), and chi-square robust prior scaling ($\sqrt{\chi^2_{0.95, 3}} = 2.795$).
   - **Keyframe Selection via Spatial Visibility Distribution (from [`observation_manager.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/observation_manager.h#L25-L26)):** Lightweight 2D visibility pyramid so sparse anchors and ICP correspondences cover the image uniformly.
   - **Loop Closure Verification & Relative-Pose Residuals (from [`two_view_geometry.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/two_view_geometry.h#L33-L40) & [`pose_prior.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/pose_prior.h#L101-L144)):** `H`-vs-`E` degeneracy check (`max_H_inlier_ratio`) to reject pure-rotation/planar false positives, plus left-SE(3) relative pose residuals and condition-number clamping.

---

## Part 3: OpenSfM Architecture & Codebase Notes

**Reference Repository:** [`reference/opensfm`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm) (`v0.5.2`, commit `e1e28803`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/pose_graph_optimizer.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/tsdf_volume_manager.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/tsdf_volume_manager.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/reconstruction_pipeline.h)

### 3.1 Overview, Licensing & Dependency Footprint

OpenSfM (originally by Mapillary; note [`README.md`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/README.md#L1) marks `mapillary/OpenSfM` archived in favor of `OpenSfM/OpenSfM`) is a hybrid **Python + C++17** Structure-from-Motion and CPU Multi-View Stereo pipeline designed for street-level, drone, multi-camera rig, and 360° panoramic captures with strong GPS/EXIF/GCP integration.

#### Build System, Licensing & Dependencies ([`pyproject.toml`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/pyproject.toml), [`opensfm/src/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/CMakeLists.txt))
- **License:** BSD-2-Clause ([`LICENSE`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/LICENSE)).
- **Packaging:** `scikit-build-core` builds 9 C++17 `pybind11` extension modules (`pyfoundation`, `pygeo`, `pygeometry`, `pymap`, `pyfeatures`, `pyrobust`, `pybundle`, `pysfm`, `pydense`) imported by the Python `opensfm` package.
- **External C++ dependencies:** `Eigen3`, `Ceres Solver`, `OpenCV` (scoped explicitly to `core`, `imgproc`, `calib3d`, optional `imgcodecs`), `glog`, `gflags`, `LAPACK`, `SuiteSparse`, `OpenMP`.
- **Bundled in [`opensfm/src/third_party/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/third_party/):** `pybind11`, `VLFeat` (CPU HAHOG/SIFT & KD-forest), `AKAZE`, `openmvs/Interface.h`, `gtest`.
- **Python runtime dependencies:** `numpy`, `scipy`, `opencv-python`, `networkx`, `pyproj`, `exifread`, `Pillow`, `pyyaml`, `joblib`, `matplotlib`, `flask` (for the JS viewer in [`viewer/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/viewer/)).

> **Android NDK Implication:** Like COLMAP, OpenSfM's `bundle/` module depends on Ceres + SuiteSparse (so it is not a drop-in static replacement for BSD-only `g2o`). However, its `geometry/`, `robust/`, and `dense/` C++ modules are unusually compact, **CPU-only** (no CUDA/HIP, no Boost, no FAISS, no PoseLib), and rely only on Eigen (or OpenCV for `dense/`), making individual algorithms straightforward to port directly into PocketScan's C++20 NDK pipeline.

### 3.2 Architecture: C++17 Core vs. Python Orchestration

OpenSfM splits high-level pipeline control flow in Python (`opensfm/commands/` → `opensfm/actions/` → domain modules) from compute-heavy math, data structures, BA, and PatchMatch in 9 C++17 submodules under [`opensfm/src/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/CMakeLists.txt#L155-L164):

| C++ Module | Location | Responsibilities |
| :--- | :--- | :--- |
| `foundation/` | [`opensfm/src/foundation/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/foundation/) | Eigen typedefs (`Vec3d`, `Mat34d`, aligned containers), `OptionalValue`, `UnionFind`, quartic/Newton-Raphson solvers, pybind NumPy glue. |
| `geo/` | [`opensfm/src/geo/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geo/) | WGS84 LLA ↔ ECEF ↔ local topocentric ENU (`TopocentricConverter`), GPS distance. |
| `geometry/` | [`opensfm/src/geometry/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/) | `Pose`, `Similarity`, 10 `Camera` projection models + composed analytic Jacobians, 5-pt Essential, algebraic P3P, midpoint/DLT triangulation, landmark inverse-covariance. |
| `map/` | [`opensfm/src/map/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/map/) | `Map`, `Shot`, `Landmark`, `Observation` (with optional `Depth` prior & semantics), `RigCamera`, `RigInstance`, `TracksManager`, `GroundControlPoint`. |
| `features/` | [`opensfm/src/features/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/features/) | VLFeat-backed `HAHOG` extractor, `AKAZE` wrapper, BoW word-based matching (`match_using_words`), VLAD descriptor & distance computation. |
| `robust/` | [`opensfm/src/robust/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/robust/) | Templated LO-RANSAC (`Estimate`) with `RANSAC`, `MSAC`, and `LMedS` scorers for Essential, Relative Pose, Relative Rotation, P3P, Known-Rotation PnP, Sim(3), and Line models. |
| `bundle/` | [`opensfm/src/bundle/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/bundle/) | Ceres `BundleAdjuster` (2D/3D reprojection, `RelativeDepthError`, GPS/GCP/rig/motion/heatmap/angle priors, gauge fix, covariance) + `ReconstructionAlignment` (Sim(3) submodel merger). |
| `sfm/` | [`opensfm/src/sfm/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/sfm/) | `BAHelpers` (`Bundle`, `BundleLocal`, `BundleShotPoses`, `ShotNeighborhood`), `EstimateMountPitches`, `RealignMaps`, `FilterBadlyConditionedPoints`, `RemoveIsolatedPoints`. |
| `dense/` | [`opensfm/src/dense/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/dense/) | Pure-CPU `DepthmapEstimator` (PatchMatch / PatchMatchSample / BruteForce), `DepthmapCleaner` (multi-view consistency), `DepthmapPruner` (area-weighted merging), OpenMVS exporter. |

**Python Pipeline Entry Points ([`opensfm/commands/__init__.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/commands/__init__.py#L32-L56)):**  
Standard pipeline order: `extract_metadata` → `detect_features` → `match_features` → (`create_rig`) → `create_tracks` → `reconstruct` (or `reconstruct_from_prior` / `extend_reconstruction`) → `bundle` → `mesh` → `undistort` → `compute_depthmaps` → `export_{ply,openmvs,colmap,bundler,pmvs,visualsfm,geocoords,report}`. Large scenes add `create_submodels` and `align_submodels`. All hyperparameters live in the typed [`OpenSfMConfig`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/config.py#L10-L415) dataclass (`config.yaml` overrides).

### 3.3 Core Data Model, Coordinate Conventions & Camera Abstraction

#### Poses & Coordinates ([`geometry/pose.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/pose.h), [`geometry/camera.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/camera.h))
- **`geometry::Pose`:** Stores both `world_to_cam_` ($[R, t]$) and `cam_to_world_` ($[R^T, -R^T t]$) along with minimal angle-axis vectors (`r_min_world_to_cam_`, `r_min_cam_to_world_`). Composition obeys `pose1.Compose(pose2.Inverse()) == pose1.RelativeTo(pose2)`.
- **Normalized Image Coordinates ([`camera.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/camera.h#L89-L95)):** Unlike COLMAP's pixel-space `(0, 0)` upper-left convention, OpenSfM normalizes all 2D feature points, focal lengths, and reprojection thresholds around the image center scaled by the longest dimension:
  $$\text{pt}' = \frac{\text{pt} - [(w - 1)/2,\; (h - 1)/2]}{\max(w, h)}$$
  This makes default thresholds (e.g., `reprojection_error_sd = 0.004`, `triangulation_threshold = 0.006`) resolution-independent across heterogeneous cameras.
- **Composable Camera Models ([`camera_instances.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/camera_instances.h#L132-L193)):** All **10** camera models (`Perspective`, `Brown`, `Radial`, `SimpleRadial`, `Fisheye`, `FisheyeOpenCV`, `Fisheye62`, `Fisheye624`, `Dual`, `Spherical`) are built via a compile-time `ProjectGeneric<PROJ, DISTO, AFF>` functor pipeline (`Forward`, `Backward` bearing rays, and chain-rule `ForwardDerivatives` composed with `PoseFunctor` for rig/shot analytic Jacobians).

#### Scene Graph, Rigs & Observations ([`map/map.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/map/map.h), [`map/shot.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/map/shot.h), [`map/observation.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/map/observation.h))
- **`Map`:** Owns `cameras_`, per-camera GPS `bias_` (`geometry::Similarity`), `shots_`, `pano_shots_`, `landmarks_`, `rig_cameras_`, `rig_instances_`, and a `TopocentricConverter`.
- **Rig Hierarchy:** Every `Shot` belongs to a `RigInstance` (world pose) and a `RigCamera` (extrinsic pose in rig frame); single-camera shots use trivial 1-shot rig instances (`own_rig_instance_`).
- **`ShotMeasurements` ([`shot.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/map/shot.h#L26-L47)):** Carries optional `capture_time_`, `gps_position_`, `gps_accuracy_`, `compass_angle_`, `gravity_down_`, `opk_angles_` (aerial omega-phi-kappa), `orientation_`, and `sequence_key_`.
- **`Observation` ([`observation.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/map/observation.h#L10-L52)):** Stores normalized 2D `point`, `scale`, RGB `color`, `feature_id`, optional semantic `segmentation_id`/`instance_id`, and an optional **`std::optional<map::Depth> depth_prior`** (`value`, `is_radial`, `std_deviation`).
- **`TracksManager` ([`tracks_manager.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/map/tracks_manager.h)):** Bipartite `tracks_per_shot_` / `shots_per_track_` adjacency index supporting fast pairwise connectivity queries and sub-track slicing.

### 3.4 Front-End: Features, Retrieval, Matching & Minimal Solvers

- **Feature Extraction ([`opensfm/features.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/features.py), [`features/hahog.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/features/hahog.h)):**
  - Supports `HAHOG` (default — VLFeat Hessian-Affine detector + HOG descriptor, square-root + `uint8` normalized), `SIFT`, `SURF`, `AKAZE`, and `ORB`.
  - Auto-lowers peak/Hessian thresholds if fewer than `feature_min_frames` (`4000`, `16000` for panoramas) are found; supports optional adaptive non-maximal suppression, semantic label baking, and memory-capped extraction with dedicated reader threads (`features_dedicated_readers`, `features_queue_size`).
- **Pair Selection ([`opensfm/pairs_selection.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/pairs_selection.py)):**
  - Combines GPS `cKDTree` (`matching_gps_distance = 150 m`, altitude ignored; when aerial OPK angles exist, regresses an optimal ground-plane altitude via 2nd-degree polynomial fit to intersect viewing rays before KNN), 2D GPS Delaunay graph (`matching_graph_rounds`), capture-time / filename-order neighbors, BoW (`bow_hahog_root_uchar_10000.npz`), and C++ VLAD (`bow_hahog_root_uchar_64.npz`, [`features/matching.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/features/matching.h#L16-L20)) with optional GPS preemption.
- **Matching ([`opensfm/matching.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/matching.py)):**
  - `FLANN` (`KMEANS`/`KDTREE`, deterministic `flann_seed`), `BRUTEFORCE`, or `WORDS` (C++ BoW inverted matching via `match_using_words`), with symmetric Lowe's ratio test (`0.8`), optional static-match/semantic filtering, and guided epipolar matching.
- **Self-Contained Minimal Solvers & LO-RANSAC ([`geometry/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/), [`robust/`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/robust/)):**
  - **5-pt Essential ([`essential.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/essential.h)):** Stewenius action-matrix solver (derived from `libmv`) + 4-way cheirality decomposition (`RelativePoseFromEssential`) + Ceres `TinySolver` nonlinear bearing refinement ([`relative_pose.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/relative_pose.h)).
  - **Algebraic P3P ([`absolute_pose.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/absolute_pose.h)):** Ke & Roumeliotis quartic P3P with Newton-Raphson root refinement (`foundation::RefineQuarticRoots`).
  - **Triangulation ([`triangulation.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/triangulation.h)):** Closed-form multi-view ray-midpoint solver (`TriangulateBearingsMidpointSolve`, Ramalingam–Lodha–Sturm 2006), DLT (`TriangulateBearingsDLT`), and iterative nonlinear `PointRefinement` (default `10` iters).
  - **Templated LO-RANSAC ([`robust_estimator.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/robust/robust_estimator.h), [`scorer.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/robust/scorer.h)):** Supports `RANSAC`, `MSAC`, and `LMedS` (`1.4826 * MAD`) with inner Matas-style local optimization (`lo_sample_size = min(12, inliers/2)`, `10` iterations) and adaptive stopping.

### 3.5 Structure-from-Motion, Geo-Alignment & Large-Scale Submodels

#### A. Incremental SfM ([`opensfm/reconstruction.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/reconstruction.py))
1. **Pairwise Reconstructability (`compute_image_pairs`):** Runs rotation-only RANSAC on matched pairs; requires non-rotation outlier ratio `>= 0.3` (ranks by outlier count) so pure-rotation pairs are never chosen to bootstrap.
2. **Bootstrap (`two_view_reconstruction_general`):** Competes 5-pt Essential (plus optional **Necker reversal check** comparing normal vs. transposed relative motion for long-focal aerial imagery) against plane-based homography decomposition (`cv2.findHomography` + `motion_from_plane_homography`), picking the hypothesis with more triangulated inliers.
3. **Growing Loop (`grow_reconstruction`):**
   - Selects next candidate by reconstructed track count → `resect` (P3P LO-RANSAC on unit bearings, `resection_threshold = 0.004 rad`, `min_inliers = 10`) → `bundle_shot_poses` (refines newly added rig instance poses with points fixed).
   - Triangulates newly visible tracks (`FULL` multi-view midpoint or `ROBUST` 2-view RANSAC + refinement).
   - **Refinement schedule:**
     - **Local BA (`BundleLocal`):** After each shot when `local_bundle_radius > 0` (`radius = 3`, `min_common_points = 20`, `max_shots = 30`). Performs BFS over covisible shots (`ShotNeighborhood` in [`ba_helpers.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/sfm/src/ba_helpers.cc#L60-L82)): interior rig instances are optimized while 1-hop boundary rig instances are held **fixed** as anchors.
     - **Global BA & Retriangulation:** Triggered geometrically when landmark count grows by `1.2×` (`retriangulation_ratio`, `bundle_new_points_ratio`): runs `align_reconstruction` → global `bundle` → full `retriangulate` → global `bundle` → `remove_outliers`.
   - **Outlier & Point-Cloud Filtering:** `remove_outliers` supports `FIXED` (`0.006`) or `AUTO` (`3.0 * ||median + 1.486 * MAD||`). Optional `filter_final_point_cloud` calls [`FilterBadlyConditionedPoints`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/sfm/src/map_helpers.cc#L159-L191) (computes 3×3 landmark inverse covariance, prunes condition number `> mean + 1.0 * sigma` or narrow ray angles) and [`RemoveIsolatedPoints`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/sfm/src/map_helpers.cc#L193-L258) (VLFeat 3D KD-forest kNN mean distance `> mean + 1.25 * sigma`).

#### B. Triangulation-Only & Prior SfM
- **`triangulation_reconstruction` ([`reconstruction.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/reconstruction.py#L1570-L1635)):** When EXIF/GPS/OPK pose priors are already accurate, skips incremental resection and runs 3 outer rounds of `ROBUST` retriangulation interleaved with 5 inner rounds of short (10-iter) global BA + outlier removal.
- **`reconstruct_from_prior`:** Copies known camera poses from a prior reconstruction and triangulates tracks directly.

#### C. Geo-Alignment & Mount Pitch Compensation ([`opensfm/align.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/align.py), [`sfm/src/mount_pitch.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/sfm/src/mount_pitch.cc))
- **`detect_alignment_constraints`:** Checks eigenvalues of centered GPS/GCP positions; if points are collinear (`evals[2] / evals[1] > 5e3` or `< 3` points), automatically switches from `naive` 3D–3D Sim(3) alignment to `orientation_prior` (`horizontal`, `vertical`, or `no_roll`) to avoid unobservable roll around the trajectory axis.
- **Mount Pitch Compensation (`EstimateMountPitches`):** Groups shots by `(sequence_key, camera_id)` sorted by capture time, projects travel vectors (`pos[i+1] - pos[i-1]`) into camera space (skipping stops and side-looking views with `cos < 0.5`), and takes the median nose-up pitch (guarded by MAD `<= 3°` and `|pitch| <= 30°`) to adjust the horizontal up-vector prior. Because it only uses camera-frame ratios, it is invariant to the reconstruction's similarity frame.

#### D. Large-Scale Submodels ([`opensfm/large/tools.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/large/tools.py), [`bundle/reconstruction_alignment.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/bundle/reconstruction_alignment.h))
- Partitions GPS positions via `cv2.kmeans` (`submodel_size = 80`) and expands each cluster by `submodel_overlap = 30 m` via `cKDTree`.
- After reconstructing submodels independently, `ReconstructionAlignment` jointly solves per-submodel 7-DoF Sim(3) transforms in Ceres using either **soft** covariance-weighted relative-motion constraints (`add_camera_constraints_soft`) or **hard** fixed-internal-pose common-camera / common-point + GPS constraints (`add_camera_constraints_hard`).

### 3.6 Ceres Bundle Adjustment ([`bundle/src/bundle_adjuster.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/bundle/src/bundle_adjuster.cc), [`sfm/src/ba_helpers.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/sfm/src/ba_helpers.cc))

- **Parameterization ([`bundle/data/pose.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/bundle/data/pose.h)):** 6-DoF `[rx, ry, rz, tx, ty, tz]` using `CAM_TO_WORLD` (`x_cam = R^T (x_world - C)`) by default, explicitly composing `RigInstance` + `RigCamera` poses (skipping identity fixed rig cameras via `IsRigCameraUseful`). Optional per-camera `Similarity` GPS bias (`bundle_compensate_gps_bias`) and per-scale-group adaptive position std-dev (`StdDeviationConstraint`).
- **Analytic vs. AutoDiff Residuals:**
  - `ReprojectionError2DAnalytic<C>` (perspective/fisheye) and `ReprojectionError3DAnalytic` (spherical unit-bearing 3D residual) are enabled by default (`bundle_analytic_derivatives = true`), powered by the composed template derivatives in `geometry/camera_instances.h`.
  - Default loss in config is `SoftLOneLoss(1.0)` (supports `TrivialLoss`, `HuberLoss`, `SoftLOneLoss`, `CauchyLoss`, `ArctanLoss`).
- **First-Class Depth Prior Residual ([`bundle/error/relative_depth_error.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/bundle/error/relative_depth_error.h)):**
  - When an `Observation` carries `depth_prior`, `AddRelativeDepthError` automatically attaches a 1D Ceres residual alongside its 2D reprojection block under the same robust loss:
    $$r_{\text{depth}} = \frac{1}{\sigma_d}\left(d_{\text{cam}}(\mathbf{X}) - d_{\text{obs}}\right)$$
    supporting both camera-frame Z-depth (`point_in_camera[2]`) and radial depth (`point_in_camera.norm()`).
- **Rich External & Motion Priors (`bundle/error/`):**
  - Averaged rig-instance GPS priors, GCPs weighted dynamically by `gcp_global_weight * dominant_terms / gcp_terms`, absolute up-vector / pan / tilt / roll, 2D bicubic-interpolated position heatmaps (`ceres::BiCubicInterpolator`), constant-velocity `LinearMotionError` triples (`shot0, shot1, shot2`), `CommonPositionError` (`TukeyLoss`), Sim(3) `RelativeMotionError`, `RelativeRotationError`, and 2-shot gauge fixing (`SetGaugeFixShots` locks shot 1's pose + distance to shot 2).
- **Linear Solvers & Covariance:**
  - `BundleLocal`: `DENSE_SCHUR`, `10` iterations, cameras & rig extrinsics fixed.
  - `Bundle` (global): `SPARSE_SCHUR`, `100` iterations, optional camera & rig optimization.
  - `BundleShotPoses`: `DENSE_QR` (or `SPARSE_NORMAL_CHOLESKY` for large shot counts), `10` iterations, points fixed.
  - Optional Ceres `Covariance` (`SPARSE_QR`) computes 6×6 per-rig-instance pose covariances with finite-check fallback to `diag(1e-5, 1e-2)`.

### 3.7 CPU Dense MVS & Lightweight Meshing

#### 1. Undistortion ([`opensfm/undistort.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/undistort.py))
- Rectifies perspective/Brown/fisheye shots into distortion-free pinhole views and splits 360° spherical panoramas into perspective cubemap subshots (`perspective_views_of_a_panorama`) at `depthmap_resolution` (`640`), throttling worker count to 90% of available RAM.

#### 2. Three-Stage Pure-CPU Depth Pipeline ([`opensfm/dense.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/dense.py), [`dense/src/depthmap.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/dense/src/depthmap.cc))
Unlike COLMAP's CUDA/HIP-only PatchMatch, OpenSfM implements a self-contained ~620-line CPU pipeline:
1. **`DepthmapEstimator` (`PATCH_MATCH_SAMPLE` default):**
   - Masks out pixels with patch variance `< min_patch_sd^2` (`1.0^2`).
   - Initializes each pixel with log-uniform random depth + random surface normal (`plane` vector $v = -n / (n \cdot X)$) and a sampled neighbor view.
   - Runs `3` alternating forward/backward sweeps (`7×7` patch): propagates planes from 2 causal neighbors, then tests `6` random depth/normal perturbations with geometrically decaying step sizes (`depth_range *= 0.3`, `normal_range *= 0.8`), plus 1 random neighbor view swap.
   - **Fast Patch Scoring (`ComputePlaneImageScore`):** Evaluates a pre-baked plane-induced homography $H = K_2 (Q_2 + a_2 v^T) K_1^{-1}$ at the patch center and approximates warp coordinates across the `7×7` patch via **first-order Taylor linearization** (`dfdx`, `dfdy`), scored with **bilaterally weighted NCC** (`dcolor_sigma = 50`, `dx_sigma = 5`).
   - **Post-Processing (`PostProcess`):** Runs a `5×5` median filter and zeroes any pixel with relative deviation `|d - m| / d > 0.05` (or correlation score `<= 0.1`).
2. **`DepthmapCleaner`:** Reprojects each pixel into neighboring depthmaps (bilinearly interpolated) and keeps only depths agreeing within `same_depth_threshold = 1%` across at least `min_consistent_views = 3` views.
3. **`DepthmapPruner`:** Merges cleaned depthmaps into an oriented, colored, labeled point cloud (`merged.ply`) without voxelizing: drops a pixel whenever a consistent neighbor observes the same surface with a **larger projected pixel area** (better viewing angle & closer distance):
   $$\text{quality} = \frac{-n_z}{d} f_x$$

#### 3. Lightweight Meshing ([`opensfm/mesh.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/mesh.py))
- Builds per-shot coarse sparse meshes via 2D `scipy.spatial.Delaunay` (perspective) or 3D unit-bearing `ConvexHull` (fisheye/spherical) for viewer transitions; full dense surface reconstruction is delegated to OpenMVS (`export_openmvs` / `third_party/openmvs/Interface.h`).

### 3.8 Actionable Takeaways for PocketScan

Compared to COLMAP (heavier, GPU-focused MVS, GLOMAP global SfM), OpenSfM's compact CPU-first C++17 codebase contributes several directly portable ideas for PocketScan:

1. **Joint Reprojection + Depth-Prior Factor (from [`relative_depth_error.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/bundle/error/relative_depth_error.h#L11-L45)):** Pairing 2D visual reprojection residuals with a 1D camera-frame Z-depth (or radial depth) residual under a shared robust loss provides a clean blueprint if `PoseGraphOptimizer` fuses sparse 2D tracks and aligned monocular depth priors inside `g2o`.
2. **Foreshortening-Aware View Quality Weighting (from [`depthmap.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/dense/src/depthmap.cc#L576-L606)):** `DepthmapPruner`'s pixel-area score $(-n_z / d) f_x$ concisely penalizes oblique/grazing and distant observations. Incorporating an angle-and-distance weight (or pruning grazing depth pixels superseded by a closer fronto-parallel keyframe) can reduce double walls and edge smearing in `TsdfVolumeManager` on slanted surfaces like `piano`.
3. **Lightweight CPU Depth Filtering & Local PatchMatch (from [`depthmap.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/dense/src/depthmap.cc#L426-L543)):** The 5×5 median relative-deviation spike filter (`|d - m| / d > 0.05`) and bilinearly interpolated `DepthmapCleaner` complement `MetricDepthAligner`'s Sobel/bilateral filtering; moreover, `DepthmapEstimator`'s linearized-homography bilateral NCC (~200 LOC) is small enough to run on-device CPU if PocketScan ever needs photometric depth verification on uncertain regions.
4. **Zero-Dependency Eigen Minimal Solvers & Point Conditioning (from [`triangulation.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/triangulation.h#L59-L82), [`absolute_pose.h`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/geometry/absolute_pose.h#L16-L120), [`map_helpers.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/sfm/src/map_helpers.cc#L80-L191)):** Closed-form multi-view midpoint triangulation, algebraic P3P, Stewenius 5-pt Essential, and 3×3 landmark inverse-covariance condition-number pruning are pure Eigen C++17 (BSD-2-Clause) and directly portable to Android NDK without Ceres or PoseLib.
5. **Covisibility Local BA & Adaptive Outlier Thresholding (from [`ba_helpers.cc`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/src/sfm/src/ba_helpers.cc#L60-L82) & [`reconstruction.py`](file:///home/kiddos/projects/android/PocketScan/reference/opensfm/opensfm/reconstruction.py#L1200-L1222)):** BFS covisibility neighborhoods with fixed 1-hop boundary anchors (rather than strictly temporal sliding windows) and MAD-based `AUTO` outlier thresholding (`median + 1.486 * MAD`) are clean patterns for stabilizing `PoseGraphOptimizer` during revisit loops (`table_scene`, `piano`).

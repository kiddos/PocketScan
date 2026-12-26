# PocketScan — Reference Library Notes (g2o, COLMAP, OpenSfM & AliceVision)

Consolidated architecture, algorithm, and mathematical notes for the reference repositories under `reference/`:
- **Part 1:** [g2o Architecture & Bundle Adjustment Notes](#part-1-g2o-architecture--bundle-adjustment-notes) (`reference/g2o`)
- **Part 2:** [COLMAP Architecture & 3D Reconstruction Pipeline Notes](#part-2-colmap-architecture--3d-reconstruction-pipeline-notes) (`reference/colmap`)
- **Part 3:** [OpenSfM Architecture & Codebase Notes](#part-3-opensfm-architecture--codebase-notes) (`reference/opensfm`)
- **Part 4:** [AliceVision Architecture & 3D Reconstruction Pipeline Notes](#part-4-alicevision-architecture--3d-reconstruction-pipeline-notes) (`reference/alicevision`)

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

## Part 2: COLMAP Architecture & 3D Reconstruction Pipeline Notes

**Reference Repository:** [`reference/colmap`](file:///home/kiddos/projects/android/PocketScan/reference/colmap) (`v4.3.0.dev0`, commit `d8ab7077`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/pose_graph_optimizer.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/tsdf_volume_manager.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/tsdf_volume_manager.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/reconstruction_pipeline.h), [`app/src/main/cpp/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/CMakeLists.txt)

### 2.1 Overview, Licensing, Dependencies & Pipeline Orchestration

COLMAP is a C++17 Structure-from-Motion (SfM) and Multi-View Stereo (MVS) library, single-binary CLI (`colmap`), Qt GUI, and `pybind11` Python binding suite (`pycolmap`). This checkout (`4.3.0.dev0`) integrates **GLOMAP** (`GlobalMapper`), a multi-sensor **Rig/Frame** scene hierarchy, **ONNX neural features/matchers** (`ALIKED`, `LOMA`, `LightGlue`, `FlexGlue`), **learned single-view calibration** (`AnyCalib`), **IMU preintegration**, and an experimental GPU **SymForce-Caspar** bundle adjustment backend.

#### Licensing & Dependencies ([`CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/CMakeLists.txt), [`cmake/FindDependencies.cmake`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/cmake/FindDependencies.cmake))
- **COLMAP core:** `BSD-3-Clause` (SPDX headers across `src/colmap/`).
- **Required external dependencies:** Eigen3, Ceres Solver, Boost, glog, SQLite3, OpenImageIO, CHOLMOD (SuiteSparse — LGPL/GPL), Metis, PoseLib (fetched or system), FAISS (fetched or system), OpenMP.
- **Optional dependencies (feature-gated):** CUDA or HIP/ROCm (`CUDA_ENABLED` / `HIP_ENABLED`), ONNX Runtime (`ONNX_ENABLED`), Qt5/6 (`GUI_ENABLED`), OpenGL/GLEW (`OPENGL_ENABLED`), CGAL (`CGAL_ENABLED` — GPL/LGPL for Delaunay & Advancing-Front meshing), CURL/OpenSSL (`DOWNLOAD_ENABLED`), SymForce-Caspar (`CASPAR_ENABLED`).
- **Bundled in [`src/thirdparty/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/thirdparty/):** `VLFeat` (CPU SIFT), `SiftGPU`, `PoissonRecon`, `LSD`, `Symforce-Caspar`.

> **Android NDK Implication:** Unlike `g2o` (which builds cleanly as a BSD-only Eigen-backed static library in [`app/src/main/cpp/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/CMakeLists.txt#L53-L88)), COLMAP's core dependency tree (Ceres + CHOLMOD + Boost + OpenImageIO + FAISS + Metis) and CUDA/HIP-only PatchMatch MVS make direct static linking into `libpocketscan.so` impractical. Its highest value for PocketScan is as a **host-side reference/ground-truth tool** (`pycolmap` in `scripts/benchmark/sfm/`) and a **source of battle-tested geometric, statistical, and numerical algorithms to port selectively**.

#### Module Dependency Layers (Bottom → Top, [`src/colmap/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/CMakeLists.txt))

| Layer / Module | Location | Responsibilities |
| :--- | :--- | :--- |
| `util/` & `math/` | [`src/colmap/util/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/util/), [`math/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/math/) | Thread pools, LRU cache, PLY I/O, `FlatHashMap`/`NodeHashMap`, Metis graph cuts, Boykov–Kolmogorov s-t min-cut, union-find, spanning trees. |
| `geometry/` & `sensor/` | [`geometry/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/), [`sensor/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/) | `Rigid3d`, `Sim3d`, `PosePrior`, E/H decomposition, triangulation, WGS84↔ENU/ECEF; 19 camera models + analytic Jacobians, `Rig`, `ImuCalibration`, `Bitmap`. |
| `calibration/` & `inertial/` | [`calibration/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/calibration/), [`inertial/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/inertial/) | `AnyCalib` ONNX single-view calibration + dense ray fitting; `ImuPreintegrator` (Midpoint & RK4) + Ceres inertial cost functors. |
| `feature/` & `retrieval/` | [`feature/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/), [`retrieval/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/retrieval/) | SIFT, ALIKED, LoMa, LightGlue, FlexGlue, FAISS index; `VisualIndex` (Hamming embedding + inverted index) & Vote-and-Verify spatial reranking. |
| `optim/` & `scene/` | [`optim/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/optim/), [`scene/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/) | Hypergeometric RANSAC, LO-RANSAC, SPRT, ADMM LAD, `SparseCholeskyWithFallbackSolver`, `TinySolver`; `Reconstruction`, `Rig`/`Frame`/`Image`, `Database`, `CorrespondenceGraph`, `PoseGraph`, `VisibilityPyramid`, `SceneClustering`. |
| `estimators/` & `sfm/` | [`estimators/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/), [`sfm/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/) | Two-view geometry, DEGENSAC, PoseLib solvers, Ceres & Caspar BA, BA covariance, view-graph calibration, rotation averaging, global positioning, gravity refinement; `IncrementalMapper`, `GlobalMapper`, `IncrementalTriangulator`, `ObservationManager`. |
| `image/` & `mvs/` | [`image/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/image/), [`mvs/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/) | Undistortion, stereo rectification, image pyramids; CUDA/HIP PatchMatch stereo, `StereoFusion`, Poisson/Delaunay/Advancing-Front meshing, QEM simplification, multi-view texture mapping. |
| `controllers/`, `exe/`, `ui/` | [`controllers/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/), [`exe/colmap.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/exe/colmap.cc) | `AutomaticReconstructionController`, `IncrementalPipeline`, `GlobalPipeline`, `HierarchicalPipeline`, pair generators, CLI & Qt GUI (`src/pycolmap/` Python bindings). |

#### End-to-End Orchestration ([`controllers/automatic_reconstruction.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/automatic_reconstruction.cc#L32-L563))
```
FeatureExtraction → [SingleViewCalibration (AnyCalib)] → FeatureMatching (Seq / Exhaustive / VocabTree)
  → SparseMapper (INCREMENTAL | HIERARCHICAL | [ViewGraphCalibrator →] GLOBAL)
  → DenseMapper (COLMAPUndistorter → PatchMatchController [Photometric → Geometric]
                 → StereoFusion → Meshing [POISSON | DELAUNAY | ADVANCING_FRONT])
```
- **Presets:** Adapts parameters by data type (`VIDEO`, `INDIVIDUAL`, `INTERNET`), feature pipeline (`SIFT`, `ALIKED`, `LOMA`, `LOMA128`, `FLEXGLUE`), and quality (`LOW`..`EXTREME`). `VIDEO` routes to `SequentialMatcher` (with loop detection when a vocab tree is present); `INDIVIDUAL`/`INTERNET` uses `ExhaustiveMatcher` when `num_images < 200` (or no vocab tree), else `VocabTreeMatcher` ([L334-L359](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/automatic_reconstruction.cc#L334-L359)).
- **Global-SfM Tightening:** Selecting `Mapper::GLOBAL` automatically tightens two-view geometry verification (`max_error = 1.0` px, `min_num_inliers = 30`, `min_inlier_ratio = 0.25`), disables `guided_matching`, and runs `CalibrateViewGraph` upstream before `GlobalPipeline` when `refine_intrinsics == true` ([L145-L156](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/automatic_reconstruction.cc#L145-L156), [L405-L410](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/automatic_reconstruction.cc#L405-L410)).

#### Neural Network Footprint (Optional, Front-End Only)
All neural networks in COLMAP are **opt-in**, gated behind `ONNX_ENABLED` (ONNX Runtime), and **disabled by default** in [`AutomaticReconstructionController::Options`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/automatic_reconstruction.h#L62-L81) (`feature = Feature::SIFT`, `single_view_calibration = false`):

| Pipeline Stage | Learned Models (ONNX) | Notes / Source |
| :--- | :--- | :--- |
| Single-View Calibration | `AnyCalib` (`anycalib_gen_v1.0.0_322x322.onnx`) | Predicts dense camera rays; intrinsics are fit classically via Ceres ([`calibration/resources.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/calibration/resources.h#L12-L15)). |
| Feature Extraction | `ALIKED` (`n16rot`, `n32`), `LoMa` (`DaD` detector + `DeDoDe-G` / `DeDoDe-B` descriptor) | Optional alternatives to classical SIFT ([`feature/resources.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/resources.h#L10-L60)). |
| Feature Matching | `LightGlue` (`sift`, `aliked`), `LoMa` (`B`/`B128`/`R`/`L`/`G`), `FlexGlue` (`DINOv3-ConvNeXt` dense extractor + early-stop matcher) | `bruteforce-matcher.onnx` in [`onnx_matchers.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/onnx_matchers.cc) is an ONNX cosine-similarity compute graph, not a learned network ([`feature/resources.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/resources.h#L20-L118)). |
| Retrieval, SfM, BA, MVS, Meshing & Texturing | **None (100% classical)** | `VisualIndex` (FAISS k-means + Hamming embedding + Vote-and-Verify; ships vocab trees for ALIKED/LoMa), RANSAC/DEGENSAC, Incremental/Hierarchical/GLOMAP SfM, Ceres/Caspar BA, IMU preintegration, PatchMatch Stereo, StereoFusion, Poisson/Delaunay/Advancing-Front meshing, QEM simplification, and texture mapping contain no learned depth or neural geometry models. |

---

### 2.2 Core Data Model, Lie-Group Conventions, Camera Mathematics & Single-View Calibration

#### Rigid / Similarity Transforms & Left-Perturbation Uncertainty ([`geometry/rigid3.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/rigid3.h#L19-L162), [`geometry/sim3.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/sim3.h#L17-L109), [`geometry/pose.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/pose.cc#L18-L226))
- **Naming convention:** Transforms always read `target_from_source` (`cam_from_world`, `rig_from_world`, `sensor_from_rig`); points read `x_in_y` (`point3D_in_world`).
- **`Rigid3d` storage:** Contiguous `Eigen::Vector7d params = [qx, qy, qz, qw, tx, ty, tz]` (Eigen xyzw order), applying $\mathbf{x}_b = \mathbf{R}\mathbf{x}_a + \mathbf{t}$, with camera center $\mathbf{c} = -\mathbf{R}^\top\mathbf{t}$.
- **Left-perturbation SE(3) Adjoint & Covariance Propagation** (Solà et al. 2018, tangent order $[\delta\boldsymbol{\theta}; \delta\mathbf{t}] \in \mathbb{R}^6$; [`rigid3.h:60-131`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/rigid3.h#L60-L131)):
  $$\operatorname{Ad}(\mathbf{T}) = \begin{bmatrix} \mathbf{R} & \mathbf{0} \\ [\mathbf{t}]_\times \mathbf{R} & \mathbf{R} \end{bmatrix}, \qquad \operatorname{Ad}(\mathbf{T}^{-1}) = \begin{bmatrix} \mathbf{R}^\top & \mathbf{0} \\ -\mathbf{R}^\top [\mathbf{t}]_\times & \mathbf{R}^\top \end{bmatrix}$$
  - **Inverse:** $\boldsymbol{\Sigma}_{\mathbf{X}^{-1}} = \operatorname{Ad}(\mathbf{X}^{-1})\boldsymbol{\Sigma}_{\mathbf{X}}\operatorname{Ad}(\mathbf{X}^{-1})^\top$.
  - **Composition** (${}^a\mathbf{T}_c = {}^a\mathbf{T}_b \cdot {}^b\mathbf{T}_c$): $\mathbf{J} = [\mathbf{I}_6,\; \operatorname{Ad}({}^a\mathbf{T}_b)]$.
  - **Relative** (${}^b\mathbf{T}_a = {}^b\mathbf{T}_c \cdot ({}^a\mathbf{T}_c)^{-1}$): $\mathbf{J} = [-\operatorname{Ad}({}^b\mathbf{T}_c)\operatorname{Ad}({}^a\mathbf{T}_c^{-1}),\; \mathbf{I}_6]$.
- **SO(3) Left Jacobian (`LeftJacobianFromAngleAxis`):** $\mathbf{J}_l(\boldsymbol{\omega}) = \frac{\sin\theta}{\theta}\mathbf{I} + \big(1 - \frac{\sin\theta}{\theta}\big)\mathbf{a}\mathbf{a}^\top + \frac{2\sin^2(\theta/2)}{\theta}[\mathbf{a}]_\times$ (Taylor $\mathbf{I} + \frac{1}{2}[\boldsymbol{\omega}]_\times$ for $\theta < 10^{-10}$), with $\mathbf{J}_r(\boldsymbol{\omega}) = \mathbf{J}_l(-\boldsymbol{\omega})$.
- **`Sim3d`:** `Eigen::Vector8d params = [qx, qy, qz, qw, tx, ty, tz, s]`, $\mathbf{x}_b = s\mathbf{R}\mathbf{x}_a + \mathbf{t}$, used for scene normalization, sub-model merging, and metric `PosePrior` alignment.

#### Multi-Sensor Hierarchy & In-Memory Graphs
- **`Rig` → `Frame` → `Image` → `Camera`:** [`Rig`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/rig.h#L15-L22) designates one mandatory reference sensor (`ref_sensor_id_`, identity pose in rig frame to eliminate per-rig gauge freedom) and `std::map<sensor_t, std::optional<Rigid3d>>` for non-reference `sensor_from_rig` poses. [`Frame`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/frame.h) holds `rig_from_world_` and captured `data_t` measurements; [`Image`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/image.h) composes `CamFromWorld() = sensor_from_rig * rig_from_world` on demand. Monocular datasets use trivial 1-sensor rigs/frames.
- **[`Reconstruction`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/reconstruction.h):** Stores `rigs_`, `cameras_`, `frames_`, `images_`, and `points3D_` in reference-stable `NodeHashMap`s so cached pointers survive mutations. Tracks `has_metric_scale_` in memory (set on metric prior alignment, cleared by any `Transform` with $s \neq 1$).
- **Persistence & Graphs:** 11-table SQLite [`Database`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/database_sqlite.cc#L2155-L2310) (`rigs`, `rig_sensors`, `cameras`, `frames`, `frame_data`, `images`, `pose_priors`, `keypoints`, `descriptors`, `matches`, `two_view_geometries`). [`CorrespondenceGraph`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/correspondence_graph.cc#L29-L65) flattens per-keypoint adjacency lists into contiguous CSR arrays (`flat_corrs`, `flat_corr_begs`) on `Finalize()` for cache-friendly BFS transitive track lookup. [`PoseGraph`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/pose_graph.h#L42-L52) stores relative-pose edges (`cam2_from_cam1`, `num_matches`, optional right-perturbation `Matrix3f` rotation covariance transforming as $\Sigma_{12} = R_{21}\Sigma_{21}R_{21}^\top$ on edge inversion).

#### 19 Camera Models, Analytic Jacobians & Unprojection ([`sensor/models/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/), [`jacobian.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/jacobian.h))
- **Pixel convention:** Upper-left image corner is `(0, 0)`, upper-left pixel center is `(0.5, 0.5)`, lower-right pixel center is `(W - 0.5, H - 0.5)`. Parameters are grouped consecutively as `[focal, principal_point, extra_distortion, metadata]` so BA freezes individual groups via `SubsetManifold`.
- **CRTP Hierarchy & Plausibility (`HasBogusParams`, [`base.h:250-303`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/base.h#L250-L303)):** Defaults `min_focal_length_ratio = 0.1`, `max_focal_length_ratio = 10.0`, `max_extra_param = 1.0`, plus $0 \le c_x \le W,\; 0 \le c_y \le H$ (`EUCM` checks $\alpha \in [0, 1], \beta > 0$; `Equirectangular` checks finiteness of $(W, H)$).
- **19 Models (`CameraModelId` 0–18):**
  - *Pinhole / Radial / OpenCV:* `SimplePinhole`, `Pinhole`, `SkewedPinhole` ($x = f_x a + s b + c_x$), `SimpleRadial`, `Radial`, `OpenCV`, `FullOpenCV` (rational radial $\frac{1+k_1r^2+k_2r^4+k_3r^6}{1+k_4r^2+k_5r^4+k_6r^6}$ + tangential).
  - *Fisheye / Wide-Angle:* `SimpleFisheye`, `Fisheye` (equidistant $\theta = \arctan r$), `SimpleRadialFisheye`, `RadialFisheye`, `OpenCVFisheye`, `ThinPrismFisheye`, `RadTanThinPrismFisheye`, `FOV`, `SimpleDivision` / `Division` (Fitzgibbon closed-form $r = \frac{2}{w+\sqrt{w^2 - 4\rho^2 k}}$, unproj $\frac{(x_0, y_0)}{1 + k(x_0^2+y_0^2)}$), and `EUCM` ($\rho = \sqrt{\beta(u^2+v^2)+w^2}$, $d = \alpha\rho + (1-\alpha)w$, closed-form unproj).
  - *Spherical:* `Equirectangular` ($\theta = \operatorname{atan2}(u, w)$, $\phi = \operatorname{atan2}(-v, \sqrt{u^2+w^2})$, direct full-sphere `CamRayFromImg`).
- **Iterative Undistortion + Ceres Jet IFT ([`base.h:369-515`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/base.h#L369-L515)):** Runs damped Newton (`max 100` iters, tol $\|\Delta\mathbf{x}\|^2 < 10^{-10}$, trust step $\max(0.1\|\mathbf{x}\|, 0.1)$) with Jacobian via `ceres::Jet<double, 2>`, propagating autodiff derivatives via the Implicit Function Theorem: $\partial\mathbf{x}/\partial\mathbf{x}_0 = \mathbf{J}^{-1}$, $\partial\mathbf{x}/\partial\mathbf{p} = -\mathbf{J}^{-1}\partial\mathbf{D}/\partial\mathbf{p}$.
- **Closed-Form Unprojection Jacobian (`CamRayFromImgJac`, Terekhov & Larsson ICCV 2023 Lemma 1, [`runtime.h:354-375`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/runtime.h#L354-L375)):** Given unit ray $\mathbf{d}$ and analytic projection Jacobian $\mathbf{J}_{uvw} = [\mathbf{g}_x^\top; \mathbf{g}_y^\top]$ (implemented for all 19 models in [`jacobian.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/jacobian.h)):
  $$\alpha = \mathbf{d}\cdot(\mathbf{g}_x \times \mathbf{g}_y), \qquad \mathbf{J}_{\text{ray}} = \frac{1}{\alpha}\begin{bmatrix}\mathbf{g}_y \times \mathbf{d} & \mathbf{d} \times \mathbf{g}_x\end{bmatrix} \in \mathbb{R}^{3\times 2}$$
  rejecting rank-deficient rays with $|\alpha| \le 10^{-6}(\|\mathbf{g}_x\|^2 + \|\mathbf{g}_y\|^2)$.

#### Learned Single-View Calibration (`AnyCalib`, [`calibration/anycalib.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/calibration/anycalib.cc#L143-L315), [`ray_fitting.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/calibration/ray_fitting.cc#L35-L273), [`single_view_calibrator.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/calibration/single_view_calibrator.cc#L18-L135))
1. **Preprocessing:** Rotates image upright by quarter-turns if `pose_prior.HasGravity()`, upsamples if `< 322` px, center-crops to square, downsamples to fixed `322×322` CHW float `[0, 1]`. ONNX outputs dense `rays [1, 322*322, 3]`, mapped back to original pixel-center coordinates.
2. **Dense Ray Fitting (`FitCameraFromRays`):** Stride-subsamples to $\le 16{,}384$ rays, initializes $(f_x, f_y)$ from bounding-box span (and non-zero stationary-point seeds $\omega = 0.5$ for `FOV`, $\alpha = 0.5, \beta = 1.0$ for `EUCM`), and solves Ceres `DENSE_QR` plain least squares (`max 50` iters) with optional `NormalPrior` on focal length.
3. **Validation & Aggregation:** Checks `HasBogusParams(0.1, 10.0, 1.0)` and round-trip `CamRayFromImg` → `ImgFromCam` over a `9×9` grid with error $\le 0.001\max(W, H)$. Shared-camera intrinsics are aggregated by **coefficient-wise median**; if the median fails validation, falls back to the single-image vector minimizing MAD-normalized L1 distance $\sum_{d:\,\text{MAD}_d > 0} |p_{i,d} - m_d| / \text{MAD}_d$.

---

### 2.3 Front-End: Features, Matching, Visual Retrieval & Robust Geometric Verification

#### Feature Extractors & Matchers ([`feature/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/))
- **SIFT ([`sift.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/sift.cc#L92-L1580), [`utils.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/utils.cc#L19-L46)):** VLFeat CPU (`vl_sift` or `vl_covdet` for affine shape / Domain-Size Pooling across 10 scales in `[1/6, 3.0]`) or SiftGPU; `max_num_features = 8192`, `first_octave = -1`, `peak_threshold = 0.02/3`, `edge_threshold = 10.0`, VLFeat→UBC orientation-bin remapping `[0,7,6,5,4,3,2,1]`, `+0.5` corner shift. Default `L1_ROOT` (RootSIFT: $\sqrt{\mathbf{d}/\|\mathbf{d}\|_1}$) quantized via $\operatorname{clamp}_{[0,255]}(\operatorname{round}(512\,d_j))$.
  - Matching (`max_ratio = 0.8`, `max_distance = 0.7`, `cross_check = true`): brute-force CPU uses integer dot product → angular distance $\arccos(\min(s / 512^2, 1))$; FAISS index ([`index.cc:23-135`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/index.cc#L23-L135)) uses `IndexFlatL2` for $N < 512$ and `IndexIVFScalarQuantizer(QT_8bit_direct)` (SIFT) / `IndexIVFFlat` (float) with `nlist` $= \lfloor 4\sqrt{N}\rfloor, \text{nprobe} = 8$ for $N \ge 512$.
  - **Guided Matching (`MatchGuided`):** Prefers **E** (pixel-unit **Tangent Sampson Error** $\le \tau^2$) when `E` is valid (`CALIBRATED`/`CALIBRATED_RIG`, or `UNCALIBRATED` with estimated cameras), else **F** (pixel Sampson) or **H** (pixel transfer error).
- **Neural ONNX Features & Matchers:**
  - **ALIKED** ([`aliked.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/aliked.cc)): `max_num_features = 2048`, `min_score = 0.2`, edge-padded to multiples of 32, float32 descriptors.
  - **LoMa** ([`loma.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/loma.cc)): two-stage ONNX **DaD** detector + **DeDoDe-G** (`LOMA_B`) / **DeDoDe-B** (`LOMA_B128`) descriptor + dedicated ONNX matchers (`min_score = 0.1`).
  - **LightGlue** ([`lightglue.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/lightglue.cc)): `min_score = 0.1`; gravity-rotates keypoints by `ComputeRot90FromGravity`, L2-normalizes SIFT uint8 directly (avoiding double root-normalization).
  - **FlexGlue** ([`flexglue.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/feature/flexglue.cc)): descriptor-free (`UsesDescriptors() == false`); extracts stride-8 DINOv3-ConvNeXt maps at `512×512` (cached on GPU) and early-stops at layers $k \in \{2,4,6,8\}$ when $\text{covis} < \text{min\_covisibility}\cdot(1 - \text{early\_stop\_decay})^{9-k}$.

#### Pair Generators & Visual Retrieval ([`controllers/pairing.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/pairing.cc), [`retrieval/visual_index.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/retrieval/visual_index.cc), [`inverted_file.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/retrieval/inverted_file.h#L216-L315), [`vote_and_verify.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/retrieval/vote_and_verify.cc#L77-L420))
- **Pairing Strategies:** `Exhaustive` (`block_size = 50`, LRU cache `2*block_size`), `VocabTree` (`num_images = 100`, `num_neighbors = 5`), `Sequential` (`overlap = 10`, `quadratic_overlap` matching $2^i$ offsets + rig expansion + optional vocab-tree loop detection every `10` frames), `Spatial` (WGS84→ECEF mean-centered float32 `IndexFlatL2`, `max_distance = 100 m`, `ignore_z = true`), `Transitive` (2-hop closure, `3` iters), `Imported`, and `ExistingMatched`.
- **`VisualIndex` Hamming Embedding & Burstiness Scoring:**
  - Quantizes descriptors into `65,536` k-means words (`IVF{c},ITQ{d},SH`), projects onto $d_e = 64$ random orthogonal rows $\mathbf{P} \in \mathbb{R}^{d_e \times D}$, and thresholds each bit against per-word median $\boldsymbol{\tau}_w$ ($b_k = \mathbb{I}[(\mathbf{P}\mathbf{x})_k > \tau_{w,k}]$).
  - Scores matches with Gaussian Hamming weight $w_H(h) = \exp(-h^2 / 16^2)$ for $h \le 24$ (else $0$) and **burstiness-normalized squared IDF** (Arandjelović & Zisserman ACCV 2014):
    $$s(q, w, I) = \frac{\operatorname{idf}_w^2}{\sqrt{m_{q,w,I}}}\sum_{j \in \mathcal{E}_{w,I},\, h_{qj} \le 24} w_H(h_{qj}), \qquad \operatorname{Score}(Q, I) = \frac{\sum_{q,w} s(q,w,I)}{\sqrt{S_{\text{self}}(Q)\, S_{\text{self}}(I)}}$$
- **Spatial Re-Ranking (Vote-and-Verify, Schönberger et al. ACCV 2016):**
  - Enforces greedy **1-to-1 matching** via two Fibonacci heaps keyed by `-num_available_matches` (least-ambiguous features matched first).
  - Votes in a 3-level 4D similarity pyramid ($64^2$ translation $\times$ $32$ log-scale $\times$ $8$ angle bins, multi-level weight $v_0 + 0.5 v_1 + 0.25 v_2$), verifies top `10` bins with symmetric transfer ($\le 100^2\text{ px}^2$) and area-ratio ($\le 2.0$) tests + 6-DoF affine local refitting, and returns **effective inlier count** (occupied cells in a $32\times 32$ bounding-box grid).

#### Robust Estimation, Two-View Geometry, DEGENSAC & Triangulation ([`optim/`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/optim/), [`estimators/two_view_geometry.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/two_view_geometry.cc), [`fundamental_matrix_degensac.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/fundamental_matrix_degensac.cc), [`geometry/triangulation.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/triangulation.cc))
- **Exact Hypergeometric RANSAC & LO-RANSAC ([`ransac.h:150-180`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/optim/ransac.h#L150-L180), [`loransac.h:224-305`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/optim/loransac.h#L224-L305), [`sprt.cc:18-73`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/optim/sprt.cc#L18-L73)):**
  - Stopping criterion uses exact sampling **without replacement** (Schönberger–Larsson–Pollefeys 2025):
    $$P_{\text{inlier}} = \prod_{i=0}^{k-1}\frac{N_{\text{inliers}} - i}{N - i}, \qquad T = \left\lceil \frac{\ln(1 - p)}{\ln(1 - P_{\text{inlier}})}\cdot m_{\text{dyn}} \right\rceil \quad (m_{\text{dyn}} = 3.0)$$
  - `LORANSAC` runs up to `10` recursive local refinement iterations on every new best support, auto-detecting `LocalEstimator::Refine(X, Y, &model)` via SFINAE; `SPRT` solves optimal Matas threshold $A_{k+1} = \frac{t_M C}{m_S} + 1 + \ln A_k$; two-view estimation uses MSAC (`MEstimatorSupportMeasurer`: $\sum_i \min(r_i, \tau^2)$).
- **Pixel-Unit Tangent Sampson Error (Terekhov & Larsson ICCV 2023, [`essential_matrix.cc:154-171`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/essential_matrix.cc#L154-L171), [`tiny_sampson_error.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/tiny_sampson_error.h)):**
  $$e_{\text{tan-Sampson}}^2 = \frac{(\mathbf{r}_2^\top \mathbf{E}\mathbf{r}_1)^2}{\|\mathbf{J}_1^\top(\mathbf{E}^\top\mathbf{r}_2)\|_2^2 + \|\mathbf{J}_2^\top(\mathbf{E}\mathbf{r}_1)\|_2^2} \quad [\text{px}^2]$$
  Evaluated uniformly across pinhole, fisheye, and spherical cameras in `EssentialMatrixTangentSampsonEstimator`, with analytic `TinySolver` LM refinement (`TinyTangentSampsonErrorCostFunctor`, `TinyOneSidedFocalTangentSampsonErrorCostFunctor`, and rank-2 Bartoli–Sturm 7-DoF `TinyFundamentalSampsonErrorCostFunctor` $\mathbf{F} = \mathbf{u}_0\mathbf{v}_0^\top + \sigma \mathbf{u}_1\mathbf{v}_1^\top$).
- **Two-View Dispatch & Classification (`EstimateTwoViewGeometry`, [`two_view_geometry.cc:705-1669`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/two_view_geometry.cc#L705-L1669)):**
  - Defaults: `min_num_inliers = 15`, `max_error = 4.0` px, `confidence = 0.999`, `min_E_F_inlier_ratio = 0.95`, `max_H_inlier_ratio = 0.8`.
  - Branches cleanly across: `force_H_use`, **one-sided focal** (`6`-pt `RelativePoseOneSidedFocalEstimator`), **spherical** (`E` vs ray-`H`), **shared unknown focal** (`6`-pt `RelativePoseSharedFocalEstimator` + `IsFocalIdentifiable` guard against parallel/isosceles optical axes), **calibrated** (`E` vs `F` vs `H`: accepts `E` if $|E|/|F| > 0.95$, flags `PLANAR_OR_PANORAMIC` if $|H|/\text{epipolar} > 0.8$), **uncalibrated pinhole** (`F` vs `H`), and **rig pairs** (`EstimateRigTwoViewGeometries` pooling all inter-rig correspondences via generalized relative pose).
  - **Special filters:** Border watermark detector (checks $\ge 70\%$ inliers outside $0.1\sqrt{W^2+H^2}$ inset box + 2D pure-translation LO-RANSAC inlier ratio $\ge 0.7$), optional stationary-match filter ($\|\mathbf{x}_1 - \mathbf{x}_2\| \le 4$ px), and multi-model peeling.
  - **Pose Decomposition:** Essential 4-way SVD decomposition with ray cheirality; Homography Malis–Vargas decomposition (pure rotation if $\|\mathbf{H}_n^\top\mathbf{H}_n - \mathbf{I}\|_\infty < 10^{-3}$).
- **DEGENSAC ([`fundamental_matrix_degensac.cc:46-558`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/fundamental_matrix_degensac.cc#L46-L558)):**
  - Tests all $\binom{7}{3} = 35$ triplets for 7-pt samples (50 random triplets for non-minimal) using H&Z Result 13.6 compatible homography $\mathbf{H} = [\mathbf{e}_2]_\times \mathbf{F} - \mathbf{e}_2(\mathbf{M}^{-1}\mathbf{b})^\top$; flags H-degeneracy if $\ge 5/7$ sample points lie within $\sqrt{3}\tau$.
  - Refits $\mathbf{H}$ on plane inliers, collects off-plane points ($> 10\tau$), intersects parallax lines $\mathbf{l}_i = \tilde{\mathbf{x}}_{2,i} \times (\mathbf{H}\tilde{\mathbf{x}}_{1,i})$ across up to `25` off-plane pairs to recover $\mathbf{e}_2 = \mathbf{l}_a \times \mathbf{l}_b$ and $\mathbf{F} = [\hat{\mathbf{e}}_2]_\times \mathbf{H}$ (scored on off-plane points only), polishes with `15` balanced 8-pt fits (`6` plane + `4` off-plane), and gates nonlinear Sampson refinement to non-degenerate samples only.
- **Triangulation Primitives ([`geometry/triangulation.cc:17-247`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/triangulation.cc#L17-L247)):** 2-view 2D DLT, 2-view 3D bearing-projector DLT ($(\mathbf{I}_3 - \mathbf{b}_k\mathbf{b}_k^\top)\mathbf{P}_k$), midpoint triangulation, multi-view normal-equation DLT ($\sum_i \mathbf{T}_i^\top\mathbf{T}_i$), and **Lindstrom (CVPR 2010) optimal 2-view triangulation** (closed-form 2-step algebraic correction onto the epipolar manifold before DLT).

---

### 2.4 Incremental & Hierarchical SfM

#### Incremental Pipeline Control & Multi-Model Loop ([`controllers/incremental_pipeline.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/incremental_pipeline.cc#L24-L847))
- Clamps `min_model_size = min(0.5 * NumImages, 10)`. Loops up to `init_num_trials = 200` to build multiple sub-models (`max_num_models = 50`, stopping a sub-model if shared registered images reach `max_model_overlap = 20`, or early-aborting a bad seed if `reg_trial >= 30` with `< min_model_size` images).
- **Progressive Init Relaxation:** When `NO_INITIAL_PAIR` is returned, runs `kNumInitRelaxations = 2` outer rounds, each first halving `init_min_num_inliers` ($100 \to 50 \to 25$) and then halving `init_min_tri_angle` ($16^\circ \to 8^\circ \to 4^\circ$).
- **Dead-end recovery:** Before terminating a sub-model when registration stalls, runs one final `IterativeGlobalRefinement` and retries registration once; at sub-model completion, rescales non-metric multi-camera reconstructions via `AlignReconstructionToOrigRigScales`.

#### Initialization, Visibility Pyramid & Registration Paths ([`sfm/incremental_mapper.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/incremental_mapper.cc), [`incremental_mapper_impl.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/incremental_mapper_impl.cc), [`scene/visibility_pyramid.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/visibility_pyramid.cc#L12-L79))
1. **Initial Pair Selection (`FindInitialImagePair`):** Ranks candidates lexicographically by `(HasPriorFocalLength(), num_corrs)` descending, evaluates pairs in parallel while returning the first deterministic match satisfying **all three**: `inliers >= 100`, $|t_z| < 0.95$ (`init_max_forward_motion`), and median `tri_angle > 16.0°`. For multi-sensor rigs, follows up with `EstimateGeneralizedRelativePose` across all frame-to-frame matches. Initializes `image1 = I`, `image2 = cam2_from_cam1`, triangulates at `16°`, runs Global BA + `Normalize()`, and requires $\ge 30$ surviving 3D points.
2. **Next-Best-View & `VisibilityPyramid`:**
   - **6-level pyramid** ($d_l = 2^{l+1} \in \{2, 4, 8, 16, 32, 64\}$) with **fine-heavy** cell weights $w_l = d_l^2 = 4^{l+1} \in \{4, 16, 64, 256, 1024, 4096\}$ (contrasting AliceVision's coarse-heavy weights):
     $$\operatorname{Score} = \sum_{l=0}^{5} 4^{l+1}\cdot\left|\{\text{occupied cells at level } l\}\right|, \qquad \operatorname{MaxScore} = \sum_{l=0}^{5} 16^{l+1} = 17{,}895{,}696$$
   - Selection modes: `MIN_UNCERTAINTY` (default, visibility pyramid score), `MAX_VISIBLE_POINTS_NUM`, or `MAX_VISIBLE_POINTS_RATIO` (no `SEQUENTIAL` mode). Filters candidates with `< 30` visible 3D points or `>= 3` reg trials, and prioritizes unfailed/unfiltered frames ahead of previously failed ones.
3. **Three Registration Paths:**
   - **Central PnP (`RegisterNextImage`, [`pose.cc:19-263`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/pose.cc#L19-L263)):** `LORANSAC` (`max_error = 12.0` px, `confidence = 0.99999`, `min_inlier_ratio = 0.25`) running `P4PFEstimator` (with TinySolver log-focal LO) when `!HasPriorFocalLength()` on a camera's first image, else `P3PEstimator`; followed by Ceres `DENSE_QR` `CauchyLoss(1.0)` refinement (holding principal point fixed, optionally freeing focal/extra params on first observation of a camera).
   - **Multi-Sensor Rig (`RegisterNextGeneralFrame`, [`generalized_pose.cc:128-469`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/generalized_pose.cc#L128-L469)):** Dispatched when `NumSensors() > 1` and all rig cameras are valid; runs `LORANSAC<GP3PEstimator, GP3PEstimator, UniqueInlierSupportMeasurer>` (deduplicating 3D points seen by overlapping rig FoVs) + Ceres `RigReprojErrorCostFunctor` refinement.
   - **Structure-Less 2D–2D Fallback (`RegisterNextStructureLessImage`, [`incremental_mapper.cc:579-907`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/incremental_mapper.cc#L579-L907), [`generalized_pose.cc:696-757`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/generalized_pose.cc#L696-L757)):** Requires `min_num_inliers = 60` (`2 × 30`) and non-panoramic registered centers. Treats all registered cameras as a generalized rig and runs multi-threaded `LORANSAC<GR6PEstimator, GR8PEstimator, InlierSupportMeasurer, TwoGroupSampler>` (50% structured 5+1 sampling for fast `gen_relpose_5p1pt`, tangent Sampson `max_error = 6.0` px), triangulates new tracks, and runs a single-image `CAUCHY` BA.

#### `IncrementalTriangulator`, `ObservationManager` & Redundant-Point Pruning ([`sfm/incremental_triangulator.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/incremental_triangulator.cc), [`sfm/observation_manager.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/observation_manager.cc), [`scene/reconstruction_pruning.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/reconstruction_pruning.cc#L14-L142))
- **Triangulation Operations:**
  - `Create()`: `LORANSAC<TriangulationEstimator>` with `ANGULAR_ERROR` (`2.0°`, `min_angle = 1.5°`, ignoring isolated 2-view tracks by default); forces exhaustive $\binom{n}{2}$ sampling when track length $\le 15$, and **recursively splits** leftover untriangulated observations whenever $\ge 3$ remain.
  - `Continue()`: attaches untriangulated point to lowest angular-error existing track ($\le 2.0^\circ$).
  - `Merge()`: proposes track-length-weighted midpoint $X_{\text{merged}} = \frac{|T_1|X_1 + |T_2|X_2}{|T_1| + |T_2|}$, accepting only if **every observation in both tracks** has pixel reprojection error $\le 4.0$ px, then recursively chains merges.
  - `Complete()`: 5-hop BFS (`complete_max_transitivity = 5`) adding untriangulated observations with pixel error $\le 4.0$ px.
  - `Retriangulate()`: scans pairs with $\text{tri\_ratio} = \text{num\_tri\_corrs}/\text{num\_total\_corrs} < 0.2$ (at most `re_max_trials = 1` per pair); skips pairs where both sides already have 3D points (avoiding merging drifted tracks), continues one-sided tracks with relaxed $5.0^\circ$ error, and creates new tracks with strict $2.0^\circ$ error.
- **Local & Global BA Schedule:**
  - **Local BA (`IterativeLocalRefinement`):** Up to `2` rounds over the new image + `5` most covisible neighbors (`ba_local_num_images = 6`), using `SOFT_L1(1.0)` on round 0 and `TRIVIAL` afterward; stops when `(merged + completed + filtered)/adjusted < 0.001`.
  - **Global BA (`IterativeGlobalRefinement`):** Triggered whenever registered frames or 3D points grow by `1.1×`, or by `+500` frames / `+250,000` points. Runs `CompleteAndMergeTracks` + `Retriangulate`, then up to `5` rounds of Global BA → `Normalize()` (unless metric) → merge/complete/filter (early stop `< 0.0005` obs changed). Tightens tolerances $10\times$ and doubles `max_num_iterations` while `NumRegFrames() < 10`.
- **`ObservationManager` Filtering Order:** Always runs reprojection-error filtering (`4.0` px; spherical scaled to equator pixels $\theta W / (2\pi)$) **before** triangulation-angle filtering ($1.5^\circ$ across any observation pair) so outliers cannot inflate parallax; runs `FilterObservationsWithNegativeDepth` before every Global BA; skips `FilterFrames` (bogus camera params or $< 1$ obs) until `NumRegFrames() >= 20`.
- **Submodular Redundant 3D Point Pruning (`FindRedundantPoints3D`):** Partitions each image into an $8\times 8$ tile grid (`64` tiles) and runs a CELF/lazy-greedy max-heap maximizing marginal coverage gain:
  $$\Delta(p) = \sum_{(i, u) \in T(p)} \left(\frac{1}{\sqrt{1 + k(i, t(u))}} - \frac{1}{\sqrt{2 + k(i, t(u))}}\right)$$
  stopping at $\Delta \le 0.05$. When `ba_global_ignore_redundant_points3D` is enabled (`NumRegFrames() >= 10`), Global BA runs Pass 1 ignoring redundant points, then Pass 2 refining only redundant points with all poses, rigs, and intrinsics fixed.

#### Hierarchical SfM, Clustering & Sim(3) Merging ([`controllers/hierarchical_pipeline.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/hierarchical_pipeline.cc), [`scene/scene_clustering.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/scene_clustering.cc#L46-L168), [`estimators/alignment.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/alignment.cc#L17-L603))
- **`SceneClustering`:** Builds an undirected correspondence-count graph and recursively partitions via binary `METIS_PartGraphKway` (`branching = 2`, stop when $|V| \le \text{leaf\_max\_num\_images } (500) + \text{image\_overlap } (50)$), expanding each child with the `50` heaviest cross-cut neighbor images and propagating the induced subgraph.
- **`HierarchicalPipeline`:** Maps leaf clusters in parallel (descending size, `max_model_overlap = 3`, `init_num_trials = 10`), then merges bottom-up via `MergeAndFilterReconstructions(8.0 px)`.
- **Bidirectional Sim(3) Alignment (`AlignReconstructionsViaReprojections`):** Matches common registered images by name ($\ge 3$), runs 3-pt Umeyama `Sim3d` LO-RANSAC scoring each common image by bidirectional reprojection outlier fraction $r_i = (1 - \text{num\_inliers}/\text{num\_common\_points})^2$ (`min_inlier_observations = 0.3`), copies missing frames/rigs (scaling non-ref `sensor_from_rig` translations by $s$), and merges unambiguous tracks.
- **Experimental `ReconstructionClustererController` ([`scene/reconstruction_clustering.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/reconstruction_clustering.cc#L97-L155)):** Unions frame pairs whose shared `track.Length() > 2` covisibility exceeds $\max(\operatorname{median} - \operatorname{MAD},\; 20.0)$ to split weakly-linked sub-scenes.

---

### 2.5 Global SfM (GLOMAP)

#### Pipeline Boundaries & Multi-Component Orchestration ([`controllers/global_pipeline.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/controllers/global_pipeline.cc#L63-L325), [`sfm/global_mapper.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/global_mapper.cc#L115-L653))
- **Boundaries:** `CalibrateViewGraph` runs upstream (in `AutomaticReconstructionController` or standalone CLI), and `GravityRefiner` runs inside `RotationAveragingPipeline` — neither is invoked inside `GlobalMapper::Solve()`. `GlobalMapper` consumes **gravity priors** during rotation averaging and runs `AlignReconstructionToOrigRigScales` at completion (metric position-prior BA inside `GlobalMapper` is still marked `TODO`).
- **Multi-component mode (`multiple_models = true`, `min_model_size = 3`):** Precomputes rotation covariances once, runs Pass-1 rotation averaging + `10°` edge filtering on each initial connected frame component to split inconsistent subgraphs, and runs `GlobalMapper::Solve()` on each surviving component reusing the precomputed `PoseGraph::Subgraph()`.

#### 1. View-Graph Calibration ([`estimators/view_graph_calibration.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/view_graph_calibration.cc#L55-L484), [`cost_functions/calibration.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/calibration.h#L34-L222))
Calibrates unknown perspective pinhole focal lengths before global SfM (skipping fisheye/spherical):
1. **Prior Cross-Validation:** Validates cameras with `HasPriorFocalLength()` when $> 50\%$ of their pinhole pairs are `CALIBRATED`; upgrades mutual-valid pairs to `CALIBRATED` ($E = K_2^\top F K_1$).
2. **Closed-Form Bougnoux Kruppa Initialization:** Projects pre-calibrated $\tilde{F} = K_2^\top F K_1 / \|\cdot\|_F$ to rank 2 with left null vector $e = u_2$, restricts Kruppa equations $x_1 A_1 + A_0 \sim x_2 B_1 + B_0$ onto $e^\perp$ via $\mathcal{R}(M) = [b_1^\top M b_1,\; b_2^\top M b_2,\; \sqrt{2}\,b_1^\top M b_2]^\top$, and extracts squared ratios $x_1 = -\frac{(B_1 \times B_0)\cdot A_0}{(B_1 \times B_0)\cdot A_1}$ (and symmetrically $x_2$). Accepts per-camera median vote when $\ge 3$ votes exist in $[0.1, 10]$ with quartile spread $p_{75} < 1.2\,p_{25}$.
3. **Smooth Essential-Manifold Ceres Residual (no SVD in inner loop):** Factors $A = K_2^\top F K_1 = D(f_2) G D(f_1)$ with $G = T(\text{pp}_2)^\top F T(\text{pp}_1)$; uses $G$'s constant null vectors $n_L, n_R$ to construct exact closed-form orthonormal complements $P_L(f_2), P_R(f_1)$ and isometric $2\times 2$ core $C(f_1, f_2) = P_L A P_R^\top$ with constant sign $s = \operatorname{sign}(\det C)$:
   $$r(\log f_1, \log f_2) = \frac{1}{\sqrt{2}\,\|C\|_F}\begin{bmatrix} C_{00} - s\,C_{11} \\ C_{01} + s\,C_{10} \end{bmatrix}, \qquad \|r\|_2^2 = \frac{(s_1 - s_2)^2}{2(s_1^2 + s_2^2)} \in [0, \tfrac{1}{2}]$$
   Optimized in two Ceres stages over pairs with $\ge 50$ inliers: **Stage 1** `CauchyLoss(1e-3)` → **Stage 2** `TukeyLoss(1e-2)` (`DENSE_NORMAL_CHOLESKY` if $< 50$ cameras, else `SPARSE_NORMAL_CHOLESKY`). Prunes pairs with $\|r\|_2 > 0.3$ as `DEGENERATE` and re-estimates calibrated relative poses (`max_error = 1.0` px, `min_inliers = 30`).

#### 2. Two-View Rotation Covariance & Gravity Refinement ([`two_view_rotation_covariance.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/two_view_rotation_covariance.cc#L32-L170), [`gravity_refinement.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/gravity_refinement.cc#L56-L247))
- **`EstimateTwoViewRotationCovariance`:** Evaluates analytic Tangent Sampson Jacobian $J_{\text{amb}} \in \mathbb{R}^{N\times 7}$, projects onto the 5-DoF `ProductManifold(EigenQuaternion, Sphere<3>)` tangent space ($J_{\tan} = J_{\text{amb}}\Pi^+$), forms $\Lambda = \sigma_{\text{px}}^{-2} J_{\tan}^\top J_{\tan}$, and Schur-marginalizes translation direction via truncated eigendecomposition pseudoinverse ($\lambda \le 10^{-12}\lambda_{\max}$ dropped): $\Lambda_{RR}^{\text{marg}} = \Lambda_{RR} - \Lambda_{Rt}\Lambda_{tt}^+ \Lambda_{Rt}^\top$ (for panoramic/zero-baseline pairs, accumulates whitened 2D tangent-plane alignment information directly). Inverts via eigendecomposition, capping poorly constrained axes at $\sigma_{\max} = 60^\circ$ and flooring variances at $10^{-5} v_{\max}$ for `float` storage.
- **`GravityRefiner`:** Compares each gravity-equipped edge's $R_{\text{rel}} = R_{g_j}^\top R_{ji} R_{g_i}$ against its yaw-only part $R_y(\operatorname{AngleAxis}(R_{\text{rel}})_y)$. Flags frames with $\ge 7$ neighbors and $\ge 50\%$ angular errors $> 1.0^\circ$, transfers neighbor gravities into frame $f$, and solves on $S^2$ (`SphereManifold<3>`) via Ceres `ArctanLoss(1 - cos(1°))`, accepting iff $< 50\%$ neighbors exceed $2.0^\circ$.

#### 3. Two-Pass Rotation Averaging ([`rotation_averaging.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/rotation_averaging.cc), [`rotation_averaging_l1_irls.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/rotation_averaging_l1_irls.cc), [`rotation_averaging_ceres.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/rotation_averaging_ceres.cc), [`optim/least_absolute_deviations.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/optim/least_absolute_deviations.cc))
- **Initialization & Rig Handling:** Maximum Spanning Tree weighted by `num_matches` (or $-\log\max(\operatorname{tr}\Sigma_{21}, 10^{-12})$ for covariance mode, with fixed rig prior edges at `max_weight + 1`). If any rig has unknown `cam_from_rig`, expands sensors into singletons, solves, averages `cam_from_rig`/`rig_from_world` via `AverageQuaternions`, and re-solves on the coupled rig graph. Pass 1 solves all frames, prunes edges $> 10^\circ$, extracts LCC; Pass 2 re-solves on surviving registered frames.
- **Backend A — `L1_IRLS` (default, Chatterjee–Govindu):** Supports mixed 1-DoF yaw (gravity-aligned frames, stratified 1-DoF subset solve when $0 < |E_{\text{grav}}| \le 0.95|E|$) and 3-DoF $\mathfrak{so}(3)$ frames.
  - *Phase 1 (ADMM LAD):* Up to `5` outer relinearizations solving $\min_{\Delta x} \|W(A\Delta x - b)\|_1$ via Boyd's ADMM (`rho = 1.0`, `10 → 100` inner iters) with `SparseCholeskyWithFallbackSolver` (`CholmodSupernodalLLT` → `SimplicialLDLT` fallback, Tikhonov ridge `1e-9`).
  - *Phase 2 (IRLS):* Up to `100` iterations with Geman–McClure weights $w_e = \frac{\sigma^2}{(e^2 + \sigma^2)^2}$ ($\sigma = 5.0^\circ$; or `HALF_NORM` $(e^2)^{-3/4}$), converging at average step $< 0.001$ rad.
- **Backend B — `CERES`:** Minimizes right-perturbation $r = \operatorname{AngleAxis}(q_{21,\text{prior}}^* q_{s_2,r_2} q_{r_2,w} q_{r_1,w}^* q_{s_1,r_1}^*)$ on `EigenQuaternionManifold` (`SPARSE_NORMAL_CHOLESKY`, `max 100` iters). Supports `UNIFORM` (`CAUCHY`, $0.5^\circ$), `INLIER_MATCH_COUNT`, and `COVARIANCE` (floors $\tilde{\Sigma}_{21} = \Sigma_{21} + (0.02^\circ)^2 I_3$, whitens via $L^\top$, `loss_scale = 3.0` stddevs). Runs a `5`-iteration `HUBER(0.5°)` warm-start first — forcing `UNIFORM` unwhitened residuals during warm-start under `COVARIANCE` mode so confidently wrong symmetric pairs cannot hijack early iterations.

#### 4. Track Establishment, BATA Global Positioning & Two-Stage Iterative BA ([`global_mapper.cc:176-539`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/global_mapper.cc#L176-L539), [`estimators/global_positioning.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/global_positioning.cc#L158-L526))
1. **`EstablishTracks`:** Runs `UnionFind` over valid pose-graph edges, discards any component where two observations in the *same* image are $> 10.0$ px apart, enforces `3..100` unique views per track, sorts descending by track length, and adds tracks greedily until caps are satisfied.
2. **`GlobalPositioner` (BATA, Zhuang et al. CVPR 2018):**
   - Adds **only camera-to-point ray residuals** (no camera-to-camera translation edges; exposes `Problem()` hooks for external priors). With world unit ray $d_{ij} = R_{c_i, w}^\top \hat{r}_{ij}$, frame center $C_i$, point $X_j$, and per-observation inverse-distance scale $s_{ij} \ge 10^{-5}$:
     $$r_{ij}(C_i, X_j, s_{ij}) = d_{ij} - s_{ij}(X_j - C_i) \in \mathbb{R}^3$$
     (extended cleanly with $R_{c_i,w}^\top t_{c_i,r_i}$ or variable rig offset $-R_{r_i,w}^\top c_{s,r}$ for non-reference rig sensors, plus optional experimental pixel-Jacobian covariance whitening).
   - Randomly initializes $C_i, X_j \sim \mathcal{U}[-100, 100]^3$ and $s_{ij} = 1.0$; fixes only the **first active scale** (no camera center fixed); optimizes with `HuberLoss(0.1 rad)` (uncalibrated cameras weighted `0.5`) via `SPARSE_SCHUR` (CUDA/cuDSS if $\ge 50$ images) with 3-group Schur ordering: **Group 0** = `scales_`, **Group 1** = `points3D`, **Group 2** = `frame_centers_` & `cams_in_rig_`.
   - Followed by 4-pass filtering (`2°` angular → `1°` angular on calibrated cameras → `1°` tri angle → `0.1` normalized error) and `Normalize()`.
3. **Two-Stage Iterative BA (`ba_num_iterations = 3`):** Each round runs **Stage 4a** fixed-rotation BA (`constant_rig_from_world_rotation = true`, forcing Ceres if Caspar selected) → **Stage 4b** full joint BA (`HUBER`, `min_track_length = 3`, `SPARSE_SCHUR`, `max 200` iters) → `Normalize()` → progressive normalized-error filtering (`3e-2 → 2e-2 → 1e-2`, breaking early once `< 0.1%` points are filtered across remaining levels).
4. **Retriangulation & Structure Refinement:** Clears all 3D points, re-triangulates all registered images via `IncrementalMapper`, runs up to `5` rounds of **structure-only** `IterativeGlobalRefinement` (`TRIVIAL` loss, all poses/intrinsics/rigs frozen), then runs **two** final alternating `filter(1e-2)` + full-BA passes + `Normalize()` + pixel error update.

---

### 2.6 Bundle Adjustment (Ceres & Caspar), Covariance Estimation & IMU Preintegration

#### Ceres `DefaultBundleAdjuster` ([`bundle_adjustment_ceres.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/bundle_adjustment_ceres.cc), [`cost_functions/reprojection_error.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/reprojection_error.h), [`pose_prior.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/pose_prior.h), [`ceres_loss_function.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/ceres_loss_function.cc))
- **Parameter Blocks & Manifolds:** 3D points (`3`), `rig_from_world` (`7`: `ProductManifold(EigenQuaternionManifold, EuclideanManifold<3>)`, or `SubsetManifold(7, {0,1,2,3})` for fixed rotation), non-ref `sensor_from_rig` (`7`, auto-frozen if the rig's reference sensor is absent from the problem), and camera params (with metadata and disabled groups frozen via `SubsetManifold`). Partially observed 3D points (`track.Length() > num_observations`) are held constant.
- **Analytic Reprojection & Seam Wrapping:** Uses `AnalyticalReprojErrorCostFunction` / `AnalyticalReprojErrorConstantPoseCostFunction` for all 19 camera models (`QuaternionRotatePointWithJac` chained with `ImgFromCamWithJac`, zeroing residuals/Jacobians on invalid projections; AutoDiff for variable non-ref rig extrinsics). For `Equirectangular`, wraps horizontal residual $r_x \leftarrow r_x - W\lfloor r_x/W + 0.5\rfloor \in [-W/2, W/2)$.
- **Losses & Free-Gauge Damping Floor:** Supports `TRIVIAL`, `SOFT_L1`, `CAUCHY`, `HUBER`, and overflow-safe `GEMAN_MCCLURE` ($\rho(s) = \frac{c s}{c + s}$, $c = a^2$). Free-gauge BA is supported directly without automatic 2-frame gauge fixing by capping **`max_trust_region_radius = 1e8`**, enforcing a minimum LM diagonal damping floor that prevents Cholesky collapse on low-parallax / unanchored scenes.
- **Auto Solver Selection (`CreateSolverOptions`, [`bundle_adjustment_ceres.cc:84-199`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/bundle_adjustment_ceres.cc#L84-L199)):**

| Regime | CPU Threshold | GPU Threshold (`>= 50` imgs, CUDA/cuDSS) | Linear Solver |
| :--- | :---: | :---: | :--- |
| Direct Dense | `<= 50` imgs | `<= 200` imgs | `DENSE_SCHUR` |
| Direct Sparse | `<= 1000` imgs | `<= 4000` imgs | `SPARSE_SCHUR` |
| Iterative | `> 1000` imgs | `> 4000` imgs | `ITERATIVE_SCHUR` + `SCHUR_JACOBI` |

  CPU multithreading stays at `1` thread below `50,000` residuals; `SolveWithGpuFallback` automatically retries on CPU on CUDA/non-numeric failures.
- **Metric Pose Priors & Whitening ([`pose_prior.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/pose_prior.h), [`utils.h:101-296`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/cost_functions/utils.h#L101-L296)):**
  - Converts WGS84→ENU, aligns via `Sim3d` RANSAC (`AlignReconstructionToPosePriors`, auto threshold $\sqrt{\chi^2_{0.95, 3}\cdot\operatorname{median}(\operatorname{tr}\Sigma_i/3)}$), sets `has_metric_scale_ = true`, and wraps both problem construction and `Solve()` in **`Normalize(fixed_scale=true)` + RAII `RestoreMetricGuard`** to prevent precision loss at large UTM/ECEF offsets while preserving metric scale.
  - Whitens residuals & Jacobians via `CovarianceWeightedCostFunction` using left square-root information $W = L^\top$ ($\Sigma^{-1} = L L^\top$), with 3-DoF Cauchy loss scaled at $\sqrt{\chi^2_{0.95, 3}} \approx 2.795$. Also provides `AbsolutePosePriorCostFunctor` (`<6, 7>`), `RelativePosePriorCostFunctor` (`<6, 7, 7>`), and `Point3DAlignmentCostFunctor` (`<3, 3, 8>`, log-scale `Sim3d`).

#### Experimental Caspar GPU BA ([`bundle_adjustment_caspar.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/bundle_adjustment_caspar.cc), [`caspar_model_adapter.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/caspar/caspar_model_adapter.h))
- Code-generated CUDA matrix-free **block-Jacobi PCG-LM** (`SymForce-Caspar`, `solver_iter_max = 200`, `pcg_iter_max = 20`, Nielsen damping update, `diag_min = 1e-8` in `f64` / `1e-6` in `f32`).
- Dispatches each observation across **$15$ (`2^4 - 1`) `FactorVariant` specializations** indexed by `(pose_var, focal_and_extra_var, pp_var, pt_var)` — 4 merged-calibration `V4` variants (saving a CUDA 48 KB shared-memory slot) and 11 split-calibration `V2` variants, sorted camera-first for `f32` summation accuracy. Currently supports `SIMPLE_RADIAL` and `PINHOLE` only; forbids position priors, variable `sensor_from_rig`, and fixed-rotation mode.

#### BA Covariance Estimation ([`estimators/covariance.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/covariance.cc#L13-L329))
- Requires a gauge-fixed, non-normalized Ceres BA problem (`damping = 1e-8`).
- **Two-stage Schur elimination:** Evaluates $J = [J_a\;\; J_p]$ in tangent coordinates (`[poses, others, points]`), inverts block-diagonal $\tilde{H}_{pp,i} = H_{pp,i} + \lambda I$ via dense `LLT` (yielding pose-conditioned point covariances $\Sigma_{p_i | a} = \tilde{H}_{pp,i}^{-1}$), forms $S = H_{aa} - H_{ap}\tilde{H}_{pp}^{-1}H_{pa}$, and optionally Schur-eliminates `other` blocks (`SimplicialLLT`).
- **Factorization & Relative-Pose Extraction:** Factors $P S P^\top = L D L^\top$ (`SimplicialLDLT`, rejecting gauge-deficient graphs if any pivot $D_i \le 10^{-6}$), computes dense $L_{\text{inv}} = D^{-1/2} L^{-1} P$ so $S^{-1} = L_{\text{inv}}^\top L_{\text{inv}}$, and extracts pose/cross covariances by slicing columns. `GetCam2CovFromCam1` converts Ceres tangent coordinates (half-angle quaternion + additive translation) to **left-SE(3) full-angle coordinates** on $L_{\text{inv}}$ **before squaring** so shared global uncertainty cancels cleanly:
  $$C_{\text{ceres}\to\text{se3}} = \begin{bmatrix} 2 I_3 & 0 \\ 2[t_{2w}]_\times & I_3 \end{bmatrix}, \quad L_{\text{rel}} = \left(L_{\text{inv}}[:, 2] - L_{\text{inv}}[:, 1]\operatorname{diag}(R_{21}, R_{21})^\top\right) C_{\text{ceres}\to\text{se3}}^\top, \quad \Sigma_{21} = L_{\text{rel}}^\top L_{\text{rel}}$$

#### IMU Preintegration & Inertial Factors ([`inertial/preintegration.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/inertial/preintegration.cc#L28-L631), [`preintegration_cost.h`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/inertial/preintegration_cost.h))
- **Conventions:** Left-multiply integration ($\Delta R_{k+1} = \operatorname{Exp}(-\omega\Delta t)\Delta R_k$, $\Delta R = R_{BW_j} R_{WB_i}$) with right-perturbation rotation errors and bias Jacobians over 15-D state $[\phi, \delta p, \delta v, \delta b_g, \delta b_a]$. Boundary samples are linearly interpolated; saturated endpoints ($\|\cdot\|_\infty > \text{saturation\_max}$) inflate noise density by **$100\times$**.
- **Integrators:**
  - `MidpointImuIntegrator` (Forster et al. TRO 2016): fast discrete updates ($\Delta p \mathrel{+}= \Delta v\Delta t + \frac{1}{2}R_s^\top a\Delta t^2$, $P \leftarrow A P A^\top + Q_d$).
  - `Rk4ImuIntegrator` (default, Eckenhoff et al. IJRR 2019): exact closed-form rotation integrals $H_p = R_{\text{int}}(\frac{1}{2}\Delta t^2 I + f_1[\omega]_\times + f_2[\omega]_\times^2)$ and $H_v = R_{\text{int}}(\Delta t I + f_3[\omega]_\times + f_4[\omega]_\times^2)$ (Taylor fallbacks for $\|\omega\|\Delta t < 10^{-4}$), analytical bias Jacobians, and 4-stage RK4 integration of the continuous-time $15\times 15$ covariance ODE $\dot{P} = F P + P F^\top + G Q_c G^\top$.
- **Spectral Whitening & Live Reintegration:** `Finalize(max_condition_number)` computes `SelfAdjointEigenSolver` on $P$, clamps eigenvalues to $\tilde{\lambda}_i = \max(\lambda_i, \lambda_{\max}/\kappa_{\max})$, and sets $\text{sqrt\_info} = \tilde{D}^{-1/2} V^\top$. `ImuReintegrationCallback` (`ceres::IterationCallback`) reintegrates in-place during BA whenever $\|\Delta b_g\|\Delta t > 10^{-4}$ or $\|\Delta b_a\|\Delta t > 10^{-4}$.
- **Four Ceres Cost Functors (15-D whitened residuals):** Fixed-gravity (`[7, 9, 7, 9]`) and visual-centric (`[1, 3, 7, 7, 9, 7, 9]` adding `log_scale`, `SphereManifold<3>` gravity direction, and `imu_from_cam` for post-hoc VIO in arbitrary SfM frames), each with both AutoDiff and hand-derived Analytical implementations.

---

### 2.7 Dense MVS: Undistortion, PatchMatch Stereo & Stereo Fusion

#### Camera Undistortion & MVS Workspace ([`image/undistortion.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/image/undistortion.cc#L33-L476), [`mvs/model.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/model.cc#L92-L282))
- **`UndistortCamera`:** Converts perspective models to `PINHOLE`, applies ROI crop, and traces all 4 image borders analytically (no binary search) to compute `min_scale` (`blank_pixels = 1`, all distorted pixels kept) and `max_scale` (`blank_pixels = 0`, no blank border), blending harmonically via $s = \operatorname{clamp}(1 / (s_{\min} b + s_{\max}(1-b)), 0.2, 2.0)$ while keeping $(f_x, f_y)$ fixed and rescaling $(W, H, c_x, c_y)$. Spherical cameras are pass-through/rescaled only (no panoramic cubemap undistorter). `RectifyStereoCameras` splits $R_{21}$ symmetrically ($R_2 = \exp(-\frac{1}{2}\log R_{21})$) and outputs reprojection matrix $Q$.
- **MVS Model Initialization:** `ComputeDepthRanges()` collects positive sparse 3D point depths per view and stretches the 1st–99th percentiles by $\pm 25\%$: $[z_{\min}, z_{\max}] = [0.75\,Q_{0.01}(z),\; 1.25\,Q_{0.99}(z)]$. `GetMaxOverlappingImages` selects top-$N$ views (`20` for PatchMatch, `50` for fusion) by shared sparse point count whose 75th-percentile triangulation angle meets threshold.

#### PatchMatch Stereo (Schönberger et al. ECCV 2016, [`mvs/patch_match.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match.cc#L140-L415), [`mvs/patch_match_cuda.cu`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match_cuda.cu))
1. **Two-Pass Multi-GPU Architecture:** Pass 1 (photometric only, random init, unfiltered) → `*.photometric.bin`; Pass 2 (initialized from Pass-1 depth/normals, geometric consistency + inline filtering enabled) → `*.geometric.bin`. Shifts $(c_x, c_y)$ by $-0.5$ so integer `(col, row)` indices address pixel centers directly.
2. **Hypothesis Parameterization & Propagation ([`patch_match_cuda.cu:75-224, 1106-1174`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match_cuda.cu#L75-L224)):**
   - Per pixel $l$: optical-axis depth $z_l \in [z_{\min}, z_{\max}]$, camera-frame front-facing normal $\mathbf{n}_l \in \mathbb{S}^2$ ($\mathbf{n}_l^\top \mathbf{v}_l < 0$), and per-source view-selection probabilities $\theta_l^m \in [0, 1]$ (init `0.5`).
   - Tests **$5$ candidates** per pixel: current $(z, \mathbf{n})$, propagated neighbor $(z_1 \frac{n_y y_1 + n_z}{n_y y_2 + n_z}, \mathbf{n}_{\text{prev}})$, random $(z', \mathbf{n}')$, and cross-combinations $(z, \mathbf{n}')$, $(z', \mathbf{n})$, with exponentially decaying perturbation $\varepsilon(t, s) = 2^{-(t + s/4)}$ over `num_iterations = 5`, sweeps $s \in \{0..3\}$.
3. **Plane-Induced Homography & Bilaterally Weighted NCC ([`patch_match_cuda.cu:259-330, 515-597`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match_cuda.cu#L259-L330)):**
   $$H_{lm} = \mathbf{K}_m\!\left(\mathbf{R} + \frac{\mathbf{T}\mathbf{n}_l^\top}{z_l\,\mathbf{n}_l^\top \mathbf{v}_l}\right)\mathbf{K}_{\text{ref}}^{-1}, \qquad w(\Delta r, \Delta c) = \exp\!\left(-\frac{\Delta r^2 + \Delta c^2}{2\sigma_x^2} - \frac{\Delta I_{\text{ref}}^2}{2\sigma_c^2}\right)$$
   with defaults `window_radius = 5` ($11\times 11$ patch, `window_step = 1`), $\sigma_x = 5.0$, $\sigma_c = 0.2$; reference moments precomputed once in `GpuMatRefImage::Filter`. Photometric cost $m_{lm} = \operatorname{clamp}(1 - \operatorname{NCC}_w, 0, 2)$ (`2.0` if $\operatorname{Var} < 10^{-5}$).
4. **Geometric Consistency ([`patch_match_cuda.cu:606-668`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match_cuda.cu#L606-L668)):** Forward-projects $\mathbf{X}_l$ into source $m$, reads $z_m = D_m(c_m, r_m)$, back-projects into reference view to $(\hat{c}, \hat{r})$, and computes clamped reprojection error $\psi_{lm} = \min(3.0, \|(c, r) - (\hat{c}, \hat{r})\|_2)$ (`3.0` if $z_m = 0$). Combined matching cost: $c_{lm} = m_{lm} + 0.3\,\psi_{lm}$.
5. **1D Column HMM View Selection, Geometric Priors & 90° CCW Rotation Sweeps ([`patch_match_cuda.cu:695-830, 1020-1255, 1893-1953`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match_cuda.cu#L695-L830)):**
   - Binary visibility state $Z_l^m \in \{0, 1\}$ along each column with stay probability $\gamma = 0.99999$, occluded emission $P(m \mid 0) = 0.5$, and truncated-Gaussian visible emission $P(m \mid 1) \propto \exp(-m^2 / (2\sigma_{\text{ncc}}^2))$ ($\sigma_{\text{ncc}} = 0.6$). Runs backward pass $\beta_l^m$ bottom-to-top and forward pass $\alpha_l^m$ top-to-bottom, blending posterior $\theta_l^m = w_p\theta_{\text{prev}} + (1 - w_p)\theta_{\text{curr}}$ linearly across sweeps ($w_p = \frac{4t + s}{4T}$).
   - Modulates selection probabilities by triangulation angle ($P_{\text{tri}}$, $\alpha_0 = 1^\circ$), incident normal angle ($P_{\text{inc}} = \exp(-(1 - \max(0, \cos\phi))^2 / (2\cdot 0.9^2))$), and warped patch area ratio ($P_{\text{res}} = \min(A_{\text{src}}/A_{\text{ref}}, A_{\text{ref}}/A_{\text{src}})$), sampling `num_samples = 15` source views via CDF to pick the minimum-cost candidate.
   - Executes all 4 sweep directions using a single `SweepFromTopToBottom` kernel (`32` threads/block, 1 column/thread) followed by **90° CCW GPU buffer rotation** (`CudaRotateKernel`, rotating normals via $(n_y, -n_x, n_z)$ and precomputed rotated `K`/`poses_texture_[0..3]`).
6. **Inline Final-Sweep Filtering ([`patch_match_cuda.cu:1257-1329`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/patch_match_cuda.cu#L1257-L1329)):** Keeps pixel iff at least `filter_min_num_consistent = 2` source views satisfy: triangulation angle $\ge 3.0^\circ$, $\cos\phi > 0$, $\theta_l^m \ge P_{\text{NCC}}(1 - 0.1)$, and (Pass 2) $\psi_{lm} \le 1.0$ px; else zeroes depth and normal.

#### Stereo Fusion ([`mvs/fusion.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/fusion.cc#L25-L610))
- Processes images in greedy maximum-overlap order (maximizing cache locality; `use_cache = true` forces single-threaded LRU, `false` eagerly loads all views and runs multi-threaded in `10`-row blocks with lock-free atomic visited masks). Note: `StereoFusion` uses depth/normal maps + `overlapping_images_` directly, **not** `ConsistencyGraph` files.
- **Root-Anchored DFS (`max_traversal_depth = 100`, `check_num_images = 50`):** Uses a LIFO stack starting at pixel `(i, r, c)`. Every visited neighbor pixel must agree with the **root** 3D point $\mathbf{X}_{\text{ref}}$ and world normal $\mathbf{n}_{\text{ref}}$ within:
  - Relative depth $|p_z - z| / z \le 1\%$ (`max_depth_error = 0.01`)
  - Reprojection error $\le 2.0$ px (`max_reproj_error = 2.0`)
  - World normal angle $\le 10.0^\circ$ (`max_normal_error = 10.0°`)
- **Median Fusion (not weighted average):** When support reaches `min_num_pixels = 5` (capped at `10,000`), emits coordinate-wise **median** position $\bar{\mathbf{X}}$, normalized coordinate-wise **median** normal $\bar{\mathbf{n}}$, and **median** RGB color to `fused.ply`, plus binary `fused.ply.vis` storing per-point `uint32` MVS model image indices.

---

### 2.8 Surface Meshing, QEM Simplification & Multi-View Texture Mapping

1. **Screened Poisson ([`mvs/poisson_meshing.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/poisson_meshing.cc#L81-L130)):** Wraps vendored Kazhdan–Hoppe `PoissonRecon` (`depth = 13`, `point_weight = 1.0`, `color = true`) + in-place `SurfaceTrimmer` (`trim = 10.0` density cutoff).
2. **Visibility-Guided 3D Delaunay Graph-Cut (Labatut–Pons–Keriven CGF 2009, [`mvs/delaunay_meshing.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/delaunay_meshing.cc#L194-L957)):**
   - Gated on `CGAL`; subsamples shuffled points into `CGAL::Delaunay_triangulation_3`, skipping redundant points within `max_proj_dist = 20.0` px and `max_depth_dist = 5%` of all 4 vertices of their containing tetrahedron.
   - Edge scale $\sigma_d = \sqrt{Q_{25}(\|e\|^2)}$; visibility confidence $\alpha(v) = 1 - \exp(-v^2 / (2\sigma_v^2))$ ($\sigma_v = 3.0$) and facet distance decay $w_d(d^2) = 1 - \exp(-d^2 / (2\sigma_d^2))$.
   - Parallel ray casting from $\mathbf{C} \to \mathbf{X} - \epsilon_r\hat{\mathbf{d}}$ adds source weight $w_S(c_{\text{cam}}) \mathrel{+}= \alpha$ and directed facet weights $w_{\text{ray}}(f) \mathrel{+}= \alpha w_d$; behind-surface extension to $\mathbf{X} + \epsilon_r\hat{\mathbf{d}}$ adds sink weight $w_T(c_{\text{behind}}) \mathrel{+}= \alpha$.
   - Adds symmetric Labatut facet quality penalty $w_{\text{shape}}(f) = \lambda_q(1 - \min(\cos\phi_f, \cos\phi_{\bar{f}}))$ ($\lambda_q = 1.0$) to both directions, solves via `boost::boykov_kolmogorov_max_flow`, extracts source→sink facets, and discards outlier triangles with longest edge $> 25.0 \times Q_{95}$ (**no Laplacian smoothing**).
3. **Advancing Front ([`mvs/advancing_front_meshing.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/advancing_front_meshing.cc#L75-L799)):** CGAL $\ge 6.0$ `Advancing_front_surface_reconstruction` (`max_edge_length = 1.0`), supporting Delaunay ray pre-filtering or AABB-tree post-filtering (`visibility_filtering_max_intersections = 10`, `ray_trim_offset = 0.1`) and parallel 3D spatial blocking (`block_overlap = 0.2`).
4. **QEM Mesh Simplification (Garland–Heckbert, [`mvs/mesh_simplification.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/mesh_simplification.cc#L92-L514)):**
   - Accumulates plane quadrics $Q_f = \mathbf{p}\mathbf{p}^\top$ per vertex and adds perpendicular boundary-preservation planes weighted by `boundary_weight = 1000.0` on 1-face edges.
   - Edge-only lazy min-heap (`target_face_ratio = 0.1`, optional `max_error`), closed-form $4\times 4$ optimal collapse when $|\det A| > 10^{-12}$ (else best of endpoints/midpoint), **face-flip guard** ($\mathbf{n}_{\text{old}}^\top \mathbf{n}_{\text{new}} < 0$ rejected), and segment-projected vertex color interpolation.
5. **Multi-View Texture Mapping (Waechter–Moehrle–Goesele ECCV 2014, [`mvs/texture_mapping.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/texture_mapping.cc#L118-L1160)):**
   - Per face, filters views by $\mathbf{n}_f^\top\hat{\mathbf{v}} \ge 0.1$, all 3 vertices in front ($z > 0$), $\ge 3$ vertices in bounds, and CGAL `AABB_tree` ray-occlusion testing; picks argmax **projected 2D triangle area** and runs `3` iterations of neighbor majority smoothing.
   - Extracts same-view connected face regions, shelf-packs padded bounding boxes (`padding = 2` px) into a power-of-2 atlas, bakes bilinearly sampled textures, and runs **global additive seam leveling** via one `Eigen::SimplicialLDLT` factorization per RGB channel:
     $$\min_{\mathbf{g}} \sum_{(l, r, v) \in \text{seams}} \left((I_l(v) + g_l) - (I_r(v) + g_r)\right)^2 + \beta \sum_k g_k^2 \qquad (\beta = 0.1)$$
     interpolating per-vertex offsets barycentrically across faces, followed by `5`-px multi-source BFS gutter dilation.

---

### 2.9 Actionable Takeaways for PocketScan

Since PocketScan runs on Android NDK (C++20, Eigen 3.4, Open3D mobile TSDF, LiteRT monocular depth, ARCore VIO, and BSD-only `g2o`), COLMAP fits into PocketScan in **two high-leverage ways**:

1. **Host-Side Evaluation & Ground-Truth Pipeline:** Run `pycolmap` offline on captured scenes in `data/` (already wired in `scripts/benchmark/sfm/`) to generate metric-aligned camera poses and sparse/dense reference geometry for benchmarking `PoseGraphOptimizer` and `ReconstructionPipeline`.
2. **Algorithms & Numerical Patterns Worth Porting Selectively:**
   - **Pixel-Unit Tangent Sampson Error & Closed-Form Unprojection Jacobian (from [`runtime.h:354-375`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sensor/models/runtime.h#L354-L375) & [`essential_matrix.cc:154-171`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/geometry/essential_matrix.cc#L154-L171)):** Exact pixel-space epipolar residuals + `H`-vs-`E` degeneracy check (`max_H_inlier_ratio = 0.8`) and DEGENSAC plane-and-parallax check cleanly guard `PoseGraphOptimizer`'s SIFT-RANSAC loop closures against pure-rotation / planar-wall (`table2`, `piano`) false positives.
   - **Fine-Heavy Spatial Visibility Pyramid & Submodular Tile Pruning (from [`visibility_pyramid.cc:12-79`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/visibility_pyramid.cc#L12-L79) & [`reconstruction_pruning.cc:14-142`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/scene/reconstruction_pruning.cc#L14-L142)):** A lightweight $8\times 8$ tile coverage-gain filter ($\Delta = 1/\sqrt{1+k} - 1/\sqrt{2+k}$) or 6-level pyramid prevents dense texture clusters from dominating `MetricDepthAligner`'s IRLS / tilt solve or `PoseGraphOptimizer`'s ICP/SIFT correspondences.
   - **Numerical Stability, Two-Stage BA & Covariance Math (from [`bundle_adjustment_ceres.cc`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/bundle_adjustment_ceres.cc#L72-L78), [`global_mapper.cc:385-472`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/sfm/global_mapper.cc#L385-L472), & [`covariance.cc:156-303`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/estimators/covariance.cc#L156-L303)):** Scene centering (`Normalize(fixed_scale=true)` + RAII restore), minimum LM diagonal damping floor, two-stage optimization (fixed rotations first, then full joint BA), $\sqrt{\chi^2_{0.95, 3}} = 2.795$ robust prior scaling, `Cholmod`/`SimplicialLDLT` fallback, and condition-number clamping (`PreintegratedImuData::Finalize`) transfer directly into PocketScan's `g2o` solver.
   - **Root-Anchored Multi-View Consistency & Median Fusion (from [`mvs/fusion.cc:436-568`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/fusion.cc#L436-L568)):** Combining relative depth error (`1%`), pixel reprojection (`2 px`), and surface normal agreement (`10°`) — plus median aggregation over consistent views — is a direct blueprint for tightening `TsdfVolumeManager`'s multi-view consistency filter against monocular depth outliers.
   - **Boundary-Weighted QEM & Global Seam-Leveled Texturing (from [`mesh_simplification.cc:305-349`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/mesh_simplification.cc#L305-L349) & [`texture_mapping.cc:736-968`](file:///home/kiddos/projects/android/PocketScan/reference/colmap/src/colmap/mvs/texture_mapping.cc#L736-L968)):** Adding perpendicular boundary-preservation planes ($w_{\text{boundary}} = 1000$) and face-flip checks to `TsdfVolumeManager`'s quadric decimation preserves open mesh silhouettes, while Waechter's single-factorization `Eigen::SimplicialLDLT` additive seam leveling is lightweight enough to support future UV-textured `.glb` export on mobile.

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

---

## Part 4: AliceVision Architecture & 3D Reconstruction Pipeline Notes

**Reference Repository:** [`reference/alicevision`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision) (`v3.4.0-develop`, commit `ef5d42bf3`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/pose_graph_optimizer.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/tsdf_volume_manager.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/tsdf_volume_manager.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](file:///home/kiddos/projects/android/PocketScan/app/src/main/cpp/include/reconstruction_pipeline.h)

### 4.1 Overview, Licensing, Dependencies & Pipeline Architecture

AliceVision is a C++20 photogrammetric 3D reconstruction framework (backing the Meshroom node-graph UI) unifying an **openMVG + libmv**-derived Structure-from-Motion (SfM) engine with a **CMPMVS** (Jancosek & Pajdla, CTU Prague)-derived Multi-View Stereo (MVS), Delaunay Graph-Cut meshing, normal-filtering denoising, and multi-band texturing pipeline.

#### Licensing & Build Footprint ([`COPYING.md`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/COPYING.md), [`src/CMakeLists.txt`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/CMakeLists.txt))
- **License:** **MPL-2.0** core (with MIT portions in `multiview`/`robustEstimation` from `libmv`, BSD-2-Clause `matching/kvld`, and `EIGEN_MPL2_ONLY`).
- **Required dependencies:** C++20 (`CMake >= 3.30`), Boost ≥ 1.76 (including BGL for Boykov-Kolmogorov max-flow), Eigen3, OpenEXR ≥ 2.5, OpenImageIO ≥ 3.0, Assimp, internal `nonFree/vlsift`.
- **SfM dependencies (`ALICEVISION_BUILD_SFM=ON`):** Ceres Solver (`SuiteSparse` / `AccelerateSparse`), FLANN + LZ4, Nanoflann, CoinUtils + Clp + Osi (LP solvers), LEMON (graph/BFS/Union-Find).
- **MVS dependencies (`ALICEVISION_BUILD_MVS=ON`):** Geogram (`BDEL` 3D Delaunay, `ABF`/`LSCM` UV unwrapping, CVT remeshing), OpenMesh (QEM decimation), internal `MeshSDFilter` (Static/Dynamic normal denoising).
- **GPU Backends (`ALICEVISION_DEPTHMAP_BACKEND`):**
  - **CUDA** (`src/aliceVision/depthMap/`): default on Linux/Windows; uses `cudaMipmappedArray_t` hardware trilinear `fp16` textures and `__constant__` memory (`100` camera param slots).
  - **SYCL** (`src/aliceVision/depthMap_sycl/`): AdaptiveCpp (`ACPP_TARGETS=generic`) portable CPU/NVIDIA/AMD/Intel backend with identical math, software trilinear mipmaps over flat pitched buffers, and no 100-camera constant-memory cap.
- **Optional modules:** PopSift (CUDA SIFT), CCTag / AprilTag, OpenCV, ONNXRuntime, Embree 4, Alembic, USD, LiDAR (`E57Format`), HDR, Panorama, Photometric Stereo.

> **Android NDK Implication:** Like COLMAP, AliceVision's full dependency tree (Boost, Ceres + SuiteSparse, OpenImageIO/OpenEXR, Clp/Osi, Geogram, OpenMesh, CUDA/SYCL) prevents direct linking into `libpocketscan.so`. However, its **mathematical formulations**—notably A-Contrario RANSAC, camera-frame SE(3) BA manifolds, covisibility Local BA with focal-stability graph cutting, occlusion-robust 2nd-best SGM cost fusion, color-guided depth refinement, Delaunay Graph-Cut visibility carving, and Static/Dynamic normal denoising—are clean blueprints for selective C++20 porting.

#### Standard 18-Node Photogrammetry Pipeline ([`meshroom/photogrammetry.mgt`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/meshroom/photogrammetry.mgt#L2520-L2746))
```
CameraInit → FeatureExtraction → ImageMatching → FeatureMatching
  → TracksBuilding → RelativePoseEstimating → SfMBootStrapping → SfMExpanding
  → SfMTransform → SfMColorizing → IntrinsicsTransforming → ExportImages
  → DepthMap (SGM + Refine) → DepthMapFilter → Meshing (FuseCut)
  → MeshFiltering (Clean + Bi-Laplacian) → Texturing (UV + Multi-Band) → CopyFiles
```
*(Legacy single-node `IncrementalSfM` / `GlobalSfM` + `PrepareDenseScene` executables also remain in [`src/software/pipeline/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/software/pipeline/).)*

---

### 4.2 Core Data Model, Coordinate Conventions & Camera / Distortion Mathematics

#### Rigid Poses & Rig Composition ([`Pose3.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/geometry/Pose3.hpp#L18-L92), [`SfMData.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfmData/SfMData.hpp#L518-L533), [`CameraPose.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfmData/CameraPose.hpp#L122-L137))
- **`geometry::Pose3`** stores the **world-to-camera** rigid transform in CV coordinates ($+X$ right, $+Y$ down, $+Z$ forward) parameterized by rotation $R = {^c R_w} \in SO(3)$ and world camera center $\mathbf{C} = {^w\mathbf{c}}$:
  $$T_{cw} = \begin{bmatrix} R & \mathbf{t} \\ \mathbf{0}^\top & 1 \end{bmatrix}, \qquad \mathbf{t} = -R\,\mathbf{C}, \qquad P(\mathbf{X}) = R(\mathbf{X} - \mathbf{C}) = R\mathbf{X} + \mathbf{t}$$
  with depth $z = (R(\mathbf{X} - \mathbf{C}))_z$, inverse $T_{wc} = \text{Pose3}(R^\top, \mathbf{t})$, and similarity action $\mathbf{X}' = S R_s \mathbf{X} + \mathbf{t}_s \implies (R', \mathbf{C}') = (R R_s^\top,\; S R_s \mathbf{C} + \mathbf{t}_s)$.
- **`CameraPose`** encodes 6-DoF estimator state as $[\boldsymbol{\theta}^\top, \mathbf{C}^\top]$ ($R = \exp([\boldsymbol{\theta}]_\times)$ and **camera center** $\mathbf{C}$, not $\mathbf{t}$).
- **Multi-camera Rigs ([`Rig.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfmData/Rig.hpp#L25-L207)):** Shared rig pose ID is `hash_combine(rigId, frameId)`; view extrinsics compose by left-multiplication:
  $$T_{\text{view}} = T_{\text{subPose}} \cdot T_{\text{rigPose}} \implies \mathbf{X}_{\text{cam}} = R_{\text{sub}}\!\left(R_{\text{rig}}(\mathbf{X} - \mathbf{C}_{\text{rig}}) - \mathbf{C}_{\text{sub}}\right)$$
- **`SfMData` entities:** `Views` (`View` → `ImageInfo` EXIF/resolution), `Poses`, `Intrinsics`, `Landmarks` (3D $\mathbf{X}$, optional `referenceView`, `parallaxRobust` flag, and `Observations` carrying 2D pixel coords, scale, weight, and optional `_depth`), `Rigs`, `Constraints2D`, `ConstraintsPoint`, `SurveyPoints`, and `RotationPriors`.

#### Camera Projection & Dual Distortion / Undistortion Pipeline ([`camera/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/))
Class hierarchy: `IntrinsicBase` → `IntrinsicScaleOffset` → `IntrinsicScaleOffsetDisto` → `{Pinhole, Equidistant, Equirectangular}`.

- **Principal Point & Scale ([`IntrinsicScaleOffset.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/IntrinsicScaleOffset.hpp#L46-L167)):**
  Stores scale $(f_x, f_y)$ and center offset $(\delta_x, \delta_y)$, giving principal point $\mathbf{c} = (w/2 + \delta_x,\; h/2 + \delta_y)$ and pixel aspect ratio $\text{PAR} = f_y / f_x$:
  $$\mathbf{u} = \text{cam2ima}(\mathbf{p}) = \begin{pmatrix} f_x p_x + c_x \\ f_y p_y + c_y \end{pmatrix}, \qquad \mathbf{p} = \text{ima2cam}(\mathbf{u}) = \begin{pmatrix} (u_x - c_x)/f_x \\ (u_y - c_y)/f_y \end{pmatrix}$$
- **Projection Models:**
  1. **`Pinhole`** ([`Pinhole.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/Pinhole.cpp#L14-L248)): $\mathbf{p} = (X/Z, Y/Z)^\top$; unit-sphere lift $\hat{\mathbf{x}} = (p_x, p_y, 1)^\top / \sqrt{p_x^2 + p_y^2 + 1}$.
  2. **`Equidistant`** ([`Equidistant.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/Equidistant.cpp#L17-L300)): overrides `cam2ima(p) = R_c p + c` ($R_c = \frac{1}{2}\min(w,h)$); with $\text{fov} = \min(W_s, H_s) / f_{\text{mm}}$:
     $$\theta = \operatorname{atan2}(\sqrt{X^2+Y^2}, Z), \quad \phi = \operatorname{atan2}(Y, X), \quad r = \frac{\theta}{0.5\,\text{fov}}, \quad \mathbf{p} = (r\cos\phi, r\sin\phi)^\top$$
     and inverse $\theta = 0.5\,\text{fov}\|\mathbf{p}\|$, $\hat{\mathbf{x}} = (\cos\phi\sin\theta, \sin\phi\sin\theta, \cos\theta)^\top$.
  3. **`Equirectangular`** ([`Equirectangular.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/Equirectangular.cpp#L19-L172)): $\mathbf{p} = (\operatorname{atan2}(\hat{x}, \hat{z}),\; \arcsin(\hat{y}))^\top$, inverse $\hat{\mathbf{x}} = (\cos\varphi\sin\lambda,\; \sin\varphi,\; \cos\varphi\cos\lambda)^\top$.
- **Dual Distortion (`Distortion*`) + Undistortion (`Undistortion*`) Composition ([`IntrinsicScaleOffsetDisto.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/IntrinsicScaleOffsetDisto.hpp#L108-L141)):**
  An intrinsic supports a normalized-plane forward distortion $D$ and/or a pixel-space VFX undistortion $U$:
  $$\text{addDistortion}(\mathbf{p}) = \text{ima2cam}\!\Big(U^{-1}\big(\text{cam2ima}(D(\mathbf{p}))\big)\Big), \qquad \text{removeDistortion}(\mathbf{p}) = D^{-1}\!\Big(\text{ima2cam}\big(U(\text{cam2ima}(\mathbf{p}))\big)\Big)$$
  All inverse derivatives use the exact implicit function theorem: $\frac{\partial D^{-1}}{\partial \mathbf{p}} = \big(\frac{\partial D}{\partial \mathbf{q}}\big)^{-1}$ and $\frac{\partial D^{-1}}{\partial \boldsymbol{\theta}} = -\big(\frac{\partial D}{\partial \mathbf{q}}\big)^{-1}\frac{\partial D}{\partial \boldsymbol{\theta}}$ at $\mathbf{q} = D^{-1}(\mathbf{p})$.
- **Normalized-Plane Distortion Models ($r^2 = x^2 + y^2$):**
  - `DistortionRadialK1` / `K3` / `K3PT`: $\mathbf{p}(1 + k_1 r^2 + k_2 r^4 + k_3 r^6)$ (divided by $1+k_1+k_2+k_3$ for `K3PT`); inverted by bisection ($\epsilon = 10^{-8}$ / $10^{-12}$).
  - `DistortionBrown` ([`DistortionBrown.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/DistortionBrown.cpp#L13-L125)): radial $(k_1, k_2, k_3)$ + tangential $x_d = x(\dots) + t_2(r^2 + 2x^2) + 2t_1 xy$, $y_d = y(\dots) + t_1(r^2 + 2y^2) + 2t_2 xy$; inverted by Newton-Raphson (max 10 iters, $\epsilon = 10^{-8}$).
  - `DistortionFisheye` (Kannala-Brandt 4-param, [`DistortionFisheye.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/DistortionFisheye.cpp#L12-L158)): $\theta = \arctan(r)$, $\theta_d = \theta + k_1\theta^3 + k_2\theta^5 + k_3\theta^7 + k_4\theta^9$, $\mathbf{p}_d = (\theta_d / r)\mathbf{p}$; inverted via 20 fixed-point iterations $\theta \leftarrow \theta_d / (1 + k_1\theta^2 + \dots + k_4\theta^8)$.
  - `DistortionFisheye1` (Devernay-Faugeras FOV): $\mathbf{p}\frac{\arctan(2r\tan(k_1/2))}{k_1 r}$ with closed-form inverse $\mathbf{p}\frac{\tan(rk_1)}{2r\tan(k_1/2)}$.
- **Pixel-Space VFX Undistortion Models** (normalized by half-diagonal $D = \frac{1}{2}\sqrt{w^2 + (h/\text{pa}_{\text{eff}})^2}$; inverted by Newton-Raphson):
  - `UndistortionRadialK3`, `Undistortion3DEClassicLD` (5-param anamorphic), `Undistortion3DERadial4` (8-param decentered radial + cylindrical bending $R(\phi')\operatorname{diag}(q, 1/q)R(-\phi')$), `Undistortion3DEAnamorphic4` ([`Undistortion3DEA4.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/camera/Undistortion3DEA4.cpp#L32-L316), 13-param rotated degree-4 Fourier harmonics $\cos 2\theta, \cos 4\theta$ + squeeze), and `Undistortion3DEAnamorphic4Fisheye` (adds rectilinear step $\mathbf{u}\frac{F\tan(\|\mathbf{u}\|/F)}{\|\mathbf{u}\|}$ with Jacobian residual scaling).

---

### 4.3 Front-End: Features, Retrieval, Matching, KVLD & Robust Estimation

#### Feature Extraction ([`src/aliceVision/feature/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/feature/))
- **SIFT / RootSIFT / PopSift** ([`SIFT.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/feature/sift/SIFT.hpp#L32-L107)): VLFeat CPU (`SIFT`, `SIFT_FLOAT`, `SIFT_UPRIGHT`) and CUDA PopSift. Default RootSIFT applies $d_k = \lfloor 512\sqrt{s_k / \sum_j s_j} \rfloor$ (`maxTotalKeypoints = 10000`, `GridSort` by $\sigma \cdot \text{peak}$ across $4\times 4$ grid, auto 2× upscaling `_firstOctave = -1` for images $\le 3000\times 2000$).
- **DSP-SIFT** ([`ImageDescriber_DSPSIFT_vlfeat.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/feature/sift/ImageDescriber_DSPSIFT_vlfeat.cpp#L25-L379)): Domain-Size Pooling over VLFeat `vl_covdet` (DoG), averaging raw SIFT descriptors across `dspNumScales` scales in $[1/6, 3.0]$ before RootSIFT normalization.
- **AKAZE & Markers:** Fast Explicit Diffusion (`PM_G2`) with `AKAZE` (64-D MSURF), `AKAZE_LIOP` (144-D), and `AKAZE_MLDB` (486-bit binary); optional `CCTAG3/4` and `APRILTAG16H5` fiducials (weighted `1.0` vs `0.14` for local features in strong-support checks).

#### Image Retrieval ([`voctree/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/voctree/), [`imageMatching/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/imageMatching/))
- Quantizes descriptors greedily top-down under squared L2 to leaf visual words with IDF weights $w_{\text{idf}}(i) = \ln(N / N_i)$.
- Default similarity score in `Database::find` ([`VocabularyTree.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/voctree/VocabularyTree.cpp#L114-L158)) is **`strongCommonPoints`**:
  $$S_{\text{strong}}(v_1, v_2) = -\sum_{w \in v_1 \cap v_2} \mathbb{I}\!\big[c_1(w) = 1 \;\land\; c_2(w) = 1\big]$$
  counting words appearing *uniquely once* in both images (more robust to repetitive structures than standard TF-IDF). Pair generators support `EXHAUSTIVE`, `VOCABULARYTREE`, `SEQUENTIAL`, `SEQUENTIAL_AND_VOCABULARYTREE`, `FRUSTUM`, `MIRROR`, and `KEYFRAMES_WINDOW`.

#### Matching & KVLD ([`matching/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/matching/))
- **Backends:** `BRUTE_FORCE_L2` (SSE/vectorized), `BRUTE_FORCE_HAMMING`, `ANN_L2` (FLANN 4 randomized KD-trees, 128 checks), and **`FAST_CASCADE_HASHING_L2`** ([`CascadeHasher.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/matching/CascadeHasher.hpp#L63-L323)):
  - Zero-centers descriptors $\tilde{\mathbf{d}} = \mathbf{d} - \boldsymbol{\mu}$, projects onto 128-bit primary binary hash $h_j = \mathbb{I}[(P_1 \tilde{\mathbf{d}})_j > 0]$ and `6` secondary bucket tables of `10` bits each ($1024$ buckets/group). Retrieves union of colliding buckets, bucket-sorts by Hamming distance on $h$, and runs exact squared L2 on the top `10` candidates.
  - Filtered by Lowe's ratio test ($d_1^2 < r^2 d_2^2$) and optional mutual cross-check.
- **KVLD — K-Virtual Line Descriptor ([`kvld.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/matching/kvld/kvld.cpp#L102-L360)):** For each candidate pair of matches $(m_1, m_2)$ within radius $\sqrt{3WH / (0.04 N \pi)}$, tests local similarity-transform vector consistency ($< 0.5$) and compares 10 circular disks along the connecting virtual line (8-bin gradient histograms + 24-bin dominant orientations):
  $$\Delta_{\text{VLD}} = 0.36 \sum_{i=0}^{9}\sum_{j=0}^{7} |D_{1,ij} - D_{2,ij}| + \frac{0.64}{24}\sum_{i=0}^{9} \min(|\Delta\phi_i|, 24 - |\Delta\phi_i|)(w_{1,i} + w_{2,i}) < 0.35$$
  iteratively pruning matches with $< K = 3$ consistent neighbors.

#### A-Contrario RANSAC & LO-RANSAC ([`ACRansac.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/robustEstimation/ACRansac.hpp#L24-L413), [`NACRansac.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/robustEstimation/NACRansac.hpp#L22-L233), [`LORansac.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/robustEstimation/LORansac.hpp#L43-L411))
Instead of a hand-tuned inlier threshold, **AC-RANSAC** (Moisan, Moulon & Monasse) automatically selects the error threshold minimizing the **Number of False Alarms (NFA)** — an upper bound on the expected number of accidental $k$-inlier models under a uniform background hypothesis:
- Given $n$ matches, minimal sample size $s$, max models per sample $N_{\text{out}}$, error dimension $d$, and sorted residuals $r_{(1)} \le \dots \le r_{(n)}$ (where $r_{(k)} = \sqrt{e_{(k)}} + \varepsilon$ in `ACRANSAC`, or unsquared $e_{(k)} + \varepsilon$ in `NACRANSAC`):
  $$\log_{10}\alpha(r_k) = \log_{10}\alpha_0 + d\cdot\log_{10}(r_k)$$
  $$\log_{10}\text{NFA}(k) = \log_{10}\!\big(N_{\text{out}}(n - s)\big) + (k - s)\log_{10}\alpha(r_k) + \log_{10}\binom{n}{k} + \log_{10}\binom{k}{s}$$
- **Kernel $\log_{10}\alpha_0$ & $d$:**
  - Fundamental (point-to-line, conditioned by $N_2 = 1/\sqrt{w_2 h_2}$): $\log_{10}\alpha_0 = \log_{10}\!\big(\frac{2D}{A \cdot N_2}\big)$, $d = 1$.
  - Homography (point-to-point): $\log_{10}\alpha_0 = \log_{10}\!\big(\frac{\pi}{A \cdot N_2^2}\big)$, $d = 2$.
  - Spherical Essential (`RelativeSphericalKernel`, angular error $e_i = |\arcsin(\hat{\mathbf{x}}_2^\top \widehat{E\hat{\mathbf{x}}_1})|$ in `NACRANSAC`): $\log_{10}\alpha_0 = \log_{10}(2\cdot\text{pixelProbability}_2)$, $d = 1$.
- **Accelerations & Stopping:**
  - **Linear-time sort-skip (`bestNFALowerBound`, [`ACRansac.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/robustEstimation/ACRansac.hpp#L136-L222)):** buckets unsorted errors into power-of-2 + 4-bit mantissa bins (`16` bins/octave via `std::frexp`) and computes an exact NFA lower bound; skips $O(n\log n)$ sorting whenever `lowerBound >= minNFA`.
  - **Focused refinement:** reserves 10% of iterations; once a meaningful model ($\log_{10}\text{NFA} < 0 \iff \text{NFA} < 1$) is found, restricts sampling to the current inlier set for the 10% reserve. Rejects all models if $\min\log_{10}\text{NFA} \ge 0$.
- **LO-RANSAC (Lebeda-Matas-Chum BMVC 2012, [`LORansac.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/robustEstimation/LORansac.hpp#L172-L411)):** Adaptive stopping $N_{\max} = \min(4096, \lfloor \ln(\eta)/\ln(1-\varepsilon^s)\rfloor)$ ($\eta = 0.01$); whenever a new best model is found, draws `10` inner subsets from expanded inliers ($m_\theta \theta$, $m_\theta = \sqrt{2}$) and runs `4` iterations of IRLS (`fitLS` with weights $w_i = 1/\max(10^{-3}, e_i)^2$) while linearly shrinking the threshold from $\sqrt{2}\theta_0 \to \theta_0$.

---

### 4.4 Multiview Solvers, Incremental/Modular SfM & Global SfM

#### Minimal Solvers & Triangulation ([`src/aliceVision/multiview/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/))
- **5-Pt Essential (Nistér / Stewénius, [`Essential5PSolver.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/relativePose/Essential5PSolver.cpp#L65-L196)):** Extracts 4D nullspace $E(x,y,z) = x E_1 + y E_2 + z E_3 + E_4$ via SVD, builds 10 cubic constraints ($\det E = 0$ and $E E^\top E - \frac{1}{2}\operatorname{tr}(E E^\top)E = 0$) in 20 graded monomials, reduces $C = [C_1 \mid C_2] \to M = C_1^{-1}C_2$ via `FullPivLU`, and extracts up to 10 real solutions from the $10\times 10$ action matrix eigendecomposition; disambiguated across the 4 twisted pairs $(UWV^\top, \pm \mathbf{u}_3), (UW^\top V^\top, \pm \mathbf{u}_3)$ by positive cheirality.
- **7/8-Pt Fundamental & 4-Pt Homography:** 7-pt solves cubic $\det(F_1 + \alpha F_2) = 0$; 8-pt enforces $\operatorname{rank}(F)=2$ via SVD; 4-pt DLT (planar or spherical $[\mathbf{p}_2]_\times H \mathbf{p}_1 = 0$). Also includes Kukelova 10-pt radial-distortion Fundamental (`Fundamental10PSolver`).
- **Resection / PnP:** Kneip CVPR 2011 **P3P** (closed-form Ferrari quartic in $\cos\theta$, [`P3PSolver.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/resection/P3PSolver.cpp#L16-L289)), **EPnP** (4 PCA control points + linearized $\boldsymbol{\beta}$ + Horn quaternion orientation), **6-pt DLT** (shifted by $-\mathbf{X}_0$, nullspace ratio $> 10^{-5}$), plus `P4Pf` and `P5Pfr`.
- **Triangulation ([`Triangulation.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/triangulation/Triangulation.cpp#L19-L147)):**
  - 2-view DLT & Spherical DLT (stacking $[\mathbf{v}_k]_\times(\mathbf{X} - \mathbf{c}_k) = 0$); N-view homogeneous/algebraic/spherical DLT.
  - **Iterated Reweighted Linear Triangulation (`Triangulation::compute`, 3 iters):** solves weighted normal equations $A^\top A \mathbf{X} = A^\top \mathbf{b}$ starting at $w_i = 1$ and reweighting $w_i \leftarrow 1 / (P_i \tilde{\mathbf{X}})_3$ to approximate true pixel reprojection error.
  - **N-View LO-RANSAC Triangulation:** minimal 2-view algebraic/spherical solver + IRLS refinement ($w_i = 1/\max(10^{-3}, e_i)^2$, default `8.0` px threshold, $\ge 3^\circ$ parallax, spherical cheirality $\hat{\mathbf{d}}_{\text{obs}} \cdot \widehat{R(\mathbf{X}-\mathbf{c})} > 0$).

#### Track Building ([`TracksBuilder.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/track/TracksBuilder.cpp#L49-L154))
- Builds connected components over `(viewId, (descType, featIndex))` via `lemon::UnionFindEnum`.
- **Conflict ("fork") filtering:** if two distinct features from the *same* view fall into the same connected component (`distinctViews != componentSize`), the entire track is discarded rather than split.

#### Classic Incremental SfM vs. Modern Modular Pipeline (`bootstrapping` + `expanding`)
1. **Classic `ReconstructionEngine_sequentialSfM`** ([`ReconstructionEngine_sequentialSfM.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/pipeline/sequential/ReconstructionEngine_sequentialSfM.cpp#L235-L2086)):
   - **Initial pair:** No H-vs-F ratio test; runs 5-pt E AC-RANSAC (`> 100` inliers), triangulates to get median parallax $\theta_{\text{med}}$, and ranks by $\theta_{\text{med}} \cdot \min(S_{\text{pyr}}(I), S_{\text{pyr}}(J))$ (inverting score to $-1/\text{score}$ when $\theta_{\text{med}} \notin [5^\circ, 40^\circ]$).
   - **Next-Best-View Pyramid Scoring:** 5-level grid ($2\times 2$ to $32\times 32$) with **coarse-heavy weights** $w_l = 2^{L - (l+1)} \in \{16, 8, 4, 2, 1\}$ (unlike COLMAP's fine-heavy weights), scoring $\sum_l w_l |\text{occupiedCells}_l|$ against threshold $0.2\sum_l w_l (2^{l+1})^2$. Processes single views while $|\text{poses}| < 30$, then batches up to `30` views (breaking on newly seen intrinsics).
   - **Resection, Rig Calibration & Pruning:** P3P AC-RANSAC/LO-RANSAC + single-view Ceres refinement; calibrates rigs once $\ge 20$ independent views exist per sub-pose ($T_{\text{sub}} = T_{\text{indep}} T_{\text{rig}}^{-1}$); post-BA loop strips observations with depth $< 0$ or residual $> 4$ px, landmarks with $< 2$ views or max angle $< 2^\circ$, and poses with $< 30$ points, repeating BA while outliers $> 50$.
2. **Modern Modular Pipeline (`tracksBuilding` → `relativePoseEstimating` → `sfmBootstrapping` → `sfmExpanding`)** ([`ExpansionProcess.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/pipeline/expanding/ExpansionProcess.cpp#L40-L89)):
   - **Camera-agnostic spherical geometry throughout:** `RelativeSphericalKernel` (5-pt E + `NACRANSAC`), `ResectionSphericalKernel` (P3P on unit sphere), and `TriangulationSphericalKernel` natively support Pinhole, Equidistant fisheye, and Equirectangular 360° cameras.
   - **Multi-modal bootstrapping:** supports `classic` pair scoring, `mesh` / `mesh_single` (ray-mesh intersection via `MeshPointFetcher` creating `parallaxRobust` landmarks), and `depth` (back-projecting track depth priors).
   - **Two-phase expansion & rollback:** runs `EXPANSION_STRICT` ($2\times$ `minPointsPerPose`) until stalled, then `EXPANSION_PERMISSIVE`; supports pluggable `ExpansionPolicyLegacy` (quadtree pyramid) and `ExpansionPolicySequence` (video frame-distance priority); rolls back weak resections ($< 100$ inliers) when a batch contains stronger views so they retry once more 3D structure exists; optionally applies **kNN 2D observation density weighting** ($K=15$, $w_i \propto \operatorname{clamp}(d_{i,K}^2, 1, 5\cdot\text{Area}/N)$) so dense texture clusters cannot dominate BA.

#### Global SfM ([`ReconstructionEngine_globalSfM.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/pipeline/global/ReconstructionEngine_globalSfM.cpp), [`rotationAveraging/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/rotationAveraging/), [`translationAveraging/`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/translationAveraging/), [`GlobalPositioning.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/pipeline/positioning/GlobalPositioning.cpp))
1. **Bi-Edge Pruning & Triplet Cycle Consistency:** Keeps largest 2-edge-connected component, lists all 3-cycles $(I,J,K)$, composes $R_{\text{cycle}} = R_{IJ} R_{JK} R_{KI}$, and rejects triplets with `getRotationMagnitude` $\ge 5.0^\circ$ (implementation note: `numeric.cpp:39-45` evaluates $\arccos(\operatorname{tr}(R)/3) \approx \sqrt{2/3}\,\theta$).
2. **Global Rotation Averaging:**
   - **L1RA + IRLS — Chatterjee & Govindu ICCV 2013 (`ROTATION_AVERAGING_L1`, [`l1.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/rotationAveraging/l1.cpp#L529-L720)):** Initializes via Kruskal MST ($R_j = R_{ij} R_i$), linearizes edge residuals on $\mathfrak{so}(3)$ with gauge fixed at `nMainViewID`:
     $$\mathbf{b}_{ij} = w_{ij}\log\!\big(R_j^\top R_{ij} R_i\big), \qquad R_i \leftarrow R_i \exp([\Delta\boldsymbol{\omega}_i]_\times)$$
     Phase 1 solves $\min_{\mathbf{x}} \|\mathbf{b} - A\mathbf{x}\|_1$ via primal-dual interior-point LP (`LDLT`); Phase 2 runs Cauchy/Lorentzian IRLS ($w_k = \frac{\sigma^2}{e_k^2 + \sigma^2}$, $\sigma = 5^\circ$) and filters outlier edges by Hampel's X84 rule ($\operatorname{med}(e) + 5.2\cdot\operatorname{MAD}(e)$).
   - **L2 Spectral Chordal + Ceres Refinement (`ROTATION_AVERAGING_L2`, default, [`l2.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/rotationAveraging/l2.cpp#L73-L283)):** Minimizes $\sum_{(i,j)} \|w_{ij}(\mathbf{r}_j - R_{ij}\mathbf{r}_i)\|_2^2$ via 3 smallest eigenvectors of $A^\top A$ + closest-SVD projection $R_i = UV^\top$ (Martinec 2008), followed by Ceres `SoftLOneLoss(0.03 w)` refinement on $\|\log(R_j R_i^\top R_{ij}^\top)\|_2$.
3. **Global Translation Averaging:**
   - **Trifocal edge coverage:** Covers pose-graph edges with triplets via AC-RANSAC 4-pt **Kahl & Hartley $L_\infty$ known-rotation LP** (`BisectionLP` over Clp): $(R_i \mathbf{X}_j + \mathbf{t}_i)_3 \ge 1$ and $|(R_i \mathbf{X}_j + \mathbf{t}_i)_{1,2} - u_{ij}(R_i \mathbf{X}_j + \mathbf{t}_i)_3| \le \sigma (R_i \mathbf{X}_j + \mathbf{t}_i)_3$, yielding scale-consistent triplet motions $(R_{ij}, \mathbf{t}_{ij})$.
   - **Fusion backends:**
     - `TRANSLATION_AVERAGING_SOFTL1` (default, [`solverL1Soft.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/translationAveraging/solverL1Soft.cpp#L25-L192)): Ceres `SPARSE_NORMAL_CHOLESKY` over camera translations $\mathbf{t}_i$ and per-triplet scales $s_m$:
       $$\min_{\{\mathbf{t}_i\}, \{s_m\}} \sum_k \rho_{\text{SoftL1}(0.01)}\!\big(\|\mathbf{t}_j - R_{ij}\mathbf{t}_i - s_m \mathbf{t}_{ij}\|_2\big) + \sum_m \max(0, 1 - s_m)^2$$
     - `TRANSLATION_AVERAGING_L1` (Moulon ICCV 2013 **$L_\infty$ minimax LP**, [`global_translations_fromTriplets.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/linearProgramming/lInfinityCV/global_translations_fromTriplets.hpp#L39-L203)): minimizes $\gamma \ge 0$ subject to $-\gamma \le (\mathbf{T}_j - R_{ij}\mathbf{T}_i - \lambda_m \mathbf{t}_{ij})_\ell \le \gamma$ ($\lambda_m \ge 1$, $\mathbf{T}_0 = \mathbf{0}$) via Clp.
     - `TRANSLATION_AVERAGING_L2_DISTANCE_CHORDAL` (1DSfM, [`solverL2Chordal.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/multiview/translationAveraging/solverL2Chordal.cpp#L31-L148)): minimizes $\sum_{(i,j)} w_{ij}^2 \left\|\frac{\mathbf{c}_j - \mathbf{c}_i}{\|\mathbf{c}_j - \mathbf{c}_i\|_2} - \mathbf{u}_{ij}\right\|_2^2$ with $\mathbf{u}_{ij} = -R_j^\top \hat{\mathbf{t}}_{ij}$.
   - **Modern GLOMAP-Style `GlobalPositioning`** ([`GlobalPositioning.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/pipeline/positioning/GlobalPositioning.cpp#L20-L282)): Given global rotations $R_i$ and rotated unit bearings $\mathbf{d}_{ij} = R_i^\top \hat{\mathbf{u}}_{ij}$, jointly optimizes camera centers $\mathbf{c}_i$, 3D points $\mathbf{X}_j$, and ray scales $s_{ij} \ge 10^{-12}$ in Ceres (`SPARSE_SCHUR`, Huber loss):
     $$\mathbf{e}_{ij}(\mathbf{c}_i, \mathbf{X}_j, s_{ij}) = \mathbf{d}_{ij} - s_{ij}(\mathbf{X}_j - \mathbf{c}_i)$$
     iteratively pruning observations exceeding `_maxAngle` until $< 0.1\%$ are removed.

---

### 4.5 Ceres Bundle Adjustment & Local BA Graph

#### `BundleAdjustmentCeres` ([`BundleAdjustmentCeres.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/bundle/BundleAdjustmentCeres.cpp), [`manifolds/pose.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/bundle/manifolds/pose.hpp))
- **Camera-Frame Pose Manifold (`PoseCameraFrameManifold`, [`pose.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/bundle/manifolds/pose.hpp#L31-L232)):**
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

#### Local Bundle Adjustment Graph ([`LocalBundleAdjustmentGraph.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp#L224-L768), [`LbaPolicyConnexity.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/pipeline/expanding/LbaPolicyConnexity.cpp))
Activated once reconstruction exceeds `100` poses to keep per-step BA cost roughly $O(1)$ instead of $O(N)$:
1. **Graph Topology:** Nodes are reconstructed views connected by: (a) covisibility edges for pairs sharing $\ge 50$ landmarks (guaranteeing at least `10` strongest neighbors/view), (b) rig edges within the same rig, and (c) **intrinsic clique edges** linking all views sharing a non-constant intrinsic.
2. **Focal-Length Stability Criterion ([`LocalBundleAdjustmentGraph.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp#L523-L603)):** Tracks `(nbPoses, focal)` history per intrinsic. Once an intrinsic spans $W = 25$ poses with normalized standard deviation:
   $$\sigma_{\text{norm}} = \frac{\operatorname{stddev}(f_{[t-W:t]})}{\max(f_{\text{all}}) - \min(f_{\text{all}})} \le 0.01 \quad (1\%)$$
   the intrinsic is permanently locked to `CONSTANT` and its clique edges are deleted, severing the global coupling.
3. **Multi-Source BFS State Partition (limit $D = 1$ from newly added views):**
   - **Poses:** $0 \le d \le D \implies$ `REFINED`; $d = D + 1 \implies$ `CONSTANT` (1-hop gauge-fixing boundary shell); $d \ge D + 2$ or unreached $\implies$ `IGNORED`.
   - **Landmarks:** `IGNORED` if no observing view is `REFINED` **or** if *any* observing view is `IGNORED` (prevents cut-boundary bias); otherwise `REFINED`.

---

### 4.6 Dense MVS: Depth Map Estimation (Plane Sweeping, SGM, Refinement) & Filtering

#### MVS Geometry & Ray-Distance Convention ([`MultiViewParams.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mvsUtils/MultiViewParams.cpp#L269-L672))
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

#### Depth Discretization & Plane-Sweeping Similarity Volume ([`SgmDepthList.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/SgmDepthList.cpp#L47-L653), [`Patch.cuh`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/cuda/device/Patch.cuh#L111-L773), [`SimStat.cuh`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/cuda/device/SimStat.cuh#L74-L155))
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
4. **Occlusion-Robust 2nd-Best Order-Statistic Volume ([`Sgm.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/Sgm.cpp#L214-L293), [`deviceSimilarityVolumeKernels.cuh`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolumeKernels.cuh#L197-L232)):**
   - Quantizes $\text{sim} \in [-1, 1] \to c = \operatorname{clamp}(\frac{\text{sim}+1}{2}, 0, 1)\cdot 254 \in [0, 254]$ (`uint8`, `255` = invalid).
   - Tracks both **1st-best** and **2nd-best** lowest costs across `sgmTCams`, replaces uninitialized `255` entries in 2nd-best with 1st-best, and feeds the **2nd-best volume** into SGM — rejecting single-view accidental matches and occluded views without corrupting the cost by averaging.

#### Semi-Global Matching (SGM) Cost Aggregation ([`deviceSimilarityVolume.cu`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolume.cu#L262-L426), [`deviceSimilarityVolumeKernels.cuh`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceSimilarityVolumeKernels.cuh#L393-L744))
- Aggregates along **4 cardinal paths** ($+Y, -Y, +X, -X$) with $m(x) = \min_z L_r(p - r, z)$:
  $$L_r(p, z) = C(p, z) + \min\!\Big(L_r(p-r, z),\; L_r(p-r, z-1) + P_1,\; L_r(p-r, z+1) + P_1,\; m(x) + P_2(\Delta C)\Big) - m(x)$$
  with constant $P_1 = 10$ and **CIELAB-edge-adaptive $P_2$** ($\Delta C = \|I_R(p) - I_R(p-r)\|_2$, `p2Weighting = 100.0`):
  $$P_2(\Delta C) = 80 + \frac{175}{1 + \exp\!\left(10\cdot\frac{\Delta C - 100}{80}\right)} \in [80, 255]$$
  averaged across the 4 paths. Winner-Takes-All selects $z^* = \arg\min_z S(x,y,z)$, converts $(z^*-1, z^*, z^*+1)$ to ray depths $(d_{-1}, d_0, d_{+1})$, and outputs `(depth, thickness)` with $\text{thickness} = \max(d_{+1}-d_0, d_0-d_{-1})(1 + \text{inflate})$.

#### Depth Map Refinement ([`Refine.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/Refine.cpp#L96-L241), [`deviceDepthSimilarityMapKernels.cuh`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceDepthSimilarityMapKernels.cuh#L25-L608))
1. **Thickness smoothing & upscaling:** Smooths SGM thickness over 3×3 clamped neighbor depth differences, upscales to Refine resolution (`scale = 1, stepXY = 1`), and sets refine step $\delta_{\text{sgm}} = \text{thickness} / H$ ($H = \text{halfNbDepths} = 15$).
2. **Local Half-Depth Sweep (`31` slices) & Sliding Gaussian Sub-Sample Extraction:**
   - Evaluates weighted ZNCC (`wsh = 3`) along the ray at $p(k) = p_{\text{sgm}} + k\delta_{\text{sgm}}\widehat{p_{\text{sgm}}-C_r}$ ($k \in [-15, +15]$), maps similarity through sigmoid $s_{\text{inv}}(\text{sim}) = \big(1 + \exp(10\frac{\text{sim}+0.7}{0.7})\big)^{-1} \in (0,1)$, and **sums** across `refineTCams` into `fp16` volume $V(x, y, k)$.
   - Evaluates $S = 10$ sub-samples per slice ($s \in [-150, +150]$, $\sigma = 15.0$):
     $$E(s) = \sum_{k=-15}^{15} \big(-V(x,y,k)\big)\exp\!\left(-\frac{(k S - s)^2}{2\sigma^2}\right), \qquad d_{\text{ref}} = d_{\text{sgm}} + s^*\frac{\delta_{\text{sgm}}}{S}$$
3. **100-Iteration Color-Guided Gradient Descent (`optimize_depthSimMap_kernel`):**
   - Starting from $z^{(0)} = d_{\text{sgm}}$, computes CIELAB $L^*$ gradient magnitude $g_L$, 4-neighbor centroid projection step $\Delta z_{\text{smooth}}$, and surface bend angle $e = \max(180^\circ - \angle(p_L p_0 p_R), 180^\circ - \angle(p_U p_0 p_B))$.
   - Combines fine data fidelity ($\Delta z_{\text{fine}} = d_{\text{ref}} - z$), smoothness ($\Delta z_{\text{smooth}}$), and coarse anchor ($\Delta z_{\text{rough}} = d_{\text{sgm}} - z$) using 4 sigmoids ($w_{\text{col}}(g_L) \in [5^\circ, 30^\circ]$, $w_{\text{fine}}(\text{sim}_{\text{ref}})$, $w_{\text{flat}}(e; w_{\text{col}})$, $w_{\text{rough}}(|\Delta z_{\text{rough}}| / \delta_{\text{sgm}})$):
     $$z^{(t+1)} = z^{(t)} + w_{\text{rough}}\Delta z_{\text{rough}} + (1 - w_{\text{rough}})\Big(w_{\text{flat}} w_{\text{fine}}\Delta z_{\text{fine}} + (1 - w_{\text{flat}})\Delta z_{\text{smooth}}\Big)$$

#### Multi-View Depth Map Filtering ([`Fuser.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/Fuser.cpp#L66-L293))
Two-pass CPU filter (binary keep/reject — no depth averaging or free-space carving here):
- **Pass 1 (`filterGroupsRC`):** Backprojects valid pixels from `nNearestCams = 10` neighbor depth maps `tc` into `rc` and counts distinct consistent cameras `nmod` where $|\|\mathbf{C}_r - \mathbf{p}\|_2 - D_{rc}| < \text{pixToleranceFactor}\cdot\delta_{\text{PS}}(\mathbf{p}, rc, tc)$ (`pixToleranceFactor = 2.0`).
- **Pass 2 (`filterDepthMapsRC`):** Promotes Weakly Supported Points (`sim >= 1.0`) to Strongly Supported (`sim -= 2.0`) if $\text{nmod} \ge 3$ (`minNumOfConsistentCamsWithLowSimilarity - 1`); rejects WSP if $\text{nmod} \le 1$ and SSP (`sim < 1.0`) if $\text{nmod} < 2$ (`minNumOfConsistentCams - 1 = 3 - 1`, i.e., requires $\ge 3$ views total including `rc`).

---

### 4.7 Volumetric Meshing: Point Cloud Fusion & 3D Delaunay Graph-Cut (`fuseCut`)

Rather than voxelized TSDF + Marching Cubes (as in PocketScan), AliceVision reconstructs watertight adaptive-resolution surfaces via **3D Delaunay Tetrahedralization + s-t Min-Cut** (Labatut-Pons-Keriven + Jancosek-Pajdla IJCV).

#### 1. Bounding Box & Pixel-Size Point Cloud Fusion ([`Fuser.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/Fuser.cpp#L389-L620), [`PointCloud.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/PointCloud.cpp#L122-L994))
- **Reconstruction Hexahedron (`hexah`):** Built from 99.9% quantiles (+5% margin) of SfM landmarks (`>= 3` obs, `>= 10°` angle) or PCA-oriented 99.9% quantiles of depth-map points.
- **Tiled Subsampling & KD-Tree Deduplication (`PointCloud::fuseFromDepthMaps`):**
  1. Subsamples each depth map in $\text{step}\times\text{step}$ tiles ($\text{step} = \max(2, \lfloor\sqrt{\sum W_c H_c / 50\times 10^6}\rfloor)$), picking the best pixel maximizing $\text{numOfModals}_{2\times 2} + 1 / (1 + \max(0, \text{sim})\cdot 15)$.
  2. Builds a 3D `nanoflann` KD-tree and suppresses vertex $i$ if any neighbor $j$ within $R_i^2 = 2.0\, s_{\text{sim},i}\delta_i^2$ has strictly better weighted pixel area $s_{\text{sim},j}\delta_j^2 < s_{\text{sim},i}\delta_i^2$.
  3. **Online multi-view fusion (`createVerticesWithVisibilities`):** For every valid depth pixel $\mathbf{p}$ across all cameras, finds 1-NN vertex $v$: adds camera $c$ to `v.cams` if $\|\mathbf{p}-\mathbf{v}\|^2 < 4.0\max(\tau_I^2, \tau_V^2)$, and updates vertex position via running mean $\mathbf{v} \leftarrow \frac{\text{nrc}\cdot\mathbf{v} + \mathbf{p}}{\text{nrc}+1}$ if $\|\mathbf{p}-\mathbf{v}\|^2 < 2.0\tau_V^2$.
  4. Prunes vertices with $|v.\text{cams}| < 2$ or max triangulation angle $\theta_{\max} < 0.1^\circ$, modulates score by $(1 + 15/\theta_{\max})$, and iteratively raises the deduplication radius by $1.5\times$ until $|V| < \text{maxPoints}$ (`5,000,000`).
- **Virtual Helper Points (`nrc = 0`, `cams = {}`):** Inserts camera centers $\mathbf{C}_c$, jittered $11^3$ grid helper points over `inflate(hexah, 1.3)`, 6 outer face-singularity guards, and optional silhouette mask helper points (`pixSize = 0` so they cast empty-space rays only).

#### 2. 3D Delaunay Tetrahedralization & Ray-Casting Graph-Cut ([`Tetrahedralization.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/Tetrahedralization.cpp#L18-L367), [`GraphFiller.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/GraphFiller.cpp#L52-L553), [`Intersections.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/Intersections.cpp#L13-L418), [`MaxFlow_AdjList.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/MaxFlow_AdjList.hpp#L70-L140))
- **Tetrahedralization:** Geogram parallel 3D Delaunay (`GEO::Delaunay::create(3, "BDEL")`). Graph nodes = tetrahedra $c$; Source $S$ = **EMPTY** (free space), Sink $T$ = **FULL** (solid). Every infinite cell is anchored with $w_S(c) = \text{INT\_MAX}$.
- **Multi-View Ray Voting (`fillGraph` + `TetrahedronsRayMarching`):** For each real vertex $v$ (weight $w_v = \text{float}(v.\text{nrc})$) and each observing camera $c \in v.\text{cams}$:
  1. **Free-space ray (`rayMarchingGraphEmpty`, $v \to \mathbf{C}_c$):** For every crossed tetrahedron facet `prevFacet` (exiting toward $\mathbf{C}_c$), increments `emptinessScore(cell)` $\mathrel{+}= w_v$ and `gEdgeVisWeight(prevFacet)` $\mathrel{+}= w_v$. Any cell within $0.2\|\mathbf{C}_c - \mathbf{v}\|$ of the camera gets hard-clamped $w_S(c) = \text{INT\_MAX}$.
  2. **Behind-surface solid ray (`rayMarchingGraphFull`, $v$ away from $\mathbf{C}_c$):** Marches behind $v$ up to $d_{\max} = \text{nPixelSizeBehind}\cdot\delta_v$ (default $4.0\,\delta_v$), adding $w_{\text{full}} = w_v\cdot\text{fullWeight}$ to `gEdgeVisWeight(enteringFacet)` and adding $w_T(c_{\text{last}}) \mathrel{+}= w_{\text{full}}$ to the farthest intersected cell.
- **Weakly-Supported Surface Gradient Forcing (Jancosek & Pajdla IJCV Eq. 6, [`GraphFiller.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/GraphFiller.cpp#L267-L475)):**
  With $\sigma = 4\delta_c(\mathbf{v})$, measures max `emptinessScore` $B$ in $(2\sigma, 6\sigma]$ in front of $v$, max `emptinessScore` $\text{maxSilent}$ within $\pm 2\sigma$ of $v$, and first behind-point cell `emptinessScore` $g$. Whenever a sharp free-space drop occurs:
  $$\frac{g}{B} < 0.1 \;\land\; (B - g) > 10^4 \;\land\; \text{maxSilent} < 100 \implies \text{on}(c_{\text{last}}) \mathrel{+}= (B - g)$$
  boosting sink weight $w_T(c) \leftarrow \max\!\big(w_T(c), \min(10^6, \max(1, w_T(c))\cdot\text{on}(c))\big)$ so weakly-textured surfaces backed by strong free-space visibility are not carved away.
- **Labatut-Pons-Keriven Facet Quality & Directed Edge Capacities ([`Tetrahedralization.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/Tetrahedralization.cpp#L293-L367), [`GraphFiller.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/GraphFiller.cpp#L510-L541)):**
  For shared facet $f = (A, B, C)$ with unit normal $\mathbf{n}$ between finite tetrahedra $c_1, c_2$ having circumsphere centers $\mathbf{s}_1, \mathbf{s}_2$:
  $$a_k = \min\!\big(\angle(\mathbf{n}, A - \mathbf{s}_k),\; \pi - \angle(\mathbf{n}, A - \mathbf{s}_k)\big), \qquad w_f(f) = 1 - \min(\cos a_1, \cos a_2) \in [0, 1]$$
  (well-shaped surface triangles have $a_k \to 0 \implies w_f \to 0$, cheap to cut; sliver facets have $w_f \to 1$, expensive to cut). Directed capacities with $\alpha_{\text{VIS}} = 1.0, \alpha_{\text{PHOTO}} = 5.0$:
  $$w(u \to v) = \text{gEdgeVisWeight}(f_v)\cdot\alpha_{\text{VIS}} + w_f(f_v)\cdot\alpha_{\text{PHOTO}}$$
  *(Note: `binarize()` loops over all cells and adds both `(u,v)` and `(v,u)` into BGL's `vecS` adjacency list, creating parallel edges that scale finite inter-cell capacities by $2\times$.)*
- **Max-Flow Solver:** Boost Graph Library **Boykov-Kolmogorov** (`boost::boykov_kolmogorov_max_flow`), folding $s$/$t$ links via `score = ws - wt`.

#### 3. Tetrahedral Post-Processing & Surface Extraction ([`Mesher.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/fuseCut/Mesher.cpp#L30-L682))
1. `removeBubbles()`: flips enclosed EMPTY components containing no virtual vertex to FULL; forces camera-incident cells to EMPTY.
2. `removeDust()` (`< 10` FULL cells), `invertFullStatusForSmallLabels()` (`< 100` cells), and `10` rounds of majority-neighbor flipping ($\ge 3$ of 4 neighbors opposite).
3. **Solid-angle spike/pinhole filtering (`cellsStatusFilteringBySolidAngleRatio`, 2 iters):** Sums incident FULL-tetrahedra solid angle per surface vertex via **Van Oosterom–Strackee (1983)**:
   $$\Omega(\mathbf{a}, \mathbf{b}, \mathbf{c}) = \left|2\operatorname{atan2}\!\Big(\mathbf{a}\cdot(\mathbf{b}\times\mathbf{c}),\; abc + (\mathbf{a}\cdot\mathbf{b})c + (\mathbf{a}\cdot\mathbf{c})b + (\mathbf{b}\cdot\mathbf{c})a\Big)\right|$$
   inverting incident FULL cells if $\Omega_{\text{full}} < 0.2\cdot 4\pi$ (spike) or incident EMPTY cells if $\Omega_{\text{full}} > 0.8\cdot 4\pi$ (pinhole).
4. **Surface Extraction (`createMesh`):** Emits every facet separating a FULL cell from a finite EMPTY cell, oriented outward from the FULL opposite vertex, dropping triangles incident to helper-point connected components larger than `maxNbConnectedHelperPoints = 50`.

---

### 4.8 Mesh Cleaning, Smoothing, Denoising, Decimation, UV & Multi-Band Texturing

- **Topological Manifold Cleaning ([`MeshClean.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mesh/MeshClean.cpp#L194-L885)):** Chains consistently-oriented 1-ring triangle fans per vertex; resolves non-manifold pinch vertices by duplicating vertices and reassigning disconnected fans/cycles while preserving camera visibilities (up to `10` passes).
- **Kobbelt–Campagna Normalized Bi-Laplacian Smoothing ([`MeshAnalyze.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mesh/MeshAnalyze.cpp#L153-L232), [`MeshEnergyOpt.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mesh/MeshEnergyOpt.cpp#L22-L105)):**
  Used in `MeshFiltering` (default `10` iters, $\lambda = 1.0$, alongside large-edge filtering $\ell_{\max} \ge 60\bar{\ell}$ and elongation filtering). Applies the uniform umbrella $U_1(\mathbf{p}_i) = \frac{1}{|N(i)|}\sum_{j\in N(i)} \mathbf{p}_j - \mathbf{p}_i$ twice and normalizes to avoid shrinkage:
  $$U_2(\mathbf{p}_i) = \frac{1}{|N(i)|}\sum_{j\in N(i)} U_1(\mathbf{p}_j) - U_1(\mathbf{p}_i), \qquad \nu_i = 1 + \frac{1}{|N(i)|}\sum_{j\in N(i)}\frac{1}{|N(j)|}, \qquad \mathbf{p}_i^{(k+1)} = \mathbf{p}_i^{(k)} - \frac{\lambda}{\nu_i} U_2(\mathbf{p}_i^{(k)})$$
  clamped to remain inside the initial mesh AABB.
- **Static/Dynamic (SD) Normal Denoising (Deng et al. IEEE TVCG 2018 + Zhang et al. 2015, [`main_meshDenoising.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/software/pipeline/main_meshDenoising.cpp), [`SDFilter.h`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/dependencies/MeshSDFilter/SDFilter.h#L371-L706), [`MeshNormalFilter.h`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/dependencies/MeshSDFilter/MeshNormalFilter.h#L379-L650)):**
  In `5` outer iterations on the unit-normalized mesh ($\lambda=2.0, \eta=1.5, \mu=1.5, \nu=0.3$):
  1. **Patch Guidance Normals:** For each face patch $P_i$ (union of 1-rings of its 3 vertices), picks the area-weighted mean normal $\mathbf{g}_i = \bar{\mathbf{n}}_{P_{j^*}}$ minimizing patch saliency-consistency $C(P_j) = \frac{\max_{e\in E_j} s_e}{\epsilon + \sum_{e\in E_j} s_e}\max_{a,b\in P_j}\|\mathbf{n}_a^0 - \mathbf{n}_b^0\|_2$ ($s_e = \|\mathbf{n}_{f_1}^0 - \mathbf{n}_{f_2}^0\|_2$).
  2. **SD Normal Energy & Majorization-Minimization:** With static weights $w_{ij}^{\text{static}} = (a_i+a_j)\exp\!\big(-\frac{\|\mathbf{c}_i-\mathbf{c}_j\|^2}{2\eta_{\text{eff}}^2} - \frac{\|\mathbf{g}_i-\mathbf{g}_j\|^2}{2\mu^2}\big)$ over BFS neighborhood $r = 3\eta_{\text{eff}}$:
     $$E(\{\mathbf{n}_i\}) = \sum_i a_i\|\mathbf{n}_i - \mathbf{n}_i^0\|_2^2 + \lambda_{\text{eff}}\sum_{(i,j)\in\mathcal{N}} w_{ij}^{\text{static}}\!\left(1 - \exp\!\left(-\frac{\|\mathbf{n}_i - \mathbf{n}_j\|_2^2}{2\nu^2}\right)\right)$$
     solved via fixed-point updates $\mathbf{n}_i^{(t+1)} = \operatorname{normalize}\!\left(\frac{2\nu^2}{\lambda_{\text{eff}}}a_i\mathbf{n}_i^0 + \sum_j w_{ij}^{(t)}\mathbf{n}_j^{(t)}\right)$.
  3. **Vertex Reconstruction (`ITERATIVE_UPDATE`, 20 iters):** Local-global ShapeUp alternating triangle projection onto target normal planes (with SVD 1D line projection to unfold flipped faces) and sparse Cholesky solves $(\mathbf{A}^\top\mathbf{A} + w_c\mathbf{I})\mathbf{X} = \mathbf{A}^\top\mathbf{B} + w_c\mathbf{X}_0$ (`SimplicialLDLT`, $w_c = 10^{-3}|F|/|V|$); also supports Wang et al. `POISSON_UPDATE`.
- **Decimation & Resampling:**
  - `main_meshDecimate.cpp` uses OpenMesh's Garland-Heckbert `ModQuadricT`; LiDAR decimation (`ModQuadricMetricT.hpp`) uses **count-normalized QEM** $\text{err}(v_0 \to v_1) = \frac{\tilde{\mathbf{p}}_1^\top(\mathbf{Q}_{v_0}+\mathbf{Q}_{v_1})\tilde{\mathbf{p}}_1}{\text{count}(\mathbf{Q}_{v_0})+\text{count}(\mathbf{Q}_{v_1})}$ so `max_err` equals squared RMS geometric error in meters.
  - `main_meshResampling.cpp` runs Geogram isotropic Centroidal Voronoi Tessellation remeshing (`GEO::remesh_smooth`, `40` Lloyd iterations).
- **UV Unwrapping & Cascaded Multi-Band Laplacian Texturing ([`UVAtlas.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mesh/UVAtlas.cpp#L35-L380), [`Texturing.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mesh/Texturing.cpp#L287-L1300)):**
  - **Visibility transfer:** `PullPush` (1-NN KD-tree pull + `MeshFacetsAABB` push within mean edge length) or ray-traced `MeshItself`, with optional adaptive midpoint subdivision (`subdivisionTargetRatio = 0.8`).
  - **UV Methods:** Geogram `ABF++` / `SPECTRAL_LSCM` ($45^\circ$ chart cuts), or visibility-driven **`Basic` (`UVAtlas`)** which greedily merges adjacent triangles with non-empty camera intersection via Union-Find, projects each chart from its max-diagonal reference camera, and packs charts into UDIM atlases using a 2D BSP guillotine tree.
  - **Best-view scoring & Multi-Band Blending (`multiBandNbContrib = {1, 5, 10}`, `downscale = 4`):**
    - Scores visible views (angle $\le 90^\circ$) by $\text{score}(t, c) = A_{\text{proj}}(t, c)\cdot\text{verticesSupport}(t, c)$ (cutoff `< 0.1 * maxScore`).
    - Decomposes EV-compensated images into a $B$-level Laplacian pyramid $L_b = I_b - \operatorname{upsample}(I_{b+1})$ ($L_{B-1} = I_{B-1}$).
    - **Cascaded band accumulation:** Rank `0` (top 1 view) contributes to *all* bands $\{0,1,2\}$ (sharp high frequencies); ranks `1..5` contribute to $\{1,2\}$; ranks `6..15` contribute to band `2` (smooth global illumination):
      $$T(\mathbf{u}) = \sum_{b=0}^{B-1} \frac{\sum_{c \in \mathcal{C}_b} w_{t,c}\, L_b\!\big(\pi_c(\mathbf{X}(\mathbf{u})) / 4^b\big)}{\sum_{c \in \mathcal{C}_b} w_{t,c}}$$
    - Finished with two-pass Manhattan gutter dilation (`3 * padding` px) or OpenImageIO `fillholes_pushpull`.

---

### 4.9 Actionable Takeaways for PocketScan

Compared to COLMAP (GPU PatchMatch + Poisson/Delaunay) and OpenSfM (compact CPU PatchMatch + Ceres BA), AliceVision contributes several distinct, directly transferable mathematical ideas for PocketScan:

1. **Camera-Frame SE(3) Manifold & Local BA Graph Cutting (from [`pose.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/bundle/manifolds/pose.hpp#L31-L232) & [`LocalBundleAdjustmentGraph.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/sfm/LocalBundleAdjustmentGraph.cpp#L362-L603)):** Updating poses in the camera frame ($R' = \exp([\boldsymbol{\omega}]_\times)R$, $\mathbf{c}' = \mathbf{c} + R^\top\mathbf{v}$) decouples optical-axis depth drift from lateral error during LM damping; similarly, AliceVision's strict boundary-landmark exclusion (ignoring landmarks touching any `IGNORED` view) and rolling-window stability locking ($W=25, \sigma_{\text{norm}} \le 1\%$) provide clean patterns for `PoseGraphOptimizer`'s sliding-window / covisibility BA.
2. **A-Contrario NFA & Linear-Time Lower Bound (from [`ACRansac.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/robustEstimation/ACRansac.hpp#L83-L222)):** Parameter-free NFA scoring eliminates brittle fixed pixel/depth thresholds in `PoseGraphOptimizer`'s SIFT-RANSAC loop-closure and relative-pose verification, while the `frexp` 16-bin/octave lower-bound sort-skip keeps NFA evaluation $O(n)$ on mobile CPU.
3. **Color-Guided Depth Refinement & 2nd-Best Occlusion Fusion (from [`deviceDepthSimilarityMapKernels.cuh`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/cuda/planeSweeping/deviceDepthSimilarityMapKernels.cuh#L531-L608) & [`Sgm.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/depthMap/Sgm.cpp#L214-L293)):** AliceVision's CIELAB-gradient-gated surface bend energy ($e = \max(180^\circ - \angle(p_L p_0 p_R), 180^\circ - \angle(p_U p_0 p_B))$ vs. $w_{\text{col}}(g_L)$) is a lightweight geometric regularizer that preserves sharp depth discontinuities along color edges while flattening noisy monocular depth interiors (`MetricDepthAligner`), and its 2nd-best order-statistic consistency criterion motivates robust multi-view rejection on specular surfaces (`piano`).
4. **Edge-Preserving Mesh Post-Processing (from [`MeshAnalyze.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mesh/MeshAnalyze.cpp#L195-L232) & [`SDFilter.h`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/dependencies/MeshSDFilter/SDFilter.h#L606-L706)):** Replacing or augmenting Taubin smoothing in `TsdfVolumeManager` (`TsdfPostProcessConfig`) with **Kobbelt–Campagna normalized Bi-Laplacian** smoothing (zero-dependency, shrinkage-resistant) or **Static/Dynamic normal filtering + local-global vertex projection** (Eigen `SimplicialLDLT`, already in PocketScan) can sharpen planar/glossy edges while eliminating Marching Cubes staircase noise.
5. **Count-Normalized QEM & Multi-Band Texture Baking (from [`ModQuadricMetricT.hpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mesh/ModQuadricMetricT.hpp#L107-L119) & [`Texturing.cpp`](file:///home/kiddos/projects/android/PocketScan/reference/alicevision/src/aliceVision/mesh/Texturing.cpp#L660-L865)):** Dividing the Garland-Heckbert quadric error by accumulated face count gives a scale-meaningful meter-squared RMS decimation budget for `TsdfVolumeManager`, and the cascaded Laplacian-pyramid multi-band blender is a clean blueprint if PocketScan adds UV-textured `.glb` export beyond vertex colors.

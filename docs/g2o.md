# g2o Architecture & Bundle Adjustment Notes

**Reference Repository:** [`reference/g2o`](../reference/g2o)  
**Target Integration:** [`app/src/main/cpp/src/pose_graph_optimizer.cpp`](../app/src/main/cpp/src/pose_graph_optimizer.cpp)

## Table of Contents

1. [Overview & Licensing (Android NDK Relevance)](#1-overview--licensing-android-ndk-relevance)
2. [Core Architecture & Extension Model](#2-core-architecture--extension-model)
3. [Optimization Algorithms & Linear Solvers](#3-optimization-algorithms--linear-solvers)
4. [Robust Kernels](#4-robust-kernels-robust_kernel_implcpp--base_fixed_sized_edgehpp)
5. [Built-In Types Relevant to PocketScan](#5-built-in-types-relevant-to-pocketscan)
6. [Applying g2o to PocketScan's Bundle Adjustment](#6-applying-g2o-to-pocketscans-bundle-adjustment)

---

## 1. Overview & Licensing (Android NDK Relevance)

`g2o` (General Graph Optimization) is a C++ framework for solving sparse nonlinear least-squares problems on manifolds—specifically pose-graph SLAM, bundle adjustment (SBA), Sim(3) drift correction, and ICP alignment.

### Licensing Split in [`CMakeLists.txt`](../reference/g2o/CMakeLists.txt)
- **BSD-2-Clause:** `g2o/core`, `g2o/stuff`, `g2o/autodiff`, `solvers/eigen`, `solvers/dense`, `solvers/pcg`, `solvers/structure_only`, `types/slam3d`, `types/sba`, `types/sim3`, `types/icp`.
- **LGPL:** `solvers/csparse` and `solvers/cholmod` (controlled by `G2O_USE_LGPL_LIBS`, `G2O_USE_CSPARSE`, `G2O_USE_CHOLMOD` in [`CMakeLists.txt`](../reference/g2o/CMakeLists.txt#L106-L146)).

For static linking into PocketScan's `libpocketscan.so` on Android NDK:
- Disable LGPL/SuiteSparse solvers (`G2O_USE_LGPL_LIBS=OFF`, `G2O_USE_CHOLMOD=OFF`, `G2O_USE_CSPARSE=OFF`).
- Use `LinearSolverEigen`, which relies solely on Eigen 3 (already fetched by [`app/src/main/cpp/CMakeLists.txt`](../app/src/main/cpp/CMakeLists.txt#L20-L28)).

## 2. Core Architecture & Extension Model

### Graph Hierarchy
`HyperGraph` → `OptimizableGraph` → `SparseOptimizer`

### Vertices (`BaseVertex<D, T>`)
- Parameterize an optimization variable of C++ type `T` with tangent-space dimension `D`.
- Key methods to implement:
  - `oplusImpl(const double* update)`: manifold retraction (e.g., $\mathbf{T} \leftarrow \exp(\xi^\wedge)\,\mathbf{T}$ or additive update).
  - `setToOriginImpl()`: reset estimate.
- Built-in controls:
  - `setFixed(true)`: anchors gauge freedom (e.g., keyframe #0).
  - `setMarginalized(true)`: marks landmark/point vertices for Schur complement elimination.
- **State Rollback Stack:** `push()`, `pop()`, and `discardTop()` allow Levenberg–Marquardt to trial-step and revert rejected updates without recomputing from scratch.

### Edges (`BaseFixedSizedEdge<D, E, VertexTypes...>`)
- Represent an error term of dimension `D` with measurement type `E` and information matrix `_information` ($\Omega = \Sigma^{-1}$).
- Variants include `BaseUnaryEdge`, `BaseBinaryEdge`, `BaseMultiEdge`, and `BaseVariableSizedEdge`.
- Key methods:
  - `computeError()`: computes residual vector `_error`.
  - `linearizeOplus()` (optional): analytic Jacobians; falls back to numeric differentiation if omitted.
  - **Automatic Differentiation:** [`auto_differentiation.h`](../reference/g2o/g2o/core/auto_differentiation.h) + [`jet.h`](../reference/g2o/g2o/autodiff/jet.h) provide Ceres-derived dual-number autodiff (`EstimateAccessor` / `EstimateAccessorGet`) when implementing `operator()`.

## 3. Optimization Algorithms & Linear Solvers

### Levenberg–Marquardt ([`optimization_algorithm_levenberg.cpp`](../reference/g2o/g2o/core/optimization_algorithm_levenberg.cpp))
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

### Block Solvers & Schur Complement ([`block_solver.h`](../reference/g2o/g2o/core/block_solver.h))
- `BlockSolver<BlockSolverTraits<PoseDim, LandmarkDim>>` operates on block matrices:
  - Fixed-size traits (e.g., `BlockSolver_6_3` for 6-DOF poses + 3-DOF landmarks, `BlockSolver_7_3` for Sim(3) + landmarks) enable compile-time Eigen fixed-size block math.
  - `BlockSolverX` (`BlockSolverTraits<Eigen::Dynamic, Eigen::Dynamic>`) supports heterogeneous vertex dimensions (e.g., mixing 6-DOF poses, 2-DOF scale/shift vertices, or 8-DOF combined vertices).
- When `marginalized()` vertices are present, `BlockSolver` eliminates them via the **Schur complement** into a reduced camera-only system before invoking the linear solver.

### Linear Solvers (`g2o/solvers/`)
- **`LinearSolverEigen`** ([`linear_solver_eigen.h`](../reference/g2o/g2o/solvers/eigen/linear_solver_eigen.h)): Uses `Eigen::SimplicialLLT<SparseMatrix, Eigen::Upper>` with fill-reducing permutation ordering (`analyzePatternWithPermutation`). Zero external dependencies beyond Eigen; performance comparable to CSparse.
- **`LinearSolverDense`**: Dense Cholesky for small graphs.
- **`LinearSolverPCG`**: Preconditioned Conjugate Gradient for large/iterative solves.
- **`LinearSolverCSparse` / `LinearSolverCholmod`**: SuiteSparse-backed (LGPL).

## 4. Robust Kernels ([`robust_kernel_impl.cpp`](../reference/g2o/g2o/core/robust_kernel_impl.cpp) & [`base_fixed_sized_edge.hpp`](../reference/g2o/g2o/core/base_fixed_sized_edge.hpp))

- **Built-in Kernels:** `Huber`, `PseudoHuber`, `Cauchy`, `GemanMcClure`, `Welsch`, `Fair`, `Tukey`, `Saturated`, `DCS` (Dynamic Covariance Scaling — designed for rejecting false loop closures), plus `RobustKernelScaleDelta`.
- **Quadratic Form Application (`constructQuadraticForm()`):**
  Given squared Mahalanobis error $e^2 = r^T \Omega r$, `robustify(e^2, rho)` returns $\rho = [\rho(e^2),\; \rho'(e^2),\; \rho''(e^2)]$:
  - Weighted gradient: $-\rho'(e^2)\,\Omega\,r$
  - Robustified information matrix `robustInformation(rho)` incorporating $\rho'$ and $\rho''$ so Gauss-Newton / LM steps stay consistent with the robustified cost.

## 5. Built-In Types Relevant to PocketScan

| Module | Key Types | Purpose / Relevance |
| :--- | :--- | :--- |
| `types/sba` | `VertexSE3Expmap`, `EdgeSE3Expmap`, `EdgeProjectXYZ2UV`, `EdgeProjectPSI2UV` | 6-DOF Lie-algebra poses, monocular reprojection BA, and anchored inverse-depth BA (`examples/ba_anchored_inverse_depth`). |
| `types/sim3` | [`VertexSim3Expmap`](../reference/g2o/g2o/types/sim3/types_seven_dof_expmap.h#L68-L110), `EdgeSim3` | 7-DOF pose + scale (with `_fix_scale` toggle) for resolving scale drift across keyframes. |
| `types/icp` | [`EdgeGICP`](../reference/g2o/g2o/types/icp/types_icp.h#L57), `Edge_V_V_GICP` | Point-to-plane / generalized ICP residuals between 6-DOF pose vertices. See [`gicp_sba_demo.cpp`](../reference/g2o/g2o/examples/icp/gicp_sba_demo.cpp) combining GICP + SBA with `BlockSolverX` + `LinearSolverEigen`. |
| `types/slam3d` | `VertexSE3`, `EdgeSE3`, `VertexPointXYZ` | Standard 3D pose-graph vertices and relative-pose constraints. |

## 6. Applying g2o to PocketScan's Bundle Adjustment

PocketScan integrates BSD-only static g2o targets (`core`, `stuff`, `solver_eigen`, `types_slam3d`, `types_sba`, `types_icp`, `types_sim3`) directly via [`app/src/main/cpp/CMakeLists.txt`](../app/src/main/cpp/CMakeLists.txt#L53-L88) with `BUILD_SHARED_LIBS=OFF`, `G2O_USE_LGPL_LIBS=OFF`, `G2O_USE_CHOLMOD=OFF`, `G2O_USE_CSPARSE=OFF`, `G2O_BUILD_APPS=OFF`, `G2O_BUILD_EXAMPLES=OFF`, `G2O_USE_OPENGL=OFF`, reusing PocketScan's Eigen 3.4:

- **Vertex Parameterization:** Separate `VertexSE3Expmap` (6-DOF) + `VertexScaleShift` (2-DOF) vertices (or combined 8-DOF keyframe vertex) solved via `BlockSolverX` + `LinearSolverEigen`.
- **Edges & Robust Kernels:**
  - **Sequential ARCore VIO odometry prior:** `EdgeSE3Expmap` between $k-1 \to k$.
  - **Metric depth anchor prior:** Unary edge on `(s_i, t_i)` from ARCore sparse/raw-depth correspondences to lock global metric scale.
  - **Multi-view depth / point-to-plane surface consistency:** Binary edge between covisible keyframes $(i, j)$ (using `EdgeGICP`-style surface residuals or inverse-depth reprojection) with `RobustKernelHuber` / `RobustKernelCauchy` (and `RobustKernelDCS` on loop closures).
  - **Optional 2D visual reprojection:** `EdgeProjectXYZ2UV` / `EdgeProjectPSI2UV` with `setMarginalized(true)` on 3D landmarks for Schur complement elimination.

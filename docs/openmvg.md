# OpenMVG Architecture & Structure-from-Motion Pipeline Notes

**Reference Repository:** [`reference/openmvg`](../reference/openmvg) (`v2.1.0`, `develop` commit `64508e39`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/pose_graph_optimizer.h`](../app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](../app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/arcore_tracker.h`](../app/src/main/cpp/include/arcore_tracker.h), [`app/src/main/cpp/CMakeLists.txt`](../app/src/main/cpp/CMakeLists.txt)

## Table of Contents

1. [Overview, Licensing, Dependencies & Module Architecture](#1-overview-licensing-dependencies--module-architecture)
2. [Core Data Model, Coordinate Conventions, Camera Models & Serialization](#2-core-data-model-coordinate-conventions-camera-models--serialization)
3. [Front-End: Features, Matching, Pair Generation, Geometric Filtering & Tracks](#3-front-end-features-matching-pair-generation-geometric-filtering--tracks)
4. [Robust Estimation (AC-RANSAC), Multiview Solvers & Triangulation](#4-robust-estimation-ac-ransac-multiview-solvers--triangulation)
5. [L-Infinity Convex Optimization, Rotation/Translation Averaging & LiGT](#5-l-infinity-convex-optimization-rotationtranslation-averaging--ligt)
6. [SfM Pipelines: Incremental (v1 & v2), Global, Stellar, Known-Poses & Localization](#6-sfm-pipelines-incremental-v1--v2-global-stellar-known-poses--localization)
7. [Ceres Bundle Adjustment, Color Harmonization, Frustum Filtering & OpenMVS Bridge](#7-ceres-bundle-adjustment-color-harmonization-frustum-filtering--openmvs-bridge)
8. [Actionable Takeaways for PocketScan, Android NDK Portability & Source Pitfalls](#8-actionable-takeaways-for-pocketscan-android-ndk-portability--source-pitfalls)

---

## 1. Overview, Licensing, Dependencies & Module Architecture

OpenMVG (*open Multiple View Geometry*, `v2.1.0`) is a modular C++17 Structure-from-Motion (SfM) library and CLI suite designed around clean, self-contained multiview geometry primitives, parameter-free **A-Contrario RANSAC (AC-RANSAC)**, **$L_\infty$ convex programming** (COIN-OR OSI/CLP), and four full SfM reconstruction engines (**Incremental v1**, **Incremental v2**, **Global**, and **Stellar**), with native support for both perspective and 360° spherical cameras. Unlike COLMAP and AliceVision, OpenMVG is strictly a sparse SfM / localization library (no dense MVS or meshing), designed to hand off undistorted pinhole scenes to downstream MVS engines such as **OpenMVS** via `openMVG_main_openMVG2openMVS`.

### Licensing & Third-Party Dependencies ([`COPYRIGHT.md`](../reference/openmvg/COPYRIGHT.md), [`src/CMakeLists.txt`](../reference/openmvg/src/CMakeLists.txt))
- **Core license:** **MPL-2.0** across `src/openMVG/` (weak copyleft; file-level).
- **Important non-MPL components to watch:**
  - **`LiGT`** ([`src/openMVG/multiview/LiGT/`](../reference/openmvg/src/openMVG/multiview/LiGT/)): **CC-BY-SA 4.0** + **patent-encumbered** (SJTU VINF group; CC-BY-SA grants no patent license). **Enabled by default** (`OpenMVG_USE_LIGT=ON` → `-DUSE_PATENTED_LIGT`, [`src/CMakeLists.txt:59-68`](../reference/openmvg/src/CMakeLists.txt#L59-L68)); pass `-DOpenMVG_USE_LIGT=OFF` for clean MPL-2.0 / patent-free builds.
  - **`OSI / CLP / CoinUtils`** (`src/dependencies/osi_clp` submodule): **EPL-1.0** (`lib_CoinUtils` forced to C++11, [`src/CMakeLists.txt:394`](../reference/openmvg/src/CMakeLists.txt#L394)).
  - **`vlsift`** ([`src/nonFree/sift/vl/`](../reference/openmvg/src/nonFree/sift/vl/)): **BSD-2-Clause** (VLFeat 0.9.x; placed under `nonFree/` due to the now-expired Lowe SIFT US6711293B1 patent).
  - **`cxsparse`** (optional inside Ceres): **LGPL**; disable or use `EIGEN_SPARSE`.
- **Permissive bundled / fetched dependencies:**
  - `Eigen 3.4.0` (MPL-2.0, compiled with `-DEIGEN_MPL2_ONLY`, [`src/CMakeLists.txt:289`](../reference/openmvg/src/CMakeLists.txt#L289)), `Ceres Solver 1.13.0` (BSD-3-Clause), `Cereal 1.3.x` (BSD-3-Clause submodule, mandatory), `LEMON` (Boost-1.0), `HNSWlib v0.3.4` (Apache-2.0, header-only), `Spectra 1.0.x` (MPL-2.0, header-only, used by LiGT), `EasyExif` / `FAST` / `stlplus3` (BSD), `JPEG`/`PNG`/`TIFF`/`zlib`, and optional `Rerun C++ SDK v0.46.0` (MIT/Apache-2.0, fetched via `FetchContent` when `OpenMVG_USE_RERUN=ON`).
- **Build configuration ([`src/CMakeLists.txt:34-150`](../reference/openmvg/src/CMakeLists.txt#L34-L150)):** CMake ≥ 3.9, C++17 required (`-std=c++17`, `EXTENSIONS OFF`), static libraries by default (`OpenMVG_BUILD_SHARED=OFF`), OpenMP enabled by default (`-DOPENMVG_USE_OPENMP`), OpenCV **not** required (`OpenMVG_USE_OPENCV=OFF`). Calls `OptimizeForArchitecture()` probing host x86 SIMD (`/proc/cpuinfo`) unless overridden with `-DTARGET_ARCHITECTURE=none`.
- **No neural networks:** 100% classical computer vision, geometry, and optimization.

### Module Dependency Graph ([`src/openMVG/CMakeLists.txt`](../reference/openmvg/src/openMVG/CMakeLists.txt))

| Module / Target | Kind | Key Responsibilities & Dependencies |
| :--- | :---: | :--- |
| `openMVG_numeric`, `openMVG_system` | Static | Eigen typedefs (`Mat`, `Vec3`, `Mat3`, `sMat`), `L1Solver` ADMM, cubic/quartic solvers (`poly.h`), progress/timer/CPU helpers. |
| `openMVG_camera`, `openMVG_geodesy`, `openMVG_graph`, `openMVG_svg` | Header-only (`INTERFACE`) | 6 camera models + `cereal` IO; WGS84↔ECEF/UTM; LEMON bi-edge & triplet graph utilities; SVG match/graph debug export. |
| `openMVG_exif`, `openMVG_image` | Static | EasyExif wrapper + sensor-width DB; `Image<T>`, Gaussian scale-space, FED nonlinear diffusion, JPEG/PNG/TIFF I/O. |
| `openMVG_linearProgramming`, `openMVG_lInftyComputerVision` | Static | Generic dense/sparse LP + bisection over COIN-OR OSI/CLP; Kahl–Hartley $L_\infty$ triangulation, resection, translation+structure, and global translation LP builders. |
| `openMVG_multiview`, `openMVG_geometry` | Static | Minimal solvers (5/8/3-pt E, 7/8-pt F, 4-pt H, 6-pt DLT, 4× P3P, UP2P), 2/N-view triangulation, L1/L2 rotation averaging, SoftL1/L2-chordal translation averaging, optional LiGT; `Pose3`, `Similarity3`, half-space intersection, convex hull. |
| `openMVG_robust_estimation` | Static + Headers | Header-only `ACRANSAC`, `RANSAC`, `LMeds`, `MaxConsensus`, `GuidedMatching` (+ fast perimeter-bucketed F); compiled `GMSFilter`. |
| `openMVG_features`, `vlsift` | Static | `Image_describer`, `Regions`, clean-room `SIFT_Anatomy`, `AKAZE` (`MSURF`/`MLDB`/`LIOP`), `TBMR`, `MSER`, `Dipole`, `FAST`; VLFeat `SIFT_Image_describer`. |
| `openMVG_matching`, `openMVG_kvld`, `openMVG_matching_image_collection` | Static | `BruteForce`, `CascadeHasher`, `HNSW` (L2/L1/Hamming), Lowe ratio & symmetric filters, KVLD; `Pair_Builder`, VLAD, 5 AC-RANSAC geometric filters. |
| `openMVG_sfm` (+ header-only `tracks/`, `color_harmonization/`) | Static | `SfM_Data` + `cereal`/PLY/BAF I/O, Incremental v1/v2, Global, Stellar, Known-Poses, Localization, Ceres BA, frustum/outlier filters, global $L_\infty$ quantile color harmonization. |

---

## 2. Core Data Model, Coordinate Conventions, Camera Models & Serialization

### Coordinate Frame, `Pose3` & `Similarity3` ([`pose3.hpp`](../reference/openmvg/src/openMVG/geometry/pose3.hpp#L23-L154), [`Similarity3.cpp`](../reference/openmvg/src/openMVG/geometry/Similarity3.cpp#L15-L44))
- **Camera coordinate convention:** Right-handed CV frame (`+X` right, `+Y` down, `+Z` forward), matching PocketScan's CV convention and OpenMVS.
- **`geometry::Pose3`:** Stores **world-to-camera rotation** $R \in SO(3)$ (`rotation_`) and **world camera center** $\mathbf{C} \in \mathbb{R}^3$ (`center_`), deriving translation $\mathbf{t} = -R\mathbf{C}$:
  $$\mathbf{X}_c = \text{pose}(\mathbf{X}_w) = R(\mathbf{X}_w - \mathbf{C}) = R\mathbf{X}_w + \mathbf{t}, \qquad P_{\text{ext}} = [R \mid -R\mathbf{C}]$$
  - Composition: $(R_1, \mathbf{C}_1) \circ (R_2, \mathbf{C}_2) = (R_1 R_2,\; \mathbf{C}_2 + R_2^\top \mathbf{C}_1)$.
  - Inverse: $(R, \mathbf{C})^{-1} = (R^\top,\; -R\mathbf{C}) = (R^\top, \mathbf{t})$.
  - *Convention shift in Ceres BA:* Ceres pose blocks store `[angle_axis(R), t]` (`t = -RC`), **not** `C`, evaluating `AngleAxisRotatePoint(r, X) + t` and recovering $\mathbf{C} = -R^\top \mathbf{t}$ on writeback ([`sfm_data_BA_ceres.cpp:255-270, 500-524`](../reference/openmvg/src/openMVG/sfm/sfm_data_BA_ceres.cpp#L255-L270)).
- **`geometry::Similarity3`:** Stores `(Pose3 pose_, double scale_)`, mapping points via $S(\mathbf{X}) = s R(\mathbf{X} - \mathbf{C})$ and poses via $S(R_p, \mathbf{C}_p) = (R_p R^\top,\; S(\mathbf{C}_p))$. *(Note: `Similarity3::inverse()` has a math bug when $s \ne 1, \mathbf{C} \ne 0$; see §8.)*

### `SfM_Data`, Priors, Geodesy & Serialization ([`sfm_data.hpp`](../reference/openmvg/src/openMVG/sfm/sfm_data.hpp#L24-L75), [`sfm_view_priors.hpp`](../reference/openmvg/src/openMVG/sfm/sfm_view_priors.hpp#L27-L98), [`sfm_data_io_cereal.cpp`](../reference/openmvg/src/openMVG/sfm/sfm_data_io_cereal.cpp))
- **`SfM_Data`** stores five `std::unordered_map<uint32_t, ...>` tables keyed by `IndexT` (`UndefinedIndexT = 0xFFFFFFFF`):
  - `views` (`std::shared_ptr<View>`): `s_Img_path`, `id_view`, `id_intrinsic`, `id_pose`, `ui_width`, `ui_height`. Separating `id_pose` and `id_intrinsic` from `id_view` allows shared camera calibrations and multi-camera rig modeling (though Global SfM skips multi-view shared poses).
  - `ViewPriors : public View`: adds GPS/RTK `pose_center_` + `center_weight_` (used in Ceres BA) and `pose_rotation_` + `rotation_weight_` (unfinished: never used in BA, Cereal I/O commented out, setter omits `b_use_pose_rotation_ = true`).
  - `poses` (`Pose3`), `intrinsics` (`std::shared_ptr<IntrinsicBase>`), `structure` (`Landmark { Vec3 X; Observations obs; }` where `Observation { Vec2 x; IndexT id_feat; }` stores **raw distorted** pixels), and `control_points` (GCPs as `Landmarks`).
- **Geodesy ([`geodesy.hpp`](../reference/openmvg/src/openMVG/geodesy/geodesy.hpp#L23-L153)):** WGS84 (`a = 6378137.0 m`, `b = 6356752.314245 m`) `lla_to_ecef`, Bowring closed-form `ecef_to_lla`, and Karney/Krüger 10th-order `lla_to_utm`.
- **EXIF ([`exif_IO_EasyExif.cpp`](../reference/openmvg/src/openMVG/exif/exif_IO_EasyExif.cpp)):** Wraps `easyexif` for focal length, 35mm-equivalent focal, GPS LLA, and camera make/model matched against semicolon-delimited `sensor_width_camera_database.txt` ($f_{\text{px}} = \max(w, h)\cdot f_{\text{mm}} / w_{\text{sensor}}$).
- **Serialization (`ESfM_Data` bitmask `VIEWS|EXTRINSICS|INTRINSICS|STRUCTURE|CONTROL_POINTS`):**
  - Read/Write via `cereal`: `.json`, `.bin` (`PortableBinaryArchive`), `.xml` (schema `"0.3"`, backward-compatible down to `"0.1"`). `ValidIds()` rejects orphan poses/intrinsics not referenced by any view.
  - Export-only: `.ply` (cameras green, priors blue, landmarks white, GCPs red) and `.baf` (ASCII bundle adjustment file + `_imgList.txt`).

### Camera Models (`EINTRINSIC`, [`src/openMVG/cameras/`](../reference/openmvg/src/openMVG/cameras/))
OpenMVG implements **6 valid camera models** (`Camera_Common.hpp:39-72`). All pinhole models enforce a **single focal length** ($f_x = f_y = f$, zero skew), `ima2cam(p) = (p - c0)/f`, `cam2ima(p) = f*p + c0`, and `project(X) = cam2ima(add_disto(X_xy / X_z))`:

| Model (`EINTRINSIC`) | Class | Params (`getParams()`) | Distortion / Projection & Undistortion (`remove_disto`) |
| :--- | :--- | :---: | :--- |
| `PINHOLE_CAMERA` (1) | `Pinhole_Intrinsic` | `[f, u0, v0]` (3) | Ideal pinhole, no distortion (`have_disto() = false`). |
| `PINHOLE_CAMERA_RADIAL1` (2) | `Pinhole_Intrinsic_Radial_K1` | `[f, u0, v0, k1]` (4) | $\mathbf{p}_d = \mathbf{p}(1 + k_1 r^2)$. Undistortion solves $r_u^2(1+k_1 r_u^2)^2 = r_d^2$ via `bisection_Radius_Solve` ($\epsilon = 10^{-10}$, no max-iter cap). |
| `PINHOLE_CAMERA_RADIAL3` (3) | `Pinhole_Intrinsic_Radial_K3` | `[f, u0, v0, k1, k2, k3]` (6) | $\mathbf{p}_d = \mathbf{p}(1 + k_1 r^2 + k_2 r^4 + k_3 r^6)$; same bisection solver ($\epsilon = 10^{-10}$). Default in `SfMInit_ImageListing`. |
| `PINHOLE_CAMERA_BROWN` (4) | `Pinhole_Intrinsic_Brown_T2` | `[f, u0, v0, k1, k2, k3, t1, t2]` (8) | Radial $k_{1..3}$ + OpenCV tangential $d_x = t_2(r^2+2x^2) + 2t_1 xy$, $d_y = t_1(r^2+2y^2) + 2t_2 xy$. Undistortion uses Heikkilä fixed-point iteration ($\|\Delta\|_1 \le 10^{-10}$, no max-iter cap). |
| `PINHOLE_CAMERA_FISHEYE` (5) | `Pinhole_Intrinsic_Fisheye` | `[f, u0, v0, k1, k2, k3, k4]` (7) | OpenCV Kannala–Brandt equidistant: $\theta = \arctan r$, $\theta_d = \theta + k_1\theta^3 + k_2\theta^5 + k_3\theta^7 + k_4\theta^9$, $\mathbf{p}_d = (\theta_d/r)\mathbf{p}$. Undistortion runs **10** fixed-point iterations $\theta \leftarrow \theta_d / (1 + \sum k_m \theta^{2m})$. |
| `CAMERA_SPHERICAL` (7) | `Intrinsic_Spherical` | `[]` (0) | 2:1 equirectangular with $S = \max(w, h)$: $u = (p_x - w/2)/S,\; v = (p_y - h/2)/S$; $\text{lon} = 2\pi u,\; \text{lat} = -2\pi v$; bearing $\mathbf{b} = (\cos\text{lat}\sin\text{lon},\; -\sin\text{lat},\; \cos\text{lat}\cos\text{lon})^\top$. |

> **Important API Caveat ([`Camera_Pinhole.hpp:132-135`](../reference/openmvg/src/openMVG/cameras/Camera_Pinhole.hpp#L132-L135)):** `Pinhole_Intrinsic::operator()(points)` computes unit bearing vectors as $\widehat{K^{-1}\tilde{\mathbf{p}}}$ and is **not overridden** by the 4 distorted subclasses. Callers must call `cam->get_ud_pixel(p)` first before lifting to bearing vectors.

---

## 3. Front-End: Features, Matching, Pair Generation, Geometric Filtering & Tracks

### Feature Extraction ([`src/openMVG/features/`](../reference/openmvg/src/openMVG/features/), [`src/nonFree/sift/`](../reference/openmvg/src/nonFree/sift/))
- **`Regions` abstraction:** `Scalar_Regions<FeatT, T, L>` (squared L2 distance) and `Binary_Regions<FeatT, L>` (squared Hamming distance). Feature primitives: `PointFeature(x, y)`, `SIOPointFeature(+scale, orientation)`, and `AffinePointFeature(+ellipse)`.
- **SIFT (2 implementations, both default to RootSIFT `512 * sqrt(d / ||d||_1)`, 128-D `uchar`):**
  1. **VLFeat `SIFT_Image_describer`** ([`SIFT_describer.hpp:44-232`](../reference/openmvg/src/nonFree/sift/SIFT_describer.hpp#L44-L232)): `first_octave = 0`, `num_octaves = 6`, `num_scales = 3`, `edge_threshold = 10.0`, `peak_threshold = 0.04` (`NORMAL`), `0.01` (`HIGH`), `0.01` + `first_octave = -1` (`ULTRA`); up to 4 orientations per keypoint (or upright `0.0`).
  2. **Clean-room MPL-2.0 `SIFT_Anatomy_Image_describer`** ([`features/sift/`](../reference/openmvg/src/openMVG/features/sift/), Rey Otero & Delbracio IPOL 2013): `sigma_min = 1.6`, 26-neighbor 3D DoG extrema, 5 spatial Taylor steps, 36-bin smoothed orientation histogram (peaks $> 0.8\max$), 4×4×8 trilinear histogram with L2-clip `0.2`.
- **AKAZE ([`features/akaze/AKAZE.cpp`](../reference/openmvg/src/openMVG/features/akaze/AKAZE.cpp), [`image_diffusion.hpp`](../reference/openmvg/src/openMVG/image/image_diffusion.hpp)):**
  - `4` octaves × `4` slices, $\sigma_0 = 1.6$, Hessian threshold `8e-4` (`NORMAL`), `8e-5` (`HIGH`), `8e-6` (`ULTRA`).
  - Nonlinear scale space via **Fast Explicit Diffusion (FED)** ($\tau_{\max} = 0.25$) using **Perona–Malik G2** diffusivity $g(\nabla L) = (1 + \|\nabla L\|^2/k^2)^{-1}$ ($k$ = 70th-percentile gradient magnitude, decayed $0.75\times$ per octave).
  - Three descriptors: **`AKAZE_MSURF`** (64-D `float`, 4×4 overlapping subregions), **`AKAZE_MLDB`** (486-bit binary packed into 64 bytes from $2\times 2, 3\times 3, 4\times 4$ intensity/gradient grids), and **`AKAZE_LIOP`** (144-D `uchar`, intrinsically rotation-invariant local intensity order patterns).
- **Additional detectors/descriptors:** `TBMR` (4-connected Max/Min-tree affine Morse regions, Xu et al. TIP 2014), `MSER` (Nistér–Stewénius linear-time), `Dipole` (20-D radial float descriptor), and Rosten `FAST` (`fast9..12`).

### Descriptor Matching & Pair Generation ([`src/openMVG/matching/`](../reference/openmvg/src/openMVG/matching/), [`matching_image_collection/`](../reference/openmvg/src/openMVG/matching_image_collection/))
- **FLANN was removed in OpenMVG 2.x** and replaced by **HNSWlib** (`v0.3.4`). Supported `EMatcherType` backends (`matcher_type.hpp:15-23`):
  1. **`BRUTE_FORCE_L2` / `BRUTE_FORCE_HAMMING`** (`ArrayMatcherBruteForce`): `Eigen::Map` + `std::async` across hardware threads; Hamming uses 64-bit XOR + `std::bitset::count()`.
  2. **`CASCADE_HASHING_L2` (`CascadeHasher`, default for scalar `AUTO`)**: Cheng et al. CVPR 2014; zero-centers all views with a global mean descriptor, projects onto 128-bit primary binary hash + `6` secondary 10-bit bucket tables (`1024` buckets/group), bucket-sorts colliding candidates by primary Hamming distance, and evaluates exact squared L2 on the top `10` candidates (`kNumTopCandidates = 10`, [`cascade_hasher.hpp:252`](../reference/openmvg/src/openMVG/matching/cascade_hasher.hpp#L252)).
  3. **`HNSW_L2` / `HNSW_L1` / `HNSW_HAMMING` (`HNSWMatcher`, default for binary `AUTO`)**: `M = 16`, `efConstruction = 100`, parallel OpenMP index build, query `ef = 16` for `NN <= 2` ([`matcher_hnsw.hpp:97, 164-168`](../reference/openmvg/src/openMVG/matching/matcher_hnsw.hpp#L97)).
- **Filtering:** Lowe distance-ratio test (`RegionsMatcherT::MatchDistanceRatio`, default `0.8` in CLI; automatically squares ratio for squared-L2 metrics), optional symmetric mutual-NN check, **KVLD** (Liu & Marlet ECCV 2012, 10-segment × 8-orientation virtual line descriptors, $K = 3$, threshold `0.35`, [`kvld.cpp`](../reference/openmvg/src/openMVG/matching/kvld/kvld.cpp)), and **GMS** (Bian et al. CVPR 2017, $20\times 20$ grid with 4 shifted subgrids, `threshold_factor = 12`—double the paper's 6 to suppress false positives, [`gms_filter.hpp`](../reference/openmvg/src/openMVG/robust_estimation/gms_filter.hpp)).
- **Pair Generators (`Pair_Builder.hpp`, `main_ListMatchingPairs.cpp`, `Vlad.hpp`):** Exhaustive $\binom{N}{2}$, contiguous video overlap `[I+1..I+overlap]`, GPS/pose-prior 3D nearest neighbors (`PAIR_MODE_NEIGHBORHOOD`), user pair files, preemptive matching (`-P 200`, keeping pairs with $\ge 8\%$ ratio-verified top-scale matches), and VLAD image retrieval (128-word k-means codebook + power-law residual normalization).

### Geometric Filtering, Guided Matching & Tracks ([`matching_image_collection/`](../reference/openmvg/src/openMVG/matching_image_collection/), [`tracks.hpp`](../reference/openmvg/src/openMVG/tracks/tracks.hpp))
- **5 AC-RANSAC Geometric Filters** (all require `vec_inliers.size() > 2.5 * MINIMUM_SAMPLES`, default `max_iter = 1024`, CLI `2048` with `4.0` px upper bound):
  - `GeometricFilter_FMatrix_AC` (7-pt F, ≥ 18 inliers), `GeometricFilter_EMatrix_AC` (5-pt E, ≥ 13 inliers; CLI adds `>= 50` inliers and `>= 0.3` inlier/putative ratio), `GeometricFilter_HMatrix_AC` (4-pt H, ≥ 11 inliers), `GeometricFilter_ESphericalMatrix_AC_Angular<isUpright>` (8-pt E ≥ 21 inliers or 3-pt upright E ≥ 8 inliers + cheirality), and `GeometricFilter_EOMatrix_RA` (3-pt orthographic E, ≥ 8 inliers).
- **Guided Matching ([`guided_matching.hpp`](../reference/openmvg/src/openMVG/robust_estimation/guided_matching.hpp)):** Exhaustive $O(N_L N_R)$ geometric + descriptor-ratio matching (`0.6`), plus **`GuidedMatching_Fundamental_Fast`** (Shah et al. WACV 2015, [`L299-396`](../reference/openmvg/src/openMVG/robust_estimation/guided_matching.hpp#L299-L396)) which buckets left epipolar lines $l = F x_L$ onto the $2(W_R + H_R - 2)$ image perimeter pixels to restrict per-point search along the epipolar band.
- **Track Building (`TracksBuilder`, [`tracks.hpp:59-196`](../reference/openmvg/src/openMVG/tracks/tracks.hpp#L59-L196)):** Maps `(imageId, featId)` to dense indices via sorted `flat_pair_map`, unions pairwise matches via path-compressed `UnionFind`, and applies **all-or-nothing conflict ("fork") rejection** in `Filter(minLength = 2)`: if any connected component contains two distinct features from the same image, the entire track is discarded.

---

## 4. Robust Estimation (AC-RANSAC), Multiview Solvers & Triangulation

### A-Contrario RANSAC (`ACRANSAC`, [`robust_estimator_ACRansac.hpp`](../reference/openmvg/src/openMVG/robust_estimation/robust_estimator_ACRansac.hpp), [`robust_estimator_ACRansacKernelAdaptator.hpp`](../reference/openmvg/src/openMVG/robust_estimation/robust_estimator_ACRansacKernelAdaptator.hpp))
Instead of requiring a fixed inlier threshold, AC-RANSAC (Moisan, Moulon & Monasse, IJCV 2012) minimizes the **Number of False Alarms (NFA)** across all support sizes $k \in [s+1, n]$ with sorted residuals $\varepsilon_{(k)}$:
$$\log_{10}\text{NFA}(k, \varepsilon_{(k)}) = \log_{10}\!\big(M(n - s)\big) + (k - s)\,\big(\log_{10}\alpha_0 + m_e\log_{10}(\varepsilon_{(k)} + \epsilon_{\text{float}})\big) + \log_{10}\binom{n}{k} + \log_{10}\binom{k}{s}$$
- **Background probability parametrizations (`ACParametrizationHelper`):**
  - `POINT_TO_LINE` (F/E, $d=1$): $\log_{10}\alpha_0 = \log_{10}\!\big(\frac{2\sqrt{w^2+h^2}}{w h s}\big)$, $m_e = 0.5$ (squared residuals).
  - `POINT_TO_POINT` (H/Resection, $d=2$): $\log_{10}\alpha_0 = \log_{10}\!\big(\frac{\pi}{w h s^2}\big)$, $m_e = 1.0$.
  - `RADIAN_ANGLE` (Spherical E): $\log_{10}\alpha_0 = \log_{10}(0.5)$, $m_e = 0.25$.
- **Fast evaluation & iteration schedule:**
  - When `precision == +inf`, sorts all residuals ($O(n\log n)$). When a finite upper bound `precision` is given, runs a **20-bin cumulative histogram** NFA evaluation (`bquantified_nfa_evaluation = true`) to avoid sorting, starts in fast MAX-CONSENSUS pre-check mode (exiting early after 20% of iterations if no model reaches `> 2.5 * MINIMUM_SAMPLES`), and reserves **10% of the budget (`nIterReserve = maxIter / 10`)** for **focused sampling** drawn solely from the current inlier set once the first meaningful model ($\log_{10}\text{NFA} < 0$) is discovered.
- **Other estimators:** Adaptive `RANSAC` (`max_iter = 100..4096`, $p_{\text{out}} = 10^{-2}$), `LeastMedianOfSquares` (Rousseeuw–Leroy finite-sample ICDF table), and `MaxConsensus`.

### Minimal Solvers ([`src/openMVG/multiview/`](../reference/openmvg/src/openMVG/multiview/))
- **Relative Pose:**
  - **5-Pt Essential** (`FivePointSolver`, [`solver_essential_five_point.cpp`](../reference/openmvg/src/openMVG/multiview/solver_essential_five_point.cpp)): Stewénius–Engels–Nistér (2006) Gröbner basis—4D nullspace via `SelfAdjointEigenSolver(A^T A)`, 10 cubic constraints in 20 monomials, `FullPivLU` elimination to $10\times 10$ action matrix eigendecomposition (up to 10 real solutions). Disambiguated across 4 twisted poses via cheirality requiring `second_best / best < 0.7`.
  - **8-Pt Essential / Spherical** (`EightPointRelativePoseSolver` + `AngularError` $= |\arcsin(\mathbf{x}_2^\top \widehat{E\mathbf{x}_1})|$), **3-Pt Orthographic E** (Oskarsson JMIV 2017 biquadratic), **3-Pt Upright E** (Choi–Kim 2018 linear), **2-Pt Translation from Known Rotation** (Kneip ECCV 2012: $\mathbf{c} = \widehat{(\mathbf{f}_1 \times \mathbf{f}_1') \times (\mathbf{f}_2 \times \mathbf{f}_2')}$).
  - **7-Pt & 8-Pt Fundamental** (`SampsonError`, `SymmetricEpipolarDistanceError`, `EpipolarDistanceError`), **4-Pt Homography** (`AsymmetricError`), **2D/3D Affine**, and **3D Similarity (`FindRTS`/`Refine_RTS`)** (Umeyama + 2-stage Eigen LM).
- **Absolute Pose / Resection (`resection::SolverType`, [`solver_resection.hpp`](../reference/openmvg/src/openMVG/multiview/solver_resection.hpp)):** *(Note: OpenMVG has **no EPnP** solver.)*
  - **`P3P_DING_CVPR23` (DEFAULT, [`solver_resection_p3p_ding.cpp`](../reference/openmvg/src/openMVG/multiview/solver_resection_p3p_ding.cpp)):** Permutes longest edge $a_{12}$, solves depressed cubic for degenerate conic pencil, splits conic into line pair via adjugate, solves quadratics + 5-iter Gauss–Newton depth polish.
  - **`P3P_NORDBERG_ECCV18` (Lambda Twist):** 5-case cubic Newton solver + custom rank-2 eigendecomposition + 5-iter Gauss–Newton depth polish with L1-residual rollback.
  - **`P3P_KE_CVPR17`** (quartic + 2-iter Newton polish) & **`P3P_KNEIP_CVPR11`** (Ferrari quartic).
  - **`UP2P_KUKELOVA_ACCV10`:** 2-pt upright/gravity-aligned solver (PoseLib port, 1-DoF Y-axis Cayley yaw + 3-DoF translation).
  - **`DLT_6POINTS` (`SixPointResectionSolver`):** Shift by $-X_0$, SVD nullspace (`sigma_10 / sigma_0 > 1e-5`), `KRt_From_P` decomposition for unknown-intrinsic views.

### Triangulation Methods ([`triangulation.cpp`](../reference/openmvg/src/openMVG/multiview/triangulation.cpp), [`triangulation_nview.cpp`](../reference/openmvg/src/openMVG/multiview/triangulation_nview.cpp))
Given relative pose $(R, \mathbf{t})$ and unit bearing vectors $\mathbf{m}_0 = R\mathbf{x}_0,\; \mathbf{m}_1 = \mathbf{x}_1$:
1. **`INVERSE_DEPTH_WEIGHTED_MIDPOINT` (DEFAULT, Lee & Civera BMVC 2019, [`triangulation.cpp:176-216`](../reference/openmvg/src/openMVG/multiview/triangulation.cpp#L176-L216)):** With $p = \|\mathbf{m}_0 \times \mathbf{m}_1\|$, $q = \|\mathbf{m}_0 \times \mathbf{t}\|$, $r = \|\mathbf{m}_1 \times \mathbf{t}\|$:
   $$\mathbf{x}_1' = \frac{q}{q + r}\!\left(\mathbf{t} + \frac{r}{p}(\mathbf{m}_0 + \mathbf{m}_1)\right), \qquad \mathbf{X} = R_1^\top(\mathbf{x}_1' - \mathbf{t}_1)$$
   validated by the closed-form 4-sign adequacy inequality $\| \mathbf{t} + \frac{r}{p}\mathbf{m}_0 - \frac{q}{p}\mathbf{m}_1 \|^2 < \min_{\text{other 3 signs}}$. Fast, closed-form, spherical-safe, and accurate at low parallax.
2. **`L1_ANGULAR`** & **`LINFINITY_ANGULAR`** (Lee & Civera ICCV 2019): Closed-form angular projection of either the weaker ray (L1) or both rays onto the bisector epipolar plane (L∞), followed by exact ray intersection.
3. **`DIRECT_LINEAR_TRANSFORM`** (4×4 SVD DLT; fails on equatorial spherical rays with $x_z = 0$).
4. **N-view triangulation:** `TriangulateNView` ($3N \times (4+N)$ SVD) and **`TriangulateNViewAlgebraic`** ($O(N)$ symmetric $4\times 4$ eigendecomposition of $\sum_i P_i^\top (I - \hat{\mathbf{x}}_i\hat{\mathbf{x}}_i^\top) P_i$, spherical-safe).

---

## 5. L-Infinity Convex Optimization, Rotation/Translation Averaging & LiGT

### L-Infinity Convex Framework ([`src/openMVG/linearProgramming/`](../reference/openmvg/src/openMVG/linearProgramming/))
- **Solver & Bisection:** Wraps **COIN-OR OSI/CLP** (`OSI_CLP_SolverWrapper`; no MOSEK backend). Generic `BisectionLP` ([`bisectionLP.hpp:26-78`](../reference/openmvg/src/openMVG/linearProgramming/bisectionLP.hpp#L26-L78)) bisects quasiconvex minimax error $\gamma \in [0, 1]$ (`eps = 1e-8`, `maxIter = 20`), reloading LP constraints each step.
- **Kahl & Hartley (2008) `lInfinityCV` box-approximation LPs** (replacing SOCP with linear simplex constraints $|u_{\text{proj}} - u| \le \gamma$, $|v_{\text{proj}} - v| \le \gamma$):
  1. `triangulation.{hpp,cpp}` ($5N_{\text{cam}}$ dense constraints, 3 vars),
  2. `resection.{hpp,cpp}` ($5N_{\text{obs}}$ sparse constraints, 11 vars with $p_{34} = 1$),
  3. `tijsAndXis_From_xi_Ri.{hpp,cpp}` (known-rotation translation + structure, cheirality $(R_i X_j + t_i)_z \ge 1$ fixing scale),
  4. `tijsAndXis_From_xi_Ri_noise.{hpp,cpp}` (Olsson–Eriksson–Hartley CVPR 2010: adds $3N_{\text{obs}}$ nonnegative slack vars minimizing $\sum \|s_k\|_1$ in one LP without bisection),
  5. `triplet_tijsAndXis_kernel.{hpp,cpp}` (4-track minimal solver running only `maxIter = 2` bisection steps inside Global SfM triplet AC-RANSAC), and
  6. `global_translations_fromTij.{hpp,cpp}` (direct minimax LP for global translations; see below).

### Global Rotation Averaging ([`rotation_averaging_l2.cpp`](../reference/openmvg/src/openMVG/multiview/rotation_averaging_l2.cpp), [`rotation_averaging_l1.cpp`](../reference/openmvg/src/openMVG/multiview/rotation_averaging_l1.cpp))
1. **L2 Chordal (`ROTATION_AVERAGING_L2`):**
   - `L2RotationAveraging` (Martinec 2008): builds sparse $3m \times 3n$ system $w_{ij}(R_j - R_{ij} R_i) = 0$, converts $A^\top A$ to a **dense** $3n \times 3n$ matrix (`L138` — $O(n^3)$ scalability ceiling), takes the 3 smallest eigenvectors, projects onto $SO(3)$ via SVD, and fixes $R_0 = I$.
   - `L2RotationAveraging_Refine`: Ceres `SPARSE_NORMAL_CHOLESKY` nonlinear refinement minimizing $\sum \rho_{\text{SoftL1}}\!\big(\|w_{ij}\operatorname{Log}(R_j R_i^\top R_{ij}^\top)\|_2;\; 0.03 w_{ij}\big)$.
2. **L1 + IRLS (`ROTATION_AVERAGING_L1`, Chatterjee & Govindu ICCV 2013):**
   - Initializes via Kruskal Maximum Spanning Tree rooted at `nMainViewID`.
   - Linearizes on $\mathfrak{so}(3)$ with residuals $b_r = \operatorname{Log}(R_j^\top R_{ij} R_i)$:
     - **Stage 1 (`SolveL1RA`):** Solves $\|Ax - b\|_1$ via **ADMM** (`openMVG::L1Solver<sMat>` in [`l1_solver_admm.hpp`](../reference/openmvg/src/openMVG/numeric/l1_solver_admm.hpp), `rho = 1.0`, `maxIter = 1000`, up to 32 outer updates).
     - **Stage 2 (`SolveIRLS`):** Up to 32 `SimplicialLDLT` solves with **Geman–McClure** weights $w_k = \sigma^2 / (e_k^2 + \sigma^2)^2$ ($\sigma = 5^\circ$).
   - **Outlier filter:** Rejects relative edges exceeding Hampel X84 cutoff ($\text{median} + 5.2\cdot\text{MAD}$).

### Global Translation Averaging & LiGT ([`GlobalSfM_translation_averaging.cpp`](../reference/openmvg/src/openMVG/sfm/pipelines/global/GlobalSfM_translation_averaging.cpp))
All four solvers begin by estimating trifocal relative translations over triangles of the global-rotation graph (`Estimate_T_triplet`, $\ge 30$ 3-view tracks, 320-iter AC-RANSAC, keeping triplets with $> 30$ inliers and $> 33\%$ support) so relative scales within each triplet are coupled (handling collinear camera trajectories):
1. **`TRANSLATION_AVERAGING_L1`** *(actually an $L_\infty$ minimax LP via `OSI_CLP`)*: $\min \gamma$ s.t. $\|t_j - R_{ij} t_i - \lambda_g t_{ij}\|_\infty \le \gamma$, $t_0 = 0$, $\lambda_g \ge 1$ (one scale $\lambda_g$ per triplet group).
2. **`TRANSLATION_AVERAGING_SOFTL1` (CLI default, [`translation_averaging_solver_softl1.cpp`](../reference/openmvg/src/openMVG/multiview/translation_averaging_solver_softl1.cpp)):** Ceres `SPARSE_NORMAL_CHOLESKY` minimizing $\sum_g \sum_{(i,j)\in g} \rho_{\text{SoftL1}}(\|t_j - R_{ij} t_i - s_g t_{ij}\|_2^2;\; 0.01) + \sum_g \max(0, 1 - s_g)^2$ ($t_0 = 0$).
3. **`TRANSLATION_AVERAGING_L2_DISTANCE_CHORDAL`** (Wilson & Snavely 1DSfM, [`translation_averaging_solver_l2_chordal.cpp`](../reference/openmvg/src/openMVG/multiview/translation_averaging_solver_l2_chordal.cpp)): Ceres minimizing $\sum w_{ij}^2 \| \frac{C_j - C_i}{\|C_j - C_i\|} - \hat{u}_{ij} \|_2^2$ directly on camera centers ($C_0 = 0$, random init, no robust loss in Global SfM).
4. **`TRANSLATION_LIGT`** (Cai et al. T-PAMI 2021, [`multiview/LiGT/`](../reference/openmvg/src/openMVG/multiview/LiGT/), CC-BY-SA / patented): Algebraically eliminates 3D points per track using the max-parallax base pair $(l, r)$ with $\mathbf{a}_{lr} = ((R_{lr}\mathbf{x}_l) \times \mathbf{x}_r)^\top [\mathbf{x}_r]_\times$ and $\theta_{lr} = \|\mathbf{x}_r \times (R_{lr}\mathbf{x}_l)\|_2^2$, forming pose-only linear equations $B C_r + C C_i - (B+C) C_l = 0$ where $B = [\mathbf{x}_i]_\times (R_{li}\mathbf{x}_l)\mathbf{a}_{lr} R_r$ and $C = \theta_{lr}[\mathbf{x}_i]_\times R_i$. Accumulates dense $L^\top L \in \mathbb{R}^{(3N-3)\times(3N-3)}$, extracts nullspace via `Spectra::SymEigsShiftSolver(sigma=0)`, and disambiguates global sign via majority vote of cheirality matrix $A_{lr} v$.

---

## 6. SfM Pipelines: Incremental (v1 & v2), Global, Stellar, Known-Poses & Localization

### 6.1 Sequential / Incremental SfM v1 vs. v2 ([`sequential_SfM.cpp`](../reference/openmvg/src/openMVG/sfm/pipelines/sequential/sequential_SfM.cpp), [`sequential_SfM2.cpp`](../reference/openmvg/src/openMVG/sfm/pipelines/sequential/sequential_SfM2.cpp))

| Stage | Incremental v1 (`SequentialSfMReconstructionEngine`) | Incremental v2 (`SequentialSfMReconstructionEngine2`) |
| :--- | :--- | :--- |
| **Initialization** | Ranks pairs by median triangulation angle in $(3^\circ, 60^\circ)$ with $> 100$ E-inliers (no H-ratio test); 2-view Ceres BA + filter ($> 2^\circ$). Fallback: top-20 match counts. | Pluggable `SfMSceneInitializer`: `EXISTING_POSE`, `MAX_PAIR` (top match count, no BA/parallax check), or `STELLAR` (N-camera star pod via `Stellar_Solver`). |
| **Next-Best-View** | Selects batch of views with 2D–3D track count $> 0.75 \times \max$. Failed views are **permanently erased** (never retried). | Two-tier coverage ratio `{0.2, 0.0}`: evaluates **all** remaining views in parallel (OpenMP), requiring `inlier_ratio > 0.5` + `> 2.5 * minSamples`. Failed views are **retried** on later rounds. |
| **Triangulation** | Incrementally triangulates newly observed 2-view tracks per resected view (`Triangulate2View`, $> 2^\circ$, error $< \max(4, \text{ACTh})$). | **Full re-triangulation every round** via N-view MSAC (`SfM_Data_Structure_Computation_Robust`, 4 px, min 2 inliers). |
| **BA & Cleaning** | Loops `BA()` while `badTrackRejector(4 px, 2°) > 50`, then `eraseUnstablePoses(6, 2)`. Ignores `extrinsic_refinement_options_`. | Single `BA()` (respects `extrinsic_refinement_options_`) → `RemoveOutliers(2°, 4 px)` → `eraseUnstablePoses` per round + final BA. |

### 6.2 Global SfM ([`sfm_global_engine_relative_motions.cpp`](../reference/openmvg/src/openMVG/sfm/pipelines/global/sfm_global_engine_relative_motions.cpp))
```
Bi-Edge Pruning → Pairwise Relative Pose + 2-View BA (Relative_Pose_Engine)
  → Triplet Cycle Consistency (< 5°) + Bi-Edge Pruning → Global Rotation Averaging (L2 or L1-IRLS)
  → Edge-Cover Triplet Translations (L∞ AC-RANSAC) → Bi-Edge Pruning → Global Translation Averaging (SoftL1 / L∞ / L2 / LiGT)
  → 3-View Blind Triangulation (tripletWise_matches)
  → 4-Stage Staged BA: [T+X] → [R+T+X] → [K+R+T+X] → Filter (4px, 2°, min 12 pts/pose, 3 views/track) → Final [K+R+T+X]
```
- **Staged BA unlocking (`Adjust`, [`L397-532`](../reference/openmvg/src/openMVG/sfm/pipelines/global/sfm_global_engine_relative_motions.cpp#L397-L532)):** Keeping rotations and intrinsics frozen during the first BA pass prevents translation noise from corrupting globally averaged rotations or lens distortion.
- **Limitation:** Triplet translation estimation (`Estimate_T_triplet`) requires `Pinhole_Intrinsic` (`min_focal`), so Global SfM does not support spherical cameras.

### 6.3 Stellar SfM ([`sfm_stellar_engine.cpp`](../reference/openmvg/src/openMVG/sfm/pipelines/stellar/sfm_stellar_engine.cpp), [`stellar_solver.cpp`](../reference/openmvg/src/openMVG/sfm/pipelines/stellar/stellar_solver.cpp))
Hybrid global-local SfM decomposing the match graph into overlapping star graphs ("stellar pods"):
1. **Graph sparsification:** Default `MST_X` (`X = 5`) extracts 5 disjoint Kruskal maximum-weight spanning trees (or `STAR_X`: top-$X$ edges per node + 1 MST), then runs `Relative_Pose_Engine`.
2. **Parallel per-pod reconstruction (`Stellar_Solver`):** For every node with $\ge 2$ incident edges, enumerates all $\binom{d}{2}$ edge pairs, triangulates 3-view tracks (`>= 15`) with `TriangulateIDWMidpoint`, computes per-edge median depth ratios, solves log-space relative scales $\log S_{ij} - \log S_{il} = \log(\text{ratio}_{ijl})$ via **L1 ADMM** (`Cui & Tan ICCV 2015 Eq. 4`), triangulates 3-view tracks, and runs 2-pass Ceres BA with `DepthCleaning(5.2)` (X84-like per-view depth outlier guard).
3. **Global merge:** Runs L2 Rotation Averaging (`TRIPLET_ROTATION_INFERENCE_NONE`), SoftL1 Translation Averaging (one scale per stellar pod), blind triangulation, `DepthCleaning`, and final BA.

### 6.4 Structure from Known Poses & Visual Localization
- **`SfM_Data_Structure_Estimation_From_Known_Poses`** ([`structure_estimator.cpp`](../reference/openmvg/src/openMVG/sfm/pipelines/structure_from_known_poses/structure_estimator.cpp)): (1) Guided epipolar matching via `GuidedMatching_Fundamental_Fast` (`ratio = 0.8`), (2) 3-cycle triplet filtering via `TriangulateNViewAlgebraic` + cheirality, (3) N-view MSAC triangulation (`min_inliers = 3`).
- **`SfM_Localizer`** ([`SfM_Localizer.cpp`](../reference/openmvg/src/openMVG/sfm/pipelines/localization/SfM_Localizer.cpp)) & **`SfM_Localization_Single_3DTrackObservation_Database`**: Indexes every 3D landmark's view descriptors in a single `HNSW_L2` graph, matches query descriptors (`ratio = 0.8`), runs AC-RANSAC resection (default `P3P_DING_CVPR23`, `max_iter = 4096`, requires `> 2.5 * minSamples`), and refines single-view pose via Ceres BA (`Structure::NONE`).

---

## 7. Ceres Bundle Adjustment, Color Harmonization, Frustum Filtering & OpenMVS Bridge

### Ceres Bundle Adjustment ([`sfm_data_BA_ceres.cpp`](../reference/openmvg/src/openMVG/sfm/sfm_data_BA_ceres.cpp), [`sfm_data_BA_ceres_camera_functor.hpp`](../reference/openmvg/src/openMVG/sfm/sfm_data_BA_ceres_camera_functor.hpp))
- **Parameter blocks:** Poses `[AngleAxis(3), t(3)]`, Intrinsics (`3..8` doubles, `0` for spherical), Landmarks `X(3)` in-place. All 6 camera models use `ceres::AutoDiffCostFunction` computing **2D pixel residuals** (including `Intrinsic_Spherical`, which uses equirectangular pixel error rather than bearing-angle error).
- **Locking & Solvers:** Bitmasks `Intrinsic_Parameter_Type`, `Extrinsic_Parameter_Type`, `Structure_Parameter_Type` applied via `SubsetManifold` / `SubsetParameterization` (`SetParameterBlockConstant` for `NONE`). Solver auto-selects `SPARSE_SCHUR` (`SUITE_SPARSE` > `EIGEN_SPARSE`, fallback `DENSE_SCHUR`), `JACOBI` preconditioner, `max_num_iterations = 50`, `parameter_tolerance = 1e-8`, `gradient_tolerance = 1e-10`. Sequential/Stellar pipelines force `DENSE_SCHUR` when `poses.size() <= 100`.
- **Robust loss:** `HuberLoss(Square(4.0))` = `HuberLoss(16.0)` (see Pitfall #2 below).
- **GPS Pose Priors (`use_motion_priors_opt`):** When `> 3` `ViewPriors` have `b_use_pose_center_`, fits a robust `Similarity3` via `LeastMedianOfSquares`, aligns the scene to GPS, **shifts the entire scene by `-pose_centroid`** for FP64 conditioning on large ECEF/UTM coordinates (restored post-solve), and adds `PoseCenterConstraintCostFunction` ($w \odot (-\text{Rotate}(-r, t) - C_{\text{GPS}})$).
- **Control Points (GCPs):** Constant 3D points wrapped in `WeightedCostFunction` (default `weight = 20.0`) with **no robust loss** (pure L2).

### Color Harmonization & Frustum Filtering
- **Global Color Harmonization ([`global_quantile_gain_offset_alignment.hpp`](../reference/openmvg/src/openMVG/color_harmonization/global_quantile_gain_offset_alignment.hpp), Moulon–Duisit–Monasse CVMP 2013):** Computes overlap masks (full frame, 10-px match circles, or KVLD segments), extracts 10 CDF quantiles (`5%, 15%, ..., 95%`) per RGB channel, and solves a global $L_\infty$ LP via `OSI_CLP` for per-image affine gain/offset $(g_i, o_i)$ minimizing $\max |p_I^{(k)} g_I + o_I - (p_J^{(k)} g_J + o_J)|$ ($g_{\text{ref}}=1, o_{\text{ref}}=0$).
- **Frustum Filtering ([`sfm_data_filters_frustum.cpp`](../reference/openmvg/src/openMVG/sfm/sfm_data_filters_frustum.cpp), [`half_space_intersection.cpp`](../reference/openmvg/src/openMVG/geometry/half_space_intersection.cpp)):** Builds 4-plane or depth-truncated 6-plane pinhole frustums and tests exhaustive $O(N^2)$ pairwise intersections via 3D half-space LP feasibility (`OSI_CLP`).

### Standard CLI Pipeline & Bridge to OpenMVS ([`src/software/SfM/`](../reference/openmvg/src/software/SfM/), [`main_openMVG2openMVS.cpp`](../reference/openmvg/src/software/SfM/export/main_openMVG2openMVS.cpp))
```
openMVG_main_SfMInit_ImageListing → ComputeFeatures → ComputeMatches → GeometricFilter
  → SfM (INCREMENTAL | INCREMENTALV2 | GLOBAL | STELLAR) → openMVG2openMVS → OpenMVS (.mvs)
```
- **`openMVG2openMVS`** writes binary `MVSI` **v6** (`InterfaceMVS.h`):
  - Exports only `isPinhole` intrinsics (1 `Platform` + 1 `Camera` per intrinsic group, full pixel `K`, sub-pose `R = I, C = 0`).
  - Copies `pose.R = poseMVG.rotation()` and `pose.C = poseMVG.center()` directly (identical CV coordinate frame).
  - Eagerly undistorts images and masks on disk via `UndistortImage(..., BLACK)` whenever `cam->have_disto()` is true (OpenMVS expects undistorted pinhole images unless using its newer v8 `BROWN` path via `InterfaceCOLMAP`).
  - Exports landmarks with $\ge 2$ valid views as `MVS::Interface::Vertex` with sorted `imageID` visibility lists.

---

## 8. Actionable Takeaways for PocketScan, Android NDK Portability & Source Pitfalls

### Actionable Takeaways for PocketScan
1. **Clean-Room MPL-2.0 Algorithms Ready for Selective Porting:**
   - **Inverse-Depth Weighted Midpoint Triangulation (`TriangulateIDWMidpoint`, [`triangulation.cpp:176-216`](../reference/openmvg/src/openMVG/multiview/triangulation.cpp#L176-L216)):** Closed-form, 15 lines of Eigen, handles low-parallax handheld motion cleanly without SVD—ideal for triangulating VLFeat RootSIFT tracks in `PoseGraphOptimizer`.
   - **UP2P Upright Resection (`UP2P_KUKELOVA_ACCV10`) & `P3P_DING_CVPR23`:** Since ARCore supplies gravity-aligned poses, a 2-point upright solver (`UP2P`) inside loop-closure / relocalization RANSAC drops minimal sample size from 3 to 2 (dramatically fewer RANSAC iterations on noisy scans).
   - **Stellar Log-Space Scale Averaging (`Solve_stellar_translation_scales_averaging`, [`stellar_definitions.hpp:54-282`](../reference/openmvg/src/openMVG/sfm/pipelines/stellar/stellar_definitions.hpp#L54-L282)):** Linear $\log S_i - \log S_j = \log(\text{depth\_ratio}_{ij})$ solved via L1 ADMM (`l1_solver_admm.hpp`) is a clean, outlier-robust blueprint for globally harmonizing per-keyframe monocular depth scales across a scan loop before TSDF re-integration.
   - **Quantified-Histogram AC-RANSAC (`bquantified_nfa_evaluation`, [`robust_estimator_ACRansac.hpp:197-247`](../reference/openmvg/src/openMVG/robust_estimation/robust_estimator_ACRansac.hpp#L197-L247)) & `GuidedMatching_Fundamental_Fast`:** Parameter-free NFA verification without $O(n\log n)$ sorting and epipolar perimeter bucketing for fast known-pose correspondence search on mobile CPUs.
   - **L1-IRLS Rotation Averaging + X84 Filtering & `DepthCleaning(5.2)`:** Compact, dependency-free (Eigen-only) outlier rejection patterns.
   - **Zero-Flip Coordinate Interop:** OpenMVG, OpenMVS, and PocketScan's CV pose convention (`ConvertGlPoseToCvPose`) are identical (`+X` right, `+Y` down, `+Z` forward, $X_c = R(X_w - C)$).

### Android NDK Portability Notes (`arm64-v8a` / `armeabi-v7a`)
If compiling any OpenMVG modules directly with Android NDK:
- Pass `-DTARGET_ARCHITECTURE=none -DOpenMVG_USE_LIGT=OFF -DOpenMVG_USE_RERUN=OFF -DOpenMVG_BUILD_SOFTWARES=OFF -DOpenMVG_BUILD_GUI_SOFTWARES=OFF -DOpenMVG_BUILD_EXAMPLES=OFF` to disable x86 `/proc/cpuinfo` probing, patented CC-BY-SA LiGT, and GitHub `FetchContent`.
- **Compile blocker on ARM64:** [`src/openMVG/system/cpu_instruction_set.hpp:18-20, 122-128`](../reference/openmvg/src/openMVG/system/cpu_instruction_set.hpp#L18-L20) lacks an `#elif` after `#if defined __aarch64__`, attempting to compile x86 `__cpuid_count()` without `<cpuid.h>` on Android Clang.
- **Zero ARM NEON acceleration:** `metric_simd.hpp` and bundled `hnswlib` only implement SSE2/AVX/AVX2; `metric_hamming.hpp` performs unaligned `uint64_t*` casts (SIGBUS risk on `armeabi-v7a`).
- **Cross-architecture SIFT divergence:** `siftDescToUChar` ([`SIFT_describer.hpp:38-42`](../reference/openmvg/src/nonFree/sift/SIFT_describer.hpp#L38-L42)) casts `512.f * sqrt(d/sum)` to `unsigned char` **without clamping to 255** (undefined behavior: x86_64 wraps mod 256 while ARM64 `fcvtzu` saturates to 255).

### Notable Source-Verified Bugs & Pitfalls in Upstream OpenMVG (`64508e39`)
When consulting or porting code from `reference/openmvg`, guard against these bugs verified in the upstream source:
1. **Reversed rotation cycle composition (`GlobalSfM_rotation_averaging.cpp:183`):** OpenMVG defines $R_{ij} = R_j R_i^\top$, so a 3-cycle closes as $R_{KI} R_{JK} R_{IJ} = I$, yet line 183 computes `RIJ * RJK * RKI` — falsely rejecting valid non-commuting 3D camera triplets.
2. **Squared Huber threshold in Ceres BA (`sfm_data_BA_ceres.cpp:242, 456`):** Passes `Square(4.0) = 16.0` to `ceres::HuberLoss(a)`, putting the linear transition knee at **16 px** instead of 4 px (and `sfm_data_BA_ceres.cpp:455-457` indexes `map_poses.at(prior->id_view)` instead of `id_pose` while leaking `new HuberLoss`).
3. **Broken `Similarity3::inverse()` (`geometry/Similarity3.cpp:35-38`):** Returns `Similarity3(pose_.inverse(), 1/scale_)` instead of scaling the inverse center by $s$ (wrong whenever $s \ne 1, \mathbf{C} \ne 0$).
4. **Unbounded undistortion loops (`Camera_Pinhole_Radial.hpp:44-63`, `Camera_Pinhole_Brown.hpp:97-109`):** Neither bisection nor Heikkilä fixed-point iteration caps iterations, risking infinite loops outside the invertible domain.
5. **Minimal solver defects:** `SolveCubicPolynomial` (`poly.h:76`) checks `coeffs[0] == 0` instead of leading `coeffs[3] == 0`; `EightPointRelativePoseSolver` and `EightPointSolver` skip rank-2 / essential SVD enforcement when `N == 8` (`if (x1.cols() > 8)`); `P3PSolver_Kneip` (`:52`) tests `(P2-P1).cross(P3 - Vec3(1,1,1))` instead of `P3 - P1`; `P3PSolver_Nordberg` `root2real` picks the cancelling quadratic sign; `EssentialOrthoKernel` reads uninitialized `x1_normalized_`.
6. **L1/IRLS Rotation Averaging bugs (`rotation_averaging_l1.cpp:422, 471, 266`):** `SolveL1RA` re-constructs and re-factorizes `L1Solver` inside its 32-iter loop; `SolveIRLS` evaluates `errors = A*x - b` using the *previous* `x` against the *post-update* `b`; `InitRotationsMST` uses `0` as dummy parent ID (fails if `nMainViewID != 0` is adjacent to `0`).
7. **LiGT bugs (`LiGT_algorithm.cpp:78-84, 259`, `LiGT_algorithm_converter.cpp:37-63`):** Dangling reference in `origin_view_ids` swap corrupts fixed view when `fixed_id != origin_view_ids[0]`; `global_rotations_` is not reordered to match; `BuildTracks` runs before `min_track_length_` is assigned; `Spectra` `ncv = 8` fails when `num_view <= 3`.
8. **Pipeline & filter mismatches:** `sequential_SfM2.cpp:122-123` passes `Square(2.0)` / `Square(4.0)` to unsquared angle/pixel filters; `structure_estimator.cpp:259` compares `squaredNorm() < unsquared_thresh`; `sfm_stellar_engine.cpp:765` gates outlier pruning and 2nd BA behind `!logging_file_.empty()`; `L2<float>` (`matching/metric.hpp:109`) checks `size % 8` (inverted!) for AVX dispatch; `L2_AVX2` performs aligned `vmovdqa` loads on unaligned pointers; `GeometricFilter.hpp:99-110` wipes out matches if guided matching is enabled on spherical/orthographic filters where it is unimplemented.

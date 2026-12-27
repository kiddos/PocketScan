# OpenSfM Architecture & Codebase Notes

**Reference Repository:** [`reference/opensfm`](../reference/opensfm) (`v0.5.2`, commit `e1e28803`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/pose_graph_optimizer.h`](../app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](../app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/tsdf_volume_manager.h`](../app/src/main/cpp/include/tsdf_volume_manager.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](../app/src/main/cpp/include/reconstruction_pipeline.h)

## Table of Contents

1. [Overview, Licensing & Dependency Footprint](#1-overview-licensing--dependency-footprint)
2. [Architecture: C++17 Core vs. Python Orchestration](#2-architecture-c17-core-vs-python-orchestration)
3. [Core Data Model, Coordinate Conventions & Camera Abstraction](#3-core-data-model-coordinate-conventions--camera-abstraction)
4. [Front-End: Features, Retrieval, Matching & Minimal Solvers](#4-front-end-features-retrieval-matching--minimal-solvers)
5. [Structure-from-Motion, Geo-Alignment & Large-Scale Submodels](#5-structure-from-motion-geo-alignment--large-scale-submodels)
6. [Ceres Bundle Adjustment](#6-ceres-bundle-adjustment-bundlesrcbundle_adjustercc-sfmsrcba_helperscc)
7. [CPU Dense MVS & Lightweight Meshing](#7-cpu-dense-mvs--lightweight-meshing)
8. [Actionable Takeaways for PocketScan](#8-actionable-takeaways-for-pocketscan)

---

## 1. Overview, Licensing & Dependency Footprint

OpenSfM (originally by Mapillary; note [`README.md`](../reference/opensfm/README.md#L1) marks `mapillary/OpenSfM` archived in favor of `OpenSfM/OpenSfM`) is a hybrid **Python + C++17** Structure-from-Motion and CPU Multi-View Stereo pipeline designed for street-level, drone, multi-camera rig, and 360° panoramic captures with strong GPS/EXIF/GCP integration.

### Build System, Licensing & Dependencies ([`pyproject.toml`](../reference/opensfm/pyproject.toml), [`opensfm/src/CMakeLists.txt`](../reference/opensfm/opensfm/src/CMakeLists.txt))
- **License:** BSD-2-Clause ([`LICENSE`](../reference/opensfm/LICENSE)).
- **Packaging:** `scikit-build-core` builds 9 C++17 `pybind11` extension modules (`pyfoundation`, `pygeo`, `pygeometry`, `pymap`, `pyfeatures`, `pyrobust`, `pybundle`, `pysfm`, `pydense`) imported by the Python `opensfm` package.
- **External C++ dependencies:** `Eigen3`, `Ceres Solver`, `OpenCV` (scoped explicitly to `core`, `imgproc`, `calib3d`, optional `imgcodecs`), `glog`, `gflags`, `LAPACK`, `SuiteSparse`, `OpenMP`.
- **Bundled in [`opensfm/src/third_party/`](../reference/opensfm/opensfm/src/third_party/):** `pybind11`, `VLFeat` (CPU HAHOG/SIFT & KD-forest), `AKAZE`, `openmvs/Interface.h`, `gtest`.
- **Python runtime dependencies:** `numpy`, `scipy`, `opencv-python`, `networkx`, `pyproj`, `exifread`, `Pillow`, `pyyaml`, `joblib`, `matplotlib`, `flask` (for the JS viewer in [`viewer/`](../reference/opensfm/viewer/)).

> **Android NDK Implication:** Like COLMAP, OpenSfM's `bundle/` module depends on Ceres + SuiteSparse (so it is not a drop-in static replacement for BSD-only `g2o`). However, its `geometry/`, `robust/`, and `dense/` C++ modules are unusually compact, **CPU-only** (no CUDA/HIP, no Boost, no FAISS, no PoseLib), and rely only on Eigen (or OpenCV for `dense/`), making individual algorithms straightforward to port directly into PocketScan's C++20 NDK pipeline.

## 2. Architecture: C++17 Core vs. Python Orchestration

OpenSfM splits high-level pipeline control flow in Python (`opensfm/commands/` → `opensfm/actions/` → domain modules) from compute-heavy math, data structures, BA, and PatchMatch in 9 C++17 submodules under [`opensfm/src/`](../reference/opensfm/opensfm/src/CMakeLists.txt#L155-L164):

| C++ Module | Location | Responsibilities |
| :--- | :--- | :--- |
| `foundation/` | [`opensfm/src/foundation/`](../reference/opensfm/opensfm/src/foundation/) | Eigen typedefs (`Vec3d`, `Mat34d`, aligned containers), `OptionalValue`, `UnionFind`, quartic/Newton-Raphson solvers, pybind NumPy glue. |
| `geo/` | [`opensfm/src/geo/`](../reference/opensfm/opensfm/src/geo/) | WGS84 LLA ↔ ECEF ↔ local topocentric ENU (`TopocentricConverter`), GPS distance. |
| `geometry/` | [`opensfm/src/geometry/`](../reference/opensfm/opensfm/src/geometry/) | `Pose`, `Similarity`, 10 `Camera` projection models + composed analytic Jacobians, 5-pt Essential, algebraic P3P, midpoint/DLT triangulation, landmark inverse-covariance. |
| `map/` | [`opensfm/src/map/`](../reference/opensfm/opensfm/src/map/) | `Map`, `Shot`, `Landmark`, `Observation` (with optional `Depth` prior & semantics), `RigCamera`, `RigInstance`, `TracksManager`, `GroundControlPoint`. |
| `features/` | [`opensfm/src/features/`](../reference/opensfm/opensfm/src/features/) | VLFeat-backed `HAHOG` extractor, `AKAZE` wrapper, BoW word-based matching (`match_using_words`), VLAD descriptor & distance computation. |
| `robust/` | [`opensfm/src/robust/`](../reference/opensfm/opensfm/src/robust/) | Templated LO-RANSAC (`Estimate`) with `RANSAC`, `MSAC`, and `LMedS` scorers for Essential, Relative Pose, Relative Rotation, P3P, Known-Rotation PnP, Sim(3), and Line models. |
| `bundle/` | [`opensfm/src/bundle/`](../reference/opensfm/opensfm/src/bundle/) | Ceres `BundleAdjuster` (2D/3D reprojection, `RelativeDepthError`, GPS/GCP/rig/motion/heatmap/angle priors, gauge fix, covariance) + `ReconstructionAlignment` (Sim(3) submodel merger). |
| `sfm/` | [`opensfm/src/sfm/`](../reference/opensfm/opensfm/src/sfm/) | `BAHelpers` (`Bundle`, `BundleLocal`, `BundleShotPoses`, `ShotNeighborhood`), `EstimateMountPitches`, `RealignMaps`, `FilterBadlyConditionedPoints`, `RemoveIsolatedPoints`. |
| `dense/` | [`opensfm/src/dense/`](../reference/opensfm/opensfm/src/dense/) | Pure-CPU `DepthmapEstimator` (PatchMatch / PatchMatchSample / BruteForce), `DepthmapCleaner` (multi-view consistency), `DepthmapPruner` (area-weighted merging), OpenMVS exporter. |

**Python Pipeline Entry Points ([`opensfm/commands/__init__.py`](../reference/opensfm/opensfm/commands/__init__.py#L32-L56)):**  
Standard pipeline order: `extract_metadata` → `detect_features` → `match_features` → (`create_rig`) → `create_tracks` → `reconstruct` (or `reconstruct_from_prior` / `extend_reconstruction`) → `bundle` → `mesh` → `undistort` → `compute_depthmaps` → `export_{ply,openmvs,colmap,bundler,pmvs,visualsfm,geocoords,report}`. Large scenes add `create_submodels` and `align_submodels`. All hyperparameters live in the typed [`OpenSfMConfig`](../reference/opensfm/opensfm/config.py#L10-L415) dataclass (`config.yaml` overrides).

## 3. Core Data Model, Coordinate Conventions & Camera Abstraction

### Poses & Coordinates ([`geometry/pose.h`](../reference/opensfm/opensfm/src/geometry/pose.h), [`geometry/camera.h`](../reference/opensfm/opensfm/src/geometry/camera.h))
- **`geometry::Pose`:** Stores both `world_to_cam_` ($[R, t]$) and `cam_to_world_` ($[R^T, -R^T t]$) along with minimal angle-axis vectors (`r_min_world_to_cam_`, `r_min_cam_to_world_`). Composition obeys `pose1.Compose(pose2.Inverse()) == pose1.RelativeTo(pose2)`.
- **Normalized Image Coordinates ([`camera.h`](../reference/opensfm/opensfm/src/geometry/camera.h#L89-L95)):** Unlike COLMAP's pixel-space `(0, 0)` upper-left convention, OpenSfM normalizes all 2D feature points, focal lengths, and reprojection thresholds around the image center scaled by the longest dimension:
  $$\text{pt}' = \frac{\text{pt} - [(w - 1)/2,\; (h - 1)/2]}{\max(w, h)}$$
  This makes default thresholds (e.g., `reprojection_error_sd = 0.004`, `triangulation_threshold = 0.006`) resolution-independent across heterogeneous cameras.
- **Composable Camera Models ([`camera_instances.h`](../reference/opensfm/opensfm/src/geometry/camera_instances.h#L132-L193)):** All **10** camera models (`Perspective`, `Brown`, `Radial`, `SimpleRadial`, `Fisheye`, `FisheyeOpenCV`, `Fisheye62`, `Fisheye624`, `Dual`, `Spherical`) are built via a compile-time `ProjectGeneric<PROJ, DISTO, AFF>` functor pipeline (`Forward`, `Backward` bearing rays, and chain-rule `ForwardDerivatives` composed with `PoseFunctor` for rig/shot analytic Jacobians).

### Scene Graph, Rigs & Observations ([`map/map.h`](../reference/opensfm/opensfm/src/map/map.h), [`map/shot.h`](../reference/opensfm/opensfm/src/map/shot.h), [`map/observation.h`](../reference/opensfm/opensfm/src/map/observation.h))
- **`Map`:** Owns `cameras_`, per-camera GPS `bias_` (`geometry::Similarity`), `shots_`, `pano_shots_`, `landmarks_`, `rig_cameras_`, `rig_instances_`, and a `TopocentricConverter`.
- **Rig Hierarchy:** Every `Shot` belongs to a `RigInstance` (world pose) and a `RigCamera` (extrinsic pose in rig frame); single-camera shots use trivial 1-shot rig instances (`own_rig_instance_`).
- **`ShotMeasurements` ([`shot.h`](../reference/opensfm/opensfm/src/map/shot.h#L26-L47)):** Carries optional `capture_time_`, `gps_position_`, `gps_accuracy_`, `compass_angle_`, `gravity_down_`, `opk_angles_` (aerial omega-phi-kappa), `orientation_`, and `sequence_key_`.
- **`Observation` ([`observation.h`](../reference/opensfm/opensfm/src/map/observation.h#L10-L52)):** Stores normalized 2D `point`, `scale`, RGB `color`, `feature_id`, optional semantic `segmentation_id`/`instance_id`, and an optional **`std::optional<map::Depth> depth_prior`** (`value`, `is_radial`, `std_deviation`).
- **`TracksManager` ([`tracks_manager.h`](../reference/opensfm/opensfm/src/map/tracks_manager.h)):** Bipartite `tracks_per_shot_` / `shots_per_track_` adjacency index supporting fast pairwise connectivity queries and sub-track slicing.

## 4. Front-End: Features, Retrieval, Matching & Minimal Solvers

- **Feature Extraction ([`opensfm/features.py`](../reference/opensfm/opensfm/features.py), [`features/hahog.h`](../reference/opensfm/opensfm/src/features/hahog.h)):**
  - Supports `HAHOG` (default — VLFeat Hessian-Affine detector + HOG descriptor, square-root + `uint8` normalized), `SIFT`, `SURF`, `AKAZE`, and `ORB`.
  - Auto-lowers peak/Hessian thresholds if fewer than `feature_min_frames` (`4000`, `16000` for panoramas) are found; supports optional adaptive non-maximal suppression, semantic label baking, and memory-capped extraction with dedicated reader threads (`features_dedicated_readers`, `features_queue_size`).
- **Pair Selection ([`opensfm/pairs_selection.py`](../reference/opensfm/opensfm/pairs_selection.py)):**
  - Combines GPS `cKDTree` (`matching_gps_distance = 150 m`, altitude ignored; when aerial OPK angles exist, regresses an optimal ground-plane altitude via 2nd-degree polynomial fit to intersect viewing rays before KNN), 2D GPS Delaunay graph (`matching_graph_rounds`), capture-time / filename-order neighbors, BoW (`bow_hahog_root_uchar_10000.npz`), and C++ VLAD (`bow_hahog_root_uchar_64.npz`, [`features/matching.h`](../reference/opensfm/opensfm/src/features/matching.h#L16-L20)) with optional GPS preemption.
- **Matching ([`opensfm/matching.py`](../reference/opensfm/opensfm/matching.py)):**
  - `FLANN` (`KMEANS`/`KDTREE`, deterministic `flann_seed`), `BRUTEFORCE`, or `WORDS` (C++ BoW inverted matching via `match_using_words`), with symmetric Lowe's ratio test (`0.8`), optional static-match/semantic filtering, and guided epipolar matching.
- **Self-Contained Minimal Solvers & LO-RANSAC ([`geometry/`](../reference/opensfm/opensfm/src/geometry/), [`robust/`](../reference/opensfm/opensfm/src/robust/)):**
  - **5-pt Essential ([`essential.h`](../reference/opensfm/opensfm/src/geometry/essential.h)):** Stewenius action-matrix solver (derived from `libmv`) + 4-way cheirality decomposition (`RelativePoseFromEssential`) + Ceres `TinySolver` nonlinear bearing refinement ([`relative_pose.h`](../reference/opensfm/opensfm/src/geometry/relative_pose.h)).
  - **Algebraic P3P ([`absolute_pose.h`](../reference/opensfm/opensfm/src/geometry/absolute_pose.h)):** Ke & Roumeliotis quartic P3P with Newton-Raphson root refinement (`foundation::RefineQuarticRoots`).
  - **Triangulation ([`triangulation.h`](../reference/opensfm/opensfm/src/geometry/triangulation.h)):** Closed-form multi-view ray-midpoint solver (`TriangulateBearingsMidpointSolve`, Ramalingam–Lodha–Sturm 2006), DLT (`TriangulateBearingsDLT`), and iterative nonlinear `PointRefinement` (default `10` iters).
  - **Templated LO-RANSAC ([`robust_estimator.h`](../reference/opensfm/opensfm/src/robust/robust_estimator.h), [`scorer.h`](../reference/opensfm/opensfm/src/robust/scorer.h)):** Supports `RANSAC`, `MSAC`, and `LMedS` (`1.4826 * MAD`) with inner Matas-style local optimization (`lo_sample_size = min(12, inliers/2)`, `10` iterations) and adaptive stopping.

## 5. Structure-from-Motion, Geo-Alignment & Large-Scale Submodels

### A. Incremental SfM ([`opensfm/reconstruction.py`](../reference/opensfm/opensfm/reconstruction.py))
1. **Pairwise Reconstructability (`compute_image_pairs`):** Runs rotation-only RANSAC on matched pairs; requires non-rotation outlier ratio `>= 0.3` (ranks by outlier count) so pure-rotation pairs are never chosen to bootstrap.
2. **Bootstrap (`two_view_reconstruction_general`):** Competes 5-pt Essential (plus optional **Necker reversal check** comparing normal vs. transposed relative motion for long-focal aerial imagery) against plane-based homography decomposition (`cv2.findHomography` + `motion_from_plane_homography`), picking the hypothesis with more triangulated inliers.
3. **Growing Loop (`grow_reconstruction`):**
   - Selects next candidate by reconstructed track count → `resect` (P3P LO-RANSAC on unit bearings, `resection_threshold = 0.004 rad`, `min_inliers = 10`) → `bundle_shot_poses` (refines newly added rig instance poses with points fixed).
   - Triangulates newly visible tracks (`FULL` multi-view midpoint or `ROBUST` 2-view RANSAC + refinement).
   - **Refinement schedule:**
     - **Local BA (`BundleLocal`):** After each shot when `local_bundle_radius > 0` (`radius = 3`, `min_common_points = 20`, `max_shots = 30`). Performs BFS over covisible shots (`ShotNeighborhood` in [`ba_helpers.cc`](../reference/opensfm/opensfm/src/sfm/src/ba_helpers.cc#L60-L82)): interior rig instances are optimized while 1-hop boundary rig instances are held **fixed** as anchors.
     - **Global BA & Retriangulation:** Triggered geometrically when landmark count grows by `1.2×` (`retriangulation_ratio`, `bundle_new_points_ratio`): runs `align_reconstruction` → global `bundle` → full `retriangulate` → global `bundle` → `remove_outliers`.
   - **Outlier & Point-Cloud Filtering:** `remove_outliers` supports `FIXED` (`0.006`) or `AUTO` (`3.0 * ||median + 1.486 * MAD||`). Optional `filter_final_point_cloud` calls [`FilterBadlyConditionedPoints`](../reference/opensfm/opensfm/src/sfm/src/map_helpers.cc#L159-L191) (computes 3×3 landmark inverse covariance, prunes condition number `> mean + 1.0 * sigma` or narrow ray angles) and [`RemoveIsolatedPoints`](../reference/opensfm/opensfm/src/sfm/src/map_helpers.cc#L193-L258) (VLFeat 3D KD-forest kNN mean distance `> mean + 1.25 * sigma`).

### B. Triangulation-Only & Prior SfM
- **`triangulation_reconstruction` ([`reconstruction.py`](../reference/opensfm/opensfm/reconstruction.py#L1570-L1635)):** When EXIF/GPS/OPK pose priors are already accurate, skips incremental resection and runs 3 outer rounds of `ROBUST` retriangulation interleaved with 5 inner rounds of short (10-iter) global BA + outlier removal.
- **`reconstruct_from_prior`:** Copies known camera poses from a prior reconstruction and triangulates tracks directly.

### C. Geo-Alignment & Mount Pitch Compensation ([`opensfm/align.py`](../reference/opensfm/opensfm/align.py), [`sfm/src/mount_pitch.cc`](../reference/opensfm/opensfm/src/sfm/src/mount_pitch.cc))
- **`detect_alignment_constraints`:** Checks eigenvalues of centered GPS/GCP positions; if points are collinear (`evals[2] / evals[1] > 5e3` or `< 3` points), automatically switches from `naive` 3D–3D Sim(3) alignment to `orientation_prior` (`horizontal`, `vertical`, or `no_roll`) to avoid unobservable roll around the trajectory axis.
- **Mount Pitch Compensation (`EstimateMountPitches`):** Groups shots by `(sequence_key, camera_id)` sorted by capture time, projects travel vectors (`pos[i+1] - pos[i-1]`) into camera space (skipping stops and side-looking views with `cos < 0.5`), and takes the median nose-up pitch (guarded by MAD `<= 3°` and `|pitch| <= 30°`) to adjust the horizontal up-vector prior. Because it only uses camera-frame ratios, it is invariant to the reconstruction's similarity frame.

### D. Large-Scale Submodels ([`opensfm/large/tools.py`](../reference/opensfm/opensfm/large/tools.py), [`bundle/reconstruction_alignment.h`](../reference/opensfm/opensfm/src/bundle/reconstruction_alignment.h))
- Partitions GPS positions via `cv2.kmeans` (`submodel_size = 80`) and expands each cluster by `submodel_overlap = 30 m` via `cKDTree`.
- After reconstructing submodels independently, `ReconstructionAlignment` jointly solves per-submodel 7-DoF Sim(3) transforms in Ceres using either **soft** covariance-weighted relative-motion constraints (`add_camera_constraints_soft`) or **hard** fixed-internal-pose common-camera / common-point + GPS constraints (`add_camera_constraints_hard`).

## 6. Ceres Bundle Adjustment ([`bundle/src/bundle_adjuster.cc`](../reference/opensfm/opensfm/src/bundle/src/bundle_adjuster.cc), [`sfm/src/ba_helpers.cc`](../reference/opensfm/opensfm/src/sfm/src/ba_helpers.cc))

- **Parameterization ([`bundle/data/pose.h`](../reference/opensfm/opensfm/src/bundle/data/pose.h)):** 6-DoF `[rx, ry, rz, tx, ty, tz]` using `CAM_TO_WORLD` (`x_cam = R^T (x_world - C)`) by default, explicitly composing `RigInstance` + `RigCamera` poses (skipping identity fixed rig cameras via `IsRigCameraUseful`). Optional per-camera `Similarity` GPS bias (`bundle_compensate_gps_bias`) and per-scale-group adaptive position std-dev (`StdDeviationConstraint`).
- **Analytic vs. AutoDiff Residuals:**
  - `ReprojectionError2DAnalytic<C>` (perspective/fisheye) and `ReprojectionError3DAnalytic` (spherical unit-bearing 3D residual) are enabled by default (`bundle_analytic_derivatives = true`), powered by the composed template derivatives in `geometry/camera_instances.h`.
  - Default loss in config is `SoftLOneLoss(1.0)` (supports `TrivialLoss`, `HuberLoss`, `SoftLOneLoss`, `CauchyLoss`, `ArctanLoss`).
- **First-Class Depth Prior Residual ([`bundle/error/relative_depth_error.h`](../reference/opensfm/opensfm/src/bundle/error/relative_depth_error.h)):**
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

## 7. CPU Dense MVS & Lightweight Meshing

### 1. Undistortion ([`opensfm/undistort.py`](../reference/opensfm/opensfm/undistort.py))
- Rectifies perspective/Brown/fisheye shots into distortion-free pinhole views and splits 360° spherical panoramas into perspective cubemap subshots (`perspective_views_of_a_panorama`) at `depthmap_resolution` (`640`), throttling worker count to 90% of available RAM.

### 2. Three-Stage Pure-CPU Depth Pipeline ([`opensfm/dense.py`](../reference/opensfm/opensfm/dense.py), [`dense/src/depthmap.cc`](../reference/opensfm/opensfm/src/dense/src/depthmap.cc))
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

### 3. Lightweight Meshing ([`opensfm/mesh.py`](../reference/opensfm/opensfm/mesh.py))
- Builds per-shot coarse sparse meshes via 2D `scipy.spatial.Delaunay` (perspective) or 3D unit-bearing `ConvexHull` (fisheye/spherical) for viewer transitions; full dense surface reconstruction is delegated to OpenMVS (`export_openmvs` / `third_party/openmvs/Interface.h`).

## 8. Actionable Takeaways for PocketScan

Compared to COLMAP (heavier, GPU-focused MVS, GLOMAP global SfM), OpenSfM's compact CPU-first C++17 codebase contributes several directly portable ideas for PocketScan:

1. **Joint Reprojection + Depth-Prior Factor (from [`relative_depth_error.h`](../reference/opensfm/opensfm/src/bundle/error/relative_depth_error.h#L11-L45)):** Pairing 2D visual reprojection residuals with a 1D camera-frame Z-depth (or radial depth) residual under a shared robust loss provides a clean blueprint if `PoseGraphOptimizer` fuses sparse 2D tracks and aligned monocular depth priors inside `g2o`.
2. **Foreshortening-Aware View Quality Weighting (from [`depthmap.cc`](../reference/opensfm/opensfm/src/dense/src/depthmap.cc#L576-L606)):** `DepthmapPruner`'s pixel-area score $(-n_z / d) f_x$ concisely penalizes oblique/grazing and distant observations. Incorporating an angle-and-distance weight (or pruning grazing depth pixels superseded by a closer fronto-parallel keyframe) can reduce double walls and edge smearing in `TsdfVolumeManager` on slanted surfaces like `piano`.
3. **Lightweight CPU Depth Filtering & Local PatchMatch (from [`depthmap.cc`](../reference/opensfm/opensfm/src/dense/src/depthmap.cc#L426-L543)):** The 5×5 median relative-deviation spike filter (`|d - m| / d > 0.05`) and bilinearly interpolated `DepthmapCleaner` complement `MetricDepthAligner`'s Sobel/bilateral filtering; moreover, `DepthmapEstimator`'s linearized-homography bilateral NCC (~200 LOC) is small enough to run on-device CPU if PocketScan ever needs photometric depth verification on uncertain regions.
4. **Zero-Dependency Eigen Minimal Solvers & Point Conditioning (from [`triangulation.h`](../reference/opensfm/opensfm/src/geometry/triangulation.h#L59-L82), [`absolute_pose.h`](../reference/opensfm/opensfm/src/geometry/absolute_pose.h#L16-L120), [`map_helpers.cc`](../reference/opensfm/opensfm/src/sfm/src/map_helpers.cc#L80-L191)):** Closed-form multi-view midpoint triangulation, algebraic P3P, Stewenius 5-pt Essential, and 3×3 landmark inverse-covariance condition-number pruning are pure Eigen C++17 (BSD-2-Clause) and directly portable to Android NDK without Ceres or PoseLib.
5. **Covisibility Local BA & Adaptive Outlier Thresholding (from [`ba_helpers.cc`](../reference/opensfm/opensfm/src/sfm/src/ba_helpers.cc#L60-L82) & [`reconstruction.py`](../reference/opensfm/opensfm/reconstruction.py#L1200-L1222)):** BFS covisibility neighborhoods with fixed 1-hop boundary anchors (rather than strictly temporal sliding windows) and MAD-based `AUTO` outlier thresholding (`median + 1.486 * MAD`) are clean patterns for stabilizing `PoseGraphOptimizer` during revisit loops (`table_scene`, `piano`).

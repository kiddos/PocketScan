# ORB-SLAM3 Architecture & Visual-Inertial Multi-Map SLAM Notes

**Reference Repository:** [`reference/ORB_SLAM3`](../reference/ORB_SLAM3) (`v1.0`, commit `4452a3c`)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/arcore_tracker.h`](../app/src/main/cpp/include/arcore_tracker.h), [`app/src/main/cpp/include/pose_graph_optimizer.h`](../app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](../app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](../app/src/main/cpp/include/reconstruction_pipeline.h), [`app/src/main/cpp/CMakeLists.txt`](../app/src/main/cpp/CMakeLists.txt)

## Table of Contents

1. [Overview, Licensing, Dependencies & Threading Architecture](#1-overview-licensing-dependencies--threading-architecture)
2. [Core Data Model: Atlas Multi-Map, Graphs, Camera Models & Serialization](#2-core-data-model-atlas-multi-map-graphs-camera-models--serialization)
3. [Front-End: ORB Extraction, Quadtree Distribution, Stereo/RGB-D Synthesis & Matching](#3-front-end-orb-extraction-quadtree-distribution-stereorgb-d-synthesis--matching)
4. [Tracking State Machine, Two-View Initialization, Relocalization & KeyFrame Gating](#4-tracking-state-machine-two-view-initialization-relocalization--keyframe-gating)
5. [IMU Preintegration & Three-Stage MAP Visual-Inertial Initialization](#5-imu-preintegration--three-stage-map-visual-inertial-initialization)
6. [Local Mapping: Triangulation, Neighborhood Fusion, Local BA & Inertial KeyFrame Culling](#6-local-mapping-triangulation-neighborhood-fusion-local-ba--inertial-keyframe-culling)
7. [Place Recognition, Loop Closing & Multi-Map Merging (Atlas)](#7-place-recognition-loop-closing--multi-map-merging-atlas)
8. [Custom g2o Factor Graphs, Marginalization & Essential Graph Optimization](#8-custom-g2o-factor-graphs-marginalization--essential-graph-optimization)
9. [Actionable Takeaways for PocketScan & v1.0 Engineering Quirks](#9-actionable-takeaways-for-pocketscan--v10-engineering-quirks)

---

## 1. Overview, Licensing, Dependencies & Threading Architecture

ORB-SLAM3 (`v1.0`, ~36.7k LOC across 28 headers and 28 source files) is a real-time, feature-based **Visual, Visual-Inertial, and Multi-Map SLAM** library supporting six sensor configurations (`MONOCULAR`, `STEREO`, `RGBD`, `IMU_MONOCULAR`, `IMU_STEREO`, `IMU_RGBD`) with both **Pinhole** and **Kannala–Brandt fisheye** cameras (including unrectified, partially overlapping fisheye stereo rigs). Compared to ORB-SLAM2, `v1.0` migrates pose/matrix storage from OpenCV `cv::Mat` to `Eigen` + `Sophus::SE3f`/`Sim3f`, adds an **Atlas** multi-map manager with cross-session serialization, tightly coupled **Forster on-manifold IMU preintegration** with 3-stage MAP initialization, **MLPnP** camera-agnostic relocalization, and **3-stage geometric + covisibility place recognition**.

### Licensing & Dependencies ([`LICENSE`](../reference/ORB_SLAM3/LICENSE), [`Dependencies.md`](../reference/ORB_SLAM3/Dependencies.md), [`CMakeLists.txt`](../reference/ORB_SLAM3/CMakeLists.txt))
- **Core license:** **GPL-3.0** (`src/`, `include/`, dual-licensed commercially by University of Zaragoza).
- **Permissive bundled / derived components:**
  - `Thirdparty/DBoW2` (modified DBoW2 + DLib — BSD), `Thirdparty/g2o` (modified BSD subset — Eigen/Dense solvers only), `Thirdparty/Sophus` (MIT).
  - `MLPnPsolver.{h,cpp}` (Steffen Urban / OpenGV — BSD), `ORBextractor.cc` (modified OpenCV ORB — BSD), `DescriptorDistance` popcount bit-hack (public domain).
- **External dependencies:** C++11, `OpenCV` (`find_package(OpenCV 4.4)` in CMake), `Eigen3 >= 3.1.0` (MPL-2.0), `Pangolin` (MIT, OpenGL viewer), `Boost.Serialization` (`-lboost_serialization`), `OpenSSL` (`-lcrypto` for vocabulary MD5 checksums), optional `librealsense2` and ROS.
- **No neural networks:** 100% classical geometry, FAST/ORB features, DBoW2 visual vocabulary (`Vocabulary/ORBvoc.txt.tar.gz`), and `g2o` nonlinear least squares.

> **Android NDK Implication:** Because ORB-SLAM3's core is **GPLv3** and couples tightly to OpenCV, Pangolin, Boost.Serialization, and OpenSSL, it cannot be statically linked into a non-GPL `libpocketscan.so`. However, PocketScan already embeds BSD-only `g2o` (`LinearSolverEigen`, `BlockSolverX`, `types_sba`, `types_sim3`), making ORB-SLAM3's **g2o factor-graph formulations, 4-DoF gravity-preserving pose graphs, covisibility-graph local BA, virtual-stereo RGB-D projection factors, and multi-stage loop/map-merge architecture** directly translatable into clean-room C++20 code.

### Multi-Threaded Pipeline & Synchronization ([`System.cc`](../reference/ORB_SLAM3/src/System.cc#L173-L250), [`LocalMapping.cc`](../reference/ORB_SLAM3/src/LocalMapping.cc#L58-L246), [`LoopClosing.cc`](../reference/ORB_SLAM3/src/LoopClosing.cc#L84-L300))

```
Caller Thread (Tracking) ──► mlNewKeyFrames ──► LocalMapping Thread ──► mlpLoopKeyFrameQueue ──► LoopClosing Thread
       ▲                                                │                                                │
       │            Shared Atlas / Map (mMutexMapUpdate)│                                                ▼
       └────────────────────────────────────────────────┴──────────────────────────────────► Async Full GBA Thread
                                                                                              (mpThreadGBA, detached)
Viewer Thread (Pangolin, optional) ── reads FrameDrawer & MapDrawer snapshots
```

| Thread | Ownership & Main Loop | Synchronization & Interruption |
| :--- | :--- | :--- |
| **Tracking** (caller thread) | `TrackStereo` / `TrackRGBD` / `TrackMonocular` → `Tracking::Track()` | Acquires `pCurrentMap->mMutexMapUpdate` for the entire frame tracking step; calls `mpLocalMapper->InterruptBA()` (`mbAbortBA = true`) when inserting a new KF. |
| **LocalMapping** (`mptLocalMapping`) | Polls `mlNewKeyFrames` (`usleep(3000)` idle): `ProcessNewKeyFrame` → `MapPointCulling` → `CreateNewMapPoints` → `SearchInNeighbors` → `Local[Inertial]BA` → `InitializeIMU`/`ScaleRefinement` → `KeyFrameCulling` → pushes KF to `LoopClosing`. | Supports cooperative stop (`RequestStop` / `SetNotStop` / `Release`) for `LoopClosing` and Localization Mode; aborts BA immediately when a new KF arrives. |
| **LoopClosing** (`mptLoopClosing`) | Polls `mlpLoopKeyFrameQueue` (`usleep(5000)`): `NewDetectCommonRegions` → `MergeLocal` / `MergeLocal2` (inter-map) or `CorrectLoop` (intra-map). | Freezes `LocalMapping` via `RequestStop()` + `EmptyQueue()` during loop fusion and map welding; aborts any running `mpThreadGBA` before starting a new correction. |
| **Full GBA** (`mpThreadGBA`) | Spawned on demand by `CorrectLoop` (and relaunched after `MergeLocal` if interrupted). | Runs `GlobalBundleAdjustemnt` or `FullInertialBA` off-thread while Tracking & LocalMapping continue; at completion stops `LocalMapping`, acquires `mMutexMapUpdate`, and propagates corrections through the spanning tree to KFs/MPs created during GBA. |
| **Viewer** (`mptViewer`) | Optional Pangolin 3D map + annotated frame overlay. | Paused during `Reset` / `ResetActiveMap`. |

---

## 2. Core Data Model: Atlas Multi-Map, Graphs, Camera Models & Serialization

### Pose & Coordinate Conventions ([`Frame.h`](../reference/ORB_SLAM3/include/Frame.h#L168-L185), [`KeyFrame.h`](../reference/ORB_SLAM3/include/KeyFrame.h#L472-L492), [`G2oTypes.cc`](../reference/ORB_SLAM3/src/G2oTypes.cc#L24-L250))
- **Camera pose (`Tcw`):** Stored as `Sophus::SE3f` (world-to-camera, CV convention: $+X$ right, $+Y$ down, $+Z$ forward), $\mathbf{p}_c = R_{cw}\mathbf{p}_w + \mathbf{t}_{cw}$, with cached inverse `Twc` and camera center $\mathbf{O}_w = -R_{cw}^\top \mathbf{t}_{cw}$.
- **IMU body pose (`Twb`):** Camera-to-IMU extrinsics `mTbc` / `mTcb` (`IMU::Calib`) relate body pose and left camera via $T_{wb} = T_{wc} T_{cb}$, $T_{cw} = T_{cb} T_{bw}$. World gravity vector is aligned along $-Z$: $\mathbf{g} = [0, 0, -9.81]^\top\text{ m/s}^2$ ([`ImuTypes.h:40`](../reference/ORB_SLAM3/include/ImuTypes.h#L40), [`G2oTypes.cc:516`](../reference/ORB_SLAM3/src/G2oTypes.cc#L516)).
- **Unrectified dual-camera rigs (`mpCamera2`):** `mTlr` (right-to-left) / `mTrl` (left-to-right) map points into the right camera via $T_{c_2 w} = T_{rl} T_{c_1 w}$.

### Atlas Multi-Map Hierarchy ([`Atlas.h`](../reference/ORB_SLAM3/include/Atlas.h), [`Map.h`](../reference/ORB_SLAM3/include/Map.h), [`KeyFrame.h`](../reference/ORB_SLAM3/include/KeyFrame.h), [`MapPoint.h`](../reference/ORB_SLAM3/include/MapPoint.h))
- **`Atlas`** owns a set of disconnected `Map*` instances (`mspMaps`), one active map (`mpCurrentMap`), deduplicated `GeometricCamera*` instances (`mvpCameras`), and shared `KeyFrameDatabase` + `ORBVocabulary`. Whenever tracking is lost for too long, a new active `Map` is created while older maps remain live in `mpKeyFrameDB` for future map merging (`MergeLocal`/`MergeLocal2`).
- **`Map`** owns `mspKeyFrames`, `mspMapPoints`, `mvpKeyFrameOrigins`, monotonic `mnMapChange` / `mnBigChangeIdx` counters, and inertial initialization flags (`mbIsInertial`, `mbImuInitialized`, `mbIMU_BA1`, `mbIMU_BA2`). `ApplyScaledRotation(T, s, bScaledVel)` applies a global similarity transform $(R_{yw}, \mathbf{t}_{yw}, s)$ to every KF pose (`Twc.t *= s`, `Tyc = Tyw * Twc`), velocity (`Ryw * Vw * s`), and MapPoint (`s * Ryw * X + tyw`) in one locked sweep ([`Map.cc:250-279`](../reference/ORB_SLAM3/src/Map.cc#L250-L279)).
- **Three Coupled KeyFrame Graphs ([`KeyFrame.cc:356-480`](../reference/ORB_SLAM3/src/KeyFrame.cc#L356-L480)):**
  1. **Covisibility Graph (`mConnectedKeyFrameWeights`):** Undirected weighted graph where edge weight is shared MapPoints ($\theta = 15$ minimum; if none reach 15, connects to the single strongest neighbor). Maintained in descending weight order (`mvpOrderedConnectedKeyFrames`).
  2. **Spanning Tree (`mpParent`, `mspChildrens`):** Minimum-depth tree initialized to the highest-covisibility neighbor upon insertion; reparented on KF culling (`SetBadFlag`) and reversed along the path to `mpCurrentKF` during map merging.
  3. **Essential Graph:** Sparse pose-graph backbone consisting of the Spanning Tree + **inertial temporal chain** (`mPrevKF`/`mNextKF`) + **loop/merge edges** (`mspLoopEdges`, `mspMergeEdges`) + high-covisibility edges with weight $\ge 100$ (`minFeat = 100`).
- **`MapPoint` ([`MapPoint.cc:150-450`](../reference/ORB_SLAM3/src/MapPoint.cc#L150-L450)):**
  - Observations stored as `std::map<KeyFrame*, std::tuple<int,int>>` `(leftIdx, rightIdx)` so fisheye stereo KFs can observe a landmark in left-only, right-only, or both cameras (`nObs` increments by `2` for rectified stereo/RGB-D `mvuRight >= 0`, `1` per monocular/fisheye observation).
  - **Distinctive descriptor (`ComputeDistinctiveDescriptors`):** Computes the full $N \times N$ pairwise Hamming distance matrix across all observing KFs and selects the descriptor with **minimum median distance** to the rest.
  - **Scale invariance & normal (`UpdateNormalAndDepth`):** Stores mean unit viewing direction `mNormalVector` and reference distance $d = \|\mathbf{X} - \mathbf{O}_{\text{ref}}\|$ scaled by pyramid octave (`mfMaxDistance = d * scaleFactor[level]`, `mfMinDistance = mfMaxDistance / scaleFactor[nLevels - 1]`), with `0.8×` / `1.2×` margins in `GetMinDistanceInvariance()` / `GetMaxDistanceInvariance()` and log-scale prediction $\lceil \log(d_{\max}/d) / \log s \rceil$.

### Camera Models (`GeometricCamera`, [`include/CameraModels/`](../reference/ORB_SLAM3/include/CameraModels/))
Every geometric operation (tracking, triangulation, MLPnP, Sim3, g2o BA) dispatches virtually through `GeometricCamera`, enabling seamless pinhole + fisheye operation without image rectification:

| Model | Parameters | Projection / Unprojection & Epipolar Geometry |
| :--- | :--- | :--- |
| **`Pinhole`** ([`Pinhole.cpp`](../reference/ORB_SLAM3/src/CameraModels/Pinhole.cpp)) | `[fx, fy, cx, cy]` (+ OpenCV radtan `mDistCoef` applied once to keypoints in `Frame::UndistortKeyPoints`) | Standard perspective projection + analytic $2\times 3$ `projectJac`; `epipolarConstrain` evaluates point-to-epipolar-line squared distance $d^2 < 3.84\,\sigma^2$ via $F_{12} = K_1^{-\top}[t_{12}]_\times R_{12} K_2^{-1}$. |
| **`KannalaBrandt8`** ([`KannalaBrandt8.cpp`](../reference/ORB_SLAM3/src/CameraModels/KannalaBrandt8.cpp)) | `[fx, fy, cx, cy, k1, k2, k3, k4]` (+ `mvLappingArea[2]` for stereo overlap) | Equidistant polynomial $r(\theta) = \theta + k_1\theta^3 + k_2\theta^5 + k_3\theta^7 + k_4\theta^9$, $\theta = \operatorname{atan2}(\sqrt{x^2+y^2}, z)$, analytic $2\times 3$ `projectJac`. **Unprojection** solves $r(\theta) = \theta_d$ via up to `10` Newton–Raphson iterations (`tol = 1e-6`, clamped to $[-\pi/2, \pi/2]$) returning ray $(p_x \tan\theta/\theta_d,\; p_y \tan\theta/\theta_d,\; 1)$. Because fisheye epipolar curves are non-linear, **`epipolarConstrain` calls `TriangulateMatches`** (4×4 DLT SVD, checks $\cos\alpha \le 0.9998$, $z_1,z_2 > 0$, and both reprojection errors $\le 5.991\sigma^2$). |

### Cross-Session Serialization ([`System.cc:1388-1548`](../reference/ORB_SLAM3/src/System.cc#L1388-L1548), [`Atlas.cc:282-345`](../reference/ORB_SLAM3/src/Atlas.cc#L282-L345))
- Saves/loads `.osa` files via `boost::archive::binary_{o,i}archive` (or text archive) prefixed by the vocabulary filename and its **OpenSSL MD5 checksum** (rejecting mismatched vocabularies on load).
- Because raw pointer graphs and `std::set` serialization broke on older Boost versions (`1.58`), `PreSave()` flattens sets into backup vectors and replaces `KeyFrame*` / `MapPoint*` / `GeometricCamera*` pointers with integer IDs (`mvBackupMapPointsId`, `mBackupConnectedKeyFrameIdWeights`, etc.); `PostLoad()` rebuilds all pointer graphs and repopulates `KeyFrameDatabase`, then calls `mpAtlas->CreateNewMap()` so the new session starts in a fresh active map that merges into loaded maps upon place recognition.

---

## 3. Front-End: ORB Extraction, Quadtree Distribution, Stereo/RGB-D Synthesis & Matching

### Adaptive FAST + Quadtree ORB Extraction ([`ORBextractor.cc`](../reference/ORB_SLAM3/src/ORBextractor.cc#L580-L900))
- **Image pyramid:** `nlevels` (typically 8) with `scaleFactor` (typically `1.2`), geometric feature budget per level $N_l = N \frac{1-s^{-1}}{1-s^{-L}} s^{-l}$, `EDGE_THRESHOLD = 19`, `PATCH_SIZE = 31`. Monocular initialization uses a **`5×` feature extractor** (`mpIniORBextractor` with `5 * nFeatures`, [`Tracking.cc:606`](../reference/ORB_SLAM3/src/Tracking.cc#L606)) during startup and the first `mMaxFrames` frames.
- **Cell-wise adaptive FAST:** Divides each pyramid level into `35×35` px grid cells (6 px overlap). Runs OpenCV `FAST` with `iniThFAST` (e.g., `20`); if a cell yields zero corners, falls back to `minThFAST` (e.g., `7`) to preserve texture in low-contrast regions.
- **2D Quadtree spatial homogenization (`DistributeOctTree`, [`ORBextractor.cc:580-780`](../reference/ORB_SLAM3/src/ORBextractor.cc#L580-L780)):** Initializes aspect-ratio-matched root tiles (`round(width / height)` columns) and recursively subdivides non-singleton cells into 4 quadrants until leaf count $\ge N_l$ (prioritizing most-populated cells via `sort` when the final split would overshoot $N_l$), retaining only the highest-response keypoint per leaf.
- **Orientation & Descriptor:** Computes intensity centroid angle (`IC_Angle` over circular `umax` table) and rotated 256-bit rBRIEF descriptor on Gaussian-blurred pyramid images. For fisheye stereo, partitions extracted keypoints in-place into non-overlapping (`[0, monoLeft)`) and overlapping (`[monoLeft, Nleft)`) ranges using `mvLappingArea` so brute-force stereo matching only touches overlapping pixels.

### Stereo, Unrectified Fisheye Stereo & Virtual-Stereo RGB-D ([`Frame.cc:820-1180`](../reference/ORB_SLAM3/src/Frame.cc#L820-L1180))
1. **Rectified Stereo (`ComputeStereoMatches`, [`Frame.cc:820-976`](../reference/ORB_SLAM3/src/Frame.cc#L820-L976)):**
   - Indexes right keypoints into row buckets ($\pm 2 s_l$). Matches left→right within $\pm 1$ octave and valid disparity $[0, bf/b]$ requiring Hamming distance $< (\text{TH\_HIGH} + \text{TH\_LOW})/2 = 75$.
   - Refines disparity to subpixel accuracy via **$11\times 11$ (`w = 5`) L1 patch correlation** across $\Delta u \in [-5, +5]$ at the keypoint's pyramid level + **parabolic fit** $\delta_R = \frac{d_1 - d_3}{2(d_1 + d_3 - 2d_2)} \in [-1, 1]$.
   - Filters outliers by sorting all match L1 costs and discarding matches with cost $> 1.5 \times 1.4 \times \text{median} = 2.1 \times \text{median}$.
2. **RGB-D Virtual Stereo (`ComputeStereoFromRGBD`, [`Frame.cc:979-998`](../reference/ORB_SLAM3/src/Frame.cc#L979-L998)):**
   - Synthesizes a virtual right coordinate $u_R = u_{\text{un}} - bf / d$ for every keypoint with $d > 0$, unifying RGB-D and rectified stereo under the exact same 3D stereo reprojection factor (`EdgeStereoSE3ProjectXYZ` / `EdgeStereo`).
3. **Unrectified Fisheye Stereo (`ComputeStereoFishEyeMatches`, [`Frame.cc:1119-1161`](../reference/ORB_SLAM3/src/Frame.cc#L1119-L1161)):**
   - Extracts left and right ORB in parallel threads (`threadLeft`, `threadRight`), runs `cv::BFMatcher(NORM_HAMMING)` 2-NN over the overlapping `mvLappingArea` keypoints with Lowe ratio `< 0.7`, and triangulates via `KannalaBrandt8::TriangulateMatches` ($\cos\alpha \le 0.9998$, $z_1, z_2 > 0$, reprojection $< 5.991\sigma^2$). Concatenates left and right descriptors (`N = Nleft + Nright`) so non-overlapping right keypoints still contribute monocular constraints.

### ORB Matching Primitives ([`ORBmatcher.h`](../reference/ORB_SLAM3/include/ORBmatcher.h), [`ORBmatcher.cc`](../reference/ORB_SLAM3/src/ORBmatcher.cc#L34-L120))
- **Constants:** `TH_LOW = 50`, `TH_HIGH = 100` (out of 256 bits), orientation consistency histogram `HISTO_LENGTH = 30` bins ($12^\circ$/bin; keeps matches in the top-3 histogram peaks via `ComputeThreeMaxima`, zeroing peaks $< 0.1 \times \max$).
- **64×48 Spatial Grid (`FRAME_GRID_COLS = 64`, `FRAME_GRID_ROWS = 48`):** Accelerates all `SearchByProjection` and `Fuse` window lookups.
- **Specialized Matchers:**
  - `SearchByProjection` (5 overloads): local-map tracking (viewing-angle-adaptive radius: `2.5` if $\cos\theta > 0.998$, else `4.0`, scaled by `th * scaleFactor[predLevel]`), last-frame motion-model projection, relocalization coarse/fine projection, and Sim(3) place-recognition projection.
  - `SearchByBoW`: restricts descriptor comparison to features sharing the same DBoW2 node at level 4 (`FeatureVector`), with Lowe ratio (`0.7`–`0.9`) + orientation histogram.
  - `SearchForTriangulation`: BoW-guided matching filtered by `GeometricCamera::epipolarConstrain` (ignoring keypoints already associated with a MapPoint).
  - `Fuse`: projects candidate MapPoints into a target KF (search radius `3`–`4` px scaled by octave), merges duplicates by keeping the higher-observation point (`pMP->Replace`) or adds new observations (`dist <= TH_LOW = 50`).

---

## 4. Tracking State Machine, Two-View Initialization, Relocalization & KeyFrame Gating

### Two-View Monocular Initialization ([`TwoViewReconstruction.cc`](../reference/ORB_SLAM3/src/TwoViewReconstruction.cc#L36-L240), [`Tracking.cc:2425-2615`](../reference/ORB_SLAM3/src/Tracking.cc#L2425-L2615))
- Requires $> 100$ keypoints in both frames (`mInitialFrame` and `mCurrentFrame`) and $\ge 100$ window-matched correspondences (`windowSize = 100`, `nnratio = 0.9`; in `IMU_MONOCULAR`, resets if elapsed time exceeds `1.0 s`).
- **Parallel H vs. F Model Selection (`TwoViewReconstruction::Reconstruct`):**
  - Pre-generates `200` 8-point RANSAC sets (`mMaxIterations = 200`, $\sigma = 1.0$ px), then launches two threads computing normalized DLT Homography `H21` (symmetric transfer threshold $T_H = 5.991$) and 8-point Fundamental `F21` (epipolar line distance threshold $T_F = 3.841$, scoring cap $T_{\text{score}} = 5.991$) in parallel.
  - Computes heuristic ratio $R_H = S_H / (S_H + S_F)$: selects **Homography** (`ReconstructH`, Faugeras 8-hypothesis SVD decomposition) if $R_H > 0.50$ (raised from ORB-SLAM2's `0.40` to favor `F` more often), else **Fundamental** (`ReconstructF`, 4-hypothesis $E = K^\top F K$ SVD decomposition).
  - Both require: second-best hypothesis $< 0.75\times$ best inliers, best inliers $> \max(50, 0.9 N_{\text{inliers}})$, and 50th-largest parallax $\ge 1.0^\circ$.
- **Map Bootstrap (`CreateInitialMapMonocular`):** Runs 20-iteration `GlobalBundleAdjustemnt`, requires $\ge 50$ tracked points, and rescales the initial baseline by `1.0 / medianDepth` (pure monocular) or **`4.0 / medianDepth`** (`IMU_MONOCULAR`, to start near realistic room scale before IMU init).
- **Stereo / RGB-D Initialization (`StereoInitialization`, [`Tracking.cc:2335-2422`](../reference/ORB_SLAM3/src/Tracking.cc#L2335-L2422)):** Single-frame bootstrap when $N > 500$; for `IMU_STEREO`/`IMU_RGBD`, gates startup on accelerometer variation $\|\bar{\mathbf{a}}_k - \bar{\mathbf{a}}_{k-1}\| \ge 0.5\text{ m/s}^2$ (unless `mFastInit`).

### Tracking State Machine & Frame Pose Estimation ([`Tracking.cc:1874-2300`](../reference/ORB_SLAM3/src/Tracking.cc#L1874-L2300))

```
NO_IMAGES_YET ──► NOT_INITIALIZED ──► OK ◄──► RECENTLY_LOST ──► LOST
                                       ▲            │             │
                                       │  (Visual: Reloc ≤ 3s;    ▼
                                       │   IMU: Predict ≤ 5s)   KeyFrames ≤ 10 or !imuInit → ResetActiveMap()
                                       └──────────────────────  Else → CreateMapInAtlas() (new active Map)
```

1. **Initial Pose Prediction:**
   - **IMU-initialized (`TrackWithMotionModel`):** Calls `PredictStateIMU()` directly from the last KF (if `mbMapUpdated`, i.e., LocalMapping/LoopClosing altered the map) or from `mLastFrame` using frame-to-frame preintegration, skipping last-frame projection matching (`Tracking.cc:2835-2840`).
   - **Visual / uninitialized:** Uses constant-velocity motion model $T_{cw}^{(k)} = T_{\text{vel}} T_{cw}^{(k-1)}$ + `SearchByProjection(th = 7 [stereo] / 15 [other], 2× fallback if < 20)` + `PoseOptimization`; falls back to `TrackReferenceKeyFrame()` (`SearchByBoW` + `PoseOptimization`).
2. **Local Map Tracking (`TrackLocalMap`, [`Tracking.cc:2915-3055`](../reference/ORB_SLAM3/src/Tracking.cc#L2915-L3055)):**
   - Collects local KFs: all KFs observing matched points (from `mCurrentFrame` or `mLastFrame` when IMU-initialized), expanded via top-10 covisibles, spanning-tree children/parents (capped at `80` KFs), plus up to `20` recent temporal KFs for inertial modes.
   - Projects unseen local MapPoints (`isInFrustum(pMP, cosLimit = 0.5)`), matches with adaptive search multiplier `th` (`1` visual, `3` RGB-D, `2` post-VIBA2, `6` post-IMU-init, `10` pre-IMU-init, `5` post-reloc, `15` `RECENTLY_LOST`).
   - Optimizes current pose via:
     - `Optimizer::PoseOptimization` (visual or within `mMaxFrames` of relocalization),
     - `Optimizer::PoseInertialOptimizationLastFrame` (inertial, map unchanged), or
     - `Optimizer::PoseInertialOptimizationLastKeyFrame` (inertial, `mbMapUpdated == true`).
   - Success thresholds (`mnMatchesInliers`): `>= 15` (IMU initialized), `>= 50` (monocular-IMU pre-init or within `mMaxFrames` of reloc), `>= 30` (pure visual), `> 10` (recovering from `RECENTLY_LOST`).
3. **Graceful Degradation & Multi-Map Recovery:**
   - On tracking failure, transitions to `RECENTLY_LOST` (when `KeyFramesInMap() > 10`): visual modes attempt `Relocalization()` for up to `3.0 s`; inertial modes dead-reckon via `PredictStateIMU()` (optionally still inserting KFs if `IMU.InsertKFsWhenLost`) for up to `time_recently_lost = 5.0 s`.
   - If recovery fails (or a timestamp jump $> 1.0\text{ s}$ occurs in inertial mode after `VIBA2`), triggers `CreateMapInAtlas()` instead of discarding the session; if lost before `VIBA2` or with $\le 10$ KFs, calls `ResetActiveMap()`.

### Relocalization via MLPnP ([`Tracking.cc:3565-3720`](../reference/ORB_SLAM3/src/Tracking.cc#L3565-L3720), [`MLPnPsolver.h`](../reference/ORB_SLAM3/include/MLPnPsolver.h))
- Queries `KeyFrameDatabase::DetectRelocalizationCandidates` on the active map (accumulated covisibility score $> 0.75 \times \text{bestAccScore}$).
- Runs `SearchByBoW(0.75)` per candidate ($\ge 15$ matches) and instantiates **Steffen Urban's `MLPnPsolver`** (Maximum Likelihood PnP operating on unprojected unit bearing vectors $\mathbf{f}_i$ and their 2D tangent-plane nullspaces, making it natively compatible with both Pinhole and Kannala–Brandt fisheye cameras; RANSAC `minSet = 6`, `minInliers = 10`, `maxIts = 300`, $\chi^2 < 5.991$, followed by Gauss–Newton refinement).
- Round-robins 5 RANSAC iterations per candidate until one succeeds, then performs progressive pose-only g2o optimization + coarse projection search (`th = 10`, `ORBdist = 100`) + fine projection search (`th = 3`, `ORBdist = 64`), accepting at `nGood >= 50` inliers.

### KeyFrame Insertion Gating (`NeedNewKeyFrame`, [`Tracking.cc:3060-3200`](../reference/ORB_SLAM3/src/Tracking.cc#L3060-L3200))
- **Pre-IMU-init cadence:** Inserts a KF every `0.25 s` (4 Hz) so the 10-KF / 2-second initialization buffer fills rapidly.
- **Steady-state boolean rule:** `((c1a || c1b || c1c) && c2) || c3 || c4`:
  - `c1a`: $\ge \text{fps}$ frames since last KF; `c1b`: LocalMapping idle (`mMinFrames = 0`); `c1c`: stereo/RGB-D weak tracking (`< 25%` of ref matches or close-point deficit `nTrackedClose < 100 && nNonTrackedClose > 70`).
  - `c2`: tracked inliers $< \text{thRefRatio} \times n_{\text{ref}}$ (`thRefRatio = 0.90` mono, `0.75` stereo/RGB-D/fisheye/high-inlier mono-IMU) OR close-point deficit, with `mnMatchesInliers > 15`.
  - `c3` (inertial): $\ge 0.5\text{ s}$ elapsed since last KF (bounds IMU preintegration drift).
  - `c4` (`IMU_MONOCULAR`): `15 < mnMatchesInliers < 75` or `RECENTLY_LOST`.
- **Stereo/RGB-D immediate point creation (`CreateNewKeyFrame`):** Inserts all unmatched points with $0 < z < m_{\text{ThDepth}}$ (default `ThDepth * baseline`), or at least the `100` closest points.

---

## 5. IMU Preintegration & Three-Stage MAP Visual-Inertial Initialization

### On-Manifold Preintegration ([`ImuTypes.h`](../reference/ORB_SLAM3/include/ImuTypes.h), [`ImuTypes.cc`](../reference/ORB_SLAM3/src/ImuTypes.cc#L170-L245), [`Tracking.cc:1600-1755`](../reference/ORB_SLAM3/src/Tracking.cc#L1600-L1755))
- **Trapezoidal interpolation (`Tracking::PreintegrateIMU`):** Linearly interpolates boundary IMU samples onto exact frame timestamps (`mpPrevFrame->mTimeStamp`, `mCurrentFrame.mTimeStamp`) and midpoint-averages interior samples, updating both `mpImuPreintegratedFromLastKF` (KF-to-KF chain) and `mpImuPreintegratedFrame` (frame-to-frame chain).
- **Discrete-time noise scaling (`Tracking.cc:616-617`):** Converts continuous-time datasheet noise densities $(n_g, n_a, n_{gw}, n_{aw})$ using $s_f = \sqrt{f_{\text{IMU}}}$:
  $$\sigma_{g,d} = n_g \sqrt{f_{\text{IMU}}}, \quad \sigma_{a,d} = n_a \sqrt{f_{\text{IMU}}}, \quad \sigma_{bg,d} = \frac{n_{gw}}{\sqrt{f_{\text{IMU}}}}, \quad \sigma_{ba,d} = \frac{n_{aw}}{\sqrt{f_{\text{IMU}}}}$$
- **Preintegration recursion (`Preintegrated::IntegrateNewMeasurement`):** With bias-corrected $\tilde{\mathbf{a}} = \mathbf{a} - \mathbf{b}_a$, $\tilde{\boldsymbol{\omega}} = \boldsymbol{\omega} - \mathbf{b}_g$, and $\Delta R_i = \operatorname{Exp}(\tilde{\boldsymbol{\omega}}\Delta t)$:
  $$\Delta\mathbf{p} \leftarrow \Delta\mathbf{p} + \Delta\mathbf{v}\Delta t + \tfrac{1}{2}\Delta R\,\tilde{\mathbf{a}}\Delta t^2, \qquad \Delta\mathbf{v} \leftarrow \Delta\mathbf{v} + \Delta R\,\tilde{\mathbf{a}}\Delta t, \qquad \Delta R \leftarrow \operatorname{Normalize}(\Delta R\,\Delta R_i)$$
  Propagates the $15 \times 15$ error covariance $C$ (blocks $[\delta\phi, \delta v, \delta p] \in \mathbb{R}^9$ via $A C_{9\times 9} A^\top + B N_{ga} B^\top$, plus bias random walk $C_{6\times 6} \mathrel{+}= N_{ga,\text{walk}}$) and first-order bias Jacobians $(J^R_g, J^v_g, J^v_a, J^p_g, J^p_a)$ so bias updates avoid full reintegration:
  $$\Delta R(\mathbf{b}) = \Delta R \operatorname{Exp}(J^R_g \delta\mathbf{b}_g), \qquad \Delta\mathbf{v}(\mathbf{b}) = \Delta\mathbf{v} + J^v_g \delta\mathbf{b}_g + J^v_a \delta\mathbf{b}_a, \qquad \Delta\mathbf{p}(\mathbf{b}) = \Delta\mathbf{p} + J^p_g \delta\mathbf{b}_g + J^p_a \delta\mathbf{b}_a$$
  Full `Reintegrate()` from stored `mvMeasurements` is triggered only when $\|\Delta\mathbf{b}_g\| > 0.01\text{ rad/s}$ after inertial initialization ([`Optimizer.cc:3212`](../reference/ORB_SLAM3/src/Optimizer.cc#L3212)).

### Three-Stage MAP Visual-Inertial Initialization & Scale Refinement ([`LocalMapping.cc:190-235, 1170-1500`](../reference/ORB_SLAM3/src/LocalMapping.cc#L1170-L1500))
Instead of fragile closed-form linear solvers, ORB-SLAM3 initializes IMU states via **pure inertial MAP estimation** (Campos et al., ICRA 2020) followed by staged **Full Visual-Inertial BA**:

| Stage | Trigger (`mTinit`, KFs) | Bias Priors $(\text{priorG}, \text{priorA})$ | Operations |
| :--- | :--- | :---: | :--- |
| **1. Initial IMU Init** | $\ge 10$ KFs, $\Delta t \ge 2.0\text{ s}$ (mono) / $1.0\text{ s}$ (stereo/RGB-D) | `(1e2, 1e10)` mono; `(1e2, 1e5)` stereo/RGB-D | Estimates initial gravity rotation $R_{wg}$ from $-\sum R_{wb,i}\Delta\mathbf{v}_{i,i+1}$ and finite-difference velocities → runs 200-iter `InertialOptimization` (poses fixed; optimizes $R_{wg} \in S^2$, log-scale $s$ [fixed for stereo], shared $\mathbf{b}_g, \mathbf{b}_a$, and per-KF $\mathbf{v}_i$) → rejects if $s < 0.1$ → rotates/scales entire map via `ApplyScaledRotation` → runs 100-iter `FullInertialBA(bInit=true)`. |
| **2. VIBA 1** (`mbIMU_BA1`) | `mTinit > 5.0 s` | `(1.0, 1e5)` | Re-runs `InertialOptimization` + 100-iter `FullInertialBA` with relaxed accelerometer bias prior once sufficient excitation accumulates. |
| **3. VIBA 2** (`mbIMU_BA2`) | `mTinit > 15.0 s` | `(0.0, 0.0)` | Unconstrained biases + 100-iter `FullInertialBA`. Unlocks Loop Closing & Map Merging. (If 2-step travel `dist < 0.02 m` while `mTinit < 10 s` before VIBA2, triggers `mbBadImu` → active map reset.) |
| **4. Scale Refinement** (mono-IMU only) | `KeyFramesInMap() <= 200`, `mTinit` in `(25..25.5, 35..35.5, 45..45.5)` s | — | Runs `InertialOptimization(pMap, mRwg, mScale)` fixing poses/velocities/biases and optimizing only 2-DoF gravity + 1-DoF scale; rescales map if $|s - 1| > 0.002$. |

---

## 6. Local Mapping: Triangulation, Neighborhood Fusion, Local BA & Inertial KeyFrame Culling

Each queued KeyFrame passes through six sequential stages in [`LocalMapping::Run()`](../reference/ORB_SLAM3/src/LocalMapping.cc#L58-L246):

1. **`ProcessNewKeyFrame()`:** Computes DBoW2 `BowVector`/`FeatureVector`, links observed MapPoints (updating normals/distinctive descriptors), queues freshly created stereo/RGB-D points into `mlpRecentAddedMapPoints`, updates covisibility graph (`UpdateConnections`), and inserts the KF into `Atlas`.
2. **`MapPointCulling()`:** Prunes recently created points if `GetFoundRatio() < 0.25` (found in $< 25\%$ of frames where predicted visible), or if $\ge 2$ KFs have elapsed since creation with `Observations() <= 2` (mono) / `<= 3` (stereo/RGB-D); graduates survivors after `3` KFs.
3. **`CreateNewMapPoints()` ([`LocalMapping.cc:370-680`](../reference/ORB_SLAM3/src/LocalMapping.cc#L370-L680)):**
   - Selects top `nn` covisible neighbors (`30` mono, `10` stereo/RGB-D; augmented with temporal `mPrevKF` chain when inertial).
   - Rejects pairs with baseline $< b$ (stereo) or $\text{baseline}/\text{medianDepth} < 0.01$ (mono).
   - Matches unmatched keypoints via `SearchForTriangulation` (epipolar constraint; uses coarse mode when inertial + `RECENTLY_LOST` post-VIBA2), triangulates via 4×4 DLT SVD (`GeometricTools::Triangulate`) when ray parallax exceeds stereo parallax and $\cos\alpha < 0.9996$ (inertial, $\approx 1.6^\circ$) or $< 0.9998$ (visual, $\approx 1.15^\circ$), else unprojects from the higher-parallax stereo view.
   - Validates positive depth in both views, $\chi^2$ reprojection error ($\le 5.991\sigma^2$ mono / $\le 7.8\sigma^2$ stereo), optional `thFarPoints` cap, and **scale-octave consistency** $\frac{d_2}{d_1} \in [\frac{s_1}{s_2}\frac{1}{1.5 s}, \frac{s_1}{s_2}\cdot 1.5 s]$.
4. **`SearchInNeighbors()` ([`LocalMapping.cc:682-822`](../reference/ORB_SLAM3/src/LocalMapping.cc#L682-L822)):** Collects 1st-hop covisibles (`30` mono / `10` stereo) + up to `20` 2nd-hop covisibles (+ temporal chain to 20 KFs in inertial mode) and runs bidirectional `ORBmatcher::Fuse` (current→neighbors and neighbors→current) to deduplicate MapPoints and strengthen covisibility edges.
5. **Local BA (`LocalBundleAdjustment` vs. `LocalInertialBA`):**
   - Visual: optimizes `mpCurrentKeyFrame` + all 1st-hop covisibles + their MapPoints, holding all other KFs observing those points fixed.
   - Inertial: optimizes a **temporal sliding window** of `Nd = 10` KFs (`10` iters) or `Nd = 25` KFs (`4` iters) when tracking inliers are high (`bLarge`: `> 75` mono / `> 100` stereo), anchored by the immediately preceding KF (`mPrevKF`) plus up to `200` fixed visual KFs observing the window's MapPoints (aborting update if final robust $\chi^2 > 2 \times \text{initial }\chi^2$ or `NaN`).
6. **`KeyFrameCulling()` ([`LocalMapping.cc:908-1047`](../reference/ORB_SLAM3/src/LocalMapping.cc#L908-L1047)):**
   - Evaluates local covisible KFs (capped at 100, or 20 if `mbAbortBA`). Marks a KF redundant when more than `redundant_th` (`90%` visual & mono-IMU; `50%` stereo/RGB-D-IMU) of its (close) MapPoints are observed in at least `3` other KFs at the same or finer scale (`scaleLeveli <= scaleLevel + 1`).
   - **Inertial chain preservation:** Never culls if `KeyFramesInMap() <= 21` or within the 2 newest KFs. Only culls if the merged time gap $t_{\text{next}} - t_{\text{prev}} < 0.5\text{ s}$ (inside the recent 21-KF window) or $< 3.0\text{ s}$ (outside the window after IMU init, or $< 2\text{ cm}$ stationary before VIBA2), and calls **`pKF->mNextKF->mpImuPreintegrated->MergePrevious(pKF->mpImuPreintegrated)`** to splice the raw IMU measurements seamlessly across the removed KF!

---

## 7. Place Recognition, Loop Closing & Multi-Map Merging (Atlas)

ORB-SLAM3 replaces ORB-SLAM2's DBoW2-threshold + temporal-group consistency check with a **recall-first retrieval + 3-stage geometric & covisibility verification** pipeline (`NewDetectCommonRegions`, [`LoopClosing.cc:325-930`](../reference/ORB_SLAM3/src/LoopClosing.cc#L325-L930)):

### 1. Place Recognition & Verification (`KeyFrameDatabase::DetectNBestCandidates`, [`KeyFrameDatabase.cc:585-690`](../reference/ORB_SLAM3/src/KeyFrameDatabase.cc#L585-L690))
- Gated on `KeyFramesInMap() >= 12` (and `GetIniertialBA2()` for inertial maps).
- Queries the inverted DBoW2 index for non-covisible KFs sharing $> 0.8 \times \text{maxCommonWords}$, accumulates L1 BoW scores across each candidate's top-10 covisible window, and returns the **top 3 loop candidates** (same map) and **top 3 merge candidates** (other active/stored maps) without a hard minimum BoW score.
- **Geometric + Multi-KF Verification (`DetectCommonRegionsFromBoW`):**
  1. Pools BoW matches (`nnratio = 0.9`) against the candidate + its top-10 covisibles ($\ge 20$ unique MapPoints; aborts if any candidate covisible is already connected to `mpCurrentKF`).
  2. Runs 3-point **Horn quaternion `Sim3Solver`** RANSAC (`minInliers = 15`, `maxIts = 300`, bidirectional reprojection $\chi^2 < 5.991\sigma^2$; `bFixScale = true` for stereo/RGB-D and post-VIBA2 mono-IMU).
  3. Coarse projection match (`th = 8`, `>= 50` matches) → `Optimizer::OptimizeSim3` (`>= 20` inliers) → fine projection match (`th = 5`, `>= 80` matches).
  4. **Covisibility / Temporal Consensus:** Validates the estimated `gScw` against up to 10 covisible KFs of `mpCurrentKF` (`DetectCommonRegionsFromLastKF`, $\ge 30$ projected matches each). Accepts immediately if **3 covisible KFs** validate; otherwise tracks the candidate across subsequent incoming KFs via `DetectAndReffineSim3FromLastKF` (requiring 30 initial → 50 Sim3-opt → 100 re-projected matches) until **3 coincidences** accumulate (resetting after 2 misses).
- **Inertial Sanity Gates & Gravity Projection ([`LoopClosing.cc:136-260`](../reference/ORB_SLAM3/src/LoopClosing.cc#L136-L260)):**
  - *Loop:* Rejects if implied correction $\phi = \log(T_{wc} S_{cw})$ violates $|\phi_x| < 0.008\text{ rad}$ ($\approx 0.46^\circ$), $|\phi_y| < 0.008\text{ rad}$, or $|\phi_z| < 0.349\text{ rad}$ ($\approx 20^\circ$); zeroes roll/pitch and fixes $s = 1$ post-VIBA2.
  - *Merge:* Rejects if $s \notin [0.90, 1.10]$; zeroes roll/pitch and fixes $s = 1$ post-VIBA1.

### 2. Intra-Map Loop Closure (`CorrectLoop`, [`LoopClosing.cc:968-1190`](../reference/ORB_SLAM3/src/LoopClosing.cc#L968-L1190))
1. Stops `LocalMapping` (`RequestStop` + `EmptyQueue`) and aborts any running `mpThreadGBA`.
2. Propagates `mg2oLoopScw` to `mpCurrentKF` and its covisible neighborhood, updating KF poses, rotated velocities (`bImuInit`), and MapPoint positions; replaces matched MapPoints and runs `SearchAndFuse` (`th = 4`) against `mvpLoopMapPoints` to create new cross-loop covisibility edges (`LoopConnections`).
3. Runs **Essential Graph pose-graph optimization**:
   - Inertial maps: **`Optimizer::OptimizeEssentialGraph4DoF`** (optimizes only $(x, y, z, \text{yaw})$, keeping gravity roll/pitch locked).
   - Visual maps: **`Optimizer::OptimizeEssentialGraph`** (7-DoF `Sim3` for mono, 6-DoF `SE3` for stereo/RGB-D).
4. Adds loop edges, releases `LocalMapping`, and spawns async **`RunGlobalBundleAdjustment`** (visual: 10 iters; inertial: 7 iters, only launched if `KeyFramesInMap() < 200 && CountMaps() == 1` to avoid blocking large multi-map inertial sessions).

### 3. Inter-Map Welding & Merging (`MergeLocal` vs. `MergeLocal2`, [`LoopClosing.cc:1192-1940`](../reference/ORB_SLAM3/src/LoopClosing.cc#L1192-L1940))
- **Visual Map Merge (`MergeLocal`):**
  1. Extracts a welding window (`numTemporalKFs = 25` covisibles) from both active map $M_a$ and matched stored map $M_m$, transforms $M_a$'s welding window into $M_m$'s frame via `mg2oMergeScw`, and transfers those KFs/MPs into $M_m$ (making $M_m$ the active map and marking $M_a$ bad).
  2. Reverses spanning-tree parent links from `mpCurrentKF` up to $M_a$'s root and reparents `mpCurrentKF` onto `mpMergeMatchedKF`.
  3. Fuses duplicate MapPoints (`SearchAndFuse`), runs **Welding Local BA** (`LocalBundleAdjustment` optimizing $M_a$'s window while fixing $M_m$'s window), and releases `LocalMapping` immediately so real-time tracking resumes without stalling!
  4. Transforms the remaining non-welding KFs/MPs of $M_a$ into $M_m$, runs Essential Graph optimization (`OptimizeEssentialGraph` holding the welding window fixed, stereo/RGB-D), and transfers all remaining entities into $M_m$.
- **Visual-Inertial Map Merge (`MergeLocal2`):**
  1. Applies the gravity-aligned transform `(T_on, s_on)` to the **entire active map** $M_a$ in one `ApplyScaledRotation` sweep (if $M_a$ hasn't completed `VIBA2`, runs bias-only `InertialOptimization` and marks it initialized).
  2. Moves all KFs/MPs from $M_m$ into $M_a$, reverses spanning-tree links from `mpMergeMatchedKF` onto `mpCurrentKF`, fuses up to 6 covisible KFs / 1000 MPs, and runs **`Optimizer::MergeInertialBA`** (6 temporal KFs from $M_a$ + 6 temporal KFs from $M_m$ + up to 30 covisible poses; skips BA if new map had $< 10$ KFs).

---

## 8. Custom g2o Factor Graphs, Marginalization & Essential Graph Optimization

ORB-SLAM3 builds every optimization problem on a BSD subset of `g2o` using exclusively `LinearSolverDense` (single-frame / Sim3) and `LinearSolverEigen` (sparse Cholesky BA / pose graphs; no SuiteSparse/LGPL).

### Custom Vertices & Edges ([`G2oTypes.h`](../reference/ORB_SLAM3/include/G2oTypes.h), [`G2oTypes.cc`](../reference/ORB_SLAM3/src/G2oTypes.cc), [`OptimizableTypes.h`](../reference/ORB_SLAM3/include/OptimizableTypes.h))

| Type | Dim | Parameterization / Residual & Jacobian Notes |
| :--- | :---: | :--- |
| `VertexPose` (`ImuCamPose`) | 6 | Body-frame right perturbation: $\mathbf{t}_{wb} \leftarrow \mathbf{t}_{wb} + R_{wb}\delta\mathbf{t}$, $R_{wb} \leftarrow R_{wb}\operatorname{Exp}(\delta\boldsymbol{\phi})$; automatically updates multi-camera $(R_{cw}^{(i)}, \mathbf{t}_{cw}^{(i)})$. |
| `VertexPose4DoF` | 4 | World-frame yaw + translation: $\Delta R \leftarrow \operatorname{Exp}(0, 0, \delta\psi)\,\Delta R$, $R_{wb} = \Delta R\,R_{wb,0}$, $\mathbf{t}_{wb} \leftarrow \mathbf{t}_{wb} + \delta\mathbf{t}$ (locks roll/pitch to gravity). |
| `VertexVelocity`, `VertexGyroBias`, `VertexAccBias` | 3 each | Additive Euclidean retraction in $\mathbb{R}^3$. |
| `VertexGDir` (`GDirection`) | 2 | Tangent-plane $S^2$ perturbation on gravity rotation: $R_{wg} \leftarrow R_{wg}\operatorname{Exp}(\delta\theta_x, \delta\theta_y, 0)$. |
| `VertexScale` | 1 | Multiplicative positive-scale retraction: $s \leftarrow s \exp(\delta s)$. |
| `EdgeMono` / `EdgeStereo` (+ `*OnlyPose`) | 2 / 3 | Analytic reprojection Jacobians using `GeometricCamera::projectJac(Xc) * Rcb * SE3deriv(Xb)` (stereo adds virtual right $u_R = u - bf/z$). |
| `EdgeSE3ProjectXYZ[ToBody]` | 2 | Visual-only multi-camera reprojection onto `g2o::VertexSE3Expmap` (`ToBody` applies fixed $T_{rl}$ for right fisheye camera). |
| `EdgeInertial` | 9 | 6-vertex factor `(Pose1, Vel1, Bg1, Ba1, Pose2, Vel2)` with residual $[\log(\Delta R^\top R_{bw1} R_{wb2}),\; R_{bw1}(v_2 - v_1 - g\Delta t) - \Delta v,\; R_{bw1}(p_2 - p_1 - v_1\Delta t - \frac{1}{2}g\Delta t^2) - \Delta p]$; SPD-clamped info matrix ($C_{9\times 9}^{-1}$, $\lambda < 10^{-12} \to 0$). |
| `EdgeInertialGS` | 9 | 8-vertex initialization factor adding `VertexGDir` and `VertexScale` (scales $v, p$ by $s$ and rotates $\mathbf{g} = R_{wg}[0,0,-9.81]^\top$). |
| `EdgeGyroRW`, `EdgeAccRW`, `EdgePriorGyro`, `EdgePriorAcc` | 3 | Between-KF bias random-walk edges ($C_{9:12}^{-1}, C_{12:15}^{-1}$) and zero-centered unary bias priors during initialization. |
| `EdgePriorPoseImu` (`ConstraintPoseImu`) | 15 | 4-vertex marginalized prior over `(Pose, Vel, Bg, Ba)` with $15 \times 15$ Schur-complement Hessian $H$ from previous frame tracking. |
| `Edge4DoF` | 6 | Binary relative-pose factor between two `VertexPose4DoF` vertices using numerical Jacobians; `matLambda` weights roll/pitch residuals by `1e3` and yaw/translation by `1.0`. |

### Summary of All Optimization Problems ([`Optimizer.cc`](../reference/ORB_SLAM3/src/Optimizer.cc))

| Method | Solver & Algorithm | Scope & Schedule | Robust Kernels & Outlier Rejection |
| :--- | :--- | :--- | :--- |
| **`PoseOptimization`** ([L814](../reference/ORB_SLAM3/src/Optimizer.cc#L814)) | `BlockSolver_6_3` + `Dense` + LM | Single frame `VertexSE3Expmap`; 4 rounds × 10 iters. | Huber ($\sqrt{5.991}$ mono, $\sqrt{7.815}$ stereo) for rounds 0–2, removed in round 3; toggles edge level `0`/`1` by $\chi^2$. |
| **`PoseInertialOptimizationLastFrame`** ([L4875](../reference/ORB_SLAM3/src/Optimizer.cc#L4875)) | `BlockSolverX` + `Dense` + **Gauss–Newton** | Current + previous frame `(Pose, Vel, Bg, Ba)` linked by `EdgeInertial`, `EdgeGyroRW`, `EdgeAccRW`, and `EdgePriorPoseImu(pFp->mpcpi)` (Huber $\delta=5$); 4 rounds × 10 iters. | Huber ($\sqrt{5.991}$ / $\sqrt{7.815}$); stereo $\chi^2$ tightens `15.6 → 9.8 → 7.815`; close mono points ($< 10\text{ m}$) get $1.5\times$ threshold. After solve, assembles $30\times 30$ Hessian and **Schur-marginalizes** `[0..14]` (`Marginalize` via SVD pseudoinverse, $\sigma_{\min} = 10^{-6}$) into `pFrame->mpcpi`! |
| **`PoseInertialOptimizationLastKeyFrame`** ([L4491](../reference/ORB_SLAM3/src/Optimizer.cc#L4491)) | `BlockSolverX` + `Dense` + **Gauss–Newton** | Anchors to `mpLastKeyFrame` (fixed pose/vel/bias) instead of `mLastFrame` whenever `mbMapUpdated`; initializes fresh `pFrame->mpcpi` by marginalizing the KF state. | Same 4-round outlier schedule; relaxes to $\chi^2 < 18/24$ rescue if `nInliers < 30`. |
| **`LocalBundleAdjustment`** ([L1116](../reference/ORB_SLAM3/src/Optimizer.cc#L1116)) | `BlockSolver_6_3` + `Eigen` + LM | `pKF` + 1st-hop covisibles + MapPoints + fixed observing KFs; `10` iters (`lambdaInit = 100` if inertial map pre-init). | Huber ($\sqrt{5.991}$ / $\sqrt{7.815}$); permanently erases observations with $\chi^2 > 5.991/7.815$ or $z \le 0$. |
| **`LocalInertialBA`** ([L2383](../reference/ORB_SLAM3/src/Optimizer.cc#L2383)) | `BlockSolverX` + `Eigen` + LM | `Nd = 10` (`10` iters, $\lambda_0 = 1$) or `25` (`4` iters, $\lambda_0 = 10^{-2}$) temporal KFs + `mPrevKF` fixed + up to `200` fixed visual KFs. | Visual Huber + `EdgeInertial` Huber (none on `EdgeGyroRW`/`AccRW`); rejects whole update if $2\,\chi^2_{\text{start}} < \chi^2_{\text{end}}$ (non-large). |
| **`InertialOptimization`** ([L3042](../reference/ORB_SLAM3/src/Optimizer.cc#L3042)) | `BlockSolverX` + `Eigen` + LM | Fixed poses; optimizes `(Vel, Bg, Ba, GDir, Scale)` for `200` iters ($\lambda_0 = 10^3$ when `priorG != 0`). Two lighter overloads optimize `(Bg, Ba)` only or `(GDir, Scale)` only. | Unweighted `EdgeInertialGS` + `EdgePriorAcc(priorA)` + `EdgePriorGyro(priorG)`. |
| **`FullInertialBA`** ([L392](../reference/ORB_SLAM3/src/Optimizer.cc#L392)) | `BlockSolverX` + `Eigen` + LM | All map KFs + MapPoints (`100` iters in init, `7` iters after loop); shared bias vertices when `bInit=true`, per-KF bias + RW edges otherwise. | `EdgeInertial` Huber $\sqrt{16.92}$ (9-DoF $\chi^2_{0.95}$), visual Huber $\sqrt{5.991}$/$\sqrt{7.815}$. |
| **`OptimizeSim3`** ([L2115](../reference/ORB_SLAM3/src/Optimizer.cc#L2115)) | `BlockSolverX` + `Dense` + LM | Single `VertexSim3Expmap` + fixed 3D points; bidirectional `EdgeSim3ProjectXYZ` + `EdgeInverseSim3ProjectXYZ`; 5 iters robust → prune $\chi^2 > 10$ → 5–10 iters L2. | Huber $\sqrt{10}$ in pass 1, removed in pass 2. |
| **`OptimizeEssentialGraph` / `4DoF`** ([L1501](../reference/ORB_SLAM3/src/Optimizer.cc#L1501), [L5292](../reference/ORB_SLAM3/src/Optimizer.cc#L5292)) | `BlockSolver_7_3` / `BlockSolverX` + `Eigen` + LM | Essential graph (spanning tree + inertial links + loop edges + covisibility $\ge 100$); `20` iters (`lambdaInit = 1e-16` for 7-DoF). Updates non-corrected MPs via their reference KF's delta. | No robust kernel (loop already geometrically verified). |

---

## 9. Actionable Takeaways for PocketScan & v1.0 Engineering Quirks

### Actionable Takeaways for PocketScan

1. **4-DoF Gravity-Aligned Essential Graph for Loop Closure (`VertexPose4DoF` / `Edge4DoF`, [`G2oTypes.h:169-203`](../reference/ORB_SLAM3/include/G2oTypes.h#L169-L203), [`Optimizer.cc:5292-5588`](../reference/ORB_SLAM3/src/Optimizer.cc#L5292-L5588)):**  
   Because PocketScan receives gravity-aligned VIO poses from ARCore (`ArCoreTracker`), full 6-DoF/7-DoF pose-graph loop closures can introduce spurious roll/pitch tilt when monocular depth or ICP has noisy normals. Constraining global loop-closure pose updates to **4-DoF $(x, y, z, \text{yaw})$** (or strongly weighting roll/pitch against the ARCore gravity vector, plus ORB-SLAM3's pre-closure sanity gate $|\delta\phi_{x,y}| < 0.008\text{ rad}$ and scale gate $s \in [0.9, 1.1]$) is a direct, BSD-clean fit for `PoseGraphOptimizer` on loop-heavy scenes like `table_scene` and `piano`.
2. **Covisibility-Graph Local BA & Welding Windows (`LocalBundleAdjustment`, `MergeLocal`, [`Optimizer.cc:1116-1230`](../reference/ORB_SLAM3/src/Optimizer.cc#L1116-L1230), [`LoopClosing.cc:1230-1630`](../reference/ORB_SLAM3/src/LoopClosing.cc#L1230-L1630)):**  
   PocketScan's sliding-window BA currently selects neighbors primarily by temporal index. Extending `PoseGraphOptimizer` to maintain a lightweight **covisibility graph** (keyframe pairs sharing $\ge \theta$ visual/geometric correspondences) lets local BA pull in spatially overlapping older keyframes on revisits while holding their 1-hop boundary keyframes **fixed** as gauge anchors—preventing drift accumulation before a full global BA runs at export.
3. **Virtual-Stereo Depth Reprojection Factor (`ComputeStereoFromRGBD` + `EdgeStereo`, [`Frame.cc:979-998`](../reference/ORB_SLAM3/src/Frame.cc#L979-L998), [`G2oTypes.cc:379-420`](../reference/ORB_SLAM3/src/G2oTypes.cc#L379-L420)):**  
   Converting metric depth $z$ into a virtual disparity $u_R = u - bf/z$ naturally gives **inverse-depth-weighted uncertainty** ($\partial u_R / \partial z = bf / z^2$): near observations receive tight metric weight while far noisy monocular-depth points automatically relax toward pure bearing constraints. This is a clean alternative or complement to linear Z-depth residuals when fusing aligned LiteRT depth with VLFeat RootSIFT keypoints in `PoseGraphOptimizer`.
4. **3-Stage Verification & Zero-Threshold Place Recognition (`DetectNBestCandidates` + `DetectCommonRegionsFromBoW`, [`LoopClosing.cc:325-880`](../reference/ORB_SLAM3/src/LoopClosing.cc#L325-L880)):**  
   Retrieving the top-$K$ candidates unconditionally and enforcing **3-keyframe covisible/temporal geometric consensus** (`Sim3Solver` → `OptimizeSim3` → 3-KF reprojection verification) achieves near-zero false loop closures without brittle dataset-specific similarity thresholds—directly applicable to PocketScan's export-time loop detector.
5. **Fast Multi-Round Pose Optimization with Delayed Kernel Removal (`PoseOptimization`, [`Optimizer.cc:986-1110`](../reference/ORB_SLAM3/src/Optimizer.cc#L986-L1110)):**  
   Running 3 Huber-robust rounds that toggle g2o edge levels (`0`/`1`) so previously rejected correspondences can re-enter as pose improves, followed by 1 unweighted L2 polish round on inliers, avoids Huber bias while remaining resilient to transient outlier clusters.
6. **Atlas Multi-Map Pattern for ARCore Tracking Loss (`CreateMapInAtlas`, [`Tracking.cc:2618-2664`](../reference/ORB_SLAM3/src/Tracking.cc#L2618-L2664)):**  
   When ARCore loses tracking and cannot immediately relocalize via its anchor, starting a sub-map rather than stalling or corrupting the active TSDF—and later welding sub-maps via `Sim3` + Welding BA once overlap is rediscovered—provides a robust recovery blueprint for long handheld scans.

### Notable v1.0 Implementation Quirks & Pitfalls Observed in Source
When consulting `reference/ORB_SLAM3` as an algorithmic reference, be aware of several subtle bugs present in the upstream `v1.0` checkout (`4452a3c`):
- **`KeyFrameDatabase::DetectNBestCandidates` ([`KeyFrameDatabase.cc:673-690`](../reference/ORB_SLAM3/src/KeyFrameDatabase.cc#L673-L690)):** `if(pKFi->isBad()) continue;` executes before `i++; it++;`, which can infinite-loop if a bad KF sits in the ranked candidate list.
- **`TwoViewReconstruction::ReconstructH` ([`TwoViewReconstruction.cc:722-728`](../reference/ORB_SLAM3/src/TwoViewReconstruction.cc#L722-L728)):** Computes `bestP3D` during the 8-hypothesis loop but omits `vP3D = bestP3D;` before returning `true`, leaving `vP3D` unpopulated on homography-initialized monocular pairs.
- **`ImuCamPose::Update` & `UpdateW` ([`G2oTypes.cc:217, 245`](../reference/ORB_SLAM3/src/G2oTypes.cc#L217)):** Calls `NormalizeRotation(Rwb);` / `NormalizeRotation(DR);` without assigning the return value (the function takes `const&` and returns by value), so periodic SVD re-orthogonalization is a no-op.
- **`ConstraintPoseImu` constructor ([`G2oTypes.h:762`](../reference/ORB_SLAM3/include/G2oTypes.h#L762)):** Writes `H = (H + H) / 2;` instead of `(H + H.transpose()) / 2;` before eigendecomposition.
- **`KannalaBrandt8::project(Eigen::Vector3d)` ([`KannalaBrandt8.cpp:47-48`](../reference/ORB_SLAM3/src/CameraModels/KannalaBrandt8.cpp#L47-L48)):** Calls single-precision `atan2f`/`sqrtf` inside the `double`-precision overload used by `g2o` residuals.
- **`MergeLocal` inertial branch ([`LoopClosing.cc:1257, 1323`](../reference/ORB_SLAM3/src/LoopClosing.cc#L1257)):** Uses `pKFi = mpCurrentKF->mPrevKF;` instead of `pKFi = pKFi->mPrevKF;` (benign only because inertial merges are routed to `MergeLocal2()` in `LoopClosing::Run()`).
- **`Map::EraseKeyFrame` / `EraseMapPoint` ([`Map.cc:97-122`](../reference/ORB_SLAM3/src/Map.cc#L97-L122)):** Only removes pointers from sets without freeing memory (`// TODO: Delete the MapPoint`), intentionally avoiding dangling pointers across threads at the cost of unbounded long-session memory growth.

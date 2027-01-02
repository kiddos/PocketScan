# PocketScan UI Parameters Reference

This document lists every user-controllable parameter exposed in the PocketScan Android UI, including where it lives, its default value (under the default **Small Scene** profile), valid range and step, and its role in the reconstruction/viewing pipeline.

All persistent settings are stored via `ScanConfigRepository` (`SharedPreferences`) and applied live to `ReconstructionService` / `NativeReconstructionEngine`. Every parameter row in Settings includes a **`?`** help button (`ParameterHints.kt`) with inline guidance.

The UI is organized into four screens/sheets:
1. **Scanner Screen** (`fragment_ar_scan.xml` / `ArScanFragment.kt`)
2. **Settings Screen** (`fragment_settings.xml` / `SettingsFragment.kt`) — 7 tabbed categories
3. **Export / Reprocess Mesh Sheet** (`bottom_sheet_export_mesh.xml` / `ExportMeshOptionsSheet.kt`)
4. **3D Model Viewer Screen** (`fragment_model_viewer.xml` / `ModelViewerFragment.kt`)

---

## 1. Scanner Screen

The Scanner HUD shows live telemetry (tracking badge, keyframes, depth latency, sparse points, camera position/delta, scale/config summary, and TSDF/RSS memory bar) and exposes two quick HUD toggles plus primary actions:

| Parameter / Control | UI Control | Default | Significance |
| :--- | :--- | :---: | :--- |
| **3D Preview** | Checkbox (`cbShowMeshPreview`) | `On` | Toggles live decimated TSDF preview mesh extraction and its OpenGL overlay on top of the camera feed. Turning off reduces background CPU work. |
| **Depth PiP** | Checkbox (`cbShowDepthPip`) | `On` | Toggles the Picture-in-Picture Turbo-colored metric depth heatmap overlay for live depth/scale/mask inspection. |

**Scanner Actions:**
- **`Settings`** (`btnSettings`) — Opens the full-screen tabbed `SettingsFragment`.
- **`Start Scan` / `Reset Scan`** (`btnStartResetScan`) — Begins capture or resets the active TSDF volume.
- **`Finish & Reconstruct`** (`btnFinishReconstruct`) — Opens the `ExportMeshOptionsSheet` to confirm export mode, then runs background export/re-integration in `ReconstructionService` and opens the 3D Model Viewer.

---

## 2. Settings Screen (`SettingsFragment`)

Open via the **`Settings`** button in the top-right of the Scanner HUD. Settings are grouped into **7 horizontal chip-filtered tabs**:
1. **Profiles**
2. **Depth & Scan**
3. **Display**
4. **Bundle Adj.**
5. **Seq. ICP**
6. **Multi-View**
7. **Mesh & Export**

Top-bar actions:
- **Active Profile Badge** — Shows the active profile name (and `· Modified` in amber if any profile-managed setting differs from its preset).
- **`Reset Section`** — Restores the current tab's settings to the active profile's defaults.
- **`Reset All`** — Restores all profile-managed settings to the active profile's defaults while preserving `Depth Estimation Model`, `3D Preview`, `Depth PiP`, and `roiBox`.

> [!NOTE]
> Changing **Depth Estimation Model**, **Voxel Quality Preset**, or switching to a **Profile** with a different voxel preset while keyframes are captured prompts for confirmation and resets the active TSDF volume when returning to the scanner.

---

### 2.1 Tab 1: Profiles (`ScanProfile`)

Selecting a profile configures voxel resolution, depth range, cache cap, BA, ICP, multi-view refinement, preview throttling, and mesh export defaults together while preserving your chosen **Depth Model** and **Display HUD toggles**.

| Profile | Target Scale | Voxels / Trunc | Depth Range | Cache Cap | Local BA / ICP / MV / Export Highlights |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Single Object** | Close-range 360° tabletop object | `4.0 mm` / `20.0 mm` (`High Detail`) | `0.08 – 1.5 m` | `180 KFs` | Sliding-window BA (interval 4), tight ICP (`3 cm` gate, `4 mm` RMSE), `Tabletop Solid` (Poisson Depth 10, Marching Cubes) |
| **Small Scene** *(default)* | Desk, workbench, or contained area | `6.0 mm` / `30.0 mm` (`Balanced`) | `0.10 – 3.0 m` | `240 KFs` | Sliding-window BA (interval 5), balanced ICP (`5 cm` gate, `5 mm` RMSE), `Standard TSDF` (Marching Cubes, Bi-Laplacian) |
| **Single Room** | Full room with walls, floor & furniture | `10.0 mm` / `50.0 mm` (`Fast`) | `0.15 – 4.5 m` | `360 KFs` | Covisibility Local BA, wider ICP (`7 cm` gate, `8 mm` RMSE), `Standard TSDF` (Surface Nets, Taubin) |
| **Multiple Rooms** | Large multi-room floorplans & corridors | `20.0 mm` / `100.0 mm` (`Large Scale`) | `0.20 – 5.5 m` | `500 KFs` | Covisibility Local BA, Seq+Loop SIFT RANSAC (`10 cm` gate, `12 mm` RMSE), Joint Bilateral depth, `Standard TSDF` (Surface Nets, Taubin) |

---

### 2.2 Tab 2: Depth & Scan (6 parameters)

| Parameter | Control | Default | Range / Options | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Depth Estimation Model** | Dropdown | `Depth Anything V2 Small (518px)` | `Depth Anything V2 Small (518px)`, `Distill-Any-Depth Small (518px)`, `MoGe-2 ViT-S (448px)`, `Depth Pro 2 Small (512px, Research)`, `Depth Anything 3 Small (504px, Direct Depth)`, `ARCore Native Depth (Hardware)` | Selects the neural depth model or hardware depth backend run on each keyframe. See [MODELS.md](MODELS.md). |
| **Voxel Quality Preset** | Dropdown | `Balanced (6.0 mm)` | `High Detail (4.0 mm / 20 mm)`, `Balanced (6.0 mm / 30 mm)`, `Fast (10.0 mm / 50 mm)`, `Large Scale (20.0 mm / 100 mm)` | Sets `ScalableTSDFVolume` voxel size and SDF truncation band. Smaller voxels give finer detail at higher RAM/CPU cost. |
| **Max Integration Depth** | Slider | `3.0 m` | `1.0 m – 10.0 m` (step `0.1 m`) | Far clipping distance for metric depth alignment, TSDF fusion, pose-graph bounds, and Depth PiP heatmap. |
| **Min Integration Depth** | Slider | `0.10 m` | `0.05 m – 1.00 m` (step `0.01 m`) | Near clipping distance to reject hand/lens near-field noise (clamped ≤ `Max Depth - 0.10 m`). |
| **Reintegration Cache Cap** | Slider | `240 KFs` | `30 – 600 KFs` (step `10 KFs`) | Maximum aligned keyframes kept in RAM for post-BA / MV-refinement TSDF re-integration at export. |
| **Depth Refinement Mode** | Dropdown | `3D Surface Bend (Color-Gated)` | `Joint Bilateral (5×5)`, `3D Surface Bend (Color-Gated)`, `None` | Per-keyframe depth filtering applied after metric alignment before TSDF fusion. |

---

### 2.3 Tab 3: Display (5 parameters)

| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **3D Mesh Preview** | Switch | `On` | `On` / `Off` | Enables live decimated TSDF mesh extraction and AR world-space overlay. |
| **Depth PiP Heatmap** | Switch | `On` | `On` / `Off` | Shows the Turbo-colored metric depth inset in the scanner viewfinder. |
| **Preview Mesh Max Triangles** | Slider | `50,000 tris` | `5,000 – 150,000 tris` (step `5,000`) | Triangle budget for live preview mesh clustering. Lower improves FPS on slower GPUs. |
| **Preview Refresh Interval** | Slider | `3 KFs` | `1 – 20 KFs` (step `1 KF`) | Minimum newly integrated keyframes required between live preview extractions. |
| **Preview Refresh Cooldown** | Slider | `2,000 ms` | `250 – 10,000 ms` (step `250 ms`) | Minimum elapsed time between consecutive preview mesh extractions. |

---

### 2.4 Tab 4: Bundle Adjustment (g2o) (`BaSettings`, 28 parameters)

#### Core Switches & Schedule
| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Enable g2o Bundle Adjustment** | Switch | `On` | `On` / `Off` | Master switch for g2o pose-graph and joint depth-scale bundle adjustment. |
| **Run Global BA at Export** | Switch | `On` | `On` / `Off` | Runs full global optimization across all keyframes and loop closures at export. |
| **Lock Depth Shift** | Switch | `On` | `On` / `Off` | Optimizes inverse-depth scale only (locking shift `b`) to prevent depth flattening in low-parallax scenes. |
| **Covisibility Local BA Graph** | Switch | `Off` | `On` / `Off` | Uses AliceVision-style BFS covisibility shell (`REFINED` / `CONSTANT` / `IGNORED`) instead of a recent sequential window. |
| **Allow Unverified Surface Pose Drift** | Switch | `Off` | `On` / `Off` | Permits surface-consistency factors to move camera poses without verified geometric edges. |
| **Depth Scale Bound** | Slider | `±25%` | `±0% – ±60%` (step `1%`) | Maximum relative deviation allowed for each keyframe's depth scale factor during BA. |
| **Surface Consistency Weight** | Slider | `1.0x` | `0.1x – 3.0x` (step `0.1x`) | Scales multi-view surface consistency factor weights in BA. |
| **ARCore VIO Prior Strength** | Slider | `1.0x` | `0.2x – 5.0x` (step `0.1x`) | Scales relative pose prior weight from ARCore VIO tracking. |
| **Sliding-Window BA Interval** | Slider | `Every 5 KFs` | `Off (0) – 30 KFs` (step `1 KF`) | Frequency of online local BA passes during capture (`0` defers all BA to export). |
| **Sliding-Window Size** | Slider | `8 KFs` | `4 – 20 KFs` (step `1 KF`) | Number of recent keyframes jointly optimized in each online sliding-window BA pass. |
| **Global BA Iterations** | Slider | `15` | `5 – 30` (step `1`) | Maximum Levenberg–Marquardt iterations for global BA at export. |

#### Surface Factors, Loop Gates, Affine Bounds & Robust Kernels
| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Surface Depth Gate (Min)** | Slider | `0.15 m` | `0.05 – 0.50 m` (step `0.01 m`) | Absolute minimum depth-agreement tolerance when forming BA surface consistency factors. |
| **Surface Depth Gate (Rel)** | Slider | `8%` | `2% – 25%` (step `1%`) | Relative depth-agreement tolerance (fraction of range) for BA surface correspondences. |
| **Surface Weight Ref Depth** | Slider | `0.85 m` | `0.25 – 2.50 m` (step `0.05 m`) | Reference distance at which BA surface factors keep full weight; farther observations decay quadratically. |
| **Loop Surface Max Angle** | Slider | `45°` | `15° – 90°` (step `1°`) | Maximum viewing-angle difference allowed for implicit loop-closure surface pairs in BA. |
| **Loop Surface Min Covisibility** | Slider | `0.38` | `0.10 – 0.80` (step `0.02`) | Minimum bidirectional landmark covisibility ratio for implicit BA loop surface pairs. |
| **Loop Surface Min Anchors** | Slider | `12` | `4 – 50` (step `1`) | Minimum ARCore sparse anchors required on both keyframes for implicit BA loop pairs. |
| **Min Affine Scale** | Slider | `0.40` | `0.10 – 0.80` (step `0.02`) | Lower clamp on per-keyframe affine inverse-depth scale in BA. |
| **Min Inverse Depth** | Slider | `0.18 m⁻¹` | `0.05 – 0.50 m⁻¹` (step `0.01`) | Lower bound on corrected inverse depth (`1/z`) inside BA surface residuals. |
| **Max Affine Scale** | Slider | `2.50` | `1.00 – 4.00` (step `0.05`) | Upper clamp on per-keyframe affine inverse-depth scale in BA. |
| **Metric Anchor Sigma** | Slider | `0.05 m` | `0.01 – 0.25 m` (step `0.01 m`) | Standard deviation for sparse ARCore metric depth anchors; lower pins scale tighter to ARCore. |
| **Surface Plane Sigma** | Slider | `0.04 m` | `0.01 – 0.20 m` (step `0.01 m`) | Point-to-plane residual sigma for multi-view surface consistency factors. |
| **Surface Inv-Depth Sigma** | Slider | `0.06` | `0.01 – 0.25` (step `0.01`) | Inverse-depth consistency residual sigma between covisible keyframes. |
| **Surface Huber Delta** | Slider | `0.05` | `0.01 – 0.30` (step `0.01`) | Huber robust kernel threshold for local (non-loop) surface factors. |
| **Loop Surface DCS Delta** | Slider | `0.08` | `0.01 – 0.40` (step `0.01`) | Dynamic Covariance Scaling (DCS) robust kernel threshold for loop-closure surface factors. |
| **Surface Min Normal Cosine** | Slider | `0.50` | `0.10 – 0.95` (step `0.05`) | Minimum normal cosine similarity required to accept a BA surface correspondence (`0.50` ≈ 60°). |
| **Local Surface Min Covisibility** | Slider | `0.25` | `0.05 – 0.80` (step `0.05`) | Minimum covisibility ratio between neighboring keyframes for local surface factors. |
| **Non-Adj Surface Min Covisibility** | Slider | `0.35` | `0.10 – 0.85` (step `0.05`) | Minimum symmetric covisibility ratio for long-baseline non-adjacent surface factors. |

---

### 2.5 Tab 5: Sequential & Loop ICP (`SequentialIcpSettings`, 26 parameters)

#### Solver & Feature Switches
| Parameter | Control | Default | Range | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Enable Sequential Projective ICP** | Switch | `On` | `On` / `Off` | Master switch for pairwise projective ICP between consecutive keyframes. |
| **Use Plane-to-Plane GICP** | Switch | `On` | `On` / `Off` | Uses plane-to-plane Generalized ICP (normal covariance weighting) instead of point-to-plane ICP. |
| **Enable 7-DOF Relative Depth Scale** | Switch | `On` | `On` / `Off` | Jointly estimates relative depth scale alongside 6-DOF SE(3) to absorb monocular scale jitter. |
| **Use Ceres Trust-Region Solver** | Switch | `On` | `On` / `Off` | Uses Ceres Solver 2.2.0 Levenberg–Marquardt on SE(3) instead of the legacy Gauss–Newton solver. |
| **Use Cauchy Loss (Fine Iterations)** | Switch | `On` | `On` / `Off` | Applies redescending Cauchy loss on fine Ceres ICP iterations (Huber on coarse) to suppress outliers. |
| **Enable SIFT RANSAC (Large Drift)** | Switch | `Off` | `On` / `Off` | Runs 3-pt Kabsch RANSAC over VLFeat RootSIFT correspondences to warm-start sequential ICP. |
| **Enable Loop SIFT RANSAC** | Switch | `On` | `On` / `Off` | Runs 3-pt Kabsch RANSAC over VLFeat RootSIFT correspondences to warm-start loop-closure ICP. |
| **Use AC-RANSAC (A-Contrario)** | Switch | `On` | `On` / `Off` | Uses adaptive A-Contrario NFA scoring instead of a fixed pixel threshold in SIFT RANSAC. |

#### Sequential ICP Gates & Weights
| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **SIFT Reprojection Weight** | Slider | `6.0x` | `Off (0.0x) – 10.0x` (step `0.5x`) | Weight of hybrid 2D RootSIFT reprojection residuals constraining lateral/yaw DOFs. |
| **Max Correspondence Gate** | Slider | `5 cm` | `1 – 15 cm` (step `1 cm`) | Maximum 3D distance for matching source/target surface points in sequential ICP. |
| **Max Accepted RMSE** | Slider | `5 mm` | `2 – 30 mm` (step `1 mm`) | Upper threshold on final depth RMSE to accept a refined sequential ICP edge. |
| **Max Same-Gate Error Ratio** | Slider | `0.70x` | `0.50x – 1.00x` (step `0.01x`) | Required final/initial RMSE improvement ratio under the same correspondence gate. |
| **Min Inliers** | Slider | `100` | `40 – 220` (step `10`) | Minimum inlier surface correspondences required to accept a sequential ICP edge. |
| **Min Well-Constrained DOFs** | Slider | `3 / 6` | `1 / 6 – 6 / 6` (step `1`) | Minimum non-degenerate Hessian eigen-directions required to prevent flat-plane sliding. |
| **Max Translation Delta** | Slider | `50 mm` | `5 – 100 mm` (step `1 mm`) | Maximum allowed translation adjustment relative to the VIO prior for one sequential edge. |
| **Max Rotation Delta** | Slider | `5.0°` | `1.0° – 10.0°` (step `0.5°`) | Maximum allowed rotation adjustment relative to the VIO prior for one sequential edge. |
| **Refined Edge Weight** | Slider | `1.5x` | `0.5x – 3.0x` (step `0.1x`) | Information weight of accepted sequential ICP edges in the g2o pose graph. |
| **ICP Min Valid Depth** | Slider | `0.08 m` | `0.02 – 0.50 m` (step `0.01 m`) | Minimum camera-space depth accepted when building ICP surface clouds. |

#### Loop-Closure ICP
| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Enable Loop-Closure ICP** | Switch | `On` | `On` / `Off` | Refines detected 360° loop-closure edges with projective ICP/GICP before adding to the pose graph. |
| **Loop Max Depth RMSE** | Slider | `15 mm` | `5 – 50 mm` (step `1 mm`) | Maximum post-optimization depth RMSE allowed to accept a loop-closure ICP edge. |
| **Loop Same-Gate Error Ratio** | Slider | `0.75x` | `0.40x – 1.00x` (step `0.01x`) | Required final/initial RMSE improvement ratio at the same gate for loop-closure edges. |
| **Loop Min Depth Inliers** | Slider | `60` | `20 – 200` (step `5`) | Minimum valid depth correspondences required to accept a loop-closure ICP edge. |
| **Loop Max Translation Delta** | Slider | `50 mm` | `10 – 200 mm` (step `5 mm`) | Maximum translation adjustment allowed from the loop-closure prior pose. |
| **Loop Max Rotation Delta** | Slider | `8.0°` | `1.0° – 20.0°` (step `0.5°`) | Maximum rotation adjustment allowed from the loop-closure prior pose. |
| **Loop Refined Edge Weight** | Slider | `0.5x` | `0.1x – 5.0x` (step `0.1x`) | Information weight applied to ICP-refined loop-closure edges in the g2o pose graph. |
| **SIFT Min Constrained DOFs** | Slider | `2` | `1 – 6` (step `1`) | Minimum well-constrained eigen-directions required from SIFT correspondences for SIFT-verified edges. |

---

### 2.6 Tab 6: Multi-View Refinement (`ExportMultiViewRefinementSettings`, 16 parameters)

| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Spatial Reference Bank Size** | Slider | `24 KFs` | `4 – 64 KFs` (step `2 KFs`) | Maximum keyframes retained in the online TSDF spatial reference bank for live consistency checks. |
| **Enable Multi-View Refinement** | Switch | `On` | `On` / `Off` | Master switch for export-time bidirectional all-view depth consistency filtering before final re-integration. |
| **Enable Consensus Depth Fusion** | Switch | `On` | `On` / `Off` | Replaces surviving depth pixels with a confidence-weighted consensus average of agreeing neighbor views. |
| **Max Neighbor Views** | Slider | `6` | `2 – 12` (step `1`) | Maximum covisible neighbor keyframes consulted per keyframe at export time. |
| **Min Baseline Distance** | Slider | `3 cm` | `1 – 15 cm` (step `1 cm`) | Minimum camera translation required between a keyframe and a candidate neighbor view. |
| **Max Neighbor Distance** | Slider | `2.5 m` | `0.5 – 5.0 m` (step `0.1 m`) | Maximum distance between camera centers when selecting neighbor views. |
| **Min Viewing Angle Cosine** | Slider | `0.25` | `0.05 – 0.80` (step `0.05`) | Minimum cosine of angle between viewing rays required to compare depth across views. |
| **Free-Space Violation Tolerance** | Slider | `6.5%` | `2.0% – 15.0%` (step `0.5%`) | Relative depth margin before a pixel is flagged as violating free space seen by a neighbor camera. |
| **Depth Consistency Tolerance** | Slider | `7.5%` | `2.0% – 15.0%` (step `0.5%`) | Relative depth agreement threshold used to count support and average consensus depths. |
| **Reprojection Pixel Tolerance** | Slider | `2.5 px` | `1.0 – 6.0 px` (step `0.5 px`) | Pixel tolerance (normalized to 256 px width) when reprojecting pixels into neighbor views. |
| **Min Free-Space Reject Views** | Slider | `2` | `1 – 6` (step `1`) | Number of neighbor views reporting a free-space violation required to reject a pixel. |
| **Min Unsupported Observation Views** | Slider | `3` | `1 – 6` (step `1`) | Number of neighbor views observing a region without matching depth before discarding the pixel. |
| **Max Consensus Fusion Shift** | Slider | `6.0%` | `1.0% – 15.0%` (step `0.5%`) | Caps how far consensus fusion may shift any pixel relative to its original depth. |
| **MV Min Valid Depth** | Slider | `0.05 m` | `0.01 – 0.50 m` (step `0.01 m`) | Minimum depth threshold accepted when sampling neighbor views during export-time refinement. |
| **MV Continuity Depth Tolerance** | Slider | `12%` | `2% – 40%` (step `1%`) | Relative depth difference allowed between adjacent neighbor pixels to treat them as a continuous surface. |
| **MV Covisibility Overlap Tolerance** | Slider | `25%` | `5% – 60%` (step `1%`) | Relative depth agreement tolerance used when scoring view-pair covisibility to pick neighbors. |

---

### 2.7 Tab 7: Mesh & Export Defaults (`MeshSmoothingMode` & `MeshExportOptions`, 18 parameters)

#### General Mesh Extraction & Smoothing
| Parameter | Control | Default | Range / Options | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Mesh Smoothing Mode** | Dropdown | `Bi-Laplacian (Kobbelt)` | `Taubin (Volume-Preserving)`, `Bi-Laplacian (Kobbelt)`, `SD Normal Filter (Sharp Edges)` | Post-extraction surface smoothing filter applied during export. |
| **Surface Extraction Method** | Dropdown | `Marching Cubes (Clean Manifold)` | `Surface Nets (Fast, Smooth)`, `Marching Cubes (Clean Manifold)` | Iso-surface extractor run on the TSDF volume. |
| **Default Export Mode** | Dropdown | `Standard TSDF` | `Standard TSDF`, `Tabletop Solid (3D Print)`, `Solidified Shell (Partial Scans)`, `Cutaway Solid (Room/Desk Diorama)` | Default mesh reconstruction pipeline pre-selected in the Export sheet. |

#### Tabletop Solid (3D Print)
| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Poisson Octree Quality** | Dropdown | `Balanced (Depth 9)` | `Fast (Depth 8)`, `Balanced (Depth 9)`, `High (Depth 10)` | Screened Poisson octree depth for watertight reconstruction. |
| **Auto-Remove Tabletop Plane** | Switch | `On` | `On` / `Off` | Automatically detects and removes the flat supporting tabletop plane beneath scanned objects. |
| **Base Trim Height** | Slider | `1%` | `0% – 40%` (step `1%`) | Fraction of total object height trimmed from the bottom to form a flat printable base. |
| **Flat Base Cut** | Switch | `On` | `On` / `Off` | Enables flat-plane bottom slicing and capping after Screened Poisson reconstruction. |
| **Poisson Point Weight** | Slider | `4.0` | `0.0 – 16.0` (step `0.5`) | Controls how tightly Screened Poisson interpolates input points vs. smoothing noise. |
| **Poisson Samples Per Node** | Slider | `1.5` | `1.0 – 8.0` (step `0.5`) | Minimum input samples per octree node before solving (noise regularizer). |
| **Poisson Bounding Scale** | Slider | `1.10` | `1.01 – 1.50` (step `0.01`) | Ratio between the Poisson solver cube and the mesh bounding box. |
| **Poisson Dirichlet Boundary** | Switch | `Off` | `On` / `Off` | Switches Screened Poisson from Neumann (free) to Dirichlet (zero-value) boundary conditions. |

#### Solidified Shell (Partial Scans)
| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Shell Thickness** | Slider | `12 mm` | `4 – 30 mm` (step `1 mm`) | Wall thickness generated behind open surface scans. |
| **Shell Closing Radius** | Slider | `6 mm` | `0 – 20 mm` (step `1 mm`) | Morphological closing radius used to seal small cracks/pinholes before thickening. |

#### Cutaway Solid (Diorama)
| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Cutaway Padding** | Slider | `20 mm` | `0 – 80 mm` (step `1 mm`) | Extra solid margin added around the clipped ROI diorama block. |
| **Seal Cutaway Pinholes** | Switch | `On` | `On` / `Off` | Automatically closes small surface pinholes in the cutaway block. |

#### Standard TSDF Hole Filling
| Parameter | Control | Default | Range / Step | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Max Hole Boundary Edges** | Slider | `500` | `0 – 1000` (step `50`) | Maximum boundary loop length (in edges) eligible for automatic hole filling (`0` disables). |
| **Force Watertight (Standard TSDF)** | Switch | `Off` | `On` / `Off` | Attempts to close all open boundaries in Standard TSDF mode regardless of size. |
| **Hole Fairing Iterations** | Slider | `5` | `0 – 10` (step `1`) | Laplacian smoothing passes applied to interior vertices of newly filled holes. |

---

## 3. Export / Reprocess Mesh Bottom Sheet (`ExportMeshOptionsSheet`)

Appears when tapping **`Finish & Reconstruct`** (Scanner) or **`Mesh Mode`** (Model Viewer). Allows quick confirmation or per-export override of:
- **Export Mode** (`Standard TSDF`, `Tabletop Solid`, `Solidified Shell`, `Cutaway Solid`)
- **Surface Extraction Method** (`Marching Cubes` / `Surface Nets` — shown on initial export, hidden on reprocess)
- **Mode-specific quick controls** (dynamically shown for the selected mode):
  - *Tabletop Solid*: `Poisson Quality`, `Auto-Remove Tabletop`, `Base Trim Height` (`0% – 40%`)
  - *Solidified Shell*: `Shell Thickness` (`4 – 30 mm`), `Shell Closing Radius` (`0 – 20 mm`)
  - *Cutaway Solid*: `Cutaway Padding` (`0 – 80 mm`), `Seal Cutaway Pinholes`

---

## 4. 3D Model Viewer Screen (`ModelViewerFragment`)

Display and inspection controls (do not alter the exported `.glb` or `.obj` files):

| Parameter | UI Control | Default | Options | Significance |
| :--- | :--- | :---: | :--- | :--- |
| **Shading Mode** | Segmented chips (`btnModeShaded`, `btnModeShadedWire`, `btnModeWireframe`, `btnModeClay`) | `Shaded` | `Shaded`, `Shaded+Wire`, `Wire`, `Clay` | Renders PBR/vertex-colored surface, surface + wireframe overlay, wireframe only, or matte neutral clay for geometry inspection. |
| **Ground Grid** | Pill toggle (`btnToggleGrid`) | `Grid: On` | `On` / `Off` | Toggles a ground-plane reference grid at `y = 0`. |
| **Studio Backdrop Theme** | Pill toggle (`btnToggleTheme`) | `Studio: Dark` | `Dark` / `Light` | Switches skybox backdrop between dark slate and light studio gray, adapting wireframe/grid contrast. |
| **Turntable Auto-Rotate** | Pill toggle (`btnToggleRotate`) | `Rotate: Off` | `On` / `Off` | Smoothly rotates the model around the vertical axis at `24°/s` (pauses while touching the screen). |
| **Camera View** | Pill button (`btnResetView`) & double-tap | Home framing | One-shot reset | Resets turntable yaw to `0°` and returns to the grounded auto-framed home view. |

> **Navigation Gestures:** Drag to orbit, two-finger drag to pan, pinch to zoom, and double-tap to reset view.

**Viewer Actions:**
- **`← New Scan`** (`btnBackToScanner`) — Returns to the Scanner screen.
- **`Mesh Mode`** (`btnMeshMode`) — Opens `ExportMeshOptionsSheet` to reprocess the current scan into a different mesh mode (e.g., switch from `Standard TSDF` to `Tabletop Solid` or `Cutaway Solid`) without re-scanning.
- **`Share .GLB`** / **`Share .OBJ`** (`btnShareGlb`, `btnShareObj`) — Shares the exported mesh files via Android's share sheet (`ModelFileProvider`).

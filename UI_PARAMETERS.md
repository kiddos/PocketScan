# PocketScan UI Parameters Reference

This document lists every user-controllable parameter exposed in the PocketScan Android UI, including where it lives, its default value and valid range, its significance in the reconstruction/viewing pipeline, and how to change it.

The UI is organized into three screens/panels:
1. **Scanner Screen** (`fragment_ar_scan.xml` / `ArScanFragment.kt`)
2. **BA & Sequential ICP Settings Bottom Sheet** (`bottom_sheet_ba_settings.xml` / `ArScanFragment.kt`)
3. **3D Model Viewer Screen** (`fragment_model_viewer.xml` / `ModelViewerFragment.kt`)

---

## 1. Scanner Screen

### 1.1 Voxel Quality Preset
- **UI Control:** Left dropdown (`Spinner`, `spinnerQualityPreset`) at the top of the bottom controls panel.
- **Options & Values (`ScanConfig.kt`):**
  - `High Detail (1.5 mm)` — `voxelSizeMeters = 0.0015`, `sdfTruncMeters = 0.0060`
  - `Balanced (6.0 mm)` *(default)* — `voxelSizeMeters = 0.0060`, `sdfTruncMeters = 0.0300`
  - `Fast (10.0 mm)` — `voxelSizeMeters = 0.0100`, `sdfTruncMeters = 0.0500`
- **Significance:** Sets the Open3D `ScalableTSDFVolume` voxel grid resolution and signed-distance truncation band. Smaller voxels preserve sharper edges and fine geometry at higher memory and integration cost; larger voxels integrate faster, cover bigger scenes more reliably, and smooth over small depth jitter.
- **How to Change:** Tap the left dropdown in the bottom panel and select a preset. Changing it triggers `engine.reconfigure(...)` on a background IO thread.

> **Note:** `scan_config.h` defines different C++ enum defaults (`BALANCED`: `2.5 mm / 10.0 mm`, `FAST`: `4.0 mm / 16.0 mm`), but the Android UI passes `ScanConfig.kt`'s float values directly.

### 1.2 Depth Estimation Model
- **UI Control:** Right dropdown (`Spinner`, `spinnerDepthModel`) at the top of the bottom controls panel.
- **Options (`DepthModelType` in `ScanConfig.kt`):**
  - `Depth Anything V2 Small (Balanced, 336px)` *(default)* — `models/depth_anything_v2_small_336_fp16.tflite`
  - `Depth Anything V2 Small (High-Detail, 518px)` — `models/depth_anything_v2_small_fp16.tflite`
  - `Depth Anything V2 Small (Fast, 252px)` — `models/depth_anything_v2_small_252_fp16.tflite`
  - `Distill-Any-Depth Small (Sharp, 336px)` — `models/distill_any_depth_small_336_fp16.tflite`
  - `MoGe-2 ViT-S (Metric Geometry, 448px)` — `models/moge_2_vits_normal.tflite` (multi-output pointmap + normals + mask + scale)
  - `MiDaS v2.1 Small (Real-Time Neural, 256px)` — `models/midas_v21_small_256_fp16.tflite`
  - `ARCore Native Depth (Hardware 30 FPS, ~0ms)` — `arcore_hardware_depth`
- **Significance:** Chooses the depth backend used for every keyframe. Higher-resolution neural models improve geometric detail and surface sharpness at the cost of inference latency; `ARCore Native Depth` uses hardware depth when supported by the device for near-zero CPU latency.
- **How to Change:** Tap the right dropdown in the bottom panel and select a model. Switching reconfigures the native engine on `Dispatchers.IO`.

### 1.3 Max Integration Depth
- **UI Control:** Slider (`SeekBar`, `seekMaxDepth`) labeled `Max Depth: X.X m`.
- **Range / Step / Default:** `1.0 m` to `4.5 m`, step `0.1 m`, default **`3.5 m`**.
- **Significance:** Sets the far clipping distance for metric depth alignment, TSDF integration, and pose-graph/depth heatmap bounds via `engine.setMaxDepthMeters(...)`. Lower values reject noisy far background walls/clutter on close-range objects; higher values (e.g., `3.5–4.5 m`) are needed for larger scenes or walkarounds.
- **How to Change:** Drag the `1.0m`–`4.5m` slider in the bottom controls panel. Updates take effect immediately.

### 1.4 3D Preview
- **UI Control:** Checkbox (`CheckBox`, `cbShowMeshPreview`) labeled `3D Preview`.
- **Default:** `On` (`true`).
- **Significance:** Enables or disables live decimated preview mesh extraction in the native pipeline and its OpenGL overlay on top of the camera feed. Turning it off reduces background mesh extraction work during scanning.
- **How to Change:** Toggle the `3D Preview` checkbox. Calls both `overlayRenderer?.setShowMeshPreview(...)` and `engine.setMeshPreviewEnabled(...)`.

### 1.5 Depth PiP
- **UI Control:** Checkbox (`CheckBox`, `cbShowDepthPip`) labeled `Depth PiP`.
- **Default:** `On` (`true`).
- **Significance:** Shows or hides the picture-in-picture Turbo-colored metric depth heatmap overlay so you can visually verify depth quality, range, and edge masking while scanning.
- **How to Change:** Toggle the `Depth PiP` checkbox.

---

## 2. Bundle Adjustment & Sequential ICP Settings Bottom Sheet

Open this sheet by tapping the **`BA Settings`** button in the top-right corner of the scanner HUD.
- All changes apply live as you toggle switches/checkboxes or drag sliders (`engine.setBaConfig(...)` and `engine.setSequentialIcpConfig(...)`).
- Tap **`Reset`** in the top-right corner of the sheet to restore all `BaSettings` and `SequentialIcpSettings` defaults.
- Tap **`Apply & Close`** to re-apply and dismiss the sheet.

### 2.1 Bundle Adjustment (g2o) (`BaSettings`)

| Parameter | UI Control | Default | Range / Step | Significance | How to Change |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Enable g2o Bundle Adjustment** | Switch (`switchBaEnabled`) | `On` | `On` / `Off` | Master switch for g2o pose-graph & joint depth-scale bundle adjustment during scanning and export. Disabling leaves raw ARCore VIO poses and per-frame depth alignment untouched. | Toggle the switch. |
| **Run Global BA at Export** | Switch (`switchEnableGlobalBa`) | `On` | `On` / `Off` | Runs a full global optimization over all keyframes (plus loop closures) when tapping *Finish & Reconstruct*. Improves global consistency at the cost of extra export time. | Toggle the switch. |
| **Lock Depth Shift** | Switch (`switchLockDepthShift`) | `On` | `On` / `Off` | Constrains BA to optimize inverse-depth **scale only** (locking shift `b`). Prevents depth flattening or runaway shift drift in low-parallax scenes. | Toggle the switch. |
| **Covisibility Local BA Graph** | Switch (`switchCovisLocalBa`) | `Off` | `On` / `Off` | Uses AliceVision-style BFS covisibility neighborhood (`REFINED` / `CONSTANT` shell / `IGNORED`) instead of a strictly temporal sliding window. | Toggle the switch. |
| **Depth Scale Bound** | Slider (`seekMaxScaleDev`) | `±25%` (`0.25`) | `±0%` to `±60%`, step `1%` | Maximum allowed relative deviation of each keyframe's depth scale factor during BA. Larger bounds allow stronger correction for scale jitter but risk over-stretching poorly constrained frames. | Drag the slider. |
| **Surface Consistency Weight** | Slider (`seekSurfaceWeight`) | `1.0x` | `0.1x` to `3.0x`, step `0.1x` | Scales the weight of multi-view surface consistency terms in BA. Higher values pull overlapping surfaces into tighter agreement; lower values give more trust to sparse anchors and VIO poses. | Drag the slider. |
| **ARCore VIO Prior Strength** | Slider (`seekVioPrior`) | `1.0x` | `0.2x` to `5.0x`, step `0.1x` | Scales the relative pose prior from ARCore VIO tracking. Higher values anchor poses more tightly to ARCore (safer on featureless scenes); lower values allow BA and ICP more freedom to correct drift. | Drag the slider. |
| **Sliding-Window BA Interval** | Slider (`seekSlidingInterval`) | `Every 5 KFs` | `Off` (`0`) to `30 KFs`, step `1` | How often online sliding-window BA runs during capture. Smaller intervals keep drift down continuously with higher CPU load; `0` (`Off`) disables online sliding-window BA. | Drag the slider (`0` displays `Off`). |
| **Sliding-Window Size** | Slider (`seekSlidingSize`) | `8 KFs` | `4` to `20 KFs`, step `1` | Number of recent keyframes jointly optimized in each online sliding-window BA pass. Larger windows enforce longer-range consistency but increase solve time. | Drag the slider. |
| **Global BA Iterations** | Slider (`seekGlobalIters`) | `15` | `5` to `30`, step `1` | Maximum solver iterations for global BA at export time. More iterations help convergence on large scans at a small export-time cost. | Drag the slider. |

### 2.2 Sequential ICP Refinement (`SequentialIcpSettings`)

| Parameter | UI Control | Default | Range / Step | Significance | How to Change |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Enable Sequential Projective ICP** | Switch (`switchSeqIcpEnabled`) | `On` | `On` / `Off` | Master switch for pairwise projective ICP edge refinement between consecutive covisible keyframes before adding pose-graph constraints. Reduces double walls and frame-to-frame pose drift. | Toggle the switch. |
| **Use Plane-to-Plane GICP** | Checkbox (`checkSeqIcpUseGicp`) | `On` | `On` / `Off` | Uses plane-to-plane Generalized ICP (surface-normal covariance weighting) instead of standard point-to-plane ICP. Typically more accurate on curved and multi-planar surfaces. | Check or uncheck the box. |
| **Enable 7-DOF Relative Depth Scale** | Checkbox (`checkSeqIcpRelScale`) | `On` | `On` / `Off` | Jointly estimates a relative depth-scale nuisance parameter alongside the 6-DOF SE(3) pose delta. Absorbs monocular depth scale jitter so it does not bias Z translation. | Check or uncheck the box. |
| **Enable SeqICP SIFT RANSAC (Large Drift)** | Checkbox (`checkSeqIcpSiftRansac`) | `Off` | `On` / `Off` | Runs 3-point Kabsch RANSAC over VLFeat RootSIFT correspondences to warm-start sequential ICP when tracking drift is large. | Check or uncheck the box. |
| **Enable LoopICP SIFT RANSAC** | Checkbox (`checkSeqIcpLoopSiftRansac`) | `On` | `On` / `Off` | Runs 3-point Kabsch RANSAC over VLFeat RootSIFT correspondences on loop-closure ICP pairs to recover large loop drift. | Check or uncheck the box. |
| **AC-RANSAC NFA (Adaptive Threshold)** | Checkbox (`checkSeqIcpAcRansac`) | `On` | `On` / `Off` | Uses AliceVision's A-Contrario Number of False Alarms (NFA) scoring with `frexp` lower-bound sort-skip in SIFT RANSAC instead of a fixed pixel threshold. | Check or uncheck the box. |
| **SIFT Reprojection Weight** | Slider (`seekSeqIcpSiftWeight`) | `3.0x` | `Off` (`0.0x`) to `6.0x`, step `0.5x` | Weight of the hybrid 2D RootSIFT reprojection residual added to depth ICP. Helps constrain lateral and yaw DOFs where pure depth geometry is ambiguous (e.g., flat walls/tables). | Drag the slider (`0` displays `Off`). |
| **Max Correspondence Gate** | Slider (`seekSeqIcpMaxDist`) | `5 cm` (`0.05 m`) | `1 cm` to `15 cm`, step `1 cm` | Maximum 3D distance for matching source and target surface points during sequential ICP. Wider gates recover larger drift; tighter gates reject outlier correspondences. | Drag the slider. |
| **Max Accepted RMSE** | Slider (`seekSeqIcpMaxRmse`) | `5 mm` (`0.005 m`) | `2 mm` to `30 mm`, step `1 mm` | Upper threshold on final alignment RMSE for accepting a refined sequential ICP edge. Lower values are stricter (fewer bad edges); higher values accept noisier matches. | Drag the slider. |
| **Max Same-Gate Error Ratio** | Slider (`seekSeqIcpErrorRatio`) | `0.70x` | `0.50x` to `1.00x`, step `0.01x` | Requires the refined RMSE to improve over the initial RMSE by at least this ratio under the same correspondence gate before accepting the edge. Prevents accepting marginal or non-improving alignments. | Drag the slider. |
| **Min Inliers** | Slider (`seekSeqIcpMinInliers`) | `100` | `40` to `220`, step `10` | Minimum number of inlier surface correspondences required to accept a sequential ICP refinement. Prevents noisy updates on low-overlap or sparse frames. | Drag the slider. |
| **Min Well-Constrained DOFs** | Slider (`seekSeqIcpMinDofs`) | `3 / 6` | `1 / 6` to `6 / 6`, step `1` | Minimum number of non-degenerate Hessian eigen-directions (degrees of freedom) required to accept an ICP edge. Guards against slipping on single flat planes. | Drag the slider. |
| **Max Translation Delta** | Slider (`seekSeqIcpMaxDeltaT`) | `20 mm` (`0.020 m`) | `5 mm` to `50 mm`, step `1 mm` | Maximum allowed translation correction relative to the VIO prior for a single sequential ICP edge. Clips or rejects outlier jumps. | Drag the slider. |
| **Max Rotation Delta** | Slider (`seekSeqIcpMaxDeltaR`) | `2.5°` | `1.0°` to `10.0°`, step `0.5°` | Maximum allowed rotation correction relative to the VIO prior for a single sequential ICP edge. Guards against erroneous rotational snaps. | Drag the slider. |
| **Refined Edge Weight** | Slider (`seekSeqIcpWeight`) | `1.5x` | `0.5x` to `3.0x`, step `0.1x` | Weight assigned to accepted sequential ICP edges inside the g2o pose graph. Higher values make BA follow ICP refinements more strongly. | Drag the slider. |

### 2.3 Depth & Mesh Filtering (`DepthRefinementMode`, `MeshSmoothingMode`)

| Parameter | UI Control | Default | Options | Significance | How to Change |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Depth Refinement Mode** | Dropdown (`spinnerDepthRefinementMode`) | `3D Surface Bend (Color-Gated)` | `Joint Bilateral (5×5)`, `3D Surface Bend (Color-Gated)`, `None` | Controls per-keyframe metric depth smoothing after alignment: `3D Surface Bend` flattens interior noise while preserving slanted planes and sharp RGB-aligned edges. | Tap the dropdown and select a mode. |
| **Mesh Smoothing Mode** | Dropdown (`spinnerMeshSmoothingMode`) | `Bi-Laplacian (Kobbelt)` | `Taubin (Volume-Preserving)`, `Bi-Laplacian (Kobbelt)`, `SD Normal Filter (Sharp Edges)` | Controls Stage 3 post-processing smoothing at export: `Bi-Laplacian` reduces Marching Cubes noise with minimal shrinkage; `SD Normal Filter` uses Static/Dynamic normal filtering + ShapeUp vertex projection for crisp edges. | Tap the dropdown and select a mode. |

---

## 3. 3D Model Viewer Screen

These controls appear in the bottom dock after reconstruction completes and affect **display/inspection only** (they do not alter the exported `.glb` or `.obj` files).

| Parameter | UI Control | Default | Options | Significance | How to Change |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Shading Mode** | Segmented chips (`btnModeShaded`, `btnModeShadedWire`, `btnModeWireframe`, `btnModeClay`) | `Shaded` | `Shaded`, `Shaded+Wire`, `Wire`, `Clay` | Controls how the mesh is rendered: PBR/vertex-colored surface (`Shaded`), surface with cyan/dark wireframe overlay (`Shaded+Wire`), triangle edges only (`Wire`), or matte neutral gray (`Clay`) for inspecting geometry and normals without color distractions. | Tap the desired chip in Row 1 of the bottom dock. |
| **Ground Grid** | Pill toggle (`btnToggleGrid`) | `Grid: On` | `On` / `Off` | Toggles a ground-plane reference grid at `y = 0` to help judge scale, orientation, and grounding. | Tap the `Grid` pill in Row 2. |
| **Studio Backdrop Theme** | Pill toggle (`btnToggleTheme`) | `Studio: Dark` | `Dark` / `Light` | Switches the skybox backdrop between dark slate and light studio gray, automatically adapting wireframe and grid colors for contrast. | Tap the `Studio` pill in Row 2. |
| **Turntable Auto-Rotate** | Pill toggle (`btnToggleRotate`) | `Rotate: Off` | `On` / `Off` | Smoothly rotates the model around the vertical axis at `24°/s` (pausing automatically while touching the screen). | Tap the `Rotate` pill in Row 2. |
| **Camera View** | Pill button (`btnResetView`) & gesture | Home framing | One-shot reset | Resets turntable yaw to `0°` and returns the camera to its grounded auto-framed home position. | Tap **`Reset View`** or **double-tap** anywhere on the 3D scene. |

> **Navigation Gestures:** Drag to orbit, two-finger drag to pan, pinch to zoom, and double-tap to reset view.

---

## Action Buttons (Non-Parameter Controls)

For completeness, the primary action buttons are:
- **Scanner Screen:** `Start Scan` / `Reset Scan` (starts capture or resets the TSDF volume), `Finish & Reconstruct` (stops capture, runs export-time BA/loop closures, Marching Cubes, and post-processing, then opens the viewer).
- **Model Viewer Screen:** `← New Scan` (returns to the scanner), `Share .GLB` and `Share .OBJ` (shares the exported mesh files via Android's share sheet).

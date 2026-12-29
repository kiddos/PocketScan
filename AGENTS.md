# PocketScan — Repository Guide for Coding Agents

PocketScan is an on-device Android 3D reconstruction app (Kotlin UI + C++20 native pipeline) combining ARCore VIO tracking, LiteRT monocular depth estimation, sparse-to-dense metric depth alignment, g2o pose-graph / bundle adjustment optimization, and Open3D `ScalableTSDFVolume` volumetric fusion.

---

## 1. Architecture & Dataflow

The native pipeline (`ReconstructionPipeline`) runs across three threads connected by bounded lock-free SPSC ring buffers (`LockFreeRingBuffer`, capacity = 4, drop-oldest):

1. **GL / AR Thread (`OnDrawFrame`)**:
   - `ArCoreTracker` steps the ARCore C session, converts OpenGL poses (`+X` right, `+Y` up, `-Z` forward) to CV convention (`+X` right, `+Y` down, `+Z` forward) via `ConvertGlPoseToCvPose`, applies anchor relocalization on tracking resume, and runs the 3-stage keyframe gatekeeper (`KeyframeGatekeeperConfig`: tracking + feature count, angular/linear velocity + adaptive Laplacian sharpness blur gate, and SE(3) translation/rotation baseline).
   - Converts `YUV_420_888` → `RGB888` (`image_preprocess_neon`) and pushes a `KeyframePacket` into `capture_to_depth_queue_`.
2. **Depth Worker Thread (`depth_worker_`)**:
   - Letterboxes RGB (`ResizeRgbLetterboxFloatNeon`) with neutral ImageNet-mean padding (`[0.485, 0.456, 0.406]` for models with built-in ImageNet norm, `[0, 0, 0]` otherwise).
   - Runs LiteRT C API inference (`DepthEstimator`, XNNPACK 4-thread CPU) to predict relative disparity (or multi-output pointmap/mask/scale for `MoGe-2-LiteRT`) and unletterboxes to aspect-preserving target resolution.
   - Runs `MetricDepthAligner` (`MetricDepthAlignerConfig`): projects sparse ARCore 3D world points (+ optional raw depth anchors), downweights disparity-edge anchors, solves 2-point RANSAC + 5-iteration standardized Huber IRLS for `(scale, shift)` with temporal regularization, applies regularized planar inverse-depth tilt `(tilt_u, tilt_v)`, masks silhouettes via 3×3 Sobel + 1-px ramp trim, and smooths interior surfaces with a 5×5 joint bilateral filter.
   - Pushes `MetricKeyframe` into `depth_to_tsdf_queue_`.
3. **TSDF & Optimization Worker Thread (`tsdf_worker_`)**:
   - Registers the keyframe in `PoseGraphOptimizer` (`BaConfig`), runs sliding-window g2o joint BA every `sliding_window_interval` keyframes, and feeds updated pose/affine state back to `MetricDepthAligner::UpdateReferenceKeyframePose`.
   - Integrates into `TsdfVolumeManager` (`ScalableTSDFVolume`) after depth-range clipping, optional ROI clipping, and slope-aware multi-view geometric consistency filtering against the last `M = 2` keyframes.
   - Periodically extracts a decimated live preview mesh (`PreviewMeshSnapshot`) for the AR overlay.
4. **Final Export (`ExtractAndExportMesh`)**:
   - Flushes queues, runs export-time global g2o BA + projective ICP loop closures, and re-integrates all cached keyframes (`kMaxCachedKeyframesForReintegration = 240`, skipped if any keyframes were uncached) when pose or scale corrections exceed threshold.
   - Runs Marching Cubes and 4-stage post-processing (`TsdfPostProcessConfig`: topology cleanup, floating-island removal, Taubin smoothing, quadric decimation) and exports `.glb` + `.obj`.

---

## 2. Repository Layout

- `app/src/main/cpp/` — Native C++20 reconstruction pipeline, host tools, and unit tests:
  - `include/` & `src/`:
    - `arcore_tracker.{h,cpp}` — ARCore capture, pose conversion, relocalization, `KeyframeGatekeeperConfig`.
    - `image_preprocess_neon.{h,cpp}` — YUV420→RGB888, bilinear resize, letterbox + normalization.
    - `depth_estimator.{h,cpp}` — LiteRT C API inference, built-in norm detection, `MoGe-2` multi-output decoding.
    - `metric_depth_aligner.{h,cpp}` — Sparse/raw-depth correspondence builder, RANSAC + Huber IRLS, planar tilt, Sobel masking, bilateral filter, `MetricDepthAlignerConfig`.
    - `pose_graph_optimizer.{h,cpp}` — g2o sliding-window & global BA (`BaConfig`), degeneracy-aware projective ICP (`IcpConfig`, `SequentialIcpConfig`: Plane-to-Plane GICP / Point-to-Plane, 7-DOF relative depth scale, hybrid VLFeat RootSIFT 2D reprojection + optional 3-pt Kabsch RANSAC, `SeqICP`/`LoopICP` RMSE logging), and loop closures.
    - `tsdf_volume_manager.{h,cpp}` — Multi-view consistency filter, ROI/depth clipping, `ScalableTSDFVolume`, `TsdfPostProcessConfig`, `.glb`/`.obj` export.
    - `reconstruction_pipeline.{h,cpp}` — Multi-threaded orchestrator, preview mesh clustering, config forwarding.
    - `scan_config.h` — Shared presets, model paths, ROI wireframe & depth heatmap helpers.
    - `jni_bridge.{h,cpp}` — JNI bindings to `NativeReconstructionEngine.kt`.
  - `third_party/open3d/` — Mobile Open3D `ScalableTSDFVolume` & Marching Cubes (`open3d_mobile.cpp`).
  - `tools/pipeline_runner.cpp` — Unified parameterized host runner (`pocketscan_pipeline_runner`).
  - `tests/` — GoogleTest native test suite (113 tests across 9 test executables; see [TESTING.md](TESTING.md)).
- `app/src/main/java/app/kiddos/pocketscan/` — Android UI & engine bridge:
  - `engine/NativeReconstructionEngine.kt`, `engine/ScanConfig.kt` — JNI wrapper, `VoxelQualityPreset`, `DepthModelType`, `BaSettings`, `SequentialIcpSettings`.
  - `ui/scanner/ArScanFragment.kt`, `ui/scanner/ScanOverlayRenderer.kt` — Live AR capture UI, Max Depth & BA/Sequential ICP Settings bottom sheet, live preview mesh overlay.
  - `ui/viewer/ModelViewerFragment.kt`, `ui/viewer/GlbGeometryExtractor.kt` — Post-scan 3D GLB viewer.
- `app/src/main/assets/models/` — Bundled `.tflite` models (gitignored).
- `scripts/benchmark/` — Tracked host benchmark, evaluation, and visualization suite:
  - `prepare_table_scene_test_depth.py` — Precomputes real LiteRT disparities into `build-host/test_depth_cache/table_scene/` for `pocketscan_table_scene_integration_tests`.
  - `run_all_datasets.py` — End-to-end orchestrator across `phone`, `piano`, `table2`, `table_scene`, `office`.
  - `run_tflite_batch.py` — Batch LiteRT (`ai_edge_litert`) inference over dumped keyframe tensors.
  - `eval_dataset_result.py` — Quantitative metrics vs. `sfm_points_metric.npy` + multi-view mesh, depth, and timeline renders.
  - `sfm/` — COLMAP SfM ground-truth generators (`run_phone_sfm.py`, `run_piano_sfm.py`, `run_table2_sfm.py`, `run_table_scene_sfm.py`, `run_office_sfm.py`).
- `scripts/export_distill_any_depth.py` — HF → NHWC FP16 LiteRT exporter for Distill-Any-Depth Small.
- `pyproject.toml` — Python dependencies for benchmark, evaluation, SfM, and optional `export` extra.
- `data/`, `build-host/`, `test-result/`, `.venv/` — Local datasets, host build artifacts, evaluation outputs, and virtualenvs (all gitignored).

---

## 3. Supported Depth Models (`DepthModelType`)

| Model | Asset Path | Input | Notes |
| :--- | :--- | :---: | :--- |
| `DEPTH_ANYTHING_V2_SMALL` | `models/depth_anything_v2_small_fp16.tflite` | 518×518 | App default; highest detail DA2, built-in ImageNet norm |
| `DISTILL_ANY_DEPTH_SMALL` | `models/distill_any_depth_small_fp16.tflite` | 518×518 | NHWC FP32 with baked-in ImageNet norm & GPU-friendly eager attention |
| `MOGE_2_VITS` | `models/moge_2_vits_normal.tflite` | multi-out | Outputs 3D points + normals + mask + scale (`IsMogeMultiOutput()`) |
| `DEPTH_PRO_2_SMALL` | `models/depth_pro_2_small_512.tflite` | 512×512 | DINOv3 ViT-S/16 + DPT; built-in ImageNet norm (`apple-amlr` non-commercial) |
| `DEPTH_ANYTHING_3_SMALL` | `models/da3_small_504.tflite` | 504×504 | Direct-depth (`1/z` auto-inverted by `DepthEstimator`), built-in ImageNet norm (Apache 2.0) |
| `ARCORE_HARDWARE_DEPTH` | `arcore_hardware_depth` | hardware | Uses ARCore dense depth when supported, else falls back |

---

## 4. Build & Test Commands

### Host C++ Build & Unit Tests (Required on every C++ change)
See [TESTING.md](TESTING.md) for the full test matrix and `test-result/` reproduction guide.
```bash
uv run python scripts/benchmark/prepare_table_scene_test_depth.py
cmake -S app/src/main/cpp -B build-host
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```
Builds all 9 GoogleTest binaries (`113` tests) **and** `build-host/pocketscan_pipeline_runner` (`POCKETSCAN_BUILD_TOOLS=ON`, fetching `g2o`/`vlfeat_sift` via `FetchContent` and using vendored `third_party/poisson_recon/`).

### Python Benchmark Environment
```bash
uv sync
```
(Or use `build-host/.venv/bin/python` if already provisioned.)

### Android Build & JVM Tests (Required when modifying Kotlin, JNI, Gradle, or Android resources)
```bash
./gradlew testDebugUnitTest assembleDebug
```

---

## 5. Mandatory Benchmark & Quality Verification Gate (Large Changes)

Whenever you make a **large or algorithmically significant change** to the reconstruction pipeline—including changes to:
- `arcore_tracker.*` (keyframe gatekeeper, sharpness, relocalization)
- `image_preprocess_neon.*` or `depth_estimator.*` (letterboxing, normalization, model output decoding)
- `metric_depth_aligner.*` (scale/shift IRLS, planar tilt, Sobel masking, bilateral filter)
- `pose_graph_optimizer.*` (g2o BA, ICP, loop closure, re-integration)
- `tsdf_volume_manager.*` or `open3d_mobile.cpp` (multi-view consistency, free-space carving, voxel/truncation, mesh post-processing)
- `reconstruction_pipeline.*` (threading, queue capacities, depth/ROI wiring)

you **MUST** run the end-to-end host benchmark and visually inspect the reconstructed meshes before concluding:

### Step A: Rebuild Host Tools & Run Unit Tests
```bash
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### Step B: Run the 4-Dataset Benchmark
- If you modified `arcore_tracker.*`, `image_preprocess_neon.*`, or `depth_estimator.*` preprocessing, pass `--force-dump` so keyframe inputs and cached TFLite disparities in `build-host/pipeline_cache/` are regenerated:
  ```bash
  uv run python scripts/benchmark/run_all_datasets.py --force-dump
  ```
- Otherwise (changes only to alignment, pose graph, TSDF, or post-processing), reuse cached TFLite disparities:
  ```bash
  uv run python scripts/benchmark/run_all_datasets.py
  ```
- For targeted iteration on a single dataset/model before the full 4-dataset run:
  ```bash
  uv run python scripts/benchmark/run_all_datasets.py --datasets piano --models da2_518
  ```
  `pocketscan_pipeline_runner` also exposes CLI flags for ablation without recompiling: `--voxel`, `--trunc`, `--max-depth`, `--roi-clipping`, `--roi`, `--enable-tilt`, `--tilt-lambda`, `--silhouette-grad`, `--max-rel-diff`, `--ba-enabled`, `--icp-gicp`, `--icp-rel-scale`, `--icp-sift-weight`, `--sift-ransac`, `--icp-prior-reg`, `--icp-degen-weight`, `--min-trans-delta`, `--min-rot-deg`, plus `--mode eval_icp` for pairwise ICP A/B evaluation across unperturbed and perturbed poses.

### Benchmark Datasets
- `phone` (1080×1920, voxel 4 mm / trunc 16 mm): close-range desk keyboard/mouse scan; tests fine detail and low-noise alignment.
- `piano` (1080×1920, voxel 6 mm / trunc 30 mm): ~3 m glossy black grand piano walkaround; stresses extended depth range (> 2.5 m), specular surfaces, slanted lid consistency, and 113-keyframe BA.
- `table2` (1080×1920, voxel 4 mm / trunc 16 mm): cluttered desk with monitor, keyboard, speaker, and walls; tests vertical surfaces and clutter.
- `table_scene` (739×458, voxel 4 mm / trunc 16 mm): multi-object tabletop loop (teddy bear, remote, ornament, backdrop); tests loop consistency and landscape aspect ratio.

### Step C: Verify Quantitative Quality Against Baseline
Check `test-result/pipeline_eval/<dataset>/<model>/summary.json` and the summary table in `test-result/pipeline_eval/all_datasets_summary.png`.

Reference baseline (`da2_518`, `moge_2_vits`, and `depth_pro_2_s`):

| Dataset | Model | KFs | Depth MAE | SfM→Mesh Med | F@30mm | F@50mm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `phone` | `da2_518` | 13/13 | 7.7 mm | 4.53 mm | 91.4% | 96.1% |
| `phone` | `moge_2_vits` | 13/13 | 9.2 mm | 5.08 mm | 90.3% | 95.7% |
| `phone` | `depth_pro_2_s` | 13/13 | 10.09 mm | 5.62 mm | 85.3% | 92.7% |
| `phone` | `da3_small` | 13/13 | 9.56 mm | 5.65 mm | 85.4% | 93.0% |
| `piano` | `da2_518` | 113/113 | 128.93 mm | 28.36 mm | 32.7% | 54.6% |
| `piano` | `moge_2_vits` | 113/113 | 131.95 mm | 39.22 mm | 28.8% | 50.4% |
| `piano` | `depth_pro_2_s` | 112/113 | 140.0 mm | 37.69 mm | 30.7% | 50.9% |
| `piano` | `da3_small` | 110/113 | 146.74 mm | 49.58 mm | 28.7% | 49.0% |
| `table2` | `da2_518` | 30/30 | 20.18 mm | 9.38 mm | 79.7% | 89.4% |
| `table2` | `moge_2_vits` | 30/30 | 23.9 mm | 9.33 mm | 78.6% | 88.7% |
| `table2` | `depth_pro_2_s` | 29/30 | 22.98 mm | 10.76 mm | 82.7% | 91.2% |
| `table2` | `da3_small` | 30/30 | 28.86 mm | 9.48 mm | 78.3% | 89.0% |
| `table_scene` | `da2_518` | 85/91 | 15.27 mm | 6.27 mm | 60.2% | 80.7% |
| `table_scene` | `moge_2_vits` | 89/91 | 20.49 mm | 8.16 mm | 55.4% | 74.3% |
| `table_scene` | `depth_pro_2_s` | 91/91 | 21.85 mm | 7.1 mm | 60.1% | 76.5% |
| `table_scene` | `da3_small` | 91/91 | 24.9 mm | 7.85 mm | 62.2% | 78.7% |
| `office` | `da2_518` | 105/112 | 70.42 mm | 27.72 mm | 37.8% | 60.0% |
| `office` | `moge_2_vits` | 109/112 | 78.18 mm | 28.05 mm | 31.3% | 50.7% |
| `office` | `depth_pro_2_s` | 109/112 | 76.68 mm | 23.39 mm | 37.7% | 57.4% |
| `office` | `da3_small` | 96/112 | 103.28 mm | 38.5 mm | 33.2% | 51.3% |

Flag and investigate any regression such as:
- Empty/failed mesh export or significant drop in `keyframes_aligned`.
- `F@30mm` or `F@50mm` dropping more than ~2–3 percentage points without an explicit tradeoff.
- `SfM→Mesh` median error, `Depth MAE`, or `double_wall_cells_pct` spiking.

### Step D: Visual Inspection (Required)
Open and visually inspect the rendered outputs directly (do not rely on numbers alone):
- `test-result/pipeline_eval/all_datasets_summary.png`
- Per-dataset `test-result/pipeline_eval/<dataset>/<model>/mesh_views.png`

Confirm there are no floating artifacts, double walls, missing major surfaces, inverted normals/heights, or severe warping. If diagnosing a regression, inspect:
- `keyframe_diagnostics.png` — RGB, raw disparity, and aligned metric depth maps (catches bad scale/shift, over-aggressive silhouette masking, or tilt distortion).
- `metrics_timeline.png` & `keyframe_metrics.csv` — per-keyframe scale drift, depth MAE spikes, and consistency rejection %.
- `raw_mesh.obj` vs `model.obj` — isolates TSDF integration issues from 4-stage post-processing issues.

---

## 6. Engineering Conventions & Pitfalls

- **Parameterize constants**: Add new tunable parameters to `MetricDepthAlignerConfig`, `KeyframeGatekeeperConfig`, `TsdfPostProcessConfig`, `BaConfig`, `IcpConfig`, or `SequentialIcpConfig` (preserving `static constexpr` or struct defaults for backward compatibility) rather than hardcoding magic numbers in algorithm loops.
- **Coordinate conventions**: ARCore poses arrive in OpenGL space (`+X` right, `+Y` up, `-Z` forward) and must be converted to CV space (`+X` right, `+Y` down, `+Z` forward) via `ArCoreTracker::ConvertGlPoseToCvPose` before alignment, pose-graph optimization, and TSDF integration.
- **ICP / GICP math & tuning pitfalls**:
  - **Left-SE(3) Jacobian sign**: For `ExpSe3([dv; dw]) * T_ij`, `p' ≈ p + dv - [p]_× dw`, so `J_3x6 = [I_3, -[p]_×]` where `-[p]_× = [[0, pz, -py], [-pz, 0, px], [py, -px, 0]]`. Inverting the sign diverges rotation.
  - **GICP bisector-normal scaling**: In `AccumulatePlaneToPlaneGicpSystem`, scale `Omega = lambda_min(C) * C.inverse()` with `lambda_min(C) = 2 - (1 - eps)(1 + n·m)` (not constant `2 * eps`) so normal stiffness stays `1.0` when `n != m` on curved surfaces; otherwise `H_s` eigenvalues collapse below `lambda_degenerate`.
  - **Monocular depth scale bias in ICP**: Do not lower `prior_translation_reg` / `prior_rotation_reg` globally to unstick ICP—frame-to-frame depth scale jitter shifts the rigid SE(3) minimum along Z. Keep 7-DOF `enable_relative_depth_scale` + `sift_reproj_weight` enabled to absorb scale bias and constrain lateral/yaw DOFs.
- **Extended depth ranges**: When configuring `max_depth > 2.5 m` (e.g., `piano`), ensure `MetricDepthAligner`, `TsdfVolumeManager`, and `PoseGraphOptimizer` all receive the updated bounds via `ReconstructionPipeline::SetMaxDepthMeters()` / `SetRoiBoundingBox()`, and never clamp against static `kMaxRecoveredDepthM` when instance `max_recovered_depth_m_` is set.
- **JNI & Kotlin sync**: When changing `VoxelQualityPreset`, `DepthModelType`, `BaConfig`, `SequentialIcpConfig`, or JNI signatures, keep `scan_config.h`, `jni_bridge.{h,cpp}`, `ScanConfig.kt`, and `NativeReconstructionEngine.kt` in sync and run `./gradlew testDebugUnitTest`.
- **Git hygiene**: Never commit files inside `build-host/`, `data/`, `test-result/`, `.venv/`, or `__pycache__/`. Put reusable host tools in `app/src/main/cpp/tools/` and benchmark/SfM scripts in `scripts/benchmark/`.

# PocketScan — Repository Guide for Coding Agents

PocketScan is an on-device Android 3D reconstruction app (Kotlin UI + Foreground `ReconstructionService` + C++20 native pipeline) combining ARCore VIO tracking, LiteRT monocular depth estimation, sparse-to-dense metric depth alignment, VLFeat RootSIFT + Ceres/GICP projective ICP, g2o pose-graph / bundle adjustment optimization, Open3D `ScalableTSDFVolume` volumetric fusion, and pluggable 3D-print / diorama mesh reconstruction.

---

## 1. Quick-Jump Navigation ("Where to Look")

| Task / Area | Primary Files |
| :--- | :--- |
| **Add / debug a depth model** | `app/src/main/cpp/src/depth_estimator.cpp`, `depth_backend_litert.cpp`, `tflite_flatbuffer_utils.cpp`, `scan_config.h`, `ScanConfig.kt`, [MODELS.md](MODELS.md) |
| **Tune keyframe selection / ARCore poses** | `app/src/main/cpp/src/arcore_tracker.cpp`, `include/arcore_tracker.h` (`KeyframeGatekeeperConfig`) |
| **Tune metric depth alignment / smoothing** | `app/src/main/cpp/src/metric_depth_aligner.cpp`, `sift_anchor_estimator.cpp` |
| **Tune / debug ICP, Ceres, or RootSIFT** | `projective_icp.cpp`, `icp_ceres_solver.cpp`, `icp_depth_system.cpp`, `icp_sift_alignment.cpp`, `icp_verification.cpp`, `loop_closure_icp_refiner.cpp`, `ac_ransac.cpp`, [docs/ICP_NOTES.md](docs/ICP_NOTES.md) |
| **Tune g2o Bundle Adjustment / Pose Graph** | `g2o_bundle_adjuster.{h,cpp}` (`BaConfig`), `pose_graph.{h,cpp}` |
| **Tune TSDF fusion or export-time MV refinement** | `tsdf_volume_manager.{h,cpp}`, `multiview_depth_refiner.{h,cpp}` (`ExportMultiViewRefinementConfig`), `third_party/open3d/src/open3d_mobile.cpp` |
| **Add / modify mesh export modes or smoothing** | `include/mesh_export/`, `src/mesh_export/` (`MeshReconstructorRegistry`, `standard_tsdf`, `tabletop_solid`, `solidified_shell`, `cutaway_solid`, `screened_poisson`) |
| **Wire a new setting / profile across C++ ↔ UI** | C++ config struct → `reconstruction_pipeline.{h,cpp}` → `jni_bridge.{h,cpp}` → `NativeReconstructionEngine.kt` → `ScanConfig.kt` → `ScanConfigRepository.kt` → `SettingsFragment.kt` / `ExportMeshOptionsSheet.kt` → `ParameterHints.kt` |
| **Modify Android lifecycle / background export** | `service/ReconstructionService.kt`, `service/ReconstructionState.kt`, `MainActivity.kt`, `ui/scanner/ArScanFragment.kt` |
| **Run tests, benchmarks, or SfM ground truth** | [TESTING.md](TESTING.md), `app/src/main/cpp/tools/pipeline_runner.cpp`, `scripts/benchmark/README.md` |

---

## 2. Architecture & Dataflow

On Android, `ReconstructionService` (a same-process foreground/bound `Service`) owns `NativeReconstructionEngine` and executes heavy lifecycle/export/reprocess operations on a dedicated single-thread `PocketScanEngineOps` executor so UI rendering stays smooth and exports survive Fragment/Activity lifecycle transitions.

The native pipeline (`ReconstructionPipeline`) runs across three threads connected by bounded lock-free SPSC ring buffers (`LockFreeRingBuffer`, capacity = 4, drop-oldest):

1. **GL / AR Thread (`OnDrawFrame`)**:
   - `ArCoreTracker` steps the ARCore C session, converts OpenGL poses (`+X` right, `+Y` up, `-Z` forward) to CV convention (`+X` right, `+Y` down, `+Z` forward) via `ConvertGlPoseToCvPose`, applies anchor relocalization on tracking resume, and runs the 3-stage keyframe gatekeeper (`KeyframeGatekeeperConfig`: tracking + feature count, angular/linear velocity + adaptive Laplacian sharpness blur gate, and SE(3) translation/rotation baseline).
   - Converts `YUV_420_888` → `RGB888` (`image_preprocess_neon`) and pushes a `KeyframePacket` into `capture_to_depth_queue_`.
2. **Depth Worker Thread (`depth_worker_`)**:
   - Letterboxes RGB (`ResizeRgbLetterboxFloatNeon`) with neutral ImageNet-mean padding (`[0.485, 0.456, 0.406]` for models with built-in ImageNet norm, `[0, 0, 0]` otherwise).
   - Runs inference via `DepthEstimator` + `DepthInferenceBackend` (`depth_backend_litert.cpp` LiteRT 2.x `CompiledModel` C API with GPU/CPU validation on Android; `depth_backend_tflite.cpp` + `tflite_host_stub.cpp` on host) to predict relative disparity (or multi-output pointmap/normals/mask/scale for `MoGe-2-LiteRT`) and unletterboxes to aspect-preserving target resolution.
   - When ARCore sparse points are sparse, `SiftAnchorEstimator` triangulates metric 3D SIFT anchors against recent aligned `PoseGraph` nodes / bootstrap frames.
   - Runs `MetricDepthAligner` (`MetricDepthAlignerConfig`): projects sparse ARCore 3D world points (+ optional raw depth & SIFT anchors), downweights disparity-edge anchors, solves 2-point RANSAC + 5-iteration standardized Huber IRLS for `(scale, shift)` with temporal regularization, applies regularized planar inverse-depth tilt `(tilt_u, tilt_v)`, masks silhouettes via 3×3 Sobel + 1-px ramp trim, and filters interior surfaces (`DepthRefinementMode`: 3D Surface Bend, 5×5 Joint Bilateral, or None).
   - Pushes `TsdfQueueItem` (carrying `MetricKeyframe` + pose-graph inputs) into `depth_to_tsdf_queue_`.
3. **TSDF & Optimization Worker Thread (`tsdf_worker_`)**:
   - Registers the keyframe in `PoseGraph`, runs `LoopClosureIcpRefiner::ProcessNewKeyframe` (sequential + loop-closure projective GICP / Ceres 2.2.0 + hybrid VLFeat RootSIFT + optional 3-pt Kabsch AC-RANSAC), runs sliding-window or covisibility local BA via `G2oBundleAdjuster` (`BaConfig`), and feeds updated pose/affine state back to `MetricDepthAligner::UpdateReferenceKeyframePose`.
   - Integrates into `TsdfVolumeManager` (`ScalableTSDFVolume`) after depth-range clipping, optional ROI clipping, and slope-aware multi-view geometric consistency filtering against the spatial reference bank.
   - Periodically extracts a decimated live preview mesh (`PreviewMeshSnapshot`) for the AR overlay.
4. **Final Export / Reprocess (`ExtractAndExportMesh` / `ReprocessExportMesh`)**:
   - Flushes queues, runs export-time global g2o BA + projective ICP loop closures (`G2oBundleAdjuster`), optionally runs bidirectional all-view multi-view depth refinement (`RefineKeyframesMultiView` in `multiview_depth_refiner.cpp`), and re-integrates cached keyframes (`max_cached_keyframes_for_reintegration`, default 240, profile-configurable up to 500) when pose/scale corrections or MV refinement warrant it.
   - Extracts raw geometry (Marching Cubes or Surface Nets) and dispatches through `MeshReconstructorRegistry` (`mesh_export/`):
     - `kStandardTsdf`: open-surface topology cleanup, island removal, smoothing (`Taubin`, `Bi-Laplacian`, or `SD Normal Filter`), and quadric decimation.
     - `kTabletopSolid`: 5-stage 3D-print solid pipeline (tabletop RANSAC removal, visibility-envelope Screened Poisson, flat base cut & cap, manifold-safe decimation).
     - `kSolidifiedShell`: narrow-band UDF morphological close + thickened closed shell for partial scans.
     - `kCutawaySolid`: camera-flooded occupancy closed to the padded scan/ROI box for diorama cutaways.
   - Exports `.glb` + `.obj` via `mesh_export/mesh_io.cpp`.

---

## 3. Repository Layout

### Native C++20 (`app/src/main/cpp/`)
- **Core Pipeline, Capture & JNI** (`include/` & `src/`):
  - `reconstruction_pipeline.{h,cpp}` — 3-thread orchestrator, preview mesh clustering, config forwarding, export/reprocess coordination.
  - `arcore_tracker.{h,cpp}` — ARCore C API capture, GL→CV pose conversion, relocalization, `KeyframeGatekeeperConfig`.
  - `image_preprocess_neon.{h,cpp}` — YUV420→RGB888, bilinear resize, letterbox + normalization.
  - `keyframe_packet.h`, `lock_free_ring_buffer.h`, `se3_math.{h,cpp}`, `scan_config.h`, `pocketscan_log.h` — Shared data types, lock-free SPSC ring buffer, SE(3) Lie algebra, presets/ROI/heatmap helpers.
  - `jni_bridge.{h,cpp}` — JNI bindings to `NativeReconstructionEngine.kt`.
- **Depth Inference & Metric Alignment**:
  - `depth_estimator.{h,cpp}`, `depth_inference_backend.h` — Model metadata, built-in ImageNet norm detection, direct-depth (`1/z`) inversion, `MoGe-2` multi-output decoding.
  - `depth_backend_litert.cpp` (Android LiteRT 2.x `CompiledModel` GPU/CPU) and `depth_backend_tflite.cpp`, `tflite_host_stub.{h,cpp}`, `tflite_flatbuffer_utils.{h,cpp}` (host stub & FlatBuffer inspection).
  - `metric_depth_aligner.{h,cpp}` — Sparse/raw-depth/SIFT correspondence builder, RANSAC + Huber IRLS, planar tilt, Sobel masking, Surface Bend / bilateral filtering (`MetricDepthAlignerConfig`).
  - `sift_features.{h,cpp}`, `sift_anchor_estimator.{h,cpp}` — VLFeat RootSIFT extraction/matching and 2-view VIO triangulation / landmark anchor fallback (`SiftAnchorConfig`).
- **Pose Graph, Bundle Adjustment & Modular Projective ICP**:
  - `pose_graph.{h,cpp}` — Thread-safe `PoseGraph` container (`PoseGraphNode`, `PoseGraphEdge`, covisibility scoring).
  - `g2o_bundle_adjuster.{h,cpp}` — g2o Levenberg-Marquardt sliding-window, covisibility local, and global joint pose + affine inverse-depth BA (`BaConfig`).
  - `loop_closure_icp_refiner.{h,cpp}` — Sequential odometry & 360° loop-closure ICP orchestration + `IcpEdgeLogEntry` diagnostics (`SequentialIcpConfig`).
  - `projective_icp.{h,cpp}`, `icp_types.h`, `icp_surface_cloud.cpp`, `icp_depth_system.{h,cpp}`, `icp_sift_alignment.{h,cpp}`, `icp_ceres_solver.{h,cpp}`, `icp_verification.{h,cpp}`, `ac_ransac.{h,cpp}` — Modular ICP stack: organized surface clouds, Plane-to-Plane GICP / Point-to-Plane normal equations, 7-DOF relative depth scale, Ceres Solver 2.2.0 (Cauchy/Huber) & GN backends, hybrid 2D RootSIFT reprojection, 3-pt Kabsch AC-RANSAC NFA warm-start, and same-gate/DOF verification (`IcpConfig`).
- **Multi-View Refinement, TSDF & Modular Mesh Export**:
  - `multiview_depth_refiner.{h,cpp}` — Export-time bidirectional all-view geometric consistency filtering & consensus depth fusion (`ExportMultiViewRefinementConfig`).
  - `tsdf_volume_manager.{h,cpp}` — Online multi-view consistency filter, ROI/depth clipping, `ScalableTSDFVolume` management, memory budgeting, extraction dispatch.
  - `mesh_reconstruction.h`, `include/mesh_export/` & `src/mesh_export/` — `mesh_reconstructor.h`, `mesh_reconstructor_registry.cpp`, `standard_tsdf_reconstructor.{h,cpp}`, `tabletop_solid_reconstructor.{h,cpp}`, `solidified_shell_reconstructor.{h,cpp}`, `cutaway_solid_reconstructor.{h,cpp}`, `screened_poisson.{h,cpp}`, `mesh_topology.{h,cpp}`, `volumetric_utils.{h,cpp}`, `mesh_io.{h,cpp}`.
- **Third-Party, Tools & Tests**:
  - `third_party/open3d/` — Mobile Open3D `ScalableTSDFVolume`, Marching Cubes & Surface Nets (`open3d_mobile.cpp`).
  - `third_party/poisson_recon/` & `third_party/poisson_shim/` — Vendored Kazhdan Screened Poisson (`pocketscan_poisson_recon` static lib).
  - `third_party/arcore/`, `third_party/litert_c_api/` — ARCore C API & LiteRT 2.x headers.
  - `tools/pipeline_runner.cpp` — Unified parameterized host CLI runner (`pocketscan_pipeline_runner`).
  - `tests/` — GoogleTest native test suite (**144 tests** across 9 test executables; see [TESTING.md](TESTING.md)).

### Android App (`app/src/main/java/app/kiddos/pocketscan/`)
- `MainActivity.kt` — Single-activity host coordinating Scanner, Settings, and Viewer fragments.
- `service/` — `ReconstructionService.kt` (foreground/bound service owning `NativeReconstructionEngine` on `PocketScanEngineOps` executor), `ReconstructionState.kt` (`EngineLifecycleState`, `ReconstructionJobState`).
- `engine/` — `NativeReconstructionEngine.kt` (JNI wrapper), `ScanConfig.kt` (`ScanProfile` [`SMALL_SCENE`, `SINGLE_ROOM`, `MULTI_ROOM`], `VoxelQualityPreset` [`HIGH_DETAIL`, `BALANCED`, `FAST`, `LARGE_SCALE`], `DepthModelType`, `BaSettings`, `SequentialIcpSettings`, `ExportMultiViewRefinementSettings`, `MeshExportOptions`), `ScanConfigRepository.kt` (`SharedPreferences` persistence + `StateFlow`).
- `ui/`:
  - `scanner/` — `ArScanFragment.kt`, `ScanOverlayRenderer.kt`, `ParameterHints.kt`.
  - `settings/` — `SettingsFragment.kt` (tabbed settings: Profiles, Scanner, BA, ICP, Multi-View, Mesh Export).
  - `viewer/` — `ModelViewerFragment.kt`, `GlbGeometryExtractor.kt` (post-scan 3D GLB viewer with shading/grid/turntable/reprocess).
  - `common/` — `ExportMeshOptionsSheet.kt` (export/reprocess mode & options bottom sheet).
- `provider/ModelFileProvider.kt` — FileProvider for sharing exported `.glb`/`.obj` meshes.
- `app/src/test/` & `app/src/androidTest/` — JVM unit tests (`NativeReconstructionEngineTest`, `ScanConfigRepositoryTest`, `MeshExportOptionsTest`, `ReconstructionStateTest`, `GlbGeometryExtractorTest`, `ModelShareTest`) and Android instrumented tests.

### Scripts, Docs & Agent Resources
- `scripts/setup_native_deps.sh` — Downloads/exports missing `.tflite` models into `app/src/main/assets/models/` (gitignored).
- `scripts/export_{distill_any_depth,depth_pro_2,da3}.py`, `scripts/quantize_depth_models.py` — Hugging Face → LiteRT exporters & GPU-friendly FP32/INT8 conversion (see [MODELS.md](MODELS.md)).
- `scripts/benchmark/` — Host benchmark, evaluation, and visualization suite (see [scripts/benchmark/README.md](scripts/benchmark/README.md)):
  - `prepare_table_scene_test_depth.py` — Precomputes real LiteRT disparities into `build-host/test_depth_cache/table_scene/` for `pocketscan_table_scene_integration_tests`.
  - `run_all_datasets.py` — End-to-end orchestrator across `phone`, `piano`, `table2`, `office`, `office2`, `office3`.
  - `run_tflite_batch.py`, `eval_dataset_result.py`, `analyze_icp_terms.py`, `visualize_room_3d.py`.
  - `download_eth3d.py`, `prepare_eth3d_{mvs,slam}.py`, `run_eth3d{_slam,}_benchmark.py`, `eval_eth3d_result.py`, `download_scannetpp.py` — External benchmark pipelines (ETH3D MVS/SLAM, ScanNet++).
  - `sfm/run_{phone,piano,table2,table_scene,office,office2,office3}_sfm.py` — `pycolmap` SfM ground-truth generators.
- **Docs**: [TESTING.md](TESTING.md), [MODELS.md](MODELS.md), [UI_PARAMETERS.md](UI_PARAMETERS.md), [docs/README.md](docs/README.md), [docs/ICP_NOTES.md](docs/ICP_NOTES.md), and reference library notes in `docs/{g2o,colmap,opensfm,alicevision,orb_slam3,openmvg,openmvs,open3d,nerfstudio}.md`.
- **Agent Resources**: `.agents/sim.md` (Self-Improvement Memory log), `.agents/skills/survey-depth-models/SKILL.md`.
- **Local / Gitignored**: `app/src/main/assets/models/`, `data/`, `build-host/`, `build-tests/`, `test-result/`, `.venv/`.

---

## 4. Supported Depth Models (`DepthModelType`)

See [MODELS.md](MODELS.md) for exact tensor shapes, GPU-hostile op checks, and export commands.

| Model | Asset Path | Input | Notes |
| :--- | :--- | :---: | :--- |
| `DEPTH_ANYTHING_V2_SMALL` | `models/depth_anything_v2_small_fp16.tflite` | 518×518 | App default; highest detail DA2, built-in ImageNet norm |
| `DISTILL_ANY_DEPTH_SMALL` | `models/distill_any_depth_small_fp16.tflite` | 518×518 | NHWC FP32 with baked-in ImageNet norm & GPU-friendly eager attention |
| `MOGE_2_VITS` | `models/moge_2_vits_normal.tflite` | 448×448 | Multi-output: 3D points + normals + mask + scale (`IsMogeMultiOutput()`) |
| `DEPTH_PRO_2_SMALL` | `models/depth_pro_2_small_512.tflite` | 512×512 | DINOv3 ViT-S/16 + DPT; built-in ImageNet norm (`apple-amlr` non-commercial) |
| `DEPTH_ANYTHING_3_SMALL` | `models/da3_small_504.tflite` | 504×504 | Direct-depth (`1/z` auto-inverted by `DepthEstimator`), built-in ImageNet norm (Apache 2.0) |
| `ARCORE_HARDWARE_DEPTH` | `arcore_hardware_depth` | hardware | Uses ARCore dense depth when supported, else falls back |

---

## 5. Build & Test Commands

### Host C++ Build & Unit Tests (Required on every C++ change)
See [TESTING.md](TESTING.md) for the full test matrix and `test-result/` reproduction guide.
```bash
uv run python scripts/benchmark/prepare_table_scene_test_depth.py
cmake -S app/src/main/cpp -B build-host
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```
Builds all 9 GoogleTest binaries (**144 tests**) **and** `build-host/pocketscan_pipeline_runner` (`POCKETSCAN_BUILD_TOOLS=ON`), fetching `eigen3`, `abseil-cpp`, `g2o`, `ceres-solver` 2.2.0, `vlfeat_sift`, `stb`, and `googletest` via `FetchContent` and using vendored `third_party/open3d/` and `third_party/poisson_recon/`.

### Python Benchmark Environment
```bash
uv sync
```

### Android Build & JVM Tests (Required when modifying Kotlin, JNI, Gradle, or Android resources)
```bash
./gradlew testDebugUnitTest assembleDebug
```

---

## 6. Mandatory Benchmark & Quality Verification Gate (Large Changes)

Whenever you make a **large or algorithmically significant change** to the reconstruction pipeline—including changes to:
- `arcore_tracker.*` (keyframe gatekeeper, sharpness, relocalization)
- `image_preprocess_neon.*`, `depth_estimator.*`, or `depth_backend_*.*` (letterboxing, normalization, model output decoding)
- `metric_depth_aligner.*` or `sift_anchor_estimator.*` (scale/shift IRLS, planar tilt, Sobel masking, Surface Bend / bilateral filter, SIFT anchors)
- `pose_graph.*`, `g2o_bundle_adjuster.*`, `loop_closure_icp_refiner.*`, `projective_icp.*`, `icp_*.*`, or `ac_ransac.*` (g2o BA, Ceres/GICP, RootSIFT, loop closure, re-integration)
- `multiview_depth_refiner.*`, `tsdf_volume_manager.*`, `mesh_export/*`, or `open3d_mobile.cpp` (multi-view consistency/fusion, free-space carving, voxel/truncation, mesh extraction/post-processing)
- `reconstruction_pipeline.*` (threading, queue capacities, depth/ROI wiring)

you **MUST** run the end-to-end host benchmark and visually inspect the reconstructed meshes before concluding:

### Step A: Rebuild Host Tools & Run Unit Tests
```bash
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### Step B: Run the Multi-Dataset Benchmark
- If you modified `arcore_tracker.*`, `image_preprocess_neon.*`, or `depth_estimator.*` preprocessing, pass `--force-dump` so keyframe inputs and cached TFLite disparities in `build-host/pipeline_cache/` are regenerated:
  ```bash
  uv run python scripts/benchmark/run_all_datasets.py --force-dump
  ```
- Otherwise (changes only to alignment, pose graph, ICP, MV refinement, TSDF, or mesh export), reuse cached TFLite disparities:
  ```bash
  uv run python scripts/benchmark/run_all_datasets.py
  ```
- For targeted iteration on a single dataset/model before the full run:
  ```bash
  uv run python scripts/benchmark/run_all_datasets.py --datasets piano --models da2_518
  ```
  `pocketscan_pipeline_runner` also exposes CLI flags for ablation without recompiling (`--voxel`, `--trunc`, `--max-depth`, `--roi-clipping`, `--roi`, `--enable-tilt`, `--tilt-lambda`, `--silhouette-grad`, `--max-rel-diff`, `--ba-enabled`, `--icp-gicp`, `--icp-rel-scale`, `--icp-sift-weight`, `--sift-ransac`, `--icp-prior-reg`, `--icp-degen-weight`, `--min-trans-delta`, `--min-rot-deg`, etc.), plus `--mode eval_icp` for pairwise ICP A/B evaluation across unperturbed and perturbed poses.

### Benchmark Datasets
- `phone` (1080×1920, voxel 4 mm / trunc 16 mm): close-range desk keyboard/mouse scan; tests fine detail and low-noise alignment.
- `piano` (1080×1920, voxel 6 mm / trunc 30 mm): ~3 m glossy black grand piano walkaround; stresses extended depth range (> 2.5 m), specular surfaces, slanted lid consistency, and 113-keyframe BA.
- `table2` (1080×1920, voxel 4 mm / trunc 16 mm): cluttered desk with monitor, keyboard, speaker, and walls; tests vertical surfaces and clutter.
- `office`, `office2`, `office3` (1080×1920, voxel 6 mm / trunc 30 mm): larger room/office trajectories stressing longer range, loop drift, and multi-view fusion.
- `table_scene` (739×458, voxel 4 mm / trunc 16 mm): multi-object tabletop loop covered by `pocketscan_table_scene_integration_tests` (`TableSceneIntegrationTest`).

### Step C: Verify Quantitative Quality Against Baseline
Check `test-result/pipeline_eval/<dataset>/<model>/summary.json` and the summary table in `test-result/pipeline_eval/all_datasets_summary.png`.

Reference baseline (`da2_518`, `moge_2_vits`, `depth_pro_2_s`, `da3_small`):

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
- `raw_mesh.obj` vs `model.obj` — isolates TSDF integration issues from mesh export/post-processing issues.

---

## 7. Engineering Conventions & Pitfalls

- **Parameterize constants**: Add new tunable parameters to `MetricDepthAlignerConfig`, `KeyframeGatekeeperConfig`, `SiftAnchorConfig`, `BaConfig`, `IcpConfig`, `SequentialIcpConfig`, `ExportMultiViewRefinementConfig`, `MeshExportOptions`, or `MeshSmoothingOptions` (preserving `static constexpr` or struct defaults for backward compatibility) rather than hardcoding magic numbers in algorithm loops.
- **Associative containers & FP flags**: Prefer Abseil `absl::flat_hash_map` / `absl::flat_hash_set` over `std::unordered_map` / `std::unordered_set` in hot native code. Global C++ flags include `-ffast-math -fno-finite-math-only`, while `ceres` and `pocketscan_poisson_recon` intentionally override with `-fno-fast-math` for numerical stability.
- **Coordinate conventions**: ARCore poses arrive in OpenGL space (`+X` right, `+Y` up, `-Z` forward) and must be converted to CV space (`+X` right, `+Y` down, `+Z` forward) via `ArCoreTracker::ConvertGlPoseToCvPose` before alignment, pose-graph optimization, and TSDF integration.
- **ICP / GICP math & tuning pitfalls**:
  - **Left-SE(3) Jacobian sign**: For `ExpSe3([dv; dw]) * T_ij`, `p' ≈ p + dv - [p]_× dw`, so `J_3x6 = [I_3, -[p]_×]` where `-[p]_× = [[0, pz, -py], [-pz, 0, px], [py, -px, 0]]`. Inverting the sign diverges rotation.
  - **GICP bisector-normal scaling**: In `icp_depth_system.cpp` (`AccumulatePlaneToPlaneGicpSystem`), scale `Omega = lambda_min(C) * C.inverse()` with `lambda_min(C) = 2 - (1 - eps)(1 + n·m)` (not constant `2 * eps`) so normal stiffness stays `1.0` when `n != m` on curved surfaces; otherwise `H_s` eigenvalues collapse below `lambda_degenerate`.
  - **Monocular depth scale bias in ICP**: Do not lower `prior_translation_reg` / `prior_rotation_reg` globally to unstick ICP—frame-to-frame depth scale jitter shifts the rigid SE(3) minimum along Z. Keep 7-DOF `enable_relative_depth_scale` + `sift_reproj_weight` enabled to absorb scale bias and constrain lateral/yaw DOFs.
- **Extended depth ranges**: Depth ceiling is up to `10.0 m`. When configuring `max_depth > 2.5 m` (e.g., `piano` or `MULTI_ROOM`), ensure `MetricDepthAligner`, `TsdfVolumeManager`, and `PoseGraph` all receive the updated bounds via `ReconstructionPipeline::SetMaxDepthMeters()` / `SetRoiBoundingBox()`, and never clamp against static `kMaxRecoveredDepthM` when instance `max_recovered_depth_m_` is set.
- **JNI, Kotlin & Persistence sync**: When changing `VoxelQualityPreset`, `DepthModelType`, `ScanProfile`, `BaConfig`, `SequentialIcpConfig`, `ExportMultiViewRefinementConfig`, `MeshExportOptions`, or JNI signatures, keep `scan_config.h`, `jni_bridge.{h,cpp}`, `ScanConfig.kt`, `ScanConfigRepository.kt`, `NativeReconstructionEngine.kt`, `SettingsFragment.kt`, and `ExportMeshOptionsSheet.kt` in sync and run `./gradlew testDebugUnitTest`.
- **Git hygiene**: Never commit files inside `build-host/`, `build-tests/`, `data/`, `test-result/`, `.venv/`, or `__pycache__/`. Put reusable host tools in `app/src/main/cpp/tools/` and benchmark/SfM scripts in `scripts/benchmark/`.

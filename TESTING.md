# PocketScan Testing Guide

This document describes how to run all native C++, Python benchmark, and Android test suites in PocketScan, and how every artifact under `test-result/` is reproduced.

---

## 1. Prerequisites

1. **Host C++20 Toolchain & CMake**: CMake >= 3.22, Clang/GCC with C++20 support, OpenMP (optional, recommended).
2. **Python Environment** (for LiteRT depth cache generation and multi-dataset benchmarks):
   ```bash
   uv sync
   ```
   (Installs `ai-edge-litert`, `numpy`, `Pillow`, `matplotlib`, etc. into `.venv/`.)
3. **Local Assets (gitignored)**:
   - Depth models in `app/src/main/assets/models/`:
     `depth_anything_v2_small_fp16.tflite`, `distill_any_depth_small_fp16.tflite`, `moge_2_vits_normal.tflite`, `depth_pro_2_small_512.tflite`, `da3_small_504.tflite`.
   - Datasets in `data/`: `phone`, `piano`, `table2`, `table_scene`, `office`, `office2`, `office3`.
4. **Android SDK & NDK**: Required for Gradle JVM unit tests, APK builds, and on-device instrumented tests (`./gradlew`).

---

## 2. Host C++ Unit & Integration Tests (`ctest`)

### Step 1: Precompute Real LiteRT Depth Cache for `table_scene`
`TableSceneIntegrationTest` uses real LiteRT disparities precomputed in Python (`build-host/test_depth_cache/table_scene/`):
```bash
uv run python scripts/benchmark/prepare_table_scene_test_depth.py
```
- Idempotent: already-cached frames are skipped automatically; pass `--force` to regenerate.
- If the cache is absent, `TableSceneIntegrationTest.*` skips gracefully via `GTEST_SKIP()`.

### Step 2: Configure, Build, and Run All 113 Tests
```bash
cmake -S app/src/main/cpp -B build-host
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```

### CTest Targets (9 Executables, 113 Tests)

| CMake Target | Test Source(s) | Scope |
| :--- | :--- | :--- |
| `pocketscan_capture_preprocess_tests` | `intrinsics_test.cpp`, `lock_free_ring_buffer_test.cpp`, `image_preprocess_test.cpp`, `arcore_tracker_test.cpp`, `capture_preprocess_integration_test.cpp` | Intrinsics, SPSC ring buffer, YUV/RGB preprocessing, ARCore gatekeeper, `table_scene` capture |
| `pocketscan_depth_alignment_tests` | `depth_estimator_test.cpp`, `metric_depth_aligner_test.cpp`, `depth_alignment_integration_test.cpp` | Depth model metadata, RANSAC/IRLS alignment, planar tilt, Sobel masking, bilateral filter |
| `pocketscan_depth_benchmark_tests` | `depth_estimator_benchmark_test.cpp` | Depth inference/preprocessing latency benchmarks & report generation |
| `pocketscan_tsdf_pose_graph_tests` | `tsdf_volume_manager_test.cpp`, `pose_graph_optimizer_test.cpp`, `tsdf_pose_graph_integration_test.cpp` | TSDF integration, multi-view consistency, g2o BA, GICP, loop closure |
| `pocketscan_mesh_post_processing_tests` | `mesh_post_processing_test.cpp`, `mesh_reconstruction_test.cpp` | Topology cleanup, island removal, Taubin/BiLaplacian/SD smoothing, plane-cut cap, Poisson |
| `pocketscan_pipeline_jni_tests` | `reconstruction_pipeline_jni_test.cpp` | Multi-threaded `ReconstructionPipeline`, mock JNI bridge, end-to-end export |
| `pocketscan_scan_config_engine_tests` | `scan_config_engine_test.cpp` | `ScanConfig` presets, ROI wireframe/heatmap overlays, live model reconfiguration |
| `pocketscan_quality_tests` | `reconstruction_quality_test.cpp` | Regression tests for letterboxing, carving, degeneracy-aware ICP, sharpness gate, tilt |
| `pocketscan_table_scene_integration_tests` | `table_scene_integration_test.cpp` | Full-loop BA & SfM accuracy, GICP+RootSIFT perturbation recovery, zero-ARCore SIFT, multi-model LiteRT consistency, mesh reconstruction modes |

### Running Filtered Tests
```bash
# Run a single suite via CTest regex
ctest --test-dir build-host -R TableSceneIntegrationTest --output-on-failure

# Run a specific GoogleTest binary directly
./build-host/pocketscan_table_scene_integration_tests --gtest_filter="TableSceneIntegrationTest.FullLoop*"
```

---

## 3. End-to-End Multi-Dataset Benchmark & Evaluation

Runs `pocketscan_pipeline_runner`, Python `ai_edge_litert` inference (`run_tflite_batch.py`), and quantitative SfM evaluation + multi-view renders (`eval_dataset_result.py`) across `phone`, `piano`, `table2`, `office`, `office2`, and `office3` for `da2_518`, `moge_2_vits`, `depth_pro_2_s`, and `da3_small`:

```bash
uv run python scripts/benchmark/run_all_datasets.py
```

Common options:
```bash
# Regenerate keyframe dumps and cached TFLite disparities (after preprocessing/tracker changes)
uv run python scripts/benchmark/run_all_datasets.py --force-dump

# Target a subset of datasets or models
uv run python scripts/benchmark/run_all_datasets.py --datasets piano table_scene --models da2_518
```

- `build-host/pocketscan_pipeline_runner` also supports `--mode eval_icp` and CLI ablation flags (`--voxel`, `--trunc`, `--max-depth`, `--roi-clipping`, `--enable-tilt`, `--ba-enabled`, `--icp-gicp`, `--icp-rel-scale`, `--icp-sift-weight`, `--sift-ransac`, etc.).
- Optional COLMAP SfM ground-truth regeneration: `scripts/benchmark/sfm/run_{phone,piano,table2,table_scene,office,office2,office3}_sfm.py`.

---

## 4. Android JVM Unit Tests & Instrumented Tests

```bash
# Local JVM unit tests (NativeReconstructionEngineTest, MeshExportOptionsTest, GlbGeometryExtractorTest, ModelShareTest, ExampleUnitTest)
./gradlew testDebugUnitTest

# Build debug APK (compiles native arm64-v8a & x86_64 libraries)
./gradlew assembleDebug

# On-device / emulator instrumented tests (PocketScanInstrumentedTest, ExampleInstrumentedTest)
./gradlew connectedDebugAndroidTest
```

---

## 5. Reproducible `test-result/` Directory Layout

Every directory under `test-result/` is gitignored and generated by the test/benchmark commands above:

| Directory | Generated By | Contents |
| :--- | :--- | :--- |
| `test-result/depth-estimation/` | `ctest` (`pocketscan_depth_alignment_tests`, `pocketscan_depth_benchmark_tests`) | `depth_estimation_benchmarks.md`, `benchmarks_log.tsv`, disparity comparison PNGs |
| `test-result/output/` | `ctest` (`pocketscan_mesh_post_processing_tests`, `pocketscan_pipeline_jni_tests`) | `table_scene.glb`, `table_scene.obj` |
| `test-result/table_scene_integration/` | `prepare_table_scene_test_depth.py` + `ctest` (`pocketscan_table_scene_integration_tests`) | `loop/loop_mesh.{glb,obj}`, `zero_arcore_sift/sift_mesh.{glb,obj}`, `mesh_modes/*.{glb,obj}` |
| `test-result/pipeline_eval/` | `uv run python scripts/benchmark/run_all_datasets.py` | `all_datasets_summary.png` + `<dataset>/<model>/` (`summary.json`, `mesh_views.png`, `keyframe_diagnostics.png`, `metrics_timeline.png`, `model.{glb,obj}`) |
| `test-result/<dataset>/sfm/` | Optional: `scripts/benchmark/sfm/run_<dataset>_sfm.py` | COLMAP SfM visualization artifacts |

### Full Clean-Slate Reproduction Recipe
```bash
rm -rf test-result/*
uv run python scripts/benchmark/prepare_table_scene_test_depth.py
cmake -S app/src/main/cpp -B build-host && cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
uv run python scripts/benchmark/run_all_datasets.py
./gradlew testDebugUnitTest
```

---

## 6. Build & Cache Directories (`build-host/` and `build-tests/`)

Both `build-host/` and `build-tests/` are gitignored local CMake build trees.

### `build-host/` (Canonical Host Build & Cache Directory)

`build-host/` is the primary host CMake build directory used by CTest, `pocketscan_pipeline_runner`, and the Python benchmark/SfM scripts:

| Path inside `build-host/` | Generated By | Contents |
| :--- | :--- | :--- |
| `pocketscan_*_tests`, `pocketscan_pipeline_runner`, `libOpen3D.a`, `libpocketscan_mesh_recon.a`, `libvlfeat_sift.a`, `g2o/`, `_deps/` | `cmake -S app/src/main/cpp -B build-host && cmake --build build-host -j` | Native test binaries, `pocketscan_pipeline_runner` (`POCKETSCAN_BUILD_TESTS=ON`, `POCKETSCAN_BUILD_TOOLS=ON` by default on non-Android hosts), static libraries, and FetchContent dependencies (`eigen3`, `stb`, `googletest`) |
| `test_depth_cache/table_scene/` | `uv run python scripts/benchmark/prepare_table_scene_test_depth.py` | Precomputed LiteRT float32 disparity `.bin` files + `manifest.txt` for `pocketscan_table_scene_integration_tests` |
| `pipeline_cache/<dataset>_<model>/` | `uv run python scripts/benchmark/run_all_datasets.py` (or `--force-dump`) | Keyframe input tensors (`kf_*_in.bin`), `manifest.txt` (from `pocketscan_pipeline_runner --mode dump`), and LiteRT disparity outputs (`kf_*_out.bin`, from `scripts/benchmark/run_tflite_batch.py`) |
| `<dataset>_sfm/` *(optional)* | `uv run python scripts/benchmark/sfm/run_<dataset>_sfm.py` | COLMAP workspace (`sparse/0`, database, intermediate SfM files) used to generate `data/<dataset>/` ground truth |
| `quantized_models/` *(optional)* | `uv run python scripts/quantize_depth_models.py` | Quantized `.tflite` depth model outputs |

**Clean-slate creation of `build-host/`:**
```bash
rm -rf build-host
cmake -S app/src/main/cpp -B build-host
cmake --build build-host -j
uv run python scripts/benchmark/prepare_table_scene_test_depth.py
ctest --test-dir build-host --output-on-failure
uv run python scripts/benchmark/run_all_datasets.py --force-dump
```

### `build-tests/` (Optional / Legacy Tests-Only Build Directory)

`build-tests/` is an optional, tests-only CMake build tree (without `pocketscan_pipeline_runner` or benchmark/SfM caches), kept in `.gitignore` for workflows that only build and run the GoogleTest suite:

```bash
cmake -S app/src/main/cpp -B build-tests -DPOCKETSCAN_BUILD_TESTS=ON -DPOCKETSCAN_BUILD_TOOLS=OFF
cmake --build build-tests -j
uv run python scripts/benchmark/prepare_table_scene_test_depth.py --cache-dir build-tests/test_depth_cache/table_scene
ctest --test-dir build-tests --output-on-failure
```

- `GetTableSceneDepthCacheDir()` in `app/src/main/cpp/tests/test_helpers.cpp` checks `POCKETSCAN_TEST_DEPTH_CACHE_DIR` (`<cmake_binary_dir>/test_depth_cache/table_scene`) first and falls back to `build-host/test_depth_cache/table_scene` if already generated.
- Note that `scripts/benchmark/run_all_datasets.py` defaults to `--build-dir build-host` (which builds `pocketscan_pipeline_runner`).

---

## 7. Reproducing COLMAP SfM Ground Truth (`scripts/benchmark/sfm/run_*_sfm.py`)

The scripts in `scripts/benchmark/sfm/` run COLMAP via `pycolmap` (no system `colmap` CLI required) to generate the dataset ground-truth files consumed by `pocketscan_pipeline_runner`, `table_scene_integration_test.cpp`, and `eval_dataset_result.py`.

### Prerequisites
- Python environment via `uv sync` (`pycolmap`, `opencv-python`, `scipy`, `numpy`, `matplotlib`).
- `ffprobe` on `PATH` (for the video-based datasets: `phone`, `piano`, `table2`, `office`, `office2`, `office3`).
- Source input files under `data/<dataset>/`.

### Scripts, Inputs, and Outputs

| Script | Dataset Input | COLMAP Workspace | Generated Ground Truth (`data/<dataset>/`) | Diagnostic Visualizations |
| :--- | :--- | :--- | :--- | :--- |
| `scripts/benchmark/sfm/run_phone_sfm.py` | `data/phone/table.mp4` + `data/phone/rgb/frame_*.png` | `build-host/phone_sfm/` | `rgb.txt`, `calibration.txt`, `poses.txt`, `roi_box.txt`, `sfm_points_metric.npy`, `sparse_points/` | `test-result/phone_table/sfm/` |
| `scripts/benchmark/sfm/run_piano_sfm.py` | `data/piano/piano.mp4` | `build-host/piano_sfm/` | `rgb/`, `rgb.txt`, `calibration.txt`, `poses.txt`, `roi_box.txt`, `sfm_points_metric.npy`, `sparse_points/` | `test-result/piano/sfm/` |
| `scripts/benchmark/sfm/run_table2_sfm.py` | `data/table2/table2.mp4` | `build-host/table2_sfm/` | `rgb/`, `rgb.txt`, `calibration.txt`, `poses.txt`, `roi_box.txt`, `sfm_points_metric.npy`, `sparse_points/` | `test-result/table2/sfm/` |
| `scripts/benchmark/sfm/run_table_scene_sfm.py` | `data/table_scene/rgb.txt`, `calibration.txt`, `rgb/` | `build-host/table_scene_sfm/` | `poses.txt`, `roi_box.txt`, `sfm_points_metric.npy`, `sparse_points/` | `test-result/table_scene/sfm/` |
| `scripts/benchmark/sfm/run_office_sfm.py` | `data/office/office.mp4` | `build-host/office_sfm/` | `rgb/`, `rgb.txt`, `calibration.txt`, `poses.txt`, `roi_box.txt`, `sfm_points_metric.npy`, `sparse_points/` | `test-result/office/sfm/` |
| `scripts/benchmark/sfm/run_office2_sfm.py` | `data/office2/office2.mp4` | `build-host/office2_sfm/` | `rgb/`, `rgb.txt`, `calibration.txt`, `poses.txt`, `roi_box.txt`, `sfm_points_metric.npy`, `sparse_points/` | `test-result/office2/sfm/` |
| `scripts/benchmark/sfm/run_office3_sfm.py` | `data/office3/office3.mp4` | `build-host/office3_sfm/` | `rgb/`, `rgb.txt`, `calibration.txt`, `poses.txt`, `roi_box.txt`, `sfm_points_metric.npy`, `sparse_points/` | `test-result/office3/sfm/` |

### Running
Run any script from the repository root:
```bash
uv run python scripts/benchmark/sfm/run_phone_sfm.py
uv run python scripts/benchmark/sfm/run_piano_sfm.py
uv run python scripts/benchmark/sfm/run_table2_sfm.py
uv run python scripts/benchmark/sfm/run_table_scene_sfm.py
uv run python scripts/benchmark/sfm/run_office_sfm.py
uv run python scripts/benchmark/sfm/run_office2_sfm.py
uv run python scripts/benchmark/sfm/run_office3_sfm.py
```

- **Caching / reuse**: Each script checks whether `build-host/<dataset>_sfm/sparse/0/images.bin` already exists. If present, it reuses that COLMAP reconstruction instead of re-running feature extraction, matching, and mapping.
- **Force fresh SfM**: Remove the dataset's workspace first (e.g., `rm -rf build-host/table_scene_sfm`) before re-running the script.
- **Depth models**: For reproducing `.tflite` models (including `fp16_model_backup/`), see [MODELS.md](MODELS.md).



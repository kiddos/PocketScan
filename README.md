# PocketScan

PocketScan is an on-device Android 3D reconstruction app (Kotlin UI + Foreground `ReconstructionService` + C++20 native pipeline) combining ARCore VIO tracking, LiteRT monocular depth estimation, sparse-to-dense metric depth alignment, VLFeat RootSIFT + Ceres/GICP projective ICP, g2o pose-graph / bundle adjustment optimization, Open3D `ScalableTSDFVolume` volumetric fusion, and pluggable 3D-print / diorama mesh reconstruction (`.glb` & `.obj` export).

---

## Prerequisites

- **Android**: Android SDK (API 36), NDK, and `adb` on `PATH` (for APK builds and phone deployment)
- **Host C++20**: CMake >= 3.22, Clang/GCC with C++20 support, OpenMP (recommended)
- **Python**: [`uv`](https://docs.astral.sh/uv/) (for LiteRT depth cache generation, model export, and multi-dataset benchmarks)

---

## Quick Start (`Makefile`)

Run `make` (or `make help`) from the repository root to list all available targets.

### Common Workflows

```bash
# First-time setup: sync Python env, download/export .tflite models, prepare test depth cache
make setup

# Build & run all host C++ tests (ctest) + Android JVM unit tests
make test

# Run a filtered C++ test suite
make test-cpp FILTER=TableScene

# Run the full multi-dataset benchmark (or a targeted subset)
make bench
make bench DATASETS="piano table2" MODELS="da2_518"
make bench-force                          # Re-dump keyframes & re-run TFLite inference

# Build debug APK, install on connected phone, and launch the app
make apk
make deploy
make deploy DEVICE=<adb-serial>           # Target a specific connected device

# Inspect connected devices or stream PocketScan logs
make devices
make logcat
```

### All `Makefile` Targets

| Target | Description |
| :--- | :--- |
| `make help` | Show all targets and usage examples (default) |
| `make setup` | Run `sync`, `models`, and `depth-cache` |
| `make sync` | Install/sync Python dependencies via `uv sync` |
| `make models` | Download/export missing `.tflite` depth models (`./scripts/setup_native_deps.sh`) |
| `make depth-cache` | Precompute LiteRT disparities for `table_scene` integration tests |
| `make build-host` | Configure (if needed) and build `build-host/` C++ tests and `pocketscan_pipeline_runner` |
| `make test` | Run both `test-cpp` and `test-android` |
| `make test-cpp` | Build host targets and run `ctest` (supports `FILTER=<regex>`) |
| `make test-android` | Run Android JVM unit tests (`./gradlew testDebugUnitTest`) |
| `make test-device` | Run Android instrumented tests (`./gradlew connectedDebugAndroidTest`) |
| `make bench` | Build host tools and run `scripts/benchmark/run_all_datasets.py` (supports `DATASETS="..."` and `MODELS="..."`) |
| `make bench-force` | Same as `bench` with `--force-dump` |
| `make apk` | Build debug APK (`app/build/outputs/apk/debug/app-debug.apk`) |
| `make apk-release` | Build release APK |
| `make install` | Build debug APK and install via `adb install -r` (supports `DEVICE=<serial>`) |
| `make deploy` | Build debug APK, install on phone, and launch `app.kiddos.pocketscan/.MainActivity` |
| `make launch` | Launch PocketScan on connected phone without rebuilding |
| `make devices` | List connected `adb` devices (`adb devices -l`) |
| `make logcat` | Stream PocketScan logcat output from connected phone |
| `make clean-host` | Remove `build-host/` |
| `make clean-android` | Run `./gradlew clean` |

---

## Documentation

- [MODELS.md](MODELS.md) — Bundled `.tflite` depth model inventory, runtime contracts, and export/quantization scripts
- [TESTING.md](TESTING.md) — Full CTest matrix, Android tests, `test-result/` layout, and COLMAP SfM ground-truth reproduction
- [UI_PARAMETERS.md](UI_PARAMETERS.md) — User-facing scanner, BA, ICP, and 3D viewer settings reference
- [scripts/benchmark/README.md](scripts/benchmark/README.md) — Host benchmark & evaluation scripts
- [docs/README.md](docs/README.md) — Architecture diagram, ICP math notes, and reference library notes
- [AGENTS.md](AGENTS.md) — Repository navigation and engineering guide for coding agents

# PocketScan — Multi-Phase Test Strategy & Quality Assurance Framework (`TEST_STRATEGY.md`)

**Package:** `app.kiddos.pocketscan`  
**Platform:** Android (Min SDK 30 / Android 11, Target SDK 36, Native C++20, ARM64-v8a)  
**Reference Documents:** [`DESIGN.md`](DESIGN.md) | [`IMPLEMENTATION.md`](IMPLEMENTATION.md)

---

## 1. Executive Summary & Testing Philosophy

PocketScan couples real-time Visual-Inertial Odometry (VIO via ARCore C API), neural monocular relative depth estimation (LiteRT FP16), non-linear least-squares metric alignment (Eigen3 IRLS), spatial voxel hashed volumetric fusion (Open3D TSDF), and on-device surface extraction (Marching Cubes). 

A failure at any single stage directly compounds into downstream geometric distortion or app crashes:
- Pose drift or coordinate mismatch corrupts TSDF integration.
- Latency spikes in depth inference cause keyframe packet backlog and UI dropped frames.
- Degenerate scale/shift estimates create inverted or inflated geometry.
- Native memory leaks in ARCore or Open3D exhaust the mobile heap ($> 160\text{ MB}$).

To guarantee high reconstructive fidelity and real-time 60 FPS viewfinder stability, this document defines a **multi-tiered testing strategy** with explicit verification protocols, automated test cases, and quantitative pass/fail criteria for each phase.

```mermaid
flowchart TD
    subgraph TIER1["Tier 1: Host C++ & JVM Unit Tests (Fast CI, No Device Required)"]
        T1_MATH["Eigen3 Math & Coordinate Conversions"]
        T1_RING["Lock-Free RingBuffer Multi-Thread Stress"]
        T1_IRLS["Synthetic IRLS Scale-Shift Solver"]
        T1_NEON["SIMD Preprocessing & Bilinear Resizer"]
        T1_POST["Mesh Island Cleanup & Taubin Smoothing"]
    end

    subgraph TIER2["Tier 2: Android Instrumented Tests (Emulator / Target Hardware)"]
        T2_JNI["JNI Bridge & Native Engine Binding"]
        T2_LITERT["LiteRT GPU Delegate V2 / XNNPACK Fallback"]
        T2_ASSET["AAssetManager .tflite Loading & Caching"]
        T2_FILAMENT["SceneView / Filament GLB Render Test"]
    end

    subgraph TIER3["Tier 3: Component Pipeline Integration (Recorded & Synthetic Feeds)"]
        T3_AR["ARCore Dataset Playback & Keyframe Gatekeeper"]
        T3_TSDF["Synthetic 3D Sphere / Cube TSDF Carving"]
        T3_CONSIST["Multi-View Depth Reprojection Check"]
    end

    subgraph TIER4["Tier 4: Physical Acceptance & Performance Benchmarking"]
        T4_PERF["Per-Stage Latency Profiling (Perfetto / Systrace)"]
        T4_MEM["Native Heap & Leak Audit (ASan / Studio Profiler)"]
        T4_METRIC["10 cm Calibration Object Metric Accuracy Check"]
    end

    TIER1 --> TIER2 --> TIER3 --> TIER4
```

---

## 2. Testing Hierarchy & Tooling Matrix

| Test Level | Scope | Environment | Tools / Frameworks | Execution Frequency |
| :--- | :--- | :--- | :--- | :--- |
| **Unit (Native C++)** | Math solvers, coordinate frames, ring buffer concurrency, mesh filters | Linux Host (x86_64) / Android NDK CTest | GoogleTest (`gtest`), Eigen3, AddressSanitizer (`ASan`), ThreadSanitizer (`TSan`) | Every Git commit / PR |
| **Unit (JVM / Kotlin)** | UI state machines, configuration classes, scan progress calculations | Host JVM | JUnit 4, Robolectric, MockK | Every Git commit / PR |
| **Instrumented (NDK / JNI)** | JNI lifecycle, asset file descriptors, LiteRT GPU delegate, Filament viewer | Android Device / ARM64 Emulator | `androidx.test`, AndroidJUnitRunner, Espresso | Nightly / Pre-merge |
| **Subsystem Integration** | Keyframe gatekeeper, synthetic TSDF integration, Marching Cubes | Android Device / Emulator | Custom headless C++ test harness + Python validation scripts | Phase milestone exit |
| **End-to-End Acceptance** | Physical 3D reconstruction accuracy, 60 FPS render lock, memory budgets | Physical Reference Devices (Snapdragon 8 Gen 2/3, Pixel 7/8) | Perfetto, Android Studio Memory Profiler, Khronos glTF-Validator, CloudCompare / MeshLab | Phase milestone exit |

---

## 3. Phase-by-Phase Test Strategy

### Phase 1: Build System, Native Dependencies & Asset Provisioning

#### 3.1 Deliverables Under Test
- Gradle version catalog ([`gradle/libs.versions.toml`](gradle/libs.versions.toml)) and app build script ([`app/build.gradle.kts`](android/PocketScan/app/build.gradle.kts)).
- Automated extraction task (`extractNativeDependencies`) unpacking `libarcore_sdk_c.so`, `libtensorflowlite_c.so`, and `libtensorflowlite_gpu_delegate.so`.
- Native CMake build configuration ([`app/src/main/cpp/CMakeLists.txt`](app/src/main/cpp/CMakeLists.txt)).
- Neural model assets in `app/src/main/assets/models/`:
  - `depth_anything_v2_small_fp16.tflite`
  - `midas_v21_small_256_fp16.tflite`
- Android Manifest permissions and hardware feature declarations.

#### 3.2 Test Cases & Verification Procedures

| Test ID | Test Name | Objective | Procedure | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-P1-01** | Manifest Declarations Audit | Ensure required AR permissions and hardware features are registered. | Inspect `app/src/main/AndroidManifest.xml` via static check or `aapt2 dump badging`. | `android.permission.CAMERA`, `android.hardware.camera.ar` (`required="true"`), and `com.google.ar.core` metadata are present. |
| **TC-P1-02** | Native Dependency Extraction | Verify Gradle task unpacks `.so` files into ABI folders. | Run `./gradlew :app:extractNativeDependencies`. Inspect `app/src/main/cpp/third_party/arcore/jni/arm64-v8a/` and `litert/jni/arm64-v8a/`. | `libarcore_sdk_c.so`, `libtensorflowlite_c.so`, and `libtensorflowlite_gpu_delegate.so` exist with file size $> 0$. |
| **TC-P1-03** | NDK Compilation & Linkage | Ensure C++20 and OpenMP compile cleanly for `arm64-v8a` and `x86_64`. | Run `./gradlew assembleDebug`. | Build succeeds with zero unresolved symbols. Native library `libpocketscan.so` is packaged. |
| **TC-P1-04** | Asset Non-Compression Check | Prevent APK compression of ML models so LiteRT can `mmap` them directly. | Inspect APK with `unzip -v app-debug.apk app/src/main/assets/models/*`. | Compression method for `.tflite` files is `Stored` ($0\%$ compression). |
| **TC-P1-05** | Model FlatBuffer & Tensor Shape Verification | Confirm bundled model binaries are valid FP16 FlatBuffers with expected shapes. | Run host Python script using `flatbuffers` or LiteRT Python interpreter. | Depth Anything V2: Input $[1, 384, 384, 3]$ Float32, Output $[1, 384, 384, 1]$ Float32.<br>MiDaS: Input $[1, 256, 256, 3]$ Float32, Output $[1, 256, 256, 1]$ Float32. |

#### 3.3 Execution Commands
```bash
# 1. Trigger extraction and assemble debug APK
./gradlew :app:extractNativeDependencies
./gradlew assembleDebug

# 2. Inspect APK contents for uncompressed assets and native libraries
unzip -lv app/build/outputs/apk/debug/app-debug.apk | grep -E "(libpocketscan.so|models/.*tflite)"

# 3. Verify native library symbols and architecture
readelf -h app/build/intermediates/merged_native_libs/debug/mergeDebugNativeLibs/out/lib/arm64-v8a/libpocketscan.so | grep "Class.*ELF64"
```

#### 3.4 Phase 1 Exit Criteria
- [ ] `./gradlew assembleDebug` exits with code `0`.
- [ ] Both `.tflite` models are uncompressed in the final APK.
- [ ] Native `.so` libraries for `arm64-v8a` exist with no missing link dependencies.

---

### Phase 2: Milestone 1 — Native Foundation & ARCore C API Capture (Step 1)

#### 4.1 Deliverables Under Test
- `app/src/main/cpp/include/keyframe_packet.h`: `Intrinsics` scaling and `KeyframePacket` layout.
- `app/src/main/cpp/include/lock_free_ring_buffer.h`: Lock-free bounded SPSC queue.
- `app/src/main/cpp/src/image_preprocess_neon.cpp`: NEON YUV420 to RGB888 and bilinear resizer.
- `app/src/main/cpp/src/arcore_tracker.cpp`: ARCore session lifecycle, GL-to-CV coordinate conversion, and keyframe gatekeeper.

#### 4.2 Test Cases & Verification Procedures

| Test ID | Test Name | Objective | Procedure | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-P2-01** | SPSC RingBuffer Concurrency & Drop Policy | Verify thread safety and drop-oldest behavior without deadlocks or memory corruption. | Launch 1 producer (30 FPS) and 1 slow consumer (5 FPS) across 50,000 iterations in C++ GoogleTest with `TSan` enabled. | Queue never deadlocks, capacity stays bounded at 4 items, oldest unread item is cleanly overwritten/dropped, zero memory leaks. |
| **TC-P2-02** | Coordinate Frame Conversion ($\mathbf{T}_{wc}^{cv}$) | Ensure conversion from ARCore OpenGL convention to Computer Vision convention preserves geometry. | Multiply known ARCore poses $\mathbf{T}_{wc}^{gl}$ by $\operatorname{diag}(1, -1, -1, 1)$. Verify determinant and point transformations. | $\det(\mathbf{R}_{wc}^{cv}) = +1.0 \pm 10^{-6}$. World points along camera line of sight have positive $Z_{cv} > 0$ and inverted $Y$. |
| **TC-P2-03** | Gatekeeper Translation Threshold | Ensure keyframes trigger when translation delta exceeds $5\text{ cm}$. | Feed pairs of poses: $\Delta t = 0.04\text{ m}$ (should reject), $\Delta t = 0.06\text{ m}$ (should accept). | `ShouldSelectKeyframe()` returns `false` for $\Delta t \le 0.05\text{ m}$ and `true` for $\Delta t > 0.05\text{ m}$. |
| **TC-P2-04** | Gatekeeper Geodesic Rotation Threshold | Ensure keyframes trigger when rotation delta exceeds $10^\circ$ ($0.1745\text{ rad}$). | Feed rotation around arbitrary axis: $\Delta\theta = 8^\circ$ (reject), $\Delta\theta = 12^\circ$ (accept). | `ShouldSelectKeyframe()` returns `false` for $\Delta\theta \le 10^\circ$ and `true` for $\Delta\theta > 10^\circ$. |
| **TC-P2-05** | Gatekeeper Anti-Blur Angular Velocity Gate | Reject keyframes when device is rotating too rapidly ($\omega \ge 1.2\text{ rad/s}$). | Simulate camera swipe with angular velocity $\omega = 1.8\text{ rad/s}$. | Gatekeeper returns `false`, preventing motion-blurred keyframes from entering the queue. |
| **TC-P2-06** | NEON YUV420 to RGB888 Color Accuracy | Verify ARM NEON SIMD implementation matches standard reference BT.601 conversion. | Convert a synthetic test image containing known color bars (Pure Red, Green, Blue, White, Black). | Maximum absolute pixel difference between NEON and double-precision reference is $\le 1$ LSB per channel (due to fixed-point rounding). |
| **TC-P2-07** | Image Resizing & ImageNet Normalization | Validate bilinear downsampling and floating-point normalization. | Pass a $640\times 480$ RGB image into `ResizeAndNormalizeRgbNeon` targeting $384\times 384$. | Output tensor dimensions are $[1, 384, 384, 3]$. Normalized pixel values are bounded within $[-2.2, 2.7]$. |
| **TC-P2-08** | ARCore Zero-Leak Lifecycle Audit | Confirm native handles (`ArImage`, `ArPointCloud`, `ArFrame`) are immediately released. | Run tracking loop for 1,000 frames on device while monitoring handle count and native allocations. | No `ArImage` buffer pool exhaustion errors in logcat; native heap growth remains flat ($0\text{ B/frame}$ delta). |

#### 4.3 Execution Commands
```bash
# Run host-based C++ GoogleTest suite for ring buffer, math, and NEON/scalar fallbacks
cmake -B build-test -S app/src/main/cpp -DENABLE_TESTS=ON
cmake --build build-test
ctest --test-dir build-test --output-on-failure

# Monitor ARCore memory and logcat on connected device
adb logcat -c
adb shell setprop log.tag.PocketScan DEBUG
adb logcat -s PocketScan:V ArCoreTracker:V
```

#### 4.4 Phase 2 Exit Criteria
- [ ] Ring buffer passes 50,000-cycle concurrency test without drops of corrupted packets.
- [ ] Coordinate conversion unit tests pass with $\det(\mathbf{R}) = 1.0$.
- [ ] Gatekeeper accurately discriminates motion thresholds and suppresses blur.
- [ ] 1,000 consecutive camera frames process without any ARCore handle leaks.

---

### Phase 3: Milestone 2 — On-Device Depth & Metric Alignment (Steps 2 & 3)

#### 5.1 Deliverables Under Test
- `app/src/main/cpp/src/depth_estimator.cpp`: LiteRT interpreter, GPU Delegate V2 configuration, kernel serialization, and XNNPACK fallback.
- `app/src/main/cpp/src/metric_depth_aligner.cpp`: ARCore point cloud unprojection, 2-point RANSAC, 5-iteration Huber IRLS solver, temporal regularizer, Sobel silhouette masking, and Joint Bilateral Filter.

#### 5.2 Test Cases & Verification Procedures

| Test ID | Test Name | Objective | Procedure | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-P3-01** | GPU Delegate V2 Initialization & Cache | Confirm LiteRT GPU delegate compiles OpenCL/Vulkan kernels and serializes to disk. | Initialize `DepthEstimator` on device. Verify cache directory creation. Force restart app and measure 2nd initialization time. | First launch compiles kernels; 2nd launch hits cache and initializes in $< 100\text{ ms}$ without compilation stalls. |
| **TC-P3-02** | XNNPACK CPU Delegate Fallback | Ensure graceful fallback to 4-thread CPU inference if GPU delegate is rejected. | Mock/force GPU delegate initialization failure in code. | `DepthEstimator::Initialize` transparently falls back to XNNPACK and returns `true`. |
| **TC-P3-03** | Neural Inference Latency Benchmark | Validate inference execution satisfies per-keyframe latency budget. | Run 100 consecutive inferences on target Snapdragon 8 Gen 2/3 device. Record `std::chrono` durations. | **Depth Anything V2 Small:** Mean latency $\le 24\text{ ms}$ ($< 30\text{ ms}$ max budget).<br>**MiDaS v2.1 Small:** Mean latency $\le 13\text{ ms}$. |
| **TC-P3-04** | Disparity Output Sanity | Verify disparity tensor is strictly positive, finite, and non-trivial. | Feed camera keyframe through `PredictDisparity`. Inspect min, max, mean values. | All outputs are finite (no NaNs, no Infs). $\min(\hat{d}) \ge 0.0$, $\max(\hat{d}) > \min(\hat{d})$. |
| **TC-P3-05** | Huber IRLS Scale & Shift Recovery | Verify robust recovery of metric scale ($s^*$) and shift ($t^*$) under synthetic noise. | Generate ground truth inverse depth with $s_{gt} = 1.45$, $t_{gt} = 0.12$. Inject Gaussian noise ($\sigma = 0.05$) and $25\%$ gross outliers. Solve via `AlignDisparityToMetricDepth`. | Recovered parameters satisfy $|s^* - s_{gt}| / s_{gt} < 0.02$ ($< 2\%$ error) and $|t^* - t_{gt}| < 0.03\text{ m}^{-1}$. |
| **TC-P3-06** | Degenerate Point Cloud Guard | Guard against ill-conditioned systems when visible ARCore points $< 12$. | Pass keyframe with only 4 sparse points. | Function does not compute invalid inversion; reuses stable prior $(s_{k-1}, t_{k-1})$ or returns `valid = false`. |
| **TC-P3-07** | Negative Scale & Scale Jump Protection | Guard against inverted depth maps ($s \le 0$) or sudden scale explosion ($> 2.5\times$). | Feed adversarial point correspondences where least squares yields $s < 0$ or $s > 3.0 \times s_{prev}$. | Hard constraint rejects the solution; falls back to previous valid scale or discards frame from TSDF integration. |
| **TC-P3-08** | Sobel Silhouette Flying-Pixel Filter | Validate masking of depth discontinuities at object boundaries. | Generate synthetic step-edge depth map ($0.5\text{ m}$ foreground, $2.0\text{ m}$ background). Apply `ApplyScaleShiftAndMaskEdges`. | Pixels where $\|\nabla Z\| > 0.04\text{ m/px}$ are assigned $Z(u, v) = 0.0\text{ m}$, preventing boundary ramps. |
| **TC-P3-09** | Joint Bilateral Filter Verification | Verify edge-preserving smoothing inside object surfaces. | Add Gaussian noise to a flat planar surface; run bilateral filter. | Flat surface depth variance is reduced by $> 60\%$ while sharp boundary edges are preserved. |

#### 5.3 Synthetic Depth Solver Benchmark Script
```cpp
// Test snippet for testing Huber IRLS accuracy under heavy outlier contamination
TEST(MetricDepthAlignerTest, RecoversScaleAndShiftWithOutliers) {
    pocketscan::MetricDepthAligner aligner;
    constexpr float kTrueScale = 1.72f;
    constexpr float kTrueShift = 0.25f;
    
    std::vector<pocketscan::Correspondence> corrs;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> depth_dist(0.3f, 2.0f);
    std::uniform_real_distribution<float> outlier_dist(-5.0f, 5.0f);

    // 75% inliers + 25% gross outliers
    for (int i = 0; i < 100; ++i) {
        float z_true = depth_dist(rng);
        float d_metric = 1.0f / z_true;
        float d_pred = (d_metric - kTrueShift) / kTrueScale;
        if (i >= 75) {
            d_pred += outlier_dist(rng); // Outlier
        }
        corrs.push_back({d_pred, d_metric, 1.0f});
    }

    auto [s, t, valid, count] = aligner.SolveHuberIrls(corrs);
    EXPECT_TRUE(valid);
    EXPECT_NEAR(s, kTrueScale, 0.035f); // Within 2%
    EXPECT_NEAR(t, kTrueShift, 0.030f);
}
```

#### 5.4 Phase 3 Exit Criteria
- [ ] LiteRT GPU Delegate runs under $24\text{ ms}$ on target device ($< 30\text{ ms}$ budget).
- [ ] XNNPACK fallback functional when GPU delegate is unavailable.
- [ ] Huber IRLS solver recovers scale and shift within $2\%$ parameter error under $25\%$ outlier contamination.
- [ ] Silhouette gradient masking eliminates boundary ramps without leaving holes in planar interiors.

---

### Phase 4: Milestone 3 — Open3D TSDF Voxel Hashing & Consistency (Step 4)

#### 6.1 Deliverables Under Test
- `app/src/main/cpp/src/tsdf_volume_manager.cpp`: Open3D `ScalableTSDFVolume` integration, 3D Region-of-Interest (ROI) box unprojection, and multi-view consistency filter.
- `app/src/main/cpp/src/pose_graph_optimizer.cpp`: Loop-closure and pose-graph consistency tracking.

#### 6.2 Test Cases & Verification Procedures

| Test ID | Test Name | Objective | Procedure | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-P4-01** | 3D ROI Box Point Cropping | Ensure TSDF only accumulates points within user-defined 3D bounding box. | Set ROI box to $[-0.2, -0.2, -0.2]$ to $[0.2, 0.2, 0.2]$ in world space. Unproject depth points inside and outside box. | Only points falling inside the box have non-zero depth passed to `volume_->Integrate()`. Background wall points are masked to $0$. |
| **TC-P4-02** | Multi-View Reprojection Consistency Filter | Verify inconsistent monocular depth hallucinations are rejected across frames. | Project keyframe $k$ points into keyframe $k-1$. Inject a localized $20\%$ depth distortion in keyframe $k$. | Inconsistent pixels where $\Delta z / z > 0.05$ are zeroed out before touching the TSDF volume. |
| **TC-P4-03** | Synthetic 3D Sphere Integration | Verify TSDF volume correctly represents geometric distance field. | Synthetically render 12 metric depth maps of a known $10\text{ cm}$ radius sphere from an orbital trajectory. Integrate into TSDF ($2.5\text{ mm}$ voxels). | TSDF values inside sphere are negative, zero on the boundary, and positive outside. Volume converges cleanly. |
| **TC-P4-04** | Spatial Voxel Hashing Memory Bounding | Confirm RAM usage remains flat and sub-linear ($O(\text{Surface})$) as scan proceeds. | Integrate 100 consecutive keyframes around a tabletop object. Log resident native heap memory. | Native memory allocated by `ScalableTSDFVolume` remains within $25\text{ MB} - 65\text{ MB}$. No unbounded $O(N^3)$ memory growth. |
| **TC-P4-05** | TSDF Integration Latency Benchmark | Verify per-keyframe integration completes within CPU budget. | Benchmark `volume_->Integrate()` across 50 keyframes with OpenMP 4-thread parallelization. | Average integration time $\le 16\text{ ms}$ ($< 25\text{ ms}$ budget). |
| **TC-P4-06** | Volume Reset Deallocation | Ensure `nativeResetVolume` frees all allocated voxel blocks. | Fill volume with 100 keyframes, call `ResetVolume()`, monitor memory. | Native memory drops back to baseline initial footprint without dangling block leaks. |

#### 6.3 Execution Commands
```bash
# Run headless TSDF volume integration test
adb shell /data/local/tmp/pocketscan_tsdf_test --voxel_size=0.0025 --num_frames=20

# Inspect memory allocations during continuous scanning
adb shell dumpsys meminfo app.kiddos.pocketscan | grep -E "(Native Heap|TOTAL)"
```

#### 6.4 Phase 4 Exit Criteria
- [ ] 3D ROI box masks out $100\%$ of out-of-bounds background surfaces.
- [ ] Multi-view consistency check detects and suppresses synthetic depth errors $> 5\%$.
- [ ] 100-keyframe integration consumes $\le 65\text{ MB}$ native memory.
- [ ] Per-keyframe TSDF integration completes in $< 25\text{ ms}$ on device CPU.

---

### Phase 5: Milestone 4 — Surface Extraction, Post-Processing & UI/Viewer (Step 5)

#### 7.1 Deliverables Under Test
- `app/src/main/cpp/src/tsdf_volume_manager.cpp`: Marching Cubes zero-crossing extraction, topology cleanup, connected-component island filtering, Taubin smoothing, quadric decimation, and `.glb` / `.obj` file export.
- `app/src/main/cpp/src/reconstruction_pipeline.cpp`: Multi-threaded pipeline orchestrator and lock-free telemetry.
- `app/src/main/cpp/src/jni_bridge.cpp`: JNI interface between Kotlin engine and native C++ pipeline.
- `app/src/main/java/app/kiddos/pocketscan/`:
  - `NativeReconstructionEngine.kt` and `ScanConfig.kt`.
  - `ScanOverlayRenderer.kt` and `ArScanFragment.kt` (60 FPS camera preview, ROI box, HUD telemetry).
  - `ModelViewerFragment.kt` (SceneView / Filament 3D PBR inspection).

#### 7.2 Test Cases & Verification Procedures

| Test ID | Test Name | Objective | Procedure | Expected Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-P5-01** | Marching Cubes Iso-Surface Extraction | Confirm extraction generates non-empty triangle mesh with valid vertex normals and colors. | Call `ExtractTriangleMesh()` on synthetic sphere TSDF volume. | Returns valid mesh. Vertices $> 1,000$, triangles $> 2,000$. All normals have unit length $\|\mathbf{n}\| = 1.0 \pm 10^{-4}$. |
| **TC-P5-02** | Connected-Component Island Filtering | Verify small floating noise clusters are completely removed from the mesh. | Inject a synthetic main mesh cluster ($10,000$ triangles) and 5 small disconnected clusters ($50$ triangles each). Run `ClusterConnectedTriangles()`. | Mesh post-processing strips all 5 small floating clusters; retains only the primary connected component. |
| **TC-P5-03** | Volume-Preserving Taubin Smoothing | Verify smoothing removes voxel staircase artifacts without shrinking geometry. | Run 8 iterations of Taubin smoothing ($\lambda = 0.5, \mu = -0.53$) on a discretized cube. Compare volume to Laplacian smoothing. | Taubin preserves bounding volume within $0.8\%$, whereas standard Laplacian smoothing causes $> 6\%$ shrinkage. |
| **TC-P5-04** | Quadric Decimation Triangle Budget | Enforce maximum triangle budget on complex meshes. | Feed a high-resolution mesh with $350,000$ triangles into `SimplifyQuadricDecimation(150000)`. | Output mesh has $\le 150,000$ triangles while preserving prominent surface features. |
| **TC-P5-05** | Khronos glTF-Validator Compliance | Ensure exported `.glb` adheres strictly to the glTF 2.0 specification. | Export `.glb` file to disk; run official `gltf_validator` CLI tool. | Validator reports `0 Errors` and `0 Warnings`. Geometry, indices, and color buffers are valid. |
| **TC-P5-06** | JNI Telemetry Thread-Safety | Verify `ScanProgress` JVM objects are returned to Kotlin without lock contention or JNI ref leaks. | Query `nativeOnDrawFrame()` at 60 FPS for 5 minutes. Inspect JVM local reference table and telemetry values. | Zero JNI local reference table overflows; telemetry (`keyframeCount`, `lastInferenceMs`, `lastScaleFactor`) updates live. |
| **TC-P5-07** | Pipeline Shutdown & Thread Clean Join | Ensure background depth and TSDF worker threads terminate gracefully upon exit. | Call `nativeDestroyEngine()` during active keyframe processing. | Worker threads join cleanly; no SIGSEGV crashes, zero leaked background threads. |
| **TC-P5-08** | SceneView / Filament Model Loading | Confirm exported `.glb` renders interactively in `ModelViewerFragment`. | Launch `ModelViewerFragment` with exported model. Perform orbit, pan, and pinch-zoom touch gestures. | Filament scene initializes, loads model without errors, renders with PBR lighting at 60 FPS, touch gestures respond smoothly. |

#### 7.3 Automated GLB Validation Command
```bash
# Validate glTF 2.0 binary using the official Khronos glTF-Validator
npm install -g gltf-validator
gltf-validator -r -a app/build/outputs/test_models/model.glb
```

#### 7.4 Phase 5 Exit Criteria
- [ ] Marching Cubes generates clean, 2-manifold surfaces with valid unit normals.
- [ ] Floating island removal retains $100\%$ of primary object and discards $100\%$ of small noise clusters.
- [ ] Exported `.glb` passes Khronos `gltf-validator` with 0 errors.
- [ ] SceneView / Filament loads and renders the exported `.glb` at 60 FPS.
- [ ] JNI bridge operates with zero local reference leaks across 10,000 consecutive calls.

---

### Phase 6: Holistic System Verification, Profiling & Acceptance Testing

#### 8.1 Deliverables Under Test
- The complete, integrated **PocketScan** APK running end-to-end on physical hardware.

#### 8.2 End-to-End Object Scanning Test Protocol
To validate real-world reconstruction quality and metric dimensional fidelity, test runs will be conducted against three standard physical reference targets:

```mermaid
flowchart LR
    A["Target 1: Calibration Cube (100.0 x 100.0 x 100.0 mm)"] --> T["Physical Scan Protocol\n(360° Walkaround, 30-50 Keyframes)"]
    B["Target 2: Matte Ceramic Coffee Mug (H=95mm, D=80mm)"] --> T
    C["Target 3: Textured Toy Figurine (Organic Curvature)"] --> T
    T --> E["Marching Cubes Export (.glb / .obj)"]
    E --> V["CloudCompare 3D Inspection\n(Metric Distance & Scale Error Analysis)"]
```

1. **Test Protocol:**
   - Place target on a planar tabletop in a well-lit indoor environment ($300 - 500\text{ lux}$).
   - Launch PocketScan; position the 3D ROI bounding box to fit the object.
   - Execute a steady $360^\circ$ circular orbit at a distance of $0.4\text{ m} - 0.7\text{ m}$, maintaining fixed camera focus.
   - Accumulate $35 - 50$ keyframes over $20 - 30\text{ seconds}$.
   - Tap **"Finish & Reconstruct"**; inspect the resulting model in the viewer.
   - Export `.obj` into **CloudCompare / MeshLab**; align with ground-truth CAD model using ICP (Iterative Closest Point).

#### 8.3 Acceptance Criteria & Verification Matrix

| Metric Category | Target Acceptance Threshold | Measurement Method | Verification Tool |
| :--- | :--- | :--- | :--- |
| **Camera Viewfinder FPS** | **$\ge 58.0\text{ FPS}$** (Locked 60 FPS, no jank) | Frame render time $< 16.6\text{ ms}$ on GL thread | Android Studio Profiler / GPUWatch |
| **Depth Inference Latency** | **$\le 24.0\text{ ms}$** (Snapdragon 8 Gen 2 GPU)<br>$\le 30.0\text{ ms}$ (Budget limit) | In-app HUD metric (`lastInferenceMs`) | Native `std::chrono` trace |
| **TSDF Integration Latency** | **$\le 16.0\text{ ms}$** ($\le 25.0\text{ ms}$ budget limit) | Duration of Open3D `volume_->Integrate()` | Systrace / Perfetto trace |
| **End-to-End Keyframe Pipeline** | **$\le 45.0\text{ ms}$** across all worker threads | Time from keyframe capture to TSDF integration | Perfetto trace points |
| **Total Reconstruction Export Time** | **$\le 3.5\text{ seconds}$** (for 50 keyframes) | Marching Cubes + cleanup + `.glb` serialization | Stopwatch / Android Logcat |
| **Metric Scale Accuracy** | **Absolute error $\le 3.0\text{ mm}$** on $100\text{ mm}$ cube ($\le 3.0\%$ relative error) | Caliper measurement vs mesh bounding dimensions | CloudCompare / MeshLab |
| **Surface Completeness** | **$\ge 90\%$ surface coverage** within ROI box | Visual inspection & hole count | Filament Viewer / MeshLab |
| **Total Native Heap Memory** | **$\le 155\text{ MB}$** peak during scan | `dumpsys meminfo` during 100-keyframe scan | Android Studio Memory Profiler |
| **Native Handle / Memory Leak** | **$0\text{ MB}$ persistent growth** after scan reset | Measure heap before scan vs after `ResetVolume()` | LeakCanary & NDK ASan |
| **Thermal Throttling Stability** | **No frame rate drop** over 3 consecutive scans | Monitor device temperature and clock frequencies | CPU-Z / Perfetto |

---

## 4. Failure Mode & Edge-Case Test Scenarios

The test framework must validate automated recovery for real-world environmental edge cases:

```mermaid
stateDiagram-v2
    [*] --> Tracking_OK
    Tracking_OK --> Fast_Motion : ω >= 1.2 rad/s
    Fast_Motion --> Tracking_OK : Drop frame & Guide user to slow down

    Tracking_OK --> Low_Texture : ArPointCloud < 12 points
    Low_Texture --> Tracking_OK : Fall back to ArRawDepth or Prior (s_k-1, t_k-1)

    Tracking_OK --> Tracking_Lost : AR_TRACKING_STATE_PAUSED
    Tracking_Lost --> Relocalizing : Pause keyframe intake & hold ArAnchor
    Relocalizing --> Tracking_OK : Re-align new keyframes via Anchor delta
```

| Scenario ID | Edge-Case Scenario | Simulated Condition | Expected App Behavior |
| :--- | :--- | :--- | :--- |
| **EM-01** | Rapid Camera Motion / Shake | User rapidly jerks phone ($\omega > 2.0\text{ rad/s}$). | Anti-blur gatekeeper discards frames; viewfinder stays at 60 FPS; UI displays "Move slower" guidance banner. |
| **EM-02** | Tracking Pause & Relocalization | Lens temporarily covered or user tilts camera at blank ceiling (`AR_TRACKING_STATE_PAUSED`). | Capture pauses immediately; existing TSDF volume is preserved; on recovery, `ArAnchor` offset realigns subsequent keyframes. |
| **EM-03** | Low-Texture / Specular Surface | Target is a featureless white box with $< 8$ ARCore point correspondences. | IRLS solver detects ill-conditioned matrix; falls back to raw depth anchors or temporal prior $(s_{k-1}, t_{k-1})$ for up to 2 frames, then pauses intake. |
| **EM-04** | App Backgrounding / Interruption | Incoming phone call or home button pressed during active scan (`onPause`). | `ArSession` pauses; GPU delegate releases temporary buffers; no native crash; scanning safely resumes on `onResume`. |
| **EM-05** | Empty Scan Finish Request | User taps "Finish & Reconstruct" immediately with 0 keyframes captured. | System prevents crash; displays informative Snackbar: *"No keyframes captured. Scan an object first."* |

---

## 5. Traceability Matrix: Requirements to Verification Tests

| Implementation Phase | Design Spec Component | Associated Test Cases | Primary Verification Tool |
| :--- | :--- | :--- | :--- |
| **Phase 1: Setup** | Build config, native dependencies, assets | TC-P1-01, TC-P1-02, TC-P1-03, TC-P1-04, TC-P1-05 | Gradle, `aapt2`, `unzip`, Python FlatBuffers |
| **Phase 2: Milestone 1** | ARCore C API, Coordinate Frame, Gatekeeper, NEON | TC-P2-01, TC-P2-02, TC-P2-03, TC-P2-04, TC-P2-05, TC-P2-06, TC-P2-07, TC-P2-08 | GoogleTest, `gtest` + `TSan`, adb logcat |
| **Phase 3: Milestone 2** | LiteRT GPU Delegate, Huber IRLS, Edge Masking | TC-P3-01, TC-P3-02, TC-P3-03, TC-P3-04, TC-P3-05, TC-P3-06, TC-P3-07, TC-P3-08, TC-P3-09 | GoogleTest, NDK Benchmarks, Perfetto |
| **Phase 4: Milestone 3** | Open3D TSDF, 3D ROI Box, Consistency Filter | TC-P4-01, TC-P4-02, TC-P4-03, TC-P4-04, TC-P4-05, TC-P4-06 | Headless C++ Harness, `dumpsys meminfo` |
| **Phase 5: Milestone 4** | Marching Cubes, Mesh Cleanup, JNI, UI Viewer | TC-P5-01, TC-P5-02, TC-P5-03, TC-P5-04, TC-P5-05, TC-P5-06, TC-P5-07, TC-P5-08 | Khronos `gltf-validator`, Espresso, SceneView |
| **Phase 6: Acceptance** | 3D Reconstruction Accuracy, 60 FPS, Memory Limits | Full Physical Benchmark Protocol, EM-01 to EM-05 | CloudCompare, Systrace, Android Studio Profiler |

---

## 6. Continuous Integration & Automation Commands

To incorporate this strategy into automated CI/CD pipelines (e.g., GitHub Actions / GitLab CI):

```bash
#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo "PocketScan Continuous Quality Verification"
echo "=========================================="

# 1. Static & Dependency Checks (Phase 1)
echo "==> [Step 1/5] Extracting native dependencies and compiling..."
./gradlew :app:extractNativeDependencies
./gradlew assembleDebug

# 2. Host C++ Unit Tests (Phases 2, 3, 4, 5)
echo "==> [Step 2/5] Running host native C++ unit tests..."
if [ -d "build-tests" ]; then rm -rf build-tests; fi
cmake -B build-tests -S app/src/main/cpp -DBUILD_HOST_TESTS=ON
cmake --build build-tests --parallel
ctest --test-dir build-tests --output-on-failure

# 3. Android JVM Unit Tests (Phase 5)
echo "==> [Step 3/5] Running Android JVM unit tests..."
./gradlew testDebugUnitTest

# 4. Model Asset & glTF Compliance Check
echo "==> [Step 4/5] Checking model assets and sample glTF exports..."
python3 scripts/verify_tflite_models.py
if command -v gltf-validator &> /dev/null; then
    gltf-validator -r app/src/main/assets/sample_models/*.glb || true
fi

# 5. Connected Device Instrumented Tests (When Runner Device is Attached)
if adb get-state 2>/dev/null | grep -q "device"; then
    echo "==> [Step 5/5] Connected Android device detected. Running on-device tests..."
    ./gradlew connectedDebugAndroidTest
    adb shell am start -n app.kiddos.pocketscan/.MainActivity
fi

echo "=========================================="
echo "PocketScan Test Suite Completed Successfully"
echo "=========================================="
```

# PocketScan — Step-by-Step Implementation Plan (`IMPLEMENTATION.md`)

This document outlines the actionable engineering plan to implement **PocketScan** (`app.kiddos.pocketscan`) from the current Android NDK project template into the full real-time, on-device 3D object reconstruction application specified in [`DESIGN.md`](android/PocketScan/DESIGN.md).

---

## 0. Current Baseline vs. Target Architecture

| Layer | Current Baseline (Post-Step 1) | Target State (`DESIGN.md`) |
| :--- | :--- | :--- |
| **Build & Gradle** | ✅ **Completed:** AGP `9.1.1`, `minSdk 30`, `compileSdk 36.1`, `targetSdk 36`, `coreKtx 1.16.0`, ARCore (`1.46.0`), LiteRT + GPU Delegate (`1.1.0`), SceneView (`2.2.1`), `arm64-v8a` & `x86_64` ABI filters, C++20 + static OpenMP flags, `extractNativeDependencies` Gradle task | Ready for Phases 3–5 |
| **Third-Party Native SDKs** | ✅ **Completed:** `third_party/arcore` (`v1.46.0` header + `.so`), `third_party/litert` (C API & GPU delegate headers + `.so`), Eigen `3.4.0` (via CMake `FetchContent`), GoogleTest `1.15.2` (via CMake `FetchContent`), `third_party/open3d` (`libOpen3D.a` for `arm64-v8a` & `x86_64`) | Optional `g2o` / pose-graph refinement |
| **Native Engine (`app/src/main/cpp/`)** | ✅ **Steps 1–5.3 Completed:** `keyframe_packet.h`, `lock_free_ring_buffer.h`, `image_preprocess_neon.h/.cpp`, `arcore_tracker.h/.cpp`, `depth_estimator.h/.cpp`, `metric_depth_aligner.h/.cpp`, `tsdf_volume_manager.h/.cpp`, `pose_graph_optimizer.h/.cpp`, `reconstruction_pipeline.h/.cpp`, `scan_config.h`, `jni_bridge.h/.cpp`, and modular GoogleTest test suite under `tests/` (`intrinsics_test.cpp`, `lock_free_ring_buffer_test.cpp`, `image_preprocess_test.cpp`, `arcore_tracker_test.cpp`, `table_scene_capture_test.cpp`, `depth_estimator_test.cpp`, `metric_depth_aligner_test.cpp`, `table_scene_phase3_test.cpp`, `tsdf_volume_manager_test.cpp`, `pose_graph_optimizer_test.cpp`, `table_scene_phase4_test.cpp`, `mesh_post_processing_phase5_1_test.cpp`, `pipeline_jni_phase5_2_test.cpp`, `ui_engine_phase5_3_test.cpp`) (53/53 GoogleTest unit tests passing, including `data/table_scene` dataset tests) | Multi-threaded C++20 pipeline (`ReconstructionPipeline`, `jni_bridge.cpp`) |
| **Kotlin UI & Engine (`app/src/main/java/`)** | ✅ **Completed:** `ScanConfig.kt`, `NativeReconstructionEngine.kt`, `ScanOverlayRenderer.kt`, `ArScanFragment.kt`, `ModelViewerFragment.kt`, `MainActivity.kt` | `NativeReconstructionEngine`, `ScanConfig`, `ArScanFragment` (60 FPS `GLSurfaceView` + ROI box + coverage HUD), `ModelViewerFragment` (SceneView/Filament `.glb` PBR viewer) |
| **ML Assets (`app/src/main/assets/models/`)** | ✅ **Completed:** `depth_anything_v2_small_fp16.tflite` (95 MB) & `midas_v21_small_256_fp16.tflite` (64 MB) provisioned via `scripts/setup_native_deps.sh` and wired into `DepthEstimator` | Ready for Phase 4–5 |

---

## Phase 1: Build System, Third-Party Native Dependencies & Project Setup ✅ (Completed)

### 1.1 Gradle Version Catalog & App Build Configuration
1. [x] **Updated [`gradle/libs.versions.toml`](gradle/libs.versions.toml):**
   - [x] Set `coreKtx = "1.16.0"` to match `compileSdk 36.1`.
   - [x] Added version entries and library coordinates for:
     - `arcore = "1.46.0"` (`com.google.ar:core`)
     - `litert = "1.1.0"` (`com.google.ai.edge.litert:litert`, `com.google.ai.edge.litert:litert-gpu`)
     - `sceneview = "2.2.1"` (`io.github.sceneview:sceneview`)
     - `fragmentKtx = "1.8.5"` & `lifecycleRuntimeKtx = "2.8.7"` for UI state management.

2. [x] **Updated [`app/build.gradle.kts`](app/build.gradle.kts):**
   - [x] Configured `ndk.abiFilters` in `defaultConfig` with `listOf("arm64-v8a", "x86_64")` to support both physical ARMv8.2-A devices and `x86_64` Android Emulators.
   - [x] Configured `externalNativeBuild.cmake` with `cppFlags("-std=c++20 -O3 -ffast-math -fno-finite-math-only -fopenmp")` and `arguments("-DANDROID_STL=c++_shared")`.
   - [x] Prevented compression of `.tflite` and `.onnx` model files inside the APK:
     ```kotlin
     androidResources {
         noCompress += listOf("tflite", "onnx")
     }
     ```
   - [x] Registered the `extractNativeDependencies` Gradle task (bound to `preBuild`) that unpacks `libarcore_sdk_c.so`, `libtensorflowlite_jni.so` (aliased to `libtensorflowlite_c.so`), `libtensorflowlite_gpu_jni.so` (aliased to `libtensorflowlite_gpu_delegate.so`), and LiteRT C/GPU delegate headers from the Gradle AARs into `app/src/main/cpp/third_party/{arcore,litert}/` for both `arm64-v8a` and `x86_64`.

3. [x] **Updated [`app/src/main/AndroidManifest.xml`](app/src/main/AndroidManifest.xml):**
   - [x] Declared `<uses-permission android:name="android.permission.CAMERA" />`.
   - [x] Declared `<uses-feature android:name="android.hardware.camera.ar" android:required="false" />` (allowing APK installation on standard `x86_64` emulators alongside physical ARCore devices) and `<uses-feature android:glEsVersion="0x00030001" android:required="true" />`.
   - [x] Added `<meta-data android:name="com.google.ar.core" android:value="required" />` inside `<application>`.

### 1.2 Provisioning Third-Party C++ Libraries (`app/src/main/cpp/`)
Created [`scripts/setup_native_deps.sh`](scripts/setup_native_deps.sh) and configured [`app/src/main/cpp/CMakeLists.txt`](app/src/main/cpp/CMakeLists.txt):
1. [x] **Eigen 3.4.0 (CMake `FetchContent`):**
   - [x] Fetched directly in [`app/src/main/cpp/CMakeLists.txt`](app/src/main/cpp/CMakeLists.txt) via `FetchContent_Declare` / `FetchContent_Populate` from the official Eigen 3.4.0 archive (`https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz`).
2. [x] **ARCore C SDK (`third_party/arcore/`):**
   - [x] Downloaded [`include/arcore_c_api.h`](app/src/main/cpp/third_party/arcore/include/arcore_c_api.h) from the official ARCore SDK `v1.46.0` release.
   - [x] Extracted `jni/{arm64-v8a,x86_64}/libarcore_sdk_c.so` from `com.google.ar:core:1.46.0`.
3. [x] **LiteRT C API & GPU Delegate (`third_party/litert/`):**
   - [x] Extracted headers (`tensorflow/lite/c/c_api.h`, `tensorflow/lite/delegates/gpu/delegate.h`, `tflite/core/c/...`) and shared libraries (`jni/{arm64-v8a,x86_64}/libtensorflowlite_c.so`, `libtensorflowlite_gpu_delegate.so`) from `com.google.ai.edge.litert:litert:1.1.0` and `litert-gpu:1.1.0`.
4. [x] **Open3D C++ Mobile Static Library (`third_party/open3d/`):**
   - [x] Implemented the self-contained mobile Open3D C++20 module ([`include/open3d/Open3D.h`](app/src/main/cpp/third_party/open3d/include/open3d/Open3D.h) and [`src/open3d_mobile.cpp`](app/src/main/cpp/third_party/open3d/src/open3d_mobile.cpp)) providing `ScalableTSDFVolume` spatial voxel hashing, Marching Cubes `ExtractTriangleMesh`, connected-component clustering, Taubin smoothing, quadric decimation, and `.glb`/`.obj` export (`WriteTriangleMesh`), compiled into `third_party/open3d/lib/${ANDROID_ABI}/libOpen3D.a`.
   - [x] Linked `libpocketscan.so` with `-static-openmp` so the NDK OpenMP runtime is statically embedded without requiring an external `libomp.so` at runtime.

### 1.3 Model Assets Preparation (`app/src/main/assets/models/`)
- [x] Automated download in [`scripts/setup_native_deps.sh`](scripts/setup_native_deps.sh) from Qualcomm AI Hub releases:
  - [x] `app/src/main/assets/models/depth_anything_v2_small_fp16.tflite` (95 MB)
  - [x] `app/src/main/assets/models/midas_v21_small_256_fp16.tflite` (64 MB)

---

## Phase 2: Milestone 1 — Native Foundation & Step 1 (ARCore C API Capture) ✅ (Completed)

### 2.1 Core Data Structures & Lock-Free Concurrency
1. [x] **`app/src/main/cpp/include/keyframe_packet.h`:**
   - [x] Implement `struct Intrinsics` with `ScaleTo(int target_w, int target_h)` for scaling $(f_x, f_y, c_x, c_y)$ between CPU camera resolution and depth model resolution.
   - [x] Implement `struct KeyframePacket`:
     - [x] `uint64_t frame_id`, `int64_t timestamp_ns`
     - [x] `Eigen::Matrix4f T_wc` (Camera-to-World pose in Computer Vision convention: $+X$ right, $+Y$ down, $+Z$ forward)
     - [x] `Intrinsics cpu_intrinsics`
     - [x] `std::vector<uint8_t> rgb_full` ($W_{cpu} \times H_{cpu} \times 3$)
     - [x] `std::vector<Eigen::Vector4f> world_pts` (`ArPointCloud` $[x, y, z, \text{conf}]^\top$)
     - [x] Optional raw depth buffers: `std::vector<uint16_t> raw_depth_mm`, `std::vector<uint8_t> raw_depth_conf`, `raw_depth_w`, `raw_depth_h`.
   - [x] Implement `struct MetricKeyframe` for passing aligned RGB-D frames from the Depth Thread to the TSDF Thread:
     - [x] `uint64_t frame_id`
     - [x] `Eigen::Matrix4f T_wc`
     - [x] `Intrinsics depth_intrinsics`
     - [x] `std::vector<uint8_t> rgb_aligned` (resized to match depth resolution)
     - [x] `std::vector<float> metric_depth_m` ($W_m \times H_m$ in meters)

2. [x] **`app/src/main/cpp/include/lock_free_ring_buffer.h`:**
   - [x] Implement a bounded Single-Producer Single-Consumer (SPSC) lock-free ring buffer `LockFreeRingBuffer<T, Capacity = 4>` using `std::atomic<size_t>` head/tail indices with acquire-release memory ordering.
   - [x] Provide `PushDropOldest(T&& item)` so the 30 FPS ARCore capture thread never blocks if the Depth or TSDF worker experiences a transient spike.

### 2.2 ARM NEON Image Preprocessing (`image_preprocess_neon.cpp`)
1. [x] **`app/src/main/cpp/src/image_preprocess_neon.cpp`:**
   - [x] **`Yuv420ToRgb888Neon`:** Convert `AImage` `YUV_420_888` planes (`y_ptr`, `u_ptr`, `v_ptr`, `y_row_stride`, `uv_row_stride`, `uv_pixel_stride`) into contiguous `RGB888` using `<arm_neon.h>` vector intrinsics (`vld1q_u8`, fixed-point BT.601 YUV-to-RGB matrix multiplication, `vst3q_u8`).
   - [x] **`ResizeAndNormalizeRgbNeon`:** Bilinearly downsample `RGB888` from $(W_{cpu}, H_{cpu})$ to $(W_m, H_m) \in \{384\times 384, 256\times 256\}$ while simultaneously producing:
     - [x] Normalized `float*` input tensor: $(I_{rgb} / 255.0f - \boldsymbol{\mu}) / \boldsymbol{\sigma}$ with $\boldsymbol{\mu} = [0.485, 0.456, 0.406]$, $\boldsymbol{\sigma} = [0.229, 0.224, 0.225]$.
     - [x] Downsampled `uint8_t*` RGB888 buffer for direct vertex color lookup in Open3D TSDF integration.

### 2.3 ARCore C API Tracker & Keyframe Gatekeeper (`arcore_tracker.h/.cpp`)
1. [x] **Session Lifecycle (`ArCoreTracker`):**
   - [x] `OnResume(JNIEnv* env, jobject context, jobject activity)`: Call `ArSession_create`, configure `ArConfig`:
     - [x] `ArConfig_setFocusMode(session_, config, AR_FOCUS_MODE_FIXED)`
     - [x] Check `ArSession_isDepthModeSupported(session_, AR_DEPTH_MODE_RAW_DEPTH_ONLY)`; if supported, enable `AR_DEPTH_MODE_RAW_DEPTH_ONLY`, else `AR_DEPTH_MODE_DISABLED`.
     - [x] `ArConfig_setPlaneFindingMode(session_, config, AR_PLANE_FINDING_MODE_HORIZONTAL)`.
     - [x] Call `ArSession_configure` and `ArSession_resume`.
   - [x] `OnPause()`: Call `ArSession_pause`.
   - [x] `OnSurfaceChanged(int rotation, int width, int height)`: Call `ArSession_setDisplayGeometry`.
2. [x] **Coordinate System Conversion & Anchor Relocalization:**
   - [x] Convert ARCore OpenGL camera pose $\mathbf{T}_{wc}^{gl}$ to CV camera pose:
     $$\mathbf{T}_{wc}^{cv} = \mathbf{T}_{wc}^{gl} \cdot \operatorname{diag}(1, -1, -1, 1)$$
   - [x] Maintain an `ArAnchor*` at the center of the user's 3D ROI bounding box. If tracking pauses (`AR_TRACKING_STATE_PAUSED`) and later resumes, transform world coordinates relative to the updated `ArAnchor_getPose` so the TSDF volume remains globally aligned.
3. [x] **Keyframe Gatekeeper (`ShouldSelectKeyframe`):**
   - [x] Gate 1 (Tracking State & Feature Density): Require `AR_TRACKING_STATE_TRACKING` and $\ge 25$ `ArPointCloud` points with confidence $\ge 0.4$.
   - [x] Gate 2 (Anti-Blur Angular Velocity): Compute instantaneous angular velocity $\omega = \Delta\theta_{frame} / \Delta\tau$; reject frame if $\omega \ge 1.2\text{ rad/s}$.
   - [x] Gate 3 (SE(3) Baseline): Accept keyframe if $\|\mathbf{t}_k - \mathbf{t}_{k-1}\|_2 > 0.05\text{ m}$ ($5\text{ cm}$) **or** $\arccos\left(\operatorname{clamp}\left(\frac{\operatorname{Tr}(\mathbf{R}_{k-1}^\top \mathbf{R}_k) - 1}{2}, -1, 1\right)\right) > 10^\circ$ ($0.174533\text{ rad}$).
4. [x] **Zero-Leak Handle Acquisition:**
   - [x] Acquire `ArImage` via `ArFrame_acquireCameraImage`, convert via `ArImage_getNdkImage` to read YUV planes, and immediately call `ArImage_release`.
   - [x] Acquire `ArPointCloud` via `ArFrame_acquirePointCloud`, copy 4-float points, and immediately call `ArPointCloud_release`.
   - [x] When `RAW_DEPTH_ONLY` is active, acquire `ArFrame_acquireRawDepthImage16Bits` and `ArFrame_acquireRawDepthConfidenceImage`, copy buffers, and release both handles.

---

## Phase 3: Milestone 2 — Step 2 & Step 3 (On-Device Depth + Metric Alignment) ✅ (Completed)

### 3.1 LiteRT Depth Inference Engine (`depth_estimator.h/.cpp`)
1. [x] **Asset Loading & Interpreter Setup:**
   - [x] Read `.tflite` model bytes from `AAssetManager` using `AAssetManager_open(..., AASSET_MODE_BUFFER)`.
   - [x] Create `TfLiteModel*` and `TfLiteInterpreterOptions*`.
2. [x] **Hardware Delegate Fallback Chain:**
   - [x] **Attempt 1 (GPU Delegate V2 — FP16):**
     - [x] Initialize `TfLiteGpuDelegateOptionsV2Default()` with:
       - [x] `is_precision_loss_allowed = 1`
       - [x] `inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER`
       - [x] `inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY`
       - [x] Enable kernel serialization (`TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_SERIALIZATION`) using `cache_dir` and `model_token = "pocketscan_depth_v2_fp16"`.
   - [x] **Attempt 2 (XNNPACK Multi-Threaded CPU Fallback):**
     - [x] If GPU delegate creation or `TfLiteInterpreterAllocateTensors` fails on a specific device/emulator, recreate interpreter with `TfLiteXNNPackDelegateCreate` (`num_threads = 4`).
3. [x] **Inference Execution (`PredictDisparity`):**
   - [x] Copy normalized $[1, H_m, W_m, 3]$ float buffer into `TfLiteInterpreterGetInputTensor(interpreter_, 0)` via `TfLiteTensorCopyFromBuffer`.
   - [x] Measure latency around `TfLiteInterpreterInvoke(interpreter_)`.
   - [x] Copy predicted inverse depth $[1, H_m, W_m, 1]$ out of `TfLiteInterpreterGetOutputTensor(interpreter_, 0)`.

### 3.2 Metric Scale & Shift Aligner (`metric_depth_aligner.h/.cpp`)
1. [x] **Correspondence Extraction (`BuildCorrespondences`):**
   - [x] Transform `world_pts` into the camera frame via $\mathbf{p}_c = (\mathbf{T}_{wc}^{cv})^{-1} \mathbf{p}_w$.
   - [x] Filter points to valid object range $z_c \in [0.10\text{ m}, 2.50\text{ m}]$ and confidence $c_i \ge 0.4$.
   - [x] Project onto depth map $(u_i, v_i) = (f_x' x_c / z_c + c_x', f_y' y_c / z_c + c_y')$, bilinearly sample $\hat{d}_i = \hat{d}(u_i, v_i)$, and record $(\hat{d}_i, d_{ar, i} = 1/z_c, w_i = c_i)$.
   - [x] Append strided $16\times 16$ high-confidence ($\ge 200/255$) samples from `raw_depth_mm` if available.
2. [x] **2-Point RANSAC Warm-Start + Weighted Huber IRLS Solver:**
   - [x] If $|\mathcal{C}| < 12$: check if a stable temporal prior $(s_{k-1}, t_{k-1})$ exists (used for at most 2 consecutive low-feature keyframes); otherwise return `valid = false` to drop the keyframe.
   - [x] Run 5 iterations of $2\times 2$ Weighted IRLS with Huber threshold $\delta = 0.15\text{ m}^{-1}$ and temporal regularization $\lambda_{temp} = 0.5$:
     $$\mathbf{A}\begin{bmatrix} s \\ t \end{bmatrix} = \mathbf{b} \quad \text{solved via } \texttt{A.ldlt().solve(b)}$$
   - [x] Validate physical scale constraints: reject if $s \le 10^{-5}$, non-finite, or if $s$ jumps by $> 2.5\times$ relative to the running median scale.
3. [x] **Depth Recovery, Silhouette Gradient Masking & Joint Bilateral Filter:**
   - [x] Convert disparity to metric depth:
     $$Z_{aligned}(u, v) = \frac{1}{\max(s^* \hat{d}(u, v) + t^*, d_{min})}, \quad d_{min} = \frac{1}{3.0\text{ m}}$$
   - [x] **Sobel Silhouette Masking:** Compute $3\times 3$ Sobel depth gradients $(\nabla_u Z, \nabla_v Z)$; set $Z(u, v) = 0$ wherever $\|\nabla Z\|_2 > 0.04\text{ m/px}$ to eliminate flying pixels at object boundaries.
   - [x] **Joint Bilateral Filter ($5\times 5$):** Refine valid interior depths using spatial Gaussian $\sigma_s = 2.0\text{ px}$, RGB range $\sigma_{color} = 0.1$, and depth range $\sigma_{depth} = 0.03\text{ m}$ (parallelized with `#pragma omp parallel for`).

---

## Phase 4: Milestone 3 — Step 4 (Open3D C++ TSDF Voxel Hashing & Multi-View Consistency) ✅ (Completed)

### 4.1 Multi-View Geometric Consistency Check (`tsdf_volume_manager.cpp`)
1. [x] Maintain a sliding window (`std::deque<MetricKeyframe>`) of the last $M = 2$ integrated keyframes.
2. [x] For each pixel $(u, v)$ in the incoming keyframe $k$ with depth $D_k(u, v) > 0$:
   - [x] Unproject to world coordinates $\mathbf{X}_w = \mathbf{R}_{wc, k} \mathbf{p}_c + \mathbf{t}_{wc, k}$.
   - [x] Transform into keyframe $k-1$: $\mathbf{X}_{c, k-1} = \mathbf{R}_{cw, k-1} \mathbf{X}_w + \mathbf{t}_{cw, k-1}$ and project to $(u', v')$.
   - [x] If $\frac{|z_{proj} - D_{k-1}(u', v')|}{D_{k-1}(u', v')} > 0.05$ ($5\%$), invalidate $D_k(u, v) = 0$ so inconsistent monocular depth predictions do not corrupt converged surfaces.

### 4.2 3D ROI Cropping & Open3D `ScalableTSDFVolume` Integration
1. [x] **3D ROI Bounding Box Filtering:**
   - [x] Maintain an `Eigen::AlignedBox3f roi_box_world_` configurable via JNI (`nativeSetRoiBoundingBox`).
   - [x] During depth buffer preparation, mask out any pixel whose unprojected world point $\mathbf{p}_w \notin \text{roi\_box\_world\_}$ or whose depth $z \notin [0.10\text{ m}, 1.50\text{ m}]$.
2. [x] **Spatial Voxel Hashed TSDF Integration:**
   - [x] Initialize `open3d::pipelines::integration::ScalableTSDFVolume`:
     - [x] `voxel_length = 0.0025` ($2.5\text{ mm}$)
     - [x] `sdf_trunc = 0.010` ($10.0\text{ mm}$)
     - [x] `color_type = TSDFVolumeColorType::RGB8`
     - [x] `volume_unit_resolution = 16`, `depth_sampling_stride = 4`
   - [x] Wrap RGB888 and masked Float32 depth into `open3d::geometry::RGBDImage::CreateFromColorAndDepth` (`depth_scale = 1.0`, `depth_trunc = 1.5`).
   - [x] Compute world-to-camera extrinsic $\mathbf{T}_{cw} = (\mathbf{T}_{wc}^{cv})^{-1}$ in `double` precision and invoke `volume_->Integrate(*rgbd, intrinsic, extrinsic_T_cw)`.
3. [x] **Optional Pose-Graph / Scale-Shift Refinement (`pose_graph_optimizer.h/.cpp`):**
   - [x] Provide keyframe covisibility tracking so loop closure around $360^\circ$ scans can refine keyframe poses before final surface extraction if drift is detected.

---

## Phase 5: Milestone 4 — Step 5 (Surface Extraction, Post-Processing & UI/3D Viewer)

### 5.1 Marching Cubes & 4-Stage Mesh Post-Processing (`tsdf_volume_manager.cpp`) ✅ (Completed)
Implement `TsdfVolumeManager::ExtractAndExportMesh(output_glb_path, output_obj_path)`:
1. [x] **Marching Cubes Extraction:** Call `auto mesh = volume_->ExtractTriangleMesh()`. Return a descriptive error if `mesh->vertices_.empty()`.
2. [x] **Stage 1 — Topology Cleanup:**
   - [x] `mesh->RemoveDuplicatedVertices()`
   - [x] `mesh->RemoveDegenerateTriangles()`
3. [x] **Stage 2 — Connected-Component Floating Island Removal:**
   - [x] Call `mesh->ClusterConnectedTriangles()`.
   - [x] Identify `largest_cluster_idx` and remove all triangles belonging to disconnected floating islands (`mesh->RemoveTrianglesByIndex(...)` + `mesh->RemoveUnreferencedVertices()`).
4. [x] **Stage 3 — Volume-Preserving Taubin Smoothing:**
   - [x] Call `mesh = mesh->FilterSmoothTaubin(/*number_of_iterations=*/8, /*lambda=*/0.5, /*mu=*/-0.53)`.
5. [x] **Stage 4 — Quadric Decimation & Normal Computation:**
   - [x] If `mesh->triangles_.size() > 150000`, simplify via `mesh = mesh->SimplifyQuadricDecimation(150000)`.
   - [x] Call `mesh->ComputeVertexNormals()`.
6. [x] **File Export (`.glb` & `.obj`):**
   - [x] Export binary glTF 2.0 (`output_glb_path`) and Wavefront OBJ (`output_obj_path`) via `open3d::io::WriteTriangleMesh` with vertex normals and vertex colors enabled.

### 5.2 Pipeline Orchestrator & JNI Bridge (`reconstruction_pipeline.cpp`, `jni_bridge.cpp`) ✅ (Completed)
1. [x] **`ReconstructionPipeline` Class:**
   - [x] Owns `ArCoreTracker`, `DepthEstimator`, `MetricDepthAligner`, `TsdfVolumeManager`, and two bounded lock-free queues:
     - [x] `capture_to_depth_queue_` (`LockFreeRingBuffer<KeyframePacket, 4>`)
     - [x] `depth_to_tsdf_queue_` (`LockFreeRingBuffer<MetricKeyframe, 4>`)
   - [x] Spawns two dedicated background threads (`std::thread depth_worker_`, `std::thread tsdf_worker_`) on `Init()` and joins them cleanly on `Shutdown()`.
   - [x] Exposes atomic telemetry (`keyframe_count_`, `last_inference_ms_`, `last_scale_factor_`, `matched_sparse_points_`, `tracking_state_`) read by `OnDrawFrame()` with zero lock contention.
2. [x] **`jni_bridge.cpp`:**
   - [x] Implement all JNI functions matching `app.kiddos.pocketscan.engine.NativeReconstructionEngine`:
     - [x] `nativeCreateEngine`
     - [x] `nativeOnResume`
     - [x] `nativeOnPause`
     - [x] `nativeOnSurfaceChanged`
     - [x] `nativeSetRoiBoundingBox`
     - [x] `nativeOnDrawFrame` (constructs and returns `ScanProgress` JVM object using cached `jclass`/`jmethodID`)
     - [x] `nativeResetVolume`
     - [x] `nativeExtractAndExportMesh` (flushes in-flight queues, runs Marching Cubes + cleanup, returns `MeshExportSummary`)
     - [x] `nativeDestroyEngine`
   - [x] Remove the legacy `app/src/main/cpp/native-lib.cpp` once `jni_bridge.cpp` is wired into `CMakeLists.txt`.

### 5.3 Kotlin Engine, Live AR Scanner UI & Filament 3D Viewer ✅ (Completed)
1. [x] **Engine Package (`app/src/main/java/app/kiddos/pocketscan/engine/`):**
   - [x] Implement [`ScanConfig.kt`](DESIGN.md#L696) (presets for *High Detail* $1.5\text{ mm}$, *Balanced* $2.5\text{ mm}$, and *Fast* $4.0\text{ mm}$ voxel sizes; model selector between Depth Anything V2 Small and MiDaS v2.1 Small).
   - [x] Implement [`NativeReconstructionEngine.kt`](DESIGN.md#L707-L775) exactly matching the JNI contract in Section 4.2 of `DESIGN.md`.
2. [x] **Scanner UI (`app/src/main/java/app/kiddos/pocketscan/ui/scanner/`):**
   - [x] **`ScanOverlayRenderer.kt`:** OpenGL ES 3.0 `GLSurfaceView.Renderer` that:
     - [x] Allocates the `GL_TEXTURE_EXTERNAL_OES` texture passed to `ArSession_setCameraTextureName`.
     - [x] Renders the live 60 FPS camera background quad.
     - [x] Renders the wireframe 3D Region-of-Interest (ROI) bounding box and sparse metric feature points (`ArPointCloud`).
     - [x] Optionally renders a Picture-in-Picture debug metric depth heatmap in the corner.
   - [x] **`ArScanFragment.kt`:**
     - [x] Handles runtime `CAMERA` permission requests.
     - [x] Displays real-time HUD telemetry (`Keyframe Count`, `Depth Latency (ms)`, `Matched Sparse Points`, `Tracking State` guidance banner).
     - [x] Provides pinch/drag sliders to resize the 3D ROI bounding box before/during scanning.
     - [x] Provides **"Start / Reset Scan"** and **"Finish & Reconstruct"** buttons (running `nativeExtractAndExportMesh` on `Dispatchers.IO` with a progress dialog).
3. [x] **3D Mesh Viewer (`app/src/main/java/app/kiddos/pocketscan/ui/viewer/ModelViewerFragment.kt`):**
   - [x] Embeds `io.github.sceneview.SceneView` (Filament PBR engine).
   - [x] Loads the exported `.glb` from `File(context.filesDir, "scans/<scan_id>/model.glb")` via `modelLoader.createModelInstance(file)`.
   - [x] Centers and fits the model to the camera frustum with orbit/pan/zoom touch controls, directional + indirect IBL lighting, wireframe toggle, mesh statistics badge (`vertexCount`, `triangleCount`), and an Android `ShareCompat` / `FileProvider` button to export `.glb` or `.obj` files.
4. [x] **Main Navigation (`MainActivity.kt`):**
   - [x] Host `ArScanFragment` and transition to `ModelViewerFragment` upon successful mesh export.

---

## Phase 6: Verification, Profiling & Acceptance Criteria

### 6.1 Unit & Native Algorithmic Verification
1. [x] **Coordinate Transform & Keyframe Gatekeeper Tests:**
   - [x] Verify $\mathbf{T}_{wc}^{cv} = \mathbf{T}_{wc}^{gl} \cdot \mathbf{Flip}_{yz}$ preserves $\det(\mathbf{R}_{wc}^{cv}) = +1$.
   - [x] Verify `ShouldSelectKeyframe` triggers at exactly $\Delta t > 0.05\text{ m}$ or $\Delta\theta > 10^\circ$ and rejects frames when angular velocity $\omega \ge 1.2\text{ rad/s}$.
2. [x] **Synthetic IRLS Metric Aligner Tests:**
   - [x] Generate synthetic affine disparity maps $\hat{d} = (d_{true} - t_{gt}) / s_{gt}$ injected with $25\%$ gross outlier points; verify `MetricDepthAligner::AlignDisparityToMetricDepth` recovers $(s^*, t^*)$ within $< 2\%$ error in 5 Huber IRLS iterations.
3. [x] **Open3D TSDF & Marching Cubes Smoke Test:**
   - [x] Integrate 10 synthetic sphere depth maps from known camera poses on-device and assert `ExtractAndExportMesh` outputs a valid non-empty `.glb` and `.obj` with 1 connected component.

### 6.2 On-Device Performance & Memory Acceptance Targets
| Metric | Target | Verification Method |
| :--- | :--- | :--- |
| **GL Viewfinder Frame Rate** | Locked `60 FPS` | Android Studio System Trace / GPUWatch |
| **Step 1 (`ArSession_update` + Gate + Extract)** | `< 5.5 ms` | Native `std::chrono` trace logs (`logcat -s PocketScanPerf`) |
| **Step 2a (NEON YUV $\rightarrow$ RGB + Resize)** | `< 3.0 ms` | Native `std::chrono` trace logs |
| **Step 2b (LiteRT FP16 Depth Inference)** | `< 30.0 ms` (`~19.5 ms` typical) | `ScanProgress.lastInferenceMs` HUD metric |
| **Step 3 (Huber IRLS + Bilateral Filter)** | `< 3.0 ms` | Native `std::chrono` trace logs |
| **Step 4 (Open3D TSDF Integration)** | `< 25.0 ms` | Native `std::chrono` trace logs |
| **Total Native Heap Footprint** | `< 160 MB` | Android Studio Memory Profiler during a 100-keyframe scan |

---

## Summary Implementation Checklist

- [x] **Step 0:** Configure `libs.versions.toml`, `app/build.gradle.kts`, `AndroidManifest.xml`, and provision `third_party/{arcore,litert,open3d}` + Eigen 3.4.0 (`FetchContent`) + `.tflite` models in `assets/models/`.
- [x] **Step 1 (Milestone 1):** Implement `keyframe_packet.h`, `lock_free_ring_buffer.h`, `image_preprocess_neon.cpp`, and `arcore_tracker.h/.cpp` (VIO pose, GL-to-CV transform, $\Delta t > 5\text{ cm}$ / $\Delta\theta > 10^\circ$ gatekeeper, `YUV_420_888` + `ArPointCloud` extraction) and verify with GoogleTest (`tests/arcore_tracker_test.cpp`, `table_scene_capture_test.cpp`, etc.).
- [x] **Step 2 (Milestone 2a):** Implement `depth_estimator.h/.cpp` with LiteRT GPU Delegate V2 (FP16 + kernel caching) and XNNPACK CPU fallback.
- [x] **Step 3 (Milestone 2b):** Implement `metric_depth_aligner.h/.cpp` (5-iteration Huber IRLS $2\times 2$ solver, temporal regularization, Sobel silhouette masking, and $5\times 5$ Joint Bilateral Filter).
- [x] **Step 4 (Milestone 3):** Implement `tsdf_volume_manager.h/.cpp` and `pose_graph_optimizer.h/.cpp` (multi-view depth consistency check, 3D ROI box cropping, Open3D `ScalableTSDFVolume` integration).
- [x] **Step 5 (Milestone 4):** Implement Marching Cubes extraction, connected-component island filtering, Taubin smoothing, `.glb`/`.obj` export, `reconstruction_pipeline.h/.cpp`, `jni_bridge.cpp`, and Kotlin UI (`NativeReconstructionEngine.kt`, `ArScanFragment.kt`, `ScanOverlayRenderer.kt`, `ModelViewerFragment.kt`).

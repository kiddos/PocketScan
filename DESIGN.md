# PocketScan — On-Device 3D Object Reconstruction System Design

**Package:** `app.kiddos.pocketscan`  
**Platform:** Android (Min SDK 30 / Android 11, Target SDK 36)  
**Core Stack:** Kotlin, Android NDK (C++20), ARCore C API, LiteRT (TFLite) / ONNX Runtime C++, Eigen3, Open3D C++, g2o, Filament / SceneView

---

## 1. Executive Summary & Architectural Vision

**PocketScan** is a real-time, on-device 3D object reconstruction application for Android that transforms a monocular smartphone camera stream into a metric-accurate, vertex-colored/textured 3D triangle mesh (`.glb` / `.obj`) without relying on cloud processing or dedicated LiDAR/ToF hardware.

### 1.1 Key Technical Challenges & Solutions
1. **Pose Drift & Real-Time Odometry:** Handled via the native **ARCore NDK C API** (`arcore_c_api.h`), leveraging tightly-coupled Visual-Inertial Odometry (VIO) at 30/60 Hz and optional pose-graph refinement (**g2o**).
2. **Coarse Native Depth Maps:** ARCore's default Depth API produces low-resolution, overly smoothed depth maps that wash out fine object geometry. PocketScan runs a lightweight monocular depth estimation network (**Depth Anything V2 Small** or **MiDaS v2.1 Small** in FP16) on the mobile GPU/NPU via **LiteRT (TFLite) / ONNX Runtime** in `< 30 ms` per keyframe.
3. **Monocular Scale & Shift Ambiguity:** Neural monocular depth models output affine-invariant inverse depth (disparity). PocketScan resolves true metric scale and shift per keyframe by solving a robust weighted least-squares (IRLS / RANSAC) system against ARCore's metric 3D feature point cloud (`ArPointCloud`) and high-confidence raw depth anchors, reinforced by multi-view consistency inspired by **DROID-SLAM** and **COLMAP**.
4. **Real-Time Volumetric Fusion:** Dense 3D grids scale cubically ($O(N^3)$) and quickly exhaust mobile RAM. PocketScan integrates posed, metric-aligned RGB-D keyframes into a **Spatial Voxel Hashed Truncated Signed Distance Field (TSDF)** powered by **Open3D C++** (`ScalableTSDFVolume` / `VoxelBlockGrid`) across JNI.
5. **On-Device Surface Extraction & Rendering:** Upon scan completion, **Marching Cubes** extracts the zero-level iso-surface directly from the TSDF volume, followed by connected-component filtering, Taubin smoothing, and export to `.glb` / `.obj` for interactive PBR inspection in **SceneView / Filament**.

### 1.2 Inspiration from Reference Projects
| Reference Project | Architectural Concepts Adopted in PocketScan |
| :--- | :--- |
| **[COLMAP](https://github.com/colmap/colmap)** | Pinhole/radial camera intrinsic conventions, geometric multi-view depth consistency checks across neighboring keyframes, and silhouette/normal-based outlier filtering prior to volumetric fusion. |
| **[g2o](https://github.com/RainerKuemmerle/g2o)** | Sparse pose-graph and joint scale-shift factor optimization (`Sim(3)` / `SE(3)` + affine depth parameters) to enforce global consistency when looping around a 360° object scan. |
| **[DROID-SLAM](https://github.com/princeton-vl/droid-slam)** | Keyframe graph topology, covisibility-driven keyframe selection, and damped least-squares alignment between predicted dense inverse depth and metric geometric constraints. |
| **[Awesome-3D-Reconstruction](https://github.com/PolySummit/Awesome-3D-Reconstruction-and-Generation)** | Modern hybrid reconstruction paradigm combining strong monocular depth foundation priors with classical real-time TSDF volumetric fusion. |

---

## 2. System Architecture & Threading Model

To keep the camera viewfinder locked at 60 FPS while executing neural depth inference and volumetric TSDF integration in the background, the system decouples capture, inference, and spatial fusion into dedicated native worker threads connected via bounded lock-free queues.

### 2.1 High-Level Pipeline Diagram

```mermaid
flowchart TD
    subgraph UI_GL["UI & OpenGL Render Thread (60 FPS)"]
        CAM["Camera Stream & GL Preview"]
        OVERLAY["Live AR Overlay (3D ROI Box, Point Cloud, Coverage UI)"]
        VIEWER["SceneView / Filament 3D Mesh Viewer (.glb / .obj)"]
    end

    subgraph AR_THREAD["Step 1: ARCore Capture & Gatekeeper (30 FPS, C++)"]
        ARCORE["ArSession_update() (VIO Pose + Intrinsics)"]
        GATE{"Keyframe Gatekeeper\nΔt > 5 cm OR Δθ > 10°\n& Blur Score OK?"}
        EXTRACT["Acquire AImage (YUV_420_888),\n4x4 Pose T_wc, ArPointCloud,\nArRawDepth (Optional)"]
    end

    subgraph DEPTH_THREAD["Step 2 & 3: Depth Inference & Metric Alignment Worker (C++)"]
        PREPROC["NEON SIMD YUV -> RGB888\nResize (256x256 or 384x384) & Normalize"]
        INFER["LiteRT / ONNX Runtime (FP16)\nDepth Anything V2 Small / MiDaS v2.1\n(GPU Delegate / QNN / NNAPI, < 30ms)"]
        ALIGN["Step 3: Metric Scale & Shift Alignment\nHuber IRLS / RANSAC vs. ArPointCloud\n+ Joint Bilateral Edge Filter"]
    end

    subgraph TSDF_THREAD["Step 4: Volumetric Integration Worker (Open3D C++)"]
        POSE_OPT["Optional g2o Scale & Pose-Graph Refinement"]
        TSDF["Open3D ScalableTSDFVolume\nSpatial Voxel Hashing (2-4mm voxels)\nProjective TSDF + RGB Accumulation"]
    end

    subgraph EXPORT_THREAD["Step 5: Surface Extraction & Export Worker (C++)"]
        MC["Marching Cubes Iso-Surface Extraction (TSDF = 0)"]
        CLEAN["Post-Processing:\nIsland Removal + Taubin Smoothing + QEM Decimation"]
        IO["Serializer: Write .glb / .obj\nto context.filesDir/scans/"]
    end

    CAM --> ARCORE
    ARCORE --> GATE
    GATE -- "No (Drop Frame)" --> OVERLAY
    GATE -- "Yes (Accept Keyframe)" --> EXTRACT
    EXTRACT -- "SPSC RingBuffer (Max 4 Frames)" --> PREPROC
    PREPROC --> INFER
    INFER --> ALIGN
    ALIGN -- "Posed Metric RGB-D Frame" --> POSE_OPT
    POSE_OPT --> TSDF
    TSDF -. "Live Sparse Voxel / Point Preview" .-> OVERLAY
    TSDF -- "User Taps 'Finish Scan'" --> MC
    MC --> CLEAN
    CLEAN --> IO
    IO --> VIEWER
```

### 2.2 End-to-End Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant UI as MainActivity / GL Renderer
    participant AR as Native ArCoreTracker
    participant Depth as Native DepthEstimator & Aligner
    participant TSDF as Native TsdfVolumeManager (Open3D)
    participant Exporter as Native MeshExporter

    User->>UI: Start Scan & Position 3D Bounding Box
    UI->>AR: nativeStartScan(roiCenter, roiExtents)
    loop Every Camera Frame (30 FPS)
        UI->>AR: nativeOnDrawFrame(glTextureId)
        AR->>AR: ArSession_update() & Check Tracking State
        AR->>AR: Compute SE(3) delta (Δt, Δθ) from last Keyframe
        alt Δt > 0.05m OR Δθ > 10°
            AR->>AR: Extract T_wc, K, YUV_420_888, ArPointCloud
            AR->>Depth: Enqueue KeyframePacket (Lock-Free Queue)
            Depth->>Depth: NEON YUV->RGB & Resize (384x384)
            Depth->>Depth: Run FP16 Depth Model (< 30ms on GPU/NPU)
            Depth->>Depth: Solve IRLS Scale (s) & Shift (t) from ArPointCloud
            Depth->>TSDF: Enqueue MetricKeyframe (RGB + Float32 Depth + T_wc)
            TSDF->>TSDF: Crop to ROI Box & Integrate into Voxel Hash Table
            TSDF-->>UI: Update Keyframe Count & Voxel Coverage Feedback
        end
    end
    User->>UI: Tap "Finish & Reconstruct"
    UI->>TSDF: nativeExtractAndExportMesh(outputPathGlb, outputPathObj)
    TSDF->>Exporter: Run Marching Cubes on TSDF Volume
    Exporter->>Exporter: Filter Floating Islands & Taubin Smooth
    Exporter->>Exporter: Write .glb / .obj to Internal Storage
    Exporter-->>UI: Return MeshStats (vertexCount, triangleCount, filePath)
    UI->>UI: Load .glb in SceneView / Filament Viewer
```

---

## 3. Detailed Pipeline Design

### Step 1: Real-Time Capture & Tracking via ARCore C API

#### 3.1.1 ARCore Native Configuration
PocketScan links directly against `libarcore_sdk_c.so` in C++ to avoid JNI marshaling overhead on high-frequency camera frames and point clouds.
- **Session Configuration (`ArConfig`):**
  - `ArConfig_setFocusMode(session, config, AR_FOCUS_MODE_FIXED)`: Locks camera focus at infinity/hyper-focal distance so intrinsic focal lengths $(f_x, f_y)$ remain constant throughout the scan.
  - `ArConfig_setDepthMode(session, config, AR_DEPTH_MODE_RAW_DEPTH_ONLY)` (if supported by device, else `AR_DEPTH_MODE_DISABLED`): Enables raw metric depth anchors with per-pixel confidence values without paying the cost of ARCore's dense depth smoothing.
  - `ArConfig_setPlaneFindingMode(session, config, AR_PLANE_FINDING_MODE_HORIZONTAL)`: Detects the tabletop/floor plane so the app can automatically anchor a 3D Region-of-Interest (ROI) bounding box around the target object.

#### 3.1.2 Coordinate System Convention
ARCore uses an **OpenGL right-handed coordinate frame** for camera space ($+X$ right, $+Y$ up, $-Z$ looking along the optical axis), whereas **Open3D, COLMAP, and OpenCV** use a **Computer Vision right-handed coordinate frame** ($+X$ right, $+Y$ down, $+Z$ looking forward along the optical axis).

Every camera-to-world pose matrix $\mathbf{T}_{wc}^{gl} \in SE(3)$ returned by `ArCamera_getDisplayOrientedPose` or `ArCamera_getPose` is converted once at capture time:

$$\mathbf{T}_{wc}^{cv} = \mathbf{T}_{wc}^{gl} \cdot \mathbf{Flip}_{yz}, \quad \text{where } \mathbf{Flip}_{yz} = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & -1 & 0 & 0 \\ 0 & 0 & -1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

#### 3.1.3 Keyframe Selection Strategy
Processing every 30 FPS frame is redundant, induces motion blur, and saturates the GPU/NPU and TSDF integration thread. A candidate frame $k$ is selected as a new keyframe relative to the previous accepted keyframe $k-1$ if and only if:

1. **Tracking Quality Gate:**
   - `ArCamera_getTrackingState()` equals `AR_TRACKING_STATE_TRACKING`.
   - Sufficient metric feature points are visible (`num_valid_points >= 25` with confidence $\ge 0.4$).
2. **Spatial Motion Gate ($\Delta t > 5\text{ cm}$ or $\Delta \theta > 10^\circ$):**
   Let $\mathbf{T}_{k-1} = [\mathbf{R}_{k-1} \mid \mathbf{t}_{k-1}]$ and $\mathbf{T}_k = [\mathbf{R}_k \mid \mathbf{t}_k]$ be the camera-to-world poses in meters:
   - **Euclidean Translation Distance:**
     $$\Delta t = \|\mathbf{t}_k - \mathbf{t}_{k-1}\|_2 > 0.05\text{ m}$$
   - **Geodesic Rotation Angle on $SO(3)$:**
     $$\mathbf{R}_{rel} = \mathbf{R}_{k-1}^\top \mathbf{R}_k$$
     $$\Delta \theta = \arccos\left(\text{clamp}\left(\frac{\text{Tr}(\mathbf{R}_{rel}) - 1}{2}, -1.0, 1.0\right)\right) > 10^\circ \left(\frac{\pi}{18}\text{ rad} \approx 0.17453\text{ rad}\right)$$
3. **Anti-Blur Gate:**
   - Instantaneous frame-to-frame rotational velocity $\omega = \Delta\theta_{frame} / \Delta\tau < 1.2\text{ rad/s}$ to avoid capturing motion-blurred images during fast hand sweeps.

#### 3.1.4 Per-Keyframe Extracted Data Structure (`KeyframePacket`)
When the gatekeeper triggers, it extracts:
- **Camera Pose:** $4\times 4$ `Eigen::Matrix4f` ($\mathbf{T}_{wc}^{cv}$).
- **Camera Intrinsics:** `ArCamera_getImageIntrinsics` provides $(f_x, f_y, c_x, c_y)$ for the CPU image dimensions $(W_{cpu}, H_{cpu})$.
- **CPU Image (`YUV_420_888`):** Acquired via `ArFrame_acquireCameraImage(session, frame, &ar_image)` and converted via `ArImage_getNdkImage(ar_image, &ndk_image)` to copy the Y, U, and V planes (with row and pixel strides) before immediately releasing the `ArImage` handle back to ARCore.
- **Metric 3D Point Cloud:** Acquired via `ArFrame_acquirePointCloud(session, frame, &point_cloud)`, storing an array of $(x, y, z, c)$ tuples in world space.

```cpp
// app/src/main/cpp/include/keyframe_packet.h
#pragma once
#include <Eigen/Dense>
#include <vector>
#include <cstdint>

namespace pocketscan {

struct Intrinsics {
    float fx, fy, cx, cy;
    int width, height;

    Intrinsics ScaleTo(int target_w, int target_h) const {
        const float sx = static_cast<float>(target_w) / static_cast<float>(width);
        const float sy = static_cast<float>(target_h) / static_cast<float>(height);
        return {fx * sx, fy * sy, cx * sx, cy * sy, target_w, target_h};
    }
};

struct KeyframePacket {
    uint64_t frame_id;
    int64_t timestamp_ns;
    Eigen::Matrix4f T_wc;                   // Camera-to-World in CV convention (+X right, +Y down, +Z forward)
    Intrinsics cpu_intrinsics;              // Intrinsics for the raw CPU image
    std::vector<uint8_t> rgb_full;          // W_cpu x H_cpu x 3 RGB888 image (for vertex color integration)
    std::vector<Eigen::Vector4f> world_pts; // ARCore sparse 3D points (x, y, z, confidence)
    
    // Optional ARCore Raw Depth anchor data (16-bit millimeters + 8-bit confidence)
    std::vector<uint16_t> raw_depth_mm;
    std::vector<uint8_t> raw_depth_conf;
    int raw_depth_w = 0;
    int raw_depth_h = 0;
};

} // namespace pocketscan
```

```cpp
// Keyframe Gatekeeper check inside ArCoreTracker::ShouldSelectKeyframe()
bool ArCoreTracker::ShouldSelectKeyframe(const Eigen::Matrix4f& T_wc_curr) const {
    if (!has_previous_keyframe_) return true;

    const Eigen::Vector3f t_prev = last_keyframe_T_wc_.block<3, 1>(0, 3);
    const Eigen::Vector3f t_curr = T_wc_curr.block<3, 1>(0, 3);
    const float translation_dist = (t_curr - t_prev).norm();
    if (translation_dist > 0.05f) { // > 5 cm
        return true;
    }

    const Eigen::Matrix3f R_prev = last_keyframe_T_wc_.block<3, 3>(0, 0);
    const Eigen::Matrix3f R_curr = T_wc_curr.block<3, 3>(0, 0);
    const Eigen::Matrix3f R_rel = R_prev.transpose() * R_curr;
    const float trace_val = std::clamp((R_rel.trace() - 1.0f) * 0.5f, -1.0f, 1.0f);
    const float angle_rad = std::acos(trace_val);

    constexpr float kTenDegreesRad = 10.0f * static_cast<float>(M_PI) / 180.0f; // ~0.174533f
    return angle_rad > kTenDegreesRad;
}
```

---

### Step 2: On-Device Depth Estimation (LiteRT / ONNX Runtime)

#### 3.2.1 Model Choice & Comparison
PocketScan supports two interchangeable monocular relative depth models packaged in `app/src/main/assets/models/`:

| Model | Format & Precision | Input Tensor Shape | Output Tensor Shape | Output Semantics | Typical Latency (Snapdragon 8 Gen 2/3 GPU) | Pros / Trade-offs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Depth Anything V2 Small** (Primary) | `.tflite` / `.onnx` (FP16 quantized) | $[1, 384, 384, 3]$ (NHWC) or $[1, 256, 256, 3]$ | $[1, 384, 384, 1]$ | Affine-invariant inverse depth (disparity $\hat{d}$) | **16 – 24 ms** | Crisp object boundaries, strong generalization on specular/textureless objects, minimal flying pixels. |
| **MiDaS v2.1 Small** (Fallback) | `.tflite` (FP16 quantized) | $[1, 256, 256, 3]$ (NHWC) | $[1, 256, 256, 1]$ | Affine-invariant inverse depth (disparity $\hat{d}$) | **8 – 13 ms** | Ultra-lightweight (`~16 MB`), ideal for mid-range SoCs to guarantee `< 30 ms` budget. |

#### 3.2.2 Fast Image Preprocessing (YUV_420_888 to Normalized Float Tensor)
To keep preprocessing under `2.5 ms`:
1. Convert `YUV_420_888` to packed `RGB888` using **ARM NEON intrinsics** (`libyuv::Android420ToRGB24`).
2. Bilinearly downsample the RGB image to model resolution $(W_m, H_m) \in \{256\times 256, 384\times 384\}$ and apply ImageNet normalization in a single fused loop:
   $$I_{norm}(u, v, c) = \frac{I_{rgb}(u, v, c) / 255.0 - \mu_c}{\sigma_c}$$
   where $\boldsymbol{\mu} = [0.485, 0.456, 0.406]$ and $\boldsymbol{\sigma} = [0.229, 0.224, 0.225]$.

#### 3.2.3 Execution via LiteRT (TFLite C++ API) with GPU / QNN Delegate
The `DepthEstimator` C++ class initializes the LiteRT interpreter on the dedicated inference worker thread:
1. **Primary Delegate — LiteRT GPU Delegate V2 (`TfLiteGpuDelegateV2Create`):**
   - Configured with `is_precision_loss_allowed = 1` (enables FP16 execution on Adreno/Mali shaders/OpenCL), `inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER`, and `inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY`.
   - Model serialization caching enabled (`serialization_dir = context.codeCacheDir`) to eliminate OpenCL kernel compilation stalls on subsequent app launches.
2. **Secondary Delegate — Qualcomm QNN / NNAPI Delegate:**
   - Used on supported Snapdragon NPU targets when configured, freeing the GPU entirely for rendering and OpenCL/CPU TSDF fusion.
3. **Fallback — XNNPACK Multi-Threaded CPU (4 Big/Prime cores):**
   - Configured with `TfLiteXNNPackDelegateOptions` (`num_threads = 4`).

```cpp
// app/src/main/cpp/src/depth_estimator.cpp (Excerpt)
bool DepthEstimator::Initialize(AAssetManager* asset_mgr, const std::string& model_asset_path,
                                const std::string& cache_dir) {
    model_buffer_ = LoadAssetIntoBuffer(asset_mgr, model_asset_path);
    model_ = TfLiteModelCreate(model_buffer_.data(), model_buffer_.size());
    TfLiteInterpreterOptions* options = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(options, 4);

    // Configure GPU Delegate with FP16 precision and kernel caching
    TfLiteGpuDelegateOptionsV2 gpu_opts = TfLiteGpuDelegateOptionsV2Default();
    gpu_opts.is_precision_loss_allowed = 1; // FP16
    gpu_opts.inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER;
    gpu_opts.inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY;
    gpu_opts.experimental_flags |= TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT;
    if (!cache_dir.empty()) {
        gpu_opts.experimental_flags |= TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_SERIALIZATION;
        gpu_opts.serialization_dir = cache_dir.c_str();
        gpu_opts.model_token = "pocketscan_depth_v2_fp16";
    }

    gpu_delegate_ = TfLiteGpuDelegateV2Create(&gpu_opts);
    TfLiteInterpreterOptionsAddDelegate(options, gpu_delegate_);

    interpreter_ = TfLiteInterpreterCreate(model_, options);
    TfLiteInterpreterOptionsDelete(options);
    return TfLiteInterpreterAllocateTensors(interpreter_) == kTfLiteOk;
}
```

---

### Step 3: Depth Metric Alignment (Fixing Scale & Shift Ambiguity)

#### 3.3.1 Mathematical Formulation
Both **Depth Anything V2** and **MiDaS** are trained with scale- and shift-invariant losses in **inverse depth (disparity) space**. Let $\hat{d}(u, v) \in \mathbb{R}_{\ge 0}$ be the raw single-channel output of the neural network at pixel $(u, v)$. Its relationship to true metric depth $z_{metric}(u, v)$ (in meters) is governed by an affine transformation in inverse depth space:

$$d_{metric}(u, v) \triangleq \frac{1}{z_{metric}(u, v)} = s \cdot \hat{d}(u, v) + t$$

where:
- $s > 0$ is the **scale factor** ($\text{m}^{-1}$),
- $t \in \mathbb{R}$ is the **shift offset** ($\text{m}^{-1}$).

Once optimal parameters $(s^*, t^*)$ are estimated for keyframe $k$, the dense metric depth map $Z_{aligned}(u, v)$ is recovered via:

$$Z_{aligned}(u, v) = \frac{1}{\max\left(s^* \cdot \hat{d}(u, v) + t^*, d_{min}\right)}$$

where $d_{min} = \frac{1}{z_{max}}$ (e.g., $z_{max} = 3.0\text{ m} \implies d_{min} = 0.333\text{ m}^{-1}$) prevents division by zero or negative depths in the background sky/walls.

#### 3.3.2 Building the Metric Reference Correspondence Set $\mathcal{C}$
For each keyframe $k$, we collect sparse metric depth samples $\mathcal{C} = \{(u_i, v_i, d_{ar, i}, w_i)\}_{i=1}^{N}$ from two complementary ARCore sources:

1. **ARCore 3D Feature Points (`ArPointCloud`):**
   For each 3D world point $\mathbf{p}_w = [x_w, y_w, z_w, 1]^\top$ with confidence $c_i \ge 0.4$:
   - Transform into the current CV camera coordinate frame:
     $$\mathbf{p}_c = [x_c, y_c, z_c, 1]^\top = \left(\mathbf{T}_{wc}^{cv}\right)^{-1} \mathbf{p}_w$$
   - Reject points behind or too close/far from the camera ($z_c \notin [0.10\text{ m}, 2.50\text{ m}]$).
   - Project onto the depth network resolution $(W_m, H_m)$ using scaled intrinsics $(f_x', f_y', c_x', c_y')$:
     $$u_i = \frac{f_x' \cdot x_c}{z_c} + c_x', \quad v_i = \frac{f_y' \cdot y_c}{z_c} + c_y'$$
   - If $(u_i, v_i) \in [0, W_m - 1] \times [0, H_m - 1]$, bilinearly sample the predicted disparity $\hat{d}_i = \hat{d}(u_i, v_i)$ and record target metric inverse depth $d_{ar, i} = 1 / z_c$ with weight $w_i = c_i$.

2. **ARCore Raw Depth 16-bit Anchors (When Available):**
   Sample high-confidence pixels ($\text{confidence} \ge 200 / 255$) on a $16\times 16$ strided grid from `ArFrame_acquireRawDepthImage16Bits`, converting millimeters to meters ($z_{raw} = \text{depth\_mm} \times 10^{-3}$) and adding $(\hat{d}_i, 1/z_{raw}, w_i)$ to $\mathcal{C}$.

#### 3.3.3 Robust IRLS (Huber / Cauchy) & RANSAC $2\times 2$ Solver
Because `ArPointCloud` occasionally contains noisy feature triangulations or points on specular reflections, ordinary least squares (OLS) can be skewed by outliers. We solve the weighted robust regression problem using **Iteratively Reweighted Least Squares (IRLS)** with a Huber loss $\rho_\delta(\cdot)$ (warm-started by a 2-point RANSAC pass or median scale/shift initialization):

$$\min_{s, t} \sum_{i=1}^{N} w_i \, \rho_\delta\left(s \cdot \hat{d}_i + t - d_{ar, i}\right) + \lambda_{temp} \left[(s - s_{k-1})^2 + (t - t_{k-1})^2\right]$$

At each IRLS iteration (3–5 iterations total, taking `< 0.1 ms` in Eigen), we solve the $2\times 2$ normal equation $\mathbf{A} \mathbf{x} = \mathbf{b}$ where $\mathbf{x} = [s, t]^\top$:

$$\begin{bmatrix} \sum \tilde{w}_i \hat{d}_i^2 + \lambda_{temp} & \sum \tilde{w}_i \hat{d}_i \\ \sum \tilde{w}_i \hat{d}_i & \sum \tilde{w}_i + \lambda_{temp} \end{bmatrix} \begin{bmatrix} s \\ t \end{bmatrix} = \begin{bmatrix} \sum \tilde{w}_i \hat{d}_i d_{ar, i} + \lambda_{temp} s_{k-1} \\ \sum \tilde{w}_i d_{ar, i} + \lambda_{temp} t_{k-1} \end{bmatrix}$$

where $\tilde{w}_i = w_i \cdot \psi_{Huber}(r_i)$ is the combined confidence and Huber residual weight, and $\lambda_{temp}$ is a weak temporal prior preventing abrupt scale flickering between consecutive keyframes.

#### 3.3.4 Edge-Preserving Filtering & Silhouette Masking
Monocular depth networks can produce smooth interpolation ramps across sharp depth discontinuities (object silhouettes), which manifest as "flying pixels" or comet tails in 3D reconstructions. Before passing $Z_{aligned}$ to Step 4:
1. **Depth Gradient Silhouette Masking:** Compute Sobel gradients $(\nabla_u Z, \nabla_v Z)$. Any pixel where $\sqrt{(\nabla_u Z)^2 + (\nabla_v Z)^2} > \tau_{edge}$ (e.g., $0.04\text{ m/px}$) is marked invalid ($Z(u, v) = 0$) so the TSDF integrator skips boundary transition pixels.
2. **Joint Bilateral Filter ($5\times 5$):** Smooths high-frequency quantization noise in $Z_{aligned}$ guided by the RGB image edges.

```cpp
// app/src/main/cpp/src/metric_depth_aligner.cpp
#include "metric_depth_aligner.h"
#include <Eigen/Cholesky>
#include <cmath>

namespace pocketscan {

ScaleShiftResult MetricDepthAligner::AlignDisparityToMetricDepth(
    const float* pred_disparity,
    int width,
    int height,
    const Intrinsics& scaled_K,
    const Eigen::Matrix4f& T_wc,
    const std::vector<Eigen::Vector4f>& world_points,
    float* out_metric_depth) {

    const Eigen::Matrix4f T_cw = T_wc.inverse();
    std::vector<Correspondence> corrs;
    corrs.reserve(world_points.size());

    // 1. Project ARCore 3D world points into current camera frame
    for (const auto& pt_w : world_points) {
        const float confidence = pt_w.w();
        if (confidence < 0.4f) continue;

        const Eigen::Vector4f p_c = T_cw * Eigen::Vector4f(pt_w.x(), pt_w.y(), pt_w.z(), 1.0f);
        const float z_c = p_c.z();
        if (z_c < kMinValidDepthM || z_c > kMaxValidDepthM) continue;

        const float u = (scaled_K.fx * p_c.x() / z_c) + scaled_K.cx;
        const float v = (scaled_K.fy * p_c.y() / z_c) + scaled_K.cy;

        if (u >= 1.0f && u < width - 2.0f && v >= 1.0f && v < height - 2.0f) {
            const float d_pred = BilinearSample(pred_disparity, width, height, u, v);
            if (std::isfinite(d_pred) && d_pred > 1e-6f) {
                corrs.push_back({d_pred, 1.0f / z_c, confidence});
            }
        }
    }

    // Fallback to previous valid scale/shift if too few correspondences in this frame
    if (corrs.size() < 12) {
        if (!has_prior_) return {1.0f, 0.0f, false, 0};
        ApplyScaleShiftAndMaskEdges(pred_disparity, width, height, prev_s_, prev_t_, out_metric_depth);
        return {prev_s_, prev_t_, true, corrs.size()};
    }

    // 2. Solve 2x2 Weighted IRLS with Huber Loss
    float s = has_prior_ ? prev_s_ : 1.0f;
    float t = has_prior_ ? prev_t_ : 0.0f;
    constexpr float kHuberDelta = 0.15f; // in inverse meters (m^-1)
    constexpr int kNumIterations = 5;

    for (int iter = 0; iter < kNumIterations; ++iter) {
        Eigen::Matrix2f A = Eigen::Matrix2f::Zero();
        Eigen::Vector2f b = Eigen::Vector2f::Zero();

        for (const auto& c : corrs) {
            float w = c.weight;
            if (iter > 0) {
                const float residual = std::abs(s * c.d_pred + t - c.d_metric);
                if (residual > kHuberDelta) {
                    w *= (kHuberDelta / residual);
                }
            }
            A(0, 0) += w * c.d_pred * c.d_pred;
            A(0, 1) += w * c.d_pred;
            A(1, 0) += w * c.d_pred;
            A(1, 1) += w;

            b(0) += w * c.d_pred * c.d_metric;
            b(1) += w * c.d_metric;
        }

        // Add weak temporal regularization if we have a valid prior
        if (has_prior_) {
            constexpr float kLambdaTemp = 0.5f;
            A(0, 0) += kLambdaTemp;
            A(1, 1) += kLambdaTemp;
            b(0) += kLambdaTemp * prev_s_;
            b(1) += kLambdaTemp * prev_t_;
        }

        const Eigen::Vector2f sol = A.ldlt().solve(b);
        s = sol(0);
        t = sol(1);
    }

    // Enforce physical positivity of scale
    if (s <= 1e-5f || !std::isfinite(s) || !std::isfinite(t)) {
        if (!has_prior_) return {1.0f, 0.0f, false, corrs.size()};
        s = prev_s_;
        t = prev_t_;
    } else {
        prev_s_ = s;
        prev_t_ = t;
        has_prior_ = true;
    }

    // 3. Convert full disparity map to metric depth & mask silhouette edges
    ApplyScaleShiftAndMaskEdges(pred_disparity, width, height, s, t, out_metric_depth);
    return {s, t, true, corrs.size()};
}

} // namespace pocketscan
```

---

### Step 4: Spatial Integration via TSDF Voxel Hashing (Open3D C++)

#### 3.4.1 Why Spatial Voxel Hashing?
A uniform dense 3D voxel grid covering a $1\text{ m} \times 1\text{ m} \times 1\text{ m}$ tabletop volume at $2\text{ mm}$ resolution requires $500^3 = 1.25 \times 10^8$ voxels ($\sim 1.5\text{ GB}$ RAM), which is unfeasible on mobile devices.  
By using **Spatial Voxel Hashing** (`open3d::pipelines::integration::ScalableTSDFVolume` or `open3d::t::geometry::VoxelBlockGrid`), space is partitioned into coarse **Voxel Blocks** of $8 \times 8 \times 8$ (or $16 \times 16 \times 16$) voxels indexed by a spatial hash function:

$$h(B_x, B_y, B_z) = \left((B_x \cdot p_1) \oplus (B_y \cdot p_2) \oplus (B_z \cdot p_3)\right) \bmod N_{buckets}$$

where $(p_1, p_2, p_3) = (73856093, 19349663, 83492791)$ are large primes. Voxel blocks are allocated **strictly on-demand** within the truncation band $\pm \mu_{trunc}$ around observed depth surfaces, reducing RAM consumption to **25 – 60 MB** for detailed object scans.

#### 3.4.2 Volumetric Parameters for Object Reconstruction
| Parameter | Recommended Default | Description |
| :--- | :--- | :--- |
| **Voxel Length ($v_{size}$)** | `0.0025 m` (`2.5 mm`) | High-detail mode: `1.5 mm`; Fast/Large object mode: `4.0 mm`. |
| **SDF Truncation ($\mu_{trunc}$)** | `0.010 m` (`10 mm`, $4 \times v_{size}$) | Band thickness around surface where signed distances are integrated. |
| **Block Resolution** | $8 \times 8 \times 8$ or $16 \times 16 \times 16$ | Contiguous sub-grid per spatial hash entry for cache-friendly SIMD traversal. |
| **Color Type** | `TSDFVolumeColorType::RGB8` | Accumulates weighted RGB vertex colors alongside signed distance. |
| **Depth Truncation ($z_{max}$)** | `1.50 m` | Ignores background walls/ceilings beyond the scanning workspace. |
| **Max Integration Weight ($W_{max}$)** | `100.0` | Caps cumulative weight so later loop-closure views can still refine surfaces. |

#### 3.4.3 TSDF & Color Accumulation Equations
For every active voxel center $\mathbf{x}_w \in \mathbb{R}^3$ inside the user-defined 3D Region-of-Interest (ROI) bounding box:
1. Transform voxel center into the current camera frame:
   $$\mathbf{x}_c = [x_c, y_c, z_c]^\top = \mathbf{R}_{cw} \mathbf{x}_w + \mathbf{t}_{cw}$$
2. Project $\mathbf{x}_c$ to pixel coordinates $(u, v)$ and fetch the aligned metric depth $D_k(u, v)$ and RGB color $\mathbf{C}_k(u, v)$.
3. Compute the projective signed distance and normalized truncated distance $\psi(\mathbf{x}_w)$:
   $$\text{sdf}(\mathbf{x}_w) = D_k(u, v) - z_c$$
   $$\text{If } \text{sdf}(\mathbf{x}_w) < -\mu_{trunc}, \text{ skip voxel (in shadow behind surface).}$$
   $$\psi(\mathbf{x}_w) = \min\left(1.0, \frac{\text{sdf}(\mathbf{x}_w)}{\mu_{trunc}}\right) \in [-1, 1]$$
4. Compute observation weight $w_k(\mathbf{x}_w)$ based on viewing angle $\theta$ (between ray and surface normal) and inverse depth squared:
   $$w_k(\mathbf{x}_w) = \frac{\cos\theta}{z_c^2}$$
5. Update running weighted averages stored in the voxel:
   $$F_{new}(\mathbf{x}_w) = \frac{W_{old}(\mathbf{x}_w) F_{old}(\mathbf{x}_w) + w_k(\mathbf{x}_w) \psi(\mathbf{x}_w)}{W_{old}(\mathbf{x}_w) + w_k(\mathbf{x}_w)}$$
   $$\mathbf{C}_{new}(\mathbf{x}_w) = \frac{W_{old}(\mathbf{x}_w) \mathbf{C}_{old}(\mathbf{x}_w) + w_k(\mathbf{x}_w) \mathbf{C}_k(u, v)}{W_{old}(\mathbf{x}_w) + w_k(\mathbf{x}_w)}$$
   $$W_{new}(\mathbf{x}_w) = \min\left(W_{old}(\mathbf{x}_w) + w_k(\mathbf{x}_w), W_{max}\right)$$

#### 3.4.4 Multi-View Geometric Consistency Filter (COLMAP-Inspired)
Before integrating keyframe $k$ into the TSDF volume, PocketScan optionally cross-checks $D_k(u, v)$ against the last $M=2$ keyframes $\{k-1, k-2\}$:
- Unproject pixel $(u, v)$ with depth $D_k(u, v)$ into 3D world space $\mathbf{X}_w$, then reproject into keyframe $k-1$ at $(u', v')$ with expected depth $z_{proj}$.
- If the relative depth discrepancy $\frac{|z_{proj} - D_{k-1}(u', v')|}{D_{k-1}(u', v')} > 0.05$ ($5\%$), down-weight or mask that pixel so inconsistent monocular depth hallucinations do not corrupt already-converged TSDF surfaces.

#### 3.4.5 Open3D C++ TSDF Integration Implementation
```cpp
// app/src/main/cpp/src/tsdf_volume_manager.cpp
#include "tsdf_volume_manager.h"
#include <open3d/Open3D.h>

namespace pocketscan {

TsdfVolumeManager::TsdfVolumeManager(float voxel_length, float sdf_trunc)
    : voxel_length_(voxel_length),
      sdf_trunc_(sdf_trunc),
      volume_(std::make_unique<open3d::pipelines::integration::ScalableTSDFVolume>(
          voxel_length,
          sdf_trunc,
          open3d::pipelines::integration::TSDFVolumeColorType::RGB8,
          /*volume_unit_resolution=*/16,
          /*depth_sampling_stride=*/4)) {}

void TsdfVolumeManager::IntegrateKeyframe(
    const uint8_t* rgb_data,
    const float* metric_depth_data,
    int width,
    int height,
    const Intrinsics& K,
    const Eigen::Matrix4f& T_wc,
    const Eigen::AlignedBox3f& roi_box_world) {

    std::lock_guard<std::mutex> lock(volume_mutex_);

    // Construct Open3D RGB & Depth images wrapping/copying aligned buffers
    open3d::geometry::Image color_img;
    color_img.Prepare(width, height, 3, 1);
    std::memcpy(color_img.data_.data(), rgb_data, width * height * 3);

    open3d::geometry::Image depth_img;
    depth_img.Prepare(width, height, 1, 4); // Float32 in meters
    float* depth_ptr = reinterpret_cast<float*>(depth_img.data_.data());

    const Eigen::Matrix3f R_wc = T_wc.block<3, 3>(0, 0);
    const Eigen::Vector3f t_wc = T_wc.block<3, 1>(0, 3);

    // Mask out pixels that unproject outside the 3D Object ROI Bounding Box
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const int idx = v * width + u;
            const float z = metric_depth_data[idx];
            if (z <= 0.1f || z > 1.5f) {
                depth_ptr[idx] = 0.0f;
                continue;
            }
            const Eigen::Vector3f p_c(
                (static_cast<float>(u) - K.cx) * z / K.fx,
                (static_cast<float>(v) - K.cy) * z / K.fy,
                z);
            const Eigen::Vector3f p_w = R_wc * p_c + t_wc;
            depth_ptr[idx] = roi_box_world.contains(p_w) ? z : 0.0f;
        }
    }

    auto rgbd = open3d::geometry::RGBDImage::CreateFromColorAndDepth(
        color_img, depth_img,
        /*depth_scale=*/1.0,
        /*depth_trunc=*/1.5,
        /*convert_rgb_to_intensity=*/false);

    open3d::camera::PinholeCameraIntrinsic intrinsic(
        width, height, K.fx, K.fy, K.cx, K.cy);

    // Open3D Integrate expects Extrinsic = World-to-Camera (T_cw = T_wc^-1) in double precision
    const Eigen::Matrix4d extrinsic_T_cw = T_wc.cast<double>().inverse();
    volume_->Integrate(*rgbd, intrinsic, extrinsic_T_cw);
    integrated_keyframe_count_++;
}

} // namespace pocketscan
```

---

### Step 5: Surface Extraction & Export

#### 3.5.1 Marching Cubes Iso-Surface Extraction
When the user taps **"Finish Scan"**, PocketScan runs the **Marching Cubes** algorithm over all allocated $16\times 16\times 16$ voxel blocks in the `ScalableTSDFVolume`:
- Evaluates the 8 corner TSDF values of each elementary voxel cube.
- Identifies zero-crossings where $F(\mathbf{x}_1) \cdot F(\mathbf{x}_2) < 0$ and both corners satisfy $W(\mathbf{x}) > W_{min\_extract}$ (e.g., $W_{min} = 2.0$ to reject single-frame transient noise).
- Linearly interpolates the 3D vertex position $\mathbf{v}$ and vertex RGB color $\mathbf{c}$ along the active cube edge:
  $$\mu = \frac{0 - F(\mathbf{x}_1)}{F(\mathbf{x}_2) - F(\mathbf{x}_1)}, \quad \mathbf{v} = \mathbf{x}_1 + \mu (\mathbf{x}_2 - \mathbf{x}_1), \quad \mathbf{c} = \mathbf{C}(\mathbf{x}_1) + \mu \left(\mathbf{C}(\mathbf{x}_2) - \mathbf{C}(\mathbf{x}_1)\right)$$

#### 3.5.2 Mesh Post-Processing Pipeline
Raw Marching Cubes meshes often contain small disconnected floating artifacts and subtle staircase facets at the voxel resolution scale. PocketScan applies a 4-stage cleanup pipeline in C++:
1. **Duplicate Vertex Welding & Degenerate Triangle Removal:**
   `mesh->RemoveDuplicatedVertices()`, `mesh->RemoveDegenerateTriangles()`, `mesh->RemoveUnreferencedVertices()`.
2. **Connected-Component Island Filtering:**
   Runs `mesh->ClusterConnectedTriangles()`. Retains only the largest connected triangle cluster (or clusters with $> 5\%$ of total surface area), stripping away floating background debris.
3. **Volume-Preserving Taubin Smoothing:**
   Runs 5–10 iterations of `mesh->FilterSmoothTaubin(/*number_of_iterations=*/8, /*lambda=*/0.5, /*mu=*/-0.53)` to eliminate voxel staircase artifacts without shrinking the reconstructed object.
4. **Optional Quadric Decimation & Normal Computation:**
   If triangle count exceeds `150,000`, simplifies via `mesh->SimplifyQuadricDecimation(150000)` and computes per-vertex normals via `mesh->ComputeVertexNormals()`.

#### 3.5.3 Export to `.glb` and `.obj` in Internal Storage
The processed `TriangleMesh` is serialized directly into the Android app's internal storage directory (`context.filesDir/scans/<scan_uuid>/`):
- **GLB (Binary glTF 2.0 — `model.glb`):** Self-contained single-file binary asset containing `POSITION`, `NORMAL`, and `COLOR_0` attributes, directly loadable by **SceneView / Filament** (`ModelLoader.loadModelInstance(File(glbPath))`).
- **Wavefront OBJ (`model.obj` + `model.mtl`):** Exported alongside `.glb` for external CAD/Blender interoperability.

```cpp
// app/src/main/cpp/src/mesh_exporter.cpp
MeshExportResult TsdfVolumeManager::ExtractAndExportMesh(
    const std::string& output_glb_path,
    const std::string& output_obj_path) {

    std::lock_guard<std::mutex> lock(volume_mutex_);

    // 1. Extract raw triangle mesh via Marching Cubes
    auto mesh = volume_->ExtractTriangleMesh();
    if (!mesh || mesh->vertices_.empty()) {
        return {false, 0, 0, "Empty TSDF volume"};
    }

    // 2. Clean topology & remove disconnected floating islands
    mesh->RemoveDuplicatedVertices();
    mesh->RemoveDegenerateTriangles();
    auto [cluster_indices, cluster_n_triangles, cluster_area] =
        mesh->ClusterConnectedTriangles();

    if (!cluster_n_triangles.empty()) {
        size_t largest_cluster_idx = std::distance(
            cluster_n_triangles.begin(),
            std::max_element(cluster_n_triangles.begin(), cluster_n_triangles.end()));
        
        std::vector<size_t> triangles_to_remove;
        for (size_t i = 0; i < cluster_indices.size(); ++i) {
            if (static_cast<size_t>(cluster_indices[i]) != largest_cluster_idx) {
                triangles_to_remove.push_back(i);
            }
        }
        mesh->RemoveTrianglesByIndex(triangles_to_remove);
        mesh->RemoveUnreferencedVertices();
    }

    // 3. Volume-preserving Taubin smoothing & normal recomputation
    mesh = mesh->FilterSmoothTaubin(/*number_of_iterations=*/8, 0.5, -0.53);
    if (mesh->triangles_.size() > 150000) {
        mesh = mesh->SimplifyQuadricDecimation(/*target_number_of_triangles=*/150000);
    }
    mesh->ComputeVertexNormals();

    // 4. Write .glb and .obj files to Android internal storage
    bool glb_ok = open3d::io::WriteTriangleMesh(
        output_glb_path, *mesh,
        /*write_ascii=*/false, /*compressed=*/false,
        /*write_vertex_normals=*/true, /*write_vertex_colors=*/true);

    bool obj_ok = open3d::io::WriteTriangleMesh(
        output_obj_path, *mesh,
        /*write_ascii=*/true, /*compressed=*/false,
        /*write_vertex_normals=*/true, /*write_vertex_colors=*/true);

    return {
        glb_ok && obj_ok,
        static_cast<int>(mesh->vertices_.size()),
        static_cast<int>(mesh->triangles_.size()),
        ""
    };
}
```

---

## 4. Repository Structure, JNI Contract & Build System

### 4.1 Project Directory Structure
```text
PocketScan/
├── DESIGN.md
├── app/
│   ├── build.gradle.kts
│   └── src/main/
│       ├── AndroidManifest.xml
│       ├── assets/
│       │   └── models/
│       │       ├── depth_anything_v2_small_fp16.tflite
│       │       └── midas_v21_small_256_fp16.tflite
│       ├── cpp/
│       │   ├── CMakeLists.txt
│       │   ├── include/
│       │   │   ├── arcore_tracker.h
│       │   │   ├── depth_estimator.h
│       │   │   ├── keyframe_packet.h
│       │   │   ├── lock_free_ring_buffer.h
│       │   │   ├── metric_depth_aligner.h
│       │   │   ├── pose_graph_optimizer.h
│       │   │   ├── reconstruction_pipeline.h
│       │   │   └── tsdf_volume_manager.h
│       │   ├── src/
│       │   │   ├── arcore_tracker.cpp
│       │   │   ├── depth_estimator.cpp
│       │   │   ├── image_preprocess_neon.cpp
│       │   │   ├── jni_bridge.cpp
│       │   │   ├── metric_depth_aligner.cpp
│       │   │   ├── pose_graph_optimizer.cpp
│       │   │   ├── reconstruction_pipeline.cpp
│       │   │   └── tsdf_volume_manager.cpp
│       │   └── third_party/
│       │       ├── arcore/          # ARCore C SDK headers & imported .so
│       │       ├── eigen/           # Eigen 3.4 header-only library
│       │       ├── litert/          # LiteRT C/C++ headers & GPU delegate .so
│       │       └── open3d/          # Prebuilt Open3D C++ static libs for arm64-v8a
│       └── java/app/kiddos/pocketscan/
│           ├── MainActivity.kt
│           ├── engine/
│           │   ├── NativeReconstructionEngine.kt
│           │   └── ScanConfig.kt
│           └── ui/
│               ├── scanner/
│               │   ├── ArScanFragment.kt
│               │   └── ScanOverlayRenderer.kt
│               └── viewer/
│                   └── ModelViewerFragment.kt
```

### 4.2 JNI Interface Contract (`NativeReconstructionEngine.kt`)

```kotlin
package app.kiddos.pocketscan.engine

import android.content.res.AssetManager

data class ScanProgress(
    val keyframeCount: Int,
    val lastInferenceMs: Float,
    val lastScaleFactor: Float,
    val matchedSparsePoints: Int,
    val trackingState: Int
)

data class MeshExportSummary(
    val success: Boolean,
    val vertexCount: Int,
    val triangleCount: Int,
    val glbPath: String,
    val objPath: String,
    val errorMessage: String
)

class NativeReconstructionEngine {
    private var nativeHandle: Long = 0L

    fun init(
        assetManager: AssetManager,
        cacheDir: String,
        modelAssetPath: String = "models/depth_anything_v2_small_fp16.tflite",
        voxelSizeMeters: Float = 0.0025f,
        sdfTruncMeters: Float = 0.010f
    ): Boolean {
        nativeHandle = nativeCreateEngine(
            assetManager, cacheDir, modelAssetPath, voxelSizeMeters, sdfTruncMeters
        )
        return nativeHandle != 0L
    }

    external fun nativeCreateEngine(
        assetManager: AssetManager,
        cacheDir: String,
        modelAssetPath: String,
        voxelSizeMeters: Float,
        sdfTruncMeters: Float
    ): Long

    external fun nativeOnResume(handle: Long, appContext: Any, activity: Any): Boolean
    external fun nativeOnPause(handle: Long)
    external fun nativeOnSurfaceChanged(handle: Long, displayRotation: Int, width: Int, height: Int)
    external fun nativeSetRoiBoundingBox(
        handle: Long,
        minX: Float, minY: Float, minZ: Float,
        maxX: Float, maxY: Float, maxZ: Float
    )
    external fun nativeOnDrawFrame(handle: Long, cameraTextureId: Int): ScanProgress
    external fun nativeResetVolume(handle: Long)
    external fun nativeExtractAndExportMesh(
        handle: Long,
        outputGlbPath: String,
        outputObjPath: String
    ): MeshExportSummary
    external fun nativeDestroyEngine(handle: Long)

    companion object {
        init {
            System.loadLibrary("pocketscan")
        }
    }
}
```

### 4.3 Native CMake Configuration (`app/src/main/cpp/CMakeLists.txt`)

```cmake
cmake_minimum_required(VERSION 3.22.1)
project("pocketscan" LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimize for ARMv8.2-A with NEON, FP16, and DotProd instructions
if(ANDROID_ABI STREQUAL "arm64-v8a")
    add_compile_options(-O3 -ffast-math -march=armv8.2-a+fp16+dotprod -fvisibility=hidden)
endif()

find_package(OpenMP REQUIRED)

# Import ARCore Native C SDK
add_library(arcore_sdk_c SHARED IMPORTED)
set_target_properties(arcore_sdk_c PROPERTIES IMPORTED_LOCATION
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/arcore/jni/${ANDROID_ABI}/libarcore_sdk_c.so")

# Import LiteRT (TFLite C & GPU Delegate)
add_library(tflite_c SHARED IMPORTED)
set_target_properties(tflite_c PROPERTIES IMPORTED_LOCATION
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/jni/${ANDROID_ABI}/libtensorflowlite_c.so")

add_library(tflite_gpu_delegate SHARED IMPORTED)
set_target_properties(tflite_gpu_delegate PROPERTIES IMPORTED_LOCATION
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/jni/${ANDROID_ABI}/libtensorflowlite_gpu_delegate.so")

# Include Eigen3, Open3D, ARCore, and LiteRT headers
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/arcore/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/litert/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/open3d/include
)

add_library(${CMAKE_PROJECT_NAME} SHARED
    src/jni_bridge.cpp
    src/reconstruction_pipeline.cpp
    src/arcore_tracker.cpp
    src/ image_preprocess_neon.cpp
    src/depth_estimator.cpp
    src/metric_depth_aligner.cpp
    src/tsdf_volume_manager.cpp
    src/pose_graph_optimizer.cpp
)

target_link_libraries(${CMAKE_PROJECT_NAME}
    android
    camera2ndk
    mediandk
    GLESv3
    EGL
    log
    OpenMP::OpenMP_CXX
    arcore_sdk_c
    tflite_c
    tflite_gpu_delegate
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/open3d/lib/${ANDROID_ABI}/libOpen3D.a"
)
```

### 4.4 Android Dependencies & Manifest Requirements
- **`AndroidManifest.xml` Additions:**
  ```xml
  <uses-permission android:name="android.permission.CAMERA" />
  <uses-feature android:name="android.hardware.camera.ar" android:required="true" />
  <uses-feature android:glEsVersion="0x00030001" android:required="true" />

  <application ...>
      <meta-data android:name="com.google.ar.core" android:value="required" />
  </application>
  ```
- **Gradle Dependencies (`app/build.gradle.kts`):**
  - `com.google.ar:core:1.46.0` (provides ARCore APK integration & native `.so` extraction)
  - `com.google.ai.edge.litert:litert:1.1.0` & `com.google.ai.edge.litert:litert-gpu:1.1.0`
  - `io.github.sceneview:sceneview:2.2.1` (Filament-backed 3D model viewer for `.glb` / `.obj`)

---

## 5. Performance Budgets, Memory Profile & Failure Recovery

### 5.1 Per-Keyframe Latency Budget (Asynchronous from 60 FPS Render Thread)
Because keyframes are only triggered when the camera translates $> 5\text{ cm}$ or rotates $> 10^\circ$, keyframes arrive at roughly **2 to 5 Hz** during normal hand-held scanning.

| Pipeline Stage | Execution Target | Target Latency | Max Budget |
| :--- | :--- | :--- | :--- |
| **Step 1:** `ArSession_update` + Pose/Gatekeeper check | CPU (AR Thread) | `1.2 ms` | `2.5 ms` |
| **Step 1b:** Acquire `AImage` (`YUV_420_888`) + `ArPointCloud` | CPU (AR Thread) | `1.8 ms` | `3.0 ms` |
| **Step 2a:** NEON `YUV_420_888` $\rightarrow$ RGB888 + Resize ($384\times 384$) | CPU SIMD (Depth Thread) | `1.9 ms` | `3.0 ms` |
| **Step 2b:** Depth Anything V2 Small (FP16) Inference | GPU / NPU (LiteRT Delegate) | `19.5 ms` | `30.0 ms` |
| **Step 3:** IRLS Metric Scale/Shift Fit + Joint Bilateral Filter | CPU Eigen/NEON (Depth Thread) | `1.6 ms` | `3.0 ms` |
| **Step 4:** Open3D `ScalableTSDFVolume::Integrate` | CPU OpenMP (TSDF Thread) | `14.0 ms` | `25.0 ms` |
| **Total End-to-End Keyframe Processing Latency** | **Pipelined across threads** | **~40.0 ms** | **< 66.5 ms (15 Hz capacity)** |

### 5.2 Memory Footprint Breakdown
| Component | Memory Allocation | Notes |
| :--- | :--- | :--- |
| Lock-Free Keyframe Ring Buffer (Capacity = 4) | `~11 MB` | $4 \times (640 \times 480 \times 3\text{ B} + \text{metadata})$. Drops oldest frame if full. |
| LiteRT FP16 Depth Model + GPU Tensors | `~55 MB` | Loaded once at scan start; GPU buffers reused in-place. |
| Open3D `ScalableTSDFVolume` ($2.5\text{ mm}$ voxels) | `~35 – 65 MB` | Up to $1,500$ active $16^3$ voxel blocks (`~6M` surface voxels). |
| Marching Cubes Extraction & Mesh Buffers | `~25 MB` | Peak transient allocation during Step 5 export. |
| **Total Native Heap Footprint** | **~125 – 155 MB** | Well within Android's native heap limits on 6 GB+ RAM devices. |

### 5.3 Edge Cases & Recovery Strategies
1. **Degenerate Metric Alignment (Too Few Sparse ARCore Points):**
   - *Symptom:* Textureless object viewpoints yield `< 12` valid `ArPointCloud` projections, making the $2\times 2$ system ill-conditioned.
   - *Mitigation:* If `ArRawDepth` has high-confidence pixels, fall back to `ArRawDepth` correspondences. Otherwise, reuse $(s_{k-1}, t_{k-1})$ for up to 2 keyframes if scale variance was previously stable ($< 5\%$), or defer/drop the keyframe and notify the UI to guide the user toward textured regions.
2. **Negative or Inverted Scale Estimate ($s \le 0$):**
   - *Symptom:* Outliers cause least-squares to invert the depth map.
   - *Mitigation:* Hard positivity constraint $s \ge s_{min} > 0$. Any keyframe yielding $s \le 0$ or a scale jump $> 2.5\times$ from the running median is rejected before touching the TSDF volume.
3. **ARCore Tracking Loss (`AR_TRACKING_STATE_PAUSED`):**
   - *Symptom:* User moves camera too fast or covers the lens.
   - *Mitigation:* Immediately pause keyframe capture. Hold an `ArAnchor` at the center of the ROI bounding box; once ARCore relocalizes and updates the anchor pose $\mathbf{T}_{wa}$, apply the relative anchor delta to align subsequent keyframes with the existing TSDF volume.

---

## 6. Phased Implementation Roadmap

- **Milestone 1: Native Foundation & Step 1 (ARCore C API Capture)**
  - Set up CMake with `libarcore_sdk_c.so`, `camera2ndk`, and `mediandk`.
  - Implement `ArCoreTracker`, CV/GL coordinate conversion, $\Delta t > 5\text{ cm}$ / $\Delta\theta > 10^\circ$ keyframe gatekeeper, and NEON `YUV_420_888` to `RGB888` conversion.
- **Milestone 2: Step 2 & Step 3 (On-Device Depth + Metric Scale Alignment)**
  - Integrate LiteRT C++ API with GPU Delegate V2 (FP16) and bundle `depth_anything_v2_small_fp16.tflite`.
  - Implement `MetricDepthAligner` (Huber IRLS solver against `ArPointCloud` + `ArRawDepth` and silhouette gradient masking).
  - Add debug visualization overlay in the UI showing the real-time metric depth heatmap.
- **Milestone 3: Step 4 (Open3D C++ TSDF Voxel Hashing)**
  - Cross-compile/link Open3D C++ (`ScalableTSDFVolume`) and Eigen3 for `arm64-v8a`.
  - Implement 3D ROI bounding box cropping and multi-threaded TSDF integration across JNI.
- **Milestone 4: Step 5 (Marching Cubes, Post-Processing & SceneView 3D Viewer)**
  - Implement Marching Cubes extraction, island filtering, Taubin smoothing, and `.glb` / `.obj` serialization.
  - Build `ModelViewerFragment` using SceneView / Filament to inspect and share the reconstructed 3D model.

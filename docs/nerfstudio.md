# Nerfstudio & Neural Radiance Fields (NeRF) — Paper & Codebase Analysis Notes

**Foundational Paper:** Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng — *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"* (ECCV 2020, [`arXiv:2003.08934v2`](https://arxiv.org/pdf/2003.08934))  
**Reference Repository:** [`reference/nerfstudio`](../reference/nerfstudio) (`v1.1.5` / `v1.1.5-30-g50e0e3c7`, commit `50e0e3c7`, Apache-2.0)  
**Related PocketScan Targets:** [`app/src/main/cpp/include/tsdf_volume_manager.h`](../app/src/main/cpp/include/tsdf_volume_manager.h), [`app/src/main/cpp/include/metric_depth_aligner.h`](../app/src/main/cpp/include/metric_depth_aligner.h), [`app/src/main/cpp/include/pose_graph_optimizer.h`](../app/src/main/cpp/include/pose_graph_optimizer.h), [`app/src/main/cpp/include/reconstruction_pipeline.h`](../app/src/main/cpp/include/reconstruction_pipeline.h)

## Table of Contents

1. [Foundational Paper Deep Dive: NeRF (Mildenhall et al., 2020)](#1-foundational-paper-deep-dive-nerf-mildenhall-et-al-2020)
2. [Nerfstudio Overview, Licensing, Dependencies & Modular Architecture](#2-nerfstudio-overview-licensing-dependencies--modular-architecture)
3. [Coordinate Conventions, Camera Models, Rays & Data Pipeline](#3-coordinate-conventions-camera-models-rays--data-pipeline)
4. [Field Components: Encodings, Spatial/Temporal Distortions, MLPs & Activations](#4-field-components-encodings-spatialtemporal-distortions-mlps--activations)
5. [Ray Samplers, Scene Colliders, Volumetric Renderers & Losses](#5-ray-samplers-scene-colliders-volumetric-renderers--losses)
6. [Model Zoo: Vanilla NeRF, Mip-NeRF, Nerfacto, Instant-NGP, TensoRF, NeuS & Splatfacto](#6-model-zoo-vanilla-nerf-mip-nerf-nerfacto-instant-ngp-tensorf-neus--splatfacto)
7. [Training Engine, Joint Camera Pose Optimization & Viser Viewer](#7-training-engine-joint-camera-pose-optimization--viser-viewer)
8. [Geometry Extraction, TSDF/Marching-Cubes/Poisson Meshing & Neural Texturing](#8-geometry-extraction-tsdfmarching-cubespoisson-meshing--neural-texturing)
9. [Comparison with PocketScan, Source-Verified Pitfalls & Actionable Takeaways](#9-comparison-with-pocketscan-source-verified-pitfalls--actionable-takeaways)

---

## 1. Foundational Paper Deep Dive: NeRF (Mildenhall et al., 2020)

Unlike PocketScan's explicit volumetric fusion (sparse ARCore VIO + monocular depth alignment → `ScalableTSDFVolume` → Marching Cubes) or classical SfM/MVS (COLMAP, OpenMVG, OpenMVS, AliceVision), **Neural Radiance Fields (NeRF)** formulate 3D reconstruction and novel view synthesis as **inverse differentiable volume rendering** directly into the weights $\Theta$ of a continuous coordinate-based multilayer perceptron (MLP).

### 1.1 Continuous 5D Radiance Field Representation (Paper §3, Fig. 2 & Fig. 7)
A static scene is modeled as a continuous 5D vector-valued function:
$$F_\Theta : (\mathbf{x}, \mathbf{d}) \longmapsto (\mathbf{c}, \sigma)$$
where $\mathbf{x} = (x, y, z) \in \mathbb{R}^3$ is a 3D spatial location, $\mathbf{d} \in \mathbb{S}^2$ is a 3D Cartesian unit viewing direction (representing spherical angles $(\theta, \phi)$), $\mathbf{c} = (r, g, b) \in [0, 1]^3$ is emitted view-dependent radiance, and $\sigma \in \mathbb{R}_{\ge 0}$ is **volume density** (differential probability of a ray terminating at an infinitesimal particle at $\mathbf{x}$).

**Multi-view consistency inductive bias:** Density $\sigma(\mathbf{x})$ depends **only** on 3D position $\mathbf{x}$, whereas emitted color $\mathbf{c}(\mathbf{x}, \mathbf{d})$ depends on both $\mathbf{x}$ and viewing direction $\mathbf{d}$ (enabling non-Lambertian specularities and Fresnel reflections while forcing coherent 3D geometry across views).

**Exact MLP topology (Paper Appendix A, Fig. 7):**
```
γ(x) [60] ──► 4× Linear(256)+ReLU ──► concat γ(x) [316] ──► 4× Linear(256)+ReLU
                                                                    │
                                      ┌─────────────────────────────┴─────────────────────────┐
                                      ▼                                                       ▼
                            Linear(1) + ReLU → σ                                    Linear(256) [no act.]
                                                                                              │
                                                                                     concat γ(d) [280]
                                                                                              │
                                                                                    Linear(128) + ReLU
                                                                                              │
                                                                                    Linear(3) + Sigmoid → RGB
```
- Skip connection concatenates $\gamma(\mathbf{x})$ into the **5th layer** (following DeepSDF).
- Total footprint is only **~5 MB** of float32 weights — a **~3,000× compression** over LLFF's per-view Multiplane Images (> 15 GB per synthetic scene).
- For real scenes, the paper adds zero-mean unit-variance Gaussian noise $\epsilon \sim \mathcal{N}(0, 1)$ to raw $\sigma$ **before ReLU** during training to prevent degenerate semi-transparent "floater" solutions (Appendix A).

### 1.2 Differentiable Volume Rendering & Stratified Quadrature (Paper §4, Eqs. 1–3)
Along a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ bounded by $[t_n, t_f]$, classical optical absorption–emission volume rendering (Kajiya & Von Herzen 1984; Max 1995) integrates expected color as:
$$C(\mathbf{r}) = \int_{t_n}^{t_f} T(t)\,\sigma(\mathbf{r}(t))\,\mathbf{c}(\mathbf{r}(t), \mathbf{d})\,dt, \qquad T(t) = \exp\!\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s))\,ds\right)$$
where $T(t)$ is accumulated transmittance from $t_n$ to $t$.

**Stratified sampling (Eq. 2):** Rather than deterministic fixed-grid quadrature (which limits spatial resolution to discrete slices), $[t_n, t_f]$ is partitioned into $N$ equal bins and one sample is drawn uniformly inside each bin:
$$t_i \sim \mathcal{U}\!\left[t_n + \frac{i-1}{N}(t_f - t_n),\; t_n + \frac{i}{N}(t_f - t_n)\right]$$
Over training iterations the MLP is queried across the entire continuous domain.

**Discrete quadrature rule (Eq. 3):** Let $\delta_i = t_{i+1} - t_i$. Approximating piecewise-constant $(\sigma_i, \mathbf{c}_i)$ over each interval reduces the integral to differentiable Porter–Duff alpha compositing:
$$\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} w_i \mathbf{c}_i, \qquad w_i = T_i \alpha_i, \qquad \alpha_i = 1 - \exp(-\sigma_i \delta_i), \qquad T_i = \exp\!\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$$

### 1.3 Positional Encoding & Spectral Bias (Paper §5.1, Eq. 4)
Standard coordinate MLPs exhibit **spectral bias** (Rahaman et al. 2018): NTK eigenvalues decay rapidly with frequency, causing raw $(x, y, z, \theta, \phi)$ inputs to converge to oversmoothed geometry and blurry textures. NeRF lifts each scalar coordinate $p \in [-1, 1]$ via a deterministic Fourier feature map $\gamma : \mathbb{R} \to \mathbb{R}^{2L}$:
$$\gamma(p) = \big(\sin(2^0\pi p),\; \cos(2^0\pi p),\; \dots,\; \sin(2^{L-1}\pi p),\; \cos(2^{L-1}\pi p)\big)$$
- Paper hyperparameters: $L = 10$ for $\mathbf{x}$ ($3 \times 20 = 60$ dims), $L = 4$ for $\mathbf{d}$ ($3 \times 8 = 24$ dims).
- Ablations (Table 2) show diminishing returns once $2^L$ exceeds the maximum Nyquist frequency of the input images (~1024 px): $L=5 \to 30.59$ dB, $L=10 \to 31.01$ dB, $L=15 \to 30.81$ dB.

### 1.4 Hierarchical Coarse-to-Fine Volume Sampling (Paper §5.2, Eqs. 5–6)
Dense uniform sampling wastes MLP evaluations on empty air and occluded interiors. NeRF trains two separate networks simultaneously — **coarse** ($F_{\Theta_c}$) and **fine** ($F_{\Theta_f}$):
1. Draw $N_c = 64$ stratified samples along the ray and evaluate $F_{\Theta_c}$ to obtain weights $w_i$ and coarse color $\hat{C}_c(\mathbf{r})$.
2. Normalize $\hat{w}_i = w_i / \sum_{j=1}^{N_c} w_j$ into a piecewise-constant PDF along the ray.
3. Draw $N_f = 128$ additional samples via **inverse transform sampling** of the empirical CDF.
4. Evaluate $F_{\Theta_f}$ on the **sorted union** of all $N_c + N_f = 192$ samples (256 total MLP queries/ray) to produce $\hat{C}_f(\mathbf{r})$.

**Optimization objective (Eq. 6):** Total squared photometric error over a minibatch $\mathcal{R}$ of 4,096 rays:
$$\mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}} \left[ \left\|\hat{C}_c(\mathbf{r}) - C(\mathbf{r})\right\|_2^2 + \left\|\hat{C}_f(\mathbf{r}) - C(\mathbf{r})\right\|_2^2 \right]$$
Training uses Adam ($\text{lr}: 5\times 10^{-4} \to 5\times 10^{-5}$ exponential decay, $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-7}$) for 100k–300k iterations (~1–2 days on 1× V100; ~30 s/frame to render 150–200M queries at test time).

### 1.5 Normalized Device Coordinates (NDC) for Forward-Facing Real Scenes (Paper Appendix C, Eqs. 7–26)
For unbounded forward-facing captures (LLFF datasets, camera looking along $-z$, far bound $f \to \infty$), NeRF warps the perspective frustum into the cube $[-1, 1]^3$ via the standard OpenGL perspective projection matrix $M$:
$$\pi(x, y, z) = \left(-\frac{f_{\text{cam}}}{W/2}\frac{x}{z},\; -\frac{f_{\text{cam}}}{H/2}\frac{y}{z},\; 1 + \frac{2n}{z}\right)^\top$$
After shifting ray origin $\mathbf{o}$ to the near plane $z = -n$ via $\mathbf{o}_n = \mathbf{o} + t_n \mathbf{d}$ ($t_n = -(n + o_z)/d_z$), a perspective ray $\mathbf{o} + t\mathbf{d}$ maps to a **straight ray** $\mathbf{o}' + t'\mathbf{d}'$ in NDC space with:
$$t' = \frac{t d_z}{o_z + t d_z} = 1 - \frac{o_z}{o_z + t d_z} \in [0, 1)$$
$$\mathbf{o}' = \begin{pmatrix} -\frac{f_{\text{cam}}}{W/2}\frac{o_x}{o_z} \\ -\frac{f_{\text{cam}}}{H/2}\frac{o_y}{o_z} \\ 1 + \frac{2n}{o_z} \end{pmatrix}, \qquad \mathbf{d}' = \begin{pmatrix} -\frac{f_{\text{cam}}}{W/2}\left(\frac{d_x}{d_z} - \frac{o_x}{o_z}\right) \\ -\frac{f_{\text{cam}}}{H/2}\left(\frac{d_y}{d_z} - \frac{o_y}{o_z}\right) \\ -\frac{2n}{o_z} \end{pmatrix}$$
Sampling $t'$ linearly in $[0, 1]$ yields **linear-in-disparity** ($1/z$) sampling from $n$ to $\infty$ in Euclidean space — directly motivating Nerfstudio's `LinearDisparitySampler` and Mip-NeRF 360's `SceneContraction` for $360^\circ$ unbounded scenes.

### 1.6 Paper Benchmarks & Ablations (Paper Tables 1 & 2)

| Benchmark | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Diffuse Synthetic $360^\circ$** (4 DeepVoxels scenes, $512^2$) | SRN / NV / LLFF / **NeRF** | 33.20 / 29.62 / 34.38 / **40.15** | 0.963 / 0.929 / 0.985 / **0.991** | 0.073 / 0.099 / 0.048 / **0.023** | 479 train views |
| **Realistic Synthetic $360^\circ$** (8 Blender scenes, $800^2$) | SRN / NV / LLFF / **NeRF** | 22.26 / 26.05 / 24.88 / **31.01** | 0.846 / 0.893 / 0.911 / **0.947** | 0.170 / 0.160 / 0.114 / **0.081** | 100 train views, non-Lambertian |
| **Real Forward-Facing** (8 LLFF scenes, $1008\times 756$) | SRN / LLFF / **NeRF** | 22.84 / 24.13 / **26.50** | 0.668 / 0.798 / **0.811** | 0.378 / **0.212** / 0.250 | 20–62 handheld views, COLMAP poses |

**Key Ablations on Realistic Synthetic $360^\circ$ (Table 2):**
- Complete Model ($L=10$, VD, $N_c=64, N_f=128$): **31.01 dB** / 0.947 SSIM / 0.081 LPIPS.
- No Positional Encoding: **28.77 dB** (−2.24 dB).
- No View Dependence: **27.66 dB** (−3.35 dB — largest single drop on specular Blender scenes).
- No Hierarchical Sampling ($N=256$ uniform): **30.06 dB** (−0.95 dB).
- Minimalist (No PE, No VD, No H): **26.67 dB** (−4.34 dB).
- 25 input images (1/4 of dataset): **27.78 dB** — still beats SRN, NV, and LLFF given all 100 images.

---

## 2. Nerfstudio Overview, Licensing, Dependencies & Modular Architecture

Nerfstudio (`v1.1.5`, UC Berkeley BAIR / KAIR) is a modular PyTorch framework unifying classical NeRFs, hash-grid/proposal-network NeRFs (`nerfacto`, `instant-ngp`), tensor-factorized fields (`tensorf`), neural implicit SDF surface models (`neus`, `neus-facto`), and explicit 3D Gaussian Splatting (`splatfacto`) under a single config/CLI/viewer/exporter architecture.

### Licensing & Dependency Footprint ([`LICENSE`](../reference/nerfstudio/LICENSE), [`pyproject.toml`](../reference/nerfstudio/pyproject.toml))
- **License:** **Apache-2.0** (permissive, commercially compatible).
- **Core runtime:** Python ≥ 3.8, `torch >= 1.13.1`, `torchvision`, `tyro >= 0.9.8` (typed dataclass → CLI generator), `jaxtyping` (runtime/static tensor shape annotations), `nerfacc == 0.5.2` (CUDA occupancy-grid raymarching & packed accumulation), `gsplat == 1.4.0` (CUDA tile-based 3D Gaussian rasterizer & densification strategies), optional **`tiny-cuda-nn` (`tcnn`)** (fused CUDA HashGrid + `FullyFusedMLP`), `viser == 1.0.0` (WebSocket 3D viewer), `open3d >= 0.16.0`, `pymeshlab`, `xatlas`, `trimesh`, `scikit-image`, `fpsample`, `tensorly`, `opencv-python-headless`.
- **Optional extras:** `[gen]` (`diffusers`, `transformers`, `accelerate`, `bitsandbytes` for `generfacto` SDS text-to-3D).

> **Android NDK Implication:** Nerfstudio is a desktop/server **Python + PyTorch + CUDA** training framework (`tcnn`, `nerfacc`, `gsplat` rely on NVIDIA CUDA kernels) and cannot run natively inside Android `libpocketscan.so`. However, its **Apache-2.0 mathematical designs** — especially depth-supervised volumetric losses, scale/shift-invariant monocular depth alignment, `SO3xR3` pose refinement, bilateral-grid exposure/ISP compensation, and hybrid neural-SDF/3DGS export workflows — provide directly applicable blueprints both for **on-device improvements** and for an optional **companion/cloud NeRF/3DGS export target** consuming PocketScan's captured keyframes + poses.

### Core Software Abstractions & Dataflow
Every subsystem is wired via the **`InstantiateConfig` factory pattern** ([`configs/base_config.py:45-53`](../reference/nerfstudio/nerfstudio/configs/base_config.py#L45-L53)): dataclasses carry a `_target: Type` field and expose `.setup(**kwargs)`, enabling `tyro` to synthesize deeply nested CLIs (`ns-train nerfacto --pipeline.model.predict-normals True ...`) and YAML serialization automatically.

```
ns-process-data (COLMAP / HLoc / Polycam / Record3D / Metashape / Video)
       │  transforms.json + images + optional depths/masks/sparse_pc.ply
       ▼
  DataParser (15 built-in parsers) ──► DataparserOutputs (Cameras, SceneBox, dataparser_transform/scale)
       │
       ▼
  DataManager (Vanilla | Parallel [RayBatchStream] | FullImage [3DGS])
       │  yields (RayBundle | Cameras, gt_batch)
       ▼
  Pipeline (VanillaPipeline | DynamicBatchPipeline)
       │  wraps DataManager + Model (+ optional DDP)
       ▼
  Model ──► CameraOptimizer ──► SceneCollider ──► RaySampler (Uniform/PDF/Proposal/Volumetric/NeuS)
       │                                              │
       │                                              ▼
       │                                       Field(RaySamples) ──► Renderers ──► Losses & Metrics
       ▼
  Trainer (AMP GradScaler, per-group Optimizers/Schedulers, TrainingCallbacks, Checkpoints)
       ├──► Viser Real-Time Web Viewer (RenderStateMachine, train_lock)
       └──► ns-export (pointcloud | tsdf | poisson | marching-cubes | gaussian-splat | cameras)
```

- **Extensibility via Plugins ([`plugins/registry.py:31-79`](../reference/nerfstudio/nerfstudio/plugins/registry.py#L31-L79)):** External research methods (e.g., `sdfstudio`, `lerf`, `dn-splatter`, `2dgs`) register via Python `importlib.metadata.entry_points(group="nerfstudio.method_configs")` (and `nerfstudio.dataparser_configs`) or the `NERFSTUDIO_METHOD_CONFIGS` env var, automatically appearing in `ns-train` without modifying Nerfstudio core.
- **Tensor Dataclasses ([`utils/tensor_dataclass.py`](../reference/nerfstudio/nerfstudio/utils/tensor_dataclass.py)):** `Cameras`, `RayBundle`, `Frustums`, and `RaySamples` inherit from `TensorDataclass`, giving arbitrary batch-shape broadcasting, slicing (`ray_bundle[indices]`), `.flatten()`, `.reshape()`, and `.to(device)` across nested dataclasses of tensors.

---

## 3. Coordinate Conventions, Camera Models, Rays & Data Pipeline

### 3.1 Coordinate Conventions & Camera Framing ([`cameras/cameras.py`](../reference/nerfstudio/nerfstudio/cameras/cameras.py), [`cameras/camera_utils.py`](../reference/nerfstudio/nerfstudio/cameras/camera_utils.py))
- **Camera Frame:** Right-handed **OpenGL** (`+X` right, `+Y` up, `-Z` forward), matching ARCore's raw GL poses and the original NeRF paper (opposite of PocketScan's internal CV convention `+Y` down, `+Z` forward). In [`cameras.py:595`](../reference/nerfstudio/nerfstudio/cameras/cameras.py#L595), normalized image coordinates flip `coord_stack[..., 1] *= -1` and perspective rays set `z = -1.0`.
- **World Frame:** Right-handed **Z-up** (`+Z` up). When ingesting COLMAP reconstructions, [`nerfstudio_dataparser.py:338-341`](../reference/nerfstudio/nerfstudio/data/dataparsers/nerfstudio_dataparser.py#L338-L341) tracks `applied_transform = [[0,1,0,0],[1,0,0,0],[0,0,-1,0]]` (swapping X/Y and flipping Z).
- **Pixel Coordinates:** `Cameras.get_image_coords()` ([`cameras.py:306-331`](../reference/nerfstudio/nerfstudio/cameras/cameras.py#L306-L331)) stores coordinates in `(y, x)` order with `pixel_offset = 0.5` (pixel centers at `(0.5, 0.5)` matching COLMAP, unlike OpenMVS's `(0, 0)`).
- **Pose Normalization (`auto_orient_and_center_poses`, [`camera_utils.py:528-627`](../reference/nerfstudio/nerfstudio/cameras/camera_utils.py#L528-L627)):**
  - **Orientation methods:**
    - `"up"` (default): rotates mean camera $+Y$ axis to world $[0, 0, 1]$ via Rodrigues formula (`rotation_matrix_between`).
    - `"vertical"`: total least-squares SVD on camera $+X$ axes ($\min_{\|\mathbf{u}\|=1}\|X\mathbf{u}\|_2$) to find the world vertical perpendicular to image horizons, with degeneracy check `S[1] > 0.17 * sqrt(N)` ($\cos 80^\circ$) falling back to projecting mean `up` onto the last two singular vectors.
    - `"pca"`: aligns principal directions of camera centers, with $Z$ as smallest variance axis.
  - **Centering methods:** `"poses"` (mean camera origin) vs. `"focus"` (`focus_of_attention`, [`camera_utils.py:488-525`](../reference/nerfstudio/nerfstudio/cameras/camera_utils.py#L488-L525): iterative least-squares intersection of optical axes $\mathbf{p}^* = (\frac{1}{N}\sum M_i^\top M_i)^{-1}(\frac{1}{N}\sum M_i^\top M_i \mathbf{o}_i)$ with $M_i = I - \mathbf{d}_i\mathbf{d}_i^\top$, pruning cameras behind the focus point).
  - **Scaling:** `auto_scale_poses=True` divides camera translations by $\max_i \|\mathbf{t}_i\|_\infty$ so camera origins lie inside $[-1, 1]^3$ (`SceneBox` default `[-1, 1]^3`).

### 3.2 Nine Supported Camera Models & Ray Generation ([`cameras/cameras.py:41-69, 513-805`](../reference/nerfstudio/nerfstudio/cameras/cameras.py#L41-L69))
`Cameras._generate_rays_from_coords()` stacks three coordinate grids per ray — `(x, y)`, `(x+1, y)`, `(x, y+1)` — to compute both unit ray directions **and** finite-difference solid-angle `pixel_area = ||d - d_x|| * ||d - d_y||` (plus `directions_norm` = unnormalized ray length for converting Z-depth to Euclidean ray distance):

| `CameraType` | Ray Generation / Unprojection | Distortion Handling |
| :--- | :--- | :--- |
| `PERSPECTIVE` | $(x', -y', -1)$ normalized | 10-iter 2D Newton `radial_and_tangential_undistort` ($k_1..k_4, p_1, p_2$; [`camera_utils.py:441-475`](../reference/nerfstudio/nerfstudio/cameras/camera_utils.py#L441-L475)) |
| `FISHEYE` | Equidistant: $\theta = \text{clip}(\|c\|, 0, \pi)$, $(\frac{\sin\theta}{\theta}c_x, \frac{\sin\theta}{\theta}c_y, -\cos\theta)$ | Same OpenCV Newton undistort before equidistant lift |
| `EQUIRECTANGULAR` | $\theta = -\pi x', \phi = \pi(0.5 - y')$, $(-\sin\theta\sin\phi, \cos\phi, -\cos\theta\sin\phi)$ | Distortion skipped |
| `OMNIDIRECTIONALSTEREO_{L,R}` | Equirectangular dirs + IPD (`0.064 m`) circular eye-offset origins | — |
| `VR180_{L,R}` | $\pm 90^\circ$ hemisphere dirs + horizontal $\pm \text{IPD}/2$ eye offset | — |
| `ORTHOPHOTO` | Constant direction $R[0,0,-1]^\top$; origins placed on image-plane grid | — |
| `FISHEYE624` | Project Aria 15/16-param `FisheyeRadTanThinPrism` (`k0..k5, p0..p1, s0..s3`): 5-iter analytical $2\times 2$ inverse Newton for tangential+thin-prism + 5-iter 1D Newton for radial $\theta$ ([`camera_utils.py:725-882`](../reference/nerfstudio/nerfstudio/cameras/camera_utils.py#L725-L882)) | Built-in exact inverse |

- **Image tiling (`update_tiling_intrinsics`, [`cameras.py:865-895`](../reference/nerfstudio/nerfstudio/cameras/cameras.py#L865-L895)):** Shifts $(c_x, c_y)$ and crops $(W, H)$ for high-res tiled COLMAP loading.

### 3.3 Ray Data Structures ([`cameras/rays.py`](../reference/nerfstudio/nerfstudio/cameras/rays.py))
- **`RayBundle`:** `origins`, `directions`, `pixel_area`, `camera_indices`, `nears`, `fars`, `times`, `metadata` (always carries `directions_norm`).
- **`Frustums`:** `origins`, `directions`, `starts`, `ends`, `pixel_area`, optional `offsets` (used by `DNeRFDistortion`). Exposes `get_positions()` (interval midpoint), `get_start_positions()` (used by `SDFField`), and `get_gaussian_blob()` (conical frustum → Mip-NeRF 3D Gaussian with `cone_radius = sqrt(pixel_area / pi)`).
- **`RaySamples`:** Wraps `Frustums` + `deltas` ($t_{i+1}-t_i$) + normalized spacing coordinates `spacing_starts/ends` $\in [0,1]$ + `spacing_to_euclidean_fn` (so proposal/distortion losses operate cleanly in warped $s$-space while fields evaluate in Euclidean world space). Implements both density-based `get_weights(densities)` (exact Eq. 3 via `cumsum` of $\sigma_i \delta_i$) and SDF alpha-based `get_weights_and_transmittance_from_alphas(alphas)` (via `cumprod(1 - alpha + 1e-7)`).

### 3.4 DataParsers, Pixel Samplers & Three DataManager Paradigms
- **15 Built-in DataParsers (`data/dataparsers/`):** `nerfstudio` (`transforms.json`, auto-downscale to `MAX_AUTO_RESOLUTION=1600`, depth/mask/3D-point loading), `colmap`, `blender`, `instant-ngp`, `sdfstudio`, `arkitscenes`, `scannet`, `scannetpp`, `phototourism`, `dnerf`, `dycheck`, `nuscenes`, `nerfosr`, `sitcoms3d`, `minimal`.
- **Pixel Samplers (`data/pixel_samplers.py`):**
  - `PixelSampler`: uniform random sampling across `(image, y, x)` with iterative rejection sampling for masks (falling back to `torch.nonzero` if mask is sparse after 100 attempts), solid-angle-uniform $\phi = \arccos(1 - 2u)/\pi$ sampling for equirectangular images, and circular disk sampling $r = R\sqrt{u}$ for fisheye crops.
  - `PatchPixelSampler` (patches for perceptual/gradient losses) and `PairPixelSampler` (adjacent pixel pairs within a radius for SparseNeRF `depth_ranking_loss`).
- **Three DataManagers (`data/datamanagers/`):**
  1. **`VanillaDataManager`** ([`base_datamanager.py`](../reference/nerfstudio/nerfstudio/data/datamanagers/base_datamanager.py)): Caches images in RAM (`float32` or `uint8`), samples rays on the main thread via `CacheDataloader` + `RayGenerator`. Supports `train_num_images_to_sample_from` / `train_num_times_to_repeat_images` for very large datasets (e.g., Phototourism).
  2. **`ParallelDataManager`** ([`parallel_datamanager.py`](../reference/nerfstudio/nerfstudio/data/datamanagers/parallel_datamanager.py)): Default for `nerfacto`; spawns `dataloader_num_workers=4` multiprocessing workers (`spawn`) running `RayBatchStream` to perform pixel sampling, unprojection, and `RayBundle` construction asynchronously off the training GPU thread (`prefetch_factor=10`).
  3. **`FullImageDatamanager`** ([`full_images_datamanager.py`](../reference/nerfstudio/nerfstudio/data/datamanagers/full_images_datamanager.py)): Default for `splatfacto`; yields full `(Camera, Image)` pairs rather than rays. Pre-undistorts images with OpenCV into CPU/GPU cache (auto-downgrading GPU→CPU cache if > 500 images), and supports **Farthest-Point Sampling (`fps`)** via `fpsample.bucket_fps_kdline_sampling` over `[cam_origin_xyz, 0.1 * unsampled_epochs]` to prevent oversampling densely clustered views.

---

## 4. Field Components: Encodings, Spatial/Temporal Distortions, MLPs & Activations

### 4.1 Positional & Grid Encodings ([`field_components/encodings.py`](../reference/nerfstudio/nerfstudio/field_components/encodings.py))
| Encoding | Mathematical Form / Structure | Backend | Used By |
| :--- | :--- | :--- | :--- |
| **`NeRFEncoding`** | $\sin/\cos(2\pi \cdot 2^{f_k} \mathbf{x})$; if `covs` provided, **Mip-NeRF IPE**: $\mathbb{E}[\sin(\mathcal{N}(\mu, \sigma^2))] = e^{-\frac{1}{2}\sigma^2}\sin(\mu)$ (`expected_sin`) | `torch` / `tcnn` | `vanilla-nerf`, `mipnerf`, `neus`, `nerfacto` normals |
| **`FFEncoding` / `RFFEncoding` / `PolyhedronFFEncoding`** | General Fourier basis $\sin/\cos(2\pi \cdot 2^{f_k} B^\top \mathbf{x})$ with IPE variance $\text{diag}(B^\top \Sigma B)$ (supports random Gaussian or Mip-NeRF 360 octahedron/icosahedron basis) | `torch` | Custom / Mip-NeRF 360 variants |
| **`HashEncoding`** | Instant-NGP multi-resolution $L$-level voxel grid ($N_{\min} \to N_{\max}$ geometric growth $b = \exp(\frac{\ln N_{\max} - \ln N_{\min}}{L-1})$), spatial XOR hash $(x \cdot 1 \oplus y \cdot 2654435761 \oplus z \cdot 805459861) \bmod 2^T$, trilinear interpolation of `features_per_level` | `tcnn` `HashGrid` (Linear/Smoothstep) + pure-`torch` fallback | `nerfacto`, `instant-ngp`, `neus-facto`, `HashMLPDensityField` |
| **`TensorCPEncoding`** | Rank-$R$ CANDECOMP/PARAFAC 1D line factors $\prod_{a\in\{x,y,z\}} \mathbf{v}_a[c]$ with `upsample_grid()` | `torch` (`F.grid_sample`) | `tensorf` (`cp`) |
| **`TensorVMEncoding`** | Vector-Matrix decomposition: 3 orthogonal 2D planes $\times$ 3 complementary 1D lines ($3R$ output dims) with `upsample_grid()` | `torch` (`F.grid_sample`) | `tensorf` (`vm`, default) |
| **`TriplaneEncoding` / `KPlanesEncoding`** | 3D (3 planes) or 4D spacetime (6 planes: `xy, xz, xt, yz, yt, zt`; time planes initialized to `1`) combined via product or sum | `torch` (`F.grid_sample`) | `tensorf` (`triplane`), dynamic NeRFs |
| **`SHEncoding`** | Real Spherical Harmonics up to degree `levels - 1` (`levels^2` dims; default `levels=4` → 16 dims, expects direction mapped to $[0, 1]$ via `(d + 1)/2`) | `tcnn` / `torch` | `nerfacto`, `instant-ngp` |

### 4.2 Spatial & Temporal Distortions
- **`SceneContraction` ([`field_components/spatial_distortions.py:39-90`](../reference/nerfstudio/nerfstudio/field_components/spatial_distortions.py#L39-L90)):** Mip-NeRF 360 unbounded space contraction:
  $$f(\mathbf{x}) = \begin{cases} \mathbf{x}, & \|\mathbf{x}\|_p \le 1 \\ \left(2 - \frac{1}{\|\mathbf{x}\|_p}\right)\frac{\mathbf{x}}{\|\mathbf{x}\|_p}, & \|\mathbf{x}\|_p > 1 \end{cases}$$
  - $p = 2$ (Frobenius/Euclidean): contracts $\mathbb{R}^3$ into a radius-2 sphere.
  - $p = \infty$ (`order=float("inf")`, **default for `nerfacto`, `instant-ngp`, `neus`**): contracts $\mathbb{R}^3$ into the cube $[-2, 2]^3$, which is then linearly mapped to $[0, 1]^3$ via `(x + 2) / 4` for optimal voxel utilization in `HashEncoding` (inner $[-1,1]^3$ gets $1/8$ of the hash volume linearly, exterior $[1, \infty)$ fills the outer shell in inverse distance).
  - For Mip-NeRF `Gaussians`, transforms covariances via first-order linearization $\Sigma' = J_f(\mu)\,\Sigma\,J_f(\mu)^\top$ computed automatically with `vmap(jacrev(contract_gauss))`.
- **`DNeRFDistortion` ([`field_components/temporal_distortions.py:55-92`](../reference/nerfstudio/nerfstudio/field_components/temporal_distortions.py#L55-L92)):** 4-layer 256-wide MLP mapping $(\gamma(\mathbf{x}), \gamma(t)) \mapsto \Delta\mathbf{x}$, stored as `Frustums.offsets` before querying the canonical static NeRF field.

### 4.3 MLPs, Density Activations & Autograd Normals
- **`MLP` & `MLPWithHashEncoding` ([`field_components/mlp.py`](../reference/nerfstudio/nerfstudio/field_components/mlp.py)):** When `implementation="tcnn"` and `layer_width in {16, 32, 64, 128}`, dispatches to `tcnn` **`FullyFusedMLP`** (keeps activations in CUDA shared memory / Tensor Cores); wider layers (`256`, e.g., `nerfacto-huge`) warn and fall back to slower `CutlassMLP`. `MLPWithHashEncoding` fuses the hash grid + MLP into a single `tcnn.NetworkWithInputEncoding` kernel.
- **`trunc_exp` ([`field_components/activations.py:27-54`](../reference/nerfstudio/nerfstudio/field_components/activations.py#L27-L54)):** Forward computes `exp(x)` in `fp32`; backward clamps `x` to `[-15, 15]` before multiplying by `exp(x)` to prevent gradient explosion/NaN under `fp16` mixed precision while allowing large dynamic range in $\sigma$.
- **Density-Gradient Normals ([`fields/base_field.py:86-107`](../reference/nerfstudio/nerfstudio/fields/base_field.py#L86-L107)):** `Field.get_normals()` differentiates pre-activation density w.r.t. `_sample_locations` via `torch.autograd.grad` and returns $\mathbf{n} = -\nabla_{\mathbf{x}}\tilde{\sigma} / \|\nabla_{\mathbf{x}}\tilde{\sigma}\|_2$.

---

## 5. Ray Samplers, Scene Colliders, Volumetric Renderers & Losses

### 5.1 Scene Colliders ([`model_components/scene_colliders.py`](../reference/nerfstudio/nerfstudio/model_components/scene_colliders.py))
Set `[nears, fars]` on `RayBundle` before sampling:
- **`NearFarCollider`**: Fixed `[near_plane, far_plane]`; resets `near_plane = 0.0` at eval/viewer time (`reset_near_plane=True`) to avoid clipping when the viewer camera flies close to surfaces while still suppressing near-camera floaters during training.
- **`AABBBoxCollider`**: Slab ray-box intersection against `SceneBox.aabb` (used by `tensorf`, `neus`).
- **`SphereCollider`**: Analytic quadratic ray-sphere intersection (used by `generfacto`).

### 5.2 Ray Samplers ([`model_components/ray_samplers.py`](../reference/nerfstudio/nerfstudio/model_components/ray_samplers.py))
- **`SpacedSampler` family:** Samples normalized bins $s \in [0, 1]$ (optionally stratified with per-sample or `single_jitter` per-ray randomness), then maps to Euclidean distance $t = g^{-1}(s\,g(t_f) + (1-s)\,g(t_n))$:
  - `UniformSampler` ($g(x)=x$), `LinearDisparitySampler` ($g(x)=1/x$), `SqrtSampler`, `LogSampler`.
  - **`UniformLinDispPiecewiseSampler`** (default initial sampler for `nerfacto`): $g(x) = x/2$ for $x < 1$ and $1 - \frac{1}{2x}$ for $x \ge 1$ — allocates the first half of samples **uniformly** inside unit distance and the second half **linearly in disparity** out to `far_plane=1000`.
- **`PDFSampler`:** Implements Paper §5.2 inverse-transform sampling on `spacing_starts/ends` with `histogram_padding=0.01`, zero-weight guard `eps=1e-5`, `torch.searchsorted`, optional `include_original` merge, and `.detach()` stop-gradient on bin edges.
- **`ProposalNetworkSampler` (Mip-NeRF 360):** Runs $K$ lightweight density-only proposal networks (`HashMLPDensityField`, no color head) iteratively refining sample PDFs (`256 → 96 → 48` final NeRF samples in `nerfacto`). Applies **power annealing** $w^\alpha$ where $\alpha(t) = \frac{b\cdot \tau}{(b-1)\tau + 1}$ ($b=10$, $\tau = \text{clip}(\text{step}/N, 0, 1)$) so early iterations sample broadly before sharpening. Only computes gradients through proposal networks every `update_sched(step)` iterations (ramping $1 \to 5$ over `proposal_warmup=5000` steps).
- **`VolumetricSampler` (Instant-NGP / NerfAcc):** Delegates raymarching to `nerfacc.OccGridEstimator.sampling()` (4-level 128³ binary occupancy cascade updated every step via `update_every_n_steps`), skipping empty voxels and opaque-terminated tails (`alpha_thre=0.01`, `cone_angle=0.004`), returning **packed** ragged samples + `ray_indices`.
- **`NeuSSampler`:** Starts with 64 uniform samples and performs `num_upsample_steps = 4` iterative SDF importance passes with fixed inverse-standard-deviation doubling $s_k = 64 \cdot 2^k$ ($64, 128, 256, 512$), using conservative `min(cos, prev_cos)` secant estimation to robustly bracket thin/grazing zero-crossings.

### 5.3 Renderers ([`model_components/renderers.py`](../reference/nerfstudio/nerfstudio/model_components/renderers.py))
- **`RGBRenderer`:** Composites $\hat{\mathbf{c}} = \sum_i w_i \mathbf{c}_i + (1 - \sum_i w_i)\mathbf{c}_{\text{bg}}$ (supporting dense tensors or `nerfacc.accumulate_along_rays` for packed samples). Supports `"random"` (per-ray random background during training to force empty space to zero density, matching `blend_background_for_loss_computation`), `"last_sample"` (default for unbounded `nerfacto`), `"black"`, `"white"`.
- **`DepthRenderer`:**
  - `"median"` (default in `nerfacto` for visualization & point-cloud export): finds the ray distance where $\text{cumsum}(w_i)$ first crosses `0.5` — dramatically cleaner than expected depth at occlusion silhouettes (no "flying pixels" averaged between foreground and background!).
  - `"expected"`: $\hat{d} = \frac{\sum_i w_i t_i}{\sum_i w_i + \epsilon}$, differentiable for depth supervision losses.
- **`AccumulationRenderer`**, **`NormalsRenderer`**, **`SHRenderer`**, **`UncertaintyRenderer`**, **`SemanticRenderer`**.

### 5.4 Regularization & Geometric Supervision Losses ([`model_components/losses.py`](../reference/nerfstudio/nerfstudio/model_components/losses.py))
| Loss | Formula / Mechanism | Purpose |
| :--- | :--- | :--- |
| **`interlevel_loss`** (Mip-NeRF 360) | $\sum_k \mathbb{E}\!\left[\frac{\max(0,\; w_{\text{nerf}} - \text{bound}(s_{\text{nerf}}, s_{\text{prop}}^{(k)}, w_{\text{prop}}^{(k)}))^2}{w_{\text{nerf}} + \epsilon}\right]$ (stop-grad on NeRF weights) | Distills NeRF's fine weight distribution into the fast proposal networks as an upper-bound envelope |
| **`distortion_loss`** (Mip-NeRF 360) | $\sum_{i,j} w_i w_j |m_i - m_j| + \frac{1}{3}\sum_i w_i^2 (s_{i+1}-s_i)$ in $s$-space | Consolidates ray weights into a single impulse; eliminates semi-transparent floaters and background collapse |
| **`orientation_loss`** (Ref-NeRF) | $\sum_i w_i \max(0, \mathbf{n}_i \cdot \mathbf{d})^2$ | Penalizes visible density-gradient normals pointing away from the camera |
| **`pred_normal_loss`** (Ref-NeRF) | $\sum_i w_i (1 - \mathbf{n}_{\text{grad}, i} \cdot \mathbf{n}_{\text{pred}, i})$ | Distills smooth predicted normals from noisy autograd density normals |
| **`ds_nerf_depth_loss`** (DS-NeRF) | $-\sum_i \log(w_i + \epsilon)\exp\!\left(-\frac{(t_i - d_{\text{gt}})^2}{2\sigma^2}\right)\delta_i$ | KL-divergence pulling ray termination distribution toward Gaussian around metric sensor/SfM depth |
| **`urban_radiance_field_depth_loss`** (URF) | $(d_{\text{gt}} - \hat{d})^2 + \sum_{|t_i - d_{\text{gt}}|\le \sigma} (w_i - \mathcal{N}(t_i; d_{\text{gt}}, \frac{\sigma}{3}))^2 + \sum_{t_i < d_{\text{gt}}-\sigma} w_i^2$ | Direct expected depth MSE + near-surface Gaussian matching + explicit **free-space carving** ($w_i \to 0$ in front of $d_{\text{gt}}$) |
| **`depth_ranking_loss`** (SparseNeRF) | Margin-hinge ranking loss on pixel pairs (`PairPixelSampler`) | Supervises NeRF with scale/shift-ambiguous monocular depth (no metric calibration needed) |
| **`ScaleAndShiftInvariantLoss`** (MiDaS / MonoSDF) | Closed-form $2\times 2$ least-squares $(s, b)$ alignment (`normalized_depth_scale_and_shift`) + MSE + 4-scale L1 gradient matching | Supervises `NeuS` with monocular depth priors (e.g. Omnidata / Depth Anything) |
| **`monosdf_normal_loss`** | $\|\hat{\mathbf{n}} - \mathbf{n}_{\text{gt}}\|_1 + (1 - \hat{\mathbf{n}}\cdot \mathbf{n}_{\text{gt}})$ | Supervises SDF volume-rendered normals with monocular normal priors |
| **`scale_gradients_by_distance_squared`** (Floaters No More) | Custom autograd hook multiplying $\partial \mathcal{L}/\partial (\sigma, \mathbf{c})$ by $\text{clip}(t^2, 0, 1)$ | Suppresses near-camera floater artifacts caused by high ray density near camera origins |
| **`BilateralGrid` + TV loss** ([`lib_bilagrid.py`](../reference/nerfstudio/nerfstudio/model_components/lib_bilagrid.py)) | Per-view $16\times 16\times 8$ 3D bilateral grid storing $3\times 4$ affine color transforms sliced by $(x, y, \text{luma})$ + 3D TV penalty | Absorbs per-frame auto-exposure, white balance, and ISP variations cleanly without polluting 3D geometry |

---

## 6. Model Zoo: Vanilla NeRF, Mip-NeRF, Nerfacto, Instant-NGP, TensoRF, NeuS & Splatfacto

### 6.1 Summary Comparison Matrix ([`configs/method_configs.py`](../reference/nerfstudio/nerfstudio/configs/method_configs.py))

| Method | Representation | Sampling / Rasterization | Scene Bounds | Pose Opt | Default Iters / Batch | Primary Strength |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **`vanilla-nerf`** | 2× 8-layer 256-w MLPs + `NeRFEncoding` | `Uniform(64)` + `PDF(128)` | Bounded (`NearFar 2..6`) | Off | 1M / 1024 rays | Educational baseline matching 2020 paper |
| **`mipnerf`** | 1× shared 8-layer MLP + IPE (`L=16`) | `Uniform(128)` + `PDF(128)` | Bounded | Off | 1M / 1024 rays | Anti-aliased multi-scale rendering |
| **`nerfacto`** | `HashEncoding` (16 lvls, $2^{19}$) + 2-layer 64-w MLP + SH(4) + 32-d appearance emb. | `UniformLinDispPiecewise` + 2× `HashMLPDensityField` proposal (`256→96→48`) | Unbounded ($L_\infty$ `SceneContraction`) | `SO3xR3` | 30k / 4096 rays (AMP) | Default real-world NeRF: fast (~10–15 min), robust |
| **`depth-nerfacto`** | Same as `nerfacto` + depth supervision | Same as `nerfacto` | Unbounded | `SO3xR3` | 30k / 4096 rays (AMP) | Metric/monocular RGB-D scenes (DS-NeRF / URF / SparseNeRF) |
| **`instant-ngp`** | `NerfactoField` (HashGrid + `FullyFusedMLP`) | `nerfacc.OccGridEstimator` (4-lvl 128³) + `DynamicBatchPipeline` (`262k` samples/step) | Unbounded or Bounded | Off | 30k / dynamic rays (AMP) | Ultra-fast training & rendering on bounded/unbounded |
| **`tensorf`** | `TensorVMEncoding` (16 density + 48 color comps, $128^3 \to 300^3$ progressive upsampling) | `Uniform(200)` + `PDF(50)` | Bounded (`AABBBox`) | Off (cfg) | 30k / 4096 rays (fp32) | Explicit low-rank tensor grid, no `tcnn` needed |
| **`neus`** | 8-layer 256-w `SDFField` (geometric sphere init, `Softplus(β=100)`, weight norm) + bg NeRF | `NeuSSampler` (64 uniform + 4×16 fixed-var upsample) | Bounded FG + unbounded BG | Off | 100k / 1024 rays (fp32) | Clean watertight zero-level-set surface & mesh extraction |
| **`neus-facto`** | HashGrid (`Smoothstep`) + 2-layer 256-w `SDFField` | 2× `HashMLPDensityField` proposal (`256→96→48`) | Bounded / Contracted | Off | 20k / 2048 rays (fp32) | 5× faster NeuS via proposal network + hash features |
| **`splatfacto`** (`-big`, `-mcmc`) | Explicit 3D Gaussians (`means, scales, quats, SH deg 3, opacities`) + optional `BilateralGrid` | `gsplat` tile-based differentiable EWA rasterizer (full images) | Unbounded (SfM point init) | Off (opt `SO3xR3`) | 30k / 1 full image (fp32) | Real-time 100+ FPS rendering, sharpest photo quality |

### 6.2 Exact Divergences: Original NeRF Paper vs. Nerfstudio `vanilla-nerf`
Comparing `arXiv:2003.08934v2` against [`models/vanilla_nerf.py`](../reference/nerfstudio/nerfstudio/models/vanilla_nerf.py) and [`fields/vanilla_nerf_field.py`](../reference/nerfstudio/nerfstudio/fields/vanilla_nerf_field.py) reveals seven concrete implementation differences:
1. **Positional Encoding frequency grid & $2\pi$ factor:** Paper Eq. 4 uses $\sin/\cos(2^k\pi p)$ for $k \in \{0, \dots, 9\}$ ($L=10$) and $k \in \{0, \dots, 3\}$ ($L=4$). Nerfstudio's `NeRFEncoding` multiplies by $2\pi$ ([`encodings.py:160`](../reference/nerfstudio/nerfstudio/field_components/encodings.py#L160)) and `vanilla_nerf.py:86-90` passes `num_frequencies=10, max_freq_exp=8.0` and `num_frequencies=4, max_freq_exp=4.0`, generating **fractional** powers via `torch.linspace(0, 8, 10)` and `linspace(0, 4, 4)` (and appends raw inputs via `include_input=True`).
2. **Density activation & noise:** Paper uses `ReLU` on $\sigma$ with $\mathcal{N}(0, 1)$ pre-activation noise on real scenes; Nerfstudio `DensityFieldHead` uses smooth **`nn.Softplus()`** with no noise injection ([`field_heads.py:109`](../reference/nerfstudio/nerfstudio/field_components/field_heads.py#L109)).
3. **Color head depth:** Paper Fig. 7 uses 1 hidden layer of 128 channels before the RGB linear+sigmoid output; `NeRFField` defaults to `head_mlp_num_layers=2` (two 128-wide ReLU layers) + `RGBFieldHead` ([`vanilla_nerf_field.py:45, 70-76`](../reference/nerfstudio/nerfstudio/fields/vanilla_nerf_field.py#L45-L76)).
4. **No NDC ray warping:** `vanilla-nerf` uses `NearFarCollider(2.0, 6.0)` with `BlenderDataParserConfig` (bounded synthetic scenes only); unbounded forward-facing NDC from Paper Appendix C is omitted in favor of `nerfacto`'s `SceneContraction`.
5. **Optimizer & batch size:** Paper uses Adam (`5e-4 → 5e-5` exponential decay) with 4,096 rays/batch; Nerfstudio `vanilla-nerf` uses `RAdam(lr=5e-4)` with **no LR decay scheduler** and 1,024 rays/batch ([`method_configs.py:351-368`](../reference/nerfstudio/nerfstudio/configs/method_configs.py#L351-L368)).
6. **PDF histogram padding:** `PDFSampler` adds `histogram_padding=0.01` before CDF inversion (borrowed from Mip-NeRF to prevent sample collapse).
7. **Temporal distortion hook:** `NeRFModel` natively supports `DNeRFDistortion` (`method_configs["dnerf"]`) via `Frustums.set_offsets()`.

### 6.3 Nerfacto Architecture Deep Dive ([`models/nerfacto.py`](../reference/nerfstudio/nerfstudio/models/nerfacto.py), [`fields/nerfacto_field.py`](../reference/nerfstudio/nerfstudio/fields/nerfacto_field.py))
`nerfacto` is Nerfstudio's engineered synthesis of Mip-NeRF 360, Instant-NGP, NeRF-W, Ref-NeRF, and BARF/SCNeRF:
- **Forward pass per batch of 4,096 rays:**
  1. `CameraOptimizer.apply_to_raybundle()` perturbs origins & directions with per-camera `SO3xR3` deltas (training only).
  2. `NearFarCollider(0.05, 1000.0)` sets bounds.
  3. `ProposalNetworkSampler` draws 256 `UniformLinDispPiecewise` samples → Proposal Net 0 (5-level HashGrid up to $128^3$, $2^{17}$ table, 16-w MLP) → PDF resample 96 → Proposal Net 1 (up to $256^3$) → PDF resample **48** final samples.
  4. `NerfactoField`: applies $L_\infty$ `SceneContraction` $\to [-2,2]^3 \to [0,1]^3$, queries 16-level HashGrid ($16 \to 2048$, $2^{19}$ table, 2 feats/level) + 2-layer 64-w `FullyFusedMLP` $\to (\tilde{\sigma}, \mathbf{f}_{\text{geo}} \in \mathbb{R}^{15})$, rectifies $\sigma = \bar{\sigma}_0 \cdot \text{trunc\_exp}(\tilde{\sigma})$ ($\bar{\sigma}_0 = 0.01$ in config).
  5. Color MLP (3-layer 64-w → Sigmoid RGB) concatenates `SHEncoding(levels=4)` (16-d) + $\mathbf{f}_{\text{geo}}$ (15-d) + per-image `Embedding(N, 32)` (at eval time, uses mean embedding across training images if `use_average_appearance_embedding=True`, or zeros).
  6. Optional branches: **Ref-NeRF** predicted normals (`mlp_pred_normals`), **NeRF-W** transient RGB/density/uncertainty (`mlp_transient`), and **Semantic-NeRF** logits (`mlp_semantics`, detached from geometry by default).
  7. Loss = `MSE_rgb + 1.0 * interlevel_loss + 0.002 * distortion_loss + camera_opt_L2` (+ optional `0.0001 * orientation_loss + 0.001 * pred_normal_loss`).

### 6.4 Neural Implicit Surfaces: `NeuS` & `NeuS-Facto` ([`fields/sdf_field.py`](../reference/nerfstudio/nerfstudio/fields/sdf_field.py), [`models/base_surface_model.py`](../reference/nerfstudio/nerfstudio/models/base_surface_model.py))
Standard density-based NeRFs (Vanilla NeRF, Nerfacto, Instant-NGP) lack a well-defined surface isovalue: density is noisy, hollow, and threshold-sensitive. **NeuS** (Wang et al. 2021) replaces $\sigma(\mathbf{x})$ with a continuous **Signed Distance Function** $f(\mathbf{x}) \in \mathbb{R}$ whose zero level set $\{\mathbf{x} : f(\mathbf{x}) = 0\}$ is the exact surface:
- **Geometric Sphere Initialization ([`sdf_field.py:213-236`](../reference/nerfstudio/nerfstudio/fields/sdf_field.py#L213-L236)):** Initializes the 8-layer `Softplus(beta=100)` + weight-norm MLP so $f(\mathbf{x}) \approx \pm(\|\mathbf{x}\|_2 - r_0)$ (sign controlled by `inside_outside=True` for indoor rooms vs. `False` for outside-in objects).
- **Unbiased Occlusion-Aware SDF → Alpha Conversion ([`sdf_field.py:276-325`](../reference/nerfstudio/nerfstudio/fields/sdf_field.py#L276-L325)):** Let $\Phi_s(x) = (1 + e^{-sx})^{-1}$ be the logistic CDF with learnable inverse standard deviation $s = \exp(10\cdot \text{variance})$ (`LearnedVariance`). Using ray-normal cosine $\cos\theta = \mathbf{d} \cdot \nabla f(\mathbf{x})$ (annealed from non-dead $-\text{ReLU}(-0.5\cos\theta+0.5)$ to $-\text{ReLU}(-\cos\theta)$ over 50k steps via `cos_anneal_ratio`):
  $$\hat{f}_{\text{prev}} = f(\mathbf{x}) - \frac{\delta}{2}\cos_{\text{iter}}, \quad \hat{f}_{\text{next}} = f(\mathbf{x}) + \frac{\delta}{2}\cos_{\text{iter}}, \quad \alpha_i = \text{clip}\!\left(\frac{\Phi_s(\hat{f}_{\text{prev}}) - \Phi_s(\hat{f}_{\text{next}}) + 10^{-5}}{\Phi_s(\hat{f}_{\text{prev}}) + 10^{-5}},\; 0,\; 1\right)$$
- **Color conditioned on surface normal & position:** Color MLP takes $(\mathbf{x}, \gamma(\mathbf{d}), \nabla f(\mathbf{x}), \mathbf{f}_{\text{geo}}, \mathbf{e}_{\text{app}})$.
- **Losses ([`base_surface_model.py:282-322`](../reference/nerfstudio/nerfstudio/models/base_surface_model.py#L282-L322)):**
  - Photometric **L1** loss + **Eikonal loss** $0.1\cdot \mathbb{E}\big[(\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 - 1)^2\big]$ enforcing valid unit-gradient SDF everywhere.
  - Optional foreground mask BCE (`0.01`), MonoSDF monocular normal loss (`monosdf_normal_loss`), and MonoSDF `ScaleAndShiftInvariantLoss` depth loss.
  - Unbounded background modeled by a separate `NeRFField` or `NerfactoField` sampled with `LinearDisparitySampler` beyond the AABB and composited via `bg_transmittance * rgb_bg`.
- **`neus-facto` ([`models/neus_facto.py`](../reference/nerfstudio/nerfstudio/models/neus_facto.py)):** Combines `SDFField` (`use_grid_feature=True`, `Smoothstep` HashGrid + shallow 2-layer MLP) with Nerfacto's 2-stage `ProposalNetworkSampler` + `interlevel_loss`, cutting training from 100k to 20k iterations.

### 6.5 3D Gaussian Splatting: `Splatfacto` ([`models/splatfacto.py`](../reference/nerfstudio/nerfstudio/models/splatfacto.py))
Diverging from implicit neural fields, `splatfacto` represents the scene as an explicit cloud of anisotropic 3D Gaussians $\{\mu_k, \log\mathbf{s}_k, \mathbf{q}_k, \text{logit}(o_k), \text{SH}_k\}$ initialized from SfM 3D points (scales initialized to mean 3-NN distance via `k_nearest_sklearn`, opacities at `logit(0.1)`):
- **Differentiable Rasterization (`gsplat`):** Converts OpenGL `c2w` to OpenCV `viewmat` via axis flip `[1, -1, -1]` (`get_viewmat`), projects 3D Gaussians to 2D ellipses, depth-sorts per tile, and alpha-blends full images in milliseconds (`render_mode="RGB"` or `"RGB+ED"` for expected depth). Supports `"antialiased"` EWA opacity compensation (Mip-Splatting style) alongside `"classic"`.
- **Progressive schedules:** Starts at $1/4$ image resolution (`num_downscales=2`), doubling every 3,000 steps; activates SH bands `0 → 1 → 2 → 3` every 1,000 steps.
- **Adaptive Density Control (two strategies):**
  - `DefaultStrategy`: clones small / splits large Gaussians where 2D screen-space gradient (`use_absgrad=True` default, AbsGS) exceeds `0.0008`, culls opacity `< 0.1` (or `0.005` in `splatfacto-big`), resets opacities every 3,000 steps, stops splitting at 15,000 steps.
  - `MCMCStrategy` (`splatfacto-mcmc`): treats Gaussians as samples from a probability distribution with SGLD noise injection (`noise_lr=5e5`), fixed point budget (`max_gs_num=1_000_000`), relocation of dead splats, and opacity/scale L1 regularization (`0.01` each).
- **Photometric Loss & ISP Handling:** $(1 - 0.2)\mathcal{L}_1 + 0.2(1 - \text{SSIM})$ + optional PhysGaussian scale-anisotropy penalty (`max_gauss_ratio=10.0`) + optional per-view **`BilateralGrid`** ($16\times 16\times 8$, TV weight `10`) to handle auto-exposure/white-balance shifts across handheld photos.

---

## 7. Training Engine, Joint Camera Pose Optimization & Viser Viewer

### 7.1 Trainer, Mixed Precision & Callbacks ([`engine/trainer.py`](../reference/nerfstudio/nerfstudio/engine/trainer.py))
- **Per-group Optimizers & Schedulers:** Models declare named parameter groups (`fields`, `proposal_networks`, `encodings`, `camera_opt`, `bilateral_grid`, or per-attribute Gaussian groups `means/scales/quats/features_dc/features_rest/opacities`), each with independent optimizer (`Adam`, `RAdam`), LR scheduler (`ExponentialDecay`, `CosineDecay`, `MultiStep`), and optional per-group `gradient_accumulation_steps`.
- **AMP & GradScaler ([`trainer.py:488-524`](../reference/nerfstudio/nerfstudio/engine/trainer.py#L488-L524)):** Runs `torch.autocast` when `mixed_precision=True` (enabled for `nerfacto`/`instant-ngp`, disabled for `neus`/`tensorf`/`splatfacto` where fp16 hurts SDF gradients or Gaussian covariances). Guards scheduler stepping via `if scale <= self.grad_scaler.get_scale(): scheduler_step_all(step)` so skipped overflow steps don't advance LR schedules.
- **Callback Lifecycle:** `BEFORE_TRAIN_ITERATION`, `AFTER_TRAIN_ITERATION`, `AFTER_TRAIN` drive proposal annealing, occupancy-grid updates, TensoRF grid upsampling + optimizer re-initialization, NeuS cosine annealing, and `gsplat` densification/pruning.
- **Dynamic Batching (`DynamicBatchPipeline`, [`pipelines/dynamic_batch.py`](../reference/nerfstudio/nerfstudio/pipelines/dynamic_batch.py)):** Used by `instant-ngp` to keep GPU utilization constant as occupancy grids sparsify: rescales `num_rays_per_batch *= target_num_samples / observed_samples` (`target_num_samples = 262,144`) every iteration.

### 7.2 Joint Camera Pose Optimization ([`cameras/camera_optimizers.py`](../reference/nerfstudio/nerfstudio/cameras/camera_optimizers.py), [`cameras/lie_groups.py`](../reference/nerfstudio/nerfstudio/cameras/lie_groups.py))
- Stores learnable 6-DoF tangent vectors $\boldsymbol{\xi}_i = (\mathbf{v}_i, \boldsymbol{\omega}_i) \in \mathbb{R}^6$ per training camera (zero-initialized), supporting two exponential maps:
  - **`SO3xR3` (recommended default):** Direct product $SO(3) \times \mathbb{R}^3$ — Rodrigues exponential map on $\boldsymbol{\omega}_i$ (`clamped` at $\|\boldsymbol{\omega}\| \ge 10^{-2}$ via `clamp(nrms, 1e-4).sqrt()`) with decoupled translation $\mathbf{t}_i = \mathbf{v}_i$. Faster and better-conditioned under Adam than coupled $\mathfrak{se}(3)$.
  - **`SE3`:** Full $\exp_{\mathfrak{se}(3)}$ with exact left Jacobian $V(\boldsymbol{\omega})\mathbf{v}$ and Taylor approximations below $\theta < 10^{-2}$.
- **Regularization (`get_loss_dict`, [`camera_optimizers.py:173-179`](../reference/nerfstudio/nerfstudio/cameras/camera_optimizers.py#L173-L179)):**
  $$\mathcal{L}_{\text{cam}} = \lambda_t \cdot \frac{1}{N}\sum_i \|\mathbf{v}_i\|_2 + \lambda_r \cdot \frac{1}{N}\sum_i \|\boldsymbol{\omega}_i\|_2 \qquad (\lambda_t = 10^{-2},\; \lambda_r = 10^{-3})$$
  *(Note: despite field names `trans_l2_penalty` / `rot_l2_penalty`, the code computes mean Euclidean norm $\|\cdot\|_2$, not squared norm $\|\cdot\|_2^2$!)*
- **Application subtlety:** `apply_to_raybundle` adds $\mathbf{t}_i$ to world origins and left-multiplies world directions by $R_i$ (`origins + t`, `R @ d`), and `apply_to_camera` does the same (`[R @ R_c2w | t_c2w + t]`) — meaning the perturbation acts as a **world-frame rotation about the camera's own optical center** plus a world-frame translation, rather than a left-SE(3) transform rotating the origin too.

### 7.3 Real-Time Interactive Viewer ([`viewer/viewer.py`](../reference/nerfstudio/nerfstudio/viewer/viewer.py))
Powered by **`viser`** (WebSocket + React/Three.js client):
- Shares the live model with the training loop via `self.train_lock` (`threading.Lock`).
- Uses a `RenderStateMachine` that dynamically scales down render resolution while the user drags the camera (`low_move` → `low_static` → `high`), streaming JPEG/PNG frames + optional depth compositing so training frustums, OBB crop boxes, and spline camera paths occlude properly against the live NeRF/3DGS render.

---

## 8. Geometry Extraction, TSDF/Marching-Cubes/Poisson Meshing & Neural Texturing

Nerfstudio provides six export subcommands in [`scripts/exporter.py`](../reference/nerfstudio/nerfstudio/scripts/exporter.py) (`ns-export`):

| Subcommand | Algorithm | Best For | Output |
| :--- | :--- | :--- | :--- |
| **`pointcloud`** | Loops `next_train` rays, back-projects $\mathbf{o} + d\mathbf{d}$ where `alpha > 0.5`, OBB-crops, applies Open3D `remove_statistical_outlier(nb_neighbors=20, std_ratio=10.0)`, optionally re-orients normals toward camera ([`exporter_utils.py:72-218`](../reference/nerfstudio/nerfstudio/exporter/exporter_utils.py#L72-L218)) | Quick visualization, external meshing | `point_cloud.ply` (UInt8 RGB) |
| **`poisson`** | Generates 1M-point cloud with model normals (or Open3D PCA normals), runs Open3D **Screened Poisson** (`depth=9`), trims bottom 10% vertex-density quantile (`densities < quantile(0.1)`), optionally decimates via PyMeshLab QEM (`50k` faces) & bakes NeRF texture | `nerfacto` with `predict_normals=True` | `poisson_mesh.ply` + textured `mesh.obj` |
| **`tsdf`** | Renders undistorted RGB-D along all training cameras (`downscale_factor=2`), fuses into a dense PyTorch GPU `TSDF` grid (default $128^3$ or $256^3$, `truncation_margin = 5 × voxel_size`), runs `skimage.measure.marching_cubes(level=0)`, optional QEM + NeRF texture ([`tsdf_utils.py`](../reference/nerfstudio/nerfstudio/exporter/tsdf_utils.py)) | Any NeRF with clean depth maps (`nerfacto`, `depth-nerfacto`) | `tsdf_mesh.ply` + textured `mesh.obj` |
| **`marching-cubes`** | **4-level coarse-to-fine SDF pyramid** (`AvgPool3d(2)` → `Upsample(2)`) over $512^3$ tiles (total resolution multiple of 512, default `1024`), pruning voxels with `|sdf| >= threshold` at each level before `skimage.measure.marching_cubes` ([`marching_cubes.py`](../reference/nerfstudio/nerfstudio/exporter/marching_cubes.py)) | `neus`, `neus-facto` (`SDFField` required) | `sdf_marching_cubes_mesh.ply` + textured `mesh.obj` |
| **`gaussian-splat`** | Filters NaN/Inf and low-opacity splats (`logit < -5.5373`, i.e. $\alpha < 1/255$), transposes `f_rest` to Inria SH layout, writes binary little-endian PLY | `splatfacto` | `splat.ply` |
| **`cameras`** | Exports post-`CameraOptimizer` poses (`transforms_train.json`, `transforms_eval.json`) | Downstream pipelines | JSON |

### Neural Texture Baking ([`exporter/texture_utils.py`](../reference/nerfstudio/nerfstudio/exporter/texture_utils.py))
Rather than using per-vertex colors, `export_textured_mesh()` bakes a high-resolution UV atlas (`material_0.png` + `.mtl` + `.obj`) directly from the radiance field:
1. **UV Parameterization:** Either **`xatlas`** (`unwrap_mesh_with_xatlas`, default `2048×2048`, brute-force chunked barycentric rasterization in PyTorch) or **`custom`** (`unwrap_mesh_per_uv_triangle`: packs every pair of triangles into a square tile with a 3-px diagonal gap and `px_per_uv_triangle` resolution).
2. **Surface-Normal Ray Querying ([`texture_utils.py:374-403`](../reference/nerfstudio/nerfstudio/exporter/texture_utils.py#L374-L403)):** For every texel, interpolates 3D surface point $\mathbf{p}$ and inward direction $\mathbf{d} = -\mathbf{n}$, computes ray length $L = 2 \times \text{mean\_edge\_length}$, offsets the ray origin backward $\mathbf{o} = \mathbf{p} - \frac{L}{2}\mathbf{d}$ with `[near=0, far=L]`, and volume-renders a short ray piercing the surface through the NeRF to bake anti-aliased surface color into the texture atlas.

---

## 9. Comparison with PocketScan, Source-Verified Pitfalls & Actionable Takeaways

### 9.1 Architectural Comparison: PocketScan vs. NeRF / NeuS / 3DGS

| Dimension | PocketScan (Current On-Device Pipeline) | NeRF (`nerfacto` / `depth-nerfacto`) | Neural SDF (`neus-facto`) | 3DGS (`splatfacto`) |
| :--- | :--- | :--- | :--- | :--- |
| **Scene Representation** | Explicit hashed `ScalableTSDFVolume` (4–6 mm voxels) | Implicit HashGrid + MLP ($\sigma, \mathbf{c}$) | Implicit HashGrid + MLP ($f_{\text{SDF}}, \mathbf{c}$) | Explicit 3D Gaussians + SH |
| **Geometry Source** | Feed-forward MonoDepth (`DA2`/`MoGe-2`/`DepthPro2`) + ARCore sparse metric alignment | Multi-view photometric volume rendering (+ optional depth prior) | Multi-view photometric + Eikonal SDF (+ optional MonoSDF priors) | SfM point init + photometric densification |
| **Optimization Speed** | **Real-time online** (0 s post-capture wait + few sec g2o BA & MC) | Minutes (desktop CUDA GPU) | 10–30 min (desktop CUDA GPU) | 2–10 min (desktop CUDA GPU) |
| **Mesh Quality** | Direct watertight Marching Cubes; vulnerable to depth noise/double walls | Indirect (TSDF/Poisson over rendered depths); noisy raw density | **Highest-fidelity smooth watertight meshes** | Poor native mesh (needs 2DGS / SuGaR / TSDF) |
| **View-Dependent Appearance** | Lambertian vertex colors | Full continuous specularities | Full continuous specularities | Full continuous SH specularities at 100+ FPS |
| **Mobile Feasibility** | Runs 100% on-device Android CPU/NPU (no training loop) | Offline / desktop or cloud only (training) | Offline / desktop or cloud only | **Mobile rendering** viable (WebGL/Vulkan/Metal); training still GPU-heavy |

### 9.2 Source-Verified Pitfalls & Bugs Found in `reference/nerfstudio`
When referencing or adapting Nerfstudio code, watch out for these concrete bugs verified directly in the repository:
1. **Inverted appearance embedding flag in `Instant-NGP` ([`models/instant_ngp.py:100`](../reference/nerfstudio/nerfstudio/models/instant_ngp.py#L100)):** `appearance_embedding_dim=0 if self.config.use_appearance_embedding else 32` — the ternary condition is inverted, enabling a 32-dim embedding when `use_appearance_embedding=False` (default) and disabling it when `True`.
2. **TSDF exporter weight clamping & missing $z > 0$ frustum guard ([`exporter/tsdf_utils.py:224-258`](../reference/nerfstudio/nerfstudio/exporter/tsdf_utils.py#L224-L258)):**
   - `self.weights[valid] = torch.clamp(total_weights, max=1.0)` caps accumulated weight at `1.0` instead of a large max weight (e.g., 100), turning multi-view TSDF integration into a `0.5` exponential moving average biased heavily toward the last camera frame.
   - `voxel_depth = sqrt(x^2 + y^2 + z^2)` is always positive, and `valid_points` checks `(voxel_depth > 0)` instead of `(voxel_cam_coords_z > 0)` — voxels **behind** the camera can project into the image with negative $z$ and corrupt the TSDF!
3. **Broken LR milestone typo in `neus-facto` ([`configs/method_configs.py:555`](../reference/nerfstudio/nerfstudio/configs/method_configs.py#L555)):** `MultiStepSchedulerConfig(max_steps=20001, milestones=(10000, 1500, 18000))` has `1500` instead of `15000`.
4. **Fractional frequency exponents in `vanilla-nerf` and `mipnerf` ([`models/vanilla_nerf.py:86-90`](../reference/nerfstudio/nerfstudio/models/vanilla_nerf.py#L86-L90), [`models/mipnerf.py:62-66`](../reference/nerfstudio/nerfstudio/models/mipnerf.py#L62-L66)):** Passing `num_frequencies=10, max_freq_exp=8.0` produces non-integer exponents via `linspace(0, 8, 10)` instead of the paper's `0..9`.
5. **World-space vs. local-space `CameraOptimizer` convention ([`cameras/camera_optimizers.py:143-171`](../reference/nerfstudio/nerfstudio/cameras/camera_optimizers.py#L143-L171)):** `apply_to_raybundle` / `apply_to_camera` decouple translation from rotation (`R @ R_c2w`, `t_c2w + t`), whereas `Cameras._generate_rays_from_coords` right-multiplies `pose_utils.multiply(c2w, camera_opt_to_camera)` — do not mix the two paths.
6. **Non-squared L2 penalty in `CameraOptimizer` ([`camera_optimizers.py:175-179`](../reference/nerfstudio/nerfstudio/cameras/camera_optimizers.py#L175-L179)):** Uses `.norm(dim=-1).mean()` (un-squared Euclidean norm, non-smooth at zero) despite config names `trans_l2_penalty` / `rot_l2_penalty`.
7. **Sequential Python loop in `ExportGaussianSplat.write_ply` ([`scripts/exporter.py:546-552`](../reference/nerfstudio/nerfstudio/scripts/exporter.py#L546-L552)):** Writes 1M Gaussians scalar-by-scalar in nested Python loops (slow on large scenes; structured NumPy array `.tobytes()` is ~100× faster).

### 9.3 Actionable Takeaways for PocketScan
1. **Export PocketScan Captures Directly to Nerfstudio (`transforms.json` + Metric Depths + Sparse Points):**
   - PocketScan already captures calibrated keyframes (`fl_x, fl_y, cx, cy, w, h`), refined poses from `PoseGraphOptimizer` (easily converted back from CV to Nerfstudio OpenGL via `diag(1, -1, -1)`), aligned metric depth maps, and sparse ARCore 3D landmarks.
   - Adding a lightweight `transforms.json` + `sparse_pc.ply` exporter (or host conversion script in `scripts/benchmark/`) would let users optionally feed any PocketScan scan straight into **`ns-train depth-nerfacto`**, **`ns-train neus-facto`**, or **`ns-train splatfacto`** for offline photorealistic view synthesis or ultra-smooth neural-SDF meshing — and gives PocketScan an additional desktop benchmark oracle on `phone`/`piano`/`table2`/`table_scene`/`office`.
2. **Adopt `SO3xR3` Decoupled Pose Parameterization Lessons & World-Origin Centering:**
   - Nerfstudio's empirical finding that `SO3xR3` (rotation about the camera center decoupled from translation) converges faster and more stably than coupled `SE(3)` aligns closely with PocketScan's camera-centered pose-graph intuition; similarly, `auto_orient_and_center_poses` (`vertical` SVD + `focus_of_attention`) is a clean, lightweight algorithm for automatically centering/orienting exported PocketScan `.glb` meshes so they open upright and centered in viewers.
3. **Borrow MonoSDF / MiDaS Multi-Scale Gradient Alignment & Bilateral Exposure Compensation:**
   - PocketScan's `MetricDepthAligner` aligns monocular inverse depth to sparse ARCore anchors via `(scale, shift, tilt_u, tilt_v)`. Nerfstudio's `ScaleAndShiftInvariantLoss` ([`losses.py:448-514`](../reference/nerfstudio/nerfstudio/model_components/losses.py#L448-L514)) highlights that matching **multi-scale spatial gradients** (discontinuities) is just as important as per-pixel depth residuals.
   - PocketScan's TSDF vertex coloring currently averages raw RGB across keyframes whose mobile auto-exposure / white balance drifts over a walkaround (especially visible on `piano` and `office`). A lightweight per-keyframe affine color / low-res bilateral-grid gain-bias solver (inspired by `lib_bilagrid.py`) applied before TSDF color integration would eliminate color seam banding with negligible CPU cost.
4. **Surface-Normal Short-Ray Baking & Median-vs-Expected Depth Distinction:**
   - `DepthRenderer(method="median")` vs. `"expected"` reinforces why PocketScan's silhouette Sobel masking + median/truncated TSDF fusion is essential to prevent flying pixels at depth discontinuities.
   - `texture_utils.py`'s `xatlas` UV unwrapping + surface-normal color projection illustrates a clean offline/post-processing path if PocketScan ever upgrades from vertex-colored `.glb` exports to UV-textured meshes.
5. **Hybrid Future Direction (On-Device Real-Time TSDF → Optional 3DGS Refinement):**
   - Pure MLP/HashGrid NeRFs (`vanilla-nerf`, `nerfacto`, `neus`) remain impractical to *train* on-device on Android due to tens of millions of ray-march MLP evaluations per scene. In contrast, PocketScan's aligned metric depth + TSDF mesh provides an **exceptionally dense, geometrically accurate initialization** for `splatfacto` (far denser than COLMAP sparse points), dramatically reducing Gaussian Splatting training iterations and floater artifacts if paired with a companion GPU server or future mobile Vulkan/WebGPU 3DGS pipeline.

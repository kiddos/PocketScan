# PocketScan Documentation

## Implementation & Algorithm Notes

| Document | Target Code | Focus |
| :--- | :--- | :--- |
| [pipeline_diagram.html](pipeline_diagram.html) | [`app/src/main/cpp/src/reconstruction_pipeline.cpp`](../app/src/main/cpp/src/reconstruction_pipeline.cpp) | Interactive standalone architecture diagram of the 3-thread reconstruction pipeline, lock-free queues, SIFT/BA feedback loops, and pluggable export modes. |
| [ICP_NOTES.md](ICP_NOTES.md) | [`app/src/main/cpp/src/pose_graph_optimizer.cpp`](../app/src/main/cpp/src/pose_graph_optimizer.cpp) | Projective point-to-plane ICP derivation, Gauss–Newton normal equations ($H$, $b$), multi-modal sensor fusion, and directional degeneracy gating. |

## Reference Library Notes

Architecture, algorithm, and mathematical notes for the upstream reference repositories under [`reference/`](../reference/), distilled for PocketScan's on-device Android 3D reconstruction pipeline.

| Library | Notes | Reference Repo | Focus |
| :--- | :--- | :--- | :--- |
| **g2o** | [g2o.md](g2o.md) | [`reference/g2o`](../reference/g2o) | Sparse graph optimization, Levenberg–Marquardt, Schur complement solvers, robust kernels, and BSD-only Android NDK integration. |
| **COLMAP** | [colmap.md](colmap.md) | [`reference/colmap`](../reference/colmap) | SfM/MVS pipeline, 19 camera models, front-end matching & DEGENSAC, Incremental/Hierarchical/GLOMAP SfM, Ceres/Caspar BA, PatchMatch MVS, and meshing. |
| **OpenSfM** | [opensfm.md](opensfm.md) | [`reference/opensfm`](../reference/opensfm) | C++17/Python hybrid SfM architecture, spherical/perspective cameras, minimal solvers, geo-alignment, Ceres BA, and CPU PatchMatch MVS. |
| **AliceVision** | [alicevision.md](alicevision.md) | [`reference/alicevision`](../reference/alicevision) | MPL-2.0 SfM/MVS pipeline, A-Contrario RANSAC, Local BA graph cutting, plane-sweeping SGM depth, 3D Delaunay graph-cut meshing, denoising, and multi-band texturing. |
| **ORB-SLAM3** | [orb_slam3.md](orb_slam3.md) | [`reference/ORB_SLAM3`](../reference/ORB_SLAM3) | GPLv3 real-time Visual, Visual-Inertial & Multi-Map (Atlas) SLAM, Pinhole/Kannala–Brandt fisheye models, Forster IMU preintegration, 3-stage MAP VI-init, 3-KF place recognition, and custom 4-DoF/6-DoF/7-DoF g2o factor graphs. |
| **OpenMVG** | [openmvg.md](openmvg.md) | [`reference/openmvg`](../reference/openmvg) | MPL-2.0 SfM library, 6 camera models (Pinhole/Brown/Fisheye/Spherical), SIFT/AKAZE/HNSW/CascadeHash front-end, A-Contrario RANSAC, L∞ convex LP (OSI/CLP), Incremental v1/v2, Global (L1/L2 rotation, SoftL1/L∞/LiGT translation) & Stellar SfM, Ceres BA, and OpenMVS bridge. |
| **OpenMVS** | [openmvs.md](openmvs.md) | [`reference/openmvs`](../reference/openmvs) | AGPL-3.0 dense MVS pipeline, CPU/CUDA/HIP/Metal PatchMatch Stereo (ACMH + texture-gated smoothness + spherical warp), calibrated posterior confidence, multi-view tSGM, contradiction-guarded fusion, CGAL Delaunay + `TetraFlow` IBFS meshing, `halfmesh` cleaning, variational photometric refinement, and LBP/Poisson texturing. |
| **Open3D** | [open3d.md](open3d.md) | [`reference/open3d`](../reference/open3d) | MIT C++17/Python 3D library (`v0.20.0`), Core Tensor engine (CPU/CUDA/SYCL), Legacy `ScalableTSDFVolume` vs. Tensor `VoxelBlockGrid`, Registration/ICP/PoseGraph/ColorMap/SLAM/SLAC pipelines, Filament/Vulkan rendering, and a line-by-line comparison with PocketScan's custom `open3d_mobile.cpp`. |
| **Nerfstudio (NeRF / 3DGS)** | [nerfstudio.md](nerfstudio.md) | [`reference/nerfstudio`](../reference/nerfstudio) | Apache-2.0 neural rendering & 3DGS framework plus Mildenhall et al. (2020) NeRF paper derivation: 5D radiance fields, volume rendering, positional/hash/tensor encodings, Mip-NeRF 360 contraction & proposal sampling, `nerfacto`, `depth-nerfacto`, `instant-ngp`, `tensorf`, `neus`/`neus-facto`, `splatfacto` (`gsplat`), `SO3xR3`/`SE3` pose optimization, and TSDF/Poisson/Marching-Cubes/texture exporters. |

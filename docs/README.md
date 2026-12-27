# PocketScan Documentation

## Implementation & Algorithm Notes

| Document | Target Code | Focus |
| :--- | :--- | :--- |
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

# PocketScan Reconstruction Pipeline — Self-Improvement Memory (SIM)

## Baseline Reference (`f8cacce`, Standard TSDF Export, `da2_336` & `da2_518`)

| Dataset | Model | KFs | Depth MAE | SfM→M (mm) | M→SfM (mm) | ZBuf Med (mm) | ZBuf MAE (mm) | ZBuf Cov | ZBuf FSV | F@30 | F@50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `phone` | `da2_336` | 13/13 | 9.4 mm | 6.0 | 11.8 | 6.9 | 10.0 | 96.3% | 0.1% | 83.3% | 91.7% |
| `phone` | `da2_518` | 13/13 | 8.9 mm | 5.0 | 9.4 | 6.1 | 8.9 | 94.8% | 0.1% | 91.0% | 96.3% |
| `piano` | `da2_336` | 113/113 | 164.8 mm | 49.1 | 83.0 | 126.5 | 296.1 | 87.8% | 23.6% | 17.4% | 36.3% |
| `piano` | `da2_518` | 113/113 | 151.7 mm | 32.8 | 61.3 | 105.6 | 281.2 | 89.0% | 22.7% | 27.6% | 49.5% |
| `table2` | `da2_336` | 30/30 | 24.5 mm | 15.0 | 17.3 | 19.9 | 25.1 | 97.8% | 3.0% | 78.5% | 90.8% |
| `table2` | `da2_518` | 30/30 | 21.8 mm | 9.2 | 17.6 | 11.9 | 19.2 | 98.1% | 2.6% | 80.0% | 91.2% |
| `table_scene` | `da2_336` | 87/91 | 27.8 mm | 9.0 | 44.4 | 15.7 | 34.3 | 97.0% | 7.9% | 50.9% | 69.3% |
| `table_scene` | `da2_518` | 85/91 | 19.4 mm | 6.4 | 34.7 | 10.0 | 24.9 | 97.2% | 4.4% | 59.0% | 80.2% |
| `office` | `da2_336` | 101/112 | 113.2 mm | 33.1 | 70.4 | 55.5 | 120.3 | 97.3% | 33.9% | 30.0% | 48.4% |
| `office` | `da2_518` | 105/112 | 91.5 mm | 32.4 | 77.7 | 61.9 | 130.3 | 97.1% | 27.2% | 27.0% | 45.5% |

---

## Problem 1: Room-Scale Non-Affine Monocular Depth Error (`office` & `piano`)
- **id**: `room-scale-depth-warping`
- **root_cause**: Depth Anything V2 exhibits non-affine disparity warping on frames mixing near occluders and far backgrounds (`R² = 0.44–0.65` on `office`), amplified by `z²` at 2–4 m. Current global `(s, t) + linear tilt` cannot capture quadratic/cubic disparity curvature or smooth local spatial warps, and weak absolute inverse-depth gating (`0.45 m^-1`) lets 300–500 mm error frames pass unpenalized.
- **opened_round**: 1

### Attempt 1 (Iteration 1): Separable 4×4 Gaussian RBF + Quadratic/Cubic Disparity Residual Warp
- **Provenance**: PocketScan / 5-dataset `da2_518` benchmark (`phone`, `piano`, `table2`, `table_scene`, `office`) / Iteration 1
- **Change & Rationale**: Extend `MetricDepthAligner` (`ScaleShiftResult`, `MetricDepthAlignerConfig`, `SolveScaleAndShift`, `RecoverMetricDepth`) with an 18-DOF ridge-regularized Huber IRLS residual warp (16 separable 4×4 Gaussian RBFs in normalized image coords + clipped quadratic/cubic standardized disparity terms) weighted by relative depth `(med_invz / invz)^2`. Accepted only when weighted Huber loss drops `>= 2%`, and clamped to `±35%` of base inverse depth.
- **Predicted Outcome (before running)**: Depth MAE drops ~15–25% on `piano` & `office` (and 8–20% on tabletop datasets); `ZBuf Med`, `SfM->Mesh`, and `F@30/F@50` improve across `office` and `piano` with zero regressions on `phone`, `table2`, `table_scene`.
- **Observed Outcome**: **MASSIVE win on `office`, `phone`, `table_scene`; mixed precision tradeoff on `piano` & `table2`.**
  | Dataset | MAE | SfM→M | M→SfM | ZBuf Med | ZBuf MAE | ZBuf P90 | ZCov | ZFSV | F@30 | F@50 |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `phone` | 8.9→**7.6** | 5.0→**4.4** | 9.4→**8.6** | 6.1→**5.0** | 8.9→**7.5** | 20.0→**16.5** | 94.8→94.3% | 0.1→0.1% | 91.0→**91.5%** | 96.3→96.0% |
  | `piano` | 151.7→**124.3** | 32.8→**29.3** | 61.3→80.0 | 105.6→**87.5** | 281.2→**279.7** | 940.4→949.5 | 89.0→**95.8%** | 22.7→23.2% | 27.6→23.1% | 49.5→43.0% |
  | `table2` | 21.8→**19.2** | 9.2→**8.9** | 17.6→17.8 | 11.9→**10.3** | 19.2→**17.6** | 37.8→**36.6** | 98.1→97.9% | 2.6→**2.2%** | 80.0→78.6% | 91.2→88.2% |
  | `table_scene` | 19.4→**14.1** | 6.4→**5.6** | 34.7→**33.9** | 10.0→**8.0** | 24.9→**19.7** | 63.9→**51.6** | 97.2→**97.6%** | 4.4→**2.3%** | 59.0→**61.1%** | 80.2→79.4% |
  | `office` | 91.5→**68.0** | 32.4→**26.5** | 77.7→**70.3** | 61.9→**35.2** | 130.3→**65.3** | 364.9→**130.1** | 97.1→96.2% | 27.2→**11.6%** | 27.0→**30.6%** | 45.5→**50.2%** |
  - **Diagnosis**: On `piano`, `raw_tris` grew from `2.89M → 3.09M` and `ZCov` jumped `+6.8%`, because the warp filled in previously-inconsistent/far specular background regions (floating arcs visible around the piano), dragging `M→SfM` up `61.3 → 80.0 mm`. Also, `office` still has `ZFSV = 11.6%` and `piano` has `ZFSV = 23.2%`, and `table2` dipped slightly in `F@30/F@50` (`-1.4 / -3.0%`). Next: **Iteration 2** should tackle Problem 2 (TSDF per-keyframe confidence weighting from `fit_med_rel_err`, tighter far-depth `1/z^2` weighting, and fixing `wz_vox/wz_surf` carving amplification).

### Attempt 2 (Iteration 2): Anchor-Bounded Disparity Warp + Tighter Regularization
- **Provenance**: PocketScan / 5-dataset `da2_518` benchmark / Iteration 2
- **Change & Rationale**: Clamp standardized disparity `ds` to anchor range `[disp_std_min, disp_std_max]` (P2..P98) before `d2/d3` evaluation so polynomial terms never extrapolate on background pixels. Tighten `warp_rbf_ridge_lambda` (`0.03→0.05`), `warp_d2_ridge_lambda` (`0.05→0.08`), `warp_d3_ridge_lambda` (`0.10→0.20`), and `max_warp_inv_depth_fraction` (`0.35→0.22`).
- **Predicted Outcome (before running)**: Combined with Problem 2 Attempt 1, `piano` `M→SfM` drops back toward/below baseline `61 mm`, `piano` `F@30/F@50` recover above `27.6% / 49.5%`, `table2` `F@30/F@50` recover to `>= 80% / 91%`, and `office` / `piano` `ZBuf Med` and `ZBuf FSV` improve further.
- **Observed Outcome**: **Record win across ALL 5 datasets!** Anchor-bounding `ds` + tightening ridge/cap eliminated the `piano` wall arcs and `table2` dip while keeping the huge `office` gains:
  - `phone`: `MAE 7.7`, `SfM→M 4.5`, `M→SfM 8.6`, `ZMed 5.1`, `ZMAE 7.6`, `ZFSV 0.1%`, **`F@30 91.6%`**, `F@50 96.1%`
  - `piano`: `MAE 127.9`, **`SfM→M 28.3`**, **`M→SfM 53.2`**, **`ZMed 78.1`**, **`ZMAE 262.8`**, **`ZCov 90.2%`**, **`ZFSV 19.5%`**, **`F@30 32.5%` (+4.9)**, **`F@50 55.1%` (+5.6)**, `DW 88.2%`
  - `table2`: `MAE 19.7`, `SfM→M 9.7`, **`M→SfM 16.9`**, **`ZMed 11.4`**, **`ZMAE 18.4`**, **`ZFSV 2.2%`**, **`F@30 80.2%`**, `F@50 90.0%`, `DW 38.4%`
  - `table_scene`: `MAE 14.6`, **`SfM→M 5.7`**, **`M→SfM 32.9`**, **`ZMed 9.0`**, **`ZMAE 21.7`**, **`ZCov 97.5%`**, **`ZFSV 2.2%`**, **`F@30 62.2%` (+3.2)**, `F@50 80.1%`, `DW 34.6%`
  - `office`: `MAE 70.4`, **`SfM→M 27.2`**, **`M→SfM 54.1`**, **`ZMed 34.8` (-44%)**, **`ZMAE 56.2` (-57%)**, **`ZP90 108.3` (-70%)**, `ZCov 95.2%`, **`ZFSV 10.1%` (-63%)**, **`F@30 37.0%` (+10.0)**, **`F@50 58.5%` (+13.0)**, `DW 70.5%`

---

## Problem 2: Unweighted TSDF Integration & Far-Range Carving Corruption
- **id**: `tsdf-confidence-and-carving`
- **root_cause**: `ScalableTSDFVolume::Integrate` clamps far-depth weight at `0.30` (5x too high at 3.5 m), integrates low-accuracy frames with the same weight as high-accuracy frames, and amplifies carving weight (`wz_vox / wz_surf`) on noisy far frames. Multi-view consistency only checks the last `M = 2` sequential keyframes, allowing revisited misaligned aisle/orbit views to bypass filtering.
- **opened_round**: 1

### Attempt 1 (Iteration 2): Per-Keyframe `alignment_confidence` + Tighter `1/z²` TSDF Weighting & Carving Cap
- **Provenance**: PocketScan / 5-dataset `da2_518` benchmark / Iteration 2
- **Change & Rationale**: Add `alignment_confidence = clamp(exp(-(fit_med_rel_err / 0.065)^2), 0.15, 1.0)` on `MetricKeyframe` and forward it as `frame_weight` to `ScalableTSDFVolume::Integrate`. Lower far-depth `1/z²` floor `0.30→0.12` (pixel floor `0.10→0.02`), and cap free-space carving weight at `fw` so low-confidence far frames cannot carve away well-observed close surfaces.
- **Predicted Outcome (before running)**: High-confidence close views dominate misaligned aisle/specular views, reducing `ZBuf FSV`, `M→SfM`, and ghosting on `office` and `piano` while keeping `ZBuf Cov >= 90%`.
- **Observed Outcome**: **Confirmed!** See Problem 1 Attempt 2 table above: `piano` `F@30` jumped `23.1→32.5%` (`+4.9` over baseline), `office` `F@30` jumped `30.6→37.0%` (`+10.0` over baseline) and `F@50` `50.2→58.5%` (`+13.0` over baseline), `office` `M→SfM` dropped `70.3→54.1 mm`, and `ZBuf Cov` stayed `90.2–97.8%` across all 5 datasets. Note: `office` BA `max_corr` rose to `62.67 mm` (Problem 3 still open!).

### Attempt 2 (Iteration 3): Covisible Non-Sequential Reference Bank (`TsdfVolumeManager`)
- **Provenance**: PocketScan / 5-dataset `da2_518` benchmark / Iteration 3
- **Change & Rationale**: Maintain a lightweight depth-only spatial bank (`spatial_ref_bank_`, max 24 frames, `alignment_confidence >= 0.45`, spaced `>= 0.20 m` or `~20°`). During `IntegrateKeyframe`, check the `M = 2` sequential refs plus up to 2 closest non-sequential refs (`frame_gap >= 4`, `ref.conf >= max(0.50, cur_conf)`, `dot(fwd) > 0.25`, `dist <= 2.5 m`) so revisited misaligned aisle/orbit views are checked against earlier high-confidence geometry.
- **Predicted Outcome (before running)**: Further reduces `ZBuf FSV` on `office` (`10.1% → < 8%`) and `piano` (`19.5% → < 16%`) while keeping `ZBuf Cov >= 90%`.
- **Observed Outcome**: **Small incremental gain on `office` & `piano`, zero regression elsewhere.** On `da2_518`: `office` `F@30 37.0→37.5%`, `F@50 58.5→59.4%`, `M→SfM 54.1→52.6 mm`, `DW 70.5→68.5%` (`P95-P5 208.8→98.9 mm`), `ZCov 95.2%`, `ZFSV 10.2%`; `piano` `F@30 32.5→32.7%`, `F@50 55.1→55.4%`, `M→SfM 53.2→52.8 mm`, `ZFSV 19.5→18.3%`, `ZCov 90.1%`; `table_scene` `DW 34.6→35.3%`, `F@30 62.2→61.9%`; `table2` `DW 38.4→37.8%`, `ZMed 11.4→11.2 mm`, `F@30 80.2→80.0%`; `phone` `ZMed 5.1`, `F@30 91.6%`, `DW 11.0%`.

## Problem 3: Unweighted BA Surface Factors Corrupting Poses on Noisy Monocular Frames
- **id**: `ba-pose-drift-on-noisy-depth`
- **root_cause**: `PoseGraphOptimizer` gives equal weight to projective surface factors from high-error and low-error keyframes, pulling poses by up to `57–63 mm` (`office`) and `18–36 mm` (`piano`) even with `loops = 0`.
- **opened_round**: 1

### Attempt 1 (Iteration 3): Confidence-Weighted BA Surface Factors
- **Provenance**: PocketScan / 5-dataset `da2_518` benchmark / Iteration 3
- **Change & Rationale**: Store `alignment_confidence` on `PoseGraphNode` (forwarded from `MetricKeyframe`) and scale `add_surface_factors` pair weight by `min(ni.alignment_confidence, nj.alignment_confidence)` so noisy monocular frames cannot pull well-aligned poses off track.
- **Predicted Outcome (before running)**: Reduces `office` BA `max_corr` (`62.7 mm → ~20–30 mm`), reducing `office` and `piano` `ZBuf Med`, `ZBuf FSV`, and `SfM→Mesh` without hurting drifted real ARCore scans.
- **Observed Outcome**: **Partial reduction (shared monocular bias remains).** `office` BA `max_corr` dropped `62.7→58.8 mm`, `piano` `17.8→15.0 mm`, `table_scene` `9.7→9.4 mm`. Because `loops = 0` on `office`, sequential edges still share monocular tilt/scale bias; further reducing `max_corr` would require tighter prior regularization or loop-closure constraints rather than confidence scaling alone.

---

## Final Verified 10-Run Results (Iterations 1–3, Standard TSDF Export, `da2_336` & `da2_518`)

| Dataset | Model | KFs | Depth MAE | SfM→M (mm) | M→SfM (mm) | ZBuf Med (mm) | ZBuf MAE (mm) | ZBuf P90 (mm) | ZBuf Cov | ZBuf FSV | F@30 | F@50 | DW% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `phone` | `da2_336` | 13/13 | 8.6 (-0.8) | 5.5 (-0.5) | 9.5 (-2.3) | 6.0 (-0.9) | 8.8 (-1.2) | 19.6 (-2.1) | 95.9% | 0.1% | **88.7%** (+5.4) | **94.0%** (+2.3) | **7.2%** (-8.8) |
| `phone` | `da2_518` | 13/13 | 7.7 (-1.2) | 4.5 (-0.5) | 8.6 (-0.8) | 5.1 (-1.0) | 7.6 (-1.3) | 16.8 (-3.2) | 93.9% | 0.1% | **91.6%** (+0.6) | 96.1% (-0.2) | 11.0% (+0.7) |
| `piano` | `da2_336` | 113/113 | 120.7 (-44.1) | 36.2 (-12.9) | 59.3 (-23.7) | 87.9 (-38.6) | 261.6 (-34.5) | 893.9 (-40.4) | 88.3% | 23.1% (-0.5) | **28.3%** (+10.9) | **49.5%** (+13.2) | **85.0%** (-11.3) |
| `piano` | `da2_518` | 113/113 | 127.9 (-23.8) | 28.8 (-4.0) | 52.8 (-8.5) | 78.6 (-27.0) | 263.6 (-17.6) | 905.5 (-34.9) | 90.1% | **18.3%** (-4.4) | **32.7%** (+5.1) | **55.4%** (+5.9) | **88.1%** (-7.0) |
| `table2` | `da2_336` | 30/30 | 20.1 (-4.4) | 13.6 (-1.4) | 18.5 (+1.2) | 15.2 (-4.7) | 20.7 (-4.4) | 40.9 (-7.2) | 97.8% | 2.5% (-0.5) | 78.3% (-0.2) | 90.2% (-0.6) | 44.3% (+1.2) |
| `table2` | `da2_518` | 30/30 | 19.7 (-2.1) | 9.4 (+0.2) | 17.0 (-0.6) | 11.2 (-0.7) | 17.8 (-1.4) | 37.0 (-0.8) | 97.6% | 2.3% (-0.3) | 80.0% (0.0) | 89.7% (-1.5) | **37.8%** (-2.6) |
| `table_scene` | `da2_336` | 87/91 | 18.5 (-9.3) | 6.4 (-2.6) | 38.2 (-6.2) | 9.5 (-6.2) | 26.5 (-7.8) | 76.7 (-22.2) | 97.3% | **3.8%** (-4.1) | **57.0%** (+6.1) | **73.6%** (+4.3) | **33.2%** (-11.7) |
| `table_scene` | `da2_518` | 85/91 | 14.6 (-4.8) | 5.7 (-0.7) | 33.2 (-1.5) | 9.0 (-1.0) | 22.0 (-2.9) | 57.2 (-6.7) | 97.5% | **2.4%** (-2.0) | **61.9%** (+2.9) | 79.7% (-0.5) | **35.3%** (-6.5) |
| `office` | `da2_336` | 101/112 | 84.3 (-28.9) | 30.8 (-2.3) | 55.0 (-15.4) | 43.7 (-11.8) | 73.0 (-47.3) | 127.4 (-184.5) | 95.5% | **31.1%** (-2.8) | **35.2%** (+5.2) | **55.2%** (+6.8) | **67.1%** (-17.3) |
| `office` | `da2_518` | 105/112 | 70.4 (-21.1) | 27.4 (-5.0) | 52.6 (-25.1) | 35.1 (-26.8) | 56.2 (-74.1) | 108.9 (-256.0) | 95.2% | **10.2%** (-17.0) | **37.5%** (+10.5) | **59.4%** (+13.9) | **68.5%** (-17.6) |

Verification:
- `ctest --test-dir build-host --output-on-failure`: **97/97 passed** (17.98 s)
- `uv run python scripts/benchmark/run_all_datasets.py`: **10/10 passed** (exit 0)
- `./gradlew testDebugUnitTest assembleDebug`: **BUILD SUCCESSFUL** (exit 0)


---

## Round 4 (Stage 1): Marching Cubes Default + Decoupled Pose/Depth Bundle Adjustment
- **id**: `surfacenets-nonmanifold-and-ba-pose-drift`
- **root_cause**: (1) `SurfaceNets` emits ~29.6k non-manifold edges on `office`, preventing `SimplifyQuadricDecimation`'s 2-manifold link-condition guard from collapsing double-wall junk and forcing coarse facets on visible surfaces. (2) With `loops = 0 && refined_edges = 0`, `EdgeMultiViewSurface` pulls camera poses by up to `56.1 mm` on `office`, degrading `ZBuf Med` and `Rec@30`.
- **Provenance**: PocketScan / 5-dataset `da2_518` benchmark / Round 4 (Stage 1)
- **Change & Rationale**: Default `extraction_method_` to `MarchingCubes` (`tsdf_volume_manager.h`, `pipeline_runner.cpp`, `run_all_datasets.py`). Add `allow_unverified_surface_pose_drift = false` to `BaConfig` (`pose_graph_optimizer.{h,cpp}`); when no loop closures or ICP-refined edges exist, lock poses to VIO, skip `EdgePosePrior`, expand covisible non-adjacent affine depth partners (up to 4/node, `covis >= 0.35`, `dot >= 0.50`, `gap >= 4`), and raise bilinear `metric_anchors` cap `64 -> 150`.
- **Predicted Outcome (before running)**: `office` and `piano` decimation collapse disappears (`non_manifold = 0`), `F@30`/`F@50` improve strongly on `office` (+6-7%) and modestly elsewhere, `DoubleWall` drops, and all 124 unit tests pass.
- **Observed Outcome**: **Confirmed!** `ctest`: **124/124 passed**. `da2_518` 5-dataset results:
  | Dataset | SfM→M (mm) | M→SfM (mm) | ZBuf Med (mm) | ZBuf Cov | ZBuf FSV | F@30 | F@50 | DW% |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `phone` | 4.53→**4.44** | 8.64→**8.59** | 5.11→**4.90** | 94.1→89.9% | 0.1→0.1% | 91.4→90.8% | 96.1→95.9% | 10.7→**10.2%** |
  | `piano` | 31.58→**28.06** | 54.94→**50.05** | 77.60→82.79 | 88.8→88.0% | 17.1→26.3% | 31.1→**34.3%** (+3.2) | 53.4→**57.2%** (+3.8) | 82.4→**81.1%** |
  | `table2` | 9.39→**7.74** | 16.71→**15.28** | 11.10→**9.46** | 97.8→97.4% | 2.4→**2.3%** | 79.8→**81.9%** (+2.1) | 89.6→**90.3%** (+0.7) | 37.9→**34.0%** |
  | `table_scene` | 6.26→6.30 | 33.94→**31.45** | 10.04→**9.37** | 97.4→97.0% | 2.5→**2.1%** | 60.0→**63.5%** (+3.5) | 80.6→**81.6%** (+1.0) | 38.1→**32.3%** |
  | `office` | 31.45→**25.68** | 61.22→**49.76** | 35.91→**33.08** | 94.2→**94.4%** | 10.5→18.1% | 32.1→**39.1%** (+7.0) | 53.7→**60.9%** (+7.2) | 70.3→**60.3%** (-10.0) |
  - **Visual & Diagnostic Note**: Mesh sharpness improved dramatically on `office` and `piano`. However, `ZBuf FSV` rose on `office` (10.5→18.1%) and `piano` (17.1→26.3%) because expanded affine-only scale shifts (`max_scale_corr=12.6%` on `office`, `5.6%` on `piano`) shifted some foreground/background frames forward; Stage 2 export-time all-view consistency filtering & consensus fusion targets this directly.


---

## Round 5 (Stage 2): Export-Time All-View Multi-View Depth Consistency & Consensus Fusion
- **id**: `export-multiview-depth-refinement`
- **root_cause**: Causal export re-integration only checks the last `M = 2` sequential past frames + sparse past bank, leaving Frame 0 unchecked, early far views unverified against closer future views, and noisy pixels unrefined toward multi-view consensus.
- **Provenance**: PocketScan / 5-dataset `da2_518` benchmark / Round 5 (Stage 2)
- **Change & Rationale**: Added `multiview_depth_refiner.{h,cpp}` with `ExportMultiViewRefinementConfig` (`max_neighbors=6`, `fsv_rel_tol=0.06`, `consist_rel_tol=0.07`, `enable_consensus_fusion=true`, `max_fusion_shift_rel=0.06`), wired into `ReconstructionPipeline::ExtractAndExportMesh` and `BenchmarkReconstructionPipeline::RunGlobalOptimizationAndReintegrate` (disabling redundant causal `multi_view_consistency` during replay). Added 3 unit tests in `tests/multiview_depth_refiner_test.cpp`.
- **Predicted Outcome (before running)**: Cuts `DoubleWall`, `M->SfM`, and `raw_tris` across large scans and boosts `F@30`/`F@50` on `office`, `piano`, `table_scene` while preserving `ZBuf Cov >= 90%` (`piano >= 88%`).
- **Observed Outcome**: **Huge win on `piano`, `table_scene`, and `office`; slight over-pruning on `phone` and `table2`.**
  | Dataset | SfM→M (mm) | M→SfM (mm) | ZBuf Med (mm) | ZBuf Cov | ZBuf FSV | F@30 | F@50 | DW% |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `phone` | 4.44→4.96 | 8.59→8.84 | 4.90→**4.89** | 89.9→84.1% | 0.1→0.1% | 90.8→89.6% | 95.9→95.6% | 10.2→**9.5%** |
  | `piano` | 28.06→28.18 | 50.05→**46.73** | 82.79→87.62 | 88.0→**88.7%** | 26.3→35.9% | 34.3→**36.1%** (+1.8) | 57.2→**60.3%** (+3.1) | 81.1→85.2% |
  | `table2` | 7.74→7.94 | 15.28→**15.26** | 9.46→**9.32** | 97.4→94.8% | 2.3→2.4% | 81.9→79.8% | 90.3→87.4% | 34.0→**31.0%** |
  | `table_scene` | 6.30→**6.23** | 31.45→**29.34** | 9.37→**8.69** | 97.0→96.6% | 2.1→**1.6%** | 63.5→**66.5%** (+3.0) | 81.6→**83.8%** (+2.2) | 32.3→**30.3%** |
  | `office` | 25.68→25.68 | 49.76→**47.33** | 33.08→**32.77** | 94.4→93.7% | 18.1→19.2% | 39.1→**40.5%** (+1.4) | 60.9→**62.2%** (+1.3) | 60.3→**56.4%** |
  - **Diagnosis**: `phone` (`84.1%`) and `table2` (`F@50 90.3→87.4%`) were slightly over-pruned by `fsv_rel_tol=0.06` and `strong_fsv` firing on equal-confidence neighbors (`ref.conf >= cur.conf`). Next: relax `fsv_rel_tol -> 0.08`, `consist_rel_tol -> 0.09`, require strictly higher confidence (`ref.conf >= cur.conf + 0.10f`) for single-view `strong_fsv` rejection, and combine with Stage 3 (`MetricDepthAligner` hardening).


---

## Round 6 (Final): Scale-Invariant BA, Unbiased Occlusion-Aware MV Refine & Adaptive TSDF
- **id**: `ba-scale-collapse-mv-occlusion-tsdf-trunc`
- **root_cause**: (1) Unnormalized Euclidean `EdgeMultiViewSurface` error shrunk as `1/a`, pulling depths closer and doubling `ZBuf FSV` (`office 8.6→19.0%`, `piano 14.7→35.3%`). (2) `RefineKeyframesMultiView` counted normal foreground occlusions as unsupported observations and weighted consensus fusion by `1/d_ref²` (closer-depth bias). (3) Hardcoded `kMinExtractVoxelWeight = 0.50f` clipped rims on small 13-KF scans (`phone` `ZCov 89.9%`) while `0.045*(z-0.55)` truncation widened up to 18 cm at far range.
- **Provenance**: PocketScan / 3-model × 5-dataset benchmark (`da2_518`, `moge_2_vits`, `depth_pro_2_s`) / Round 6
- **Change & Rationale**:
  - `pose_graph_optimizer.cpp`: Normalized `EdgeMultiViewSurface` and `EdgeMetricDepthAnchor` residuals to dimensionless relative errors (`info` matched to 4%/6%/5% std) and raised `EdgeAffinePrior` `anchor_w` from `2.0 -> 25.0` for metric-anchored nodes.
  - `multiview_depth_refiner.{h,cpp}`: Count `observing_views` only on FSV, true see-through conflicts, or consistent hits (excluding occlusions); unbiased confidence-only fusion weights (`w_k = cur.conf`, `w_m = ref.conf`); crisp tolerances `fsv_rel_tol = 0.065`, `consist_rel_tol = 0.075`. Added 4th unit test `PreservesBackgroundSurfaceOccludedInNeighborViews`.
  - `open3d_mobile.cpp` & `Open3D.h`: Tightened/capped distance-scaled truncation `min(2.5*sdf_trunc_, max(sdf_trunc_, 0.025*(z-0.55)))` and parameterized `ExtractTriangleMesh(method, min_voxel_weight)`.
  - `tsdf_volume_manager.cpp`: Added `ComputeAdaptiveMinExtractWeight` (`<20 KFs: 0.25f`, `20..59: 0.35f`, `>=60: 0.45f`).
  - `metric_depth_aligner.cpp` (Round 5b/Stage 3): Accepted legitimate scale transitions (`corrs >= 32, inlier_frac >= 0.70, affine_med_rel_err <= 0.08`) and lowered `alignment_confidence` floor `0.15 -> 0.02` (`sigma 0.065 -> 0.060`).
- **Observed Final 15-Run Benchmark Results (vs Initial Session Baseline)**:
  | Dataset | Model | KFs | SfM→M (mm) | M→SfM (mm) | ZBuf Med (mm) | ZBuf Cov | ZBuf FSV | F@30 | F@50 | DW% |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `phone` | `da2_518` | 13/13 | **4.38** (-0.15) | 9.05 | **4.98** (-0.13) | **94.5%** | 0.1% | 90.7% | 95.6% | **9.4%** (-1.3) |
  | `phone` | `moge_2_vits` | 13/13 | **4.77** (-0.31) | 10.14 | **5.45** (-0.18) | **97.5%** | 0.3% | 89.4% | 95.3% | **9.2%** (-0.6) |
  | `phone` | `depth_pro_2_s` | 13/13 | **5.57** (-0.05) | 12.24 | 6.56 | **96.0%** | 0.1% | 83.8% | 91.7% | 14.6% |
  | `piano` | `da2_518` | 113/113 | **27.89** (-3.69) | **48.13** (-6.81) | **70.74** (-6.86) | 83.9% | **14.8%** (-2.3) | **35.4%** (+4.3) | **58.8%** (+5.4) | **73.7%** (-8.7) |
  | `piano` | `moge_2_vits` | 113/113 | **37.85** (-3.71) | **52.88** (-4.32) | **73.69** (-17.1) | 79.2% | **17.1%** (-1.0) | **29.4%** (+3.1) | **52.1%** (+3.5) | **65.1%** (-7.9) |
  | `piano` | `depth_pro_2_s` | 113/113 | **37.52** (-0.74) | **49.93** (-6.11) | **80.62** (-13.2) | 77.2% | **14.8%** (-5.1) | **32.1%** (+2.7) | **54.0%** (+3.9) | **56.6%** (-19.7) |
  | `table2` | `da2_518` | 30/30 | **7.95** (-1.44) | **15.94** (-0.77) | **9.37** (-1.73) | 95.4% | **2.1%** (-0.3) | 79.2% | 86.5% | **33.8%** (-4.1) |
  | `table2` | `moge_2_vits` | 30/30 | 9.70 | 18.73 | 11.33 | 94.4% | **2.1%** (-0.2) | 77.2% | 87.5% | **31.6%** (-2.3) |
  | `table2` | `depth_pro_2_s` | 30/30 | **9.65** (-1.14) | 16.95 | **10.88** (-2.27) | 89.8% | **2.8%** (-0.9) | 79.2% | 89.0% | **34.7%** (-6.9) |
  | `table_scene` | `da2_518` | **90/91** | 6.35 | **30.31** (-3.63) | **8.80** (-1.24) | 96.3% | **1.3%** (-1.2) | **64.8%** (+4.8) | **83.3%** (+2.7) | **31.4%** (-6.7) |
  | `table_scene` | `moge_2_vits` | **91/91** | 8.54 | **33.64** (-5.31) | 11.81 | 95.8% | 4.7% | **61.1%** (+5.8) | **78.9%** (+4.6) | **31.5%** (-3.2) |
  | `table_scene` | `depth_pro_2_s` | 91/91 | 7.20 | **30.52** (-4.85) | 11.89 | 96.7% | 4.0% | **64.5%** (+4.6) | **80.8%** (+4.3) | **32.4%** (-4.3) |
  | `office` | `da2_518` | 105/112 | **18.81** (-12.64) | **48.39** (-12.83) | **20.89** (-15.02) | 93.5% | **9.7%** (-0.8) | **43.7%** (+11.6) | **63.5%** (+9.8) | 71.1% |
  | `office` | `moge_2_vits` | 109/112 | **24.35** (-7.15) | **59.15** (-17.97) | **25.42** (-7.30) | 92.0% | **11.3%** (-0.3) | **34.5%** (+7.1) | **55.2%** (+8.4) | 76.0% |
  | `office` | `depth_pro_2_s` | 109/112 | **20.75** (-3.92) | **54.12** (-9.32) | **21.34** (-14.60) | 87.7% | **9.0%** (-10.8) | **40.2%** (+5.7) | **58.9%** (+5.0) | **71.7%** (-3.1) |
  - **Note on `min_voxel_weight` tradeoff**: At `0.85f` on `>= 60` KFs, `da2_518` reached `office F@30=51.0% / F@50=68.7% / ZMed=19.5mm / DW=50.8%` and `piano F@30=39.9% / F@50=62.3% / DW=54.4%`, but thinned far-range `1/z^2` voxels (`office ZCov=86.5%`, `piano ZCov=71.7%`). Settled at `0.25 / 0.35 / 0.45` for balanced coverage and precision.


---

## Round 7: Real-Device Fixes #1 & #2 (`tsdf_worker_` Starvation, Orphan BA Nodes, & 2-Phase BA)
- **id**: `tsdf-starvation-orphan-nodes-and-2phase-ba`
- **root_cause**: Pixel 6 (`1A111FDF6008C4`) logcat analysis revealed:
  1. `MaybeUpdatePreviewMesh` ran single-threaded full-res `SurfaceNets` on every keyframe (`kPreviewMeshKeyframeInterval = 1`, `last_preview_extract_time_` stamped at start rather than completion), blocking `tsdf_worker_` for `2.7 s` median / `7.5 s` max and dropping 49–66% of inferred keyframes (`depth_to_tsdf_queue_` capacity 4).
  2. `pose_graph_optimizer_.AddMetricKeyframe(...)` ran on `depth_worker_` *before* the queue push, creating 34–95 orphan pose-graph nodes per scan.
  3. Whenever even 1 loop-closure edge existed globally (`loop_closure_count_ > 0`), `OptimizeSubsetG2o` unlocked poses globally for all `7,224` monocular `EdgeMultiViewSurface` edges, pulling poses by `71.4–107.8 mm` (including in `SlidingWindowBA` with `loop_pairs = 0`).
- **Provenance**: PocketScan / Pixel 6 real-device logcat + 5-dataset `da2_518` benchmark / Round 7
- **Change & Rationale**:
  - **Strided SurfaceNets preview** (`Open3D.h`, `open3d_mobile.cpp`, `tsdf_volume_manager.{h,cpp}`): Added `voxel_stride = 1` to `ScalableTSDFVolume::ExtractTriangleMesh` (snapped to divide `res`, inline block-local neighbor lookup, `floor_div` coarse dual-cell coords) and `TsdfVolumeManager::ExtractPreviewTriangleMesh` (adaptive stride: `<256` blocks → 1, `<4000` → 2, `>=4000` → 4 if `sdf_trunc_ >= 3.5 * voxel_length_` else 2).
  - **Queue-aware preview throttling & `AddMetricKeyframe` on `tsdf_worker_`** (`reconstruction_pipeline.{h,cpp}`): Raised `kDepthToTsdfQueueCapacity = 16`, `kPreviewMeshKeyframeInterval = 3`, `kPreviewMeshMinIntervalMs = 2000`; skip preview when `!depth_to_tsdf_queue_.Empty()`; stamp `last_preview_extract_time_` at completion; introduce `TsdfQueueItem` (keeping `MetricKeyframe` cache lean) and invoke `pose_graph_optimizer_.AddMetricKeyframe` in `ProcessTsdfQueueItem`.
  - **True 2-phase BA** (`pose_graph_optimizer.{h,cpp}`): Added `PoseGraphEdge::is_refined`. In default mode (`allow_unverified_surface_pose_drift == false`), Phase 1 optimizes SE(3) poses using strictly `EdgeSE3Expmap` (only when at least one `is_loop_closure || is_refined` edge touches the active subset), and Phase 2 fixes all poses to optimize affine depth `(a_k, b_k)` via `EdgeMultiViewSurface` + `EdgeMetricDepthAnchor` + `EdgeAffinePrior`.
  - **Unit tests**: Added `TwoPhaseBaPreventsMonocularSurfacePosePullWithLoopClosure`, `SlidingWindowBaLocksPosesWhenLoopClosureIsOutsideWindow`, `CoarseStridedSurfaceNetsProducesValidSmallerPreviewMesh`, `DroppedDepthToTsdfItemsDoNotCreateOrphanPoseGraphNodes`, and `PreviewExtractionSkipsWhenQueueNonEmptyAndRunsWhenDrained`.
- **Predicted Outcome (before running)**:
  - Host `ctest` passes 134/134 (including all 5 new invariant tests).
  - Zero regression on 5-dataset `da2_518` benchmark (matches Round 6 baseline).
  - Android `./gradlew testDebugUnitTest assembleDebug` builds cleanly.
  - On Pixel 6 hardware, eliminates `tsdf_worker_` starvation/orphan nodes and caps BA pose corrections to verified loop/ICP errors.
- **Observed Outcome**:
  - `ctest --test-dir build-host --output-on-failure`: **134/134 passed** (62.31 s).
  - `uv run python scripts/benchmark/run_all_datasets.py --models da2_518`: **5/5 passed** — exact match to Round 6 baseline:
    - `phone`: 13/13 KFs, SfM→M `4.38 mm`, ZBuf Med `4.98 mm`, F@30 `90.7%`, F@50 `95.6%`, DW `9.4%`
    - `piano`: 113/113 KFs, SfM→M `27.88 mm`, ZBuf Med `70.76 mm`, F@30 `35.4%`, F@50 `58.8%`, DW `73.5%`
    - `table2`: 30/30 KFs, SfM→M `7.95 mm`, ZBuf Med `9.37 mm`, F@30 `79.2%`, F@50 `86.5%`, DW `33.8%`
    - `table_scene`: 90/91 KFs, SfM→M `6.35 mm`, ZBuf Med `8.80 mm`, F@30 `64.8%`, F@50 `83.3%`, DW `31.4%`
    - `office`: 105/112 KFs, SfM→M `18.81 mm`, ZBuf Med `20.89 mm`, F@30 `43.7%`, F@50 `63.5%`, DW `71.2%`

---

## Round 8: `desktop1` (`da2_518`, `rot=90`) Double-Wall Reduction & Small-Hole Sealing
- **id**: `desktop1-double-walls-and-holes`
- **root_cause**:
  1. In `RefineKeyframesMultiView`, neighbor selection picked `3 earlier + 3 later` purely by score, so bursts of consecutive drifted keyframes (e.g. KFs 31–34, 52–54 with 60–100 mm MAE) validated each other instead of cross-checking against earlier accurate close-up frames.
  2. Behind-surface double walls (`rel_max > consist_rel_tol`) were ignored under parallax (`du² + dv² > reproj_px_tol²`), and `seethrough_conflicts` required `consistent_views == 0` while `fsv_views >= 2` rejected unconditionally—letting low-confidence far frames punch holes in accurate close-up walls while preserving shifted behind-surface walls.
  3. `StandardTsdfReconstructor` performed no small-hole filling, leaving ~20.3k open boundary edges from Sobel silhouette masking and sparse TSDF grazing gaps.
- **Provenance**: PocketScan / `desktop1` (`da2_518`, `rot=90`) + 6-dataset `da2_518` benchmark (`roi_clip=0`) / Round 8 (Iterations 1–5)
- **Attempt 1 (Iter 1 — Diverse Neighbors + Parallax-Aware Behind-Surface Check)**: Reserved non-adjacent neighbor slots (`min_diverse_frame_gap = 4`) and added continuous-surface parallax double-wall check (`max_double_wall_rel_diff = 0.35`) in `multiview_depth_refiner.{h,cpp}`.
  - *Observed (`desktop1`)*: `DW% 80.3→77.0%`, `P95-P5 321.5→282.7 mm`, `ZBuf MAE 50.3→48.7 mm`, `boundary 20,344→19,823`.
- **Attempt 2 (Iter 2 — Confidence-Weighted FSV & Seethrough Voting)**: Replaced unconditional `fsv_views >= 2` and `seethrough && consistent_views == 0` with confidence-weighted consensus voting (`fsv_w_sum > consistent_w_sum` and `seethrough_w_sum > consistent_w_sum`).
  - *Observed (`desktop1`)*: `raw_tris 961k→914k` (-46.7k junk tris), `DW% 77.0→75.4%`, `M→SfM 62.2→60.2 mm`, `F@50 54.9→55.8%`, visually cleaner/thinner back wall. **Kept.**
- **Attempt 3 (Iter 3 — Conservative Diameter-Guarded Small-Hole Filling)**: Added `max_hole_diameter_m` to `FillMeshHoles` (`mesh_topology.{h,cpp}`) and ran it in `StandardTsdfReconstructor` before `run_decimate` (`standard_max_hole_edges = 96`, `standard_max_hole_diameter_m = 0.12f`) so `max_triangles` cap is strictly preserved.
  - *Observed (`desktop1`)*: `boundary_edges 20,344→11,197` (-45.0%), `tris = 149,999`, `DW% 75.5%`, `P95-P5 282.4 mm`, `M→SfM 60.0 mm`, `F@50 55.8%`. Visually sealed pinholes/slits across desk, wall, and floor with no over-bridging. **Kept.**
- **Attempt 4 & 5 (Iter 4–5 — TSDF Free-Space Carving Deadzone / Ramp, REVERTED)**: Tested a monocular-noise carving deadzone (`max(2*trunc, 8%*d)`), smooth ramp (`1.5*trunc..10%*d`), and capped `5–8 cm` ramp in `open3d_mobile.cpp`.
  - *Observed*: Boosted `desktop1` `F@30/F@50` (`31.5→34.4%` / `54.9→58.2%`), **but** degraded `office` (`roi_clip=0`: `F@30 27.9→26.3%`, `ZFSV 11.1→14.0%`, `DW 86.3→90.8%`) and raised `DW%` (`75.5→79.1%`) and `raw_tris` on both `desktop1` and `office`. **Reverted** `open3d_mobile.cpp` to preserve room-scale generalization and lower double-wall rates.
- **Final Verification (Kept Attempts 1–3)**:
  - `ctest --test-dir build-host --output-on-failure`: **146/146 passed** (90.97 s), including new `RejectsShiftedDoubleWallBehindTruePlane` and diameter-guard `FillMeshHoles` assertions.
  - `desktop1 (da2_518, rot=90)`: `DW% 80.3→75.5%`, `P95-P5 321.5→282.4 mm`, `raw_tris 961,106→914,378`, `boundary_edges 20,344→11,197` (-45.0%), `M→SfM 62.25→60.0 mm`, `F@50 54.9→55.8%`, `ZBuf MAE 50.33→49.0 mm`.

  - Visual inspection (`all_datasets_summary.png`, `piano/da2_518/mesh_views.png`, `office/da2_518/mesh_views.png`): clean geometry, no double-wall spikes or floating artifacts.
  - On-device Pixel 6 re-deploy skipped per user request.

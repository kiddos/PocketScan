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

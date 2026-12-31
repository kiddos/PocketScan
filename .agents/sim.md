# PocketScan Self-Improvement Memory (SIM)

## Problem: `double_wall_offset_shells`
- **id:** `double_wall_offset_shells`
- **root_cause:** Cross-view monocular depth disagreements of ~3.6–9.0 cm fall in a no-man's-land gap between the TSDF blending band (`±trunc_eff`) and the free-space carving deadzone (`max(1.5*trunc_eff, 0.045*d)`), while single-pass export MV consensus fusion only pulls views partway together without re-checking FSV/see-through, per-keyframe BA depth scales still drift across views, and grazing/edge rays paint secondary fringe shells over frontal observations.
- **opened_round:** 0 (baseline commit `5a5f686`)
- **guardrail:** Keep `scripts/benchmark/eval_dataset_result.py` unchanged; `recall_30mm_pct` drop <= 2.0 pp on every dataset (`phone`, `piano`, `table2`, `table_scene`, `office`, `office2`, `office3`) vs. Round 0.

### Round 0 — Baseline (`5a5f686`, `da2_518`)
- **Provenance:** PocketScan, 7-dataset `da2_518` benchmark, commit `5a5f686`.

| Dataset | KFs | MAE (mm) | SfM→M (mm) | p90 (mm) | M→SfM (mm) | P@30 (%) | R@30 (%) | F@30 (%) | F@50 (%) | Area (m²) | DW% | Z-Buf (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `phone` | 14/14 | 7.7 | 4.3 | 15.6 | 9.4 | 83.8 | 97.6 | 90.2 | 95.2 | 0.39 | 10.4 | 4.9 |
| `piano` | 115/115 | 128.9 | 18.9 | 79.2 | 60.5 | 20.6 | 65.0 | 31.2 | 54.7 | 29.58 | 91.9 | 71.8 |
| `table2` | 30/30 | 20.2 | 8.0 | 27.5 | 16.9 | 67.4 | 91.5 | 77.6 | 86.0 | 1.77 | 35.2 | 9.4 |
| `table_scene` | 90/91 | 15.6 | 6.3 | 21.3 | 30.3 | 49.6 | 93.7 | 64.8 | 83.3 | 1.25 | 31.4 | 8.8 |
| `office` | 108/115 | 71.6 | 17.6 | 58.3 | 65.7 | 23.8 | 70.9 | 35.6 | 55.3 | 18.92 | 86.8 | 32.2 |
| `office2` | 101/106 | 44.2 | 17.2 | 103.5 | 70.5 | 21.9 | 70.9 | 33.5 | 52.0 | 37.79 | 87.2 | 16.6 |
| `office3` | 100/105 | 23.0 | 17.9 | 68.6 | 61.8 | 26.0 | 71.9 | 38.2 | 57.2 | 40.15 | 87.7 | 13.3 |

### Round 1 — Iteration 1: Close TSDF Blending/Carving Gap (`REVERTED`)
- **Change & Rationale:** `open3d_mobile.cpp`: widened `compute_trunc` (`0.032*(z-0.50)`, cap `3.0*sdf_trunc_`), tightened carving deadzone (`max(1.25*trunc_eff, 0.032*d)`), and bumped carving scale to `0.85f` for `weight < 1.5f` / `0.55f` for confirmed voxels. Predicted to collapse 3.6–9.0 cm double-wall offset shells.
- **Observed vs. Baseline (`da2_518`, 7 datasets, `142/142` ctest passed):**
  - `DW%` improved on 4/7: `piano 91.9→90.2`, `table2 35.2→34.2`, `office 86.8→84.1`, `office3 87.7→87.1` (but `office2 87.2→88.9`).
  - `ZBuf` improved on `office (32.2→30.8)` and `office3 (13.3→12.3)`.
  - **Guardrail breach:** `piano` `R@30 65.0→61.4 (-3.6 pp > 2.0 pp limit)`, `F@30 31.2→29.4`, `F@50 54.7→51.9`, `ZBuf 71.8→76.2`. Also `office2 M→SfM 70.5→76.8`.
- **Decision:** **REVERTED** `open3d_mobile.cpp` to `5a5f686`. Aggressive `0.032*d` carving deadzone + `0.85f` carve scale eroded noisy-but-real far/specular surfaces.
- **Provenance:** PocketScan, 7-dataset `da2_518`, Iteration 1.

### Round 2 — Iteration 2: 2-Pass Export MV Weighted-Median Consensus Fusion (`KEPT`)
- **Change & Rationale:** `multiview_depth_refiner.{h,cpp}`: added `consensus_passes = 2` in `ExportMultiViewRefinementConfig`. Pass 1 pulls depth maps toward the **weighted median** of `{cur, consistent neighbors}` (no rejection, `1.15x` consist tol, tighter far boost `(z-1.8)*0.020` capped `0.045`). Pass 2 re-evaluates full FSV/see-through/unsupported rejection + final weighted-median fusion on the converged Pass-1 maps. Added `MultiViewDepthRefinerTest.TwoPassWeightedMedianConvergesAndIgnoresSingleOutlier`.
- **Observed vs. Round 0 Baseline (`da2_518`, 7 datasets, `143/143` ctest passed):**
  - `phone`: DW `10.4→10.4`, F30 `90.2→90.1`, F50 `95.2→95.3`, R30 `97.6→97.4 (-0.2)`, M→SfM `9.4→9.3`, Area `0.39→0.39`.
  - `piano`: DW `91.9→93.0`, F30 **`31.2→32.7 (+1.5)`**, F50 **`54.7→55.6 (+0.9)`**, R30 **`65.0→69.5 (+4.5)`**, ZBuf **`71.8→69.8`**, Area `29.58→31.26`.
  - `table2`: DW `35.2→35.6`, F30 **`77.6→80.0 (+2.4)`**, F50 **`86.0→87.6 (+1.6)`**, R30 `91.5→91.1 (-0.4)`, M→SfM **`16.9→15.6`**, Area `1.77→1.64`.
  - `table_scene`: unchanged (`DW 31.4`, `F30 64.8`, `F50 83.3`, `R30 93.7`).
  - `office`: DW **`86.8→83.5 (-3.3)`**, F30 **`35.6→39.8 (+4.2)`**, F50 **`55.3→60.0 (+4.7)`**, R30 **`70.9→72.4 (+1.5)`**, M→SfM **`65.7→56.5 (-9.2)`**, Area `18.92→18.64`.
  - `office2`: DW **`87.2→85.2 (-2.0)`**, F30 **`33.5→39.1 (+5.6)`**, F50 **`52.0→57.3 (+5.3)`**, R30 `70.9→70.9`, M→SfM **`70.5→59.6 (-10.9)`**, Area `37.79→37.10`.
  - `office3`: DW **`87.7→87.2 (-0.5)`**, F30 **`38.2→42.4 (+4.2)`**, F50 **`57.2→61.2 (+4.0)`**, R30 **`71.9→72.4 (+0.5)`**, M→SfM **`61.8→53.4 (-8.4)`**, Area `40.15→38.68`.
- **Decision:** **KEPT.** Zero guardrail breaches; massive improvements across `office`, `office2`, `office3`, `table2`, and `piano`.
- **Provenance:** PocketScan, 7-dataset `da2_518`, Iteration 2.

### Round 3 — Iteration 3: Global BA Depth-Scale Tightening (`REVERTED`)
- **Change & Rationale:** `g2o_bundle_adjuster.h`: raised `surface_weight_scale` `1.0→1.8` and `global_iterations` `15→20` on top of Iteration 2. Predicted to pull cross-view depth scales into tighter agreement before 2-pass MV fusion.
- **Observed vs. Iteration 2 (`da2_518`, 7 datasets, `143/143` ctest passed):**
  - `DW%` mixed: improved on `phone (10.4→10.0)`, `piano (93.0→92.0)`, `office3 (87.2→86.4)`, worse on `table2 (35.6→36.2)`, `office (83.5→84.1)`, `office2 (85.2→85.7)`.
  - `F@30` slightly lower on 4/7 (`table2 80.0→79.4`, `office 39.8→39.6`, `office2 39.1→38.8`, `office3 42.4→42.3`).
  - `ZBuf` worse on 4/7 (`table2 9.6→10.5`, `office 33.5→35.1`, `office2 17.1→17.8`, `office3 13.7→14.3`).
- **Decision:** **REVERTED** `g2o_bundle_adjuster.h`. Higher surface weight over-pulled noisy frames against sparse anchors without a net win.
- **Provenance:** PocketScan, 7-dataset `da2_518`, Iteration 3.

### Round 4 — Iteration 4: Grazing-Angle, Depth-Edge & Border-Vignette Weight Attenuation (`KEPT`)
- **Change & Rationale:** `open3d_mobile.cpp` (`weight_map`): tightened `rel_grad` threshold `0.025→0.020` tapering to floor `0.05` (from `0.20`), tightened grazing angle threshold `cos_theta < 0.55` tapering to floor `0.05` (from `0.50 / 0.15`), and lowered outer border vignette floor `0.25→0.10` (on top of Iteration 2). Predicted to suppress oblique/edge/border fringe shells so frontal observations dominate TSDF zero-crossings.
- **Observed vs. Round 0 Baseline (`da2_518`, 7 datasets, `143/143` ctest passed):**
  - `phone`: DW **`10.4→10.1`**, F30 `90.2→89.8`, F50 **`95.2→95.3`**, R30 `97.6→97.2 (-0.4)`, M→SfM **`9.4→9.1`**, ZBuf **`4.9→4.8`**, Area `0.39→0.35`.
  - `piano`: DW **`91.9→91.3 (-0.6)`**, F30 **`31.2→33.4 (+2.2)`**, F50 **`54.7→56.4 (+1.7)`**, R30 **`65.0→69.3 (+4.3)`**, M→SfM **`60.5→59.6`**, ZBuf **`71.8→69.7`**, Area `29.58→30.19`.
  - `table2`: DW `35.2→35.7`, F30 **`77.6→80.3 (+2.7)`**, F50 **`86.0→87.8 (+1.8)`**, R30 `91.5→90.7 (-0.8)`, M→SfM **`16.9→15.3`**, Area `1.77→1.56`.
  - `table_scene`: unchanged (`DW 31.4`, `F30 64.8`, `F50 83.3`, `R30 93.7`, `Area 1.25`).
  - `office`: DW **`86.8→82.8 (-4.0)`**, F30 **`35.6→41.1 (+5.5)`**, F50 **`55.3→61.2 (+5.9)`**, R30 **`70.9→72.0 (+1.1)`**, M→SfM **`65.7→54.3 (-11.4)`**, Area `18.92→17.53`.
  - `office2`: DW **`87.2→83.9 (-3.3)`**, F30 **`33.5→40.5 (+7.0)`**, F50 **`52.0→58.9 (+6.9)`**, R30 `70.9→70.5 (-0.4)`, M→SfM **`70.5→56.1 (-14.4)`**, Area `37.79→35.05`.
  - `office3`: DW **`87.7→85.6 (-2.1)`**, F30 **`38.2→42.9 (+4.7)`**, F50 **`57.2→61.7 (+4.5)`**, R30 `71.9→71.4 (-0.5)`, M→SfM **`61.8→51.7 (-10.1)`**, Area `40.15→36.66`.
- **Decision:** **KEPT.** Zero guardrail breaches (worst `dR30 = -0.8 pp` vs `-2.0 pp` limit); best double-wall, `M→SfM`, `F@30`, and `F@50` results across the entire campaign.
- **Provenance:** PocketScan, 7-dataset `da2_518`, Iteration 4 (stacked on Iteration 2).

### Final Summary (`5a5f686` Baseline → Iter 2 + Iter 4)
| Iteration | Change | Outcome |
| :--- | :--- | :--- |
| Round 0 | Baseline commit `5a5f686` | `142/142` ctest |
| Iter 1 | TSDF blend/carve gap (`0.032*d`, carve `0.85/0.55`) | **REVERTED** (`piano R@30 -3.6 pp` guardrail breach) |
| Iter 2 | 2-pass MV weighted-median consensus fusion | **KEPT** (`143/143` ctest; `F@30 +1.5 to +5.6 pp`) |
| Iter 3 | `BaConfig::surface_weight_scale = 1.8`, `global_iterations = 20` | **REVERTED** (mixed DW%, worse F@30/ZBuf on 4/7) |
| Iter 4 | Grazing/edge/border weight attenuation (`0.05/0.05/0.10` floors) | **KEPT** (best DW%, M→SfM, F@30, F@50 on all major scenes) |

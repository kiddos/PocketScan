# PocketScan Host Benchmark & Evaluation Scripts

## 1. Python Environment Setup
Using `uv` (recommended) from the repository root:
```bash
uv sync
```
Or with `pip`:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## 2. Build Host C++ Tests & `pocketscan_pipeline_runner`
See [../../TESTING.md](../../TESTING.md) for the full test suite breakdown and `test-result/` layout.
```bash
uv run python scripts/benchmark/prepare_table_scene_test_depth.py
cmake -S app/src/main/cpp -B build-host
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```

## 3. Run Benchmarks & Visualizations
Run all 6 datasets (`phone`, `piano`, `table2`, `office`, `office2`, `office3`) with `da2_518`, `moge_2_vits`, `depth_pro_2_s`, and `da3_small`:
```bash
uv run python scripts/benchmark/run_all_datasets.py
```
Run a subset:
```bash
uv run python scripts/benchmark/run_all_datasets.py --datasets phone table2 --models da2_518
```
Outputs are written to `test-result/pipeline_eval/<dataset>/<model>/` and `test-result/pipeline_eval/all_datasets_summary.png`.

## 4. Regenerate COLMAP SfM Ground Truth (Optional)
Scripts in `scripts/benchmark/sfm/` (`run_phone_sfm.py`, `run_piano_sfm.py`, `run_table2_sfm.py`, `run_table_scene_sfm.py`, `run_office_sfm.py`, `run_office2_sfm.py`, `run_office3_sfm.py`) run `pycolmap` (requires `uv sync` and `ffprobe` for `.mp4` datasets) to generate `poses.txt`, `sparse_points/`, `sfm_points_metric.npy`, and `roi_box.txt` under `data/<dataset>/`, reusing `build-host/<dataset>_sfm/sparse/0/` when present. See [../../TESTING.md](../../TESTING.md) for the full input/output table.

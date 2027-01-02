#!/usr/bin/env python3
"""Run and evaluate the PocketScan C++ reconstruction pipeline across benchmark datasets."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

BENCHMARK_DIR = Path(__file__).resolve().parent

DATASETS = [
    {
        "name": "phone",
        "data_dir": "data/video/phone",
        "voxel": "0.004",
        "trunc": "0.016",
    },
    {
        "name": "piano",
        "data_dir": "data/video/piano",
        "voxel": "0.006",
        "trunc": "0.030",
    },
    {
        "name": "table2",
        "data_dir": "data/video/table2",
        "voxel": "0.004",
        "trunc": "0.016",
    },
    {
        "name": "office",
        "data_dir": "data/video/office",
        "voxel": "0.006",
        "trunc": "0.030",
    },
    {
        "name": "office2",
        "data_dir": "data/video/office2",
        "voxel": "0.006",
        "trunc": "0.030",
    },
    {
        "name": "office3",
        "data_dir": "data/video/office3",
        "voxel": "0.006",
        "trunc": "0.030",
    },
]

MODELS = [
    ("da2_518", "app/src/main/assets/models/depth_anything_v2_small_fp16.tflite"),
    ("moge_2_vits", "app/src/main/assets/models/moge_2_vits_normal.tflite"),
    ("da3_small", "app/src/main/assets/models/da3_small_504.tflite"),
]


def get_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if not out:
            return "unknown"
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
        )
        if status.strip():
            diff = subprocess.check_output(
                ["git", "diff", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            h = hashlib.sha256(status + b"\0" + diff).hexdigest()[:7]
            return f"{out}-dirty-{h}"
        return out
    except Exception:
        return "unknown"


def run_cmd(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def make_summary_figure(summaries, datasets, models, out_root: Path):
    n_cols = max(1, len(datasets))
    n_model_rows = max(1, len(models))
    fig = plt.figure(figsize=(5 * n_cols, 4.8 * n_model_rows + 4.2), facecolor="#121417")
    height_ratios = [1.1] * n_model_rows + [0.75]
    gs = fig.add_gridspec(n_model_rows + 1, n_cols, height_ratios=height_ratios, hspace=0.22, wspace=0.08)

    fig.suptitle(
        "PocketScan End-to-End Reconstruction Pipeline Evaluation",
        color="white",
        fontsize=17,
        fontweight="bold",
        y=0.975,
    )

    for col, ds in enumerate(datasets):
        name = ds["name"]
        for row_idx, (m_key, _) in enumerate(models):
            ax = fig.add_subplot(gs[row_idx, col])
            img_path = out_root / name / m_key / "mesh_views.png"
            if img_path.exists():
                ax.imshow(Image.open(img_path))
            s = summaries.get((name, m_key), {})
            title = (
                f"{name} | {m_key} (KFs {s.get('keyframes_aligned','?')}/{s.get('keyframes_accepted','?')})\n"
                f"SfM={s.get('sfm_to_mesh_med_mm','?')}mm | ZBuf={s.get('zbuf_med_err_mm','?')}mm | "
                f"F@30={s.get('fscore_30mm_pct','?')}% | F@50={s.get('fscore_50mm_pct','?')}%"
            )
            ax.set_title(title, color="#e6edf3", fontsize=8.0, pad=5)
            ax.axis("off")

    ax_tbl = fig.add_subplot(gs[n_model_rows, :])
    ax_tbl.axis("off")
    cols = [
        "Dataset", "Model", "KFs", "Scale CV", "Depth MAE", "SfM->Mesh",
        "Mesh->SfM", "ZBuf Med", "ZBuf FSV", "Rec@30", "Prec@30", "F@30", "F@50", "Verts/Tris", "DoubleWall"
    ]
    rows_data = []
    for ds in datasets:
        name = ds["name"]
        for m_key, _ in models:
            s = summaries.get((name, m_key), {})
            rows_data.append([
                name,
                m_key,
                f"{s.get('keyframes_aligned','?')}/{s.get('keyframes_accepted','?')}",
                f"{s.get('scale_cv_pct','?')}%",
                f"{s.get('depth_med_mae_mm','?')} mm",
                f"{s.get('sfm_to_mesh_med_mm','?')} mm",
                f"{s.get('mesh_to_sfm_med_mm','?')} mm",
                f"{s.get('zbuf_med_err_mm','?')} mm",
                f"{s.get('zbuf_fsv_50mm_pct','?')}%",
                f"{s.get('recall_30mm_pct','?')}%",
                f"{s.get('prec_30mm_pct','?')}%",
                f"{s.get('fscore_30mm_pct','?')}%",
                f"{s.get('fscore_50mm_pct','?')}%",
                f"{s.get('verts','?')}/{s.get('tris','?')}",
                f"{s.get('double_wall_cells_pct','?')}%",
            ])

    tbl = ax_tbl.table(
        cellText=rows_data,
        colLabels=cols,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#2d333b")
        if r == 0:
            cell.set_facecolor("#21262d")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#161b22" if r % 2 == 1 else "#1c2128")
            cell.set_text_props(color="#e6edf3")

    out_png = out_root / "all_datasets_summary.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved {out_png}")


def parse_list_arg(values):
    if not values:
        return None
    items = []
    for v in values:
        items.extend([part.strip() for part in v.split(",") if part.strip()])
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PocketScan reconstruction benchmarks.")
    parser.add_argument("--python", default=sys.executable, help="Python executable for helper scripts.")
    parser.add_argument("--build-dir", default="build-host", help="Host CMake build directory.")
    parser.add_argument("--runner", default=None, help="Path to pocketscan_pipeline_runner binary.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Subset of datasets (e.g. phone table2).")
    parser.add_argument("--models", nargs="+", default=None, help="Subset of models (e.g. da2_518 moge_2_vits).")
    parser.add_argument("--out-root", default=None, help="Output directory for renders and summaries (default: test-result/pipeline_eval_<commit_hash>).")
    parser.add_argument("--force-dump", action="store_true", help="Re-dump and re-run TFLite inference even if cached.")
    parser.add_argument("--icp-gicp", type=int, default=1, choices=[0, 1], help="Use Plane-to-Plane GICP (1) or Point-to-Plane (0).")
    parser.add_argument("--icp-rel-scale", type=int, default=1, choices=[0, 1], help="Enable 7-DOF relative depth scale in ICP (1 or 0).")
    parser.add_argument("--icp-sift-weight", type=float, default=6.0, help="SIFT reprojection weight in ICP (0 disables SIFT).")
    parser.add_argument("--sift-ransac", type=int, default=0, help="Enable SIFT RANSAC in ICP (0 or 1).")
    parser.add_argument("--max-fit-rel-err", type=float, default=0.0, help="Max weighted median relative depth error for fit-quality gate (0 disables).")
    parser.add_argument("--extractor", default="marching_cubes", choices=["surface_nets", "marching_cubes"], help="TSDF mesh extraction algorithm.")
    parser.add_argument("--export-mode", default="standard", choices=["standard", "tabletop_solid", "solidified_shell", "cutaway_solid"], help="Mesh export reconstruction mode.")
    parser.add_argument("--auto-remove-tabletop", type=int, default=1, choices=[0, 1], help="Auto-detect and remove tabletop plane in tabletop_solid mode (0 or 1).")
    parser.add_argument("--shell-thickness-mm", type=float, default=12.0, help="Solidified shell wall thickness in mm.")
    parser.add_argument("--shell-closing-mm", type=float, default=6.0, help="Solidified shell morphological closing radius in mm.")
    parser.add_argument("--cutaway-padding-mm", type=float, default=20.0, help="Cutaway solid back/side wall padding in mm.")
    parser.add_argument("--cutaway-seal-pinholes", type=int, default=1, choices=[0, 1], help="Seal surface pinholes in cutaway_solid mode (0 or 1).")
    parser.add_argument("--plane-cut-ratio", type=float, default=0.01, help="Horizontal plane cut height ratio.")
    parser.add_argument("--max-hole-edges", type=int, default=500, help="Max boundary edges for hole filling.")
    parser.add_argument("--force-watertight", type=int, default=0, choices=[0, 1], help="Force watertight hole filling (0 or 1).")
    parser.add_argument("--poisson-depth", type=int, default=9, help="Screened Poisson octree depth.")
    parser.add_argument("--poisson-flat-base", type=int, default=1, choices=[0, 1], help="Apply flat base cut after Poisson (0 or 1).")
    parser.add_argument("--poisson-point-weight", type=float, default=4.0, help="Screened Poisson point interpolation weight.")
    parser.add_argument("--poisson-samples-per-node", type=float, default=1.5, help="Screened Poisson samples per octree node.")
    parser.add_argument("--poisson-scale", type=float, default=1.10, help="Screened Poisson bounding box scale.")
    parser.add_argument("--hole-fairing-iters", type=int, default=5, help="Hole fairing Laplacian iterations.")
    parser.add_argument("--poisson-boundary", default="neumann", choices=["neumann", "dirichlet"], help="Screened Poisson FEM boundary condition.")
    parser.add_argument("--summary-only", action="store_true", help="Only regenerate summary figure from existing summary.json files.")
    args = parser.parse_args()

    selected_ds_names = parse_list_arg(args.datasets)
    datasets = [d for d in DATASETS if not selected_ds_names or d["name"] in selected_ds_names]
    if not datasets:
        raise SystemExit(f"No matching datasets for {selected_ds_names}")

    selected_model_keys = parse_list_arg(args.models)
    models = [m for m in MODELS if not selected_model_keys or m[0] in selected_model_keys]
    if not models:
        raise SystemExit(f"No matching models for {selected_model_keys}")

    build_dir = Path(args.build_dir)
    runner = Path(args.runner) if args.runner else (build_dir / "pocketscan_pipeline_runner")
    out_root = Path(args.out_root) if args.out_root else Path(f"test-result/pipeline_eval_{get_commit_hash()}")
    tflite_script = BENCHMARK_DIR / "run_tflite_batch.py"
    eval_script = BENCHMARK_DIR / "eval_dataset_result.py"

    summaries = {}
    for ds in datasets:
        name = ds["name"]
        data_dir = ds["data_dir"]
        for m_key, model_path in models:
            cache_dir = build_dir / "pipeline_cache" / f"{name}_{m_key}"
            out_dir = out_root / name / m_key
            summary_path = out_dir / "summary.json"
            if not args.summary_only:
                if args.force_dump or not (cache_dir / "manifest.txt").exists():
                    dump_cmd = [
                        runner, "--mode", "dump",
                        "--data-dir", data_dir,
                        "--cache-dir", cache_dir,
                        "--out-dir", out_dir,
                        "--model-path", model_path,
                        "--voxel", ds["voxel"],
                        "--trunc", ds["trunc"],
                        "--roi-clipping", "0",
                    ]
                    if "max_depth" in ds:
                        dump_cmd.extend(["--max-depth", str(ds["max_depth"])])
                    run_cmd(dump_cmd)
                    run_cmd([
                        args.python, tflite_script,
                        "--model", model_path,
                        "--cache-dir", cache_dir,
                    ])
                run_cmd_args = [
                    runner, "--mode", "run",
                    "--data-dir", data_dir,
                    "--cache-dir", cache_dir,
                    "--out-dir", out_dir,
                    "--model-path", model_path,
                    "--voxel", ds["voxel"],
                    "--trunc", ds["trunc"],
                    "--roi-clipping", "0",
                    "--icp-gicp", str(args.icp_gicp),
                    "--icp-rel-scale", str(args.icp_rel_scale),
                    "--icp-sift-weight", str(args.icp_sift_weight),
                    "--sift-ransac", str(args.sift_ransac),
                    "--max-fit-rel-err", str(args.max_fit_rel_err),
                    "--extractor", args.extractor,
                    "--export-mode", args.export_mode,
                    "--auto-remove-tabletop", str(args.auto_remove_tabletop),
                    "--shell-thickness-mm", str(args.shell_thickness_mm),
                    "--shell-closing-mm", str(args.shell_closing_mm),
                    "--cutaway-padding-mm", str(args.cutaway_padding_mm),
                    "--cutaway-seal-pinholes", str(args.cutaway_seal_pinholes),
                    "--plane-cut-ratio", str(args.plane_cut_ratio),
                    "--max-hole-edges", str(args.max_hole_edges),
                    "--force-watertight", str(args.force_watertight),
                    "--poisson-depth", str(args.poisson_depth),
                    "--poisson-flat-base", str(args.poisson_flat_base),
                    "--poisson-point-weight", str(args.poisson_point_weight),
                    "--poisson-samples-per-node", str(args.poisson_samples_per_node),
                    "--poisson-scale", str(args.poisson_scale),
                    "--hole-fairing-iters", str(args.hole_fairing_iters),
                    "--poisson-boundary", args.poisson_boundary,
                ]
                if "max_depth" in ds:
                    run_cmd_args.extend(["--max-depth", str(ds["max_depth"])])
                run_cmd(run_cmd_args)
                run_cmd([
                    args.python, eval_script,
                    "--run-dir", out_dir,
                    "--data-dir", data_dir,
                    "--label", f"{name} ({m_key})",
                ])
            if summary_path.exists():
                summaries[(name, m_key)] = json.loads(summary_path.read_text())

    # If running a subset, also load any existing summaries from the other datasets/models for the summary figure
    all_summaries = {}
    for ds in DATASETS:
        for m_key, _ in MODELS:
            p = out_root / ds["name"] / m_key / "summary.json"
            if (ds["name"], m_key) in summaries:
                all_summaries[(ds["name"], m_key)] = summaries[(ds["name"], m_key)]
            elif p.exists():
                all_summaries[(ds["name"], m_key)] = json.loads(p.read_text())

    if len(all_summaries) == len(DATASETS) * len(MODELS):
        make_summary_figure(all_summaries, DATASETS, MODELS, out_root)
    else:
        make_summary_figure(summaries, datasets, models, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

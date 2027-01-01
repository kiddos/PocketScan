#!/usr/bin/env python3
"""Run and evaluate PocketScan's native pipeline on ETH3D MVS scenes with laser-scan GT."""

from __future__ import annotations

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

DEFAULT_SCENES = ["office", "pipes", "kicker"]

MODELS = [
    ("da2_518", "app/src/main/assets/models/depth_anything_v2_small_fp16.tflite"),
    ("moge_2_vits", "app/src/main/assets/models/moge_2_vits_normal.tflite"),
    ("depth_pro_2_s", "app/src/main/assets/models/depth_pro_2_small_512.tflite"),
    ("da3_small", "app/src/main/assets/models/da3_small_504.tflite"),
]


def run_cmd(cmd: list) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def parse_list_arg(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    items: list[str] = []
    for v in values:
        items.extend(part.strip() for part in v.split(",") if part.strip())
    return items


def print_markdown_table(summaries: dict, scenes: list[str], models: list[tuple[str, str]]) -> None:
    print(
        "\n| Scene | Model | KFs | Depth MAE | Mesh->GT Med | GT->Mesh Med | Acc@20 | Comp@20 | F@10 | F@20 | F@50 | Verts/Tris |"
    )
    print(
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for scene in scenes:
        for m_key, _ in models:
            s = summaries.get((scene, m_key))
            if not s:
                continue
            print(
                f"| `{scene}` | `{m_key}` | {s['keyframes_aligned']}/{s['keyframes_accepted']} | "
                f"{s.get('depth_med_mae_mm', '?')} mm | {s['mesh_to_gt_med_mm']} mm | "
                f"{s['gt_to_mesh_med_mm']} mm | {s['acc_20mm_pct']}% | {s['comp_20mm_pct']}% | "
                f"{s['fscore_10mm_pct']}% | {s['fscore_20mm_pct']}% | {s['fscore_50mm_pct']}% | "
                f"{s['verts']:,}/{s['tris']:,} |"
            )


def make_summary_figure(
    summaries: dict, scenes: list[str], models: list[tuple[str, str]], out_root: Path
) -> None:
    n_cols = max(1, len(scenes))
    n_model_rows = max(1, len(models))
    fig = plt.figure(figsize=(5.4 * n_cols, 4.6 * n_model_rows + 3.8), facecolor="#121417")
    height_ratios = [1.1] * n_model_rows + [0.75]
    gs = fig.add_gridspec(
        n_model_rows + 1, n_cols, height_ratios=height_ratios, hspace=0.24, wspace=0.08
    )

    fig.suptitle(
        "PocketScan ETH3D MVS Laser-GT Benchmark",
        color="white",
        fontsize=17,
        fontweight="bold",
        y=0.975,
    )

    for col, scene in enumerate(scenes):
        for row_idx, (m_key, _) in enumerate(models):
            ax = fig.add_subplot(gs[row_idx, col])
            img_path = out_root / scene / m_key / "mesh_views.png"
            if img_path.exists():
                ax.imshow(Image.open(img_path))
            s = summaries.get((scene, m_key), {})
            title = (
                f"{scene} | {m_key} (KFs {s.get('keyframes_aligned', '?')}/{s.get('keyframes_accepted', '?')})\n"
                f"M->GT={s.get('mesh_to_gt_med_mm', '?')}mm | GT->M={s.get('gt_to_mesh_med_mm', '?')}mm\n"
                f"F@10={s.get('fscore_10mm_pct', '?')}% | F@20={s.get('fscore_20mm_pct', '?')}% | "
                f"F@50={s.get('fscore_50mm_pct', '?')}%"
            )
            ax.set_title(title, color="#e6edf3", fontsize=8.0, pad=5)
            ax.axis("off")

    ax_tbl = fig.add_subplot(gs[n_model_rows, :])
    ax_tbl.axis("off")
    cols = [
        "Scene", "Model", "KFs", "Depth MAE", "Mesh->GT", "GT->Mesh",
        "Acc@20", "Comp@20", "F@10", "F@20", "F@50", "Verts/Tris",
    ]
    rows_data = []
    for scene in scenes:
        for m_key, _ in models:
            s = summaries.get((scene, m_key), {})
            rows_data.append([
                scene,
                m_key,
                f"{s.get('keyframes_aligned', '?')}/{s.get('keyframes_accepted', '?')}",
                f"{s.get('depth_med_mae_mm', '?')} mm",
                f"{s.get('mesh_to_gt_med_mm', '?')} mm",
                f"{s.get('gt_to_mesh_med_mm', '?')} mm",
                f"{s.get('acc_20mm_pct', '?')}%",
                f"{s.get('comp_20mm_pct', '?')}%",
                f"{s.get('fscore_10mm_pct', '?')}%",
                f"{s.get('fscore_20mm_pct', '?')}%",
                f"{s.get('fscore_50mm_pct', '?')}%",
                f"{s.get('verts', '?')}/{s.get('tris', '?')}",
            ])

    tbl = ax_tbl.table(cellText=rows_data, colLabels=cols, loc="center", cellLoc="center")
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

    out_png = out_root / "eth3d_summary.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved {out_png}")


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PocketScan ETH3D MVS laser-GT benchmark.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--build-dir", default="build-host")
    parser.add_argument("--runner", default=None)
    parser.add_argument("--raw-root", default="data/eth3d/mvs")
    parser.add_argument("--prepared-root", default="data/eth3d/prepared")
    parser.add_argument("--out-root", default=None, help="Output directory (default: test-result/eth3d_eval_<commit_hash>).")
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--max-dim", type=int, default=1280)
    parser.add_argument("--gt-voxel-mm", type=float, default=5.0)
    parser.add_argument("--voxel", type=float, default=0.010)
    parser.add_argument("--trunc", type=float, default=0.040)
    parser.add_argument("--max-depth", type=float, default=6.0)
    parser.add_argument("--roi-clipping", type=int, default=0, choices=[0, 1])
    parser.add_argument("--ba-enabled", type=int, default=0, choices=[0, 1])
    parser.add_argument("--icp-enabled", type=int, default=0, choices=[0, 1])
    parser.add_argument("--icp-gicp", type=int, default=1, choices=[0, 1])
    parser.add_argument("--icp-rel-scale", type=int, default=1, choices=[0, 1])
    parser.add_argument("--icp-sift-weight", type=float, default=6.0)
    parser.add_argument("--min-trans-delta", type=float, default=0.0)
    parser.add_argument("--min-rot-deg", type=float, default=0.0)
    parser.add_argument("--extractor", default="marching_cubes", choices=["surface_nets", "marching_cubes"])
    parser.add_argument("--export-mode", default="standard", choices=["standard", "tabletop_solid", "solidified_shell", "cutaway_solid"])
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--force-dump", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    scenes = parse_list_arg(args.scenes) or list(DEFAULT_SCENES)
    selected_model_keys = parse_list_arg(args.models)
    models = [m for m in MODELS if not selected_model_keys or m[0] in selected_model_keys]
    if not models:
        raise SystemExit(f"No matching models for {selected_model_keys}")

    build_dir = Path(args.build_dir)
    runner = Path(args.runner) if args.runner else (build_dir / "pocketscan_pipeline_runner")
    raw_root = Path(args.raw_root)
    prepared_root = Path(args.prepared_root)
    out_root = Path(args.out_root) if args.out_root else Path(f"test-result/eth3d_eval_{get_commit_hash()}")

    prepare_script = BENCHMARK_DIR / "prepare_eth3d_mvs.py"
    tflite_script = BENCHMARK_DIR / "run_tflite_batch.py"
    eval_script = BENCHMARK_DIR / "eval_eth3d_result.py"

    summaries: dict = {}
    for scene in scenes:
        data_dir = prepared_root / scene
        if not args.summary_only and (
            args.force_prepare
            or not (data_dir / "meta.json").exists()
            or not (data_dir / "gt_laser_5mm.npy").exists()
        ):
            cmd = [
                args.python, prepare_script,
                "--scenes", scene,
                "--raw-root", raw_root,
                "--out-root", prepared_root,
                "--max-dim", str(args.max_dim),
                "--gt-voxel-mm", str(args.gt_voxel_mm),
            ]
            if args.force_prepare:
                cmd.append("--force")
            run_cmd(cmd)

        for m_key, model_path in models:
            cache_dir = build_dir / "pipeline_cache" / f"eth3d_{scene}_{m_key}"
            out_dir = out_root / scene / m_key
            summary_path = out_dir / "summary.json"
            if not args.summary_only:
                if args.force_dump or args.force_prepare or not (cache_dir / "manifest.txt").exists():
                    run_cmd([
                        runner, "--mode", "dump",
                        "--data-dir", data_dir,
                        "--cache-dir", cache_dir,
                        "--out-dir", out_dir,
                        "--model-path", model_path,
                        "--voxel", str(args.voxel),
                        "--trunc", str(args.trunc),
                        "--max-depth", str(args.max_depth),
                        "--roi-clipping", str(args.roi_clipping),
                        "--min-trans-delta", str(args.min_trans_delta),
                        "--min-rot-deg", str(args.min_rot_deg),
                    ])
                    run_cmd([
                        args.python, tflite_script,
                        "--model", model_path,
                        "--cache-dir", cache_dir,
                    ])
                run_cmd([
                    runner, "--mode", "run",
                    "--data-dir", data_dir,
                    "--cache-dir", cache_dir,
                    "--out-dir", out_dir,
                    "--model-path", model_path,
                    "--voxel", str(args.voxel),
                    "--trunc", str(args.trunc),
                    "--max-depth", str(args.max_depth),
                    "--roi-clipping", str(args.roi_clipping),
                    "--ba-enabled", str(args.ba_enabled),
                    "--icp-enabled", str(args.icp_enabled),
                    "--icp-gicp", str(args.icp_gicp),
                    "--icp-rel-scale", str(args.icp_rel_scale),
                    "--icp-sift-weight", str(args.icp_sift_weight),
                    "--min-trans-delta", str(args.min_trans_delta),
                    "--min-rot-deg", str(args.min_rot_deg),
                    "--extractor", args.extractor,
                    "--export-mode", args.export_mode,
                ])
                run_cmd([
                    args.python, eval_script,
                    "--run-dir", out_dir,
                    "--data-dir", data_dir,
                    "--max-depth", str(args.max_depth),
                    "--label", f"{scene} ({m_key})",
                ])
            if summary_path.exists():
                summaries[(scene, m_key)] = json.loads(summary_path.read_text(encoding="utf-8"))

    # Load any existing summaries for the full table if running a subset
    all_summaries = {}
    for scene in DEFAULT_SCENES:
        for m_key, _ in MODELS:
            p = out_root / scene / m_key / "summary.json"
            if (scene, m_key) in summaries:
                all_summaries[(scene, m_key)] = summaries[(scene, m_key)]
            elif p.exists():
                all_summaries[(scene, m_key)] = json.loads(p.read_text(encoding="utf-8"))

    if len(all_summaries) == len(DEFAULT_SCENES) * len(MODELS):
        make_summary_figure(all_summaries, DEFAULT_SCENES, MODELS, out_root)
        print_markdown_table(all_summaries, DEFAULT_SCENES, MODELS)
    else:
        make_summary_figure(summaries, scenes, models, out_root)
        print_markdown_table(summaries, scenes, models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

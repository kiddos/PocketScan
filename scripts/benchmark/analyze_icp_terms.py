#!/usr/bin/env python3
"""Comprehensive reliability benchmark comparing Dense Depth ICP vs SIFT term.

Runs:
  1. Pairwise ICP ablation (`--mode eval_icp`) across all 5 datasets on da2_518,
     covering sequential + loop pairs, GT-pose residual/bias diagnostics,
     Depth-only vs SIFT-only (with/without AC-RANSAC) vs Hybrid (w=1, 3, 10),
     and Depth-vs-SIFT step agreement / observability diagnostics.
  2. End-to-end reconstruction benchmark on both clean poses ("do no harm") and
     synthetic cumulative VIO drift trajectories, comparing:
       icp_off, depth_only, sift_only, hybrid_w3, hybrid_w10
     and evaluating ATE/RPE, live SeqICP/LoopICP logs, and final 3D mesh quality.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "build-host" / "pocketscan_pipeline_runner"
EVAL_SCRIPT = Path(__file__).resolve().parent / "eval_dataset_result.py"
MODEL_PATH = REPO_ROOT / "app/src/main/assets/models/depth_anything_v2_small_fp16.tflite"
MODEL_KEY = "da2_518"

DATASETS = [
    {"name": "phone",       "data_dir": "data/video/phone",       "voxel": "0.004", "trunc": "0.016"},
    {"name": "piano",       "data_dir": "data/video/piano",       "voxel": "0.006", "trunc": "0.030"},
    {"name": "table2",      "data_dir": "data/video/table2",      "voxel": "0.004", "trunc": "0.016"},
    {"name": "office",      "data_dir": "data/video/office",      "voxel": "0.006", "trunc": "0.030"},
    {"name": "office2",     "data_dir": "data/video/office2",     "voxel": "0.006", "trunc": "0.030"},
    {"name": "office3",     "data_dir": "data/video/office3",     "voxel": "0.006", "trunc": "0.030"},
]

E2E_VARIANTS = [
    ("icp_off",    ["--icp-enabled", "0"]),
    ("depth_only", ["--icp-enabled", "1", "--icp-depth-term", "1", "--icp-sift-weight", "0"]),
    ("sift_only",  ["--icp-enabled", "1", "--icp-depth-term", "0", "--icp-sift-weight", "3.0"]),
    ("hybrid_w3",  ["--icp-enabled", "1", "--icp-depth-term", "1", "--icp-sift-weight", "3.0"]),
    ("hybrid_w10", ["--icp-enabled", "1", "--icp-depth-term", "1", "--icp-sift-weight", "10.0"]),
]

GATE_VERIFY_VARIANTS = [
    ("icp_off",       ["--icp-enabled", "0"]),
    ("hybrid_old_w3", ["--icp-enabled", "1", "--icp-depth-term", "1", "--icp-sift-verified-gate", "0", "--icp-sift-weight", "3.0"]),
    ("sift_only_w3",  ["--icp-enabled", "1", "--icp-depth-term", "0", "--icp-sift-weight", "3.0"]),
    ("hybrid_new_w3", ["--icp-enabled", "1", "--icp-depth-term", "1", "--icp-sift-verified-gate", "1", "--icp-sift-weight", "3.0"]),
    ("hybrid_new_w6", ["--icp-enabled", "1", "--icp-depth-term", "1", "--icp-sift-verified-gate", "1", "--icp-sift-weight", "6.0"]),
    ("hybrid_new_w10",["--icp-enabled", "1", "--icp-depth-term", "1", "--icp-sift-verified-gate", "1", "--icp-sift-weight", "10.0"]),
]

E2E_CONDITIONS = [
    ("clean",   {"drift_t_mm": 0.0, "drift_r_deg": 0.0, "seed": 42}),
    ("drifted", {"drift_t_mm": 5.0, "drift_r_deg": 0.5, "seed": 42}),
]


def run_cmd(cmd, log_path: Path | None = None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as lf:
            proc = subprocess.run([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = log_path.read_text()[-2000:]
            raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}\n{tail}")
    else:
        subprocess.run([str(c) for c in cmd], check=True)


def run_pairwise(datasets, out_root: Path, skip_run: bool, jobs: int = 4):
    pw_root = out_root / "pairwise"
    all_eval_rows = []
    all_gt_rows = []

    def _run_one(ds):
        name = ds["name"]
        out_dir = pw_root / name
        cache_dir = REPO_ROOT / "build-host" / "pipeline_cache" / f"{name}_{MODEL_KEY}"
        if not skip_run or not (out_dir / "icp_eval.csv").exists():
            cmd = [
                RUNNER,
                "--mode", "eval_icp",
                "--data-dir", REPO_ROOT / ds["data_dir"],
                "--cache-dir", cache_dir,
                "--out-dir", out_dir,
                "--model-path", MODEL_PATH,
                "--voxel", ds["voxel"],
                "--trunc", ds["trunc"],
            ]
            run_cmd(cmd, log_path=out_dir / "eval_icp.log")
        return name, out_dir

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(_run_one, ds) for ds in datasets]
        for fut in as_completed(futs):
            fut.result()

    for ds in datasets:
        name = ds["name"]
        out_dir = pw_root / name
        with open(out_dir / "icp_eval.csv") as f:
            for row in csv.DictReader(f):
                row["dataset"] = name
                all_eval_rows.append(row)
        with open(out_dir / "icp_gt_diag.csv") as f:
            for row in csv.DictReader(f):
                row["dataset"] = name
                all_gt_rows.append(row)

    return all_eval_rows, all_gt_rows


def summarize_pairwise(eval_rows, gt_rows):
    # 1. GT-pose diagnostics per dataset & pair_group
    gt_summary = {}
    by_gt = defaultdict(list)
    for r in gt_rows:
        grp = "loop" if r["pair_type"].startswith("loop") else "seq"
        by_gt[(r["dataset"], grp)].append(r)
        by_gt[("ALL", grp)].append(r)

    for (ds, grp), rows in sorted(by_gt.items()):
        d_rmse = np.array([float(r["depth_rmse_mm"]) for r in rows if int(r["depth_inliers"]) > 0])
        d_bias = np.array([abs(float(r["depth_signed_mean_mm"])) for r in rows if int(r["depth_inliers"]) > 0])
        d_dofs = np.array([int(r["depth_dofs"]) for r in rows])
        s_raw = np.array([int(r["sift_raw"]) for r in rows])
        s_inl = np.array([int(r["sift_inliers"]) for r in rows])
        s_rmse = np.array([float(r["sift_rmse_px"]) for r in rows if int(r["sift_inliers"]) > 0])
        s_dofs = np.array([int(r["sift_dofs"]) for r in rows])
        gt_summary[f"{ds}:{grp}"] = {
            "pairs": len(rows),
            "depth_rmse_med_mm": round(float(np.median(d_rmse)), 2) if len(d_rmse) else 0.0,
            "depth_rmse_p90_mm": round(float(np.percentile(d_rmse, 90)), 2) if len(d_rmse) else 0.0,
            "depth_abs_bias_med_mm": round(float(np.median(d_bias)), 2) if len(d_bias) else 0.0,
            "depth_dofs_med": round(float(np.median(d_dofs)), 1) if len(d_dofs) else 0.0,
            "depth_dofs_ge3_pct": round(100.0 * float(np.mean(d_dofs >= 3)), 1) if len(d_dofs) else 0.0,
            "sift_raw_med": round(float(np.median(s_raw)), 1) if len(s_raw) else 0.0,
            "sift_inl_med": round(float(np.median(s_inl)), 1) if len(s_inl) else 0.0,
            "sift_inl_ge8_pct": round(100.0 * float(np.mean(s_inl >= 8)), 1) if len(s_inl) else 0.0,
            "sift_rmse_med_px": round(float(np.median(s_rmse)), 2) if len(s_rmse) else 0.0,
            "sift_rmse_p90_px": round(float(np.percentile(s_rmse, 90)), 2) if len(s_rmse) else 0.0,
            "sift_dofs_med": round(float(np.median(s_dofs)), 1) if len(s_dofs) else 0.0,
            "sift_dofs_ge3_pct": round(100.0 * float(np.mean(s_dofs >= 3)), 1) if len(s_dofs) else 0.0,
        }

    # 2. Pairwise ablation stats aggregated across all datasets AND per dataset
    by_reg = defaultdict(list)
    for r in eval_rows:
        key = (r["pair_group"], r["pert_label"], r["variant"])
        by_reg[("ALL", *key)].append(r)
        by_reg[(r["dataset"], *key)].append(r)

    reg_summary = {}
    for (ds, pg, pert, var), rows in sorted(by_reg.items()):
        n = len(rows)
        conv_rows = [r for r in rows if int(r["converged"]) == 1]
        acc_rows = [r for r in rows if int(r["accepted"]) == 1]
        n_conv = len(conv_rows)
        n_acc = len(acc_rows)

        # Effective error: if converged use err_after, else prior (err_before)
        et0_all = np.array([float(r["err_t_before_mm"]) for r in rows])
        et1_all = np.array([float(r["err_t_after_mm"]) if int(r["converged"]) == 1 else float(r["err_t_before_mm"]) for r in rows])
        er0_all = np.array([float(r["err_r_before_deg"]) for r in rows])
        er1_all = np.array([float(r["err_r_after_deg"]) if int(r["converged"]) == 1 else float(r["err_r_before_deg"]) for r in rows])

        # Effective error when gated by acceptance (the real production behavior)
        et1_acc = np.array([float(r["err_t_after_mm"]) if int(r["accepted"]) == 1 else float(r["err_t_before_mm"]) for r in rows])
        er1_acc = np.array([float(r["err_r_after_deg"]) if int(r["accepted"]) == 1 else float(r["err_r_before_deg"]) for r in rows])

        et1_conv = np.array([float(r["err_t_after_mm"]) for r in conv_rows]) if n_conv else np.array([])
        er1_conv = np.array([float(r["err_r_after_deg"]) for r in conv_rows]) if n_conv else np.array([])
        et0_conv = np.array([float(r["err_t_before_mm"]) for r in conv_rows]) if n_conv else np.array([])
        er0_conv = np.array([float(r["err_r_before_deg"]) for r in conv_rows]) if n_conv else np.array([])

        # Step comparison cosines (when available in hybrid runs)
        cmp_rows = [r for r in rows if int(r["has_step_cmp"]) == 1]
        t_cos = np.array([float(r["step_t_cos"]) for r in cmp_rows]) if cmp_rows else np.array([])
        r_cos = np.array([float(r["step_r_cos"]) for r in cmp_rows]) if cmp_rows else np.array([])
        d_st = np.array([float(r["depth_step_t_mm"]) for r in cmp_rows]) if cmp_rows else np.array([])
        s_st = np.array([float(r["sift_step_t_mm"]) for r in cmp_rows]) if cmp_rows else np.array([])

        reg_summary[f"{ds}|{pg}|{pert}|{var}"] = {
            "pairs": n,
            "conv_pct": round(100.0 * n_conv / n, 1) if n else 0.0,
            "acc_pct": round(100.0 * n_acc / n, 1) if n else 0.0,
            "err_t_before_med_mm": round(float(np.median(et0_all)), 2),
            "err_t_conv_med_mm": round(float(np.median(et1_conv)), 2) if n_conv else None,
            "err_t_conv_p90_mm": round(float(np.percentile(et1_conv, 90)), 2) if n_conv else None,
            "err_t_all_med_mm": round(float(np.median(et1_all)), 2),
            "err_t_all_p90_mm": round(float(np.percentile(et1_all, 90)), 2),
            "err_t_acc_med_mm": round(float(np.median(et1_acc)), 2),
            "err_r_before_med_deg": round(float(np.median(er0_all)), 2),
            "err_r_conv_med_deg": round(float(np.median(er1_conv)), 2) if n_conv else None,
            "err_r_conv_p90_deg": round(float(np.percentile(er1_conv, 90)), 2) if n_conv else None,
            "err_r_all_med_deg": round(float(np.median(er1_all)), 2),
            "err_r_acc_med_deg": round(float(np.median(er1_acc)), 2),
            "imp_t_pct_of_all": round(100.0 * float(np.mean(et1_all < et0_all - 0.5)), 1),
            "imp_r_pct_of_all": round(100.0 * float(np.mean(er1_all < er0_all - 0.05)), 1),
            "deg_t_2mm_pct": round(100.0 * float(np.mean(et1_all > et0_all + 2.0)), 1),
            "deg_r_05deg_pct": round(100.0 * float(np.mean(er1_all > er0_all + 0.5)), 1),
            "acc_deg_t_2mm_pct": round(100.0 * float(np.mean(et1_acc > et0_all + 2.0)), 1),
            "step_cmp_n": len(cmp_rows),
            "step_t_cos_med": round(float(np.median(t_cos)), 3) if len(t_cos) else None,
            "step_t_conflict_pct": round(100.0 * float(np.mean(t_cos < 0.0)), 1) if len(t_cos) else None,
            "step_r_cos_med": round(float(np.median(r_cos)), 3) if len(r_cos) else None,
            "step_r_conflict_pct": round(100.0 * float(np.mean(r_cos < 0.0)), 1) if len(r_cos) else None,
            "depth_step_t_med_mm": round(float(np.median(d_st)), 2) if len(d_st) else None,
            "sift_step_t_med_mm": round(float(np.median(s_st)), 2) if len(s_st) else None,
        }

    return {"gt_diag": gt_summary, "regimes": reg_summary}


def parse_traj_csv(path: Path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return {}
    ate_in_t = np.array([float(r["ate_in_t_mm"]) for r in rows])
    ate_opt_t = np.array([float(r["ate_opt_t_mm"]) for r in rows])
    ate_in_r = np.array([float(r["ate_in_r_deg"]) for r in rows])
    ate_opt_r = np.array([float(r["ate_opt_r_deg"]) for r in rows])
    rpe_in_t = np.array([float(r["rpe_in_t_mm"]) for r in rows[1:]])
    rpe_opt_t = np.array([float(r["rpe_opt_t_mm"]) for r in rows[1:]])
    rpe_in_r = np.array([float(r["rpe_in_r_deg"]) for r in rows[1:]])
    rpe_opt_r = np.array([float(r["rpe_opt_r_deg"]) for r in rows[1:]])
    rms = lambda a: round(float(np.sqrt(np.mean(a * a))), 2) if len(a) else 0.0
    return {
        "ate_in_t_rmse_mm": rms(ate_in_t),
        "ate_opt_t_rmse_mm": rms(ate_opt_t),
        "ate_in_r_rmse_deg": rms(ate_in_r),
        "ate_opt_r_rmse_deg": rms(ate_opt_r),
        "rpe_in_t_rmse_mm": rms(rpe_in_t),
        "rpe_opt_t_rmse_mm": rms(rpe_opt_t),
        "rpe_in_r_rmse_deg": rms(rpe_in_r),
        "rpe_opt_r_rmse_deg": rms(rpe_opt_r),
    }


def parse_edges_csv(path: Path):
    if not path.exists():
        return {}
    rows = list(csv.DictReader(open(path)))
    seq = [r for r in rows if r["edge_type"] == "seq"]
    loop = [r for r in rows if r["edge_type"] == "loop"]
    cmp_rows = [r for r in rows if int(r["has_step_cmp"]) == 1]
    t_cos = [float(r["step_t_cos"]) for r in cmp_rows]
    r_cos = [float(r["step_r_cos"]) for r in cmp_rows]
    seq_ok_sift = sum(1 for r in seq if r["reason"] == "ok_sift")
    seq_ok_both = sum(1 for r in seq if r["reason"] == "ok_both")
    seq_ok_depth = sum(1 for r in seq if r["reason"] == "ok_depth")
    loop_ok_sift = sum(1 for r in loop if r["reason"] == "ok_sift")
    loop_ok_both = sum(1 for r in loop if r["reason"] == "ok_both")
    loop_ok_depth = sum(1 for r in loop if r["reason"] == "ok_depth")
    return {
        "seq_total": len(seq),
        "seq_accepted": sum(int(r["accepted"]) for r in seq),
        "seq_ok_depth": seq_ok_depth,
        "seq_ok_sift": seq_ok_sift,
        "seq_ok_both": seq_ok_both,
        "loop_total": len(loop),
        "loop_accepted": sum(int(r["accepted"]) for r in loop),
        "loop_ok_depth": loop_ok_depth,
        "loop_ok_sift": loop_ok_sift,
        "loop_ok_both": loop_ok_both,
        "step_t_cos_med": round(float(np.median(t_cos)), 3) if t_cos else None,
        "step_r_cos_med": round(float(np.median(r_cos)), 3) if r_cos else None,
        "step_t_conflict_pct": round(100.0 * float(np.mean(np.array(t_cos) < 0.0)), 1) if t_cos else None,
    }


def run_e2e(datasets, out_root: Path, skip_run: bool, jobs: int = 4, variants=None):
    if variants is None:
        variants = E2E_VARIANTS
    e2e_root = out_root / "e2e"
    results = {}

    tasks = []
    for cond_name, cond_cfg in E2E_CONDITIONS:
        for ds in datasets:
            for var_name, extra_args in variants:
                tasks.append((cond_name, cond_cfg, ds, var_name, extra_args))

    def _run_one(task):
        cond_name, cond_cfg, ds, var_name, extra_args = task
        ds_name = ds["name"]
        cache_dir = REPO_ROOT / "build-host" / "pipeline_cache" / f"{ds_name}_{MODEL_KEY}"
        run_dir = e2e_root / cond_name / ds_name / var_name
        if not skip_run or not (run_dir / "summary.json").exists():
            cmd = [
                RUNNER,
                "--mode", "run",
                "--verbose",
                "--data-dir", REPO_ROOT / ds["data_dir"],
                "--cache-dir", cache_dir,
                "--out-dir", run_dir,
                "--model-path", MODEL_PATH,
                "--voxel", ds["voxel"],
                "--trunc", ds["trunc"],
                "--pose-drift-t-mm", str(cond_cfg["drift_t_mm"]),
                "--pose-drift-r-deg", str(cond_cfg["drift_r_deg"]),
                "--pose-drift-seed", str(cond_cfg["seed"]),
                *extra_args,
            ]
            run_cmd(cmd, log_path=run_dir / "runner.log")
            run_cmd([
                sys.executable, EVAL_SCRIPT,
                "--run-dir", run_dir,
                "--data-dir", REPO_ROOT / ds["data_dir"],
                "--label", f"{ds_name}_{cond_name}_{var_name}",
            ], log_path=run_dir / "eval.log")
        return cond_name, ds_name, var_name, run_dir

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            fut.result()

    for cond_name, _, ds, var_name, _ in tasks:
        ds_name = ds["name"]
        run_dir = e2e_root / cond_name / ds_name / var_name
        mesh_s = json.loads((run_dir / "summary.json").read_text())
        traj_s = parse_traj_csv(run_dir / "trajectory_eval.csv")
        edge_s = parse_edges_csv(run_dir / "icp_edges_log.csv")
        results[f"{cond_name}|{ds_name}|{var_name}"] = {
            "mesh": mesh_s,
            "traj": traj_s,
            "edges": edge_s,
        }
    return results


def plot_pairwise(pw_summary, eval_rows, gt_rows, out_root: Path):
    plt.style.use("dark_background")

    # --- Fig 1: Pairwise Reliability Comparison ---
    variants = [
        "depth_only", "sift_only_w1", "sift_only_w3", "sift_only_w10",
        "sift_only_ransac", "hybrid_w1", "hybrid_w3", "hybrid_w10",
    ]
    v_labels = [
        "Depth\nOnly", "SIFT\nw=1", "SIFT\nw=3", "SIFT\nw=10",
        "SIFT+\nRANSAC", "Hyb\nw=1", "Hyb\nw=3", "Hyb\nw=10",
    ]
    colors = ["#ef5350", "#90caf9", "#42a5f5", "#1565c0", "#26c6da", "#ab47bc", "#66bb6a", "#ffa726"]

    regimes = [
        ("seq",  "0mm_0deg",    "Seq: Unperturbed (0mm, 0°)\nSpurious Drift (Lower=Better)"),
        ("seq",  "15mm_1.5deg", "Seq: 15mm / 1.5° Drift\nResidual Error (Lower=Better)"),
        ("seq",  "35mm_3.5deg", "Seq: 35mm / 3.5° Drift\nResidual Error (Lower=Better)"),
        ("loop", "0mm_0deg",    "Loop: Unperturbed (0mm, 0°)\nSpurious Drift (Lower=Better)"),
        ("loop", "35mm_3.5deg", "Loop: 35mm / 3.5° Drift\nResidual Error (Lower=Better)"),
        ("loop", "80mm_6.0deg", "Loop: 80mm / 6.0° Drift\nResidual Error (Lower=Better)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), facecolor="#121417")
    fig.suptitle(
        "Pairwise ICP Term Reliability Across All 5 Datasets (da2_518): Median Translation Error (mm) & Improvement Rate",
        fontsize=15, fontweight="bold", y=0.98
    )

    for ax, (pg, pert, title) in zip(axes.ravel(), regimes):
        ax.set_facecolor("#1a1d24")
        med_t = []
        p90_t = []
        imp_pct = []
        conv_pct = []
        prior_t = None
        for v in variants:
            s = pw_summary["regimes"].get(f"ALL|{pg}|{pert}|{v}")
            if s is None:
                med_t.append(0.0); p90_t.append(0.0); imp_pct.append(0.0); conv_pct.append(0.0)
            else:
                prior_t = s["err_t_before_med_mm"]
                med_t.append(s["err_t_all_med_mm"])
                p90_t.append(s["err_t_all_p90_mm"])
                imp_pct.append(s["imp_t_pct_of_all"])
                conv_pct.append(s["conv_pct"])

        x = np.arange(len(variants))
        bars = ax.bar(x, med_t, width=0.62, color=colors, alpha=0.9, edgecolor="white", linewidth=0.5)
        if prior_t and prior_t > 0.1:
            ax.axhline(prior_t, color="#ffd54f", linestyle="--", linewidth=1.3, label=f"Prior ({prior_t:.0f}mm)")
            ax.legend(loc="upper right", fontsize=8.5)
        for xi, b, m, p90, imp, cv in zip(x, bars, med_t, p90_t, imp_pct, conv_pct):
            txt = f"{m:.1f}mm\n(p90:{p90:.0f})\n"
            txt += f"conv:{cv:.0f}%" if pert == "0mm_0deg" else f"imp:{imp:.0f}%"
            ax.text(xi, m + max(0.3, max(med_t) * 0.03), txt, ha="center", va="bottom", fontsize=7.5, color="#e6edf3")
        ax.set_xticks(x)
        ax.set_xticklabels(v_labels, fontsize=8.5)
        ax.set_ylabel("Translation Error (mm)")
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_ylim(0, max(max(med_t) * 1.42, (prior_t or 5.0) * 1.25))
        ax.grid(axis="y", alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_root / "fig1_pairwise_reliability.png", dpi=140)
    plt.close()

    # --- Fig 2: Term Diagnostics (GT Bias, Observability DOFs, Step Conflict) ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor="#121417")
    fig.suptitle(
        "Why One Term Beats the Other: GT-Pose Residual Bias, Observability DOFs & Step Agreement",
        fontsize=14, fontweight="bold", y=0.98
    )

    ds_names = [d["name"] for d in DATASETS]
    x = np.arange(len(ds_names))

    # 2a: GT-pose Depth RMSE & |Signed Bias| per dataset (seq)
    ax = axes[0, 0]; ax.set_facecolor("#1a1d24")
    d_rmse = [pw_summary["gt_diag"].get(f"{d}:seq", {}).get("depth_rmse_med_mm", 0) for d in ds_names]
    d_bias = [pw_summary["gt_diag"].get(f"{d}:seq", {}).get("depth_abs_bias_med_mm", 0) for d in ds_names]
    ax.bar(x - 0.18, d_rmse, 0.35, label="GICP Depth RMSE @ GT (mm)", color="#ef5350")
    ax.bar(x + 0.18, d_bias, 0.35, label="|Signed Depth Bias| @ GT (mm)", color="#ffca28")
    for xi, v1, v2 in zip(x, d_rmse, d_bias):
        ax.text(xi - 0.18, v1 + 0.3, f"{v1:.1f}", ha="center", fontsize=8)
        ax.text(xi + 0.18, v2 + 0.3, f"{v2:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(ds_names)
    ax.set_ylabel("Millimeters")
    ax.set_title("Sequential Pairs @ Exact GT Pose: Dense Depth Error & Systematic Bias")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.2)

    # 2b: GT-pose SIFT RMSE (px) & SIFT inliers per dataset (seq & loop)
    ax = axes[0, 1]; ax.set_facecolor("#1a1d24")
    s_seq = [pw_summary["gt_diag"].get(f"{d}:seq", {}).get("sift_rmse_med_px", 0) for d in ds_names]
    s_loop = [pw_summary["gt_diag"].get(f"{d}:loop", {}).get("sift_rmse_med_px", 0) for d in ds_names]
    si_seq = [pw_summary["gt_diag"].get(f"{d}:seq", {}).get("sift_inl_med", 0) for d in ds_names]
    si_loop = [pw_summary["gt_diag"].get(f"{d}:loop", {}).get("sift_inl_med", 0) for d in ds_names]
    ax.bar(x - 0.18, s_seq, 0.35, label="Seq SIFT RMSE @ GT (px)", color="#42a5f5")
    ax.bar(x + 0.18, s_loop, 0.35, label="Loop SIFT RMSE @ GT (px)", color="#26c6da")
    for xi, v1, v2, i1, i2 in zip(x, s_seq, s_loop, si_seq, si_loop):
        ax.text(xi - 0.18, v1 + 0.08, f"{v1:.2f}px\n(n={i1:.0f})", ha="center", fontsize=7.5)
        ax.text(xi + 0.18, v2 + 0.08, f"{v2:.2f}px\n(n={i2:.0f})", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(ds_names)
    ax.set_ylabel("Reprojection RMSE (px)")
    ax.set_title("Exact GT Pose: SIFT 2D-3D Reprojection Error & Median Inliers")
    ax.set_ylim(0, max(max(s_seq + s_loop) * 1.35, 3.0))
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.2)

    # 2c: Well-constrained DOFs (Depth alone vs SIFT alone) at GT
    ax = axes[1, 0]; ax.set_facecolor("#1a1d24")
    dd_seq = [pw_summary["gt_diag"].get(f"{d}:seq", {}).get("depth_dofs_med", 0) for d in ds_names]
    sd_seq = [pw_summary["gt_diag"].get(f"{d}:seq", {}).get("sift_dofs_med", 0) for d in ds_names]
    dd_pct = [pw_summary["gt_diag"].get(f"{d}:seq", {}).get("depth_dofs_ge3_pct", 0) for d in ds_names]
    sd_pct = [pw_summary["gt_diag"].get(f"{d}:seq", {}).get("sift_dofs_ge3_pct", 0) for d in ds_names]
    ax.bar(x - 0.18, dd_seq, 0.35, label="Depth-Only DOFs (median)", color="#ef5350")
    ax.bar(x + 0.18, sd_seq, 0.35, label="SIFT-Only DOFs (median)", color="#42a5f5")
    for xi, v1, v2, p1, p2 in zip(x, dd_seq, sd_seq, dd_pct, sd_pct):
        ax.text(xi - 0.18, v1 + 0.12, f"{v1:.1f}\n(≥3:{p1:.0f}%)", ha="center", fontsize=7.5)
        ax.text(xi + 0.18, v2 + 0.12, f"{v2:.1f}\n(≥3:{p2:.0f}%)", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(ds_names)
    ax.set_ylabel("Well-Constrained DOFs (out of 6)")
    ax.set_ylim(0, 7.2)
    ax.set_title("Geometric Observability: Well-Constrained DOFs (Depth vs SIFT)")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.2)

    # 2d: First-iteration step cosine agreement (Depth vs SIFT) on hybrid_w3
    ax = axes[1, 1]; ax.set_facecolor("#1a1d24")
    cos_0 = [float(r["step_t_cos"]) for r in eval_rows if r["regime"] == "seq_0mm_hybrid_w3" and int(r["has_step_cmp"]) == 1]
    cos_15 = [float(r["step_t_cos"]) for r in eval_rows if r["regime"] == "seq_15mm_hybrid_w3" and int(r["has_step_cmp"]) == 1]
    cos_35 = [float(r["step_t_cos"]) for r in eval_rows if r["regime"] == "seq_35mm_hybrid_w3" and int(r["has_step_cmp"]) == 1]
    bins = np.linspace(-1.0, 1.0, 21)
    if cos_0:
        ax.hist(cos_0, bins=bins, alpha=0.55, label=f"Unperturbed 0mm (med={np.median(cos_0):.2f})", color="#ef5350")
    if cos_15:
        ax.hist(cos_15, bins=bins, alpha=0.55, label=f"Drift 15mm (med={np.median(cos_15):.2f})", color="#ffa726")
    if cos_35:
        ax.hist(cos_35, bins=bins, alpha=0.55, label=f"Drift 35mm (med={np.median(cos_35):.2f})", color="#66bb6a")
    ax.axvline(0.0, color="white", linestyle="--", linewidth=1.0)
    ax.set_xlabel("cos(Δt_depth, Δt_sift)  [+1 = agree, <0 = opposing directions]")
    ax.set_ylabel("Pair Count")
    ax.set_title("Depth vs SIFT First-Iteration Translation Step Agreement")
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_root / "fig2_term_diagnostics.png", dpi=140)
    plt.close()


def plot_e2e(e2e_results, datasets, out_root: Path, variants=None):
    if variants is None:
        variants = E2E_VARIANTS
    plt.style.use("dark_background")
    ds_names = [d["name"] for d in datasets]
    variant_names = [v[0] for v in variants]
    v_colors = {
        "icp_off": "#78909c",
        "depth_only": "#ef5350",
        "hybrid_old_w3": "#ef5350",
        "sift_only": "#42a5f5",
        "sift_only_w3": "#42a5f5",
        "hybrid_w3": "#66bb6a",
        "hybrid_new_w3": "#66bb6a",
        "hybrid_new_w6": "#26c6da",
        "hybrid_w10": "#ffa726",
        "hybrid_new_w10": "#ffa726",
    }

    fig, axes = plt.subplots(2, 2, figsize=(17, 10.5), facecolor="#121417")
    fig.suptitle(
        "End-to-End Pipeline Comparison (da2_518): Clean Poses vs Synthetic Cumulative VIO Drift (5mm, 0.5°/KF)",
        fontsize=14, fontweight="bold", y=0.98
    )

    x = np.arange(len(ds_names))
    w = min(0.16, 0.84 / max(1, len(variant_names)))

    panels = [
        (axes[0, 0], "drifted", lambda r: r["traj"]["ate_opt_t_rmse_mm"], "ATE Translation RMSE (mm)", "Drifted VIO: Final Trajectory ATE (Lower = Better)"),
        (axes[0, 1], "drifted", lambda r: r["mesh"]["fscore_30mm_pct"],   "F-Score @ 30mm (%)",        "Drifted VIO: Final 3D Mesh F@30mm (Higher = Better)"),
        (axes[1, 0], "clean",   lambda r: r["traj"]["ate_opt_t_rmse_mm"], "ATE Translation RMSE (mm)", "Clean Poses ('Do No Harm'): Trajectory Drift Added (Lower = Better)"),
        (axes[1, 1], "clean",   lambda r: r["mesh"]["fscore_30mm_pct"],   "F-Score @ 30mm (%)",        "Clean Poses ('Do No Harm'): Final 3D Mesh F@30mm (Higher = Better)"),
    ]

    for ax, cond, getter, ylabel, title in panels:
        ax.set_facecolor("#1a1d24")
        for idx, var in enumerate(variant_names):
            vals = [getter(e2e_results[f"{cond}|{d}|{var}"]) for d in ds_names]
            offset = (idx - (len(variant_names) - 1) / 2.0) * w
            ax.bar(x + offset, vals, width=w * 0.92, label=var, color=v_colors.get(var, "#ab47bc"))
            for xi, v in zip(x + offset, vals):
                ax.text(xi, v + max(0.3, max(vals) * 0.02), f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(ds_names)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.margins(y=0.22)
        ax.legend(fontsize=8, ncol=3, loc="best")
        ax.grid(axis="y", alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_root / "fig3_e2e_comparison.png", dpi=140)
    plt.close()

    # --- Fig 4: Visual mesh comparison on Drifted trajectories ---
    vis_vars = [v for v in variant_names if v != "sift_only_w3" and v != "hybrid_w10"][:5]
    fig, axes = plt.subplots(len(ds_names), len(vis_vars), figsize=(4.4 * len(vis_vars), 3.8 * len(ds_names)), facecolor="#121417")
    fig.suptitle(
        "Visual Mesh Comparison on Drifted VIO Trajectory (5mm, 0.5°/KF)",
        fontsize=15, fontweight="bold", y=0.992
    )
    for r_idx, ds in enumerate(ds_names):
        for c_idx, var in enumerate(vis_vars):
            ax = axes[r_idx, c_idx] if len(ds_names) > 1 else axes[c_idx]
            img_p = out_root / "e2e" / "drifted" / ds / var / "mesh_views.png"
            if img_p.exists():
                ax.imshow(Image.open(img_p))
            info = e2e_results[f"drifted|{ds}|{var}"]
            ate = info["traj"]["ate_opt_t_rmse_mm"]
            f30 = info["mesh"]["fscore_30mm_pct"]
            sfm = info["mesh"]["sfm_to_mesh_med_mm"]
            ed = info["edges"]
            ax.set_title(
                f"{ds} | {var}\nATE={ate:.1f}mm | SfM={sfm:.1f}mm | F@30={f30:.1f}% | seq={ed.get('seq_accepted',0)}/{ed.get('seq_total',0)} loop={ed.get('loop_accepted',0)}/{ed.get('loop_total',0)}",
                fontsize=7.8, color="#e6edf3"
            )
            ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(out_root / "fig4_e2e_mesh_panel.png", dpi=115)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["full", "verify_gate"], default="full")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--datasets", nargs="*", default=[d["name"] for d in DATASETS])
    parser.add_argument("--skip-pairwise-run", action="store_true")
    parser.add_argument("--skip-e2e-run", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    out_dir_str = args.out_dir or (
        "test-result/icp_gate_verification" if args.suite == "verify_gate" else "test-result/icp_term_analysis"
    )
    out_root = REPO_ROOT / out_dir_str
    out_root.mkdir(parents=True, exist_ok=True)
    selected = [d for d in DATASETS if d["name"] in set(args.datasets)]

    if args.suite == "full":
        eval_rows, gt_rows = run_pairwise(selected, out_root, args.skip_pairwise_run, jobs=args.jobs)
        pw_summary = summarize_pairwise(eval_rows, gt_rows)
        (out_root / "pairwise_summary.json").write_text(json.dumps(pw_summary, indent=2))
        plot_pairwise(pw_summary, eval_rows, gt_rows, out_root)

        e2e_results = run_e2e(selected, out_root, args.skip_e2e_run, jobs=args.jobs, variants=E2E_VARIANTS)
        (out_root / "e2e_summary.json").write_text(json.dumps(e2e_results, indent=2))
        plot_e2e(e2e_results, selected, out_root, variants=E2E_VARIANTS)
    else:
        e2e_results = run_e2e(selected, out_root, args.skip_e2e_run, jobs=args.jobs, variants=GATE_VERIFY_VARIANTS)
        (out_root / "e2e_summary.json").write_text(json.dumps(e2e_results, indent=2))
        plot_e2e(e2e_results, selected, out_root, variants=GATE_VERIFY_VARIANTS)

    print("\nDone! Outputs written to:", out_root)


if __name__ == "__main__":
    main()

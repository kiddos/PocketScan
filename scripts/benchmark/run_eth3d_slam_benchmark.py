#!/usr/bin/env python3
"""Benchmark PocketScan pose recovery (SIFT+ICP+BA) and RGB-D depth accuracy on ETH3D SLAM.

Evaluates against ETH3D SLAM's independent Vicon mocap `groundtruth.txt` poses
and `uint16 / 5000` RGB-D depth maps across a sweep of injected VIO drift levels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import trimesh

BENCHMARK_DIR = Path(__file__).resolve().parent
DEPTH_SCALE = 5000.0

DEFAULT_SCENES = ["table_3", "plant_1"]
DEFAULT_DRIFT_LEVELS = ["0:0", "5:0.5", "15:1.5", "30:3.0"]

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


def parse_drift_levels(raw: list[str]) -> list[tuple[float, float]]:
    levels: list[tuple[float, float]] = []
    for entry in raw:
        t_str, r_str = entry.split(":")
        levels.append((float(t_str), float(r_str)))
    return levels


def load_obj_mesh(obj_path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    faces = []
    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append([float(p[1]), float(p[2]), float(p[3])])
            elif line.startswith("f "):
                p = line.split()[1:4]
                faces.append([int(x.split("/")[0]) - 1 for x in p])
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)


def compute_trajectory_metrics(traj_csv: Path) -> dict:
    if not traj_csv.exists():
        return {}
    ate_in_t, ate_opt_t, ate_in_r, ate_opt_r = [], [], [], []
    rpe_in_t, rpe_opt_t, rpe_in_r, rpe_opt_r = [], [], [], []
    with open(traj_csv, "r", encoding="utf-8") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            ate_in_t.append(float(r["ate_in_t_mm"]))
            ate_opt_t.append(float(r["ate_opt_t_mm"]))
            ate_in_r.append(float(r["ate_in_r_deg"]))
            ate_opt_r.append(float(r["ate_opt_r_deg"]))
            if idx > 0:
                rpe_in_t.append(float(r["rpe_in_t_mm"]))
                rpe_opt_t.append(float(r["rpe_opt_t_mm"]))
                rpe_in_r.append(float(r["rpe_in_r_deg"]))
                rpe_opt_r.append(float(r["rpe_opt_r_deg"]))

    def rmse(vals: list[float]) -> float:
        if not vals:
            return 0.0
        a = np.asarray(vals, dtype=np.float64)
        return float(np.sqrt(np.mean(a * a)))

    in_t = rmse(ate_in_t)
    opt_t = rmse(ate_opt_t)
    chg_pct = ((opt_t - in_t) / in_t * 100.0) if in_t > 1e-6 else 0.0
    return {
        "n_kfs": len(ate_in_t),
        "ate_in_t_mm": round(in_t, 2),
        "ate_opt_t_mm": round(opt_t, 2),
        "ate_t_change_pct": round(chg_pct, 1),
        "ate_in_r_deg": round(rmse(ate_in_r), 3),
        "ate_opt_r_deg": round(rmse(ate_opt_r), 3),
        "rpe_in_t_mm": round(rmse(rpe_in_t), 2),
        "rpe_opt_t_mm": round(rmse(rpe_opt_t), 2),
        "rpe_in_r_deg": round(rmse(rpe_in_r), 3),
        "rpe_opt_r_deg": round(rmse(rpe_opt_r), 3),
    }


def compute_icp_edge_stats(edge_csv: Path) -> dict:
    if not edge_csv.exists():
        return {"seq_accepted": 0, "seq_total": 0, "loop_accepted": 0, "loop_total": 0}
    seq_acc = seq_tot = loop_acc = loop_tot = 0
    with open(edge_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            etype = r.get("edge_type", "")
            acc = int(r.get("accepted", "0")) == 1
            if etype == "seq":
                seq_tot += 1
                if acc:
                    seq_acc += 1
            elif etype == "loop":
                loop_tot += 1
                if acc:
                    loop_acc += 1
    return {
        "seq_accepted": seq_acc,
        "seq_total": seq_tot,
        "loop_accepted": loop_acc,
        "loop_total": loop_tot,
    }


def compute_rgbd_zbuffer_error(
    verts: np.ndarray,
    faces: np.ndarray,
    data_dir: Path,
    max_views: int = 20,
    max_depth: float = 3.5,
) -> dict:
    if len(verts) == 0 or len(faces) == 0:
        return {}
    fx, fy, cx, cy = map(float, (data_dir / "calibration.txt").read_text(encoding="utf-8").split()[:4])
    poses = []
    for line in (data_dir / "poses.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        poses.append(np.array([float(x) for x in p[4:20]], dtype=np.float64).reshape(4, 4))
    depth_rels = [l.split()[2] for l in (data_dir / "depth_list.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    n = min(len(poses), len(depth_rels))
    if n == 0:
        return {}

    idxs = np.linspace(0, n - 1, min(max_views, n), dtype=int)
    errs_mm = []
    total_valid = 0
    total_hits = 0

    for i in idxs:
        dp_u16 = cv2.imread(str(data_dir / depth_rels[i]), cv2.IMREAD_UNCHANGED)
        if dp_u16 is None:
            continue
        h, w = dp_u16.shape
        z_gt = dp_u16.astype(np.float64) / DEPTH_SCALE
        valid_gt = (z_gt > 0.20) & (z_gt < max_depth)
        total_valid += int(valid_gt.sum())
        if not np.any(valid_gt):
            continue

        T_wc = poses[i]
        R_cw = T_wc[:3, :3].T
        t_cw = -R_cw @ T_wc[:3, 3]
        vc = (verts @ R_cw.T) + t_cw
        vz = vc[:, 2]
        fz = vz[faces]
        front = np.all(fz > 0.05, axis=1)
        if not np.any(front):
            continue
        vf = faces[front]
        vfz = fz[front]

        inv_vz = 1.0 / np.maximum(vz, 1e-6)
        u_all = fx * (vc[:, 0] * inv_vz) + cx
        v_all = fy * (vc[:, 1] * inv_vz) + cy
        fu = u_all[vf]
        fv = v_all[vf]
        in_f = (fu.max(axis=1) >= 0) & (fu.min(axis=1) < w) & (fv.max(axis=1) >= 0) & (fv.min(axis=1) < h)
        if not np.any(in_f):
            continue
        vf = vf[in_f]
        vfz = vfz[in_f]
        fu = fu[in_f]
        fv = fv[in_f]

        # Rasterize rendered mesh depth back-to-front at half res for speed
        z_mean = vfz.mean(axis=1)
        order = np.argsort(-z_mean)
        id_buf = np.full((h, w), -1, dtype=np.int32)
        pts2d = np.stack([np.round(fu[order]).astype(np.int32), np.round(fv[order]).astype(np.int32)], axis=2)
        for draw_idx, tri in enumerate(pts2d):
            cv2.fillConvexPoly(id_buf, tri, int(draw_idx), lineType=cv2.LINE_4)

        ys, xs = np.where(valid_gt & (id_buf >= 0))
        if len(xs) == 0:
            continue
        # Subsample to keep eval fast and unbiased across frames
        if len(xs) > 40_000:
            sel = np.linspace(0, len(xs) - 1, 40_000, dtype=int)
            ys, xs = ys[sel], xs[sel]
        hit_draw = id_buf[ys, xs]
        hit_vis = order[hit_draw]
        total_hits += int((valid_gt & (id_buf >= 0)).sum())

        tris = vf[hit_vis]
        v0 = vc[tris[:, 0]]
        v1 = vc[tris[:, 1]]
        v2 = vc[tris[:, 2]]
        n_tri = np.cross(v1 - v0, v2 - v0)
        rays = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs, dtype=np.float64)], axis=1)
        denom = np.einsum("ij,ij->i", rays, n_tri)
        numer = np.einsum("ij,ij->i", v0, n_tri)
        with np.errstate(divide="ignore", invalid="ignore"):
            z_plane = numer / denom
        good_p = (np.abs(denom) > 1e-9) & np.isfinite(z_plane) & (z_plane > 0.05) & (z_plane < 10.0)
        z_mesh = np.where(good_p, z_plane, z_mean[hit_vis])
        errs_mm.append(np.abs(z_mesh - z_gt[ys, xs]) * 1000.0)

    if not errs_mm:
        return {}
    e = np.concatenate(errs_mm)
    return {
        "rgbd_zbuf_med_mm": round(float(np.median(e)), 2),
        "rgbd_zbuf_mae_mm": round(float(np.mean(e)), 2),
        "rgbd_zbuf_p90_mm": round(float(np.percentile(e, 90)), 2),
        "rgbd_zbuf_cov_pct": round(float(100.0 * total_hits / max(1, total_valid)), 1),
    }


def evaluate_run(run_dir: Path, data_dir: Path, label: str, max_depth: float) -> dict:
    traj = compute_trajectory_metrics(run_dir / "trajectory_eval.csv")
    icp = compute_icp_edge_stats(run_dir / "icp_edges_log.csv")

    obj_path = run_dir / "model.obj"
    gt_path = data_dir / "gt_rgbd_5mm.npy"
    geom: dict = {}
    zbuf: dict = {}

    if obj_path.exists() and gt_path.exists():
        verts, faces = load_obj_mesh(obj_path)
        if len(verts) > 0 and len(faces) > 0:
            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            area_m2 = float(mesh.area)
            gt_pts = np.load(gt_path).astype(np.float64, copy=False)

            n_samples = int(min(300_000, max(len(verts), area_m2 / (0.005 ** 2))))
            np.random.seed(0)
            sampled, _ = trimesh.sample.sample_surface(mesh, n_samples)
            surf_pts = np.vstack([verts, sampled])

            d_m2g, _ = cKDTree(gt_pts).query(surf_pts, k=1, workers=-1)
            d_m2g *= 1000.0
            d_g2m, _ = cKDTree(surf_pts).query(gt_pts, k=1, workers=-1)
            d_g2m *= 1000.0

            geom = {
                "verts": int(len(verts)),
                "tris": int(len(faces)),
                "mesh_to_gt_med_mm": round(float(np.median(d_m2g)), 2),
                "gt_to_mesh_med_mm": round(float(np.median(d_g2m)), 2),
            }
            for tau in (10.0, 20.0, 50.0):
                ti = int(tau)
                acc = float(np.mean(d_m2g < tau))
                comp = float(np.mean(d_g2m < tau))
                f1 = (2.0 * acc * comp / (acc + comp)) if (acc + comp) > 0 else 0.0
                geom[f"acc_{ti}mm_pct"] = round(acc * 100.0, 1)
                geom[f"comp_{ti}mm_pct"] = round(comp * 100.0, 1)
                geom[f"fscore_{ti}mm_pct"] = round(f1 * 100.0, 1)

            zbuf = compute_rgbd_zbuffer_error(verts, faces, data_dir, max_depth=max_depth)

    summary = {"label": label, **traj, **icp, **geom, **zbuf}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def make_summary_figure(
    results: list[dict], scenes: list[str], out_path: Path, model_key: str
) -> None:
    n_scenes = max(1, len(scenes))
    fig = plt.figure(figsize=(16, 4.4 * n_scenes + 4.4), facecolor="#121417")
    gs = fig.add_gridspec(n_scenes + 1, 3, height_ratios=[1.0] * n_scenes + [0.95], hspace=0.38, wspace=0.26)
    fig.suptitle(
        f"ETH3D SLAM Vicon-GT Pose Recovery & RGB-D Depth Benchmark ({model_key})",
        color="white",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    for row, scene in enumerate(scenes):
        sr = [r for r in results if r["scene"] == scene]
        labels = [f"{r['drift_t_mm']:g}mm\n{r['drift_r_deg']:g}°" for r in sr]
        x = np.arange(len(sr))
        w = 0.36

        # Panel 0: ATE_t before vs after
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.set_facecolor("#181b20")
        ax0.bar(x - w / 2, [r.get("ate_in_t_mm", 0) for r in sr], w, color="#f78166", label="Input VIO")
        ax0.bar(x + w / 2, [r.get("ate_opt_t_mm", 0) for r in sr], w, color="#58a6ff", label="After SIFT+ICP+BA")
        ax0.set_title(f"{scene}: ATE Translation RMSE (mm)", color="#e6edf3", fontsize=11)
        ax0.set_xticks(x); ax0.set_xticklabels(labels, color="#c9d1d9", fontsize=9)
        ax0.set_ylabel("mm", color="#c9d1d9")
        ax0.tick_params(colors="#c9d1d9")
        ax0.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)
        for sp in ax0.spines.values():
            sp.set_edgecolor("#30363d")

        # Panel 1: RPE_t before vs after
        ax1 = fig.add_subplot(gs[row, 1])
        ax1.set_facecolor("#181b20")
        ax1.bar(x - w / 2, [r.get("rpe_in_t_mm", 0) for r in sr], w, color="#f78166", label="Input VIO")
        ax1.bar(x + w / 2, [r.get("rpe_opt_t_mm", 0) for r in sr], w, color="#3fb950", label="After SIFT+ICP+BA")
        ax1.set_title(f"{scene}: RPE Translation RMSE (mm)", color="#e6edf3", fontsize=11)
        ax1.set_xticks(x); ax1.set_xticklabels(labels, color="#c9d1d9", fontsize=9)
        ax1.set_ylabel("mm", color="#c9d1d9")
        ax1.tick_params(colors="#c9d1d9")
        ax1.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)
        for sp in ax1.spines.values():
            sp.set_edgecolor("#30363d")

        # Panel 2: F@20mm & RGB-D Z-buf Med vs drift
        ax2 = fig.add_subplot(gs[row, 2])
        ax2.set_facecolor("#181b20")
        ax2.plot(x, [r.get("fscore_20mm_pct", 0) for r in sr], "o-", color="#d2a8ff", linewidth=2, label="F@20mm (%)")
        ax2.set_title(f"{scene}: Geometry F@20 & RGB-D ZBuf Error", color="#e6edf3", fontsize=11)
        ax2.set_xticks(x); ax2.set_xticklabels(labels, color="#c9d1d9", fontsize=9)
        ax2.set_ylabel("F@20 (%)", color="#d2a8ff")
        ax2.tick_params(axis="y", colors="#d2a8ff")
        ax2.tick_params(axis="x", colors="#c9d1d9")
        for sp in ax2.spines.values():
            sp.set_edgecolor("#30363d")

        ax2r = ax2.twinx()
        ax2r.plot(x, [r.get("rgbd_zbuf_med_mm", 0) for r in sr], "s--", color="#ffa657", linewidth=2, label="ZBuf Med (mm)")
        ax2r.set_ylabel("ZBuf Med (mm)", color="#ffa657")
        ax2r.tick_params(axis="y", colors="#ffa657")
        for sp in ax2r.spines.values():
            sp.set_edgecolor("#30363d")

    ax_tbl = fig.add_subplot(gs[n_scenes, :])
    ax_tbl.axis("off")
    cols = [
        "Scene", "Drift", "KFs", "Seq ICP", "Loop ICP",
        "ATE_t (in->opt)", "ATE_r (in->opt)", "RPE_t (in->opt)",
        "M->GT Med", "ZBuf Med", "F@20", "F@50",
    ]
    rows_data = [
        [
            r["scene"],
            f"{r['drift_t_mm']:g}mm/{r['drift_r_deg']:g}°",
            str(r.get("n_kfs", "?")),
            f"{r.get('seq_accepted', 0)}/{r.get('seq_total', 0)}",
            f"{r.get('loop_accepted', 0)}/{r.get('loop_total', 0)}",
            f"{r.get('ate_in_t_mm', '?')}->{r.get('ate_opt_t_mm', '?')}mm",
            f"{r.get('ate_in_r_deg', '?')}->{r.get('ate_opt_r_deg', '?')}°",
            f"{r.get('rpe_in_t_mm', '?')}->{r.get('rpe_opt_t_mm', '?')}mm",
            f"{r.get('mesh_to_gt_med_mm', '?')}mm",
            f"{r.get('rgbd_zbuf_med_mm', '?')}mm",
            f"{r.get('fscore_20mm_pct', '?')}%",
            f"{r.get('fscore_50mm_pct', '?')}%",
        ]
        for r in results
    ]
    tbl = ax_tbl.table(cellText=rows_data, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.8)
    tbl.scale(1.0, 1.55)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#2d333b")
        if r == 0:
            cell.set_facecolor("#21262d")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#161b22" if r % 2 == 1 else "#1c2128")
            cell.set_text_props(color="#e6edf3")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved {out_path}")


def print_markdown_table(results: list[dict]) -> None:
    print(
        "\n| Scene | Drift | KFs | Seq ICP | Loop ICP | ATE_t (in→opt) | ATE_r (in→opt) | RPE_t (in→opt) | M→GT Med | ZBuf Med | F@20 | F@50 |"
    )
    print(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for r in results:
        print(
            f"| `{r['scene']}` | {r['drift_t_mm']:g}mm/{r['drift_r_deg']:g}° | {r.get('n_kfs', '?')} | "
            f"{r.get('seq_accepted', 0)}/{r.get('seq_total', 0)} | {r.get('loop_accepted', 0)}/{r.get('loop_total', 0)} | "
            f"{r.get('ate_in_t_mm', '?')}→{r.get('ate_opt_t_mm', '?')} mm ({r.get('ate_t_change_pct', 0):+.1f}%) | "
            f"{r.get('ate_in_r_deg', '?')}→{r.get('ate_opt_r_deg', '?')}° | "
            f"{r.get('rpe_in_t_mm', '?')}→{r.get('rpe_opt_t_mm', '?')} mm | "
            f"{r.get('mesh_to_gt_med_mm', '?')} mm | {r.get('rgbd_zbuf_med_mm', '?')} mm | "
            f"{r.get('fscore_20mm_pct', '?')}% | {r.get('fscore_50mm_pct', '?')}% |"
        )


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
    parser = argparse.ArgumentParser(description="Run ETH3D SLAM Vicon-GT pose & RGB-D benchmark.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--build-dir", default="build-host")
    parser.add_argument("--runner", default=None)
    parser.add_argument("--raw-root", default="data/eth3d/slam")
    parser.add_argument("--prepared-root", default="data/eth3d/slam_prepared")
    parser.add_argument("--out-root", default=None, help="Output directory (default: test-result/eth3d_slam_eval_<commit_hash>).")
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--model", default="da2_518", choices=[m[0] for m in MODELS])
    parser.add_argument("--drift-levels", nargs="+", default=list(DEFAULT_DRIFT_LEVELS))
    parser.add_argument("--drift-seed", type=int, default=42)
    parser.add_argument("--voxel", type=float, default=0.005)
    parser.add_argument("--trunc", type=float, default=0.020)
    parser.add_argument("--max-depth", type=float, default=3.5)
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--force-dump", action="store_true")
    args = parser.parse_args()

    scenes = parse_list_arg(args.scenes) or list(DEFAULT_SCENES)
    drift_levels = parse_drift_levels(args.drift_levels)
    model_path = dict(MODELS)[args.model]

    build_dir = Path(args.build_dir)
    runner = Path(args.runner) if args.runner else (build_dir / "pocketscan_pipeline_runner")
    prepared_root = Path(args.prepared_root)
    out_root = Path(args.out_root) if args.out_root else Path(f"test-result/eth3d_slam_eval_{get_commit_hash()}")
    prepare_script = BENCHMARK_DIR / "prepare_eth3d_slam.py"
    tflite_script = BENCHMARK_DIR / "run_tflite_batch.py"

    all_results: list[dict] = []
    for scene in scenes:
        data_dir = prepared_root / scene
        if args.force_prepare or not (data_dir / "meta.json").exists() or not (data_dir / "gt_rgbd_5mm.npy").exists():
            cmd = [
                args.python, prepare_script,
                "--scenes", scene,
                "--raw-root", args.raw_root,
                "--out-root", prepared_root,
            ]
            if args.force_prepare:
                cmd.append("--force")
            run_cmd(cmd)

        cache_dir = build_dir / "pipeline_cache" / f"eth3d_slam_{scene}_{args.model}"
        if args.force_dump or args.force_prepare or not (cache_dir / "manifest.txt").exists():
            tmp_out = out_root / scene / args.model / "_dump"
            run_cmd([
                runner, "--mode", "dump",
                "--data-dir", data_dir,
                "--cache-dir", cache_dir,
                "--out-dir", tmp_out,
                "--model-path", model_path,
                "--voxel", str(args.voxel),
                "--trunc", str(args.trunc),
                "--max-depth", str(args.max_depth),
                "--roi-clipping", "0",
            ])
            run_cmd([
                args.python, tflite_script,
                "--model", model_path,
                "--cache-dir", cache_dir,
            ])

        for t_mm, r_deg in drift_levels:
            tag = f"drift_{t_mm:g}mm_{r_deg:g}deg"
            out_dir = out_root / scene / args.model / tag
            run_cmd([
                runner, "--mode", "run",
                "--data-dir", data_dir,
                "--cache-dir", cache_dir,
                "--out-dir", out_dir,
                "--model-path", model_path,
                "--voxel", str(args.voxel),
                "--trunc", str(args.trunc),
                "--max-depth", str(args.max_depth),
                "--roi-clipping", "0",
                "--ba-enabled", "1",
                "--icp-enabled", "1",
                "--pose-drift-t-mm", str(t_mm),
                "--pose-drift-r-deg", str(r_deg),
                "--pose-drift-seed", str(args.drift_seed),
            ])
            s = evaluate_run(out_dir, data_dir, f"{scene} ({args.model}, {tag})", args.max_depth)
            s["scene"] = scene
            s["model"] = args.model
            s["drift_t_mm"] = t_mm
            s["drift_r_deg"] = r_deg
            all_results.append(s)

    print_markdown_table(all_results)
    make_summary_figure(all_results, scenes, out_root / "eth3d_slam_pose_summary.png", args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate a PocketScan reconstruction run against ETH3D laser-scanner GT."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh


def load_obj_with_colors(obj_path: Path):
    verts = []
    colors = []
    faces = []
    with open(obj_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(parts) >= 7:
                    colors.append([float(parts[4]), float(parts[5]), float(parts[6])])
                else:
                    colors.append([0.7, 0.7, 0.7])
            elif line.startswith("f "):
                parts = line.split()[1:4]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                faces.append(idx)
    return (
        np.array(verts, dtype=np.float64),
        np.clip(np.array(colors, dtype=np.float64), 0.0, 1.0),
        np.array(faces, dtype=np.int32),
    )


def load_poses(poses_path: Path) -> list[np.ndarray]:
    poses: list[np.ndarray] = []
    for line in poses_path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 20:
            continue
        poses.append(np.array([float(x) for x in parts[4:20]], dtype=np.float64).reshape(4, 4))
    return poses


def build_up_basis(world_up: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation R_world_to_canon whose Y axis aligns with world_up."""
    up = np.asarray(world_up, dtype=np.float64)
    up /= max(1e-12, float(np.linalg.norm(up)))
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    right = np.cross(ref, up)
    right /= max(1e-12, float(np.linalg.norm(right)))
    forward = np.cross(up, right)
    # Rows transform world -> canonical (+X right, +Y up, +Z forward)
    return np.stack([right, up, forward], axis=0)


def project_view_points(pts_canon: np.ndarray, view_mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if view_mode == "top":
        return pts_canon[:, 0], -pts_canon[:, 2], pts_canon[:, 1]
    angles = {
        "oblique_front": (32.0, 28.0),
        "oblique_side": (122.0, 24.0),
        "oblique_back": (212.0, 28.0),
    }
    az_deg, el_deg = angles.get(view_mode, (32.0, 28.0))
    az, el = np.radians(az_deg), np.radians(el_deg)
    Ry = np.array([[np.cos(az), 0, np.sin(az)], [0, 1, 0], [-np.sin(az), 0, np.cos(az)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    pr = (Rx @ (Ry @ pts_canon.T)).T
    return pr[:, 0], pr[:, 1], pr[:, 2]


def render_mesh_solid(
    verts: np.ndarray,
    colors: np.ndarray,
    faces: np.ndarray,
    R_canon: np.ndarray,
    view_mode: str,
    img_size: tuple[int, int] = (900, 700),
    shade: bool = True,
    center: np.ndarray | None = None,
) -> np.ndarray:
    w, h = img_size
    if len(verts) == 0 or len(faces) == 0:
        return np.full((h, w, 3), 24, dtype=np.uint8)

    if center is None:
        center = np.median(verts, axis=0)
    p_canon = (verts - center) @ R_canon.T
    x2d, y2d, zbuf = project_view_points(p_canon, view_mode)

    x0, x1 = np.percentile(x2d, [0.5, 99.5])
    y0, y1 = np.percentile(y2d, [0.5, 99.5])
    pad_x = max(0.05, 0.08 * (x1 - x0))
    pad_y = max(0.05, 0.08 * (y1 - y0))
    x0 -= pad_x
    x1 += pad_x
    y0 -= pad_y
    y1 += pad_y

    scale = min((w - 20) / max(1e-4, x1 - x0), (h - 20) / max(1e-4, y1 - y0))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    u = np.round((x2d - cx) * scale + w * 0.5).astype(np.int32)
    v = np.round(-(y2d - cy) * scale + h * 0.5).astype(np.int32)

    f_z = zbuf[faces].mean(axis=1)
    f_col = colors[faces].mean(axis=1)
    if shade:
        v0 = p_canon[faces[:, 0]]
        v1 = p_canon[faces[:, 1]]
        v2 = p_canon[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.maximum(fn_len, 1e-12)
        light = np.array([0.35, 0.85, 0.38])
        light /= np.linalg.norm(light)
        ndotl = np.abs(fn @ light)
        f_col = np.clip(f_col * (0.45 + 0.55 * ndotl[:, None]), 0.0, 1.0)

    # Painter's algorithm back-to-front (smaller z drawn first for +Z toward viewer)
    order = np.argsort(f_z)
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    pts2d = np.stack([u, v], axis=1)
    f_pts = pts2d[faces[order]]
    f_col_u8 = np.clip(np.round(f_col[order] * 255.0), 0, 255).astype(np.uint8)
    for tri, col in zip(f_pts, f_col_u8):
        cv2.fillConvexPoly(img, tri, (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_4)
    return img


def filter_frustum_visible_gt(
    gt_pts: np.ndarray,
    poses: list[np.ndarray],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    img_w: int,
    img_h: int,
    max_depth: float,
    min_depth: float = 0.15,
) -> np.ndarray:
    """Return boolean mask of GT points visible in at least one camera frustum."""
    vis = np.zeros(len(gt_pts), dtype=bool)
    for T_wc in poses:
        R_cw = T_wc[:3, :3].T
        t_cw = -R_cw @ T_wc[:3, 3]
        pc = (gt_pts @ R_cw.T) + t_cw
        z = pc[:, 2]
        in_z = (z > min_depth) & (z <= max_depth)
        if not np.any(in_z):
            continue
        idx = np.flatnonzero(in_z)
        inv_z = 1.0 / z[idx]
        u = fx * (pc[idx, 0] * inv_z) + cx
        v = fy * (pc[idx, 1] * inv_z) + cy
        in_img = (u >= 0.0) & (u < img_w) & (v >= 0.0) & (v < img_h)
        vis[idx[in_img]] = True
    return vis


def evaluate_run(run_dir: Path, data_dir: Path, label: str, max_depth: float) -> dict | None:
    csv_path = run_dir / "keyframe_metrics.csv"
    obj_path = run_dir / "model.obj"
    raw_obj_path = run_dir / "raw_mesh.obj"
    gt_path = data_dir / "gt_laser_5mm.npy"
    meta_path = data_dir / "meta.json"
    calib_path = data_dir / "calibration.txt"
    poses_path = data_dir / "poses.txt"

    if not gt_path.exists():
        raise FileNotFoundError(f"Missing laser GT file: {gt_path}")

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    n_kf = len(rows)
    valid_rows = [r for r in rows if int(r["align_valid"]) == 1]
    scales = np.array([float(r["scale"]) for r in valid_rows]) if valid_rows else np.array([])
    maes = np.array([float(r["eval_mae_mm"]) for r in valid_rows if float(r["eval_cov"]) > 0])
    meds = np.array([float(r["eval_med_mm"]) for r in valid_rows if float(r["eval_cov"]) > 0])
    covs = np.array([float(r["eval_cov"]) for r in valid_rows])
    cons_rejs = (
        np.array([float(r["consist_rej_pct"]) for r in valid_rows[1:]])
        if len(valid_rows) > 1
        else np.array([0.0])
    )
    scale_cv = float(np.std(scales) / max(1e-9, np.median(scales))) if len(scales) > 0 else 0.0

    print(f"\n================ ETH3D LASER-GT EVALUATION: {label} ({run_dir}) ================")
    print(f"Keyframes: {n_kf} accepted, {len(valid_rows)}/{n_kf} aligned valid")
    if len(scales) > 0:
        print(
            f"Scale s: median={np.median(scales):.6f}, min={scales.min():.6f}, "
            f"max={scales.max():.6f}, CV={scale_cv * 100:.1f}%"
        )
    if len(maes) > 0:
        print(
            f"Held-out Sparse Depth Error: median MAE={np.median(maes):.1f} mm, "
            f"med_abs={np.median(meds):.1f} mm, valid_cov={np.mean(covs) * 100:.1f}%"
        )

    if not obj_path.exists():
        print("WARNING: model.obj does not exist!")
        return None

    verts, colors, faces = load_obj_with_colors(obj_path)
    if len(verts) == 0 or len(faces) == 0:
        print("WARNING: model.obj is empty!")
        return None

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    area_m2 = float(mesh.area)
    raw_v, _, raw_f = (
        load_obj_with_colors(raw_obj_path) if raw_obj_path.exists() else (verts, colors, faces)
    )

    poses = load_poses(poses_path)
    fx, fy, cx, cy = map(float, calib_path.read_text(encoding="utf-8").split()[:4])

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if "width" in meta and "height" in meta:
        img_w, img_h = int(meta["width"]), int(meta["height"])
    else:
        first_line = next(
            l for l in poses_path.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")
        )
        img_w, img_h = Image.open(data_dir / first_line.split()[2]).size

    if "world_up" in meta:
        world_up = np.array(meta["world_up"], dtype=np.float64)
    else:
        world_up = np.mean([-T[:3, 1] for T in poses], axis=0)
    R_canon = build_up_basis(world_up)

    gt_full = np.load(gt_path).astype(np.float64, copy=False)
    vis_mask = filter_frustum_visible_gt(
        gt_full, poses, fx, fy, cx, cy, img_w, img_h, max_depth=max_depth
    )
    gt_vis = gt_full[vis_mask]
    if len(gt_vis) == 0:
        print("WARNING: No laser GT points fell inside camera frustums!")
        gt_vis = gt_full

    # Uniformly sample reconstructed mesh surface (~5 mm spacing, capped at 500k) to avoid
    # discretization bias on large triangles when computing distances to laser GT.
    n_samples = int(min(500_000, max(len(verts), area_m2 / (0.005 ** 2))))
    rng = np.random.default_rng(0)
    np.random.seed(0)
    sampled_pts, _ = trimesh.sample.sample_surface(mesh, n_samples)
    surf_pts = np.vstack([verts, sampled_pts])

    # Accuracy: Mesh surface -> full 5 mm laser GT (avoids penalizing frustum-border faces)
    tree_gt = cKDTree(gt_full)
    d_mesh_to_gt_mm, _ = tree_gt.query(surf_pts, k=1, workers=-1)
    d_mesh_to_gt_mm *= 1000.0
    d_vert_to_gt_mm, _ = tree_gt.query(verts, k=1, workers=-1)
    d_vert_to_gt_mm *= 1000.0

    # Completeness: frustum-visible 5 mm laser GT -> Mesh surface
    tree_mesh = cKDTree(surf_pts)
    d_gt_to_mesh_mm, _ = tree_mesh.query(gt_vis, k=1, workers=-1)
    d_gt_to_mesh_mm *= 1000.0

    thresholds = (10.0, 20.0, 50.0)
    metrics_tau = {}
    for tau in thresholds:
        t_int = int(tau)
        acc = float(np.mean(d_mesh_to_gt_mm < tau))
        comp = float(np.mean(d_gt_to_mesh_mm < tau))
        f1 = (2.0 * acc * comp / (acc + comp)) if (acc + comp) > 0 else 0.0
        metrics_tau[f"acc_{t_int}mm_pct"] = round(acc * 100.0, 1)
        metrics_tau[f"comp_{t_int}mm_pct"] = round(comp * 100.0, 1)
        metrics_tau[f"fscore_{t_int}mm_pct"] = round(f1 * 100.0, 1)

    print(
        f"Mesh stats: verts={len(verts):,}, tris={len(faces):,}, "
        f"raw_verts={len(raw_v):,}, raw_tris={len(raw_f):,}, area={area_m2:.2f} m^2"
    )
    print(
        f"Laser GT: total={len(gt_full):,} pts, frustum-visible (<={max_depth:.1f}m)={len(gt_vis):,} pts"
    )
    print(
        f"Accuracy (Mesh -> GT): median={np.median(d_mesh_to_gt_mm):.1f} mm, "
        f"mean={np.mean(d_mesh_to_gt_mm):.1f} mm, P90={np.percentile(d_mesh_to_gt_mm, 90):.1f} mm"
    )
    print(
        f"Completeness (GT -> Mesh): median={np.median(d_gt_to_mesh_mm):.1f} mm, "
        f"mean={np.mean(d_gt_to_mesh_mm):.1f} mm, P90={np.percentile(d_gt_to_mesh_mm, 90):.1f} mm"
    )
    print(
        f"Multi-threshold: "
        f"@10mm (A={metrics_tau['acc_10mm_pct']}%, C={metrics_tau['comp_10mm_pct']}%, F={metrics_tau['fscore_10mm_pct']}%) | "
        f"@20mm (A={metrics_tau['acc_20mm_pct']}%, C={metrics_tau['comp_20mm_pct']}%, F={metrics_tau['fscore_20mm_pct']}%) | "
        f"@50mm (A={metrics_tau['acc_50mm_pct']}%, C={metrics_tau['comp_50mm_pct']}%, F={metrics_tau['fscore_50mm_pct']}%)"
    )

    summary = {
        "label": label,
        "keyframes_accepted": n_kf,
        "keyframes_aligned": len(valid_rows),
        "scale_cv_pct": round(scale_cv * 100.0, 2),
        "depth_med_mae_mm": round(float(np.median(maes)), 2) if len(maes) else None,
        "depth_med_abs_mm": round(float(np.median(meds)), 2) if len(meds) else None,
        "depth_valid_cov_pct": round(float(np.mean(covs) * 100.0), 2) if len(covs) else 0.0,
        "consist_rej_med_pct": round(float(np.median(cons_rejs)), 2),
        "verts": int(len(verts)),
        "tris": int(len(faces)),
        "area_m2": round(area_m2, 3),
        "gt_total_pts": int(len(gt_full)),
        "gt_visible_pts": int(len(gt_vis)),
        "max_depth_m": float(max_depth),
        "mesh_to_gt_med_mm": round(float(np.median(d_mesh_to_gt_mm)), 2),
        "mesh_to_gt_mean_mm": round(float(np.mean(d_mesh_to_gt_mm)), 2),
        "mesh_to_gt_p90_mm": round(float(np.percentile(d_mesh_to_gt_mm, 90)), 2),
        "gt_to_mesh_med_mm": round(float(np.median(d_gt_to_mesh_mm)), 2),
        "gt_to_mesh_mean_mm": round(float(np.mean(d_gt_to_mesh_mm)), 2),
        "gt_to_mesh_p90_mm": round(float(np.percentile(d_gt_to_mesh_mm, 90)), 2),
        **metrics_tau,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 1. mesh_views.png (4 RGB views oriented by world_up)
    center = np.median(verts, axis=0)
    views = [
        ("top", "Top-Down RGB"),
        ("oblique_front", "Oblique Front (RGB)"),
        ("oblique_side", "Oblique Side (RGB)"),
        ("oblique_back", "Oblique Back (RGB)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for ax, (vm, title) in zip(axes.ravel(), views):
        img = render_mesh_solid(
            verts, colors, faces, R_canon, vm, (900, 700), shade=(vm != "top"), center=center
        )
        ax.imshow(img)
        if vm == "top":
            ax.set_title(f"{label}: {title} ({len(verts):,}v, {len(faces):,}t, {area_m2:.1f} m²)")
        elif vm == "oblique_front":
            ax.set_title(
                f"{label}: F@20={metrics_tau['fscore_20mm_pct']}% | "
                f"Acc med={summary['mesh_to_gt_med_mm']}mm | Comp med={summary['gt_to_mesh_med_mm']}mm"
            )
        else:
            ax.set_title(f"{label}: {title}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(run_dir / "mesh_views.png", dpi=130)
    plt.close()

    # 2. gt_error_views.png (Accuracy mesh heatmap + Completeness GT heatmap + histogram)
    cmap_err = plt.get_cmap("turbo")
    err_cap_mm = 50.0
    acc_cols = cmap_err(np.clip(d_vert_to_gt_mm / err_cap_mm, 0.0, 1.0))[:, :3]

    fig = plt.figure(figsize=(18.5, 10), facecolor="#121417")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.0], hspace=0.24, wspace=0.24)

    for col_idx, vm in enumerate(("top", "oblique_front")):
        # Row 0: Accuracy error on reconstructed mesh
        ax_m = fig.add_subplot(gs[0, col_idx])
        img_err = render_mesh_solid(
            verts, acc_cols, faces, R_canon, vm, (800, 620), shade=True, center=center
        )
        ax_m.imshow(img_err)
        ax_m.set_title(
            f"Accuracy (Mesh -> GT) [{vm}] | med={summary['mesh_to_gt_med_mm']:.1f} mm, A@20={metrics_tau['acc_20mm_pct']}%",
            color="#e6edf3",
            fontsize=10,
        )
        ax_m.axis("off")

        # Row 1: Completeness error on subsampled visible laser GT
        ax_g = fig.add_subplot(gs[1, col_idx])
        ax_g.set_facecolor("#181b20")
        max_plot = 150_000
        if len(gt_vis) > max_plot:
            sel = rng.choice(len(gt_vis), size=max_plot, replace=False)
            gt_plot = gt_vis[sel]
            err_plot = d_gt_to_mesh_mm[sel]
        else:
            gt_plot = gt_vis
            err_plot = d_gt_to_mesh_mm
        gt_canon = (gt_plot - center) @ R_canon.T
        gx, gy, gz = project_view_points(gt_canon, vm)
        order = np.argsort(gz)
        ax_g.scatter(
            gx[order],
            gy[order],
            c=np.clip(err_plot[order], 0.0, err_cap_mm),
            cmap="turbo",
            vmin=0.0,
            vmax=err_cap_mm,
            s=0.4,
            alpha=0.85,
            edgecolors="none",
            rasterized=True,
        )
        ax_g.set_aspect("equal", adjustable="datalim")
        ax_g.set_title(
            f"Comp (GT -> Mesh) [{vm}] | med={summary['gt_to_mesh_med_mm']:.1f} mm, C@20={metrics_tau['comp_20mm_pct']}%",
            color="#e6edf3",
            fontsize=9.5,
        )
        ax_g.tick_params(colors="#8b949e", labelsize=7)
        for sp in ax_g.spines.values():
            sp.set_edgecolor("#30363d")

    # Shared colorbar + histogram panel in column 2
    ax_h = fig.add_subplot(gs[:, 2])
    ax_h.set_facecolor("#181b20")
    bins = np.linspace(0.0, 120.0, 80)
    ax_h.hist(
        np.clip(d_mesh_to_gt_mm, 0, 120),
        bins=bins,
        density=True,
        alpha=0.60,
        color="#58a6ff",
        label=f"Accuracy (med={summary['mesh_to_gt_med_mm']:.1f} mm)",
    )
    ax_h.hist(
        np.clip(d_gt_to_mesh_mm, 0, 120),
        bins=bins,
        density=True,
        alpha=0.55,
        color="#f78166",
        label=f"Completeness (med={summary['gt_to_mesh_med_mm']:.1f} mm)",
    )
    for tau, col in ((10, "#3fb950"), (20, "#d29922"), (50, "#f85149")):
        ax_h.axvline(tau, color=col, linestyle="--", linewidth=1.3, label=f"{tau} mm threshold")
    ax_h.set_title(f"{label}: Error Distribution (clipped at 120 mm)", color="#e6edf3", fontsize=11)
    ax_h.set_xlabel("Distance (mm)", color="#e6edf3")
    ax_h.set_ylabel("Density", color="#e6edf3")
    ax_h.tick_params(colors="#c9d1d9")
    for sp in ax_h.spines.values():
        sp.set_edgecolor("#30363d")
    ax_h.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=9)

    sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(vmin=0.0, vmax=err_cap_mm))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.15, 0.03, 0.48, 0.02])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Laser-GT Distance Error (mm, clamped to 50 mm)", color="#e6edf3", fontsize=9)
    cbar.ax.tick_params(colors="#c9d1d9", labelsize=8)

    fig.suptitle(
        f"ETH3D Laser-GT Error Analysis: {label} (F@10={metrics_tau['fscore_10mm_pct']}% | "
        f"F@20={metrics_tau['fscore_20mm_pct']}% | F@50={metrics_tau['fscore_50mm_pct']}%)",
        color="white",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    plt.savefig(run_dir / "gt_error_views.png", dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    # 3. metrics_timeline.png
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot([int(r["kf_idx"]) for r in valid_rows], scales, "b.-")
    axes[0].set_title(f"{label}: Scale Factor s per Keyframe")
    axes[0].set_xlabel("Keyframe")
    axes[0].set_ylabel("s")

    axes[1].plot([int(r["kf_idx"]) for r in valid_rows if float(r["eval_cov"]) > 0], maes, "r.-", label="MAE (mm)")
    axes[1].plot([int(r["kf_idx"]) for r in valid_rows if float(r["eval_cov"]) > 0], meds, "g.-", label="MedAE (mm)")
    axes[1].set_title(f"{label}: Held-Out Depth Error vs Sparse SfM (mm)")
    axes[1].set_xlabel("Keyframe")
    axes[1].set_ylabel("Error (mm)")
    axes[1].legend()

    axes[2].plot([int(r["kf_idx"]) for r in valid_rows], [float(r["consist_rej_pct"]) for r in valid_rows], "m.-")
    axes[2].set_title(f"{label}: Multi-View Consistency Rejection (%)")
    axes[2].set_xlabel("Keyframe")
    axes[2].set_ylabel("Rejected (%)")
    plt.tight_layout()
    plt.savefig(run_dir / "metrics_timeline.png", dpi=110)
    plt.close()

    print(f"Saved ETH3D evaluation outputs in {run_dir}/")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PocketScan run against ETH3D laser-scan GT.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--label", default="ETH3D Run")
    parser.add_argument("--max-depth", type=float, default=6.0)
    args = parser.parse_args()
    res = evaluate_run(args.run_dir, args.data_dir, args.label, args.max_depth)
    return 0 if res is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())

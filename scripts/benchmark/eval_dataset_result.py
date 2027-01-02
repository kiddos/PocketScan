import argparse
import csv
import json
import re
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
    with open(obj_path, "r") as f:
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


def render_mesh_solid(verts, colors, faces, view_mode, img_size=(900, 700), shade=True):
    w, h = img_size
    if len(verts) == 0 or len(faces) == 0:
        return np.full((h, w, 3), 24, dtype=np.uint8)

    center = np.median(verts, axis=0)
    p = verts - center

    if view_mode == "top":
        x2d, y2d, zbuf = p[:, 0], -p[:, 2], p[:, 1]
    elif view_mode == "oblique_front":
        az, el = np.radians(32.0), np.radians(34.0)
        Rz = np.array([[np.cos(az), 0, np.sin(az)], [0, 1, 0], [-np.sin(az), 0, np.cos(az)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
        pr = (Rx @ (Rz @ p.T)).T
        x2d, y2d, zbuf = pr[:, 0], pr[:, 1], pr[:, 2]
    elif view_mode == "oblique_back":
        az, el = np.radians(205.0), np.radians(34.0)
        Rz = np.array([[np.cos(az), 0, np.sin(az)], [0, 1, 0], [-np.sin(az), 0, np.cos(az)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
        pr = (Rx @ (Rz @ p.T)).T
        x2d, y2d, zbuf = pr[:, 0], pr[:, 1], pr[:, 2]
    else:
        x2d, y2d, zbuf = p[:, 0], p[:, 1], p[:, 2]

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
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = fn / np.maximum(fn_len, 1e-12)
        light = np.array([0.35, 0.85, 0.38])
        light /= np.linalg.norm(light)
        ndotl = np.abs(fn @ light)
        f_col = np.clip(f_col * (0.45 + 0.55 * ndotl[:, None]), 0.0, 1.0)

    order = np.argsort(f_z)
    img = np.full((h, w, 3), 24, dtype=np.uint8)
    pts2d = np.stack([u, v], axis=1)
    f_pts = pts2d[faces[order]]
    f_col_u8 = np.clip(np.round(f_col[order] * 255.0), 0, 255).astype(np.uint8)
    for tri, col in zip(f_pts, f_col_u8):
        cv2.fillConvexPoly(img, tri, (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_4)
    return img


def compute_zbuffer_depth_error(verts, faces, data_dir: Path, roi_bounds=None, max_views: int = 25, max_dim: int = 480):
    poses_path = data_dir / "poses.txt"
    calib_path = data_dir / "calibration.txt"
    sparse_dir = data_dir / "sparse_points"
    if len(verts) == 0 or len(faces) == 0 or not poses_path.exists() or not calib_path.exists() or not sparse_dir.exists():
        return None

    fx, fy, cx, cy = map(float, calib_path.read_text().split()[:4])
    poses = []
    for line in poses_path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 20:
            continue
        img_rel = parts[2]
        T_wc = np.array([float(x) for x in parts[4:20]], dtype=np.float64).reshape(4, 4)
        poses.append((img_rel, T_wc))
    if not poses:
        return None

    first_img = data_dir / poses[0][0]
    if not first_img.exists():
        return None
    full_w, full_h = Image.open(first_img).size
    scale = float(max_dim) / float(max(full_w, full_h))
    rw = max(16, int(round(full_w * scale)))
    rh = max(16, int(round(full_h * scale)))
    rfx, rfy = fx * (rw / full_w), fy * (rh / full_h)
    rcx, rcy = cx * (rw / full_w), cy * (rh / full_h)

    if len(poses) > max_views:
        view_indices = np.linspace(0, len(poses) - 1, max_views, dtype=int)
        sampled_poses = [poses[i] for i in view_indices]
    else:
        sampled_poses = poses

    all_abs_err_mm = []
    all_fsv_flags = []
    total_visible = 0
    total_hits = 0

    for img_rel, T_wc in sampled_poses:
        pts_path = sparse_dir / f"{Path(img_rel).stem}.txt"
        if not pts_path.exists():
            continue
        pts = np.loadtxt(pts_path)
        if pts.size == 0:
            continue
        pts = pts.reshape(-1, 4)[:, :3]
        if roi_bounds is not None:
            x0, y0, z0, x1, y1, z1 = roi_bounds
            rm = (
                (pts[:, 0] >= x0) & (pts[:, 0] <= x1) &
                (pts[:, 1] >= y0) & (pts[:, 1] <= y1) &
                (pts[:, 2] >= z0) & (pts[:, 2] <= z1)
            )
            pts = pts[rm]
        if len(pts) == 0:
            continue

        R_cw = T_wc[:3, :3].T
        t_cw = -R_cw @ T_wc[:3, 3]

        pc_sfm = (R_cw @ pts.T).T + t_cw
        z_sfm = pc_sfm[:, 2]
        valid_sfm = z_sfm > 0.15
        if not np.any(valid_sfm):
            continue
        pc_sfm = pc_sfm[valid_sfm]
        z_sfm = z_sfm[valid_sfm]
        u_sfm = rfx * (pc_sfm[:, 0] / z_sfm) + rcx
        v_sfm = rfy * (pc_sfm[:, 1] / z_sfm) + rcy
        in_img = (u_sfm >= 0.0) & (u_sfm < rw - 1.0) & (v_sfm >= 0.0) & (v_sfm < rh - 1.0)
        if not np.any(in_img):
            continue
        pc_sfm = pc_sfm[in_img]
        z_sfm = z_sfm[in_img]
        u_px = np.round(u_sfm[in_img]).astype(np.int32)
        v_px = np.round(v_sfm[in_img]).astype(np.int32)
        total_visible += len(z_sfm)

        # Transform mesh vertices to camera frame and rasterize triangle IDs back-to-front
        vc = (R_cw @ verts.T).T + t_cw
        vz = vc[:, 2]
        f_z_all = vz[faces]
        front_mask = np.all(f_z_all > 0.05, axis=1)
        if not np.any(front_mask):
            continue
        vis_faces = faces[front_mask]
        vis_fz = f_z_all[front_mask]

        inv_vz = 1.0 / np.maximum(vz, 1e-6)
        u_all = rfx * (vc[:, 0] * inv_vz) + rcx
        v_all = rfy * (vc[:, 1] * inv_vz) + rcy
        fu = u_all[vis_faces]
        fv = v_all[vis_faces]
        in_frustum = (
            (fu.max(axis=1) >= 0.0) & (fu.min(axis=1) < rw) &
            (fv.max(axis=1) >= 0.0) & (fv.min(axis=1) < rh)
        )
        if not np.any(in_frustum):
            continue
        vis_faces = vis_faces[in_frustum]
        vis_fz = vis_fz[in_frustum]
        fu = fu[in_frustum]
        fv = fv[in_frustum]

        z_mean = vis_fz.mean(axis=1)
        order = np.argsort(-z_mean)  # back-to-front (largest z drawn first)
        pts2d = np.stack([np.round(fu[order]).astype(np.int32), np.round(fv[order]).astype(np.int32)], axis=2)

        id_buf = np.full((rh, rw), -1, dtype=np.int32)
        for draw_idx, tri in enumerate(pts2d):
            cv2.fillConvexPoly(id_buf, tri, int(draw_idx), lineType=cv2.LINE_4)

        hit_draw_ids = id_buf[v_px, u_px]
        hit_mask = hit_draw_ids >= 0
        if not np.any(hit_mask):
            continue
        total_hits += int(hit_mask.sum())

        hit_vis_ids = order[hit_draw_ids[hit_mask]]
        hit_tris = vis_faces[hit_vis_ids]
        v0 = vc[hit_tris[:, 0]]
        v1 = vc[hit_tris[:, 1]]
        v2 = vc[hit_tris[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        rays = pc_sfm[hit_mask] / z_sfm[hit_mask, None]
        denom = np.einsum("ij,ij->i", rays, n)
        numer = np.einsum("ij,ij->i", v0, n)
        z_centroid = z_mean[hit_vis_ids]
        with np.errstate(divide="ignore", invalid="ignore"):
            z_plane = numer / denom
        good_plane = (np.abs(denom) > 1e-9) & np.isfinite(z_plane) & (z_plane > 0.05) & (z_plane < 20.0)
        z_mesh = np.where(good_plane, z_plane, z_centroid)

        diff_m = z_mesh - z_sfm[hit_mask]
        all_abs_err_mm.append(np.abs(diff_m) * 1000.0)
        all_fsv_flags.append(diff_m < -0.05)

    if total_visible == 0 or total_hits == 0:
        return {
            "n_views": len(sampled_poses),
            "n_pts": total_visible,
            "zbuf_med_err_mm": None,
            "zbuf_mae_mm": None,
            "zbuf_p90_err_mm": None,
            "zbuf_cov_pct": 0.0,
            "zbuf_fsv_50mm_pct": 0.0,
        }

    errs = np.concatenate(all_abs_err_mm)
    fsv = np.concatenate(all_fsv_flags)
    return {
        "n_views": len(sampled_poses),
        "n_pts": total_visible,
        "zbuf_med_err_mm": round(float(np.median(errs)), 2),
        "zbuf_mae_mm": round(float(np.mean(errs)), 2),
        "zbuf_p90_err_mm": round(float(np.percentile(errs, 90)), 2),
        "zbuf_cov_pct": round(float(100.0 * total_hits / total_visible), 1),
        "zbuf_fsv_50mm_pct": round(float(100.0 * np.mean(fsv)), 1),
    }


def evaluate_run(run_dir: Path, data_dir: Path, label: str):
    csv_path = run_dir / "keyframe_metrics.csv"
    obj_path = run_dir / "model.obj"
    raw_obj_path = run_dir / "raw_mesh.obj"
    sfm_pts_path = data_dir / "sfm_points_metric.npy"

    rows = []
    with open(csv_path, "r") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    n_kf = len(rows)
    valid_rows = [r for r in rows if int(r["align_valid"]) == 1]
    scales = np.array([float(r["scale"]) for r in valid_rows]) if valid_rows else np.array([])
    shifts = np.array([float(r["shift"]) for r in valid_rows]) if valid_rows else np.array([])
    maes = np.array([float(r["eval_mae_mm"]) for r in valid_rows if float(r["eval_cov"]) > 0])
    rmses = np.array([float(r["eval_rmse_mm"]) for r in valid_rows if float(r["eval_cov"]) > 0])
    meds = np.array([float(r["eval_med_mm"]) for r in valid_rows if float(r["eval_cov"]) > 0])
    covs = np.array([float(r["eval_cov"]) for r in valid_rows])
    cons_rejs = np.array([float(r["consist_rej_pct"]) for r in valid_rows[1:]]) if len(valid_rows) > 1 else np.array([0.0])
    roi_accs = np.array([int(r["roi_accepted"]) for r in valid_rows])

    scale_cv = float(np.std(scales) / max(1e-9, np.median(scales))) if len(scales) > 0 else 0.0
    print(f"\n================ EVALUATION: {label} ({run_dir}) ================")
    print(f"Keyframes: {n_kf} accepted by tracker, {len(valid_rows)}/{n_kf} aligned valid")
    if len(scales) > 0:
        print(f"Scale s: median={np.median(scales):.6f}, min={scales.min():.6f}, max={scales.max():.6f}, CV={scale_cv*100:.1f}%")
        print(f"Shift t: median={np.median(shifts):.4f}, min={shifts.min():.4f}, max={shifts.max():.4f}")
    if len(maes) > 0:
        print(
            f"Held-out Depth Error vs SfM 3D pts: median MAE={np.median(maes):.1f} mm, mean MAE={np.mean(maes):.1f} mm, "
            f"median RMSE={np.median(rmses):.1f} mm, med_abs={np.median(meds):.1f} mm, valid_cov={np.mean(covs)*100:.1f}%"
        )
    print(f"Multi-view consistency rejection (kf>=1): median={np.median(cons_rejs):.1f}%, mean={np.mean(cons_rejs):.1f}%, max={np.max(cons_rejs):.1f}%")
    print(f"ROI accepted pixels/kf: median={int(np.median(roi_accs)) if len(roi_accs) else 0}")

    if not obj_path.exists():
        print("WARNING: model.obj does not exist!")
        return

    verts, colors, faces = load_obj_with_colors(obj_path)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    area_m2 = float(mesh.area)
    raw_v, _, raw_f = load_obj_with_colors(raw_obj_path) if raw_obj_path.exists() else (verts, colors, faces)

    if sfm_pts_path.exists():
        sfm_pts = np.load(sfm_pts_path)
    else:
        pts_chunks = []
        for sp_file in sorted((data_dir / "sparse_points").glob("*.txt")):
            arr = np.loadtxt(sp_file, dtype=np.float32)
            if arr.size == 0:
                continue
            arr = arr.reshape(-1, 4)
            arr = arr[arr[:, 3] > 0.0, :3]
            if arr.shape[0] > 0:
                pts_chunks.append(arr)
        if not pts_chunks:
            print(f"WARNING: neither {sfm_pts_path} nor sparse_points/*.txt found!")
            return
        sfm_pts = np.unique(np.round(np.vstack(pts_chunks), decimals=4), axis=0)
        print(f"Note: {sfm_pts_path.name} missing; using {len(sfm_pts)} deduplicated ARCore sparse_points as reference.")
    sfm_roi = sfm_pts

    if len(faces) > 0:
        tri_centers = verts[faces].mean(axis=1)
        surf_pts = np.vstack([verts, tri_centers])
    else:
        surf_pts = verts

    tree_mesh = cKDTree(surf_pts)
    d_sfm_mm, _ = tree_mesh.query(sfm_roi, k=1)
    d_sfm_mm *= 1000.0

    tree_sfm = cKDTree(sfm_roi)
    d_mesh_mm, _ = tree_sfm.query(verts, k=1)
    d_mesh_mm *= 1000.0

    rec_15 = float(np.mean(d_sfm_mm < 15.0))
    rec_30 = float(np.mean(d_sfm_mm < 30.0))
    rec_50 = float(np.mean(d_sfm_mm < 50.0))
    prec_30 = float(np.mean(d_mesh_mm < 30.0))
    prec_50 = float(np.mean(d_mesh_mm < 50.0))
    f1_30 = (2 * rec_30 * prec_30 / (rec_30 + prec_30)) if (rec_30 + prec_30) > 0 else 0.0
    f1_50 = (2 * rec_50 * prec_50 / (rec_50 + prec_50)) if (rec_50 + prec_50) > 0 else 0.0

    cell_size = 0.04
    cx = np.floor(verts[:, 0] / cell_size).astype(np.int32)
    cz = np.floor(verts[:, 2] / cell_size).astype(np.int32)
    cell_dict = {}
    for i in range(len(verts)):
        cell_dict.setdefault((int(cx[i]), int(cz[i])), []).append(verts[i, 1])
    cell_spans_mm = []
    double_wall_cells = 0
    for ys in cell_dict.values():
        if len(ys) >= 12:
            arr = np.array(ys)
            span_mm = float((np.percentile(arr, 95) - np.percentile(arr, 5)) * 1000.0)
            cell_spans_mm.append(span_mm)
            if span_mm > 35.0:
                double_wall_cells += 1

    print(f"Mesh stats: verts={len(verts)}, tris={len(faces)}, raw_verts={len(raw_v)}, raw_tris={len(raw_f)}, area={area_m2:.3f} m^2")
    print(f"Mesh bbox: X=[{verts[:,0].min():.3f}, {verts[:,0].max():.3f}], Y=[{verts[:,1].min():.3f}, {verts[:,1].max():.3f}], Z=[{verts[:,2].min():.3f}, {verts[:,2].max():.3f}]")
    print(
        f"Completeness (SfM -> Mesh, {len(sfm_roi)} pts): median={np.median(d_sfm_mm):.1f} mm, mean={np.mean(d_sfm_mm):.1f} mm, "
        f"P90={np.percentile(d_sfm_mm, 90):.1f} mm, <15mm={rec_15*100:.1f}%, <30mm={rec_30*100:.1f}%, <50mm={rec_50*100:.1f}%"
    )
    print(
        f"Precision (Mesh -> SfM): median={np.median(d_mesh_mm):.1f} mm, mean={np.mean(d_mesh_mm):.1f} mm, "
        f"P90={np.percentile(d_mesh_mm, 90):.1f} mm, <30mm={prec_30*100:.1f}%, <50mm={prec_50*100:.1f}%"
    )
    print(f"F-Score: @30mm={f1_30*100:.1f}%, @50mm={f1_50*100:.1f}%")
    if cell_spans_mm:
        dw_pct = 100.0 * double_wall_cells / len(cell_spans_mm)
        print(
            f"Local vertical spread (4cm cells, n={len(cell_spans_mm)}): median_P95-P5={np.median(cell_spans_mm):.1f} mm, "
            f"cells>35mm={double_wall_cells}/{len(cell_spans_mm)} ({dw_pct:.1f}%)"
        )
    else:
        dw_pct = 0.0

    zbuf = compute_zbuffer_depth_error(verts, faces, data_dir)
    if zbuf is not None and zbuf["zbuf_med_err_mm"] is not None:
        print(
            f"Z-Buffer Depth Error ({zbuf['n_views']} views, {zbuf['n_pts']} pts): "
            f"median={zbuf['zbuf_med_err_mm']:.1f} mm, mean={zbuf['zbuf_mae_mm']:.1f} mm, "
            f"P90={zbuf['zbuf_p90_err_mm']:.1f} mm, cov={zbuf['zbuf_cov_pct']:.1f}%, "
            f"FSV(>50mm in front)={zbuf['zbuf_fsv_50mm_pct']:.1f}%"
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
        "roi_accepted_med_px": int(np.median(roi_accs)) if len(roi_accs) else 0,
        "verts": int(len(verts)),
        "tris": int(len(faces)),
        "area_m2": round(area_m2, 3),
        "sfm_to_mesh_med_mm": round(float(np.median(d_sfm_mm)), 2),
        "sfm_to_mesh_p90_mm": round(float(np.percentile(d_sfm_mm, 90)), 2),
        "recall_15mm_pct": round(rec_15 * 100.0, 1),
        "recall_30mm_pct": round(rec_30 * 100.0, 1),
        "recall_50mm_pct": round(rec_50 * 100.0, 1),
        "mesh_to_sfm_med_mm": round(float(np.median(d_mesh_mm)), 2),
        "prec_30mm_pct": round(prec_30 * 100.0, 1),
        "prec_50mm_pct": round(prec_50 * 100.0, 1),
        "fscore_30mm_pct": round(f1_30 * 100.0, 1),
        "fscore_50mm_pct": round(f1_50 * 100.0, 1),
        "local_p95_p5_med_mm": round(float(np.median(cell_spans_mm)), 2) if cell_spans_mm else 0.0,
        "double_wall_cells_pct": round(dw_pct, 1),
        "zbuf_med_err_mm": zbuf["zbuf_med_err_mm"] if zbuf else None,
        "zbuf_mae_mm": zbuf["zbuf_mae_mm"] if zbuf else None,
        "zbuf_p90_err_mm": zbuf["zbuf_p90_err_mm"] if zbuf else None,
        "zbuf_cov_pct": zbuf["zbuf_cov_pct"] if zbuf else None,
        "zbuf_fsv_50mm_pct": zbuf["zbuf_fsv_50mm_pct"] if zbuf else None,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # Render 2x2 multi-view panel
    cmap = plt.get_cmap("turbo")
    y_lo, y_hi = np.percentile(verts[:, 1], [2, 98])
    y_span = max(0.05, float(y_hi - y_lo))
    y_norm = np.clip((verts[:, 1] - y_lo) / y_span, 0.0, 1.0)
    h_colors = cmap(y_norm)[:, :3]

    img_top_rgb = render_mesh_solid(verts, colors, faces, "top", (900, 700), shade=False)
    img_top_h = render_mesh_solid(verts, h_colors, faces, "top", (900, 700), shade=True)
    img_obl1 = render_mesh_solid(verts, colors, faces, "oblique_front", (900, 700), shade=True)
    img_obl2 = render_mesh_solid(verts, colors, faces, "oblique_back", (900, 700), shade=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes[0, 0].imshow(img_top_rgb); axes[0, 0].set_title(f"{label}: Top-Down RGB ({len(verts)}v, {len(faces)}t, {area_m2:.2f} m²)")
    axes[0, 1].imshow(img_top_h);   axes[0, 1].set_title(f"{label}: Height Y [{y_lo:.2f}..{y_hi:.2f}m] (SfM med={np.median(d_sfm_mm):.1f}mm, F@30={f1_30*100:.1f}%)")
    axes[1, 0].imshow(img_obl1);    axes[1, 0].set_title(f"{label}: Oblique Front 3D (RGB)")
    axes[1, 1].imshow(img_obl2);    axes[1, 1].set_title(f"{label}: Oblique Back 3D (RGB)")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(run_dir / "mesh_views.png", dpi=130)
    plt.close()

    # Render debug depth frames grid
    rgb_files = sorted(run_dir.glob("debug_kf_*_rgb.png"))
    if rgb_files:
        n_dbg = len(rgb_files)
        fig, axes = plt.subplots(n_dbg, 3, figsize=(11, 3.6 * n_dbg))
        if n_dbg == 1:
            axes = axes[None, :]
        for r_idx, rgb_p in enumerate(rgb_files):
            m = re.search(r"debug_kf_(\d+)_rgb\.png", rgb_p.name)
            kf_str = m.group(1)
            with Image.open(rgb_p) as rgb_img:
                tw, th = rgb_img.size
                rgb_arr = np.asarray(rgb_img)
            disp_p = run_dir / f"debug_kf_{kf_str}_disp_{tw}x{th}.bin"
            depth_p = run_dir / f"debug_kf_{kf_str}_depth_{tw}x{th}.bin"
            disp = np.fromfile(disp_p, dtype=np.float32).reshape(th, tw)
            depth = np.fromfile(depth_p, dtype=np.float32).reshape(th, tw)

            axes[r_idx, 0].imshow(rgb_arr)
            axes[r_idx, 0].set_title(f"KF {int(kf_str)} RGB ({tw}x{th})")
            vmin, vmax = np.percentile(disp, [2, 98])
            axes[r_idx, 1].imshow(disp, cmap="turbo", vmin=vmin, vmax=vmax)
            axes[r_idx, 1].set_title(f"Raw Disparity [{disp.min():.2f}, {disp.max():.2f}]")

            valid_d = depth > 0.05
            d_vis = np.ma.masked_where(~valid_d, depth)
            cmap_d = plt.get_cmap("turbo_r").copy()
            cmap_d.set_bad("black")
            d_lo, d_hi = (np.percentile(depth[valid_d], [2, 98]) if np.any(valid_d) else (0.2, 2.0))
            axes[r_idx, 2].imshow(d_vis, cmap=cmap_d, vmin=float(d_lo), vmax=float(d_hi))
            axes[r_idx, 2].set_title(f"Aligned Depth [{d_lo:.2f}..{d_hi:.2f}m] (valid={valid_d.mean()*100:.0f}%)")
            for c_idx in range(3):
                axes[r_idx, c_idx].axis("off")
        plt.tight_layout()
        plt.savefig(run_dir / "keyframe_diagnostics.png", dpi=110)
        plt.close()
        for f in run_dir.glob("*.bin"):
            f.unlink(missing_ok=True)
        for f in run_dir.glob("debug_kf_*.png"):
            f.unlink(missing_ok=True)

    # Plot per-keyframe diagnostics timeline
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot([int(r["kf_idx"]) for r in valid_rows], scales, "b.-")
    axes[0].set_title(f"{label}: Scale Factor s per Keyframe")
    axes[0].set_xlabel("Keyframe"); axes[0].set_ylabel("s")

    axes[1].plot([int(r["kf_idx"]) for r in valid_rows if float(r["eval_cov"]) > 0], maes, "r.-", label="MAE (mm)")
    axes[1].plot([int(r["kf_idx"]) for r in valid_rows if float(r["eval_cov"]) > 0], meds, "g.-", label="MedAE (mm)")
    axes[1].set_title(f"{label}: Held-Out Depth Error vs SfM (mm)")
    axes[1].set_xlabel("Keyframe"); axes[1].set_ylabel("Error (mm)"); axes[1].legend()

    axes[2].plot([int(r["kf_idx"]) for r in valid_rows], [float(r["consist_rej_pct"]) for r in valid_rows], "m.-")
    axes[2].set_title(f"{label}: Multi-View Consistency Rejection (%)")
    axes[2].set_xlabel("Keyframe"); axes[2].set_ylabel("Rejected (%)")
    plt.tight_layout()
    plt.savefig(run_dir / "metrics_timeline.png", dpi=110)
    plt.close()
    print(f"Saved renders & plots in {run_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--label", default="Run")
    args = parser.parse_args()
    evaluate_run(Path(args.run_dir), Path(args.data_dir), args.label)

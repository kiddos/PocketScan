import math
import os
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

ROOT = Path("data/table_scene")
RGB_TXT = ROOT / "rgb.txt"
CALIB_TXT = ROOT / "calibration.txt"
SFM_DIR = Path("build-host/table_scene_sfm")
OUT_VIS = Path("test-result/table_scene/sfm")
OUT_VIS.mkdir(parents=True, exist_ok=True)


def main() -> int:
    assert RGB_TXT.exists(), f"Missing {RGB_TXT}"
    assert CALIB_TXT.exists(), f"Missing {CALIB_TXT}"

    fx, fy, cx, cy = [float(x) for x in CALIB_TXT.read_text().strip().split()[:4]]
    lines = [ln.strip().split() for ln in RGB_TXT.read_text().splitlines() if ln.strip()]
    timestamps_all = [float(parts[0]) for parts in lines]
    t0 = timestamps_all[0]
    timestamps_rel = [t - t0 for t in timestamps_all]
    rel_paths = [parts[1] for parts in lines]

    total_frames = len(rel_paths)
    sample_indices = list(range(0, total_frames, 5))
    if sample_indices[-1] != total_frames - 1:
        sample_indices.append(total_frames - 1)

    print(f"[1/5] Sampling {len(sample_indices)} / {total_frames} frames from {ROOT}...")

    sfm_img_dir = SFM_DIR / "images"
    db_path = SFM_DIR / "database.db"
    sparse_dir = SFM_DIR / "sparse"

    sharpness_by_idx = {}
    name_to_orig_idx = {}
    first_img = cv2.imread(str(ROOT / rel_paths[0]))
    assert first_img is not None
    FULL_H, FULL_W = first_img.shape[:2]

    for s_idx in sample_indices:
        img_path = ROOT / rel_paths[s_idx]
        bgr = cv2.imread(str(img_path))
        assert bgr is not None, f"Failed to read {img_path}"
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (FULL_W // 2, FULL_H // 2), interpolation=cv2.INTER_AREA)
        sharpness_by_idx[s_idx] = float(cv2.Laplacian(small, cv2.CV_64F).var())
        name = Path(rel_paths[s_idx]).name
        name_to_orig_idx[name] = s_idx

    sharp_vals = np.array([sharpness_by_idx[i] for i in sample_indices])
    print(
        f"Sampled {len(sample_indices)} frames (duration={timestamps_rel[-1]:.2f}s, {FULL_W}x{FULL_H}). "
        f"Sharpness @{FULL_W//2}x{FULL_H//2}: min={sharp_vals.min():.1f}, median={np.median(sharp_vals):.1f}, max={sharp_vals.max():.1f}"
    )

    if (sparse_dir / "0" / "images.bin").exists():
        print("[2/5] Reusing existing COLMAP reconstruction from build-host/table_scene_sfm/sparse/0 ...")
        rec = pycolmap.Reconstruction(str(sparse_dir / "0"))
    else:
        if SFM_DIR.exists():
            shutil.rmtree(SFM_DIR)
        sfm_img_dir.mkdir(parents=True, exist_ok=True)
        sparse_dir.mkdir(parents=True, exist_ok=True)

        print(f"[2/5] Staging {len(sample_indices)} images for COLMAP SfM...")
        for s_idx in sample_indices:
            src = ROOT / rel_paths[s_idx]
            dst = sfm_img_dir / Path(rel_paths[s_idx]).name
            shutil.copy2(src, dst)

        print("[3/5] Running COLMAP feature extraction (SIMPLE_PINHOLE, shared calibrated camera)...")
        ext_opts = pycolmap.FeatureExtractionOptions()
        ext_opts.num_threads = os.cpu_count() or 4
        ext_opts.sift.max_num_features = 6144

        reader_opts = pycolmap.ImageReaderOptions()
        reader_opts.camera_model = "SIMPLE_PINHOLE"
        reader_opts.camera_params = f"{0.5 * (fx + fy):.6f},{cx:.6f},{cy:.6f}"

        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(sfm_img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader_opts,
            extraction_options=ext_opts,
            device=pycolmap.Device.cpu,
        )

        print("[3/5] Running COLMAP exhaustive matching...")
        match_opts = pycolmap.FeatureMatchingOptions()
        match_opts.num_threads = os.cpu_count() or 4
        pycolmap.match_exhaustive(
            database_path=str(db_path),
            matching_options=match_opts,
            device=pycolmap.Device.cpu,
        )

        print("[3/5] Running COLMAP incremental mapping + BA...")
        pipe_opts = pycolmap.IncrementalPipelineOptions()
        pipe_opts.num_threads = os.cpu_count() or 4
        pipe_opts.ba_refine_focal_length = False
        pipe_opts.ba_refine_principal_point = False
        pipe_opts.ba_refine_extra_params = False

        reconstructions = pycolmap.incremental_mapping(
            database_path=str(db_path),
            image_path=str(sfm_img_dir),
            output_path=str(sparse_dir),
            options=pipe_opts,
        )
        assert len(reconstructions) > 0, "COLMAP failed to reconstruct any model!"
        best_id = max(reconstructions.keys(), key=lambda k: len(reconstructions[k].images))
        rec = reconstructions[best_id]
        if best_id != 0:
            shutil.rmtree(sparse_dir / "0", ignore_errors=True)
            shutil.copytree(sparse_dir / str(best_id), sparse_dir / "0", dirs_exist_ok=True)

    print(
        f"COLMAP model: {len(rec.images)}/{len(sample_indices)} registered images, "
        f"{len(rec.points3D)} 3D points"
    )
    assert len(rec.images) >= 100, (
        f"Too few registered images: {len(rec.images)}/{len(sample_indices)}"
    )

    print("[4/5] Computing gravity-aligned world frame & physical metric scale...")
    img_by_name = {img.name: img for img in rec.images.values()}
    sorted_names = sorted(img_by_name.keys(), key=lambda n: name_to_orig_idx[n])

    cam_centers_raw = []
    cam_ups_raw = []
    for name in sorted_names:
        pose = img_by_name[name].cam_from_world()
        R_cw = pose.rotation.matrix()
        t_cw = pose.translation
        c_w = -R_cw.T @ t_cw
        cam_centers_raw.append(c_w)
        cam_ups_raw.append(-R_cw[1, :])  # CV -Y is camera up
    cam_centers_raw = np.array(cam_centers_raw, dtype=np.float64)
    cam_ups_raw = np.array(cam_ups_raw, dtype=np.float64)

    up_init = cam_ups_raw.mean(axis=0)
    up_init /= np.linalg.norm(up_init)

    pts3d_reliable = np.array(
        [p.xyz for p in rec.points3D.values() if p.error < 2.0 and len(p.track.elements) >= 3],
        dtype=np.float64,
    )
    assert len(pts3d_reliable) >= 500, f"Too few reliable 3D points: {len(pts3d_reliable)}"

    cam_mean = cam_centers_raw.mean(axis=0)
    pts_h_init = (pts3d_reliable - cam_mean) @ up_init
    lower_pts = pts3d_reliable[pts_h_init < -0.05 * np.ptp(pts_h_init)]
    if len(lower_pts) < 200:
        lower_pts = pts3d_reliable

    scene_scale_raw = float(np.median(np.linalg.norm(pts3d_reliable - np.median(pts3d_reliable, axis=0), axis=1)))
    thresh = 0.015 * scene_scale_raw

    rng = np.random.default_rng(42)
    best_inliers = None
    for _ in range(2000):
        i3 = rng.choice(len(lower_pts), 3, replace=False)
        p0, p1, p2 = lower_pts[i3]
        n = np.cross(p1 - p0, p2 - p0)
        norm_n = np.linalg.norm(n)
        if norm_n < 1e-9:
            continue
        n /= norm_n
        if abs(np.dot(n, up_init)) < 0.70:
            continue
        d = -np.dot(n, p0)
        inliers = np.abs(lower_pts @ n + d) < thresh
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers

    assert best_inliers is not None and best_inliers.sum() >= 50, "Gravity-constrained RANSAC failed"
    inlier_pts = lower_pts[best_inliers]
    _, _, vh_plane = np.linalg.svd(inlier_pts - inlier_pts.mean(axis=0))
    y_axis = vh_plane[-1]
    y_axis /= np.linalg.norm(y_axis)
    if np.dot(y_axis, up_init) < 0:
        y_axis = -y_axis

    R_cw0 = img_by_name[sorted_names[0]].cam_from_world().rotation.matrix()
    cam0_right = R_cw0[0, :]
    x_axis = cam0_right - np.dot(cam0_right, y_axis) * y_axis
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    R_align = np.vstack([x_axis, y_axis, z_axis])
    assert np.linalg.det(R_align) > 0.99

    pts_rot = pts3d_reliable @ R_align.T
    cams_rot = cam_centers_raw @ R_align.T
    inliers_rot = inlier_pts @ R_align.T

    y_desk_raw = float(np.median(inliers_rot[:, 1]))
    cam_med_y = float(np.median(cams_rot[:, 1]))
    cam_height_raw = cam_med_y - y_desk_raw
    assert cam_height_raw > 1e-4, f"Invalid camera height above table: {cam_height_raw}"

    # Calibrate metric_scale so median camera height above tabletop plane = 0.45 m
    metric_scale = 0.45 / cam_height_raw

    pts_check = pts_rot * metric_scale
    pts_check[:, 1] -= y_desk_raw * metric_scale
    print(
        f"Metric scale (cam_h=0.45m): {metric_scale:.4f}, "
        f"X P5..P95=[{np.percentile(pts_check[:,0], 5):.2f}, {np.percentile(pts_check[:,0], 95):.2f}]m, "
        f"Y P5..P95=[{np.percentile(pts_check[:,1], 5):.2f}, {np.percentile(pts_check[:,1], 95):.2f}]m, "
        f"Z P5..P95=[{np.percentile(pts_check[:,2], 5):.2f}, {np.percentile(pts_check[:,2], 95):.2f}]m"
    )

    desk_region = pts_check[(pts_check[:, 1] >= -0.05) & (pts_check[:, 1] <= 0.65)]
    xz_origin_m = np.median(desk_region[:, [0, 2]], axis=0)

    def to_metric_world(xyz_raw: np.ndarray) -> np.ndarray:
        rot = xyz_raw @ R_align.T if xyz_raw.ndim > 1 else R_align @ xyz_raw
        m = rot * metric_scale
        if m.ndim > 1:
            m[:, 1] -= y_desk_raw * metric_scale
            m[:, 0] -= xz_origin_m[0]
            m[:, 2] -= xz_origin_m[1]
        else:
            m[1] -= y_desk_raw * metric_scale
            m[0] -= xz_origin_m[0]
            m[2] -= xz_origin_m[1]
        return m

    def get_metric_T_wc(img) -> np.ndarray:
        pose = img.cam_from_world()
        R_cw_raw = pose.rotation.matrix()
        t_cw_raw = pose.translation
        R_wc_raw = R_cw_raw.T
        t_wc_raw = -R_wc_raw @ t_cw_raw
        R_wc = R_align @ R_wc_raw
        t_wc = to_metric_world(t_wc_raw)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_wc
        T[:3, 3] = t_wc
        return T

    print("[5/5] Exporting data/table_scene/ poses, sparse points, and ROI box...")
    pt3d_metric_map = {}
    for pid, p3 in rec.points3D.items():
        xyz_m = to_metric_world(p3.xyz)
        conf = min(1.0, 0.5 + 0.1 * len(p3.track.elements))
        pt3d_metric_map[pid] = (xyz_m, conf, float(p3.error))

    sparse_pts_dir = ROOT / "sparse_points"
    if sparse_pts_dir.exists():
        shutil.rmtree(sparse_pts_dir)
    sparse_pts_dir.mkdir(parents=True, exist_ok=True)

    frames_meta = []
    prev_pos = None
    total_path_len = 0.0
    with open(ROOT / "poses.txt", "w") as pf:
        pf.write("# frame_idx timestamp_sec image_name sharpness T_wc_cv(16 row-major floats)\n")
        for name in sorted_names:
            orig_idx = name_to_orig_idx[name]
            ts = float(timestamps_rel[orig_idx])
            sharp = sharpness_by_idx[orig_idx]
            img = img_by_name[name]
            T_wc = get_metric_T_wc(img)
            if prev_pos is not None:
                total_path_len += float(np.linalg.norm(T_wc[:3, 3] - prev_pos))
            prev_pos = T_wc[:3, 3].copy()

            vis_pts = []
            seen = set()
            for p2d in img.points2D:
                if p2d.has_point3D():
                    pid = p2d.point3D_id
                    if pid in seen:
                        continue
                    seen.add(pid)
                    xyz_m, conf, err = pt3d_metric_map[pid]
                    if err < 2.5:
                        vis_pts.append([xyz_m[0], xyz_m[1], xyz_m[2], conf])
            vis_arr = np.array(vis_pts, dtype=np.float32) if vis_pts else np.zeros((0, 4), dtype=np.float32)
            np.savetxt(sparse_pts_dir / f"{Path(name).stem}.txt", vis_arr, fmt="%.6f")

            flat_T = " ".join(f"{v:.8f}" for v in T_wc.ravel())
            pf.write(f"{orig_idx} {ts:.6f} {rel_paths[orig_idx]} {sharp:.2f} {flat_T}\n")
            frames_meta.append({
                "orig_idx": orig_idx,
                "timestamp": ts,
                "sharpness": sharp,
                "num_sparse_pts": int(len(vis_arr)),
                "pos": T_wc[:3, 3].tolist(),
            })

    all_pts_m = np.array([v[0] for v in pt3d_metric_map.values() if v[2] < 2.0], dtype=np.float32)
    np.save(ROOT / "sfm_points_metric.npy", all_pts_m)

    cam_xyz = np.array([m["pos"] for m in frames_meta])
    cam_xz_tree = cKDTree(cam_xyz[:, [0, 2]])
    d_cam_xz, _ = cam_xz_tree.query(all_pts_m[:, [0, 2]], k=1)
    core_pts = all_pts_m[
        (d_cam_xz <= 1.25)
        & (all_pts_m[:, 1] >= -0.05)
        & (all_pts_m[:, 1] <= 0.70)
    ]
    min_x = float(np.percentile(core_pts[:, 0], 1) - 0.08)
    max_x = float(np.percentile(core_pts[:, 0], 99) + 0.08)
    min_z = float(np.percentile(core_pts[:, 2], 1) - 0.08)
    max_z = float(np.percentile(core_pts[:, 2], 99) + 0.08)
    min_y = -0.03
    max_y = float(min(0.70, np.percentile(core_pts[:, 1], 99) + 0.08))
    with open(ROOT / "roi_box.txt", "w") as rf:
        rf.write(f"{min_x:.4f} {min_y:.4f} {min_z:.4f} {max_x:.4f} {max_y:.4f} {max_z:.4f}\n")

    print(f"Total camera path length: {total_path_len:.2f} m across {len(frames_meta)} frames")
    print(f"Camera heights Y: min={cam_xyz[:,1].min():.3f}m, med={np.median(cam_xyz[:,1]):.3f}m, max={cam_xyz[:,1].max():.3f}m")
    print(f"Visible sparse pts/frame: min={min(m['num_sparse_pts'] for m in frames_meta)}, "
          f"med={int(np.median([m['num_sparse_pts'] for m in frames_meta]))}, "
          f"max={max(m['num_sparse_pts'] for m in frames_meta)}")
    print(f"ROI box: X=[{min_x:.3f}, {max_x:.3f}], Y=[{min_y:.3f}, {max_y:.3f}], Z=[{min_z:.3f}, {max_z:.3f}]")

    fig = plt.figure(figsize=(16, 5))
    ax1 = fig.add_subplot(1, 3, 1)
    vis_mask = (all_pts_m[:, 1] >= -0.10) & (all_pts_m[:, 1] <= 0.80)
    pts_v = all_pts_m[vis_mask]
    ax1.scatter(pts_v[:, 0], pts_v[:, 2], s=1, c=pts_v[:, 1], cmap="viridis", vmin=-0.05, vmax=0.55, alpha=0.5)
    ax1.plot(cam_xyz[:, 0], cam_xyz[:, 2], "r-", lw=1.5, label="Camera path")
    ax1.scatter(cam_xyz[0, 0], cam_xyz[0, 2], c="lime", s=60, zorder=5, label="Start")
    ax1.scatter(cam_xyz[-1, 0], cam_xyz[-1, 2], c="blue", s=60, zorder=5, label="End")
    ax1.plot([min_x, max_x, max_x, min_x, min_x], [min_z, min_z, max_z, max_z, min_z], "m--", lw=1.5, label="ROI box")
    ax1.set_aspect("equal")
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Z (m)")
    ax1.set_title("Top-Down (X-Z): table_scene SfM & Camera Path")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.scatter(pts_v[:, 0], pts_v[:, 1], s=1, c="steelblue", alpha=0.4, label="3D points")
    ax2.plot(cam_xyz[:, 0], cam_xyz[:, 1], "r.-", ms=3, lw=1.2, label="Camera height")
    ax2.axhline(0.0, color="k", ls="--", lw=0.8, label="Table Y=0")
    ax2.plot([min_x, max_x, max_x, min_x, min_x], [min_y, min_y, max_y, max_y, min_y], "m--", lw=1.5, label="ROI box")
    ax2.set_aspect("equal")
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
    ax2.set_title("Side View (X-Y): Table & Object Height")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot([m["timestamp"] for m in frames_meta], [m["sharpness"] for m in frames_meta], "b.-", ms=3, lw=1.0)
    ax3.set_xlabel("Time (s)"); ax3.set_ylabel("Laplacian Variance")
    ax3.set_title("Sampled Frame Sharpness Profile")

    plt.tight_layout()
    plt.savefig(OUT_VIS / "sfm_overview.png", dpi=130)
    plt.close()
    print(f"Saved {OUT_VIS / 'sfm_overview.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

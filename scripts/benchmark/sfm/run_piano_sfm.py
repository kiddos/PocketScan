import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap

ROOT = Path("data/video/piano")
VIDEO_PATH = ROOT / "piano.mp4"
RGB_DIR = ROOT / "rgb"
SFM_DIR = Path("build-host/piano_sfm")
OUT_VIS = Path("test-result/piano/sfm")
OUT_VIS.mkdir(parents=True, exist_ok=True)


def get_monotonic_timestamps(video_path: Path, expected_count: int) -> np.ndarray:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        text=True,
    )
    ts = [float(line.strip()) for line in out.splitlines() if line.strip()]
    if len(ts) != expected_count:
        out_pkt = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts_time",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            text=True,
        )
        ts = sorted(float(line.strip()) for line in out_pkt.splitlines() if line.strip())
    assert len(ts) == expected_count, f"Timestamp count mismatch: {len(ts)} vs {expected_count}"
    ts_arr = np.array(ts, dtype=np.float64)
    ts_arr -= ts_arr[0]
    assert np.all(np.diff(ts_arr) > 0), "Timestamps are not strictly monotonically increasing!"
    return ts_arr


def main() -> int:
    assert VIDEO_PATH.exists(), f"Missing {VIDEO_PATH}"
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    assert cap.isOpened(), f"Failed to open {VIDEO_PATH}"

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_indices = list(range(0, total_frames, 5))
    if sample_indices[-1] != total_frames - 1:
        sample_indices.append(total_frames - 1)
    sample_set = set(sample_indices)

    print(f"[1/5] Decoding {VIDEO_PATH} (total={total_frames}, sampling {len(sample_indices)} frames)...")
    timestamps_all = get_monotonic_timestamps(VIDEO_PATH, total_frames)

    RGB_DIR.mkdir(parents=True, exist_ok=True)
    sampled_frames = {}
    sharpness_by_idx = {}
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx in sample_set:
            if idx == 0:
                h, w = bgr.shape[:2]
                assert w == 1080 and h == 1920, f"Expected 1080x1920 portrait, got {w}x{h}"
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (270, 480), interpolation=cv2.INTER_AREA)
            sharpness_by_idx[idx] = float(cv2.Laplacian(small, cv2.CV_64F).var())

            fname = f"frame_{idx + 1:04d}.png"
            out_png = RGB_DIR / fname
            if not out_png.exists():
                cv2.imwrite(str(out_png), bgr)
            sampled_frames[idx] = bgr
        idx += 1
    cap.release()
    assert idx == total_frames, f"Decoded {idx} frames vs {total_frames}"

    with open(ROOT / "rgb.txt", "w") as f:
        for s_idx in sample_indices:
            f.write(f"{timestamps_all[s_idx]:.6f} rgb/frame_{s_idx + 1:04d}.png\n")

    sharp_vals = np.array([sharpness_by_idx[i] for i in sample_indices])
    print(
        f"Sampled {len(sample_indices)} frames (duration={timestamps_all[-1]:.2f}s). "
        f"Sharpness @270x480: min={sharp_vals.min():.1f}, median={np.median(sharp_vals):.1f}, max={sharp_vals.max():.1f}"
    )

    SFM_W, SFM_H = 540, 960
    FULL_W, FULL_H = 1080, 1920
    SCALE_TO_FULL = FULL_W / SFM_W  # 2.0

    sfm_img_dir = SFM_DIR / "images"
    db_path = SFM_DIR / "database.db"
    sparse_dir = SFM_DIR / "sparse"
    name_to_orig_idx = {f"frame_{s_idx + 1:04d}.png": s_idx for s_idx in sample_indices}

    if (sparse_dir / "0" / "images.bin").exists():
        print("[2/5] Reusing existing COLMAP reconstruction from build-host/piano_sfm/sparse/0 ...")
        rec = pycolmap.Reconstruction(str(sparse_dir / "0"))
    else:
        if SFM_DIR.exists():
            shutil.rmtree(SFM_DIR)
        sfm_img_dir.mkdir(parents=True, exist_ok=True)
        sparse_dir.mkdir(parents=True, exist_ok=True)

        print(f"[2/5] Writing {len(sample_indices)} {SFM_W}x{SFM_H} images for COLMAP SfM...")
        for s_idx in sample_indices:
            fname = f"frame_{s_idx + 1:04d}.png"
            resized = cv2.resize(sampled_frames[s_idx], (SFM_W, SFM_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(sfm_img_dir / fname), resized)

        print("[3/5] Running COLMAP feature extraction (SIMPLE_PINHOLE, shared camera)...")
        ext_opts = pycolmap.FeatureExtractionOptions()
        ext_opts.num_threads = os.cpu_count() or 4
        ext_opts.sift.max_num_features = 4096

        reader_opts = pycolmap.ImageReaderOptions()
        reader_opts.camera_model = "SIMPLE_PINHOLE"
        reader_opts.default_focal_length_factor = 0.85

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
        pipe_opts.ba_refine_focal_length = True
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
        if best_id != 0 and not (sparse_dir / "0" / "images.bin").exists():
            shutil.copytree(sparse_dir / str(best_id), sparse_dir / "0", dirs_exist_ok=True)

    print(
        f"COLMAP model: {len(rec.images)}/{len(sample_indices)} registered images, "
        f"{len(rec.points3D)} 3D points"
    )
    assert len(rec.images) >= 125, f"Too few registered images: {len(rec.images)}/{len(sample_indices)}"

    cam = list(rec.cameras.values())[0]
    f_sfm, cx_sfm, cy_sfm = cam.params[0], cam.params[1], cam.params[2]
    fx_full = f_sfm * SCALE_TO_FULL
    fy_full = f_sfm * SCALE_TO_FULL
    cx_full = cx_sfm * SCALE_TO_FULL
    cy_full = cy_sfm * SCALE_TO_FULL
    print(f"Full-res (1080x1920) intrinsics: fx={fx_full:.2f}, fy={fy_full:.2f}, cx={cx_full:.2f}, cy={cy_full:.2f}")

    # 4. Gravity-aligned world coordinate frame & physical metric scale
    print("[4/5] Computing gravity-aligned world frame & physical metric scale...")
    img_by_name = {img.name: img for img in rec.images.values()}
    sorted_names = sorted(img_by_name.keys())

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

    cam_mean = cam_centers_raw.mean(axis=0)
    _, _, vh_cam = np.linalg.svd(cam_centers_raw - cam_mean)
    up_init = vh_cam[-1]
    up_init /= np.linalg.norm(up_init)
    if np.dot(up_init, cam_ups_raw.mean(axis=0)) < 0:
        up_init = -up_init

    pts3d_reliable = np.array(
        [p.xyz for p in rec.points3D.values() if p.error < 2.0 and len(p.track.elements) >= 3],
        dtype=np.float64,
    )
    assert len(pts3d_reliable) >= 500, f"Too few reliable 3D points: {len(pts3d_reliable)}"

    # Gravity-constrained RANSAC on points below camera mean along up_init
    pts_h_init = (pts3d_reliable - cam_mean) @ up_init
    lower_pts = pts3d_reliable[pts_h_init < -0.05 * np.ptp(pts_h_init)]
    if len(lower_pts) < 200:
        lower_pts = pts3d_reliable

    scene_scale_raw = float(np.median(np.linalg.norm(pts3d_reliable - np.median(pts3d_reliable, axis=0), axis=1)))
    thresh = 0.02 * scene_scale_raw

    rng = np.random.default_rng(42)
    best_inliers = None
    for _ in range(1500):
        i3 = rng.choice(len(lower_pts), 3, replace=False)
        p0, p1, p2 = lower_pts[i3]
        n = np.cross(p1 - p0, p2 - p0)
        norm_n = np.linalg.norm(n)
        if norm_n < 1e-9:
            continue
        n /= norm_n
        if abs(np.dot(n, up_init)) < 0.88:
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

    # Build orthonormal R_align: +Y = up, +X = frame 0 camera right projected horizontally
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

    # Robust floor level estimate: mode/histogram peak in bottom 30% of points below median camera Y
    cam_med_y = float(np.median(cams_rot[:, 1]))
    below_cam = pts_rot[pts_rot[:, 1] < cam_med_y, 1]
    y_p30 = float(np.percentile(below_cam, 30))
    bottom_band = below_cam[below_cam <= y_p30]
    hist, bin_edges = np.histogram(bottom_band, bins=40)
    peak_bin = int(np.argmax(hist))
    y_mode = 0.5 * (bin_edges[peak_bin] + bin_edges[peak_bin + 1])
    span_band = max(1e-4, float(np.ptp(below_cam)))
    floor_mask = np.abs(below_cam - y_mode) <= 0.03 * span_band
    y_floor_raw = float(np.median(below_cam[floor_mask])) if floor_mask.any() else y_mode

    # Calibrate metric_scale so median handheld camera height above floor = 1.45 m
    cam_height_raw = cam_med_y - y_floor_raw
    assert cam_height_raw > 1e-4, f"Invalid camera height above floor: {cam_height_raw}"
    metric_scale = 1.45 / cam_height_raw

    # Cross-check piano top height inside camera ring
    cams_xz_med = np.median(cams_rot[:, [0, 2]], axis=0)
    cam_ring_r_raw = float(np.median(np.linalg.norm(cams_rot[:, [0, 2]] - cams_xz_med, axis=1)))
    pts_xz_r_raw = np.linalg.norm(pts_rot[:, [0, 2]] - cams_xz_med, axis=1)
    interior_raw = pts_rot[(pts_xz_r_raw <= cam_ring_r_raw * 0.78) & (pts_rot[:, 1] > y_floor_raw + 0.15 / metric_scale)]
    piano_top_y_m = float((np.percentile(interior_raw[:, 1], 95) - y_floor_raw) * metric_scale)
    print(f"Initial scale (cam_h=1.45m): metric_scale={metric_scale:.4f}, piano_top_P95={piano_top_y_m:.3f}m")
    if piano_top_y_m < 0.80 or piano_top_y_m > 1.20:
        piano_top_raw = float(np.percentile(interior_raw[:, 1], 95) - y_floor_raw)
        metric_scale = 0.99 / piano_top_raw
        print(f"Adjusted scale to piano top=0.99m: metric_scale={metric_scale:.4f}")

    # Translate origin so floor Y = 0.0m and (X, Z) = (0, 0) at interior piano median
    pts_m_tmp = pts_rot * metric_scale
    pts_m_tmp[:, 1] -= y_floor_raw * metric_scale
    cams_m_tmp = cams_rot * metric_scale
    cams_m_tmp[:, 1] -= y_floor_raw * metric_scale

    cams_xz_center_m = np.median(cams_m_tmp[:, [0, 2]], axis=0)
    cam_ring_r_m = float(np.median(np.linalg.norm(cams_m_tmp[:, [0, 2]] - cams_xz_center_m, axis=1)))
    pts_r_m = np.linalg.norm(pts_m_tmp[:, [0, 2]] - cams_xz_center_m, axis=1)
    piano_int = pts_m_tmp[(pts_r_m <= cam_ring_r_m * 0.78) & (pts_m_tmp[:, 1] >= 0.20) & (pts_m_tmp[:, 1] <= 1.20)]
    xz_origin_m = np.median(piano_int[:, [0, 2]], axis=0)

    def to_metric_world(xyz_raw: np.ndarray) -> np.ndarray:
        rot = xyz_raw @ R_align.T if xyz_raw.ndim > 1 else R_align @ xyz_raw
        m = rot * metric_scale
        if m.ndim > 1:
            m[:, 1] -= y_floor_raw * metric_scale
            m[:, 0] -= xz_origin_m[0]
            m[:, 2] -= xz_origin_m[1]
        else:
            m[1] -= y_floor_raw * metric_scale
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

    T_first = get_metric_T_wc(img_by_name[sorted_names[0]])
    T_last = get_metric_T_wc(img_by_name[sorted_names[-1]])
    loop_dist = float(np.linalg.norm(T_last[:3, 3] - T_first[:3, 3]))
    R_rel = T_first[:3, :3].T @ T_last[:3, :3]
    loop_deg = math.degrees(math.acos(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)))
    print(f"Loop endpoints ({sorted_names[0]} -> {sorted_names[-1]}): dist={loop_dist*100:.1f} cm, angle={loop_deg:.1f} deg")

    # 5. Export calibration, poses, sparse points, global SfM cloud, and ROI box
    print("[5/5] Exporting data/video/piano/ files...")
    with open(ROOT / "calibration.txt", "w") as f:
        f.write(f"{fx_full:.6f} {fy_full:.6f} {cx_full:.6f} {cy_full:.6f}\n")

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
            ts = float(timestamps_all[orig_idx])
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
            pf.write(f"{orig_idx} {ts:.6f} rgb/{name} {sharp:.2f} {flat_T}\n")
            frames_meta.append({
                "orig_idx": orig_idx,
                "timestamp": ts,
                "sharpness": sharp,
                "num_sparse_pts": int(len(vis_arr)),
                "pos": T_wc[:3, 3].tolist(),
            })

    all_pts_m = np.array([v[0] for v in pt3d_metric_map.values() if v[2] < 2.0], dtype=np.float32)
    np.save(ROOT / "sfm_points_metric.npy", all_pts_m)

    # Compute automatic ROI box enclosing the central grand piano + bench (excluding walls & floor slab)
    cam_xyz = np.array([m["pos"] for m in frames_meta])
    # Points observed inside the piano height band [0.15, 1.35] within 2.3m of the camera orbit
    from scipy.spatial import cKDTree
    cam_xz_tree = cKDTree(cam_xyz[:, [0, 2]])
    d_cam_xz, _ = cam_xz_tree.query(all_pts_m[:, [0, 2]], k=1)
    # Exclude far room cabinets (at X < -1.15 or Z < -1.8) while keeping the full piano + bench
    piano_core = all_pts_m[
        (d_cam_xz <= 2.30)
        & (all_pts_m[:, 0] >= -1.05)
        & (all_pts_m[:, 2] >= -1.65)
        & (all_pts_m[:, 1] >= 0.15)
        & (all_pts_m[:, 1] <= 1.35)
    ]
    min_x = float(np.percentile(piano_core[:, 0], 1) - 0.15)
    max_x = float(np.percentile(piano_core[:, 0], 99) + 0.15)
    min_z = float(np.percentile(piano_core[:, 2], 1) - 0.15)
    max_z = float(np.percentile(piano_core[:, 2], 99) + 0.25)
    min_y, max_y = 0.04, 1.40
    with open(ROOT / "roi_box.txt", "w") as rf:
        rf.write(f"{min_x:.4f} {min_y:.4f} {min_z:.4f} {max_x:.4f} {max_y:.4f} {max_z:.4f}\n")

    print(f"Total camera path length: {total_path_len:.2f} m across {len(frames_meta)} frames")
    print(f"Camera heights Y: min={cam_xyz[:,1].min():.3f}m, med={np.median(cam_xyz[:,1]):.3f}m, max={cam_xyz[:,1].max():.3f}m")
    print(f"Visible sparse pts/frame: min={min(m['num_sparse_pts'] for m in frames_meta)}, "
          f"med={int(np.median([m['num_sparse_pts'] for m in frames_meta]))}, "
          f"max={max(m['num_sparse_pts'] for m in frames_meta)}")
    print(f"ROI box: X=[{min_x:.3f}, {max_x:.3f}], Y=[{min_y:.3f}, {max_y:.3f}], Z=[{min_z:.3f}, {max_z:.3f}]")

    # Overview plot
    fig = plt.figure(figsize=(16, 5))
    ax1 = fig.add_subplot(1, 3, 1)
    vis_mask = (all_pts_m[:, 1] >= -0.05) & (all_pts_m[:, 1] <= 1.60)
    pts_v = all_pts_m[vis_mask]
    ax1.scatter(pts_v[:, 0], pts_v[:, 2], s=1, c=pts_v[:, 1], cmap="viridis", vmin=0.0, vmax=1.2, alpha=0.5)
    ax1.plot(cam_xyz[:, 0], cam_xyz[:, 2], "r-", lw=1.5, label="Camera path")
    ax1.scatter(cam_xyz[0, 0], cam_xyz[0, 2], c="lime", s=60, zorder=5, label="Start")
    ax1.scatter(cam_xyz[-1, 0], cam_xyz[-1, 2], c="blue", s=60, zorder=5, label="End")
    ax1.plot([min_x, max_x, max_x, min_x, min_x], [min_z, min_z, max_z, max_z, min_z], "m--", lw=1.5, label="ROI box")
    ax1.set_aspect("equal")
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Z (m)")
    ax1.set_title("Top-Down (X-Z): Piano SfM & Camera Orbit")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.scatter(pts_v[:, 0], pts_v[:, 1], s=1, c="steelblue", alpha=0.4, label="3D points")
    ax2.plot(cam_xyz[:, 0], cam_xyz[:, 1], "r.-", ms=3, lw=1.2, label="Camera height")
    ax2.axhline(0.0, color="k", ls="--", lw=0.8, label="Floor Y=0")
    ax2.plot([min_x, max_x, max_x, min_x, min_x], [min_y, min_y, max_y, max_y, min_y], "m--", lw=1.5, label="ROI box")
    ax2.set_aspect("equal")
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
    ax2.set_title("Side View (X-Y): Floor & Piano Height")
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

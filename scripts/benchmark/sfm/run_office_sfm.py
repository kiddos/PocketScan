import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from scipy.spatial import cKDTree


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
    if len(ts) < expected_count:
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
        pkt_ts = sorted(float(line.strip()) for line in out_pkt.splitlines() if line.strip())
        if len(pkt_ts) >= len(ts):
            ts = pkt_ts
    if len(ts) > expected_count:
        print(
            f"Warning: ffprobe returned {len(ts)} timestamps for {expected_count} decoded frames; "
            f"slicing to first {expected_count}."
        )
        ts = ts[:expected_count]
    assert len(ts) == expected_count, (
        f"Timestamp count mismatch: {len(ts)} ffprobe timestamps vs {expected_count} decoded frames "
        f"for {video_path}"
    )
    ts_arr = np.array(ts, dtype=np.float64)
    ts_arr -= ts_arr[0]
    assert np.all(np.diff(ts_arr) > 0), "Timestamps are not strictly monotonically increasing!"
    return ts_arr


def run_office_video_sfm(
    dataset_name: str,
    video_filename: str,
    cam_height_m: float = 1.45,
    roi_cam_xz_max_m: float = 2.50,
    roi_y_min_m: float = -0.03,
    roi_y_max_m: float = 1.80,
    vis_y_max_m: float = 2.20,
    sample_stride: int = 5,
    sfm_width: int = 540,
    sfm_height: int = 960,
    high_sensitivity_sift: bool = False,
    use_sequential_plus_loop_matching: bool = False,
    use_global_mapping: bool = False,
    fixed_focal_px_full: float | None = None,
    min_loop_inliers: int = 80,
) -> int:
    root = Path("data") / dataset_name
    video_path = root / video_filename
    rgb_dir = root / "rgb"
    sfm_dir = Path("build-host") / f"{dataset_name}_sfm"
    out_vis = Path("test-result") / dataset_name / "sfm"
    out_vis.mkdir(parents=True, exist_ok=True)

    assert video_path.exists(), f"Missing {video_path}"
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Failed to open {video_path}"

    est_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[1/5] Decoding {video_path} (CAP_PROP_FRAME_COUNT={est_total_frames}, stride={sample_stride})...")

    rgb_dir.mkdir(parents=True, exist_ok=True)
    sampled_frames = {}
    sharpness_by_idx = {}
    last_bgr = None
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx == 0:
            h, w = bgr.shape[:2]
            assert w == 1080 and h == 1920, f"Expected 1080x1920 portrait, got {w}x{h}"
        if idx % sample_stride == 0:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (270, 480), interpolation=cv2.INTER_AREA)
            sharpness_by_idx[idx] = float(cv2.Laplacian(small, cv2.CV_64F).var())

            fname = f"frame_{idx + 1:04d}.png"
            out_png = rgb_dir / fname
            if not out_png.exists():
                cv2.imwrite(str(out_png), bgr)
            sampled_frames[idx] = bgr
        last_bgr = bgr
        idx += 1
    cap.release()

    decoded_count = idx
    assert decoded_count > 0, f"Decoded 0 frames from {video_path}"
    if est_total_frames != decoded_count:
        print(
            f"Note: CAP_PROP_FRAME_COUNT ({est_total_frames}) != decoded frame count ({decoded_count}); "
            "using decoded count."
        )

    sample_indices = list(range(0, decoded_count, sample_stride))
    last_idx = decoded_count - 1
    if sample_indices[-1] != last_idx:
        sample_indices.append(last_idx)
        gray = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (270, 480), interpolation=cv2.INTER_AREA)
        sharpness_by_idx[last_idx] = float(cv2.Laplacian(small, cv2.CV_64F).var())
        fname = f"frame_{last_idx + 1:04d}.png"
        out_png = rgb_dir / fname
        if not out_png.exists():
            cv2.imwrite(str(out_png), last_bgr)
        sampled_frames[last_idx] = last_bgr

    timestamps_all = get_monotonic_timestamps(video_path, decoded_count)

    with open(root / "rgb.txt", "w") as f:
        for s_idx in sample_indices:
            f.write(f"{timestamps_all[s_idx]:.6f} rgb/frame_{s_idx + 1:04d}.png\n")

    sharp_vals = np.array([sharpness_by_idx[i] for i in sample_indices])
    print(
        f"Sampled {len(sample_indices)} frames from {decoded_count} decoded (duration={timestamps_all[-1]:.2f}s). "
        f"Sharpness @270x480: min={sharp_vals.min():.1f}, median={np.median(sharp_vals):.1f}, max={sharp_vals.max():.1f}"
    )

    sfm_w, sfm_h = sfm_width, sfm_height
    full_w, _full_h = 1080, 1920
    scale_to_full = full_w / sfm_w

    sfm_img_dir = sfm_dir / "images"
    db_path = sfm_dir / "database.db"
    sparse_dir = sfm_dir / "sparse"
    name_to_orig_idx = {f"frame_{s_idx + 1:04d}.png": s_idx for s_idx in sample_indices}

    if (sparse_dir / "0" / "images.bin").exists():
        print(f"[2/5] Reusing existing COLMAP reconstruction from {sparse_dir / '0'} ...")
        rec = pycolmap.Reconstruction(str(sparse_dir / "0"))
    else:
        if sfm_dir.exists():
            shutil.rmtree(sfm_dir)
        sfm_img_dir.mkdir(parents=True, exist_ok=True)
        sparse_dir.mkdir(parents=True, exist_ok=True)

        print(f"[2/5] Writing {len(sample_indices)} {sfm_w}x{sfm_h} images for COLMAP SfM...")
        for s_idx in sample_indices:
            fname = f"frame_{s_idx + 1:04d}.png"
            resized = cv2.resize(sampled_frames[s_idx], (sfm_w, sfm_h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(sfm_img_dir / fname), resized)

        print("[3/5] Running COLMAP feature extraction (SIMPLE_PINHOLE, shared camera)...")
        ext_opts = pycolmap.FeatureExtractionOptions()
        ext_opts.num_threads = os.cpu_count() or 4
        if high_sensitivity_sift:
            ext_opts.sift.max_num_features = 8192
            ext_opts.sift.peak_threshold = 0.002
            ext_opts.sift.edge_threshold = 15.0
            ext_opts.sift.darkness_adaptivity = True
        else:
            ext_opts.sift.max_num_features = 4096

        reader_opts = pycolmap.ImageReaderOptions()
        reader_opts.camera_model = "SIMPLE_PINHOLE"
        if fixed_focal_px_full is not None:
            reader_opts.default_focal_length_factor = fixed_focal_px_full / max(1.0, float(full_w))
        else:
            reader_opts.default_focal_length_factor = 0.84 if high_sensitivity_sift else 0.85

        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(sfm_img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader_opts,
            extraction_options=ext_opts,
            device=pycolmap.Device.cpu,
        )

        if fixed_focal_px_full is not None:
            f_sfm_fixed = fixed_focal_px_full / scale_to_full
            conn = sqlite3.connect(str(db_path))
            params_blob = struct.pack("<3d", f_sfm_fixed, sfm_w * 0.5, sfm_h * 0.5)
            conn.execute("UPDATE cameras SET params = ?, prior_focal_length = 1", (params_blob,))
            conn.commit()
            conn.close()

        match_opts = pycolmap.FeatureMatchingOptions()
        match_opts.num_threads = os.cpu_count() or 4
        verif_opts = pycolmap.TwoViewGeometryOptions()
        if high_sensitivity_sift:
            match_opts.guided_matching = True
            match_opts.sift.max_ratio = 0.85
            match_opts.sift.max_distance = 0.80
            verif_opts.min_num_inliers = 12

        if use_sequential_plus_loop_matching:
            print("[3/5] Running COLMAP sequential matching (overlap=25, quadratic)...")
            seq_opts = pycolmap.SequentialPairingOptions()
            seq_opts.overlap = 25
            seq_opts.quadratic_overlap = True
            pycolmap.match_sequential(
                database_path=str(db_path),
                matching_options=match_opts,
                pairing_options=seq_opts,
                verification_options=verif_opts,
                device=pycolmap.Device.cpu,
            )

            sorted_sample_names = [f"frame_{s_idx + 1:04d}.png" for s_idx in sample_indices]
            sub_indices = list(range(0, len(sorted_sample_names), 3))
            pairs_path = sfm_dir / "loop_pairs.txt"
            pair_count = 0
            with open(pairs_path, "w") as pf:
                for ai in range(len(sub_indices)):
                    idx_i = sub_indices[ai]
                    for bi in range(ai + 1, len(sub_indices)):
                        idx_j = sub_indices[bi]
                        if abs(idx_i - idx_j) > 25:
                            pf.write(f"{sorted_sample_names[idx_i]} {sorted_sample_names[idx_j]}\n")
                            pair_count += 1
            print(f"[3/5] Running COLMAP loop-closure pair matching ({pair_count} pairs)...")
            imp_opts = pycolmap.ImportedPairingOptions()
            imp_opts.match_list_path = pairs_path
            pycolmap.match_image_pairs(
                database_path=str(db_path),
                matching_options=match_opts,
                pairing_options=imp_opts,
                verification_options=verif_opts,
                device=pycolmap.Device.cpu,
            )
        else:
            print("[3/5] Running COLMAP exhaustive matching...")
            pycolmap.match_exhaustive(
                database_path=str(db_path),
                matching_options=match_opts,
                verification_options=verif_opts,
                device=pycolmap.Device.cpu,
            )

        if use_global_mapping:
            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()
            imgs = dict(cur.execute("SELECT image_id, name FROM images").fetchall())

            def _fnum(name: str) -> int:
                m = re.search(r"(\d+)", name)
                return int(m.group(1)) if m else 0

            order = {iid: idx for idx, (iid, _) in enumerate(sorted(imgs.items(), key=lambda kv: _fnum(kv[1])))}
            rows = cur.execute("SELECT pair_id, rows FROM two_view_geometries").fetchall()
            to_del = []
            for pid, cnt in rows:
                id2 = pid % 2147483647
                id1 = (pid - id2) // 2147483647
                d = abs(order.get(id1, 0) - order.get(id2, 0))
                if (d > 25 and cnt < min_loop_inliers) or (d <= 25 and cnt < 20):
                    to_del.append((pid,))
            if to_del:
                cur.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", to_del)
                cur.executemany("DELETE FROM matches WHERE pair_id = ?", to_del)
                conn.commit()
                print(f"[3/5] Pruned {len(to_del)} weak pairs before GLOMAP (min_loop_inliers={min_loop_inliers}).")
            conn.close()

            print("[3/5] Running GLOMAP global mapping...")
            gopts = pycolmap.GlobalPipelineOptions()
            gopts.num_threads = os.cpu_count() or 4
            gopts.min_num_matches = 25
            gopts.mapper.rotation_averaging.max_rotation_error_deg = 5.0
            gopts.mapper.global_positioning.use_gpu = False
            gopts.mapper.bundle_adjustment.refine_focal_length = (fixed_focal_px_full is None)
            gopts.mapper.bundle_adjustment.refine_principal_point = False
            gopts.mapper.bundle_adjustment.refine_extra_params = False
            gopts.mapper.bundle_adjustment.ceres.use_gpu = False
            reconstructions = pycolmap.global_mapping(
                database_path=str(db_path),
                image_path=str(sfm_img_dir),
                output_path=str(sparse_dir),
                options=gopts,
            )
        else:
            print("[3/5] Running COLMAP incremental mapping + BA...")
            pipe_opts = pycolmap.IncrementalPipelineOptions()
            pipe_opts.num_threads = os.cpu_count() or 4
            pipe_opts.ba_refine_focal_length = (fixed_focal_px_full is None)
            pipe_opts.ba_refine_principal_point = False
            pipe_opts.ba_refine_extra_params = False
            if high_sensitivity_sift:
                pipe_opts.min_num_matches = 12
                pipe_opts.mapper.abs_pose_min_num_inliers = 15
                pipe_opts.mapper.abs_pose_min_inlier_ratio = 0.15
                pipe_opts.mapper.init_min_num_inliers = 50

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
    min_registered = int(math.ceil(0.65 * len(sample_indices)))
    assert len(rec.images) >= min_registered, (
        f"Too few registered images: {len(rec.images)}/{len(sample_indices)} (< {min_registered})"
    )

    cam = list(rec.cameras.values())[0]
    f_sfm, cx_sfm, cy_sfm = cam.params[0], cam.params[1], cam.params[2]
    fx_full = f_sfm * scale_to_full
    fy_full = f_sfm * scale_to_full
    cx_full = cx_sfm * scale_to_full
    cy_full = cy_sfm * scale_to_full
    print(f"Full-res (1080x1920) intrinsics: fx={fx_full:.2f}, fy={fy_full:.2f}, cx={cx_full:.2f}, cy={cy_full:.2f}")

    # 4. Gravity-aligned world coordinate frame & physical metric scale
    print("[4/5] Computing gravity-aligned world frame & physical metric scale...")
    img_by_name = {img.name: img for img in rec.images.values()}
    sorted_names = sorted(img_by_name.keys())

    # Filter isolated single-frame COLMAP misregistration spikes (e.g. repetitive tiles / blurry frames)
    def _raw_cam_center(img) -> np.ndarray:
        pose = img.cam_from_world()
        return -pose.rotation.matrix().T @ pose.translation

    raw_centers_all = np.array([_raw_cam_center(img_by_name[n]) for n in sorted_names], dtype=np.float64)
    if len(sorted_names) >= 7:
        step_dists = np.linalg.norm(np.diff(raw_centers_all, axis=0), axis=1)
        med_step = max(1e-6, float(np.median(step_dists)))
        # Threshold: 12x median step, floored at 0.25/scale-proxy -> use 10x p90 step as scale-free threshold
        p90_step = max(med_step, float(np.percentile(step_dists, 90)))
        jump_thresh = max(0.35 * (p90_step / max(1e-6, float(np.median(step_dists))) * med_step), 6.0 * p90_step)
        keep_mask = np.ones(len(sorted_names), dtype=bool)
        for i in range(len(sorted_names)):
            lo = max(0, i - 3)
            hi = min(len(sorted_names), i + 4)
            nbrs = [raw_centers_all[j] for j in range(lo, hi) if j != i]
            nbr_med = np.median(nbrs, axis=0)
            dev = float(np.linalg.norm(raw_centers_all[i] - nbr_med))
            if dev > jump_thresh:
                keep_mask[i] = False
        dropped = [sorted_names[i] for i in range(len(sorted_names)) if not keep_mask[i]]
        if dropped:
            print(
                f"Filtered {len(dropped)} isolated pose-spike outlier frame(s) "
                f"(dev > {jump_thresh:.4f} raw units, p90_step={p90_step:.4f}): {dropped}"
            )
            sorted_names = [n for n, k in zip(sorted_names, keep_mask) if k]

    # Filter GLOMAP scale-jump outlier segments via local camera height above floor (p10)
    if use_global_mapping and len(sorted_names) >= 20:
        ups = np.array([-img_by_name[n].cam_from_world().rotation.matrix()[1, :] for n in sorted_names])
        up_mean = ups.mean(axis=0)
        up_mean /= max(1e-9, np.linalg.norm(up_mean))
        local_h = []
        for n in sorted_names:
            im = img_by_name[n]
            c_w = _raw_cam_center(im)
            p3s = [rec.points3D[p2.point3D_id].xyz for p2 in im.points2D if p2.has_point3D()]
            if len(p3s) >= 20:
                ph = np.array(p3s, dtype=np.float64) @ up_mean
                local_h.append(float((c_w @ up_mean) - np.percentile(ph, 10)))
            else:
                local_h.append(np.nan)
        lh_arr = np.array(local_h, dtype=np.float64)
        med_lh = float(np.nanmedian(lh_arr))
        if np.isfinite(med_lh) and med_lh > 1e-4:
            scale_bad = np.isfinite(lh_arr) & (lh_arr > 1.8 * med_lh)
            if scale_bad.any():
                # Keep largest contiguous non-bad run (allowing small internal dips <= 1.8*med_lh)
                kept_names = [n for n, bad in zip(sorted_names, scale_bad) if not bad]
                if len(kept_names) >= int(math.ceil(0.65 * len(sample_indices))):
                    print(
                        f"Filtered {int(scale_bad.sum())} GLOMAP scale-outlier frame(s) "
                        f"(local_h > 1.8 * {med_lh:.3f} = {1.8 * med_lh:.3f}); kept {len(kept_names)} frames."
                    )
                    sorted_names = kept_names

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

    # Restrict 3D points used for floor RANSAC to those observed by kept frames
    kept_obs_counts: dict[int, int] = {}
    for n in sorted_names:
        seen_p = set()
        for p2 in img_by_name[n].points2D:
            if p2.has_point3D():
                pid = p2.point3D_id
                if pid not in seen_p:
                    seen_p.add(pid)
                    kept_obs_counts[pid] = kept_obs_counts.get(pid, 0) + 1

    pts3d_reliable = np.array(
        [
            p.xyz
            for pid, p in rec.points3D.items()
            if p.error < 2.0 and len(p.track.elements) >= 3 and kept_obs_counts.get(pid, 0) >= 2
        ],
        dtype=np.float64,
    )
    assert len(pts3d_reliable) >= 500, f"Too few reliable 3D points: {len(pts3d_reliable)}"

    cam_mean = cam_centers_raw.mean(axis=0)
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
        if abs(np.dot(n, up_init)) < 0.80:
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

    # Calibrate metric_scale so median handheld camera height above floor = cam_height_m
    cam_height_raw = cam_med_y - y_floor_raw
    assert cam_height_raw > 1e-4, f"Invalid camera height above floor: {cam_height_raw}"
    metric_scale = cam_height_m / cam_height_raw

    # Print scene extents and set XZ origin at median of points within roi_cam_xz_max_m of camera path
    pts_m_tmp = pts_rot * metric_scale
    pts_m_tmp[:, 1] -= y_floor_raw * metric_scale
    cams_m_tmp = cams_rot * metric_scale
    cams_m_tmp[:, 1] -= y_floor_raw * metric_scale

    print(
        f"Metric scale (cam_h={cam_height_m:.2f}m): {metric_scale:.4f}, "
        f"X P5..P95=[{np.percentile(pts_m_tmp[:,0], 5):.2f}, {np.percentile(pts_m_tmp[:,0], 95):.2f}]m, "
        f"Y P5..P95=[{np.percentile(pts_m_tmp[:,1], 5):.2f}, {np.percentile(pts_m_tmp[:,1], 95):.2f}]m, "
        f"Z P5..P95=[{np.percentile(pts_m_tmp[:,2], 5):.2f}, {np.percentile(pts_m_tmp[:,2], 95):.2f}]m"
    )

    cam_xz_tree_tmp = cKDTree(cams_m_tmp[:, [0, 2]])
    d_cam_xz_tmp, _ = cam_xz_tree_tmp.query(pts_m_tmp[:, [0, 2]], k=1)
    core_tmp = pts_m_tmp[
        (d_cam_xz_tmp <= roi_cam_xz_max_m)
        & (pts_m_tmp[:, 1] >= max(0.0, roi_y_min_m))
        & (pts_m_tmp[:, 1] <= roi_y_max_m)
    ]
    if len(core_tmp) < 50:
        core_tmp = pts_m_tmp
    xz_origin_m = np.median(core_tmp[:, [0, 2]], axis=0)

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
    print(f"Endpoints ({sorted_names[0]} -> {sorted_names[-1]}): dist={loop_dist*100:.1f} cm, angle={loop_deg:.1f} deg")

    # 5. Export calibration, poses, sparse points, global SfM cloud, and ROI box
    print(f"[5/5] Exporting data/{dataset_name}/ files...")
    with open(root / "calibration.txt", "w") as f:
        f.write(f"{fx_full:.6f} {fy_full:.6f} {cx_full:.6f} {cy_full:.6f}\n")

    pt3d_metric_map = {}
    for pid, p3 in rec.points3D.items():
        if kept_obs_counts.get(pid, 0) < 2:
            continue
        xyz_m = to_metric_world(p3.xyz)
        conf = min(1.0, 0.5 + 0.1 * len(p3.track.elements))
        pt3d_metric_map[pid] = (xyz_m, conf, float(p3.error))

    sparse_pts_dir = root / "sparse_points"
    if sparse_pts_dir.exists():
        shutil.rmtree(sparse_pts_dir)
    sparse_pts_dir.mkdir(parents=True, exist_ok=True)

    frames_meta = []
    prev_pos = None
    total_path_len = 0.0
    with open(root / "poses.txt", "w") as pf:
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
                    if pid in seen or pid not in pt3d_metric_map:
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
    np.save(root / "sfm_points_metric.npy", all_pts_m)

    cam_xyz = np.array([m["pos"] for m in frames_meta])
    cam_xz_tree = cKDTree(cam_xyz[:, [0, 2]])
    d_cam_xz, _ = cam_xz_tree.query(all_pts_m[:, [0, 2]], k=1)
    office_core = all_pts_m[
        (d_cam_xz <= roi_cam_xz_max_m)
        & (all_pts_m[:, 1] >= roi_y_min_m - 0.02)
        & (all_pts_m[:, 1] <= roi_y_max_m)
    ]
    if len(office_core) < 50:
        office_core = all_pts_m
    min_x = float(np.percentile(office_core[:, 0], 1) - 0.15)
    max_x = float(np.percentile(office_core[:, 0], 99) + 0.15)
    min_z = float(np.percentile(office_core[:, 2], 1) - 0.15)
    max_z = float(np.percentile(office_core[:, 2], 99) + 0.15)
    min_y = roi_y_min_m
    max_y = float(min(roi_y_max_m, np.percentile(office_core[:, 1], 99) + 0.10))
    with open(root / "roi_box.txt", "w") as rf:
        rf.write(f"{min_x:.4f} {min_y:.4f} {min_z:.4f} {max_x:.4f} {max_y:.4f} {max_z:.4f}\n")

    print(f"Total camera path length: {total_path_len:.2f} m across {len(frames_meta)} frames")
    print(f"Camera heights Y: min={cam_xyz[:,1].min():.3f}m, med={np.median(cam_xyz[:,1]):.3f}m, max={cam_xyz[:,1].max():.3f}m")
    print(f"Visible sparse pts/frame: min={min(m['num_sparse_pts'] for m in frames_meta)}, "
          f"med={int(np.median([m['num_sparse_pts'] for m in frames_meta]))}, "
          f"max={max(m['num_sparse_pts'] for m in frames_meta)}")
    print(f"ROI box: X=[{min_x:.3f}, {max_x:.3f}], Y=[{min_y:.3f}, {max_y:.3f}], Z=[{min_z:.3f}, {max_z:.3f}]")

    fig = plt.figure(figsize=(16, 5))
    ax1 = fig.add_subplot(1, 3, 1)
    vis_mask = (all_pts_m[:, 1] >= -0.10) & (all_pts_m[:, 1] <= vis_y_max_m)
    pts_v = all_pts_m[vis_mask]
    ax1.scatter(pts_v[:, 0], pts_v[:, 2], s=1, c=pts_v[:, 1], cmap="viridis", vmin=0.0, vmax=min(roi_y_max_m, 2.4), alpha=0.5)
    ax1.plot(cam_xyz[:, 0], cam_xyz[:, 2], "r-", lw=1.5, label="Camera path")
    ax1.scatter(cam_xyz[0, 0], cam_xyz[0, 2], c="lime", s=60, zorder=5, label="Start")
    ax1.scatter(cam_xyz[-1, 0], cam_xyz[-1, 2], c="blue", s=60, zorder=5, label="End")
    ax1.plot([min_x, max_x, max_x, min_x, min_x], [min_z, min_z, max_z, max_z, min_z], "m--", lw=1.5, label="ROI box")
    ax1.set_aspect("equal")
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Z (m)")
    ax1.set_title(f"Top-Down (X-Z): {dataset_name} SfM & Camera Path")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.scatter(pts_v[:, 0], pts_v[:, 1], s=1, c="steelblue", alpha=0.4, label="3D points")
    ax2.plot(cam_xyz[:, 0], cam_xyz[:, 1], "r.-", ms=3, lw=1.2, label="Camera height")
    ax2.axhline(0.0, color="k", ls="--", lw=0.8, label="Floor Y=0")
    ax2.plot([min_x, max_x, max_x, min_x, min_x], [min_y, min_y, max_y, max_y, min_y], "m--", lw=1.5, label="ROI box")
    ax2.set_aspect("equal")
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
    ax2.set_title(f"Side View (X-Y): {dataset_name} Floor & Height")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot([m["timestamp"] for m in frames_meta], [m["sharpness"] for m in frames_meta], "b.-", ms=3, lw=1.0)
    ax3.set_xlabel("Time (s)"); ax3.set_ylabel("Laplacian Variance")
    ax3.set_title(f"{dataset_name} Sampled Frame Sharpness Profile")

    plt.tight_layout()
    plt.savefig(out_vis / "sfm_overview.png", dpi=130)
    plt.close()
    print(f"Saved {out_vis / 'sfm_overview.png'}")
    return 0


def main() -> int:
    return run_office_video_sfm(dataset_name="office", video_filename="office.mp4")


if __name__ == "__main__":
    raise SystemExit(main())

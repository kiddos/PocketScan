#!/usr/bin/env python3
"""Prepare ETH3D SLAM RGB-D sequences for PocketScan pose-recovery & depth benchmarks.

Uses ETH3D SLAM's independent Vicon mocap `groundtruth.txt` as GT poses and
samples sparse 3D anchor points from the RGB-D depth sensor at Shi-Tomasi
corners (with configurable ARCore-like depth noise), completely avoiding COLMAP.
Also builds a 5 mm voxel-downsampled RGB-D point cloud (`gt_rgbd_5mm.npy`) fused
at Vicon GT poses for 3D geometry evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SCENES = ("table_3", "plant_1")
DEFAULT_RAW_ROOT = Path("data/eth3d/slam")
DEFAULT_OUT_ROOT = Path("data/eth3d/slam_prepared")
DEPTH_SCALE = 5000.0  # TUM / ETH3D SLAM uint16 depth scale (raw / 5000 = meters)


def quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def voxel_downsample_first(pts: np.ndarray, voxel_m: float) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    coords = np.floor(pts / voxel_m).astype(np.int64)
    c_cont = np.ascontiguousarray(coords)
    key_view = c_cont.view(np.dtype((np.void, c_cont.dtype.itemsize * 3))).ravel()
    _, unique_idx = np.unique(key_view, return_index=True)
    return pts[unique_idx].astype(np.float32, copy=False)


def link_or_copy_dir(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    try:
        rel_src = os.path.relpath(src.resolve(), dst.parent.resolve())
        dst.symlink_to(rel_src)
    except OSError:
        shutil.copytree(src, dst)


def parse_list_file(path: Path) -> list[tuple[float, str]]:
    items: list[tuple[float, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        items.append((float(parts[0]), parts[1]))
    return items


def parse_groundtruth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ts_list: list[float] = []
    T_list: list[np.ndarray] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        ts = float(parts[0])
        tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
        q = np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quat_xyzw_to_rot(q)
        T[:3, 3] = [tx, ty, tz]
        ts_list.append(ts)
        T_list.append(T)
    return np.array(ts_list, dtype=np.float64), np.stack(T_list, axis=0)


def sample_sparse_points_from_depth(
    gray: np.ndarray,
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    T_wc: np.ndarray,
    rng: np.random.Generator,
    noise_m: float,
    min_depth: float = 0.20,
    max_depth: float = 3.50,
    min_points: int = 40,
) -> np.ndarray:
    """Detect Shi-Tomasi corners and back-project interior RGB-D depth to world frame."""
    h, w = depth_m.shape
    R_wc = T_wc[:3, :3]
    t_wc = T_wc[:3, 3]

    pts_world: list[list[float]] = []
    used_px: set[tuple[int, int]] = set()

    def try_add(u: int, v: int) -> None:
        if u < 1 or u >= w - 1 or v < 1 or v >= h - 1:
            return
        if (u, v) in used_px:
            return
        z = float(depth_m[v, u])
        if z < min_depth or z > max_depth:
            return
        patch = depth_m[v - 1 : v + 2, u - 1 : u + 2]
        valid = patch > min_depth
        if valid.sum() < 5:
            return
        if float(patch[valid].max() - patch[valid].min()) > 0.05:
            return
        z_noisy = z + (float(rng.normal(0.0, noise_m)) if noise_m > 0.0 else 0.0)
        if z_noisy < min_depth or z_noisy > max_depth:
            return
        pc = np.array([(u - cx) * z_noisy / fx, (v - cy) * z_noisy / fy, z_noisy], dtype=np.float64)
        pw = R_wc @ pc + t_wc
        pts_world.append([float(pw[0]), float(pw[1]), float(pw[2]), 0.90])
        used_px.add((u, v))

    corners = cv2.goodFeaturesToTrack(gray, maxCorners=240, qualityLevel=0.01, minDistance=12)
    if corners is not None:
        for c in corners.reshape(-1, 2):
            try_add(int(round(c[0])), int(round(c[1])))

    # Top up from a uniform grid if corner detection finds fewer than min_points valid anchors
    if len(pts_world) < min_points:
        step = max(8, min(w, h) // 20)
        for v in range(step // 2, h - 1, step):
            for u in range(step // 2, w - 1, step):
                try_add(u, v)
                if len(pts_world) >= 120:
                    break
            if len(pts_world) >= 120:
                break

    if not pts_world:
        return np.zeros((0, 4), dtype=np.float32)
    return np.array(pts_world, dtype=np.float32)


def prepare_scene(
    scene: str,
    raw_root: Path,
    out_root: Path,
    sparse_noise_mm: float,
    gt_voxel_mm: float,
    all_matched: bool,
    force: bool,
) -> Path:
    src_dir = raw_root / scene
    dst_dir = out_root / scene
    meta_path = dst_dir / "meta.json"
    gt_path = dst_dir / "gt_rgbd_5mm.npy"

    if not force and meta_path.exists() and gt_path.exists():
        print(f"[skip] {scene}: already prepared at {dst_dir}")
        return dst_dir

    print(f"[prepare] {scene}: {src_dir} -> {dst_dir}")
    calib_text = (src_dir / "calibration.txt").read_text(encoding="utf-8").strip()
    fx, fy, cx, cy = map(float, calib_text.split()[:4])

    rgb_items = parse_list_file(src_dir / "rgb.txt")
    depth_items = parse_list_file(src_dir / "depth.txt")
    gt_ts, gt_T = parse_groundtruth(src_dir / "groundtruth.txt")

    rgb_ts = np.array([t for t, _ in rgb_items], dtype=np.float64)
    depth_ts = np.array([t for t, _ in depth_items], dtype=np.float64)

    # Match each RGB frame to nearest depth (< 20 ms) and Vicon GT (< 20 ms)
    dp_idx = np.argmin(np.abs(rgb_ts[:, None] - depth_ts[None, :]), axis=1)
    dp_dt = np.abs(rgb_ts - depth_ts[dp_idx])
    gt_idx = np.argmin(np.abs(rgb_ts[:, None] - gt_ts[None, :]), axis=1)
    gt_dt = np.abs(rgb_ts - gt_ts[gt_idx])
    good = (dp_dt < 0.02) & (gt_dt < 0.02)

    if all_matched:
        selected = np.flatnonzero(good).tolist()
        seg_start, seg_end = selected[0], selected[-1]
    else:
        # Longest contiguous segment with valid Vicon GT & depth match
        best_run = (0, -1)
        cur_start = None
        for i, ok in enumerate(good):
            if ok and cur_start is None:
                cur_start = i
            elif not ok and cur_start is not None:
                if (i - 1 - cur_start) > (best_run[1] - best_run[0]):
                    best_run = (cur_start, i - 1)
                cur_start = None
        if cur_start is not None:
            if (len(good) - 1 - cur_start) > (best_run[1] - best_run[0]):
                best_run = (cur_start, len(good) - 1)
        seg_start, seg_end = best_run
        selected = list(range(seg_start, seg_end + 1))

    if not selected:
        raise RuntimeError(f"No GT-matched RGB-D frames found for {scene}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    link_or_copy_dir(src_dir / "rgb", dst_dir / "rgb")
    link_or_copy_dir(src_dir / "depth", dst_dir / "depth")
    (dst_dir / "calibration.txt").write_text(
        f"{fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n", encoding="utf-8"
    )

    sparse_out_dir = dst_dir / "sparse_points"
    if force and sparse_out_dir.exists():
        shutil.rmtree(sparse_out_dir)
    sparse_out_dir.mkdir(parents=True, exist_ok=True)

    noise_m = sparse_noise_mm / 1000.0
    t0 = rgb_items[selected[0]][0]
    gt_chunks: list[np.ndarray] = []
    sparse_counts: list[int] = []
    up_vecs: list[np.ndarray] = []
    prev_pos = None
    path_len = 0.0
    img_w, img_h = 0, 0

    with open(dst_dir / "poses.txt", "w", encoding="utf-8") as pf, open(
        dst_dir / "depth_list.txt", "w", encoding="utf-8"
    ) as df:
        pf.write("# frame_idx timestamp_sec image_name sharpness T_wc_cv(16 row-major floats)\n")
        for out_idx, src_idx in enumerate(selected):
            ts_rgb, rel_rgb = rgb_items[src_idx]
            _, rel_depth = depth_items[int(dp_idx[src_idx])]
            T_wc = gt_T[int(gt_idx[src_idx])]

            bgr = cv2.imread(str(src_dir / rel_rgb), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read {src_dir / rel_rgb}")
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            img_h, img_w = gray.shape

            dp_u16 = cv2.imread(str(src_dir / rel_depth), cv2.IMREAD_UNCHANGED)
            if dp_u16 is None:
                raise RuntimeError(f"Failed to read {src_dir / rel_depth}")
            depth_m = dp_u16.astype(np.float32) / DEPTH_SCALE

            rng = np.random.default_rng(10_000 + out_idx)
            sparse_arr = sample_sparse_points_from_depth(
                gray, depth_m, fx, fy, cx, cy, T_wc, rng, noise_m
            )
            sparse_counts.append(len(sparse_arr))
            stem = Path(rel_rgb).stem
            np.savetxt(sparse_out_dir / f"{stem}.txt", sparse_arr, fmt="%.6f")

            rel_ts = ts_rgb - t0
            flat_T = " ".join(f"{v:.8f}" for v in T_wc.ravel())
            pf.write(f"{out_idx} {rel_ts:.6f} {rel_rgb} {sharpness:.2f} {flat_T}\n")
            df.write(f"{out_idx} {rel_ts:.6f} {rel_depth}\n")

            if prev_pos is not None:
                path_len += float(np.linalg.norm(T_wc[:3, 3] - prev_pos))
            prev_pos = T_wc[:3, 3].copy()
            up_vecs.append(-T_wc[:3, 1])

            # Fuse every 3rd frame (stride 2 px) into the 5 mm RGB-D GT cloud
            if out_idx % 3 == 0:
                d_sub = depth_m[::2, ::2]
                ys, xs = np.where((d_sub > 0.20) & (d_sub < 3.50))
                if len(xs) > 0:
                    z = d_sub[ys, xs].astype(np.float64)
                    u = (xs * 2).astype(np.float64)
                    v = (ys * 2).astype(np.float64)
                    pc = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
                    pw = (pc @ T_wc[:3, :3].T) + T_wc[:3, 3]
                    gt_chunks.append(voxel_downsample_first(pw, gt_voxel_mm / 1000.0))

    gt_merged = np.vstack(gt_chunks).astype(np.float64, copy=False) if gt_chunks else np.zeros((0, 3))
    gt_pts = voxel_downsample_first(gt_merged, gt_voxel_mm / 1000.0)
    np.save(gt_path, gt_pts)

    up_mean = np.mean(np.stack(up_vecs, axis=0), axis=0)
    up_mean /= max(1e-8, float(np.linalg.norm(up_mean)))
    duration_s = float(rgb_items[selected[-1]][0] - t0)
    meta = {
        "scene": scene,
        "source_dir": str(src_dir),
        "segment_start_idx": int(seg_start),
        "segment_end_idx": int(seg_end),
        "num_frames": len(selected),
        "duration_s": round(duration_s, 3),
        "path_length_m": round(path_len, 3),
        "width": img_w,
        "height": img_h,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "world_up": [float(v) for v in up_mean],
        "sparse_noise_mm": sparse_noise_mm,
        "sparse_pts_min": int(min(sparse_counts)),
        "sparse_pts_med": float(np.median(sparse_counts)),
        "gt_voxel_mm": gt_voxel_mm,
        "gt_points": int(len(gt_pts)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  Done {scene}: {len(selected)} frames ({seg_start}..{seg_end}), "
        f"{duration_s:.2f}s, path={path_len:.2f}m, "
        f"sparse min={meta['sparse_pts_min']}/med={meta['sparse_pts_med']:.0f}, "
        f"GT={len(gt_pts):,} pts"
    )
    return dst_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare ETH3D SLAM RGB-D sequences for PocketScan pose & depth benchmarks."
    )
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--sparse-noise-mm", type=float, default=10.0)
    parser.add_argument("--gt-voxel-mm", type=float, default=5.0)
    parser.add_argument("--all-matched", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for scene in args.scenes:
        prepare_scene(
            scene=scene,
            raw_root=args.raw_root,
            out_root=args.out_root,
            sparse_noise_mm=args.sparse_noise_mm,
            gt_voxel_mm=args.gt_voxel_mm,
            all_matched=args.all_matched,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Prepare extracted ETH3D MVS scenes for PocketScan's host pipeline runner.

Converts ETH3D DSLR undistorted images, COLMAP calibration/poses/sparse points,
and aligned laser-scanner ground truth (`dslr_scan_eval/scan*.ply` +
`scan_alignment.mlp`) into PocketScan's directory layout under
`data/eth3d/prepared/<scene>/`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SCENES = ("office", "pipes", "kicker")
DEFAULT_RAW_ROOT = Path("data/eth3d/mvs")
DEFAULT_OUT_ROOT = Path("data/eth3d/prepared")
PLY_CHUNK_VERTICES = 2_000_000

PLY_TYPE_DTYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def find_scene_dir(raw_root: Path, scene: str) -> Path:
    """Auto-detect archive extraction nesting (`<scene>/<scene>/` vs `<scene>/`)."""
    nested = raw_root / scene / scene
    flat = raw_root / scene
    if (nested / "dslr_calibration_undistorted" / "cameras.txt").exists():
        return nested
    if (flat / "dslr_calibration_undistorted" / "cameras.txt").exists():
        return flat
    raise FileNotFoundError(
        f"Could not find ETH3D MVS scene '{scene}' under {nested} or {flat}"
    )


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def parse_cameras_txt(path: Path) -> dict[int, dict]:
    cameras: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model = parts[1]
        width = int(parts[2])
        height = int(parts[3])
        params = [float(x) for x in parts[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = params[:4]
        elif model == "SIMPLE_PINHOLE":
            f, cx, cy = params[:3]
            fx, fy = f, f
        else:
            raise ValueError(f"Unsupported camera model '{model}' in {path}")
        cameras[cam_id] = {
            "model": model,
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }
    return cameras


def parse_points3d_txt(path: Path) -> dict[int, tuple[np.ndarray, float, int]]:
    pts: dict[int, tuple[np.ndarray, float, int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            pid = int(parts[0])
            xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
            err = float(parts[7])
            track_len = (len(parts) - 8) // 2
            pts[pid] = (xyz, err, track_len)
    return pts


def parse_images_txt(path: Path) -> list[dict]:
    lines = [
        l.strip()
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.strip().startswith("#")
    ]
    images: list[dict] = []
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        image_id = int(parts[0])
        qvec = np.array([float(x) for x in parts[1:5]], dtype=np.float64)
        tvec = np.array([float(x) for x in parts[5:8]], dtype=np.float64)
        cam_id = int(parts[8])
        rel_name = parts[9]
        p2d_parts = lines[i + 1].split() if i + 1 < len(lines) else []
        vis_pids: list[int] = []
        for j in range(2, len(p2d_parts), 3):
            pid = int(p2d_parts[j])
            if pid >= 0:
                vis_pids.append(pid)
        images.append(
            {
                "image_id": image_id,
                "qvec": qvec,
                "tvec": tvec,
                "cam_id": cam_id,
                "rel_name": rel_name,
                "filename": Path(rel_name).name,
                "vis_pids": vis_pids,
            }
        )
    images.sort(key=lambda item: item["filename"])
    return images


def parse_ply_header(f) -> tuple[int, np.dtype, str]:
    """Parse binary PLY header and return (vertex_count, numpy_dtype, endian_prefix)."""
    fmt = None
    in_vertex = False
    vertex_count = 0
    fields: list[tuple[str, str]] = []

    while True:
        raw = f.readline()
        if not raw:
            raise ValueError("Unexpected EOF while parsing PLY header")
        line = raw.decode("ascii").strip()
        if line == "end_header":
            break
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if parts[1] == "list":
                raise ValueError("List properties in PLY vertex element are not supported")
            ply_type, name = parts[1], parts[2]
            if ply_type not in PLY_TYPE_DTYPES:
                raise ValueError(f"Unsupported PLY property type: {ply_type}")
            fields.append((name, PLY_TYPE_DTYPES[ply_type]))

    if fmt == "binary_little_endian":
        endian = "<"
    elif fmt == "binary_big_endian":
        endian = ">"
    else:
        raise ValueError(f"Unsupported PLY format: {fmt}")

    dtype = np.dtype([(name, endian + dt) for name, dt in fields])
    return vertex_count, dtype, endian


def voxel_downsample_first(pts: np.ndarray, voxel_m: float) -> np.ndarray:
    """Fast memory-friendly voxel downsampling keeping one representative point per voxel."""
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    coords = np.floor(pts / voxel_m).astype(np.int64)
    # Use contiguous byte view so np.unique works cleanly on 3x int64 rows
    c_cont = np.ascontiguousarray(coords)
    key_view = c_cont.view(np.dtype((np.void, c_cont.dtype.itemsize * 3))).ravel()
    _, unique_idx = np.unique(key_view, return_index=True)
    return pts[unique_idx].astype(np.float32, copy=False)


def load_and_merge_laser_scans(scan_eval_dir: Path, voxel_m: float) -> tuple[np.ndarray, list[str]]:
    """Load scan_alignment.mlp and stream-transform/downsample all scan*.ply files."""
    mlp_path = scan_eval_dir / "scan_alignment.mlp"
    if not mlp_path.exists():
        raise FileNotFoundError(f"Missing {mlp_path}")

    tree = ET.parse(mlp_path)
    meshes = tree.findall(".//MLMesh")
    if not meshes:
        raise ValueError(f"No <MLMesh> entries found in {mlp_path}")

    chunk_clouds: list[np.ndarray] = []
    scan_names: list[str] = []

    for mesh_el in meshes:
        filename = mesh_el.attrib["filename"]
        mat_el = mesh_el.find("MLMatrix44")
        if mat_el is None or not mat_el.text:
            raise ValueError(f"Missing MLMatrix44 for {filename} in {mlp_path}")
        mat = np.array([float(x) for x in mat_el.text.split()], dtype=np.float64).reshape(4, 4)
        R = mat[:3, :3]
        t = mat[:3, 3]

        ply_path = scan_eval_dir / filename
        if not ply_path.exists():
            raise FileNotFoundError(f"Missing laser scan PLY: {ply_path}")
        scan_names.append(filename)

        with open(ply_path, "rb") as f:
            n_verts, v_dtype, _ = parse_ply_header(f)
            remaining = n_verts
            scan_kept = 0
            while remaining > 0:
                take = min(remaining, PLY_CHUNK_VERTICES)
                raw = np.fromfile(f, dtype=v_dtype, count=take)
                if raw.size == 0:
                    break
                remaining -= raw.size
                xyz = np.empty((raw.size, 3), dtype=np.float64)
                xyz[:, 0] = raw["x"]
                xyz[:, 1] = raw["y"]
                xyz[:, 2] = raw["z"]
                finite = np.all(np.isfinite(xyz), axis=1)
                if not np.all(finite):
                    xyz = xyz[finite]
                if len(xyz) == 0:
                    continue
                xyz_w = (xyz @ R.T) + t
                ds = voxel_downsample_first(xyz_w, voxel_m)
                chunk_clouds.append(ds)
                scan_kept += len(ds)
            print(f"    {filename}: {n_verts:,} raw verts -> {scan_kept:,} chunk-kept pts")

    merged = np.vstack(chunk_clouds).astype(np.float64, copy=False)
    gt_pts = voxel_downsample_first(merged, voxel_m)
    print(f"    Merged GT ({voxel_m * 1000:.1f} mm voxel): {len(gt_pts):,} points")
    return gt_pts, scan_names


def prepare_scene(
    scene: str,
    raw_root: Path,
    out_root: Path,
    max_dim: int,
    gt_voxel_mm: float,
    force: bool,
) -> Path:
    src_dir = find_scene_dir(raw_root, scene)
    dst_dir = out_root / scene
    meta_path = dst_dir / "meta.json"
    gt_path = dst_dir / "gt_laser_5mm.npy"

    if not force and meta_path.exists() and gt_path.exists():
        print(f"[skip] {scene}: already prepared at {dst_dir}")
        return dst_dir

    print(f"[prepare] {scene}: {src_dir} -> {dst_dir}")
    calib_dir = src_dir / "dslr_calibration_undistorted"
    img_root = src_dir / "images" / "dslr_images_undistorted"
    scan_eval_dir = src_dir / "dslr_scan_eval"

    cameras = parse_cameras_txt(calib_dir / "cameras.txt")
    points3d = parse_points3d_txt(calib_dir / "points3D.txt")
    images = parse_images_txt(calib_dir / "images.txt")
    if not images:
        raise RuntimeError(f"No images found in {calib_dir / 'images.txt'}")

    rgb_out_dir = dst_dir / "rgb"
    sparse_out_dir = dst_dir / "sparse_points"
    if force:
        if rgb_out_dir.exists():
            shutil.rmtree(rgb_out_dir)
        if sparse_out_dir.exists():
            shutil.rmtree(sparse_out_dir)
    rgb_out_dir.mkdir(parents=True, exist_ok=True)
    sparse_out_dir.mkdir(parents=True, exist_ok=True)

    # Compute resized dimensions from the first image
    first_cam = cameras[images[0]["cam_id"]]
    orig_w, orig_h = first_cam["width"], first_cam["height"]
    scale = float(max_dim) / float(max(orig_w, orig_h))
    new_w = max(16, (int(round(orig_w * scale)) // 2) * 2)
    new_h = max(16, (int(round(orig_h * scale)) // 2) * 2)
    sx = float(new_w) / float(orig_w)
    sy = float(new_h) / float(orig_h)

    fx = first_cam["fx"] * sx
    fy = first_cam["fy"] * sy
    cx = first_cam["cx"] * sx
    cy = first_cam["cy"] * sy

    (dst_dir / "calibration.txt").write_text(
        f"{fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n", encoding="utf-8"
    )

    up_vectors: list[np.ndarray] = []
    cam_centers: list[np.ndarray] = []
    total_vis_counts: list[int] = []

    with open(dst_dir / "poses.txt", "w", encoding="utf-8") as pf:
        pf.write("# frame_idx timestamp_sec image_name sharpness T_wc_cv(16 row-major floats)\n")
        for idx, item in enumerate(images):
            src_img_path = img_root / item["filename"]
            if not src_img_path.exists():
                raise FileNotFoundError(f"Missing image: {src_img_path}")
            bgr = cv2.imread(str(src_img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read image: {src_img_path}")
            if bgr.shape[1] != new_w or bgr.shape[0] != new_h:
                bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

            stem = Path(item["filename"]).stem
            out_img_rel = f"rgb/{stem}.png"
            out_img_path = dst_dir / out_img_rel
            cv2.imwrite(str(out_img_path), bgr)

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

            R_cw = qvec2rotmat(item["qvec"])
            t_cw = item["tvec"]
            R_wc = R_cw.T
            t_wc = -R_wc @ t_cw
            T_wc = np.eye(4, dtype=np.float64)
            T_wc[:3, :3] = R_wc
            T_wc[:3, 3] = t_wc

            # In CV convention (+Y down), camera up is -R_wc[:, 1]
            up_vectors.append(-R_wc[:, 1])
            cam_centers.append(t_wc)

            # Synthetic 100 s spacing keeps wide-baseline DSLR jumps below velocity/blur gates.
            ts = idx * 100.0
            flat_T = " ".join(f"{v:.8f}" for v in T_wc.ravel())
            pf.write(f"{idx} {ts:.6f} {out_img_rel} {sharpness:.2f} {flat_T}\n")

            # Collect unique visible sparse points from COLMAP points3D.txt
            seen: set[int] = set()
            filtered_pts: list[list[float]] = []
            unfiltered_pts: list[list[float]] = []
            for pid in item["vis_pids"]:
                if pid in seen or pid not in points3d:
                    continue
                seen.add(pid)
                xyz, err, track_len = points3d[pid]
                conf = min(1.0, 0.5 + 0.1 * track_len)
                row = [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(conf)]
                unfiltered_pts.append(row)
                if err < 2.5:
                    filtered_pts.append(row)

            vis_pts = filtered_pts if len(filtered_pts) >= 35 else unfiltered_pts
            total_vis_counts.append(len(vis_pts))
            arr = (
                np.array(vis_pts, dtype=np.float32)
                if vis_pts
                else np.zeros((0, 4), dtype=np.float32)
            )
            np.savetxt(sparse_out_dir / f"{stem}.txt", arr, fmt="%.6f")

    up_mean = np.mean(np.stack(up_vectors, axis=0), axis=0)
    up_norm = np.linalg.norm(up_mean)
    world_up = (up_mean / up_norm) if up_norm > 1e-8 else np.array([0.0, 0.0, 1.0])

    gt_voxel_m = gt_voxel_mm / 1000.0
    print(f"  Loading & voxel-downsampling laser scans at {gt_voxel_mm:.1f} mm...")
    gt_pts, scan_names = load_and_merge_laser_scans(scan_eval_dir, gt_voxel_m)
    np.save(gt_path, gt_pts)

    cam_centers_arr = np.stack(cam_centers, axis=0)
    meta = {
        "scene": scene,
        "source_dir": str(src_dir),
        "num_images": len(images),
        "orig_width": orig_w,
        "orig_height": orig_h,
        "width": new_w,
        "height": new_h,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "world_up": [float(v) for v in world_up],
        "cam_bbox_min": [float(v) for v in cam_centers_arr.min(axis=0)],
        "cam_bbox_max": [float(v) for v in cam_centers_arr.max(axis=0)],
        "sparse_pts_per_frame_min": int(min(total_vis_counts)),
        "sparse_pts_per_frame_med": float(np.median(total_vis_counts)),
        "sparse_pts_per_frame_max": int(max(total_vis_counts)),
        "gt_scans": scan_names,
        "gt_voxel_mm": gt_voxel_mm,
        "gt_points": int(len(gt_pts)),
        "gt_bbox_min": [float(v) for v in gt_pts.min(axis=0)] if len(gt_pts) else None,
        "gt_bbox_max": [float(v) for v in gt_pts.max(axis=0)] if len(gt_pts) else None,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  Done {scene}: {len(images)} imgs ({new_w}x{new_h}), "
        f"sparse pts/frame med={meta['sparse_pts_per_frame_med']:.0f} "
        f"(min={meta['sparse_pts_per_frame_min']}), GT={len(gt_pts):,} pts"
    )
    return dst_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare ETH3D MVS scenes for PocketScan's host pipeline runner."
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=list(DEFAULT_SCENES),
        help="ETH3D MVS scenes to prepare (default: office pipes kicker).",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help="Root directory of extracted ETH3D MVS scenes (default: data/eth3d/mvs).",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Output directory for prepared scenes (default: data/eth3d/prepared).",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=1280,
        help="Max image dimension for downscaled RGB PNGs (default: 1280).",
    )
    parser.add_argument(
        "--gt-voxel-mm",
        type=float,
        default=5.0,
        help="Voxel size in mm for downsampling aligned laser-scan GT (default: 5.0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-prepare scenes even if meta.json and gt_laser_5mm.npy already exist.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for scene in args.scenes:
        prepare_scene(
            scene=scene,
            raw_root=args.raw_root,
            out_root=args.out_root,
            max_dim=args.max_dim,
            gt_voxel_mm=args.gt_voxel_mm,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

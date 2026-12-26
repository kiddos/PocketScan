#!/usr/bin/env python3
"""Precompute real LiteRT depth/disparity caches for C++ table_scene integration tests."""

import argparse
import time
from pathlib import Path
import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)


def load_poses(poses_path: Path):
    poses = []
    for line in poses_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 20:
            continue
        poses.append((len(poses), parts[2]))
    return poses


def compute_aspect_preserving_output_size(src_w: int, src_h: int, max_w: int, max_h: int):
    s = min(max_w / float(src_w), max_h / float(src_h))
    w = int(round(src_w * s))
    h = int(round(src_h * s))
    if w > 16 and (w % 2) != 0:
        w = (w + 1) if (w + 1 <= max_w) else (w - 1)
    if h > 16 and (h % 2) != 0:
        h = (h + 1) if (h + 1 <= max_h) else (h - 1)
    return max(1, min(w, max_w)), max(1, min(h, max_h))


def letterbox_rgb_float(img: Image.Image, dst_w: int, dst_h: int):
    src_w, src_h = img.size
    s = min(dst_w / float(src_w), dst_h / float(src_h))
    aw = max(1, min(dst_w, int(round(src_w * s))))
    ah = max(1, min(dst_h, int(round(src_h * s))))
    ax = (dst_w - aw) // 2
    ay = (dst_h - ah) // 2

    resized = img.resize((aw, ah), Image.Resampling.BILINEAR)
    rgb_f = np.asarray(resized, dtype=np.float32) / 255.0

    canvas = np.empty((dst_h, dst_w, 3), dtype=np.float32)
    canvas[:, :, :] = IMAGENET_MEAN
    canvas[ay : ay + ah, ax : ax + aw, :] = rgb_f
    return canvas, float(ax), float(ay), float(aw), float(ah)


def unletterbox_disparity(
    disp_2d: np.ndarray,
    ax: float,
    ay: float,
    aw: float,
    ah: float,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    in_h, in_w = disp_2d.shape
    u = np.arange(target_w, dtype=np.float32)
    v = np.arange(target_h, dtype=np.float32)
    sx = np.clip((u + 0.5) * (aw / float(target_w)) + ax - 0.5, 0.0, float(in_w - 1))
    sy = np.clip((v + 0.5) * (ah / float(target_h)) + ay - 0.5, 0.0, float(in_h - 1))

    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, in_w - 1)
    y1 = np.minimum(y0 + 1, in_h - 1)
    fx = (sx - x0)[None, :]
    fy = (sy - y0)[:, None]

    d00 = disp_2d[y0[:, None], x0[None, :]]
    d10 = disp_2d[y0[:, None], x1[None, :]]
    d01 = disp_2d[y1[:, None], x0[None, :]]
    d11 = disp_2d[y1[:, None], x1[None, :]]

    out = (1.0 - fx) * (1.0 - fy) * d00 + fx * (1.0 - fy) * d10 + (1.0 - fx) * fy * d01 + fx * fy * d11
    return out.astype(np.float32)


def decode_moge_disparity(interp: Interpreter, out_details) -> np.ndarray:
    vec3_indices = []
    mask_idx = None
    scale_idx = None
    for i, d in enumerate(out_details):
        shape = [int(x) for x in d["shape"]]
        total = int(np.prod(shape))
        if total == 1:
            scale_idx = i
        elif len(shape) == 4 and shape[3] == 3 and shape[1] > 1 and shape[2] > 1:
            vec3_indices.append(i)
        elif len(shape) == 4 and shape[3] == 1 and shape[1] > 1 and shape[2] > 1:
            mask_idx = i

    pts_idx = vec3_indices[0]
    alt_idx = vec3_indices[1] if len(vec3_indices) >= 2 else None
    for idx in vec3_indices:
        name = out_details[idx].get("name", "")
        if "point" in name or ":0" in name:
            pts_idx = idx
            if len(vec3_indices) >= 2:
                alt_idx = vec3_indices[1] if idx == vec3_indices[0] else vec3_indices[0]
            break

    points_xyz = interp.get_tensor(out_details[pts_idx]["index"])[0].astype(np.float32)
    if alt_idx is not None:
        flat = points_xyz.reshape(-1, 3)
        step = max(1, len(flat) // 64)
        sample = flat[::step]
        finite = np.all(np.isfinite(sample), axis=1)
        sample = sample[finite]
        if len(sample) > 0:
            norms = np.linalg.norm(sample, axis=1)
            norm_err = float(np.mean(np.abs(norms - 1.0)))
            neg_z = int(np.sum(sample[:, 2] < 0.0))
            if norm_err < 0.05 and neg_z > len(sample) // 2:
                points_xyz = interp.get_tensor(out_details[alt_idx]["index"])[0].astype(np.float32)

    metric_scale = 1.0
    if scale_idx is not None:
        s_val = float(np.ravel(interp.get_tensor(out_details[scale_idx]["index"]))[0])
        if np.isfinite(s_val) and s_val > 1e-4:
            metric_scale = s_val

    z_metric = points_xyz[:, :, 2] * metric_scale
    valid = np.isfinite(z_metric) & (z_metric > 1e-3)
    if mask_idx is not None:
        mask = interp.get_tensor(out_details[mask_idx]["index"])[0, :, :, 0].astype(np.float32)
        valid &= np.isfinite(mask) & (mask > 0.5)

    disp = np.zeros_like(z_metric, dtype=np.float32)
    disp[valid] = 1.0 / z_metric[valid]
    return disp


def cache_is_complete(model_cache_dir: Path, required_indices) -> bool:
    manifest_path = model_cache_dir / "manifest.txt"
    if not manifest_path.exists():
        return False
    found = {}
    for line in manifest_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            found[int(parts[0])] = model_cache_dir / parts[4]
    for idx in required_indices:
        if idx not in found or not found[idx].exists():
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/table_scene")
    parser.add_argument("--models-dir", default="app/src/main/assets/models")
    parser.add_argument("--cache-dir", default="build-host/test_depth_cache/table_scene")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    cache_dir = Path(args.cache_dir)

    poses = load_poses(data_dir / "poses.txt")
    if not poses:
        raise RuntimeError(f"No poses found in {data_dir / 'poses.txt'}")
    n_poses = len(poses)

    stride20 = max(1, n_poses // 20)
    stride10 = max(1, n_poses // 10)
    da2_indices = sorted(
        set(
            list(range(0, n_poses, stride20))
            + [0, 1]
            + [0, 2, 4, 6, 8, 10, 12, 14]
            + [0, 40, 80]
            + list(range(0, n_poses, stride10))[:10]
        )
    )
    da2_indices = [i for i in da2_indices if i < n_poses]
    multi_model_indices = [i for i in [0, 40, 80] if i < n_poses]

    model_specs = [
        ("da2_336", "depth_anything_v2_small_336_fp16.tflite", da2_indices),
        ("distill_any_depth_336", "distill_any_depth_small_336_fp16.tflite", multi_model_indices),
        ("moge_2_vits", "moge_2_vits_normal.tflite", multi_model_indices),
    ]

    for model_key, model_filename, req_indices in model_specs:
        model_path = models_dir / model_filename
        if not model_path.exists():
            print(f"[skip] Missing model {model_path}")
            continue

        model_cache_dir = cache_dir / model_key
        if not args.force and cache_is_complete(model_cache_dir, req_indices):
            print(f"[cached] {model_key}: {len(req_indices)} poses already cached in {model_cache_dir}")
            continue

        model_cache_dir.mkdir(parents=True, exist_ok=True)
        interp = Interpreter(model_path=str(model_path), num_threads=args.threads)
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_details = interp.get_output_details()
        in_shape = [int(x) for x in in_det["shape"]]
        is_nchw = (in_shape[1] == 3 and in_shape[3] != 3)
        in_h, in_w = (in_shape[2], in_shape[3]) if is_nchw else (in_shape[1], in_shape[2])

        manifest_lines = []
        times_ms = []
        for pose_idx in req_indices:
            _, rel_rgb_path = poses[pose_idx]
            img = Image.open(data_dir / rel_rgb_path).convert("RGB")
            src_w, src_h = img.size
            canvas_nhwc, ax, ay, aw, ah = letterbox_rgb_float(img, in_w, in_h)

            if is_nchw:
                inp = np.transpose(canvas_nhwc, (2, 0, 1))[None, ...].astype(np.float32)
            else:
                inp = canvas_nhwc[None, ...].astype(np.float32)

            t0 = time.perf_counter()
            interp.set_tensor(in_det["index"], inp)
            interp.invoke()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)

            if len(out_details) == 1:
                raw = np.squeeze(interp.get_tensor(out_details[0]["index"])).astype(np.float32)
                raw = np.where(np.isfinite(raw) & (raw >= 0.0), raw, 0.0)
            else:
                raw = decode_moge_disparity(interp, out_details)

            out_h, out_w = raw.shape
            target_w, target_h = compute_aspect_preserving_output_size(src_w, src_h, out_w, out_h)
            disp_out = unletterbox_disparity(
                raw,
                ax * (out_w / float(in_w)),
                ay * (out_h / float(in_h)),
                aw * (out_w / float(in_w)),
                ah * (out_h / float(in_h)),
                target_w,
                target_h,
            )

            disp_fname = f"pose_{pose_idx:04d}_disp.bin"
            disp_out.tofile(model_cache_dir / disp_fname)
            manifest_lines.append(f"{pose_idx} {rel_rgb_path} {target_w} {target_h} {disp_fname}")

        (model_cache_dir / "manifest.txt").write_text("\n".join(manifest_lines) + "\n")
        print(
            f"[ok] {model_key}: inferred {len(req_indices)} frames in "
            f"{sum(times_ms)/1000.0:.2f}s (mean={np.mean(times_ms):.1f}ms) -> {model_cache_dir}"
        )


if __name__ == "__main__":
    main()

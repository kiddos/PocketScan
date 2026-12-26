import argparse
import time
from pathlib import Path
import numpy as np
from ai_edge_litert.interpreter import Interpreter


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--direct-depth", action="store_true", help="Invert direct-depth output (1/z) to disparity.")
    args = parser.parse_args()

    model_lower = Path(args.model).name.lower()
    is_direct_depth = args.direct_depth or ("da3" in model_lower) or ("depth_anything_3" in model_lower)

    cache_dir = Path(args.cache_dir)
    manifest_path = cache_dir / "manifest.txt"
    rows = [line.strip().split() for line in manifest_path.read_text().splitlines() if line.strip()]

    interp = Interpreter(model_path=args.model, num_threads=args.threads)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_details = interp.get_output_details()
    in_shape = [int(x) for x in in_det["shape"]]
    is_nchw = (in_shape[1] == 3 and in_shape[3] != 3)
    in_h, in_w = (in_shape[2], in_shape[3]) if is_nchw else (in_shape[1], in_shape[2])
    print(
        f"Loaded {args.model}: input={in_det['shape']} {in_det['dtype']} "
        f"({'NCHW' if is_nchw else 'NHWC'}), outputs={len(out_details)}"
    )

    times_ms = []
    for row in rows:
        k = int(row[0])
        in_path = cache_dir / f"kf_{k:04d}_in.bin"
        out_path = cache_dir / f"kf_{k:04d}_out.bin"
        inp = np.fromfile(in_path, dtype=np.float32).reshape(1, in_h, in_w, 3)
        if is_nchw:
            inp = np.transpose(inp, (0, 3, 1, 2)).astype(np.float32)
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], inp)
        interp.invoke()
        if len(out_details) == 1:
            raw = np.squeeze(interp.get_tensor(out_details[0]["index"])).astype(np.float32)
            if is_direct_depth:
                raw = np.where(np.isfinite(raw) & (raw > 1e-3), 1.0 / raw, 0.0)
            else:
                raw = np.where(np.isfinite(raw) & (raw >= 0.0), raw, 0.0)
        else:
            raw = decode_moge_disparity(interp, out_details)
        dt = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt)
        raw.astype(np.float32).ravel().tofile(out_path)

    print(
        f"Ran {len(rows)} keyframes through {Path(args.model).name}: "
        f"mean={np.mean(times_ms):.1f} ms, median={np.median(times_ms):.1f} ms, "
        f"total={np.sum(times_ms)/1000:.2f} s"
    )


if __name__ == "__main__":
    main()

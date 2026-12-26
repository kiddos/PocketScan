#!/usr/bin/env python3
"""Export apple/DepthPro2-S to an NHWC LiteRT/TFLite model.

Matches PocketScan's DepthEstimator contract:
  - Input:  [1, H, W, 3] float32 NHWC, RGB in [0, 1] (ImageNet normalization baked in)
  - Output: [1, H, W, 1] float32, positive focal-normalized inverse depth (disparity)

Usage:
  uv run --with "depth_pro_2 @ git+https://github.com/apple-aiml-research/ml-depth-pro-2.git" \
    --with litert-torch --with torch --with timm --with ai-edge-litert --with safetensors \
    python3 scripts/export_depth_pro_2.py \
    --size 512 \
    --output app/src/main/assets/models/depth_pro_2_small_512.tflite
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import litert_torch
import numpy as np
import torch
import torch.nn as nn
from ai_edge_litert.interpreter import Interpreter
from depth_pro_2 import DepthPro2
from PIL import Image


class DepthPro2NhwcWrapper(nn.Module):
    """Wraps apple/DepthPro2-S with NHWC [0, 1] input and baked-in ImageNet normalization."""

    def __init__(self, model: DepthPro2):
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        x_nchw = x_nhwc.permute(0, 3, 1, 2)
        x_norm = (x_nchw - self.mean) / self.std
        inv_depth = self.model.forward(x_norm)  # [1, 1, H, W]
        return inv_depth.permute(0, 2, 3, 1)  # [1, H, W, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export apple/DepthPro2-S to LiteRT/TFLite.")
    parser.add_argument(
        "--repo-id",
        default="apple/DepthPro2-S",
        help="Hugging Face repo ID",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Square input resolution (must be a multiple of 32, e.g. 512)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("app/src/main/assets/models/depth_pro_2_small_512.tflite"),
        help="Output .tflite file path",
    )
    args = parser.parse_args()

    if args.size % 32 != 0:
        raise ValueError(f"--size must be a multiple of 32 (got {args.size})")

    print(f"Loading {args.repo_id}...")
    hf_model = DepthPro2.from_pretrained(args.repo_id, precision=torch.float32).eval()
    wrapper = DepthPro2NhwcWrapper(hf_model).eval()

    phone_imgs = sorted(Path("data/phone/rgb").glob("*.png"))
    if phone_imgs:
        img = Image.open(phone_imgs[0]).convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
        sample_np = (np.asarray(img, dtype=np.float32) / 255.0)[None]
    else:
        rng = np.random.RandomState(42)
        sample_np = rng.rand(1, args.size, args.size, 3).astype(np.float32)
    sample_pt = torch.from_numpy(sample_np)

    with torch.no_grad():
        ref_out = wrapper(sample_pt).numpy()
    print(f"PyTorch output: shape={ref_out.shape}, min={ref_out.min():.4f}, max={ref_out.max():.4f}")

    print(f"Converting {args.repo_id} via litert_torch at {args.size}x{args.size}...")
    edge_model = litert_torch.convert(wrapper, (sample_pt,))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    edge_model.export(str(args.output))

    it = Interpreter(model_path=str(args.output), num_threads=4)
    it.allocate_tensors()
    in_det = it.get_input_details()[0]
    out_det = it.get_output_details()[0]
    ops = Counter(d["op_name"] for d in it._get_ops_details())
    forbidden_ops = {op: ops[op] for op in ("SELECT_V2", "GATHER_ND", "BROADCAST_TO") if ops[op] > 0}

    it.set_tensor(in_det["index"], sample_np)
    t0 = time.perf_counter()
    it.invoke()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    tfl_out = it.get_tensor(out_det["index"])

    corr_pt = float(np.corrcoef(ref_out.ravel(), tfl_out.ravel())[0, 1])
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(
        f"Saved {args.output}: {size_mb:.2f} MiB, ops={sum(ops.values())} (unique={len(ops)}), "
        f"forbidden={forbidden_ops}, in={list(in_det['shape'])} {in_det['dtype'].__name__}, "
        f"out={list(out_det['shape'])} {out_det['dtype'].__name__}, "
        f"corr_vs_pt={corr_pt:.6f}, cpu_4t={dt_ms:.1f} ms"
    )
    if not np.all(np.isfinite(tfl_out)):
        raise RuntimeError("Non-finite values in TFLite output!")
    if corr_pt < 0.99:
        raise RuntimeError(f"Correlation too low: {corr_pt:.6f}")

    # Check polarity vs DA2-518 if available
    da2_path = Path("app/src/main/assets/models/depth_anything_v2_small_fp16.tflite")
    if da2_path.exists() and phone_imgs:
        it2 = Interpreter(model_path=str(da2_path), num_threads=4)
        it2.allocate_tensors()
        in2 = it2.get_input_details()[0]
        out2 = it2.get_output_details()[0]
        img2 = Image.open(phone_imgs[0]).convert("RGB").resize((518, 518), Image.Resampling.BILINEAR)
        it2.set_tensor(in2["index"], (np.asarray(img2, dtype=np.float32) / 255.0)[None])
        it2.invoke()
        da2_out = np.squeeze(it2.get_tensor(out2["index"])).astype(np.float32)
        da2_rs = np.asarray(Image.fromarray(da2_out).resize((args.size, args.size), Image.Resampling.BILINEAR))
        corr_da2 = float(np.corrcoef(tfl_out.ravel(), da2_rs.ravel())[0, 1])
        print(f"Polarity check vs da2_518: corr={corr_da2:.4f} (positive = disparity)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export xingyang1/Distill-Any-Depth-Small-hf to an NHWC FP16 TFLite/LiteRT model.

Matches PocketScan's Depth Anything V2 Small `.tflite` contract:
  - Input:  [1, H, W, 3] float32 NHWC, RGB in [0, 1] (ImageNet normalization baked in)
  - Output: [1, H, W, 1] float32, positive affine-invariant inverse depth (disparity)

Usage:
  uv run --with litert-torch --with torch --with transformers --with ai-edge-litert \
      python3 scripts/export_distill_any_depth.py \
      --size 336 \
      --output app/src/main/assets/models/distill_any_depth_small_336_fp16.tflite
"""

import argparse
from pathlib import Path

import litert_torch
import numpy as np
import torch
import torch.nn as nn
from ai_edge_litert.interpreter import Interpreter
from transformers import AutoModelForDepthEstimation


class DistillAnyDepthNhwcWrapper(nn.Module):
    """Wraps Hugging Face DepthAnythingForDepthEstimation with NHWC [0, 1] input
    and baked-in ImageNet normalization to match DepthEstimator's TFLite contract."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        # [1, H, W, 3] -> [1, 3, H, W] and apply ImageNet normalization
        x_nchw = x_nhwc.permute(0, 3, 1, 2)
        x_norm = (x_nchw - self.mean) / self.std
        pred = self.model(pixel_values=x_norm).predicted_depth  # [1, H, W]
        return pred.unsqueeze(-1)  # [1, H, W, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Distill-Any-Depth Small to TFLite FP16.")
    parser.add_argument(
        "--model-id",
        default="xingyang1/Distill-Any-Depth-Small-hf",
        help="Hugging Face model repository ID",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=336,
        help="Square input resolution (must be a multiple of 14, e.g. 252, 336, 518)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("app/src/main/assets/models/distill_any_depth_small_336_fp16.tflite"),
        help="Output .tflite file path",
    )
    args = parser.parse_args()

    if args.size % 14 != 0:
        raise ValueError(f"--size must be a multiple of 14 (got {args.size})")

    print(f"Loading {args.model_id}...")
    hf_model = AutoModelForDepthEstimation.from_pretrained(args.model_id)
    hf_model.eval()

    wrapper = DistillAnyDepthNhwcWrapper(hf_model).eval()
    sample_input = torch.rand(1, args.size, args.size, 3, dtype=torch.float32)

    with torch.no_grad():
        ref_out = wrapper(sample_input).numpy()

    print(f"Converting to LiteRT/TFLite at {args.size}x{args.size}...")
    edge_model = litert_torch.convert(wrapper, (sample_input,))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    edge_model.export(str(args.output))
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved {args.output} ({size_mb:.1f} MB)")

    # Verify exported TFLite numerically against PyTorch reference and check XNNPACK speed
    import time

    it = Interpreter(model_path=str(args.output), num_threads=4)
    it.allocate_tensors()
    in_det = it.get_input_details()[0]
    out_det = it.get_output_details()[0]
    print(f"TFLite input:  {in_det['name']} {in_det['shape']} {in_det['dtype']}")
    print(f"TFLite output: {out_det['name']} {out_det['shape']} {out_det['dtype']}")

    it.set_tensor(in_det["index"], sample_input.numpy())
    t0 = time.perf_counter()
    it.invoke()
    t1 = time.perf_counter()
    tfl_out = it.get_tensor(out_det["index"])
    corr = float(np.corrcoef(ref_out.ravel(), tfl_out.ravel())[0, 1])
    max_diff = float(np.max(np.abs(ref_out - tfl_out)))
    print(f"Verification vs PyTorch: corr={corr:.6f}, max_abs_diff={max_diff:.6f}, invoke={(t1 - t0)*1000:.1f} ms")


if __name__ == "__main__":
    main()

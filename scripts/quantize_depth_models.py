#!/usr/bin/env python3
"""Export & quantize PocketScan depth models to dynamic-range INT8 (W8A32).

Targets:
  - depth_anything_v2_small_336  (depth-anything/Depth-Anything-V2-Small-hf @ 336x336)
  - depth_anything_v2_small_518  (depth-anything/Depth-Anything-V2-Small-hf @ 518x518)
  - distill_any_depth_small_336  (xingyang1/Distill-Any-Depth-Small-hf @ 336x336)

Each exported model preserves PocketScan's exact DepthEstimator contract:
  - Input:  [1, H, W, 3] float32 NHWC, RGB in [0, 1] (ImageNet normalization baked in)
  - Output: [1, H, W, 1] float32, positive affine-invariant inverse depth (disparity)
  - Weights: channelwise INT8 with dynamic INT8 compute and float32 activations
    (litert_quantizer.recipe.dynamic_wi8_afp32)

Usage:
  uv run --with litert-torch --with litert-quantizer --with torch --with transformers --with ai-edge-litert \
      python3 scripts/quantize_depth_models.py --output-dir build-host/quantized_models
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import litert_quantizer
import litert_torch
import numpy as np
import torch
import torch.nn as nn
from ai_edge_litert.interpreter import Interpreter
from litert_quantizer import recipe
from transformers import AutoConfig, AutoModelForDepthEstimation
from transformers.models.dinov2 import modeling_dinov2

# Dinov2Backbone unconditionally calls create_bidirectional_mask(..., attention_mask=None),
# which emits aten.where(all_true, 0.0, -inf) -> SELECT_V2(-inf) -> 12x ADD.
# Since dense image patches have no padding mask, returning None is mathematically
# identical and eliminates -inf from the exported graph for Mali OpenCL FP16.
modeling_dinov2.create_bidirectional_mask = lambda *args, **kwargs: None


class DepthNhwcWrapper(nn.Module):
    """Wraps Hugging Face DepthAnythingForDepthEstimation with NHWC [0, 1] input
    and baked-in ImageNet normalization to match DepthEstimator's TFLite contract.

    Also pre-bakes DINOv2 position_embeddings to the fixed export resolution so
    litert-torch does not emit GPU-unsupported GATHER_ND / BROADCAST_TO ops from
    bicubic positional interpolation at inference time.
    """

    def __init__(self, model: nn.Module, size: int):
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )
        # Pre-bake interpolated position embeddings for fixed (size, size) so
        # Dinov2Embeddings takes the fast constant-add path (no bicubic GATHER_ND).
        emb = getattr(getattr(model, "backbone", None), "embeddings", None)
        if emb is not None and hasattr(emb, "position_embeddings") and hasattr(emb, "interpolate_pos_encoding"):
            with torch.no_grad():
                patch_size = int(model.config.backbone_config.patch_size)
                n_patches = (size // patch_size) ** 2
                dim = emb.position_embeddings.shape[-1]
                dummy_tokens = torch.zeros(1, n_patches + 1, dim, dtype=emb.position_embeddings.dtype)
                baked = emb.interpolate_pos_encoding(dummy_tokens, size, size)
                emb.position_embeddings = nn.Parameter(baked.detach().clone())
                if hasattr(emb, "config"):
                    emb.config.image_size = size

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        x_nchw = x_nhwc.permute(0, 3, 1, 2)
        x_norm = (x_nchw - self.mean) / self.std
        pred = self.model(pixel_values=x_norm).predicted_depth  # [1, H, W]
        return pred.unsqueeze(-1)  # [1, H, W, 1]


TARGETS = {
    "da2_336": {
        "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
        "size": 336,
        "filename": "depth_anything_v2_small_336_fp16.tflite",
    },
    "da2_518": {
        "model_id": "depth-anything/Depth-Anything-V2-Small-hf",
        "size": 518,
        "filename": "depth_anything_v2_small_fp16.tflite",
    },
    "distill_336": {
        "model_id": "xingyang1/Distill-Any-Depth-Small-hf",
        "size": 336,
        "filename": "distill_any_depth_small_336_fp16.tflite",
    },
}


def quantize_fp32_tflite(fp32_path: Path, out_path: Path, mode: str) -> None:
    if mode == "fp32":
        import shutil
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp32_path, out_path)
        return
    q = litert_quantizer.Quantizer(str(fp32_path))
    if mode == "dynamic_int8":
        q.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    else:
        q.load_quantization_recipe(recipe.weight_only_wi8_afp32())
    res = q.quantize()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res.export_model(str(out_path), overwrite=True)


def verify_model(
    quant_path: Path,
    ref_out: np.ndarray,
    sample_input_np: np.ndarray,
    orig_tflite_path: Path | None,
) -> None:
    it = Interpreter(model_path=str(quant_path), num_threads=4, experimental_preserve_all_tensors=True)
    it.allocate_tensors()

    # Check graph ops for GPU-hostile / -inf patterns
    from collections import Counter
    ops = Counter(d["op_name"] for d in it._get_ops_details())
    forbidden_ops = {op: ops[op] for op in ("SELECT_V2", "GATHER_ND", "BROADCAST_TO") if ops[op] > 0}
    if forbidden_ops:
        raise RuntimeError(f"{quant_path.name} contains GPU-hostile ops: {forbidden_ops}")

    in_det = it.get_input_details()[0]
    out_det = it.get_output_details()[0]
    it.set_tensor(in_det["index"], sample_input_np)
    t0 = time.perf_counter()
    it.invoke()
    t1 = time.perf_counter()
    q_out = it.get_tensor(out_det["index"])

    non_finite_tensors = []
    for t in it.get_tensor_details():
        if t["dtype"] in (np.float32, np.float16):
            try:
                arr = it.get_tensor(t["index"])
                if not np.all(np.isfinite(arr)):
                    non_finite_tensors.append(t["name"])
            except Exception:
                pass
    if non_finite_tensors:
        raise RuntimeError(f"{quant_path.name} contains non-finite tensors (e.g. -inf): {non_finite_tensors[:5]}")

    corr_pt = float(np.corrcoef(ref_out.ravel(), q_out.ravel())[0, 1])
    size_mb = quant_path.stat().st_size / (1024 * 1024)
    msg = (
        f"  {quant_path.name}: {size_mb:.1f} MB, ops={sum(ops.values())} (0 SELECT_V2/GATHER_ND/BROADCAST_TO, 0 inf), "
        f"in={list(in_det['shape'])} {in_det['dtype'].__name__}, "
        f"out={list(out_det['shape'])} {out_det['dtype'].__name__}, "
        f"corr_vs_pt={corr_pt:.6f}, cpu_4t={(t1 - t0)*1000:.1f} ms"
    )
    if orig_tflite_path is not None and orig_tflite_path.exists():
        it0 = Interpreter(model_path=str(orig_tflite_path), num_threads=4)
        it0.allocate_tensors()
        it0.set_tensor(it0.get_input_details()[0]["index"], sample_input_np)
        t2 = time.perf_counter()
        it0.invoke()
        t3 = time.perf_counter()
        o_out = it0.get_tensor(it0.get_output_details()[0]["index"])
        corr_orig = float(np.corrcoef(o_out.ravel(), q_out.ravel())[0, 1])
        orig_mb = orig_tflite_path.stat().st_size / (1024 * 1024)
        msg += f" | vs_orig({orig_mb:.1f} MB, {(t3 - t2)*1000:.1f} ms): corr={corr_orig:.6f}"
    print(msg)
    if corr_pt < 0.99:
        raise RuntimeError(f"{quant_path.name} correlation too low: {corr_pt:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and quantize PocketScan depth models to dynamic INT8.")
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=list(TARGETS.keys()),
        default=list(TARGETS.keys()),
        help="Subset of targets to quantize",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build-host/quantized_models"),
        help="Directory to write quantized .tflite models",
    )
    parser.add_argument(
        "--orig-assets-dir",
        type=Path,
        default=Path("app/src/main/assets/models"),
        help="Directory containing existing FP16/FP32 models for comparison",
    )
    parser.add_argument(
        "--mode",
        choices=["fp32", "weight_only_int8", "dynamic_int8"],
        default="fp32",
        help="Export/quantization mode (fp32 recommended for Mali/LiteRT_GPU compatibility)",
    )
    args = parser.parse_args()

    loaded_models: dict[str, nn.Module] = {}
    with tempfile.TemporaryDirectory(prefix="pocketscan_quant_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for key in args.targets:
            spec = TARGETS[key]
            model_id = spec["model_id"]
            size = int(spec["size"])
            out_path = args.output_dir / spec["filename"]
            orig_path = args.orig_assets_dir / spec["filename"]

            print(f"\n=== [{key}] {model_id} @ {size}x{size} -> {out_path} ===")
            # Always load a fresh model copy so pre-baked position_embeddings don't mutate another target's size.
            # Set eager attention on BOTH outer DepthAnythingConfig and inner backbone_config so Dinov2Attention
            # does not emit SDPA's SELECT_V2(-inf) mask op which corrupts Mali OpenCL FP16.
            print(f"Loading HF model {model_id} (backbone attn_implementation=eager)...")
            cfg = AutoConfig.from_pretrained(model_id)
            cfg._attn_implementation = "eager"
            if hasattr(cfg, "backbone_config") and cfg.backbone_config is not None:
                cfg.backbone_config._attn_implementation = "eager"
            hf_model = AutoModelForDepthEstimation.from_pretrained(model_id, config=cfg)
            hf_model.eval()

            wrapper = DepthNhwcWrapper(hf_model, size=size).eval()
            real_img_path = Path("data/office/rgb/frame_0001.png")
            if real_img_path.exists():
                from PIL import Image
                img = Image.open(real_img_path).convert("RGB").resize((size, size))
                sample_np = (np.asarray(img, dtype=np.float32) / 255.0)[None]
            else:
                rng = np.random.RandomState(42)
                sample_np = rng.rand(1, size, size, 3).astype(np.float32)
            sample_pt = torch.from_numpy(sample_np)
            with torch.no_grad():
                ref_out = wrapper(sample_pt).numpy()

            fp32_tflite = tmp_path / f"{key}_fp32.tflite"
            print(f"Exporting GPU-friendly FP32 graph via litert-torch at {size}x{size}...")
            edge_model = litert_torch.convert(wrapper, (sample_pt,))
            edge_model.export(str(fp32_tflite))
            print(f"Applying mode={args.mode} to {fp32_tflite.name} ({fp32_tflite.stat().st_size/1e6:.1f} MB)...")
            quantize_fp32_tflite(fp32_tflite, out_path, args.mode)

            verify_model(out_path, ref_out, sample_np, orig_path)


if __name__ == "__main__":
    main()

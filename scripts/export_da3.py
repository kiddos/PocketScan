#!/usr/bin/env python3
"""Export depth-anything/DA3-SMALL to an NHWC FP32 LiteRT/TFLite model.

Matches PocketScan's DepthEstimator contract for direct-depth DA3 models:
  - Input:  [1, H, W, 3] float32 NHWC, RGB in [0, 1] (ImageNet normalization baked in)
  - Output: [1, H, W, 1] float32, positive direct depth (larger = farther)

Both DepthEstimator (C++) and scripts/benchmark/run_tflite_batch.py automatically
invert direct depth (1/z) to disparity when "da3" appears in the model filename.

Usage:
  uv run --with "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git" \
    --with litert-torch --with torch --with einops --with omegaconf \
    --with safetensors --with huggingface_hub --with ai-edge-litert \
    python3 scripts/export_da3.py \
    --size 504 \
    --output app/src/main/assets/models/da3_small_504.tflite
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Compatibility shim: PyTorch 2.16+ removed torch.jit.script, which
# depth_anything_3.utils.geometry imports as a decorator.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)

import litert_torch
from ai_edge_litert.interpreter import Interpreter
from depth_anything_3.api import DepthAnything3
from depth_anything_3.model.dinov2.layers.rope import RotaryPositionEmbedding2D
from PIL import Image


def _patch_dino_for_static_export(da3_net: nn.Module, size: int) -> None:
    """Patches DA3-SMALL for static single-view FP32 LiteRT GPU export with 0 hostile ops:
    1. Pre-bakes DinoV2 pos_embed to fixed (size, size) (eliminates GATHER_ND / BROADCAST_TO).
    2. Patches RotaryPositionEmbedding2D to avoid data-dependent int(positions.max()).
    3. Replaces in-place `x[:, :, 0] = cam_token` with `torch.cat` (eliminates SELECT_V2).
    4. Pre-bakes DualDPT._add_pos_embed UV positional grids (eliminates BROADCAST_TO).
    """
    dino = da3_net.backbone.pretrained
    patch_size = int(dino.patch_size)
    max_pos = (size // patch_size) + 1

    # 1. Pre-bake DinoV2 pos_embed for fixed (size, size)
    with torch.no_grad():
        n_patches = (size // patch_size) ** 2
        dim = dino.pos_embed.shape[-1]
        dummy = torch.zeros(1, n_patches + 1, dim, dtype=dino.pos_embed.dtype, device=dino.pos_embed.device)
        baked_pe = dino.interpolate_pos_encoding(dummy, size, size)
        dino.pos_embed = nn.Parameter(baked_pe.detach().clone())

    # 2. Avoid data-dependent max(positions) in RotaryPositionEmbedding2D
    for m in da3_net.modules():
        if isinstance(m, RotaryPositionEmbedding2D):
            def _make_static_forward(rope_mod: RotaryPositionEmbedding2D):
                def _static_forward(tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
                    feature_dim = tokens.size(-1) // 2
                    cos_comp, sin_comp = rope_mod._compute_frequency_components(
                        feature_dim, max_pos, tokens.device, tokens.dtype
                    )
                    pos_y = positions[..., 0]
                    pos_x = positions[..., 1]
                    v_feat, h_feat = tokens.chunk(2, dim=-1)
                    v_feat = rope_mod._apply_1d_rope(v_feat, pos_y, cos_comp, sin_comp)
                    h_feat = rope_mod._apply_1d_rope(h_feat, pos_x, cos_comp, sin_comp)
                    return torch.cat((v_feat, h_feat), dim=-1)

                return _static_forward

            m.forward = _make_static_forward(m)

    # 3. Replace in-place x[:, :, 0] = cam_token (emits SELECT_V2) with torch.cat
    def _static_get_intermediate(x, n=1, export_feat_layers=[], **kwargs):
        B, S, _, H, W = x.shape
        x = dino.prepare_tokens_with_masks(x)
        output, total_block_len, aux_output = [], len(dino.blocks), []
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        pos, pos_nodiff = dino._prepare_rope(B, S, H, W, x.device)

        for i, blk in enumerate(dino.blocks):
            if i < dino.rope_start or dino.rope is None:
                g_pos, l_pos = None, None
            else:
                g_pos = pos_nodiff
                l_pos = pos

            if dino.alt_start != -1 and i == dino.alt_start:
                ref_token = dino.camera_token[:, :1].expand(B, -1, -1)
                if S > 1:
                    src_token = dino.camera_token[:, 1:].expand(B, S - 1, -1)
                    cam_token = torch.cat([ref_token, src_token], dim=1)
                else:
                    cam_token = ref_token
                x = torch.cat([cam_token.unsqueeze(2), x[:, :, 1:, :]], dim=2)

            if dino.alt_start != -1 and i >= dino.alt_start and i % 2 == 1:
                x = dino.process_attention(
                    x, blk, "global", pos=g_pos, attn_mask=kwargs.get("attn_mask", None)
                )
            else:
                x = dino.process_attention(x, blk, "local", pos=l_pos)
                local_x = x

            if i in blocks_to_take:
                out_x = torch.cat([local_x, x], dim=-1) if dino.cat_token else x
                output.append((out_x[:, :, 0], out_x))
            if i in export_feat_layers:
                aux_output.append(x)
        return output, aux_output

    dino._get_intermediate_layers_not_chunked = _static_get_intermediate

    # 4. Pre-bake DualDPT._add_pos_embed UV grids (eliminates BROADCAST_TO)
    head = da3_net.head
    orig_add_pos_embed = head._add_pos_embed
    pe_cache: dict[tuple[int, int, int, int, int, float], str] = {}

    def _static_add_pos_embed(x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        pw, ph, c = int(x.shape[-1]), int(x.shape[-2]), int(x.shape[1])
        key = (c, ph, pw, int(W), int(H), float(ratio))
        buf_name = pe_cache.get(key)
        if buf_name is None:
            buf_name = f"_baked_uv_pe_{len(pe_cache)}"
            with torch.no_grad():
                zeros = torch.zeros(1, c, ph, pw, dtype=x.dtype, device=x.device)
                pe = orig_add_pos_embed(zeros, W, H, ratio=ratio).contiguous()
            head.register_buffer(buf_name, pe)
            pe_cache[key] = buf_name
        return x + getattr(head, buf_name)

    head._add_pos_embed = _static_add_pos_embed


class Da3NhwcWrapper(nn.Module):
    """Wraps DepthAnything3Net single-view depth branch with NHWC [0, 1] input
    and baked-in ImageNet normalization. Returns only direct depth [1, H, W, 1].
    """

    def __init__(self, da3_net: nn.Module):
        super().__init__()
        self.da3_net = da3_net
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        x_nchw = x_nhwc.permute(0, 3, 1, 2)
        x_norm = (x_nchw - self.mean) / self.std  # [1, 3, H, W]
        _, _, h, w = x_norm.shape
        x_5d = x_norm.unsqueeze(1)  # [1, 1, 3, H, W]
        feats, _ = self.da3_net.backbone(
            x_5d,
            cam_token=None,
            export_feat_layers=[],
            ref_view_strategy="saddle_balanced",
        )
        out = self.da3_net._process_depth_head(feats, h, w)
        depth = out["depth"]  # [1, 1, H, W] direct depth (positive, larger = farther)
        return depth[:, 0].unsqueeze(-1)  # [1, H, W, 1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export depth-anything/DA3-SMALL to LiteRT/TFLite.")
    parser.add_argument(
        "--repo-id",
        default="depth-anything/DA3-SMALL",
        help="Hugging Face repo ID",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=504,
        help="Square input resolution (must be a multiple of 14, e.g. 504)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("app/src/main/assets/models/da3_small_504.tflite"),
        help="Output .tflite file path",
    )
    args = parser.parse_args()

    if args.size % 14 != 0:
        raise ValueError(f"--size must be a multiple of 14 (got {args.size})")

    print(f"Loading {args.repo_id}...")
    hf_model = DepthAnything3.from_pretrained(args.repo_id).eval()
    _patch_dino_for_static_export(hf_model.model, size=args.size)
    wrapper = Da3NhwcWrapper(hf_model.model).eval()

    phone_imgs = sorted(Path("data/video/phone/rgb").glob("*.png"))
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
    out_details = it.get_output_details()
    out_det = out_details[0]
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
        f"forbidden={forbidden_ops}, outputs={len(out_details)}, "
        f"in={list(in_det['shape'])} {in_det['dtype'].__name__}, "
        f"out={list(out_det['shape'])} {out_det['dtype'].__name__}, "
        f"corr_vs_pt={corr_pt:.6f}, cpu_4t={dt_ms:.1f} ms"
    )
    if not np.all(np.isfinite(tfl_out)):
        raise RuntimeError("Non-finite values in TFLite output!")
    if forbidden_ops:
        raise RuntimeError(f"GPU-hostile ops remain in exported graph: {forbidden_ops}")
    if corr_pt < 0.99:
        raise RuntimeError(f"Correlation too low: {corr_pt:.6f}")

    # Check polarity vs DA2-518 if available (invert direct depth -> disparity first)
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
        tfl_disp = 1.0 / np.clip(np.squeeze(tfl_out).astype(np.float32), 1e-3, None)
        corr_da2 = float(np.corrcoef(tfl_disp.ravel(), da2_rs.ravel())[0, 1])
        print(f"Polarity check (1/z) vs da2_518: corr={corr_da2:.4f} (positive = valid direct depth)")


if __name__ == "__main__":
    main()

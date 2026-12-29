# Depth Models (`app/src/main/assets/models/`)

The `.tflite` depth estimation models bundled into the Android APK live in `app/src/main/assets/models/` (gitignored). They are obtained either by downloading prebuilt LiteRT/TFLite artifacts or by exporting Hugging Face checkpoints with `litert-torch`.

---

## 1. Current Model Inventory

Inspected directly with `ai_edge_litert.interpreter.Interpreter`:

| File | Size | `DepthModelType` | Input Tensor | Output Tensor(s) | Ops (unique) | Tensor Precision | Source / Generation |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| `depth_anything_v2_small_fp16.tflite` | 94.34 MiB | `DEPTH_ANYTHING_V2_SMALL` *(default)* | `image` `[1, 518, 518, 3]` `float32` (NHWC) | `depth_estimates` `[1, 518, 518, 1]` `float32` | 599 (19) | **FP32** (814 `float32` + 20 `int32`) | Downloaded by `scripts/setup_native_deps.sh` (Qualcomm AI Hub v0.65.0) or exported via `scripts/quantize_depth_models.py --targets da2_518` |
| `distill_any_depth_small_fp16.tflite` | 94.78 MiB | `DISTILL_ANY_DEPTH_SMALL` | `serving_default_args_0` `[1, 518, 518, 3]` `float32` (NHWC) | `serving_default_output_0_output` `[1, 518, 518, 1]` `float32` | 752 (18) | **FP32** (992 `float32` + 24 `int32`) | Exported from `xingyang1/Distill-Any-Depth-Small-hf` via `scripts/quantize_depth_models.py --targets distill_518` |
| `moge_2_vits_normal.tflite` | 129.98 MiB | `MOGE_2_VITS` | `serving_default_args_0:0` `[1, 3, 448, 448]` `float32` (NCHW) | `StatefulPartitionedCall:0` `[1, 448, 448, 3]` (points), `:1` `[1, 448, 448, 3]` (normals), `:2` `[1, 448, 448, 1]` (mask), `:3` `[1, 1, 1, 1]` (scale) | 836 (23) | **FP32** (1158 `float32` + 32 `int32`) | Downloaded by `scripts/setup_native_deps.sh` (`litert-community/MoGe-2-LiteRT`) |
| `depth_pro_2_small_512.tflite` | 92.88 MiB | `DEPTH_PRO_2_SMALL` | `serving_default_x_nhwc` `[1, 512, 512, 3]` `float32` (NHWC) | `StatefulPartitionedCall` `[1, 512, 512, 1]` `float32` | 1043 (21) | **FP32** | Exported from `apple/DepthPro2-S` (`apple-amlr` non-commercial) via `scripts/export_depth_pro_2.py --size 512` |
| `da3_small_504.tflite` | 131.21 MiB | `DEPTH_ANYTHING_3_SMALL` | `serving_default_args_0` `[1, 504, 504, 3]` `float32` (NHWC) | `serving_default_output_0_output` `[1, 504, 504, 1]` `float32` (direct depth) | 1412 (20) | **FP32** (1652 `float32` + 44 `int32`) | Exported from `depth-anything/DA3-SMALL` (Apache 2.0) via `scripts/export_da3.py --size 504` |

> [!NOTE]
> **Filename vs. actual precision:** Despite the `_fp16` suffix used in filenames, `depth_anything_v2_small_fp16.tflite` and `distill_any_depth_small_fp16.tflite` currently on disk store **FP32** weights (no `float16` tensors) for Mali / LiteRT GPU compatibility.

All 5 models have **0** GPU-hostile ops (`SELECT_V2`, `GATHER_ND`, `BROADCAST_TO`) in their current on-disk graphs.

---

## 2. Runtime Contract

`DepthEstimator` (`app/src/main/cpp/src/depth_estimator.cpp`) expects:

- **Single-output disparity models** (all except MoGe-2):
  - Input: `[1, H, W, 3]` `float32` NHWC, RGB scaled to `[0, 1]`.
  - Output: `[1, H, W, 1]` `float32`, positive affine-invariant inverse depth (disparity).
  - **Built-in ImageNet normalization:** Baked into the graph as leading `SUB [0.485, 0.456, 0.406]` and `MUL [4.3668, 4.4643, 4.4444]` (`1 / [0.229, 0.224, 0.225]`). `DepthEstimator` auto-detects this via `DetectBuiltinImageNetNormalizationImpl` in the TFL3 FlatBuffer and skips external normalization (using neutral ImageNet-mean letterbox padding).
- **MoGe-2 multi-output model** (`moge_2_vits_normal.tflite`):
  - Input: `[1, 3, 448, 448]` `float32` NCHW, RGB in `[0, 1]` with ImageNet normalization baked in (`op[2] SUB`, `op[3] MUL`).
  - Outputs: 3D pointmap, surface normals, validity mask, and metric scale (`IsMogeMultiOutput()`).

---

## 3. Generation & Download Pipelines

### A. Automated Setup (`scripts/setup_native_deps.sh`)

[`scripts/setup_native_deps.sh`](file:///home/kiddos/projects/android/PocketScan/scripts/setup_native_deps.sh) populates missing models in `app/src/main/assets/models/`:

| Target File | Source URL / Command |
| :--- | :--- |
| `depth_anything_v2_small_fp16.tflite` | `https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/depth_anything_v2/releases/v0.65.0/depth_anything_v2-tflite-float.zip` |
| `moge_2_vits_normal.tflite` | `https://huggingface.co/litert-community/MoGe-2-LiteRT/resolve/main/moge.tflite` |
| `distill_any_depth_small_fp16.tflite` | Calls `scripts/quantize_depth_models.py --targets distill_518 --mode fp32` |
| `depth_pro_2_small_512.tflite` | Calls `scripts/export_depth_pro_2.py --size 512` (`apple-amlr` non-commercial) |
| `da3_small_504.tflite` | Calls `scripts/export_da3.py --size 504` (Apache 2.0, direct depth, 0 GPU-hostile ops) |

Run:

```bash
./scripts/setup_native_deps.sh
```

---

### B. Exporting Distill-Any-Depth Small (`scripts/export_distill_any_depth.py`)

[`scripts/export_distill_any_depth.py`](file:///home/kiddos/projects/android/PocketScan/scripts/export_distill_any_depth.py) exports `xingyang1/Distill-Any-Depth-Small-hf` via `litert-torch`:

1. Wraps `AutoModelForDepthEstimation` in `DistillAnyDepthNhwcWrapper`, which permutes `[1, H, W, 3]` NHWC → NCHW, applies baked-in ImageNet normalization, runs `predicted_depth`, and unsqueezes to `[1, H, W, 1]`.
2. Converts with `litert_torch.convert(wrapper, (sample_input,))` and exports the `.tflite` FlatBuffer (`--size` must be a multiple of 14; default `518`).
3. Runs a numerical check against the PyTorch reference with `ai_edge_litert.interpreter.Interpreter` (reports correlation, `max_abs_diff`, and 4-thread CPU latency).

```bash
uv run --with litert-torch --with torch --with transformers --with ai-edge-litert \
    python3 scripts/export_distill_any_depth.py \
    --size 518 \
    --output app/src/main/assets/models/distill_any_depth_small_fp16.tflite
```

---

### C. GPU-Friendly Export & Optional INT8 Quantization (`scripts/quantize_depth_models.py`)

[`scripts/quantize_depth_models.py`](file:///home/kiddos/projects/android/PocketScan/scripts/quantize_depth_models.py) exports and optionally quantizes two Hugging Face targets:

| Target Key | Hugging Face Repo ID | Resolution | Output Filename |
| :--- | :--- | :---: | :--- |
| `da2_518` | `depth-anything/Depth-Anything-V2-Small-hf` | 518×518 | `depth_anything_v2_small_fp16.tflite` |
| `distill_518` | `xingyang1/Distill-Any-Depth-Small-hf` | 518×518 | `distill_any_depth_small_fp16.tflite` |

To keep exported graphs compatible with **LiteRT 2.x GPU / Mali OpenCL FP16**, the script applies three graph patches before calling `litert_torch.convert`:

1. **Disable bidirectional mask creation:** Monkey-patches `transformers.models.dinov2.modeling_dinov2.create_bidirectional_mask` to return `None`. Dense image patches have no padding mask, so this removes `SELECT_V2(-inf)` ops that corrupt Mali OpenCL FP16.
2. **Force eager attention:** Sets `_attn_implementation = "eager"` on both the outer `DepthAnythingConfig` and inner `backbone_config` so SDPA does not emit `SELECT_V2(-inf)`.
3. **Pre-bake DINOv2 position embeddings:** Interpolates `position_embeddings` to the fixed export `(size, size)` inside `DepthNhwcWrapper.__init__`, eliminating runtime bicubic interpolation (`GATHER_ND` / `BROADCAST_TO`).

Supported `--mode` options:
- `fp32` *(default, recommended for Mali / LiteRT GPU compatibility)* — copies the exported FP32 `.tflite` directly.
- `weight_only_int8` — applies `litert_quantizer.recipe.weight_only_wi8_afp32()`.
- `dynamic_int8` — applies `litert_quantizer.recipe.dynamic_wi8_afp32()` (channelwise INT8 weights, dynamic INT8 compute, FP32 activations).

After exporting, `verify_model()` checks:
- 0 forbidden ops (`SELECT_V2`, `GATHER_ND`, `BROADCAST_TO`)
- 0 non-finite intermediate/output tensors (`inf` / `NaN`)
- Pearson correlation ≥ `0.99` against the PyTorch reference (and prints comparison metrics against the existing file in `--orig-assets-dir` if present)

```bash
# Default: export to build-host/quantized_models/ in FP32 mode
uv run --with litert-torch --with litert-quantizer --with torch --with transformers --with ai-edge-litert \
    python3 scripts/quantize_depth_models.py --output-dir build-host/quantized_models

# Subset / dynamic INT8 quantization
uv run --with litert-torch --with litert-quantizer --with torch --with transformers --with ai-edge-litert \
    python3 scripts/quantize_depth_models.py \
    --targets da2_518 distill_518 \
    --mode dynamic_int8 \
    --output-dir build-host/quantized_models
```

---

## 4. Quick Verification Command

To inspect input/output signatures, tensor dtypes, and GPU-hostile op counts for all models on disk:

```bash
uv run python -c "
from collections import Counter
from pathlib import Path
from ai_edge_litert.interpreter import Interpreter

for p in sorted(Path('app/src/main/assets/models').glob('*.tflite')):
    it = Interpreter(model_path=str(p), num_threads=1)
    it.allocate_tensors()
    ops = Counter(d['op_name'] for d in it._get_ops_details())
    dtypes = Counter(d['dtype'].__name__ for d in it.get_tensor_details())
    hostile = {k: ops[k] for k in ('SELECT_V2', 'GATHER_ND', 'BROADCAST_TO') if ops.get(k, 0) > 0}
    print(f'{p.name}: {p.stat().st_size / (1024*1024):.2f} MiB, ops={sum(ops.values())}, dtypes={dict(dtypes)}, hostile={hostile}')
    print('  in: ', [(d['name'], list(d['shape']), d['dtype'].__name__) for d in it.get_input_details()])
    print('  out:', [(d['name'], list(d['shape']), d['dtype'].__name__) for d in it.get_output_details()])
"
```

---
name: survey-depth-models
description: >-
  Survey Hugging Face for candidate monocular or multi-view depth estimation
  models suitable for PocketScan's on-device Android LiteRT pipeline. Use when
  the user asks to search, discover, compare, or survey new depth estimation
  models, checkpoints, or benchmarks on Hugging Face for PocketScan.
---

# Survey Depth Estimation Models

## Overview

A repeatable browser-based workflow to discover **Trending** and **Most
downloaded** Depth Estimation models on Hugging Face, inspect their model cards
and benchmarks, and evaluate each candidate against PocketScan's on-device
Android + LiteRT constraints (documented in `MODELS.md` and `AGENTS.md`).

## Dependencies

- **Browser subagent** (`invoke_subagent` with `TypeName: "browser"`, `Model: "flash"`): required to navigate Hugging Face, apply task/sort filters, and read model cards.
- **Project baseline context**: read [`MODELS.md`](../../../MODELS.md) before evaluating candidates so comparisons reflect the models, runtime contract, and export pipeline already in the repo.

## Quick Start

Ask the agent something like:

> Survey Hugging Face for new depth estimation models that could improve PocketScan.

## Workflow

### 1. Load PocketScan's Current Baseline
Read [`MODELS.md`](../../../MODELS.md) (especially Sections 1–3) to confirm:
- Models already integrated in `app/src/main/assets/models/` (currently DA2-Small `252`/`336`/`518`, Distill-Any-Depth-Small `336`, MiDaS v2.1 Small `256`, and MoGe-2 ViT-S).
- Runtime contract (`DepthEstimator`): single-output NHWC `[1, H, W, 3]` → `[1, H, W, 1]` disparity in `[0, 1]` RGB with baked-in ImageNet norm, or MoGe-style multi-output pointmap/normals/mask/scale.
- Mobile constraints: APK size budget (~47–130 MiB on disk), LiteRT/TFLite exportability via `litert-torch`, and avoiding GPU-hostile ops (`SELECT_V2`, `GATHER_ND`, `BROADCAST_TO`) for Mali/OpenCL FP16 compatibility.

### 2. Filter Hugging Face Models by Depth Estimation
Delegate to the browser subagent:
1. Navigate to `https://huggingface.co/models`.
2. Under the **Tasks** filter, select **Depth Estimation** (`pipeline_tag=depth-estimation`).
3. Record the total model count and top **10** models sorted by **Trending** (`?pipeline_tag=depth-estimation&sort=trending`), capturing repo ID, parameter count, downloads, likes, and last updated date.

### 3. Check Most Downloaded Models
In the same browser session (reuse via `send_message`):
1. Switch the **Sort** dropdown to **Most downloads** (`?pipeline_tag=depth-estimation&sort=downloads`).
2. Record the top **10** models with downloads, likes, parameter count, and last updated date.

### 4. Inspect Candidate Model Cards & Benchmarks
Pick **3–5** high-signal candidates across both lists (prioritize new architectures, small/mobile-friendly variants, ONNX/TFLite/LiteRT/CoreML exports, and models not already in `MODELS.md`). For each candidate, navigate to `https://huggingface.co/<org>/<repo>` and extract:
- **Architecture & backbone** (e.g., DPT + DINOv2, multi-view transformer, plain ViT/depth-ray, diffusion/SD-based).
- **Parameters & checkpoint size** (note if smaller `S`/`Small`/`Tiny` variants exist under an umbrella card).
- **Depth type** — relative disparity vs. metric depth (in meters or canonical depth × focal length) vs. 3D pointmap/normals/pose.
- **License** — explicitly flag non-commercial licenses (e.g., `apple-amlr`, `CC BY-NC-SA 4.0`) vs. permissive licenses (`apache-2.0`, `mit`).
- **Input / output format & preprocessing** — resolution requirements (e.g., multiples of 14), normalization, optional focal length/camera intrinsics, multi-frame support, and available export formats (`transformers`, Safetensors, ONNX, CoreML, LiteRT/TFLite).
- **Benchmarks & metrics** — numeric tables, plots (dataset + metric name, e.g., Boundary F1, Jitter, AbsRel, δ₁), or qualitative claims. If the HF card is a minimal weights repo, note that it defers docs/benchmarks to GitHub or the paper (and follow that link if the user requests exact numbers).

### 5. Assess PocketScan Fit & Report
Present a concise report containing:
1. **Top Trending** and **Top Most Downloaded** snapshots (with URLs and stats).
2. **Comparison table** of inspected candidates (Params, Depth Type, License, Exportability, Key Highlights).
3. **PocketScan fit notes** for each candidate:
   - *Size & latency*: whether a ≤30M–100M parameter variant exists for on-device inference.
   - *Runtime fit*: drop-in single-output disparity vs. requires `DepthEstimator` / `MetricDepthAligner` changes (e.g., metric depth, camera intrinsics, multi-frame attention).
   - *Export path*: prebuilt LiteRT/TFLite available (e.g., `litert-community/*`) vs. exportable via `litert-torch` (check attention/mask/pos-embed ops).
   - *License*: commercial/redistribution compatibility.
4. **Recommended next step** (e.g., which 1–2 candidates are worth prototyping with `scripts/quantize_depth_models.py` or a new export script, and benchmarking via `scripts/benchmark/run_all_datasets.py`).

## Common Mistakes

- **Confusing umbrella cards with mobile checkpoints:** Large repos (e.g., `apple/DepthPro2`) or `ViT-G`/`Large` variants may link to smaller `S` or `Small` repos (`~24M` params) that are the actual candidates for Android. Always check for sibling size variants.
- **Skipping license checks:** Several top depth models use non-commercial research licenses (`apple-amlr`, `CC BY-NC-SA 4.0`). Always surface license restrictions before recommending integration.
- **Expecting numeric benchmark tables on every HF card:** Many model cards only include qualitative claims or plots and omit exact numbers. Report what is actually present and link to the upstream repo/paper when deeper verification is needed.
- **Starting a new browser subagent per step:** Reuse the same browser subagent via `send_message` when moving through Trending → Most downloads → individual model pages on `huggingface.co`.

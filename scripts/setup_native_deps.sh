#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="${ROOT_DIR}/app/src/main/cpp/third_party"
ASSETS_MODELS_DIR="${ROOT_DIR}/app/src/main/assets/models"

echo "==> [1/3] Downloading ARCore C SDK header (v1.46.0)..."
mkdir -p "${THIRD_PARTY_DIR}/arcore/include"
if [ ! -f "${THIRD_PARTY_DIR}/arcore/include/arcore_c_api.h" ]; then
    curl -fsSL "https://raw.githubusercontent.com/google-ar/arcore-android-sdk/v1.46.0/libraries/include/arcore_c_api.h" \
        -o "${THIRD_PARTY_DIR}/arcore/include/arcore_c_api.h"
fi

echo "==> [2/3] Extracting ARCore & LiteRT native libraries and headers from Gradle AARs..."
"${ROOT_DIR}/gradlew" -p "${ROOT_DIR}" :app:extractNativeDependencies

echo "==> [3/3] Downloading ML depth estimation TFLite models..."
mkdir -p "${ASSETS_MODELS_DIR}"

if [ ! -f "${ASSETS_MODELS_DIR}/depth_anything_v2_small_fp16.tflite" ]; then
    TMP_DA2="$(mktemp -d)"
    curl -fsSL "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/depth_anything_v2/releases/v0.65.0/depth_anything_v2-tflite-float.zip" \
        -o "${TMP_DA2}/da2.zip"
    unzip -q "${TMP_DA2}/da2.zip" -d "${TMP_DA2}"
    TFLITE_FILE="$(fd -e tflite . "${TMP_DA2}" | head -n 1)"
    xcp "${TFLITE_FILE}" "${ASSETS_MODELS_DIR}/depth_anything_v2_small_fp16.tflite"
    rm -rf "${TMP_DA2}"
fi

if [ ! -f "${ASSETS_MODELS_DIR}/moge_2_vits_normal.tflite" ]; then
    echo "==> Downloading MoGe-2 ViT-S LiteRT model..."
    curl -fsSL "https://huggingface.co/litert-community/MoGe-2-LiteRT/resolve/main/moge.tflite" \
        -o "${ASSETS_MODELS_DIR}/moge_2_vits_normal.tflite"
fi

if [ ! -f "${ASSETS_MODELS_DIR}/distill_any_depth_small_fp16.tflite" ]; then
    echo "==> Exporting Distill-Any-Depth Small (518px GPU-friendly FP32) TFLite model..."
    uv run --with litert-torch --with litert-quantizer --with torch --with transformers --with ai-edge-litert \
        python3 "${ROOT_DIR}/scripts/quantize_depth_models.py" \
        --targets distill_518 \
        --mode fp32 \
        --output-dir "${ASSETS_MODELS_DIR}"
fi

if [ ! -f "${ASSETS_MODELS_DIR}/depth_pro_2_small_512.tflite" ]; then
    echo "==> Exporting Apple Depth Pro 2 Small (512px, apple-amlr research license) TFLite model..."
    uv run --with "depth_pro_2 @ git+https://github.com/apple-aiml-research/ml-depth-pro-2.git" \
        --with litert-torch --with torch --with timm --with ai-edge-litert --with safetensors \
        python3 "${ROOT_DIR}/scripts/export_depth_pro_2.py" \
        --size 512 \
        --output "${ASSETS_MODELS_DIR}/depth_pro_2_small_512.tflite"
fi

if [ ! -f "${ASSETS_MODELS_DIR}/da3_small_504.tflite" ]; then
    echo "==> Exporting Depth Anything 3 Small (504px, Apache 2.0) TFLite model..."
    uv run --with "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git" \
        --with litert-torch --with torch --with einops --with omegaconf \
        --with safetensors --with huggingface_hub --with ai-edge-litert \
        python3 "${ROOT_DIR}/scripts/export_da3.py" \
        --size 504 \
        --output "${ASSETS_MODELS_DIR}/da3_small_504.tflite"
fi

echo "==> Native dependencies and ML models setup complete."

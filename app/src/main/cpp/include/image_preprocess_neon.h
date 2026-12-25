#pragma once

#include <cstdint>
#include <vector>

namespace pocketscan {

/**
 * Converts an Android YUV_420_888 image (planar I420 or semi-planar NV12/NV21)
 * into a contiguous packed RGB888 buffer (width * height * 3 bytes).
 *
 * Uses ARM NEON SIMD intrinsics on arm64-v8a and an identical fixed-point
 * scalar implementation on x86_64 or for non-multiple-of-16 image widths.
 *
 * @param y_ptr           Pointer to the Y (luminance) plane.
 * @param u_ptr           Pointer to the U (Cb) plane.
 * @param v_ptr           Pointer to the V (Cr) plane.
 * @param width           Image width in pixels (must be > 0).
 * @param height          Image height in pixels (must be > 0).
 * @param y_row_stride    Row stride in bytes for the Y plane.
 * @param uv_row_stride   Row stride in bytes for the U and V planes.
 * @param uv_pixel_stride Pixel stride in bytes for U/V (1 = planar, 2 = semi-planar).
 * @param out_rgb         Destination buffer of size width * height * 3 bytes.
 */
void Yuv420ToRgb888Neon(
    const uint8_t* y_ptr,
    const uint8_t* u_ptr,
    const uint8_t* v_ptr,
    int width,
    int height,
    int y_row_stride,
    int uv_row_stride,
    int uv_pixel_stride,
    uint8_t* out_rgb);

/**
 * Reference scalar implementation of YUV_420_888 to RGB888 conversion using
 * the same BT.601 fixed-point coefficients as Yuv420ToRgb888Neon.
 */
void Yuv420ToRgb888Scalar(
    const uint8_t* y_ptr,
    const uint8_t* u_ptr,
    const uint8_t* v_ptr,
    int width,
    int height,
    int y_row_stride,
    int uv_row_stride,
    int uv_pixel_stride,
    uint8_t* out_rgb);

/**
 * Bilinearly resizes an RGB888 image from (src_w, src_h) to (dst_w, dst_h)
 * while simultaneously producing:
 *   1. ImageNet-normalized float32 NHWC tensor [1, dst_h, dst_w, 3]:
 *        (rgb / 255.0f - mean) / std
 *      with mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225].
 *   2. Downsampled RGB888 uint8_t buffer (if out_resized_rgb != nullptr) for
 *      direct vertex color lookup during Open3D TSDF integration.
 *
 * @param src_rgb              Source RGB888 buffer (src_w * src_h * 3 bytes).
 * @param src_w                Source width in pixels.
 * @param src_h                Source height in pixels.
 * @param dst_w                Destination width in pixels (e.g., 384 or 256).
 * @param dst_h                Destination height in pixels (e.g., 384 or 256).
 * @param out_normalized_float Output float buffer of size dst_w * dst_h * 3 floats.
 * @param out_resized_rgb      Optional output uint8_t buffer of size dst_w * dst_h * 3 bytes.
 */
void ResizeAndNormalizeRgbNeon(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    float* out_normalized_float,
    uint8_t* out_resized_rgb = nullptr);

/**
 * @brief Aspect-preserving letterbox resize with edge-clamped border padding
 *        and ImageNet normalization for square monocular depth models.
 *
 * Fits `src_w x src_h` isotropically inside `dst_w x dst_h` (scale =
 * min(dst_w/src_w, dst_h/src_h)) centered at (pad_x, pad_y), clamping padding
 * pixels to the source image border rather than injecting sharp zero bars.
 */
void ResizeAndNormalizeRgbLetterboxNeon(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    float* out_normalized_float,
    float* out_active_x = nullptr,
    float* out_active_y = nullptr,
    float* out_active_w = nullptr,
    float* out_active_h = nullptr);

/**
 * @brief Aspect-preserving letterbox resize with neutral ImageNet-mean padding
 *        and configurable normalization for monocular depth models.
 *
 * Fits `src_w x src_h` isotropically inside `dst_w x dst_h` centered at
 * (pad_x, pad_y) and fills letterbox borders with neutral ImageNet mean
 * (`[0.485, 0.456, 0.406]` when `apply_imagenet_norm == false`, or `[0, 0, 0]`
 * when `apply_imagenet_norm == true`), avoiding edge-clamped border smearing
 * and double normalization for TFLite models that embed normalization ops.
 */
void ResizeRgbLetterboxFloatNeon(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    bool apply_imagenet_norm,
    float* out_float,
    float* out_active_x = nullptr,
    float* out_active_y = nullptr,
    float* out_active_w = nullptr,
    float* out_active_h = nullptr);

/**
 * @brief Direct bilinear RGB888 resize without ImageNet float normalization.
 */
void ResizeRgbBilinear(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    uint8_t* out_rgb);

/**
 * @brief Rotates an RGB888 buffer clockwise by 0, 90, 180, or 270 degrees.
 */
void RotateRgb888Cw(
    const uint8_t* src,
    int src_w,
    int src_h,
    int rot_cw_deg,
    std::vector<uint8_t>& dst,
    int& dst_w,
    int& dst_h);

/**
 * @brief Inverts a clockwise 0/90/180/270 rotation on a float32 scalar map.
 */
void UnrotateFloatMapCw(
    const float* src_rot,
    int rot_w,
    int rot_h,
    int rot_cw_deg,
    std::vector<float>& dst,
    int orig_w,
    int orig_h);

}  // namespace pocketscan

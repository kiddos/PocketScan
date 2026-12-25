#include "image_preprocess_neon.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace pocketscan {

namespace {

inline uint8_t ClampToUint8(int val) {
    return static_cast<uint8_t>(std::clamp(val, 0, 255));
}

inline void ConvertYuvPixelScalar(int y_val, int u_val, int v_val, uint8_t* dst_rgb) {
    const int u_diff = u_val - 128;
    const int v_diff = v_val - 128;

    // 6-bit fixed-point BT.601 full-range coefficients (fits in signed 16-bit SIMD):
    //   90 / 64  = 1.40625  (~1.402)
    //   22 / 64  = 0.34375  (~0.34414)
    //   46 / 64  = 0.71875  (~0.71414)
    //   113 / 64 = 1.765625 (~1.772)
    const int dr = (90 * v_diff + 32) >> 6;
    const int dg = (22 * u_diff + 46 * v_diff + 32) >> 6;
    const int db = (113 * u_diff + 32) >> 6;

    dst_rgb[0] = ClampToUint8(y_val + dr);
    dst_rgb[1] = ClampToUint8(y_val - dg);
    dst_rgb[2] = ClampToUint8(y_val + db);
}

}  // namespace

void Yuv420ToRgb888Scalar(
    const uint8_t* y_ptr,
    const uint8_t* u_ptr,
    const uint8_t* v_ptr,
    int width,
    int height,
    int y_row_stride,
    int uv_row_stride,
    int uv_pixel_stride,
    uint8_t* out_rgb) {
    if (!y_ptr || !u_ptr || !v_ptr || !out_rgb || width <= 0 || height <= 0) {
        return;
    }

    for (int row = 0; row < height; ++row) {
        const uint8_t* y_row = y_ptr + row * y_row_stride;
        const int uv_row_idx = row >> 1;
        const uint8_t* u_row = u_ptr + uv_row_idx * uv_row_stride;
        const uint8_t* v_row = v_ptr + uv_row_idx * uv_row_stride;
        uint8_t* rgb_row = out_rgb + row * width * 3;

        for (int col = 0; col < width; ++col) {
            const int uv_offset = (col >> 1) * uv_pixel_stride;
            ConvertYuvPixelScalar(
                static_cast<int>(y_row[col]),
                static_cast<int>(u_row[uv_offset]),
                static_cast<int>(v_row[uv_offset]),
                rgb_row + col * 3);
        }
    }
}

void Yuv420ToRgb888Neon(
    const uint8_t* y_ptr,
    const uint8_t* u_ptr,
    const uint8_t* v_ptr,
    int width,
    int height,
    int y_row_stride,
    int uv_row_stride,
    int uv_pixel_stride,
    uint8_t* out_rgb) {
    if (!y_ptr || !u_ptr || !v_ptr || !out_rgb || width <= 0 || height <= 0) {
        return;
    }

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const int16x8_t kConst128 = vdupq_n_s16(128);
    const int16x8_t kConst32 = vdupq_n_s16(32);
    const int16x8_t kCoeffR_V = vdupq_n_s16(90);
    const int16x8_t kCoeffG_U = vdupq_n_s16(22);
    const int16x8_t kCoeffG_V = vdupq_n_s16(46);
    const int16x8_t kCoeffB_U = vdupq_n_s16(113);

    for (int row = 0; row < height; ++row) {
        const uint8_t* y_row = y_ptr + row * y_row_stride;
        const int uv_row_idx = row >> 1;
        const uint8_t* u_row = u_ptr + uv_row_idx * uv_row_stride;
        const uint8_t* v_row = v_ptr + uv_row_idx * uv_row_stride;
        uint8_t* rgb_row = out_rgb + row * width * 3;

        int col = 0;
        for (; col + 16 <= width; col += 16) {
            // Load 16 luminance values
            const uint8x16_t y_u8 = vld1q_u8(y_row + col);

            // Load 8 subsampled U and V chroma values
            uint8x8_t u_u8;
            uint8x8_t v_u8;
            const int uv_col_offset = (col >> 1) * uv_pixel_stride;
            if (uv_pixel_stride == 1) {
                u_u8 = vld1_u8(u_row + uv_col_offset);
                v_u8 = vld1_u8(v_row + uv_col_offset);
            } else if (uv_pixel_stride == 2 && (v_row == u_row + 1)) {
                const uint8x8x2_t uv_deinterleaved = vld2_u8(u_row + uv_col_offset);
                u_u8 = uv_deinterleaved.val[0];
                v_u8 = uv_deinterleaved.val[1];
            } else if (uv_pixel_stride == 2 && (u_row == v_row + 1)) {
                const uint8x8x2_t vu_deinterleaved = vld2_u8(v_row + uv_col_offset);
                v_u8 = vu_deinterleaved.val[0];
                u_u8 = vu_deinterleaved.val[1];
            } else {
                uint8_t u_tmp[8];
                uint8_t v_tmp[8];
                for (int i = 0; i < 8; ++i) {
                    const int idx = ((col >> 1) + i) * uv_pixel_stride;
                    u_tmp[i] = u_row[idx];
                    v_tmp[i] = v_row[idx];
                }
                u_u8 = vld1_u8(u_tmp);
                v_u8 = vld1_u8(v_tmp);
            }

            // Convert U, V to signed 16-bit and subtract 128
            const int16x8_t u_s16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(u_u8)), kConst128);
            const int16x8_t v_s16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(v_u8)), kConst128);

            // Compute chroma deltas for the 8 UV pairs
            const int16x8_t dr_8 = vshrq_n_s16(vmlaq_s16(kConst32, v_s16, kCoeffR_V), 6);
            const int16x8_t dg_8 = vshrq_n_s16(
                vmlaq_s16(vmlaq_s16(kConst32, u_s16, kCoeffG_U), v_s16, kCoeffG_V), 6);
            const int16x8_t db_8 = vshrq_n_s16(vmlaq_s16(kConst32, u_s16, kCoeffB_U), 6);

            // Duplicate each chroma delta horizontally for 2x2 subsampling -> 16 pixels
            const int16x8x2_t dr_16 = vzipq_s16(dr_8, dr_8);
            const int16x8x2_t dg_16 = vzipq_s16(dg_8, dg_8);
            const int16x8x2_t db_16 = vzipq_s16(db_8, db_8);

            const int16x8_t y_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y_u8)));
            const int16x8_t y_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(y_u8)));

            const uint8x8_t r_lo = vqmovun_s16(vaddq_s16(y_lo, dr_16.val[0]));
            const uint8x8_t r_hi = vqmovun_s16(vaddq_s16(y_hi, dr_16.val[1]));
            const uint8x8_t g_lo = vqmovun_s16(vsubq_s16(y_lo, dg_16.val[0]));
            const uint8x8_t g_hi = vqmovun_s16(vsubq_s16(y_hi, dg_16.val[1]));
            const uint8x8_t b_lo = vqmovun_s16(vaddq_s16(y_lo, db_16.val[0]));
            const uint8x8_t b_hi = vqmovun_s16(vaddq_s16(y_hi, db_16.val[1]));

            uint8x16x3_t rgb_out;
            rgb_out.val[0] = vcombine_u8(r_lo, r_hi);
            rgb_out.val[1] = vcombine_u8(g_lo, g_hi);
            rgb_out.val[2] = vcombine_u8(b_lo, b_hi);

            vst3q_u8(rgb_row + col * 3, rgb_out);
        }

        // Scalar tail for widths not divisible by 16
        for (; col < width; ++col) {
            const int uv_offset = (col >> 1) * uv_pixel_stride;
            ConvertYuvPixelScalar(
                static_cast<int>(y_row[col]),
                static_cast<int>(u_row[uv_offset]),
                static_cast<int>(v_row[uv_offset]),
                rgb_row + col * 3);
        }
    }
#else
    Yuv420ToRgb888Scalar(
        y_ptr, u_ptr, v_ptr, width, height, y_row_stride, uv_row_stride, uv_pixel_stride, out_rgb);
#endif
}

namespace {

void ResizeAndNormalizeRgbAffineImpl(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    float pad_x,
    float pad_y,
    float inv_scale_x,
    float inv_scale_y,
    float* out_normalized_float,
    uint8_t* out_resized_rgb) {
    if (!src_rgb || !out_normalized_float || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }

    // ImageNet normalization constants:
    //   mean = [0.485, 0.456, 0.406]
    //   std  = [0.229, 0.224, 0.225]
    constexpr float kMeanR = 0.485f;
    constexpr float kMeanG = 0.456f;
    constexpr float kMeanB = 0.406f;

    constexpr float kInvStdR = 1.0f / 0.229f;
    constexpr float kInvStdG = 1.0f / 0.224f;
    constexpr float kInvStdB = 1.0f / 0.225f;

    constexpr float kScaleR = kInvStdR / 255.0f;
    constexpr float kScaleG = kInvStdG / 255.0f;
    constexpr float kScaleB = kInvStdB / 255.0f;

    constexpr float kBiasR = -kMeanR * kInvStdR;
    constexpr float kBiasG = -kMeanG * kInvStdG;
    constexpr float kBiasB = -kMeanB * kInvStdB;

    for (int dy = 0; dy < dst_h; ++dy) {
        const float fy = std::clamp((static_cast<float>(dy) + 0.5f - pad_y) * inv_scale_y - 0.5f,
                                    0.0f,
                                    static_cast<float>(src_h - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = fy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;

        const uint8_t* row0 = src_rgb + y0 * src_w * 3;
        const uint8_t* row1 = src_rgb + y1 * src_w * 3;

        float* dst_norm_row = out_normalized_float + dy * dst_w * 3;
        uint8_t* dst_rgb_row = out_resized_rgb ? (out_resized_rgb + dy * dst_w * 3) : nullptr;

        int dx = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        const float32x4_t v_scale_r = vdupq_n_f32(kScaleR);
        const float32x4_t v_scale_g = vdupq_n_f32(kScaleG);
        const float32x4_t v_scale_b = vdupq_n_f32(kScaleB);
        const float32x4_t v_bias_r = vdupq_n_f32(kBiasR);
        const float32x4_t v_bias_g = vdupq_n_f32(kBiasG);
        const float32x4_t v_bias_b = vdupq_n_f32(kBiasB);
        const float32x4_t v_half = vdupq_n_f32(0.5f);

        for (; dx + 4 <= dst_w; dx += 4) {
            alignas(16) float r_interp[4];
            alignas(16) float g_interp[4];
            alignas(16) float b_interp[4];

            for (int k = 0; k < 4; ++k) {
                const float fx = std::clamp(
                    (static_cast<float>(dx + k) + 0.5f - pad_x) * inv_scale_x - 0.5f,
                    0.0f,
                    static_cast<float>(src_w - 1));
                const int x0 = static_cast<int>(fx);
                const int x1 = std::min(x0 + 1, src_w - 1);
                const float wx1 = fx - static_cast<float>(x0);
                const float wx0 = 1.0f - wx1;

                const float w00 = wy0 * wx0;
                const float w01 = wy0 * wx1;
                const float w10 = wy1 * wx0;
                const float w11 = wy1 * wx1;

                const uint8_t* p00 = row0 + x0 * 3;
                const uint8_t* p01 = row0 + x1 * 3;
                const uint8_t* p10 = row1 + x0 * 3;
                const uint8_t* p11 = row1 + x1 * 3;

                r_interp[k] = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
                g_interp[k] = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
                b_interp[k] = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
            }

            const float32x4_t vr = vld1q_f32(r_interp);
            const float32x4_t vg = vld1q_f32(g_interp);
            const float32x4_t vb = vld1q_f32(b_interp);

            float32x4x3_t v_norm;
            v_norm.val[0] = vfmaq_f32(v_bias_r, vr, v_scale_r);
            v_norm.val[1] = vfmaq_f32(v_bias_g, vg, v_scale_g);
            v_norm.val[2] = vfmaq_f32(v_bias_b, vb, v_scale_b);
            vst3q_f32(dst_norm_row + dx * 3, v_norm);

            if (dst_rgb_row) {
                const uint32x4_t ur = vcvtq_u32_f32(vaddq_f32(vr, v_half));
                const uint32x4_t ug = vcvtq_u32_f32(vaddq_f32(vg, v_half));
                const uint32x4_t ub = vcvtq_u32_f32(vaddq_f32(vb, v_half));
                alignas(16) uint32_t r_u32[4], g_u32[4], b_u32[4];
                vst1q_u32(r_u32, ur);
                vst1q_u32(g_u32, ug);
                vst1q_u32(b_u32, ub);
                for (int k = 0; k < 4; ++k) {
                    dst_rgb_row[(dx + k) * 3 + 0] = static_cast<uint8_t>(std::min(r_u32[k], 255u));
                    dst_rgb_row[(dx + k) * 3 + 1] = static_cast<uint8_t>(std::min(g_u32[k], 255u));
                    dst_rgb_row[(dx + k) * 3 + 2] = static_cast<uint8_t>(std::min(b_u32[k], 255u));
                }
            }
        }
#endif
        for (; dx < dst_w; ++dx) {
            const float fx = std::clamp(
                (static_cast<float>(dx) + 0.5f - pad_x) * inv_scale_x - 0.5f,
                0.0f,
                static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = fx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const uint8_t* p00 = row0 + x0 * 3;
            const uint8_t* p01 = row0 + x1 * 3;
            const uint8_t* p10 = row1 + x0 * 3;
            const uint8_t* p11 = row1 + x1 * 3;

            const float r = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
            const float g = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
            const float b = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];

            dst_norm_row[dx * 3 + 0] = r * kScaleR + kBiasR;
            dst_norm_row[dx * 3 + 1] = g * kScaleG + kBiasG;
            dst_norm_row[dx * 3 + 2] = b * kScaleB + kBiasB;

            if (dst_rgb_row) {
                dst_rgb_row[dx * 3 + 0] = ClampToUint8(static_cast<int>(r + 0.5f));
                dst_rgb_row[dx * 3 + 1] = ClampToUint8(static_cast<int>(g + 0.5f));
                dst_rgb_row[dx * 3 + 2] = ClampToUint8(static_cast<int>(b + 0.5f));
            }
        }
    }
}

}  // namespace

void ResizeAndNormalizeRgbNeon(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    float* out_normalized_float,
    uint8_t* out_resized_rgb) {
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }
    const float inv_scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float inv_scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    ResizeAndNormalizeRgbAffineImpl(
        src_rgb, src_w, src_h, dst_w, dst_h,
        0.0f, 0.0f, inv_scale_x, inv_scale_y,
        out_normalized_float, out_resized_rgb);
}

void ResizeAndNormalizeRgbLetterboxNeon(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    float* out_normalized_float,
    float* out_active_x,
    float* out_active_y,
    float* out_active_w,
    float* out_active_h) {
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }
    const float s = std::min(
        static_cast<float>(dst_w) / static_cast<float>(src_w),
        static_cast<float>(dst_h) / static_cast<float>(src_h));
    const float active_w = static_cast<float>(src_w) * s;
    const float active_h = static_cast<float>(src_h) * s;
    const float pad_x = 0.5f * (static_cast<float>(dst_w) - active_w);
    const float pad_y = 0.5f * (static_cast<float>(dst_h) - active_h);
    const float inv_s = 1.0f / s;

    if (out_active_x) *out_active_x = pad_x;
    if (out_active_y) *out_active_y = pad_y;
    if (out_active_w) *out_active_w = active_w;
    if (out_active_h) *out_active_h = active_h;

    ResizeAndNormalizeRgbAffineImpl(
        src_rgb, src_w, src_h, dst_w, dst_h,
        pad_x, pad_y, inv_s, inv_s,
        out_normalized_float, nullptr);
}

void ResizeRgbLetterboxFloatNeon(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    bool apply_imagenet_norm,
    float* out_float,
    float* out_active_x,
    float* out_active_y,
    float* out_active_w,
    float* out_active_h) {
    if (!src_rgb || !out_float || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }

    const float s = std::min(
        static_cast<float>(dst_w) / static_cast<float>(src_w),
        static_cast<float>(dst_h) / static_cast<float>(src_h));
    const float active_w = static_cast<float>(src_w) * s;
    const float active_h = static_cast<float>(src_h) * s;
    const float pad_x = 0.5f * (static_cast<float>(dst_w) - active_w);
    const float pad_y = 0.5f * (static_cast<float>(dst_h) - active_h);
    const float inv_s = 1.0f / s;

    if (out_active_x) *out_active_x = pad_x;
    if (out_active_y) *out_active_y = pad_y;
    if (out_active_w) *out_active_w = active_w;
    if (out_active_h) *out_active_h = active_h;

    constexpr float kMeanR = 0.485f;
    constexpr float kMeanG = 0.456f;
    constexpr float kMeanB = 0.406f;
    constexpr float kInv255 = 1.0f / 255.0f;

    const float scale_r = apply_imagenet_norm ? (kInv255 / 0.229f) : kInv255;
    const float scale_g = apply_imagenet_norm ? (kInv255 / 0.224f) : kInv255;
    const float scale_b = apply_imagenet_norm ? (kInv255 / 0.225f) : kInv255;
    const float bias_r = apply_imagenet_norm ? (-kMeanR / 0.229f) : 0.0f;
    const float bias_g = apply_imagenet_norm ? (-kMeanG / 0.224f) : 0.0f;
    const float bias_b = apply_imagenet_norm ? (-kMeanB / 0.225f) : 0.0f;

    // Neutral ImageNet-mean border padding (maps to [0, 0, 0] after normalization)
    const float pad_val_r = apply_imagenet_norm ? 0.0f : kMeanR;
    const float pad_val_g = apply_imagenet_norm ? 0.0f : kMeanG;
    const float pad_val_b = apply_imagenet_norm ? 0.0f : kMeanB;

    const int dy_begin = std::clamp(static_cast<int>(std::ceil(pad_y - 0.5f)), 0, dst_h);
    const int dy_end = std::clamp(static_cast<int>(std::ceil(pad_y + active_h - 0.5f)), dy_begin, dst_h);
    const int dx_begin = std::clamp(static_cast<int>(std::ceil(pad_x - 0.5f)), 0, dst_w);
    const int dx_end = std::clamp(static_cast<int>(std::ceil(pad_x + active_w - 0.5f)), dx_begin, dst_w);

    auto fill_pad_span = [&](float* row, int x_start, int x_stop) {
        for (int dx = x_start; dx < x_stop; ++dx) {
            row[dx * 3 + 0] = pad_val_r;
            row[dx * 3 + 1] = pad_val_g;
            row[dx * 3 + 2] = pad_val_b;
        }
    };

    for (int dy = 0; dy < dst_h; ++dy) {
        float* dst_row = out_float + dy * dst_w * 3;
        if (dy < dy_begin || dy >= dy_end) {
            fill_pad_span(dst_row, 0, dst_w);
            continue;
        }

        fill_pad_span(dst_row, 0, dx_begin);
        fill_pad_span(dst_row, dx_end, dst_w);

        const float fy = std::clamp(
            (static_cast<float>(dy) + 0.5f - pad_y) * inv_s - 0.5f,
            0.0f,
            static_cast<float>(src_h - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = fy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;

        const uint8_t* row0 = src_rgb + y0 * src_w * 3;
        const uint8_t* row1 = src_rgb + y1 * src_w * 3;

        int dx = dx_begin;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        const float32x4_t v_scale_r = vdupq_n_f32(scale_r);
        const float32x4_t v_scale_g = vdupq_n_f32(scale_g);
        const float32x4_t v_scale_b = vdupq_n_f32(scale_b);
        const float32x4_t v_bias_r = vdupq_n_f32(bias_r);
        const float32x4_t v_bias_g = vdupq_n_f32(bias_g);
        const float32x4_t v_bias_b = vdupq_n_f32(bias_b);

        for (; dx + 4 <= dx_end; dx += 4) {
            alignas(16) float r_interp[4];
            alignas(16) float g_interp[4];
            alignas(16) float b_interp[4];

            for (int k = 0; k < 4; ++k) {
                const float fx = std::clamp(
                    (static_cast<float>(dx + k) + 0.5f - pad_x) * inv_s - 0.5f,
                    0.0f,
                    static_cast<float>(src_w - 1));
                const int x0 = static_cast<int>(fx);
                const int x1 = std::min(x0 + 1, src_w - 1);
                const float wx1 = fx - static_cast<float>(x0);
                const float wx0 = 1.0f - wx1;

                const float w00 = wy0 * wx0;
                const float w01 = wy0 * wx1;
                const float w10 = wy1 * wx0;
                const float w11 = wy1 * wx1;

                const uint8_t* p00 = row0 + x0 * 3;
                const uint8_t* p01 = row0 + x1 * 3;
                const uint8_t* p10 = row1 + x0 * 3;
                const uint8_t* p11 = row1 + x1 * 3;

                r_interp[k] = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
                g_interp[k] = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
                b_interp[k] = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
            }

            float32x4x3_t v_out;
            v_out.val[0] = vfmaq_f32(v_bias_r, vld1q_f32(r_interp), v_scale_r);
            v_out.val[1] = vfmaq_f32(v_bias_g, vld1q_f32(g_interp), v_scale_g);
            v_out.val[2] = vfmaq_f32(v_bias_b, vld1q_f32(b_interp), v_scale_b);
            vst3q_f32(dst_row + dx * 3, v_out);
        }
#endif
        for (; dx < dx_end; ++dx) {
            const float fx = std::clamp(
                (static_cast<float>(dx) + 0.5f - pad_x) * inv_s - 0.5f,
                0.0f,
                static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = fx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const uint8_t* p00 = row0 + x0 * 3;
            const uint8_t* p01 = row0 + x1 * 3;
            const uint8_t* p10 = row1 + x0 * 3;
            const uint8_t* p11 = row1 + x1 * 3;

            const float r = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
            const float g = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
            const float b = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];

            dst_row[dx * 3 + 0] = r * scale_r + bias_r;
            dst_row[dx * 3 + 1] = g * scale_g + bias_g;
            dst_row[dx * 3 + 2] = b * scale_b + bias_b;
        }
    }
}

void ResizeRgbBilinear(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    uint8_t* out_rgb) {
    if (!src_rgb || !out_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return;
    }
    if (src_w == dst_w && src_h == dst_h) {
        std::memcpy(
            out_rgb,
            src_rgb,
            static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u);
        return;
    }
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    for (int dy = 0; dy < dst_h; ++dy) {
        const float fy = std::clamp((static_cast<float>(dy) + 0.5f) * scale_y - 0.5f,
                                    0.0f,
                                    static_cast<float>(src_h - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = fy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;
        const uint8_t* row0 = src_rgb + y0 * src_w * 3;
        const uint8_t* row1 = src_rgb + y1 * src_w * 3;
        uint8_t* dst_row = out_rgb + dy * dst_w * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            const float fx = std::clamp((static_cast<float>(dx) + 0.5f) * scale_x - 0.5f,
                                        0.0f,
                                        static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = fx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;
            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;
            const uint8_t* p00 = row0 + x0 * 3;
            const uint8_t* p01 = row0 + x1 * 3;
            const uint8_t* p10 = row1 + x0 * 3;
            const uint8_t* p11 = row1 + x1 * 3;
            dst_row[dx * 3 + 0] = ClampToUint8(static_cast<int>(
                w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0] + 0.5f));
            dst_row[dx * 3 + 1] = ClampToUint8(static_cast<int>(
                w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1] + 0.5f));
            dst_row[dx * 3 + 2] = ClampToUint8(static_cast<int>(
                w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2] + 0.5f));
        }
    }
}

void RotateRgb888Cw(
    const uint8_t* src,
    int src_w,
    int src_h,
    int rot_cw_deg,
    std::vector<uint8_t>& dst,
    int& dst_w,
    int& dst_h) {
    if (!src || src_w <= 0 || src_h <= 0) {
        dst.clear();
        dst_w = 0;
        dst_h = 0;
        return;
    }
    const int rot = ((rot_cw_deg % 360) + 360) % 360;
    const size_t total_bytes = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3u;
    if (rot == 90) {
        dst_w = src_h;
        dst_h = src_w;
        dst.resize(total_bytes);
        for (int v = 0; v < src_h; ++v) {
            const uint8_t* src_row = src + static_cast<size_t>(v) * static_cast<size_t>(src_w) * 3u;
            const int u_dst = src_h - 1 - v;
            for (int u = 0; u < src_w; ++u) {
                const size_t dst_idx = (static_cast<size_t>(u) * static_cast<size_t>(dst_w) +
                                        static_cast<size_t>(u_dst)) * 3u;
                dst[dst_idx + 0] = src_row[u * 3 + 0];
                dst[dst_idx + 1] = src_row[u * 3 + 1];
                dst[dst_idx + 2] = src_row[u * 3 + 2];
            }
        }
    } else if (rot == 180) {
        dst_w = src_w;
        dst_h = src_h;
        dst.resize(total_bytes);
        for (int v = 0; v < src_h; ++v) {
            const uint8_t* src_row = src + static_cast<size_t>(v) * static_cast<size_t>(src_w) * 3u;
            uint8_t* dst_row = dst.data() + static_cast<size_t>(src_h - 1 - v) * static_cast<size_t>(dst_w) * 3u;
            for (int u = 0; u < src_w; ++u) {
                const int u_dst = src_w - 1 - u;
                dst_row[u_dst * 3 + 0] = src_row[u * 3 + 0];
                dst_row[u_dst * 3 + 1] = src_row[u * 3 + 1];
                dst_row[u_dst * 3 + 2] = src_row[u * 3 + 2];
            }
        }
    } else if (rot == 270) {
        dst_w = src_h;
        dst_h = src_w;
        dst.resize(total_bytes);
        for (int v = 0; v < src_h; ++v) {
            const uint8_t* src_row = src + static_cast<size_t>(v) * static_cast<size_t>(src_w) * 3u;
            for (int u = 0; u < src_w; ++u) {
                const int v_dst = src_w - 1 - u;
                const size_t dst_idx = (static_cast<size_t>(v_dst) * static_cast<size_t>(dst_w) +
                                        static_cast<size_t>(v)) * 3u;
                dst[dst_idx + 0] = src_row[u * 3 + 0];
                dst[dst_idx + 1] = src_row[u * 3 + 1];
                dst[dst_idx + 2] = src_row[u * 3 + 2];
            }
        }
    } else {
        dst_w = src_w;
        dst_h = src_h;
        dst.assign(src, src + total_bytes);
    }
}

void UnrotateFloatMapCw(
    const float* src_rot,
    int rot_w,
    int rot_h,
    int rot_cw_deg,
    std::vector<float>& dst,
    int orig_w,
    int orig_h) {
    if (!src_rot || rot_w <= 0 || rot_h <= 0 || orig_w <= 0 || orig_h <= 0) {
        dst.clear();
        return;
    }
    const int rot = ((rot_cw_deg % 360) + 360) % 360;
    const size_t n = static_cast<size_t>(orig_w) * static_cast<size_t>(orig_h);
    dst.resize(n);
    if (rot == 90) {
        for (int v = 0; v < orig_h; ++v) {
            const int u_src = rot_w - 1 - v;
            float* dst_row = dst.data() + static_cast<size_t>(v) * static_cast<size_t>(orig_w);
            for (int u = 0; u < orig_w; ++u) {
                dst_row[u] = src_rot[static_cast<size_t>(u) * static_cast<size_t>(rot_w) +
                                     static_cast<size_t>(u_src)];
            }
        }
    } else if (rot == 180) {
        for (int v = 0; v < orig_h; ++v) {
            const float* src_row = src_rot + static_cast<size_t>(orig_h - 1 - v) * static_cast<size_t>(rot_w);
            float* dst_row = dst.data() + static_cast<size_t>(v) * static_cast<size_t>(orig_w);
            for (int u = 0; u < orig_w; ++u) {
                dst_row[u] = src_row[orig_w - 1 - u];
            }
        }
    } else if (rot == 270) {
        for (int v = 0; v < orig_h; ++v) {
            float* dst_row = dst.data() + static_cast<size_t>(v) * static_cast<size_t>(orig_w);
            for (int u = 0; u < orig_w; ++u) {
                const int v_src = orig_w - 1 - u;
                dst_row[u] = src_rot[static_cast<size_t>(v_src) * static_cast<size_t>(rot_w) +
                                     static_cast<size_t>(v)];
            }
        }
    } else {
        std::memcpy(dst.data(), src_rot, n * sizeof(float));
    }
}

}  // namespace pocketscan

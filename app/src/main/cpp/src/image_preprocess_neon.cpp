#include "image_preprocess_neon.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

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

void ResizeAndNormalizeRgbNeon(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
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
                const float fx = std::clamp((static_cast<float>(dx + k) + 0.5f) * scale_x - 0.5f,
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

}  // namespace pocketscan

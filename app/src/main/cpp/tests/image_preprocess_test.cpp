#include <gtest/gtest.h>

#include <tuple>
#include <vector>

#include "image_preprocess_neon.h"
#include "test_helpers.h"

namespace pocketscan {
namespace {

TEST(ImagePreprocessTest, Yuv420ToRgb888MatchesScalarAcrossStridesAndWidths) {
    // Test both 16-pixel aligned (64x48) and unaligned (67x35) dimensions with stride padding
    for (const auto& [w, h, pad] : std::vector<std::tuple<int, int, int>>{
             {64, 48, 0}, {64, 48, 8}, {67, 35, 5}}) {
        MockYuvImage img;
        img.AllocateI420(w, h, pad);

        std::vector<uint8_t> rgb_neon(static_cast<size_t>(w * h * 3), 0);
        std::vector<uint8_t> rgb_scalar(static_cast<size_t>(w * h * 3), 0);

        Yuv420ToRgb888Neon(
            img.y_plane.data(),
            img.u_plane.data(),
            img.v_plane.data(),
            w,
            h,
            img.y_stride,
            img.uv_stride,
            img.uv_pixel_stride,
            rgb_neon.data());

        Yuv420ToRgb888Scalar(
            img.y_plane.data(),
            img.u_plane.data(),
            img.v_plane.data(),
            w,
            h,
            img.y_stride,
            img.uv_stride,
            img.uv_pixel_stride,
            rgb_scalar.data());

        EXPECT_EQ(rgb_neon, rgb_scalar) << "Mismatch at w=" << w << ", h=" << h;
    }

    // Test NV21 semi-planar layout (uv_pixel_stride = 2, interleaved VU)
    const int w = 48;
    const int h = 32;
    std::vector<uint8_t> y_plane(static_cast<size_t>(w * h), 180);
    std::vector<uint8_t> vu_interleaved(static_cast<size_t>(w * (h / 2)), 0);
    for (size_t i = 0; i < vu_interleaved.size(); i += 2) {
        vu_interleaved[i + 0] = 200;  // V
        vu_interleaved[i + 1] = 90;   // U
    }

    std::vector<uint8_t> rgb_neon(static_cast<size_t>(w * h * 3), 0);
    std::vector<uint8_t> rgb_scalar(static_cast<size_t>(w * h * 3), 0);

    Yuv420ToRgb888Neon(
        y_plane.data(),
        vu_interleaved.data() + 1,
        vu_interleaved.data(),
        w,
        h,
        w,
        w,
        2,
        rgb_neon.data());

    Yuv420ToRgb888Scalar(
        y_plane.data(),
        vu_interleaved.data() + 1,
        vu_interleaved.data(),
        w,
        h,
        w,
        w,
        2,
        rgb_scalar.data());

    EXPECT_EQ(rgb_neon, rgb_scalar);
    // Since V > 128 and U < 128, R should be > Y and B should be < Y
    EXPECT_GT(rgb_neon[0], 180);
    EXPECT_LT(rgb_neon[2], 180);
}

TEST(ImagePreprocessTest, ResizeAndNormalizeRgbNeonProducesCorrectImageNetTensor) {
    const int src_w = 128;
    const int src_h = 96;
    const int dst_w = 64;
    const int dst_h = 64;

    // Constant color RGB = (255, 128, 0)
    std::vector<uint8_t> src_rgb(static_cast<size_t>(src_w * src_h * 3));
    for (int i = 0; i < src_w * src_h; ++i) {
        src_rgb[static_cast<size_t>(i * 3 + 0)] = 255;
        src_rgb[static_cast<size_t>(i * 3 + 1)] = 128;
        src_rgb[static_cast<size_t>(i * 3 + 2)] = 0;
    }

    std::vector<float> norm_tensor(static_cast<size_t>(dst_w * dst_h * 3), 0.0f);
    std::vector<uint8_t> resized_rgb(static_cast<size_t>(dst_w * dst_h * 3), 0);

    ResizeAndNormalizeRgbNeon(
        src_rgb.data(),
        src_w,
        src_h,
        dst_w,
        dst_h,
        norm_tensor.data(),
        resized_rgb.data());

    const float expected_r = (1.0f - 0.485f) / 0.229f;
    const float expected_g = (128.0f / 255.0f - 0.456f) / 0.224f;
    const float expected_b = (0.0f - 0.406f) / 0.225f;

    for (int i = 0; i < dst_w * dst_h; ++i) {
        EXPECT_NEAR(norm_tensor[static_cast<size_t>(i * 3 + 0)], expected_r, 1e-4f);
        EXPECT_NEAR(norm_tensor[static_cast<size_t>(i * 3 + 1)], expected_g, 1e-4f);
        EXPECT_NEAR(norm_tensor[static_cast<size_t>(i * 3 + 2)], expected_b, 1e-4f);

        EXPECT_EQ(resized_rgb[static_cast<size_t>(i * 3 + 0)], 255);
        EXPECT_EQ(resized_rgb[static_cast<size_t>(i * 3 + 1)], 128);
        EXPECT_EQ(resized_rgb[static_cast<size_t>(i * 3 + 2)], 0);
    }
}

TEST(ImagePreprocessTest, RotateRgbAndUnrotateFloatMapRoundTripAllAngles) {
    constexpr int W = 7;
    constexpr int H = 5;
    std::vector<uint8_t> rgb(W * H * 3);
    for (int v = 0; v < H; ++v) {
        for (int u = 0; u < W; ++u) {
            const size_t idx = static_cast<size_t>(v * W + u) * 3u;
            rgb[idx + 0] = static_cast<uint8_t>(u * 30 + 1);
            rgb[idx + 1] = static_cast<uint8_t>(v * 40 + 2);
            rgb[idx + 2] = static_cast<uint8_t>((u + v) * 10 + 3);
        }
    }

    for (int rot : {0, 90, 180, 270}) {
        std::vector<uint8_t> rot_rgb;
        int rw = 0;
        int rh = 0;
        RotateRgb888Cw(rgb.data(), W, H, rot, rot_rgb, rw, rh);
        if (rot == 90 || rot == 270) {
            ASSERT_EQ(rw, H);
            ASSERT_EQ(rh, W);
        } else {
            ASSERT_EQ(rw, W);
            ASSERT_EQ(rh, H);
        }

        // Verify orientation on (0,0) and (W-1,0)
        if (rot == 90) {
            // (0,0) -> (H-1, 0), (W-1, 0) -> (H-1, W-1)
            EXPECT_EQ(rot_rgb[static_cast<size_t>(H - 1) * 3u + 0u], rgb[0]);
            EXPECT_EQ(rot_rgb[(static_cast<size_t>(W - 1) * H + (H - 1)) * 3u + 0u],
                      rgb[static_cast<size_t>(W - 1) * 3u + 0u]);
        }

        // Convert rotated RGB channel 0 + 0.5*ch1 into float map and unrotate back
        std::vector<float> rot_f(static_cast<size_t>(rw * rh));
        for (size_t i = 0; i < rot_f.size(); ++i) {
            rot_f[i] = static_cast<float>(rot_rgb[i * 3 + 0]) +
                       0.01f * static_cast<float>(rot_rgb[i * 3 + 1]);
        }
        std::vector<float> unrot_f;
        UnrotateFloatMapCw(rot_f.data(), rw, rh, rot, unrot_f, W, H);
        ASSERT_EQ(unrot_f.size(), static_cast<size_t>(W * H));
        for (int i = 0; i < W * H; ++i) {
            const float expected =
                static_cast<float>(rgb[static_cast<size_t>(i) * 3u + 0u]) +
                0.01f * static_cast<float>(rgb[static_cast<size_t>(i) * 3u + 1u]);
            EXPECT_FLOAT_EQ(unrot_f[static_cast<size_t>(i)], expected);
        }
    }
}

}  // namespace
}  // namespace pocketscan

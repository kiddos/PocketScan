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

}  // namespace
}  // namespace pocketscan

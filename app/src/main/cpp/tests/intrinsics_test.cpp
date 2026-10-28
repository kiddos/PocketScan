#include <gtest/gtest.h>

#include "keyframe_packet.h"

namespace pocketscan {
namespace {

TEST(IntrinsicsTest, ScalesFocalLengthAndPrincipalPointAccurately) {
    const Intrinsics cpu_k{500.0f, 500.0f, 320.0f, 240.0f, 640, 480};

    const Intrinsics k_384 = cpu_k.ScaleTo(384, 384);
    EXPECT_EQ(k_384.width, 384);
    EXPECT_EQ(k_384.height, 384);
    EXPECT_FLOAT_EQ(k_384.fx, 500.0f * (384.0f / 640.0f));
    EXPECT_FLOAT_EQ(k_384.fy, 500.0f * (384.0f / 480.0f));
    EXPECT_FLOAT_EQ(k_384.cx, 320.0f * (384.0f / 640.0f));
    EXPECT_FLOAT_EQ(k_384.cy, 240.0f * (384.0f / 480.0f));

    const Intrinsics k_256 = cpu_k.ScaleTo(256, 256);
    EXPECT_EQ(k_256.width, 256);
    EXPECT_EQ(k_256.height, 256);
    EXPECT_FLOAT_EQ(k_256.fx, 200.0f);
    EXPECT_FLOAT_EQ(k_256.cx, 128.0f);

    const Intrinsics zero_k{};
    const Intrinsics invalid_scaled = zero_k.ScaleTo(384, 384);
    EXPECT_FLOAT_EQ(invalid_scaled.fx, 0.0f);
    EXPECT_EQ(invalid_scaled.width, 384);
}

}  // namespace
}  // namespace pocketscan

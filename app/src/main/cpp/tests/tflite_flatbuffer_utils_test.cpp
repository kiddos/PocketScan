#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "depth_estimator.h"
#include "test_helpers.h"
#include "tflite_flatbuffer_utils.h"

namespace pocketscan {
namespace {

TEST(TfliteFlatBufferUtilsTest, RejectsInvalidOrTruncatedBuffers) {
    std::vector<TfliteFlatBufferTensorDesc> inputs;
    std::vector<TfliteFlatBufferTensorDesc> outputs;

    EXPECT_FALSE(DetectBuiltinImageNetNormalization(nullptr, 0));
    EXPECT_FALSE(ParseTfliteFlatBufferSubgraph0(nullptr, 0, inputs, outputs));

    const uint8_t short_buf[8] = {0, 0, 0, 0, 'T', 'F', 'L', '3'};
    EXPECT_FALSE(DetectBuiltinImageNetNormalization(short_buf, sizeof(short_buf)));
    EXPECT_FALSE(ParseTfliteFlatBufferSubgraph0(short_buf, sizeof(short_buf), inputs, outputs));

    const uint8_t bad_magic[32] = {16, 0, 0, 0, 'B', 'A', 'D', '!'};
    EXPECT_FALSE(DetectBuiltinImageNetNormalization(bad_magic, sizeof(bad_magic)));
    EXPECT_FALSE(ParseTfliteFlatBufferSubgraph0(bad_magic, sizeof(bad_magic), inputs, outputs));
}

TEST(TfliteFlatBufferUtilsTest, ParsesRealModelsAndDetectsBuiltinNorm) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty()) << "app/src/main/assets/models directory not found";

    struct ModelExpectation {
        const char* filename;
        std::vector<int32_t> expected_input_dims;
        size_t min_outputs;
        bool check_builtin_norm;
        bool expected_builtin_norm;
    };

    const std::vector<ModelExpectation> cases = {
        {"depth_anything_v2_small_fp16.tflite", {1, 518, 518, 3}, 1, false, false},
        {"distill_any_depth_small_fp16.tflite", {1, 518, 518, 3}, 1, true, true},
        {"moge_2_vits_normal.tflite", {1, 3, 448, 448}, 2, false, false},
        {"depth_pro_2_small_512.tflite", {1, 512, 512, 3}, 1, true, true},
        {"da3_small_504.tflite", {1, 504, 504, 3}, 1, true, true},
    };

    for (const auto& tc : cases) {
        const std::string path = (models_dir / tc.filename).string();
        const auto bytes = DepthEstimator::LoadFileIntoBuffer(path);
        ASSERT_FALSE(bytes.empty()) << "Failed to read " << path;

        std::vector<TfliteFlatBufferTensorDesc> inputs;
        std::vector<TfliteFlatBufferTensorDesc> outputs;
        ASSERT_TRUE(ParseTfliteFlatBufferSubgraph0(bytes.data(), bytes.size(), inputs, outputs))
            << "Failed to parse " << tc.filename;
        ASSERT_EQ(inputs.size(), 1u) << tc.filename;
        EXPECT_EQ(inputs[0].dims, tc.expected_input_dims) << tc.filename;
        EXPECT_EQ(inputs[0].type, TfliteFlatBufferTensorType::kFloat32) << tc.filename;
        EXPECT_GE(outputs.size(), tc.min_outputs) << tc.filename;
        EXPECT_EQ(outputs[0].type, TfliteFlatBufferTensorType::kFloat32) << tc.filename;

        if (tc.check_builtin_norm) {
            EXPECT_EQ(
                DetectBuiltinImageNetNormalization(bytes.data(), bytes.size()),
                tc.expected_builtin_norm)
                << tc.filename;
        }
    }
}

}  // namespace
}  // namespace pocketscan

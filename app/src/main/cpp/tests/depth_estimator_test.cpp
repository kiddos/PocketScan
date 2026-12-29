#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "depth_estimator.h"
#include "test_helpers.h"

namespace pocketscan {
namespace {

TEST(DepthEstimatorTest, LoadsDepthModelsWithGpuDelegateOptions) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty()) << "app/src/main/assets/models directory not found";

    // 1. Test Depth Anything V2 Small FP16 (518x518)
    {
        DepthEstimator estimator;
        const std::string da2_path =
            (models_dir / "depth_anything_v2_small_fp16.tflite").string();
        ASSERT_TRUE(estimator.Initialize(nullptr, da2_path, "/tmp/pocketscan_shader_cache"));
        EXPECT_TRUE(estimator.IsInitialized());
        EXPECT_EQ(estimator.GetActiveBackend(), DepthBackendDelegate::kGpuDelegateV2Fp16);
        EXPECT_EQ(estimator.GetInputWidth(), 518);
        EXPECT_EQ(estimator.GetInputHeight(), 518);
        EXPECT_EQ(estimator.GetInputChannels(), 3);
        EXPECT_EQ(estimator.GetOutputWidth(), 518);
        EXPECT_EQ(estimator.GetOutputHeight(), 518);

        const auto& diag = estimator.GetDelegateDiagnostics();
        EXPECT_TRUE(diag.gpu_fp16_enabled);
        EXPECT_TRUE(diag.gpu_fast_single_answer);
        EXPECT_TRUE(diag.gpu_min_latency);
        EXPECT_TRUE(diag.gpu_serialization_enabled);
        EXPECT_EQ(diag.gpu_model_token, "pocketscan_depth_v2_fp16");

        std::vector<float> input_tensor(518u * 518u * 3u, 0.25f);
        std::vector<float> out_disparity(518u * 518u, 0.0f);
        ASSERT_TRUE(estimator.PredictDisparity(input_tensor.data(), out_disparity.data()));
        EXPECT_GE(estimator.GetLastInferenceMs(), 0.0f);

        for (float d : out_disparity) {
            ASSERT_TRUE(std::isfinite(d));
            EXPECT_GT(d, 0.0f);
        }

        // Also test inference at 384x384 target resolution
        std::vector<float> input_384(384u * 384u * 3u, 0.1f);
        std::vector<float> out_384(384u * 384u, 0.0f);
        ASSERT_TRUE(estimator.PredictDisparity(input_384.data(), 384, 384, out_384.data()));
        EXPECT_GT(out_384[0], 0.0f);
    }

    // 2. Test Distill-Any-Depth Small FP16 (518x518 NHWC)
    {
        DepthEstimator estimator;
        const std::string dad_path =
            (models_dir / "distill_any_depth_small_fp16.tflite").string();
        ASSERT_TRUE(estimator.InitializeFromFile(dad_path, "/tmp/pocketscan_shader_cache"));
        EXPECT_TRUE(estimator.IsInitialized());
        EXPECT_FALSE(estimator.IsInputNchw());
        EXPECT_FALSE(estimator.IsMogeMultiOutput());
        EXPECT_TRUE(estimator.HasBuiltinImageNetNormalization());
        EXPECT_EQ(estimator.GetInputWidth(), 518);
        EXPECT_EQ(estimator.GetInputHeight(), 518);
        EXPECT_EQ(estimator.GetInputChannels(), 3);
        EXPECT_EQ(estimator.GetOutputWidth(), 518);
        EXPECT_EQ(estimator.GetOutputHeight(), 518);

        std::vector<float> input_518(518u * 518u * 3u, 0.25f);
        std::vector<float> out_518(518u * 518u, 0.0f);
        ASSERT_TRUE(estimator.PredictDisparity(input_518.data(), out_518.data()));
        for (float d : out_518) {
            ASSERT_TRUE(std::isfinite(d));
            EXPECT_GT(d, 0.0f);
        }
    }

    // 4. Test MoGe-2 ViT-S LiteRT (448x448 NCHW, 4-output metric geometry graph)
    {
        DepthEstimator estimator;
        const std::string moge_path =
            (models_dir / "moge_2_vits_normal.tflite").string();
        ASSERT_TRUE(estimator.InitializeFromFile(moge_path, "/tmp/pocketscan_shader_cache"));
        EXPECT_TRUE(estimator.IsInitialized());
        EXPECT_TRUE(estimator.IsInputNchw());
        EXPECT_TRUE(estimator.IsMogeMultiOutput());
        EXPECT_TRUE(estimator.HasBuiltinImageNetNormalization());
        EXPECT_EQ(estimator.GetInputWidth(), 448);
        EXPECT_EQ(estimator.GetInputHeight(), 448);
        EXPECT_EQ(estimator.GetInputChannels(), 3);
        EXPECT_EQ(estimator.GetOutputWidth(), 448);
        EXPECT_EQ(estimator.GetOutputHeight(), 448);

        std::vector<float> input_448(448u * 448u * 3u, 0.5f);
        std::vector<float> out_448(448u * 448u, 0.0f);
        ASSERT_TRUE(estimator.PredictDisparity(input_448.data(), out_448.data()));
        for (float d : out_448) {
            ASSERT_TRUE(std::isfinite(d));
            EXPECT_GT(d, 0.0f);
        }
    }

    // 4. Test Depth Pro 2 Small (512x512 NHWC)
    {
        DepthEstimator estimator;
        const std::string dp2_path =
            (models_dir / "depth_pro_2_small_512.tflite").string();
        ASSERT_TRUE(estimator.InitializeFromFile(dp2_path, "/tmp/pocketscan_shader_cache"));
        EXPECT_TRUE(estimator.IsInitialized());
        EXPECT_FALSE(estimator.IsInputNchw());
        EXPECT_FALSE(estimator.IsMogeMultiOutput());
        EXPECT_TRUE(estimator.HasBuiltinImageNetNormalization());
        EXPECT_EQ(estimator.GetInputWidth(), 512);
        EXPECT_EQ(estimator.GetInputHeight(), 512);
        EXPECT_EQ(estimator.GetInputChannels(), 3);
        EXPECT_EQ(estimator.GetOutputWidth(), 512);
        EXPECT_EQ(estimator.GetOutputHeight(), 512);

        std::vector<float> input_512(512u * 512u * 3u, 0.25f);
        std::vector<float> out_512(512u * 512u, 0.0f);
        ASSERT_TRUE(estimator.PredictDisparity(input_512.data(), out_512.data()));
        for (float d : out_512) {
            ASSERT_TRUE(std::isfinite(d));
            EXPECT_GT(d, 0.0f);
        }
    }

    // 5. Test Depth Anything 3 Small (504x504 NHWC, direct depth -> disparity)
    {
        DepthEstimator estimator;
        const std::string da3_path =
            (models_dir / "da3_small_504.tflite").string();
        ASSERT_TRUE(estimator.InitializeFromFile(da3_path, "/tmp/pocketscan_shader_cache"));
        EXPECT_TRUE(estimator.IsInitialized());
        EXPECT_FALSE(estimator.IsInputNchw());
        EXPECT_FALSE(estimator.IsMogeMultiOutput());
        EXPECT_TRUE(estimator.IsDirectDepthOutput());
        EXPECT_TRUE(estimator.HasBuiltinImageNetNormalization());
        EXPECT_EQ(estimator.GetInputWidth(), 504);
        EXPECT_EQ(estimator.GetInputHeight(), 504);
        EXPECT_EQ(estimator.GetInputChannels(), 3);
        EXPECT_EQ(estimator.GetOutputWidth(), 504);
        EXPECT_EQ(estimator.GetOutputHeight(), 504);

        std::vector<float> input_504(504u * 504u * 3u, 0.25f);
        std::vector<float> out_504(504u * 504u, 0.0f);
        ASSERT_TRUE(estimator.PredictDisparity(input_504.data(), out_504.data()));
        for (float d : out_504) {
            ASSERT_TRUE(std::isfinite(d));
            EXPECT_GT(d, 0.0f);
        }
    }
}

TEST(DepthEstimatorTest, HardwareDelegateFallbackChainGpuToXnnpackToCpu) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string da2_path = (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    // 1. Simulate GPU Delegate V2 failure -> must fall back to XNNPACK with 4 threads
    {
        DepthEstimator estimator;
        DepthEstimatorOptions opts;
        opts.simulate_gpu_delegate_failure = true;
        opts.num_cpu_threads = 4;

        ASSERT_TRUE(estimator.InitializeFromFile(da2_path, "", opts));
        EXPECT_EQ(estimator.GetActiveBackend(), DepthBackendDelegate::kXnnpackCpu);
        EXPECT_EQ(estimator.GetDelegateDiagnostics().xnnpack_num_threads, 4);

        std::vector<float> input_tensor(518u * 518u * 3u, 0.0f);
        std::vector<float> out_disparity(518u * 518u, 0.0f);
        EXPECT_TRUE(estimator.PredictDisparity(input_tensor.data(), out_disparity.data()));
        EXPECT_GT(out_disparity[259 * 518 + 259], 0.0f);
    }

    // 2. Simulate both GPU and XNNPACK failure -> must fall back to Default 4-thread CPU
    {
        DepthEstimator estimator;
        DepthEstimatorOptions opts;
        opts.simulate_gpu_delegate_failure = true;
        opts.simulate_xnnpack_delegate_failure = true;
        opts.num_cpu_threads = 4;

        ASSERT_TRUE(estimator.InitializeFromFile(da2_path, "", opts));
        EXPECT_EQ(estimator.GetActiveBackend(), DepthBackendDelegate::kDefaultCpu);
    }

    // 3. Reject invalid/corrupt model buffer cleanly
    {
        DepthEstimator estimator;
        const uint8_t bad_bytes[32] = {0, 1, 2, 3, 4, 5, 6, 7};
        EXPECT_FALSE(estimator.InitializeFromBuffer(bad_bytes, sizeof(bad_bytes)));
        EXPECT_FALSE(estimator.IsInitialized());
        EXPECT_EQ(estimator.GetActiveBackend(), DepthBackendDelegate::kNone);
    }
}

TEST(DepthEstimatorTest, LoadsTableSceneImagesAndOutputsDepthPredictionVisualization) {
    const auto scene_dir = GetTableSceneDir();
    ASSERT_FALSE(scene_dir.empty()) << "data/table_scene directory not found";
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty()) << "app/src/main/assets/models directory not found";

    // Load first 5 representative frames from table_scene
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 5);
    ASSERT_FALSE(manifest.empty()) << "No images found in table_scene manifest";
    EXPECT_GE(manifest.size(), 3u);

    // Determine output directory: test-result/depth-estimation
    const std::filesystem::path project_root = scene_dir.parent_path().parent_path();
    const std::filesystem::path output_dir = project_root / "test-result" / "depth-estimation";
    std::filesystem::create_directories(output_dir);
    ASSERT_TRUE(std::filesystem::exists(output_dir));

    const std::filesystem::path cwd_output_dir =
        std::filesystem::current_path() / "test-result" / "depth-estimation";
    if (cwd_output_dir != output_dir) {
        std::filesystem::create_directories(cwd_output_dir);
    }

    // Initialize DepthEstimator with Depth Anything V2 Small (FP16)
    DepthEstimator da2_estimator;
    const std::string da2_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();
    ASSERT_TRUE(da2_estimator.InitializeFromFile(da2_path, "/tmp/pocketscan_shader_cache"));
    EXPECT_TRUE(da2_estimator.IsInitialized());

    // Also initialize Distill-Any-Depth Small (518px) for comparison
    DepthEstimator dad_estimator;
    const std::string dad_path =
        (models_dir / "distill_any_depth_small_fp16.tflite").string();
    ASSERT_TRUE(dad_estimator.InitializeFromFile(dad_path, "/tmp/pocketscan_shader_cache"));
    EXPECT_TRUE(dad_estimator.IsInitialized());

    for (size_t i = 0; i < manifest.size(); ++i) {
        const auto& entry = manifest[i];
        const std::filesystem::path img_path = scene_dir / entry.relative_rgb_path;
        const std::string stem = img_path.stem().string();

        int src_w = 0;
        int src_h = 0;
        std::vector<uint8_t> src_rgb;
        ASSERT_TRUE(DecodePngRgb888(img_path, src_w, src_h, src_rgb))
            << "Failed to decode PNG: " << img_path;
        ASSERT_GT(src_w, 0);
        ASSERT_GT(src_h, 0);

        // Preprocess and predict disparity with Depth Anything V2 at original resolution
        std::vector<float> da2_disparity;
        std::vector<uint8_t> resized_rgb;
        ASSERT_TRUE(da2_estimator.PreprocessAndPredictDisparity(
            src_rgb.data(),
            src_w,
            src_h,
            da2_disparity,
            src_w,
            src_h,
            &resized_rgb));
        ASSERT_EQ(da2_disparity.size(), static_cast<size_t>(src_w * src_h));

        // Validate predicted disparity values
        float min_d = std::numeric_limits<float>::infinity();
        float max_d = -std::numeric_limits<float>::infinity();
        for (float d : da2_disparity) {
            ASSERT_TRUE(std::isfinite(d));
            EXPECT_GT(d, 0.0f);
            min_d = std::min(min_d, d);
            max_d = std::max(max_d, d);
        }
        EXPECT_GT(max_d, min_d);

        // 1. Colorized depth prediction image (Turbo colormap RGB)
        std::vector<uint8_t> depth_rgb;
        ColorizeDisparityTurbo(da2_disparity.data(), src_w, src_h, depth_rgb);
        ASSERT_EQ(depth_rgb.size(), static_cast<size_t>(src_w * src_h * 3));

        // 2. Grayscale depth prediction image (8-bit normalized)
        std::vector<uint8_t> depth_gray;
        NormalizeDisparityToGrayscale(da2_disparity.data(), src_w, src_h, depth_gray);
        ASSERT_EQ(depth_gray.size(), static_cast<size_t>(src_w * src_h));

        // 3. Side-by-side comparison: [Original RGB | Predicted Depth (Turbo)]
        const int comp_w = src_w * 2;
        std::vector<uint8_t> side_by_side(static_cast<size_t>(comp_w * src_h * 3));
        for (int y = 0; y < src_h; ++y) {
            const size_t row_src_off = static_cast<size_t>(y * src_w * 3);
            const size_t row_dst_off = static_cast<size_t>(y * comp_w * 3);
            // Copy left: source RGB
            std::memcpy(
                side_by_side.data() + row_dst_off,
                src_rgb.data() + row_src_off,
                static_cast<size_t>(src_w * 3));
            // Copy right: depth colormap RGB
            std::memcpy(
                side_by_side.data() + row_dst_off + static_cast<size_t>(src_w * 3),
                depth_rgb.data() + row_src_off,
                static_cast<size_t>(src_w * 3));
        }

        // 4. Also predict with Distill-Any-Depth Small (518px) for comparison
        std::vector<float> dad_disparity;
        ASSERT_TRUE(dad_estimator.PreprocessAndPredictDisparity(
            src_rgb.data(),
            src_w,
            src_h,
            dad_disparity,
            src_w,
            src_h));
        std::vector<uint8_t> dad_depth_rgb;
        ColorizeDisparityTurbo(dad_disparity.data(), src_w, src_h, dad_depth_rgb);

        // Save output images
        const std::filesystem::path out_depth = output_dir / (stem + "_depth.png");
        const std::filesystem::path out_depth_gray = output_dir / (stem + "_depth_gray.png");
        const std::filesystem::path out_comparison = output_dir / (stem + "_comparison.png");
        const std::filesystem::path out_direct = output_dir / (stem + ".png");
        const std::filesystem::path out_dad = output_dir / (stem + "_distill_depth.png");

        EXPECT_TRUE(SavePngRgb888(out_depth, src_w, src_h, depth_rgb));
        EXPECT_TRUE(SavePngGrayscale8(out_depth_gray, src_w, src_h, depth_gray));
        EXPECT_TRUE(SavePngRgb888(out_comparison, comp_w, src_h, side_by_side));
        EXPECT_TRUE(SavePngRgb888(out_direct, src_w, src_h, depth_rgb));
        EXPECT_TRUE(SavePngRgb888(out_dad, src_w, src_h, dad_depth_rgb));

        EXPECT_TRUE(std::filesystem::exists(out_depth));
        EXPECT_GT(std::filesystem::file_size(out_depth), 0u);
        EXPECT_TRUE(std::filesystem::exists(out_depth_gray));
        EXPECT_GT(std::filesystem::file_size(out_depth_gray), 0u);
        EXPECT_TRUE(std::filesystem::exists(out_comparison));
        EXPECT_GT(std::filesystem::file_size(out_comparison), 0u);
        EXPECT_TRUE(std::filesystem::exists(out_direct));
        EXPECT_GT(std::filesystem::file_size(out_direct), 0u);
        EXPECT_TRUE(std::filesystem::exists(out_dad));
        EXPECT_GT(std::filesystem::file_size(out_dad), 0u);

        if (cwd_output_dir != output_dir) {
            SavePngRgb888(cwd_output_dir / (stem + "_depth.png"), src_w, src_h, depth_rgb);
            SavePngGrayscale8(cwd_output_dir / (stem + "_depth_gray.png"), src_w, src_h, depth_gray);
            SavePngRgb888(cwd_output_dir / (stem + "_comparison.png"), comp_w, src_h, side_by_side);
            SavePngRgb888(cwd_output_dir / (stem + ".png"), src_w, src_h, depth_rgb);
            SavePngRgb888(cwd_output_dir / (stem + "_distill_depth.png"), src_w, src_h, dad_depth_rgb);
        }
    }
}

TEST(DepthEstimatorTest, ReportsBackendNameAndProbesGpuNnapiXnnpackOrder) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string da2_path = (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    DepthEstimator estimator;
    DepthEstimatorOptions opts;
    opts.enable_gpu_delegate = true;
    opts.enable_nnapi_fallback = true;
    opts.enable_xnnpack_fallback = true;
    opts.simulate_gpu_delegate_failure = true;
    opts.num_cpu_threads = 4;

    ASSERT_TRUE(estimator.InitializeFromFile(da2_path, "", opts));
    // On host, NNAPI succeeds (stub) before XNNPACK; if NNAPI is simulated to fail, falls back to XNNPACK
    EXPECT_EQ(estimator.GetActiveBackend(), DepthBackendDelegate::kNnapi);
    EXPECT_STREQ(estimator.GetActiveBackendName(), "NNAPI_NPU_GPU");
    EXPECT_NE(estimator.GetLastBackendSummary().find("gpu=simulated_fail"), std::string::npos);

    DepthEstimator estimator_xnn;
    opts.simulate_nnapi_delegate_failure = true;
    ASSERT_TRUE(estimator_xnn.InitializeFromFile(da2_path, "", opts));
    EXPECT_EQ(estimator_xnn.GetActiveBackend(), DepthBackendDelegate::kXnnpackCpu);
    EXPECT_STREQ(estimator_xnn.GetActiveBackendName(), "XNNPACK_CPU");
    EXPECT_NE(estimator_xnn.GetLastBackendSummary().find("nnapi=simulated_fail"), std::string::npos);
}

TEST(DepthEstimatorTest, PreservesDirectDepthOutputOption) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string da2_path = (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    DepthEstimator estimator;
    DepthEstimatorOptions opts;
    opts.output_is_direct_depth = true;
    ASSERT_TRUE(estimator.InitializeFromFile(da2_path, "", opts));
    EXPECT_TRUE(estimator.IsDirectDepthOutput());
}

}  // namespace
}  // namespace pocketscan

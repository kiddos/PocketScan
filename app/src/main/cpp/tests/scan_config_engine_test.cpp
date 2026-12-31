#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "jni_bridge.h"
#include "reconstruction_pipeline.h"
#include "scan_config.h"
#include "test_helpers.h"

namespace pocketscan {
namespace {

// ============================================================================
// Mock JNI Environment with ByteArray & FloatArray Support for Phase 5.3 Tests
// ============================================================================

struct MockJString : public _jstring {
    std::string value;
    explicit MockJString(std::string v) : value(std::move(v)) {}
};

struct MockJClass : public _jclass {
    std::string class_name;
    explicit MockJClass(std::string name) : class_name(std::move(name)) {}
};

struct MockJByteArray : public _jbyteArray {
    std::vector<jbyte> data;
    explicit MockJByteArray(jsize len) : data(static_cast<size_t>(std::max(0, len)), 0) {}
};

struct MockJFloatArray : public _jfloatArray {
    std::vector<jfloat> data;
    explicit MockJFloatArray(jsize len) : data(static_cast<size_t>(std::max(0, len)), 0.0f) {}
};

enum class MockObjectKind {
    kUnknown = 0,
    kScanProgress = 1,
    kMeshExportSummary = 2,
};

struct MockCreatedObject : public _jobject {
    MockObjectKind kind = MockObjectKind::kUnknown;

    int keyframe_count = 0;
    float last_inference_ms = 0.0f;
    float last_scale_factor = 0.0f;
    int matched_sparse_points = 0;
    int tracking_state = 0;
    float pos_x = 0.0f;
    float pos_y = 0.0f;
    float pos_z = 0.0f;
    float trans_x = 0.0f;
    float trans_y = 0.0f;
    float trans_z = 0.0f;
    float trans_distance = 0.0f;
    int live_arcore_points = 0;
    int live_sift_points = 0;
    float tsdf_memory_mb = 0.0f;
    float tsdf_memory_limit_mb = 0.0f;
    float process_rss_mb = 0.0f;
    bool tsdf_memory_budget_reached = false;

    bool success = false;
    int vertex_count = 0;
    int triangle_count = 0;
    std::string glb_path;
    std::string obj_path;
    std::string error_message;
};

struct MockJniState {
    MockJClass scan_progress_cls{"app/kiddos/pocketscan/engine/ScanProgress"};
    MockJClass mesh_summary_cls{"app/kiddos/pocketscan/engine/MeshExportSummary"};
    uintptr_t scan_progress_ctor_token = 0x2001;
    uintptr_t mesh_summary_ctor_token = 0x2002;

    std::vector<std::unique_ptr<MockJString>> strings;
    std::vector<std::unique_ptr<MockCreatedObject>> objects;
    std::vector<std::unique_ptr<MockJByteArray>> byte_arrays;
    std::vector<std::unique_ptr<MockJFloatArray>> float_arrays;
};

MockJniState* g_mock_jni = nullptr;

jclass MockFindClass(JNIEnv* /*env*/, const char* name) {
    if (!g_mock_jni || !name) return nullptr;
    const std::string cls_name(name);
    if (cls_name == "app/kiddos/pocketscan/engine/ScanProgress") {
        return &g_mock_jni->scan_progress_cls;
    }
    if (cls_name == "app/kiddos/pocketscan/engine/MeshExportSummary") {
        return &g_mock_jni->mesh_summary_cls;
    }
    return nullptr;
}

jboolean MockExceptionCheck(JNIEnv* /*env*/) { return JNI_FALSE; }
void MockExceptionClear(JNIEnv* /*env*/) {}
jobject MockNewGlobalRef(JNIEnv* /*env*/, jobject obj) { return obj; }
void MockDeleteGlobalRef(JNIEnv* /*env*/, jobject /*global_ref*/) {}
void MockDeleteLocalRef(JNIEnv* /*env*/, jobject /*local_ref*/) {}

jmethodID MockGetMethodID(
    JNIEnv* /*env*/,
    jclass clazz,
    const char* name,
    const char* sig) {
    if (!g_mock_jni || !clazz || !name || !sig) return nullptr;
    const std::string method_name(name);
    const std::string method_sig(sig);
    if (clazz == &g_mock_jni->scan_progress_cls &&
        method_name == "<init>" &&
        method_sig == "(IFFIIFFFFFFFIIFFFZ)V") {
        return reinterpret_cast<jmethodID>(g_mock_jni->scan_progress_ctor_token);
    }
    if (clazz == &g_mock_jni->mesh_summary_cls &&
        method_name == "<init>" &&
        method_sig == "(ZIILjava/lang/String;Ljava/lang/String;Ljava/lang/String;ZI)V") {
        return reinterpret_cast<jmethodID>(g_mock_jni->mesh_summary_ctor_token);
    }
    return nullptr;
}

jobject MockNewObjectV(
    JNIEnv* /*env*/,
    jclass clazz,
    jmethodID method_id,
    va_list args) {
    if (!g_mock_jni || !clazz || !method_id) return nullptr;
    auto obj = std::make_unique<MockCreatedObject>();
    const auto ctor_id = reinterpret_cast<uintptr_t>(method_id);

    if (clazz == &g_mock_jni->scan_progress_cls &&
        ctor_id == g_mock_jni->scan_progress_ctor_token) {
        obj->kind = MockObjectKind::kScanProgress;
        obj->keyframe_count = va_arg(args, jint);
        obj->last_inference_ms = static_cast<float>(va_arg(args, double));
        obj->last_scale_factor = static_cast<float>(va_arg(args, double));
        obj->matched_sparse_points = va_arg(args, jint);
        obj->tracking_state = va_arg(args, jint);
        obj->pos_x = static_cast<float>(va_arg(args, double));
        obj->pos_y = static_cast<float>(va_arg(args, double));
        obj->pos_z = static_cast<float>(va_arg(args, double));
        obj->trans_x = static_cast<float>(va_arg(args, double));
        obj->trans_y = static_cast<float>(va_arg(args, double));
        obj->trans_z = static_cast<float>(va_arg(args, double));
        obj->trans_distance = static_cast<float>(va_arg(args, double));
        obj->live_arcore_points = va_arg(args, jint);
        obj->live_sift_points = va_arg(args, jint);
        obj->tsdf_memory_mb = static_cast<float>(va_arg(args, double));
        obj->tsdf_memory_limit_mb = static_cast<float>(va_arg(args, double));
        obj->process_rss_mb = static_cast<float>(va_arg(args, double));
        obj->tsdf_memory_budget_reached = (va_arg(args, int) != 0);
    } else if (clazz == &g_mock_jni->mesh_summary_cls &&
               ctor_id == g_mock_jni->mesh_summary_ctor_token) {
        obj->kind = MockObjectKind::kMeshExportSummary;
        obj->success = (va_arg(args, int) != 0);
        obj->vertex_count = va_arg(args, jint);
        obj->triangle_count = va_arg(args, jint);
        auto* j_glb = static_cast<MockJString*>(va_arg(args, jstring));
        auto* j_obj = static_cast<MockJString*>(va_arg(args, jstring));
        auto* j_err = static_cast<MockJString*>(va_arg(args, jstring));
        if (j_glb) obj->glb_path = j_glb->value;
        if (j_obj) obj->obj_path = j_obj->value;
        if (j_err) obj->error_message = j_err->value;
        (void)va_arg(args, int);
        (void)va_arg(args, jint);
    }

    jobject raw_ptr = obj.get();
    g_mock_jni->objects.push_back(std::move(obj));
    return raw_ptr;
}

jstring MockNewStringUTF(JNIEnv* /*env*/, const char* bytes) {
    if (!g_mock_jni) return nullptr;
    auto str = std::make_unique<MockJString>(bytes ? std::string(bytes) : std::string());
    jstring raw_ptr = str.get();
    g_mock_jni->strings.push_back(std::move(str));
    return raw_ptr;
}

const char* MockGetStringUTFChars(JNIEnv* /*env*/, jstring str, jboolean* is_copy) {
    if (is_copy) *is_copy = JNI_FALSE;
    if (!str) return nullptr;
    return static_cast<MockJString*>(str)->value.c_str();
}

void MockReleaseStringUTFChars(JNIEnv* /*env*/, jstring /*str*/, const char* /*utf*/) {}

jbyteArray MockNewByteArray(JNIEnv* /*env*/, jsize len) {
    if (!g_mock_jni || len <= 0) return nullptr;
    auto arr = std::make_unique<MockJByteArray>(len);
    jbyteArray raw_ptr = arr.get();
    g_mock_jni->byte_arrays.push_back(std::move(arr));
    return raw_ptr;
}

void MockSetByteArrayRegion(
    JNIEnv* /*env*/,
    jbyteArray array,
    jsize start,
    jsize len,
    const jbyte* buf) {
    if (!array || !buf || start < 0 || len <= 0) return;
    auto* mock_arr = static_cast<MockJByteArray*>(array);
    if (static_cast<size_t>(start + len) <= mock_arr->data.size()) {
        std::memcpy(mock_arr->data.data() + start, buf, static_cast<size_t>(len));
    }
}

jfloatArray MockNewFloatArray(JNIEnv* /*env*/, jsize len) {
    if (!g_mock_jni || len <= 0) return nullptr;
    auto arr = std::make_unique<MockJFloatArray>(len);
    jfloatArray raw_ptr = arr.get();
    g_mock_jni->float_arrays.push_back(std::move(arr));
    return raw_ptr;
}

void MockSetFloatArrayRegion(
    JNIEnv* /*env*/,
    jfloatArray array,
    jsize start,
    jsize len,
    const jfloat* buf) {
    if (!array || !buf || start < 0 || len <= 0) return;
    auto* mock_arr = static_cast<MockJFloatArray*>(array);
    if (static_cast<size_t>(start + len) <= mock_arr->data.size()) {
        std::memcpy(
            mock_arr->data.data() + start,
            buf,
            static_cast<size_t>(len) * sizeof(jfloat));
    }
}

struct ScopedMockJniEnv {
    MockJniState state;
    JNINativeInterface native_interface{};
    JNIEnv env{};
    JNIInvokeInterface invoke_interface{};
    JavaVM vm{};

    static JNIEnv* s_active_env;

    static jint MockGetEnv(JavaVM* /*vm*/, void** out_env, jint /*version*/) {
        if (!out_env || !s_active_env) return JNI_ERR;
        *out_env = s_active_env;
        return JNI_OK;
    }

    ScopedMockJniEnv() {
        g_mock_jni = &state;
        std::memset(&native_interface, 0, sizeof(native_interface));
        native_interface.FindClass = &MockFindClass;
        native_interface.ExceptionCheck = &MockExceptionCheck;
        native_interface.ExceptionClear = &MockExceptionClear;
        native_interface.NewGlobalRef = &MockNewGlobalRef;
        native_interface.DeleteGlobalRef = &MockDeleteGlobalRef;
        native_interface.DeleteLocalRef = &MockDeleteLocalRef;
        native_interface.GetMethodID = &MockGetMethodID;
        native_interface.NewObjectV = &MockNewObjectV;
        native_interface.NewStringUTF = &MockNewStringUTF;
        native_interface.GetStringUTFChars = &MockGetStringUTFChars;
        native_interface.ReleaseStringUTFChars = &MockReleaseStringUTFChars;
        native_interface.NewByteArray = &MockNewByteArray;
        native_interface.SetByteArrayRegion = &MockSetByteArrayRegion;
        native_interface.NewFloatArray = &MockNewFloatArray;
        native_interface.SetFloatArrayRegion = &MockSetFloatArrayRegion;
        env.functions = &native_interface;

        std::memset(&invoke_interface, 0, sizeof(invoke_interface));
        invoke_interface.GetEnv = &MockGetEnv;
        vm.functions = &invoke_interface;
        s_active_env = &env;

        ClearJniCache(&env);
    }

    ~ScopedMockJniEnv() {
        ClearJniCache(&env);
        s_active_env = nullptr;
        g_mock_jni = nullptr;
    }

    jstring MakeJString(const std::string& s) {
        auto jstr = std::make_unique<MockJString>(s);
        jstring ptr = jstr.get();
        state.strings.push_back(std::move(jstr));
        return ptr;
    }
};

JNIEnv* ScopedMockJniEnv::s_active_env = nullptr;

// ============================================================================
// TC-P5.3-01: ScanConfig Voxel Presets (4.0mm / 6.0mm / 10.0mm) & Model Selector
// ============================================================================
TEST(ScanConfigEngineTest, ScanConfigPresetsAndModelSelectionContract) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    // 1. Verify ScanConfigSpec preset values match ScanConfig.kt VoxelQualityPreset
    EXPECT_FLOAT_EQ(
        ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kHighDetail), 0.0040f);
    EXPECT_FLOAT_EQ(
        ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kHighDetail), 0.0200f);

    EXPECT_FLOAT_EQ(
        ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kBalanced), 0.0060f);
    EXPECT_FLOAT_EQ(
        ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kBalanced), 0.0300f);

    EXPECT_FLOAT_EQ(
        ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kFast), 0.0100f);
    EXPECT_FLOAT_EQ(
        ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kFast), 0.0500f);

    EXPECT_STREQ(
        ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthAnythingV2Small),
        "models/depth_anything_v2_small_fp16.tflite");
    EXPECT_STREQ(
        ScanConfigSpec::GetModelAssetPath(DepthModelType::kDistillAnyDepthSmall),
        "models/distill_any_depth_small_fp16.tflite");
    EXPECT_STREQ(
        ScanConfigSpec::GetModelAssetPath(DepthModelType::kMoGe2VitS),
        "models/moge_2_vits_normal.tflite");
    EXPECT_STREQ(
        ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthPro2Small),
        "models/depth_pro_2_small_512.tflite");
    EXPECT_STREQ(
        ScanConfigSpec::GetModelAssetPath(DepthModelType::kDepthAnything3Small),
        "models/da3_small_504.tflite");
    EXPECT_STREQ(
        ScanConfigSpec::GetModelAssetPath(DepthModelType::kArcoreHardwareDepth),
        "arcore_hardware_depth");

    // 2. Verify NativeReconstructionEngine initializes cleanly with each preset and model
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());

    const VoxelQualityPreset presets[] = {
        VoxelQualityPreset::kHighDetail,
        VoxelQualityPreset::kBalanced,
        VoxelQualityPreset::kFast,
    };
    const DepthModelType models[] = {
        DepthModelType::kDepthAnythingV2Small,
        DepthModelType::kDistillAnyDepthSmall,
        DepthModelType::kMoGe2VitS,
        DepthModelType::kDepthPro2Small,
        DepthModelType::kDepthAnything3Small,
    };

    jstring j_cache_dir = mock_jni.MakeJString("/tmp/pocketscan_phase5_3_cache");

    for (const auto model_type : models) {
        const std::string rel_asset = ScanConfigSpec::GetModelAssetPath(model_type);
        const std::filesystem::path model_filename = std::filesystem::path(rel_asset).filename();
        const std::string full_model_path = (models_dir / model_filename).string();
        ASSERT_TRUE(std::filesystem::exists(full_model_path)) << full_model_path;
        jstring j_model_path = mock_jni.MakeJString(full_model_path);

        for (const auto preset : presets) {
            const float voxel_m = ScanConfigSpec::GetVoxelSizeMeters(preset);
            const float sdf_trunc_m = ScanConfigSpec::GetSdfTruncMeters(preset);

            const jlong handle =
                Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
                    env,
                    nullptr,
                    nullptr,
                    j_cache_dir,
                    j_model_path,
                    voxel_m,
                    sdf_trunc_m);
            ASSERT_NE(handle, 0L);

            auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
            EXPECT_TRUE(pipeline->IsRunning());
            EXPECT_FLOAT_EQ(pipeline->GetTsdfVolumeManager().GetVoxelLength(), voxel_m);
            EXPECT_FLOAT_EQ(pipeline->GetTsdfVolumeManager().GetSdfTrunc(), sdf_trunc_m);
            EXPECT_TRUE(pipeline->GetDepthEstimator().IsInitialized());

            Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
                env, nullptr, handle);
        }
    }
}

// ============================================================================
// TC-P5.3-02: ScanOverlayRenderer ROI Wireframe & PiP Metric Depth Heatmap
// ============================================================================
TEST(ScanConfigEngineTest, ScanOverlayRoiWireframeAndMetricDepthHeatmapGeneration) {
    // 1. Verify 3D ROI bounding box wireframe has 12 edges (24 vertices = 72 floats)
    const Eigen::AlignedBox3f roi_box(
        Eigen::Vector3f(-0.35f, -0.40f, -0.80f),
        Eigen::Vector3f(0.35f, 0.40f, 0.80f));
    std::vector<float> wireframe_verts;
    BuildRoiWireframeVertices(roi_box, wireframe_verts);
    ASSERT_EQ(wireframe_verts.size(), 72u);

    Eigen::Vector3f min_v(1e9f, 1e9f, 1e9f);
    Eigen::Vector3f max_v(-1e9f, -1e9f, -1e9f);
    for (size_t i = 0; i < wireframe_verts.size(); i += 3) {
        const Eigen::Vector3f v(
            wireframe_verts[i + 0], wireframe_verts[i + 1], wireframe_verts[i + 2]);
        min_v = min_v.cwiseMin(v);
        max_v = max_v.cwiseMax(v);
    }
    EXPECT_FLOAT_EQ(min_v.x(), -0.35f);
    EXPECT_FLOAT_EQ(min_v.y(), -0.40f);
    EXPECT_FLOAT_EQ(min_v.z(), -0.80f);
    EXPECT_FLOAT_EQ(max_v.x(), 0.35f);
    EXPECT_FLOAT_EQ(max_v.y(), 0.40f);
    EXPECT_FLOAT_EQ(max_v.z(), 0.80f);

    // 2. Verify ConvertMetricDepthToRgbaHeatmap maps near/mid/far depths and masks 0m pixels
    constexpr int kSrcW = 32;
    constexpr int kSrcH = 32;
    std::vector<float> depth_m(static_cast<size_t>(kSrcW * kSrcH), 0.0f);
    for (int y = 0; y < kSrcH; ++y) {
        for (int x = 0; x < kSrcW; ++x) {
            if (x >= 4 && x < 28 && y >= 4 && y < 28) {
                depth_m[static_cast<size_t>(y * kSrcW + x)] =
                    0.20f + 1.10f * (static_cast<float>(x) / static_cast<float>(kSrcW - 1));
            }
        }
    }

    std::vector<uint8_t> rgba;
    ASSERT_TRUE(ConvertMetricDepthToRgbaHeatmap(
        depth_m.data(), kSrcW, kSrcH, /*dst_w=*/64, /*dst_h=*/64, 0.10f, 1.50f, rgba));
    ASSERT_EQ(rgba.size(), 64u * 64u * 4u);

    // Masked border pixel (0, 0) must use dark slate background alpha = 190
    EXPECT_EQ(rgba[3], 190u);

    // Valid near pixel vs far pixel in the interior must have alpha = 235 and distinct RGB colors
    const size_t near_idx = (32u * 64u + 12u) * 4u;
    const size_t far_idx = (32u * 64u + 52u) * 4u;
    EXPECT_EQ(rgba[near_idx + 3], 235u);
    EXPECT_EQ(rgba[far_idx + 3], 235u);
    // Near pixel is warmer (higher red than blue), far pixel is cooler (higher blue than red)
    EXPECT_GT(rgba[near_idx + 0], rgba[near_idx + 2]);
    EXPECT_GT(rgba[far_idx + 2], rgba[far_idx + 0]);
}

// Helper to feed a mock AR keyframe into ReconstructionPipeline for UI/engine tests.
bool FeedMockTestKeyframe(ReconstructionPipeline* pipeline, int step) {
    constexpr int kW = 160;
    constexpr int kH = 120;
    std::vector<uint8_t> y_plane(static_cast<size_t>(kW * kH));
    std::vector<uint8_t> u_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 128);
    std::vector<uint8_t> v_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 128);

    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            const float val = 60.0f + 140.0f * (static_cast<float>(r) / kH) +
                              (((r / 12 + c / 12) & 1) ? 20.0f : -20.0f);
            y_plane[static_cast<size_t>(r * kW + c)] =
                static_cast<uint8_t>(std::clamp(val, 0.0f, 255.0f));
        }
    }

    MockArFrameInput frame;
    frame.frame_id = static_cast<uint64_t>(step + 1);
    frame.timestamp_ns = 1'000'000'000LL + static_cast<int64_t>(step) * 250'000'000LL;
    frame.tracking_state = AR_TRACKING_STATE_TRACKING;
    frame.T_wc_gl = Eigen::Matrix4f::Identity();
    frame.T_wc_gl(0, 3) = static_cast<float>(step) * 0.08f;
    frame.T_wc_gl(2, 3) = 0.50f;
    frame.cpu_intrinsics = {140.0f, 140.0f, kW * 0.5f, kH * 0.5f, kW, kH};
    frame.y_ptr = y_plane.data();
    frame.u_ptr = u_plane.data();
    frame.v_ptr = v_plane.data();
    frame.y_row_stride = kW;
    frame.uv_row_stride = kW / 2;
    frame.uv_pixel_stride = 1;
    frame.dense_depth_w = kW;
    frame.dense_depth_h = kH;
    frame.dense_depth_mm.resize(static_cast<size_t>(kW * kH));
    for (int r = 0; r < kH; ++r) {
        const float vy = static_cast<float>(r) / static_cast<float>(kH - 1);
        for (int c = 0; c < kW; ++c) {
            const float ux = static_cast<float>(c) / static_cast<float>(kW - 1);
            const float approx_disp = 0.92f + 0.82f * vy - 0.04f * (ux - 0.35f) + 0.05f;
            const float z_c = 1.0f / (1.25f * approx_disp + 0.35f);
            frame.dense_depth_mm[static_cast<size_t>(r * kW + c)] =
                static_cast<uint16_t>(std::clamp(z_c * 1000.0f, 100.0f, 3000.0f));
        }
    }

    const Eigen::Matrix4f T_wc_cv = ArCoreTracker::ConvertGlPoseToCvPose(frame.T_wc_gl);
    for (int gy = 0; gy < 6; ++gy) {
        for (int gx = 0; gx < 6; ++gx) {
            const float u = (0.20f + 0.10f * static_cast<float>(gx)) * static_cast<float>(kW);
            const float v = (0.25f + 0.10f * static_cast<float>(gy)) * static_cast<float>(kH);
            const float ux = u / static_cast<float>(std::max(1, kW - 1));
            const float vy = v / static_cast<float>(std::max(1, kH - 1));
            const float approx_disp = 0.92f + 0.82f * vy - 0.04f * (ux - 0.35f) + 0.05f;
            const float z_c = 1.0f / (1.25f * approx_disp + 0.35f);
            const float x_c = (u - frame.cpu_intrinsics.cx) * z_c / frame.cpu_intrinsics.fx;
            const float y_c = (v - frame.cpu_intrinsics.cy) * z_c / frame.cpu_intrinsics.fy;
            const Eigen::Vector3f p_c(x_c, y_c, z_c);
            const Eigen::Vector3f p_w =
                T_wc_cv.block<3, 3>(0, 0) * p_c + T_wc_cv.block<3, 1>(0, 3);
            frame.world_pts.emplace_back(p_w.x(), p_w.y(), p_w.z(), 0.92f);
        }
    }

    if (!pipeline->IsCaptureEnabled()) {
        return false;
    }
    BenchmarkArCoreTracker tracker;
    tracker.SetGatekeeperConfig(pipeline->GetArCoreTracker().GetGatekeeperConfig());
    LockFreeRingBuffer<KeyframePacket, 4> tmp_queue;
    KeyframePacket captured;
    const bool ok = tracker.ProcessMockFrame(frame, tmp_queue, &captured, /*capture_enabled=*/true);
    pipeline->GetArCoreTracker().CopyTelemetryFrom(tracker);
    if (!ok) {
        return false;
    }
    pipeline->EnqueueKeyframePacket(std::move(captured));
    return true;
}

// ============================================================================
// TC-P5.3-03: ArScanFragment Lifecycle, ROI Slider Resize, Reset & ModelViewer GLB
// ============================================================================
TEST(ScanConfigEngineTest, ArScanFragmentLifecycleRoiResizeResetAndModelViewerExport) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    jstring j_cache_dir = mock_jni.MakeJString("/tmp/pocketscan_phase5_3_ui_cache");
    jstring j_model_path = mock_jni.MakeJString(model_path);

    // 1. Create engine with Balanced preset (2.5 mm voxel, 10 mm SDF truncation)
    const jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            nullptr,
            nullptr,
            j_cache_dir,
            j_model_path,
            ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kBalanced),
            ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kBalanced));
    ASSERT_NE(handle, 0L);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    pipeline->SetTargetDepthResolution(64, 64);

    // 2. Resume & configure viewport
    EXPECT_EQ(
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnResume(
            env, nullptr, handle, nullptr, nullptr),
        JNI_TRUE);
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnSurfaceChanged(
        env, nullptr, handle, /*display_rotation=*/0, /*width=*/1080, /*height=*/2400);

    // 3. Simulate ArScanFragment ROI bounding box slider adjustments & verify wireframe JNI
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiBoundingBox(
        env, nullptr, handle, -0.60f, -0.60f, -1.00f, 0.60f, 0.60f, 1.00f);

    jfloatArray j_wireframe =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetRoiWireframeVertices(
            env, nullptr, handle);
    ASSERT_NE(j_wireframe, nullptr);
    const auto* wireframe_arr = static_cast<MockJFloatArray*>(j_wireframe);
    EXPECT_EQ(wireframe_arr->data.size(), 72u);

    // 4. Feed 3 mock keyframes directly and wait for workers
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(FeedMockTestKeyframe(pipeline, i));
    }
    ASSERT_TRUE(pipeline->FlushInFlightQueues(10000));

    jobject progress_before_reset_obj =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnDrawFrame(
            env, nullptr, handle, /*camera_texture_id=*/1);
    ASSERT_NE(progress_before_reset_obj, nullptr);
    const auto* progress_before_reset =
        static_cast<MockCreatedObject*>(progress_before_reset_obj);
    EXPECT_GE(progress_before_reset->keyframe_count, 3);
    EXPECT_GT(progress_before_reset->last_inference_ms, 0.0f);
    EXPECT_EQ(progress_before_reset->matched_sparse_points, 36);
    EXPECT_EQ(progress_before_reset->tracking_state, static_cast<int>(AR_TRACKING_STATE_TRACKING));

    // Verify ScanOverlayRenderer JNI getters for sparse 3D points and PiP depth heatmap
    jfloatArray j_sparse_pts =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestSparsePoints(
            env, nullptr, handle, 128);
    ASSERT_NE(j_sparse_pts, nullptr);
    EXPECT_EQ(static_cast<MockJFloatArray*>(j_sparse_pts)->data.size(), 36u * 4u);

    jbyteArray j_heatmap =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestDepthHeatmapRgba(
            env, nullptr, handle, 64, 64);
    ASSERT_NE(j_heatmap, nullptr);
    EXPECT_EQ(static_cast<MockJByteArray*>(j_heatmap)->data.size(), 64u * 64u * 4u);

    // Verify live AR 3D preview mesh was extracted after >= 2 keyframes
    const uint64_t preview_ver_before_reset = pipeline->GetPreviewMeshVersion();
    EXPECT_GT(preview_ver_before_reset, 0u);
    PreviewMeshSnapshot preview_snapshot;
    ASSERT_TRUE(pipeline->CopyPreviewMesh(preview_snapshot));
    EXPECT_FALSE(preview_snapshot.vertices.empty());
    EXPECT_FALSE(preview_snapshot.indices.empty());
    EXPECT_EQ(preview_snapshot.vertices.size() % 9u, 0u);
    EXPECT_EQ(preview_snapshot.indices.size() % 3u, 0u);
    EXPECT_LE(
        preview_snapshot.indices.size() / 3u,
        ReconstructionPipeline::kPreviewMeshMaxTriangles);

    // 5. Simulate tapping "Start / Reset Scan" -> nativeResetVolume
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeResetVolume(
        env, nullptr, handle);
    EXPECT_EQ(pipeline->GetKeyframeCount(), 0);
    EXPECT_GT(pipeline->GetPreviewMeshVersion(), preview_ver_before_reset);
    PreviewMeshSnapshot cleared_snapshot;
    EXPECT_FALSE(pipeline->CopyPreviewMesh(cleared_snapshot));

    // Verify disabling 3D preview suppresses background preview mesh extraction
    pipeline->SetMeshPreviewEnabled(false);
    for (int i = 0; i < 2; ++i) {
        EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 10 + i));
    }
    ASSERT_TRUE(pipeline->FlushInFlightQueues(10000));
    EXPECT_FALSE(pipeline->CopyPreviewMesh(cleared_snapshot));
    pipeline->SetMeshPreviewEnabled(true);

    // 6. Scan 2 more keyframes after re-enabling preview and tap "Finish & Reconstruct" -> scans/<scan_id>/model.glb
    for (int i = 2; i < 4; ++i) {
        EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 10 + i));
    }
    ASSERT_TRUE(pipeline->FlushInFlightQueues(10000));
    EXPECT_TRUE(pipeline->CopyPreviewMesh(preview_snapshot));

    const std::filesystem::path files_dir =
        std::filesystem::temp_directory_path() / "pocketscan_phase5_3_files_dir";
    std::filesystem::remove_all(files_dir);
    const std::filesystem::path scan_dir = files_dir / "scans" / "scan_test_001";
    const std::string glb_path = (scan_dir / "model.glb").string();
    const std::string obj_path = (scan_dir / "model.obj").string();

    jobject summary_obj =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMesh(
            env,
            nullptr,
            handle,
            mock_jni.MakeJString(glb_path),
            mock_jni.MakeJString(obj_path));
    ASSERT_NE(summary_obj, nullptr);
    const auto* summary = static_cast<MockCreatedObject*>(summary_obj);
    ASSERT_TRUE(summary->success) << summary->error_message;
    EXPECT_GT(summary->vertex_count, 50);
    EXPECT_GT(summary->triangle_count, 50);
    EXPECT_EQ(summary->glb_path, glb_path);
    EXPECT_EQ(summary->obj_path, obj_path);
    ASSERT_TRUE(std::filesystem::exists(glb_path));
    ASSERT_TRUE(std::filesystem::exists(obj_path));

    // 7. Verify exported `scans/<scan_id>/model.glb` contains Filament PBR doubleSided material
    {
        std::ifstream glb_in(glb_path, std::ios::binary);
        ASSERT_TRUE(glb_in.is_open());
        uint32_t header[3] = {0, 0, 0};
        glb_in.read(reinterpret_cast<char*>(header), 12);
        EXPECT_EQ(header[0], 0x46546C67u);
        EXPECT_EQ(header[1], 2u);

        uint32_t json_len = 0, json_type = 0;
        glb_in.read(reinterpret_cast<char*>(&json_len), 4);
        glb_in.read(reinterpret_cast<char*>(&json_type), 4);
        EXPECT_EQ(json_type, 0x4E4F534Au);

        std::string json_str(json_len, '\0');
        glb_in.read(json_str.data(), static_cast<std::streamsize>(json_len));
        EXPECT_NE(json_str.find("\"doubleSided\":true"), std::string::npos);
        EXPECT_NE(json_str.find("\"pbrMetallicRoughness\""), std::string::npos);
        EXPECT_NE(json_str.find("\"POSITION\":0"), std::string::npos);
        EXPECT_NE(json_str.find("\"NORMAL\":1"), std::string::npos);
        EXPECT_NE(json_str.find("\"COLOR_0\":2"), std::string::npos);
    }

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnPause(
        env, nullptr, handle);
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
    std::filesystem::remove_all(files_dir);
}

// ============================================================================
// TC-P5.3-04: Real `data/table_scene` End-to-End Scanner Overlay & Viewer Export
// ============================================================================
TEST(ScanConfigEngineTest, TableSceneEndToEndScanAndViewerAssetExport) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto scene_dir = GetTableSceneDir();
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(scene_dir.empty());
    ASSERT_FALSE(models_dir.empty());

    Intrinsics cpu_calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, cpu_calib));
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 4);
    ASSERT_EQ(manifest.size(), 4u);

    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();
    const jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            nullptr,
            nullptr,
            mock_jni.MakeJString("/tmp/pocketscan_phase5_3_table_cache"),
            mock_jni.MakeJString(model_path),
            ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kFast),
            ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kFast));
    ASSERT_NE(handle, 0L);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    pipeline->SetTargetDepthResolution(512, 312);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiBoundingBox(
        env, nullptr, handle, -0.48f, -0.48f, 0.25f, 0.48f, 0.48f, 1.25f);

    for (size_t frame_idx = 0; frame_idx < manifest.size(); ++frame_idx) {
        int src_w = 0, src_h = 0;
        std::vector<uint8_t> rgb_full;
        ASSERT_TRUE(DecodePngRgb888(
            scene_dir / manifest[frame_idx].relative_rgb_path, src_w, src_h, rgb_full));
        cpu_calib.width = src_w;
        cpu_calib.height = src_h;
        const Intrinsics scaled_K = cpu_calib.ScaleTo(512, 312);

        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc(0, 3) = -0.0005f * static_cast<float>(frame_idx);
        T_wc(1, 3) = -0.0002f * static_cast<float>(frame_idx);

        std::vector<Eigen::Vector4f> world_pts;
        for (int gy = 0; gy < 6; ++gy) {
            for (int gx = 0; gx < 6; ++gx) {
                const float u = 64.0f + 60.0f * static_cast<float>(gx);
                const float v = 40.0f + 42.0f * static_cast<float>(gy);
                const float vy = v / 311.0f;
                const float ux = u / 511.0f;
                const float approx_disp = 0.92f + 0.82f * vy - 0.04f * (ux - 0.35f) + 0.08f;
                const float z_c = 1.0f / (1.25f * approx_disp + 0.35f);
                const Eigen::Vector3f p_c(
                    (u - scaled_K.cx) * z_c / scaled_K.fx,
                    (v - scaled_K.cy) * z_c / scaled_K.fy,
                    z_c);
                const Eigen::Vector3f p_w =
                    T_wc.block<3, 3>(0, 0) * p_c + T_wc.block<3, 1>(0, 3);
                world_pts.emplace_back(p_w.x(), p_w.y(), p_w.z(), 0.91f);
            }
        }

        KeyframePacket pkt;
        pkt.frame_id = static_cast<uint64_t>(frame_idx);
        pkt.timestamp_ns = manifest[frame_idx].timestamp_ns;
        pkt.T_wc = T_wc;
        pkt.cpu_intrinsics = cpu_calib;
        pkt.rgb_full = std::move(rgb_full);
        pkt.world_pts = std::move(world_pts);
        while (pipeline->GetCaptureToDepthQueue().Full()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_TRUE(pipeline->EnqueueKeyframePacket(std::move(pkt)));
    }

    ASSERT_TRUE(pipeline->FlushInFlightQueues(10000));

    // Verify overlay heatmap & sparse points from real table_scene keyframes
    jbyteArray j_heatmap =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestDepthHeatmapRgba(
            env, nullptr, handle, 96, 96);
    ASSERT_NE(j_heatmap, nullptr);
    EXPECT_EQ(static_cast<MockJByteArray*>(j_heatmap)->data.size(), 96u * 96u * 4u);

    jfloatArray j_sparse =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestSparsePoints(
            env, nullptr, handle, 64);
    ASSERT_NE(j_sparse, nullptr);
    EXPECT_EQ(static_cast<MockJFloatArray*>(j_sparse)->data.size(), 36u * 4u);

    const std::filesystem::path files_dir =
        std::filesystem::temp_directory_path() / "pocketscan_phase5_3_table_scene_files";
    std::filesystem::remove_all(files_dir);
    const std::string glb_path = (files_dir / "scans" / "table_scene_scan" / "model.glb").string();
    const std::string obj_path = (files_dir / "scans" / "table_scene_scan" / "model.obj").string();

    jobject summary_obj =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMesh(
            env,
            nullptr,
            handle,
            mock_jni.MakeJString(glb_path),
            mock_jni.MakeJString(obj_path));
    ASSERT_NE(summary_obj, nullptr);
    const auto* summary = static_cast<MockCreatedObject*>(summary_obj);
    ASSERT_TRUE(summary->success) << summary->error_message;
    EXPECT_GT(summary->vertex_count, 500);
    EXPECT_GT(summary->triangle_count, 500);
    EXPECT_TRUE(std::filesystem::exists(glb_path));
    EXPECT_TRUE(std::filesystem::exists(obj_path));

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
    std::filesystem::remove_all(files_dir);
}

// ============================================================================
// TC-P5.3-05: Reconfigure Depth Estimation Model & Preset While Running
// ============================================================================
TEST(ScanConfigEngineTest, ReconfigureDepthModelWhileRunningSeamlessly) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string da2_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();
    const std::string moge_path =
        (models_dir / "moge_2_vits_normal.tflite").string();

    jstring j_cache_dir = mock_jni.MakeJString("/tmp/pocketscan_reconfig_cache");
    jstring j_da2_path = mock_jni.MakeJString(da2_path);
    jstring j_moge_path = mock_jni.MakeJString(moge_path);

    // 1. Initialize engine with Depth Anything V2 Small & Balanced preset
    const jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            nullptr,
            nullptr,
            j_cache_dir,
            j_da2_path,
            ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kBalanced),
            ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kBalanced));
    ASSERT_NE(handle, 0L);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    EXPECT_TRUE(pipeline->IsRunning());
    EXPECT_EQ(pipeline->GetDepthEstimator().GetInputWidth(), 518);
    EXPECT_FLOAT_EQ(
        pipeline->GetTsdfVolumeManager().GetVoxelLength(),
        ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kBalanced));

    // Feed 2 mock keyframes
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 0));
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 1));
    ASSERT_TRUE(pipeline->FlushInFlightQueues(5000));
    EXPECT_GE(pipeline->GetKeyframeCount(), 2);

    // 2. Dynamically switch to MoGe-2 ViT-S & High Detail preset while pipeline is running
    const jboolean reconfig1_ok =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeReconfigure(
            env,
            nullptr,
            handle,
            nullptr,
            j_cache_dir,
            j_moge_path,
            ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kHighDetail),
            ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kHighDetail));
    EXPECT_EQ(reconfig1_ok, JNI_TRUE);

    // Verify model input resolution changed to MoGe-2 448x448 and voxel size updated
    EXPECT_TRUE(pipeline->IsRunning());
    EXPECT_TRUE(pipeline->GetDepthEstimator().IsInitialized());
    EXPECT_EQ(pipeline->GetDepthEstimator().GetInputWidth(), 448);
    EXPECT_EQ(pipeline->GetDepthEstimator().GetInputHeight(), 448);
    EXPECT_FLOAT_EQ(
        pipeline->GetTsdfVolumeManager().GetVoxelLength(),
        ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kHighDetail));
    EXPECT_FLOAT_EQ(
        pipeline->GetTsdfVolumeManager().GetSdfTrunc(),
        ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kHighDetail));

    // Feed 2 more mock frames with the new MoGe-2 model
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 2));
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 3));
    ASSERT_TRUE(pipeline->FlushInFlightQueues(5000));
    EXPECT_GE(pipeline->GetKeyframeCount(), 2);

    // 3. Dynamically switch back to Depth Anything V2 Small & Fast preset
    const jboolean reconfig2_ok =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeReconfigure(
            env,
            nullptr,
            handle,
            nullptr,
            j_cache_dir,
            j_da2_path,
            ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kFast),
            ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kFast));
    EXPECT_EQ(reconfig2_ok, JNI_TRUE);

    EXPECT_TRUE(pipeline->IsRunning());
    EXPECT_TRUE(pipeline->GetDepthEstimator().IsInitialized());
    EXPECT_EQ(pipeline->GetDepthEstimator().GetInputWidth(), 518);
    EXPECT_FLOAT_EQ(
        pipeline->GetTsdfVolumeManager().GetVoxelLength(),
        ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kFast));

    // Feed a frame again with Depth Anything V2
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 4));
    ASSERT_TRUE(pipeline->FlushInFlightQueues(5000));
    EXPECT_GE(pipeline->GetKeyframeCount(), 1);

    // 4. Reconfiguring while capture is disabled must NOT auto-start scanning
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetCaptureEnabled(
        env, nullptr, handle, JNI_FALSE);
    ASSERT_FALSE(pipeline->IsCaptureEnabled());

    const jboolean reconfig3_ok =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeReconfigure(
            env,
            nullptr,
            handle,
            nullptr,
            j_cache_dir,
            j_moge_path,
            ScanConfigSpec::GetVoxelSizeMeters(VoxelQualityPreset::kBalanced),
            ScanConfigSpec::GetSdfTruncMeters(VoxelQualityPreset::kBalanced));
    EXPECT_EQ(reconfig3_ok, JNI_TRUE);
    EXPECT_FALSE(pipeline->IsCaptureEnabled());
    EXPECT_FALSE(FeedMockTestKeyframe(pipeline, 5));
    ASSERT_TRUE(pipeline->FlushInFlightQueues(5000));
    EXPECT_EQ(pipeline->GetKeyframeCount(), 0);

    // Clean teardown
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
}

// ============================================================================
// TC-P5.3-08: Stopping Keyframe Capture on Finish & Reconstruct
// ============================================================================
TEST(ScanConfigEngineTest, StopCaptureOnFinishReconstructsExistingKeyframes) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    const std::filesystem::path cache_dir =
        std::filesystem::temp_directory_path() / "pocketscan_phase5_3_capture_toggle_cache";
    std::filesystem::remove_all(cache_dir);
    std::filesystem::create_directories(cache_dir);

    jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            nullptr,
            nullptr,
            mock_jni.MakeJString(cache_dir.string()),
            mock_jni.MakeJString(model_path),
            0.005f,
            0.020f);
    ASSERT_NE(handle, 0);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    ASSERT_NE(pipeline, nullptr);
    pipeline->SetRoiBoundingBox(-0.60f, -0.60f, -1.00f, 0.60f, 0.60f, 1.00f);
    ASSERT_TRUE(pipeline->IsCaptureEnabled());

    // Capture 2 keyframes
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 0));
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 1));
    ASSERT_TRUE(pipeline->FlushInFlightQueues(5000));
    const int captured_count = pipeline->GetKeyframeCount();
    EXPECT_EQ(captured_count, 2);

    // Simulate pressing "Finish & Reconstruct": stop capturing new keyframes
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetCaptureEnabled(
        env, nullptr, handle, JNI_FALSE);
    EXPECT_FALSE(pipeline->IsCaptureEnabled());

    // Further frames should not enqueue new keyframes
    EXPECT_FALSE(FeedMockTestKeyframe(pipeline, 2));
    EXPECT_FALSE(FeedMockTestKeyframe(pipeline, 3));
    ASSERT_TRUE(pipeline->FlushInFlightQueues(5000));
    EXPECT_EQ(pipeline->GetKeyframeCount(), captured_count);

    // Reconstruct using the already-captured keyframes
    const std::filesystem::path out_dir =
        std::filesystem::temp_directory_path() / "pocketscan_phase5_3_capture_toggle_out";
    std::filesystem::remove_all(out_dir);
    const std::string glb_path = (out_dir / "model.glb").string();
    const std::string obj_path = (out_dir / "model.obj").string();

    jobject summary_obj =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMesh(
            env,
            nullptr,
            handle,
            mock_jni.MakeJString(glb_path),
            mock_jni.MakeJString(obj_path));
    ASSERT_NE(summary_obj, nullptr);
    const auto* summary = static_cast<MockCreatedObject*>(summary_obj);
    ASSERT_TRUE(summary->success) << summary->error_message;
    EXPECT_GT(summary->vertex_count, 0);
    EXPECT_GT(summary->triangle_count, 0);
    EXPECT_EQ(pipeline->GetKeyframeCount(), captured_count);

    // Resetting the volume re-enables keyframe capture
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeResetVolume(
        env, nullptr, handle);
    EXPECT_TRUE(pipeline->IsCaptureEnabled());
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 4));
    ASSERT_TRUE(pipeline->FlushInFlightQueues(5000));
    EXPECT_EQ(pipeline->GetKeyframeCount(), 1);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
    std::filesystem::remove_all(cache_dir);
    std::filesystem::remove_all(out_dir);
}

// ============================================================================
// TC-P5.3-09: Disabling ROI Clipping & Configuring Max Integration Depth
// ============================================================================
TEST(ScanConfigEngineTest, DisableRoiClippingAndSetMaxDepthMeters) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    const std::filesystem::path cache_dir =
        std::filesystem::temp_directory_path() / "pocketscan_phase5_3_no_roi_cache";
    std::filesystem::remove_all(cache_dir);
    std::filesystem::create_directories(cache_dir);

    jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            nullptr,
            nullptr,
            mock_jni.MakeJString(cache_dir.string()),
            mock_jni.MakeJString(model_path),
            0.005f,
            0.020f);
    ASSERT_NE(handle, 0);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    ASSERT_NE(pipeline, nullptr);

    // Restrict ROI to a tiny box that would reject mock keyframes if clipping were enabled
    pipeline->SetRoiBoundingBox(50.0f, 50.0f, 50.0f, 50.1f, 50.1f, 50.1f);
    ASSERT_TRUE(pipeline->GetTsdfVolumeManager().IsRoiClippingEnabled());

    // Disable ROI clipping and set Max Depth to 3.5 m via JNI
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiClippingEnabled(
        env, nullptr, handle, JNI_FALSE);
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetMaxDepthMeters(
        env, nullptr, handle, 3.5f);

    EXPECT_FALSE(pipeline->GetTsdfVolumeManager().IsRoiClippingEnabled());
    EXPECT_FLOAT_EQ(pipeline->GetTsdfVolumeManager().GetMaxIntegrationDepthM(), 3.5f);

    // Feed keyframes: points should integrate despite being outside the tiny ROI box
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 0));
    EXPECT_TRUE(FeedMockTestKeyframe(pipeline, 1));
    ASSERT_TRUE(pipeline->FlushInFlightQueues(5000));
    EXPECT_GT(pipeline->GetTsdfVolumeManager().GetLastRoiAcceptedPixels(), 0u);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
    std::filesystem::remove_all(cache_dir);
}

TEST(ScanConfigEngineTest, BaAndExportMultiViewRefinementConfigForwardAndClampViaJni) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();
    const std::filesystem::path cache_dir =
        std::filesystem::temp_directory_path() / "pocketscan_mv_ba_jni_cache";
    std::filesystem::remove_all(cache_dir);
    std::filesystem::create_directories(cache_dir);

    jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            nullptr,
            nullptr,
            mock_jni.MakeJString(cache_dir.string()),
            mock_jni.MakeJString(model_path),
            0.005f,
            0.020f);
    ASSERT_NE(handle, 0);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    ASSERT_NE(pipeline, nullptr);

    // Forward valid BA config including allow_unverified_surface_pose_drift
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetBaConfig(
        env, nullptr, handle,
        JNI_TRUE, JNI_TRUE, JNI_TRUE, JNI_FALSE, JNI_TRUE,
        0.20f, 1.5f, 0.8f, 4, 10, 18);
    const BaConfig ba = pipeline->GetBaConfig();
    EXPECT_TRUE(ba.enabled);
    EXPECT_TRUE(ba.enable_global_ba);
    EXPECT_TRUE(ba.lock_depth_shift);
    EXPECT_FALSE(ba.use_covisibility_local_ba);
    EXPECT_TRUE(ba.allow_unverified_surface_pose_drift);
    EXPECT_FLOAT_EQ(ba.max_scale_deviation, 0.20f);
    EXPECT_FLOAT_EQ(ba.surface_weight_scale, 1.5f);
    EXPECT_FLOAT_EQ(ba.vio_prior_scale, 0.8f);
    EXPECT_EQ(ba.sliding_window_interval, 4);
    EXPECT_EQ(ba.sliding_window_size, 10);
    EXPECT_EQ(ba.global_iterations, 18);

    // Forward valid MV refinement config
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetExportMultiViewRefinementConfig(
        env, nullptr, handle,
        JNI_FALSE, 8, 0.05f, 3.2f, 0.35f,
        0.08f, 0.09f, 3.0f, 3, 4, JNI_FALSE, 0.10f);
    auto mv = pipeline->GetExportMultiViewRefinementConfig();
    EXPECT_FALSE(mv.enabled);
    EXPECT_EQ(mv.max_neighbors, 8);
    EXPECT_FLOAT_EQ(mv.min_baseline_m, 0.05f);
    EXPECT_FLOAT_EQ(mv.max_neighbor_dist_m, 3.2f);
    EXPECT_FLOAT_EQ(mv.min_view_cos, 0.35f);
    EXPECT_FLOAT_EQ(mv.fsv_rel_tol, 0.08f);
    EXPECT_FLOAT_EQ(mv.consist_rel_tol, 0.09f);
    EXPECT_FLOAT_EQ(mv.reproj_px_tol_256, 3.0f);
    EXPECT_EQ(mv.min_fsv_reject_views, 3);
    EXPECT_EQ(mv.min_unsupported_obs_views, 4);
    EXPECT_FALSE(mv.enable_consensus_fusion);
    EXPECT_FLOAT_EQ(mv.max_fusion_shift_rel, 0.10f);

    // Verify out-of-range MV refinement values are clamped safely
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetExportMultiViewRefinementConfig(
        env, nullptr, handle,
        JNI_TRUE, 99, -1.0f, 50.0f, 5.0f,
        -0.5f, 2.0f, 99.0f, 0, 99, JNI_TRUE, 1.5f);
    mv = pipeline->GetExportMultiViewRefinementConfig();
    EXPECT_TRUE(mv.enabled);
    EXPECT_EQ(mv.max_neighbors, 16);
    EXPECT_FLOAT_EQ(mv.min_baseline_m, 0.0f);
    EXPECT_FLOAT_EQ(mv.max_neighbor_dist_m, 10.0f);
    EXPECT_FLOAT_EQ(mv.min_view_cos, 0.99f);
    EXPECT_FLOAT_EQ(mv.fsv_rel_tol, 0.01f);
    EXPECT_FLOAT_EQ(mv.consist_rel_tol, 0.50f);
    EXPECT_FLOAT_EQ(mv.reproj_px_tol_256, 15.0f);
    EXPECT_EQ(mv.min_fsv_reject_views, 1);
    EXPECT_EQ(mv.min_unsupported_obs_views, 12);
    EXPECT_TRUE(mv.enable_consensus_fusion);
    EXPECT_FLOAT_EQ(mv.max_fusion_shift_rel, 0.30f);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
    std::filesystem::remove_all(cache_dir);
}

TEST(ScanConfigEngineTest, TsdfVolumeAndPostProcessSettingsForwardAndPreserveExistingFieldsViaJni) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();
    const std::filesystem::path cache_dir =
        std::filesystem::temp_directory_path() / "pocketscan_tsdf_cfg_jni_cache";
    std::filesystem::remove_all(cache_dir);
    std::filesystem::create_directories(cache_dir);

    jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            nullptr,
            nullptr,
            mock_jni.MakeJString(cache_dir.string()),
            mock_jni.MakeJString(model_path),
            0.005f,
            0.020f);
    ASSERT_NE(handle, 0);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    ASSERT_NE(pipeline, nullptr);

    // Pre-set smoothing mode and export mode to ensure nativeSetPostProcessSettings preserves them.
    pipeline->SetMeshSmoothingMode(MeshSmoothingMode::kSdNormalFilter);
    MeshExportOptions opts = pipeline->GetExportOptions();
    opts.mode = MeshExportMode::kSolidifiedShell;
    pipeline->SetExportOptions(opts);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetTsdfVolumeConfig(
        env, nullptr, handle,
        0.20f, JNI_FALSE, 4, 32, 0.11f,
        2.1f, 0.035f, 0.075f,
        15, 50, 0.20f, 0.30f, 0.50f, 0.24f);
    const TsdfVolumeConfig tv = pipeline->GetTsdfVolumeConfig();
    EXPECT_FLOAT_EQ(tv.min_integration_depth_m, 0.20f);
    EXPECT_FALSE(tv.multi_view_consistency_enabled);
    EXPECT_EQ(tv.consistency_window_size, 4u);
    EXPECT_EQ(tv.max_spatial_ref_bank_size, 32u);
    EXPECT_FLOAT_EQ(tv.max_rel_depth_diff, 0.11f);
    EXPECT_FLOAT_EQ(tv.consistency_far_depth_start_m, 2.1f);
    EXPECT_FLOAT_EQ(tv.consistency_far_depth_slope_per_m, 0.035f);
    EXPECT_FLOAT_EQ(tv.consistency_far_depth_max_boost, 0.075f);
    EXPECT_EQ(tv.extract_weight_low_kf_threshold, 15);
    EXPECT_EQ(tv.extract_weight_mid_kf_threshold, 50);
    EXPECT_FLOAT_EQ(tv.extract_weight_low_kf, 0.20f);
    EXPECT_FLOAT_EQ(tv.extract_weight_mid_kf, 0.30f);
    EXPECT_FLOAT_EQ(tv.extract_weight_high_kf, 0.50f);
    EXPECT_FLOAT_EQ(tv.extract_weight_large_scene, 0.24f);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetPostProcessSettings(
        env, nullptr, handle,
        120000, JNI_TRUE, 8.0f, 30.0f, 320000,
        80, 1500, 20);
    const TsdfPostProcessConfig pp = pipeline->GetPostProcessConfig();
    EXPECT_EQ(pp.smoothing_mode, MeshSmoothingMode::kSdNormalFilter);
    EXPECT_EQ(pp.export_options.mode, MeshExportMode::kSolidifiedShell);
    EXPECT_EQ(pp.max_mesh_triangles, 120000u);
    EXPECT_TRUE(pp.enable_area_scaled_triangle_budget);
    EXPECT_DOUBLE_EQ(pp.area_scale_min_m2, 8.0);
    EXPECT_DOUBLE_EQ(pp.area_scale_max_m2, 30.0);
    EXPECT_EQ(pp.max_area_scaled_triangles, 320000u);
    EXPECT_EQ(pp.min_cluster_removal_triangles, 80u);
    EXPECT_EQ(pp.max_cluster_removal_triangles, 1500u);
    EXPECT_EQ(pp.cluster_removal_max_tri_divisor, 20u);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
    std::filesystem::remove_all(cache_dir);
}

}  // namespace
}  // namespace pocketscan

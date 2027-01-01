#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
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
#include "test_helpers.h"

namespace pocketscan {
namespace {

// ============================================================================
// Mock JNI Environment for Testing `jni_bridge.cpp` on Host & Android
// ============================================================================

struct MockJString : public _jstring {
    std::string value;
    explicit MockJString(std::string v) : value(std::move(v)) {}
};

struct MockJClass : public _jclass {
    std::string class_name;
    explicit MockJClass(std::string name) : class_name(std::move(name)) {}
};

enum class MockObjectKind {
    kUnknown = 0,
    kScanProgress = 1,
    kMeshExportSummary = 2,
};

struct MockCreatedObject : public _jobject {
    MockObjectKind kind = MockObjectKind::kUnknown;

    // ScanProgress fields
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

    // MeshExportSummary fields
    bool success = false;
    int vertex_count = 0;
    int triangle_count = 0;
    std::string glb_path;
    std::string obj_path;
    std::string error_message;
    bool is_watertight = false;
    int boundary_edge_count = 0;
};

struct MockJniState {
    int find_class_calls = 0;
    int get_method_id_calls = 0;
    int new_global_ref_calls = 0;
    int delete_global_ref_calls = 0;
    int delete_local_ref_calls = 0;
    int new_object_calls = 0;
    int new_string_utf_calls = 0;

    MockJClass scan_progress_cls{"app/kiddos/pocketscan/engine/ScanProgress"};
    MockJClass mesh_summary_cls{"app/kiddos/pocketscan/engine/MeshExportSummary"};
    uintptr_t scan_progress_ctor_token = 0x1001;
    uintptr_t mesh_summary_ctor_token = 0x1002;

    std::vector<std::unique_ptr<MockJString>> strings;
    std::vector<std::unique_ptr<MockCreatedObject>> objects;
};

MockJniState* g_mock_jni = nullptr;

jclass MockFindClass(JNIEnv* /*env*/, const char* name) {
    if (!g_mock_jni || !name) {
        return nullptr;
    }
    ++g_mock_jni->find_class_calls;
    const std::string cls_name(name);
    if (cls_name == "app/kiddos/pocketscan/engine/ScanProgress") {
        return &g_mock_jni->scan_progress_cls;
    }
    if (cls_name == "app/kiddos/pocketscan/engine/MeshExportSummary") {
        return &g_mock_jni->mesh_summary_cls;
    }
    return nullptr;
}

jboolean MockExceptionCheck(JNIEnv* /*env*/) {
    return JNI_FALSE;
}

void MockExceptionClear(JNIEnv* /*env*/) {}

jobject MockNewGlobalRef(JNIEnv* /*env*/, jobject obj) {
    if (g_mock_jni) {
        ++g_mock_jni->new_global_ref_calls;
    }
    return obj;
}

void MockDeleteGlobalRef(JNIEnv* /*env*/, jobject /*global_ref*/) {
    if (g_mock_jni) {
        ++g_mock_jni->delete_global_ref_calls;
    }
}

void MockDeleteLocalRef(JNIEnv* /*env*/, jobject /*local_ref*/) {
    if (g_mock_jni) {
        ++g_mock_jni->delete_local_ref_calls;
    }
}

jmethodID MockGetMethodID(
    JNIEnv* /*env*/,
    jclass clazz,
    const char* name,
    const char* sig) {
    if (!g_mock_jni || !clazz || !name || !sig) {
        return nullptr;
    }
    ++g_mock_jni->get_method_id_calls;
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
    if (!g_mock_jni || !clazz || !method_id) {
        return nullptr;
    }
    ++g_mock_jni->new_object_calls;

    auto obj = std::make_unique<MockCreatedObject>();
    const auto ctor_id = reinterpret_cast<uintptr_t>(method_id);

    if (clazz == &g_mock_jni->scan_progress_cls &&
        ctor_id == g_mock_jni->scan_progress_ctor_token) {
        obj->kind = MockObjectKind::kScanProgress;
        obj->keyframe_count = va_arg(args, jint);
        // float arguments in C variadic functions are promoted to double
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
        // jboolean (uint8_t) in C variadic functions is promoted to int
        obj->success = (va_arg(args, int) != 0);
        obj->vertex_count = va_arg(args, jint);
        obj->triangle_count = va_arg(args, jint);
        auto* j_glb = static_cast<MockJString*>(va_arg(args, jstring));
        auto* j_obj = static_cast<MockJString*>(va_arg(args, jstring));
        auto* j_err = static_cast<MockJString*>(va_arg(args, jstring));
        if (j_glb) obj->glb_path = j_glb->value;
        if (j_obj) obj->obj_path = j_obj->value;
        if (j_err) obj->error_message = j_err->value;
        obj->is_watertight = (va_arg(args, int) != 0);
        obj->boundary_edge_count = va_arg(args, jint);
    }

    jobject raw_ptr = obj.get();
    g_mock_jni->objects.push_back(std::move(obj));
    return raw_ptr;
}

jstring MockNewStringUTF(JNIEnv* /*env*/, const char* bytes) {
    if (!g_mock_jni) {
        return nullptr;
    }
    ++g_mock_jni->new_string_utf_calls;
    auto str = std::make_unique<MockJString>(bytes ? std::string(bytes) : std::string());
    jstring raw_ptr = str.get();
    g_mock_jni->strings.push_back(std::move(str));
    return raw_ptr;
}

const char* MockGetStringUTFChars(JNIEnv* /*env*/, jstring str, jboolean* is_copy) {
    if (is_copy) {
        *is_copy = JNI_FALSE;
    }
    if (!str) {
        return nullptr;
    }
    return static_cast<MockJString*>(str)->value.c_str();
}

void MockReleaseStringUTFChars(JNIEnv* /*env*/, jstring /*str*/, const char* /*utf*/) {}

struct ScopedMockJniEnv {
    MockJniState state;
    JNINativeInterface native_interface{};
    JNIEnv env{};
    JNIInvokeInterface invoke_interface{};
    JavaVM vm{};

    static JNIEnv* s_active_env;

    static jint MockGetEnv(JavaVM* /*vm*/, void** out_env, jint /*version*/) {
        if (!out_env || !s_active_env) {
            return JNI_ERR;
        }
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

// Helper to build a synthetic `MockArFrameInput` with valid YUV planes and 36 3D points
MockArFrameInput BuildSyntheticMockArFrame(
    uint64_t frame_id,
    int64_t timestamp_ns,
    float tx_meters,
    const std::vector<uint8_t>& y_plane,
    const std::vector<uint8_t>& u_plane,
    const std::vector<uint8_t>& v_plane,
    int width,
    int height) {
    MockArFrameInput frame;
    frame.frame_id = frame_id;
    frame.timestamp_ns = timestamp_ns;
    frame.tracking_state = AR_TRACKING_STATE_TRACKING;
    frame.T_wc_gl = Eigen::Matrix4f::Identity();
    frame.T_wc_gl(0, 3) = tx_meters;
    frame.cpu_intrinsics = {120.0f, 120.0f, width * 0.5f, height * 0.5f, width, height};
    frame.y_ptr = y_plane.data();
    frame.u_ptr = u_plane.data();
    frame.v_ptr = v_plane.data();
    frame.y_row_stride = width;
    frame.uv_row_stride = width / 2;
    frame.uv_pixel_stride = 1;

    // 36 points in front of the CV camera (+Z in CV = -Z in OpenGL) matching the
    // inclined tabletop inverse-depth gradient so Huber IRLS recovers a positive metric scale
    const Eigen::Matrix4f T_wc_cv = ArCoreTracker::ConvertGlPoseToCvPose(frame.T_wc_gl);
    for (int gy = 0; gy < 6; ++gy) {
        for (int gx = 0; gx < 6; ++gx) {
            const float u = (0.20f + 0.10f * static_cast<float>(gx)) * static_cast<float>(width);
            const float v = (0.25f + 0.10f * static_cast<float>(gy)) * static_cast<float>(height);
            const float ux = u / static_cast<float>(std::max(1, width - 1));
            const float vy = v / static_cast<float>(std::max(1, height - 1));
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
    return frame;
}

// ============================================================================
// TC-P5.2-01: Worker Threads Spawn on Init() and Join Cleanly on Shutdown()
// ============================================================================
TEST(ReconstructionPipelineJniTest, WorkerThreadsSpawnOnInitAndJoinCleanlyOnShutdown) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    BenchmarkReconstructionPipeline pipeline;
    EXPECT_FALSE(pipeline.IsRunning());

    // 1. Failing Init with invalid model path must leave pipeline stopped
    EXPECT_FALSE(pipeline.Init(nullptr, "/tmp/pocketscan_cache", "/nonexistent/model.tflite"));
    EXPECT_FALSE(pipeline.IsRunning());

    // 2. Valid Init spawns background depth_worker_ and tsdf_worker_
    ASSERT_TRUE(pipeline.Init(
        nullptr,
        "/tmp/pocketscan_cache",
        model_path,
        /*voxel_size_meters=*/0.004f,
        /*sdf_trunc_meters=*/0.016f));
    EXPECT_TRUE(pipeline.IsRunning());
    EXPECT_FLOAT_EQ(pipeline.GetTsdfVolumeManager().GetVoxelLength(), 0.004f);
    EXPECT_FLOAT_EQ(pipeline.GetTsdfVolumeManager().GetSdfTrunc(), 0.016f);
    EXPECT_EQ(pipeline.GetKeyframeCount(), 0);

    // 3. Re-initializing cleanly restarts workers with updated parameters
    ASSERT_TRUE(pipeline.Init(
        nullptr,
        "/tmp/pocketscan_cache",
        model_path,
        /*voxel_size_meters=*/0.0025f,
        /*sdf_trunc_meters=*/0.010f));
    EXPECT_TRUE(pipeline.IsRunning());
    EXPECT_FLOAT_EQ(pipeline.GetTsdfVolumeManager().GetVoxelLength(), 0.0025f);
    EXPECT_FLOAT_EQ(pipeline.GetTsdfVolumeManager().GetSdfTrunc(), 0.010f);

    // 4. Shutdown joins both worker threads cleanly and is idempotent
    pipeline.Shutdown();
    EXPECT_FALSE(pipeline.IsRunning());
    pipeline.Shutdown();
    EXPECT_FALSE(pipeline.IsRunning());
}

// ============================================================================
// TC-P5.2-02: End-to-End Multi-Threaded Queue Flow & Lock-Free Atomic Telemetry
// ============================================================================
TEST(ReconstructionPipelineJniTest, EndToEndAsyncWorkerQueuesAndLockFreeAtomicTelemetry) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    PipelineConfig cfg;
    cfg.model_asset_path = model_path;
    cfg.cache_dir = "/tmp/pocketscan_cache";
    cfg.voxel_size_meters = 0.005f;
    cfg.sdf_trunc_meters = 0.020f;
    cfg.target_depth_width = 64;
    cfg.target_depth_height = 64;

    BenchmarkReconstructionPipeline pipeline;
    ASSERT_TRUE(pipeline.Init(cfg));
    pipeline.SetRoiBoundingBox(-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.5f);

    constexpr int kW = 64;
    constexpr int kH = 64;
    std::vector<uint8_t> y_plane(static_cast<size_t>(kW * kH), 150);
    std::vector<uint8_t> u_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 120);
    std::vector<uint8_t> v_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 140);

    // Feed 5 frames with 3 cm translation per frame:
    // Frame 0 (0 cm), Frame 2 (6 cm), Frame 4 (12 cm) pass Gate 3 (> 5 cm) -> 3 keyframes
    for (int i = 0; i < 5; ++i) {
        const MockArFrameInput frame = BuildSyntheticMockArFrame(
            static_cast<uint64_t>(i),
            1'000'000'000LL + static_cast<int64_t>(i) * 100'000'000LL,
            0.03f * static_cast<float>(i),
            y_plane,
            u_plane,
            v_plane,
            kW,
            kH);
        pipeline.ProcessMockFrame(frame);
    }

    ASSERT_TRUE(pipeline.FlushInFlightQueues(10000));
    EXPECT_TRUE(pipeline.GetCaptureToDepthQueue().Empty());
    EXPECT_TRUE(pipeline.GetDepthToTsdfQueue().Empty());

    const ScanProgress progress = pipeline.OnDrawFrame(/*camera_texture_id=*/1);
    EXPECT_EQ(progress.keyframe_count, 3);
    EXPECT_GT(progress.last_inference_ms, 0.0f);
    EXPECT_GT(progress.last_scale_factor, 0.0f);
    EXPECT_GE(progress.matched_sparse_points, 12);
    EXPECT_EQ(progress.tracking_state, static_cast<int>(AR_TRACKING_STATE_TRACKING));
    EXPECT_GT(pipeline.GetTsdfVolumeManager().GetAllocatedBlockCount(), 0u);

    pipeline.Shutdown();
}

// ============================================================================
// TC-P5.2-03: ResetVolume Clears Queues, Volume State & Telemetry Counters
// ============================================================================
TEST(ReconstructionPipelineJniTest, ResetVolumeClearsQueuesStateAndTelemetryCounters) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    PipelineConfig cfg;
    cfg.model_asset_path = model_path;
    cfg.cache_dir = "/tmp/pocketscan_cache";
    cfg.voxel_size_meters = 0.005f;
    cfg.sdf_trunc_meters = 0.020f;
    cfg.target_depth_width = 64;
    cfg.target_depth_height = 64;

    BenchmarkReconstructionPipeline pipeline;
    ASSERT_TRUE(pipeline.Init(cfg));
    pipeline.SetRoiBoundingBox(-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.5f);

    constexpr int kW = 64;
    constexpr int kH = 64;
    std::vector<uint8_t> y_plane(static_cast<size_t>(kW * kH), 160);
    std::vector<uint8_t> u_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 128);
    std::vector<uint8_t> v_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 128);

    pipeline.ProcessMockFrame(BuildSyntheticMockArFrame(
        1, 1'000'000'000LL, 0.0f, y_plane, u_plane, v_plane, kW, kH));
    pipeline.ProcessMockFrame(BuildSyntheticMockArFrame(
        2, 1'100'000'000LL, 0.08f, y_plane, u_plane, v_plane, kW, kH));

    ASSERT_TRUE(pipeline.FlushInFlightQueues(10000));
    EXPECT_EQ(pipeline.GetKeyframeCount(), 2);
    EXPECT_GT(pipeline.GetTsdfVolumeManager().GetAllocatedBlockCount(), 0u);
    EXPECT_EQ(pipeline.GetPoseGraph().GetNodeCount(), 2u);

    pipeline.ResetVolume();

    const ScanProgress reset_progress = pipeline.GetScanProgress();
    EXPECT_EQ(reset_progress.keyframe_count, 0);
    EXPECT_FLOAT_EQ(reset_progress.last_inference_ms, 0.0f);
    EXPECT_FLOAT_EQ(reset_progress.last_scale_factor, 1.0f);
    EXPECT_EQ(reset_progress.matched_sparse_points, 0);
    EXPECT_EQ(pipeline.GetTsdfVolumeManager().GetAllocatedBlockCount(), 0u);
    EXPECT_EQ(pipeline.GetPoseGraph().GetNodeCount(), 0u);
    EXPECT_EQ(pipeline.GetArCoreTracker().GetAcceptedKeyframeCount(), 0u);

    pipeline.Shutdown();
}

// ============================================================================
// TC-P5.2-04: JNI Bridge Contract, Cached jclass/jmethodID, and Mesh Export
// ============================================================================
TEST(ReconstructionPipelineJniTest, JniBridgeLifecycleClassCachingAndMethodContract) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;

    // 1. Verify JNI_OnLoad caches ScanProgress & MeshExportSummary classes and constructors
    EXPECT_FALSE(IsJniCacheInitialized());
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);
    EXPECT_TRUE(IsJniCacheInitialized());
    EXPECT_NE(GetCachedScanProgressClass(), nullptr);
    EXPECT_NE(GetCachedScanProgressCtor(), nullptr);
    EXPECT_NE(GetCachedMeshExportSummaryClass(), nullptr);
    EXPECT_NE(GetCachedMeshExportSummaryCtor(), nullptr);

    const int initial_find_class_calls = mock_jni.state.find_class_calls;
    const int initial_get_method_id_calls = mock_jni.state.get_method_id_calls;
    EXPECT_EQ(initial_find_class_calls, 2);
    EXPECT_EQ(initial_get_method_id_calls, 2);

    // 2. Verify nativeCreateEngine initializes ReconstructionPipeline
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    jstring j_cache_dir = mock_jni.MakeJString("/tmp/pocketscan_jni_cache");
    jstring j_model_path = mock_jni.MakeJString(model_path);

    const jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            /*thiz=*/nullptr,
            /*asset_manager=*/nullptr,
            j_cache_dir,
            j_model_path,
            /*voxel_size_meters=*/0.005f,
            /*sdf_trunc_meters=*/0.020f);
    ASSERT_NE(handle, 0L);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    pipeline->SetTargetDepthResolution(64, 64);

    // 3. Verify nativeOnResume, nativeOnSurfaceChanged, nativeSetRoiBoundingBox
    EXPECT_EQ(
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnResume(
            env, nullptr, handle, nullptr, nullptr),
        JNI_TRUE);
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnSurfaceChanged(
        env, nullptr, handle, /*display_rotation=*/0, /*width=*/1080, /*height=*/2400);
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiBoundingBox(
        env, nullptr, handle, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.5f);

    // 4. Enqueue mock frames and verify nativeOnDrawFrame returns ScanProgress using cached jclass/jmethodID
    constexpr int kW = 64;
    constexpr int kH = 64;
    std::vector<uint8_t> y_plane(static_cast<size_t>(kW * kH), 155);
    std::vector<uint8_t> u_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 120);
    std::vector<uint8_t> v_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 135);

    BenchmarkArCoreTracker mock_tracker;
    mock_tracker.SetGatekeeperConfig(pipeline->GetArCoreTracker().GetGatekeeperConfig());
    for (int i = 0; i < 4; ++i) {
        KeyframePacket captured;
        LockFreeRingBuffer<KeyframePacket, 4> tmp_queue;
        const bool ok = mock_tracker.ProcessMockFrame(
            BuildSyntheticMockArFrame(
                static_cast<uint64_t>(i),
                1'000'000'000LL + static_cast<int64_t>(i) * 100'000'000LL,
                0.06f * static_cast<float>(i),
                y_plane,
                u_plane,
                v_plane,
                kW,
                kH),
            tmp_queue,
            &captured,
            pipeline->IsCaptureEnabled());
        if (ok) {
            pipeline->EnqueueKeyframePacket(std::move(captured));
        }
    }
    pipeline->GetArCoreTracker().CopyTelemetryFrom(mock_tracker);
    ASSERT_TRUE(pipeline->FlushInFlightQueues(10000));

    jobject progress_obj_1 =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnDrawFrame(
            env, nullptr, handle, /*camera_texture_id=*/7);
    jobject progress_obj_2 =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnDrawFrame(
            env, nullptr, handle, /*camera_texture_id=*/7);
    ASSERT_NE(progress_obj_1, nullptr);
    ASSERT_NE(progress_obj_2, nullptr);

    // Verify zero additional FindClass or GetMethodID calls occurred during nativeOnDrawFrame!
    EXPECT_EQ(mock_jni.state.find_class_calls, initial_find_class_calls);
    EXPECT_EQ(mock_jni.state.get_method_id_calls, initial_get_method_id_calls);

    const auto* parsed_progress = static_cast<MockCreatedObject*>(progress_obj_2);
    EXPECT_EQ(parsed_progress->kind, MockObjectKind::kScanProgress);
    EXPECT_EQ(parsed_progress->keyframe_count, 4);
    EXPECT_GT(parsed_progress->last_inference_ms, 0.0f);
    EXPECT_GT(parsed_progress->last_scale_factor, 0.0f);
    EXPECT_GE(parsed_progress->matched_sparse_points, 12);
    EXPECT_EQ(parsed_progress->tracking_state, static_cast<int>(AR_TRACKING_STATE_TRACKING));
    EXPECT_GT(parsed_progress->tsdf_memory_mb, 0.0f);
    EXPECT_GE(parsed_progress->tsdf_memory_limit_mb, 0.0f);
    EXPECT_GT(parsed_progress->process_rss_mb, 0.0f);
    EXPECT_FALSE(parsed_progress->tsdf_memory_budget_reached);

    // 4b. Verify memory telemetry round-trips via nativeOnDrawFrame using cached ctor
    jobject progress_obj_3 =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnDrawFrame(
            env, nullptr, handle, /*camera_texture_id=*/7);
    ASSERT_NE(progress_obj_3, nullptr);
    const auto* parsed_progress_3 = static_cast<MockCreatedObject*>(progress_obj_3);
    EXPECT_EQ(parsed_progress_3->kind, MockObjectKind::kScanProgress);
    EXPECT_GT(parsed_progress_3->tsdf_memory_mb, 0.0f);
    EXPECT_GE(parsed_progress_3->tsdf_memory_limit_mb, 0.0f);
    EXPECT_GT(parsed_progress_3->process_rss_mb, 0.0f);
    EXPECT_FALSE(parsed_progress_3->tsdf_memory_budget_reached);

    // 5. Verify nativeExtractAndExportMesh flushes queues and returns MeshExportSummary
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "pocketscan_phase5_2_jni_export_test";
    std::filesystem::remove_all(tmp_dir);
    const std::string glb_path = (tmp_dir / "jni_model.glb").string();
    const std::string obj_path = (tmp_dir / "jni_model.obj").string();

    jstring j_glb_path = mock_jni.MakeJString(glb_path);
    jstring j_obj_path = mock_jni.MakeJString(obj_path);

    jobject summary_obj =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMesh(
            env, nullptr, handle, j_glb_path, j_obj_path);
    ASSERT_NE(summary_obj, nullptr);

    const auto* parsed_summary = static_cast<MockCreatedObject*>(summary_obj);
    EXPECT_EQ(parsed_summary->kind, MockObjectKind::kMeshExportSummary);
    EXPECT_TRUE(parsed_summary->success) << parsed_summary->error_message;
    EXPECT_GT(parsed_summary->vertex_count, 0);
    EXPECT_GT(parsed_summary->triangle_count, 0);
    EXPECT_EQ(parsed_summary->glb_path, glb_path);
    EXPECT_EQ(parsed_summary->obj_path, obj_path);
    EXPECT_TRUE(parsed_summary->error_message.empty());
    EXPECT_TRUE(std::filesystem::exists(glb_path));
    EXPECT_TRUE(std::filesystem::exists(obj_path));

    // 6. Verify nativeResetVolume, nativeOnPause, nativeDestroyEngine, and JNI_OnUnload
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeResetVolume(
        env, nullptr, handle);
    jobject progress_after_reset =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnDrawFrame(
            env, nullptr, handle, /*camera_texture_id=*/7);
    ASSERT_NE(progress_after_reset, nullptr);
    EXPECT_EQ(static_cast<MockCreatedObject*>(progress_after_reset)->keyframe_count, 0);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnPause(
        env, nullptr, handle);
    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);

    JNI_OnUnload(&mock_jni.vm, nullptr);
    EXPECT_FALSE(IsJniCacheInitialized());

    std::filesystem::remove_all(tmp_dir);
}

// ============================================================================
// TC-P5.2-05: Real `data/table_scene` End-to-End Pipeline & JNI Bridge Test
// ============================================================================
TEST(ReconstructionPipelineJniTest, TableSceneFullPipelineAndJniBridgeExportToTestResultOutput) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto scene_dir = GetTableSceneDir();
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(scene_dir.empty());
    ASSERT_FALSE(models_dir.empty());

    Intrinsics cpu_calib{};
    ASSERT_TRUE(LoadTableSceneCalibration(scene_dir, cpu_calib));
    const auto manifest = LoadTableSceneRgbManifest(scene_dir, 6);
    ASSERT_EQ(manifest.size(), 6u);

    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();
    jstring j_cache_dir = mock_jni.MakeJString("/tmp/pocketscan_cache");
    jstring j_model_path = mock_jni.MakeJString(model_path);

    const jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            /*thiz=*/nullptr,
            /*asset_manager=*/nullptr,
            j_cache_dir,
            j_model_path,
            /*voxel_size_meters=*/0.003f,
            /*sdf_trunc_meters=*/0.015f);
    ASSERT_NE(handle, 0L);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    pipeline->GetTsdfVolumeManager().ConfigureVolume(
        /*voxel_length=*/0.003f,
        /*sdf_trunc=*/0.015f,
        /*volume_unit_resolution=*/16,
        /*depth_sampling_stride=*/2);
    pipeline->SetTargetDepthResolution(512, 312);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiBoundingBox(
        env, nullptr, handle, -0.48f, -0.48f, 0.25f, 0.48f, 0.48f, 1.25f);

    // Enqueue all 6 real `data/table_scene` keyframes into the asynchronous multi-threaded pipeline
    for (size_t frame_idx = 0; frame_idx < manifest.size(); ++frame_idx) {
        int src_w = 0, src_h = 0;
        std::vector<uint8_t> rgb_full;
        ASSERT_TRUE(DecodePngRgb888(
            scene_dir / manifest[frame_idx].relative_rgb_path, src_w, src_h, rgb_full));

        cpu_calib.width = src_w;
        cpu_calib.height = src_h;

        Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
        T_wc(0, 3) = -0.0005f * static_cast<float>(frame_idx);
        T_wc(1, 3) = -0.0002f * static_cast<float>(frame_idx);

        // Build 36 metric 3D feature anchors on the inclined tabletop plane
        const Intrinsics scaled_K = cpu_calib.ScaleTo(512, 312);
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
                world_pts.emplace_back(p_w.x(), p_w.y(), p_w.z(), 0.90f);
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

    // Export via JNI bridge (which flushes in-flight queues and runs Marching Cubes + 4-stage cleanup)
    const std::filesystem::path project_root = scene_dir.parent_path().parent_path();
    const std::filesystem::path output_dir = project_root / "test-result" / "output";
    std::filesystem::create_directories(output_dir);

    const std::string glb_path = (output_dir / "table_scene.glb").string();
    const std::string obj_path = (output_dir / "table_scene.obj").string();
    jstring j_glb_path = mock_jni.MakeJString(glb_path);
    jstring j_obj_path = mock_jni.MakeJString(obj_path);

    jobject summary_obj =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMesh(
            env, nullptr, handle, j_glb_path, j_obj_path);
    ASSERT_NE(summary_obj, nullptr);

    const auto* summary = static_cast<MockCreatedObject*>(summary_obj);
    ASSERT_TRUE(summary->success) << summary->error_message;
    EXPECT_GT(summary->vertex_count, 5000);
    EXPECT_GT(summary->triangle_count, 10000);
    EXPECT_EQ(summary->glb_path, glb_path);
    EXPECT_EQ(summary->obj_path, obj_path);
    ASSERT_TRUE(std::filesystem::exists(glb_path));
    ASSERT_TRUE(std::filesystem::exists(obj_path));

    // Verify telemetry after full pipeline execution
    jobject progress_obj =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnDrawFrame(
            env, nullptr, handle, /*camera_texture_id=*/1);
    ASSERT_NE(progress_obj, nullptr);
    const auto* progress = static_cast<MockCreatedObject*>(progress_obj);
    EXPECT_EQ(progress->keyframe_count, 6);
    EXPECT_GT(progress->last_inference_ms, 0.0f);
    EXPECT_GT(progress->last_scale_factor, 0.0f);
    EXPECT_EQ(progress->matched_sparse_points, 36);

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
}

TEST(ReconstructionPipelineJniTest, ZeroArCoreScanBootstrapsAndReconstructsUsingSift) {
    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();

    BenchmarkReconstructionPipeline pipeline;
    PipelineConfig cfg;
    cfg.model_asset_path = model_path;
    cfg.cache_dir = "/tmp/pocketscan_cache";
    cfg.voxel_size_meters = 0.005f;
    cfg.sdf_trunc_meters = 0.020f;
    cfg.target_depth_width = 240;
    cfg.target_depth_height = 180;
    ASSERT_TRUE(pipeline.Init(cfg));
    pipeline.SetRoiBoundingBox(-2.0f, -2.0f, -2.0f, 2.0f, 2.0f, 2.0f);

    constexpr int kW = 240;
    constexpr int kH = 180;
    const Intrinsics K{220.0f, 220.0f, 120.0f, 90.0f, kW, kH};

    // Render a textured plane at world z = 1.0 m into YUV420 frames with ZERO ARCore world_pts
    auto make_zero_arcore_frame = [&](uint64_t id, int64_t ts_ns, float tx,
                                      std::vector<uint8_t>& y_buf,
                                      std::vector<uint8_t>& u_buf,
                                      std::vector<uint8_t>& v_buf) {
        y_buf.assign(static_cast<size_t>(kW * kH), 20);
        u_buf.assign(static_cast<size_t>((kW / 2) * (kH / 2)), 128);
        v_buf.assign(static_cast<size_t>((kW / 2) * (kH / 2)), 128);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const Eigen::Vector3f ray_c(
                    (static_cast<float>(x) - K.cx) / K.fx,
                    (static_cast<float>(y) - K.cy) / K.fy,
                    1.0f);
                const float s = 1.0f / ray_c.z();
                const float wx = tx + s * ray_c.x();
                const float wy = s * ray_c.y();
                const float v1 = std::sin(wx * 47.0f + 0.3f * wy * wy) * std::cos(wy * 53.0f - 0.5f * wx);
                const float v2 = std::sin(wx * 113.0f + wy * 79.0f) * std::cos(wx * 31.0f - wy * 97.0f);
                const float v3 = std::sin((wx + 0.7f) * (wy - 0.4f) * 190.0f);
                const int iv = std::clamp(static_cast<int>(128.0f + 60.0f * v1 + 45.0f * v2 + 25.0f * v3), 0, 255);
                y_buf[static_cast<size_t>(y * kW + x)] = static_cast<uint8_t>(iv);
            }
        }
        MockArFrameInput f;
        f.frame_id = id;
        f.timestamp_ns = ts_ns;
        f.tracking_state = AR_TRACKING_STATE_TRACKING;
        f.T_wc_gl = Eigen::Matrix4f::Identity();
        f.T_wc_gl(0, 3) = tx;
        f.cpu_intrinsics = K;
        f.y_ptr = y_buf.data();
        f.u_ptr = u_buf.data();
        f.v_ptr = v_buf.data();
        f.y_row_stride = kW;
        f.uv_row_stride = kW / 2;
        f.uv_pixel_stride = 1;
        return f;
    };

    std::vector<uint8_t> y, u, v;
    for (int i = 0; i < 4; ++i) {
        const auto frame = make_zero_arcore_frame(
            static_cast<uint64_t>(i),
            1'000'000'000LL + static_cast<int64_t>(i) * 300'000'000LL,
            0.08f * static_cast<float>(i),
            y, u, v);
        pipeline.ProcessMockFrame(frame);
        ASSERT_TRUE(pipeline.FlushInFlightQueues(10000));
    }

    const ScanProgress progress = pipeline.GetScanProgress();
    EXPECT_EQ(progress.live_arcore_points, 0);
    EXPECT_GT(progress.live_sift_points, 0);
    EXPECT_GE(pipeline.GetKeyframeCount(), 2);
    pipeline.Shutdown();
}

TEST(ReconstructionPipelineJniTest, StopDepthInferenceForReconstructionReleasesDepthAndExportsMesh) {
    ScopedMockJniEnv mock_jni;
    JNIEnv* env = &mock_jni.env;
    ASSERT_EQ(JNI_OnLoad(&mock_jni.vm, nullptr), JNI_VERSION_1_6);

    const auto models_dir = GetModelsDir();
    ASSERT_FALSE(models_dir.empty());
    const std::string model_path =
        (models_dir / "depth_anything_v2_small_fp16.tflite").string();
    jstring j_cache_dir = mock_jni.MakeJString("/tmp/pocketscan_jni_stop_depth_cache");
    jstring j_model_path = mock_jni.MakeJString(model_path);

    const jlong handle =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
            env,
            /*thiz=*/nullptr,
            /*asset_manager=*/nullptr,
            j_cache_dir,
            j_model_path,
            /*voxel_size_meters=*/0.005f,
            /*sdf_trunc_meters=*/0.020f);
    ASSERT_NE(handle, 0L);

    auto* pipeline = reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
    pipeline->SetTargetDepthResolution(64, 64);

    constexpr int kW = 64;
    constexpr int kH = 64;
    std::vector<uint8_t> y_plane(static_cast<size_t>(kW * kH), 155);
    std::vector<uint8_t> u_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 120);
    std::vector<uint8_t> v_plane(static_cast<size_t>((kW / 2) * (kH / 2)), 135);

    BenchmarkArCoreTracker mock_tracker;
    mock_tracker.SetGatekeeperConfig(pipeline->GetArCoreTracker().GetGatekeeperConfig());
    for (int i = 0; i < 3; ++i) {
        KeyframePacket captured;
        LockFreeRingBuffer<KeyframePacket, 4> tmp_queue;
        const bool ok = mock_tracker.ProcessMockFrame(
            BuildSyntheticMockArFrame(
                static_cast<uint64_t>(i),
                1'000'000'000LL + static_cast<int64_t>(i) * 100'000'000LL,
                0.06f * static_cast<float>(i),
                y_plane,
                u_plane,
                v_plane,
                kW,
                kH),
            tmp_queue,
            &captured,
            pipeline->IsCaptureEnabled());
        if (ok) {
            ASSERT_TRUE(pipeline->EnqueueKeyframePacket(std::move(captured)));
        }
    }
    ASSERT_TRUE(pipeline->FlushInFlightQueues(10000));
    ASSERT_GE(pipeline->GetKeyframeCount(), 1);
    ASSERT_TRUE(pipeline->GetDepthEstimator().IsInitialized());

    // Push an already-inferred MetricKeyframe into depth_to_tsdf_queue_ and confirm
    // StopDepthInferenceForReconstruction drains it into the TSDF volume.
    MetricKeyframe queued_mkf;
    queued_mkf.frame_id = 999;
    queued_mkf.timestamp_ns = 2'000'000'000LL;
    queued_mkf.T_wc = Eigen::Matrix4f::Identity();
    queued_mkf.depth_intrinsics = Intrinsics{55.0f, 55.0f, 32.0f, 32.0f, kW, kH};
    queued_mkf.metric_depth_m.assign(static_cast<size_t>(kW * kH), 1.0f);
    queued_mkf.rgb_aligned.assign(static_cast<size_t>(kW * kH * 3), 180);
    const int kfs_before_stop = pipeline->GetKeyframeCount();
    ASSERT_TRUE(pipeline->GetDepthToTsdfQueue().PushDropOldest(std::move(queued_mkf)));

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeStopDepthInferenceForReconstruction(
        env, nullptr, handle);

    EXPECT_TRUE(pipeline->IsDepthInferenceStopped());
    EXPECT_FALSE(pipeline->GetDepthEstimator().IsInitialized());
    EXPECT_TRUE(pipeline->GetCaptureToDepthQueue().Empty());
    EXPECT_TRUE(pipeline->GetDepthToTsdfQueue().Empty());
    EXPECT_EQ(pipeline->GetKeyframeCount(), kfs_before_stop + 1);

    // Enqueuing raw keyframes while depth inference is stopped must be rejected.
    KeyframePacket late_pkt;
    late_pkt.frame_id = 1000;
    EXPECT_FALSE(pipeline->EnqueueKeyframePacket(std::move(late_pkt)));

    // Export must still succeed using the integrated keyframes.
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "pocketscan_stop_depth_export_test";
    std::filesystem::remove_all(tmp_dir);
    const std::string glb_path = (tmp_dir / "stopped_depth_model.glb").string();
    const std::string obj_path = (tmp_dir / "stopped_depth_model.obj").string();

    jstring j_glb_path = mock_jni.MakeJString(glb_path);
    jstring j_obj_path = mock_jni.MakeJString(obj_path);
    jobject summary_obj =
        Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMesh(
            env, nullptr, handle, j_glb_path, j_obj_path);
    ASSERT_NE(summary_obj, nullptr);
    const auto* summary = static_cast<MockCreatedObject*>(summary_obj);
    EXPECT_TRUE(summary->success) << summary->error_message;
    EXPECT_GT(summary->vertex_count, 0);
    EXPECT_GT(summary->triangle_count, 0);
    EXPECT_TRUE(std::filesystem::exists(glb_path));
    EXPECT_TRUE(std::filesystem::exists(obj_path));

    Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
        env, nullptr, handle);
    JNI_OnUnload(&mock_jni.vm, nullptr);
}

TEST(ReconstructionPipelineJniTest, DroppedDepthToTsdfItemsDoNotCreateOrphanPoseGraphNodes) {
    ReconstructionPipeline pipeline;
    pipeline.GetTsdfVolumeManager().ConfigureVolume(0.01f, 0.04f, 16, 2);
    pipeline.GetTsdfVolumeManager().SetMultiViewConsistencyEnabled(false);

    constexpr int kW = 64;
    constexpr int kH = 48;
    const Intrinsics K{55.0f, 55.0f, 32.0f, 24.0f, kW, kH};

    // Workers are not running, so pushing past kDepthToTsdfQueueCapacity drops oldest items.
    constexpr size_t kPushCount = ReconstructionPipeline::kDepthToTsdfQueueCapacity + 5;
    for (size_t i = 0; i < kPushCount; ++i) {
        TsdfQueueItem item;
        item.add_to_pose_graph = true;
        item.metric_kf.frame_id = static_cast<uint64_t>(i + 1);
        item.metric_kf.timestamp_ns = static_cast<int64_t>(i + 1) * 100'000'000LL;
        item.metric_kf.T_wc = Eigen::Matrix4f::Identity();
        item.metric_kf.T_wc(0, 3) = 0.01f * static_cast<float>(i);
        item.metric_kf.depth_intrinsics = K;
        item.metric_kf.metric_depth_m.assign(static_cast<size_t>(kW * kH), 0.90f);
        item.metric_kf.rgb_aligned.assign(static_cast<size_t>(kW * kH * 3), 160);
        pipeline.GetDepthToTsdfQueue().PushDropOldest(std::move(item));
    }

    EXPECT_GT(pipeline.GetDepthToTsdfQueue().DroppedCount(), 0u);
    ASSERT_TRUE(pipeline.FlushInFlightQueues(5000));
    EXPECT_EQ(
        pipeline.GetPoseGraph().GetNodeCount(),
        static_cast<size_t>(pipeline.GetKeyframeCount()));
    EXPECT_EQ(
        pipeline.GetPoseGraph().GetNodeCount(),
        ReconstructionPipeline::kDepthToTsdfQueueCapacity);
}

TEST(ReconstructionPipelineJniTest, PreviewExtractionSkipsWhenQueueNonEmptyAndRunsWhenDrained) {
    ReconstructionPipeline pipeline;
    pipeline.GetTsdfVolumeManager().ConfigureVolume(0.01f, 0.04f, 16, 2);
    pipeline.GetTsdfVolumeManager().SetMultiViewConsistencyEnabled(false);
    pipeline.SetMeshPreviewEnabled(true);

    constexpr int kW = 64;
    constexpr int kH = 48;
    const Intrinsics K{55.0f, 55.0f, 32.0f, 24.0f, kW, kH};

    // Push kDefaultPreviewMeshKeyframeInterval + 1 items synchronously without workers running.
    // While items remain queued, MaybeUpdatePreviewMesh must skip; once drained, it runs.
    const size_t total = static_cast<size_t>(ReconstructionPipeline::kDefaultPreviewMeshKeyframeInterval + 1);
    for (size_t i = 0; i < total; ++i) {
        TsdfQueueItem item;
        item.add_to_pose_graph = false;
        item.metric_kf.frame_id = static_cast<uint64_t>(i + 1);
        item.metric_kf.timestamp_ns = static_cast<int64_t>(i + 1) * 100'000'000LL;
        item.metric_kf.T_wc = Eigen::Matrix4f::Identity();
        item.metric_kf.depth_intrinsics = K;
        item.metric_kf.metric_depth_m.assign(static_cast<size_t>(kW * kH), 0.90f);
        item.metric_kf.rgb_aligned.assign(static_cast<size_t>(kW * kH * 3), 160);
        pipeline.GetDepthToTsdfQueue().PushDropOldest(std::move(item));
    }

    ASSERT_TRUE(pipeline.FlushInFlightQueues(5000));
    PreviewMeshSnapshot snapshot;
    ASSERT_TRUE(pipeline.CopyPreviewMesh(snapshot));
    EXPECT_FALSE(snapshot.vertices.empty());
    EXPECT_FALSE(snapshot.indices.empty());
    EXPECT_EQ(pipeline.GetPreviewMeshVersion(), 1u);
}

}  // namespace
}  // namespace pocketscan

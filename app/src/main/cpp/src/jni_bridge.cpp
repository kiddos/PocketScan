#include "jni_bridge.h"

#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

#include <Eigen/Dense>
#include <arcore_c_api.h>
#include <open3d/Open3D.h>

#include "pocketscan_log.h"
#ifdef __ANDROID__
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#else
#include "tflite_host_stub.h"
#endif
#define LOGI(...) POCKETSCAN_LOGI("PocketScanJNI", __VA_ARGS__)
#define LOGW(...) POCKETSCAN_LOGW("PocketScanJNI", __VA_ARGS__)
#define LOGE(...) POCKETSCAN_LOGE("PocketScanJNI", __VA_ARGS__)

#include "reconstruction_pipeline.h"

namespace pocketscan {

namespace {

constexpr const char* kScanProgressClassName =
    "app/kiddos/pocketscan/engine/ScanProgress";
constexpr const char* kScanProgressCtorSig = "(IFFIIFFFFFFFIIFFFZ)V";

constexpr const char* kMeshExportSummaryClassName =
    "app/kiddos/pocketscan/engine/MeshExportSummary";
constexpr const char* kMeshExportSummaryCtorSig =
    "(ZIILjava/lang/String;Ljava/lang/String;Ljava/lang/String;ZI)V";

struct JniClassCache {
    std::atomic<bool> initialized{false};
    jclass scan_progress_class = nullptr;
    jmethodID scan_progress_ctor = nullptr;
    jclass mesh_export_summary_class = nullptr;
    jmethodID mesh_export_summary_ctor = nullptr;
};

JniClassCache g_jni_cache;
std::mutex g_jni_cache_mutex;

ReconstructionPipeline* FromHandle(jlong handle) noexcept {
    return reinterpret_cast<ReconstructionPipeline*>(static_cast<intptr_t>(handle));
}

std::string JStringToStdString(JNIEnv* env, jstring jstr) {
    if (env == nullptr || jstr == nullptr) {
        return {};
    }
    const char* chars = env->GetStringUTFChars(jstr, nullptr);
    if (chars == nullptr) {
        return {};
    }
    std::string result(chars);
    env->ReleaseStringUTFChars(jstr, chars);
    return result;
}

jobject ConstructScanProgressJvmObject(JNIEnv* env, const ScanProgress& progress) {
    if (env == nullptr) {
        return nullptr;
    }
    if (!g_jni_cache.initialized.load(std::memory_order_acquire)) {
        if (!EnsureJniCacheInitialized(env)) {
            return nullptr;
        }
    }
    return env->NewObject(
        g_jni_cache.scan_progress_class,
        g_jni_cache.scan_progress_ctor,
        static_cast<jint>(progress.keyframe_count),
        static_cast<jfloat>(progress.last_inference_ms),
        static_cast<jfloat>(progress.last_scale_factor),
        static_cast<jint>(progress.matched_sparse_points),
        static_cast<jint>(progress.tracking_state),
        static_cast<jfloat>(progress.pos_x),
        static_cast<jfloat>(progress.pos_y),
        static_cast<jfloat>(progress.pos_z),
        static_cast<jfloat>(progress.trans_x),
        static_cast<jfloat>(progress.trans_y),
        static_cast<jfloat>(progress.trans_z),
        static_cast<jfloat>(progress.trans_distance),
        static_cast<jint>(progress.live_arcore_points),
        static_cast<jint>(progress.live_sift_points),
        static_cast<jfloat>(progress.tsdf_memory_mb),
        static_cast<jfloat>(progress.tsdf_memory_limit_mb),
        static_cast<jfloat>(progress.process_rss_mb),
        static_cast<jboolean>(progress.tsdf_memory_budget_reached ? JNI_TRUE : JNI_FALSE));
}

jobject ConstructMeshExportSummaryJvmObject(JNIEnv* env, const MeshExportSummary& summary) {
    if (env == nullptr) {
        return nullptr;
    }
    if (!g_jni_cache.initialized.load(std::memory_order_acquire)) {
        if (!EnsureJniCacheInitialized(env)) {
            return nullptr;
        }
    }

    jstring j_glb_path = env->NewStringUTF(summary.glb_path.c_str());
    jstring j_obj_path = env->NewStringUTF(summary.obj_path.c_str());
    jstring j_error_msg = env->NewStringUTF(summary.error_message.c_str());

    jobject obj = env->NewObject(
        g_jni_cache.mesh_export_summary_class,
        g_jni_cache.mesh_export_summary_ctor,
        static_cast<jboolean>(summary.success ? JNI_TRUE : JNI_FALSE),
        static_cast<jint>(summary.vertex_count),
        static_cast<jint>(summary.triangle_count),
        j_glb_path,
        j_obj_path,
        j_error_msg,
        static_cast<jboolean>(summary.is_watertight ? JNI_TRUE : JNI_FALSE),
        static_cast<jint>(summary.boundary_edge_count));

    if (j_glb_path != nullptr) {
        env->DeleteLocalRef(j_glb_path);
    }
    if (j_obj_path != nullptr) {
        env->DeleteLocalRef(j_obj_path);
    }
    if (j_error_msg != nullptr) {
        env->DeleteLocalRef(j_error_msg);
    }

    return obj;
}

}  // namespace

bool EnsureJniCacheInitialized(JNIEnv* env) {
    if (g_jni_cache.initialized.load(std::memory_order_acquire)) {
        return true;
    }
    if (env == nullptr) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_jni_cache_mutex);
    if (g_jni_cache.initialized.load(std::memory_order_relaxed)) {
        return true;
    }

    jclass local_progress_cls = env->FindClass(kScanProgressClassName);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        local_progress_cls = nullptr;
    }
    if (local_progress_cls == nullptr) {
        LOGW("FindClass failed for %s", kScanProgressClassName);
        return false;
    }

    jmethodID progress_ctor =
        env->GetMethodID(local_progress_cls, "<init>", kScanProgressCtorSig);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        progress_ctor = nullptr;
    }
    if (progress_ctor == nullptr) {
        env->DeleteLocalRef(local_progress_cls);
        LOGE("GetMethodID failed for %s.<init>%s", kScanProgressClassName, kScanProgressCtorSig);
        return false;
    }

    jclass local_summary_cls = env->FindClass(kMeshExportSummaryClassName);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        local_summary_cls = nullptr;
    }
    if (local_summary_cls == nullptr) {
        env->DeleteLocalRef(local_progress_cls);
        LOGW("FindClass failed for %s", kMeshExportSummaryClassName);
        return false;
    }

    jmethodID summary_ctor =
        env->GetMethodID(local_summary_cls, "<init>", kMeshExportSummaryCtorSig);
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        summary_ctor = nullptr;
    }
    if (summary_ctor == nullptr) {
        env->DeleteLocalRef(local_progress_cls);
        env->DeleteLocalRef(local_summary_cls);
        LOGE("GetMethodID failed for %s.<init>%s",
             kMeshExportSummaryClassName,
             kMeshExportSummaryCtorSig);
        return false;
    }

    g_jni_cache.scan_progress_class =
        reinterpret_cast<jclass>(env->NewGlobalRef(local_progress_cls));
    g_jni_cache.scan_progress_ctor = progress_ctor;
    g_jni_cache.mesh_export_summary_class =
        reinterpret_cast<jclass>(env->NewGlobalRef(local_summary_cls));
    g_jni_cache.mesh_export_summary_ctor = summary_ctor;

    env->DeleteLocalRef(local_progress_cls);
    env->DeleteLocalRef(local_summary_cls);

    if (g_jni_cache.scan_progress_class == nullptr ||
        g_jni_cache.mesh_export_summary_class == nullptr) {
        if (g_jni_cache.scan_progress_class != nullptr) {
            env->DeleteGlobalRef(g_jni_cache.scan_progress_class);
            g_jni_cache.scan_progress_class = nullptr;
        }
        if (g_jni_cache.mesh_export_summary_class != nullptr) {
            env->DeleteGlobalRef(g_jni_cache.mesh_export_summary_class);
            g_jni_cache.mesh_export_summary_class = nullptr;
        }
        g_jni_cache.scan_progress_ctor = nullptr;
        g_jni_cache.mesh_export_summary_ctor = nullptr;
        return false;
    }

    g_jni_cache.initialized.store(true, std::memory_order_release);
    return true;
}

void ClearJniCache(JNIEnv* env) {
    std::lock_guard<std::mutex> lock(g_jni_cache_mutex);
    if (env != nullptr) {
        if (g_jni_cache.scan_progress_class != nullptr) {
            env->DeleteGlobalRef(g_jni_cache.scan_progress_class);
        }
        if (g_jni_cache.mesh_export_summary_class != nullptr) {
            env->DeleteGlobalRef(g_jni_cache.mesh_export_summary_class);
        }
    }
    g_jni_cache.scan_progress_class = nullptr;
    g_jni_cache.scan_progress_ctor = nullptr;
    g_jni_cache.mesh_export_summary_class = nullptr;
    g_jni_cache.mesh_export_summary_ctor = nullptr;
    g_jni_cache.initialized.store(false, std::memory_order_release);
}

bool IsJniCacheInitialized() noexcept {
    return g_jni_cache.initialized.load(std::memory_order_acquire);
}

jclass GetCachedScanProgressClass() noexcept {
    return g_jni_cache.scan_progress_class;
}

jmethodID GetCachedScanProgressCtor() noexcept {
    return g_jni_cache.scan_progress_ctor;
}

jclass GetCachedMeshExportSummaryClass() noexcept {
    return g_jni_cache.mesh_export_summary_class;
}

jmethodID GetCachedMeshExportSummaryCtor() noexcept {
    return g_jni_cache.mesh_export_summary_ctor;
}

}  // namespace pocketscan

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* /*reserved*/) {
    if (vm == nullptr) {
        return JNI_ERR;
    }
    JNIEnv* env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK || env == nullptr) {
        return JNI_ERR;
    }
    pocketscan::EnsureJniCacheInitialized(env);
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void* /*reserved*/) {
    if (vm == nullptr) {
        return;
    }
    JNIEnv* env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK && env != nullptr) {
        pocketscan::ClearJniCache(env);
    }
}

JNIEXPORT jlong JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
    JNIEnv* env,
    jobject /*thiz*/,
    jobject asset_manager,
    jstring cache_dir,
    jstring model_asset_path,
    jfloat voxel_size_meters,
    jfloat sdf_trunc_meters) {
    pocketscan::EnsureJniCacheInitialized(env);

    AAssetManager* native_asset_mgr = nullptr;
#ifdef __ANDROID__
    if (env != nullptr && asset_manager != nullptr) {
        native_asset_mgr = AAssetManager_fromJava(env, asset_manager);
    }
#else
    (void)asset_manager;
#endif

    const std::string cache_dir_str = pocketscan::JStringToStdString(env, cache_dir);
    std::string model_path_str = pocketscan::JStringToStdString(env, model_asset_path);
    if (model_path_str.empty()) {
        model_path_str = "models/depth_anything_v2_small_fp16.tflite";
    }

    auto pipeline = std::make_unique<pocketscan::ReconstructionPipeline>();
    if (!pipeline->Init(
            native_asset_mgr,
            cache_dir_str,
            model_path_str,
            static_cast<float>(voxel_size_meters),
            static_cast<float>(sdf_trunc_meters))) {
        LOGE("nativeCreateEngine failed to initialize ReconstructionPipeline");
        return 0L;
    }

    return reinterpret_cast<jlong>(pipeline.release());
}

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeReconfigure(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jobject asset_manager,
    jstring cache_dir,
    jstring model_asset_path,
    jfloat voxel_size_meters,
    jfloat sdf_trunc_meters) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        LOGE("nativeReconfigure called with null engine handle");
        return JNI_FALSE;
    }

    AAssetManager* native_asset_mgr = nullptr;
#ifdef __ANDROID__
    if (env != nullptr && asset_manager != nullptr) {
        native_asset_mgr = AAssetManager_fromJava(env, asset_manager);
    }
#else
    (void)asset_manager;
#endif

    const std::string cache_dir_str = pocketscan::JStringToStdString(env, cache_dir);
    std::string model_path_str = pocketscan::JStringToStdString(env, model_asset_path);
    if (model_path_str.empty()) {
        model_path_str = "models/depth_anything_v2_small_fp16.tflite";
    }

    const bool ok = pipeline->Reconfigure(
        native_asset_mgr,
        cache_dir_str,
        model_path_str,
        static_cast<float>(voxel_size_meters),
        static_cast<float>(sdf_trunc_meters));

    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnResume(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jobject app_context,
    jobject activity) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return JNI_FALSE;
    }
    return pipeline->OnResume(env, app_context, activity) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnPause(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->OnPause();
    }
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnSurfaceChanged(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jint display_rotation,
    jint width,
    jint height) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->OnSurfaceChanged(
            static_cast<int>(display_rotation),
            static_cast<int>(width),
            static_cast<int>(height));
    }
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiBoundingBox(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jfloat min_x,
    jfloat min_y,
    jfloat min_z,
    jfloat max_x,
    jfloat max_y,
    jfloat max_z) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->SetRoiBoundingBox(
            static_cast<float>(min_x),
            static_cast<float>(min_y),
            static_cast<float>(min_z),
            static_cast<float>(max_x),
            static_cast<float>(max_y),
            static_cast<float>(max_z));
    }
}

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnDrawFrame(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jint camera_texture_id) {
    auto* pipeline = pocketscan::FromHandle(handle);
    const pocketscan::ScanProgress progress =
        (pipeline != nullptr)
            ? pipeline->OnDrawFrame(static_cast<uint32_t>(camera_texture_id))
            : pocketscan::ScanProgress{};
    return pocketscan::ConstructScanProgressJvmObject(env, progress);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeResetVolume(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->ResetVolume();
    }
}

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMesh(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jstring output_glb_path,
    jstring output_obj_path) {
    const std::string glb_path = pocketscan::JStringToStdString(env, output_glb_path);
    const std::string obj_path = pocketscan::JStringToStdString(env, output_obj_path);

    auto* pipeline = pocketscan::FromHandle(handle);
    pocketscan::MeshExportSummary summary;
    if (pipeline == nullptr) {
        LOGE("nativeExtractAndExportMesh called with null handle (glb=\"%s\", obj=\"%s\")",
             glb_path.c_str(), obj_path.c_str());
        summary.success = false;
        summary.vertex_count = 0;
        summary.triangle_count = 0;
        summary.glb_path = glb_path;
        summary.obj_path = obj_path;
        summary.error_message = "Invalid native engine handle";
    } else {
        LOGI("nativeExtractAndExportMesh start: glb=\"%s\", obj=\"%s\"",
             glb_path.c_str(), obj_path.c_str());
        summary = pipeline->ExtractAndExportMesh(glb_path, obj_path, /*max_triangles=*/0);
        LOGI("nativeExtractAndExportMesh done: success=%d, verts=%d, tris=%d, watertight=%d, boundary=%d, err=\"%s\"",
             summary.success ? 1 : 0, summary.vertex_count, summary.triangle_count,
             summary.is_watertight ? 1 : 0, summary.boundary_edge_count,
             summary.error_message.c_str());
    }

    return pocketscan::ConstructMeshExportSummaryJvmObject(env, summary);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->Shutdown();
        delete pipeline;
    }
}

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeFlushQueues(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jint timeout_ms) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return JNI_FALSE;
    }
    return pipeline->FlushInFlightQueues(static_cast<int>(timeout_ms)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetScanProgress(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle) {
    auto* pipeline = pocketscan::FromHandle(handle);
    const pocketscan::ScanProgress progress =
        (pipeline != nullptr) ? pipeline->GetScanProgress() : pocketscan::ScanProgress{};
    return pocketscan::ConstructScanProgressJvmObject(env, progress);
}

JNIEXPORT jbyteArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestDepthHeatmapRgba(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jint width,
    jint height) {
    if (env == nullptr || width <= 0 || height <= 0) {
        return nullptr;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return nullptr;
    }

    std::vector<uint8_t> rgba;
    const float min_depth_m = pipeline->GetTsdfVolumeConfig().min_integration_depth_m;
    if (!pipeline->GetLatestDepthHeatmapRgba(
            static_cast<int>(width), static_cast<int>(height), rgba, min_depth_m) ||
        rgba.empty()) {
        return nullptr;
    }

    jbyteArray arr = env->NewByteArray(static_cast<jsize>(rgba.size()));
    if (arr == nullptr) {
        return nullptr;
    }
    env->SetByteArrayRegion(
        arr,
        0,
        static_cast<jsize>(rgba.size()),
        reinterpret_cast<const jbyte*>(rgba.data()));
    return arr;
}

JNIEXPORT jfloatArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestSparsePoints(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jint max_points) {
    if (env == nullptr || max_points <= 0) {
        return nullptr;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return nullptr;
    }

    const std::vector<Eigen::Vector4f> pts =
        pipeline->GetLatestSparsePoints(static_cast<size_t>(max_points));
    if (pts.empty()) {
        return nullptr;
    }

    std::vector<float> flat;
    flat.reserve(pts.size() * 4u);
    for (const auto& p : pts) {
        flat.push_back(p.x());
        flat.push_back(p.y());
        flat.push_back(p.z());
        flat.push_back(p.w());
    }

    jfloatArray arr = env->NewFloatArray(static_cast<jsize>(flat.size()));
    if (arr == nullptr) {
        return nullptr;
    }
    env->SetFloatArrayRegion(
        arr, 0, static_cast<jsize>(flat.size()), flat.data());
    return arr;
}

JNIEXPORT jfloatArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestSiftPoints(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jint max_points) {
    if (env == nullptr || max_points <= 0) {
        return nullptr;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return nullptr;
    }

    const std::vector<Eigen::Vector4f> pts =
        pipeline->GetLatestSiftPoints(static_cast<size_t>(max_points));
    if (pts.empty()) {
        return nullptr;
    }

    std::vector<float> flat;
    flat.reserve(pts.size() * 4u);
    for (const auto& p : pts) {
        flat.push_back(p.x());
        flat.push_back(p.y());
        flat.push_back(p.z());
        flat.push_back(p.w());
    }

    jfloatArray arr = env->NewFloatArray(static_cast<jsize>(flat.size()));
    if (arr == nullptr) {
        return nullptr;
    }
    env->SetFloatArrayRegion(
        arr, 0, static_cast<jsize>(flat.size()), flat.data());
    return arr;
}

JNIEXPORT jfloatArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetRoiWireframeVertices(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle) {
    if (env == nullptr) {
        return nullptr;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return nullptr;
    }

    std::vector<float> verts;
    pipeline->GetRoiWireframeVertices(verts);
    if (verts.empty()) {
        return nullptr;
    }

    jfloatArray arr = env->NewFloatArray(static_cast<jsize>(verts.size()));
    if (arr == nullptr) {
        return nullptr;
    }
    env->SetFloatArrayRegion(
        arr, 0, static_cast<jsize>(verts.size()), verts.data());
    return arr;
}

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetCameraTextureUvs(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jfloatArray out_uvs) {
    if (env == nullptr || out_uvs == nullptr) {
        return JNI_FALSE;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return JNI_FALSE;
    }
#ifdef __ANDROID__
    if (env->GetArrayLength(out_uvs) < 8) {
        return JNI_FALSE;
    }
#else
    if (env->functions && env->functions->GetArrayLength && env->GetArrayLength(out_uvs) < 8) {
        return JNI_FALSE;
    }
#endif
    float uvs[8];
    pipeline->GetCameraTextureUvs(uvs);
    env->SetFloatArrayRegion(out_uvs, 0, 8, uvs);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetCpuImageTextureUvs(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jfloatArray out_uvs) {
    if (env == nullptr || out_uvs == nullptr) {
        return JNI_FALSE;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return JNI_FALSE;
    }
#ifdef __ANDROID__
    if (env->GetArrayLength(out_uvs) < 8) {
        return JNI_FALSE;
    }
#else
    if (env->functions && env->functions->GetArrayLength && env->GetArrayLength(out_uvs) < 8) {
        return JNI_FALSE;
    }
#endif
    float uvs[8];
    pipeline->GetCpuImageTextureUvs(uvs);
    env->SetFloatArrayRegion(out_uvs, 0, 8, uvs);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetCameraViewProjectionMatrix(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jfloatArray out_matrix) {
    if (env == nullptr || out_matrix == nullptr) {
        return JNI_FALSE;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return JNI_FALSE;
    }
#ifdef __ANDROID__
    if (env->GetArrayLength(out_matrix) < 16) {
        return JNI_FALSE;
    }
#else
    if (env->functions && env->functions->GetArrayLength && env->GetArrayLength(out_matrix) < 16) {
        return JNI_FALSE;
    }
#endif
    float matrix[16];
    if (!pipeline->GetCameraViewProjectionMatrix(matrix)) {
        return JNI_FALSE;
    }
    env->SetFloatArrayRegion(out_matrix, 0, 16, matrix);
    return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetMeshPreviewEnabled(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jboolean enabled) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->SetMeshPreviewEnabled(enabled == JNI_TRUE);
    }
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetCaptureEnabled(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jboolean enabled) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->SetCaptureEnabled(enabled == JNI_TRUE);
    }
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeStopDepthInferenceForReconstruction(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->StopDepthInferenceForReconstruction();
    }
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiClippingEnabled(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jboolean enabled) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->SetRoiClippingEnabled(enabled == JNI_TRUE);
    }
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetMaxDepthMeters(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jfloat max_depth_meters) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline != nullptr) {
        pipeline->SetMaxDepthMeters(static_cast<float>(max_depth_meters));
    }
}

JNIEXPORT jlong JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetPreviewMeshVersion(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return 0;
    }
    return static_cast<jlong>(pipeline->GetPreviewMeshVersion());
}

JNIEXPORT jfloatArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetPreviewMeshVertices(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle) {
    if (env == nullptr) {
        return nullptr;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return nullptr;
    }
    pocketscan::PreviewMeshSnapshot snapshot;
    if (!pipeline->CopyPreviewMesh(snapshot) || snapshot.vertices.empty()) {
        return nullptr;
    }
    const jsize count = static_cast<jsize>(snapshot.vertices.size());
    jfloatArray arr = env->NewFloatArray(count);
    if (arr != nullptr) {
        env->SetFloatArrayRegion(arr, 0, count, snapshot.vertices.data());
    }
    return arr;
}

JNIEXPORT jintArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetPreviewMeshIndices(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle) {
    if (env == nullptr) {
        return nullptr;
    }
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return nullptr;
    }
    pocketscan::PreviewMeshSnapshot snapshot;
    if (!pipeline->CopyPreviewMesh(snapshot) || snapshot.indices.empty()) {
        return nullptr;
    }
    const jsize count = static_cast<jsize>(snapshot.indices.size());
    jintArray arr = env->NewIntArray(count);
    if (arr != nullptr) {
        static_assert(sizeof(jint) == sizeof(int32_t), "jint must be 32-bit");
        env->SetIntArrayRegion(
            arr, 0, count, reinterpret_cast<const jint*>(snapshot.indices.data()));
    }
    return arr;
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetBaConfig(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jboolean enabled,
    jboolean enable_global_ba,
    jboolean lock_depth_shift,
    jboolean use_covisibility_local_ba,
    jboolean allow_unverified_surface_pose_drift,
    jfloat max_scale_deviation,
    jfloat surface_weight_scale,
    jfloat vio_prior_scale,
    jint sliding_window_interval,
    jint sliding_window_size,
    jint global_iterations) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return;
    }
    pocketscan::BaConfig cfg = pipeline->GetBaConfig();
    cfg.enabled = (enabled == JNI_TRUE);
    cfg.enable_global_ba = (enable_global_ba == JNI_TRUE);
    cfg.lock_depth_shift = (lock_depth_shift == JNI_TRUE);
    cfg.use_covisibility_local_ba = (use_covisibility_local_ba == JNI_TRUE);
    cfg.allow_unverified_surface_pose_drift = (allow_unverified_surface_pose_drift == JNI_TRUE);
    cfg.max_scale_deviation = static_cast<float>(max_scale_deviation);
    cfg.surface_weight_scale = static_cast<float>(surface_weight_scale);
    cfg.vio_prior_scale = static_cast<float>(vio_prior_scale);
    cfg.sliding_window_interval = static_cast<int>(sliding_window_interval);
    cfg.sliding_window_size = static_cast<int>(sliding_window_size);
    cfg.global_iterations = static_cast<int>(global_iterations);
    pipeline->SetBaConfig(cfg);
    LOGI("nativeSetBaConfig: enabled=%d, global_ba=%d, lock_shift=%d, covis_lba=%d, surf_pose_drift=%d, max_scale_dev=%.2f, surf_w=%.2f, vio_w=%.2f, sw_int=%d, sw_size=%d, global_iters=%d",
         cfg.enabled ? 1 : 0, cfg.enable_global_ba ? 1 : 0, cfg.lock_depth_shift ? 1 : 0,
         cfg.use_covisibility_local_ba ? 1 : 0, cfg.allow_unverified_surface_pose_drift ? 1 : 0,
         cfg.max_scale_deviation, cfg.surface_weight_scale, cfg.vio_prior_scale,
         cfg.sliding_window_interval, cfg.sliding_window_size, cfg.global_iterations);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetExportMultiViewRefinementConfig(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jboolean enabled,
    jint max_neighbors,
    jfloat min_baseline_m,
    jfloat max_neighbor_dist_m,
    jfloat min_view_cos,
    jfloat fsv_rel_tol,
    jfloat consist_rel_tol,
    jfloat reproj_px_tol_256,
    jint min_fsv_reject_views,
    jint min_unsupported_obs_views,
    jboolean enable_consensus_fusion,
    jfloat max_fusion_shift_rel) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return;
    }
    pocketscan::ExportMultiViewRefinementConfig cfg;
    cfg.enabled = (enabled == JNI_TRUE);
    cfg.max_neighbors = std::clamp(static_cast<int>(max_neighbors), 1, 16);
    cfg.min_baseline_m = std::clamp(static_cast<float>(min_baseline_m), 0.0f, 1.0f);
    cfg.max_neighbor_dist_m = std::clamp(static_cast<float>(max_neighbor_dist_m), 0.5f, 10.0f);
    cfg.min_view_cos = std::clamp(static_cast<float>(min_view_cos), -1.0f, 0.99f);
    cfg.fsv_rel_tol = std::clamp(static_cast<float>(fsv_rel_tol), 0.01f, 0.50f);
    cfg.consist_rel_tol = std::clamp(static_cast<float>(consist_rel_tol), 0.01f, 0.50f);
    cfg.reproj_px_tol_256 = std::clamp(static_cast<float>(reproj_px_tol_256), 0.5f, 15.0f);
    cfg.min_fsv_reject_views = std::clamp(static_cast<int>(min_fsv_reject_views), 1, 8);
    cfg.min_unsupported_obs_views = std::clamp(static_cast<int>(min_unsupported_obs_views), 1, 12);
    cfg.enable_consensus_fusion = (enable_consensus_fusion == JNI_TRUE);
    cfg.max_fusion_shift_rel = std::clamp(static_cast<float>(max_fusion_shift_rel), 0.0f, 0.30f);
    pipeline->SetExportMultiViewRefinementConfig(cfg);
    LOGI("nativeSetExportMultiViewRefinementConfig: enabled=%d, max_nb=%d, base=%.2fm, dist=%.2fm, cos=%.2f, fsv=%.3f, consist=%.3f, reproj=%.1fpx, fsv_rej=%d, unsup_rej=%d, fuse=%d, max_shift=%.3f",
         cfg.enabled ? 1 : 0, cfg.max_neighbors, cfg.min_baseline_m, cfg.max_neighbor_dist_m,
         cfg.min_view_cos, cfg.fsv_rel_tol, cfg.consist_rel_tol, cfg.reproj_px_tol_256,
         cfg.min_fsv_reject_views, cfg.min_unsupported_obs_views,
         cfg.enable_consensus_fusion ? 1 : 0, cfg.max_fusion_shift_rel);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetSequentialIcpConfig(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jboolean enabled,
    jboolean use_plane_to_plane_gicp,
    jboolean enable_relative_depth_scale,
    jboolean enable_sift_ransac,
    jboolean enable_loop_sift_ransac,
    jboolean use_ac_ransac,
    jfloat sift_reproj_weight,
    jfloat max_correspondence_dist_m,
    jfloat max_rmse_m,
    jfloat max_same_gate_rmse_ratio,
    jint min_inliers,
    jint min_well_constrained_dofs,
    jfloat max_delta_translation_m,
    jfloat max_delta_rotation_deg,
    jfloat edge_weight) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return;
    }
    pocketscan::SequentialIcpConfig cfg = pipeline->GetSequentialIcpConfig();
    cfg.enabled = (enabled == JNI_TRUE);
    cfg.use_plane_to_plane_gicp = (use_plane_to_plane_gicp == JNI_TRUE);
    cfg.enable_relative_depth_scale = (enable_relative_depth_scale == JNI_TRUE);
    cfg.enable_sift_ransac = (enable_sift_ransac == JNI_TRUE);
    cfg.enable_loop_sift_ransac = (enable_loop_sift_ransac == JNI_TRUE);
    cfg.use_ac_ransac = (use_ac_ransac == JNI_TRUE);
    cfg.sift_reproj_weight = static_cast<float>(sift_reproj_weight);
    cfg.max_correspondence_dist_m = static_cast<float>(max_correspondence_dist_m);
    cfg.max_rmse_m = static_cast<float>(max_rmse_m);
    cfg.max_same_gate_rmse_ratio = static_cast<float>(max_same_gate_rmse_ratio);
    cfg.min_inliers = static_cast<int>(min_inliers);
    cfg.min_well_constrained_dofs = static_cast<int>(min_well_constrained_dofs);
    cfg.max_delta_translation_m = static_cast<float>(max_delta_translation_m);
    cfg.max_delta_rotation_deg = static_cast<float>(max_delta_rotation_deg);
    cfg.edge_weight = static_cast<float>(edge_weight);
    pipeline->SetSequentialIcpConfig(cfg);
    LOGI("nativeSetSequentialIcpConfig: enabled=%d, gicp=%d, rel_scale=%d, sift_ransac=%d, loop_ransac=%d, ac_ransac=%d, sift_w=%.1f, dist=%.3fm, max_rmse=%.4fm, ratio=%.2f, inliers=%d, dofs=%d, max_t=%.3fm, max_r=%.1fdeg, w=%.2f",
         cfg.enabled ? 1 : 0, cfg.use_plane_to_plane_gicp ? 1 : 0,
         cfg.enable_relative_depth_scale ? 1 : 0, cfg.enable_sift_ransac ? 1 : 0,
         cfg.enable_loop_sift_ransac ? 1 : 0, cfg.use_ac_ransac ? 1 : 0,
         cfg.sift_reproj_weight,
         cfg.max_correspondence_dist_m, cfg.max_rmse_m,
         cfg.max_same_gate_rmse_ratio, cfg.min_inliers, cfg.min_well_constrained_dofs,
         cfg.max_delta_translation_m, cfg.max_delta_rotation_deg, cfg.edge_weight);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetDepthRefinementMode(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jint mode_ordinal) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return;
    }
    const int clamped = std::clamp(static_cast<int>(mode_ordinal), 0, 2);
    pipeline->SetDepthRefinementMode(static_cast<pocketscan::DepthRefinementMode>(clamped));
    LOGI("nativeSetDepthRefinementMode: mode=%d", clamped);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetMeshSmoothingMode(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jint mode_ordinal) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return;
    }
    const int clamped = std::clamp(static_cast<int>(mode_ordinal), 0, 2);
    pipeline->SetMeshSmoothingMode(static_cast<pocketscan::MeshSmoothingMode>(clamped));
    LOGI("nativeSetMeshSmoothingMode: mode=%d", clamped);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetExportOptions(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jint export_mode,
    jfloat plane_cut_ratio,
    jint max_hole_edges,
    jboolean force_watertight,
    jint poisson_depth,
    jboolean poisson_flat_base_cut,
    jint extraction_method,
    jboolean auto_remove_tabletop,
    jfloat shell_thickness_mm,
    jfloat shell_closing_radius_mm,
    jfloat cutaway_padding_mm,
    jboolean cutaway_seal_pinholes) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return;
    }
    pocketscan::MeshExportOptions opts = pipeline->GetExportOptions();
    opts.mode = static_cast<pocketscan::MeshExportMode>(std::clamp(static_cast<int>(export_mode), 0, 3));
    opts.plane_cut_height_ratio = std::clamp(static_cast<float>(plane_cut_ratio), 0.0f, 0.80f);
    opts.max_hole_boundary_edges = std::clamp(static_cast<int>(max_hole_edges), 3, 100000);
    opts.force_watertight = (force_watertight == JNI_TRUE);
    opts.poisson_depth = std::clamp(static_cast<int>(poisson_depth), 5, 11);
    opts.poisson_flat_base_cut = (poisson_flat_base_cut == JNI_TRUE);
    opts.auto_remove_tabletop = (auto_remove_tabletop == JNI_TRUE);
    opts.shell_thickness_mm = std::clamp(static_cast<float>(shell_thickness_mm), 4.0f, 30.0f);
    opts.shell_closing_radius_mm = std::clamp(static_cast<float>(shell_closing_radius_mm), 0.0f, 20.0f);
    opts.cutaway_padding_mm = std::clamp(static_cast<float>(cutaway_padding_mm), 0.0f, 80.0f);
    opts.cutaway_seal_pinholes = (cutaway_seal_pinholes == JNI_TRUE);
    pipeline->SetExportOptions(opts);
    const int clamped_extractor = std::clamp(static_cast<int>(extraction_method), 0, 1);
    pipeline->SetMeshExtractionMethod(
        static_cast<open3d::pipelines::integration::MeshExtractionMethod>(clamped_extractor));
    LOGI("nativeSetExportOptions: mode=%d, cut_ratio=%.3f, max_hole=%d, force_wt=%d, poisson_depth=%d, flat_base=%d, extractor=%d, auto_table=%d, shell_t=%.1f, shell_c=%.1f, cut_pad=%.1f, cut_seal=%d",
         static_cast<int>(opts.mode), opts.plane_cut_height_ratio, opts.max_hole_boundary_edges,
         opts.force_watertight ? 1 : 0, opts.poisson_depth, opts.poisson_flat_base_cut ? 1 : 0,
         clamped_extractor, opts.auto_remove_tabletop ? 1 : 0,
         opts.shell_thickness_mm, opts.shell_closing_radius_mm,
         opts.cutaway_padding_mm, opts.cutaway_seal_pinholes ? 1 : 0);
}

static void ApplyClampedPostProcessSettings(
    pocketscan::TsdfPostProcessConfig& cfg,
    jint max_mesh_triangles,
    jboolean enable_area_scaled_triangle_budget,
    jfloat area_scale_min_m2,
    jfloat area_scale_max_m2,
    jint max_area_scaled_triangles,
    jint min_cluster_removal_triangles,
    jint max_cluster_removal_triangles,
    jint cluster_removal_max_tri_divisor) {
    const int clamped_base_tris = std::clamp(static_cast<int>(max_mesh_triangles), 10000, 1000000);
    const double clamped_area_min = std::clamp(static_cast<double>(area_scale_min_m2), 0.5, 100.0);
    const double clamped_area_max = std::clamp(static_cast<double>(area_scale_max_m2), clamped_area_min, 200.0);
    const int clamped_area_tris = std::clamp(static_cast<int>(max_area_scaled_triangles), clamped_base_tris, 1000000);
    const int clamped_min_cluster = std::clamp(static_cast<int>(min_cluster_removal_triangles), 0, 10000);
    const int clamped_max_cluster = std::clamp(static_cast<int>(max_cluster_removal_triangles), clamped_min_cluster, 50000);
    const int clamped_divisor = std::clamp(static_cast<int>(cluster_removal_max_tri_divisor), 1, 200);

    cfg.max_mesh_triangles = static_cast<size_t>(clamped_base_tris);
    cfg.enable_area_scaled_triangle_budget = (enable_area_scaled_triangle_budget == JNI_TRUE);
    cfg.area_scale_min_m2 = clamped_area_min;
    cfg.area_scale_max_m2 = clamped_area_max;
    cfg.max_area_scaled_triangles = static_cast<size_t>(clamped_area_tris);
    cfg.min_cluster_removal_triangles = static_cast<size_t>(clamped_min_cluster);
    cfg.max_cluster_removal_triangles = static_cast<size_t>(clamped_max_cluster);
    cfg.cluster_removal_max_tri_divisor = static_cast<size_t>(clamped_divisor);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetTsdfVolumeConfig(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jfloat min_integration_depth_m,
    jboolean multi_view_consistency_enabled,
    jint consistency_window_size,
    jint max_spatial_ref_bank_size,
    jfloat max_rel_depth_diff,
    jfloat consistency_far_depth_start_m,
    jfloat consistency_far_depth_slope_per_m,
    jfloat consistency_far_depth_max_boost,
    jint extract_weight_low_kf_threshold,
    jint extract_weight_mid_kf_threshold,
    jfloat extract_weight_low_kf,
    jfloat extract_weight_mid_kf,
    jfloat extract_weight_high_kf,
    jfloat extract_weight_large_scene) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return;
    }
    pocketscan::TsdfVolumeConfig cfg;
    cfg.min_integration_depth_m = std::clamp(static_cast<float>(min_integration_depth_m), 0.05f, 1.00f);
    cfg.multi_view_consistency_enabled = (multi_view_consistency_enabled == JNI_TRUE);
    cfg.consistency_window_size = static_cast<size_t>(std::clamp(static_cast<int>(consistency_window_size), 0, 8));
    cfg.max_spatial_ref_bank_size = static_cast<size_t>(std::clamp(static_cast<int>(max_spatial_ref_bank_size), 0, 64));
    cfg.max_rel_depth_diff = std::clamp(static_cast<float>(max_rel_depth_diff), 0.01f, 0.30f);
    cfg.consistency_far_depth_start_m = std::clamp(static_cast<float>(consistency_far_depth_start_m), 0.5f, 5.0f);
    cfg.consistency_far_depth_slope_per_m = std::clamp(static_cast<float>(consistency_far_depth_slope_per_m), 0.0f, 0.15f);
    cfg.consistency_far_depth_max_boost = std::clamp(static_cast<float>(consistency_far_depth_max_boost), 0.0f, 0.20f);
    cfg.extract_weight_low_kf_threshold = std::clamp(static_cast<int>(extract_weight_low_kf_threshold), 1, 100);
    cfg.extract_weight_mid_kf_threshold = std::clamp(
        static_cast<int>(extract_weight_mid_kf_threshold), cfg.extract_weight_low_kf_threshold, 200);
    cfg.extract_weight_low_kf = std::clamp(static_cast<float>(extract_weight_low_kf), 0.05f, 2.0f);
    cfg.extract_weight_mid_kf = std::clamp(static_cast<float>(extract_weight_mid_kf), 0.05f, 2.0f);
    cfg.extract_weight_high_kf = std::clamp(static_cast<float>(extract_weight_high_kf), 0.05f, 2.0f);
    cfg.extract_weight_large_scene = std::clamp(static_cast<float>(extract_weight_large_scene), 0.05f, 2.0f);
    pipeline->SetTsdfVolumeConfig(cfg);
    LOGI("nativeSetTsdfVolumeConfig: min_d=%.2fm, mv=%d, win=%zu, bank=%zu, max_rel=%.3f, far=[%.2f,%.3f,%.3f], thr=[%d,%d], w=[%.2f,%.2f,%.2f,%.2f]",
         cfg.min_integration_depth_m, cfg.multi_view_consistency_enabled ? 1 : 0,
         cfg.consistency_window_size, cfg.max_spatial_ref_bank_size, cfg.max_rel_depth_diff,
         cfg.consistency_far_depth_start_m, cfg.consistency_far_depth_slope_per_m, cfg.consistency_far_depth_max_boost,
         cfg.extract_weight_low_kf_threshold, cfg.extract_weight_mid_kf_threshold,
         cfg.extract_weight_low_kf, cfg.extract_weight_mid_kf, cfg.extract_weight_high_kf, cfg.extract_weight_large_scene);
}

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetPostProcessSettings(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle,
    jint max_mesh_triangles,
    jboolean enable_area_scaled_triangle_budget,
    jfloat area_scale_min_m2,
    jfloat area_scale_max_m2,
    jint max_area_scaled_triangles,
    jint min_cluster_removal_triangles,
    jint max_cluster_removal_triangles,
    jint cluster_removal_max_tri_divisor) {
    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        return;
    }
    pocketscan::TsdfPostProcessConfig cfg = pipeline->GetPostProcessConfig();
    ApplyClampedPostProcessSettings(
        cfg,
        max_mesh_triangles,
        enable_area_scaled_triangle_budget,
        area_scale_min_m2,
        area_scale_max_m2,
        max_area_scaled_triangles,
        min_cluster_removal_triangles,
        max_cluster_removal_triangles,
        cluster_removal_max_tri_divisor);
    pipeline->SetPostProcessConfig(cfg);
    LOGI("nativeSetPostProcessSettings: max_tris=%zu, area_scale=%d [%.1f..%.1fm2 -> %zu], cluster=[%zu..%zu, div=%zu]",
         cfg.max_mesh_triangles, cfg.enable_area_scaled_triangle_budget ? 1 : 0,
         cfg.area_scale_min_m2, cfg.area_scale_max_m2, cfg.max_area_scaled_triangles,
         cfg.min_cluster_removal_triangles, cfg.max_cluster_removal_triangles, cfg.cluster_removal_max_tri_divisor);
}

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMeshWithCache(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jstring output_glb_path,
    jstring output_obj_path,
    jstring raw_mesh_cache_path) {
    const std::string glb_path = pocketscan::JStringToStdString(env, output_glb_path);
    const std::string obj_path = pocketscan::JStringToStdString(env, output_obj_path);
    const std::string raw_path = pocketscan::JStringToStdString(env, raw_mesh_cache_path);

    auto* pipeline = pocketscan::FromHandle(handle);
    if (pipeline == nullptr) {
        LOGE("nativeExtractAndExportMeshWithCache called with null handle (glb=\"%s\", raw=\"%s\")",
             glb_path.c_str(), raw_path.c_str());
        pocketscan::MeshExportSummary err;
        err.success = false;
        err.glb_path = glb_path;
        err.obj_path = obj_path;
        err.error_message = "Invalid native pipeline handle";
        return pocketscan::ConstructMeshExportSummaryJvmObject(env, err);
    }

    LOGI("nativeExtractAndExportMeshWithCache start: glb=\"%s\", obj=\"%s\", raw=\"%s\"",
         glb_path.c_str(), obj_path.c_str(), raw_path.c_str());
    const pocketscan::MeshExportSummary summary = pipeline->ExtractAndExportMesh(
        glb_path,
        obj_path,
        /*max_triangles=*/0,
        raw_path);
    LOGI("nativeExtractAndExportMeshWithCache done: success=%d, verts=%d, tris=%d, watertight=%d, boundary=%d, err=\"%s\"",
         summary.success ? 1 : 0, summary.vertex_count, summary.triangle_count,
         summary.is_watertight ? 1 : 0, summary.boundary_edge_count,
         summary.error_message.c_str());
    return pocketscan::ConstructMeshExportSummaryJvmObject(env, summary);
}

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeReprocessMesh(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring raw_mesh_path,
    jstring output_glb_path,
    jstring output_obj_path,
    jint smoothing_mode,
    jint export_mode,
    jfloat plane_cut_ratio,
    jint max_hole_edges,
    jboolean force_watertight,
    jint poisson_depth,
    jboolean poisson_flat_base_cut,
    jboolean auto_remove_tabletop,
    jfloat shell_thickness_mm,
    jfloat shell_closing_radius_mm,
    jfloat cutaway_padding_mm,
    jboolean cutaway_seal_pinholes,
    jint max_mesh_triangles,
    jboolean enable_area_scaled_triangle_budget,
    jfloat area_scale_min_m2,
    jfloat area_scale_max_m2,
    jint max_area_scaled_triangles,
    jint min_cluster_removal_triangles,
    jint max_cluster_removal_triangles,
    jint cluster_removal_max_tri_divisor) {
    const std::string raw_path = pocketscan::JStringToStdString(env, raw_mesh_path);
    const std::string glb_path = pocketscan::JStringToStdString(env, output_glb_path);
    const std::string obj_path = pocketscan::JStringToStdString(env, output_obj_path);

    pocketscan::TsdfPostProcessConfig cfg;
    cfg.smoothing_mode = static_cast<pocketscan::MeshSmoothingMode>(
        std::clamp(static_cast<int>(smoothing_mode), 0, 2));
    cfg.export_options.mode = static_cast<pocketscan::MeshExportMode>(
        std::clamp(static_cast<int>(export_mode), 0, 3));
    cfg.export_options.plane_cut_height_ratio = std::clamp(static_cast<float>(plane_cut_ratio), 0.0f, 0.80f);
    cfg.export_options.max_hole_boundary_edges = std::clamp(static_cast<int>(max_hole_edges), 3, 100000);
    cfg.export_options.force_watertight = (force_watertight == JNI_TRUE);
    cfg.export_options.poisson_depth = std::clamp(static_cast<int>(poisson_depth), 5, 11);
    cfg.export_options.poisson_flat_base_cut = (poisson_flat_base_cut == JNI_TRUE);
    cfg.export_options.auto_remove_tabletop = (auto_remove_tabletop == JNI_TRUE);
    cfg.export_options.shell_thickness_mm = std::clamp(static_cast<float>(shell_thickness_mm), 4.0f, 30.0f);
    cfg.export_options.shell_closing_radius_mm = std::clamp(static_cast<float>(shell_closing_radius_mm), 0.0f, 20.0f);
    cfg.export_options.cutaway_padding_mm = std::clamp(static_cast<float>(cutaway_padding_mm), 0.0f, 80.0f);
    cfg.export_options.cutaway_seal_pinholes = (cutaway_seal_pinholes == JNI_TRUE);
    ApplyClampedPostProcessSettings(
        cfg,
        max_mesh_triangles,
        enable_area_scaled_triangle_budget,
        area_scale_min_m2,
        area_scale_max_m2,
        max_area_scaled_triangles,
        min_cluster_removal_triangles,
        max_cluster_removal_triangles,
        cluster_removal_max_tri_divisor);

    LOGI("nativeReprocessMesh start: raw=\"%s\", glb=\"%s\", obj=\"%s\", mode=%d, smooth=%d, cut=%.3f, hole=%d, wt=%d, p_depth=%d, flat_base=%d, auto_table=%d, shell_t=%.1f, shell_c=%.1f, cut_pad=%.1f, cut_seal=%d, max_tris=%zu, area_scale=%d [%.1f..%.1fm2 -> %zu], cluster=[%zu..%zu, div=%zu]",
         raw_path.c_str(), glb_path.c_str(), obj_path.c_str(),
         static_cast<int>(cfg.export_options.mode), static_cast<int>(cfg.smoothing_mode),
         cfg.export_options.plane_cut_height_ratio, cfg.export_options.max_hole_boundary_edges,
         cfg.export_options.force_watertight ? 1 : 0, cfg.export_options.poisson_depth,
         cfg.export_options.poisson_flat_base_cut ? 1 : 0, cfg.export_options.auto_remove_tabletop ? 1 : 0,
         cfg.export_options.shell_thickness_mm, cfg.export_options.shell_closing_radius_mm,
         cfg.export_options.cutaway_padding_mm, cfg.export_options.cutaway_seal_pinholes ? 1 : 0,
         cfg.max_mesh_triangles, cfg.enable_area_scaled_triangle_budget ? 1 : 0,
         cfg.area_scale_min_m2, cfg.area_scale_max_m2, cfg.max_area_scaled_triangles,
         cfg.min_cluster_removal_triangles, cfg.max_cluster_removal_triangles, cfg.cluster_removal_max_tri_divisor);

    const pocketscan::MeshExportResult res = pocketscan::TsdfVolumeManager::ReprocessRawMeshAndExport(
        raw_path, glb_path, obj_path, cfg);

    LOGI("nativeReprocessMesh done: success=%d, verts=%d, tris=%d, watertight=%d, boundary=%d, err=\"%s\"",
         res.success ? 1 : 0, res.vertex_count, res.triangle_count,
         res.is_watertight ? 1 : 0, res.boundary_edge_count, res.error_message.c_str());

    pocketscan::MeshExportSummary summary;
    summary.success = res.success;
    summary.vertex_count = res.vertex_count;
    summary.triangle_count = res.triangle_count;
    summary.glb_path = glb_path;
    summary.obj_path = obj_path;
    summary.error_message = res.error_message;
    summary.is_watertight = res.is_watertight;
    summary.boundary_edge_count = res.boundary_edge_count;
    return pocketscan::ConstructMeshExportSummaryJvmObject(env, summary);
}

JNIEXPORT jstring JNICALL
Java_app_kiddos_pocketscan_MainActivity_stringFromJNI(
    JNIEnv* env,
    jobject /*thiz*/) {
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
    open3d::pipelines::integration::ScalableTSDFVolume volume(
        0.0025, 0.010, open3d::pipelines::integration::TSDFVolumeColorType::RGB8);

    std::ostringstream oss;
    oss << "PocketScan Native Ready\n"
        << "• Eigen " << EIGEN_WORLD_VERSION << "." << EIGEN_MAJOR_VERSION << "." << EIGEN_MINOR_VERSION
        << " (det=" << static_cast<int>(pose.determinant()) << ")\n"
#ifdef __ANDROID__
        << "• LiteRT v2.5.0 (CompiledModel)\n"
#else
        << "• LiteRT v" << TfLiteVersion() << "\n"
#endif
        << "• Open3D ScalableTSDFVolume initialized\n"
        << "• ARCore C SDK linked\n"
        << "• ReconstructionPipeline & JNI Bridge active";
    const std::string msg = oss.str();
    return env ? env->NewStringUTF(msg.c_str()) : nullptr;
}

}  // extern "C"

#pragma once

#include <cstdarg>
#include <cstdint>

#ifdef __ANDROID__
#include <jni.h>
#else

// ============================================================================
// Portable VM-Neutral JNI Type Definitions for Host (Non-Android) Unit Testing
// Matches the standard JNI C++ specification in <jni.h> so `jni_bridge.cpp`
// compiles identically on Android NDK and host C++20 GoogleTest targets.
// ============================================================================

using jboolean = uint8_t;
using jbyte = int8_t;
using jchar = uint16_t;
using jshort = int16_t;
using jint = int32_t;
using jlong = int64_t;
using jfloat = float;
using jdouble = double;
using jsize = jint;

class _jobject {};
class _jclass : public _jobject {};
class _jstring : public _jobject {};
class _jthrowable : public _jobject {};
class _jarray : public _jobject {};
class _jbyteArray : public _jarray {};
class _jintArray : public _jarray {};
class _jfloatArray : public _jarray {};

using jobject = _jobject*;
using jclass = _jclass*;
using jstring = _jstring*;
using jthrowable = _jthrowable*;
using jarray = _jarray*;
using jbyteArray = _jbyteArray*;
using jintArray = _jintArray*;
using jfloatArray = _jfloatArray*;

struct _jfieldID;
using jfieldID = _jfieldID*;

struct _jmethodID;
using jmethodID = _jmethodID*;

union jvalue {
    jboolean z;
    jbyte b;
    jchar c;
    jshort s;
    jint i;
    jlong j;
    jfloat f;
    jdouble d;
    jobject l;
};

struct _JNIEnv;
struct _JavaVM;
using JNIEnv = _JNIEnv;
using JavaVM = _JavaVM;

struct JNINativeInterface {
    jclass (*FindClass)(JNIEnv*, const char*);
    jboolean (*ExceptionCheck)(JNIEnv*);
    void (*ExceptionClear)(JNIEnv*);
    jobject (*NewGlobalRef)(JNIEnv*, jobject);
    void (*DeleteGlobalRef)(JNIEnv*, jobject);
    void (*DeleteLocalRef)(JNIEnv*, jobject);
    jmethodID (*GetMethodID)(JNIEnv*, jclass, const char*, const char*);
    jobject (*NewObjectV)(JNIEnv*, jclass, jmethodID, va_list);
    jstring (*NewStringUTF)(JNIEnv*, const char*);
    const char* (*GetStringUTFChars)(JNIEnv*, jstring, jboolean*);
    void (*ReleaseStringUTFChars)(JNIEnv*, jstring, const char*);
    jbyteArray (*NewByteArray)(JNIEnv*, jsize);
    void (*SetByteArrayRegion)(JNIEnv*, jbyteArray, jsize, jsize, const jbyte*);
    jintArray (*NewIntArray)(JNIEnv*, jsize);
    void (*SetIntArrayRegion)(JNIEnv*, jintArray, jsize, jsize, const jint*);
    jfloatArray (*NewFloatArray)(JNIEnv*, jsize);
    void (*SetFloatArrayRegion)(JNIEnv*, jfloatArray, jsize, jsize, const jfloat*);
    jsize (*GetArrayLength)(JNIEnv*, jarray);
};

struct _JNIEnv {
    const JNINativeInterface* functions = nullptr;

    jsize GetArrayLength(jarray array) {
        return functions && functions->GetArrayLength ? functions->GetArrayLength(this, array) : 0;
    }

    jclass FindClass(const char* name) {
        return functions && functions->FindClass ? functions->FindClass(this, name) : nullptr;
    }
    jboolean ExceptionCheck() {
        return functions && functions->ExceptionCheck ? functions->ExceptionCheck(this) : 0;
    }
    void ExceptionClear() {
        if (functions && functions->ExceptionClear) {
            functions->ExceptionClear(this);
        }
    }
    jobject NewGlobalRef(jobject obj) {
        return functions && functions->NewGlobalRef ? functions->NewGlobalRef(this, obj) : obj;
    }
    void DeleteGlobalRef(jobject global_ref) {
        if (functions && functions->DeleteGlobalRef) {
            functions->DeleteGlobalRef(this, global_ref);
        }
    }
    void DeleteLocalRef(jobject local_ref) {
        if (functions && functions->DeleteLocalRef) {
            functions->DeleteLocalRef(this, local_ref);
        }
    }
    jmethodID GetMethodID(jclass clazz, const char* name, const char* sig) {
        return functions && functions->GetMethodID
                   ? functions->GetMethodID(this, clazz, name, sig)
                   : nullptr;
    }
    jobject NewObject(jclass clazz, jmethodID method_id, ...) {
        if (!functions || !functions->NewObjectV) {
            return nullptr;
        }
        va_list args;
        va_start(args, method_id);
        jobject result = functions->NewObjectV(this, clazz, method_id, args);
        va_end(args);
        return result;
    }
    jstring NewStringUTF(const char* bytes) {
        return functions && functions->NewStringUTF ? functions->NewStringUTF(this, bytes) : nullptr;
    }
    const char* GetStringUTFChars(jstring str, jboolean* is_copy) {
        return functions && functions->GetStringUTFChars
                   ? functions->GetStringUTFChars(this, str, is_copy)
                   : nullptr;
    }
    void ReleaseStringUTFChars(jstring str, const char* utf) {
        if (functions && functions->ReleaseStringUTFChars) {
            functions->ReleaseStringUTFChars(this, str, utf);
        }
    }
    jbyteArray NewByteArray(jsize len) {
        return functions && functions->NewByteArray ? functions->NewByteArray(this, len) : nullptr;
    }
    void SetByteArrayRegion(jbyteArray array, jsize start, jsize len, const jbyte* buf) {
        if (functions && functions->SetByteArrayRegion) {
            functions->SetByteArrayRegion(this, array, start, len, buf);
        }
    }
    jfloatArray NewFloatArray(jsize len) {
        return functions && functions->NewFloatArray ? functions->NewFloatArray(this, len) : nullptr;
    }
    void SetFloatArrayRegion(jfloatArray array, jsize start, jsize len, const jfloat* buf) {
        if (functions && functions->SetFloatArrayRegion) {
            functions->SetFloatArrayRegion(this, array, start, len, buf);
        }
    }
    jintArray NewIntArray(jsize len) {
        return functions && functions->NewIntArray ? functions->NewIntArray(this, len) : nullptr;
    }
    void SetIntArrayRegion(jintArray array, jsize start, jsize len, const jint* buf) {
        if (functions && functions->SetIntArrayRegion) {
            functions->SetIntArrayRegion(this, array, start, len, buf);
        }
    }
};

struct JNIInvokeInterface {
    jint (*GetEnv)(JavaVM*, void**, jint);
};

struct _JavaVM {
    const JNIInvokeInterface* functions = nullptr;

    jint GetEnv(void** env, jint version) {
        return functions && functions->GetEnv ? functions->GetEnv(this, env, version) : -1;
    }
};

#define JNIEXPORT __attribute__((visibility("default")))
#define JNICALL

#define JNI_FALSE 0
#define JNI_TRUE 1
#define JNI_OK 0
#define JNI_ERR (-1)
#define JNI_VERSION_1_6 0x00010006

#endif  // __ANDROID__

namespace pocketscan {

/**
 * Initializes and caches global `jclass` references and constructor `jmethodID`s
 * for `app.kiddos.pocketscan.engine.ScanProgress` and
 * `app.kiddos.pocketscan.engine.MeshExportSummary`.
 */
bool EnsureJniCacheInitialized(JNIEnv* env);

/**
 * Releases cached global `jclass` references and resets constructor `jmethodID`s.
 */
void ClearJniCache(JNIEnv* env);

bool IsJniCacheInitialized() noexcept;
jclass GetCachedScanProgressClass() noexcept;
jmethodID GetCachedScanProgressCtor() noexcept;
jclass GetCachedMeshExportSummaryClass() noexcept;
jmethodID GetCachedMeshExportSummaryCtor() noexcept;

}  // namespace pocketscan

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* reserved);
JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void* reserved);

JNIEXPORT jlong JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeCreateEngine(
    JNIEnv* env,
    jobject thiz,
    jobject asset_manager,
    jstring cache_dir,
    jstring model_asset_path,
    jfloat voxel_size_meters,
    jfloat sdf_trunc_meters);

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeReconfigure(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jobject asset_manager,
    jstring cache_dir,
    jstring model_asset_path,
    jfloat voxel_size_meters,
    jfloat sdf_trunc_meters);

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnResume(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jobject app_context,
    jobject activity);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnPause(
    JNIEnv* env,
    jobject thiz,
    jlong handle);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnSurfaceChanged(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jint display_rotation,
    jint width,
    jint height);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiBoundingBox(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jfloat min_x,
    jfloat min_y,
    jfloat min_z,
    jfloat max_x,
    jfloat max_y,
    jfloat max_z);

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeOnDrawFrame(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jint camera_texture_id);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeResetVolume(
    JNIEnv* env,
    jobject thiz,
    jlong handle);

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMesh(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jstring output_glb_path,
    jstring output_obj_path);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeDestroyEngine(
    JNIEnv* env,
    jobject thiz,
    jlong handle);

JNIEXPORT jbyteArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestDepthHeatmapRgba(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jint width,
    jint height);

JNIEXPORT jfloatArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestSparsePoints(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jint max_points);

JNIEXPORT jfloatArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetLatestSiftPoints(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jint max_points);

JNIEXPORT jfloatArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetRoiWireframeVertices(
    JNIEnv* env,
    jobject thiz,
    jlong handle);

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetCameraTextureUvs(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jfloatArray out_uvs);

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetCpuImageTextureUvs(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jfloatArray out_uvs);

JNIEXPORT jboolean JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetCameraViewProjectionMatrix(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jfloatArray out_matrix);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetMeshPreviewEnabled(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jboolean enabled);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetCaptureEnabled(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jboolean enabled);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeStopDepthInferenceForReconstruction(
    JNIEnv* env,
    jobject thiz,
    jlong handle);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetRoiClippingEnabled(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jboolean enabled);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetMaxDepthMeters(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jfloat max_depth_meters);

JNIEXPORT jlong JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetPreviewMeshVersion(
    JNIEnv* env,
    jobject thiz,
    jlong handle);

JNIEXPORT jfloatArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetPreviewMeshVertices(
    JNIEnv* env,
    jobject thiz,
    jlong handle);

JNIEXPORT jintArray JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeGetPreviewMeshIndices(
    JNIEnv* env,
    jobject thiz,
    jlong handle);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetBaConfig(
    JNIEnv* env,
    jobject thiz,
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
    jint global_iterations);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetExportMultiViewRefinementConfig(
    JNIEnv* env,
    jobject thiz,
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
    jfloat max_fusion_shift_rel);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetSequentialIcpConfig(
    JNIEnv* env,
    jobject thiz,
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
    jfloat edge_weight);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetDepthRefinementMode(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jint mode_ordinal);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetMeshSmoothingMode(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jint mode_ordinal);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetExportOptions(
    JNIEnv* env,
    jobject thiz,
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
    jboolean cutaway_seal_pinholes);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetTsdfVolumeConfig(
    JNIEnv* env,
    jobject thiz,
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
    jfloat extract_weight_large_scene);

JNIEXPORT void JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeSetPostProcessSettings(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jint max_mesh_triangles,
    jboolean enable_area_scaled_triangle_budget,
    jfloat area_scale_min_m2,
    jfloat area_scale_max_m2,
    jint max_area_scaled_triangles,
    jint min_cluster_removal_triangles,
    jint max_cluster_removal_triangles,
    jint cluster_removal_max_tri_divisor);

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeExtractAndExportMeshWithCache(
    JNIEnv* env,
    jobject thiz,
    jlong handle,
    jstring output_glb_path,
    jstring output_obj_path,
    jstring raw_mesh_cache_path);

JNIEXPORT jobject JNICALL
Java_app_kiddos_pocketscan_engine_NativeReconstructionEngine_nativeReprocessMesh(
    JNIEnv* env,
    jobject thiz,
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
    jint cluster_removal_max_tri_divisor);

JNIEXPORT jstring JNICALL
Java_app_kiddos_pocketscan_MainActivity_stringFromJNI(
    JNIEnv* env,
    jobject thiz);

}  // extern "C"

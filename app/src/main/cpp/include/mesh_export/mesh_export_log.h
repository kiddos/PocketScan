#pragma once

#ifdef __ANDROID__
#include <android/log.h>
#define POCKETSCAN_MESH_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PocketScanMesh", __VA_ARGS__)
#define POCKETSCAN_MESH_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "PocketScanMesh", __VA_ARGS__)
#define POCKETSCAN_MESH_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PocketScanMesh", __VA_ARGS__)
#else
#define POCKETSCAN_MESH_LOGI(...)
#define POCKETSCAN_MESH_LOGW(...)
#define POCKETSCAN_MESH_LOGE(...)
#endif

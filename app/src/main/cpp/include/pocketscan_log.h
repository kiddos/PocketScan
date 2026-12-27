#pragma once

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__) || defined(__ANDROID__)
#include <unistd.h>
#endif

#ifdef __ANDROID__
#include <android/log.h>
#endif

namespace pocketscan::log {

inline std::atomic<int>& HostLogState() noexcept {
    static std::atomic<int> state{0};  // 0 = unset, 1 = enabled, -1 = disabled
    return state;
}

inline void SetHostLoggingEnabled(bool enabled) noexcept {
    HostLogState().store(enabled ? 1 : -1, std::memory_order_relaxed);
}

inline bool IsHostLoggingEnabled() noexcept {
    int state = HostLogState().load(std::memory_order_relaxed);
    if (state == 0) {
        const char* env = std::getenv("POCKETSCAN_LOG");
        const bool enabled = (env != nullptr) &&
                             (std::strcmp(env, "1") == 0 ||
                              std::strcmp(env, "true") == 0 ||
                              std::strcmp(env, "TRUE") == 0 ||
                              std::strcmp(env, "yes") == 0);
        state = enabled ? 1 : -1;
        HostLogState().store(state, std::memory_order_relaxed);
    }
    return state > 0;
}

inline double GetProcessRssMb() noexcept {
#if defined(__linux__) || defined(__ANDROID__)
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (f == nullptr) {
        return -1.0;
    }
    unsigned long size_pages = 0;
    unsigned long resident_pages = 0;
    const int scanned = std::fscanf(f, "%lu %lu", &size_pages, &resident_pages);
    std::fclose(f);
    if (scanned != 2) {
        return -1.0;
    }
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0) {
        return -1.0;
    }
    return (static_cast<double>(resident_pages) * static_cast<double>(page_size)) /
           (1024.0 * 1024.0);
#else
    return -1.0;
#endif
}

#ifndef __ANDROID__
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
inline void PrintHost(char level, const char* tag, const char* fmt, ...) noexcept {
    char buf[1024];
    int prefix_len = std::snprintf(buf, sizeof(buf), "[%c][%s] ", level, tag ? tag : "PocketScan");
    if (prefix_len < 0) {
        return;
    }
    size_t offset = static_cast<size_t>(prefix_len);
    if (offset >= sizeof(buf) - 2) {
        offset = sizeof(buf) - 2;
    }
    va_list args;
    va_start(args, fmt);
    const int msg_len = std::vsnprintf(buf + offset, sizeof(buf) - offset - 1, fmt, args);
    va_end(args);
    if (msg_len > 0) {
        size_t end = offset + static_cast<size_t>(msg_len);
        if (end >= sizeof(buf) - 1) {
            end = sizeof(buf) - 2;
        }
        buf[end] = '\n';
        buf[end + 1] = '\0';
    } else {
        buf[offset] = '\n';
        buf[offset + 1] = '\0';
    }
    std::fputs(buf, stderr);
}
#endif

}  // namespace pocketscan::log

#ifdef __ANDROID__
#define POCKETSCAN_LOGI(tag, ...) __android_log_print(ANDROID_LOG_INFO, tag, __VA_ARGS__)
#define POCKETSCAN_LOGW(tag, ...) __android_log_print(ANDROID_LOG_WARN, tag, __VA_ARGS__)
#define POCKETSCAN_LOGE(tag, ...) __android_log_print(ANDROID_LOG_ERROR, tag, __VA_ARGS__)
#else
#define POCKETSCAN_LOGI(tag, ...)                                        \
    do {                                                                 \
        if (::pocketscan::log::IsHostLoggingEnabled()) {                 \
            ::pocketscan::log::PrintHost('I', tag, __VA_ARGS__);         \
        }                                                                \
    } while (0)
#define POCKETSCAN_LOGW(tag, ...)                                        \
    do {                                                                 \
        if (::pocketscan::log::IsHostLoggingEnabled()) {                 \
            ::pocketscan::log::PrintHost('W', tag, __VA_ARGS__);         \
        }                                                                \
    } while (0)
#define POCKETSCAN_LOGE(tag, ...)                                        \
    do {                                                                 \
        if (::pocketscan::log::IsHostLoggingEnabled()) {                 \
            ::pocketscan::log::PrintHost('E', tag, __VA_ARGS__);         \
        }                                                                \
    } while (0)
#endif

#pragma once

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>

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

inline std::mutex& LogFileMutex() noexcept {
    static std::mutex mutex;
    return mutex;
}

inline FILE*& LogFileHandle() noexcept {
    static FILE* file = nullptr;
    return file;
}

inline std::atomic<bool>& HasLogFileFlag() noexcept {
    static std::atomic<bool> has_file{false};
    return has_file;
}

inline bool HasLogFile() noexcept {
    return HasLogFileFlag().load(std::memory_order_acquire);
}

inline void CloseLogFile() noexcept {
    std::lock_guard<std::mutex> lock(LogFileMutex());
    FILE*& f = LogFileHandle();
    if (f != nullptr) {
        std::fflush(f);
        std::fclose(f);
        f = nullptr;
    }
    HasLogFileFlag().store(false, std::memory_order_release);
}

inline void FlushLogFile() noexcept {
    if (!HasLogFile()) {
        return;
    }
    std::lock_guard<std::mutex> lock(LogFileMutex());
    FILE* f = LogFileHandle();
    if (f != nullptr) {
        std::fflush(f);
    }
}

inline bool SetLogFilePath(const std::string& path) noexcept {
    std::lock_guard<std::mutex> lock(LogFileMutex());
    FILE*& f = LogFileHandle();
    if (f != nullptr) {
        std::fflush(f);
        std::fclose(f);
        f = nullptr;
    }
    if (path.empty()) {
        HasLogFileFlag().store(false, std::memory_order_release);
        return true;
    }
    f = std::fopen(path.c_str(), "w");
    const bool ok = (f != nullptr);
    HasLogFileFlag().store(ok, std::memory_order_release);
    return ok;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
inline void WriteLogFileLine(char level, const char* tag, const char* fmt, ...) noexcept {
    if (!HasLogFile()) {
        return;
    }
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch()) %
                    1000;
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif

    char buf[1536];
    int prefix_len = std::snprintf(
        buf,
        sizeof(buf),
        "%02d:%02d:%02d.%03d [%c][%s] ",
        tm_buf.tm_hour,
        tm_buf.tm_min,
        tm_buf.tm_sec,
        static_cast<int>(ms.count()),
        level,
        tag ? tag : "PocketScan");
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
    size_t end = offset;
    if (msg_len > 0) {
        end = offset + static_cast<size_t>(msg_len);
        if (end >= sizeof(buf) - 1) {
            end = sizeof(buf) - 2;
        }
    }
    buf[end] = '\n';
    buf[end + 1] = '\0';

    std::lock_guard<std::mutex> lock(LogFileMutex());
    FILE* f = LogFileHandle();
    if (f != nullptr) {
        std::fwrite(buf, 1, end + 1, f);
    }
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
#define POCKETSCAN_LOGI(tag, ...)                                        \
    do {                                                                 \
        __android_log_print(ANDROID_LOG_INFO, tag, __VA_ARGS__);         \
        if (::pocketscan::log::HasLogFile()) {                           \
            ::pocketscan::log::WriteLogFileLine('I', tag, __VA_ARGS__);  \
        }                                                                \
    } while (0)
#define POCKETSCAN_LOGW(tag, ...)                                        \
    do {                                                                 \
        __android_log_print(ANDROID_LOG_WARN, tag, __VA_ARGS__);         \
        if (::pocketscan::log::HasLogFile()) {                           \
            ::pocketscan::log::WriteLogFileLine('W', tag, __VA_ARGS__);  \
        }                                                                \
    } while (0)
#define POCKETSCAN_LOGE(tag, ...)                                        \
    do {                                                                 \
        __android_log_print(ANDROID_LOG_ERROR, tag, __VA_ARGS__);        \
        if (::pocketscan::log::HasLogFile()) {                           \
            ::pocketscan::log::WriteLogFileLine('E', tag, __VA_ARGS__);  \
        }                                                                \
    } while (0)
#else
#define POCKETSCAN_LOGI(tag, ...)                                        \
    do {                                                                 \
        if (::pocketscan::log::IsHostLoggingEnabled()) {                 \
            ::pocketscan::log::PrintHost('I', tag, __VA_ARGS__);         \
        }                                                                \
        if (::pocketscan::log::HasLogFile()) {                           \
            ::pocketscan::log::WriteLogFileLine('I', tag, __VA_ARGS__);  \
        }                                                                \
    } while (0)
#define POCKETSCAN_LOGW(tag, ...)                                        \
    do {                                                                 \
        if (::pocketscan::log::IsHostLoggingEnabled()) {                 \
            ::pocketscan::log::PrintHost('W', tag, __VA_ARGS__);         \
        }                                                                \
        if (::pocketscan::log::HasLogFile()) {                           \
            ::pocketscan::log::WriteLogFileLine('W', tag, __VA_ARGS__);  \
        }                                                                \
    } while (0)
#define POCKETSCAN_LOGE(tag, ...)                                        \
    do {                                                                 \
        if (::pocketscan::log::IsHostLoggingEnabled()) {                 \
            ::pocketscan::log::PrintHost('E', tag, __VA_ARGS__);         \
        }                                                                \
        if (::pocketscan::log::HasLogFile()) {                           \
            ::pocketscan::log::WriteLogFileLine('E', tag, __VA_ARGS__);  \
        }                                                                \
    } while (0)
#endif

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

namespace pocketscan {

/**
 * Bounded Single-Producer Single-Consumer (SPSC) ring buffer with
 * acquire-release atomic indices and non-blocking PushDropOldest semantics.
 *
 * Designed for passing KeyframePacket and MetricKeyframe between the 30 FPS
 * ARCore capture thread, Depth Inference thread, and TSDF Integration thread
 * without ever stalling the producer.
 */
template <typename T, size_t Capacity = 4>
class LockFreeRingBuffer {
    static_assert(Capacity >= 1, "LockFreeRingBuffer Capacity must be at least 1.");

public:
    LockFreeRingBuffer() = default;
    ~LockFreeRingBuffer() = default;

    LockFreeRingBuffer(const LockFreeRingBuffer&) = delete;
    LockFreeRingBuffer& operator=(const LockFreeRingBuffer&) = delete;

    /**
     * Attempts to enqueue an item without overwriting.
     * Returns true on success, or false if the buffer is currently full.
     */
    bool TryPush(T&& item) {
        ScopedSpinGuard guard(access_flag_);
        const size_t tail = tail_.load(std::memory_order_relaxed);
        const size_t head = head_.load(std::memory_order_acquire);
        if (tail - head >= Capacity) {
            return false;
        }
        buffer_[tail % kSlotCount] = std::move(item);
        tail_.store(tail + 1, std::memory_order_release);
        return true;
    }

    bool TryPush(const T& item) {
        T copy(item);
        return TryPush(std::move(copy));
    }

    /**
     * Enqueues an item, dropping the oldest unconsumed item if the buffer is full.
     * Never blocks the producer thread.
     *
     * @return true if inserted into a free slot, false if the oldest item was dropped.
     */
    bool PushDropOldest(T&& item) {
        ScopedSpinGuard guard(access_flag_);
        const size_t tail = tail_.load(std::memory_order_relaxed);
        size_t head = head_.load(std::memory_order_acquire);
        bool dropped = false;

        if (tail - head >= Capacity) {
            // Reset the oldest slot before advancing head to release its heap buffers early
            buffer_[head % kSlotCount] = T{};
            head_.store(head + 1, std::memory_order_release);
            dropped_count_.fetch_add(1, std::memory_order_relaxed);
            dropped = true;
        }

        buffer_[tail % kSlotCount] = std::move(item);
        tail_.store(tail + 1, std::memory_order_release);
        return !dropped;
    }

    bool PushDropOldest(const T& item) {
        T copy(item);
        return PushDropOldest(std::move(copy));
    }

    /**
     * Attempts to dequeue the oldest item into out_item.
     * Returns true if an item was popped, false if the buffer was empty.
     */
    bool TryPop(T& out_item) {
        ScopedSpinGuard guard(access_flag_);
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t tail = tail_.load(std::memory_order_acquire);
        if (head == tail) {
            return false;
        }
        out_item = std::move(buffer_[head % kSlotCount]);
        buffer_[head % kSlotCount] = T{};
        head_.store(head + 1, std::memory_order_release);
        return true;
    }

    /**
     * Dequeues the oldest item as a std::optional<T>.
     */
    std::optional<T> Pop() {
        T item;
        if (TryPop(item)) {
            return std::optional<T>(std::move(item));
        }
        return std::nullopt;
    }

    /**
     * Clears all items currently in the ring buffer.
     */
    void Clear() {
        ScopedSpinGuard guard(access_flag_);
        size_t head = head_.load(std::memory_order_relaxed);
        const size_t tail = tail_.load(std::memory_order_acquire);
        while (head != tail) {
            buffer_[head % kSlotCount] = T{};
            ++head;
        }
        head_.store(tail, std::memory_order_release);
    }

    size_t Size() const noexcept {
        const size_t head = head_.load(std::memory_order_acquire);
        const size_t tail = tail_.load(std::memory_order_acquire);
        return (tail >= head) ? (tail - head) : 0;
    }

    bool Empty() const noexcept {
        return Size() == 0;
    }

    bool Full() const noexcept {
        return Size() >= Capacity;
    }

    static constexpr size_t GetCapacity() noexcept {
        return Capacity;
    }

    size_t DroppedCount() const noexcept {
        return dropped_count_.load(std::memory_order_relaxed);
    }

private:
    static constexpr size_t kSlotCount = Capacity + 1;

    struct ScopedSpinGuard {
        explicit ScopedSpinGuard(std::atomic_flag& flag) noexcept : flag_(flag) {
            while (flag_.test_and_set(std::memory_order_acquire)) {
                // Short user-space spin while peer completes pointer move
            }
        }
        ~ScopedSpinGuard() noexcept {
            flag_.clear(std::memory_order_release);
        }
        std::atomic_flag& flag_;
    };

    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
    alignas(64) std::atomic<size_t> dropped_count_{0};
    mutable std::atomic_flag access_flag_ = ATOMIC_FLAG_INIT;
    std::array<T, kSlotCount> buffer_{};
};

}  // namespace pocketscan

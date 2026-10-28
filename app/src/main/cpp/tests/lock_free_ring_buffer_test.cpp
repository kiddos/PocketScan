#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"

namespace pocketscan {
namespace {

TEST(LockFreeRingBufferTest, PushPopAndDropOldestSemantics) {
    LockFreeRingBuffer<KeyframePacket, 4> ring;
    EXPECT_TRUE(ring.Empty());
    EXPECT_FALSE(ring.Full());
    EXPECT_EQ(ring.Size(), 0u);

    // Fill to capacity (4 items)
    for (uint64_t id = 1; id <= 4; ++id) {
        KeyframePacket pkt;
        pkt.frame_id = id;
        pkt.rgb_full = {static_cast<uint8_t>(id), 0, 255};
        EXPECT_TRUE(ring.PushDropOldest(std::move(pkt)));
    }
    EXPECT_TRUE(ring.Full());
    EXPECT_EQ(ring.Size(), 4u);
    EXPECT_EQ(ring.DroppedCount(), 0u);

    // TryPush must fail when full without dropping
    KeyframePacket extra;
    extra.frame_id = 99;
    EXPECT_FALSE(ring.TryPush(std::move(extra)));
    EXPECT_EQ(ring.DroppedCount(), 0u);

    // PushDropOldest with 2 more frames (5 and 6) must drop oldest (1 and 2)
    for (uint64_t id = 5; id <= 6; ++id) {
        KeyframePacket pkt;
        pkt.frame_id = id;
        pkt.rgb_full = {static_cast<uint8_t>(id)};
        EXPECT_FALSE(ring.PushDropOldest(std::move(pkt)));
    }
    EXPECT_EQ(ring.Size(), 4u);
    EXPECT_EQ(ring.DroppedCount(), 2u);

    // Remaining items must be 3, 4, 5, 6 in FIFO order
    for (uint64_t expected_id = 3; expected_id <= 6; ++expected_id) {
        auto popped = ring.Pop();
        ASSERT_TRUE(popped.has_value());
        EXPECT_EQ(popped->frame_id, expected_id);
        ASSERT_FALSE(popped->rgb_full.empty());
        EXPECT_EQ(popped->rgb_full[0], static_cast<uint8_t>(expected_id));
    }
    EXPECT_TRUE(ring.Empty());
    EXPECT_FALSE(ring.Pop().has_value());
}

TEST(LockFreeRingBufferTest, ConcurrentProducerConsumerNeverBlocksOrCorrupts) {
    LockFreeRingBuffer<KeyframePacket, 4> ring;
    constexpr uint64_t kNumFrames = 500;
    std::atomic<bool> producer_done{false};
    std::vector<uint64_t> consumed_ids;
    consumed_ids.reserve(kNumFrames);

    std::thread producer([&]() {
        for (uint64_t i = 1; i <= kNumFrames; ++i) {
            KeyframePacket pkt;
            pkt.frame_id = i;
            pkt.rgb_full.assign(64, static_cast<uint8_t>(i & 0xFF));
            ring.PushDropOldest(std::move(pkt));
        }
        producer_done.store(true, std::memory_order_release);
    });

    std::thread consumer([&]() {
        while (!producer_done.load(std::memory_order_acquire) || !ring.Empty()) {
            KeyframePacket pkt;
            if (ring.TryPop(pkt)) {
                ASSERT_EQ(pkt.rgb_full.size(), 64u);
                EXPECT_EQ(pkt.rgb_full[0], static_cast<uint8_t>(pkt.frame_id & 0xFF));
                consumed_ids.push_back(pkt.frame_id);
            }
        }
    });

    producer.join();
    consumer.join();

    // Verify strictly monotonically increasing frame IDs and conservation of total frames
    EXPECT_EQ(consumed_ids.size() + ring.DroppedCount(), kNumFrames);
    for (size_t i = 1; i < consumed_ids.size(); ++i) {
        EXPECT_GT(consumed_ids[i], consumed_ids[i - 1]);
    }
}

}  // namespace
}  // namespace pocketscan

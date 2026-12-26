#pragma once

#include <vector>

#include "arcore_tracker.h"
#include "keyframe_packet.h"
#include "lock_free_ring_buffer.h"
#include "mock_ar_frame_input.h"

namespace pocketscan {

/**
 * Host/testing subclass of `ArCoreTracker` that feeds deterministic
 * `MockArFrameInput` frames through the exact same coordinate conversion,
 * anchor relocalization, 3-stage keyframe gatekeeper, NEON YUV->RGB888 conversion,
 * and lock-free queue insertion logic as the live ARCore path.
 */
class BenchmarkArCoreTracker : public ArCoreTracker {
public:
    using ArCoreTracker::ArCoreTracker;

    bool ProcessMockFrame(
        const MockArFrameInput& mock_frame,
        LockFreeRingBuffer<KeyframePacket, 4>& out_queue,
        KeyframePacket* out_captured_packet = nullptr,
        bool capture_enabled = true);

    std::vector<KeyframePacket> ProcessMockSequence(
        const std::vector<MockArFrameInput>& frames,
        bool capture_enabled = true);
};

}  // namespace pocketscan

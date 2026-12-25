#pragma once

#include <cstdint>

// Runtime tuning knobs for the framegen library that must be set BEFORE
// LSFG_3_1::initialize() / LSFG_3_1P::initialize() creates the Vulkan device.

namespace LSFG_Tuning {

    ///
    /// Ask the driver for a HIGH global queue priority (VK_EXT_global_priority)
    /// for the framegen compute queue.
    ///
    /// Why: framegen shares the GPU with the game it is interpolating. With the
    /// default MEDIUM priority its dispatches queue behind whatever the game
    /// submitted, so the time to produce an interpolated frame swings with the
    /// game's own load - the dominant source of late generated frames on
    /// GPU-bound titles. HIGH lets the (short) framegen work preempt at the
    /// driver's scheduling granularity.
    ///
    /// Safe by construction: only requested when the extension is exposed, and
    /// if vkCreateDevice refuses it (VK_ERROR_NOT_PERMITTED) the device is
    /// created again without it. Default: enabled.
    ///
    __attribute__((visibility("default")))
    void setHighQueuePriority(bool enable);

    /// Why the last device creation did / did not get HIGH priority:
    /// 0 = not requested or no device yet, 1 = granted, 2 = extension absent,
    /// 3 = granted only after switching to the first compute queue family,
    /// negative = the VkResult of the refused vkCreateDevice.
    __attribute__((visibility("default")))
    int highQueuePriorityStatus();

    ///
    /// Record the shader chain in batches of independent dispatches with one barrier per batch, in
    /// one reusable command buffer per frame, instead of one barrier per dispatch and a fresh pair
    /// of command buffers. Same shaders, same picture. Read by initialize(). Default: enabled.
    ///
    __attribute__((visibility("default")))
    void setBatchedDispatch(bool enable);
    __attribute__((visibility("default")))
    bool batchedDispatch();

    /// GPU time of the newest finished frame from first to last command, -1 if unknown. The wait
    /// seen by the CPU minus this is time spent queued behind other GPU work (the game).
    /// Only measured with batched dispatch.
    __attribute__((visibility("default")))
    int64_t lastGpuTimeNs();

    /// dispatches << 16 | barrier steps of the newest recorded frame, 0 if not batched.
    __attribute__((visibility("default")))
    uint32_t graphStats();

    namespace detail {
        void reportGpuTimeNs(int64_t ns);
        void reportGraphStats(uint32_t dispatches, uint32_t steps);
    }

    /// True when the last device creation actually obtained HIGH priority.
    __attribute__((visibility("default")))
    bool highQueuePriorityGranted();

}

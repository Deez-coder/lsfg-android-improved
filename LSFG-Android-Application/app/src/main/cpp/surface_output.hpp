#pragma once

// Shows frames by handing whole buffers to SurfaceFlinger (ASurfaceControl), on a child layer of the
// overlay's SurfaceView.
//
// Why: the TextureView path makes every frame wait for the app's UI thread to redraw the overlay
// window (one extra refresh), and the Vulkan swapchain on a SurfaceView spent ~10 ms per post inside
// the present call. Here the copy into the display buffer happens AHEAD of the post, the post itself
// is one small transaction, and the display hardware scales the picture. The compositor also reports
// when it latched and displayed each frame, so the latency is measured instead of estimated.
//
// Threading: everything except the compositor callbacks runs with the render loop's swapMu held.

#include "ahb_image_bridge.hpp"

#include <cstdint>
#include <memory>
#include <vector>

struct ANativeWindow;
struct ASurfaceControl;

namespace lsfg_android {

class SurfaceOutput {
public:
    static constexpr int kNoBuffer = -2;   // compositor still owns every buffer: skip this frame
    static constexpr int kFailed = -1;     // path unusable: use another one

    bool create(ANativeWindow *window, uint32_t w, uint32_t h, float frameRateHz);
    void destroy(VulkanSession &vk);
    bool active() const { return sc_ != nullptr; }

    // Copy `src` into a free display buffer and wait for the GPU. Returns the buffer index.
    int prepare(VulkanSession &vk, const AhbImage &src);
    // Show a prepared buffer. `ticket` comes from generation() at prepare time.
    // `lateAfterNs`: a latch later than this means the post missed the refresh it aimed at (0 = no aim).
    bool present(int index, uint32_t ticket, int64_t captureNs, int64_t lateAfterNs = 0);
    void cancel(int index, uint32_t ticket);
    uint32_t generation() const { return generation_; }

    // No transaction completed although several were sent long ago: the path does not work here.
    bool dead(int64_t nowNs) const;

    struct Shown { int64_t postNs, captureNs, latchNs, displayNs; };
    // Frames whose on-screen time became known since the last call.
    void collect(std::vector<Shown> &out);
    // Posts that aimed at a refresh, and how many of them missed it, since the last call.
    void takeAimed(uint32_t &aimed, uint32_t &missed) {
        aimed = aimed_;
        missed = missed_;
        aimed_ = missed_ = 0;
    }

    int64_t copyNs() const { return copyNs_; }   // smoothed copy time (submit to GPU done)

    struct Shared;  // outlives this object while callbacks are outstanding
private:
    bool ensureRing(VulkanSession &vk, const AhbImage &src);
    void freeRing(VulkanSession &vk);

    ASurfaceControl *sc_ = nullptr;
    uint32_t dstW_ = 0, dstH_ = 0;
    float frameRateHz_ = 0.0f;
    bool configured_ = false;
    uint32_t generation_ = 0;
    std::shared_ptr<Shared> shared_;
    std::vector<AhbImage> images_;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    bool fenceArmed_ = false;
    int64_t copyNs_ = 0;
    int64_t firstPostNs_ = 0;
    uint32_t posts_ = 0;
    uint32_t aimed_ = 0, missed_ = 0;
    Shown held_{};          // newest resolved frame, reported once its successor is known
    bool haveHeld_ = false;
};

} // namespace lsfg_android

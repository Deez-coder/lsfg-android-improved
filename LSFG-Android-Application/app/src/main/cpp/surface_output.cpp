#include "surface_output.hpp"

#include "buffer_ring.hpp"
#include "android_shader_loader.hpp"  // kOk
#include "crash_reporter.hpp"

#include <android/hardware_buffer.h>
#include <android/log.h>
#include <android/native_window.h>
#include <android/surface_control.h>
#include <android/sync.h>

#include <dlfcn.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <deque>
#include <mutex>

#define LOG_TAG "lsfg-surface"
#define LOGW(...) ::lsfg_android::ring_logf(LOG_TAG, ANDROID_LOG_WARN, __VA_ARGS__)

namespace lsfg_android {

namespace {

constexpr int kBuffers = 5;  // on screen, latched next, queued, prepared, one coming back

int64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// API 30/31 calls; minSdk is 29.
struct Extra {
    void (*setFrameRate)(ASurfaceTransaction *, ASurfaceControl *, float, int8_t) = nullptr;
    void (*setFrameRateStrategy)(ASurfaceTransaction *, ASurfaceControl *, float, int8_t, int8_t) = nullptr;
    Extra() {
        if (void *lib = dlopen("libandroid.so", RTLD_NOW)) {
            setFrameRate = reinterpret_cast<decltype(setFrameRate)>(dlsym(lib, "ASurfaceTransaction_setFrameRate"));
            setFrameRateStrategy = reinterpret_cast<decltype(setFrameRateStrategy)>(
                dlsym(lib, "ASurfaceTransaction_setFrameRateWithChangeStrategy"));
        }
    }
};
const Extra &extra() {
    static const Extra e;
    return e;
}

} // namespace

struct SurfaceOutput::Shared {
    BufferRing ring{kBuffers};
    std::mutex mu;
    struct Pending { int64_t postNs, captureNs, latchNs, lateAfterNs; int presentFd; };
    std::deque<Pending> pending;           // completed transactions, display time not known yet
    std::atomic<uint32_t> completed{0};

    ~Shared() {
        for (const int fd : ring.takeFences()) ::close(fd);
        for (const auto &p : pending) if (p.presentFd >= 0) ::close(p.presentFd);
    }
};

namespace {

struct Ticket {
    std::shared_ptr<SurfaceOutput::Shared> shared;
    ASurfaceControl *sc;
    int replaced;
    int64_t postNs, captureNs, lateAfterNs;
};

// Binder thread.
void onComplete(void *context, ASurfaceTransactionStats *stats) {
    std::unique_ptr<Ticket> t(static_cast<Ticket *>(context));
    int releaseFd = -1;
    // The per-surface query aborts the process for a surface the stats do not contain.
    bool known = false;
    ASurfaceControl **list = nullptr;
    size_t n = 0;
    ASurfaceTransactionStats_getASurfaceControls(stats, &list, &n);
    for (size_t i = 0; i < n; ++i) known = known || list[i] == t->sc;
    if (known) releaseFd = ASurfaceTransactionStats_getPreviousReleaseFenceFd(stats, t->sc);
    if (list != nullptr) ASurfaceTransactionStats_releaseASurfaceControls(list);
    if (!t->shared->ring.released(t->replaced, releaseFd) && releaseFd >= 0) ::close(releaseFd);

    const int64_t latch = ASurfaceTransactionStats_getLatchTime(stats);
    const int presentFd = ASurfaceTransactionStats_getPresentFenceFd(stats);
    int dropFd = -1;
    {
        std::lock_guard<std::mutex> lk(t->shared->mu);
        t->shared->pending.push_back({t->postNs, t->captureNs, latch, t->lateAfterNs, presentFd});
        if (t->shared->pending.size() > 64) {
            dropFd = t->shared->pending.front().presentFd;
            t->shared->pending.pop_front();
        }
    }
    if (dropFd >= 0) ::close(dropFd);
    t->shared->completed.fetch_add(1, std::memory_order_release);
}

// 1 = signalled (time in *ns), 0 = still pending, -1 = no usable time.
int fenceTime(int fd, int64_t *ns) {
    if (fd < 0) return -1;
    struct sync_file_info *info = sync_file_info(fd);
    if (info == nullptr) return -1;
    int result = info->status == 1 ? 1 : info->status == 0 ? 0 : -1;
    if (result == 1) {
        int64_t last = 0;
        const struct sync_fence_info *f = sync_get_fence_info(info);
        for (uint32_t i = 0; i < info->num_fences; ++i) {
            last = std::max(last, static_cast<int64_t>(f[i].timestamp_ns));
        }
        *ns = last;
        if (last <= 0) result = -1;
    }
    sync_file_info_free(info);
    return result;
}

} // namespace

bool SurfaceOutput::create(ANativeWindow *window, uint32_t w, uint32_t h, float frameRateHz) {
    if (window == nullptr || w == 0 || h == 0) return false;
    sc_ = ASurfaceControl_createFromWindow(window, "lsfg-frames");
    if (sc_ == nullptr) {
        LOGW("ASurfaceControl_createFromWindow failed");
        return false;
    }
    dstW_ = w;
    dstH_ = h;
    frameRateHz_ = frameRateHz;
    configured_ = false;
    haveHeld_ = false;
    LOGW("Surface control output ready: %ux%u, %.0f Hz requested", w, h, static_cast<double>(frameRateHz));
    return true;
}

void SurfaceOutput::freeRing(VulkanSession &vk) {
    if (fenceArmed_ && fence_ != VK_NULL_HANDLE) {
        vk.fn.vkWaitForFences(vk.device, 1, &fence_, VK_TRUE, 1'000'000'000ULL);
        vk.fn.vkResetFences(vk.device, 1, &fence_);
        fenceArmed_ = false;
    }
    // SurfaceFlinger holds its own references to buffers still on screen.
    for (auto &i : images_) destroyAhbImage(vk, i);
    images_.clear();
    shared_.reset();
    ++generation_;
    // dead() counts from the first post of the ring it is asked about.
    firstPostNs_ = 0;
    posts_ = 0;
}

void SurfaceOutput::destroy(VulkanSession &vk) {
    freeRing(vk);
    if (vk.device != VK_NULL_HANDLE) {
        if (cb_ != VK_NULL_HANDLE) {
            std::lock_guard<std::mutex> ql(vk.queueMu);
            vk.fn.vkFreeCommandBuffers(vk.device, vk.commandPool, 1, &cb_);
        }
        if (fence_ != VK_NULL_HANDLE) vk.fn.vkDestroyFence(vk.device, fence_, nullptr);
    }
    cb_ = VK_NULL_HANDLE;
    fence_ = VK_NULL_HANDLE;
    if (sc_ != nullptr) {
        if (ASurfaceTransaction *tx = ASurfaceTransaction_create()) {
            ASurfaceTransaction_reparent(tx, sc_, nullptr);
            ASurfaceTransaction_apply(tx);
            ASurfaceTransaction_delete(tx);
        }
        ASurfaceControl_release(sc_);
        sc_ = nullptr;
    }
}

bool SurfaceOutput::ensureRing(VulkanSession &vk, const AhbImage &src) {
    if (!images_.empty() && images_[0].extent.width == src.extent.width &&
        images_[0].extent.height == src.extent.height) return true;
    freeRing(vk);
    configured_ = false;
    if (cb_ == VK_NULL_HANDLE) {
        const VkCommandBufferAllocateInfo ai{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = vk.commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        const VkFenceCreateInfo fi{ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        std::lock_guard<std::mutex> ql(vk.queueMu);
        if (vk.fn.vkAllocateCommandBuffers(vk.device, &ai, &cb_) != VK_SUCCESS) {
            cb_ = VK_NULL_HANDLE;
            return false;
        }
        if (vk.fn.vkCreateFence(vk.device, &fi, nullptr, &fence_) != VK_SUCCESS) {
            fence_ = VK_NULL_HANDLE;
            vk.fn.vkFreeCommandBuffers(vk.device, vk.commandPool, 1, &cb_);
            cb_ = VK_NULL_HANDLE;
            return false;
        }
    }
    images_.resize(kBuffers);
    for (auto &i : images_) {
        if (createAhbImage(vk, src.extent.width, src.extent.height, VK_FORMAT_R8G8B8A8_UNORM, i,
                           AhbUse::Display) != kOk) {
            LOGW("display buffer %ux%u could not be created", src.extent.width, src.extent.height);
            freeRing(vk);
            return false;
        }
    }
    shared_ = std::make_shared<Shared>();
    return true;
}

int SurfaceOutput::prepare(VulkanSession &vk, const AhbImage &src) {
    if (sc_ == nullptr || src.image == VK_NULL_HANDLE) return kFailed;
    if (!ensureRing(vk, src)) return kFailed;
    // Normally instant. The wait only matters when the compositor is behind (or the screen is off).
    const BufferRing::Slot slot = shared_->ring.acquire(20'000'000);
    if (slot.index < 0) return kNoBuffer;
    if (slot.releaseFd >= 0) {
        pollfd p{slot.releaseFd, POLLIN, 0};
        if (::poll(&p, 1, 50) <= 0) {
            shared_->ring.cancel(slot.index, slot.releaseFd);  // still being scanned out
            return kNoBuffer;
        }
        ::close(slot.releaseFd);
    }

    const AhbImage &dst = images_[static_cast<size_t>(slot.index)];
    const int64_t t0 = nowNs();
    {
        std::lock_guard<std::mutex> ql(vk.queueMu);
        if (fenceArmed_) {  // an earlier wait timed out
            vk.fn.vkWaitForFences(vk.device, 1, &fence_, VK_TRUE, 500'000'000ULL);
            vk.fn.vkResetFences(vk.device, 1, &fence_);
            fenceArmed_ = false;
        }
        vk.fn.vkResetCommandBuffer(cb_, 0);
        const VkCommandBufferBeginInfo bi{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vk.fn.vkBeginCommandBuffer(cb_, &bi);
        const uint32_t ext = VK_QUEUE_FAMILY_EXTERNAL;
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageMemoryBarrier in[2]{};
        in[0] = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,   // left like this by every writer of these images
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = ext,
            .dstQueueFamilyIndex = vk.computeFamilyIdx,
            .image = src.image,
            .subresourceRange = range,
        };
        in[1] = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,  // previous picture is not needed
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = dst.image,
            .subresourceRange = range,
        };
        vk.fn.vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 0, nullptr, 0, nullptr, 2, in);
        const VkImageCopy region{
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .extent = {src.extent.width, src.extent.height, 1},
        };
        vk.fn.vkCmdCopyImage(cb_, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        VkImageMemoryBarrier back[2] = {in[0], in[1]};
        for (int i = 0; i < 2; ++i) {
            back[i].srcAccessMask = in[i].dstAccessMask;
            back[i].dstAccessMask = 0;
            back[i].oldLayout = in[i].newLayout;
            back[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            back[i].srcQueueFamilyIndex = vk.computeFamilyIdx;
            back[i].dstQueueFamilyIndex = ext;
        }
        vk.fn.vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                   0, 0, nullptr, 0, nullptr, 2, back);
        vk.fn.vkEndCommandBuffer(cb_);
        const VkSubmitInfo si{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cb_,
        };
        if (vk.fn.vkQueueSubmit(vk.computeQueue, 1, &si, fence_) != VK_SUCCESS) {
            shared_->ring.cancel(slot.index);
            return kFailed;
        }
        fenceArmed_ = true;
    }
    if (vk.fn.vkWaitForFences(vk.device, 1, &fence_, VK_TRUE, 200'000'000ULL) != VK_SUCCESS) {
        // The copy may still be running: drain it before this buffer can be handed out again.
        vk.fn.vkDeviceWaitIdle(vk.device);
        shared_->ring.cancel(slot.index);
        return kNoBuffer;
    }
    vk.fn.vkResetFences(vk.device, 1, &fence_);
    fenceArmed_ = false;
    const int64_t took = nowNs() - t0;
    copyNs_ = copyNs_ == 0 ? took : copyNs_ + (took - copyNs_) / 8;
    return slot.index;
}

bool SurfaceOutput::present(int index, uint32_t ticket, int64_t captureNs, int64_t lateAfterNs) {
    // The surface or the ring changed between prepare and now: the prepared buffer is gone.
    if (sc_ == nullptr || ticket != generation_ || shared_ == nullptr || index < 0) return false;
    ASurfaceTransaction *tx = ASurfaceTransaction_create();
    if (tx == nullptr) {
        shared_->ring.cancel(index);
        return false;
    }
    const AhbImage &img = images_[static_cast<size_t>(index)];
    if (!configured_) {
        configured_ = true;
        ASurfaceTransaction_setVisibility(tx, sc_, ASURFACE_TRANSACTION_VISIBILITY_SHOW);
        ASurfaceTransaction_setZOrder(tx, sc_, 1);
        ASurfaceTransaction_setBufferTransparency(tx, sc_, ASURFACE_TRANSACTION_TRANSPARENCY_OPAQUE);
        const ARect from{0, 0, static_cast<int32_t>(img.extent.width), static_cast<int32_t>(img.extent.height)};
        const ARect to{0, 0, static_cast<int32_t>(dstW_), static_cast<int32_t>(dstH_)};
        ASurfaceTransaction_setGeometry(tx, sc_, from, to, 0);
        if (frameRateHz_ > 0.0f) {
            // FIXED_SOURCE compatibility and ALWAYS strategy, as the overlay asks for its other surfaces.
            if (extra().setFrameRateStrategy != nullptr) extra().setFrameRateStrategy(tx, sc_, frameRateHz_, 1, 1);
            else if (extra().setFrameRate != nullptr) extra().setFrameRate(tx, sc_, frameRateHz_, 1);
        }
    }
    const int64_t post = nowNs();
    ASurfaceTransaction_setBuffer(tx, sc_, img.ahb, -1);  // the copy already finished
    const int replaced = shared_->ring.queued(index);
    ASurfaceTransaction_setOnComplete(tx, new Ticket{shared_, sc_, replaced, post, captureNs, lateAfterNs}, onComplete);
    ASurfaceTransaction_apply(tx);
    ASurfaceTransaction_delete(tx);
    if (firstPostNs_ == 0) firstPostNs_ = post;
    ++posts_;
    return true;
}

void SurfaceOutput::cancel(int index, uint32_t ticket) {
    if (shared_ != nullptr && ticket == generation_ && index >= 0) shared_->ring.cancel(index);
}

bool SurfaceOutput::dead(int64_t now) const {
    return shared_ != nullptr && posts_ >= 3 && now - firstPostNs_ > 1'500'000'000 &&
           shared_->completed.load(std::memory_order_acquire) == 0;
}

void SurfaceOutput::collect(std::vector<Shown> &out) {
    out.clear();
    if (shared_ == nullptr) return;
    while (true) {
        Shared::Pending p{};
        int64_t shown = 0;
        int st;
        {
            std::lock_guard<std::mutex> lk(shared_->mu);
            if (shared_->pending.empty()) return;
            p = shared_->pending.front();
            st = fenceTime(p.presentFd, &shown);
            if (st == 0) return;  // not on screen yet; later ones are not either
            shared_->pending.pop_front();
        }
        if (p.presentFd >= 0) ::close(p.presentFd);
        if (p.lateAfterNs > 0 && p.latchNs > 0) {
            ++aimed_;
            if (p.latchNs > p.lateAfterNs) ++missed_;
        }
        if (st < 0) continue;
        // Two frames with the same display time: the older one was replaced before anyone saw it.
        if (haveHeld_ && shown - held_.displayNs > 1'000'000) out.push_back(held_);
        held_ = {p.postNs, p.captureNs, p.latchNs, shown};
        haveHeld_ = true;
    }
}

} // namespace lsfg_android

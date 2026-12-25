// Native half of the surface test: a presenter thread posting every second refresh through the app's
// own SurfaceOutput, aimed with the app's own VsyncTracker / LatchPhase.
#include "surface_output.hpp"
#include "android_shader_loader.hpp"
#include "frame_pacer.hpp"

#include <android/hardware_buffer.h>
#include <android/log.h>
#include <android/native_window_jni.h>
#include <jni.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

using namespace lsfg_android;
#define LOG(...) __android_log_print(ANDROID_LOG_WARN, "sotest", __VA_ARGS__)
using Clk = std::chrono::steady_clock;
static int64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clk::now().time_since_epoch()).count(); }

static std::mutex mu;            // stands in for swapMu
static VulkanSession vk;
static SurfaceOutput out;
static ANativeWindow *win; static uint32_t winW, winH; static float hz;
static VsyncTracker tracker; static LatchPhase phase; static LeadControl control; static bool learn; static std::mutex vmu;
static std::string stepName; static uint32_t srcW, srcH; static bool newStep; static int64_t lead = 2'000'000;

// Drawn by the GPU (clears of small regions), like the engine's output. A first version drew with the
// CPU and showed torn pictures: the emulator does not order CPU uploads with Vulkan copies.
static VkCommandPool pool; static VkCommandBuffer cb; static VkFence fence;
static VkImage strip; static VkDeviceMemory stripMem;
static void draw(const AhbImage &img, uint32_t n) {
    if (pool == VK_NULL_HANDLE) {
        const VkCommandPoolCreateInfo pi{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = vk.computeFamilyIdx};
        vk.fn.vkCreateCommandPool(vk.device, &pi, nullptr, &pool);
        const VkCommandBufferAllocateInfo ai{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        vk.fn.vkAllocateCommandBuffers(vk.device, &ai, &cb);
        const VkFenceCreateInfo fi{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; vk.fn.vkCreateFence(vk.device, &fi, nullptr, &fence);
        // One 5x1 image holding the colours; rectangles are nearest-filter blits from it.
        const VkImageCreateInfo ii{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {6, 1, 1}, .mipLevels = 1, .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED};
        vk.fn.vkCreateImage(vk.device, &ii, nullptr, &strip);
        VkMemoryRequirements mr; vk.fn.vkGetImageMemoryRequirements(vk.device, strip, &mr);
        VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(vk.physicalDevice, &mp);
        uint32_t t = 0; const VkFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        while (!((mr.memoryTypeBits >> t) & 1) || (mp.memoryTypes[t].propertyFlags & want) != want) ++t;
        const VkMemoryAllocateInfo mi{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t};
        vk.fn.vkAllocateMemory(vk.device, &mi, nullptr, &stripMem); vk.fn.vkBindImageMemory(vk.device, strip, stripMem, 0);
        const uint32_t colours[6] = {0x00606060 /* alpha 0 on purpose: must still be opaque */, 0xff0000ff, 0xff00ff00, 0xffff0000, 0xffffffff, 0xff00ffff};
        void *p = nullptr; vk.fn.vkMapMemory(vk.device, stripMem, 0, VK_WHOLE_SIZE, 0, &p); memcpy(p, colours, sizeof colours); vk.fn.vkUnmapMemory(vk.device, stripMem);
    }
    std::lock_guard<std::mutex> ql(vk.queueMu);
    const VkCommandBufferBeginInfo bi{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk.fn.vkBeginCommandBuffer(cb, &bi);
    const auto barrier = [&](VkImage im, VkImageLayout a, VkImageLayout b, VkAccessFlags sa, VkAccessFlags da) {
        const VkImageMemoryBarrier m{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = sa, .dstAccessMask = da, .oldLayout = a, .newLayout = b,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = im, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        vk.fn.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &m);
    };
    barrier(strip, n == 0 ? VK_IMAGE_LAYOUT_PREINITIALIZED : VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    barrier(img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT);
    const int W = img.extent.width, H = img.extent.height;
    const auto rect = [&](int c, int x, int y, int w, int h) {
        const VkImageBlit b{.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{c, 0, 0}, {c + 1, 1, 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{x, y, 0}, {x + w, y + h, 1}}};
        vk.fn.vkCmdBlitImage(cb, strip, VK_IMAGE_LAYOUT_GENERAL, img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_NEAREST);
        barrier(img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    };
    rect(0, 0, 0, W, H); rect(5, n * 8 % (W - 20), 0, 20, H);
    rect(1, 0, 0, 100, 100); rect(2, W - 100, 0, 100, 100); rect(3, 0, H - 100, 100, 100); rect(4, W - 100, H - 100, 100, 100);
    vk.fn.vkEndCommandBuffer(cb);
    const VkSubmitInfo si{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
    vk.fn.vkQueueSubmit(vk.computeQueue, 1, &si, fence);
    vk.fn.vkWaitForFences(vk.device, 1, &fence, VK_TRUE, UINT64_MAX); vk.fn.vkResetFences(vk.device, 1, &fence);
}

static void run() {
    const int rc = create_session(vk);
    LOG("session rc=%d", rc);
    if (rc != 0) return;
    AhbImage src{};
    std::vector<SurfaceOutput::Shown> shown;
    std::vector<double> toLatch, toScreen, gaps, wake; uint64_t aimedSum = 0, missedSum = 0;
    uint64_t posted = 0, skipped = 0, failed = 0; uint32_t n = 0; int64_t lastShown = 0, latchOff = -1;
    std::string cur;
    auto report = [&] {
        if (cur.empty()) return;
        auto med = [](std::vector<double> &v, double q) { if (v.empty()) return -1.0; std::sort(v.begin(), v.end()); return v[size_t(q * (v.size() - 1))]; };
        LOG("RESULT %s: posted %llu skipped %llu failed %llu displayed %zu | post->latch ms p50 %.2f p95 %.2f | post->screen p50 %.2f p95 %.2f | gap p5 %.2f p50 %.2f p95 %.2f | copy %.2f | latch offset %.2f",
            cur.c_str(), (unsigned long long)posted, (unsigned long long)skipped, (unsigned long long)failed, toScreen.size(),
            med(toLatch, .5), med(toLatch, .95), med(toScreen, .5), med(toScreen, .95), med(gaps, .05), med(gaps, .5), med(gaps, .95),
            out.copyNs() / 1e6, latchOff / 1e6);
        int missed = 0; for (double v : toLatch) missed += v > lead / 1e6 + 4.0;
        LOG("RESULT   lead %.1f ms: %.1f%% of frames missed their refresh; thread woke late by p50 %.2f p90 %.2f p99 %.2f ms", lead / 1e6,
            toLatch.empty() ? 0.0 : 100.0 * missed / toLatch.size(), med(wake, .5), med(wake, .9), med(wake, .99));
        LOG("RESULT   the app's own count: %llu of %llu on-time posts missed", (unsigned long long)missedSum, (unsigned long long)aimedSum);
        wake.clear(); aimedSum = missedSum = 0;
        posted = skipped = failed = 0; toLatch.clear(); toScreen.clear(); gaps.clear();
    };
    int64_t target = now(), lateAfter = 0;
    while (true) {
        {
            std::lock_guard<std::mutex> l(mu);
            if (newStep) {
                newStep = false; report(); cur = stepName;
                if (cur.rfind("learn", 0) == 0) { learn = true; control.reset(); }
                if (cur.rfind("lead ", 0) == 0) learn = false, lead = (int64_t)(std::stod(cur.substr(5)) * 1e6); lastShown = 0;
                if (srcW == 0) { out.destroy(vk); LOG("DONE"); return; }
                if (src.extent.width != srcW) {
                    AHardwareBuffer *old = src.ahb;
                    vk.fn.vkDeviceWaitIdle(vk.device); destroyAhbImage(vk, src); if (old) AHardwareBuffer_release(old);
                    AHardwareBuffer_Desc d{srcW, srcH, 1, AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM,
                        AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT};
                    AHardwareBuffer *b = nullptr; LOG("allocate rc=%d", AHardwareBuffer_allocate(&d, &b));
                    LOG("import rc=%d", importAhbImage(vk, b, src));
                }
            }
        }
        if (cur.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        draw(src, n++);
        int idx = SurfaceOutput::kFailed; uint32_t ticket = 0;
        {
            std::lock_guard<std::mutex> l(mu);
            if (win != nullptr) {
                if (!out.active() && !out.create(win, winW, winH, hz)) ++failed;
                if (out.active()) { idx = out.prepare(vk, src); ticket = out.generation(); }
                if (idx == SurfaceOutput::kNoBuffer) ++skipped; else if (idx < 0) ++failed;
                if (out.dead(now())) LOG("path reported DEAD");
            }
        }
        // every second refresh, `lead` before the learned latch
        {
            std::lock_guard<std::mutex> l(vmu);
            const int64_t P = tracker.valid() ? tracker.periodNs() : 16'666'667;
            int64_t off = 0; if (phase.offset(off)) latchOff = off; else latchOff = -1;
            if (learn && latchOff >= 0) lead = control.leadNs(1'000'000, P);
            const int64_t base = (tracker.valid() ? tracker.lastTickNs() : 0) + off - lead;
            const int64_t want = std::max(target + 2 * P, now());
            target = base + ((want - base + P / 2) / P) * P;
            lateAfter = latchOff >= 0 ? target + lead + P / 2 : 0;
        }
        if (now() > target) lateAfter = 0;
        std::this_thread::sleep_until(Clk::time_point(std::chrono::nanoseconds(target)));
        wake.push_back((now() - target) / 1e6);
        std::lock_guard<std::mutex> l(mu);
        if (idx >= 0 && out.present(idx, ticket, now(), lateAfter)) ++posted;
        out.collect(shown);
        uint32_t aimed, missedNow; out.takeAimed(aimed, missedNow);
        if (learn) control.report(aimed, missedNow);
        aimedSum += aimed; missedSum += missedNow;
        for (const auto &s : shown) {
            std::lock_guard<std::mutex> v(vmu);
            if (s.latchNs > 0 && tracker.valid()) phase.report(s.latchNs, tracker.lastTickNs(), tracker.periodNs());
            toLatch.push_back((s.latchNs - s.postNs) / 1e6); toScreen.push_back((s.displayNs - s.postNs) / 1e6);
            if (lastShown) gaps.push_back((s.displayNs - lastShown) / 1e6);
            lastShown = s.displayNs;
        }
    }
}

extern "C" JNIEXPORT void JNICALL Java_lsfg_surfacetest_Main_surface(JNIEnv *e, jclass, jobject s, jint w, jint h, jfloat r) {
    std::lock_guard<std::mutex> l(mu);
    out.destroy(vk);
    if (win) ANativeWindow_release(win);
    win = s ? ANativeWindow_fromSurface(e, s) : nullptr; winW = w; winH = h; hz = r;
    LOG("surface %p %dx%d %.1f Hz", (void *)win, w, h, r);
}
extern "C" JNIEXPORT void JNICALL Java_lsfg_surfacetest_Main_vsync(JNIEnv *, jclass, jlong ns) {
    std::lock_guard<std::mutex> l(vmu); tracker.setNominalPeriod(hz > 0 ? (int64_t)(1e9 / hz) : 0); tracker.report(ns);
}
extern "C" JNIEXPORT void JNICALL Java_lsfg_surfacetest_Main_step(JNIEnv *e, jclass, jstring n, jint w, jint h) {
    static std::once_flag once; std::call_once(once, [] { std::thread(run).detach(); });
    const char *c = e->GetStringUTFChars(n, nullptr);
    std::lock_guard<std::mutex> l(mu); stepName = c; srcW = w; srcH = h; newStep = true;
    e->ReleaseStringUTFChars(n, c);
}

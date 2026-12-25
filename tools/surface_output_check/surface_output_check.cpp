// Runs the real surface_output.cpp / buffer_ring.hpp against a fake compositor and a fake GPU.
// Checks: no buffer is written while it is queued, on screen or still being scanned out; every fence
// is closed exactly once; every transaction ticket is freed; surfaces, sizes and callbacks may come
// and go in any order. NOT covered: anything about real drivers or the real SurfaceFlinger.
#include "surface_output.hpp"
#include "android_shader_loader.hpp"
#include "crash_reporter.hpp"
#include "buffer_ring.hpp"

#include <android/surface_control.h>
#include <android/sync.h>
#include <poll.h>

#include <cstdarg>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <thread>

using namespace lsfg_android;
using Clk = std::chrono::steady_clock;
static int64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(Clk::now().time_since_epoch()).count(); }

// Windows sleeps in ~15 ms steps; this keeps the fake refresh honest.
static void until(int64_t t) { while (now() < t) std::this_thread::yield(); }

static std::mutex M;                       // everything below
static int failures = 0;
#define CHECK(c, msg) do { if (!(c)) { if (failures++ < 10) std::printf("  FAIL: %s\n", msg); } } while (0)

// fences
struct Fence { int64_t at; };              // signal time, INT64_MAX = not yet known
static std::map<int, Fence> fences;
static int nextFd = 100;
static int newFence(int64_t at) { fences[nextFd] = {at}; return nextFd++; }
extern "C" int fake_close(int fd) {
    std::lock_guard<std::mutex> l(M);
    CHECK(fences.erase(fd) == 1, "closed a fence that is not open");
    return 0;
}
extern "C" int poll(pollfd *p, unsigned long, int ms) {
    const int64_t end = now() + ms * 1000000ll;
    while (true) {
        { std::lock_guard<std::mutex> l(M);
          auto it = fences.find(p->fd);
          CHECK(it != fences.end(), "polled a closed fence");
          if (it == fences.end() || it->second.at <= now()) return 1; }
        if (now() >= end) return 0;
        std::this_thread::yield();
    }
}
struct sync_file_info *sync_file_info(int32_t fd) {
    std::lock_guard<std::mutex> l(M);
    auto it = fences.find(fd);
    CHECK(it != fences.end(), "queried a closed fence");
    if (it == fences.end()) return nullptr;
    const bool done = it->second.at <= now();
    return new struct sync_file_info{done ? 1 : 0, 1, {done ? (uint64_t)it->second.at : 0}};
}
void sync_file_info_free(struct sync_file_info *i) { delete i; }

// buffers
struct Buf { bool queued = false, shown = false; int64_t scanUntil = 0; };
static std::map<AHardwareBuffer *, Buf> bufs;
static std::map<uint64_t, AHardwareBuffer *> images;
static uint64_t nextImage = 1;
static int liveImages = 0;
namespace lsfg_android {
int createAhbImage(VulkanSession &, uint32_t w, uint32_t h, VkFormat f, AhbImage &o, AhbUse) {
    std::lock_guard<std::mutex> l(M);
    o = {}; o.ahb = new AHardwareBuffer{}; o.extent = {w, h}; o.format = f;
    images[nextImage] = o.ahb; o.image = (VkImage)nextImage++; bufs[o.ahb]; ++liveImages;
    return kOk;
}
void destroyAhbImage(VulkanSession &, AhbImage &i) {   // the AHB itself lives on: SurfaceFlinger has a ref
    std::lock_guard<std::mutex> l(M);
    if (i.ahb) { images.erase((uint64_t)i.image); --liveImages; }
    i = {};
}
void ring_logf(const char *, int, const char *, ...) {}
}

// compositor
struct ASurfaceControl { int id; bool alive = true; };
struct Tx { ASurfaceControl *sc = nullptr; AHardwareBuffer *buf = nullptr; void *ctx = nullptr;
            ASurfaceTransaction_OnComplete cb = nullptr; bool detach = false; };
struct ASurfaceTransaction { Tx t; };
struct ASurfaceTransactionStats { ASurfaceControl *sc; int rel; int pres; int64_t latch; };
static std::vector<Tx> inbox;
static std::map<ASurfaceControl *, AHardwareBuffer *> current;
static int64_t period = 2'000'000;
static bool everOff = false;
static std::atomic<bool> screenOff{false}, stopSf{false};
static int txWithCb = 0, cbDone = 0, dropped = 0;

ASurfaceControl *ASurfaceControl_createFromWindow(ANativeWindow *, const char *) { return new ASurfaceControl{1}; }
void ASurfaceControl_release(ASurfaceControl *) {}  // kept: the address must stay unique for the check
ASurfaceTransaction *ASurfaceTransaction_create() { return new ASurfaceTransaction{}; }
void ASurfaceTransaction_delete(ASurfaceTransaction *t) { delete t; }
void ASurfaceTransaction_reparent(ASurfaceTransaction *t, ASurfaceControl *sc, ASurfaceControl *) { t->t.sc = sc; t->t.detach = true; }
void ASurfaceTransaction_setBuffer(ASurfaceTransaction *t, ASurfaceControl *sc, AHardwareBuffer *b, int fd) { t->t.sc = sc; t->t.buf = b; CHECK(fd == -1, "fd"); }
void ASurfaceTransaction_setOnComplete(ASurfaceTransaction *t, void *c, ASurfaceTransaction_OnComplete cb) { t->t.ctx = c; t->t.cb = cb; }
void ASurfaceTransaction_apply(ASurfaceTransaction *t) {
    std::lock_guard<std::mutex> l(M);
    if (t->t.buf) { CHECK(!bufs[t->t.buf].queued && !bufs[t->t.buf].shown, "posted a buffer twice"); bufs[t->t.buf].queued = true; }
    if (t->t.cb) ++txWithCb;
    inbox.push_back(t->t);
}
void ASurfaceTransactionStats_getASurfaceControls(ASurfaceTransactionStats *s, ASurfaceControl ***l, size_t *n) {
    *l = new ASurfaceControl *[1]{s->sc}; *n = s->sc ? 1 : 0; }
void ASurfaceTransactionStats_releaseASurfaceControls(ASurfaceControl **l) { delete[] l; }
int ASurfaceTransactionStats_getPreviousReleaseFenceFd(ASurfaceTransactionStats *s, ASurfaceControl *sc) { CHECK(sc == s->sc, "unknown surface"); return s->rel; }
int ASurfaceTransactionStats_getPresentFenceFd(ASurfaceTransactionStats *s) { return s->pres; }
int64_t ASurfaceTransactionStats_getLatchTime(ASurfaceTransactionStats *s) { return s->latch; }

static void compositor() {
    std::mt19937 rng(7);
    std::deque<std::pair<int64_t, std::pair<Tx, ASurfaceTransactionStats>>> later;
    int64_t next = now();
    while (!stopSf || !inbox.empty() || !later.empty()) {
        next += period;
        until(next);
        if (!screenOff) {
            std::lock_guard<std::mutex> l(M);
            const int64_t latch = now(), shown = latch + period * 3 / 2;
            std::vector<Tx> txs; txs.swap(inbox);
            for (size_t i = 0; i < txs.size(); ++i) {
                Tx &t = txs[i];
                AHardwareBuffer *&cur = current[t.sc];
                if (t.detach) { if (cur) { bufs[cur].shown = false; bufs[cur].scanUntil = shown; } cur = nullptr; continue; }
                int rel = -1;
                AHardwareBuffer *const prev = cur;
                if (cur) {
                    bool wasSeen = bufs[cur].shown;
                    bufs[cur].shown = bufs[cur].queued = false;
                    if (wasSeen) { bufs[cur].scanUntil = shown; rel = newFence(shown); } else ++dropped;
                }
                cur = t.buf; bufs[cur].queued = false; bufs[cur].shown = false;
                const bool last = i + 1 == txs.size() || txs[i + 1].detach;
                if (last) bufs[cur].shown = true; else bufs[cur].queued = true;  // superseded in this very latch
                later.push_back({latch + (int64_t)(rng() % (period * 2)),
                    {t, {rng() % 50 == 0 ? nullptr : t.sc, rel, rng() % 40 == 0 ? -1 : newFence(shown), latch}}});
if (later.back().second.second.sc == nullptr && rel >= 0) {
                    // Stats without our surface: this fake then means "already released".
                    fences.erase(rel); later.back().second.second.rel = -1; bufs[prev].scanUntil = 0;
                }
            }
        }
        while (!later.empty() && later.front().first <= now()) {
            auto e = later.front().second; later.pop_front();
            e.first.cb(e.first.ctx, &e.second);
            std::lock_guard<std::mutex> l(M); ++cbDone;
        }
    }
}

// GPU
static VkFence gpuFence; static int64_t gpuDone = 0; static uint64_t dstImage = 0;
static VkResult VKAPI_CALL alloc(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *c) { *c = (VkCommandBuffer)1; return VK_SUCCESS; }
static void VKAPI_CALL freeCb(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer *) { CHECK(now() >= gpuDone, "freed a running command buffer"); }
static VkResult VKAPI_CALL resetCb(VkCommandBuffer, VkCommandBufferResetFlags) { CHECK(now() >= gpuDone, "reset a running command buffer"); return VK_SUCCESS; }
static VkResult VKAPI_CALL begin(VkCommandBuffer, const VkCommandBufferBeginInfo *) { return VK_SUCCESS; }
static VkResult VKAPI_CALL end(VkCommandBuffer) { return VK_SUCCESS; }
static void VKAPI_CALL barrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const VkBufferMemoryBarrier *, uint32_t, const VkImageMemoryBarrier *) {}
static void VKAPI_CALL copy(VkCommandBuffer, VkImage, VkImageLayout, VkImage d, VkImageLayout, uint32_t, const VkImageCopy *) { dstImage = (uint64_t)d; }
static VkResult VKAPI_CALL submit(VkQueue, uint32_t, const VkSubmitInfo *, VkFence) {
    std::lock_guard<std::mutex> l(M);
    const Buf &b = bufs[images[dstImage]];
    CHECK(!b.queued, "wrote a buffer waiting for the compositor");
    CHECK(!b.shown, "wrote the buffer on screen");
    CHECK(b.scanUntil <= now(), "wrote a buffer still being scanned out");
    gpuDone = now() + 100'000; return VK_SUCCESS;
}
static VkResult VKAPI_CALL mkFence(VkDevice, const VkFenceCreateInfo *, const VkAllocationCallbacks *, VkFence *f) { *f = (VkFence)1; return VK_SUCCESS; }
static void VKAPI_CALL rmFence(VkDevice, VkFence, const VkAllocationCallbacks *) {}
static VkResult VKAPI_CALL waitF(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t) { while (now() < gpuDone) std::this_thread::yield(); return VK_SUCCESS; }
static VkResult VKAPI_CALL resetF(VkDevice, uint32_t, const VkFence *) { return VK_SUCCESS; }
static VkResult VKAPI_CALL idle(VkDevice) { return waitF(nullptr, 0, nullptr, 0, 0); }

int main() {
    VulkanSession vk{};
    vk.device = (VkDevice)1;
    vk.fn = {alloc, freeCb, resetCb, begin, end, barrier, copy, submit, mkFence, rmFence, waitF, resetF, idle};
    std::thread sf(compositor);
    std::mt19937 rng(1);
    auto *win = (ANativeWindow *)1;
    AhbImage src{}; src.image = (VkImage)99999; src.extent = {1638, 756};
    SurfaceOutput out;
    std::vector<SurfaceOutput::Shown> shown;
    uint64_t posted = 0, skipped = 0, seen = 0, stale = 0; double lat = 0;

    auto frame = [&](bool chaos) {
        const int i = out.prepare(vk, src);
        const uint32_t ticket = out.generation();
        CHECK(i != SurfaceOutput::kFailed, "prepare failed");
        if (i == SurfaceOutput::kNoBuffer) { ++skipped; return; }
        if (chaos && rng() % 60 == 0) { out.destroy(vk); out.create(win, 2340, 1080, 120); }
        if (chaos && rng() % 30 == 0) { out.cancel(i, ticket); return; }
        if (chaos) until(now() + rng() % 3000 * 1000);
        if (out.present(i, ticket, now() - 1000)) ++posted; else ++stale;
        if (!everOff) CHECK(!out.dead(now()), "declared dead while the compositor is running");
        out.collect(shown);
        for (auto &s : shown) { ++seen; lat += (s.displayNs - s.postNs) / 1e6; CHECK(s.displayNs > s.postNs && s.latchNs >= s.postNs, "times out of order"); }
    };

    CHECK(out.create(win, 2340, 1080, 120), "create");
    // 1. one post per second refresh, like 60 fps on 120 Hz
    const int64_t t0 = now();
    for (int i = 0; i < 1500; ++i) { frame(false); until(t0 + (i + 1) * period * 2); }
    std::printf("steady:  posted %llu, skipped %llu, displayed %llu, post->screen %.2f ms at a %.1f ms refresh\n",
        (unsigned long long)posted, (unsigned long long)skipped, (unsigned long long)seen, lat / seen, period / 1e6);
    CHECK(skipped == 0, "steady state skipped frames"); CHECK(seen > posted * 9 / 10, "display times missing");
    CHECK(!out.dead(now()), "declared dead while working");
    // 1b. miss counting: a generous limit is never missed, an impossible one always, no limit is not counted
    for (int mode = 0; mode < 3; ++mode) {
        uint32_t aimed, missed; until(now() + 20'000'000); out.collect(shown); out.takeAimed(aimed, missed);
        for (int i = 0; i < 50; ++i) {
            const int b = out.prepare(vk, src);
            if (b >= 0) out.present(b, out.generation(), now(), mode == 0 ? now() + 500'000'000 : mode == 1 ? now() - 1 : 0);
            until(now() + 2 * period);
        }
        until(now() + 20'000'000); out.collect(shown); out.takeAimed(aimed, missed);
        CHECK(mode == 2 ? aimed == 0 : aimed >= 49, "on-time posts not counted");
        CHECK(missed == (mode == 1 ? aimed : 0), "misses counted wrongly");
    }
    // 2. posts faster than the display
    posted = skipped = seen = 0;
    for (int i = 0; i < 3000; ++i) frame(false);
    std::printf("flooded: posted %llu, skipped %llu, displayed %llu, superseded %d\n",
        (unsigned long long)posted, (unsigned long long)skipped, (unsigned long long)seen, dropped);
    // 2b. picture size change after a long run: a fresh ring must not inherit the old one's age
    until(now() + 1'600'000'000);
    for (int w : {1000, 1200, 1638}) { src.extent.width = w; for (int i = 0; i < 20; ++i) { frame(false); until(now() + 1'000'000); } until(now() + 1'600'000'000); }
    // 3. random surface loss, resize, cancel, screen off
    posted = skipped = seen = 0;
    for (int i = 0; i < 6000; ++i) {
        if (rng() % 150 == 0) src.extent.width = 1000 + rng() % 3 * 100;
        if (rng() % 400 == 0) { everOff = true; screenOff = !screenOff; }
        frame(true);
    }
    screenOff = false;
    std::printf("chaos:   posted %llu, skipped %llu, displayed %llu, surface changed before post %llu\n",
        (unsigned long long)posted, (unsigned long long)skipped, (unsigned long long)seen, (unsigned long long)stale);
    // 4. compositor that never answers
    out.destroy(vk); std::this_thread::sleep_for(std::chrono::milliseconds(100));
    screenOff = true; out.create(win, 2340, 1080, 120);
    for (int i = 0; i < 8; ++i) frame(false);
    CHECK(!out.dead(now()), "gave up too early");
    std::this_thread::sleep_for(std::chrono::milliseconds(1600));
    CHECK(out.dead(now()), "did not notice a dead path");
    out.destroy(vk);                       // callbacks still outstanding
    screenOff = false; std::this_thread::sleep_for(std::chrono::milliseconds(200));
    stopSf = true; sf.join();
    CHECK(cbDone == txWithCb, "callbacks lost");
    CHECK(fences.empty(), "fences leaked"); CHECK(liveImages == 0, "images leaked");
    std::printf("fences left open: %zu, images left: %d\n%s\n", fences.size(), liveImages, failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}

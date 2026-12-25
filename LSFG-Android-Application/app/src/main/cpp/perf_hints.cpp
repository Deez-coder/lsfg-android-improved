#include "perf_hints.hpp"

#include <android/log.h>
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>

#define PH_TAG "lsfg-vk-perf"
#define PH_LOGI(...) __android_log_print(ANDROID_LOG_INFO, PH_TAG, __VA_ARGS__)
#define PH_LOGW(...) __android_log_print(ANDROID_LOG_WARN, PH_TAG, __VA_ARGS__)

namespace lsfg_android {

namespace {

// ---- ADPF symbols (libandroid.so, API 33 unless noted) ----------------------
struct APerformanceHintManager;
struct APerformanceHintSession;
struct AWorkDuration;

using PFN_getManager = APerformanceHintManager *(*)();
using PFN_createSession = APerformanceHintSession *(*)(APerformanceHintManager *,
                                                       const int32_t *, size_t, int64_t);
using PFN_updateTarget = int (*)(APerformanceHintSession *, int64_t);
using PFN_reportActual = int (*)(APerformanceHintSession *, int64_t);
using PFN_closeSession = void (*)(APerformanceHintSession *);
// API 35
using PFN_reportActual2 = int (*)(APerformanceHintSession *, AWorkDuration *);
using PFN_wdCreate = AWorkDuration *(*)();
using PFN_wdRelease = void (*)(AWorkDuration *);
using PFN_wdSetI64 = void (*)(AWorkDuration *, int64_t);

struct Adpf {
    PFN_getManager getManager = nullptr;
    PFN_createSession createSession = nullptr;
    PFN_updateTarget updateTarget = nullptr;
    PFN_reportActual reportActual = nullptr;
    PFN_closeSession closeSession = nullptr;
    PFN_reportActual2 reportActual2 = nullptr;
    PFN_wdCreate wdCreate = nullptr;
    PFN_wdRelease wdRelease = nullptr;
    PFN_wdSetI64 wdSetTime = nullptr;
    PFN_wdSetI64 wdSetCpu = nullptr;
    PFN_wdSetI64 wdSetGpu = nullptr;
    APerformanceHintManager *manager = nullptr;
    bool resolved = false;
    bool usable = false;
};

Adpf &adpf() {
    static Adpf a;
    if (a.resolved) return a;
    a.resolved = true;
    void *lib = dlopen("libandroid.so", RTLD_NOW);
    if (lib == nullptr) return a;
    a.getManager = reinterpret_cast<PFN_getManager>(dlsym(lib, "APerformanceHint_getManager"));
    a.createSession = reinterpret_cast<PFN_createSession>(dlsym(lib, "APerformanceHint_createSession"));
    a.updateTarget = reinterpret_cast<PFN_updateTarget>(dlsym(lib, "APerformanceHint_updateTargetWorkDuration"));
    a.reportActual = reinterpret_cast<PFN_reportActual>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
    a.closeSession = reinterpret_cast<PFN_closeSession>(dlsym(lib, "APerformanceHint_closeSession"));
    a.reportActual2 = reinterpret_cast<PFN_reportActual2>(dlsym(lib, "APerformanceHint_reportActualWorkDuration2"));
    a.wdCreate = reinterpret_cast<PFN_wdCreate>(dlsym(lib, "AWorkDuration_create"));
    a.wdRelease = reinterpret_cast<PFN_wdRelease>(dlsym(lib, "AWorkDuration_release"));
    a.wdSetTime = reinterpret_cast<PFN_wdSetI64>(dlsym(lib, "AWorkDuration_setActualTotalDurationNanos"));
    a.wdSetCpu = reinterpret_cast<PFN_wdSetI64>(dlsym(lib, "AWorkDuration_setActualCpuDurationNanos"));
    a.wdSetGpu = reinterpret_cast<PFN_wdSetI64>(dlsym(lib, "AWorkDuration_setActualGpuDurationNanos"));
    a.usable = a.getManager && a.createSession && a.reportActual && a.closeSession;
    if (a.usable) a.manager = a.getManager();
    a.usable = a.usable && a.manager != nullptr;
    PH_LOGI("ADPF: usable=%d reportActual2=%d", (int)a.usable,
            (int)(a.reportActual2 && a.wdCreate && a.wdSetGpu));
    return a;
}

} // namespace

int32_t currentTid() {
    return static_cast<int32_t>(::syscall(SYS_gettid));
}

bool elevateCurrentThread() {
    // -8 == THREAD_PRIORITY_URGENT_DISPLAY. Apps may lower nice to this level
    // (RenderThread and Choreographer's thread do the same); fall back to -4
    // (THREAD_PRIORITY_DISPLAY) when the first attempt is refused.
    const int tid = currentTid();
    static const int kLevels[] = {-8, -4};
    for (int level : kLevels) {
        if (::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), level) == 0) {
            PH_LOGI("tid %d priority -> %d", tid, level);
            return true;
        }
    }
    PH_LOGW("tid %d: setpriority refused", tid);
    return false;
}

bool HintSession::open(const int32_t *tids, int count, int64_t targetNs) {
    close();
    Adpf &a = adpf();
    if (!a.usable || tids == nullptr || count <= 0 || targetNs <= 0) return false;
    auto *s = a.createSession(a.manager, tids, static_cast<size_t>(count), targetNs);
    if (s == nullptr) {
        PH_LOGW("ADPF createSession failed");
        return false;
    }
    session_ = s;
    lastTarget_ = targetNs;
    PH_LOGI("ADPF session open: %d threads, target %lld us", count, (long long)(targetNs / 1000));
    return true;
}

void HintSession::close() {
    if (session_ == nullptr) return;
    Adpf &a = adpf();
    if (a.closeSession) a.closeSession(static_cast<APerformanceHintSession *>(session_));
    session_ = nullptr;
    lastTarget_ = 0;
}

void HintSession::setTarget(int64_t targetNs) {
    if (session_ == nullptr || targetNs <= 0) return;
    // Avoid chattering: only forward changes larger than 5%.
    const int64_t diff = targetNs > lastTarget_ ? targetNs - lastTarget_ : lastTarget_ - targetNs;
    if (lastTarget_ > 0 && diff * 20 < lastTarget_) return;
    Adpf &a = adpf();
    if (a.updateTarget && a.updateTarget(static_cast<APerformanceHintSession *>(session_), targetNs) == 0) {
        lastTarget_ = targetNs;
    }
}

void HintSession::report(int64_t cpuNs, int64_t gpuNs, int64_t totalNs) {
    if (session_ == nullptr) return;
    Adpf &a = adpf();
    auto *s = static_cast<APerformanceHintSession *>(session_);
    if (gpuNs > 0 && a.reportActual2 && a.wdCreate && a.wdRelease &&
            a.wdSetTime && a.wdSetCpu && a.wdSetGpu) {
        AWorkDuration *wd = a.wdCreate();
        if (wd != nullptr) {
            a.wdSetTime(wd, totalNs > 0 ? totalNs : cpuNs + gpuNs);
            a.wdSetCpu(wd, cpuNs);
            a.wdSetGpu(wd, gpuNs);
            const int rc = a.reportActual2(s, wd);
            a.wdRelease(wd);
            if (rc == 0) return;
        }
    }
    a.reportActual(s, totalNs > 0 ? totalNs : cpuNs);
}

} // namespace lsfg_android

#pragma once

// Android scheduling helpers for the render threads.
//
//  * elevateCurrentThread(): raises the calling thread to display priority
//    (the same nice value android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY
//    uses). The capture -> compute -> present chain is latency critical and
//    runs next to a game that tends to saturate every big core; at default
//    priority the pacing sleeps wake late and the output jitters.
//
//  * HintSession: thin wrapper over the ADPF PerformanceHint NDK API
//    (API 33+, resolved with dlsym so minSdk 29 still links). Telling the
//    platform the target work duration lets the CPU/GPU governors boost ahead
//    of a deadline instead of reacting after a missed frame, which is what
//    keeps frame times flat under thermal pressure. Every entry point is a
//    no-op when the API is missing.

#include <cstdint>

namespace lsfg_android {

// Returns true when the priority was changed.
bool elevateCurrentThread();

// Kernel thread id of the caller.
int32_t currentTid();

class HintSession {
public:
    HintSession() = default;
    ~HintSession() { close(); }
    HintSession(const HintSession &) = delete;
    HintSession &operator=(const HintSession &) = delete;

    // Creates the session for the given threads. `targetNs` is the work
    // duration the platform should aim for per cycle. Returns false when ADPF
    // is unavailable (older Android, OEM without support).
    bool open(const int32_t *tids, int count, int64_t targetNs);
    void close();
    bool active() const { return session_ != nullptr; }

    // Per-cycle updates. `cpuNs` is the busy time of the cycle. `gpuNs` (0 =
    // unknown) is reported on Android 15+ so the governor can also see GPU load.
    void setTarget(int64_t targetNs);
    void report(int64_t cpuNs, int64_t gpuNs, int64_t totalNs);

private:
    void *session_ = nullptr;
    int64_t lastTarget_ = 0;
};

} // namespace lsfg_android

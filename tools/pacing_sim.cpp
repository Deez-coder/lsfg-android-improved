// Host-side simulation comparing the original LSFG-Android pacing loop with the
// pipelined PresentScheduler in app/src/main/cpp/frame_pacer.hpp.
//
// It does NOT model GPU behaviour. It models only the *timing* of: source frame
// arrival (with jitter), GPU work time (with jitter + spikes), the posting
// policy, and a display that shows the newest posted buffer at every refresh.
// The point is to measure what the pacing policy alone does to perceived
// smoothness, using the same scheduler code that ships in the app.
//
// Build:  zig c++ -O2 -std=c++17 -I../LSFG-Android-Application/app/src/main/cpp pacing_sim.cpp -o pacing_sim
// Run:    pacing_sim [--csv]

#include "frame_pacer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <vector>

using namespace lsfg_android;

namespace {

constexpr double MS = 1e6;

struct Scenario {
    const char *name;
    double srcFps;       // game frame rate delivered by capture (unique frames)
    double refreshHz;    // display refresh
    int totalMult;       // user-facing multiplier (2x => 1 generated + real)
    double workMs;       // mean GPU work (copy + framegen + sync)
    double workJitter;   // relative sigma of work
    double arrivalJitterMs;
    double spikeProb;    // probability a frame's work is multiplied (thermal/game contention)
    double spikeMult;
    int queueDepth;
    // Phone-like capture model: timestamps sit on display ticks, the callback comes
    // capLatMs later and now and then (tailProb) much later.
    bool phone = false;
    double capLatMs = 5.0;
    double tailProb = 0.0;
    double tailMs = 0.0;
    double tickSlipProb = 0.0;   // game frame shown one tick late
};

struct Post {
    double t;            // time the buffer was queued to the consumer (ns)
    double content;      // content timestamp the buffer shows (ns, source time domain)
    bool shown = false;
};

struct Metrics {
    double meanLatencyMs = 0, p99LatencyMs = 0;
    double jitterStdMs = 0;        // stddev of (displayTime - contentTime) after de-meaning
    double p99DevMs = 0;           // 99th percentile |error|
    double repeatPct = 0;          // ticks where content did not advance
    double backwardsPct = 0;       // ticks where content went backwards
    double droppedPostsPct = 0;    // posts never reaching the screen
    double outFps = 0;
    double postGapStdMs = 0;
    double evenPct = 0;            // shown intervals equal to the most common one       // spread of consecutive post intervals
    int sourceDropped = 0;
};

struct Frame {
    double ts;       // source (capture) timestamp
    double arrival;  // time it hits the native queue
};

std::vector<Frame> makeSource(const Scenario &s, std::mt19937 &rng, int n) {
    std::normal_distribution<double> gj(0.0, 0.4 * MS);
    std::normal_distribution<double> aj(0.0, s.arrivalJitterMs * MS);
    const double I = 1e9 / s.srcFps;
    std::vector<Frame> v;
    v.reserve(n);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        double ts = i * I + gj(rng);
        double a = ts + 5.0 * MS + std::fabs(aj(rng));
        if (s.phone) {
            const double P = 1e9 / s.refreshHz;
            ts = std::ceil(i * I / P - 1e-6) * P + (u(rng) < s.tickSlipProb ? P : 0.0);
            a = ts + s.capLatMs * MS + std::fabs(aj(rng)) + (u(rng) < s.tailProb ? s.tailMs * MS : 0.0);
        }
        v.push_back({ts, a});
    }
    // arrivals must be non-decreasing (single capture thread)
    for (size_t i = 1; i < v.size(); ++i) v[i].arrival = std::max(v[i].arrival, v[i - 1].arrival + 1000);
    return v;
}

double workFor(const Scenario &s, std::mt19937 &rng) {
    std::lognormal_distribution<double> ln(0.0, s.workJitter);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double w = s.workMs * ln(rng);
    if (u(rng) < s.spikeProb) w *= s.spikeMult;
    return w * MS;
}

Metrics evaluate(const Scenario &s, std::vector<Post> &posts, double tStart, double tEnd, int sourceDropped) {
    Metrics m;
    m.sourceDropped = sourceDropped;
    std::sort(posts.begin(), posts.end(), [](const Post &a, const Post &b) { return a.t < b.t; });
    const double P = 1e9 / s.refreshHz;
    const double consumerLead = 1.0 * MS;  // buffer must be queued this long before the tick
    std::vector<double> err;
    std::vector<double> lat;
    size_t pi = 0;
    int latest = -1;
    int repeats = 0, backwards = 0, ticks = 0;
    double lastContent = -1e18;
    std::vector<int> hold(64, 0);
    int held = 0, holds = 0;
    for (double tick = std::ceil(tStart / P) * P; tick < tEnd; tick += P) {
        while (pi < posts.size() && posts[pi].t + consumerLead <= tick) {
            latest = static_cast<int>(pi);
            ++pi;
        }
        if (latest < 0) continue;
        // Count posts overwritten by a newer one before ever being shown.
        posts[latest].shown = true;
        const double c = posts[latest].content;
        ++ticks;
        if (c != lastContent) { if (held > 0) { ++hold[std::min(held, 63)]; ++holds; } held = 0; }
        ++held;
        if (c == lastContent) ++repeats;
        else if (c < lastContent) ++backwards;
        lastContent = c;
        err.push_back(tick - c);
        lat.push_back(tick - c);
    }
    if (err.empty()) return m;
    if (holds > 0) m.evenPct = 100.0 * *std::max_element(hold.begin(), hold.end()) / holds;
    double mean = 0;
    for (double e : err) mean += e;
    mean /= err.size();
    // Linearly detrend (display clock vs content clock may drift if the game is
    // slower than the output expects); judder is deviation from the trend.
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    const size_t N = err.size();
    for (size_t i = 0; i < N; ++i) {
        sx += i; sy += err[i]; sxx += double(i) * i; sxy += double(i) * err[i];
    }
    const double den = N * sxx - sx * sx;
    const double slope = den != 0 ? (N * sxy - sx * sy) / den : 0.0;
    const double icpt = (sy - slope * sx) / N;
    double var = 0;
    std::vector<double> dev;
    for (size_t i = 0; i < N; ++i) {
        const double r = err[i] - (icpt + slope * i);
        var += r * r;
        dev.push_back(std::fabs(r));
    }
    std::sort(dev.begin(), dev.end());
    std::sort(lat.begin(), lat.end());
    m.jitterStdMs = std::sqrt(var / N) / MS;
    m.p99DevMs = dev[size_t(0.99 * (dev.size() - 1))] / MS;
    m.meanLatencyMs = mean / MS;
    m.p99LatencyMs = lat[size_t(0.99 * (lat.size() - 1))] / MS;
    m.repeatPct = 100.0 * repeats / std::max(1, ticks);
    m.backwardsPct = 100.0 * backwards / std::max(1, ticks);
    int shown = 0;
    for (auto &p : posts) shown += p.shown ? 1 : 0;
    m.droppedPostsPct = 100.0 * (posts.size() - shown) / std::max<size_t>(1, posts.size());
    m.outFps = posts.size() / ((tEnd - tStart) / 1e9);
    std::vector<double> gaps;
    for (size_t i = 1; i < posts.size(); ++i) gaps.push_back((posts[i].t - posts[i - 1].t) / MS);
    if (!gaps.empty()) {
        double gm = 0;
        for (double g : gaps) gm += g;
        gm /= gaps.size();
        double gv = 0;
        for (double g : gaps) gv += (g - gm) * (g - gm);
        m.postGapStdMs = std::sqrt(gv / gaps.size());
    }
    return m;
}

// ---- original pacing loop (faithful to lsfg_render_loop.cpp workerThread) ------
Metrics runLegacy(const Scenario &s, const std::vector<Frame> &src, std::mt19937 &rng) {
    const double P = 1e9 / s.refreshHz;
    const double slack = 2.0 * MS;
    const int gens = s.totalMult - 1;
    const int n = gens + 1;

    std::deque<Frame> pending;
    size_t nextArr = 0;
    double tFree = 0.0;
    double prevTs = -1;
    double ema = 0;
    bool emaInit = false;
    int consecutiveOutliers = 0;
    double lastIntervalEstimate = 1e9 / s.srcFps;
    std::vector<Post> posts;
    int dropped = 0;
    double prevContentTs = src.empty() ? 0 : src[0].ts;

    auto admit = [&](double upTo) {
        while (nextArr < src.size() && src[nextArr].arrival <= upTo) {
            pending.push_back(src[nextArr]);
            if ((int)pending.size() > s.queueDepth) {
                pending.pop_front();
                ++dropped;
            }
            ++nextArr;
        }
    };

    auto vsyncAligned = [&](double deadline, double lastPosted, double slotBudget) {
        const double minSep = P - slack;
        if (slotBudget < minSep) return deadline;
        const double earliest = lastPosted + P - slack;
        return std::max(deadline, earliest);
    };

    double firstArr = src.empty() ? 0 : src[0].arrival;
    double tEnd = 0;
    while (true) {
        admit(tFree);
        if (pending.empty()) {
            if (nextArr >= src.size()) break;
            admit(src[nextArr].arrival);
            tFree = std::max(tFree, src[nextArr - 1].arrival);
        }
        Frame f = pending.front();
        pending.pop_front();
        const double start = std::max(tFree, f.arrival);
        const double work = workFor(s, rng);
        double now = start + work;

        double raw = 0;
        const bool haveDelta = prevTs >= 0 && f.ts > prevTs;
        if (haveDelta) raw = std::max(f.ts - prevTs, 8.0 * MS);
        if (haveDelta) {
            if (!emaInit) { ema = raw; emaInit = true; }
            else {
                const bool outlier = raw > 4.0 * ema || raw * 4.0 < ema;
                if (outlier) { if (++consecutiveOutliers >= 3) { ema = raw; consecutiveOutliers = 0; } }
                else { ema = 0.125 * raw + 0.875 * ema; consecutiveOutliers = 0; }
            }
            double dynMax = 2.0 * ema;
            if (raw > dynMax) raw = dynMax;
            lastIntervalEstimate = raw;
        }
        prevTs = f.ts;

        const double interval = haveDelta ? lastIntervalEstimate : 1e9 / s.srcFps;
        double remaining = std::max(0.0, interval - (now - start));
        const double step = remaining / n;
        double deadline = now;
        double cur = now;
        double lastPosted = now;
        // content timing of generated frames: between previous and current frame
        const double c0 = prevContentTs;
        const double c1 = f.ts;
        for (int g = 0; g < gens; ++g) {
            posts.push_back({cur, c0 + (c1 - c0) * (g + 1) / double(n)});
            lastPosted = cur;
            deadline += step;
            if (step > 0) {
                deadline = vsyncAligned(deadline, lastPosted, step);
                cur = std::max(cur, deadline);
            }
        }
        if (step > 0) {
            const double d = vsyncAligned(cur, lastPosted, step);
            cur = std::max(cur, d);
        }
        posts.push_back({cur, c1});
        prevContentTs = c1;
        tFree = cur;
        tEnd = cur;
    }
    // Skip warm-up and tail.
    const double t0 = firstArr + 1.0e9;
    std::vector<Post> trimmed;
    for (auto &p : posts) if (p.t > t0 && p.t < tEnd - 0.5e9) trimmed.push_back(p);
    return evaluate(s, trimmed, t0, tEnd - 0.5e9, dropped);
}

// ---- pipelined scheduler (compute thread + presenter thread) -----------------
Metrics runPipelined(const Scenario &s, const std::vector<Frame> &src, std::mt19937 &rng, int snapMode,
                     bool lock = true, double pct = 0.85, double leadMs = 2.0,
                     double tickOffset = 0.0, std::vector<Post> *raw = nullptr) {
    const bool snapToVsync = snapMode == 2;
    const double P = 1e9 / s.refreshHz;
    const int gens = s.totalMult - 1;
    const int n = gens + 1;

    PresentScheduler sched;
    sched.reset();
    PresentScheduler::Tunables tun;
    tun.vsyncLeadNs = int64_t(leadMs * MS);
    tun.cycleLock = lock;
    tun.lockMissLate = std::clamp(1.0 - pct, 0.05, 0.25);
    tun.lockMissEarly = 0.4 * tun.lockMissLate;
    tun.snapMode = snapMode;
    tun.delayMode = std::getenv("SIM_DELAYMODE") ? std::atoi(std::getenv("SIM_DELAYMODE")) : 1;
    tun.delayPercentile = std::getenv("SIM_PCT") ? std::atof(std::getenv("SIM_PCT")) : pct;
    sched.setTunables(tun);
    sched.setDisplay(int64_t(P), int64_t(tickOffset));

    std::deque<Frame> pending;
    size_t nextArr = 0;
    double computeFree = 0.0;
    double gensDoneOfPrev = 0.0;      // time the previous cycle's last generated post happened
    double cycleDoneOfPrev2 = 0.0;    // time cycle k-2 finished posting
    double cycleDoneOfPrev1 = 0.0;
    double prevTs = -1;
    double ema = 0;
    bool emaInit = false;
    int consecutiveOutliers = 0;
    double lastIntervalEstimate = 1e9 / s.srcFps;
    std::vector<Post> posts;
    int dropped = 0;
    double prevContentTs = src.empty() ? 0 : src[0].ts;
    double presenterFree = 0.0;
    std::normal_distribution<double> timerJitter(120e3, 60e3);  // wake latency of an elevated thread

    auto admit = [&](double upTo) {
        while (nextArr < src.size() && src[nextArr].arrival <= upTo) {
            pending.push_back(src[nextArr]);
            if ((int)pending.size() > s.queueDepth) {
                pending.pop_front();
                ++dropped;
            }
            ++nextArr;
        }
    };

    double firstArr = src.empty() ? 0 : src[0].arrival;
    double tEnd = 0;
    int dbgCount = 0; const int dbgFrom = std::getenv("SIM_FROM") ? std::atoi(std::getenv("SIM_FROM")) : 100; const int dbgTo = dbgFrom + 45;
    while (true) {
        const double gate = std::max(gensDoneOfPrev, cycleDoneOfPrev2);
        double start = std::max(computeFree, gate);
        admit(start);
        if (pending.empty()) {
            if (nextArr >= src.size()) break;
            admit(src[nextArr].arrival);
            start = std::max(start, src[nextArr - 1].arrival);
            // re-admit anything that arrived while waiting
            admit(start);
        }
        while (pending.size() > 1 &&
               PresentScheduler::isStale(int64_t(std::max(start, pending.front().arrival) - pending.front().arrival),
                                         int64_t(lastIntervalEstimate))) {
            pending.pop_front();
            ++dropped;
        }
        Frame f = pending.front();
        pending.pop_front();
        const double unblocked = std::max(computeFree, f.arrival);
        start = std::max(start, f.arrival);
        const double gateDelay = std::max(0.0, start - unblocked);
        const double work = workFor(s, rng);
        const double ready = start + work;
        computeFree = ready;

        double raw = 0;
        const bool haveDelta = prevTs >= 0 && f.ts > prevTs;
        if (haveDelta) raw = std::max(f.ts - prevTs, 8.0 * MS);
        if (haveDelta) {
            if (!emaInit) { ema = raw; emaInit = true; }
            else {
                const bool outlier = raw > 4.0 * ema || raw * 4.0 < ema;
                if (outlier) { if (++consecutiveOutliers >= 3) { ema = raw; consecutiveOutliers = 0; } }
                else { ema = 0.125 * raw + 0.875 * ema; consecutiveOutliers = 0; }
            }
            double dynMax = 2.0 * ema;
            if (raw > dynMax) raw = dynMax;
            lastIntervalEstimate = raw;
        }
        const double interval = haveDelta ? lastIntervalEstimate : 1e9 / s.srcFps;
        prevTs = f.ts;

        // Use ema for the scheduler (smoother than the instantaneous delta).
        const int64_t sched_interval = int64_t(emaInit ? ema : interval);
        PacerPlan plan = sched.plan(int64_t(f.arrival), int64_t(start), int64_t(ready), sched_interval, n);

        if (std::getenv("SIM_DEBUG") && snapToVsync && dbgCount++ < dbgTo && dbgCount > dbgFrom) {
            std::fprintf(stderr, "k=%d arr=%.1f start=%.1f gate=%.1f ready=%.1f D=%.1f late=%d thin=%d resync=%d cnt=%d posts:",
                         dbgCount, f.arrival/MS, start/MS, gateDelay/MS, ready/MS, sched.playoutDelayNs()/MS,
                         plan.late, plan.thinned, plan.resynced, plan.count);
            for (int i = 0; i < plan.count; ++i) std::fprintf(stderr, " %.2f(%d)", plan.at[i]/MS, plan.srcIndex[i]);
            std::fprintf(stderr, "\n");
        }
        const double c0 = prevContentTs;
        const double c1 = f.ts;
        double lastGen = ready, last = ready;
        for (int i = 0; i < plan.count; ++i) {
            double at = std::max<double>(plan.at[i], presenterFree);
            at += std::max(0.0, timerJitter(rng));
            presenterFree = at;
            const int idx = plan.srcIndex[i];
            const double content = (idx == n - 1) ? c1 : c0 + (c1 - c0) * (idx + 1) / double(n);
            posts.push_back({at, content});
            last = at;
            if (idx != n - 1) lastGen = at;
        }
        prevContentTs = c1;
        gensDoneOfPrev = lastGen;
        cycleDoneOfPrev2 = cycleDoneOfPrev1;
        cycleDoneOfPrev1 = last;
        tEnd = last;
    }
    const double t0 = firstArr + 1.0e9;
    std::vector<Post> trimmed;
    for (auto &p : posts) if (p.t > t0 && p.t < tEnd - 0.5e9) trimmed.push_back(p);
    if (raw != nullptr) *raw = trimmed;
    return evaluate(s, trimmed, t0, tEnd - 0.5e9, dropped);
}

void printRow(const char *label, const Metrics &m) {
    std::printf("  %-22s lat=%6.1fms p99lat=%6.1f jitter=%5.2fms p99dev=%5.2f repeat=%5.1f%% back=%4.1f%% lost=%5.1f%% out=%6.1ffps gapStd=%5.2f even=%5.1f%% srcDrop=%d\n",
                label, m.meanLatencyMs, m.p99LatencyMs, m.jitterStdMs, m.p99DevMs, m.repeatPct,
                m.backwardsPct, m.droppedPostsPct, m.outFps, m.postGapStdMs, m.evenPct, m.sourceDropped);
}

} // namespace

int main(int argc, char **argv) {
    const bool csv = argc > 1 && std::strcmp(argv[1], "--csv") == 0;
    const std::vector<Scenario> scenarios = {
        // name,                          fps, Hz,  mult, work, wj,  aj,  spikeP, spikeX, depth
        {"60fps->120Hz x2 light load",     60, 120, 2, 4.0, 0.15, 1.0, 0.00, 1.0, 4},
        {"60fps->120Hz x2 med load",       60, 120, 2, 8.0, 0.20, 1.5, 0.02, 2.0, 4},
        {"60fps->120Hz x2 heavy (13ms)",   60, 120, 2, 13.0, 0.20, 1.5, 0.02, 1.8, 4},
        {"60fps->120Hz x3 med load",       60, 120, 3, 8.0, 0.20, 1.5, 0.02, 2.0, 4},
        {"45fps->120Hz x2",                45, 120, 2, 7.0, 0.20, 1.5, 0.02, 2.0, 4},
        {"30fps->120Hz x4",                30, 120, 4, 9.0, 0.20, 1.5, 0.02, 2.0, 4},
        {"30fps->60Hz x2",                 30,  60, 2, 7.0, 0.20, 1.5, 0.02, 2.0, 4},
        {"60fps->60Hz x2 (cap)",           60,  60, 2, 7.0, 0.20, 1.5, 0.02, 2.0, 4},
        {"60fps->90Hz x2",                 60,  90, 2, 7.0, 0.20, 1.5, 0.02, 2.0, 4},
        {"40fps->120Hz x3 arrival jitter", 40, 120, 3, 8.0, 0.20, 3.0, 0.03, 2.0, 4},
        {"30fps->120Hz x3 heavy GPU-contended", 30, 120, 3, 14.0, 0.35, 1.5, 0.15, 1.8, 4},
        {"30fps->120Hz x2 heavy GPU-contended", 30, 120, 2, 10.0, 0.35, 1.5, 0.15, 1.8, 4},
    };
    std::mt19937 rng(1234);
    if (csv) std::printf("scenario,impl,latMs,p99LatMs,jitterStdMs,p99DevMs,repeatPct,backPct,lostPct,outFps,gapStdMs,srcDrop\n");
    for (const auto &s : scenarios) {
        std::mt19937 r1(42), r2(42), r3(42);
        auto src = makeSource(s, rng, 2400);
        auto a = runLegacy(s, src, r1);
        auto b = runPipelined(s, src, r2, 1);
        auto c = runPipelined(s, src, r3, 2);
        if (csv) {
            auto row = [&](const char *impl, const Metrics &m) {
                std::printf("%s,%s,%.2f,%.2f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%.3f,%d\n", s.name, impl,
                            m.meanLatencyMs, m.p99LatencyMs, m.jitterStdMs, m.p99DevMs, m.repeatPct,
                            m.backwardsPct, m.droppedPostsPct, m.outFps, m.postGapStdMs, m.sourceDropped);
            };
            row("legacy", a); row("pipelined", b); row("pipelined+snap", c);
        } else {
            std::printf("\n%s\n", s.name);
            printRow("legacy (original)", a);
            printRow("pipelined (auto snap)", b);
            printRow("pipelined (always snap)", c);
        }
    }
    if (!csv) {
        std::printf("\n===== phone-like capture (S24 Ultra logs), tick lock off vs on =====\n");
        std::vector<Scenario> phone;
        for (double w : {5.0, 7.0, 8.5, 10.0, 11.5, 13.0, 14.5})
            for (double fps : {30.0, 29.95}) {
                Scenario s{"phone 30->60 on 120Hz", fps, 120, 2, w, 0.06, 0.4, 0.02, 1.5, 2};
                s.phone = true; s.capLatMs = 1.0; s.tailProb = 0.03; s.tailMs = 7.0; s.tickSlipProb = 0.02;
                phone.push_back(s);
            }
        for (const auto &s : phone) {
            std::mt19937 r0(7);
            const auto src = makeSource(s, r0, 6000);
            std::printf("\n%s fps=%.2f work=%.1f\n", s.name, s.srcFps, s.workMs);
            for (double pct : {0.70, 0.85}) for (bool lock : {false, true}) {
                std::mt19937 r(42);
                char l[64]; std::snprintf(l, sizeof l, "p%.0f %s", pct * 100, lock ? "LOCK" : "old");
                printRow(l, runPipelined(s, src, r, 1, lock, pct, 1.5));
            }
        }
        // Output paths. The compositor latches at `off` after the app's draw tick (unknown on a real
        // phone, so scan it). TextureView: a post waits for the next draw tick, the redraw takes
        // ~4 ms, then the next latch. Direct: the next latch after the post. Latency = content to
        // latch; the scan-out that follows is the same for both.
        std::printf("\n===== output path model, 30->60 on 120 Hz, Low latency =====\n");
        std::printf("%-6s %-8s %26s %26s %26s\n", "work", "offset", "TextureView", "direct, app tick", "direct, learned latch");
        for (double w : {5.0, 8.0, 10.0, 12.0}) for (double off : {1.0, 3.0, 5.0, 7.0}) {
            Scenario s = phone[0];
            s.workMs = w;
            const double P = 1e9 / 120.0;
            std::mt19937 r0(7);
            const auto src = makeSource(s, r0, 6000);
            const auto latchAfter = [&](double t) { return std::ceil((t - off * MS) / P) * P + off * MS; };
            std::printf("%-6.1f %-8.1f", w, off);
            for (int path = 0; path < 3; ++path) {
                std::mt19937 r(42);
                std::vector<Post> raw;
                const double copy = path == 0 ? 0.0 : 0.8;
                runPipelined(s, src, r, 1, true, 0.70, 2.0 + copy, path == 2 ? off * MS : 0.0, &raw);
                double sum = 0; int same = 0; double prev = -1;
                for (const auto &p : raw) {
                    const double l = path == 0 ? latchAfter(std::ceil(p.t / P) * P + 4.0 * MS) : latchAfter(p.t);
                    sum += l - p.content;
                    if (prev >= 0 && std::fabs(l - prev - 2 * P) < 1e5) ++same;
                    prev = l;
                }
                std::printf("   %6.1f ms  even %5.1f%%", sum / raw.size() / MS, 100.0 * same / (raw.size() - 1));
            }
            std::printf("\n");
        }
        std::printf("\n===== regression: original scenarios, lock off vs on =====\n");
        for (const auto &s : scenarios) {
            std::mt19937 r0(1234);
            const auto src = makeSource(s, r0, 2400);
            std::mt19937 r1(42), r2(42);
            std::printf("\n%s\n", s.name);
            printRow("old", runPipelined(s, src, r1, 1, false));
            printRow("LOCK", runPipelined(s, src, r2, 1, true));
        }
    }
    return 0;
}

#pragma once

// Presentation scheduler for the interpolated output stream.
//
// Pure logic, header-only, no Android / Vulkan dependencies, so the same code
// that runs in the render loop is exercised by tools/pacing_sim.cpp on a
// desktop machine.
//
// Why this exists
// ---------------
// The original pacer sleeps *inside* the compute loop: after the GPU finishes a
// frame pair it squeezes the remaining time budget (captureInterval - work)
// into evenly spaced steps starting "now". Posts therefore sit at
//     t = work, work + s, work + 2s ...   with s = (I - work) / n
// which makes the gap between the last post of one cycle and the first post of
// the next equal to (work + s) instead of s. At 2x that is e.g. 4.3 ms / 12.3 ms
// alternating - visible judder even though the average rate is right - and the
// pattern changes every time the GPU time `work` changes.
//
// This scheduler instead
//   * runs a small phase-locked loop on the *arrival* time of source frames so
//     capture-thread jitter does not reach the output,
//   * keeps a jitter-buffer style playout delay D (smoothed work time + a
//     deviation margin) so every cycle starts at (idealArrival + D),
//   * spaces the posts of a cycle uniformly across the source interval,
//   * optionally snaps posts to display refresh ticks (one post per tick, never
//     two buffers fighting for the same tick) and thins the generated frames if
//     the requested output rate exceeds what the panel can show.
//
// All times are int64 nanoseconds on one monotonic clock.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace lsfg_android {

struct PacerPlan {
    // Number of posts actually scheduled (<= requested). `srcIndex[i]` is the
    // index (0..nOut-1) of the output frame to show at `at[i]`; nOut-1 is the
    // real (non-generated) frame.
    int count = 0;
    int srcIndex[16] = {};
    int64_t at[16] = {};
    bool late = false;       // compute missed its slot, playout slipped
    bool resynced = false;   // arrival clock was re-anchored
    bool thinned = false;    // fewer posts than requested (panel refresh bound)
};

class PresentScheduler {
public:
    static constexpr int kMaxPosts = 16;
    static constexpr int64_t kMaxBumpTicks = 1;  // a generated post displaced by more than this many ticks is dropped

    struct Tunables {
        double arrivalGain = 0.20;      // PLL proportional gain on arrival error
        double workAlpha = 0.125;       // EMA gain for playout delay estimate
        double devAlpha = 0.25;         // EMA gain for deviation estimate
        double devMargin = 2.0;         // legacy estimator: D = mean + devMargin * dev
        // Delay estimator. 0 = mean + devMargin*dev (first version: one GPU spike inflates the
        // deviation and the delay stays high for dozens of frames - measured 38 ms on a
        // GPU-contended 30 fps game). 1 = percentile of the last kWindow lateness samples:
        // the delay covers `delayPercentile` of frames and the rest simply slip, which costs
        // one uneven interval instead of a permanently deeper buffer.
        int delayMode = 1;
        double delayPercentile = 0.85;
        int64_t percentileMarginNs = 500'000;
        // Never buffer more than this fraction of the source interval: beyond it the
        // pipeline is overloaded and extra delay only adds latency.
        double maxDelayIntervalFrac = 0.95;
        int64_t minDelayNs = 300'000;   // never plan tighter than this after ready
        int64_t maxDelayNs = 60'000'000;
        double resyncFrac = 1.5;        // |arrival error| > frac*interval => resync
        // How far before a display tick the buffer must be queued so the
        // consumer (UI thread / SurfaceFlinger) latches it for that tick.
        int64_t vsyncLeadNs = 2'000'000;
        // Tick snapping puts every post on its own display tick. It is perfect
        // when the post spacing is a whole number of refresh periods and the GPU
        // has slack (e.g. 30 fps x2 on 60 Hz: 0.35 ms jitter vs 7 ms), but it has
        // no slack when output == refresh and the GPU is busy: each late frame
        // then costs a whole tick (see tools/pacing_sim.cpp).
        //   0 = never, 1 = auto (aligned spacing AND playout delay < ~30% of the
        //   source interval, with hysteresis), 2 = whenever spacing is aligned.
        int snapMode = 1;
        // Lock whole cycles to the tick grid instead of rounding every post on its own. The old
        // per-post rounding let a late generated frame slip one tick while the real frame behind
        // it kept its tick: 25 ms / 8.3 ms alternation at 30 fps x2 on 120 Hz (measured: only
        // 34-49 % even intervals with the Low-latency preset). With the lock the cycle's start
        // tick is chosen once and moves only when the recent miss rate asks for it:
        //   more than lockMissLate of the last frames not ready in time -> later,
        //   at most lockMissEarly would have missed the previous tick    -> earlier.
        // lockMissEarly < lockMissLate is the hysteresis; one hiccup never moves the phase.
        bool cycleLock = true;
        double lockMissLate = 0.20;
        double lockMissEarly = 0.08;
    };

    PresentScheduler() = default;
    explicit PresentScheduler(const Tunables &t) : tun_(t) {}

    void reset() {
        haveClock_ = false;
        idealArrival_ = 0;
        meanLate_ = 0.0;
        devLate_ = 0.0;
        haveDelay_ = false;
        winCount_ = 0;
        winPos_ = 0;
        lastPostNs_ = 0;
        lastIntervalNs_ = 0;
        haveTick_ = false;
        lastTick_ = 0;
        shadowFree_ = 0;
        snapActive_ = false;
        haveBase_ = false;
        baseTick_ = 0;
        baseStep_ = 0;
        missCount_ = missPos_ = 0;
        lastArrivalNs_ = 0;
        lockShifts_ = 0;
    }

    // How often the locked cycle phase moved (diagnostics).
    uint64_t lockShifts() const { return lockShifts_; }

    void setTunables(const Tunables &t) { tun_ = t; }

    // Display refresh information. `periodNs <= 0` disables tick snapping.
    // `anyTickNs` is any vsync timestamp on the same clock (e.g. the last
    // Choreographer frame time); the grid is anyTick + k*period.
    void setDisplay(int64_t periodNs, int64_t anyTickNs) {
        if (periodNs != periodNs_) haveTick_ = false;
        // Convert the remembered tick index onto the (possibly shifted) grid so
        // slow phase updates do not look like a collision or a gap.
        if (haveTick_ && periodNs > 0 && tickRefNs_ != anyTickNs) {
            const int64_t lastTime = tickRefNs_ + lastTick_ * periodNs_;
            lastTick_ = static_cast<int64_t>(std::llround(
                static_cast<double>(lastTime - anyTickNs) / static_cast<double>(periodNs)));
        }
        if (periodNs != periodNs_) {
            haveBase_ = false;
        } else if (haveBase_ && periodNs > 0 && tickRefNs_ != anyTickNs) {
            const int64_t baseTime = tickRefNs_ + baseTick_ * periodNs_;
            baseTick_ = static_cast<int64_t>(std::llround(
                static_cast<double>(baseTime - anyTickNs) / static_cast<double>(periodNs)));
        }
        periodNs_ = periodNs;
        tickRefNs_ = anyTickNs;
    }

    // Current playout delay estimate (ns), exposed for diagnostics.
    int64_t playoutDelayNs() const { return static_cast<int64_t>(lastDelay_ > 0.0 ? lastDelay_ : currentDelay()); }

    // Build the posting plan for one source frame.
    //   arrivalNs  : when the source frame reached the native queue
    //   readyNs    : when the GPU work for this frame finished (outputs usable)
    //   startNs    : when the compute thread actually began this frame (after
    //                any wait for the presenter to release shared buffers)
    //   intervalNs : smoothed source interval (<=0 => unknown)
    //   nOut       : generated frames + 1 real frame (>=1)
    //
    // The playout delay is learned from an *ungated shadow timeline* (what
    // readiness would have been had the compute thread never had to wait for
    // the presenter). Using the real, gated readiness makes the delay feed back
    // on itself: a larger delay holds buffers longer, which delays the next
    // frame's compute, which looks like more lateness, which raises the delay.
    PacerPlan plan(int64_t arrivalNs, int64_t startNs, int64_t readyNs,
                   int64_t intervalNs, int nOut) {
        PacerPlan p;
        if (nOut < 1) nOut = 1;
        if (nOut > kMaxPosts) nOut = kMaxPosts;

        // Unknown cadence (first frame, no timestamps): show everything as soon
        // as it is ready, but keep a sane minimum spacing so buffers are not
        // collapsed by the consumer.
        if (intervalNs <= 0) {
            int64_t t = std::max(readyNs, lastPostNs_);
            for (int i = 0; i < nOut; ++i) {
                p.srcIndex[i] = i;
                p.at[i] = t;
            }
            p.count = nOut;
            lastPostNs_ = t;
            return p;
        }

        // --- 1. arrival PLL ------------------------------------------------
        if (!haveClock_) {
            idealArrival_ = arrivalNs;
            haveClock_ = true;
        } else {
            idealArrival_ += lastIntervalNs_ > 0 ? lastIntervalNs_ : intervalNs;
            const double err = static_cast<double>(arrivalNs - idealArrival_);
            if (std::fabs(err) > tun_.resyncFrac * static_cast<double>(intervalNs)) {
                idealArrival_ = arrivalNs;
                p.resynced = true;
            } else {
                idealArrival_ += static_cast<int64_t>(tun_.arrivalGain * err);
            }
        }
        lastIntervalNs_ = intervalNs;

        // --- 2. playout delay (jitter buffer) -------------------------------
        const int64_t workNs = std::max<int64_t>(0, readyNs - startNs);
        const int64_t shadowStart = std::max(arrivalNs, shadowFree_);
        shadowFree_ = shadowStart + workNs;
        const double lateness = static_cast<double>(shadowFree_ - idealArrival_);
        if (!haveDelay_) {
            meanLate_ = lateness;
            devLate_ = lateness * 0.25;
            haveDelay_ = true;
        } else {
            const double d = lateness - meanLate_;
            meanLate_ += tun_.workAlpha * d;
            devLate_ += tun_.devAlpha * (std::fabs(d) - devLate_);
        }
        lateWin_[winPos_] = static_cast<int64_t>(lateness);
        winPos_ = (winPos_ + 1) % kWindow;
        if (winCount_ < kWindow) ++winCount_;
        const double delay = std::min(currentDelay(),
            std::max(static_cast<double>(tun_.minDelayNs),
                     tun_.maxDelayIntervalFrac * static_cast<double>(intervalNs)));
        lastDelay_ = delay;

        // --- 3. choose which outputs to show --------------------------------
        int posts = nOut;
        if (periodNs_ > 0) {
            // A display can show at most one new buffer per refresh. Allow a
            // 15% tolerance so 59.94 vs 60 style mismatches do not thin.
            const int cap = std::max(1, static_cast<int>(
                std::floor(static_cast<double>(intervalNs) / static_cast<double>(periodNs_) + 0.15)));
            if (posts > cap) {
                posts = cap;
                p.thinned = true;
            }
        }
        // Spread the kept frames evenly; the real frame (nOut-1) is always kept.
        // Output k (0-based, k < nOut-1) is the interpolation at phase
        // (k+1)/nOut of the source interval.
        for (int j = 0; j < posts; ++j) {
            const double pos = static_cast<double>(j + 1) * static_cast<double>(nOut) /
                               static_cast<double>(posts);
            int idx = static_cast<int>(std::lround(pos)) - 1;
            idx = std::clamp(idx, 0, nOut - 1);
            if (j == posts - 1) idx = nOut - 1;
            if (j > 0 && idx <= p.srcIndex[j - 1]) idx = std::min(nOut - 1, p.srcIndex[j - 1] + 1);
            p.srcIndex[j] = idx;
        }

        // --- 4. times -------------------------------------------------------
        // Cycle start: playout delay after the smoothed arrival, but never
        // before the GPU is done and never on top of the previous cycle.
        const double stepD = static_cast<double>(intervalNs) / static_cast<double>(posts);
        int64_t t0 = idealArrival_ + static_cast<int64_t>(delay);
        if (t0 < readyNs) {
            t0 = readyNs;
            p.late = true;
        }
        // Unclamped start for tick assignment. Feeding the clamp below into the tick grid let the
        // schedule ratchet: with a source slightly faster than the panel can pair up (31.5 fps x2
        // on 60 Hz) each cycle started after the previous one's last tick, so no post ever looked
        // displaced, nothing was dropped and the delay grew without bound.
        const int64_t t0Free = t0;
        if (lastPostNs_ > 0) {
            const int64_t minT0 = lastPostNs_ + static_cast<int64_t>(stepD * 0.5);
            if (t0 < minT0) t0 = minT0;
        }

        bool snapNow = false;
        int64_t stepTicks = 0;
        if (periodNs_ > 0 && tun_.snapMode != 0) {
            const double r = stepD / static_cast<double>(periodNs_);
            const double k = std::round(r);
            const bool aligned = k >= 1.0 && std::fabs(r - k) <= 0.06 * k;
            const double load = delay / static_cast<double>(intervalNs);
            if (tun_.snapMode == 2) {
                snapNow = aligned;
            } else {
                // With two or more ticks per post there is a spare tick to absorb a late frame,
                // so snapping stays worthwhile at a higher load.
                const bool roomy = tun_.cycleLock && k >= 2.0;
                const double enter = roomy ? 0.50 : 0.30, leave = roomy ? 0.65 : 0.45;
                snapActive_ = snapActive_ ? (load <= leave) : (load < enter);
                snapNow = aligned && snapActive_;
            }
            stepTicks = static_cast<int64_t>(k);
        }
        if (!snapNow) haveTick_ = false;  // tick history is meaningless off-grid

        // One tick per post (output rate == refresh) has no spare tick to lock against.
        const bool lockCycle = snapNow && tun_.cycleLock && stepTicks >= 2;
        if (lockCycle) {
            // Readiness on the ungated shadow timeline, in (fractional) ticks.
            const double readyT = tickF(static_cast<double>(shadowFree_));
            const int64_t cycleTicks = stepTicks * posts;
            if (!haveBase_ || baseStep_ != cycleTicks || p.resynced) {
                baseTick_ = static_cast<int64_t>(std::ceil(readyT));
                missCount_ = missPos_ = 0;
            } else {
                // Advance by whole source cycles; more than one when captures were skipped.
                const double cycles = std::max(1.0, std::round(
                    static_cast<double>(arrivalNs - lastArrivalNs_) / static_cast<double>(intervalNs)));
                baseTick_ += static_cast<int64_t>(cycles) * cycleTicks;
            }
            missWin_[missPos_] = readyT - static_cast<double>(baseTick_);  // > 0: not ready in time
            missPos_ = (missPos_ + 1) % kMissWindow;
            if (missCount_ < kMissWindow) ++missCount_;
            const int64_t shift = lockShift();
            if (shift != 0) {
                baseTick_ += shift;
                for (int i = 0; i < missCount_; ++i) missWin_[i] -= static_cast<double>(shift);
                ++lockShifts_;
            }
            baseStep_ = stepTicks * posts;
            haveBase_ = true;
        } else {
            haveBase_ = false;
        }
        lastArrivalNs_ = arrivalNs;

        int64_t prev = lastPostNs_;
        int kept = 0;
        int srcKept[kMaxPosts];
        int64_t atKept[kMaxPosts];
        for (int j = 0; j < posts; ++j) {
            int64_t t = t0 + static_cast<int64_t>(stepD * static_cast<double>(j));
            if (snapNow) {
                // Tick-grid assignment. Desired tick = the one that would latch a
                // buffer queued at t. A collision with the previous post moves
                // this post one tick later; if that displaces it by more than one
                // tick it is dropped (p.count can become 0) instead of letting
                // the schedule ratchet away from real time.
                const int64_t desired = lockCycle ? baseTick_ + stepTicks * j
                    : tickIndex(t0Free + static_cast<int64_t>(stepD * static_cast<double>(j)));
                int64_t tk = desired;
                if (haveTick_ && tk <= lastTick_) {
                    const int64_t bump = lastTick_ + 1;
                    if (bump - desired > kMaxBumpTicks) {
                        p.thinned = true;
                        continue;  // drop this post; a real frame too when the source outruns the panel
                    }
                    tk = bump;
                }
                // Never queue before the GPU result exists.
                const int64_t earliest = tickIndexCeil(readyNs);
                if (tk < earliest) {
                    tk = earliest;
                    p.late = true;
                }
                lastTick_ = tk;
                haveTick_ = true;
                t = tickTime(tk);
            } else if (t < prev) {
                t = prev;
            }
            if (t < prev) t = prev;
            srcKept[kept] = p.srcIndex[j];
            atKept[kept] = t;
            ++kept;
            prev = t;
        }
        for (int j = 0; j < kept; ++j) {
            p.srcIndex[j] = srcKept[j];
            p.at[j] = atKept[j];
        }
        posts = kept;
        p.count = posts;
        lastPostNs_ = prev;
        return p;
    }

    int64_t lastPostNs() const { return lastPostNs_; }

    // Freshness policy. A standing queue (e.g. left behind by one GPU spike)
    // cannot drain on its own because supply equals demand, so it would pin the
    // latency high forever. A queued frame older than this is dropped in favour
    // of a newer one (the newest frame is never dropped).
    static bool isStale(int64_t ageNs, int64_t intervalNs) {
        const int64_t limit = std::max<int64_t>(intervalNs + intervalNs / 2, 24'000'000);
        return ageNs > limit;
    }

private:
    double currentDelay() const { return windowDelay(tun_.delayPercentile); }

    // Ticks to move the locked cycle phase by (0 = stay).
    int64_t lockShift() const {
        auto missesAt = [&](double offset, int lastN) {
            int m = 0;
            for (int i = 1; i <= lastN; ++i) {
                m += missWin_[(missPos_ - i + kMissWindow) % kMissWindow] > offset ? 1 : 0;
            }
            return m;
        };
        // A real change of the source phase (all of the last 4 frames late): follow at once.
        if (missCount_ >= 4 && missesAt(0.0, 4) == 4) {
            double least = 1e9;
            for (int i = 1; i <= 4; ++i) {
                least = std::min(least, missWin_[(missPos_ - i + kMissWindow) % kMissWindow]);
            }
            return static_cast<int64_t>(std::ceil(least));
        }
        // Clearly early (by more than a tick) several times in a row: the source clock runs
        // faster than the grid. Follow it without waiting for the whole window.
        if (missCount_ >= 6 && missesAt(-1.35, 6) == 0) return -1;
        if (missCount_ < kMissWindow) return 0;
        if (missesAt(0.0, kMissWindow) > tun_.lockMissLate * kMissWindow) return 1;
        if (missesAt(-1.0, kMissWindow) <= tun_.lockMissEarly * kMissWindow) return -1;
        return 0;
    }

    double tickF(double t) const {
        return (t + static_cast<double>(tun_.vsyncLeadNs) - static_cast<double>(tickRefNs_)) /
               static_cast<double>(periodNs_);
    }

    double windowDelay(double percentile) const {
        double d;
        if (tun_.delayMode == 1 && winCount_ >= 8) {
            int64_t tmp[kWindow];
            for (int i = 0; i < winCount_; ++i) tmp[i] = lateWin_[i];
            const int k = std::clamp(static_cast<int>(percentile * (winCount_ - 1) + 0.5),
                                     0, winCount_ - 1);
            std::nth_element(tmp, tmp + k, tmp + winCount_);
            d = static_cast<double>(tmp[k] + tun_.percentileMarginNs);
        } else {
            d = meanLate_ + tun_.devMargin * devLate_;
        }
        d = std::clamp(d, static_cast<double>(tun_.minDelayNs), static_cast<double>(tun_.maxDelayNs));
        return d;
    }

    // Index of the display tick that would latch a buffer queued at `t`
    // (queue `vsyncLeadNs` before the tick), rounding to the nearest tick.
    int64_t tickIndex(int64_t t) const {
        return static_cast<int64_t>(std::llround(
            static_cast<double>(t + tun_.vsyncLeadNs - tickRefNs_) /
            static_cast<double>(periodNs_)));
    }
    // Smallest tick whose queue time is >= t.
    int64_t tickIndexCeil(int64_t t) const {
        return static_cast<int64_t>(std::ceil(
            static_cast<double>(t + tun_.vsyncLeadNs - tickRefNs_) /
            static_cast<double>(periodNs_)));
    }
    int64_t tickTime(int64_t idx) const {
        return tickRefNs_ + idx * periodNs_ - tun_.vsyncLeadNs;
    }

    Tunables tun_{};
    int64_t periodNs_ = 0;
    int64_t tickRefNs_ = 0;

    bool haveClock_ = false;
    int64_t idealArrival_ = 0;
    int64_t lastIntervalNs_ = 0;
    bool haveDelay_ = false;
    double meanLate_ = 0.0;
    double devLate_ = 0.0;
    static constexpr int kWindow = 64;
    int64_t lateWin_[kWindow] = {};
    int winCount_ = 0;
    int winPos_ = 0;
    double lastDelay_ = 0.0;
    int64_t lastPostNs_ = 0;
    bool haveTick_ = false;
    int64_t lastTick_ = 0;
    int64_t shadowFree_ = 0;
    bool snapActive_ = false;
    bool haveBase_ = false;
    int64_t baseTick_ = 0;
    int64_t baseStep_ = 0;
    uint64_t lockShifts_ = 0;
    static constexpr int kMissWindow = 32;
    double missWin_[kMissWindow] = {};
    int missCount_ = 0;
    int missPos_ = 0;
    int64_t lastArrivalNs_ = 0;
};

// Where inside the refresh period SurfaceFlinger takes in new buffers, learned from the latch times
// it reports. Choreographer ticks mark when the APP should start drawing; the compositor latches at
// its own offset from that, which no public API tells. Posting just before the latch instead of just
// before the app tick saves the difference.
class LatchPhase {
public:
    void reset() { count_ = pos_ = 0; periodNs_ = 0; }

    void report(int64_t latchNs, int64_t tickNs, int64_t periodNs) {
        if (periodNs <= 0 || latchNs <= 0) return;
        if (periodNs_ > 0 && std::llabs(periodNs - periodNs_) * 20 > periodNs_) count_ = pos_ = 0;
        periodNs_ = periodNs;
        int64_t d = (latchNs - tickNs) % periodNs;
        if (d < 0) d += periodNs;
        off_[pos_] = d;
        pos_ = (pos_ + 1) % kN;
        if (count_ < kN) ++count_;
    }

    // Offset of the latch from a tick, in [0, period). Low percentile: a latch can run late (busy
    // compositor) but never early, and the early edge is the deadline that must be met.
    bool offset(int64_t &out) const {
        if (count_ < kMin) return false;
        // Circular: measure around the sample with the most neighbours within a sixth of a period.
        int best = -1, bestN = 0;
        for (int i = 0; i < count_; ++i) {
            int n = 0;
            for (int j = 0; j < count_; ++j) n += std::llabs(wrap(off_[j] - off_[i])) * 6 <= periodNs_ ? 1 : 0;
            if (n > bestN) { bestN = n; best = i; }
        }
        if (bestN * 3 < count_ * 2) return false;  // no stable phase
        int64_t rel[kN];
        int m = 0;
        for (int j = 0; j < count_; ++j) {
            const int64_t r = wrap(off_[j] - off_[best]);
            if (std::llabs(r) * 6 <= periodNs_) rel[m++] = r;
        }
        std::nth_element(rel, rel + m / 5, rel + m);
        int64_t o = (off_[best] + rel[m / 5]) % periodNs_;
        if (o < 0) o += periodNs_;
        out = o;
        return true;
    }

private:
    int64_t wrap(int64_t d) const {
        d %= periodNs_;
        if (d > periodNs_ / 2) d -= periodNs_;
        if (d < -periodNs_ / 2) d += periodNs_;
        return d;
    }
    static constexpr int kN = 48;
    static constexpr int kMin = 24;
    int64_t off_[kN] = {};
    int count_ = 0, pos_ = 0;
    int64_t periodNs_ = 0;
};

// Learns how long before the compositor's latch a frame must be posted.
//
// A miss costs a whole refresh, a needlessly early post costs a fraction of a millisecond, so this
// starts on the safe side, backs off quickly after misses and creeps down slowly. A value that was
// seen to miss is not tried again for a few minutes. Measured on an Android 16 emulator: 2 ms missed
// 33-40 % of the refreshes, 3 ms 1 %, 4 ms none; the edge is different on every device.
class LeadControl {
public:
    void reset() { *this = LeadControl(); }

    // Only for frames that were ready before their planned time: others say nothing about the lead.
    void report(uint32_t aimed, uint32_t missed) {
        aimed_ += aimed;
        missed_ += missed;
        sinceFail_ += aimed;
        if (missed_ >= 4 && missed_ * 20 >= aimed_) {        // 5 %
            failed_ = lead_;
            sinceFail_ = 0;
            lead_ = std::min(lead_ + kUp, kMax);
            aimed_ = missed_ = 0;
        } else if (aimed_ >= kWindow) {
            const int64_t next = lead_ - kDown;
            const bool known = failed_ > 0 && next <= failed_ && sinceFail_ < kForget;
            if (missed_ * 100 <= aimed_ && !known) lead_ = std::max(next, kMin);
            aimed_ = missed_ = 0;
        }
    }

    // `floorNs`: the user's own setting. Never more than 60 % of a refresh.
    int64_t leadNs(int64_t floorNs, int64_t periodNs) const {
        const int64_t v = std::max(lead_, floorNs);
        return periodNs > 0 ? std::min(v, std::max(floorNs, periodNs * 6 / 10)) : v;
    }

private:
    static constexpr int64_t kMin = 1'500'000, kMax = 7'000'000, kUp = 500'000, kDown = 250'000;
    static constexpr uint32_t kWindow = 240, kForget = 12'000;
    int64_t lead_ = 4'000'000, failed_ = 0;
    uint32_t aimed_ = 0, missed_ = 0, sinceFail_ = 0;
};

// Estimates the display refresh period / phase from a stream of vsync
// timestamps (Choreographer frame times). Robust against missed frames: a delta
// that is ~k periods long (k = 2,3,...) is folded back to one period.
class VsyncTracker {
public:
    void reset() {
        have_ = false;
        lastTs_ = 0;
        periodNs_ = 0;
        nominalNs_ = 0;
        histCount_ = 0;
        histPos_ = 0;
    }
    void setNominalPeriod(int64_t ns) { nominalNs_ = ns; }

    void report(int64_t ts) {
        if (!have_) {
            have_ = true;
            lastTs_ = ts;
            return;
        }
        const int64_t d = ts - lastTs_;
        lastTs_ = ts;
        if (d <= 0) return;
        // Keep the last kHist raw deltas. If most of them agree on one value, THAT is the real
        // refresh period, even when it is a multiple of the nominal one. The folding below was
        // written for missed frames (rare, irregular) and used to hide a panel that was really
        // running at half rate: Samsung's adaptive refresh dropped to 60 Hz while the nominal
        // (highest) mode was 120 Hz, so every 16.7 ms delta was "folded" back to 8.3 ms.
        if (d >= 2'000'000 && d <= 100'000'000) {
            hist_[histPos_] = d;
            histPos_ = (histPos_ + 1) % kHist;
            if (histCount_ < kHist) ++histCount_;
            if (histCount_ >= kHist) {
                int64_t tmp[kHist];
                for (int i = 0; i < kHist; ++i) tmp[i] = hist_[i];
                std::nth_element(tmp, tmp + kHist / 2, tmp + kHist);
                const int64_t med = tmp[kHist / 2];
                int agree = 0;
                for (int i = 0; i < kHist; ++i) {
                    if (std::fabs(static_cast<double>(hist_[i] - med)) <= 0.12 * static_cast<double>(med)) ++agree;
                }
                if (agree * 4 >= kHist * 3) {  // >= 75 % agree
                    periodNs_ = med;
                    return;
                }
            }
        }
        const int64_t ref = periodNs_ > 0 ? periodNs_ : nominalNs_;
        if (ref <= 0) {
            // No prior: take the first sane sample (2..40 ms).
            if (d >= 2'000'000 && d <= 40'000'000) periodNs_ = d;
            return;
        }
        const double ratio = static_cast<double>(d) / static_cast<double>(ref);
        const double k = std::round(ratio);
        if (k < 1.0 || k > 6.0) return;
        if (std::fabs(ratio - k) > 0.2 * k) return;  // not a multiple, ignore
        const double one = static_cast<double>(d) / k;
        if (periodNs_ <= 0) periodNs_ = static_cast<int64_t>(one);
        else periodNs_ += static_cast<int64_t>(0.05 * (one - static_cast<double>(periodNs_)));
    }

    int64_t periodNs() const { return periodNs_ > 0 ? periodNs_ : nominalNs_; }
    int64_t lastTickNs() const { return lastTs_; }
    bool valid() const { return have_ && periodNs() > 0; }

private:
    static constexpr int kHist = 32;
    int64_t hist_[kHist] = {};
    int histCount_ = 0;
    int histPos_ = 0;
    bool have_ = false;
    int64_t lastTs_ = 0;
    int64_t periodNs_ = 0;
    int64_t nominalNs_ = 0;
};

} // namespace lsfg_android

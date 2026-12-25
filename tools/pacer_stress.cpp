// Edge-case checks for PresentScheduler's tick lock. Exit code 0 = all passed.
// Build: zig c++ -O2 -std=c++17 -Isrc/LSFG-Android-Application/app/src/main/cpp src/tools/pacer_stress.cpp
#include "frame_pacer.hpp"
#include <cstdio>
#include <random>
using namespace lsfg_android;
int main(int argc, char **) {
    const bool lock = argc < 2;  // any argument: run with the lock off
    int fails = 0;
    long total = 0, skipped = 0;
    for (int seed = 0; seed < 400; ++seed) {
        std::mt19937_64 r(seed);
        auto u = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(r); };
        PresentScheduler s;
        PresentScheduler::Tunables t;
        t.vsyncLeadNs = 1'500'000;
        t.cycleLock = lock;
        t.lockMissLate = u(0.05, 0.25);
        t.lockMissEarly = 0.4 * t.lockMissLate;
        s.setTunables(t);
        double P = 8.32e6, now = 5e12 + u(0, 1e9), ts = now, I = 33.3e6, ema = I, free = 0, work = 9e6;
        const double phase = u(0, P);
        int64_t last = 0;
        double worst = 0, wI = 0, wP = 0, wW = 0;
        int wi = 0;
        int sinceChange = 0;
        double grid = 0;   // direct display: ticks move to the compositor's latch once that is known, or back
        for (int i = 0; i < 3000; ++i, ++sinceChange) {
            if (u(0, 1) < 0.004) { I = 1e9 / (u(0, 1) < .5 ? 30 : u(24, 62)); sinceChange = 0; }  // game fps change
            if (u(0, 1) < 0.002) { P = u(0, 1) < .5 ? 16.66e6 : 8.32e6; sinceChange = 0; }        // panel switch
            if (u(0, 1) < 0.003) { work = u(3e6, 14e6); sinceChange = 0; }
            if (u(0, 1) < 0.002) { grid = u(0, 1) < .3 ? 0 : u(0, P); sinceChange = 0; }
            double gap = I;
            if (u(0, 1) < 0.01) gap *= 2;                                                        // skipped capture
            if (u(0, 1) < 0.001) { gap = 2e9; sinceChange = 0; }                                 // pause
            ts += gap;
            ema = 0.2 * std::min(gap, 4 * ema) + 0.8 * ema;
            const double arr = ts + 1e6 + std::fabs(u(-1, 1)) * 5e5 + (u(0, 1) < .02 ? 8e6 : 0);
            const double start = std::max(arr, free), ready = start + work * u(.9, 1.15);
            free = ready;
            const double tick = std::floor((ready - phase) / P) * P + phase + u(-2e4, 2e4);       // jittery vsync feed
            s.setDisplay((int64_t)P, (int64_t)(tick + grid));
            const PacerPlan p = s.plan((int64_t)arr, (int64_t)start, (int64_t)ready, (int64_t)ema, 2);
            ++total;
            const bool real = p.count >= 1 && p.srcIndex[p.count - 1] == 1;
            bool ok = real || p.thinned;                                                         // real frame shown unless thinned
            skipped += real ? 0 : 1;
            // Skips are only legitimate when the source outruns the panel.
            if (!real && sinceChange > 80 && ema > 1.03 * P && ema / P < 1.7) ok = false;
            for (int j = 0; j < p.count; ++j) {
                if (p.at[j] < last) ok = false;                                                  // never backwards
                if (p.at[j] < (int64_t)ready - 60'000) ok = false;                               // never before the GPU is done
                last = p.at[j];
            }
            if (sinceChange > 80 && (last - ready) / ema > worst) { worst = (last - ready) / ema; wi = i; wI = I; wP = P; wW = work; }                 // no latency run-away
            if (!ok) { if (fails++ < 5) std::printf("FAIL seed %d frame %d count %d\n", seed, i, p.count); }
        }
        if (worst > 2.0) { if (fails++ < 10) std::printf("LATENCY seed %d worst %.2f intervals at %d: %.1f fps, panel %.0f Hz, work %.1f ms\n", seed, worst, wi, 1e9 / wI, 1e9 / wP, wW / 1e6); }
    }
    // LatchPhase: late latches, a phase next to the wrap point, a refresh change, no phase at all.
    for (int seed = 0; seed < 2000; ++seed) {
        std::mt19937_64 r(seed);
        auto u = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(r); };
        LatchPhase lp;
        double P = seed % 2 ? 8.33e6 : 16.67e6, off = seed % 3 ? u(0, P) : u(-3e5, 3e5);
        auto feed = [&](int n, bool noise) {
            for (int i = 0; i < n; ++i) {
                const double tick = 7e12 + i * 2 * P;
                const double late = noise ? u(0, P) : u(0, 4e5) + (u(0, 1) < .08 ? u(0, .7 * P) : 0);  // a busy compositor latches late, never early
                lp.report((int64_t)(tick + off + late + std::floor(u(-3, 3)) * P), (int64_t)(tick + u(-3e4, 3e4)), (int64_t)P);
            }
        };
        int64_t got = 0;
        feed(10, false);
        if (lp.offset(got)) { ++fails; std::printf("PHASE too early\n"); }
        feed(60, false);
        auto good = [&] {
            if (!lp.offset(got) || got < 0 || got >= (int64_t)P) return false;
            double e = std::fmod(got - off + 3.5 * P, P) - 0.5 * P;
            return e > -1.5e5 && e < 4e5;
        };
        if (!good()) { if (fails++ < 10) std::printf("PHASE seed %d off %.2f got %.2f ms\n", seed, off / 1e6, got / 1e6); }
        P = seed % 2 ? 16.67e6 : 8.33e6; off = u(0, P);
        feed(30, false);
        if (!good()) { if (fails++ < 10) std::printf("PHASE after refresh change, seed %d off %.2f got %.2f ms\n", seed, off / 1e6, got / 1e6); }
        feed(48, true);
        if (lp.offset(got)) { ++fails; std::printf("PHASE claimed from noise, seed %d\n", seed); }
    }
    // LeadControl: devices whose real edge (thread wake-up + hand-over) lies anywhere from 0.5 to 5.5 ms.
    double worstLate = 0, sumOver = 0; int leadRuns = 0;
    for (int seed = 0; seed < 400; ++seed) {
        std::mt19937_64 r(seed);
        auto u = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(r); };
        LeadControl lc;
        const double P = seed % 2 ? 8.33e6 : 16.67e6;
        double edge = u(0.5e6, P < 9e6 ? 4.2e6 : 5.5e6);
        int64_t n = 0, miss = 0;
        for (int i = 0; i < 40000; ++i) {
            if (i == 20000) { edge = u(0.5e6, P < 9e6 ? 4.2e6 : 5.5e6); n = miss = 0; }  // e.g. clocks dropped
            const int64_t lead = lc.leadNs(1'000'000, (int64_t)P);
            const bool m = u(-3e5, 3e5) + edge > lead || u(0, 1) < .003;
            lc.report(1, m);
            if (i % 20000 >= 3000) { ++n; miss += m; }
        }
        const double pct = 100.0 * miss / n, over = (lc.leadNs(1'000'000, (int64_t)P) - edge) / 1e6;
        worstLate = std::max(worstLate, pct); sumOver += std::max(0.0, over); ++leadRuns;
        if (pct > 3.0 || (over > 1.5 && edge > 1.5e6)) { if (fails++ < 10) std::printf("LEAD seed %d edge %.2f missed %.1f%% over %.2f ms\n", seed, edge / 1e6, pct, over); }
    }
    std::printf("learned head start: worst device missed %.1f%%, on average %.2f ms more than needed\n", worstLate, sumOver / leadRuns);
    std::printf("%ld plans, %ld real frames skipped, %d failures\n", total, skipped, fails);
    return fails != 0;
}

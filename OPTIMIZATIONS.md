# LSFG Android Improved: technical notes

Changes on top of FrankBarretta/LSFG-Android (`LSFG-Android-Application` 0.1.2 and `lsfg-vk-android`).
Goal: smoother frame pacing, lower overhead and lower latency on an **unrooted** phone using MediaProjection.

These notes were written while the work went on, oldest part first, so remarks such as "not run on a
device" describe the state at that time. Current state:

* Builds with JDK 17, SDK 35 and NDK 27, and runs on a Galaxy S24 Ultra (Android 16), the only phone it was tested on.
* The later sections "Faster engine, new direct display" and "Auto setup and per-app presets" contain the phone results.
* LSFG 4 and the extra benchmark modes are in debug builds only. Release downloads include everything else; Direct display is a switch that is off by default.
* The original `PancakeTAS/dxbc` repository no longer exists; a replacement taken from DXVK is included.

## What the original does (findings)

Per captured frame, on one worker thread (`lsfg_render_loop.cpp`):

1. `importAhbImage` — `vkGetAndroidHardwareBufferPropertiesANDROID`, `vkCreateImage`, `vkAllocateMemory` (dedicated import), `vkBindImageMemory`, then destroy/free after the copy. ImageReader recycles ~5 buffers, so this repeats the same imports forever. (Dead cache scaffolding — `getAhbId`, `cacheHits/Misses` — was left in the source but never used.)
2. `copyAhbImage` — allocate + free a command buffer and `vkQueueWaitIdle` (waits for *all* queue work, including presenter work blocked on the display).
3. `presentContext` then `waitIdle()` (`vkDeviceWaitIdle` on framegen's device).
4. **Sleep through the output schedule on the same thread.** Nothing is computed while sleeping.
5. `pushFrame` (capture thread) shares `g.mu` with the blit, which held it across `vkAcquireNextImageKHR` (up to 500 ms) → capture delivery could stall behind the display.
6. Duplicate-frame detection locks the MediaProjection AHB for CPU read, but the ImageReader is created with GPU-only usage flags; many gralloc implementations refuse that, which silently disables dedupe (the 120 Hz capture of a 60 fps game then gets interpolated against itself). The 8×8 hash also misses small animations.
7. No thread priorities, no ADPF hints, default GPU queue priority.

Pacing: posts are placed at `work, work+s, work+2s…` with `s = (I-work)/n`, so the gap *between* cycles is `work + s` — e.g. 4.3 ms / 12.3 ms alternating at 2× — and it changes whenever GPU time changes. At `work + (n-1)·minSeparation > I` the loop overruns and the queue drops frames.

## What changed

| # | Change | Files | Flag |
|---|---|---|---|
| 1 | AHB→VkImage **import cache** (LRU 10, keyed by `AHardwareBuffer_getId`) | `lsfg_render_loop.cpp` | `IMPORT_CACHE` |
| 2 | Capture copy with a persistent command buffer + **own fence** (no alloc/free, no queue-wide idle), wait done outside the queue lock | `lsfg_render_loop.cpp`, `android_vk_session.*` | `IMPORT_CACHE` |
| 3 | **Compute thread / presenter thread split.** Presenter owns all posts; compute starts the next frame while the previous one is still being shown. Buffer reuse is gated explicitly (slot reusable once the job two back is fully posted; outputs reusable once the previous job's generated frames are posted) | `lsfg_render_loop.cpp` | `PIPELINE` |
| 4 | **Phase-locked presentation scheduler** (`frame_pacer.hpp`): PLL on source arrival, jitter-buffer playout delay learned from an ungated shadow timeline, uniform spacing across the interval, thinning to the panel's real refresh (measured from Choreographer), optional tick snapping (auto), stale-frame drop so a standing queue cannot pin latency | `frame_pacer.hpp`, `OverlayManager.kt` (vsync feed) | `PIPELINE` |
| 5 | Native threads at display priority (nice −8, fallback −4); capture `HandlerThread` at `URGENT_DISPLAY` | `perf_hints.*`, `CaptureEngine.kt` | `SCHED` |
| 6 | **ADPF** `APerformanceHint` session (resolved with `dlsym`, API 33+; GPU duration reported on API 35+) | `perf_hints.*` | `SCHED` |
| 7 | `VK_EXT_global_priority` **HIGH** on the framegen queue and the copy/blit queue, with retry-without on `vkCreateDevice` failure | `device.cpp`, `lsfg_tuning.hpp`, `android_vk_session.cpp` | `QUEUE_PRIORITY` |
| 8 | Separate `swapMu` for the output side → `pushFrame` no longer blocks behind `vkAcquireNextImageKHR`; `outWindow` is no longer read unlocked; acquire timeout 500→100 ms; `queueMu` serialises queue/pool use between threads | `lsfg_render_loop.cpp` | always |
| 9 | Dedupe: 32×48 sample grid (was 8×8); if the capture AHB cannot be CPU-locked, hash our own CPU-readable slot after the copy instead of silently disabling dedupe | `lsfg_render_loop.cpp` | always |
| 10 | Optional **capture resolution** (50–100 %, MediaProjection only). GPU cost of the whole pipeline scales with pixels; default 100 % (= original) | `LsfgForegroundService.kt`, `LsfgPreferences.kt`, `ParamsScreen.kt` | pref |
| 11 | Profile log line (`pipe profile …`) now also reports playout delay, late plans, stale drops, thinning, gate timeouts, import-cache hit rate | `lsfg_render_loop.cpp` | — |

`queueDepth` (existing slider/preset) now doubles as the scheduler's jitter margin: `margin = clamp(depth/2, 1, 3)` × deviation. `LOW_LATENCY` (2) → tight, `SMOOTH` (6) → loose. `vsyncSlackMs` is the lead before a display tick.

### A/B switch
Params → Frame generation & pacing → **Optimized pipeline** (default on). Off = flags 0 = the original single-thread pipeline (`workerThread` is kept, with per-frame import/copy as before). The "always" items (#8 locking, #9 dedupe) stay active in both modes. Applies at next session start. Sub-features can be isolated with `NativeBridge.setOptimizationFlags(mask)`.

## Measured: pacing simulation

`tools/pacing_sim.cpp` replays the original pacing logic and the shipped `PresentScheduler` against synthetic capture jitter, GPU time (log-normal + spikes) and a display that shows the newest posted buffer at each refresh. It models **timing only** — not GPU contention, not SurfaceFlinger/TextureView behaviour. "Jitter" = std-dev of (display time − content time) around its linear trend; "repeated" = refreshes where the shown content did not advance.

| scenario | impl | latency ms | jitter ms | repeated ticks % | posts lost % |
|---|---|---|---|---|---|
| 60→120 Hz ×2, light | original | 23.7 | 2.92 | 15.4 | 15.5 |
| | new | 25.0 | **0.34** | **0.0** | **0.0** |
| 60→120 Hz ×2, medium | original | 26.1 | 2.96 | 12.9 | 12.9 |
| | new | 33.2 | **1.54** | **1.0** | **1.0** |
| 60→120 Hz ×2, heavy (13 ms GPU) | original | 30.7 | 5.53 | 44.3 | 44.3 |
| | new | 39.9 | **4.81** | **4.6** | **4.6** |
| 60→120 Hz ×3, medium | original | 26.8 | 3.14 | 13.0 | 42.0 |
| | new | 31.8 | **2.22** | **1.4** | **1.4** |
| 30→120 Hz ×4 | original | 42.5 | 3.51 | 15.2 | 15.2 |
| | new | 50.3 | **1.64** | **0.5** | **0.5** |
| 30→60 Hz ×2 | original | 34.4 | 3.98 | 6.0 | 6.0 |
| | new | 49.8 | **1.99** | **0.2** | **0.2** |
| 40→120 Hz ×3, noisy arrival | original | 35.0 | 3.69 | 17.1 | 17.1 |
| | new | 42.1 | **1.92** | **0.9** | **0.9** |
| 45→120 Hz ×2 | original | 29.3 | 4.08 | 29.0 | 5.3 |
| | new | 34.4 | 3.55 | 25.0 | 0.0 |
| 60→90 Hz ×2 | original | 25.4 | 2.98 | 4.3 | 28.2 |
| | new | 26.6 | **5.21** | **33.3** | 0.0 |
| 60→60 Hz ×2 | original | 25.9 | 2.95 | 0.2 | 50.1 |
| | new | 29.3 | **7.09** | **6.9** | 6.9 |

(Full numbers: `tools/pacing_sim_results.txt/.csv`. Rebuild: `zig c++ -O2 -std=c++17 -Isrc/LSFG-Android-Application/app/src/main/cpp tools/pacing_sim.cpp`.)

Honest reading:
* Clear win where output rate is an integer multiple of the panel rate (the common 30/60 fps → 60/120 Hz case): 2–9× lower jitter, repeated refreshes ~13–44 % → 0–5 %.
* **Costs 2–15 ms of latency** in the simulation (playout delay = jitter buffer; largest at 30→60 where the cadence is slow). Lower `queueDepth` / use the Low-latency preset to trade smoothness back.
* **Worse** when the panel cannot show the output rate without dropping content: 60 fps on 90 Hz and 60 fps ×2 on 60 Hz. The new code thins generated frames to the panel rate (correct in principle — the original posts frames the panel never shows), but the metric shows a regression for those two cases. Don't expect improvement there; pick a multiplier that fits the refresh rate.
* 45 fps → 120 Hz is inherently uneven (3:2.67 ratio); neither version fixes it.

## Not measured (needs a device)
Capture latency, real GPU time, thermals, battery, import-cache/copy savings, effect of HIGH queue priority on the game's own fps, ADPF effect, stability over long sessions, behaviour across rotation/app switches. The expected mechanisms are described above; none are claimed as measured. Suggested on-device check: run the app's Benchmark mode with *Optimized pipeline* on vs off and compare the `pipe profile` / `frame profile` logcat lines (`adb logcat -s lsfg-vk-loop`).

## Known risks / things to verify first
* Two threads now submit to one `VkQueue` (guarded by `VulkanSession::queueMu`) and the presenter blocks in `vkAcquireNextImageKHR` outside that lock. A missed lock anywhere = driver crash; the crash reporter will capture it.
* HIGH queue priority may lower the *game's* fps on GPU-bound titles (framegen preempts it). Falls back automatically if refused; no UI toggle yet (`LSFG_Tuning::setHighQueuePriority`).
* Reusing cached AHB imports assumes the driver keeps imported images valid across frames (standard practice, but unverified here). Cache is flushed on every context re-init.
* Capture-resolution scaling relies on the VirtualDisplay downscaling in SurfaceFlinger; the overlay path was not changed to expect it.
* Output is a `TextureView` by default (drawn by the UI thread each vsync). An experimental, off-by-default "Direct display" option uses a `SurfaceView` instead; see the next section. The `ASurfaceTransaction` path that replaced its internals is described under "Faster engine, new direct display".

## Faster engine, new direct display (2026-12-24)

### Phone result (S24 Ultra, 2026-12-25, `benchmark_20261225_133436.txt`)
30 fps game x2, Low latency, 70 % capture, flow 0.25. Runs 1-3 are **invalid** (see the bug below); the fair comparison uses the rest.

| ms | TextureView (runs 8-10) | Direct display (runs 4, 7) |
|---|---|---|
| post -> screen | 17.8 (estimated) | 10.8 (measured) |
| capture -> screen | 39.7 (estimated) | 33.0 (measured) |
| posts on a refresh | 92-95 % latched evenly | 97 % aligned, 0-0.2 % missed |

* **Direct display:** about 7 ms less, close to the ~8 ms the model predicted. One 437 ms freeze in run 4, probably the game (the user reports a known freeze on a specific action); none in run 7.
* **Batched engine:** GPU wait 3.87 vs 3.90 ms in the one valid pair (runs 9, 10): no measurable gain at flow 0.25.
* **GPU-only memory:** 4.08 vs 3.87 ms: no gain, stays off.
* **LSFG 4:** ran for the first time. GPU wait 13.5 ms vs 4, about 10 ms more latency than TextureView with 3.1, and the game dropped from 30 to 25-26 fps. Picture quality not judged.

**Fixed because of this report (not yet confirmed on the phone):**
* A rotation during an engine restart put the capture display on the overlay's own window. The GPU output then failed once and the session used CPU copies (10-20 ms per source frame instead of < 1) until the next restart. Also visible in `benchmark_20261106_153600.txt`, so ordinary sessions could be hit too. Now the capture stays off that window, and a busy window is retried for 2 s.
* On a rotated SurfaceView the driver answers SUBOPTIMAL to every present, and the swapchain was rebuilt every frame (~11 ms). This explains the time that could not be located in the first Direct display version. The new version does not use that path, only its fallback does.
* Follow-up session (Direct display on, 13:45-13:49): no fallback, no errors, user reports smoother motion at flow 0.5 and good latency. The user also rotated the phone mid-session without problems. The rotation race on the normal (TextureView) path did not occur, so that fix is still unconfirmed.
* The report showed the previous run's `engine_graph` / `engine_gpu_ms` for runs that do not measure them (`previous`, `lsfg4`).

### What was built
The rest of this section was written before the phone test. "Emulator" = Android 16 image, 120 Hz panel, the PC's GPU: real Android compositor, but not phone timing.

### Batched engine (flag `BATCHED`, on by default)
Shader passes that do not depend on each other now share one barrier, one reusable command buffer and one submit per frame.

| multiplier | GPU barriers before | after |
|---|---|---|
| x2 | 103 | 44 |
| x3 | 171 | 44 |
| x4 | 239 | 44 |
| x8 | 511 | 44 |

`tools/engine_check` runs old and new against each other: identical picture hashes in every configuration, 0 synchronisation errors, and all 42 deliberately removed barriers are detected. That proves the pictures are the same, **not** how much faster a phone gets.

### Direct display, second version (flag `SURFACE_CONTROL`, off by default)
Buffers go straight to SurfaceFlinger (`surface_output.*`, `buffer_ring.hpp`). The GPU copy is done before the post time, the post is only a transaction, and the compositor reports when each frame was latched and shown. Falls back to the swapchain if it cannot start or never gets an answer.
* **Expected gain (model only):** 0-16 ms, typically about 8 ms, at 30 -> 60 on 120 Hz (`tools/pacing_sim.cpp`).
* **Latch learning** (`LatchPhase`): finds when the compositor picks up frames relative to the app's own tick.
* **Learned head start** (`LeadControl`): how long before that moment a frame must be posted. Emulator, share of on-time posts that missed their refresh:

| head start | missed |
|---|---|
| 1 ms | 97 % |
| 2 ms (fixed) | 27-40 % |
| 3 ms (fixed) | 1 %, and 11 % in a later, slower run |
| 4-6 ms (fixed) | 0 % |
| learned | 1-4 %, settled at 3.2-4.8 ms |

* **Emulator** (`tools/surface_test_app`, uses the app's own output code): correct colours, orientation, scaling and opacity; 20 surface losses in 6 s without a crash or failed post; the child layer is left out of screen capture when its parent is (tested with the hidden `setSkipScreenshot` call).
* **Bug found there and fixed:** after a picture size change the path could be declared dead although it worked, which would have switched Direct display off for the session.

### GPU-only memory (flag `GPU_MEMORY`, off, tried by the benchmark)
Generated frames in memory the CPU cannot read, which may let the driver compress them. Watch for corrupted pictures.

### Benchmark
"Latency tuning test" now compares previous engine, batched, batched + GPU-only memory, batched + direct display and (if installed) LSFG 4, in mirrored order: 8 runs (~8 min) or 10 (~10 min). New report lines: `engine_gpu_ms`, `engine_graph`, `gpu_busy`, `direct_copy_ms`, `direct_skips`, `direct_latch_ms`, `direct_lead_ms`, `direct_missed`.

### Still to verify on a phone
Any real gain; touch pass-through, rotation and capture exclusion with Direct display in a real session (a leak would show as a feedback loop); corruption with GPU-only memory; heat and battery.

## Direct display (SurfaceView), first version - tried and shelved
Goal: skip the UI-thread/RenderThread hop of `TextureView` to cut input latency. Implemented as a preference (default off), with a runtime swap between the two picture layers so the benchmark can A/B them ("Display path A/B only" switch on the Benchmark screen: TextureView, Direct, Direct, TextureView, same settings, 60 s each).

Measured on a Galaxy S24 Ultra (Android 16, 30 fps game x2, 70 % capture, balanced settings):

| | TextureView | Direct display |
|---|---|---|
| capture -> post (ms) | 25.7 / 26.2 | 36.4 / 36.3 |
| output blit time per source frame (ms) | 0.7 | 18-21 |
| post-interval stddev (ms) | 7.3 / 7.5 | 4.6 / 4.8 |
| posted fps | 59.9 | 59.9 |

* The SurfaceView path adds about 10 ms before the post, and about 10 ms per post is spent inside the output call, but every stage timed inside it (acquire, queue lock, command-buffer wait, present, submit) adds up to only ~0.4 ms. The location of the remaining time was not found.
* The screen-side gain could not be measured: `VK_GOOGLE_display_timing` is exposed but returned zero timestamps for every tagged present on this phone, and an app cannot read per-buffer present times on the TextureView path. The TextureView figure (about 18 ms post -> screen) is only an estimate from the Choreographer frame timeline. A real end-to-end number needs a high-speed camera.
* Tried and reverted, all measured with the display-timing probe on (so not conclusive about image counts): minimum+0 / minimum+3 images, MAILBOX (all worse, up to 105 ms), image prefetch with a fence wait (never triggered).
* The user reported Direct display "felt better" in an unblinded comparison; the data neither confirms nor refutes that (smoother post cadence is one possible reason).
* Kept from this work: a fix for the TextureView output being rendered into a portrait-sized buffer on a landscape window (visible in the swapchain extent line of the report), the swapchain pre-rotation fix for SurfaceView layers, per-stage output timers and swapchain details in the benchmark report, and sizing framegen from the live display size at each benchmark run.
* `DISPLAY_TIMING_PROBE` in `BenchmarkConfig` is off; turning it on adds a per-present query that may itself cost time.
* Original limitation stands: ~1 source frame of latency is inherent to interpolation, plus MediaProjection's own capture latency.

## Tick-locked pacing (flag `CYCLE_LOCK`, default on)
* **Problem (from phone reports):** 30 fps x2 on 120 Hz with the Low-latency preset at 70 % capture showed only 34-49 % even intervals. Each post was rounded to the tick grid separately, so a late generated frame slipped a tick while the real frame behind it did not (25 ms / 8.3 ms alternation). Balanced had ~96 % even intervals at nearly the same latency.
* **Change:** one start tick per source cycle, posts spaced from it, moved only when the miss rate of the last 32 frames asks for it.
* **Simulated** (`tools/pacing_sim.cpp`, phone-like capture, 8.5 ms work): even intervals 34-38 % -> 93-95 %, on-screen latency +2.5 to +3 ms. **Not yet measured on a phone.**
* **Also fixed (affected the previous version too):** unbounded delay growth when the source runs slightly faster than the panel can show (31.5 fps x2 or 61 fps on a 60 Hz panel). `tools/pacer_stress.cpp` covers it.
* **`BOOST` flag (off, benchmark only):** ADPF target of at most 5 ms instead of 70 % of the source interval, to ask for higher clocks. Effect on GPU time, heat and battery unknown.

## Lossless Scaling 3.3 / LSFG 4
The 3.3 `Lossless.dll` has no precompiled SPIR-V (IDs 304-400 are gone); LSFG 3.1 (255-302, byte-identical to before) and the new LSFG 4 shaders (401-432) are DXBC only.
* `thirdparty/dxbc` is back: DXVK 2.6.2's translator (zlib, see its ORIGIN.md). It is used only for shaders the DLL does not ship precompiled, so older DLLs behave as before.
* **The S24 Ultra's driver accepted all 48 translated shaders; Auto setup and one session of about 3 minutes ran fine with them (x2, flow 0.75, 12.0 ms median work per frame); longer sessions are not measured.** They need `vulkanMemoryModel` (Vulkan 1.2+), so 3.3 DLLs are not expected to work on Mali GPUs without it.
* FP16 is unavailable with a 3.3 DLL (that set was precompiled only).
* **LSFG 4 (optional, off by default, `LSFG4` flag):** `lsfg4-vk` is AreChen/LSFG4-VK (commit a99dd2f, GPL-3.0-only; `src/kernel.hpp` modified to read a resource pack) plus our Android host in `android/`. Built as `liblsfg4.so`, loaded with dlopen, own Vulkan device. Uses mixed FP16 when supported. x2-x4 SDR only; any start-up failure falls back to LSFG 3.1.
* Picking the 3.3 DLL writes `spirv/lsfg4.pack` (resources 401-432). The DLL itself is still deleted.
* It has since run on a Galaxy S24 Ultra (see the phone results above): it works, but costs far more GPU time and slowed the test game.
* Not in share builds: the app's LICENSE file is GPLv3 but its READMEs say "No Play Store, No Commercial Use". Clarify with the author first.

## Auto setup and per-app presets
* **Per-app presets** (`prefs/AppPresets.kt`): an app can own a full set of frame generation, pacing and picture settings. The live settings always belong to one owner (an app or the shared default) and are stored back when another app is selected or a session for another app starts. Values and owner change in one write.
* **Auto setup** (`autotune/`): after the user taps Start in the game, it measures the game alone (frame generation paused), then steps down from 100 % capture / flow 0.75 at x2 until a step keeps up with reserve (busy at most 45 % of a game frame, at least 94 % of the game's own speed, no growing delay). Then it tries calmer pacing if Low latency is uneven, and x4 / x3 if that divides the refresh rate evenly. Nine one-second windows per step, summarised by their median; windows with pauses are repeated.
* Test settings are kept in memory only, so a cancelled run changes nothing.
* It assumes that higher flow scale and capture resolution look better. It cannot judge picture quality, and a short test cannot show long-term heat.
* **Checked:** unit tests of the decision logic (12 cases, one of them 20,000 simulated phones) and the preset format; the whole flow on an Android 16 emulator with simulated measurements. The limits above were chosen from earlier benchmark reports.
* **First real run** (S24 Ultra, one game at 30 fps, debug build with Direct display). Low latency and Balanced were clearly less even than Smooth, so it recommended x2, flow 0.75, 100 % capture, Smooth:

| step | shown fps | busy per game frame | delay | uneven intervals |
|---|---|---|---|---|
| game alone | 30 | | | 1.9 % |
| x2, Low latency | 60 | 12.5 ms | 33.1 ms | 12.8 % |
| x2, Balanced | 60 | 12.8 ms | 30.5 ms | 12.0 % |
| **x2, Smooth** | 60 | 13.1 ms | 34.9 ms | **2.4 %** |
| x4, Smooth | 120 | 33.0 ms | 73.2 ms | 41.3 % |

  One run of about 70 seconds. It says nothing about long sessions, heat, other games or other phones.

## Credits / licence
Derived from FrankBarretta/LSFG-Android (app: GPLv3 `LICENSE`, with a README that still states an older no-Play-Store / non-commercial licence; `lsfg-vk-android`: MIT) and PancakeTAS/lsfg-vk. Their licence files and attribution must stay with any redistribution. `Lossless.dll` is not part of this repository and must not be redistributed; it was only used locally for read-only inspection (it contains all three shader sets the app extracts: 48 DXBC, 48 FP16 SPIR-V, 48 FP32 SPIR-V).

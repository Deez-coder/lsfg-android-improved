package com.lsfg.android.session

import android.hardware.HardwareBuffer
import android.view.Surface

/**
 * JNI entry points into liblsfg-android.so.
 * Implementations live in app/src/main/cpp/lsfg_jni.cpp.
 *
 * Every method returns a simple result so the Kotlin side can surface errors in the UI
 * without throwing across JNI.
 */
object NativeBridge {

    init {
        System.loadLibrary("lsfg-android")
    }

    /** Returns the liblsfg-android.so build version string. Used as a cheap sanity check. */
    external fun nativeVersion(): String

    /**
     * Installs native signal handlers (SIGSEGV/SIGABRT/SIGBUS/SIGFPE/SIGILL) that write a
     * crash report to [crashPath] and mirror every native LOG* call into [logPath].
     * Idempotent — subsequent calls are no-ops. Call once, early, from Application.onCreate.
     */
    external fun initCrashReporter(crashPath: String, logPath: String)

    /**
     * Extracts DXBC resources from the user-provided Lossless.dll and translates them to SPIR-V,
     * writing the result into [cacheDir]. Idempotent — a cached SPIR-V set is reused on subsequent
     * calls as long as [dllSha256] matches.
     *
     * @return 0 on success, non-zero error code otherwise.
     */
    external fun extractShaders(
        dllPath: String,
        dllSha256: String,
        cacheDir: String,
    ): Int

    /**
     * Creates a headless Vulkan instance + device and runs `vkCreateShaderModule` across every
     * cached SPIR-V blob. Useful to catch driver-side rejection of the DXBC→SPIR-V output
     * before we try to build the full pipeline.
     *
     * @return 0 on success; -10 no Vulkan loader, -11 cache missing, -12 shader rejected.
     */
    external fun probeShaders(cacheDir: String): Int

    /**
     * Initialises the Vulkan session, allocates ping-pong AHardwareBuffer-backed input images
     * plus [multiplier]-many output images, and creates a framegen LSFG_3_1 context.
     *
     * @return 0 on success; negative codes from android_vk_session.hpp / lsfg_render_loop.hpp
     *   describe specific failures (no Vulkan, missing extensions, AHB allocation failure, etc.).
     *   On a -41/-42 the Kotlin side should fall back to mirror mode and surface a notice.
     */
    external fun initContext(
        cacheDir: String,
        width: Int,
        height: Int,
        multiplier: Int,
        flowScale: Float,
        performance: Boolean,
        hdr: Boolean,
        antiArtifacts: Boolean,
        framegenFp16: Boolean,
        npuPostProcessing: Boolean,
        npuPreset: Int,
        npuUpscaleFactor: Int,
        npuAmount: Float,
        npuRadius: Float,
        npuThreshold: Float,
        npuFp16: Boolean,
        cpuPostProcessing: Boolean,
        cpuPreset: Int,
        cpuStrength: Float,
        cpuSaturation: Float,
        cpuVibrance: Float,
        cpuVignette: Float,
        gpuPostProcessing: Boolean,
        gpuStage: Int,
        gpuMethod: Int,
        gpuUpscaleFactor: Float,
        gpuSharpness: Float,
        gpuStrength: Float,
        targetFpsCap: Int,
        emaAlpha: Float,
        outlierRatio: Float,
        vsyncSlackMs: Float,
        queueDepth: Int,
    ): Int

    /** True only when NNAPI reports a dedicated accelerator device, not CPU/GPU fallback. */
    external fun isNpuAvailable(): Boolean

    /**
     * Reports whether the FP16 frame-generation shader path is usable on this
     * device. Two prerequisites must both hold:
     *  - The Vulkan driver advertises VK_KHR_shader_float16_int8 with
     *    `shaderFloat16=VK_TRUE`.
     *  - The DLL extraction step has populated `<cacheDir>/fp16/` with the
     *    49 SPIR-V FP16 shader variants from Lossless.dll resource IDs 304..351.
     *
     * The UI uses this to grey out the "FP16 frame-gen shaders" toggle on
     * unsupported hardware or before the user has picked a DLL. Cheap to
     * call (single VkInstance create + feature query, no device created).
     */
    external fun isFramegenFp16Supported(cacheDir: String): Boolean

    /** Human-readable NNAPI accelerator list for diagnostics and settings copy. */
    external fun getNpuSummary(): String

    /**
     * Attaches the overlay [surface] as the destination for blit of generated frames.
     * Pass null to detach. Safe to call before initContext (it just stashes the window).
     */
    external fun setOutputSurface(surface: Surface?, w: Int, h: Int)

    /**
     * Hands a fresh capture frame (as a [HardwareBuffer]) to the native render loop.
     * The native side acquires its own reference, so the caller may close the source
     * Image/HardwareBuffer immediately after this returns.
     */
    external fun pushFrame(hardwareBuffer: HardwareBuffer, timestampNs: Long)

    /**
     * Atomic counter of frames produced by framegen since the last initContext.
     * Used by CaptureEngine's FPS poller to compute the "total fps" delta.
     */
    external fun getGeneratedFrameCount(): Long

    /**
     * Total frames actually posted to the overlay surface since the last
     * initContext (both real captures AND LSFG-generated frames, across CPU
     * blit and WSI present paths). This is the ground-truth count for
     * "total fps" in the HUD — replaces the old `capturedFps + genFps` sum
     * which conflated capture rate with post rate.
     */
    external fun getPostedFrameCount(): Long

    /**
     * Number of capture frames whose pixel content differs from the previous
     * capture. MediaProjection delivers at the display refresh rate, which is
     * usually higher than the target app's render rate — consecutive captures
     * are often pixel-identical duplicates of the same game frame. This
     * counter approximates the target app's TRUE render rate (what the HUD
     * should show as "real fps"). Computed via an 8×8 luma hash in pushFrame.
     */
    external fun getUniqueCaptureCount(): Long

    /**
     * Average native queue residency time in milliseconds for the last completed profiling window.
     */
    external fun getAverageQueueMs(): Double

    /**
     * Average end-to-end latency in milliseconds (capture-to-display) for the last completed profiling window.
     */
    external fun getAverageLatencyMs(): Double

    /**
     * Fills [outIntervalsNs] with the nanosecond intervals between consecutive
     * overlay posts, newest-first. Returns the number of intervals actually
     * written (may be fewer than the array length if the session is young).
     * Used by the HUD frame-pacing graph to show real jitter instead of rolling
     * counts.
     */
    external fun getRecentPostIntervalsNs(outIntervalsNs: LongArray): Int

    /**
     * Snapshot of the most recently completed profiling window from the native
     * worker thread. `out` must have length >= 6; on success it's populated with
     * `[copyNs, presentNs, waitIdleNs, blitNs, totalNs, samples]` (segment SUMS
     * over the window — divide by samples for per-frame averages) and the call
     * returns 6. Returns 0 when no window has closed yet (samples == 0). Used
     * by the benchmark mode to surface frame-time profiling without scraping
     * logcat.
     */
    external fun getProfileWindowNs(out: LongArray): Int

    /**
     * Toggle frame-generation bypass. When true, the native render loop blits
     * the latest captured frame straight to the overlay surface and skips
     * framegen entirely — useful for A/B comparisons against the generated output.
     * Persists across re-inits triggered by other parameter changes.
     */
    external fun setBypass(bypass: Boolean)

    /** Enables the native high-motion artifact suppression guard. */
    external fun setAntiArtifacts(enabled: Boolean)

    /**
     * Reports the overlay display's vsync period to the native pacing loop
     * (nanoseconds; e.g. 16_666_666 for 60 Hz). When non-zero the pacer aligns
     * consecutive unlockAndPost calls to distinct vsync slots, which removes
     * the periodic stutter visible when framegen multiplier > 1 causes two
     * posts to land in the same SurfaceFlinger flip. Pass 0 to disable.
     */
    external fun setVsyncPeriodNs(periodNs: Long)

    /**
     * Hot-apply pacing parameters to the running render loop without tearing
     * down the Vulkan context. `targetFpsCap` = 0 means no cap. Safe to call
     * from any thread; all values are stored atomically and picked up on the
     * next pacing iteration.
     */
    external fun setPacingParams(
        targetFpsCap: Int,
        emaAlpha: Float,
        outlierRatio: Float,
        vsyncSlackMs: Float,
        queueDepth: Int,
    )

    /** Enables the Shizuku timing side channel for pacing decisions. */
    external fun setShizukuTimingEnabled(enabled: Boolean)

    /**
     * Reports one timing sample from the Shizuku metrics side channel.
     * Used only to influence pacing / frame skipping, never as the visible
     * video source.
     */
    external fun reportShizukuTiming(
        timestampNs: Long,
        frameTimeNs: Long,
        pacingJitterNs: Long,
    )

    /**
     * Selects which of the optimised-pipeline features the NEXT [initContext] enables
     * (bit mask, see [OptimizationFlags]). 0 reproduces the original single-thread
     * pipeline; use it to A/B against the optimised path.
     */
    external fun setOptimizationFlags(flags: Int)

    /**
     * Fills [out] (>= 14 longs) with optimised-pipeline counters for the benchmark:
     * `[late, staleDrops, thinned, gateTimeouts, playoutDelayNs, pipelineMode,
     *   sessionQueueHigh, framegenQueueHigh, adpfActive, importCacheHits, importCacheMisses, optFlags, framegenQueueStatus, vsyncPeriodNs]`.
     * Returns 14 on success, 0 if [out] is too small.
     */
    external fun getPipelineStats(out: LongArray): Int

    /** Steady-clock time (ns) of the newest overlay post, 0 if none yet. */
    external fun getLastPostNs(): Long

    /** Capture timestamp (ns) of the source frame the newest post belongs to, 0 if none yet. */
    external fun getLastPostCaptureNs(): Long

    /** Turns SurfaceFlinger display-timing collection on or off (benchmark only; off costs nothing). */
    external fun setDisplayTimingEnabled(enabled: Boolean)

    /** Present with MAILBOX (latest frame wins) when the picture layer is a SurfaceView. */
    external fun setDirectOutput(enabled: Boolean)

    /** True when the GPU stack provides VK_GOOGLE_display_timing (valid once a context exists). */
    external fun isDisplayTimingSupported(): Boolean

    /** Number of post -> on-screen samples collected so far (monotonic). */
    external fun getDisplayTimingCount(): Long

    /** Number of tagged presents submitted so far; compare with [getDisplayTimingCount] for coverage. */
    external fun getDisplayTimingSubmitted(): Long

    /**
     * Fills [out] (>= 8 longs): `[supported, submitted, completed, queries, lastVkResult,
     * rawReturned, zeroPresentTime, noMatch]`. Returns 8, or 0 if [out] is too small.
     */
    external fun getDisplayTimingDiag(out: LongArray): Int

    /**
     * Copies display-timing samples numbered [from] and up into [out], 3 longs each:
     * `[post->display ns, capture->display ns (-1 unknown), display present time ns]`.
     * Returns the number of samples written (at most `out.size / 3`).
     */
    external fun readDisplayTiming(from: Long, out: LongArray): Int

    /**
     * Feeds one display vsync timestamp (Choreographer frame time, nanoseconds) so the
     * native presenter can learn the real refresh period and thin the output to what
     * the panel can show.
     */
    external fun reportVsync(frameTimeNs: Long)

    /** Tears down the Vulkan context. Safe to call multiple times. */
    external fun destroyContext()
}

/** Bit mask for [NativeBridge.setOptimizationFlags]. Mirrors kOpt* in lsfg_render_loop.hpp. */
object OptimizationFlags {
    /** Cached AHardwareBuffer->VkImage imports and a fence-based capture copy. */
    const val IMPORT_CACHE = 1
    /** Separate compute/present threads with the phase-locked presentation scheduler. */
    const val PIPELINE = 2
    /** Display-priority native threads and an ADPF performance hint session. */
    const val SCHED = 4
    /** VK_EXT_global_priority HIGH on the capture-copy and framegen queues. */
    const val QUEUE_PRIORITY = 8
    /** Keep every source cycle on a fixed display-tick phase (even frame spacing). */
    const val CYCLE_LOCK = 16
    /** Tight ADPF target that asks for higher clocks. Experimental, not part of [ALL]. */
    const val BOOST = 32
    /** LSFG 4 engine instead of 3.1. Falls back to 3.1 when it cannot start. */
    const val LSFG4 = 64
    /** LSFG 3.1: independent dispatches share one barrier and one submit per frame. Same picture. */
    const val BATCHED = 128
    /** Generated frames live in GPU-only memory, which the driver may keep compressed. Experimental, not in [ALL]. */
    const val GPU_MEMORY = 256
    /** Direct display through ASurfaceControl. Only used with a SurfaceView; not part of [ALL]. */
    const val SURFACE_CONTROL = 512
    const val ALL = IMPORT_CACHE or PIPELINE or SCHED or QUEUE_PRIORITY or CYCLE_LOCK or BATCHED
}

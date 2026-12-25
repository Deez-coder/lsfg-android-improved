package com.lsfg.android.benchmark

/**
 * One sampling tick captured at SAMPLE_INTERVAL_MS cadence inside a run.
 * All counters are cumulative-since-session-start (we diff successive samples
 * to derive per-window rates and intervals when aggregating).
 */
data class BenchmarkSample(
    val elapsedMs: Long,
    val uniqueCaptures: Long,
    val generatedFrames: Long,
    val postedFrames: Long,
    /** Newest-first nanosecond intervals between consecutive overlay posts. */
    val recentIntervalsNs: LongArray,
    /** From getProfileWindowNs: [copyNs, presentNs, waitIdleNs, blitNs, totalNs, samples].
     *  null when no native profiling window has closed yet. */
    val profileWindow: LongArray?,
)

/**
 * Aggregated stats for a single benchmark run (one multiplier value).
 * Computed by [BenchmarkRunner] from the collected [BenchmarkSample]s.
 */
data class BenchmarkRunResult(
    val multiplier: Int,
    val flowScale: Float,
    val performanceMode: Boolean,
    /** Which shader-precision path produced this result. The benchmark runs
     *  every multiplier twice on FP16-capable devices so the report can show
     *  FP32 vs FP16 numbers side by side. False on devices without FP16. */
    val framegenFp16: Boolean,
    val runDurationMs: Long,
    val totalUniqueCaptures: Long,
    val totalGeneratedFrames: Long,
    val totalPostedFrames: Long,
    val realFps: Double,
    val generatedFps: Double,
    val postedFps: Double,
    val pacingMs: PacingStats?,
    val profile: ProfileStats?,
    val vsyncAlignmentPercent: Double?,
    val stallCount: Int,
    /** True when the optimised native pipeline (NativeBridge.setOptimizationFlags) was on. */
    val optimizedPipeline: Boolean = true,
    /** Latency-tuning variant of this run (BenchmarkConfig.Tuning label), else null. */
    val tuning: String? = null,
    /** Capture-timestamp -> post latency, mean / max of the native 60-frame windows seen. */
    val latencyMeanMs: Double? = null,
    val latencyMaxMs: Double? = null,
    /** Mean time source frames waited in the native queue. */
    val queueMeanMs: Double? = null,
    /** What the TextureView actually latched (null if the overlay never reported). */
    val display: DisplayPacing? = null,
    val pipeline: PipelineStats? = null,
    /** Pacing preset applied for this run (preset sweep), null = the user's own. */
    val pacingPreset: String? = null,
    /** Capture-resolution percentage used (performance sweep), null = the user's own. */
    val capturePct: Int? = null,
    /** Latency split into stages (null when no samples). */
    val breakdown: LatencyBreakdown? = null,
    /** Actual framegen render size, e.g. "2340x1080". */
    val renderSize: String? = null,
    /** Which picture layer the overlay used during this run. */
    val displayPath: DisplayPath = DisplayPath.TEXTURE,
    /** Post/capture -> on-screen latency (null when the platform gave no usable timestamps). */
    val displayLatency: DisplayLatency? = null,
    /** TextureView runs only: what the native display-timing query reported (cross-check, usually empty). */
    val nativeTimingCrossCheck: Distribution? = null,
    /** Cumulative display-timing diagnostics at the end of the run (see NativeBridge.getDisplayTimingDiag). */
    val timingDiag: List<Long>? = null,
)

/** The overlay's picture layer: the compositor path between a posted buffer and the panel. */
enum class DisplayPath(val label: String) {
    /** App window -> UI thread / RenderThread draws the texture -> SurfaceFlinger. */
    TEXTURE("TextureView"),
    /** Own SurfaceFlinger layer: posted buffers go straight to the compositor. */
    DIRECT("SurfaceView direct"),
}

/**
 * Latency from the native post (and from the source capture) until the frame reaches the display.
 *  - [measured] true: SurfaceFlinger's own present timestamp for each buffer (VK_GOOGLE_display_timing).
 *  - [measured] false: ESTIMATE from the Choreographer frame timeline (the TextureView path has no
 *    per-buffer present timestamp the app can read).
 *  - [coveragePct]: share of tagged presents that produced a timestamp (measured only).
 */
data class DisplayLatency(
    val measured: Boolean,
    val postToDisplay: Distribution?,
    val captureToDisplay: Distribution?,
    val coveragePct: Double? = null,
)

/**
 * Where the latency goes, in ms (mean / p50 / p95 style via [Distribution]).
 *  - captureDelivery : compositor buffer timestamp -> ImageReader callback
 *  - postToLatch     : newest native post -> TextureView latch (UI thread + hand-over)
 *  - endToLatch      : capture timestamp -> TextureView latch (everything the app can observe)
 */
data class LatencyBreakdown(
    val captureDelivery: Distribution?,
    val postToLatch: Distribution?,
    val endToLatch: Distribution?,
)

data class Distribution(
    val count: Int,
    val p50: Double,
    val p90: Double,
    val p99: Double,
    val max: Double,
    val mean: Double,
    val stddev: Double,
)

/** Pacing as seen by the display pipeline (TextureView latches), not as posted. */
data class DisplayPacing(
    val latchedFrames: Long,
    val latchFps: Double,
    /** Percent of posted buffers that were overwritten before being shown. */
    val lostPostPct: Double,
    /** Percent of refresh ticks that showed nothing new. */
    val repeatTickPct: Double?,
    /** Percent of latch intervals equal to the most common whole number of ticks. */
    val regularityPct: Double?,
    val modalTicks: Int?,
    val intervals: Distribution?,
)

data class PipelineStats(
    val late: Long,
    val staleDrops: Long,
    val thinned: Long,
    val gateTimeouts: Long,
    val playoutDelayMs: Double,
    val pipelineMode: Boolean,
    val sessionQueueHigh: Boolean,
    val framegenQueueHigh: Boolean,
    val adpfActive: Boolean,
    val importCacheHits: Long,
    val importCacheMisses: Long,
    val optFlags: Int,
    val lockShifts: Long = 0,
    val lsfg4Active: Boolean = false,
    /** 1 granted, 0 not requested, 2 extension absent, negative = refused VkResult. */
    val framegenQueueStatus: Int = 0,
    /** Display refresh period measured from Choreographer during the run (0 = unknown). */
    val vsyncPeriodMs: Double = 0.0,
    /** GPU time of one generated frame set, first to last command (newest frame), null = unknown. */
    val engineGpuMs: Double? = null,
    val dispatches: Int = 0,
    val barrierSteps: Int = 0,
    /** Direct display (surface control): smoothed copy time, null = that path was not active. */
    val surfaceCopyMs: Double? = null,
    val surfaceSkips: Long = 0,
    val postToLatchMs: Double? = null,
    val directLeadMs: Double? = null,
    val directMissedPct: Double? = null,
)

data class PacingStats(
    val sampleCount: Int,
    val minMs: Double,
    val p50Ms: Double,
    val p90Ms: Double,
    val p99Ms: Double,
    val maxMs: Double,
    val meanMs: Double,
    val stddevMs: Double,
    val jitterRatio: Double,
)

data class ProfileStats(
    val samples: Long,
    val copyMs: Double,
    val presentMs: Double,
    val waitIdleMs: Double,
    val blitMs: Double,
    val totalMs: Double,
)

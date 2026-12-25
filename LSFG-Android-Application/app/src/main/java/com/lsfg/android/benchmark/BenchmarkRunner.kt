package com.lsfg.android.benchmark

import com.lsfg.android.session.NativeBridge
import kotlin.math.abs
import kotlin.math.roundToLong
import kotlin.math.sqrt

/**
 * Stateless utility that polls [NativeBridge] counters at a fixed cadence
 * and aggregates them into a [BenchmarkRunResult]. Does not orchestrate
 * session lifecycle — the caller is responsible for ensuring frame-gen is
 * active and stable (warmup) before invoking [collect].
 *
 * Designed to be called from a worker thread (it sleeps between samples).
 * Returns when [durationMs] has elapsed or the [shouldStop] predicate fires.
 *
 * What is measured (all per run):
 *  - post pacing: intervals between buffers queued to the overlay, accumulated over the
 *    WHOLE run (the original only looked at the last 128 intervals, about one second);
 *  - display pacing: intervals between frames the TextureView actually latched
 *    ([DisplayStats]) and how many posted frames never reached the screen;
 *  - end-to-end latency (capture timestamp -> post) and native queue time;
 *  - GPU/CPU stage profile, and the optimised-pipeline counters (late plans, stale drops,
 *    thinning, queue-priority grants, import-cache hit rate).
 */
object BenchmarkRunner {

    /** Scratch buffer reused across getRecentPostIntervalsNs calls. 128 entries
     *  matches the native ring size (kPostRingSize) so we never truncate. */
    private const val INTERVAL_BUF_SIZE = 128

    /** Vsync alignment threshold: a post interval within ±2 ms of the nominal
     *  vsync period counts as aligned. */
    private const val VSYNC_SLACK_NS: Long = 2_000_000L

    /** A post interval larger than 2× the nominal vsync period counts as a
     *  stall (frame drop or stutter). */
    private const val STALL_MULTIPLIER: Int = 2

    fun collect(
        multiplier: Int,
        flowScale: Float,
        performanceMode: Boolean,
        framegenFp16: Boolean,
        durationMs: Long,
        sampleIntervalMs: Long,
        nominalVsyncPeriodNs: Long,
        optimizedPipeline: Boolean = true,
        pacingPreset: String? = null,
        displayPath: DisplayPath = DisplayPath.TEXTURE,
        shouldStop: () -> Boolean = { false },
    ): BenchmarkRunResult {
        val startMs = System.currentTimeMillis()
        val samples = ArrayList<BenchmarkSample>(
            ((durationMs / sampleIntervalMs) + 4).toInt()
        )

        val intervalBuf = LongArray(INTERVAL_BUF_SIZE)
        val profileBuf = LongArray(6)

        // Baseline counters for run-relative deltas. All native counters are
        // session-cumulative; we want this run's delta only.
        val baseUnique = safeCall { NativeBridge.getUniqueCaptureCount() } ?: 0L
        val baseGenerated = safeCall { NativeBridge.getGeneratedFrameCount() } ?: 0L
        val basePosted = safeCall { NativeBridge.getPostedFrameCount() } ?: 0L
        val baseDisplay = DisplayStats.count()

        // Whole-run accumulators.
        val allPostIntervalsNs = ArrayList<Long>(8192)
        val displayStampsNs = ArrayList<Long>(8192)
        val latchAgesNs = ArrayList<Long>(8192)
        val latchTotalsNs = ArrayList<Long>(8192)
        val captureDeliveryNs = ArrayList<Long>(4096)
        var lastCaptureCount = CaptureStats.count()
        val latencySamples = ArrayList<Double>()
        val queueSamples = ArrayList<Double>()
        var lastPosted = 0L
        var lastDisplayCount = baseDisplay

        // Post -> on-screen latency. Native: SurfaceFlinger's present timestamp per buffer.
        // Estimate: Choreographer frame timeline at the TextureView latch.
        var timingNext = safeCall { NativeBridge.getDisplayTimingCount() } ?: 0L
        val baseSubmitted = safeCall { NativeBridge.getDisplayTimingSubmitted() } ?: 0L
        val timingBuf = LongArray(3 * 256)
        val diagStart = LongArray(22).also { runCatching { NativeBridge.getDisplayTimingDiag(it) } }
        val nativePostToDisplayNs = ArrayList<Long>(4096)
        val nativeCapToDisplayNs = ArrayList<Long>(4096)
        val estPostToShownNs = ArrayList<Long>(4096)
        val estCapToShownNs = ArrayList<Long>(4096)
        val gpuTimesNs = ArrayList<Long>(1024)
        val gpuBuf = LongArray(25)

        while (true) {
            val nowMs = System.currentTimeMillis()
            val elapsed = nowMs - startMs
            if (elapsed >= durationMs || shouldStop()) break

            val unique = (safeCall { NativeBridge.getUniqueCaptureCount() } ?: 0L) - baseUnique
            val gen = (safeCall { NativeBridge.getGeneratedFrameCount() } ?: 0L) - baseGenerated
            val posted = (safeCall { NativeBridge.getPostedFrameCount() } ?: 0L) - basePosted

            val nIntervals = safeCall { NativeBridge.getRecentPostIntervalsNs(intervalBuf) } ?: 0
            val intervals = if (nIntervals > 0) intervalBuf.copyOf(nIntervals) else LongArray(0)
            // The ring is newest-first. Posts since the previous tick = delta of the posted
            // counter, so the newest `delta` intervals are the new ones.
            val newPosts = (posted - lastPosted).coerceAtLeast(0L)
            val take = minOf(newPosts, intervals.size.toLong()).toInt()
            for (i in 0 until take) allPostIntervalsNs.add(intervals[i])
            lastPosted = posted

            val dEnd = DisplayStats.count()
            for (t in DisplayStats.since(lastDisplayCount, dEnd)) displayStampsNs.add(t)
            for (a in DisplayStats.agesSince(lastDisplayCount, dEnd)) latchAgesNs.add(a)
            for (t in DisplayStats.totalsSince(lastDisplayCount, dEnd)) latchTotalsNs.add(t)
            for (t in DisplayStats.postToShownSince(lastDisplayCount, dEnd)) estPostToShownNs.add(t)
            for (t in DisplayStats.captureToShownSince(lastDisplayCount, dEnd)) estCapToShownNs.add(t)
            lastDisplayCount = dEnd
            while (true) {
                val n = safeCall { NativeBridge.readDisplayTiming(timingNext, timingBuf) } ?: 0
                if (n <= 0) break
                for (i in 0 until n) {
                    nativePostToDisplayNs.add(timingBuf[i * 3])
                    nativeCapToDisplayNs.add(timingBuf[i * 3 + 1])
                }
                timingNext += n
                if (n < timingBuf.size / 3) break
            }
            val cEnd = CaptureStats.count()
            for (d in CaptureStats.since(lastCaptureCount, cEnd)) captureDeliveryNs.add(d)
            lastCaptureCount = cEnd

            val nProf = safeCall { NativeBridge.getProfileWindowNs(profileBuf) } ?: 0
            val profile = if (nProf >= 6) profileBuf.copyOf(6) else null

            if ((safeCall { NativeBridge.getPipelineStats(gpuBuf) } ?: 0) >= 25 && gpuBuf[16] > 0) {
                gpuTimesNs.add(gpuBuf[16])
            }

            val lat = safeCall { NativeBridge.getAverageLatencyMs() } ?: 0.0
            val que = safeCall { NativeBridge.getAverageQueueMs() } ?: 0.0
            if (lat > 0.0) latencySamples.add(lat)
            if (que > 0.0 || lat > 0.0) queueSamples.add(que)

            samples.add(
                BenchmarkSample(
                    elapsedMs = elapsed,
                    uniqueCaptures = unique,
                    generatedFrames = gen,
                    postedFrames = posted,
                    recentIntervalsNs = intervals,
                    profileWindow = profile,
                )
            )

            try {
                Thread.sleep(sampleIntervalMs)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                break
            }
        }

        val endMs = System.currentTimeMillis()
        val runMs = endMs - startMs

        val statsBuf = LongArray(25)
        val nStats = safeCall { NativeBridge.getPipelineStats(statsBuf) } ?: 0
        val pipeline = if (nStats >= 25) PipelineStats(
            late = statsBuf[0],
            staleDrops = statsBuf[1],
            thinned = statsBuf[2],
            gateTimeouts = statsBuf[3],
            playoutDelayMs = statsBuf[4] / 1_000_000.0,
            pipelineMode = statsBuf[5] != 0L,
            sessionQueueHigh = statsBuf[6] != 0L,
            framegenQueueHigh = statsBuf[7] != 0L,
            adpfActive = statsBuf[8] != 0L,
            importCacheHits = statsBuf[9],
            importCacheMisses = statsBuf[10],
            optFlags = statsBuf[11].toInt(),
            lockShifts = statsBuf[14],
            lsfg4Active = statsBuf[15] != 0L,
            framegenQueueStatus = statsBuf[12].toInt(),
            vsyncPeriodMs = statsBuf[13] / 1_000_000.0,
            // One reading says little on a phone whose clocks move: average over the run.
            engineGpuMs = gpuTimesNs.takeIf { it.isNotEmpty() }?.average()?.div(1_000_000.0),
            dispatches = (statsBuf[17] ushr 16).toInt(),
            barrierSteps = (statsBuf[17] and 0xFFFF).toInt(),
            surfaceCopyMs = statsBuf[18].takeIf { it > 0 }?.div(1_000_000.0),
            surfaceSkips = statsBuf[19],
            postToLatchMs = if (statsBuf[21] > 0) statsBuf[20] / 1_000_000.0 / statsBuf[21] else null,
            directLeadMs = statsBuf[22].takeIf { it > 0 }?.div(1_000_000.0),
            directMissedPct = if (statsBuf[23] > 0) statsBuf[24] * 100.0 / statsBuf[23] else null,
        ) else null

        // Headline display latency: measured by SurfaceFlinger for the direct path, estimated from the
        // frame timeline for the TextureView path. The other source is kept only as a cross-check.
        val submitted = ((safeCall { NativeBridge.getDisplayTimingSubmitted() } ?: 0L) - baseSubmitted)
        val nativePost = distOrNull(nativePostToDisplayNs, 0L, 500_000_000L)
        val displayLatency = when (displayPath) {
            DisplayPath.DIRECT -> nativePost?.let {
                DisplayLatency(
                    measured = true,
                    postToDisplay = it,
                    captureToDisplay = distOrNull(nativeCapToDisplayNs, 1L, 2_000_000_000L),
                    coveragePct = if (submitted > 0) (nativePostToDisplayNs.size * 100.0 / submitted).coerceAtMost(100.0) else null,
                )
            }
            DisplayPath.TEXTURE -> distOrNull(estPostToShownNs, 0L, 500_000_000L)?.let {
                DisplayLatency(
                    measured = false,
                    postToDisplay = it,
                    captureToDisplay = distOrNull(estCapToShownNs, 1L, 2_000_000_000L),
                )
            }
        }

        val diagBuf = LongArray(22)
        val timingDiag = if ((safeCall { NativeBridge.getDisplayTimingDiag(diagBuf) } ?: 0) >= 22) {
            // Stage timers (12..17) are cumulative; report this run's share only.
            for (i in 12..21) diagBuf[i] -= diagStart[i]
            diagBuf.toList()
        } else null

        return aggregate(
            timingDiag = timingDiag,
            displayPath = displayPath,
            displayLatency = displayLatency,
            nativeTimingCrossCheck = if (displayPath == DisplayPath.TEXTURE) nativePost else null,
            multiplier = multiplier,
            flowScale = flowScale,
            performanceMode = performanceMode,
            framegenFp16 = framegenFp16,
            runDurationMs = runMs,
            samples = samples,
            nominalVsyncPeriodNs = nominalVsyncPeriodNs,
            optimizedPipeline = optimizedPipeline,
            pacingPreset = pacingPreset,
            allPostIntervalsNs = allPostIntervalsNs.toLongArray(),
            displayStampsNs = displayStampsNs.toLongArray(),
            breakdown = LatencyBreakdown(
                captureDelivery = distOrNull(captureDeliveryNs, 0L, 1_000_000_000L),
                postToLatch = distOrNull(latchAgesNs, 0L, 1_000_000_000L),
                endToLatch = distOrNull(latchTotalsNs, 1L, 2_000_000_000L),
            ),
            latencySamples = latencySamples,
            queueSamples = queueSamples,
            pipeline = pipeline,
        )
    }

    private fun aggregate(
        timingDiag: List<Long>?,
        displayPath: DisplayPath,
        displayLatency: DisplayLatency?,
        nativeTimingCrossCheck: Distribution?,
        multiplier: Int,
        flowScale: Float,
        performanceMode: Boolean,
        framegenFp16: Boolean,
        runDurationMs: Long,
        samples: List<BenchmarkSample>,
        nominalVsyncPeriodNs: Long,
        optimizedPipeline: Boolean,
        pacingPreset: String?,
        allPostIntervalsNs: LongArray,
        displayStampsNs: LongArray,
        breakdown: LatencyBreakdown?,
        latencySamples: List<Double>,
        queueSamples: List<Double>,
        pipeline: PipelineStats?,
    ): BenchmarkRunResult {
        val last = samples.lastOrNull()
        val totalUnique = last?.uniqueCaptures ?: 0L
        val totalGen = last?.generatedFrames ?: 0L
        val totalPosted = last?.postedFrames ?: 0L
        val seconds = runDurationMs / 1000.0

        // Whole-run post intervals; fall back to the last ring snapshot if nothing accumulated.
        val intervalsNs = if (allPostIntervalsNs.isNotEmpty()) allPostIntervalsNs
                          else (last?.recentIntervalsNs ?: LongArray(0))
        val pacingStats = if (intervalsNs.isNotEmpty()) computePacingStats(intervalsNs) else null

        val profile = last?.profileWindow?.let { p ->
            val n = p[5].toDouble().coerceAtLeast(1.0)
            ProfileStats(
                samples = p[5],
                copyMs = (p[0] / n) / 1_000_000.0,
                presentMs = (p[1] / n) / 1_000_000.0,
                waitIdleMs = (p[2] / n) / 1_000_000.0,
                blitMs = (p[3] / n) / 1_000_000.0,
                totalMs = (p[4] / n) / 1_000_000.0,
            )
        }

        // A stall is a post interval longer than 2x the run's own median interval. (The original
        // compared against the display refresh period, so any output rate below the refresh
        // rate - e.g. 60 fps on a 120 Hz panel - counted as 100 % stalls.)
        // "Aligned" = within the slack of a whole number of refresh ticks.
        var aligned = 0
        var stalls = 0
        if (intervalsNs.isNotEmpty()) {
            val sorted = intervalsNs.sortedArray()
            val median = sorted[sorted.size / 2]
            val threshold = median * STALL_MULTIPLIER
            stalls = intervalsNs.count { it > threshold }
            if (nominalVsyncPeriodNs > 0) {
                for (intervalNs in intervalsNs) {
                    val k = (intervalNs.toDouble() / nominalVsyncPeriodNs).roundToLong().coerceAtLeast(1L)
                    if (abs(intervalNs - k * nominalVsyncPeriodNs) <= VSYNC_SLACK_NS) aligned++
                }
            }
        }

        val vsyncAlignPct = if (nominalVsyncPeriodNs > 0 && intervalsNs.isNotEmpty()) {
            (aligned.toDouble() * 100.0 / intervalsNs.size)
        } else null

        return BenchmarkRunResult(
            multiplier = multiplier,
            flowScale = flowScale,
            performanceMode = performanceMode,
            framegenFp16 = framegenFp16,
            runDurationMs = runDurationMs,
            totalUniqueCaptures = totalUnique,
            totalGeneratedFrames = totalGen,
            totalPostedFrames = totalPosted,
            realFps = if (seconds > 0) totalUnique / seconds else 0.0,
            generatedFps = if (seconds > 0) totalGen / seconds else 0.0,
            postedFps = if (seconds > 0) totalPosted / seconds else 0.0,
            pacingMs = pacingStats,
            profile = profile,
            vsyncAlignmentPercent = vsyncAlignPct,
            stallCount = stalls,
            optimizedPipeline = optimizedPipeline,
            pacingPreset = pacingPreset,
            latencyMeanMs = latencySamples.takeIf { it.isNotEmpty() }?.average(),
            latencyMaxMs = latencySamples.maxOrNull(),
            queueMeanMs = queueSamples.takeIf { it.isNotEmpty() }?.average(),
            display = computeDisplayPacing(displayStampsNs, totalPosted, seconds, nominalVsyncPeriodNs),
            breakdown = breakdown,
            pipeline = pipeline,
            displayPath = displayPath,
            displayLatency = displayLatency,
            nativeTimingCrossCheck = nativeTimingCrossCheck,
            timingDiag = timingDiag,
        )
    }

    /**
     * Display-side pacing from the TextureView latch timestamps.
     *  - lostPostPct: posted buffers that never produced a latch (overwritten before shown).
     *  - repeatTickPct: refresh ticks that showed nothing new (needs the refresh period).
     *  - regularityPct: share of latch intervals equal to the most common whole number of
     *    refresh ticks — 100 % means a perfectly even cadence.
     */
    private fun computeDisplayPacing(
        stampsNs: LongArray,
        totalPosted: Long,
        seconds: Double,
        vsyncPeriodNs: Long,
    ): DisplayPacing? {
        if (stampsNs.size < 3 || seconds <= 0.0) return null
        val intervals = LongArray(stampsNs.size - 1) { stampsNs[it + 1] - stampsNs[it] }
        val dist = computeDistribution(intervals)
        val latched = stampsNs.size.toLong()
        val lostPct = if (totalPosted > 0) ((1.0 - latched.toDouble() / totalPosted) * 100.0).coerceAtLeast(0.0) else 0.0

        var repeatPct: Double? = null
        var regularity: Double? = null
        var modal: Int? = null
        if (vsyncPeriodNs > 0) {
            val ticksAvailable = seconds * 1e9 / vsyncPeriodNs
            repeatPct = ((1.0 - latched / ticksAvailable) * 100.0).coerceIn(0.0, 100.0)
            val counts = HashMap<Int, Int>()
            for (iv in intervals) {
                val t = (iv.toDouble() / vsyncPeriodNs).roundToLong().toInt().coerceAtLeast(1)
                counts[t] = (counts[t] ?: 0) + 1
            }
            val best = counts.maxByOrNull { it.value }
            if (best != null) {
                modal = best.key
                regularity = best.value * 100.0 / intervals.size
            }
        }
        return DisplayPacing(
            latchedFrames = latched,
            latchFps = latched / seconds,
            lostPostPct = lostPct,
            repeatTickPct = repeatPct,
            regularityPct = regularity,
            modalTicks = modal,
            intervals = dist,
        )
    }

    /** Distribution (ms) of samples in [lo, hi] ns; null when fewer than 5 are valid. */
    private fun distOrNull(samples: List<Long>, lo: Long, hi: Long): Distribution? {
        val ok = samples.filter { it in lo..hi }
        if (ok.size < 5) return null
        return computeDistribution(ok.toLongArray())
    }

    private fun computeDistribution(intervalsNs: LongArray): Distribution {
        val ms = DoubleArray(intervalsNs.size) { intervalsNs[it] / 1_000_000.0 }
        val sorted = ms.copyOf().also { it.sort() }
        val n = sorted.size
        val mean = ms.sum() / n
        var sq = 0.0
        for (v in ms) { val d = v - mean; sq += d * d }
        return Distribution(
            count = n,
            p50 = sorted[n / 2],
            p90 = sorted[((n - 1) * 0.90).toInt().coerceIn(0, n - 1)],
            p99 = sorted[((n - 1) * 0.99).toInt().coerceIn(0, n - 1)],
            max = sorted.last(),
            mean = mean,
            stddev = sqrt(sq / n),
        )
    }

    private fun computePacingStats(intervalsNs: LongArray): PacingStats {
        val ms = DoubleArray(intervalsNs.size) { intervalsNs[it] / 1_000_000.0 }
        val sorted = ms.copyOf().also { it.sort() }
        val n = sorted.size

        val mean = ms.sum() / n
        var sqSum = 0.0
        for (v in ms) {
            val d = v - mean
            sqSum += d * d
        }
        val stddev = sqrt(sqSum / n)
        val jitter = if (mean > 0) stddev / mean else 0.0

        return PacingStats(
            sampleCount = n,
            minMs = sorted.first(),
            p50Ms = sorted[n / 2],
            p90Ms = sorted[((n - 1) * 0.90).toInt().coerceIn(0, n - 1)],
            p99Ms = sorted[((n - 1) * 0.99).toInt().coerceIn(0, n - 1)],
            maxMs = sorted.last(),
            meanMs = mean,
            stddevMs = stddev,
            jitterRatio = jitter,
        )
    }

    private inline fun <T> safeCall(block: () -> T): T? =
        try { block() } catch (_: Throwable) { null }
}

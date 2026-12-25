package com.lsfg.android.benchmark

import android.content.Context
import android.content.Intent
import android.os.Build
import android.view.WindowManager
import androidx.core.content.FileProvider
import com.lsfg.android.BuildConfig
import com.lsfg.android.session.NativeBridge
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Formats a benchmark report as plain text and writes it to the app cache
 * directory. The output is human-readable and intended to be diffed by eye
 * across builds (baseline.txt vs post-sprintN.txt).
 *
 * Companion object methods build the [Intent.ACTION_SEND] Intent for the
 * standard Android share-sheet, attaching the file via FileProvider.
 */
object BenchmarkLogWriter {

    private const val FILE_PREFIX = "benchmark_"
    private const val FILE_SUFFIX = ".txt"

    /**
     * Builds the report text. The format is intentionally simple and stable —
     * downstream tooling (a future tools/benchmark_diff.py) parses it line-wise.
     */
    fun format(
        ctx: Context,
        results: List<BenchmarkRunResult>,
        startedAtMs: Long,
        endedAtMs: Long,
        targetPackage: String?,
        renderWidth: Int,
        renderHeight: Int,
    ): String {
        val sb = StringBuilder(8192)
        sb.appendLine("LSFG Android Improved Benchmark Report")
        sb.appendLine("=============================")
        sb.appendLine()

        // --- Header --------------------------------------------------------
        sb.appendLine("[device]")
        sb.appendLine("model            = ${Build.MANUFACTURER} ${Build.MODEL}")
        sb.appendLine("device           = ${Build.DEVICE}")
        sb.appendLine("android          = ${Build.VERSION.RELEASE} (sdk ${Build.VERSION.SDK_INT})")
        sb.appendLine("abi              = ${Build.SUPPORTED_ABIS.joinToString(",")}")
        sb.appendLine("display_refresh  = ${displayRefreshHz(ctx)} Hz")
        sb.appendLine("display_modes    = ${displaySupportedModes(ctx)}")
        sb.appendLine("display_size_now = ${runCatching {
            val dm = android.util.DisplayMetrics()
            @Suppress("DEPRECATION")
            (ctx.getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(dm)
            "${dm.widthPixels}x${dm.heightPixels}"
        }.getOrDefault("?")} (compare with render_size: framegen must have the same orientation)")
        sb.appendLine()

        sb.appendLine("[app]")
        sb.appendLine("version          = ${BuildConfig.VERSION_NAME} (code ${BuildConfig.VERSION_CODE})")
        sb.appendLine("native           = ${runCatching { NativeBridge.nativeVersion() }.getOrDefault("?")}")
        sb.appendLine("npu_available    = ${runCatching { NativeBridge.isNpuAvailable() }.getOrDefault(false)}")
        sb.appendLine("npu_summary      = ${runCatching { NativeBridge.getNpuSummary() }.getOrDefault("?")}")
        sb.appendLine()

        sb.appendLine("[session]")
        sb.appendLine("target_package   = ${targetPackage ?: "(none)"}")
        sb.appendLine("render_size      = ${renderWidth}x${renderHeight}")
        sb.appendLine("started_at       = ${formatTimestamp(startedAtMs)}")
        sb.appendLine("ended_at         = ${formatTimestamp(endedAtMs)}")
        sb.appendLine("total_duration_s = ${"%.1f".format(Locale.US, (endedAtMs - startedAtMs) / 1000.0)}")
        sb.appendLine()

        sb.appendLine("[benchmark_preset]")
        sb.appendLine("flow_scale       = ${BenchmarkConfig.FLOW_SCALE}")
        sb.appendLine("performance_mode = ${BenchmarkConfig.PERFORMANCE_MODE}")
        // Show whether this run captured both precisions; the controller may
        // have skipped FP16 if shaderFloat16 isn't supported on this device.
        val precisions = results.map { if (it.framegenFp16) "FP16" else "FP32" }.distinct()
        sb.appendLine("precisions       = ${precisions.joinToString(",")}")
        sb.appendLine("run_duration_s   = ${results.firstOrNull()?.let { (it.runDurationMs + 500) / 1000 } ?: BenchmarkConfig.RUN_DURATION_SEC}")
        sb.appendLine("warmup_ms        = ${BenchmarkConfig.WARMUP_MS}")
        sb.appendLine("sample_hz        = ${1000L / BenchmarkConfig.SAMPLE_INTERVAL_MS}")
        sb.appendLine("post_processing  = OFF (npu/cpu/gpu all disabled)")
        runCatching {
            val c = com.lsfg.android.prefs.LsfgPreferences(ctx).load()
            val eff = com.lsfg.android.prefs.PacingDefaults.forPreset(
                c.pacingPreset,
                com.lsfg.android.prefs.PacingDefaults.Params(c.emaAlpha, c.outlierRatio, c.vsyncSlackMs, c.queueDepth),
            )
            sb.appendLine("pacing_preset    = ${c.pacingPreset} (ema=${eff.emaAlpha} outlier=${eff.outlierRatio} slack_ms=${eff.vsyncSlackMs} queue_depth=${eff.queueDepth})")
            sb.appendLine("fps_cap          = ${if (c.targetFpsCap > 0) c.targetFpsCap else 0}")
            sb.appendLine("vsync_alignment_enabled = ${c.vsyncAlignmentEnabled}")
            sb.appendLine("capture_scale_pct = ${com.lsfg.android.prefs.LsfgPreferences(ctx).captureScalePercent}")
        }
        sb.appendLine("ab_pipeline      = ${BenchmarkConfig.AB_PIPELINE} (each multiplier run with optimized pipeline ON and OFF, order alternated)")
        sb.appendLine("perf_sweep       = ${BenchmarkConfig.PERF_SWEEP} (x${BenchmarkConfig.PERF_MULTIPLIER}, scales ${BenchmarkConfig.PERF_SCALES.joinToString()}%, FP32/FP16, optimized pipeline ON, user's own pacing preset)")
        sb.appendLine("preset_sweep     = ${BenchmarkConfig.PRESET_SWEEP} (${BenchmarkConfig.SWEEP_PRESETS.joinToString { it.name }}; the pacing_preset line above is the user's own, restored afterwards)")
        sb.appendLine()

        // --- Per-run results ----------------------------------------------
        var runNo = 1
        for (r in results) {
            val precisionTag = if (r.framegenFp16) "fp16" else "fp32"
            sb.appendLine("[run${runNo++}_${precisionTag}_x${r.multiplier}${r.pacingPreset?.let { "_" + it.lowercase() } ?: ""}${r.capturePct?.let { "_scale$it" } ?: ""}_pipeline_${if (r.optimizedPipeline) "on" else "off"}]")
            r.capturePct?.let { sb.appendLine("capture_pct      = $it") }
            r.renderSize?.let { sb.appendLine("render_size_run  = $it") }
            r.tuning?.let { sb.appendLine("tuning           = $it") }
            r.pacingPreset?.let { sb.appendLine("preset           = $it") }
            sb.appendLine("optimized_pipe   = ${r.optimizedPipeline}")
            sb.appendLine("display_path     = ${r.displayPath.label}")
            sb.appendLine("flow_scale_run   = ${fmt(r.flowScale.toDouble(), 2)}")
            sb.appendLine("multiplier       = ${r.multiplier}")
            sb.appendLine("precision        = ${if (r.framegenFp16) "FP16" else "FP32"}")
            sb.appendLine("duration_ms      = ${r.runDurationMs}")
            sb.appendLine("real_fps         = ${"%.2f".format(Locale.US, r.realFps)}")
            sb.appendLine("generated_fps    = ${"%.2f".format(Locale.US, r.generatedFps)}")
            sb.appendLine("posted_fps       = ${"%.2f".format(Locale.US, r.postedFps)}")
            sb.appendLine("unique_captures  = ${r.totalUniqueCaptures}")
            sb.appendLine("generated_frames = ${r.totalGeneratedFrames}")
            sb.appendLine("posted_frames    = ${r.totalPostedFrames}")
            // Frame loss ratio: (real_fps * multiplier) is the theoretical
            // posted-fps target if every captured frame produced multiplier
            // outputs. Posted/target < 1.0 means we dropped frames.
            val target = r.realFps * r.multiplier
            val ratio = if (target > 0) r.postedFps / target else 0.0
            sb.appendLine("posted_vs_target = ${"%.3f".format(Locale.US, ratio)} (1.000 = perfect)")
            sb.appendLine("stalls           = ${r.stallCount} (post intervals > 2x the run median)")
            r.vsyncAlignmentPercent?.let {
                sb.appendLine("vsync_alignment  = ${"%.1f".format(Locale.US, it)}%")
            }
            r.pacingMs?.let { p ->
                sb.appendLine("pacing_samples   = ${p.sampleCount}")
                sb.appendLine("pacing_min_ms    = ${"%.2f".format(Locale.US, p.minMs)}")
                sb.appendLine("pacing_p50_ms    = ${"%.2f".format(Locale.US, p.p50Ms)}")
                sb.appendLine("pacing_p90_ms    = ${"%.2f".format(Locale.US, p.p90Ms)}")
                sb.appendLine("pacing_p99_ms    = ${"%.2f".format(Locale.US, p.p99Ms)}")
                sb.appendLine("pacing_max_ms    = ${"%.2f".format(Locale.US, p.maxMs)}")
                sb.appendLine("pacing_mean_ms   = ${"%.2f".format(Locale.US, p.meanMs)}")
                sb.appendLine("pacing_stddev_ms = ${"%.2f".format(Locale.US, p.stddevMs)}")
                sb.appendLine("pacing_jitter    = ${"%.3f".format(Locale.US, p.jitterRatio)}")
            }
            r.latencyMeanMs?.let { sb.appendLine("latency_mean_ms = ${fmt(it, 2)} (capture timestamp -> post)") }
            r.latencyMaxMs?.let { sb.appendLine("latency_max_ms  = ${fmt(it, 2)}") }
            r.queueMeanMs?.let { sb.appendLine("queue_mean_ms   = ${fmt(it, 2)} (source frames waiting in native queue)") }
            r.display?.let { d ->
                sb.appendLine("display_latched  = ${d.latchedFrames} (${fmt(d.latchFps, 2)} fps actually latched by the TextureView)")
                sb.appendLine("display_lost_pct = ${fmt(d.lostPostPct, 1)}% (posted but never shown)")
                d.repeatTickPct?.let { sb.appendLine("display_repeat_pct = ${fmt(it, 1)}% of refresh ticks showed nothing new") }
                d.regularityPct?.let {
                    sb.appendLine("display_regular_pct = ${fmt(it, 1)}% of latch intervals = ${d.modalTicks} ticks (100 = perfectly even)")
                }
                d.intervals?.let { iv ->
                    sb.appendLine("display_p50_ms   = ${fmt(iv.p50, 2)}")
                    sb.appendLine("display_p90_ms   = ${fmt(iv.p90, 2)}")
                    sb.appendLine("display_p99_ms   = ${fmt(iv.p99, 2)}")
                    sb.appendLine("display_max_ms   = ${fmt(iv.max, 2)}")
                    sb.appendLine("display_stddev_ms = ${fmt(iv.stddev, 2)}")
                }
            }
            r.breakdown?.let { b ->
                b.captureDelivery?.let { sb.appendLine("lat_capture_ms   = mean ${fmt(it.mean, 1)}  p50 ${fmt(it.p50, 1)}  p99 ${fmt(it.p99, 1)}  (compositor timestamp -> app callback)") }
                b.postToLatch?.let { sb.appendLine("lat_post2latch_ms = mean ${fmt(it.mean, 1)}  p50 ${fmt(it.p50, 1)}  p99 ${fmt(it.p99, 1)}  (post -> TextureView latch)") }
                b.endToLatch?.let { sb.appendLine("lat_end2latch_ms = mean ${fmt(it.mean, 1)}  p50 ${fmt(it.p50, 1)}  p99 ${fmt(it.p99, 1)}  (capture timestamp -> TextureView latch, newest post)") }
            }
            if (BuildConfig.TEST_TOOLS) r.displayLatency?.let { dl ->
                val kind = if (dl.measured) "MEASURED, compositor present fences"
                           else "ESTIMATED, Choreographer frame timeline"
                dl.postToDisplay?.let {
                    sb.appendLine("disp_post2screen_ms = mean ${fmt(it.mean, 2)}  p50 ${fmt(it.p50, 2)}  p90 ${fmt(it.p90, 2)}  p99 ${fmt(it.p99, 2)}  max ${fmt(it.max, 1)}  n=${it.count}  ($kind)")
                }
                dl.captureToDisplay?.let {
                    sb.appendLine("disp_capture2screen_ms = mean ${fmt(it.mean, 2)}  p50 ${fmt(it.p50, 2)}  p90 ${fmt(it.p90, 2)}  p99 ${fmt(it.p99, 2)}  (capture timestamp -> on screen, $kind)")
                }
                dl.coveragePct?.let { sb.appendLine("disp_timing_coverage = ${fmt(it, 1)}% of presents got a display timestamp (the rest were superseded before being shown)") }
            }
            if (BuildConfig.TEST_TOOLS && r.displayLatency == null) {
                sb.appendLine("disp_post2screen_ms = n/a (no usable display timestamps in this run)")
            }
            if (BuildConfig.TEST_TOOLS) r.timingDiag?.let { d ->
                sb.appendLine("disp_timing_diag = supported=${d[0]} submitted=${d[1]} completed=${d[2]} queries=${d[3]} lastVkResult=${d[4]} rawReturned=${d[5]} zeroPresentTime=${d[6]} noMatch=${d[7]} (cumulative)")
                if (d.size >= 22 && d[12] > 0) {
                    fun ms(i: Int) = fmt(d[i] / 1e6 / d[12], 2)
                    sb.appendLine("blit_stages_ms   = per output post, this run (${d[12]} posts): acquire ${ms(13)}  queue-lock ${ms(14)}  cmd-ring-wait ${ms(15)}  present ${ms(16)}  prefetch-acquire+wait ${ms(17)}  submit ${ms(18)}  swap-lock ${ms(19)}  record ${ms(20)}")
                }
                sb.appendLine("swapchain        =${d[8]} images created (requested ${d[9]}, platform minimum ${d[10]}), extent ${d[11] ushr 32}x${d[11] and 0xFFFFFFFFL}, FIFO")
            }
            if (BuildConfig.TEST_TOOLS) r.nativeTimingCrossCheck?.let {
                sb.appendLine("native_timing_crosscheck_ms = mean ${fmt(it.mean, 2)}  p50 ${fmt(it.p50, 2)}  n=${it.count}  (TextureView run: what the Vulkan loader reported; informational only)")
            }
            r.pipeline?.let { p ->
                sb.appendLine("pipe_mode        = ${if (p.pipelineMode) "compute+present threads" else "single worker thread"} (flags 0x${p.optFlags.toString(16)})")
                sb.appendLine("engine           = ${if (p.lsfg4Active) "LSFG 4" else "LSFG 3.1"}")
                sb.appendLine("pipe_queue_prio  = session=${if (p.sessionQueueHigh) "HIGH" else "default"} framegen=${if (p.framegenQueueHigh) "HIGH" else "default"} (framegen status ${p.framegenQueueStatus}: 1=granted, 3=granted on the first compute family, 2=extension absent, negative=driver refused with that VkResult)")
                sb.appendLine("pipe_adpf        = ${p.adpfActive}")
                if (p.dispatches > 0) sb.appendLine("engine_graph     = ${p.dispatches} dispatches in ${p.barrierSteps} barrier steps (batched)")
                p.engineGpuMs?.let {
                    val queued = r.profile?.let { pr -> "; the CPU waited ${fmt(pr.waitIdleMs, 2)} ms, the rest is queueing behind other GPU work and wake-up" } ?: ""
                    sb.appendLine("engine_gpu_ms    = ${fmt(it, 2)} (first to last GPU command$queued)")
                }
                p.surfaceCopyMs?.let {
                    sb.appendLine("direct_copy_ms   = ${fmt(it, 2)} (copy into the display buffer, done ahead of the post)")
                    sb.appendLine("direct_skips     = ${p.surfaceSkips} (frames dropped because the compositor held every buffer)")
                }
                p.postToLatchMs?.let { sb.appendLine("direct_latch_ms  = ${fmt(it, 2)} (post to compositor latch, mean)") }
                p.directLeadMs?.let { sb.appendLine("direct_lead_ms   = ${fmt(it, 2)} (learned head start before the latch, end of run)") }
                p.directMissedPct?.let { sb.appendLine("direct_missed    = ${fmt(it, 1)} % (on-time posts that missed the refresh they aimed at)") }
                if ((p.optFlags and com.lsfg.android.session.OptimizationFlags.SURFACE_CONTROL) != 0 && p.surfaceCopyMs == null) {
                    sb.appendLine("direct_path      = NOT ACTIVE, fell back to the swapchain")
                }
                if (p.vsyncPeriodMs > 0.0) {
                    sb.appendLine("refresh_measured = ${fmt(1000.0 / p.vsyncPeriodMs, 1)} Hz during this run (Choreographer)")
                }
                val lookups = p.importCacheHits + p.importCacheMisses
                if (lookups > 0) {
                    sb.appendLine("pipe_import_hit  = ${fmt(p.importCacheHits * 100.0 / lookups, 1)}% (${p.importCacheHits}/$lookups)")
                }
                if (p.pipelineMode) {
                    sb.appendLine("pipe_late        = ${p.late} (compute missed its planned slot)")
                    sb.appendLine("pipe_lock_shifts = ${p.lockShifts} (times the tick lock moved its phase)")
                    sb.appendLine("pipe_stale_drops = ${p.staleDrops}")
                    sb.appendLine("pipe_thinned     = ${p.thinned} (cycles with fewer posts than the panel can show)")
                    sb.appendLine("pipe_gate_timeouts = ${p.gateTimeouts}")
                    sb.appendLine("pipe_playout_ms  = ${fmt(p.playoutDelayMs, 2)} (final jitter-buffer delay)")
                }
            }
            r.profile?.let { p ->
                sb.appendLine("profile_samples  = ${p.samples}")
                sb.appendLine("profile_copy_ms  = ${"%.3f".format(Locale.US, p.copyMs)}")
                sb.appendLine("profile_pres_ms  = ${"%.3f".format(Locale.US, p.presentMs)}")
                sb.appendLine("profile_wait_ms  = ${"%.3f".format(Locale.US, p.waitIdleMs)}")
                sb.appendLine("profile_blit_ms  = ${"%.3f".format(Locale.US, p.blitMs)}")
                sb.appendLine("profile_total_ms = ${"%.3f".format(Locale.US, p.totalMs)}")
            }
            sb.appendLine()
        }

        if (BuildConfig.TEST_TOOLS) appendTuning(sb, results)
        if (BuildConfig.TEST_TOOLS) appendDisplayAb(sb, results)
        appendComparison(sb, results)
        appendPerfSweep(sb, results)
        appendSourceWarning(sb, results)
        appendRefreshWarning(sb, results)
        return sb.toString()
    }

    /** Latency tuning: one row per run (to show noise), then the average of each variant. */
    private fun appendTuning(sb: StringBuilder, results: List<BenchmarkRunResult>) {
        val runs = results.filter { it.tuning != null }
        if (runs.isEmpty()) return
        fun row(name: String, rs: List<BenchmarkRunResult>) {
            fun avg(sel: (BenchmarkRunResult) -> Double?): String =
                rs.mapNotNull(sel).takeIf { it.isNotEmpty() }?.let { fmt(it.average(), 2) } ?: "-"
            sb.appendLine("%-22s %10s %14s %10s %10s %12s %10s %9s".format(Locale.US, name,
                avg { it.latencyMeanMs }, avg { it.displayLatency?.captureToDisplay?.mean },
                avg { it.profile?.waitIdleMs }, avg { it.pipeline?.engineGpuMs }, avg { it.pacingMs?.stddevMs },
                avg { r -> r.pipeline?.let { it.late.toDouble() } }, avg { it.realFps }))
        }
        sb.appendLine("[latency_tuning]  (identical settings, only the tuning flags differ; lower is better except real_fps)")
        sb.appendLine("%-22s %10s %14s %10s %10s %12s %10s %9s".format(Locale.US,
            "variant", "cap->post", "cap->screen*", "gpu_wait", "gpu_busy", "interval_sd", "late", "real_fps"))
        runs.forEachIndexed { i, r -> row("run${i + 1} ${r.tuning}${if (r.tuning == BenchmarkConfig.Tuning.LSFG4.label && r.pipeline?.lsfg4Active != true) " FELL BACK" else ""}", listOf(r)) }
        runs.groupBy { it.tuning!! }.forEach { (k, v) -> row("AVG $k", v) }
        sb.appendLine("interval_sd: 0 = perfectly even frames. gpu_busy: only measured with batched dispatch.")
        sb.appendLine("*cap->screen: batched+direct is MEASURED by the compositor, the other variants are ESTIMATED from the " +
            "Choreographer frame timeline, so treat a difference of 1-2 ms between those two kinds as unproven.")
        sb.appendLine("variants: batched = previous + one barrier per group of shader passes; batched+gpumem = batched + " +
            "GPU-only frame memory; batched+direct = batched + frames handed straight to the compositor; lsfg4 = batched settings with the LSFG 4 engine.")
        sb.appendLine()
    }

    /**
     * Display-path A/B: TextureView vs Direct display on identical settings. Shows how much sooner
     * a posted frame reaches the screen, plus every run on its own so run-to-run noise is visible.
     */
    private fun appendDisplayAb(sb: StringBuilder, results: List<BenchmarkRunResult>) {
        val tex = results.filter { it.displayPath == DisplayPath.TEXTURE && it.displayLatency?.postToDisplay != null }
        val dir = results.filter { it.displayPath == DisplayPath.DIRECT && it.displayLatency?.postToDisplay != null }
        if (tex.isEmpty() || dir.isEmpty()) return

        fun avg(rs: List<BenchmarkRunResult>, sel: (BenchmarkRunResult) -> Double?): Double? =
            rs.mapNotNull(sel).takeIf { it.isNotEmpty() }?.average()

        sb.appendLine("[display_ab]  (identical settings, only the picture layer differs; ABBA order; " +
            "TextureView = ${tex.size} run(s), Direct display = ${dir.size} run(s), values averaged per side)")
        sb.appendLine("%-34s %12s %12s %10s".format(Locale.US, "metric (ms, lower = better)", "TextureView", "Direct", "change"))
        fun row(name: String, a: Double?, b: Double?, digits: Int = 2, higherBetter: Boolean = false) {
            if (a == null || b == null) return
            val d = b - a
            val verdict = when {
                kotlin.math.abs(d) < 1e-9 -> ""
                (d < 0) != higherBetter -> "  better"
                else -> "  worse"
            }
            sb.appendLine("%-34s %12s %12s %10s%s".format(Locale.US, name, fmt(a, digits), fmt(b, digits),
                (if (d >= 0) "+" else "") + fmt(d, digits), verdict))
        }
        row("post -> screen, mean", avg(tex) { it.displayLatency?.postToDisplay?.mean }, avg(dir) { it.displayLatency?.postToDisplay?.mean })
        row("post -> screen, p50", avg(tex) { it.displayLatency?.postToDisplay?.p50 }, avg(dir) { it.displayLatency?.postToDisplay?.p50 })
        row("post -> screen, p99", avg(tex) { it.displayLatency?.postToDisplay?.p99 }, avg(dir) { it.displayLatency?.postToDisplay?.p99 })
        row("capture -> screen, mean (total)", avg(tex) { it.displayLatency?.captureToDisplay?.mean }, avg(dir) { it.displayLatency?.captureToDisplay?.mean })
        row("capture -> screen, p99 (total)", avg(tex) { it.displayLatency?.captureToDisplay?.p99 }, avg(dir) { it.displayLatency?.captureToDisplay?.p99 })
        row("capture -> post, mean (pipeline)", avg(tex) { it.latencyMeanMs }, avg(dir) { it.latencyMeanMs })
        row("real_fps (higher)", avg(tex) { it.realFps }, avg(dir) { it.realFps }, 1, true)
        row("posted_fps (higher)", avg(tex) { it.postedFps }, avg(dir) { it.postedFps }, 1, true)
        row("post interval stddev", avg(tex) { it.pacingMs?.stddevMs }, avg(dir) { it.pacingMs?.stddevMs })

        val tMean = avg(tex) { it.displayLatency?.postToDisplay?.mean }
        val dMean = avg(dir) { it.displayLatency?.postToDisplay?.mean }
        val tTot = avg(tex) { it.displayLatency?.captureToDisplay?.mean }
        val dTot = avg(dir) { it.displayLatency?.captureToDisplay?.mean }
        if (tMean != null && dMean != null) {
            val saved = tMean - dMean
            sb.appendLine()
            sb.appendLine("result: Direct display puts a posted frame on screen ${fmt(kotlin.math.abs(saved), 1)} ms " +
                (if (saved >= 0) "SOONER" else "LATER") + " than TextureView on average" +
                (if (tTot != null && dTot != null) " (capture -> screen total: ${fmt(tTot, 1)} -> ${fmt(dTot, 1)} ms, ${fmt(tTot - dTot, 1)} ms ${if (tTot >= dTot) "less" else "more"})." else "."))
        }
        sb.appendLine()
        sb.appendLine("how to read this:")
        sb.appendLine("  Direct display: MEASURED by the compositor (present fences), per frame that reached the screen.")
        sb.appendLine("  TextureView: ESTIMATED, the system's expected on-screen time for the UI frame that drew the buffer")
        sb.appendLine("  (Choreographer frame timeline); an app cannot read a per-buffer present time on that path.")
        sb.appendLine("  Treat differences under about 1-2 ms as noise; compare the individual runs below for consistency.")
        sb.appendLine()
        sb.appendLine("%-4s %-20s %-14s %-14s %-12s %-9s".format(Locale.US, "run", "path", "post->screen", "capture->screen", "cap->post", "real_fps"))
        results.forEachIndexed { i, r ->
            val dl = r.displayLatency
            sb.appendLine("%-4d %-20s %-14s %-14s %-12s %-9s".format(Locale.US,
                i + 1, r.displayPath.label + if (dl?.measured == true) " (meas.)" else " (est.)",
                dl?.postToDisplay?.let { fmt(it.mean, 2) } ?: "-",
                dl?.captureToDisplay?.let { fmt(it.mean, 2) } ?: "-",
                r.latencyMeanMs?.let { fmt(it, 2) } ?: "-",
                fmt(r.realFps, 1)))
        }
        val cov = dir.mapNotNull { it.displayLatency?.coveragePct }
        if (cov.isNotEmpty()) {
            sb.appendLine()
            sb.appendLine("direct display timestamp coverage: ${fmt(cov.average(), 1)}% of presents (low coverage = many frames superseded before display)")
        }
        sb.appendLine()
    }

    /** One row per run of the performance sweep, in run order, with a baseline drift check. */
    private fun appendPerfSweep(sb: StringBuilder, results: List<BenchmarkRunResult>) {
        val runs = results.filter { it.capturePct != null }
        if (runs.isEmpty()) return
        sb.appendLine("[perf_sweep]  (optimized pipeline ON; same scene assumed - see baseline repeat at the end)")
        sb.appendLine("%-3s %-5s %-5s %-6s %-5s %-12s %-10s %-7s %-7s %-9s %-9s %-8s %-7s %-7s %-7s %-7s".format(Locale.US,
            "#", "prec", "pipe", "scale", "flow", "preset", "render", "real", "gen", "shown_fps", "latency", "gpu_wait", "copy", "late", "stale", "disp_sd"))
        runs.forEachIndexed { i, r ->
            sb.appendLine("%-3d %-5s %-5s %-6s %-5s %-12s %-10s %-7s %-7s %-9s %-9s %-8s %-7s %-7s %-7s %-7s".format(Locale.US,
                i + 1, if (r.framegenFp16) "FP16" else "FP32", if (r.optimizedPipeline) "ON" else "OFF",
                "${r.capturePct}%", fmt(r.flowScale.toDouble(), 2), r.pacingPreset ?: "(own)", r.renderSize ?: "-",
                fmt(r.realFps, 1), fmt(r.generatedFps, 1),
                r.display?.let { fmt(it.latchFps, 1) } ?: "-",
                r.latencyMeanMs?.let { fmt(it, 1) } ?: "-",
                r.profile?.let { fmt(it.waitIdleMs, 2) } ?: "-",
                r.profile?.let { fmt(it.copyMs, 2) } ?: "-",
                r.pipeline?.late?.toString() ?: "-",
                r.pipeline?.staleDrops?.toString() ?: "-",
                r.display?.intervals?.let { fmt(it.stddev, 2) } ?: "-"))
        }
        // Drift check over stage 1 only (user's own preset, default flow, optimized pipeline).
        val stage1 = runs.filter { it.pacingPreset == null && it.optimizedPipeline && it.flowScale == BenchmarkConfig.FLOW_SCALE }
        if (stage1.size < 2) { sb.appendLine(); return }
        val first = stage1.first()
        val lastRun = stage1.last()
        if (stage1.size >= 3 && !first.framegenFp16 && !lastRun.framegenFp16 && first.capturePct == lastRun.capturePct) {
            val a = first.display?.latchFps
            val b = lastRun.display?.latchFps
            if (a != null && b != null && a > 0) {
                val drift = (b - a) / a * 100.0
                sb.appendLine("baseline drift: run 1 shown ${fmt(a, 1)} fps vs last run ${fmt(b, 1)} fps (${if (drift >= 0) "+" else ""}${fmt(drift, 1)}%)" +
                    if (kotlin.math.abs(drift) > 8.0) "  <-- large: scene/temperature changed, treat the table as unreliable" else "  (ok)")
            }
        }
        sb.appendLine()
    }

    /** The panel can show at most `refresh` distinct frames per second; warn when output exceeds it. */
    private fun appendRefreshWarning(sb: StringBuilder, results: List<BenchmarkRunResult>) {
        val low = results.filter {
            val p = it.pipeline?.vsyncPeriodMs ?: 0.0
            p > 0.0 && it.postedFps > (1000.0 / p) * 1.15
        }
        if (low.isEmpty()) return
        val hz = low.map { 1000.0 / it.pipeline!!.vsyncPeriodMs }
        sb.appendLine("[warning] in ${low.size} run(s) the display refreshed at only ${fmt(hz.min(), 0)}-${fmt(hz.max(), 0)} Hz " +
            "but the app posted up to ${fmt(low.maxOf { it.postedFps }, 0)} fps, so the extra (generated) frames could not be shown. " +
            "Set the display to its highest refresh rate (Settings > Display > Motion smoothness: High; turn off power saving) " +
            "and check that Game Booster is not capping the refresh rate.")
        sb.appendLine()
    }

    /** Warn when the source frame rate differs a lot between runs (standing still, level loads...). */
    private fun appendSourceWarning(sb: StringBuilder, results: List<BenchmarkRunResult>) {
        val fps = results.map { it.realFps }.filter { it > 0 }
        if (fps.size < 2) return
        val lo = fps.min()
        val hi = fps.max()
        if ((hi - lo) / hi > 0.08) {
            sb.appendLine("[warning] source frame rate varied between runs (real_fps ${fmt(lo, 1)} .. ${fmt(hi, 1)}). " +
                "The game's own rate changed (scene, loading, standing still, thermals), so differences between runs may not come from the settings.")
            sb.appendLine()
        }
    }

    private fun fmt(v: Double, digits: Int) = "%.${digits}f".format(Locale.US, v)

    /**
     * Side-by-side OFF vs ON per multiplier, with the change. Lower is better for every row
     * except the ones marked (higher). Only emitted when the run contains both modes.
     */
    private fun appendComparison(sb: StringBuilder, results: List<BenchmarkRunResult>) {
        val groups = results.groupBy { Triple(it.framegenFp16, it.multiplier, it.pacingPreset) }
        var wrote = false
        for ((key, runs) in groups) {
            val on = runs.firstOrNull { it.optimizedPipeline } ?: continue
            val off = runs.firstOrNull { !it.optimizedPipeline } ?: continue
            if (!wrote) {
                sb.appendLine("[comparison]  (OFF = original single-thread pipeline, ON = optimized; change = ON - OFF)")
                sb.appendLine()
                wrote = true
            }
            sb.appendLine("--- x${key.second} ${if (key.first) "FP16" else "FP32"}${key.third?.let { " preset=$it" } ?: ""} ---")
            fun row(name: String, a: Double?, b: Double?, digits: Int = 2, higherBetter: Boolean = false) {
                if (a == null || b == null) return
                val d = b - a
                val sign = if (d >= 0) "+" else ""
                val verdict = when {
                    kotlin.math.abs(d) < 1e-9 -> ""
                    (d < 0) != higherBetter -> "  better"
                    else -> "  worse"
                }
                sb.appendLine("%-26s %10s %10s %10s%s".format(Locale.US, name, fmt(a, digits), fmt(b, digits), sign + fmt(d, digits), verdict))
            }
            sb.appendLine("%-26s %10s %10s %10s".format(Locale.US, "metric", "OFF", "ON", "change"))
            row("real_fps (higher)", off.realFps, on.realFps, higherBetter = true)
            row("posted_fps (higher)", off.postedFps, on.postedFps, higherBetter = true)
            row("latency_mean_ms", off.latencyMeanMs, on.latencyMeanMs)
            row("queue_mean_ms", off.queueMeanMs, on.queueMeanMs)
            row("capture_deliver_ms", off.breakdown?.captureDelivery?.mean, on.breakdown?.captureDelivery?.mean)
            row("post_to_latch_ms", off.breakdown?.postToLatch?.mean, on.breakdown?.postToLatch?.mean)
            row("end_to_latch_ms", off.breakdown?.endToLatch?.mean, on.breakdown?.endToLatch?.mean)
            row("post_p50_ms", off.pacingMs?.p50Ms, on.pacingMs?.p50Ms)
            row("post_p99_ms", off.pacingMs?.p99Ms, on.pacingMs?.p99Ms)
            row("post_stddev_ms", off.pacingMs?.stddevMs, on.pacingMs?.stddevMs)
            row("post_jitter_ratio", off.pacingMs?.jitterRatio, on.pacingMs?.jitterRatio, 3)
            row("stalls", off.stallCount.toDouble(), on.stallCount.toDouble(), 0)
            row("display_regular_% (higher)", off.display?.regularityPct, on.display?.regularityPct, 1, true)
            row("display_repeat_ticks_%", off.display?.repeatTickPct, on.display?.repeatTickPct, 1)
            row("display_lost_posts_%", off.display?.lostPostPct, on.display?.lostPostPct, 1)
            row("display_p99_ms", off.display?.intervals?.p99, on.display?.intervals?.p99)
            row("display_stddev_ms", off.display?.intervals?.stddev, on.display?.intervals?.stddev)
            row("gpu_wait_ms", off.profile?.waitIdleMs, on.profile?.waitIdleMs)
            row("copy_ms", off.profile?.copyMs, on.profile?.copyMs)
            sb.appendLine()
        }
        appendPresetSweep(sb, results)
    }

    /** One row per preset (ON runs) with the OFF run's value in brackets, for a quick read. */
    private fun appendPresetSweep(sb: StringBuilder, results: List<BenchmarkRunResult>) {
        val sweep = results.filter { it.pacingPreset != null }
        if (sweep.isEmpty()) return
        sb.appendLine("[preset_sweep]  (ON value, OFF in brackets; latency lower = better, evenness higher = better)")
        sb.appendLine("%-14s %-3s %-18s %-18s %-18s %-18s %-10s".format(Locale.US,
            "preset", "x", "latency_ms", "display_even_%", "display_sd_ms", "post_sd_ms", "late"))
        for ((key, runs) in sweep.groupBy { Pair(it.pacingPreset, it.multiplier) }) {
            val on = runs.firstOrNull { it.optimizedPipeline } ?: continue
            val off = runs.firstOrNull { !it.optimizedPipeline }
            fun pair(a: Double?, b: Double?, d: Int) =
                (if (a != null) fmt(a, d) else "-") + " (" + (if (b != null) fmt(b, d) else "-") + ")"
            sb.appendLine("%-14s %-3d %-18s %-18s %-18s %-18s %-10s".format(Locale.US,
                key.first, key.second,
                pair(on.latencyMeanMs, off?.latencyMeanMs, 1),
                pair(on.display?.regularityPct, off?.display?.regularityPct, 1),
                pair(on.display?.intervals?.stddev, off?.display?.intervals?.stddev, 2),
                pair(on.pacingMs?.stddevMs, off?.pacingMs?.stddevMs, 2),
                on.pipeline?.late?.toString() ?: "-"))
        }
        sb.appendLine()
    }

    /**
     * Writes [text] to a timestamped file in the app cache directory and
     * returns the file. The cache root is exposed via FileProvider in
     * file_provider_paths.xml.
     */
    fun write(ctx: Context, text: String): File {
        val dir = File(ctx.cacheDir, "benchmark").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val file = File(dir, "$FILE_PREFIX$stamp$FILE_SUFFIX")
        file.writeText(text)
        return file
    }

    /**
     * Builds an ACTION_SEND chooser-friendly Intent for [file]. The caller
     * wraps it with Intent.createChooser before startActivity.
     */
    fun buildShareIntent(ctx: Context, file: File): Intent {
        val authority = "${ctx.packageName}.fileprovider"
        val uri = FileProvider.getUriForFile(ctx, authority, file)
        return Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "LSFG Android Improved benchmark — ${file.nameWithoutExtension}")
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }

    private fun formatTimestamp(ms: Long): String {
        val fmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        return fmt.format(Date(ms))
    }

    private fun displayRefreshHz(ctx: Context): String {
        return runCatching {
            val wm = ctx.getSystemService(Context.WINDOW_SERVICE) as WindowManager
            @Suppress("DEPRECATION")
            "%.1f".format(Locale.US, wm.defaultDisplay.refreshRate)
        }.getOrDefault("?")
    }

    private fun displaySupportedModes(ctx: Context): String {
        return runCatching {
            val wm = ctx.getSystemService(Context.WINDOW_SERVICE) as WindowManager
            @Suppress("DEPRECATION")
            wm.defaultDisplay.supportedModes.joinToString(",") {
                "${it.physicalWidth}x${it.physicalHeight}@${"%.0f".format(Locale.US, it.refreshRate)}"
            }
        }.getOrDefault("?")
    }
}

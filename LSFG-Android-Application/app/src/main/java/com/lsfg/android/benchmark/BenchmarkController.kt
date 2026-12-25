package com.lsfg.android.benchmark

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.lsfg.android.prefs.LsfgPreferences
import com.lsfg.android.prefs.NpuPostProcessingPreset
import com.lsfg.android.prefs.CpuPostProcessingPreset
import com.lsfg.android.prefs.VsyncRefreshOverride
import com.lsfg.android.session.NativeBridge
import java.io.File
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

/**
 * Orchestrates a 3-run benchmark on top of an already-active LSFG session.
 *
 * Lifecycle:
 *   1. The LsfgForegroundService starts a normal session (MediaProjection consent,
 *      target app launched, framegen active).
 *   2. The service sees EXTRA_BENCHMARK_REQUESTED=true and calls [start] passing
 *      a [Hooks] object that lets us trigger context reinit and read render-size.
 *   3. We snapshot the user's prefs, overwrite them with the benchmark preset,
 *      then loop over MULTIPLIERS — for each: set multiplier in prefs, request
 *      reinit (the service path used by the live drawer), warmup, sample, store.
 *   4. After the last run we restore prefs and persist the report file. The
 *      service is then asked to stop the session and surface the share intent.
 *
 * State is held as `AtomicReference<RunState>` so the UI (which lives in the
 * Activity / a separate Compose screen) can poll progress without locking.
 */
object BenchmarkController {

    private const val TAG = "BenchmarkController"

    sealed class State {
        data object Idle : State()
        data class Running(
            val runIndex: Int,            // 0-based, monotonic across all (precision, multiplier) pairs
            val totalRuns: Int,           // multiplier_count × precision_count
            val multiplier: Int,
            /** Which shader-precision pass this run belongs to. UI uses it to
             *  show e.g. "Run 4/6 — FP16 ×3". Defaults to FP32 on devices
             *  without FP16 support so the UI label is still meaningful. */
            val precision: PrecisionMode,
            val phase: Phase,
            /** Optimised native pipeline on for this run (A/B benchmark). */
            val optimizedPipeline: Boolean = true,
            val pacingPreset: String? = null,
            val capturePct: Int? = null,
            /** Picture layer used by this run; shown in the progress label. */
            val displayPath: DisplayPath? = null,
            val phaseStartedAtMs: Long,
            val phaseDurationMs: Long,
        ) : State()
        data class Completed(
            val reportFile: File,
            val results: List<BenchmarkRunResult>,
            val targetPackage: String?,
            val renderWidth: Int,
            val renderHeight: Int,
        ) : State()
        data class Failed(val message: String) : State()
    }

    enum class Phase { WARMUP, SAMPLING }

    /** Hooks the service exposes so the controller can drive lifecycle events
     *  it doesn't own (context reinit, render-size lookup, session stop). */
    interface Hooks {
        /** Trigger the same code path the live drawer uses: re-read prefs and
         *  call NativeBridge.destroyContext + initContext on a worker thread.
         *  Returns immediately; reinit completes asynchronously. */
        fun requestReinit()

        /** Currently active render width (set by the service after initContext).
         *  Returns 0 if not yet known. */
        fun activeRenderWidth(): Int
        fun activeRenderHeight(): Int

        /** Swap the overlay's picture layer (false = TextureView, true = SurfaceView / Direct display)
         *  while the session runs and wait until its surface is ready. Blocks the calling worker
         *  thread; returns false if the surface did not come up. */
        fun setDirectDisplay(direct: Boolean): Boolean

        /** The current foreground target package, if any. */
        fun targetPackage(): String?

        /** Display vsync period in ns (matches NativeBridge.setVsyncPeriodNs).
         *  Used by BenchmarkRunner for vsync-alignment metrics. */
        fun vsyncPeriodNs(): Long

        /** Called once after the final run to surface the report file to the
         *  user. The service is expected to stop the session and post a
         *  notification with the share intent built from this file. */
        fun onCompleted(state: State.Completed)

        /** Called on early termination (cancel / unrecoverable error). */
        fun onFailed(state: State.Failed)
    }

    private val state = AtomicReference<State>(State.Idle)

    /** Live-reading state for UI bindings. */
    fun currentState(): State = state.get()

    /** True while a benchmark is actively collecting samples. Used by the
     *  service to gate behaviour (e.g. don't allow the drawer to mutate prefs
     *  mid-run). */
    fun isRunning(): Boolean = state.get() is State.Running

    /**
     * Start the 3-run benchmark. Must be called from a thread other than the
     * Main looper, OR pass [forceWorkerThread]=true to launch a worker. The
     * actual benchmark loop sleeps between samples, so it can't run on Main.
     */
    fun start(ctx: Context, hooks: Hooks) {
        val current = state.get()
        if (current is State.Running) {
            Log.w(TAG, "start() called while already running ($current); ignoring")
            return
        }
        thread(name = "lsfg-benchmark", isDaemon = true) {
            try {
                runWorker(ctx.applicationContext, hooks)
            } catch (t: Throwable) {
                Log.e(TAG, "benchmark worker crashed", t)
                val failure = State.Failed("Worker error: ${t.javaClass.simpleName}: ${t.message}")
                state.set(failure)
                postToMain { hooks.onFailed(failure) }
            }
        }
    }

    /** Cancel an in-flight benchmark. Causes the worker to exit at the next
     *  sample tick and report a failure. Restoring prefs is the worker's job. */
    fun cancel() {
        cancelRequested = true
    }

    @Volatile private var cancelRequested: Boolean = false

    private fun runWorker(ctx: Context, hooks: Hooks) {
        cancelRequested = false
        val prefs = LsfgPreferences(ctx)
        val originalConfig = prefs.load()

        // Snapshot now so even an early failure restores the user's prefs.
        val savedMultiplier = originalConfig.multiplier
        val savedFlowScale = originalConfig.flowScale
        val savedPerformance = originalConfig.performanceMode
        val savedAntiArtifacts = originalConfig.antiArtifacts
        val savedFramegenFp16 = originalConfig.framegenFp16
        val savedNpuEnabled = originalConfig.npuPostProcessingEnabled
        val savedNpuPreset = originalConfig.npuPostProcessingPreset
        val savedCpuEnabled = originalConfig.cpuPostProcessingEnabled
        val savedCpuPreset = originalConfig.cpuPostProcessingPreset
        val savedGpuEnabled = originalConfig.gpuPostProcessingEnabled
        val savedVsyncOverride = originalConfig.vsyncRefreshOverride
        val savedOptimized = prefs.optimizedPipeline
        val savedPacingPreset = originalConfig.pacingPreset
        val savedCaptureScale = prefs.captureScalePercent
        val savedDirect = prefs.directDisplay
        // Display-path A/B: same settings in every run (the user's own scale / flow / preset /
        // precision), only the picture layer changes: TextureView, SurfaceView, SurfaceView, TextureView.
        val tuning = prefs.benchmarkTuning
        val displayAb = prefs.benchmarkDisplayAb && !tuning
        val runMs = (if (tuning) BenchmarkConfig.TUNING_RUN_SEC else BenchmarkConfig.RUN_DURATION_SEC) * 1000L

        // Decide up-front which precision modes are exercisable on this device.
        // FP16 needs both shaderFloat16 on the GPU and a populated FP16 SPIR-V
        // cache. The probe is the same one the UI uses to gate its toggle.
        val cacheDir = File(ctx.filesDir, "spirv").absolutePath
        val fp16Supported = runCatching {
            NativeBridge.isFramegenFp16Supported(cacheDir)
        }.getOrDefault(false)
        val precisionModes: List<PrecisionMode> = BenchmarkConfig.PRECISION_MODES
            .filter { it != PrecisionMode.FP16 || fp16Supported }
        Log.i(TAG, "precision modes for this run: ${precisionModes.joinToString { it.label }} " +
            "(fp16Supported=$fp16Supported)")

        try {
            // Apply the fixed benchmark preset (everything except multiplier
            // and the per-pass framegenFp16 flag).
            prefs.setFlowScale(BenchmarkConfig.FLOW_SCALE)
            prefs.setPerformance(BenchmarkConfig.PERFORMANCE_MODE)
            prefs.setAntiArtifacts(false)
            prefs.setNpuPostProcessingEnabled(false)
            prefs.setNpuPostProcessingPreset(NpuPostProcessingPreset.OFF)
            prefs.setCpuPostProcessingEnabled(false)
            prefs.setCpuPostProcessingPreset(CpuPostProcessingPreset.OFF)
            prefs.setGpuPostProcessingEnabled(false)
            // AUTO honours the display's max refresh — refresh rate is selected
            // at the system level (via the WindowManager.LayoutParams set by
            // the launching Activity), so we don't change it from here. The
            // MainActivity already requests a high refresh hint when the
            // benchmark route is on screen (see BenchmarkScreen).
            prefs.setVsyncRefreshOverride(VsyncRefreshOverride.AUTO)
            // Ask SurfaceFlinger for per-buffer display timestamps (post -> on-screen latency).
            runCatching { NativeBridge.setDisplayTimingEnabled(com.lsfg.android.BuildConfig.TEST_TOOLS && BenchmarkConfig.DISPLAY_TIMING_PROBE) }
            Log.i(TAG, "display timing supported=${runCatching { NativeBridge.isDisplayTimingSupported() }.getOrDefault(false)} " +
                "displayAb=$displayAb startsDirect=$savedDirect")

            // Run plan: (precision, multiplier, pipeline on/off). A/B order alternates per
            // multiplier (ON,OFF then OFF,ON) so thermal drift is spread over both sides.
            data class RunSpec(
                val precision: PrecisionMode,
                val mult: Int,
                val optimized: Boolean,
                val preset: com.lsfg.android.prefs.PacingPreset? = null,
                val scalePct: Int? = null,
                val flow: Float? = null,
                /** null = leave the picture layer as it is, else force TextureView (false) / SurfaceView (true). */
                val direct: Boolean? = null,
                val tuning: BenchmarkConfig.Tuning? = null,
            )
            val specs = ArrayList<RunSpec>()
            if (tuning) {
                val pm = if (savedFramegenFp16 && fp16Supported) PrecisionMode.FP16 else PrecisionMode.FP32
                val order = if (File(cacheDir, "lsfg4.pack").exists()) BenchmarkConfig.TUNING_ORDER_LSFG4
                    else BenchmarkConfig.TUNING_ORDER
                for (t in order) {
                    specs.add(RunSpec(pm, BenchmarkConfig.PERF_MULTIPLIER, true, null,
                        savedCaptureScale, savedFlowScale, direct = t.direct, tuning = t))
                }
            } else if (displayAb) {
                val ab = if (savedFramegenFp16 && fp16Supported) PrecisionMode.FP16 else PrecisionMode.FP32
                for (direct in BenchmarkConfig.DISPLAY_AB_ORDER) {
                    specs.add(RunSpec(ab, BenchmarkConfig.PERF_MULTIPLIER, savedOptimized, null,
                        savedCaptureScale, savedFlowScale, direct))
                }
            } else if (BenchmarkConfig.PERF_SWEEP) {
                // See BenchmarkConfig.PERF_SWEEP. Order: baseline, FP16, then the reduced-resolution
                // runs, then the baseline again to expose drift.
                val seq = ArrayList<Pair<PrecisionMode, Int>>()
                val full = BenchmarkConfig.PERF_SCALES.maxOrNull() ?: 100
                val reduced = BenchmarkConfig.PERF_SCALES.filter { it != full }
                seq.add(PrecisionMode.FP32 to full)
                if (fp16Supported) seq.add(PrecisionMode.FP16 to full)
                for (sc in reduced) {
                    seq.add(PrecisionMode.FP32 to sc)
                    if (fp16Supported) seq.add(PrecisionMode.FP16 to sc)
                }
                seq.add(PrecisionMode.FP32 to full)
                seq.forEach { (pm, sc) ->
                    specs.add(RunSpec(pm, BenchmarkConfig.PERF_MULTIPLIER, true, null, sc))
                }
            }
            for (precision in if (BenchmarkConfig.PERF_SWEEP || displayAb || tuning) emptyList<PrecisionMode>() else precisionModes) {
                if (BenchmarkConfig.PRESET_SWEEP) {
                    // Presets x multipliers x (ON,OFF); the ON/OFF order alternates so thermal
                    // drift is spread over both sides.
                    BenchmarkConfig.SWEEP_PRESETS.forEachIndexed { pi, preset ->
                        BenchmarkConfig.SWEEP_MULTIPLIERS.forEachIndexed { mi, mult ->
                            val order = if ((pi + mi) % 2 == 0) listOf(true, false) else listOf(false, true)
                            order.forEach { specs.add(RunSpec(precision, mult, it, preset)) }
                        }
                    }
                    continue
                }
                BenchmarkConfig.MULTIPLIERS.forEachIndexed { i, mult ->
                    if (BenchmarkConfig.AB_PIPELINE) {
                        val order = if (i % 2 == 0) listOf(true, false) else listOf(false, true)
                        order.forEach { specs.add(RunSpec(precision, mult, it)) }
                    } else {
                        specs.add(RunSpec(precision, mult, savedOptimized))
                    }
                }
            }
            var totalRuns = specs.size
            val stage1Count = specs.size
            var stage = 1
            var bestPrec = PrecisionMode.FP32
            var bestScale: Int? = null
            var bestFlow: Float? = null
            val results = ArrayList<BenchmarkRunResult>(totalRuns)
            val benchmarkStartMs = System.currentTimeMillis()
            var globalIdx = 0

            run {
                var si = 0
                while (si < specs.size) {
                    val spec = specs[si]
                    si++
                    val precision = spec.precision
                    val mult = spec.mult
                    if (cancelRequested) {
                        val cancelState = State.Failed("Cancelled by user during run ${globalIdx + 1}")
                        state.set(cancelState)
                        postToMain { hooks.onFailed(cancelState) }
                        return
                    }
                    val directNow = spec.direct ?: savedDirect
                    val pathNow = if (directNow) DisplayPath.DIRECT else DisplayPath.TEXTURE
                    Log.i(TAG, "starting run ${globalIdx + 1}/$totalRuns " +
                        "precision=${precision.label} multiplier=$mult optimizedPipeline=${spec.optimized} display=${pathNow.label}")
                    if (spec.direct != null) {
                        // Swap the picture layer first; the context re-init below then picks up the
                        // new surface like it would after any surface change.
                        publishRunning(
                            runIndex = globalIdx, totalRuns = totalRuns, multiplier = mult,
                            precision = precision, phase = Phase.WARMUP,
                            phaseDurationMs = BenchmarkConfig.WARMUP_MS,
                            optimized = spec.optimized, preset = spec.tuning?.label ?: spec.preset?.name,
                            capturePct = spec.scalePct, displayPath = pathNow,
                        )
                        prefs.directDisplay = spec.direct
                        if (!hooks.setDirectDisplay(spec.direct)) {
                            val failure = State.Failed(
                                "Could not switch the overlay to ${pathNow.label} before run ${globalIdx + 1}")
                            state.set(failure)
                            postToMain { hooks.onFailed(failure) }
                            return
                        }
                    }
                    prefs.setFramegenFp16(precision.nativeFp16Flag)
                    prefs.optimizedPipeline = spec.optimized
                    LsfgPreferences.benchmarkFlagsOverride = spec.tuning?.flags
                    spec.preset?.let { prefs.setPacingPreset(it) }
                    spec.scalePct?.let { prefs.captureScalePercent = it }
                    prefs.setFlowScale(spec.flow ?: BenchmarkConfig.FLOW_SCALE)
                    prefs.setMultiplier(mult)
                    hooks.requestReinit()
                    val warmupMs = if (spec.tuning == BenchmarkConfig.Tuning.LSFG4) BenchmarkConfig.LSFG4_WARMUP_MS
                        else BenchmarkConfig.WARMUP_MS

                    publishRunning(
                        runIndex = globalIdx,
                        totalRuns = totalRuns,
                        multiplier = mult,
                        precision = precision,
                        phase = Phase.WARMUP,
                        phaseDurationMs = warmupMs,
                        optimized = spec.optimized,
                        preset = spec.tuning?.label ?: spec.preset?.name,
                        capturePct = spec.scalePct,
                        displayPath = pathNow.takeIf { displayAb },
                    )
                    sleepInterruptibly(warmupMs)
                    if (cancelRequested) break

                    publishRunning(
                        runIndex = globalIdx,
                        totalRuns = totalRuns,
                        multiplier = mult,
                        precision = precision,
                        phase = Phase.SAMPLING,
                        phaseDurationMs = runMs,
                        optimized = spec.optimized,
                        preset = spec.tuning?.label ?: spec.preset?.name,
                        capturePct = spec.scalePct,
                        displayPath = pathNow.takeIf { displayAb },
                    )
                    val result0 = BenchmarkRunner.collect(
                        multiplier = mult,
                        flowScale = spec.flow ?: BenchmarkConfig.FLOW_SCALE,
                        performanceMode = BenchmarkConfig.PERFORMANCE_MODE,
                        framegenFp16 = precision.nativeFp16Flag,
                        durationMs = runMs,
                        sampleIntervalMs = BenchmarkConfig.SAMPLE_INTERVAL_MS,
                        nominalVsyncPeriodNs = hooks.vsyncPeriodNs(),
                        optimizedPipeline = spec.optimized,
                        pacingPreset = spec.preset?.name,
                        displayPath = pathNow,
                        shouldStop = { cancelRequested },
                    )
                    val result = result0.copy(
                        capturePct = spec.scalePct,
                        tuning = spec.tuning?.label,
                        renderSize = "${hooks.activeRenderWidth()}x${hooks.activeRenderHeight()}",
                    )
                    results.add(result)
                    Log.i(TAG, "run ${globalIdx + 1} complete: precision=${precision.label} " +
                        "posted=${result.totalPostedFrames} " +
                        "fps=${"%.2f".format(result.postedFps)} stalls=${result.stallCount}")
                    globalIdx++

                    // Adaptive follow-up stages of the performance sweep.
                    if (!displayAb && !tuning && BenchmarkConfig.PERF_SWEEP && BenchmarkConfig.PERF_THEN_PRESETS && !cancelRequested) {
                        fun shown(r: BenchmarkRunResult) = r.display?.latchFps ?: r.postedFps
                        if (stage == 1 && globalIdx == stage1Count) {
                            // Exclude the final baseline repeat (it only exists to measure drift).
                            val cands = results.take((stage1Count - 1).coerceAtLeast(1))
                            // Pick by what the pipeline can sustain, not by what the display latched: the
                            // latch rate depends on the panel's current refresh mode (Samsung adaptive
                            // refresh switches between 60 and 120 Hz mid-sweep), which is not a property
                            // of the configuration. Keep configs that generate >= 97 % of the source
                            // rate, then take the lowest latency; if none manage it, the most generated.
                            val sustained = cands.filter { it.realFps > 0 && it.generatedFps >= it.realFps * 0.97 }
                            val winner = if (sustained.isNotEmpty())
                                sustained.minByOrNull { it.latencyMeanMs ?: Double.MAX_VALUE }!!
                            else cands.maxByOrNull { it.generatedFps } ?: cands.first()
                            bestPrec = if (winner.framegenFp16) PrecisionMode.FP16 else PrecisionMode.FP32
                            bestScale = winner.capturePct
                            Log.i(TAG, "stage 2: winner ${bestPrec.label} @${bestScale}% shown ${"%.1f".format(shown(winner))} fps")
                            specs.add(RunSpec(bestPrec, BenchmarkConfig.PERF_MULTIPLIER, true, null, bestScale, BenchmarkConfig.PERF_LOW_FLOW))
                            stage = 2
                            totalRuns = specs.size
                        } else if (stage == 2 && globalIdx == stage1Count + 1) {
                            val base = results.firstOrNull {
                                it.capturePct == bestScale && it.framegenFp16 == (bestPrec == PrecisionMode.FP16) &&
                                    it.pacingPreset == null && it.flowScale == BenchmarkConfig.FLOW_SCALE
                            }
                            val lowFlow = results.last()
                            // Keep the lower flow scale only if it is clearly cheaper: >= 10 % lower latency
                            // while still sustaining the source rate.
                            val keepLow = base != null && lowFlow.realFps > 0 &&
                                lowFlow.generatedFps >= lowFlow.realFps * 0.97 &&
                                (lowFlow.latencyMeanMs ?: Double.MAX_VALUE) <= (base.latencyMeanMs ?: 0.0) * 0.90
                            bestFlow = if (keepLow) BenchmarkConfig.PERF_LOW_FLOW else null
                            Log.i(TAG, "stage 3: flow ${bestFlow ?: BenchmarkConfig.FLOW_SCALE} " +
                                "(low flow shown ${"%.1f".format(shown(lowFlow))} vs ${base?.let { "%.1f".format(shown(it)) }})")
                            for (preset in BenchmarkConfig.SWEEP_PRESETS) {
                                specs.add(RunSpec(bestPrec, BenchmarkConfig.PERF_MULTIPLIER, true, preset, bestScale, bestFlow))
                            }
                            // Reference: the original pipeline on the same configuration.
                            specs.add(RunSpec(bestPrec, BenchmarkConfig.PERF_MULTIPLIER, false, null, bestScale, bestFlow))
                            stage = 3
                            totalRuns = specs.size
                        }
                    }
                }
            }

            if (cancelRequested) {
                val cancelState = State.Failed("Cancelled by user")
                state.set(cancelState)
                postToMain { hooks.onFailed(cancelState) }
                return
            }

            val benchmarkEndMs = System.currentTimeMillis()
            // The report prints the user's own pacing settings, so restore them BEFORE formatting
            // (the sweep leaves the last preset applied; the finally block restores too late).
            runCatching { prefs.setPacingPreset(savedPacingPreset) }
            val text = BenchmarkLogWriter.format(
                ctx = ctx,
                results = results,
                startedAtMs = benchmarkStartMs,
                endedAtMs = benchmarkEndMs,
                targetPackage = hooks.targetPackage(),
                renderWidth = hooks.activeRenderWidth(),
                renderHeight = hooks.activeRenderHeight(),
            )
            val file = BenchmarkLogWriter.write(ctx, text)
            val completed = State.Completed(
                reportFile = file,
                results = results,
                targetPackage = hooks.targetPackage(),
                renderWidth = hooks.activeRenderWidth(),
                renderHeight = hooks.activeRenderHeight(),
            )
            state.set(completed)
            postToMain { hooks.onCompleted(completed) }
        } finally {
            // Restore user prefs unconditionally. Reinit is NOT triggered here
            // because the service is going to stop the session right after the
            // share intent fires; a reinit now would just wastefully rebuild
            // the native context for a few ms before tear-down.
            LsfgPreferences.benchmarkFlagsOverride = null
            runCatching {
                prefs.setMultiplier(savedMultiplier)
                prefs.setFlowScale(savedFlowScale)
                prefs.setPerformance(savedPerformance)
                prefs.setAntiArtifacts(savedAntiArtifacts)
                prefs.setFramegenFp16(savedFramegenFp16)
                prefs.setNpuPostProcessingEnabled(savedNpuEnabled)
                prefs.setNpuPostProcessingPreset(savedNpuPreset)
                prefs.setCpuPostProcessingEnabled(savedCpuEnabled)
                prefs.setCpuPostProcessingPreset(savedCpuPreset)
                prefs.setGpuPostProcessingEnabled(savedGpuEnabled)
                prefs.setVsyncRefreshOverride(savedVsyncOverride)
                prefs.optimizedPipeline = savedOptimized
                prefs.setPacingPreset(savedPacingPreset)
                prefs.captureScalePercent = savedCaptureScale
                prefs.directDisplay = savedDirect
            }.onFailure { Log.w(TAG, "restoring user prefs failed", it) }
            runCatching { NativeBridge.setDisplayTimingEnabled(false) }
        }
    }

    /** Reset to Idle. Caller (UI) invokes this after consuming a Completed/Failed
     *  state so a future run can start fresh. */
    fun acknowledge() {
        state.set(State.Idle)
    }

    private fun publishRunning(
        runIndex: Int,
        totalRuns: Int,
        multiplier: Int,
        precision: PrecisionMode,
        phase: Phase,
        phaseDurationMs: Long,
        optimized: Boolean = true,
        preset: String? = null,
        capturePct: Int? = null,
        displayPath: DisplayPath? = null,
    ) {
        state.set(
            State.Running(
                optimizedPipeline = optimized,
                pacingPreset = preset,
                capturePct = capturePct,
                displayPath = displayPath,
                runIndex = runIndex,
                totalRuns = totalRuns,
                multiplier = multiplier,
                precision = precision,
                phase = phase,
                phaseStartedAtMs = System.currentTimeMillis(),
                phaseDurationMs = phaseDurationMs,
            )
        )
    }

    private fun sleepInterruptibly(durationMs: Long) {
        val deadline = System.currentTimeMillis() + durationMs
        while (true) {
            val now = System.currentTimeMillis()
            if (now >= deadline || cancelRequested) return
            val remaining = (deadline - now).coerceAtMost(50L)
            try {
                Thread.sleep(remaining)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                return
            }
        }
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private fun postToMain(block: () -> Unit) = mainHandler.post(block)
}

package com.lsfg.android.benchmark

import com.lsfg.android.session.OptimizationFlags

/**
 * Static benchmark configuration. The Modalita Benchmark runs three back-to-back
 * passes with these parameters held fixed across runs; only the LSFG multiplier
 * changes between runs.
 *
 * Rationale for the chosen preset:
 *   - flowScale 0.70 mimics the most common user setting on flagship Adreno 7xx
 *     devices and produces measurable optical-flow load without saturating it.
 *   - performance mode ON selects LSFG_3_1P (faster generator at the cost of
 *     small visual quality regressions vs 3_1).
 *   - all post-process categories OFF (NPU/CPU/GPU) so the benchmark measures
 *     framegen + blit only — post-process is an orthogonal axis tackled in
 *     later sprints.
 *   - vsync override AUTO so the active display refresh rate drives pacing.
 *   - antiArtifacts OFF for deterministic output count: every captured frame
 *     produces multiplier outputs, no skip-due-to-motion conditioning.
 */
object BenchmarkConfig {
    /**
     * Sweep the three pacing presets (Low latency, Balanced, Smooth) automatically, each with
     * the optimized pipeline ON and OFF. The preset is applied through the normal prefs path
     * and the user's own preset is restored afterwards. With this on, [SWEEP_MULTIPLIERS]
     * replaces [MULTIPLIERS] to keep the total run time sensible (3 presets x 1 multiplier x
     * ON/OFF = 6 runs, about 7 minutes).
     */
    const val PRESET_SWEEP: Boolean = false

    /**
     * Performance sweep (takes precedence over [PRESET_SWEEP]): finds out what makes a heavy
     * game fit its frame budget. Runs the optimized pipeline with the user's own pacing preset
     * at [PERF_MULTIPLIER]x for: FP32 @100 %, FP16 @100 % (if the device supports it),
     * FP32 @75 %, FP16 @75 %, then FP32 @100 % AGAIN as a drift check (if the two baseline runs
     * differ a lot, the scene or temperature changed and the sweep is not trustworthy).
     * The source must keep producing new frames the whole time: stand still and it only
     * measures duplicates.
     */
    const val PERF_SWEEP: Boolean = true
    const val PERF_MULTIPLIER: Int = 2

    /**
     * Adaptive follow-up stages of the performance sweep (all automatic):
     *  1. stage 1 above (precision x capture scale + baseline repeat);
     *  2. the stage-1 winner (most frames on screen; ties within 3 % go to the lower latency)
     *     with flow scale [PERF_LOW_FLOW] instead of the default - kept only if it shows >= 3 %
     *     more frames;
     *  3. that configuration once per pacing preset (Low latency, Balanced, Smooth);
     *  4. that configuration once with the ORIGINAL pipeline (reference for the whole sweep).
     * About 10 runs, 11 minutes with FP16 available.
     */
    const val PERF_THEN_PRESETS: Boolean = true
    const val PERF_LOW_FLOW: Float = 0.5f
    val PERF_SCALES: IntArray = intArrayOf(100, 75)
    val SWEEP_PRESETS: Array<com.lsfg.android.prefs.PacingPreset> = arrayOf(
        com.lsfg.android.prefs.PacingPreset.LOW_LATENCY,
        com.lsfg.android.prefs.PacingPreset.BALANCED,
        com.lsfg.android.prefs.PacingPreset.SMOOTH,
    )
    val SWEEP_MULTIPLIERS: IntArray = intArrayOf(2)

    /**
     * Display-path A/B (chosen on the Benchmark screen): the same settings in every run, only the
     * picture layer changes. false = TextureView, true = SurfaceView (Direct display). ABBA order so
     * heat build-up does not favour either side. 4 runs, about 4.5 minutes.
     */
    val DISPLAY_AB_ORDER: BooleanArray = booleanArrayOf(false, true, true, false)

    /**
     * Ask SurfaceFlinger for per-buffer display timestamps (VK_GOOGLE_display_timing). OFF: on the
     * S24 Ultra it never returned a single timestamp, and the per-present query is the one stage of
     * the SurfaceView output path that is unaccounted for in a ~18 ms per-post stall seen only
     * while the probe was on. Measure first without it.
     */
    const val DISPLAY_TIMING_PROBE: Boolean = false

    /**
     * Latency tuning (Benchmark screen, on by default in test builds): the user's own settings in
     * every run, only the engine / output variant changes. Each step adds ONE thing to the step
     * named in its comment, so a difference has one cause. The order is mirrored so heat favours
     * no variant. 8 runs (about 8 minutes), 10 (about 10 minutes) with LSFG 4 shaders present.
     */
    enum class Tuning(val label: String, val flags: Int, val direct: Boolean = false) {
        /** What the previous build did. */
        PREVIOUS("previous", OptimizationFlags.ALL and OptimizationFlags.BATCHED.inv()),
        /** PREVIOUS + batched dispatches. The default for normal sessions. */
        BATCHED("batched", OptimizationFlags.ALL),
        /** BATCHED + generated frames in GPU-only memory. */
        GPU_MEMORY("batched+gpumem", OptimizationFlags.ALL or OptimizationFlags.GPU_MEMORY),
        /** BATCHED + frames handed straight to the compositor. */
        SURFACE("batched+direct", OptimizationFlags.ALL or OptimizationFlags.SURFACE_CONTROL, direct = true),
        /** BATCHED with the other engine. */
        LSFG4("lsfg4", OptimizationFlags.ALL or OptimizationFlags.LSFG4),
    }

    val TUNING_ORDER: Array<Tuning> = arrayOf(
        Tuning.PREVIOUS, Tuning.BATCHED, Tuning.GPU_MEMORY, Tuning.SURFACE,
        Tuning.SURFACE, Tuning.GPU_MEMORY, Tuning.BATCHED, Tuning.PREVIOUS)
    /** Used instead of [TUNING_ORDER] when LSFG 4 shaders are present. */
    val TUNING_ORDER_LSFG4: Array<Tuning> = arrayOf(
        Tuning.PREVIOUS, Tuning.BATCHED, Tuning.GPU_MEMORY, Tuning.SURFACE, Tuning.LSFG4,
        Tuning.LSFG4, Tuning.SURFACE, Tuning.GPU_MEMORY, Tuning.BATCHED, Tuning.PREVIOUS)
    /** Sampling window of a tuning run (the other benchmark modes use [RUN_DURATION_SEC]). */
    const val TUNING_RUN_SEC: Int = 45
    /** LSFG 4 compiles its shaders at session start, so give those runs longer to settle. */
    const val LSFG4_WARMUP_MS: Long = 10_000L

    /** Multipliers exercised across the benchmark, in run order. */
    val MULTIPLIERS: IntArray = intArrayOf(2, 3)

    /**
     * Every multiplier is run with the optimised pipeline ON and OFF, in counterbalanced
     * order (ON,OFF for the first multiplier, OFF,ON for the second, ...) so heat build-up
     * does not systematically favour one side. Set false to run only the current setting.
     */
    const val AB_PIPELINE: Boolean = true

    /**
     * Precision modes exercised in order. When the device exposes
     * `shaderFloat16` (and the FP16 SPIR-V cache is populated) the benchmark
     * runs every multiplier twice — once with FP32 shaders, once with FP16 —
     * so a single shareable report contains directly comparable numbers from
     * the same thermal envelope. On devices without FP16 support, the
     * controller filters this list down to FP32 only at runtime.
     *
     * The ordering matters: FP32 first means the device starts cold for the
     * heavier path, mirroring the behaviour Lossless Scaling itself produces
     * on the desktop side.
     */
    val PRECISION_MODES: Array<PrecisionMode> = arrayOf(
        PrecisionMode.FP32,
    )

    /** Per-run sampling window length (seconds). */
    const val RUN_DURATION_SEC: Int = 60

    /** Sample collection interval (ms). 100 ms = 10 Hz. */
    const val SAMPLE_INTERVAL_MS: Long = 100L

    /** Wait this long after applying a new multiplier before sampling — covers
     *  the native context reinit (destroyContext + initContext) plus the first
     *  framegen window's worth of frames so initial spikes don't bias stats. */
    const val WARMUP_MS: Long = 2_000L

    /** Fixed flow scale across runs. */
    const val FLOW_SCALE: Float = 0.70f

    /** Fixed performance mode (LSFG_3_1P). */
    const val PERFORMANCE_MODE: Boolean = true
}

/**
 * Which shader precision a benchmark run targets.
 *
 *  - [FP32] uses the DXBC FP32 shader set (Lossless.dll resource IDs 255-302)
 *    translated to SPIR-V at extraction time.
 *  - [FP16] uses the precompiled SPIR-V FP16 variants (IDs 304-351), enabling
 *    `OpCapability Float16` and mixed FP16/FP32 ops on the GPU.
 */
enum class PrecisionMode(val nativeFp16Flag: Boolean, val label: String) {
    FP32(false, "FP32"),
    FP16(true, "FP16"),
}

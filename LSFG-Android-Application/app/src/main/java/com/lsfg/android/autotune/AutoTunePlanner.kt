package com.lsfg.android.autotune

import com.lsfg.android.prefs.PacingPreset
import com.lsfg.android.prefs.TuneSettings
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

/** What one short measurement saw. Rates are medians of one-second windows. */
data class Measurement(
    /** New frames per second the game itself produced. */
    val sourceFps: Double,
    /** Generated frames per second. */
    val generatedFps: Double,
    /** Frames per second handed to the screen (game + generated). */
    val postedFps: Double,
    /** Capture to hand-over, null = unknown. */
    val latencyMs: Double?,
    /** Time the phone needs per game frame for copying and generating, null = unknown. */
    val busyMs: Double?,
    /** Share (percent) of frames that came much earlier or later than usual. */
    val unevenPct: Double?,
    val refreshHz: Double,
    /** False when the game paused, loaded or froze for much of the window. */
    val steady: Boolean = true,
)

/** Measures on the real phone (or a simulated one in tests). */
interface TuneProbe {
    /** The game alone, frame generation paused. */
    fun baseline(): Measurement
    fun measure(s: TuneSettings): Measurement
    /** Highest refresh rate the panel offers at its current resolution. */
    val panelHz: Double
    /** Capture resolution can only be lowered for normal screen capture. */
    val canScaleCapture: Boolean
}

sealed class TuneResult {
    data class Found(
        val settings: TuneSettings,
        val gameFps: Double,
        val shownFps: Double,
        val latencyMs: Double?,
        /** Works, but with little to spare: may not hold once the phone is hot. */
        val tight: Boolean,
    ) : TuneResult()
    /** The game already fills the screen's refresh rate. */
    data class NoRoom(val gameFps: Double, val refreshHz: Double) : TuneResult()
    /** Too few new frames: a menu, a loading screen or a still picture. */
    data object NoMotion : TuneResult()
    /** The game never ran steadily long enough to measure. */
    data object Unsteady : TuneResult()
    /** Even the lightest settings could not keep up. */
    data class TooHeavy(val gameFps: Double) : TuneResult()
}

/**
 * Finds the best-looking settings a phone can hold in the running game. Starts high and steps down
 * until a step keeps up with room to spare, then checks whether the result can also fill a faster
 * screen or needs calmer pacing.
 *
 * It cannot see how good a picture looks. It assumes higher flow scale and capture resolution look
 * better, which is why it takes the highest step that passes.
 */
class AutoTunePlanner(private val probe: TuneProbe) {

    private var baseFps = 0.0
    private var hz = 0.0

    fun run(): TuneResult {
        val base = steady { probe.baseline() } ?: return TuneResult.Unsteady
        if (base.sourceFps < MIN_SOURCE_FPS) return TuneResult.NoMotion
        baseFps = base.sourceFps
        hz = base.refreshHz
        if (!fits(2, max(hz, probe.panelHz))) return TuneResult.NoRoom(baseFps, max(hz, probe.panelHz))

        var chosen: Pair<TuneSettings, Measurement>? = null
        var tight = false
        for ((pct, flow) in if (probe.canScaleCapture) LADDER else LADDER_FIXED) {
            val s = TuneSettings(2, flow, pct, PacingPreset.LOW_LATENCY)
            val m = measure(s) ?: return TuneResult.Unsteady
            // The panel may offer more than it is set to; now that x2 is running we know.
            if (!fits(2, hz)) return TuneResult.NoRoom(baseFps, hz)
            if (!keepsUp(s, m)) continue
            // Remember the lightest step that at least holds, in case none has room to spare.
            chosen = s to m
            tight = !hasRoom(m)
            if (!tight) break
        }
        var (settings, seen) = chosen ?: return TuneResult.TooHeavy(baseFps)

        // Calmer pacing costs delay, so only when low latency is visibly uneven and it really helps.
        if ((seen.unevenPct ?: 0.0) > UNEVEN_PCT) {
            for (p in listOf(PacingPreset.BALANCED, PacingPreset.SMOOTH)) {
                val s = settings.copy(pacing = p)
                val m = measure(s) ?: break
                val before = seen.unevenPct ?: break
                val after = m.unevenPct ?: break
                if (!keepsUp(s, m) || after > before * EVEN_GAIN) continue
                settings = s; seen = m
                if (after <= UNEVEN_PCT) break
            }
        }

        // A faster screen can show more than x2, but only whole steps look even.
        if (!tight) {
            for (mult in listOf(4, 3)) {
                if (!fits(mult, hz) || !evenOn(mult)) continue
                val s = settings.copy(multiplier = mult)
                val m = measure(s) ?: break
                val slower = (m.latencyMs ?: 0.0) - (seen.latencyMs ?: 0.0)
                if (!keepsUp(s, m) || !hasRoom(m) || slower > EXTRA_LATENCY_MS) continue
                settings = s; seen = m
                break
            }
        }
        return TuneResult.Found(settings, baseFps, seen.postedFps, seen.latencyMs, tight)
    }

    private fun measure(s: TuneSettings): Measurement? {
        val m = steady { probe.measure(s) } ?: return null
        hz = max(hz, m.refreshHz)
        if (m.sourceFps < baseFps * SOURCE_KEEP) {
            // Slower game: our load, or just a heavier scene? Look at the game alone again.
            val again = steady { probe.baseline() } ?: return null
            if (again.sourceFps >= MIN_SOURCE_FPS) baseFps = again.sourceFps
        } else if (m.sourceFps > baseFps) {
            baseFps = m.sourceFps
        }
        return m
    }

    private fun steady(block: () -> Measurement): Measurement? {
        repeat(TRIES) { val m = block(); if (m.steady) return m }
        return null
    }

    private fun fits(mult: Int, hz: Double) = baseFps * mult <= hz * 1.06

    private fun evenOn(mult: Int): Boolean {
        val ticks = hz / (baseFps * mult)
        return ticks.roundToInt() >= 1 && abs(ticks - ticks.roundToInt()) <= 0.06 * ticks.roundToInt()
    }

    private fun keepsUp(s: TuneSettings, m: Measurement): Boolean {
        val interval = 1000.0 / m.sourceFps.coerceAtLeast(1.0)
        return m.sourceFps >= baseFps * SOURCE_KEEP &&
            m.generatedFps >= m.sourceFps * (s.multiplier - 1) * 0.97 &&
            m.postedFps >= m.sourceFps * s.multiplier * 0.93 &&
            // An overloaded phone hides it: frames still arrive, but ever later.
            (m.latencyMs ?: 0.0) <= interval * 1.5 + 8.0
    }

    private fun hasRoom(m: Measurement) =
        (m.busyMs ?: 0.0) <= 1000.0 / m.sourceFps.coerceAtLeast(1.0) * ROOM

    companion object {
        /** capture percent to flow scale, heaviest first. */
        val LADDER: List<Pair<Int, Float>> = listOf(
            100 to 0.75f, 100 to 0.5f, 85 to 0.5f, 70 to 0.5f, 70 to 0.25f, 50 to 0.25f,
        )
        /** Same, for capture sources whose resolution cannot be lowered. */
        val LADDER_FIXED: List<Pair<Int, Float>> = listOf(100 to 0.75f, 100 to 0.5f, 100 to 0.25f)
        const val MIN_SOURCE_FPS = 12.0
        /** The game may lose at most this share of its own speed. */
        const val SOURCE_KEEP = 0.94
        /** Share of a game frame the phone may be busy; the rest is reserve for heat and heavy scenes. */
        const val ROOM = 0.45
        const val UNEVEN_PCT = 6.0
        const val EVEN_GAIN = 0.6
        const val EXTRA_LATENCY_MS = 6.0
        const val TRIES = 3
    }
}

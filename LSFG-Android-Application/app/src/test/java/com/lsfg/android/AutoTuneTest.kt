package com.lsfg.android

import com.lsfg.android.autotune.AutoTunePlanner
import com.lsfg.android.autotune.Measurement
import com.lsfg.android.autotune.TuneProbe
import com.lsfg.android.autotune.TuneResult
import com.lsfg.android.prefs.PacingPreset
import com.lsfg.android.prefs.PresetCodec
import com.lsfg.android.prefs.TuneSettings
import java.util.Random
import kotlin.math.min
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** A simulated phone: cost grows with pixels, flow scale and generated frames. */
private class FakePhone(
    val game: Double,
    val hz: Double = 120.0,
    override val panelHz: Double = hz,
    /** Milliseconds for x2 at full resolution and flow 1.0. */
    val cost: Double = 12.0,
    override val canScaleCapture: Boolean = true,
    val unevenLow: Double = 1.0,
    val noise: Double = 0.0,
    val pausedWindows: Int = 0,
    /** Game speed as a function of the measurement number (heavier scenes). */
    val scene: (Int) -> Double = { 1.0 },
    /** Share of the game's speed lost per ms of our work. */
    val slowdown: Double = 0.0,
) : TuneProbe {
    val rnd = Random(7)
    var calls = 0
    val tested = ArrayList<TuneSettings>()
    private fun n() = 1.0 + (rnd.nextDouble() - 0.5) * 2 * noise
    fun busy(s: TuneSettings): Double {
        val px = s.capturePct * s.capturePct / 10_000.0
        return 1.0 + cost * px * (0.35 + 0.65 * s.flowScale) * (0.7 + 0.3 * (s.multiplier - 1))
    }
    override fun baseline(): Measurement {
        calls++
        val f = game * scene(calls) * n()
        return Measurement(f, 0.0, f, 5.0, null, 0.0, hz, steady = calls > pausedWindows)
    }
    override fun measure(s: TuneSettings): Measurement {
        calls++; tested += s
        val busy = busy(s) * n()
        val src = game * scene(calls) * (1 - slowdown * busy).coerceAtLeast(0.2) * n()
        val interval = 1000 / src
        val load = busy / interval
        val rate = if (load > 0.9) 0.9 / load else 1.0
        val lat = if (load > 0.9) interval * 3 else interval * 0.6 + busy
        val posted = min(src * s.multiplier * rate, hz)
        val uneven = when (s.pacing) { PacingPreset.LOW_LATENCY -> unevenLow; else -> unevenLow * 0.3 }
        return Measurement(src, src * (s.multiplier - 1) * rate, posted, lat, busy, uneven, hz, calls > pausedWindows)
    }
}

class AutoTuneTest {
    private fun run(p: FakePhone) = AutoTunePlanner(p).run()
    private fun found(p: FakePhone): TuneResult.Found = run(p).let { it as? TuneResult.Found ?: error("$it") }

    @Test fun strongPhoneGetsTheTopStep() {
        val r = found(FakePhone(30.0, hz = 60.0, cost = 8.0))
        assertEquals(TuneSettings(2, 0.75f, 100, PacingPreset.LOW_LATENCY), r.settings)
        assertTrue(!r.tight)
        assertEquals(60.0, r.shownFps, 0.5)
    }

    @Test fun weakerPhoneStepsDownAndKeepsReserve() {
        val p = FakePhone(30.0, hz = 60.0, cost = 28.0)
        val r = found(p)
        assertTrue(r.settings.capturePct < 100)
        assertTrue(p.busy(r.settings) <= 33.4 * AutoTunePlanner.ROOM)
    }

    @Test fun holdsWithoutReserveIsMarkedTight() {
        val r = found(FakePhone(60.0, cost = 70.0))
        assertTrue(r.tight)
        assertEquals(2, r.settings.multiplier)
    }

    @Test fun hopelessPhoneIsToldSo() {
        assertTrue(run(FakePhone(60.0, cost = 200.0)) is TuneResult.TooHeavy)
        assertTrue(run(FakePhone(60.0, cost = 20.0, slowdown = 0.06)) is TuneResult.TooHeavy)
    }

    @Test fun gameThatFillsTheScreenNeedsNothing() {
        assertTrue(run(FakePhone(60.0, hz = 60.0)) is TuneResult.NoRoom)
        // Panel could do 120 but is set to 60: found out while x2 runs.
        assertTrue(run(FakePhone(60.0, hz = 60.0, panelHz = 120.0)) is TuneResult.NoRoom)
    }

    @Test fun fastScreenIsFilledOnlyInWholeSteps() {
        assertEquals(4, found(FakePhone(30.0, cost = 6.0)).settings.multiplier)
        assertEquals(3, found(FakePhone(40.0, cost = 6.0)).settings.multiplier)
        // 30 x 3 = 90 does not divide 120, and x4 is too heavy here.
        assertEquals(2, found(FakePhone(30.0, cost = 17.0)).settings.multiplier)
        assertEquals(2, found(FakePhone(45.0, hz = 90.0, cost = 6.0)).settings.multiplier)
    }

    @Test fun menusAndLoadingScreensGiveNoAnswer() {
        assertTrue(run(FakePhone(3.0)) is TuneResult.NoMotion)
        assertTrue(run(FakePhone(30.0, pausedWindows = 99)) is TuneResult.Unsteady)
    }

    @Test fun shortFreezeIsRepeatedNotBlamed() {
        assertEquals(found(FakePhone(30.0, hz = 60.0)).settings,
            found(FakePhone(30.0, hz = 60.0, pausedWindows = 2)).settings)
    }

    @Test fun heavierSceneIsNotBlamedOnTheSettings() {
        // The game drops from 60 to 48 on its own after the first look.
        val r = found(FakePhone(60.0, cost = 6.0, scene = { if (it > 1) 0.8 else 1.0 }))
        assertTrue(r.settings.flowScale >= 0.5f)
        assertEquals(48.0, r.gameFps, 1.0)
    }

    @Test fun calmerPacingOnlyWhenLowLatencyIsUneven() {
        assertEquals(PacingPreset.LOW_LATENCY, found(FakePhone(30.0, hz = 60.0)).settings.pacing)
        assertEquals(PacingPreset.BALANCED, found(FakePhone(30.0, hz = 60.0, unevenLow = 15.0)).settings.pacing)
    }

    @Test fun fixedCaptureNeverChangesResolution() {
        val p = FakePhone(30.0, hz = 60.0, cost = 30.0, canScaleCapture = false)
        run(p)
        assertTrue(p.tested.isNotEmpty() && p.tested.all { it.capturePct == 100 })
    }

    @Test fun randomPhonesNeverGetSettingsTheyCannotHold() {
        val rnd = Random(1)
        var found = 0
        repeat(20_000) {
            val p = FakePhone(
                game = 15 + rnd.nextDouble() * 130, hz = listOf(60.0, 90.0, 120.0, 144.0)[rnd.nextInt(4)],
                cost = 2 + rnd.nextDouble() * 60, unevenLow = rnd.nextDouble() * 20,
                noise = 0.02, slowdown = rnd.nextDouble() * 0.01, canScaleCapture = rnd.nextInt(5) > 0,
            )
            val r = run(p)
            assertTrue(p.calls < 60)
            if (r is TuneResult.Found) {
                found++
                val interval = 1000 / p.game
                assertTrue("$r", p.busy(r.settings) < interval)
                assertTrue("$r", r.gameFps * r.settings.multiplier <= p.hz * 1.12)
            }
        }
        assertTrue("found $found", found > 4_000)
    }

    @Test fun presetTextRoundTripsAndSkipsRubbish() {
        val v = mapOf<String, Any>("a" to true, "b" to 3, "c" to 0.5f, "d" to "low_latency", "e" to "")
        assertEquals(v, PresetCodec.decode(PresetCodec.encode(v)))
        assertEquals(mapOf("b" to 3), PresetCodec.decode("junk\nb\ti\t3\nx\ti\tnope\ny\tz\t1\n"))
        assertTrue(PresetCodec.decode("").isEmpty())
    }
}

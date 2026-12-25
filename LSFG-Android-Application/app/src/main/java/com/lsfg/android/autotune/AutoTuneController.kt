package com.lsfg.android.autotune

import android.util.Log
import com.lsfg.android.prefs.LsfgPreferences
import com.lsfg.android.prefs.TuneSettings
import com.lsfg.android.session.NativeBridge
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread
import kotlin.math.abs

/**
 * Runs [AutoTunePlanner] against the running session. Test settings only live in
 * [LsfgPreferences.sessionOverride], so a cancelled or crashed run leaves the saved settings alone.
 */
object AutoTuneController {
    private const val TAG = "AutoTune"
    private const val WINDOW_SEC = 9
    private const val SETTLE_MS = 3_500L
    private const val BASE_SETTLE_MS = 1_500L

    sealed class State {
        data object Idle : State()
        /** Session is up; waiting for the user to say they are in the game. */
        data object Waiting : State()
        data class Running(val step: Int, val settings: TuneSettings?, val startedAtMs: Long, val durationMs: Long) : State()
        data class Done(val pkg: String, val result: TuneResult) : State()
        data class Failed(val message: String) : State()
    }

    interface Hooks {
        /** Apply the session settings; returns once frame generation runs again, false if it does not. */
        fun reinitAndWait(): Boolean
        fun setPaused(paused: Boolean)
        fun displayHz(): Double
        fun panelHz(): Double
        fun canScaleCapture(): Boolean
        fun onFinished()
    }

    private val ref = AtomicReference<State>(State.Idle)
    @Volatile private var worker: Thread? = null
    @Volatile private var cancelled = false

    /** The outcome was on screen already, so the home screen need not lead there again. */
    @Volatile var outcomeSeen = true

    val state: State get() = ref.get()
    val isActive: Boolean get() = state.let { it is State.Waiting || it is State.Running }

    fun waitForUser() { cancelled = false; outcomeSeen = false; ref.set(State.Waiting) }

    fun acknowledge() { if (!isActive) ref.set(State.Idle) }

    /** Frame generation is not available, so there is nothing to tune. */
    fun fail(message: String) { if (!isActive) { outcomeSeen = false; ref.set(State.Failed(message)) } }

    /** The session ended under us (user stopped it, capture revoked). Safe to call at any time. */
    fun cancel(reason: String = "The session was stopped before the test finished.") {
        if (!isActive) return
        cancelled = true
        LsfgPreferences.sessionOverride = null
        ref.set(State.Failed(reason))
        worker?.interrupt()
    }

    fun start(pkg: String, hooks: Hooks) {
        if (!ref.compareAndSet(State.Waiting, State.Running(1, null, System.currentTimeMillis(), 1L))) return
        worker = thread(name = "lsfg-autotune", isDaemon = true) {
            val end: State = try {
                State.Done(pkg, AutoTunePlanner(Probe(hooks)).run())
            } catch (_: InterruptedException) {
                State.Failed("Stopped.")
            } catch (t: Throwable) {
                Log.e(TAG, "auto setup failed", t)
                State.Failed(t.message ?: t.javaClass.simpleName)
            }
            worker = null
            if (cancelled) return@thread
            LsfgPreferences.sessionOverride = null
            Log.i(TAG, "finished: $end")
            ref.set(end)
            hooks.onFinished()
        }
    }

    private class Probe(private val hooks: Hooks) : TuneProbe {
        private var step = 0
        override val panelHz: Double get() = hooks.panelHz()
        override val canScaleCapture: Boolean get() = hooks.canScaleCapture()

        override fun baseline(): Measurement {
            begin(null, BASE_SETTLE_MS)
            hooks.setPaused(true)
            try {
                pause(BASE_SETTLE_MS)
                return collect().also { Log.i(TAG, "step $step game alone: $it") }
            } finally {
                hooks.setPaused(false)
            }
        }

        override fun measure(s: TuneSettings): Measurement {
            begin(s, SETTLE_MS)
            LsfgPreferences.sessionOverride = s
            if (cancelled) { LsfgPreferences.sessionOverride = null; throw InterruptedException() }
            if (!hooks.reinitAndWait()) error("Frame generation could not restart with $s")
            pause(SETTLE_MS)
            return collect().also { Log.i(TAG, "step $step $s: $it") }
        }

        private fun begin(s: TuneSettings?, settleMs: Long) {
            if (cancelled) throw InterruptedException()
            step++
            ref.getAndUpdate {
                if (it is State.Running) State.Running(step, s, System.currentTimeMillis(), settleMs + WINDOW_SEC * 1000L) else it
            }
        }

        private fun pause(ms: Long) {
            if (cancelled) throw InterruptedException()
            Thread.sleep(ms)
        }

        /** One-second windows, summarised by their median so one hitch does not decide a step. */
        private fun collect(): Measurement {
            val src = ArrayList<Double>(); val gen = ArrayList<Double>(); val post = ArrayList<Double>()
            val lat = ArrayList<Double>(); val busy = ArrayList<Double>(); val gaps = ArrayList<Long>()
            var hz = hooks.displayHz()
            var reset = false
            val ring = LongArray(128); val prof = LongArray(6); val stats = LongArray(25)
            repeat(WINDOW_SEC) {
                val t0 = System.nanoTime()
                val c0 = counters()
                pause(1000L)
                val c1 = counters()
                val sec = (System.nanoTime() - t0) / 1e9
                val d = LongArray(3) { i -> c1[i] - c0[i] }
                if (d.any { v -> v < 0 }) { reset = true; return@repeat }
                src += d[0] / sec; gen += d[1] / sec; post += d[2] / sec
                NativeBridge.getAverageLatencyMs().takeIf { v -> v > 0 }?.let(lat::add)
                if (NativeBridge.getProfileWindowNs(prof) >= 6 && prof[5] > 0) busy += prof[4] / 1e6 / prof[5]
                val n = NativeBridge.getRecentPostIntervalsNs(ring)
                for (i in 0 until minOf(n.toLong(), d[2]).toInt()) gaps += ring[i]
                hz = maxOf(hz, hooks.displayHz())
                if (NativeBridge.getPipelineStats(stats) >= 14 && stats[13] > 0) hz = maxOf(hz, 1e9 / stats[13])
            }
            val s = median(src) ?: 0.0
            // The game froze, loaded or sat in a menu for part of the window.
            val calm = src.count { v -> v >= s * 0.6 } >= WINDOW_SEC * 2 / 3
            return Measurement(
                sourceFps = s, generatedFps = median(gen) ?: 0.0, postedFps = median(post) ?: 0.0,
                latencyMs = median(lat), busyMs = median(busy), unevenPct = uneven(gaps),
                refreshHz = hz, steady = calm && !reset,
            )
        }

        private fun counters() = longArrayOf(
            NativeBridge.getUniqueCaptureCount(), NativeBridge.getGeneratedFrameCount(), NativeBridge.getPostedFrameCount())

        private fun uneven(gaps: List<Long>): Double? {
            if (gaps.size < 20) return null
            val mid = gaps.sorted()[gaps.size / 2]
            return gaps.count { abs(it - mid) > mid / 2 } * 100.0 / gaps.size
        }

        private fun median(v: List<Double>): Double? {
            if (v.isEmpty()) return null
            val s = v.sorted()
            return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2
        }
    }
}

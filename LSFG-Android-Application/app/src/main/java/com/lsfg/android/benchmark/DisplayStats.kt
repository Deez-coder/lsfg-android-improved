package com.lsfg.android.benchmark

import com.lsfg.android.session.NativeBridge

/**
 * Records when the overlay's TextureView actually latches a new frame
 * (SurfaceTexture.updateTexImage -> TextureView.onSurfaceTextureUpdated), on the
 * monotonic clock. That is the last point the app can observe, so the intervals
 * between records describe what the display pipeline really received, as opposed
 * to the native "post" timestamps which only say when a buffer was queued. Posts
 * that never produce a record were overwritten before being shown.
 *
 * Each record also stores, for latency staging:
 *  - age: time since the newest native post (post -> latch: UI-thread / compositor hand-over),
 *  - total: time since the capture timestamp of that post's source frame (capture -> latch).
 *
 * Single writer (UI thread), any reader. The ring holds ~8k records, far more
 * than the 100 ms benchmark sampler can miss.
 */
object DisplayStats {
    private const val SIZE = 8192
    private const val MASK = SIZE - 1L
    private val stamps = LongArray(SIZE)
    private val ages = LongArray(SIZE)
    private val totals = LongArray(SIZE)
    private val postToShown = LongArray(SIZE)
    private val capToShown = LongArray(SIZE)

    @Volatile
    private var count: Long = 0L

    /**
     * Expected on-screen time (CLOCK_MONOTONIC ns) of the UI frame being drawn, from the
     * Choreographer frame timeline (API 33+). Set once per frame by the overlay's vsync callback,
     * before that frame's traversal runs, so [record] sees the value of the same frame. 0 = unknown.
     */
    @Volatile
    var expectedPresentNs: Long = 0L

    /** Call from the UI thread whenever the TextureView latched a frame. */
    fun record(nowNs: Long) {
        val post = NativeBridge.getLastPostNs()
        val cap = NativeBridge.getLastPostCaptureNs()
        val shown = expectedPresentNs
        val c = count
        val i = (c and MASK).toInt()
        stamps[i] = nowNs
        ages[i] = if (post > 0L) nowNs - post else -1L
        totals[i] = if (cap > 0L) nowNs - cap else -1L
        // ESTIMATE of post/capture -> on screen: the system's own prediction of when this UI frame
        // (which carries the latched buffer) reaches the display.
        postToShown[i] = if (shown > 0L && post > 0L && shown >= post) shown - post else -1L
        capToShown[i] = if (shown > 0L && cap > 0L && shown >= cap) shown - cap else -1L
        count = c + 1
    }

    fun count(): Long = count

    private fun slice(src: LongArray, from: Long, to: Long): LongArray {
        val end = minOf(to, count)
        val start = maxOf(from, end - SIZE)
        if (end <= start) return LongArray(0)
        return LongArray((end - start).toInt()) { i -> src[((start + i) and MASK).toInt()] }
    }

    /** Timestamps of records [from, to), oldest first, clipped to what the ring still holds. */
    fun since(from: Long, to: Long = count): LongArray = slice(stamps, from, to)
    fun agesSince(from: Long, to: Long = count): LongArray = slice(ages, from, to)
    fun totalsSince(from: Long, to: Long = count): LongArray = slice(totals, from, to)
    fun postToShownSince(from: Long, to: Long = count): LongArray = slice(postToShown, from, to)
    fun captureToShownSince(from: Long, to: Long = count): LongArray = slice(capToShown, from, to)
}

/** Capture delivery latency: SurfaceFlinger buffer timestamp -> ImageReader callback, in ns. */
object CaptureStats {
    private const val SIZE = 4096
    private const val MASK = SIZE - 1L
    private val deliveries = LongArray(SIZE)

    @Volatile
    private var count: Long = 0L

    /** Capture-thread only. */
    fun record(deliveryNs: Long) {
        val c = count
        deliveries[(c and MASK).toInt()] = deliveryNs
        count = c + 1
    }

    fun count(): Long = count

    fun since(from: Long, to: Long = count): LongArray {
        val end = minOf(to, count)
        val start = maxOf(from, end - SIZE)
        if (end <= start) return LongArray(0)
        return LongArray((end - start).toInt()) { i -> deliveries[((start + i) and MASK).toInt()] }
    }
}

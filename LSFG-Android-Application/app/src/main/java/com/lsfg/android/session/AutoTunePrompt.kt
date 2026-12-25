package com.lsfg.android.session

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import com.lsfg.android.prefs.LsfgPreferences

/** Small panel over the game: Auto setup starts when the user says they are playing. */
@SuppressLint("SetTextI18n")
class AutoTunePrompt(private val ctx: Context, private val onStart: () -> Unit, private val onCancel: () -> Unit) {
    // Same layer as the overlay and the settings icon: with the trusted overlay on, those sit above
    // ordinary app overlays and the first generated frame would cover this panel.
    private val trustedHost: Context? =
        LsfgAccessibilityService.instance?.takeIf { LsfgPreferences(ctx).load().trustedOverlay }
    private val wm = (trustedHost ?: ctx).getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private var view: LinearLayout? = null

    fun show() {
        if (view != null) return
        val d = ctx.resources.displayMetrics.density
        fun dp(v: Int) = (v * d).toInt()
        val panel = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(8))
            background = GradientDrawable().apply { setColor(0xF0181A20.toInt()); cornerRadius = 16 * d }
            addView(TextView(ctx).apply {
                text = "Auto setup\nGet into real gameplay, then tap Start and keep moving."
                setTextColor(Color.WHITE)
                textSize = 14f
            })
            addView(LinearLayout(ctx).apply {
                addView(Button(ctx).apply { text = "Start"; setOnClickListener { hide(); onStart() } })
                addView(Button(ctx).apply { text = "Cancel"; setOnClickListener { hide(); onCancel() } })
            })
        }
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT, WindowManager.LayoutParams.WRAP_CONTENT,
            if (trustedHost != null) WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY
            else WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE, PixelFormat.TRANSLUCENT,
        ).apply { gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL; y = dp(32) }
        runCatching { wm.addView(panel, lp); view = panel }
            .onSuccess { LsfgLog.i("AutoTunePrompt", "start panel shown, trusted=${trustedHost != null}") }
            .onFailure { LsfgLog.e("AutoTunePrompt", "could not show the start panel", it); onCancel() }
    }

    fun hide() {
        if (view != null) LsfgLog.i("AutoTunePrompt", "start panel closed")
        view?.let { v -> runCatching { wm.removeView(v) } }
        view = null
    }
}

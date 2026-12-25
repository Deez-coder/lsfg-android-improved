package com.lsfg.android.prefs

import android.content.Context
import android.content.SharedPreferences

/**
 * Settings remembered per app.
 *
 * The live settings always belong to one owner: an app that has its own preset, or the shared
 * default. [switchTo] stores the live settings under their current owner and loads the ones of the
 * app about to be used, so changing a setting while a game's preset is loaded changes that game's
 * preset and nothing else. Apps without a preset use the shared default.
 */
class AppPresets(ctx: Context) {
    private val app = ctx.applicationContext
    private val live: SharedPreferences =
        app.getSharedPreferences(LsfgPreferences.FILE, Context.MODE_PRIVATE)
    private val store: SharedPreferences = app.getSharedPreferences(FILE, Context.MODE_PRIVATE)

    /** App whose preset is loaded in the live settings, null = the shared default. */
    val owner: String? get() = live.getString(LsfgPreferences.KEY_PRESET_OWNER, null)

    /** [pkg] has its own settings and uses them. */
    fun has(pkg: String?): Boolean = saved(pkg) && !store.getBoolean(OFF + pkg, false)

    /** Own settings are stored for [pkg], in use or not. */
    fun saved(pkg: String?): Boolean = pkg != null && store.contains(slot(pkg))

    fun list(): List<String> =
        store.all.keys.filter { it.startsWith(APP) }.map { it.removePrefix(APP) }.sorted()

    /** Load the settings to use for [pkg]. Returns true when the live settings changed owner. */
    fun switchTo(pkg: String?): Boolean = synchronized(LOCK) {
        val next = pkg?.takeIf { has(it) }
        if (next == owner) return false
        saveLive()
        load(next)
        true
    }

    /**
     * Use [pkg]'s own settings, or the shared ones. Its own settings are kept either way; the first
     * time they start as a copy of the shared ones.
     */
    fun use(pkg: String, own: Boolean): Unit = synchronized(LOCK) {
        if (own) {
            if (saved(pkg)) store.edit().remove(OFF + pkg).commit() else create(pkg)
            switchTo(pkg)
        } else if (has(pkg)) {
            if (owner == pkg) switchTo(null)
            store.edit().putBoolean(OFF + pkg, true).commit()
        }
        Unit
    }

    private fun create(pkg: String) {
        // Bring in whatever pkg uses today (the default), and keep the default as it is.
        switchTo(pkg)
        saveLive()
        store.edit().putString(slot(pkg), PresetCodec.encode(snapshot())).commit()
        live.edit().putString(LsfgPreferences.KEY_PRESET_OWNER, pkg).commit()
    }

    /** Forget [pkg]'s preset; it goes back to the shared default. */
    fun remove(pkg: String): Unit = synchronized(LOCK) {
        val wasLoaded = owner == pkg
        if (wasLoaded) load(null)
        store.edit().remove(slot(pkg)).remove(TUNED + pkg).remove(OFF + pkg).commit()
        Unit
    }

    /**
     * Store a result of Auto setup as [pkg]'s own settings and use them.
     * [directDisplay] true turns Direct display on for this app too; false leaves it as it was.
     */
    fun saveTuned(pkg: String, s: TuneSettings, directDisplay: Boolean = false): Unit = synchronized(LOCK) {
        use(pkg, own = true)
        val p = LsfgPreferences(app)
        p.setLsfgEnabled(true)
        p.setMultiplier(s.multiplier)
        p.setFlowScale(s.flowScale)
        p.captureScalePercent = s.capturePct
        p.setPacingPreset(s.pacing)
        if (directDisplay) p.directDisplay = true
        store.edit().putBoolean(TUNED + pkg, true).putString(slot(pkg), PresetCodec.encode(snapshot())).commit()
        Unit
    }

    fun isTuned(pkg: String): Boolean = store.getBoolean(TUNED + pkg, false)

    /** One-line description of [pkg]'s own settings, or of the shared ones for null. */
    fun summary(pkg: String?): String {
        val v = if (owner == pkg) snapshot()
            else PresetCodec.decode(store.getString(pkg?.let(::slot) ?: DEFAULT, "") ?: "")
        if (v[LsfgPreferences.KEY_LSFG_ENABLED] == false) return "Frame generation off"
        val direct = if (v[LsfgPreferences.KEY_DIRECT_DISPLAY] == true) " · Direct display" else ""
        val mult = v[LsfgPreferences.KEY_MULTIPLIER] as? Int ?: 2
        val flow = v[LsfgPreferences.KEY_FLOW_SCALE] as? Float ?: 1.0f
        val cap = v[LsfgPreferences.KEY_CAPTURE_SCALE] as? Int ?: 100
        val pacing = PacingPreset.fromPref(v[LsfgPreferences.KEY_PACING_PRESET] as? String)
        return "${mult}× · flow ${"%.2f".format(flow)} · capture $cap% · ${pacing.displayName()}$direct"
    }

    private fun snapshot(): Map<String, Any> {
        val all = live.all
        return LsfgPreferences.PRESET_KEYS.mapNotNull { k -> all[k]?.let { k to it } }.toMap()
    }

    private fun saveLive() {
        val o = owner
        // An owner whose preset is gone must not be brought back to life.
        if (o != null && !has(o)) return
        store.edit().putString(o?.let(::slot) ?: DEFAULT, PresetCodec.encode(snapshot())).commit()
    }

    private fun load(pkg: String?) {
        val raw = store.getString(pkg?.let(::slot) ?: DEFAULT, null)
        val e = live.edit()
        if (raw != null) {
            val values = PresetCodec.decode(raw)
            for (k in LsfgPreferences.PRESET_KEYS) {
                when (val v = values[k]) {
                    is Boolean -> e.putBoolean(k, v)
                    is Int -> e.putInt(k, v)
                    is Float -> e.putFloat(k, v)
                    is String -> e.putString(k, v)
                    // Not in the preset: the built-in default applied when it was saved.
                    else -> e.remove(k)
                }
            }
        }
        if (pkg == null) e.remove(LsfgPreferences.KEY_PRESET_OWNER)
        else e.putString(LsfgPreferences.KEY_PRESET_OWNER, pkg)
        // Values and owner change in one write, so a crash cannot leave them disagreeing.
        e.commit()
    }

    private fun slot(pkg: String) = APP + pkg

    companion object {
        private val LOCK = Any()
        private const val FILE = "lsfg_app_presets"
        private const val DEFAULT = "default"
        private const val APP = "app:"
        private const val TUNED = "tuned:"
        private const val OFF = "off:"
    }
}

/** What Auto setup varies. Everything else stays as the user set it. */
data class TuneSettings(
    val multiplier: Int,
    val flowScale: Float,
    val capturePct: Int,
    val pacing: PacingPreset,
)

fun PacingPreset.displayName(): String = when (this) {
    PacingPreset.LOW_LATENCY -> "Low latency"
    PacingPreset.BALANCED -> "Balanced"
    PacingPreset.SMOOTH -> "Smooth"
    PacingPreset.CUSTOM -> "Custom pacing"
}

/** Typed settings as text, one "key<TAB>type<TAB>value" per line. Unreadable lines are skipped. */
object PresetCodec {
    fun encode(values: Map<String, Any>): String = values.entries.mapNotNull { (k, v) ->
        when (v) {
            is Boolean -> "$k\tb\t$v"
            is Int -> "$k\ti\t$v"
            is Float -> "$k\tf\t$v"
            is String -> if ('\n' in v || '\t' in v) null else "$k\ts\t$v"
            else -> null
        }
    }.joinToString("\n")

    fun decode(raw: String): Map<String, Any> = raw.split('\n').mapNotNull { line ->
        val p = line.split('\t', limit = 3)
        if (p.size != 3) return@mapNotNull null
        val v: Any? = when (p[1]) {
            "b" -> p[2].toBooleanStrictOrNull()
            "i" -> p[2].toIntOrNull()
            "f" -> p[2].toFloatOrNull()
            "s" -> p[2]
            else -> null
        }
        v?.let { p[0] to it }
    }.toMap()
}

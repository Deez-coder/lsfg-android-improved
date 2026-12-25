package com.lsfg.android.ui

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.media.projection.MediaProjectionConfig
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.navigation.NavHostController
import com.lsfg.android.autotune.AutoTuneController
import com.lsfg.android.autotune.TuneResult
import com.lsfg.android.prefs.AppPresets
import com.lsfg.android.prefs.CaptureSource
import com.lsfg.android.prefs.LsfgPreferences
import com.lsfg.android.prefs.displayName
import com.lsfg.android.session.LsfgForegroundService
import com.lsfg.android.ui.components.LsfgCard
import com.lsfg.android.ui.components.LsfgSecondaryButton
import com.lsfg.android.ui.components.LsfgTopBar
import com.lsfg.android.ui.components.ToggleRow
import kotlin.math.roundToInt
import kotlinx.coroutines.delay

private fun appLabel(ctx: Context, pkg: String): String = runCatching {
    ctx.packageManager.getApplicationLabel(ctx.packageManager.getApplicationInfo(pkg, 0)).toString()
}.getOrDefault(pkg)

/** Settings remembered per app, and Auto setup which finds them. */
@Composable
fun AppPresetsScreen(nav: NavHostController) {
    val ctx = LocalContext.current
    val prefs = remember { LsfgPreferences(ctx) }
    val presets = remember { AppPresets(ctx) }
    val state by remember { produceConfigState(prefs) }.collectAsState()
    var version by remember { mutableIntStateOf(0) }
    var tune by remember { mutableStateOf(AutoTuneController.state) }
    var busy by remember { mutableStateOf(LsfgForegroundService.sessionRunning) }
    var error by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(Unit) {
        while (true) {
            tune = AutoTuneController.state
            busy = LsfgForegroundService.sessionRunning
            if (tune is AutoTuneController.State.Done || tune is AutoTuneController.State.Failed) {
                AutoTuneController.outcomeSeen = true
            }
            delay(250)
        }
    }
    fun changed() { refreshConfigState(prefs); version++ }

    val target = state.targetPackage
    fun launchTarget() {
        target?.let { ctx.packageManager.getLaunchIntentForPackage(it) }
            ?.let { ctx.startActivity(it.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
    }
    val projection = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        val data = result.data
        if (result.resultCode != Activity.RESULT_OK || data == null || target == null) {
            error = "Screen capture was not allowed, so nothing was tested."
        } else {
            launchTarget()
            ContextCompat.startForegroundService(ctx, LsfgForegroundService.buildStartIntent(
                ctx = ctx, resultCode = result.resultCode, resultData = data, targetPackage = target,
                fpsCounter = false, captureSource = CaptureSource.MEDIA_PROJECTION,
            ).putExtra(LsfgForegroundService.EXTRA_AUTO_TUNE, true))
        }
    }
    fun startAutoSetup() {
        error = null
        AutoTuneController.acknowledge()
        if (!Settings.canDrawOverlays(ctx)) {
            error = "Allow display over other apps first, then try again."
            ctx.startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${ctx.packageName}"))
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            return
        }
        when (state.captureSource) {
            CaptureSource.MEDIA_PROJECTION -> {
                val mpm = ctx.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                projection.launch(
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE)
                        mpm.createScreenCaptureIntent(MediaProjectionConfig.createConfigForUserChoice())
                    else mpm.createScreenCaptureIntent())
            }
            else -> {
                launchTarget()
                val i = if (state.captureSource == CaptureSource.ROOT)
                    LsfgForegroundService.buildRootStartIntent(ctx, target, false)
                else LsfgForegroundService.buildShizukuStartIntent(ctx, target, false)
                ContextCompat.startForegroundService(ctx, i.putExtra(LsfgForegroundService.EXTRA_AUTO_TUNE, true))
            }
        }
    }

    Column(
        modifier = Modifier.fillMaxSize().verticalScroll(rememberScrollState()).statusBarsPadding()
            .padding(horizontal = 20.dp).padding(bottom = 32.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        LsfgTopBar(title = "Game preset", onBack = { nav.popBackStack() })

        if (target == null) {
            LsfgCard {
                Text("Pick a game first, then set it up here.")
                Spacer(Modifier.height(12.dp))
                Button(onClick = { nav.navigate(Routes.APP_PICKER) }) { Text("Pick a game") }
            }
        } else {
            val name = remember(target) { appLabel(ctx, target) }

            (tune as? AutoTuneController.State.Done)?.let { done ->
                ResultCard(
                    name = remember(done.pkg) { appLabel(ctx, done.pkg) },
                    result = done.result,
                    enabled = !busy,
                    offerDirect = remember(done) { prefs.optimizedPipeline && !prefs.directDisplay },
                    onUse = { s, direct ->
                        prefs.setTargetPackage(done.pkg)
                        presets.saveTuned(done.pkg, s, direct)
                        AutoTuneController.acknowledge()
                        tune = AutoTuneController.state
                        changed()
                    },
                    onDismiss = { AutoTuneController.acknowledge(); tune = AutoTuneController.state },
                )
            }
            (tune as? AutoTuneController.State.Failed)?.let {
                LsfgCard(modifier = Modifier.fillMaxWidth()) { Text("Auto setup did not finish. ${it.message} Your settings were not changed.") }
            }

            val own = remember(version, target, busy) { presets.has(target) }
            val saved = remember(version, target, busy) { presets.saved(target) }
            LsfgCard {
                Text("Settings $name uses", style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.height(8.dp))
                SettingsChoice(
                    title = "Only for $name" + if (saved && presets.isTuned(target)) " (from Auto setup)" else "",
                    detail = if (saved) presets.summary(target)
                        else "Nothing saved yet. Run Auto setup, or tap here to start with a copy of the shared settings.",
                    selected = own,
                    enabled = !busy,
                    onClick = { presets.use(target, own = true); changed() },
                )
                SettingsChoice(
                    title = "Shared with other games",
                    detail = presets.summary(null),
                    selected = !own,
                    enabled = !busy,
                    onClick = { presets.use(target, own = false); changed() },
                )
                Spacer(Modifier.height(4.dp))
                Text(
                    if (busy) "Stop the session to switch." else "Loads by itself when you start a session.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Row {
                    TextButton(onClick = { nav.navigate(Routes.PARAMS_FRAMEGEN_PACING) }) { Text("Change these settings") }
                    if (saved && !own) {
                        TextButton(enabled = !busy, onClick = { presets.remove(target); changed() }) { Text("Delete saved") }
                    }
                }
            }

            LsfgCard {
                Text("Auto setup", style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.height(4.dp))
                Text(
                    "Tries different settings while you play $name and recommends the best ones this phone " +
                        "can hold. Takes 1 to 3 minutes. It measures speed, delay and smoothness; it cannot judge " +
                        "how the picture looks.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(12.dp))
                LsfgSecondaryButton(
                    text = if (busy) "Session running" else "Start Auto setup",
                    onClick = ::startAutoSetup,
                    enabled = state.shadersReady && !busy,
                    leadingIcon = Icons.Filled.Speed,
                    modifier = Modifier.fillMaxWidth(),
                )
                val note = error ?: if (!state.shadersReady) "Set up Lossless.dll first (step 1)." else null
                note?.let {
                    Spacer(Modifier.height(8.dp))
                    Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                }
            }

        }

        val all = remember(version, busy) { presets.list() }.filter { it != target }
        if (all.isNotEmpty()) {
            LsfgCard {
                Text("Other saved games", style = MaterialTheme.typography.titleMedium)
                for (pkg in all) {
                    Spacer(Modifier.height(12.dp))
                    Text(remember(pkg) { appLabel(ctx, pkg) } + (if (presets.isTuned(pkg)) " (from Auto setup)" else "") +
                        (if (!presets.has(pkg)) " (not in use)" else ""))
                    Text(presets.summary(pkg), style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Row {
                        TextButton(enabled = !busy, onClick = {
                            prefs.setTargetPackage(pkg)
                            presets.switchTo(pkg)
                            changed()
                        }) { Text("Select") }
                        TextButton(enabled = !busy, onClick = { presets.remove(pkg); changed() }) { Text("Remove") }
                    }
                }
            }
        }
    }
}

@Composable
private fun ResultCard(
    name: String,
    result: TuneResult,
    enabled: Boolean,
    offerDirect: Boolean,
    onUse: (com.lsfg.android.prefs.TuneSettings, Boolean) -> Unit,
    onDismiss: () -> Unit,
) {
    // The result appears over the game, so a tap meant for the game must not answer it.
    var armed by remember(result) { mutableStateOf(false) }
    LaunchedEffect(result) { delay(1_500); armed = true }
    LsfgCard(accent = true, modifier = Modifier.fillMaxWidth()) {
        when (result) {
            is TuneResult.Found -> {
                val s = result.settings
                Text("Best settings for $name", style = MaterialTheme.typography.titleMedium)
                Spacer(Modifier.height(8.dp))
                Text("${result.gameFps.roundToInt()} fps → ${result.shownFps.roundToInt()} fps")
                Text("Multiplier ${s.multiplier}×")
                Text("Flow scale ${"%.2f".format(s.flowScale)}")
                Text("Capture resolution ${s.capturePct}%")
                Text("Pacing ${s.pacing.displayName()}")
                result.latencyMs?.let { Text("Processing delay about ${it.roundToInt()} ms") }
                if (result.tight) {
                    Spacer(Modifier.height(8.dp))
                    Text("This is close to the phone's limit. It may stutter once the phone gets hot.",
                        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                }
                // Auto setup can neither measure its gain nor notice picture or touch problems, so the user decides.
                var direct by remember { mutableStateOf(false) }
                if (offerDirect) {
                    Spacer(Modifier.height(8.dp))
                    ToggleRow(
                        icon = Icons.Filled.Speed,
                        title = "Want lower delay? Try Direct display",
                        description = "Not part of the test. If the picture looks wrong or touches do not reach the " +
                            "game, turn it off again under Change these settings.",
                        checked = direct,
                        onCheckedChange = { direct = it },
                    )
                }
                Spacer(Modifier.height(12.dp))
                Row {
                    Button(enabled = enabled && armed, onClick = { onUse(s, direct) }) { Text("Use for $name") }
                    TextButton(enabled = armed, onClick = onDismiss) { Text("Not now") }
                }
            }
            else -> {
                Text(when (result) {
                    is TuneResult.NoRoom -> "$name already runs at ${result.gameFps.roundToInt()} fps and the screen " +
                        "shows ${result.refreshHz.roundToInt()}. There is no room for extra frames. A lower fps limit in " +
                        "the game, or a higher refresh rate in the phone's settings, would change that."
                    TuneResult.NoMotion -> "There was too little movement to measure. Try again during real gameplay."
                    TuneResult.Unsteady -> "The game kept pausing or loading, so the numbers could not be trusted. " +
                        "Try again somewhere you can keep playing for a few minutes."
                    is TuneResult.TooHeavy -> "$name leaves too little power for frame generation on this phone, even at " +
                        "the lightest settings. Lowering the game's graphics settings may help."
                    is TuneResult.Found -> ""
                })
                TextButton(onClick = onDismiss) { Text("OK") }
            }
        }
    }
}

/** One of two settings sets, marked when it is the one in use. */
@Composable
private fun SettingsChoice(title: String, detail: String, selected: Boolean, enabled: Boolean, onClick: () -> Unit) {
    Row(
        verticalAlignment = Alignment.CenterVertically,
        modifier = Modifier.fillMaxWidth()
            .selectable(selected = selected, enabled = enabled, role = Role.RadioButton, onClick = onClick)
            .padding(vertical = 8.dp),
    ) {
        RadioButton(selected = selected, onClick = null, enabled = enabled, modifier = Modifier.padding(end = 12.dp))
        Column(Modifier.weight(1f)) {
            Text(title)
            Text(detail, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (selected) {
                Text("In use", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
            }
        }
    }
}

package com.huybik.speechlive.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.DownloadForOffline
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.huybik.speechlive.LiveSession
import com.huybik.speechlive.ModelStore
import com.huybik.speechlive.Release
import com.huybik.speechlive.gb
import com.huybik.speechlive.progressText

private val SECTION = RoundedCornerShape(12.dp)
private val SHEET = RoundedCornerShape(topStart = 12.dp, topEnd = 12.dp)

/**
 * A sheet over the conversation, as on the iPhone: its title and Done, and its sections scrolling
 * under them; with onBack, a back arrow too (and the system back goes there instead of closing).
 */
@Composable
fun Sheet(title: String, onDone: () -> Unit, onBack: (() -> Unit)? = null, content: @Composable ColumnScope.() -> Unit) {
    BackHandler(onBack = onBack ?: onDone)
    Box(Modifier.fillMaxSize().padding(top = 10.dp).background(Color(0xFF0B0E18), SHEET)) {
        Column(Modifier.fillMaxSize()) {
            Box(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp)) {
                if (onBack != null) {
                    IconButton(onClick = onBack, modifier = Modifier.align(Alignment.CenterStart)) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, "Back", tint = Theme.mint)
                    }
                }
                Text(title, color = Theme.text, fontSize = 17.sp, fontWeight = FontWeight.SemiBold, maxLines = 1,
                    overflow = TextOverflow.Ellipsis, modifier = Modifier.align(Alignment.Center).padding(horizontal = 72.dp))
                TextButton(onClick = onDone, modifier = Modifier.align(Alignment.CenterEnd)) {
                    Text("Done", color = Theme.mint, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                }
            }
            Column(
                Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp).navigationBarsPadding(),
                content = content,
            )
        }
    }
}

/** Settings, as a sheet over the conversation, as on the iPhone. */
@Composable
fun SettingsScreen(store: ModelStore, session: LiveSession, onDone: () -> Unit) {
    LaunchedEffect(Unit) {
        store.refresh()
        store.loadReleases()
    }
    var removing by remember { mutableStateOf<ModelStore.Model?>(null) }
    val version = LocalContext.current.let { it.packageManager.getPackageInfo(it.packageName, 0).versionName ?: "" }
    Sheet("Settings", onDone) {
        Section(footer = "The microphone ignores the phone's own voice, so the translation can play on the speaker while you talk.") {
            ToggleRow("Speak translations aloud", session.speakAloud) { session.speakAloud = it }
        }
        Section(
            header = "Model",
            footer = when {
                store.chip == null ->
                    "No model is built for this phone's chip (${store.soc}). Models run on " +
                        ModelStore.chips.values.joinToString { it.name } + "."
                store.releasesError != null -> store.releasesError
                store.releases.any { r -> store.models.none { it.name == r.name } } ->
                    "Keep Speech Live open while a model downloads; Wi-Fi is best."
                else -> null
            },
        ) {
            val rows = store.releases.map { r -> r to store.models.firstOrNull { it.name == r.name } } +
                store.models.filter { m -> store.releases.none { it.name == m.name } }.map { null to it }  // copied in over USB
            rows.forEachIndexed { i, (release, model) ->
                if (i > 0) RowDivider()
                if (model != null) ModelRow(store, session, model) { removing = it } else ReleaseRow(store, release!!)
            }
        }
        Section(footer = "Each session's voice (what the microphone hears) and translation (what the phone plays) are saved as two WAV files on the same timeline, with the translation's text, in Android › data › com.huybik.speechlive › files › Sessions. The recordings button, right of the microphone, lists them to share or save.") {
            ToggleRow("Save session audio", session.saveAudio) { session.saveAudio = it }
        }
        Section(footer = "Time the model takes for each 80 ms of speech (under 80 ms keeps up), how far it is behind, the phone's temperature and the app's memory. While on, each session's measurements are saved in the same Sessions folder.") {
            ToggleRow("Show performance details", session.showDetails) { session.showDetails = it }
        }
        Section(footer = "Speech and translations stay on this phone. The network is used only to download models.") {
            InfoRow("Model", "Hibiki-Zero, Vietnamese ⇄ English")
            RowDivider()
            InfoRow("Licence", "CC BY-NC-SA 4.0")
            RowDivider()
            InfoRow("Version", version)
        }
    }
    removing?.let { model ->
        AlertDialog(
            onDismissRequest = { removing = null },
            title = { Text("Remove the model") },
            text = { Text("Remove ${model.name} (${gb(model.bytes)}) from this phone?") },
            confirmButton = {
                TextButton(onClick = {
                    store.delete(model)
                    removing = null
                }) { Text("Remove ${model.name}", color = Theme.coral) }
            },
            dismissButton = { TextButton(onClick = { removing = null }) { Text("Cancel", color = Theme.mint) } },
        )
    }
}

@Composable
fun Section(header: String? = null, footer: String? = null, content: @Composable () -> Unit) {
    if (header != null) {
        Text(header.uppercase(), color = Theme.muted, fontSize = 13.sp, modifier = Modifier.padding(start = 16.dp, bottom = 6.dp))
    }
    Column(Modifier.fillMaxWidth().background(Color(0xFF161A26), SECTION)) { content() }
    if (footer != null) {
        Text(footer, color = Theme.muted, fontSize = 13.sp, lineHeight = 17.sp,
            modifier = Modifier.padding(start = 16.dp, end = 16.dp, top = 6.dp))
    }
    Spacer(Modifier.height(24.dp))
}

@Composable
fun RowDivider() = HorizontalDivider(Modifier.padding(start = 16.dp), color = Color.White.copy(alpha = 0.08f))

@Composable
private fun ToggleRow(label: String, value: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = Theme.text, fontSize = 17.sp, modifier = Modifier.weight(1f))
        Switch(value, onChange, colors = SwitchDefaults.colors(
            checkedTrackColor = Theme.mint, checkedThumbColor = Color.White, uncheckedTrackColor = Color(0xFF39393D),
            uncheckedThumbColor = Color.White, uncheckedBorderColor = Color.Transparent,
        ))
    }
}

@Composable
private fun InfoRow(label: String, value: String) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp)) {
        Text(label, color = Theme.text, fontSize = 17.sp, modifier = Modifier.weight(1f))
        Text(value, color = Theme.muted, fontSize = 17.sp, textAlign = TextAlign.End)
    }
}

/** A model on the phone: tap it to use it; the trash button removes it. */
@Composable
private fun ModelRow(store: ModelStore, session: LiveSession, model: ModelStore.Model, onRemove: (ModelStore.Model) -> Unit) {
    Row(Modifier.fillMaxWidth().padding(end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Row(
            Modifier.weight(1f).clickable(enabled = !session.isActive) { store.select(model.name) }.padding(start = 16.dp, top = 10.dp, bottom = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(model.name, color = Theme.text, fontSize = 17.sp)
                Text(gb(model.bytes), color = Theme.muted, fontSize = 12.sp)
            }
            if (model.name == store.selectedName) Icon(Icons.Filled.Check, "In use", tint = Theme.mint)
        }
        Spacer(Modifier.width(8.dp))
        IconButton(onClick = { onRemove(model) }, enabled = !session.isActive && session.phase != LiveSession.Phase.Loading) {
            Icon(Icons.Filled.Delete, "Remove", tint = Theme.coral)
        }
    }
}

/** A release not on the phone: tap it to download it. */
@Composable
private fun ReleaseRow(store: ModelStore, release: Release) {
    when (val state = store.downloads[release.name]) {
        is ModelStore.Download.Running -> Column(
            Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(release.name, color = Theme.text, fontSize = 17.sp)
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                LinearProgressIndicator(
                    progress = { if (state.total > 0) state.done.toFloat() / state.total else 0f },
                    modifier = Modifier.weight(1f), color = Theme.mint, trackColor = Theme.muted.copy(alpha = 0.25f),
                )
                Text(progressText(state.done, state.total), color = Theme.muted, fontSize = 12.sp)
                Text("Cancel", color = Theme.mint, fontSize = 15.sp, modifier = Modifier.clickable { store.cancelDownload() })
            }
        }
        else -> Row(
            Modifier.fillMaxWidth().clickable(enabled = !store.isDownloading) { store.startDownload(release) }
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(release.name, color = Theme.text, fontSize = 17.sp)
                if (state is ModelStore.Download.Failed) {
                    Text(state.message, color = Theme.coral, fontSize = 12.sp)
                } else {
                    Text(release.size, color = Theme.muted, fontSize = 12.sp)
                }
            }
            Icon(if (state == null) Icons.Filled.DownloadForOffline else Icons.Filled.Refresh, if (state == null) "Download" else "Try Again",
                tint = Theme.mint, modifier = Modifier.size(26.dp))
        }
    }
}

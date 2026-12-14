package com.huybik.speechlive.ui

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.DownloadForOffline
import androidx.compose.material.icons.filled.Forum
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.huybik.speechlive.LiveSession
import com.huybik.speechlive.ModelStore
import com.huybik.speechlive.Release
import com.huybik.speechlive.progressText

/** First run: no model is on the phone yet. Choose one to download, or copy a model folder in. */
@Composable
fun SetupScreen(store: ModelStore, session: LiveSession) {
    Column(Modifier.fillMaxSize().padding(bottom = 12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.weight(1f))
        Box(Modifier.size(150.dp), contentAlignment = Alignment.Center) {
            Canvas(Modifier.fillMaxSize()) {  // the glow behind the badge
                drawCircle(Brush.radialGradient(listOf(Theme.mint.copy(alpha = 0.45f), Color.Transparent), center, size.minDimension / 2))
            }
            Box(Modifier.size(104.dp).background(Theme.accent, CircleShape), contentAlignment = Alignment.Center) {
                Icon(Icons.Filled.Forum, null, tint = Theme.ink, modifier = Modifier.size(44.dp))
            }
        }
        Text("Speech Live", color = Theme.text, fontSize = 34.sp, fontWeight = FontWeight.Bold)
        Spacer(Modifier.height(22.dp))
        Text(
            "Live speech translation between Vietnamese and English. It runs on this phone and needs no network once the model is here.",
            color = Theme.muted, fontSize = 17.sp, textAlign = TextAlign.Center, lineHeight = 23.sp, modifier = Modifier.padding(horizontal = 32.dp),
        )
        (session.phase as? LiveSession.Phase.Failed)?.let {
            Spacer(Modifier.height(22.dp))
            Text(it.message, color = Theme.coral, fontSize = 13.sp, textAlign = TextAlign.Center, modifier = Modifier.padding(horizontal = 32.dp))
        }
        Spacer(Modifier.weight(1f))
        Card(store)
    }
}

@Composable
private fun Card(store: ModelStore) {
    LaunchedEffect(Unit) { store.loadReleases() }
    // A download started in Settings shows here too, if its model was the last one removed.
    val download = store.downloads.entries.firstOrNull()
    Column(
        Modifier.padding(horizontal = 16.dp).fillMaxWidth().glass(RoundedCornerShape(30.dp)).padding(20.dp),
        horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        AnimatedContent(download?.value, transitionSpec = { fadeIn() togetherWith fadeOut() }, label = "download") { state ->
            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(16.dp)) {
                val chip = store.chip
                when {
                    chip == null -> Text(
                        "There is no model for this phone's chip (${store.soc}). Speech Live runs on " +
                            ModelStore.chips.values.joinToString { it.name } + ".",
                        color = Theme.muted, fontSize = 13.sp, textAlign = TextAlign.Center,
                    )
                    state is ModelStore.Download.Running -> Progress(store, state)
                    else -> {
                        if (state is ModelStore.Download.Failed) {
                            Text(state.message, color = Theme.coral, fontSize = 13.sp, textAlign = TextAlign.Center)
                        }
                        val error = store.releasesError
                        when {
                            store.releases.isNotEmpty() -> {
                                Text("Choose a model to download", color = Theme.text, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
                                Column { store.releases.forEach { ReleaseButton(it) { store.startDownload(it) } } }
                                Text("One time, built for ${chip.name}. Keep Speech Live open while it downloads; Wi-Fi is best.",
                                    color = Theme.muted, fontSize = 13.sp, textAlign = TextAlign.Center)
                            }
                            error != null -> {
                                Text(error, color = Theme.coral, fontSize = 13.sp, textAlign = TextAlign.Center)
                                Text("Try Again", color = Theme.mint, fontSize = 17.sp, fontWeight = FontWeight.SemiBold,
                                    modifier = Modifier.clickable { store.loadReleases() })
                            }
                            else -> CircularProgressIndicator(color = Theme.mint)
                        }
                    }
                }
            }
        }
        HorizontalDivider(color = Theme.muted.copy(alpha = 0.3f))
        Row(verticalAlignment = Alignment.Top) {
            Text("Have a model folder? Copy it into Android › data › com.huybik.speechlive › files › models over USB.",
                color = Theme.muted, fontSize = 13.sp, modifier = Modifier.weight(1f))
            Spacer(Modifier.width(10.dp))
            Text("Check", color = Theme.mint, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.clickable { store.refresh() })
        }
    }
}

/** A model's row: its name and size; a tap downloads it. */
@Composable
private fun ReleaseButton(release: Release, onClick: () -> Unit) {
    val interaction = remember { MutableInteractionSource() }
    Row(
        Modifier.fillMaxWidth().press(interaction).clickable(interaction, null, onClick = onClick).padding(vertical = 11.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Text(release.name, color = Theme.text, fontSize = 15.sp, fontWeight = FontWeight.Medium, maxLines = 1,
            overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
        Text(release.size, color = Theme.muted, fontSize = 15.sp, fontWeight = FontWeight.Medium)
        Icon(Icons.Filled.DownloadForOffline, "Download", tint = Theme.mint)
    }
}

@Composable
private fun Progress(store: ModelStore, state: ModelStore.Download.Running) {
    val target = if (state.total > 0) state.done.toFloat() / state.total else 0f
    val fraction by animateFloatAsState(target, tween(300), label = "fraction")
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
        Box(Modifier.size(58.dp), contentAlignment = Alignment.Center) {
            Canvas(Modifier.fillMaxSize()) {
                val w = 6.dp.toPx()
                val box = Size(size.width - w, size.height - w)
                val at = Offset(w / 2, w / 2)
                drawArc(Theme.muted.copy(alpha = 0.25f), 0f, 360f, false, at, box, style = Stroke(w))
                drawArc(Brush.linearGradient(listOf(Theme.mint, Theme.sky)), -90f, 360f * fraction, false, at, box,
                    style = Stroke(w, cap = StrokeCap.Round))
            }
            Text("${(target * 100).toInt()}%", color = Theme.text, fontSize = 12.sp, fontWeight = FontWeight.Bold)
        }
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text("Downloading the model", color = Theme.text, fontSize = 17.sp, fontWeight = FontWeight.SemiBold)
            Text(progressText(state.done, state.total), color = Theme.muted, fontSize = 13.sp)
        }
        Text("Cancel", color = Theme.muted, fontSize = 15.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.clickable { store.cancelDownload() })
    }
}

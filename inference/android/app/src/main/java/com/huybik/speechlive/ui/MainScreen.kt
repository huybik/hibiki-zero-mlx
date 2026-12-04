package com.huybik.speechlive.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.os.Build
import android.view.HapticFeedbackConstants
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.VolumeOff
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Forum
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.LibraryMusic
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Speed
import androidx.compose.material.icons.filled.SwapHoriz
import androidx.compose.material.icons.filled.Thermostat
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.huybik.speechlive.LiveSession
import com.huybik.speechlive.LiveSession.Phase
import kotlinx.coroutines.delay
import java.util.Locale

/**
 * The conversation: a card for each turn, newest at the bottom, and the controls under it. Each
 * part reads only the session state it shows, so the levels (12.5 times a second) and each word of
 * a translation update the parts that show them, not the whole screen.
 */
@Composable
fun MainScreen(session: LiveSession, onSettings: () -> Unit, onMicrophone: () -> Unit, onPickFile: () -> Unit) {
    val view = LocalView.current
    var lastPhase by remember { mutableStateOf(session.phase) }
    LaunchedEffect(session.phase) {  // a tap on the button is felt as it starts and stops
        val phase = session.phase
        val on = if (Build.VERSION.SDK_INT >= 34) HapticFeedbackConstants.TOGGLE_ON else HapticFeedbackConstants.CONFIRM
        val off = if (Build.VERSION.SDK_INT >= 34) HapticFeedbackConstants.TOGGLE_OFF else HapticFeedbackConstants.CONTEXT_CLICK
        if (phase == Phase.Running) view.performHapticFeedback(on) else if (lastPhase == Phase.Running) view.performHapticFeedback(off)
        lastPhase = phase
    }
    Box(Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize()) {
            Header(session, onSettings)
            AnimatedVisibility(session.showDetails, enter = slideInVertically() + fadeIn(), exit = slideOutVertically() + fadeOut()) {
                Details(session)
            }
            Conversation(session, Modifier.weight(1f))
            Dock(session, onMicrophone, onPickFile)
        }
        Toast(session)
    }
}

@Composable
private fun Header(session: LiveSession, onSettings: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(start = 20.dp, end = 20.dp, top = 8.dp, bottom = 12.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text("Speech Live", color = Theme.text, fontSize = 22.sp, fontWeight = FontWeight.Bold)
            Text("Tiếng Việt ⇄ English · on this phone", color = Theme.muted, fontSize = 13.sp)
        }
        AnimatedVisibility(session.turns.any { !it.live }, enter = scaleIn() + fadeIn(), exit = scaleOut() + fadeOut()) {
            Row {
                RoundButton(Icons.Filled.Delete, "Clear the conversation") { session.clear() }
                Spacer(Modifier.width(12.dp))
            }
        }
        RoundButton(Icons.Filled.Settings, "Settings", onClick = onSettings)
    }
}

private val THERMAL = listOf("normal", "light", "moderate", "severe", "critical", "emergency", "shutdown")

@Composable
private fun Details(session: LiveSession) {
    val ms = session.stats?.msPerFrame ?: 0.0
    Row(Modifier.fillMaxWidth().padding(bottom = 8.dp), horizontalArrangement = Arrangement.Center) {
        Row(Modifier.panel(CircleShape).padding(horizontal = 16.dp, vertical = 10.dp), horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            Stat(Icons.Filled.Speed, if (ms > 0) String.format(Locale.US, "%.0f ms", ms) else "–",
                if (ms > 0 && ms < 80) Theme.mint else if (ms > 0) Theme.coral else Theme.muted)
            Stat(Icons.Filled.History, String.format(Locale.US, "%.1f s", session.behindSeconds))
            Stat(Icons.Filled.Thermostat, THERMAL.getOrElse(session.thermal) { "?" })
            Stat(Icons.Filled.Memory, String.format(Locale.US, "%.1f GB", session.memoryMB / 1024))
        }
    }
}

@Composable
private fun Stat(icon: ImageVector, value: String, color: Color = Theme.muted) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, tint = color, modifier = Modifier.size(14.dp))
        Spacer(Modifier.width(4.dp))
        Text(value, color = color, fontSize = 12.sp, fontWeight = FontWeight.Medium)
    }
}

@Composable
private fun Conversation(session: LiveSession, modifier: Modifier) {
    val list = rememberLazyListState()
    val last = session.turns.lastOrNull()
    // The newest card stays in view as it grows.
    LaunchedEffect(session.turns.size, last?.text?.length) {
        if (session.turns.isNotEmpty()) list.animateScrollToItem(session.turns.lastIndex, Int.MAX_VALUE / 2)
    }
    val failed = session.phase as? Phase.Failed
    when {
        failed != null && session.turns.isEmpty() -> Box(modifier.fillMaxWidth().padding(24.dp), contentAlignment = Alignment.TopCenter) {
            Text(failed.message, color = Theme.coral, fontSize = 14.sp, textAlign = TextAlign.Center)
        }
        session.turns.isEmpty() -> Box(modifier.fillMaxWidth(), contentAlignment = Alignment.TopCenter) { EmptyConversation() }
        else -> LazyColumn(
            modifier.fillMaxWidth(), state = list, contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            items(session.turns, key = { it.id }) { TurnCard(it, Modifier.animateItem()) }
        }
    }
}

@Composable
private fun EmptyConversation() {
    Column(Modifier.padding(top = 40.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Box(Modifier.size(104.dp).background(Theme.mint.copy(alpha = 0.08f), CircleShape), contentAlignment = Alignment.Center) {
            Icon(Icons.Filled.Forum, null, tint = Theme.mint, modifier = Modifier.size(52.dp))
        }
        Spacer(Modifier.height(16.dp))
        Text("Speak Vietnamese or English", color = Theme.text, fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
        Spacer(Modifier.height(16.dp))
        Text(
            "Tap the microphone and talk. A few seconds behind you, the translation plays out loud and appears here. " +
                "Take turns: each person speaks their own language.",
            color = Theme.muted, fontSize = 15.sp, textAlign = TextAlign.Center, modifier = Modifier.padding(horizontal = 36.dp),
        )
        Spacer(Modifier.height(20.dp))
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Pill("Tiếng Việt")
            Icon(Icons.Filled.SwapHoriz, null, tint = Theme.mint)
            Pill("English")
        }
    }
}

@Composable
private fun Pill(text: String) {
    Text(text, color = Theme.text, fontSize = 13.sp, fontWeight = FontWeight.SemiBold,
        modifier = Modifier.glass().padding(horizontal = 14.dp, vertical = 8.dp))
}

/** One turn: which way it went, and the translation, its newest word in mint while it arrives. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun TurnCard(turn: LiveSession.Turn, modifier: Modifier) {
    val context = LocalContext.current
    var menu by remember { mutableStateOf(false) }
    val direction = when (turn.output) {
        LiveSession.Language.Vietnamese -> "ENGLISH → TIẾNG VIỆT"
        LiveSession.Language.English -> "TIẾNG VIỆT → ENGLISH"
        null -> if (turn.live) "TRANSLATING" else "TRANSLATION"
    }
    val outline by animateFloatAsState(if (turn.live) 0.7f else 0f, tween(600), label = "outline")
    Box(modifier) {
        Column(
            Modifier.fillMaxWidth().panel().border(1.2.dp, Brush.linearGradient(listOf(Theme.mint.copy(alpha = outline), Theme.sky.copy(alpha = outline))), Theme.card)
                .combinedClickable(onClick = {}, onLongClick = { if (turn.text.isNotEmpty()) menu = true }).padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                AnimatedContent(direction, transitionSpec = { fadeIn() togetherWith fadeOut() }, modifier = Modifier.weight(1f), label = "direction") {
                    Text(it, color = Theme.muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 0.4.sp)
                }
                if (turn.live) Box(Modifier.size(7.dp).background(Theme.mint, CircleShape))
            }
            if (turn.text.isEmpty()) {
                Ellipsis()
            } else {
                val newest = if (turn.live) turn.text.lastIndexOf(' ') + 1 else turn.text.length
                Text(
                    buildAnnotatedString {
                        append(turn.text.substring(0, newest))
                        withStyle(SpanStyle(color = Theme.mint)) { append(turn.text.substring(newest)) }
                    },
                    color = Theme.text, fontSize = 23.sp, fontWeight = FontWeight.Medium, lineHeight = 30.sp,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
        DropdownMenu(menu, onDismissRequest = { menu = false }) {
            DropdownMenuItem(text = { Text("Copy") }, onClick = {
                menu = false
                context.getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Translation", turn.text))
            })
            DropdownMenuItem(text = { Text("Share") }, onClick = {
                menu = false
                val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, turn.text)
                context.startActivity(Intent.createChooser(send, null).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            })
        }
    }
}

/** Three dots lit in turn while the turn has no words yet. */
@Composable
private fun Ellipsis() {
    val t by rememberInfiniteTransition(label = "dots").animateFloat(0f, 3f, infiniteRepeatable(tween(1200)), label = "t")
    Row(Modifier.height(30.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        repeat(3) { i -> Box(Modifier.size(8.dp).alpha(if (t.toInt() == i) 1f else 0.35f).background(Theme.mint, CircleShape)) }
    }
}

@Composable
private fun Dock(session: LiveSession, onMicrophone: () -> Unit, onPickFile: () -> Unit) {
    Column(
        Modifier.padding(start = 12.dp, end = 12.dp, bottom = 6.dp).fillMaxWidth().panel(Theme.dock)
            .padding(top = 14.dp, bottom = 16.dp, start = 12.dp, end = 12.dp),
        horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Levels(session)
        Row(Modifier.fillMaxWidth().padding(horizontal = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            RoundButton(
                if (session.speakAloud) Icons.AutoMirrored.Filled.VolumeUp else Icons.AutoMirrored.Filled.VolumeOff,
                if (session.speakAloud) "Mute the spoken translation" else "Speak the translation aloud",
                dimmed = !session.speakAloud,
            ) { session.speakAloud = !session.speakAloud }
            Spacer(Modifier.weight(1f))
            Box(Modifier.layout { measurable, constraints ->  // the orb reaches 26 dp above and below its row
                val p = measurable.measure(constraints)
                val overhang = 26.dp.roundToPx()
                layout(p.width, p.height - 2 * overhang) { p.place(0, -overhang) }
            }) { Orb(session, onMicrophone) }
            Spacer(Modifier.weight(1f))
            RoundButton(Icons.Filled.LibraryMusic, "Translate a recording", dimmed = session.phase != Phase.Ready,
                enabled = session.phase == Phase.Ready, onClick = onPickFile)
        }
        Spacer(Modifier.height(2.dp))
        Status(session)
    }
}

/** The wave strip. While every bar lies flat, sliding shows nothing, so it gets flat levels and stays still. */
@Composable
private fun Levels(session: LiveSession) {
    val audible = session.micLevels.any { it > FLAT_LEVEL } || session.voiceLevels.any { it > FLAT_LEVEL }
    val flat = remember { List(LiveSession.HISTORY) { 0f } }
    WaveStrip(
        if (audible) session.micLevels else flat, if (audible) session.voiceLevels else flat,
        if (audible) session.levelsAt else 0L, audible && session.isActive,
        Modifier.fillMaxWidth().height(46.dp).padding(horizontal = 6.dp),
    )
}

@Composable
private fun Orb(session: LiveSession, onClick: () -> Unit) {
    val mode = when (session.phase) {
        Phase.Loading -> OrbMode.Loading
        Phase.Finishing -> OrbMode.Finishing
        Phase.Running -> if (session.hearing) OrbMode.Hearing else if (session.turnActive) OrbMode.Translating else OrbMode.Listening
        else -> OrbMode.Off
    }
    // The halos swell only while someone speaks; otherwise the orb does not read the levels.
    val level = if (mode == OrbMode.Hearing) session.micLevels.last() else 0f
    MicOrb(mode, level, enabled = session.phase == Phase.Ready || session.phase == Phase.Running, onClick = onClick)
}

@Composable
private fun Status(session: LiveSession) {
    AnimatedContent(status(session), transitionSpec = { fadeIn(tween(250)) togetherWith fadeOut(tween(250)) }, label = "status") {
        Text(it, color = Theme.muted, fontSize = 15.sp, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

private fun status(session: LiveSession): String = when (session.phase) {
    Phase.NoModel -> "Add the model to start"
    Phase.Loading -> "Preparing the translator…"
    is Phase.Failed -> "The model did not load"
    Phase.Ready -> "Tap to start"
    Phase.Finishing -> "Finishing the translation…"
    Phase.Running -> when {
        session.turnActive && session.behindSeconds >= 1 -> String.format(Locale.US, "Catching up · %.0f s behind", session.behindSeconds)
        session.fileName != null -> "Translating ${session.fileName}"
        session.hearing -> "Listening…"
        session.turnActive -> "Translating"
        else -> "Speak Vietnamese or English · tap to stop"
    }
}

@Composable
private fun Toast(session: LiveSession) {
    val notice = session.notice
    LaunchedEffect(notice) {
        if (notice != null) {
            delay(5000)
            if (session.notice == notice) session.notice = null
        }
    }
    AnimatedVisibility(notice != null, enter = slideInVertically() + fadeIn(), exit = slideOutVertically() + fadeOut(),
        modifier = Modifier.fillMaxWidth()) {
        Box(Modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 4.dp), contentAlignment = Alignment.TopCenter) {
            Text(
                notice ?: "", color = Theme.text, fontSize = 13.sp, fontWeight = FontWeight.Medium, textAlign = TextAlign.Center,
                modifier = Modifier.glass().clickable { session.notice = null }.padding(horizontal = 18.dp, vertical = 12.dp),
            )
        }
    }
}

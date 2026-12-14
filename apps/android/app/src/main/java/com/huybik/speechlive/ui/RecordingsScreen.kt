package com.huybik.speechlive.ui

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.os.Environment
import android.widget.Toast
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.LibraryMusic
import androidx.compose.material.icons.filled.PauseCircle
import androidx.compose.material.icons.filled.PlayCircle
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextOverflow
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.huybik.speechlive.LiveSession
import com.huybik.speechlive.Recording
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.DateFormat
import java.util.Date

/**
 * The saved sessions, newest first, each titled by the first words of its translation, as a sheet
 * as on the iPhone; one opens to listen to it, share, save or delete it. A recording to translate
 * is picked here too.
 */
@Composable
fun RecordingsScreen(session: LiveSession, onPickFile: () -> Unit, onDone: () -> Unit) {
    var recordings by remember { mutableStateOf(session.recordings()) }
    var open by remember { mutableStateOf<Recording?>(null) }
    val recording = open
    if (recording != null) {
        RecordingScreen(session, recording, onBack = { open = null }, onDone = onDone) {
            recordings = session.recordings()
            open = null
        }
        return
    }
    Sheet("Recordings", onDone) {
        Section {
            val enabled = session.phase == LiveSession.Phase.Ready
            Row(
                Modifier.fillMaxWidth().clickable(enabled) {
                    onDone()
                    onPickFile()
                }.padding(horizontal = 16.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                val tint = if (enabled) Theme.mint else Theme.muted
                Icon(Icons.Filled.LibraryMusic, null, tint = tint)
                Text("Translate an audio file", color = tint, fontSize = 17.sp)
            }
        }
        Section(
            header = "Recordings",
            footer = "Each session is saved as two WAV files on one timeline: the voice (what the microphone heard) and " +
                "the translation (what the phone played). Open one to listen to it, share, save or delete it.",
        ) {
            if (recordings.isEmpty()) {
                Text("No recordings yet", color = Theme.muted, fontSize = 17.sp, modifier = Modifier.padding(16.dp))
            }
            recordings.forEachIndexed { i, r ->
                if (i > 0) RowDivider()
                Row(
                    Modifier.fillMaxWidth().clickable { open = r }.padding(start = 16.dp, end = 8.dp, top = 10.dp, bottom = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(title(r), color = Theme.text, fontSize = 17.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                        Text(details(r), color = Theme.muted, fontSize = 12.sp)
                    }
                    Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, null, tint = Theme.muted)
                }
            }
        }
    }
}

/** One saved session: its translation's text, its voice and translation to play, and Share, Save and Delete. */
@Composable
private fun RecordingScreen(session: LiveSession, recording: Recording, onBack: () -> Unit, onDone: () -> Unit, onDeleted: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val player = remember { Player() }
    DisposableEffect(recording) { onDispose { player.release() } }
    // A session that starts takes the audio, and the app leaving the screen ends the playing too.
    LaunchedEffect(session.isActive) { if (session.isActive) player.release() }
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) { player.release() }
    var deleting by remember { mutableStateOf(false) }
    val title = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(recording.started))
    Sheet(title, onDone, onBack) {
        Section(footer = "Length ${clock(recording.seconds)}") {
            Text(
                recording.text.ifEmpty { "No text was saved with this session." }, fontSize = 17.sp,
                color = if (recording.text.isEmpty()) Theme.muted else Theme.text, modifier = Modifier.padding(16.dp),
            )
        }
        Section(header = "Listen") {
            Track(context, player, "Voice", "What the microphone heard", recording.voice, recording.seconds)
            RowDivider()
            Track(context, player, "Translation", "What the phone played", recording.translation, recording.seconds)
        }
        Section(footer = "Share and Save take both WAV files.") {
            Action(Icons.Filled.Share, "Share", Theme.mint) { recording.share(context) }
            RowDivider()
            Action(Icons.Filled.Download, "Save to ${Environment.DIRECTORY_DOWNLOADS} › ${Recording.SAVED}", Theme.mint) {
                scope.launch {
                    val saved = withContext(Dispatchers.IO) { runCatching { recording.save(context) } }
                    val text = saved.fold(
                        { "Saved to ${Environment.DIRECTORY_DOWNLOADS} › ${Recording.SAVED}" },
                        { "Not saved: ${it.message}" },
                    )
                    Toast.makeText(context, text, Toast.LENGTH_SHORT).show()
                }
            }
            RowDivider()
            Action(Icons.Filled.Delete, "Delete", Theme.coral) { deleting = true }
        }
    }
    if (deleting) {
        AlertDialog(
            onDismissRequest = { deleting = false },
            title = { Text("Delete the recording") },
            text = { Text("Its voice, translation and text are removed from this phone.") },
            confirmButton = {
                TextButton(onClick = {
                    deleting = false
                    player.release()
                    runCatching { recording.delete() }
                        .onSuccess { onDeleted() }
                        .onFailure { Toast.makeText(context, "Not deleted: ${it.message}", Toast.LENGTH_SHORT).show() }
                }) { Text("Delete", color = Theme.coral) }
            },
            dismissButton = { TextButton(onClick = { deleting = false }) { Text("Cancel", color = Theme.mint) } },
        )
    }
}

/** A file to play: its play button, what it holds, and while it is in hand, how far it has got. */
@Composable
private fun Track(context: Context, player: Player, title: String, subtitle: String, file: File, seconds: Double) {
    val current = player.file == file
    var time by remember { mutableDoubleStateOf(0.0) }
    LaunchedEffect(current, player.playing) {
        while (current && player.playing) {
            time = player.time
            delay(100)
        }
        time = if (current) player.time else 0.0
    }
    Row(
        Modifier.fillMaxWidth().clickable {
            runCatching { player.toggle(file) }
                .onFailure { Toast.makeText(context, "Could not play the ${title.lowercase()}: ${it.message}", Toast.LENGTH_SHORT).show() }
        }.padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        val playing = current && player.playing
        Icon(if (playing) Icons.Filled.PauseCircle else Icons.Filled.PlayCircle,
            if (playing) "Pause the ${title.lowercase()}" else "Play the ${title.lowercase()}", tint = Theme.mint, modifier = Modifier.size(36.dp))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(title, color = Theme.text, fontSize = 17.sp)
            Box(Modifier.height(16.dp), contentAlignment = Alignment.CenterStart) {  // the row keeps its height as the bar comes and goes
                if (current) {
                    LinearProgressIndicator(
                        progress = { if (seconds > 0) (time / seconds).toFloat().coerceIn(0f, 1f) else 0f },
                        modifier = Modifier.fillMaxWidth(), color = Theme.mint, trackColor = Theme.muted.copy(alpha = 0.25f),
                    )
                } else {
                    Text(subtitle, color = Theme.muted, fontSize = 12.sp)
                }
            }
        }
        Text(if (current) "${clock(time)} / ${clock(seconds)}" else clock(seconds), color = Theme.muted, fontSize = 12.sp)
    }
}

@Composable
private fun Action(icon: ImageVector, label: String, tint: androidx.compose.ui.graphics.Color, onClick: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().clickable(onClick = onClick).padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Icon(icon, null, tint = tint)
        Text(label, color = tint, fontSize = 17.sp)
    }
}

/** Plays one of a recording's files at a time: another file stops the one in hand. */
private class Player {
    var file by mutableStateOf<File?>(null)
        private set
    var playing by mutableStateOf(false)
        private set
    private var media: MediaPlayer? = null

    /** Seconds into the file. */
    val time: Double get() = (media?.currentPosition ?: 0) / 1000.0

    /** Plays file, or pauses or resumes it when it is the file in hand. */
    fun toggle(file: File) {
        val media = media
        if (file == this.file && media != null) {
            if (media.isPlaying) media.pause() else media.start()
            playing = media.isPlaying
            return
        }
        release()
        val next = MediaPlayer()
        try {
            next.setAudioAttributes(
                AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build(),
            )
            next.setDataSource(file.path)
            next.prepare()
        } catch (e: Exception) {
            next.release()
            throw e
        }
        next.setOnCompletionListener { release() }
        next.start()
        this.media = next
        this.file = file
        playing = true
    }

    fun release() {
        media?.release()
        media = null
        file = null
        playing = false
    }
}

/** Its first words; its time when it has none. */
private fun title(r: Recording) = r.text.ifEmpty { started(r) }

/** When it started and how long it ran (the length alone when the title is the time). */
private fun details(r: Recording) = if (r.text.isEmpty()) clock(r.seconds) else "${started(r)} · ${clock(r.seconds)}"

private fun started(r: Recording) = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.MEDIUM).format(Date(r.started))

/** Seconds as 0:13. */
private fun clock(seconds: Double): String {
    val s = seconds.toInt()
    return "%d:%02d".format(s / 60, s % 60)
}

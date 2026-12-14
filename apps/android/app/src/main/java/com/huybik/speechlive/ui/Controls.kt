package com.huybik.speechlive.ui

import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.HourglassTop
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.MoreHoriz
import androidx.compose.material.icons.filled.Textsms
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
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
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay

/** What the microphone button shows. */
enum class OrbMode(val icon: ImageVector) {
    Off(Icons.Filled.Mic),  // tap to start
    Loading(Icons.Filled.HourglassTop),
    Listening(Icons.Filled.Mic),  // waiting for speech: the model rests
    Hearing(Icons.Filled.GraphicEq),  // the voice gate is open: speech, or a pause inside it
    Translating(Icons.Filled.Textsms),  // the model finishes a turn
    Finishing(Icons.Filled.MoreHoriz);  // stopped; the last turn plays out

    val spins: Boolean get() = this == Loading || this == Translating || this == Finishing
}

/**
 * The big round button: a glowing mint start button at rest; while a session runs, halos that
 * swell with your voice, and a turning ring while the model finishes a turn. The halos read
 * [level] (the microphone's newest, 0–1) in the draw phase of their own layer, so each new level,
 * 12.5 times a second while someone speaks, redraws only them; otherwise they stand still.
 */
@Composable
fun MicOrb(mode: OrbMode, level: () -> Float, enabled: Boolean, onClick: () -> Unit) {
    val interaction = remember { MutableInteractionSource() }
    val tint = if (mode == OrbMode.Hearing) Theme.sky else Theme.mint
    val off = mode == OrbMode.Off
    Box(
        Modifier.size(150.dp).press(interaction).clickable(interaction, null, enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Canvas(Modifier.fillMaxSize().graphicsLayer()) {
            val r = 46.dp.toPx()
            if (off) {
                drawCircle(Brush.radialGradient(listOf(Theme.mint.copy(alpha = 0.45f), Color.Transparent), center, r * 1.7f), r * 1.7f)
            } else {
                // The voice swells them at most to 78 dp from the center, inside the dock.
                val swell = if (mode == OrbMode.Hearing) level() else 0f
                drawCircle(tint.copy(alpha = 0.16f), r * (1.1f + 0.35f * swell))
                drawCircle(tint.copy(alpha = 0.07f), r * (1.3f + 0.4f * swell))
            }
        }
        if (mode.spins) Ring()
        Box(
            Modifier.size(88.dp).clip(CircleShape)
                .then(if (off) Modifier.background(Theme.accent) else Modifier.background(Color.White.copy(alpha = 0.07f)))
                .border(1.5.dp, tint.copy(alpha = if (off) 0f else 0.55f), CircleShape),
            contentAlignment = Alignment.Center,
        ) {
            Crossfade(mode.icon, label = "symbol") { icon ->
                Icon(icon, if (off) "Start translating" else "Stop translating", tint = if (off) Theme.ink else Theme.text,
                    modifier = Modifier.size(34.dp))
            }
        }
    }
}

/**
 * An arc turning once in 2.6 s, stepped 30 times a second as the iPhone's: drawn once, then only
 * its layer's angle changes.
 */
@Composable
private fun Ring() {
    val start = remember { System.nanoTime() }
    val now by produceState(start) {
        while (true) {
            delay(1000L / 30)
            value = System.nanoTime()
        }
    }
    Canvas(Modifier.size(111.dp).graphicsLayer { rotationZ = ((now - start) / 1e9 / 2.618 * 360 % 360).toFloat() }) {
        val width = 3.dp.toPx()
        drawArc(
            Brush.sweepGradient(listOf(Theme.mint.copy(alpha = 0f), Theme.mint, Theme.sky), center), 0f, 252f, false,
            Offset(width / 2, width / 2), Size(size.width - width, size.height - width), style = Stroke(width, cap = StrokeCap.Round),
        )
    }
}

/** A small round button. */
@Composable
fun RoundButton(icon: ImageVector, label: String, dimmed: Boolean = false, enabled: Boolean = true, onClick: () -> Unit) {
    val interaction = remember { MutableInteractionSource() }
    Box(
        Modifier.size(50.dp).press(interaction).clip(CircleShape).panel(CircleShape)
            .clickable(interaction, null, enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Crossfade(icon, label = "icon") {
            Icon(it, label, tint = if (dimmed || !enabled) Theme.muted else Theme.text, modifier = Modifier.size(22.dp))
        }
    }
}

/** A spring like SwiftUI's default ones. */
fun <T> softSpring() = spring<T>(dampingRatio = 0.82f, stiffness = 300f)

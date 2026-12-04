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
import androidx.compose.runtime.State
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.sin

/** What the microphone button shows. */
enum class OrbMode(val icon: ImageVector) {
    Off(Icons.Filled.Mic),  // tap to start
    Loading(Icons.Filled.HourglassTop),
    Listening(Icons.Filled.Mic),  // waiting for speech: the model rests
    Hearing(Icons.Filled.GraphicEq),  // speech now
    Translating(Icons.Filled.Textsms),  // the model finishes a turn
    Finishing(Icons.Filled.MoreHoriz);  // stopped; the last turn plays out

    val spins: Boolean get() = this == Loading || this == Translating || this == Finishing
}

/**
 * The big round button: a glowing mint start button at rest; while a session runs, halos that
 * breathe as it listens and swell with your voice, and a turning ring while the model works.
 * The halos and the ring are read from the 30 fps [timeline] in the draw phase, so only they are
 * redrawn, and nothing is while the orb is off.
 */
@Composable
fun MicOrb(mode: OrbMode, level: Float, enabled: Boolean, onClick: () -> Unit) {
    val interaction = remember { MutableInteractionSource() }
    val tint = if (mode == OrbMode.Hearing) Theme.sky else Theme.mint
    val off = mode == OrbMode.Off
    val now = timeline(paused = off)
    val swell = remember { Ease() }
    swell.to(if (mode == OrbMode.Hearing) level else 0f)
    Box(
        Modifier.size(150.dp).press(interaction).clickable(interaction, null, enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Canvas(Modifier.fillMaxSize()) {
            val r = 46.dp.toPx()
            if (off) {
                drawCircle(Brush.radialGradient(listOf(Theme.mint.copy(alpha = 0.45f), Color.Transparent), center, r * 1.7f), r * 1.7f)
            } else {
                val t = now.value / 1e9
                val b = ((sin(t / 2.8 * 2 * PI) + 1) / 2).toFloat()
                val s = swell.at(now.value)
                drawCircle(tint.copy(alpha = 0.16f), r * (1.1f + 0.07f * b + 0.6f * s))
                drawCircle(tint.copy(alpha = 0.07f), r * (1.3f + 0.12f * b + 1.0f * s))
            }
            if (mode.spins) {
                val d = 108.dp.toPx()
                rotate((now.value / 1e9 / 2.618 * 360 % 360).toFloat()) {
                    drawArc(
                        Brush.sweepGradient(listOf(Theme.mint.copy(alpha = 0f), Theme.mint, Theme.sky), center), 0f, 252f, false,
                        Offset(center.x - d / 2, center.y - d / 2), Size(d, d), style = Stroke(3.dp.toPx(), cap = StrokeCap.Round),
                    )
                }
            }
        }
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
 * Six seconds of sound scrolling right to left: your voice above the line, the translation below
 * it in mint. A new 80 ms bar slides in, so the waves move smoothly. Each wave is one path under
 * one gradient (older bars fade toward the left), drawn from the 30 fps [timeline] in the draw
 * phase; still while not [moving]. [updated] is when the newest bar came (System.nanoTime).
 */
@Composable
fun WaveStrip(voice: List<Float>, translation: List<Float>, updated: Long, moving: Boolean, modifier: Modifier) {
    val now = timeline(paused = !moving)
    Canvas(modifier) {
        val slide = if (moving) ((now.value - updated) / BAR_NANOS).coerceIn(0f, 1f) else 1f
        val n = voice.size
        val step = size.width / n
        val mid = size.height / 2
        val width = max(step * 0.55f, 1.5.dp.toPx())
        val rest = 1.2.dp.toPx()
        for ((levels, color, up) in listOf(Triple(voice, Theme.text.copy(alpha = 0.85f), true), Triple(translation, Theme.mint, false))) {
            val bars = Path()
            for (i in 0 until n) {
                val x = (i + 1 - slide) * step - width / 2
                val height = max(levels[i] * (mid - 2), rest)
                val top = if (up) mid - 1 - height else mid + 1
                bars.addRoundRect(RoundRect(x, top, x + width, top + height, CornerRadius(width / 2)))
            }
            drawPath(bars, Brush.horizontalGradient(listOf(color.copy(alpha = color.alpha * 0.2f), color), 0f, size.width))
        }
    }
}

/**
 * The time (System.nanoTime) stepped at most 30 times a second, as the iPhone app's TimelineView:
 * a drawing that reads it is redrawn at that pace, and not at all while [paused].
 */
@Composable
private fun timeline(paused: Boolean): State<Long> = produceState(System.nanoTime(), paused) {
    while (!paused) {
        delay(1000L / 30)
        value = System.nanoTime()
    }
}

/** A value that eases linearly to each new target over one 80 ms bar, read at a given time. */
private class Ease {
    private var from = 0f
    private var target = 0f
    private var since = 0L

    fun to(value: Float) {
        if (value == target) return
        val now = System.nanoTime()
        from = at(now)
        target = value
        since = now
    }

    fun at(now: Long): Float = from + (target - from) * ((now - since) / BAR_NANOS).coerceIn(0f, 1f)
}

private const val BAR_NANOS = 80e6f

/** A level whose bar is no taller than the rest height. */
const val FLAT_LEVEL = 0.05f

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

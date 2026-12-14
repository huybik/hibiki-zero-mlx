package com.huybik.speechlive.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.unit.dp

/** Speech Live's colours, as the iPhone app's Theme. */
object Theme {
    val ink = Color(0xFF070911)
    val mint = Color(0xFF3DDB96)
    val sky = Color(0xFF7DC4FF)
    val text = Color(0xFFF2F5F7)
    val muted = Color(0xFF949CAB)
    val coral = Color(0xFFFF736E)
    val accent = Brush.linearGradient(listOf(mint, sky))
    val card = RoundedCornerShape(26.dp)
    val dock = RoundedCornerShape(36.dp)
}

/**
 * The iPhone app's still mesh of deep blues with a hint of teal (a 3 x 3 mesh gradient), as soft
 * glows of each mesh colour over ink. Drawn once, so the frame time stays with the model.
 */
@Composable
fun Background(modifier: Modifier = Modifier.fillMaxSize()) {
    Canvas(modifier.background(Theme.ink)) {
        val glows = listOf(
            Offset(0f, 0f) to Color(0xFF0D1224), Offset(0.5f, 0f) to Color(0xFF080D1A),
            Offset(0f, 0.5f) to Color(0xFF051A1C), Offset(0.62f, 0.42f) to Color(0xFF0F142B),
            Offset(0.5f, 1f) to Color(0xFF08171A), Offset(1f, 1f) to Color(0xFF0D0D1F),
        )
        val radius = maxOf(size.width, size.height) * 0.55f
        for ((at, color) in glows) {
            val center = Offset(at.x * size.width, at.y * size.height)
            drawCircle(Brush.radialGradient(listOf(color, color.copy(alpha = 0f)), center, radius), radius, center)
        }
    }
}

/**
 * A flat translucent surface, as the glass looks over the still background, for surfaces that
 * change or hold something moving while the model runs (the iPhone app's `panel`).
 */
fun Modifier.panel(shape: Shape = Theme.card) =
    background(Color.White.copy(alpha = 0.07f), shape).border(1.dp, Color.White.copy(alpha = 0.1f), shape)

/** Frosted glass for still surfaces: the setup card, the pills, the notice. */
fun Modifier.glass(shape: Shape = CircleShape) =
    background(Color(0xFF1B2030).copy(alpha = 0.82f), shape).border(1.dp, Color.White.copy(alpha = 0.08f), shape)

/** Buttons sink a little under the finger. */
@Composable
fun Modifier.press(interaction: MutableInteractionSource): Modifier {
    val pressed by interaction.collectIsPressedAsState()
    val scale by animateFloatAsState(if (pressed) 0.93f else 1f, spring(dampingRatio = 0.6f, stiffness = 600f))
    return scale(scale)
}

@Composable
fun SpeechLiveTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = darkColorScheme(
            primary = Theme.mint, onPrimary = Theme.ink, background = Theme.ink, surface = Color(0xFF151A28),
            onSurface = Theme.text, onBackground = Theme.text, error = Theme.coral, surfaceContainerHigh = Color(0xFF1B2030),
        ),
        content = content,
    )
}

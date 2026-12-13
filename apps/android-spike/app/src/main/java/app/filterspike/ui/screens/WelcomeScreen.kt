package app.filterspike.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.slideInVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import app.filterspike.R
import app.filterspike.ui.components.NiHeroEmblem
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiTextButton
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiMotion
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.balanced
import app.filterspike.ui.theme.noOrphan
import kotlinx.coroutines.delay
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

/** Stages of the opening (docs/design/eye-intro-and-art.md, section 1). */
private object Stage {
    const val DARK = 0      // nothing yet
    const val FROSTED = 1   // the frosted, lifeless lens fades in
    const val LINE1 = 2
    const val LINE2 = 3
    const val CRACK1 = 4    // first cracks, a thin techelet light leaks out: light tick
    const val CRACK2 = 5    // the light and the glow grow: medium tick
    const val OPEN = 6      // the crust shatters, the clear lens: confirm (double click)
    const val REVEALED = 7  // headline, promise and button rise in
}

/**
 * First launch only: a frosted lens cracks open in stages, each with a stronger haptic, while two short
 * lines appear; then the clear, glowing lens, and the headline, promise and button rise in. About 10 s,
 * skippable at any moment. [playIntro] false (rotation, animations off) shows the end state at once.
 * Haptics use the view's haptic feedback only (no VIBRATE permission: the Play build has none).
 */
@Composable
fun WelcomeScreen(playIntro: Boolean, onDone: () -> Unit) {
    var stage by rememberSaveable { mutableIntStateOf(if (playIntro) Stage.DARK else Stage.REVEALED) }
    val haptics = LocalHapticFeedback.current

    LaunchedEffect(Unit) {
        if (stage == Stage.REVEALED) return@LaunchedEffect
        // (wait before the stage, stage, haptic)
        val script = listOf(
            Triple(150L, Stage.FROSTED, null),
            Triple(1300L, Stage.LINE1, null),
            Triple(2000L, Stage.LINE2, null),
            // Escalating, as played on the Redmi 13 (dumpsys vibrator_manager, 13 Dec 2026): TICK, CLICK, then
            // LONG_PRESS, which HyperOS plays as a double knock (1 ms, 75 ms gap, 76 ms). It drops TEXT_HANDLE_MOVE.
            Triple(1700L, Stage.CRACK1, HapticFeedbackType.ContextClick),
            Triple(1500L, Stage.CRACK2, HapticFeedbackType.Confirm),
            Triple(1300L, Stage.OPEN, HapticFeedbackType.LongPress),
            Triple(1100L, Stage.REVEALED, null),
        )
        for ((wait, next, haptic) in script) {
            delay(wait)
            stage = next
            haptic?.let { haptics.performHapticFeedback(it) }
        }
    }

    Box(
        Modifier
            .fillMaxSize()
            .safeDrawingPadding()
            .padding(horizontal = NiDimens.ScreenPadding, vertical = 12.dp),
    ) {
        NiTextButton(
            text = stringResource(R.string.welcome_skip),
            onClick = onDone,
            modifier = Modifier.align(Alignment.TopEnd),
            color = NiColors.TextTertiary,
        )

        Column(
            Modifier
                .fillMaxWidth()
                .align(Alignment.Center)
                .padding(bottom = 72.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            if (stage == Stage.REVEALED) {
                // Same image, size and scale as the end of the intro, so the swap is invisible; from here
                // on the lens breathes like on Home.
                NiHeroEmblem(isProtected = true, size = 220.dp)
            } else {
                CrackingLens(stage = stage, size = 220.dp)
            }
            Spacer(Modifier.height(28.dp))
            // The two opening lines and the headline share one slot; the lines leave when the lens opens.
            // Fixed height, so the lens above never moves when the lines and the headline come and go.
            Box(Modifier.fillMaxWidth().height(170.dp), contentAlignment = Alignment.TopCenter) {
                // Fully qualified: inside the Column, the ColumnScope overload would win and not compile.
                androidx.compose.animation.AnimatedVisibility(
                    visible = stage in Stage.LINE1 until Stage.OPEN,
                    enter = fadeIn(),
                    exit = fadeOut(tween(350)),
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        FocusText(stringResource(R.string.welcome_intro_1), visible = stage >= Stage.LINE1)
                        FocusText(stringResource(R.string.welcome_intro_2), visible = stage >= Stage.LINE2)
                    }
                }
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Rise(visible = stage == Stage.REVEALED, delayMs = 0) {
                        Text(
                            stringResource(R.string.welcome_title),
                            style = NiType.Display,
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                    Spacer(Modifier.height(12.dp))
                    Rise(visible = stage == Stage.REVEALED, delayMs = 150) {
                        Text(
                            stringResource(R.string.welcome_body).noOrphan(),
                            style = NiType.Body.balanced(),
                            textAlign = TextAlign.Center,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                }
            }
        }

        Box(Modifier.align(Alignment.BottomCenter).padding(bottom = 16.dp)) {
            Rise(visible = stage == Stage.REVEALED, delayMs = 300) {
                NiPrimaryButton(text = stringResource(R.string.welcome_start), onClick = onDone)
            }
        }
    }
}

/**
 * The frosted, cracked and clear lens stacked (pixel-aligned images, docs/design/art/), cross-faded by
 * [stage], with NiHeroEmblem's oval techelet glow drawn on top, a slow push-in, a soft flash and falling
 * crust shards when it opens. Ends at scale 1 and glow 0.7, which is where NiHeroEmblem starts.
 */
@Composable
private fun CrackingLens(stage: Int, size: Dp) {
    val frostedAlpha by animateFloatAsState(
        if (stage in Stage.FROSTED until Stage.CRACK1) 1f else 0f,
        tween(if (stage == Stage.FROSTED) 1200 else 250), label = "frosted",
    )
    val crackedAlpha by animateFloatAsState(
        if (stage in Stage.CRACK1 until Stage.OPEN) 1f else 0f,
        tween(if (stage >= Stage.OPEN) 450 else 250), label = "cracked",
    )
    val clearAlpha by animateFloatAsState(if (stage >= Stage.OPEN) 1f else 0f, tween(450), label = "clear")
    val glow by animateFloatAsState(
        when {
            stage >= Stage.OPEN -> 0.7f
            stage == Stage.CRACK2 -> 0.45f
            stage == Stage.CRACK1 -> 0.18f
            else -> 0f
        },
        tween(700, easing = FastOutSlowInEasing), label = "glow",
    )
    // A slow push-in while it cracks, then it settles back to exactly 1 for the hand-off.
    val zoom by animateFloatAsState(
        when {
            stage >= Stage.OPEN -> 1f
            stage >= Stage.CRACK2 -> 1.06f
            stage >= Stage.CRACK1 -> 1.035f
            stage >= Stage.FROSTED -> 1.015f
            else -> 0.97f
        },
        if (stage >= Stage.OPEN) NiMotion.page() else tween(1800, easing = LinearEasing), label = "zoom",
    )
    val burst = remember { Animatable(0f) }
    LaunchedEffect(stage >= Stage.OPEN) {
        if (stage >= Stage.OPEN && burst.value == 0f) burst.animateTo(1f, tween(1100, easing = LinearEasing))
    }

    Box(
        Modifier
            .size(size)
            .background(NiColors.BgPureBlack)
            .drawWithContent {
                drawContent()
                val r = this.size.minDimension / 2f
                if (glow > 0f) {
                    scale(scaleX = 1.2f, scaleY = 0.78f, pivot = center) {
                        drawCircle(
                            brush = Brush.radialGradient(
                                0f to NiColors.TecheletLight.copy(alpha = 0.14f),
                                0.5f to NiColors.TecheletLight.copy(alpha = 0.20f),
                                1f to Color.Transparent,
                                center = center, radius = r,
                            ),
                            radius = r, center = center, alpha = glow, blendMode = BlendMode.Screen,
                        )
                    }
                }
                // The flash: a quick soft bloom from the pupil when the crust gives way.
                val t = burst.value
                if (t > 0.001f && t < 0.999f) {
                    val flash = if (t < 0.12f) t / 0.12f else (1f - (t - 0.12f) / 0.5f).coerceAtLeast(0f)
                    drawCircle(
                        brush = Brush.radialGradient(
                            0f to Color.White.copy(alpha = 0.55f),
                            0.35f to NiColors.TecheletLight.copy(alpha = 0.35f),
                            1f to Color.Transparent,
                            center = center, radius = r * 0.9f,
                        ),
                        radius = r * 0.9f, center = center, alpha = flash, blendMode = BlendMode.Screen,
                    )
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        val lens = Modifier.fillMaxSize().scale(zoom)
        Image(
            painterResource(R.drawable.hero_lens_frosted), null,
            contentScale = ContentScale.Fit, modifier = lens.alpha(frostedAlpha),
        )
        Image(
            painterResource(R.drawable.hero_lens_cracked), null,
            contentScale = ContentScale.Fit, modifier = lens.alpha(crackedAlpha),
        )
        Image(
            painterResource(R.drawable.hero_lens_active), null,
            contentScale = ContentScale.Fit, modifier = lens.alpha(clearAlpha),
        )
        Shards(progress = burst.value, modifier = Modifier.fillMaxSize())
    }
}

private class Shard(val angle: Float, val start: Float, val speed: Float, val spin: Float, val len: Float, val grey: Float)

/** Small crust flakes thrown out of the pupil when the lens opens: they fly outward, fall and fade. */
@Composable
private fun Shards(progress: Float, modifier: Modifier) {
    val shards = remember {
        val rnd = Random(7)
        List(26) {
            Shard(
                angle = rnd.nextFloat() * 6.2832f,
                start = 0.03f + rnd.nextFloat() * 0.08f,
                speed = 0.18f + rnd.nextFloat() * 0.30f,
                spin = (rnd.nextFloat() - 0.5f) * 540f,
                len = 0.012f + rnd.nextFloat() * 0.022f,
                grey = 0.45f + rnd.nextFloat() * 0.35f,
            )
        }
    }
    if (progress <= 0f || progress >= 1f) return
    Canvas(modifier) {
        val s = size.minDimension
        val ease = 1f - (1f - progress) * (1f - progress)   // fast out, slowing down
        val fall = progress * progress * 0.22f * s           // gravity
        val fade = 1f - progress
        shards.forEach { sh ->
            val d = (sh.start + sh.speed * ease) * s
            val c = Offset(center.x + cos(sh.angle) * d, center.y + sin(sh.angle) * d + fall)
            val l = sh.len * s
            rotate(sh.spin * progress + sh.angle * 57.3f, pivot = c) {
                val p = Path().apply {
                    moveTo(c.x - l, c.y)
                    lineTo(c.x + l * 0.6f, c.y - l * 0.45f)
                    lineTo(c.x + l * 0.3f, c.y + l * 0.55f)
                    close()
                }
                drawPath(p, Color(sh.grey, sh.grey, (sh.grey + 0.03f).coerceAtMost(1f)), alpha = fade)
            }
        }
    }
}

/** A line that comes into focus: fades in while its blur goes from 8dp to 0 (blur is a no-op on API 30). */
@Composable
private fun FocusText(text: String, visible: Boolean) {
    val shown by animateFloatAsState(if (visible) 1f else 0f, tween(900, easing = FastOutSlowInEasing), label = "focus")
    Text(
        text,
        style = NiType.Ambient.copy(color = NiColors.TextPrimary),
        textAlign = TextAlign.Center,
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp)
            .alpha(shown)
            .blur(((1f - shown) * 8f).dp),
    )
}

/** Fade + slight rise + scale from 0.97 on a spring, after [delayMs]. */
@Composable
private fun Rise(visible: Boolean, delayMs: Int, content: @Composable () -> Unit) {
    var show by rememberSaveable { mutableStateOf(visible) }
    LaunchedEffect(visible) {
        if (visible && !show) {
            delay(delayMs.toLong())
            show = true
        }
    }
    AnimatedVisibility(
        visible = show,
        enter = fadeIn(NiMotion.default()) +
            slideInVertically(NiMotion.default()) { it / 3 } +
            scaleIn(NiMotion.default(), initialScale = 0.97f),
    ) {
        Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) { content() }
    }
}

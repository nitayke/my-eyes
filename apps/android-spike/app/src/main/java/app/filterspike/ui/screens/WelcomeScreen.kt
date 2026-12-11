package app.filterspike.ui.screens

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateIntAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.scaleIn
import androidx.compose.animation.slideInVertically
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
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
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import app.filterspike.R
import app.filterspike.ui.components.NiHeroEmblem
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.components.NiTextButton
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiMotion
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.noOrphan
import app.filterspike.ui.theme.balanced
import kotlinx.coroutines.delay

/**
 * First launch only: the paused lens, a line lighting up word by word, the lens turns on, then the
 * headline, the promise and the button rise in. Skippable at any moment. [playIntro] false (rotation,
 * animations off) shows the end state at once.
 */
@Composable
fun WelcomeScreen(playIntro: Boolean, onDone: () -> Unit) {
    val line = stringResource(R.string.welcome_line)
    val words = remember(line) { line.split(' ') }
    var litWords by rememberSaveable { mutableIntStateOf(if (playIntro) 0 else words.size) }
    var revealed by rememberSaveable { mutableStateOf(!playIntro) }
    val haptics = LocalHapticFeedback.current

    LaunchedEffect(Unit) {
        if (revealed) return@LaunchedEffect
        delay(900)
        while (litWords < words.size) {
            litWords++
            delay(150)
        }
        delay(200)
        revealed = true
        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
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
            NiHeroEmblem(isProtected = revealed, size = 220.dp)
            Spacer(Modifier.height(28.dp))
            WordReveal(words = words, lit = litWords)
            Spacer(Modifier.height(28.dp))
            Rise(visible = revealed, delayMs = 150) {
                Text(
                    stringResource(R.string.welcome_title),
                    style = NiType.Display,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            Spacer(Modifier.height(12.dp))
            Rise(visible = revealed, delayMs = 300) {
                Text(
                    stringResource(R.string.welcome_body).noOrphan(),
                    style = NiType.Body.balanced(),
                    textAlign = TextAlign.Center,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }

        Box(Modifier.align(Alignment.BottomCenter).padding(bottom = 16.dp)) {
            Rise(visible = revealed, delayMs = 450) {
                NiPrimaryButton(text = stringResource(R.string.welcome_start), onClick = onDone)
            }
        }
    }
}

/** The opening line: words go from tertiary grey to white one after the other. */
@Composable
private fun WordReveal(words: List<String>, lit: Int) {
    val shown by animateIntAsState(lit, tween(120), label = "words")
    Text(
        text = buildAnnotatedString {
            words.forEachIndexed { i, w ->
                withStyle(SpanStyle(color = if (i < shown) NiColors.TextPrimary else NiColors.TextTertiary)) {
                    append(w)
                }
                if (i < words.lastIndex) append(' ')
            }
        },
        style = NiType.Ambient.copy(color = NiColors.TextPrimary),
        textAlign = TextAlign.Center,
        modifier = Modifier.fillMaxWidth(),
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

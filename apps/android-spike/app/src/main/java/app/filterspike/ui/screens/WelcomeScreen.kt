package app.filterspike.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import app.filterspike.R
import app.filterspike.ui.components.NiPrimaryButton
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.balanced
import app.filterspike.ui.theme.noOrphan

/**
 * First launch only: a calm, static OLED welcome screen with the active sapphire lens, what the app
 * does in one sentence, and a single primary CTA. Privacy is explained once, on the next screen
 * ([DisclosureScreen]), not here.
 */
@Composable
fun WelcomeScreen(onStart: () -> Unit) {
    Column(
        Modifier
            .fillMaxSize()
            .background(NiColors.BgPureBlack)
            .safeDrawingPadding()
            .padding(horizontal = NiDimens.ScreenPadding),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Column(
            Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(top = 24.dp, bottom = 20.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            StaticHeroLens(size = 220.dp)
            Spacer(Modifier.height(20.dp))
            Text(
                text = stringResource(R.string.welcome_title),
                style = NiType.Headline,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
            Spacer(Modifier.height(10.dp))
            Text(
                text = stringResource(R.string.welcome_body).noOrphan(),
                style = NiType.Body.balanced(),
                textAlign = TextAlign.Center,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 8.dp),
            )
            Spacer(Modifier.height(20.dp))
            Text(
                text = stringResource(R.string.welcome_setup_note).noOrphan(),
                style = NiType.Caption.balanced(),
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth(),
            )
        }

        Box(
            Modifier
                .fillMaxWidth()
                .padding(top = 8.dp, bottom = 20.dp),
        ) {
            NiPrimaryButton(
                text = stringResource(R.string.welcome_start),
                onClick = onStart,
                strongHaptic = true,
            )
        }
    }
}

@Composable
private fun StaticHeroLens(size: Dp) {
    Box(
        Modifier
            .size(size)
            .background(NiColors.BgPureBlack)
            .drawWithContent {
                drawContent()
                val r = this.size.minDimension / 2f
                scale(scaleX = 1.2f, scaleY = 0.78f, pivot = center) {
                    drawCircle(
                        brush = Brush.radialGradient(
                            0f to NiColors.TecheletLight.copy(alpha = 0.14f),
                            0.5f to NiColors.TecheletLight.copy(alpha = 0.20f),
                            1f to Color.Transparent,
                            center = center,
                            radius = r,
                        ),
                        radius = r,
                        center = center,
                        alpha = 0.85f,
                        blendMode = BlendMode.Screen,
                    )
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Image(
            painter = painterResource(R.drawable.hero_lens_active),
            contentDescription = null,
            contentScale = ContentScale.Fit,
            modifier = Modifier.fillMaxSize(),
        )
    }
}

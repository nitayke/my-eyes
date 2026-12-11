package app.filterspike.ui.components

import androidx.annotation.DrawableRes
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.material3.Icon
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.toggleableState
import androidx.compose.ui.state.ToggleableState
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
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
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import app.filterspike.R
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiMotion
import app.filterspike.ui.theme.NiTheme
import app.filterspike.ui.theme.NiType

/**
 * Press feedback for every clickable: springs to 0.96 while pressed, haptic tick on click,
 * no Material ripple. [strongHaptic] is for major toggles (protection on/off).
 */
fun Modifier.tactileClick(
    enabled: Boolean = true,
    strongHaptic: Boolean = false,
    role: Role = Role.Button,
    onClick: () -> Unit,
): Modifier = composed {
    val interaction = remember { MutableInteractionSource() }
    val pressed by interaction.collectIsPressedAsState()
    val scale by animateFloatAsState(
        targetValue = if (pressed && enabled) 0.96f else 1f,
        animationSpec = NiMotion.press(),
        label = "tactileScale",
    )
    val haptics = LocalHapticFeedback.current
    this
        .graphicsLayer { scaleX = scale; scaleY = scale }
        .clickable(
            interactionSource = interaction,
            indication = null,
            enabled = enabled,
            role = role,
        ) {
            haptics.performHapticFeedback(
                if (strongHaptic) HapticFeedbackType.LongPress else HapticFeedbackType.TextHandleMove
            )
            onClick()
        }
}

/**
 * The home hero (replaces OrbView): the sapphire lens while protected, the charcoal one while
 * paused. Protected adds a soft radial glow and a slow breathing scale.
 */
@Composable
fun NiHeroEmblem(
    isProtected: Boolean,
    modifier: Modifier = Modifier,
    size: Dp = 232.dp,
    contentDescription: String? = null,
) {
    val breath = rememberInfiniteTransition(label = "heroBreath")
    val breathScale by breath.animateFloat(
        initialValue = 1f,
        targetValue = 1.03f,
        animationSpec = infiniteRepeatable(tween(3500, easing = FastOutSlowInEasing), RepeatMode.Reverse),
        label = "heroScale",
    )
    val glowAlpha by animateFloatAsState(
        targetValue = if (isProtected) 1f else 0f,
        animationSpec = NiMotion.default(),
        label = "heroGlow",
    )
    Box(
        modifier = modifier
            .size(size)
            .background(NiColors.BgPureBlack)
            .drawBehind {
                if (glowAlpha > 0f) {
                    drawCircle(
                        brush = Brush.radialGradient(
                            listOf(NiColors.TecheletGlow, Color.Transparent),
                            center = center,
                            radius = this.size.minDimension / 2f,
                        ),
                        alpha = glowAlpha,
                    )
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Crossfade(targetState = isProtected, animationSpec = tween(500), label = "heroLens") { on ->
            Image(
                painter = painterResource(if (on) R.drawable.hero_lens_active else R.drawable.hero_lens_paused),
                contentDescription = contentDescription,
                contentScale = ContentScale.Fit,
                modifier = Modifier
                    .fillMaxSize()
                    .scale(if (on) breathScale else 1f),
            )
        }
    }
}

/**
 * Dark surface card with a hairline border. [isActive] (active protection) swaps the border for a
 * faint techelet gradient; the inside stays dark.
 */
@Composable
fun NiCard(
    modifier: Modifier = Modifier,
    isActive: Boolean = false,
    onClick: (() -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    val shape = RoundedCornerShape(NiDimens.CardRadius)
    val border = if (isActive) {
        Modifier.border(
            1.dp,
            Brush.linearGradient(NiColors.TecheletGradient.map { it.copy(alpha = 0.45f) }),
            shape,
        )
    } else {
        Modifier.border(1.dp, NiColors.BorderSubtle, shape)
    }
    Column(
        modifier = modifier
            .then(if (onClick != null) Modifier.tactileClick(onClick = onClick) else Modifier)
            .clip(shape)
            .background(NiColors.BgSurface)
            .then(border)
            .padding(NiDimens.CardPadding),
        content = content,
    )
}

/** High-contrast white pill: the one main action on a screen. */
@Composable
fun NiPrimaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    strongHaptic: Boolean = false,
) {
    NiPillButton(
        text = text,
        onClick = onClick,
        modifier = modifier,
        enabled = enabled,
        strongHaptic = strongHaptic,
        background = NiColors.TextPrimary,
        textColor = NiColors.BgPureBlack,
        border = null,
    )
}

/** Dark pill with a hairline border: secondary actions ("not now"). */
@Composable
fun NiSecondaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
) {
    NiPillButton(
        text = text,
        onClick = onClick,
        modifier = modifier,
        enabled = enabled,
        strongHaptic = false,
        background = NiColors.BgSurfaceElevated,
        textColor = NiColors.TextPrimary,
        border = NiColors.BorderSubtle,
    )
}

@Composable
private fun NiPillButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier,
    enabled: Boolean,
    strongHaptic: Boolean,
    background: Color,
    textColor: Color,
    border: Color?,
) {
    Box(
        modifier = modifier
            .fillMaxWidth()
            .height(NiDimens.ButtonHeight)
            .tactileClick(enabled = enabled, strongHaptic = strongHaptic, onClick = onClick)
            .alpha(if (enabled) 1f else 0.4f)
            .clip(CircleShape)
            .background(background)
            .then(if (border != null) Modifier.border(1.dp, border, CircleShape) else Modifier),
        contentAlignment = Alignment.Center,
    ) {
        Text(text = text, style = NiType.Button, color = textColor)
    }
}

/**
 * Compact status pill: a pulsing techelet dot while active, a still grey dot while paused, a still
 * amber dot when [warning] (the user has to act, e.g. the service is off in Settings).
 */
@Composable
fun NiStatusPill(
    label: String,
    isActive: Boolean,
    modifier: Modifier = Modifier,
    warning: Boolean = false,
) {
    val pulse = rememberInfiniteTransition(label = "statusPulse")
    val pulseAlpha by pulse.animateFloat(
        initialValue = 1f,
        targetValue = 0.35f,
        animationSpec = infiniteRepeatable(tween(1400, easing = FastOutSlowInEasing), RepeatMode.Reverse),
        label = "statusDot",
    )
    Row(
        modifier = modifier
            .height(32.dp)
            .clip(CircleShape)
            .background(NiColors.BgSurfaceElevated)
            .border(1.dp, if (isActive) NiColors.BorderActive else NiColors.BorderSubtle, CircleShape)
            .padding(horizontal = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        Box(
            Modifier
                .size(8.dp)
                .alpha(if (isActive) pulseAlpha else 1f)
                .clip(CircleShape)
                .background(
                    when {
                        isActive -> NiColors.TecheletLight
                        warning -> NiColors.StatusWarning
                        else -> NiColors.TextTertiary
                    }
                )
        )
        Spacer(Modifier.width(8.dp))
        Text(
            text = label,
            style = NiType.Label,
            color = if (isActive) NiColors.TextPrimary else NiColors.TextSecondary,
        )
    }
}

/** Rounded square holding a line icon. [accent] tints it techelet (active protection only). */
@Composable
fun NiIconChip(@DrawableRes icon: Int, modifier: Modifier = Modifier, accent: Boolean = false) {
    Box(
        modifier = modifier
            .size(40.dp)
            .clip(RoundedCornerShape(NiDimens.ContainerRadius))
            .background(NiColors.BgSurfaceElevated)
            .border(1.dp, if (accent) NiColors.BorderActive else NiColors.BorderSubtle,
                RoundedCornerShape(NiDimens.ContainerRadius)),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(icon),
            contentDescription = null,
            tint = if (accent) NiColors.TecheletLight else NiColors.TextSecondary,
            modifier = Modifier.size(20.dp),
        )
    }
}

/** Small round number badge (steps, level numbers). [lit] = white on black, else muted. */
@Composable
fun NiNumberBadge(number: Int, lit: Boolean, modifier: Modifier = Modifier, accent: Boolean = false) {
    val bg by animateColorAsState(
        when {
            accent -> NiColors.TecheletLight
            lit -> NiColors.TextPrimary
            else -> NiColors.BgSurfaceMuted
        },
        animationSpec = NiMotion.default(), label = "badgeBg",
    )
    Box(
        modifier = modifier.size(28.dp).clip(CircleShape).background(bg),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = number.toString(),
            style = NiType.Number.copy(fontSize = 13.sp, lineHeight = 16.sp, fontWeight = FontWeight.SemiBold),
            color = if (accent || lit) NiColors.BgPureBlack else NiColors.TextSecondary,
        )
    }
}

/**
 * Custom switch (no Material Switch): muted track when off, techelet gradient when on, white thumb
 * that springs across. The whole row around it should be the click target ([NiToggleRow]).
 */
@Composable
fun NiToggle(checked: Boolean, modifier: Modifier = Modifier) {
    val offset by animateDpAsState(if (checked) 20.dp else 0.dp, NiMotion.default(), label = "toggleThumb")
    val onAlpha by animateFloatAsState(if (checked) 1f else 0f, NiMotion.default(), label = "toggleTrack")
    Box(
        modifier = modifier
            .size(width = 48.dp, height = 28.dp)
            .clip(CircleShape)
            .background(NiColors.BgSurfaceMuted)
            .drawBehind {
                if (onAlpha > 0f) drawRect(Brush.horizontalGradient(NiColors.TecheletGradient), alpha = onAlpha)
            }
            .padding(4.dp),
    ) {
        Box(
            Modifier
                .offset(x = offset)
                .size(20.dp)
                .clip(CircleShape)
                .background(NiColors.TextPrimary)
        )
    }
}

/** An option row: icon chip, title + subtitle, toggle. The whole row toggles. */
@Composable
fun NiToggleRow(
    @DrawableRes icon: Int,
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .tactileClick(role = Role.Switch) { onCheckedChange(!checked) }
            .semantics(mergeDescendants = true) {
                toggleableState = if (checked) ToggleableState.On else ToggleableState.Off
            }
            .padding(vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        NiIconChip(icon)
        Spacer(Modifier.width(16.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = NiType.Body.copy(color = NiColors.TextPrimary))
            Text(subtitle, style = NiType.Supporting.copy(color = NiColors.TextTertiary))
        }
        Spacer(Modifier.width(12.dp))
        NiToggle(checked)
    }
}

/** Segmented pill: a white thumb springs under the chosen option. */
@Composable
fun NiSegmented(
    options: List<String>,
    selected: Int,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    BoxWithConstraints(
        modifier = modifier
            .fillMaxWidth()
            .height(48.dp)
            .clip(CircleShape)
            .background(NiColors.BgSurfaceElevated)
            .border(1.dp, NiColors.BorderSubtle, CircleShape)
            .padding(4.dp),
    ) {
        val segment = maxWidth / options.size
        val thumbOffset by animateDpAsState(segment * selected, NiMotion.default(), label = "segThumb")
        // offset() follows the layout direction, so in RTL the first option sits on the right.
        Box(
            Modifier
                .offset(x = thumbOffset)
                .width(segment)
                .fillMaxHeight()
                .clip(CircleShape)
                .background(NiColors.TextPrimary)
        )
        Row(Modifier.fillMaxSize()) {
            options.forEachIndexed { i, label ->
                val color by animateColorAsState(
                    if (i == selected) NiColors.BgPureBlack else NiColors.TextSecondary,
                    NiMotion.default(), label = "segText",
                )
                Box(
                    Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .tactileClick(role = Role.RadioButton) { if (i != selected) onSelect(i) }
                        .semantics { this.selected = i == selected },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(label, style = NiType.Body.copy(fontWeight = FontWeight.SemiBold), color = color)
                }
            }
        }
    }
}

/** Quiet text-only action (skip, footer links). */
@Composable
fun NiTextButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    color: Color = NiColors.TextSecondary,
) {
    Box(
        modifier = modifier
            .heightIn(min = 44.dp)
            .tactileClick(onClick = onClick)
            .padding(horizontal = 12.dp, vertical = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(text, style = NiType.Body.copy(fontWeight = FontWeight.Medium), color = color)
    }
}

/** Small section caption above a group of cards. */
@Composable
fun NiSectionTitle(text: String, modifier: Modifier = Modifier, trailing: String? = null) {
    Row(modifier.fillMaxWidth().padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(text, style = NiType.Subheading, modifier = Modifier.weight(1f))
        if (trailing != null) Text(trailing, style = NiType.Label.copy(color = NiColors.TextTertiary))
    }
}

// Previews only (not user-facing): sample text is fine here.
@Preview(showBackground = true, backgroundColor = 0xFF000000, widthDp = 360)
@Composable
private fun NiComponentsPreview() {
    NiTheme {
        Column(
            Modifier.padding(NiDimens.ScreenPadding),
            verticalArrangement = Arrangement.spacedBy(NiDimens.SectionGap),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            NiStatusPill(label = "Preview", isActive = true)
            NiHeroEmblem(isProtected = true, size = 160.dp)
            NiCard(isActive = true, modifier = Modifier.fillMaxWidth()) {
                Text("128", style = NiType.HeroMetricMetallic)
                Text("Preview", style = NiType.Supporting)
            }
            NiPrimaryButton(text = "Primary", onClick = {})
            NiSecondaryButton(text = "Secondary", onClick = {})
        }
    }
}

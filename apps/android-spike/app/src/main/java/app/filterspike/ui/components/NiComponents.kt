package app.filterspike.ui.components

import androidx.annotation.DrawableRes
import androidx.compose.animation.Crossfade
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateDpAsState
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
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.composed
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.toggleableState
import androidx.compose.ui.state.ToggleableState
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import app.filterspike.R
import app.filterspike.ui.theme.NiColors
import app.filterspike.ui.theme.NiDimens
import app.filterspike.ui.theme.NiMotion
import app.filterspike.ui.theme.NiTheme
import app.filterspike.ui.theme.NiType
import app.filterspike.ui.theme.balanced
import app.filterspike.ui.theme.noOrphan
import kotlinx.coroutines.delay

/**
 * Press feedback for every clickable: springs to 0.96 while pressed, a haptic on click, no Material
 * ripple. [haptic] picks the feel (toggle on/off, segment tick...); without it a light tick, or
 * Confirm when [strongHaptic] (the screen's main action).
 */
fun Modifier.tactileClick(
    enabled: Boolean = true,
    strongHaptic: Boolean = false,
    role: Role = Role.Button,
    haptic: HapticFeedbackType? = null,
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
                haptic ?: if (strongHaptic) HapticFeedbackType.Confirm else HapticFeedbackType.TextHandleMove
            )
            onClick()
        }
}

/**
 * Entrance: the block fades in and rises 20dp, [index] steps of [NiMotion.STAGGER_MS] after the
 * screen appears. With [play] false (later visits, rotation, animations off) it is simply there.
 */
@Composable
fun Modifier.riseIn(index: Int, play: Boolean): Modifier {
    val progress = remember { Animatable(if (play) 0f else 1f) }
    LaunchedEffect(Unit) {
        if (progress.value < 1f) {
            delay(index * NiMotion.STAGGER_MS)
            progress.animateTo(1f, NiMotion.page())
        }
    }
    return graphicsLayer {
        alpha = progress.value
        translationY = (1f - progress.value) * 20.dp.toPx()
    }
}

/**
 * The home hero: the sapphire lens while protected, the charcoal one while paused. Protected adds
 * an oval techelet glow and a slow breath (the lens grows 3%, the glow brightens with it).
 * The lens images are opaque (RGB on pure black), so the glow is added on top with a screen blend:
 * painted behind, the image's black pixels would hide it completely.
 */
@Composable
fun NiHeroEmblem(
    isProtected: Boolean,
    modifier: Modifier = Modifier,
    size: Dp = 240.dp,
    height: Dp = size,   // the eye is wider than tall: less than [size] cuts only black above and below it
    contentDescription: String? = null,
) {
    val breath = rememberInfiniteTransition(label = "heroBreath")
    val phase by breath.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(3500, easing = FastOutSlowInEasing), RepeatMode.Reverse),
        label = "heroPhase",
    )
    val glowAlpha by animateFloatAsState(
        targetValue = if (isProtected) 1f else 0f,
        animationSpec = NiMotion.page(),
        label = "heroGlow",
    )
    Box(
        modifier = modifier
            .size(size, height)
            .background(NiColors.BgPureBlack)
            .drawWithContent {
                drawContent()
                if (glowAlpha > 0f) {
                    val r = this.size.width / 2f
                    // Wider than tall, like the eye; reaches a little past the image on both sides.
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
                            alpha = glowAlpha * (0.7f + 0.3f * phase),
                            blendMode = BlendMode.Screen,
                        )
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Crossfade(targetState = isProtected, animationSpec = tween(500), label = "heroLens") { on ->
            Image(
                painter = painterResource(if (on) R.drawable.hero_lens_active else R.drawable.hero_lens_paused),
                contentDescription = contentDescription,
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .fillMaxSize()
                    .scale(if (on) 1f + 0.03f * phase else 1f),
            )
        }
    }
}

/**
 * Dark surface card with a hairline border. [isActive] (active protection, the privacy promise)
 * swaps the border for a faint techelet gradient; the inside stays dark.
 */
@Composable
fun NiCard(
    modifier: Modifier = Modifier,
    isActive: Boolean = false,
    contentPadding: PaddingValues = PaddingValues(NiDimens.CardPadding),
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
            .padding(contentPadding),
        content = content,
    )
}

/** High-contrast white pill: the one main action on a screen (and the one bright white thing on it). */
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
            .heightIn(min = NiDimens.ButtonHeight)   // large text makes it taller, never cut
            .tactileClick(enabled = enabled, strongHaptic = strongHaptic, onClick = onClick)
            .alpha(if (enabled) 1f else 0.4f)
            .clip(CircleShape)
            .background(background)
            .then(if (border != null) Modifier.border(1.dp, border, CircleShape) else Modifier)
            .padding(horizontal = 20.dp, vertical = 12.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(text = text, style = NiType.Button.balanced(), color = textColor, textAlign = TextAlign.Center)
    }
}

/**
 * The bar pinned under a scrolling page: the main button and at most one quieter one, on the screen whatever the text size.
 * The page's text fades into the black above it instead of being cut by a hard edge.
 */
@Composable
fun NiBottomBar(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .drawBehind {
                val fade = 32.dp.toPx()
                drawRect(
                    Brush.verticalGradient(listOf(Color.Transparent, NiColors.BgPureBlack), startY = -fade, endY = 0f),
                    topLeft = Offset(0f, -fade),
                    size = Size(size.width, fade),
                )
            }
            .background(NiColors.BgPureBlack)
            .padding(horizontal = NiDimens.ScreenPadding, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        content = content,
    )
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
        initialValue = 0.35f,
        targetValue = 1f,   // where it stays with the phone's animations off
        animationSpec = infiniteRepeatable(tween(1400, easing = FastOutSlowInEasing), RepeatMode.Reverse),
        label = "statusDot",
    )
    Row(
        modifier = modifier
            .heightIn(min = 32.dp)
            .clip(CircleShape)
            .background(NiColors.BgSurface)
            .border(1.dp, if (isActive) NiColors.BorderActive else NiColors.BorderSubtle, CircleShape)
            .padding(horizontal = 14.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        Box(
            Modifier
                .size(7.dp)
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

/** Tiny quiet tag ("beta", "recommended"). */
@Composable
fun NiTag(text: String, modifier: Modifier = Modifier) {
    Text(
        text,
        style = NiType.Label.copy(color = NiColors.TextSecondary),
        modifier = modifier
            .clip(CircleShape)
            .background(NiColors.BgSurfaceElevated)
            .border(1.dp, NiColors.BorderSubtle, CircleShape)
            .padding(horizontal = 10.dp, vertical = 2.dp),
    )
}

/** Rounded square holding a line icon. [accent] tints it techelet (active protection only). */
@Composable
fun NiIconChip(@DrawableRes icon: Int, modifier: Modifier = Modifier, accent: Boolean = false) {
    Box(
        modifier = modifier
            .size(40.dp)
            .clip(RoundedCornerShape(14.dp))
            .background(NiColors.BgSurfaceElevated)
            .border(1.dp, if (accent) NiColors.BorderActive else NiColors.BorderSubtle, RoundedCornerShape(14.dp)),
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

/**
 * Round step badge. [accent] = done (techelet disc with a check), [lit] = the current step (raised
 * disc, white number), else a later step (outline only).
 */
@Composable
fun NiNumberBadge(number: Int, lit: Boolean, modifier: Modifier = Modifier, accent: Boolean = false) {
    val bg by animateColorAsState(
        when {
            accent -> NiColors.TecheletLight
            lit -> NiColors.BgSurfaceMuted
            else -> Color.Transparent
        },
        animationSpec = NiMotion.default(), label = "badgeBg",
    )
    Box(
        modifier = modifier
            .size(28.dp)
            .clip(CircleShape)
            .background(bg)
            .border(1.dp, if (accent) Color.Transparent else if (lit) NiColors.BorderHighlight else NiColors.BorderSubtle,
                CircleShape),
        contentAlignment = Alignment.Center,
    ) {
        if (accent) {
            Icon(
                painter = painterResource(R.drawable.ic_check),
                contentDescription = null,
                tint = NiColors.BgPureBlack,
                modifier = Modifier.size(16.dp),
            )
        } else {
            Text(
                text = number.toString(),
                style = NiType.Number,
                color = if (lit) NiColors.TextPrimary else NiColors.TextTertiary,
            )
        }
    }
}

/**
 * Custom switch (no Material Switch): muted track and a grey thumb when off, techelet gradient and a
 * white thumb when on; the thumb springs across. The whole row around it is the click target ([NiToggleRow]).
 */
@Composable
fun NiToggle(checked: Boolean, modifier: Modifier = Modifier) {
    val offset by animateDpAsState(if (checked) 20.dp else 0.dp, NiMotion.default(), label = "toggleThumb")
    val onAlpha by animateFloatAsState(if (checked) 1f else 0f, NiMotion.default(), label = "toggleTrack")
    val thumb by animateColorAsState(
        if (checked) NiColors.TextPrimary else NiColors.TextTertiary, NiMotion.default(), label = "toggleThumbColor",
    )
    Box(
        modifier = modifier
            .size(width = 48.dp, height = 28.dp)
            .clip(CircleShape)
            .background(NiColors.BgSurfaceMuted)
            .drawBehind {
                // The thumb rests at the end side: the dark end of the gradient goes there, or white lies on light blue.
                val track = if (layoutDirection == LayoutDirection.Rtl) NiColors.TecheletGradient.reversed() else NiColors.TecheletGradient
                if (onAlpha > 0f) drawRect(Brush.horizontalGradient(track), alpha = onAlpha)
            }
            .padding(4.dp),
    ) {
        Box(
            Modifier
                .offset(x = offset)
                .size(20.dp)
                .clip(CircleShape)
                .background(thumb)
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
            .tactileClick(
                role = Role.Switch,
                haptic = if (checked) HapticFeedbackType.ToggleOff else HapticFeedbackType.ToggleOn,
            ) { onCheckedChange(!checked) }
            .semantics(mergeDescendants = true) {
                toggleableState = if (checked) ToggleableState.On else ToggleableState.Off
            }
            .padding(vertical = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        NiIconChip(icon)
        Spacer(Modifier.width(16.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = NiType.BodyStrong)
            Text(subtitle.noOrphan(), style = NiType.Caption)
        }
        Spacer(Modifier.width(12.dp))
        NiToggle(checked)
    }
}

/** A row that opens another page: icon chip, title + subtitle, a chevron pointing onward. */
@Composable
fun NiNavRow(
    @DrawableRes icon: Int,
    title: String,
    subtitle: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .tactileClick(onClick = onClick)
            .semantics(mergeDescendants = true) {}
            .padding(vertical = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        NiIconChip(icon)
        Spacer(Modifier.width(16.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = NiType.BodyStrong)
            Text(subtitle.noOrphan(), style = NiType.Caption)
        }
        Spacer(Modifier.width(12.dp))
        Icon(
            painter = painterResource(R.drawable.ic_chevron_forward),
            contentDescription = null,
            tint = NiColors.TextTertiary,
            modifier = Modifier.size(20.dp),
        )
    }
}

/** Title row of an inner page: a back chevron at the start, the page title beside it. */
@Composable
fun NiPageHeader(title: String, onBack: () -> Unit, modifier: Modifier = Modifier) {
    Row(modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Box(
            Modifier
                .size(44.dp)
                .tactileClick(onClick = onBack)
                .clip(CircleShape)
                .background(NiColors.BgSurface)
                .border(1.dp, NiColors.BorderSubtle, CircleShape),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_chevron_back),
                contentDescription = stringResource(R.string.nav_back),
                tint = NiColors.TextPrimary,
                modifier = Modifier.size(20.dp),
            )
        }
        Spacer(Modifier.width(16.dp))
        Text(title, style = NiType.Headline, modifier = Modifier.weight(1f).semantics { heading() })
    }
}

/**
 * Segmented pill: a raised dark thumb springs under the chosen option, whose label turns white.
 * (Not white itself: the screen's one bright element is its main button.)
 */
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
            .clip(CircleShape)
            .background(NiColors.BgSurface)
            .border(1.dp, NiColors.BorderSubtle, CircleShape)
            .padding(4.dp),
    ) {
        val segment = maxWidth / options.size
        val thumbOffset by animateDpAsState(segment * selected, NiMotion.default(), label = "segThumb")
        // A label is one word: beyond this size it would break inside a third of a small screen.
        val labelSize = with(LocalDensity.current) { minOf(NiType.BodyStrong.fontSize.toDp(), 26.dp).toSp() }
        // The labels set the height (it grows with large text); the thumb behind them takes it.
        Box(Modifier.matchParentSize()) {
            // offset() follows the layout direction, so in RTL the first option sits on the right.
            Box(
                Modifier
                    .offset(x = thumbOffset)
                    .width(segment)
                    .fillMaxHeight()
                    .clip(CircleShape)
                    .background(NiColors.BgSurfaceMuted)
                    .border(1.dp, NiColors.BorderHighlight, CircleShape)
            )
        }
        Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min)) {
            options.forEachIndexed { i, label ->
                val color by animateColorAsState(
                    if (i == selected) NiColors.TextPrimary else NiColors.TextTertiary,
                    NiMotion.default(), label = "segText",
                )
                Box(
                    Modifier
                        .weight(1f)
                        .heightIn(min = 40.dp)
                        .fillMaxHeight()
                        .tactileClick(role = Role.RadioButton, haptic = HapticFeedbackType.SegmentTick) {
                            if (i != selected) onSelect(i)
                        }
                        .semantics { this.selected = i == selected },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(label, style = NiType.BodyStrong.copy(fontSize = labelSize), color = color, textAlign = TextAlign.Center)
                }
            }
        }
    }
}

/**
 * The modesty level as a ladder: one row per level, joined by a rail. Levels add up (3 covers what
 * 1 and 2 cover), so every step up to the chosen one is lit: the chosen node is a full techelet disc,
 * the ones it includes a soft techelet ring, the stricter ones outline only. Tap a row to choose it;
 * each choice ticks like a detent.
 */
@Composable
fun NiLevelLadder(
    titles: List<String>,
    descriptions: List<String>,
    selected: Int,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier,
    recommended: Int? = null,
    recommendedLabel: String? = null,
) {
    Column(modifier.fillMaxWidth()) {
        titles.indices.forEach { i ->
            val level = i + 1
            LadderRow(
                level = level,
                title = titles[i],
                description = descriptions[i],
                selected = selected,
                isFirst = i == 0,
                isLast = i == titles.lastIndex,
                tag = if (level == recommended) recommendedLabel else null,
                onClick = { if (level != selected) onSelect(level) },
            )
        }
    }
}

private val LadderNode = 28.dp
private val LadderNodeTop = 14.dp   // node centre at 28dp, level with the title's first line

@Composable
private fun LadderRow(
    level: Int,
    title: String,
    description: String,
    selected: Int,
    isFirst: Boolean,
    isLast: Boolean,
    tag: String?,
    onClick: () -> Unit,
) {
    val chosen = level == selected
    val included = level < selected
    val nodeFill by animateColorAsState(
        when {
            chosen -> NiColors.TecheletLight
            included -> NiColors.TecheletSoft
            else -> Color.Transparent
        },
        NiMotion.default(), label = "ladderNode",
    )
    val nodeText by animateColorAsState(
        when {
            chosen -> NiColors.BgPureBlack
            included -> NiColors.TecheletLight
            else -> NiColors.TextTertiary
        },
        NiMotion.default(), label = "ladderNodeText",
    )
    // The rail above a node is lit when this level is within the choice (it joins two lit nodes).
    val railAbove by animateColorAsState(
        if (level <= selected) NiColors.TecheletLight.copy(alpha = 0.55f) else NiColors.DividerSubtle,
        NiMotion.default(), label = "ladderRailAbove",
    )
    val railBelow by animateColorAsState(
        if (level < selected) NiColors.TecheletLight.copy(alpha = 0.55f) else NiColors.DividerSubtle,
        NiMotion.default(), label = "ladderRailBelow",
    )
    val titleColor by animateColorAsState(
        if (chosen) NiColors.TextPrimary else NiColors.TextSecondary, NiMotion.default(), label = "ladderTitle",
    )
    Row(
        Modifier
            .fillMaxWidth()
            .height(IntrinsicSize.Min)
            .tactileClick(role = Role.RadioButton, haptic = HapticFeedbackType.SegmentTick, onClick = onClick)
            .semantics(mergeDescendants = true) { this.selected = chosen },
    ) {
        Box(
            Modifier
                .width(LadderNode)
                .fillMaxHeight()
                .drawBehind {
                    val x = size.width / 2f
                    val stroke = 2.dp.toPx()
                    val gap = 4.dp.toPx()
                    val nodeTop = LadderNodeTop.toPx()
                    val nodeBottom = nodeTop + LadderNode.toPx()
                    // Butt caps: the halves from two rows meet exactly at the row edge (round caps
                    // overlapped there and left a brighter dot).
                    if (!isFirst) drawLine(railAbove, Offset(x, 0f), Offset(x, nodeTop - gap), stroke, StrokeCap.Butt)
                    if (!isLast) drawLine(railBelow, Offset(x, nodeBottom + gap), Offset(x, size.height), stroke, StrokeCap.Butt)
                },
        ) {
            Box(
                Modifier
                    .padding(top = LadderNodeTop)
                    .size(LadderNode)
                    .clip(CircleShape)
                    .background(nodeFill)
                    .border(
                        1.dp,
                        when {
                            chosen -> Color.Transparent
                            included -> NiColors.BorderActive
                            else -> NiColors.BorderHighlight
                        },
                        CircleShape,
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Text(level.toString(), style = NiType.Number, color = nodeText)
            }
        }
        Spacer(Modifier.width(16.dp))
        Column(
            Modifier
                .weight(1f)
                .padding(top = 16.dp, bottom = if (isLast) 16.dp else 20.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(title, style = NiType.BodyStrong.copy(color = titleColor))
                if (tag != null) {
                    Spacer(Modifier.width(10.dp))
                    NiTag(tag)
                }
            }
            Spacer(Modifier.height(2.dp))
            Text(description.noOrphan(), style = NiType.Caption)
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
        Text(text, style = NiType.Body.copy(fontWeight = androidx.compose.ui.text.font.FontWeight.Medium), color = color)
    }
}

/** Quiet caption above a group of cards, with an optional hint on the far side. */
@Composable
fun NiSectionTitle(text: String, modifier: Modifier = Modifier, trailing: String? = null) {
    Row(modifier.fillMaxWidth().padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(text, style = NiType.Overline, modifier = Modifier.weight(1f).semantics { heading() })
        if (trailing != null) Text(trailing, style = NiType.Label.copy(color = NiColors.TextTertiary))
    }
}

/** Hairline between rows of a card. [startIndent] lines it up with the row text, past the icon. */
@Composable
fun NiDivider(modifier: Modifier = Modifier, startIndent: Dp = 0.dp) {
    Box(
        modifier
            .fillMaxWidth()
            .padding(start = startIndent)
            .height(1.dp)
            .background(NiColors.DividerSubtle)
    )
}

/**
 * Text whose lines may start with "•" (the disclosure bodies): those lines become list rows with a
 * small dot, the rest stay paragraphs. The words are exactly the string's.
 */
@Composable
fun NiBulletText(text: String, style: TextStyle, modifier: Modifier = Modifier, dotColor: Color = NiColors.TextTertiary) {
    val lineHeight = with(LocalDensity.current) { style.lineHeight.toDp() }
    Column(modifier, verticalArrangement = Arrangement.spacedBy(10.dp)) {
        text.split('\n').filter { it.isNotBlank() }.forEach { line ->
            val trimmed = line.trim()
            if (trimmed.startsWith("•")) {
                Row {
                    Box(
                        Modifier
                            .padding(top = (lineHeight - 5.dp) / 2)
                            .size(5.dp)
                            .clip(CircleShape)
                            .background(dotColor)
                    )
                    Spacer(Modifier.width(12.dp))
                    Text(trimmed.removePrefix("•").trim().noOrphan(), style = style, modifier = Modifier.weight(1f))
                }
            } else {
                Text(trimmed.noOrphan(), style = style)
            }
        }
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
            NiCard(modifier = Modifier.fillMaxWidth()) {
                NiLevelLadder(
                    titles = listOf("One", "Two", "Three", "Four"),
                    descriptions = listOf("First", "Second", "Third", "Fourth"),
                    selected = 2, onSelect = {}, recommended = 2, recommendedLabel = "Tag",
                )
            }
            NiPrimaryButton(text = "Primary", onClick = {})
            NiSecondaryButton(text = "Secondary", onClick = {})
        }
    }
}

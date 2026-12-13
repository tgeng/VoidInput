package com.voidinput.android

import android.content.res.Configuration
import android.graphics.Rect as AndroidRect
import android.os.SystemClock
import android.view.HapticFeedbackConstants
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.displayCutout
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.PointerId
import androidx.compose.ui.input.pointer.changedToDownIgnoreConsumed
import androidx.compose.ui.input.pointer.changedToUpIgnoreConsumed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

private val XIAOHE_HINTS = mapOf(
    "q" to "iu", "w" to "ei", "e" to "e", "r" to "uan", "t" to "ue",
    "y" to "un", "u" to "sh", "i" to "ch", "o" to "uo", "p" to "ie",
    "a" to "a", "s" to "ong", "d" to "ai", "f" to "en", "g" to "eng",
    "h" to "ang", "j" to "an", "k" to "ing", "l" to "iang",
    "z" to "ou", "x" to "ia/ua", "c" to "ao", "v" to "zh/ui", "b" to "in",
    "n" to "iao", "m" to "ian",
)

private val ALPHA_ROW_1 = listOf("q", "w", "e", "r", "t", "y", "u", "i", "o", "p")
private val ALPHA_ROW_2 = listOf("a", "s", "d", "f", "g", "h", "j", "k", "l")
private val ALPHA_ROW_3 = listOf("z", "x", "c", "v", "b", "n", "m")

// Exact Gboard English (US) symbol keyboard layout — Page 1 (?123) & Page 2 (=\<)
internal val GBOARD_SYMBOL_P1_ROW_1 = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0")
internal val GBOARD_SYMBOL_P1_ROW_2 = listOf("@", "#", "$", "_", "&", "-", "+", "(", ")", "/")
internal val GBOARD_SYMBOL_P1_ROW_3 = listOf("*", "\"", "'", ":", ";", "!", "?")

internal val GBOARD_SYMBOL_P2_ROW_1 = listOf("~", "`", "|", "•", "√", "π", "÷", "×", "¶", "∆")
internal val GBOARD_SYMBOL_P2_ROW_2 = listOf("£", "¢", "€", "¥", "^", "°", "=", "{", "}", "\\")
internal val GBOARD_SYMBOL_P2_ROW_3 = listOf("%", "©", "®", "™", "✓", "[", "]")

interface KeyboardCallbacks {
    fun onSpatialLetter(
        primaryKey: String,
        distribution: List<TouchKeyProb>,
        padX: Float,
        padY: Float,
        isSplit: Boolean,
    )
    fun onSymbol(ch: String)
    fun onSpace()
    fun onBackspace(isRepeat: Boolean = false)
    fun onEnter()
    fun onShiftTap()
    fun onToggleMode()
    fun onToggleLayer()
    fun onToggleSymbolPage()
    fun onOpenReselect(caretOffset: Int? = null, anchorX: Float? = null, anchorY: Float? = null)
    fun onPreviewCandidate(index: Int?)
    fun onConfirmPreview()
    fun onCancelPreview()
    fun onSelectCandidate(index: Int)
    fun onCloseReselect()
    fun onMoveCursor(delta: Int)
    fun onMoveCursor2D(dx: Int, dy: Int)
    fun onOpenSettings()
    fun onKeyboardHeightChanged(heightPx: Int)
    fun onToggleFloatingKeyboard(isSplit: Boolean)
    fun onFloatingBoundsChanged(rects: List<AndroidRect>)
    fun onFloatingLayoutChanged(isSplit: Boolean, layout: FloatingKeyboardLayout, commitToPrefs: Boolean)
    fun onFloatingManipulationChanged(active: Boolean)
    fun onTrackpadReleased()
    fun onOpenHoneycombFromCatcher(anchorX: Float? = null, anchorY: Float? = null)
}

internal fun resolveIsSplitKeyboard(splitMode: SplitKeyboardMode, config: Configuration): Boolean =
    when (splitMode) {
        SplitKeyboardMode.ALWAYS -> true
        SplitKeyboardMode.OFF -> false
        SplitKeyboardMode.AUTO ->
            config.screenWidthDp >= 600 ||
                config.orientation == Configuration.ORIENTATION_LANDSCAPE
    }

private data class KeyboardPalette(
    val bg: Color,
    val keyBg: Color,
    val keyPressedBg: Color,
    val funcKeyBg: Color,
    val accentBg: Color,
    val accentText: Color,
    val keyText: Color,
    val hintText: Color,
    val barBg: Color,
    val chipBg: Color,
)

@Composable
private fun rememberKeyboardPalette(): KeyboardPalette {
    val dark = isSystemInDarkTheme()
    return remember(dark) {
        if (dark) {
            KeyboardPalette(
                bg = Color(0xFF14161A),
                keyBg = Color(0xFF282C34),
                keyPressedBg = Color(0xFF3E4654),
                funcKeyBg = Color(0xFF1F232A),
                accentBg = Color(0xFF2F81F7),
                accentText = Color.White,
                keyText = Color(0xFFF0F3F7),
                hintText = Color(0xFF8B949E),
                barBg = Color(0xFF181B20),
                chipBg = Color(0xFF252A33),
            )
        } else {
            KeyboardPalette(
                bg = Color(0xFFE8ECF2),
                keyBg = Color(0xFFFFFFFF),
                keyPressedBg = Color(0xFFDCE6F7),
                funcKeyBg = Color(0xFFD5DCE6),
                accentBg = Color(0xFF1A73E8),
                accentText = Color.White,
                keyText = Color(0xFF1F2328),
                hintText = Color(0xFF6B7280),
                barBg = Color(0xFFF1F4F9),
                chipBg = Color(0xFFE0E6EF),
            )
        }
    }
}

/**
 * Full IME root view:
 * - Supports BOTH bottom-docked mode AND a Floating, Drag-to-Move, Corner-Drag-to-Resize
 *   keyboard card (with independent persisted size/position for Compact vs Split foldable layouts!).
 * - When Honeycomb is open, renders the organic radial hex cluster around the tapped character
 *   while keeping the keyboard 100% directly interactive in 1 tap!
 */
@Composable
fun VoidInputImeRootView(
    state: KeyboardUiState,
    spatialModel: SpatialTouchModel,
    hapticEnabled: Boolean,
    callbacks: KeyboardCallbacks,
) {
    val view = LocalView.current
    val density = LocalDensity.current
    val config = LocalConfiguration.current
    val palette = rememberKeyboardPalette()

    val isSplit = resolveIsSplitKeyboard(state.splitMode, config)
    val isSplitFloating = isSplit && state.splitFloatingKeyboard
    val isCompactFloating = !isSplit && state.floatingKeyboard
    val isFloatingActive = isSplitFloating || isCompactFloating
    val activeFloatingLayout = if (isSplit) state.floatingSplitLayout else state.floatingCompactLayout

    var rootWidthPx by remember { mutableFloatStateOf(0f) }
    var rootHeightPx by remember { mutableFloatStateOf(0f) }
    var keyboardHeightPx by remember { mutableFloatStateOf(0f) }
    var floatingCardHeightPx by remember { mutableFloatStateOf(0f) }
    var floatingCardTopPx by remember { mutableFloatStateOf(0f) }

    val statusBarTopPx = with(density) { WindowInsets.statusBars.asPaddingValues().calculateTopPadding().toPx() }
    val navBarBottomPx = with(density) { WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding().toPx() }
    val hexRadiusPx = with(density) { 27.dp.toPx() }

    // Compact floating geometry in root px
    val minCardW = minOf(rootWidthPx * FloatingKeyboardLayout.MIN_WIDTH_FRACTION, with(density) { 270.dp.toPx() })
        .coerceAtLeast(with(density) { 220.dp.toPx() })
    val maxCardW = (rootWidthPx - with(density) { 12.dp.toPx() }).coerceAtLeast(minCardW)
    val floatingCardWidthPx = if (rootWidthPx > 0f) {
        (rootWidthPx * activeFloatingLayout.widthFraction).coerceIn(minCardW, maxCardW)
    } else {
        0f
    }
    val topSafePx = statusBarTopPx + with(density) { 8.dp.toPx() }
    val bottomSafePx = (rootHeightPx - navBarBottomPx - with(density) { 8.dp.toPx() }).coerceAtLeast(topSafePx + 120f)
    val freeX = (rootWidthPx - floatingCardWidthPx).coerceAtLeast(0f)
    val freeY = (bottomSafePx - topSafePx - floatingCardHeightPx).coerceAtLeast(0f)
    val floatingPosX = (freeX * activeFloatingLayout.offsetXFraction).coerceIn(0f, freeX)
    val floatingPosY = (topSafePx + freeY * activeFloatingLayout.offsetYFraction)
        .coerceIn(topSafePx, (bottomSafePx - floatingCardHeightPx).coerceAtLeast(topSafePx))

    val honeycombCells = remember(
        state.reselectActive,
        state.reselectCenterText,
        state.reselectOptions,
        state.honeycombAnchorX,
        state.honeycombAnchorY,
        isFloatingActive,
        floatingCardTopPx,
        rootWidthPx,
        rootHeightPx,
        keyboardHeightPx,
    ) {
        if (!state.reselectActive || state.reselectOptions.isEmpty() || rootWidthPx <= 0f || rootHeightPx <= 0f) {
            emptyList()
        } else {
            val overlayHeightPx = if (isFloatingActive) {
                rootHeightPx.coerceAtLeast(hexRadiusPx * 4f)
            } else {
                (rootHeightPx - keyboardHeightPx).coerceAtLeast(hexRadiusPx * 4f)
            }
            val defaultAnchorX = rootWidthPx * 0.5f
            val defaultAnchorY = if (isFloatingActive && floatingCardTopPx > hexRadiusPx * 3f) {
                (floatingCardTopPx - hexRadiusPx * 2.5f).coerceAtLeast(hexRadiusPx * 2.5f)
            } else {
                (overlayHeightPx - hexRadiusPx * 2.5f).coerceAtLeast(hexRadiusPx * 2.5f)
            }
            val anchorX = state.honeycombAnchorX ?: defaultAnchorX
            val anchorY = state.honeycombAnchorY ?: defaultAnchorY

            HoneycombLayoutEngine.buildCells(
                centerText = state.reselectCenterText,
                candidates = state.reselectOptions,
                anchorX = anchorX,
                anchorY = anchorY,
                viewportWidth = rootWidthPx,
                viewportHeight = overlayHeightPx,
                baseRadiusPx = hexRadiusPx,
            )
        }
    }

    fun hoverTickHaptic() {
        if (hapticEnabled) {
            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        }
    }

    var steerPointerPos by remember { mutableStateOf<Offset?>(null) }
    var trackpadActive by remember { mutableStateOf(false) }
    var trackpadPointerPos by remember { mutableStateOf<Offset?>(null) }

    val onTrackpadPointerChanged: (Boolean, Offset?) -> Unit = { active, pos ->
        trackpadActive = active
        trackpadPointerPos = if (active) pos else null
    }

    val renderHoneycombOverlay: @Composable (Modifier) -> Unit = { overlayModifier ->
        if (state.reselectActive && honeycombCells.isNotEmpty()) {
            HoneycombRadialOverlay(
                cells = honeycombCells,
                hoveredCandidateIndex = state.hoveredCandidateIndex,
                steerPointerX = steerPointerPos?.x,
                steerPointerY = steerPointerPos?.y,
                wholeSpanEnIndex = state.wholeSpanEnIndex,
                wholeSpanEnText = state.wholeSpanEnText,
                wholeSpanAltEnIndex = state.wholeSpanAltEnIndex,
                wholeSpanAltEnText = state.wholeSpanAltEnText,
                onHoverCandidate = { idx ->
                    if (idx != state.hoveredCandidateIndex) {
                        hoverTickHaptic()
                        callbacks.onPreviewCandidate(idx)
                    }
                },
                onTapCandidate = { idx ->
                    if (hapticEnabled) {
                        view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                    }
                    callbacks.onSelectCandidate(idx)
                },
                onDragReleaseCandidate = { idx ->
                    if (idx != null) {
                        callbacks.onSelectCandidate(idx)
                    } else {
                        callbacks.onCancelPreview()
                    }
                },
                onDismiss = {
                    callbacks.onCancelPreview()
                },
                modifier = overlayModifier,
            )
        }
    }

    MaterialTheme {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .onGloballyPositioned { coords ->
                    rootWidthPx = coords.size.width.toFloat()
                    rootHeightPx = coords.size.height.toFloat()
                }
        ) {
            if (isSplitFloating && rootWidthPx > 0f) {
                // iPad-style True Left/Right Split Floating Keyboard:
                // Two independent floating cards on left & right edges with REAL transparent
                // click-through space in the middle, corner-drag resize, and vertical/horizontal move!
                IpadSplitFloatingKeyboard(
                    state = state,
                    layout = state.floatingSplitLayout,
                    spatialModel = spatialModel,
                    hapticEnabled = hapticEnabled,
                    palette = palette,
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    topSafePx = topSafePx,
                    bottomSafePx = bottomSafePx,
                    honeycombCells = honeycombCells,
                    trackpadActive = trackpadActive,
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    onSteerPointerChanged = { steerPointerPos = it },
                    callbacks = callbacks,
                    onTopChanged = { topPx ->
                        if (topPx > 0f) floatingCardTopPx = topPx
                    },
                )

                renderHoneycombOverlay(Modifier.fillMaxSize())
            } else if (isCompactFloating && rootWidthPx > 0f) {
                // Single Compact Floating Card (phone/cover screen)
                val latestLayout by rememberUpdatedState(activeFloatingLayout)
                val latestIsSplit by rememberUpdatedState(isSplit)
                val latestFreeX by rememberUpdatedState(freeX)
                val latestFreeY by rememberUpdatedState(freeY)
                val latestRootW by rememberUpdatedState(rootWidthPx)
                val latestCardH by rememberUpdatedState(floatingCardHeightPx)

                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = palette.bg,
                    shadowElevation = 10.dp,
                    border = BorderStroke(
                        width = if (state.isManipulatingFloatingKeyboard) 1.5.dp else 1.dp,
                        color = if (state.isManipulatingFloatingKeyboard) {
                            palette.accentBg
                        } else {
                            palette.hintText.copy(alpha = 0.28f)
                        },
                    ),
                    modifier = Modifier
                        .offset { IntOffset(floatingPosX.roundToInt(), floatingPosY.roundToInt()) }
                        .width(with(density) { floatingCardWidthPx.toDp() })
                        .onGloballyPositioned { coords ->
                            val b = coords.boundsInRoot()
                            val h = coords.size.height.toFloat()
                            if (h > 0f) {
                                floatingCardHeightPx = h
                                floatingCardTopPx = b.top
                            }
                            callbacks.onFloatingBoundsChanged(
                                listOf(
                                    AndroidRect(
                                        b.left.roundToInt(),
                                        b.top.roundToInt(),
                                        b.right.roundToInt(),
                                        b.bottom.roundToInt(),
                                    )
                                )
                            )
                        }
                ) {
                    Column(modifier = Modifier.fillMaxWidth()) {
                        VoidInputKeyboardView(
                            state = state,
                            spatialModel = spatialModel,
                            hapticEnabled = hapticEnabled,
                            callbacks = callbacks,
                            isFloating = true,
                            floatingHeightScale = activeFloatingLayout.heightScale,
                            floatingWidthFraction = activeFloatingLayout.widthFraction,
                            honeycombCells = honeycombCells,
                            rootWidthPx = rootWidthPx,
                            rootHeightPx = rootHeightPx,
                            trackpadActive = trackpadActive,
                            onTrackpadPointerChanged = onTrackpadPointerChanged,
                            onSteerPointerChanged = { steerPointerPos = it },
                        )

                        // Bottom Move + Dual-Corner Resize Control Strip
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(28.dp)
                                .background(palette.barBg)
                                .padding(horizontal = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            // Bottom-Left Resize Grip (drag left = wider, drag down = taller)
                            Box(
                                modifier = Modifier
                                    .width(38.dp)
                                    .height(26.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .pointerInput(Unit) {
                                        var draft = latestLayout
                                        detectDragGestures(
                                            onDragStart = {
                                                draft = latestLayout
                                                callbacks.onFloatingManipulationChanged(true)
                                            },
                                            onDrag = { change, dragAmount ->
                                                change.consume()
                                                val rw = latestRootW.coerceAtLeast(300f)
                                                val ch = latestCardH.coerceAtLeast(180f)
                                                val dW = -dragAmount.x / rw * 1.15f
                                                val dH = dragAmount.y / ch * 0.9f
                                                draft = draft.copy(
                                                    widthFraction = draft.widthFraction + dW,
                                                    heightScale = draft.heightScale + dH,
                                                ).clamped()
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, false)
                                            },
                                            onDragEnd = {
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                            onDragCancel = {
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                        )
                                    },
                                contentAlignment = Alignment.Center,
                            ) {
                                Text(
                                    text = "◣",
                                    color = palette.hintText,
                                    fontSize = 12.sp,
                                )
                            }

                            // Mode toggle (忘 / EN) placed right beside bottom-left grip (below-left of comma)
                            Text(
                                text = when (state.mode) {
                                    ActivationMode.ACTIVE -> "忘"
                                    ActivationMode.INACTIVE -> "EN"
                                    ActivationMode.BYPASSED -> "🔒"
                                },
                                color = if (state.mode == ActivationMode.ACTIVE) palette.accentBg else palette.keyText,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(
                                        if (state.mode == ActivationMode.ACTIVE) {
                                            palette.accentBg.copy(alpha = 0.16f)
                                        } else {
                                            palette.chipBg
                                        }
                                    )
                                    .clickable {
                                        if (hapticEnabled) {
                                            view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                                        }
                                        callbacks.onToggleMode()
                                    }
                                    .padding(horizontal = 9.dp, vertical = 3.dp),
                            )

                            // Center Drag-to-Move Pill
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .height(26.dp)
                                    .clip(RoundedCornerShape(10.dp))
                                    .pointerInput(Unit) {
                                        var draft = latestLayout
                                        detectDragGestures(
                                            onDragStart = {
                                                draft = latestLayout
                                                callbacks.onFloatingManipulationChanged(true)
                                            },
                                            onDrag = { change, dragAmount ->
                                                change.consume()
                                                val nextOffX = if (latestFreeX > 1f) {
                                                    draft.offsetXFraction + dragAmount.x / latestFreeX
                                                } else {
                                                    draft.offsetXFraction
                                                }
                                                val nextOffY = if (latestFreeY > 1f) {
                                                    draft.offsetYFraction + dragAmount.y / latestFreeY
                                                } else {
                                                    draft.offsetYFraction
                                                }
                                                draft = draft.copy(
                                                    offsetXFraction = nextOffX,
                                                    offsetYFraction = nextOffY,
                                                ).clamped()
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, false)
                                            },
                                            onDragEnd = {
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                            onDragCancel = {
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                        )
                                    },
                                contentAlignment = Alignment.Center,
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    Box(
                                        modifier = Modifier
                                            .width(42.dp)
                                            .height(4.dp)
                                            .clip(RoundedCornerShape(2.dp))
                                            .background(palette.hintText.copy(alpha = 0.55f))
                                    )
                                }
                            }

                            // Quick Reset-Size + Dock + Settings buttons
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp),
                            ) {
                                Text(
                                    text = "↺",
                                    color = palette.hintText,
                                    fontSize = 13.sp,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .clickable {
                                            if (hapticEnabled) {
                                                view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                                            }
                                            callbacks.onFloatingLayoutChanged(
                                                false,
                                                FloatingKeyboardLayout.DEFAULT_COMPACT,
                                                true,
                                            )
                                        }
                                        .padding(horizontal = 5.dp, vertical = 2.dp),
                                )
                                Text(
                                    text = "⤓",
                                    color = palette.accentBg,
                                    fontSize = 13.sp,
                                    fontWeight = FontWeight.Bold,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .clickable {
                                            if (hapticEnabled) {
                                                view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                                            }
                                            callbacks.onToggleFloatingKeyboard(false)
                                        }
                                        .padding(horizontal = 5.dp, vertical = 2.dp),
                                )
                                Text(
                                    text = "⚙",
                                    color = palette.hintText,
                                    fontSize = 13.sp,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .clickable {
                                            if (hapticEnabled) {
                                                view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                                            }
                                            callbacks.onOpenSettings()
                                        }
                                        .padding(horizontal = 5.dp, vertical = 2.dp),
                                )
                            }

                            // Bottom-Right Resize Grip (drag right = wider, drag down = taller)
                            Box(
                                modifier = Modifier
                                    .width(38.dp)
                                    .height(26.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .pointerInput(Unit) {
                                        var draft = latestLayout
                                        detectDragGestures(
                                            onDragStart = {
                                                draft = latestLayout
                                                callbacks.onFloatingManipulationChanged(true)
                                            },
                                            onDrag = { change, dragAmount ->
                                                change.consume()
                                                val rw = latestRootW.coerceAtLeast(300f)
                                                val ch = latestCardH.coerceAtLeast(180f)
                                                val dW = dragAmount.x / rw * 1.15f
                                                val dH = dragAmount.y / ch * 0.9f
                                                draft = draft.copy(
                                                    widthFraction = draft.widthFraction + dW,
                                                    heightScale = draft.heightScale + dH,
                                                ).clamped()
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, false)
                                            },
                                            onDragEnd = {
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                            onDragCancel = {
                                                callbacks.onFloatingLayoutChanged(latestIsSplit, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                        )
                                    },
                                contentAlignment = Alignment.Center,
                            ) {
                                Text(
                                    text = "◢",
                                    color = palette.hintText,
                                    fontSize = 12.sp,
                                )
                            }
                        }
                    }
                }

                renderHoneycombOverlay(Modifier.fillMaxSize())
            } else {
                // Docked keyboard at bottom of IME window
                Box(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .onGloballyPositioned { coords ->
                            val h = coords.size.height
                            if (h > 0 && h.toFloat() != keyboardHeightPx) {
                                keyboardHeightPx = h.toFloat()
                                callbacks.onKeyboardHeightChanged(h)
                            }
                        }
                ) {
                    VoidInputKeyboardView(
                        state = state,
                        spatialModel = spatialModel,
                        hapticEnabled = hapticEnabled,
                        callbacks = callbacks,
                        isFloating = false,
                        floatingHeightScale = 1f,
                        floatingWidthFraction = 1f,
                        honeycombCells = honeycombCells,
                        rootWidthPx = rootWidthPx,
                        rootHeightPx = rootHeightPx,
                        trackpadActive = trackpadActive,
                        onTrackpadPointerChanged = onTrackpadPointerChanged,
                        onSteerPointerChanged = { steerPointerPos = it },
                    )
                }

                // Floating Honeycomb Radial Candidate Overlay bounded STRICTLY above the docked keyboard
                // so letters, Backspace, Space, and symbols remain 100% directly interactive in 1 tap!
                val overlayHeightPx = (rootHeightPx - keyboardHeightPx).coerceAtLeast(0f)
                val overlayModifier = if (overlayHeightPx > 0f) {
                    Modifier
                        .align(Alignment.TopStart)
                        .fillMaxWidth()
                        .height(with(density) { overlayHeightPx.toDp() })
                } else {
                    Modifier.fillMaxSize()
                }
                renderHoneycombOverlay(overlayModifier)
            }

            // Compact 48x40dp Double-Tap & Post-Trackpad Cursor Catcher:
            // Armed briefly (500ms after Tap 1 on text, or 680ms after Spacebar trackpad release)
            // directly over the cursor so Tap 2 opens Honeycomb IMMEDIATELY on ACTION_DOWN and tracks
            // that same continuous finger for live hold-and-drag release-to-select!
            var catcherGestureActive by remember { mutableStateOf(false) }
            var catcherOriginX by remember { mutableFloatStateOf(0f) }
            var catcherOriginY by remember { mutableFloatStateOf(0f) }
            val latestHoneycombCells by rememberUpdatedState(honeycombCells)
            val latestCatcherX by rememberUpdatedState(state.cursorCatcherX)
            val latestCatcherY by rememberUpdatedState(state.cursorCatcherY)
            val catcherHalfWPx = with(density) { 24.dp.toPx() }
            val catcherHalfHPx = with(density) { 20.dp.toPx() }
            val catcherDragPx = with(density) { 14.dp.toPx() }

            val showCatcher = catcherGestureActive ||
                (!state.reselectActive && state.cursorCatcherX != null && state.cursorCatcherY != null)
            if (showCatcher) {
                val maxCatcherBottom = if (isFloatingActive) rootHeightPx else (rootHeightPx - keyboardHeightPx).coerceAtLeast(0f)
                val liveOriginX = if (catcherGestureActive) {
                    catcherOriginX
                } else {
                    ((state.cursorCatcherX ?: 0f) - catcherHalfWPx).coerceIn(0f, (rootWidthPx - catcherHalfWPx * 2f).coerceAtLeast(0f))
                }
                val liveOriginY = if (catcherGestureActive) {
                    catcherOriginY
                } else {
                    ((state.cursorCatcherY ?: 0f) - catcherHalfHPx).coerceIn(0f, (maxCatcherBottom - catcherHalfHPx * 2f).coerceAtLeast(0f))
                }

                Box(
                    modifier = Modifier
                        .offset { IntOffset(liveOriginX.roundToInt(), liveOriginY.roundToInt()) }
                        .width(48.dp)
                        .height(40.dp)
                        .pointerInput(Unit) {
                            awaitEachGesture {
                                val down = awaitPointerEvent().changes.firstOrNull { it.changedToDownIgnoreConsumed() }
                                    ?: return@awaitEachGesture
                                down.consume()
                                val anchorX = latestCatcherX ?: (liveOriginX + catcherHalfWPx)
                                val anchorY = latestCatcherY ?: (liveOriginY + catcherHalfHPx)
                                val lockedOrigX = (anchorX - catcherHalfWPx).coerceIn(0f, (rootWidthPx - catcherHalfWPx * 2f).coerceAtLeast(0f))
                                val lockedOrigY = (anchorY - catcherHalfHPx).coerceIn(0f, (maxCatcherBottom - catcherHalfHPx * 2f).coerceAtLeast(0f))
                                catcherOriginX = lockedOrigX
                                catcherOriginY = lockedOrigY
                                catcherGestureActive = true

                                if (hapticEnabled) {
                                    view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                                }
                                callbacks.onOpenHoneycombFromCatcher(anchorX, anchorY)

                                val downAtMs = SystemClock.uptimeMillis()
                                var dragged = false
                                var currentHover: Int? = null
                                try {
                                    while (true) {
                                        val event = awaitPointerEvent()
                                        val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                        val pos = change.position
                                        val dist = (pos - down.position).getDistance()
                                        val heldMs = SystemClock.uptimeMillis() - downAtMs
                                        if (!dragged && (dist >= catcherDragPx || heldMs >= 260L)) {
                                            dragged = true
                                        }

                                        if (!change.pressed) {
                                            change.consume()
                                            if (dragged || currentHover != null) {
                                                val chosen = currentHover
                                                if (chosen != null) {
                                                    callbacks.onSelectCandidate(chosen)
                                                } else {
                                                    callbacks.onCancelPreview()
                                                }
                                            }
                                            // If quick Tap 2 without dragging: keep Honeycomb OPEN in tap-to-pick mode!
                                            break
                                        }

                                        if (dragged) {
                                            val rootX = lockedOrigX + pos.x
                                            val rootY = lockedOrigY + pos.y
                                            val hit = HoneycombLayoutEngine
                                                .hitTest(rootX, rootY, latestHoneycombCells)
                                                ?.takeUnless { it.isCenter }
                                                ?.candidateIndex
                                            if (hit != currentHover) {
                                                currentHover = hit
                                                hoverTickHaptic()
                                                callbacks.onPreviewCandidate(hit)
                                            }
                                        }
                                        change.consume()
                                    }
                                } finally {
                                    catcherGestureActive = false
                                }
                            }
                        }
                )
            }

            // Luminous Mouse-Pointer Dot (鼠标点) rendered smoothly under finger during Spacebar
            // cursor trackpad steering, matching the Honeycomb virtual pointer visual language!
            val tpPos = trackpadPointerPos
            if (trackpadActive && tpPos != null) {
                TrackpadPointerOverlay(
                    pointerPos = tpPos,
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    accentColor = palette.accentBg,
                    modifier = Modifier.fillMaxSize(),
                )
            }
        }
    }
}

@Composable
fun VoidInputKeyboardView(
    state: KeyboardUiState,
    spatialModel: SpatialTouchModel,
    hapticEnabled: Boolean,
    callbacks: KeyboardCallbacks,
    isFloating: Boolean = false,
    floatingHeightScale: Float = 1f,
    floatingWidthFraction: Float = 1f,
    honeycombCells: List<HoneycombCell> = emptyList(),
    rootWidthPx: Float = 0f,
    rootHeightPx: Float = 0f,
    trackpadActive: Boolean = false,
    onTrackpadPointerChanged: (Boolean, Offset?) -> Unit = { _, _ -> },
    onSteerPointerChanged: (Offset?) -> Unit = {},
) {
    val palette = rememberKeyboardPalette()
    val config = LocalConfiguration.current
    val view = LocalView.current

    val isSplit = resolveIsSplitKeyboard(state.splitMode, config)
    val baseKeyHeight = if (isSplit) 44.dp else 50.dp
    val keyHeight = if (isFloating) {
        (baseKeyHeight * floatingHeightScale).coerceIn(30.dp, 58.dp)
    } else {
        baseKeyHeight
    }
    val centerGap = when {
        !isSplit -> 0.dp
        isFloating -> (36.dp * floatingWidthFraction).coerceIn(14.dp, 48.dp)
        else -> 44.dp
    }

    // Clear stale key geometry when switching between Compact/Split, floating scale, or 9/10-key Row 2
    LaunchedEffect(
        isSplit,
        isFloating,
        floatingWidthFraction,
        floatingHeightScale,
        config.screenWidthDp,
        state.usesSemicolon,
        state.mode,
    ) {
        spatialModel.clearGeometries()
    }

    fun tapHaptic() {
        if (hapticEnabled) {
            view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
        }
    }

    // Track active multi-touch pointers inside the unified alpha spatial canvas
    val activePointerKeys = remember { mutableStateMapOf<PointerId, String>() }
    var alphaPadRootPos by remember { mutableStateOf(Offset.Zero) }
    var shiftBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    var backspaceBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }

    val navBarBottomDp = WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding()
    val columnModifier = if (isFloating) {
        Modifier
            .fillMaxWidth()
            .padding(horizontal = 4.dp, vertical = 4.dp)
    } else {
        Modifier
            .fillMaxWidth()
            .windowInsetsPadding(
                WindowInsets.systemBars
                    .union(WindowInsets.displayCutout)
                    .only(WindowInsetsSides.Horizontal)
            )
            .padding(start = 4.dp, end = 4.dp, top = 6.dp)
    }

    Surface(
        color = palette.bg,
        modifier = Modifier.fillMaxWidth()
    ) {
        Box(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = columnModifier,
            verticalArrangement = Arrangement.spacedBy(if (isFloating && floatingHeightScale < 0.82f) 3.dp else 5.dp),
        ) {
            if (state.layer == KeyboardLayer.ALPHA) {
                // Unified Multi-Touch Spatial Keypad Surface (handles pure (x, y) coords for all 26 keys!)
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .onGloballyPositioned { coords ->
                            alphaPadRootPos = coords.positionInRoot()
                        }
                        .pointerInput(isSplit, state.shiftOnce) {
                            awaitEachGesture {
                                while (true) {
                                    val event = awaitPointerEvent()
                                    for (change in event.changes) {
                                        val localPos = change.position
                                        val rootX = alphaPadRootPos.x + localPos.x
                                        val rootY = alphaPadRootPos.y + localPos.y

                                        // Do not hijack touches targeting Shift or Backspace edge buttons
                                        val inShift = shiftBoundsRoot?.contains(Offset(rootX, rootY)) == true
                                        val inBs = backspaceBoundsRoot?.contains(Offset(rootX, rootY)) == true
                                        if (change.changedToDownIgnoreConsumed()) {
                                            if (inShift || inBs) continue
                                            val nearest = spatialModel.findNearestKey(localPos.x, localPos.y, isSplit)
                                            if (nearest != null) {
                                                activePointerKeys[change.id] = nearest
                                                change.consume()
                                            }
                                        } else if (change.changedToUpIgnoreConsumed()) {
                                            val wasTracked = activePointerKeys.remove(change.id) != null
                                            if (wasTracked) {
                                                change.consume()
                                                val dist = spatialModel.classifyTouch(
                                                    x = localPos.x,
                                                    y = localPos.y,
                                                    isSplit = isSplit,
                                                    uppercase = state.shiftOnce,
                                                )
                                                val primary = dist.firstOrNull()?.key
                                                if (primary != null) {
                                                    tapHaptic()
                                                    callbacks.onSpatialLetter(
                                                        primaryKey = primary,
                                                        distribution = dist,
                                                        padX = localPos.x,
                                                        padY = localPos.y,
                                                        isSplit = isSplit,
                                                    )
                                                }
                                            }
                                        } else if (change.pressed) {
                                            if (activePointerKeys.containsKey(change.id)) {
                                                val nearest = spatialModel.findNearestKey(localPos.x, localPos.y, isSplit)
                                                if (nearest != null) {
                                                    activePointerKeys[change.id] = nearest
                                                }
                                            }
                                        } else {
                                            activePointerKeys.remove(change.id)
                                        }
                                    }
                                    if (event.changes.none { it.pressed }) {
                                        activePointerKeys.clear()
                                        break
                                    }
                                }
                            }
                        }
                ) {
                    val pressedSet = activePointerKeys.values.toSet()
                    Column(
                        modifier = Modifier.fillMaxWidth(),
                        verticalArrangement = Arrangement.spacedBy(5.dp),
                    ) {
                        // Row 1: Q W E R T | Y U I O P
                        SpatialKeyRow(
                            leftKeys = ALPHA_ROW_1.subList(0, 5),
                            rightKeys = ALPHA_ROW_1.subList(5, 10),
                            isSplit = isSplit,
                            centerGap = centerGap,
                            keyHeight = keyHeight,
                            palette = palette,
                            shiftActive = state.shiftOnce,
                            showHints = state.showXiaoheHints && state.mode == ActivationMode.ACTIVE,
                            keyHints = state.keyHints,
                            pressedKeys = pressedSet,
                            padRootPos = alphaPadRootPos,
                            spatialModel = spatialModel,
                        )

                        // Row 2: A S D F G | H J K L (plus ';' = ing for Microsoft / Sogou / Ziguang!)
                        val showSemicolonKey = state.usesSemicolon && state.mode == ActivationMode.ACTIVE
                        val row2Right = if (showSemicolonKey) {
                            ALPHA_ROW_2.subList(5, 9) + ";"
                        } else {
                            ALPHA_ROW_2.subList(5, 9)
                        }
                        SpatialKeyRow(
                            leftKeys = ALPHA_ROW_2.subList(0, 5),
                            rightKeys = row2Right,
                            isSplit = isSplit,
                            centerGap = centerGap,
                            keyHeight = keyHeight,
                            palette = palette,
                            shiftActive = state.shiftOnce,
                            showHints = state.showXiaoheHints && state.mode == ActivationMode.ACTIVE,
                            keyHints = state.keyHints,
                            pressedKeys = pressedSet,
                            padRootPos = alphaPadRootPos,
                            spatialModel = spatialModel,
                            sideInset = if (isSplit || showSemicolonKey) 0.dp else 12.dp,
                        )

                        // Row 3: Shift + Z X C V | B N M + Backspace
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            FuncKey(
                                label = if (state.shiftOnce) "⇧" else "↑",
                                bg = if (state.shiftOnce) palette.accentBg else palette.funcKeyBg,
                                fg = if (state.shiftOnce) palette.accentText else palette.keyText,
                                height = keyHeight,
                                modifier = Modifier
                                    .weight(1.45f)
                                    .onGloballyPositioned { shiftBoundsRoot = it.boundsInRoot() },
                                onClick = {
                                    tapHaptic()
                                    callbacks.onShiftTap()
                                },
                            )

                            ALPHA_ROW_3.subList(0, 4).forEach { raw ->
                                SpatialLetterKey(
                                    rawKey = raw,
                                    letter = if (state.shiftOnce) raw.uppercase() else raw,
                                    hint = if (state.showXiaoheHints && state.mode == ActivationMode.ACTIVE) {
                                        state.keyHints[raw]
                                    } else {
                                        null
                                    },
                                    pressed = raw in pressedSet,
                                    height = keyHeight,
                                    palette = palette,
                                    padRootPos = alphaPadRootPos,
                                    spatialModel = spatialModel,
                                    modifier = Modifier.weight(1f),
                                )
                            }

                            if (isSplit) {
                                Spacer(modifier = Modifier.width(centerGap))
                            }

                            ALPHA_ROW_3.subList(4, 7).forEach { raw ->
                                SpatialLetterKey(
                                    rawKey = raw,
                                    letter = if (state.shiftOnce) raw.uppercase() else raw,
                                    hint = if (state.showXiaoheHints && state.mode == ActivationMode.ACTIVE) {
                                        state.keyHints[raw]
                                    } else {
                                        null
                                    },
                                    pressed = raw in pressedSet,
                                    height = keyHeight,
                                    palette = palette,
                                    padRootPos = alphaPadRootPos,
                                    spatialModel = spatialModel,
                                    modifier = Modifier.weight(1f),
                                )
                            }

                            RepeatingBackspaceKey(
                                height = keyHeight,
                                palette = palette,
                                modifier = Modifier
                                    .weight(1.45f)
                                    .onGloballyPositioned { backspaceBoundsRoot = it.boundsInRoot() },
                                onStep = { isRepeat ->
                                    tapHaptic()
                                    callbacks.onBackspace(isRepeat)
                                },
                            )
                        }
                    }
                }
            } else {
                // Exact Gboard English (US) Symbol / Number keyboard — Page 1 (?123) & Page 2 (=\<)
                val isExtSymbols = state.layer == KeyboardLayer.SYMBOLS_EXT
                val row1 = if (isExtSymbols) GBOARD_SYMBOL_P2_ROW_1 else GBOARD_SYMBOL_P1_ROW_1
                val row2 = if (isExtSymbols) GBOARD_SYMBOL_P2_ROW_2 else GBOARD_SYMBOL_P1_ROW_2
                val row3 = if (isExtSymbols) GBOARD_SYMBOL_P2_ROW_3 else GBOARD_SYMBOL_P1_ROW_3

                SplitableSymbolRow(
                    leftKeys = row1.subList(0, 5),
                    rightKeys = row1.subList(5, 10),
                    isSplit = isSplit,
                    centerGap = centerGap,
                    keyHeight = keyHeight,
                    palette = palette,
                    onPress = { sym ->
                        tapHaptic()
                        callbacks.onSymbol(sym)
                    },
                )
                SplitableSymbolRow(
                    leftKeys = row2.subList(0, 5),
                    rightKeys = row2.subList(5, 10),
                    isSplit = isSplit,
                    centerGap = centerGap,
                    keyHeight = keyHeight,
                    palette = palette,
                    onPress = { sym ->
                        tapHaptic()
                        callbacks.onSymbol(sym)
                    },
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FuncKey(
                        label = if (isExtSymbols) "?123" else "=\\<",
                        bg = palette.funcKeyBg,
                        fg = palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(1.45f),
                        onClick = {
                            tapHaptic()
                            callbacks.onToggleSymbolPage()
                        },
                    )
                    row3.subList(0, 4).forEach { sym ->
                        FuncKey(
                            label = sym,
                            bg = palette.keyBg,
                            fg = palette.keyText,
                            height = keyHeight,
                            modifier = Modifier.weight(1f),
                            onClick = {
                                tapHaptic()
                                callbacks.onSymbol(sym)
                            },
                        )
                    }
                    if (isSplit) {
                        Spacer(modifier = Modifier.width(centerGap))
                    }
                    row3.subList(4, 7).forEach { sym ->
                        FuncKey(
                            label = sym,
                            bg = palette.keyBg,
                            fg = palette.keyText,
                            height = keyHeight,
                            modifier = Modifier.weight(1f),
                            onClick = {
                                tapHaptic()
                                callbacks.onSymbol(sym)
                            },
                        )
                    }
                    RepeatingBackspaceKey(
                        height = keyHeight,
                        palette = palette,
                        modifier = Modifier.weight(1.45f),
                        onStep = { isRepeat ->
                            tapHaptic()
                            callbacks.onBackspace(isRepeat)
                        },
                    )
                }
            }

            // Bottom row (exact Gboard layout): ?123/ABC · ,/< · Space (cursor swipe!) · ./> · Enter
            val isExtSymbols = state.layer == KeyboardLayer.SYMBOLS_EXT
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                FuncKey(
                    label = if (state.layer == KeyboardLayer.ALPHA) "?123" else "ABC",
                    bg = palette.funcKeyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(1.35f),
                    onClick = {
                        tapHaptic()
                        callbacks.onToggleLayer()
                    },
                )

                FuncKey(
                    label = when {
                        isExtSymbols -> "<"
                        state.layer == KeyboardLayer.SYMBOLS -> ","
                        state.mode == ActivationMode.ACTIVE -> "，"
                        else -> ","
                    },
                    bg = palette.funcKeyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(0.95f),
                    onClick = {
                        tapHaptic()
                        callbacks.onSymbol(if (isExtSymbols) "<" else ",")
                    },
                )

                val spaceLabel = when {
                    state.postTrackpadArmed -> "再按/按住 · 蜂巢选词"
                    state.ghostKey.isNotEmpty() -> "忘筌 · ${state.ghostKey}"
                    state.mode == ActivationMode.ACTIVE -> "忘筌 · 长按触控板"
                    state.mode == ActivationMode.BYPASSED -> "🔒 EN"
                    else -> "Space"
                }
                SpaceCursorSliderKey(
                    label = spaceLabel,
                    height = keyHeight,
                    palette = palette,
                    modifier = Modifier.weight(if (isSplit) 4.8f else 4.2f),
                    postTrackpadArmed = state.postTrackpadArmed,
                    honeycombCells = honeycombCells,
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    onSteerPointerChanged = onSteerPointerChanged,
                    onTap = {
                        tapHaptic()
                        callbacks.onSpace()
                    },
                    onTrackpadActivateHaptic = {
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                        }
                    },
                    onCursorMove2D = { dx, dy ->
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        }
                        callbacks.onMoveCursor2D(dx, dy)
                    },
                    onTrackpadReleased = {
                        callbacks.onTrackpadReleased()
                    },
                    onOpenHoneycombFromTrackpad = {
                        tapHaptic()
                        callbacks.onOpenHoneycombFromCatcher(null, null)
                    },
                    onHoverHoneycombCandidate = { idx ->
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        }
                        callbacks.onPreviewCandidate(idx)
                    },
                    onSelectHoneycombCandidate = { idx ->
                        tapHaptic()
                        callbacks.onSelectCandidate(idx)
                    },
                    onCancelHoneycomb = {
                        callbacks.onCancelPreview()
                    },
                )

                FuncKey(
                    label = when {
                        isExtSymbols -> ">"
                        state.layer == KeyboardLayer.SYMBOLS -> "."
                        state.mode == ActivationMode.ACTIVE -> "。"
                        else -> "."
                    },
                    bg = palette.funcKeyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(0.95f),
                    onClick = {
                        tapHaptic()
                        callbacks.onSymbol(if (isExtSymbols) ">" else ".")
                    },
                )

                FuncKey(
                    label = state.enterAction.label,
                    bg = palette.accentBg,
                    fg = palette.accentText,
                    height = keyHeight,
                    modifier = Modifier.weight(1.65f),
                    onClick = {
                        tapHaptic()
                        callbacks.onEnter()
                    },
                )
            }

            if (isFloating) {
                Spacer(modifier = Modifier.height(2.dp))
            } else {
                // Docked bottom footer strip cleanly clearing Android's system `⌄` (left ~0..74dp)
                // and system `🌐` IME switcher (right ~0..74dp) icons with ZERO overlap!
                val footerHeight = if (navBarBottomDp > 38.dp) navBarBottomDp else 38.dp
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(footerHeight),
                ) {
                    Row(
                        modifier = Modifier
                            .align(Alignment.CenterStart)
                            .padding(start = 82.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        val modeLabel = when (state.mode) {
                            ActivationMode.ACTIVE -> "忘 / EN"
                            ActivationMode.INACTIVE -> "EN / 忘"
                            ActivationMode.BYPASSED -> "🔒 EN"
                        }
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(10.dp))
                                .background(
                                    if (state.mode == ActivationMode.ACTIVE) {
                                        palette.accentBg.copy(alpha = 0.16f)
                                    } else {
                                        palette.chipBg
                                    }
                                )
                                .clickable(enabled = state.mode != ActivationMode.BYPASSED) {
                                    tapHaptic()
                                    callbacks.onToggleMode()
                                }
                                .padding(horizontal = 10.dp, vertical = 4.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = modeLabel,
                                color = if (state.mode == ActivationMode.ACTIVE) palette.accentBg else palette.hintText,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }

                        if (state.openjevConnected && state.mode == ActivationMode.ACTIVE) {
                            Text(
                                text = "AI",
                                color = Color(0xFF2EA043),
                                fontSize = 10.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    }

                    val rightFooterEndPad = if (config.screenWidthDp >= 480) 110.dp else 100.dp
                    Row(
                        modifier = Modifier
                            .align(Alignment.CenterEnd)
                            .padding(end = rightFooterEndPad),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(10.dp))
                                .background(palette.chipBg)
                                .clickable {
                                    tapHaptic()
                                    callbacks.onToggleFloatingKeyboard(isSplit)
                                }
                                .padding(horizontal = 7.dp, vertical = 4.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = "⤢",
                                color = palette.hintText,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Medium,
                            )
                        }

                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(10.dp))
                                .background(palette.chipBg)
                                .clickable {
                                    tapHaptic()
                                    callbacks.onOpenSettings()
                                }
                                .padding(horizontal = 7.dp, vertical = 4.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = "⚙",
                                color = palette.hintText,
                                fontSize = 12.sp,
                            )
                        }
                    }
                }
            }
        }

        KeyboardTrackpadVisualAndCatcherOverlay(
            trackpadActive = trackpadActive,
            postTrackpadArmed = state.postTrackpadArmed,
            reselectActive = state.reselectActive,
            honeycombCells = honeycombCells,
            rootWidthPx = rootWidthPx,
            rootHeightPx = rootHeightPx,
            palette = palette,
            hapticEnabled = hapticEnabled,
            onSteerPointerChanged = onSteerPointerChanged,
            callbacks = callbacks,
            modifier = Modifier.matchParentSize(),
        )
        }
    }
}

@Composable
private fun SpatialKeyRow(
    leftKeys: List<String>,
    rightKeys: List<String>,
    isSplit: Boolean,
    centerGap: Dp,
    keyHeight: Dp,
    palette: KeyboardPalette,
    shiftActive: Boolean,
    showHints: Boolean,
    keyHints: Map<String, String>,
    pressedKeys: Set<String>,
    padRootPos: Offset,
    spatialModel: SpatialTouchModel,
    sideInset: Dp = 0.dp,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = sideInset),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        leftKeys.forEach { raw ->
            SpatialLetterKey(
                rawKey = raw,
                letter = if (shiftActive) raw.uppercase() else raw,
                hint = if (showHints) keyHints[raw] else null,
                pressed = raw in pressedKeys,
                height = keyHeight,
                palette = palette,
                padRootPos = padRootPos,
                spatialModel = spatialModel,
                modifier = Modifier.weight(1f),
            )
        }
        if (isSplit) {
            Spacer(modifier = Modifier.width(centerGap))
        }
        rightKeys.forEach { raw ->
            SpatialLetterKey(
                rawKey = raw,
                letter = if (shiftActive) raw.uppercase() else raw,
                hint = if (showHints) keyHints[raw] else null,
                pressed = raw in pressedKeys,
                height = keyHeight,
                palette = palette,
                padRootPos = padRootPos,
                spatialModel = spatialModel,
                modifier = Modifier.weight(1f),
            )
        }
    }
}

@Composable
private fun SpatialLetterKey(
    rawKey: String,
    letter: String,
    hint: String?,
    pressed: Boolean,
    height: Dp,
    palette: KeyboardPalette,
    padRootPos: Offset,
    spatialModel: SpatialTouchModel,
    modifier: Modifier = Modifier,
) {
    Box(
        modifier = modifier
            .height(height)
            .onGloballyPositioned { coords ->
                val b = coords.boundsInRoot()
                val relCx = b.center.x - padRootPos.x
                val relCy = b.center.y - padRootPos.y
                if (b.width > 1f && b.height > 1f) {
                    spatialModel.updateKeyGeometry(
                        KeyGeometry(
                            key = rawKey,
                            centerX = relCx,
                            centerY = relCy,
                            width = b.width,
                            height = b.height,
                        )
                    )
                }
            }
            .clip(RoundedCornerShape(7.dp))
            .background(if (pressed) palette.keyPressedBg else palette.keyBg)
            .padding(vertical = 2.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            Text(
                text = letter,
                color = palette.keyText,
                fontSize = 19.sp,
                fontWeight = if (pressed) FontWeight.SemiBold else FontWeight.Normal,
            )
            if (hint != null) {
                Text(
                    text = hint,
                    color = palette.hintText,
                    fontSize = 9.sp,
                    maxLines = 1,
                )
            }
        }
    }
}

@Composable
private fun SplitableSymbolRow(
    leftKeys: List<String>,
    rightKeys: List<String>,
    isSplit: Boolean,
    centerGap: Dp,
    keyHeight: Dp,
    palette: KeyboardPalette,
    onPress: (String) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        leftKeys.forEach { sym ->
            FuncKey(
                label = sym,
                bg = palette.keyBg,
                fg = palette.keyText,
                height = keyHeight,
                modifier = Modifier.weight(1f),
                onClick = { onPress(sym) },
            )
        }
        if (isSplit) {
            Spacer(modifier = Modifier.width(centerGap))
        }
        rightKeys.forEach { sym ->
            FuncKey(
                label = sym,
                bg = palette.keyBg,
                fg = palette.keyText,
                height = keyHeight,
                modifier = Modifier.weight(1f),
                onClick = { onPress(sym) },
            )
        }
    }
}

@Composable
private fun FuncKey(
    label: String,
    bg: Color,
    fg: Color,
    height: Dp,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(bg)
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = label,
            color = fg,
            fontSize = 15.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
    }
}

@Composable
private fun RepeatingBackspaceKey(
    height: Dp,
    palette: KeyboardPalette,
    modifier: Modifier = Modifier,
    onStep: (isRepeat: Boolean) -> Unit,
) {
    val scope = rememberCoroutineScope()
    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(palette.funcKeyBg)
            .pointerInput(Unit) {
                detectTapGestures(
                    onPress = {
                        onStep(false)
                        val repeatJob = scope.launch {
                            delay(380)
                            while (true) {
                                onStep(true)
                                delay(65)
                            }
                        }
                        try {
                            tryAwaitRelease()
                        } finally {
                            repeatJob.cancel()
                        }
                    }
                )
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = "⌫",
            color = palette.keyText,
            fontSize = 18.sp,
            fontWeight = FontWeight.Medium,
        )
    }
}

/**
 * Non-intercepting glowing Mouse-Pointer Dot (鼠标点) rendered across the IME overlay during
 * Spacebar cursor trackpad steering — matches the Honeycomb virtual pointer visual feel and
 * displays a crisp outer halo pulse when auto-gliding against any screen edge!
 */
@Composable
private fun TrackpadPointerOverlay(
    pointerPos: Offset,
    rootWidthPx: Float,
    rootHeightPx: Float,
    accentColor: Color,
    modifier: Modifier = Modifier,
) {
    val density = LocalDensity.current
    val edgeZonePx = with(density) { 22.dp.toPx() }
    val haloRadiusPx = with(density) { 20.dp.toPx() }
    val ringRadiusPx = with(density) { 12.dp.toPx() }
    val dotRadiusPx = with(density) { 6.5.dp.toPx() }
    val strokePx = with(density) { 2.dp.toPx() }

    Canvas(modifier = modifier) {
        val cx = pointerPos.x.coerceIn(dotRadiusPx, (size.width - dotRadiusPx).coerceAtLeast(dotRadiusPx))
        val cy = pointerPos.y.coerceIn(dotRadiusPx, (size.height - dotRadiusPx).coerceAtLeast(dotRadiusPx))
        val center = Offset(cx, cy)

        val nearEdge = (rootWidthPx > 0f && (pointerPos.x < edgeZonePx || pointerPos.x > rootWidthPx - edgeZonePx)) ||
            (rootHeightPx > 0f && (pointerPos.y < edgeZonePx || pointerPos.y > rootHeightPx - edgeZonePx))

        // Soft outer luminous halo (stronger when edge auto-glide is engaged)
        drawCircle(
            color = accentColor.copy(alpha = if (nearEdge) 0.34f else 0.22f),
            radius = if (nearEdge) haloRadiusPx * 1.2f else haloRadiusPx,
            center = center,
        )
        // Crisp ring indicator
        drawCircle(
            color = accentColor.copy(alpha = if (nearEdge) 0.85f else 0.55f),
            radius = ringRadiusPx,
            center = center,
            style = Stroke(width = strokePx),
        )
        // White-bordered core mouse-pointer dot
        drawCircle(
            color = Color.White,
            radius = dotRadiusPx + strokePx * 0.65f,
            center = center,
        )
        drawCircle(
            color = accentColor,
            radius = dotRadiusPx,
            center = center,
        )
    }
}

/**
 * Keyboard-Wide Trackpad Veil & Post-Trackpad Quick Honeycomb Catcher:
 * - While Spacebar cursor trackpad is active: gently dims keys with a floating trackpad hint pill
 *   so the keyboard visibly becomes a smooth touchpad (non-intercepting).
 * - During the 680ms post-trackpad armed window: touching down ANYWHERE on the keyboard (even if
 *   your thumb slid far off the Spacebar onto letter keys!) immediately opens Honeycomb and lets
 *   you hold-and-drag with the exact same accelerating HoneycombJoystickMapper + screen-edge
 *   auto-glide + glowing Honeycomb pointer dot, or quick-tap to keep Honeycomb open!
 */
@Composable
private fun KeyboardTrackpadVisualAndCatcherOverlay(
    trackpadActive: Boolean,
    postTrackpadArmed: Boolean,
    reselectActive: Boolean,
    honeycombCells: List<HoneycombCell>,
    rootWidthPx: Float,
    rootHeightPx: Float,
    palette: KeyboardPalette,
    hapticEnabled: Boolean,
    onSteerPointerChanged: (Offset?) -> Unit,
    callbacks: KeyboardCallbacks,
    modifier: Modifier = Modifier,
) {
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val view = LocalView.current
    val steerDragPx = with(density) { 12.dp.toPx() }
    val edgeZonePx = with(density) { 22.dp.toPx() }
    val maxEdgeStepPx = with(density) { 4.2.dp.toPx() }

    val latestHoneycombCells by rememberUpdatedState(honeycombCells)
    val latestRootW by rememberUpdatedState(rootWidthPx)
    val latestRootH by rememberUpdatedState(rootHeightPx)
    val latestOnSteerPointer by rememberUpdatedState(onSteerPointerChanged)
    val latestCallbacks by rememberUpdatedState(callbacks)
    val latestHaptic by rememberUpdatedState(hapticEnabled)

    var catcherBoundsRoot by remember { mutableStateOf(androidx.compose.ui.geometry.Rect.Zero) }
    var steeringActive by remember { mutableStateOf(false) }

    if (trackpadActive && !steeringActive) {
        // Non-intercepting frosted trackpad veil over dimmed keys
        Box(
            modifier = modifier
                .background(palette.bg.copy(alpha = 0.52f))
                .border(1.dp, palette.accentBg.copy(alpha = 0.35f), RoundedCornerShape(10.dp)),
            contentAlignment = Alignment.Center,
        ) {
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(14.dp))
                    .background(palette.barBg.copy(alpha = 0.90f))
                    .border(1.dp, palette.accentBg.copy(alpha = 0.45f), RoundedCornerShape(14.dp))
                    .padding(horizontal = 12.dp, vertical = 5.dp),
            ) {
                Text(
                    text = "⊹ 触控板 · 滑移光标，松手落位",
                    color = palette.accentBg,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
        return
    }

    val showCatcher = steeringActive || (postTrackpadArmed && !reselectActive)
    if (!showCatcher) return

    Box(
        modifier = modifier
            .onGloballyPositioned { coords ->
                catcherBoundsRoot = coords.boundsInRoot()
            }
            .background(
                if (steeringActive) Color.Transparent else palette.accentBg.copy(alpha = 0.06f)
            )
            .border(
                width = if (steeringActive) 0.dp else 1.dp,
                color = if (steeringActive) Color.Transparent else palette.accentBg.copy(alpha = 0.30f),
                shape = RoundedCornerShape(10.dp),
            )
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitPointerEvent().changes.firstOrNull { it.changedToDownIgnoreConsumed() }
                        ?: return@awaitEachGesture
                    down.consume()

                    steeringActive = true
                    if (latestHaptic) {
                        view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                    }
                    latestCallbacks.onOpenHoneycombFromCatcher(null, null)

                    val downAtMs = SystemClock.uptimeMillis()
                    val downRootX = catcherBoundsRoot.left + down.position.x
                    val downRootY = catcherBoundsRoot.top + down.position.y
                    var lastLocalPos = down.position
                    var curFingerRootX = downRootX
                    var curFingerRootY = downRootY
                    var dragged = false
                    var currentHover: Int? = null
                    var joystickBounds: HoneycombJoystickBounds? = null
                    var virtualX = 0f
                    var virtualY = 0f

                    fun ensureJoystickBounds(): HoneycombJoystickBounds? {
                        val existing = joystickBounds
                        if (existing != null) return existing
                        val cells = latestHoneycombCells
                        if (cells.isEmpty()) return null
                        val b = HoneycombJoystickMapper.buildBounds(
                            cells = cells,
                            downRootX = downRootX,
                            downRootY = downRootY,
                            screenWidthPx = latestRootW,
                            screenHeightPx = latestRootH,
                            density = density.density,
                        ) ?: return null
                        joystickBounds = b
                        virtualX = b.centerX
                        virtualY = b.centerY
                        return b
                    }

                    fun updateHoverAtVirtual() {
                        val cells = latestHoneycombCells
                        if (cells.isEmpty()) return
                        latestOnSteerPointer(Offset(virtualX, virtualY))
                        val hit = HoneycombLayoutEngine
                            .hitTest(virtualX, virtualY, cells)
                            ?.takeUnless { it.isCenter }
                            ?.candidateIndex
                        if (hit != currentHover) {
                            currentHover = hit
                            if (latestHaptic) {
                                view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                            }
                            latestCallbacks.onPreviewCandidate(hit)
                        }
                    }

                    val edgeGlideJob = scope.launch {
                        while (true) {
                            delay(16)
                            if (!dragged) continue
                            val b = ensureJoystickBounds() ?: continue
                            val (vx, vy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
                                fingerRootX = curFingerRootX,
                                fingerRootY = curFingerRootY,
                                screenWidthPx = latestRootW,
                                screenHeightPx = latestRootH,
                                edgeZonePx = edgeZonePx,
                                maxStepPerTickPx = maxEdgeStepPx,
                            )
                            if (vx != 0f || vy != 0f) {
                                val nx = (virtualX + vx).coerceIn(b.minX, b.maxX)
                                val ny = (virtualY + vy).coerceIn(b.minY, b.maxY)
                                if (nx != virtualX || ny != virtualY) {
                                    virtualX = nx
                                    virtualY = ny
                                    updateHoverAtVirtual()
                                }
                            }
                        }
                    }

                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            val pos = change.position
                            val stepX = pos.x - lastLocalPos.x
                            val stepY = pos.y - lastLocalPos.y
                            lastLocalPos = pos
                            curFingerRootX = catcherBoundsRoot.left + pos.x
                            curFingerRootY = catcherBoundsRoot.top + pos.y

                            val deltaFromDown = pos - down.position
                            if (!dragged && (deltaFromDown.getDistance() >= steerDragPx || SystemClock.uptimeMillis() - downAtMs >= 240L)) {
                                dragged = true
                                val b = ensureJoystickBounds()
                                if (b != null) {
                                    val (nx, ny) = HoneycombJoystickMapper.stepAndClamp(
                                        b.centerX,
                                        b.centerY,
                                        deltaFromDown.x,
                                        deltaFromDown.y,
                                        b,
                                    )
                                    virtualX = nx
                                    virtualY = ny
                                    updateHoverAtVirtual()
                                }
                            } else if (dragged) {
                                val b = ensureJoystickBounds()
                                if (b != null) {
                                    val (nx, ny) = HoneycombJoystickMapper.stepAndClamp(
                                        virtualX,
                                        virtualY,
                                        stepX,
                                        stepY,
                                        b,
                                    )
                                    virtualX = nx
                                    virtualY = ny
                                    updateHoverAtVirtual()
                                }
                            }

                            if (!change.pressed) {
                                change.consume()
                                if (dragged || currentHover != null) {
                                    val chosen = currentHover
                                    if (chosen != null) {
                                        if (latestHaptic) {
                                            view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                                        }
                                        latestCallbacks.onSelectCandidate(chosen)
                                    } else {
                                        latestCallbacks.onCancelPreview()
                                    }
                                }
                                break
                            }
                            change.consume()
                        }
                    } finally {
                        edgeGlideJob.cancel()
                        latestOnSteerPointer(null)
                        steeringActive = false
                    }
                }
            },
        contentAlignment = Alignment.TopCenter,
    ) {
        if (!steeringActive) {
            Box(
                modifier = Modifier
                    .padding(top = 6.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(palette.barBg.copy(alpha = 0.88f))
                    .border(1.dp, palette.accentBg.copy(alpha = 0.42f), RoundedCornerShape(12.dp))
                    .padding(horizontal = 10.dp, vertical = 3.dp),
            ) {
                Text(
                    text = "⬡ 轻点键盘任意处 · 展开蜂巢",
                    color = palette.accentBg,
                    fontSize = 10.5.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
    }
}

/**
 * iPhone-style 2D Trackpad Spacebar + Post-Trackpad Quick Honeycomb Launcher:
 * - Quick tap -> inserts Space immediately.
 * - Press & hold (~200ms) or drag -> haptic tick & enters 2D Trackpad mode with luminous mouse-pointer
 *   dot (鼠标点), velocity acceleration, and screen-edge auto-glide in all 4 directions!
 * - Releasing after Trackpad arms a 680ms keyboard-wide quick-Honeycomb window so tapping ANYWHERE
 *   on the keyboard immediately opens Honeycomb & enters virtual joystick steering!
 */
@Composable
private fun SpaceCursorSliderKey(
    label: String,
    height: Dp,
    palette: KeyboardPalette,
    modifier: Modifier = Modifier,
    postTrackpadArmed: Boolean = false,
    honeycombCells: List<HoneycombCell> = emptyList(),
    rootWidthPx: Float = 0f,
    rootHeightPx: Float = 0f,
    onTrackpadPointerChanged: (Boolean, Offset?) -> Unit = { _, _ -> },
    onSteerPointerChanged: (Offset?) -> Unit = {},
    onTap: () -> Unit,
    onTrackpadActivateHaptic: () -> Unit,
    onCursorMove2D: (dx: Int, dy: Int) -> Unit,
    onTrackpadReleased: () -> Unit = {},
    onOpenHoneycombFromTrackpad: () -> Unit = {},
    onHoverHoneycombCandidate: (Int?) -> Unit = {},
    onSelectHoneycombCandidate: (Int) -> Unit = {},
    onCancelHoneycomb: () -> Unit = {},
) {
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val stepXPx = with(density) { 14.dp.toPx() }
    val stepYPx = with(density) { 24.dp.toPx() }
    val dragActivatePx = with(density) { 10.dp.toPx() }
    val steerDragPx = with(density) { 12.dp.toPx() }
    val edgeZonePx = with(density) { 22.dp.toPx() }
    val maxEdgeStepPx = with(density) { 4.2.dp.toPx() } // ~260dp/s at 60Hz

    val latestOnTap by rememberUpdatedState(onTap)
    val latestOnActivateHaptic by rememberUpdatedState(onTrackpadActivateHaptic)
    val latestOnMove2D by rememberUpdatedState(onCursorMove2D)
    val latestPostTrackpadArmed by rememberUpdatedState(postTrackpadArmed)
    val latestHoneycombCells by rememberUpdatedState(honeycombCells)
    val latestRootW by rememberUpdatedState(rootWidthPx)
    val latestRootH by rememberUpdatedState(rootHeightPx)
    val latestOnTrackpadPointer by rememberUpdatedState(onTrackpadPointerChanged)
    val latestOnSteerPointer by rememberUpdatedState(onSteerPointerChanged)
    val latestOnTrackpadReleased by rememberUpdatedState(onTrackpadReleased)
    val latestOnOpenHoneycomb by rememberUpdatedState(onOpenHoneycombFromTrackpad)
    val latestOnHoverHoneycomb by rememberUpdatedState(onHoverHoneycombCandidate)
    val latestOnSelectHoneycomb by rememberUpdatedState(onSelectHoneycombCandidate)
    val latestOnCancelHoneycomb by rememberUpdatedState(onCancelHoneycomb)

    var spaceBoundsRoot by remember { mutableStateOf(androidx.compose.ui.geometry.Rect.Zero) }
    var trackpadActive by remember { mutableStateOf(false) }
    var steeringHoneycomb by remember { mutableStateOf(false) }

    Box(
        modifier = modifier
            .height(height)
            .onGloballyPositioned { coords ->
                spaceBoundsRoot = coords.boundsInRoot()
            }
            .clip(RoundedCornerShape(7.dp))
            .background(
                when {
                    trackpadActive || steeringHoneycomb -> palette.accentBg.copy(alpha = 0.22f)
                    postTrackpadArmed -> palette.accentBg.copy(alpha = 0.12f)
                    else -> palette.keyBg
                }
            )
            .pointerInput(stepXPx, stepYPx) {
                awaitEachGesture {
                    val down = awaitPointerEvent().changes.firstOrNull { it.changedToDownIgnoreConsumed() }
                        ?: return@awaitEachGesture
                    down.consume()

                    // Quick re-tap right after releasing Spacebar Trackpad -> open Honeycomb & steer
                    // with virtual accelerating trackpad + screen-edge auto-glide so EVERY tile
                    // (even bottom-most tiles near the phone bezel!) is effortlessly reachable!
                    if (latestPostTrackpadArmed) {
                        steeringHoneycomb = true
                        latestOnOpenHoneycomb()
                        val downAtMs = SystemClock.uptimeMillis()
                        val downRootX = spaceBoundsRoot.left + down.position.x
                        val downRootY = spaceBoundsRoot.top + down.position.y
                        var lastLocalPos = down.position
                        var curFingerRootX = downRootX
                        var curFingerRootY = downRootY
                        var dragged = false
                        var currentHover: Int? = null
                        var joystickBounds: HoneycombJoystickBounds? = null
                        var virtualX = 0f
                        var virtualY = 0f

                        fun ensureJoystickBounds(): HoneycombJoystickBounds? {
                            val existing = joystickBounds
                            if (existing != null) return existing
                            val cells = latestHoneycombCells
                            if (cells.isEmpty()) return null
                            val b = HoneycombJoystickMapper.buildBounds(
                                cells = cells,
                                downRootX = downRootX,
                                downRootY = downRootY,
                                screenWidthPx = latestRootW,
                                screenHeightPx = latestRootH,
                                density = density.density,
                            ) ?: return null
                            joystickBounds = b
                            virtualX = b.centerX
                            virtualY = b.centerY
                            return b
                        }

                        fun updateHoverAtVirtual() {
                            val cells = latestHoneycombCells
                            if (cells.isEmpty()) return
                            latestOnSteerPointer(Offset(virtualX, virtualY))
                            val hit = HoneycombLayoutEngine
                                .hitTest(virtualX, virtualY, cells)
                                ?.takeUnless { it.isCenter }
                                ?.candidateIndex
                            if (hit != currentHover) {
                                currentHover = hit
                                latestOnHoverHoneycomb(hit)
                            }
                        }

                        val edgeGlideJob = scope.launch {
                            while (true) {
                                delay(16)
                                if (!dragged) continue
                                val b = ensureJoystickBounds() ?: continue
                                val (vx, vy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
                                    fingerRootX = curFingerRootX,
                                    fingerRootY = curFingerRootY,
                                    screenWidthPx = latestRootW,
                                    screenHeightPx = latestRootH,
                                    edgeZonePx = edgeZonePx,
                                    maxStepPerTickPx = maxEdgeStepPx,
                                )
                                if (vx != 0f || vy != 0f) {
                                    val nx = (virtualX + vx).coerceIn(b.minX, b.maxX)
                                    val ny = (virtualY + vy).coerceIn(b.minY, b.maxY)
                                    if (nx != virtualX || ny != virtualY) {
                                        virtualX = nx
                                        virtualY = ny
                                        updateHoverAtVirtual()
                                    }
                                }
                            }
                        }

                        try {
                            while (true) {
                                val event = awaitPointerEvent()
                                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                val pos = change.position
                                val stepX = pos.x - lastLocalPos.x
                                val stepY = pos.y - lastLocalPos.y
                                lastLocalPos = pos
                                curFingerRootX = spaceBoundsRoot.left + pos.x
                                curFingerRootY = spaceBoundsRoot.top + pos.y

                                val deltaFromDown = pos - down.position
                                if (!dragged && (deltaFromDown.getDistance() >= steerDragPx || SystemClock.uptimeMillis() - downAtMs >= 240L)) {
                                    dragged = true
                                    val b = ensureJoystickBounds()
                                    if (b != null) {
                                        // Apply accumulated initial displacement from down so first slide feels instant
                                        val (nx, ny) = HoneycombJoystickMapper.stepAndClamp(
                                            b.centerX,
                                            b.centerY,
                                            deltaFromDown.x,
                                            deltaFromDown.y,
                                            b,
                                        )
                                        virtualX = nx
                                        virtualY = ny
                                        updateHoverAtVirtual()
                                    }
                                } else if (dragged) {
                                    val b = ensureJoystickBounds()
                                    if (b != null) {
                                        val (nx, ny) = HoneycombJoystickMapper.stepAndClamp(
                                            virtualX,
                                            virtualY,
                                            stepX,
                                            stepY,
                                            b,
                                        )
                                        virtualX = nx
                                        virtualY = ny
                                        updateHoverAtVirtual()
                                    }
                                }

                                if (!change.pressed) {
                                    change.consume()
                                    if (dragged || currentHover != null) {
                                        val chosen = currentHover
                                        if (chosen != null) {
                                            latestOnSelectHoneycomb(chosen)
                                        } else {
                                            latestOnCancelHoneycomb()
                                        }
                                    }
                                    // Quick tap without holding/dragging -> leave Honeycomb OPEN for tapping!
                                    break
                                }
                                change.consume()
                            }
                        } finally {
                            edgeGlideJob.cancel()
                            latestOnSteerPointer(null)
                            steeringHoneycomb = false
                        }
                        return@awaitEachGesture
                    }

                    var inTrackpad = false
                    var lastPos = down.position
                    var curFingerRoot = Offset(
                        spaceBoundsRoot.left + down.position.x,
                        spaceBoundsRoot.top + down.position.y,
                    )
                    var accumX = 0f
                    var accumY = 0f

                    val holdJob = scope.launch {
                        delay(200)
                        if (!inTrackpad) {
                            inTrackpad = true
                            trackpadActive = true
                            accumX = 0f
                            accumY = 0f
                            latestOnTrackpadPointer(true, curFingerRoot)
                            latestOnActivateHaptic()
                        }
                    }

                    // Screen-edge auto-glide during Spacebar cursor trackpad steering so sliding
                    // against the left/right/top/bottom screen bezel keeps gliding smoothly!
                    val trackpadEdgeGlideJob = scope.launch {
                        var tickCount = 0
                        while (true) {
                            delay(62)
                            if (!inTrackpad) continue
                            val rw = latestRootW
                            val rh = latestRootH
                            if (rw <= 0f || rh <= 0f) continue
                            var edgeDx = 0
                            var edgeDy = 0
                            if (curFingerRoot.x < edgeZonePx) edgeDx = -1
                            else if (curFingerRoot.x > rw - edgeZonePx) edgeDx = 1
                            // Vertical edge auto-glide ticks every 3rd frame (~185ms/line) for crisp line control
                            tickCount++
                            if (tickCount % 3 == 0) {
                                if (curFingerRoot.y < edgeZonePx) edgeDy = -1
                                else if (curFingerRoot.y > rh - edgeZonePx) edgeDy = 1
                            }
                            if (edgeDx != 0 || edgeDy != 0) {
                                latestOnMove2D(edgeDx, edgeDy)
                            }
                        }
                    }

                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break

                            if (change.changedToUpIgnoreConsumed()) {
                                holdJob.cancel()
                                change.consume()
                                if (!inTrackpad) {
                                    latestOnTap()
                                } else {
                                    latestOnTrackpadReleased()
                                }
                                break
                            }
                            if (!change.pressed) {
                                holdJob.cancel()
                                if (inTrackpad) {
                                    latestOnTrackpadReleased()
                                }
                                break
                            }

                            val pos = change.position
                            curFingerRoot = Offset(
                                spaceBoundsRoot.left + pos.x,
                                spaceBoundsRoot.top + pos.y,
                            )
                            if (!inTrackpad) {
                                val distFromDown = (pos - down.position).getDistance()
                                if (distFromDown >= dragActivatePx) {
                                    holdJob.cancel()
                                    inTrackpad = true
                                    trackpadActive = true
                                    lastPos = pos
                                    accumX = 0f
                                    accumY = 0f
                                    latestOnTrackpadPointer(true, curFingerRoot)
                                    latestOnActivateHaptic()
                                }
                            } else {
                                latestOnTrackpadPointer(true, curFingerRoot)
                                val dxPx = pos.x - lastPos.x
                                val dyPx = pos.y - lastPos.y
                                lastPos = pos
                                // Adaptive trackpad velocity curve: slow thumb glide = 1-char precision,
                                // brisk swipe accelerates up to ~2.05x for effortless long-sentence traversal!
                                val stepSpeed = kotlin.math.hypot(dxPx.toDouble(), dyPx.toDouble()).toFloat()
                                val accel = (1f + (stepSpeed / (stepXPx * 1.45f)).coerceIn(0f, 1.05f))
                                accumX += dxPx * accel
                                accumY += dyPx * (1f + (accel - 1f) * 0.45f)

                                var stepsX = 0
                                while (accumX >= stepXPx) {
                                    accumX -= stepXPx
                                    stepsX++
                                }
                                while (accumX <= -stepXPx) {
                                    accumX += stepXPx
                                    stepsX--
                                }

                                var stepsY = 0
                                while (accumY >= stepYPx) {
                                    accumY -= stepYPx
                                    stepsY++
                                }
                                while (accumY <= -stepYPx) {
                                    accumY += stepYPx
                                    stepsY--
                                }

                                if (stepsX != 0 || stepsY != 0) {
                                    latestOnMove2D(stepsX, stepsY)
                                }
                            }
                            change.consume()
                        }
                    } finally {
                        holdJob.cancel()
                        trackpadEdgeGlideJob.cancel()
                        latestOnTrackpadPointer(false, null)
                        trackpadActive = false
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = when {
                steeringHoneycomb -> "⬡ 拖动选字 · 松手确认"
                trackpadActive -> "⊹ 触控板 · 上下左右滑移"
                else -> label
            },
            color = if (trackpadActive || steeringHoneycomb || postTrackpadArmed) palette.accentBg else palette.hintText,
            fontSize = 12.sp,
            fontWeight = if (trackpadActive || steeringHoneycomb || postTrackpadArmed) FontWeight.SemiBold else FontWeight.Normal,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

/**
 * iPad-Style True Left/Right Split Floating Keyboard for Foldables & Tablets:
 * - Renders TWO separate floating rounded keyboard cards anchored on the left & right sides
 *   with REAL transparent click-through app space in between!
 * - Inner bottom-corner resize grips (`◢` on Left Half inner corner, `◣` on Right Half inner corner)
 *   smoothly resize BOTH halves' width (`0.24..0.46`) and height (`0.65..1.25`) without colliding
 *   with Android's left/right screen-edge back gesture!
 * - Bottom drag handles (`━━`) on EITHER half smoothly glide BOTH halves vertically up/down and
 *   horizontally inward/outward together!
 * - Both halves register keys in unified root coordinates so 2D Gaussian spatial typo healing and
 *   personal EMA touch calibration work seamlessly across both thumbs!
 */
@Composable
private fun IpadSplitFloatingKeyboard(
    state: KeyboardUiState,
    layout: FloatingKeyboardLayout,
    spatialModel: SpatialTouchModel,
    hapticEnabled: Boolean,
    palette: KeyboardPalette,
    rootWidthPx: Float,
    rootHeightPx: Float,
    topSafePx: Float,
    bottomSafePx: Float,
    honeycombCells: List<HoneycombCell>,
    trackpadActive: Boolean,
    onTrackpadPointerChanged: (Boolean, Offset?) -> Unit,
    onSteerPointerChanged: (Offset?) -> Unit,
    callbacks: KeyboardCallbacks,
    onTopChanged: (Float) -> Unit,
) {
    val view = LocalView.current
    val density = LocalDensity.current

    fun tapHaptic() {
        if (hapticEnabled) {
            view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
        }
    }

    val clampedLayout = layout.clampedForSplit()
    val keyHeight = (46.dp * clampedLayout.heightScale).coerceIn(30.dp, 62.dp)
    val rowGap = if (clampedLayout.heightScale < 0.82f) 3.dp else 5.dp

    val minHalfW = with(density) { 165.dp.toPx() }.coerceAtMost(rootWidthPx * 0.44f)
    val maxHalfW = (rootWidthPx * FloatingKeyboardLayout.MAX_SPLIT_HALF_WIDTH_FRACTION).coerceAtLeast(minHalfW)
    val halfWidthPx = (rootWidthPx * clampedLayout.widthFraction).coerceIn(minHalfW, maxHalfW)

    val maxEdgeInsetPx = ((rootWidthPx - halfWidthPx * 2f - with(density) { 16.dp.toPx() }) * 0.5f)
        .coerceAtLeast(with(density) { 4.dp.toPx() })
    val minEdgeInsetPx = with(density) { 4.dp.toPx() }
    val edgeInsetPx = (rootWidthPx * clampedLayout.offsetXFraction).coerceIn(minEdgeInsetPx, maxEdgeInsetPx)

    var leftHalfHeightPx by remember { mutableFloatStateOf(0f) }
    var rightHalfHeightPx by remember { mutableFloatStateOf(0f) }
    val sharedHalfHeightPx = maxOf(leftHalfHeightPx, rightHalfHeightPx)

    val freeY = (bottomSafePx - topSafePx - sharedHalfHeightPx).coerceAtLeast(0f)
    val posY = (topSafePx + freeY * clampedLayout.offsetYFraction)
        .coerceIn(topSafePx, (bottomSafePx - sharedHalfHeightPx).coerceAtLeast(topSafePx))
    val leftX = edgeInsetPx
    val rightX = (rootWidthPx - edgeInsetPx - halfWidthPx).coerceAtLeast(leftX + halfWidthPx + with(density) { 12.dp.toPx() })

    var leftBoundsRect by remember { mutableStateOf<AndroidRect?>(null) }
    var rightBoundsRect by remember { mutableStateOf<AndroidRect?>(null) }

    fun publishBounds() {
        val list = buildList {
            leftBoundsRect?.takeIf { !it.isEmpty }?.let { add(it) }
            rightBoundsRect?.takeIf { !it.isEmpty }?.let { add(it) }
        }
        if (list.isNotEmpty()) {
            callbacks.onFloatingBoundsChanged(list)
        }
    }

    // Clear stale key geometries whenever split half dimensions or active scheme rows change
    val showSemicolonKey = state.usesSemicolon && state.mode == ActivationMode.ACTIVE
    LaunchedEffect(
        clampedLayout.widthFraction,
        clampedLayout.heightScale,
        clampedLayout.offsetXFraction,
        clampedLayout.offsetYFraction,
        showSemicolonKey,
    ) {
        spatialModel.clearGeometries()
    }

    val latestLayout by rememberUpdatedState(clampedLayout)
    val latestFreeY by rememberUpdatedState(freeY)
    val latestRootW by rememberUpdatedState(rootWidthPx)
    val latestHalfH by rememberUpdatedState(sharedHalfHeightPx)

    val borderStroke = BorderStroke(
        width = if (state.isManipulatingFloatingKeyboard) 1.5.dp else 1.dp,
        color = if (state.isManipulatingFloatingKeyboard) {
            palette.accentBg
        } else {
            palette.hintText.copy(alpha = 0.28f)
        },
    )

    val halfWidthDp = with(density) { halfWidthPx.toDp() }

    // === LEFT FLOATING HALF ===
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = palette.bg,
        shadowElevation = 10.dp,
        border = borderStroke,
        modifier = Modifier
            .offset { IntOffset(leftX.roundToInt(), posY.roundToInt()) }
            .width(halfWidthDp)
            .onGloballyPositioned { coords ->
                val b = coords.boundsInRoot()
                val h = coords.size.height.toFloat()
                if (h > 0f) {
                    leftHalfHeightPx = h
                    onTopChanged(b.top)
                }
                leftBoundsRect = AndroidRect(
                    b.left.roundToInt(),
                    b.top.roundToInt(),
                    b.right.roundToInt(),
                    b.bottom.roundToInt(),
                )
                publishBounds()
            },
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            SplitHalfKeyboardContent(
                isLeftHalf = true,
                state = state,
                spatialModel = spatialModel,
                keyHeight = keyHeight,
                rowGap = rowGap,
                palette = palette,
                hapticEnabled = hapticEnabled,
                honeycombCells = honeycombCells,
                rootWidthPx = rootWidthPx,
                rootHeightPx = rootHeightPx,
                trackpadActive = trackpadActive,
                onTrackpadPointerChanged = onTrackpadPointerChanged,
                onSteerPointerChanged = onSteerPointerChanged,
                callbacks = callbacks,
            )

            // Left Half Bottom Control Bar: [忘/EN + AI]  [━━ drag move]  [◢ inner-corner resize]
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(28.dp)
                    .background(palette.barBg)
                    .padding(horizontal = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                Text(
                    text = when (state.mode) {
                        ActivationMode.ACTIVE -> "忘 / EN"
                        ActivationMode.INACTIVE -> "EN / 忘"
                        ActivationMode.BYPASSED -> "🔒"
                    },
                    color = if (state.mode == ActivationMode.ACTIVE) palette.accentBg else palette.keyText,
                    fontSize = 10.5.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(
                            if (state.mode == ActivationMode.ACTIVE) {
                                palette.accentBg.copy(alpha = 0.16f)
                            } else {
                                palette.chipBg
                            }
                        )
                        .clickable(enabled = state.mode != ActivationMode.BYPASSED) {
                            tapHaptic()
                            callbacks.onToggleMode()
                        }
                        .padding(horizontal = 7.dp, vertical = 3.dp),
                )

                if (state.openjevConnected && state.mode == ActivationMode.ACTIVE) {
                    Text(
                        text = "AI",
                        color = Color(0xFF2EA043),
                        fontSize = 9.5.sp,
                        fontWeight = FontWeight.SemiBold,
                    )
                }

                // Drag handle: moves BOTH halves up/down & inward/outward
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(26.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .pointerInput(Unit) {
                            var draft = latestLayout
                            detectDragGestures(
                                onDragStart = {
                                    draft = latestLayout
                                    callbacks.onFloatingManipulationChanged(true)
                                },
                                onDrag = { change, dragAmount ->
                                    change.consume()
                                    val rw = latestRootW.coerceAtLeast(360f)
                                    val nextOffX = draft.offsetXFraction + dragAmount.x / rw
                                    val nextOffY = if (latestFreeY > 1f) {
                                        draft.offsetYFraction + dragAmount.y / latestFreeY
                                    } else {
                                        draft.offsetYFraction
                                    }
                                    draft = draft.copy(
                                        offsetXFraction = nextOffX,
                                        offsetYFraction = nextOffY,
                                    ).clampedForSplit()
                                    callbacks.onFloatingLayoutChanged(true, draft, false)
                                },
                                onDragEnd = {
                                    callbacks.onFloatingLayoutChanged(true, draft, true)
                                    callbacks.onFloatingManipulationChanged(false)
                                },
                                onDragCancel = {
                                    callbacks.onFloatingLayoutChanged(true, draft, true)
                                    callbacks.onFloatingManipulationChanged(false)
                                },
                            )
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Box(
                        modifier = Modifier
                            .width(34.dp)
                            .height(4.dp)
                            .clip(RoundedCornerShape(2.dp))
                            .background(palette.hintText.copy(alpha = 0.55f))
                    )
                }

                // Inner Bottom-Right Resize Grip (drag right toward center = wider, drag down = taller!)
                // Positioned on inner edge to stay 100% clear of Android's left-edge back gesture!
                Box(
                    modifier = Modifier
                        .width(34.dp)
                        .height(26.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .pointerInput(Unit) {
                            var draft = latestLayout
                            detectDragGestures(
                                onDragStart = {
                                    draft = latestLayout
                                    callbacks.onFloatingManipulationChanged(true)
                                },
                                onDrag = { change, dragAmount ->
                                    change.consume()
                                    val rw = latestRootW.coerceAtLeast(360f)
                                    val ch = latestHalfH.coerceAtLeast(180f)
                                    val dW = dragAmount.x / rw * 1.15f
                                    val dH = dragAmount.y / ch * 0.9f
                                    draft = draft.copy(
                                        widthFraction = draft.widthFraction + dW,
                                        heightScale = draft.heightScale + dH,
                                    ).clampedForSplit()
                                    callbacks.onFloatingLayoutChanged(true, draft, false)
                                },
                                onDragEnd = {
                                    callbacks.onFloatingLayoutChanged(true, draft, true)
                                    callbacks.onFloatingManipulationChanged(false)
                                },
                                onDragCancel = {
                                    callbacks.onFloatingLayoutChanged(true, draft, true)
                                    callbacks.onFloatingManipulationChanged(false)
                                },
                            )
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = "◢",
                        color = palette.hintText,
                        fontSize = 12.sp,
                    )
                }
            }
        }
    }

    // === RIGHT FLOATING HALF ===
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = palette.bg,
        shadowElevation = 10.dp,
        border = borderStroke,
        modifier = Modifier
            .offset { IntOffset(rightX.roundToInt(), posY.roundToInt()) }
            .width(halfWidthDp)
            .onGloballyPositioned { coords ->
                val b = coords.boundsInRoot()
                val h = coords.size.height.toFloat()
                if (h > 0f) {
                    rightHalfHeightPx = h
                    onTopChanged(b.top)
                }
                rightBoundsRect = AndroidRect(
                    b.left.roundToInt(),
                    b.top.roundToInt(),
                    b.right.roundToInt(),
                    b.bottom.roundToInt(),
                )
                publishBounds()
            },
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            SplitHalfKeyboardContent(
                isLeftHalf = false,
                state = state,
                spatialModel = spatialModel,
                keyHeight = keyHeight,
                rowGap = rowGap,
                palette = palette,
                hapticEnabled = hapticEnabled,
                honeycombCells = honeycombCells,
                rootWidthPx = rootWidthPx,
                rootHeightPx = rootHeightPx,
                trackpadActive = trackpadActive,
                onTrackpadPointerChanged = onTrackpadPointerChanged,
                onSteerPointerChanged = onSteerPointerChanged,
                callbacks = callbacks,
            )

            // Right Half Bottom Control Bar: [◣ inner-corner resize]  [━━ drag move]  [↺] [⤓] [⚙]
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(28.dp)
                    .background(palette.barBg)
                    .padding(horizontal = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                // Inner Bottom-Left Resize Grip (drag left toward center = wider, drag down = taller!)
                // Positioned on inner edge to stay 100% clear of Android's right-edge back gesture!
                Box(
                    modifier = Modifier
                        .width(34.dp)
                        .height(26.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .pointerInput(Unit) {
                            var draft = latestLayout
                            detectDragGestures(
                                onDragStart = {
                                    draft = latestLayout
                                    callbacks.onFloatingManipulationChanged(true)
                                },
                                onDrag = { change, dragAmount ->
                                    change.consume()
                                    val rw = latestRootW.coerceAtLeast(360f)
                                    val ch = latestHalfH.coerceAtLeast(180f)
                                    val dW = -dragAmount.x / rw * 1.15f
                                    val dH = dragAmount.y / ch * 0.9f
                                    draft = draft.copy(
                                        widthFraction = draft.widthFraction + dW,
                                        heightScale = draft.heightScale + dH,
                                    ).clampedForSplit()
                                    callbacks.onFloatingLayoutChanged(true, draft, false)
                                },
                                onDragEnd = {
                                    callbacks.onFloatingLayoutChanged(true, draft, true)
                                    callbacks.onFloatingManipulationChanged(false)
                                },
                                onDragCancel = {
                                    callbacks.onFloatingLayoutChanged(true, draft, true)
                                    callbacks.onFloatingManipulationChanged(false)
                                },
                            )
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = "◣",
                        color = palette.hintText,
                        fontSize = 12.sp,
                    )
                }

                // Drag handle: moves BOTH halves up/down & inward/outward
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(26.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .pointerInput(Unit) {
                            var draft = latestLayout
                            detectDragGestures(
                                onDragStart = {
                                    draft = latestLayout
                                    callbacks.onFloatingManipulationChanged(true)
                                },
                                onDrag = { change, dragAmount ->
                                    change.consume()
                                    val rw = latestRootW.coerceAtLeast(360f)
                                    val nextOffX = draft.offsetXFraction - dragAmount.x / rw
                                    val nextOffY = if (latestFreeY > 1f) {
                                        draft.offsetYFraction + dragAmount.y / latestFreeY
                                    } else {
                                        draft.offsetYFraction
                                    }
                                    draft = draft.copy(
                                        offsetXFraction = nextOffX,
                                        offsetYFraction = nextOffY,
                                    ).clampedForSplit()
                                    callbacks.onFloatingLayoutChanged(true, draft, false)
                                },
                                onDragEnd = {
                                    callbacks.onFloatingLayoutChanged(true, draft, true)
                                    callbacks.onFloatingManipulationChanged(false)
                                },
                                onDragCancel = {
                                    callbacks.onFloatingLayoutChanged(true, draft, true)
                                    callbacks.onFloatingManipulationChanged(false)
                                },
                            )
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Box(
                        modifier = Modifier
                            .width(34.dp)
                            .height(4.dp)
                            .clip(RoundedCornerShape(2.dp))
                            .background(palette.hintText.copy(alpha = 0.55f))
                    )
                }

                Text(
                    text = "↺",
                    color = palette.hintText,
                    fontSize = 12.5.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .clickable {
                            tapHaptic()
                            callbacks.onFloatingLayoutChanged(
                                true,
                                FloatingKeyboardLayout.DEFAULT_SPLIT,
                                true,
                            )
                        }
                        .padding(horizontal = 4.dp, vertical = 2.dp),
                )

                Text(
                    text = "⤓",
                    color = palette.accentBg,
                    fontSize = 12.5.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .clickable {
                            tapHaptic()
                            callbacks.onToggleFloatingKeyboard(true)
                        }
                        .padding(horizontal = 4.dp, vertical = 2.dp),
                )

                Text(
                    text = "⚙",
                    color = palette.hintText,
                    fontSize = 12.5.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .clickable {
                            tapHaptic()
                            callbacks.onOpenSettings()
                        }
                        .padding(horizontal = 4.dp, vertical = 2.dp),
                )
            }
        }
    }
}

@Composable
private fun SplitHalfKeyboardContent(
    isLeftHalf: Boolean,
    state: KeyboardUiState,
    spatialModel: SpatialTouchModel,
    keyHeight: Dp,
    rowGap: Dp,
    palette: KeyboardPalette,
    hapticEnabled: Boolean,
    honeycombCells: List<HoneycombCell>,
    rootWidthPx: Float,
    rootHeightPx: Float,
    trackpadActive: Boolean,
    onTrackpadPointerChanged: (Boolean, Offset?) -> Unit,
    onSteerPointerChanged: (Offset?) -> Unit,
    callbacks: KeyboardCallbacks,
) {
    val view = LocalView.current
    val showHints = state.showXiaoheHints && state.mode == ActivationMode.ACTIVE
    val showSemicolonKey = state.usesSemicolon && state.mode == ActivationMode.ACTIVE

    fun tapHaptic() {
        if (hapticEnabled) {
            view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
        }
    }

    var halfPadRootPos by remember { mutableStateOf(Offset.Zero) }
    val activePointerKeys = remember { mutableStateMapOf<PointerId, String>() }
    var edgeButtonBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }

    Box(modifier = Modifier.fillMaxWidth()) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 4.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(rowGap),
    ) {
        if (state.layer == KeyboardLayer.ALPHA) {
            // Spatial Multi-Touch Keypad Surface registering & classifying in unified ROOT coordinates!
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .onGloballyPositioned { coords ->
                        halfPadRootPos = coords.positionInRoot()
                    }
                    .pointerInput(isLeftHalf, state.shiftOnce) {
                        awaitEachGesture {
                            while (true) {
                                val event = awaitPointerEvent()
                                for (change in event.changes) {
                                    val rootX = halfPadRootPos.x + change.position.x
                                    val rootY = halfPadRootPos.y + change.position.y
                                    val inEdgeBtn = edgeButtonBoundsRoot?.contains(Offset(rootX, rootY)) == true
                                    if (change.changedToDownIgnoreConsumed()) {
                                        if (inEdgeBtn) continue
                                        val nearest = spatialModel.findNearestKey(rootX, rootY, isSplit = true)
                                        if (nearest != null) {
                                            activePointerKeys[change.id] = nearest
                                            change.consume()
                                        }
                                    } else if (change.changedToUpIgnoreConsumed()) {
                                        val wasTracked = activePointerKeys.remove(change.id) != null
                                        if (wasTracked) {
                                            change.consume()
                                            val dist = spatialModel.classifyTouch(
                                                x = rootX,
                                                y = rootY,
                                                isSplit = true,
                                                uppercase = state.shiftOnce,
                                            )
                                            val primary = dist.firstOrNull()?.key
                                            if (primary != null) {
                                                tapHaptic()
                                                callbacks.onSpatialLetter(
                                                    primaryKey = primary,
                                                    distribution = dist,
                                                    padX = rootX,
                                                    padY = rootY,
                                                    isSplit = true,
                                                )
                                            }
                                        }
                                    } else if (change.pressed) {
                                        if (activePointerKeys.containsKey(change.id)) {
                                            val nearest = spatialModel.findNearestKey(rootX, rootY, isSplit = true)
                                            if (nearest != null) {
                                                activePointerKeys[change.id] = nearest
                                            }
                                        }
                                    } else {
                                        activePointerKeys.remove(change.id)
                                    }
                                }
                                if (event.changes.none { it.pressed }) {
                                    activePointerKeys.clear()
                                    break
                                }
                            }
                        }
                    },
            ) {
                val pressedSet = activePointerKeys.values.toSet()
                Column(
                    modifier = Modifier.fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(rowGap),
                ) {
                    val row1 = if (isLeftHalf) ALPHA_ROW_1.subList(0, 5) else ALPHA_ROW_1.subList(5, 10)
                    val row2 = if (isLeftHalf) {
                        ALPHA_ROW_2.subList(0, 5)
                    } else if (showSemicolonKey) {
                        ALPHA_ROW_2.subList(5, 9) + ";"
                    } else {
                        ALPHA_ROW_2.subList(5, 9)
                    }
                    val row3 = if (isLeftHalf) ALPHA_ROW_3.subList(0, 4) else ALPHA_ROW_3.subList(4, 7)

                    // Row 1
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(3.dp),
                    ) {
                        row1.forEach { raw ->
                            SpatialLetterKey(
                                rawKey = raw,
                                letter = if (state.shiftOnce) raw.uppercase() else raw,
                                hint = if (showHints) state.keyHints[raw] else null,
                                pressed = raw in pressedSet,
                                height = keyHeight,
                                palette = palette,
                                padRootPos = Offset.Zero,
                                spatialModel = spatialModel,
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }

                    // Row 2
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = if (!isLeftHalf && !showSemicolonKey) 10.dp else 0.dp),
                        horizontalArrangement = Arrangement.spacedBy(3.dp),
                    ) {
                        row2.forEach { raw ->
                            SpatialLetterKey(
                                rawKey = raw,
                                letter = if (state.shiftOnce) raw.uppercase() else raw,
                                hint = if (showHints) state.keyHints[raw] else null,
                                pressed = raw in pressedSet,
                                height = keyHeight,
                                palette = palette,
                                padRootPos = Offset.Zero,
                                spatialModel = spatialModel,
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }

                    // Row 3 (Left: Shift + z x c v | Right: b n m + Backspace)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(3.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        if (isLeftHalf) {
                            FuncKey(
                                label = if (state.shiftOnce) "⇧" else "↑",
                                bg = if (state.shiftOnce) palette.accentBg else palette.funcKeyBg,
                                fg = if (state.shiftOnce) palette.accentText else palette.keyText,
                                height = keyHeight,
                                modifier = Modifier
                                    .weight(1.25f)
                                    .onGloballyPositioned { edgeButtonBoundsRoot = it.boundsInRoot() },
                                onClick = {
                                    tapHaptic()
                                    callbacks.onShiftTap()
                                },
                            )
                        }

                        row3.forEach { raw ->
                            SpatialLetterKey(
                                rawKey = raw,
                                letter = if (state.shiftOnce) raw.uppercase() else raw,
                                hint = if (showHints) state.keyHints[raw] else null,
                                pressed = raw in pressedSet,
                                height = keyHeight,
                                palette = palette,
                                padRootPos = Offset.Zero,
                                spatialModel = spatialModel,
                                modifier = Modifier.weight(1f),
                            )
                        }

                        if (!isLeftHalf) {
                            RepeatingBackspaceKey(
                                height = keyHeight,
                                palette = palette,
                                modifier = Modifier
                                    .weight(1.45f)
                                    .onGloballyPositioned { edgeButtonBoundsRoot = it.boundsInRoot() },
                                onStep = { isRepeat ->
                                    tapHaptic()
                                    callbacks.onBackspace(isRepeat)
                                },
                            )
                        }
                    }
                }
            }
        } else {
            // Gboard-Exact Symbol Page 1 (?123) & Page 2 (=\<) Split Across Left & Right Halves
            val isPage2 = state.layer == KeyboardLayer.SYMBOLS_EXT
            val symRow1 = if (isPage2) GBOARD_SYMBOL_P2_ROW_1 else GBOARD_SYMBOL_P1_ROW_1
            val symRow2 = if (isPage2) GBOARD_SYMBOL_P2_ROW_2 else GBOARD_SYMBOL_P1_ROW_2
            val symRow3 = if (isPage2) GBOARD_SYMBOL_P2_ROW_3 else GBOARD_SYMBOL_P1_ROW_3

            val r1 = if (isLeftHalf) symRow1.subList(0, 5) else symRow1.subList(5, 10)
            val r2 = if (isLeftHalf) symRow2.subList(0, 5) else symRow2.subList(5, 10)
            val r3 = if (isLeftHalf) symRow3.subList(0, 4) else symRow3.subList(4, 7)

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(3.dp),
            ) {
                r1.forEach { sym ->
                    FuncKey(
                        label = sym,
                        bg = palette.keyBg,
                        fg = palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(1f),
                        onClick = {
                            tapHaptic()
                            callbacks.onSymbol(sym)
                        },
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(3.dp),
            ) {
                r2.forEach { sym ->
                    FuncKey(
                        label = sym,
                        bg = palette.keyBg,
                        fg = palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(1f),
                        onClick = {
                            tapHaptic()
                            callbacks.onSymbol(sym)
                        },
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(3.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (isLeftHalf) {
                    FuncKey(
                        label = if (isPage2) "?123" else "=\\<",
                        bg = palette.funcKeyBg,
                        fg = palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(1.25f),
                        onClick = {
                            tapHaptic()
                            callbacks.onToggleSymbolPage()
                        },
                    )
                }

                r3.forEach { sym ->
                    FuncKey(
                        label = sym,
                        bg = palette.keyBg,
                        fg = palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(1f),
                        onClick = {
                            tapHaptic()
                            callbacks.onSymbol(sym)
                        },
                    )
                }

                if (!isLeftHalf) {
                    RepeatingBackspaceKey(
                        height = keyHeight,
                        palette = palette,
                        modifier = Modifier.weight(1.45f),
                        onStep = { isRepeat ->
                            tapHaptic()
                            callbacks.onBackspace(isRepeat)
                        },
                    )
                }
            }
        }

        // Row 4: Left Half [?123] [,] [Space] | Right Half [Space] [。/.] [Enter]
        val spaceLabel = when {
            state.postTrackpadArmed -> "再按 · 蜂巢"
            state.ghostKey.isNotEmpty() -> state.ghostKey
            state.mode == ActivationMode.ACTIVE -> "忘筌"
            state.mode == ActivationMode.BYPASSED -> "🔒 EN"
            else -> "Space"
        }
        val enterLabel = when (state.enterAction) {
            EnterAction.SEND -> "发送"
            EnterAction.SEARCH -> "搜索"
            EnterAction.GO -> "前往"
            EnterAction.NEXT -> "下一项"
            EnterAction.DONE -> "完成"
            EnterAction.NEWLINE -> "换行"
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(3.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (isLeftHalf) {
                FuncKey(
                    label = if (state.layer == KeyboardLayer.ALPHA) "?123" else "ABC",
                    bg = palette.funcKeyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(1.3f),
                    onClick = {
                        tapHaptic()
                        callbacks.onToggleLayer()
                    },
                )
                FuncKey(
                    label = if (state.layer == KeyboardLayer.ALPHA && state.mode == ActivationMode.ACTIVE) "，" else ",",
                    bg = palette.keyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(0.95f),
                    onClick = {
                        tapHaptic()
                        callbacks.onSymbol(",")
                    },
                )
                SpaceCursorSliderKey(
                    label = spaceLabel,
                    height = keyHeight,
                    palette = palette,
                    modifier = Modifier.weight(2.75f),
                    postTrackpadArmed = state.postTrackpadArmed,
                    honeycombCells = honeycombCells,
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    onSteerPointerChanged = onSteerPointerChanged,
                    onTap = {
                        tapHaptic()
                        callbacks.onSpace()
                    },
                    onTrackpadActivateHaptic = {
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                        }
                    },
                    onCursorMove2D = { dx, dy ->
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        }
                        callbacks.onMoveCursor2D(dx, dy)
                    },
                    onTrackpadReleased = {
                        callbacks.onTrackpadReleased()
                    },
                    onOpenHoneycombFromTrackpad = {
                        tapHaptic()
                        callbacks.onOpenHoneycombFromCatcher(null, null)
                    },
                    onHoverHoneycombCandidate = { idx ->
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        }
                        callbacks.onPreviewCandidate(idx)
                    },
                    onSelectHoneycombCandidate = { idx ->
                        tapHaptic()
                        callbacks.onSelectCandidate(idx)
                    },
                    onCancelHoneycomb = {
                        callbacks.onCancelPreview()
                    },
                )
            } else {
                SpaceCursorSliderKey(
                    label = spaceLabel,
                    height = keyHeight,
                    palette = palette,
                    modifier = Modifier.weight(2.35f),
                    postTrackpadArmed = state.postTrackpadArmed,
                    honeycombCells = honeycombCells,
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    onSteerPointerChanged = onSteerPointerChanged,
                    onTap = {
                        tapHaptic()
                        callbacks.onSpace()
                    },
                    onTrackpadActivateHaptic = {
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                        }
                    },
                    onCursorMove2D = { dx, dy ->
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        }
                        callbacks.onMoveCursor2D(dx, dy)
                    },
                    onTrackpadReleased = {
                        callbacks.onTrackpadReleased()
                    },
                    onOpenHoneycombFromTrackpad = {
                        tapHaptic()
                        callbacks.onOpenHoneycombFromCatcher(null, null)
                    },
                    onHoverHoneycombCandidate = { idx ->
                        if (hapticEnabled) {
                            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        }
                        callbacks.onPreviewCandidate(idx)
                    },
                    onSelectHoneycombCandidate = { idx ->
                        tapHaptic()
                        callbacks.onSelectCandidate(idx)
                    },
                    onCancelHoneycomb = {
                        callbacks.onCancelPreview()
                    },
                )
                FuncKey(
                    label = if (state.layer == KeyboardLayer.ALPHA && state.mode == ActivationMode.ACTIVE) "。" else ".",
                    bg = palette.keyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(0.95f),
                    onClick = {
                        tapHaptic()
                        callbacks.onSymbol(".")
                    },
                )
                FuncKey(
                    label = enterLabel,
                    bg = palette.accentBg,
                    fg = palette.accentText,
                    height = keyHeight,
                    modifier = Modifier.weight(1.7f),
                    onClick = {
                        tapHaptic()
                        callbacks.onEnter()
                    },
                )
            }
        }
    }

    KeyboardTrackpadVisualAndCatcherOverlay(
        trackpadActive = trackpadActive,
        postTrackpadArmed = state.postTrackpadArmed,
        reselectActive = state.reselectActive,
        honeycombCells = honeycombCells,
        rootWidthPx = rootWidthPx,
        rootHeightPx = rootHeightPx,
        palette = palette,
        hapticEnabled = hapticEnabled,
        onSteerPointerChanged = onSteerPointerChanged,
        callbacks = callbacks,
        modifier = Modifier.matchParentSize(),
    )
    }
}

package com.voidinput.android

import android.content.res.Configuration
import android.graphics.Rect as AndroidRect
import android.view.HapticFeedbackConstants
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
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
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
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
    fun onBackspace()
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
    fun onOpenSettings()
    fun onKeyboardHeightChanged(heightPx: Int)
    fun onToggleFloatingKeyboard()
    fun onFloatingBoundsChanged(rect: AndroidRect)
    fun onFloatingLayoutChanged(isSplit: Boolean, layout: FloatingKeyboardLayout, commitToPrefs: Boolean)
    fun onFloatingManipulationChanged(active: Boolean)
}

private fun resolveIsSplitKeyboard(splitMode: SplitKeyboardMode, config: Configuration): Boolean =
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
    val activeFloatingLayout = if (isSplit) state.floatingSplitLayout else state.floatingCompactLayout

    var rootWidthPx by remember { mutableFloatStateOf(0f) }
    var rootHeightPx by remember { mutableFloatStateOf(0f) }
    var keyboardHeightPx by remember { mutableFloatStateOf(0f) }
    var floatingCardHeightPx by remember { mutableFloatStateOf(0f) }
    var floatingCardTopPx by remember { mutableFloatStateOf(0f) }

    val statusBarTopPx = with(density) { WindowInsets.statusBars.asPaddingValues().calculateTopPadding().toPx() }
    val navBarBottomPx = with(density) { WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding().toPx() }
    val hexRadiusPx = with(density) { 27.dp.toPx() }

    // Floating geometry in root px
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
        state.floatingKeyboard,
        floatingCardTopPx,
        rootWidthPx,
        rootHeightPx,
        keyboardHeightPx,
    ) {
        if (!state.reselectActive || state.reselectOptions.isEmpty() || rootWidthPx <= 0f || rootHeightPx <= 0f) {
            emptyList()
        } else {
            val overlayHeightPx = if (state.floatingKeyboard) {
                rootHeightPx.coerceAtLeast(hexRadiusPx * 4f)
            } else {
                (rootHeightPx - keyboardHeightPx).coerceAtLeast(hexRadiusPx * 4f)
            }
            val defaultAnchorX = rootWidthPx * 0.5f
            val defaultAnchorY = if (state.floatingKeyboard && floatingCardTopPx > hexRadiusPx * 3f) {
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

    val renderHoneycombOverlay: @Composable (Modifier) -> Unit = { overlayModifier ->
        if (state.reselectActive && honeycombCells.isNotEmpty()) {
            HoneycombRadialOverlay(
                cells = honeycombCells,
                hoveredCandidateIndex = state.hoveredCandidateIndex,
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
            if (state.floatingKeyboard && rootWidthPx > 0f) {
                // In Floating mode, place Honeycomb behind the floating card so every key on the
                // floating keyboard stays 100% directly tappable in 1 tap while Honeycomb floats around text!
                renderHoneycombOverlay(Modifier.fillMaxSize())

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
                                AndroidRect(
                                    b.left.roundToInt(),
                                    b.top.roundToInt(),
                                    b.right.roundToInt(),
                                    b.bottom.roundToInt(),
                                )
                            )
                        }
                ) {
                    Column(modifier = Modifier.fillMaxWidth()) {
                        VoidInputKeyboardView(
                            state = state,
                            spatialModel = spatialModel,
                            honeycombCells = honeycombCells,
                            hapticEnabled = hapticEnabled,
                            callbacks = callbacks,
                            isFloating = true,
                            floatingHeightScale = activeFloatingLayout.heightScale,
                            floatingWidthFraction = activeFloatingLayout.widthFraction,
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

                            // Quick Reset-Size + Dock buttons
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
                                            val def = if (isSplit) {
                                                FloatingKeyboardLayout.DEFAULT_SPLIT
                                            } else {
                                                FloatingKeyboardLayout.DEFAULT_COMPACT
                                            }
                                            callbacks.onFloatingLayoutChanged(isSplit, def, true)
                                        }
                                        .padding(horizontal = 6.dp, vertical = 2.dp),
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
                                            callbacks.onToggleFloatingKeyboard()
                                        }
                                        .padding(horizontal = 6.dp, vertical = 2.dp),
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
                        honeycombCells = honeycombCells,
                        hapticEnabled = hapticEnabled,
                        callbacks = callbacks,
                        isFloating = false,
                        floatingHeightScale = 1f,
                        floatingWidthFraction = 1f,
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
        }
    }
}

@Composable
fun VoidInputKeyboardView(
    state: KeyboardUiState,
    spatialModel: SpatialTouchModel,
    honeycombCells: List<HoneycombCell>,
    hapticEnabled: Boolean,
    callbacks: KeyboardCallbacks,
    isFloating: Boolean = false,
    floatingHeightScale: Float = 1f,
    floatingWidthFraction: Float = 1f,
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

    fun tickHaptic() {
        if (hapticEnabled) {
            view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        }
    }

    // Track active multi-touch pointers inside the unified alpha spatial canvas
    val activePointerKeys = remember { mutableStateMapOf<PointerId, String>() }
    var alphaPadRootPos by remember { mutableStateOf(Offset.Zero) }
    var shiftBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    var backspaceBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }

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
                    .only(WindowInsetsSides.Bottom + WindowInsetsSides.Horizontal)
            )
            .padding(horizontal = 4.dp, vertical = 4.dp)
    }

    Surface(
        color = palette.bg,
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = columnModifier,
            verticalArrangement = Arrangement.spacedBy(if (isFloating && floatingHeightScale < 0.82f) 3.dp else 5.dp),
        ) {
            // Compact whisper strip with press-and-hold character pills to bloom the Honeycomb!
            WhisperStripWithHoneycombTrigger(
                state = state,
                palette = palette,
                honeycombCells = honeycombCells,
                onTapHaptic = ::tapHaptic,
                onTickHaptic = ::tickHaptic,
                callbacks = callbacks,
            )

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
                                onStep = {
                                    tapHaptic()
                                    callbacks.onBackspace()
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
                        onStep = {
                            tapHaptic()
                            callbacks.onBackspace()
                        },
                    )
                }
            }

            // Bottom row: ?123/ABC · 忘/EN · ,/< · Space (cursor swipe!) · ./> · Enter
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
                    modifier = Modifier.weight(1.25f),
                    onClick = {
                        tapHaptic()
                        callbacks.onToggleLayer()
                    },
                )

                FuncKey(
                    label = when (state.mode) {
                        ActivationMode.ACTIVE -> "忘"
                        ActivationMode.INACTIVE -> "EN"
                        ActivationMode.BYPASSED -> "🔒"
                    },
                    bg = if (state.mode == ActivationMode.ACTIVE) palette.accentBg.copy(alpha = 0.2f) else palette.funcKeyBg,
                    fg = if (state.mode == ActivationMode.ACTIVE) palette.accentBg else palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(1.1f),
                    onClick = {
                        tapHaptic()
                        callbacks.onToggleMode()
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
                    modifier = Modifier.weight(0.9f),
                    onClick = {
                        tapHaptic()
                        callbacks.onSymbol(if (isExtSymbols) "<" else ",")
                    },
                )

                SpaceCursorSliderKey(
                    label = if (state.mode == ActivationMode.ACTIVE) "忘筌 · 滑动移光标" else "Space",
                    height = keyHeight,
                    palette = palette,
                    modifier = Modifier.weight(if (isSplit) 4.0f else 3.4f),
                    onTap = {
                        tapHaptic()
                        callbacks.onSpace()
                    },
                    onCursorDelta = { delta ->
                        tapHaptic()
                        callbacks.onMoveCursor(delta)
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
                    modifier = Modifier.weight(0.9f),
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

            Spacer(modifier = Modifier.height(2.dp))
        }
    }
}

/**
 * Ultra-minimal whisper bar:
 * - Idle / Happy Path: just `忘 · 小鹤` badge + optional odd `ghostKey` + `⚙`.
 * - Active clause: shows compact interactive character pills — **press & hold any character**
 *   to bloom the radial Honeycomb right above it and drag-release to pick, OR **quick-tap**
 *   to keep the Honeycomb open for tap-to-select!
 */
@Composable
private fun WhisperStripWithHoneycombTrigger(
    state: KeyboardUiState,
    palette: KeyboardPalette,
    honeycombCells: List<HoneycombCell>,
    onTapHaptic: () -> Unit,
    onTickHaptic: () -> Unit,
    callbacks: KeyboardCallbacks,
) {
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val liftAnchorOffsetPx = with(density) { 86.dp.toPx() }
    val currentCells by rememberUpdatedState(honeycombCells)
    val currentCallbacks by rememberUpdatedState(callbacks)
    val currentReselectActive by rememberUpdatedState(state.reselectActive)
    val currentOnTapHaptic by rememberUpdatedState(onTapHaptic)
    val currentOnTickHaptic by rememberUpdatedState(onTickHaptic)

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(38.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(palette.barBg)
            .padding(horizontal = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        if (state.hasActiveClause && state.composingText.isNotEmpty() && state.mode == ActivationMode.ACTIVE) {
            // Show tail characters as tactile Honeycomb triggers (press-hold-drag OR tap!)
            // Freeze visibleChars while Honeycomb is open so LazyRow never unmounts the active dragged pill
            // if live preview temporarily changes composingText length.
            val fullText = state.composingText
            val startIdx = (fullText.length - 12).coerceAtLeast(0)
            val liveVisibleChars = remember(fullText, startIdx) {
                (startIdx until fullText.length).map { i -> Pair(i + 1, fullText[i].toString()) }
            }
            val frozenCharsHolder = remember { object { var list: List<Pair<Int, String>> = emptyList() } }
            val visibleChars = if (state.reselectActive && frozenCharsHolder.list.isNotEmpty()) {
                frozenCharsHolder.list
            } else {
                liveVisibleChars.also { frozenCharsHolder.list = it }
            }

            LazyRow(
                modifier = Modifier.weight(1f),
                horizontalArrangement = Arrangement.spacedBy(3.dp),
                contentPadding = PaddingValues(end = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                itemsIndexed(visibleChars, key = { _, pair -> pair.first }) { _, (endOffset, ch) ->
                    if (ch.isBlank()) {
                        Spacer(modifier = Modifier.width(6.dp))
                    } else {
                        var chipRootCenter by remember { mutableStateOf(Offset.Zero) }
                        Box(
                            modifier = Modifier
                                .onGloballyPositioned { coords ->
                                    val b = coords.boundsInRoot()
                                    chipRootCenter = Offset(b.center.x, b.center.y)
                                }
                                .clip(RoundedCornerShape(6.dp))
                                .background(palette.chipBg)
                                .pointerInput(endOffset) {
                                    awaitEachGesture {
                                        val down = awaitPointerEvent().changes.firstOrNull { it.changedToDownIgnoreConsumed() }
                                            ?: return@awaitEachGesture
                                        down.consume()

                                        var openedViaHold = false
                                        var hasDragged = false
                                        var lastHover: Int? = null
                                        val holdJob = scope.launch {
                                            delay(150)
                                            openedViaHold = true
                                            currentOnTapHaptic()
                                            currentCallbacks.onOpenReselect(
                                                caretOffset = endOffset,
                                                anchorX = chipRootCenter.x,
                                                anchorY = (chipRootCenter.y - liftAnchorOffsetPx).coerceAtLeast(120f),
                                            )
                                        }

                                        try {
                                            while (true) {
                                                val ev = awaitPointerEvent()
                                                val chg = ev.changes.firstOrNull { it.id == down.id } ?: break
                                                val rootPos = Offset(
                                                    chipRootCenter.x - size.width / 2f + chg.position.x,
                                                    chipRootCenter.y - size.height / 2f + chg.position.y,
                                                )

                                                if (chg.changedToUpIgnoreConsumed()) {
                                                    holdJob.cancel()
                                                    chg.consume()
                                                    if (openedViaHold) {
                                                        if (!hasDragged && lastHover == null) {
                                                            // Held & released without moving -> keep Honeycomb open for tap-to-select!
                                                            currentCallbacks.onPreviewCandidate(null)
                                                        } else {
                                                            val hitAtUp = HoneycombLayoutEngine.hitTest(
                                                                rootPos.x,
                                                                rootPos.y,
                                                                currentCells,
                                                            )
                                                            val releaseCandidate = when {
                                                                hitAtUp?.isCenter == true -> null
                                                                hitAtUp != null -> hitAtUp.candidateIndex
                                                                else -> lastHover
                                                            }
                                                            if (releaseCandidate != null) {
                                                                currentOnTapHaptic()
                                                                currentCallbacks.onSelectCandidate(releaseCandidate)
                                                            } else if (hitAtUp?.isCenter == true) {
                                                                currentCallbacks.onCancelPreview()
                                                            } else {
                                                                currentCallbacks.onPreviewCandidate(null)
                                                            }
                                                        }
                                                    } else {
                                                        // Quick tap -> open Honeycomb in Tap-to-Select mode (uses on-screen cursor if available!)
                                                        currentOnTapHaptic()
                                                        currentCallbacks.onOpenReselect(
                                                            caretOffset = endOffset,
                                                            anchorX = null,
                                                            anchorY = null,
                                                        )
                                                    }
                                                    break
                                                }

                                                if (!chg.pressed) {
                                                    holdJob.cancel()
                                                    if (openedViaHold) {
                                                        currentCallbacks.onCancelPreview()
                                                    }
                                                    break
                                                }

                                                // If finger drags upward/outward > 18px, trigger hold-drag Honeycomb immediately!
                                                val dragDist = (chg.position - down.position).getDistance()
                                                if (dragDist > 18f) {
                                                    hasDragged = true
                                                }
                                                if (!openedViaHold && dragDist > 18f) {
                                                    holdJob.cancel()
                                                    openedViaHold = true
                                                    currentOnTapHaptic()
                                                    currentCallbacks.onOpenReselect(
                                                        caretOffset = endOffset,
                                                        anchorX = chipRootCenter.x,
                                                        anchorY = (chipRootCenter.y - liftAnchorOffsetPx).coerceAtLeast(120f),
                                                    )
                                                }

                                                if (openedViaHold && hasDragged && currentReselectActive && currentCells.isNotEmpty()) {
                                                    val hit = HoneycombLayoutEngine.hitTest(
                                                        rootPos.x,
                                                        rootPos.y,
                                                        currentCells,
                                                    )
                                                    val nextHover = hit?.takeUnless { it.isCenter }?.candidateIndex
                                                    if (nextHover != lastHover) {
                                                        lastHover = nextHover
                                                        currentOnTickHaptic()
                                                        currentCallbacks.onPreviewCandidate(nextHover)
                                                    }
                                                }
                                                chg.consume()
                                            }
                                        } finally {
                                            holdJob.cancel()
                                        }
                                    }
                                }
                                .padding(horizontal = 7.dp, vertical = 3.dp),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                text = ch,
                                color = palette.keyText,
                                fontSize = 15.sp,
                                fontWeight = FontWeight.Medium,
                            )
                        }
                    }
                }
            }

            if (state.ghostKey.isNotEmpty()) {
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .background(palette.accentBg.copy(alpha = 0.16f))
                        .padding(horizontal = 6.dp, vertical = 1.dp),
                ) {
                    Text(
                        text = state.ghostKey,
                        color = palette.accentBg,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold,
                    )
                }
            }

            Spacer(modifier = Modifier.width(6.dp))

            Text(
                text = if (state.reselectActive) "✕" else "蜂巢",
                color = if (state.hasUncertain || state.reselectActive) palette.accentBg else palette.hintText,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                modifier = Modifier
                    .clip(RoundedCornerShape(6.dp))
                    .background(palette.chipBg)
                    .clickable {
                        onTapHaptic()
                        if (state.reselectActive) {
                            callbacks.onCancelPreview()
                        } else {
                            callbacks.onOpenReselect(caretOffset = null, anchorX = null, anchorY = null)
                        }
                    }
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
        } else {
            // Minimal whisper status (zero candidate clutter on Happy Path!)
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                val badge = when (state.mode) {
                    ActivationMode.ACTIVE -> if (state.engineReady) "忘 · ${state.schemeShortName}" else "忘 · 加载中"
                    ActivationMode.INACTIVE -> "EN 直出"
                    ActivationMode.BYPASSED -> "🔒 EN 安全旁路"
                }
                Text(
                    text = badge,
                    color = if (state.mode == ActivationMode.ACTIVE) palette.accentBg else palette.hintText,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                )

                if (state.ghostKey.isNotEmpty()) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(4.dp))
                            .background(palette.accentBg.copy(alpha = 0.16f))
                            .padding(horizontal = 6.dp, vertical = 1.dp),
                    ) {
                        Text(
                            text = state.ghostKey,
                            color = palette.accentBg,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }

                if (state.openjevConnected) {
                    Text(
                        text = "AI",
                        color = Color(0xFF2EA043),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Text(
                    text = if (state.floatingKeyboard) "⤓ 停靠" else "⤢ 浮动",
                    color = if (state.floatingKeyboard) palette.accentBg else palette.hintText,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(palette.chipBg)
                        .clickable {
                            onTapHaptic()
                            callbacks.onToggleFloatingKeyboard()
                        }
                        .padding(horizontal = 7.dp, vertical = 3.dp),
                )

                Text(
                    text = "⚙",
                    color = palette.hintText,
                    fontSize = 15.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .clickable {
                            onTapHaptic()
                            callbacks.onOpenSettings()
                        }
                        .padding(horizontal = 6.dp, vertical = 2.dp),
                )
            }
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
    onStep: () -> Unit,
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
                        onStep()
                        val repeatJob = scope.launch {
                            delay(380)
                            while (true) {
                                onStep()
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

@Composable
private fun SpaceCursorSliderKey(
    label: String,
    height: Dp,
    palette: KeyboardPalette,
    modifier: Modifier = Modifier,
    onTap: () -> Unit,
    onCursorDelta: (Int) -> Unit,
) {
    var accumPx by remember { mutableFloatStateOf(0f) }
    val stepThresholdPx = 28f

    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(palette.keyBg)
            .pointerInput(Unit) {
                detectTapGestures(onTap = { onTap() })
            }
            .pointerInput(Unit) {
                detectHorizontalDragGestures(
                    onDragStart = { accumPx = 0f },
                    onDragEnd = { accumPx = 0f },
                    onDragCancel = { accumPx = 0f },
                    onHorizontalDrag = { _, dragAmount ->
                        accumPx += dragAmount
                        while (accumPx >= stepThresholdPx) {
                            accumPx -= stepThresholdPx
                            onCursorDelta(1)
                        }
                        while (accumPx <= -stepThresholdPx) {
                            accumPx += stepThresholdPx
                            onCursorDelta(-1)
                        }
                    },
                )
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = label,
            color = palette.hintText,
            fontSize = 12.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

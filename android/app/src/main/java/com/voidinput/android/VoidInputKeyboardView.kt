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
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.displayCutout
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.PointerId
import androidx.compose.ui.input.pointer.changedToDownIgnoreConsumed
import androidx.compose.ui.input.pointer.changedToUpIgnoreConsumed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInParent
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.hypot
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
    fun onSwipeWord(
        points: List<SwipePoint>,
        isSplit: Boolean,
        uppercase: Boolean,
    )
    fun onSymbol(ch: String, touchDist: List<TouchKeyProb>? = null)
    fun onSpace(touchDist: List<TouchKeyProb>? = null)
    fun onBackspace(isRepeat: Boolean = false)
    fun onEnter()
    fun onShiftTap()
    fun onShiftHoldStart() {
        onShiftTap()
    }
    fun onShiftHoldEnd(committedByGlide: Boolean, slidOutside: Boolean) {}
    fun onToggleMode()
    fun onToggleLayer()
    fun onSymbolLayerHoldStart() {
        onToggleLayer()
    }
    fun onSymbolLayerHoldEnd(
        committedByGlide: Boolean,
        slidOutside: Boolean,
        stayedOnPageToggle: Boolean = false,
    ) {}
    fun onToggleSymbolPage()
    fun onSymbolPageHoldStart() {
        onToggleSymbolPage()
    }
    fun onSymbolPageHoldEnd(committedByGlide: Boolean, slidOutside: Boolean) {}
    fun onPaste() {}
    fun onLaunchVoiceInput() {}
    fun onVoiceGestureStart() {}
    fun onVoiceCancelHoverChanged(hovered: Boolean) {}
    fun onVoiceGestureRelease(heldDurationMs: Long, inCancelZone: Boolean) {}
    fun onVoiceFinishAndSave() {}
    fun onVoiceCancel() {}
    fun onCopySelection() {}
    fun onCutSelection() {}
    fun onDeleteSelection() {}
    fun onCancelSelection() {}
    fun onWrapSelection(left: String, right: String) {}
    fun onAdjustSelectionEdge(isLeftEdge: Boolean, dxChars: Int, dyLines: Int) {}
    fun onForceReinterpretSelection(mode: String) {}
    fun onOpenReselect(caretOffset: Int? = null, anchorX: Float? = null, anchorY: Float? = null)
    fun onPreviewCandidate(index: Int?)
    fun onConfirmPreview()
    fun onCancelPreview()
    fun onSelectCandidate(index: Int)
    fun onSelectFallbackCandidate(index: Int) {}
    fun onCloseReselect()
    fun onDeleteReselectTarget() {}
    fun onMoveCursor(delta: Int)
    fun onMoveCursor2D(dx: Int, dy: Int)
    fun onOpenSettings()
    fun onKeyboardHeightChanged(heightPx: Int)
    fun onToggleFloatingKeyboard(isSplit: Boolean)
    fun onToggleFloatingSplitStyle(postureIsSplit: Boolean) {}
    fun onFloatingBoundsChanged(rects: List<AndroidRect>)
    fun onFloatingLayoutChanged(isSplit: Boolean, layout: FloatingKeyboardLayout, commitToPrefs: Boolean)
    fun onDockedSplitLayoutChanged(layout: DockedSplitLayout, commitToPrefs: Boolean) {}
    fun onFloatingManipulationChanged(active: Boolean)
    fun onTrackpadStateChanged(
        active: Boolean,
        releaseRootX: Float? = null,
        releaseRootY: Float? = null,
        mode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    )
    fun onTrackpadForceSelectionChanged(
        pressed: Boolean,
        hoverTarget: TrackpadHoverTarget? = null,
        edgeScrollOwnedOffset: Boolean = false,
    ) {}
    fun onTrackpadClearLockedForceSelection() {}
    fun onTrackpadHoverTargetChanged(
        targetOffset: Int,
        hasAbsoluteOffsets: Boolean,
        mode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    ) {}
    fun onTrackpadRangePointerMoved(
        ptrWindowX: Float,
        ptrWindowY: Float,
        fallbackTargetOffset: Int,
        hasAbsoluteOffsets: Boolean,
        mode: TrackpadInteractionMode,
    ) {}
    fun onTrackpadEdgeScrollStep(
        dxChars: Int,
        dyLines: Int,
        mode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    ) {}
    fun onTrackpadRelativeSelectStep(
        dx: Int,
        dy: Int,
        mode: TrackpadInteractionMode = TrackpadInteractionMode.SELECT,
    ) {}
    fun onTrackpadCommitPointer(
        targetWindowX: Float,
        targetWindowY: Float,
        startWindowX: Float,
        startWindowY: Float,
        hoverTarget: TrackpadHoverTarget? = null,
        mode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
        releaseRootX: Float? = null,
        releaseRootY: Float? = null,
        edgeScrollOwnedOffset: Boolean = false,
    )
    fun onOpenHoneycombFromCatcher(
        tapX: Float? = null,
        tapY: Float? = null,
        caretAnchorX: Float? = null,
        caretAnchorY: Float? = null,
        preferLeftChar: Boolean = false,
    )
}

private class LiveCoordsRef {
    var coords: LayoutCoordinates? = null

    fun localToRootOrNull(local: Offset): Offset? =
        coords?.takeIf { it.isAttached }?.localToRoot(local)
}

internal fun resolveIsSplitKeyboard(splitMode: SplitKeyboardMode, config: Configuration): Boolean =
    when (splitMode) {
        SplitKeyboardMode.ALWAYS -> true
        SplitKeyboardMode.OFF -> false
        SplitKeyboardMode.AUTO ->
            config.screenWidthDp >= 600 ||
                config.orientation == Configuration.ORIENTATION_LANDSCAPE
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
    val palette = rememberKeyboardPalette(state.themeConfig, state.systemDarkTheme)

    val postureIsSplit = resolveIsSplitKeyboard(state.splitMode, config)
    val isFloatingActive = if (postureIsSplit) state.splitFloatingKeyboard else state.floatingKeyboard
    val isSplitFloating = isFloatingActive && if (postureIsSplit) {
        !state.splitFloatingAsSingle
    } else {
        state.compactFloatingAsSplit
    }
    val isCompactFloating = isFloatingActive && !isSplitFloating
    val activeFloatingLayout = if (isSplitFloating) state.floatingSplitLayout else state.floatingCompactLayout

    var rootWidthPx by remember { mutableFloatStateOf(0f) }
    var rootHeightPx by remember { mutableFloatStateOf(0f) }
    var keyboardHeightPx by remember { mutableFloatStateOf(0f) }
    var floatingCardHeightPx by remember { mutableFloatStateOf(0f) }
    var floatingCardTopPx by remember { mutableFloatStateOf(0f) }

    val statusBarTopPx = with(density) { WindowInsets.statusBars.asPaddingValues().calculateTopPadding().toPx() }
    val navBarBottomPx = with(density) { WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding().toPx() }
    val hexRadiusPx = with(density) { 27.dp.toPx() }

    // Compact / standalone floating geometry in root px (allows compact narrow width on both phone & unfolded Fold)
    val minCardW = with(density) { 196.dp.toPx() }.coerceAtMost(rootWidthPx * 0.85f)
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

    var honeycombPillTargets by remember { mutableStateOf<List<HoneycombPillTarget>>(emptyList()) }
    var honeycombPage by remember { mutableIntStateOf(0) }
    LaunchedEffect(state.reselectActive, state.reselectCenterText, state.reselectOptions.size) {
        if (!state.reselectActive) {
            honeycombPage = 0
            honeycombPillTargets = emptyList()
        } else {
            honeycombPage = 0
            if (state.wholeSpanEnIndex == null || state.wholeSpanEnText.isNullOrBlank()) {
                honeycombPillTargets = emptyList()
            }
        }
    }

    val honeycombCells = remember(
        state.reselectActive,
        state.reselectCenterText,
        state.reselectOptions,
        state.wholeSpanEnIndex,
        state.wholeSpanEnText,
        state.wholeSpanAltEnIndex,
        state.wholeSpanAltEnText,
        state.honeycombAnchorX,
        state.honeycombAnchorY,
        isFloatingActive,
        floatingCardTopPx,
        rootWidthPx,
        rootHeightPx,
        keyboardHeightPx,
        honeycombPage,
    ) {
        if (!state.reselectActive || state.reselectOptions.isEmpty() || rootWidthPx <= 0f || rootHeightPx <= 0f) {
            emptyList()
        } else {
            val overlayHeightPx = if (isFloatingActive) {
                if (floatingCardTopPx > hexRadiusPx * 4.5f) {
                    floatingCardTopPx
                } else {
                    rootHeightPx.coerceAtLeast(hexRadiusPx * 4f)
                }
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

            val hasWholeSpanPill = state.wholeSpanEnIndex != null && !state.wholeSpanEnText.isNullOrBlank()
            val isCjkCenter = state.reselectCenterText.any { it in '\u4e00'..'\u9fff' }
            val pillIndices = buildSet {
                if (hasWholeSpanPill) {
                    state.wholeSpanEnIndex?.let { add(it) }
                    if (state.wholeSpanAltEnIndex != null &&
                        !state.wholeSpanAltEnText.isNullOrBlank() &&
                        state.wholeSpanAltEnText != state.wholeSpanEnText
                    ) {
                        add(state.wholeSpanAltEnIndex)
                    }
                }
            }

            HoneycombLayoutEngine.buildCells(
                centerText = state.reselectCenterText,
                candidates = state.reselectOptions,
                anchorX = anchorX,
                anchorY = anchorY,
                viewportWidth = rootWidthPx,
                viewportHeight = overlayHeightPx,
                baseRadiusPx = hexRadiusPx,
                page = honeycombPage,
                excludeCandidateIndices = pillIndices,
                excludeEnglishHexCells = hasWholeSpanPill && isCjkCenter,
            )
        }
    }

    fun hoverTickHaptic() {
        // Trackpad & Honeycomb hover ticks stay active even in Sleep/DND Mode
        if (state.trackpadHapticEnabled) {
            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
        }
    }

    fun handleHoneycombCandidateSelect(idx: Int) {
        when (idx) {
            HoneycombLayoutEngine.PAGE_NEXT_INDEX -> {
                hoverTickHaptic()
                callbacks.onPreviewCandidate(null)
                honeycombPage += 1
            }
            HoneycombLayoutEngine.PAGE_PREV_INDEX -> {
                hoverTickHaptic()
                callbacks.onPreviewCandidate(null)
                honeycombPage = (honeycombPage - 1).coerceAtLeast(0)
            }
            else -> {
                if (hapticEnabled) {
                    VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                }
                callbacks.onSelectCandidate(idx)
            }
        }
    }

    fun handleHoneycombCandidateHover(idx: Int?) {
        if (idx == HoneycombLayoutEngine.PAGE_NEXT_INDEX || idx == HoneycombLayoutEngine.PAGE_PREV_INDEX) {
            // Do not send negative nav sentinels to engine previewCandidate
            callbacks.onPreviewCandidate(null)
        } else {
            callbacks.onPreviewCandidate(idx)
        }
    }

    var forceReleaseAnchorThumbPos by remember { mutableStateOf<Offset?>(null) }

    var steerPointerPos by remember { mutableStateOf<Offset?>(null) }
    var glideKeyPreview by remember { mutableStateOf<GlideKeyPreview?>(null) }
    var trackpadActiveLocal by remember { mutableStateOf(false) }
    var trackpadModeLocal by remember { mutableStateOf(TrackpadInteractionMode.CURSOR) }
    var trackpadThumbPos by remember { mutableStateOf<Offset?>(null) }
    var trackpadPointerPos by remember { mutableStateOf<Offset?>(null) }
    var trackpadStartPos by remember { mutableStateOf<Offset?>(null) }
    var trackpadHasMoved by remember { mutableStateOf(false) }
    var trackpadAnchoredToRealCursor by remember { mutableStateOf(false) }
    var trackpadPreAnchorDelta by remember { mutableStateOf(Offset.Zero) }
    var trackpadScreenOvershoot by remember { mutableStateOf(Offset.Zero) }
    var trackpadEdgeScrollActive by remember { mutableStateOf(false) }
    var trackpadHoverTarget by remember { mutableStateOf<TrackpadHoverTarget?>(null) }
    val liftStabilizer = remember { TrackpadLiftStabilizer() }
    val edgeAutoScroller = remember { TrackpadEdgeAutoScroller() }
    val isTrackpadActive = trackpadActiveLocal || state.trackpadActive
    val activeTrackpadMode = if (trackpadActiveLocal) trackpadModeLocal else state.trackpadMode

    val resolveTrackpadBounds: () -> androidx.compose.ui.geometry.Rect = {
        val marginX = with(density) { 10.dp.toPx() }
        val minX = marginX
        val maxX = (rootWidthPx - marginX).coerceAtLeast(minX)
        val inputAreaMaxY = when {
            !isFloatingActive && keyboardHeightPx > 0f ->
                (rootHeightPx - keyboardHeightPx - with(density) { 6.dp.toPx() })
                    .coerceAtLeast(with(density) { 28.dp.toPx() })
            isFloatingActive && floatingCardTopPx > with(density) { 48.dp.toPx() } ->
                floatingCardTopPx - with(density) { 6.dp.toPx() }
            else -> rootHeightPx - with(density) { 28.dp.toPx() }
        }
        val minY = (statusBarTopPx + with(density) { 10.dp.toPx() }).coerceAtMost(inputAreaMaxY)
        androidx.compose.ui.geometry.Rect(minX, minY, maxX, inputAreaMaxY)
    }

    fun updateTrackpadHover(pos: Offset, emitHaptic: Boolean, mode: TrackpadInteractionMode = trackpadModeLocal) {
        val boundaryOnly = mode != TrackpadInteractionMode.CURSOR
        val next = TrackpadHoverResolver.resolve(
            ptrX = pos.x,
            ptrY = pos.y,
            layout = state.trackpadTextLayout,
            density = density.density,
            previous = trackpadHoverTarget,
            boundaryOnly = boundaryOnly,
        )
        val prev = trackpadHoverTarget
        val targetChanged = prev != null && (
            prev.mode != next.mode ||
                prev.targetOffset != next.targetOffset ||
                prev.charBox?.offset != next.charBox?.offset ||
                prev.wordBox?.startOffset != next.wordBox?.startOffset
            )
        trackpadHoverTarget = next
        if (emitHaptic && targetChanged && !trackpadEdgeScrollActive) {
            hoverTickHaptic()
        }
        val layout = state.trackpadTextLayout
        val allowSentenceEnd = mode != TrackpadInteractionMode.CURSOR
        if (trackpadHasMoved && !trackpadEdgeScrollActive && mode != TrackpadInteractionMode.CURSOR) {
            val snappedX = if (next.mode == TrackpadHoverMode.BETWEEN_CHARS) next.beamX else pos.x
            val snappedY = if (next.mode == TrackpadHoverMode.BETWEEN_CHARS) {
                (next.beamTop + next.beamBottom) * 0.5f
            } else {
                pos.y
            }
            callbacks.onTrackpadRangePointerMoved(
                ptrWindowX = snappedX,
                ptrWindowY = snappedY,
                fallbackTargetOffset = next.targetOffset,
                hasAbsoluteOffsets = layout?.hasAbsoluteOffsets == true,
                mode = mode,
            )
            return
        }
        if (trackpadHasMoved &&
            !trackpadEdgeScrollActive &&
            layout != null &&
            layout.hasAbsoluteOffsets &&
            next.mode != TrackpadHoverMode.FREE_RETICLE &&
            (allowSentenceEnd || !next.isAtSentenceEnd) &&
            (prev == null || prev.targetOffset != next.targetOffset || prev.mode != next.mode)
        ) {
            callbacks.onTrackpadHoverTargetChanged(next.targetOffset, true, mode)
        }
    }

    // Distance-proportional 60fps text-box edge auto-scroller:
    // Whenever text overflows the editor viewport and the virtual cursor moves to/past the edge,
    // scrolls the text at a speed determined by how far the cursor left the text box!
    LaunchedEffect(trackpadActiveLocal, trackpadModeLocal) {
        if (!trackpadActiveLocal) {
            edgeAutoScroller.reset()
            trackpadEdgeScrollActive = false
            return@LaunchedEffect
        }
        var lastTickMs = SystemClock.uptimeMillis()
        var lastScrollHapticMs = 0L
        while (trackpadActiveLocal) {
            delay(16)
            val nowMs = SystemClock.uptimeMillis()
            val dtSec = ((nowMs - lastTickMs).coerceIn(8L, 64L)) / 1000f
            lastTickMs = nowMs
            val ptr = trackpadPointerPos ?: continue
            val layout = state.trackpadTextLayout ?: continue
            if (!trackpadHasMoved) continue
            val b = resolveTrackpadBounds()
            val screenBounds = LineBoundsF(b.left, b.top, b.right, b.bottom)
            val wasScrolling = trackpadEdgeScrollActive
            val (stepX, stepY) = edgeAutoScroller.step(
                ptrX = ptr.x,
                ptrY = ptr.y,
                screenOvershootX = trackpadScreenOvershoot.x,
                screenOvershootY = trackpadScreenOvershoot.y,
                screenBounds = screenBounds,
                layout = layout,
                dtSec = dtSec,
                density = density.density,
            )
            trackpadEdgeScrollActive = edgeAutoScroller.isEdgeScrolling
            if (wasScrolling && !trackpadEdgeScrollActive) {
                // Pointer re-entered the text box -> seamlessly resume exact character aiming!
                updateTrackpadHover(ptr, emitHaptic = false, mode = trackpadModeLocal)
            }
            if (stepX != 0 || stepY != 0) {
                callbacks.onTrackpadEdgeScrollStep(stepX, stepY, trackpadModeLocal)
                if (nowMs - lastScrollHapticMs >= 55L) {
                    lastScrollHapticMs = nowMs
                    hoverTickHaptic()
                }
            }
        }
    }

    // If fresh CursorAnchorInfo or TrackpadTextLayout arrives right after trackpad activation,
    // snap the pointer to the real caret (preserving any thumb delta already dragged before
    // CursorAnchorInfo arrived so the pointer NEVER gets stuck starting at the bottom of the screen!)
    LaunchedEffect(
        state.trackpadCursorX,
        state.trackpadCursorY,
        state.liveCursorX,
        state.liveCursorY,
        state.trackpadTextLayout,
        trackpadActiveLocal,
    ) {
        if (trackpadActiveLocal && rootWidthPx > 0f && rootHeightPx > 0f) {
            val b = resolveTrackpadBounds()
            val cx = state.trackpadCursorX ?: state.liveCursorX
            val cy = state.trackpadCursorY ?: state.liveCursorY
            if (cx != null && cy != null) {
                if (!trackpadHasMoved) {
                    val snapped = Offset(cx.coerceIn(b.left, b.right), cy.coerceIn(b.top, b.bottom))
                    trackpadPointerPos = snapped
                    trackpadStartPos = snapped
                    trackpadAnchoredToRealCursor = true
                    trackpadPreAnchorDelta = Offset.Zero
                    liftStabilizer.reset()
                    liftStabilizer.record(SystemClock.uptimeMillis(), snapped.x, snapped.y)
                } else if (!trackpadAnchoredToRealCursor) {
                    val startSnapped = Offset(cx.coerceIn(b.left, b.right), cy.coerceIn(b.top, b.bottom))
                    val reAnchored = Offset(
                        (startSnapped.x + trackpadPreAnchorDelta.x).coerceIn(b.left, b.right),
                        (startSnapped.y + trackpadPreAnchorDelta.y).coerceIn(b.top, b.bottom),
                    )
                    trackpadStartPos = startSnapped
                    trackpadPointerPos = reAnchored
                    trackpadAnchoredToRealCursor = true
                    trackpadPreAnchorDelta = Offset.Zero
                    liftStabilizer.reset()
                    liftStabilizer.record(SystemClock.uptimeMillis(), reAnchored.x, reAnchored.y)
                }
            }
            val cur = trackpadPointerPos
            if (cur != null) {
                updateTrackpadHover(cur, emitHaptic = false, mode = trackpadModeLocal)
            }
        }
    }

    val onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit = { active, thumbPos, deltaPx, mode ->
        val wasActive = trackpadActiveLocal
        trackpadActiveLocal = active
        trackpadThumbPos = if (active) thumbPos else null
        val b = resolveTrackpadBounds()
        val nowMs = SystemClock.uptimeMillis()
        if (active && !wasActive) {
            forceReleaseAnchorThumbPos = null
            trackpadModeLocal = mode
            trackpadScreenOvershoot = Offset.Zero
            trackpadEdgeScrollActive = false
            edgeAutoScroller.reset()
            val realX = if (mode.isSelectionEdgeAdjust) null else (state.trackpadCursorX ?: state.liveCursorX)
            val realY = if (mode.isSelectionEdgeAdjust) null else (state.trackpadCursorY ?: state.liveCursorY)
            val hasRealAnchor = realX != null && realY != null
            val initX = (realX ?: (rootWidthPx * 0.5f)).coerceIn(b.left, b.right)
            val initY = (realY ?: (b.bottom - with(density) { 24.dp.toPx() })).coerceIn(b.top, b.bottom)
            val initPos = Offset(initX, initY)
            trackpadPointerPos = initPos
            trackpadStartPos = initPos
            trackpadHasMoved = false
            trackpadAnchoredToRealCursor = hasRealAnchor
            trackpadPreAnchorDelta = Offset.Zero
            liftStabilizer.reset()
            liftStabilizer.record(nowMs, initPos.x, initPos.y)
            updateTrackpadHover(initPos, emitHaptic = false, mode = mode)
            callbacks.onTrackpadStateChanged(
                active = true,
                releaseRootX = null,
                releaseRootY = null,
                mode = mode,
            )
        } else if (active && deltaPx != Offset.Zero) {
            trackpadHasMoved = true
            if (trackpadModeLocal == TrackpadInteractionMode.CURSOR &&
                forceReleaseAnchorThumbPos != null &&
                thumbPos != null &&
                (thumbPos - forceReleaseAnchorThumbPos!!).getDistance() >= with(density) { 18.dp.toPx() }
            ) {
                // User deliberately glided away after clicking out -> clear locked selection & resume hovering
                forceReleaseAnchorThumbPos = null
                callbacks.onTrackpadClearLockedForceSelection()
            }
            if (!trackpadAnchoredToRealCursor) {
                trackpadPreAnchorDelta += deltaPx
            }
            val cur = trackpadPointerPos ?: Offset(
                (state.trackpadCursorX ?: state.liveCursorX ?: (rootWidthPx * 0.5f)).coerceIn(b.left, b.right),
                (state.trackpadCursorY ?: state.liveCursorY ?: (b.bottom - with(density) { 24.dp.toPx() })).coerceIn(b.top, b.bottom),
            )
            val maxOvershootPx = with(density) { 112.dp.toPx() }
            val rawX = cur.x + deltaPx.x
            val rawY = cur.y + deltaPx.y
            val nextOverX = when {
                rawX < b.left -> (trackpadScreenOvershoot.x + (rawX - b.left)).coerceAtLeast(-maxOvershootPx)
                rawX > b.right -> (trackpadScreenOvershoot.x + (rawX - b.right)).coerceAtMost(maxOvershootPx)
                else -> 0f
            }
            val nextOverY = when {
                rawY < b.top -> (trackpadScreenOvershoot.y + (rawY - b.top)).coerceAtLeast(-maxOvershootPx)
                rawY > b.bottom -> (trackpadScreenOvershoot.y + (rawY - b.bottom)).coerceAtMost(maxOvershootPx)
                else -> 0f
            }
            trackpadScreenOvershoot = Offset(nextOverX, nextOverY)
            val nextPos = Offset(
                rawX.coerceIn(b.left, b.right),
                rawY.coerceIn(b.top, b.bottom),
            )
            trackpadPointerPos = nextPos
            liftStabilizer.record(nowMs, nextPos.x, nextPos.y)
            updateTrackpadHover(nextPos, emitHaptic = true, mode = trackpadModeLocal)
        } else if (!active && wasActive) {
            val finalMode = trackpadModeLocal
            val finalPtr = trackpadPointerPos
            val startPtr = trackpadStartPos ?: finalPtr
            val prevHover = trackpadHoverTarget
            val wasEdgeScrollOwned = trackpadEdgeScrollActive
            forceReleaseAnchorThumbPos = null
            trackpadPointerPos = null
            trackpadStartPos = null
            trackpadHasMoved = false
            trackpadAnchoredToRealCursor = false
            trackpadPreAnchorDelta = Offset.Zero
            trackpadScreenOvershoot = Offset.Zero
            trackpadEdgeScrollActive = false
            edgeAutoScroller.reset()
            trackpadHoverTarget = null
            trackpadModeLocal = TrackpadInteractionMode.CURSOR
            if (finalPtr != null && thumbPos != null) {
                // Anti-lift-drift stabilization: roll back ~45ms capacitive lift-off roll so
                // slight thumb movement at the instant of release NEVER drifts onto a neighbor!
                val (stableX, stableY) = liftStabilizer.resolveStableLiftPosition(
                    upTimeMs = nowMs,
                    currentX = finalPtr.x,
                    currentY = finalPtr.y,
                    density = density.density,
                )
                val stableTarget = TrackpadHoverResolver.resolve(
                    ptrX = stableX,
                    ptrY = stableY,
                    layout = state.trackpadTextLayout,
                    density = density.density,
                    previous = prevHover,
                    boundaryOnly = finalMode != TrackpadInteractionMode.CURSOR,
                )
                liftStabilizer.reset()
                callbacks.onTrackpadCommitPointer(
                    targetWindowX = stableX,
                    targetWindowY = stableY,
                    startWindowX = startPtr?.x ?: stableX,
                    startWindowY = startPtr?.y ?: stableY,
                    hoverTarget = stableTarget,
                    mode = finalMode,
                    releaseRootX = thumbPos.x,
                    releaseRootY = thumbPos.y,
                    edgeScrollOwnedOffset = wasEdgeScrollOwned,
                )
            } else {
                liftStabilizer.reset()
                callbacks.onTrackpadStateChanged(
                    active = false,
                    releaseRootX = null,
                    releaseRootY = null,
                    mode = finalMode,
                )
            }
        }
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
                        handleHoneycombCandidateHover(idx)
                    }
                },
                onTapCandidate = { idx ->
                    handleHoneycombCandidateSelect(idx)
                },
                onDragReleaseCandidate = { idx ->
                    if (idx != null) {
                        handleHoneycombCandidateSelect(idx)
                    } else {
                        callbacks.onCancelPreview()
                    }
                },
                onDismiss = {
                    callbacks.onCancelPreview()
                },
                onPillTargetsChanged = { targets ->
                    honeycombPillTargets = targets
                },
                isDark = palette.isDark,
                accentColor = palette.accentBg,
                honeycombPalette = palette.honeycomb,
                modifier = overlayModifier,
            )
        }
    }

    val liveTrackpadSelectionVisual = if (isTrackpadActive && activeTrackpadMode != TrackpadInteractionMode.CURSOR) {
        val hoverBeam = trackpadHoverTarget?.takeIf { it.mode == TrackpadHoverMode.BETWEEN_CHARS }
        val focusVisualX = hoverBeam?.beamX ?: trackpadPointerPos?.x
        val focusVisualY = hoverBeam?.let { (it.beamTop + it.beamBottom) * 0.5f } ?: trackpadPointerPos?.y
        val usePixelLock = !trackpadEdgeScrollActive &&
            !activeTrackpadMode.isSelectionEdgeAdjust &&
            state.trackpadRangeAnchorWindowX != null &&
            state.trackpadRangeAnchorWindowY != null &&
            focusVisualX != null &&
            focusVisualY != null
        TrackpadSelectionHighlightBuilder.build(
            layout = state.trackpadTextLayout,
            anchorAbs = state.trackpadSelectionAnchorAbs,
            focusAbs = state.trackpadSelectionFocusAbs,
            anchorWindowX = if (usePixelLock) state.trackpadRangeAnchorWindowX else null,
            anchorWindowY = if (usePixelLock) state.trackpadRangeAnchorWindowY else null,
            focusWindowX = if (usePixelLock) focusVisualX else null,
            focusWindowY = if (usePixelLock) focusVisualY else null,
        )
    } else {
        null
    }

    val routedCallbacks = remember(callbacks) {
        object : KeyboardCallbacks by callbacks {
            override fun onSelectCandidate(index: Int) {
                handleHoneycombCandidateSelect(index)
            }

            override fun onPreviewCandidate(index: Int?) {
                handleHoneycombCandidateHover(index)
            }

            override fun onTrackpadForceSelectionChanged(
                pressed: Boolean,
                hoverTarget: TrackpadHoverTarget?,
                edgeScrollOwnedOffset: Boolean,
            ) {
                if (!trackpadActiveLocal) return
                trackpadModeLocal = if (pressed) TrackpadInteractionMode.SELECT else TrackpadInteractionMode.CURSOR
                forceReleaseAnchorThumbPos = if (pressed) null else trackpadThumbPos
                // Pre-press centroid-roll compensation: pressing down flattens the thumb pad and
                // rolls the touch centroid sideways by ~4-10dp during the ~50ms press edge; roll
                // the anchor back to the pre-press hover coordinate so selection locks on the
                // EXACT character the user aimed at!
                val resolvedHover = if (pressed && hoverTarget == null && trackpadPointerPos != null) {
                    val curPtr = trackpadPointerPos!!
                    val (stableX, stableY) = liftStabilizer.resolveStableLiftPosition(
                        upTimeMs = SystemClock.uptimeMillis(),
                        currentX = curPtr.x,
                        currentY = curPtr.y,
                        density = density.density,
                    )
                    TrackpadHoverResolver.resolve(
                        ptrX = stableX,
                        ptrY = stableY,
                        layout = state.trackpadTextLayout,
                        density = density.density,
                        previous = trackpadHoverTarget,
                        boundaryOnly = true,
                    )
                } else {
                    hoverTarget ?: trackpadHoverTarget
                }
                callbacks.onTrackpadForceSelectionChanged(
                    pressed = pressed,
                    hoverTarget = resolvedHover,
                    edgeScrollOwnedOffset = trackpadEdgeScrollActive || edgeScrollOwnedOffset,
                )
                trackpadPointerPos?.let { pos ->
                    updateTrackpadHover(pos, emitHaptic = false, mode = trackpadModeLocal)
                }
            }
        }
    }
    val trackpadSelectedCharCount = liveTrackpadSelectionVisual?.selectedCharCount ?: 0

    val onDirectSlideFinished: (Offset) -> Unit = { releaseRoot ->
        callbacks.onTrackpadStateChanged(
            active = false,
            releaseRootX = releaseRoot.x,
            releaseRootY = releaseRoot.y,
            mode = TrackpadInteractionMode.CURSOR,
        )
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
                    postureIsSplit = postureIsSplit,
                    spatialModel = spatialModel,
                    hapticEnabled = hapticEnabled,
                    palette = palette,
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    topSafePx = topSafePx,
                    bottomSafePx = bottomSafePx,
                    honeycombCells = honeycombCells,
                    honeycombPillTargets = honeycombPillTargets,
                    trackpadActive = isTrackpadActive,
                    trackpadMode = activeTrackpadMode,
                    selectedCharCount = trackpadSelectedCharCount,
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    onDirectSlideFinished = onDirectSlideFinished,
                    onSteerPointerChanged = { steerPointerPos = it },
                    onGlidePreviewChanged = { glideKeyPreview = it },
                    callbacks = routedCallbacks,
                    onTopChanged = { topPx ->
                        if (topPx > 0f) floatingCardTopPx = topPx
                    },
                )

                val splitOverlayModifier = if (floatingCardTopPx > hexRadiusPx * 4.5f) {
                    Modifier
                        .align(Alignment.TopStart)
                        .fillMaxWidth()
                        .height(with(density) { floatingCardTopPx.toDp() })
                } else {
                    Modifier.fillMaxSize()
                }
                renderHoneycombOverlay(splitOverlayModifier)
            } else if (isCompactFloating && rootWidthPx > 0f) {
                // Single Standalone Floating Card (phone/cover screen OR unfolded single-card floating)
                val latestLayout by rememberUpdatedState(activeFloatingLayout)
                val latestPostureIsSplit by rememberUpdatedState(postureIsSplit)
                val latestScreenWidthDp by rememberUpdatedState(config.screenWidthDp)
                val latestRootW by rememberUpdatedState(rootWidthPx)
                val latestCardW by rememberUpdatedState(floatingCardWidthPx)
                val latestCardH by rememberUpdatedState(floatingCardHeightPx)
                val latestPosX by rememberUpdatedState(floatingPosX)
                val latestPosY by rememberUpdatedState(floatingPosY)
                val latestMinCardW by rememberUpdatedState(minCardW)
                val latestMaxCardW by rememberUpdatedState(maxCardW)
                val latestTopSafePx by rememberUpdatedState(topSafePx)
                val latestBottomSafePx by rememberUpdatedState(bottomSafePx)
                val fixedChromeHeightPx = with(density) { 54.dp.toPx() }

                val leftGripCoords = remember { LiveCoordsRef() }
                val rightGripCoords = remember { LiveCoordsRef() }
                val moveGripCoords = remember { LiveCoordsRef() }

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
                            callbacks = routedCallbacks,
                            isFloating = true,
                            floatingHeightScale = activeFloatingLayout.heightScale,
                            floatingWidthFraction = activeFloatingLayout.widthFraction,
                            honeycombCells = honeycombCells,
                            honeycombPillTargets = honeycombPillTargets,
                            rootWidthPx = rootWidthPx,
                            rootHeightPx = rootHeightPx,
                            trackpadActive = isTrackpadActive,
                            trackpadMode = activeTrackpadMode,
                            selectedCharCount = trackpadSelectedCharCount,
                            onTrackpadPointerChanged = onTrackpadPointerChanged,
                            onDirectSlideFinished = onDirectSlideFinished,
                            onSteerPointerChanged = { steerPointerPos = it },
                            onGlidePreviewChanged = { glideKeyPreview = it },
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
                            // Bottom-Left Resize Grip: pins TOP-RIGHT opposite corner
                            Box(
                                modifier = Modifier
                                    .width(34.dp)
                                    .height(26.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .onGloballyPositioned { leftGripCoords.coords = it }
                                    .pointerInput(Unit) {
                                        var startLayout = latestLayout
                                        var startW = latestCardW
                                        var startH = latestCardH
                                        var anchorLeft = latestPosX
                                        var anchorRight = latestPosX + latestCardW
                                        var anchorTop = latestPosY
                                        var startFingerRoot: Offset? = null
                                        var draft = latestLayout
                                        detectDragGestures(
                                            onDragStart = { startOffset ->
                                                startLayout = latestLayout
                                                startW = latestCardW
                                                startH = latestCardH.coerceAtLeast(160f)
                                                anchorLeft = latestPosX
                                                anchorRight = latestPosX + latestCardW
                                                anchorTop = latestPosY
                                                startFingerRoot = leftGripCoords.localToRootOrNull(startOffset)
                                                draft = latestLayout
                                                callbacks.onFloatingManipulationChanged(true)
                                            },
                                            onDrag = { change, _ ->
                                                change.consume()
                                                val fingerRoot = leftGripCoords.localToRootOrNull(change.position)
                                                    ?: return@detectDragGestures
                                                val startRoot = startFingerRoot ?: fingerRoot.also { startFingerRoot = it }
                                                draft = FloatingKeyboardResizer.resizeCompactOppositeCorner(
                                                    startLayout = startLayout,
                                                    startCardWidthPx = startW,
                                                    startCardHeightPx = startH,
                                                    anchorLeftPx = anchorLeft,
                                                    anchorRightPx = anchorRight,
                                                    anchorTopPx = anchorTop,
                                                    totalDxPx = fingerRoot.x - startRoot.x,
                                                    totalDyPx = fingerRoot.y - startRoot.y,
                                                    rootWidthPx = latestRootW,
                                                    minCardWidthPx = latestMinCardW,
                                                    maxCardWidthPx = latestMaxCardW,
                                                    topSafePx = latestTopSafePx,
                                                    bottomSafePx = latestBottomSafePx,
                                                    fixedChromeHeightPx = fixedChromeHeightPx,
                                                    dragFromRightCorner = false,
                                                )
                                                callbacks.onFloatingLayoutChanged(false, draft, false)
                                            },
                                            onDragEnd = {
                                                callbacks.onFloatingLayoutChanged(false, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                            onDragCancel = {
                                                callbacks.onFloatingLayoutChanged(false, draft, true)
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
                                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                                        }
                                        callbacks.onToggleMode()
                                    }
                                    .padding(horizontal = 8.dp, vertical = 3.dp),
                            )

                            // Center Drag-to-Move Pill (zero-lag live LayoutCoordinates root delta)
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .height(26.dp)
                                    .clip(RoundedCornerShape(10.dp))
                                    .onGloballyPositioned { moveGripCoords.coords = it }
                                    .pointerInput(Unit) {
                                        var startLayout = latestLayout
                                        var startPosX = latestPosX
                                        var startPosY = latestPosY
                                        var startFingerRoot: Offset? = null
                                        var draft = latestLayout
                                        detectDragGestures(
                                            onDragStart = { startOffset ->
                                                startLayout = latestLayout
                                                startPosX = latestPosX
                                                startPosY = latestPosY
                                                startFingerRoot = moveGripCoords.localToRootOrNull(startOffset)
                                                draft = latestLayout
                                                callbacks.onFloatingManipulationChanged(true)
                                            },
                                            onDrag = { change, _ ->
                                                change.consume()
                                                val fingerRoot = moveGripCoords.localToRootOrNull(change.position)
                                                    ?: return@detectDragGestures
                                                val startRoot = startFingerRoot ?: fingerRoot.also { startFingerRoot = it }
                                                val dx = fingerRoot.x - startRoot.x
                                                val dy = fingerRoot.y - startRoot.y
                                                val curFreeX = (latestRootW - latestCardW).coerceAtLeast(0f)
                                                val curFreeY = (latestBottomSafePx - latestTopSafePx - latestCardH).coerceAtLeast(0f)
                                                val nextOffX = if (curFreeX > 1f) {
                                                    ((startPosX + dx) / curFreeX).coerceIn(0f, 1f)
                                                } else {
                                                    startLayout.offsetXFraction
                                                }
                                                val nextOffY = if (curFreeY > 1f) {
                                                    (((startPosY + dy) - latestTopSafePx) / curFreeY).coerceIn(0f, 1f)
                                                } else {
                                                    startLayout.offsetYFraction
                                                }
                                                draft = startLayout.copy(
                                                    offsetXFraction = nextOffX,
                                                    offsetYFraction = nextOffY,
                                                ).clamped()
                                                callbacks.onFloatingLayoutChanged(false, draft, false)
                                            },
                                            onDragEnd = {
                                                callbacks.onFloatingLayoutChanged(false, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                            onDragCancel = {
                                                callbacks.onFloatingLayoutChanged(false, draft, true)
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
                                            .width(34.dp)
                                            .height(4.dp)
                                            .clip(RoundedCornerShape(2.dp))
                                            .background(palette.hintText.copy(alpha = 0.55f))
                                    )
                                }
                            }

                            // Quick Split-Toggle + Reset-Size + Dock + Settings buttons
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(3.dp),
                            ) {
                                Text(
                                    text = "分",
                                    color = palette.accentBg,
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .background(palette.accentBg.copy(alpha = 0.14f))
                                        .clickable {
                                            if (hapticEnabled) {
                                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                                            }
                                            callbacks.onToggleFloatingSplitStyle(latestPostureIsSplit)
                                        }
                                        .padding(horizontal = 6.dp, vertical = 2.dp),
                                )
                                Text(
                                    text = "↺",
                                    color = palette.hintText,
                                    fontSize = 13.sp,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .clickable {
                                            if (hapticEnabled) {
                                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                                            }
                                            callbacks.onFloatingLayoutChanged(
                                                false,
                                                FloatingKeyboardLayout.defaultCompactForScreen(latestScreenWidthDp),
                                                true,
                                            )
                                        }
                                        .padding(horizontal = 4.dp, vertical = 2.dp),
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
                                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                                            }
                                            callbacks.onToggleFloatingKeyboard(latestPostureIsSplit)
                                        }
                                        .padding(horizontal = 4.dp, vertical = 2.dp),
                                )
                                Text(
                                    text = "⚙",
                                    color = palette.hintText,
                                    fontSize = 13.sp,
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(6.dp))
                                        .clickable {
                                            if (hapticEnabled) {
                                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                                            }
                                            callbacks.onOpenSettings()
                                        }
                                        .padding(horizontal = 4.dp, vertical = 2.dp),
                                )
                            }

                            // Bottom-Right Resize Grip: pins TOP-LEFT opposite corner
                            Box(
                                modifier = Modifier
                                    .width(34.dp)
                                    .height(26.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .onGloballyPositioned { rightGripCoords.coords = it }
                                    .pointerInput(Unit) {
                                        var startLayout = latestLayout
                                        var startW = latestCardW
                                        var startH = latestCardH
                                        var anchorLeft = latestPosX
                                        var anchorRight = latestPosX + latestCardW
                                        var anchorTop = latestPosY
                                        var startFingerRoot: Offset? = null
                                        var draft = latestLayout
                                        detectDragGestures(
                                            onDragStart = { startOffset ->
                                                startLayout = latestLayout
                                                startW = latestCardW
                                                startH = latestCardH.coerceAtLeast(160f)
                                                anchorLeft = latestPosX
                                                anchorRight = latestPosX + latestCardW
                                                anchorTop = latestPosY
                                                startFingerRoot = rightGripCoords.localToRootOrNull(startOffset)
                                                draft = latestLayout
                                                callbacks.onFloatingManipulationChanged(true)
                                            },
                                            onDrag = { change, _ ->
                                                change.consume()
                                                val fingerRoot = rightGripCoords.localToRootOrNull(change.position)
                                                    ?: return@detectDragGestures
                                                val startRoot = startFingerRoot ?: fingerRoot.also { startFingerRoot = it }
                                                draft = FloatingKeyboardResizer.resizeCompactOppositeCorner(
                                                    startLayout = startLayout,
                                                    startCardWidthPx = startW,
                                                    startCardHeightPx = startH,
                                                    anchorLeftPx = anchorLeft,
                                                    anchorRightPx = anchorRight,
                                                    anchorTopPx = anchorTop,
                                                    totalDxPx = fingerRoot.x - startRoot.x,
                                                    totalDyPx = fingerRoot.y - startRoot.y,
                                                    rootWidthPx = latestRootW,
                                                    minCardWidthPx = latestMinCardW,
                                                    maxCardWidthPx = latestMaxCardW,
                                                    topSafePx = latestTopSafePx,
                                                    bottomSafePx = latestBottomSafePx,
                                                    fixedChromeHeightPx = fixedChromeHeightPx,
                                                    dragFromRightCorner = true,
                                                )
                                                callbacks.onFloatingLayoutChanged(false, draft, false)
                                            },
                                            onDragEnd = {
                                                callbacks.onFloatingLayoutChanged(false, draft, true)
                                                callbacks.onFloatingManipulationChanged(false)
                                            },
                                            onDragCancel = {
                                                callbacks.onFloatingLayoutChanged(false, draft, true)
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

                val compactOverlayModifier = if (floatingCardTopPx > hexRadiusPx * 4.5f) {
                    Modifier
                        .align(Alignment.TopStart)
                        .fillMaxWidth()
                        .height(with(density) { floatingCardTopPx.toDp() })
                } else {
                    Modifier.fillMaxSize()
                }
                renderHoneycombOverlay(compactOverlayModifier)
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
                        callbacks = routedCallbacks,
                        isFloating = false,
                        floatingHeightScale = 1f,
                        floatingWidthFraction = 1f,
                        honeycombCells = honeycombCells,
                        honeycombPillTargets = honeycombPillTargets,
                        rootWidthPx = rootWidthPx,
                        rootHeightPx = rootHeightPx,
                        trackpadActive = isTrackpadActive,
                        trackpadMode = activeTrackpadMode,
                        selectedCharCount = trackpadSelectedCharCount,
                        onTrackpadPointerChanged = onTrackpadPointerChanged,
                        onDirectSlideFinished = onDirectSlideFinished,
                        onSteerPointerChanged = { steerPointerPos = it },
                        onGlidePreviewChanged = { glideKeyPreview = it },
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

            // Cursor-Anchored Floating `⬡` Honeycomb Micro-Pill:
            // Floats cleanly ABOVE the text line (or flips below near the top status bar) for 3.5s
            // after any single tap in text, completely isolated from Android's host EditText/WebView
            // so tapping or press-and-dragging it opens Honeycomb with 0% system editing UI conflict!
            var catcherGestureActive by remember { mutableStateOf(false) }
            var catcherOriginX by remember { mutableFloatStateOf(0f) }
            var catcherOriginY by remember { mutableFloatStateOf(0f) }
            var catcherWidthPx by remember { mutableFloatStateOf(0f) }
            var catcherHeightPx by remember { mutableFloatStateOf(0f) }
            val latestHoneycombCells by rememberUpdatedState(honeycombCells)
            val latestHoneycombPillTargets by rememberUpdatedState(honeycombPillTargets)
            val latestCatcherX by rememberUpdatedState(state.cursorCatcherX)
            val latestCatcherY by rememberUpdatedState(state.cursorCatcherY)
            val latestCatcherLabel by rememberUpdatedState(state.cursorCatcherLabel)
            val latestCatcherLeftLabel by rememberUpdatedState(state.cursorCatcherLeftLabel)
            val latestCatcherRightLabel by rememberUpdatedState(state.cursorCatcherRightLabel)
            val latestCatcherLineH by rememberUpdatedState(state.cursorCatcherLineHeightPx)
            val catcherDragPx = with(density) { 14.dp.toPx() }
            val isDarkPill = palette.isDark

            val maxCatcherBottom = if (isFloatingActive) {
                rootHeightPx
            } else {
                (rootHeightPx - keyboardHeightPx).coerceAtLeast(0f)
            }
            val livePillBounds = if (
                !state.reselectActive &&
                state.cursorCatcherX != null &&
                state.cursorCatcherY != null &&
                state.cursorCatcherLabel.isNotBlank() &&
                rootWidthPx > 0f &&
                maxCatcherBottom > 0f
            ) {
                CursorReselectPillLayout.compute(
                    caretX = state.cursorCatcherX,
                    caretY = state.cursorCatcherY,
                    lineHeightPx = state.cursorCatcherLineHeightPx,
                    label = state.cursorCatcherLabel,
                    rootWidthPx = rootWidthPx,
                    maxBottomPx = maxCatcherBottom,
                    density = density.density,
                )
            } else {
                null
            }

            val showCatcher = catcherGestureActive || livePillBounds != null
            if (showCatcher) {
                val pillOriginX = if (catcherGestureActive) catcherOriginX else (livePillBounds?.left ?: 0f)
                val pillOriginY = if (catcherGestureActive) catcherOriginY else (livePillBounds?.top ?: 0f)
                val pillW = if (catcherGestureActive) catcherWidthPx else (livePillBounds?.width ?: 0f)
                val pillH = if (catcherGestureActive) catcherHeightPx else (livePillBounds?.height ?: 0f)
                val pillLabel = state.cursorCatcherLabel.ifBlank { "改字" }

                Box(
                    modifier = Modifier
                        .offset { IntOffset(pillOriginX.roundToInt(), pillOriginY.roundToInt()) }
                        .width(with(density) { pillW.toDp() })
                        .height(with(density) { pillH.toDp() })
                        .pointerInput(Unit) {
                            awaitEachGesture {
                                val down = awaitPointerEvent().changes.firstOrNull { it.changedToDownIgnoreConsumed() }
                                    ?: return@awaitEachGesture
                                down.consume()
                                val anchorX = latestCatcherX ?: (pillOriginX + pillW * 0.5f)
                                val anchorY = latestCatcherY ?: (pillOriginY + pillH * 0.5f)
                                val lockedBounds = CursorReselectPillLayout.compute(
                                    caretX = anchorX,
                                    caretY = anchorY,
                                    lineHeightPx = latestCatcherLineH,
                                    label = latestCatcherLabel.ifBlank { "改字" },
                                    rootWidthPx = rootWidthPx,
                                    maxBottomPx = maxCatcherBottom,
                                    density = density.density,
                                )
                                val lockedOrigX = lockedBounds?.left ?: pillOriginX
                                val lockedOrigY = lockedBounds?.top ?: pillOriginY
                                catcherOriginX = lockedOrigX
                                catcherOriginY = lockedOrigY
                                catcherWidthPx = lockedBounds?.width ?: pillW
                                catcherHeightPx = lockedBounds?.height ?: pillH
                                catcherGestureActive = true

                                val isSplitPill = latestCatcherLeftLabel.isNotBlank() && latestCatcherRightLabel.isNotBlank()
                                val tappedLeftHalf = isSplitPill && down.position.x < (catcherWidthPx * 0.5f)
                                if (hapticEnabled) {
                                    VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                                }
                                // Pass tapX/tapY = null so Honeycomb always targets the exact caret
                                // character previewed on the tapped side of the pill!
                                callbacks.onOpenHoneycombFromCatcher(
                                    tapX = null,
                                    tapY = null,
                                    caretAnchorX = anchorX,
                                    caretAnchorY = anchorY,
                                    preferLeftChar = tappedLeftHalf,
                                )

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
                                                    handleHoneycombCandidateSelect(chosen)
                                                } else {
                                                    callbacks.onCancelPreview()
                                                }
                                            }
                                            // If quick tap without dragging: keep Honeycomb OPEN in tap-to-pick mode!
                                            break
                                        }

                                        if (dragged) {
                                            val rootX = lockedOrigX + pos.x
                                            val rootY = lockedOrigY + pos.y
                                            val hit = HoneycombLayoutEngine.hitTestCandidate(
                                                x = rootX,
                                                y = rootY,
                                                cells = latestHoneycombCells,
                                                pillTargets = latestHoneycombPillTargets,
                                                pillSlopPx = with(density) { 6.dp.toPx() },
                                            )
                                            if (hit != currentHover) {
                                                currentHover = hit
                                                hoverTickHaptic()
                                                handleHoneycombCandidateHover(hit)
                                            }
                                        }
                                        change.consume()
                                    }
                                } finally {
                                    catcherGestureActive = false
                                }
                            }
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    if (!catcherGestureActive && livePillBounds != null) {
                        val pillShape = RoundedCornerShape(15.dp)
                        val pillBg = palette.barBg.copy(alpha = if (isDarkPill) 0.94f else 0.97f)
                        val pillBorder = palette.accentBg.copy(alpha = if (isDarkPill) 0.62f else 0.52f)
                        val isSplitDisplay = state.cursorCatcherLeftLabel.isNotBlank() &&
                            state.cursorCatcherRightLabel.isNotBlank()
                        Surface(
                            modifier = Modifier.fillMaxSize(),
                            shape = pillShape,
                            color = pillBg,
                            border = BorderStroke(1.dp, pillBorder),
                            shadowElevation = 6.dp,
                        ) {
                            if (isSplitDisplay) {
                                Row(
                                    modifier = Modifier.fillMaxSize(),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .weight(1f)
                                            .fillMaxHeight()
                                            .padding(horizontal = 4.dp),
                                        horizontalArrangement = Arrangement.Center,
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Text(
                                            text = "⬡",
                                            color = palette.accentBg,
                                            fontSize = 11.sp,
                                            fontWeight = FontWeight.Bold,
                                        )
                                        Spacer(modifier = Modifier.width(3.dp))
                                        Text(
                                            text = state.cursorCatcherLeftLabel,
                                            color = palette.keyText,
                                            fontSize = 12.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                    }
                                    Box(
                                        modifier = Modifier
                                            .width(1.dp)
                                            .height(16.dp)
                                            .background(pillBorder),
                                    )
                                    Row(
                                        modifier = Modifier
                                            .weight(1f)
                                            .fillMaxHeight()
                                            .padding(horizontal = 4.dp),
                                        horizontalArrangement = Arrangement.Center,
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Text(
                                            text = state.cursorCatcherRightLabel,
                                            color = palette.keyText,
                                            fontSize = 12.sp,
                                            fontWeight = FontWeight.SemiBold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                        Spacer(modifier = Modifier.width(3.dp))
                                        Text(
                                            text = "⬡",
                                            color = palette.accentBg,
                                            fontSize = 11.sp,
                                            fontWeight = FontWeight.Bold,
                                        )
                                    }
                                }
                            } else {
                                Row(
                                    modifier = Modifier
                                        .fillMaxSize()
                                        .padding(horizontal = 8.dp),
                                    horizontalArrangement = Arrangement.Center,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Text(
                                        text = "⬡",
                                        color = palette.accentBg,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Bold,
                                    )
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text(
                                        text = pillLabel,
                                        color = palette.keyText,
                                        fontSize = 12.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                    )
                                }
                            }
                        }
                    }
                }
            }

            // Free-Gliding Mouse Cursor / Force-Touch Selection / Non-Destructive Delete Preview Overlay:
            if (isTrackpadActive && rootWidthPx > 0f && rootHeightPx > 0f) {
                val b = resolveTrackpadBounds()
                val ptr = trackpadPointerPos ?: Offset(
                    (state.trackpadCursorX ?: state.liveCursorX ?: (rootWidthPx * 0.5f)).coerceIn(b.left, b.right),
                    (state.trackpadCursorY ?: state.liveCursorY ?: (b.bottom - with(density) { 24.dp.toPx() })).coerceIn(b.top, b.bottom),
                )
                val horizEdgePx = with(density) { 44.dp.toPx() }
                val topEdgePx = with(density) { 48.dp.toPx() }
                val bottomEdgePx = with(density) { 56.dp.toPx() }
                val thumbPos = trackpadThumbPos
                val thumbNearEdge = trackpadEdgeScrollActive || (thumbPos != null && (
                    thumbPos.x < horizEdgePx ||
                        thumbPos.x > rootWidthPx - horizEdgePx ||
                        thumbPos.y < topEdgePx ||
                        thumbPos.y > rootHeightPx - bottomEdgePx
                    ))
                val deleteHighlightColor = if (palette.isDark) Color(0xFFEF4444) else Color(0xFFDC2626)
                TrackpadPointerOverlay(
                    caretPos = ptr,
                    hoverTarget = trackpadHoverTarget,
                    nearEdge = thumbNearEdge,
                    accentColor = palette.accentBg,
                    mode = activeTrackpadMode,
                    selectionVisual = liveTrackpadSelectionVisual,
                    hasLiveHostSelection = state.trackpadTextLayout?.hasAbsoluteOffsets == true,
                    deleteColor = deleteHighlightColor,
                    modifier = Modifier.fillMaxSize(),
                )
            }

            // Elevated Floating Key Preview Bubble during Symbol / Shift Hold-and-Glide:
            // Floats cleanly above the hovered key (even unclipped above Row 1!) so the thumb
            // never obscures which symbol or uppercase letter will be committed on finger lift.
            val activeGlidePreview = glideKeyPreview
            if (activeGlidePreview != null && !isTrackpadActive && rootWidthPx > 0f) {
                GlideKeyPreviewBubble(
                    preview = activeGlidePreview,
                    rootWidthPx = rootWidthPx,
                    palette = palette,
                )
            }
        }
    }
}

data class GlideKeyPreview(
    val label: String,
    val keyBoundsRoot: androidx.compose.ui.geometry.Rect,
)

@Composable
private fun GlideKeyPreviewBubble(
    preview: GlideKeyPreview,
    rootWidthPx: Float,
    palette: KeyboardPalette,
) {
    val density = LocalDensity.current
    val label = preview.label
    val bubbleWDp = when {
        label.length <= 1 -> 54.dp
        label.length == 2 -> 64.dp
        else -> 82.dp
    }
    val bubbleHDp = 56.dp
    val bubbleWPx = with(density) { bubbleWDp.toPx() }
    val bubbleHPx = with(density) { bubbleHDp.toPx() }
    val edgeMarginPx = with(density) { 6.dp.toPx() }
    val gapAboveKeyPx = with(density) { 14.dp.toPx() }

    val leftPx = (preview.keyBoundsRoot.center.x - bubbleWPx * 0.5f)
        .coerceIn(edgeMarginPx, (rootWidthPx - bubbleWPx - edgeMarginPx).coerceAtLeast(edgeMarginPx))
    val topPx = (preview.keyBoundsRoot.top - bubbleHPx - gapAboveKeyPx)
        .coerceAtLeast(edgeMarginPx)

    val bubbleBg = palette.keyBg.copy(alpha = if (palette.isDark) 0.96f else 0.98f)
    val fontSizeSp = when {
        label.length <= 1 -> 26.sp
        label.length == 2 -> 21.sp
        else -> 15.sp
    }

    Surface(
        shape = RoundedCornerShape(14.dp),
        color = bubbleBg,
        border = BorderStroke(1.5.dp, palette.accentBg),
        shadowElevation = 10.dp,
        modifier = Modifier
            .offset { IntOffset(leftPx.roundToInt(), topPx.roundToInt()) }
            .width(bubbleWDp)
            .height(bubbleHDp),
    ) {
        Box(
            modifier = Modifier.fillMaxSize(),
            contentAlignment = Alignment.Center,
        ) {
            Text(
                text = label,
                color = palette.keyText,
                fontSize = fontSizeSp,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
            )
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
    honeycombPillTargets: List<HoneycombPillTarget> = emptyList(),
    rootWidthPx: Float = 0f,
    rootHeightPx: Float = 0f,
    trackpadActive: Boolean = false,
    trackpadMode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    selectedCharCount: Int = 0,
    onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit = { _, _, _, _ -> },
    onDirectSlideFinished: (Offset) -> Unit = {},
    onSteerPointerChanged: (Offset?) -> Unit = {},
    onGlidePreviewChanged: (GlideKeyPreview?) -> Unit = {},
) {
    val palette = rememberKeyboardPalette(state.themeConfig, state.systemDarkTheme)
    val config = LocalConfiguration.current
    val view = LocalView.current

    // Standalone floating card is ALWAYS a unified single keyboard (no center split gap even on unfolded foldables)
    val isSplit = if (isFloating) false else resolveIsSplitKeyboard(state.splitMode, config)
    val isDockedSplit = isSplit && !isFloating
    val dockedSplitLayout = state.dockedSplitLayout
    val baseKeyHeight = if (isSplit) 44.dp else 50.dp
    val keyHeight = when {
        isFloating -> (baseKeyHeight * floatingHeightScale).coerceIn(30.dp, 64.dp)
        isDockedSplit -> (baseKeyHeight * dockedSplitLayout.heightScale).coerceIn(32.dp, 60.dp)
        else -> baseKeyHeight
    }
    val effectiveCenterGapDp = when {
        !isSplit -> 0f
        isFloating -> (36f * floatingWidthFraction).coerceIn(14f, 48f)
        else -> dockedSplitLayout.resolveCenterGapDp(config.screenWidthDp)
    }
    val centerGap = effectiveCenterGapDp.dp
    val density = LocalDensity.current
    var dockedResizePanelOpen by remember(isDockedSplit) { mutableStateOf(false) }
    var dockedResizeDragging by remember(isDockedSplit) { mutableStateOf(false) }
    val latestDockedLayout by rememberUpdatedState(dockedSplitLayout)
    val latestScreenWidthDp by rememberUpdatedState(config.screenWidthDp)

    // Remove optional ';' key geometry when switching away from semicolon-using Shuangpin schemes.
    // Never wipe all 26 a..z geometries in LaunchedEffect: Compose runs LaunchedEffect AFTER
    // onGloballyPositioned, so clearing all keys when layout bounds didn't change (e.g. toggling
    // 忘/EN) leaves keyGeometries empty until a relayout! Each a..z key overwrites itself in-place.
    val showSemicolonKeyNow = state.usesSemicolon && state.mode == ActivationMode.ACTIVE
    LaunchedEffect(showSemicolonKeyNow) {
        if (!showSemicolonKeyNow) {
            spatialModel.removeKeyGeometry(";")
        }
    }
    LaunchedEffect(isSplit) {
        if (isSplit) {
            spatialModel.removeBoundaryGeometry("space_main")
        } else {
            spatialModel.removeBoundaryGeometry("space_left")
            spatialModel.removeBoundaryGeometry("space_right")
        }
    }

    fun tapHaptic() {
        if (hapticEnabled) {
            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
        }
    }

    // Track active multi-touch pointers inside the unified alpha spatial canvas
    val activePointerKeys = remember { mutableStateMapOf<PointerId, String>() }
    var alphaPadRootPos by remember { mutableStateOf(Offset.Zero) }
    var shiftBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    var backspaceBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    var swipeTrail by remember { mutableStateOf<List<SwipePoint>>(emptyList()) }
    var swipeVisualActive by remember { mutableStateOf(false) }
    var shiftGlideHoveredKey by remember { mutableStateOf<String?>(null) }
    var glideHoveredSymbol by remember { mutableStateOf<String?>(null) }
    val symbolKeyBoundsRoot = remember {
        mutableStateMapOf<Pair<KeyboardLayer, String>, androidx.compose.ui.geometry.Rect>()
    }
    var symbolPageToggleBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    var symbolPageToggleGlideHovered by remember { mutableStateOf(false) }
    var voiceCancelZoneBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    val latestShiftOnce by rememberUpdatedState(state.shiftOnce)
    val latestMode by rememberUpdatedState(state.mode)

    LaunchedEffect(glideHoveredSymbol, symbolPageToggleGlideHovered, shiftGlideHoveredKey, state.layer) {
        val sym = glideHoveredSymbol
        val shiftKey = shiftGlideHoveredKey
        val preview = when {
            sym != null -> symbolKeyBoundsRoot[state.layer to sym]?.let { rect ->
                GlideKeyPreview(label = sym, keyBoundsRoot = rect)
            }
            symbolPageToggleGlideHovered -> symbolPageToggleBoundsRoot?.let { rect ->
                val lbl = if (state.layer == KeyboardLayer.SYMBOLS_EXT) "2/2" else "1/2"
                GlideKeyPreview(label = lbl, keyBoundsRoot = rect)
            }
            shiftKey != null -> spatialModel.getKeyGeometriesSnapshot()[shiftKey]?.let { g ->
                val rect = androidx.compose.ui.geometry.Rect(
                    left = alphaPadRootPos.x + g.centerX - g.width * 0.5f,
                    top = alphaPadRootPos.y + g.centerY - g.height * 0.5f,
                    right = alphaPadRootPos.x + g.centerX + g.width * 0.5f,
                    bottom = alphaPadRootPos.y + g.centerY + g.height * 0.5f,
                )
                GlideKeyPreview(label = shiftKey.uppercase(), keyBoundsRoot = rect)
            }
            else -> null
        }
        onGlidePreviewChanged(preview)
    }
    DisposableEffect(Unit) {
        onDispose { onGlidePreviewChanged(null) }
    }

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
            verticalArrangement = Arrangement.spacedBy(
                if ((isFloating && floatingHeightScale < 0.82f) || (isDockedSplit && dockedSplitLayout.heightScale < 0.84f)) {
                    3.dp
                } else {
                    5.dp
                }
            ),
        ) {
            if (isDockedSplit && dockedResizePanelOpen) {
                DockedSplitResizeToolbar(
                    layout = dockedSplitLayout,
                    effectiveCenterGapDp = effectiveCenterGapDp,
                    screenWidthDp = config.screenWidthDp,
                    palette = palette,
                    hapticEnabled = hapticEnabled,
                    onLayoutChanged = { next, commit ->
                        callbacks.onDockedSplitLayoutChanged(next, commit)
                    },
                    onDone = {
                        tapHaptic()
                        dockedResizePanelOpen = false
                    },
                )
            }
            if (state.fallbackStripActive &&
                state.fallbackStripOptions.size > 1 &&
                !state.reselectActive &&
                state.mode == ActivationMode.ACTIVE
            ) {
                FallbackCandidateStrip(
                    options = state.fallbackStripOptions,
                    centerText = state.fallbackStripCenterText,
                    wholeSpanEnIndex = state.fallbackWholeSpanEnIndex,
                    wholeSpanAltEnIndex = state.fallbackWholeSpanAltEnIndex,
                    generation = state.fallbackStripGeneration,
                    palette = palette,
                    hapticEnabled = hapticEnabled,
                    onSelect = { idx -> callbacks.onSelectFallbackCandidate(idx) },
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            val showSelectionEditMode = state.hasTextSelection &&
                (!state.trackpadActive || state.trackpadMode.isSelectionEdgeAdjust) &&
                !state.reselectActive
            if (showSelectionEditMode) {
                SelectionEditKeyboardPanel(
                    selectedCharCount = state.selectedCharCount,
                    isSplit = isSplit,
                    centerGap = centerGap,
                    keyHeight = keyHeight,
                    rowGap = if ((isFloating && floatingHeightScale < 0.82f) || (isDockedSplit && dockedSplitLayout.heightScale < 0.84f)) {
                        3.dp
                    } else {
                        5.dp
                    },
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    directCursorSlideMode = state.fallbackCandidateMode,
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    palette = palette,
                    hapticEnabled = hapticEnabled,
                    callbacks = callbacks,
                )
            } else {
            if (state.layer == KeyboardLayer.ALPHA) {
                // Unified Multi-Touch Spatial Keypad Surface (handles pure (x, y) coords for all 26 keys!)
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .onGloballyPositioned { coords ->
                            alphaPadRootPos = coords.positionInRoot()
                        }
                        .pointerInput(isSplit) {
                            awaitEachGesture {
                                var swipePointerId: PointerId? = null
                                val rawSwipePoints = ArrayList<SwipePoint>(64)
                                val swipeVisitedKeys = HashSet<String>(12)
                                var swipeTotalTravel = 0f
                                var swipeCancelledByMultiTouch = false
                                var isSwiping = false
                                val avgKeyW = spatialModel.getAverageKeyWidth().coerceAtLeast(48f)

                                try {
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
                                                    if (activePointerKeys.size == 1 &&
                                                        swipePointerId == null &&
                                                        !swipeCancelledByMultiTouch &&
                                                        latestMode != ActivationMode.BYPASSED
                                                    ) {
                                                        swipePointerId = change.id
                                                        rawSwipePoints.clear()
                                                        rawSwipePoints.add(
                                                            SwipePoint(localPos.x, localPos.y, SystemClock.uptimeMillis())
                                                        )
                                                        swipeVisitedKeys.clear()
                                                        swipeVisitedKeys.add(nearest)
                                                        swipeTotalTravel = 0f
                                                        isSwiping = false
                                                    } else {
                                                        // 2nd finger touched down (fast 2-thumb roll-over typing):
                                                        // immediately abort swipe so Xiaohe typing has zero misfires!
                                                        swipeCancelledByMultiTouch = true
                                                        isSwiping = false
                                                        swipeVisualActive = false
                                                        swipeTrail = emptyList()
                                                        rawSwipePoints.clear()
                                                    }
                                                }
                                            } else if (change.changedToUpIgnoreConsumed()) {
                                                val wasTracked = activePointerKeys.remove(change.id) != null
                                                if (wasTracked) {
                                                    change.consume()
                                                    if (isSwiping && change.id == swipePointerId && !swipeCancelledByMultiTouch) {
                                                        rawSwipePoints.add(
                                                            SwipePoint(localPos.x, localPos.y, SystemClock.uptimeMillis())
                                                        )
                                                        val trailSnapshot = rawSwipePoints.toList()
                                                        isSwiping = false
                                                        swipeVisualActive = false
                                                        swipeTrail = emptyList()
                                                        rawSwipePoints.clear()
                                                        tapHaptic()
                                                        callbacks.onSwipeWord(
                                                            points = trailSnapshot,
                                                            isSplit = isSplit,
                                                            uppercase = latestShiftOnce,
                                                        )
                                                    } else {
                                                        val dist = spatialModel.classifyTouch(
                                                            x = localPos.x,
                                                            y = localPos.y,
                                                            isSplit = isSplit,
                                                            uppercase = latestShiftOnce,
                                                            includeBoundaryKeys = true,
                                                        )
                                                        val primary = dist.firstOrNull()?.key
                                                        if (primary != null) {
                                                            spatialModel.recordKeyTap(primary)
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
                                                }
                                            } else if (change.pressed) {
                                                if (activePointerKeys.containsKey(change.id)) {
                                                    val nearest = spatialModel.findNearestKey(localPos.x, localPos.y, isSplit)
                                                    if (nearest != null) {
                                                        activePointerKeys[change.id] = nearest
                                                    }
                                                    if (change.id == swipePointerId &&
                                                        !swipeCancelledByMultiTouch &&
                                                        activePointerKeys.size == 1 &&
                                                        latestMode != ActivationMode.BYPASSED
                                                    ) {
                                                        val prev = rawSwipePoints.lastOrNull()
                                                        val segDist = if (prev != null) {
                                                            hypot(localPos.x - prev.x, localPos.y - prev.y)
                                                        } else {
                                                            0f
                                                        }
                                                        if (prev == null || segDist >= 5f) {
                                                            swipeTotalTravel += segDist
                                                            if (rawSwipePoints.size < 200) {
                                                                rawSwipePoints.add(
                                                                    SwipePoint(localPos.x, localPos.y, SystemClock.uptimeMillis())
                                                                )
                                                            }
                                                            if (nearest != null) {
                                                                swipeVisitedKeys.add(nearest)
                                                            }
                                                            if (!isSwiping &&
                                                                ((swipeVisitedKeys.size >= 2 && swipeTotalTravel >= avgKeyW * 0.75f) ||
                                                                    swipeTotalTravel >= avgKeyW * 1.15f)
                                                            ) {
                                                                isSwiping = true
                                                                swipeVisualActive = true
                                                            }
                                                            if (isSwiping) {
                                                                change.consume()
                                                                swipeTrail = rawSwipePoints.toList()
                                                            }
                                                        }
                                                    }
                                                }
                                            } else {
                                                activePointerKeys.remove(change.id)
                                            }
                                        }
                                        if (event.changes.none { it.pressed }) {
                                            break
                                        }
                                    }
                                } finally {
                                    activePointerKeys.clear()
                                    swipeVisualActive = false
                                    swipeTrail = emptyList()
                                }
                            }
                        }
                ) {
                    val pressedSet = if (swipeVisualActive) {
                        emptySet()
                    } else if (shiftGlideHoveredKey != null) {
                        activePointerKeys.values.toSet() + shiftGlideHoveredKey!!
                    } else {
                        activePointerKeys.values.toSet()
                    }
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
                            sideInset = when {
                                isSplit || showSemicolonKey -> 0.dp
                                isFloating && floatingWidthFraction < 0.65f -> 6.dp
                                else -> 12.dp
                            },
                        )

                        // Row 3: Shift + Z X C V | B N M + Backspace
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            HoldGlideShiftKey(
                                shiftActive = state.shiftOnce,
                                bg = if (state.shiftOnce) palette.accentBg else palette.funcKeyBg,
                                fg = if (state.shiftOnce) palette.accentText else palette.keyText,
                                height = keyHeight,
                                spatialModel = spatialModel,
                                padOriginRoot = alphaPadRootPos,
                                isSplit = isSplit,
                                hapticEnabled = hapticEnabled,
                                onBoundsChanged = { shiftBoundsRoot = it },
                                onGlideHoverChanged = { shiftGlideHoveredKey = it },
                                onHoldStart = {
                                    tapHaptic()
                                    callbacks.onShiftHoldStart()
                                },
                                onCommitGlideLetter = { primaryKey, dist, padX, padY ->
                                    spatialModel.recordKeyTap(primaryKey)
                                    tapHaptic()
                                    callbacks.onSpatialLetter(
                                        primaryKey = primaryKey,
                                        distribution = dist,
                                        padX = padX,
                                        padY = padY,
                                        isSplit = isSplit,
                                    )
                                },
                                onHoldEnd = { committedByGlide, slidOutside ->
                                    callbacks.onShiftHoldEnd(
                                        committedByGlide = committedByGlide,
                                        slidOutside = slidOutside,
                                    )
                                },
                                modifier = Modifier.weight(1.45f),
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
                                rootWidthPx = rootWidthPx,
                                rootHeightPx = rootHeightPx,
                                directCursorSlideMode = state.fallbackCandidateMode,
                                onTrackpadPointerChanged = onTrackpadPointerChanged,
                                onRelativeSelectStart = {
                                    callbacks.onTrackpadStateChanged(
                                        active = true,
                                        mode = TrackpadInteractionMode.DELETE_SELECT,
                                    )
                                },
                                onRelativeSelectStep = { dx, dy ->
                                    if (hapticEnabled) {
                                        VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                    }
                                    callbacks.onTrackpadRelativeSelectStep(dx, dy, TrackpadInteractionMode.DELETE_SELECT)
                                },
                                onRelativeSelectCommit = { commit ->
                                    if (commit) {
                                        callbacks.onTrackpadCommitPointer(
                                            targetWindowX = 0f,
                                            targetWindowY = 0f,
                                            startWindowX = 0f,
                                            startWindowY = 0f,
                                            hoverTarget = null,
                                            mode = TrackpadInteractionMode.DELETE_SELECT,
                                            edgeScrollOwnedOffset = true,
                                        )
                                    } else {
                                        callbacks.onTrackpadStateChanged(
                                            active = false,
                                            mode = TrackpadInteractionMode.DELETE_SELECT,
                                        )
                                    }
                                },
                                onActivateHaptic = {
                                    if (hapticEnabled) {
                                        VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
                                    }
                                },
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
                    if (swipeTrail.size >= 2) {
                        SwipeTrailCanvas(
                            points = swipeTrail,
                            originOffset = Offset.Zero,
                            accentColor = palette.accentBg,
                            modifier = Modifier.matchParentSize(),
                        )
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
                    hoveredSymbol = glideHoveredSymbol,
                    onKeyBoundsChanged = { sym, rect ->
                        symbolKeyBoundsRoot[state.layer to sym] = rect
                    },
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
                    hoveredSymbol = glideHoveredSymbol,
                    onKeyBoundsChanged = { sym, rect ->
                        symbolKeyBoundsRoot[state.layer to sym] = rect
                    },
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
                    HoldGlideSymbolToggleKey(
                        label = if (isExtSymbols) "?123" else "=\\<",
                        currentLayer = state.layer,
                        enableHoldGlide = state.layer == KeyboardLayer.SYMBOLS,
                        bg = if (symbolPageToggleGlideHovered) palette.accentBg else palette.funcKeyBg,
                        fg = if (symbolPageToggleGlideHovered) palette.accentText else palette.keyText,
                        height = keyHeight,
                        symbolKeyBoundsRoot = symbolKeyBoundsRoot,
                        hapticEnabled = hapticEnabled,
                        onGlideHoverChanged = { glideHoveredSymbol = it },
                        onTapFallback = {
                            tapHaptic()
                            callbacks.onToggleSymbolPage()
                        },
                        onHoldStart = {
                            tapHaptic()
                            callbacks.onSymbolPageHoldStart()
                        },
                        onCommitGlideSymbol = { sym ->
                            tapHaptic()
                            callbacks.onSymbol(sym)
                        },
                        onHoldEnd = { committedByGlide, slidOutside, _ ->
                            callbacks.onSymbolPageHoldEnd(
                                committedByGlide = committedByGlide,
                                slidOutside = slidOutside,
                            )
                        },
                        modifier = Modifier
                            .weight(1.45f)
                            .onGloballyPositioned { symbolPageToggleBoundsRoot = it.boundsInRoot() },
                    )
                    row3.subList(0, 4).forEach { sym ->
                        val isHovered = glideHoveredSymbol == sym
                        FuncKey(
                            label = sym,
                            bg = if (isHovered) palette.accentBg else palette.keyBg,
                            fg = if (isHovered) palette.accentText else palette.keyText,
                            height = keyHeight,
                            modifier = Modifier
                                .weight(1f)
                                .onGloballyPositioned { symbolKeyBoundsRoot[state.layer to sym] = it.boundsInRoot() },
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
                        val isHovered = glideHoveredSymbol == sym
                        FuncKey(
                            label = sym,
                            bg = if (isHovered) palette.accentBg else palette.keyBg,
                            fg = if (isHovered) palette.accentText else palette.keyText,
                            height = keyHeight,
                            modifier = Modifier
                                .weight(1f)
                                .onGloballyPositioned { symbolKeyBoundsRoot[state.layer to sym] = it.boundsInRoot() },
                            onClick = {
                                tapHaptic()
                                callbacks.onSymbol(sym)
                            },
                        )
                    }
                    RepeatingBackspaceKey(
                        height = keyHeight,
                        palette = palette,
                        rootWidthPx = rootWidthPx,
                        rootHeightPx = rootHeightPx,
                        directCursorSlideMode = state.fallbackCandidateMode,
                        onTrackpadPointerChanged = onTrackpadPointerChanged,
                        onRelativeSelectStart = {
                            callbacks.onTrackpadStateChanged(
                                active = true,
                                mode = TrackpadInteractionMode.DELETE_SELECT,
                            )
                        },
                        onRelativeSelectStep = { dx, dy ->
                            if (hapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                            }
                            callbacks.onTrackpadRelativeSelectStep(dx, dy, TrackpadInteractionMode.DELETE_SELECT)
                        },
                        onRelativeSelectCommit = { commit ->
                            if (commit) {
                                callbacks.onTrackpadCommitPointer(
                                    targetWindowX = 0f,
                                    targetWindowY = 0f,
                                    startWindowX = 0f,
                                    startWindowY = 0f,
                                    hoverTarget = null,
                                    mode = TrackpadInteractionMode.DELETE_SELECT,
                                    edgeScrollOwnedOffset = true,
                                )
                            } else {
                                callbacks.onTrackpadStateChanged(
                                    active = false,
                                    mode = TrackpadInteractionMode.DELETE_SELECT,
                                )
                            }
                        },
                        onActivateHaptic = {
                            if (hapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
                            }
                        },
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

            // Bottom row (exact Gboard layout): ?123/ABC · ,/< · Space (cursor swipe!) · ./> · Enter
            val isExtSymbols = state.layer == KeyboardLayer.SYMBOLS_EXT
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                HoldGlideSymbolToggleKey(
                    label = if (state.layer == KeyboardLayer.ALPHA) "?123" else "ABC",
                    currentLayer = state.layer,
                    enableHoldGlide = state.layer == KeyboardLayer.ALPHA,
                    bg = palette.funcKeyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    symbolKeyBoundsRoot = symbolKeyBoundsRoot,
                    pageToggleBoundsRoot = symbolPageToggleBoundsRoot,
                    onPageToggleGlideHoverChanged = { symbolPageToggleGlideHovered = it },
                    onTogglePageDuringGlide = { callbacks.onToggleSymbolPage() },
                    hapticEnabled = hapticEnabled,
                    onGlideHoverChanged = { glideHoveredSymbol = it },
                    onTapFallback = {
                        tapHaptic()
                        callbacks.onToggleLayer()
                    },
                    onHoldStart = {
                        tapHaptic()
                        callbacks.onSymbolLayerHoldStart()
                    },
                    onCommitGlideSymbol = { sym ->
                        tapHaptic()
                        callbacks.onSymbol(sym)
                    },
                    onHoldEnd = { committedByGlide, slidOutside, stayedOnPageToggle ->
                        callbacks.onSymbolLayerHoldEnd(
                            committedByGlide = committedByGlide,
                            slidOutside = slidOutside,
                            stayedOnPageToggle = stayedOnPageToggle,
                        )
                    },
                    modifier = Modifier.weight(1.35f),
                )

                val commaSym = if (isExtSymbols) "<" else ","
                val commaHovered = state.layer != KeyboardLayer.ALPHA && glideHoveredSymbol == commaSym
                SwipeUpActionKey(
                    label = when {
                        isExtSymbols -> "<"
                        state.layer == KeyboardLayer.SYMBOLS -> ","
                        state.mode == ActivationMode.ACTIVE -> "，"
                        else -> ","
                    },
                    armedLabel = "粘贴",
                    bg = if (commaHovered) palette.accentBg else palette.funcKeyBg,
                    fg = if (commaHovered) palette.accentText else palette.keyText,
                    accentBg = palette.accentBg,
                    accentFg = palette.accentText,
                    hintColor = palette.hintText,
                    height = keyHeight,
                    hapticEnabled = hapticEnabled,
                    modifier = Modifier
                        .weight(0.95f)
                        .onGloballyPositioned {
                            if (state.layer != KeyboardLayer.ALPHA) {
                                symbolKeyBoundsRoot[state.layer to commaSym] = it.boundsInRoot()
                            }
                        },
                    onTap = {
                        tapHaptic()
                        callbacks.onSymbol(commaSym)
                    },
                    onSwipeUpAction = {
                        callbacks.onPaste()
                    },
                )

                val spaceLabel = when {
                    state.ghostKey.isNotEmpty() -> "忘筌 · ${state.ghostKey}"
                    state.mode == ActivationMode.ACTIVE && state.fallbackCandidateMode -> "忘筌 · 滑动移光标"
                    state.mode == ActivationMode.ACTIVE -> "忘筌 · 长按触控板"
                    state.mode == ActivationMode.BYPASSED -> "🔒 EN"
                    else -> "Space"
                }
                val compactSpaceLabel = when {
                    state.ghostKey.isNotEmpty() -> state.ghostKey
                    state.mode == ActivationMode.ACTIVE -> "忘筌"
                    state.mode == ActivationMode.BYPASSED -> "🔒 EN"
                    else -> "Space"
                }
                val renderSpaceSlider: @Composable (String, String, Modifier) -> Unit = { boundaryId, lbl, mod ->
                    SpaceCursorSliderKey(
                        label = lbl,
                        height = keyHeight,
                        palette = palette,
                        modifier = mod.onGloballyPositioned { coords ->
                            if (state.layer == KeyboardLayer.ALPHA && coords.size.width > 0 && coords.size.height > 0) {
                                val pos = coords.positionInRoot()
                                val w = coords.size.width.toFloat()
                                val h = coords.size.height.toFloat()
                                spatialModel.updateBoundaryGeometry(
                                    id = boundaryId,
                                    geometry = KeyGeometry(
                                        key = " ",
                                        centerX = (pos.x - alphaPadRootPos.x) + w * 0.5f,
                                        centerY = (pos.y - alphaPadRootPos.y) + h * 0.5f,
                                        width = w,
                                        height = h,
                                    ),
                                )
                            }
                        },
                        rootWidthPx = rootWidthPx,
                        rootHeightPx = rootHeightPx,
                        reselectActive = state.reselectActive,
                        directCursorSlideMode = state.fallbackCandidateMode,
                        honeycombCells = honeycombCells,
                        honeycombPillTargets = honeycombPillTargets,
                        onSteerPointerChanged = onSteerPointerChanged,
                        onHoneycombHoverCandidate = { idx ->
                            callbacks.onPreviewCandidate(idx)
                        },
                        onHoneycombSelectCandidate = { idx ->
                            if (hapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                            }
                            callbacks.onSelectCandidate(idx)
                        },
                        onHoneycombCancel = {
                            callbacks.onCancelPreview()
                        },
                        onTrackpadPointerChanged = onTrackpadPointerChanged,
                        onDirectSlideFinished = onDirectSlideFinished,
                        forceCalibration = state.forceTouchCalibration,
                        hapticEnabled = state.trackpadHapticEnabled,
                        onForceSelectionToggle = { pressed ->
                            callbacks.onTrackpadForceSelectionChanged(pressed)
                        },
                        onDirectForceSelectToggle = { pressed ->
                            if (pressed) {
                                callbacks.onTrackpadStateChanged(active = true, mode = TrackpadInteractionMode.SELECT)
                            } else {
                                callbacks.onTrackpadForceSelectionChanged(pressed = false, edgeScrollOwnedOffset = true)
                            }
                        },
                        onDirectForceSelectStep = { dx, dy ->
                            if (state.trackpadHapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                            }
                            callbacks.onTrackpadRelativeSelectStep(dx, dy, TrackpadInteractionMode.SELECT)
                        },
                        onDirectForceSelectCommit = {
                            callbacks.onTrackpadCommitPointer(
                                targetWindowX = 0f,
                                targetWindowY = 0f,
                                startWindowX = 0f,
                                startWindowY = 0f,
                                hoverTarget = null,
                                mode = TrackpadInteractionMode.SELECT,
                                edgeScrollOwnedOffset = true,
                            )
                        },
                        onTap = { tapRoot ->
                            tapHaptic()
                            val dist = if (state.layer == KeyboardLayer.ALPHA && latestMode == ActivationMode.ACTIVE) {
                                spatialModel.classifyBoundaryTap(
                                    x = tapRoot.x - alphaPadRootPos.x,
                                    y = tapRoot.y - alphaPadRootPos.y,
                                    boundaryKey = " ",
                                    isSplit = isSplit,
                                    uppercase = latestShiftOnce,
                                )
                            } else {
                                null
                            }
                            callbacks.onSpace(dist)
                        },
                        onTrackpadActivateHaptic = {
                            if (state.trackpadHapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
                            }
                        },
                        onHoverTickHaptic = {
                            if (state.trackpadHapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                            }
                        },
                        onCursorMove2D = { dx, dy ->
                            if (state.trackpadHapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                            }
                            callbacks.onMoveCursor2D(dx, dy)
                        },
                    )
                }

                if (isSplit) {
                    val splitSpaceLabel = if (effectiveCenterGapDp >= 120f) compactSpaceLabel else spaceLabel
                    renderSpaceSlider("space_left", splitSpaceLabel, Modifier.weight(2.4f))
                    Spacer(modifier = Modifier.width(centerGap))
                    renderSpaceSlider("space_right", compactSpaceLabel, Modifier.weight(2.4f))
                } else {
                    renderSpaceSlider("space_main", spaceLabel, Modifier.weight(4.2f))
                }

                val periodSym = if (isExtSymbols) ">" else "."
                val periodHovered = state.layer != KeyboardLayer.ALPHA && glideHoveredSymbol == periodSym
                SwipeUpVoiceKey(
                    label = when {
                        isExtSymbols -> ">"
                        state.layer == KeyboardLayer.SYMBOLS -> "."
                        state.mode == ActivationMode.ACTIVE -> "。"
                        else -> "."
                    },
                    bg = if (periodHovered) palette.accentBg else palette.funcKeyBg,
                    fg = if (periodHovered) palette.accentText else palette.keyText,
                    accentBg = palette.accentBg,
                    accentFg = palette.accentText,
                    hintColor = palette.hintText,
                    height = keyHeight,
                    hapticEnabled = hapticEnabled,
                    cancelZoneBoundsRoot = voiceCancelZoneBoundsRoot,
                    modifier = Modifier
                        .weight(0.95f)
                        .onGloballyPositioned { coords ->
                            if (state.layer != KeyboardLayer.ALPHA) {
                                symbolKeyBoundsRoot[state.layer to periodSym] = coords.boundsInRoot()
                            } else if (coords.size.width > 0 && coords.size.height > 0) {
                                val pos = coords.positionInRoot()
                                val w = coords.size.width.toFloat()
                                val h = coords.size.height.toFloat()
                                spatialModel.updateBoundaryGeometry(
                                    id = "period",
                                    geometry = KeyGeometry(
                                        key = ".",
                                        centerX = (pos.x - alphaPadRootPos.x) + w * 0.5f,
                                        centerY = (pos.y - alphaPadRootPos.y) + h * 0.5f,
                                        width = w,
                                        height = h,
                                    ),
                                )
                            }
                        },
                    onTap = { tapRoot ->
                        tapHaptic()
                        val dist = if (state.layer == KeyboardLayer.ALPHA && periodSym == "." && latestMode == ActivationMode.ACTIVE) {
                            spatialModel.classifyBoundaryTap(
                                x = tapRoot.x - alphaPadRootPos.x,
                                y = tapRoot.y - alphaPadRootPos.y,
                                boundaryKey = ".",
                                isSplit = isSplit,
                                uppercase = latestShiftOnce,
                            )
                        } else {
                            null
                        }
                        callbacks.onSymbol(periodSym, dist)
                    },
                    onVoiceStart = {
                        callbacks.onVoiceGestureStart()
                    },
                    onVoiceCancelHoverChanged = { hovered ->
                        callbacks.onVoiceCancelHoverChanged(hovered)
                    },
                    onVoiceRelease = { heldMs, inCancel ->
                        callbacks.onVoiceGestureRelease(heldMs, inCancel)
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
            } // end else (!showSelectionEditMode)

            if (isFloating) {
                Spacer(modifier = Modifier.height(2.dp))
            } else {
                // Docked bottom footer strip cleanly clearing Android's system `⌄` (left ~0..74dp)
                // and system `🌐` IME switcher (right ~0..74dp) icons, lifted by 1/4 key height so
                // the comma key never collides with the system dismiss-keyboard button!
                val baseFooterHeight = if (navBarBottomDp > 38.dp) navBarBottomDp else 38.dp
                val bottomLiftDp = keyHeight * 0.25f
                val footerHeight = baseFooterHeight + bottomLiftDp
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(footerHeight)
                        .padding(top = bottomLiftDp),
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
                        if (isDockedSplit) {
                            val heightPct = (dockedSplitLayout.heightScale * 100f).roundToInt()
                            val resizePillLabel = when {
                                dockedResizeDragging -> "⇕ ${heightPct}% · 距${effectiveCenterGapDp.roundToInt()}"
                                dockedResizePanelOpen -> "⇕ 完成"
                                else -> "⇕ 大小"
                            }
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(10.dp))
                                    .background(
                                        if (dockedResizePanelOpen || dockedResizeDragging) {
                                            palette.accentBg.copy(alpha = 0.22f)
                                        } else {
                                            palette.chipBg
                                        }
                                    )
                                    .border(
                                        width = if (dockedResizePanelOpen || dockedResizeDragging) 1.dp else 0.5.dp,
                                        color = if (dockedResizePanelOpen || dockedResizeDragging) {
                                            palette.accentBg.copy(alpha = 0.72f)
                                        } else {
                                            palette.hintText.copy(alpha = 0.22f)
                                        },
                                        shape = RoundedCornerShape(10.dp),
                                    )
                                    .pointerInput(Unit) {
                                        val touchSlopPx = viewConfiguration.touchSlop
                                        awaitEachGesture {
                                            val down = awaitFirstDown(requireUnconsumed = false)
                                            var draft = latestDockedLayout
                                            var dragging = false
                                            var accumX = 0f
                                            var accumY = 0f
                                            while (true) {
                                                val event = awaitPointerEvent()
                                                val change = event.changes.firstOrNull { it.id == down.id }
                                                    ?: event.changes.firstOrNull()
                                                    ?: break
                                                if (!change.pressed) {
                                                    if (dragging) {
                                                        dockedResizeDragging = false
                                                        callbacks.onDockedSplitLayoutChanged(draft, true)
                                                    } else {
                                                        tapHaptic()
                                                        dockedResizePanelOpen = !dockedResizePanelOpen
                                                    }
                                                    break
                                                }
                                                val delta = change.position - change.previousPosition
                                                accumX += delta.x
                                                accumY += delta.y
                                                if (!dragging && hypot(accumX.toDouble(), accumY.toDouble()) > touchSlopPx) {
                                                    dragging = true
                                                    dockedResizeDragging = true
                                                    draft = latestDockedLayout.copy(
                                                        centerGapDp = latestDockedLayout.resolveCenterGapDp(latestScreenWidthDp)
                                                    )
                                                }
                                                if (dragging && delta != Offset.Zero) {
                                                    change.consume()
                                                    val dh = -delta.y / with(density) { 210.dp.toPx() }
                                                    val dGapDp = -(delta.x / density.density) * 1.15f
                                                    val dynamicMaxGap = (latestScreenWidthDp.toFloat() - DockedSplitLayout.MIN_COMBINED_HALVES_DP)
                                                        .coerceAtLeast(DockedSplitLayout.MIN_CENTER_GAP_DP)
                                                        .coerceAtMost(DockedSplitLayout.MAX_CENTER_GAP_DP)
                                                    draft = draft.copy(
                                                        heightScale = (draft.heightScale + dh).coerceIn(
                                                            DockedSplitLayout.MIN_HEIGHT_SCALE,
                                                            DockedSplitLayout.MAX_HEIGHT_SCALE,
                                                        ),
                                                        centerGapDp = (draft.centerGapDp + dGapDp).coerceIn(
                                                            DockedSplitLayout.MIN_CENTER_GAP_DP,
                                                            dynamicMaxGap,
                                                        ),
                                                    ).clamped()
                                                    callbacks.onDockedSplitLayoutChanged(draft, false)
                                                }
                                            }
                                        }
                                    }
                                    .padding(horizontal = 8.dp, vertical = 4.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                Text(
                                    text = resizePillLabel,
                                    color = if (dockedResizePanelOpen || dockedResizeDragging) palette.accentBg else palette.hintText,
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Medium,
                                )
                            }
                        }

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

        KeyboardTrackpadVeilOverlay(
            trackpadActive = trackpadActive,
            trackpadMode = trackpadMode,
            selectedCharCount = selectedCharCount,
            palette = palette,
            modifier = Modifier.matchParentSize(),
        )

        HoneycombFullKeyboardTrackpadOverlay(
            reselectActive = state.reselectActive,
            trackpadActive = trackpadActive,
            honeycombCells = honeycombCells,
            honeycombPillTargets = honeycombPillTargets,
            rootWidthPx = rootWidthPx,
            rootHeightPx = rootHeightPx,
            palette = palette,
            compactLabel = isFloating,
            backspaceBoundsRoot = backspaceBoundsRoot,
            onDeleteReselectTarget = {
                tapHaptic()
                callbacks.onDeleteReselectTarget()
            },
            onSteerPointerChanged = onSteerPointerChanged,
            onHoneycombHoverCandidate = { idx -> callbacks.onPreviewCandidate(idx) },
            onHoneycombSelectCandidate = { idx ->
                tapHaptic()
                callbacks.onSelectCandidate(idx)
            },
            onHoneycombCancel = { callbacks.onCancelPreview() },
            onActivateHaptic = {
                if (hapticEnabled) {
                    VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
                }
            },
            onHoverTickHaptic = {
                if (hapticEnabled) {
                    VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                }
            },
            modifier = Modifier.matchParentSize(),
        )

        VoiceDictationOverlay(
            state = state,
            palette = palette,
            hapticEnabled = hapticEnabled,
            compact = isFloating,
            bottomClearance = if (isFloating) 0.dp else navBarBottomDp.coerceAtLeast(38.dp),
            onCancelZoneBoundsChanged = { bounds -> voiceCancelZoneBoundsRoot = bounds },
            onFinishAndSave = { callbacks.onVoiceFinishAndSave() },
            onCancel = { callbacks.onVoiceCancel() },
            modifier = Modifier.matchParentSize(),
        )
        }
    }
}

/**
 * Compact inline resize toolbar shown at the top of large-screen docked (non-floating) split mode
 * only while the user is actively adjusting size. Supports BOTH direct vertical drag anywhere on
 * the bar AND one-tap precision stepping for key height & split half width (center gap).
 */
@Composable
private fun DockedSplitResizeToolbar(
    layout: DockedSplitLayout,
    effectiveCenterGapDp: Float,
    screenWidthDp: Int,
    palette: KeyboardPalette,
    hapticEnabled: Boolean,
    onLayoutChanged: (DockedSplitLayout, Boolean) -> Unit,
    onDone: () -> Unit,
) {
    val view = LocalView.current
    val density = LocalDensity.current
    val latestLayout by rememberUpdatedState(layout)
    val latestScreenWidthDp by rememberUpdatedState(screenWidthDp)

    fun tick() {
        if (hapticEnabled) {
            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
        }
    }

    val dynamicMaxGap = (screenWidthDp.toFloat() - DockedSplitLayout.MIN_COMBINED_HALVES_DP)
        .coerceAtLeast(DockedSplitLayout.MIN_CENTER_GAP_DP)
        .coerceAtMost(DockedSplitLayout.MAX_CENTER_GAP_DP)
    val heightPct = (layout.heightScale * 100f).roundToInt()
    val widthPct = (((screenWidthDp.toFloat() - effectiveCenterGapDp) / screenWidthDp.coerceAtLeast(1).toFloat()) * 100f)
        .roundToInt()
        .coerceIn(40, 99)

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(36.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(palette.barBg)
            .border(
                width = 1.dp,
                color = palette.accentBg.copy(alpha = 0.45f),
                shape = RoundedCornerShape(10.dp),
            )
            .pointerInput(Unit) {
                var draft = latestLayout
                detectDragGestures(
                    onDragStart = {
                        draft = latestLayout.copy(
                            centerGapDp = latestLayout.resolveCenterGapDp(latestScreenWidthDp)
                        )
                    },
                    onDrag = { change, dragAmount ->
                        change.consume()
                        val dh = -dragAmount.y / with(density) { 210.dp.toPx() }
                        draft = draft.copy(
                            heightScale = (draft.heightScale + dh).coerceIn(
                                DockedSplitLayout.MIN_HEIGHT_SCALE,
                                DockedSplitLayout.MAX_HEIGHT_SCALE,
                            )
                        ).clamped()
                        onLayoutChanged(draft, false)
                    },
                    onDragEnd = { onLayoutChanged(draft, true) },
                    onDragCancel = { onLayoutChanged(draft, true) },
                )
            }
            .padding(horizontal = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        // Height controls: 高 − 100% +
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text(
                text = "高",
                color = palette.hintText,
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
            )
            ResizeStepChip(
                label = "−",
                enabled = layout.heightScale > DockedSplitLayout.MIN_HEIGHT_SCALE + 0.005f,
                palette = palette,
                onClick = {
                    tick()
                    onLayoutChanged(
                        layout.copy(heightScale = layout.heightScale - 0.06f).clamped(),
                        true,
                    )
                },
            )
            Text(
                text = "${heightPct}%",
                color = palette.keyText,
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier.width(34.dp),
                textAlign = TextAlign.Center,
            )
            ResizeStepChip(
                label = "+",
                enabled = layout.heightScale < DockedSplitLayout.MAX_HEIGHT_SCALE - 0.005f,
                palette = palette,
                onClick = {
                    tick()
                    onLayoutChanged(
                        layout.copy(heightScale = layout.heightScale + 0.06f).clamped(),
                        true,
                    )
                },
            )
        }

        // Width / split-gap controls: 宽 − 92% +
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text(
                text = "宽",
                color = palette.hintText,
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
            )
            ResizeStepChip(
                label = "−",
                enabled = effectiveCenterGapDp < dynamicMaxGap - 1f,
                palette = palette,
                onClick = {
                    tick()
                    val nextGap = (effectiveCenterGapDp + 24f).coerceIn(
                        DockedSplitLayout.MIN_CENTER_GAP_DP,
                        dynamicMaxGap,
                    )
                    onLayoutChanged(layout.copy(centerGapDp = nextGap).clamped(), true)
                },
            )
            Text(
                text = "${widthPct}%",
                color = palette.keyText,
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier.width(34.dp),
                textAlign = TextAlign.Center,
            )
            ResizeStepChip(
                label = "+",
                enabled = effectiveCenterGapDp > DockedSplitLayout.MIN_CENTER_GAP_DP + 1f,
                palette = palette,
                onClick = {
                    tick()
                    val nextGap = (effectiveCenterGapDp - 24f).coerceIn(
                        DockedSplitLayout.MIN_CENTER_GAP_DP,
                        dynamicMaxGap,
                    )
                    onLayoutChanged(layout.copy(centerGapDp = nextGap).clamped(), true)
                },
            )
        }

        // Reset + Done
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(7.dp))
                    .background(palette.chipBg)
                    .clickable {
                        tick()
                        onLayoutChanged(DockedSplitLayout.DEFAULT, true)
                    }
                    .padding(horizontal = 8.dp, vertical = 4.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "重置",
                    color = palette.keyText,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(7.dp))
                    .background(palette.accentBg)
                    .clickable(onClick = onDone)
                    .padding(horizontal = 10.dp, vertical = 4.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "完成",
                    color = palette.accentText,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
    }
}

@Composable
private fun ResizeStepChip(
    label: String,
    enabled: Boolean,
    palette: KeyboardPalette,
    onClick: () -> Unit,
) {
    Box(
        modifier = Modifier
            .width(26.dp)
            .height(24.dp)
            .clip(RoundedCornerShape(6.dp))
            .background(if (enabled) palette.chipBg else palette.chipBg.copy(alpha = 0.45f))
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = label,
            color = if (enabled) palette.keyText else palette.hintText.copy(alpha = 0.45f),
            fontSize = 13.sp,
            fontWeight = FontWeight.Bold,
        )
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
            .padding(vertical = if (height < 42.dp) 1.dp else 2.dp),
        contentAlignment = Alignment.Center,
    ) {
        val letterSp = when {
            height < 36.dp -> 15.sp
            height < 42.dp -> 17.sp
            else -> 19.sp
        }
        val hintSp = if (height < 38.dp) 8.sp else 9.sp
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            Text(
                text = letter,
                color = palette.keyText,
                fontSize = letterSp,
                lineHeight = (letterSp.value + 1f).sp,
                fontWeight = if (pressed) FontWeight.SemiBold else FontWeight.Normal,
            )
            if (hint != null) {
                Text(
                    text = hint,
                    color = palette.hintText,
                    fontSize = hintSp,
                    lineHeight = (hintSp.value + 1f).sp,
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
    hoveredSymbol: String? = null,
    onKeyBoundsChanged: (String, androidx.compose.ui.geometry.Rect) -> Unit = { _, _ -> },
    onPress: (String) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        leftKeys.forEach { sym ->
            val isHovered = hoveredSymbol == sym
            FuncKey(
                label = sym,
                bg = if (isHovered) palette.accentBg else palette.keyBg,
                fg = if (isHovered) palette.accentText else palette.keyText,
                height = keyHeight,
                modifier = Modifier
                    .weight(1f)
                    .onGloballyPositioned { onKeyBoundsChanged(sym, it.boundsInRoot()) },
                onClick = { onPress(sym) },
            )
        }
        if (isSplit) {
            Spacer(modifier = Modifier.width(centerGap))
        }
        rightKeys.forEach { sym ->
            val isHovered = hoveredSymbol == sym
            FuncKey(
                label = sym,
                bg = if (isHovered) palette.accentBg else palette.keyBg,
                fg = if (isHovered) palette.accentText else palette.keyText,
                height = keyHeight,
                modifier = Modifier
                    .weight(1f)
                    .onGloballyPositioned { onKeyBoundsChanged(sym, it.boundsInRoot()) },
                onClick = { onPress(sym) },
            )
        }
    }
}

internal fun findSymbolAtRootPoint(
    rootX: Float,
    rootY: Float,
    layer: KeyboardLayer,
    bounds: Map<Pair<KeyboardLayer, String>, androidx.compose.ui.geometry.Rect>,
    marginPx: Float = 6f,
): String? {
    var bestSym: String? = null
    var bestDistSq = Float.MAX_VALUE
    for ((key, rect) in bounds) {
        if (key.first != layer) continue
        if (rootX >= rect.left - marginPx &&
            rootX <= rect.right + marginPx &&
            rootY >= rect.top - marginPx &&
            rootY <= rect.bottom + marginPx
        ) {
            val cx = (rect.left + rect.right) * 0.5f
            val cy = (rect.top + rect.bottom) * 0.5f
            val dx = rootX - cx
            val dy = rootY - cy
            val distSq = dx * dx + dy * dy
            if (distSq < bestDistSq) {
                bestDistSq = distSq
                bestSym = key.second
            }
        }
    }
    return bestSym
}

/**
 * Shift key supporting all three rapid-input gestures:
 * 1. Quick tap: toggles Shift (`OFF <-> ON`).
 * 2. Chorded hold-and-tap: press DOWN switches to uppercase immediately; other finger types
 *    uppercase letters while held; releasing Shift returns to lowercase.
 * 3. Hold-and-glide: press DOWN on Shift, slide directly onto any letter key, and lift UP to
 *    commit that uppercase letter and immediately return to lowercase.
 */
@Composable
private fun HoldGlideShiftKey(
    shiftActive: Boolean,
    bg: Color,
    fg: Color,
    height: Dp,
    spatialModel: SpatialTouchModel,
    padOriginRoot: Offset,
    isSplit: Boolean,
    hapticEnabled: Boolean,
    onBoundsChanged: (androidx.compose.ui.geometry.Rect) -> Unit,
    onGlideHoverChanged: (String?) -> Unit,
    onHoldStart: () -> Unit,
    onCommitGlideLetter: (String, List<TouchKeyProb>, Float, Float) -> Unit,
    onHoldEnd: (committedByGlide: Boolean, slidOutside: Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val view = LocalView.current
    val density = LocalDensity.current
    val keyGapMarginPx = with(density) { 4.dp.toPx() }
    val latestPadOrigin by rememberUpdatedState(padOriginRoot)
    val latestIsSplit by rememberUpdatedState(isSplit)
    val latestHaptic by rememberUpdatedState(hapticEnabled)
    val latestOnHover by rememberUpdatedState(onGlideHoverChanged)
    val latestOnHoldStart by rememberUpdatedState(onHoldStart)
    val latestOnCommit by rememberUpdatedState(onCommitGlideLetter)
    val latestOnHoldEnd by rememberUpdatedState(onHoldEnd)
    var selfBoundsRoot by remember { mutableStateOf(androidx.compose.ui.geometry.Rect.Zero) }

    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(bg)
            .onGloballyPositioned { coords ->
                val rect = coords.boundsInRoot()
                selfBoundsRoot = rect
                onBoundsChanged(rect)
            }
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    down.consume()
                    val pointerId = down.id
                    latestOnHoldStart()

                    var hoveredKey: String? = null
                    var lastQueryX = 0f
                    var lastQueryY = 0f
                    var slidOutside = false
                    var completedUp = false

                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == pointerId }
                            if (change == null) {
                                if (event.changes.none { it.pressed }) break else continue
                            }
                            val rootPos = selfBoundsRoot.topLeft + change.position
                            val insideSelf = selfBoundsRoot.contains(rootPos)
                            if (!insideSelf) {
                                slidOutside = true
                            }
                            val queryX = rootPos.x - latestPadOrigin.x
                            val queryY = rootPos.y - latestPadOrigin.y
                            val candidate = if (insideSelf) {
                                null
                            } else {
                                spatialModel.findKeyAtPoint(queryX, queryY, marginPx = keyGapMarginPx)
                            }
                            if (candidate != hoveredKey) {
                                hoveredKey = candidate
                                latestOnHover(candidate)
                                if (candidate != null && latestHaptic) {
                                    VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                }
                            }
                            if (candidate != null) {
                                lastQueryX = queryX
                                lastQueryY = queryY
                            }
                            if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                change.consume()
                                completedUp = true
                                val commitKey = hoveredKey
                                latestOnHover(null)
                                if (commitKey != null) {
                                    val dist = spatialModel.classifyTouch(
                                        x = lastQueryX,
                                        y = lastQueryY,
                                        isSplit = latestIsSplit,
                                        uppercase = true,
                                    )
                                    val primary = commitKey.uppercase()
                                    val normalizedDist = if (dist.firstOrNull()?.key.equals(primary, ignoreCase = true)) {
                                        dist
                                    } else {
                                        listOf(TouchKeyProb(primary, 1.0))
                                    }
                                    latestOnCommit(primary, normalizedDist, lastQueryX, lastQueryY)
                                    latestOnHoldEnd(true, false)
                                } else {
                                    latestOnHoldEnd(false, slidOutside && !insideSelf)
                                }
                                break
                            }
                            change.consume()
                        }
                    } finally {
                        latestOnHover(null)
                        if (!completedUp) {
                            latestOnHoldEnd(false, true)
                        }
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = if (shiftActive) "⇧" else "↑",
            color = fg,
            fontSize = 15.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
    }
}

/**
 * Symbol toggle key (`?123` / `ABC` or `=\<` / `?123`) supporting:
 * 1. Quick tap: toggles between layers cleanly.
 * 2. Chorded hold-and-tap: pressing DOWN switches immediately to the target symbol layer so the
 *    other finger can tap symbols; releasing snaps right back to the original layer.
 * 3. Hold-and-glide: press DOWN, slide directly onto any symbol key, and lift UP to commit that
 *    symbol and snap immediately back to the original layer.
 */
@Composable
private fun HoldGlideSymbolToggleKey(
    label: String,
    currentLayer: KeyboardLayer,
    enableHoldGlide: Boolean,
    bg: Color,
    fg: Color,
    height: Dp,
    symbolKeyBoundsRoot: Map<Pair<KeyboardLayer, String>, androidx.compose.ui.geometry.Rect>,
    hapticEnabled: Boolean,
    onGlideHoverChanged: (String?) -> Unit,
    onTapFallback: () -> Unit,
    onHoldStart: () -> Unit,
    onCommitGlideSymbol: (String) -> Unit,
    onHoldEnd: (committedByGlide: Boolean, slidOutside: Boolean, stayedOnPageToggle: Boolean) -> Unit,
    modifier: Modifier = Modifier,
    pageToggleBoundsRoot: androidx.compose.ui.geometry.Rect? = null,
    onPageToggleGlideHoverChanged: (Boolean) -> Unit = {},
    onTogglePageDuringGlide: (() -> Unit)? = null,
) {
    val view = LocalView.current
    val density = LocalDensity.current
    val keyGapMarginPx = with(density) { 4.dp.toPx() }
    val latestLayer by rememberUpdatedState(currentLayer)
    val latestEnableHoldGlide by rememberUpdatedState(enableHoldGlide)
    val latestHaptic by rememberUpdatedState(hapticEnabled)
    val latestOnHover by rememberUpdatedState(onGlideHoverChanged)
    val latestOnTapFallback by rememberUpdatedState(onTapFallback)
    val latestOnHoldStart by rememberUpdatedState(onHoldStart)
    val latestOnCommit by rememberUpdatedState(onCommitGlideSymbol)
    val latestOnHoldEnd by rememberUpdatedState(onHoldEnd)
    val latestPageToggleBounds by rememberUpdatedState(pageToggleBoundsRoot)
    val latestOnPageToggleHover by rememberUpdatedState(onPageToggleGlideHoverChanged)
    val latestOnTogglePage by rememberUpdatedState(onTogglePageDuringGlide)
    var selfBoundsRoot by remember { mutableStateOf(androidx.compose.ui.geometry.Rect.Zero) }

    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(bg)
            .onGloballyPositioned { selfBoundsRoot = it.boundsInRoot() }
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    down.consume()
                    val pointerId = down.id
                    if (!latestEnableHoldGlide) {
                        // Returning from SYMBOLS -> ALPHA (or SYMBOLS_EXT -> SYMBOLS): simple tap
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == pointerId } ?: break
                            if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                change.consume()
                                val rootPos = selfBoundsRoot.topLeft + change.position
                                if (selfBoundsRoot.inflate(keyGapMarginPx * 3f).contains(rootPos)) {
                                    latestOnTapFallback()
                                }
                                break
                            }
                            change.consume()
                        }
                        return@awaitEachGesture
                    }

                    latestOnHoldStart()
                    var hoveredSym: String? = null
                    var inPageToggle = false
                    var slidOutside = false
                    var completedUp = false

                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == pointerId }
                            if (change == null) {
                                if (event.changes.none { it.pressed }) break else continue
                            }
                            val rootPos = selfBoundsRoot.topLeft + change.position
                            val insideSelf = selfBoundsRoot.contains(rootPos)
                            if (!insideSelf) {
                                slidOutside = true
                            }
                            val toggleRect = latestPageToggleBounds
                            val nowInPageToggle = !insideSelf &&
                                latestOnTogglePage != null &&
                                toggleRect != null &&
                                toggleRect.inflate(keyGapMarginPx).contains(rootPos)
                            if (nowInPageToggle != inPageToggle) {
                                inPageToggle = nowInPageToggle
                                latestOnPageToggleHover(nowInPageToggle)
                                if (nowInPageToggle) {
                                    if (hoveredSym != null) {
                                        hoveredSym = null
                                        latestOnHover(null)
                                    }
                                    if (latestHaptic) {
                                        VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                    }
                                    latestOnTogglePage?.invoke()
                                }
                            }
                            val candidate = if (insideSelf || nowInPageToggle) {
                                null
                            } else {
                                findSymbolAtRootPoint(
                                    rootX = rootPos.x,
                                    rootY = rootPos.y,
                                    layer = latestLayer,
                                    bounds = symbolKeyBoundsRoot,
                                    marginPx = keyGapMarginPx,
                                )
                            }
                            if (candidate != hoveredSym) {
                                hoveredSym = candidate
                                latestOnHover(candidate)
                                if (candidate != null && latestHaptic) {
                                    VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                }
                            }
                            if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                change.consume()
                                completedUp = true
                                val commitSym = hoveredSym
                                val liftedOnToggle = inPageToggle
                                latestOnHover(null)
                                latestOnPageToggleHover(false)
                                if (commitSym != null) {
                                    latestOnCommit(commitSym)
                                    latestOnHoldEnd(true, false, false)
                                } else {
                                    latestOnHoldEnd(false, slidOutside && !insideSelf, liftedOnToggle)
                                }
                                break
                            }
                            change.consume()
                        }
                    } finally {
                        latestOnHover(null)
                        latestOnPageToggleHover(false)
                        if (!completedUp) {
                            latestOnHoldEnd(false, true, false)
                        }
                    }
                }
            },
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
private fun PasteClipboardCornerIcon(
    color: Color,
    modifier: Modifier = Modifier,
) {
    Canvas(modifier = modifier.size(10.dp)) {
        val w = size.width
        val h = size.height
        val strokePx = 1.05.dp.toPx()
        // Clipboard body
        drawRoundRect(
            color = color,
            topLeft = Offset(w * 0.16f, h * 0.22f),
            size = Size(w * 0.68f, h * 0.72f),
            cornerRadius = CornerRadius(1.4.dp.toPx(), 1.4.dp.toPx()),
            style = Stroke(width = strokePx),
        )
        // Top clip tab
        drawRoundRect(
            color = color,
            topLeft = Offset(w * 0.34f, h * 0.08f),
            size = Size(w * 0.32f, h * 0.20f),
            cornerRadius = CornerRadius(0.8.dp.toPx(), 0.8.dp.toPx()),
        )
        // Subtle content lines inside clipboard
        drawLine(
            color = color,
            start = Offset(w * 0.32f, h * 0.50f),
            end = Offset(w * 0.68f, h * 0.50f),
            strokeWidth = strokePx * 0.85f,
            cap = StrokeCap.Round,
        )
        drawLine(
            color = color,
            start = Offset(w * 0.32f, h * 0.70f),
            end = Offset(w * 0.60f, h * 0.70f),
            strokeWidth = strokePx * 0.85f,
            cap = StrokeCap.Round,
        )
    }
}

@Composable
private fun VoiceMicCornerIcon(
    color: Color,
    modifier: Modifier = Modifier,
) {
    Canvas(modifier = modifier.size(10.dp)) {
        val w = size.width
        val h = size.height
        val strokePx = 1.05.dp.toPx()
        // Mic capsule head
        val capW = w * 0.34f
        val capH = h * 0.50f
        drawRoundRect(
            color = color,
            topLeft = Offset((w - capW) * 0.5f, h * 0.06f),
            size = Size(capW, capH),
            cornerRadius = CornerRadius(capW * 0.5f, capW * 0.5f),
        )
        // U-shaped cradle arc
        val arcW = w * 0.62f
        val arcH = h * 0.44f
        drawArc(
            color = color,
            startAngle = 0f,
            sweepAngle = 180f,
            useCenter = false,
            topLeft = Offset((w - arcW) * 0.5f, h * 0.28f),
            size = Size(arcW, arcH),
            style = Stroke(width = strokePx, cap = StrokeCap.Round),
        )
        // Stem and horizontal base
        drawLine(
            color = color,
            start = Offset(w * 0.5f, h * 0.72f),
            end = Offset(w * 0.5f, h * 0.90f),
            strokeWidth = strokePx,
            cap = StrokeCap.Round,
        )
        drawLine(
            color = color,
            start = Offset(w * 0.32f, h * 0.90f),
            end = Offset(w * 0.68f, h * 0.90f),
            strokeWidth = strokePx,
            cap = StrokeCap.Round,
        )
    }
}

/**
 * Symbol key supporting normal tap AND swipe-up quick action (e.g., `,` → Paste).
 */
@Composable
private fun SwipeUpActionKey(
    label: String,
    armedLabel: String,
    bg: Color,
    fg: Color,
    accentBg: Color,
    accentFg: Color,
    hintColor: Color,
    height: Dp,
    hapticEnabled: Boolean,
    onTap: () -> Unit,
    onSwipeUpAction: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val view = LocalView.current
    val density = LocalDensity.current
    val swipeUpThresholdPx = with(density) { 18.dp.toPx() }
    val latestOnTap by rememberUpdatedState(onTap)
    val latestOnSwipeUp by rememberUpdatedState(onSwipeUpAction)
    val latestHaptic by rememberUpdatedState(hapticEnabled)
    var actionArmed by remember { mutableStateOf(false) }

    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(if (actionArmed) accentBg else bg)
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    down.consume()
                    val pointerId = down.id
                    val startY = down.position.y
                    var armed = false
                    var cancelled = false
                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == pointerId } ?: break
                            val dy = change.position.y - startY
                            val nextArmed = dy <= -swipeUpThresholdPx
                            if (nextArmed != armed) {
                                armed = nextArmed
                                actionArmed = nextArmed
                                if (nextArmed && latestHaptic) {
                                    VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                }
                            }
                            if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                change.consume()
                                actionArmed = false
                                if (armed) {
                                    if (latestHaptic) {
                                        VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                                    }
                                    latestOnSwipeUp()
                                } else if (!cancelled) {
                                    latestOnTap()
                                }
                                break
                            }
                            change.consume()
                        }
                    } finally {
                        cancelled = true
                        actionArmed = false
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = if (actionArmed) armedLabel else label,
            color = if (actionArmed) accentFg else fg,
            fontSize = if (actionArmed) 11.5.sp else 15.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
        if (!actionArmed) {
            PasteClipboardCornerIcon(
                color = hintColor.copy(alpha = 0.68f),
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(top = 3.dp, end = 3.dp),
            )
        }
    }
}

/**
 * Period key supporting:
 * 1. Normal tap: inserts `.` / `。` / `>`.
 * 2. Swipe up (`>= 18dp`) & hold: immediately enters Push-to-Talk voice dictation with the unified
 *    [VoiceDictationOverlay]. Dragging into the Cancel zone and releasing cancels; releasing outside
 *    stops recording, runs on-device Gemini Nano rambling cleanup, and inserts text.
 * 3. Quick swipe up & release (`< 450ms` outside Cancel): locks into Hands-Free dictation using the
 *    EXACT same unified overlay until the user taps Save or Cancel.
 */
@Composable
private fun SwipeUpVoiceKey(
    label: String,
    bg: Color,
    fg: Color,
    accentBg: Color,
    accentFg: Color,
    hintColor: Color,
    height: Dp,
    hapticEnabled: Boolean,
    cancelZoneBoundsRoot: androidx.compose.ui.geometry.Rect?,
    onTap: (tapRootPos: Offset) -> Unit,
    onVoiceStart: () -> Unit,
    onVoiceCancelHoverChanged: (Boolean) -> Unit,
    onVoiceRelease: (heldDurationMs: Long, inCancelZone: Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val view = LocalView.current
    val density = LocalDensity.current
    val swipeUpThresholdPx = with(density) { 18.dp.toPx() }
    val cancelSlackPx = with(density) { 16.dp.toPx() }
    val latestOnTap by rememberUpdatedState(onTap)
    val latestOnVoiceStart by rememberUpdatedState(onVoiceStart)
    val latestOnCancelHover by rememberUpdatedState(onVoiceCancelHoverChanged)
    val latestOnVoiceRelease by rememberUpdatedState(onVoiceRelease)
    val latestHaptic by rememberUpdatedState(hapticEnabled)
    val latestCancelBounds by rememberUpdatedState(cancelZoneBoundsRoot)
    var keyRootOrigin by remember { mutableStateOf(Offset.Zero) }
    val latestKeyRootOrigin by rememberUpdatedState(keyRootOrigin)
    var voiceArmed by remember { mutableStateOf(false) }

    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(if (voiceArmed) accentBg else bg)
            .onGloballyPositioned { coords ->
                keyRootOrigin = coords.positionInRoot()
            }
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    down.consume()
                    val pointerId = down.id
                    val startY = down.position.y
                    var voiceStarted = false
                    var voiceStartedAtMs = 0L
                    var inCancelZone = false
                    var completed = false
                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == pointerId } ?: break
                            val dy = change.position.y - startY

                            if (!voiceStarted && dy <= -swipeUpThresholdPx) {
                                voiceStarted = true
                                voiceArmed = true
                                voiceStartedAtMs = SystemClock.uptimeMillis()
                                VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                latestOnVoiceStart()
                            }

                            if (voiceStarted) {
                                val fingerRoot = latestKeyRootOrigin + change.position
                                val cancelRect = latestCancelBounds
                                val nextInCancel = if (cancelRect != null) {
                                    // Generous hit area: inside Cancel button (+16dp halo) or anywhere above it in left column
                                    val expanded = cancelRect.inflate(cancelSlackPx)
                                    expanded.contains(fingerRoot) ||
                                        (fingerRoot.x <= cancelRect.right + cancelSlackPx &&
                                            fingerRoot.y <= cancelRect.bottom + cancelSlackPx)
                                } else {
                                    false
                                }
                                if (nextInCancel != inCancelZone) {
                                    inCancelZone = nextInCancel
                                    VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                    latestOnCancelHover(inCancelZone)
                                }
                            }

                            if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                change.consume()
                                completed = true
                                voiceArmed = false
                                if (voiceStarted) {
                                    val heldMs = (SystemClock.uptimeMillis() - voiceStartedAtMs).coerceAtLeast(0L)
                                    VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.KEY_TAP)
                                    latestOnVoiceRelease(heldMs, inCancelZone)
                                } else {
                                    latestOnTap(latestKeyRootOrigin + change.position)
                                }
                                break
                            }
                            change.consume()
                        }
                    } finally {
                        voiceArmed = false
                        if (voiceStarted && !completed) {
                            latestOnVoiceRelease(0L, true)
                        }
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = if (voiceArmed) "语音" else label,
            color = if (voiceArmed) accentFg else fg,
            fontSize = if (voiceArmed) 11.5.sp else 15.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
        if (!voiceArmed) {
            VoiceMicCornerIcon(
                color = hintColor.copy(alpha = 0.68f),
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(top = 3.dp, end = 3.dp),
            )
        }
    }
}

/**
 * Unified Voice Dictation overlay shared identically across BOTH Push-to-Talk (hold `.` swipe-up)
 * and Hands-Free Locked (quick `.` swipe-up & release) modes.
 *
 * Rendered over the keyboard so [SwipeUpVoiceKey] stays mounted for the entire Push-to-Talk drag.
 */
@Composable
private fun VoiceDictationOverlay(
    state: KeyboardUiState,
    palette: KeyboardPalette,
    hapticEnabled: Boolean,
    compact: Boolean,
    bottomClearance: Dp = 0.dp,
    onCancelZoneBoundsChanged: (androidx.compose.ui.geometry.Rect?) -> Unit,
    onFinishAndSave: () -> Unit,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier,
) {
    if (state.voiceStage == VoiceDictationStage.IDLE) return

    val view = LocalView.current
    val isPtt = state.voiceStage == VoiceDictationStage.LISTENING_PTT
    val isLocked = state.voiceStage == VoiceDictationStage.LISTENING_LOCKED
    val isProcessing = state.voiceStage == VoiceDictationStage.PROCESSING
    val cancelHovered = isPtt && state.voiceCancelHovered

    val cancelActiveRed = Color(0xFFD93025)
    val cancelBg = when {
        cancelHovered -> cancelActiveRed
        else -> cancelActiveRed.copy(alpha = 0.16f)
    }
    val cancelFg = when {
        cancelHovered -> Color.White
        else -> cancelActiveRed
    }
    val saveBg = when {
        cancelHovered -> palette.funcKeyBg.copy(alpha = 0.65f)
        isProcessing -> palette.accentBg.copy(alpha = 0.72f)
        else -> palette.accentBg
    }
    val saveFg = when {
        cancelHovered -> palette.hintText
        else -> palette.accentText
    }

    Box(
        modifier = modifier
            .background(palette.bg.copy(alpha = 0.96f))
            .then(
                if (!isPtt) {
                    Modifier.pointerInput(Unit) {
                        // Absorb stray background taps in locked/processing mode so underlying keys never fire
                        awaitEachGesture {
                            awaitFirstDown(requireUnconsumed = false).consume()
                        }
                    }
                } else {
                    Modifier
                }
            )
            .padding(
                start = if (compact) 10.dp else 14.dp,
                end = if (compact) 10.dp else 14.dp,
                top = if (compact) 8.dp else 12.dp,
                bottom = (if (compact) 8.dp else 10.dp) + bottomClearance,
            ),
    ) {
        Column(
            modifier = Modifier.fillMaxSize(),
            verticalArrangement = Arrangement.spacedBy(if (compact) 8.dp else 10.dp),
        ) {
            // Compact top bar: pulsing mic dot + reactive 5-bar waveform + concise status + model badge
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    val dotColor = when {
                        cancelHovered -> cancelActiveRed
                        isProcessing -> palette.accentBg
                        else -> Color(0xFFE53935)
                    }
                    Box(
                        modifier = Modifier
                            .size(9.dp)
                            .clip(CircleShape)
                            .background(dotColor),
                    )
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(2.5.dp),
                    ) {
                        val level = if (isProcessing) 0.35f else state.voiceAudioLevel.coerceIn(0.08f, 1f)
                        val weights = floatArrayOf(0.55f, 0.95f, 1.0f, 0.85f, 0.5f)
                        for (w in weights) {
                            val barH = (5f + 13f * level * w).dp
                            Box(
                                modifier = Modifier
                                    .width(3.dp)
                                    .height(barH)
                                    .clip(RoundedCornerShape(2.dp))
                                    .background(
                                        if (cancelHovered) cancelActiveRed.copy(alpha = 0.7f) else palette.accentBg
                                    ),
                            )
                        }
                    }
                    val statusText = when {
                        cancelHovered -> "松手取消语音输入"
                        isProcessing -> "✦ 智能整理标点中..."
                        isPtt -> "正在聆听 · 中英混说"
                        else -> "自由听写中 · 中英混说"
                    }
                    Text(
                        text = statusText,
                        color = if (cancelHovered) cancelActiveRed else palette.keyText,
                        fontSize = if (compact) 12.sp else 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                if (state.voiceNanoReady || state.voiceStatusHint.isNotEmpty()) {
                    val badge = state.voiceStatusHint.ifBlank { "✦ Qwen 整理" }
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(8.dp))
                            .background(palette.accentBg.copy(alpha = 0.14f))
                            .padding(horizontal = 7.dp, vertical = 2.dp),
                    ) {
                        Text(
                            text = badge,
                            color = palette.accentBg,
                            fontSize = 10.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                        )
                    }
                }
            }

            // Two GIANT full-height action cards filling the entire keyboard area (no middle preview box!)
            // IDENTICAL layout across Push-to-Talk AND Hands-Free Locked modes!
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                horizontalArrangement = Arrangement.spacedBy(if (compact) 10.dp else 12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                // Left giant zone: Cancel drop-target (PTT) / Cancel button (Locked)
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxSize()
                        .clip(RoundedCornerShape(16.dp))
                        .background(cancelBg)
                        .border(
                            width = if (cancelHovered) 2.dp else 1.2.dp,
                            color = cancelActiveRed.copy(alpha = if (cancelHovered) 0.95f else 0.45f),
                            shape = RoundedCornerShape(16.dp),
                        )
                        .onGloballyPositioned { coords ->
                            onCancelZoneBoundsChanged(coords.boundsInRoot())
                        }
                        .clickable(enabled = !isPtt) {
                            VoidKeyHaptics.emit(view, hapticEnabled, VoidKeyHaptics.Kind.KEY_TAP)
                            onCancel()
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.padding(horizontal = 10.dp),
                    ) {
                        Text(
                            text = "✕",
                            color = cancelFg,
                            fontSize = if (compact) 24.sp else 30.sp,
                            fontWeight = FontWeight.Bold,
                        )
                        Text(
                            text = when {
                                cancelHovered -> "松手取消"
                                isPtt -> "滑到此处取消"
                                else -> "结束并取消"
                            },
                            color = cancelFg,
                            fontSize = if (compact) 13.5.sp else 15.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            textAlign = TextAlign.Center,
                            maxLines = 2,
                        )
                    }
                }

                // Right giant zone: Finish & Save indicator (PTT) / Finish & Save button (Locked)
                Box(
                    modifier = Modifier
                        .weight(1.2f)
                        .fillMaxSize()
                        .clip(RoundedCornerShape(16.dp))
                        .background(saveBg)
                        .clickable(enabled = isLocked) {
                            VoidKeyHaptics.emit(view, hapticEnabled, VoidKeyHaptics.Kind.KEY_TAP)
                            onFinishAndSave()
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.padding(horizontal = 10.dp),
                    ) {
                        Text(
                            text = if (isProcessing) "✦" else "✓",
                            color = saveFg,
                            fontSize = if (compact) 24.sp else 30.sp,
                            fontWeight = FontWeight.Bold,
                        )
                        Text(
                            text = when {
                                isProcessing -> "智能整理中..."
                                isPtt -> "松手结束并保存"
                                else -> "结束并保存"
                            },
                            color = saveFg,
                            fontSize = if (compact) 13.5.sp else 15.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            textAlign = TextAlign.Center,
                            maxLines = 2,
                        )
                    }
                }
            }
        }
    }
}

/**
 * Interactive 2D mouse-pointer trackpad pad for adjusting either the LEFT (`selectionStart`)
 * or RIGHT (`selectionEnd`) boundary of the current text selection with the exact same
 * virtual cursor, speed acceleration, edge auto-glide, and live selection highlight as the
 * Spacebar trackpad (falling back cleanly to relative stepping in coordinate-less editors).
 */
@Composable
private fun SelectionEdgeScrubPad(
    isLeftEdge: Boolean,
    selectedCharCount: Int,
    height: Dp,
    rootWidthPx: Float,
    rootHeightPx: Float,
    directCursorSlideMode: Boolean,
    onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit,
    palette: KeyboardPalette,
    hapticEnabled: Boolean,
    onDirectStep: (dxChars: Int, dyLines: Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val view = LocalView.current
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val stepXPx = with(density) { 12.dp.toPx() }
    val stepYPx = with(density) { 26.dp.toPx() }
    val accelRefPx = with(density) { 10.dp.toPx() }
    val horizEdgeZonePx = with(density) { 44.dp.toPx() }
    val topEdgeMinPx = with(density) { 48.dp.toPx() }
    val bottomEdgeMinPx = with(density) { 42.dp.toPx() }
    val edgeGlidePxPerTick = with(density) { 5.8.dp.toPx() }

    val edgeMode = if (isLeftEdge) {
        TrackpadInteractionMode.SELECT_LEFT_EDGE
    } else {
        TrackpadInteractionMode.SELECT_RIGHT_EDGE
    }
    val latestRootW by rememberUpdatedState(rootWidthPx)
    val latestRootH by rememberUpdatedState(rootHeightPx)
    val latestDirectMode by rememberUpdatedState(directCursorSlideMode)
    val latestOnTrackpadPointer by rememberUpdatedState(onTrackpadPointerChanged)
    val latestOnDirectStep by rememberUpdatedState(onDirectStep)
    val latestHaptic by rememberUpdatedState(hapticEnabled)
    var padBoundsRoot by remember { mutableStateOf(androidx.compose.ui.geometry.Rect.Zero) }
    var scrubbing by remember { mutableStateOf(false) }

    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(8.dp))
            .background(
                if (scrubbing) {
                    palette.accentBg.copy(alpha = 0.28f)
                } else {
                    palette.funcKeyBg
                }
            )
            .border(
                width = if (scrubbing) 1.5.dp else 1.dp,
                color = if (scrubbing) palette.accentBg else palette.hintText.copy(alpha = 0.25f),
                shape = RoundedCornerShape(8.dp),
            )
            .onGloballyPositioned { padBoundsRoot = it.boundsInRoot() }
            .pointerInput(isLeftEdge) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    down.consume()
                    val pointerId = down.id
                    val lockedOrig = padBoundsRoot.topLeft
                    var lastPos = down.position
                    var curFingerRoot = Offset(lockedOrig.x + down.position.x, lockedOrig.y + down.position.y)
                    scrubbing = true
                    if (latestHaptic) {
                        VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                    }

                    if (latestDirectMode) {
                        // Coordinate-less fallback (e.g. Antigravity): smooth relative char/line stepping
                        val accum = DirectCursorSlideAccumulator(stepXPx = stepXPx, stepYPx = stepYPx)
                        try {
                            while (true) {
                                val event = awaitPointerEvent()
                                val change = event.changes.firstOrNull { it.id == pointerId } ?: break
                                val delta = change.position - lastPos
                                lastPos = change.position
                                val (dx, dy) = accum.accumulate(delta.x, delta.y)
                                if (dx != 0 || dy != 0) {
                                    if (latestHaptic) {
                                        VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                    }
                                    latestOnDirectStep(dx, dy)
                                }
                                if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                    change.consume()
                                    break
                                }
                                change.consume()
                            }
                        } finally {
                            scrubbing = false
                        }
                        return@awaitEachGesture
                    }

                    // Full 2D Mouse-Pointer Trackpad feel (same acceleration & edge-glide as Spacebar trackpad!)
                    var releasedCleanly = false
                    latestOnTrackpadPointer(true, curFingerRoot, Offset.Zero, edgeMode)
                    val edgeGlideJob = scope.launch {
                        while (true) {
                            delay(16)
                            val rw = latestRootW
                            val rh = latestRootH
                            if (rw <= 0f || rh <= 0f) continue
                            val (edgeDx, edgeDy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
                                fingerRootX = curFingerRoot.x,
                                fingerRootY = curFingerRoot.y,
                                screenWidthPx = rw,
                                screenHeightPx = rh,
                                edgeZonePx = horizEdgeZonePx,
                                maxStepPerTickPx = edgeGlidePxPerTick,
                                topEdgeY = topEdgeMinPx,
                                bottomEdgeY = rh - bottomEdgeMinPx,
                            )
                            if (edgeDx != 0f || edgeDy != 0f) {
                                latestOnTrackpadPointer(true, curFingerRoot, Offset(edgeDx, edgeDy), edgeMode)
                            }
                        }
                    }
                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == pointerId } ?: break
                            if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                change.consume()
                                curFingerRoot = Offset(
                                    lockedOrig.x + change.position.x,
                                    lockedOrig.y + change.position.y,
                                )
                                releasedCleanly = true
                                latestOnTrackpadPointer(false, curFingerRoot, Offset.Zero, edgeMode)
                                break
                            }
                            val pos = change.position
                            curFingerRoot = Offset(lockedOrig.x + pos.x, lockedOrig.y + pos.y)
                            val dxPx = pos.x - lastPos.x
                            val dyPx = pos.y - lastPos.y
                            lastPos = pos
                            val stepSpeed = kotlin.math.hypot(dxPx.toDouble(), dyPx.toDouble()).toFloat()
                            val accel = (1f + (stepSpeed / (accelRefPx * 1.15f)).coerceIn(0f, 1.25f))
                            latestOnTrackpadPointer(
                                true,
                                curFingerRoot,
                                Offset(dxPx * accel, dyPx * accel),
                                edgeMode,
                            )
                            change.consume()
                        }
                    } finally {
                        edgeGlideJob.cancel()
                        if (!releasedCleanly) {
                            latestOnTrackpadPointer(false, null, Offset.Zero, edgeMode)
                        }
                        scrubbing = false
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        val label = when {
            scrubbing && isLeftEdge -> "◀ 鼠标调左端 · ${selectedCharCount}字 ▶"
            scrubbing -> "◀ 鼠标调右端 · ${selectedCharCount}字 ▶"
            isLeftEdge -> "◀ 鼠标调左端 ▶"
            else -> "◀ 鼠标调右端 ▶"
        }
        Text(
            text = label,
            color = if (scrubbing) palette.accentBg else palette.keyText,
            fontSize = 12.5.sp,
            fontWeight = FontWeight.SemiBold,
            maxLines = 1,
        )
    }
}

/**
 * 4-row Selection Edit Mode keyboard (exact same height as normal 4-row keyboard — zero jump!):
 * - Row 1: 复制 · 剪切 · 删除 · 取消选取
 * - Row 2: ASCII brackets & quotes wrap `()`, `[]`, `{}`, `<>`, `''`, `""`, `` `` ``
 * - Row 3: 强制中文 · 强制英文 + Chinese brackets & quotes wrap `（）`, `【】`, `《》`, `“”`, `「」`
 * - Row 4: Left-edge & Right-edge 2D mouse-pointer selection trackpad handles
 */
@Composable
private fun SelectionEditKeyboardPanel(
    selectedCharCount: Int,
    isSplit: Boolean,
    centerGap: Dp,
    keyHeight: Dp,
    rowGap: Dp,
    rootWidthPx: Float,
    rootHeightPx: Float,
    directCursorSlideMode: Boolean,
    onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit,
    palette: KeyboardPalette,
    hapticEnabled: Boolean,
    callbacks: KeyboardCallbacks,
) {
    val view = LocalView.current
    val dark = palette.isDark
    val destructiveBg = if (dark) Color(0xFF4C1D24) else Color(0xFFFEE2E2)
    val destructiveFg = if (dark) Color(0xFFFCA5A5) else Color(0xFFB91C1C)
    val forceBg = if (dark) Color(0xFF1E3A5F) else Color(0xFFDBEAFE)
    val forceFg = if (dark) Color(0xFF93C5FD) else Color(0xFF1D4ED8)

    fun tapHaptic() {
        if (hapticEnabled) {
            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
        }
    }

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(rowGap),
    ) {
        // Row 1: Core clipboard & cancel actions (Delete lives at bottom-right corner for muscle memory)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            FuncKey(
                label = "复制",
                bg = palette.accentBg,
                fg = palette.accentText,
                height = keyHeight,
                modifier = Modifier.weight(1f),
                onClick = {
                    tapHaptic()
                    callbacks.onCopySelection()
                },
            )
            FuncKey(
                label = "剪切",
                bg = palette.keyBg,
                fg = palette.keyText,
                height = keyHeight,
                modifier = Modifier.weight(1f),
                onClick = {
                    tapHaptic()
                    callbacks.onCutSelection()
                },
            )
            if (isSplit) {
                Spacer(modifier = Modifier.width(centerGap))
            }
            FuncKey(
                label = "取消选取",
                bg = palette.funcKeyBg,
                fg = palette.keyText,
                height = keyHeight,
                modifier = Modifier.weight(if (isSplit) 2f else 1.25f),
                onClick = {
                    tapHaptic()
                    callbacks.onCancelSelection()
                },
            )
        }

        // Row 2: ASCII brackets & quotes wrap
        val asciiWraps = listOf(
            "( )" to ("(" to ")"),
            "[ ]" to ("[" to "]"),
            "{ }" to ("{" to "}"),
            "< >" to ("<" to ">"),
            "' '" to ("'" to "'"),
            "\" \"" to ("\"" to "\""),
            "` `" to ("`" to "`"),
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            asciiWraps.subList(0, 4).forEach { (lbl, pair) ->
                FuncKey(
                    label = lbl,
                    bg = palette.keyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(1f),
                    onClick = {
                        tapHaptic()
                        callbacks.onWrapSelection(pair.first, pair.second)
                    },
                )
            }
            if (isSplit) {
                Spacer(modifier = Modifier.width(centerGap))
            }
            asciiWraps.subList(4, 7).forEach { (lbl, pair) ->
                FuncKey(
                    label = lbl,
                    bg = palette.keyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(1f),
                    onClick = {
                        tapHaptic()
                        callbacks.onWrapSelection(pair.first, pair.second)
                    },
                )
            }
        }

        // Row 3: Force ZH / EN re-interpretation + Chinese brackets/quotes wrap
        val zhWraps = listOf(
            "（）" to ("（" to "）"),
            "【】" to ("【" to "】"),
            "《》" to ("《" to "》"),
            "“”" to ("“" to "”"),
            "「」" to ("「" to "」"),
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            FuncKey(
                label = "转中文",
                bg = forceBg,
                fg = forceFg,
                height = keyHeight,
                modifier = Modifier.weight(1.35f),
                onClick = {
                    tapHaptic()
                    callbacks.onForceReinterpretSelection("zh")
                },
            )
            FuncKey(
                label = "转英文",
                bg = forceBg,
                fg = forceFg,
                height = keyHeight,
                modifier = Modifier.weight(1.35f),
                onClick = {
                    tapHaptic()
                    callbacks.onForceReinterpretSelection("en")
                },
            )
            if (isSplit) {
                Spacer(modifier = Modifier.width(centerGap))
            }
            zhWraps.forEach { (lbl, pair) ->
                FuncKey(
                    label = lbl,
                    bg = palette.keyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    modifier = Modifier.weight(0.95f),
                    onClick = {
                        tapHaptic()
                        callbacks.onWrapSelection(pair.first, pair.second)
                    },
                )
            }
        }

        // Row 4: Left-edge & Right-edge 2D mouse-pointer scrub handles + Delete at bottom-right corner
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            SelectionEdgeScrubPad(
                isLeftEdge = true,
                selectedCharCount = selectedCharCount,
                height = keyHeight,
                rootWidthPx = rootWidthPx,
                rootHeightPx = rootHeightPx,
                directCursorSlideMode = directCursorSlideMode,
                onTrackpadPointerChanged = onTrackpadPointerChanged,
                palette = palette,
                hapticEnabled = hapticEnabled,
                onDirectStep = { dx, dy -> callbacks.onAdjustSelectionEdge(true, dx, dy) },
                modifier = Modifier.weight(if (isSplit) 2f else 1.15f),
            )
            if (isSplit) {
                Spacer(modifier = Modifier.width(centerGap))
            }
            SelectionEdgeScrubPad(
                isLeftEdge = false,
                selectedCharCount = selectedCharCount,
                height = keyHeight,
                rootWidthPx = rootWidthPx,
                rootHeightPx = rootHeightPx,
                directCursorSlideMode = directCursorSlideMode,
                onTrackpadPointerChanged = onTrackpadPointerChanged,
                palette = palette,
                hapticEnabled = hapticEnabled,
                onDirectStep = { dx, dy -> callbacks.onAdjustSelectionEdge(false, dx, dy) },
                modifier = Modifier.weight(1.15f),
            )
            FuncKey(
                label = "⌫ 删除",
                bg = destructiveBg,
                fg = destructiveFg,
                height = keyHeight,
                modifier = Modifier.weight(0.85f),
                onClick = {
                    tapHaptic()
                    callbacks.onDeleteSelection()
                },
            )
        }
    }
}

@Composable
private fun SplitHalfSelectionEditContent(
    isLeftHalf: Boolean,
    selectedCharCount: Int,
    keyHeight: Dp,
    rowGap: Dp,
    rootWidthPx: Float,
    rootHeightPx: Float,
    directCursorSlideMode: Boolean,
    onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit,
    palette: KeyboardPalette,
    hapticEnabled: Boolean,
    callbacks: KeyboardCallbacks,
) {
    val view = LocalView.current
    val dark = palette.isDark
    val destructiveBg = if (dark) Color(0xFF4C1D24) else Color(0xFFFEE2E2)
    val destructiveFg = if (dark) Color(0xFFFCA5A5) else Color(0xFFB91C1C)
    val forceBg = if (dark) Color(0xFF1E3A5F) else Color(0xFFDBEAFE)
    val forceFg = if (dark) Color(0xFF93C5FD) else Color(0xFF1D4ED8)

    fun tapHaptic() {
        if (hapticEnabled) {
            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
        }
    }

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(rowGap),
    ) {
        if (isLeftHalf) {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                FuncKey("复制", palette.accentBg, palette.accentText, keyHeight, Modifier.weight(1f)) {
                    tapHaptic(); callbacks.onCopySelection()
                }
                FuncKey("剪切", palette.keyBg, palette.keyText, keyHeight, Modifier.weight(1f)) {
                    tapHaptic(); callbacks.onCutSelection()
                }
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                listOf("( )" to ("(" to ")"), "[ ]" to ("[" to "]"), "{ }" to ("{" to "}"), "< >" to ("<" to ">")).forEach { (lbl, pair) ->
                    FuncKey(lbl, palette.keyBg, palette.keyText, keyHeight, Modifier.weight(1f)) {
                        tapHaptic(); callbacks.onWrapSelection(pair.first, pair.second)
                    }
                }
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                FuncKey("转中文", forceBg, forceFg, keyHeight, Modifier.weight(1.4f)) {
                    tapHaptic(); callbacks.onForceReinterpretSelection("zh")
                }
                FuncKey("（）", palette.keyBg, palette.keyText, keyHeight, Modifier.weight(1f)) {
                    tapHaptic(); callbacks.onWrapSelection("（", "）")
                }
                FuncKey("【】", palette.keyBg, palette.keyText, keyHeight, Modifier.weight(1f)) {
                    tapHaptic(); callbacks.onWrapSelection("【", "】")
                }
            }
            SelectionEdgeScrubPad(
                isLeftEdge = true,
                selectedCharCount = selectedCharCount,
                height = keyHeight,
                rootWidthPx = rootWidthPx,
                rootHeightPx = rootHeightPx,
                directCursorSlideMode = directCursorSlideMode,
                onTrackpadPointerChanged = onTrackpadPointerChanged,
                palette = palette,
                hapticEnabled = hapticEnabled,
                onDirectStep = { dx, dy -> callbacks.onAdjustSelectionEdge(true, dx, dy) },
                modifier = Modifier.fillMaxWidth(),
            )
        } else {
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                FuncKey("取消选取", palette.funcKeyBg, palette.keyText, keyHeight, Modifier.weight(1f)) {
                    tapHaptic(); callbacks.onCancelSelection()
                }
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                listOf("' '" to ("'" to "'"), "\" \"" to ("\"" to "\""), "` `" to ("`" to "`"), "「」" to ("「" to "」")).forEach { (lbl, pair) ->
                    FuncKey(lbl, palette.keyBg, palette.keyText, keyHeight, Modifier.weight(1f)) {
                        tapHaptic(); callbacks.onWrapSelection(pair.first, pair.second)
                    }
                }
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(3.dp)) {
                FuncKey("转英文", forceBg, forceFg, keyHeight, Modifier.weight(1.4f)) {
                    tapHaptic(); callbacks.onForceReinterpretSelection("en")
                }
                FuncKey("《》", palette.keyBg, palette.keyText, keyHeight, Modifier.weight(1f)) {
                    tapHaptic(); callbacks.onWrapSelection("《", "》")
                }
                FuncKey("“”", palette.keyBg, palette.keyText, keyHeight, Modifier.weight(1f)) {
                    tapHaptic(); callbacks.onWrapSelection("“", "”")
                }
            }
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                SelectionEdgeScrubPad(
                    isLeftEdge = false,
                    selectedCharCount = selectedCharCount,
                    height = keyHeight,
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    directCursorSlideMode = directCursorSlideMode,
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    palette = palette,
                    hapticEnabled = hapticEnabled,
                    onDirectStep = { dx, dy -> callbacks.onAdjustSelectionEdge(false, dx, dy) },
                    modifier = Modifier.weight(1.35f),
                )
                FuncKey("⌫ 删除", destructiveBg, destructiveFg, keyHeight, Modifier.weight(0.85f)) {
                    tapHaptic(); callbacks.onDeleteSelection()
                }
            }
        }
    }
}

@Composable
private fun RepeatingBackspaceKey(
    height: Dp,
    palette: KeyboardPalette,
    modifier: Modifier = Modifier,
    rootWidthPx: Float = 0f,
    rootHeightPx: Float = 0f,
    directCursorSlideMode: Boolean = false,
    onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit = { _, _, _, _ -> },
    onRelativeSelectStart: () -> Unit = {},
    onRelativeSelectStep: (dx: Int, dy: Int) -> Unit = { _, _ -> },
    onRelativeSelectCommit: (commit: Boolean) -> Unit = {},
    onActivateHaptic: () -> Unit = {},
    onStep: (isRepeat: Boolean) -> Unit,
) {
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val dragActivatePx = with(density) { 10.dp.toPx() }
    val accelRefPx = with(density) { 10.dp.toPx() }
    val horizEdgeZonePx = with(density) { 44.dp.toPx() }
    val topEdgeMinPx = with(density) { 48.dp.toPx() }
    val bottomEdgeMinPx = with(density) { 42.dp.toPx() }
    val edgeGlidePxPerTick = with(density) { 5.8.dp.toPx() }
    val directStepXPx = with(density) { 11.dp.toPx() }
    val directStepYPx = with(density) { 26.dp.toPx() }

    val latestRootW by rememberUpdatedState(rootWidthPx)
    val latestRootH by rememberUpdatedState(rootHeightPx)
    val latestDirectMode by rememberUpdatedState(directCursorSlideMode)
    val latestOnTrackpadPointer by rememberUpdatedState(onTrackpadPointerChanged)
    val latestOnRelStart by rememberUpdatedState(onRelativeSelectStart)
    val latestOnRelStep by rememberUpdatedState(onRelativeSelectStep)
    val latestOnRelCommit by rememberUpdatedState(onRelativeSelectCommit)
    val latestOnActivateHaptic by rememberUpdatedState(onActivateHaptic)
    val latestOnStep by rememberUpdatedState(onStep)

    var bsBoundsRoot by remember { mutableStateOf(androidx.compose.ui.geometry.Rect.Zero) }
    var deleteTrackpadActive by remember { mutableStateOf(false) }
    val deleteTint = if (palette.isDark) Color(0xFFEF4444) else Color(0xFFDC2626)

    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(
                if (deleteTrackpadActive) deleteTint.copy(alpha = 0.24f) else palette.funcKeyBg
            )
            .onGloballyPositioned { coords ->
                bsBoundsRoot = coords.boundsInRoot()
            }
            .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    var inDeleteTrackpad = false
                    var repeatStarted = false
                    var releasedCleanly = false
                    var lastPos = down.position
                    var curFingerRoot = Offset(
                        bsBoundsRoot.left + down.position.x,
                        bsBoundsRoot.top + down.position.y,
                    )
                    val directAccum = DirectCursorSlideAccumulator(
                        stepXPx = directStepXPx,
                        stepYPx = directStepYPx,
                    )

                    // Do NOT delete anything on ACTION_DOWN so pressing and sliding to select a
                    // delete range is 100% non-destructive until the user lifts their finger!
                    val repeatJob = scope.launch {
                        delay(460)
                        if (!inDeleteTrackpad) {
                            repeatStarted = true
                            latestOnStep(false)
                            delay(80)
                            while (true) {
                                latestOnStep(true)
                                delay(65)
                            }
                        }
                    }

                    val edgeGlideJob = scope.launch {
                        while (true) {
                            delay(if (latestDirectMode) 95L else 16L)
                            if (!inDeleteTrackpad) continue
                            val rw = latestRootW
                            val rh = latestRootH
                            if (rw <= 0f || rh <= 0f) continue
                            if (latestDirectMode) {
                                val edx = when {
                                    curFingerRoot.x < horizEdgeZonePx -> -1
                                    curFingerRoot.x > rw - horizEdgeZonePx -> 1
                                    else -> 0
                                }
                                val edy = when {
                                    curFingerRoot.y < topEdgeMinPx -> -1
                                    curFingerRoot.y > rh - bottomEdgeMinPx -> 1
                                    else -> 0
                                }
                                if (edx != 0 || edy != 0) {
                                    latestOnRelStep(edx, edy)
                                }
                            } else {
                                val (edgeDx, edgeDy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
                                    fingerRootX = curFingerRoot.x,
                                    fingerRootY = curFingerRoot.y,
                                    screenWidthPx = rw,
                                    screenHeightPx = rh,
                                    edgeZonePx = horizEdgeZonePx,
                                    maxStepPerTickPx = edgeGlidePxPerTick,
                                    topEdgeY = topEdgeMinPx,
                                    bottomEdgeY = rh - bottomEdgeMinPx,
                                )
                                if (edgeDx != 0f || edgeDy != 0f) {
                                    latestOnTrackpadPointer(
                                        true,
                                        curFingerRoot,
                                        Offset(edgeDx, edgeDy),
                                        TrackpadInteractionMode.DELETE_SELECT,
                                    )
                                }
                            }
                        }
                    }

                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break

                            if (change.changedToUpIgnoreConsumed()) {
                                repeatJob.cancel()
                                change.consume()
                                curFingerRoot = Offset(
                                    bsBoundsRoot.left + change.position.x,
                                    bsBoundsRoot.top + change.position.y,
                                )
                                if (inDeleteTrackpad) {
                                    releasedCleanly = true
                                    if (latestDirectMode) {
                                        latestOnRelCommit(true)
                                    } else {
                                        latestOnTrackpadPointer(
                                            false,
                                            curFingerRoot,
                                            Offset.Zero,
                                            TrackpadInteractionMode.DELETE_SELECT,
                                        )
                                    }
                                } else if (!repeatStarted) {
                                    // Crisp normal single Backspace tap on release
                                    latestOnStep(false)
                                }
                                break
                            }
                            if (!change.pressed) {
                                repeatJob.cancel()
                                break
                            }

                            val pos = change.position
                            curFingerRoot = Offset(
                                bsBoundsRoot.left + pos.x,
                                bsBoundsRoot.top + pos.y,
                            )
                            if (!inDeleteTrackpad && !repeatStarted) {
                                val distFromDown = (pos - down.position).getDistance()
                                if (distFromDown >= dragActivatePx) {
                                    repeatJob.cancel()
                                    inDeleteTrackpad = true
                                    deleteTrackpadActive = true
                                    lastPos = pos
                                    directAccum.reset()
                                    latestOnActivateHaptic()
                                    if (latestDirectMode) {
                                        latestOnRelStart()
                                    } else {
                                        latestOnTrackpadPointer(
                                            true,
                                            curFingerRoot,
                                            Offset.Zero,
                                            TrackpadInteractionMode.DELETE_SELECT,
                                        )
                                    }
                                }
                            } else if (inDeleteTrackpad) {
                                val dxPx = pos.x - lastPos.x
                                val dyPx = pos.y - lastPos.y
                                lastPos = pos
                                if (latestDirectMode) {
                                    val (sx, sy) = directAccum.accumulate(dxPx, dyPx)
                                    if (sx != 0 || sy != 0) {
                                        latestOnRelStep(sx, sy)
                                    }
                                } else {
                                    val stepSpeed = kotlin.math.hypot(dxPx.toDouble(), dyPx.toDouble()).toFloat()
                                    val accel = (1f + (stepSpeed / (accelRefPx * 1.15f)).coerceIn(0f, 1.25f))
                                    latestOnTrackpadPointer(
                                        true,
                                        curFingerRoot,
                                        Offset(dxPx * accel, dyPx * accel),
                                        TrackpadInteractionMode.DELETE_SELECT,
                                    )
                                }
                            }
                            change.consume()
                        }
                    } finally {
                        repeatJob.cancel()
                        edgeGlideJob.cancel()
                        if (inDeleteTrackpad && !releasedCleanly) {
                            if (latestDirectMode) {
                                latestOnRelCommit(false)
                            } else {
                                latestOnTrackpadPointer(
                                    false,
                                    null,
                                    Offset.Zero,
                                    TrackpadInteractionMode.DELETE_SELECT,
                                )
                            }
                        }
                        deleteTrackpadActive = false
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = "⌫",
            color = if (deleteTrackpadActive) deleteTint else palette.keyText,
            fontSize = 18.sp,
            fontWeight = FontWeight.Medium,
        )
    }
}

/**
 * Virtual Input-Area Mouse-Pointer Dot (鼠标点) + Live Selection / Non-Destructive Delete Preview:
 * Rendered directly IN THE TEXT INPUT AREA anchored to the live editing caret (NOT under the
 * user's thumb on the keyboard!). Supports:
 * - CURSOR: ON_CHAR highlight box / BETWEEN_CHARS vertical I-beam + mouse dot.
 * - SELECT: Translucent blue multi-line selection highlight + anchor bar + moving I-beam & dot.
 * - DELETE_SELECT: Translucent red multi-line delete-preview highlight + subtle strikethrough +
 *   anchor bar + moving red I-beam & dot (nothing is deleted until the finger lifts!).
 */
@Composable
private fun TrackpadPointerOverlay(
    caretPos: Offset,
    hoverTarget: TrackpadHoverTarget?,
    nearEdge: Boolean,
    accentColor: Color,
    mode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    selectionVisual: TrackpadSelectionVisual? = null,
    hasLiveHostSelection: Boolean = false,
    deleteColor: Color = Color(0xFFEF4444),
    modifier: Modifier = Modifier,
) {
    val density = LocalDensity.current
    val activeColor = if (mode == TrackpadInteractionMode.DELETE_SELECT) deleteColor else accentColor
    // Compact, sleek free-gliding mouse pointer dot dimensions
    val haloRadiusPx = with(density) { 8.5.dp.toPx() }
    val ringRadiusPx = with(density) { 4.6.dp.toPx() }
    val dotRadiusPx = with(density) { 2.1.dp.toPx() }
    val ringStrokePx = with(density) { 1.5.dp.toPx() }
    val outlineStrokePx = with(density) { 0.9.dp.toPx() }
    val boxPadXPx = with(density) { 2.dp.toPx() }
    val boxPadYPx = with(density) { 1.5.dp.toPx() }
    val boxCornerPx = with(density) { 5.dp.toPx() }
    val boxStrokePx = with(density) { 2.dp.toPx() }
    val beamExtraYPx = with(density) { 2.5.dp.toPx() }
    val beamGlowWidthPx = with(density) { 6.dp.toPx() }
    val beamStrokePx = with(density) { 2.4.dp.toPx() }
    val beamCapRadiusPx = with(density) { 2.dp.toPx() }
    val selCornerPx = with(density) { 3.5.dp.toPx() }
    val strikeStrokePx = with(density) { 1.6.dp.toPx() }

    Canvas(modifier = modifier) {
        val target = hoverTarget

        // Pass 0: Multi-line live selection / pending-delete range highlight + anchor bar.
        // ONLY drawn as a fallback when the host editor does NOT expose absolute offsets for live
        // native selection (`!hasLiveHostSelection`), so VoidInput NEVER paints an estimated red/blue
        // selection overlay that contradicts Android's exact native system selection!
        val renderEstimatedRangeOverlay = TrackpadSelectionHighlightBuilder.shouldRenderEstimatedOverlay(
            mode = mode,
            hasLiveHostSelection = hasLiveHostSelection,
        )
        if (renderEstimatedRangeOverlay && selectionVisual != null) {
            val fillAlpha = if (mode == TrackpadInteractionMode.DELETE_SELECT) 0.28f else 0.24f
            val borderAlpha = if (mode == TrackpadInteractionMode.DELETE_SELECT) 0.55f else 0.42f
            for (r in selectionVisual.rects) {
                val left = r.left.coerceIn(0f, size.width)
                val top = r.top.coerceIn(0f, size.height)
                val right = r.right.coerceIn(left, size.width)
                val bottom = r.bottom.coerceIn(top, size.height)
                val w = (right - left)
                val h = (bottom - top)
                if (w > 1f && h > 1f) {
                    drawRoundRect(
                        color = activeColor.copy(alpha = fillAlpha),
                        topLeft = Offset(left, top),
                        size = Size(w, h),
                        cornerRadius = CornerRadius(selCornerPx, selCornerPx),
                    )
                    drawRoundRect(
                        color = activeColor.copy(alpha = borderAlpha),
                        topLeft = Offset(left, top),
                        size = Size(w, h),
                        cornerRadius = CornerRadius(selCornerPx, selCornerPx),
                        style = Stroke(width = outlineStrokePx),
                    )
                    if (mode == TrackpadInteractionMode.DELETE_SELECT) {
                        val midY = (top + bottom) * 0.5f
                        drawLine(
                            color = activeColor.copy(alpha = 0.72f),
                            start = Offset(left + 1f, midY),
                            end = Offset((right - 1f).coerceAtLeast(left + 1f), midY),
                            strokeWidth = strikeStrokePx,
                        )
                    }
                }
            }
            val ax = selectionVisual.anchorBeamX
            if (ax != null) {
                val clampedAx = ax.coerceIn(2f, (size.width - 2f).coerceAtLeast(2f))
                val aTop = (selectionVisual.anchorBeamTop - beamExtraYPx).coerceIn(2f, (size.height - 8f).coerceAtLeast(2f))
                val aBot = (selectionVisual.anchorBeamBottom + beamExtraYPx).coerceIn(aTop + 6f, (size.height - 2f).coerceAtLeast(aTop + 6f))
                drawLine(
                    color = activeColor.copy(alpha = 0.78f),
                    start = Offset(clampedAx, aTop),
                    end = Offset(clampedAx, aBot),
                    strokeWidth = beamStrokePx * 0.85f,
                )
                drawCircle(color = activeColor.copy(alpha = 0.85f), radius = beamCapRadiusPx * 0.9f, center = Offset(clampedAx, aTop))
                drawCircle(color = activeColor.copy(alpha = 0.85f), radius = beamCapRadiusPx * 0.9f, center = Offset(clampedAx, aBot))
            }
        }

        // Pass 1: Context-aware target lock visual (ON_CHAR highlight box OR BETWEEN_CHARS vertical I-beam)
        when {
            mode == TrackpadInteractionMode.CURSOR &&
                target?.mode == TrackpadHoverMode.ON_CHAR &&
                (target.wordBox != null || target.charBox != null) -> {
                // STATE A: Hovering ON TOP of a CJK character OR on an English word's bottom edit zone ->
                // crisp glowing highlight box framing the character or the entire English word!
                // Releasing immediately opens Honeycomb to modify this exact character / word!
                val wordBox = target.wordBox
                val rawLeft = wordBox?.left ?: target.charBox!!.left
                val rawTop = wordBox?.top ?: target.charBox!!.top
                val rawRight = wordBox?.right ?: target.charBox!!.right
                val rawBottom = wordBox?.bottom ?: target.charBox!!.bottom
                val maxLeft = (size.width - 6f).coerceAtLeast(2f)
                val maxTop = (size.height - 6f).coerceAtLeast(2f)
                val left = (rawLeft - boxPadXPx).coerceIn(2f, maxLeft)
                val top = (rawTop - boxPadYPx).coerceIn(2f, maxTop)
                val right = (rawRight + boxPadXPx).coerceIn(left + 4f, (size.width - 2f).coerceAtLeast(left + 4f))
                val bottom = (rawBottom + boxPadYPx).coerceIn(top + 4f, (size.height - 2f).coerceAtLeast(top + 4f))
                val rectW = (right - left).coerceAtLeast(4f)
                val rectH = (bottom - top).coerceAtLeast(4f)
                val corner = CornerRadius(boxCornerPx, boxCornerPx)

                // Soft outer glow halo around the selected character/word box
                val glowPad = with(density) { 2.dp.toPx() }
                drawRoundRect(
                    color = activeColor.copy(alpha = if (nearEdge) 0.22f else 0.13f),
                    topLeft = Offset((left - glowPad).coerceAtLeast(0f), (top - glowPad).coerceAtLeast(0f)),
                    size = Size(rectW + glowPad * 2f, rectH + glowPad * 2f),
                    cornerRadius = CornerRadius(boxCornerPx + glowPad, boxCornerPx + glowPad),
                )
                // Translucent highlight fill keeping the text 100% crisp & readable
                drawRoundRect(
                    color = activeColor.copy(alpha = 0.20f),
                    topLeft = Offset(left, top),
                    size = Size(rectW, rectH),
                    cornerRadius = corner,
                )
                // Crisp glowing border framing the character or whole English word
                drawRoundRect(
                    color = activeColor.copy(alpha = 0.92f),
                    topLeft = Offset(left, top),
                    size = Size(rectW, rectH),
                    cornerRadius = corner,
                    style = Stroke(width = boxStrokePx),
                )
                // Active solid bottom rail accentuating the English whole-word edit bar
                if (wordBox != null) {
                    val railH = with(density) { 2.8.dp.toPx() }
                    val railInset = with(density) { 2.5.dp.toPx() }
                    val railLeft = (left + railInset).coerceAtMost(right - 2f)
                    val railW = (right - railInset - railLeft).coerceAtLeast(4f)
                    val railTop = (bottom - railH * 0.5f).coerceIn(2f, (size.height - railH).coerceAtLeast(2f))
                    drawRoundRect(
                        color = activeColor.copy(alpha = 0.96f),
                        topLeft = Offset(railLeft, railTop),
                        size = Size(railW, railH),
                        cornerRadius = CornerRadius(railH * 0.5f, railH * 0.5f),
                    )
                }
            }

            target?.mode == TrackpadHoverMode.BETWEEN_CHARS &&
                (mode == TrackpadInteractionMode.CURSOR || renderEstimatedRangeOverlay) -> {
                // When hovering in the upper I-beam zone of an English word, render a sleek subtle
                // bottom underline bar hinting that nudging down selects the entire word for Honeycomb.
                val hintWord = if (mode == TrackpadInteractionMode.CURSOR) target.hintWordBox else null
                if (hintWord != null) {
                    val railH = with(density) { 2.2.dp.toPx() }
                    val railGlowH = with(density) { 5.dp.toPx() }
                    val railY = (hintWord.bottom - railH * 0.5f)
                        .coerceIn(2f, (size.height - railH - 1f).coerceAtLeast(2f))
                    val railLeft = hintWord.left.coerceIn(2f, (size.width - 6f).coerceAtLeast(2f))
                    val railRight = hintWord.right.coerceIn(railLeft + 4f, (size.width - 2f).coerceAtLeast(railLeft + 4f))
                    val railW = railRight - railLeft
                    drawRoundRect(
                        color = activeColor.copy(alpha = 0.18f),
                        topLeft = Offset(railLeft, (railY - (railGlowH - railH) * 0.5f).coerceAtLeast(0f)),
                        size = Size(railW, railGlowH),
                        cornerRadius = CornerRadius(railGlowH * 0.5f, railGlowH * 0.5f),
                    )
                    drawRoundRect(
                        color = activeColor.copy(alpha = 0.62f),
                        topLeft = Offset(railLeft, railY),
                        size = Size(railW, railH),
                        cornerRadius = CornerRadius(railH * 0.5f, railH * 0.5f),
                    )
                }

                // STATE B: Hovering BETWEEN two characters (or line start/end / sentence end) ->
                // crisp luminous vertical I-beam line (竖线)
                val bx = target.beamX.coerceIn(
                    beamCapRadiusPx + 2f,
                    (size.width - beamCapRadiusPx - 2f).coerceAtLeast(beamCapRadiusPx + 2f),
                )
                val minTopY = beamCapRadiusPx + 1f
                val maxTopY = (size.height - beamCapRadiusPx - 12f).coerceAtLeast(minTopY)
                val topY = (target.beamTop - beamExtraYPx).coerceIn(minTopY, maxTopY)
                val minBotY = topY + 6f
                val maxBotY = (size.height - beamCapRadiusPx - 1f).coerceAtLeast(minBotY)
                val botY = (target.beamBottom + beamExtraYPx).coerceIn(minBotY, maxBotY)

                drawLine(
                    color = activeColor.copy(alpha = if (nearEdge) 0.30f else 0.22f),
                    start = Offset(bx, topY),
                    end = Offset(bx, botY),
                    strokeWidth = beamGlowWidthPx,
                )
                drawLine(
                    color = activeColor,
                    start = Offset(bx, topY),
                    end = Offset(bx, botY),
                    strokeWidth = beamStrokePx,
                )
                drawCircle(color = Color.White, radius = beamCapRadiusPx + outlineStrokePx, center = Offset(bx, topY))
                drawCircle(color = activeColor, radius = beamCapRadiusPx, center = Offset(bx, topY))
                drawCircle(color = Color.White, radius = beamCapRadiusPx + outlineStrokePx, center = Offset(bx, botY))
                drawCircle(color = activeColor, radius = beamCapRadiusPx, center = Offset(bx, botY))
            }
        }

        // Pass 2: ALWAYS keep the sleek compact free-gliding mouse cursor dot visible at live pointer (x, y)!
        val cx = caretPos.x.coerceIn(ringRadiusPx, (size.width - ringRadiusPx).coerceAtLeast(ringRadiusPx))
        val cy = caretPos.y.coerceIn(ringRadiusPx, (size.height - ringRadiusPx).coerceAtLeast(ringRadiusPx))
        val pt = Offset(cx, cy)

        drawCircle(
            color = activeColor.copy(alpha = if (nearEdge) 0.26f else 0.18f),
            radius = if (nearEdge) haloRadiusPx * 1.15f else haloRadiusPx,
            center = pt,
        )
        drawCircle(
            color = activeColor.copy(alpha = 0.72f),
            radius = ringRadiusPx + ringStrokePx * 0.5f,
            center = pt,
            style = Stroke(width = outlineStrokePx),
        )
        drawCircle(
            color = Color.White.copy(alpha = 0.94f),
            radius = ringRadiusPx,
            center = pt,
            style = Stroke(width = ringStrokePx),
        )
        drawCircle(
            color = activeColor,
            radius = dotRadiusPx,
            center = pt,
        )
    }
}

/**
 * Non-intercepting frosted touchpad veil over the keyboard ONLY while trackpad cursor, selection,
 * or backspace swipe-delete preview is actively held. Zero touch interception once the thumb lifts!
 */
@Composable
private fun KeyboardTrackpadVeilOverlay(
    trackpadActive: Boolean,
    palette: KeyboardPalette,
    trackpadMode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    selectedCharCount: Int = 0,
    modifier: Modifier = Modifier,
) {
    if (!trackpadActive) return
    val isDelete = trackpadMode == TrackpadInteractionMode.DELETE_SELECT
    val badgeColor = if (isDelete) {
        if (palette.isDark) Color(0xFFEF4444) else Color(0xFFDC2626)
    } else {
        palette.accentBg
    }
    val pillText = when (trackpadMode) {
        TrackpadInteractionMode.CURSOR -> "⊹ 轻滑移光标 · 重按拖选文字 · 框字松手改字"
        TrackpadInteractionMode.SELECT ->
            if (selectedCharCount > 0) "✦ 已按下 · 已选 $selectedCharCount 字 · 放轻或松手完成" else "✦ 已按下 · 拖动选区 · 放轻松开"
        TrackpadInteractionMode.SELECT_LEFT_EDGE ->
            if (selectedCharCount > 0) "◀ 鼠标调左端 · 已选 $selectedCharCount 字" else "◀ 滑动调整选区左端"
        TrackpadInteractionMode.SELECT_RIGHT_EDGE ->
            if (selectedCharCount > 0) "▶ 鼠标调右端 · 已选 $selectedCharCount 字" else "▶ 滑动调整选区右端"
        TrackpadInteractionMode.DELETE_SELECT ->
            if (selectedCharCount > 0) "⌫ 松手删除 $selectedCharCount 字 · 滑回起点取消" else "⌫ 滑动框选要删除的文字 · 松手前不删除"
    }
    Box(
        modifier = modifier
            .background(palette.bg.copy(alpha = 0.52f))
            .border(1.dp, badgeColor.copy(alpha = 0.42f), RoundedCornerShape(10.dp)),
        contentAlignment = Alignment.Center,
    ) {
        Box(
            modifier = Modifier
                .clip(RoundedCornerShape(14.dp))
                .background(palette.barBg.copy(alpha = 0.92f))
                .border(1.dp, badgeColor.copy(alpha = 0.52f), RoundedCornerShape(14.dp))
                .padding(horizontal = 12.dp, vertical = 5.dp),
        ) {
            Text(
                text = pillText,
                color = badgeColor,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.SemiBold,
            )
        }
    }
}

/**
 * Full-Keyboard Honeycomb Trackpad Overlay:
 * Whenever the Honeycomb radial candidate menu is open (`reselectActive && honeycombCells.isNotEmpty()`),
 * transforms the ENTIRE keyboard surface (docked, compact floating, or both split halves) into a
 * single large 2D virtual trackpad!
 * - Touch & drag anywhere on the keyboard to steer the Honeycomb cursor with live preview & haptics.
 * - Release on a candidate tile to confirm immediately (with 45ms anti-lift-drift stabilization).
 * - Quick tap / release on center cancels preview and closes Honeycomb cleanly.
 */
@Composable
private fun HoneycombFullKeyboardTrackpadOverlay(
    reselectActive: Boolean,
    trackpadActive: Boolean,
    honeycombCells: List<HoneycombCell>,
    honeycombPillTargets: List<HoneycombPillTarget> = emptyList(),
    rootWidthPx: Float,
    rootHeightPx: Float,
    palette: KeyboardPalette,
    compactLabel: Boolean = false,
    backspaceBoundsRoot: androidx.compose.ui.geometry.Rect? = null,
    onDeleteReselectTarget: (() -> Unit)? = null,
    onSteerPointerChanged: (Offset?) -> Unit,
    onHoneycombHoverCandidate: (Int?) -> Unit,
    onHoneycombSelectCandidate: (Int) -> Unit,
    onHoneycombCancel: () -> Unit,
    onActivateHaptic: () -> Unit,
    onHoverTickHaptic: () -> Unit,
    modifier: Modifier = Modifier,
) {
    if (!reselectActive || trackpadActive || honeycombCells.isEmpty()) return

    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val horizEdgeZonePx = with(density) { 44.dp.toPx() }
    val topEdgeMinPx = with(density) { 48.dp.toPx() }
    val bottomEdgeMinPx = with(density) { 40.dp.toPx() }
    val honeycombEdgeGlidePxPerTick = with(density) { 8.2.dp.toPx() }

    val latestRootW by rememberUpdatedState(rootWidthPx)
    val latestRootH by rememberUpdatedState(rootHeightPx)
    val latestHoneycombCells by rememberUpdatedState(honeycombCells)
    val latestHoneycombPillTargets by rememberUpdatedState(honeycombPillTargets)
    val pillSlopPx = with(density) { 6.dp.toPx() }
    val latestOnSteerPointer by rememberUpdatedState(onSteerPointerChanged)
    val latestOnHoneycombHover by rememberUpdatedState(onHoneycombHoverCandidate)
    val latestOnHoneycombSelect by rememberUpdatedState(onHoneycombSelectCandidate)
    val latestOnHoneycombCancel by rememberUpdatedState(onHoneycombCancel)
    val latestOnActivateHaptic by rememberUpdatedState(onActivateHaptic)
    val latestOnHoverTickHaptic by rememberUpdatedState(onHoverTickHaptic)
    val latestOnDeleteTarget by rememberUpdatedState(onDeleteReselectTarget)

    var padBoundsRoot by remember { mutableStateOf(androidx.compose.ui.geometry.Rect.Zero) }
    var steeringActive by remember { mutableStateOf(false) }

    Box(modifier = modifier) {
        Box(
            modifier = Modifier
                .matchParentSize()
                .onGloballyPositioned { coords ->
                    padBoundsRoot = coords.boundsInRoot()
                }
                .background(palette.bg.copy(alpha = if (steeringActive) 0.56f else 0.36f))
                .border(
                    width = 1.dp,
                    color = palette.accentBg.copy(alpha = if (steeringActive) 0.55f else 0.30f),
                    shape = RoundedCornerShape(10.dp),
                )
                .pointerInput(Unit) {
                awaitEachGesture {
                    val down = awaitPointerEvent().changes.firstOrNull { it.changedToDownIgnoreConsumed() }
                        ?: return@awaitEachGesture
                    down.consume()

                    val activeCells = latestHoneycombCells
                    if (activeCells.isEmpty()) return@awaitEachGesture

                    var lastPos = down.position
                    var curFingerRoot = Offset(
                        padBoundsRoot.left + down.position.x,
                        padBoundsRoot.top + down.position.y,
                    )
                    val joystickBounds = HoneycombJoystickMapper.buildBounds(
                        cells = activeCells,
                        downRootX = curFingerRoot.x,
                        downRootY = curFingerRoot.y,
                        screenWidthPx = latestRootW.coerceAtLeast(320f),
                        screenHeightPx = latestRootH.coerceAtLeast(480f),
                        density = density.density,
                        pillTargets = latestHoneycombPillTargets,
                    ) ?: return@awaitEachGesture

                    steeringActive = true
                    var steerX = joystickBounds.centerX
                    var steerY = joystickBounds.centerY
                    var hoveredIdx: Int? = null
                    var steerMoved = false
                    val steerStabilizer = TrackpadLiftStabilizer()
                    steerStabilizer.record(SystemClock.uptimeMillis(), steerX, steerY)
                    latestOnSteerPointer(Offset(steerX, steerY))
                    latestOnActivateHaptic()

                    fun updateSteerHit(px: Float, py: Float) {
                        val hit = HoneycombLayoutEngine.hitTestCandidate(
                            x = px,
                            y = py,
                            cells = latestHoneycombCells,
                            pillTargets = latestHoneycombPillTargets,
                            pillSlopPx = pillSlopPx,
                        )
                        if (hit != hoveredIdx) {
                            hoveredIdx = hit
                            latestOnHoverTickHaptic()
                            latestOnHoneycombHover(hit)
                        }
                    }

                    val edgeJob = scope.launch {
                        while (true) {
                            delay(16)
                            val rw = latestRootW
                            val rh = latestRootH
                            val pb = padBoundsRoot
                            val topEdgeY = if (pb.top > 0f) {
                                maxOf(topEdgeMinPx, pb.top - with(density) { 18.dp.toPx() })
                            } else {
                                topEdgeMinPx
                            }
                            val bottomEdgeY = if (pb.bottom > 0f) {
                                minOf(rh - bottomEdgeMinPx, pb.bottom - with(density) { 8.dp.toPx() })
                            } else {
                                rh - bottomEdgeMinPx
                            }
                            val (vx, vy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
                                fingerRootX = curFingerRoot.x,
                                fingerRootY = curFingerRoot.y,
                                screenWidthPx = rw,
                                screenHeightPx = rh,
                                edgeZonePx = horizEdgeZonePx,
                                maxStepPerTickPx = honeycombEdgeGlidePxPerTick,
                                topEdgeY = topEdgeY,
                                bottomEdgeY = bottomEdgeY,
                            )
                            if (vx != 0f || vy != 0f) {
                                steerMoved = true
                                steerX = (steerX + vx).coerceIn(joystickBounds.minX, joystickBounds.maxX)
                                steerY = (steerY + vy).coerceIn(joystickBounds.minY, joystickBounds.maxY)
                                steerStabilizer.record(SystemClock.uptimeMillis(), steerX, steerY)
                                latestOnSteerPointer(Offset(steerX, steerY))
                                updateSteerHit(steerX, steerY)
                            }
                        }
                    }

                    var committedCleanly = false
                    try {
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            val pos = change.position
                            curFingerRoot = Offset(
                                padBoundsRoot.left + pos.x,
                                padBoundsRoot.top + pos.y,
                            )

                            if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                change.consume()
                                committedCleanly = true
                                val (stableX, stableY) = steerStabilizer.resolveStableLiftPosition(
                                    upTimeMs = SystemClock.uptimeMillis(),
                                    currentX = steerX,
                                    currentY = steerY,
                                    density = density.density,
                                )
                                val finalHit = HoneycombLayoutEngine.hitTestCandidate(
                                    x = stableX,
                                    y = stableY,
                                    cells = latestHoneycombCells,
                                    pillTargets = latestHoneycombPillTargets,
                                    pillSlopPx = pillSlopPx,
                                )
                                val chosen = finalHit ?: if (steerMoved) hoveredIdx else null
                                latestOnSteerPointer(null)
                                if (chosen != null) {
                                    latestOnHoneycombSelect(chosen)
                                } else {
                                    latestOnHoneycombCancel()
                                }
                                break
                            }

                            val dxPx = pos.x - lastPos.x
                            val dyPx = pos.y - lastPos.y
                            lastPos = pos
                            if (dxPx != 0f || dyPx != 0f) {
                                if (!steerMoved && (pos - down.position).getDistance() >= 6f) {
                                    steerMoved = true
                                }
                                val (nx, ny) = HoneycombJoystickMapper.stepAndClamp(
                                    curX = steerX,
                                    curY = steerY,
                                    stepX = dxPx,
                                    stepY = dyPx,
                                    bounds = joystickBounds,
                                )
                                steerX = nx
                                steerY = ny
                                steerStabilizer.record(SystemClock.uptimeMillis(), steerX, steerY)
                                latestOnSteerPointer(Offset(steerX, steerY))
                                updateSteerHit(steerX, steerY)
                            }
                            change.consume()
                        }
                    } finally {
                        edgeJob.cancel()
                        latestOnSteerPointer(null)
                        if (!committedCleanly && hoveredIdx != null) {
                            latestOnHoneycombCancel()
                        }
                        steeringActive = false
                    }
                }
            },
            contentAlignment = Alignment.Center,
        ) {
            val hasQuickDelete = onDeleteReselectTarget != null &&
                backspaceBoundsRoot != null &&
                !backspaceBoundsRoot.isEmpty
            Box(
                modifier = Modifier
                    .clip(RoundedCornerShape(14.dp))
                    .background(palette.barBg.copy(alpha = 0.88f))
                    .border(1.dp, palette.accentBg.copy(alpha = 0.45f), RoundedCornerShape(14.dp))
                    .padding(horizontal = 12.dp, vertical = 5.dp),
            ) {
                Text(
                    text = when {
                        compactLabel && hasQuickDelete -> "⊹ 滑动选词 · ⌫ 删词"
                        compactLabel -> "⊹ 滑动选词 · 松手确认"
                        hasQuickDelete -> "⊹ 全键盘触控板 · 滑动选词 · ⌫ 删词"
                        else -> "⊹ 全键盘触控板 · 滑动选词 · 松手确认"
                    },
                    color = palette.accentBg,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }

        // Keep the physical Backspace key directly clickable right on top of the Honeycomb trackpad
        // veil (exact same muscle-memory position!) so the user can delete the target char/word in
        // one tap whenever none of the Honeycomb candidates match.
        if (onDeleteReselectTarget != null &&
            backspaceBoundsRoot != null &&
            !backspaceBoundsRoot.isEmpty &&
            !padBoundsRoot.isEmpty
        ) {
            val localLeftPx = (backspaceBoundsRoot.left - padBoundsRoot.left).roundToInt()
            val localTopPx = (backspaceBoundsRoot.top - padBoundsRoot.top).roundToInt()
            val btnW = with(density) { backspaceBoundsRoot.width.toDp() }
            val btnH = with(density) { backspaceBoundsRoot.height.toDp() }
            var bsPressed by remember { mutableStateOf(false) }
            val deleteTint = Color(0xFFEF4444)
            val visAlpha = if (steeringActive) 0.28f else 1f
            Box(
                modifier = Modifier
                    .offset { IntOffset(localLeftPx, localTopPx) }
                    .size(width = btnW, height = btnH)
                    .clip(RoundedCornerShape(8.dp))
                    .background(
                        (if (bsPressed) deleteTint else palette.barBg)
                            .copy(alpha = (if (bsPressed) 0.36f else 0.94f) * visAlpha)
                    )
                    .border(
                        width = 1.2.dp,
                        color = deleteTint.copy(alpha = (if (bsPressed) 0.95f else 0.72f) * visAlpha),
                        shape = RoundedCornerShape(8.dp),
                    )
                    .pointerInput(Unit) {
                        awaitEachGesture {
                            val down = awaitPointerEvent().changes.firstOrNull { it.changedToDownIgnoreConsumed() }
                                ?: return@awaitEachGesture
                            down.consume()
                            bsPressed = true
                            var inside = true
                            try {
                                while (true) {
                                    val ev = awaitPointerEvent()
                                    val ch = ev.changes.firstOrNull { it.id == down.id } ?: break
                                    inside = ch.position.x in -16f..(size.width + 16f) &&
                                        ch.position.y in -16f..(size.height + 16f)
                                    ch.consume()
                                    if (ch.changedToUpIgnoreConsumed() || !ch.pressed) {
                                        if (inside) {
                                            latestOnDeleteTarget?.invoke()
                                        }
                                        break
                                    }
                                }
                            } finally {
                                bsPressed = false
                            }
                        }
                    },
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = "⌫",
                    color = deleteTint.copy(alpha = 0.96f * visAlpha),
                    fontSize = 18.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
    }
}

/**
 * Free-Gliding 2D Mouse Trackpad Spacebar + Direct Honeycomb Cursor Steering:
 * - When Honeycomb is VISIBLE (`reselectActive && honeycombCells.isNotEmpty()`):
 *   - Touch/slide on Spacebar IMMEDIATELY spawns the sleek virtual mouse pointer on the Honeycomb!
 *   - Smooth directional gain + 60fps bezel auto-glide reaches EVERY tile without lifting your hand!
 *   - Live-previews hovered candidate with haptic tick; release confirms immediately (or cancels on center)!
 * - When Honeycomb is CLOSED:
 *   - Quick tap -> inserts Space immediately.
 *   - Press & hold (~200ms) or drag -> haptic tick & enters free-gliding 2D mouse cursor mode!
 *   - Hover ON a character -> highlights box around char; lift thumb to immediately open Honeycomb!
 *   - Hover BETWEEN chars / at sentence end -> vertical I-beam line; lift thumb to move cursor only!
 *   - Built-in 45ms anti-lift-drift stabilization prevents accidental drift at the instant of release.
 */
@Composable
private fun SpaceCursorSliderKey(
    label: String,
    height: Dp,
    palette: KeyboardPalette,
    modifier: Modifier = Modifier,
    rootWidthPx: Float = 0f,
    rootHeightPx: Float = 0f,
    reselectActive: Boolean = false,
    directCursorSlideMode: Boolean = false,
    honeycombCells: List<HoneycombCell> = emptyList(),
    honeycombPillTargets: List<HoneycombPillTarget> = emptyList(),
    onSteerPointerChanged: (Offset?) -> Unit = {},
    onHoneycombHoverCandidate: (Int?) -> Unit = {},
    onHoneycombSelectCandidate: (Int) -> Unit = {},
    onHoneycombCancel: () -> Unit = {},
    onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit = { _, _, _, _ -> },
    onDirectSlideFinished: (Offset) -> Unit = {},
    forceCalibration: ForceTouchCalibration = ForceTouchCalibration.DEFAULT,
    hapticEnabled: Boolean = true,
    onForceSelectionToggle: (Boolean) -> Unit = {},
    onDirectForceSelectToggle: (Boolean) -> Unit = {},
    onDirectForceSelectStep: (dx: Int, dy: Int) -> Unit = { _, _ -> },
    onDirectForceSelectCommit: () -> Unit = {},
    onTap: (tapRootPos: Offset) -> Unit,
    onTrackpadActivateHaptic: () -> Unit,
    onHoverTickHaptic: () -> Unit = {},
    onCursorMove2D: (dx: Int, dy: Int) -> Unit = { _, _ -> },
) {
    val view = LocalView.current
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val accelRefPx = with(density) { 14.dp.toPx() }
    val dragActivatePx = with(density) { 10.dp.toPx() }
    val directStepXPx = with(density) { 14.dp.toPx() }
    val directStepYPx = with(density) { 28.dp.toPx() }
    val horizEdgeZonePx = with(density) { 44.dp.toPx() }
    val topEdgeMinPx = with(density) { 48.dp.toPx() }
    val bottomEdgeMinPx = with(density) { 56.dp.toPx() }
    val upReachAboveSpacePx = with(density) { 210.dp.toPx() }
    val belowSpaceTriggerPx = with(density) { 8.dp.toPx() }
    val edgeGlidePxPerTick = with(density) { 7.5.dp.toPx() }
    val honeycombEdgeGlidePxPerTick = with(density) { 8.2.dp.toPx() }

    val latestOnTap by rememberUpdatedState(onTap)
    val latestOnActivateHaptic by rememberUpdatedState(onTrackpadActivateHaptic)
    val latestOnHoverTickHaptic by rememberUpdatedState(onHoverTickHaptic)
    val latestRootW by rememberUpdatedState(rootWidthPx)
    val latestRootH by rememberUpdatedState(rootHeightPx)
    val latestReselectActive by rememberUpdatedState(reselectActive)
    val latestDirectCursorSlideMode by rememberUpdatedState(directCursorSlideMode)
    val latestOnCursorMove2D by rememberUpdatedState(onCursorMove2D)
    val latestHoneycombCells by rememberUpdatedState(honeycombCells)
    val latestHoneycombPillTargets by rememberUpdatedState(honeycombPillTargets)
    val pillSlopPx = with(density) { 6.dp.toPx() }
    val latestOnSteerPointer by rememberUpdatedState(onSteerPointerChanged)
    val latestOnHoneycombHover by rememberUpdatedState(onHoneycombHoverCandidate)
    val latestOnHoneycombSelect by rememberUpdatedState(onHoneycombSelectCandidate)
    val latestOnHoneycombCancel by rememberUpdatedState(onHoneycombCancel)
    val latestOnTrackpadPointer by rememberUpdatedState(onTrackpadPointerChanged)
    val latestOnDirectSlideFinished by rememberUpdatedState(onDirectSlideFinished)
    val latestForceCalibration by rememberUpdatedState(forceCalibration)
    val latestHaptic by rememberUpdatedState(hapticEnabled)
    val latestOnForceSelectionToggle by rememberUpdatedState(onForceSelectionToggle)
    val latestOnDirectForceSelectToggle by rememberUpdatedState(onDirectForceSelectToggle)
    val latestOnDirectForceSelectStep by rememberUpdatedState(onDirectForceSelectStep)
    val latestOnDirectForceSelectCommit by rememberUpdatedState(onDirectForceSelectCommit)

    var spaceBoundsRoot by remember { mutableStateOf(androidx.compose.ui.geometry.Rect.Zero) }
    var trackpadActive by remember { mutableStateOf(false) }
    var honeycombSteerActive by remember { mutableStateOf(false) }

    Box(
        modifier = modifier
            .height(height)
            .onGloballyPositioned { coords ->
                spaceBoundsRoot = coords.boundsInRoot()
            }
            .clip(RoundedCornerShape(7.dp))
            .background(
                if (trackpadActive || honeycombSteerActive || reselectActive) {
                    palette.accentBg.copy(alpha = if (trackpadActive || honeycombSteerActive) 0.24f else 0.12f)
                } else {
                    palette.keyBg
                }
            )
            .pointerInput(accelRefPx) {
                awaitEachGesture {
                    val down = awaitPointerEvent().changes.firstOrNull { it.changedToDownIgnoreConsumed() }
                        ?: return@awaitEachGesture
                    down.consume()

                    var lastPos = down.position
                    var curFingerRoot = Offset(
                        spaceBoundsRoot.left + down.position.x,
                        spaceBoundsRoot.top + down.position.y,
                    )

                    // MODE 1: Honeycomb is open -> Spacebar IMMEDIATELY becomes a direct virtual mouse
                    // steering pad over the Honeycomb cells (0ms delay, release confirms selection)!
                    val activeCells = if (latestReselectActive) latestHoneycombCells else emptyList()
                    val joystickBounds = if (activeCells.isNotEmpty()) {
                        HoneycombJoystickMapper.buildBounds(
                            cells = activeCells,
                            downRootX = curFingerRoot.x,
                            downRootY = curFingerRoot.y,
                            screenWidthPx = latestRootW.coerceAtLeast(320f),
                            screenHeightPx = latestRootH.coerceAtLeast(480f),
                            density = density.density,
                            pillTargets = latestHoneycombPillTargets,
                        )
                    } else {
                        null
                    }

                    if (joystickBounds != null) {
                        honeycombSteerActive = true
                        var steerX = joystickBounds.centerX
                        var steerY = joystickBounds.centerY
                        var hoveredIdx: Int? = null
                        var steerMoved = false
                        val steerStabilizer = TrackpadLiftStabilizer()
                        steerStabilizer.record(SystemClock.uptimeMillis(), steerX, steerY)
                        latestOnSteerPointer(Offset(steerX, steerY))
                        latestOnActivateHaptic()

                        fun updateSteerHit(px: Float, py: Float) {
                            val hit = HoneycombLayoutEngine.hitTestCandidate(
                                x = px,
                                y = py,
                                cells = latestHoneycombCells,
                                pillTargets = latestHoneycombPillTargets,
                                pillSlopPx = pillSlopPx,
                            )
                            if (hit != hoveredIdx) {
                                hoveredIdx = hit
                                latestOnHoverTickHaptic()
                                latestOnHoneycombHover(hit)
                            }
                        }

                        val honeycombEdgeJob = scope.launch {
                            while (true) {
                                delay(16)
                                val rw = latestRootW
                                val rh = latestRootH
                                val sb = spaceBoundsRoot
                                val topEdgeY = if (sb.top > 0f) {
                                    maxOf(topEdgeMinPx, sb.top - upReachAboveSpacePx)
                                } else {
                                    topEdgeMinPx
                                }
                                val bottomEdgeY = if (sb.bottom > 0f) {
                                    minOf(rh - bottomEdgeMinPx, sb.bottom + belowSpaceTriggerPx)
                                } else {
                                    rh - bottomEdgeMinPx
                                }
                                val (vx, vy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
                                    fingerRootX = curFingerRoot.x,
                                    fingerRootY = curFingerRoot.y,
                                    screenWidthPx = rw,
                                    screenHeightPx = rh,
                                    edgeZonePx = horizEdgeZonePx,
                                    maxStepPerTickPx = honeycombEdgeGlidePxPerTick,
                                    topEdgeY = topEdgeY,
                                    bottomEdgeY = bottomEdgeY,
                                )
                                if (vx != 0f || vy != 0f) {
                                    steerMoved = true
                                    steerX = (steerX + vx).coerceIn(joystickBounds.minX, joystickBounds.maxX)
                                    steerY = (steerY + vy).coerceIn(joystickBounds.minY, joystickBounds.maxY)
                                    steerStabilizer.record(SystemClock.uptimeMillis(), steerX, steerY)
                                    latestOnSteerPointer(Offset(steerX, steerY))
                                    updateSteerHit(steerX, steerY)
                                }
                            }
                        }

                        var committedCleanly = false
                        try {
                            while (true) {
                                val event = awaitPointerEvent()
                                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                val pos = change.position
                                curFingerRoot = Offset(
                                    spaceBoundsRoot.left + pos.x,
                                    spaceBoundsRoot.top + pos.y,
                                )

                                if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                    change.consume()
                                    committedCleanly = true
                                    val (stableX, stableY) = steerStabilizer.resolveStableLiftPosition(
                                        upTimeMs = SystemClock.uptimeMillis(),
                                        currentX = steerX,
                                        currentY = steerY,
                                        density = density.density,
                                    )
                                    val finalHit = HoneycombLayoutEngine.hitTestCandidate(
                                        x = stableX,
                                        y = stableY,
                                        cells = latestHoneycombCells,
                                        pillTargets = latestHoneycombPillTargets,
                                        pillSlopPx = pillSlopPx,
                                    )
                                    val chosen = finalHit ?: if (steerMoved) hoveredIdx else null
                                    latestOnSteerPointer(null)
                                    if (chosen != null) {
                                        latestOnHoneycombSelect(chosen)
                                    } else {
                                        latestOnHoneycombCancel()
                                    }
                                    break
                                }

                                val dxPx = pos.x - lastPos.x
                                val dyPx = pos.y - lastPos.y
                                lastPos = pos
                                if (dxPx != 0f || dyPx != 0f) {
                                    if (!steerMoved && (pos - down.position).getDistance() >= 6f) {
                                        steerMoved = true
                                    }
                                    val (nx, ny) = HoneycombJoystickMapper.stepAndClamp(
                                        curX = steerX,
                                        curY = steerY,
                                        stepX = dxPx,
                                        stepY = dyPx,
                                        bounds = joystickBounds,
                                    )
                                    steerX = nx
                                    steerY = ny
                                    steerStabilizer.record(SystemClock.uptimeMillis(), steerX, steerY)
                                    latestOnSteerPointer(Offset(steerX, steerY))
                                    updateSteerHit(steerX, steerY)
                                }
                                change.consume()
                            }
                        } finally {
                            honeycombEdgeJob.cancel()
                            latestOnSteerPointer(null)
                            if (!committedCleanly && hoveredIdx != null) {
                                latestOnHoneycombCancel()
                            }
                            honeycombSteerActive = false
                        }
                        return@awaitEachGesture
                    }

                    // MODE 1.5: Coordinate-less Gboard-Style Direct 2D Cursor Sliding (with Mac Force Touch Select)
                    if (latestDirectCursorSlideMode) {
                        var inDirectSlide = false
                        var inDirectForceSelect = false
                        val directForceTracker = ForceTouchTracker(latestForceCalibration)
                        val directAccum = DirectCursorSlideAccumulator(
                            stepXPx = directStepXPx,
                            stepYPx = directStepYPx,
                        )
                        val directHoldJob = scope.launch {
                            delay(200)
                            if (!inDirectSlide) {
                                inDirectSlide = true
                                trackpadActive = true
                                directForceTracker.reset()
                                latestOnActivateHaptic()
                            }
                        }
                        val directEdgeRepeatJob = scope.launch {
                            while (true) {
                                delay(95)
                                if (!inDirectSlide) continue
                                val rw = latestRootW
                                val rh = latestRootH
                                if (rw <= 0f || rh <= 0f) continue
                                val sb = spaceBoundsRoot
                                val topEdgeY = if (sb.top > 0f) {
                                    maxOf(topEdgeMinPx, sb.top - upReachAboveSpacePx)
                                } else {
                                    topEdgeMinPx
                                }
                                val bottomEdgeY = if (sb.bottom > 0f) {
                                    minOf(rh - bottomEdgeMinPx, sb.bottom + belowSpaceTriggerPx)
                                } else {
                                    rh - bottomEdgeMinPx
                                }
                                val edgeDx = when {
                                    curFingerRoot.x < horizEdgeZonePx -> -1
                                    curFingerRoot.x > rw - horizEdgeZonePx -> 1
                                    else -> 0
                                }
                                val edgeDy = when {
                                    curFingerRoot.y < topEdgeY -> -1
                                    curFingerRoot.y > bottomEdgeY -> 1
                                    else -> 0
                                }
                                if (edgeDx != 0 || edgeDy != 0) {
                                    if (inDirectForceSelect) {
                                        latestOnDirectForceSelectStep(edgeDx, edgeDy)
                                    } else {
                                        latestOnCursorMove2D(edgeDx, edgeDy)
                                    }
                                }
                            }
                        }
                        try {
                            while (true) {
                                val event = awaitPointerEvent()
                                val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                if (change.changedToUpIgnoreConsumed()) {
                                    directHoldJob.cancel()
                                    change.consume()
                                    curFingerRoot = Offset(
                                        spaceBoundsRoot.left + change.position.x,
                                        spaceBoundsRoot.top + change.position.y,
                                    )
                                    if (!inDirectSlide) {
                                        latestOnTap(curFingerRoot)
                                    } else if (inDirectForceSelect) {
                                        latestOnDirectForceSelectCommit()
                                    } else {
                                        latestOnDirectSlideFinished(curFingerRoot)
                                    }
                                    break
                                }
                                if (!change.pressed) {
                                    directHoldJob.cancel()
                                    if (inDirectForceSelect) {
                                        latestOnDirectForceSelectCommit()
                                    }
                                    break
                                }
                                val pos = change.position
                                curFingerRoot = Offset(
                                    spaceBoundsRoot.left + pos.x,
                                    spaceBoundsRoot.top + pos.y,
                                )
                                if (!inDirectSlide) {
                                    val distFromDown = (pos - down.position).getDistance()
                                    if (distFromDown >= dragActivatePx) {
                                        directHoldJob.cancel()
                                        inDirectSlide = true
                                        trackpadActive = true
                                        lastPos = pos
                                        directAccum.reset()
                                        directForceTracker.reset()
                                        latestOnActivateHaptic()
                                    }
                                } else {
                                    val snap = TouchForceSnapshotBus.getForPointer(down.id.value.toInt())
                                    val step = directForceTracker.onSample(
                                        timeMs = SystemClock.uptimeMillis(),
                                        xPx = curFingerRoot.x,
                                        yPx = curFingerRoot.y,
                                        pressure = snap?.pressure ?: change.pressure,
                                        touchMajorPx = snap?.touchMajorPx ?: 0f,
                                        touchMinorPx = snap?.touchMinorPx ?: 0f,
                                        density = density.density,
                                    )
                                    when (step.event) {
                                        ForceTouchEvent.PRESS_DOWN -> {
                                            inDirectForceSelect = true
                                            VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_DOWN)
                                            latestOnDirectForceSelectToggle(true)
                                        }
                                        ForceTouchEvent.RELEASE_UP -> {
                                            inDirectForceSelect = false
                                            VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_UP)
                                            latestOnDirectForceSelectToggle(false)
                                        }
                                        ForceTouchEvent.NONE -> Unit
                                    }

                                    val dxPx = pos.x - lastPos.x
                                    val dyPx = pos.y - lastPos.y
                                    lastPos = pos
                                    val (stepX, stepY) = directAccum.accumulate(dxPx, dyPx)
                                    if (stepX != 0 || stepY != 0) {
                                        if (inDirectForceSelect) {
                                            latestOnDirectForceSelectStep(stepX, stepY)
                                        } else {
                                            latestOnCursorMove2D(stepX, stepY)
                                        }
                                    }
                                }
                                change.consume()
                            }
                        } finally {
                            directHoldJob.cancel()
                            directEdgeRepeatJob.cancel()
                            trackpadActive = false
                        }
                        return@awaitEachGesture
                    }

                    // MODE 2: Normal Spacebar / Mac Force Touch Free-Gliding 2D Editor Mouse Trackpad
                    var inTrackpad = false
                    var releasedCleanly = false
                    val forceTracker = ForceTouchTracker(latestForceCalibration)

                    val holdJob = scope.launch {
                        delay(200)
                        if (!inTrackpad) {
                            inTrackpad = true
                            trackpadActive = true
                            forceTracker.reset()
                            latestOnTrackpadPointer(true, curFingerRoot, Offset.Zero, TrackpadInteractionMode.CURSOR)
                            latestOnActivateHaptic()
                        }
                    }

                    // Smooth 60fps 4-way screen & keyboard bezel auto-glide: sliding near left/right
                    // screen edges (44dp), below the Spacebar, or above the keyboard smoothly glides
                    // the free-moving mouse cursor across the entire editor!
                    val trackpadEdgeGlideJob = scope.launch {
                        while (true) {
                            delay(16)
                            if (!inTrackpad) continue
                            val rw = latestRootW
                            val rh = latestRootH
                            if (rw <= 0f || rh <= 0f) continue
                            val sb = spaceBoundsRoot
                            val topEdgeY = if (sb.top > 0f) {
                                maxOf(topEdgeMinPx, sb.top - upReachAboveSpacePx)
                            } else {
                                topEdgeMinPx
                            }
                            val bottomEdgeY = if (sb.bottom > 0f) {
                                minOf(rh - bottomEdgeMinPx, sb.bottom + belowSpaceTriggerPx)
                            } else {
                                rh - bottomEdgeMinPx
                            }
                            val (edgeDx, edgeDy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
                                fingerRootX = curFingerRoot.x,
                                fingerRootY = curFingerRoot.y,
                                screenWidthPx = rw,
                                screenHeightPx = rh,
                                edgeZonePx = horizEdgeZonePx,
                                maxStepPerTickPx = edgeGlidePxPerTick,
                                topEdgeY = topEdgeY,
                                bottomEdgeY = bottomEdgeY,
                            )
                            if (edgeDx != 0f || edgeDy != 0f) {
                                latestOnTrackpadPointer(
                                    true,
                                    curFingerRoot,
                                    Offset(edgeDx, edgeDy),
                                    TrackpadInteractionMode.CURSOR,
                                )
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
                                curFingerRoot = Offset(
                                    spaceBoundsRoot.left + change.position.x,
                                    spaceBoundsRoot.top + change.position.y,
                                )
                                if (!inTrackpad) {
                                    latestOnTap(curFingerRoot)
                                } else {
                                    releasedCleanly = true
                                    latestOnTrackpadPointer(false, curFingerRoot, Offset.Zero, TrackpadInteractionMode.CURSOR)
                                }
                                break
                            }
                            if (!change.pressed) {
                                holdJob.cancel()
                                if (inTrackpad) {
                                    releasedCleanly = true
                                    latestOnTrackpadPointer(false, curFingerRoot, Offset.Zero, TrackpadInteractionMode.CURSOR)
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
                                    forceTracker.reset()
                                    latestOnTrackpadPointer(true, curFingerRoot, Offset.Zero, TrackpadInteractionMode.CURSOR)
                                    latestOnActivateHaptic()
                                }
                            } else {
                                // Evaluate Mac Force Touch hysteresis on every frame (fused pressure + contact ellipse)
                                val snap = TouchForceSnapshotBus.getForPointer(down.id.value.toInt())
                                val rawPressure = snap?.pressure ?: change.pressure
                                val rawMajor = snap?.touchMajorPx ?: 0f
                                val rawMinor = snap?.touchMinorPx ?: 0f
                                val forceStep = forceTracker.onSample(
                                    timeMs = SystemClock.uptimeMillis(),
                                    xPx = curFingerRoot.x,
                                    yPx = curFingerRoot.y,
                                    pressure = rawPressure,
                                    touchMajorPx = rawMajor,
                                    touchMinorPx = rawMinor,
                                    density = density.density,
                                )
                                when (forceStep.event) {
                                    ForceTouchEvent.PRESS_DOWN -> {
                                        VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_DOWN)
                                        latestOnForceSelectionToggle(true)
                                        android.util.Log.d(
                                            "VoidInputForce",
                                            "PRESS_DOWN trend=${"%+.1f%%".format(forceStep.shortWindowDeltaRatio * 100f)} dp=${"+%.2f".format(forceStep.absPressRise)} dA=${"+%.0f".format(forceStep.absAreaRiseDp2)}dp2 travel=${"%.1f".format(forceStep.recentTravelDp)}dp req=+${"%.1f%%".format(forceStep.pressThreshold * 100f)} p=${"%.3f".format(rawPressure)} maj=${"%.1f".format(rawMajor)}",
                                        )
                                    }
                                    ForceTouchEvent.RELEASE_UP -> {
                                        VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_UP)
                                        latestOnForceSelectionToggle(false)
                                        android.util.Log.d(
                                            "VoidInputForce",
                                            "RELEASE_UP trend=${"%+.1f%%".format(forceStep.shortWindowDeltaRatio * 100f)} travel=${"%.1f".format(forceStep.recentTravelDp)}dp fused=${"%.3f".format(forceStep.filteredForce)} req=-${"%.1f%%".format(forceStep.releaseThreshold * 100f)} p=${"%.3f".format(rawPressure)} maj=${"%.1f".format(rawMajor)}",
                                        )
                                    }
                                    ForceTouchEvent.NONE -> Unit
                                }

                                val dxPx = pos.x - lastPos.x
                                val dyPx = pos.y - lastPos.y
                                lastPos = pos
                                // Free-gliding mouse velocity curve: slow thumb movement = 1:1
                                // pinpoint aiming right on top of a character; brisk swipe accelerates
                                // smoothly up to ~2.25x for effortless full-screen travel!
                                val stepSpeed = kotlin.math.hypot(dxPx.toDouble(), dyPx.toDouble()).toFloat()
                                val accel = (1f + (stepSpeed / (accelRefPx * 1.15f)).coerceIn(0f, 1.25f))
                                latestOnTrackpadPointer(
                                    true,
                                    curFingerRoot,
                                    Offset(dxPx * accel, dyPx * accel),
                                    TrackpadInteractionMode.CURSOR,
                                )
                            }
                            change.consume()
                        }
                    } finally {
                        holdJob.cancel()
                        trackpadEdgeGlideJob.cancel()
                        if (!releasedCleanly) {
                            latestOnTrackpadPointer(false, null, Offset.Zero, TrackpadInteractionMode.CURSOR)
                        }
                        trackpadActive = false
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = when {
                honeycombSteerActive || reselectActive -> "⊹ 滑动选字 · 松手确认"
                trackpadActive && directCursorSlideMode -> "⊹ 滑动移光标 · 支持上下跨行"
                trackpadActive -> "⊹ 自由滑鼠 · 停在字上松手改字"
                else -> label
            },
            color = if (trackpadActive || honeycombSteerActive || reselectActive) palette.accentBg else palette.hintText,
            fontSize = 12.sp,
            fontWeight = if (trackpadActive || honeycombSteerActive || reselectActive) FontWeight.SemiBold else FontWeight.Normal,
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
    postureIsSplit: Boolean,
    spatialModel: SpatialTouchModel,
    hapticEnabled: Boolean,
    palette: KeyboardPalette,
    rootWidthPx: Float,
    rootHeightPx: Float,
    topSafePx: Float,
    bottomSafePx: Float,
    honeycombCells: List<HoneycombCell>,
    honeycombPillTargets: List<HoneycombPillTarget> = emptyList(),
    trackpadActive: Boolean,
    trackpadMode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    selectedCharCount: Int = 0,
    onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit,
    onDirectSlideFinished: (Offset) -> Unit = {},
    onSteerPointerChanged: (Offset?) -> Unit,
    onGlidePreviewChanged: (GlideKeyPreview?) -> Unit = {},
    callbacks: KeyboardCallbacks,
    onTopChanged: (Float) -> Unit,
) {
    val view = LocalView.current
    val density = LocalDensity.current

    fun tapHaptic() {
        if (hapticEnabled) {
            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
        }
    }

    val clampedLayout = layout.clampedForSplit()
    val keyHeight = (46.dp * clampedLayout.heightScale).coerceIn(28.dp, 62.dp)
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
    var fallbackStripBoundsRect by remember { mutableStateOf<AndroidRect?>(null) }

    fun publishBounds() {
        val list = buildList {
            leftBoundsRect?.takeIf { !it.isEmpty }?.let { add(it) }
            rightBoundsRect?.takeIf { !it.isEmpty }?.let { add(it) }
            fallbackStripBoundsRect?.takeIf { !it.isEmpty }?.let { add(it) }
        }
        if (list.isNotEmpty()) {
            callbacks.onFloatingBoundsChanged(list)
        }
    }

    val showSplitFallbackStrip = state.fallbackStripActive &&
        state.fallbackStripOptions.size > 1 &&
        !state.reselectActive &&
        state.mode == ActivationMode.ACTIVE
    LaunchedEffect(showSplitFallbackStrip) {
        if (!showSplitFallbackStrip && fallbackStripBoundsRect != null) {
            fallbackStripBoundsRect = null
            publishBounds()
        }
    }

    // Remove optional ';' key geometry when switching away from semicolon-using Shuangpin schemes.
    // Each a..z key updates its own geometry in-place via onGloballyPositioned without risking
    // wiping all 26 keys after layout.
    val showSemicolonKey = state.usesSemicolon && state.mode == ActivationMode.ACTIVE
    LaunchedEffect(showSemicolonKey) {
        if (!showSemicolonKey) {
            spatialModel.removeKeyGeometry(";")
        }
    }

    val latestLayout by rememberUpdatedState(clampedLayout)
    val latestPostureIsSplit by rememberUpdatedState(postureIsSplit)
    val latestFreeY by rememberUpdatedState(freeY)
    val latestPosY by rememberUpdatedState(posY)
    val latestTopSafePx by rememberUpdatedState(topSafePx)
    val latestBottomSafePx by rememberUpdatedState(bottomSafePx)
    val latestRootW by rememberUpdatedState(rootWidthPx)
    val latestHalfH by rememberUpdatedState(sharedHalfHeightPx)
    val splitFixedChromePx = with(density) { 54.dp.toPx() }
    val leftInnerGripCoords = remember { LiveCoordsRef() }
    val rightInnerGripCoords = remember { LiveCoordsRef() }
    val leftMoveGripCoords = remember { LiveCoordsRef() }
    val rightMoveGripCoords = remember { LiveCoordsRef() }

    val borderStroke = BorderStroke(
        width = if (state.isManipulatingFloatingKeyboard) 1.5.dp else 1.dp,
        color = if (state.isManipulatingFloatingKeyboard) {
            palette.accentBg
        } else {
            palette.hintText.copy(alpha = 0.28f)
        },
    )

    val halfWidthDp = with(density) { halfWidthPx.toDp() }
    var splitShiftGlideHoveredKey by remember { mutableStateOf<String?>(null) }
    var splitGlideHoveredSymbol by remember { mutableStateOf<String?>(null) }
    val splitSymbolKeyBoundsRoot = remember {
        mutableStateMapOf<Pair<KeyboardLayer, String>, androidx.compose.ui.geometry.Rect>()
    }

    LaunchedEffect(splitGlideHoveredSymbol, state.layer) {
        val sym = splitGlideHoveredSymbol
        val preview = if (sym != null) {
            splitSymbolKeyBoundsRoot[state.layer to sym]?.let { rect ->
                GlideKeyPreview(label = sym, keyBoundsRoot = rect)
            }
        } else {
            null
        }
        onGlidePreviewChanged(preview)
    }
    DisposableEffect(Unit) {
        onDispose { onGlidePreviewChanged(null) }
    }

    if (showSplitFallbackStrip) {
        val stripWidthPx = (rootWidthPx - with(density) { 24.dp.toPx() })
            .coerceAtMost(with(density) { 460.dp.toPx() })
            .coerceAtLeast(with(density) { 240.dp.toPx() })
        val stripLeftPx = ((rootWidthPx - stripWidthPx) * 0.5f).coerceAtLeast(0f)
        val stripTopPx = (posY - with(density) { 46.dp.toPx() }).coerceAtLeast(topSafePx)
        Surface(
            shape = RoundedCornerShape(14.dp),
            color = palette.barBg,
            shadowElevation = 8.dp,
            border = BorderStroke(1.dp, palette.accentBg.copy(alpha = 0.35f)),
            modifier = Modifier
                .offset { IntOffset(stripLeftPx.roundToInt(), stripTopPx.roundToInt()) }
                .width(with(density) { stripWidthPx.toDp() })
                .onGloballyPositioned { coords ->
                    val b = coords.boundsInRoot()
                    fallbackStripBoundsRect = AndroidRect(
                        b.left.roundToInt(),
                        b.top.roundToInt(),
                        b.right.roundToInt(),
                        b.bottom.roundToInt(),
                    )
                    publishBounds()
                },
        ) {
            FallbackCandidateStrip(
                options = state.fallbackStripOptions,
                centerText = state.fallbackStripCenterText,
                wholeSpanEnIndex = state.fallbackWholeSpanEnIndex,
                wholeSpanAltEnIndex = state.fallbackWholeSpanAltEnIndex,
                generation = state.fallbackStripGeneration,
                palette = palette,
                hapticEnabled = hapticEnabled,
                onSelect = { idx -> callbacks.onSelectFallbackCandidate(idx) },
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }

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
                honeycombPillTargets = honeycombPillTargets,
                rootWidthPx = rootWidthPx,
                rootHeightPx = rootHeightPx,
                trackpadActive = trackpadActive,
                trackpadMode = trackpadMode,
                selectedCharCount = selectedCharCount,
                onTrackpadPointerChanged = onTrackpadPointerChanged,
                onDirectSlideFinished = onDirectSlideFinished,
                onSteerPointerChanged = onSteerPointerChanged,
                shiftGlideHoveredKey = splitShiftGlideHoveredKey,
                onShiftGlideHoverChanged = { splitShiftGlideHoveredKey = it },
                glideHoveredSymbol = splitGlideHoveredSymbol,
                onGlideSymbolHoverChanged = { splitGlideHoveredSymbol = it },
                symbolKeyBoundsRoot = splitSymbolKeyBoundsRoot,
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
                        .onGloballyPositioned { leftMoveGripCoords.coords = it }
                        .pointerInput(Unit) {
                            var startLayout = latestLayout
                            var startPosY = latestPosY
                            var startFingerRoot: Offset? = null
                            var draft = latestLayout
                            detectDragGestures(
                                onDragStart = { startOffset ->
                                    startLayout = latestLayout
                                    startPosY = latestPosY
                                    startFingerRoot = leftMoveGripCoords.localToRootOrNull(startOffset)
                                    draft = latestLayout
                                    callbacks.onFloatingManipulationChanged(true)
                                },
                                onDrag = { change, _ ->
                                    change.consume()
                                    val fingerRoot = leftMoveGripCoords.localToRootOrNull(change.position)
                                        ?: return@detectDragGestures
                                    val startRoot = startFingerRoot ?: fingerRoot.also { startFingerRoot = it }
                                    val dx = fingerRoot.x - startRoot.x
                                    val dy = fingerRoot.y - startRoot.y
                                    val rw = latestRootW.coerceAtLeast(360f)
                                    val nextOffX = startLayout.offsetXFraction + dx / rw
                                    val nextOffY = if (latestFreeY > 1f) {
                                        (((startPosY + dy) - latestTopSafePx) / latestFreeY).coerceIn(0f, 1f)
                                    } else {
                                        startLayout.offsetYFraction
                                    }
                                    draft = startLayout.copy(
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

                // Inner Bottom-Right Resize Grip: pins TOP-OUTER corner while resizing both halves
                // Positioned on inner edge to stay 100% clear of Android's left-edge back gesture!
                Box(
                    modifier = Modifier
                        .width(34.dp)
                        .height(26.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .onGloballyPositioned { leftInnerGripCoords.coords = it }
                        .pointerInput(Unit) {
                            var startLayout = latestLayout
                            var startH = latestHalfH
                            var anchorTop = latestPosY
                            var startFingerRoot: Offset? = null
                            var draft = latestLayout
                            detectDragGestures(
                                onDragStart = { startOffset ->
                                    startLayout = latestLayout
                                    startH = latestHalfH.coerceAtLeast(160f)
                                    anchorTop = latestPosY
                                    startFingerRoot = leftInnerGripCoords.localToRootOrNull(startOffset)
                                    draft = latestLayout
                                    callbacks.onFloatingManipulationChanged(true)
                                },
                                onDrag = { change, _ ->
                                    change.consume()
                                    val fingerRoot = leftInnerGripCoords.localToRootOrNull(change.position)
                                        ?: return@detectDragGestures
                                    val startRoot = startFingerRoot ?: fingerRoot.also { startFingerRoot = it }
                                    draft = FloatingKeyboardResizer.resizeSplitOppositeCorner(
                                        startLayout = startLayout,
                                        startHalfHeightPx = startH,
                                        anchorTopPx = anchorTop,
                                        totalDxTowardCenterPx = fingerRoot.x - startRoot.x,
                                        totalDyPx = fingerRoot.y - startRoot.y,
                                        rootWidthPx = latestRootW,
                                        topSafePx = latestTopSafePx,
                                        bottomSafePx = latestBottomSafePx,
                                        fixedChromeHeightPx = splitFixedChromePx,
                                    )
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
                honeycombPillTargets = honeycombPillTargets,
                rootWidthPx = rootWidthPx,
                rootHeightPx = rootHeightPx,
                trackpadActive = trackpadActive,
                trackpadMode = trackpadMode,
                selectedCharCount = selectedCharCount,
                onTrackpadPointerChanged = onTrackpadPointerChanged,
                onDirectSlideFinished = onDirectSlideFinished,
                onSteerPointerChanged = onSteerPointerChanged,
                shiftGlideHoveredKey = splitShiftGlideHoveredKey,
                onShiftGlideHoverChanged = { splitShiftGlideHoveredKey = it },
                glideHoveredSymbol = splitGlideHoveredSymbol,
                onGlideSymbolHoverChanged = { splitGlideHoveredSymbol = it },
                symbolKeyBoundsRoot = splitSymbolKeyBoundsRoot,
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
                // Inner Bottom-Left Resize Grip: pins TOP-OUTER corner while resizing both halves
                // Positioned on inner edge to stay 100% clear of Android's right-edge back gesture!
                Box(
                    modifier = Modifier
                        .width(34.dp)
                        .height(26.dp)
                        .clip(RoundedCornerShape(8.dp))
                        .onGloballyPositioned { rightInnerGripCoords.coords = it }
                        .pointerInput(Unit) {
                            var startLayout = latestLayout
                            var startH = latestHalfH
                            var anchorTop = latestPosY
                            var startFingerRoot: Offset? = null
                            var draft = latestLayout
                            detectDragGestures(
                                onDragStart = { startOffset ->
                                    startLayout = latestLayout
                                    startH = latestHalfH.coerceAtLeast(160f)
                                    anchorTop = latestPosY
                                    startFingerRoot = rightInnerGripCoords.localToRootOrNull(startOffset)
                                    draft = latestLayout
                                    callbacks.onFloatingManipulationChanged(true)
                                },
                                onDrag = { change, _ ->
                                    change.consume()
                                    val fingerRoot = rightInnerGripCoords.localToRootOrNull(change.position)
                                        ?: return@detectDragGestures
                                    val startRoot = startFingerRoot ?: fingerRoot.also { startFingerRoot = it }
                                    draft = FloatingKeyboardResizer.resizeSplitOppositeCorner(
                                        startLayout = startLayout,
                                        startHalfHeightPx = startH,
                                        anchorTopPx = anchorTop,
                                        totalDxTowardCenterPx = -(fingerRoot.x - startRoot.x),
                                        totalDyPx = fingerRoot.y - startRoot.y,
                                        rootWidthPx = latestRootW,
                                        topSafePx = latestTopSafePx,
                                        bottomSafePx = latestBottomSafePx,
                                        fixedChromeHeightPx = splitFixedChromePx,
                                    )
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
                        .onGloballyPositioned { rightMoveGripCoords.coords = it }
                        .pointerInput(Unit) {
                            var startLayout = latestLayout
                            var startPosY = latestPosY
                            var startFingerRoot: Offset? = null
                            var draft = latestLayout
                            detectDragGestures(
                                onDragStart = { startOffset ->
                                    startLayout = latestLayout
                                    startPosY = latestPosY
                                    startFingerRoot = rightMoveGripCoords.localToRootOrNull(startOffset)
                                    draft = latestLayout
                                    callbacks.onFloatingManipulationChanged(true)
                                },
                                onDrag = { change, _ ->
                                    change.consume()
                                    val fingerRoot = rightMoveGripCoords.localToRootOrNull(change.position)
                                        ?: return@detectDragGestures
                                    val startRoot = startFingerRoot ?: fingerRoot.also { startFingerRoot = it }
                                    val dx = fingerRoot.x - startRoot.x
                                    val dy = fingerRoot.y - startRoot.y
                                    val rw = latestRootW.coerceAtLeast(360f)
                                    val nextOffX = startLayout.offsetXFraction - dx / rw
                                    val nextOffY = if (latestFreeY > 1f) {
                                        (((startPosY + dy) - latestTopSafePx) / latestFreeY).coerceIn(0f, 1f)
                                    } else {
                                        startLayout.offsetYFraction
                                    }
                                    draft = startLayout.copy(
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
                            .width(26.dp)
                            .height(4.dp)
                            .clip(RoundedCornerShape(2.dp))
                            .background(palette.hintText.copy(alpha = 0.55f))
                    )
                }

                Text(
                    text = "合",
                    color = palette.accentBg,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .background(palette.accentBg.copy(alpha = 0.14f))
                        .clickable {
                            tapHaptic()
                            callbacks.onToggleFloatingSplitStyle(latestPostureIsSplit)
                        }
                        .padding(horizontal = 6.dp, vertical = 2.dp),
                )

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
                        .padding(horizontal = 3.dp, vertical = 2.dp),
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
                            callbacks.onToggleFloatingKeyboard(latestPostureIsSplit)
                        }
                        .padding(horizontal = 3.dp, vertical = 2.dp),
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
                        .padding(horizontal = 3.dp, vertical = 2.dp),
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
    honeycombPillTargets: List<HoneycombPillTarget> = emptyList(),
    rootWidthPx: Float,
    rootHeightPx: Float,
    trackpadActive: Boolean,
    trackpadMode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    selectedCharCount: Int = 0,
    onTrackpadPointerChanged: (Boolean, Offset?, Offset, TrackpadInteractionMode) -> Unit,
    onDirectSlideFinished: (Offset) -> Unit = {},
    onSteerPointerChanged: (Offset?) -> Unit,
    shiftGlideHoveredKey: String? = null,
    onShiftGlideHoverChanged: (String?) -> Unit = {},
    glideHoveredSymbol: String? = null,
    onGlideSymbolHoverChanged: (String?) -> Unit = {},
    symbolKeyBoundsRoot: MutableMap<Pair<KeyboardLayer, String>, androidx.compose.ui.geometry.Rect> = mutableMapOf(),
    callbacks: KeyboardCallbacks,
) {
    val view = LocalView.current
    val showHints = state.showXiaoheHints && state.mode == ActivationMode.ACTIVE
    val showSemicolonKey = state.usesSemicolon && state.mode == ActivationMode.ACTIVE

    fun tapHaptic() {
        if (hapticEnabled) {
            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
        }
    }

    var halfPadRootPos by remember { mutableStateOf(Offset.Zero) }
    var splitVoiceCancelZoneBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    val activePointerKeys = remember { mutableStateMapOf<PointerId, String>() }
    var edgeButtonBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    var splitSwipeTrail by remember { mutableStateOf<List<SwipePoint>>(emptyList()) }
    var splitSwipeVisualActive by remember { mutableStateOf(false) }
    var splitSymbolPageToggleBoundsRoot by remember { mutableStateOf<androidx.compose.ui.geometry.Rect?>(null) }
    var splitSymbolPageToggleGlideHovered by remember { mutableStateOf(false) }
    val latestShiftOnce by rememberUpdatedState(state.shiftOnce)
    val latestMode by rememberUpdatedState(state.mode)

    Box(modifier = Modifier.fillMaxWidth()) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 4.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(rowGap),
    ) {
        val showSplitSelectionEdit = state.hasTextSelection &&
            (!trackpadActive || trackpadMode.isSelectionEdgeAdjust) &&
            !state.reselectActive
        if (showSplitSelectionEdit) {
            SplitHalfSelectionEditContent(
                isLeftHalf = isLeftHalf,
                selectedCharCount = state.selectedCharCount,
                keyHeight = keyHeight,
                rowGap = rowGap,
                rootWidthPx = rootWidthPx,
                rootHeightPx = rootHeightPx,
                directCursorSlideMode = state.fallbackCandidateMode,
                onTrackpadPointerChanged = onTrackpadPointerChanged,
                palette = palette,
                hapticEnabled = hapticEnabled,
                callbacks = callbacks,
            )
        } else {
        if (state.layer == KeyboardLayer.ALPHA) {
            // Spatial Multi-Touch Keypad Surface registering & classifying in unified ROOT coordinates!
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .onGloballyPositioned { coords ->
                        halfPadRootPos = coords.positionInRoot()
                    }
                    .pointerInput(isLeftHalf) {
                        awaitEachGesture {
                            var swipePointerId: PointerId? = null
                            val rawSwipePoints = ArrayList<SwipePoint>(64)
                            val swipeVisitedKeys = HashSet<String>(12)
                            var swipeTotalTravel = 0f
                            var swipeCancelledByMultiTouch = false
                            var isSwiping = false
                            val avgKeyW = spatialModel.getAverageKeyWidth().coerceAtLeast(48f)

                            try {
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
                                                if (activePointerKeys.size == 1 &&
                                                    swipePointerId == null &&
                                                    !swipeCancelledByMultiTouch &&
                                                    latestMode != ActivationMode.BYPASSED
                                                ) {
                                                    swipePointerId = change.id
                                                    rawSwipePoints.clear()
                                                    rawSwipePoints.add(
                                                        SwipePoint(rootX, rootY, SystemClock.uptimeMillis())
                                                    )
                                                    swipeVisitedKeys.clear()
                                                    swipeVisitedKeys.add(nearest)
                                                    swipeTotalTravel = 0f
                                                    isSwiping = false
                                                } else {
                                                    swipeCancelledByMultiTouch = true
                                                    isSwiping = false
                                                    splitSwipeVisualActive = false
                                                    splitSwipeTrail = emptyList()
                                                    rawSwipePoints.clear()
                                                }
                                            }
                                        } else if (change.changedToUpIgnoreConsumed()) {
                                            val wasTracked = activePointerKeys.remove(change.id) != null
                                            if (wasTracked) {
                                                change.consume()
                                                if (isSwiping && change.id == swipePointerId && !swipeCancelledByMultiTouch) {
                                                    rawSwipePoints.add(
                                                        SwipePoint(rootX, rootY, SystemClock.uptimeMillis())
                                                    )
                                                    val trailSnapshot = rawSwipePoints.toList()
                                                    isSwiping = false
                                                    splitSwipeVisualActive = false
                                                    splitSwipeTrail = emptyList()
                                                    rawSwipePoints.clear()
                                                    tapHaptic()
                                                    callbacks.onSwipeWord(
                                                        points = trailSnapshot,
                                                        isSplit = true,
                                                        uppercase = latestShiftOnce,
                                                    )
                                                } else {
                                                    val dist = spatialModel.classifyTouch(
                                                        x = rootX,
                                                        y = rootY,
                                                        isSplit = true,
                                                        uppercase = latestShiftOnce,
                                                        includeBoundaryKeys = true,
                                                    )
                                                    val primary = dist.firstOrNull()?.key
                                                    if (primary != null) {
                                                        spatialModel.recordKeyTap(primary)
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
                                            }
                                        } else if (change.pressed) {
                                            if (activePointerKeys.containsKey(change.id)) {
                                                val nearest = spatialModel.findNearestKey(rootX, rootY, isSplit = true)
                                                if (nearest != null) {
                                                    activePointerKeys[change.id] = nearest
                                                }
                                                if (change.id == swipePointerId &&
                                                    !swipeCancelledByMultiTouch &&
                                                    activePointerKeys.size == 1 &&
                                                    latestMode != ActivationMode.BYPASSED
                                                ) {
                                                    val prev = rawSwipePoints.lastOrNull()
                                                    val segDist = if (prev != null) {
                                                        hypot(rootX - prev.x, rootY - prev.y)
                                                    } else {
                                                        0f
                                                    }
                                                    if (prev == null || segDist >= 5f) {
                                                        swipeTotalTravel += segDist
                                                        if (rawSwipePoints.size < 200) {
                                                            rawSwipePoints.add(
                                                                SwipePoint(rootX, rootY, SystemClock.uptimeMillis())
                                                            )
                                                        }
                                                        if (nearest != null) {
                                                            swipeVisitedKeys.add(nearest)
                                                        }
                                                        if (!isSwiping &&
                                                            ((swipeVisitedKeys.size >= 2 && swipeTotalTravel >= avgKeyW * 0.75f) ||
                                                                swipeTotalTravel >= avgKeyW * 1.15f)
                                                        ) {
                                                            isSwiping = true
                                                            splitSwipeVisualActive = true
                                                        }
                                                        if (isSwiping) {
                                                            change.consume()
                                                            splitSwipeTrail = rawSwipePoints.toList()
                                                        }
                                                    }
                                                }
                                            }
                                        } else {
                                            activePointerKeys.remove(change.id)
                                        }
                                    }
                                    if (event.changes.none { it.pressed }) {
                                        break
                                    }
                                }
                            } finally {
                                activePointerKeys.clear()
                                splitSwipeVisualActive = false
                                splitSwipeTrail = emptyList()
                            }
                        }
                    },
            ) {
                val pressedSet = if (splitSwipeVisualActive) {
                    emptySet()
                } else if (shiftGlideHoveredKey != null) {
                    activePointerKeys.values.toSet() + shiftGlideHoveredKey
                } else {
                    activePointerKeys.values.toSet()
                }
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
                            HoldGlideShiftKey(
                                shiftActive = state.shiftOnce,
                                bg = if (state.shiftOnce) palette.accentBg else palette.funcKeyBg,
                                fg = if (state.shiftOnce) palette.accentText else palette.keyText,
                                height = keyHeight,
                                spatialModel = spatialModel,
                                padOriginRoot = Offset.Zero,
                                isSplit = true,
                                hapticEnabled = hapticEnabled,
                                onBoundsChanged = { edgeButtonBoundsRoot = it },
                                onGlideHoverChanged = onShiftGlideHoverChanged,
                                onHoldStart = {
                                    tapHaptic()
                                    callbacks.onShiftHoldStart()
                                },
                                onCommitGlideLetter = { primaryKey, dist, padX, padY ->
                                    spatialModel.recordKeyTap(primaryKey)
                                    tapHaptic()
                                    callbacks.onSpatialLetter(
                                        primaryKey = primaryKey,
                                        distribution = dist,
                                        padX = padX,
                                        padY = padY,
                                        isSplit = true,
                                    )
                                },
                                onHoldEnd = { committedByGlide, slidOutside ->
                                    callbacks.onShiftHoldEnd(
                                        committedByGlide = committedByGlide,
                                        slidOutside = slidOutside,
                                    )
                                },
                                modifier = Modifier.weight(1.25f),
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
                                rootWidthPx = rootWidthPx,
                                rootHeightPx = rootHeightPx,
                                directCursorSlideMode = state.fallbackCandidateMode,
                                onTrackpadPointerChanged = onTrackpadPointerChanged,
                                onRelativeSelectStart = {
                                    callbacks.onTrackpadStateChanged(
                                        active = true,
                                        mode = TrackpadInteractionMode.DELETE_SELECT,
                                    )
                                },
                                onRelativeSelectStep = { dx, dy ->
                                    if (hapticEnabled) {
                                        VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                    }
                                    callbacks.onTrackpadRelativeSelectStep(dx, dy, TrackpadInteractionMode.DELETE_SELECT)
                                },
                                onRelativeSelectCommit = { commit ->
                                    if (commit) {
                                        callbacks.onTrackpadCommitPointer(
                                            targetWindowX = 0f,
                                            targetWindowY = 0f,
                                            startWindowX = 0f,
                                            startWindowY = 0f,
                                            hoverTarget = null,
                                            mode = TrackpadInteractionMode.DELETE_SELECT,
                                            edgeScrollOwnedOffset = true,
                                        )
                                    } else {
                                        callbacks.onTrackpadStateChanged(
                                            active = false,
                                            mode = TrackpadInteractionMode.DELETE_SELECT,
                                        )
                                    }
                                },
                                onActivateHaptic = {
                                    if (hapticEnabled) {
                                        VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
                                    }
                                },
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
                if (splitSwipeTrail.size >= 2) {
                    SwipeTrailCanvas(
                        points = splitSwipeTrail,
                        originOffset = halfPadRootPos,
                        accentColor = palette.accentBg,
                        modifier = Modifier.matchParentSize(),
                    )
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
                    val isHovered = glideHoveredSymbol == sym
                    FuncKey(
                        label = sym,
                        bg = if (isHovered) palette.accentBg else palette.keyBg,
                        fg = if (isHovered) palette.accentText else palette.keyText,
                        height = keyHeight,
                        modifier = Modifier
                            .weight(1f)
                            .onGloballyPositioned { symbolKeyBoundsRoot[state.layer to sym] = it.boundsInRoot() },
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
                    val isHovered = glideHoveredSymbol == sym
                    FuncKey(
                        label = sym,
                        bg = if (isHovered) palette.accentBg else palette.keyBg,
                        fg = if (isHovered) palette.accentText else palette.keyText,
                        height = keyHeight,
                        modifier = Modifier
                            .weight(1f)
                            .onGloballyPositioned { symbolKeyBoundsRoot[state.layer to sym] = it.boundsInRoot() },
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
                    HoldGlideSymbolToggleKey(
                        label = if (isPage2) "?123" else "=\\<",
                        currentLayer = state.layer,
                        enableHoldGlide = state.layer == KeyboardLayer.SYMBOLS,
                        bg = if (splitSymbolPageToggleGlideHovered) palette.accentBg else palette.funcKeyBg,
                        fg = if (splitSymbolPageToggleGlideHovered) palette.accentText else palette.keyText,
                        height = keyHeight,
                        symbolKeyBoundsRoot = symbolKeyBoundsRoot,
                        hapticEnabled = hapticEnabled,
                        onGlideHoverChanged = onGlideSymbolHoverChanged,
                        onTapFallback = {
                            tapHaptic()
                            callbacks.onToggleSymbolPage()
                        },
                        onHoldStart = {
                            tapHaptic()
                            callbacks.onSymbolPageHoldStart()
                        },
                        onCommitGlideSymbol = { sym ->
                            tapHaptic()
                            callbacks.onSymbol(sym)
                        },
                        onHoldEnd = { committedByGlide, slidOutside, _ ->
                            callbacks.onSymbolPageHoldEnd(
                                committedByGlide = committedByGlide,
                                slidOutside = slidOutside,
                            )
                        },
                        modifier = Modifier
                            .weight(1.25f)
                            .onGloballyPositioned { splitSymbolPageToggleBoundsRoot = it.boundsInRoot() },
                    )
                }

                r3.forEach { sym ->
                    val isHovered = glideHoveredSymbol == sym
                    FuncKey(
                        label = sym,
                        bg = if (isHovered) palette.accentBg else palette.keyBg,
                        fg = if (isHovered) palette.accentText else palette.keyText,
                        height = keyHeight,
                        modifier = Modifier
                            .weight(1f)
                            .onGloballyPositioned { symbolKeyBoundsRoot[state.layer to sym] = it.boundsInRoot() },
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
                        rootWidthPx = rootWidthPx,
                        rootHeightPx = rootHeightPx,
                        directCursorSlideMode = state.fallbackCandidateMode,
                        onTrackpadPointerChanged = onTrackpadPointerChanged,
                        onRelativeSelectStart = {
                            callbacks.onTrackpadStateChanged(
                                active = true,
                                mode = TrackpadInteractionMode.DELETE_SELECT,
                            )
                        },
                        onRelativeSelectStep = { dx, dy ->
                            if (hapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                            }
                            callbacks.onTrackpadRelativeSelectStep(dx, dy, TrackpadInteractionMode.DELETE_SELECT)
                        },
                        onRelativeSelectCommit = { commit ->
                            if (commit) {
                                callbacks.onTrackpadCommitPointer(
                                    targetWindowX = 0f,
                                    targetWindowY = 0f,
                                    startWindowX = 0f,
                                    startWindowY = 0f,
                                    hoverTarget = null,
                                    mode = TrackpadInteractionMode.DELETE_SELECT,
                                    edgeScrollOwnedOffset = true,
                                )
                            } else {
                                callbacks.onTrackpadStateChanged(
                                    active = false,
                                    mode = TrackpadInteractionMode.DELETE_SELECT,
                                )
                            }
                        },
                        onActivateHaptic = {
                            if (hapticEnabled) {
                                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
                            }
                        },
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

        // Row 4: Left Half [?123] [,] [Space] | Right Half [Space] [。/.] [Enter]
        val spaceLabel = when {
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
                HoldGlideSymbolToggleKey(
                    label = if (state.layer == KeyboardLayer.ALPHA) "?123" else "ABC",
                    currentLayer = state.layer,
                    enableHoldGlide = state.layer == KeyboardLayer.ALPHA,
                    bg = palette.funcKeyBg,
                    fg = palette.keyText,
                    height = keyHeight,
                    symbolKeyBoundsRoot = symbolKeyBoundsRoot,
                    pageToggleBoundsRoot = splitSymbolPageToggleBoundsRoot,
                    onPageToggleGlideHoverChanged = { splitSymbolPageToggleGlideHovered = it },
                    onTogglePageDuringGlide = { callbacks.onToggleSymbolPage() },
                    hapticEnabled = hapticEnabled,
                    onGlideHoverChanged = onGlideSymbolHoverChanged,
                    onTapFallback = {
                        tapHaptic()
                        callbacks.onToggleLayer()
                    },
                    onHoldStart = {
                        tapHaptic()
                        callbacks.onSymbolLayerHoldStart()
                    },
                    onCommitGlideSymbol = { sym ->
                        tapHaptic()
                        callbacks.onSymbol(sym)
                    },
                    onHoldEnd = { committedByGlide, slidOutside, stayedOnPageToggle ->
                        callbacks.onSymbolLayerHoldEnd(
                            committedByGlide = committedByGlide,
                            slidOutside = slidOutside,
                            stayedOnPageToggle = stayedOnPageToggle,
                        )
                    },
                    modifier = Modifier.weight(1.3f),
                )
                val splitCommaSym = if (state.layer == KeyboardLayer.SYMBOLS_EXT) "<" else ","
                val splitCommaHovered = state.layer != KeyboardLayer.ALPHA && glideHoveredSymbol == splitCommaSym
                SwipeUpActionKey(
                    label = when {
                        state.layer == KeyboardLayer.SYMBOLS_EXT -> "<"
                        state.layer == KeyboardLayer.SYMBOLS -> ","
                        state.mode == ActivationMode.ACTIVE -> "，"
                        else -> ","
                    },
                    armedLabel = "粘贴",
                    bg = if (splitCommaHovered) palette.accentBg else palette.keyBg,
                    fg = if (splitCommaHovered) palette.accentText else palette.keyText,
                    accentBg = palette.accentBg,
                    accentFg = palette.accentText,
                    hintColor = palette.hintText,
                    height = keyHeight,
                    hapticEnabled = hapticEnabled,
                    modifier = Modifier
                        .weight(0.95f)
                        .onGloballyPositioned {
                            if (state.layer != KeyboardLayer.ALPHA) {
                                symbolKeyBoundsRoot[state.layer to splitCommaSym] = it.boundsInRoot()
                            }
                        },
                    onTap = {
                        tapHaptic()
                        callbacks.onSymbol(splitCommaSym)
                    },
                    onSwipeUpAction = {
                        callbacks.onPaste()
                    },
                )
                SpaceCursorSliderKey(
                    label = spaceLabel,
                    height = keyHeight,
                    palette = palette,
                    modifier = Modifier
                        .weight(2.75f)
                        .onGloballyPositioned { coords ->
                            if (state.layer == KeyboardLayer.ALPHA && coords.size.width > 0 && coords.size.height > 0) {
                                val pos = coords.positionInRoot()
                                val w = coords.size.width.toFloat()
                                val h = coords.size.height.toFloat()
                                spatialModel.updateBoundaryGeometry(
                                    id = "space_left",
                                    geometry = KeyGeometry(
                                        key = " ",
                                        centerX = pos.x + w * 0.5f,
                                        centerY = pos.y + h * 0.5f,
                                        width = w,
                                        height = h,
                                    ),
                                )
                            }
                        },
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    reselectActive = state.reselectActive,
                    directCursorSlideMode = state.fallbackCandidateMode,
                    honeycombCells = honeycombCells,
                    honeycombPillTargets = honeycombPillTargets,
                    onSteerPointerChanged = onSteerPointerChanged,
                    onHoneycombHoverCandidate = { idx ->
                        callbacks.onPreviewCandidate(idx)
                    },
                    onHoneycombSelectCandidate = { idx ->
                        if (hapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                        }
                        callbacks.onSelectCandidate(idx)
                    },
                    onHoneycombCancel = {
                        callbacks.onCancelPreview()
                    },
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    onDirectSlideFinished = onDirectSlideFinished,
                    forceCalibration = state.forceTouchCalibration,
                    hapticEnabled = state.trackpadHapticEnabled,
                    onForceSelectionToggle = { pressed ->
                        callbacks.onTrackpadForceSelectionChanged(pressed)
                    },
                    onDirectForceSelectToggle = { pressed ->
                        if (pressed) {
                            callbacks.onTrackpadStateChanged(active = true, mode = TrackpadInteractionMode.SELECT)
                        } else {
                            callbacks.onTrackpadForceSelectionChanged(pressed = false, edgeScrollOwnedOffset = true)
                        }
                    },
                    onDirectForceSelectStep = { dx, dy ->
                        if (state.trackpadHapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                        }
                        callbacks.onTrackpadRelativeSelectStep(dx, dy, TrackpadInteractionMode.SELECT)
                    },
                    onDirectForceSelectCommit = {
                        callbacks.onTrackpadCommitPointer(
                            targetWindowX = 0f,
                            targetWindowY = 0f,
                            startWindowX = 0f,
                            startWindowY = 0f,
                            hoverTarget = null,
                            mode = TrackpadInteractionMode.SELECT,
                            edgeScrollOwnedOffset = true,
                        )
                    },
                    onTap = { tapRoot ->
                        tapHaptic()
                        val dist = if (state.layer == KeyboardLayer.ALPHA && latestMode == ActivationMode.ACTIVE) {
                            spatialModel.classifyBoundaryTap(
                                x = tapRoot.x,
                                y = tapRoot.y,
                                boundaryKey = " ",
                                isSplit = true,
                                uppercase = latestShiftOnce,
                            )
                        } else {
                            null
                        }
                        callbacks.onSpace(dist)
                    },
                    onTrackpadActivateHaptic = {
                        if (state.trackpadHapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
                        }
                    },
                    onHoverTickHaptic = {
                        if (state.trackpadHapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                        }
                    },
                    onCursorMove2D = { dx, dy ->
                        if (state.trackpadHapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                        }
                        callbacks.onMoveCursor2D(dx, dy)
                    },
                )
            } else {
                SpaceCursorSliderKey(
                    label = spaceLabel,
                    height = keyHeight,
                    palette = palette,
                    modifier = Modifier
                        .weight(2.35f)
                        .onGloballyPositioned { coords ->
                            if (state.layer == KeyboardLayer.ALPHA && coords.size.width > 0 && coords.size.height > 0) {
                                val pos = coords.positionInRoot()
                                val w = coords.size.width.toFloat()
                                val h = coords.size.height.toFloat()
                                spatialModel.updateBoundaryGeometry(
                                    id = "space_right",
                                    geometry = KeyGeometry(
                                        key = " ",
                                        centerX = pos.x + w * 0.5f,
                                        centerY = pos.y + h * 0.5f,
                                        width = w,
                                        height = h,
                                    ),
                                )
                            }
                        },
                    rootWidthPx = rootWidthPx,
                    rootHeightPx = rootHeightPx,
                    reselectActive = state.reselectActive,
                    directCursorSlideMode = state.fallbackCandidateMode,
                    honeycombCells = honeycombCells,
                    honeycombPillTargets = honeycombPillTargets,
                    onSteerPointerChanged = onSteerPointerChanged,
                    onHoneycombHoverCandidate = { idx ->
                        callbacks.onPreviewCandidate(idx)
                    },
                    onHoneycombSelectCandidate = { idx ->
                        if (hapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                        }
                        callbacks.onSelectCandidate(idx)
                    },
                    onHoneycombCancel = {
                        callbacks.onCancelPreview()
                    },
                    onTrackpadPointerChanged = onTrackpadPointerChanged,
                    onDirectSlideFinished = onDirectSlideFinished,
                    forceCalibration = state.forceTouchCalibration,
                    hapticEnabled = state.trackpadHapticEnabled,
                    onForceSelectionToggle = { pressed ->
                        callbacks.onTrackpadForceSelectionChanged(pressed)
                    },
                    onDirectForceSelectToggle = { pressed ->
                        if (pressed) {
                            callbacks.onTrackpadStateChanged(active = true, mode = TrackpadInteractionMode.SELECT)
                        } else {
                            callbacks.onTrackpadForceSelectionChanged(pressed = false, edgeScrollOwnedOffset = true)
                        }
                    },
                    onDirectForceSelectStep = { dx, dy ->
                        if (state.trackpadHapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                        }
                        callbacks.onTrackpadRelativeSelectStep(dx, dy, TrackpadInteractionMode.SELECT)
                    },
                    onDirectForceSelectCommit = {
                        callbacks.onTrackpadCommitPointer(
                            targetWindowX = 0f,
                            targetWindowY = 0f,
                            startWindowX = 0f,
                            startWindowY = 0f,
                            hoverTarget = null,
                            mode = TrackpadInteractionMode.SELECT,
                            edgeScrollOwnedOffset = true,
                        )
                    },
                    onTap = { tapRoot ->
                        tapHaptic()
                        val dist = if (state.layer == KeyboardLayer.ALPHA && latestMode == ActivationMode.ACTIVE) {
                            spatialModel.classifyBoundaryTap(
                                x = tapRoot.x,
                                y = tapRoot.y,
                                boundaryKey = " ",
                                isSplit = true,
                                uppercase = latestShiftOnce,
                            )
                        } else {
                            null
                        }
                        callbacks.onSpace(dist)
                    },
                    onTrackpadActivateHaptic = {
                        if (state.trackpadHapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
                        }
                    },
                    onHoverTickHaptic = {
                        if (state.trackpadHapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                        }
                    },
                    onCursorMove2D = { dx, dy ->
                        if (state.trackpadHapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
                        }
                        callbacks.onMoveCursor2D(dx, dy)
                    },
                )
                val splitPeriodSym = if (state.layer == KeyboardLayer.SYMBOLS_EXT) ">" else "."
                val splitPeriodHovered = state.layer != KeyboardLayer.ALPHA && glideHoveredSymbol == splitPeriodSym
                SwipeUpVoiceKey(
                    label = when {
                        state.layer == KeyboardLayer.SYMBOLS_EXT -> ">"
                        state.layer == KeyboardLayer.SYMBOLS -> "."
                        state.mode == ActivationMode.ACTIVE -> "。"
                        else -> "."
                    },
                    bg = if (splitPeriodHovered) palette.accentBg else palette.keyBg,
                    fg = if (splitPeriodHovered) palette.accentText else palette.keyText,
                    accentBg = palette.accentBg,
                    accentFg = palette.accentText,
                    hintColor = palette.hintText,
                    height = keyHeight,
                    hapticEnabled = hapticEnabled,
                    cancelZoneBoundsRoot = splitVoiceCancelZoneBoundsRoot,
                    modifier = Modifier
                        .weight(0.95f)
                        .onGloballyPositioned { coords ->
                            if (state.layer != KeyboardLayer.ALPHA) {
                                symbolKeyBoundsRoot[state.layer to splitPeriodSym] = coords.boundsInRoot()
                            } else if (coords.size.width > 0 && coords.size.height > 0) {
                                val pos = coords.positionInRoot()
                                val w = coords.size.width.toFloat()
                                val h = coords.size.height.toFloat()
                                spatialModel.updateBoundaryGeometry(
                                    id = "period",
                                    geometry = KeyGeometry(
                                        key = ".",
                                        centerX = pos.x + w * 0.5f,
                                        centerY = pos.y + h * 0.5f,
                                        width = w,
                                        height = h,
                                    ),
                                )
                            }
                        },
                    onTap = { tapRoot ->
                        tapHaptic()
                        val dist = if (state.layer == KeyboardLayer.ALPHA && splitPeriodSym == "." && latestMode == ActivationMode.ACTIVE) {
                            spatialModel.classifyBoundaryTap(
                                x = tapRoot.x,
                                y = tapRoot.y,
                                boundaryKey = ".",
                                isSplit = true,
                                uppercase = latestShiftOnce,
                            )
                        } else {
                            null
                        }
                        callbacks.onSymbol(splitPeriodSym, dist)
                    },
                    onVoiceStart = {
                        callbacks.onVoiceGestureStart()
                    },
                    onVoiceCancelHoverChanged = { hovered ->
                        callbacks.onVoiceCancelHoverChanged(hovered)
                    },
                    onVoiceRelease = { heldMs, inCancel ->
                        callbacks.onVoiceGestureRelease(heldMs, inCancel)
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
        } // end else (!showSplitSelectionEdit)
    }

    KeyboardTrackpadVeilOverlay(
        trackpadActive = trackpadActive,
        trackpadMode = trackpadMode,
        selectedCharCount = selectedCharCount,
        palette = palette,
        modifier = Modifier.matchParentSize(),
    )

    HoneycombFullKeyboardTrackpadOverlay(
        reselectActive = state.reselectActive,
        trackpadActive = trackpadActive,
        honeycombCells = honeycombCells,
        honeycombPillTargets = honeycombPillTargets,
        rootWidthPx = rootWidthPx,
        rootHeightPx = rootHeightPx,
        palette = palette,
        compactLabel = true,
        backspaceBoundsRoot = if (!isLeftHalf) edgeButtonBoundsRoot else null,
        onDeleteReselectTarget = if (!isLeftHalf) {
            {
                tapHaptic()
                callbacks.onDeleteReselectTarget()
            }
        } else {
            null
        },
        onSteerPointerChanged = onSteerPointerChanged,
        onHoneycombHoverCandidate = { idx -> callbacks.onPreviewCandidate(idx) },
        onHoneycombSelectCandidate = { idx ->
            tapHaptic()
            callbacks.onSelectCandidate(idx)
        },
        onHoneycombCancel = { callbacks.onCancelPreview() },
        onActivateHaptic = {
            if (hapticEnabled) {
                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.LONG_PRESS)
            }
        },
        onHoverTickHaptic = {
            if (hapticEnabled) {
                VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.SUBTLE_TICK)
            }
        },
        modifier = Modifier.matchParentSize(),
    )

    if (!isLeftHalf) {
        VoiceDictationOverlay(
            state = state,
            palette = palette,
            hapticEnabled = hapticEnabled,
            compact = true,
            onCancelZoneBoundsChanged = { bounds -> splitVoiceCancelZoneBoundsRoot = bounds },
            onFinishAndSave = { callbacks.onVoiceFinishAndSave() },
            onCancel = { callbacks.onVoiceCancel() },
            modifier = Modifier.matchParentSize(),
        )
    }
    }
}

/**
 * Glowing, tapered glide-typing ribbon drawn over the alpha keypad surface.
 * Displays the latest ~28 trajectory points with a translucent outer aura, vibrant core,
 * and crisp inner highlight that dissolves smoothly behind the finger.
 */
@Composable
private fun SwipeTrailCanvas(
    points: List<SwipePoint>,
    originOffset: Offset,
    accentColor: Color,
    modifier: Modifier = Modifier,
) {
    if (points.size < 2) return
    val visible = if (points.size > 30) points.subList(points.size - 30, points.size) else points
    Canvas(modifier = modifier) {
        val count = visible.size
        if (count < 2) return@Canvas
        val maxGlowPx = 15.dp.toPx()
        val maxCorePx = 6.5.dp.toPx()
        val maxInnerPx = 2.2.dp.toPx()

        for (i in 1 until count) {
            val t = i.toFloat() / (count - 1).toFloat()
            val alphaCurve = t * t
            val p0 = Offset(visible[i - 1].x - originOffset.x, visible[i - 1].y - originOffset.y)
            val p1 = Offset(visible[i].x - originOffset.x, visible[i].y - originOffset.y)

            drawLine(
                color = accentColor.copy(alpha = 0.24f * alphaCurve),
                start = p0,
                end = p1,
                strokeWidth = (2.dp.toPx() + maxGlowPx * t),
                cap = StrokeCap.Round,
            )
            drawLine(
                color = accentColor.copy(alpha = 0.78f * alphaCurve),
                start = p0,
                end = p1,
                strokeWidth = (1.2.dp.toPx() + maxCorePx * t),
                cap = StrokeCap.Round,
            )
            drawLine(
                color = Color.White.copy(alpha = 0.58f * alphaCurve),
                start = p0,
                end = p1,
                strokeWidth = (0.5.dp.toPx() + maxInnerPx * t),
                cap = StrokeCap.Round,
            )
        }
    }
}

/**
 * Traditional Centered Horizontal Candidate Strip shown ONLY when the host editor does not supply
 * CursorAnchorInfo caret coordinates (e.g. Antigravity WebView/PWA):
 * - **Center**: current selected character/word, auto-centered in the viewport on every cursor move.
 * - **Left of center**: English candidates (rank-1 EN immediately left of center; swipe right for more).
 * - **Right of center**: Chinese candidates (rank-1 ZH immediately right of center; swipe left for more).
 */
@Composable
private fun FallbackCandidateStrip(
    options: List<ReselectCandidateUi>,
    centerText: String,
    wholeSpanEnIndex: Int?,
    wholeSpanAltEnIndex: Int?,
    generation: Int,
    palette: KeyboardPalette,
    hapticEnabled: Boolean,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val view = LocalView.current
    val density = LocalDensity.current
    val partition = remember(options, centerText, wholeSpanEnIndex, wholeSpanAltEnIndex) {
        FallbackCandidateStripModel.build(
            options = options,
            centerText = centerText,
            wholeSpanEnIndex = wholeSpanEnIndex,
            wholeSpanAltEnIndex = wholeSpanAltEnIndex,
        )
    } ?: return

    val scrollState = rememberScrollState()
    var centerMidInRowPx by remember(generation) { mutableFloatStateOf(-1f) }

    BoxWithConstraints(
        modifier = modifier
            .height(40.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(palette.barBg)
            .border(0.5.dp, palette.hintText.copy(alpha = 0.16f), RoundedCornerShape(10.dp)),
        contentAlignment = Alignment.CenterStart,
    ) {
        val viewportWidthPx = with(density) { maxWidth.toPx() }
        val halfPadDp = (maxWidth * 0.5f - 28.dp).coerceAtLeast(16.dp)

        LaunchedEffect(generation, centerMidInRowPx, viewportWidthPx, scrollState.maxValue) {
            if (centerMidInRowPx > 0f && viewportWidthPx > 0f) {
                val targetScroll = (centerMidInRowPx - viewportWidthPx * 0.5f)
                    .roundToInt()
                    .coerceIn(0, scrollState.maxValue)
                scrollState.scrollTo(targetScroll)
            }
        }

        Row(
            modifier = Modifier
                .fillMaxSize()
                .horizontalScroll(scrollState),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            Spacer(modifier = Modifier.width(halfPadDp))

            partition.items.forEachIndexed { listIdx, item ->
                val isCenter = item.side == FallbackStripSide.CENTER_CURRENT
                val isLeftEn = item.side == FallbackStripSide.LEFT_EN
                val opt = item.candidate

                // Subtle vertical hairline divider separating Left EN | Center | Right ZH
                if (listIdx == partition.centerIndex && partition.centerIndex > 0) {
                    Box(
                        modifier = Modifier
                            .width(1.dp)
                            .height(16.dp)
                            .background(palette.hintText.copy(alpha = 0.24f)),
                    )
                }

                val chipBg = when {
                    isCenter -> palette.accentBg
                    isLeftEn -> palette.chipBg
                    else -> palette.keyBg
                }
                val chipBorder = when {
                    isCenter -> BorderStroke(1.dp, palette.accentBg)
                    isLeftEn -> BorderStroke(0.75.dp, palette.hintText.copy(alpha = 0.34f))
                    else -> BorderStroke(0.5.dp, palette.hintText.copy(alpha = 0.20f))
                }
                val chipFg = if (isCenter) palette.accentText else palette.keyText

                val chipModifier = Modifier
                    .height(30.dp)
                    .widthIn(min = if (isLeftEn) 44.dp else 36.dp)
                    .then(
                        if (isCenter) {
                            Modifier.onGloballyPositioned { coords ->
                                centerMidInRowPx = coords.positionInParent().x + coords.size.width * 0.5f
                            }
                        } else {
                            Modifier
                        }
                    )
                    .clip(RoundedCornerShape(15.dp))
                    .background(chipBg)
                    .border(chipBorder, RoundedCornerShape(15.dp))
                    .clickable {
                        if (hapticEnabled) {
                            VoidKeyHaptics.emit(view, true, VoidKeyHaptics.Kind.KEY_TAP)
                        }
                        if (!isCenter) {
                            onSelect(opt.index)
                        }
                    }
                    .padding(horizontal = if (isLeftEn) 10.dp else 11.dp)

                Box(
                    modifier = chipModifier,
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = opt.text,
                        color = chipFg,
                        fontSize = if (isLeftEn) 12.5.sp else 14.5.sp,
                        fontWeight = if (isCenter) FontWeight.Bold else FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                if (listIdx == partition.centerIndex && listIdx < partition.items.lastIndex) {
                    Box(
                        modifier = Modifier
                            .width(1.dp)
                            .height(16.dp)
                            .background(palette.hintText.copy(alpha = 0.24f)),
                    )
                }
            }

            Spacer(modifier = Modifier.width(halfPadDp))
        }
    }
}

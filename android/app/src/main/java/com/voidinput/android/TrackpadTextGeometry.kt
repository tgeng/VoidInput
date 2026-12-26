package com.voidinput.android

import kotlin.math.abs
import kotlin.math.hypot

/** Pure-Kotlin rectangle for visible text lines (100% JVM unit-testable without android.graphics.RectF stubs). */
data class LineBoundsF(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
    val centerY: Float get() = (top + bottom) * 0.5f
}

data class TrackedCharBox(
    val offset: Int,
    val char: Char,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val lineIndex: Int,
    val selectableForHoneycomb: Boolean,
) {
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
}

data class TrackedLine(
    val lineIndex: Int,
    val startOffset: Int,
    val endOffset: Int,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val chars: List<TrackedCharBox>,
) {
    val centerY: Float get() = (top + bottom) * 0.5f
}

enum class TrackpadInteractionMode {
    /** Standard Spacebar trackpad: aim between chars (I-beam -> move caret) or on a char (box -> Honeycomb). */
    CURSOR,
    /** Immediate re-press after Spacebar trackpad lift: select text between anchor and moving focus. */
    SELECT,
    /** Press-and-drag from Backspace: preview red delete range; actually delete ONLY on finger release. */
    DELETE_SELECT,
    /** Press-and-drag from Selection Edit Panel Left handle: mouse pointer starts at selectionStart, anchors selectionEnd. */
    SELECT_LEFT_EDGE,
    /** Press-and-drag from Selection Edit Panel Right handle: mouse pointer starts at selectionEnd, anchors selectionStart. */
    SELECT_RIGHT_EDGE;

    val isSelectionEdgeAdjust: Boolean
        get() = this == SELECT_LEFT_EDGE || this == SELECT_RIGHT_EDGE

    val isRangeSelect: Boolean
        get() = this == SELECT || this == SELECT_LEFT_EDGE || this == SELECT_RIGHT_EDGE
}

data class TrackpadTextLayout(
    val lines: List<TrackedLine>,
    val caretOffset: Int,
    val totalTextLength: Int,
    val hasAbsoluteOffsets: Boolean,
    val lineHeightPx: Float,
    val baseOffset: Int = 0,
    val editorBoundsWindow: LineBoundsF? = null,
) {
    /** True when the editor has text above the currently visible top line. */
    val hasTextAbove: Boolean
        get() {
            val first = lines.firstOrNull() ?: return false
            if (first.startOffset > 0 || baseOffset > 0) return true
            val eb = editorBoundsWindow
            return eb != null && first.top < eb.top - 4f
        }

    /** True when the editor has text below the currently visible bottom line. */
    val hasTextBelow: Boolean
        get() {
            val last = lines.lastOrNull() ?: return false
            if (last.endOffset < totalTextLength) return true
            val eb = editorBoundsWindow
            return eb != null && last.bottom > eb.bottom + 4f
        }

    /** True for single-line horizontally scrollable inputs with text off the left edge. */
    val hasTextLeft: Boolean
        get() {
            if (lines.size != 1) return false
            val line = lines[0]
            if (line.startOffset > 0 || baseOffset > 0) return true
            val eb = editorBoundsWindow
            return eb != null && line.left < eb.left - 4f
        }

    /** Resolve exact window-local `(x, y)` caret coordinate for an absolute text offset inside this layout. */
    fun resolveCaretPointForAbsoluteOffset(absOffset: Int): Pair<Float, Float>? {
        val local = absOffset - baseOffset
        if (local < 0 || local > totalTextLength) return null
        for (line in lines) {
            if (local in line.startOffset..line.endOffset) {
                val atChar = line.chars.firstOrNull { it.offset == local }
                if (atChar != null) return Pair(atChar.left, line.centerY)
                val prevChar = line.chars.firstOrNull { it.offset == local - 1 }
                if (prevChar != null) return Pair(prevChar.right, line.centerY)
                return Pair(if (local <= line.startOffset) line.left else line.right, line.centerY)
            }
        }
        val last = lines.lastOrNull() ?: return null
        if (local >= last.endOffset) return Pair(last.right, last.centerY)
        val first = lines.first()
        return Pair(first.left, first.centerY)
    }

    /** True for single-line horizontally scrollable inputs with text off the right edge. */
    val hasTextRight: Boolean
        get() {
            if (lines.size != 1) return false
            val line = lines[0]
            if (line.endOffset < totalTextLength) return true
            val eb = editorBoundsWindow
            return eb != null && line.right > eb.right + 4f
        }

    /** Average visual width units (CJK=2, ASCII=1) per visible line, for 1-line vertical edge scrolling. */
    fun estimatedVisualUnitsPerLine(defaultUnits: Int = 36): Int {
        val fullLines = lines.filter { it.chars.size >= 4 }
        if (fullLines.isEmpty()) return defaultUnits
        var maxUnits = 0
        for (line in fullLines) {
            var u = 0
            for (c in line.chars) {
                u += if (c.char.code > 0x7F) 2 else 1
            }
            if (u > maxUnits) maxUnits = u
        }
        return if (maxUnits >= 12) maxUnits.coerceIn(16, 60) else defaultUnits
    }
}

data class TrackedWordBox(
    val startOffset: Int,
    val endOffset: Int,
    val text: String,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val lineIndex: Int,
) {
    val width: Float get() = (right - left).coerceAtLeast(1f)
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f
}

enum class TrackpadHoverMode {
    /** Hovering directly on a character body (or English word bottom edit zone) -> highlight box; release moves caret & opens Honeycomb! */
    ON_CHAR,
    /** Hovering between two chars, at line start/end, or past sentence end -> vertical I-beam line; release moves caret only! */
    BETWEEN_CHARS,
    /** Fallback circular reticle when host app provides no text/cursor geometry */
    FREE_RETICLE,
}

data class TrackpadHoverTarget(
    val mode: TrackpadHoverMode,
    val targetOffset: Int,
    val charBox: TrackedCharBox? = null,
    /** Whole English word box when hovering on an English word's bottom edit zone (`ON_CHAR`) */
    val wordBox: TrackedWordBox? = null,
    /** Active English word box when hovering in its upper I-beam zone (`BETWEEN_CHARS`), used to render the bottom edit-bar cue */
    val hintWordBox: TrackedWordBox? = null,
    val beamX: Float = 0f,
    val beamTop: Float = 0f,
    val beamBottom: Float = 0f,
    val isAtSentenceEnd: Boolean = false,
)

/**
 * Plan A — 100% Official-API Host Text Geometry Recorder (`CursorAnchorInfo` only, zero hacks).
 *
 * Continuously records ground-truth character pixel advances, inner text left/right margins,
 * line pitch, and exact soft-wrap break offsets directly from the host editor's live
 * `CursorAnchorInfo` stream while the user types (both `getCharacterBounds` and caret Δx/Δy).
 *
 * Pure Kotlin (zero `android.*` imports) so all measurement & wrap-verification logic is
 * 100% JVM unit-testable.
 */
internal class HostTextMetricsRecorder {
    private data class WrapBreakFingerprint(
        val leftCtx: String,
        val rightCtx: String,
    )

    private val exactCharWidths = LinkedHashMap<Char, Float>(64)
    private val exactCharCounts = HashMap<Char, Int>(64)
    private val observedWrapBreaks = LinkedHashMap<Int, WrapBreakFingerprint>(32)

    var cjkCharWidthPx: Float = 0f
        private set
    private var cjkSampleCount: Int = 0

    var fullwidthPunctWidthPx: Float = 0f
        private set
    private var fullwidthPunctSampleCount: Int = 0

    var asciiScaleRatio: Float = 0f
        private set
    private var asciiScaleSampleCount: Int = 0

    var observedTextLeftScreen: Float? = null
        private set
    var observedTextRightScreen: Float? = null
        private set
    var observedLinePitchPx: Float = 0f
        private set

    var lastObservedSelStart: Int = -1
        private set
    private var lastSampleX: Float = Float.NaN
    private var lastSampleY: Float = Float.NaN
    private var lastTailBeforeCaret: String = ""

    companion object {
        private const val MAX_EXACT_CHARS = 128
        private const val MAX_WRAP_BREAKS = 64

        fun isCjkHanzi(ch: Char): Boolean {
            val c = ch.code
            return c in 0x4E00..0x9FFF || c in 0x3400..0x4DBF || c in 0xF900..0xFAFF
        }

        fun isFullwidthPunct(ch: Char): Boolean =
            ch == '，' || ch == '。' || ch == '！' || ch == '？' || ch == '；' || ch == '：' ||
                ch == '、' || ch == '（' || ch == '）' || ch == '《' || ch == '》' || ch == '「' ||
                ch == '」' || ch == '【' || ch == '】' || ch == '“' || ch == '”' || ch == '‘' ||
                ch == '’' || ch == '—' || ch == '…' || ch == '·' || ch == '～'

        private fun isAsciiWordCh(ch: Char): Boolean =
            (ch in 'a'..'z') || (ch in 'A'..'Z') || (ch in '0'..'9') || ch == '_' || ch == '\'' || ch == '-'
    }

    fun reset() {
        exactCharWidths.clear()
        exactCharCounts.clear()
        observedWrapBreaks.clear()
        cjkCharWidthPx = 0f
        cjkSampleCount = 0
        fullwidthPunctWidthPx = 0f
        fullwidthPunctSampleCount = 0
        asciiScaleRatio = 0f
        asciiScaleSampleCount = 0
        observedTextLeftScreen = null
        observedTextRightScreen = null
        observedLinePitchPx = 0f
        lastObservedSelStart = -1
        lastSampleX = Float.NaN
        lastSampleY = Float.NaN
        lastTailBeforeCaret = ""
    }

    fun hasMeasuredWidths(): Boolean =
        cjkCharWidthPx > 0f || fullwidthPunctWidthPx > 0f || exactCharWidths.isNotEmpty() || asciiScaleRatio > 0f

    /**
     * Returns true when the recorder has direct host-measured widths covering at least 80%
     * of the non-newline characters in `fullText[start..end)` (meaning we can trust host widths
     * directly without letting container-wide `visibleLineBounds` stretch/skew them).
     */
    fun coversText(fullText: String, start: Int, end: Int): Boolean {
        if (!hasMeasuredWidths()) return false
        var total = 0
        var covered = 0
        for (i in start until end) {
            val ch = fullText[i]
            if (ch == '\n' || ch == '\r') continue
            total++
            val isCovered = when {
                exactCharWidths.containsKey(ch) -> true
                isCjkHanzi(ch) -> cjkCharWidthPx > 0f
                isFullwidthPunct(ch) -> fullwidthPunctWidthPx > 0f || cjkCharWidthPx > 0f
                ch.code in 0x21..0x7E -> asciiScaleRatio > 0f && asciiScaleSampleCount >= 2
                else -> false
            }
            if (isCovered) covered++
        }
        return total > 0 && covered * 5 >= total * 4
    }

    private fun recordExactChar(ch: Char, widthPx: Float) {
        val prev = exactCharWidths[ch]
        val cnt = exactCharCounts[ch] ?: 0
        val alpha = if (cnt < 3) 0.5f else 0.25f
        val updated = if (prev != null) prev * (1f - alpha) + widthPx * alpha else widthPx
        if (prev == null && exactCharWidths.size >= MAX_EXACT_CHARS) {
            val oldest = exactCharWidths.keys.firstOrNull()
            if (oldest != null) {
                exactCharWidths.remove(oldest)
                exactCharCounts.remove(oldest)
            }
        }
        exactCharWidths[ch] = updated
        exactCharCounts[ch] = (cnt + 1).coerceAtMost(1000)
    }

    private fun recordCjkWidth(widthPx: Float, lineHeightPx: Float) {
        val minW = (lineHeightPx * 0.35f).coerceAtLeast(8f)
        val maxW = (lineHeightPx * 1.45f).coerceAtLeast(24f)
        if (widthPx !in minW..maxW) return
        val alpha = if (cjkSampleCount < 4) 0.5f else 0.25f
        cjkCharWidthPx = if (cjkCharWidthPx > 0f) {
            cjkCharWidthPx * (1f - alpha) + widthPx * alpha
        } else {
            widthPx
        }
        cjkSampleCount = (cjkSampleCount + 1).coerceAtMost(1000)
    }

    private fun recordFullwidthPunctWidth(ch: Char, widthPx: Float, lineHeightPx: Float) {
        val minW = (lineHeightPx * 0.18f).coerceAtLeast(4f)
        val maxW = (lineHeightPx * 1.45f).coerceAtLeast(24f)
        if (widthPx !in minW..maxW) return
        recordExactChar(ch, widthPx)
        val alpha = if (fullwidthPunctSampleCount < 4) 0.5f else 0.25f
        fullwidthPunctWidthPx = if (fullwidthPunctWidthPx > 0f) {
            fullwidthPunctWidthPx * (1f - alpha) + widthPx * alpha
        } else {
            widthPx
        }
        fullwidthPunctSampleCount = (fullwidthPunctSampleCount + 1).coerceAtMost(1000)
    }

    private fun recordAsciiWidth(ch: Char, widthPx: Float, paintWidthPx: Float, lineHeightPx: Float) {
        val maxW = (lineHeightPx * 1.6f).coerceAtLeast(20f)
        if (widthPx !in 1.5f..maxW) return
        recordExactChar(ch, widthPx)
        if (ch != ' ' && paintWidthPx > 1.5f) {
            val ratio = widthPx / paintWidthPx
            if (ratio in 0.55f..1.65f) {
                val alpha = if (asciiScaleSampleCount < 4) 0.5f else 0.25f
                asciiScaleRatio = if (asciiScaleRatio > 0f) {
                    asciiScaleRatio * (1f - alpha) + ratio * alpha
                } else {
                    ratio
                }
                asciiScaleSampleCount = (asciiScaleSampleCount + 1).coerceAtMost(1000)
            }
        }
    }

    /**
     * Record a ground-truth character bounding width directly from
     * `CursorAnchorInfo.getCharacterBounds(index)` (in screen coordinates).
     * Separates CJK Hanzi, fullwidth punctuation, and ASCII/space so narrow Latin glyphs
     * with `letterSpacing` can NEVER skew Hanzi width!
     */
    fun recordCharacterBounds(
        ch: Char,
        actualWidthPx: Float,
        paintWidthPx: Float,
        lineHeightPx: Float,
    ) {
        if (ch == '\n' || ch == '\r' || actualWidthPx <= 1.5f || lineHeightPx <= 4f) return
        when {
            isCjkHanzi(ch) -> recordCjkWidth(actualWidthPx, lineHeightPx)
            isFullwidthPunct(ch) -> recordFullwidthPunctWidth(ch, actualWidthPx, lineHeightPx)
            ch.code in 0x20..0x7E -> recordAsciiWidth(ch, actualWidthPx, paintWidthPx, lineHeightPx)
            !ch.isWhitespace() -> {
                if (actualWidthPx in 2f..(lineHeightPx * 1.8f)) {
                    recordExactChar(ch, actualWidthPx)
                }
            }
        }
    }

    /**
     * Record a live caret observation `(screenX, screenY)` from `onUpdateCursorAnchorInfo`.
     * Learns:
     * 1. Exact inner text left margin at `selStart == 0` or right after `'\n'`.
     * 2. Exact per-character / CJK em-square pixel advances from continuous same-line typing Δx.
     * 3. Exact soft-wrap right margin, line pitch, and fingerprinted soft-wrap break offsets
     *    whenever continuous typing wraps to the next visual line without a `'\n'`.
     */
    fun recordCaretSample(
        screenX: Float,
        screenY: Float,
        lineHeightPx: Float,
        selStart: Int,
        textBeforeCaret: String?,
        paintMeasure: (String) -> Float,
    ) {
        if (screenX.isNaN() || screenY.isNaN() || selStart < 0 || lineHeightPx <= 4f) return
        val before = textBeforeCaret ?: if (selStart == 0) "" else null

        // 1. Exact inner text left margin at offset 0 or right after a hard newline
        if (selStart == 0 || (before != null && before.endsWith('\n'))) {
            val prevLeft = observedTextLeftScreen
            observedTextLeftScreen = if (prevLeft != null && abs(screenX - prevLeft) <= 12f) {
                prevLeft * 0.5f + screenX * 0.5f
            } else {
                screenX
            }
        }

        val prevSel = lastObservedSelStart
        val prevX = lastSampleX
        val prevY = lastSampleY
        val prevTail = lastTailBeforeCaret

        // Chrome/WebView async double-packet guard:
        // 1) If selectionStart changed while (screenX, screenY) stayed bit-for-bit identical (< 0.75px),
        //    the host sent the new selection with the PREVIOUS caret's coordinates (2-6ms before Blink
        //    commits the new layout frame). Ignore this intermediate packet so prevSel/prevX stay intact
        //    for the real coordinates that arrive milliseconds later.
        if (prevSel >= 0 && selStart != prevSel && !prevX.isNaN() && !prevY.isNaN()) {
            if (abs(screenX - prevX) < 0.75f && abs(screenY - prevY) < 0.75f) {
                return
            }
        }
        // 2) Conversely, Chrome also emits the NEW coordinates ~6ms BEFORE incrementing selectionStart
        //    (selStart == prevSel && prevSel > 0 while screenX already jumped to the next glyph).
        //    Do not overwrite lastSampleX/Y on same-offset mid-typing geometry packets, otherwise the
        //    immediately following (selStart = prevSel + 1) packet sees dx == 0 and misses calibration.
        if (prevSel > 0 && selStart == prevSel && !prevX.isNaN() && !prevY.isNaN()) {
            val sameLineTol = (lineHeightPx * 0.38f).coerceAtLeast(6f)
            if (abs(screenY - prevY) <= sameLineTol && abs(screenX - prevX) > 1.5f) {
                return
            }
        }

        if (before != null && prevSel >= 0 && !prevX.isNaN() && !prevY.isNaN()) {
            val delta = selStart - prevSel
            if (delta in 1..6 && before.length >= delta) {
                val added = before.substring(before.length - delta)
                val prefixBeforeAdded = before.substring(0, before.length - delta)
                // Prefix continuity guard: reject composing rewrites (e.g. ghost 'w' -> '我们') or cursor jumps!
                val cmpLen = minOf(prevTail.length, prefixBeforeAdded.length)
                val continuous = when {
                    prevSel == 0 -> true
                    cmpLen == 0 -> false
                    else -> prefixBeforeAdded.endsWith(prevTail.substring(prevTail.length - cmpLen))
                }
                if (continuous) {
                    val dy = screenY - prevY
                    val sameLineTol = (lineHeightPx * 0.38f).coerceAtLeast(6f)
                    if (abs(dy) <= sameLineTol && !added.contains('\n') && !added.contains('\r')) {
                        // 2. Continuous same-line typing -> direct ground-truth pixel advance!
                        val dx = screenX - prevX
                        if (dx > 1.5f) {
                            recordContinuousAdvance(added, dx, lineHeightPx, paintMeasure)
                        }
                    } else if (dy in (lineHeightPx * 0.65f)..(lineHeightPx * 2.2f)) {
                        // Moved down 1 visual line -> learn exact line pitch!
                        observedLinePitchPx = if (observedLinePitchPx > 0f) {
                            observedLinePitchPx * 0.6f + dy * 0.4f
                        } else {
                            dy
                        }
                        if (!added.contains('\n') && !added.contains('\r') && prevX - screenX > lineHeightPx * 2.5f) {
                            // 3. Genuine soft wrap without '\n' -> learn right margin & exact break offset!
                            recordSoftWrapBreak(
                                prevSel = prevSel,
                                selStart = selStart,
                                prevX = prevX,
                                newX = screenX,
                                lineHeightPx = lineHeightPx,
                                textBeforeCaret = before,
                                paintMeasure = paintMeasure,
                            )
                        }
                    }
                }
            }
        }

        lastObservedSelStart = selStart
        lastSampleX = screenX
        lastSampleY = screenY
        if (before != null) {
            lastTailBeforeCaret = if (before.length <= 4) before else before.substring(before.length - 4)
        } else {
            lastTailBeforeCaret = ""
        }
    }

    private fun recordContinuousAdvance(
        added: String,
        dx: Float,
        lineHeightPx: Float,
        paintMeasure: (String) -> Float,
    ) {
        if (added.length == 1) {
            val ch = added[0]
            recordCharacterBounds(ch, dx, paintMeasure(ch.toString()), lineHeightPx)
            return
        }
        // Homogeneous CJK Hanzi phrase (e.g. 2-4 char Xiaohe commit) -> exact em-square width = dx / N!
        if (added.all { isCjkHanzi(it) }) {
            recordCjkWidth(dx / added.length.toFloat(), lineHeightPx)
            return
        }
        // Homogeneous fullwidth punctuation
        if (added.all { isFullwidthPunct(it) }) {
            val avg = dx / added.length.toFloat()
            for (ch in added) {
                recordFullwidthPunctWidth(ch, avg, lineHeightPx)
            }
            return
        }
        // All characters except 1 already have known widths -> solve exact residual for the 1 unknown char!
        var unknownIdx = -1
        var knownSum = 0f
        for (i in added.indices) {
            val ch = added[i]
            val knownW = lookupKnownWidthOrNull(ch)
            if (knownW != null) {
                knownSum += knownW
            } else if (unknownIdx < 0) {
                unknownIdx = i
            } else {
                unknownIdx = -2
                break
            }
        }
        if (unknownIdx >= 0) {
            val residual = dx - knownSum
            val ch = added[unknownIdx]
            if (residual > 1.5f) {
                recordCharacterBounds(ch, residual, paintMeasure(ch.toString()), lineHeightPx)
            }
        }
    }

    private fun recordSoftWrapBreak(
        prevSel: Int,
        selStart: Int,
        prevX: Float,
        newX: Float,
        lineHeightPx: Float,
        textBeforeCaret: String,
        paintMeasure: (String) -> Float,
    ) {
        // Record observed right edge right before the soft-wrap jump
        val prevRight = observedTextRightScreen
        observedTextRightScreen = when {
            prevRight == null -> prevX
            prevX > prevRight -> prevRight * 0.4f + prevX * 0.6f
            abs(prevX - prevRight) <= lineHeightPx * 1.5f -> prevRight * 0.7f + prevX * 0.3f
            else -> prevRight
        }

        val delta = selStart - prevSel
        // Default break offset is `prevSel` (CJK/character wrap). If the caret ends inside an ASCII word
        // that wrapped as a whole onto the new line, compare wrapped width against (newX - observedTextLeftScreen)!
        var breakOffset = prevSel
        val deltaIdxInBefore = textBeforeCaret.length - delta
        var wordStartIdxInBefore = textBeforeCaret.length
        while (wordStartIdxInBefore > 0 && isAsciiWordCh(textBeforeCaret[wordStartIdxInBefore - 1])) {
            wordStartIdxInBefore--
        }
        val leftMargin = observedTextLeftScreen
        if (wordStartIdxInBefore < deltaIdxInBefore) {
            val wDelta = measureSpan(textBeforeCaret, deltaIdxInBefore, textBeforeCaret.length, paintMeasure)
            val wWord = measureSpan(textBeforeCaret, wordStartIdxInBefore, textBeforeCaret.length, paintMeasure)
            if (leftMargin != null) {
                val actualWrappedW = (newX - leftMargin).coerceAtLeast(0f)
                if (abs(actualWrappedW - wWord) + 4f < abs(actualWrappedW - wDelta)) {
                    breakOffset = selStart - (textBeforeCaret.length - wordStartIdxInBefore)
                }
            } else {
                // Without left margin yet, whole ASCII word wrap is the standard Android StaticLayout rule
                breakOffset = selStart - (textBeforeCaret.length - wordStartIdxInBefore)
            }
        }

        val breakIdxInBefore = textBeforeCaret.length - (selStart - breakOffset)
        if (breakIdxInBefore in 1 until textBeforeCaret.length) {
            if (leftMargin == null) {
                val wrappedW = measureSpan(textBeforeCaret, breakIdxInBefore, textBeforeCaret.length, paintMeasure)
                val estLeft = newX - wrappedW
                if (estLeft >= 0f && estLeft < prevX - lineHeightPx * 2f) {
                    observedTextLeftScreen = estLeft
                }
            }
            val leftStart = (breakIdxInBefore - 4).coerceAtLeast(0)
            val rightEnd = (breakIdxInBefore + 3).coerceAtMost(textBeforeCaret.length)
            val fp = WrapBreakFingerprint(
                leftCtx = textBeforeCaret.substring(leftStart, breakIdxInBefore),
                rightCtx = textBeforeCaret.substring(breakIdxInBefore, rightEnd),
            )
            if (!observedWrapBreaks.containsKey(breakOffset) && observedWrapBreaks.size >= MAX_WRAP_BREAKS) {
                val oldest = observedWrapBreaks.keys.firstOrNull()
                if (oldest != null) observedWrapBreaks.remove(oldest)
            }
            observedWrapBreaks[breakOffset] = fp
        }
    }

    private fun measureSpan(s: String, from: Int, to: Int, paintMeasure: (String) -> Float): Float {
        var sum = 0f
        for (i in from until to) {
            val ch = s[i]
            if (ch != '\n' && ch != '\r') {
                sum += measureChar(ch, paintMeasure(ch.toString()))
            }
        }
        return sum
    }

    private fun lookupKnownWidthOrNull(ch: Char): Float? {
        exactCharWidths[ch]?.let { return it }
        if (isCjkHanzi(ch) && cjkCharWidthPx > 0f) return cjkCharWidthPx
        if (isFullwidthPunct(ch) && fullwidthPunctWidthPx > 0f) return fullwidthPunctWidthPx
        return null
    }

    /**
     * Measure a single character using host-observed ground-truth pixel width, falling back
     * gracefully to Paint measurement (with ASCII-only scaling when available).
     */
    fun measureChar(ch: Char, fallbackPaintWidth: Float): Float {
        if (ch == '\n' || ch == '\r') return 0f
        exactCharWidths[ch]?.let { return it.coerceAtLeast(2f) }
        if (isCjkHanzi(ch) && cjkCharWidthPx > 0f) {
            return cjkCharWidthPx.coerceAtLeast(2f)
        }
        if (isFullwidthPunct(ch)) {
            if (fullwidthPunctWidthPx > 0f) return fullwidthPunctWidthPx.coerceAtLeast(2f)
            if (cjkCharWidthPx > 0f) return cjkCharWidthPx.coerceAtLeast(2f)
        }
        if (ch.code in 0x21..0x7E && asciiScaleRatio > 0f) {
            return (fallbackPaintWidth * asciiScaleRatio).coerceAtLeast(2f)
        }
        return fallbackPaintWidth.coerceAtLeast(2f)
    }

    /**
     * Return ONLY soft-wrap break offsets whose surrounding context fingerprint still matches
     * `fullText` verbatim — edits to earlier text automatically invalidate stale offsets!
     */
    fun getVerifiedWrapBreaks(fullText: String): Set<Int> {
        if (observedWrapBreaks.isEmpty() || fullText.isEmpty()) return emptySet()
        val out = HashSet<Int>(observedWrapBreaks.size)
        for ((offset, fp) in observedWrapBreaks) {
            if (offset !in 1 until fullText.length) continue
            if (fp.leftCtx.isNotEmpty()) {
                if (offset < fp.leftCtx.length) continue
                if (!fullText.regionMatches(offset - fp.leftCtx.length, fp.leftCtx, 0, fp.leftCtx.length)) continue
            }
            if (fp.rightCtx.isNotEmpty()) {
                if (offset + fp.rightCtx.length > fullText.length) continue
                if (!fullText.regionMatches(offset, fp.rightCtx, 0, fp.rightCtx.length)) continue
            }
            out.add(offset)
        }
        return out
    }
}

internal object TrackpadTextLayoutBuilder {
    private const val MAX_WINDOW_SIDE_CHARS = 480

    fun isSelectableForHoneycomb(ch: Char): Boolean {
        if (ch.isWhitespace() || ch == '\n' || ch == '\r' || ch == '\u00A0') return false
        val code = ch.code
        if (code in 0x4E00..0x9FFF || code in 0x3400..0x4DBF) return true
        if (ch in 'a'..'z' || ch in 'A'..'Z' || ch in '0'..'9') return true
        return false
    }

    /**
     * Reconstruct per-character screen/window bounding boxes around the live editing caret.
     *
     * - When API 34+ [visibleLineBoundsWindow] is available, fits each visible line's characters
     *   strictly to its exact `[left, right]` bounds and pins the caret line directly to
     *   [caretWindowX] (zero cumulative width drift!).
     * - When [visibleLineBoundsWindow] is unavailable (e.g. Chrome/WebView/API < 34), builds an
     *   accurate caret-anchored layout using [measureCharWidth] and [viewportLeft]..[viewportRight].
     * - When [hostMetrics] (Plan A `HostTextMetricsRecorder`) is supplied, uses host-measured
     *   ground-truth char widths, inner margins, line pitch, and fingerprinted soft-wrap breaks!
     */
    fun build(
        fullText: String,
        caretOffset: Int,
        hasAbsoluteOffsets: Boolean,
        caretWindowX: Float,
        caretWindowY: Float,
        lineHeightPx: Float,
        visibleLineBoundsWindow: List<LineBoundsF>,
        viewportLeft: Float,
        viewportRight: Float,
        measureCharWidth: (String) -> Float,
        measuredLinePitchPx: Float = 0f,
        charWidthCalibrationScale: Float = 0f,
        hostMetrics: HostTextMetricsRecorder? = null,
        winX: Float = 0f,
    ): TrackpadTextLayout? {
        if (fullText.isEmpty()) return null
        val safeCaret = caretOffset.coerceIn(0, fullText.length)
        val safeLineH = lineHeightPx.coerceAtLeast(16f)

        val winStart = (safeCaret - MAX_WINDOW_SIDE_CHARS).coerceAtLeast(0)
        val winEnd = (safeCaret + MAX_WINDOW_SIDE_CHARS).coerceAtMost(fullText.length)
        val widths = FloatArray(winEnd - winStart)
        val useHostWidths = hostMetrics != null && hostMetrics.hasMeasuredWidths()
        val trustDirectWidths = hostMetrics != null && hostMetrics.coversText(fullText, winStart, winEnd)
        val verifiedWrapBreaks = hostMetrics?.getVerifiedWrapBreaks(fullText) ?: emptySet()
        val preScale = if (!useHostWidths && charWidthCalibrationScale in 0.45f..2.2f) charWidthCalibrationScale else 1f
        for (i in winStart until winEnd) {
            val ch = fullText[i]
            widths[i - winStart] = if (ch == '\n' || ch == '\r') {
                0f
            } else if (useHostWidths) {
                hostMetrics.measureChar(ch, measureCharWidth(ch.toString())).coerceAtLeast(2f)
            } else {
                (measureCharWidth(ch.toString()) * preScale).coerceAtLeast(2f)
            }
        }
        fun charWidth(idx: Int): Float =
            if (idx in winStart until winEnd) widths[idx - winStart] else safeLineH * 0.6f

        val sortedVisible = visibleLineBoundsWindow
            .filter { it.height > 4f && it.right >= it.left }
            .sortedBy { it.top }

        if (sortedVisible.isNotEmpty()) {
            return buildFromVisibleLineBounds(
                fullText = fullText,
                winStart = winStart,
                winEnd = winEnd,
                safeCaret = safeCaret,
                hasAbsoluteOffsets = hasAbsoluteOffsets,
                caretWindowX = caretWindowX,
                caretWindowY = caretWindowY,
                lineHeightPx = safeLineH,
                visibleLines = sortedVisible,
                widths = widths,
                trustDirectWidths = trustDirectWidths,
                verifiedWrapBreaks = verifiedWrapBreaks,
            )
        }

        val learnedPitch = hostMetrics?.observedLinePitchPx ?: 0f
        val effectivePitch = when {
            measuredLinePitchPx > safeLineH * 0.85f && measuredLinePitchPx < safeLineH * 2.2f -> measuredLinePitchPx
            learnedPitch > safeLineH * 0.85f && learnedPitch < safeLineH * 2.2f -> learnedPitch
            else -> safeLineH
        }
        val learnedLeft = hostMetrics?.observedTextLeftScreen?.minus(winX)
            ?.takeIf { it in (viewportLeft - 32f)..(viewportRight - 60f) }
        val effectiveWrapLeft = learnedLeft ?: viewportLeft
        val learnedRight = hostMetrics?.observedTextRightScreen?.minus(winX)
            ?.takeIf { it > effectiveWrapLeft + 60f && it <= viewportRight + 48f }
        val effectiveWrapRight = (learnedRight ?: viewportRight).coerceAtLeast(effectiveWrapLeft + 80f)

        return buildCaretAnchoredFallback(
            fullText = fullText,
            winStart = winStart,
            winEnd = winEnd,
            safeCaret = safeCaret,
            hasAbsoluteOffsets = hasAbsoluteOffsets,
            caretWindowX = caretWindowX,
            caretWindowY = caretWindowY,
            lineHeightPx = safeLineH,
            linePitchPx = effectivePitch,
            wrapLeft = effectiveWrapLeft,
            wrapRight = effectiveWrapRight,
            hasLearnedLeftMargin = learnedLeft != null,
            verifiedWrapBreaks = verifiedWrapBreaks,
            charWidth = ::charWidth,
        )
    }

    private fun sumWidths(fullText: String, from: Int, to: Int, charWidth: (Int) -> Float): Float {
        var sum = 0f
        for (i in from until to) {
            if (fullText[i] != '\n' && fullText[i] != '\r') {
                sum += charWidth(i)
            }
        }
        return sum
    }

    private fun findPrevNewlineAfter(fullText: String, minIdx: Int, fromExclusive: Int): Int {
        var i = fromExclusive
        while (i > minIdx) {
            if (fullText[i - 1] == '\n') return i
            i--
        }
        return minIdx
    }

    private fun findNextNewlineAtOrEnd(fullText: String, maxIdx: Int, fromInclusive: Int): Int {
        var i = fromInclusive
        while (i < maxIdx) {
            if (fullText[i] == '\n') return i
            i++
        }
        return maxIdx
    }

    private fun isProhibitedLineStartPunct(ch: Char): Boolean =
        ch == '，' || ch == '。' || ch == '！' || ch == '？' || ch == '；' || ch == '：' ||
            ch == '、' || ch == '）' || ch == '》' || ch == '」' || ch == '】' || ch == '”' ||
            ch == '’' || ch == ',' || ch == '.' || ch == '!' || ch == '?' || ch == ';' ||
            ch == ':' || ch == ')' || ch == ']' || ch == '}'

    private fun isAsciiWordCh(ch: Char): Boolean =
        (ch in 'a'..'z') || (ch in 'A'..'Z') || (ch in '0'..'9') || ch == '_'

    /**
     * Globally optimal O(K * N) dynamic-programming line partitioner:
     * Assigns `fullText[rangeStart..rangeEnd)` across `targetWidths.size` consecutive visual lines
     * minimizing total squared width discrepancy while respecting hard `\n` breaks, English whole-word
     * wrapping, and CJK kinsoku closing-punctuation rules. Eliminates cumulative multi-line drift!
     */
    private fun partitionLinesGlobally(
        fullText: String,
        rangeStart: Int,
        rangeEnd: Int,
        targetWidths: FloatArray,
        charWidth: (Int) -> Float,
        avgCharW: Float,
        allowShortLastLine: Boolean,
        verifiedWrapBreaks: Set<Int> = emptySet(),
    ): List<Pair<Int, Int>>? {
        val k = targetWidths.size
        val n = rangeEnd - rangeStart
        if (k <= 0 || n < 0 || k > 24 || n > 640) return null
        if (k == 1) return listOf(Pair(rangeStart, rangeEnd))

        val prefixW = FloatArray(n + 1)
        val nlPrefix = IntArray(n + 1)
        for (i in 0 until n) {
            val ch = fullText[rangeStart + i]
            prefixW[i + 1] = prefixW[i] + if (ch == '\n' || ch == '\r') 0f else charWidth(rangeStart + i)
            nlPrefix[i + 1] = nlPrefix[i] + if (ch == '\n') 1 else 0
        }

        val inf = Float.POSITIVE_INFINITY
        // dp[li][pos] = min cost to cover rangeStart..(rangeStart+pos) using lines 0..li
        // where `pos` is the start index of line (li + 1), already skipping any '\n' that ended line li.
        val dp = Array(k + 1) { FloatArray(n + 1) { inf } }
        val prevPos = Array(k + 1) { IntArray(n + 1) { -1 } }
        val lineEndPos = Array(k + 1) { IntArray(n + 1) { -1 } }
        dp[0][0] = 0f

        val safeAvgW = avgCharW.coerceAtLeast(8f)
        val kinsokuPen = (safeAvgW * 0.95f) * (safeAvgW * 0.95f)
        val midWordPen = (safeAvgW * 1.65f) * (safeAvgW * 1.65f)
        val verifiedBreakBonus = (safeAvgW * safeAvgW) * 0.95f

        for (li in 0 until k) {
            val targetW = targetWidths[li].coerceAtLeast(0f)
            val isLast = li == k - 1
            for (start in 0..n) {
                val baseCost = dp[li][start]
                if (!baseCost.isFinite()) continue

                if (isLast) {
                    // Last line must consume everything to `n` without crossing any remaining '\n'
                    if (nlPrefix[n] > nlPrefix[start]) continue
                    val w = prefixW[n] - prefixW[start]
                    val diff = if (allowShortLastLine && w <= targetW) 0f else (w - targetW)
                    var cost = baseCost + diff * diff
                    if (w > targetW * 1.18f + safeAvgW) {
                        val over = w - (targetW * 1.18f + safeAvgW)
                        cost += over * over * 2f
                    }
                    if (cost < dp[k][n]) {
                        dp[k][n] = cost
                        prevPos[k][n] = start
                        lineEndPos[k][n] = n
                    }
                    continue
                }

                // Candidate 1: hard newline inside this paragraph (stops immediately at first '\n' after `start`)
                var firstNl = -1
                for (p in start until n) {
                    if (fullText[rangeStart + p] == '\n') {
                        firstNl = p
                        break
                    }
                }
                val maxEnd = if (firstNl >= 0) firstNl else n
                if (firstNl >= 0) {
                    val w = prefixW[firstNl] - prefixW[start]
                    // A hard '\n' line can be legitimately shorter than container width (zero underfill cost)
                    val over = (w - targetW * 1.06f).coerceAtLeast(0f)
                    val cost = baseCost + over * over * 2.5f
                    val nextStart = firstNl + 1
                    if (cost < dp[li + 1][nextStart]) {
                        dp[li + 1][nextStart] = cost
                        prevPos[li + 1][nextStart] = start
                        lineEndPos[li + 1][nextStart] = firstNl
                    }
                }

                // Candidate 2: soft-wrap breaks within [start..maxEnd] around targetW
                // Binary search approximate index where prefixW[end] - prefixW[start] ~= targetW
                val wantW = prefixW[start] + targetW
                var lo = start
                var hi = maxEnd
                while (lo < hi) {
                    val mid = (lo + hi) ushr 1
                    if (prefixW[mid] < wantW) lo = mid + 1 else hi = mid
                }
                val winLo = (lo - 6).coerceAtLeast(start)
                val winHi = (lo + 6).coerceAtMost(maxEnd)

                fun evalSoftEnd(end: Int) {
                    if (end == firstNl) return // already evaluated as hard newline
                    val w = prefixW[end] - prefixW[start]
                    val diff = w - targetW
                    val isVerified = end in (start + 1) until maxEnd &&
                        (rangeStart + end) in verifiedWrapBreaks &&
                        w <= targetW * 1.15f + safeAvgW &&
                        w >= targetW * 0.25f
                    var cost = if (isVerified) {
                        // Ground-truth observed host soft-wrap break: strongly reward even if container
                        // bounds include right-edge rag (e.g. English whole-word wrap or container-wide EditText)!
                        baseCost + (diff * diff) * 0.12f - verifiedBreakBonus
                    } else {
                        baseCost + diff * diff
                    }
                    if (w > targetW * 1.14f + safeAvgW * 0.5f) {
                        val over = w - (targetW * 1.14f + safeAvgW * 0.5f)
                        cost += over * over * 2.5f
                    }
                    if (!isVerified && end in (start + 1) until maxEnd) {
                        val prevCh = fullText[rangeStart + end - 1]
                        val nextCh = fullText[rangeStart + end]
                        if (isProhibitedLineStartPunct(nextCh)) {
                            cost += kinsokuPen
                        }
                        if (isAsciiWordCh(prevCh) && isAsciiWordCh(nextCh)) {
                            cost += midWordPen
                        }
                        if (prevCh == ' ') {
                            cost -= safeAvgW * safeAvgW * 0.08f
                        }
                    }
                    if (cost < dp[li + 1][end]) {
                        dp[li + 1][end] = cost
                        prevPos[li + 1][end] = start
                        lineEndPos[li + 1][end] = end
                    }
                }

                for (end in winLo..winHi) {
                    evalSoftEnd(end)
                }
                if (verifiedWrapBreaks.isNotEmpty()) {
                    for (vb in verifiedWrapBreaks) {
                        val relEnd = vb - rangeStart
                        if (relEnd in (start + 1) until maxEnd && (relEnd < winLo || relEnd > winHi)) {
                            evalSoftEnd(relEnd)
                        }
                    }
                }
            }
        }

        if (!dp[k][n].isFinite()) return null
        val out = ArrayList<Pair<Int, Int>>(k)
        var cur = n
        for (li in k downTo 1) {
            val s = prevPos[li][cur]
            val e = lineEndPos[li][cur]
            if (s < 0 || e < s) return null
            out.add(Pair(rangeStart + s, rangeStart + e))
            cur = s
        }
        out.reverse()
        return out
    }

    /**
     * Calibrate Paint-measured character widths against ground-truth visible line bounds and
     * caret insertion X so font family, Compose letterSpacing (e.g. 0.5sp), and unpopulated
     * textAppearanceInfo never cause cumulative multi-line wrapping drift!
     */
    private fun calibrateWidthsToVisibleLines(
        fullText: String,
        winStart: Int,
        winEnd: Int,
        safeCaret: Int,
        caretWindowX: Float,
        caretLineIdx: Int,
        visibleLines: List<LineBoundsF>,
        widths: FloatArray,
    ): Float {
        fun rawWidth(idx: Int): Float = if (idx in winStart until winEnd) widths[idx - winStart] else 0f

        val caretLb = visibleLines[caretLineIdx]
        val leftTargetW = (caretWindowX - caretLb.left).coerceAtLeast(0f)
        val rightTargetW = (caretLb.right - caretWindowX).coerceAtLeast(0f)
        val maxLineW = visibleLines.maxOfOrNull { it.width }?.coerceAtLeast(80f) ?: 300f

        // Signal 1: Exact caret-line segment between previous '\n' (or 0) and safeCaret
        // Whenever the text since previous '\n' clearly fits on 1 line (not wrapped across multiple lines),
        // (caretWindowX - caretLb.left) / rawSum is an exact, zero-error measurement of this editor's font scale!
        var caretSegScale: Float? = null
        val prevNlStart = findPrevNewlineAfter(fullText, winStart, safeCaret)
        if (safeCaret > prevNlStart && leftTargetW > 4f) {
            val rawLeft = sumWidths(fullText, prevNlStart, safeCaret, ::rawWidth)
            if (rawLeft > 2f) {
                val cand = leftTargetW / rawLeft
                val likelySingleLine = (caretLineIdx == 0 && prevNlStart == 0) ||
                    (prevNlStart > winStart && fullText[prevNlStart - 1] == '\n' && rawLeft <= maxLineW * 0.94f && cand in 0.68f..1.55f) ||
                    (prevNlStart == 0 && leftTargetW < maxLineW * 0.90f && rawLeft <= maxLineW * 0.96f && cand in 0.68f..1.55f)
                if (likelySingleLine && cand in 0.50f..1.80f) {
                    caretSegScale = cand
                }
            }
        }
        // Signal 1B: Scrolled multi-line caret paragraph conservation!
        // When scrolled down (winStart > 0) and the caret's paragraph [prevNlStart..safeCaret)
        // soft-wrapped across 2..4 tight visible lines (e.g. "(cd android && ./gradlew\nassembleD"),
        // sum the wrapped lines' exact tight widths (refusing to absorb short hard-'\n' lines like
        // "•" or "测)。" whose width < 52% of maxLineW) to calibrate bold/custom fonts accurately!
        if (caretSegScale == null &&
            safeCaret > prevNlStart &&
            prevNlStart > winStart &&
            fullText[prevNlStart - 1] == '\n' &&
            caretLineIdx >= 1
        ) {
            val minLineW = visibleLines.minOfOrNull { it.width } ?: maxLineW
            val hasTightLineBounds = minLineW < maxLineW * 0.85f
            val rawLeft = sumWidths(fullText, prevNlStart, safeCaret, ::rawWidth)
            if (hasTightLineBounds && rawLeft > maxLineW * 0.68f) {
                var bestMultiScale: Float? = null
                var bestMultiErr = Float.MAX_VALUE
                var visAccum = leftTargetW
                val maxSpan = minOf(4, caretLineIdx + 1)
                for (spanLines in 2..maxSpan) {
                    val aboveW = visibleLines[caretLineIdx - spanLines + 1].width
                    // An interior soft-wrapped line must be substantially filled; stop immediately
                    // before short hard-'\n' lines (like "•" or "测)。") so they are never absorbed!
                    if (aboveW < maxLineW * 0.52f) break
                    visAccum += aboveW
                    val cand = visAccum / rawLeft
                    if (cand in 0.72f..1.48f) {
                        val err = abs(cand - 1f)
                        if (err < bestMultiErr) {
                            bestMultiErr = err
                            bestMultiScale = cand
                        }
                    }
                }
                if (bestMultiScale != null) {
                    caretSegScale = bestMultiScale
                }
            }
        }
        if (caretSegScale == null && rightTargetW > 4f) {
            val nextNlEnd = findNextNewlineAtOrEnd(fullText, winEnd, safeCaret)
            if (nextNlEnd > safeCaret) {
                val rawRight = sumWidths(fullText, safeCaret, nextNlEnd, ::rawWidth)
                if (rawRight > 2f) {
                    val cand = rightTargetW / rawRight
                    val likelySingleLine = (nextNlEnd == fullText.length || fullText[nextNlEnd] == '\n') &&
                        (caretLineIdx == visibleLines.lastIndex || rawRight <= maxLineW * 0.94f)
                    if (likelySingleLine && cand in 0.68f..1.55f) {
                        caretSegScale = cand
                    }
                }
            }
        }

        // Signal 2: Exact prefix width conservation from offset 0 through safeCaret!
        // When text is not scrolled past top (winStart == 0) and visible line bounds are tight,
        // the sum of visible line widths above caret + leftTargetW equals exactFontScale * sum(widths[0..caret]).
        // This locks multi-line soft-wrapped paragraphs (2, 5, 10+ lines) to 0 cumulative drift!
        var prefixScale: Float? = null
        if (winStart == 0 && safeCaret > 0) {
            val rawPrefix = sumWidths(fullText, 0, safeCaret, ::rawWidth)
            var visPrefix = leftTargetW
            var looksContainerPadded = false
            for (li in 0 until caretLineIdx) {
                visPrefix += visibleLines[li].width
            }
            // Detect Android EditText container-wide visibleLineBounds on short '\n' lines:
            // if a '\n' exists before safeCaret and every visible line above has identical width >= maxLineW * 0.98f
            // even though paragraph lengths vary wildly, prefer Signal 1 over Signal 2.
            if (caretLineIdx >= 1) {
                val nlCountBefore = fullText.substring(0, safeCaret).count { it == '\n' }
                val allSameWide = (0 until caretLineIdx).all {
                    abs(visibleLines[it].width - maxLineW) <= 2f
                }
                if (nlCountBefore > 0 && allSameWide && caretSegScale != null) {
                    looksContainerPadded = true
                }
            }
            if (!looksContainerPadded && rawPrefix > 2f && visPrefix > 4f) {
                val cand = visPrefix / rawPrefix
                if (cand in 0.52f..1.75f) {
                    prefixScale = cand
                }
            }
        }

        val chosenScale = when {
            caretSegScale != null && prefixScale != null -> {
                // If both agree closely, prefixScale averages across more chars (higher precision);
                // if they diverge (e.g. top lines scrolled off-screen), trust exact caretSegScale!
                val relDiff = abs(prefixScale - caretSegScale) / caretSegScale
                if (relDiff <= 0.14f) prefixScale else caretSegScale
            }
            prefixScale != null -> prefixScale
            caretSegScale != null -> caretSegScale
            else -> 1f
        }

        if (chosenScale != 1f) {
            for (i in widths.indices) {
                if (widths[i] > 0f) {
                    widths[i] = (widths[i] * chosenScale).coerceAtLeast(1.5f)
                }
            }
        }
        return chosenScale
    }

    private fun buildFromVisibleLineBounds(
        fullText: String,
        winStart: Int,
        winEnd: Int,
        safeCaret: Int,
        hasAbsoluteOffsets: Boolean,
        caretWindowX: Float,
        caretWindowY: Float,
        lineHeightPx: Float,
        visibleLines: List<LineBoundsF>,
        widths: FloatArray,
        trustDirectWidths: Boolean = false,
        verifiedWrapBreaks: Set<Int> = emptySet(),
    ): TrackpadTextLayout {
        // Locate the visible line containing the live caret
        var caretLineIdx = 0
        var bestDist = Float.MAX_VALUE
        for (i in visibleLines.indices) {
            val lb = visibleLines[i]
            val d = when {
                caretWindowY in (lb.top - 4f)..(lb.bottom + 4f) -> abs(caretWindowY - lb.centerY) * 0.1f
                else -> abs(caretWindowY - lb.centerY)
            }
            if (d < bestDist) {
                bestDist = d
                caretLineIdx = i
            }
        }

        // Only run Paint-vs-LineBounds global rescaling when Plan A direct host metrics don't already
        // cover this text (avoids container-wide line rag distorting ground-truth host pixel widths!).
        if (!trustDirectWidths) {
            calibrateWidthsToVisibleLines(
                fullText = fullText,
                winStart = winStart,
                winEnd = winEnd,
                safeCaret = safeCaret,
                caretWindowX = caretWindowX,
                caretLineIdx = caretLineIdx,
                visibleLines = visibleLines,
                widths = widths,
            )
        }

        fun charWidth(idx: Int): Float =
            if (idx in winStart until winEnd) widths[idx - winStart] else lineHeightPx * 0.6f

        val lineRanges = Array<Pair<Int, Int>?>(visibleLines.size) { null }

        val caretLb = visibleLines[caretLineIdx]
        val leftTargetW = (caretWindowX - caretLb.left).coerceAtLeast(0f)
        val rightTargetW = (caretLb.right - caretWindowX).coerceAtLeast(0f)

        // 1 & 2. Prefix [0..safeCaret] across visibleLines[0..caretLineIdx]:
        // Prefer global optimal DP line partitioning when offset 0 is visible (not scrolled past top),
        // preventing any small per-line rounding error from piling up onto Line 0!
        var caretLineStart = -1
        if (winStart == 0 && caretLineIdx >= 1 && safeCaret > 0) {
            val prefixTargets = FloatArray(caretLineIdx + 1) { li ->
                if (li < caretLineIdx) visibleLines[li].width else leftTargetW
            }
            val visPrefixSum = prefixTargets.sum()
            val rawPrefixSum = sumWidths(fullText, 0, safeCaret, ::charWidth)
            val prefixText = fullText.substring(0, safeCaret)
            val nlCountBefore = prefixText.count { it == '\n' }
            val hasAsciiWord = prefixText.any { isAsciiWordCh(it) }
            val minRatio = if (verifiedWrapBreaks.isNotEmpty() || hasAsciiWord) 0.58f else 0.78f
            val topLooksVisible = nlCountBefore <= caretLineIdx &&
                visPrefixSum > 4f &&
                rawPrefixSum > 0f &&
                rawPrefixSum <= visPrefixSum * 1.22f &&
                (nlCountBefore > 0 || rawPrefixSum >= visPrefixSum * minRatio)
            if (topLooksVisible) {
                val solved = partitionLinesGlobally(
                    fullText = fullText,
                    rangeStart = 0,
                    rangeEnd = safeCaret,
                    targetWidths = prefixTargets,
                    charWidth = ::charWidth,
                    avgCharW = lineHeightPx * 0.72f,
                    allowShortLastLine = false,
                    verifiedWrapBreaks = verifiedWrapBreaks,
                )
                if (solved != null && solved.size == caretLineIdx + 1) {
                    for (li in 0 until caretLineIdx) {
                        lineRanges[li] = solved[li]
                    }
                    caretLineStart = solved[caretLineIdx].first
                }
            }
        }

        if (caretLineStart < 0) {
            caretLineStart = walkBackwardToWidth(fullText, winStart, safeCaret, leftTargetW, ::charWidth)
            val caretPrevNl = findPrevNewlineAfter(fullText, winStart, safeCaret)
            if (caretLineStart > caretPrevNl) {
                val fullLeftW = sumWidths(fullText, caretPrevNl, safeCaret, ::charWidth)
                if (fullLeftW <= leftTargetW * 1.18f && (caretLineIdx == 0 || caretPrevNl > winStart)) {
                    caretLineStart = caretPrevNl
                }
            }

            // Visible lines ABOVE caret line (fallback when top lines scrolled off-screen)
            var cursorBack = caretLineStart
            for (li in caretLineIdx - 1 downTo 0) {
                if (cursorBack <= winStart) {
                    lineRanges[li] = Pair(cursorBack, cursorBack)
                    continue
                }
                if (fullText[cursorBack - 1] == '\n') {
                    cursorBack -= 1
                }
                val lineEnd = cursorBack
                val lbW = visibleLines[li].width
                var lineStart = walkBackwardToWidth(
                    fullText,
                    winStart,
                    lineEnd,
                    lbW,
                    ::charWidth,
                )
                val paraStart = findPrevNewlineAfter(fullText, winStart, lineEnd)
                if (lineStart > paraStart) {
                    val paraW = sumWidths(fullText, paraStart, lineEnd, ::charWidth)
                    val isFirstLineAtStart = li == 0 && paraStart == 0
                    if (paraW <= lbW * (if (isFirstLineAtStart) 1.24f else 1.16f)) {
                        lineStart = paraStart
                    }
                }
                lineRanges[li] = Pair(lineStart, lineEnd)
                cursorBack = lineStart
            }
        }

        // 3. Suffix [safeCaret..winEnd] across visibleLines[caretLineIdx..last]:
        var caretLineEnd = -1
        val linesBelowCount = visibleLines.lastIndex - caretLineIdx
        if (winEnd == fullText.length && linesBelowCount >= 1 && safeCaret < fullText.length) {
            val suffixTargets = FloatArray(linesBelowCount + 1) { idx ->
                if (idx == 0) rightTargetW else visibleLines[caretLineIdx + idx].width
            }
            val visSuffixSum = suffixTargets.sum()
            val rawSuffixSum = sumWidths(fullText, safeCaret, fullText.length, ::charWidth)
            val nlCountAfter = fullText.substring(safeCaret).count { it == '\n' }
            val bottomLooksVisible = nlCountAfter <= linesBelowCount &&
                visSuffixSum > 4f &&
                rawSuffixSum > 0f &&
                rawSuffixSum <= visSuffixSum * 1.22f
            if (bottomLooksVisible) {
                val solved = partitionLinesGlobally(
                    fullText = fullText,
                    rangeStart = safeCaret,
                    rangeEnd = fullText.length,
                    targetWidths = suffixTargets,
                    charWidth = ::charWidth,
                    avgCharW = lineHeightPx * 0.72f,
                    allowShortLastLine = true,
                    verifiedWrapBreaks = verifiedWrapBreaks,
                )
                if (solved != null && solved.size == linesBelowCount + 1) {
                    caretLineEnd = solved[0].second
                    for (idx in 1 until solved.size) {
                        lineRanges[caretLineIdx + idx] = solved[idx]
                    }
                }
            }
        }

        if (caretLineEnd < 0) {
            caretLineEnd = walkForwardToWidth(fullText, winEnd, safeCaret, rightTargetW, ::charWidth)
            val caretNextNl = findNextNewlineAtOrEnd(fullText, winEnd, safeCaret)
            if (caretLineEnd < caretNextNl) {
                val fullRightW = sumWidths(fullText, safeCaret, caretNextNl, ::charWidth)
                if (fullRightW <= rightTargetW * 1.18f && (caretLineIdx == visibleLines.lastIndex || caretNextNl < winEnd)) {
                    caretLineEnd = caretNextNl
                }
            }

            // Visible lines BELOW caret line (fallback when bottom lines scrolled off-screen)
            var cursorFwd = caretLineEnd
            for (li in caretLineIdx + 1 until visibleLines.size) {
                if (cursorFwd < winEnd && fullText[cursorFwd] == '\n') {
                    cursorFwd += 1
                }
                if (cursorFwd >= winEnd) {
                    lineRanges[li] = Pair(cursorFwd, cursorFwd)
                    continue
                }
                val lineStart = cursorFwd
                val lbW = visibleLines[li].width
                var lineEnd = walkForwardToWidth(
                    fullText,
                    winEnd,
                    lineStart,
                    lbW,
                    ::charWidth,
                )
                val paraEnd = findNextNewlineAtOrEnd(fullText, winEnd, lineStart)
                if (lineEnd < paraEnd) {
                    val paraW = sumWidths(fullText, lineStart, paraEnd, ::charWidth)
                    val isLastLineAtEnd = li == visibleLines.lastIndex && paraEnd == fullText.length
                    if (paraW <= lbW * (if (isLastLineAtEnd) 1.24f else 1.16f)) {
                        lineEnd = paraEnd
                    }
                }
                lineRanges[li] = Pair(lineStart, lineEnd)
                cursorFwd = lineEnd
            }
        }
        lineRanges[caretLineIdx] = Pair(caretLineStart, caretLineEnd)

        // 4. Calibrate character boxes strictly onto each visible line's exact [left, right] pixels!
        val trackedLines = ArrayList<TrackedLine>(visibleLines.size)
        for (li in visibleLines.indices) {
            val lb = visibleLines[li]
            val range = lineRanges[li] ?: Pair(safeCaret, safeCaret)
            val s = range.first.coerceIn(0, fullText.length)
            val e = range.second.coerceIn(s, fullText.length)
            val chars = ArrayList<TrackedCharBox>((e - s).coerceAtLeast(0))
            val isHardLineEnd = e >= fullText.length || fullText[e] == '\n'

            if (li == caretLineIdx && safeCaret in s..e) {
                // Pin caret offset strictly to caretWindowX so characters left & right of caret have 0px drift!
                appendCalibratedSpan(
                    fullText = fullText,
                    from = s,
                    to = safeCaret,
                    spanLeft = lb.left,
                    spanRight = caretWindowX.coerceIn(lb.left, lb.right.coerceAtLeast(caretWindowX)),
                    top = lb.top,
                    bottom = lb.bottom,
                    lineIndex = li,
                    isHardLineEnd = false,
                    noStretch = false, // caretWindowX is ALWAYS the tight right edge of [s..safeCaret)
                    charWidth = ::charWidth,
                    out = chars,
                )
                appendCalibratedSpan(
                    fullText = fullText,
                    from = safeCaret,
                    to = e,
                    spanLeft = caretWindowX.coerceAtLeast(lb.left),
                    spanRight = lb.right.coerceAtLeast(caretWindowX),
                    top = lb.top,
                    bottom = lb.bottom,
                    lineIndex = li,
                    isHardLineEnd = isHardLineEnd,
                    noStretch = trustDirectWidths,
                    charWidth = ::charWidth,
                    out = chars,
                )
            } else {
                appendCalibratedSpan(
                    fullText = fullText,
                    from = s,
                    to = e,
                    spanLeft = lb.left,
                    spanRight = lb.right,
                    top = lb.top,
                    bottom = lb.bottom,
                    lineIndex = li,
                    isHardLineEnd = isHardLineEnd,
                    noStretch = trustDirectWidths,
                    charWidth = ::charWidth,
                    out = chars,
                )
            }

            val lineLeft = chars.firstOrNull()?.left ?: lb.left
            val lineRight = chars.lastOrNull()?.right ?: lb.right
            trackedLines.add(
                TrackedLine(
                    lineIndex = li,
                    startOffset = s,
                    endOffset = e,
                    left = lineLeft,
                    top = lb.top,
                    right = lineRight,
                    bottom = lb.bottom,
                    chars = chars,
                )
            )
        }

        val realLinePitch = if (visibleLines.size >= 2) {
            (visibleLines[1].top - visibleLines[0].top).takeIf { it > 8f } ?: lineHeightPx
        } else {
            lineHeightPx
        }
        return TrackpadTextLayout(
            lines = trackedLines,
            caretOffset = safeCaret,
            totalTextLength = fullText.length,
            hasAbsoluteOffsets = hasAbsoluteOffsets,
            lineHeightPx = realLinePitch,
        )
    }

    private fun buildCaretAnchoredFallback(
        fullText: String,
        winStart: Int,
        winEnd: Int,
        safeCaret: Int,
        hasAbsoluteOffsets: Boolean,
        caretWindowX: Float,
        caretWindowY: Float,
        lineHeightPx: Float,
        linePitchPx: Float,
        wrapLeft: Float,
        wrapRight: Float,
        hasLearnedLeftMargin: Boolean = false,
        verifiedWrapBreaks: Set<Int> = emptySet(),
        charWidth: (Int) -> Float,
    ): TrackpadTextLayout {
        val halfH = lineHeightPx * 0.5f

        fun findVerifiedBreakBackward(minIdx: Int, end: Int, targetW: Float, isCaretLine: Boolean): Int? {
            if (verifiedWrapBreaks.isEmpty() || end <= minIdx) return null
            val prevNl = findPrevNewlineAfter(fullText, minIdx, end)
            var bestVb: Int? = null
            for (vb in verifiedWrapBreaks) {
                if (vb in (prevNl + 1) until end) {
                    if (bestVb == null || vb > bestVb) {
                        bestVb = vb
                    }
                }
            }
            val cand = bestVb ?: return null
            val w = sumWidths(fullText, cand, end, charWidth)
            return if (isCaretLine) {
                val tol = (lineHeightPx * 0.95f).coerceAtLeast(36f)
                if (abs(w - targetW) <= tol) cand else null
            } else {
                if (w in (targetW * 0.28f)..(targetW * 1.18f)) cand else null
            }
        }

        fun findVerifiedBreakForward(maxIdx: Int, start: Int, targetW: Float): Int? {
            if (verifiedWrapBreaks.isEmpty() || start >= maxIdx) return null
            val nextNl = findNextNewlineAtOrEnd(fullText, maxIdx, start)
            var bestVb: Int? = null
            for (vb in verifiedWrapBreaks) {
                if (vb in (start + 1) until nextNl) {
                    if (bestVb == null || vb < bestVb) {
                        bestVb = vb
                    }
                }
            }
            val cand = bestVb ?: return null
            val w = sumWidths(fullText, start, cand, charWidth)
            return if (w in (targetW * 0.28f)..(targetW * 1.18f)) cand else null
        }

        // Build current line around caret first
        val leftAvail = (caretWindowX - wrapLeft).coerceAtLeast(0f)
        val rightAvail = (wrapRight - caretWindowX).coerceAtLeast(0f)
        val curStart = findVerifiedBreakBackward(winStart, safeCaret, leftAvail, isCaretLine = true)
            ?: walkBackwardToWidth(fullText, winStart, safeCaret, leftAvail, charWidth)
        val curEnd = findVerifiedBreakForward(winEnd, safeCaret, rightAvail)
            ?: walkForwardToWidth(fullText, winEnd, safeCaret, rightAvail, charWidth)

        // Derive actual inner text left margin: prefer direct host-learned margin when available,
        // else derive from caret line when curStart starts a paragraph!
        val caretLineLeftPx = if (hasLearnedLeftMargin) {
            wrapLeft
        } else if (curStart == 0 || (curStart > 0 && fullText[curStart - 1] == '\n')) {
            val leftW = sumWidths(fullText, curStart, safeCaret, charWidth)
            (caretWindowX - leftW).coerceIn(wrapLeft, caretWindowX)
        } else {
            wrapLeft
        }
        val effectiveLineW = (wrapRight - caretLineLeftPx).coerceAtLeast(80f)

        // Walk up to 6 lines above
        val aboveRanges = ArrayList<Pair<Int, Int>>()
        var back = curStart
        var upCount = 0
        while (back > winStart && upCount < 6) {
            if (fullText[back - 1] == '\n') back -= 1
            val end = back
            val start = findVerifiedBreakBackward(winStart, end, effectiveLineW, isCaretLine = false)
                ?: walkBackwardToWidth(fullText, winStart, end, effectiveLineW, charWidth)
            aboveRanges.add(0, Pair(start, end))
            back = start
            upCount++
            if (start == end) break
        }

        // Walk up to 6 lines below
        val belowRanges = ArrayList<Pair<Int, Int>>()
        var fwd = curEnd
        var downCount = 0
        while (fwd < winEnd && downCount < 6) {
            if (fullText[fwd] == '\n') fwd += 1
            val start = fwd
            val end = findVerifiedBreakForward(winEnd, start, effectiveLineW)
                ?: walkForwardToWidth(fullText, winEnd, start, effectiveLineW, charWidth)
            belowRanges.add(Pair(start, end))
            fwd = end
            downCount++
            if (start == end && fwd >= winEnd) break
        }

        val allRanges = ArrayList<Triple<Int, Int, Int>>(aboveRanges.size + 1 + belowRanges.size)
        for (i in aboveRanges.indices) {
            val relLine = -(aboveRanges.size - i)
            allRanges.add(Triple(relLine, aboveRanges[i].first, aboveRanges[i].second))
        }
        allRanges.add(Triple(0, curStart, curEnd))
        for (i in belowRanges.indices) {
            allRanges.add(Triple(i + 1, belowRanges[i].first, belowRanges[i].second))
        }

        val trackedLines = ArrayList<TrackedLine>(allRanges.size)
        for ((idx, item) in allRanges.withIndex()) {
            val (relLine, s, e) = item
            val cy = caretWindowY + relLine * linePitchPx
            val top = cy - halfH
            val bottom = cy + halfH
            val chars = ArrayList<TrackedCharBox>((e - s).coerceAtLeast(0))

            if (relLine == 0) {
                // Anchor exact caret offset at caretWindowX and grow naturally left & right
                var xLeft = caretWindowX
                val leftBoxes = ArrayList<TrackedCharBox>()
                for (ci in safeCaret - 1 downTo s) {
                    val w = charWidth(ci)
                    val chLeft = xLeft - w
                    leftBoxes.add(
                        TrackedCharBox(
                            offset = ci,
                            char = fullText[ci],
                            left = chLeft,
                            top = top,
                            right = xLeft,
                            bottom = bottom,
                            lineIndex = idx,
                            selectableForHoneycomb = isSelectableForHoneycomb(fullText[ci]),
                        )
                    )
                    xLeft = chLeft
                }
                leftBoxes.reverse()
                chars.addAll(leftBoxes)

                var xRight = caretWindowX
                for (ci in safeCaret until e) {
                    val w = charWidth(ci)
                    val chRight = xRight + w
                    chars.add(
                        TrackedCharBox(
                            offset = ci,
                            char = fullText[ci],
                            left = xRight,
                            top = top,
                            right = chRight,
                            bottom = bottom,
                            lineIndex = idx,
                            selectableForHoneycomb = isSelectableForHoneycomb(fullText[ci]),
                        )
                    )
                    xRight = chRight
                }
            } else {
                var x = caretLineLeftPx
                for (ci in s until e) {
                    val w = charWidth(ci)
                    chars.add(
                        TrackedCharBox(
                            offset = ci,
                            char = fullText[ci],
                            left = x,
                            top = top,
                            right = x + w,
                            bottom = bottom,
                            lineIndex = idx,
                            selectableForHoneycomb = isSelectableForHoneycomb(fullText[ci]),
                        )
                    )
                    x += w
                }
            }

            val lineLeft = chars.firstOrNull()?.left ?: caretLineLeftPx
            val lineRight = chars.lastOrNull()?.right ?: lineLeft
            trackedLines.add(
                TrackedLine(
                    lineIndex = idx,
                    startOffset = s,
                    endOffset = e,
                    left = lineLeft,
                    top = top,
                    right = lineRight,
                    bottom = bottom,
                    chars = chars,
                )
            )
        }

        return TrackpadTextLayout(
            lines = trackedLines,
            caretOffset = safeCaret,
            totalTextLength = fullText.length,
            hasAbsoluteOffsets = hasAbsoluteOffsets,
            lineHeightPx = linePitchPx,
        )
    }

    private fun walkBackwardToWidth(
        text: String,
        minIdx: Int,
        fromExclusive: Int,
        targetWidth: Float,
        charWidth: (Int) -> Float,
    ): Int {
        if (fromExclusive <= minIdx || targetWidth <= 1f) return fromExclusive
        var idx = fromExclusive
        var acc = 0f
        while (idx > minIdx) {
            val ch = text[idx - 1]
            if (ch == '\n') break
            val w = charWidth(idx - 1)
            // Stop at whichever boundary is closer to targetWidth
            if (acc + w > targetWidth) {
                if (acc + w * 0.5f <= targetWidth) {
                    idx -= 1
                }
                break
            }
            acc += w
            idx -= 1
        }
        // Respect whole-word English wrapping: if the soft-wrap break landed mid-ASCII-word,
        // snap to the word boundary (prefer including the whole word if it fits within ~18% slack,
        // otherwise push the whole word onto the previous line so this line starts cleanly at a word).
        if (idx > minIdx && idx < fromExclusive &&
            text[idx - 1] != '\n' &&
            isAsciiWordCh(text[idx - 1]) &&
            isAsciiWordCh(text[idx])
        ) {
            var wordStart = idx
            while (wordStart > minIdx && text[wordStart - 1] != '\n' && isAsciiWordCh(text[wordStart - 1])) {
                wordStart--
            }
            var wordEnd = idx
            while (wordEnd < fromExclusive && text[wordEnd] != '\n' && isAsciiWordCh(text[wordEnd])) {
                wordEnd++
            }
            val withWholeWordW = sumWidths(text, wordStart, fromExclusive, charWidth)
            idx = when {
                withWholeWordW <= targetWidth * 1.18f -> wordStart
                wordEnd < fromExclusive -> wordEnd
                else -> wordStart
            }
        }
        return idx
    }

    private fun walkForwardToWidth(
        text: String,
        maxIdx: Int,
        fromInclusive: Int,
        targetWidth: Float,
        charWidth: (Int) -> Float,
    ): Int {
        if (fromInclusive >= maxIdx || targetWidth <= 1f) return fromInclusive
        var idx = fromInclusive
        var acc = 0f
        while (idx < maxIdx) {
            val ch = text[idx]
            if (ch == '\n') break
            val w = charWidth(idx)
            if (acc + w > targetWidth) {
                if (acc + w * 0.5f <= targetWidth) {
                    idx += 1
                }
                break
            }
            acc += w
            idx += 1
        }
        // Respect whole-word English wrapping (matching Android StaticLayout & Blink):
        // if a soft-wrap break splits an ASCII word, wrap the whole word onto the start of the next line!
        if (idx > fromInclusive && idx < maxIdx &&
            text[idx] != '\n' &&
            isAsciiWordCh(text[idx - 1]) &&
            isAsciiWordCh(text[idx])
        ) {
            var wordStart = idx
            while (wordStart > fromInclusive && isAsciiWordCh(text[wordStart - 1])) {
                wordStart--
            }
            if (wordStart > fromInclusive) {
                idx = wordStart
            }
        }
        return idx
    }

    private fun appendCalibratedSpan(
        fullText: String,
        from: Int,
        to: Int,
        spanLeft: Float,
        spanRight: Float,
        top: Float,
        bottom: Float,
        lineIndex: Int,
        isHardLineEnd: Boolean,
        noStretch: Boolean = false,
        charWidth: (Int) -> Float,
        out: MutableList<TrackedCharBox>,
    ) {
        if (to <= from) return
        var rawSum = 0f
        for (ci in from until to) {
            rawSum += charWidth(ci)
        }
        val targetSpan = (spanRight - spanLeft).coerceAtLeast(1f)
        // Guard against Android EditText views reporting container-wide `visibleLineBounds.right`
        // (for short '\n'-terminated lines OR early word-wrap lines when host widths are directly known):
        // lay out characters at exact 1.0x host width from spanLeft instead of stretching them!
        val isContainerWidePadded = (isHardLineEnd && rawSum > 1f && rawSum < targetSpan * 0.72f) ||
            (noStretch && rawSum > 1f && rawSum <= targetSpan * 1.03f)
        val scale = if (isContainerWidePadded) {
            1f
        } else if (rawSum > 0.5f) {
            (targetSpan / rawSum).coerceIn(0.68f, 1.48f)
        } else {
            1f
        }
        var x = spanLeft
        for (ci in from until to) {
            val w = charWidth(ci) * scale
            val nextX = if (!isContainerWidePadded && ci == to - 1 && abs((x + w) - spanRight) < w * 0.65f) {
                spanRight
            } else {
                x + w
            }
            out.add(
                TrackedCharBox(
                    offset = ci,
                    char = fullText[ci],
                    left = x,
                    top = top,
                    right = nextX.coerceAtLeast(x + 1f),
                    bottom = bottom,
                    lineIndex = lineIndex,
                    selectableForHoneycomb = isSelectableForHoneycomb(fullText[ci]),
                )
            )
            x = nextX
        }
    }
}

internal object TrackpadHoverResolver {
    /**
     * Resolve live pointer `(ptrX, ptrY)` into either:
     * - [TrackpadHoverMode.ON_CHAR]: Pointer rests on the body of a selectable character -> highlight box & release edits it.
     * - [TrackpadHoverMode.BETWEEN_CHARS]: Pointer rests in a character gap, line start/end, or past sentence end -> vertical I-beam & release moves cursor only.
     * - [TrackpadHoverMode.FREE_RETICLE]: Fallback when no text geometry is available.
     */
    fun resolve(
        ptrX: Float,
        ptrY: Float,
        layout: TrackpadTextLayout?,
        density: Float,
        previous: TrackpadHoverTarget? = null,
        boundaryOnly: Boolean = false,
    ): TrackpadHoverTarget {
        if (layout == null || layout.lines.isEmpty()) {
            return TrackpadHoverTarget(mode = TrackpadHoverMode.FREE_RETICLE, targetOffset = 0)
        }

        val firstLine = layout.lines.first()
        val lastLine = layout.lines.last()
        val lineH = layout.lineHeightPx.coerceAtLeast(16f)

        // Dragging below the last visible line cleanly targets end of visible text (or exact
        // sentence end only when no additional lines lie below the visible viewport).
        if (ptrY > lastLine.bottom + lineH * 0.45f) {
            val isSentenceEnd = lastLine.endOffset >= layout.totalTextLength
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = if (isSentenceEnd) layout.totalTextLength else lastLine.endOffset,
                beamX = lastLine.right,
                beamTop = lastLine.top,
                beamBottom = lastLine.bottom,
                isAtSentenceEnd = isSentenceEnd,
            )
        }
        // Dragging above the first visible line cleanly targets start of first visible line!
        if (ptrY < firstLine.top - lineH * 0.45f) {
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = firstLine.startOffset,
                beamX = firstLine.left,
                beamTop = firstLine.top,
                beamBottom = firstLine.bottom,
                isAtSentenceEnd = false,
            )
        }

        // Select the line containing ptrY (or nearest vertically)
        var targetLine = layout.lines[0]
        var bestYDist = Float.MAX_VALUE
        for (line in layout.lines) {
            val yDist = when {
                ptrY < line.top -> line.top - ptrY
                ptrY > line.bottom -> ptrY - line.bottom
                else -> 0f
            }
            if (yDist < bestYDist || (yDist == bestYDist && abs(ptrY - line.centerY) < abs(ptrY - targetLine.centerY))) {
                bestYDist = yDist
                targetLine = line
            }
        }

        if (targetLine.chars.isEmpty()) {
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = targetLine.startOffset,
                beamX = targetLine.left,
                beamTop = targetLine.top,
                beamBottom = targetLine.bottom,
                isAtSentenceEnd = targetLine.endOffset >= layout.totalTextLength,
            )
        }

        val firstChar = targetLine.chars.first()
        val lastChar = targetLine.chars.last()

        if (boundaryOnly) {
            if (ptrX <= firstChar.left) {
                return TrackpadHoverTarget(
                    mode = TrackpadHoverMode.BETWEEN_CHARS,
                    targetOffset = targetLine.startOffset,
                    beamX = firstChar.left,
                    beamTop = targetLine.top,
                    beamBottom = targetLine.bottom,
                    isAtSentenceEnd = false,
                )
            }
            if (ptrX >= lastChar.right) {
                val isSentenceEnd = targetLine.endOffset >= layout.totalTextLength
                return TrackpadHoverTarget(
                    mode = TrackpadHoverMode.BETWEEN_CHARS,
                    targetOffset = if (isSentenceEnd) layout.totalTextLength else targetLine.endOffset,
                    beamX = lastChar.right,
                    beamTop = targetLine.top,
                    beamBottom = targetLine.bottom,
                    isAtSentenceEnd = isSentenceEnd,
                )
            }
            var matched = firstChar
            var bestXDist = Float.MAX_VALUE
            for (c in targetLine.chars) {
                val d = when {
                    ptrX < c.left -> c.left - ptrX
                    ptrX > c.right -> ptrX - c.right
                    else -> 0f
                }
                if (d < bestXDist) {
                    bestXDist = d
                    matched = c
                    if (d == 0f) break
                }
            }
            val snapRight = ptrX >= matched.centerX
            val insertOffset = if (snapRight) {
                (matched.offset + 1).coerceAtMost(layout.totalTextLength)
            } else {
                matched.offset
            }
            val beamX = if (snapRight) matched.right else matched.left
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = insertOffset,
                beamX = beamX,
                beamTop = targetLine.top,
                beamBottom = targetLine.bottom,
                isAtSentenceEnd = insertOffset >= layout.totalTextLength,
            )
        }

        val hystPx = 1.5f * density
        fun gapZoneFor(c: TrackedCharBox, isPrevSameChar: Boolean): Float {
            val base = (c.width * 0.24f).coerceIn(3.5f * density, 8.5f * density)
            // Tiny hysteresis prevents UI chattering if thumb rests right on the border
            return when {
                isPrevSameChar && previous?.mode == TrackpadHoverMode.ON_CHAR -> (base - hystPx).coerceAtLeast(2f * density)
                previous?.mode == TrackpadHoverMode.BETWEEN_CHARS -> (base + hystPx).coerceAtMost(c.width * 0.42f)
                else -> base
            }
        }

        // Strictly left of first char -> snap vertical I-beam to line start
        if (ptrX < firstChar.left) {
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = targetLine.startOffset,
                beamX = firstChar.left,
                beamTop = targetLine.top,
                beamBottom = targetLine.bottom,
                isAtSentenceEnd = false,
            )
        }

        // Strictly right of last char -> snap vertical I-beam cleanly to line end / sentence end
        if (ptrX > lastChar.right) {
            val isSentenceEnd = targetLine.endOffset >= layout.totalTextLength
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = if (isSentenceEnd) layout.totalTextLength else targetLine.endOffset,
                beamX = lastChar.right,
                beamTop = targetLine.top,
                beamBottom = targetLine.bottom,
                isAtSentenceEnd = isSentenceEnd,
            )
        }

        // Find the character containing ptrX (or nearest horizontally)
        var matchedIdx = 0
        var matched = firstChar
        var bestXDist = Float.MAX_VALUE
        for (i in targetLine.chars.indices) {
            val c = targetLine.chars[i]
            val d = when {
                ptrX < c.left -> c.left - ptrX
                ptrX > c.right -> ptrX - c.right
                else -> 0f
            }
            if (d < bestXDist) {
                bestXDist = d
                matched = c
                matchedIdx = i
                if (d == 0f) break
            }
        }

        // English word vertical split-zone (Option A):
        // Narrow Latin glyphs (4..9dp) cannot share horizontal gap + center hitboxes like wide CJK Hanzi.
        // Instead, split English words vertically within the line:
        //   - Upper ~62% of line height: pure letter-boundary I-beam insertion + subtle bottom underline hint
        //   - Lower ~38% of line height (bottom edit bar): whole-word ON_CHAR highlight -> release opens Honeycomb for the entire word
        val englishWordBox = findEnglishWordBox(targetLine, matchedIdx)
        if (englishWordBox != null && ptrX >= englishWordBox.left && ptrX <= englishWordBox.right) {
            val lineSpanY = (targetLine.bottom - targetLine.top).coerceAtLeast(16f)
            val baseSplitY = targetLine.top + lineSpanY * ENGLISH_WORD_SPLIT_RATIO
            val isPrevSameWord = previous?.wordBox?.startOffset == englishWordBox.startOffset &&
                previous.wordBox.lineIndex == englishWordBox.lineIndex
            val splitY = when {
                isPrevSameWord && previous?.mode == TrackpadHoverMode.ON_CHAR ->
                    (baseSplitY - hystPx).coerceAtLeast(targetLine.top + lineSpanY * 0.48f)
                previous?.mode == TrackpadHoverMode.BETWEEN_CHARS ->
                    (baseSplitY + hystPx).coerceAtMost(targetLine.top + lineSpanY * 0.74f)
                else -> baseSplitY
            }
            if (ptrY >= splitY) {
                val wordStartChar = targetLine.chars.firstOrNull { it.offset == englishWordBox.startOffset } ?: matched
                return TrackpadHoverTarget(
                    mode = TrackpadHoverMode.ON_CHAR,
                    targetOffset = englishWordBox.startOffset,
                    charBox = wordStartChar,
                    wordBox = englishWordBox,
                    beamX = englishWordBox.left,
                    beamTop = englishWordBox.top,
                    beamBottom = englishWordBox.bottom,
                    isAtSentenceEnd = false,
                )
            }
            val snapRight = ptrX >= matched.centerX
            val insertOffset = if (snapRight) {
                (matched.offset + 1).coerceAtMost(layout.totalTextLength)
            } else {
                matched.offset
            }
            val beamX = if (snapRight) matched.right else matched.left
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = insertOffset,
                hintWordBox = englishWordBox,
                beamX = beamX,
                beamTop = targetLine.top,
                beamBottom = targetLine.bottom,
                isAtSentenceEnd = insertOffset >= layout.totalTextLength,
            )
        }

        val firstGap = gapZoneFor(firstChar, previous?.charBox?.offset == firstChar.offset)
        val lastGap = gapZoneFor(lastChar, previous?.charBox?.offset == lastChar.offset)

        // Near left edge of first non-Latin char -> snap vertical I-beam to line start
        if (ptrX <= firstChar.left + firstGap) {
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = targetLine.startOffset,
                beamX = firstChar.left,
                beamTop = targetLine.top,
                beamBottom = targetLine.bottom,
                isAtSentenceEnd = false,
            )
        }

        // Near right edge of last non-Latin char -> snap vertical I-beam cleanly to line end / sentence end
        if (ptrX >= lastChar.right - lastGap) {
            val isSentenceEnd = targetLine.endOffset >= layout.totalTextLength
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = if (isSentenceEnd) layout.totalTextLength else targetLine.endOffset,
                beamX = lastChar.right,
                beamTop = targetLine.top,
                beamBottom = targetLine.bottom,
                isAtSentenceEnd = isSentenceEnd,
            )
        }

        val minSelectableWidth = 7f * density
        val gz = gapZoneFor(matched, previous?.charBox?.offset == matched.offset)
        if (matched.selectableForHoneycomb &&
            matched.width >= minSelectableWidth &&
            ptrX >= matched.left + gz &&
            ptrX <= matched.right - gz
        ) {
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.ON_CHAR,
                targetOffset = matched.offset,
                charBox = matched,
                beamX = matched.left,
                beamTop = matched.top,
                beamBottom = matched.bottom,
                isAtSentenceEnd = false,
            )
        }

        // In the gap zone on either edge of `matched` (or on whitespace/punctuation) -> vertical I-beam!
        val snapRight = ptrX >= matched.centerX
        val insertOffset = if (snapRight) {
            (matched.offset + 1).coerceAtMost(layout.totalTextLength)
        } else {
            matched.offset
        }
        val beamX = if (snapRight) matched.right else matched.left
        return TrackpadHoverTarget(
            mode = TrackpadHoverMode.BETWEEN_CHARS,
            targetOffset = insertOffset,
            beamX = beamX,
            beamTop = targetLine.top,
            beamBottom = targetLine.bottom,
            isAtSentenceEnd = insertOffset >= layout.totalTextLength,
        )
    }

    private const val ENGLISH_WORD_SPLIT_RATIO = 0.62f

    private fun isAsciiLetter(ch: Char): Boolean = ch in 'a'..'z' || ch in 'A'..'Z'

    private fun isEnglishWordBodyChar(chars: List<TrackedCharBox>, idx: Int): Boolean {
        val ch = chars[idx].char
        if (isAsciiLetter(ch) || ch in '0'..'9') return true
        if (ch == '\'' || ch == '\u2019') {
            val prevOk = idx > 0 && isAsciiLetter(chars[idx - 1].char)
            val nextOk = idx + 1 < chars.size && isAsciiLetter(chars[idx + 1].char)
            return prevOk && nextOk
        }
        return false
    }

    private fun findEnglishWordBox(line: TrackedLine, charIdx: Int): TrackedWordBox? {
        val chars = line.chars
        if (charIdx !in chars.indices) return null
        if (!isEnglishWordBodyChar(chars, charIdx)) return null

        var startIdx = charIdx
        while (startIdx > 0 && isEnglishWordBodyChar(chars, startIdx - 1)) {
            startIdx--
        }
        var endIdx = charIdx
        while (endIdx + 1 < chars.size && isEnglishWordBodyChar(chars, endIdx + 1)) {
            endIdx++
        }

        var hasLetter = false
        val sb = StringBuilder(endIdx - startIdx + 1)
        var left = Float.POSITIVE_INFINITY
        var top = Float.POSITIVE_INFINITY
        var right = Float.NEGATIVE_INFINITY
        var bottom = Float.NEGATIVE_INFINITY
        for (i in startIdx..endIdx) {
            val c = chars[i]
            if (isAsciiLetter(c.char)) hasLetter = true
            sb.append(c.char)
            if (c.left < left) left = c.left
            if (c.top < top) top = c.top
            if (c.right > right) right = c.right
            if (c.bottom > bottom) bottom = c.bottom
        }
        if (!hasLetter) return null

        return TrackedWordBox(
            startOffset = chars[startIdx].offset,
            endOffset = chars[endIdx].offset + 1,
            text = sb.toString(),
            left = left,
            top = top,
            right = right,
            bottom = bottom,
            lineIndex = line.lineIndex,
        )
    }
}

/**
 * Anti-lift-drift stabilizer (防止松手一刹那的轻微漂移):
 * Keeps a short sliding window (~140ms) of timestamped pointer positions during trackpad drag.
 * When the thumb lifts (`ACTION_UP`), rolls back ~45ms if the final-45ms displacement was a small
 * capacitive lift-off roll (<= 18dp), locking the exact character/gap the user aimed at!
 */
internal class TrackpadLiftStabilizer {
    private data class Sample(val timeMs: Long, val x: Float, val y: Float)

    private val samples = ArrayDeque<Sample>(24)

    fun reset() {
        samples.clear()
    }

    fun record(timeMs: Long, x: Float, y: Float) {
        if (samples.isNotEmpty() && samples.last().timeMs == timeMs) {
            samples.removeLast()
        }
        samples.addLast(Sample(timeMs, x, y))
        val cutoff = timeMs - 160L
        while (samples.size > 1 && samples.first().timeMs < cutoff) {
            samples.removeFirst()
        }
        while (samples.size > 24) {
            samples.removeFirst()
        }
    }

    fun resolveStableLiftPosition(
        upTimeMs: Long,
        currentX: Float,
        currentY: Float,
        density: Float,
    ): Pair<Float, Float> {
        if (samples.isEmpty()) return Pair(currentX, currentY)

        // Find the latest sample at or before (upTimeMs - 45ms)
        val slowTargetTime = upTimeMs - 45L
        var slowCandidate: Sample? = null
        for (s in samples) {
            if (s.timeMs <= slowTargetTime) {
                slowCandidate = s
            } else {
                break
            }
        }
        if (slowCandidate == null) {
            slowCandidate = samples.first()
        }

        val driftPx = hypot((currentX - slowCandidate.x).toDouble(), (currentY - slowCandidate.y).toDouble()).toFloat()
        val maxRollPx = 18f * density
        if (driftPx <= maxRollPx) {
            return Pair(slowCandidate.x, slowCandidate.y)
        }

        // User was sweeping briskly right up to release -> only strip the last ~18ms lift spike
        val fastTargetTime = upTimeMs - 18L
        var fastCandidate: Sample? = null
        for (s in samples) {
            if (s.timeMs <= fastTargetTime) {
                fastCandidate = s
            } else {
                break
            }
        }
        return if (fastCandidate != null) {
            Pair(fastCandidate.x, fastCandidate.y)
        } else {
            Pair(currentX, currentY)
        }
    }
}

/**
 * Result of resolving a direct finger Tap-2 coordinate `(tapWindowX, tapWindowY)` inside the
 * transparent Cursor Catcher back to the exact character the user tapped — removing the Android
 * EditText left-half bias (where tapping the right half of character C places the caret at C+1).
 */
data class DirectTapResolution(
    val targetOffset: Int? = null,
    val needsCaretMove: Boolean = false,
    val shiftLeftByOne: Boolean = false,
    val anchorX: Float,
    val anchorY: Float,
    val resolvedByLayout: Boolean = false,
)

internal object DirectTapCharResolver {
    fun resolve(
        layout: TrackpadTextLayout?,
        tapWindowX: Float,
        tapWindowY: Float,
        caretWindowX: Float?,
        fallbackHasCharLeft: Boolean,
        fallbackHasCharRight: Boolean,
        leftBiasThresholdPx: Float,
    ): DirectTapResolution {
        if (layout != null && layout.lines.isNotEmpty()) {
            // Find the line closest vertically to tapWindowY
            val targetLine = layout.lines.minByOrNull { line ->
                when {
                    tapWindowY < line.top -> line.top - tapWindowY
                    tapWindowY > line.bottom -> tapWindowY - line.bottom
                    else -> 0f
                }
            }
            if (targetLine != null && targetLine.chars.isNotEmpty()) {
                val verticalDist = when {
                    tapWindowY < targetLine.top -> targetLine.top - tapWindowY
                    tapWindowY > targetLine.bottom -> tapWindowY - targetLine.bottom
                    else -> 0f
                }
                val lineHeight = (targetLine.bottom - targetLine.top).coerceAtLeast(layout.lineHeightPx)
                if (verticalDist <= lineHeight * 1.35f) {
                    val nonWsChars = targetLine.chars.filter { !it.char.isWhitespace() }
                    if (nonWsChars.isNotEmpty()) {
                        // 1. Exact horizontal bounding-box containment [left, right):
                        //    Works identically whether Tap 1 hit the left half OR right half of C!
                        var hit: TrackedCharBox? = nonWsChars.firstOrNull { c ->
                            tapWindowX >= c.left && tapWindowX < c.right
                        }
                        if (hit == null) {
                            // Exact right edge of the last char on the line
                            val lastNonWs = nonWsChars.last()
                            if (tapWindowX == lastNonWs.right) {
                                hit = lastNonWs
                            }
                        }
                        if (hit == null) {
                            // 2. Slightly outside a char (e.g. over an adjacent space or just past line start/end):
                            //    Snap to the nearest non-whitespace character within reasonable touch reach.
                            val nearest = nonWsChars.minByOrNull { c ->
                                when {
                                    tapWindowX < c.left -> c.left - tapWindowX
                                    tapWindowX > c.right -> tapWindowX - c.right
                                    else -> 0f
                                }
                            }
                            if (nearest != null) {
                                val edgeDist = when {
                                    tapWindowX < nearest.left -> nearest.left - tapWindowX
                                    tapWindowX > nearest.right -> tapWindowX - nearest.right
                                    else -> 0f
                                }
                                val maxReach = (nearest.width * 0.9f).coerceAtLeast(leftBiasThresholdPx * 4f)
                                if (edgeDist <= maxReach) {
                                    hit = nearest
                                }
                            }
                        }
                        if (hit != null) {
                            return DirectTapResolution(
                                targetOffset = hit.offset,
                                needsCaretMove = hit.offset != layout.caretOffset,
                                shiftLeftByOne = false,
                                anchorX = hit.centerX,
                                anchorY = hit.centerY,
                                resolvedByLayout = true,
                            )
                        }
                    }
                }
            }
        }

        // Fallback when full text layout / character boxes are unavailable:
        // If Tap 1 hit the right half of character C, the caret landed on C's right edge (`caretWindowX`),
        // so Tap 2 at the same finger position lands strictly LEFT of `caretWindowX`!
        if (caretWindowX != null && fallbackHasCharLeft) {
            val tappedLeftOfCaret = tapWindowX < caretWindowX - leftBiasThresholdPx
            val atEndWithNoRightChar = !fallbackHasCharRight && tapWindowX <= caretWindowX + leftBiasThresholdPx * 2f
            if (tappedLeftOfCaret || atEndWithNoRightChar) {
                return DirectTapResolution(
                    targetOffset = null,
                    needsCaretMove = true,
                    shiftLeftByOne = true,
                    anchorX = tapWindowX,
                    anchorY = tapWindowY,
                    resolvedByLayout = false,
                )
            }
        }

        return DirectTapResolution(
            targetOffset = layout?.caretOffset,
            needsCaretMove = false,
            shiftLeftByOne = false,
            anchorX = caretWindowX ?: tapWindowX,
            anchorY = tapWindowY,
            resolvedByLayout = layout != null,
        )
    }
}

/**
 * Closed-Loop Live Caret Servo for Spacebar Trackpad Drag (100% Official Android API).
 *
 * While the user drags the floating trackpad cursor across lines, we periodically issue throttled
 * `ic.setSelection(targetOffset, targetOffset)` probes. The host editor responds immediately via
 * `onUpdateCursorAnchorInfo` with the exact ground-truth `(windowX, windowY)` of `targetOffset`.
 *
 * Recording these per-session anchors and re-anchoring every line in [TrackpadTextLayout]:
 * - With 1 anchor on a line: eliminates 100% of cross-line horizontal/vertical offset drift (0.0px at anchor).
 * - With >= 2 anchors on a line: piecewise-linearly maps the line strictly through every host anchor,
 *   eliminating mixed CJK/ASCII font-width mismatch across the entire line.
 * - Never re-probes an already-recorded offset -> mathematically guaranteed zero oscillation!
 *
 * Pure Kotlin (zero `android.*` imports) so every probe guard and re-anchoring formula is JVM unit-testable.
 */
internal class TrackpadLiveServoController(
    private val probeIntervalMs: Long = 55L,
    private val inFlightTimeoutMs: Long = 115L,
) {
    private data class LineAnchor(
        val offset: Int,
        val predX: Float,
        val actualX: Float,
        val actualY: Float,
    )

    private val probedAnchors = HashMap<Int, Pair<Float, Float>>(32)
    private var lastProbedOffset: Int = -1
    private var lastProbeMs: Long = 0L
    private var inFlight: Boolean = false
    private var lastRecordedOffset: Int = -1
    private var lastRecordedX: Float = Float.NaN
    private var lastRecordedY: Float = Float.NaN

    fun reset() {
        probedAnchors.clear()
        lastProbedOffset = -1
        lastProbeMs = 0L
        inFlight = false
        lastRecordedOffset = -1
        lastRecordedX = Float.NaN
        lastRecordedY = Float.NaN
    }

    fun anchorCount(): Int = probedAnchors.size

    fun hasAnchor(offset: Int): Boolean = probedAnchors.containsKey(offset)

    /**
     * Decide whether we should send a live `ic.setSelection(targetOffset, targetOffset)` probe now.
     * Strictly skips already-known offsets to guarantee zero oscillation.
     */
    fun shouldProbe(targetOffset: Int, nowMs: Long): Boolean {
        if (targetOffset < 0) return false
        if (probedAnchors.containsKey(targetOffset)) return false
        if (targetOffset == lastProbedOffset && (nowMs - lastProbeMs) < 400L) return false
        if (lastProbeMs > 0L && (nowMs - lastProbeMs) < probeIntervalMs) return false
        if (inFlight && (nowMs - lastProbeMs) < inFlightTimeoutMs) return false
        return true
    }

    fun markProbeSent(targetOffset: Int, nowMs: Long) {
        lastProbedOffset = targetOffset
        lastProbeMs = nowMs
        inFlight = true
    }

    /**
     * Record a ground-truth `(windowX, windowY)` returned by host `CursorAnchorInfo` for [offset].
     *
     * When two consecutive anchors are adjacent offsets (`|offset - prev| == 1`) on the same visual
     * line, returns `Pair(charOffset, exactAdvancePx)` so [HostTextMetricsRecorder] can immediately
     * learn that exact glyph width too!
     */
    fun recordHostAnchor(offset: Int, windowX: Float, windowY: Float): Pair<Int, Float>? {
        if (offset < 0 || windowX.isNaN() || windowY.isNaN()) return null
        // Chrome/WebView stale-coords double-packet guard: when selection changes (e.g. from an
        // ic.setSelection probe), Chromium frequently emits an intermediate callback carrying the
        // NEW offset with the PREVIOUS offset's coordinates 2-6ms before the real frame arrives,
        // or (in frozen WebAPK states) repeats the exact same coordinates forever.
        // Rejecting duplicate coordinates on a changed offset keeps `inFlight = true` until the
        // genuine moved anchor arrives and prevents corrupting `probedAnchors` or `adjacentAdvance`.
        if (lastRecordedOffset >= 0 &&
            offset != lastRecordedOffset &&
            !lastRecordedX.isNaN() &&
            !lastRecordedY.isNaN() &&
            abs(windowX - lastRecordedX) < 1.0f &&
            abs(windowY - lastRecordedY) < 1.0f
        ) {
            return null
        }
        probedAnchors[offset] = Pair(windowX, windowY)
        if (offset == lastProbedOffset) {
            inFlight = false
        }
        var adjacentAdvance: Pair<Int, Float>? = null
        if (lastRecordedOffset >= 0 &&
            abs(offset - lastRecordedOffset) == 1 &&
            !lastRecordedX.isNaN() &&
            !lastRecordedY.isNaN() &&
            abs(windowY - lastRecordedY) <= 12f
        ) {
            val advance = abs(windowX - lastRecordedX)
            if (advance > 1.5f) {
                adjacentAdvance = Pair(minOf(offset, lastRecordedOffset), advance)
            }
        }
        lastRecordedOffset = offset
        lastRecordedX = windowX
        lastRecordedY = windowY
        return adjacentAdvance
    }

    private fun predictedXForOffset(line: TrackedLine, offset: Int): Float? {
        if (line.chars.isEmpty()) {
            return when (offset) {
                line.startOffset -> line.left
                line.endOffset -> line.right
                else -> null
            }
        }
        for (c in line.chars) {
            if (c.offset == offset) return c.left
        }
        if (offset == line.endOffset) return line.chars.last().right
        if (offset == line.startOffset) return line.chars.first().left
        for (c in line.chars) {
            if (c.offset + 1 == offset) return c.right
        }
        return null
    }

    /**
     * Re-anchor every line in [layout] against all host-verified anchors collected during this
     * trackpad session. Preserves contiguous char edges and never distorts non-probed lines.
     */
    fun applyAnchorsToLayout(layout: TrackpadTextLayout): TrackpadTextLayout {
        if (probedAnchors.isEmpty() || layout.lines.isEmpty()) return layout
        val yTol = (layout.lineHeightPx * 0.68f).coerceAtLeast(18f)
        var anyModified = false

        val updatedLines = layout.lines.map { line ->
            val matched = ArrayList<LineAnchor>(4)
            for ((off, xy) in probedAnchors) {
                if (off !in line.startOffset..line.endOffset) continue
                val (ax, ay) = xy
                if (abs(ay - line.centerY) > yTol) continue
                // At a shared soft-wrap boundary (prev.endOffset == next.startOffset), assign strictly to the closer line in Y
                var closerOtherLine = false
                for (other in layout.lines) {
                    if (other.lineIndex == line.lineIndex) continue
                    if (off in other.startOffset..other.endOffset && abs(ay - other.centerY) + 0.5f < abs(ay - line.centerY)) {
                        closerOtherLine = true
                        break
                    }
                }
                if (closerOtherLine) continue
                val predX = predictedXForOffset(line, off) ?: continue
                matched.add(LineAnchor(offset = off, predX = predX, actualX = ax, actualY = ay))
            }
            if (matched.isEmpty()) {
                line
            } else {
                anyModified = true
                matched.sortBy { it.offset }
                // Keep strictly monotonic predX AND strictly increasing actualX (> 1px) so duplicate
                // or frozen host coordinates can never collapse characters between anchors to 1px slivers.
                val anchors = ArrayList<LineAnchor>(matched.size)
                for (a in matched) {
                    val last = anchors.lastOrNull()
                    if (last == null) {
                        anchors.add(a)
                    } else if (a.predX > last.predX + 0.5f && a.actualX > last.actualX + 1.0f) {
                        anchors.add(a)
                    }
                }
                val dy = anchors.sumOf { (it.actualY - line.centerY).toDouble() }.toFloat() / anchors.size.toFloat()

                fun mapX(x: Float): Float {
                    if (anchors.size == 1) {
                        return x + (anchors[0].actualX - anchors[0].predX)
                    }
                    val first = anchors.first()
                    if (x <= first.predX) return first.actualX + (x - first.predX)
                    val last = anchors.last()
                    if (x >= last.predX) return last.actualX + (x - last.predX)
                    for (i in 0 until anchors.size - 1) {
                        val a0 = anchors[i]
                        val a1 = anchors[i + 1]
                        if (x <= a1.predX) {
                            val span = (a1.predX - a0.predX).coerceAtLeast(0.001f)
                            val t = ((x - a0.predX) / span).coerceIn(0f, 1f)
                            return a0.actualX + t * (a1.actualX - a0.actualX)
                        }
                    }
                    return last.actualX + (x - last.predX)
                }

                val newChars = line.chars.map { c ->
                    val nl = mapX(c.left)
                    val nr = mapX(c.right).coerceAtLeast(nl + 1f)
                    c.copy(
                        left = nl,
                        right = nr,
                        top = c.top + dy,
                        bottom = c.bottom + dy,
                    )
                }
                val newLeft = newChars.firstOrNull()?.left ?: mapX(line.left)
                val newRight = newChars.lastOrNull()?.right ?: mapX(line.right).coerceAtLeast(newLeft)
                line.copy(
                    left = newLeft,
                    right = newRight,
                    top = line.top + dy,
                    bottom = line.bottom + dy,
                    chars = newChars,
                )
            }
        }

        return if (anyModified) layout.copy(lines = updatedLines) else layout
    }
}

/**
 * Pure-Kotlin offset resolver for Focus-Safe Relative Trackpad Mode (when host `CursorAnchorInfo`
 * is unavailable, e.g. Chrome `SameTaskWebApkActivity` returning `NaN`).
 *
 * Computes the next absolute/local offset strictly within `[0, fullText.length]` for horizontal
 * (`dx`) and vertical (`dy`) steps without ever emitting `KEYCODE_DPAD_*` events that could trigger
 * `ViewRootImpl.focusSearch()` and steal focus out of the editor.
 */
internal object RelativeTrackpadStepResolver {
    private fun visualUnits(ch: Char): Int = if (ch.code > 0x7F) 2 else 1

    /**
     * Resolve a vertical step of [dyLines] (`< 0` up, `> 0` down) inside [fullText] from [caretOffset].
     *
     * - If the text contains hard `'\n'` line breaks in the requested direction, steps cleanly across
     *   paragraphs preserving visual column units.
     * - Otherwise (soft-wrapped paragraph without `'\n'`), steps by [softWrapVisualUnitsPerLine]
     *   visual width units per visual line (default 36 units ≈ 18 CJK chars or 36 ASCII chars on mobile),
     *   strictly clamped to `[0, fullText.length]`.
     */
    fun resolveVerticalOffset(
        fullText: String,
        caretOffset: Int,
        dyLines: Int,
        softWrapVisualUnitsPerLine: Int = 36,
    ): Int {
        if (fullText.isEmpty() || dyLines == 0) return caretOffset.coerceIn(0, fullText.length)
        var cur = caretOffset.coerceIn(0, fullText.length)
        val dir = if (dyLines < 0) -1 else 1
        val steps = abs(dyLines).coerceAtMost(6)
        val unitStride = softWrapVisualUnitsPerLine.coerceIn(16, 60)

        repeat(steps) {
            val paraStart = fullText.lastIndexOf('\n', (cur - 1).coerceAtLeast(0)).let {
                if (cur == 0 || it < 0) 0 else it + 1
            }
            val paraEnd = fullText.indexOf('\n', cur).let { if (it < 0) fullText.length else it }
            var colUnits = 0
            for (i in paraStart until cur) {
                colUnits += visualUnits(fullText[i])
            }

            if (dir < 0) {
                if (colUnits >= unitStride) {
                    // Move up one soft-wrapped visual line within the same paragraph
                    var rem = unitStride
                    var next = cur
                    while (next > paraStart && rem > 0) {
                        next--
                        rem -= visualUnits(fullText[next])
                    }
                    cur = next
                } else if (paraStart > 0) {
                    // Move to the previous hard-newline paragraph, matching visual column
                    val prevParaEnd = paraStart - 1
                    val prevParaStart = fullText.lastIndexOf('\n', (prevParaEnd - 1).coerceAtLeast(0)).let {
                        if (prevParaEnd == 0 || it < 0) 0 else it + 1
                    }
                    var acc = 0
                    var next = prevParaStart
                    while (next < prevParaEnd && acc + visualUnits(fullText[next]) <= colUnits) {
                        acc += visualUnits(fullText[next])
                        next++
                    }
                    cur = next
                } else {
                    cur = 0
                }
            } else {
                var remainingUnitsInPara = 0
                for (i in cur until paraEnd) {
                    remainingUnitsInPara += visualUnits(fullText[i])
                }
                if (remainingUnitsInPara >= unitStride) {
                    // Move down one soft-wrapped visual line within the same paragraph
                    var rem = unitStride
                    var next = cur
                    while (next < paraEnd && rem > 0) {
                        rem -= visualUnits(fullText[next])
                        next++
                    }
                    cur = next
                } else if (paraEnd < fullText.length) {
                    // Move to the next hard-newline paragraph, matching visual column
                    val nextParaStart = paraEnd + 1
                    val nextParaEnd = fullText.indexOf('\n', nextParaStart).let {
                        if (it < 0) fullText.length else it
                    }
                    var acc = 0
                    var next = nextParaStart
                    while (next < nextParaEnd && acc + visualUnits(fullText[next]) <= colUnits) {
                        acc += visualUnits(fullText[next])
                        next++
                    }
                    cur = next
                } else {
                    cur = fullText.length
                }
            }
        }
        return cur.coerceIn(0, fullText.length)
    }
}

/**
 * Editable target resolved around the caret for the cursor-anchored floating `⬡` Honeycomb pill.
 */
internal data class CursorPillTarget(
    val label: String,
    val shiftLeftByOne: Boolean,
    val leftLabel: String = "",
    val rightLabel: String = "",
) {
    /** True when the caret sits between two distinct editable tokens (e.g. `天|气` or `好|world`). */
    val isSplit: Boolean
        get() = leftLabel.isNotEmpty() && rightLabel.isNotEmpty()
}

/**
 * Exact window-coordinate bounds for the cursor-anchored floating `⬡` micro-pill.
 * Shared verbatim by `VoidInputImeService.onComputeInsets` (TOUCHABLE_INSETS_REGION) and
 * `VoidInputKeyboardView` (Compose overlay) so touch hitbox and visual capsule match 1:1.
 */
internal data class CursorPillBounds(
    val left: Float,
    val top: Float,
    val width: Float,
    val height: Float,
    val touchLeft: Int,
    val touchTop: Int,
    val touchRight: Int,
    val touchBottom: Int,
    val placedAbove: Boolean,
)

/**
 * Single-source-of-truth target resolver & non-obstructing layout engine for the floating
 * cursor-anchored `⬡` Honeycomb trigger pill (100% pure Kotlin, JVM unit-testable).
 */
internal object CursorReselectPillLayout {
    fun isEditableWordChar(ch: Char?): Boolean {
        if (ch == null) return false
        return ch in '\u4e00'..'\u9fff' || ch in 'a'..'z' || ch in 'A'..'Z'
    }

    private fun isAsciiLetter(ch: Char): Boolean = ch in 'a'..'z' || ch in 'A'..'Z'

    private fun formatEnWordLabel(word: String): String =
        if (word.length <= 7) word else "${word.take(6)}…"

    /**
     * Resolve which character/word(s) Honeycomb will open on if the user taps the cursor pill.
     *
     * When the caret sits between TWO distinct editable tokens (e.g. `今天|气` after tapping the
     * right half of `天`, or `你好|world`), returns a straddling split target (`leftLabel="天"`,
     * `rightLabel="气"`) so the left half of the floating pill sits above `天` and the right half
     * sits above `气` — eliminating the classic "tapped right half of char -> edited next char" miss!
     * Returns `null` when there is no editable CJK/English character around the caret.
     */
    fun resolveTarget(textBefore: String, textAfter: String): CursorPillTarget? {
        val leftCh = textBefore.lastOrNull()
        val rightCh = textAfter.firstOrNull()
        val leftEditable = leftCh != null && isEditableWordChar(leftCh)
        val rightEditable = rightCh != null && isEditableWordChar(rightCh)

        // Caret inside the middle of a single English word (`wo|rld`) -> single unified word pill
        if (leftEditable && rightEditable && isAsciiLetter(leftCh) && isAsciiLetter(rightCh)) {
            var start = textBefore.length
            while (start > 0 && isAsciiLetter(textBefore[start - 1])) start--
            var end = 0
            while (end < textAfter.length && isAsciiLetter(textAfter[end])) end++
            val word = textBefore.substring(start) + textAfter.substring(0, end)
            return CursorPillTarget(label = formatEnWordLabel(word), shiftLeftByOne = false)
        }

        // Caret straddles two distinct editable characters/words (`天|气`, `好|world`, `hello|世`)
        if (leftEditable && rightEditable) {
            val lLabel = if (leftCh in '\u4e00'..'\u9fff') {
                leftCh.toString()
            } else {
                var start = textBefore.length
                while (start > 0 && isAsciiLetter(textBefore[start - 1])) start--
                formatEnWordLabel(textBefore.substring(start))
            }
            val rLabel = if (rightCh in '\u4e00'..'\u9fff') {
                rightCh.toString()
            } else {
                var end = 0
                while (end < textAfter.length && isAsciiLetter(textAfter[end])) end++
                formatEnWordLabel(textAfter.substring(0, end))
            }
            return CursorPillTarget(
                label = "$lLabel|$rLabel",
                shiftLeftByOne = false,
                leftLabel = lLabel,
                rightLabel = rLabel,
            )
        }

        if (rightEditable) {
            if (rightCh in '\u4e00'..'\u9fff') {
                return CursorPillTarget(label = rightCh.toString(), shiftLeftByOne = false)
            }
            var end = 0
            while (end < textAfter.length && isAsciiLetter(textAfter[end])) end++
            val word = textAfter.substring(0, end)
            return CursorPillTarget(label = formatEnWordLabel(word), shiftLeftByOne = false)
        }

        if (leftEditable) {
            if (leftCh in '\u4e00'..'\u9fff') {
                return CursorPillTarget(label = leftCh.toString(), shiftLeftByOne = true)
            }
            var start = textBefore.length
            while (start > 0 && isAsciiLetter(textBefore[start - 1])) start--
            val word = textBefore.substring(start)
            return CursorPillTarget(label = formatEnWordLabel(word), shiftLeftByOne = true)
        }

        return null
    }

    /**
     * Compute non-obstructing visual & touch bounds for the floating `⬡` pill anchored to
     * `(caretX, caretY)` in IME root-window coordinates.
     *
     * Prefers floating cleanly ABOVE the text line (zero overlap with the text itself or Android's
     * bottom teardrop cursor handle), automatically flipping below when the caret is near the top
     * status bar (e.g. Chrome omnibox / top search field).
     */
    fun compute(
        caretX: Float,
        caretY: Float,
        lineHeightPx: Float,
        label: String,
        rootWidthPx: Float,
        maxBottomPx: Float,
        density: Float,
    ): CursorPillBounds? {
        if (rootWidthPx <= 0f || maxBottomPx <= 0f || density <= 0f) return null
        val safeLabel = label.ifBlank { "改字" }
        val isSplitLabel = '|' in safeLabel
        val isCjk = safeLabel.any { it in '\u4e00'..'\u9fff' }
        val widthDp = when {
            isSplitLabel -> {
                val parts = safeLabel.split('|', limit = 2)
                val lPart = parts.getOrNull(0).orEmpty()
                val rPart = parts.getOrNull(1).orEmpty()
                val lW = if (lPart.any { it in '\u4e00'..'\u9fff' }) 44f else (26f + lPart.length * 7.2f).coerceIn(44f, 72f)
                val rW = if (rPart.any { it in '\u4e00'..'\u9fff' }) 44f else (26f + rPart.length * 7.2f).coerceIn(44f, 72f)
                (lW + rW + 8f).coerceIn(92f, 154f)
            }
            isCjk && safeLabel.length <= 1 -> 58f
            isCjk -> (44f + safeLabel.length * 13f).coerceIn(58f, 92f)
            else -> (40f + safeLabel.length * 7.2f).coerceIn(58f, 102f)
        }
        val pillW = (widthDp * density).coerceAtMost((rootWidthPx - 16f * density).coerceAtLeast(48f * density))
        val pillH = 30f * density
        val marginX = 8f * density
        val safeTop = 44f * density
        val halfLineH = (if (lineHeightPx > 0f) lineHeightPx else 22f * density).coerceIn(14f * density, 48f * density) * 0.5f
        val gapAbove = 8f * density
        // Clear Android's native ~28-32dp bottom teardrop cursor handle (which renders in a
        // higher-Z PopupWindow and steals touches if overlapped) when flipping below a top bar!
        val gapBelow = 38f * density

        val aboveTop = caretY - halfLineH - gapAbove - pillH
        val belowTop = caretY + halfLineH + gapBelow

        val placedAbove: Boolean
        val pillTop: Float
        if (aboveTop >= safeTop) {
            placedAbove = true
            pillTop = aboveTop.coerceAtMost((maxBottomPx - pillH - 4f * density).coerceAtLeast(4f * density))
        } else if (belowTop + pillH <= maxBottomPx - 4f * density) {
            placedAbove = false
            pillTop = belowTop
        } else {
            placedAbove = true
            pillTop = aboveTop.coerceIn(4f * density, (maxBottomPx - pillH - 4f * density).coerceAtLeast(4f * density))
        }

        val pillLeft = (caretX - pillW * 0.5f)
            .coerceIn(marginX, (rootWidthPx - pillW - marginX).coerceAtLeast(marginX))

        // Asymmetric touch padding: never bleed downward onto the text line itself when placed above,
        // so tapping adjacent characters on the text line still passes 100% straight through to the host!
        val padX = 3f * density
        val padTop = (if (placedAbove) 4f else 1f) * density
        val padBottom = (if (placedAbove) 1f else 4f) * density

        val tLeft = (pillLeft - padX).toInt().coerceIn(0, rootWidthPx.toInt())
        val tRight = (pillLeft + pillW + padX).toInt().coerceIn(tLeft, rootWidthPx.toInt())
        val tTop = (pillTop - padTop).toInt().coerceIn(0, maxBottomPx.toInt())
        val tBottom = (pillTop + pillH + padBottom).toInt().coerceIn(tTop, maxBottomPx.toInt())
        if (tRight <= tLeft || tBottom <= tTop) return null

        return CursorPillBounds(
            left = pillLeft,
            top = pillTop,
            width = pillW,
            height = pillH,
            touchLeft = tLeft,
            touchTop = tTop,
            touchRight = tRight,
            touchBottom = tBottom,
            placedAbove = placedAbove,
        )
    }
}

internal enum class FallbackStripSide {
    LEFT_EN,
    CENTER_CURRENT,
    RIGHT_ZH,
}

internal data class FallbackStripItem(
    val candidate: ReselectCandidateUi,
    val side: FallbackStripSide,
)

internal data class FallbackStripPartition(
    val items: List<FallbackStripItem>,
    val centerIndex: Int,
)

/**
 * Pure-Kotlin partitioner for the coordinate-less traditional horizontal candidate strip:
 * - **Center**: current selected text (`isCurrent == true`), auto-centered in the viewport.
 * - **Left of center**: English candidates (reversed so highest-priority EN sits immediately left of center).
 * - **Right of center**: Chinese candidates (highest-priority ZH sits immediately right of center).
 */
internal object FallbackCandidateStripModel {
    fun build(
        options: List<ReselectCandidateUi>,
        centerText: String,
        wholeSpanEnIndex: Int? = null,
        wholeSpanAltEnIndex: Int? = null,
    ): FallbackStripPartition? {
        if (options.isEmpty()) return null
        val center = options.firstOrNull { it.isCurrent }
            ?: options.firstOrNull { it.text == centerText }
            ?: options.first()

        val enOrdered = ArrayList<ReselectCandidateUi>()
        val seenEn = HashSet<Int>()
        val zhOrdered = ArrayList<ReselectCandidateUi>()

        // Prioritize whole-span English conversions closest to center on the left side
        if (wholeSpanEnIndex != null && wholeSpanEnIndex != center.index) {
            options.firstOrNull { it.index == wholeSpanEnIndex }?.let {
                enOrdered.add(it)
                seenEn.add(it.index)
            }
        }
        if (wholeSpanAltEnIndex != null && wholeSpanAltEnIndex != center.index && seenEn.add(wholeSpanAltEnIndex)) {
            options.firstOrNull { it.index == wholeSpanAltEnIndex }?.let {
                enOrdered.add(it)
            }
        }

        for (opt in options) {
            if (opt.index == center.index || seenEn.contains(opt.index)) continue
            val isEn = opt.kind == "en" || opt.kind == "raw" || opt.text.all { it.code < 0x80 }
            if (isEn) {
                enOrdered.add(opt)
                seenEn.add(opt.index)
            } else {
                zhOrdered.add(opt)
            }
        }

        // Reverse EN so rank-1 EN sits IMMEDIATELY left of center and lower-rank EN extend leftward
        val leftItems = enOrdered.asReversed().map { FallbackStripItem(it, FallbackStripSide.LEFT_EN) }
        val centerItem = FallbackStripItem(center, FallbackStripSide.CENTER_CURRENT)
        val rightItems = zhOrdered.map { FallbackStripItem(it, FallbackStripSide.RIGHT_ZH) }

        val items = ArrayList<FallbackStripItem>(leftItems.size + 1 + rightItems.size)
        items.addAll(leftItems)
        items.add(centerItem)
        items.addAll(rightItems)

        return FallbackStripPartition(
            items = items,
            centerIndex = leftItems.size,
        )
    }
}

/**
 * Pure-Kotlin 2D Gboard-style direct cursor-sliding accumulator used when host editors do not
 * provide CursorAnchorInfo coordinates. Supports smooth horizontal char-by-char sliding AND
 * intentional vertical cross-line stepping with axis-dominance jitter suppression.
 */
internal class DirectCursorSlideAccumulator(
    private val stepXPx: Float,
    private val stepYPx: Float,
) {
    private var accumX: Float = 0f
    private var accumY: Float = 0f

    fun reset() {
        accumX = 0f
        accumY = 0f
    }

    /**
     * Feed finger delta `(dxPx, dyPx)` and return discrete `(dxChars, dyLines)` steps to emit now.
     */
    fun accumulate(dxPx: Float, dyPx: Float): Pair<Int, Int> {
        val absX = kotlin.math.abs(dxPx)
        val absY = kotlin.math.abs(dyPx)
        // Axis-dominance damping prevents horizontal char sliding from accidentally jumping lines
        // and prevents vertical line jumping from drifting sideways!
        if (absX >= absY * 1.45f) {
            accumX += dxPx
            accumY *= 0.65f
        } else if (absY >= absX * 1.45f) {
            accumY += dyPx
            accumX *= 0.65f
        } else {
            accumX += dxPx
            accumY += dyPx
        }

        var stepX = 0
        var stepY = 0
        if (stepXPx > 0f && kotlin.math.abs(accumX) >= stepXPx) {
            stepX = (accumX / stepXPx).toInt().coerceIn(-4, 4)
            accumX -= stepX * stepXPx
        }
        if (stepYPx > 0f && kotlin.math.abs(accumY) >= stepYPx) {
            stepY = (accumY / stepYPx).toInt().coerceIn(-3, 3)
            accumY -= stepY * stepYPx
        }
        return stepX to stepY
    }
}

/**
 * Pure-Kotlin detector for activating Text Selection Mode when the user immediately re-presses
 * near the lift point right after finishing a Spacebar trackpad cursor move.
 */
internal object PostTrackpadSelectReengageDetector {
    const val REENGAGE_WINDOW_MS: Long = 480L
    const val REENGAGE_RADIUS_DP: Float = 52f

    fun shouldReengage(
        releaseX: Float,
        releaseY: Float,
        releaseTimeMs: Long,
        pressX: Float,
        pressY: Float,
        pressTimeMs: Long,
        density: Float,
    ): Boolean {
        if (releaseTimeMs <= 0L) return false
        val dt = pressTimeMs - releaseTimeMs
        if (dt < 0L || dt > REENGAGE_WINDOW_MS) return false
        val maxDist = REENGAGE_RADIUS_DP * density.coerceAtLeast(1f)
        val dist = hypot((pressX - releaseX).toDouble(), (pressY - releaseY).toDouble()).toFloat()
        return dist <= maxDist
    }
}

/**
 * Pure-Kotlin distance-proportional text-box edge auto-scroller for long overflowing text fields.
 *
 * Whenever the virtual trackpad cursor moves to/past the edge of the host editor's viewport
 * (in CURSOR, SELECT, or DELETE_SELECT mode) AND more text exists beyond that edge, emits
 * discrete `(dxChars, dyLines)` scroll steps whose speed scales smoothly with the cursor's
 * overshoot distance outside the text box.
 */
internal class TrackpadEdgeAutoScroller {
    private var accumX: Float = 0f
    private var accumY: Float = 0f

    var isEdgeScrolling: Boolean = false
        private set

    fun reset() {
        accumX = 0f
        accumY = 0f
        isEdgeScrolling = false
    }

    companion object {
        private const val DEADZONE_DP = 2f
        private const val MAX_OVERSHOOT_DP = 96f
        private const val SCREEN_FLUSH_THRESHOLD_DP = 14f
        private const val SCREEN_FLUSH_INNER_MARGIN_DP = 8f
        private const val MIN_LINES_PER_SEC = 2.0f
        private const val MAX_LINES_PER_SEC = 16.0f
        private const val MIN_CHARS_PER_SEC = 4.0f
        private const val MAX_CHARS_PER_SEC = 28.0f

        fun computeVerticalLinesPerSec(overshootPx: Float, density: Float): Float {
            val d = density.coerceAtLeast(1f)
            val deadzone = DEADZONE_DP * d
            if (overshootPx <= deadzone) return 0f
            val span = ((MAX_OVERSHOOT_DP - DEADZONE_DP) * d).coerceAtLeast(1f)
            val t = ((overshootPx - deadzone) / span).coerceIn(0f, 1f)
            return MIN_LINES_PER_SEC + (MAX_LINES_PER_SEC - MIN_LINES_PER_SEC) * (0.35f * t + 0.65f * t * t)
        }

        fun computeHorizontalCharsPerSec(overshootPx: Float, density: Float): Float {
            val d = density.coerceAtLeast(1f)
            val deadzone = DEADZONE_DP * d
            if (overshootPx <= deadzone) return 0f
            val span = ((MAX_OVERSHOOT_DP - DEADZONE_DP) * d).coerceAtLeast(1f)
            val t = ((overshootPx - deadzone) / span).coerceIn(0f, 1f)
            return MIN_CHARS_PER_SEC + (MAX_CHARS_PER_SEC - MIN_CHARS_PER_SEC) * (0.35f * t + 0.65f * t * t)
        }

        fun resolveViewportBounds(layout: TrackpadTextLayout): LineBoundsF? {
            val eb = layout.editorBoundsWindow
            if (eb != null && eb.width > 4f && eb.height > 4f) return eb
            if (layout.lines.isEmpty()) return null
            var minL = Float.MAX_VALUE
            var minT = Float.MAX_VALUE
            var maxR = -Float.MAX_VALUE
            var maxB = -Float.MAX_VALUE
            for (l in layout.lines) {
                if (l.left < minL) minL = l.left
                if (l.top < minT) minT = l.top
                if (l.right > maxR) maxR = l.right
                if (l.bottom > maxB) maxB = l.bottom
            }
            return if (maxR > minL && maxB > minT) LineBoundsF(minL, minT, maxR, maxB) else null
        }
    }

    /**
     * Advance edge auto-scroll by [dtSec] and return discrete `(dxChars, dyLines)` steps to emit now.
     *
     * [screenOvershootX] / [screenOvershootY] capture extra drag distance past [screenBounds] when
     * the text box sits flush against the keyboard or screen bezel.
     */
    fun step(
        ptrX: Float,
        ptrY: Float,
        screenOvershootX: Float,
        screenOvershootY: Float,
        screenBounds: LineBoundsF?,
        layout: TrackpadTextLayout?,
        dtSec: Float,
        density: Float,
    ): Pair<Int, Int> {
        if (layout == null || dtSec <= 0f) {
            reset()
            return 0 to 0
        }
        val box = resolveViewportBounds(layout) ?: run {
            reset()
            return 0 to 0
        }
        val d = density.coerceAtLeast(1f)
        val flushThresh = SCREEN_FLUSH_THRESHOLD_DP * d
        val flushInner = SCREEN_FLUSH_INNER_MARGIN_DP * d

        val effTop = if (screenBounds != null && box.top <= screenBounds.top + flushThresh) {
            box.top + flushInner
        } else {
            box.top
        }
        val effBottom = if (screenBounds != null && box.bottom >= screenBounds.bottom - flushThresh) {
            box.bottom - flushInner
        } else {
            box.bottom
        }
        val effLeft = if (screenBounds != null && box.left <= screenBounds.left + flushThresh) {
            box.left + flushInner
        } else {
            box.left
        }
        val effRight = if (screenBounds != null && box.right >= screenBounds.right - flushThresh) {
            box.right - flushInner
        } else {
            box.right
        }

        val topOvershoot = if (layout.hasTextAbove) {
            ((effTop - ptrY).coerceAtLeast(0f) + (-screenOvershootY).coerceAtLeast(0f))
        } else {
            0f
        }
        val bottomOvershoot = if (layout.hasTextBelow) {
            ((ptrY - effBottom).coerceAtLeast(0f) + screenOvershootY.coerceAtLeast(0f))
        } else {
            0f
        }
        val leftOvershoot = if (layout.hasTextLeft) {
            ((effLeft - ptrX).coerceAtLeast(0f) + (-screenOvershootX).coerceAtLeast(0f))
        } else {
            0f
        }
        val rightOvershoot = if (layout.hasTextRight) {
            ((ptrX - effRight).coerceAtLeast(0f) + screenOvershootX.coerceAtLeast(0f))
        } else {
            0f
        }

        val velY = when {
            topOvershoot > 0f && topOvershoot >= bottomOvershoot ->
                -computeVerticalLinesPerSec(topOvershoot, d)
            bottomOvershoot > 0f ->
                computeVerticalLinesPerSec(bottomOvershoot, d)
            else -> 0f
        }
        val velX = when {
            leftOvershoot > 0f && leftOvershoot >= rightOvershoot ->
                -computeHorizontalCharsPerSec(leftOvershoot, d)
            rightOvershoot > 0f ->
                computeHorizontalCharsPerSec(rightOvershoot, d)
            else -> 0f
        }

        if (velY == 0f) {
            accumY = 0f
        } else {
            if ((velY > 0f && accumY < 0f) || (velY < 0f && accumY > 0f)) {
                accumY = 0f
            }
            accumY += velY * dtSec
        }

        if (velX == 0f) {
            accumX = 0f
        } else {
            if ((velX > 0f && accumX < 0f) || (velX < 0f && accumX > 0f)) {
                accumX = 0f
            }
            accumX += velX * dtSec
        }

        var stepX = 0
        var stepY = 0
        if (abs(accumX) >= 1f) {
            stepX = accumX.toInt().coerceIn(-4, 4)
            accumX -= stepX
        }
        if (abs(accumY) >= 1f) {
            stepY = accumY.toInt().coerceIn(-3, 3)
            accumY -= stepY
        }

        isEdgeScrolling = (velX != 0f || velY != 0f)
        return stepX to stepY
    }
}

/**
 * Pure-Kotlin geometry output for highlighting a live text selection or pending delete range
 * across one or more visible lines in [TrackpadPointerOverlay].
 */
data class TrackpadSelectionVisual(
    val rects: List<LineBoundsF>,
    val anchorBeamX: Float? = null,
    val anchorBeamTop: Float = 0f,
    val anchorBeamBottom: Float = 0f,
    val selectedCharCount: Int = 0,
)

internal object TrackpadSelectionHighlightBuilder {
    /**
     * Render the translucent red delete-preview highlight (with strikethrough + anchor bar)
     * in `DELETE_SELECT` and blue selection highlight in `SELECT` whenever range mode is active.
     */
    fun shouldRenderEstimatedOverlay(
        mode: TrackpadInteractionMode,
        hasLiveHostSelection: Boolean,
    ): Boolean = mode != TrackpadInteractionMode.CURSOR

    fun build(
        layout: TrackpadTextLayout?,
        anchorAbs: Int?,
        focusAbs: Int?,
        anchorWindowX: Float? = null,
        anchorWindowY: Float? = null,
        focusWindowX: Float? = null,
        focusWindowY: Float? = null,
    ): TrackpadSelectionVisual {
        if (anchorAbs == null || focusAbs == null) {
            return TrackpadSelectionVisual(emptyList())
        }
        val loAbs = minOf(anchorAbs, focusAbs)
        val hiAbs = maxOf(anchorAbs, focusAbs)
        val count = (hiAbs - loAbs).coerceAtLeast(0)
        if (layout == null || layout.lines.isEmpty()) {
            return TrackpadSelectionVisual(emptyList(), selectedCharCount = count)
        }

        // Pixel-locked path: when both anchor and live focus window coordinates are known (e.g.
        // API 34+ SelectRangeGesture host-native hit-testing), anchor the top/bottom red highlight
        // edges directly to the exact anchor & pointer pixel coordinates across visible lines so
        // the red overlay, mouse pointer dot, and host native selection stay locked at 0px drift!
        if (anchorWindowX != null &&
            anchorWindowY != null &&
            focusWindowX != null &&
            focusWindowY != null
        ) {
            fun nearestLineIdx(y: Float): Int {
                var bestIdx = 0
                var bestDist = Float.MAX_VALUE
                for (i in layout.lines.indices) {
                    val lb = layout.lines[i]
                    val d = when {
                        y < lb.top -> lb.top - y
                        y > lb.bottom -> y - lb.bottom
                        else -> 0f
                    }
                    if (d < bestDist || (d == bestDist && abs(y - lb.centerY) < abs(y - layout.lines[bestIdx].centerY))) {
                        bestDist = d
                        bestIdx = i
                    }
                }
                return bestIdx
            }

            val aIdx = nearestLineIdx(anchorWindowY)
            val aLine = layout.lines[aIdx]
            val ax = anchorWindowX.coerceIn(aLine.left, aLine.right.coerceAtLeast(aLine.left))
            if (count == 0) {
                return TrackpadSelectionVisual(
                    rects = emptyList(),
                    anchorBeamX = ax,
                    anchorBeamTop = aLine.top,
                    anchorBeamBottom = aLine.bottom,
                    selectedCharCount = 0,
                )
            }
            val fIdx = nearestLineIdx(focusWindowY)
            val fLine = layout.lines[fIdx]
            val fx = focusWindowX.coerceIn(fLine.left, fLine.right.coerceAtLeast(fLine.left))
            val rects = ArrayList<LineBoundsF>((abs(aIdx - fIdx) + 1).coerceAtLeast(1))
            if (aIdx == fIdx) {
                val left = minOf(ax, fx)
                val right = maxOf(ax, fx)
                if (right > left + 0.5f) {
                    rects.add(LineBoundsF(left, aLine.top, right, aLine.bottom))
                }
            } else {
                val topIdx = minOf(aIdx, fIdx)
                val botIdx = maxOf(aIdx, fIdx)
                val topX = if (fIdx < aIdx) fx else ax
                val botX = if (fIdx < aIdx) ax else fx
                for (i in topIdx..botIdx) {
                    val line = layout.lines[i]
                    val l = if (i == topIdx) topX else line.left
                    val r = if (i == botIdx) botX else line.right
                    if (r > l + 0.5f) {
                        rects.add(LineBoundsF(l, line.top, r, line.bottom))
                    }
                }
            }
            return TrackpadSelectionVisual(
                rects = rects,
                anchorBeamX = ax,
                anchorBeamTop = aLine.top,
                anchorBeamBottom = aLine.bottom,
                selectedCharCount = count,
            )
        }

        val base = layout.baseOffset
        val anchorLocal = anchorAbs - base
        var anchorBeamX: Float? = null
        var anchorBeamTop = 0f
        var anchorBeamBottom = 0f

        for (line in layout.lines) {
            if (anchorLocal in line.startOffset..line.endOffset) {
                val x = resolveOffsetXOnLine(line, anchorLocal)
                if (x != null) {
                    anchorBeamX = x
                    anchorBeamTop = line.top
                    anchorBeamBottom = line.bottom
                    break
                }
            }
        }

        if (count == 0) {
            return TrackpadSelectionVisual(
                rects = emptyList(),
                anchorBeamX = anchorBeamX,
                anchorBeamTop = anchorBeamTop,
                anchorBeamBottom = anchorBeamBottom,
                selectedCharCount = 0,
            )
        }

        val loLocal = loAbs - base
        val hiLocal = hiAbs - base
        val rects = ArrayList<LineBoundsF>(layout.lines.size)
        for (line in layout.lines) {
            val segStart = maxOf(loLocal, line.startOffset)
            val segEnd = minOf(hiLocal, line.endOffset)
            if (segEnd <= segStart) continue
            val leftX = if (segStart <= line.startOffset) {
                line.chars.firstOrNull()?.left ?: line.left
            } else {
                resolveOffsetXOnLine(line, segStart) ?: line.left
            }
            val rightX = if (segEnd >= line.endOffset) {
                line.chars.lastOrNull()?.right ?: line.right
            } else {
                resolveOffsetXOnLine(line, segEnd) ?: line.right
            }
            if (rightX > leftX + 0.5f) {
                rects.add(LineBoundsF(leftX, line.top, rightX, line.bottom))
            }
        }

        return TrackpadSelectionVisual(
            rects = rects,
            anchorBeamX = anchorBeamX,
            anchorBeamTop = anchorBeamTop,
            anchorBeamBottom = anchorBeamBottom,
            selectedCharCount = count,
        )
    }

    private fun resolveOffsetXOnLine(line: TrackedLine, localOffset: Int): Float? {
        if (line.chars.isEmpty()) {
            return when {
                localOffset <= line.startOffset -> line.left
                else -> line.right
            }
        }
        if (localOffset <= line.startOffset) return line.chars.first().left
        if (localOffset >= line.endOffset) return line.chars.last().right
        for (c in line.chars) {
            if (c.offset == localOffset) return c.left
            if (c.offset + 1 == localOffset) return c.right
        }
        return line.chars.lastOrNull { it.offset < localOffset }?.right ?: line.chars.first().left
    }
}

/**
 * Pure-Kotlin geometry resolver for Android 14+ (API 34+) host-native `SelectRangeGesture`
 * hit-testing during `DELETE_SELECT` / `SELECT` drag operations.
 *
 * Asking the host editor itself (`TextView` / Compose `BasicTextField` / `WebView`) to resolve
 * `(ptrScreenX, ptrScreenY)` via official `InputConnection.performHandwritingGesture` eliminates
 * open-loop layout estimation drift so the floating mouse pointer dot and the system selection
 * edge stay locked to 0px across bold, custom-font, mixed CJK/ASCII, bulleted, and scrolled text.
 */
internal data class RangeGestureSpec(
    val startArea: LineBoundsF,
    val endArea: LineBoundsF,
    val draggingBackward: Boolean,
    val hitLineStart: Boolean,
    val hitLineEnd: Boolean,
    val cancelToAnchor: Boolean,
) {
    /**
     * Android AOSP `TextView.performSelectRangeGesture` requires `selectionStartArea` to be
     * earlier in reading order than `selectionEndArea` (rejecting reversed areas with FAILED!).
     */
    val orderedStartArea: LineBoundsF
        get() = if (draggingBackward) endArea else startArea

    val orderedEndArea: LineBoundsF
        get() = if (draggingBackward) startArea else endArea
}

internal object RangeGestureAreaResolver {
    fun buildSpec(
        anchorScreenX: Float,
        anchorScreenY: Float,
        ptrScreenX: Float,
        ptrScreenY: Float,
        visibleLinesScreen: List<LineBoundsF>,
        lineHeightPx: Float,
        density: Float,
    ): RangeGestureSpec {
        val safeLineH = lineHeightPx.coerceAtLeast(16f)
        val safeDensity = density.coerceAtLeast(1f)

        fun nearestLine(y: Float): LineBoundsF? {
            if (visibleLinesScreen.isEmpty()) return null
            var best = visibleLinesScreen[0]
            var bestDist = Float.MAX_VALUE
            for (lb in visibleLinesScreen) {
                val d = when {
                    y < lb.top -> lb.top - y
                    y > lb.bottom -> y - lb.bottom
                    else -> 0f
                }
                if (d < bestDist || (d == bestDist && abs(y - lb.centerY) < abs(y - best.centerY))) {
                    bestDist = d
                    best = lb
                }
            }
            return best
        }

        val anchorLine = nearestLine(anchorScreenY)
        val endLine = nearestLine(ptrScreenY)
        val anchorCenterY = anchorLine?.centerY ?: anchorScreenY
        val endCenterY = endLine?.centerY ?: ptrScreenY

        val sameLine = if (anchorLine != null && endLine != null) {
            abs(endLine.centerY - anchorLine.centerY) <= safeLineH * 0.45f
        } else {
            abs(ptrScreenY - anchorScreenY) <= safeLineH * 0.45f
        }
        val draggingBackward = when {
            !sameLine -> endCenterY < anchorCenterY
            else -> ptrScreenX < anchorScreenX
        }
        val cancelThresholdPx = (6f * safeDensity).coerceAtLeast(10f)
        val cancelToAnchor = sameLine && abs(ptrScreenX - anchorScreenX) <= cancelThresholdPx

        var hitLineStart = false
        var hitLineEnd = false
        val endInteriorBiasPx = (1.5f * safeDensity).coerceAtLeast(2f)
        val clampedEndX = if (endLine != null && endLine.width > 3f) {
            hitLineStart = ptrScreenX <= endLine.left + 1.5f
            hitLineEnd = ptrScreenX >= endLine.right - 1.5f
            val biasedX = when {
                hitLineStart -> endLine.left + endInteriorBiasPx
                hitLineEnd -> endLine.right - endInteriorBiasPx
                draggingBackward -> ptrScreenX + endInteriorBiasPx
                else -> ptrScreenX - endInteriorBiasPx
            }
            biasedX.coerceIn(endLine.left + 1f, endLine.right - 1f)
        } else {
            if (draggingBackward) ptrScreenX + endInteriorBiasPx else ptrScreenX - endInteriorBiasPx
        }

        val startHalfW = (2.5f * safeDensity).coerceAtLeast(3f)
        val rawStartCenterX = if (draggingBackward) {
            anchorScreenX - startHalfW
        } else {
            anchorScreenX + startHalfW
        }
        val clampedStartX = if (anchorLine != null && anchorLine.width > 3f) {
            rawStartCenterX.coerceIn(anchorLine.left + 1.5f, anchorLine.right - 1.5f)
        } else {
            rawStartCenterX
        }

        val boxHalfH = (safeLineH * 0.28f).coerceAtLeast(4f * safeDensity)
        // Razor-thin horizontal hairline (0.5px half-width) biased strictly toward the interior of
        // the selected span so `INCLUSION_STRATEGY_ANY_OVERLAP` NEVER bleeds onto the outside neighbor char!
        val endHalfW = 0.5f
        val startArea = LineBoundsF(
            left = clampedStartX - startHalfW * 0.75f,
            top = anchorCenterY - boxHalfH,
            right = clampedStartX + startHalfW * 0.75f,
            bottom = anchorCenterY + boxHalfH,
        )
        val endArea = LineBoundsF(
            left = clampedEndX - endHalfW,
            top = endCenterY - boxHalfH,
            right = clampedEndX + endHalfW,
            bottom = endCenterY + boxHalfH,
        )
        return RangeGestureSpec(
            startArea = startArea,
            endArea = endArea,
            draggingBackward = draggingBackward,
            hitLineStart = hitLineStart,
            hitLineEnd = hitLineEnd,
            cancelToAnchor = cancelToAnchor,
        )
    }

    /**
     * Given the host's newly selected `[hostLo, hostHi]` after a successful `SelectRangeGesture`
     * and our known exact starting [anchorAbs], compute the exact focus offset under the pointer.
     */
    fun resolveExactFocus(
        anchorAbs: Int,
        hostLo: Int,
        hostHi: Int,
        spec: RangeGestureSpec,
        minAbs: Int,
        maxAbs: Int,
    ): Int {
        if (spec.cancelToAnchor) return anchorAbs.coerceIn(minAbs, maxAbs)
        val lo = minOf(hostLo, hostHi).coerceIn(minAbs, maxAbs)
        val hi = maxOf(hostLo, hostHi).coerceIn(minAbs, maxAbs)
        return if (spec.draggingBackward) {
            val base = lo.coerceAtMost(anchorAbs)
            if (spec.hitLineEnd && base < anchorAbs) {
                (base + 1).coerceAtMost(anchorAbs)
            } else {
                base
            }
        } else {
            val base = hi.coerceAtLeast(anchorAbs)
            if (spec.hitLineStart && base > anchorAbs) {
                (base - 1).coerceAtLeast(anchorAbs)
            } else {
                base
            }
        }.coerceIn(minAbs, maxAbs)
    }
}

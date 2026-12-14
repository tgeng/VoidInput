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

data class TrackpadTextLayout(
    val lines: List<TrackedLine>,
    val caretOffset: Int,
    val totalTextLength: Int,
    val hasAbsoluteOffsets: Boolean,
    val lineHeightPx: Float,
)

enum class TrackpadHoverMode {
    /** Hovering directly on a character body -> frame highlight box; release moves caret & opens Honeycomb! */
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
    val beamX: Float = 0f,
    val beamTop: Float = 0f,
    val beamBottom: Float = 0f,
    val isAtSentenceEnd: Boolean = false,
)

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
    ): TrackpadTextLayout? {
        if (fullText.isEmpty()) return null
        val safeCaret = caretOffset.coerceIn(0, fullText.length)
        val safeLineH = lineHeightPx.coerceAtLeast(16f)

        val winStart = (safeCaret - MAX_WINDOW_SIDE_CHARS).coerceAtLeast(0)
        val winEnd = (safeCaret + MAX_WINDOW_SIDE_CHARS).coerceAtMost(fullText.length)
        val widths = FloatArray(winEnd - winStart)
        val preScale = if (charWidthCalibrationScale in 0.45f..2.2f) charWidthCalibrationScale else 1f
        for (i in winStart until winEnd) {
            val ch = fullText[i]
            widths[i - winStart] = if (ch == '\n' || ch == '\r') {
                0f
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
            )
        }

        val effectivePitch = if (measuredLinePitchPx > safeLineH * 0.85f && measuredLinePitchPx < safeLineH * 2.2f) {
            measuredLinePitchPx
        } else {
            safeLineH
        }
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
            wrapLeft = viewportLeft,
            wrapRight = viewportRight.coerceAtLeast(viewportLeft + 80f),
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
                for (end in winLo..winHi) {
                    if (end == firstNl) continue // already evaluated as hard newline
                    val w = prefixW[end] - prefixW[start]
                    val diff = w - targetW
                    var cost = baseCost + diff * diff
                    if (w > targetW * 1.14f + safeAvgW * 0.5f) {
                        val over = w - (targetW * 1.14f + safeAvgW * 0.5f)
                        cost += over * over * 2.5f
                    }
                    if (end in (start + 1) until maxEnd) {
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
                    (prevNlStart > winStart && fullText[prevNlStart - 1] == '\n' && rawLeft <= maxLineW * 1.32f) ||
                    (prevNlStart == 0 && leftTargetW < maxLineW * 0.90f && rawLeft <= maxLineW * 1.25f)
                if (likelySingleLine && cand in 0.50f..1.80f) {
                    caretSegScale = cand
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
                        (caretLineIdx == visibleLines.lastIndex || rawRight <= maxLineW * 1.25f)
                    if (likelySingleLine && cand in 0.50f..1.80f) {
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

        // Calibrate Paint char widths against actual visibleLineBounds + caretWindowX BEFORE splitting lines!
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
            val nlCountBefore = fullText.substring(0, safeCaret).count { it == '\n' }
            val topLooksVisible = nlCountBefore <= caretLineIdx &&
                visPrefixSum > 4f &&
                rawPrefixSum > 0f &&
                rawPrefixSum <= visPrefixSum * 1.22f &&
                (nlCountBefore > 0 || rawPrefixSum >= visPrefixSum * 0.78f)
            if (topLooksVisible) {
                val solved = partitionLinesGlobally(
                    fullText = fullText,
                    rangeStart = 0,
                    rangeEnd = safeCaret,
                    targetWidths = prefixTargets,
                    charWidth = ::charWidth,
                    avgCharW = lineHeightPx * 0.72f,
                    allowShortLastLine = false,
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
        charWidth: (Int) -> Float,
    ): TrackpadTextLayout {
        val halfH = lineHeightPx * 0.5f
        val lineW = (wrapRight - wrapLeft).coerceAtLeast(80f)

        // Build current line around caret first
        val leftAvail = (caretWindowX - wrapLeft).coerceAtLeast(0f)
        val rightAvail = (wrapRight - caretWindowX).coerceAtLeast(0f)
        val curStart = walkBackwardToWidth(fullText, winStart, safeCaret, leftAvail, charWidth)
        val curEnd = walkForwardToWidth(fullText, winEnd, safeCaret, rightAvail, charWidth)

        // Derive actual inner text left margin from caret line when curStart starts a paragraph
        // (avoids 16dp OutlinedTextField outer-border offset on lines above/below!)
        val caretLineLeftPx = if (curStart == 0 || (curStart > 0 && fullText[curStart - 1] == '\n')) {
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
            val start = walkBackwardToWidth(fullText, winStart, end, effectiveLineW, charWidth)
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
            val end = walkForwardToWidth(fullText, winEnd, start, effectiveLineW, charWidth)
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
        // for short '\n'-terminated lines: if calibrated rawSum is much narrower than targetSpan,
        // lay out characters at calibrated 1.0x width from spanLeft instead of stretching them!
        val isContainerWidePadded = isHardLineEnd && rawSum > 1f && rawSum < targetSpan * 0.72f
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
    ): TrackpadHoverTarget {
        if (layout == null || layout.lines.isEmpty()) {
            return TrackpadHoverTarget(mode = TrackpadHoverMode.FREE_RETICLE, targetOffset = 0)
        }

        val firstLine = layout.lines.first()
        val lastLine = layout.lines.last()
        val lineH = layout.lineHeightPx.coerceAtLeast(16f)

        // Dragging below the last visible line cleanly targets exact end-of-sentence!
        if (ptrY > lastLine.bottom + lineH * 0.45f) {
            return TrackpadHoverTarget(
                mode = TrackpadHoverMode.BETWEEN_CHARS,
                targetOffset = layout.totalTextLength,
                beamX = lastLine.right,
                beamTop = lastLine.top,
                beamBottom = lastLine.bottom,
                isAtSentenceEnd = true,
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

        val firstChar = targetLine.chars.first()
        val lastChar = targetLine.chars.last()
        val firstGap = gapZoneFor(firstChar, previous?.charBox?.offset == firstChar.offset)
        val lastGap = gapZoneFor(lastChar, previous?.charBox?.offset == lastChar.offset)

        // Left of first char -> snap vertical I-beam to line start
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

        // At or past right edge of last char -> snap vertical I-beam cleanly to line end / sentence end!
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

        // Find the character containing ptrX (or nearest horizontally)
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


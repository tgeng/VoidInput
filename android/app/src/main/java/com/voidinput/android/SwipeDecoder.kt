package com.voidinput.android

import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class SwipePoint(
    val x: Float,
    val y: Float,
    val timeMs: Long = 0L,
)

data class SwipeLexiconEntry(
    val lower: String,
    val display: String,
    val logFreq: Float,
)

data class SwipeCandidate(
    val word: String,
    val lower: String,
    val score: Float,
    val geoScore: Float = score,
)

/**
 * Pure-Kotlin SHARK²-inspired English Glide/Swipe Typing Decoder (zero `android.*` imports).
 *
 * Combines:
 * 1. Canonical QWERTY projection from live `KeyGeometry` (works across docked, floating, resized,
 *    landscape, and split foldable layouts without re-baking word templates).
 * 2. `(firstKey, lastKey)` 26×26 bucket pruning + path-length pruning (< 2ms over 28k words).
 * 3. Elastic windowed Location Distance + Scale/Shift-Invariant Shape Distance (24 resampled pts).
 * 4. Exact monotonic DP Key-Order Alignment (cleanly separates `form` vs `from`, `world` vs `would`).
 * 5. Sharp-Corner Coverage (penalizes words that leave distinct user turning corners unexplained).
 * 6. Endpoint precision + lexicon log-frequency prior (Layer 2 OpenJev then rescores Top-K by context).
 */
class SwipeDecoder {
    private data class WordRecord(
        val lower: String,
        val display: String,
        val dedup: String,
        val logFreq: Float,
        val idealPathLen: Float,
    )

    // 26 x 26 buckets indexed by (firstChar - 'a') * 26 + (lastChar - 'a')
    private var buckets: Array<ArrayList<WordRecord>> = Array(26 * 26) { ArrayList(0) }
    @Volatile
    var wordCount: Int = 0
        private set

    val isLoaded: Boolean
        get() = wordCount > 0

    /**
     * Load the English vocabulary directly from VoidInput's bundled `lexicon.json` string.
     * Filters to pure alphabetic words (`2..20` chars) and retains the top [maxWords] by logFreq.
     */
    fun loadFromLexiconJson(lexiconJson: String, maxWords: Int = DEFAULT_MAX_WORDS) {
        val root = JSONObject(lexiconJson)
        val enObj = root.optJSONObject("english") ?: return
        val entries = ArrayList<SwipeLexiconEntry>(min(enObj.length(), maxWords + 2048))
        val keys = enObj.keys()
        var hasIm = false
        while (keys.hasNext()) {
            val rawKey = keys.next()
            if (rawKey.length !in 2..20 || !isPureLowerAscii(rawKey)) continue
            val arr = enObj.optJSONArray(rawKey) ?: continue
            val display = arr.optString(0, rawKey).ifBlank { rawKey }
            val logFreq = arr.optDouble(1, 0.5).toFloat()
            if (rawKey == "im") hasIm = true
            entries.add(SwipeLexiconEntry(rawKey, display, logFreq))
        }
        if (!hasIm) {
            entries.add(SwipeLexiconEntry("im", "I'm", 9.8f))
        }
        loadFromEntries(entries, maxWords)
    }

    /**
     * Load from an in-memory list of [SwipeLexiconEntry] (also used by JVM unit tests & benchmarks).
     */
    fun loadFromEntries(entries: List<SwipeLexiconEntry>, maxWords: Int = DEFAULT_MAX_WORDS) {
        val sorted = entries
            .asSequence()
            .filter { it.lower.length in 2..20 && isPureLowerAscii(it.lower) }
            .sortedByDescending { it.logFreq }
            .take(maxWords)
            .toList()

        val nextBuckets = Array(26 * 26) { ArrayList<WordRecord>() }
        var count = 0
        for (e in sorted) {
            val dedup = deduplicateConsecutive(e.lower)
            val firstIdx = dedup.first() - 'a'
            val lastIdx = dedup.last() - 'a'
            if (firstIdx !in 0..25 || lastIdx !in 0..25) continue
            val idealLen = computeCanonicalPathLen(dedup)
            nextBuckets[firstIdx * 26 + lastIdx].add(
                WordRecord(
                    lower = e.lower,
                    display = e.display,
                    dedup = dedup,
                    logFreq = e.logFreq,
                    idealPathLen = idealLen,
                )
            )
            count++
        }
        buckets = nextBuckets
        wordCount = count
    }

    /**
     * Decode a raw finger swipe trajectory into ranked English word candidates.
     *
     * @param rawPoints Swipe coordinates in the same coordinate space as [keyGeometries]
     * @param keyGeometries Live key bounding boxes from `SpatialTouchModel`
     * @param isSplit Whether the keyboard is currently in split foldable posture
     * @param uppercase Whether Shift was active when the swipe began (capitalizes candidates)
     * @param maxCandidates Maximum distinct candidates to return (Top-1 commits; rest feed OpenJev + Honeycomb)
     */
    fun decode(
        rawPoints: List<SwipePoint>,
        keyGeometries: Map<String, KeyGeometry>,
        isSplit: Boolean,
        uppercase: Boolean = false,
        maxCandidates: Int = 12,
    ): List<SwipeCandidate> {
        if (wordCount == 0 || rawPoints.size < 2 || keyGeometries.isEmpty()) return emptyList()

        val mapper = CanonicalKeyMapper.fromGeometries(keyGeometries, isSplit) ?: return emptyList()
        val canonX = FloatArray(rawPoints.size)
        val canonY = FloatArray(rawPoints.size)
        var nPts = 0
        for (pt in rawPoints) {
            val mapped = mapper.toCanonical(pt.x, pt.y)
            val cx = mapped.first
            val cy = mapped.second
            if (nPts == 0 || hypot((cx - canonX[nPts - 1]).toDouble(), (cy - canonY[nPts - 1]).toDouble()) >= 0.04) {
                canonX[nPts] = cx
                canonY[nPts] = cy
                nPts++
            }
        }
        if (nPts < 2) return emptyList()

        val userPathLen = polylineLength(canonX, canonY, nPts)
        if (userPathLen < 0.55f) return emptyList()

        val uLocX = FloatArray(RESAMPLE_N)
        val uLocY = FloatArray(RESAMPLE_N)
        resamplePolyline(canonX, canonY, nPts, userPathLen, uLocX, uLocY)

        val uShapeX = FloatArray(RESAMPLE_N)
        val uShapeY = FloatArray(RESAMPLE_N)
        normalizeShape(uLocX, uLocY, uShapeX, uShapeY)

        // Extract salient sharp user turning corners (interior inflection points)
        val cornerX = FloatArray(MAX_CORNERS)
        val cornerY = FloatArray(MAX_CORNERS)
        val cornerCount = extractSalientCorners(uLocX, uLocY, cornerX, cornerY)

        val startX = uLocX[0]
        val startY = uLocY[0]
        val endX = uLocX[RESAMPLE_N - 1]
        val endY = uLocY[RESAMPLE_N - 1]

        val startKeys = collectNearbyKeys(startX, startY, radius = 1.48f, minCount = 5, maxCount = 7)
        val endKeys = collectNearbyKeys(endX, endY, radius = 1.48f, minCount = 5, maxCount = 7)

        // Reusable scratch arrays for zero-GC scoring inside the tight loop
        val tLocX = FloatArray(RESAMPLE_N)
        val tLocY = FloatArray(RESAMPLE_N)
        val tShapeX = FloatArray(RESAMPLE_N)
        val tShapeY = FloatArray(RESAMPLE_N)
        val vX = FloatArray(22)
        val vY = FloatArray(22)
        val dpPrev = FloatArray(RESAMPLE_N)
        val dpCur = FloatArray(RESAMPLE_N)

        val topHeap = ArrayList<SwipeCandidate>(maxCandidates * 2 + 8)
        var minTopScore = Float.NEGATIVE_INFINITY

        val minIdealLen = (userPathLen * 0.38f)
        val maxIdealLen = (userPathLen * 2.15f + 1.35f)
        val isShortSwipe = userPathLen < 2.1f

        val localBuckets = buckets
        for (si in startKeys) {
            val sdx = startX - CANON_KEY_X[si]
            val sdy = startY - CANON_KEY_Y[si]
            val startDistSq = sdx * sdx + sdy * sdy
            val rowBase = si * 26

            for (ei in endKeys) {
                val edx = endX - CANON_KEY_X[ei]
                val edy = endY - CANON_KEY_Y[ei]
                val endDistSq = edx * edx + edy * edy
                val endpointCost = startDistSq + endDistSq
                val bucket = localBuckets[rowBase + ei]
                if (bucket.isEmpty()) continue

                for (bi in 0 until bucket.size) {
                    val rec = bucket[bi]
                    val idealLen = rec.idealPathLen
                    if (idealLen > 0.01f) {
                        if (idealLen < minIdealLen || idealLen > maxIdealLen) continue
                    } else if (!isShortSwipe) {
                        continue
                    }

                    val dedup = rec.dedup
                    val m = dedup.length
                    for (k in 0 until m) {
                        val ki = dedup[k] - 'a'
                        vX[k] = CANON_KEY_X[ki]
                        vY[k] = CANON_KEY_Y[ki]
                    }

                    resamplePolyline(vX, vY, m, idealLen, tLocX, tLocY)
                    normalizeShape(tLocX, tLocY, tShapeX, tShapeY)

                    // 1. Elastic windowed Location Distance (canonical key units)
                    val locDist = windowedMeanDist(uLocX, uLocY, tLocX, tLocY, window = 2)

                    // 2. Scale- & shift-invariant Shape Distance
                    val shapeDist = if (idealLen >= 0.5f) {
                        windowedMeanDist(uShapeX, uShapeY, tShapeX, tShapeY, window = 2)
                    } else {
                        locDist * 0.5f
                    }

                    // 3. Exact monotonic DP Key-Order Alignment (separates `form` vs `from`, `world` vs `would`)
                    val vertexOrderDist = monotonicVertexAlignmentCost(
                        vX = vX,
                        vY = vY,
                        m = m,
                        uX = uLocX,
                        uY = uLocY,
                        dpPrev = dpPrev,
                        dpCur = dpCur,
                    )

                    // 4. Reverse Corner Coverage: penalize unexplained sharp user turning corners
                    var cornerMiss = 0f
                    if (cornerCount > 0) {
                        for (ci in 0 until cornerCount) {
                            val cx = cornerX[ci]
                            val cy = cornerY[ci]
                            var bestD2 = Float.POSITIVE_INFINITY
                            for (k in 0 until m) {
                                val dx = cx - vX[k]
                                val dy = cy - vY[k]
                                val d2 = dx * dx + dy * dy
                                if (d2 < bestD2) bestD2 = d2
                            }
                            val bestD = sqrt(bestD2)
                            if (bestD > 0.55f) {
                                cornerMiss += (bestD - 0.55f)
                            }
                        }
                        cornerMiss /= cornerCount.toFloat()
                    }

                    // 5. Length consistency + frequency prior
                    val lenRatioPenalty = abs(ln(((idealLen + 0.6f) / (userPathLen + 0.6f)).toDouble())).toFloat()

                    // Short-word (2-3 letter) endpoint precision bonus & length guard
                    val endpointWeight = if (m <= 3) 3.8f else 3.0f
                    val doubleLetterNudge = if (rec.lower.length > m && userPathLen < 1.6f) -0.15f else 0f

                    val geoScore =
                        (-endpointWeight * endpointCost) +
                            (-3.4f * locDist) +
                            (-3.7f * shapeDist) +
                            (-4.1f * vertexOrderDist) +
                            (-2.9f * cornerMiss) +
                            (-1.6f * lenRatioPenalty) +
                            doubleLetterNudge

                    val score = geoScore + (0.30f * rec.logFreq)

                    if (topHeap.size < maxCandidates * 2 || score > minTopScore) {
                        val displayWord = formatCandidateDisplay(rec.display, uppercase)
                        topHeap.add(
                            SwipeCandidate(
                                word = displayWord,
                                lower = rec.lower,
                                score = score,
                                geoScore = geoScore,
                            )
                        )
                        if (topHeap.size > maxCandidates * 3) {
                            topHeap.sortByDescending { it.score }
                            while (topHeap.size > maxCandidates * 2) {
                                topHeap.removeAt(topHeap.lastIndex)
                            }
                            minTopScore = topHeap.last().score
                        }
                    }
                }
            }
        }

        if (topHeap.isEmpty()) return emptyList()
        topHeap.sortByDescending { it.score }

        val deduped = ArrayList<SwipeCandidate>(maxCandidates)
        val seenWords = HashSet<String>(maxCandidates * 2)
        for (c in topHeap) {
            if (seenWords.add(c.word.lowercase())) {
                deduped.add(c)
                if (deduped.size >= maxCandidates) break
            }
        }
        return deduped
    }

    private fun formatCandidateDisplay(display: String, uppercase: Boolean): String {
        if (!uppercase || display.isEmpty()) return display
        val first = display[0]
        return if (first in 'a'..'z') first.uppercaseChar() + display.substring(1) else display
    }

    /**
     * Maps live keyboard pixel coordinates `(x, y)` into the canonical QWERTY `[0..9] x [0..2]`
     * unit plane using actual `KeyGeometry` bounds (handling compact, floating, and split postures).
     */
    internal class CanonicalKeyMapper private constructor(
        private val rowY: FloatArray,
        private val isSplit: Boolean,
        private val rowLeftStart: FloatArray,
        private val rowLeftEnd: FloatArray,
        private val rowRightStart: FloatArray,
        private val rowRightEnd: FloatArray,
        private val rowSpanStart: FloatArray,
        private val rowSpanEnd: FloatArray,
        private val canonRowLeftStart: FloatArray,
        private val canonRowLeftEnd: FloatArray,
        private val canonRowRightStart: FloatArray,
        private val canonRowRightEnd: FloatArray,
        private val avgKeyW: Float,
    ) {
        fun toCanonical(x: Float, y: Float): Pair<Float, Float> {
            // Continuous canonical Y across rows 0, 1, 2
            val cy = when {
                y <= rowY[1] -> {
                    val denom = (rowY[1] - rowY[0]).coerceAtLeast(1f)
                    ((y - rowY[0]) / denom).coerceIn(-0.6f, 1.0f)
                }
                else -> {
                    val denom = (rowY[2] - rowY[1]).coerceAtLeast(1f)
                    (1f + (y - rowY[1]) / denom).coerceIn(1.0f, 2.6f)
                }
            }
            val rIdx = when {
                cy < 0.5f -> 0
                cy < 1.5f -> 1
                else -> 2
            }
            val cx = if (!isSplit) {
                val rawSpan = (rowSpanEnd[rIdx] - rowSpanStart[rIdx]).coerceAtLeast(1f)
                val canonStart = canonRowLeftStart[rIdx]
                val canonEnd = canonRowRightEnd[rIdx]
                canonStart + ((x - rowSpanStart[rIdx]) / rawSpan) * (canonEnd - canonStart)
            } else {
                val lStart = rowLeftStart[rIdx]
                val lEnd = rowLeftEnd[rIdx]
                val rStart = rowRightStart[rIdx]
                val rEnd = rowRightEnd[rIdx]
                when {
                    x <= lEnd + avgKeyW * 0.25f -> {
                        val span = (lEnd - lStart).coerceAtLeast(1f)
                        canonRowLeftStart[rIdx] + ((x - lStart) / span) * (canonRowLeftEnd[rIdx] - canonRowLeftStart[rIdx])
                    }
                    x >= rStart - avgKeyW * 0.25f -> {
                        val span = (rEnd - rStart).coerceAtLeast(1f)
                        canonRowRightStart[rIdx] + ((x - rStart) / span) * (canonRowRightEnd[rIdx] - canonRowRightStart[rIdx])
                    }
                    else -> {
                        // Smoothly bridge the center split gap between left and right halves
                        val gapSpan = (rStart - lEnd).coerceAtLeast(1f)
                        val t = ((x - lEnd) / gapSpan).coerceIn(0f, 1f)
                        canonRowLeftEnd[rIdx] + t * (canonRowRightStart[rIdx] - canonRowLeftEnd[rIdx])
                    }
                }
            }
            return Pair(cx.coerceIn(-0.6f, 9.6f), cy)
        }

        companion object {
            fun fromGeometries(geoms: Map<String, KeyGeometry>, isSplit: Boolean): CanonicalKeyMapper? {
                val q = geoms["q"] ?: return null
                val p = geoms["p"] ?: return null
                val a = geoms["a"] ?: return null
                val l = geoms["l"] ?: return null
                val z = geoms["z"] ?: return null
                val m = geoms["m"] ?: return null

                val t = geoms["t"] ?: q
                val y = geoms["y"] ?: p
                val g = geoms["g"] ?: a
                val h = geoms["h"] ?: l
                val v = geoms["v"] ?: z
                val b = geoms["b"] ?: m

                val rowY = floatArrayOf(
                    (q.centerY + p.centerY) * 0.5f,
                    (a.centerY + l.centerY) * 0.5f,
                    (z.centerY + m.centerY) * 0.5f,
                )
                val avgW = ((q.width + p.width + a.width + l.width) * 0.25f).coerceAtLeast(12f)
                return CanonicalKeyMapper(
                    rowY = rowY,
                    isSplit = isSplit && (y.centerX - t.centerX > avgW * 1.45f),
                    rowLeftStart = floatArrayOf(q.centerX, a.centerX, z.centerX),
                    rowLeftEnd = floatArrayOf(t.centerX, g.centerX, v.centerX),
                    rowRightStart = floatArrayOf(y.centerX, h.centerX, b.centerX),
                    rowRightEnd = floatArrayOf(p.centerX, l.centerX, m.centerX),
                    rowSpanStart = floatArrayOf(q.centerX, a.centerX, z.centerX),
                    rowSpanEnd = floatArrayOf(p.centerX, l.centerX, m.centerX),
                    canonRowLeftStart = floatArrayOf(CANON_KEY_X['q' - 'a'], CANON_KEY_X['a' - 'a'], CANON_KEY_X['z' - 'a']),
                    canonRowLeftEnd = floatArrayOf(CANON_KEY_X['t' - 'a'], CANON_KEY_X['g' - 'a'], CANON_KEY_X['v' - 'a']),
                    canonRowRightStart = floatArrayOf(CANON_KEY_X['y' - 'a'], CANON_KEY_X['h' - 'a'], CANON_KEY_X['b' - 'a']),
                    canonRowRightEnd = floatArrayOf(CANON_KEY_X['p' - 'a'], CANON_KEY_X['l' - 'a'], CANON_KEY_X['m' - 'a']),
                    avgKeyW = avgW,
                )
            }
        }
    }

    companion object {
        const val DEFAULT_MAX_WORDS = 28_000
        private const val RESAMPLE_N = 24
        private const val MAX_CORNERS = 6

        // Canonical QWERTY coordinates in key-width units (matching VoidInput's centered 10 / 9 / 7 layout)
        internal val CANON_KEY_X = FloatArray(26)
        internal val CANON_KEY_Y = FloatArray(26)

        init {
            val row0 = "qwertyuiop"
            val row1 = "asdfghjkl"
            val row2 = "zxcvbnm"
            for (i in row0.indices) {
                val idx = row0[i] - 'a'
                CANON_KEY_X[idx] = i.toFloat()
                CANON_KEY_Y[idx] = 0f
            }
            for (i in row1.indices) {
                val idx = row1[i] - 'a'
                CANON_KEY_X[idx] = 0.5f + i.toFloat()
                CANON_KEY_Y[idx] = 1f
            }
            for (i in row2.indices) {
                val idx = row2[i] - 'a'
                CANON_KEY_X[idx] = 1.5f + i.toFloat()
                CANON_KEY_Y[idx] = 2f
            }
        }

        private fun isPureLowerAscii(s: String): Boolean {
            for (i in 0 until s.length) {
                if (s[i] !in 'a'..'z') return false
            }
            return s.isNotEmpty()
        }

        internal fun deduplicateConsecutive(s: String): String {
            if (s.length <= 1) return s
            val sb = StringBuilder(s.length)
            var prev = '\u0000'
            for (i in 0 until s.length) {
                val ch = s[i]
                if (ch != prev) {
                    sb.append(ch)
                    prev = ch
                }
            }
            return sb.toString()
        }

        internal fun computeCanonicalPathLen(dedup: String): Float {
            if (dedup.length <= 1) return 0f
            var total = 0f
            var prev = dedup[0] - 'a'
            for (i in 1 until dedup.length) {
                val cur = dedup[i] - 'a'
                val dx = CANON_KEY_X[cur] - CANON_KEY_X[prev]
                val dy = CANON_KEY_Y[cur] - CANON_KEY_Y[prev]
                total += sqrt(dx * dx + dy * dy)
                prev = cur
            }
            return total
        }

        private fun polylineLength(xs: FloatArray, ys: FloatArray, n: Int): Float {
            var total = 0f
            for (i in 1 until n) {
                val dx = xs[i] - xs[i - 1]
                val dy = ys[i] - ys[i - 1]
                total += sqrt(dx * dx + dy * dy)
            }
            return total
        }

        private fun resamplePolyline(
            srcX: FloatArray,
            srcY: FloatArray,
            n: Int,
            totalLen: Float,
            dstX: FloatArray,
            dstY: FloatArray,
        ) {
            if (n <= 1 || totalLen <= 1e-5f) {
                val x0 = srcX[0]
                val y0 = srcY[0]
                for (i in 0 until RESAMPLE_N) {
                    dstX[i] = x0
                    dstY[i] = y0
                }
                return
            }
            dstX[0] = srcX[0]
            dstY[0] = srcY[0]
            dstX[RESAMPLE_N - 1] = srcX[n - 1]
            dstY[RESAMPLE_N - 1] = srcY[n - 1]

            val step = totalLen / (RESAMPLE_N - 1).toFloat()
            var segIdx = 0
            var segStartDist = 0f
            var segLen = sqrt(
                (srcX[1] - srcX[0]) * (srcX[1] - srcX[0]) +
                    (srcY[1] - srcY[0]) * (srcY[1] - srcY[0])
            )

            for (i in 1 until RESAMPLE_N - 1) {
                val targetDist = i * step
                while (segIdx < n - 2 && segStartDist + segLen < targetDist) {
                    segStartDist += segLen
                    segIdx++
                    val dx = srcX[segIdx + 1] - srcX[segIdx]
                    val dy = srcY[segIdx + 1] - srcY[segIdx]
                    segLen = sqrt(dx * dx + dy * dy)
                }
                val t = if (segLen > 1e-6f) ((targetDist - segStartDist) / segLen).coerceIn(0f, 1f) else 0f
                dstX[i] = srcX[segIdx] + t * (srcX[segIdx + 1] - srcX[segIdx])
                dstY[i] = srcY[segIdx] + t * (srcY[segIdx + 1] - srcY[segIdx])
            }
        }

        private fun normalizeShape(
            srcX: FloatArray,
            srcY: FloatArray,
            dstX: FloatArray,
            dstY: FloatArray,
        ) {
            var sumX = 0f
            var sumY = 0f
            var minX = Float.POSITIVE_INFINITY
            var maxX = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            var maxY = Float.NEGATIVE_INFINITY
            for (i in 0 until RESAMPLE_N) {
                val x = srcX[i]
                val y = srcY[i]
                sumX += x
                sumY += y
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }
            val meanX = sumX / RESAMPLE_N.toFloat()
            val meanY = sumY / RESAMPLE_N.toFloat()
            val scale = max(max(maxX - minX, maxY - minY), 1.0f)
            val invScale = 1f / scale
            for (i in 0 until RESAMPLE_N) {
                dstX[i] = (srcX[i] - meanX) * invScale
                dstY[i] = (srcY[i] - meanY) * invScale
            }
        }

        private fun windowedMeanDist(
            ax: FloatArray,
            ay: FloatArray,
            bx: FloatArray,
            by: FloatArray,
            window: Int,
        ): Float {
            var sum = 0f
            for (i in 0 until RESAMPLE_N) {
                val x = ax[i]
                val y = ay[i]
                val jMin = max(0, i - window)
                val jMax = min(RESAMPLE_N - 1, i + window)
                var bestD2 = Float.POSITIVE_INFINITY
                for (j in jMin..jMax) {
                    val dx = x - bx[j]
                    val dy = y - by[j]
                    val d2 = dx * dx + dy * dy
                    if (d2 < bestD2) bestD2 = d2
                }
                sum += sqrt(bestD2)
            }
            return sum / RESAMPLE_N.toFloat()
        }

        /**
         * Exact monotonic DP: aligns each distinct letter `k = 0..m-1` to a non-decreasing sample
         * index `t_k` in `[0, RESAMPLE_N-1]` minimizing mean distance `sum_k dist(v_k, U[t_k]) / m`.
         */
        private fun monotonicVertexAlignmentCost(
            vX: FloatArray,
            vY: FloatArray,
            m: Int,
            uX: FloatArray,
            uY: FloatArray,
            dpPrev: FloatArray,
            dpCur: FloatArray,
        ): Float {
            if (m <= 0) return 0f
            var curPrev = dpPrev
            var curNext = dpCur

            // Base row k = 0: letter 0 anchored near the start (t in 0..3)
            val vx0 = vX[0]
            val vy0 = vY[0]
            for (t in 0 until RESAMPLE_N) {
                val dx = vx0 - uX[t]
                val dy = vy0 - uY[t]
                curPrev[t] = if (t <= 3) sqrt(dx * dx + dy * dy) else 100f
            }

            for (k in 1 until m) {
                val vxk = vX[k]
                val vyk = vY[k]
                var runningMin = Float.POSITIVE_INFINITY
                for (t in 0 until RESAMPLE_N) {
                    if (curPrev[t] < runningMin) {
                        runningMin = curPrev[t]
                    }
                    val dx = vxk - uX[t]
                    val dy = vyk - uY[t]
                    curNext[t] = runningMin + sqrt(dx * dx + dy * dy)
                }
                val tmp = curPrev
                curPrev = curNext
                curNext = tmp
            }

            // Final letter must land near the end of the swipe (t in RESAMPLE_N-4..RESAMPLE_N-1)
            var bestEnd = Float.POSITIVE_INFINITY
            for (t in max(0, RESAMPLE_N - 4) until RESAMPLE_N) {
                if (curPrev[t] < bestEnd) bestEnd = curPrev[t]
            }
            return bestEnd / m.toFloat()
        }

        /**
         * Detect up to [MAX_CORNERS] interior sharp turning corners (`turning angle >= 42°`)
         * along the resampled user path.
         */
        private fun extractSalientCorners(
            uX: FloatArray,
            uY: FloatArray,
            outX: FloatArray,
            outY: FloatArray,
        ): Int {
            var count = 0
            var lastCornerIdx = -3
            for (i in 2 until RESAMPLE_N - 2) {
                if (i - lastCornerIdx < 3) continue
                val v1x = uX[i] - uX[i - 2]
                val v1y = uY[i] - uY[i - 2]
                val v2x = uX[i + 2] - uX[i]
                val v2y = uY[i + 2] - uY[i]
                val n1 = sqrt(v1x * v1x + v1y * v1y)
                val n2 = sqrt(v2x * v2x + v2y * v2y)
                if (n1 < 0.22f || n2 < 0.22f) continue
                val cosTheta = ((v1x * v2x + v1y * v2y) / (n1 * n2)).coerceIn(-1f, 1f)
                val angleDeg = (acos(cosTheta.toDouble()) * 180.0 / PI).toFloat()
                if (angleDeg >= 42f) {
                    outX[count] = uX[i]
                    outY[count] = uY[i]
                    count++
                    lastCornerIdx = i
                    if (count >= MAX_CORNERS) break
                }
            }
            return count
        }

        private fun collectNearbyKeys(
            x: Float,
            y: Float,
            radius: Float,
            minCount: Int,
            maxCount: Int,
        ): IntArray {
            val r2 = radius * radius
            val indices = IntArray(26) { it }
            val dists = FloatArray(26) { i ->
                val dx = x - CANON_KEY_X[i]
                val dy = y - CANON_KEY_Y[i]
                dx * dx + dy * dy
            }
            // Partial selection sort for top maxCount closest keys (tiny 26-element array -> ~100ns)
            for (i in 0 until maxCount) {
                var best = i
                for (j in i + 1 until 26) {
                    if (dists[indices[j]] < dists[indices[best]]) best = j
                }
                val tmp = indices[i]
                indices[i] = indices[best]
                indices[best] = tmp
            }
            var take = 0
            for (i in 0 until maxCount) {
                if (take < minCount || dists[indices[i]] <= r2) {
                    take++
                } else {
                    break
                }
            }
            return indices.copyOf(take)
        }

        /**
         * Select the narrow subset of swipe candidates that are genuinely geometrically close to
         * Top-1 and therefore eligible for asynchronous Layer 2 OpenJev contextual disambiguation.
         *
         * All decoded candidates remain available in Honeycomb for manual tap-to-fix, while
         * geometrically distant candidates are excluded from OpenJev so the LLM cannot rewrite
         * a clear user swipe path.
         */
        fun selectRescoreCandidates(
            candidates: List<SwipeCandidate>,
            maxRescoreCandidates: Int = 4,
            maxTotalScoreGap: Float = 1.35f,
            maxGeoScoreGap: Float = 1.60f,
        ): List<SwipeCandidate> {
            if (candidates.isEmpty()) return emptyList()
            val top = candidates[0]
            if (candidates.size == 1 || maxRescoreCandidates <= 1) return listOf(top)
            val selected = ArrayList<SwipeCandidate>(min(candidates.size, maxRescoreCandidates))
            selected.add(top)
            for (i in 1 until candidates.size) {
                val cand = candidates[i]
                val totalGap = top.score - cand.score
                val geoGap = top.geoScore - cand.geoScore
                val closeByBoth = totalGap <= maxTotalScoreGap && geoGap <= maxGeoScoreGap
                val closeByGeo = geoGap <= 0.25f && totalGap <= (maxTotalScoreGap + 0.65f)
                if (closeByBoth || closeByGeo) {
                    selected.add(cand)
                    if (selected.size >= maxRescoreCandidates) break
                }
            }
            return selected
        }
    }
}

/**
 * Pure-Kotlin smart spacing & punctuation/backspace space-swallow helper for English swipe typing.
 */
internal object SwipeSpacingHelper {
    private val ATTACH_PUNCT = setOf(
        ".", ",", "!", "?", ";", ":", ")", "]", "}",
        "。", "，", "！", "？", "；", "：", "、", "）", "】", "」", "』", "》",
    )

    /**
     * Decide whether to automatically prepend a single ASCII space before committing a swiped
     * English word given [textBefore] immediately left of the caret.
     */
    fun shouldPrependSpace(textBefore: String, autoSpaceCjkLatin: Boolean): Boolean {
        val clean = EnglishAutoCap.stripZeroWidth(textBefore)
        if (clean.isEmpty()) return false
        val last = clean.last()
        if (last.isWhitespace() || last == '\u00A0') return false
        if (last in 'a'..'z' || last in 'A'..'Z' || last in '0'..'9') return true
        if (last == ',' || last == '.' || last == ';' || last == ':' ||
            last == '!' || last == '?' || last == ')' || last == ']' || last == '}' ||
            last == '"' || last == '”' || last == '’'
        ) {
            return true
        }
        if (autoSpaceCjkLatin && last in '\u4e00'..'\u9fff') {
            return true
        }
        return false
    }

    /**
     * Decide whether typing [punct] should swallow a trailing single space left right before the caret.
     */
    fun shouldSwallowTrailingSpaceBeforePunct(punct: String, textBefore: String): Boolean {
        if (punct !in ATTACH_PUNCT) return false
        return textBefore.endsWith(" ") && textBefore.length >= 2 && !textBefore[textBefore.length - 2].isWhitespace()
    }
}

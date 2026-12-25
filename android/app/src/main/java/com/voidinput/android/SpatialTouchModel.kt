package com.voidinput.android

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

data class TouchKeyProb(
    val key: String,
    val logProb: Double,
)

data class KeyGeometry(
    val key: String,
    val centerX: Float,
    val centerY: Float,
    val width: Float,
    val height: Float,
)

/**
 * Per-key 2D Gaussian statistics in normalized key-dimension coordinates:
 *  - `(dx, dy)`: learned mean center offset relative to visual key center
 *  - `(varX, varY, covXY)`: learned 2x2 covariance matrix (captures both thumb spread & arc tilt)
 *  - `count`: number of online calibration observations for Bayesian NIW shrinkage
 */
data class KeyGaussianStats(
    val dx: Float = 0f,
    val dy: Float = 0f,
    val varX: Float = DEFAULT_VAR_X,
    val varY: Float = DEFAULT_VAR_Y,
    val covXY: Float = 0f,
    val count: Int = 0,
) {
    companion object {
        const val DEFAULT_VAR_X = 0.44f * 0.44f // 0.1936
        const val DEFAULT_VAR_Y = 0.48f * 0.48f // 0.2304
    }
}

/**
 * Per-Posture Full 2×2 Mahalanobis Gaussian Spatial Touch Model with dual-mode
 * (Folded Compact / Unfolded Split) online Bayesian Normal-Inverse-Wishart (NIW) personalization.
 *
 * Instead of hard-quantizing a touch `(x, y)` to a single nearest key, computes a ranked Top-4
 * probability distribution over nearby keys using each key's full 2×2 inverse covariance ellipse
 * (including ergonomic left/right thumb-arc diagonal tilt and bigram undershoot), so
 * `SpatialTouchDecoder` can jointly optimize:
 *   `log P_LM(W | Context) + lambda * sum log P_spatial(x_t, y_t | k_t)`.
 */
class SpatialTouchModel {
    private val keyGeometries = HashMap<String, KeyGeometry>(32)
    /**
     * Separate geometry registry for bottom-row boundary keys (`" "` Spacebar(s) & `"."` Period)
     * so `findNearestKey`, `findKeyAtPoint`, `getKeyGeometriesSnapshot` (SwipeDecoder), and
     * personal letter calibration remain strictly alpha-only with zero side effects.
     */
    private val boundaryGeometries = HashMap<String, KeyGeometry>(4)
    private val compactStats = HashMap<String, KeyGaussianStats>(32)
    private val splitStats = HashMap<String, KeyGaussianStats>(32)

    fun updateKeyGeometry(geometry: KeyGeometry) {
        keyGeometries[geometry.key.lowercase()] = geometry
    }

    fun removeKeyGeometry(key: String) {
        keyGeometries.remove(key.lowercase())
    }

    fun updateBoundaryGeometry(id: String, geometry: KeyGeometry) {
        boundaryGeometries[id] = geometry
    }

    fun removeBoundaryGeometry(id: String) {
        boundaryGeometries.remove(id)
    }

    fun clearBoundaryGeometries() {
        boundaryGeometries.clear()
    }

    fun clearGeometries() {
        keyGeometries.clear()
        boundaryGeometries.clear()
    }

    /** Thread-safe snapshot of current key rectangles for swipe path decoding. */
    fun getKeyGeometriesSnapshot(): Map<String, KeyGeometry> = HashMap(keyGeometries)

    /** Mean width (px) of registered alphabetic keys, used to scale swipe activation thresholds. */
    fun getAverageKeyWidth(): Float {
        var sum = 0f
        var count = 0
        for ((k, g) in keyGeometries) {
            if (k.length == 1 && k[0] in 'a'..'z' && g.width > 1f) {
                sum += g.width
                count++
            }
        }
        return if (count > 0) sum / count else 96f
    }

    fun loadPersonalOffsets(compactJson: String?, splitJson: String?) {
        parseStatsInto(compactJson, compactStats)
        parseStatsInto(splitJson, splitStats)
    }

    fun exportPersonalOffsets(isSplit: Boolean): String {
        val map = if (isSplit) splitStats else compactStats
        val obj = JSONObject()
        for ((k, v) in map) {
            obj.put(
                k,
                JSONArray()
                    .put(v.dx.toDouble())
                    .put(v.dy.toDouble())
                    .put(v.varX.toDouble())
                    .put(v.varY.toDouble())
                    .put(v.covXY.toDouble())
                    .put(v.count)
            )
        }
        return obj.toString()
    }

    fun getKeyStats(isSplit: Boolean, key: String): KeyGaussianStats? {
        val map = if (isSplit) splitStats else compactStats
        return map[key.lowercase()]
    }

    @Volatile
    private var lastTypedKey: String? = null
    @Volatile
    private var lastTypedAtMs: Long = 0L

    fun recordKeyTap(key: String, nowMs: Long = System.currentTimeMillis()) {
        lastTypedKey = key.lowercase()
        lastTypedAtMs = nowMs
    }

    fun resetTapContext() {
        lastTypedKey = null
        lastTypedAtMs = 0L
    }

    /**
     * Classify a touch coordinate `(x, y)` inside the alpha keypad surface into a ranked
     * Top-4 key distribution (sorted descending by normalized log-probability).
     *
     * Incorporates:
     * 1. Per-posture (compact vs split) full 2×2 Mahalanobis Gaussian ellipse with Bayesian
     *    Normal-Inverse-Wishart shrinkage blending ergonomic thumb-arc prior with personal stats.
     * 2. Bigram-conditioned thumb-travel undershoot (rapid same-hand transitions slightly
     *    undershoot toward `prevKey`).
     * 3. Ergonomic per-row vertical thumb prior & wider reach variance on inner-split keys.
     */
    fun classifyTouch(
        x: Float,
        y: Float,
        isSplit: Boolean,
        uppercase: Boolean = false,
        maxCandidates: Int = 4,
        prevKey: String? = null,
        nowMs: Long = System.currentTimeMillis(),
        includeBoundaryKeys: Boolean = false,
    ): List<TouchKeyProb> {
        if (keyGeometries.isEmpty()) return emptyList()
        val statsMap = if (isSplit) splitStats else compactStats

        // Resolve recent previous key for bigram-conditioned thumb-travel undershoot (<= 650ms)
        val effectivePrevKey = prevKey?.lowercase()
            ?: if (lastTypedKey != null && (nowMs - lastTypedAtMs) in 0L..650L) lastTypedKey else null
        val prevGeom = effectivePrevKey?.let { keyGeometries[it] }

        val scored = scoreAlphaKeysRaw(
            x = x,
            y = y,
            isSplit = isSplit,
            uppercase = uppercase,
            statsMap = statsMap,
            effectivePrevKey = effectivePrevKey,
            prevGeom = prevGeom,
        )

        if (scored.isEmpty()) {
            // Fallback to absolute nearest key even on far edge touches
            val nearest = keyGeometries.values.minByOrNull { geom ->
                val dx = x - geom.centerX
                val dy = y - geom.centerY
                dx * dx + dy * dy
            } ?: return emptyList()
            val outKey = if (uppercase) nearest.key.uppercase() else nearest.key
            return listOf(TouchKeyProb(outKey, 0.0))
        }

        scored.sortByDescending { it.logProb }
        val topAlpha = scored.take(maxCandidates)
        val combined = ArrayList<TouchKeyProb>(topAlpha.size + 2)
        combined.addAll(topAlpha)

        if (includeBoundaryKeys && boundaryGeometries.isNotEmpty()) {
            val topAlphaLp = topAlpha[0].logProb
            val boundaryScored = scoreBoundaryKeysRaw(x, y)
            for (b in boundaryScored) {
                if (b.logProb - topAlphaLp >= BOUNDARY_FROM_ALPHA_MIN_REL_LP) {
                    // Preserve alpha Top-1 at index 0 so alpha-pad key press primaryKey stays alphabetic
                    // while passing true spatial boundary likelihood to Layer 1 Bayesian decoder.
                    combined.add(b)
                }
            }
        }

        return normalizeLogProbsPreservingPrimary(combined)
    }

    /**
     * Classify a quick tap landing on a bottom-row boundary key (`" "` Spacebar or `"."` Period)
     * in alpha-pad coordinates `(x, y)`.
     *
     * Index 0 is ALWAYS the tapped [boundaryKey]. Any nearby bottom-row alpha keys (`c,v,b,n,m`, etc.)
     * within [ALPHA_FROM_BOUNDARY_MIN_REL_LP] are appended sorted descending by likelihood so Layer 1
     * can jointly decide whether the user meant Space/Period or grazed off an adjacent letter.
     */
    fun classifyBoundaryTap(
        x: Float,
        y: Float,
        boundaryKey: String,
        isSplit: Boolean,
        uppercase: Boolean = false,
        maxAlphaNeighbors: Int = 3,
        prevKey: String? = null,
        nowMs: Long = System.currentTimeMillis(),
    ): List<TouchKeyProb> {
        if (keyGeometries.isEmpty() || boundaryGeometries.isEmpty()) {
            return listOf(TouchKeyProb(boundaryKey, 0.0))
        }
        val boundaryRaw = scoreSingleBoundaryKeyRaw(x, y, boundaryKey)
            ?: return listOf(TouchKeyProb(boundaryKey, 0.0))

        val statsMap = if (isSplit) splitStats else compactStats
        val effectivePrevKey = prevKey?.lowercase()
            ?: if (lastTypedKey != null && (nowMs - lastTypedAtMs) in 0L..650L) lastTypedKey else null
        val prevGeom = effectivePrevKey?.let { keyGeometries[it] }

        val alphaScored = scoreAlphaKeysRaw(
            x = x,
            y = y,
            isSplit = isSplit,
            uppercase = uppercase,
            statsMap = statsMap,
            effectivePrevKey = effectivePrevKey,
            prevGeom = prevGeom,
        )
        alphaScored.sortByDescending { it.logProb }

        val neighbors = alphaScored
            .filter { it.key.length == 1 && it.key[0].lowercaseChar() in 'a'..'z' }
            .filter { it.logProb - boundaryRaw >= ALPHA_FROM_BOUNDARY_MIN_REL_LP }
            .take(maxAlphaNeighbors)

        if (neighbors.isEmpty()) {
            return listOf(TouchKeyProb(boundaryKey, 0.0))
        }

        val combined = ArrayList<TouchKeyProb>(1 + neighbors.size)
        combined.add(TouchKeyProb(boundaryKey, boundaryRaw))
        combined.addAll(neighbors)
        return normalizeLogProbsPreservingPrimary(combined)
    }

    private fun scoreAlphaKeysRaw(
        x: Float,
        y: Float,
        isSplit: Boolean,
        uppercase: Boolean,
        statsMap: Map<String, KeyGaussianStats>,
        effectivePrevKey: String?,
        prevGeom: KeyGeometry?,
    ): ArrayList<TouchKeyProb> {
        val scored = ArrayList<TouchKeyProb>(keyGeometries.size)
        for ((keyLower, geom) in keyGeometries) {
            if (geom.width <= 1f || geom.height <= 1f) continue
            val isInnerReach = isSplit && keyLower.length == 1 && keyLower[0] in SPLIT_INNER_KEYS
            val priorVarX = if (isInnerReach) INNER_PRIOR_VAR_X else KeyGaussianStats.DEFAULT_VAR_X
            val priorVarY = KeyGaussianStats.DEFAULT_VAR_Y
            val priorCovXY = priorThumbArcCovariance(keyLower)

            val personal = statsMap[keyLower]
            var muX = geom.centerX + (personal?.dx ?: 0f) * geom.width
            var muY = geom.centerY + (personal?.dy ?: 0f) * geom.height

            // Subtle ergonomic row prior (top row tends to land slightly low; bottom row slightly high)
            if (keyLower.length == 1) {
                val ch = keyLower[0]
                if (ch in TOP_ROW_KEYS) muY += geom.height * 0.035f
                else if (ch in BOTTOM_ROW_KEYS) muY -= geom.height * 0.035f
            }

            // Bigram-conditioned thumb-travel undershoot for rapid same-hand transitions
            if (prevGeom != null && prevGeom.key != geom.key) {
                val sameHand = !isSplit || isSameHand(effectivePrevKey, keyLower)
                if (sameHand) {
                    val ddx = prevGeom.centerX - geom.centerX
                    val ddy = prevGeom.centerY - geom.centerY
                    val distKeys = kotlin.math.hypot(
                        (ddx / geom.width).toDouble(),
                        (ddy / geom.height).toDouble()
                    ).toFloat()
                    if (distKeys in 0.6f..4.8f) {
                        val undershootX = (ddx / geom.width).coerceIn(-1.2f, 1.2f) * 0.075f * geom.width
                        val undershootY = (ddy / geom.height).coerceIn(-1.0f, 1.0f) * 0.055f * geom.height
                        muX += undershootX
                        muY += undershootY
                    }
                }
            }

            // Bayesian NIW posterior covariance blending ergonomic thumb-arc prior with personal observations
            val effVarX: Float
            val effVarY: Float
            val effCovXY: Float
            if (personal != null && personal.count > 0) {
                val obsW = personal.count.coerceAtMost(MAX_EFFECTIVE_OBS).toFloat()
                val totalW = PRIOR_WEIGHT + obsW
                effVarX = ((PRIOR_WEIGHT * priorVarX + obsW * personal.varX) / totalW)
                    .coerceIn(MIN_VAR, MAX_VAR)
                effVarY = ((PRIOR_WEIGHT * priorVarY + obsW * personal.varY) / totalW)
                    .coerceIn(MIN_VAR, MAX_VAR)
                val maxCov = MAX_CORRELATION * sqrt(effVarX * effVarY)
                effCovXY = ((PRIOR_WEIGHT * priorCovXY + obsW * personal.covXY) / totalW)
                    .coerceIn(-maxCov, maxCov)
            } else {
                effVarX = priorVarX
                effVarY = priorVarY
                effCovXY = priorCovXY
            }

            val det = (effVarX * effVarY - effCovXY * effCovXY).coerceAtLeast(MIN_DET)
            val u = (x - muX) / geom.width
            val v = (y - muY) / geom.height
            val mahalSq = (effVarY * u * u - 2f * effCovXY * u * v + effVarX * v * v) / det

            // Skip keys too far away (> ~3.4 Mahalanobis sigma)
            if (mahalSq > 11.5f) continue
            val logLikelihood = -0.5 * mahalSq.toDouble() - 0.5 * ln(det.toDouble())
            val outKey = if (uppercase) keyLower.uppercase() else keyLower
            scored.add(TouchKeyProb(outKey, logLikelihood))
        }
        return scored
    }

    /**
     * Evaluate 2D spatial log-likelihoods for registered boundary keys (`" "` Spacebar capsule
     * Gaussian + `"."` Period Gaussian). For wide Spacebars (and split left/right Spacebars),
     * horizontal distance is measured to the bar's interior horizontal segment normalized by
     * `avgKeyWidth` so tapping anywhere above Spacebar under `c/v/b/n/m` gets uniform horizontal
     * density without distorting the determinant.
     */
    private fun scoreBoundaryKeysRaw(x: Float, y: Float): List<TouchKeyProb> {
        val bestByKey = HashMap<String, Double>(2)
        val avgKeyW = getAverageKeyWidth().coerceAtLeast(24f)
        for (geom in boundaryGeometries.values) {
            val lp = scoreBoundaryGeomRaw(x, y, geom, avgKeyW) ?: continue
            val prev = bestByKey[geom.key]
            if (prev == null || lp > prev) {
                bestByKey[geom.key] = lp
            }
        }
        return bestByKey.entries
            .map { (k, lp) -> TouchKeyProb(k, lp) }
            .sortedByDescending { it.logProb }
    }

    private fun scoreSingleBoundaryKeyRaw(x: Float, y: Float, boundaryKey: String): Double? {
        val avgKeyW = getAverageKeyWidth().coerceAtLeast(24f)
        var best: Double? = null
        for (geom in boundaryGeometries.values) {
            if (geom.key != boundaryKey) continue
            val lp = scoreBoundaryGeomRaw(x, y, geom, avgKeyW) ?: continue
            if (best == null || lp > best) {
                best = lp
            }
        }
        return best
    }

    private fun scoreBoundaryGeomRaw(
        x: Float,
        y: Float,
        geom: KeyGeometry,
        avgKeyW: Float,
    ): Double? {
        if (geom.width <= 1f || geom.height <= 1f) return null
        val varX = KeyGaussianStats.DEFAULT_VAR_X
        val varY = KeyGaussianStats.DEFAULT_VAR_Y
        val det = (varX * varY).coerceAtLeast(MIN_DET)
        val u: Float
        val v: Float
        if (geom.key == " ") {
            // Horizontal capsule Gaussian across the Spacebar's interior span
            val halfW = geom.width * 0.5f
            val inset = minOf(halfW * 0.35f, avgKeyW * 0.30f)
            val minX = geom.centerX - halfW + inset
            val maxX = geom.centerX + halfW - inset
            val clampedX = if (maxX > minX) x.coerceIn(minX, maxX) else geom.centerX
            u = (x - clampedX) / avgKeyW
            // Slight upward thumb prior on Spacebar (users naturally tap upper-center of Spacebar)
            v = (y - (geom.centerY - geom.height * 0.04f)) / geom.height
        } else {
            u = (x - geom.centerX) / geom.width
            v = (y - geom.centerY) / geom.height
        }
        val mahalSq = (u * u) / varX + (v * v) / varY
        if (mahalSq > 11.5f) return null
        return -0.5 * mahalSq.toDouble() - 0.5 * ln(det.toDouble())
    }

    private fun normalizeLogProbsPreservingPrimary(items: List<TouchKeyProb>): List<TouchKeyProb> {
        if (items.isEmpty()) return emptyList()
        var maxLp = items[0].logProb
        for (i in 1 until items.size) {
            if (items[i].logProb > maxLp) maxLp = items[i].logProb
        }
        var sumExp = 0.0
        for (item in items) {
            sumExp += exp(item.logProb - maxLp)
        }
        val logNorm = maxLp + ln(sumExp.coerceAtLeast(1e-9))
        return items.map { item ->
            TouchKeyProb(
                key = item.key,
                logProb = (item.logProb - logNorm).coerceAtMost(0.0),
            )
        }
    }

    /** Find the visually nearest key at `(x, y)` for instant key-press visual highlight. */
    fun findNearestKey(x: Float, y: Float, isSplit: Boolean): String? {
        return classifyTouch(x, y, isSplit = isSplit, uppercase = false, maxCandidates = 1)
            .firstOrNull()?.key
    }

    /**
     * Hit-test `(x, y)` strictly against registered key bounding boxes (expanded by [marginPx]
     * to bridge tiny inter-key gaps). Returns `null` when the pointer lies outside the letter pad
     * (e.g. back on Shift, Spacebar, or off-keyboard), making Shift hold-and-glide cancel cleanly.
     */
    fun findKeyAtPoint(x: Float, y: Float, marginPx: Float = 6f): String? {
        var bestKey: String? = null
        var bestDistSq = Float.MAX_VALUE
        for ((key, geom) in keyGeometries) {
            val halfW = geom.width * 0.5f + marginPx
            val halfH = geom.height * 0.5f + marginPx
            val dx = x - geom.centerX
            val dy = y - geom.centerY
            if (kotlin.math.abs(dx) <= halfW && kotlin.math.abs(dy) <= halfH) {
                val distSq = dx * dx + dy * dy
                if (distSq < bestDistSq) {
                    bestDistSq = distSq
                    bestKey = key
                }
            }
        }
        return bestKey
    }

    /**
     * Online Bayesian Gaussian calibration: updates `intendedKey`'s mean offset `(dx, dy)` AND
     * full 2×2 covariance `(varX, varY, covXY)` separately for folded compact vs unfolded split posture.
     */
    fun recordCalibration(isSplit: Boolean, x: Float, y: Float, intendedKey: String): Boolean {
        val keyLower = intendedKey.lowercase()
        val geom = keyGeometries[keyLower] ?: return false
        if (geom.width <= 1f || geom.height <= 1f) return false

        val relDx = ((x - geom.centerX) / geom.width).coerceIn(-0.45f, 0.45f)
        val relDy = ((y - geom.centerY) / geom.height).coerceIn(-0.45f, 0.45f)
        // Only adapt when touch is plausibly near this key (avoid calibrating on gross slips)
        if (relDx * relDx + relDy * relDy > 0.36f) return false

        val map = if (isSplit) splitStats else compactStats
        val isInnerReach = isSplit && keyLower.length == 1 && keyLower[0] in SPLIT_INNER_KEYS
        val priorVarX = if (isInnerReach) INNER_PRIOR_VAR_X else KeyGaussianStats.DEFAULT_VAR_X
        val priorCovXY = priorThumbArcCovariance(keyLower)
        val prev = map[keyLower] ?: KeyGaussianStats(
            varX = priorVarX,
            varY = KeyGaussianStats.DEFAULT_VAR_Y,
            covXY = priorCovXY,
            count = 0,
        )

        val alphaMean = 0.03f
        val alphaCov = 0.045f
        val nextDx = (prev.dx * (1f - alphaMean) + relDx * alphaMean).coerceIn(-0.25f, 0.25f)
        val nextDy = (prev.dy * (1f - alphaMean) + relDy * alphaMean).coerceIn(-0.25f, 0.25f)

        val ex = relDx - prev.dx
        val ey = relDy - prev.dy
        val nextVarX = (prev.varX * (1f - alphaCov) + ex * ex * alphaCov).coerceIn(MIN_VAR, MAX_VAR)
        val nextVarY = (prev.varY * (1f - alphaCov) + ey * ey * alphaCov).coerceIn(MIN_VAR, MAX_VAR)
        val maxCov = MAX_CORRELATION * sqrt(nextVarX * nextVarY)
        val nextCovXY = (prev.covXY * (1f - alphaCov) + ex * ey * alphaCov).coerceIn(-maxCov, maxCov)

        map[keyLower] = KeyGaussianStats(
            dx = nextDx,
            dy = nextDy,
            varX = nextVarX,
            varY = nextVarY,
            covXY = nextCovXY,
            count = (prev.count + 1).coerceAtMost(10000),
        )
        return true
    }

    private fun parseStatsInto(json: String?, target: MutableMap<String, KeyGaussianStats>) {
        if (json.isNullOrBlank()) return
        try {
            val obj = JSONObject(json)
            val keys = obj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val arr = obj.optJSONArray(k) ?: continue
                if (arr.length() >= 6) {
                    val varX = arr.optDouble(2, KeyGaussianStats.DEFAULT_VAR_X.toDouble())
                        .toFloat().coerceIn(MIN_VAR, MAX_VAR)
                    val varY = arr.optDouble(3, KeyGaussianStats.DEFAULT_VAR_Y.toDouble())
                        .toFloat().coerceIn(MIN_VAR, MAX_VAR)
                    val maxCov = MAX_CORRELATION * sqrt(varX * varY)
                    val covXY = arr.optDouble(4, 0.0).toFloat().coerceIn(-maxCov, maxCov)
                    target[k] = KeyGaussianStats(
                        dx = arr.optDouble(0, 0.0).toFloat().coerceIn(-0.25f, 0.25f),
                        dy = arr.optDouble(1, 0.0).toFloat().coerceIn(-0.25f, 0.25f),
                        varX = varX,
                        varY = varY,
                        covXY = covXY,
                        count = arr.optInt(5, 0).coerceIn(0, 10000),
                    )
                } else if (arr.length() >= 2) {
                    // Backwards-compatible migration from legacy [dx, dy] prefs
                    target[k] = KeyGaussianStats(
                        dx = arr.optDouble(0, 0.0).toFloat().coerceIn(-0.25f, 0.25f),
                        dy = arr.optDouble(1, 0.0).toFloat().coerceIn(-0.25f, 0.25f),
                        varX = KeyGaussianStats.DEFAULT_VAR_X,
                        varY = KeyGaussianStats.DEFAULT_VAR_Y,
                        covXY = priorThumbArcCovariance(k),
                        count = 0,
                    )
                }
            }
        } catch (_: Exception) {
            // Ignore corrupted prefs
        }
    }

    companion object {
        private val TOP_ROW_KEYS = setOf('q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p')
        private val BOTTOM_ROW_KEYS = setOf('z', 'x', 'c', 'v', 'b', 'n', 'm')
        private val LEFT_HAND_KEYS = setOf('q', 'w', 'e', 'r', 't', 'a', 's', 'd', 'f', 'g', 'z', 'x', 'c', 'v', 'b')
        private val SPLIT_INNER_KEYS = setOf('t', 'g', 'b', 'y', 'h', 'n')

        private const val INNER_PRIOR_VAR_X = 0.48f * 0.48f
        private const val MIN_VAR = 0.08f
        private const val MAX_VAR = 0.42f
        private const val MAX_CORRELATION = 0.55f
        private const val MIN_DET = 1e-4f
        private const val PRIOR_WEIGHT = 12f
        private const val MAX_EFFECTIVE_OBS = 60
        /** Minimum relative log-likelihood for Space/Period to join a bottom-row alpha tap distribution */
        private const val BOUNDARY_FROM_ALPHA_MIN_REL_LP = -3.2
        /** Minimum relative log-likelihood for adjacent bottom-row letters to join a Space/Period tap */
        private const val ALPHA_FROM_BOUNDARY_MIN_REL_LP = -2.4
        /**
         * Ergonomic thumb-arc prior cross-covariance in Android screen coordinates (+x right, +y down):
         *  - Left thumb pivots from bottom-left (`/` diagonal: +x correlates with -y) -> covXY < 0
         *  - Right thumb pivots from bottom-right (`\` diagonal: +x correlates with +y) -> covXY > 0
         */
        private const val THUMB_ARC_PRIOR_COV = 0.028f

        internal fun priorThumbArcCovariance(keyLower: String): Float {
            if (keyLower.isEmpty()) return 0f
            val ch = keyLower[0].lowercaseChar()
            if (ch !in 'a'..'z') return 0f
            return if (ch in LEFT_HAND_KEYS) -THUMB_ARC_PRIOR_COV else THUMB_ARC_PRIOR_COV
        }

        internal fun isSameHand(a: String?, b: String?): Boolean {
            if (a.isNullOrEmpty() || b.isNullOrEmpty()) return false
            val ca = a[0].lowercaseChar()
            val cb = b[0].lowercaseChar()
            return (ca in LEFT_HAND_KEYS) == (cb in LEFT_HAND_KEYS)
        }

        fun toJson(dist: List<TouchKeyProb>): String {
            val arr = JSONArray()
            for (item in dist) {
                arr.put(
                    JSONObject()
                        .put("key", item.key)
                        .put("logProb", item.logProb)
                )
            }
            return arr.toString()
        }
    }
}


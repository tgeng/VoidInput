package com.voidinput.android

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.ln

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

data class KeyOffset(
    val dx: Float = 0f,
    val dy: Float = 0f,
)

/**
 * 2D Gaussian Spatial Touch Model with dual-mode (Compact / Split) online EMA personalization.
 *
 * Instead of hard-quantizing a touch `(x, y)` to a single nearest key, computes a ranked Top-4
 * probability distribution over nearby keys so `SpatialTouchDecoder` can jointly optimize
 * `log P_LM(W | Context) + lambda * sum log P_spatial(x_t, y_t | k_t)`.
 */
class SpatialTouchModel {
    private val keyGeometries = HashMap<String, KeyGeometry>(32)
    private val compactOffsets = HashMap<String, KeyOffset>(32)
    private val splitOffsets = HashMap<String, KeyOffset>(32)

    fun updateKeyGeometry(geometry: KeyGeometry) {
        keyGeometries[geometry.key.lowercase()] = geometry
    }

    fun clearGeometries() {
        keyGeometries.clear()
    }

    fun loadPersonalOffsets(compactJson: String?, splitJson: String?) {
        parseOffsetsInto(compactJson, compactOffsets)
        parseOffsetsInto(splitJson, splitOffsets)
    }

    fun exportPersonalOffsets(isSplit: Boolean): String {
        val map = if (isSplit) splitOffsets else compactOffsets
        val obj = JSONObject()
        for ((k, v) in map) {
            obj.put(k, JSONArray().put(v.dx.toDouble()).put(v.dy.toDouble()))
        }
        return obj.toString()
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
     * 1. Per-key online EMA personal offset calibration (`compactOffsets` / `splitOffsets`).
     * 2. Bigram-conditioned thumb-travel undershoot (Gboard-style: rapid same-hand transitions
     *    consistently undershoot slightly toward `prevKey`).
     * 3. Ergonomic per-row vertical thumb prior & wider reach tolerance on inner-split keys.
     */
    fun classifyTouch(
        x: Float,
        y: Float,
        isSplit: Boolean,
        uppercase: Boolean = false,
        maxCandidates: Int = 4,
        prevKey: String? = null,
        nowMs: Long = System.currentTimeMillis(),
    ): List<TouchKeyProb> {
        if (keyGeometries.isEmpty()) return emptyList()
        val offsets = if (isSplit) splitOffsets else compactOffsets

        // Resolve recent previous key for bigram-conditioned thumb-travel undershoot (<= 650ms)
        val effectivePrevKey = prevKey?.lowercase()
            ?: if (lastTypedKey != null && (nowMs - lastTypedAtMs) in 0L..650L) lastTypedKey else null
        val prevGeom = effectivePrevKey?.let { keyGeometries[it] }

        val scored = ArrayList<TouchKeyProb>(keyGeometries.size)
        for ((keyLower, geom) in keyGeometries) {
            if (geom.width <= 1f || geom.height <= 1f) continue
            val personal = offsets[keyLower] ?: KeyOffset()
            var muX = geom.centerX + personal.dx * geom.width
            var muY = geom.centerY + personal.dy * geom.height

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

            // Anisotropic Gaussian matching real thumb tap variance (slightly wider reach on inner split keys)
            val isInnerReach = isSplit && keyLower.length == 1 && keyLower[0] in SPLIT_INNER_KEYS
            val sigmaX = (geom.width * if (isInnerReach) 0.48f else 0.44f).coerceAtLeast(10f)
            val sigmaY = (geom.height * 0.48f).coerceAtLeast(10f)
            val nx = (x - muX) / sigmaX
            val ny = (y - muY) / sigmaY
            val logLikelihood = -0.5 * (nx * nx + ny * ny)

            // Skip keys too far away (> ~3.3 sigma)
            if (logLikelihood < -5.5) continue
            val outKey = if (uppercase) keyLower.uppercase() else keyLower
            scored.add(TouchKeyProb(outKey, logLikelihood))
        }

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
        val top = scored.take(maxCandidates)

        // Log-sum-exp normalization so probabilities sum to 1 across Top-K
        val maxLp = top[0].logProb
        var sumExp = 0.0
        for (item in top) {
            sumExp += exp(item.logProb - maxLp)
        }
        val logNorm = maxLp + ln(sumExp.coerceAtLeast(1e-9))

        return top.map { item ->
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
     * Gentle online EMA calibration: nudges `intendedKey`'s personal center slightly toward
     * the user's actual tap `(x, y)` (clamped to +/-25% of key width/height so it never drifts wildly).
     */
    fun recordCalibration(isSplit: Boolean, x: Float, y: Float, intendedKey: String): Boolean {
        val keyLower = intendedKey.lowercase()
        val geom = keyGeometries[keyLower] ?: return false
        if (geom.width <= 1f || geom.height <= 1f) return false

        val relDx = ((x - geom.centerX) / geom.width).coerceIn(-0.45f, 0.45f)
        val relDy = ((y - geom.centerY) / geom.height).coerceIn(-0.45f, 0.45f)
        // Only adapt when touch is plausibly near this key (avoid calibrating on gross slips)
        if (relDx * relDx + relDy * relDy > 0.36f) return false

        val map = if (isSplit) splitOffsets else compactOffsets
        val prev = map[keyLower] ?: KeyOffset()
        val alpha = 0.03f
        val nextDx = (prev.dx * (1f - alpha) + relDx * alpha).coerceIn(-0.25f, 0.25f)
        val nextDy = (prev.dy * (1f - alpha) + relDy * alpha).coerceIn(-0.25f, 0.25f)
        map[keyLower] = KeyOffset(nextDx, nextDy)
        return true
    }

    private fun parseOffsetsInto(json: String?, target: MutableMap<String, KeyOffset>) {
        if (json.isNullOrBlank()) return
        try {
            val obj = JSONObject(json)
            val keys = obj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val arr = obj.optJSONArray(k) ?: continue
                if (arr.length() >= 2) {
                    target[k] = KeyOffset(
                        dx = arr.optDouble(0, 0.0).toFloat().coerceIn(-0.25f, 0.25f),
                        dy = arr.optDouble(1, 0.0).toFloat().coerceIn(-0.25f, 0.25f),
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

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

    /**
     * Classify a touch coordinate `(x, y)` inside the alpha keypad surface into a ranked
     * Top-4 key distribution (sorted descending by normalized log-probability).
     */
    fun classifyTouch(
        x: Float,
        y: Float,
        isSplit: Boolean,
        uppercase: Boolean = false,
        maxCandidates: Int = 4,
    ): List<TouchKeyProb> {
        if (keyGeometries.isEmpty()) return emptyList()
        val offsets = if (isSplit) splitOffsets else compactOffsets

        val scored = ArrayList<TouchKeyProb>(keyGeometries.size)
        for ((keyLower, geom) in keyGeometries) {
            if (geom.width <= 1f || geom.height <= 1f) continue
            val personal = offsets[keyLower] ?: KeyOffset()
            val muX = geom.centerX + personal.dx * geom.width
            val muY = geom.centerY + personal.dy * geom.height

            // Anisotropic Gaussian matching real thumb tap variance
            val sigmaX = (geom.width * 0.44f).coerceAtLeast(10f)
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

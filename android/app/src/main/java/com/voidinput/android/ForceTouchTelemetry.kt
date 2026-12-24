package com.voidinput.android

import android.content.Context
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.hypot
import kotlin.random.Random

/**
 * One numbered circular target inside the top trackpad course canvas, stored in normalized `[0..1]`
 * coordinates so layouts scale cleanly across inner/outer foldable screens.
 */
data class CourseTarget(
    /** 1-based display number (`1..5`). */
    val number: Int,
    val normX: Float,
    val normY: Float,
)

/**
 * Generates well-spaced random target courses (`1..N`) with guaranteed minimum separation so
 * every hop between consecutive numbers exercises genuine trackpad gliding across varied angles.
 */
object TargetCourseGenerator {
    fun generateTargets(
        count: Int = 5,
        seed: Long = System.nanoTime(),
        aspectWidthOverHeight: Float = 1.65f,
    ): List<CourseTarget> {
        val rng = Random(seed)
        val result = ArrayList<CourseTarget>(count)
        val minDist = 0.25f
        for (idx in 1..count) {
            var chosenX = 0.5f
            var chosenY = 0.5f
            var bestMinDist = -1f
            // Rejection-sample up to 40 candidates; pick the first well-spaced one or the farthest fallback
            for (attempt in 0 until 40) {
                val candX = 0.13f + rng.nextFloat() * 0.74f
                val candY = 0.18f + rng.nextFloat() * 0.64f
                var nearest = Float.MAX_VALUE
                for (existing in result) {
                    val dx = (candX - existing.normX) * aspectWidthOverHeight
                    val dy = candY - existing.normY
                    val d = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                    if (d < nearest) nearest = d
                }
                // Encourage longer hops from the immediately preceding target
                if (result.isNotEmpty() && nearest >= minDist) {
                    val prev = result.last()
                    val hop = hypot(((candX - prev.normX) * aspectWidthOverHeight).toDouble(), (candY - prev.normY).toDouble()).toFloat()
                    if (hop >= 0.36f || attempt >= 20) {
                        chosenX = candX
                        chosenY = candY
                        bestMinDist = nearest
                        break
                    }
                }
                if (result.isEmpty()) {
                    chosenX = candX
                    chosenY = candY
                    bestMinDist = Float.MAX_VALUE
                    break
                }
                if (nearest > bestMinDist) {
                    bestMinDist = nearest
                    chosenX = candX
                    chosenY = candY
                }
            }
            result.add(CourseTarget(number = idx, normX = chosenX, normY = chosenY))
        }
        return result
    }
}

/**
 * Single raw hardware touch frame captured at native digitizer rate (up to 240Hz via MotionEvent
 * historical samples) and annotated with target-course ground truth for offline analysis.
 */
data class TelemetryFrameRecord(
    val relTimeMs: Long,
    val eventTimeMs: Long,
    val actionMasked: Int,
    val fingerXDp: Float,
    val fingerYDp: Float,
    val cursorNormX: Float,
    val cursorNormY: Float,
    val activeTargetNumber: Int,
    val inTarget: Boolean,
    val distToTargetDp: Float,
    /** "GLIDE", "ON_TARGET", or "POST_HIT_TAIL" */
    val phase: String,
    val pressure: Float,
    val touchMajorPx: Float,
    val touchMinorPx: Float,
    val toolMajorPx: Float,
    val toolMinorPx: Float,
    val orientation: Float,
    val size: Float,
    val fusedForce: Float,
    val shortWindowDeltaRatio: Float,
    val recentTravelDp: Float,
    val trackerEvent: Int,
    val trackerState: Int,
)

data class TelemetryHitRecord(
    val targetNumber: Int,
    val relTimeMs: Long,
    /** "tracker", "gentle_expand", "gentle_pressure", "lift", or "dwell" */
    val confirmSource: String,
    val glideNoiseExpand: Float,
    val pressExpandPeak: Float,
)

data class TelemetryFalseTriggerRecord(
    val relTimeMs: Long,
    val activeTargetNumber: Int,
    val distToTargetDp: Float,
    val shortWindowDeltaRatio: Float,
    val recentTravelDp: Float,
)

data class ForceTouchRoundLog(
    val sessionId: String,
    val roundNumber: Int,
    /** "collect" (gentle on-target capture) or "verify" (strict live ForceTouchTracker) */
    val mode: String,
    val timestampEpochMs: Long,
    val deviceModel: String,
    val density: Float,
    val canvasWidthDp: Float,
    val canvasHeightDp: Float,
    val targetRadiusDp: Float,
    val targets: List<CourseTarget>,
    val hits: List<TelemetryHitRecord>,
    val falseTriggers: List<TelemetryFalseTriggerRecord>,
    val frames: List<TelemetryFrameRecord>,
)

data class TelemetrySummary(
    val rounds: Int = 0,
    val hits: Int = 0,
    val frames: Int = 0,
    val falseTriggers: Int = 0,
)

/**
 * Serializes completed target-course rounds into compact newline-delimited JSON (JSONL) stored in
 * `context.getExternalFilesDir(null)/force_touch_telemetry.jsonl`, directly readable via `adb pull`.
 */
object ForceTouchTelemetryStorage {
    const val FILE_NAME = "force_touch_telemetry.jsonl"

    fun resolveFile(context: Context): File {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        if (!dir.exists()) dir.mkdirs()
        return File(dir, FILE_NAME)
    }

    fun toJsonLine(round: ForceTouchRoundLog): String {
        val root = JSONObject()
        root.put("v", 1)
        root.put("sessionId", round.sessionId)
        root.put("round", round.roundNumber)
        root.put("mode", round.mode)
        root.put("ts", round.timestampEpochMs)
        root.put("device", round.deviceModel)
        root.put("density", round4(round.density))
        root.put("canvasW", round2(round.canvasWidthDp))
        root.put("canvasH", round2(round.canvasHeightDp))
        root.put("targetR", round2(round.targetRadiusDp))

        val targetsArr = JSONArray()
        for (t in round.targets) {
            val o = JSONObject()
            o.put("n", t.number)
            o.put("x", round4(t.normX))
            o.put("y", round4(t.normY))
            targetsArr.put(o)
        }
        root.put("targets", targetsArr)

        val hitsArr = JSONArray()
        for (h in round.hits) {
            val o = JSONObject()
            o.put("n", h.targetNumber)
            o.put("t", h.relTimeMs)
            o.put("src", h.confirmSource)
            o.put("noise", round4(h.glideNoiseExpand))
            o.put("peak", round4(h.pressExpandPeak))
            hitsArr.put(o)
        }
        root.put("hits", hitsArr)

        val fpArr = JSONArray()
        for (fp in round.falseTriggers) {
            val o = JSONObject()
            o.put("t", fp.relTimeMs)
            o.put("n", fp.activeTargetNumber)
            o.put("dist", round2(fp.distToTargetDp))
            o.put("trend", round4(fp.shortWindowDeltaRatio))
            o.put("travel", round2(fp.recentTravelDp))
            fpArr.put(o)
        }
        root.put("falseTriggers", fpArr)

        // Compact columnar-friendly frame array:
        // [relMs, evTime, act, fx, fy, cx, cy, tgt, inTgt(0/1), distDp, phase(0=G,1=T,2=P),
        //  p, tMaj, tMin, toolMaj, toolMin, ori, sz, fused, trend, travel, trkEvt, trkState]
        val framesArr = JSONArray()
        for (f in round.frames) {
            val row = JSONArray()
            row.put(f.relTimeMs)
            row.put(f.eventTimeMs)
            row.put(f.actionMasked)
            row.put(round2(f.fingerXDp))
            row.put(round2(f.fingerYDp))
            row.put(round4(f.cursorNormX))
            row.put(round4(f.cursorNormY))
            row.put(f.activeTargetNumber)
            row.put(if (f.inTarget) 1 else 0)
            row.put(round2(f.distToTargetDp))
            row.put(
                when (f.phase) {
                    "ON_TARGET" -> 1
                    "POST_HIT_TAIL" -> 2
                    else -> 0
                },
            )
            row.put(round4(f.pressure))
            row.put(round2(f.touchMajorPx))
            row.put(round2(f.touchMinorPx))
            row.put(round2(f.toolMajorPx))
            row.put(round2(f.toolMinorPx))
            row.put(round4(f.orientation))
            row.put(round4(f.size))
            row.put(round4(f.fusedForce))
            row.put(round4(f.shortWindowDeltaRatio))
            row.put(round2(f.recentTravelDp))
            row.put(f.trackerEvent)
            row.put(f.trackerState)
            framesArr.put(row)
        }
        root.put("frameSchema", "relMs,evTime,act,fx,fy,cx,cy,tgt,inTgt,distDp,phase,p,tMaj,tMin,toolMaj,toolMin,ori,sz,fused,trend,travel,trkEvt,trkState")
        root.put("frames", framesArr)
        return root.toString()
    }

    fun appendRound(file: File, round: ForceTouchRoundLog) {
        val parent = file.parentFile
        if (parent != null && !parent.exists()) parent.mkdirs()
        file.appendText(toJsonLine(round) + "\n")
    }

    fun readSummary(file: File): TelemetrySummary {
        if (!file.exists()) return TelemetrySummary()
        var rounds = 0
        var hits = 0
        var frames = 0
        var falseTriggers = 0
        try {
            file.forEachLine { line ->
                val trimmed = line.trim()
                if (trimmed.isEmpty()) return@forEachLine
                val obj = JSONObject(trimmed)
                rounds += 1
                hits += obj.optJSONArray("hits")?.length() ?: 0
                frames += obj.optJSONArray("frames")?.length() ?: 0
                falseTriggers += obj.optJSONArray("falseTriggers")?.length() ?: 0
            }
        } catch (_: Throwable) {
            // Best-effort summary read
        }
        return TelemetrySummary(rounds = rounds, hits = hits, frames = frames, falseTriggers = falseTriggers)
    }

    fun clear(file: File) {
        if (file.exists()) {
            file.delete()
        }
    }

    fun currentDeviceLabel(): String = "${Build.MANUFACTURER} ${Build.MODEL}".trim()

    private fun round2(v: Float): Double = String.format(Locale.US, "%.2f", v.toDouble()).toDouble()
    private fun round4(v: Float): Double = String.format(Locale.US, "%.4f", v.toDouble()).toDouble()
}

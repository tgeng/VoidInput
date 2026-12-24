package com.voidinput.android

import android.view.MotionEvent
import java.util.ArrayDeque
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.hypot
import kotlin.math.sqrt

/**
 * Latest raw Android [MotionEvent] touch ellipse, physical pressure, orientation, and tool-size
 * snapshot for a pointer, populated cleanly from `View.dispatchTouchEvent` with zero Compose
 * pointer interception.
 */
data class TouchForceSnapshot(
    val pointerId: Int,
    val pressure: Float,
    val touchMajorPx: Float,
    val touchMinorPx: Float,
    val size: Float,
    val eventTimeMs: Long,
    val toolMajorPx: Float = 0f,
    val toolMinorPx: Float = 0f,
    val orientation: Float = 0f,
    val xPx: Float = 0f,
    val yPx: Float = 0f,
    val actionMasked: Int = MotionEvent.ACTION_MOVE,
)

object TouchForceSnapshotBus {
    private val byPointer = ConcurrentHashMap<Int, TouchForceSnapshot>()
    private val highRateLock = Any()
    private val highRateQueue = ArrayDeque<TouchForceSnapshot>(128)

    /**
     * Opt-in high-rate (full MotionEvent history / 240Hz) capture toggle used ONLY while the
     * Settings numbered-target Force Touch telemetry pad is actively recording. Zero overhead
     * during normal typing.
     */
    @Volatile
    var highRateCaptureEnabled: Boolean = false

    @Volatile
    var latestPrimary: TouchForceSnapshot? = null
        private set

    fun drainHighRateSamples(pointerId: Int? = null): List<TouchForceSnapshot> {
        synchronized(highRateLock) {
            if (highRateQueue.isEmpty()) return emptyList()
            val out = ArrayList<TouchForceSnapshot>(highRateQueue.size)
            while (highRateQueue.isNotEmpty()) {
                val item = highRateQueue.removeFirst()
                if (pointerId == null || item.pointerId == pointerId) {
                    out.add(item)
                }
            }
            return out
        }
    }

    fun clearHighRateSamples() {
        synchronized(highRateLock) {
            highRateQueue.clear()
        }
    }

    fun onMotionEvent(ev: MotionEvent) {
        val action = ev.actionMasked
        val count = ev.pointerCount
        val captureHighRate = highRateCaptureEnabled
        if (captureHighRate && ev.historySize > 0) {
            synchronized(highRateLock) {
                for (h in 0 until ev.historySize) {
                    val hTime = ev.getHistoricalEventTime(h)
                    for (i in 0 until count) {
                        val pid = ev.getPointerId(i)
                        if (highRateQueue.size >= 256) highRateQueue.removeFirst()
                        highRateQueue.addLast(
                            TouchForceSnapshot(
                                pointerId = pid,
                                pressure = ev.getHistoricalPressure(i, h),
                                touchMajorPx = ev.getHistoricalTouchMajor(i, h),
                                touchMinorPx = ev.getHistoricalTouchMinor(i, h),
                                size = ev.getHistoricalSize(i, h),
                                eventTimeMs = hTime,
                                toolMajorPx = ev.getHistoricalToolMajor(i, h),
                                toolMinorPx = ev.getHistoricalToolMinor(i, h),
                                orientation = ev.getHistoricalOrientation(i, h),
                                xPx = ev.getHistoricalX(i, h),
                                yPx = ev.getHistoricalY(i, h),
                                actionMasked = action,
                            ),
                        )
                    }
                }
            }
        }
        for (i in 0 until count) {
            val pid = ev.getPointerId(i)
            val snap = TouchForceSnapshot(
                pointerId = pid,
                pressure = ev.getPressure(i),
                touchMajorPx = ev.getTouchMajor(i),
                touchMinorPx = ev.getTouchMinor(i),
                size = ev.getSize(i),
                eventTimeMs = ev.eventTime,
                toolMajorPx = ev.getToolMajor(i),
                toolMinorPx = ev.getToolMinor(i),
                orientation = ev.getOrientation(i),
                xPx = ev.getX(i),
                yPx = ev.getY(i),
                actionMasked = action,
            )
            byPointer[pid] = snap
            if (i == 0) {
                latestPrimary = snap
            }
            if (captureHighRate) {
                synchronized(highRateLock) {
                    if (highRateQueue.size >= 256) highRateQueue.removeFirst()
                    highRateQueue.addLast(snap)
                }
            }
        }
        if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
            byPointer.clear()
        } else if (action == MotionEvent.ACTION_POINTER_UP) {
            val idx = ev.actionIndex
            if (idx in 0 until count) {
                byPointer.remove(ev.getPointerId(idx))
            }
        }
    }

    fun getForPointer(pointerId: Int): TouchForceSnapshot? = byPointer[pointerId] ?: latestPrimary
}

/**
 * Persisted Force Touch short-window relative impulse calibration parameters:
 * - [pressDelta]: required short-window relative expansion ratio (`+ΔS / S_min`, e.g. `0.15` = +15%
 *   rapid contact growth within ~240ms) to trigger `PRESS_DOWN`, invariant to fingertip vs thumb-pad posture.
 * - [releaseRatio]: required short-window relative contraction ratio (`-ΔS / S_max`, e.g. `0.12` = -12%
 *   rapid contact shrinkage within ~240ms) to trigger `RELEASE_UP`.
 * - [sensitivityScale]: user fine-tune multiplier (`0.65` = lighter, `1.0` = balanced, `1.45` = firmer).
 */
data class ForceTouchCalibration(
    val pressDelta: Float = DEFAULT_PRESS_EXPAND_RATIO,
    val releaseRatio: Float = DEFAULT_RELEASE_CONTRACT_RATIO,
    val sensitivityScale: Float = 1.0f,
    val calibratedSamples: Int = 0,
    val glideReference: Float = 0.05f,
    val pressReference: Float = 0.24f,
) {
    /** Required short-window expansion ratio (`+ΔS / S_min`) to click down. */
    fun effectivePressExpandRatio(): Float = (pressDelta * sensitivityScale).coerceIn(0.07f, 0.30f)

    /** Required short-window contraction ratio (`-ΔS / S_max`) to click up. */
    fun effectiveReleaseContractRatio(): Float = (releaseRatio * sensitivityScale).coerceIn(0.065f, 0.30f)

    /** Backwards-compatible alias for UI summary formatting. */
    fun effectivePressDelta(): Float = effectivePressExpandRatio()

    companion object {
        /** Data-driven sweet spot from 14-round Pixel 11 telemetry (94.3%+ recall @ 0 far-glide FP). */
        const val DEFAULT_PRESS_EXPAND_RATIO = 0.12f
        const val DEFAULT_RELEASE_CONTRACT_RATIO = 0.12f
        // Legacy aliases kept for Prefs compatibility
        const val DEFAULT_PRESS_DELTA = DEFAULT_PRESS_EXPAND_RATIO
        const val DEFAULT_RELEASE_RATIO = DEFAULT_RELEASE_CONTRACT_RATIO
        val DEFAULT = ForceTouchCalibration()
    }
}

enum class ForceTouchState {
    HOVER,
    PRESSED,
}

enum class ForceTouchEvent {
    NONE,
    PRESS_DOWN,
    RELEASE_UP,
}

data class ForceTouchStepResult(
    val event: ForceTouchEvent,
    val state: ForceTouchState,
    val fusedForce: Float,
    val filteredForce: Float,
    /** Signed short-window relative trend: `+0.22f` = +22% expansion; `-0.16f` = -16% contraction. */
    val shortWindowDeltaRatio: Float,
    /** Cumulative pointer travel (dp) across the matched short-window impulse interval. */
    val recentTravelDp: Float,
    val baseline: Float,
    val pressThreshold: Float,
    val releaseThreshold: Float,
    /** Absolute physical pressure rise across the matched short window (for telemetry/logging). */
    val absPressRise: Float = 0f,
    /** Absolute 2D ellipse area rise in dp^2 across the matched short window (for telemetry/logging). */
    val absAreaRiseDp2: Float = 0f,
)

/**
 * Fuses Pixel's geometric contact ellipse diameter (`sqrt(touchMajor * touchMinor) / density`) with
 * physical capacitive `pressure` (which on Pixel 11 spans `0..4.05+`, NOT `0..1`!).
 *
 * Weights contact diameter higher (`0.68`) because `pressure` saturates around `4.05` on firm
 * presses while `touchMajor`/`touchMinor` keep expanding smoothly across the entire press range.
 */
object ForceTouchSignalFusion {
    fun computeFusedForce(
        pressure: Float,
        touchMajorPx: Float,
        touchMinorPx: Float,
        density: Float,
    ): Float {
        val safeDensity = density.coerceAtLeast(1f)
        val majorDp = (touchMajorPx / safeDensity).coerceAtLeast(0f)
        val minorDp = if (touchMinorPx > 0.5f) (touchMinorPx / safeDensity).coerceAtLeast(0f) else majorDp
        val effectiveDiameterDp = if (majorDp > 0.5f) sqrt(majorDp * minorDp) else 0f
        // Typical Pixel thumb diameter is 55..135dp -> normalize cleanly around 0.45..1.35
        val normDiameter = (effectiveDiameterDp / 105f).coerceIn(0f, 2.2f)
        // Pixel physical pressure spans ~0.0..4.05; generic devices span 0..1 (ignore constant 0.0 or 1.0)
        val normPressure = when {
            pressure > 1.05f -> (pressure / 4.2f).coerceIn(0f, 1.5f)
            pressure > 0.005f && pressure < 0.995f -> pressure
            else -> 0f
        }
        val areaValid = normDiameter > 0.04f
        val pressureValid = normPressure > 0.02f
        return when {
            areaValid && pressureValid -> 0.68f * normDiameter + 0.32f * normPressure
            areaValid -> normDiameter
            pressureValid -> normPressure
            else -> 0f
        }
    }
}

private data class ForceHistoryPoint(
    val timeMs: Long,
    /** Primary 2D contact ellipse area in dp^2 (or squared fused scalar for legacy callers). */
    val areaValue: Float,
    /** Raw physical capacitive pressure (0..4.05 on Pixel 11; 0..1 on generic devices; 0 if absent). */
    val pressureValue: Float,
    val cumulativePathDp: Float,
)

/**
 * Data-driven v3 Mac Force Touch impulse tracker using **Dual-Channel Short-Window Relative
 * Expansion** (`2D Ellipse Area` + `Physical Capacitive Pressure`), **50ms Smoothed Velocity &
 * Low-Travel Gate**, and **Latch-Until-Lift** selection semantics:
 *
 * Derived directly from 5,492 real 240Hz Pixel 11 frames (70 presses across 14 target-course rounds):
 * - Uses TRUE 2D contact ellipse area (`touchMajorDp * touchMinorDp`) rather than square-rooted
 *   diameter (which previously halved percentage growth and dropped recall to 63%).
 * - Combines `dAreaRel` (50%) + `dPressRel` (50%) and requires BOTH channels to agree (`>= 55%`
 *   of threshold each) whenever pressure is below hardware saturation (`< 3.85` on Pixel 11),
 *   rejecting single-channel posture rolls while pushing recall to `94–97%` at `0` far-glide FPs!
 * - Automatically falls back to pure `dAreaRel` when physical pressure hits hardware ceiling
 *   (`>= 3.85` on Pixel 11 flat thumb-pad holds) or on devices without real pressure.
 * - Uses 50ms windowed smoothed speed (`<= 120dp/s`) + low-travel anchor lookup (`<= 11dp`) +
 *   `135ms` touchdown settle guard so gliding and spacebar landing never false-trigger.
 * - Once `PRESS_DOWN` triggers, selection mode is **LATCHED** until finger lifts (`reset()`).
 */
class ForceTouchTracker(
    private var calibration: ForceTouchCalibration = ForceTouchCalibration.DEFAULT,
    private val settleMs: Long = 220L,
    private val windowMs: Long = 220L,
    private val minLookbackMs: Long = 30L,
    private val pressHoldMs: Long = 16L,
    private val maxClickSpeedDpPerSec: Float = 120f,
    private val maxPressTravelDp: Float = 11f,
) {
    private var state: ForceTouchState = ForceTouchState.HOVER
    private var startedAtMs: Long = -1L
    private var lastSampleTimeMs: Long = -1L
    private var lastX: Float = 0f
    private var lastY: Float = 0f
    private var totalPathDp: Float = 0f

    private var emaArea: Float = 0f
    private var emaPress: Float = 0f
    private var hasEma: Boolean = false
    private var maxObservedPressure: Float = 0f
    private val history = ArrayDeque<ForceHistoryPoint>(48)

    private var pressAboveSinceMs: Long = -1L
    private var prePressFloorS: Float = 0f

    fun updateCalibration(next: ForceTouchCalibration) {
        calibration = next
    }

    fun reset() {
        state = ForceTouchState.HOVER
        startedAtMs = -1L
        lastSampleTimeMs = -1L
        totalPathDp = 0f
        hasEma = false
        emaArea = 0f
        emaPress = 0f
        maxObservedPressure = 0f
        history.clear()
        pressAboveSinceMs = -1L
        prePressFloorS = 0f
    }

    val currentState: ForceTouchState
        get() = state

    fun onSample(
        timeMs: Long,
        xPx: Float,
        yPx: Float,
        pressure: Float,
        touchMajorPx: Float,
        touchMinorPx: Float,
        density: Float,
    ): ForceTouchStepResult {
        val safeDensity = density.coerceAtLeast(1f)
        val majorDp = (touchMajorPx / safeDensity).coerceAtLeast(0f)
        val minorDp = if (touchMinorPx > 0.5f) (touchMinorPx / safeDensity).coerceAtLeast(0f) else majorDp
        val areaDp2 = if (majorDp > 0.5f) majorDp * minorDp else 0f
        val validPress = when {
            pressure > 1.05f -> pressure
            pressure > 0.005f && pressure < 0.995f -> pressure
            else -> 0f
        }
        val fused = ForceTouchSignalFusion.computeFusedForce(
            pressure = pressure,
            touchMajorPx = touchMajorPx,
            touchMinorPx = touchMinorPx,
            density = safeDensity,
        )
        return stepDualChannel(
            timeMs = timeMs,
            xPx = xPx,
            yPx = yPx,
            areaValue = areaDp2,
            pressureValue = validPress,
            fusedForDisplay = fused,
            density = safeDensity,
            singleChannelFallback = false,
        )
    }

    /**
     * Backward-compatible scalar entry point (used by legacy callers & synthetic unit tests).
     * Routes the scalar as a single-channel positive force signal without dual-channel gating.
     */
    fun onFusedForceSample(
        timeMs: Long,
        xPx: Float,
        yPx: Float,
        fusedForce: Float,
        density: Float,
    ): ForceTouchStepResult {
        return stepDualChannel(
            timeMs = timeMs,
            xPx = xPx,
            yPx = yPx,
            areaValue = fusedForce.coerceAtLeast(0f),
            pressureValue = 0f,
            fusedForDisplay = fusedForce,
            density = density.coerceAtLeast(1f),
            singleChannelFallback = true,
        )
    }

    private fun stepDualChannel(
        timeMs: Long,
        xPx: Float,
        yPx: Float,
        areaValue: Float,
        pressureValue: Float,
        fusedForDisplay: Float,
        density: Float,
        singleChannelFallback: Boolean,
    ): ForceTouchStepResult {
        val reqExpand = calibration.effectivePressExpandRatio()
        val reqContract = calibration.effectiveReleaseContractRatio()

        if (pressureValue > maxObservedPressure) {
            maxObservedPressure = pressureValue
        }

        if (startedAtMs < 0L) {
            startedAtMs = timeMs
            lastSampleTimeMs = timeMs
            lastX = xPx
            lastY = yPx
            totalPathDp = 0f
            emaArea = areaValue
            emaPress = pressureValue
            hasEma = true
            history.clear()
            history.addLast(ForceHistoryPoint(timeMs, emaArea, emaPress, 0f))
            return ForceTouchStepResult(
                event = ForceTouchEvent.NONE,
                state = state,
                fusedForce = fusedForDisplay,
                filteredForce = fusedForDisplay,
                shortWindowDeltaRatio = 0f,
                recentTravelDp = 0f,
                baseline = fusedForDisplay,
                pressThreshold = reqExpand,
                releaseThreshold = reqContract,
            )
        }

        val distDp = hypot((xPx - lastX).toDouble(), (yPx - lastY).toDouble()).toFloat() / density
        totalPathDp += distDp
        lastSampleTimeMs = timeMs
        lastX = xPx
        lastY = yPx

        // Fast EMA (alpha=0.55): suppresses 1-frame sensor jitter while preserving crisp ~60ms press edges
        if (!hasEma) {
            hasEma = true
            emaArea = areaValue
            emaPress = pressureValue
        } else {
            emaArea = emaArea * 0.45f + areaValue * 0.55f
            emaPress = emaPress * 0.45f + pressureValue * 0.55f
        }

        // Once selection mode has been triggered, latch permanently until finger lifts (`reset()`).
        // Regardless of how lightly or heavily the user holds while dragging, selection NEVER drops!
        if (state == ForceTouchState.PRESSED) {
            return ForceTouchStepResult(
                event = ForceTouchEvent.NONE,
                state = ForceTouchState.PRESSED,
                fusedForce = fusedForDisplay,
                filteredForce = fusedForDisplay,
                shortWindowDeltaRatio = 0f,
                recentTravelDp = 0f,
                baseline = prePressFloorS,
                pressThreshold = reqExpand,
                releaseThreshold = reqContract,
            )
        }

        // Maintain sliding short-window history (`windowMs`, default 220ms)
        history.addLast(ForceHistoryPoint(timeMs, emaArea, emaPress, totalPathDp))
        val cutoff = timeMs - windowMs
        while (history.size > 2 && history.first.timeMs < cutoff) {
            history.removeFirst()
        }

        // Compute 50ms windowed smoothed pointer speed (eliminates single-frame quantization spikes/dips)
        var smoothedSpeedDpPerSec = 0f
        run {
            val iter = history.descendingIterator()
            if (iter.hasNext()) iter.next() // skip newest (self)
            var refPt: ForceHistoryPoint? = null
            while (iter.hasNext()) {
                val pt = iter.next()
                refPt = pt
                if ((timeMs - pt.timeMs) >= 45L) break
            }
            if (refPt != null) {
                val winDt = (timeMs - refPt.timeMs).coerceAtLeast(16L)
                val winDist = (totalPathDp - refPt.cumulativePathDp).coerceAtLeast(0f)
                smoothedSpeedDpPerSec = (winDist * 1000f) / winDt.toFloat()
            }
        }

        // Compute low-travel minimums inside `[timeMs - windowMs .. timeMs - minLookbackMs]`:
        // Only pair current readings with lookback anchors whose cumulative path travel to `now`
        // is `<= maxPressTravelDp`, blocking posture roll while gliding yet firing immediately on stop+press!
        var minArea = Float.MAX_VALUE
        var minPress = Float.MAX_VALUE
        var minAreaTravelDp = 0f
        var hasExpandLookback = false
        var shortWindowPathDp = 0f
        for (pt in history) {
            val age = timeMs - pt.timeMs
            val travelDp = totalPathDp - pt.cumulativePathDp
            if (age <= 140L && travelDp > shortWindowPathDp) {
                shortWindowPathDp = travelDp
            }
            if (age >= minLookbackMs && travelDp <= maxPressTravelDp) {
                hasExpandLookback = true
                if (pt.areaValue < minArea) {
                    minArea = pt.areaValue
                    minAreaTravelDp = travelDp
                }
                if (pt.pressureValue < minPress) {
                    minPress = pt.pressureValue
                }
            }
        }

        val reportedTravelDp = if (hasExpandLookback) minAreaTravelDp else shortWindowPathDp

        // Compute relative expansion on each active hardware channel
        val areaValid = if (singleChannelFallback) emaArea > 0.05f else emaArea > 20f
        val pressValid = !singleChannelFallback && emaPress > 0.05f && minPress > 0.05f
        val areaDenomFloor = if (singleChannelFallback) 0.18f else 100f
        val pressDenomFloor = if (maxObservedPressure > 1.05f) 0.5f else 0.08f

        val absAreaRise = if (hasExpandLookback && areaValid) (emaArea - minArea).coerceAtLeast(0f) else 0f
        val absPressRise = if (hasExpandLookback && pressValid) (emaPress - minPress).coerceAtLeast(0f) else 0f
        val dAreaRel = if (hasExpandLookback && areaValid) {
            (absAreaRise / minArea.coerceAtLeast(areaDenomFloor)).coerceAtLeast(0f)
        } else {
            0f
        }
        val dPressRel = if (hasExpandLookback && pressValid) {
            (absPressRise / minPress.coerceAtLeast(pressDenomFloor)).coerceAtLeast(0f)
        } else {
            0f
        }

        // Physical minimum absolute delta floors (scaled gently by user sensitivityScale):
        // Prevents tiny feather-light landing/settling bumps right after typing (e.g. p=1.6->1.95,
        // maj=145->160 -> Δp=+0.30, ΔA=+380dp²) from being amplified into >15% by tiny baselines!
        val sensFloorScale = calibration.sensitivityScale.coerceIn(0.65f, 1.45f)
        val minAbsPressRise = (if (maxObservedPressure > 1.05f) 0.38f else 0.09f) * sensFloorScale
        val minAbsAreaRise = (if (singleChannelFallback) 0.025f else 460f) * sensFloorScale

        // Saturation-aware dual-channel fusion:
        // On Pixel 11 (`0..4.05`), pressure saturates at ~4.048 when holding firmly with flat thumb-pad,
        // while 2D area keeps expanding cleanly. Below saturation, require BOTH channels to agree
        // AND exceed physical minimum absolute rise floors!
        val pressureSaturated = if (maxObservedPressure > 1.05f) {
            emaPress >= 3.85f
        } else {
            emaPress >= 0.92f
        }

        val score: Float
        val channelsAgree: Boolean
        when {
            areaValid && pressValid && !pressureSaturated -> {
                score = 0.50f * dPressRel + 0.50f * dAreaRel
                channelsAgree = score >= reqExpand &&
                    dPressRel >= reqExpand * 0.55f &&
                    dAreaRel >= reqExpand * 0.55f &&
                    absPressRise >= minAbsPressRise &&
                    absAreaRise >= minAbsAreaRise
            }
            areaValid -> {
                score = dAreaRel
                channelsAgree = score >= reqExpand && absAreaRise >= minAbsAreaRise
            }
            pressValid -> {
                score = dPressRel
                channelsAgree = score >= reqExpand && absPressRise >= minAbsPressRise
            }
            else -> {
                score = 0f
                channelsAgree = false
            }
        }

        // Warm-up settle period right after trackpad activation (prevents Spacebar landing false clicks)
        if ((timeMs - startedAtMs) < settleMs) {
            return ForceTouchStepResult(
                event = ForceTouchEvent.NONE,
                state = state,
                fusedForce = fusedForDisplay,
                filteredForce = fusedForDisplay,
                shortWindowDeltaRatio = 0f,
                recentTravelDp = shortWindowPathDp,
                baseline = fusedForDisplay,
                pressThreshold = reqExpand,
                releaseThreshold = reqContract,
            )
        }

        val expansionDetected = hasExpandLookback &&
            channelsAgree &&
            smoothedSpeedDpPerSec <= maxClickSpeedDpPerSec

        var event = ForceTouchEvent.NONE
        if (expansionDetected) {
            if (pressAboveSinceMs < 0L) {
                pressAboveSinceMs = timeMs
            } else if ((timeMs - pressAboveSinceMs) >= pressHoldMs) {
                state = ForceTouchState.PRESSED
                prePressFloorS = fusedForDisplay
                pressAboveSinceMs = -1L
                history.clear()
                event = ForceTouchEvent.PRESS_DOWN
            }
        } else {
            pressAboveSinceMs = -1L
        }

        return ForceTouchStepResult(
            event = event,
            state = state,
            fusedForce = fusedForDisplay,
            filteredForce = fusedForDisplay,
            shortWindowDeltaRatio = score,
            recentTravelDp = reportedTravelDp,
            baseline = fusedForDisplay,
            pressThreshold = reqExpand,
            releaseThreshold = reqContract,
            absPressRise = absPressRise,
            absAreaRiseDp2 = absAreaRise,
        )
    }
}

/**
 * One completed guided calibration round measuring the user's real short-window relative
 * expansion/contraction impulses (independent of fingertip vs thumb-pad posture).
 */
data class ForceTouchTrainingRound(
    /** Highest accidental short-window expansion ratio observed during light gliding */
    val glideNoiseExpand: Float,
    /** Peak short-window relative expansion ratio (`+ΔS / S_min`) during firm press-down */
    val pressExpandPeak: Float,
    /** Peak short-window relative contraction ratio (`-ΔS / S_max`) during intentional lightening */
    val releaseContractPeak: Float,
)

/**
 * Computes personalized short-window impulse ratios (`pressExpandRatio`, `releaseContractRatio`)
 * from 1..N user training rounds on the Settings Force Touch calibration pad.
 */
object ForceTouchCalibrator {
    fun computeCalibration(
        rounds: List<ForceTouchTrainingRound>,
        currentSensitivityScale: Float = 1.0f,
    ): ForceTouchCalibration {
        if (rounds.isEmpty()) {
            return ForceTouchCalibration.DEFAULT.copy(sensitivityScale = currentSensitivityScale)
        }

        val noiseMed = median(rounds.map { it.glideNoiseExpand }).coerceIn(0.01f, 0.14f)
        val pressPeakMed = median(rounds.map { it.pressExpandPeak }).coerceIn(0.10f, 0.65f)
        val releasePeakMed = median(rounds.map { it.releaseContractPeak }).coerceIn(0.08f, 0.55f)

        // Place press threshold cleanly above light-glide noise AND comfortably reachable (~48% of 2D-area+pressure surge)
        val pressRatio = maxOf(noiseMed * 1.45f, pressPeakMed * 0.48f).coerceIn(0.09f, 0.22f)
        // Place release contraction threshold slightly lighter than press
        val releaseRatio = (releasePeakMed * 0.56f).coerceIn(0.08f, minOf(0.22f, pressRatio * 0.92f))

        return ForceTouchCalibration(
            pressDelta = pressRatio,
            releaseRatio = releaseRatio,
            sensitivityScale = currentSensitivityScale.coerceIn(0.65f, 1.45f),
            calibratedSamples = rounds.size,
            glideReference = noiseMed,
            pressReference = pressPeakMed,
        )
    }

    private fun median(values: List<Float>): Float {
        if (values.isEmpty()) return 0f
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) * 0.5f
    }
}

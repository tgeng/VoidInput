package com.voidinput.android

import android.view.MotionEvent
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.hypot
import kotlin.math.sqrt

/**
 * Latest raw Android [MotionEvent] touch ellipse and physical pressure snapshot for a pointer,
 * populated cleanly from `View.dispatchTouchEvent` with zero Compose pointer interception.
 */
data class TouchForceSnapshot(
    val pointerId: Int,
    val pressure: Float,
    val touchMajorPx: Float,
    val touchMinorPx: Float,
    val size: Float,
    val eventTimeMs: Long,
)

object TouchForceSnapshotBus {
    private val byPointer = ConcurrentHashMap<Int, TouchForceSnapshot>()

    @Volatile
    var latestPrimary: TouchForceSnapshot? = null
        private set

    fun onMotionEvent(ev: MotionEvent) {
        val action = ev.actionMasked
        val count = ev.pointerCount
        for (i in 0 until count) {
            val pid = ev.getPointerId(i)
            val snap = TouchForceSnapshot(
                pointerId = pid,
                pressure = ev.getPressure(i),
                touchMajorPx = ev.getTouchMajor(i),
                touchMinorPx = ev.getTouchMinor(i),
                size = ev.getSize(i),
                eventTimeMs = ev.eventTime,
            )
            byPointer[pid] = snap
            if (i == 0) {
                latestPrimary = snap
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
 * Persisted Force Touch calibration parameters tailored to the user's screen, protector, and thumb.
 */
data class ForceTouchCalibration(
    val pressDelta: Float = DEFAULT_PRESS_DELTA,
    val releaseRatio: Float = DEFAULT_RELEASE_RATIO,
    val sensitivityScale: Float = 1.0f,
    val calibratedSamples: Int = 0,
    val glideReference: Float = 0.24f,
    val pressReference: Float = 0.48f,
) {
    fun effectivePressDelta(): Float = (pressDelta * sensitivityScale).coerceIn(0.055f, 0.36f)

    companion object {
        const val DEFAULT_PRESS_DELTA = 0.13f
        const val DEFAULT_RELEASE_RATIO = 0.36f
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
    val baseline: Float,
    val pressThreshold: Float,
    val releaseThreshold: Float,
)

/**
 * Fuses continuous physical capacitive `pressure` (64/128 levels on Pixel) with geometric contact
 * ellipse diameter `sqrt(touchMajor * touchMinor) / density` into a single smooth force metric.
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
        val normArea = (effectiveDiameterDp / 85f).coerceIn(0f, 1.5f)
        val pressureValid = pressure > 0.005f && pressure < 0.995f
        val areaValid = normArea > 0.02f
        return when {
            pressureValid && areaValid -> 0.62f * pressure + 0.38f * normArea
            areaValid -> normArea
            pressureValid -> pressure
            else -> 0f
        }
    }
}

/**
 * Mac Force Touch Trackpad state machine adapted for capacitive touchscreens:
 * 1. Dynamic sliding low-floor glide baseline (tracks light gliding regardless of finger size).
 * 2. Velocity-gated, debounced PRESS_DOWN when force surges cleanly above `baseline + pressDelta`.
 * 3. Frozen baseline + Schmitt Trigger hysteresis (`T_up < T_down`) during PRESSED drag so the
 *    user can relax thumb force while dragging selection without accidental un-clicks.
 * 4. Debounced RELEASE_UP when force drops below `releaseThreshold`, emitting a softer unclick.
 */
class ForceTouchTracker(
    private var calibration: ForceTouchCalibration = ForceTouchCalibration.DEFAULT,
    private val settleMs: Long = 75L,
    private val pressHoldMs: Long = 32L,
    private val releaseHoldMs: Long = 48L,
    private val minPressedDurationMs: Long = 90L,
    private val maxClickSpeedDpPerSec: Float = 320f,
) {
    private var state: ForceTouchState = ForceTouchState.HOVER
    private var startedAtMs: Long = -1L
    private var lastSampleTimeMs: Long = -1L
    private var lastX: Float = 0f
    private var lastY: Float = 0f

    private var emaForce: Float = 0f
    private var hasEma: Boolean = false
    private var glideBaseline: Float = 0f

    private var pressAboveSinceMs: Long = -1L
    private var pressedAtMs: Long = -1L
    private var frozenBaseline: Float = 0f
    private var triggerForce: Float = 0f
    private var releaseThreshold: Float = 0f
    private var releaseBelowSinceMs: Long = -1L

    fun updateCalibration(next: ForceTouchCalibration) {
        calibration = next
    }

    fun reset() {
        state = ForceTouchState.HOVER
        startedAtMs = -1L
        lastSampleTimeMs = -1L
        hasEma = false
        emaForce = 0f
        glideBaseline = 0f
        pressAboveSinceMs = -1L
        pressedAtMs = -1L
        frozenBaseline = 0f
        triggerForce = 0f
        releaseThreshold = 0f
        releaseBelowSinceMs = -1L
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
        val fused = ForceTouchSignalFusion.computeFusedForce(
            pressure = pressure,
            touchMajorPx = touchMajorPx,
            touchMinorPx = touchMinorPx,
            density = density,
        )
        return onFusedForceSample(
            timeMs = timeMs,
            xPx = xPx,
            yPx = yPx,
            fusedForce = fused,
            density = density,
        )
    }

    fun onFusedForceSample(
        timeMs: Long,
        xPx: Float,
        yPx: Float,
        fusedForce: Float,
        density: Float,
    ): ForceTouchStepResult {
        val safeDensity = density.coerceAtLeast(1f)
        if (startedAtMs < 0L) {
            startedAtMs = timeMs
            lastSampleTimeMs = timeMs
            lastX = xPx
            lastY = yPx
            emaForce = fusedForce
            glideBaseline = fusedForce
            hasEma = true
            val pThresh = glideBaseline + calibration.effectivePressDelta()
            return ForceTouchStepResult(
                event = ForceTouchEvent.NONE,
                state = state,
                fusedForce = fusedForce,
                filteredForce = emaForce,
                baseline = glideBaseline,
                pressThreshold = pThresh,
                releaseThreshold = glideBaseline,
            )
        }

        val dtMs = (timeMs - lastSampleTimeMs).coerceAtLeast(1L)
        val distDp = hypot((xPx - lastX).toDouble(), (yPx - lastY).toDouble()).toFloat() / safeDensity
        val speedDpPerSec = (distDp * 1000f) / dtMs.toFloat()
        lastSampleTimeMs = timeMs
        lastX = xPx
        lastY = yPx

        // Fast low-pass filter (~2-3 frames responsiveness while rejecting single-frame jitter)
        emaForce = if (!hasEma) {
            hasEma = true
            fusedForce
        } else {
            emaForce * 0.60f + fusedForce * 0.40f
        }

        val effDelta = calibration.effectivePressDelta()

        // Warm-up settle period right after trackpad activation: capture natural resting touch force
        if ((timeMs - startedAtMs) < settleMs) {
            glideBaseline = if (emaForce < glideBaseline) {
                glideBaseline * 0.65f + emaForce * 0.35f
            } else {
                glideBaseline * 0.85f + emaForce * 0.15f
            }
            val pThresh = glideBaseline + effDelta
            return ForceTouchStepResult(
                event = ForceTouchEvent.NONE,
                state = state,
                fusedForce = fusedForce,
                filteredForce = emaForce,
                baseline = glideBaseline,
                pressThreshold = pThresh,
                releaseThreshold = glideBaseline,
            )
        }

        if (state == ForceTouchState.HOVER) {
            // Asymmetric sliding floor: follows lightening quickly, ignores deliberate press surges!
            if (emaForce < glideBaseline) {
                glideBaseline = glideBaseline * 0.76f + emaForce * 0.24f
            } else if (emaForce < glideBaseline + effDelta * 0.50f) {
                glideBaseline = glideBaseline * 0.975f + emaForce * 0.025f
            }

            val pressThreshold = glideBaseline + effDelta
            val velocityPermits = speedDpPerSec <= maxClickSpeedDpPerSec ||
                emaForce >= pressThreshold + 0.055f

            var event = ForceTouchEvent.NONE
            if (emaForce >= pressThreshold && velocityPermits) {
                if (pressAboveSinceMs < 0L) {
                    pressAboveSinceMs = timeMs
                } else if ((timeMs - pressAboveSinceMs) >= pressHoldMs) {
                    state = ForceTouchState.PRESSED
                    pressedAtMs = timeMs
                    frozenBaseline = glideBaseline
                    triggerForce = emaForce
                    val excursion = (triggerForce - frozenBaseline).coerceAtLeast(effDelta)
                    val rawRelease = frozenBaseline + excursion * calibration.releaseRatio.coerceIn(0.18f, 0.52f)
                    // Guarantee crisp deadband between triggerForce and releaseThreshold
                    releaseThreshold = rawRelease.coerceAtMost(triggerForce - 0.035f).coerceAtLeast(frozenBaseline * 0.85f)
                    pressAboveSinceMs = -1L
                    releaseBelowSinceMs = -1L
                    event = ForceTouchEvent.PRESS_DOWN
                }
            } else {
                pressAboveSinceMs = -1L
            }

            return ForceTouchStepResult(
                event = event,
                state = state,
                fusedForce = fusedForce,
                filteredForce = emaForce,
                baseline = if (state == ForceTouchState.PRESSED) frozenBaseline else glideBaseline,
                pressThreshold = pressThreshold,
                releaseThreshold = if (state == ForceTouchState.PRESSED) releaseThreshold else glideBaseline,
            )
        } else {
            // PRESSED state: baseline is FROZEN; maintain selection until force relaxes cleanly below T_up
            val pressThreshold = frozenBaseline + effDelta
            var event = ForceTouchEvent.NONE
            val heldLongEnough = (timeMs - pressedAtMs) >= minPressedDurationMs
            if (heldLongEnough && emaForce <= releaseThreshold) {
                if (releaseBelowSinceMs < 0L) {
                    releaseBelowSinceMs = timeMs
                } else if ((timeMs - releaseBelowSinceMs) >= releaseHoldMs) {
                    state = ForceTouchState.HOVER
                    glideBaseline = emaForce
                    pressAboveSinceMs = -1L
                    releaseBelowSinceMs = -1L
                    event = ForceTouchEvent.RELEASE_UP
                }
            } else {
                releaseBelowSinceMs = -1L
            }

            return ForceTouchStepResult(
                event = event,
                state = state,
                fusedForce = fusedForce,
                filteredForce = emaForce,
                baseline = if (state == ForceTouchState.PRESSED) frozenBaseline else glideBaseline,
                pressThreshold = pressThreshold,
                releaseThreshold = releaseThreshold,
            )
        }
    }
}

/**
 * One completed guided calibration round recorded on the Settings Force Touch training pad.
 */
data class ForceTouchTrainingRound(
    val glideMedian: Float,
    val pressPeak: Float,
    val dragHoldMedian: Float,
    val releaseLow: Float,
)

/**
 * Computes personalized Schmitt Trigger hysteresis thresholds (`pressDelta`, `releaseRatio`) from
 * 1..N user training rounds on the Settings Force Touch calibration pad.
 */
object ForceTouchCalibrator {
    fun computeCalibration(
        rounds: List<ForceTouchTrainingRound>,
        currentSensitivityScale: Float = 1.0f,
    ): ForceTouchCalibration {
        if (rounds.isEmpty()) return ForceTouchCalibration.DEFAULT.copy(sensitivityScale = currentSensitivityScale)

        val glideMed = median(rounds.map { it.glideMedian })
        val pressMed = median(rounds.map { it.pressPeak })
        val holdMed = median(rounds.map { it.dragHoldMedian })
        val relMed = median(rounds.map { it.releaseLow })

        val excursion = (pressMed - glideMed).coerceIn(0.08f, 0.50f)
        // Trigger comfortably at ~54% of the user's natural firm-press excursion above light glide
        val pressDelta = (excursion * 0.54f).coerceIn(0.065f, 0.28f)

        // Place release threshold cleanly BELOW the user's natural drag-hold force and ABOVE light release
        val triggerLevel = glideMed + pressDelta
        val safeBelowHold = ((holdMed - glideMed) * 0.72f) / (triggerLevel - glideMed).coerceAtLeast(0.05f)
        val aboveLightRelease = ((relMed - glideMed) + (pressDelta * 0.22f)) / pressDelta.coerceAtLeast(0.05f)
        val blendedRatio = ((safeBelowHold + aboveLightRelease) * 0.5f).coerceIn(0.24f, 0.46f)

        return ForceTouchCalibration(
            pressDelta = pressDelta,
            releaseRatio = blendedRatio,
            sensitivityScale = currentSensitivityScale.coerceIn(0.6f, 1.5f),
            calibratedSamples = rounds.size,
            glideReference = glideMed,
            pressReference = pressMed,
        )
    }

    private fun median(values: List<Float>): Float {
        if (values.isEmpty()) return 0f
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) * 0.5f
    }
}

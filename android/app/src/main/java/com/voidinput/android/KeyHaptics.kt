package com.voidinput.android

import android.app.NotificationManager
import android.content.Context
import android.media.AudioAttributes
import android.os.Build
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.Settings
import android.view.HapticFeedbackConstants
import android.view.View

/**
 * Pure policy deciding whether key/trackpad vibrations should fire:
 * - Regular typing key clicks honor the user's haptic toggle AND automatically mute whenever
 *   Android is in Do Not Disturb (DND) or Bedtime / Sleep Mode (`interruptionFilter != ALL`
 *   or `zen_mode > 0`) so late-night typing stays quiet.
 * - Trackpad & Force Touch tactile confirmations bypass DND / Sleep Mode because they provide
 *   essential non-visual mode-switch feedback (cursor hover tick, Force Click into selection).
 */
object HapticPolicy {
    fun isDndOrSleepModeActive(
        interruptionFilter: Int,
        zenMode: Int = 0,
    ): Boolean {
        val dndByFilter = interruptionFilter != NotificationManager.INTERRUPTION_FILTER_ALL &&
            interruptionFilter != NotificationManager.INTERRUPTION_FILTER_UNKNOWN
        return dndByFilter || zenMode > 0
    }

    fun shouldEmitKeyHaptic(
        userEnabled: Boolean,
        interruptionFilter: Int,
        zenMode: Int = 0,
    ): Boolean {
        if (!userEnabled) return false
        return !isDndOrSleepModeActive(interruptionFilter, zenMode)
    }

    fun shouldEmitTrackpadHaptic(userEnabled: Boolean): Boolean = userEnabled
}

/**
 * Crisp, low-latency key haptic emitter for VoidInput.
 *
 * Uses Pixel / modern Android linear resonant actuator primitives (`PRIMITIVE_CLICK` /
 * `PRIMITIVE_TICK`) via `VibratorManager` with `VibrationAttributes.USAGE_TOUCH` so key taps
 * feel crisp and responsive even when Android's separate `keyboard_vibration_enabled` toggle is
 * off, while strictly staying silent whenever [HapticPolicy] mutes haptics (DND / Sleep Mode).
 */
object VoidKeyHaptics {
    enum class Kind {
        KEY_TAP,
        SUBTLE_TICK,
        LONG_PRESS,
        /** Crisp Mac Force Touch "click IN" (mouse down / start selecting) */
        FORCE_CLICK_DOWN,
        /** Lighter Mac Force Touch "click OUT" (mouse up / release selection) */
        FORCE_CLICK_UP,
    }

    fun isSystemDndOrSleepActive(context: Context): Boolean {
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
        val filter = try {
            nm?.currentInterruptionFilter ?: NotificationManager.INTERRUPTION_FILTER_ALL
        } catch (_: Throwable) {
            NotificationManager.INTERRUPTION_FILTER_ALL
        }
        val zenMode = try {
            Settings.Global.getInt(context.contentResolver, "zen_mode", 0)
        } catch (_: Throwable) {
            0
        }
        return HapticPolicy.isDndOrSleepModeActive(filter, zenMode)
    }

    fun emit(view: View, enabled: Boolean, kind: Kind = Kind.KEY_TAP) {
        if (!enabled) return
        val vibrator = resolveVibrator(view.context)
        if (vibrator != null && vibrator.hasVibrator()) {
            val effect = buildEffect(vibrator, kind)
            if (effect != null) {
                try {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                        val attrs = VibrationAttributes.Builder()
                            .setUsage(VibrationAttributes.USAGE_TOUCH)
                            .build()
                        vibrator.vibrate(effect, attrs)
                        return
                    } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        @Suppress("DEPRECATION")
                        val audioAttrs = AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                            .build()
                        @Suppress("DEPRECATION")
                        vibrator.vibrate(effect, audioAttrs)
                        return
                    }
                } catch (_: Throwable) {
                    // Fall through to View haptic fallback below
                }
            }
        }

        // Fallback if vibrator unavailable
        val constant = when (kind) {
            Kind.KEY_TAP -> HapticFeedbackConstants.KEYBOARD_TAP
            Kind.SUBTLE_TICK -> HapticFeedbackConstants.CLOCK_TICK
            Kind.LONG_PRESS -> HapticFeedbackConstants.LONG_PRESS
            Kind.FORCE_CLICK_DOWN -> HapticFeedbackConstants.LONG_PRESS
            Kind.FORCE_CLICK_UP -> HapticFeedbackConstants.CLOCK_TICK
        }
        @Suppress("DEPRECATION")
        view.performHapticFeedback(
            constant,
            HapticFeedbackConstants.FLAG_IGNORE_VIEW_SETTING,
        )
    }

    private fun resolveVibrator(context: Context): Vibrator? {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                vm?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun buildEffect(vibrator: Vibrator, kind: Kind): VibrationEffect? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val primitive = when (kind) {
                Kind.KEY_TAP -> VibrationEffect.Composition.PRIMITIVE_CLICK
                Kind.SUBTLE_TICK -> VibrationEffect.Composition.PRIMITIVE_TICK
                Kind.LONG_PRESS -> VibrationEffect.Composition.PRIMITIVE_THUD
                Kind.FORCE_CLICK_DOWN -> VibrationEffect.Composition.PRIMITIVE_CLICK
                Kind.FORCE_CLICK_UP -> VibrationEffect.Composition.PRIMITIVE_TICK
            }
            val scale = when (kind) {
                Kind.KEY_TAP -> 0.42f
                Kind.SUBTLE_TICK -> 0.28f
                Kind.LONG_PRESS -> 0.58f
                Kind.FORCE_CLICK_DOWN -> 0.85f
                Kind.FORCE_CLICK_UP -> 0.40f
            }
            val supported = try {
                vibrator.areAllPrimitivesSupported(primitive)
            } catch (_: Throwable) {
                false
            }
            if (supported) {
                return VibrationEffect.startComposition()
                    .addPrimitive(primitive, scale)
                    .compose()
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val predefined = when (kind) {
                Kind.KEY_TAP -> VibrationEffect.EFFECT_CLICK
                Kind.SUBTLE_TICK -> VibrationEffect.EFFECT_TICK
                Kind.LONG_PRESS -> VibrationEffect.EFFECT_HEAVY_CLICK
                Kind.FORCE_CLICK_DOWN -> VibrationEffect.EFFECT_HEAVY_CLICK
                Kind.FORCE_CLICK_UP -> VibrationEffect.EFFECT_TICK
            }
            return VibrationEffect.createPredefined(predefined)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val (ms, amp) = when (kind) {
                Kind.KEY_TAP -> 8L to 90
                Kind.SUBTLE_TICK -> 5L to 65
                Kind.LONG_PRESS -> 16L to 135
                Kind.FORCE_CLICK_DOWN -> 14L to 180
                Kind.FORCE_CLICK_UP -> 6L to 80
            }
            return VibrationEffect.createOneShot(ms, amp)
        }
        return null
    }
}

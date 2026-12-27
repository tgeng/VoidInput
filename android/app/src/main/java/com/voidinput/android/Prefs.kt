package com.voidinput.android

import android.content.Context
import android.content.SharedPreferences

enum class SplitKeyboardMode(val key: String) {
    AUTO("auto"),
    ALWAYS("always"),
    OFF("off");

    companion object {
        fun fromKey(raw: String?): SplitKeyboardMode =
            entries.firstOrNull { it.key == raw } ?: AUTO
    }
}

data class FloatingKeyboardLayout(
    val widthFraction: Float,
    val heightScale: Float,
    val offsetXFraction: Float,
    val offsetYFraction: Float,
) {
    fun clamped(): FloatingKeyboardLayout = copy(
        widthFraction = widthFraction.coerceIn(MIN_WIDTH_FRACTION, MAX_WIDTH_FRACTION),
        heightScale = heightScale.coerceIn(MIN_HEIGHT_SCALE, MAX_HEIGHT_SCALE),
        offsetXFraction = offsetXFraction.coerceIn(0f, 1f),
        offsetYFraction = offsetYFraction.coerceIn(0f, 1f),
    )

    /**
     * Clamping for iPad-style two-half split floating mode:
     * - `widthFraction`: width of EACH independent floating half (0.24..0.46 of screen width)
     * - `heightScale`: vertical key height scale (0.65..1.25)
     * - `offsetXFraction`: symmetric left/right edge inset fraction (0.0..0.16 of screen width)
     * - `offsetYFraction`: shared vertical screen position (0.0 top .. 1.0 bottom)
     */
    fun clampedForSplit(): FloatingKeyboardLayout = copy(
        widthFraction = widthFraction.coerceIn(MIN_SPLIT_HALF_WIDTH_FRACTION, MAX_SPLIT_HALF_WIDTH_FRACTION),
        heightScale = heightScale.coerceIn(MIN_HEIGHT_SCALE, MAX_HEIGHT_SCALE),
        offsetXFraction = offsetXFraction.coerceIn(0f, MAX_SPLIT_EDGE_INSET_FRACTION),
        offsetYFraction = offsetYFraction.coerceIn(0f, 1f),
    )

    companion object {
        const val MIN_WIDTH_FRACTION = 0.24f
        const val MAX_WIDTH_FRACTION = 0.98f
        const val MIN_SPLIT_HALF_WIDTH_FRACTION = 0.24f
        const val MAX_SPLIT_HALF_WIDTH_FRACTION = 0.46f
        const val MAX_SPLIT_EDGE_INSET_FRACTION = 0.16f
        const val MIN_HEIGHT_SCALE = 0.65f
        const val MAX_HEIGHT_SCALE = 1.25f

        val DEFAULT_COMPACT = FloatingKeyboardLayout(
            widthFraction = 0.88f,
            heightScale = 0.90f,
            offsetXFraction = 0.50f,
            offsetYFraction = 0.94f,
        )
        val DEFAULT_SPLIT = FloatingKeyboardLayout(
            widthFraction = 0.35f,
            heightScale = 0.86f,
            offsetXFraction = 0.015f,
            offsetYFraction = 0.90f,
        )

        /**
         * Natural default standalone floating layout adapted to screen width:
         * compact phone screens use ~88% width, while unfolded foldables / tablets (`>= 600dp`)
         * default to a comfortable phone-sized ~46% width card instead of stretching across the tablet.
         */
        fun defaultCompactForScreen(screenWidthDp: Int): FloatingKeyboardLayout =
            if (screenWidthDp >= 600) {
                DEFAULT_COMPACT.copy(widthFraction = 0.46f)
            } else {
                DEFAULT_COMPACT
            }
    }
}

/**
 * Pure-Kotlin opposite-corner-pinned resize math for floating keyboard cards.
 *
 * - Bottom-right grip (`dragFromRightCorner = true`): pins the TOP-LEFT corner `(anchorLeftPx, anchorTopPx)`
 *   so width grows/shrinks rightward and height grows/shrinks downward.
 * - Bottom-left grip (`dragFromRightCorner = false`): pins the TOP-RIGHT corner `(anchorRightPx, anchorTopPx)`
 *   so width grows/shrinks leftward and height grows/shrinks downward.
 */
object FloatingKeyboardResizer {
    fun resizeCompactOppositeCorner(
        startLayout: FloatingKeyboardLayout,
        startCardWidthPx: Float,
        startCardHeightPx: Float,
        anchorLeftPx: Float,
        anchorRightPx: Float,
        anchorTopPx: Float,
        totalDxPx: Float,
        totalDyPx: Float,
        rootWidthPx: Float,
        minCardWidthPx: Float,
        maxCardWidthPx: Float,
        topSafePx: Float,
        bottomSafePx: Float,
        fixedChromeHeightPx: Float,
        dragFromRightCorner: Boolean,
    ): FloatingKeyboardLayout {
        val safeRootW = rootWidthPx.coerceAtLeast(1f)
        val rawMinW = minCardWidthPx.coerceIn(1f, safeRootW)
        val rawMaxW = maxCardWidthPx.coerceIn(rawMinW, safeRootW)
        val safeMinW = maxOf(rawMinW, safeRootW * FloatingKeyboardLayout.MIN_WIDTH_FRACTION)
            .coerceAtMost(rawMaxW)
        val safeMaxW = minOf(rawMaxW, safeRootW * FloatingKeyboardLayout.MAX_WIDTH_FRACTION)
            .coerceAtLeast(safeMinW)

        val newWidthPx: Float
        val newLeftPx: Float
        if (dragFromRightCorner) {
            val maxFromAnchor = (safeRootW - anchorLeftPx).coerceAtLeast(safeMinW).coerceAtMost(safeMaxW)
            newWidthPx = (startCardWidthPx + totalDxPx).coerceIn(safeMinW, maxFromAnchor)
            newLeftPx = anchorLeftPx.coerceIn(0f, (safeRootW - newWidthPx).coerceAtLeast(0f))
        } else {
            val maxFromAnchor = anchorRightPx.coerceAtLeast(safeMinW).coerceAtMost(safeMaxW)
            newWidthPx = (startCardWidthPx - totalDxPx).coerceIn(safeMinW, maxFromAnchor)
            newLeftPx = (anchorRightPx - newWidthPx).coerceIn(0f, (safeRootW - newWidthPx).coerceAtLeast(0f))
        }

        val newWidthFraction = (newWidthPx / safeRootW)
            .coerceIn(FloatingKeyboardLayout.MIN_WIDTH_FRACTION, FloatingKeyboardLayout.MAX_WIDTH_FRACTION)
        val newFreeX = (safeRootW - newWidthPx).coerceAtLeast(0f)
        val newOffsetXFraction = if (newFreeX > 0.5f) {
            (newLeftPx / newFreeX).coerceIn(0f, 1f)
        } else {
            0.5f
        }

        val safeStartScale = startLayout.heightScale.coerceIn(
            FloatingKeyboardLayout.MIN_HEIGHT_SCALE,
            FloatingKeyboardLayout.MAX_HEIGHT_SCALE,
        )
        val scalableStartH = (startCardHeightPx - fixedChromeHeightPx).coerceAtLeast(80f)
        val pxPerScale = (scalableStartH / safeStartScale).coerceAtLeast(40f)
        val newHeightScale = (safeStartScale + totalDyPx / pxPerScale).coerceIn(
            FloatingKeyboardLayout.MIN_HEIGHT_SCALE,
            FloatingKeyboardLayout.MAX_HEIGHT_SCALE,
        )
        val estimatedNewH = fixedChromeHeightPx + pxPerScale * newHeightScale
        val availY = (bottomSafePx - topSafePx).coerceAtLeast(1f)
        val newFreeY = (availY - estimatedNewH).coerceAtLeast(0f)
        val clampedTopPx = anchorTopPx.coerceIn(
            topSafePx,
            (bottomSafePx - estimatedNewH).coerceAtLeast(topSafePx),
        )
        val newOffsetYFraction = if (newFreeY > 0.5f) {
            ((clampedTopPx - topSafePx) / newFreeY).coerceIn(0f, 1f)
        } else {
            0f
        }

        return FloatingKeyboardLayout(
            widthFraction = newWidthFraction,
            heightScale = newHeightScale,
            offsetXFraction = newOffsetXFraction,
            offsetYFraction = newOffsetYFraction,
        ).clamped()
    }

    /**
     * Opposite-corner (top-outer) pinned resize math for iPad-style Split Floating mode:
     * Outer horizontal edges are already anchored via `offsetXFraction`, and this helper also
     * keeps the TOP edge (`anchorTopPx`) stationary while dragging either bottom inner grip.
     */
    fun resizeSplitOppositeCorner(
        startLayout: FloatingKeyboardLayout,
        startHalfHeightPx: Float,
        anchorTopPx: Float,
        totalDxTowardCenterPx: Float,
        totalDyPx: Float,
        rootWidthPx: Float,
        topSafePx: Float,
        bottomSafePx: Float,
        fixedChromeHeightPx: Float,
    ): FloatingKeyboardLayout {
        val safeRootW = rootWidthPx.coerceAtLeast(1f)
        val newWidthFraction = (startLayout.widthFraction + totalDxTowardCenterPx / safeRootW)
            .coerceIn(
                FloatingKeyboardLayout.MIN_SPLIT_HALF_WIDTH_FRACTION,
                FloatingKeyboardLayout.MAX_SPLIT_HALF_WIDTH_FRACTION,
            )

        val safeStartScale = startLayout.heightScale.coerceIn(
            FloatingKeyboardLayout.MIN_HEIGHT_SCALE,
            FloatingKeyboardLayout.MAX_HEIGHT_SCALE,
        )
        val scalableStartH = (startHalfHeightPx - fixedChromeHeightPx).coerceAtLeast(80f)
        val pxPerScale = (scalableStartH / safeStartScale).coerceAtLeast(40f)
        val newHeightScale = (safeStartScale + totalDyPx / pxPerScale).coerceIn(
            FloatingKeyboardLayout.MIN_HEIGHT_SCALE,
            FloatingKeyboardLayout.MAX_HEIGHT_SCALE,
        )
        val estimatedNewH = fixedChromeHeightPx + pxPerScale * newHeightScale
        val availY = (bottomSafePx - topSafePx).coerceAtLeast(1f)
        val newFreeY = (availY - estimatedNewH).coerceAtLeast(0f)
        val clampedTopPx = anchorTopPx.coerceIn(
            topSafePx,
            (bottomSafePx - estimatedNewH).coerceAtLeast(topSafePx),
        )
        val newOffsetYFraction = if (newFreeY > 0.5f) {
            ((clampedTopPx - topSafePx) / newFreeY).coerceIn(0f, 1f)
        } else {
            0f
        }

        return startLayout.copy(
            widthFraction = newWidthFraction,
            heightScale = newHeightScale,
            offsetYFraction = newOffsetYFraction,
        ).clampedForSplit()
    }
}

/**
 * Persisted layout sizing for large-screen docked (non-floating) split keyboard mode:
 * - `heightScale`: vertical key-height multiplier (`0.72f..1.35f`, default `1.0f`)
 * - `centerGapDp`: center split gap in dp (`16f..340f`, default `44f`); wider gap narrows each half
 *   for effortless thumb reach on unfolded foldables/tablets, narrower gap widens keys.
 */
data class DockedSplitLayout(
    val heightScale: Float = 1.0f,
    val centerGapDp: Float = 44f,
) {
    fun clamped(): DockedSplitLayout = copy(
        heightScale = heightScale.coerceIn(MIN_HEIGHT_SCALE, MAX_HEIGHT_SCALE),
        centerGapDp = centerGapDp.coerceIn(MIN_CENTER_GAP_DP, MAX_CENTER_GAP_DP),
    )

    /**
     * Dynamically clamp [centerGapDp] against the current screen width so each split half
     * always retains at least ~140dp of usable key width across fold/unfold and rotation.
     */
    fun resolveCenterGapDp(screenWidthDp: Int): Float {
        val dynamicMax = (screenWidthDp.toFloat() - MIN_COMBINED_HALVES_DP)
            .coerceAtLeast(MIN_CENTER_GAP_DP)
            .coerceAtMost(MAX_CENTER_GAP_DP)
        return centerGapDp.coerceIn(MIN_CENTER_GAP_DP, dynamicMax)
    }

    companion object {
        const val MIN_HEIGHT_SCALE = 0.72f
        const val MAX_HEIGHT_SCALE = 1.35f
        const val MIN_CENTER_GAP_DP = 16f
        const val MAX_CENTER_GAP_DP = 340f
        const val MIN_COMBINED_HALVES_DP = 296f
        val DEFAULT = DockedSplitLayout(heightScale = 1.0f, centerGapDp = 44f)
    }
}

enum class FuzzyPinyinOption(
    val id: String,
    val label: String,
    val isInitial: Boolean,
) {
    Z_ZH("z_zh", "z ↔ zh", true),
    C_CH("c_ch", "c ↔ ch", true),
    S_SH("s_sh", "s ↔ sh", true),
    L_N("l_n", "l ↔ n", true),
    F_H("f_h", "f ↔ h", true),
    R_L("r_l", "r ↔ l", true),
    AN_ANG("an_ang", "an ↔ ang", false),
    EN_ENG("en_eng", "en ↔ eng", false),
    IN_ING("in_ing", "in ↔ ing", false),
    IAN_IANG("ian_iang", "ian ↔ iang", false),
    UAN_UANG("uan_uang", "uan ↔ uang", false);

    companion object {
        private val validIds = entries.map { it.id }.toSet()

        fun normalize(raw: Collection<String>): Set<String> =
            raw.map { it.trim() }.filter { it in validIds }.toSet()

        fun parseCsv(csv: String?): Set<String> =
            if (csv.isNullOrBlank()) emptySet() else normalize(csv.split(','))

        fun toCsv(rules: Set<String>): String =
            entries.map { it.id }.filter { it in rules }.joinToString(",")
    }
}

data class VoidInputAndroidSettings(
    val showXiaoheHints: Boolean = true,
    val splitMode: SplitKeyboardMode = SplitKeyboardMode.AUTO,
    val floatingKeyboard: Boolean = false,
    val splitFloatingKeyboard: Boolean = true,
    /** When true on large/split postures in floating mode, renders as a single standalone floating card. */
    val splitFloatingAsSingle: Boolean = false,
    /** When true on compact phone postures in floating mode, renders as left/right split floating halves. */
    val compactFloatingAsSplit: Boolean = false,
    val hapticEnabled: Boolean = true,
    val autoPunctuation: Boolean = true,
    val autoSpaceCjkLatin: Boolean = true,
    /** Auto-capitalize sentence-initial English words and standalone `I` / `I'm` / `I've`. */
    val autoCapitalize: Boolean = true,
    /** Periodically pull read-only daily trending hotwords JSON over HTTPS (no user data uploaded). */
    val autoUpdateHotwords: Boolean = true,
    /** Record local JSONL correction log (`corrections.jsonl`) on user reselect/reconvert edits (opt-in, default off for Play Store privacy). */
    val logCorrections: Boolean = false,
    val openjevMode: String = VoidInputPrefs.OPENJEV_MODE_OFF,
    val localModelId: String = LocalModelManager.DEFAULT_MODEL_ID,
    val localModelPath: String = "",
    val openjevUrl: String = "",
    val openjevModel: String = "qwen2.5-0.5b",
    val inputScheme: String = "quanpin",
    /** Enabled Fuzzy Pinyin (模糊音) rule IDs (empty = disabled with 0 overhead). */
    val fuzzyPinyin: Set<String> = emptySet(),
    val voiceMode: String = VoidInputPrefs.VOICE_MODE_LOCAL,
    val voiceGeminiApiKey: String = "",
    val voiceGeminiModel: String = VoidInputPrefs.DEFAULT_VOICE_GEMINI_MODEL,
    val voiceGeminiBaseUrl: String = "",
    val voiceCachedModels: List<String> = emptyList(),
    val forceTouchCalibration: ForceTouchCalibration = ForceTouchCalibration.DEFAULT,
    val themeConfig: KeyboardThemeConfig = KeyboardThemeConfig.DEFAULT,
)

class VoidInputPrefs(context: Context) {
    private val appContext: Context = context.applicationContext
    private val prefs: SharedPreferences =
        appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun loadSettings(): VoidInputAndroidSettings {
        val openjevUrl = prefs.getString(KEY_OPENJEV_URL, "")?.trim().orEmpty()
        val savedMode = prefs.getString(KEY_OPENJEV_MODE, null)?.trim()
        val openjevMode = when (savedMode) {
            OPENJEV_MODE_LOCAL, OPENJEV_MODE_REMOTE, OPENJEV_MODE_OFF -> savedMode
            // Gracefully migrate legacy Tensor NPU installs to local GGUF (if downloaded) or Off.
            "npu" -> if (LocalModelManager.hasAnyDownloadedModel(appContext)) OPENJEV_MODE_LOCAL else OPENJEV_MODE_OFF
            else -> when {
                openjevUrl.isNotBlank() -> OPENJEV_MODE_REMOTE
                LocalModelManager.hasAnyDownloadedModel(appContext) -> OPENJEV_MODE_LOCAL
                else -> OPENJEV_MODE_OFF
            }
        }
        val localModelId = prefs.getString(KEY_LOCAL_MODEL_ID, LocalModelManager.DEFAULT_MODEL_ID)
            ?.trim()
            ?.ifEmpty { LocalModelManager.DEFAULT_MODEL_ID }
            ?: LocalModelManager.DEFAULT_MODEL_ID
        val localModelPath = prefs.getString(KEY_LOCAL_MODEL_PATH, "")?.trim().orEmpty()

        val voiceSavedMode = prefs.getString(KEY_VOICE_MODE, null)?.trim()
        val voiceMode = when (voiceSavedMode) {
            VOICE_MODE_LOCAL, VOICE_MODE_GEMINI_AUDIO, VOICE_MODE_RAW_ONLY -> voiceSavedMode
            "gemini_text" -> VOICE_MODE_GEMINI_AUDIO
            else -> VOICE_MODE_LOCAL
        }
        val storedApiKey = prefs.getString(KEY_VOICE_GEMINI_API_KEY, "")?.trim().orEmpty()
        val voiceGeminiApiKey = SecretStore.decrypt(storedApiKey)
        if (storedApiKey.isNotEmpty() && !SecretStore.isEncrypted(storedApiKey)) {
            val upgraded = SecretStore.encrypt(voiceGeminiApiKey)
            if (SecretStore.isEncrypted(upgraded)) {
                prefs.edit().putString(KEY_VOICE_GEMINI_API_KEY, upgraded).apply()
            }
        }
        val voiceGeminiModel = prefs.getString(KEY_VOICE_GEMINI_MODEL, DEFAULT_VOICE_GEMINI_MODEL)
            ?.trim()
            ?.ifEmpty { DEFAULT_VOICE_GEMINI_MODEL }
            ?: DEFAULT_VOICE_GEMINI_MODEL
        val voiceGeminiBaseUrl = prefs.getString(KEY_VOICE_GEMINI_BASE_URL, "")?.trim().orEmpty()
        val voiceCachedModels = prefs.getString(KEY_VOICE_CACHED_MODELS, "")
            ?.split(',')
            ?.map { it.trim() }
            ?.filter { it.isNotEmpty() }
            ?: emptyList()

        val savedCalVersion = prefs.getInt(KEY_FORCE_CAL_VERSION, 0)
        val savedRelease = prefs.getFloat(KEY_FORCE_RELEASE_RATIO, ForceTouchCalibration.DEFAULT_RELEASE_CONTRACT_RATIO)
        // Migrate legacy v1/v2 diameter-based calibrations cleanly to v3 2D-area + pressure defaults
        val forceTouchCalibration = if (savedCalVersion < CURRENT_FORCE_CAL_VERSION) {
            ForceTouchCalibration(
                pressDelta = ForceTouchCalibration.DEFAULT_PRESS_EXPAND_RATIO,
                releaseRatio = ForceTouchCalibration.DEFAULT_RELEASE_CONTRACT_RATIO,
                sensitivityScale = prefs.getFloat(KEY_FORCE_SENSITIVITY, 1.0f).coerceIn(0.65f, 1.45f),
                calibratedSamples = 0,
            )
        } else {
            ForceTouchCalibration(
                pressDelta = prefs.getFloat(KEY_FORCE_PRESS_DELTA, ForceTouchCalibration.DEFAULT_PRESS_EXPAND_RATIO)
                    .coerceIn(0.07f, 0.30f),
                releaseRatio = savedRelease.coerceIn(0.065f, 0.30f),
                sensitivityScale = prefs.getFloat(KEY_FORCE_SENSITIVITY, 1.0f).coerceIn(0.65f, 1.45f),
                calibratedSamples = prefs.getInt(KEY_FORCE_SAMPLES, 0).coerceAtLeast(0),
                glideReference = prefs.getFloat(KEY_FORCE_GLIDE_REF, 0.05f),
                pressReference = prefs.getFloat(KEY_FORCE_PRESS_REF, 0.24f),
            )
        }

        val themeConfig = KeyboardThemeConfig(
            mode = ThemeMode.fromId(prefs.getString(KEY_THEME_MODE, ThemeMode.SYSTEM.id)),
            preset = KeyboardThemePreset.fromId(prefs.getString(KEY_THEME_PRESET, KeyboardThemePreset.DEFAULT.id)),
            accentOverrideArgb = prefs.getInt(KEY_THEME_ACCENT_ARGB, 0),
            customBgArgb = prefs.getInt(KEY_THEME_CUSTOM_BG_ARGB, 0),
            customKeyArgb = prefs.getInt(KEY_THEME_CUSTOM_KEY_ARGB, 0),
        )

        return VoidInputAndroidSettings(
            showXiaoheHints = prefs.getBoolean(KEY_XIAOHE_HINTS, true),
            splitMode = SplitKeyboardMode.fromKey(prefs.getString(KEY_SPLIT_MODE, "auto")),
            floatingKeyboard = prefs.getBoolean(KEY_FLOATING_KEYBOARD, false),
            splitFloatingKeyboard = prefs.getBoolean(KEY_SPLIT_FLOATING_KEYBOARD, true),
            splitFloatingAsSingle = prefs.getBoolean(KEY_SPLIT_FLOATING_AS_SINGLE, false),
            compactFloatingAsSplit = prefs.getBoolean(KEY_COMPACT_FLOATING_AS_SPLIT, false),
            hapticEnabled = prefs.getBoolean(KEY_HAPTIC, true),
            autoPunctuation = prefs.getBoolean(KEY_AUTO_PUNCT, true),
            autoSpaceCjkLatin = prefs.getBoolean(KEY_AUTO_SPACE, true),
            autoCapitalize = prefs.getBoolean(KEY_AUTO_CAP, true),
            autoUpdateHotwords = prefs.getBoolean(KEY_AUTO_UPDATE_HOTWORDS, true),
            logCorrections = prefs.getBoolean(KEY_LOG_CORRECTIONS, false),
            openjevMode = openjevMode,
            localModelId = localModelId,
            localModelPath = localModelPath,
            openjevUrl = openjevUrl,
            openjevModel = prefs.getString(KEY_OPENJEV_MODEL, "qwen2.5-0.5b")?.trim()
                ?.ifEmpty { "qwen2.5-0.5b" } ?: "qwen2.5-0.5b",
            inputScheme = prefs.getString(KEY_INPUT_SCHEME, "quanpin") ?: "quanpin",
            fuzzyPinyin = FuzzyPinyinOption.parseCsv(prefs.getString(KEY_FUZZY_PINYIN, "")),
            voiceMode = voiceMode,
            voiceGeminiApiKey = voiceGeminiApiKey,
            voiceGeminiModel = voiceGeminiModel,
            voiceGeminiBaseUrl = voiceGeminiBaseUrl,
            voiceCachedModels = voiceCachedModels,
            forceTouchCalibration = forceTouchCalibration,
            themeConfig = themeConfig,
        )
    }

    fun saveSettings(settings: VoidInputAndroidSettings) {
        val normalizedMode = when (settings.openjevMode) {
            OPENJEV_MODE_LOCAL, OPENJEV_MODE_REMOTE, OPENJEV_MODE_OFF -> settings.openjevMode
            else -> OPENJEV_MODE_OFF
        }
        val normalizedVoiceMode = when (settings.voiceMode) {
            VOICE_MODE_LOCAL, VOICE_MODE_GEMINI_AUDIO, VOICE_MODE_RAW_ONLY -> settings.voiceMode
            "gemini_text" -> VOICE_MODE_GEMINI_AUDIO
            else -> VOICE_MODE_LOCAL
        }
        prefs.edit()
            .putBoolean(KEY_XIAOHE_HINTS, settings.showXiaoheHints)
            .putString(KEY_SPLIT_MODE, settings.splitMode.key)
            .putBoolean(KEY_FLOATING_KEYBOARD, settings.floatingKeyboard)
            .putBoolean(KEY_SPLIT_FLOATING_KEYBOARD, settings.splitFloatingKeyboard)
            .putBoolean(KEY_SPLIT_FLOATING_AS_SINGLE, settings.splitFloatingAsSingle)
            .putBoolean(KEY_COMPACT_FLOATING_AS_SPLIT, settings.compactFloatingAsSplit)
            .putBoolean(KEY_HAPTIC, settings.hapticEnabled)
            .putBoolean(KEY_AUTO_PUNCT, settings.autoPunctuation)
            .putBoolean(KEY_AUTO_SPACE, settings.autoSpaceCjkLatin)
            .putBoolean(KEY_AUTO_CAP, settings.autoCapitalize)
            .putBoolean(KEY_AUTO_UPDATE_HOTWORDS, settings.autoUpdateHotwords)
            .putBoolean(KEY_LOG_CORRECTIONS, settings.logCorrections)
            .putString(KEY_OPENJEV_MODE, normalizedMode)
            .putString(
                KEY_LOCAL_MODEL_ID,
                settings.localModelId.trim().ifEmpty { LocalModelManager.DEFAULT_MODEL_ID }
            )
            .putString(KEY_LOCAL_MODEL_PATH, settings.localModelPath.trim())
            .putString(KEY_OPENJEV_URL, settings.openjevUrl.trim())
            .putString(KEY_OPENJEV_MODEL, settings.openjevModel.trim().ifEmpty { "qwen2.5-0.5b" })
            .putString(KEY_INPUT_SCHEME, settings.inputScheme)
            .putString(KEY_FUZZY_PINYIN, FuzzyPinyinOption.toCsv(settings.fuzzyPinyin))
            .putString(KEY_VOICE_MODE, normalizedVoiceMode)
            .putString(KEY_VOICE_GEMINI_API_KEY, SecretStore.encrypt(settings.voiceGeminiApiKey.trim()))
            .putString(
                KEY_VOICE_GEMINI_MODEL,
                settings.voiceGeminiModel.trim().ifEmpty { DEFAULT_VOICE_GEMINI_MODEL }
            )
            .putString(KEY_VOICE_GEMINI_BASE_URL, settings.voiceGeminiBaseUrl.trim())
            .putString(
                KEY_VOICE_CACHED_MODELS,
                settings.voiceCachedModels.map { it.trim() }.filter { it.isNotEmpty() }.distinct().joinToString(",")
            )
            .putInt(KEY_FORCE_CAL_VERSION, CURRENT_FORCE_CAL_VERSION)
            .putFloat(KEY_FORCE_PRESS_DELTA, settings.forceTouchCalibration.pressDelta)
            .putFloat(KEY_FORCE_RELEASE_RATIO, settings.forceTouchCalibration.releaseRatio)
            .putFloat(KEY_FORCE_SENSITIVITY, settings.forceTouchCalibration.sensitivityScale)
            .putInt(KEY_FORCE_SAMPLES, settings.forceTouchCalibration.calibratedSamples)
            .putFloat(KEY_FORCE_GLIDE_REF, settings.forceTouchCalibration.glideReference)
            .putFloat(KEY_FORCE_PRESS_REF, settings.forceTouchCalibration.pressReference)
            .putString(KEY_THEME_MODE, settings.themeConfig.mode.id)
            .putString(KEY_THEME_PRESET, settings.themeConfig.preset.id)
            .putInt(KEY_THEME_ACCENT_ARGB, settings.themeConfig.accentOverrideArgb)
            .putInt(KEY_THEME_CUSTOM_BG_ARGB, settings.themeConfig.customBgArgb)
            .putInt(KEY_THEME_CUSTOM_KEY_ARGB, settings.themeConfig.customKeyArgb)
            .apply()
    }

    fun isOnboardingCompleted(): Boolean =
        prefs.getBoolean(KEY_ONBOARDING_COMPLETED, false)

    fun setOnboardingCompleted(completed: Boolean) {
        prefs.edit().putBoolean(KEY_ONBOARDING_COMPLETED, completed).apply()
    }

    fun setFloatingKeyboard(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_FLOATING_KEYBOARD, enabled).apply()
    }

    fun setSplitFloatingKeyboard(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_SPLIT_FLOATING_KEYBOARD, enabled).apply()
    }

    fun setSplitFloatingAsSingle(asSingle: Boolean) {
        prefs.edit().putBoolean(KEY_SPLIT_FLOATING_AS_SINGLE, asSingle).apply()
    }

    fun setCompactFloatingAsSplit(asSplit: Boolean) {
        prefs.edit().putBoolean(KEY_COMPACT_FLOATING_AS_SPLIT, asSplit).apply()
    }

    fun hasSavedFloatingLayout(isSplit: Boolean): Boolean {
        val prefix = if (isSplit) KEY_FLOAT_SPLIT_PREFIX else KEY_FLOAT_COMPACT_PREFIX
        return prefs.contains("${prefix}w")
    }

    fun loadFloatingLayout(isSplit: Boolean): FloatingKeyboardLayout {
        val def = if (isSplit) FloatingKeyboardLayout.DEFAULT_SPLIT else FloatingKeyboardLayout.DEFAULT_COMPACT
        val prefix = if (isSplit) KEY_FLOAT_SPLIT_PREFIX else KEY_FLOAT_COMPACT_PREFIX
        val raw = FloatingKeyboardLayout(
            widthFraction = prefs.getFloat("${prefix}w", def.widthFraction),
            heightScale = prefs.getFloat("${prefix}h", def.heightScale),
            offsetXFraction = prefs.getFloat("${prefix}x", def.offsetXFraction),
            offsetYFraction = prefs.getFloat("${prefix}y", def.offsetYFraction),
        )
        return if (isSplit) raw.clampedForSplit() else raw.clamped()
    }

    fun saveFloatingLayout(isSplit: Boolean, layout: FloatingKeyboardLayout) {
        val clamped = if (isSplit) layout.clampedForSplit() else layout.clamped()
        val prefix = if (isSplit) KEY_FLOAT_SPLIT_PREFIX else KEY_FLOAT_COMPACT_PREFIX
        prefs.edit()
            .putFloat("${prefix}w", clamped.widthFraction)
            .putFloat("${prefix}h", clamped.heightScale)
            .putFloat("${prefix}x", clamped.offsetXFraction)
            .putFloat("${prefix}y", clamped.offsetYFraction)
            .apply()
    }

    fun loadDockedSplitLayout(): DockedSplitLayout {
        val raw = DockedSplitLayout(
            heightScale = prefs.getFloat("${KEY_DOCKED_SPLIT_PREFIX}h", DockedSplitLayout.DEFAULT.heightScale),
            centerGapDp = prefs.getFloat("${KEY_DOCKED_SPLIT_PREFIX}gap", DockedSplitLayout.DEFAULT.centerGapDp),
        )
        return raw.clamped()
    }

    fun saveDockedSplitLayout(layout: DockedSplitLayout) {
        val clamped = layout.clamped()
        prefs.edit()
            .putFloat("${KEY_DOCKED_SPLIT_PREFIX}h", clamped.heightScale)
            .putFloat("${KEY_DOCKED_SPLIT_PREFIX}gap", clamped.centerGapDp)
            .apply()
    }

    fun isAppActive(packageName: String?): Boolean {
        if (packageName.isNullOrBlank()) return true
        return prefs.getBoolean("$APP_STATE_PREFIX$packageName", true)
    }

    fun setAppActive(packageName: String?, active: Boolean) {
        if (packageName.isNullOrBlank()) return
        prefs.edit().putBoolean("$APP_STATE_PREFIX$packageName", active).apply()
    }

    fun loadUserLexiconJson(): String? = prefs.getString(KEY_USER_LEXICON, null)

    fun saveUserLexiconJson(json: String) {
        prefs.edit().putString(KEY_USER_LEXICON, json).apply()
    }

    fun loadSpatialOffsetsJson(isSplit: Boolean): String? =
        prefs.getString(if (isSplit) KEY_SPATIAL_SPLIT else KEY_SPATIAL_COMPACT, null)

    fun saveSpatialOffsetsJson(isSplit: Boolean, json: String) {
        prefs.edit()
            .putString(if (isSplit) KEY_SPATIAL_SPLIT else KEY_SPATIAL_COMPACT, json)
            .apply()
    }

    fun notifyHotwordsUpdated(epochMs: Long = System.currentTimeMillis()) {
        prefs.edit().putLong(KEY_HOTWORDS_REV, epochMs).apply()
    }

    fun registerChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener) {
        prefs.registerOnSharedPreferenceChangeListener(listener)
    }

    fun unregisterChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener) {
        prefs.unregisterOnSharedPreferenceChangeListener(listener)
    }

    companion object {
        const val OPENJEV_MODE_LOCAL = "local"
        const val OPENJEV_MODE_REMOTE = "remote"
        const val OPENJEV_MODE_OFF = "off"

        const val VOICE_MODE_LOCAL = "local"
        const val VOICE_MODE_GEMINI_AUDIO = "gemini_audio"
        const val VOICE_MODE_RAW_ONLY = "raw_only"
        const val DEFAULT_VOICE_GEMINI_MODEL = "gemini-2.5-flash-lite"

        private const val PREFS_NAME = "voidinput_android_prefs"
        private const val KEY_XIAOHE_HINTS = "show_xiaohe_hints"
        private const val KEY_SPLIT_MODE = "split_mode"
        private const val KEY_FLOATING_KEYBOARD = "floating_keyboard"
        private const val KEY_SPLIT_FLOATING_KEYBOARD = "split_floating_keyboard"
        private const val KEY_SPLIT_FLOATING_AS_SINGLE = "split_floating_as_single"
        private const val KEY_COMPACT_FLOATING_AS_SPLIT = "compact_floating_as_split"
        private const val KEY_FLOAT_COMPACT_PREFIX = "float_compact_"
        private const val KEY_FLOAT_SPLIT_PREFIX = "float_split_v2_"
        private const val KEY_DOCKED_SPLIT_PREFIX = "docked_split_v1_"
        private const val KEY_HAPTIC = "haptic_enabled"
        private const val KEY_AUTO_PUNCT = "auto_punctuation"
        private const val KEY_AUTO_SPACE = "auto_space_cjk_latin"
        private const val KEY_AUTO_CAP = "auto_capitalize_english"
        private const val KEY_AUTO_UPDATE_HOTWORDS = "auto_update_hotwords"
        private const val KEY_HOTWORDS_REV = "hotwords_sync_rev"
        private const val KEY_LOG_CORRECTIONS = "log_corrections"
        private const val KEY_OPENJEV_MODE = "openjev_mode"
        private const val KEY_LOCAL_MODEL_ID = "local_model_id"
        private const val KEY_LOCAL_MODEL_PATH = "local_model_path"
        private const val KEY_OPENJEV_URL = "openjev_url"
        private const val KEY_OPENJEV_MODEL = "openjev_model"
        private const val KEY_INPUT_SCHEME = "input_scheme"
        private const val KEY_FUZZY_PINYIN = "fuzzy_pinyin"
        private const val KEY_VOICE_MODE = "voice_mode"
        private const val KEY_VOICE_GEMINI_API_KEY = "voice_gemini_api_key"
        private const val KEY_VOICE_GEMINI_MODEL = "voice_gemini_model"
        private const val KEY_VOICE_GEMINI_BASE_URL = "voice_gemini_base_url"
        private const val KEY_VOICE_CACHED_MODELS = "voice_cached_models"
        private const val CURRENT_FORCE_CAL_VERSION = 3
        private const val KEY_FORCE_CAL_VERSION = "force_touch_cal_version"
        private const val KEY_FORCE_PRESS_DELTA = "force_touch_press_delta"
        private const val KEY_FORCE_RELEASE_RATIO = "force_touch_release_ratio"
        private const val KEY_FORCE_SENSITIVITY = "force_touch_sensitivity"
        private const val KEY_FORCE_SAMPLES = "force_touch_samples"
        private const val KEY_FORCE_GLIDE_REF = "force_touch_glide_ref"
        private const val KEY_FORCE_PRESS_REF = "force_touch_press_ref"
        private const val KEY_USER_LEXICON = "user_lexicon_json"
        private const val KEY_SPATIAL_COMPACT = "spatial_offsets_compact_json"
        private const val KEY_SPATIAL_SPLIT = "spatial_offsets_split_json"
        private const val KEY_THEME_MODE = "theme_mode"
        private const val KEY_THEME_PRESET = "theme_preset"
        private const val KEY_THEME_ACCENT_ARGB = "theme_accent_argb"
        private const val KEY_THEME_CUSTOM_BG_ARGB = "theme_custom_bg_argb"
        private const val KEY_THEME_CUSTOM_KEY_ARGB = "theme_custom_key_argb"
        private const val KEY_ONBOARDING_COMPLETED = "onboarding_completed_v1"
        private const val APP_STATE_PREFIX = "app_active_"
    }
}

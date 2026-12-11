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

data class VoidInputAndroidSettings(
    val showXiaoheHints: Boolean = true,
    val splitMode: SplitKeyboardMode = SplitKeyboardMode.AUTO,
    val hapticEnabled: Boolean = true,
    val autoPunctuation: Boolean = true,
    val autoSpaceCjkLatin: Boolean = true,
    val openjevUrl: String = "",
    val openjevModel: String = "qwen2.5-0.5b",
    val inputScheme: String = "xiaohe",
)

class VoidInputPrefs(context: Context) {
    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun loadSettings(): VoidInputAndroidSettings {
        return VoidInputAndroidSettings(
            showXiaoheHints = prefs.getBoolean(KEY_XIAOHE_HINTS, true),
            splitMode = SplitKeyboardMode.fromKey(prefs.getString(KEY_SPLIT_MODE, "auto")),
            hapticEnabled = prefs.getBoolean(KEY_HAPTIC, true),
            autoPunctuation = prefs.getBoolean(KEY_AUTO_PUNCT, true),
            autoSpaceCjkLatin = prefs.getBoolean(KEY_AUTO_SPACE, true),
            openjevUrl = prefs.getString(KEY_OPENJEV_URL, "")?.trim().orEmpty(),
            openjevModel = prefs.getString(KEY_OPENJEV_MODEL, "qwen2.5-0.5b")?.trim()
                ?.ifEmpty { "qwen2.5-0.5b" } ?: "qwen2.5-0.5b",
            inputScheme = prefs.getString(KEY_INPUT_SCHEME, "xiaohe") ?: "xiaohe",
        )
    }

    fun saveSettings(settings: VoidInputAndroidSettings) {
        prefs.edit()
            .putBoolean(KEY_XIAOHE_HINTS, settings.showXiaoheHints)
            .putString(KEY_SPLIT_MODE, settings.splitMode.key)
            .putBoolean(KEY_HAPTIC, settings.hapticEnabled)
            .putBoolean(KEY_AUTO_PUNCT, settings.autoPunctuation)
            .putBoolean(KEY_AUTO_SPACE, settings.autoSpaceCjkLatin)
            .putString(KEY_OPENJEV_URL, settings.openjevUrl.trim())
            .putString(KEY_OPENJEV_MODEL, settings.openjevModel.trim().ifEmpty { "qwen2.5-0.5b" })
            .putString(KEY_INPUT_SCHEME, settings.inputScheme)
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

    companion object {
        private const val PREFS_NAME = "voidinput_android_prefs"
        private const val KEY_XIAOHE_HINTS = "show_xiaohe_hints"
        private const val KEY_SPLIT_MODE = "split_mode"
        private const val KEY_HAPTIC = "haptic_enabled"
        private const val KEY_AUTO_PUNCT = "auto_punctuation"
        private const val KEY_AUTO_SPACE = "auto_space_cjk_latin"
        private const val KEY_OPENJEV_URL = "openjev_url"
        private const val KEY_OPENJEV_MODEL = "openjev_model"
        private const val KEY_INPUT_SCHEME = "input_scheme"
        private const val KEY_USER_LEXICON = "user_lexicon_json"
        private const val KEY_SPATIAL_COMPACT = "spatial_offsets_compact_json"
        private const val KEY_SPATIAL_SPLIT = "spatial_offsets_split_json"
        private const val APP_STATE_PREFIX = "app_active_"
    }
}

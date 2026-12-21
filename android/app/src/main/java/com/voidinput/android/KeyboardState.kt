package com.voidinput.android

import android.text.InputType
import android.view.inputmethod.EditorInfo

enum class ActivationMode {
    ACTIVE,
    INACTIVE,
    BYPASSED,
}

enum class KeyboardLayer {
    ALPHA,
    SYMBOLS,
    SYMBOLS_EXT,
}

enum class EnterAction(val label: String) {
    NEWLINE("换行"),
    SEARCH("搜索"),
    SEND("发送"),
    GO("前往"),
    NEXT("下一项"),
    DONE("完成"),
}

data class ReselectCandidateUi(
    val index: Int,
    val text: String,
    val replacementText: String = text,
    val kind: String,
    val isCurrent: Boolean,
    val priority: Float = 1f,
    val groupId: String = if (kind == "en" || kind == "raw") "en" else "zh",
    val groupLabel: String = if (kind == "en" || kind == "raw") "EN" else "中",
    val groupWeight: Float = 1f,
)

enum class ShuangpinSchemeOption(
    val id: String,
    val displayName: String,
    val shortName: String,
    val usesSemicolon: Boolean = false,
) {
    QUANPIN("quanpin", "全拼", "全拼"),
    XIAOHE("xiaohe", "小鹤双拼", "小鹤"),
    ZRM("zrm", "自然码", "自然"),
    MICROSOFT("microsoft", "微软双拼", "微软", usesSemicolon = true),
    SOGOU("sogou", "搜狗双拼", "搜狗", usesSemicolon = true),
    ABC("abc", "智能ABC", "ABC"),
    ZIGUANG("ziguang", "紫光双拼", "紫光", usesSemicolon = true),
    JIAJIA("jiajia", "拼音加加", "加加");

    val isQuanpin: Boolean
        get() = this == QUANPIN

    companion object {
        fun fromId(raw: String?): ShuangpinSchemeOption =
            entries.firstOrNull { it.id == raw } ?: XIAOHE
    }
}

val DEFAULT_XIAOHE_HINTS: Map<String, String> = mapOf(
    "q" to "iu", "w" to "ei", "e" to "e", "r" to "uan", "t" to "ue",
    "y" to "un", "u" to "sh", "i" to "ch", "o" to "uo", "p" to "ie",
    "a" to "a", "s" to "ong", "d" to "ai", "f" to "en", "g" to "eng",
    "h" to "ang", "j" to "an", "k" to "ing", "l" to "iang",
    "z" to "ou", "x" to "ia/ua", "c" to "ao", "v" to "zh/ui", "b" to "in",
    "n" to "iao", "m" to "ian",
)

data class KeyboardUiState(
    val mode: ActivationMode = ActivationMode.ACTIVE,
    val layer: KeyboardLayer = KeyboardLayer.ALPHA,
    val shiftOnce: Boolean = false,
    val ghostKey: String = "",
    val composingText: String = "",
    val hasActiveClause: Boolean = false,
    val hasUncertain: Boolean = false,
    val reselectActive: Boolean = false,
    val reselectCenterText: String = "",
    val reselectOptions: List<ReselectCandidateUi> = emptyList(),
    val wholeSpanEnIndex: Int? = null,
    val wholeSpanEnText: String? = null,
    val wholeSpanAltEnIndex: Int? = null,
    val wholeSpanAltEnText: String? = null,
    val hoveredCandidateIndex: Int? = null,
    val honeycombAnchorX: Float? = null,
    val honeycombAnchorY: Float? = null,
    val trackpadActive: Boolean = false,
    val trackpadMode: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR,
    val trackpadSelectionAnchorAbs: Int? = null,
    val trackpadSelectionFocusAbs: Int? = null,
    val liveCursorX: Float? = null,
    val liveCursorY: Float? = null,
    val trackpadCursorX: Float? = null,
    val trackpadCursorY: Float? = null,
    val trackpadTextLayout: TrackpadTextLayout? = null,
    val postTrackpadArmed: Boolean = false,
    val trackpadCatcherX: Float? = null,
    val trackpadCatcherY: Float? = null,
    val cursorCatcherX: Float? = null,
    val cursorCatcherY: Float? = null,
    val cursorCatcherLabel: String = "",
    val cursorCatcherLineHeightPx: Float = 0f,
    /** True when the host editor does not supply valid CursorAnchorInfo caret coordinates (e.g. Antigravity WebView/PWA). */
    val fallbackCandidateMode: Boolean = false,
    val fallbackStripActive: Boolean = false,
    val fallbackStripCenterText: String = "",
    val fallbackStripOptions: List<ReselectCandidateUi> = emptyList(),
    val fallbackWholeSpanEnIndex: Int? = null,
    val fallbackWholeSpanEnText: String? = null,
    val fallbackWholeSpanAltEnIndex: Int? = null,
    val fallbackWholeSpanAltEnText: String? = null,
    val fallbackStripGeneration: Int = 0,
    val enterAction: EnterAction = EnterAction.NEWLINE,
    val showXiaoheHints: Boolean = true,
    val schemeShortName: String = "小鹤",
    val usesSemicolon: Boolean = false,
    val keyHints: Map<String, String> = DEFAULT_XIAOHE_HINTS,
    val splitMode: SplitKeyboardMode = SplitKeyboardMode.AUTO,
    val floatingKeyboard: Boolean = false,
    val splitFloatingKeyboard: Boolean = true,
    val floatingCompactLayout: FloatingKeyboardLayout = FloatingKeyboardLayout.DEFAULT_COMPACT,
    val floatingSplitLayout: FloatingKeyboardLayout = FloatingKeyboardLayout.DEFAULT_SPLIT,
    val dockedSplitLayout: DockedSplitLayout = DockedSplitLayout.DEFAULT,
    val isManipulatingFloatingKeyboard: Boolean = false,
    val engineReady: Boolean = false,
    val openjevConnected: Boolean = false,
)

object EditorInfoClassifier {
    private val TERMINAL_PACKAGES = setOf(
        "com.termux",
        "jackpal.androidterm",
        "com.sonelli.juicessh",
        "com.server.auditor.ssh.client",
    )

    fun shouldAutoBypass(inputType: Int, packageName: String?): Boolean {
        if (packageName != null && packageName in TERMINAL_PACKAGES) {
            return true
        }
        val klass = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION

        if (klass == InputType.TYPE_CLASS_NUMBER ||
            klass == InputType.TYPE_CLASS_PHONE ||
            klass == InputType.TYPE_CLASS_DATETIME
        ) {
            return true
        }

        if (klass == InputType.TYPE_CLASS_TEXT) {
            return when (variation) {
                InputType.TYPE_TEXT_VARIATION_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
                InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
                InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS,
                InputType.TYPE_TEXT_VARIATION_URI -> true
                else -> false
            }
        }
        return false
    }

    fun resolveEnterAction(imeOptions: Int, inputType: Int): EnterAction {
        val noEnterAction = (imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        val isMultiLine = (inputType and InputType.TYPE_TEXT_FLAG_MULTI_LINE) != 0
        if (noEnterAction && isMultiLine) {
            return EnterAction.NEWLINE
        }
        return when (imeOptions and EditorInfo.IME_MASK_ACTION) {
            EditorInfo.IME_ACTION_SEARCH -> EnterAction.SEARCH
            EditorInfo.IME_ACTION_SEND -> EnterAction.SEND
            EditorInfo.IME_ACTION_GO -> EnterAction.GO
            EditorInfo.IME_ACTION_NEXT -> EnterAction.NEXT
            EditorInfo.IME_ACTION_DONE -> EnterAction.DONE
            else -> EnterAction.NEWLINE
        }
    }
}

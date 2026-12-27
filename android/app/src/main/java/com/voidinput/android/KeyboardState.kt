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
    val trackpadRangeAnchorWindowX: Float? = null,
    val trackpadRangeAnchorWindowY: Float? = null,
    /** True when the host editor currently has a non-empty text selection -> switches keyboard to Selection Edit Mode */
    val hasTextSelection: Boolean = false,
    val selectedCharCount: Int = 0,
    val liveCursorX: Float? = null,
    val liveCursorY: Float? = null,
    val trackpadCursorX: Float? = null,
    val trackpadCursorY: Float? = null,
    val trackpadTextLayout: TrackpadTextLayout? = null,
    val cursorCatcherX: Float? = null,
    val cursorCatcherY: Float? = null,
    val cursorCatcherLabel: String = "",
    val cursorCatcherLeftLabel: String = "",
    val cursorCatcherRightLabel: String = "",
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
    val splitFloatingAsSingle: Boolean = false,
    val compactFloatingAsSplit: Boolean = false,
    val floatingCompactLayout: FloatingKeyboardLayout = FloatingKeyboardLayout.DEFAULT_COMPACT,
    val floatingSplitLayout: FloatingKeyboardLayout = FloatingKeyboardLayout.DEFAULT_SPLIT,
    val dockedSplitLayout: DockedSplitLayout = DockedSplitLayout.DEFAULT,
    val isManipulatingFloatingKeyboard: Boolean = false,
    val engineReady: Boolean = false,
    val openjevConnected: Boolean = false,
    /** Effective haptic state after factoring in system Do Not Disturb / Bedtime Sleep Mode */
    val effectiveHapticEnabled: Boolean = true,
    /** Trackpad & Force Touch tactile confirmation stays active even in DND / Sleep Mode. */
    val trackpadHapticEnabled: Boolean = true,
    /** Personalized Force Touch trackpad hysteresis calibration */
    val forceTouchCalibration: ForceTouchCalibration = ForceTouchCalibration.DEFAULT,
    /** Built-in rambling voice dictation overlay state (unified across Push-to-Talk & Hands-Free) */
    val voiceStage: VoiceDictationStage = VoiceDictationStage.IDLE,
    val voiceCancelHovered: Boolean = false,
    val voiceTranscript: String = "",
    val voiceAudioLevel: Float = 0f,
    val voiceNanoReady: Boolean = false,
    val voiceStatusHint: String = "",
    /** Customizable keyboard theme & Light/Dark appearance mode (default follows system) */
    val themeConfig: KeyboardThemeConfig = KeyboardThemeConfig.DEFAULT,
    /** Live Android system night-mode flag updated via onConfigurationChanged / onStartInputView */
    val systemDarkTheme: Boolean? = null,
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

/**
 * Pure state machine governing chorded hold-and-tap AND single-finger hold-and-glide
 * for Shift (`⇧`) and Symbol layer toggles (`?123` / `=\<`).
 *
 * Why: Enables iOS/Gboard-grade rapid uppercase & symbol entry without breaking standard taps:
 * - Press DOWN on Shift / `?123` / `=\<` switches the keyboard immediately to the target layer.
 * - Another finger tapping letter/symbol keys commits uppercase/symbols while keeping the hold
 *   layer active (`usedChord = true`); releasing the modifier snaps straight back to ALPHA/lowercase.
 * - Dragging the modifier finger directly onto a target key and lifting up commits that key
 *   (`committedByGlide = true`) and snaps straight back to ALPHA/lowercase.
 * - A quick tap without chord or slide preserves standard toggle semantics (`OFF <-> ON`,
 *   `ALPHA <-> SYMBOLS`, `SYMBOLS <-> SYMBOLS_EXT`).
 */
class ModifierHoldStateMachine {
    var isShiftHeld: Boolean = false
        private set
    private var shiftPreState: Boolean = false
    private var shiftUsedChord: Boolean = false

    var isMainLayerHeld: Boolean = false
        private set
    private var mainLayerReturnTo: KeyboardLayer = KeyboardLayer.ALPHA
    private var mainLayerTarget: KeyboardLayer = KeyboardLayer.SYMBOLS
    private var mainLayerUsedChord: Boolean = false

    var isPageLayerHeld: Boolean = false
        private set
    private var pageLayerReturnTo: KeyboardLayer = KeyboardLayer.SYMBOLS
    private var pageLayerTarget: KeyboardLayer = KeyboardLayer.SYMBOLS_EXT
    private var pageLayerUsedChord: Boolean = false

    /** True while EITHER the main `?123` key OR the secondary `=\<` page key is physically held. */
    val isLayerHeld: Boolean
        get() = isMainLayerHeld || isPageLayerHeld

    fun reset() {
        isShiftHeld = false
        shiftPreState = false
        shiftUsedChord = false
        isMainLayerHeld = false
        mainLayerReturnTo = KeyboardLayer.ALPHA
        mainLayerTarget = KeyboardLayer.SYMBOLS
        mainLayerUsedChord = false
        isPageLayerHeld = false
        pageLayerReturnTo = KeyboardLayer.SYMBOLS
        pageLayerTarget = KeyboardLayer.SYMBOLS_EXT
        pageLayerUsedChord = false
    }

    /** Called immediately on finger DOWN on Shift. Returns the next `shiftOnce` value (`true`). */
    fun onShiftHoldStart(currentShift: Boolean): Boolean {
        isShiftHeld = true
        shiftPreState = currentShift
        shiftUsedChord = false
        return true
    }

    /**
     * Called when a letter (or swipe word) is committed.
     * Returns `true` if Shift is physically held and should stay active for further chorded letters.
     */
    fun onLetterCommitted(): Boolean {
        if (!isShiftHeld) return false
        shiftUsedChord = true
        return true
    }

    /**
     * Called when the Shift pointer lifts UP (or is cancelled).
     * Returns the resulting `shiftOnce` state.
     */
    fun onShiftHoldEnd(
        currentShift: Boolean,
        committedByGlide: Boolean,
        slidOutside: Boolean,
    ): Boolean {
        if (!isShiftHeld) return currentShift
        val wasChord = shiftUsedChord
        val pre = shiftPreState
        isShiftHeld = false
        shiftUsedChord = false
        return when {
            committedByGlide || wasChord -> false
            slidOutside -> pre
            else -> !pre
        }
    }

    /**
     * Called immediately on finger DOWN on `?123` (from ALPHA).
     * Returns the layer to display immediately while held.
     */
    fun onLayerHoldStart(currentLayer: KeyboardLayer, targetLayer: KeyboardLayer): KeyboardLayer {
        isMainLayerHeld = true
        mainLayerReturnTo = currentLayer
        mainLayerTarget = targetLayer
        mainLayerUsedChord = false
        return targetLayer
    }

    /**
     * Called immediately on finger DOWN on `=\<` (from SYMBOLS -> SYMBOLS_EXT).
     * Never clobbers an active `?123` main-layer hold: if `?123` is already held by another finger,
     * switches pages while keeping `isMainLayerHeld = true` intact until `?123` itself is released!
     */
    fun onPageHoldStart(currentLayer: KeyboardLayer, targetLayer: KeyboardLayer): KeyboardLayer {
        isPageLayerHeld = true
        pageLayerReturnTo = currentLayer
        pageLayerTarget = targetLayer
        pageLayerUsedChord = false
        return targetLayer
    }

    /** Called when any symbol/digit/punctuation is committed while a symbol layer key is held. */
    fun onSymbolCommitted(): Boolean {
        if (!isLayerHeld) return false
        if (isMainLayerHeld) mainLayerUsedChord = true
        if (isPageLayerHeld) pageLayerUsedChord = true
        return true
    }

    /**
     * Called when the `?123` pointer lifts UP (or is cancelled).
     * Returns the resulting `KeyboardLayer`.
     *
     * When [stayedOnPageToggle] is true (user held `?123`, slid onto `=\<` to switch to Page 2,
     * and lifted right there without sliding to a symbol), stays on [currentLayer] (`SYMBOLS_EXT`).
     */
    fun onLayerHoldEnd(
        currentLayer: KeyboardLayer,
        committedByGlide: Boolean,
        slidOutside: Boolean,
        stayedOnPageToggle: Boolean = false,
    ): KeyboardLayer {
        if (!isMainLayerHeld) return currentLayer
        val wasChord = mainLayerUsedChord
        val returnTo = mainLayerReturnTo
        val target = mainLayerTarget
        isMainLayerHeld = false
        mainLayerUsedChord = false
        return when {
            committedByGlide || wasChord -> returnTo
            stayedOnPageToggle -> currentLayer
            slidOutside -> returnTo
            else -> target
        }
    }

    /**
     * Called when the `=\<` page-toggle pointer lifts UP (or is cancelled).
     * If `?123` is still physically held by the other hand, NEVER clears `isMainLayerHeld`!
     */
    fun onPageHoldEnd(
        currentLayer: KeyboardLayer,
        committedByGlide: Boolean,
        slidOutside: Boolean,
    ): KeyboardLayer {
        if (!isPageLayerHeld) return currentLayer
        val wasChord = pageLayerUsedChord
        val returnTo = pageLayerReturnTo
        val target = pageLayerTarget
        isPageLayerHeld = false
        pageLayerUsedChord = false
        return when {
            committedByGlide || wasChord -> returnTo
            slidOutside -> returnTo
            else -> target
        }
    }
}

/**
 * Pure helper for adjusting either the LEFT (`selectionStart`) or RIGHT (`selectionEnd`) boundary
 * of an active text selection via the Selection Edit Panel's two scrub handles.
 *
 * Keeps at least 1 character selected during edge scrubbing so the left and right edges never
 * accidentally cross and dismiss Selection Edit Mode mid-drag.
 */
object SelectionEdgeAdjuster {
    fun stepEdge(
        selStart: Int,
        selEnd: Int,
        fullText: String,
        baseOffset: Int,
        isLeftEdge: Boolean,
        dxChars: Int,
        dyLines: Int,
    ): Pair<Int, Int> {
        val lo = minOf(selStart, selEnd).coerceAtLeast(0)
        val hi = maxOf(selStart, selEnd).coerceAtLeast(lo)
        if (dxChars == 0 && dyLines == 0) return Pair(lo, hi)

        val windowMaxAbs = if (fullText.isNotEmpty()) baseOffset + fullText.length else Int.MAX_VALUE
        val targetAbs = if (isLeftEdge) lo else hi
        var nextAbs = targetAbs

        if (dyLines != 0 && fullText.isNotEmpty()) {
            val localPos = (targetAbs - baseOffset).coerceIn(0, fullText.length)
            val lineStarts = ArrayList<Int>(16)
            lineStarts.add(0)
            for (i in fullText.indices) {
                if (fullText[i] == '\n') {
                    lineStarts.add(i + 1)
                }
            }
            var curLine = 0
            for (li in lineStarts.indices) {
                if (lineStarts[li] <= localPos) curLine = li else break
            }
            val col = localPos - lineStarts[curLine]
            val nextLine = (curLine + dyLines).coerceIn(0, lineStarts.lastIndex)
            val nextLineStart = lineStarts[nextLine]
            val nextLineEnd = if (nextLine + 1 < lineStarts.size) {
                (lineStarts[nextLine + 1] - 1).coerceAtLeast(nextLineStart)
            } else {
                fullText.length
            }
            val nextLocal = (nextLineStart + col).coerceIn(nextLineStart, nextLineEnd)
            nextAbs = baseOffset + nextLocal
        }

        if (dxChars != 0) {
            nextAbs += dxChars
        }

        return if (isLeftEdge) {
            val maxLeft = (hi - 1).coerceAtLeast(0)
            val clampedLeft = nextAbs.coerceIn(0, maxLeft)
            Pair(clampedLeft, hi)
        } else {
            val minRight = (lo + 1).coerceAtMost(windowMaxAbs)
            val clampedRight = nextAbs.coerceIn(minRight, windowMaxAbs)
            Pair(lo, clampedRight)
        }
    }
}

/**
 * Pure descriptor for an installed or enabled Android IME voice entry used to select
 * Google Voice Typing (or a fallback voice IME) cleanly and deterministically.
 */
data class VoiceImeDescriptor(
    val imeId: String,
    val packageName: String,
    val hasVoiceSubtype: Boolean,
    val voiceSubtypeIndex: Int? = null,
)

/**
 * Resolves the best available system voice input method, prioritizing Google's official
 * standalone Voice Typing IME (`com.google.android.tts` / `com.google.android.googlequicksearchbox`)
 * before falling back to any other voice-mode IME.
 */
object VoiceImeResolver {
    private val PREFERRED_GOOGLE_VOICE_PACKAGES = listOf(
        "com.google.android.tts",
        "com.google.android.googlequicksearchbox",
    )

    fun pickBest(candidates: List<VoiceImeDescriptor>): VoiceImeDescriptor? {
        if (candidates.isEmpty()) return null
        return candidates
            .mapNotNull { candidate ->
                val rank = scoreCandidate(candidate)
                if (rank > 0) Pair(rank, candidate) else null
            }
            .maxByOrNull { it.first }
            ?.second
    }

    private fun scoreCandidate(candidate: VoiceImeDescriptor): Int {
        val googleIdx = PREFERRED_GOOGLE_VOICE_PACKAGES.indexOf(candidate.packageName)
        val isGoogleVoicePkg = googleIdx >= 0
        val looksLikeVoiceService = candidate.imeId.contains("VoiceInputMethodService", ignoreCase = true) ||
            candidate.imeId.contains("voiceime", ignoreCase = true)
        return when {
            isGoogleVoicePkg && candidate.hasVoiceSubtype -> 100 - googleIdx
            isGoogleVoicePkg && looksLikeVoiceService -> 90 - googleIdx
            candidate.hasVoiceSubtype -> 50
            looksLikeVoiceService -> 25
            else -> 0
        }
    }
}

/**
 * Pure policy for symbol keyboard ergonomics:
 * 1. Auto-returning to [KeyboardLayer.ALPHA] after tapping a non-digit symbol (digits `0..9` stay
 *    on the number/symbol layer so multi-digit numbers like `2026` type uninterrupted; hold-and-glide
 *    stays managed by [ModifierHoldStateMachine]).
 * 2. Paired bracket & quote auto-insertion with the caret placed cleanly inside the pair.
 */
object SymbolInputPolicy {
    data class PairedSymbol(
        val open: String,
        val close: String,
    )

    fun isDigit(symbol: String): Boolean =
        symbol.length == 1 && symbol[0] in '0'..'9'

    fun shouldAutoReturnToAlpha(
        currentLayer: KeyboardLayer,
        symbol: String,
        isLayerHeld: Boolean,
    ): Boolean {
        if (currentLayer == KeyboardLayer.ALPHA) return false
        if (isLayerHeld) return false
        return !isDigit(symbol)
    }

    /**
     * Returns `true` when the character immediately following the caret is an existing content
     * character (e.g. placing a quote in front of `你` or `hello`), in which case only the single
     * opening symbol should be inserted without auto-closing.
     *
     * Allows auto-closing at end-of-text, before whitespace/newline, before closing delimiters
     * (for nested pairs like `（“|”）` or `fn((|))`), and before trailing clause/sentence punctuation.
     */
    fun shouldSuppressAutoCloseBefore(charAfter: Char?): Boolean {
        if (charAfter == null) return false
        if (charAfter.isWhitespace() || charAfter == '\u200B' || charAfter == '\uFEFF' || charAfter == '\u00A0' || charAfter == '\u3000') {
            return false
        }
        return charAfter !in AUTO_CLOSE_ALLOWED_AFTER_CHARS
    }

    private val AUTO_CLOSE_ALLOWED_AFTER_CHARS = setOf(
        ')', '）', ']', '】', '}', '>', '》', '”', '’',
        '。', '，', '！', '？', '；', '、', '.', ',', '!', '?', ';',
    )

    /**
     * Heuristic check for whether quotes/brackets in Active Chinese mode should default to
     * full-width Chinese punctuation (`“”`, `‘’`, `（）`, `《》`) vs ASCII (`""`, `''`, `()`, `<>`).
     */
    fun isLikelyChineseContext(textBefore: String): Boolean {
        val trimmed = textBefore.trimEnd()
        if (trimmed.isEmpty()) return true
        val last = trimmed.last()
        val isAsciiCodeOrWord = last in 'a'..'z' ||
            last in 'A'..'Z' ||
            last in '0'..'9' ||
            last == '_' || last == '=' || last == '(' || last == '[' ||
            last == '{' || last == '<' || last == ':' || last == '/' || last == '\\'
        return !isAsciiCodeOrWord
    }

    /**
     * Resolves a paired `(open, close)` symbol for bracket & quote keys.
     * Returns `null` when:
     * - the symbol is not a pairable opening bracket/quote,
     * - `'` is immediately after an ASCII letter (e.g. `don't`, `I'm`), OR
     * - [charAfter] is an existing content character right after the caret (only insert open char).
     */
    fun resolvePair(
        symbol: String,
        useChinesePunct: Boolean,
        charBefore: Char?,
        charAfter: Char? = null,
    ): PairedSymbol? {
        if (shouldSuppressAutoCloseBefore(charAfter)) return null
        return when (symbol) {
            "(" -> if (useChinesePunct) PairedSymbol("（", "）") else PairedSymbol("(", ")")
            "[" -> PairedSymbol("[", "]")
            "{" -> PairedSymbol("{", "}")
            "<" -> if (useChinesePunct) PairedSymbol("《", "》") else PairedSymbol("<", ">")
            "\"" -> if (useChinesePunct) PairedSymbol("“", "”") else PairedSymbol("\"", "\"")
            "'" -> {
                val afterAsciiLetter = charBefore != null && (charBefore in 'a'..'z' || charBefore in 'A'..'Z')
                if (afterAsciiLetter) {
                    null
                } else if (useChinesePunct) {
                    PairedSymbol("‘", "’")
                } else {
                    PairedSymbol("'", "'")
                }
            }
            "`" -> PairedSymbol("`", "`")
            else -> null
        }
    }

    /**
     * Resolves just the localized opening character when auto-closing is suppressed before an
     * existing content character (e.g. tapping `"` before `你好` in Chinese mode inserts `“`).
     */
    fun resolveSingleOpening(
        symbol: String,
        useChinesePunct: Boolean,
        charBefore: Char?,
    ): String = when (symbol) {
        "\"" -> if (useChinesePunct) "“" else "\""
        "'" -> {
            val afterAsciiLetter = charBefore != null && (charBefore in 'a'..'z' || charBefore in 'A'..'Z')
            if (!afterAsciiLetter && useChinesePunct) "‘" else "'"
        }
        else -> symbol
    }

    /**
     * Given an opening bracket/quote char actually emitted by the engine (e.g. `（` or `(`),
     * returns its matching closing symbol to place immediately after the caret.
     */
    fun closingForEmittedOpen(openChar: Char): String? = when (openChar) {
        '(' -> ")"
        '（' -> "）"
        '[' -> "]"
        '{' -> "}"
        '<' -> ">"
        '《' -> "》"
        '"' -> "\""
        '“' -> "”"
        '\'' -> "'"
        '‘' -> "’"
        '`' -> "`"
        else -> null
    }
}

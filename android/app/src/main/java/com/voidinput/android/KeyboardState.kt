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
    val hoveredCandidateIndex: Int? = null,
    val honeycombAnchorX: Float? = null,
    val honeycombAnchorY: Float? = null,
    val enterAction: EnterAction = EnterAction.NEWLINE,
    val showXiaoheHints: Boolean = true,
    val splitMode: SplitKeyboardMode = SplitKeyboardMode.AUTO,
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

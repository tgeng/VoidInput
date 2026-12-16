package com.voidinput.android

import android.text.InputType
import android.view.inputmethod.EditorInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EditorInfoClassifierTest {
    @Test
    fun autoBypassesPasswordUriEmailAndTerminals() {
        assertTrue(
            EditorInfoClassifier.shouldAutoBypass(
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD,
                "com.android.chrome"
            )
        )
        assertTrue(
            EditorInfoClassifier.shouldAutoBypass(
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
                "com.google.android.gm"
            )
        )
        assertTrue(
            EditorInfoClassifier.shouldAutoBypass(
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI,
                "com.android.chrome"
            )
        )
        assertTrue(
            EditorInfoClassifier.shouldAutoBypass(
                InputType.TYPE_CLASS_TEXT,
                "com.termux"
            )
        )
        assertFalse(
            EditorInfoClassifier.shouldAutoBypass(
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE,
                "com.tencent.mm"
            )
        )
    }

    @Test
    fun resolvesSmartEnterActions() {
        assertEquals(
            EnterAction.SEARCH,
            EditorInfoClassifier.resolveEnterAction(
                EditorInfo.IME_ACTION_SEARCH,
                InputType.TYPE_CLASS_TEXT
            )
        )
        assertEquals(
            EnterAction.SEND,
            EditorInfoClassifier.resolveEnterAction(
                EditorInfo.IME_ACTION_SEND,
                InputType.TYPE_CLASS_TEXT
            )
        )
        assertEquals(
            EnterAction.NEWLINE,
            EditorInfoClassifier.resolveEnterAction(
                EditorInfo.IME_ACTION_SEND or EditorInfo.IME_FLAG_NO_ENTER_ACTION,
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            )
        )
    }

    @Test
    fun stripsTrailingComposingFromLeftContext() {
        assertEquals(
            "今天天气",
            stripTrailingComposingFromLeftContext("今天天气zenm", "zenm")
        )
        assertEquals(
            "",
            stripTrailingComposingFromLeftContext("zenm", "zenm")
        )
        val longPrefix = "a".repeat(250)
        val chunked = stripTrailingComposingFromLeftContext(longPrefix + "zenm", "zenm", 220)
        assertTrue(chunked.length in 100..220)
        assertEquals("a".repeat(chunked.length), chunked)
        assertEquals(
            "a".repeat(220),
            stripTrailingComposingFromLeftContext(longPrefix + "zenm", "zenm", 220, strideChars = 1)
        )
        assertEquals(
            "unchanged",
            stripTrailingComposingFromLeftContext("unchanged", "")
        )
    }

    @Test
    fun resolvesQuanpinAndShuangpinSchemeOptions() {
        val qp = ShuangpinSchemeOption.fromId("quanpin")
        assertEquals(ShuangpinSchemeOption.QUANPIN, qp)
        assertTrue(qp.isQuanpin)
        assertEquals("全拼", qp.shortName)
        assertFalse(qp.usesSemicolon)

        val xh = ShuangpinSchemeOption.fromId("xiaohe")
        assertFalse(xh.isQuanpin)
        assertEquals("小鹤", xh.shortName)
    }
}

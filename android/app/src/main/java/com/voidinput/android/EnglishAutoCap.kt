package com.voidinput.android

import android.text.InputType

/**
 * Pure-Kotlin smart English auto-capitalization & zero-width normalization policy for Android IME.
 *
 * Covers:
 * - Editor safety gating (never auto-caps in password, email, URI, filter, or numeric fields).
 * - Sentence-start detection (empty input, after newline, after `. ` / `! ` / `? ` / `。` / `！` / `？`,
 *   ignoring common English abbreviations like `e.g.`, `i.e.`, `Mr.`, `Dr.`, `etc.`, `vs.`).
 * - Always-capitalized English pronoun `I` & contractions (`I'm`, `I've`, `I'll`, `I'd`) plus
 *   unambiguous days/months, while preserving code identifiers and already-mixed-case words (`iPhone`).
 */
internal object EnglishAutoCap {
    private val ZERO_WIDTH_REGEX = Regex("[\u200B\u200C\u200D\uFEFF]+")

    private val ABBREVIATIONS = setOf(
        "e.g", "i.e", "mr", "mrs", "ms", "dr", "prof", "sr", "jr",
        "vs", "etc", "st", "inc", "ltd", "no", "fig", "vol", "al",
    )

    private val ALWAYS_CAP_WORDS = mapOf(
        "i" to "I",
        "im" to "I'm",
        "i'm" to "I'm",
        "i've" to "I've",
        "i'll" to "I'll",
        "i'd" to "I'd",
        "monday" to "Monday",
        "tuesday" to "Tuesday",
        "wednesday" to "Wednesday",
        "thursday" to "Thursday",
        "friday" to "Friday",
        "saturday" to "Saturday",
        "sunday" to "Sunday",
        "january" to "January",
        "february" to "February",
        "april" to "April",
        "june" to "June",
        "july" to "July",
        "september" to "September",
        "october" to "October",
        "november" to "November",
        "december" to "December",
    )

    private val STANDALONE_I_BOUNDARIES = setOf(
        " ", "\n", ".", ",", "!", "?", ";", ":", "'", ")", "。", "，", "！", "？",
    )

    private val STANDALONE_I_PRECEDING_OK = setOf(
        ' ', '\t', '\n', '\r', '\u00A0', '"', '\'', '(', '[', '{', '“', '‘', '（', '【',
    )

    fun stripZeroWidth(text: String): String =
        if (text.isEmpty()) text else ZERO_WIDTH_REGEX.replace(text, "")

    /**
     * Returns true when sentence-start auto-capitalization is appropriate for [inputType].
     * Explicitly blocks passwords, email addresses, URIs, filters, and numeric/phone inputs.
     */
    fun isAutoCapAllowedForEditor(inputType: Int): Boolean {
        val klass = inputType and InputType.TYPE_MASK_CLASS
        if (klass == InputType.TYPE_CLASS_NUMBER ||
            klass == InputType.TYPE_CLASS_PHONE ||
            klass == InputType.TYPE_CLASS_DATETIME
        ) {
            return false
        }
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        return when (variation) {
            InputType.TYPE_TEXT_VARIATION_URI,
            InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
            InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS,
            InputType.TYPE_TEXT_VARIATION_PASSWORD,
            InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
            InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
            InputType.TYPE_TEXT_VARIATION_FILTER -> false
            else -> true
        }
    }

    /**
     * Returns true when the cursor sits at the beginning of a sentence (empty text, start of new
     * line, or after sentence-ending punctuation + whitespace, excluding common abbreviations).
     */
    fun isAtSentenceStart(textBefore: String): Boolean {
        val clean = stripZeroWidth(textBefore)
        if (clean.isEmpty()) return true
        // Strip trailing horizontal spaces/tabs (preserving newlines!)
        var idx = clean.length - 1
        var sawSpace = false
        while (idx >= 0 && (clean[idx] == ' ' || clean[idx] == '\t' || clean[idx] == '\u00A0')) {
            sawSpace = true
            idx--
        }
        if (idx < 0) return true // only whitespace before cursor -> start of input
        val ch = clean[idx]
        if (ch == '\n' || ch == '\r') return true
        if (ch == '。' || ch == '！' || ch == '？') return true

        // Optional closing quote/bracket immediately after sentence-ending punctuation (e.g. `Hello." `)
        var punctIdx = idx
        if (sawSpace && (ch == '"' || ch == '\'' || ch == ')' || ch == ']' || ch == '”' || ch == '’')) {
            punctIdx--
        }
        if (!sawSpace || punctIdx < 0) return false
        val pCh = clean[punctIdx]
        if (pCh == '!' || pCh == '?') return true
        if (pCh == '.') {
            // Avoid auto-cap mid-ellipsis (`.. `)
            if (punctIdx > 0 && clean[punctIdx - 1] == '.') return false
            // Extract word directly before `.` (including dotted abbreviations like `e.g` / `i.e`)
            var wStart = punctIdx - 1
            while (wStart >= 0 && (clean[wStart].isLetter() || clean[wStart] == '.')) {
                wStart--
            }
            val tokenBeforeDot = clean.substring(wStart + 1, punctIdx).lowercase()
            if (tokenBeforeDot in ABBREVIATIONS) return false
            return true
        }
        return false
    }

    /**
     * Apply smart English capitalization to a decoded/swiped English word:
     * - Explicit Shift always capitalizes the first letter.
     * - Always capitalizes pronoun `I`, `I'm`/`I've`/`I'll`/`I'd`, and unambiguous days/months.
     * - At sentence start, capitalizes pure lowercase alphabetic words (preserving camelCase like
     *   `iPhone` and code tokens containing `_`, `/`, `@`, `.`).
     */
    fun formatEnglishWord(
        word: String,
        atSentenceStart: Boolean,
        explicitShift: Boolean = false,
        autoCapEnabled: Boolean = true,
    ): String {
        if (word.isEmpty()) return word
        if (explicitShift) {
            return if (word[0] in 'a'..'z') word[0].uppercaseChar() + word.substring(1) else word
        }
        if (!autoCapEnabled) return word

        val lower = word.lowercase()
        val isAllLower = word == lower
        if (isAllLower) {
            val mapped = ALWAYS_CAP_WORDS[lower]
            if (mapped != null) return mapped
        }

        if (atSentenceStart && isAllLower && isPlainEnglishWord(word)) {
            return word[0].uppercaseChar() + word.substring(1)
        }
        return word
    }

    /**
     * Returns true when typing [boundaryChar] (space, newline, or English punctuation) directly
     * after [textBefore] should auto-capitalize a standalone lowercase `'i'` to `'I'`.
     */
    fun shouldAutoCapStandaloneI(textBefore: String, boundaryChar: String): Boolean {
        if (boundaryChar !in STANDALONE_I_BOUNDARIES) return false
        val clean = stripZeroWidth(textBefore)
        if (!clean.endsWith("i")) return false
        if (clean.length == 1) return true
        val prev = clean[clean.length - 2]
        return prev in STANDALONE_I_PRECEDING_OK
    }

    private fun isPlainEnglishWord(word: String): Boolean {
        if (word.isEmpty()) return false
        if (word[0] !in 'a'..'z') return false
        for (c in word) {
            if (c !in 'a'..'z' && c != '\'') return false
        }
        return true
    }
}

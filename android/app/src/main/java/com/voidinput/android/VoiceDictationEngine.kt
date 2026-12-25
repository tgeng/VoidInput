package com.voidinput.android

import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

enum class VoiceDictationStage {
    IDLE,
    LISTENING_PTT,
    LISTENING_LOCKED,
    PROCESSING,
}

enum class VoiceReleaseAction {
    CANCEL,
    LOCK_HANDS_FREE,
    FINISH_AND_SAVE,
}

/**
 * Pure gesture timing & release classifier for VoidInput's unified period-swipe-up voice input:
 * - Releasing inside the Cancel region ALWAYS cancels and discards the recording.
 * - Quick swipe-up & release (`heldDurationMs < QUICK_RELEASE_LOCK_MS`) locks into Hands-Free mode
 *   using the exact same unified UI until the user taps Save or Cancel.
 * - Holding `>= QUICK_RELEASE_LOCK_MS` and releasing outside Cancel immediately stops & saves.
 */
object VoiceGestureStateMachine {
    const val QUICK_RELEASE_LOCK_MS = 450L

    fun resolveReleaseAction(
        heldDurationMs: Long,
        inCancelZone: Boolean,
    ): VoiceReleaseAction {
        if (inCancelZone) return VoiceReleaseAction.CANCEL
        return if (heldDurationMs < QUICK_RELEASE_LOCK_MS) {
            VoiceReleaseAction.LOCK_HANDS_FREE
        } else {
            VoiceReleaseAction.FINISH_AND_SAVE
        }
    }
}

/**
 * Joins multi-segment ASR utterances (including Chinese + English code-switching) cleanly without
 * introducing stray spaces between adjacent CJK characters while preserving spaces between Latin tokens.
 */
object VoiceTranscriptJoiner {
    fun join(segments: List<String>, partial: String = ""): String {
        val sb = StringBuilder()
        for (seg in segments) {
            appendPiece(sb, seg)
        }
        appendPiece(sb, partial)
        return ChineseScriptNormalizer.toSimplified(sb.toString().trim())
    }

    private fun appendPiece(sb: StringBuilder, piece: String) {
        val trimmed = piece.trim()
        if (trimmed.isEmpty()) return
        if (sb.isNotEmpty()) {
            val prev = sb[sb.length - 1]
            val next = trimmed[0]
            if (needsSpaceBetween(prev, next)) {
                sb.append(' ')
            }
        }
        sb.append(trimmed)
    }

    private fun needsSpaceBetween(prev: Char, next: Char): Boolean {
        val prevAsciiWord = prev in 'a'..'z' || prev in 'A'..'Z' || prev in '0'..'9'
        val nextAsciiWord = next in 'a'..'z' || next in 'A'..'Z' || next in '0'..'9'
        if (prevAsciiWord && nextAsciiWord) return true
        val prevAsciiPunct = prev == ',' || prev == '.' || prev == '?' || prev == '!' || prev == ':' || prev == ';'
        if (prevAsciiPunct && nextAsciiWord) return true
        return false
    }
}

/**
 * Prompt builder and strict anti-hallucination output sanitizer for local Qwen3 GGUF
 * rambling voice dictation cleanup and punctuation restoration.
 */
object RamblingCleanupPrompt {
    // CRITICAL for small 0.6B models: NEVER include concrete domain examples (like "明天四点半")
    // inside the system prompt, or the 0.6B model may copy the example text verbatim!
    const val SYSTEM_INSTRUCTION =
        "你是简体中文语音听写标点与去口癖工具。只对原文做最小必要修改：\n" +
            "1. 严格忠实原文意思，保留所有实词与英文单词，绝不编造新内容。\n" +
            "2. 所有中文必须输出简体中文（zh-CN），严禁输出繁体字。\n" +
            "3. 补全正确的中文或英文标点符号（，。？！）。\n" +
            "4. 去掉明显口头禅（嗯、啊、呃、就是说）和说话中途自我否定的前半句。\n" +
            "5. 只输出整理后的正文，不要引号、前缀或任何解释。"

    private val FILLER_HINT_REGEX = Regex(
        "(嗯|呃|啊|哦|那个|就是|然后|不对|不是|改成|我是说|\\bum\\b|\\buh\\b|\\blike\\b|\\bactually\\b|\\bno wait\\b)",
        RegexOption.IGNORE_CASE,
    )

    private val TERMINAL_PUNCT_REGEX = Regex("[。？！.?!]$")

    private val ASSISTANT_CHATTER_PREFIXES = listOf(
        "好的",
        "整理后",
        "修改后",
        "润色后",
        "以下是",
        "输出：",
        "结果：",
        "Sure,",
        "Here is",
        "Here's",
        "Cleaned:",
        "Output:",
    )

    /**
     * Skip LLM round-trip only for trivial 1-3 char utterances that already have no filler cues.
     */
    fun shouldSkipCleanup(raw: String): Boolean {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return true
        if (trimmed.length <= 3 && !FILLER_HINT_REGEX.containsMatchIn(trimmed)) {
            return true
        }
        return false
    }

    fun buildUserPayload(rawTranscript: String, leftContext: String = ""): String {
        val trimmedRaw = rawTranscript.trim()
        return "请只整理以下语音原文并补全标点：\n$trimmedRaw"
    }

    /**
     * Qwen3 ChatML prompt with an empty `<think>\n\n</think>\n` block so Qwen3-0.6B outputs
     * the cleaned, punctuated utterance directly in ~250-500ms without wasting thinking tokens.
     */
    fun buildQwenChatMlPrompt(rawTranscript: String, leftContext: String = ""): String {
        val user = buildUserPayload(rawTranscript, leftContext)
        return "<|im_start|>system\n$SYSTEM_INSTRUCTION<|im_end|>\n" +
            "<|im_start|>user\n$user<|im_end|>\n" +
            "<|im_start|>assistant\n<think>\n\n</think>\n"
    }

    /**
     * Strips accidental think tags, wrapper quotes/markdown, and rejects hallucinated expansions
     * or meta-chatter, falling back safely to [raw].
     */
    fun sanitizeOutput(raw: String, candidate: String?): String {
        val trimmedRaw = raw.trim()
        if (candidate.isNullOrBlank()) return trimmedRaw
        var text = candidate.trim()

        // Strip any residual <think>...</think> block if present
        val thinkEnd = text.indexOf("</think>")
        if (thinkEnd >= 0) {
            text = text.substring(thinkEnd + "</think>".length).trim()
        }

        // Strip markdown fenced blocks if model wrapped output
        if (text.startsWith("```")) {
            text = text.removePrefix("```").trimStart()
            val firstNl = text.indexOf('\n')
            if (firstNl in 0..16) {
                text = text.substring(firstNl + 1)
            }
            if (text.endsWith("```")) {
                text = text.removeSuffix("```")
            }
            text = text.trim()
        }

        // Strip leading label if echoed
        for (label in listOf("整理结果：", "整理结果:", "整理后：", "整理后:", "输出：", "输出:")) {
            if (text.startsWith(label)) {
                text = text.removePrefix(label).trim()
            }
        }

        // Strip symmetric wrapping quotes added by LLM when raw didn't have them
        val quotePairs = listOf('"' to '"', '“' to '”', '「' to '」', '\'' to '\'')
        for ((l, r) in quotePairs) {
            if (text.length >= 2 && text.first() == l && text.last() == r &&
                !(trimmedRaw.startsWith(l) && trimmedRaw.endsWith(r))
            ) {
                text = text.substring(1, text.length - 1).trim()
            }
        }

        if (text.isEmpty()) return ChineseScriptNormalizer.toSimplified(trimmedRaw)
        text = ChineseScriptNormalizer.toSimplified(text)

        // Reject obvious hallucinated expansion or assistant meta-chatter
        val maxAllowedLen = (trimmedRaw.length * 2) + 28
        if (text.length > maxAllowedLen) return ensureMinimalPunctuationFallback(trimmedRaw)
        for (prefix in ASSISTANT_CHATTER_PREFIXES) {
            if (text.startsWith(prefix, ignoreCase = true) && !trimmedRaw.startsWith(prefix, ignoreCase = true)) {
                return ensureMinimalPunctuationFallback(trimmedRaw)
            }
        }

        // Strict lexical faithfulness check: nearly all content chars in a true cleanup/punctuation
        // edit must come from the spoken raw transcript. Rejects 0.6B topic drift / hallucination!
        val rawCore = extractContentChars(trimmedRaw)
        val outCore = extractContentChars(text)
        if (outCore.isEmpty()) return ensureMinimalPunctuationFallback(trimmedRaw)
        if (rawCore.length >= 4) {
            val rawFreq = HashMap<Char, Int>(rawCore.length)
            for (ch in rawCore) {
                val lc = ch.lowercaseChar()
                rawFreq[lc] = (rawFreq[lc] ?: 0) + 1
            }
            var overlapHits = 0
            for (ch in outCore) {
                val lc = ch.lowercaseChar()
                val rem = rawFreq[lc] ?: 0
                if (rem > 0) {
                    overlapHits++
                    rawFreq[lc] = rem - 1
                }
            }
            val precision = overlapHits.toDouble() / outCore.length.toDouble()
            val recall = overlapHits.toDouble() / rawCore.length.toDouble()
            if (precision < 0.50 || (rawCore.length >= 8 && recall < 0.35)) {
                return ensureMinimalPunctuationFallback(trimmedRaw)
            }
        }

        return ChineseScriptNormalizer.toSimplified(text)
    }

    private fun extractContentChars(s: String): String {
        val sb = StringBuilder(s.length)
        for (ch in s) {
            if (ch.isLetterOrDigit() || ch.code in 0x4E00..0x9FFF) {
                sb.append(ch)
            }
        }
        return sb.toString()
    }

    /**
     * Splits very long offline transcripts into bounded chunks (<= [maxChunkChars]) at natural
     * punctuation or whitespace boundaries so small on-device models (e.g. Qwen3-0.6B with 1024 ctx)
     * never truncate or time out during multi-minute offline voice dictations.
     */
    internal fun splitLongTranscript(raw: String, maxChunkChars: Int = 160): List<String> {
        val text = raw.trim()
        if (text.length <= maxChunkChars) return if (text.isEmpty()) emptyList() else listOf(text)
        val out = ArrayList<String>()
        var start = 0
        val breakChars = setOf('。', '！', '？', '，', '；', '\n', '.', '!', '?', ',', ';', ' ')
        while (start < text.length) {
            val remaining = text.length - start
            if (remaining <= maxChunkChars) {
                val tail = text.substring(start).trim()
                if (tail.isNotEmpty()) out.add(tail)
                break
            }
            val hardEnd = start + maxChunkChars
            var splitAt = -1
            for (i in hardEnd downTo (start + maxChunkChars / 2)) {
                if (text[i - 1] in breakChars) {
                    splitAt = i
                    break
                }
            }
            if (splitAt <= start) splitAt = hardEnd
            val piece = text.substring(start, splitAt).trim()
            if (piece.isNotEmpty()) out.add(piece)
            start = splitAt
        }
        return out
    }

    /**
     * Lightweight fallback punctuation helper if no local GGUF model is loaded and ASR omitted
     * terminal punctuation on a multi-word Chinese sentence.
     */
    fun ensureMinimalPunctuationFallback(text: String): String {
        val t = text.trim()
        if (t.length < 6 || TERMINAL_PUNCT_REGEX.containsMatchIn(t)) return t
        val hasCjk = t.any { ch -> ch.code in 0x4E00..0x9FFF }
        if (!hasCjk) return t
        val looksQuestion = t.endsWith("吗") || t.endsWith("呢") || t.endsWith("吧") && t.contains("是不是") ||
            t.contains("什么") || t.contains("怎么") || t.contains("为什么") || t.contains("能不能") || t.contains("对吧")
        return if (looksQuestion) "$t？" else "$t。"
    }
}

data class VoicePolishResult(
    val text: String,
    val usedLlm: Boolean,
    val latencyMs: Long,
)

/**
 * In-process offline voice rambling polisher & punctuation restorer powered by VoidInput's
 * already-loaded local `llama.cpp` GGUF model (`OpenJevLocalEngine`, e.g. Qwen3-0.6B-Q4_K_M).
 *
 * Unlike Android AICore (`ML Kit GenAI`), which strictly blocks background/IME services with
 * `ErrorCode 30 BACKGROUND_USE_BLOCKED`, running in-process via `OpenJevLocalEngine` works
 * 100% reliably inside `InputMethodService` with zero extra model RAM or downloads.
 */
class LocalQwenVoicePolisher {
    companion object {
        private const val TAG = "VoidInputVoiceLlm"
        private const val INFERENCE_TIMEOUT_MS = 4500L
    }

    @Volatile
    var isAvailable: Boolean = false
        private set

    @Volatile
    var statusLabel: String = ""
        private set

    fun warmupAsync(
        scope: CoroutineScope,
        modelPath: String?,
        onStatusChanged: (Boolean, String) -> Unit = { _, _ -> },
    ) {
        if (modelPath.isNullOrBlank() || !OpenJevNative.isAvailable) {
            isAvailable = false
            statusLabel = ""
            onStatusChanged(false, "")
            return
        }
        isAvailable = true
        statusLabel = "✦ Qwen 整理"
        onStatusChanged(true, statusLabel)
        scope.launch(Dispatchers.Default) {
            OpenJevLocalEngine.warmUp(modelPath)
        }
    }

    suspend fun polishRamblingTranscript(
        modelPath: String?,
        rawTranscript: String,
        leftContext: String = "",
    ): VoicePolishResult = withContext(Dispatchers.Default) {
        val trimmedRaw = rawTranscript.trim()
        if (RamblingCleanupPrompt.shouldSkipCleanup(trimmedRaw)) {
            return@withContext VoicePolishResult(trimmedRaw, usedLlm = false, latencyMs = 0L)
        }
        if (modelPath.isNullOrBlank() || !OpenJevNative.isAvailable) {
            isAvailable = false
            val punctuated = RamblingCleanupPrompt.ensureMinimalPunctuationFallback(trimmedRaw)
            return@withContext VoicePolishResult(punctuated, usedLlm = false, latencyMs = 0L)
        }

        val t0 = SystemClock.uptimeMillis()
        try {
            val chunks = RamblingCleanupPrompt.splitLongTranscript(trimmedRaw, maxChunkChars = 160)
            val cleanedParts = ArrayList<String>(chunks.size)
            var anyUsedLlm = false
            for (chunk in chunks) {
                val prompt = RamblingCleanupPrompt.buildQwenChatMlPrompt(chunk, leftContext)
                val maxTokens = (chunk.length + 48).coerceIn(48, 256)
                val rawCandidate = withTimeoutOrNull(INFERENCE_TIMEOUT_MS) {
                    OpenJevLocalEngine.generateText(
                        modelPath = modelPath,
                        prompt = prompt,
                        maxNewTokens = maxTokens,
                    )
                }
                if (!rawCandidate.isNullOrBlank()) {
                    anyUsedLlm = true
                    cleanedParts.add(RamblingCleanupPrompt.sanitizeOutput(chunk, rawCandidate))
                } else {
                    cleanedParts.add(RamblingCleanupPrompt.ensureMinimalPunctuationFallback(chunk))
                }
            }
            val cleaned = VoiceTranscriptJoiner.join(cleanedParts)
            val elapsed = SystemClock.uptimeMillis() - t0
            isAvailable = true
            Log.i(
                TAG,
                "Local Qwen cleanup (${elapsed}ms, ${chunks.size} chunk(s)): rawLen=${trimmedRaw.length} -> outLen=${cleaned.length} used=$anyUsedLlm",
            )
            VoicePolishResult(
                text = cleaned,
                usedLlm = anyUsedLlm,
                latencyMs = elapsed,
            )
        } catch (e: Throwable) {
            Log.w(TAG, "Local Qwen cleanup failed, using fallback", e)
            val punctuated = RamblingCleanupPrompt.ensureMinimalPunctuationFallback(trimmedRaw)
            VoicePolishResult(punctuated, usedLlm = false, latencyMs = SystemClock.uptimeMillis() - t0)
        }
    }
}

/**
 * Continuous multi-language (`zh-CN` + `en-US` code-switching) rambling speech recognizer built on
 * Android's official [SpeechRecognizer].
 *
 * On Android 12+ (API 31+), prefers [SpeechRecognizer.createOnDeviceSpeechRecognizer] which routes
 * directly to Pixel's Tensor on-device Google Speech Services (`com.google.android.tts`) where
 * `EXTRA_ENABLE_FORMATTING` (native punctuation), `EXTRA_ENABLE_LANGUAGE_SWITCH`, and
 * `EXTRA_SEGMENTED_SESSION` work natively without cloud `ERROR_SERVER_DISCONNECTED (11)` drops.
 * Falls back cleanly to default [SpeechRecognizer.createSpeechRecognizer] without segmented-session
 * flags if on-device recognition is unavailable or reports a language/server error.
 */
class ContinuousVoiceRecognizer(
    private val context: Context,
    private val onTranscriptUpdated: (String) -> Unit,
    private val onAudioLevel: (Float) -> Unit,
    private val onErrorHint: (String) -> Unit,
) {
    companion object {
        private const val TAG = "VoidInputVoiceASR"
        private const val AUTO_RESTART_DELAY_MS = 85L
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private var recognizer: SpeechRecognizer? = null
    private var sessionActive: Boolean = false
    private var stoppingForFinal: Boolean = false
    private var primaryLanguage: String = "zh-CN"
    private var preferOnDevice: Boolean = true
    private var useSegmentedSession: Boolean = true
    private val failedOnDeviceLanguages = HashSet<String>()

    private val committedSegments = ArrayList<String>(8)
    private var currentPartial: String = ""
    private var pendingFinalDeferred: CompletableDeferred<String>? = null
    private var restartRunnable: Runnable? = null

    fun isAvailable(): Boolean = try {
        val onDevice = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            SpeechRecognizer.isOnDeviceRecognitionAvailable(context)
        onDevice || SpeechRecognizer.isRecognitionAvailable(context)
    } catch (_: Throwable) {
        false
    }

    fun start(primaryLanguageTag: String = "zh-CN"): Boolean {
        if (!isAvailable()) {
            onErrorHint("系统语音识别服务不可用")
            return false
        }
        primaryLanguage = primaryLanguageTag
        preferOnDevice = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            primaryLanguageTag !in failedOnDeviceLanguages &&
            try {
                SpeechRecognizer.isOnDeviceRecognitionAvailable(context)
            } catch (_: Throwable) {
                false
            }
        useSegmentedSession = preferOnDevice
        mainHandler.post {
            cancelInternal(clearCallbacks = false)
            committedSegments.clear()
            currentPartial = ""
            sessionActive = true
            stoppingForFinal = false
            pendingFinalDeferred = null
            startRecognizerAttempt()
        }
        return true
    }

    /**
     * Stops active microphone capture and waits briefly for the recognizer to flush its final
     * hypothesis so trailing syllables are never clipped.
     */
    suspend fun finishAndCollectFinalTranscript(waitMs: Long = 750L): String {
        val deferred = CompletableDeferred<String>()
        mainHandler.post {
            cancelScheduledRestart()
            if (!sessionActive && recognizer == null) {
                deferred.complete(VoiceTranscriptJoiner.join(committedSegments, currentPartial))
                return@post
            }
            sessionActive = false
            stoppingForFinal = true
            pendingFinalDeferred = deferred
            val rec = recognizer
            if (rec != null) {
                try {
                    rec.stopListening()
                } catch (_: Throwable) {
                    completePendingFinalAndDestroy()
                }
            } else {
                completePendingFinalAndDestroy()
            }
        }
        val flushed = withTimeoutOrNull(waitMs) { deferred.await() }
        val result = flushed ?: withContext(Dispatchers.Main) {
            val combined = VoiceTranscriptJoiner.join(committedSegments, currentPartial)
            destroyRecognizerLocked()
            stoppingForFinal = false
            pendingFinalDeferred = null
            combined
        }
        return result.trim()
    }

    fun cancel() {
        mainHandler.post {
            cancelInternal(clearCallbacks = true)
        }
    }

    private fun cancelInternal(clearCallbacks: Boolean) {
        cancelScheduledRestart()
        sessionActive = false
        stoppingForFinal = false
        pendingFinalDeferred?.complete("")
        pendingFinalDeferred = null
        committedSegments.clear()
        currentPartial = ""
        destroyRecognizerLocked()
        if (clearCallbacks) {
            onAudioLevel(0f)
        }
    }

    private fun cancelScheduledRestart() {
        restartRunnable?.let { mainHandler.removeCallbacks(it) }
        restartRunnable = null
    }

    private fun destroyRecognizerLocked() {
        val rec = recognizer
        recognizer = null
        if (rec != null) {
            try {
                rec.cancel()
            } catch (_: Throwable) {
            }
            try {
                rec.destroy()
            } catch (_: Throwable) {
            }
        }
    }

    private fun completePendingFinalAndDestroy() {
        val combined = VoiceTranscriptJoiner.join(committedSegments, currentPartial)
        val deferred = pendingFinalDeferred
        pendingFinalDeferred = null
        stoppingForFinal = false
        destroyRecognizerLocked()
        onAudioLevel(0f)
        deferred?.complete(combined)
    }

    private fun startRecognizerAttempt() {
        if (!sessionActive) return
        destroyRecognizerLocked()
        val usingOnDevice = preferOnDevice && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S
        val rec = try {
            if (usingOnDevice) {
                SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
            } else {
                SpeechRecognizer.createSpeechRecognizer(context)
            }
        } catch (e: Throwable) {
            Log.w(TAG, "createSpeechRecognizer(onDevice=$usingOnDevice) failed", e)
            if (usingOnDevice) {
                preferOnDevice = false
                useSegmentedSession = false
                try {
                    SpeechRecognizer.createSpeechRecognizer(context)
                } catch (_: Throwable) {
                    null
                }
            } else {
                null
            }
        }
        if (rec == null) {
            onErrorHint("无法启动语音识别")
            sessionActive = false
            return
        }
        Log.i(TAG, "Starting SpeechRecognizer onDevice=$usingOnDevice segmented=$useSegmentedSession lang=$primaryLanguage")
        recognizer = rec
        rec.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {}

            override fun onRmsChanged(rmsdB: Float) {
                if (!sessionActive) return
                val normalized = ((rmsdB + 2f) / 12f).coerceIn(0f, 1f)
                onAudioLevel(normalized)
            }

            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {
                onAudioLevel(0f)
            }

            override fun onPartialResults(partialResults: Bundle?) {
                if (!sessionActive && !stoppingForFinal) return
                val text = partialResults
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    ?.trim()
                    .orEmpty()
                if (text.isNotEmpty()) {
                    currentPartial = text
                    onTranscriptUpdated(VoiceTranscriptJoiner.join(committedSegments, currentPartial))
                }
            }

            override fun onSegmentResults(segmentResults: Bundle) {
                if (!sessionActive && !stoppingForFinal) return
                val text = segmentResults
                    .getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    ?.trim()
                    .orEmpty()
                if (text.isNotEmpty()) {
                    committedSegments.add(text)
                    currentPartial = ""
                    onTranscriptUpdated(VoiceTranscriptJoiner.join(committedSegments))
                }
            }

            override fun onEndOfSegmentedSession() {
                if (stoppingForFinal) {
                    completePendingFinalAndDestroy()
                } else if (sessionActive) {
                    scheduleRestart()
                }
            }

            override fun onResults(results: Bundle?) {
                val text = results
                    ?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    ?.firstOrNull()
                    ?.trim()
                    .orEmpty()
                if (text.isNotEmpty()) {
                    committedSegments.add(text)
                    currentPartial = ""
                    onTranscriptUpdated(VoiceTranscriptJoiner.join(committedSegments))
                } else if (currentPartial.isNotEmpty()) {
                    committedSegments.add(currentPartial)
                    currentPartial = ""
                    onTranscriptUpdated(VoiceTranscriptJoiner.join(committedSegments))
                }
                if (stoppingForFinal) {
                    completePendingFinalAndDestroy()
                } else if (sessionActive) {
                    scheduleRestart()
                }
            }

            override fun onError(error: Int) {
                if (currentPartial.isNotEmpty()) {
                    committedSegments.add(currentPartial)
                    currentPartial = ""
                    onTranscriptUpdated(VoiceTranscriptJoiner.join(committedSegments))
                }
                if (stoppingForFinal) {
                    completePendingFinalAndDestroy()
                    return
                }
                if (!sessionActive) return

                when (error) {
                    SpeechRecognizer.ERROR_NO_MATCH,
                    SpeechRecognizer.ERROR_SPEECH_TIMEOUT,
                    SpeechRecognizer.ERROR_CLIENT,
                    -> {
                        scheduleRestart()
                    }
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> {
                        sessionActive = false
                        destroyRecognizerLocked()
                        onErrorHint("缺少麦克风权限")
                    }
                    SpeechRecognizer.ERROR_SERVER_DISCONNECTED,
                    SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED,
                    SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE,
                    -> {
                        Log.w(TAG, "SpeechRecognizer error=$error (onDevice=$preferOnDevice, segmented=$useSegmentedSession); downgrading cleanly")
                        if (preferOnDevice && (error == SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ||
                                error == SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE)
                        ) {
                            failedOnDeviceLanguages.add(primaryLanguage)
                            preferOnDevice = false
                            useSegmentedSession = false
                        } else if (useSegmentedSession) {
                            useSegmentedSession = false
                        } else if (preferOnDevice) {
                            failedOnDeviceLanguages.add(primaryLanguage)
                            preferOnDevice = false
                        }
                        scheduleRestart(delayMs = 80L)
                    }
                    SpeechRecognizer.ERROR_AUDIO,
                    SpeechRecognizer.ERROR_RECOGNIZER_BUSY,
                    -> {
                        scheduleRestart(delayMs = 220L)
                    }
                    else -> {
                        Log.w(TAG, "SpeechRecognizer error=$error; restarting if still active")
                        scheduleRestart(delayMs = 250L)
                    }
                }
            }

            override fun onEvent(eventType: Int, params: Bundle?) {}
        })

        val intent = buildRecognitionIntent(primaryLanguage, useSegmentedSession)
        try {
            rec.startListening(intent)
        } catch (e: Throwable) {
            Log.w(TAG, "startListening failed", e)
            onErrorHint("启动语音识别失败")
            sessionActive = false
            destroyRecognizerLocked()
        }
    }

    private fun scheduleRestart(delayMs: Long = AUTO_RESTART_DELAY_MS) {
        cancelScheduledRestart()
        if (!sessionActive) return
        val r = Runnable {
            restartRunnable = null
            if (sessionActive) {
                startRecognizerAttempt()
            }
        }
        restartRunnable = r
        mainHandler.postDelayed(r, delayMs)
    }

    private fun buildRecognitionIntent(primaryLang: String, segmented: Boolean): Intent {
        return Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, primaryLang)
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, context.packageName)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 4000L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 2800L)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                putExtra(
                    RecognizerIntent.EXTRA_ENABLE_FORMATTING,
                    RecognizerIntent.FORMATTING_OPTIMIZE_QUALITY,
                )
                putExtra(
                    RecognizerIntent.EXTRA_ENABLE_LANGUAGE_SWITCH,
                    RecognizerIntent.LANGUAGE_SWITCH_BALANCED,
                )
                if (segmented) {
                    putExtra(
                        RecognizerIntent.EXTRA_SEGMENTED_SESSION,
                        RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS,
                    )
                }
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                putStringArrayListExtra(
                    RecognizerIntent.EXTRA_LANGUAGE_SWITCH_ALLOWED_LANGUAGES,
                    arrayListOf("zh-CN", "en-US"),
                )
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_SWITCH_MAX_SWITCHES, 12)
            }
        }
    }
}

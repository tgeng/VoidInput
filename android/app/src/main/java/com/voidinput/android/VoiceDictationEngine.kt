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
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.GenerativeModel
import com.google.mlkit.genai.prompt.SystemInstruction
import com.google.mlkit.genai.prompt.TextPart
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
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
        return sb.toString().trim()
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
 * Prompt builder and strict anti-hallucination output sanitizer for Gemini Nano (AICore)
 * rambling voice dictation cleanup.
 */
object RamblingCleanupPrompt {
    const val SYSTEM_INSTRUCTION =
        "你是语音听写整理助手。将用户的口语转写整理为自然、简洁、可直接发送的文字：\n" +
            "1. 去掉口头禅、犹豫词和无意义重复（如“嗯、啊、呃、那个、就是说、um、uh、like”）。\n" +
            "2. 识别自我纠正并只保留最终意图（如“明天三点不对四点半”→“明天四点半”；“Monday no Tuesday”→“Tuesday”）。\n" +
            "3. 补全合理的标点与断句，精准保留中英文混说、技术术语和专有名词，不要翻译英文单词。\n" +
            "4. 严禁回答问题、严禁扩写或编造未说过的内容；只输出整理后的文本本身，不要引号、前缀或任何解释。"

    private val FILLER_HINT_REGEX = Regex(
        "(嗯|呃|啊|哦|那个|就是|然后|不对|不是|改成|我是说|\\bum\\b|\\buh\\b|\\blike\\b|\\bactually\\b|\\bno wait\\b)",
        RegexOption.IGNORE_CASE,
    )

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
     * Skip LLM round-trip for very short utterances that contain no fillers or self-correction cues.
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
        val ctx = leftContext.trim().takeLast(48)
        return if (ctx.isNotEmpty()) {
            "前文参考（仅用于衔接标点，不要重复输出前文）：$ctx\n口语转写：$trimmedRaw"
        } else {
            "口语转写：$trimmedRaw"
        }
    }

    fun buildCombinedSinglePrompt(rawTranscript: String, leftContext: String = ""): String {
        return "$SYSTEM_INSTRUCTION\n\n${buildUserPayload(rawTranscript, leftContext)}\n整理结果："
    }

    /**
     * Strips accidental wrapper quotes/markdown and rejects hallucinated expansions or meta-chatter,
     * falling back safely to [raw].
     */
    fun sanitizeOutput(raw: String, candidate: String?): String {
        val trimmedRaw = raw.trim()
        if (candidate.isNullOrBlank()) return trimmedRaw
        var text = candidate.trim()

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

        if (text.isEmpty()) return trimmedRaw

        // Reject obvious hallucinated expansion or assistant meta-chatter
        val maxAllowedLen = (trimmedRaw.length * 2) + 28
        if (text.length > maxAllowedLen) return trimmedRaw
        for (prefix in ASSISTANT_CHATTER_PREFIXES) {
            if (text.startsWith(prefix, ignoreCase = true) && !trimmedRaw.startsWith(prefix, ignoreCase = true)) {
                return trimmedRaw
            }
        }

        return text
    }
}

data class VoicePolishResult(
    val text: String,
    val usedNano: Boolean,
    val latencyMs: Long,
)

/**
 * On-device Gemini Nano voice dictation polisher powered by Android AICore via
 * `com.google.mlkit:genai-prompt:1.0.0`.
 */
class GeminiNanoVoicePolisher {
    companion object {
        private const val TAG = "VoidInputVoiceNano"
        private const val INFERENCE_TIMEOUT_MS = 4500L
    }

    @Volatile
    private var model: GenerativeModel? = null

    @Volatile
    var isAvailable: Boolean = false
        private set

    @Volatile
    var statusLabel: String = ""
        private set

    private var downloadJob: Job? = null

    private fun getOrCreateModel(): GenerativeModel? {
        model?.let { return it }
        return try {
            Generation.getClient().also { model = it }
        } catch (e: Throwable) {
            Log.w(TAG, "Failed to create ML Kit GenAI Prompt client", e)
            null
        }
    }

    /**
     * Checks AICore Gemini Nano status and warms up the model (or initiates background download
     * if `FeatureStatus.DOWNLOADABLE`) so inference is fast when the user finishes speaking.
     */
    fun warmupAsync(scope: CoroutineScope, onStatusChanged: (Boolean, String) -> Unit = { _, _ -> }) {
        scope.launch(Dispatchers.Default) {
            val client = getOrCreateModel()
            if (client == null) {
                isAvailable = false
                statusLabel = ""
                onStatusChanged(false, "")
                return@launch
            }
            try {
                when (client.checkStatus()) {
                    FeatureStatus.AVAILABLE -> {
                        isAvailable = true
                        statusLabel = "Gemini Nano"
                        onStatusChanged(true, statusLabel)
                        try {
                            client.warmup()
                        } catch (e: Throwable) {
                            Log.d(TAG, "Gemini Nano warmup skipped: ${e.message}")
                        }
                    }
                    FeatureStatus.DOWNLOADABLE -> {
                        isAvailable = false
                        statusLabel = "Nano 下载中"
                        onStatusChanged(false, statusLabel)
                        if (downloadJob?.isActive != true) {
                            downloadJob = scope.launch(Dispatchers.IO) {
                                try {
                                    client.download().collect { dl ->
                                        if (dl is DownloadStatus.DownloadCompleted) {
                                            isAvailable = true
                                            statusLabel = "Gemini Nano"
                                            onStatusChanged(true, statusLabel)
                                        }
                                    }
                                } catch (e: Throwable) {
                                    Log.w(TAG, "Gemini Nano background download failed", e)
                                }
                            }
                        }
                    }
                    FeatureStatus.DOWNLOADING -> {
                        isAvailable = false
                        statusLabel = "Nano 下载中"
                        onStatusChanged(false, statusLabel)
                    }
                    else -> {
                        isAvailable = false
                        statusLabel = ""
                        onStatusChanged(false, "")
                    }
                }
            } catch (e: Throwable) {
                Log.w(TAG, "Gemini Nano checkStatus failed", e)
                isAvailable = false
                statusLabel = ""
                onStatusChanged(false, "")
            }
        }
    }

    suspend fun polishRamblingTranscript(
        rawTranscript: String,
        leftContext: String = "",
    ): VoicePolishResult = withContext(Dispatchers.Default) {
        val trimmedRaw = rawTranscript.trim()
        if (RamblingCleanupPrompt.shouldSkipCleanup(trimmedRaw)) {
            return@withContext VoicePolishResult(trimmedRaw, usedNano = false, latencyMs = 0L)
        }
        val client = getOrCreateModel()
            ?: return@withContext VoicePolishResult(trimmedRaw, usedNano = false, latencyMs = 0L)

        val t0 = SystemClock.uptimeMillis()
        try {
            val status = client.checkStatus()
            if (status != FeatureStatus.AVAILABLE) {
                isAvailable = false
                return@withContext VoicePolishResult(trimmedRaw, usedNano = false, latencyMs = 0L)
            }
            isAvailable = true
            val supportsSystemPrompt = try {
                client.isSystemPromptAvailable()
            } catch (_: Throwable) {
                false
            }
            val requestBuilder = if (supportsSystemPrompt) {
                GenerateContentRequest.Builder(
                    SystemInstruction(RamblingCleanupPrompt.SYSTEM_INSTRUCTION),
                    TextPart(RamblingCleanupPrompt.buildUserPayload(trimmedRaw, leftContext)),
                )
            } else {
                GenerateContentRequest.Builder(
                    TextPart(RamblingCleanupPrompt.buildCombinedSinglePrompt(trimmedRaw, leftContext)),
                )
            }
            requestBuilder.temperature = 0.2f
            requestBuilder.candidateCount = 1
            requestBuilder.maxOutputTokens = ((trimmedRaw.length * 2) + 96).coerceIn(128, 512)
            requestBuilder.enableThinking = false
            val request = requestBuilder.build()

            val response = withTimeoutOrNull(INFERENCE_TIMEOUT_MS) {
                client.generateContent(request)
            }
            val rawCandidate = response?.candidates?.firstOrNull()?.text
            val cleaned = RamblingCleanupPrompt.sanitizeOutput(trimmedRaw, rawCandidate)
            val elapsed = SystemClock.uptimeMillis() - t0
            Log.i(TAG, "Gemini Nano cleanup (${elapsed}ms): rawLen=${trimmedRaw.length} -> outLen=${cleaned.length}")
            VoicePolishResult(text = cleaned, usedNano = response != null, latencyMs = elapsed)
        } catch (e: Throwable) {
            Log.w(TAG, "Gemini Nano cleanup failed, falling back to raw transcript", e)
            VoicePolishResult(trimmedRaw, usedNano = false, latencyMs = SystemClock.uptimeMillis() - t0)
        }
    }

    fun close() {
        downloadJob?.cancel()
        downloadJob = null
        try {
            model?.close()
        } catch (_: Throwable) {
        }
        model = null
        isAvailable = false
    }
}

/**
 * Continuous multi-language (`zh-CN` + `en-US` code-switching) rambling speech recognizer built on
 * Android's official [SpeechRecognizer] (routed on Pixel to Google's on-device Tensor ASR).
 *
 * Automatically survives pauses/hesitations while the user is still holding or locked in hands-free
 * mode by accumulating finalized segments and seamlessly restarting recognition until finished.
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

    private val committedSegments = ArrayList<String>(8)
    private var currentPartial: String = ""
    private var pendingFinalDeferred: CompletableDeferred<String>? = null
    private var restartRunnable: Runnable? = null

    fun isAvailable(): Boolean = try {
        SpeechRecognizer.isRecognitionAvailable(context)
    } catch (_: Throwable) {
        false
    }

    fun start(primaryLanguageTag: String = "zh-CN"): Boolean {
        if (!isAvailable()) {
            onErrorHint("系统语音识别服务不可用")
            return false
        }
        primaryLanguage = primaryLanguageTag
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
    suspend fun finishAndCollectFinalTranscript(waitMs: Long = 700L): String {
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
        val rec = try {
            SpeechRecognizer.createSpeechRecognizer(context)
        } catch (e: Throwable) {
            Log.w(TAG, "createSpeechRecognizer failed", e)
            onErrorHint("无法启动语音识别")
            sessionActive = false
            return
        }
        recognizer = rec
        rec.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {}
            override fun onBeginningOfSpeech() {}

            override fun onRmsChanged(rmsdB: Float) {
                if (!sessionActive) return
                // Android SpeechRecognizer typically reports -2..10 dB; normalize smoothly to 0..1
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
                    // User is still holding or locked in hands-free rambling mode -> seamlessly continue!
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
                        // Benign pause while thinking/rambling -> seamlessly resume listening!
                        scheduleRestart()
                    }
                    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> {
                        sessionActive = false
                        destroyRecognizerLocked()
                        onErrorHint("缺少麦克风权限")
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

        val intent = buildRecognitionIntent(primaryLanguage)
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

    private fun buildRecognitionIntent(primaryLang: String): Intent {
        return Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, primaryLang)
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, context.packageName)
            // Generous silence windows so rambling pauses do not prematurely cut off speech
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 4000L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 2800L)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                // Multi-language code-switching (Chinese + English mixed speech) + auto-punctuation
                putExtra(
                    RecognizerIntent.EXTRA_ENABLE_FORMATTING,
                    RecognizerIntent.FORMATTING_OPTIMIZE_QUALITY,
                )
                putExtra(
                    RecognizerIntent.EXTRA_ENABLE_LANGUAGE_SWITCH,
                    RecognizerIntent.LANGUAGE_SWITCH_BALANCED,
                )
                putExtra(
                    RecognizerIntent.EXTRA_SEGMENTED_SESSION,
                    RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS,
                )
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

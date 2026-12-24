package com.voidinput.android

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

enum class VoiceExecutionRoute {
    GEMINI_AUDIO_DIRECT,
    ASR_THEN_GEMINI_TEXT,
    ASR_THEN_LOCAL_LLM,
    ASR_RAW_ONLY,
}

/**
 * Pure routing policy that picks the active voice pipeline at recording start and guarantees
 * seamless automatic fallback to the local offline model whenever the device is offline or no
 * API key is configured.
 */
object VoiceRoutingPolicy {
    fun resolveStartRoute(
        settings: VoidInputAndroidSettings,
        isOnline: Boolean,
    ): VoiceExecutionRoute {
        val hasKey = settings.voiceGeminiApiKey.isNotBlank()
        return when (settings.voiceMode) {
            VoidInputPrefs.VOICE_MODE_GEMINI_AUDIO -> {
                if (isOnline && hasKey) {
                    VoiceExecutionRoute.GEMINI_AUDIO_DIRECT
                } else {
                    VoiceExecutionRoute.ASR_THEN_LOCAL_LLM
                }
            }
            VoidInputPrefs.VOICE_MODE_GEMINI_TEXT -> {
                if (isOnline && hasKey) {
                    VoiceExecutionRoute.ASR_THEN_GEMINI_TEXT
                } else {
                    VoiceExecutionRoute.ASR_THEN_LOCAL_LLM
                }
            }
            VoidInputPrefs.VOICE_MODE_RAW_ONLY -> VoiceExecutionRoute.ASR_RAW_ONLY
            else -> VoiceExecutionRoute.ASR_THEN_LOCAL_LLM
        }
    }

    fun badgeLabel(
        route: VoiceExecutionRoute,
        settings: VoidInputAndroidSettings,
        localModelReady: Boolean,
    ): String {
        return when (route) {
            VoiceExecutionRoute.GEMINI_AUDIO_DIRECT -> "✦ Gemini 音频"
            VoiceExecutionRoute.ASR_THEN_GEMINI_TEXT -> "✦ Gemini 整理"
            VoiceExecutionRoute.ASR_RAW_ONLY -> "原文模式"
            VoiceExecutionRoute.ASR_THEN_LOCAL_LLM -> {
                val wantedCloud = settings.voiceMode == VoidInputPrefs.VOICE_MODE_GEMINI_AUDIO ||
                    settings.voiceMode == VoidInputPrefs.VOICE_MODE_GEMINI_TEXT
                when {
                    wantedCloud && localModelReady -> "离线 · 本地"
                    wantedCloud -> "离线 · 原文"
                    localModelReady -> "✦ Qwen 本地"
                    else -> "本地语音"
                }
            }
        }
    }
}

object VoiceNetworkMonitor {
    fun isOnline(context: Context): Boolean {
        return try {
            val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                ?: return false
            val network = cm.activeNetwork ?: return false
            val caps = cm.getNetworkCapabilities(network) ?: return false
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
                caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
        } catch (_: Throwable) {
            false
        }
    }
}

/**
 * Pure PCM-16 mono to RIFF/WAVE encoder (16kHz mono -> ~32 KB/sec).
 */
object WavEncoder {
    fun wrapPcm16MonoToWav(
        pcmBytes: ByteArray,
        sampleRate: Int = 16_000,
    ): ByteArray {
        val channels = 1
        val bitsPerSample = 16
        val byteRate = sampleRate * channels * (bitsPerSample / 8)
        val blockAlign = channels * (bitsPerSample / 8)
        val dataSize = pcmBytes.size
        val chunkSize = 36 + dataSize

        val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        header.put('R'.code.toByte())
        header.put('I'.code.toByte())
        header.put('F'.code.toByte())
        header.put('F'.code.toByte())
        header.putInt(chunkSize)
        header.put('W'.code.toByte())
        header.put('A'.code.toByte())
        header.put('V'.code.toByte())
        header.put('E'.code.toByte())
        header.put('f'.code.toByte())
        header.put('m'.code.toByte())
        header.put('t'.code.toByte())
        header.put(' '.code.toByte())
        header.putInt(16) // PCM subchunk size
        header.putShort(1.toShort()) // AudioFormat = PCM
        header.putShort(channels.toShort())
        header.putInt(sampleRate)
        header.putInt(byteRate)
        header.putShort(blockAlign.toShort())
        header.putShort(bitsPerSample.toShort())
        header.put('d'.code.toByte())
        header.put('a'.code.toByte())
        header.put('t'.code.toByte())
        header.put('a'.code.toByte())
        header.putInt(dataSize)

        val out = ByteArray(44 + dataSize)
        System.arraycopy(header.array(), 0, out, 0, 44)
        System.arraycopy(pcmBytes, 0, out, 44, dataSize)
        return out
    }
}

/**
 * Low-overhead 16kHz mono PCM audio recorder for Gemini multimodal audio-direct dictation.
 * Emits normalized RMS audio levels on the main thread for reactive waveform rendering.
 */
class PcmWavRecorder(
    private val onAudioLevel: (Float) -> Unit,
) {
    companion object {
        private const val TAG = "VoidInputPcmRecorder"
        private const val SAMPLE_RATE = 16_000
        private const val MAX_PCM_BYTES = SAMPLE_RATE * 2 * 120 // 120 seconds cap (~3.84 MB)
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val lock = Any()
    private var recorder: AudioRecord? = null
    private var workerThread: Thread? = null

    @Volatile
    private var recording = false

    private var pcmBuffer = ByteArrayOutputStream(65536)

    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        synchronized(lock) {
            stopInternalLocked(discard = true)
            val minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            )
            if (minBuf <= 0) return false
            val bufSize = maxOf(minBuf * 2, SAMPLE_RATE / 5 * 2) // >= 200ms buffer
            val rec = try {
                AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufSize,
                )
            } catch (e: Throwable) {
                Log.w(TAG, "AudioRecord creation failed", e)
                null
            }
            if (rec == null || rec.state != AudioRecord.STATE_INITIALIZED) {
                try {
                    rec?.release()
                } catch (_: Throwable) {
                }
                return false
            }

            pcmBuffer = ByteArrayOutputStream(65536)
            recorder = rec
            recording = true
            try {
                rec.startRecording()
            } catch (e: Throwable) {
                Log.w(TAG, "startRecording failed", e)
                stopInternalLocked(discard = true)
                return false
            }

            val t = Thread({
                val chunk = ByteArray(1280) // 40ms @ 16kHz 16-bit mono
                while (recording) {
                    val n = try {
                        rec.read(chunk, 0, chunk.size)
                    } catch (_: Throwable) {
                        -1
                    }
                    if (n > 0) {
                        synchronized(lock) {
                            if (pcmBuffer.size() + n <= MAX_PCM_BYTES) {
                                pcmBuffer.write(chunk, 0, n)
                            }
                        }
                        val level = computeRmsLevel(chunk, n)
                        mainHandler.post {
                            if (recording) onAudioLevel(level)
                        }
                    } else if (n < 0) {
                        break
                    }
                }
            }, "voidinput-pcm-recorder").apply {
                isDaemon = true
                start()
            }
            workerThread = t
            return true
        }
    }

    suspend fun stopAndBuildWav(): ByteArray? = withContext(Dispatchers.IO) {
        val pcm: ByteArray
        val threadToJoin: Thread?
        synchronized(lock) {
            recording = false
            threadToJoin = workerThread
            workerThread = null
            val rec = recorder
            recorder = null
            if (rec != null) {
                try {
                    rec.stop()
                } catch (_: Throwable) {
                }
                try {
                    rec.release()
                } catch (_: Throwable) {
                }
            }
        }
        try {
            threadToJoin?.join(400L)
        } catch (_: Throwable) {
        }
        synchronized(lock) {
            pcm = pcmBuffer.toByteArray()
            pcmBuffer = ByteArrayOutputStream(0)
        }
        mainHandler.post { onAudioLevel(0f) }
        // Ignore ultra-short accidental taps (< 180ms of audio)
        if (pcm.size < SAMPLE_RATE * 2 * 18 / 100) {
            return@withContext null
        }
        WavEncoder.wrapPcm16MonoToWav(pcm, SAMPLE_RATE)
    }

    fun cancel() {
        synchronized(lock) {
            stopInternalLocked(discard = true)
        }
        mainHandler.post { onAudioLevel(0f) }
    }

    private fun stopInternalLocked(discard: Boolean) {
        recording = false
        workerThread = null
        val rec = recorder
        recorder = null
        if (rec != null) {
            try {
                rec.stop()
            } catch (_: Throwable) {
            }
            try {
                rec.release()
            } catch (_: Throwable) {
            }
        }
        if (discard) {
            pcmBuffer = ByteArrayOutputStream(0)
        }
    }

    private fun computeRmsLevel(buf: ByteArray, len: Int): Float {
        var sumSq = 0.0
        var count = 0
        var i = 0
        while (i + 1 < len) {
            val lo = buf[i].toInt() and 0xFF
            val hi = buf[i + 1].toInt()
            val sample = ((hi shl 8) or lo).toShort().toDouble() / 32768.0
            sumSq += sample * sample
            count++
            i += 2
        }
        if (count == 0) return 0f
        val rms = sqrt(sumSq / count)
        // Map typical voice RMS (0.01 .. 0.25) smoothly to 0.08 .. 1.0
        return (rms * 5.2).toFloat().coerceIn(0.08f, 1f)
    }
}

data class GeminiModelOption(
    val id: String,
    val displayName: String,
)

data class GeminiTestResult(
    val ok: Boolean,
    val summary: String,
    val latencyMs: Long = 0L,
    val availableModels: List<String> = emptyList(),
)

/**
 * Curated fallback presets and dynamic model parser/ranker for Google AI Studio Gemini API
 * (`GET /v1beta/models`), sorting fastest audio-capable Flash-Lite & Flash models first.
 */
object GeminiModelCatalog {
    const val DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"

    val CURATED_FALLBACK_MODELS: List<String> = listOf(
        "gemini-2.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
    )

    private val EXCLUDED_MODEL_TOKENS = listOf(
        "embedding",
        "imagen",
        "veo",
        "aqa",
        "-tts",
        "tts-",
        "robotics",
        "computer-use",
        "deep-research",
        "image-generation",
        "bisect",
    )

    fun normalizeBaseUrl(rawBaseUrl: String): String {
        val trimmed = rawBaseUrl.trim().trimEnd('/')
        if (trimmed.isEmpty()) return DEFAULT_BASE_URL
        return trimmed
            .removeSuffix("/v1beta")
            .removeSuffix("/v1")
            .trimEnd('/')
            .ifEmpty { DEFAULT_BASE_URL }
    }

    /**
     * Parses the JSON from `GET /v1beta/models`, filters to generateContent-capable Gemini models
     * suitable for voice/text dictation, and ranks fast Flash-Lite / Flash models first.
     */
    fun parseAndRankModels(modelsJson: String): List<GeminiModelOption> {
        val root = try {
            JSONObject(modelsJson)
        } catch (_: Throwable) {
            return emptyList()
        }
        val arr = root.optJSONArray("models") ?: return emptyList()
        val results = ArrayList<GeminiModelOption>(arr.length())
        for (i in 0 until arr.length()) {
            val item = arr.optJSONObject(i) ?: continue
            val rawName = item.optString("name", "").trim()
            val id = rawName.removePrefix("models/").trim()
            if (id.isEmpty() || !id.startsWith("gemini-", ignoreCase = true)) continue
            val lower = id.lowercase()
            if (EXCLUDED_MODEL_TOKENS.any { it in lower }) continue
            val methods = item.optJSONArray("supportedGenerationMethods")
            var supportsGenerate = false
            if (methods != null) {
                for (m in 0 until methods.length()) {
                    if (methods.optString(m) == "generateContent") {
                        supportsGenerate = true
                        break
                    }
                }
            }
            if (!supportsGenerate) continue
            val display = item.optString("displayName", id).trim().ifEmpty { id }
            results.add(GeminiModelOption(id = id, displayName = display))
        }
        return results
            .distinctBy { it.id }
            .sortedWith(
                compareByDescending<GeminiModelOption> { scoreModelForVoice(it.id) }
                    .thenBy { it.id }
            )
    }

    private fun scoreModelForVoice(id: String): Int {
        val lower = id.lowercase()
        var score = 0
        // Prefer fast low-latency tiers for interactive voice dictation
        score += when {
            "flash-lite" in lower -> 500
            "flash" in lower -> 400
            "pro" in lower -> 200
            else -> 100
        }
        // Prefer newer Gemini major/minor versions (4.x > 3.x > 2.5 > 2.0 > 1.5)
        val verMatch = Regex("gemini-(\\d+)(?:\\.(\\d+))?").find(lower)
        if (verMatch != null) {
            val major = verMatch.groupValues[1].toIntOrNull() ?: 0
            val minor = verMatch.groupValues.getOrNull(2)?.toIntOrNull() ?: 0
            score += major * 40 + minor * 4
        }
        // Prefer stable aliases over dated snapshots / experimental tags
        if ("latest" in lower) score += 15
        if ("preview" in lower) score -= 8
        if ("exp" in lower || "experimental" in lower) score -= 20
        if (Regex("-\\d{3,4}$").containsMatchIn(lower)) score -= 12
        return score
    }
}

/**
 * Minimal-overhead HTTPS client for Google Gemini API (`generateContent` + `/v1beta/models`),
 * supporting both multimodal WAV audio-direct dictation and text-cleanup dictation.
 */
object GeminiVoiceClient {
    private const val TAG = "VoidInputGeminiVoice"
    private const val CONNECT_TIMEOUT_MS = 6000
    private const val READ_TIMEOUT_MS = 18000

    private const val AUDIO_DICTATION_PROMPT =
        "将这段语音直接整理为清晰、自然、带完整标点符号的可发送文本：\n" +
            "1. 准确支持中英文混说与技术专有名词，保留英文单词原样不要翻译。\n" +
            "2. 去掉口头禅、犹豫词和无意义重复（如“嗯、啊、呃、那个、就是说、um、uh”）。\n" +
            "3. 自动识别说话中途的自我纠正并只保留最终意图。\n" +
            "4. 补全准确的中文或英文标点（，。？！）与自然断句。\n" +
            "5. 严禁回答语音中的问题、严禁扩写或添加解释；如果音频里没有人声则输出空字符串。只输出最终文本本身。"

    suspend fun transcribeAndCleanAudio(
        wavBytes: ByteArray,
        apiKey: String,
        model: String,
        baseUrl: String = "",
        leftContext: String = "",
    ): VoicePolishResult? = withContext(Dispatchers.IO) {
        val cleanKey = apiKey.trim()
        val cleanModel = model.trim().ifEmpty { VoidInputPrefs.DEFAULT_VOICE_GEMINI_MODEL }
        if (cleanKey.isEmpty() || wavBytes.size <= 44) return@withContext null

        val t0 = SystemClock.uptimeMillis()
        val audioB64 = Base64.encodeToString(wavBytes, Base64.NO_WRAP)
        val promptText = buildString {
            append(AUDIO_DICTATION_PROMPT)
            val ctx = leftContext.trim().takeLast(48)
            if (ctx.isNotEmpty()) {
                append("\n前文语境（仅用于衔接标点，切勿重复输出前文）：")
                append(ctx)
            }
        }

        val parts = JSONArray().apply {
            put(JSONObject().put("text", promptText))
            put(
                JSONObject().put(
                    "inline_data",
                    JSONObject()
                        .put("mime_type", "audio/wav")
                        .put("data", audioB64),
                )
            )
        }

        val text = callGenerateContent(
            apiKey = cleanKey,
            model = cleanModel,
            baseUrl = baseUrl,
            parts = parts,
            maxOutputTokens = 1024,
        ) ?: return@withContext null

        val cleaned = stripLightWrapper(text)
        val elapsed = SystemClock.uptimeMillis() - t0
        Log.i(TAG, "Gemini audio dictation ($cleanModel, ${elapsed}ms, ${wavBytes.size / 1024}KB -> ${cleaned.length} chars)")
        VoicePolishResult(text = cleaned, usedLlm = true, latencyMs = elapsed)
    }

    suspend fun polishTranscriptText(
        rawTranscript: String,
        apiKey: String,
        model: String,
        baseUrl: String = "",
        leftContext: String = "",
    ): VoicePolishResult? = withContext(Dispatchers.IO) {
        val trimmedRaw = rawTranscript.trim()
        val cleanKey = apiKey.trim()
        val cleanModel = model.trim().ifEmpty { VoidInputPrefs.DEFAULT_VOICE_GEMINI_MODEL }
        if (trimmedRaw.isEmpty() || cleanKey.isEmpty()) return@withContext null

        val t0 = SystemClock.uptimeMillis()
        val prompt = buildString {
            append(RamblingCleanupPrompt.SYSTEM_INSTRUCTION)
            val ctx = leftContext.trim().takeLast(48)
            if (ctx.isNotEmpty()) {
                append("\n前文语境（不要重复输出）：").append(ctx)
            }
            append("\n\n").append(RamblingCleanupPrompt.buildUserPayload(trimmedRaw))
        }
        val parts = JSONArray().apply {
            put(JSONObject().put("text", prompt))
        }
        val responseText = callGenerateContent(
            apiKey = cleanKey,
            model = cleanModel,
            baseUrl = baseUrl,
            parts = parts,
            maxOutputTokens = ((trimmedRaw.length * 2) + 128).coerceIn(128, 1024),
        ) ?: return@withContext null

        val cleaned = RamblingCleanupPrompt.sanitizeOutput(trimmedRaw, responseText)
        val elapsed = SystemClock.uptimeMillis() - t0
        Log.i(TAG, "Gemini text cleanup ($cleanModel, ${elapsed}ms): rawLen=${trimmedRaw.length} -> outLen=${cleaned.length}")
        VoicePolishResult(text = cleaned, usedLlm = true, latencyMs = elapsed)
    }

    suspend fun fetchAvailableModelsAndTest(
        apiKey: String,
        selectedModel: String,
        baseUrl: String = "",
    ): GeminiTestResult = withContext(Dispatchers.IO) {
        val cleanKey = apiKey.trim()
        if (cleanKey.isEmpty()) {
            return@withContext GeminiTestResult(ok = false, summary = "请先输入 Gemini API Key")
        }
        val rootUrl = GeminiModelCatalog.normalizeBaseUrl(baseUrl)
        val t0 = SystemClock.uptimeMillis()

        // 1. Fetch live available model list for this API key
        val modelsEndpoint = "$rootUrl/v1beta/models?pageSize=100"
        val (modelsCode, modelsBody) = httpRequest(
            method = "GET",
            urlStr = modelsEndpoint,
            apiKey = cleanKey,
            bodyJson = null,
            readTimeoutMs = 10_000,
        )
        if (modelsCode !in 200..299) {
            val errMsg = extractApiErrorMessage(modelsBody)
            return@withContext GeminiTestResult(
                ok = false,
                summary = "连接失败 (HTTP $modelsCode)${if (errMsg.isNotEmpty()) "：$errMsg" else ""}",
                latencyMs = SystemClock.uptimeMillis() - t0,
            )
        }

        val rankedModels = GeminiModelCatalog.parseAndRankModels(modelsBody).map { it.id }
        val testModel = selectedModel.trim().ifEmpty {
            rankedModels.firstOrNull() ?: VoidInputPrefs.DEFAULT_VOICE_GEMINI_MODEL
        }

        // 2. Quick 1-token ping against selected model to confirm quota & accessibility
        val pingParts = JSONArray().put(JSONObject().put("text", "Reply with OK"))
        val pingResult = callGenerateContentWithStatus(
            apiKey = cleanKey,
            model = testModel,
            baseUrl = rootUrl,
            parts = pingParts,
            maxOutputTokens = 8,
        )
        val elapsed = SystemClock.uptimeMillis() - t0
        if (pingResult.first in 200..299) {
            GeminiTestResult(
                ok = true,
                summary = "连接成功 · 已拉取 ${rankedModels.size} 个可用模型 · $testModel (${elapsed}ms)",
                latencyMs = elapsed,
                availableModels = rankedModels,
            )
        } else {
            val errMsg = extractApiErrorMessage(pingResult.second)
            GeminiTestResult(
                ok = rankedModels.isNotEmpty(),
                summary = "已拉取 ${rankedModels.size} 个模型，但 $testModel 测试失败 (HTTP ${pingResult.first})${if (errMsg.isNotEmpty()) "：$errMsg" else ""}",
                latencyMs = elapsed,
                availableModels = rankedModels,
            )
        }
    }

    private fun callGenerateContent(
        apiKey: String,
        model: String,
        baseUrl: String,
        parts: JSONArray,
        maxOutputTokens: Int,
    ): String? {
        val (code, body) = callGenerateContentWithStatus(apiKey, model, baseUrl, parts, maxOutputTokens)
        if (code !in 200..299) {
            Log.w(TAG, "Gemini generateContent failed HTTP $code: ${extractApiErrorMessage(body)}")
            return null
        }
        return parseCandidateText(body)
    }

    private fun callGenerateContentWithStatus(
        apiKey: String,
        model: String,
        baseUrl: String,
        parts: JSONArray,
        maxOutputTokens: Int,
    ): Pair<Int, String> {
        val rootUrl = GeminiModelCatalog.normalizeBaseUrl(baseUrl)
        val cleanModel = model.removePrefix("models/").trim()
        val endpoint = "$rootUrl/v1beta/models/$cleanModel:generateContent"

        val includeZeroThinking = cleanModel.startsWith("gemini-2.5", ignoreCase = true)
        val payload = buildGeneratePayload(parts, maxOutputTokens, includeZeroThinking)
        val first = httpRequest("POST", endpoint, apiKey, payload.toString(), READ_TIMEOUT_MS)
        if (first.first == 400 && includeZeroThinking) {
            // Retry cleanly without thinkingConfig if model variant rejects thinkingBudget=0
            val retryPayload = buildGeneratePayload(parts, maxOutputTokens, includeZeroThinking = false)
            return httpRequest("POST", endpoint, apiKey, retryPayload.toString(), READ_TIMEOUT_MS)
        }
        return first
    }

    private fun buildGeneratePayload(
        parts: JSONArray,
        maxOutputTokens: Int,
        includeZeroThinking: Boolean,
    ): JSONObject {
        val genCfg = JSONObject()
            .put("temperature", 0.1)
            .put("maxOutputTokens", maxOutputTokens)
        if (includeZeroThinking) {
            genCfg.put("thinkingConfig", JSONObject().put("thinkingBudget", 0))
        }
        val contents = JSONArray().put(
            JSONObject()
                .put("role", "user")
                .put("parts", parts)
        )
        return JSONObject()
            .put("contents", contents)
            .put("generationConfig", genCfg)
    }

    private fun httpRequest(
        method: String,
        urlStr: String,
        apiKey: String,
        bodyJson: String?,
        readTimeoutMs: Int,
    ): Pair<Int, String> {
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                requestMethod = method
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = readTimeoutMs
                setRequestProperty("x-goog-api-key", apiKey)
                setRequestProperty("Accept", "application/json")
                if (bodyJson != null) {
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json; charset=utf-8")
                }
            }
            if (bodyJson != null) {
                conn.outputStream.use { os ->
                    os.write(bodyJson.toByteArray(Charsets.UTF_8))
                }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
            code to body
        } catch (e: Throwable) {
            Log.w(TAG, "HTTP $method failed: ${e.message}")
            -1 to (e.message ?: "network error")
        } finally {
            conn?.disconnect()
        }
    }

    internal fun parseCandidateText(responseJson: String): String? {
        return try {
            val root = JSONObject(responseJson)
            val candidates = root.optJSONArray("candidates") ?: return null
            val first = candidates.optJSONObject(0) ?: return null
            val content = first.optJSONObject("content") ?: return null
            val parts = content.optJSONArray("parts") ?: return null
            val sb = StringBuilder()
            for (i in 0 until parts.length()) {
                val p = parts.optJSONObject(i) ?: continue
                if (p.optBoolean("thought", false)) continue
                val txt = p.optString("text", "")
                if (txt.isNotEmpty()) sb.append(txt)
            }
            sb.toString().trim()
        } catch (_: Throwable) {
            null
        }
    }

    private fun stripLightWrapper(raw: String): String {
        var text = raw.trim()
        if (text.startsWith("```")) {
            text = text.removePrefix("```").trimStart()
            val nl = text.indexOf('\n')
            if (nl in 0..16) text = text.substring(nl + 1)
            if (text.endsWith("```")) text = text.removeSuffix("```")
            text = text.trim()
        }
        val quotePairs = listOf('"' to '"', '“' to '”', '「' to '」')
        for ((l, r) in quotePairs) {
            if (text.length >= 2 && text.first() == l && text.last() == r) {
                text = text.substring(1, text.length - 1).trim()
            }
        }
        return text
    }

    private fun extractApiErrorMessage(body: String): String {
        return try {
            JSONObject(body).optJSONObject("error")?.optString("message", "").orEmpty().take(120)
        } catch (_: Throwable) {
            body.take(100)
        }
    }
}

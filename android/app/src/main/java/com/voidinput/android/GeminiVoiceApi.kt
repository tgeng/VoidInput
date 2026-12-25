package com.voidinput.android

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaRecorder
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Build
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
            VoiceExecutionRoute.ASR_RAW_ONLY -> "原文模式"
            VoiceExecutionRoute.ASR_THEN_LOCAL_LLM -> {
                val wantedCloud = settings.voiceMode == VoidInputPrefs.VOICE_MODE_GEMINI_AUDIO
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
 * Pure PCM-16 mono to RIFF/WAVE encoder (16kHz mono -> ~32 KB/sec fallback).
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
        header.putInt(16)
        header.putShort(1.toShort())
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
 * Pure 7-byte ADTS header builder for raw AAC-LC frames (ISO/IEC 13818-7), allowing zero-file,
 * in-memory `audio/aac` encoding that shrinks 16kHz PCM payloads by ~10x (3 KB/sec vs 32 KB/sec).
 */
object AdtsHeaderBuilder {
    fun sampleRateIndex(sampleRateHz: Int): Int = when (sampleRateHz) {
        96000 -> 0
        88200 -> 1
        64000 -> 2
        48000 -> 3
        44100 -> 4
        32000 -> 5
        24000 -> 6
        22050 -> 7
        16000 -> 8
        12000 -> 9
        11025 -> 10
        8000 -> 11
        7350 -> 12
        else -> 8 // default 16kHz
    }

    fun buildHeader(
        aacFrameBytes: Int,
        sampleRateHz: Int = 16_000,
        channels: Int = 1,
    ): ByteArray {
        val packetLen = aacFrameBytes + 7
        val profile = 2 // AAC-LC
        val freqIdx = sampleRateIndex(sampleRateHz)
        val chanCfg = channels.coerceIn(1, 2)
        val h = ByteArray(7)
        h[0] = 0xFF.toByte()
        h[1] = 0xF9.toByte() // MPEG-4, Layer 0, protection_absent=1 (no CRC)
        h[2] = (((profile - 1) shl 6) or (freqIdx shl 2) or (chanCfg shr 2)).toByte()
        h[3] = (((chanCfg and 3) shl 6) or (packetLen shr 11)).toByte()
        h[4] = ((packetLen and 0x7FF) shr 3).toByte()
        h[5] = (((packetLen and 7) shl 5) or 0x1F).toByte()
        h[6] = 0xFC.toByte()
        return h
    }
}

data class EncodedAudioPayload(
    val bytes: ByteArray,
    val mimeType: String,
)

/**
 * Compresses 16kHz mono 16-bit PCM to ADTS `audio/aac` (~24 kbps, ~10x smaller than WAV) in RAM
 * using Android's hardware/software `MediaCodec`, falling back transparently to `audio/wav` if
 * codec initialization fails.
 */
object FastVoiceAudioEncoder {
    private const val TAG = "VoidInputAudioEnc"
    private const val SAMPLE_RATE = 16_000
    private const val AAC_BITRATE = 24_000
    // Serialize hardware/C2 MediaCodec creation across concurrent VAD chunks so long dictations
    // never exhaust per-process codec instances or hit vendor MediaCodec contention crashes.
    private val codecLock = Any()

    fun encodePcm16Mono(pcmBytes: ByteArray): EncodedAudioPayload {
        val aac = synchronized(codecLock) { encodeToAdtsAacOrNull(pcmBytes) }
        return if (aac != null && aac.size >= 16) {
            EncodedAudioPayload(aac, "audio/aac")
        } else {
            EncodedAudioPayload(WavEncoder.wrapPcm16MonoToWav(pcmBytes, SAMPLE_RATE), "audio/wav")
        }
    }

    private fun encodeToAdtsAacOrNull(pcmBytes: ByteArray): ByteArray? {
        if (pcmBytes.size < 640) return null
        var codec: MediaCodec? = null
        return try {
            val format = MediaFormat.createAudioFormat(
                MediaFormat.MIMETYPE_AUDIO_AAC,
                SAMPLE_RATE,
                1,
            ).apply {
                setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                setInteger(MediaFormat.KEY_BIT_RATE, AAC_BITRATE)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16384)
            }
            codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()

            val out = ByteArrayOutputStream((pcmBytes.size / 10).coerceAtLeast(1024))
            val info = MediaCodec.BufferInfo()
            var inputOffset = 0
            var inputDone = false
            var outputDone = false
            // Wall-clock deadline scaled to audio length (4s..12s) avoids premature truncation on
            // longer chunks while guaranteeing the encoder can never deadlock indefinitely.
            val deadlineMs = SystemClock.uptimeMillis() + maxOf(4_000L, (pcmBytes.size / 16L).coerceAtMost(12_000L))

            while (!outputDone && SystemClock.uptimeMillis() < deadlineMs) {
                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(5_000L)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)
                        if (inBuf != null) {
                            inBuf.clear()
                            val remaining = pcmBytes.size - inputOffset
                            if (remaining <= 0) {
                                codec.queueInputBuffer(
                                    inIdx,
                                    0,
                                    0,
                                    (inputOffset.toLong() * 1_000_000L) / (SAMPLE_RATE * 2L),
                                    MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                                )
                                inputDone = true
                            } else {
                                val toCopy = minOf(remaining, inBuf.capacity())
                                inBuf.put(pcmBytes, inputOffset, toCopy)
                                val ptsUs = (inputOffset.toLong() * 1_000_000L) / (SAMPLE_RATE * 2L)
                                inputOffset += toCopy
                                val flags = if (inputOffset >= pcmBytes.size) {
                                    inputDone = true
                                    MediaCodec.BUFFER_FLAG_END_OF_STREAM
                                } else {
                                    0
                                }
                                codec.queueInputBuffer(inIdx, 0, toCopy, ptsUs, flags)
                            }
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(info, 5_000L)
                if (outIdx >= 0) {
                    val isConfig = (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                    if (!isConfig && info.size > 0) {
                        val outBuf = codec.getOutputBuffer(outIdx)
                        if (outBuf != null) {
                            outBuf.position(info.offset)
                            outBuf.limit(info.offset + info.size)
                            val frame = ByteArray(info.size)
                            outBuf.get(frame)
                            out.write(AdtsHeaderBuilder.buildHeader(frame.size, SAMPLE_RATE, 1))
                            out.write(frame)
                        }
                    }
                    codec.releaseOutputBuffer(outIdx, false)
                    if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        outputDone = true
                    }
                }
            }
            if (!outputDone) {
                Log.w(TAG, "AAC encoder timed out before EOS (pcmBytes=${pcmBytes.size}), falling back to WAV")
                null
            } else {
                out.toByteArray()
            }
        } catch (e: Throwable) {
            Log.w(TAG, "AAC MediaCodec encoding failed, falling back to WAV: ${e.message}")
            null
        } finally {
            try {
                codec?.stop()
            } catch (_: Throwable) {
            }
            try {
                codec?.release()
            } catch (_: Throwable) {
            }
        }
    }
}

enum class SpeechSliceDecision {
    NONE,
    EMIT_SPEECH,
    DROP_SILENCE,
}

/**
 * Pure VAD pause-chunk state machine for concurrent background upload while speaking.
 *
 * Emits a completed chunk boundary when:
 * 1. Normal pause slice: the chunk has clear speech (`level >= speechThreshold`), is `>= minChunkMs`,
 *    and is followed by `>= pauseSilenceMs` of silence.
 * 2. Hard duration ceiling (`maxChunkMs`, default 15s):
 *    - If any speech (even soft voice `peakLevel >= softSpeechThreshold`) was heard -> `EMIT_SPEECH`
 *      so long monologues never grow unbounded in RAM or time out on upload.
 *    - If pure dead silence for the entire window -> `DROP_SILENCE` to discard silent PCM cleanly.
 */
class SpeechPauseTracker(
    private val minChunkMs: Long = 2500L,
    private val pauseSilenceMs: Long = 550L,
    private val maxChunkMs: Long = 15_000L,
    private val speechThreshold: Float = 0.16f,
    private val silenceThreshold: Float = 0.12f,
    private val softSpeechThreshold: Float = 0.105f,
) {
    private var chunkDurationMs: Long = 0L
    private var trailingSilenceMs: Long = 0L
    private var hasSpeechInChunk: Boolean = false
    private var peakLevelInChunk: Float = 0f

    fun reset() {
        chunkDurationMs = 0L
        trailingSilenceMs = 0L
        hasSpeechInChunk = false
        peakLevelInChunk = 0f
    }

    /**
     * Feed one audio frame (`frameMs` milliseconds, normalized `level` in `0f..1f`).
     * Returns whether to keep recording (`NONE`), upload a completed chunk (`EMIT_SPEECH`), or
     * discard a prolonged dead-silence buffer (`DROP_SILENCE`).
     */
    fun onFrameDecision(frameMs: Long, level: Float): SpeechSliceDecision {
        chunkDurationMs += frameMs
        if (level > peakLevelInChunk) {
            peakLevelInChunk = level
        }
        if (level >= speechThreshold) {
            hasSpeechInChunk = true
            trailingSilenceMs = 0L
        } else if (level <= silenceThreshold) {
            trailingSilenceMs += frameMs
        } else {
            // Mid-band ambiguous frame does not accumulate silence
            trailingSilenceMs = 0L
        }

        if (hasSpeechInChunk && chunkDurationMs >= minChunkMs && trailingSilenceMs >= pauseSilenceMs) {
            reset()
            return SpeechSliceDecision.EMIT_SPEECH
        }

        if (chunkDurationMs >= maxChunkMs) {
            val decision = if (hasSpeechInChunk || peakLevelInChunk >= softSpeechThreshold) {
                SpeechSliceDecision.EMIT_SPEECH
            } else {
                SpeechSliceDecision.DROP_SILENCE
            }
            reset()
            return decision
        }

        return SpeechSliceDecision.NONE
    }

    /**
     * Convenience wrapper returning `true` only when a speech chunk should be sliced & uploaded now.
     */
    fun onFrame(frameMs: Long, level: Float): Boolean =
        onFrameDecision(frameMs, level) == SpeechSliceDecision.EMIT_SPEECH
}

/**
 * Low-overhead 16kHz mono PCM audio recorder with VAD pause-chunk callbacks for concurrent
 * background AAC compression & upload while the user is still speaking.
 *
 * Thread-safety invariant: the dedicated `workerThread` exclusively owns `AudioRecord.release()`
 * in its `finally` block. `stopAndDrainFinalPcm()` and `cancel()` only clear `recording` and call
 * `rec.stop()` to unblock `rec.read()`, eliminating native `AudioRecord` use-after-free crashes.
 */
class PcmWavRecorder(
    private val onAudioLevel: (Float) -> Unit,
    private val onBackgroundChunkReady: ((chunkIndex: Int, pcmBytes: ByteArray) -> Unit)? = null,
) {
    companion object {
        private const val TAG = "VoidInputPcmRecorder"
        private const val SAMPLE_RATE = 16_000
        private const val FRAME_BYTES = 1280 // 40ms @ 16kHz 16-bit mono
        private const val FRAME_MS = 40L
        private const val MAX_CHUNK_PCM_BYTES = SAMPLE_RATE * 2 * 20 // 20s hard safety cap per chunk
    }

    private val mainHandler = Handler(Looper.getMainLooper())
    private val lock = Any()
    private var recorder: AudioRecord? = null
    private var workerThread: Thread? = null

    @Volatile
    private var recording = false

    private var pcmBuffer = ByteArrayOutputStream(65536)
    private var nextChunkIndex = 0
    private val pauseTracker = SpeechPauseTracker()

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
            val bufSize = maxOf(minBuf * 2, SAMPLE_RATE / 5 * 2)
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
            nextChunkIndex = 0
            pauseTracker.reset()
            recorder = rec
            recording = true
            try {
                rec.startRecording()
            } catch (e: Throwable) {
                Log.w(TAG, "startRecording failed", e)
                recording = false
                recorder = null
                try {
                    rec.release()
                } catch (_: Throwable) {
                }
                return false
            }

            val t = Thread({
                val chunk = ByteArray(FRAME_BYTES)
                try {
                    while (recording) {
                        val n = try {
                            rec.read(chunk, 0, chunk.size)
                        } catch (_: Throwable) {
                            -1
                        }
                        if (n > 0) {
                            val level = computeRmsLevel(chunk, n)
                            var readyChunk: Pair<Int, ByteArray>? = null
                            synchronized(lock) {
                                if (!recording) return@synchronized
                                if (pcmBuffer.size() + n <= MAX_CHUNK_PCM_BYTES) {
                                    pcmBuffer.write(chunk, 0, n)
                                }
                                if (onBackgroundChunkReady != null) {
                                    when (pauseTracker.onFrameDecision(FRAME_MS, level)) {
                                        SpeechSliceDecision.EMIT_SPEECH -> {
                                            val pcmCopy = pcmBuffer.toByteArray()
                                            pcmBuffer = ByteArrayOutputStream(65536)
                                            val idx = nextChunkIndex++
                                            readyChunk = idx to pcmCopy
                                        }
                                        SpeechSliceDecision.DROP_SILENCE -> {
                                            // Keep RAM flat during long pauses without wasting an API call
                                            pcmBuffer = ByteArrayOutputStream(65536)
                                        }
                                        SpeechSliceDecision.NONE -> Unit
                                    }
                                } else if (pcmBuffer.size() >= MAX_CHUNK_PCM_BYTES) {
                                    // Safety bound if recorder used without chunk callback
                                    pcmBuffer = ByteArrayOutputStream(65536)
                                }
                            }
                            val chunkToEmit = readyChunk
                            if (chunkToEmit != null) {
                                try {
                                    onBackgroundChunkReady?.invoke(chunkToEmit.first, chunkToEmit.second)
                                } catch (e: Throwable) {
                                    Log.w(TAG, "onBackgroundChunkReady failed", e)
                                }
                            }
                            mainHandler.post {
                                if (recording) onAudioLevel(level)
                            }
                        } else if (n < 0) {
                            break
                        }
                    }
                } finally {
                    // Worker thread exclusively owns native AudioRecord.release() after read() exits.
                    try {
                        rec.stop()
                    } catch (_: Throwable) {
                    }
                    try {
                        rec.release()
                    } catch (_: Throwable) {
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

    /**
     * Stops recording and returns `(finalChunkIndex, finalPcmBytes)` (or `null` PCM if trailing
     * audio is shorter than 180ms).
     */
    suspend fun stopAndDrainFinalPcm(): Pair<Int, ByteArray?> = withContext(Dispatchers.IO) {
        val pcm: ByteArray
        val idx: Int
        val threadToJoin: Thread?
        val recToStop: AudioRecord?
        synchronized(lock) {
            recording = false
            threadToJoin = workerThread
            workerThread = null
            recToStop = recorder
            recorder = null
        }
        // Only stop() here to unblock rec.read(); workerThread's finally block releases native memory safely.
        if (recToStop != null) {
            try {
                recToStop.stop()
            } catch (_: Throwable) {
            }
        }
        try {
            threadToJoin?.join(600L)
        } catch (_: Throwable) {
        }
        synchronized(lock) {
            pcm = pcmBuffer.toByteArray()
            pcmBuffer = ByteArrayOutputStream(0)
            idx = nextChunkIndex++
        }
        mainHandler.post { onAudioLevel(0f) }
        val validPcm = if (pcm.size >= SAMPLE_RATE * 2 * 18 / 100) pcm else null
        idx to validPcm
    }

    fun cancel() {
        val recToStop: AudioRecord?
        synchronized(lock) {
            recToStop = stopInternalLocked(discard = true)
        }
        if (recToStop != null) {
            try {
                recToStop.stop()
            } catch (_: Throwable) {
            }
        }
        mainHandler.post { onAudioLevel(0f) }
    }

    private fun stopInternalLocked(discard: Boolean): AudioRecord? {
        recording = false
        workerThread = null
        val rec = recorder
        recorder = null
        if (discard) {
            pcmBuffer = ByteArrayOutputStream(0)
            nextChunkIndex = 0
            pauseTracker.reset()
        }
        return rec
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
        score += when {
            "flash-lite" in lower -> 500
            "flash" in lower -> 400
            "pro" in lower -> 200
            else -> 100
        }
        val verMatch = Regex("gemini-(\\d+)(?:\\.(\\d+))?").find(lower)
        if (verMatch != null) {
            val major = verMatch.groupValues[1].toIntOrNull() ?: 0
            val minor = verMatch.groupValues.getOrNull(2)?.toIntOrNull() ?: 0
            score += major * 40 + minor * 4
        }
        if ("latest" in lower) score += 15
        if ("preview" in lower) score -= 8
        if ("exp" in lower || "experimental" in lower) score -= 20
        if (Regex("-\\d{3,4}$").containsMatchIn(lower)) score -= 12
        return score
    }
}

/**
 * Pure SSE parser for Gemini `streamGenerateContent?alt=sse` responses.
 */
object GeminiSseParser {
    fun extractTextDelta(sseLine: String): String? {
        val trimmed = sseLine.trim()
        if (!trimmed.startsWith("data:")) return null
        val jsonPart = trimmed.removePrefix("data:").trim()
        if (jsonPart.isEmpty() || jsonPart == "[DONE]") return null
        return GeminiVoiceClient.parseCandidateText(jsonPart, trimOutput = false)
    }
}

/**
 * Deterministic Traditional -> Simplified Chinese normalizer backed by Android's built-in ICU
 * `Traditional-Simplified` transliterator (API 29+), acting as a zero-latency safety net in case
 * a cloud or local voice model drifts into Traditional Chinese on long Mandarin utterances.
 */
object ChineseScriptNormalizer {
    private val icuLock = Any()

    @Volatile
    private var icuChecked = false

    @Volatile
    private var icuTransliterator: Any? = null

    private fun getTransliteratorOrNull(): Any? {
        if (icuChecked) return icuTransliterator
        synchronized(icuLock) {
            if (icuChecked) return icuTransliterator
            icuTransliterator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                runCatching {
                    android.icu.text.Transliterator.getInstance("Traditional-Simplified")
                }.getOrNull()
            } else {
                null
            }
            icuChecked = true
            return icuTransliterator
        }
    }

    private fun containsCjk(text: String): Boolean {
        for (i in 0 until text.length) {
            val code = text[i].code
            if (code in 0x3400..0x9FFF || code in 0xF900..0xFAFF) return true
        }
        return false
    }

    fun toSimplified(text: String): String {
        if (text.isEmpty() || !containsCjk(text)) return text
        val tr = getTransliteratorOrNull() ?: return text
        return synchronized(icuLock) {
            runCatching {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    (tr as android.icu.text.Transliterator).transliterate(text)
                } else {
                    text
                }
            }.getOrDefault(text)
        }
    }
}

/**
 * Ultra-low-latency HTTPS client for Google Gemini API supporting:
 * - Pre-warmed TLS connections while the user is speaking
 * - 10x smaller ADTS `audio/aac` uploads (with automatic WAV fallback)
 * - Thinking disabled/minimal (`thinkingBudget=0` for 2.5, `thinkingLevel=minimal` for 3.x)
 * - `streamGenerateContent?alt=sse` token-by-token live commit
 */
object GeminiVoiceClient {
    private const val TAG = "VoidInputGeminiVoice"
    private const val CONNECT_TIMEOUT_MS = 6000
    private const val READ_TIMEOUT_MS = 25_000

    private const val AUDIO_DICTATION_PROMPT =
        "你是高精度简体中文语音转写与口语精炼助手。请将这段音频直接整理为清晰、精炼、可直接发送的文本，严格遵守以下规则：\n" +
            "1. 严格使用简体中文（中国大陆规范汉字，zh-CN）：所有中文内容必须且只能输出简体中文，严禁输出任何繁体中文或正体中文。\n" +
            "2. 彻底清除口癖、犹豫词、结巴重复与冗余填充：删去“嗯、呃、啊、那个、这个、就是、就是说、然后的话、的话呢、其实的话、怎么说呢、对吧、um、uh、like、you know”等无意义口头禅，合并结巴或重复表达（如“我我觉得”→“我觉得”、“很很麻烦”→“很麻烦”），并删除说话中途改口、自我纠正前作废的内容，只保留简洁的最终意图。\n" +
            "3. 严格保留疑问语气与句末语气助词：严禁把疑问句改成陈述句！只要说话人在提问或带有疑问语调，必须保留句末表达疑问或语气的“吗、呢、吧”等字，并加上问号“？”（注意区分句中犹豫口癖“啊/呃/那个”与句末疑问助词“吗/呢/吧”，后者不可删去）。\n" +
            "4. 结构化分条排版：当说话人在分条列举（如“一……二……”、“第一……第二……”、“第一点……第二点……”、“首先……其次……最后……”）时，自动按条目换行输出为清晰的编号列表（例如 `1. ...\\n2. ...`）或要点列表（`- ...`）；非列举内容保持自然连贯段落。\n" +
            "5. 中英混说与准确标点：准确保留英文单词、缩写和技术专有名词原样不翻译，补全准确简体中文标点（，。？！）与自然断句。\n" +
            "6. 严禁回答音频中的问题，严禁扩写或添加任何解释说明；只转写本次音频本身的内容；如果音频中没有人声则输出空字符串。只输出最终文本。"

    /**
     * Pre-warms DNS + TLS keep-alive pool in the background right when the user starts speaking
     * so finishing a sentence skips the ~150-300ms TLS handshake latency.
     */
    suspend fun prewarmConnection(baseUrl: String = "") = withContext(Dispatchers.IO) {
        var conn: HttpURLConnection? = null
        try {
            val rootUrl = GeminiModelCatalog.normalizeBaseUrl(baseUrl)
            conn = (URL("$rootUrl/v1beta/models").openConnection() as HttpURLConnection).apply {
                requestMethod = "HEAD"
                connectTimeout = 3000
                readTimeout = 3000
            }
            conn.responseCode
            conn.inputStream?.close()
        } catch (_: Throwable) {
            try {
                conn?.errorStream?.close()
            } catch (_: Throwable) {
            }
        }
    }

    /**
     * Encodes PCM to 10x-smaller AAC (with WAV fallback) and calls Gemini non-streaming
     * `generateContent` — ideal for concurrent background VAD chunks while still speaking.
     */
    suspend fun transcribeEncodedAudio(
        audio: EncodedAudioPayload,
        apiKey: String,
        model: String,
        baseUrl: String = "",
        leftContext: String = "",
    ): VoicePolishResult? = withContext(Dispatchers.IO) {
        val cleanKey = apiKey.trim()
        val cleanModel = model.trim().ifEmpty { VoidInputPrefs.DEFAULT_VOICE_GEMINI_MODEL }
        if (cleanKey.isEmpty() || audio.bytes.size < 16) return@withContext null

        val t0 = SystemClock.uptimeMillis()
        val systemInstruction = buildSystemInstruction(leftContext)
        val parts = buildAudioParts(audio)
        val text = callGenerateContent(
            apiKey = cleanKey,
            model = cleanModel,
            baseUrl = baseUrl,
            parts = parts,
            maxOutputTokens = 2048,
            systemInstruction = systemInstruction,
        ) ?: return@withContext null

        val normalized = ChineseScriptNormalizer.toSimplified(stripLightWrapper(text))
        val cleaned = stripDuplicatePrefix(leftContext, normalized)
        val elapsed = SystemClock.uptimeMillis() - t0
        Log.i(
            TAG,
            "Gemini audio chunk ($cleanModel, ${audio.mimeType}, ${elapsed}ms, ${audio.bytes.size / 1024}KB -> ${cleaned.length} chars)",
        )
        VoicePolishResult(text = cleaned, usedLlm = true, latencyMs = elapsed)
    }

    /**
     * Encodes PCM to 10x-smaller AAC (with WAV fallback) and streams Gemini's response via
     * `streamGenerateContent?alt=sse`, firing [onDelta] on the first token (~250-500ms TTFT) so
     * words appear in the editor immediately instead of waiting for the entire response.
     */
    suspend fun transcribeEncodedAudioStreaming(
        audio: EncodedAudioPayload,
        apiKey: String,
        model: String,
        baseUrl: String = "",
        leftContext: String = "",
        onDelta: suspend (String) -> Unit,
    ): VoicePolishResult? = withContext(Dispatchers.IO) {
        val cleanKey = apiKey.trim()
        val cleanModel = model.trim().ifEmpty { VoidInputPrefs.DEFAULT_VOICE_GEMINI_MODEL }
        if (cleanKey.isEmpty() || audio.bytes.size < 16) return@withContext null

        val t0 = SystemClock.uptimeMillis()
        val systemInstruction = buildSystemInstruction(leftContext)
        val parts = buildAudioParts(audio)
        val rootUrl = GeminiModelCatalog.normalizeBaseUrl(baseUrl)
        val cleanModelId = cleanModel.removePrefix("models/").trim()
        val endpoint = "$rootUrl/v1beta/models/$cleanModelId:streamGenerateContent?alt=sse"

        val modes = resolveThinkingConfigFallbackChain(cleanModelId)
        var streamedText: String? = null
        for (mode in modes) {
            val attempt = executeStreamRequest(
                endpoint = endpoint,
                apiKey = cleanKey,
                payloadJson = buildGeneratePayload(
                    parts = parts,
                    maxOutputTokens = 2048,
                    thinkingMode = mode,
                    systemInstruction = systemInstruction,
                ).toString(),
                leftContext = leftContext,
                onDelta = onDelta,
            )
            if (attempt.httpCode in 200..299 && attempt.fullText != null) {
                cachedWorkingThinkingMode[cleanModelId.lowercase()] = mode
                streamedText = attempt.fullText
                break
            }
            // Only fall back to the next thinking level on HTTP 400 (unsupported thinkingLevel)
            if (attempt.httpCode != 400) break
        }

        if (streamedText == null) return@withContext null
        val elapsed = SystemClock.uptimeMillis() - t0
        Log.i(
            TAG,
            "Gemini SSE audio ($cleanModelId, ${audio.mimeType}, ${elapsed}ms, ${audio.bytes.size / 1024}KB -> ${streamedText.length} chars)",
        )
        VoicePolishResult(text = streamedText.trim(), usedLlm = true, latencyMs = elapsed)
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

    internal enum class ThinkingConfigMode {
        NONE,
        BUDGET_ZERO,
        LEVEL_MINIMAL,
        LEVEL_LOW,
    }

    private val cachedWorkingThinkingMode = java.util.concurrent.ConcurrentHashMap<String, ThinkingConfigMode>()

    internal fun resolveThinkingConfigFallbackChain(cleanModelId: String): List<ThinkingConfigMode> {
        val lower = cleanModelId.lowercase()
        val baseChain = when {
            lower.startsWith("gemini-2.5") -> listOf(ThinkingConfigMode.BUDGET_ZERO, ThinkingConfigMode.NONE)
            (lower.startsWith("gemini-3") || lower.startsWith("gemini-4")) && lower.contains("pro") ->
                listOf(ThinkingConfigMode.LEVEL_LOW, ThinkingConfigMode.NONE)
            lower.startsWith("gemini-3") || lower.startsWith("gemini-4") ->
                listOf(ThinkingConfigMode.LEVEL_MINIMAL, ThinkingConfigMode.LEVEL_LOW, ThinkingConfigMode.NONE)
            else -> listOf(ThinkingConfigMode.NONE)
        }
        val cached = cachedWorkingThinkingMode[lower]
        return if (cached != null && cached in baseChain) {
            listOf(cached) + baseChain.filter { it != cached }
        } else {
            baseChain
        }
    }

    private const val MAX_CONTEXT_CHARS = 160
    private val TRAILING_BOUNDARY_PUNCTS = setOf('，', '。', '！', '？', ',', '.', '!', '?', '：', ':', '；', ';', '、')

    /**
     * Builds the `systemInstruction` text with strict role & XML separation so Gemini receives
     * up to 160 chars of preceding editor text for domain terms, proper nouns, and punctuation
     * continuity WITHOUT confusing background context for new speech to copy.
     */
    internal fun buildSystemInstruction(leftContext: String): String {
        val ctx = leftContext.trim().takeLast(MAX_CONTEXT_CHARS)
        if (ctx.isEmpty()) return AUDIO_DICTATION_PROMPT
        return buildString {
            append(AUDIO_DICTATION_PROMPT)
            append("\n\n<editor_context_reference readonly=\"true\">\n")
            append(ctx)
            append("\n</editor_context_reference>\n")
            append("严格隔离规则：以上 <editor_context_reference> 是输入框光标之前【已经存在】的历史文字，仅供参考话题背景、中英文专有名词拼写和标点衔接。严禁重复、抄写、改写或补全其中的任何已有文字！你的输出会直接拼接在光标之后，因此只能输出本次音频中新说的内容。")
        }
    }

    private fun buildAudioParts(audio: EncodedAudioPayload): JSONArray {
        val audioB64 = Base64.encodeToString(audio.bytes, Base64.NO_WRAP)
        return JSONArray().apply {
            put(
                JSONObject().put(
                    "inline_data",
                    JSONObject()
                        .put("mime_type", audio.mimeType)
                        .put("data", audioB64),
                )
            )
            put(JSONObject().put("text", "请仅用简体中文（保留英文原词）转写并整理上面这段音频中新说的内容，严禁输出繁体中文，切勿重复参考上文。"))
        }
    }

    /**
     * Deterministic prefix-deduplication safety net: strips any prefix of [output] (>= 3 chars)
     * that repeats a suffix of [leftContext] (both exact matches AND punctuation-altered echoes
     * such as `。` changed to `，`).
     */
    internal fun stripDuplicatePrefix(leftContext: String, output: String): String {
        val trimmedOut = output.trimStart()
        val trimmedLeft = leftContext.trimEnd().takeLast(MAX_CONTEXT_CHARS)
        if (trimmedLeft.length < 3 || trimmedOut.length < 3) return output

        // 1. Exact suffix match against full trimmedLeft (longest first)
        val maxExact = minOf(trimmedLeft.length, trimmedOut.length)
        for (len in maxExact downTo 3) {
            if (trimmedLeft.endsWith(trimmedOut.substring(0, len))) {
                return trimmedOut.substring(len).trimStart()
            }
        }

        // 2. Punctuation-adjusted suffix match (e.g. editor ended with `。`, model echoed with `，`)
        val leftEndsWithPunct = trimmedLeft.last() in TRAILING_BOUNDARY_PUNCTS
        if (leftEndsWithPunct) {
            val baseLeft = trimmedLeft.dropLast(1).trimEnd()
            if (baseLeft.length >= 3) {
                val maxBase = minOf(baseLeft.length, trimmedOut.length)
                for (len in maxBase downTo 3) {
                    if (baseLeft.endsWith(trimmedOut.substring(0, len))) {
                        var rest = trimmedOut.substring(len).trimStart()
                        if (rest.isNotEmpty() && rest[0] in TRAILING_BOUNDARY_PUNCTS) {
                            rest = rest.substring(1).trimStart()
                        }
                        return rest
                    }
                }
            }
        }

        return output
    }

    /**
     * Streaming zero-overhead prefix deduplicator for `streamGenerateContent?alt=sse`.
     *
     * - When the model obeys `systemInstruction` (the normal 99% case), the very first 1-2 chars
     *   diverge from all suffixes of [leftContext] and flush immediately with 0ms added latency.
     * - If the model still echoes a suffix (or all) of [leftContext], holds only while matching
     *   and silently strips the echoed prefix once new dictated content begins.
     */
    internal class StreamingPrefixDeduplicator(private val leftContext: String) {
        private val trimmedLeft = leftContext.trimEnd().takeLast(MAX_CONTEXT_CHARS)
        private val targets: List<String> = buildList {
            if (trimmedLeft.length >= 3) {
                add(trimmedLeft)
                if (trimmedLeft.last() in TRAILING_BOUNDARY_PUNCTS) {
                    val base = trimmedLeft.dropLast(1).trimEnd()
                    if (base.length >= 3) add(base)
                }
            }
        }
        private val maxTargetLen = targets.maxOfOrNull { it.length } ?: 0
        private val pending = StringBuilder()
        private var resolved = targets.isEmpty()

        fun onDelta(delta: String): String {
            if (delta.isEmpty()) return ""
            if (resolved) return delta

            pending.append(delta)
            val buf = pending.toString().trimStart()
            if (buf.isEmpty()) return ""

            // Keep buffering ONLY while `buf` is still a strict prefix of some suffix of `leftContext`
            // (length <= maxTargetLen + 1 to absorb a single trailing echoed punctuation char).
            if (buf.length <= maxTargetLen && isPrefixOfAnyTargetSuffix(buf)) {
                return ""
            }
            if (buf.length == maxTargetLen + 1 &&
                buf.last() in TRAILING_BOUNDARY_PUNCTS &&
                isPrefixOfAnyTargetSuffix(buf.dropLast(1))
            ) {
                return ""
            }

            resolved = true
            pending.setLength(0)
            return stripDuplicatePrefix(trimmedLeft, buf)
        }

        fun finish(): String {
            if (resolved) return ""
            resolved = true
            val buf = pending.toString().trimStart()
            pending.setLength(0)
            if (buf.isEmpty()) return ""
            return stripDuplicatePrefix(trimmedLeft, buf)
        }

        private fun isPrefixOfAnyTargetSuffix(buf: String): Boolean {
            for (target in targets) {
                val maxStart = target.length - 3
                for (start in 0..maxStart) {
                    val suffixLen = target.length - start
                    if (buf.length <= suffixLen && target.regionMatches(start, buf, 0, buf.length)) {
                        return true
                    }
                }
            }
            return false
        }
    }

    private data class StreamAttemptResult(
        val httpCode: Int,
        val fullText: String?,
    )

    private suspend fun executeStreamRequest(
        endpoint: String,
        apiKey: String,
        payloadJson: String,
        leftContext: String,
        onDelta: suspend (String) -> Unit,
    ): StreamAttemptResult {
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                doOutput = true
                setRequestProperty("x-goog-api-key", apiKey)
                setRequestProperty("Accept", "text/event-stream")
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }
            conn.outputStream.use { os ->
                os.write(payloadJson.toByteArray(Charsets.UTF_8))
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                val errBody = conn.errorStream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }.orEmpty()
                Log.w(TAG, "Gemini SSE HTTP $code: ${extractApiErrorMessage(errBody)}")
                return StreamAttemptResult(code, null)
            }

            val accumulated = StringBuilder()
            val dedup = StreamingPrefixDeduplicator(leftContext)
            var emittedAny = false
            conn.inputStream.bufferedReader(Charsets.UTF_8).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    val rawDelta = GeminiSseParser.extractTextDelta(line) ?: continue
                    val simplifiedDelta = ChineseScriptNormalizer.toSimplified(rawDelta)
                    val filtered = dedup.onDelta(simplifiedDelta)
                    val delta = if (!emittedAny) {
                        filtered.trimStart()
                    } else {
                        filtered
                    }
                    if (delta.isNotEmpty()) {
                        emittedAny = true
                        accumulated.append(delta)
                        onDelta(delta)
                    }
                }
            }
            val tail = dedup.finish().let { if (!emittedAny) it.trimStart() else it }
            if (tail.isNotEmpty()) {
                emittedAny = true
                accumulated.append(tail)
                onDelta(tail)
            }
            StreamAttemptResult(code, accumulated.toString())
        } catch (e: Throwable) {
            Log.w(TAG, "Gemini SSE stream failed: ${e.message}")
            StreamAttemptResult(-1, null)
        } finally {
            conn?.disconnect()
        }
    }

    private fun callGenerateContent(
        apiKey: String,
        model: String,
        baseUrl: String,
        parts: JSONArray,
        maxOutputTokens: Int,
        systemInstruction: String? = null,
    ): String? {
        val (code, body) = callGenerateContentWithStatus(
            apiKey = apiKey,
            model = model,
            baseUrl = baseUrl,
            parts = parts,
            maxOutputTokens = maxOutputTokens,
            systemInstruction = systemInstruction,
        )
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
        systemInstruction: String? = null,
    ): Pair<Int, String> {
        val rootUrl = GeminiModelCatalog.normalizeBaseUrl(baseUrl)
        val cleanModel = model.removePrefix("models/").trim()
        val endpoint = "$rootUrl/v1beta/models/$cleanModel:generateContent"

        val modes = resolveThinkingConfigFallbackChain(cleanModel)
        var lastResult: Pair<Int, String> = -1 to "no attempt"
        for (mode in modes) {
            val payload = buildGeneratePayload(parts, maxOutputTokens, mode, systemInstruction)
            val payloadStr = payload.toString()
            var res = httpRequest("POST", endpoint, apiKey, payloadStr, READ_TIMEOUT_MS)
            // Retry once on transient rate limit / server blip / socket timeout during long dictations
            if (res.first == 429 || res.first == 500 || res.first == 502 || res.first == 503 || res.first == 504 || res.first == -1) {
                try {
                    Thread.sleep(600L)
                } catch (_: InterruptedException) {
                    Thread.currentThread().interrupt()
                    return res
                }
                res = httpRequest("POST", endpoint, apiKey, payloadStr, READ_TIMEOUT_MS)
            }
            lastResult = res
            if (res.first in 200..299) {
                cachedWorkingThinkingMode[cleanModel.lowercase()] = mode
                return res
            }
            if (res.first != 400) return res
        }
        return lastResult
    }

    internal fun buildGeneratePayload(
        parts: JSONArray,
        maxOutputTokens: Int,
        thinkingMode: ThinkingConfigMode,
        systemInstruction: String? = null,
    ): JSONObject {
        val genCfg = JSONObject()
            .put("temperature", 0.1)
            .put("maxOutputTokens", maxOutputTokens)
        when (thinkingMode) {
            ThinkingConfigMode.BUDGET_ZERO ->
                genCfg.put("thinkingConfig", JSONObject().put("thinkingBudget", 0))
            ThinkingConfigMode.LEVEL_MINIMAL ->
                genCfg.put("thinkingConfig", JSONObject().put("thinkingLevel", "minimal"))
            ThinkingConfigMode.LEVEL_LOW ->
                genCfg.put("thinkingConfig", JSONObject().put("thinkingLevel", "low"))
            ThinkingConfigMode.NONE -> Unit
        }
        val contents = JSONArray().put(
            JSONObject()
                .put("role", "user")
                .put("parts", parts)
        )
        return JSONObject().apply {
            if (!systemInstruction.isNullOrBlank()) {
                put(
                    "systemInstruction",
                    JSONObject().put(
                        "parts",
                        JSONArray().put(JSONObject().put("text", systemInstruction)),
                    ),
                )
            }
            put("contents", contents)
            put("generationConfig", genCfg)
        }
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

    internal fun parseCandidateText(responseJson: String, trimOutput: Boolean = true): String? {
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
            val out = sb.toString()
            if (trimOutput) out.trim() else out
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

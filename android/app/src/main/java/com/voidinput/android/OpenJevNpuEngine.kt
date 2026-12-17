package com.voidinput.android

import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.ResponseFormat
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.round

/**
 * Curated Pixel 11 / Google Tensor G6 EdgeTPU NPU `.litertlm` model preset metadata.
 */
data class NpuModelPreset(
    val id: String,
    val displayName: String,
    val fileName: String,
    val url: String,
    val expectedBytes: Long,
    val maxContextTokens: Int,
    val openDownload: Boolean,
    val notes: String,
)

/**
 * Runtime configuration passed when initializing the LiteRT-LM Tensor NPU engine.
 */
data class NpuEngineInitConfig(
    val modelPath: String,
    val nativeLibraryDir: String,
    val cacheDir: String? = null,
    val maxNumTokens: Int = 1024,
)

/**
 * Internal abstraction over LiteRT-LM constrained generation so JVM unit tests can verify
 * prompt formatting, LLGuidance regex construction, 0%-hallucination gating, cancellation,
 * and idle unloading without requiring ARM64 EdgeTPU vendor `.so` binaries on the host.
 */
internal interface NpuConstrainedBackend {
    fun isLoaded(modelPath: String): Boolean
    fun ensureLoaded(config: NpuEngineInitConfig): Boolean
    fun generateConstrained(
        systemInstruction: String,
        prompt: String,
        regexPattern: String,
        maxOutputTokens: Int,
    ): String?
    fun cancelInFlight()
    fun unload()
}

/**
 * Hardware capability checks and curated Google Tensor G6 `.litertlm` model registry.
 */
object OpenJevNpuCapabilities {
    private val LITERTLM_MAGIC = byteArrayOf(
        0x4C, 0x49, 0x54, 0x45, 0x52, 0x54, 0x4C, 0x4D, // "LITERTLM"
    )

    val TENSOR_G6_MODELS: List<NpuModelPreset> = listOf(
        NpuModelPreset(
            id = "gemma3-1b-it-tensor-g6-int8",
            displayName = "Gemma 3 1B-IT (Tensor G6 NPU · int8)",
            fileName = "Gemma3-1B-IT_int8_aot_ekv4096_G6.litertlm",
            url = "https://huggingface.co/litert-community/Gemma3-1B-IT-Tensor-NPU/resolve/main/Gemma3-1B-IT_int8_aot_ekv4096_G6.litertlm",
            expectedBytes = 2_110_160_272L,
            maxContextTokens = 4096,
            openDownload = true,
            notes = "Community AOT build verified on retail Pixel 11 Tensor G6; ~2.01 GB, 4096 context.",
        ),
        NpuModelPreset(
            id = "gemma4-e2b-it-tensor-g6",
            displayName = "Gemma 4 E2B-IT (Tensor G6 NPU · Official)",
            fileName = "gemma-4-E2B-it_Google_Tensor_G6.litertlm",
            url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it_Google_Tensor_G6.litertlm",
            expectedBytes = 3_453_960_202L,
            maxContextTokens = 4096,
            openDownload = true,
            notes = "Official Apache-2.0 Google Tensor G6 build with strong Chinese multilingual accuracy.",
        ),
    )

    /**
     * Validate the 8-byte `"LITERTLM"` container magic header.
     */
    fun isValidLiteRtLmMagic(header: ByteArray): Boolean {
        if (header.size < LITERTLM_MAGIC.size) return false
        for (i in LITERTLM_MAGIC.indices) {
            if (header[i] != LITERTLM_MAGIC[i]) return false
        }
        return true
    }

    /**
     * Check whether [file] is an existing, non-trivial `.litertlm` bundle with valid magic bytes.
     */
    fun isValidLiteRtLmFile(file: File): Boolean {
        if (!file.isFile || file.length() < 64L) return false
        return try {
            FileInputStream(file).use { input ->
                val header = ByteArray(LITERTLM_MAGIC.size)
                val read = input.read(header)
                read == LITERTLM_MAGIC.size && isValidLiteRtLmMagic(header)
            }
        } catch (_: Exception) {
            false
        }
    }

    /**
     * Detect presence of Google Tensor EdgeTPU LiteRT vendor shared libraries on device.
     * Uses standard filesystem existence check only (no private APIs or reflection).
     */
    fun hasTensorEdgeTpuVendorLibs(): Boolean {
        return File("/vendor/lib64/libedgetpu_litert.so").exists()
    }
}

/**
 * Pure-Kotlin LLGuidance constraint compiler, concise Chinese prompt builder, and strict
 * 0%-hallucination post-verifier for OpenJev NPU rescoring.
 *
 * Because `litertlm-android:0.20.1` does not expose `runTextScoring` or raw token logits over JNI
 * (and `ScoreTokens` is unimplemented on NPU in LiteRT-LM C++), we use LLGuidance regex constrained
 * decoding (`ResponseFormat.regex`) to restrict every generated token strictly to either:
 *   1. Exact candidates in `question.options`, or
 *   2. Valid per-syllable Hanzi combinations from `question.syllables` (single-pass phonetic lattice).
 */
object OpenJevNpuConstraintBuilder {
    internal const val MAX_NPU_LIVE_QUESTIONS = 4
    internal const val MAX_NPU_COMMITTED_QUESTIONS = 6
    internal const val MAX_SYLLABLE_CHARS_PER_SLOT = 24
    internal const val MAX_SYLLABLE_SPAN_LEN = 12

    /**
     * Synthetic confidence assigned to NPU constrained-decoding edits.
     * Deliberately calibrated at 0.78:
     *   - Clears normal OpenJev slot gates (`minConfidence` 0.55..0.72),
     *   - Remains strictly below high-bar safety guards in `src/ai/openjev.ts`
     *     (0.88 unanchored zh->en homograph, 0.90 unanchored punct, 0.95 non-dict phrase flip)
     *     since constrained decoding does not expose calibrated token logprobs.
     */
    internal const val NPU_EDIT_CONFIDENCE = 0.78
    internal const val NPU_KEEP_CONFIDENCE = 0.85

    internal const val SYSTEM_INSTRUCTION =
        "你是中文与中英混输输入法智能纠错器。根据上下文，严格从给定候选词或同音字中选择最自然通顺的一项，只输出结果本身，不要任何解释。"

    private val REGEX_META_CHARS = setOf(
        '\\', '.', '+', '*', '?', '(', ')', '|', '[', ']', '{', '}', '^', '$', '#', '&', '-', '~',
    )

    /**
     * Escape a literal string for Rust `regex_syntax` (used by LiteRT-LM's LLGuidance parser)
     * and JVM `Regex`. Avoids `\Q...\E`, which Rust `regex_syntax` rejects.
     */
    fun escapeRegexLiteral(literal: String): String {
        val sb = StringBuilder(literal.length + 8)
        for (ch in literal) {
            when (ch) {
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                in REGEX_META_CHARS -> sb.append('\\').append(ch)
                else -> sb.append(ch)
            }
        }
        return sb.toString()
    }

    /**
     * Build an LLGuidance-compatible regex accepting strictly `question.options`
     * (and valid per-syllable Hanzi paths when `question.syllables` is provided).
     */
    fun buildQuestionRegex(
        question: OpenJevPromptFormatter.ParsedChoiceQuestion,
        maxSyllableChars: Int = MAX_SYLLABLE_CHARS_PER_SLOT,
    ): String {
        val branches = LinkedHashSet<String>()
        for (opt in question.options) {
            if (opt.isNotEmpty()) {
                branches.add(escapeRegexLiteral(opt))
            }
        }

        val syls = question.syllables
        if (syls != null && syls.size in 2..MAX_SYLLABLE_SPAN_LEN) {
            val lattice = buildSyllableLatticeRegex(syls, maxSyllableChars)
            if (lattice != null) {
                branches.add(lattice)
            }
        }

        require(branches.isNotEmpty()) { "Question ${question.id} has no valid candidate options" }
        return if (branches.size == 1) {
            branches.first()
        } else {
            branches.joinToString(separator = "|", prefix = "(?:", postfix = ")")
        }
    }

    /**
     * Build a single-pass regex across 1..N questions.
     * - 1 question: bare `buildQuestionRegex(q)` (zero formatting overhead, minimal NPU decode steps).
     * - 2..N questions: `1:<regex0>\n2:<regex1>...` so one prefill scores all slots and LLGuidance
     *   deterministically fast-forwards the index prefixes with zero ambiguity.
     */
    fun buildBatchRegex(
        questions: List<OpenJevPromptFormatter.ParsedChoiceQuestion>,
        maxSyllableChars: Int = MAX_SYLLABLE_CHARS_PER_SLOT,
    ): String {
        require(questions.isNotEmpty()) { "questions must not be empty" }
        if (questions.size == 1) {
            return buildQuestionRegex(questions[0], maxSyllableChars)
        }
        return questions.mapIndexed { idx, q ->
            "${idx + 1}:${buildQuestionRegex(q, maxSyllableChars)}"
        }.joinToString(separator = "\\n")
    }

    /**
     * Build a compact Chinese disambiguation prompt for 1..N questions.
     */
    fun buildBatchPrompt(
        sharedHeader: String,
        questions: List<OpenJevPromptFormatter.ParsedChoiceQuestion>,
    ): String {
        require(questions.isNotEmpty()) { "questions must not be empty" }
        val headerClean = sharedHeader.trim()
        val sb = StringBuilder(256)
        if (headerClean.isNotEmpty() && headerClean != "用户输入：") {
            sb.append(headerClean.removeSuffix("用户输入：").trim()).append('\n')
        }

        if (questions.size == 1) {
            val q = questions[0]
            sb.append("句子：")
                .append(formatBlankedSentence(q))
                .append('\n')
            sb.append("候选：").append(q.options.joinToString(" / ")).append('\n')
            val syls = q.syllables
            if (syls != null && syls.size in 2..MAX_SYLLABLE_SPAN_LEN) {
                sb.append("逐字同音候选：")
                    .append(
                        syls.joinToString(" | ") { chars ->
                            chars.take(6).joinToString("")
                        }
                    )
                    .append('\n')
            }
            sb.append("请直接输出【?】处最通顺的词：")
            return sb.toString()
        }

        sb.append("请按编号选出每个【?】处最通顺的词，每行格式为 编号:词：\n")
        for ((idx, q) in questions.withIndex()) {
            sb.append(idx + 1).append(": ")
                .append(formatBlankedSentence(q))
                .append(" [候选: ")
                .append(q.options.joinToString("/"))
                .append("]\n")
        }
        sb.append("输出：")
        return sb.toString()
    }

    /**
     * Estimate a tight `maxOutputToken` ceiling so even if EOS is delayed, generation stays bounded.
     */
    fun estimateMaxOutputTokens(questions: List<OpenJevPromptFormatter.ParsedChoiceQuestion>): Int {
        var totalChars = 0
        for (q in questions) {
            val maxOptLen = q.options.maxOfOrNull { it.length } ?: 1
            val sylLen = q.syllables?.size ?: 0
            totalChars += maxOf(maxOptLen, sylLen) + 4
        }
        // Each CJK char is typically 1-2 tokens in Gemma SentencePiece; add small safety margin.
        return (totalChars * 2 + 8).coerceIn(12, 160)
    }

    /**
     * Select up to `maxTotal` highest-priority questions for a single NPU pass so prefill + decode
     * remains responsive under continuous mobile typing.
     */
    fun selectQuestionsForNpu(
        parsed: OpenJevPromptFormatter.ParsedSystemOneRequest,
        isCommitted: Boolean,
    ): List<OpenJevPromptFormatter.ParsedChoiceQuestion> {
        val maxTotal = if (isCommitted) MAX_NPU_COMMITTED_QUESTIONS else MAX_NPU_LIVE_QUESTIONS
        val multiOpt = parsed.questions.filter { it.options.size > 1 || (it.syllables?.size ?: 0) >= 2 }
        if (multiOpt.size <= maxTotal) return multiOpt

        fun priorityScore(q: OpenJevPromptFormatter.ParsedChoiceQuestion): Int {
            var score = 0
            if (q.id.startsWith("joint:")) score += 40
            if (q.isHighPriority) score += 30
            if (q.syllables != null && q.syllables.size >= 2) score += 25
            val hasCjk = q.options.any { opt -> opt.any { it in '\u4e00'..'\u9fff' } }
            val hasAscii = q.options.any { opt ->
                opt.any { it in 'A'..'Z' || it in 'a'..'z' } && opt.none { it in '\u4e00'..'\u9fff' }
            }
            if (hasCjk && hasAscii) score += 20
            return score
        }

        val chosenIds = multiOpt
            .sortedWith(compareByDescending<OpenJevPromptFormatter.ParsedChoiceQuestion> { priorityScore(it) }.thenBy { it.origIndex })
            .take(maxTotal)
            .mapTo(HashSet()) { it.id }

        // Preserve original prefix-sorted order for clean prompt layout
        return multiOpt.filter { it.id in chosenIds }
    }

    /**
     * Verify whether [candidate] is strictly allowed for [question] (0% hallucination invariant).
     * Allowed iff [candidate] is an exact member of `question.options` OR matches every position
     * of `question.syllables` by exact Unicode codepoint membership.
     */
    fun isAllowedAnswer(
        candidate: String,
        question: OpenJevPromptFormatter.ParsedChoiceQuestion,
    ): Boolean {
        if (candidate.isEmpty()) return false
        if (question.options.contains(candidate)) return true
        val syls = question.syllables ?: return false
        return matchesSyllableLattice(candidate, syls)
    }

    /**
     * Check whether [candidate] decomposes into exactly `syllables.size` Unicode codepoints where
     * the i-th codepoint string is an exact member of `syllables[i]`.
     */
    fun matchesSyllableLattice(
        candidate: String,
        syllables: List<List<String>>,
    ): Boolean {
        if (syllables.isEmpty() || candidate.isEmpty()) return false
        val codePoints = ArrayList<String>(syllables.size)
        var offset = 0
        while (offset < candidate.length) {
            val cp = candidate.codePointAt(offset)
            codePoints.add(String(Character.toChars(cp)))
            offset += Character.charCount(cp)
            if (codePoints.size > syllables.size) return false
        }
        if (codePoints.size != syllables.size) return false
        for (i in syllables.indices) {
            if (!syllables[i].contains(codePoints[i])) return false
        }
        return true
    }

    /**
     * Parse raw model output and enforce the hard 0%-hallucination verification gate.
     * Any malformed or out-of-vocabulary answer is strictly dropped (never propagated).
     */
    fun parseAndVerifyOutput(
        rawOutput: String,
        questions: List<OpenJevPromptFormatter.ParsedChoiceQuestion>,
    ): Map<String, OpenJevPromptFormatter.ChoiceResult> {
        if (questions.isEmpty()) return emptyMap()
        val trimmed = rawOutput.trim()
        if (trimmed.isEmpty()) return emptyMap()

        val verified = LinkedHashMap<String, OpenJevPromptFormatter.ChoiceResult>(questions.size)

        if (questions.size == 1) {
            val q = questions[0]
            val candidate = trimmed.lineSequence().firstOrNull()?.trim().orEmpty()
            if (isAllowedAnswer(candidate, q)) {
                verified[q.id] = buildChoiceResult(candidate, q)
            }
            return verified
        }

        val parsedByIndex = HashMap<Int, String>(questions.size)
        for (rawLine in trimmed.lineSequence()) {
            val line = rawLine.trim()
            if (line.isEmpty()) continue
            val colonIdx = line.indexOf(':')
            if (colonIdx <= 0) continue
            val oneBased = line.substring(0, colonIdx).trim().toIntOrNull() ?: continue
            val idx = oneBased - 1
            if (idx !in questions.indices) continue
            val value = line.substring(colonIdx + 1).trim()
            if (value.isNotEmpty() && !parsedByIndex.containsKey(idx)) {
                parsedByIndex[idx] = value
            }
        }

        for ((idx, q) in questions.withIndex()) {
            val candidate = parsedByIndex[idx] ?: continue
            if (isAllowedAnswer(candidate, q)) {
                verified[q.id] = buildChoiceResult(candidate, q)
            }
        }
        return verified
    }

    private fun buildSyllableLatticeRegex(
        syllables: List<List<String>>,
        maxPerSlot: Int,
    ): String? {
        val sb = StringBuilder()
        for (slot in syllables) {
            val unique = LinkedHashSet<String>()
            for (ch in slot) {
                if (ch.isNotEmpty()) {
                    unique.add(escapeRegexLiteral(ch))
                    if (unique.size >= maxPerSlot) break
                }
            }
            if (unique.isEmpty()) return null
            if (unique.size == 1) {
                sb.append(unique.first())
            } else {
                sb.append("(?:")
                var first = true
                for (u in unique) {
                    if (!first) sb.append('|')
                    sb.append(u)
                    first = false
                }
                sb.append(')')
            }
        }
        return sb.toString()
    }

    private fun formatBlankedSentence(q: OpenJevPromptFormatter.ParsedChoiceQuestion): String {
        val left = q.prefix.takeLast(40)
        val right = OpenJevPromptFormatter.trimSuffixForScoring(q.suffix, maxUnits = 16)
        return OpenJevPromptFormatter.joinWithNaturalSpace(
            prefix = left,
            option = "【?】",
            suffix = right,
            suffixHadSpace = q.suffixHadSpace,
            prefixHadSpace = q.prefixHadSpace,
            glueLeft = q.glueLeft,
            glueRight = q.glueRight,
        )
    }

    private fun buildChoiceResult(
        chosen: String,
        question: OpenJevPromptFormatter.ParsedChoiceQuestion,
    ): OpenJevPromptFormatter.ChoiceResult {
        val isKeep = question.current.isNotEmpty() && chosen == question.current
        val topConf = if (isKeep) NPU_KEEP_CONFIDENCE else NPU_EDIT_CONFIDENCE

        val keys = LinkedHashSet<String>(question.options.size + 1)
        keys.add(chosen)
        for (opt in question.options) {
            if (opt.isNotEmpty()) keys.add(opt)
        }

        val probs = LinkedHashMap<String, Double>(keys.size)
        if (keys.size == 1) {
            probs[chosen] = 1.0
            return OpenJevPromptFormatter.ChoiceResult(
                answer = chosen,
                confidence = 1.0,
                probabilities = probs,
            )
        }

        val remaining = (1.0 - topConf).coerceAtLeast(0.0)
        val otherShare = round4(remaining / (keys.size - 1))
        for (k in keys) {
            probs[k] = if (k == chosen) round4(topConf) else otherShare
        }
        return OpenJevPromptFormatter.ChoiceResult(
            answer = chosen,
            confidence = round4(topConf),
            probabilities = probs,
        )
    }

    private fun round4(value: Double): Double = round(value * 10000.0) / 10000.0
}

/**
 * Production LiteRT-LM (`0.20.1`) backend driving Google Tensor G6 EdgeTPU NPU via
 * `Backend.NPU(nativeLibraryDir)` + LLGuidance `ResponseFormat.regex(...)`.
 */
internal class LiteRtLmNpuBackend : NpuConstrainedBackend {
    private val stateLock = Any()

    @Volatile
    private var engine: Engine? = null

    @Volatile
    private var loadedModelPath: String? = null

    @Volatile
    private var cachedTemplateConversation: Conversation? = null

    @Volatile
    private var cachedSystemInstruction: String? = null

    @Volatile
    private var activeConversation: Conversation? = null

    override fun isLoaded(modelPath: String): Boolean {
        synchronized(stateLock) {
            return engine?.isInitialized() == true && loadedModelPath == modelPath
        }
    }

    override fun ensureLoaded(config: NpuEngineInitConfig): Boolean {
        synchronized(stateLock) {
            if (engine?.isInitialized() == true && loadedModelPath == config.modelPath) {
                return true
            }
            unloadLocked()

            val modelFile = File(config.modelPath)
            if (!OpenJevNpuCapabilities.isValidLiteRtLmFile(modelFile)) {
                return false
            }

            return try {
                val t0 = System.nanoTime()
                val engineConfig = EngineConfig(
                    modelPath = config.modelPath,
                    backend = Backend.NPU(nativeLibraryDir = config.nativeLibraryDir),
                    maxNumTokens = config.maxNumTokens,
                    cacheDir = config.cacheDir,
                )
                val newEngine = Engine(engineConfig)
                newEngine.initialize()
                engine = newEngine
                loadedModelPath = config.modelPath
                val loadMs = (System.nanoTime() - t0) / 1_000_000L
                logNpuInfo("Loaded Tensor NPU model ${modelFile.name} in ${loadMs}ms (maxTokens=${config.maxNumTokens})")
                true
            } catch (t: Throwable) {
                logNpuWarn("Failed to load Tensor NPU model ${modelFile.name}: ${t.javaClass.simpleName}: ${t.message}")
                unloadLocked()
                false
            }
        }
    }

    override fun generateConstrained(
        systemInstruction: String,
        prompt: String,
        regexPattern: String,
        maxOutputTokens: Int,
    ): String? {
        val currentEngine = synchronized(stateLock) { engine } ?: return null
        if (!currentEngine.isInitialized()) return null

        val convConfig = ConversationConfig(
            systemInstruction = Contents.of(systemInstruction),
            samplerConfig = SamplerConfig(
                topK = 1,
                topP = 1.0,
                temperature = 0.0,
                seed = 42,
            ),
            prefillPrefaceOnInit = true,
            maxOutputToken = maxOutputTokens,
            thinkingConfig = ThinkingConfig(enableThinking = false),
            enableResponseFormat = true,
        )

        val conversation = acquireFreshConversation(currentEngine, systemInstruction, convConfig)
            ?: return null

        activeConversation = conversation
        return try {
            val t0 = System.nanoTime()
            val reply: Message = conversation.sendMessage(
                message = Message.user(prompt),
                maxOutputToken = maxOutputTokens,
                thinkingConfig = ThinkingConfig(enableThinking = false),
                responseFormat = ResponseFormat.regex(regexPattern),
            )
            val text = extractMessageText(reply)
            val ms = (System.nanoTime() - t0) / 1_000_000L
            logNpuInfo("NPU constrained decode (${ms}ms, maxTok=$maxOutputTokens): ${text.replace("\n", "\\n")}")
            text
        } catch (t: Throwable) {
            logNpuWarn("NPU constrained decode failed: ${t.javaClass.simpleName}: ${t.message}")
            null
        } finally {
            activeConversation = null
            try {
                conversation.close()
            } catch (_: Throwable) {
                // Ignore close failures on cancelled/errored sessions
            }
        }
    }

    override fun cancelInFlight() {
        val conv = activeConversation ?: return
        try {
            conv.cancelProcess()
        } catch (_: Throwable) {
            // Best-effort cancellation
        }
    }

    override fun unload() {
        synchronized(stateLock) {
            unloadLocked()
        }
    }

    /**
     * Reuse a pre-warmed system-instruction KV prefix via `Conversation.clone()` when the loaded
     * `.litertlm` model supports `CloneContext`; otherwise fall back cleanly to a fresh session.
     */
    private fun acquireFreshConversation(
        currentEngine: Engine,
        systemInstruction: String,
        config: ConversationConfig,
    ): Conversation? {
        synchronized(stateLock) {
            val existingTemplate = cachedTemplateConversation
            if (existingTemplate != null && existingTemplate.isAlive && cachedSystemInstruction == systemInstruction) {
                try {
                    return existingTemplate.clone()
                } catch (_: Throwable) {
                    // AOT static-shape NPU bundles may not support CloneContext; discard template and fall back.
                    try {
                        existingTemplate.close()
                    } catch (_: Throwable) {
                    }
                    cachedTemplateConversation = null
                    cachedSystemInstruction = null
                }
            } else if (existingTemplate != null) {
                try {
                    existingTemplate.close()
                } catch (_: Throwable) {
                }
                cachedTemplateConversation = null
                cachedSystemInstruction = null
            }
        }

        return try {
            val fresh = currentEngine.createConversation(config)
            // Attempt once to clone so future requests skip system-instruction prefill if supported.
            try {
                val cloned = fresh.clone()
                synchronized(stateLock) {
                    if (engine === currentEngine) {
                        cachedTemplateConversation = fresh
                        cachedSystemInstruction = systemInstruction
                    } else {
                        fresh.close()
                    }
                }
                cloned
            } catch (_: Throwable) {
                fresh
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun extractMessageText(message: Message): String {
        val sb = StringBuilder()
        for (part in message.contents.contents) {
            if (part is Content.Text) {
                sb.append(part.text)
            }
        }
        return sb.toString()
    }

    private fun logNpuInfo(message: String) {
        try {
            Log.i("VoidInputOpenJevNpu", message)
        } catch (_: Throwable) {
            // Host JVM unit tests without Android Log implementation
        }
    }

    private fun logNpuWarn(message: String) {
        try {
            Log.w("VoidInputOpenJevNpu", message)
        } catch (_: Throwable) {
            // Host JVM unit tests without Android Log implementation
        }
    }

    private fun unloadLocked() {
        activeConversation?.let {
            try {
                it.cancelProcess()
            } catch (_: Throwable) {
            }
        }
        activeConversation = null

        cachedTemplateConversation?.let {
            try {
                it.close()
            } catch (_: Throwable) {
            }
        }
        cachedTemplateConversation = null
        cachedSystemInstruction = null

        engine?.let {
            try {
                it.close()
            } catch (_: Throwable) {
            }
        }
        engine = null
        loadedModelPath = null
    }
}

/**
 * Process-wide singleton managing on-device **Google Tensor G6 EdgeTPU NPU** rescoring via
 * LiteRT-LM (`com.google.ai.edge.litertlm:litertlm-android:0.20.1`) + LLGuidance constrained decoding.
 *
 * Mirrors [OpenJevLocalEngine]'s `/v1/systemone` contract, lock-free keystroke cancellation,
 * post-commit protection (`cancelLiveInFlight`), and idle unloading so the IME service can route
 * seamlessly between CPU GGUF (`OpenJevLocalEngine`) and Tensor NPU (`OpenJevNpuEngine`).
 */
object OpenJevNpuEngine {
    private val inferenceExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "voidinput-openjev-npu").apply { isDaemon = true }
    }
    private val engineDispatcher = inferenceExecutor.asCoroutineDispatcher()

    private val pendingCancelEpoch = AtomicLong(0L)
    private val committedInFlightCount = AtomicInteger(0)

    internal const val DEFAULT_IDLE_UNLOAD_DELAY_MS = 5 * 60 * 1000L

    @Volatile
    internal var idleUnloadDelayMs: Long = DEFAULT_IDLE_UNLOAD_DELAY_MS

    @Volatile
    internal var onIdleUnloadTriggeredForTest: (() -> Unit)? = null

    @Volatile
    internal var backend: NpuConstrainedBackend = LiteRtLmNpuBackend()

    private val idleScheduler = Executors.newSingleThreadScheduledExecutor { runnable ->
        Thread(runnable, "voidinput-openjev-npu-idle").apply { isDaemon = true }
    }
    private val idleLock = Any()
    private var idleUnloadFuture: ScheduledFuture<*>? = null

    @Volatile
    private var loadedModelPath: String? = null

    fun isModelLoaded(): Boolean {
        val path = loadedModelPath ?: return false
        return backend.isLoaded(path)
    }

    fun scheduleIdleUnload() {
        val delayMs = idleUnloadDelayMs.coerceAtLeast(1L)
        synchronized(idleLock) {
            idleUnloadFuture?.cancel(false)
            idleUnloadFuture = idleScheduler.schedule(
                {
                    onIdleUnloadTriggeredForTest?.invoke()
                    unload()
                },
                delayMs,
                TimeUnit.MILLISECONDS,
            )
        }
    }

    fun cancelIdleUnload() {
        synchronized(idleLock) {
            idleUnloadFuture?.cancel(false)
            idleUnloadFuture = null
        }
    }

    /**
     * Lock-free cancellation safe to invoke from the UI thread on every keystroke.
     */
    fun cancelInFlight() {
        pendingCancelEpoch.incrementAndGet()
        backend.cancelInFlight()
    }

    /**
     * Cancel in-flight live composing rescore without aborting an active post-commit clause heal.
     */
    fun cancelLiveInFlight() {
        if (committedInFlightCount.get() > 0) return
        cancelInFlight()
    }

    /**
     * Pre-load the Tensor NPU `.litertlm` bundle off the main thread.
     */
    fun warmUp(config: NpuEngineInitConfig) {
        if (loadedModelPath == config.modelPath && backend.isLoaded(config.modelPath)) return
        cancelIdleUnload()
        inferenceExecutor.execute {
            try {
                if (backend.ensureLoaded(config)) {
                    loadedModelPath = config.modelPath
                }
            } catch (_: Throwable) {
                // Best-effort warmup
            } finally {
                if (isModelLoaded()) {
                    scheduleIdleUnload()
                }
            }
        }
    }

    /**
     * Score a `/v1/systemone` request JSON on Google Tensor NPU using LLGuidance constrained decoding
     * with strict 0%-hallucination post-verification.
     *
     * Returns `null` if cancelled, model fails to initialize, or no valid answers pass verification.
     */
    suspend fun score(
        config: NpuEngineInitConfig,
        requestJson: String,
        isCommitted: Boolean = false,
    ): String? {
        if (isCommitted) {
            committedInFlightCount.incrementAndGet()
        }
        val capturedEpoch = pendingCancelEpoch.get()
        cancelIdleUnload()
        try {
            return withContext(engineDispatcher) {
                try {
                    if (!isCommitted && capturedEpoch != pendingCancelEpoch.get()) {
                        return@withContext null
                    }
                    val parsed = OpenJevPromptFormatter.parseSystemOneRequest(requestJson)
                        ?: return@withContext null
                    if (parsed.questions.isEmpty()) {
                        return@withContext null
                    }

                    val resultsById = HashMap<String, OpenJevPromptFormatter.ChoiceResult>(parsed.questions.size)
                    for (q in parsed.questions) {
                        if (q.options.size == 1 && (q.syllables?.size ?: 0) < 2) {
                            val onlyOpt = q.options[0]
                            resultsById[q.id] = OpenJevPromptFormatter.ChoiceResult(
                                answer = onlyOpt,
                                confidence = 1.0,
                                probabilities = linkedMapOf(onlyOpt to 1.0),
                            )
                        }
                    }

                    val npuQuestions = OpenJevNpuConstraintBuilder.selectQuestionsForNpu(parsed, isCommitted)
                    val t0 = System.nanoTime()

                    if (npuQuestions.isNotEmpty()) {
                        if (!backend.ensureLoaded(config)) {
                            return@withContext null
                        }
                        loadedModelPath = config.modelPath
                        if (!isCommitted && capturedEpoch != pendingCancelEpoch.get()) {
                            return@withContext null
                        }

                        val prompt = OpenJevNpuConstraintBuilder.buildBatchPrompt(
                            sharedHeader = parsed.sharedHeader,
                            questions = npuQuestions,
                        )
                        val regexPattern = OpenJevNpuConstraintBuilder.buildBatchRegex(npuQuestions)
                        val maxTokens = OpenJevNpuConstraintBuilder.estimateMaxOutputTokens(npuQuestions)

                        val rawOutput = backend.generateConstrained(
                            systemInstruction = OpenJevNpuConstraintBuilder.SYSTEM_INSTRUCTION,
                            prompt = prompt,
                            regexPattern = regexPattern,
                            maxOutputTokens = maxTokens,
                        ) ?: return@withContext null

                        if (!isCommitted && capturedEpoch != pendingCancelEpoch.get()) {
                            return@withContext null
                        }

                        val verified = OpenJevNpuConstraintBuilder.parseAndVerifyOutput(rawOutput, npuQuestions)
                        resultsById.putAll(verified)
                    }

                    if (resultsById.isEmpty()) {
                        return@withContext null
                    }

                    val orderedAnswers = LinkedHashMap<String, OpenJevPromptFormatter.ChoiceResult>(parsed.originalOrderIds.size)
                    for (qid in parsed.originalOrderIds) {
                        val res = resultsById[qid] ?: continue
                        orderedAnswers[qid] = res
                    }
                    if (orderedAnswers.isEmpty()) {
                        return@withContext null
                    }

                    val latencyMs = (System.nanoTime() - t0) / 1_000_000.0
                    OpenJevPromptFormatter.formatSystemOneResponseJson(
                        modelName = "${parsed.model}-npu",
                        latencyMs = latencyMs,
                        answers = orderedAnswers,
                    )
                } finally {
                    if (isModelLoaded()) {
                        scheduleIdleUnload()
                    }
                }
            }
        } finally {
            if (isCommitted) {
                committedInFlightCount.decrementAndGet()
            }
        }
    }

    /**
     * Run two Chinese disambiguation probes on the Tensor NPU backend and report predictions + latency.
     */
    suspend fun runSelfTest(config: NpuEngineInitConfig): OpenJevSelfTestResult {
        cancelIdleUnload()
        return withContext(engineDispatcher) {
            try {
                if (!backend.ensureLoaded(config)) {
                    return@withContext OpenJevSelfTestResult(
                        ok = false,
                        summary = "LiteRT-LM NPU 模型加载失败（请检查 .litertlm 文件与 Tensor NPU 运行时）",
                    )
                }
                loadedModelPath = config.modelPath

                val q1 = OpenJevPromptFormatter.ParsedChoiceQuestion(
                    id = "npu_self_1",
                    origIndex = 0,
                    prefix = "我",
                    suffix = "删除",
                    options = listOf("按", "案", "安"),
                    prefixHadSpace = false,
                    suffixHadSpace = false,
                    current = "案",
                )
                val q2 = OpenJevPromptFormatter.ParsedChoiceQuestion(
                    id = "npu_self_2",
                    origIndex = 1,
                    prefix = "不知道问题是",
                    suffix = "哪里",
                    options = listOf("出在", "处在"),
                    prefixHadSpace = false,
                    suffixHadSpace = false,
                    current = "处在",
                )
                val probes = listOf(q1, q2)
                val prompt = OpenJevNpuConstraintBuilder.buildBatchPrompt("用户输入：", probes)
                val regex = OpenJevNpuConstraintBuilder.buildBatchRegex(probes)
                val maxTokens = OpenJevNpuConstraintBuilder.estimateMaxOutputTokens(probes)

                val t0 = System.nanoTime()
                val raw = backend.generateConstrained(
                    systemInstruction = OpenJevNpuConstraintBuilder.SYSTEM_INSTRUCTION,
                    prompt = prompt,
                    regexPattern = regex,
                    maxOutputTokens = maxTokens,
                ) ?: return@withContext OpenJevSelfTestResult(
                    ok = false,
                    summary = "NPU 约束解码推理被取消或失败",
                )
                val totalMs = (System.nanoTime() - t0) / 1_000_000.0
                val verified = OpenJevNpuConstraintBuilder.parseAndVerifyOutput(raw, probes)
                val res1 = verified[q1.id]
                val res2 = verified[q2.id]
                if (res1 == null || res2 == null) {
                    return@withContext OpenJevSelfTestResult(
                        ok = false,
                        summary = "NPU 输出未通过零幻觉校验: $raw",
                        latencyMs = totalMs,
                    )
                }

                val summary = "NPU: 我${res1.answer}删除 · ${res2.answer} · ${totalMs.toInt()}ms"
                OpenJevSelfTestResult(
                    ok = true,
                    summary = summary,
                    latencyMs = totalMs,
                    cases = listOf(
                        OpenJevSelfTestCase("我[按/案/安]删除", res1.answer, res1.confidence),
                        OpenJevSelfTestCase("不知道问题是[出在/处在]哪里", res2.answer, res2.confidence),
                    ),
                )
            } finally {
                if (isModelLoaded()) {
                    scheduleIdleUnload()
                }
            }
        }
    }

    fun unload() {
        cancelIdleUnload()
        cancelInFlight()
        inferenceExecutor.execute {
            loadedModelPath = null
            backend.unload()
        }
    }

    suspend fun unloadAndAwait() {
        cancelIdleUnload()
        cancelInFlight()
        withContext(engineDispatcher) {
            loadedModelPath = null
            backend.unload()
        }
    }

    internal fun resetForTest(testBackend: NpuConstrainedBackend) {
        cancelIdleUnload()
        pendingCancelEpoch.set(0L)
        committedInFlightCount.set(0)
        idleUnloadDelayMs = DEFAULT_IDLE_UNLOAD_DELAY_MS
        onIdleUnloadTriggeredForTest = null
        loadedModelPath = null
        backend = testBackend
    }
}

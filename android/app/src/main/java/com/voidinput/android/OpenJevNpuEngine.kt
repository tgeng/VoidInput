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
 * Direct-logprob System-1 NPU backend backed by native LiteRT `CompiledModel` (`libvoidinput_litert_npu.so`),
 * bypassing LiteRT-LM's generative chat wrapper to read raw `[1, seq_len, vocab_size]` logits directly.
 */
internal interface NpuDirectLogprobBackend {
    fun isAvailable(): Boolean
    fun isLoaded(modelPath: String): Boolean
    fun ensureLoaded(config: NpuEngineInitConfig): Boolean
    fun getCurrentGen(): Long
    fun getBackendInfo(): String
    fun auditSpans(
        fullPrompt: String,
        spanStartBytes: IntArray,
        spanEndBytes: IntArray,
        expectedGen: Long,
    ): DoubleArray?
    fun scoreCandidates(
        prefix: String,
        tails: Array<String>,
        expectedGen: Long,
    ): DoubleArray?
    fun scoreCandidatesWithSpanStats(
        prefix: String,
        beamPrefix: String,
        tails: Array<String>,
        optTexts: Array<String>,
        expectedGen: Long,
    ): DoubleArray?
    fun phoneticBeamSearch(
        beamPrefix: String,
        syllables: Array<Array<String>>,
        topFinal: Int,
        expectedGen: Long,
    ): Array<String>?
    fun cancelInFlight()
    fun unload()
}

/**
 * Hardware capability checks and curated Google Tensor G6 `.litertlm` / System-1 `.tflite` registry.
 */
object OpenJevNpuCapabilities {
    private val LITERTLM_MAGIC = byteArrayOf(
        0x4C, 0x49, 0x54, 0x45, 0x52, 0x54, 0x4C, 0x4D, // "LITERTLM"
    )
    private val TFLITE_MAGIC = byteArrayOf(
        0x54, 0x46, 0x4C, 0x33, // "TFL3" at offset 4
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
     * Validate a TFLite/LiteRT FlatBuffer header (`"TFL3"` file identifier at bytes 4..7).
     */
    fun isValidTfLiteMagic(header: ByteArray): Boolean {
        if (header.size < 8) return false
        for (i in TFLITE_MAGIC.indices) {
            if (header[4 + i] != TFLITE_MAGIC[i]) return false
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

    fun isValidTfLiteFile(file: File): Boolean {
        if (!file.isFile || file.length() < 64L) return false
        return try {
            FileInputStream(file).use { input ->
                val header = ByteArray(8)
                val read = input.read(header)
                read == 8 && isValidTfLiteMagic(header)
            }
        } catch (_: Exception) {
            false
        }
    }

    /**
     * Check whether [file] is a valid System-1 LiteRT split-cache NPU bundle:
     *   - A directory containing a main `.tflite` model (`model*.tflite`) and `tokenizer.json`, OR
     *   - A `.tflite` model file with a sibling `tokenizer.json` in the same or parent directory.
     */
    fun isValidSystemOneLiteRtBundle(file: File): Boolean {
        if (!file.exists()) return false
        if (file.isDirectory) {
            val hasTok = File(file, "tokenizer.json").isFile ||
                (file.parentFile?.let { File(it, "tokenizer.json").isFile } == true)
            if (!hasTok) return false
            val preferred = listOf(
                "model_decode_aot_g6.tflite",
                "model_decode.tflite",
                "model_quantized_aot_compiled.tflite",
                "model_aot_compiled.tflite",
                "model_quantized.tflite",
                "model.tflite",
            )
            for (name in preferred) {
                val cand = File(file, name)
                if (isValidTfLiteFile(cand)) return true
            }
            val anyMain = file.listFiles()?.any { f ->
                f.isFile &&
                    f.name.endsWith(".tflite", ignoreCase = true) &&
                    !f.name.contains("embedder", ignoreCase = true) &&
                    !f.name.contains("aux", ignoreCase = true) &&
                    isValidTfLiteFile(f)
            } ?: false
            return anyMain
        }
        if (file.isFile && file.name.endsWith(".tflite", ignoreCase = true) && isValidTfLiteFile(file)) {
            val dir = file.parentFile ?: return false
            return File(dir, "tokenizer.json").isFile ||
                (dir.parentFile?.let { File(it, "tokenizer.json").isFile } == true)
        }
        return false
    }

    fun isValidAnyNpuModel(file: File): Boolean =
        isValidLiteRtLmFile(file) || isValidSystemOneLiteRtBundle(file)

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
 * Production System-1 Direct-Logprob NPU backend driving LiteRT C `CompiledModel` directly
 * (`libvoidinput_litert_npu.so` -> `libLiteRt.so` + `libLiteRtDispatch_GoogleTensor.so`).
 *
 * Bypasses LiteRT-LM's generative chat wrapper to read raw logits for Stage-1 surprisal audit,
 * shared-KV conditional logprob candidate scoring, and phonetic-constrained beam search.
 */
internal class LiteRtDirectNpuBackend : NpuDirectLogprobBackend {
    private val stateLock = Any()

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var loadedModelPath: String? = null

    override fun isAvailable(): Boolean = OpenJevLiteRtNpuNative.isAvailable

    override fun isLoaded(modelPath: String): Boolean {
        synchronized(stateLock) {
            return nativeHandle != 0L && loadedModelPath == modelPath
        }
    }

    override fun ensureLoaded(config: NpuEngineInitConfig): Boolean {
        synchronized(stateLock) {
            if (nativeHandle != 0L && loadedModelPath == config.modelPath) {
                return true
            }
            unloadLocked()
            if (!OpenJevLiteRtNpuNative.isAvailable) return false

            val bundleFile = File(config.modelPath)
            if (!OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(bundleFile)) {
                return false
            }

            val t0 = System.nanoTime()
            val handle = OpenJevLiteRtNpuNative.nativeLoadModel(
                modelPath = config.modelPath,
                nativeLibraryDir = config.nativeLibraryDir,
                cacheDir = config.cacheDir.orEmpty(),
            )
            if (handle == 0L) {
                logDirectWarn("Failed to load LiteRT System-1 NPU bundle: ${config.modelPath}")
                return false
            }
            nativeHandle = handle
            loadedModelPath = config.modelPath
            val ms = (System.nanoTime() - t0) / 1_000_000L
            logDirectInfo("Loaded LiteRT System-1 NPU bundle in ${ms}ms: ${OpenJevLiteRtNpuNative.nativeGetBackendInfo(handle)}")
            return true
        }
    }

    override fun getCurrentGen(): Long {
        val h = nativeHandle
        return if (h != 0L) OpenJevLiteRtNpuNative.nativeGetCurrentGen(h) else 0L
    }

    override fun getBackendInfo(): String {
        val h = nativeHandle
        return if (h != 0L) OpenJevLiteRtNpuNative.nativeGetBackendInfo(h) else "unloaded"
    }

    override fun auditSpans(
        fullPrompt: String,
        spanStartBytes: IntArray,
        spanEndBytes: IntArray,
        expectedGen: Long,
    ): DoubleArray? {
        val h = nativeHandle
        if (h == 0L) return null
        return OpenJevLiteRtNpuNative.nativeNpuAuditSpans(h, fullPrompt, spanStartBytes, spanEndBytes, expectedGen)
    }

    override fun scoreCandidates(
        prefix: String,
        tails: Array<String>,
        expectedGen: Long,
    ): DoubleArray? {
        val h = nativeHandle
        if (h == 0L) return null
        return OpenJevLiteRtNpuNative.nativeNpuScoreCandidates(h, prefix, tails, expectedGen)
    }

    override fun scoreCandidatesWithSpanStats(
        prefix: String,
        beamPrefix: String,
        tails: Array<String>,
        optTexts: Array<String>,
        expectedGen: Long,
    ): DoubleArray? {
        val h = nativeHandle
        if (h == 0L) return null
        return OpenJevLiteRtNpuNative.nativeNpuScoreCandidatesWithSpanStats(
            h, prefix, beamPrefix, tails, optTexts, expectedGen,
        )
    }

    override fun phoneticBeamSearch(
        beamPrefix: String,
        syllables: Array<Array<String>>,
        topFinal: Int,
        expectedGen: Long,
    ): Array<String>? {
        val h = nativeHandle
        if (h == 0L) return null
        return OpenJevLiteRtNpuNative.nativeNpuPhoneticBeamSearch(h, beamPrefix, syllables, topFinal, expectedGen)
    }

    override fun cancelInFlight() {
        val h = nativeHandle
        if (h != 0L) {
            OpenJevLiteRtNpuNative.nativeCancel(h)
        }
    }

    override fun unload() {
        synchronized(stateLock) {
            unloadLocked()
        }
    }

    private fun unloadLocked() {
        val h = nativeHandle
        nativeHandle = 0L
        loadedModelPath = null
        if (h != 0L) {
            OpenJevLiteRtNpuNative.nativeRelease(h)
        }
    }

    private fun logDirectInfo(message: String) {
        try {
            Log.i("VoidInputOpenJevNpu", message)
        } catch (_: Throwable) {
        }
    }

    private fun logDirectWarn(message: String) {
        try {
            Log.w("VoidInputOpenJevNpu", message)
        } catch (_: Throwable) {
        }
    }
}

/**
 * Process-wide singleton managing on-device **Google Tensor G6 EdgeTPU NPU** rescoring via:
 *   1. **System-1 Direct-Logprob LiteRT `CompiledModel` Engine** (`LiteRtDirectNpuBackend`) for
 *      exported Qwen3 split-cache `.tflite` bundles (raw logits, Stage-1 AuditSpans, shared-KV
 *      SpanStats, and phonetic-constrained beam search — 0% hallucination); and
 *   2. **LiteRT-LM Constrained Generation** (`LiteRtLmNpuBackend`) for `.litertlm` packages
 *      (e.g., Gemma 4 E2B / Gemma 3 1B) with full backward compatibility.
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
    private const val MAX_BEAM_CACHE_ENTRIES = 32

    @Volatile
    internal var idleUnloadDelayMs: Long = DEFAULT_IDLE_UNLOAD_DELAY_MS

    @Volatile
    internal var onIdleUnloadTriggeredForTest: (() -> Unit)? = null

    @Volatile
    internal var backend: NpuConstrainedBackend = LiteRtLmNpuBackend()

    @Volatile
    internal var directBackend: NpuDirectLogprobBackend = LiteRtDirectNpuBackend()

    @Volatile
    private var directBackendForcedForTest: Boolean = false

    private val idleScheduler = Executors.newSingleThreadScheduledExecutor { runnable ->
        Thread(runnable, "voidinput-openjev-npu-idle").apply { isDaemon = true }
    }
    private val idleLock = Any()
    private var idleUnloadFuture: ScheduledFuture<*>? = null

    private val beamCacheLock = Any()
    private val beamResultCache = object : LinkedHashMap<String, List<String>>(MAX_BEAM_CACHE_ENTRIES, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, List<String>>?): Boolean {
            return size > MAX_BEAM_CACHE_ENTRIES
        }
    }

    @Volatile
    private var loadedModelPath: String? = null

    @Volatile
    private var loadedIsDirect: Boolean = false

    internal fun shouldUseDirectBackend(modelPath: String): Boolean {
        if (directBackendForcedForTest) return true
        val lower = modelPath.lowercase()
        if (lower.endsWith(".litertlm")) return false
        if (lower.endsWith(".tflite")) return true
        val f = File(modelPath)
        return f.isDirectory || OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(f)
    }

    fun isModelLoaded(): Boolean {
        val path = loadedModelPath ?: return false
        return if (loadedIsDirect) directBackend.isLoaded(path) else backend.isLoaded(path)
    }

    private fun buildBeamCacheKey(modelPath: String, beamPrefix: String, syllables: List<List<String>>): String {
        val sb = StringBuilder(beamPrefix.length + syllables.size * 12 + 32)
        sb.append(modelPath).append('\u0000').append(beamPrefix.takeLast(80)).append('\u0000')
        for (syl in syllables) {
            for (ch in syl) sb.append(ch)
            sb.append('|')
        }
        return sb.toString()
    }

    private fun getCachedBeamResult(key: String): List<String>? = synchronized(beamCacheLock) {
        beamResultCache[key]
    }

    private fun putCachedBeamResult(key: String, results: List<String>) {
        synchronized(beamCacheLock) {
            beamResultCache[key] = results
        }
    }

    private fun clearBeamCache() {
        synchronized(beamCacheLock) {
            beamResultCache.clear()
        }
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
        directBackend.cancelInFlight()
    }

    /**
     * Cancel in-flight live composing rescore without aborting an active post-commit clause heal.
     */
    fun cancelLiveInFlight() {
        if (committedInFlightCount.get() > 0) return
        cancelInFlight()
    }

    /**
     * Pre-load the Tensor NPU bundle (System-1 `.tflite` dir or `.litertlm`) off the main thread.
     */
    fun warmUp(config: NpuEngineInitConfig) {
        val useDirect = shouldUseDirectBackend(config.modelPath)
        val already = loadedModelPath == config.modelPath &&
            loadedIsDirect == useDirect &&
            (if (useDirect) directBackend.isLoaded(config.modelPath) else backend.isLoaded(config.modelPath))
        if (already) return
        cancelIdleUnload()
        inferenceExecutor.execute {
            try {
                if (useDirect) {
                    backend.unload()
                    if (directBackend.ensureLoaded(config)) {
                        loadedModelPath = config.modelPath
                        loadedIsDirect = true
                    }
                } else {
                    directBackend.unload()
                    if (backend.ensureLoaded(config)) {
                        loadedModelPath = config.modelPath
                        loadedIsDirect = false
                    }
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
     * Score a `/v1/systemone` request JSON on Google Tensor NPU.
     * Routes automatically to:
     *   - Direct-Logprob System-1 LiteRT `CompiledModel` pipeline for `.tflite` / directory bundles;
     *   - LiteRT-LM LLGuidance constrained decoding pipeline for `.litertlm` packages.
     *
     * Returns `null` if cancelled, model fails to initialize, or no valid answers pass verification.
     */
    suspend fun score(
        config: NpuEngineInitConfig,
        requestJson: String,
        isCommitted: Boolean = false,
    ): String? {
        if (shouldUseDirectBackend(config.modelPath)) {
            return scoreDirectLogprob(config, requestJson, isCommitted)
        }
        return scoreConstrainedLiteRtLm(config, requestJson, isCommitted)
    }

    private suspend fun scoreDirectLogprob(
        config: NpuEngineInitConfig,
        requestJson: String,
        isCommitted: Boolean,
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
                    if (!directBackend.isAvailable()) {
                        return@withContext null
                    }
                    val parsed = OpenJevPromptFormatter.parseSystemOneRequest(requestJson)
                        ?: return@withContext null
                    if (parsed.questions.isEmpty()) {
                        return@withContext null
                    }

                    backend.unload()
                    if (!directBackend.ensureLoaded(config)) {
                        return@withContext null
                    }
                    loadedModelPath = config.modelPath
                    loadedIsDirect = true

                    val expectedGen = directBackend.getCurrentGen()
                    if (!isCommitted && capturedEpoch != pendingCancelEpoch.get()) {
                        return@withContext null
                    }

                    val t0 = System.nanoTime()
                    val resultsById = HashMap<String, OpenJevPromptFormatter.ChoiceResult>(parsed.questions.size)

                    // Stage 1: Single-pass full-sentence surprisal audit (when >= 4 questions).
                    val questionsToScore: List<OpenJevPromptFormatter.ParsedChoiceQuestion> =
                        if (parsed.questions.size >= OpenJevPromptFormatter.MIN_QUESTIONS_FOR_TRIAGE) {
                            val auditInput = OpenJevPromptFormatter.buildAuditInput(parsed)
                            if (auditInput != null) {
                                val suspicions = directBackend.auditSpans(
                                    fullPrompt = auditInput.fullPrompt,
                                    spanStartBytes = auditInput.spanStartBytes,
                                    spanEndBytes = auditInput.spanEndBytes,
                                    expectedGen = expectedGen,
                                )
                                if (suspicions == null) {
                                    if ((!isCommitted && capturedEpoch != pendingCancelEpoch.get()) ||
                                        directBackend.getCurrentGen() != expectedGen
                                    ) {
                                        return@withContext null
                                    }
                                    parsed.questions
                                } else {
                                    for (idx in suspicions.indices) {
                                        if (idx < auditInput.spanStartBytes.size && auditInput.spanStartBytes[idx] < 0) {
                                            suspicions[idx] = 100.0
                                        }
                                    }
                                    val plan = OpenJevPromptFormatter.selectTriagedQuestions(
                                        parsed = parsed,
                                        suspicions = suspicions,
                                        isCommitted = isCommitted,
                                    )
                                    for (healthy in plan.skippedHealthy) {
                                        OpenJevPromptFormatter.buildHealthyConfirmation(healthy)?.let { conf ->
                                            resultsById[healthy.id] = conf
                                        }
                                    }
                                    plan.toScore
                                }
                            } else {
                                parsed.questions
                            }
                        } else {
                            parsed.questions.map { q ->
                                if (q.id.startsWith("span:")) {
                                    OpenJevPromptFormatter.withOptionBudget(
                                        q,
                                        OpenJevPromptFormatter.MAX_FOCUSED_SPAN_OPTIONS,
                                    )
                                } else {
                                    q
                                }
                            }
                        }

                    // Stage 2: Direct-logprob scoring + phonetic-constrained beam search.
                    var beamUsedThisPass = false
                    for (question in questionsToScore) {
                        if ((!isCommitted && capturedEpoch != pendingCancelEpoch.get()) ||
                            directBackend.getCurrentGen() != expectedGen
                        ) {
                            return@withContext null
                        }

                        if (question.options.size == 1 && (question.syllables?.size ?: 0) < 2) {
                            val onlyOpt = question.options[0]
                            resultsById[question.id] = OpenJevPromptFormatter.ChoiceResult(
                                answer = onlyOpt,
                                confidence = 1.0,
                                probabilities = linkedMapOf(onlyOpt to 1.0),
                            )
                            continue
                        }

                        val syls = question.syllables
                        if (syls != null && syls.size in 2..12) {
                            val initBudget = if (syls.size == 2) {
                                OpenJevPromptFormatter.MAX_BEAM_INIT_SHORT_SPAN_OPTIONS
                            } else {
                                OpenJevPromptFormatter.MAX_BEAM_INIT_SPAN_OPTIONS
                            }
                            val initQuestion = OpenJevPromptFormatter.withOptionBudget(question, initBudget)
                            val (initPrefix, initTails) = OpenJevPromptFormatter.buildPromptCandidates(
                                sharedHeader = parsed.sharedHeader,
                                question = initQuestion,
                            )
                            val beamPrefix = OpenJevPromptFormatter.buildBeamPrefix(
                                sharedHeader = parsed.sharedHeader,
                                question = initQuestion,
                            )
                            val packed = directBackend.scoreCandidatesWithSpanStats(
                                prefix = initPrefix,
                                beamPrefix = beamPrefix,
                                tails = initTails,
                                optTexts = initQuestion.options.toTypedArray(),
                                expectedGen = expectedGen,
                            ) ?: return@withContext null

                            val nOpts = initQuestion.options.size
                            if (packed.size != nOpts + 3) return@withContext null
                            var activeOptions = initQuestion.options
                            var activeScores = packed.copyOfRange(0, nOpts)
                            var meanNll = packed[nOpts]
                            var maxNormNll = packed[nOpts + 1]
                            val initBpLcp = packed[nOpts + 2]

                            val beamCacheKey = buildBeamCacheKey(config.modelPath, beamPrefix, syls)
                            val cachedBeam = getCachedBeamResult(beamCacheKey)
                            val allowBeamNow = cachedBeam != null || (!beamUsedThisPass && (isCommitted || syls.size <= 5))
                            if (allowBeamNow && OpenJevPromptFormatter.shouldTriggerSpanBeam(initQuestion, meanNll, maxNormNll)) {
                                val beamCands: List<String> = if (cachedBeam != null) {
                                    cachedBeam
                                } else {
                                    beamUsedThisPass = true
                                    val sylArrays = Array(syls.size) { i -> syls[i].toTypedArray() }
                                    val fresh = directBackend.phoneticBeamSearch(
                                        beamPrefix = beamPrefix,
                                        syllables = sylArrays,
                                        topFinal = OpenJevPromptFormatter.SPAN_BEAM_TOP_FINAL,
                                        expectedGen = expectedGen,
                                    ) ?: return@withContext null
                                    // Strict 0%-hallucination guard on beam outputs
                                    val verifiedBeam = fresh.filter { OpenJevNpuConstraintBuilder.matchesSyllableLattice(it, syls) }
                                    putCachedBeamResult(beamCacheKey, verifiedBeam)
                                    verifiedBeam
                                }

                                val extraOpts = beamCands.filter { it.isNotEmpty() && !activeOptions.contains(it) }
                                if (extraOpts.isNotEmpty()) {
                                    var incrementalMerged = false
                                    if (initBpLcp > 0.0) {
                                        val extraQuestion = initQuestion.copy(options = extraOpts)
                                        val (extraPrefix, extraTails) = OpenJevPromptFormatter.buildPromptCandidates(
                                            sharedHeader = parsed.sharedHeader,
                                            question = extraQuestion,
                                        )
                                        val extraPacked = directBackend.scoreCandidatesWithSpanStats(
                                            prefix = extraPrefix,
                                            beamPrefix = beamPrefix,
                                            tails = extraTails,
                                            optTexts = extraOpts.toTypedArray(),
                                            expectedGen = expectedGen,
                                        ) ?: return@withContext null

                                        val nExtra = extraOpts.size
                                        if (extraPacked.size == nExtra + 3 && extraPacked[nExtra + 2] == initBpLcp) {
                                            val extraScores = extraPacked.copyOfRange(0, nExtra)
                                            var initBest = Double.NEGATIVE_INFINITY
                                            for (s in activeScores) if (s > initBest) initBest = s
                                            var extraBest = Double.NEGATIVE_INFINITY
                                            for (s in extraScores) if (s > extraBest) extraBest = s

                                            activeOptions = activeOptions + extraOpts
                                            activeScores = activeScores + extraScores
                                            if (extraBest > initBest) {
                                                meanNll = extraPacked[nExtra]
                                                maxNormNll = extraPacked[nExtra + 1]
                                            }
                                            incrementalMerged = true
                                        }
                                    }

                                    if (!incrementalMerged) {
                                        val mergedOptions = activeOptions + extraOpts
                                        val mergedQuestion = initQuestion.copy(options = mergedOptions)
                                        val (mergedPrefix, mergedTails) = OpenJevPromptFormatter.buildPromptCandidates(
                                            sharedHeader = parsed.sharedHeader,
                                            question = mergedQuestion,
                                        )
                                        val mergedPacked = directBackend.scoreCandidatesWithSpanStats(
                                            prefix = mergedPrefix,
                                            beamPrefix = beamPrefix,
                                            tails = mergedTails,
                                            optTexts = mergedOptions.toTypedArray(),
                                            expectedGen = expectedGen,
                                        ) ?: return@withContext null

                                        if (mergedPacked.size == mergedOptions.size + 3) {
                                            activeOptions = mergedOptions
                                            activeScores = mergedPacked.copyOfRange(0, mergedOptions.size)
                                            meanNll = mergedPacked[mergedOptions.size]
                                            maxNormNll = mergedPacked[mergedOptions.size + 1]
                                        }
                                    }
                                }
                            }

                            val abstained = OpenJevPromptFormatter.maybeAbstainJunkSpan(
                                question = initQuestion,
                                options = activeOptions,
                                rawScores = activeScores,
                                meanNll = meanNll,
                                maxNormNll = maxNormNll,
                            )
                            resultsById[question.id] = abstained ?: OpenJevPromptFormatter.scoresToChoiceResult(
                                options = activeOptions,
                                logprobs = activeScores,
                                temperature = parsed.temperature,
                            )
                        } else {
                            val (prefix, tails) = OpenJevPromptFormatter.buildPromptCandidates(
                                sharedHeader = parsed.sharedHeader,
                                question = question,
                            )
                            val rawScores = directBackend.scoreCandidates(
                                prefix = prefix,
                                tails = tails,
                                expectedGen = expectedGen,
                            ) ?: return@withContext null
                            if (rawScores.size != question.options.size) return@withContext null

                            resultsById[question.id] = OpenJevPromptFormatter.scoresToChoiceResult(
                                options = question.options,
                                logprobs = rawScores,
                                temperature = parsed.temperature,
                            )
                        }
                    }

                    val orderedAnswers = LinkedHashMap<String, OpenJevPromptFormatter.ChoiceResult>(parsed.originalOrderIds.size)
                    for (qid in parsed.originalOrderIds) {
                        val res = resultsById[qid] ?: continue
                        orderedAnswers[qid] = res
                    }
                    if (orderedAnswers.isEmpty()) return@withContext null

                    val latencyMs = (System.nanoTime() - t0) / 1_000_000.0
                    OpenJevPromptFormatter.formatSystemOneResponseJson(
                        modelName = "${parsed.model}-npu-direct",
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

    private suspend fun scoreConstrainedLiteRtLm(
        config: NpuEngineInitConfig,
        requestJson: String,
        isCommitted: Boolean,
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
                        directBackend.unload()
                        if (!backend.ensureLoaded(config)) {
                            return@withContext null
                        }
                        loadedModelPath = config.modelPath
                        loadedIsDirect = false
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
        val useDirect = shouldUseDirectBackend(config.modelPath)
        return withContext(engineDispatcher) {
            try {
                if (useDirect) {
                    if (!directBackend.isAvailable()) {
                        return@withContext OpenJevSelfTestResult(
                            ok = false,
                            summary = "LiteRT System-1 NPU 原生库 libvoidinput_litert_npu.so 未加载",
                        )
                    }
                    backend.unload()
                    if (!directBackend.ensureLoaded(config)) {
                        return@withContext OpenJevSelfTestResult(
                            ok = false,
                            summary = "LiteRT System-1 NPU 模型加载失败（请检查 .tflite + tokenizer.json 与 Tensor NPU 运行时）",
                        )
                    }
                    loadedModelPath = config.modelPath
                    loadedIsDirect = true

                    val expectedGen = directBackend.getCurrentGen()
                    val t0 = System.nanoTime()

                    val p1Opts = listOf("按", "案", "安")
                    val q1 = OpenJevPromptFormatter.ParsedChoiceQuestion(
                        id = "npu_direct_1",
                        origIndex = 0,
                        prefix = "我",
                        suffix = "删除",
                        options = p1Opts,
                        prefixHadSpace = false,
                        suffixHadSpace = false,
                    )
                    val (p1Prefix, p1Tails) = OpenJevPromptFormatter.buildPromptCandidates("用户输入：", q1)
                    val s1 = directBackend.scoreCandidates(p1Prefix, p1Tails, expectedGen)
                        ?: return@withContext OpenJevSelfTestResult(ok = false, summary = "NPU System-1 推理被取消或失败")
                    val res1 = OpenJevPromptFormatter.scoresToChoiceResult(p1Opts, s1)

                    val p2Opts = listOf("出在", "处在")
                    val q2 = OpenJevPromptFormatter.ParsedChoiceQuestion(
                        id = "npu_direct_2",
                        origIndex = 1,
                        prefix = "不知道问题是",
                        suffix = "哪里",
                        options = p2Opts,
                        prefixHadSpace = false,
                        suffixHadSpace = false,
                    )
                    val (p2Prefix, p2Tails) = OpenJevPromptFormatter.buildPromptCandidates("用户输入：", q2)
                    val s2 = directBackend.scoreCandidates(p2Prefix, p2Tails, expectedGen)
                        ?: return@withContext OpenJevSelfTestResult(ok = false, summary = "NPU System-1 推理被取消或失败")
                    val res2 = OpenJevPromptFormatter.scoresToChoiceResult(p2Opts, s2)

                    val totalMs = (System.nanoTime() - t0) / 1_000_000.0
                    val c1Pct = String.format("%.1f", res1.confidence * 100.0)
                    val c2Pct = String.format("%.1f", res2.confidence * 100.0)
                    val backendInfo = directBackend.getBackendInfo()
                    val summary = "NPU System-1: 我${res1.answer}删除 (${c1Pct}%) · ${res2.answer} (${c2Pct}%) · ${totalMs.toInt()}ms\n$backendInfo"
                    runCatching { Log.i("VoidInputOpenJevNpu", "SelfTest: $summary") }
                    return@withContext OpenJevSelfTestResult(
                        ok = true,
                        summary = summary,
                        latencyMs = totalMs,
                        cases = listOf(
                            OpenJevSelfTestCase("我[按/案/安]删除", res1.answer, res1.confidence),
                            OpenJevSelfTestCase("不知道问题是[出在/处在]哪里", res2.answer, res2.confidence),
                        ),
                    )
                }

                directBackend.unload()
                if (!backend.ensureLoaded(config)) {
                    return@withContext OpenJevSelfTestResult(
                        ok = false,
                        summary = "LiteRT-LM NPU 模型加载失败（请检查 .litertlm 文件与 Tensor NPU 运行时）",
                    )
                }
                loadedModelPath = config.modelPath
                loadedIsDirect = false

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
            clearBeamCache()
            loadedModelPath = null
            loadedIsDirect = false
            backend.unload()
            directBackend.unload()
        }
    }

    suspend fun unloadAndAwait() {
        cancelIdleUnload()
        cancelInFlight()
        withContext(engineDispatcher) {
            clearBeamCache()
            loadedModelPath = null
            loadedIsDirect = false
            backend.unload()
            directBackend.unload()
        }
    }

    internal fun resetForTest(testBackend: NpuConstrainedBackend) {
        cancelIdleUnload()
        clearBeamCache()
        pendingCancelEpoch.set(0L)
        committedInFlightCount.set(0)
        idleUnloadDelayMs = DEFAULT_IDLE_UNLOAD_DELAY_MS
        onIdleUnloadTriggeredForTest = null
        loadedModelPath = null
        loadedIsDirect = false
        directBackendForcedForTest = false
        backend = testBackend
        directBackend = LiteRtDirectNpuBackend()
    }

    internal fun resetDirectForTest(testDirectBackend: NpuDirectLogprobBackend) {
        cancelIdleUnload()
        clearBeamCache()
        pendingCancelEpoch.set(0L)
        committedInFlightCount.set(0)
        idleUnloadDelayMs = DEFAULT_IDLE_UNLOAD_DELAY_MS
        onIdleUnloadTriggeredForTest = null
        loadedModelPath = null
        loadedIsDirect = false
        directBackendForcedForTest = true
        directBackend = testDirectBackend
        backend = LiteRtLmNpuBackend()
    }
}

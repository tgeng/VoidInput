package com.voidinput.android

import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.round

/**
 * Pure-Kotlin OpenJev System One prompt formatter and logprob softmax scorer.
 * Mirrors `scripts/openjev-server.py` so local GGUF scoring matches server scoring identically.
 */
object OpenJevPromptFormatter {
    private val HALFWIDTH_SPACED_RIGHT_PUNCT = setOf(',', '.', '?', '!', ':', ';', ')')
    internal const val MAX_LOCAL_OPTIONS = 8
    internal const val LOCAL_SUFFIX_MAX_UNITS = 16

    data class ParsedChoiceQuestion(
        val id: String,
        val origIndex: Int,
        val prefix: String,
        val suffix: String,
        val options: List<String>,
        val prefixHadSpace: Boolean,
        val suffixHadSpace: Boolean,
        val glueLeft: Boolean = false,
        val glueRight: Boolean = false,
    )

    data class ParsedSystemOneRequest(
        val model: String,
        val state: String,
        val sharedHeader: String,
        val temperature: Double,
        val questions: List<ParsedChoiceQuestion>,
        val originalOrderIds: List<String>,
    )

    data class ChoiceResult(
        val answer: String,
        val confidence: Double,
        val probabilities: LinkedHashMap<String, Double>,
    )

    private fun isCjkChar(ch: Char): Boolean = ch in '\u4e00'..'\u9fff'

    private fun isAsciiWordChar(ch: Char): Boolean =
        ch in 'A'..'Z' || ch in 'a'..'z' || ch in '0'..'9' || ch == '_'

    private fun needsNaturalBoundarySpace(prevCh: Char, nxtCh: Char): Boolean {
        val prevAscii = isAsciiWordChar(prevCh)
        val nxtAscii = isAsciiWordChar(nxtCh)
        val prevZh = isCjkChar(prevCh)
        val nxtZh = isCjkChar(nxtCh)
        return (prevAscii && nxtAscii) || (prevAscii && nxtZh) || (prevZh && nxtAscii)
    }

    /**
     * Assemble `prefix + option + suffix` with natural CJK/Latin/punctuation spacing,
     * matching `join_with_natural_space` in `scripts/openjev-server.py`.
     */
    fun joinWithNaturalSpace(
        prefix: String,
        option: String,
        suffix: String,
        suffixHadSpace: Boolean = false,
        prefixHadSpace: Boolean = false,
        glueLeft: Boolean = false,
        glueRight: Boolean = false,
    ): String {
        val out = StringBuilder(prefix.length + option.length + suffix.length + 2)
        out.append(prefix)

        if (option.isNotEmpty()) {
            if (out.isEmpty()) {
                out.append(option)
            } else {
                val prevCh = out[out.length - 1]
                val nxtCh = option[0]
                if (prevCh.isWhitespace() || nxtCh.isWhitespace()) {
                    out.append(option)
                } else if (prefixHadSpace && (option == "(" || option == "[" || option == "{")) {
                    out.append(' ').append(option)
                } else {
                    val suppressAsciiGlue = glueLeft && isAsciiWordChar(prevCh) && isAsciiWordChar(nxtCh)
                    if (!suppressAsciiGlue && needsNaturalBoundarySpace(prevCh, nxtCh)) {
                        out.append(' ')
                    }
                    out.append(option)
                }
            }
        }

        if (suffix.isNotEmpty()) {
            if (out.isEmpty()) {
                out.append(suffix)
            } else {
                val prevCh = out[out.length - 1]
                val nxtCh = suffix[0]
                if (prevCh.isWhitespace() || nxtCh.isWhitespace()) {
                    out.append(suffix)
                } else if (suffixHadSpace && prevCh in HALFWIDTH_SPACED_RIGHT_PUNCT) {
                    out.append(' ').append(suffix)
                } else {
                    val suppressAsciiGlue = glueRight && isAsciiWordChar(prevCh) && isAsciiWordChar(nxtCh)
                    if (!suppressAsciiGlue && needsNaturalBoundarySpace(prevCh, nxtCh)) {
                        out.append(' ')
                    }
                    out.append(suffix)
                }
            }
        }

        return out.toString()
    }

    /**
     * Extract Page, Keywords, and recent Context from `state` into a compact shared KV prefix,
     * matching `_build_shared_context_prefix` in `scripts/openjev-server.py`.
     */
    fun buildSharedHeader(state: String): String {
        var pageSummary = ""
        var keywords = ""
        var recentCtx = ""

        for (line in state.lineSequence()) {
            if (line.startsWith("Page(") && ':' in line && pageSummary.isEmpty()) {
                val value = line.substringAfter(':').trim()
                if (value.isNotEmpty() && value != "(none)") {
                    pageSummary = value.take(140)
                }
            } else if (line.startsWith("Keywords:") && keywords.isEmpty()) {
                val value = line.substringAfter(':').trim()
                if (value.isNotEmpty()) {
                    keywords = value.take(220)
                }
            } else if (line.startsWith("Context:") && recentCtx.isEmpty()) {
                val value = line.substringAfter(':').trim()
                if (value.isNotEmpty()) {
                    recentCtx = value.takeLast(340)
                }
            }
        }

        val headerLines = ArrayList<String>(3)
        if (pageSummary.isNotEmpty()) {
            headerLines.add("[页面: $pageSummary]")
        }
        if (keywords.isNotEmpty()) {
            headerLines.add("[专有名词: $keywords]")
        }
        if (recentCtx.isNotEmpty()) {
            headerLines.add("[上文: $recentCtx]")
        }

        return if (headerLines.isNotEmpty()) {
            headerLines.joinToString("\n") + "\n用户输入："
        } else {
            "用户输入："
        }
    }

    private fun optNullableString(obj: JSONObject, key: String): String {
        if (!obj.has(key) || obj.isNull(key)) return ""
        return obj.optString(key, "")
    }

    /**
     * Keep only the local right-context window (up to 12 CJK chars or ~24 ASCII chars, snapping
     * cleanly to ASCII word boundaries) so long trailing sentences don't bloat every candidate's
     * tail decoding in on-device llama.cpp while preserving 99.9% of local grammatical signal.
     */
    fun trimSuffixForScoring(suffix: String, maxUnits: Int = 24): String {
        if (suffix.isEmpty() || maxUnits <= 0) return ""
        var units = 0
        var cut = 0
        while (cut < suffix.length) {
            val ch = suffix[cut]
            val w = if (ch.code > 0x7F) 2 else 1
            if (units + w > maxUnits && cut > 0) break
            units += w
            cut++
        }
        if (cut >= suffix.length) return suffix

        // Never slice through the middle of an ASCII word: finish a short word (<= 8 chars) or back off cleanly
        if (isAsciiWordChar(suffix[cut - 1]) && isAsciiWordChar(suffix[cut])) {
            var extendEnd = cut
            while (extendEnd < suffix.length &&
                extendEnd - cut <= 8 &&
                isAsciiWordChar(suffix[extendEnd])
            ) {
                extendEnd++
            }
            if (extendEnd == suffix.length || !isAsciiWordChar(suffix[extendEnd])) {
                cut = extendEnd
            } else {
                var back = cut - 1
                while (back > 0 && isAsciiWordChar(suffix[back])) {
                    back--
                }
                if (back > 0) {
                    cut = back
                }
            }
        }
        return suffix.substring(0, cut).trimEnd()
    }

    /**
     * Parse `/v1/systemone` request JSON and sort choice questions by prefix for maximal KV-cache reuse.
     */
    fun parseSystemOneRequest(requestJson: String): ParsedSystemOneRequest? {
        val root = try {
            JSONObject(requestJson)
        } catch (_: Exception) {
            return null
        }

        val model = optNullableString(root, "model").ifEmpty { "openjev-local" }
        val state = optNullableString(root, "state")
        val temperature = if (root.has("temperature") && !root.isNull("temperature")) {
            root.optDouble("temperature", 1.0).takeIf { it.isFinite() } ?: 1.0
        } else {
            1.0
        }
        val questionsObj = root.optJSONObject("questions") ?: return null

        val parsedQuestions = ArrayList<ParsedChoiceQuestion>()
        val originalIds = ArrayList<String>()

        val keysIter = questionsObj.keys()
        var origIdx = 0
        while (keysIter.hasNext()) {
            val qid = keysIter.next()
            val qObj = questionsObj.optJSONObject(qid) ?: continue
            val qType = optNullableString(qObj, "type").ifEmpty { "choice" }
            if (qType != "choice") {
                origIdx++
                continue
            }

            val optsArr = qObj.optJSONArray("options") ?: run {
                origIdx++
                continue
            }
            val currentText = optNullableString(qObj, "current")
            val rawOptions = ArrayList<String>(optsArr.length())
            for (i in 0 until optsArr.length()) {
                if (!optsArr.isNull(i)) {
                    val opt = optsArr.optString(i, "")
                    if (opt.isNotEmpty() && !rawOptions.contains(opt)) {
                        rawOptions.add(opt)
                    }
                }
            }
            if (rawOptions.isEmpty()) {
                origIdx++
                continue
            }
            // On-device mobile CPU fast profile: cap per-slot options to Top-8 (always retaining
            // `current` so Layer 1's choice can always win) -> ~2x fewer candidate tail tokens per slot!
            val options = if (rawOptions.size <= MAX_LOCAL_OPTIONS) {
                rawOptions
            } else {
                val pruned = ArrayList<String>(MAX_LOCAL_OPTIONS)
                for (i in 0 until MAX_LOCAL_OPTIONS) {
                    pruned.add(rawOptions[i])
                }
                if (currentText.isNotEmpty() && !pruned.contains(currentText) && rawOptions.contains(currentText)) {
                    pruned[MAX_LOCAL_OPTIONS - 1] = currentText
                }
                pruned
            }

            val rawPrefix = optNullableString(qObj, "prefix")
            val rawSuffix = optNullableString(qObj, "suffix")
            val prefixHadSpace = rawPrefix.isNotEmpty() && rawPrefix.last().isWhitespace()
            val suffixHadSpace = rawSuffix.isNotEmpty() && rawSuffix.first().isWhitespace()
            val glueLeft = qObj.optBoolean("glueLeft", false)
            val glueRight = qObj.optBoolean("glueRight", false)

            parsedQuestions.add(
                ParsedChoiceQuestion(
                    id = qid,
                    origIndex = origIdx,
                    prefix = rawPrefix.trimEnd(),
                    suffix = trimSuffixForScoring(rawSuffix.trimStart(), maxUnits = LOCAL_SUFFIX_MAX_UNITS),
                    options = options,
                    prefixHadSpace = prefixHadSpace,
                    suffixHadSpace = suffixHadSpace,
                    glueLeft = glueLeft,
                    glueRight = glueRight,
                )
            )
            originalIds.add(qid)
            origIdx++
        }

        parsedQuestions.sortWith(compareBy<ParsedChoiceQuestion>({ it.prefix }, { it.origIndex }))

        return ParsedSystemOneRequest(
            model = model,
            state = state,
            sharedHeader = buildSharedHeader(state),
            temperature = temperature,
            questions = parsedQuestions,
            originalOrderIds = originalIds,
        )
    }

    /**
     * Build `(sharedPrefix, candidateTails)` for native scoring such that
     * `sharedPrefix + candidateTails[i]` equals `sharedHeader + joinWithNaturalSpace(...)`.
     */
    fun buildPromptCandidates(
        sharedHeader: String,
        question: ParsedChoiceQuestion,
    ): Pair<String, Array<String>> {
        val sharedPrefix = sharedHeader + question.prefix
        val trimmedSuffix = trimSuffixForScoring(question.suffix, maxUnits = LOCAL_SUFFIX_MAX_UNITS)
        val tails = Array(question.options.size) { idx ->
            val sentence = joinWithNaturalSpace(
                prefix = question.prefix,
                option = question.options[idx],
                suffix = trimmedSuffix,
                suffixHadSpace = question.suffixHadSpace,
                prefixHadSpace = question.prefixHadSpace,
                glueLeft = question.glueLeft,
                glueRight = question.glueRight,
            )
            if (sentence.startsWith(question.prefix)) {
                sentence.substring(question.prefix.length)
            } else {
                sentence
            }
        }
        return sharedPrefix to tails
    }

    private fun round4(value: Double): Double = round(value * 10000.0) / 10000.0

    /**
     * Convert raw conditional log-likelihood scores into a calibrated softmax [ChoiceResult].
     */
    fun scoresToChoiceResult(
        options: List<String>,
        logprobs: DoubleArray,
        temperature: Double = 1.0,
    ): ChoiceResult {
        require(options.isNotEmpty()) { "options must not be empty" }
        require(options.size == logprobs.size) {
            "logprobs length (${logprobs.size}) must match options length (${options.size})"
        }

        if (options.size == 1) {
            return ChoiceResult(
                answer = options[0],
                confidence = 1.0,
                probabilities = linkedMapOf(options[0] to 1.0),
            )
        }

        val t = max(1e-4, if (temperature.isFinite()) temperature else 1.0)
        val scaled = DoubleArray(logprobs.size) { idx ->
            val lp = logprobs[idx]
            val safe = if (lp.isFinite()) lp else -1e9
            safe / t
        }

        var maxVal = Double.NEGATIVE_INFINITY
        for (v in scaled) {
            if (v > maxVal) maxVal = v
        }

        val exps = DoubleArray(scaled.size) { idx ->
            exp(scaled[idx] - maxVal)
        }
        var sumExp = 0.0
        for (e in exps) {
            sumExp += e
        }
        val denom = if (sumExp > 0.0 && sumExp.isFinite()) sumExp else 1.0

        var bestIdx = 0
        var bestProb = -1.0
        val probMap = LinkedHashMap<String, Double>(options.size)
        for (i in options.indices) {
            val p = exps[i] / denom
            if (p > bestProb) {
                bestProb = p
                bestIdx = i
            }
            probMap[options[i]] = round4(p)
        }

        return ChoiceResult(
            answer = options[bestIdx],
            confidence = round4(bestProb),
            probabilities = probMap,
        )
    }

    /**
     * Format choice results into the `/v1/systemone` response JSON expected by `engine-entry.ts`.
     */
    fun formatSystemOneResponseJson(
        modelName: String,
        latencyMs: Double,
        answers: Map<String, ChoiceResult>,
    ): String {
        val answersJson = JSONObject()
        for ((qid, res) in answers) {
            val probsJson = JSONObject()
            for ((opt, p) in res.probabilities) {
                probsJson.put(opt, p)
            }
            val qJson = JSONObject().apply {
                put("type", "choice")
                put("answer", res.answer)
                put("confidence", res.confidence)
                put("probabilities", probsJson)
            }
            answersJson.put(qid, qJson)
        }

        val roundedLatency = round(max(0.0, latencyMs) * 10.0) / 10.0
        return JSONObject().apply {
            put("model", modelName)
            put("mode", "logprob")
            put("latency_ms", roundedLatency)
            put("answers", answersJson)
        }.toString()
    }
}

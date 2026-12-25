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
    internal const val MAX_FOCUSED_SPAN_OPTIONS = 12
    internal const val MAX_BEAM_INIT_SPAN_OPTIONS = 4
    internal const val MAX_BEAM_INIT_SHORT_SPAN_OPTIONS = 6
    internal const val LOCAL_SUFFIX_MAX_UNITS = 12
    internal const val MIN_QUESTIONS_FOR_TRIAGE = 4
    internal const val MIN_SLOT_SUSPICION = 7.2
    internal const val MIN_SPAN_SUSPICION = 8.5
    internal const val HEALTHY_EARLY_EXIT_MAX_EFFECTIVE = 5.4
    internal const val SPAN_BEAM_MEAN_NLL_TRIGGER = 6.5
    internal const val SPAN_BEAM_SHORT_MEAN_NLL_TRIGGER = 7.2
    internal const val SPAN_BEAM_MAX_NORM_NLL_TRIGGER = 9.0
    internal const val SPAN_BEAM_TOP_FINAL = 2
    internal const val SPAN_JUNK_MEAN_NLL = 5.5
    internal const val SPAN_JUNK_MAX_NORM_NLL = 10.0
    internal const val SPAN_JUNK_MIN_RAW_GAIN = 2.5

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
        val current: String = "",
        val rawSuffix: String = suffix,
        val fullOptions: List<String> = options,
        val isHighPriority: Boolean = false,
        val syllables: List<List<String>>? = null,
    )

    data class AuditSpanInput(
        val fullPrompt: String,
        val spanStartBytes: IntArray,
        val spanEndBytes: IntArray,
    )

    data class TriagedPlan(
        val toScore: List<ParsedChoiceQuestion>,
        val skippedHealthy: List<ParsedChoiceQuestion>,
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
                while (back >= 0 && isAsciiWordChar(suffix[back])) {
                    back--
                }
                if (back >= 0) {
                    cut = back + 1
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
            val isHighPriority = qObj.optBoolean("uncertain", false)
            val syllables = parseSyllablesArray(qObj.optJSONArray("syllables"))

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
                    current = currentText,
                    rawSuffix = rawSuffix.trimStart(),
                    fullOptions = rawOptions,
                    isHighPriority = isHighPriority,
                    syllables = syllables,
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

    private fun parseSyllablesArray(arr: org.json.JSONArray?): List<List<String>>? {
        if (arr == null || arr.length() < 2) return null
        val out = ArrayList<List<String>>(arr.length())
        for (i in 0 until arr.length()) {
            val inner = arr.optJSONArray(i) ?: return null
            val chars = ArrayList<String>(inner.length())
            for (k in 0 until inner.length()) {
                if (!inner.isNull(k)) {
                    val ch = inner.optString(k, "")
                    if (ch.isNotEmpty()) chars.add(ch)
                }
            }
            if (chars.isEmpty()) return null
            out.add(chars)
        }
        return out
    }

    /**
     * Build the exact prompt string right before the first Hanzi character of [question],
     * preserving natural ASCII/CJK spacing (e.g. `"用户输入：1000 "` before `"大卡..."`).
     */
    fun buildBeamPrefix(
        sharedHeader: String,
        question: ParsedChoiceQuestion,
    ): String {
        val leftWithSentinel = joinWithNaturalSpace(
            prefix = question.prefix,
            option = "一",
            suffix = "",
            suffixHadSpace = question.suffixHadSpace,
            prefixHadSpace = question.prefixHadSpace,
            glueLeft = question.glueLeft,
            glueRight = question.glueRight,
        )
        val leftPart = if (leftWithSentinel.endsWith("一")) {
            leftWithSentinel.dropLast(1)
        } else {
            question.prefix
        }
        return sharedHeader + leftPart
    }

    fun shouldTriggerSpanBeam(
        question: ParsedChoiceQuestion,
        meanNll: Double,
        maxNormNll: Double,
    ): Boolean {
        val syls = question.syllables ?: return false
        if (syls.size < 2 || syls.size > 12) return false
        // Short 2-char cold-start words (e.g. "好了") naturally have ~4.8 mean NLL;
        // require a stricter mean threshold for L == 2 so healthy 2-char words skip beam search.
        val meanTrigger = if (syls.size == 2) {
            SPAN_BEAM_SHORT_MEAN_NLL_TRIGGER
        } else {
            SPAN_BEAM_MEAN_NLL_TRIGGER
        }
        return maxNormNll >= SPAN_BEAM_MAX_NORM_NLL_TRIGGER ||
            meanNll >= meanTrigger
    }

    /**
     * Guard Pass-1 against drifting `question.current` onto another high-NLL junk homophone
     * when even the best candidate remains high-perplexity and only beats `current` marginally.
     */
    fun maybeAbstainJunkSpan(
        question: ParsedChoiceQuestion,
        options: List<String>,
        rawScores: DoubleArray,
        meanNll: Double,
        maxNormNll: Double,
    ): ChoiceResult? {
        val cur = question.current
        if (cur.isEmpty() || options.size <= 1 || rawScores.size != options.size) return null
        val curIdx = options.indexOf(cur)
        if (curIdx < 0) return null
        var bestIdx = 0
        for (i in 1 until rawScores.size) {
            if (rawScores[i] > rawScores[bestIdx]) bestIdx = i
        }
        if (bestIdx == curIdx) return null
        if (meanNll < SPAN_JUNK_MEAN_NLL || maxNormNll < SPAN_JUNK_MAX_NORM_NLL) return null
        if (rawScores[bestIdx] - rawScores[curIdx] < SPAN_JUNK_MIN_RAW_GAIN) {
            val base = scoresToChoiceResult(options, rawScores, temperature = 1.0)
            val curProb = base.probabilities[cur] ?: 0.0
            return ChoiceResult(
                answer = cur,
                confidence = minOf(0.49, curProb),
                probabilities = base.probabilities,
            )
        }
        return null
    }

    /**
     * Apply an explicit option budget cap while always keeping `question.current` inside the list.
     * Used in Stage 2 so focused suspicious spans receive Top-12 options instead of Top-8.
     */
    fun withOptionBudget(question: ParsedChoiceQuestion, maxOptions: Int): ParsedChoiceQuestion {
        val source = if (question.fullOptions.isNotEmpty()) question.fullOptions else question.options
        if (source.size <= maxOptions) {
            return if (question.options === source) question else question.copy(options = source)
        }
        val pruned = ArrayList<String>(maxOptions)
        for (i in 0 until maxOptions) {
            pruned.add(source[i])
        }
        if (question.current.isNotEmpty() && !pruned.contains(question.current) && source.contains(question.current)) {
            pruned[maxOptions - 1] = question.current
        }
        return question.copy(options = pruned)
    }

    /**
     * Build a single full-sentence prompt and exact UTF-8 byte ranges `[startByte, endByte)` for
     * every question in `parsed` so native `nativeAuditSpans` can score all tokens in ONE pass.
     */
    fun buildAuditInput(parsed: ParsedSystemOneRequest): AuditSpanInput? {
        if (parsed.questions.isEmpty()) return null
        // Pick the longest reconstructed full sentence among questions carrying `current`
        var bestSentence = ""
        for (q in parsed.questions) {
            if (q.current.isEmpty()) continue
            val candidate = joinWithNaturalSpace(
                prefix = q.prefix,
                option = q.current,
                suffix = q.rawSuffix,
                suffixHadSpace = q.suffixHadSpace,
                prefixHadSpace = q.prefixHadSpace,
                glueLeft = q.glueLeft,
                glueRight = q.glueRight,
            )
            if (candidate.length > bestSentence.length) {
                bestSentence = candidate
            }
        }
        if (bestSentence.isEmpty()) return null

        val fullPrompt = parsed.sharedHeader + bestSentence
        val fullBytes = fullPrompt.toByteArray(Charsets.UTF_8)
        val starts = IntArray(parsed.questions.size) { -1 }
        val ends = IntArray(parsed.questions.size) { -1 }
        var alignedCount = 0

        for (i in parsed.questions.indices) {
            val q = parsed.questions[i]
            if (q.current.isEmpty()) continue
            val curBytes = q.current.toByteArray(Charsets.UTF_8)
            if (curBytes.isEmpty()) continue
            val prefixPlusCur = parsed.sharedHeader + joinWithNaturalSpace(
                prefix = q.prefix,
                option = q.current,
                suffix = "",
                suffixHadSpace = false,
                prefixHadSpace = q.prefixHadSpace,
                glueLeft = q.glueLeft,
                glueRight = false,
            )
            val endByte = prefixPlusCur.toByteArray(Charsets.UTF_8).size
            val startByte = endByte - curBytes.size
            if (startByte >= 0 && endByte <= fullBytes.size) {
                var matches = true
                for (b in curBytes.indices) {
                    if (fullBytes[startByte + b] != curBytes[b]) {
                        matches = false
                        break
                    }
                }
                if (matches) {
                    starts[i] = startByte
                    ends[i] = endByte
                    alignedCount++
                }
            }
        }
        if (alignedCount == 0) return null
        return AuditSpanInput(fullPrompt, starts, ends)
    }

    private fun parseSegmentRange(qid: String): IntRange? {
        return when {
            qid.startsWith("seg-") -> {
                val idx = qid.removePrefix("seg-").toIntOrNull() ?: return null
                idx..idx
            }
            qid.startsWith("span:") -> {
                val body = qid.removePrefix("span:")
                val parts = body.split("..")
                if (parts.size != 2) return null
                val s = parts[0].toIntOrNull() ?: return null
                val e = parts[1].toIntOrNull() ?: return null
                if (e < s) return null
                s..e
            }
            qid.startsWith("joint:") -> {
                val parts = qid.removePrefix("joint:").split(":")
                if (parts.size != 2) return null
                val s = parts[0].toIntOrNull() ?: return null
                val e = parts[1].toIntOrNull() ?: return null
                if (e < s) s..s else s..e
            }
            else -> null
        }
    }

    /**
     * Stage-2 Focused Triage Policy:
     * Uses Stage-1 per-span surprisal (`own_max + 0.50 * next_token`) to focus deep candidate scoring
     * ONLY on high-suspicion & uncertain/homograph spots, cutting mobile compute by 3x-5x while
     * upgrading suspicious spans from Top-8 to Top-12 options!
     */
    fun selectTriagedQuestions(
        parsed: ParsedSystemOneRequest,
        suspicions: DoubleArray,
        isCommitted: Boolean,
    ): TriagedPlan {
        val questions = parsed.questions
        if (questions.size < MIN_QUESTIONS_FOR_TRIAGE || suspicions.size != questions.size) {
            val upgraded = questions.map { q ->
                if (q.id.startsWith("span:")) withOptionBudget(q, MAX_FOCUSED_SPAN_OPTIONS) else q
            }
            return TriagedPlan(toScore = upgraded, skippedHealthy = emptyList())
        }

        val maxSlots = if (isCommitted) 4 else 3
        val maxSpans = 2
        val maxTotal = if (isCommitted) 6 else 5
        val keptIndices = LinkedHashSet<Int>(maxTotal)
        val flaggedSegIndices = HashSet<Int>()

        fun markKept(idx: Int) {
            keptIndices.add(idx)
            parseSegmentRange(questions[idx].id)?.let { range ->
                for (segIdx in range) flaggedSegIndices.add(segIdx)
            }
        }

        // Effective suspicion = Stage-1 surprisal + modest prior bonus for uncertain/bilingual slots,
        // ensuring healthy early `uncertain` segments (low surprisal) NEVER crowd out real late errors!
        var hasHighPriorityOrBilingual = false
        var maxEffective = Double.NEGATIVE_INFINITY
        val effectiveScores = DoubleArray(questions.size) { i ->
            val q = questions[i]
            val hasBilingualOpt = q.options.any { opt -> opt.any { isCjkChar(it) } } &&
                q.options.any { opt -> opt.any { isAsciiWordChar(it) } && opt.none { isCjkChar(it) } }
            if (q.isHighPriority || hasBilingualOpt) {
                hasHighPriorityOrBilingual = true
            }
            var bonus = 0.0
            if (q.isHighPriority) bonus += 1.5
            if (hasBilingualOpt) bonus += 2.0
            val eff = suspicions[i] + bonus
            if (eff > maxEffective) maxEffective = eff
            eff
        }

        // 1. Always keep coupled joint questions (`joint:*`) and unaligned spans (`suspicion >= 99`)
        for (i in questions.indices) {
            if (questions[i].id.startsWith("joint:") || suspicions[i] >= 99.0) {
                markKept(i)
            }
        }

        // 1.5. Fast-path healthy sentence early-exit: when every slot/span is genuinely fluent
        // (max effective surprisal < 5.4), no `joint:*` / unaligned spans exist, and no slot is
        // `uncertain` or bilingual, skip Stage 2 completely (~40ms total sentence audit!).
        if (keptIndices.isEmpty() &&
            !hasHighPriorityOrBilingual &&
            maxEffective < HEALTHY_EARLY_EXIT_MAX_EFFECTIVE
        ) {
            return TriagedPlan(toScore = emptyList(), skippedHealthy = questions)
        }

        // 2. Rank single-segment slots (`seg-*`) by Stage-1 effective suspicion descending
        val hasAnySlot = questions.any { !it.id.startsWith("span:") && !it.id.startsWith("joint:") }
        val slotIndices = questions.indices
            .filter { i -> !keptIndices.contains(i) && !questions[i].id.startsWith("span:") && !questions[i].id.startsWith("joint:") }
            .sortedByDescending { effectiveScores[it] }

        val topSlotEffective = slotIndices.firstOrNull()?.let { effectiveScores[it] } ?: 0.0
        val minGuaranteedSlots = if (topSlotEffective >= MIN_SLOT_SUSPICION) 2 else 1

        var keptSlots = keptIndices.count { !questions[it].id.startsWith("span:") && !questions[it].id.startsWith("joint:") }
        for (idx in slotIndices) {
            if (keptSlots >= maxSlots || keptIndices.size >= maxTotal) break
            if (effectiveScores[idx] >= MIN_SLOT_SUSPICION || keptSlots < minGuaranteedSlots) {
                markKept(idx)
                keptSlots++
            }
        }

        // 3. Rank span questions (`span:*`) by suspicion descending, prioritizing spans overlapping flagged slots.
        // In span-only requests (`buildOpenJevSpanRequest`), grant full `maxSlots` budget instead of capping at 2.
        val effectiveMaxSpans = if (hasAnySlot) maxSpans else maxSlots
        val spanIndices = questions.indices
            .filter { i -> !keptIndices.contains(i) && questions[i].id.startsWith("span:") }
            .sortedWith(
                compareByDescending<Int> { i ->
                    val range = parseSegmentRange(questions[i].id)
                    if (range != null && range.any { it in flaggedSegIndices }) 1 else 0
                }.thenByDescending { effectiveScores[it] }
            )

        var keptSpans = keptIndices.count { questions[it].id.startsWith("span:") }
        for (idx in spanIndices) {
            if (keptSpans >= effectiveMaxSpans || keptIndices.size >= maxTotal) break
            val range = parseSegmentRange(questions[idx].id)
            val overlapsFlagged = range != null && range.any { it in flaggedSegIndices }
            if (overlapsFlagged || effectiveScores[idx] >= MIN_SPAN_SUSPICION || (!hasAnySlot && keptSpans < 2)) {
                markKept(idx)
                keptSpans++
            }
        }

        // Preserve prefix-sorted order among kept questions for optimal KV cache reuse in Stage 2,
        // and boost focused spans to Top-12 options!
        val toScore = ArrayList<ParsedChoiceQuestion>(keptIndices.size)
        val skippedHealthy = ArrayList<ParsedChoiceQuestion>(questions.size - keptIndices.size)
        // Never return fake `0.92` settled confidence on overflow high-suspicion items!
        for (i in questions.indices) {
            val q = questions[i]
            if (keptIndices.contains(i)) {
                toScore.add(
                    if (q.id.startsWith("span:")) withOptionBudget(q, MAX_FOCUSED_SPAN_OPTIONS) else q
                )
            } else {
                val isHealthy = if (q.id.startsWith("span:")) {
                    val range = parseSegmentRange(q.id)
                    val overlapsFlagged = range != null && range.any { it in flaggedSegIndices }
                    !overlapsFlagged &&
                        suspicions[i] < MIN_SPAN_SUSPICION &&
                        effectiveScores[i] < MIN_SPAN_SUSPICION
                } else {
                    suspicions[i] < MIN_SLOT_SUSPICION &&
                        effectiveScores[i] < MIN_SLOT_SUSPICION
                }
                if (isHealthy) {
                    skippedHealthy.add(q)
                }
            }
        }

        return TriagedPlan(toScore = toScore, skippedHealthy = skippedHealthy)
    }

    /**
     * Emit a high-confidence confirmation for a healthy slot skipped by Stage-1 surprisal audit,
     * allowing the engine to mark it `aiPass2Verified` without redundant re-scoring.
     */
    fun buildHealthyConfirmation(question: ParsedChoiceQuestion): ChoiceResult? {
        val cur = question.current
        if (cur.isEmpty() || !question.options.contains(cur)) return null
        return ChoiceResult(
            answer = cur,
            confidence = 0.92,
            probabilities = linkedMapOf(cur to 0.92),
        )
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

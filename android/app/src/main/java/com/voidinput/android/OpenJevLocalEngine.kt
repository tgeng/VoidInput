package com.voidinput.android

import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

data class OpenJevSelfTestCase(
    val promptSummary: String,
    val answer: String,
    val confidence: Double,
)

data class OpenJevSelfTestResult(
    val ok: Boolean,
    val summary: String,
    val latencyMs: Double = 0.0,
    val cases: List<OpenJevSelfTestCase> = emptyList(),
)

/**
 * Process-wide singleton managing the on-device `llama.cpp` inference thread, lazy GGUF loading,
 * lock-free keystroke cancellation, and idle/low-memory unloading.
 */
object OpenJevLocalEngine {
    private val inferenceExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "voidinput-openjev-local").apply { isDaemon = true }
    }
    private val engineDispatcher = inferenceExecutor.asCoroutineDispatcher()

    private val handleGate = Any()
    private val pendingCancelEpoch = AtomicLong(0L)
    private val committedInFlightCount = AtomicInteger(0)

    internal const val DEFAULT_IDLE_UNLOAD_DELAY_MS = 5 * 60 * 1000L

    @Volatile
    internal var idleUnloadDelayMs: Long = DEFAULT_IDLE_UNLOAD_DELAY_MS

    @Volatile
    internal var onIdleUnloadTriggeredForTest: (() -> Unit)? = null

    private val idleScheduler = Executors.newSingleThreadScheduledExecutor { runnable ->
        Thread(runnable, "voidinput-openjev-idle").apply { isDaemon = true }
    }
    private val idleLock = Any()
    private var idleUnloadFuture: ScheduledFuture<*>? = null

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var loadedModelPath: String? = null

    fun isModelLoaded(): Boolean = nativeHandle != 0L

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
     * Lock-free cancellation safe to call from the UI thread on every new keystroke.
     * Increments both the Kotlin request epoch and the native `cancel_gen` counter.
     */
    fun cancelInFlight() {
        pendingCancelEpoch.incrementAndGet()
        synchronized(handleGate) {
            val h = nativeHandle
            if (h != 0L) {
                OpenJevNative.nativeCancel(h)
            }
        }
    }

    /**
     * Cancel in-flight live composing rescoring WITHOUT aborting an active post-commit
     * sentence rescore, so continuous typing still lets Qwen3-0.6B finish healing the
     * clause that was just committed by punctuation or Space.
     */
    fun cancelLiveInFlight() {
        if (committedInFlightCount.get() > 0) return
        cancelInFlight()
    }

    /**
     * Pre-load the GGUF model asynchronously in the background when the keyboard opens
     * so the first typing pause scores in ~50-120ms instead of getting cancelled during a ~1.5s cold load.
     */
    fun warmUp(modelPath: String) {
        if (!OpenJevNative.isAvailable) return
        if (nativeHandle != 0L && loadedModelPath == modelPath) return
        cancelIdleUnload()
        inferenceExecutor.execute {
            try {
                if (nativeHandle == 0L || loadedModelPath != modelPath) {
                    ensureLoadedOnWorker(modelPath)
                }
            } catch (_: Exception) {
                // Best-effort warm-up; ignore transient errors
            } finally {
                if (isModelLoaded()) {
                    scheduleIdleUnload()
                }
            }
        }
    }

    /**
     * Score a `/v1/systemone` request JSON against the GGUF model at [modelPath].
     * Returns `null` if cancelled, native runtime is unavailable, or loading/inference fails.
     */
    suspend fun score(
        modelPath: String,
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
                    if (!OpenJevNative.isAvailable) {
                        return@withContext null
                    }
                    val parsed = OpenJevPromptFormatter.parseSystemOneRequest(requestJson)
                        ?: return@withContext null
                    if (parsed.questions.isEmpty()) {
                        return@withContext null
                    }

                    val handle = ensureLoadedOnWorker(modelPath)
                    if (handle == 0L || (!isCommitted && capturedEpoch != pendingCancelEpoch.get())) {
                        return@withContext null
                    }

                    val expectedGen = OpenJevNative.nativeGetCurrentGen(handle)
                    if (!isCommitted && capturedEpoch != pendingCancelEpoch.get()) {
                        return@withContext null
                    }

                    val t0 = System.nanoTime()
                    val resultsById = HashMap<String, OpenJevPromptFormatter.ChoiceResult>(parsed.questions.size)

                    // Stage 1: Single-pass full-sentence per-token surprisal audit (when >= 4 questions).
                    // Warms the entire KV prefix cache AND filters out healthy low-surprisal words so
                    // Stage 2 spends 100% of compute on the Top-K genuinely suspicious spots!
                    val questionsToScore: List<OpenJevPromptFormatter.ParsedChoiceQuestion> =
                        if (parsed.questions.size >= OpenJevPromptFormatter.MIN_QUESTIONS_FOR_TRIAGE) {
                            val auditInput = OpenJevPromptFormatter.buildAuditInput(parsed)
                            if (auditInput != null) {
                                val suspicions = OpenJevNative.nativeAuditSpans(
                                    handle = handle,
                                    fullPrompt = auditInput.fullPrompt,
                                    spanStartBytes = auditInput.spanStartBytes,
                                    spanEndBytes = auditInput.spanEndBytes,
                                    expectedGen = expectedGen,
                                )
                                if (suspicions == null) {
                                    // Cancelled mid-audit by a newer keystroke -> abort cleanly (warm KV preserved!)
                                    if ((!isCommitted && capturedEpoch != pendingCancelEpoch.get()) ||
                                        OpenJevNative.nativeGetCurrentGen(handle) != expectedGen
                                    ) {
                                        return@withContext null
                                    }
                                    // Non-cancellation audit mismatch fallback -> score all questions normally
                                    parsed.questions
                                } else {
                                    // Never silently drop any question whose byte range could not be aligned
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

                    // Stage 2: Focused deep conditional-logprob rescore on suspicious questions only
                    for (question in questionsToScore) {
                        if ((!isCommitted && capturedEpoch != pendingCancelEpoch.get()) ||
                            OpenJevNative.nativeGetCurrentGen(handle) != expectedGen
                        ) {
                            return@withContext null
                        }

                        if (question.options.size == 1) {
                            val onlyOpt = question.options[0]
                            resultsById[question.id] = OpenJevPromptFormatter.ChoiceResult(
                                answer = onlyOpt,
                                confidence = 1.0,
                                probabilities = linkedMapOf(onlyOpt to 1.0),
                            )
                            continue
                        }

                        val (prefix, tails) = OpenJevPromptFormatter.buildPromptCandidates(
                            sharedHeader = parsed.sharedHeader,
                            question = question,
                        )
                        val rawScores = OpenJevNative.nativeScoreCandidates(
                            handle = handle,
                            prefix = prefix,
                            tails = tails,
                            expectedGen = expectedGen,
                        ) ?: return@withContext null

                        if (rawScores.size != question.options.size) {
                            return@withContext null
                        }

                        resultsById[question.id] = OpenJevPromptFormatter.scoresToChoiceResult(
                            options = question.options,
                            logprobs = rawScores,
                            temperature = parsed.temperature,
                        )
                    }

                    val orderedAnswers = LinkedHashMap<String, OpenJevPromptFormatter.ChoiceResult>(parsed.originalOrderIds.size)
                    for (qid in parsed.originalOrderIds) {
                        val res = resultsById[qid] ?: continue
                        orderedAnswers[qid] = res
                    }

                    val latencyMs = (System.nanoTime() - t0) / 1_000_000.0
                    OpenJevPromptFormatter.formatSystemOneResponseJson(
                        modelName = parsed.model,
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
     * Run two real Chinese disambiguation probes on the model at [modelPath] and report
     * predicted choices, confidences, and total latency.
     */
    suspend fun runSelfTest(modelPath: String): OpenJevSelfTestResult {
        cancelIdleUnload()
        return withContext(engineDispatcher) {
            try {
                if (!OpenJevNative.isAvailable) {
                    return@withContext OpenJevSelfTestResult(
                        ok = false,
                        summary = "本地推理库 libvoidinput_openjev.so 未加载",
                    )
                }
                val file = File(modelPath)
                if (!LocalModelManager.isValidGgufFile(file)) {
                    return@withContext OpenJevSelfTestResult(
                        ok = false,
                        summary = "模型文件无效或不存在",
                    )
                }

                val handle = ensureLoadedOnWorker(modelPath)
                if (handle == 0L) {
                    return@withContext OpenJevSelfTestResult(
                        ok = false,
                        summary = "GGUF 模型加载失败（请检查内存或文件完整性）",
                    )
                }

                val expectedGen = OpenJevNative.nativeGetCurrentGen(handle)
                val t0 = System.nanoTime()

                val probe1Options = listOf("按", "案", "安")
                val q1 = OpenJevPromptFormatter.ParsedChoiceQuestion(
                    id = "self_1",
                    origIndex = 0,
                    prefix = "我",
                    suffix = "删除",
                    options = probe1Options,
                    prefixHadSpace = false,
                    suffixHadSpace = false,
                )
                val (p1Prefix, p1Tails) = OpenJevPromptFormatter.buildPromptCandidates("用户输入：", q1)
                val scores1 = OpenJevNative.nativeScoreCandidates(handle, p1Prefix, p1Tails, expectedGen)
                    ?: return@withContext OpenJevSelfTestResult(ok = false, summary = "推理被取消或失败")
                val res1 = OpenJevPromptFormatter.scoresToChoiceResult(probe1Options, scores1)

                val probe2Options = listOf("出在", "处在")
                val q2 = OpenJevPromptFormatter.ParsedChoiceQuestion(
                    id = "self_2",
                    origIndex = 1,
                    prefix = "不知道问题是",
                    suffix = "哪里",
                    options = probe2Options,
                    prefixHadSpace = false,
                    suffixHadSpace = false,
                )
                val (p2Prefix, p2Tails) = OpenJevPromptFormatter.buildPromptCandidates("用户输入：", q2)
                val scores2 = OpenJevNative.nativeScoreCandidates(handle, p2Prefix, p2Tails, expectedGen)
                    ?: return@withContext OpenJevSelfTestResult(ok = false, summary = "推理被取消或失败")
                val res2 = OpenJevPromptFormatter.scoresToChoiceResult(probe2Options, scores2)

                val totalMs = (System.nanoTime() - t0) / 1_000_000.0
                val case1 = OpenJevSelfTestCase("我[按/案/安]删除", res1.answer, res1.confidence)
                val case2 = OpenJevSelfTestCase("不知道问题是[出在/处在]哪里", res2.answer, res2.confidence)

                val conf1Pct = String.format("%.1f", res1.confidence * 100.0)
                val conf2Pct = String.format("%.1f", res2.confidence * 100.0)
                val msRounded = totalMs.toInt()
                val summary = "我${res1.answer}删除 (${conf1Pct}%) · ${res2.answer} (${conf2Pct}%) · ${msRounded}ms"

                OpenJevSelfTestResult(
                    ok = true,
                    summary = summary,
                    latencyMs = totalMs,
                    cases = listOf(case1, case2),
                )
            } finally {
                if (isModelLoaded()) {
                    scheduleIdleUnload()
                }
            }
        }
    }

    /**
     * Asynchronously cancel any active scoring and release native model memory on the worker thread.
     */
    fun unload() {
        cancelIdleUnload()
        cancelInFlight()
        inferenceExecutor.execute {
            releaseHandleOnWorker()
        }
    }

    /**
     * Suspend until the native model handle is fully released (used before deleting/replacing files).
     */
    suspend fun unloadAndAwait() {
        cancelIdleUnload()
        cancelInFlight()
        withContext(engineDispatcher) {
            releaseHandleOnWorker()
        }
    }

    private fun ensureLoadedOnWorker(modelPath: String): Long {
        if (nativeHandle != 0L && loadedModelPath == modelPath) {
            return nativeHandle
        }
        releaseHandleOnWorker()

        val file = File(modelPath)
        if (!LocalModelManager.isValidGgufFile(file)) {
            return 0L
        }

        val cores = Runtime.getRuntime().availableProcessors()
        val threads = (cores / 2).coerceIn(2, 4)
        val handle = OpenJevNative.nativeLoadModel(
            modelPath = modelPath,
            nCtx = 1536,
            nThreads = threads,
        )
        if (handle != 0L) {
            synchronized(handleGate) {
                nativeHandle = handle
                loadedModelPath = modelPath
            }
        }
        return handle
    }

    private fun releaseHandleOnWorker() {
        val toFree: Long
        synchronized(handleGate) {
            toFree = nativeHandle
            nativeHandle = 0L
            loadedModelPath = null
        }
        if (toFree != 0L) {
            OpenJevNative.nativeRelease(toFree)
        }
    }
}

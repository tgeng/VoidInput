package com.voidinput.android

import android.content.Context
import android.util.Log
import com.dokar.quickjs.QuickJs
import com.dokar.quickjs.binding.FunctionBinding
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

data class CommittedEditOp(
    val deleteBefore: Int,
    val deleteAfter: Int,
    val insertText: String,
    val insertAfterText: String = "",
)

data class EngineSnapshot(
    val composingText: String = "",
    val commitText: String? = null,
    val committedEdit: CommittedEditOp? = null,
    val handled: Boolean = false,
    val ghostKey: String = "",
    val uncertainRanges: List<IntRange> = emptyList(),
    val reselectCenterText: String = "",
    val reselectOptions: List<ReselectCandidateUi> = emptyList(),
    val reselectSelectedIndex: Int = 0,
    val reselectActive: Boolean = false,
    val wholeSpanEnIndex: Int? = null,
    val wholeSpanEnText: String? = null,
    val wholeSpanAltEnIndex: Int? = null,
    val wholeSpanAltEnText: String? = null,
    val revision: Int = 0,
    val needsRescore: Boolean = false,
    val committedRescoreId: Int? = null,
    val extraCommittedRescoreIds: List<Int> = emptyList(),
    val supersededCommittedRescoreIds: List<Int> = emptyList(),
    val hasMorePasses: Boolean = false,
    val userLexiconDirty: Boolean = false,
    val resolvedLastRaw: String? = null,
    val correctionLogEntry: String? = null,
)

data class FallbackCandidatesResult(
    val active: Boolean = false,
    val centerText: String = "",
    val options: List<ReselectCandidateUi> = emptyList(),
    val wholeSpanEnIndex: Int? = null,
    val wholeSpanEnText: String? = null,
    val wholeSpanAltEnIndex: Int? = null,
    val wholeSpanAltEnText: String? = null,
)

data class OpenJevPendingRequest(
    val revision: Int,
    val bodyJson: String,
)

data class OpenJevCommittedRequest(
    val historyId: Int,
    val bodyJson: String,
)

data class SchemeMeta(
    val id: String,
    val name: String,
    val shortName: String,
    val usesSemicolon: Boolean,
    val keyHints: Map<String, String>,
)

data class ForceReinterpretResult(
    val text: String,
    val changed: Boolean,
    val userLexiconDirty: Boolean,
    val correctionLogEntry: String? = null,
)

/**
 * Thread-safe bridge hosting VoidInput's exact TypeScript `JointDecoder` + `SpatialTouchDecoder`
 * + `UserLexicon` bundle (`assets/voidinput-core.js`) inside an in-process QuickJS runtime,
 * backed by C++17 zero-copy `mmap` binary N-gram LM (`voidinput-lm.bin`) and bytecode caching.
 */
class VoidInputEngineBridge(private val context: Context) {
    private val jsDispatcher: ExecutorCoroutineDispatcher =
        Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "voidinput-quickjs").apply { isDaemon = true }
        }.asCoroutineDispatcher()

    private var quickJs: QuickJs? = null
    private var lastSentLeftContext: String? = null
    private val backgroundScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    /** Pure-Kotlin SHARK² geometric + frequency English swipe decoder (shared lexicon, 0ms cold-start block). */
    val swipeDecoder: SwipeDecoder = SwipeDecoder()

    @Volatile
    var isInitialized: Boolean = false
        private set

    suspend fun initialize(
        userLexiconJson: String?,
        settings: VoidInputAndroidSettings,
    ) = withContext(jsDispatcher) {
        if (isInitialized && quickJs != null) return@withContext
        lastSentLeftContext = null

        val qjs = QuickJs.create(jobDispatcher = jsDispatcher)

        // 1. Mount zero-copy C++17 mmap binary LM host binding before initializing JS decoder
        if (VoidInputLmNative.ensureLoaded(context)) {
            qjs.defineBinding(
                "__voidinputNativeLmLookup",
                object : FunctionBinding<Double> {
                    override fun invoke(args: Array<Any?>): Double {
                        val tableId = (args.getOrNull(0) as? Number)?.toInt() ?: return Double.NaN
                        val left = args.getOrNull(1) as? String ?: return Double.NaN
                        val right = args.getOrNull(2) as? String ?: ""
                        return VoidInputLmNative.lookup(tableId, left, right)
                    }
                }
            )
            qjs.defineBinding(
                "__voidinputNativeLmSizes",
                object : FunctionBinding<String> {
                    override fun invoke(args: Array<Any?>): String {
                        val sizes = VoidInputLmNative.getTableSizes()
                        return sizes.joinToString(",")
                    }
                }
            )
        }

        // 2. Evaluate voidinput-core.js using cached QuickJS precompiled bytecode when available
        val coreBundle = context.assets.open("voidinput-core.js").bufferedReader().use { it.readText() }
        evaluateCoreBundleWithBytecodeCache(qjs, coreBundle)

        // 3. Initialize lexicon (Android's lexicon.json has bigramPack stripped -> ~5.6 MB smaller!)
        val lexiconJson = context.assets.open("lexicon.json").bufferedReader().use { it.readText() }
        if (!swipeDecoder.isLoaded) {
            backgroundScope.launch {
                runCatching { swipeDecoder.loadFromLexiconJson(lexiconJson) }
                    .onFailure { Log.w(TAG, "SwipeDecoder lexicon load failed", it) }
            }
        }
        val settingsJson = buildEngineSettingsJson(settings, pageSummary = null)

        val initCall = buildString(lexiconJson.length + 256) {
            append("VoidInputEngine.init(")
            append(lexiconJson)
            append(", ")
            append(if (userLexiconJson != null) JSONObject.quote(userLexiconJson) else "undefined")
            append(", ")
            append(JSONObject.quote(settingsJson))
            append(")")
        }
        qjs.evaluate<String>(initCall, "init.js")

        quickJs = qjs
        isInitialized = true
    }

    private suspend fun evaluateCoreBundleWithBytecodeCache(qjs: QuickJs, coreBundle: String) {
        val cacheFile = File(
            context.cacheDir,
            "voidinput-core-v${BuildConfig.VERSION_CODE}-${coreBundle.length}.qjsbc"
        )
        if (cacheFile.isFile && cacheFile.length() > 0L) {
            try {
                val cached = cacheFile.readBytes()
                qjs.evaluate<Any?>(cached)
                return
            } catch (t: Throwable) {
                Log.w(TAG, "QuickJS bytecode cache invalid, recompiling", t)
                runCatching { cacheFile.delete() }
            }
        }
        try {
            val compiled = qjs.compile(coreBundle, "voidinput-core.js", false)
            runCatching {
                // Clean stale bytecode cache files from older versions
                context.cacheDir.listFiles { _, name ->
                    name.startsWith("voidinput-core-v") && name.endsWith(".qjsbc") && name != cacheFile.name
                }?.forEach { it.delete() }
                val tmp = File(context.cacheDir, "${cacheFile.name}.tmp")
                tmp.writeBytes(compiled)
                if (!tmp.renameTo(cacheFile)) {
                    cacheFile.writeBytes(compiled)
                    tmp.delete()
                }
            }
            qjs.evaluate<Any?>(compiled)
        } catch (t: Throwable) {
            Log.w(TAG, "QuickJS bytecode compile fallback to source eval", t)
            qjs.evaluate<Any?>(coreBundle, "voidinput-core.js")
        }
    }

    suspend fun updateSettings(
        settings: VoidInputAndroidSettings,
        pageSummary: String = "Android",
        autoCapAllowed: Boolean = true,
    ) = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext
        val json = buildEngineSettingsJson(
            settings = settings,
            pageSummary = pageSummary,
            autoCapAllowed = autoCapAllowed,
        )
        qjs.evaluate<String>("VoidInputEngine.updateSettings(${JSONObject.quote(json)})")
    }

    private fun buildEngineSettingsJson(
        settings: VoidInputAndroidSettings,
        pageSummary: String?,
        autoCapAllowed: Boolean = true,
    ): String {
        val openjevEnabled = when (settings.openjevMode) {
            VoidInputPrefs.OPENJEV_MODE_LOCAL ->
                OpenJevNative.isAvailable && LocalModelManager.resolveActiveModelFile(context, settings) != null
            VoidInputPrefs.OPENJEV_MODE_REMOTE -> settings.openjevUrl.isNotBlank()
            else -> false
        }
        val openjevModel = when (settings.openjevMode) {
            VoidInputPrefs.OPENJEV_MODE_LOCAL -> {
                if (settings.localModelId == LocalModelManager.CUSTOM_MODEL_ID) {
                    File(settings.localModelPath).name.ifBlank { "local-gguf" }
                } else {
                    settings.localModelId
                }
            }
            else -> settings.openjevModel
        }

        return JSONObject().apply {
            put("autoPunctuation", settings.autoPunctuation)
            put("autoSpaceCjkLatin", settings.autoSpaceCjkLatin)
            put("autoCapitalizeEnglish", settings.autoCapitalize && autoCapAllowed)
            put("inputScheme", settings.inputScheme)
            put("fuzzyPinyin", JSONArray(FuzzyPinyinOption.entries.map { it.id }.filter { it in settings.fuzzyPinyin }))
            put("openjevEnabled", openjevEnabled)
            put("openjevModel", openjevModel)
            if (pageSummary != null) {
                put("pageSummary", pageSummary)
            }
        }.toString()
    }

    suspend fun getSchemeMeta(schemeId: String): SchemeMeta? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        val raw = qjs.evaluate<String>("VoidInputEngine.getSchemeMeta(${JSONObject.quote(schemeId)})")
        val obj = JSONObject(raw)
        val hintsObj = obj.optJSONObject("keyHints")
        val hints = HashMap<String, String>(32)
        if (hintsObj != null) {
            val keys = hintsObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                hints[k] = hintsObj.optString(k, "")
            }
        }
        SchemeMeta(
            id = obj.optString("id", "xiaohe"),
            name = obj.optString("name", "小鹤双拼"),
            shortName = obj.optString("shortName", "小鹤"),
            usesSemicolon = obj.optBoolean("usesSemicolon", false),
            keyHints = hints,
        )
    }

    /** Auto-settle a complete extendable Quanpin ghost tail (e.g. `ni`, `gu`) after a brief pause. */
    suspend fun settleQuanpinGhostKey(
        leftContext: String? = null,
        trailingContext: String? = null,
    ): EngineSnapshot = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        val leftArg = if (leftContext == null) "null" else JSONObject.quote(leftContext)
        val trailArg = if (trailingContext == null) "null" else JSONObject.quote(trailingContext)
        parseSnapshot(
            qjs.evaluate<String>("VoidInputEngine.settleQuanpinGhostKey($leftArg, $trailArg)")
        )
    }

    suspend fun onLetter(
        ch: String,
        leftContext: String,
        touchDist: List<TouchKeyProb>? = null,
        trailingContext: String = "",
    ): EngineSnapshot = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        val distArg = if (!touchDist.isNullOrEmpty()) {
            JSONObject.quote(SpatialTouchModel.toJson(touchDist))
        } else {
            "undefined"
        }
        val leftArg = if (leftContext == lastSentLeftContext) {
            "null"
        } else {
            lastSentLeftContext = leftContext
            JSONObject.quote(leftContext)
        }
        val raw = qjs.evaluate<String>(
            "VoidInputEngine.onLetter(${JSONObject.quote(ch)}, $leftArg, $distArg, ${JSONObject.quote(trailingContext)})"
        )
        parseSnapshot(raw)
    }

    suspend fun onLettersBatch(
        items: List<Pair<String, List<TouchKeyProb>?>>,
        leftContext: String,
        trailingContext: String = "",
    ): EngineSnapshot {
        if (items.isEmpty()) return EngineSnapshot(handled = false)
        if (items.size == 1) {
            return onLetter(items[0].first, leftContext, items[0].second, trailingContext)
        }
        val arr = JSONArray()
        for ((ch, dist) in items) {
            val obj = JSONObject()
            obj.put("ch", ch)
            if (!dist.isNullOrEmpty()) {
                val distArr = JSONArray()
                for (c in dist) {
                    val cObj = JSONObject()
                    cObj.put("key", c.key)
                    cObj.put("logProb", c.logProb)
                    distArr.put(cObj)
                }
                obj.put("touchDist", distArr)
            }
            arr.put(obj)
        }
        val arrJson = JSONObject.quote(arr.toString())
        return withContext(jsDispatcher) {
            val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
            val leftArg = if (leftContext == lastSentLeftContext) {
                "null"
            } else {
                lastSentLeftContext = leftContext
                JSONObject.quote(leftContext)
            }
            val raw = qjs.evaluate<String>(
                "VoidInputEngine.onLettersBatch($arrJson, $leftArg, ${JSONObject.quote(trailingContext)})"
            )
            parseSnapshot(raw)
        }
    }

    suspend fun onSpace(
        leftContext: String,
        trailingContext: String = "",
        touchDist: List<TouchKeyProb>? = null,
    ): EngineSnapshot = withContext(jsDispatcher) {
        lastSentLeftContext = null
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        val distArg = if (!touchDist.isNullOrEmpty()) {
            JSONObject.quote(SpatialTouchModel.toJson(touchDist))
        } else {
            "undefined"
        }
        parseSnapshot(
            qjs.evaluate<String>(
                "VoidInputEngine.onSpace(${JSONObject.quote(leftContext)}, ${JSONObject.quote(trailingContext)}, $distArg)"
            )
        )
    }

    suspend fun onPunctuation(
        ch: String,
        leftContext: String,
        trailingContext: String = "",
        touchDist: List<TouchKeyProb>? = null,
    ): EngineSnapshot = withContext(jsDispatcher) {
        lastSentLeftContext = null
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        val distArg = if (!touchDist.isNullOrEmpty()) {
            JSONObject.quote(SpatialTouchModel.toJson(touchDist))
        } else {
            "undefined"
        }
        parseSnapshot(
            qjs.evaluate<String>(
                "VoidInputEngine.onPunctuation(${JSONObject.quote(ch)}, ${JSONObject.quote(leftContext)}, ${JSONObject.quote(trailingContext)}, $distArg)"
            )
        )
    }

    suspend fun onBackspace(
        isRepeat: Boolean = false,
        trailingContext: String = "",
    ): EngineSnapshot = withContext(jsDispatcher) {
        lastSentLeftContext = null
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        parseSnapshot(
            qjs.evaluate<String>(
                "VoidInputEngine.onBackspace($isRepeat, ${JSONObject.quote(trailingContext)})"
            )
        )
    }

    suspend fun commit(
        preserveSpace: Boolean = false,
        trailingContext: String = "",
    ): EngineSnapshot = withContext(jsDispatcher) {
        lastSentLeftContext = null
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        parseSnapshot(
            qjs.evaluate<String>(
                "VoidInputEngine.commit($preserveSpace, ${JSONObject.quote(trailingContext)})"
            )
        )
    }

    /**
     * Register a committed English swipe word and its ranked Top-K alternatives into
     * `committedHistory` so both whole-word Honeycomb reselect and Layer 2 OpenJev
     * asynchronous contextual rescoring operate on the swiped word identically to typed clauses.
     *
     * When [rescoreAlternatives] is provided, Layer 2 OpenJev is strictly restricted to that
     * geometrically close subset (and skipped completely if only Top-1 survives), while all
     * [alternatives] remain available in Honeycomb.
     */
    suspend fun commitSwipedEnglishWord(
        word: String,
        alternatives: List<String>,
        leftContext: String,
        trailingContext: String = "",
        rescoreAlternatives: List<String>? = null,
    ): EngineSnapshot = withContext(jsDispatcher) {
        lastSentLeftContext = null
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        val altsJson = JSONArray().apply {
            for (alt in alternatives) put(alt)
        }.toString()
        val rescoreAltsArg = if (rescoreAlternatives != null) {
            val json = JSONArray().apply {
                for (alt in rescoreAlternatives) put(alt)
            }.toString()
            JSONObject.quote(json)
        } else {
            "undefined"
        }
        val raw = qjs.evaluate<String>(
            "VoidInputEngine.commitSwipedEnglishWord(" +
                "${JSONObject.quote(word)}, " +
                "${JSONObject.quote(altsJson)}, " +
                "${JSONObject.quote(leftContext)}, " +
                "${JSONObject.quote(trailingContext)}, " +
                "$rescoreAltsArg)"
        )
        parseSnapshot(raw)
    }

    suspend fun clearComposingKeepHistory(trailingContext: String = ""): EngineSnapshot =
        withContext(jsDispatcher) {
            lastSentLeftContext = null
            val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
            parseSnapshot(
                qjs.evaluate<String>(
                    "VoidInputEngine.clearComposingKeepHistory(${JSONObject.quote(trailingContext)})"
                )
            )
        }

    suspend fun reconcileMidSentenceWindow(
        textBefore: String,
        textAfter: String = "",
        preDeleteTextBefore: String? = null,
        maxWindowChars: Int = 20,
    ): EngineSnapshot = withContext(jsDispatcher) {
        lastSentLeftContext = null
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        val preArg = if (preDeleteTextBefore != null) JSONObject.quote(preDeleteTextBefore) else "null"
        parseSnapshot(
            qjs.evaluate<String>(
                "VoidInputEngine.reconcileMidSentenceWindow(${JSONObject.quote(textBefore)}, ${JSONObject.quote(textAfter)}, $preArg, $maxWindowChars)"
            )
        )
    }

    suspend fun reset(): EngineSnapshot = withContext(jsDispatcher) {
        lastSentLeftContext = null
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        parseSnapshot(qjs.evaluate<String>("VoidInputEngine.reset()"))
    }

    suspend fun openReselect(
        caretOffset: Int?,
        force: Boolean = true,
        allowEndFallback: Boolean? = null,
    ): EngineSnapshot {
        val arg = caretOffset?.toString() ?: "undefined"
        val fbArg = allowEndFallback?.toString() ?: "undefined"
        return callSnapshot("VoidInputEngine.openReselect($arg, $force, $fbArg)")
    }

    suspend fun openReselectForCommittedText(
        textBefore: String,
        textAfter: String,
    ): EngineSnapshot = callSnapshot(
        "VoidInputEngine.openReselectForCommittedText(${JSONObject.quote(textBefore)}, ${JSONObject.quote(textAfter)})"
    )

    suspend fun previewCandidate(index: Int): EngineSnapshot =
        callSnapshot("VoidInputEngine.previewCandidate($index)")

    suspend fun confirmPreview(): EngineSnapshot =
        callSnapshot("VoidInputEngine.confirmPreview()")

    suspend fun cancelPreview(): EngineSnapshot =
        callSnapshot("VoidInputEngine.cancelPreview()")

    suspend fun selectCandidate(index: Int): EngineSnapshot =
        callSnapshot("VoidInputEngine.selectCandidate($index)")

    suspend fun closeReselect(): EngineSnapshot =
        callSnapshot("VoidInputEngine.closeReselect()")

    suspend fun deleteReselectTarget(): EngineSnapshot =
        callSnapshot("VoidInputEngine.deleteReselectTarget()")

    suspend fun peekFallbackCandidates(
        textBefore: String,
        textAfter: String,
        caretOffsetInComposing: Int? = null,
    ): FallbackCandidatesResult = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext FallbackCandidatesResult()
        val caretArg = caretOffsetInComposing?.toString() ?: "undefined"
        val raw = qjs.evaluate<String>(
            "VoidInputEngine.peekFallbackCandidates(${JSONObject.quote(textBefore)}, ${JSONObject.quote(textAfter)}, $caretArg)"
        )
        parseFallbackCandidates(raw)
    }

    suspend fun selectFallbackCandidate(index: Int): EngineSnapshot =
        callSnapshot("VoidInputEngine.selectFallbackCandidate($index)")

    suspend fun clearFallbackCandidates() = withContext(jsDispatcher) {
        quickJs?.evaluate<String>("VoidInputEngine.clearFallbackCandidates()")
    }

    suspend fun exportUserLexiconJson(): String? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        qjs.evaluate<String>("VoidInputEngine.exportUserLexicon()")
    }

    suspend fun buildOpenJevRequest(
        leftContext: String,
        appLabel: String,
        model: String? = null,
        trailingContext: String = "",
    ): OpenJevPendingRequest? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        val modelArg = if (!model.isNullOrBlank()) JSONObject.quote(model) else "undefined"
        val callExpr =
            "VoidInputEngine.buildOpenJevScoreRequest(${JSONObject.quote(leftContext)}, ${JSONObject.quote(appLabel)}, $modelArg, ${JSONObject.quote(trailingContext)})"
        val raw = qjs.evaluate<String>(callExpr)
        if (raw == "null" || raw.isBlank()) return@withContext null
        val obj = JSONObject(raw)
        val rev = obj.getInt("revision")
        val body = obj.getJSONObject("body").toString()
        OpenJevPendingRequest(revision = rev, bodyJson = body)
    }

    suspend fun buildNextOpenJevRequest(
        expectedRevision: Int,
        leftContext: String,
        appLabel: String,
        model: String? = null,
        trailingContext: String? = null,
    ): OpenJevPendingRequest? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        val modelArg = if (!model.isNullOrBlank()) JSONObject.quote(model) else "undefined"
        val trailingArg = if (trailingContext != null) JSONObject.quote(trailingContext) else "undefined"
        val callExpr =
            "VoidInputEngine.buildNextOpenJevScoreRequest($expectedRevision, ${JSONObject.quote(leftContext)}, ${JSONObject.quote(appLabel)}, $modelArg, $trailingArg)"
        val raw = qjs.evaluate<String>(callExpr)
        if (raw == "null" || raw.isBlank()) return@withContext null
        val obj = JSONObject(raw)
        val rev = obj.getInt("revision")
        val body = obj.getJSONObject("body").toString()
        OpenJevPendingRequest(revision = rev, bodyJson = body)
    }

    suspend fun applyOpenJevResponse(
        expectedRevision: Int,
        rawResponseJson: String?,
    ): EngineSnapshot? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        val arg = if (rawResponseJson.isNullOrBlank()) "null" else JSONObject.quote(rawResponseJson)
        val raw = qjs.evaluate<String>(
            "VoidInputEngine.applyOpenJevScoreResponse($expectedRevision, $arg)"
        )
        if (raw == "null" || raw.isBlank()) return@withContext null
        parseSnapshot(raw)
    }

    suspend fun buildOpenJevRequestForCommitted(
        historyId: Int,
        appLabel: String,
        model: String? = null,
        trailingContext: String = "",
        currentTextBeforeCursor: String? = null,
        currentTextAfterCursor: String? = null,
    ): OpenJevCommittedRequest? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        val modelArg = if (!model.isNullOrBlank()) JSONObject.quote(model) else "undefined"
        val beforeArg =
            if (currentTextBeforeCursor != null) JSONObject.quote(currentTextBeforeCursor) else "undefined"
        val afterArg =
            if (currentTextAfterCursor != null) JSONObject.quote(currentTextAfterCursor) else "undefined"
        val callExpr =
            "VoidInputEngine.buildOpenJevScoreRequestForCommitted($historyId, ${JSONObject.quote(appLabel)}, $modelArg, ${JSONObject.quote(trailingContext)}, $beforeArg, $afterArg)"
        val raw = qjs.evaluate<String>(callExpr)
        if (raw == "null" || raw.isBlank()) return@withContext null
        val obj = JSONObject(raw)
        val id = obj.getInt("historyId")
        val body = obj.getJSONObject("body").toString()
        OpenJevCommittedRequest(historyId = id, bodyJson = body)
    }

    suspend fun buildNextOpenJevRequestForCommitted(
        historyId: Int,
        appLabel: String,
        model: String? = null,
        trailingContext: String? = null,
        currentTextBeforeCursor: String? = null,
        currentTextAfterCursor: String? = null,
    ): OpenJevCommittedRequest? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        val modelArg = if (!model.isNullOrBlank()) JSONObject.quote(model) else "undefined"
        val trailingArg = if (trailingContext != null) JSONObject.quote(trailingContext) else "undefined"
        val beforeArg =
            if (currentTextBeforeCursor != null) JSONObject.quote(currentTextBeforeCursor) else "undefined"
        val afterArg =
            if (currentTextAfterCursor != null) JSONObject.quote(currentTextAfterCursor) else "undefined"
        val callExpr =
            "VoidInputEngine.buildNextOpenJevScoreRequestForCommitted($historyId, ${JSONObject.quote(appLabel)}, $modelArg, $trailingArg, $beforeArg, $afterArg)"
        val raw = qjs.evaluate<String>(callExpr)
        if (raw == "null" || raw.isBlank()) return@withContext null
        val obj = JSONObject(raw)
        val id = obj.getInt("historyId")
        val body = obj.getJSONObject("body").toString()
        OpenJevCommittedRequest(historyId = id, bodyJson = body)
    }

    suspend fun applyOpenJevResponseForCommitted(
        historyId: Int,
        rawResponseJson: String?,
        currentTextBeforeCursor: String,
        currentTextAfterCursor: String = "",
    ): EngineSnapshot? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        val arg = if (rawResponseJson.isNullOrBlank()) "null" else JSONObject.quote(rawResponseJson)
        val raw = qjs.evaluate<String>(
            "VoidInputEngine.applyOpenJevResponseForCommitted($historyId, $arg, ${JSONObject.quote(currentTextBeforeCursor)}, ${JSONObject.quote(currentTextAfterCursor)})"
        )
        if (raw == "null" || raw.isBlank()) return@withContext null
        parseSnapshot(raw)
    }

    suspend fun rescoreOffline(
        leftContext: String,
        appLabel: String,
        expectedRevision: Int? = null,
    ): EngineSnapshot? = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext null
        val revArg = expectedRevision?.toString() ?: "undefined"
        val raw = qjs.evaluate<String>(
            "VoidInputEngine.rescoreOffline(${JSONObject.quote(leftContext)}, ${JSONObject.quote(appLabel)}, $revArg)"
        )
        if (raw == "null" || raw.isBlank()) return@withContext null
        parseSnapshot(raw)
    }

    suspend fun forceReinterpretSelection(
        selectedText: String,
        mode: String,
        leftContext: String = "",
    ): ForceReinterpretResult = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext ForceReinterpretResult(selectedText, false, false)
        val raw = qjs.evaluate<String>(
            "VoidInputEngine.forceReinterpretSelection(${JSONObject.quote(selectedText)}, ${JSONObject.quote(mode)}, ${JSONObject.quote(leftContext)})"
        )
        val obj = try {
            JSONObject(raw)
        } catch (_: Exception) {
            return@withContext ForceReinterpretResult(selectedText, false, false)
        }
        val corrEntry = if (obj.has("correctionLogEntry") && !obj.isNull("correctionLogEntry")) {
            obj.optString("correctionLogEntry").ifBlank { null }
        } else {
            null
        }
        ForceReinterpretResult(
            text = obj.optString("text", selectedText),
            changed = obj.optBoolean("changed", false),
            userLexiconDirty = obj.optBoolean("userLexiconDirty", false),
            correctionLogEntry = corrEntry,
        )
    }

    suspend fun setTrendingHotwordsJson(rawJson: String?) = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext
        val arg = if (rawJson.isNullOrBlank()) "null" else JSONObject.quote(rawJson)
        runCatching {
            qjs.evaluate<String>("VoidInputEngine.setTrendingHotwords($arg)")
        }
    }

    fun close() {
        try {
            quickJs?.close()
        } catch (_: Exception) {
            // Ignore shutdown errors
        }
        quickJs = null
        isInitialized = false
        jsDispatcher.close()
    }

    private suspend fun callSnapshot(jsExpr: String): EngineSnapshot = withContext(jsDispatcher) {
        val qjs = quickJs ?: return@withContext EngineSnapshot(handled = false)
        val raw = qjs.evaluate<String>(jsExpr)
        parseSnapshot(raw)
    }

    private fun parseSnapshot(json: String): EngineSnapshot = parseSnapshotJson(json)

    companion object {
        private const val TAG = "VoidInputEngineBridge"

        internal fun parseSnapshotJson(json: String): EngineSnapshot {
            val obj = JSONObject(json)
        val ranges = mutableListOf<IntRange>()
        val rawRanges: JSONArray? = obj.optJSONArray("uncertainRanges")
        if (rawRanges != null) {
            for (i in 0 until rawRanges.length()) {
                val pair = rawRanges.optJSONArray(i) ?: continue
                if (pair.length() >= 2) {
                    ranges.add(pair.getInt(0) until pair.getInt(1))
                }
            }
        }

        val options = mutableListOf<ReselectCandidateUi>()
        val rawOpts: JSONArray? = obj.optJSONArray("reselectOptions")
        if (rawOpts != null) {
            for (i in 0 until rawOpts.length()) {
                val item = rawOpts.optJSONObject(i) ?: continue
                val text = item.optString("text", "")
                val kind = item.optString("kind", "zh")
                val defaultGroupId = if (kind == "en" || kind == "raw") "en" else "zh"
                val defaultGroupLabel = if (kind == "en" || kind == "raw") "EN" else "中"
                options.add(
                    ReselectCandidateUi(
                        index = item.optInt("index", i),
                        text = text,
                        replacementText = item.optString("replacementText", text),
                        kind = kind,
                        isCurrent = item.optBoolean("isCurrent", false),
                        priority = item.optDouble("priority", 1.0).toFloat(),
                        groupId = item.optString("groupId", defaultGroupId).ifBlank { defaultGroupId },
                        groupLabel = item.optString("groupLabel", defaultGroupLabel).ifBlank { defaultGroupLabel },
                        groupWeight = item.optDouble("groupWeight", 1.0).toFloat().coerceIn(0.05f, 1f),
                    )
                )
            }
        }

        val commitVal = if (obj.has("commitText") && !obj.isNull("commitText")) {
            obj.optString("commitText")
        } else {
            null
        }
        val committedEditObj = obj.optJSONObject("committedEdit")
        val committedEdit = if (committedEditObj != null) {
            CommittedEditOp(
                deleteBefore = committedEditObj.optInt("deleteBefore", 0).coerceAtLeast(0),
                deleteAfter = committedEditObj.optInt("deleteAfter", 0).coerceAtLeast(0),
                insertText = committedEditObj.optString("insertText", ""),
                insertAfterText = committedEditObj.optString("insertAfterText", ""),
            )
        } else {
            null
        }
        val resolvedRaw = if (obj.has("resolvedLastRaw") && !obj.isNull("resolvedLastRaw")) {
            obj.optString("resolvedLastRaw")
        } else {
            null
        }

        val committedRescoreId = if (obj.has("committedRescoreId") && !obj.isNull("committedRescoreId")) {
            obj.optInt("committedRescoreId")
        } else {
            null
        }
        val extraCommittedIdsArr = obj.optJSONArray("extraCommittedRescoreIds")
        val extraCommittedRescoreIds = if (extraCommittedIdsArr != null && extraCommittedIdsArr.length() > 0) {
            List(extraCommittedIdsArr.length()) { idx -> extraCommittedIdsArr.optInt(idx) }.filter { it > 0 }
        } else {
            emptyList()
        }
        val supersededCommittedIdsArr = obj.optJSONArray("supersededCommittedRescoreIds")
        val supersededCommittedRescoreIds = if (supersededCommittedIdsArr != null && supersededCommittedIdsArr.length() > 0) {
            List(supersededCommittedIdsArr.length()) { idx -> supersededCommittedIdsArr.optInt(idx) }.filter { it > 0 }
        } else {
            emptyList()
        }
        val wholeSpanEnIndex = if (obj.has("wholeSpanEnIndex") && !obj.isNull("wholeSpanEnIndex")) {
            obj.optInt("wholeSpanEnIndex")
        } else {
            null
        }
        val wholeSpanEnText = if (obj.has("wholeSpanEnText") && !obj.isNull("wholeSpanEnText")) {
            obj.optString("wholeSpanEnText").ifBlank { null }
        } else {
            null
        }
        val wholeSpanAltEnIndex = if (obj.has("wholeSpanAltEnIndex") && !obj.isNull("wholeSpanAltEnIndex")) {
            obj.optInt("wholeSpanAltEnIndex")
        } else {
            null
        }
        val wholeSpanAltEnText = if (obj.has("wholeSpanAltEnText") && !obj.isNull("wholeSpanAltEnText")) {
            obj.optString("wholeSpanAltEnText").ifBlank { null }
        } else {
            null
        }

        val correctionLogEntry = if (obj.has("correctionLogEntry") && !obj.isNull("correctionLogEntry")) {
            obj.optString("correctionLogEntry").ifBlank { null }
        } else {
            null
        }

        return EngineSnapshot(
            composingText = obj.optString("composingText", ""),
            commitText = commitVal,
            committedEdit = committedEdit,
            handled = obj.optBoolean("handled", false),
            ghostKey = obj.optString("ghostKey", ""),
            uncertainRanges = ranges,
            reselectCenterText = obj.optString("reselectCenterText", ""),
            reselectOptions = options,
            reselectSelectedIndex = obj.optInt("reselectSelectedIndex", 0),
            reselectActive = obj.optBoolean("reselectActive", false),
            wholeSpanEnIndex = wholeSpanEnIndex,
            wholeSpanEnText = wholeSpanEnText,
            wholeSpanAltEnIndex = wholeSpanAltEnIndex,
            wholeSpanAltEnText = wholeSpanAltEnText,
            revision = obj.optInt("revision", 0),
            needsRescore = obj.optBoolean("needsRescore", false),
            committedRescoreId = committedRescoreId,
            extraCommittedRescoreIds = extraCommittedRescoreIds,
            supersededCommittedRescoreIds = supersededCommittedRescoreIds,
            hasMorePasses = obj.optBoolean("hasMorePasses", false),
            userLexiconDirty = obj.optBoolean("userLexiconDirty", false),
            resolvedLastRaw = resolvedRaw,
            correctionLogEntry = correctionLogEntry,
        )
        }

        internal fun parseFallbackCandidates(rawJson: String): FallbackCandidatesResult {
            val obj = try {
                JSONObject(rawJson)
            } catch (_: Exception) {
                return FallbackCandidatesResult()
            }
            val active = obj.optBoolean("active", false)
            if (!active) return FallbackCandidatesResult()

            val options = ArrayList<ReselectCandidateUi>()
            val optArr = obj.optJSONArray("options")
            if (optArr != null) {
                for (i in 0 until optArr.length()) {
                    val item = optArr.optJSONObject(i) ?: continue
                    val text = item.optString("text", "")
                    if (text.isEmpty()) continue
                    val kind = item.optString("kind", "zh")
                    val defaultGroupId = if (kind == "en" || kind == "raw") "en" else "zh"
                    val defaultGroupLabel = if (kind == "en" || kind == "raw") "EN" else "中"
                    options.add(
                        ReselectCandidateUi(
                            index = item.optInt("index", i),
                            text = text,
                            replacementText = item.optString("replacementText", text),
                            kind = kind,
                            isCurrent = item.optBoolean("isCurrent", false),
                            priority = item.optDouble("priority", 1.0).toFloat(),
                            groupId = item.optString("groupId", defaultGroupId).ifBlank { defaultGroupId },
                            groupLabel = item.optString("groupLabel", defaultGroupLabel).ifBlank { defaultGroupLabel },
                            groupWeight = item.optDouble("groupWeight", 1.0).toFloat().coerceIn(0.05f, 1f),
                        )
                    )
                }
            }
            if (options.size <= 1) return FallbackCandidatesResult()

            val wholeSpanEnIndex = if (obj.has("wholeSpanEnIndex") && !obj.isNull("wholeSpanEnIndex")) {
                obj.optInt("wholeSpanEnIndex")
            } else {
                null
            }
            val wholeSpanEnText = if (obj.has("wholeSpanEnText") && !obj.isNull("wholeSpanEnText")) {
                obj.optString("wholeSpanEnText").ifBlank { null }
            } else {
                null
            }
            val wholeSpanAltEnIndex = if (obj.has("wholeSpanAltEnIndex") && !obj.isNull("wholeSpanAltEnIndex")) {
                obj.optInt("wholeSpanAltEnIndex")
            } else {
                null
            }
            val wholeSpanAltEnText = if (obj.has("wholeSpanAltEnText") && !obj.isNull("wholeSpanAltEnText")) {
                obj.optString("wholeSpanAltEnText").ifBlank { null }
            } else {
                null
            }

            return FallbackCandidatesResult(
                active = true,
                centerText = obj.optString("centerText", ""),
                options = options,
                wholeSpanEnIndex = wholeSpanEnIndex,
                wholeSpanEnText = wholeSpanEnText,
                wholeSpanAltEnIndex = wholeSpanAltEnIndex,
                wholeSpanAltEnText = wholeSpanAltEnText,
            )
        }
    }
}

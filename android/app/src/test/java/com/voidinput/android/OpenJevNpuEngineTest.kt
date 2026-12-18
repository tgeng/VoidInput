package com.voidinput.android

import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.ServerSocket
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.regex.Pattern
import kotlin.concurrent.thread

class OpenJevNpuEngineTest {

    private class FakeNpuBackend(
        var loadResult: Boolean = true,
        var generator: (system: String, prompt: String, regex: String, maxTokens: Int) -> String? = { _, _, _, _ -> null },
    ) : NpuConstrainedBackend {
        var loadedPath: String? = null
        var cancelCount: Int = 0
        var unloadCount: Int = 0
        var lastRegex: String? = null
        var lastPrompt: String? = null
        var lastMaxTokens: Int = 0

        override fun isLoaded(modelPath: String): Boolean = loadedPath == modelPath

        override fun ensureLoaded(config: NpuEngineInitConfig): Boolean {
            if (!loadResult) return false
            loadedPath = config.modelPath
            return true
        }

        override fun generateConstrained(
            systemInstruction: String,
            prompt: String,
            regexPattern: String,
            maxOutputTokens: Int,
        ): String? {
            lastPrompt = prompt
            lastRegex = regexPattern
            lastMaxTokens = maxOutputTokens
            return generator(systemInstruction, prompt, regexPattern, maxOutputTokens)
        }

        override fun cancelInFlight() {
            cancelCount++
        }

        override fun unload() {
            unloadCount++
            loadedPath = null
        }
    }

    @After
    fun tearDown() {
        OpenJevNpuEngine.resetForTest(LiteRtLmNpuBackend())
    }

    @Test
    fun liteRtLmMagicValidationAcceptsRealHeaderAndRejectsGguf() {
        val valid = byteArrayOf(0x4C, 0x49, 0x54, 0x45, 0x52, 0x54, 0x4C, 0x4D, 1, 0, 0, 0, 6, 0, 0, 0)
        val gguf = byteArrayOf(0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0)
        assertTrue(OpenJevNpuCapabilities.isValidLiteRtLmMagic(valid))
        assertFalse(OpenJevNpuCapabilities.isValidLiteRtLmMagic(gguf))

        val tmp = File.createTempFile("voidinput-npu-test", ".litertlm")
        try {
            tmp.writeBytes(valid + ByteArray(64))
            assertTrue(OpenJevNpuCapabilities.isValidLiteRtLmFile(tmp))
            tmp.writeBytes(gguf + ByteArray(64))
            assertFalse(OpenJevNpuCapabilities.isValidLiteRtLmFile(tmp))
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun regexEscapesRustAndJvmMetacharactersWithoutBackslashQ() {
        val q = OpenJevPromptFormatter.ParsedChoiceQuestion(
            id = "seg-0",
            origIndex = 0,
            prefix = "call ",
            suffix = " now",
            options = listOf("foo()", "a+b*c?", "v1.2[0]"),
            prefixHadSpace = true,
            suffixHadSpace = true,
            current = "foo()",
        )
        val pattern = OpenJevNpuConstraintBuilder.buildQuestionRegex(q)
        assertFalse("Must not use \\Q...\\E unsupported by Rust regex_syntax", pattern.contains("\\Q"))
        val compiled = Pattern.compile(pattern)
        assertTrue(compiled.matcher("foo()").matches())
        assertTrue(compiled.matcher("a+b*c?").matches())
        assertTrue(compiled.matcher("v1.2[0]").matches())
        assertFalse(compiled.matcher("fooXX").matches())
        assertFalse(compiled.matcher("hallucinated").matches())
    }

    @Test
    fun syllableLatticeRegexAndVerifierAcceptValidPoemAndRejectHallucination() {
        val syllables = listOf(
            listOf("锄", "除", "初"),
            listOf("禾", "和", "河"),
            listOf("日"),
            listOf("当", "党"),
            listOf("午", "五", "武"),
        )
        val q = OpenJevPromptFormatter.ParsedChoiceQuestion(
            id = "span:0..4",
            origIndex = 0,
            prefix = "古诗：",
            suffix = "",
            options = listOf("除和日党五", "初河日当武"),
            prefixHadSpace = false,
            suffixHadSpace = false,
            current = "除和日党五",
            syllables = syllables,
        )

        val regex = OpenJevNpuConstraintBuilder.buildQuestionRegex(q)
        val compiled = Pattern.compile(regex)
        assertTrue(compiled.matcher("锄禾日当午").matches())
        assertTrue(compiled.matcher("除和日党五").matches())
        assertFalse(compiled.matcher("汗滴禾下土").matches())

        assertTrue(OpenJevNpuConstraintBuilder.isAllowedAnswer("锄禾日当午", q))
        assertTrue(OpenJevNpuConstraintBuilder.isAllowedAnswer("除和日党五", q))
        assertFalse(OpenJevNpuConstraintBuilder.isAllowedAnswer("汗滴禾下土", q))
        assertFalse(OpenJevNpuConstraintBuilder.isAllowedAnswer("锄禾日当", q))
        assertFalse(OpenJevNpuConstraintBuilder.isAllowedAnswer("锄禾日当午啊", q))
    }

    @Test
    fun endToEndSystemOneBatchScoringEnforcesZeroHallucination() = runBlocking {
        // Note: OpenJevPromptFormatter.parseSystemOneRequest sorts by `prefix` ("不知道问题是" < "我"),
        // so slot 1 is seg-1 ("出在"/"处在") and slot 2 is seg-0 ("按"/"案"/"安").
        val fake = FakeNpuBackend(
            generator = { _, _, regex, _ ->
                val compiled = Pattern.compile(regex)
                val out = "1:出在\n2:按"
                assertTrue("Simulated NPU output must match LLGuidance regex ($regex)", compiled.matcher(out).matches())
                out
            }
        )
        OpenJevNpuEngine.resetForTest(fake)

        val requestJson = """
            {
              "model": "gemma4-e2b-g6",
              "state": "Page(chat): test\nContext: 正在测试键盘",
              "questions": {
                "seg-0": {
                  "type": "choice",
                  "prefix": "我",
                  "suffix": "删除",
                  "options": ["按", "案", "安"],
                  "current": "案",
                  "uncertain": true
                },
                "seg-1": {
                  "type": "choice",
                  "prefix": "不知道问题是",
                  "suffix": "哪里",
                  "options": ["出在", "处在"],
                  "current": "处在",
                  "uncertain": true
                }
              }
            }
        """.trimIndent()

        val respStr = OpenJevNpuEngine.score(
            config = NpuEngineInitConfig("/models/test.litertlm", "/app/lib/arm64"),
            requestJson = requestJson,
            isCommitted = true,
        )
        assertNotNull(respStr)
        val root = JSONObject(respStr!!)
        assertEquals("gemma4-e2b-g6-npu", root.getString("model"))
        val answers = root.getJSONObject("answers")
        val a0 = answers.getJSONObject("seg-0")
        val a1 = answers.getJSONObject("seg-1")
        assertEquals("按", a0.getString("answer"))
        assertEquals(OpenJevNpuConstraintBuilder.NPU_EDIT_CONFIDENCE, a0.getDouble("confidence"), 1e-4)
        assertEquals("出在", a1.getString("answer"))
        assertEquals(OpenJevNpuConstraintBuilder.NPU_EDIT_CONFIDENCE, a1.getDouble("confidence"), 1e-4)
    }

    @Test
    fun syllableSpanSinglePassScoringDecodesNovelValidIdiom() = runBlocking {
        val fake = FakeNpuBackend(
            generator = { _, _, regex, _ ->
                val compiled = Pattern.compile(regex)
                val out = "锄禾日当午"
                assertTrue("Novel valid phonetic poem must match LLGuidance lattice regex", compiled.matcher(out).matches())
                out
            }
        )
        OpenJevNpuEngine.resetForTest(fake)

        val requestJson = """
            {
              "model": "gemma4-e2b-g6",
              "state": "Page(chat): 写一首唐诗",
              "questions": {
                "span:0..4": {
                  "type": "choice",
                  "prefix": "古诗：",
                  "suffix": "",
                  "options": ["除和日党五", "初河日当武"],
                  "current": "除和日党五",
                  "uncertain": true,
                  "syllables": [["锄","除","初"], ["禾","和","河"], ["日"], ["当","党"], ["午","五","武"]]
                }
              }
            }
        """.trimIndent()

        val respStr = OpenJevNpuEngine.score(
            config = NpuEngineInitConfig("/models/gemma4.litertlm", "/app/lib/arm64"),
            requestJson = requestJson,
            isCommitted = true,
        )
        assertNotNull(respStr)
        val ans = JSONObject(respStr!!).getJSONObject("answers").getJSONObject("span:0..4")
        assertEquals("锄禾日当午", ans.getString("answer"))
        assertEquals(OpenJevNpuConstraintBuilder.NPU_EDIT_CONFIDENCE, ans.getDouble("confidence"), 1e-4)
    }

    @Test
    fun hallucinatedBackendOutputIsStrictlyDropped() = runBlocking {
        val fake = FakeNpuBackend(
            generator = { _, _, _, _ -> "完全胡说八道" }
        )
        OpenJevNpuEngine.resetForTest(fake)

        val requestJson = """
            {
              "model": "gemma3-1b-g6",
              "state": "Page(chat): test",
              "questions": {
                "seg-0": {
                  "type": "choice",
                  "prefix": "我",
                  "suffix": "删除",
                  "options": ["按", "案", "安"],
                  "current": "案"
                }
              }
            }
        """.trimIndent()

        val respStr = OpenJevNpuEngine.score(
            config = NpuEngineInitConfig("/models/test.litertlm", "/app/lib/arm64"),
            requestJson = requestJson,
        )
        assertNull("Out-of-option hallucination must be dropped completely", respStr)
    }

    @Test
    fun selfTestSucceedsAndIdleUnloadTriggersCleanly() = runBlocking {
        val unloadLatch = CountDownLatch(1)
        val fake = FakeNpuBackend(
            generator = { _, _, _, _ -> "1:按\n2:出在" }
        )
        OpenJevNpuEngine.resetForTest(fake)
        OpenJevNpuEngine.idleUnloadDelayMs = 40L
        OpenJevNpuEngine.onIdleUnloadTriggeredForTest = { unloadLatch.countDown() }

        val res = OpenJevNpuEngine.runSelfTest(
            NpuEngineInitConfig("/models/gemma4.litertlm", "/app/lib/arm64")
        )
        assertTrue(res.ok)
        assertEquals(2, res.cases.size)
        assertEquals("按", res.cases[0].answer)
        assertEquals("出在", res.cases[1].answer)
        assertTrue(unloadLatch.await(2, TimeUnit.SECONDS))
    }

    private class FakeDirectNpuBackend(
        var auditFn: (String, IntArray, IntArray, Long) -> DoubleArray? = { _, starts, _, _ -> DoubleArray(starts.size) { 8.0 } },
        var scoreFn: (String, Array<String>, Long) -> DoubleArray? = { _, tails, _ -> DoubleArray(tails.size) { -it.toDouble() } },
        var spanStatsFn: (String, String, Array<String>, Array<String>, Long) -> DoubleArray? = { _, _, tails, _, _ ->
            DoubleArray(tails.size + 3) { i ->
                when (i) {
                    tails.size -> 4.5
                    tails.size + 1 -> 5.0
                    tails.size + 2 -> 6.0
                    else -> -5.0 - i
                }
            }
        },
        var beamFn: (String, Array<Array<String>>, Int, Long) -> Array<String>? = { _, _, _, _ -> emptyArray() },
    ) : NpuDirectLogprobBackend {
        var loadedPath: String? = null
        var gen: Long = 1L
        var beamCalls: Int = 0
        var cancelCalls: Int = 0

        override fun isAvailable(): Boolean = true
        override fun isLoaded(modelPath: String): Boolean = loadedPath == modelPath
        override fun ensureLoaded(config: NpuEngineInitConfig): Boolean {
            loadedPath = config.modelPath
            return true
        }
        override fun getCurrentGen(): Long = gen
        override fun getBackendInfo(): String = "FakeLiteRTDirect"
        override fun auditSpans(fullPrompt: String, spanStartBytes: IntArray, spanEndBytes: IntArray, expectedGen: Long): DoubleArray? =
            auditFn(fullPrompt, spanStartBytes, spanEndBytes, expectedGen)
        override fun scoreCandidates(prefix: String, tails: Array<String>, expectedGen: Long): DoubleArray? =
            scoreFn(prefix, tails, expectedGen)
        override fun scoreCandidatesWithSpanStats(
            prefix: String,
            beamPrefix: String,
            tails: Array<String>,
            optTexts: Array<String>,
            expectedGen: Long,
        ): DoubleArray? = spanStatsFn(prefix, beamPrefix, tails, optTexts, expectedGen)
        override fun phoneticBeamSearch(
            beamPrefix: String,
            syllables: Array<Array<String>>,
            topFinal: Int,
            expectedGen: Long,
        ): Array<String>? {
            beamCalls++
            return beamFn(beamPrefix, syllables, topFinal, expectedGen)
        }
        override fun cancelInFlight() {
            cancelCalls++
            gen++
        }
        override fun unload() {
            loadedPath = null
        }
    }

    @Test
    fun systemOneLiteRtBundleValidationAcceptsValidDirAndRejectsMissingTokenizer() {
        val dir = java.nio.file.Files.createTempDirectory("voidinput-s1-bundle").toFile()
        try {
            val tflHeader = byteArrayOf(0x18, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4C, 0x33) + ByteArray(64)
            val modelFile = File(dir, "model_quantized.tflite")
            modelFile.writeBytes(tflHeader)

            assertFalse("Bundle without tokenizer.json must be rejected", OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(dir))
            assertFalse(OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(modelFile))

            File(dir, "tokenizer.json").writeText("{}")
            assertTrue("Directory bundle with model_quantized.tflite + tokenizer.json must be valid",
                OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(dir))
            assertTrue("Direct .tflite file with sibling tokenizer.json must be valid",
                OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(modelFile))
            assertTrue(OpenJevNpuCapabilities.isValidAnyNpuModel(dir))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun directBackendSystemOnePipelineRunsBeamSearchFiltersHallucinationAndCaches() = runBlocking {
        val fake = FakeDirectNpuBackend(
            spanStatsFn = { _, _, tails, opts, _ ->
                // First call scores poor Layer-1 candidates with high NLL to trigger phonetic beam search;
                // second (incremental) call scores the newly found valid poem with strong logprob.
                val out = DoubleArray(tails.size + 3)
                for (i in opts.indices) {
                    out[i] = if (opts[i] == "锄禾日当午") -2.1 else -14.5 - i
                }
                val hasPoem = opts.contains("锄禾日当午")
                out[tails.size] = if (hasPoem) 0.42 else 9.8
                out[tails.size + 1] = if (hasPoem) 0.8 else 12.5
                out[tails.size + 2] = 6.0
                out
            },
            beamFn = { _, _, _, _ ->
                // Include a hallucinated item alongside the valid poem to verify 0% hallucination filter!
                arrayOf("完全幻觉词", "锄禾日当午")
            },
        )
        OpenJevNpuEngine.resetDirectForTest(fake)

        val requestJson = """
            {
              "model": "qwen3-0.6b-g6",
              "state": "Page(chat): 唐诗",
              "questions": {
                "span:0..4": {
                  "type": "choice",
                  "prefix": "古诗：",
                  "suffix": "",
                  "options": ["除和日党五", "初河日当武"],
                  "current": "除和日党五",
                  "uncertain": true,
                  "syllables": [["锄","除","初"], ["禾","和","河"], ["日"], ["当","党"], ["午","五","武"]]
                }
              }
            }
        """.trimIndent()

        val cfg = NpuEngineInitConfig("/models/qwen3-0.6b-tensor-g6", "/app/lib/arm64")
        val resp1 = OpenJevNpuEngine.score(cfg, requestJson, isCommitted = true)
        assertNotNull(resp1)
        val root1 = JSONObject(resp1!!)
        assertEquals("qwen3-0.6b-g6-npu-direct", root1.getString("model"))
        val ans1 = root1.getJSONObject("answers").getJSONObject("span:0..4")
        assertEquals("锄禾日当午", ans1.getString("answer"))
        assertTrue("Direct logprob confidence should be calibrated > 0.99", ans1.getDouble("confidence") > 0.99)
        assertFalse("Hallucinated beam string must never appear in probabilities",
            ans1.getJSONObject("probabilities").has("完全幻觉词"))
        assertEquals(1, fake.beamCalls)

        // Second call with identical prefix/syllables should hit 32-entry Beam LRU cache (no extra beam call).
        val resp2 = OpenJevNpuEngine.score(cfg, requestJson, isCommitted = true)
        assertNotNull(resp2)
        assertEquals("锄禾日当午", JSONObject(resp2!!).getJSONObject("answers").getJSONObject("span:0..4").getString("answer"))
        assertEquals("Beam LRU cache should prevent redundant NPU beam search", 1, fake.beamCalls)
    }

    @Test
    fun directBackendSelfTestUsesCalibratedDirectLogprobs() = runBlocking {
        val fake = FakeDirectNpuBackend(
            scoreFn = { _, tails, _ ->
                DoubleArray(tails.size) { idx ->
                    when {
                        tails[idx].startsWith("按") || tails[idx].startsWith("出在") -> -1.2
                        else -> -7.8
                    }
                }
            }
        )
        OpenJevNpuEngine.resetDirectForTest(fake)

        val res = OpenJevNpuEngine.runSelfTest(
            NpuEngineInitConfig("/models/qwen3-0.6b-tensor-g6/model_quantized.tflite", "/app/lib/arm64")
        )
        assertTrue(res.ok)
        assertEquals(2, res.cases.size)
        assertEquals("按", res.cases[0].answer)
        assertTrue(res.cases[0].confidence > 0.99)
        assertEquals("出在", res.cases[1].answer)
        assertTrue(res.cases[1].confidence > 0.99)
        assertTrue(res.summary.contains("NPU System-1"))
    }

    @Test
    fun qwen3DirectPresetMetadataIsConsistent() {
        val preset = LocalModelManager.findNpuPreset("qwen3-0.6b-litert-direct")
        assertNotNull(preset)
        assertEquals(ModelFormat.LITERT_DIRECT, preset!!.format)
        assertEquals("qwen3-0.6b-tensor-g6", preset.fileName)
        assertEquals(7, preset.bundleFiles.size)
        val names = preset.bundleFiles.map { it.fileName }.toSet()
        assertTrue(names.contains("model_prefill_16_aot_g6.tflite"))
        assertTrue(names.contains("model_prefill_32_aot_g6.tflite"))
        assertTrue(names.contains("model_decode_aot_g6.tflite"))
        assertEquals(preset.expectedBytes, preset.bundleFiles.sumOf { it.expectedBytes })
        assertTrue(preset.bundleFiles.all { it.url.startsWith("https://huggingface.co/tgeng7/VoidInput-Qwen3-0.6B-LiteRT/resolve/main/") })

        // Verify split-signature AOT bundle directory passes validation without monolithic model_quantized.tflite.
        val splitDir = java.nio.file.Files.createTempDirectory("voidinput-s1-split").toFile()
        try {
            val tfl = byteArrayOf(0x18, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4C, 0x33) + ByteArray(64)
            File(splitDir, "model_prefill_16_aot_g6.tflite").writeBytes(tfl)
            File(splitDir, "model_prefill_32_aot_g6.tflite").writeBytes(tfl)
            File(splitDir, "model_decode_aot_g6.tflite").writeBytes(tfl)
            File(splitDir, "tokenizer.json").writeText("{}")
            assertTrue(OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(splitDir))
        } finally {
            splitDir.deleteRecursively()
        }
    }

    @Test
    fun multiFileSystemOneBundleDownloadsResumesAndDeletesCleanly() = runBlocking {
        val tflMain = byteArrayOf(0x18, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4C, 0x33) + ByteArray(256) { (it % 127).toByte() }
        val tflEmb = byteArrayOf(0x18, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4C, 0x33) + ByteArray(128) { ((it + 3) % 127).toByte() }
        val tflAux = byteArrayOf(0x18, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4C, 0x33) + ByteArray(96) { ((it + 7) % 127).toByte() }
        val tokJson = """{"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]}}""".toByteArray()
        val cfgJson = """{"model_type":"qwen3"}""".toByteArray()

        val payloads = mapOf(
            "/model_quantized.tflite" to tflMain,
            "/embedder_quantized.tflite" to tflEmb,
            "/auxiliary.tflite" to tflAux,
            "/tokenizer.json" to tokJson,
            "/config.json" to cfgJson,
        )
        val rangeRequestsSeen = AtomicInteger(0)
        val totalRequestsServed = AtomicInteger(0)

        val server = ServerSocket(0)
        val serverThread = thread(isDaemon = true) {
            while (!server.isClosed) {
                val socket = try {
                    server.accept()
                } catch (_: Exception) {
                    break
                }
                try {
                    socket.use { s ->
                        val reader = BufferedReader(InputStreamReader(s.getInputStream()))
                        val requestLine = reader.readLine() ?: return@use
                        val path = requestLine.split(" ").getOrNull(1) ?: "/"
                        var rangeStart = 0L
                        while (true) {
                            val line = reader.readLine() ?: break
                            if (line.isEmpty()) break
                            if (line.startsWith("Range:", ignoreCase = true)) {
                                val raw = line.substringAfter("bytes=").substringBefore("-").trim()
                                rangeStart = raw.toLongOrNull() ?: 0L
                                if (rangeStart > 0L) rangeRequestsSeen.incrementAndGet()
                            }
                        }
                        totalRequestsServed.incrementAndGet()
                        val body = payloads[path]
                        val out = s.getOutputStream()
                        if (body == null) {
                            out.write("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".toByteArray())
                        } else if (rangeStart > 0L && rangeStart < body.size) {
                            val slice = body.copyOfRange(rangeStart.toInt(), body.size)
                            val headers = buildString {
                                append("HTTP/1.1 206 Partial Content\r\n")
                                append("Content-Range: bytes $rangeStart-${body.size - 1}/${body.size}\r\n")
                                append("Content-Length: ${slice.size}\r\n")
                                append("Connection: close\r\n\r\n")
                            }
                            out.write(headers.toByteArray())
                            out.write(slice)
                        } else {
                            val headers = buildString {
                                append("HTTP/1.1 200 OK\r\n")
                                append("Content-Length: ${body.size}\r\n")
                                append("Connection: close\r\n\r\n")
                            }
                            out.write(headers.toByteArray())
                            out.write(body)
                        }
                        out.flush()
                    }
                } catch (_: Exception) {
                    // ignore test socket close
                }
            }
        }

        val tmpRoot = java.nio.file.Files.createTempDirectory("voidinput-bundle-dl").toFile()
        try {
            val base = "http://127.0.0.1:${server.localPort}"
            val expectedTotal = payloads.values.sumOf { it.size.toLong() }
            val preset = LocalModelPreset(
                id = "test-qwen3-bundle",
                displayName = "Test Qwen3 Bundle",
                fileName = "qwen3-0.6b-tensor-g6",
                url = "$base/model_quantized.tflite",
                expectedBytes = expectedTotal,
                badge = "test",
                description = "test",
                format = ModelFormat.LITERT_DIRECT,
                bundleFiles = listOf(
                    ModelBundleFile("model_quantized.tflite", "$base/model_quantized.tflite", tflMain.size.toLong()),
                    ModelBundleFile("embedder_quantized.tflite", "$base/embedder_quantized.tflite", tflEmb.size.toLong()),
                    ModelBundleFile("auxiliary.tflite", "$base/auxiliary.tflite", tflAux.size.toLong()),
                    ModelBundleFile("tokenizer.json", "$base/tokenizer.json", tokJson.size.toLong()),
                    ModelBundleFile("config.json", "$base/config.json", cfgJson.size.toLong()),
                ),
            )

            // Seed a partially downloaded bundle: 1 completed file + 1 partial .part file + 1 obsolete split file.
            val bundleDir = File(tmpRoot, preset.fileName).apply { mkdirs() }
            File(bundleDir, "auxiliary.tflite").writeBytes(tflAux)
            File(bundleDir, "model_quantized.tflite.part").writeBytes(tflMain.copyOfRange(0, 64))
            val obsoleteSplit = File(bundleDir, "model_prefill_32_aot_g6.tflite").apply { writeBytes(tflMain) }

            assertFalse("Incomplete bundle must not be treated as downloaded", LocalModelManager.isPresetDownloadedInDir(tmpRoot, preset))
            assertEquals(
                "Partial bytes must count existing bundle files + .part files",
                tflAux.size.toLong() + 64L,
                LocalModelManager.getPresetPartBytesInDir(tmpRoot, preset),
            )

            val ok = LocalModelManager.downloadPresetToDir(tmpRoot, preset)
            assertTrue("Bundle download should succeed", ok)
            assertFalse("Obsolete split model file must be cleaned up", obsoleteSplit.exists())
            assertEquals(DownloadStatus.COMPLETED, LocalModelManager.downloadState.value.status)
            assertEquals(100, LocalModelManager.downloadState.value.percent)
            assertEquals(expectedTotal, LocalModelManager.downloadState.value.bytesDownloaded)
            assertTrue("HTTP Range resume must have been used for partial .part file", rangeRequestsSeen.get() >= 1)
            assertEquals("Already-valid auxiliary.tflite must be skipped (4 remaining files requested)", 4, totalRequestsServed.get())

            assertTrue(LocalModelManager.isPresetDownloadedInDir(tmpRoot, preset))
            assertEquals(0L, LocalModelManager.getPresetPartBytesInDir(tmpRoot, preset))
            assertEquals(expectedTotal, LocalModelManager.calculateModelSizeBytes(bundleDir))
            assertTrue(File(bundleDir, "model_quantized.tflite").readBytes().contentEquals(tflMain))
            assertTrue(File(bundleDir, "embedder_quantized.tflite").readBytes().contentEquals(tflEmb))
            assertTrue(File(bundleDir, "tokenizer.json").readBytes().contentEquals(tokJson))
            assertTrue(File(bundleDir, "config.json").readBytes().contentEquals(cfgJson))

            // Stale-sized valid TFLite file must be treated as incomplete (e.g. re-compiled AOT artifact).
            File(bundleDir, "model_quantized.tflite").writeBytes(tflMain.copyOfRange(0, tflMain.size - 16))
            assertFalse(LocalModelManager.isPresetDownloadedInDir(tmpRoot, preset))

            // Recursive deletion must remove the entire bundle directory cleanly.
            assertTrue(LocalModelManager.deletePresetInDir(tmpRoot, preset))
            assertFalse(bundleDir.exists())
            assertFalse(LocalModelManager.isPresetDownloadedInDir(tmpRoot, preset))
        } finally {
            server.close()
            serverThread.join(1000)
            tmpRoot.deleteRecursively()
        }
    }
}

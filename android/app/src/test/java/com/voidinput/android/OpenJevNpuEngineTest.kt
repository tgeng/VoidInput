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
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.regex.Pattern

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
}

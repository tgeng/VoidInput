package com.voidinput.android

import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread
import kotlin.math.abs

class OpenJevLocalTest {
    @Test
    fun joinWithNaturalSpaceMatchesServerParity() {
        // CJK + CJK
        assertEquals(
            "我按删除",
            OpenJevPromptFormatter.joinWithNaturalSpace("我", "按", "删除"),
        )
        // CJK + ASCII + CJK
        assertEquals(
            "我们 UI 很美",
            OpenJevPromptFormatter.joinWithNaturalSpace("我们", "UI", "很美"),
        )
        // ASCII + CJK + ASCII
        assertEquals(
            "use 词库 now",
            OpenJevPromptFormatter.joinWithNaturalSpace("use", "词库", "now"),
        )
        // ASCII + ASCII
        assertEquals(
            "hello world today",
            OpenJevPromptFormatter.joinWithNaturalSpace("hello", "world", "today"),
        )
        // Halfwidth punctuation with suffixHadSpace=true vs false
        assertEquals(
            "hello, world",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "hello",
                option = ",",
                suffix = "world",
                suffixHadSpace = true,
            ),
        )
        assertEquals(
            "hello,world",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "hello",
                option = ",",
                suffix = "world",
                suffixHadSpace = false,
            ),
        )
        assertEquals(
            "你好，world",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "你好",
                option = "，",
                suffix = "world",
                suffixHadSpace = true,
            ),
        )
        // Opening bracket with prefixHadSpace=true
        assertEquals(
            "call (arg",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "call",
                option = "(",
                suffix = "arg",
                prefixHadSpace = true,
            ),
        )
    }

    @Test
    fun buildSharedHeaderExtractsStateFieldsMatchingServer() {
        val longCtx = "前".repeat(400)
        val state = """
            Page(chat): 微信群聊
            Keywords: VoidInput, OpenJev
            Context: $longCtx
            Left: 我们今天
        """.trimIndent()

        val header = OpenJevPromptFormatter.buildSharedHeader(state)
        assertTrue(header.contains("[页面: 微信群聊]"))
        assertTrue(header.contains("[专有名词: VoidInput, OpenJev]"))
        assertTrue(header.contains("[上文: ${"前".repeat(340)}]"))
        assertFalse(header.contains("前".repeat(341)))
        assertTrue(header.endsWith("\n用户输入："))

        assertEquals("用户输入：", OpenJevPromptFormatter.buildSharedHeader("Page(generic): (none)"))
    }

    @Test
    fun parseSystemOneRequestSortsByPrefixForKvReuseAndBuildsConsistentTails() {
        val reqJson = """
            {
              "model": "qwen3-0.6b-q4",
              "state": "Page(generic): Android\nKeywords: React, TypeScript",
              "questions": {
                "q_long_b": {
                  "type": "choice",
                  "options": ["优化方案", "优秀方"],
                  "prefix": "现在讨论",
                  "suffix": "的问题"
                },
                "q_short": {
                  "type": "choice",
                  "options": ["是", "UI"],
                  "prefix": "答案",
                  "suffix": "错的"
                },
                "q_long_a": {
                  "type": "choice",
                  "options": ["细节", "细则"],
                  "prefix": "现在讨论优化方案",
                  "suffix": null
                }
              }
            }
        """.trimIndent()

        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(reqJson)
        assertNotNull(parsed)
        parsed!!

        assertEquals("qwen3-0.6b-q4", parsed.model)
        assertEquals(setOf("q_long_b", "q_short", "q_long_a"), parsed.originalOrderIds.toSet())
        // Sorted lexicographically by prefix for KV-cache prefix reuse
        assertEquals(
            listOf("q_long_b", "q_long_a", "q_short"),
            parsed.questions.map { it.id },
        )

        val shortQ = parsed.questions.first { it.id == "q_short" }
        val (sharedPrefix, tails) = OpenJevPromptFormatter.buildPromptCandidates(parsed.sharedHeader, shortQ)
        assertEquals(2, tails.size)
        assertEquals("${parsed.sharedHeader}答案是错的", sharedPrefix + tails[0])
        assertEquals("${parsed.sharedHeader}答案 UI 错的", sharedPrefix + tails[1])
    }

    @Test
    fun scoresToChoiceResultIsNumericallyStableAndEmitsValidSystemOneJson() {
        val options = listOf("按", "案", "安")
        val logprobs = doubleArrayOf(-1200.0, -1203.0, -1205.0)
        val result = OpenJevPromptFormatter.scoresToChoiceResult(options, logprobs)

        assertEquals("按", result.answer)
        assertTrue(result.confidence > 0.90)
        val probSum = result.probabilities.values.sum()
        assertTrue("Expected probabilities to sum to 1.0, got $probSum", abs(probSum - 1.0) < 0.002)

        val jsonStr = OpenJevPromptFormatter.formatSystemOneResponseJson(
            modelName = "qwen3-0.6b-q4",
            latencyMs = 42.36,
            answers = linkedMapOf("seg_0" to result),
        )
        val root = JSONObject(jsonStr)
        assertEquals("qwen3-0.6b-q4", root.getString("model"))
        assertEquals("logprob", root.getString("mode"))
        assertEquals(42.4, root.getDouble("latency_ms"), 0.01)

        val seg0 = root.getJSONObject("answers").getJSONObject("seg_0")
        assertEquals("choice", seg0.getString("type"))
        assertEquals("按", seg0.getString("answer"))
        assertEquals(result.confidence, seg0.getDouble("confidence"), 1e-6)
        assertEquals(
            result.probabilities["案"]!!,
            seg0.getJSONObject("probabilities").getDouble("案"),
            1e-6,
        )
    }

    @Test
    fun validatesGgufMagicHeaderAndRejectsInvalidPayloads() {
        assertTrue(LocalModelManager.isValidGgufMagic(byteArrayOf(0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0)))
        assertFalse(LocalModelManager.isValidGgufMagic(byteArrayOf(0x47, 0x47, 0x55)))
        assertFalse(LocalModelManager.isValidGgufMagic("<!DO".toByteArray()))
        assertFalse(LocalModelManager.isValidGgufMagic("{\"ok".toByteArray()))

        val tmpValid = File.createTempFile("voidinput_valid", ".gguf")
        val tmpInvalid = File.createTempFile("voidinput_invalid", ".gguf")
        try {
            tmpValid.writeBytes(byteArrayOf(0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0) + ByteArray(16))
            tmpInvalid.writeBytes("Not a GGUF file payload".toByteArray())
            assertTrue(LocalModelManager.isValidGgufFile(tmpValid))
            assertFalse(LocalModelManager.isValidGgufFile(tmpInvalid))
        } finally {
            tmpValid.delete()
            tmpInvalid.delete()
        }

        // Verify all preset URLs are clean HTTPS HuggingFace URLs
        assertEquals(3, LocalModelManager.PRESETS.size)
        for (preset in LocalModelManager.PRESETS) {
            assertTrue(preset.url.startsWith("https://huggingface.co/"))
            assertTrue(preset.url.endsWith(".gguf"))
        }

        // Native load flag check must not throw on desktop JVM test runner
        assertFalse(OpenJevNative.isAvailable)
    }

    @Test
    fun truncatedHttpDownloadIsRejectedAndPreservesPartFileForResume() = runBlocking {
        val tempDir = Files.createTempDirectory("voidinput_trunc_dl").toFile()
        val server = ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))
        val serverThread = thread(isDaemon = true) {
            try {
                server.accept().use { sock ->
                    val reader = sock.getInputStream().bufferedReader()
                    while (true) {
                        val line = reader.readLine() ?: break
                        if (line.isEmpty()) break
                    }
                    val payload = byteArrayOf(0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0) + ByteArray(24)
                    val out = sock.getOutputStream()
                    out.write(
                        "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\n"
                            .toByteArray(Charsets.US_ASCII)
                    )
                    out.write(payload)
                    out.flush()
                }
            } catch (_: Exception) {
            }
        }
        try {
            val port = server.localPort
            val preset = LocalModelPreset(
                id = "test-trunc",
                displayName = "Test Trunc",
                fileName = "test-trunc.gguf",
                url = "http://127.0.0.1:$port/model.gguf",
                expectedBytes = 100L,
                badge = "test",
                description = "test",
            )

            val ok = LocalModelManager.downloadPresetToDir(tempDir, preset)
            assertFalse(ok)
            assertEquals(DownloadStatus.ERROR, LocalModelManager.downloadState.value.status)

            val finalFile = File(tempDir, preset.fileName)
            val partFile = File(tempDir, "${preset.fileName}.part")
            assertFalse(finalFile.exists())
            assertTrue(partFile.exists())
            assertEquals(32L, partFile.length())
        } finally {
            server.close()
            serverThread.join(1000)
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun contentRangeMismatchDeletesPartAndRestartsFromZero() = runBlocking {
        assertTrue(LocalModelManager.isContentRangeValid("bytes 32-99/100", 32L))
        assertTrue(LocalModelManager.isContentRangeValid("BYTES 32-99/100", 32L))
        assertFalse(LocalModelManager.isContentRangeValid("bytes 0-99/100", 32L))
        assertFalse(LocalModelManager.isContentRangeValid(null, 32L))

        val tempDir = Files.createTempDirectory("voidinput_range_dl").toFile()
        val requestCount = AtomicInteger(0)
        val fullPayload = byteArrayOf(0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0) + ByteArray(56) { 0x2A }
        val server = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        val serverThread = thread(isDaemon = true) {
            try {
                while (!server.isClosed) {
                    server.accept().use { sock ->
                        val reader = sock.getInputStream().bufferedReader()
                        while (true) {
                            val line = reader.readLine() ?: break
                            if (line.isEmpty()) break
                        }
                        val attempt = requestCount.incrementAndGet()
                        val out = sock.getOutputStream()
                        if (attempt == 1) {
                            // Mismatched Content-Range on 206 (starts at 0 instead of 16)
                            out.write(
                                ("HTTP/1.1 206 Partial Content\r\n" +
                                    "Content-Range: bytes 0-63/64\r\n" +
                                    "Content-Length: ${fullPayload.size}\r\n" +
                                    "Connection: close\r\n\r\n").toByteArray(Charsets.US_ASCII)
                            )
                            out.write(fullPayload)
                        } else {
                            out.write(
                                ("HTTP/1.1 200 OK\r\n" +
                                    "Content-Length: ${fullPayload.size}\r\n" +
                                    "Connection: close\r\n\r\n").toByteArray(Charsets.US_ASCII)
                            )
                            out.write(fullPayload)
                        }
                        out.flush()
                    }
                }
            } catch (_: Exception) {
            }
        }
        try {
            val partFile = File(tempDir, "test-range.gguf.part")
            partFile.writeBytes(ByteArray(16) { 0x11 })

            val port = server.localPort
            val preset = LocalModelPreset(
                id = "test-range",
                displayName = "Test Range",
                fileName = "test-range.gguf",
                url = "http://127.0.0.1:$port/model.gguf",
                expectedBytes = fullPayload.size.toLong(),
                badge = "test",
                description = "test",
            )

            val ok = LocalModelManager.downloadPresetToDir(tempDir, preset)
            assertTrue(ok)
            assertEquals(2, requestCount.get())
            assertEquals(DownloadStatus.COMPLETED, LocalModelManager.downloadState.value.status)

            val finalFile = File(tempDir, preset.fileName)
            assertTrue(finalFile.exists())
            assertFalse(partFile.exists())
            assertEquals(fullPayload.size.toLong(), finalFile.length())
            assertEquals(0x47.toByte(), finalFile.readBytes()[0])
        } finally {
            server.close()
            serverThread.join(1000)
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun importModelFromStreamCleansUpPartFileOnReadFailure() = runBlocking {
        val tempDir = Files.createTempDirectory("voidinput_import_err").toFile()
        try {
            val failingStream = object : InputStream() {
                private val header = byteArrayOf(0x47, 0x47, 0x55, 0x46, 3, 0, 0, 0)
                private var pos = 0

                override fun read(): Int {
                    if (pos < header.size) return header[pos++].toInt() and 0xFF
                    throw IOException("simulated disk or SAF read failure")
                }

                override fun read(b: ByteArray, off: Int, len: Int): Int {
                    if (pos < header.size) {
                        val n = minOf(len, header.size - pos)
                        System.arraycopy(header, pos, b, off, n)
                        pos += n
                        return n
                    }
                    throw IOException("simulated disk or SAF read failure")
                }
            }

            val result = LocalModelManager.importModelFromStream(failingStream, tempDir, "broken.gguf")
            assertTrue(result.isFailure)
            assertFalse(File(tempDir, "broken.gguf").exists())
            assertFalse(File(tempDir, "broken.gguf.import.part").exists())
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun openJevLocalEngineIdleUnloadTimerSchedulesAndCancels() {
        val prevDelay = OpenJevLocalEngine.idleUnloadDelayMs
        val prevHook = OpenJevLocalEngine.onIdleUnloadTriggeredForTest
        try {
            OpenJevLocalEngine.idleUnloadDelayMs = 40L
            val cancelledLatch = CountDownLatch(1)
            OpenJevLocalEngine.onIdleUnloadTriggeredForTest = { cancelledLatch.countDown() }

            OpenJevLocalEngine.scheduleIdleUnload()
            OpenJevLocalEngine.cancelIdleUnload()
            assertFalse(
                "Cancelled idle timer must not fire",
                cancelledLatch.await(120, TimeUnit.MILLISECONDS),
            )

            val firedLatch = CountDownLatch(1)
            OpenJevLocalEngine.onIdleUnloadTriggeredForTest = { firedLatch.countDown() }
            OpenJevLocalEngine.scheduleIdleUnload()
            assertTrue(
                "Scheduled idle timer should fire after delay",
                firedLatch.await(1000, TimeUnit.MILLISECONDS),
            )
        } finally {
            OpenJevLocalEngine.cancelIdleUnload()
            OpenJevLocalEngine.idleUnloadDelayMs = prevDelay
            OpenJevLocalEngine.onIdleUnloadTriggeredForTest = prevHook
        }
    }

    @Test
    fun trimSuffixForScoringCapsLongRightContextCleanly() {
        // Short CJK or ASCII suffix -> preserved verbatim
        assertEquals("的问题", OpenJevPromptFormatter.trimSuffixForScoring("的问题"))
        assertEquals("for mobile devices", OpenJevPromptFormatter.trimSuffixForScoring("for mobile devices"))

        // Long CJK suffix (25 chars) -> capped cleanly at 12 CJK chars (24 units)
        val longCjk = "这个输入法的推理速度在手机上应该会快很多吧"
        val trimmedCjk = OpenJevPromptFormatter.trimSuffixForScoring(longCjk)
        assertEquals("这个输入法的推理速度在手", trimmedCjk)
        assertEquals(12, trimmedCjk.length)

        // Long ASCII suffix -> snaps cleanly to word boundary without slicing mid-word
        val longEn = "performance optimization benchmark results on android"
        val trimmedEn = OpenJevPromptFormatter.trimSuffixForScoring(longEn)
        assertEquals("performance optimization", trimmedEn)
    }

    @Test
    fun parseSystemOneRequestCapsLocalOptionsToEightWhileRetainingCurrentAndCapsSuffix() {
        val body = """
            {
              "model": "qwen3-0.6b-q4",
              "state": "",
              "questions": {
                "s0": {
                  "type": "choice",
                  "prefix": "今天",
                  "suffix": "这个输入法的推理速度在手机上应该会快很多吧",
                  "current": "选项十",
                  "options": ["选项一", "选项二", "选项三", "选项四", "选项五", "选项六", "选项七", "选项八", "选项九", "选项十", "选项十一", "选项十二"]
                }
              }
            }
        """.trimIndent()
        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(body)
        assertNotNull(parsed)
        parsed!!
        assertEquals(1, parsed.questions.size)
        val q = parsed.questions[0]

        // Local fast profile caps options to 8 while guaranteeing `current` is preserved
        assertEquals(OpenJevPromptFormatter.MAX_LOCAL_OPTIONS, q.options.size)
        assertTrue("current must always be preserved inside capped local options", "选项十" in q.options)
        assertEquals("这个输入法的推理", q.suffix)

        // Prompt candidates cap suffix at LOCAL_SUFFIX_MAX_UNITS (16 units = 8 CJK chars)
        val (_, tails) = OpenJevPromptFormatter.buildPromptCandidates(parsed.sharedHeader, q)
        assertEquals(OpenJevPromptFormatter.MAX_LOCAL_OPTIONS, tails.size)
        assertTrue(
            "Suffix in prompt candidates should be capped at 8 CJK chars",
            tails.all { it.endsWith("这个输入法的推理") },
        )
    }
}


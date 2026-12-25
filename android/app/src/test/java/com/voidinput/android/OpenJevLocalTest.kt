package com.voidinput.android

import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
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
        assertEquals("这个输入法的", q.suffix)

        // Prompt candidates cap suffix at LOCAL_SUFFIX_MAX_UNITS (12 units = 6 CJK chars)
        val (_, tails) = OpenJevPromptFormatter.buildPromptCandidates(parsed.sharedHeader, q)
        assertEquals(OpenJevPromptFormatter.MAX_LOCAL_OPTIONS, tails.size)
        assertTrue(
            "Suffix in prompt candidates should be capped at 6 CJK chars",
            tails.all { it.endsWith("这个输入法的") },
        )
    }

    @Test
    fun parseSnapshotJsonPreservesExtraCommittedRescoreIdsAndStraddleInsertAfterText() {
        val json = """
            {
              "composingText": "",
              "commitText": null,
              "handled": true,
              "ghostKey": "",
              "uncertainRanges": [],
              "reselectCenterText": "",
              "reselectOptions": [],
              "reselectSelectedIndex": 0,
              "reselectActive": false,
              "revision": 4,
              "needsRescore": false,
              "committedRescoreId": 12,
              "extraCommittedRescoreIds": [10, -1, 11, 13],
              "committedEdit": {
                "deleteBefore": 2,
                "deleteAfter": 1,
                "insertText": "应该",
                "insertAfterText": "去"
              },
              "hasMorePasses": false,
              "userLexiconDirty": false
            }
        """.trimIndent()
        val snap = VoidInputEngineBridge.parseSnapshotJson(json)
        assertEquals(12, snap.committedRescoreId)
        assertEquals(listOf(10, 11, 13), snap.extraCommittedRescoreIds)
        val ce = snap.committedEdit!!
        assertEquals(2, ce.deleteBefore)
        assertEquals(1, ce.deleteAfter)
        assertEquals("应该", ce.insertText)
        assertEquals("去", ce.insertAfterText)
    }

    @Test
    fun parseSystemOneRequestThreadsAndroidTrailingContextWithoutLossIntoPromptSuffix() {
        val body = """
            {
              "model": "qwen3-0.6b-q4",
              "state": "",
              "questions": {
                "s0": {
                  "type": "choice",
                  "prefix": "第一句。我们",
                  "suffix": "今天去开会",
                  "current": "是",
                  "options": ["是", "时", "事"]
                }
              }
            }
        """.trimIndent()
        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(body)
        assertNotNull(parsed)
        val q = parsed!!.questions.single()
        assertEquals("第一句。我们", q.prefix)
        assertEquals("今天去开会", q.suffix)
        val (_, tails) = OpenJevPromptFormatter.buildPromptCandidates(parsed.sharedHeader, q)
        assertEquals(listOf("是今天去开会", "时今天去开会", "事今天去开会"), tails.toList())
    }

    @Test
    fun finding1LiveRescoreContinuesWhenPendingLettersEmptyAndAbortsWhenNonEmpty() {
        assertTrue(
            "Live rescore MUST continue when active, not reselecting, and pendingLetters is empty",
            OpenJevRescoreGuards.shouldContinueLiveRescore(
                isActive = true,
                reselectActive = false,
                hasPendingLetters = false,
            ),
        )
        assertFalse(
            "Live rescore MUST stop when new pending letters arrive",
            OpenJevRescoreGuards.shouldContinueLiveRescore(
                isActive = true,
                reselectActive = false,
                hasPendingLetters = true,
            ),
        )
        assertFalse(
            OpenJevRescoreGuards.shouldContinueLiveRescore(
                isActive = false,
                reselectActive = false,
                hasPendingLetters = false,
            ),
        )
        assertFalse(
            OpenJevRescoreGuards.shouldContinueLiveRescore(
                isActive = true,
                reselectActive = true,
                hasPendingLetters = false,
            ),
        )
    }

    @Test
    fun finding6bPreservesNonSupersededCommittedRescoreIdsOnMidSentenceCommit() {
        val json = """
            {
              "composingText": "",
              "commitText": null,
              "handled": true,
              "ghostKey": "",
              "uncertainRanges": [],
              "reselectCenterText": "",
              "reselectOptions": [],
              "reselectSelectedIndex": 0,
              "reselectActive": false,
              "revision": 0,
              "needsRescore": false,
              "committedRescoreId": 11,
              "extraCommittedRescoreIds": [12],
              "supersededCommittedRescoreIds": [9],
              "hasMorePasses": false,
              "userLexiconDirty": false
            }
        """.trimIndent()
        val reconciled = VoidInputEngineBridge.parseSnapshotJson(json)
        assertEquals(listOf(9), reconciled.supersededCommittedRescoreIds)

        // When "我们 " (id 10) or "React " (id 10) is committed before "去公园" (reconciled id 11),
        // id 10 is NOT in supersededCommittedRescoreIds so BOTH 11 and 10 (+ non-superseded extras) are preserved!
        val (primaryPreserved, extrasPreserved) = OpenJevRescoreGuards.resolveMidSentenceCommitRescoreQueue(
            snapCommittedId = 10,
            snapExtraIds = listOf(8, 9),
            reconciled = reconciled,
        )
        assertEquals(11, primaryPreserved)
        assertEquals(listOf(12, 10, 8), extrasPreserved)

        // When reconciled returned null committedRescoreId and id 10 wasn't superseded, id 10 stays primary!
        val noReconTarget = reconciled.copy(committedRescoreId = null, extraCommittedRescoreIds = emptyList())
        val (fallbackPrimary, fallbackExtras) = OpenJevRescoreGuards.resolveMidSentenceCommitRescoreQueue(
            snapCommittedId = 10,
            snapExtraIds = listOf(8, 9),
            reconciled = noReconTarget,
        )
        assertEquals(10, fallbackPrimary)
        assertEquals(listOf(8), fallbackExtras)
    }

    @Test
    fun finding6cAnd6dGuardsEnforceActiveModeSelectionCancelAndComposingConsistency() {
        // #6c: modeActive == false MUST block midSentenceReconcileJob even if engineReady & isOpenJevActive
        assertFalse(
            OpenJevRescoreGuards.shouldRunMidSentenceReconcile(
                isActive = true,
                modeActive = false,
                engineReady = true,
                hasActiveClause = false,
                reselectActive = false,
                hasPendingLetters = false,
                openJevActive = true,
            ),
        )
        assertTrue(
            OpenJevRescoreGuards.shouldRunMidSentenceReconcile(
                isActive = true,
                modeActive = true,
                engineReady = true,
                hasActiveClause = false,
                reselectActive = false,
                hasPendingLetters = false,
                openJevActive = true,
            ),
        )

        // #6c: selection echo from KEYCODE_DEL (< INTERNAL_EDIT_ECHO_WINDOW_MS) must NOT cancel,
        // while external tap or non-echo selection drag MUST cancel
        assertFalse(
            OpenJevRescoreGuards.shouldCancelMidSentenceReconcileOnSelection(
                action = SelectionTapAction.IGNORE,
                isApplyingEngineEdit = false,
                newSelStart = 5,
                newSelEnd = 5,
                nowMs = 1000L,
                lastInternalEditAtMs = 950L,
            ),
        )
        assertTrue(
            OpenJevRescoreGuards.shouldCancelMidSentenceReconcileOnSelection(
                action = SelectionTapAction.SINGLE_TAP,
                isApplyingEngineEdit = false,
                newSelStart = 2,
                newSelEnd = 2,
                nowMs = 1250L,
                lastInternalEditAtMs = 950L,
            ),
        )
        assertTrue(
            OpenJevRescoreGuards.shouldCancelMidSentenceReconcileOnSelection(
                action = SelectionTapAction.IGNORE,
                isApplyingEngineEdit = false,
                newSelStart = 2,
                newSelEnd = 6,
                nowMs = 1250L,
                lastInternalEditAtMs = 950L,
            ),
        )

        // #6d: stale curDisplayed / changed InputConnection MUST abort committed rescore IC mutation
        assertFalse(
            OpenJevRescoreGuards.shouldApplyCommittedRescoreToIc(
                isActive = true,
                modeActive = true,
                reselectActive = false,
                sameIc = true,
                expectedDisplayed = "你",
                liveDisplayed = "你好",
            ),
        )
        assertFalse(
            OpenJevRescoreGuards.shouldApplyCommittedRescoreToIc(
                isActive = true,
                modeActive = true,
                reselectActive = false,
                sameIc = false,
                expectedDisplayed = "",
                liveDisplayed = "",
            ),
        )
        assertTrue(
            OpenJevRescoreGuards.shouldApplyCommittedRescoreToIc(
                isActive = true,
                modeActive = true,
                reselectActive = false,
                sameIc = true,
                expectedDisplayed = "你好",
                liveDisplayed = "你好",
            ),
        )
    }

    @Test
    fun gluedAsciiFlagsSuppressAsciiSpaceWhilePreservingCjkSpace_v0_10_11() {
        assertEquals(
            "这个值是 false 的",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "这个值是 fal",
                option = "se",
                suffix = "的",
                glueLeft = true,
                glueRight = false,
            ),
        )
        assertEquals(
            "这个值是 fal 色的",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "这个值是 fal",
                option = "色",
                suffix = "的",
                glueLeft = true,
                glueRight = false,
            ),
        )
        assertEquals(
            "jev 的",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "jev",
                option = "的",
                suffix = "",
                glueLeft = true,
            ),
        )
        assertEquals(
            "jevde",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "jev",
                option = "de",
                suffix = "",
                glueLeft = true,
            ),
        )
        assertEquals(
            "false",
            OpenJevPromptFormatter.joinWithNaturalSpace(
                prefix = "fa",
                option = "l",
                suffix = "se",
                glueLeft = true,
                glueRight = true,
            ),
        )

        val reqJson = """
            {
              "model": "qwen3-0.6b-q4",
              "state": "Page(generic): Android\nLeft: 这个值是 fal\nSentence: [seg-0] 的",
              "questions": {
                "seg-0": {
                  "type": "choice",
                  "options": ["色", "se"],
                  "prefix": "这个值是 fal",
                  "suffix": "的",
                  "glueLeft": true
                },
                "seg-1": {
                  "type": "choice",
                  "options": ["hello", "world"],
                  "prefix": "hello",
                  "suffix": ""
                }
              }
            }
        """.trimIndent()
        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(reqJson)!!
        val q0 = parsed.questions.first { it.id == "seg-0" }
        val q1 = parsed.questions.first { it.id == "seg-1" }
        assertTrue(q0.glueLeft)
        assertFalse(q0.glueRight)
        assertFalse(q1.glueLeft)
        assertFalse(q1.glueRight)

        val (sharedPrefix, tails) = OpenJevPromptFormatter.buildPromptCandidates(parsed.sharedHeader, q0)
        assertTrue(sharedPrefix.endsWith("这个值是 fal"))
        assertEquals(" 色的", tails[0])
        assertEquals("se 的", tails[1])
    }

    @Test
    fun stage1AuditBuildsExactUtf8SpansAndStage2TriageFocusesSuspiciousSpotsWithTop12Spans() {
        val spanOptionsJson = (1..14).joinToString(",") { i ->
            if (i == 10) "\"想能不能\"" else "\"选项$i\""
        }
        val reqJson = """
            {
              "model": "qwen3-1.7b-q4",
              "state": "Page(generic): Android\nSentence: 我在[seg-2]能不能把句子发给",
              "questions": {
                "span:2..3": {
                  "type": "choice",
                  "options": ["向能不能", $spanOptionsJson],
                  "prefix": "我在",
                  "suffix": "把句子发给",
                  "current": "向能不能"
                },
                "seg-0": {
                  "type": "choice",
                  "options": ["我", "握"],
                  "prefix": "",
                  "suffix": "在向能不能把句子发给",
                  "current": "我"
                },
                "seg-1": {
                  "type": "choice",
                  "options": ["在", "再"],
                  "prefix": "我",
                  "suffix": "向能不能把句子发给",
                  "current": "在"
                },
                "seg-2": {
                  "type": "choice",
                  "options": ["向", "想", "像", "响"],
                  "prefix": "我在",
                  "suffix": "能不能把句子发给",
                  "current": "向"
                },
                "seg-3": {
                  "type": "choice",
                  "options": ["能不能", "能补能"],
                  "prefix": "我在向",
                  "suffix": "把句子发给",
                  "current": "能不能"
                },
                "seg-4": {
                  "type": "choice",
                  "options": ["把", "吧", "爸"],
                  "prefix": "我在向能不能",
                  "suffix": "句子发给",
                  "current": "把"
                },
                "seg-5": {
                  "type": "choice",
                  "options": ["句子", "举子"],
                  "prefix": "我在向能不能把",
                  "suffix": "发给",
                  "current": "句子"
                },
                "seg-6": {
                  "type": "choice",
                  "options": ["发给", "发个"],
                  "prefix": "我在向能不能把句子",
                  "suffix": "",
                  "current": "发给"
                }
              }
            }
        """.trimIndent()

        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(reqJson)!!
        val audit = OpenJevPromptFormatter.buildAuditInput(parsed)
        assertNotNull(audit)
        assertEquals("[页面: Android]\n用户输入：我在向能不能把句子发给", audit!!.fullPrompt)

        // Verify exact UTF-8 byte alignment for every single question!
        val fullBytes = audit.fullPrompt.toByteArray(Charsets.UTF_8)
        for (i in parsed.questions.indices) {
            val q = parsed.questions[i]
            val sb = audit.spanStartBytes[i]
            val eb = audit.spanEndBytes[i]
            assertTrue("Question ${q.id} must align in UTF-8", sb >= 0 && eb > sb)
            val sliced = String(fullBytes.copyOfRange(sb, eb), Charsets.UTF_8)
            assertEquals("Byte slice for ${q.id} must match current text", q.current, sliced)
        }

        // Simulate real Qwen3-1.7B surprisals where `seg-2` (向) & `span:2..3` (向能不能) spike
        val suspicions = DoubleArray(parsed.questions.size) { idx ->
            when (parsed.questions[idx].id) {
                "seg-2" -> 16.04
                "span:2..3" -> 16.04
                "seg-3" -> 15.84
                "seg-1" -> 9.56
                else -> 6.10
            }
        }
        val plan = OpenJevPromptFormatter.selectTriagedQuestions(parsed, suspicions, isCommitted = false)
        val keptIds = plan.toScore.map { it.id }.toSet()
        val skippedIds = plan.skippedHealthy.map { it.id }.toSet()

        // High-suspicion error slot + overlapping span MUST be kept; healthy tail slots skipped!
        assertTrue(keptIds.contains("seg-2"))
        assertTrue(keptIds.contains("span:2..3"))
        assertTrue(plan.toScore.size <= 5)
        assertTrue("Healthy slots should be skipped to cut mobile compute", skippedIds.contains("seg-4"))
        assertTrue(skippedIds.contains("seg-5"))
        assertTrue(skippedIds.contains("seg-6"))

        // Kept span MUST be upgraded to Top-12 options so option #10 ("想能不能") survives!
        val keptSpan = plan.toScore.first { it.id == "span:2..3" }
        assertEquals(OpenJevPromptFormatter.MAX_FOCUSED_SPAN_OPTIONS, keptSpan.options.size)
        assertTrue(keptSpan.options.contains("想能不能"))

        // Skipped healthy slots produce high-confidence confirmation for current text
        val healthyConfirm = OpenJevPromptFormatter.buildHealthyConfirmation(plan.skippedHealthy.first { it.id == "seg-4" })
        assertNotNull(healthyConfirm)
        assertEquals("把", healthyConfirm!!.answer)
        assertEquals(0.92, healthyConfirm.confidence, 1e-4)
    }

    @Test
    fun earlyHealthyUncertainSlotsNeverCrowdOutLateHighSurprisalBilingualErrors() {
        // Reproduces ho-37 (`这件衣服是他们手工吗的的` -> `made`):
        // 5 slots have `uncertain = true`, where early slots (`件/衣服/是`) have LOW surprisal,
        // while late slot `seg-6` (`吗的` with option `made`) has HIGH surprisal -> MUST NOT be starved!
        val reqJson = """
            {
              "model": "qwen3-0.6b-q4",
              "state": "Page(generic): Android\n",
              "questions": {
                "seg-1": {"type":"choice","prefix":"这","suffix":"衣服是他们手工吗的的","current":"件","uncertain":true,"options":["件","间"]},
                "seg-2": {"type":"choice","prefix":"这件","suffix":"是他们手工吗的的","current":"衣服","uncertain":true,"options":["衣服","一副"]},
                "seg-3": {"type":"choice","prefix":"这件衣服","suffix":"他们手工吗的的","current":"是","uncertain":true,"options":["是","时"]},
                "seg-4": {"type":"choice","prefix":"这件衣服是","suffix":"手工吗的的","current":"他们","options":["他们","它们"]},
                "seg-5": {"type":"choice","prefix":"这件衣服是他们","suffix":"吗的的","current":"手工","uncertain":true,"options":["手工","收工"]},
                "seg-6": {"type":"choice","prefix":"这件衣服是他们手工","suffix":"的","current":"吗的","uncertain":true,"options":["吗的","made","码的"]}
              }
            }
        """.trimIndent()
        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(reqJson)!!
        val suspicions = DoubleArray(parsed.questions.size) { idx ->
            when (parsed.questions[idx].id) {
                "seg-1" -> 5.2
                "seg-2" -> 2.83
                "seg-3" -> 6.42
                "seg-4" -> 14.08
                "seg-5" -> 15.60
                "seg-6" -> 13.14
                else -> 5.0
            }
        }
        val plan = OpenJevPromptFormatter.selectTriagedQuestions(parsed, suspicions, isCommitted = false)
        val keptIds = plan.toScore.map { it.id }.toSet()
        assertTrue("Late high-surprisal bilingual slot `吗的/made` MUST be kept", keptIds.contains("seg-6"))
        assertFalse("Healthy low-surprisal early slot `衣服` should be skipped", keptIds.contains("seg-2"))
    }

    @Test
    fun highSuspicionOverflowItemsNeverReceiveFakeHealthyConfirmation() {
        // Test budget under !isCommitted: maxSlots=3, maxSpans=2, maxTotal=5
        val reqJson = """
            {
              "model": "qwen3-0.6b-q4",
              "state": "Sentence: 甲乙丙好啊丁戊",
              "questions": {
                "seg-0": {"type":"choice","prefix":"","suffix":"乙丙好啊丁戊","current":"甲","options":["甲","假"]},
                "seg-1": {"type":"choice","prefix":"甲","suffix":"丙好啊丁戊","current":"乙","options":["乙","以"]},
                "seg-2": {"type":"choice","prefix":"甲乙","suffix":"好啊丁戊","current":"丙","options":["丙","饼"]},
                "seg-3": {"type":"choice","prefix":"甲乙丙","suffix":"丁戊","current":"好啊","options":["好啊","号啊"]},
                "seg-4": {"type":"choice","prefix":"甲乙丙好啊","suffix":"戊","current":"丁","options":["丁","顶"]},
                "seg-5": {"type":"choice","prefix":"甲乙丙好啊丁","suffix":"","current":"戊","options":["戊","误"]},
                "span:0..1": {"type":"choice","prefix":"","suffix":"丙好啊丁戊","current":"甲乙","options":["甲乙","假以"]},
                "span:1..2": {"type":"choice","prefix":"甲","suffix":"好啊丁戊","current":"乙丙","options":["乙丙","以饼"]},
                "span:4..5": {"type":"choice","prefix":"甲乙丙好啊","suffix":"","current":"丁戊","options":["丁戊","顶误"]}
              }
            }
        """.trimIndent()
        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(reqJson)!!
        val suspicions = DoubleArray(parsed.questions.size) { idx ->
            when (parsed.questions[idx].id) {
                "seg-0" -> 16.0
                "seg-1" -> 15.0
                "seg-2" -> 14.0
                "seg-3" -> 2.1  // genuinely healthy low-suspicion overflow slot
                "seg-4" -> 12.0 // high-suspicion overflow slot
                "seg-5" -> 11.5 // high-suspicion overflow slot
                "span:0..1" -> 15.0
                "span:1..2" -> 14.0
                "span:4..5" -> 11.0 // overflows maxSpans/maxTotal cleanly while staying high suspicion
                else -> 5.0
            }
        }
        val plan = OpenJevPromptFormatter.selectTriagedQuestions(parsed, suspicions, isCommitted = false)
        val keptIds = plan.toScore.map { it.id }.toSet()
        val skippedIds = plan.skippedHealthy.map { it.id }.toSet()
        assertFalse(keptIds.contains("seg-4"))
        assertFalse(keptIds.contains("seg-5"))
        assertFalse(keptIds.contains("span:4..5"))
        assertTrue("Healthy low-suspicion overflow slot `seg-3` should still be skipped-healthy", skippedIds.contains("seg-3"))
        assertFalse("High-suspicion overflow slot `seg-4` must NOT emit 0.92 settled confirmation", skippedIds.contains("seg-4"))
        assertFalse("High-suspicion overflow slot `seg-5` must NOT emit 0.92 settled confirmation", skippedIds.contains("seg-5"))
        assertFalse("High-suspicion overflow span `span:4..5` must NOT emit 0.92 settled confirmation", skippedIds.contains("span:4..5"))
    }

    @Test
    fun healthyLowSurprisalSentenceEarlyExitsStage2Completely() {
        val reqJson = """
            {
              "model": "qwen3-0.6b-q4",
              "state": "Page(generic): Android\n",
              "questions": {
                "seg-0": {"type":"choice","prefix":"","suffix":"天气真不错","current":"今天","options":["今天","金天"]},
                "seg-1": {"type":"choice","prefix":"今天","suffix":"真不错","current":"天气","options":["天气","天启"]},
                "seg-2": {"type":"choice","prefix":"今天天气","suffix":"不错","current":"真","options":["真","针"]},
                "seg-3": {"type":"choice","prefix":"今天天气真","suffix":"","current":"不错","options":["不错","不措"]}
              }
            }
        """.trimIndent()
        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(reqJson)!!
        val healthySuspicions = doubleArrayOf(2.1, 3.0, 2.8, 4.1)
        val plan = OpenJevPromptFormatter.selectTriagedQuestions(parsed, healthySuspicions, isCommitted = false)
        assertTrue("Fluent low-surprisal sentence should skip Stage 2 completely", plan.toScore.isEmpty())
        assertEquals(4, plan.skippedHealthy.size)

        // If any slot is marked `uncertain`, never early-exit Stage 2 even at low surprisal
        val reqWithUncertain = reqJson.replace(
            """"current":"天气"""",
            """"current":"天气","uncertain":true""",
        )
        val parsedUncertain = OpenJevPromptFormatter.parseSystemOneRequest(reqWithUncertain)!!
        val planUncertain = OpenJevPromptFormatter.selectTriagedQuestions(parsedUncertain, healthySuspicions, isCommitted = false)
        assertEquals(1, planUncertain.toScore.size)
    }

    @Test
    fun parsesSyllablesBuildsNaturalBeamPrefixAndGatesJunkSpans() {
        val reqJson = """
            {
              "model": "qwen3-1.7b-q4",
              "state": "Context: 锄禾日当午，\n",
              "questions": {
                "span:0..2": {
                  "type": "choice",
                  "prefix": "1000",
                  "suffix": "",
                  "current": "出和日当五",
                  "options": ["出和日当五", "出何日党务"],
                  "syllables": [["出", "锄"], ["和", "禾"], ["日"], ["当"], ["五", "午"]]
                }
              }
            }
        """.trimIndent()
        val parsed = OpenJevPromptFormatter.parseSystemOneRequest(reqJson)!!
        assertEquals(1, parsed.questions.size)
        val q = parsed.questions[0]
        val syls = q.syllables
        assertNotNull(syls)
        assertEquals(5, syls!!.size)
        assertEquals(listOf("出", "锄"), syls[0])

        // Preserves natural ASCII -> CJK boundary space before the first Hanzi char!
        val beamPrefix = OpenJevPromptFormatter.buildBeamPrefix(parsed.sharedHeader, q)
        assertTrue("Expected natural space after ASCII prefix 1000, got: $beamPrefix", beamPrefix.endsWith("1000 "))

        // NLL gating: healthy & topic-shift spans skip beam search; broken spans trigger beam search
        assertFalse(OpenJevPromptFormatter.shouldTriggerSpanBeam(q, meanNll = 2.1, maxNormNll = 5.4))
        assertFalse(OpenJevPromptFormatter.shouldTriggerSpanBeam(q, meanNll = 5.43, maxNormNll = 7.18))
        assertTrue(OpenJevPromptFormatter.shouldTriggerSpanBeam(q, meanNll = 6.8, maxNormNll = 7.5))
        assertTrue(OpenJevPromptFormatter.shouldTriggerSpanBeam(q, meanNll = 3.2, maxNormNll = 9.5))

        // Short 2-char cold-start words (e.g. "好了" ~4.84 NLL) must NOT trigger unnecessary beam search
        val shortQ = q.copy(
            current = "好了",
            options = listOf("好了", "好嘞"),
            syllables = listOf(listOf("好", "号"), listOf("了", "乐")),
        )
        assertFalse(OpenJevPromptFormatter.shouldTriggerSpanBeam(shortQ, meanNll = 4.84, maxNormNll = 4.84))
        assertFalse(OpenJevPromptFormatter.shouldTriggerSpanBeam(shortQ, meanNll = 6.5, maxNormNll = 6.5))
        assertTrue(OpenJevPromptFormatter.shouldTriggerSpanBeam(shortQ, meanNll = 7.5, maxNormNll = 7.5))
        assertTrue(OpenJevPromptFormatter.shouldTriggerSpanBeam(shortQ, meanNll = 4.0, maxNormNll = 9.2))

        // Junk-span abstention prevents drifting `current` onto marginal high-NLL junk homophone
        val abstained = OpenJevPromptFormatter.maybeAbstainJunkSpan(
            question = q,
            options = q.options,
            rawScores = doubleArrayOf(-30.0, -28.5), // gain 1.5 < 2.5
            meanNll = 6.0,
            maxNormNll = 11.2,
        )
        assertNotNull(abstained)
        assertEquals("出和日当五", abstained!!.answer)
        assertTrue(abstained.confidence <= 0.49)

        // Strong gain (>= 2.5) is NOT abstained!
        val accepted = OpenJevPromptFormatter.maybeAbstainJunkSpan(
            question = q,
            options = listOf("出和日当五", "锄禾日当午"),
            rawScores = doubleArrayOf(-30.0, -8.0),
            meanNll = 6.0,
            maxNormNll = 11.2,
        )
        assertNull(accepted)
    }

    @Test
    fun beamResultLruCacheReusesIdenticalSpanAndEvictsOldest() {
        OpenJevLocalEngine.clearBeamCache()
        val syls = listOf(listOf("不", "补"), listOf("算"), listOf("跟"), listOf("手", "守"))
        val key = OpenJevLocalEngine.buildBeamCacheKey("/models/qwen3.gguf", "用户输入：不过还是", syls)
        assertNull(OpenJevLocalEngine.getCachedBeamResult(key))

        OpenJevLocalEngine.putCachedBeamResult(key, listOf("不算跟手"))
        assertEquals(listOf("不算跟手"), OpenJevLocalEngine.getCachedBeamResult(key))

        // Different prefix or model must not collide
        val otherKey = OpenJevLocalEngine.buildBeamCacheKey("/models/qwen3.gguf", "用户输入：其实", syls)
        assertNull(OpenJevLocalEngine.getCachedBeamResult(otherKey))

        // Inserting 40 more entries evicts oldest entries cleanly (cap = 32)
        for (i in 0 until 40) {
            OpenJevLocalEngine.putCachedBeamResult("k-$i", listOf("词$i"))
        }
        assertNull(OpenJevLocalEngine.getCachedBeamResult(key))
        assertEquals(listOf("词39"), OpenJevLocalEngine.getCachedBeamResult("k-39"))
        OpenJevLocalEngine.clearBeamCache()
    }
}


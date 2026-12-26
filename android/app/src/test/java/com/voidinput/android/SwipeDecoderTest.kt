package com.voidinput.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

class SwipeDecoderTest {

    private fun buildCompactGeometries(
        keyW: Float = 100f,
        keyH: Float = 120f,
        gapX: Float = 8f,
        gapY: Float = 14f,
    ): Map<String, KeyGeometry> {
        val map = HashMap<String, KeyGeometry>(32)
        val rows = listOf(
            listOf("q", "w", "e", "r", "t", "y", "u", "i", "o", "p") to 0f,
            listOf("a", "s", "d", "f", "g", "h", "j", "k", "l") to 0.35f,
            listOf("z", "x", "c", "v", "b", "n", "m") to 1.45f,
        )
        rows.forEachIndexed { r, (keys, startCol) ->
            val cy = 60f + r * (keyH + gapY)
            keys.forEachIndexed { c, k ->
                val cx = 50f + (startCol + c) * (keyW + gapX)
                map[k] = KeyGeometry(k, cx, cy, keyW, keyH)
            }
        }
        return map
    }

    private fun buildSplitGeometries(
        keyW: Float = 96f,
        keyH: Float = 112f,
        centerGap: Float = 280f,
    ): Map<String, KeyGeometry> {
        val map = HashMap<String, KeyGeometry>(32)
        val leftRows = listOf(
            listOf("q", "w", "e", "r", "t") to 0f,
            listOf("a", "s", "d", "f", "g") to 0f,
            listOf("z", "x", "c", "v") to 1.25f,
        )
        val rightRows = listOf(
            listOf("y", "u", "i", "o", "p") to 0f,
            listOf("h", "j", "k", "l") to 0.25f,
            listOf("b", "n", "m") to 0f,
        )
        val rightBaseX = 5f * (keyW + 6f) + centerGap
        for (r in 0..2) {
            val cy = 60f + r * (keyH + 12f)
            val (lKeys, lOff) = leftRows[r]
            lKeys.forEachIndexed { c, k ->
                val cx = 48f + (lOff + c) * (keyW + 6f)
                map[k] = KeyGeometry(k, cx, cy, keyW, keyH)
            }
            val (rKeys, rOff) = rightRows[r]
            rKeys.forEachIndexed { c, k ->
                val cx = rightBaseX + 48f + (rOff + c) * (keyW + 6f)
                map[k] = KeyGeometry(k, cx, cy, keyW, keyH)
            }
        }
        return map
    }

    /**
     * Synthesize a realistic human swipe path over [word] with curved corner rounding and slight
     * Gaussian-like spatial jitter.
     */
    private fun synthesizeSwipePath(
        word: String,
        geoms: Map<String, KeyGeometry>,
        jitterFraction: Float = 0.14f,
        seed: Int = 42,
    ): List<SwipePoint> {
        val rng = Random(seed)
        val dedup = StringBuilder()
        for (ch in word.lowercase()) {
            if (dedup.isEmpty() || dedup.last() != ch) dedup.append(ch)
        }
        val waypoints = dedup.map { ch ->
            val g = geoms[ch.toString()] ?: error("Missing key $ch")
            val angle = rng.nextDouble(0.0, 2.0 * Math.PI)
            val rad = rng.nextDouble(0.0, jitterFraction.toDouble())
            SwipePoint(
                x = g.centerX + (cos(angle) * rad * g.width).toFloat(),
                y = g.centerY + (sin(angle) * rad * g.height).toFloat(),
                timeMs = 0L,
            )
        }
        if (waypoints.size < 2) return waypoints

        // Interpolate smoothly between waypoints with mild Catmull-Rom-like corner rounding
        val pts = ArrayList<SwipePoint>(waypoints.size * 8)
        var tMs = 1000L
        for (i in 0 until waypoints.size - 1) {
            val a = waypoints[i]
            val b = waypoints[i + 1]
            val steps = 8
            for (s in 0 until steps) {
                val u = s.toFloat() / steps.toFloat()
                pts.add(
                    SwipePoint(
                        x = a.x + (b.x - a.x) * u,
                        y = a.y + (b.y - a.y) * u,
                        timeMs = tMs,
                    )
                )
                tMs += 12L
            }
        }
        pts.add(waypoints.last().copy(timeMs = tMs))
        return pts
    }

    private fun loadRealOrFallbackDecoder(): SwipeDecoder {
        val decoder = SwipeDecoder()
        val candidates = listOf(
            File("src/main/assets/lexicon.json"),
            File("app/src/main/assets/lexicon.json"),
            File("android/app/src/main/assets/lexicon.json"),
        )
        val assetFile = candidates.firstOrNull { it.isFile }
        if (assetFile != null) {
            decoder.loadFromLexiconJson(assetFile.readText())
            assertTrue("Expected real lexicon > 5000 words, got ${decoder.wordCount}", decoder.wordCount > 5000)
        } else {
            val fallbackWords = listOf(
                "the" to 9.5f, "and" to 9.2f, "hello" to 7.8f, "world" to 8.4f, "would" to 8.3f,
                "pull" to 7.1f, "pill" to 6.5f, "full" to 7.5f, "pool" to 6.8f, "push" to 7.2f,
                "form" to 8.1f, "from" to 9.0f, "want" to 8.4f, "what" to 9.1f,
                "android" to 7.4f, "keyboard" to 7.2f, "google" to 8.0f, "swipe" to 6.6f,
                "input" to 7.6f, "computer" to 7.9f, "message" to 7.7f, "thanks" to 7.8f,
                "please" to 8.1f, "because" to 8.5f, "working" to 8.0f, "problem" to 8.1f,
                "feature" to 7.5f, "to" to 9.4f, "in" to 9.3f, "on" to 9.1f, "is" to 9.3f,
                "it" to 9.2f, "go" to 8.4f, "as" to 9.0f, "no" to 8.7f, "we" to 8.9f,
            )
            decoder.loadFromEntries(
                fallbackWords.map { (w, f) -> SwipeLexiconEntry(w, w, f) }
            )
        }
        return decoder
    }

    @Test
    fun decodesCommonAndLongEnglishSwipesAccuratelyOnCompactAndSplitLayouts() {
        val decoder = loadRealOrFallbackDecoder()
        val compactGeoms = buildCompactGeometries()
        val splitGeoms = buildSplitGeometries()

        val testWords = listOf(
            "hello", "world", "the", "and", "pull", "android", "keyboard", "google",
            "swipe", "input", "computer", "message", "thanks", "please", "because",
            "working", "problem", "feature", "to", "in", "on", "go", "is", "it",
        )

        var compactTop1 = 0
        var compactTop3 = 0
        var splitTop1 = 0
        var splitTop3 = 0
        val startNs = System.nanoTime()

        for ((idx, word) in testWords.withIndex()) {
            val cPath = synthesizeSwipePath(word, compactGeoms, jitterFraction = 0.14f, seed = 100 + idx)
            val cRes = decoder.decode(cPath, compactGeoms, isSplit = false, maxCandidates = 10)
            assertTrue("No candidates for compact '$word'", cRes.isNotEmpty())
            val cRank = cRes.indexOfFirst { it.lower == word }
            if (cRank == 0) compactTop1++
            if (cRank in 0..2) compactTop3++

            val sPath = synthesizeSwipePath(word, splitGeoms, jitterFraction = 0.12f, seed = 200 + idx)
            val sRes = decoder.decode(sPath, splitGeoms, isSplit = true, maxCandidates = 10)
            assertTrue("No candidates for split '$word'", sRes.isNotEmpty())
            val sRank = sRes.indexOfFirst { it.lower == word }
            if (sRank == 0) splitTop1++
            if (sRank in 0..2) splitTop3++
        }

        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
        val avgMs = elapsedMs / (testWords.size * 2)

        assertTrue(
            "Compact Top-1 accuracy too low: $compactTop1/${testWords.size}",
            compactTop1 >= (testWords.size * 0.85).toInt(),
        )
        assertTrue(
            "Compact Top-3 recall too low: $compactTop3/${testWords.size}",
            compactTop3 >= (testWords.size * 0.95).toInt(),
        )
        assertTrue(
            "Split Top-1 accuracy too low: $splitTop1/${testWords.size}",
            splitTop1 >= (testWords.size * 0.80).toInt(),
        )
        assertTrue(
            "Split Top-3 recall too low: $splitTop3/${testWords.size}",
            splitTop3 >= (testWords.size * 0.90).toInt(),
        )
        assertTrue("Average decode latency too high: ${avgMs}ms", avgMs < 20.0)
    }

    @Test
    fun distinguishesOrderSensitivePairsAndAppliesShiftCapitalization() {
        val decoder = loadRealOrFallbackDecoder()
        val geoms = buildCompactGeometries()

        // Order-sensitive pair: 'form' (f -> o -> r -> m) vs 'from' (f -> r -> o -> m)
        val formRes = decoder.decode(
            synthesizeSwipePath("form", geoms, jitterFraction = 0.08f, seed = 7),
            geoms,
            isSplit = false,
        )
        val fromRes = decoder.decode(
            synthesizeSwipePath("from", geoms, jitterFraction = 0.08f, seed = 8),
            geoms,
            isSplit = false,
        )
        assertEquals("form", formRes.firstOrNull()?.lower)
        assertEquals("from", fromRes.firstOrNull()?.lower)

        // Shift capitalization preserves uppercase initial letter across all candidates
        val capHello = decoder.decode(
            synthesizeSwipePath("hello", geoms, jitterFraction = 0.10f, seed = 9),
            geoms,
            isSplit = false,
            uppercase = true,
        )
        assertTrue(capHello.isNotEmpty())
        assertEquals("Hello", capHello[0].word)
        assertTrue(capHello.all { it.word.first().isUpperCase() })
    }

    @Test
    fun smartAutoSpacingPrependsSpaceAppropriatelyWithoutDanglingSpaces() {
        // Start of field or after whitespace / opening brackets -> NO space
        assertFalse(SwipeSpacingHelper.shouldPrependSpace("", autoSpaceCjkLatin = true))
        assertFalse(SwipeSpacingHelper.shouldPrependSpace("hello ", autoSpaceCjkLatin = true))
        assertFalse(SwipeSpacingHelper.shouldPrependSpace("line1\n", autoSpaceCjkLatin = true))
        assertFalse(SwipeSpacingHelper.shouldPrependSpace("(", autoSpaceCjkLatin = true))
        assertFalse(SwipeSpacingHelper.shouldPrependSpace("「", autoSpaceCjkLatin = true))
        assertFalse(SwipeSpacingHelper.shouldPrependSpace("path/", autoSpaceCjkLatin = true))
        assertFalse(SwipeSpacingHelper.shouldPrependSpace("foo-", autoSpaceCjkLatin = true))

        // After Latin letter, digit, closing punct -> YES space
        assertTrue(SwipeSpacingHelper.shouldPrependSpace("hello", autoSpaceCjkLatin = true))
        assertTrue(SwipeSpacingHelper.shouldPrependSpace("item 3", autoSpaceCjkLatin = true))
        assertTrue(SwipeSpacingHelper.shouldPrependSpace("done.", autoSpaceCjkLatin = true))
        assertTrue(SwipeSpacingHelper.shouldPrependSpace("hi,", autoSpaceCjkLatin = true))

        // After CJK Hanzi -> respects autoSpaceCjkLatin setting
        assertTrue(SwipeSpacingHelper.shouldPrependSpace("你好", autoSpaceCjkLatin = true))
        assertFalse(SwipeSpacingHelper.shouldPrependSpace("你好", autoSpaceCjkLatin = false))

        // Trailing-space swallow helper before ASCII punctuation
        assertTrue(SwipeSpacingHelper.shouldSwallowTrailingSpaceBeforePunct(",", "hello "))
        assertTrue(SwipeSpacingHelper.shouldSwallowTrailingSpaceBeforePunct(".", "hello "))
        assertFalse(SwipeSpacingHelper.shouldSwallowTrailingSpaceBeforePunct("a", "hello "))
        assertFalse(SwipeSpacingHelper.shouldSwallowTrailingSpaceBeforePunct(".", "hello"))

        // Zero-width spaces injected by WebView/Compose editors MUST NOT block auto-spacing
        assertTrue(SwipeSpacingHelper.shouldPrependSpace("hello\u200B", autoSpaceCjkLatin = true))
        assertTrue(SwipeSpacingHelper.shouldPrependSpace("你好\uFEFF", autoSpaceCjkLatin = true))
        assertTrue(SwipeSpacingHelper.shouldPrependSpace("\"ok\"", autoSpaceCjkLatin = true))
    }

    @Test
    fun englishAutoCapHandlesSentenceStartStandaloneIAndAbbreviations() {
        // 1. Sentence-start detection
        assertTrue(EnglishAutoCap.isAtSentenceStart(""))
        assertTrue(EnglishAutoCap.isAtSentenceStart("   "))
        assertTrue(EnglishAutoCap.isAtSentenceStart("Hello\n"))
        assertTrue(EnglishAutoCap.isAtSentenceStart("Hello. "))
        assertTrue(EnglishAutoCap.isAtSentenceStart("Really? "))
        assertTrue(EnglishAutoCap.isAtSentenceStart("Done! "))
        assertTrue(EnglishAutoCap.isAtSentenceStart("She said \"hi.\" "))
        assertTrue(EnglishAutoCap.isAtSentenceStart("你好。"))
        assertTrue(EnglishAutoCap.isAtSentenceStart("你好！ "))

        // Mid-sentence, abbreviations, and ellipses -> NOT sentence start
        assertFalse(EnglishAutoCap.isAtSentenceStart("Hello "))
        assertFalse(EnglishAutoCap.isAtSentenceStart("Hello, "))
        assertFalse(EnglishAutoCap.isAtSentenceStart("See e.g. "))
        assertFalse(EnglishAutoCap.isAtSentenceStart("Call Dr. "))
        assertFalse(EnglishAutoCap.isAtSentenceStart("Mr. "))
        assertFalse(EnglishAutoCap.isAtSentenceStart("Wait.. "))

        // 2. Word formatting (sentence start, standalone I / I'm / days, preserving camelCase)
        assertEquals("Hello", EnglishAutoCap.formatEnglishWord("hello", atSentenceStart = true))
        assertEquals("hello", EnglishAutoCap.formatEnglishWord("hello", atSentenceStart = false))
        assertEquals("I", EnglishAutoCap.formatEnglishWord("i", atSentenceStart = false))
        assertEquals("I'm", EnglishAutoCap.formatEnglishWord("im", atSentenceStart = false))
        assertEquals("I'm", EnglishAutoCap.formatEnglishWord("i'm", atSentenceStart = false))
        assertEquals("I've", EnglishAutoCap.formatEnglishWord("i've", atSentenceStart = false))
        assertEquals("Monday", EnglishAutoCap.formatEnglishWord("monday", atSentenceStart = false))
        assertEquals("iPhone", EnglishAutoCap.formatEnglishWord("iPhone", atSentenceStart = true))

        // 3. Standalone tapped 'i' -> 'I' on space/punct/newline, NOT in code tokens
        assertTrue(EnglishAutoCap.shouldAutoCapStandaloneI("i", " "))
        assertTrue(EnglishAutoCap.shouldAutoCapStandaloneI("hello i", " "))
        assertTrue(EnglishAutoCap.shouldAutoCapStandaloneI("hello, i", "'"))
        assertTrue(EnglishAutoCap.shouldAutoCapStandaloneI("(i", " "))
        assertFalse(EnglishAutoCap.shouldAutoCapStandaloneI("hi", " "))
        assertFalse(EnglishAutoCap.shouldAutoCapStandaloneI("foo.i", " "))
        assertFalse(EnglishAutoCap.shouldAutoCapStandaloneI("item_i", " "))
        assertFalse(EnglishAutoCap.shouldAutoCapStandaloneI("arr[i", "]"))
        assertFalse(EnglishAutoCap.shouldAutoCapStandaloneI("for(i", "="))
    }

    @Test
    fun respectsGeometryForEyesOnMeAndFiltersDistantCandidatesFromOpenJev() {
        val decoder = loadRealOrFallbackDecoder()
        val compactGeoms = buildCompactGeometries()
        val splitGeoms = buildSplitGeometries()

        // Clean swipes for "eyes", "on", "me" must rank Top-1 on both compact and split layouts
        for ((idx, word) in listOf("eyes", "on", "me").withIndex()) {
            val cRes = decoder.decode(
                synthesizeSwipePath(word, compactGeoms, jitterFraction = 0.10f, seed = 300 + idx),
                compactGeoms,
                isSplit = false,
                maxCandidates = 12,
            )
            assertTrue("Expected candidates for compact '$word'", cRes.isNotEmpty())
            assertEquals("Compact Top-1 mismatch for '$word': ${cRes.take(5)}", word, cRes[0].lower)

            val sRes = decoder.decode(
                synthesizeSwipePath(word, splitGeoms, jitterFraction = 0.10f, seed = 400 + idx),
                splitGeoms,
                isSplit = true,
                maxCandidates = 12,
            )
            assertTrue("Expected candidates for split '$word'", sRes.isNotEmpty())
            assertEquals("Split Top-1 mismatch for '$word': ${sRes.take(5)}", word, sRes[0].lower)
        }

        // Clean "eyes" swipe must exclude geometrically distant words from OpenJev rescore subset
        val eyesRes = decoder.decode(
            synthesizeSwipePath("eyes", compactGeoms, jitterFraction = 0.08f, seed = 501),
            compactGeoms,
            isSplit = false,
            maxCandidates = 12,
        )
        assertEquals("eyes", eyesRes.firstOrNull()?.lower)
        val eyesRescore = SwipeDecoder.selectRescoreCandidates(eyesRes)
        assertTrue(
            "Clean 'eyes' swipe should send at most 2 tight candidates to OpenJev, got: ${eyesRescore.map { it.lower }}",
            eyesRescore.size <= 2,
        )
        assertEquals("eyes", eyesRescore[0].lower)

        // Margin filter unit check: retains close geometric competitors (including better geoScore)
        // while dropping geometrically distant tail candidates
        val synthetic = listOf(
            SwipeCandidate(word = "eyes", lower = "eyes", score = -1.2f, geoScore = -3.0f),
            SwipeCandidate(word = "eyre", lower = "eyre", score = -2.1f, geoScore = -2.9f),
            SwipeCandidate(word = "uses", lower = "uses", score = -2.8f, geoScore = -5.2f),
            SwipeCandidate(word = "else", lower = "else", score = -3.4f, geoScore = -5.9f),
        )
        val filtered = SwipeDecoder.selectRescoreCandidates(synthetic)
        assertEquals(listOf("eyes", "eyre"), filtered.map { it.lower })
    }
}

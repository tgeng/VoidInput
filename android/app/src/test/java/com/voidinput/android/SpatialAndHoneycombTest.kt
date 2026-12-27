package com.voidinput.android

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

class SpatialAndHoneycombTest {
    @Test
    fun spatialModelRanksBorderTouchBetweenDAndFAndAdaptsDualModeOffsets() {
        val model = SpatialTouchModel()
        model.updateKeyGeometry(KeyGeometry("s", 100f, 100f, 80f, 100f))
        model.updateKeyGeometry(KeyGeometry("d", 184f, 100f, 80f, 100f))
        model.updateKeyGeometry(KeyGeometry("f", 268f, 100f, 80f, 100f))
        model.updateKeyGeometry(KeyGeometry("g", 352f, 100f, 80f, 100f))

        // Tap right near the 'd'/'f' border (slightly closer to 'd')
        val dist = model.classifyTouch(222f, 100f, isSplit = false)
        assertTrue(dist.size >= 2)
        assertEquals("d", dist[0].key)
        assertEquals("f", dist[1].key)
        // Both border keys should have strong, close probabilities
        assertTrue(dist[1].logProb > -1.2)

        // Personal EMA calibration in split mode must stay independent from compact mode
        repeat(20) {
            model.recordCalibration(isSplit = true, x = 285f, y = 100f, intendedKey = "f")
        }
        val splitJson = model.exportPersonalOffsets(isSplit = true)
        val compactJson = model.exportPersonalOffsets(isSplit = false)
        assertTrue(splitJson.contains("\"f\""))
        assertEquals("{}", compactJson)
    }

    @Test
    fun honeycombClustersHighestProbabilityCandidatesClosestInRing1AndClampsToViewport() {
        val candidates = (0 until 15).map { idx ->
            ReselectCandidateUi(
                index = idx,
                text = "字$idx",
                kind = "zh",
                isCurrent = idx == 0,
                priority = 1f - idx * 0.05f,
            )
        }

        val cells = HoneycombLayoutEngine.buildCells(
            centerText = "你",
            candidates = candidates,
            anchorX = 20f, // Very close to left edge -> must clamp inside viewport!
            anchorY = 300f,
            viewportWidth = 1080f,
            viewportHeight = 1600f,
            baseRadiusPx = 60f,
        )

        val center = cells.first { it.isCenter }
        val ring1 = cells.filter { it.ring == 1 }
        val ring2 = cells.filter { it.ring == 2 }
        assertEquals(6, ring1.size)
        assertEquals(8, ring2.size)

        // All Ring 1 cells must be closer to center than all Ring 2 cells
        val maxRing1Dist = ring1.maxOf { hypot(it.centerX - center.centerX, it.centerY - center.centerY) }
        val minRing2Dist = ring2.minOf { hypot(it.centerX - center.centerX, it.centerY - center.centerY) }
        assertTrue(maxRing1Dist < minRing2Dist)

        // Every cell must stay strictly inside [0, viewportWidth]
        for (cell in cells) {
            assertTrue("Cell ${cell.label} left edge clipped", cell.centerX - cell.radius >= 0f)
            assertTrue("Cell ${cell.label} right edge clipped", cell.centerX + cell.radius <= 1080f)
        }

        // Hit-testing center returns center cell; hit-testing a Ring 1 cell returns that candidate; far away returns null
        assertEquals(-1, HoneycombLayoutEngine.hitTest(center.centerX, center.centerY, cells)?.candidateIndex)
        val firstRing1 = ring1.first()
        val hit = HoneycombLayoutEngine.hitTest(firstRing1.centerX + 5f, firstRing1.centerY - 4f, cells)
        assertNotNull(hit)
        assertEquals(firstRing1.candidateIndex, hit?.candidateIndex)
        assertNull(HoneycombLayoutEngine.hitTest(999f, 1500f, cells))
    }

    @Test
    fun honeycombCellsRemainStationaryWhenIsCurrentStaysAnchoredOnCenterAcrossPreviews() {
        val baseCandidates = (0 until 10).map { idx ->
            ReselectCandidateUi(
                index = idx,
                text = "字$idx",
                kind = "zh",
                isCurrent = idx == 0,
                priority = 1f - idx * 0.08f,
            )
        }

        val initialCells = HoneycombLayoutEngine.buildCells(
            centerText = "字0",
            candidates = baseCandidates,
            anchorX = 540f,
            anchorY = 720f,
            viewportWidth = 1080f,
            viewportHeight = 1600f,
            baseRadiusPx = 64f,
        )

        // Simulating live hover/preview updates: isCurrent remains anchored on centerIndex (idx == 0),
        // so surrounding hex cell positions, indices, and radii remain identical!
        val previewRebuiltCells = HoneycombLayoutEngine.buildCells(
            centerText = "字0",
            candidates = baseCandidates.map { it.copy() },
            anchorX = 540f,
            anchorY = 720f,
            viewportWidth = 1080f,
            viewportHeight = 1600f,
            baseRadiusPx = 64f,
        )

        assertEquals(initialCells, previewRebuiltCells)
        val targetCell = initialCells.first { !it.isCenter && it.ring == 1 }
        val hitAtRelease = HoneycombLayoutEngine.hitTest(
            targetCell.centerX,
            targetCell.centerY,
            previewRebuiltCells,
        )
        assertNotNull(hitAtRelease)
        assertEquals(targetCell.candidateIndex, hitAtRelease?.candidateIndex)
    }

    @Test
    fun selectionTapGuardFiltersFocusEchoesAndSelectionsWhileAllowingDeliberateTaps() {
        val baseNow = 5000L
        val startedLongAgo = 1000L
        val editedLongAgo = 2000L

        // 1. Deliberate user tap from caret 10 -> caret 3: MUST trigger!
        assertTrue(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 10,
                oldSelEnd = 10,
                newSelStart = 3,
                newSelEnd = 3,
                nowMs = baseNow,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )

        // 2. Initial input focus (oldSelStart == -1 or within START_INPUT_GRACE_MS): MUST ignore
        assertFalse(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = -1,
                oldSelEnd = -1,
                newSelStart = 5,
                newSelEnd = 5,
                nowMs = baseNow,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )
        assertFalse(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 5,
                oldSelEnd = 5,
                newSelStart = 2,
                newSelEnd = 2,
                nowMs = baseNow,
                inputStartedAtMs = baseNow - 100L,
                lastInternalEditAtMs = editedLongAgo,
            )
        )

        // 3. Internal edit echo (isApplyingEngineEdit or within INTERNAL_EDIT_ECHO_WINDOW_MS): MUST ignore
        assertFalse(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = true,
                oldSelStart = 10,
                oldSelEnd = 10,
                newSelStart = 3,
                newSelEnd = 3,
                nowMs = baseNow,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )
        assertFalse(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 10,
                oldSelEnd = 10,
                newSelStart = 9,
                newSelEnd = 9,
                nowMs = baseNow,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = baseNow - 80L,
            )
        )

        // 4. Text selection drag (newSelStart != newSelEnd) or collapsing selection (oldSelStart != oldSelEnd): MUST ignore
        assertFalse(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 2,
                oldSelEnd = 2,
                newSelStart = 2,
                newSelEnd = 6,
                nowMs = baseNow,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )
        assertFalse(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 2,
                oldSelEnd = 6,
                newSelStart = 2,
                newSelEnd = 2,
                nowMs = baseNow,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )

        // 5. Inactive mode or unchanged caret: MUST ignore
        assertFalse(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = false,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 10,
                oldSelEnd = 10,
                newSelStart = 3,
                newSelEnd = 3,
                nowMs = baseNow,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )
        assertFalse(
            SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 3,
                oldSelEnd = 3,
                newSelStart = 3,
                newSelEnd = 3,
                nowMs = baseNow,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )
    }

    @Test
    fun gboardEnglishSymbolLayoutMatchesBothPagesExactly() {
        assertEquals(listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"), GBOARD_SYMBOL_P1_ROW_1)
        assertEquals(listOf("@", "#", "$", "_", "&", "-", "+", "(", ")", "/"), GBOARD_SYMBOL_P1_ROW_2)
        assertEquals(listOf("*", "\"", "'", ":", ";", "!", "?"), GBOARD_SYMBOL_P1_ROW_3)

        assertEquals(listOf("~", "`", "|", "•", "√", "π", "÷", "×", "¶", "∆"), GBOARD_SYMBOL_P2_ROW_1)
        assertEquals(listOf("£", "¢", "€", "¥", "^", "°", "=", "{", "}", "\\"), GBOARD_SYMBOL_P2_ROW_2)
        assertEquals(listOf("%", "©", "®", "™", "✓", "[", "]"), GBOARD_SYMBOL_P2_ROW_3)
    }

    @Test
    fun cjkRadicalTableClassifiesCommonPianpangBushouAccurately() {
        // 氵 (水 radical 85)
        val waterRad = CjkRadicalTable.radicalIdForChar('法')
        assertTrue(waterRad > 0)
        assertEquals(waterRad, CjkRadicalTable.radicalIdForChar('滑'))
        assertEquals(waterRad, CjkRadicalTable.radicalIdForChar('清'))

        // 扌 (手 radical 64)
        val handRad = CjkRadicalTable.radicalIdForChar('打')
        assertEquals(handRad, CjkRadicalTable.radicalIdForChar('搭'))
        assertEquals(handRad, CjkRadicalTable.radicalIdForChar('措'))
        assertTrue(handRad != waterRad)

        // 讠 (言 radical 149)
        val speechRad = CjkRadicalTable.radicalIdForChar('试')
        assertEquals(speechRad, CjkRadicalTable.radicalIdForChar('诗'))
        assertEquals(speechRad, CjkRadicalTable.radicalIdForChar('话'))

        // Non-CJK returns 0
        assertEquals(0, CjkRadicalTable.radicalIdForChar('a'))
    }

    @Test
    fun honeycombSplitsSpatialGroupsOnOppositeSidesAndGrowsOrganicallyBeyondThreeLayers() {
        // 1. 50/50 spatial split: 'fa' vs 'da'
        val faChars = listOf("法", "罚", "伐", "乏", "阀", "砝", "珐", "垡")
        val daChars = listOf("大", "打", "达", "答", "搭", "哒", "嗒", "沓")
        val spatialCandidates = buildList {
            add(ReselectCandidateUi(0, "发", "发", "zh", isCurrent = true, priority = 1f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 0.52f))
            faChars.forEachIndexed { i, ch ->
                add(ReselectCandidateUi(1 + i, ch, ch, "zh", isCurrent = false, priority = 0.95f - i * 0.08f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 0.52f))
            }
            daChars.forEachIndexed { i, ch ->
                add(ReselectCandidateUi(20 + i, ch, ch, "zh", isCurrent = false, priority = 0.95f - i * 0.08f, groupId = "zh:da", groupLabel = "da", groupWeight = 0.48f))
            }
        }

        val splitCells = HoneycombLayoutEngine.buildCells(
            centerText = "发",
            candidates = spatialCandidates,
            anchorX = 540f,
            anchorY = 600f,
            viewportWidth = 1080f,
            viewportHeight = 1400f,
            baseRadiusPx = 56f,
        )
        val center = splitCells.first { it.isCenter }
        val faPlaced = splitCells.filter { it.groupId == "zh:fa" }
        val daPlaced = splitCells.filter { it.groupId == "zh:da" }
        assertEquals(faChars.size, faPlaced.size)
        assertEquals(daChars.size, daPlaced.size)

        // 'fa' group sits cleanly on the LEFT half; 'da' group sits cleanly on the RIGHT half!
        val avgFaX = faPlaced.map { it.centerX }.average()
        val avgDaX = daPlaced.map { it.centerX }.average()
        assertTrue("Expected fa left of center ($avgFaX) and da right of center ($avgDaX)", avgFaX < center.centerX && avgDaX > center.centerX)

        // 2. Asymmetric 2/3 ZH (24 chars) + 1/3 EN (3 words) grows organically past 3 layers on the ZH side!
        val denseZh = listOf("试", "是", "事", "市", "世", "视", "诗", "时", "室", "式", "示", "师", "识", "实", "使", "始", "势", "适", "释", "饰", "逝", "誓", "嗜", "拭")
        val asymCandidates = buildList {
            add(ReselectCandidateUi(0, "是", "是", "zh", isCurrent = true, priority = 1f, groupId = "zh:ui", groupLabel = "ui", groupWeight = 0.68f))
            denseZh.forEachIndexed { i, ch ->
                add(ReselectCandidateUi(1 + i, ch, ch, "zh", isCurrent = false, priority = 0.98f - i * 0.03f, groupId = "zh:ui", groupLabel = "ui", groupWeight = 0.68f))
            }
            listOf("UI", "ui", "Ui").forEachIndexed { i, w ->
                add(ReselectCandidateUi(50 + i, w, w, "en", isCurrent = false, priority = 0.9f - i * 0.2f, groupId = "en", groupLabel = "EN", groupWeight = 0.32f))
            }
        }

        val asymCells = HoneycombLayoutEngine.buildCells(
            centerText = "是",
            candidates = asymCandidates,
            anchorX = 540f,
            anchorY = 700f,
            viewportWidth = 1080f,
            viewportHeight = 1400f,
            baseRadiusPx = 56f,
        )
        val asymCenter = asymCells.first { it.isCenter }
        val zhCells = asymCells.filter { it.groupId == "zh:ui" }
        val enCells = asymCells.filter { it.groupId == "en" }
        assertTrue("Dense ZH side should grow organically to >= 3 layers", zhCells.maxOf { it.ring } >= 3)
        assertEquals(3, enCells.size)
        // All EN cells occupy the right-hand wedge
        assertTrue(enCells.all { it.centerX > asymCenter.centerX })
        // Every single cell stays strictly inside viewport bounds
        for (cell in asymCells) {
            assertTrue(cell.centerX - cell.radius >= 0f)
            assertTrue(cell.centerX + cell.radius <= 1080f)
            assertTrue(cell.centerY - cell.radius >= 0f)
            assertTrue(cell.centerY + cell.radius <= 1400f)
        }

        // Radical clustering: 试 & 诗 (both 讠 radical 149) should be placed near each other (<= 2.6 radii apart)
        val shi1 = zhCells.first { it.label == "试" }
        val shi2 = zhCells.first { it.label == "诗" }
        val radPairDist = hypot(shi1.centerX - shi2.centerX, shi1.centerY - shi2.centerY)
        assertTrue("Same-radical chars 试 & 诗 should cluster closely (dist=$radPairDist)", radPairDist <= 56f * 2.5f)
    }

    @Test
    fun honeycombFlushZeroGapTessellationAndDeduplicatesLabels() {
        val baseR = 56f
        val candidatesWithDupes = listOf(
            ReselectCandidateUi(0, "发", "发", "zh", isCurrent = true, priority = 1.0f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            // Duplicate of centerText and duplicate surrounding chars MUST be stripped!
            ReselectCandidateUi(1, "发", "发", "zh", isCurrent = false, priority = 0.99f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            ReselectCandidateUi(2, "法", "法", "zh", isCurrent = false, priority = 0.95f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            ReselectCandidateUi(3, "法", "方法", "zh", isCurrent = false, priority = 0.94f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            ReselectCandidateUi(4, "罚", "罚", "zh", isCurrent = false, priority = 0.90f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            ReselectCandidateUi(5, "伐", "伐", "zh", isCurrent = false, priority = 0.85f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            ReselectCandidateUi(6, "乏", "乏", "zh", isCurrent = false, priority = 0.80f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            ReselectCandidateUi(7, "阀", "阀", "zh", isCurrent = false, priority = 0.75f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            ReselectCandidateUi(8, "砝", "砝", "zh", isCurrent = false, priority = 0.70f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
            ReselectCandidateUi(9, "珐", "珐", "zh", isCurrent = false, priority = 0.65f, groupId = "zh:fa", groupLabel = "fa", groupWeight = 1f),
        )

        val cells = HoneycombLayoutEngine.buildCells(
            centerText = "发",
            candidates = candidatesWithDupes,
            anchorX = 540f,
            anchorY = 700f,
            viewportWidth = 1080f,
            viewportHeight = 1400f,
            baseRadiusPx = baseR,
        )

        // Strict deduplication: every visible label (including center) is unique!
        val labels = cells.map { it.label }
        assertEquals(labels.size, labels.toSet().size)
        assertEquals(1, labels.count { it == "发" })
        assertEquals(1, labels.count { it == "法" })
        assertEquals(8, cells.size) // center + 7 unique surrounding

        // Zero-gap flush tessellation: uniform radius across ALL rings & exact sqrt(3) * R spacing!
        val center = cells.first { it.isCenter }
        val expectedEdgeSpacing = baseR * kotlin.math.sqrt(3.0).toFloat()
        for (cell in cells) {
            assertEquals("Tile ${cell.label} must use uniform flush radius", baseR, cell.radius, 0.01f)
            if (cell.ring == 1) {
                val dist = hypot(cell.centerX - center.centerX, cell.centerY - center.centerY)
                assertEquals(
                    "Ring-1 tile ${cell.label} must sit flush against center hex edge",
                    expectedEdgeSpacing,
                    dist,
                    0.5f,
                )
            }
        }
    }

    @Test
    fun visualSimilarityClusteringPlacesLookAlikeCharsAdjacent() {
        // 请/清/情/晴/睛 all have DIFFERENT Kangxi radicals (讠/氵/忄/日/目) yet share the visual stem 青!
        val qingFamily = listOf('请', '清', '情', '晴', '睛')
        val fam0 = CjkVisualSimilarity.visualFamilyForChar('请')
        assertTrue(fam0 > 0)
        for (ch in qingFamily) {
            assertEquals("Expected $ch to share visual family with 请", fam0, CjkVisualSimilarity.visualFamilyForChar(ch))
        }
        assertEquals(
            CjkVisualSimilarity.visualFamilyForChar('未'),
            CjkVisualSimilarity.visualFamilyForChar('末'),
        )
        assertEquals(
            CjkVisualSimilarity.visualFamilyForChar('己'),
            CjkVisualSimilarity.visualFamilyForChar('已'),
        )

        // Mix 青-family chars with non-青 homophones and verify 青-family tiles cluster tightly together!
        val mixedQing = listOf("轻", "请", "倾", "庆", "清", "卿", "情", "氢", "晴", "顷", "睛", "磬")
        val cands = buildList {
            add(ReselectCandidateUi(0, "青", "青", "zh", isCurrent = true, priority = 1f, groupId = "zh:qk", groupLabel = "qk", groupWeight = 1f))
            mixedQing.forEachIndexed { i, ch ->
                add(ReselectCandidateUi(1 + i, ch, ch, "zh", isCurrent = false, priority = 0.96f - i * 0.05f, groupId = "zh:qk", groupLabel = "qk", groupWeight = 1f))
            }
        }
        val cells = HoneycombLayoutEngine.buildCells(
            centerText = "青",
            candidates = cands,
            anchorX = 540f,
            anchorY = 700f,
            viewportWidth = 1080f,
            viewportHeight = 1400f,
            baseRadiusPx = 56f,
        )
        val qingCells = cells.filter { it.label in setOf("请", "清", "情", "晴", "睛") }
        assertEquals(5, qingCells.size)
        // Every 青-family char should sit right beside at least one other 青-family char (<= 1.15 * sqrt(3) * R)
        val flushStep = 56f * kotlin.math.sqrt(3.0).toFloat()
        for (c in qingCells) {
            val minPeerDist = qingCells
                .filter { it.label != c.label }
                .minOf { hypot(it.centerX - c.centerX, it.centerY - c.centerY) }
            assertTrue(
                "Look-alike char ${c.label} should touch a visual twin (minPeerDist=$minPeerDist, flushStep=$flushStep)",
                minPeerDist <= flushStep * 1.15f,
            )
        }
    }

    @Test
    fun floatingKeyboardLayoutClampsOutOfRangeValuesCleanly() {
        val clamped = FloatingKeyboardLayout(
            widthFraction = 0.1f,
            heightScale = 3.0f,
            offsetXFraction = -0.5f,
            offsetYFraction = 1.9f,
        ).clamped()
        assertEquals(FloatingKeyboardLayout.MIN_WIDTH_FRACTION, clamped.widthFraction, 1e-4f)
        assertEquals(FloatingKeyboardLayout.MAX_HEIGHT_SCALE, clamped.heightScale, 1e-4f)
        assertEquals(0f, clamped.offsetXFraction, 1e-4f)
        assertEquals(1f, clamped.offsetYFraction, 1e-4f)
    }

    @Test
    fun floatingKeyboardSplitLayoutClampsTwoHalfValuesCleanly() {
        val defaultSplit = FloatingKeyboardLayout.DEFAULT_SPLIT
        assertEquals(0.35f, defaultSplit.widthFraction, 1e-4f)
        assertEquals(defaultSplit, defaultSplit.clampedForSplit())

        val lowClamped = FloatingKeyboardLayout(
            widthFraction = 0.10f,
            heightScale = 0.20f,
            offsetXFraction = -0.10f,
            offsetYFraction = -0.30f,
        ).clampedForSplit()
        assertEquals(FloatingKeyboardLayout.MIN_SPLIT_HALF_WIDTH_FRACTION, lowClamped.widthFraction, 1e-4f)
        assertEquals(FloatingKeyboardLayout.MIN_HEIGHT_SCALE, lowClamped.heightScale, 1e-4f)
        assertEquals(0f, lowClamped.offsetXFraction, 1e-4f)
        assertEquals(0f, lowClamped.offsetYFraction, 1e-4f)

        val highClamped = FloatingKeyboardLayout(
            widthFraction = 0.85f,
            heightScale = 2.00f,
            offsetXFraction = 0.50f,
            offsetYFraction = 1.50f,
        ).clampedForSplit()
        assertEquals(FloatingKeyboardLayout.MAX_SPLIT_HALF_WIDTH_FRACTION, highClamped.widthFraction, 1e-4f)
        assertEquals(FloatingKeyboardLayout.MAX_HEIGHT_SCALE, highClamped.heightScale, 1e-4f)
        assertEquals(FloatingKeyboardLayout.MAX_SPLIT_EDGE_INSET_FRACTION, highClamped.offsetXFraction, 1e-4f)
        assertEquals(1f, highClamped.offsetYFraction, 1e-4f)
    }

    @Test
    fun selectionTapGuardRequiresDoubleTapAndIgnoresLongPressSelection() {
        val t0 = 10_000L
        val startedLongAgo = t0 - 2_000L
        val editedLongAgo = t0 - 2_000L

        // 1. Single tap moves cursor -> SINGLE_TAP (arms catcher, does NOT open Honeycomb!)
        assertEquals(
            SelectionTapAction.SINGLE_TAP,
            SelectionTapGuard.classifySelectionChange(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 12,
                oldSelEnd = 12,
                newSelStart = 5,
                newSelEnd = 5,
                nowMs = t0,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
                lastTapSelStart = -1,
                lastTapAtMs = 0L,
            )
        )

        // 2. Fast double-tap triggering native word selection around offset 5 -> DOUBLE_TAP_WORD_SELECTED
        assertEquals(
            SelectionTapAction.DOUBLE_TAP_WORD_SELECTED,
            SelectionTapGuard.classifySelectionChange(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 5,
                oldSelEnd = 5,
                newSelStart = 4,
                newSelEnd = 6,
                nowMs = t0 + 180L,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
                lastTapSelStart = 5,
                lastTapAtMs = t0,
            )
        )

        // 3. Long-press word selection (no recent prior tap at offset) -> IGNORE (preserves copy/paste!)
        assertEquals(
            SelectionTapAction.IGNORE,
            SelectionTapGuard.classifySelectionChange(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 12,
                oldSelEnd = 12,
                newSelStart = 4,
                newSelEnd = 6,
                nowMs = t0 + 900L,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
                lastTapSelStart = 5,
                lastTapAtMs = t0,
            )
        )

        // 4. Second collapsed tap within 1 char & 620ms -> DOUBLE_TAP_COLLAPSED
        assertEquals(
            SelectionTapAction.DOUBLE_TAP_COLLAPSED,
            SelectionTapGuard.classifySelectionChange(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 5,
                oldSelEnd = 5,
                newSelStart = 6,
                newSelEnd = 6,
                nowMs = t0 + 260L,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
                lastTapSelStart = 5,
                lastTapAtMs = t0,
            )
        )
    }

    @Test
    fun honeycombJoystickMapperReachesBottomTilesNearBezelAndAutoGlidesAtEdges() {
        val candidates = (0 until 20).map { idx ->
            ReselectCandidateUi(
                index = idx,
                text = "字$idx",
                kind = "zh",
                isCurrent = idx == 0,
                priority = 1f - idx * 0.04f,
            )
        }
        val cells = HoneycombLayoutEngine.buildCells(
            centerText = "字0",
            candidates = candidates,
            anchorX = 540f,
            anchorY = 700f,
            viewportWidth = 1080f,
            viewportHeight = 2000f,
            baseRadiusPx = 60f,
        )

        // Finger touches Spacebar right above the bottom phone bezel (only 42dp of travel downward!)
        val density = 3f
        val bounds = HoneycombJoystickMapper.buildBounds(
            cells = cells,
            downRootX = 540f,
            downRootY = 2000f - 42f * density,
            screenWidthPx = 1080f,
            screenHeightPx = 2000f,
            density = density,
        )
        assertNotNull(bounds)
        val b = bounds!!
        assertTrue("Downward gain should be amplified near bottom bezel (${b.gainDown})", b.gainDown >= 2.0f)

        // A short 28dp downward stroke MUST reach all the way to the bottom-most Honeycomb tile and clamp cleanly
        val (_, afterDownY) = HoneycombJoystickMapper.stepAndClamp(
            curX = b.centerX,
            curY = b.centerY,
            stepX = 0f,
            stepY = 28f * density,
            bounds = b,
        )
        val bottomMostY = cells.maxOf { it.centerY }
        assertTrue(
            "Expected short downward slide ($afterDownY) to reach bottom-most tile ($bottomMostY)",
            afterDownY >= bottomMostY - 1f,
        )
        assertTrue("Virtual cursor must clamp strictly at maxY", afterDownY <= b.maxY + 0.01f)

        // Pushing further past bounds clamps strictly so reversing direction moves back immediately with zero dead-zone
        val (_, clampedDownY) = HoneycombJoystickMapper.stepAndClamp(
            curX = b.centerX,
            curY = afterDownY,
            stepX = 0f,
            stepY = 200f,
            bounds = b,
        )
        assertEquals(b.maxY, clampedDownY, 0.01f)
        val (_, reversedY) = HoneycombJoystickMapper.stepAndClamp(
            curX = b.centerX,
            curY = clampedDownY,
            stepX = 0f,
            stepY = -10f,
            bounds = b,
        )
        assertTrue("Reversing direction must immediately move cursor upward", reversedY < clampedDownY)

        // Screen-edge auto-glide: interior -> (0, 0); near bottom/left/right/top edges -> non-zero glide vector!
        val edgeZone = 22f * density
        val maxStep = 4.2f * density
        val (midX, midY) = HoneycombJoystickMapper.computeEdgeGlideDelta(540f, 1000f, 1080f, 2000f, edgeZone, maxStep)
        assertEquals(0f, midX, 1e-4f)
        assertEquals(0f, midY, 1e-4f)

        val (botX, botY) = HoneycombJoystickMapper.computeEdgeGlideDelta(540f, 1990f, 1080f, 2000f, edgeZone, maxStep)
        assertEquals(0f, botX, 1e-4f)
        assertTrue("Near bottom edge must auto-glide downward", botY > 0f)

        val (leftX, _) = HoneycombJoystickMapper.computeEdgeGlideDelta(8f, 1000f, 1080f, 2000f, edgeZone, maxStep)
        assertTrue("Near left edge must auto-glide leftward", leftX < 0f)

        val (rightX, _) = HoneycombJoystickMapper.computeEdgeGlideDelta(1072f, 1000f, 1080f, 2000f, edgeZone, maxStep)
        assertTrue("Near right edge must auto-glide rightward", rightX > 0f)

        val (_, topY) = HoneycombJoystickMapper.computeEdgeGlideDelta(540f, 10f, 1080f, 2000f, edgeZone, maxStep)
        assertTrue("Near top edge must auto-glide upward", topY < 0f)
    }

    @Test
    fun selectionTapGuardDetachesActiveComposingWhenUserMovesCursorAway() {
        val now = 10_000L
        val startedLongAgo = now - 3_000L
        val editedLongAgo = now - 2_000L

        // 1. User taps earlier in the text (cursor moves from composing end 15 -> 4): MUST detach!
        assertTrue(
            SelectionTapGuard.shouldDetachActiveComposing(
                hasActiveClause = true,
                isApplyingEngineEdit = false,
                oldSelStart = 15,
                newSelStart = 4,
                newSelEnd = 4,
                candidatesStart = 10,
                candidatesEnd = 15,
                nowMs = now,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )

        // 2. User taps inside composing span (10..15 -> 12): MUST detach so new typing inserts at 12, not 15!
        assertTrue(
            SelectionTapGuard.shouldDetachActiveComposing(
                hasActiveClause = true,
                isApplyingEngineEdit = false,
                oldSelStart = 15,
                newSelStart = 12,
                newSelEnd = 12,
                candidatesStart = 10,
                candidatesEnd = 15,
                nowMs = now,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )

        // 3. User makes a range selection elsewhere (2..6): MUST detach!
        assertTrue(
            SelectionTapGuard.shouldDetachActiveComposing(
                hasActiveClause = true,
                isApplyingEngineEdit = false,
                oldSelStart = 15,
                newSelStart = 2,
                newSelEnd = 6,
                candidatesStart = 10,
                candidatesEnd = 15,
                nowMs = now,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )

        // 4. Caret stays right at candidatesEnd (15): do NOT detach
        assertFalse(
            SelectionTapGuard.shouldDetachActiveComposing(
                hasActiveClause = true,
                isApplyingEngineEdit = false,
                oldSelStart = 15,
                newSelStart = 15,
                newSelEnd = 15,
                candidatesStart = 10,
                candidatesEnd = 15,
                nowMs = now,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )

        // 5. Internal engine edit echo or no active clause or startup grace: MUST NOT detach
        assertFalse(
            SelectionTapGuard.shouldDetachActiveComposing(
                hasActiveClause = true,
                isApplyingEngineEdit = true,
                oldSelStart = 15,
                newSelStart = 4,
                newSelEnd = 4,
                candidatesStart = 10,
                candidatesEnd = 15,
                nowMs = now,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )
        assertFalse(
            SelectionTapGuard.shouldDetachActiveComposing(
                hasActiveClause = true,
                isApplyingEngineEdit = false,
                oldSelStart = 15,
                newSelStart = 4,
                newSelEnd = 4,
                candidatesStart = 10,
                candidatesEnd = 15,
                nowMs = now,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = now - 60L,
            )
        )
        assertFalse(
            SelectionTapGuard.shouldDetachActiveComposing(
                hasActiveClause = false,
                isApplyingEngineEdit = false,
                oldSelStart = 15,
                newSelStart = 4,
                newSelEnd = 4,
                candidatesStart = -1,
                candidatesEnd = -1,
                nowMs = now,
                inputStartedAtMs = startedLongAgo,
                lastInternalEditAtMs = editedLongAgo,
            )
        )
    }

    @Test
    fun cursorMoveGuardClampsHorizontalStepsAtStartAndEndIncludingEmojis() {
        // At offset 0 (charsBefore == 0): MUST return 0 so WeChat never jumps focus out to Voice button!
        assertEquals(0, CursorMoveGuard.clampHorizontalSteps(dx = -1, charsBefore = 0, charsAfter = 10))
        assertEquals(0, CursorMoveGuard.clampHorizontalSteps(dx = -8, charsBefore = 0, charsAfter = 10))

        // At end of text (charsAfter == 0): MUST return 0!
        assertEquals(0, CursorMoveGuard.clampHorizontalSteps(dx = 1, charsBefore = 10, charsAfter = 0))
        assertEquals(0, CursorMoveGuard.clampHorizontalSteps(dx = 6, charsBefore = 10, charsAfter = 0))

        // Near boundary (<= 2 chars): cap to 1 step per tick to prevent async overshoot
        assertEquals(-1, CursorMoveGuard.clampHorizontalSteps(dx = -5, charsBefore = 2, charsAfter = 10))
        assertEquals(1, CursorMoveGuard.clampHorizontalSteps(dx = 5, charsBefore = 10, charsAfter = 2))

        // Surrogate-pair emoji counts as 1 logical character (not 2 UTF-16 code units!)
        assertEquals(1, CursorMoveGuard.countLogicalChars("😀"))
        assertEquals(2, CursorMoveGuard.countLogicalChars("你😀"))
        assertEquals(-1, CursorMoveGuard.clampHorizontalSteps(dx = -3, charsBefore = CursorMoveGuard.countLogicalChars("😀"), charsAfter = 5))

        // Mid-text: allows full requested step up to available chars
        assertEquals(-4, CursorMoveGuard.clampHorizontalSteps(dx = -4, charsBefore = 10, charsAfter = 10))
        assertEquals(3, CursorMoveGuard.clampHorizontalSteps(dx = 3, charsBefore = 10, charsAfter = 10))
    }

    @Test
    fun cursorMoveGuardStopsHorizontalWrapAcrossNewlinesAndSoftWrappedLines() {
        // Hard newline boundaries: sliding left/right MUST stop at '\n' instead of wrapping lines!
        assertEquals(0, CursorMoveGuard.charsBeforeOnCurrentLine("第一行\n"))
        assertEquals(2, CursorMoveGuard.charsBeforeOnCurrentLine("第一行\n你好"))
        assertEquals(0, CursorMoveGuard.charsAfterOnCurrentLine("\n第三行"))
        assertEquals(3, CursorMoveGuard.charsAfterOnCurrentLine("世界啊\n第三行"))
        assertEquals(
            0,
            CursorMoveGuard.clampHorizontalSteps(
                dx = -3,
                charsBefore = CursorMoveGuard.charsBeforeOnCurrentLine("第一行\n"),
                charsAfter = 10,
            )
        )
        assertEquals(
            0,
            CursorMoveGuard.clampHorizontalSteps(
                dx = 3,
                charsBefore = 10,
                charsAfter = CursorMoveGuard.charsAfterOnCurrentLine("\n第三行"),
            )
        )

        // Soft-wrap visual line jump detection (lineHeight = 60px -> threshold = 27px)
        assertFalse(CursorMoveGuard.isVisualLineWrap(lockedLineY = 300f, currentLineY = 304f, lineHeightPx = 60f))
        assertTrue(CursorMoveGuard.isVisualLineWrap(lockedLineY = 300f, currentLineY = 240f, lineHeightPx = 60f))
        assertTrue(CursorMoveGuard.isVisualLineWrap(lockedLineY = 300f, currentLineY = 360f, lineHeightPx = 60f))

        // Soft-wrap directional wall blocks continued pushing in same dir, unlocks on opposite dir
        assertTrue(CursorMoveGuard.shouldBlockSoftWrap(dx = -1, blockedDir = -1))
        assertFalse(CursorMoveGuard.shouldBlockSoftWrap(dx = 1, blockedDir = -1))
        assertTrue(CursorMoveGuard.shouldBlockSoftWrap(dx = 2, blockedDir = 1))
        assertFalse(CursorMoveGuard.shouldBlockSoftWrap(dx = -2, blockedDir = 1))
        assertFalse(CursorMoveGuard.shouldBlockSoftWrap(dx = -1, blockedDir = 0))
    }

    @Test
    fun cursorMoveGuardLandsHoveringOnTopOfCharConsistentlyAtLeftEdge() {
        // Character spans X = [100f, 140f] (width = 40f).
        // 1. Approaching from LEFT (dir = +1): stepped from 100f -> 140f, reticle hovered directly on top (120f) ->
        //    MUST step back (-1) to 100f (LEFT edge of the hovered char for Look-Right-First Honeycomb!)
        assertEquals(-1, CursorMoveGuard.resolveCharLandingUndo(prevX = 100f, newX = 140f, targetX = 120f, dir = 1))
        assertEquals(-1, CursorMoveGuard.resolveCharLandingUndo(prevX = 100f, newX = 140f, targetX = 105f, dir = 1))
        // Aiming past 85% right edge (>= 134f) -> stay at 140f (right gap / next char!)
        assertEquals(0, CursorMoveGuard.resolveCharLandingUndo(prevX = 100f, newX = 140f, targetX = 138f, dir = 1))

        // 2. Approaching from RIGHT (dir = -1): stepped from 140f -> 100f, reticle hovered directly on top (120f) ->
        //    ALREADY at 100f (LEFT edge of the hovered char!), return 0!
        assertEquals(0, CursorMoveGuard.resolveCharLandingUndo(prevX = 140f, newX = 100f, targetX = 120f, dir = -1))
        assertEquals(0, CursorMoveGuard.resolveCharLandingUndo(prevX = 140f, newX = 100f, targetX = 102f, dir = -1))
        // Aiming at rightmost edge (> 134f) -> step +1 right to 140f
        assertEquals(1, CursorMoveGuard.resolveCharLandingUndo(prevX = 140f, newX = 100f, targetX = 138f, dir = -1))

        // 3. Past visible line right edge detection for API 34+ SelectGesture
        val lines = listOf(LineBoundsF(20f, 100f, 320f, 150f))
        assertFalse(CursorMoveGuard.isPastLineRightEdge(targetX = 200f, targetY = 125f, lineBounds = lines))
        assertTrue(CursorMoveGuard.isPastLineRightEdge(targetX = 350f, targetY = 125f, lineBounds = lines))
        assertFalse(CursorMoveGuard.isPastLineRightEdge(targetX = 350f, targetY = 250f, lineBounds = lines))
    }

    @Test
    fun honeycombMultiSectorNearLeftEdgeSpillsOrganicallySoShuAppears() {
        // Reproduces exact user screenshot: center "数" near left screen edge with 3 sectors (zh:uu + en + zh:ui).
        val uuChars = listOf(
            "书", "术", "属", "树", "述", "束", "输", "熟", "殊", "叔",
            "舒", "署", "鼠", "疏", "恕", "竖", "朱", "淑", "赎", "梳",
            "暑", "蔬", "枢", "蜀", "墅", "倏", "薯", "庶", "抒", "戍",
        )
        val candidates = ArrayList<ReselectCandidateUi>()
        candidates.add(ReselectCandidateUi(0, "数", "数", "zh", isCurrent = true, priority = 1f, groupId = "zh:uu", groupLabel = "uu", groupWeight = 0.65f))
        uuChars.forEachIndexed { idx, ch ->
            candidates.add(
                ReselectCandidateUi(
                    index = idx + 1,
                    text = ch,
                    replacementText = ch,
                    kind = "zh",
                    isCurrent = false,
                    priority = 0.95f - idx * 0.02f,
                    groupId = "zh:uu",
                    groupLabel = "uu",
                    groupWeight = 0.65f,
                )
            )
        }
        val enStart = candidates.size
        listOf("uu", "UI", "us", "up").forEachIndexed { idx, w ->
            candidates.add(
                ReselectCandidateUi(enStart + idx, w, w, "en", false, 0.9f - idx * 0.1f, "en", "EN", 0.20f)
            )
        }
        val uiStart = candidates.size
        listOf("是", "式").forEachIndexed { idx, ch ->
            candidates.add(
                ReselectCandidateUi(uiStart + idx, ch, ch, "zh", false, 0.9f - idx * 0.1f, "zh:ui", "ui", 0.15f)
            )
        }

        val cells = HoneycombLayoutEngine.buildCells(
            centerText = "数",
            candidates = candidates,
            anchorX = 60f,
            anchorY = 980f,
            viewportWidth = 1080f,
            viewportHeight = 1350f,
            baseRadiusPx = 68f,
        )
        val placedLabels = cells.map { it.label }.toSet()
        assertTrue("Expected 竖 to be placed via organic edge spill even near left edge", "竖" in placedLabels)
        assertTrue("Expected >= 25 zh:uu tiles placed", cells.count { it.groupId == "zh:uu" } >= 25)
    }

    @Test
    fun trackpadTextLayoutAndHoverDistinguishesOnCharVsBetweenCharsAndSentenceEnd() {
        val text = "光标变成一条竖线\n落在末尾"
        val density = 3f
        val line1 = LineBoundsF(left = 40f, top = 100f, right = 440f, bottom = 154f) // 8 chars -> 50px each
        val line2 = LineBoundsF(left = 40f, top = 160f, right = 240f, bottom = 214f) // 4 chars -> 50px each
        val layout = TrackpadTextLayoutBuilder.build(
            fullText = text,
            caretOffset = 4, // before '一' on line 1 (x = 40 + 4*50 = 240)
            hasAbsoluteOffsets = true,
            caretWindowX = 240f,
            caretWindowY = 127f,
            lineHeightPx = 54f,
            visibleLineBoundsWindow = listOf(line1, line2),
            viewportLeft = 40f,
            viewportRight = 1000f,
            measureCharWidth = { 50f },
        )
        assertNotNull(layout)
        assertEquals(2, layout!!.lines.size)
        assertEquals(8, layout.lines[0].chars.size)
        assertEquals(4, layout.lines[1].chars.size)

        // 1. Center of '竖' (offset 6, X = [340, 390], center = 365) -> ON_CHAR!
        val onShu = TrackpadHoverResolver.resolve(ptrX = 365f, ptrY = 127f, layout = layout, density = density)
        assertEquals(TrackpadHoverMode.ON_CHAR, onShu.mode)
        assertEquals('竖', onShu.charBox?.char)
        assertEquals(6, onShu.targetOffset)

        // 2. Gap between '条' (offset 5, [290, 340]) and '竖' (offset 6, [340, 390]) at X = 340 -> BETWEEN_CHARS!
        val between = TrackpadHoverResolver.resolve(ptrX = 340f, ptrY = 127f, layout = layout, density = density)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, between.mode)
        assertEquals(6, between.targetOffset)
        assertEquals(340f, between.beamX, 1f)

        // 3. Past right edge of last char on line 2 (X = 320f, Y = 187f) -> exact sentence end!
        val atEnd = TrackpadHoverResolver.resolve(ptrX = 320f, ptrY = 187f, layout = layout, density = density)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, atEnd.mode)
        assertTrue(atEnd.isAtSentenceEnd)
        assertEquals(text.length, atEnd.targetOffset)
        assertEquals(240f, atEnd.beamX, 1f)

        // 4. Below last line -> also snaps cleanly to exact sentence end!
        val belowEnd = TrackpadHoverResolver.resolve(ptrX = 120f, ptrY = 290f, layout = layout, density = density)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, belowEnd.mode)
        assertTrue(belowEnd.isAtSentenceEnd)
        assertEquals(text.length, belowEnd.targetOffset)
    }

    @Test
    fun trackpadLiftStabilizerEliminatesCapacitiveLiftOffDrift() {
        val density = 3f
        val stabilizer = TrackpadLiftStabilizer()
        // Thumb holds steady on '竖' at (365f, 127f) from t=900..1000
        stabilizer.record(900L, 365f, 127f)
        stabilizer.record(950L, 365f, 127f)
        stabilizer.record(990L, 365f, 127f)
        // Final 35ms lift-off finger roll shifts 24px (~8dp <= 18dp) right onto the adjacent gap!
        stabilizer.record(1015L, 376f, 129f)
        stabilizer.record(1030L, 389f, 131f)

        val (stableX, stableY) = stabilizer.resolveStableLiftPosition(
            upTimeMs = 1035L,
            currentX = 389f,
            currentY = 131f,
            density = density,
        )
        // MUST roll back ~45ms to (365f, 127f) so lift-off roll never drifts off '竖'!
        assertEquals(365f, stableX, 0.5f)
        assertEquals(127f, stableY, 0.5f)
    }

    @Test
    fun directTapCharResolverTargetsExactCharRegardlessOfLeftOrRightHalfTap() {
        val text = "今天天气很好"
        // Caret landed at offset 2 (between '天' #1 and '天' #2) because Tap 1 hit the RIGHT half of char 1 ('天')!
        // Char 0: [40, 90], Char 1: [90, 140], Char 2: [140, 190], ...
        val layout = TrackpadTextLayoutBuilder.build(
            fullText = text,
            caretOffset = 2,
            hasAbsoluteOffsets = true,
            caretWindowX = 140f,
            caretWindowY = 127f,
            lineHeightPx = 54f,
            visibleLineBoundsWindow = listOf(LineBoundsF(40f, 100f, 340f, 154f)),
            viewportLeft = 40f,
            viewportRight = 400f,
            measureCharWidth = { 50f },
        )

        // Tap 2 lands at the SAME spot — right half of char 1 (X = 128f, inside [90, 140]):
        // MUST shift caret left to offset 1 ('天' #1) and anchor Honeycomb at char 1's center (115f)!
        val rightHalfHit = DirectTapCharResolver.resolve(
            layout = layout,
            tapWindowX = 128f,
            tapWindowY = 127f,
            caretWindowX = 140f,
            fallbackHasCharLeft = true,
            fallbackHasCharRight = true,
            leftBiasThresholdPx = 9f,
        )
        assertTrue(rightHalfHit.resolvedByLayout)
        assertEquals(1, rightHalfHit.targetOffset)
        assertTrue(rightHalfHit.needsCaretMove)
        assertEquals(115f, rightHalfHit.anchorX, 0.5f)

        // Tap 2 lands on the LEFT half of char 2 (X = 152f, inside [140, 190]):
        // Caret is already at offset 2 -> keeps offset 2 ('天' #2) without redundant caret move!
        val leftHalfHit = DirectTapCharResolver.resolve(
            layout = layout,
            tapWindowX = 152f,
            tapWindowY = 127f,
            caretWindowX = 140f,
            fallbackHasCharLeft = true,
            fallbackHasCharRight = true,
            leftBiasThresholdPx = 9f,
        )
        assertTrue(leftHalfHit.resolvedByLayout)
        assertEquals(2, leftHalfHit.targetOffset)
        assertFalse(leftHalfHit.needsCaretMove)
        assertEquals(165f, leftHalfHit.anchorX, 0.5f)
    }

    @Test
    fun directTapCharResolverHandlesRightHalfOfFinalCharAndLayoutlessFallback() {
        val text = "今天很好"
        // Tap 1 hit right half of '好' (offset 3, [190, 240]) -> caret landed at end (offset 4, X = 240f)
        val layout = TrackpadTextLayoutBuilder.build(
            fullText = text,
            caretOffset = 4,
            hasAbsoluteOffsets = true,
            caretWindowX = 240f,
            caretWindowY = 127f,
            lineHeightPx = 54f,
            visibleLineBoundsWindow = listOf(LineBoundsF(40f, 100f, 240f, 154f)),
            viewportLeft = 40f,
            viewportRight = 400f,
            measureCharWidth = { 50f },
        )

        val endRightHalf = DirectTapCharResolver.resolve(
            layout = layout,
            tapWindowX = 228f,
            tapWindowY = 127f,
            caretWindowX = 240f,
            fallbackHasCharLeft = true,
            fallbackHasCharRight = false,
            leftBiasThresholdPx = 9f,
        )
        assertEquals(3, endRightHalf.targetOffset)
        assertTrue(endRightHalf.needsCaretMove)
        assertEquals(215f, endRightHalf.anchorX, 0.5f)

        // Without layout (host app omitted text/bounds): tapping left of caret shifts left by 1
        val layoutlessLeftOfCaret = DirectTapCharResolver.resolve(
            layout = null,
            tapWindowX = 122f,
            tapWindowY = 127f,
            caretWindowX = 140f,
            fallbackHasCharLeft = true,
            fallbackHasCharRight = true,
            leftBiasThresholdPx = 9f,
        )
        assertFalse(layoutlessLeftOfCaret.resolvedByLayout)
        assertTrue(layoutlessLeftOfCaret.needsCaretMove)
        assertTrue(layoutlessLeftOfCaret.shiftLeftByOne)
    }

    @Test
    fun spatialTouchModelAppliesBigramThumbTravelUndershootPrior() {
        val model = SpatialTouchModel()
        // Row of 4 keys: e=[100], r=[200], t=[300], y=[400] (each width=100, height=100)
        model.updateKeyGeometry(KeyGeometry("e", 100f, 100f, 100f, 100f))
        model.updateKeyGeometry(KeyGeometry("r", 200f, 100f, 100f, 100f))
        model.updateKeyGeometry(KeyGeometry("t", 300f, 100f, 100f, 100f))
        model.updateKeyGeometry(KeyGeometry("y", 400f, 100f, 100f, 100f))

        // Tap right on the midpoint between 'r' (200) and 't' (300) at X = 250f:
        // If prevKey was 'e' (left, X = 100f), reaching right toward 't' undershoots slightly left toward 'e',
        // making 't' more plausible than when prevKey was 'y' (right, X = 400f)!
        val afterE = model.classifyTouch(250f, 100f, isSplit = false, prevKey = "e")
        val afterY = model.classifyTouch(250f, 100f, isSplit = false, prevKey = "y")

        val tProbAfterE = afterE.first { it.key == "t" }.logProb
        val tProbAfterY = afterY.first { it.key == "t" }.logProb
        val rProbAfterY = afterY.first { it.key == "r" }.logProb
        val rProbAfterE = afterE.first { it.key == "r" }.logProb

        assertTrue("Expected 't' to gain probability when traveling from left key 'e'", tProbAfterE > tProbAfterY)
        assertTrue("Expected 'r' to gain probability when traveling from right key 'y'", rProbAfterY > rProbAfterE)
    }

    @Test
    fun trackpadTextLayoutCalibratesUncalibratedPaintAcrossNewlineAndMultiLineSoftWrapWithZeroDrift() {
        // 1. Exact repro of Screenshot_20261213-144332 ("我看现在好不好使呢\n拉拉两|"):
        //    Compose bodyLarge renders at 16.5sp (49.5px/char @ 3x) while uncalibrated Paint measured 18.24sp (+14% wider!).
        //    Previously, Line 0 dropped '我' and stretched 8 chars across 9 char widths (shifting '好' by +0.625 char!).
        val realW = 49.5f
        val wrongPaintW = 56.4f // +14% too wide!
        val leftX = 100f
        val text1 = "我看现在好不好使呢\n拉拉两"
        val layout1 = TrackpadTextLayoutBuilder.build(
            fullText = text1,
            caretOffset = text1.length,
            hasAbsoluteOffsets = true,
            caretWindowX = leftX + 3f * realW,
            caretWindowY = 200f + 72f + 36f,
            lineHeightPx = 72f,
            visibleLineBoundsWindow = listOf(
                LineBoundsF(leftX, 200f, leftX + 9f * realW, 272f),
                LineBoundsF(leftX, 272f, leftX + 3f * realW, 344f),
            ),
            viewportLeft = 52f, // Outer OutlinedTextField border 16dp left of inner text!
            viewportRight = 980f,
            measureCharWidth = { wrongPaintW },
        )!!
        assertEquals(2, layout1.lines.size)
        val line0 = layout1.lines[0]
        assertEquals("Line 0 must keep ALL 9 chars without dropping '我'", 0, line0.startOffset)
        assertEquals(9, line0.endOffset)
        assertEquals(9, line0.chars.size)
        for (i in 0 until 9) {
            val expectedLeft = leftX + i * realW
            assertEquals("Char $i ('${text1[i]}') left must align within 1px", expectedLeft, line0.chars[i].left, 1.0f)
            assertEquals("Char $i ('${text1[i]}') right must align within 1px", expectedLeft + realW, line0.chars[i].right, 1.0f)
        }

        // 2. Five-line soft-wrapped paragraph (75 chars, 15 chars/line, ZERO newlines) with +15% Paint width error:
        //    Must maintain ZERO cumulative offset drift all the way from Line 4 up to Line 0!
        val lineChars = 15
        val fullSoft = "一二三四五六七八九十甲乙丙丁戊".repeat(5) // 75 chars across 5 lines
        val softLineW = lineChars * realW
        val visible5 = (0 until 5).map { li ->
            val top = 100f + li * 72f
            LineBoundsF(leftX, top, leftX + softLineW, top + 72f)
        }
        val layout5 = TrackpadTextLayoutBuilder.build(
            fullText = fullSoft,
            caretOffset = fullSoft.length,
            hasAbsoluteOffsets = true,
            caretWindowX = leftX + softLineW,
            caretWindowY = 100f + 4 * 72f + 36f,
            lineHeightPx = 72f,
            visibleLineBoundsWindow = visible5,
            viewportLeft = 52f,
            viewportRight = leftX + softLineW + 40f,
            measureCharWidth = { realW * 1.15f },
        )!!
        assertEquals(5, layout5.lines.size)
        for (li in 0 until 5) {
            assertEquals("Soft-wrap line $li startOffset", li * lineChars, layout5.lines[li].startOffset)
            assertEquals("Soft-wrap line $li endOffset", (li + 1) * lineChars, layout5.lines[li].endOffset)
            assertEquals("Soft-wrap line $li first char left", leftX, layout5.lines[li].chars.first().left, 1.5f)
            assertEquals("Soft-wrap line $li mid char left", leftX + 7f * realW, layout5.lines[li].chars[7].left, 1.5f)
        }
    }

    @Test
    fun trackpadTextLayoutGuardsContainerWideLineBoundsAndFallbackInnerLeftMargin() {
        val realW = 48f
        val leftX = 110f
        // 1. Container-wide visibleLineBounds (e.g. Android EditText returning full width 900px for 3-char line)
        val text = "短行一\n拉拉两"
        val layoutWide = TrackpadTextLayoutBuilder.build(
            fullText = text,
            caretOffset = text.length,
            hasAbsoluteOffsets = true,
            caretWindowX = leftX + 3f * realW,
            caretWindowY = 200f + 72f + 36f,
            lineHeightPx = 72f,
            visibleLineBoundsWindow = listOf(
                LineBoundsF(leftX, 200f, leftX + 800f, 272f),
                LineBoundsF(leftX, 272f, leftX + 800f, 344f),
            ),
            viewportLeft = 60f,
            viewportRight = 960f,
            measureCharWidth = { realW * 1.12f },
        )!!
        // Line 0 ("短行一") must NOT be stretched across 800px!
        val l0 = layoutWide.lines[0]
        assertEquals(3, l0.chars.size)
        assertEquals(leftX + 3f * realW, l0.chars.last().right, 2.0f)

        // 2. Fallback layout (no visibleLineBounds): Line 0 must anchor to caretLineLeft (110f), NOT outer border (60f),
        //    and vertical spacing must use measuredLinePitchPx (80f) instead of tight cursor bar height (60f)!
        val fallback = TrackpadTextLayoutBuilder.build(
            fullText = "我看现在好不好使呢\n拉拉两",
            caretOffset = 13,
            hasAbsoluteOffsets = true,
            caretWindowX = leftX + 3f * realW,
            caretWindowY = 300f,
            lineHeightPx = 60f,
            visibleLineBoundsWindow = emptyList(),
            viewportLeft = 60f,
            viewportRight = 960f,
            measureCharWidth = { realW },
            measuredLinePitchPx = 80f,
        )!!
        assertEquals(2, fallback.lines.size)
        assertEquals("Fallback Line 0 must align to inner text left (110f), not outer border (60f)", leftX, fallback.lines[0].left, 1.0f)
        assertEquals("Fallback Line 0 centerY must step by measuredLinePitchPx (80f)", 220f, fallback.lines[0].centerY, 1.0f)
    }

    @Test
    fun spatialTouchModelUses2x2MahalanobisThumbArcCovarianceAndPerPosturePersistence() {
        val model = SpatialTouchModel()
        // Place left-hand key 'f' (middle row -> zero row vertical shift) and right-hand key 'j' far apart,
        // each with an identical symmetric companion so relative logProb reflects covariance tilt cleanly.
        model.updateKeyGeometry(KeyGeometry("f", 200f, 200f, 100f, 100f))
        model.updateKeyGeometry(KeyGeometry("g", 300f, 200f, 100f, 100f))
        model.updateKeyGeometry(KeyGeometry("j", 800f, 200f, 100f, 100f))
        model.updateKeyGeometry(KeyGeometry("k", 900f, 200f, 100f, 100f))

        // 1. Ergonomic left-thumb `/` arc prior (covXY < 0 in screen Y-down):
        //    Tap at (250, 160) is (+0.5, -0.4) from 'f' (ALONG `/` arc) and (-0.5, -0.4) from 'g' (PERPENDICULAR to `/` arc).
        //    Therefore 'f' MUST outscore 'g' at (250, 160), whereas at (250, 240) 'g' MUST outscore 'f'!
        val upMid = model.classifyTouch(250f, 160f, isSplit = false)
        val downMid = model.classifyTouch(250f, 240f, isSplit = false)
        assertEquals("Left-thumb `/` arc must favor 'f' at up-right midpoint", "f", upMid.first().key)
        assertEquals("Left-thumb `/` arc must favor 'g' at down-left midpoint", "g", downMid.first().key)

        // 2. Ergonomic right-thumb `\` arc prior (covXY > 0 in screen Y-down):
        //    At (850, 160): (+0.5, -0.4) from 'j' (perpendicular) vs (-0.5, -0.4) from 'k' (ALONG `\` arc) -> favors 'k'!
        val rightUpMid = model.classifyTouch(850f, 160f, isSplit = false)
        val rightDownMid = model.classifyTouch(850f, 240f, isSplit = false)
        assertEquals("Right-thumb `\\` arc must favor 'k' at up-left midpoint", "k", rightUpMid.first().key)
        assertEquals("Right-thumb `\\` arc must favor 'j' at down-right midpoint", "j", rightDownMid.first().key)

        // 3. Separate Compact (folded) vs Split (unfolded) online Bayesian variance/covariance learning
        repeat(35) { i ->
            // In compact posture, user taps tightly near center of 'f'
            val d = if (i % 2 == 0) 5f else -5f
            model.recordCalibration(isSplit = false, x = 200f + d, y = 200f + d, intendedKey = "f")
            // In split posture, user taps widely along X on 'f'
            val ds = if (i % 2 == 0) 35f else -35f
            model.recordCalibration(isSplit = true, x = 200f + ds, y = 200f - 5f, intendedKey = "f")
        }
        val compactF = model.getKeyStats(isSplit = false, key = "f")!!
        val splitF = model.getKeyStats(isSplit = true, key = "f")!!
        assertEquals(35, compactF.count)
        assertEquals(35, splitF.count)
        assertTrue(
            "Split posture varX (${splitF.varX}) should exceed tight compact posture varX (${compactF.varX})",
            splitF.varX > compactF.varX
        )

        // 4. Full 6-element JSON round-trip AND backwards-compatible legacy 2-element [dx, dy] migration
        val exportedCompact = model.exportPersonalOffsets(isSplit = false)
        val reloaded = SpatialTouchModel()
        reloaded.loadPersonalOffsets(
            compactJson = exportedCompact,
            splitJson = """{"f": [0.12, -0.08]}"""
        )
        val reloadedCompactF = reloaded.getKeyStats(isSplit = false, key = "f")!!
        assertEquals(35, reloadedCompactF.count)
        assertEquals(compactF.varX, reloadedCompactF.varX, 1e-4f)
        assertEquals(compactF.covXY, reloadedCompactF.covXY, 1e-4f)

        val migratedSplitF = reloaded.getKeyStats(isSplit = true, key = "f")!!
        assertEquals(0.12f, migratedSplitF.dx, 1e-4f)
        assertEquals(-0.08f, migratedSplitF.dy, 1e-4f)
        assertEquals(0, migratedSplitF.count)
    }

    @Test
    fun honeycombGuaranteesCommonCharsOnPage0MovesRareCharsToSecondaryPageAndSupports4WayEdgeGlide() {
        // 1. 55 `yi` homophones anchored near RIGHT screen edge (like Screenshot_20261213-153321):
        val yiChars = listOf(
            "以", "意", "已", "义", "议", "医", "易", "依", "衣", "疑",
            "伊", "益", "异", "艺", "遗", "移", "亦", "亿", "忆", "仪",
            "译", "役", "宜", "翼", "椅", "抑", "疫", "乙",
            // Rare chars beyond top 28 -> go cleanly to Page 1 secondary menu
            "毅", "谊", "姨", "矣", "夷", "逸", "艾", "蚁", "溢", "怡",
            "翌", "胰", "倚", "懿", "臆", "沂", "屹", "佚", "蜴", "驿",
            "彝", "裔", "揖", "绎", "贻", "咦", "诣",
        )
        val candidates = buildList {
            add(ReselectCandidateUi(0, "一", "一", "zh", true, 1f, "zh:yi", "yi", 0.8f))
            yiChars.forEachIndexed { idx, ch ->
                add(ReselectCandidateUi(idx + 1, ch, ch, "zh", false, 0.98f - idx * 0.015f, "zh:yi", "yi", 0.8f))
            }
            add(ReselectCandidateUi(100, "yi", "yi", "en", false, 0.9f, "en", "EN", 0.2f))
        }

        // Page 0: MUST guarantee all 28 common chars (including `移`) stay visible & uncluttered + `更多` tile!
        val page0 = HoneycombLayoutEngine.buildCells(
            centerText = "一",
            candidates = candidates,
            anchorX = 1020f, // Right edge anchor
            anchorY = 980f,
            viewportWidth = 1080f,
            viewportHeight = 1400f,
            baseRadiusPx = 68f,
            page = 0,
        )
        val page0Labels = page0.map { it.label }.toSet()
        assertTrue("Common char '移' MUST appear on Page 0", "移" in page0Labels)
        assertTrue("Page 0 MUST show '更多' overflow tile when rare chars exist", page0.any { it.candidateIndex == HoneycombLayoutEngine.PAGE_NEXT_INDEX })
        assertFalse("Rare char '漪'/'诣' MUST be deferred off Page 0", "诣" in page0Labels)
        assertFalse("Page 0 MUST NOT show '↩常用' back tile", page0.any { it.candidateIndex == HoneycombLayoutEngine.PAGE_PREV_INDEX })

        // Page 1 (Secondary menu): MUST show rare chars (`毅`..`诣`) + `↩常用` return tile!
        val page1 = HoneycombLayoutEngine.buildCells(
            centerText = "一",
            candidates = candidates,
            anchorX = 1020f,
            anchorY = 980f,
            viewportWidth = 1080f,
            viewportHeight = 1400f,
            baseRadiusPx = 68f,
            page = 1,
        )
        val page1Labels = page1.map { it.label }.toSet()
        assertTrue("Rare char '诣' MUST appear on Page 1 secondary menu", "诣" in page1Labels)
        assertTrue("Page 1 MUST include '↩常用' return tile", page1.any { it.candidateIndex == HoneycombLayoutEngine.PAGE_PREV_INDEX })

        // 2. 4-Way Edge Auto-Glide: triggers smoothly near left/right 44dp edge, below Spacebar, and above keyboard!
        val (leftVx, _) = HoneycombJoystickMapper.computeEdgeGlideDelta(
            fingerRootX = 40f,
            fingerRootY = 2000f,
            screenWidthPx = 1080f,
            screenHeightPx = 2400f,
            edgeZonePx = 132f, // 44dp @ 3x
            maxStepPerTickPx = 22f,
            topEdgeY = 1450f,
            bottomEdgeY = 2220f,
        )
        assertTrue("Sliding near left screen edge must glide left (vx=$leftVx)", leftVx < -10f)

        val (rightVx, downVy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
            fingerRootX = 1030f,
            fingerRootY = 2250f, // Below Spacebar bottomEdgeY=2220
            screenWidthPx = 1080f,
            screenHeightPx = 2400f,
            edgeZonePx = 132f,
            maxStepPerTickPx = 22f,
            topEdgeY = 1450f,
            bottomEdgeY = 2220f,
        )
        assertTrue("Sliding near right screen edge must glide right (vx=$rightVx)", rightVx > 10f)
        assertTrue("Sliding below Spacebar must auto-glide down (vy=$downVy)", downVy > 5f)

        val (_, upVy) = HoneycombJoystickMapper.computeEdgeGlideDelta(
            fingerRootX = 540f,
            fingerRootY = 1380f, // Above keyboard topEdgeY=1450
            screenWidthPx = 1080f,
            screenHeightPx = 2400f,
            edgeZonePx = 132f,
            maxStepPerTickPx = 22f,
            topEdgeY = 1450f,
            bottomEdgeY = 2220f,
        )
        assertTrue("Sliding above keyboard top must auto-glide up (vy=$upVy)", upVy < -5f)
    }

    @Test
    fun globalDpLinePartitionKeepsFiveLineParagraphZeroDriftEvenWithSmallPaintError() {
        // Exact 5-line screenshot scenario: 24 + 24 + 24 + 24 + 8 chars = 104 chars,
        // caret at end of Line 5 ("股脑交给 jev|"). Simulate Paint measuring CJK 4% wider than host!
        val l1 = "好的！现在还有个问题是，有的时候按住空格滑动的初" // 24 chars
        val l2 = "始位置是屏幕的最下面而不是输入框里面当前光标所在" // 24 chars
        val l3 = "的地方。除此之外，现在在大戏快乐以后输入法会慢慢" // 24 chars
        val l4 = "的一点一点的把字上屏，而不是直接把全部的字一起一" // 24 chars
        val l5 = "股脑交给 jev" // 8 chars (4 CJK + space + 3 ASCII)
        val fullText = l1 + l2 + l3 + l4 + l5

        val trueCjkW = 42f
        val trueLineW = 24 * trueCjkW // 1008f
        val trueL5W = 4 * trueCjkW + 12f + 10f + 22f + 22f // 234f
        val visibleLines = listOf(
            LineBoundsF(48f, 1300f, 48f + trueLineW, 1362f),
            LineBoundsF(48f, 1362f, 48f + trueLineW, 1424f),
            LineBoundsF(48f, 1424f, 48f + trueLineW, 1486f),
            LineBoundsF(48f, 1486f, 48f + trueLineW, 1548f),
            LineBoundsF(48f, 1548f, 48f + trueL5W, 1610f),
        )

        // Deliberately introduce Paint bias (+5% CJK, +15% ASCII) to verify DP prevents drift onto Line 0!
        val layout = TrackpadTextLayoutBuilder.build(
            fullText = fullText,
            caretOffset = fullText.length,
            hasAbsoluteOffsets = true,
            caretWindowX = 48f + trueL5W,
            caretWindowY = 1579f,
            lineHeightPx = 62f,
            visibleLineBoundsWindow = visibleLines,
            viewportLeft = 48f,
            viewportRight = 48f + trueLineW,
            measureCharWidth = { s ->
                val ch = s[0]
                when {
                    ch == ' ' -> 13f
                    ch == 'j' -> 12f
                    ch.code <= 0x7F -> 25f
                    else -> trueCjkW * 1.05f
                }
            },
        )
        assertNotNull(layout)
        layout!!
        assertEquals(5, layout.lines.size)
        // Line 0 MUST contain EXACTLY 24 chars (NOT 26 crammed chars!)
        assertEquals("Line 0 startOffset must be 0", 0, layout.lines[0].startOffset)
        assertEquals("Line 0 endOffset must be 24 (zero cumulative drift!)", 24, layout.lines[0].endOffset)
        assertEquals("Line 4 startOffset must be 96 ('股')", 96, layout.lines[4].startOffset)

        // Character index 4 ('在') on Line 0 MUST align within < 2px of true position (48 + 4 * 42 = 216f)!
        val zaiBox = layout.lines[0].chars[4]
        assertEquals('在', zaiBox.char)
        assertEquals(48f + 4 * trueCjkW, zaiBox.left, 2.5f)
        assertEquals(48f + 5 * trueCjkW, zaiBox.right, 2.5f)
    }

    @Test
    fun stripTrailingComposingKeepsChunkAlignedPrefixForKvCacheHits() {
        val sb = StringBuilder()
        for (i in 0 until 360) {
            sb.append((0x4E00 + (i % 200)).toChar())
        }
        val text = sb.toString()
        val c245 = stripTrailingComposingFromLeftContext(text.substring(0, 245) + "测试", "测试", maxChars = 240, strideChars = 120)
        val c290 = stripTrailingComposingFromLeftContext(text.substring(0, 290) + "测试", "测试", maxChars = 240, strideChars = 120)
        val c355 = stripTrailingComposingFromLeftContext(text.substring(0, 355) + "测试", "测试", maxChars = 240, strideChars = 120)
        assertTrue(c245.length <= 240)
        assertTrue(c355.length <= 240)
        assertTrue("KV prefix must remain identical from 245 -> 290", c290.startsWith(c245))
        assertTrue("KV prefix must remain identical from 290 -> 355", c355.startsWith(c290))
    }

    @Test
    fun hostTextMetricsRecorderIsolatesCjkPunctAsciiAndRejectsComposingRewrites() {
        val rec = HostTextMetricsRecorder()
        val lineH = 62f

        // 1. CharacterBounds: CJK = 42px, compressed fullwidth punct '，' = 34px, narrow ASCII 'j' = 14px (Paint = 10px -> +40% letterSpacing!)
        rec.recordCharacterBounds('你', actualWidthPx = 42f, paintWidthPx = 50f, lineHeightPx = lineH)
        rec.recordCharacterBounds('好', actualWidthPx = 42f, paintWidthPx = 50f, lineHeightPx = lineH)
        rec.recordCharacterBounds('，', actualWidthPx = 34f, paintWidthPx = 50f, lineHeightPx = lineH)
        rec.recordCharacterBounds(' ', actualWidthPx = 12f, paintWidthPx = 14f, lineHeightPx = lineH)
        rec.recordCharacterBounds('j', actualWidthPx = 14f, paintWidthPx = 10f, lineHeightPx = lineH)
        rec.recordCharacterBounds('e', actualWidthPx = 26f, paintWidthPx = 20f, lineHeightPx = lineH)
        rec.recordCharacterBounds('v', actualWidthPx = 24f, paintWidthPx = 19f, lineHeightPx = lineH)

        // Hanzi MUST remain exact 42px (completely immune to 'j'/'e'/'v' +40% letterSpacing and '，' 34px compression!)
        assertEquals(42f, rec.measureChar('测', fallbackPaintWidth = 50f), 0.1f)
        assertEquals(34f, rec.measureChar('，', fallbackPaintWidth = 50f), 0.1f)
        assertEquals(12f, rec.measureChar(' ', fallbackPaintWidth = 14f), 0.1f)
        assertEquals(14f, rec.measureChar('j', fallbackPaintWidth = 10f), 0.1f)
        // Unseen ASCII char 'a' uses ASCII-only scale (~1.32x), NOT CJK scale!
        val measuredA = rec.measureChar('a', fallbackPaintWidth = 20f)
        assertTrue("Unseen ASCII 'a' should scale via asciiScaleRatio (~26px), got $measuredA", measuredA in 24f..29f)

        // 2. Live caret samples: composing rewrite ('w' -> '我们') MUST be rejected by prefix-continuity guard!
        val rec2 = HostTextMetricsRecorder()
        rec2.recordCaretSample(screenX = 96f, screenY = 200f, lineHeightPx = lineH, selStart = 0, textBeforeCaret = "", paintMeasure = { 50f })
        assertEquals(96f, rec2.observedTextLeftScreen!!, 0.1f)

        // Ghost 'w' appears at offset 1 (width 28px -> X = 124f)
        rec2.recordCaretSample(screenX = 124f, screenY = 200f, lineHeightPx = lineH, selStart = 1, textBeforeCaret = "w", paintMeasure = { 28f })
        // Xiaohe rewrites ghost 'w' into "我们" (selStart 1 -> 2, dx = 180 - 124 = 56px, prefix "我" != "w"!)
        rec2.recordCaretSample(screenX = 180f, screenY = 200f, lineHeightPx = lineH, selStart = 2, textBeforeCaret = "我们", paintMeasure = { 50f })
        assertEquals("Composing rewrite MUST NOT corrupt cjkCharWidthPx", 0f, rec2.cjkCharWidthPx, 0.01f)

        // Genuine continuous 2-char Hanzi commit ("我们" -> "我们测试", dx = 84px -> exact 42px/char!)
        rec2.recordCaretSample(screenX = 264f, screenY = 200f, lineHeightPx = lineH, selStart = 4, textBeforeCaret = "我们测试", paintMeasure = { 50f })
        assertEquals("Genuine 2-char Hanzi commit must learn exact 42px", 42f, rec2.cjkCharWidthPx, 0.2f)
    }

    @Test
    fun hostTextMetricsRecorderLearnsWordWrapAndInvalidatesStaleBreaksOnEdit() {
        val rec = HostTextMetricsRecorder()
        val leftX = 80f
        val lineH = 60f
        val pitch = 74f

        // Seed exact widths: CJK = 42f, space = 12f, ASCII chars = 22f
        rec.recordCharacterBounds('测', 42f, 48f, lineH)
        rec.recordCharacterBounds(' ', 12f, 14f, lineH)
        for (ch in listOf('h', 'e', 'l', 'o')) {
            rec.recordCharacterBounds(ch, 22f, 24f, lineH)
        }

        // Start at offset 0 -> learns exact leftX = 80f
        rec.recordCaretSample(leftX, 200f, lineH, 0, "", paintMeasure = { 48f })
        // Type up to "现在我们来测试 hell" (offset 12, X = 80 + 7*42 + 12 + 4*22 = 474f)
        val beforeWrap = "现在我们来测试 hell"
        rec.recordCaretSample(474f, 200f, lineH, beforeWrap.length, beforeWrap, paintMeasure = { 48f })
        // Typing 'o' wraps the ENTIRE word "hello" (5 * 22 = 110px) onto Line 1 -> newX = 80 + 110 = 190f, newY = 274f!
        val afterWrap = "现在我们来测试 hello"
        rec.recordCaretSample(190f, 200f + pitch, lineH, afterWrap.length, afterWrap, paintMeasure = { 48f })

        assertEquals("Line pitch must be learned from soft wrap", pitch, rec.observedLinePitchPx, 0.5f)
        assertTrue("Right margin must be learned near 474f", rec.observedTextRightScreen!! in 470f..480f)

        // Exact break offset MUST be 8 (start of "hello"), NOT 12 (before 'o')!
        val verified = rec.getVerifiedWrapBreaks(afterWrap + "世界")
        assertEquals(setOf(8), verified)

        // Editing earlier text shifts "hello" from offset 8 -> 10 -> fingerprint at offset 8 MUST auto-invalidate!
        val edited = "新增" + afterWrap + "世界"
        assertTrue("Edited text must invalidate stale wrap offset 8", rec.getVerifiedWrapBreaks(edited).isEmpty())
    }

    @Test
    fun planAHostMetricsGivesSubPixelFiveLineAlignmentInBothFallbackAndContainerWideVisibleLineModes() {
        // Simulate typing a 5-line mixed Chinese + compressed-punctuation + English paragraph!
        // Paint is deliberately WRONG by +22% on CJK and -15% on ASCII, AND outer editor border is 48px padded!
        val lines = listOf(
            "好的！现在还有个问题是，有时候按住", // 17 chars (2 compressed punct)
            "空格滑动的初始位置是屏幕下面 hello", // 20 chars (14 CJK + space + "hello")
            "而不是输入框里面当前光标所在的地方。", // 18 chars (17 CJK + '。')
            "除此之外，现在快速输入以后会直接交给", // 18 chars (17 CJK + '，')
            "模型处理 jev", // 8 chars (4 CJK + space + "jev")
        )
        val fullText = lines.joinToString("")
        val leftScreenX = 112f // Real inner text left (editor outer border is 64f, 48px left!)
        val topScreenY = 300f
        val lineH = 58f
        val pitch = 72f

        fun trueWidth(ch: Char): Float = when {
            HostTextMetricsRecorder.isCjkHanzi(ch) -> 44f
            HostTextMetricsRecorder.isFullwidthPunct(ch) -> 36f // Font compresses fullwidth punct!
            ch == ' ' -> 13f
            ch == 'j' || ch == 'l' -> 12f
            ch.code in 0x21..0x7E -> 23f
            else -> 44f
        }
        fun wrongPaint(s: String): Float {
            val ch = s[0]
            return if (ch.code <= 0x7F) trueWidth(ch) * 0.85f else 54f // +22.7% error on CJK, +50% on punct!
        }

        // Compute true ground-truth X/Y for every character and simulate real-time typing into HostTextMetricsRecorder!
        val recorder = HostTextMetricsRecorder()
        val trueCharLefts = FloatArray(fullText.length)
        val trueCharRights = FloatArray(fullText.length)
        val trueLineStarts = IntArray(lines.size)
        val trueLineEnds = IntArray(lines.size)
        val trueLineRights = FloatArray(lines.size)

        recorder.recordCaretSample(leftScreenX, topScreenY + lineH * 0.5f, lineH, 0, "", ::wrongPaint)
        var offset = 0
        for (li in lines.indices) {
            trueLineStarts[li] = offset
            var x = leftScreenX
            val cy = topScreenY + li * pitch + lineH * 0.5f
            for (ch in lines[li]) {
                val w = trueWidth(ch)
                trueCharLefts[offset] = x
                trueCharRights[offset] = x + w
                x += w
                offset++
                val beforeTail = fullText.substring((offset - 24).coerceAtLeast(0), offset)
                recorder.recordCaretSample(x, cy, lineH, offset, beforeTail, ::wrongPaint)
            }
            trueLineEnds[li] = offset
            trueLineRights[li] = x
        }
        val finalCaretX = trueLineRights.last()
        val finalCaretY = topScreenY + (lines.size - 1) * pitch + lineH * 0.5f

        // --- Mode 1: Fallback layout (EMPTY visibleLineBounds, e.g. Chrome/WebView/WeChat/API < 34) ---
        val fallbackLayout = TrackpadTextLayoutBuilder.build(
            fullText = fullText,
            caretOffset = fullText.length,
            hasAbsoluteOffsets = true,
            caretWindowX = finalCaretX,
            caretWindowY = finalCaretY,
            lineHeightPx = lineH,
            visibleLineBoundsWindow = emptyList(),
            viewportLeft = 64f, // Outer border 48px left of real inner text!
            viewportRight = 1020f,
            measureCharWidth = ::wrongPaint,
            hostMetrics = recorder,
            winX = 0f,
        )!!
        assertEquals("Fallback mode must reconstruct all 5 lines", 5, fallbackLayout.lines.size)
        for (li in lines.indices) {
            val tl = fallbackLayout.lines[li]
            assertEquals("Fallback line $li startOffset", trueLineStarts[li], tl.startOffset)
            assertEquals("Fallback line $li endOffset", trueLineEnds[li], tl.endOffset)
            for (box in tl.chars) {
                assertEquals(
                    "Fallback line $li char '${box.char}' (off=${box.offset}) left drift < 1.5px",
                    trueCharLefts[box.offset],
                    box.left,
                    1.5f,
                )
                assertEquals(
                    "Fallback line $li char '${box.char}' (off=${box.offset}) right drift < 1.5px",
                    trueCharRights[box.offset],
                    box.right,
                    1.5f,
                )
            }
        }

        // --- Mode 2: Container-wide visibleLineBounds (EditText reporting full 820px width for every line!) ---
        val containerRight = leftScreenX + 820f
        val containerWideVisible = lines.indices.map { li ->
            val top = topScreenY + li * pitch
            LineBoundsF(leftScreenX, top, containerRight, top + lineH)
        }
        val visibleLayout = TrackpadTextLayoutBuilder.build(
            fullText = fullText,
            caretOffset = fullText.length,
            hasAbsoluteOffsets = true,
            caretWindowX = finalCaretX,
            caretWindowY = finalCaretY,
            lineHeightPx = lineH,
            visibleLineBoundsWindow = containerWideVisible,
            viewportLeft = 64f,
            viewportRight = 1020f,
            measureCharWidth = ::wrongPaint,
            hostMetrics = recorder,
            winX = 0f,
        )!!
        assertEquals("Container-wide visibleLineBounds mode must reconstruct all 5 lines", 5, visibleLayout.lines.size)
        for (li in lines.indices) {
            val tl = visibleLayout.lines[li]
            assertEquals("Visible mode line $li startOffset", trueLineStarts[li], tl.startOffset)
            assertEquals("Visible mode line $li endOffset", trueLineEnds[li], tl.endOffset)
            for (box in tl.chars) {
                assertEquals(
                    "Visible mode line $li char '${box.char}' (off=${box.offset}) MUST NOT stretch across container rag!",
                    trueCharLefts[box.offset],
                    box.left,
                    1.5f,
                )
                assertEquals(
                    "Visible mode line $li char '${box.char}' (off=${box.offset}) right drift < 1.5px",
                    trueCharRights[box.offset],
                    box.right,
                    1.5f,
                )
            }
        }
    }

    @Test
    fun kvPrefixWindowTrackerMaintains100PercentPrefixStabilityBeyondFetchCap() {
        // Simulate a 2,500-char document where InputConnection.getTextBeforeCursor(720) ALWAYS returns
        // a fixed 720-char sliding tail (where pure length-based modulo snapping previously got 0% KV hits!).
        val doc = StringBuilder(2600)
        for (i in 0 until 2600) {
            doc.append((0x4E00 + ((i * 37 + 13) % 3000)).toChar())
        }
        val fullDoc = doc.toString()
        val tracker = KvPrefixWindowTracker()

        fun fetch(pos: Int, composing: String = ""): String {
            val rawStart = (pos - 720).coerceAtLeast(0)
            val raw = fullDoc.substring(rawStart, pos) + composing
            return tracker.stabilize(raw, composing, maxChars = 240, strideChars = 120)
        }

        // First call at pos = 2000 -> initializes window of length 120..240
        val w2000 = fetch(2000, composing = "测试")
        assertTrue(w2000.length in 120..240)
        val initialLen = w2000.length

        // Type forward until window reaches exactly 240 chars -> EVERY SINGLE CALL MUST share the exact same prefix!
        val stepsUntilJump = 240 - initialLen
        var prev = w2000
        for (step in 1..stepsUntilJump) {
            val next = fetch(2000 + step, composing = "中")
            assertTrue(
                "Step $step past 2000 chars MUST preserve exact KV prefix start (prevLen=${prev.length}, nextLen=${next.length})",
                next.startsWith(prev),
            )
            assertEquals(prev.length + 1, next.length)
            prev = next
        }
        assertEquals(240, prev.length)

        // One more char -> advances cleanly by stride=120 to length 121 (exact suffix of previous window + 1 char!)
        val jumped = fetch(2000 + stepsUntilJump + 1, composing = "")
        assertEquals(121, jumped.length)
        assertTrue(
            "Stride jump must advance cleanly by 120 chars from prior anchor",
            jumped.startsWith(prev.substring(120)),
        )

        // Next 119 chars after jump MUST again stay 100% prefix-locked!
        val afterJump50 = fetch(2000 + stepsUntilJump + 51, composing = "")
        assertTrue("Next 50 chars after stride jump must stay 100% prefix-locked", afterJump50.startsWith(jumped))
        assertEquals(171, afterJump50.length)

        // Cursor jump back to pos = 500 (anchor no longer present) -> cleanly re-anchors!
        val jumpedBack = fetch(500)
        assertTrue(jumpedBack.length in 120..240)
        assertTrue(fullDoc.substring(0, 500).endsWith(jumpedBack))
    }

    @Test
    fun liveCaretServoEliminatesMixedEnglishHorizontalShiftFromScreenshot() {
        // Exact reproduction of Screenshot_20261213-194345.png:
        // Line 0: "好的现在看起来好像没有问题了。" (15 CJK chars, offsets 0..14, '\n' at 15)
        // Line 1: "jev 输出的结果好像也都没问题。" (4 ASCII + 13 CJK, offsets 16..32, caret at 33)
        // Host real left margin = 36px, CJK = 40px, "jev " = 55px (total Line 1 = 55 + 13*40 = 575px).
        // Paint overestimates "jev " as 73px (+18px error) -> without live servo, Line 0 is shifted 18px left!
        val fullText = "好的现在看起来好像没有问题了。\njev 输出的结果好像也都没问题。"
        val trueLeft = 36f
        val trueCjkW = 40f
        val trueLine0Y = 200f
        val trueLine1Y = 256f
        val lineH = 44f
        val caretAtEndX = trueLeft + 55f + 13f * trueCjkW // 611f

        val layout = TrackpadTextLayoutBuilder.build(
            fullText = fullText,
            caretOffset = fullText.length,
            hasAbsoluteOffsets = true,
            caretWindowX = caretAtEndX,
            caretWindowY = trueLine1Y,
            lineHeightPx = lineH,
            visibleLineBoundsWindow = emptyList(),
            viewportLeft = 16f,
            viewportRight = 1040f,
            measureCharWidth = { s ->
                when (s) {
                    "j" -> 20f
                    "e" -> 22f
                    "v" -> 21f
                    " " -> 10f
                    else -> 40f
                }
            },
            measuredLinePitchPx = 56f,
        )
        assertNotNull(layout)
        layout!!

        val line0Before = layout.lines[0]
        val xiangBefore = line0Before.chars.first { it.offset == 8 }
        assertEquals('像', xiangBefore.char)
        val trueXiangLeft = trueLeft + 8f * trueCjkW // 356f
        // Confirm the screenshot bug is reproduced (~18px shift left before servo probe!)
        assertTrue(
            "Expected ~18px initial shift before servo probe, got ${xiangBefore.left - trueXiangLeft}",
            kotlin.math.abs((xiangBefore.left - trueXiangLeft) + 18f) < 1.5f,
        )

        val servo = TrackpadLiveServoController(probeIntervalMs = 55L, inFlightTimeoutMs = 115L)
        // Seed initial caret anchor at Line 1 end
        servo.recordHostAnchor(fullText.length, caretAtEndX, trueLine1Y)
        assertFalse("Already-anchored offset must never be re-probed", servo.shouldProbe(fullText.length, 100L))

        // Drag onto Line 0, offset 8 ('像') -> probe approved
        assertTrue(servo.shouldProbe(8, 100L))
        servo.markProbeSent(8, 100L)
        // Throttled while in-flight & within 55ms
        assertFalse(servo.shouldProbe(9, 120L))

        // Host responds with exact CursorAnchorInfo for offset 8 (trueXiangLeft = 356f, trueLine0Y = 200f)
        servo.recordHostAnchor(8, trueXiangLeft, trueLine0Y)
        assertFalse("Probed offset 8 must never be re-probed (zero oscillation)", servo.shouldProbe(8, 500L))

        val calibrated1 = servo.applyAnchorsToLayout(layout)
        val xiangAfter1 = calibrated1.lines[0].chars.first { it.offset == 8 }
        assertEquals("Single live probe must snap '像' to 0.0px error", trueXiangLeft, xiangAfter1.left, 0.01f)
        assertEquals("Single live probe must snap Line 0 centerY to 0.0px error", trueLine0Y, calibrated1.lines[0].centerY, 0.01f)

        // Second probe on offset 12 ('题') with slightly wider actual host CJK width (42px instead of 40px)
        assertTrue(servo.shouldProbe(12, 200L))
        servo.markProbeSent(12, 200L)
        val trueTiLeft = trueXiangLeft + 4f * 42f // 524f
        servo.recordHostAnchor(12, trueTiLeft, trueLine0Y)

        val calibrated2 = servo.applyAnchorsToLayout(layout)
        val xiangAfter2 = calibrated2.lines[0].chars.first { it.offset == 8 }
        val tiAfter2 = calibrated2.lines[0].chars.first { it.offset == 12 }
        val youAfter2 = calibrated2.lines[0].chars.first { it.offset == 10 } // 2 chars after 8 -> 356 + 84 = 440f
        assertEquals('有', youAfter2.char)
        assertEquals(trueXiangLeft, xiangAfter2.left, 0.01f)
        assertEquals(trueTiLeft, tiAfter2.left, 0.01f)
        assertEquals(trueXiangLeft + 2f * 42f, youAfter2.left, 0.05f)

        // Adjacent probe on offset 13 returns exact single-char advance (42f) for HostTextMetricsRecorder
        val adj = servo.recordHostAnchor(13, trueTiLeft + 42f, trueLine0Y)
        assertNotNull(adj)
        assertEquals(12, adj!!.first)
        assertEquals(42f, adj.second, 0.01f)
    }

    @Test
    fun cursorMoveGuardPreventsFocusEscapeAtEndOfInputBox() {
        // 1. Invisible WebView/contenteditable sentinels must NOT be treated as remaining text
        assertFalse(CursorMoveGuard.hasVisibleRemainingText(""))
        assertFalse(CursorMoveGuard.hasVisibleRemainingText("\u200B"))
        assertFalse(CursorMoveGuard.hasVisibleRemainingText("\uFEFF\u200B\r"))
        assertTrue(CursorMoveGuard.hasVisibleRemainingText("吗"))
        assertTrue(CursorMoveGuard.hasVisibleRemainingText("\n"))

        // 2. Wide-screen last line (e.g. Pixel Fold with 25 chars remaining, NO '\n', NO visibleLineBounds):
        //    must NEVER send DPAD_DOWN (which escapes focus onto Send/Mic button and hides keyboard!)
        assertFalse(
            "Must block DPAD_DOWN when no newline or visible line below exists",
            CursorMoveGuard.canSafelyStepVerticalDpad(
                movingUp = false,
                textBefore = "",
                textAfter = "这里还有二十多个字符但其实还在最后一行末尾",
                curY = 250f,
                visibleLineBounds = emptyList(),
            ),
        )
        // With an actual hard newline below -> safe!
        assertTrue(
            CursorMoveGuard.canSafelyStepVerticalDpad(
                movingUp = false,
                textBefore = "",
                textAfter = "第一行\n第二行",
                curY = 200f,
                visibleLineBounds = emptyList(),
            ),
        )
        // With visibleLineBounds proving a line exists below curY -> safe!
        val twoLines = listOf(
            LineBoundsF(36f, 180f, 800f, 224f),
            LineBoundsF(36f, 236f, 600f, 280f),
        )
        assertTrue(
            CursorMoveGuard.canSafelyStepVerticalDpad(
                movingUp = false,
                textBefore = "",
                textAfter = "第二行",
                curY = 202f,
                visibleLineBounds = twoLines,
            ),
        )
        // Already on the last visible line -> block DPAD_DOWN!
        assertFalse(
            CursorMoveGuard.canSafelyStepVerticalDpad(
                movingUp = false,
                textBefore = "",
                textAfter = "第二行末尾",
                curY = 258f,
                visibleLineBounds = twoLines,
            ),
        )

        // 3. Trailing '\n' (common in contenteditable/WebView) or bottom visible line must NEVER allow DPAD_DOWN!
        assertFalse(
            "Trailing newline alone must NOT authorize DPAD_DOWN",
            CursorMoveGuard.canSafelyStepVerticalDpad(
                movingUp = false,
                textBefore = "",
                textAfter = "。\n",
                curY = 258f,
                visibleLineBounds = emptyList(),
            ),
        )
        assertFalse(
            "Already on last visible line must block DPAD_DOWN even if textAfter contains newline",
            CursorMoveGuard.canSafelyStepVerticalDpad(
                movingUp = false,
                textBefore = "",
                textAfter = "第二行\n",
                curY = 258f,
                visibleLineBounds = twoLines,
            ),
        )

        // 4. resolveLiveWindowBaseOffset recovers exact absolute offset even when SurroundingText.offset == -1
        assertEquals(
            120,
            CursorMoveGuard.resolveLiveWindowBaseOffset(
                reportedOffset = 120,
                caretInWindow = 40,
                lastAnchorSelStart = -1,
                requestedBeforeLen = 4000,
            ),
        )
        assertEquals(
            100,
            CursorMoveGuard.resolveLiveWindowBaseOffset(
                reportedOffset = -1,
                caretInWindow = 40,
                lastAnchorSelStart = 140,
                requestedBeforeLen = 4000,
            ),
        )
        assertEquals(
            0,
            CursorMoveGuard.resolveLiveWindowBaseOffset(
                reportedOffset = -1,
                caretInWindow = 85,
                lastAnchorSelStart = -1,
                requestedBeforeLen = 4000,
            ),
        )
        assertNull(
            CursorMoveGuard.resolveLiveWindowBaseOffset(
                reportedOffset = -1,
                caretInWindow = 900,
                lastAnchorSelStart = -1,
                requestedBeforeLen = 1000,
            ),
        )

        // 5. End-of-sentence DPAD_RIGHT fallback must abort immediately on empty, invisible, or non-shrinking after
        assertTrue(CursorMoveGuard.shouldAbortDpadEndAdvance(prevAfterLen = 5, curAfter = ""))
        assertTrue(CursorMoveGuard.shouldAbortDpadEndAdvance(prevAfterLen = 5, curAfter = "\u200B"))
        assertTrue(CursorMoveGuard.shouldAbortDpadEndAdvance(prevAfterLen = 3, curAfter = "abc"))
        assertFalse(CursorMoveGuard.shouldAbortDpadEndAdvance(prevAfterLen = 4, curAfter = "abc"))
    }

    @Test
    fun trackpadLayoutPreservesWholeEnglishWordsAtLineStartWithoutUnderCountingLines() {
        // Repro: mixed CJK + "some English" where "English" wraps whole onto Line 1, creating 3 real lines
        // instead of 2. Without whole-word wrapping in walkForwardToWidth, "English" was split mid-word
        // ("Eng" / "lish"), collapsing the 3rd line so hovering the real last line prematurely triggered
        // ptrY > lastLine.bottom + 0.45*lineH -> isAtSentenceEnd!
        val text = "好的现在看起来好像没有问题了some English输出的结果好像也都没问题最后一行"
        val cjkW = 20f
        val asciiW = 10f
        // Line width = 340f:
        // Line 0: 14 CJK (280) + "some" (40) + ' ' (10) = 330f ("English" = 70f wraps WHOLE onto Line 1!)
        // Line 1: "English" (70) + "输出的结果好像也都没问题" (12*20 = 240) = 310f (next char = 330 -> fits "最" = 330, wraps "后一行" onto Line 2!)
        val layout = TrackpadTextLayoutBuilder.build(
            fullText = text,
            caretOffset = 0,
            hasAbsoluteOffsets = true,
            caretWindowX = 40f,
            caretWindowY = 120f,
            lineHeightPx = 44f,
            visibleLineBoundsWindow = emptyList(),
            viewportLeft = 40f,
            viewportRight = 380f, // 340f line width
            measureCharWidth = { s ->
                val ch = s[0]
                if (ch.code <= 0x7F) asciiW else cjkW
            },
        )!!

        assertTrue("Mixed CJK + English paragraph must preserve >= 3 lines, got ${layout.lines.size}", layout.lines.size >= 3)
        val line1Text = text.substring(layout.lines[1].startOffset, layout.lines[1].endOffset)
        assertTrue(
            "Whole word 'English' must start Line 1 cleanly without splitting mid-word, got '$line1Text'",
            line1Text.startsWith("English"),
        )
        // Hovering on the last line must target characters ON that line (not treat it as below-last-line!)
        val lastLine = layout.lines.last()
        val hoverOnLastLine = TrackpadHoverResolver.resolve(
            ptrX = lastLine.chars.first().centerX,
            ptrY = lastLine.centerY,
            layout = layout,
            density = 1f,
        )
        assertEquals(TrackpadHoverMode.ON_CHAR, hoverOnLastLine.mode)
        assertFalse(hoverOnLastLine.isAtSentenceEnd)
    }

    @Test
    fun trackpadLiveServoRejectsStaleDuplicatePacketAndPreventsFrozenLineCollapse() {
        val servo = TrackpadLiveServoController(probeIntervalMs = 50L, inFlightTimeoutMs = 115L)
        // Initial anchor at offset 3 -> x = 200
        assertNull(servo.recordHostAnchor(offset = 3, windowX = 200f, windowY = 300f))
        // Send probe for offset 4
        assertTrue(servo.shouldProbe(targetOffset = 4, nowMs = 1000L))
        servo.markProbeSent(targetOffset = 4, nowMs = 1000L)

        // Chrome Packet 1 (2ms later): sel=4 with STALE offset-3 coords (200, 300) -> MUST be ignored!
        assertNull(servo.recordHostAnchor(offset = 4, windowX = 200f, windowY = 300f))
        assertFalse("Stale duplicate packet must NOT record offset 4", servo.hasAnchor(4))
        // inFlight must remain true until real coords arrive
        assertFalse(servo.shouldProbe(targetOffset = 5, nowMs = 1060L))

        // Chrome Packet 2 (4ms later): sel=4 with REAL coords (244, 300) -> learns exact 44px advance!
        val adj = servo.recordHostAnchor(offset = 4, windowX = 244f, windowY = 300f)
        assertEquals(Pair(3, 44f), adj)
        assertTrue(servo.hasAnchor(4))
        assertTrue("Real packet clears inFlight so next probe is allowed", servo.shouldProbe(targetOffset = 5, nowMs = 1060L))

        // Verify applyAnchorsToLayout never collapses characters if a line has anchors
        val text = "我们测试光标位置"
        val baseLayout = TrackpadTextLayoutBuilder.build(
            fullText = text,
            caretOffset = 3,
            hasAbsoluteOffsets = true,
            caretWindowX = 200f,
            caretWindowY = 300f,
            lineHeightPx = 48f,
            visibleLineBoundsWindow = emptyList(),
            viewportLeft = 60f,
            viewportRight = 800f,
            measureCharWidth = { 40f },
        )!!
        val anchored = servo.applyAnchorsToLayout(baseLayout)
        val c3 = anchored.lines[0].chars[3]
        assertEquals(200f, c3.left, 0.5f)
        assertEquals(244f, c3.right, 0.5f)
    }

    @Test
    fun hostTextMetricsRecorderSurvivesChromeAsyncDoublePackets() {
        val metrics = HostTextMetricsRecorder()
        val paint: (String) -> Float = { 30f }
        // Start at offset 0 -> x = 100
        metrics.recordCaretSample(100f, 200f, 44f, 0, "", paint)
        // Type '你' (real width 46px):
        // Packet 1 (Chrome stale-coords): sel=1, x=100 -> must NOT poison lastObservedSelStart!
        metrics.recordCaretSample(100f, 200f, 44f, 1, "你", paint)
        // Packet 2 (real coords 2ms later): sel=1, x=146 -> learns 46px CJK width!
        metrics.recordCaretSample(146f, 200f, 44f, 1, "你", paint)
        assertEquals(46f, metrics.cjkCharWidthPx, 1.0f)

        // Type '好' (real width 48px):
        // Packet 1 (Chrome early-coords): sel=1, x=194 -> must NOT overwrite lastSampleX=146!
        metrics.recordCaretSample(194f, 200f, 44f, 1, "你", paint)
        // Packet 2 (matching sel=2 4ms later): sel=2, x=194 -> still sees dx = 194 - 146 = 48px (EMA 46 -> 47)!
        metrics.recordCaretSample(194f, 200f, 44f, 2, "你好", paint)
        assertEquals(47f, metrics.cjkCharWidthPx, 1.0f)
    }

    @Test
    fun relativeTrackpadStepResolverStepsVerticallyAcrossNewlinesAndSoftWrapSafely() {
        // 1. Hard newline paragraphs preserve visual column units
        val multiPara = "第一行测试\n第二行测试内容\n第三"
        // Caret at '测' in line 1 (offset 6 + 3 = 9 -> 3 CJK chars = 6 visual units)
        val upToLine0 = RelativeTrackpadStepResolver.resolveVerticalOffset(multiPara, caretOffset = 9, dyLines = -1)
        assertEquals("Up from Line 1 col 3 lands at Line 0 col 3", 3, upToLine0)
        val downToLine2 = RelativeTrackpadStepResolver.resolveVerticalOffset(multiPara, caretOffset = 9, dyLines = 1)
        assertEquals("Down from Line 1 col 3 clamps to end of shorter Line 2", multiPara.length, downToLine2)

        // 2. Soft-wrapped paragraph without '\n' steps by visual width stride and clamps strictly
        val soft = "你pull一下origin然后可以熟悉一下这个项目然后现在光标位置还是有问题但是在里面不对劲"
        val upSoft = RelativeTrackpadStepResolver.resolveVerticalOffset(
            fullText = soft,
            caretOffset = soft.length,
            dyLines = -1,
            softWrapVisualUnitsPerLine = 32,
        )
        assertTrue("Up in soft-wrapped text must move cleanly backward within bounds", upSoft in 1 until soft.length)
        val clampedStart = RelativeTrackpadStepResolver.resolveVerticalOffset(soft, caretOffset = 2, dyLines = -3)
        assertEquals(0, clampedStart)
        val clampedEnd = RelativeTrackpadStepResolver.resolveVerticalOffset(soft, caretOffset = soft.length - 2, dyLines = 3)
        assertEquals(soft.length, clampedEnd)
    }

    @Test
    fun honeycombExcludesEnHexCellsWhenWholeSpanPillShownAndJoystickReachesPills() {
        val candidates = listOf(
            ReselectCandidateUi(index = 0, text = "行", kind = "zh", isCurrent = true, priority = 1f, groupId = "zh:xk", groupLabel = "xk"),
            ReselectCandidateUi(index = 1, text = "星", kind = "zh", isCurrent = false, priority = 0.9f, groupId = "zh:xk", groupLabel = "xk"),
            ReselectCandidateUi(index = 2, text = "形", kind = "zh", isCurrent = false, priority = 0.85f, groupId = "zh:xk", groupLabel = "xk"),
            ReselectCandidateUi(index = 3, text = "性", kind = "zh", isCurrent = false, priority = 0.8f, groupId = "zh:xk", groupLabel = "xk"),
            ReselectCandidateUi(index = 4, text = "qildhcxlhdxk", kind = "raw", isCurrent = false, priority = 0.95f, groupId = "en", groupLabel = "EN"),
            ReselectCandidateUi(index = 5, text = "Qildhcxlhdxk", kind = "en", isCurrent = false, priority = 0.9f, groupId = "en", groupLabel = "EN"),
        )

        val cells = HoneycombLayoutEngine.buildCells(
            centerText = "行",
            candidates = candidates,
            anchorX = 540f,
            anchorY = 400f,
            viewportWidth = 1080f,
            viewportHeight = 1400f,
            baseRadiusPx = 68f,
            excludeCandidateIndices = setOf(4, 5),
            excludeEnglishHexCells = true,
        )

        val labels = cells.map { it.label }
        assertTrue(labels.containsAll(listOf("行", "星", "形", "性")))
        assertFalse("Whole-span EN cell must not duplicate in hex tiles", labels.contains("qildhcxlhdxk"))
        assertFalse("Alt-case EN cell must not duplicate in hex tiles", labels.contains("Qildhcxlhdxk"))

        // Flanking pills placed below the Honeycomb must be reachable by joystick bounds & hitTestCandidate
        val maxCellY = cells.maxOf { it.centerY + it.radius }
        val pillPrimary = HoneycombPillTarget(
            candidateIndex = 4,
            left = 260f,
            top = maxCellY + 24f,
            right = 560f,
            bottom = maxCellY + 110f,
        )
        val pillAlt = HoneycombPillTarget(
            candidateIndex = 5,
            left = 576f,
            top = maxCellY + 24f,
            right = 800f,
            bottom = maxCellY + 110f,
        )
        val pills = listOf(pillPrimary, pillAlt)
        val bounds = HoneycombJoystickMapper.buildBounds(
            cells = cells,
            downRootX = 540f,
            downRootY = 2000f,
            screenWidthPx = 1080f,
            screenHeightPx = 2400f,
            density = 2.625f,
            pillTargets = pills,
        )
        assertNotNull(bounds)
        assertTrue("Joystick maxY must reach down into the EN pills", bounds!!.maxY >= pillPrimary.bottom - 1f)
        assertEquals(4, HoneycombLayoutEngine.hitTestCandidate(pillPrimary.centerX, pillPrimary.centerY, cells, pills))
        assertEquals(5, HoneycombLayoutEngine.hitTestCandidate(pillAlt.centerX, pillAlt.centerY, cells, pills))
    }

    @Test
    fun cursorReselectPillResolvesTargetsStaysClearOfTextLineAndRecoversFromSystemSelection() {
        // 1. Target resolution: Look-Right-First + end-of-word left fallback + null on empty/punct
        assertEquals(
            CursorPillTarget(label = "打", shiftLeftByOne = false),
            CursorReselectPillLayout.resolveTarget("1000", "打卡是不是太残忍了"),
        )
        assertEquals(
            CursorPillTarget(label = "了", shiftLeftByOne = true),
            CursorReselectPillLayout.resolveTarget("1000大卡是不是太残忍了", ""),
        )
        assertEquals(
            CursorPillTarget(label = "world", shiftLeftByOne = false),
            CursorReselectPillLayout.resolveTarget("hello wo", "rld"),
        )
        assertEquals(
            CursorPillTarget(label = "world", shiftLeftByOne = true),
            CursorReselectPillLayout.resolveTarget("hello world", " "),
        )
        assertEquals(
            CursorPillTarget(label = "implem…", shiftLeftByOne = false),
            CursorReselectPillLayout.resolveTarget("imple", "mentation"),
        )
        assertNull(CursorReselectPillLayout.resolveTarget("", ""))
        assertNull(CursorReselectPillLayout.resolveTarget("你好。", " "))

        // 1.5. Straddling dual-char pill when caret sits between TWO distinct editable tokens (`天|气` / `好|world`)
        val cjkSplit = CursorReselectPillLayout.resolveTarget("今天", "气真好")
        assertEquals(
            CursorPillTarget(label = "天|气", shiftLeftByOne = false, leftLabel = "天", rightLabel = "气"),
            cjkSplit,
        )
        assertTrue(cjkSplit!!.isSplit)
        val bilingualSplit = CursorReselectPillLayout.resolveTarget("你好", "world")
        assertEquals(
            CursorPillTarget(label = "好|world", shiftLeftByOne = false, leftLabel = "好", rightLabel = "world"),
            bilingualSplit,
        )
        val splitBounds = CursorReselectPillLayout.compute(
            caretX = 500f,
            caretY = 600f,
            lineHeightPx = 66f,
            label = cjkSplit.label,
            rootWidthPx = 1080f,
            maxBottomPx = 1600f,
            density = 3.0f,
        )
        assertNotNull(splitBounds)
        assertTrue("Split dual-char pill should be wider than single-char pill", splitBounds!!.width >= 90f * 3.0f)

        // 2. Normal mid-screen caret -> pill floats ABOVE text line without overlapping text line
        val density = 3.0f
        val lineH = 66f
        val caretY = 600f
        val above = CursorReselectPillLayout.compute(
            caretX = 500f,
            caretY = caretY,
            lineHeightPx = lineH,
            label = "打",
            rootWidthPx = 1080f,
            maxBottomPx = 1600f,
            density = density,
        )
        assertNotNull(above)
        assertTrue("Mid-screen pill should float above the caret line", above!!.placedAbove)
        assertTrue(
            "Touch rect must remain strictly above the text line top so tapping text stays pass-through",
            above.touchBottom < caretY - lineH * 0.5f,
        )

        // 3. Caret near top status bar -> automatically flips BELOW the line instead of clipping
        val topCaret = CursorReselectPillLayout.compute(
            caretX = 24f,
            caretY = 96f,
            lineHeightPx = lineH,
            label = "world",
            rootWidthPx = 1080f,
            maxBottomPx = 1600f,
            density = density,
        )
        assertNotNull(topCaret)
        assertFalse("Top-bar caret pill should flip cleanly below the line", topCaret!!.placedAbove)
        assertTrue(
            "Below-line pill must clear Android's ~30dp native teardrop cursor handle",
            topCaret.touchTop >= (96f + lineH * 0.5f + 34f * density).toInt(),
        )
        assertTrue("Left edge must stay inside horizontal safe margin", topCaret.left >= 8f * density - 0.5f)

        // 4. Collapsing an existing Android system selection -> SINGLE_TAP immediately arms pill
        assertEquals(
            SelectionTapAction.SINGLE_TAP,
            SelectionTapGuard.classifySelectionChange(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                oldSelStart = 4,
                oldSelEnd = 6,
                newSelStart = 5,
                newSelEnd = 5,
                nowMs = 10_000L,
                inputStartedAtMs = 1_000L,
                lastInternalEditAtMs = 5_000L,
                lastTapSelStart = -1,
                lastTapAtMs = 0L,
            ),
        )
    }

    @Test
    fun fallbackCandidateStripOrdersEnLeftCurrentCenterZhRightAndDirectCursorSlideSteps2D() {
        val options = listOf(
            ReselectCandidateUi(index = 0, text = "打", replacementText = "打", kind = "zh", isCurrent = true),
            ReselectCandidateUi(index = 1, text = "大", replacementText = "大", kind = "zh", isCurrent = false),
            ReselectCandidateUi(index = 2, text = "达", replacementText = "达", kind = "zh", isCurrent = false),
            ReselectCandidateUi(index = 3, text = "搭", replacementText = "搭", kind = "zh", isCurrent = false),
            ReselectCandidateUi(index = 4, text = "daka", replacementText = "daka", kind = "en", isCurrent = false),
            ReselectCandidateUi(index = 5, text = "Daka", replacementText = "Daka", kind = "en", isCurrent = false),
        )
        val part = FallbackCandidateStripModel.build(
            options = options,
            centerText = "打",
            wholeSpanEnIndex = 4,
            wholeSpanAltEnIndex = 5,
        )
        assertNotNull(part)
        // Left of center: reversed EN so primary EN ("daka") sits IMMEDIATELY left of center
        // Center: "打"
        // Right of center: ranked ZH ("大", "达", "搭")
        assertEquals(listOf("Daka", "daka", "打", "大", "达", "搭"), part!!.items.map { it.candidate.text })
        assertEquals(2, part.centerIndex)
        assertEquals(FallbackStripSide.LEFT_EN, part.items[0].side)
        assertEquals(FallbackStripSide.LEFT_EN, part.items[1].side)
        assertEquals(FallbackStripSide.CENTER_CURRENT, part.items[2].side)
        assertEquals(FallbackStripSide.RIGHT_ZH, part.items[3].side)

        // Direct 2D cursor slide accumulator: horizontal drag moves chars without accidental vertical jump
        val accum = DirectCursorSlideAccumulator(stepXPx = 20f, stepYPx = 40f)
        var totalX = 0
        var totalY = 0
        repeat(4) {
            val (dx, dy) = accum.accumulate(12f, 3f)
            totalX += dx
            totalY += dy
        }
        assertEquals(2, totalX)
        assertEquals(0, totalY)

        // Deliberate vertical drag jumps lines up/down without horizontal drift
        accum.reset()
        var vX = 0
        var vY = 0
        repeat(4) {
            val (dx, dy) = accum.accumulate(3f, -22f)
            vX += dx
            vY += dy
        }
        assertEquals(0, vX)
        assertEquals(-2, vY)
    }

    @Test
    fun dockedSplitLayoutClampsHeightAndCenterGapSafelyAcrossScreenWidths() {
        // Out-of-bounds values clamp cleanly to hard limits
        val tooSmall = DockedSplitLayout(heightScale = 0.20f, centerGapDp = -50f).clamped()
        assertEquals(DockedSplitLayout.MIN_HEIGHT_SCALE, tooSmall.heightScale, 1e-4f)
        assertEquals(DockedSplitLayout.MIN_CENTER_GAP_DP, tooSmall.centerGapDp, 1e-4f)

        val tooLarge = DockedSplitLayout(heightScale = 2.50f, centerGapDp = 999f).clamped()
        assertEquals(DockedSplitLayout.MAX_HEIGHT_SCALE, tooLarge.heightScale, 1e-4f)
        assertEquals(DockedSplitLayout.MAX_CENTER_GAP_DP, tooLarge.centerGapDp, 1e-4f)

        // Wide unfolded foldable (840dp): large 280dp gap is preserved because 840 - 296 = 544 >= 280
        val wideLayout = DockedSplitLayout(heightScale = 1.15f, centerGapDp = 280f).clamped()
        assertEquals(280f, wideLayout.resolveCenterGapDp(screenWidthDp = 840), 1e-4f)

        // Narrower landscape phone (500dp): dynamically caps gap so each half keeps >= ~148dp!
        assertEquals(204f, wideLayout.resolveCenterGapDp(screenWidthDp = 500), 1e-4f)

        // Very narrow fallback (320dp): dynamically caps to 24dp (>= MIN_CENTER_GAP_DP)
        assertEquals(24f, wideLayout.resolveCenterGapDp(screenWidthDp = 320), 1e-4f)
    }

    @Test
    fun samePositionViewClickArmsCursorCatcherSafely() {
        // Tapping right on the current cursor inside an already-focused field (focusChanged = false)
        // must arm the candidate pill even right after typing or without selection movement.
        assertTrue(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                trackpadActive = false,
                reselectActive = false,
                hasSelectedText = false,
                focusChanged = false,
                nowMs = 1050L,
                inputStartedAtMs = 1000L,
            ),
        )

        // Fresh focus tap (focusChanged = true) during the onStartInput grace window must NOT pop up the pill.
        assertFalse(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                trackpadActive = false,
                reselectActive = false,
                hasSelectedText = false,
                focusChanged = true,
                nowMs = 1100L,
                inputStartedAtMs = 1000L,
            ),
        )

        // After the initial focus grace window, even a focusChanged=true view click is allowed.
        assertTrue(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                trackpadActive = false,
                reselectActive = false,
                hasSelectedText = false,
                focusChanged = true,
                nowMs = 1400L,
                inputStartedAtMs = 1000L,
            ),
        )

        // Guard flags: bypassed mode, uninitialized engine, internal edit, trackpad, active Honeycomb, or text selection.
        assertFalse(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = false,
                engineReady = true,
                isApplyingEngineEdit = false,
                trackpadActive = false,
                reselectActive = false,
                hasSelectedText = false,
                focusChanged = false,
                nowMs = 2000L,
                inputStartedAtMs = 1000L,
            ),
        )
        assertFalse(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = true,
                engineReady = false,
                isApplyingEngineEdit = false,
                trackpadActive = false,
                reselectActive = false,
                hasSelectedText = false,
                focusChanged = false,
                nowMs = 2000L,
                inputStartedAtMs = 1000L,
            ),
        )
        assertFalse(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = true,
                trackpadActive = false,
                reselectActive = false,
                hasSelectedText = false,
                focusChanged = false,
                nowMs = 2000L,
                inputStartedAtMs = 1000L,
            ),
        )
        assertFalse(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                trackpadActive = true,
                reselectActive = false,
                hasSelectedText = false,
                focusChanged = false,
                nowMs = 2000L,
                inputStartedAtMs = 1000L,
            ),
        )
        assertFalse(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                trackpadActive = false,
                reselectActive = true,
                hasSelectedText = false,
                focusChanged = false,
                nowMs = 2000L,
                inputStartedAtMs = 1000L,
            ),
        )
        assertFalse(
            SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = true,
                engineReady = true,
                isApplyingEngineEdit = false,
                trackpadActive = false,
                reselectActive = false,
                hasSelectedText = true,
                focusChanged = false,
                nowMs = 2000L,
                inputStartedAtMs = 1000L,
            ),
        )
    }

    @Test
    fun postTrackpadSelectReengageDetectorRespectsRadiusAndTimeWindow() {
        val density = 3f
        // Immediate re-press at nearby location -> activates text selection!
        assertTrue(
            PostTrackpadSelectReengageDetector.shouldReengage(
                releaseX = 400f,
                releaseY = 1800f,
                releaseTimeMs = 10_000L,
                pressX = 430f,
                pressY = 1840f, // 50px = 16.7dp <= 52dp
                pressTimeMs = 10_180L,
                density = density,
            ),
        )
        // Re-press far away (user tapping another key) -> rejected!
        assertFalse(
            PostTrackpadSelectReengageDetector.shouldReengage(
                releaseX = 400f,
                releaseY = 1800f,
                releaseTimeMs = 10_000L,
                pressX = 620f, // 220px = 73.3dp > 52dp
                pressY = 1800f,
                pressTimeMs = 10_120L,
                density = density,
            ),
        )
        // Re-press after time window expires -> rejected!
        assertFalse(
            PostTrackpadSelectReengageDetector.shouldReengage(
                releaseX = 400f,
                releaseY = 1800f,
                releaseTimeMs = 10_000L,
                pressX = 400f,
                pressY = 1800f,
                pressTimeMs = 10_600L, // 600ms > 480ms
                density = density,
            ),
        )
        // Invalid release timestamp -> rejected!
        assertFalse(
            PostTrackpadSelectReengageDetector.shouldReengage(
                releaseX = 400f,
                releaseY = 1800f,
                releaseTimeMs = 0L,
                pressX = 400f,
                pressY = 1800f,
                pressTimeMs = 100L,
                density = density,
            ),
        )
    }

    @Test
    fun trackpadHoverResolverBoundaryOnlySnapsMidpointsAndGuardsLongTextBottom() {
        val density = 2f
        val chars = listOf(
            TrackedCharBox(10, '测', 40f, 100f, 80f, 140f, 0, true),
            TrackedCharBox(11, '试', 80f, 100f, 120f, 140f, 0, true),
            TrackedCharBox(12, '文', 120f, 100f, 160f, 140f, 0, true),
        )
        // More text exists both above (startOffset=10 > 0) and below (endOffset=13 < totalTextLength=80)
        val layout = TrackpadTextLayout(
            lines = listOf(TrackedLine(0, 10, 13, 40f, 100f, 160f, 140f, chars)),
            caretOffset = 11,
            totalTextLength = 80,
            hasAbsoluteOffsets = true,
            lineHeightPx = 40f,
            baseOffset = 0,
            editorBoundsWindow = LineBoundsF(32f, 96f, 200f, 144f),
        )

        // Normal CURSOR mode dead-center on '试' -> ON_CHAR
        val cursorHit = TrackpadHoverResolver.resolve(100f, 120f, layout, density, boundaryOnly = false)
        assertEquals(TrackpadHoverMode.ON_CHAR, cursorHit.mode)
        assertEquals(11, cursorHit.targetOffset)

        // SELECT / DELETE_SELECT boundaryOnly mode left/right of '试' midpoint (100f) -> always BETWEEN_CHARS
        val selLeft = TrackpadHoverResolver.resolve(95f, 120f, layout, density, boundaryOnly = true)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, selLeft.mode)
        assertEquals(11, selLeft.targetOffset)
        assertEquals(80f, selLeft.beamX, 0.01f)

        val selRight = TrackpadHoverResolver.resolve(105f, 120f, layout, density, boundaryOnly = true)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, selRight.mode)
        assertEquals(12, selRight.targetOffset)
        assertEquals(120f, selRight.beamX, 0.01f)

        // Dragging below last visible line when more text lies below must NOT jump straight to totalTextLength=80!
        val belowOverflow = TrackpadHoverResolver.resolve(100f, 200f, layout, density, boundaryOnly = true)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, belowOverflow.mode)
        assertEquals(13, belowOverflow.targetOffset)
        assertFalse(belowOverflow.isAtSentenceEnd)
    }

    @Test
    fun trackpadEdgeAutoScrollerScalesVelocityProportionallyWithDistanceOutsideTextBox() {
        val density = 3f
        // Velocity curve strictly increases with overshoot distance
        val vDead = TrackpadEdgeAutoScroller.computeVerticalLinesPerSec(1f * density, density)
        val vNear = TrackpadEdgeAutoScroller.computeVerticalLinesPerSec(10f * density, density)
        val vMid = TrackpadEdgeAutoScroller.computeVerticalLinesPerSec(45f * density, density)
        val vFar = TrackpadEdgeAutoScroller.computeVerticalLinesPerSec(96f * density, density)
        assertEquals(0f, vDead, 0.001f)
        assertTrue("Near overshoot ($vNear) should scroll slowly", vNear > 1.5f)
        assertTrue("Mid overshoot ($vMid) should exceed near ($vNear)", vMid > vNear * 1.5f)
        assertTrue("Far overshoot ($vFar) should exceed mid ($vMid)", vFar > vMid * 1.5f)

        val hNear = TrackpadEdgeAutoScroller.computeHorizontalCharsPerSec(10f * density, density)
        val hFar = TrackpadEdgeAutoScroller.computeHorizontalCharsPerSec(96f * density, density)
        assertTrue("Far horizontal overshoot ($hFar) should far exceed near ($hNear)", hFar > hNear * 3f)

        // Multi-line overflowing text layout (more text above AND below)
        val line0 = TrackedLine(0, 40, 60, 40f, 300f, 900f, 350f, emptyList())
        val line1 = TrackedLine(1, 60, 80, 40f, 350f, 900f, 400f, emptyList())
        val overflowingLayout = TrackpadTextLayout(
            lines = listOf(line0, line1),
            caretOffset = 65,
            totalTextLength = 200,
            hasAbsoluteOffsets = true,
            lineHeightPx = 50f,
            baseOffset = 0,
            editorBoundsWindow = LineBoundsF(32f, 290f, 920f, 410f),
        )
        assertTrue(overflowingLayout.hasTextAbove)
        assertTrue(overflowingLayout.hasTextBelow)

        val screenBounds = LineBoundsF(10f, 100f, 1070f, 1200f)

        // 1. Inside text box -> zero scrolling
        val scroller = TrackpadEdgeAutoScroller()
        val (dxIn, dyIn) = scroller.step(400f, 350f, 0f, 0f, screenBounds, overflowingLayout, 0.5f, density)
        assertEquals(0, dxIn)
        assertEquals(0, dyIn)
        assertFalse(scroller.isEdgeScrolling)

        // 2. Slightly below text box (12dp) vs far below text box (80dp) -> far scrolls significantly more lines!
        val nearScroller = TrackpadEdgeAutoScroller()
        var nearLines = 0
        repeat(30) {
            val (_, dy) = nearScroller.step(400f, 410f + 12f * density, 0f, 0f, screenBounds, overflowingLayout, 0.016f, density)
            nearLines += dy
        }
        assertTrue(nearScroller.isEdgeScrolling)

        val farScroller = TrackpadEdgeAutoScroller()
        var farLines = 0
        repeat(30) {
            val (_, dy) = farScroller.step(400f, 410f + 80f * density, 0f, 0f, screenBounds, overflowingLayout, 0.016f, density)
            farLines += dy
        }
        assertTrue("Far overshoot ($farLines lines) must scroll much faster than near ($nearLines lines)", farLines >= nearLines * 3)

        // 3. Above text box -> negative dyLines (scrolling UP)
        val upScroller = TrackpadEdgeAutoScroller()
        var upLines = 0
        repeat(20) {
            val (_, dy) = upScroller.step(400f, 290f - 60f * density, 0f, 0f, screenBounds, overflowingLayout, 0.016f, density)
            upLines += dy
        }
        assertTrue("Dragging above top edge must emit negative dyLines, got $upLines", upLines < 0)

        // 4. Returning pointer inside text box immediately stops edge scrolling
        upScroller.step(400f, 350f, 0f, 0f, screenBounds, overflowingLayout, 0.016f, density)
        assertFalse(upScroller.isEdgeScrolling)

        // 5. Short non-overflowing text -> NEVER scrolls even when pointer is outside the box
        val shortLayout = TrackpadTextLayout(
            lines = listOf(TrackedLine(0, 0, 6, 40f, 300f, 280f, 350f, emptyList())),
            caretOffset = 6,
            totalTextLength = 6,
            hasAbsoluteOffsets = true,
            lineHeightPx = 50f,
            baseOffset = 0,
            editorBoundsWindow = LineBoundsF(32f, 290f, 920f, 410f),
        )
        assertFalse(shortLayout.hasTextAbove)
        assertFalse(shortLayout.hasTextBelow)
        assertFalse(shortLayout.hasTextLeft)
        assertFalse(shortLayout.hasTextRight)
        val shortScroller = TrackpadEdgeAutoScroller()
        val (sdx, sdy) = shortScroller.step(400f, 700f, 0f, 0f, screenBounds, shortLayout, 0.5f, density)
        assertEquals(0, sdx)
        assertEquals(0, sdy)
        assertFalse(shortScroller.isEdgeScrolling)
    }

    @Test
    fun trackpadSelectionHighlightBuilderHandlesMultiLineReverseAndOffscreenAnchors() {
        val line0 = TrackedLine(
            lineIndex = 0,
            startOffset = 10,
            endOffset = 13,
            left = 40f,
            top = 100f,
            right = 160f,
            bottom = 140f,
            chars = listOf(
                TrackedCharBox(10, '你', 40f, 100f, 80f, 140f, 0, true),
                TrackedCharBox(11, '好', 80f, 100f, 120f, 140f, 0, true),
                TrackedCharBox(12, '吗', 120f, 100f, 160f, 140f, 0, true),
            ),
        )
        val line1 = TrackedLine(
            lineIndex = 1,
            startOffset = 13,
            endOffset = 16,
            left = 40f,
            top = 145f,
            right = 160f,
            bottom = 185f,
            chars = listOf(
                TrackedCharBox(13, '世', 40f, 145f, 80f, 185f, 1, true),
                TrackedCharBox(14, '界', 80f, 145f, 120f, 185f, 1, true),
                TrackedCharBox(15, '啊', 120f, 145f, 160f, 185f, 1, true),
            ),
        )
        val layout = TrackpadTextLayout(
            lines = listOf(line0, line1),
            caretOffset = 14,
            totalTextLength = 30,
            hasAbsoluteOffsets = true,
            lineHeightPx = 40f,
            baseOffset = 100, // Absolute offsets 110..116
        )

        // Reverse multi-line selection (e.g. Backspace swipe-delete from abs 115 back to abs 111 -> 4 chars)
        val reverse = TrackpadSelectionHighlightBuilder.build(layout, anchorAbs = 115, focusAbs = 111)
        assertEquals(4, reverse.selectedCharCount)
        assertEquals(2, reverse.rects.size)
        assertEquals(80f, reverse.rects[0].left, 0.01f)
        assertEquals(160f, reverse.rects[0].right, 0.01f)
        assertEquals(40f, reverse.rects[1].left, 0.01f)
        assertEquals(120f, reverse.rects[1].right, 0.01f)
        assertEquals(120f, reverse.anchorBeamX!!, 0.01f)

        // Anchor scrolled off-screen above (abs 102 -> focus abs 112): still highlights visible prefix cleanly!
        val offscreen = TrackpadSelectionHighlightBuilder.build(layout, anchorAbs = 102, focusAbs = 112)
        assertEquals(10, offscreen.selectedCharCount)
        assertEquals(1, offscreen.rects.size)
        assertEquals(40f, offscreen.rects[0].left, 0.01f)
        assertEquals(120f, offscreen.rects[0].right, 0.01f)
        assertNull(offscreen.anchorBeamX)

        // Slid back to starting anchor -> 0 chars selected (cancel delete!)
        val empty = TrackpadSelectionHighlightBuilder.build(layout, anchorAbs = 114, focusAbs = 114)
        assertEquals(0, empty.selectedCharCount)
        assertTrue(empty.rects.isEmpty())
        assertEquals(80f, empty.anchorBeamX!!, 0.01f)
    }

    @Test
    fun modifierHoldStateMachineHandlesChordedTapGlideCommitAndQuickTap() {
        val sm = ModifierHoldStateMachine()

        // 1. Shift quick tap from OFF -> stays ON (shiftOnce = true)
        assertTrue(sm.onShiftHoldStart(currentShift = false))
        assertTrue(sm.isShiftHeld)
        assertTrue(sm.onShiftHoldEnd(currentShift = true, committedByGlide = false, slidOutside = false))
        assertFalse(sm.isShiftHeld)

        // 2. Shift quick tap from ON -> toggles OFF
        assertTrue(sm.onShiftHoldStart(currentShift = true))
        assertFalse(sm.onShiftHoldEnd(currentShift = true, committedByGlide = false, slidOutside = false))

        // 3. Shift chorded 2-finger typing: hold Shift -> tap A, B -> Shift stays ON while held,
        //    then snaps back to OFF as soon as Shift is released!
        assertTrue(sm.onShiftHoldStart(currentShift = false))
        assertTrue(sm.onLetterCommitted()) // keep Shift active while physically held
        assertTrue(sm.onLetterCommitted()) // second uppercase letter in same hold
        assertFalse(sm.onShiftHoldEnd(currentShift = true, committedByGlide = false, slidOutside = false))
        assertFalse(sm.isShiftHeld)

        // 4. Shift hold-and-glide: slide onto a letter and lift up -> snaps back to OFF
        assertTrue(sm.onShiftHoldStart(currentShift = false))
        assertFalse(sm.onShiftHoldEnd(currentShift = true, committedByGlide = true, slidOutside = false))

        // 5. Shift hold-and-cancel: slide off into empty space -> reverts to pre-hold state (OFF)
        assertTrue(sm.onShiftHoldStart(currentShift = false))
        assertFalse(sm.onShiftHoldEnd(currentShift = true, committedByGlide = false, slidOutside = true))

        // 6. Symbol (?123) quick tap from ALPHA -> stays on SYMBOLS
        assertEquals(KeyboardLayer.SYMBOLS, sm.onLayerHoldStart(KeyboardLayer.ALPHA, KeyboardLayer.SYMBOLS))
        assertTrue(sm.isLayerHeld)
        assertEquals(
            KeyboardLayer.SYMBOLS,
            sm.onLayerHoldEnd(KeyboardLayer.SYMBOLS, committedByGlide = false, slidOutside = false),
        )
        assertFalse(sm.isLayerHeld)

        // 7. Symbol (?123) chorded 2-finger tap: hold ?123 -> tap '(' and ')' -> release snaps to ALPHA!
        assertEquals(KeyboardLayer.SYMBOLS, sm.onLayerHoldStart(KeyboardLayer.ALPHA, KeyboardLayer.SYMBOLS))
        assertTrue(sm.onSymbolCommitted())
        assertTrue(sm.onSymbolCommitted())
        assertTrue(sm.isLayerHeld)
        assertFalse(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.SYMBOLS, "@", isLayerHeld = sm.isLayerHeld))
        assertEquals(
            KeyboardLayer.ALPHA,
            sm.onLayerHoldEnd(KeyboardLayer.SYMBOLS, committedByGlide = false, slidOutside = false),
        )
        assertFalse(sm.isLayerHeld)

        // 7.5. Hold ?123 with Finger 1 + tap =\< (Page 2) + tap Page 2 symbols with Finger 2 ->
        //      isLayerHeld MUST remain true until Finger 1 lifts off ?123!
        assertEquals(KeyboardLayer.SYMBOLS, sm.onLayerHoldStart(KeyboardLayer.ALPHA, KeyboardLayer.SYMBOLS))
        assertEquals(KeyboardLayer.SYMBOLS_EXT, sm.onPageHoldStart(KeyboardLayer.SYMBOLS, KeyboardLayer.SYMBOLS_EXT))
        assertEquals(
            KeyboardLayer.SYMBOLS_EXT,
            sm.onPageHoldEnd(KeyboardLayer.SYMBOLS_EXT, committedByGlide = false, slidOutside = false),
        )
        assertTrue("Main ?123 hold must survive tapping =\\< with the other finger", sm.isLayerHeld)
        assertFalse(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.SYMBOLS_EXT, "[", isLayerHeld = sm.isLayerHeld))
        assertTrue(sm.onSymbolCommitted())
        assertTrue(sm.isLayerHeld)
        assertEquals(
            KeyboardLayer.ALPHA,
            sm.onLayerHoldEnd(KeyboardLayer.SYMBOLS_EXT, committedByGlide = false, slidOutside = false),
        )
        assertFalse(sm.isLayerHeld)

        // 8. Symbol (?123) hold-and-glide onto '@' -> commits & snaps immediately back to ALPHA!
        assertEquals(KeyboardLayer.SYMBOLS, sm.onLayerHoldStart(KeyboardLayer.ALPHA, KeyboardLayer.SYMBOLS))
        assertEquals(
            KeyboardLayer.ALPHA,
            sm.onLayerHoldEnd(KeyboardLayer.SYMBOLS, committedByGlide = true, slidOutside = false),
        )

        // 9. Symbol (?123) hold-and-cancel into empty margin -> reverts to ALPHA
        assertEquals(KeyboardLayer.SYMBOLS, sm.onLayerHoldStart(KeyboardLayer.ALPHA, KeyboardLayer.SYMBOLS))
        assertEquals(
            KeyboardLayer.ALPHA,
            sm.onLayerHoldEnd(KeyboardLayer.SYMBOLS, committedByGlide = false, slidOutside = true),
        )

        // 10. Extended symbol (=\<) hold-and-glide from SYMBOLS -> SYMBOLS_EXT -> snaps back to SYMBOLS
        assertEquals(KeyboardLayer.SYMBOLS_EXT, sm.onLayerHoldStart(KeyboardLayer.SYMBOLS, KeyboardLayer.SYMBOLS_EXT))
        assertEquals(
            KeyboardLayer.SYMBOLS,
            sm.onLayerHoldEnd(KeyboardLayer.SYMBOLS_EXT, committedByGlide = true, slidOutside = false),
        )
    }

    @Test
    fun spatialAndSymbolGlideHitTestingRejectsOutsidePointsAndSeparatesLayers() {
        val model = SpatialTouchModel()
        model.updateKeyGeometry(KeyGeometry("q", centerX = 50f, centerY = 40f, width = 80f, height = 60f))
        model.updateKeyGeometry(KeyGeometry("a", centerX = 70f, centerY = 110f, width = 80f, height = 60f))

        // Inside key boxes
        assertEquals("q", model.findKeyAtPoint(50f, 40f))
        assertEquals("a", model.findKeyAtPoint(70f, 110f))
        // Far outside letter pad (e.g. Shift / Spacebar / off-screen) must return null so glide cancels cleanly
        assertNull(model.findKeyAtPoint(50f, 250f))
        assertNull(model.findKeyAtPoint(500f, 40f))

        // Symbol hit testing respects active KeyboardLayer (SYMBOLS vs SYMBOLS_EXT never collide)
        val bounds = mapOf(
            (KeyboardLayer.SYMBOLS to "@") to androidx.compose.ui.geometry.Rect(10f, 100f, 90f, 160f),
            (KeyboardLayer.SYMBOLS_EXT to "~") to androidx.compose.ui.geometry.Rect(10f, 100f, 90f, 160f),
            (KeyboardLayer.SYMBOLS to "#") to androidx.compose.ui.geometry.Rect(96f, 100f, 176f, 160f),
        )
        assertEquals("@", findSymbolAtRootPoint(50f, 130f, KeyboardLayer.SYMBOLS, bounds))
        assertEquals("~", findSymbolAtRootPoint(50f, 130f, KeyboardLayer.SYMBOLS_EXT, bounds))
        assertEquals("#", findSymbolAtRootPoint(130f, 130f, KeyboardLayer.SYMBOLS, bounds))
        assertNull(findSymbolAtRootPoint(50f, 300f, KeyboardLayer.SYMBOLS, bounds))
    }

    @Test
    fun selectionEdgeAdjusterMovesLeftAndRightBoundsSafelyAcrossSingleAndMultiLineText() {
        val text = "hello\nworld\nvoidinput"
        // Line 0: 0..5 ("hello"), Line 1: 6..11 ("world"), Line 2: 12..21 ("voidinput")

        // Expand left edge left by 2 chars: [8, 11) -> [6, 11)
        assertEquals(
            Pair(6, 11),
            SelectionEdgeAdjuster.stepEdge(8, 11, text, baseOffset = 0, isLeftEdge = true, dxChars = -2, dyLines = 0),
        )

        // Shrink left edge right: never crosses selEnd - 1 (keeps >= 1 char selected)
        assertEquals(
            Pair(10, 11),
            SelectionEdgeAdjuster.stepEdge(8, 11, text, baseOffset = 0, isLeftEdge = true, dxChars = 9, dyLines = 0),
        )

        // Expand right edge right by 4 chars: [6, 11) -> [6, 15)
        assertEquals(
            Pair(6, 15),
            SelectionEdgeAdjuster.stepEdge(6, 11, text, baseOffset = 0, isLeftEdge = false, dxChars = 4, dyLines = 0),
        )

        // Shrink right edge left: never crosses selStart + 1
        assertEquals(
            Pair(6, 7),
            SelectionEdgeAdjuster.stepEdge(6, 11, text, baseOffset = 0, isLeftEdge = false, dxChars = -9, dyLines = 0),
        )

        // Multi-line vertical jump: move left edge up 1 line from col 2 on line 1 (offset 8) -> col 2 on line 0 (offset 2)
        assertEquals(
            Pair(2, 11),
            SelectionEdgeAdjuster.stepEdge(8, 11, text, baseOffset = 0, isLeftEdge = true, dxChars = 0, dyLines = -1),
        )

        // Multi-line vertical jump: move right edge down 1 line from col 3 on line 1 (offset 9) -> col 3 on line 2 (offset 15)
        assertEquals(
            Pair(6, 15),
            SelectionEdgeAdjuster.stepEdge(6, 9, text, baseOffset = 0, isLeftEdge = false, dxChars = 0, dyLines = 1),
        )

        // Mouse-pointer TrackpadInteractionMode helpers & exact left/right edge coordinate resolution
        assertTrue(TrackpadInteractionMode.SELECT_LEFT_EDGE.isSelectionEdgeAdjust)
        assertTrue(TrackpadInteractionMode.SELECT_RIGHT_EDGE.isSelectionEdgeAdjust)
        assertTrue(TrackpadInteractionMode.SELECT_LEFT_EDGE.isRangeSelect)
        assertTrue(TrackpadInteractionMode.SELECT_RIGHT_EDGE.isRangeSelect)
        assertFalse(TrackpadInteractionMode.CURSOR.isRangeSelect)

        val line = TrackedLine(
            lineIndex = 0,
            startOffset = 0,
            endOffset = 3,
            left = 40f,
            top = 100f,
            right = 160f,
            bottom = 140f,
            chars = listOf(
                TrackedCharBox(0, '你', 40f, 100f, 80f, 140f, 0, true),
                TrackedCharBox(1, '好', 80f, 100f, 120f, 140f, 0, true),
                TrackedCharBox(2, '吗', 120f, 100f, 160f, 140f, 0, true),
            ),
        )
        val layout = TrackpadTextLayout(
            lines = listOf(line),
            caretOffset = 3,
            totalTextLength = 3,
            hasAbsoluteOffsets = true,
            lineHeightPx = 40f,
            baseOffset = 50,
        )
        // Left edge at abs 51 ('好') -> x = 80f, y = 120f
        val leftPt = layout.resolveCaretPointForAbsoluteOffset(51)
        assertNotNull(leftPt)
        assertEquals(80f, leftPt!!.first, 0.01f)
        assertEquals(120f, leftPt.second, 0.01f)
        // Right edge at abs 53 (end after '吗') -> x = 160f, y = 120f
        val rightPt = layout.resolveCaretPointForAbsoluteOffset(53)
        assertNotNull(rightPt)
        assertEquals(160f, rightPt!!.first, 0.01f)
        assertEquals(120f, rightPt.second, 0.01f)
    }

    @Test
    fun voiceImeResolverPrioritizesGoogleVoiceTypingAndIgnoresKeyboardImes() {
        val gboard = VoiceImeDescriptor(
            imeId = "com.google.android.inputmethod.latin/com.android.inputmethod.latin.LatinIME",
            packageName = "com.google.android.inputmethod.latin",
            hasVoiceSubtype = false,
        )
        val voidInput = VoiceImeDescriptor(
            imeId = "com.voidinput.android/.VoidInputImeService",
            packageName = "com.voidinput.android",
            hasVoiceSubtype = false,
        )
        val thirdPartyVoice = VoiceImeDescriptor(
            imeId = "com.example.whisper/.VoiceImeService",
            packageName = "com.example.whisper",
            hasVoiceSubtype = true,
            voiceSubtypeIndex = 0,
        )
        val googleTtsVoice = VoiceImeDescriptor(
            imeId = "com.google.android.tts/com.google.android.apps.speech.tts.googletts.settings.asr.voiceime.VoiceInputMethodService",
            packageName = "com.google.android.tts",
            hasVoiceSubtype = true,
            voiceSubtypeIndex = 0,
        )
        val legacyGoogleVoice = VoiceImeDescriptor(
            imeId = "com.google.android.googlequicksearchbox/com.google.android.voicesearch.ime.VoiceInputMethodService",
            packageName = "com.google.android.googlequicksearchbox",
            hasVoiceSubtype = true,
            voiceSubtypeIndex = 0,
        )

        // Only regular keyboards enabled -> null
        assertNull(VoiceImeResolver.pickBest(listOf(gboard, voidInput)))

        // Falls back to third-party voice IME when Google Voice Typing is not enabled
        assertEquals(
            thirdPartyVoice,
            VoiceImeResolver.pickBest(listOf(gboard, thirdPartyVoice, voidInput)),
        )

        // Strongly prefers Google Speech Services (com.google.android.tts) over legacy & third-party
        assertEquals(
            googleTtsVoice,
            VoiceImeResolver.pickBest(listOf(thirdPartyVoice, legacyGoogleVoice, googleTtsVoice, gboard)),
        )

        // Handles Google Voice IME even if subtype metadata is implicit
        val implicitGoogleTts = googleTtsVoice.copy(hasVoiceSubtype = false, voiceSubtypeIndex = null)
        assertEquals(
            implicitGoogleTts,
            VoiceImeResolver.pickBest(listOf(thirdPartyVoice, implicitGoogleTts)),
        )
    }

    @Test
    fun voiceGestureStateMachineHandlesPushToTalkCancelAndQuickLock() {
        // Releasing in Cancel zone ALWAYS cancels, regardless of hold duration
        assertEquals(
            VoiceReleaseAction.CANCEL,
            VoiceGestureStateMachine.resolveReleaseAction(heldDurationMs = 120L, inCancelZone = true),
        )
        assertEquals(
            VoiceReleaseAction.CANCEL,
            VoiceGestureStateMachine.resolveReleaseAction(heldDurationMs = 2400L, inCancelZone = true),
        )

        // Quick swipe-up & release outside Cancel locks into Hands-Free mode
        assertEquals(
            VoiceReleaseAction.LOCK_HANDS_FREE,
            VoiceGestureStateMachine.resolveReleaseAction(heldDurationMs = 180L, inCancelZone = false),
        )
        assertEquals(
            VoiceReleaseAction.LOCK_HANDS_FREE,
            VoiceGestureStateMachine.resolveReleaseAction(
                heldDurationMs = VoiceGestureStateMachine.QUICK_RELEASE_LOCK_MS - 1,
                inCancelZone = false,
            ),
        )

        // Holding >= threshold and releasing outside Cancel finishes & saves
        assertEquals(
            VoiceReleaseAction.FINISH_AND_SAVE,
            VoiceGestureStateMachine.resolveReleaseAction(
                heldDurationMs = VoiceGestureStateMachine.QUICK_RELEASE_LOCK_MS,
                inCancelZone = false,
            ),
        )
        assertEquals(
            VoiceReleaseAction.FINISH_AND_SAVE,
            VoiceGestureStateMachine.resolveReleaseAction(heldDurationMs = 3200L, inCancelZone = false),
        )
    }

    @Test
    fun voiceTranscriptJoinerAndRamblingSanitizerHandleMixedZhEnCleanly() {
        // CJK segments join without awkward spaces, English segments keep a single space
        assertEquals(
            "明天下午四点半开会",
            VoiceTranscriptJoiner.join(listOf("明天下午", "四点半开会")),
        )
        assertEquals(
            "check the API latency tomorrow",
            VoiceTranscriptJoiner.join(listOf("check the API", "latency tomorrow")),
        )
        assertEquals(
            "帮我把这个PR合并一下",
            VoiceTranscriptJoiner.join(listOf("帮我把这个", "PR"), partial = "合并一下"),
        )

        // Short filler-free text skips LLM; text with fillers or length > 3 runs cleanup
        assertTrue(RamblingCleanupPrompt.shouldSkipCleanup("好的"))
        assertFalse(RamblingCleanupPrompt.shouldSkipCleanup("嗯好的"))
        assertFalse(RamblingCleanupPrompt.shouldSkipCleanup("明天下午三点不对四点半开会"))

        // Sanitizer strips accidental <think> blocks, quotes/labels and rejects assistant meta-chatter
        assertEquals(
            "明天下午四点半开会。",
            RamblingCleanupPrompt.sanitizeOutput(
                raw = "嗯明天下午三点不对四点半开会",
                candidate = "<think>ok</think>\n整理结果：“明天下午四点半开会。”",
            ),
        )
        assertEquals(
            "嗯明天下午三点不对四点半开会。",
            RamblingCleanupPrompt.sanitizeOutput(
                raw = "嗯明天下午三点不对四点半开会",
                candidate = "好的，我已经为您整理好了：明天下午四点半开会。",
            ),
        )
        // Strict lexical faithfulness guard: reject off-topic hallucinations (e.g. copied example text!)
        assertEquals(
            "今天晚上我们去吃火锅吧。",
            RamblingCleanupPrompt.sanitizeOutput(
                raw = "今天晚上我们去吃火锅吧",
                candidate = "明天四点半。",
            ),
        )
        assertFalse(RamblingCleanupPrompt.SYSTEM_INSTRUCTION.contains("明天四点半"))
        assertTrue(
            RamblingCleanupPrompt.buildQwenChatMlPrompt("今天天气不错").contains("<think>\n\n</think>\n"),
        )
        assertEquals(
            "今天天气真的非常不错。",
            RamblingCleanupPrompt.ensureMinimalPunctuationFallback("今天天气真的非常不错"),
        )
        assertEquals(
            "我们也能支持多种语言混合对吧？",
            RamblingCleanupPrompt.ensureMinimalPunctuationFallback("我们也能支持多种语言混合对吧"),
        )
    }

    @Test
    fun hapticPolicyRespectsUserToggleAndAutoMutesInDndOrSleepMode() {
        // Normal daytime: interruptionFilter = ALL (1), zenMode = 0 -> enabled when user enables it
        assertTrue(
            HapticPolicy.shouldEmitKeyHaptic(
                userEnabled = true,
                interruptionFilter = android.app.NotificationManager.INTERRUPTION_FILTER_ALL,
                zenMode = 0,
            ),
        )
        assertFalse(
            HapticPolicy.shouldEmitKeyHaptic(
                userEnabled = false,
                interruptionFilter = android.app.NotificationManager.INTERRUPTION_FILTER_ALL,
                zenMode = 0,
            ),
        )

        // DND / Bedtime Sleep Mode (PRIORITY, ALARMS, NONE, or zenMode > 0) -> strictly muted!
        assertFalse(
            HapticPolicy.shouldEmitKeyHaptic(
                userEnabled = true,
                interruptionFilter = android.app.NotificationManager.INTERRUPTION_FILTER_PRIORITY,
                zenMode = 0,
            ),
        )
        assertFalse(
            HapticPolicy.shouldEmitKeyHaptic(
                userEnabled = true,
                interruptionFilter = android.app.NotificationManager.INTERRUPTION_FILTER_NONE,
                zenMode = 0,
            ),
        )
        assertFalse(
            HapticPolicy.shouldEmitKeyHaptic(
                userEnabled = true,
                interruptionFilter = android.app.NotificationManager.INTERRUPTION_FILTER_ALARMS,
                zenMode = 0,
            ),
        )
        assertFalse(
            HapticPolicy.shouldEmitKeyHaptic(
                userEnabled = true,
                interruptionFilter = android.app.NotificationManager.INTERRUPTION_FILTER_ALL,
                zenMode = 1,
            ),
        )
    }

    @Test
    fun voiceRoutingPolicyFallsBackToLocalWhenOfflineOrMissingKey() {
        val audioSettings = VoidInputAndroidSettings(
            voiceMode = VoidInputPrefs.VOICE_MODE_GEMINI_AUDIO,
            voiceGeminiApiKey = "AIza-test-key",
        )
        assertEquals(
            VoiceExecutionRoute.GEMINI_AUDIO_DIRECT,
            VoiceRoutingPolicy.resolveStartRoute(audioSettings, isOnline = true),
        )
        // Offline MUST automatically fall back to local model!
        assertEquals(
            VoiceExecutionRoute.ASR_THEN_LOCAL_LLM,
            VoiceRoutingPolicy.resolveStartRoute(audioSettings, isOnline = false),
        )
        assertEquals(
            "离线 · 本地",
            VoiceRoutingPolicy.badgeLabel(VoiceExecutionRoute.ASR_THEN_LOCAL_LLM, audioSettings, localModelReady = true),
        )

        // Missing API key MUST also fall back cleanly to local model even when online
        val noKeySettings = audioSettings.copy(voiceGeminiApiKey = "")
        assertEquals(
            VoiceExecutionRoute.ASR_THEN_LOCAL_LLM,
            VoiceRoutingPolicy.resolveStartRoute(noKeySettings, isOnline = true),
        )

        val rawOnlySettings = audioSettings.copy(voiceMode = VoidInputPrefs.VOICE_MODE_RAW_ONLY)
        assertEquals(
            VoiceExecutionRoute.ASR_RAW_ONLY,
            VoiceRoutingPolicy.resolveStartRoute(rawOnlySettings, isOnline = true),
        )
    }

    @Test
    fun geminiModelCatalogParsesRanksVoiceModelsAndWavEncoderBuildsValidHeader() {
        val sampleJson = """
            {
              "models": [
                {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
                {"name": "models/gemini-2.5-pro", "displayName": "Gemini 2.5 Pro", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.5-flash-tts", "displayName": "TTS", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.5-flash", "displayName": "Gemini 2.5 Flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.5-flash-lite", "displayName": "Gemini 2.5 Flash-Lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.5-flash-lite", "displayName": "Gemini 3.5 Flash-Lite", "supportedGenerationMethods": ["generateContent"]}
              ]
            }
        """.trimIndent()
        val ranked = GeminiModelCatalog.parseAndRankModels(sampleJson).map { it.id }
        // Excludes embedding & tts-only models; ranks newest flash-lite > older flash-lite > flash > pro
        assertEquals(
            listOf("gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"),
            ranked,
        )

        // Candidate text parser skips `thought: true` parts and concatenates visible answer parts
        val respJson = """
            {
              "candidates": [{
                "content": {
                  "parts": [
                    {"text": "internal thought", "thought": true},
                    {"text": "明天下午四点半开会。"}
                  ]
                }
              }]
            }
        """.trimIndent()
        assertEquals("明天下午四点半开会。", GeminiVoiceClient.parseCandidateText(respJson))

        // WAV encoder wraps 16-bit mono PCM with valid 44-byte RIFF/WAVE header
        val pcm = ByteArray(320)
        val wav = WavEncoder.wrapPcm16MonoToWav(pcm, sampleRate = 16_000)
        assertEquals(44 + 320, wav.size)
        assertEquals("RIFF", String(wav, 0, 4))
        assertEquals("WAVE", String(wav, 8, 4))
        assertEquals("data", String(wav, 36, 4))

        // ADTS 7-byte header builder encodes valid 0xFFF syncword + 16kHz mono AAC-LC frame length
        val adts = AdtsHeaderBuilder.buildHeader(aacFrameBytes = 100, sampleRateHz = 16_000, channels = 1)
        assertEquals(7, adts.size)
        assertEquals(0xFF, adts[0].toInt() and 0xFF)
        assertEquals(0xF9, adts[1].toInt() and 0xFF)
        val decodedLen = ((adts[3].toInt() and 0x03) shl 11) or
            ((adts[4].toInt() and 0xFF) shl 3) or
            ((adts[5].toInt() and 0xE0) ushr 5)
        assertEquals(107, decodedLen)

        // SSE streaming parser extracts non-thought deltas and ignores [DONE] / thoughts
        assertNull(GeminiSseParser.extractTextDelta("data: [DONE]"))
        assertNull(GeminiSseParser.extractTextDelta(""))
        assertEquals(
            "你好，",
            GeminiSseParser.extractTextDelta(
                """data: {"candidates":[{"content":{"parts":[{"text":"思考","thought":true},{"text":"你好，"}]}}]}""",
            ),
        )

        // ThinkingConfig fallback chain: Gemini 3.x Flash falls back MINIMAL -> LOW -> NONE (never jumping straight to HIGH default!)
        assertEquals(
            listOf(
                GeminiVoiceClient.ThinkingConfigMode.LEVEL_MINIMAL,
                GeminiVoiceClient.ThinkingConfigMode.LEVEL_LOW,
                GeminiVoiceClient.ThinkingConfigMode.NONE,
            ),
            GeminiVoiceClient.resolveThinkingConfigFallbackChain("gemini-3.8-flash"),
        )
        assertEquals(
            listOf(
                GeminiVoiceClient.ThinkingConfigMode.LEVEL_LOW,
                GeminiVoiceClient.ThinkingConfigMode.NONE,
            ),
            GeminiVoiceClient.resolveThinkingConfigFallbackChain("gemini-3.1-pro"),
        )
        assertEquals(
            listOf(
                GeminiVoiceClient.ThinkingConfigMode.BUDGET_ZERO,
                GeminiVoiceClient.ThinkingConfigMode.NONE,
            ),
            GeminiVoiceClient.resolveThinkingConfigFallbackChain("gemini-2.5-flash-lite"),
        )

        // VAD SpeechPauseTracker never slices pure silence, and slices cleanly after speech + 850ms pause
        val tracker = SpeechPauseTracker(minChunkMs = 3500L, pauseSilenceMs = 850L)
        repeat(120) {
            assertFalse(tracker.onFrame(40L, 0.08f)) // 4.8s pure silence -> never slices
        }
        // 3.2s of active speech -> still speaking, do not slice
        repeat(80) {
            assertFalse(tracker.onFrame(40L, 0.45f))
        }
        // 880ms silence pause -> triggers background upload slice cleanly
        var sliced = false
        repeat(22) {
            if (tracker.onFrame(40L, 0.09f)) sliced = true
        }
        assertTrue(sliced)
    }

    @Test
    fun forceTouchTrackerImplementsSchmittHysteresisDynamicBaselineAndCalibration() {
        val cal = ForceTouchCalibration(pressDelta = 0.12f, releaseRatio = 0.12f, sensitivityScale = 1.0f)
        val density = 2.4375f

        // 1. Slow posture roll while gliding -> ZERO false PRESS_DOWN!
        val driftTracker = ForceTouchTracker(calibration = cal)
        var tDrift = 0L
        for (i in 0 until 60) {
            val slowMaj = 180f + (32f * i / 59f)
            val slowMin = 125f + (18f * i / 59f)
            val slowP = 2.40f + (0.60f * i / 59f)
            val res = driftTracker.onSample(tDrift, 100f + i * 5f, 100f, slowP, slowMaj, slowMin, density)
            assertEquals(ForceTouchEvent.NONE, res.event)
            assertEquals(ForceTouchState.HOVER, res.state)
            tDrift += 16L
        }

        // 2. Fingertip posture (small resting ellipse 160x110, p=2.2) + genuine press (+0.55 pressure, +750dp² area) -> PRESS_DOWN!
        val tipTracker = ForceTouchTracker(calibration = cal)
        var t = 0L
        var x = 100f
        repeat(15) { // settle >= 220ms
            assertEquals(ForceTouchEvent.NONE, tipTracker.onSample(t, x, 100f, 2.20f, 160f, 110f, density).event)
            t += 16L
            x += 3f
        }
        var tipPressed = false
        repeat(8) {
            val res = tipTracker.onSample(t, x, 100f, 2.78f, 180f, 128f, density)
            if (res.event == ForceTouchEvent.PRESS_DOWN) tipPressed = true
            t += 16L
        }
        assertTrue(tipPressed)
        assertEquals(ForceTouchState.PRESSED, tipTracker.currentState)

        // 2b. Feather-light post-typing graze settling (p=1.65 -> 1.92, maj=145 -> 157: high % but tiny Δp=0.27 & ΔA=340dp²)
        //     MUST NOT false-trigger PRESS_DOWN!
        val grazeTracker = ForceTouchTracker(calibration = cal)
        t = 0L
        x = 100f
        repeat(15) {
            assertEquals(ForceTouchEvent.NONE, grazeTracker.onSample(t, x, 100f, 1.65f, 145f, 105f, density).event)
            t += 16L
            x += 2f
        }
        repeat(8) {
            val res = grazeTracker.onSample(t, x, 100f, 1.92f, 157f, 112f, density)
            assertEquals("Feather-light settling bump must never false-trigger selection", ForceTouchEvent.NONE, res.event)
            assertEquals(ForceTouchState.HOVER, res.state)
            t += 16L
            x += 2f
        }

        // 3. Flat thumb-pad posture ALREADY near Pixel 11 pressure ceiling (p=4.048 saturated!) + 2D area bulge
        //    (210x150 -> 234x168, +1,320dp² area while p stays flat at 4.048) -> saturation fallback fires PRESS_DOWN,
        //    and ONCE PRESSED it LATCHES permanently until finger lift (`reset()`) even if force drops to barely touching!
        val padTracker = ForceTouchTracker(calibration = cal)
        t = 0L
        x = 100f
        repeat(15) {
            assertEquals(ForceTouchEvent.NONE, padTracker.onSample(t, x, 100f, 4.048f, 210f, 150f, density).event)
            t += 16L
            x += 3f
        }
        var padPressed = false
        repeat(8) {
            val res = padTracker.onSample(t, x, 100f, 4.048f, 234f, 168f, density)
            if (res.event == ForceTouchEvent.PRESS_DOWN) padPressed = true
            t += 16L
        }
        assertTrue("Pressure-saturated thumb-pad press must trigger via 2D area expansion", padPressed)
        assertEquals(ForceTouchState.PRESSED, padTracker.currentState)

        // Even lightening drastically while dragging or stopped MUST keep selection latched until reset()!
        for (i in 0 until 20) {
            val res = padTracker.onSample(t, x, 100f, 1.80f, 150f, 105f, density)
            assertEquals(ForceTouchEvent.NONE, res.event)
            assertEquals(ForceTouchState.PRESSED, res.state)
            t += 16L
            x += 6f
        }
        padTracker.reset()
        assertEquals(ForceTouchState.HOVER, padTracker.currentState)

        // 4. Dual-channel agreement rejects single-channel posture tilt (touchMajor jumps +22% while pressure stays flat at 2.50!)
        val tiltTracker = ForceTouchTracker(calibration = cal)
        t = 0L
        x = 100f
        repeat(15) {
            tiltTracker.onSample(t, x, 100f, 2.50f, 180f, 130f, density)
            t += 16L
        }
        repeat(8) {
            val res = tiltTracker.onSample(t, x, 100f, 2.52f, 222f, 130f, density)
            assertEquals("Area-only posture tilt without pressure rise must be rejected", ForceTouchEvent.NONE, res.event)
            t += 16L
        }

        // 5. Calibrator produces reasonable personalized expansion ratios from 3 rounds
        val rounds = listOf(
            ForceTouchTrainingRound(glideNoiseExpand = 0.05f, pressExpandPeak = 0.26f, releaseContractPeak = 0.21f),
            ForceTouchTrainingRound(glideNoiseExpand = 0.06f, pressExpandPeak = 0.28f, releaseContractPeak = 0.22f),
            ForceTouchTrainingRound(glideNoiseExpand = 0.04f, pressExpandPeak = 0.24f, releaseContractPeak = 0.19f),
        )
        val calibrated = ForceTouchCalibrator.computeCalibration(rounds)
        assertEquals(3, calibrated.calibratedSamples)
        assertTrue(calibrated.pressDelta in 0.09f..0.22f)

        // 6. Pixel 11 signal fusion accepts real > 1.0 physical pressure (e.g. 2.76..4.05) + ellipse area
        val lightPixel = ForceTouchSignalFusion.computeFusedForce(2.76f, 187f, 165f, density = 2.44f)
        val firmPixel = ForceTouchSignalFusion.computeFusedForce(4.05f, 270f, 220f, density = 2.44f)
        assertTrue(firmPixel > lightPixel * 1.25f)

        // 7. Slide-distance & 50ms smoothed speed gate: rapid +32% posture-roll expansion WHILE briskly sliding
        //    MUST NOT trigger PRESS_DOWN, whereas stopping and immediately pressing MUST trigger immediately!
        val slideTracker = ForceTouchTracker(calibration = cal)
        t = 0L
        x = 50f
        repeat(15) {
            assertEquals(ForceTouchEvent.NONE, slideTracker.onSample(t, x, 100f, 2.50f, 185f, 128f, density).event)
            t += 16L
            x += 16f // ~6.5dp/frame -> ~410dp/s
        }
        // Sudden surge while still sliding swiftly -> BLOCKED!
        for (i in 1..8) {
            val rollP = 2.50f + (0.85f * i / 8f)
            val rollMaj = 185f + (25f * i / 8f)
            val rollMin = 128f + (22f * i / 8f)
            val res = slideTracker.onSample(t, x, 100f, rollP, rollMaj, rollMin, density)
            assertEquals("Brisk slide posture roll must never false-trigger PRESS_DOWN", ForceTouchEvent.NONE, res.event)
            assertEquals(ForceTouchState.HOVER, res.state)
            t += 16L
            x += 16f
        }
        // Finger slows/stops for 50ms then presses (+20% pressure & +22% 2D area) -> INSTANT PRESS_DOWN!
        repeat(4) {
            slideTracker.onSample(t, x, 100f, 3.00f, 195f, 138f, density)
            t += 16L
            x += 1f
        }
        var stopPressed = false
        repeat(8) {
            val res = slideTracker.onSample(t, x, 100f, 3.65f, 214f, 154f, density)
            if (res.event == ForceTouchEvent.PRESS_DOWN) stopPressed = true
            t += 16L
            x += 1f
        }
        assertTrue("Glide -> stop -> press must trigger PRESS_DOWN promptly", stopPressed)
        assertEquals(ForceTouchState.PRESSED, slideTracker.currentState)
    }

    @Test
    fun trackpadHapticsBypassSleepModeAndTargetCourseTelemetrySerializesCleanly() {
        // 1. Sleep / DND mutes regular typing key clicks, while trackpad haptics STAY ACTIVE!
        assertFalse(
            HapticPolicy.shouldEmitKeyHaptic(
                userEnabled = true,
                interruptionFilter = android.app.NotificationManager.INTERRUPTION_FILTER_PRIORITY,
                zenMode = 1,
            ),
        )
        assertTrue(HapticPolicy.shouldEmitTrackpadHaptic(userEnabled = true))
        assertFalse(HapticPolicy.shouldEmitTrackpadHaptic(userEnabled = false))

        // 2. TargetCourseGenerator yields 5 well-spaced numbered targets inside safe bounds
        val targets = TargetCourseGenerator.generateTargets(count = 5, seed = 42L)
        assertEquals(listOf(1, 2, 3, 4, 5), targets.map { it.number })
        for (t in targets) {
            assertTrue(t.normX in 0.12f..0.88f)
            assertTrue(t.normY in 0.16f..0.84f)
        }
        for (i in targets.indices) {
            for (j in i + 1 until targets.size) {
                val dx = (targets[i].normX - targets[j].normX) * 1.65f
                val dy = targets[i].normY - targets[j].normY
                val dist = kotlin.math.hypot(dx.toDouble(), dy.toDouble())
                assertTrue("Targets ${i + 1} and ${j + 1} too close: $dist", dist >= 0.22)
            }
        }

        // 3. Telemetry round serializes valid JSONL containing raw MotionEvent fields and ground-truth hits
        val round = ForceTouchRoundLog(
            sessionId = "s_test",
            roundNumber = 1,
            mode = "collect",
            timestampEpochMs = 1700000000000L,
            deviceModel = "Google Pixel 11 Pro Fold",
            density = 2.44f,
            canvasWidthDp = 360f,
            canvasHeightDp = 216f,
            targetRadiusDp = 18f,
            targets = targets,
            hits = listOf(TelemetryHitRecord(1, 520L, "tracker", 0.04f, 0.23f)),
            falseTriggers = emptyList(),
            frames = listOf(
                TelemetryFrameRecord(
                    relTimeMs = 520L,
                    eventTimeMs = 9000520L,
                    actionMasked = android.view.MotionEvent.ACTION_MOVE,
                    fingerXDp = 120f,
                    fingerYDp = 64f,
                    cursorNormX = targets[0].normX,
                    cursorNormY = targets[0].normY,
                    activeTargetNumber = 1,
                    inTarget = true,
                    distToTargetDp = 4.2f,
                    phase = "ON_TARGET",
                    pressure = 3.85f,
                    touchMajorPx = 240f,
                    touchMinorPx = 198f,
                    toolMajorPx = 240f,
                    toolMinorPx = 198f,
                    orientation = 0.21f,
                    size = 0.18f,
                    fusedForce = 0.89f,
                    shortWindowDeltaRatio = 0.23f,
                    recentTravelDp = 3.4f,
                    trackerEvent = 1,
                    trackerState = 1,
                ),
            ),
        )
        val tmpFile = java.io.File.createTempFile("voidinput-force-telemetry-", ".jsonl")
        try {
            ForceTouchTelemetryStorage.appendRound(tmpFile, round)
            val summary = ForceTouchTelemetryStorage.readSummary(tmpFile)
            assertEquals(1, summary.rounds)
            assertEquals(1, summary.hits)
            assertEquals(1, summary.frames)
            assertEquals(0, summary.falseTriggers)
            val content = tmpFile.readText()
            assertTrue(content.contains("\"frameSchema\""))
            assertTrue(content.contains("\"mode\":\"collect\""))
        } finally {
            tmpFile.delete()
        }

        // 4. Local correction log JSONL storage appends, enriches openjevMode/device, summarizes, and clears
        val corrFile = java.io.File.createTempFile("voidinput-corrections-", ".jsonl")
        try {
            val raw1 = """{"correctionId":"and_1","ts":1700000001,"scheme":"xiaohe","source":"reselect","channel":"honeycomb","edits":[{"raw":"de","from":"的","to":"得"}]}"""
            val raw2 = """{"correctionId":"and_2","ts":1700000002,"scheme":"xiaohe","source":"reselect","channel":"force_reconvert_en","edits":[{"raw":"name","from":"那么","to":"name"}]}"""
            CorrectionLogStorage.appendEntry(corrFile, raw1, openjevMode = "local", deviceModel = "Pixel 11")
            CorrectionLogStorage.appendEntry(corrFile, raw2, openjevMode = "local", deviceModel = "Pixel 11")
            val sum = CorrectionLogStorage.readSummary(corrFile)
            assertEquals(2, sum.totalEntries)
            assertEquals(1, sum.honeycombCount)
            assertEquals(1, sum.reconvertCount)
            assertEquals(listOf("那么→name", "的→得"), sum.recentEdits)
            assertTrue(corrFile.readText().contains("\"openjevMode\":\"local\""))
            CorrectionLogStorage.clear(corrFile)
            assertEquals(0, CorrectionLogStorage.readSummary(corrFile).totalEntries)
        } finally {
            corrFile.delete()
        }
    }

    @Test
    fun spatialTouchModelJointlyScoresSpaceAndPeriodWithBottomRowKeys() {
        val model = SpatialTouchModel()
        val keyW = 100f
        val keyH = 120f
        val row1 = listOf("q", "w", "e", "r", "t", "y", "u", "i", "o", "p")
        val row2 = listOf("a", "s", "d", "f", "g", "h", "j", "k", "l")
        val row3 = listOf("z", "x", "c", "v", "b", "n", "m")
        row1.forEachIndexed { idx, k ->
            model.updateKeyGeometry(KeyGeometry(k, 50f + idx * keyW, 60f, keyW, keyH))
        }
        row2.forEachIndexed { idx, k ->
            model.updateKeyGeometry(KeyGeometry(k, 100f + idx * keyW, 185f, keyW, keyH))
        }
        row3.forEachIndexed { idx, k ->
            model.updateKeyGeometry(KeyGeometry(k, 200f + idx * keyW, 310f, keyW, keyH))
        }
        // Spacebar spans under c..m (x = 350..850, center = 600, width = 500), Period sits under right of m (x = 890)
        model.updateBoundaryGeometry("space_main", KeyGeometry(" ", 600f, 435f, 500f, keyH))
        model.updateBoundaryGeometry("period", KeyGeometry(".", 890f, 435f, keyW, keyH))

        // 1. Alpha snapshot & findNearestKey remain strictly alpha-only
        assertFalse(model.getKeyGeometriesSnapshot().containsKey(" "))
        assertFalse(model.getKeyGeometriesSnapshot().containsKey("."))
        assertEquals("n", model.findNearestKey(700f, 360f, isSplit = false))

        // 2. Low tap near bottom edge of `n` (centerX=700, bottom=370) includes Space with high likelihood
        val lowNDist = model.classifyTouch(700f, 362f, isSplit = false, includeBoundaryKeys = true)
        assertEquals("n", lowNDist.first().key)
        val spaceCand = lowNDist.firstOrNull { it.key == " " }
        assertNotNull("Expected Space candidate on bottom-edge tap of `n`", spaceCand)
        assertTrue(
            "Space logProb should be close to `n` on shared border: $lowNDist",
            spaceCand!!.logProb - lowNDist.first().logProb >= -1.8,
        )

        // 3. Top-row tap on `q` must NOT include Space or Period
        val qDist = model.classifyTouch(50f, 60f, isSplit = false, includeBoundaryKeys = true)
        assertTrue(qDist.none { it.key == " " || it.key == "." })

        // 4. Bottom-right tap on `m` (centerX=800, centerY=310) includes Period
        val lowMDist = model.classifyTouch(840f, 365f, isSplit = false, includeBoundaryKeys = true)
        assertEquals("m", lowMDist.first().key)
        assertNotNull("Expected Period candidate on bottom-right tap of `m`", lowMDist.firstOrNull { it.key == "." })

        // 5. Top-edge tap on Spacebar right below `n` includes `n` as top alpha neighbor; bottom-center Space does NOT
        val topSpaceDist = model.classifyBoundaryTap(700f, 385f, boundaryKey = " ", isSplit = false)
        assertEquals(" ", topSpaceDist.first().key)
        assertEquals("n", topSpaceDist.getOrNull(1)?.key)

        val centerSpaceDist = model.classifyBoundaryTap(600f, 465f, boundaryKey = " ", isSplit = false)
        assertEquals(listOf(" "), centerSpaceDist.map { it.key })

        // 6. Top-left tap on Period near `m` includes `m`; bottom-right tap on Period returns ONLY `.`
        val topLeftDotDist = model.classifyBoundaryTap(850f, 385f, boundaryKey = ".", isSplit = false)
        assertEquals(".", topLeftDotDist.first().key)
        assertEquals("m", topLeftDotDist.getOrNull(1)?.key)

        val farDotDist = model.classifyBoundaryTap(925f, 470f, boundaryKey = ".", isSplit = false)
        assertEquals(listOf("."), farDotDist.map { it.key })

        // 7. GeminiVoiceClient systemInstruction isolation, Simplified Chinese lock & StreamingPrefixDeduplicator
        val sysInstr = GeminiVoiceClient.buildSystemInstruction("我们正在开发 VoidInput。")
        assertTrue(sysInstr.contains("简体中文"))
        assertTrue(sysInstr.contains("严禁输出任何繁体中文"))
        assertTrue(RamblingCleanupPrompt.SYSTEM_INSTRUCTION.contains("简体中文"))
        assertEquals("Hello World 123", ChineseScriptNormalizer.toSimplified("Hello World 123"))
        assertTrue(sysInstr.contains("<editor_context_reference readonly=\"true\">"))
        assertTrue(sysInstr.contains("我们正在开发 VoidInput。"))
        val payload = GeminiVoiceClient.buildGeneratePayload(
            parts = org.json.JSONArray().put(org.json.JSONObject().put("text", "test")),
            maxOutputTokens = 256,
            thinkingMode = GeminiVoiceClient.ThinkingConfigMode.LEVEL_MINIMAL,
            systemInstruction = sysInstr,
        )
        assertTrue(payload.has("systemInstruction"))

        assertEquals(
            "但是我觉得这样更好。",
            GeminiVoiceClient.stripDuplicatePrefix("今天天气不错，", "今天天气不错，但是我觉得这样更好。"),
        )
        assertEquals(
            "然后明天上线。",
            GeminiVoiceClient.stripDuplicatePrefix("今天开会讨论一下。", "今天开会讨论一下，然后明天上线。"),
        )
        assertEquals(
            "好的没问题。",
            GeminiVoiceClient.stripDuplicatePrefix("完全无关的前文", "好的没问题。"),
        )

        // Streaming dedup: 0-delay passthrough when no echo occurs
        val fastDedup = GeminiVoiceClient.StreamingPrefixDeduplicator("测试一下。")
        assertEquals("你好", fastDedup.onDelta("你好"))
        assertEquals("世界", fastDedup.onDelta("世界"))
        assertEquals("", fastDedup.finish())

        // Streaming dedup: silently strips echoed prefix across multiple SSE chunks
        val echoDedup = GeminiVoiceClient.StreamingPrefixDeduplicator("今天开会讨论一下。")
        assertEquals("", echoDedup.onDelta("今天开会"))
        assertEquals("", echoDedup.onDelta("讨论一下，"))
        assertEquals("另外还有两件事。", echoDedup.onDelta("另外还有两件事。"))
        assertEquals("", echoDedup.finish())

        // Streaming dedup: drops echo-only output completely on finish
        val pureEchoDedup = GeminiVoiceClient.StreamingPrefixDeduplicator("这是原来的句子。")
        assertEquals("", pureEchoDedup.onDelta("这是原来的句子。"))
        assertEquals("", pureEchoDedup.finish())

        // 8. FuzzyPinyinOption CSV round-trip & normalization
        val parsedFuzzy = FuzzyPinyinOption.parseCsv("en_eng,in_ing,invalid_id,z_zh,en_eng")
        assertEquals(setOf("en_eng", "in_ing", "z_zh"), parsedFuzzy)
        assertEquals("z_zh,en_eng,in_ing", FuzzyPinyinOption.toCsv(parsedFuzzy))
        assertEquals(emptySet<String>(), FuzzyPinyinOption.parseCsv(""))

        // 9. Play Store privacy defaults & SecretStore graceful JVM behavior
        val defaultSettings = VoidInputAndroidSettings()
        assertFalse(defaultSettings.logCorrections)
        assertEquals("quanpin", defaultSettings.inputScheme)
        assertEquals("", SecretStore.encrypt("   "))
        assertEquals("", SecretStore.decrypt(""))
        assertEquals("AIzaTestPlain", SecretStore.decrypt("AIzaTestPlain"))

        // 10. Long voice dictation VAD safety & offline transcript chunking
        val longTracker = SpeechPauseTracker(minChunkMs = 2500L, pauseSilenceMs = 550L, maxChunkMs = 400L)
        // Prolonged dead silence (0.08f floor) -> DROP_SILENCE at maxChunkMs (never wastes API call or RAM)
        var lastDecision = SpeechSliceDecision.NONE
        repeat(10) { lastDecision = longTracker.onFrameDecision(40L, 0.08f) }
        assertEquals(SpeechSliceDecision.DROP_SILENCE, lastDecision)
        // Soft continuous speech (0.12f < 0.16f normal threshold) -> EMIT_SPEECH at maxChunkMs (never dropped!)
        repeat(10) { lastDecision = longTracker.onFrameDecision(40L, 0.12f) }
        assertEquals(SpeechSliceDecision.EMIT_SPEECH, lastDecision)

        // Offline long-transcript chunking splits cleanly at punctuation boundaries
        val longRaw = "今天我们来讨论一下长语音输入的问题。第一个问题是后台并发编码容易抢占硬件编码器。第二个问题是轻声说话超过一分钟会截断。第三个问题是屏幕自动锁屏会打断录音。"
        val split = RamblingCleanupPrompt.splitLongTranscript(longRaw, maxChunkChars = 30)
        assertTrue(split.size >= 3)
        assertTrue(split.all { it.length <= 30 })
        assertEquals(longRaw, split.joinToString(""))

        // 11. SymbolInputPolicy: auto-return to ALPHA on non-digits + paired brackets/quotes
        assertFalse(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.SYMBOLS, "2", isLayerHeld = false))
        assertFalse(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.SYMBOLS, "0", isLayerHeld = false))
        assertTrue(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.SYMBOLS, "@", isLayerHeld = false))
        assertTrue(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.SYMBOLS, "(", isLayerHeld = false))
        assertTrue(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.SYMBOLS_EXT, "{", isLayerHeld = false))
        assertFalse(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.SYMBOLS, "@", isLayerHeld = true))
        assertFalse(SymbolInputPolicy.shouldAutoReturnToAlpha(KeyboardLayer.ALPHA, ",", isLayerHeld = false))

        assertEquals(SymbolInputPolicy.PairedSymbol("（", "）"), SymbolInputPolicy.resolvePair("(", true, '说'))
        assertEquals(SymbolInputPolicy.PairedSymbol("(", ")"), SymbolInputPolicy.resolvePair("(", false, 'a'))
        assertEquals(SymbolInputPolicy.PairedSymbol("“", "”"), SymbolInputPolicy.resolvePair("\"", true, '：'))
        assertEquals(SymbolInputPolicy.PairedSymbol("\"", "\""), SymbolInputPolicy.resolvePair("\"", false, '='))
        assertEquals(SymbolInputPolicy.PairedSymbol("《", "》"), SymbolInputPolicy.resolvePair("<", true, '看'))
        assertEquals(SymbolInputPolicy.PairedSymbol("<", ">"), SymbolInputPolicy.resolvePair("<", false, 'T'))
        assertEquals(SymbolInputPolicy.PairedSymbol("[", "]"), SymbolInputPolicy.resolvePair("[", true, '的'))
        assertEquals(SymbolInputPolicy.PairedSymbol("{", "}"), SymbolInputPolicy.resolvePair("{", false, ' '))
        assertEquals(SymbolInputPolicy.PairedSymbol("`", "`"), SymbolInputPolicy.resolvePair("`", false, ' '))
        // Smart apostrophe guard: don't / I'm stays single `'`
        assertNull(SymbolInputPolicy.resolvePair("'", false, 'n'))
        assertEquals(SymbolInputPolicy.PairedSymbol("‘", "’"), SymbolInputPolicy.resolvePair("'", true, '说'))
        assertNull(SymbolInputPolicy.resolvePair(")", true, '字'))
        // Suppress auto-close when cursor sits right before an existing content char (e.g. `|你好`, `|word`, `|5`)
        assertNull(SymbolInputPolicy.resolvePair("\"", true, '说', charAfter = '你'))
        assertNull(SymbolInputPolicy.resolvePair("(", false, ' ', charAfter = 'a'))
        assertNull(SymbolInputPolicy.resolvePair("(", false, ' ', charAfter = '5'))
        assertEquals("“", SymbolInputPolicy.resolveSingleOpening("\"", true, '说'))
        assertEquals("\"", SymbolInputPolicy.resolveSingleOpening("\"", false, ' '))
        // Still auto-close before whitespace, newline, closing delimiter (nested), or sentence punct
        assertEquals(SymbolInputPolicy.PairedSymbol("“", "”"), SymbolInputPolicy.resolvePair("\"", true, '（', charAfter = '）'))
        assertEquals(SymbolInputPolicy.PairedSymbol("（", "）"), SymbolInputPolicy.resolvePair("(", true, '好', charAfter = '。'))
        assertEquals(SymbolInputPolicy.PairedSymbol("(", ")"), SymbolInputPolicy.resolvePair("(", false, 'x', charAfter = ' '))
        assertEquals(SymbolInputPolicy.PairedSymbol("(", ")"), SymbolInputPolicy.resolvePair("(", false, 'x', charAfter = '\n'))
        assertTrue(SymbolInputPolicy.isLikelyChineseContext("他说："))
        assertTrue(SymbolInputPolicy.isLikelyChineseContext(""))
        assertFalse(SymbolInputPolicy.isLikelyChineseContext("const x = "))

        // 12. TrendingHotwordsManager schema validation & 24h sync policy
        val validHotJson = """{"version":1,"updatedAt":"2026-12-25T01:30:00Z","zh":[["ufduqpso","深度求索",9.5]],"en":[["deepseek","DeepSeek",9.8]]}"""
        val parsedHot = TrendingHotwordsManager.parseAndValidatePayload(validHotJson)
        assertNotNull(parsedHot)
        assertEquals(1, parsedHot!!.zhCount)
        assertEquals(1, parsedHot.enCount)
        assertNull(TrendingHotwordsManager.parseAndValidatePayload("""{"version":0,"zh":[],"en":[]}"""))
        assertNull(TrendingHotwordsManager.parseAndValidatePayload("not json"))
        assertTrue(TrendingHotwordsManager.isSyncDue(TrendingHotwordsStatus(), nowMs = 10_000L))
        assertFalse(
            TrendingHotwordsManager.isSyncDue(
                TrendingHotwordsStatus(zhCount = 100, enCount = 50, lastSyncEpochMs = 1_000_000L),
                nowMs = 1_000_000L + 60_000L,
            )
        )
        assertTrue(
            TrendingHotwordsManager.isSyncDue(
                TrendingHotwordsStatus(zhCount = 100, enCount = 50, lastSyncEpochMs = 1_000_000L),
                nowMs = 1_000_000L + TrendingHotwordsManager.SYNC_INTERVAL_MS,
            )
        )

        // 9. HoldGlide ?123 -> slide onto =\< -> Page 2 symbol commit returns to ALPHA; lifting on =\< stays on Page 2
        val holdSm = ModifierHoldStateMachine()
        assertEquals(KeyboardLayer.SYMBOLS, holdSm.onLayerHoldStart(KeyboardLayer.ALPHA, KeyboardLayer.SYMBOLS))
        // Glide onto =\< toggles layer to SYMBOLS_EXT while hold remains active; glide to `{` and lift -> ALPHA
        assertEquals(
            KeyboardLayer.ALPHA,
            holdSm.onLayerHoldEnd(
                currentLayer = KeyboardLayer.SYMBOLS_EXT,
                committedByGlide = true,
                slidOutside = false,
                stayedOnPageToggle = false,
            ),
        )
        // Glide onto =\< and lift right on =\< without selecting a symbol -> stays on SYMBOLS_EXT!
        holdSm.onLayerHoldStart(KeyboardLayer.ALPHA, KeyboardLayer.SYMBOLS)
        assertEquals(
            KeyboardLayer.SYMBOLS_EXT,
            holdSm.onLayerHoldEnd(
                currentLayer = KeyboardLayer.SYMBOLS_EXT,
                committedByGlide = false,
                slidOutside = true,
                stayedOnPageToggle = true,
            ),
        )
    }

    @Test
    fun deleteSelectRendersPixelLockedRedOverlayAndCalibratesScrolledBoldParagraph() {
        // 1. Red/blue range highlight renders in DELETE_SELECT & SELECT (never in CURSOR mode)
        assertTrue(
            TrackpadSelectionHighlightBuilder.shouldRenderEstimatedOverlay(
                mode = TrackpadInteractionMode.DELETE_SELECT,
                hasLiveHostSelection = true,
            ),
        )
        assertTrue(
            TrackpadSelectionHighlightBuilder.shouldRenderEstimatedOverlay(
                mode = TrackpadInteractionMode.SELECT,
                hasLiveHostSelection = true,
            ),
        )
        assertFalse(
            TrackpadSelectionHighlightBuilder.shouldRenderEstimatedOverlay(
                mode = TrackpadInteractionMode.CURSOR,
                hasLiveHostSelection = false,
            ),
        )
        assertTrue(
            TrackpadSelectionHighlightBuilder.shouldRenderEstimatedOverlay(
                mode = TrackpadInteractionMode.DELETE_SELECT,
                hasLiveHostSelection = false,
            ),
        )

        // 2. Scrolled bold/wider-font bulleted multiline document (winStart > 0):
        // Host renders 1.18x wider than uncalibrated Paint across soft-wrapped lines separated by '•'.
        // Signal 1B must calibrate using the 2-line caret paragraph "(cd android && ./gradlew\nassembleD"
        // without absorbing the short '•' line, eliminating multi-line offset drift onto "-schemes"!
        val offscreenPrefix = "这是一段滚出屏幕顶部的很长很长的历史记录文本，用来确保文档已经向下滚动超过窗口上限。\n".repeat(16)
        val line0Text = "shuangpin-schemes.test.ts: 69/69"
        val line1Text = "passed （含小鹤 + 全拼模糊音单"
        val line2Text = "测）。"
        val line3Text = "•"
        val line4Text = "(cd android && ./gradlew"
        val line5Text = "assembleD"
        val visibleText = "$line0Text $line1Text$line2Text\n$line3Text\n$line4Text $line5Text"
        val fullText = offscreenPrefix + visibleText

        fun paintW(ch: String): Float {
            val c = ch[0]
            return when {
                c == '\n' -> 0f
                c.code > 0x7F -> 36f
                c == ' ' -> 10f
                else -> 20f
            }
        }
        val boldFactor = 1.18f
        fun hostLineWidth(s: String): Float = s.sumOf { paintW(it.toString()).toDouble() }.toFloat() * boldFactor

        val leftX = 32f
        val lineH = 52f
        val visibleBounds = listOf(line0Text, line1Text, line2Text, line3Text, line4Text, line5Text).mapIndexed { idx, s ->
            val top = 200f + idx * lineH
            LineBoundsF(leftX, top, leftX + hostLineWidth(s), top + lineH - 4f)
        }
        val caretX = visibleBounds.last().right
        val caretY = visibleBounds.last().centerY

        val layout = TrackpadTextLayoutBuilder.build(
            fullText = fullText,
            caretOffset = fullText.length,
            hasAbsoluteOffsets = true,
            caretWindowX = caretX,
            caretWindowY = caretY,
            lineHeightPx = lineH,
            visibleLineBoundsWindow = visibleBounds,
            viewportLeft = leftX,
            viewportRight = 1040f,
            measureCharWidth = ::paintW,
        )
        assertNotNull(layout)
        val built = layout!!
        assertEquals(6, built.lines.size)

        // Line 5 must be exactly "assembleD", Line 3 must be exactly "•", Line 2 must be "测）。"
        assertEquals(line5Text, fullText.substring(built.lines[5].startOffset, built.lines[5].endOffset))
        assertEquals(line3Text, fullText.substring(built.lines[3].startOffset, built.lines[3].endOffset))
        assertEquals(line2Text, fullText.substring(built.lines[2].startOffset, built.lines[2].endOffset))

        // Hovering over 'h' in "shuangpin-schemes.test.ts: 69/69" must resolve right onto 'h' (<= 1 char tol),
        // NOT 3+ chars earlier on "-schemes"!
        val hLocalIdx = offscreenPrefix.length + line0Text.indexOf("hemes")
        val hTargetX = leftX + hostLineWidth("shuangpin-sc")
        val hover = TrackpadHoverResolver.resolve(
            ptrX = hTargetX,
            ptrY = visibleBounds[0].centerY,
            layout = built,
            density = 3f,
            boundaryOnly = true,
        )
        assertTrue(
            "Expected hover offset near 'h' ($hLocalIdx), got ${hover.targetOffset}",
            kotlin.math.abs(hover.targetOffset - hLocalIdx) <= 1,
        )

        // 3. Pixel-locked red overlay pins top edge to pointer X and bottom edge to anchor X with 0px drift
        val pixelVisual = TrackpadSelectionHighlightBuilder.build(
            layout = built,
            anchorAbs = fullText.length,
            focusAbs = hLocalIdx,
            anchorWindowX = caretX,
            anchorWindowY = caretY,
            focusWindowX = hTargetX,
            focusWindowY = visibleBounds[0].centerY,
        )
        assertEquals(6, pixelVisual.rects.size)
        assertEquals(hTargetX, pixelVisual.rects.first().left, 0.5f)
        assertEquals(caretX, pixelVisual.rects.last().right, 0.5f)
        assertEquals(caretX, pixelVisual.anchorBeamX!!, 0.5f)
    }

    @Test
    fun keyboardThemeDefaultsToSystemDayNightAndEnforcesWcagContrastAcrossPresetsAndCustomColors() {
        // 1. Default theme must follow system Day/Night automatically
        assertEquals(ThemeMode.SYSTEM, KeyboardThemeConfig.DEFAULT.mode)
        assertEquals(KeyboardThemePreset.DEFAULT, KeyboardThemeConfig.DEFAULT.preset)
        val sysDark = KeyboardThemeResolver.resolveArgb(KeyboardThemeConfig.DEFAULT, systemDark = true)
        val sysLight = KeyboardThemeResolver.resolveArgb(KeyboardThemeConfig.DEFAULT, systemDark = false)
        assertTrue(sysDark.isDark)
        assertFalse(sysLight.isDark)
        assertTrue(sysDark.bg != sysLight.bg)

        // 2. Explicit LIGHT / DARK overrides ignore systemDark
        val forcedLight = KeyboardThemeResolver.resolveArgb(
            KeyboardThemeConfig(mode = ThemeMode.LIGHT),
            systemDark = true,
        )
        val forcedDark = KeyboardThemeResolver.resolveArgb(
            KeyboardThemeConfig(mode = ThemeMode.DARK),
            systemDark = false,
        )
        assertFalse(forcedLight.isDark)
        assertTrue(forcedDark.isDark)

        // 3. Every preset in BOTH Light & Dark must satisfy WCAG AA contrast (>= 4.5)
        for (preset in KeyboardThemePreset.entries) {
            for (dark in listOf(true, false)) {
                val pal = KeyboardThemeResolver.resolveArgb(
                    KeyboardThemeConfig(mode = ThemeMode.SYSTEM, preset = preset),
                    systemDark = dark,
                )
                val keyContrast = KeyboardThemeResolver.contrastRatio(pal.keyBg, pal.keyText)
                val accentContrast = KeyboardThemeResolver.contrastRatio(pal.accentBg, pal.accentText)
                assertTrue(
                    "Preset ${preset.id} (dark=$dark) key contrast too low: $keyContrast",
                    keyContrast >= 4.5,
                )
                assertTrue(
                    "Preset ${preset.id} (dark=$dark) accent contrast too low: $accentContrast",
                    accentContrast >= 4.5,
                )
            }
        }

        // 4. Accent override adapts foreground text automatically (bright yellow -> dark text, deep indigo -> light text)
        val brightYellow = KeyboardThemeResolver.parseHexColor("#FACC15")!!
        val deepIndigo = KeyboardThemeResolver.parseHexColor("312e81")!!
        assertEquals("#FACC15", KeyboardThemeResolver.formatHexColor(brightYellow))
        assertEquals("#312E81", KeyboardThemeResolver.formatHexColor(deepIndigo))
        assertNull(KeyboardThemeResolver.parseHexColor("#12345"))
        assertNull(KeyboardThemeResolver.parseHexColor("#GGGGGG"))

        val yellowPal = KeyboardThemeResolver.resolveArgb(
            KeyboardThemeConfig(preset = KeyboardThemePreset.DEFAULT, accentOverrideArgb = brightYellow),
            systemDark = true,
        )
        assertEquals(brightYellow, yellowPal.accentBg)
        assertTrue(KeyboardThemeResolver.relativeLuminance(yellowPal.accentText) < 0.1)

        val indigoPal = KeyboardThemeResolver.resolveArgb(
            KeyboardThemeConfig(preset = KeyboardThemePreset.DEFAULT, accentOverrideArgb = deepIndigo),
            systemDark = false,
        )
        assertEquals(deepIndigo, indigoPal.accentBg)
        assertTrue(KeyboardThemeResolver.relativeLuminance(indigoPal.accentText) > 0.8)

        // 5. Custom bg + keycap automatically computes isDark & high-contrast keyText
        val customLight = KeyboardThemeResolver.resolveArgb(
            KeyboardThemeConfig(
                preset = KeyboardThemePreset.CUSTOM,
                customBgArgb = KeyboardThemeResolver.parseHexColor("#F4EFE8")!!,
                customKeyArgb = KeyboardThemeResolver.parseHexColor("#FFFBF5")!!,
                accentOverrideArgb = KeyboardThemeResolver.parseHexColor("#059669")!!,
            ),
            systemDark = true,
        )
        assertFalse(customLight.isDark)
        assertTrue(KeyboardThemeResolver.contrastRatio(customLight.keyBg, customLight.keyText) >= 10.0)
    }

    @Test
    fun rangeGestureAreaResolverLocksPointerToExactHostSelectionEdgesAndCancelsAtAnchor() {
        val visibleLines = listOf(
            LineBoundsF(32f, 200f, 960f, 248f), // line 0: shuangpin-schemes.test.ts: 69/69
            LineBoundsF(32f, 252f, 820f, 300f), // line 1: passed （含小鹤 + 全拼模糊音单
            LineBoundsF(32f, 304f, 180f, 352f), // line 2: 测）。
            LineBoundsF(32f, 356f, 64f, 404f),  // line 3: •
            LineBoundsF(32f, 408f, 680f, 456f), // line 4: (cd android && ./gradlew
            LineBoundsF(32f, 460f, 320f, 508f), // line 5: assembleD
        )

        // 1. Dragging backward from end of line 5 (320, 484) up to 'h' on line 0 (390, 224)
        val backSpec = RangeGestureAreaResolver.buildSpec(
            anchorScreenX = 320f,
            anchorScreenY = 484f,
            ptrScreenX = 390f,
            ptrScreenY = 224f,
            visibleLinesScreen = visibleLines,
            lineHeightPx = 52f,
            density = 3f,
        )
        assertTrue(backSpec.draggingBackward)
        assertFalse(backSpec.cancelToAnchor)
        assertFalse(backSpec.hitLineEnd)
        assertEquals(224f, backSpec.endArea.centerY, 0.5f)
        // CRITICAL: orderedStartArea must be the EARLIER (top) area so AOSP SelectRangeGesture succeeds!
        assertEquals(backSpec.endArea, backSpec.orderedStartArea)
        assertEquals(backSpec.startArea, backSpec.orderedEndArea)
        assertTrue(backSpec.orderedStartArea.top < backSpec.orderedEndArea.top)
        // Razor-thin hairline biased strictly to the right (interior) of boundary X (390f) when dragging backward
        assertTrue(backSpec.endArea.left > 390f)
        assertEquals(1f, backSpec.endArea.width, 0.05f)
        // Host returned [120, 203] where anchor was 202 (startArea overlapped 1 char right) -> exact focus = 120
        assertEquals(
            120,
            RangeGestureAreaResolver.resolveExactFocus(
                anchorAbs = 202,
                hostLo = 120,
                hostHi = 203,
                spec = backSpec,
                minAbs = 0,
                maxAbs = 300,
            ),
        )

        // 2. Dragging into blank right margin of short line 2 ("测）。", right=180) clamps cleanly inside line 2
        //    and sets hitLineEnd=true so exact focus lands AFTER '。' (hostLo + 1)
        val shortMarginSpec = RangeGestureAreaResolver.buildSpec(
            anchorScreenX = 320f,
            anchorScreenY = 484f,
            ptrScreenX = 640f,
            ptrScreenY = 328f,
            visibleLinesScreen = visibleLines,
            lineHeightPx = 52f,
            density = 3f,
        )
        assertTrue(shortMarginSpec.draggingBackward)
        assertTrue(shortMarginSpec.hitLineEnd)
        assertTrue((shortMarginSpec.endArea.left + shortMarginSpec.endArea.right) * 0.5f <= 180f)
        assertEquals(
            165,
            RangeGestureAreaResolver.resolveExactFocus(
                anchorAbs = 202,
                hostLo = 164,
                hostHi = 202,
                spec = shortMarginSpec,
                minAbs = 0,
                maxAbs = 300,
            ),
        )

        // 3. Sliding back within 6dp of anchor cancels cleanly to anchor (0 chars deleted)
        val cancelSpec = RangeGestureAreaResolver.buildSpec(
            anchorScreenX = 320f,
            anchorScreenY = 484f,
            ptrScreenX = 312f,
            ptrScreenY = 486f,
            visibleLinesScreen = visibleLines,
            lineHeightPx = 52f,
            density = 3f,
        )
        assertTrue(cancelSpec.cancelToAnchor)
        assertEquals(
            202,
            RangeGestureAreaResolver.resolveExactFocus(
                anchorAbs = 202,
                hostLo = 199,
                hostHi = 202,
                spec = cancelSpec,
                minAbs = 0,
                maxAbs = 300,
            ),
        )
    }

    @Test
    fun englishWordVerticalSplitZoneSeparatesUpperIBeamAndLowerWholeWordSelection() {
        val density = 3f
        // Line 0: "测试 eyes on me" (y = 100..150, height = 50px, split at y = 131px)
        // Line 1: "I don't"       (y = 150..200, height = 50px, split at y = 181px)
        fun buildLine(lineIdx: Int, startOff: Int, text: String, top: Float, bottom: Float): TrackedLine {
            val boxes = ArrayList<TrackedCharBox>(text.length)
            var x = 40f
            for (i in text.indices) {
                val ch = text[i]
                val w = when {
                    ch.code > 0x7F -> 50f // CJK Hanzi (~16.7dp)
                    ch == 'i' || ch == 'I' || ch == '\'' -> 12f // narrow Latin (~4dp < 7dp!)
                    ch == ' ' -> 14f
                    else -> 22f // typical narrow Latin (~7.3dp)
                }
                boxes.add(
                    TrackedCharBox(
                        offset = startOff + i,
                        char = ch,
                        left = x,
                        top = top,
                        right = x + w,
                        bottom = bottom,
                        lineIndex = lineIdx,
                        selectableForHoneycomb = TrackpadTextLayoutBuilder.isSelectableForHoneycomb(ch),
                    )
                )
                x += w
            }
            return TrackedLine(
                lineIndex = lineIdx,
                startOffset = startOff,
                endOffset = startOff + text.length,
                left = boxes.first().left,
                top = top,
                right = boxes.last().right,
                bottom = bottom,
                chars = boxes,
            )
        }

        val line0Text = "测试 eyes on me"
        val line1Text = "I don't"
        val line0 = buildLine(0, 0, line0Text, 100f, 150f)
        val line1 = buildLine(1, line0Text.length + 1, line1Text, 150f, 200f)
        val totalLen = line0Text.length + 1 + line1Text.length
        val layout = TrackpadTextLayout(
            lines = listOf(line0, line1),
            caretOffset = totalLen,
            totalTextLength = totalLen,
            hasAbsoluteOffsets = true,
            lineHeightPx = 50f,
            baseOffset = 0,
            editorBoundsWindow = LineBoundsF(32f, 96f, 600f, 210f),
        )

        // 1. CJK Hanzi '测' (offset 0, center x=65, y=120) keeps single-char ON_CHAR with wordBox == null
        val onCjk = TrackpadHoverResolver.resolve(65f, 120f, layout, density)
        assertEquals(TrackpadHoverMode.ON_CHAR, onCjk.mode)
        assertEquals(0, onCjk.targetOffset)
        assertEquals('测', onCjk.charBox?.char)
        assertNull(onCjk.wordBox)

        // 2. Upper ~62% of narrow English word "eyes" (offsets 3..6) -> precise BETWEEN_CHARS I-beam + hintWordBox
        val yChar = line0.chars[4] // 'y' in "eyes"
        val upperEyes = TrackpadHoverResolver.resolve(yChar.left + 3f, 118f, layout, density)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, upperEyes.mode)
        assertEquals(4, upperEyes.targetOffset) // snapped cleanly between 'e' and 'y'
        assertEquals(yChar.left, upperEyes.beamX, 0.01f)
        assertEquals("eyes", upperEyes.hintWordBox?.text)
        assertEquals(3, upperEyes.hintWordBox?.startOffset)
        assertEquals(7, upperEyes.hintWordBox?.endOffset)
        assertNull(upperEyes.wordBox)

        // 3. Lower ~38% (bottom edit bar) of "eyes" -> whole-word ON_CHAR targeting start of "eyes"!
        val lowerEyes = TrackpadHoverResolver.resolve(yChar.centerX, 142f, layout, density, previous = upperEyes)
        assertEquals(TrackpadHoverMode.ON_CHAR, lowerEyes.mode)
        assertEquals(3, lowerEyes.targetOffset)
        assertEquals("eyes", lowerEyes.wordBox?.text)
        assertEquals(line0.chars[3].left, lowerEyes.wordBox!!.left, 0.01f)
        assertEquals(line0.chars[6].right, lowerEyes.wordBox!!.right, 0.01f)

        // 4. Right edge of final narrow word "me" (offsets 11..12) on lower bar STILL selects whole word "me"
        val lastE = line0.chars[12] // 'e' in "me"
        val lowerMeEnd = TrackpadHoverResolver.resolve(lastE.right - 2f, 143f, layout, density)
        assertEquals(TrackpadHoverMode.ON_CHAR, lowerMeEnd.mode)
        assertEquals("me", lowerMeEnd.wordBox?.text)
        assertEquals(11, lowerMeEnd.targetOffset)

        // 5. Same X on upper zone of "me" snaps cleanly to right edge of 'e' (line end I-beam)
        val upperMeEnd = TrackpadHoverResolver.resolve(lastE.right - 2f, 118f, layout, density)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, upperMeEnd.mode)
        assertEquals(13, upperMeEnd.targetOffset)
        assertEquals(lastE.right, upperMeEnd.beamX, 0.01f)

        // 6. Multi-line isolation: just below Line 0's bottom (y=156) is Line 1's upper I-beam, NOT Line 0's word
        val line1First = line1.chars[0] // narrow 4dp 'I'
        val line1Upper = TrackpadHoverResolver.resolve(line1First.centerX, 158f, layout, density, previous = lowerEyes)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, line1Upper.mode)
        assertEquals("I", line1Upper.hintWordBox?.text)

        // 7. Narrow 4dp 'I' and contraction "don't" are BOTH selectable via their lower bar
        val line1LowerI = TrackpadHoverResolver.resolve(line1First.centerX, 190f, layout, density)
        assertEquals(TrackpadHoverMode.ON_CHAR, line1LowerI.mode)
        assertEquals("I", line1LowerI.wordBox?.text)

        val apostrophe = line1.chars[5] // '\'' in "don't"
        val line1LowerDont = TrackpadHoverResolver.resolve(apostrophe.centerX, 192f, layout, density)
        assertEquals(TrackpadHoverMode.ON_CHAR, line1LowerDont.mode)
        assertEquals("don't", line1LowerDont.wordBox?.text)
        assertEquals(line1.chars[2].offset, line1LowerDont.targetOffset)

        // 8. SELECT / DELETE_SELECT boundaryOnly mode MUST ignore bottom bar and stay pure BETWEEN_CHARS
        val rangeMode = TrackpadHoverResolver.resolve(yChar.centerX, 142f, layout, density, boundaryOnly = true)
        assertEquals(TrackpadHoverMode.BETWEEN_CHARS, rangeMode.mode)
        assertNull(rangeMode.wordBox)
    }

    @Test
    fun honeycombPaletteDerivesDirectlyFromActiveKeyboardThemeWithSafeContrast() {
        val amoledDark = KeyboardThemeResolver.resolveArgb(
            KeyboardThemeConfig(mode = ThemeMode.DARK, preset = KeyboardThemePreset.AMOLED),
            systemDark = true,
        )
        val forestDark = KeyboardThemeResolver.resolveArgb(
            KeyboardThemeConfig(mode = ThemeMode.DARK, preset = KeyboardThemePreset.FOREST),
            systemDark = true,
        )
        val sakuraDark = KeyboardThemeResolver.resolveArgb(
            KeyboardThemeConfig(mode = ThemeMode.DARK, preset = KeyboardThemePreset.SAKURA),
            systemDark = true,
        )
        val hcAmoled = KeyboardThemeResolver.deriveHoneycombArgb(amoledDark)
        val hcForest = KeyboardThemeResolver.deriveHoneycombArgb(forestDark)
        val hcSakura = KeyboardThemeResolver.deriveHoneycombArgb(sakuraDark)

        // Distinct themes MUST produce distinct Honeycomb tile surfaces & hover colors
        assertTrue(hcAmoled.primaryFill != hcForest.primaryFill)
        assertTrue(hcForest.primaryFill != hcSakura.primaryFill)
        assertEquals(forestDark.accentBg, hcForest.hoverFill)
        assertEquals(sakuraDark.accentBg, hcSakura.hoverFill)
        // Bright Sakura pink hover fill MUST receive dark contrasting hoverText (not hardcoded white)
        assertEquals(sakuraDark.accentText, hcSakura.hoverText)
        assertTrue(KeyboardThemeResolver.contrastRatio(hcSakura.hoverFill, hcSakura.hoverText) >= 4.5)

        // Verify ALL presets in both Dark and Light modes preserve legible contrast
        for (preset in KeyboardThemePreset.entries) {
            for (dark in listOf(true, false)) {
                val kb = KeyboardThemeResolver.resolveArgb(
                    KeyboardThemeConfig(mode = if (dark) ThemeMode.DARK else ThemeMode.LIGHT, preset = preset),
                    systemDark = dark,
                )
                val hc = KeyboardThemeResolver.deriveHoneycombArgb(kb)
                val opaquePrimary = (0xFF shl 24) or (hc.primaryFill and 0x00FFFFFF)
                val opaqueCenter = (0xFF shl 24) or (hc.centerFill and 0x00FFFFFF)
                assertTrue(
                    "Low primary contrast for $preset dark=$dark",
                    KeyboardThemeResolver.contrastRatio(opaquePrimary, hc.textPrimary) >= 4.5,
                )
                assertTrue(
                    "Low center contrast for $preset dark=$dark",
                    KeyboardThemeResolver.contrastRatio(opaqueCenter, hc.centerText) >= 3.2,
                )
                assertTrue(
                    "Low hover contrast for $preset dark=$dark",
                    KeyboardThemeResolver.contrastRatio(hc.hoverFill, hc.hoverText) >= 4.5,
                )
            }
        }
    }

    @Test
    fun floatingKeyboardResizePinsOppositeCornerAndAllowsNarrowStandaloneWidth() {
        val rootW = 2400f // ~800dp unfolded Pixel Fold at density=3
        val minW = 588f   // 196dp
        val maxW = 2364f
        val topSafe = 120f
        val bottomSafe = 2200f
        val chromeH = 84f // 28dp

        // Start centered-ish standalone floating card: width=1080px, height=684px, left=600px, top=900px
        val startW = 1080f
        val startH = 684f
        val startScale = 0.90f
        val startLeft = 600f
        val startRight = startLeft + startW
        val startTop = 900f
        val startLayout = FloatingKeyboardLayout(
            widthFraction = startW / rootW,
            heightScale = startScale,
            offsetXFraction = startLeft / (rootW - startW),
            offsetYFraction = (startTop - topSafe) / (bottomSafe - topSafe - startH),
        )

        // 1. Dragging Bottom-Right grip (+180px right, +100px down) MUST pin Top-Left (600, 900)!
        val resizedBR = FloatingKeyboardResizer.resizeCompactOppositeCorner(
            startLayout = startLayout,
            startCardWidthPx = startW,
            startCardHeightPx = startH,
            anchorLeftPx = startLeft,
            anchorRightPx = startRight,
            anchorTopPx = startTop,
            totalDxPx = 180f,
            totalDyPx = 100f,
            rootWidthPx = rootW,
            minCardWidthPx = minW,
            maxCardWidthPx = maxW,
            topSafePx = topSafe,
            bottomSafePx = bottomSafe,
            fixedChromeHeightPx = chromeH,
            dragFromRightCorner = true,
        )
        val brW = (rootW * resizedBR.widthFraction).coerceIn(minW, maxW)
        val brLeft = (rootW - brW) * resizedBR.offsetXFraction
        val brPxPerScale = (startH - chromeH) / startScale
        val brH = chromeH + brPxPerScale * resizedBR.heightScale
        val brTop = topSafe + (bottomSafe - topSafe - brH) * resizedBR.offsetYFraction
        assertEquals(startW + 180f, brW, 1.5f)
        assertEquals(startLeft, brLeft, 1.0f) // TOP-LEFT X pinned!
        assertEquals(startTop, brTop, 1.0f)   // TOP-LEFT Y pinned!

        // 2. Dragging Bottom-Left grip (-150px left = wider, -90px up = shorter) MUST pin Top-Right (1680, 900)!
        val resizedBL = FloatingKeyboardResizer.resizeCompactOppositeCorner(
            startLayout = startLayout,
            startCardWidthPx = startW,
            startCardHeightPx = startH,
            anchorLeftPx = startLeft,
            anchorRightPx = startRight,
            anchorTopPx = startTop,
            totalDxPx = -150f,
            totalDyPx = -90f,
            rootWidthPx = rootW,
            minCardWidthPx = minW,
            maxCardWidthPx = maxW,
            topSafePx = topSafe,
            bottomSafePx = bottomSafe,
            fixedChromeHeightPx = chromeH,
            dragFromRightCorner = false,
        )
        val blW = (rootW * resizedBL.widthFraction).coerceIn(minW, maxW)
        val blLeft = (rootW - blW) * resizedBL.offsetXFraction
        val blRight = blLeft + blW
        val blH = chromeH + brPxPerScale * resizedBL.heightScale
        val blTop = topSafe + (bottomSafe - topSafe - blH) * resizedBL.offsetYFraction
        assertEquals(startW + 150f, blW, 1.5f)
        assertEquals(startRight, blRight, 1.0f) // TOP-RIGHT X pinned!
        assertEquals(startTop, blTop, 1.0f)     // TOP-RIGHT Y pinned!

        // 3. Shrinking far inward allows narrowing all the way to ~196dp (widthFraction ~ 0.245, far below old 0.48 floor!)
        val narrowed = FloatingKeyboardResizer.resizeCompactOppositeCorner(
            startLayout = startLayout,
            startCardWidthPx = startW,
            startCardHeightPx = startH,
            anchorLeftPx = startLeft,
            anchorRightPx = startRight,
            anchorTopPx = startTop,
            totalDxPx = -800f,
            totalDyPx = 0f,
            rootWidthPx = rootW,
            minCardWidthPx = minW,
            maxCardWidthPx = maxW,
            topSafePx = topSafe,
            bottomSafePx = bottomSafe,
            fixedChromeHeightPx = chromeH,
            dragFromRightCorner = true,
        )
        assertTrue(
            "Expected standalone floating card to shrink below 0.30 on wide screen, got ${narrowed.widthFraction}",
            narrowed.widthFraction <= 0.26f,
        )

        // 4. Split floating vertical resize also pins top edge!
        val splitStart = FloatingKeyboardLayout.DEFAULT_SPLIT.copy(offsetYFraction = 0.50f)
        val splitStartH = 620f
        val splitTop = topSafe + (bottomSafe - topSafe - splitStartH) * splitStart.offsetYFraction
        val splitResized = FloatingKeyboardResizer.resizeSplitOppositeCorner(
            startLayout = splitStart,
            startHalfHeightPx = splitStartH,
            anchorTopPx = splitTop,
            totalDxTowardCenterPx = 120f,
            totalDyPx = 80f,
            rootWidthPx = rootW,
            topSafePx = topSafe,
            bottomSafePx = bottomSafe,
            fixedChromeHeightPx = chromeH,
        )
        val splitPxPerScale = (splitStartH - chromeH) / splitStart.heightScale
        val splitNewH = chromeH + splitPxPerScale * splitResized.heightScale
        val splitNewTop = topSafe + (bottomSafe - topSafe - splitNewH) * splitResized.offsetYFraction
        assertEquals(splitTop, splitNewTop, 1.0f)
    }
}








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
}

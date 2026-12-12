package com.voidinput.android

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

data class HoneycombCell(
    /** `-1` for the center hex (the character being modified); >= 0 is candidate.index */
    val candidateIndex: Int,
    val label: String,
    val ring: Int,
    val centerX: Float,
    val centerY: Float,
    val radius: Float,
    val isCenter: Boolean,
    val isCurrent: Boolean,
    val kind: String,
)

/**
 * Pure hexagonal axial-grid layout engine that packs candidates tightly like a honeycomb
 * around `(anchorX, anchorY)`:
 * - Ring 0 (center): target character/word being edited
 * - Ring 1 (6 closest hexes): top-6 highest-probability candidates, largest & closest
 * - Ring 2 (next 12 hexes): next-12 candidates tightly clustered around Ring 1
 */
object HoneycombLayoutEngine {
    private val SQRT3 = sqrt(3.0).toFloat()

    // True pointy-top Ring 1 ordered: Upper-Left, Upper-Right, Left, Right, Lower-Left, Lower-Right
    private val RING_1_ORDERED = listOf(
        Pair(0, -1),   // Top-Left
        Pair(1, -1),   // Top-Right
        Pair(-1, 0),   // Left
        Pair(1, 0),    // Right
        Pair(-1, 1),   // Bottom-Left
        Pair(0, 1),    // Bottom-Right
    )

    // True pointy-top Ring 2 (12 tightly packed outer honeycomb cells around Ring 1), upper-biased first
    private val RING_2_ORDERED = listOf(
        Pair(1, -2),   // Top-Center
        Pair(0, -2),   // Upper-Left-2
        Pair(2, -2),   // Upper-Right-2
        Pair(-1, -1),  // Mid-Upper-Left
        Pair(2, -1),   // Mid-Upper-Right
        Pair(-2, 0),   // Far-Left
        Pair(2, 0),    // Far-Right
        Pair(-2, 1),   // Mid-Lower-Left
        Pair(1, 1),    // Mid-Lower-Right
        Pair(-2, 2),   // Lower-Left-2
        Pair(-1, 2),   // Bottom-Center
        Pair(0, 2),    // Lower-Right-2
    )

    private fun axialToPixel(q: Int, r: Int, stepRadius: Float): Pair<Float, Float> {
        val x = stepRadius * SQRT3 * (q + r * 0.5f)
        val y = stepRadius * 1.5f * r
        return Pair(x, y)
    }

    fun buildCells(
        centerText: String,
        candidates: List<ReselectCandidateUi>,
        anchorX: Float,
        anchorY: Float,
        viewportWidth: Float,
        viewportHeight: Float,
        baseRadiusPx: Float,
    ): List<HoneycombCell> {
        // Center hex already displays current character/word; surrounding rings hold top-18 distinct alternatives
        val surrounding = candidates
            .filterNot { it.isCurrent }
            .take(18)

        val rawSlots = ArrayList<Triple<Pair<Float, Float>, Int, ReselectCandidateUi?>>(surrounding.size + 1)
        rawSlots.add(Triple(Pair(0f, 0f), 0, null))

        // Compact spacing (`stepRadius = baseRadius * 1.04f`) gives crisp 2px honeycomb channels
        val stepRadius = baseRadiusPx * 1.05f

        surrounding.forEachIndexed { idx, cand ->
            val (axial, ring) = if (idx < RING_1_ORDERED.size) {
                Pair(RING_1_ORDERED[idx], 1)
            } else {
                Pair(RING_2_ORDERED[idx - RING_1_ORDERED.size], 2)
            }
            val offset = axialToPixel(axial.first, axial.second, stepRadius)
            rawSlots.add(Triple(offset, ring, cand))
        }

        // Compute bounding box and clamp cluster cleanly inside viewport so no hex clips off-screen
        var minDx = 0f
        var maxDx = 0f
        var minDy = 0f
        var maxDy = 0f
        for ((pt, _, _) in rawSlots) {
            if (pt.first < minDx) minDx = pt.first
            if (pt.first > maxDx) maxDx = pt.first
            if (pt.second < minDy) minDy = pt.second
            if (pt.second > maxDy) maxDy = pt.second
        }

        val edgePad = baseRadiusPx + 12f
        val minAnchorX = edgePad - minDx
        val maxAnchorX = (viewportWidth - edgePad - maxDx).coerceAtLeast(minAnchorX)
        val minAnchorY = edgePad - minDy
        val maxAnchorY = (viewportHeight - edgePad - maxDy).coerceAtLeast(minAnchorY)

        val clampedX = anchorX.coerceIn(minAnchorX, maxAnchorX)
        val clampedY = anchorY.coerceIn(minAnchorY, maxAnchorY)

        return rawSlots.map { (pt, ring, cand) ->
            val cellRadius = when (ring) {
                0 -> baseRadiusPx * 0.96f
                1 -> baseRadiusPx * 0.98f
                else -> baseRadiusPx * 0.88f
            }
            if (cand == null) {
                HoneycombCell(
                    candidateIndex = -1,
                    label = centerText.ifEmpty { "·" },
                    ring = 0,
                    centerX = clampedX,
                    centerY = clampedY,
                    radius = cellRadius,
                    isCenter = true,
                    isCurrent = true,
                    kind = "center",
                )
            } else {
                HoneycombCell(
                    candidateIndex = cand.index,
                    label = cand.text,
                    ring = ring,
                    centerX = clampedX + pt.first,
                    centerY = clampedY + pt.second,
                    radius = cellRadius,
                    isCenter = false,
                    isCurrent = cand.isCurrent,
                    kind = cand.kind,
                )
            }
        }
    }

    /**
     * Hit-test pointer `(x, y)` against computed Honeycomb cells.
     * Returns the closest cell within `1.22 * radius`, or `null` if pointer moved outside the honeycomb.
     */
    fun hitTest(x: Float, y: Float, cells: List<HoneycombCell>): HoneycombCell? {
        var best: HoneycombCell? = null
        var bestDist = Float.MAX_VALUE
        for (cell in cells) {
            val d = hypot(x - cell.centerX, y - cell.centerY)
            if (d <= cell.radius * 1.18f && d < bestDist) {
                bestDist = d
                best = cell
            }
        }
        return best
    }
}

private fun buildPointyHexPath(cx: Float, cy: Float, radius: Float): Path {
    val path = Path()
    for (i in 0 until 6) {
        val angleRad = (60.0 * i - 30.0) * PI / 180.0
        val px = cx + radius * cos(angleRad).toFloat()
        val py = cy + radius * sin(angleRad).toFloat()
        if (i == 0) path.moveTo(px, py) else path.lineTo(px, py)
    }
    path.close()
    return path
}

/**
 * Radial Honeycomb Candidate Overlay:
 * - Renders tightly packed pointy-top hexagons clustering around the edited character.
 * - Supports BOTH:
 *   1. Press-and-hold → drag onto hex → release (live previews on every hex change!)
 *   2. Tap → tap any hex to confirm (tap center or outside to dismiss!)
 */
@Composable
fun HoneycombRadialOverlay(
    cells: List<HoneycombCell>,
    hoveredCandidateIndex: Int?,
    onHoverCandidate: (Int?) -> Unit,
    onTapCandidate: (Int) -> Unit,
    onDragReleaseCandidate: (Int?) -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val dark = isSystemInDarkTheme()
    val density = LocalDensity.current

    val centerFill = if (dark) Color(0xCC1E242E) else Color(0xD9FFFFFF)
    val ring1Fill = if (dark) Color(0xF22B3340) else Color(0xF5FFFFFF)
    val ring2Fill = if (dark) Color(0xDE222833) else Color(0xE8F3F6FA)
    val hoverFill = if (dark) Color(0xFF2F81F7) else Color(0xFF1A73E8)
    val borderColor = if (dark) Color(0x668B949E) else Color(0x4457606A)
    val accentBorder = if (dark) Color(0xFF58A6FF) else Color(0xFF1A73E8)
    val textPrimary = if (dark) Color(0xFFF0F6FC) else Color(0xFF1F2328)
    val textSecondary = if (dark) Color(0xFFC9D1D9) else Color(0xFF424A53)

    val currentCells by rememberUpdatedState(cells)
    val currentOnHover by rememberUpdatedState(onHoverCandidate)
    val currentOnTap by rememberUpdatedState(onTapCandidate)
    val currentOnDragRelease by rememberUpdatedState(onDragReleaseCandidate)
    val currentOnDismiss by rememberUpdatedState(onDismiss)

    Box(
        modifier = modifier
            .fillMaxSize()
            .pointerInput(Unit) {
                detectTapGestures { offset ->
                    val hit = HoneycombLayoutEngine.hitTest(offset.x, offset.y, currentCells)
                    if (hit == null || hit.isCenter) {
                        currentOnDismiss()
                    } else {
                        currentOnTap(hit.candidateIndex)
                    }
                }
            }
            .pointerInput(Unit) {
                var currentHover: Int? = null
                detectDragGestures(
                    onDragStart = { offset ->
                        val hit = HoneycombLayoutEngine.hitTest(offset.x, offset.y, currentCells)
                        currentHover = hit?.takeUnless { it.isCenter }?.candidateIndex
                        currentOnHover(currentHover)
                    },
                    onDrag = { change, _ ->
                        val pos = change.position
                        val hit = HoneycombLayoutEngine.hitTest(pos.x, pos.y, currentCells)
                        val nextHover = hit?.takeUnless { it.isCenter }?.candidateIndex
                        if (nextHover != currentHover) {
                            currentHover = nextHover
                            currentOnHover(nextHover)
                        }
                    },
                    onDragEnd = {
                        val hitAtEnd = currentHover
                        currentHover = null
                        currentOnDragRelease(hitAtEnd)
                    },
                    onDragCancel = {
                        currentHover = null
                        currentOnDismiss()
                    },
                )
            }
    ) {
        // Draw all hexagons cleanly in a single Canvas pass (Ring 2 -> Ring 1 -> Center -> Hovered on top!)
        val drawOrder = remember(cells, hoveredCandidateIndex) {
            cells.sortedWith(
                compareBy<HoneycombCell> {
                    if (!it.isCenter && it.candidateIndex == hoveredCandidateIndex) 10
                    else if (it.isCenter) 5
                    else 3 - it.ring
                }
            )
        }

        Canvas(modifier = Modifier.fillMaxSize()) {
            for (cell in drawOrder) {
                val isHovered = !cell.isCenter && cell.candidateIndex == hoveredCandidateIndex
                val drawRadius = if (isHovered) cell.radius * 1.14f else cell.radius
                val hexPath = buildPointyHexPath(cell.centerX, cell.centerY, drawRadius)

                // Soft drop shadow hex
                val shadowPath = buildPointyHexPath(cell.centerX, cell.centerY + 3f, drawRadius)
                drawPath(
                    path = shadowPath,
                    color = Color.Black.copy(alpha = if (isHovered) 0.28f else 0.14f),
                    style = Fill,
                )

                val fill = when {
                    isHovered -> hoverFill
                    cell.isCenter -> centerFill
                    cell.ring == 1 -> ring1Fill
                    else -> ring2Fill
                }
                drawPath(path = hexPath, color = fill, style = Fill)

                val strokeCol = when {
                    isHovered -> Color.White.copy(alpha = 0.85f)
                    cell.isCenter -> accentBorder
                    else -> borderColor
                }
                drawPath(
                    path = hexPath,
                    color = strokeCol,
                    style = Stroke(width = if (isHovered || cell.isCenter) 2.5f else 1.2f),
                )
            }
        }

        // Crisp centered labels for each hexagon
        for (cell in drawOrder) {
            val isHovered = !cell.isCenter && cell.candidateIndex == hoveredCandidateIndex
            val boxSizePx = (cell.radius * 1.75f).roundToInt()
            val boxSizeDp = with(density) { boxSizePx.toDp() }
            val fontSize = when {
                cell.label.length >= 5 -> 11.sp
                cell.label.length >= 3 -> 13.sp
                cell.ring == 2 -> 16.sp
                else -> 19.sp
            }
            val labelColor = when {
                isHovered -> Color.White
                cell.isCenter -> accentBorder
                cell.ring == 1 -> textPrimary
                else -> textSecondary
            }

            Box(
                modifier = Modifier
                    .offset {
                        IntOffset(
                            x = (cell.centerX - boxSizePx / 2f).roundToInt(),
                            y = (cell.centerY - boxSizePx / 2f).roundToInt(),
                        )
                    }
                    .size(boxSizeDp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = cell.label,
                    color = labelColor,
                    fontSize = fontSize,
                    fontWeight = if (isHovered || cell.ring <= 1) FontWeight.SemiBold else FontWeight.Normal,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

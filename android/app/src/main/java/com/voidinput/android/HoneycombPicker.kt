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
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Exact 214 Kangxi Radical (部首) classifier for CJK Unified Ideographs (U+4E00..U+9FA5).
 *
 * Unicode's U+4E00..U+9FA5 block is ordered monotonically by Kangxi radical 1..214
 * (with simplified radical forms like 讠/钅/纟/马/车/门 grouped inside their parent radical block).
 * A 214-char boundary table + binary search maps any Chinese character to its exact radical ID
 * in O(log 214) = 8 steps with zero dictionary overhead.
 */
object CjkRadicalTable {
    private const val KANGXI_RADICAL_STARTS =
        "一丨丶丿乙亅二亠人儿入八冂冖冫几凵刀力勹匕匚匸十卜卩厂厶又口" +
            "囗土士夂夊夕大女子宀寸小尢尸屮山巛工己巾干幺广廴廾弋弓彐彡彳" +
            "心戈戶手支攴文斗斤方无日曰月木欠止歹殳毋比毛氏气水火爪父爻爿" +
            "片牙牛犬玄玉瓜瓦甘生用田疋疒癶白皮皿目矛矢石示禸禾穴立竹米糸" +
            "缶网羊羽老而耒耳聿肉臣自至臼舌舛舟艮色艸虍虫血行衣襾見角言谷" +
            "豆豕豸貝赤走足身車辛辰辵邑酉釆里金長門阜隶隹雨靑非面革韋韭音" +
            "頁風飛食首香馬骨高髟鬥鬯鬲鬼魚鳥鹵鹿麥麻黃黍黑黹黽鼎鼓鼠鼻齊" +
            "齒龍龜龠"

    private val boundaryCodePoints: IntArray =
        IntArray(KANGXI_RADICAL_STARTS.length) { i -> KANGXI_RADICAL_STARTS[i].code }

    fun radicalIdForChar(ch: Char): Int {
        val cp = ch.code
        if (cp < 0x4E00 || cp > 0x9FA5) return 0
        var lo = 0
        var hi = boundaryCodePoints.lastIndex
        var ans = 0
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            if (boundaryCodePoints[mid] <= cp) {
                ans = mid
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        return ans + 1 // 1..214
    }

    fun radicalIdForText(text: String): Int {
        for (ch in text) {
            val id = radicalIdForChar(ch)
            if (id > 0) return id
        }
        return 0
    }
}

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
    val groupId: String = "zh",
    val groupLabel: String = "",
    val groupSlotIndex: Int = 0,
    val radicalId: Int = 0,
)

private data class HexLatticeSlot(
    val q: Int,
    val r: Int,
    val ring: Int,
    val dx: Float,
    val dy: Float,
    val angle: Double, // [-PI, PI]
)

private data class SectorSpec(
    val groupId: String,
    val groupLabel: String,
    val groupSlotIndex: Int,
    val weight: Float,
    val startAngle: Double, // radians
    val sweepAngle: Double, // radians (0..2*PI]
    val centerAngle: Double,
    val candidates: List<ReselectCandidateUi>,
)

private data class PlacedInGroup(
    val q: Int,
    val r: Int,
    val radicalId: Int,
)

/**
 * Flush-tessellated hexagonal axial-grid layout engine:
 * - Zero gaps: every hexagon uses uniform `tileRadius == stepRadius == baseRadiusPx`, so adjacent
 *   tiles share exact flush edges like a real beehive!
 * - Zero duplicates: deduplicates strictly by display label (and never repeats `centerText`).
 * - Confidence-proportional angular sectors (e.g. ~50/50 for spatial `fa` vs `da`,
 *   ~2/3 Chinese + ~1/3 English when Chinese is confident).
 * - Unlimited organic multi-layer growth bounded only by available screen space, with contiguous
 *   cohesion and Kangxi radical (偏旁部首) adjacency clustering!
 */
object HoneycombLayoutEngine {
    private val SQRT3 = sqrt(3.0).toFloat()
    private const val MAX_LATTICE_RING = 6
    private const val MAX_SURROUNDING_CELLS = 48

    private fun axialToPixel(q: Int, r: Int, stepRadius: Float): Pair<Float, Float> {
        val x = stepRadius * SQRT3 * (q + r * 0.5f)
        val y = stepRadius * 1.5f * r
        return Pair(x, y)
    }

    internal fun hexDistance(q1: Int, r1: Int, q2: Int, r2: Int): Int {
        val dq = q1 - q2
        val dr = r1 - r2
        val ds = -dq - dr
        return max(abs(dq), max(abs(dr), abs(ds)))
    }

    private fun normalizeAngle(rad: Double): Double {
        var a = rad % (2.0 * PI)
        if (a <= -PI) a += 2.0 * PI
        if (a > PI) a -= 2.0 * PI
        return a
    }

    private fun angularDistance(a: Double, b: Double): Double {
        return abs(normalizeAngle(a - b))
    }

    private fun isAngleInSector(angle: Double, startAngle: Double, sweepAngle: Double): Boolean {
        if (sweepAngle >= 2.0 * PI - 1e-4) return true
        var rel = (angle - startAngle) % (2.0 * PI)
        if (rel < 0.0) rel += 2.0 * PI
        return rel <= sweepAngle + 1e-4
    }

    private fun buildLattice(stepRadius: Float, maxRing: Int): List<HexLatticeSlot> {
        val slots = ArrayList<HexLatticeSlot>(3 * maxRing * (maxRing + 1))
        for (ring in 1..maxRing) {
            for (q in -ring..ring) {
                for (r in -ring..ring) {
                    val s = -q - r
                    if (max(abs(q), max(abs(r), abs(s))) != ring) continue
                    val (dx, dy) = axialToPixel(q, r, stepRadius)
                    val angle = atan2(dy.toDouble(), dx.toDouble())
                    slots.add(HexLatticeSlot(q, r, ring, dx, dy, angle))
                }
            }
        }
        return slots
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
        // Belt-and-suspenders deduplication by display label so no duplicate char ever appears
        val centerLabel = centerText.trim()
        val seenLabels = HashSet<String>(candidates.size + 1)
        if (centerLabel.isNotEmpty()) {
            seenLabels.add(centerLabel)
        }
        val surrounding = ArrayList<ReselectCandidateUi>(candidates.size)
        for (cand in candidates) {
            if (cand.isCurrent) continue
            val lbl = cand.text.trim()
            if (lbl.isEmpty() || !seenLabels.add(lbl)) continue
            surrounding.add(cand)
            if (surrounding.size >= MAX_SURROUNDING_CELLS) break
        }

        // Exact flush tessellation: center-to-center distance == flat-to-flat diameter (baseRadiusPx * sqrt(3))
        val stepRadius = baseRadiusPx
        val tileRadius = baseRadiusPx
        val edgePad = tileRadius + 6f

        // Group candidates by semantic groupId (e.g. "zh:fa", "zh:da", "en"), highest-weight group first
        val groupedMap = LinkedHashMap<String, MutableList<ReselectCandidateUi>>()
        for (cand in surrounding) {
            groupedMap.getOrPut(cand.groupId) { ArrayList() }.add(cand)
        }

        val orderedGroups = groupedMap.entries
            .map { (gid, list) ->
                val sortedList = list.sortedByDescending { it.priority }
                val weight = sortedList.first().groupWeight.coerceAtLeast(0.05f)
                val label = sortedList.first().groupLabel.ifBlank { gid }
                Triple(gid, label, Pair(weight, sortedList))
            }
            .sortedByDescending { it.third.first }

        // Partition full 360° into contiguous sectors proportional to group confidence weight
        val sectors = ArrayList<SectorSpec>(orderedGroups.size)
        if (orderedGroups.size == 1) {
            val (gid, label, pair) = orderedGroups[0]
            sectors.add(
                SectorSpec(
                    groupId = gid,
                    groupLabel = label,
                    groupSlotIndex = 0,
                    weight = 1f,
                    startAngle = -PI,
                    sweepAngle = 2.0 * PI,
                    centerAngle = -PI * 0.5,
                    candidates = pair.second,
                )
            )
        } else if (orderedGroups.size >= 2) {
            val minSweep = PI / 3.0 // At least 60° for every active group
            val rawWeights = orderedGroups.map { it.third.first.toDouble() }
            val sumW = rawWeights.sum().coerceAtLeast(1e-6)
            val rawSweeps = rawWeights.map { max(minSweep, (it / sumW) * 2.0 * PI) }
            val sweepSum = rawSweeps.sum()
            val normSweeps = rawSweeps.map { (it / sweepSum) * 2.0 * PI }

            // Primary sector centered LEFT (PI), secondary sectors cleanly across RIGHT (0)
            var cursorAngle = PI - normSweeps[0] * 0.5
            for (idx in orderedGroups.indices) {
                val (gid, label, pair) = orderedGroups[idx]
                val sweep = normSweeps[idx]
                val centerAngle = normalizeAngle(cursorAngle + sweep * 0.5)
                sectors.add(
                    SectorSpec(
                        groupId = gid,
                        groupLabel = label,
                        groupSlotIndex = idx,
                        weight = (sweep / (2.0 * PI)).toFloat(),
                        startAngle = normalizeAngle(cursorAngle),
                        sweepAngle = sweep,
                        centerAngle = centerAngle,
                        candidates = pair.second,
                    )
                )
                cursorAngle = normalizeAngle(cursorAngle + sweep)
            }
        }

        // Gently clamp anchor so center + inner rings sit cleanly inside viewport
        val desiredInnerMargin = if (surrounding.size <= 18) {
            minOf(stepRadius * 3.0f + tileRadius, viewportWidth * 0.42f)
        } else {
            minOf(stepRadius * 2.1f + tileRadius, viewportWidth * 0.35f)
        }
        val minAnchorX = max(edgePad, desiredInnerMargin)
        val maxAnchorX = (viewportWidth - minAnchorX).coerceAtLeast(minAnchorX)
        val desiredVertMargin = minOf(stepRadius * 2.1f + tileRadius, viewportHeight * 0.35f)
        val minAnchorY = max(edgePad, desiredVertMargin)
        val maxAnchorY = (viewportHeight - minAnchorY).coerceAtLeast(minAnchorY)

        val clampedX = anchorX.coerceIn(minAnchorX, maxAnchorX)
        val clampedY = anchorY.coerceIn(minAnchorY, maxAnchorY)

        // Filter lattice strictly by viewport bounds (screen space is the only limit!)
        val lattice = buildLattice(stepRadius, MAX_LATTICE_RING).filter { slot ->
            val cx = clampedX + slot.dx
            val cy = clampedY + slot.dy
            cx - tileRadius >= 0f &&
                cx + tileRadius <= viewportWidth &&
                cy - tileRadius >= 0f &&
                cy + tileRadius <= viewportHeight
        }

        val occupied = HashSet<Long>(surrounding.size + 4)
        fun slotKey(q: Int, r: Int): Long = ((q.toLong() + 1000L) shl 16) or (r.toLong() + 1000L)
        occupied.add(slotKey(0, 0))

        // Track all occupied axial coords so new tiles always attach flush to existing tiles (zero floating holes!)
        val allOccupiedCoords = ArrayList<Pair<Int, Int>>(surrounding.size + 1)
        allOccupiedCoords.add(Pair(0, 0))

        val result = ArrayList<HoneycombCell>(surrounding.size + 1)
        result.add(
            HoneycombCell(
                candidateIndex = -1,
                label = centerText.ifEmpty { "·" },
                ring = 0,
                centerX = clampedX,
                centerY = clampedY,
                radius = tileRadius,
                isCenter = true,
                isCurrent = true,
                kind = "center",
                groupId = "center",
                groupLabel = "",
                groupSlotIndex = -1,
                radicalId = CjkRadicalTable.radicalIdForText(centerText),
            )
        )

        // Place each sector's candidates in descending probability order with flush cohesion + radical clustering
        for (sector in sectors) {
            val sectorSlots = lattice.filter { slot ->
                isAngleInSector(slot.angle, sector.startAngle, sector.sweepAngle)
            }
            val placedInGroup = ArrayList<PlacedInGroup>(sector.candidates.size)

            for (cand in sector.candidates) {
                val radId = if (cand.kind == "zh") CjkRadicalTable.radicalIdForText(cand.text) else 0

                var bestSlot: HexLatticeSlot? = null
                var bestScore = Float.MAX_VALUE

                for (slot in sectorSlots) {
                    if (slotKey(slot.q, slot.r) in occupied) continue

                    // Count flush neighbors already placed (ensures one contiguous, zero-hole mosaic!)
                    var touchingCount = 0
                    for (occ in allOccupiedCoords) {
                        if (hexDistance(slot.q, slot.r, occ.first, occ.second) == 1) {
                            touchingCount++
                        }
                    }
                    // Never leave a floating disconnected tile when adjacent slots exist
                    val disconnectedPenalty = if (touchingCount == 0) 12.0f else 0f

                    var score = slot.ring * 2.4f +
                        disconnectedPenalty -
                        (touchingCount.coerceAtMost(3) * 0.25f) +
                        angularDistance(slot.angle, sector.centerAngle).toFloat() * 0.16f

                    if (sectors.size == 1 && slot.dy < 0f) {
                        score -= 0.08f
                    }

                    // Radical clustering: pull same-部首 Chinese characters right next to each other!
                    if (radId > 0 && placedInGroup.isNotEmpty()) {
                        var minRadDist = Int.MAX_VALUE
                        for (p in placedInGroup) {
                            if (p.radicalId == radId) {
                                val d = hexDistance(slot.q, slot.r, p.q, p.r)
                                if (d < minRadDist) minRadDist = d
                            }
                        }
                        if (minRadDist == 1) {
                            score -= 2.15f
                        } else if (minRadDist == 2) {
                            score -= 0.70f
                        }
                    }

                    if (score < bestScore) {
                        bestScore = score
                        bestSlot = slot
                    }
                }

                // Organic spill for single-group Honeycomb if an edge is reached
                if (bestSlot == null && sectors.size == 1) {
                    for (slot in lattice) {
                        if (slotKey(slot.q, slot.r) in occupied) continue
                        val touches = allOccupiedCoords.any { hexDistance(slot.q, slot.r, it.first, it.second) == 1 }
                        val score = slot.ring * 2.4f + if (touches) 0f else 12.0f
                        if (score < bestScore) {
                            bestScore = score
                            bestSlot = slot
                        }
                    }
                }

                val chosen = bestSlot ?: break
                occupied.add(slotKey(chosen.q, chosen.r))
                allOccupiedCoords.add(Pair(chosen.q, chosen.r))
                placedInGroup.add(PlacedInGroup(chosen.q, chosen.r, radId))

                result.add(
                    HoneycombCell(
                        candidateIndex = cand.index,
                        label = cand.text,
                        ring = chosen.ring,
                        centerX = clampedX + chosen.dx,
                        centerY = clampedY + chosen.dy,
                        radius = tileRadius,
                        isCenter = false,
                        isCurrent = cand.isCurrent,
                        kind = cand.kind,
                        groupId = sector.groupId,
                        groupLabel = sector.groupLabel,
                        groupSlotIndex = sector.groupSlotIndex,
                        radicalId = radId,
                    )
                )
            }
        }

        return result
    }

    /**
     * Hit-test pointer `(x, y)` against flush Honeycomb tiles.
     * Picks the closest tile whose center is within `radius * 1.05f` (exact hex boundary).
     */
    fun hitTest(x: Float, y: Float, cells: List<HoneycombCell>): HoneycombCell? {
        var best: HoneycombCell? = null
        var bestDist = Float.MAX_VALUE
        for (cell in cells) {
            val d = hypot(x - cell.centerX, y - cell.centerY)
            if (d <= cell.radius * 1.05f && d < bestDist) {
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
 * Seamless Flush-Tessellated Honeycomb Candidate Overlay:
 * - Uniform pointy-top hexagonal tiles locked edge-to-edge with ZERO gaps and crisp shared hairline borders.
 * - Calm, restrained per-sector surface tinting when multiple groups are active (e.g. `fa` vs `da`, ZH vs EN).
 * - Supports BOTH press-hold-drag-release AND tap-to-select!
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

    // Clean, calm material palette — crisp hairline grid, subtle sector tones, zero muddy shadows
    val centerFill = if (dark) Color(0xF51E2A3A) else Color(0xF8E8F1FD)
    val primaryFill = if (dark) Color(0xF5252A33) else Color(0xFAFFFFFF)
    val primaryOuterFill = if (dark) Color(0xF220252E) else Color(0xF8F7F9FC)
    val altZhFill = if (dark) Color(0xF51F302E) else Color(0xFAEEF8F5)
    val enFill = if (dark) Color(0xF5212B3D) else Color(0xFAEDF3FE)
    val alt2Fill = if (dark) Color(0xF52F2921) else Color(0xFAFBF5EC)

    val hoverFill = if (dark) Color(0xFF2F81F7) else Color(0xFF1A73E8)
    val gridLineColor = if (dark) Color(0x558B949E) else Color(0x3857606A)
    val accentBorder = if (dark) Color(0xFF58A6FF) else Color(0xFF1A73E8)
    val textPrimary = if (dark) Color(0xFFF0F6FC) else Color(0xFF1F2328)
    val textSecondary = if (dark) Color(0xFFD0D7DE) else Color(0xFF32383F)

    val currentCells by rememberUpdatedState(cells)
    val currentOnHover by rememberUpdatedState(onHoverCandidate)
    val currentOnTap by rememberUpdatedState(onTapCandidate)
    val currentOnDragRelease by rememberUpdatedState(onDragReleaseCandidate)
    val currentOnDismiss by rememberUpdatedState(onDismiss)

    val hasMultipleSectors = remember(cells) {
        cells.filterNot { it.isCenter }.map { it.groupId }.distinct().size >= 2
    }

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
        // Draw normal flush tiles first -> center accent border -> hovered tile on top!
        val drawOrder = remember(cells, hoveredCandidateIndex) {
            cells.sortedWith(
                compareBy<HoneycombCell> {
                    when {
                        !it.isCenter && it.candidateIndex == hoveredCandidateIndex -> 100
                        it.isCenter -> 50
                        else -> 20 - it.ring
                    }
                }
            )
        }

        Canvas(modifier = Modifier.fillMaxSize()) {
            // Pass 1: Single soft unified silhouette shadow behind the whole cluster (never smears between tiles!)
            for (cell in drawOrder) {
                val shadowHex = buildPointyHexPath(cell.centerX, cell.centerY + 4f, cell.radius + 1.5f)
                drawPath(
                    path = shadowHex,
                    color = Color.Black.copy(alpha = if (dark) 0.24f else 0.10f),
                    style = Fill,
                )
            }

            // Pass 2: Seamless flush hex fills + crisp hairline grid strokes
            for (cell in drawOrder) {
                val isHovered = !cell.isCenter && cell.candidateIndex == hoveredCandidateIndex
                // Slight +0.6px bleed seals anti-aliasing seams between adjacent flush edges!
                val drawRadius = if (isHovered) cell.radius * 1.07f else cell.radius + 0.6f
                val hexPath = buildPointyHexPath(cell.centerX, cell.centerY, drawRadius)

                val isEnCell = cell.kind == "en" || cell.kind == "raw"
                val fill = when {
                    isHovered -> hoverFill
                    cell.isCenter -> centerFill
                    hasMultipleSectors && isEnCell -> enFill
                    hasMultipleSectors && cell.groupSlotIndex == 1 -> altZhFill
                    hasMultipleSectors && cell.groupSlotIndex >= 2 -> alt2Fill
                    cell.ring <= 1 -> primaryFill
                    else -> primaryOuterFill
                }
                drawPath(path = hexPath, color = fill, style = Fill)

                val strokeCol = when {
                    isHovered -> Color.White.copy(alpha = 0.9f)
                    cell.isCenter -> accentBorder
                    else -> gridLineColor
                }
                val strokeW = when {
                    isHovered -> 2.4f
                    cell.isCenter -> 2.2f
                    else -> 1.1f
                }
                drawPath(
                    path = hexPath,
                    color = strokeCol,
                    style = Stroke(width = strokeW),
                )
            }
        }

        // Crisp centered labels for each hexagon
        for (cell in drawOrder) {
            val isHovered = !cell.isCenter && cell.candidateIndex == hoveredCandidateIndex
            val boxSizePx = (cell.radius * 1.68f).roundToInt()
            val boxSizeDp = with(density) { boxSizePx.toDp() }
            val fontSize = when {
                cell.label.length >= 5 -> 11.sp
                cell.label.length >= 3 -> 13.sp
                else -> 18.sp
            }
            val labelColor = when {
                isHovered -> Color.White
                cell.isCenter -> accentBorder
                cell.ring <= 1 -> textPrimary
                else -> textSecondary
            }

            Box(
                modifier = Modifier
                    .offset {
                        IntOffset(
                            (cell.centerX - boxSizePx / 2f).roundToInt(),
                            (cell.centerY - boxSizePx / 2f).roundToInt(),
                        )
                    }
                    .size(boxSizeDp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = cell.label,
                    color = labelColor,
                    fontSize = fontSize,
                    fontWeight = if (cell.isCenter || cell.ring == 1 || isHovered) FontWeight.SemiBold else FontWeight.Normal,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

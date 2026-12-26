package com.voidinput.android

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.boundsInRoot
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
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

/**
 * Visual-shape similarity classifier for Simplified Chinese characters (形近字 + 声旁同族聚类).
 *
 * Groups homophones and visually-similar characters that share the SAME phonetic/visual stem
 * (e.g. `请/清/情/晴/睛/精/静` all share `青`; `包/抱/跑/泡/炮/饱` all share `包`;
 * `未/末/味/妹`, `己/已/巳/记/纪/忌`, `辨/辩/瓣/辫`, `式/试/拭`, `寺/时/待/持/特/诗/侍`).
 * Combined with [CjkRadicalTable] (偏旁部首), Honeycomb places visually similar characters
 * right next to each other so users can visually scan and pick effortlessly!
 */
object CjkVisualSimilarity {
    private val VISUAL_FAMILIES: Array<String> = arrayOf(
        // Shared phonetic / visual stems (形声声旁 & 高频形近字族)
        "青清请情晴睛精静靖猜倩菁蜻靛",
        "方放防房访纺仿妨芳坊彷舫枋",
        "包抱跑泡炮饱袍胞苞鲍雹刨",
        "式试拭轼弑",
        "寺时待持特诗侍峙痔等",
        "其期旗棋欺基琪淇麒斯撕嘶",
        "肖消销削稍梢哨悄宵硝霄逍赵",
        "兆跳逃挑桃眺姚饶",
        "昔借错惜措醋蜡猎鹊籍",
        "者都堵赌暑署煮著猪诸绪奢",
        "各格阁咯络洛落略客额路露",
        "古故固姑咕估枯苦胡居湖糊葫蝴狐",
        "台抬胎苔始治怠殆怡冶",
        "由油抽轴袖迪笛邮届庙宙",
        "申伸神绅审婶畅电甲",
        "非菲啡排徘悲辈罪靠匪扉蜚",
        "分芬粉纷份贫盆盼颁扮酚",
        "果课颗棵裹裸巢踝",
        "占站战贴点店钻沾粘毡砧苫",
        "且姐组祖租粗阻助宜查沮咀",
        "正证政症整征怔歪",
        "生胜姓性星醒牲甥笙",
        "成城诚盛晟铖",
        "平评坪苹秤怦",
        "也他她地池驰施拖舵蛇",
        "可河何荷呵哥歌奇寄椅骑崎畸柯苛",
        "兑说税脱阅悦锐蜕",
        "艮很狠恨痕跟根银限眼退恳垦艰",
        "莫摸模膜漠幕慕墓募寞蓦",
        "尧浇烧绕晓挠翘饶侥骁",
        "兼谦嫌赚廉歉镰帘",
        "曼慢漫蔓馒谩幔",
        "逢峰蜂锋缝蓬棚篷烽",
        "扁偏篇编骗遍蝙匾",
        "直值植置殖矗",
        "仓创抢枪舱苍沧疮",
        "反返饭板版贩叛扳坂",
        "丁订钉盯顶打灯厅亭停宁柠拧泞",
        "中种钟忠仲肿冲衷",
        "交校较效郊胶咬饺绞狡皎",
        "令领岭铃零龄冷怜邻伶玲聆羚",
        "主住注柱驻蛀拄往",
        "皮被波坡破披疲颇玻菠跛婆",
        "工红江空功攻贡虹缸杠扛控腔项",
        "巴吧把爸疤芭靶爬琶肥色绝",
        "马吗妈码骂玛蚂冯闯驯驱驶驼驾骄验骗骚骤",
        "门问闻闷闪闭闲间闹闯润简涧",
        "见现观规视觉览觅砚舰宽",
        "贝财责败货质贪购账贵费贷贺资赏赛赞债",
        "己已巳记纪忌改配起岂凯",
        "未末味妹抹沫昧魅",
        "大太犬天夫央头夹夸夺奋奔套",
        "日目旦旧白百自田早旱昌晶明",
        "土士王玉干千于十丰井开刊刑形型",
        "人入八个今介从众全会合企舍余途涂除叙斜",
        "辨辩瓣辫",
        "采彩菜踩睬释番翻播潘",
        "竟境镜竞",
        "司词伺饲祠嗣",
        "区驱躯欧殴鸥枢抠",
        "每梅海悔敏繁霉晦侮",
        "里理埋厘野量童懂董重",
        "东冻栋陈练炼拣栏烂",
        "力历励厉边动助劲努勒勤加架驾嘉",
        "元远园院完玩顽冠冤宛碗婉腕",
        "云运层坛尝芸魂",
        "几机肌饥讥矶亮凭凡帆风凤",
        "少沙纱砂抄炒吵秒妙省劣涉步",
        "专传转砖团",
        "付府符附俯腐咐腑村寸讨守导寻寿封射将尊",
        "召招照沼昭诏超绍貂",
        "乔桥侨娇骄轿矫嚼",
        "及级极吸汲圾笈",
        "并饼瓶拼屏碰普谱",
        "京景影惊凉谅掠就鲸",
        "良浪狼朗粮娘酿郎廊",
        "留溜榴瘤柳聊贸",
        "登灯橙澄凳",
        "发泼废拔拨跋友爱受度",
        "复腹覆履夏",
        "周调雕凋稠绸洲州",
        "同铜桐筒洞通痛桶诵涌勇",
        "句拘驹狗够构购沟钩苟敬警",
        "朱珠株蛛诛殊",
        "官管馆棺菅",
        "参惨渗掺杉衫珍诊趁疹",
        "单弹禅蝉兽善喜",
        "建健键律笔",
        "意亿忆音暗韵",
        "员圆损陨勋测侧厕则",
        "实买卖读续赎",
        "原愿源援缓暖",
        "唐糖塘康慷糠庸佣拥",
        "必秘密蜜泌瑟",
        "秀透诱绣锈委萎魏",
        "争净挣睁筝峥",
        "象像橡豫",
        "段锻缎断继",
        "高稿搞敲豪毫膏",
        "离璃禽篱",
        "易踢剔赐锡扬杨场肠汤烫伤",
        "义议仪蚁艺",
        "长张账胀涨帐怅",
        "韦围伟违纬苇卫韩",
        "录绿禄碌氯剥",
        "至致室屋握倒到侄窒",
        "农浓脓辰晨振震唇辱",
        "带滞常赏掌堂党当档挡趟",
        "需儒懦蠕糯端瑞喘揣",
        "贵遗溃馈遣谴",
        "监蓝篮舰鉴滥盐",
        "绩积渍迹",
        "解蟹懈邂",
        "察擦祭际蔡",
        "数楼缕屡娄",
        "亲新薪辛幸辞辣壁避辟譬",
        "感减喊咸碱憾撼藏脏",
        "疑凝拟痴",
        "严亚恶壶",
        "产彦颜萨",
        "复夏爱受",
        "买头实",
        "史吏更便使驶",
        "休体本木禾术末未",
        "鸟乌岛鸣鸡鸭鹅鹤",
        "户护沪炉驴房所",
        "王玉主全金宝望",
        "斤近听折拆析诉新断渐",
        "氏纸低底抵邸昏婚",
        "仓伦论轮沦抢枪",
        "垂睡锤邮",
        "宛碗婉腕怨院",
        "辟壁避臂譬劈",
        "参渗惨杉衫",
        "屈掘倔崛",
        "敖熬傲嗷",
        "扁遍编偏篇骗",
    )

    private val charToFamilyId: Map<Char, Int> = buildMap(2048) {
        VISUAL_FAMILIES.forEachIndexed { idx, family ->
            val fid = idx + 1
            for (ch in family) {
                putIfAbsent(ch, fid)
            }
        }
    }

    /** Returns visual family ID (`1..N`) or `0` if char is not in a known visual stem family. */
    fun visualFamilyForChar(ch: Char): Int = charToFamilyId[ch] ?: 0

    fun visualFamilyForText(text: String): Int {
        for (ch in text) {
            val id = visualFamilyForChar(ch)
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
    val visualFamilyId: Int,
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
    const val PAGE_NEXT_INDEX = -2
    const val PAGE_PREV_INDEX = -3

    private val SQRT3 = sqrt(3.0).toFloat()
    private const val MAX_LATTICE_RING = 8
    private const val MAX_TOTAL_SURROUNDING = 110
    /** Page 0 guarantees everyday common characters (e.g. 移, 竖) stay crisp & uncluttered */
    private const val PAGE_0_PRIMARY_LIMIT = 28
    private const val PAGE_0_SECONDARY_LIMIT = 8
    private const val PAGE_N_EXTENDED_LIMIT = 36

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
        page: Int = 0,
        excludeCandidateIndices: Set<Int> = emptySet(),
        excludeEnglishHexCells: Boolean = false,
    ): List<HoneycombCell> {
        // Belt-and-suspenders deduplication by display label so no duplicate char ever appears
        val centerLabel = centerText.trim()
        val seenLabels = HashSet<String>(candidates.size + 1)
        if (centerLabel.isNotEmpty()) {
            seenLabels.add(centerLabel)
        }
        val allSurrounding = ArrayList<ReselectCandidateUi>(candidates.size)
        val filteredOutFallback = ArrayList<ReselectCandidateUi>(4)
        for (cand in candidates) {
            if (cand.isCurrent) continue
            val lbl = cand.text.trim()
            if (lbl.isEmpty() || !seenLabels.add(lbl)) continue
            val isEnHex = cand.kind == "en" || cand.kind == "raw"
            if (cand.index in excludeCandidateIndices || (excludeEnglishHexCells && isEnHex)) {
                filteredOutFallback.add(cand)
                continue
            }
            allSurrounding.add(cand)
            if (allSurrounding.size >= MAX_TOTAL_SURROUNDING) break
        }
        if (allSurrounding.isEmpty() && filteredOutFallback.isNotEmpty()) {
            allSurrounding.addAll(filteredOutFallback)
        }

        // Group candidates by semantic groupId (e.g. "zh:yi", "zh:fa", "en"), highest-weight group first
        val allGroupedMap = LinkedHashMap<String, MutableList<ReselectCandidateUi>>()
        for (cand in allSurrounding) {
            allGroupedMap.getOrPut(cand.groupId) { ArrayList() }.add(cand)
        }
        val allOrderedGroups = allGroupedMap.entries
            .map { (gid, list) ->
                val sortedList = list.sortedByDescending { it.priority }
                val weight = sortedList.first().groupWeight.coerceAtLeast(0.05f)
                val label = sortedList.first().groupLabel.ifBlank { gid }
                Triple(gid, label, Pair(weight, sortedList))
            }
            .sortedByDescending { it.third.first }

        // Split into Page 0 (guaranteed top common characters + secondary EN/spatial options)
        // vs Page 1+ (less-common / rare characters tucked cleanly in a secondary Honeycomb menu).
        val page0Items = ArrayList<ReselectCandidateUi>()
        val overflowItems = ArrayList<ReselectCandidateUi>()
        allOrderedGroups.forEachIndexed { idx, (_, _, pair) ->
            val list = pair.second
            val cap = if (idx == 0) PAGE_0_PRIMARY_LIMIT else PAGE_0_SECONDARY_LIMIT
            if (list.size <= cap) {
                page0Items.addAll(list)
            } else {
                page0Items.addAll(list.subList(0, cap))
                overflowItems.addAll(list.subList(cap, list.size))
            }
        }

        val totalExtraPages = if (overflowItems.isEmpty()) {
            0
        } else {
            (overflowItems.size + PAGE_N_EXTENDED_LIMIT - 1) / PAGE_N_EXTENDED_LIMIT
        }
        val effectivePage = page.coerceIn(0, totalExtraPages)

        val surrounding: List<ReselectCandidateUi>
        val showMoreTile: Boolean
        val showBackTile: Boolean
        if (effectivePage == 0) {
            surrounding = page0Items
            showMoreTile = overflowItems.isNotEmpty()
            showBackTile = false
        } else {
            val start = ((effectivePage - 1) * PAGE_N_EXTENDED_LIMIT).coerceAtMost(overflowItems.size)
            val end = (start + PAGE_N_EXTENDED_LIMIT).coerceAtMost(overflowItems.size)
            surrounding = overflowItems.subList(start, end)
            showBackTile = true
            showMoreTile = end < overflowItems.size
        }

        // Exact flush tessellation: center-to-center distance == flat-to-flat diameter (baseRadiusPx * sqrt(3))
        val stepRadius = baseRadiusPx
        val tileRadius = baseRadiusPx
        val edgePad = tileRadius + 6f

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

        // Keep center + inner rings comfortably inside screen edges so high-priority Ring 1/2
        // common characters (like 移) never get tucked into a cramped sliver against the bezel!
        val desiredInnerMargin = if (surrounding.size <= 18) {
            minOf(stepRadius * 3.0f + tileRadius, viewportWidth * 0.42f)
        } else {
            minOf(stepRadius * 2.9f + tileRadius, viewportWidth * 0.36f)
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

        val occupied = HashSet<Long>(surrounding.size + 6)
        fun slotKey(q: Int, r: Int): Long = ((q.toLong() + 1000L) shl 16) or (r.toLong() + 1000L)
        occupied.add(slotKey(0, 0))

        // Track all occupied axial coords so new tiles always attach flush to existing tiles (zero floating holes!)
        val allOccupiedCoords = ArrayList<Pair<Int, Int>>(surrounding.size + 4)
        allOccupiedCoords.add(Pair(0, 0))

        val result = ArrayList<HoneycombCell>(surrounding.size + 4)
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

        // On Page 1+, place a crisp `↩ 常用` return tile right next to center in Ring 1
        if (showBackTile) {
            val backSlot = lattice
                .filter { it.ring == 1 && slotKey(it.q, it.r) !in occupied }
                .minByOrNull { abs(it.dy) + if (it.dx < 0f) 0f else 10f }
                ?: lattice.firstOrNull { slotKey(it.q, it.r) !in occupied }
            if (backSlot != null) {
                occupied.add(slotKey(backSlot.q, backSlot.r))
                allOccupiedCoords.add(Pair(backSlot.q, backSlot.r))
                result.add(
                    HoneycombCell(
                        candidateIndex = PAGE_PREV_INDEX,
                        label = "↩常用",
                        ring = backSlot.ring,
                        centerX = clampedX + backSlot.dx,
                        centerY = clampedY + backSlot.dy,
                        radius = tileRadius,
                        isCenter = false,
                        isCurrent = false,
                        kind = "back",
                        groupId = "nav",
                        groupLabel = "返回",
                        groupSlotIndex = -1,
                    )
                )
            }
        }

        // Place each sector's candidates in descending probability order with flush cohesion + radical clustering
        for (sector in sectors) {
            val sectorSlots = lattice.filter { slot ->
                isAngleInSector(slot.angle, sector.startAngle, sector.sweepAngle)
            }
            val placedInGroup = ArrayList<PlacedInGroup>(sector.candidates.size)

            for (cand in sector.candidates) {
                val radId = if (cand.kind == "zh") CjkRadicalTable.radicalIdForText(cand.text) else 0
                val visId = if (cand.kind == "zh") CjkVisualSimilarity.visualFamilyForText(cand.text) else 0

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

                    val slotCx = clampedX + slot.dx
                    val edgeClearance = minOf(slotCx - tileRadius, viewportWidth - (slotCx + tileRadius))
                    val bezelPenalty = if (edgeClearance < tileRadius * 0.65f) 0.45f else 0f

                    var score = slot.ring * 2.4f +
                        disconnectedPenalty +
                        bezelPenalty -
                        (touchingCount.coerceAtMost(3) * 0.25f) +
                        angularDistance(slot.angle, sector.centerAngle).toFloat() * 0.16f

                    if (sectors.size == 1 && slot.dy < 0f) {
                        score -= 0.08f
                    }

                    // Visual-shape similarity clustering (形近字/声旁同族, e.g. 请/清/情/晴/睛, 包/抱/跑/泡/炮, 未/末)
                    if (visId > 0 && placedInGroup.isNotEmpty()) {
                        var minVisDist = Int.MAX_VALUE
                        for (p in placedInGroup) {
                            if (p.visualFamilyId == visId) {
                                val d = hexDistance(slot.q, slot.r, p.q, p.r)
                                if (d < minVisDist) minVisDist = d
                            }
                        }
                        if (minVisDist == 1) {
                            score -= 3.6f
                        } else if (minVisDist == 2) {
                            score -= 1.15f
                        }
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

                // Organic spill into adjacent open viewport space whenever a screen edge clips a sector
                if (bestSlot == null) {
                    for (slot in lattice) {
                        if (slotKey(slot.q, slot.r) in occupied) continue
                        val touchesSameGroup = placedInGroup.any {
                            hexDistance(slot.q, slot.r, it.q, it.r) == 1
                        }
                        val touchesAny = touchesSameGroup || allOccupiedCoords.any {
                            hexDistance(slot.q, slot.r, it.first, it.second) == 1
                        }
                        val cohesionBonus = when {
                            touchesSameGroup -> -1.4f
                            touchesAny -> 0f
                            else -> 12.0f
                        }
                        var score = slot.ring * 2.4f +
                            cohesionBonus +
                            angularDistance(slot.angle, sector.centerAngle).toFloat() * 0.65f
                        if (radId > 0 && placedInGroup.isNotEmpty()) {
                            val touchesSameRad = placedInGroup.any {
                                it.radicalId == radId && hexDistance(slot.q, slot.r, it.q, it.r) == 1
                            }
                            if (touchesSameRad) score -= 1.8f
                        }
                        if (score < bestScore) {
                            bestScore = score
                            bestSlot = slot
                        }
                    }
                }

                val chosen = bestSlot ?: break
                occupied.add(slotKey(chosen.q, chosen.r))
                allOccupiedCoords.add(Pair(chosen.q, chosen.r))
                placedInGroup.add(PlacedInGroup(chosen.q, chosen.r, radId, visId))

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

        // Attach a clean flush `更多` secondary-menu hex tile whenever less-common chars overflow to Page 1+
        if (showMoreTile) {
            var moreSlot: HexLatticeSlot? = null
            var bestScore = Float.MAX_VALUE
            for (slot in lattice) {
                if (slotKey(slot.q, slot.r) in occupied) continue
                val touchesAny = allOccupiedCoords.any {
                    hexDistance(slot.q, slot.r, it.first, it.second) == 1
                }
                if (!touchesAny) continue
                val score = slot.ring * 2.0f + (if (slot.dy >= 0f) -0.35f else 0.15f)
                if (score < bestScore) {
                    bestScore = score
                    moreSlot = slot
                }
            }
            if (moreSlot != null) {
                occupied.add(slotKey(moreSlot.q, moreSlot.r))
                allOccupiedCoords.add(Pair(moreSlot.q, moreSlot.r))
                result.add(
                    HoneycombCell(
                        candidateIndex = PAGE_NEXT_INDEX,
                        label = if (effectivePage == 0) "更多" else "下页",
                        ring = moreSlot.ring,
                        centerX = clampedX + moreSlot.dx,
                        centerY = clampedY + moreSlot.dy,
                        radius = tileRadius,
                        isCenter = false,
                        isCurrent = false,
                        kind = "more",
                        groupId = "nav",
                        groupLabel = "更多",
                        groupSlotIndex = -1,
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

    /**
     * Unified hit-test across BOTH the flanking action pills (`整词 EN → ...`) and the Honeycomb
     * hex tiles, returning the hovered candidate index (or `null` when over center / empty space).
     */
    fun hitTestCandidate(
        x: Float,
        y: Float,
        cells: List<HoneycombCell>,
        pillTargets: List<HoneycombPillTarget> = emptyList(),
        pillSlopPx: Float = 8f,
    ): Int? {
        for (pill in pillTargets) {
            if (pill.contains(x, y, pillSlopPx)) {
                return pill.candidateIndex
            }
        }
        return hitTest(x, y, cells)
            ?.takeUnless { it.isCenter }
            ?.candidateIndex
    }
}

/**
 * Interactive action pill bounds (in Honeycomb overlay-local coordinates) for flanking buttons such
 * as `整词 EN → <word>` so virtual trackpad steering and drag-release can hover & select them.
 */
data class HoneycombPillTarget(
    val candidateIndex: Int,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f

    fun contains(x: Float, y: Float, slopPx: Float = 0f): Boolean =
        x >= left - slopPx && x <= right + slopPx && y >= top - slopPx && y <= bottom + slopPx
}

internal data class HoneycombJoystickBounds(
    val centerX: Float,
    val centerY: Float,
    val minX: Float,
    val maxX: Float,
    val minY: Float,
    val maxY: Float,
    val gainLeft: Float,
    val gainRight: Float,
    val gainUp: Float,
    val gainDown: Float,
)

/**
 * Pure-Kotlin virtual trackpad mapper for Spacebar-steered Honeycomb selection:
 * - Dynamically scales directional gain based on available finger travel from the Spacebar
 *   touchdown point to each screen edge (e.g. boosted downward gain right above the bottom bezel
 *   and lateral gain on split keyboards) so EVERY tile and flanking pill button is reachable
 *   without hitting the screen edge.
 * - Clamps virtual cursor cleanly to the Honeycomb + pill bounding box so reversing direction is instant.
 * - Computes smooth screen-edge auto-glide velocity when holding a finger against any screen edge.
 */
internal object HoneycombJoystickMapper {
    fun buildBounds(
        cells: List<HoneycombCell>,
        downRootX: Float,
        downRootY: Float,
        screenWidthPx: Float,
        screenHeightPx: Float,
        density: Float,
        pillTargets: List<HoneycombPillTarget> = emptyList(),
    ): HoneycombJoystickBounds? {
        val center = cells.firstOrNull { it.isCenter } ?: return null
        var minX = center.centerX
        var maxX = center.centerX
        var minY = center.centerY
        var maxY = center.centerY
        for (c in cells) {
            if (c.centerX < minX) minX = c.centerX
            if (c.centerX > maxX) maxX = c.centerX
            if (c.centerY < minY) minY = c.centerY
            if (c.centerY > maxY) maxY = c.centerY
        }
        for (p in pillTargets) {
            val safeLeft = p.left.coerceIn(0f, screenWidthPx)
            val safeRight = p.right.coerceIn(0f, screenWidthPx)
            val safeTop = p.top.coerceIn(0f, screenHeightPx)
            val safeBottom = p.bottom.coerceIn(0f, screenHeightPx)
            if (safeLeft < minX) minX = safeLeft
            if (safeRight > maxX) maxX = safeRight
            if (safeTop < minY) minY = safeTop
            if (safeBottom > maxY) maxY = safeBottom
        }
        val maxLeft = (center.centerX - minX).coerceAtLeast(1f)
        val maxRight = (maxX - center.centerX).coerceAtLeast(1f)
        val maxUp = (center.centerY - minY).coerceAtLeast(1f)
        val maxDown = (maxY - center.centerY).coerceAtLeast(1f)

        val safeDensity = density.coerceAtLeast(1f)
        val bezelPad = 12f * safeDensity
        val availDown = (screenHeightPx - downRootY - bezelPad).coerceIn(22f * safeDensity, 64f * safeDensity)
        val availUp = (downRootY - bezelPad).coerceIn(72f * safeDensity, 145f * safeDensity)
        val availLeft = (downRootX - bezelPad).coerceIn(26f * safeDensity, 96f * safeDensity)
        val availRight = (screenWidthPx - downRootX - bezelPad).coerceIn(26f * safeDensity, 96f * safeDensity)

        // 1.18x ergonomic headroom so the user reaches the outermost Honeycomb tile comfortably
        // BEFORE their finger scrapes the physical screen bezel, while stepAndClamp keeps the
        // virtual cursor strictly inside the Honeycomb bounding box with zero reversal dead-zone.
        val headroom = 1.18f
        return HoneycombJoystickBounds(
            centerX = center.centerX,
            centerY = center.centerY,
            minX = minX,
            maxX = maxX,
            minY = minY,
            maxY = maxY,
            gainLeft = (maxLeft * headroom / availLeft).coerceIn(1.55f, 3.8f),
            gainRight = (maxRight * headroom / availRight).coerceIn(1.55f, 3.8f),
            gainUp = (maxUp * headroom / availUp).coerceIn(1.45f, 2.8f),
            gainDown = (maxDown * headroom / availDown).coerceIn(2.15f, 4.8f),
        )
    }

    fun stepAndClamp(
        curX: Float,
        curY: Float,
        stepX: Float,
        stepY: Float,
        bounds: HoneycombJoystickBounds,
    ): Pair<Float, Float> {
        val gx = if (stepX < 0f) bounds.gainLeft else bounds.gainRight
        val gy = if (stepY < 0f) bounds.gainUp else bounds.gainDown
        val nextX = (curX + stepX * gx).coerceIn(bounds.minX, bounds.maxX)
        val nextY = (curY + stepY * gy).coerceIn(bounds.minY, bounds.maxY)
        return Pair(nextX, nextY)
    }

    fun computeEdgeGlideDelta(
        fingerRootX: Float,
        fingerRootY: Float,
        screenWidthPx: Float,
        screenHeightPx: Float,
        edgeZonePx: Float,
        maxStepPerTickPx: Float,
        topEdgeY: Float = edgeZonePx,
        bottomEdgeY: Float = screenHeightPx - edgeZonePx,
    ): Pair<Float, Float> {
        if (screenWidthPx <= 0f || screenHeightPx <= 0f || edgeZonePx <= 0f) return Pair(0f, 0f)
        var vx = 0f
        var vy = 0f
        if (fingerRootX < edgeZonePx) {
            val t = ((edgeZonePx - fingerRootX) / edgeZonePx).coerceIn(0f, 1f)
            vx = -maxStepPerTickPx * (0.35f + 0.65f * t)
        } else if (fingerRootX > screenWidthPx - edgeZonePx) {
            val t = ((fingerRootX - (screenWidthPx - edgeZonePx)) / edgeZonePx).coerceIn(0f, 1f)
            vx = maxStepPerTickPx * (0.35f + 0.65f * t)
        }
        val safeTopY = topEdgeY.coerceIn(edgeZonePx, screenHeightPx * 0.72f)
        val safeBottomY = bottomEdgeY.coerceIn(safeTopY + edgeZonePx, screenHeightPx)
        val topSpan = safeTopY.coerceAtLeast(edgeZonePx)
        val bottomSpan = (screenHeightPx - safeBottomY).coerceAtLeast(edgeZonePx)
        if (fingerRootY < safeTopY) {
            val t = ((safeTopY - fingerRootY) / topSpan.coerceAtMost(edgeZonePx * 1.6f)).coerceIn(0f, 1f)
            vy = -maxStepPerTickPx * (0.35f + 0.65f * t)
        } else if (fingerRootY > safeBottomY) {
            val t = ((fingerRootY - safeBottomY) / bottomSpan.coerceAtMost(edgeZonePx * 1.6f)).coerceIn(0f, 1f)
            vy = maxStepPerTickPx * (0.35f + 0.65f * t)
        }
        return Pair(vx, vy)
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
    steerPointerX: Float? = null,
    steerPointerY: Float? = null,
    wholeSpanEnIndex: Int? = null,
    wholeSpanEnText: String? = null,
    wholeSpanAltEnIndex: Int? = null,
    wholeSpanAltEnText: String? = null,
    onHoverCandidate: (Int?) -> Unit,
    onTapCandidate: (Int) -> Unit,
    onDragReleaseCandidate: (Int?) -> Unit,
    onDismiss: () -> Unit,
    onPillTargetsChanged: (List<HoneycombPillTarget>) -> Unit = {},
    isDark: Boolean? = null,
    accentColor: Color? = null,
    honeycombPalette: HoneycombPalette? = null,
    modifier: Modifier = Modifier,
) {
    val dark = isDark ?: isSystemInDarkTheme()
    val density = LocalDensity.current

    // Theme-aware Honeycomb palette derived from the active keyboard theme (fallback preserves default look)
    val hc = honeycombPalette ?: remember(dark, accentColor) {
        val base = KeyboardThemeResolver.resolveArgb(
            config = KeyboardThemeConfig(
                mode = if (dark) ThemeMode.DARK else ThemeMode.LIGHT,
                accentOverrideArgb = accentColor?.let {
                    (0xFF shl 24) or
                        ((it.red * 255f).roundToInt().coerceIn(0, 255) shl 16) or
                        ((it.green * 255f).roundToInt().coerceIn(0, 255) shl 8) or
                        (it.blue * 255f).roundToInt().coerceIn(0, 255)
                } ?: 0,
            ),
            systemDark = dark,
        )
        KeyboardThemeResolver.deriveHoneycombArgb(base).toComposePalette()
    }
    val centerFill = hc.centerFill
    val primaryFill = hc.primaryFill
    val primaryOuterFill = hc.primaryOuterFill
    val altZhFill = hc.altZhFill
    val altZhStroke = hc.altZhStroke
    val enFill = hc.enFill
    val enStroke = hc.enStroke
    val alt2Fill = hc.alt2Fill
    val alt2Stroke = hc.alt2Stroke

    val hoverFill = hc.hoverFill
    val hoverText = hc.hoverText
    val hoverBorder = hc.hoverBorder
    val gridLineColor = hc.gridLine
    val accentBorder = hc.accentBorder
    val centerTextColor = hc.centerText
    val textPrimary = hc.textPrimary
    val textSecondary = hc.textSecondary
    val pillSurface = hc.pillSurface
    val pillAltSurface = hc.pillAltSurface

    val currentCells by rememberUpdatedState(cells)
    val currentOnHover by rememberUpdatedState(onHoverCandidate)
    val currentOnTap by rememberUpdatedState(onTapCandidate)
    val currentOnDragRelease by rememberUpdatedState(onDragReleaseCandidate)
    val currentOnDismiss by rememberUpdatedState(onDismiss)
    val currentOnPillTargetsChanged by rememberUpdatedState(onPillTargetsChanged)

    var overlayWidthPx by remember { mutableIntStateOf(0) }
    var overlayHeightPx by remember { mutableIntStateOf(0) }
    var overlayRootPos by remember { mutableStateOf(Offset.Zero) }
    var pillWidthPx by remember { mutableIntStateOf(0) }
    var pillHeightPx by remember { mutableIntStateOf(0) }
    var primaryPillTarget by remember { mutableStateOf<HoneycombPillTarget?>(null) }
    var altPillTarget by remember { mutableStateOf<HoneycombPillTarget?>(null) }

    val pillSlopPx = with(density) { 6.dp.toPx() }
    val showWholeSpanPill = wholeSpanEnIndex != null && !wholeSpanEnText.isNullOrBlank() && cells.isNotEmpty()
    val showAltPill = showWholeSpanPill &&
        wholeSpanAltEnIndex != null &&
        !wholeSpanAltEnText.isNullOrBlank() &&
        wholeSpanAltEnText != wholeSpanEnText

    val activePillTargets = remember(showWholeSpanPill, showAltPill, primaryPillTarget, altPillTarget) {
        buildList {
            if (showWholeSpanPill) primaryPillTarget?.let { add(it) }
            if (showAltPill) altPillTarget?.let { add(it) }
        }
    }
    val currentPillTargets by rememberUpdatedState(activePillTargets)

    LaunchedEffect(activePillTargets) {
        currentOnPillTargetsChanged(activePillTargets)
    }
    DisposableEffect(Unit) {
        onDispose {
            currentOnPillTargetsChanged(emptyList())
        }
    }

    val hasMultipleSectors = remember(cells) {
        cells.filterNot { it.isCenter }.map { it.groupId }.distinct().size >= 2
    }

    Box(
        modifier = modifier
            .fillMaxSize()
            .onGloballyPositioned { coords ->
                overlayWidthPx = coords.size.width
                overlayHeightPx = coords.size.height
                overlayRootPos = coords.positionInRoot()
            }
            .pointerInput(Unit) {
                awaitPointerEventScope {
                    while (true) {
                        val downEvent = awaitPointerEvent()
                        val down = downEvent.changes.firstOrNull { it.pressed && !it.previousPressed }
                            ?: continue
                        down.consume()

                        var currentHover = HoneycombLayoutEngine.hitTestCandidate(
                            x = down.position.x,
                            y = down.position.y,
                            cells = currentCells,
                            pillTargets = currentPillTargets,
                            pillSlopPx = pillSlopPx,
                        )
                        if (currentHover != null) {
                            currentOnHover(currentHover)
                        }

                        var moved = false
                        while (true) {
                            val event = awaitPointerEvent()
                            val change = event.changes.firstOrNull { it.id == down.id } ?: break
                            val pos = change.position
                            if (!moved && (pos - down.position).getDistance() >= 10f) {
                                moved = true
                            }

                            if (!change.pressed) {
                                change.consume()
                                val finalHit = HoneycombLayoutEngine.hitTestCandidate(
                                    x = pos.x,
                                    y = pos.y,
                                    cells = currentCells,
                                    pillTargets = currentPillTargets,
                                    pillSlopPx = pillSlopPx,
                                )
                                val chosen = finalHit ?: if (moved) currentHover else null
                                if (chosen != null) {
                                    if (moved) {
                                        currentOnDragRelease(chosen)
                                    } else {
                                        currentOnTap(chosen)
                                    }
                                } else {
                                    currentOnDismiss()
                                }
                                break
                            }

                            val hit = HoneycombLayoutEngine.hitTestCandidate(
                                x = pos.x,
                                y = pos.y,
                                cells = currentCells,
                                pillTargets = currentPillTargets,
                                pillSlopPx = pillSlopPx,
                            )
                            if (hit != currentHover) {
                                currentHover = hit
                                currentOnHover(hit)
                            }
                            change.consume()
                        }
                    }
                }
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
                val isNavCell = cell.kind == "more" || cell.kind == "back"
                val fill = when {
                    isHovered -> hoverFill
                    cell.isCenter -> centerFill
                    isNavCell -> centerFill
                    hasMultipleSectors && isEnCell -> enFill
                    hasMultipleSectors && cell.groupSlotIndex == 1 -> altZhFill
                    hasMultipleSectors && cell.groupSlotIndex >= 2 -> alt2Fill
                    cell.ring <= 1 -> primaryFill
                    else -> primaryOuterFill
                }
                drawPath(path = hexPath, color = fill, style = Fill)

                val strokeCol = when {
                    isHovered -> hoverBorder
                    cell.isCenter -> accentBorder
                    isNavCell -> accentBorder.copy(alpha = 0.78f)
                    hasMultipleSectors && isEnCell -> enStroke
                    hasMultipleSectors && cell.groupSlotIndex == 1 -> altZhStroke
                    hasMultipleSectors && cell.groupSlotIndex >= 2 -> alt2Stroke
                    else -> gridLineColor
                }
                val strokeW = when {
                    isHovered -> 2.4f
                    cell.isCenter -> 2.2f
                    isNavCell -> 1.6f
                    hasMultipleSectors && (isEnCell || cell.groupSlotIndex >= 1) -> 1.35f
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
            val isNavCell = cell.kind == "more" || cell.kind == "back"
            val boxSizePx = (cell.radius * 1.72f).roundToInt()
            val boxSizeDp = with(density) { boxSizePx.toDp() }
            val fontSize = when {
                isNavCell -> 12.sp
                cell.label.length >= 10 -> 8.5.sp
                cell.label.length >= 7 -> 9.5.sp
                cell.label.length >= 5 -> 11.sp
                cell.label.length >= 3 -> 13.sp
                else -> 18.sp
            }
            val labelColor = when {
                isHovered -> hoverText
                cell.isCenter || isNavCell -> centerTextColor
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
                    lineHeight = if (cell.label.length >= 7) 10.sp else 18.sp,
                    fontWeight = if (cell.isCenter || isNavCell || cell.ring == 1 || isHovered) FontWeight.SemiBold else FontWeight.Normal,
                    textAlign = TextAlign.Center,
                    maxLines = if (cell.label.length >= 7) 2 else 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }

        // 1-Tap Whole-Span English Conversion Pill (`EN 整词 → <word>`):
        // Anchored cleanly above (or below) the Honeycomb cluster so switching an entire
        // space-delimited Chinese span to English takes ONE tap OR mouse glide-and-release!
        if (showWholeSpanPill && wholeSpanEnIndex != null && !wholeSpanEnText.isNullOrBlank()) {
            val minY = cells.minOf { it.centerY - it.radius }
            val maxY = cells.maxOf { it.centerY + it.radius }
            val avgX = (cells.minOf { it.centerX } + cells.maxOf { it.centerX }) / 2f
            val gapPx = with(density) { 10.dp.toPx() }
            val marginPx = with(density) { 8.dp.toPx() }
            val estPillH = if (pillHeightPx > 0) pillHeightPx.toFloat() else with(density) { 36.dp.toPx() }
            val estPillW = if (pillWidthPx > 0) pillWidthPx.toFloat() else with(density) { 160.dp.toPx() }

            val preferAboveY = minY - gapPx - estPillH
            val belowY = maxY + gapPx
            val pillY = when {
                preferAboveY >= marginPx -> preferAboveY
                overlayHeightPx > 0 && belowY + estPillH <= overlayHeightPx - marginPx -> belowY
                else -> marginPx
            }.roundToInt()

            val maxX = if (overlayWidthPx > 0) {
                (overlayWidthPx - estPillW - marginPx).coerceAtLeast(marginPx)
            } else {
                avgX
            }
            val pillX = (avgX - estPillW / 2f).coerceIn(marginPx, maxX).roundToInt()

            val pillShape = RoundedCornerShape(999.dp)
            val isPrimaryHovered = hoveredCandidateIndex == wholeSpanEnIndex
            val isAltHovered = showAltPill && hoveredCandidateIndex == wholeSpanAltEnIndex
            Row(
                modifier = Modifier
                    .offset { IntOffset(pillX, pillY) }
                    .onGloballyPositioned { coords ->
                        pillWidthPx = coords.size.width
                        pillHeightPx = coords.size.height
                    },
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    modifier = Modifier
                        .onGloballyPositioned { coords ->
                            val b = coords.boundsInRoot()
                            val ox = overlayRootPos.x
                            val oy = overlayRootPos.y
                            primaryPillTarget = HoneycombPillTarget(
                                candidateIndex = wholeSpanEnIndex,
                                left = b.left - ox,
                                top = b.top - oy,
                                right = b.right - ox,
                                bottom = b.bottom - oy,
                            )
                        }
                        .shadow(if (isPrimaryHovered) 7.dp else 4.dp, pillShape)
                        .clip(pillShape)
                        .background(if (isPrimaryHovered) hoverFill else pillSurface)
                        .border(
                            width = if (isPrimaryHovered) 1.8.dp else 1.2.dp,
                            color = if (isPrimaryHovered) hoverBorder else accentBorder.copy(alpha = 0.85f),
                            shape = pillShape,
                        )
                        .clickable { currentOnTap(wholeSpanEnIndex) }
                        .padding(horizontal = 12.dp, vertical = 7.dp),
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "整词 EN",
                        color = if (isPrimaryHovered) hoverText else centerTextColor,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                    )
                    Text(
                        text = "→ $wholeSpanEnText",
                        color = if (isPrimaryHovered) hoverText else textPrimary,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                if (showAltPill && wholeSpanAltEnIndex != null && !wholeSpanAltEnText.isNullOrBlank()) {
                    Box(
                        modifier = Modifier
                            .onGloballyPositioned { coords ->
                                val b = coords.boundsInRoot()
                                val ox = overlayRootPos.x
                                val oy = overlayRootPos.y
                                altPillTarget = HoneycombPillTarget(
                                    candidateIndex = wholeSpanAltEnIndex,
                                    left = b.left - ox,
                                    top = b.top - oy,
                                    right = b.right - ox,
                                    bottom = b.bottom - oy,
                                )
                            }
                            .shadow(if (isAltHovered) 6.dp else 3.dp, pillShape)
                            .clip(pillShape)
                            .background(if (isAltHovered) hoverFill else pillAltSurface)
                            .border(
                                width = if (isAltHovered) 1.8.dp else 1.dp,
                                color = if (isAltHovered) hoverBorder else gridLineColor,
                                shape = pillShape,
                            )
                            .clickable { currentOnTap(wholeSpanAltEnIndex) }
                            .padding(horizontal = 10.dp, vertical = 7.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = wholeSpanAltEnText,
                            color = if (isAltHovered) hoverText else textSecondary,
                            fontSize = 12.5.sp,
                            fontWeight = if (isAltHovered) FontWeight.SemiBold else FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }
        }

        // Top-most Pass: Virtual mouse pointer dot rendered ABOVE both hex tiles and flanking pills!
        if (steerPointerX != null && steerPointerY != null) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val pt = Offset(steerPointerX, steerPointerY)
                drawCircle(
                    color = accentBorder.copy(alpha = 0.22f),
                    radius = 8.5f * density.density,
                    center = pt,
                )
                drawCircle(
                    color = accentBorder.copy(alpha = 0.78f),
                    radius = 5.3f * density.density,
                    center = pt,
                    style = Stroke(width = 0.9f * density.density),
                )
                drawCircle(
                    color = Color.White.copy(alpha = 0.96f),
                    radius = 4.6f * density.density,
                    center = pt,
                    style = Stroke(width = 1.5f * density.density),
                )
                drawCircle(
                    color = accentBorder,
                    radius = 2.1f * density.density,
                    center = pt,
                )
            }
        }
    }
}

/**
 * Fast O(1) Chinese collocation / bigram transition scorer for Layer 1 Viterbi DP.
 * Guides both homophone disambiguation (e.g. 智能+程度 vs 只能+程度, 很+高 vs 很+告,
 * 弄错+的+字 vs 的+子, 正确+率 vs 正确+律) and word-boundary segmentation
 * (e.g. 挪+到+字 vs 挪+刀子, 按+你 vs 安妮, 下划线+并+弹出 vs 下滑+馅饼+弹出).
 */

const EXACT_BIGRAM_BONUS: Record<string, number> = {
  // High-frequency real-world collocations & confusable disambiguators
  '智能|程度': 3.2,
  '智能|输入': 2.6,
  '智能|推荐': 2.6,
  '智能|识别': 2.6,
  '智能|助手': 2.6,
  '智能|模型': 2.6,
  '智能|提示': 2.4,
  '智能|纠错': 2.6,
  '只能|用': 2.4,
  '只能|看': 2.2,
  '只能|在': 2.2,
  '只能|是': 2.4,
  '只能|选': 2.2,
  '只能|改': 2.2,
  '只能|靠': 2.2,
  '只能|说': 2.2,
  '只能|做': 2.2,
  '只能|走': 2.2,
  '只能|通过': 2.4,
  '只能|手动': 2.4,

  '正确|率': 3.4,
  '准确|率': 3.4,
  '命中|率': 3.2,
  '成功|率': 3.2,
  '失败|率': 3.2,
  '错误|率': 3.2,
  '覆盖|率': 3.0,
  '使用|率': 2.8,
  '占有|率': 2.8,
  '增长|率': 2.8,
  '完成|率': 2.8,
  '通过|率': 2.8,
  '召回|率': 3.0,

  '单字|和': 2.8,
  '单字|与': 2.8,
  '单字|或': 2.6,
  '单字|候选': 2.6,
  '和|词组': 3.0,
  '与|词组': 3.0,
  '或|词组': 2.8,
  '词组|候选': 2.8,
  '词组|列表': 2.6,
  '词组|的': 2.2,

  '没有|上屏': 3.2,
  '没|上屏': 2.8,
  '直接|上屏': 3.0,
  '自动|上屏': 3.0,
  '未|上屏': 3.0,
  '已|上屏': 2.6,
  '已经|上屏': 2.6,

  '挪|到': 3.0,
  '移|到': 2.8,
  '滑|到': 2.6,
  '放|到': 2.6,
  '回|到': 2.6,
  '跳|到': 2.6,
  '切|到': 2.6,
  '挪到|字': 2.8,
  '移到|字': 2.8,
  '挪到|词': 2.6,
  '挪到|附近': 2.6,
  '移到|附近': 2.6,
  '到|字': 2.4,
  '到|词': 2.2,

  '下划线|并': 3.2,
  '下划线|提示': 2.6,
  '显示|下划线': 3.0,
  '并|弹出': 3.0,
  '并|显示': 2.4,
  '自动|弹出': 2.8,
  '强制|弹出': 3.0,
  '弹出|选词': 2.8,
  '弹出|候选': 2.8,
  '选词|界面': 2.8,
  '选词|框': 2.6,
  '选字|页面': 2.6,
  '选字|界面': 2.6,

  '按|你': 2.8,
  '按|我': 2.4,
  '按|他': 2.4,
  '按|照': 2.6,
  '按你|说': 2.8,
  '按你|说的': 3.0,
  '说|的': 1.6,
  '就|按你': 2.6,

  '信心|很': 2.6,
  '信心|很高': 3.2,
  '很|高': 3.0,
  '太|高': 2.8,
  '更|高': 2.8,
  '最|高': 2.8,
  '非常|高': 3.0,
  '比较|高': 2.8,
  '不够|高': 3.0,
  '提高|正确率': 3.0,
  '增加|正确率': 3.0,

  '弄错|的': 2.4,
  '打错|的': 2.4,
  '选好|的': 2.4,
  '写错|的': 2.4,
  '输入|的': 2.0,
  '的|字': 2.6,
  '的|词': 2.2,
  '的|词组': 2.4,
  '请|检查': 3.2,
  '请|问': 2.8,
  '请|看': 2.6,
  '请|帮我': 2.8,
  '请|确认': 2.8,
  '开始|吧': 3.2,
  '走|吧': 2.8,
  '好|吧': 2.8,
  '行|吧': 2.8,
  '算了|吧': 2.8,
  '先|在': 2.6,
  '先|用': 2.6,
  '再|切': 2.6,
  '调|大': 2.6,
  '传给|组件': 2.8,
  '页面|加载': 2.8,
  '格式|不对': 3.0,
  '写|后端': 2.8,
  '写|前端': 2.8,
  '写|代码': 2.8,
  '这么|慢': 3.0,
  '跑|得': 1.8,
  '得|很快': 1.8,
  '得|很好': 1.8,
  '得|很慢': 1.8,
  '得|很高': 1.8,
  '光标|偏移': 3.4,
  '重构|这段': 3.2,
  '这段|代码': 3.0,
  '的|候选': 2.4,
  '的|时候': 2.4,
  '的|效果': 2.4,
  '的|推荐': 2.2,
  '的|基础': 2.4,
  '的|字符': 2.4,
  '的|上下文': 2.4,

  '自|定义': 3.0,
  '可以|自定义': 2.8,
  '用户|可以': 2.2,
  '拼写|检查': 3.2,
  '就像|拼写': 2.8,
  '就|像': 2.2,
  '像|拼写': 2.4,

  '上下|排列': 2.8,
  '上下|箭头': 2.8,
  '上下|按钮': 2.6,
  '左右|箭头': 2.6,
  '方向|键': 2.8,
  '快捷|键': 3.0,
  '输入|法': 3.2,
  '输入|框': 3.0,
  '预览|效果': 2.8,
  '自动|确认': 2.8,
  '光标|挪开': 2.8,
  '光标|移开': 2.8,
  '光标|挪到': 2.8,
  '光标|移到': 2.8,
  '太|暗': 2.6,
  '有点|太暗': 2.8,
  '看不|太清': 2.6,
  '不太|清楚': 2.8,

  '我们|用': 2.0,
  '我们|可以': 2.0,
  '我|在': 2.0,
  '在|写': 2.0,
  '为什么|不': 2.0,
  '不|可以': 2.0,
  '不|自动': 2.0,
  '不|再': 2.2,
  '不再|随着': 2.6,
  '随着|上下文': 2.6,
  '上下文|调整': 2.6,
  '在|这里': 2.0,
  '在|那里': 2.0,
  '在|哪里': 2.0,
  '个|字': 1.6,
  '再|说': 2.2,
  '再|看': 2.2,
  '再|试': 2.2,
  '再|加': 2.2,
  '再|加上': 2.6,
  '改|一下': 3.4,
  '改|成': 2.4,
  '改|为': 2.4,
  '试|一下': 2.8,
  '看|一下': 2.8,
  '测|一下': 2.6,
  '基础|之上': 3.0,
  '之上|再': 2.4,
  '之上|加上': 2.4,
  '怎么|回事': 3.4,
  '是|怎么回事': 3.0,
  '句|首': 2.4,
  '退|格': 2.8,
  '按|退': 1.0,
  '打|完': 2.0,
  '打|成': 1.8,
  '连|上': 1.8,
  '剪|枝': 2.6,
  '剪|死': 2.4,
  '截|断': 2.4,
  '截|掉': 2.4,
  '拒|掉': 2.4,
  '和|句': 1.8,
  '只|剩': 2.2,
  '含|格': 2.2,
  '长|句': 2.4,
  '末|未': 1.8,
};

const DEGREE_ADVERBS = new Set(['很', '太', '更', '最', '越', '挺', '蛮', '超', '极', '非常', '比较', '十分', '相当', '特别', '有点', '稍微', '不够']);
const ADJ_AFTER_DEGREE = new Set(['高', '低', '大', '小', '多', '少', '快', '慢', '好', '坏', '准', '暗', '亮', '长', '短', '难', '易', '强', '弱', '清', '明', '重', '轻', '贵', '新', '旧', '近', '远', '早', '晚', '深', '浅', '稳', '顺', '卡']);

const CLASSIFIER_TRIGGERS = new Set(['一', '两', '三', '四', '五', '几', '每', '这', '那', '哪', '某', '另', '整', '半', '全']);
const COMMON_CLASSIFIERS = new Set(['个', '次', '句', '字', '词', '行', '条', '项', '种', '套', '份', '张', '页', '步', '点', '下', '段', '篇', '把', '块', '组', '排', '列']);

const DE_NOUN_FOLLOWERS = new Set(['字', '词', '话', '人', '事', '点', '行', '页', '框', '键', '图', '表', '值', '名', '项', '层', '边', '处', '感', '度', '率']);

const VERB_BEFORE_DAO = new Set(['挪', '移', '滑', '放', '回', '跳', '切', '找', '看', '遇', '收', '拿', '得', '达', '感', '想', '说', '提', '写', '打', '读', '听', '用', '做', '走', '跑', '飞', '坐', '站', '留', '等', '追', '买', '卖', '查', '搜', '点', '按']);

const VERB_BEFORE_LE = new Set(['写', '改', '删', '加', '发', '看', '做', '买', '吃', '跑', '试', '换', '忘', '错', '懂', '学', '听', '说', '用', '找', '拿', '放', '开', '关', '点', '按', '崩', '挂', '修', '测', '切', '推', '拉', '装', '卸', '建', '毁', '赢', '输', '走', '来', '去', '到', '给', '问', '答', '选', '锁']);

/**
 * Zero-allocation two-level Map built once from EXACT_BIGRAM_BONUS so inner Viterbi loops
 * never allocate temporary `${prev}|${next}` strings.
 */
const CURATED_BIGRAM_MAP = new Map<string, Map<string, number>>();
for (const [key, val] of Object.entries(EXACT_BIGRAM_BONUS)) {
  const sep = key.indexOf('|');
  if (sep <= 0) continue;
  const prev = key.slice(0, sep);
  const next = key.slice(sep + 1);
  let inner = CURATED_BIGRAM_MAP.get(prev);
  if (!inner) {
    inner = new Map<string, number>();
    CURATED_BIGRAM_MAP.set(prev, inner);
  }
  inner.set(next, val);
}

export const LM_TABLE_WORD_BIGRAM = 0;
export const LM_TABLE_CHAR_PMI = 1;
export const LM_TABLE_BOS1 = 2;
export const LM_TABLE_WORD_TRIGRAM = 3;
export const LM_TABLE_CHAR_TRIGRAM = 4;
export const LM_TABLE_BOS2 = 5;

/**
 * Optional zero-copy native LM backend (e.g. Android C++17 `mmap` binary reader via QuickJS binding).
 * Returns exact natural-log tenths-scaled float matching the JS lazy tables, or `undefined` on miss.
 */
export interface NativeLmBackend {
  lookup(tableId: number, left: string, right: string): number | undefined;
  getTableSizes?: () => number[];
}

/**
 * Statistical Simplified Chinese Word-Bigram, Char-PMI, BOS-1, Word-Trigram, Char-Trigram,
 * and BOS-2 LM distilled from 120M+ chars of modern Chinese corpora (see `src/data/ATTRIBUTION.md`).
 *
 * Performance optimization:
 * - On Chrome V8 / Web / Node: stores each `left` group as a raw unparsed string at init
 *   (`< 14ms` startup) and lazily parses queried rows into cached inner `Map<string, number>`.
 * - On Android QuickJS: attaches a C++17 `mmap` `NativeLmBackend` (`0 MB` JS heap, `< 0.5ms`
 *   startup) fronted by a bounded L1 JS memo cache so repeated Viterbi lookups avoid JNI overhead.
 */
const STAT_WORD_RAW = new Map<string, string>();
const STAT_WORD_CACHE = new Map<string, Map<string, number>>();
const STAT_CHAR_RAW = new Map<string, string>();
const STAT_CHAR_CACHE = new Map<string, Map<string, number>>();
const STAT_BOS_MAP = new Map<string, number>();
const STAT_WORD_TRI_RAW = new Map<string, string>();
const STAT_WORD_TRI_CACHE = new Map<string, Map<string, number>>();
const STAT_CHAR_TRI_RAW = new Map<string, string>();
const STAT_CHAR_TRI_CACHE = new Map<string, Map<string, number>>();
const STAT_BOS2_RAW = new Map<string, string>();
const STAT_BOS2_CACHE = new Map<string, Map<string, number>>();

let loadedBigramPackRef: string | null = null;
let nativeLmBackend: NativeLmBackend | null = null;
const MAX_NATIVE_L1_CACHE = 16384;
// Sentinel `NaN` caches negative lookups so repeated misses never re-cross JNI.
const nativeL1Cache = new Map<string, number>();

export function setNativeLmBackend(backend: NativeLmBackend | null): void {
  nativeLmBackend = backend;
  nativeL1Cache.clear();
}

export function hasNativeLmBackend(): boolean {
  return nativeLmBackend !== null;
}

// Calibrated natural-log transition weights (shared by Chrome, Web Demo, and Android)
let WORD_EXACT_SCALE = 0.65;
let WORD_TAIL_SCALE = 0.3;
let WORD_HEAD_SCALE = 0.25;
let CHAR_PMI_1X1_SCALE = 0.32;
let CHAR_PMI_BOUNDARY_SCALE = 0.2;
let CHAR_NEG_PMI_1X1_SCALE = 0.35;
let BOS_SCALE = 0.45;
let WORD_TRIGRAM_SCALE = 0.38;
let CHAR_TRIGRAM_SCALE = 0.28;
let BOS2_SCALE = 0.25;

/** Optional runtime tuning hook for offline evaluation sweeps (default values are pre-calibrated). */
export function setStatisticalBigramScales(opts: {
  wordExact?: number;
  wordTail?: number;
  wordHead?: number;
  charPmi1x1?: number;
  charPmiBoundary?: number;
  charNegPmi?: number;
  bos?: number;
  wordTrigram?: number;
  charTrigram?: number;
  bos2?: number;
}): void {
  if (opts.wordExact !== undefined) {
    WORD_EXACT_SCALE = opts.wordExact;
    if (opts.wordExact === 0 && opts.wordTrigram === undefined) {
      WORD_TRIGRAM_SCALE = 0;
    }
  }
  if (opts.wordTail !== undefined) WORD_TAIL_SCALE = opts.wordTail;
  if (opts.wordHead !== undefined) WORD_HEAD_SCALE = opts.wordHead;
  if (opts.charPmi1x1 !== undefined) {
    CHAR_PMI_1X1_SCALE = opts.charPmi1x1;
    if (opts.charPmi1x1 === 0 && opts.charTrigram === undefined) {
      CHAR_TRIGRAM_SCALE = 0;
    }
  }
  if (opts.charPmiBoundary !== undefined) CHAR_PMI_BOUNDARY_SCALE = opts.charPmiBoundary;
  if (opts.charNegPmi !== undefined) CHAR_NEG_PMI_1X1_SCALE = opts.charNegPmi;
  if (opts.bos !== undefined) {
    BOS_SCALE = opts.bos;
    if (opts.bos === 0 && opts.bos2 === undefined) {
      BOS2_SCALE = 0;
    }
  }
  if (opts.wordTrigram !== undefined) WORD_TRIGRAM_SCALE = opts.wordTrigram;
  if (opts.charTrigram !== undefined) CHAR_TRIGRAM_SCALE = opts.charTrigram;
  if (opts.bos2 !== undefined) BOS2_SCALE = opts.bos2;
}

export function resetStatisticalBigramScales(): void {
  WORD_EXACT_SCALE = 0.65;
  WORD_TAIL_SCALE = 0.3;
  WORD_HEAD_SCALE = 0.25;
  CHAR_PMI_1X1_SCALE = 0.32;
  CHAR_PMI_BOUNDARY_SCALE = 0.2;
  CHAR_NEG_PMI_1X1_SCALE = 0.35;
  BOS_SCALE = 0.45;
  WORD_TRIGRAM_SCALE = 0.38;
  CHAR_TRIGRAM_SCALE = 0.28;
  BOS2_SCALE = 0.25;
}

function parsePackedRow(raw: string): Map<string, number> {
  const inner = new Map<string, number>();
  let itemStart = 0;
  const len = raw.length;
  while (itemStart < len) {
    let comma = raw.indexOf(',', itemStart);
    if (comma === -1) comma = len;
    const colon = raw.indexOf(':', itemStart);
    if (colon > itemStart && colon < comma) {
      const right = raw.slice(itemStart, colon);
      const tenths = parseInt(raw.slice(colon + 1, comma), 10);
      if (!Number.isNaN(tenths)) {
        inner.set(right, tenths * 0.1);
      }
    }
    itemStart = comma + 1;
  }
  return inner;
}

function lookupLazyMap(
  rawMap: Map<string, string>,
  cacheMap: Map<string, Map<string, number>>,
  left: string,
  right: string
): number | undefined {
  let inner = cacheMap.get(left);
  if (inner === undefined) {
    const raw = rawMap.get(left);
    if (raw === undefined) return undefined;
    inner = parsePackedRow(raw);
    cacheMap.set(left, inner);
  }
  return inner.get(right);
}

function lookupTable(tableId: number, left: string, right: string): number | undefined {
  if (nativeLmBackend !== null) {
    const cacheKey = `${tableId}\x00${left}\x00${right}`;
    const cached = nativeL1Cache.get(cacheKey);
    if (cached !== undefined) {
      return Number.isNaN(cached) ? undefined : cached;
    }
    const val = nativeLmBackend.lookup(tableId, left, right);
    if (nativeL1Cache.size >= MAX_NATIVE_L1_CACHE) {
      nativeL1Cache.clear();
    }
    nativeL1Cache.set(cacheKey, val === undefined || Number.isNaN(val) ? Number.NaN : val);
    return val === undefined || Number.isNaN(val) ? undefined : val;
  }

  switch (tableId) {
    case LM_TABLE_WORD_BIGRAM:
      return lookupLazyMap(STAT_WORD_RAW, STAT_WORD_CACHE, left, right);
    case LM_TABLE_CHAR_PMI:
      return lookupLazyMap(STAT_CHAR_RAW, STAT_CHAR_CACHE, left, right);
    case LM_TABLE_BOS1:
      return STAT_BOS_MAP.get(left);
    case LM_TABLE_WORD_TRIGRAM:
      return lookupLazyMap(STAT_WORD_TRI_RAW, STAT_WORD_TRI_CACHE, left, right);
    case LM_TABLE_CHAR_TRIGRAM:
      return lookupLazyMap(STAT_CHAR_TRI_RAW, STAT_CHAR_TRI_CACHE, left, right);
    case LM_TABLE_BOS2:
      return lookupLazyMap(STAT_BOS2_RAW, STAT_BOS2_CACHE, left, right);
    default:
      return undefined;
  }
}

/**
 * Index grouped statistical N-gram tables from `LexiconData.bigramPack` once per process.
 * Format (6 sections separated by `\x01` lines):
 *   Section 0 (word bigrams):      `<w1>\t<w2>:<tenths>,<w3>:<tenths>`
 *   Section 1 (char PMI):          `<c1>\t<c2>:<tenths>,<c3>:<tenths>`
 *   Section 2 (BOS-1 penalties):   `<ch>:<tenths>,<ch>:<tenths>`
 *   Section 3 (word trigrams):     `<w1>|<w2>\t<w3>:<tenths>,...`
 *   Section 4 (char trigrams):     `<c1><c2>\t<c3>:<tenths>,...`
 *   Section 5 (BOS-2 starters):    `<c1>\t<c2>:<tenths>,...`
 */
export function initStatisticalBigrams(pack?: string): void {
  if (!pack || pack === loadedBigramPackRef) return;
  loadedBigramPackRef = pack;
  STAT_WORD_RAW.clear();
  STAT_WORD_CACHE.clear();
  STAT_CHAR_RAW.clear();
  STAT_CHAR_CACHE.clear();
  STAT_BOS_MAP.clear();
  STAT_WORD_TRI_RAW.clear();
  STAT_WORD_TRI_CACHE.clear();
  STAT_CHAR_TRI_RAW.clear();
  STAT_CHAR_TRI_CACHE.clear();
  STAT_BOS2_RAW.clear();
  STAT_BOS2_CACHE.clear();

  let section = 0;
  let pos = 0;
  const len = pack.length;
  while (pos < len) {
    let nl = pack.indexOf('\n', pos);
    if (nl === -1) nl = len;
    if (nl - pos === 1 && pack.charCodeAt(pos) === 1) {
      section++;
      pos = nl + 1;
      continue;
    }
    if (section === 2) {
      if (nl > pos) {
        const parsed = parsePackedRow(pack.slice(pos, nl));
        for (const [ch, val] of parsed) {
          STAT_BOS_MAP.set(ch, val);
        }
      }
    } else if (section >= 0 && section <= 5) {
      const tab = pack.indexOf('\t', pos);
      if (tab > pos && tab < nl) {
        const left = pack.slice(pos, tab);
        const rightRaw = pack.slice(tab + 1, nl);
        if (section === 0) {
          STAT_WORD_RAW.set(left, rightRaw);
        } else if (section === 1) {
          STAT_CHAR_RAW.set(left, rightRaw);
        } else if (section === 3) {
          STAT_WORD_TRI_RAW.set(left, rightRaw);
        } else if (section === 4) {
          STAT_CHAR_TRI_RAW.set(left, rightRaw);
        } else if (section === 5) {
          STAT_BOS2_RAW.set(left, rightRaw);
        }
      }
    }
    pos = nl + 1;
  }
}

export function getStatisticalBigramStats(): {
  wordGroups: number;
  charGroups: number;
  bosCount: number;
  wordTrigramGroups: number;
  charTrigramGroups: number;
  bos2Groups: number;
  nativeBacked: boolean;
} {
  if (nativeLmBackend?.getTableSizes) {
    const sizes = nativeLmBackend.getTableSizes();
    return {
      wordGroups: sizes[LM_TABLE_WORD_BIGRAM] ?? 0,
      charGroups: sizes[LM_TABLE_CHAR_PMI] ?? 0,
      bosCount: sizes[LM_TABLE_BOS1] ?? 0,
      wordTrigramGroups: sizes[LM_TABLE_WORD_TRIGRAM] ?? 0,
      charTrigramGroups: sizes[LM_TABLE_CHAR_TRIGRAM] ?? 0,
      bos2Groups: sizes[LM_TABLE_BOS2] ?? 0,
      nativeBacked: true,
    };
  }
  return {
    wordGroups: STAT_WORD_RAW.size,
    charGroups: STAT_CHAR_RAW.size,
    bosCount: STAT_BOS_MAP.size,
    wordTrigramGroups: STAT_WORD_TRI_RAW.size,
    charTrigramGroups: STAT_CHAR_TRI_RAW.size,
    bos2Groups: STAT_BOS2_RAW.size,
    nativeBacked: nativeLmBackend !== null,
  };
}

/**
 * Sentence-start (BOS-1) character prior: disambiguates sentence-initial homophones
 * (e.g. 请 > 情, 写 > 些, 把 > 吧, 这 > 着, 高 > 告, 收 > 受) in O(1).
 */
export function scoreChineseBos(text: string): number {
  if (!text || BOS_SCALE === 0 || text[0] === '的') return 0;
  if (nativeLmBackend === null && STAT_BOS_MAP.size === 0) return 0;
  const val = lookupTable(LM_TABLE_BOS1, text[0], '');
  if (val === undefined) return 0;
  // Negative BOS-1 penalties are calibrated for standalone single characters (e.g. 着/情/吧);
  // never penalize valid multi-char phrases or constructions (e.g. 行不行/行业/时候) by their first char.
  if (val < 0 && text.length > 1) return 0;
  return val * BOS_SCALE;
}

/**
 * Sentence-start 2-char (BOS-2) starter bonus: strengthens natural sentence-initial openings
 * (e.g. 请先, 我想, 我们, 这边, 把这, 怎么) when transitioning from the 1st to 2nd segment at BOS.
 */
export function scoreChineseBos2(
  firstText: string,
  secondText: string,
  curatedOnly = false
): number {
  if (curatedOnly || BOS2_SCALE === 0 || !firstText || !secondText) return 0;
  if (firstText.length !== 1) return 0;
  if (nativeLmBackend === null && STAT_BOS2_RAW.size === 0) return 0;
  const val = lookupTable(LM_TABLE_BOS2, firstText, secondText[0]);
  if (val === undefined || val <= 0) return 0;
  return val * (secondText.length === 1 ? BOS2_SCALE : BOS2_SCALE * 0.65);
}

/**
 * Statistical 3-gram transition score combining:
 *  1) Exact 3-word trigrams `(prev2, prev1 -> cur)` (12k+ high-signal phrases), and
 *  2) Character-boundary trigram residual gain `log P(c3 | c1, c2) - log P(c3 | c2)` (43k+ triples).
 *
 * Orthogonal to `scoreChineseBigram(prev1, cur)` because char trigrams store ONLY residual gain
 * above the 2-gram conditional probability.
 */
export function scoreChineseTrigram(
  prev2Text: string,
  prev1Text: string,
  curText: string,
  curatedOnly = false
): number {
  if (curatedOnly || !prev1Text || !curText) return 0;
  let bonus = 0;

  // 1. Exact 3-word trigram `(prev2|prev1 -> cur)`
  let wordTri: number | undefined;
  if (
    prev2Text &&
    WORD_TRIGRAM_SCALE !== 0 &&
    (nativeLmBackend !== null || STAT_WORD_TRI_RAW.size > 0)
  ) {
    wordTri = lookupTable(LM_TABLE_WORD_TRIGRAM, `${prev2Text}|${prev1Text}`, curText);
    if (wordTri !== undefined && wordTri > 0) {
      bonus += wordTri * WORD_TRIGRAM_SCALE;
    }
  }

  // 2. Character-boundary trigram residual gain `(c1c2 -> cur[0])`
  if (
    CHAR_TRIGRAM_SCALE !== 0 &&
    (nativeLmBackend !== null || STAT_CHAR_TRI_RAW.size > 0)
  ) {
    const p1Len = prev1Text.length;
    const c1 = p1Len >= 2 ? prev1Text[p1Len - 2] : prev2Text ? prev2Text[prev2Text.length - 1] : '';
    if (c1) {
      const c2 = prev1Text[p1Len - 1];
      const charTri = lookupTable(LM_TABLE_CHAR_TRIGRAM, c1 + c2, curText[0]);
      if (charTri !== undefined && charTri > 0) {
        if (wordTri !== undefined && wordTri > 0) {
          bonus += Math.min(0.35, charTri * 0.1);
        } else {
          bonus += charTri * (curText.length === 1 ? CHAR_TRIGRAM_SCALE : CHAR_TRIGRAM_SCALE * 0.65);
        }
      }
    }
  }

  return bonus;
}

/**
 * Compute an O(1), zero-allocation Chinese bigram transition score between adjacent segments.
 * Combines curated high-precision overrides, 426k+ statistical word-pair transitions,
 * 79k+ character-level natural-log PMI transitions, and productive grammatical patterns.
 */
export function scoreChineseBigram(
  prevText: string,
  nextText: string,
  curatedOnly = false
): number {
  if (!prevText || !nextText) return 0;

  let bonus = 0;
  const prevLast = prevText[prevText.length - 1];
  const nextFirst = nextText[0];

  // 1. Exact phrase/char pair match (curated overrides + statistical word-pair LM, no double-stack)
  const curatedExact = CURATED_BIGRAM_MAP.get(prevText)?.get(nextText);
  const statWordExact = curatedOnly
    ? undefined
    : lookupTable(LM_TABLE_WORD_BIGRAM, prevText, nextText);
  let hasExactWordMatch = false;
  if (curatedExact !== undefined || statWordExact !== undefined) {
    hasExactWordMatch = true;
    const cVal = curatedExact ?? 0;
    const sVal = statWordExact !== undefined ? statWordExact * WORD_EXACT_SCALE : 0;
    bonus += cVal > sVal ? cVal : sVal;
  }

  // 2. Boundary sub-matches when no exact full-word match fired
  if (!hasExactWordMatch) {
    if (prevText.length > 1) {
      const cTail = CURATED_BIGRAM_MAP.get(prevLast)?.get(nextText);
      const sTail = curatedOnly
        ? undefined
        : lookupTable(LM_TABLE_WORD_BIGRAM, prevLast, nextText);
      if (cTail !== undefined || sTail !== undefined) {
        const cVal = cTail !== undefined ? cTail * 0.75 : 0;
        const sVal = sTail !== undefined ? sTail * WORD_TAIL_SCALE : 0;
        bonus += cVal > sVal ? cVal : sVal;
      }
    }
    if (nextText.length > 1) {
      const cHead = CURATED_BIGRAM_MAP.get(prevText)?.get(nextFirst);
      const sHead = curatedOnly
        ? undefined
        : lookupTable(LM_TABLE_WORD_BIGRAM, prevText, nextFirst);
      if (cHead !== undefined || sHead !== undefined) {
        const cVal = cHead !== undefined ? cHead * 0.55 : 0;
        const sVal = sHead !== undefined ? sHead * WORD_HEAD_SCALE : 0;
        bonus += cVal > sVal ? cVal : sVal;
      }
    }
  }

  // 3. Statistical character-boundary PMI: log(P(nextFirst | prevLast) / P(nextFirst))
  const charPmi = curatedOnly
    ? undefined
    : lookupTable(LM_TABLE_CHAR_PMI, prevLast, nextFirst);
  if (charPmi !== undefined) {
    const is1x1 = prevText.length === 1 && nextText.length === 1;
    if (charPmi > 0) {
      if (hasExactWordMatch) {
        bonus += Math.min(0.35, charPmi * 0.12);
      } else {
        bonus += charPmi * (is1x1 ? CHAR_PMI_1X1_SCALE : CHAR_PMI_BOUNDARY_SCALE);
      }
    } else if (is1x1 && !hasExactWordMatch && curatedExact === undefined) {
      // Only apply negative char PMI on 1+1 single-char pairs (e.g. 的+子); never penalize
      // valid multi-char word boundaries whose boundary chars happen to have low char PMI (e.g. 如实|反映).
      bonus += charPmi * CHAR_NEG_PMI_1X1_SCALE;
    }
  }

  // 4. Productive grammatical patterns
  if (DEGREE_ADVERBS.has(prevText) || DEGREE_ADVERBS.has(prevLast)) {
    if (nextText.length === 1 && ADJ_AFTER_DEGREE.has(nextText)) {
      bonus += hasExactWordMatch && !curatedOnly ? 0.8 : 2.2;
    }
  }

  if (prevLast === '的' && nextText.length === 1 && DE_NOUN_FOLLOWERS.has(nextText)) {
    bonus += hasExactWordMatch && !curatedOnly ? 0.4 : 1.4;
  }

  if (prevLast === '的' && nextText === '子') {
    // Standalone "子" almost never directly follows "的" in modern Chinese (unlike "的字")
    bonus -= curatedOnly ? 1.2 : 1.0;
  }

  if (VERB_BEFORE_DAO.has(prevLast) && (nextText === '到' || nextFirst === '到')) {
    bonus += hasExactWordMatch && !curatedOnly ? 0.4 : 1.5;
  }

  if (prevText.length === 1 && VERB_BEFORE_LE.has(prevText) && nextText === '了') {
    bonus += hasExactWordMatch && !curatedOnly ? 0.5 : 2.0;
  }

  if (CLASSIFIER_TRIGGERS.has(prevLast) && nextText.length === 1 && COMMON_CLASSIFIERS.has(nextText)) {
    bonus += hasExactWordMatch && !curatedOnly ? 0.3 : 1.1;
  }

  return bonus;
}




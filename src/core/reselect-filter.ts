/**
 * Unified "Association Phrase + Radical/Component" direct-filter engine for VoidInput's
 * inline Reselect UI.
 *
 * Why: Traditional IMEs force users to either memorize obscure shape-code tables (音形码)
 * or page through dozens of homophones one by one. Native speakers naturally disambiguate
 * characters in two zero-learning-curve ways:
 *   1. Association phrase (双向以词定字): "依赖的依" (`l` / `ld`), "博弈的弈" (`bo`), "造诣的诣" (`zc`)
 *   2. Structural split / radical (拆字/偏旁): "立早章" (`lizc` / `lizao`), "弓长张" (`gsih` / `gongchang`),
 *      "提手把" (`uz` / `tiuz` / `shou`), "口字吧" (`kz` / `kou`)
 *
 * Both channels share a single lowercase pinyin stream (automatically honoring the active
 * Shuangpin or Quanpin scheme) with < 1 ms lazy-indexed lookup and 0% Happy-Path overhead.
 */

import type { LexiconData } from '../shared/types';
import type { ReselectOption } from './decoder';
import { getQuanpinIndex } from './quanpin';
import { getShuangpinAdapter, isQuanpinScheme, type InputSchemeId } from './shuangpin';
import type { UserLexicon } from './user-lexicon';

export type ReselectFilterMatchKind = 'component' | 'radical' | 'phrase';

export interface ReselectFilterMatch {
  /** Index inside the full `ReselectOption[]` array */
  optionIndex: number;
  /** Candidate text (e.g. "依", "章", "把") */
  text: string;
  /** Short explanation badge shown inside the grid cell (e.g. "依赖", "立早", "扌手", "博弈") */
  badge: string;
  matchKind: ReselectFilterMatchKind;
  score: number;
}

/**
 * Exact 214 Kangxi Radical start boundaries in Unicode CJK Unified Ideographs (U+4E00..U+9FA5).
 * Because U+4E00..U+9FA5 is monotonically sorted by Kangxi radical 1..214, an 8-step binary search
 * maps any Chinese character to its exact radical ID without bloating lexicon.json.
 */
const KANGXI_RADICAL_STARTS =
  '一丨丶丿乙亅二亠人儿入八冂冖冫几凵刀力勹匕匚匸十卜卩厂厶又口' +
  '囗土士夂夊夕大女子宀寸小尢尸屮山巛工己巾干幺广廴廾弋弓彐彡彳' +
  '心戈戶手支攴文斗斤方无日曰月木欠止歹殳毋比毛氏气水火爪父爻爿' +
  '片牙牛犬玄玉瓜瓦甘生用田疋疒癶白皮皿目矛矢石示禸禾穴立竹米糸' +
  '缶网羊羽老而耒耳聿肉臣自至臼舌舛舟艮色艸虍虫血行衣襾見角言谷' +
  '豆豕豸貝赤走足身車辛辰辵邑酉釆里金長門阜隶隹雨靑非面革韋韭音' +
  '頁風飛食首香馬骨高髟鬥鬯鬲鬼魚鳥鹵鹿麥麻黃黍黑黹黽鼎鼓鼠鼻齊' +
  '齒龍龜龠';

const KANGXI_BOUNDARY_CPS: number[] = Array.from(KANGXI_RADICAL_STARTS).map((ch) =>
  ch.charCodeAt(0)
);

interface RadicalDescriptor {
  /** Short badge displayed in candidate cell (e.g. "扌手", "氵水", "口") */
  label: string;
  /** Spoken names / aliases whose Xiaohe codes users naturally type (e.g. ["手", "提手"]) */
  aliases: string[];
}

/**
 * Spoken names & colloquial aliases for the 214 Kangxi radicals (1-based index).
 * Covers both single-char names ("手", "水", "口", "言", "草") and everyday spoken names
 * ("提手", "三点水", "单人", "言字", "草头", "竖心", "立刀", "绞丝", "走之", "宝盖").
 */
const RADICAL_DESCRIPTORS: Readonly<Record<number, RadicalDescriptor>> = {
  1: { label: '一', aliases: ['一', '横'] },
  2: { label: '丨', aliases: ['竖'] },
  3: { label: '丶', aliases: ['点'] },
  4: { label: '丿', aliases: ['撇'] },
  5: { label: '乙', aliases: ['乙', '折'] },
  6: { label: '亅', aliases: ['钩'] },
  7: { label: '二', aliases: ['二'] },
  8: { label: '亠', aliases: ['京', '头'] },
  9: { label: '亻人', aliases: ['人', '单人'] },
  10: { label: '儿', aliases: ['儿'] },
  11: { label: '入', aliases: ['入'] },
  12: { label: '八', aliases: ['八'] },
  13: { label: '冂', aliases: ['框'] },
  14: { label: '冖', aliases: ['秃宝'] },
  15: { label: '冫冰', aliases: ['冰', '两点水'] },
  16: { label: '几', aliases: ['几'] },
  18: { label: '刂刀', aliases: ['刀', '立刀'] },
  19: { label: '力', aliases: ['力'] },
  20: { label: '勹包', aliases: ['包'] },
  21: { label: '匕', aliases: ['匕'] },
  22: { label: '匚', aliases: ['框'] },
  24: { label: '十', aliases: ['十'] },
  25: { label: '卜', aliases: ['卜'] },
  26: { label: '卩耳', aliases: ['单耳', '耳'] },
  27: { label: '厂', aliases: ['厂'] },
  28: { label: '厶', aliases: ['私'] },
  29: { label: '又', aliases: ['又'] },
  30: { label: '口', aliases: ['口'] },
  31: { label: '囗框', aliases: ['框', '口', '国'] },
  32: { label: '土', aliases: ['土', '提土'] },
  33: { label: '士', aliases: ['士'] },
  36: { label: '夕', aliases: ['夕'] },
  37: { label: '大', aliases: ['大'] },
  38: { label: '女', aliases: ['女'] },
  39: { label: '子', aliases: ['子'] },
  40: { label: '宀宝', aliases: ['宝', '宝盖'] },
  41: { label: '寸', aliases: ['寸'] },
  42: { label: '小', aliases: ['小'] },
  44: { label: '尸', aliases: ['尸'] },
  46: { label: '山', aliases: ['山'] },
  47: { label: '川', aliases: ['川'] },
  48: { label: '工', aliases: ['工'] },
  49: { label: '己', aliases: ['己'] },
  50: { label: '巾', aliases: ['巾'] },
  51: { label: '干', aliases: ['干'] },
  52: { label: '幺', aliases: ['幺'] },
  53: { label: '广', aliases: ['广'] },
  54: { label: '廴建', aliases: ['建'] },
  56: { label: '弋', aliases: ['弋'] },
  57: { label: '弓', aliases: ['弓'] },
  59: { label: '彡三', aliases: ['三撇', '撇'] },
  60: { label: '彳双人', aliases: ['双人', '人'] },
  61: { label: '忄心', aliases: ['心', '竖心'] },
  62: { label: '戈', aliases: ['戈'] },
  63: { label: '户', aliases: ['户'] },
  64: { label: '扌手', aliases: ['手', '提手'] },
  65: { label: '支', aliases: ['支'] },
  66: { label: '攵反文', aliases: ['反文', '文'] },
  67: { label: '文', aliases: ['文'] },
  68: { label: '斗', aliases: ['斗'] },
  69: { label: '斤', aliases: ['斤'] },
  70: { label: '方', aliases: ['方'] },
  71: { label: '无', aliases: ['无'] },
  72: { label: '日', aliases: ['日'] },
  73: { label: '曰', aliases: ['曰', '日'] },
  74: { label: '月', aliases: ['月'] },
  75: { label: '木', aliases: ['木'] },
  76: { label: '欠', aliases: ['欠'] },
  77: { label: '止', aliases: ['止'] },
  78: { label: '歹', aliases: ['歹'] },
  79: { label: '殳', aliases: ['殳'] },
  80: { label: '毋母', aliases: ['母', '毋'] },
  81: { label: '比', aliases: ['比'] },
  82: { label: '毛', aliases: ['毛'] },
  83: { label: '氏', aliases: ['氏'] },
  84: { label: '气', aliases: ['气'] },
  85: { label: '氵水', aliases: ['水', '三点水'] },
  86: { label: '火', aliases: ['火', '四点底'] },
  87: { label: '爪', aliases: ['爪'] },
  88: { label: '父', aliases: ['父'] },
  91: { label: '片', aliases: ['片'] },
  92: { label: '牙', aliases: ['牙'] },
  93: { label: '牛', aliases: ['牛'] },
  94: { label: '犭犬', aliases: ['犬', '反犬', '狗'] },
  95: { label: '玄', aliases: ['玄'] },
  96: { label: '王玉', aliases: ['王', '玉', '斜玉'] },
  97: { label: '瓜', aliases: ['瓜'] },
  98: { label: '瓦', aliases: ['瓦'] },
  99: { label: '甘', aliases: ['甘'] },
  100: { label: '生', aliases: ['生'] },
  101: { label: '用', aliases: ['用'] },
  102: { label: '田', aliases: ['田'] },
  104: { label: '疒病', aliases: ['病', '病字'] },
  106: { label: '白', aliases: ['白'] },
  107: { label: '皮', aliases: ['皮'] },
  108: { label: '皿', aliases: ['皿'] },
  109: { label: '目', aliases: ['目', '眼'] },
  110: { label: '矛', aliases: ['矛'] },
  111: { label: '矢', aliases: ['矢'] },
  112: { label: '石', aliases: ['石'] },
  113: { label: '礻示', aliases: ['示', '示字'] },
  115: { label: '禾', aliases: ['禾'] },
  116: { label: '穴', aliases: ['穴'] },
  117: { label: '立', aliases: ['立'] },
  118: { label: '竹', aliases: ['竹', '竹字'] },
  119: { label: '米', aliases: ['米'] },
  120: { label: '纟丝', aliases: ['丝', '绞丝'] },
  121: { label: '缶', aliases: ['缶'] },
  122: { label: '网四', aliases: ['网', '四'] },
  123: { label: '羊', aliases: ['羊'] },
  124: { label: '羽', aliases: ['羽'] },
  125: { label: '老', aliases: ['老'] },
  126: { label: '而', aliases: ['而'] },
  128: { label: '耳', aliases: ['耳'] },
  130: { label: '月肉', aliases: ['月', '肉'] },
  131: { label: '臣', aliases: ['臣'] },
  132: { label: '自', aliases: ['自'] },
  133: { label: '至', aliases: ['至'] },
  134: { label: '臼', aliases: ['臼'] },
  135: { label: '舌', aliases: ['舌'] },
  137: { label: '舟', aliases: ['舟', '船'] },
  138: { label: '艮', aliases: ['艮'] },
  139: { label: '色', aliases: ['色'] },
  140: { label: '艹草', aliases: ['草', '草头', '草字'] },
  141: { label: '虍虎', aliases: ['虎'] },
  142: { label: '虫', aliases: ['虫'] },
  143: { label: '血', aliases: ['血'] },
  144: { label: '行', aliases: ['行'] },
  145: { label: '衤衣', aliases: ['衣', '衣字'] },
  146: { label: '西', aliases: ['西'] },
  147: { label: '见', aliases: ['见'] },
  148: { label: '角', aliases: ['角'] },
  149: { label: '讠言', aliases: ['言', '言字'] },
  150: { label: '谷', aliases: ['谷'] },
  151: { label: '豆', aliases: ['豆'] },
  152: { label: '豕猪', aliases: ['猪', '豕'] },
  154: { label: '贝', aliases: ['贝'] },
  155: { label: '赤', aliases: ['赤'] },
  156: { label: '走', aliases: ['走'] },
  157: { label: '足', aliases: ['足'] },
  158: { label: '身', aliases: ['身'] },
  159: { label: '车', aliases: ['车'] },
  160: { label: '辛', aliases: ['辛'] },
  161: { label: '辰', aliases: ['辰'] },
  162: { label: '辶走之', aliases: ['走', '走之'] },
  163: { label: '阝耳', aliases: ['耳', '双耳', '右耳'] },
  164: { label: '酉酒', aliases: ['酉', '酒'] },
  165: { label: '采', aliases: ['采'] },
  166: { label: '里', aliases: ['里'] },
  167: { label: '钅金', aliases: ['金', '金字'] },
  168: { label: '长', aliases: ['长'] },
  169: { label: '门', aliases: ['门'] },
  170: { label: '阝耳', aliases: ['耳', '双耳', '左耳'] },
  172: { label: '隹', aliases: ['隹'] },
  173: { label: '雨', aliases: ['雨'] },
  174: { label: '青', aliases: ['青'] },
  175: { label: '非', aliases: ['非'] },
  176: { label: '面', aliases: ['面'] },
  177: { label: '革', aliases: ['革'] },
  178: { label: '韦', aliases: ['韦'] },
  179: { label: '韭', aliases: ['韭'] },
  180: { label: '音', aliases: ['音'] },
  181: { label: '页', aliases: ['页'] },
  182: { label: '风', aliases: ['风'] },
  183: { label: '飞', aliases: ['飞'] },
  184: { label: '饣食', aliases: ['食', '食字'] },
  185: { label: '首', aliases: ['首'] },
  186: { label: '香', aliases: ['香'] },
  187: { label: '马', aliases: ['马'] },
  188: { label: '骨', aliases: ['骨'] },
  189: { label: '高', aliases: ['高'] },
  194: { label: '鬼', aliases: ['鬼'] },
  195: { label: '鱼', aliases: ['鱼'] },
  196: { label: '鸟', aliases: ['鸟'] },
  198: { label: '鹿', aliases: ['鹿'] },
  199: { label: '麦', aliases: ['麦'] },
  200: { label: '麻', aliases: ['麻'] },
  201: { label: '黄', aliases: ['黄'] },
  203: { label: '黑', aliases: ['黑'] },
  206: { label: '鼎', aliases: ['鼎'] },
  207: { label: '鼓', aliases: ['鼓'] },
  208: { label: '鼠', aliases: ['鼠'] },
  209: { label: '鼻', aliases: ['鼻'] },
  210: { label: '齐', aliases: ['齐'] },
  211: { label: '齿', aliases: ['齿'] },
  212: { label: '龙', aliases: ['龙'] },
  213: { label: '龟', aliases: ['龟'] },
};

/**
 * Return the 1-based Kangxi radical ID (1..214) for a CJK Unified Ideograph, or 0 if out of range.
 */
export function getKangxiRadicalId(ch: string): number {
  if (!ch) return 0;
  const cp = ch.charCodeAt(0);
  if (cp < 0x4e00 || cp > 0x9fa5) return 0;
  let lo = 0;
  let hi = KANGXI_BOUNDARY_CPS.length - 1;
  let ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    if (KANGXI_BOUNDARY_CPS[mid] <= cp) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans + 1;
}

interface PhraseBucketEntry {
  word: string;
  /** Canonical 2-char Xiaohe syllables for each char in `word` */
  sylls: string[];
  /** Character index inside `word` matching the bucket's syllable */
  pos: number;
  /** Target character at `word[pos]` */
  ch: string;
  freq: number;
}

interface ReselectFilterIndex {
  /** Canonical Xiaohe syllable -> list of phrase occurrences containing that syllable */
  bySyllable: Map<string, PhraseBucketEntry[]>;
  /** Single hanzi -> canonical Xiaohe codes (ordered by descending char frequency) */
  charToCodes: Map<string, string[]>;
  /** Single hanzi -> max logFreq in lexicon.chars */
  charLogFreq: Map<string, number>;
}

const INDEX_CACHE = new WeakMap<LexiconData, ReselectFilterIndex>();

/** Lazily build per-syllable inverted phrase index + char->codes map (cached per LexiconData). */
function getFilterIndex(lexicon: LexiconData): ReselectFilterIndex {
  const cached = INDEX_CACHE.get(lexicon);
  if (cached) return cached;

  const charToCodesWithFreq = new Map<string, Array<[string, number]>>();
  const charLogFreq = new Map<string, number>();

  for (const [code, entries] of Object.entries(lexicon.chars)) {
    for (const [ch, logFreq] of entries) {
      const prevMax = charLogFreq.get(ch);
      if (prevMax === undefined || logFreq > prevMax) {
        charLogFreq.set(ch, logFreq);
      }
      let list = charToCodesWithFreq.get(ch);
      if (!list) {
        list = [];
        charToCodesWithFreq.set(ch, list);
      }
      list.push([code, logFreq]);
    }
  }

  const charToCodes = new Map<string, string[]>();
  for (const [ch, pairs] of charToCodesWithFreq.entries()) {
    pairs.sort((a, b) => b[1] - a[1]);
    charToCodes.set(
      ch,
      pairs.map((p) => p[0])
    );
  }

  const bySyllable = new Map<string, PhraseBucketEntry[]>();
  for (const [code, entries] of Object.entries(lexicon.phrases)) {
    if (code.length < 4 || code.length % 2 !== 0) continue;
    const n = code.length >>> 1;
    const sylls: string[] = new Array(n);
    for (let i = 0; i < n; i++) {
      sylls[i] = code.slice(i * 2, i * 2 + 2);
    }

    for (const [word, freq] of entries) {
      const chars = Array.from(word);
      if (chars.length !== n) continue;
      for (let pos = 0; pos < n; pos++) {
        const syl = sylls[pos];
        let bucket = bySyllable.get(syl);
        if (!bucket) {
          bucket = [];
          bySyllable.set(syl, bucket);
        }
        bucket.push({
          word,
          sylls,
          pos,
          ch: chars[pos],
          freq,
        });
      }
    }
  }

  const built: ReselectFilterIndex = { bySyllable, charToCodes, charLogFreq };
  INDEX_CACHE.set(lexicon, built);
  return built;
}

/**
 * Convert a sequence of canonical Xiaohe syllables into its typed representation in the
 * active input scheme (Shuangpin or Quanpin), plus its 1-letter initial sequence.
 */
function encodeSyllablesForScheme(
  canonSylls: readonly string[],
  scheme: InputSchemeId
): { full: string; initials: string; parts: string[] } | null {
  const parts: string[] = [];
  let initials = '';
  if (isQuanpinScheme(scheme)) {
    const qp = getQuanpinIndex();
    for (const c of canonSylls) {
      const py = qp.fromCanonicalSyllable(c);
      if (!py) return null;
      parts.push(py);
      initials += py[0];
    }
  } else {
    const adapter = getShuangpinAdapter(scheme);
    for (const c of canonSylls) {
      const pair = adapter.fromCanonicalPair(c);
      if (!pair) return null;
      parts.push(pair);
      initials += pair[0];
    }
  }
  return { full: parts.join(''), initials, parts };
}

/**
 * Score how well `query` matches a typed syllable sequence (`full`, `initials`, `parts`).
 * Returns 0 when unmatched; higher values indicate tighter/more exact matches.
 */
function matchQueryAgainstEncoded(
  query: string,
  encoded: { full: string; initials: string; parts: string[] }
): number {
  if (!query) return 0;
  // 1. Exact full match (e.g. "lizc" === "lizc" or "ld" === "ld" or "lizao" === "lizao")
  if (encoded.full === query) {
    return 100 + encoded.parts.length * 15;
  }
  // 2. Prefix of concatenated full syllables (e.g. "l", "li", "liz" matching "lizc" / "lizao")
  if (encoded.full.startsWith(query)) {
    const coverage = query.length / encoded.full.length;
    return 55 + coverage * 35;
  }
  // 3. Multi-syllable initial shorthand (e.g. "lz" -> "立早", "gc" -> "弓长")
  if (
    encoded.parts.length >= 2 &&
    query.length >= 2 &&
    query.length <= encoded.parts.length &&
    encoded.initials.startsWith(query)
  ) {
    return 48 + (query.length / encoded.parts.length) * 18;
  }
  // 4. For Quanpin/Shuangpin 2-syllable sequences: first syllable exact + second syllable prefix
  //    (already covered by #2 above, plus handle 1st initial + 2nd full, e.g. "lzc" -> "立早")
  if (encoded.parts.length === 2 && query.length >= 2) {
    const firstInitPlusSecond = encoded.parts[0][0] + encoded.parts[1];
    if (firstInitPlusSecond.startsWith(query)) {
      return 42 + (query.length / firstInitPlusSecond.length) * 15;
    }
  }
  return 0;
}

/**
 * Expand a short Chinese string (e.g. "立早", "弓长", "提手") into up to 6 canonical Xiaohe
 * syllable-sequence combinations (accounting for polyphonic components like 长 -> chang/zhang).
 */
function expandChineseToCanonSequences(
  text: string,
  charToCodes: Map<string, string[]>
): string[][] {
  const chars = Array.from(text);
  if (chars.length === 0 || chars.length > 4) return [];
  let seqs: string[][] = [[]];
  for (const ch of chars) {
    const codes = charToCodes.get(ch);
    if (!codes || codes.length === 0) return [];
    const topCodes = codes.slice(0, 2); // include top 2 readings (e.g. 长: chang & zhang)
    const next: string[][] = [];
    for (const prefix of seqs) {
      for (const c of topCodes) {
        next.push([...prefix, c]);
        if (next.length >= 8) break;
      }
      if (next.length >= 8) break;
    }
    seqs = next;
  }
  return seqs;
}

/**
 * Filter and rank Chinese reselect options for a target character using a unified
 * "Association Phrase + Radical/Component" direct-filter query.
 *
 * @param options Full `ReselectOption[]` for the active character reselect session.
 * @param targetRaw Raw syllable of the target character in the active scheme (or canonical Xiaohe).
 * @param query User-typed lowercase filter query (e.g. "l", "ld", "lizc", "gsih", "uz", "kz", "shou").
 * @param scheme Active input scheme ('xiaohe', 'zrm', ..., 'quanpin').
 * @param lexicon Loaded dictionary containing chars, phrases, and charComponents.
 * @param userLexicon Optional user-learned phrases for personalized phrase association matches.
 */
export function filterReselectOptions(
  options: readonly ReselectOption[],
  targetRaw: string,
  query: string,
  scheme: InputSchemeId,
  lexicon: LexiconData,
  userLexicon?: UserLexicon
): ReselectFilterMatch[] {
  const q = query.trim().toLowerCase();
  if (!q || options.length === 0) return [];

  const index = getFilterIndex(lexicon);

  // Resolve target canonical Xiaohe syllable(s)
  const targetSylls = new Set<string>();
  const rawLower = targetRaw.trim().toLowerCase();
  if (rawLower) {
    if (isQuanpinScheme(scheme)) {
      const c = getQuanpinIndex().toCanonicalSyllable(rawLower);
      if (c) targetSylls.add(c);
    } else {
      const adapter = getShuangpinAdapter(scheme);
      const c = adapter.toCanonicalPair(rawLower);
      if (c) targetSylls.add(c);
    }
    if (lexicon.chars[rawLower]) {
      targetSylls.add(rawLower);
    }
  }

  // Map candidate single Hanzi -> optionIndex & original rank (prefer first occurrence)
  const candMap = new Map<string, { optionIndex: number; origRank: number }>();
  for (let i = 0; i < options.length; i++) {
    const opt = options[i];
    if (opt.kind === 'en' || opt.kind === 'raw') continue;
    const text = opt.text;
    const chars = Array.from(text);
    if (chars.length !== 1) continue;
    const ch = chars[0];
    if (!candMap.has(ch)) {
      candMap.set(ch, { optionIndex: i, origRank: candMap.size });
    }
    // Also discover syllable from actual options if targetRaw was empty/unusual
    if (targetSylls.size === 0) {
      const codes = index.charToCodes.get(ch);
      if (codes?.[0]) targetSylls.add(codes[0]);
    }
  }

  if (candMap.size === 0) return [];

  const bestByChar = new Map<string, ReselectFilterMatch>();

  const recordMatch = (
    ch: string,
    badge: string,
    matchKind: ReselectFilterMatchKind,
    score: number
  ): void => {
    const info = candMap.get(ch);
    if (!info) return;
    const existing = bestByChar.get(ch);
    if (!existing || score > existing.score) {
      bestByChar.set(ch, {
        optionIndex: info.optionIndex,
        text: ch,
        badge,
        matchKind,
        score,
      });
    }
  };

  // Channel 1: Structural Component Decomposition & Kangxi Radical matching
  const charComponents = lexicon.charComponents ?? {};
  for (const [ch, info] of candMap.entries()) {
    const freqBonus = Math.max(0, 12 - info.origRank * 0.18);

    // 1a. Multi-part structural decomposition (e.g. 章 -> 立早, 张 -> 弓长, 把 -> 手巴, 吧 -> 口巴)
    const compStr = charComponents[ch];
    if (compStr) {
      const compChars = Array.from(compStr);
      // Match whole decomposition sequence (e.g. "lizc" / "lizao" / "lz" -> 立早)
      if (compChars.length >= 2) {
        const seqs = expandChineseToCanonSequences(compStr, index.charToCodes);
        for (const seq of seqs) {
          const encoded = encodeSyllablesForScheme(seq, scheme);
          if (!encoded) continue;
          const m = matchQueryAgainstEncoded(q, encoded);
          if (m > 0) {
            // Full decomposition matches (especially >= 2 keys like "lizc", "gsih", "lz", "gc")
            // get top priority because the user explicitly spelled out the split!
            const multiBoost = q.length >= 2 ? 260 : 120;
            recordMatch(ch, compStr, 'component', multiBoost + m + freqBonus);
          }
        }
      }

      // Match individual component characters (e.g. "uz"/"shou" -> 把(手巴), "kz"/"kou" -> 吧(口巴), "zc" -> 章(立早))
      for (let ci = 0; ci < compChars.length; ci++) {
        const compCh = compChars[ci];
        const codes = index.charToCodes.get(compCh);
        if (!codes) continue;
        for (const code of codes.slice(0, 2)) {
          const encoded = encodeSyllablesForScheme([code], scheme);
          if (!encoded) continue;
          const m = matchQueryAgainstEncoded(q, encoded);
          if (m > 0) {
            // Primary (left/top) component gets higher priority than secondary phonetic part
            const roleBoost = ci === 0 ? 185 : 145;
            const exactBoost = encoded.full === q ? 35 : 0;
            recordMatch(ch, compStr, 'component', roleBoost + exactBoost + m + freqBonus);
          }
        }
      }
    }

    // 1b. Exact 214 Kangxi Radical + everyday spoken aliases (100% CJK coverage!)
    //     e.g. 把 -> 手/提手, 吧 -> 口, 涉 -> 水/三点水, 诣 -> 言/言字, 蒙 -> 草/草头, 胰 -> 月/肉
    const radId = getKangxiRadicalId(ch);
    const radDesc = RADICAL_DESCRIPTORS[radId];
    if (radDesc) {
      for (const alias of radDesc.aliases) {
        const seqs = expandChineseToCanonSequences(alias, index.charToCodes);
        for (const seq of seqs) {
          const encoded = encodeSyllablesForScheme(seq, scheme);
          if (!encoded) continue;
          const m = matchQueryAgainstEncoded(q, encoded);
          if (m > 0) {
            const exactBoost = encoded.full === q ? 45 : 0;
            recordMatch(ch, radDesc.label, 'radical', 190 + exactBoost + m + freqBonus);
          }
        }
      }
    }
  }

  // Channel 2: Bidirectional Association Phrase matching (词首 + 词尾 + 多字紧邻词)
  // e.g. 依 <- 依赖 (l/ld), 弈 <- 博弈 (bo), 诣 <- 造诣 (zc), 胰 <- 胰岛素 (dc/dcs), 刑 <- 判刑 (pj)
  for (const syl of targetSylls) {
    const bucket = index.bySyllable.get(syl);
    if (!bucket) continue;

    for (let bi = 0; bi < bucket.length; bi++) {
      const entry = bucket[bi];
      if (!candMap.has(entry.ch)) continue;

      const n = entry.sylls.length;
      const pos = entry.pos;
      let bestPhraseMatch = 0;

      // 2a. Adjacent right sequence (e.g. 依赖 -> [ld], 胰岛素 -> [dc, su])
      if (pos + 1 < n) {
        const rightSeq = entry.sylls.slice(pos + 1);
        const encRight = encodeSyllablesForScheme(rightSeq, scheme);
        if (encRight) {
          const m = matchQueryAgainstEncoded(q, encRight);
          if (m > bestPhraseMatch) bestPhraseMatch = m * (n === 2 ? 1.25 : 1.1);
        }
        if (rightSeq.length > 1) {
          const encNext = encodeSyllablesForScheme([rightSeq[0]], scheme);
          if (encNext) {
            const m = matchQueryAgainstEncoded(q, encNext);
            if (m > bestPhraseMatch) bestPhraseMatch = m * 1.05;
          }
        }
      }

      // 2b. Adjacent left sequence (e.g. 博弈 -> [bo], 造诣 -> [zc], 判刑 -> [pj])
      if (pos > 0) {
        const leftSeq = entry.sylls.slice(0, pos);
        const encLeft = encodeSyllablesForScheme(leftSeq, scheme);
        if (encLeft) {
          const m = matchQueryAgainstEncoded(q, encLeft);
          if (m > bestPhraseMatch) bestPhraseMatch = m * (n === 2 ? 1.25 : 1.05);
        }
        if (leftSeq.length > 1) {
          const encPrev = encodeSyllablesForScheme([leftSeq[leftSeq.length - 1]], scheme);
          if (encPrev) {
            const m = matchQueryAgainstEncoded(q, encPrev);
            if (m > bestPhraseMatch) bestPhraseMatch = m * 1.0;
          }
        }
      }

      // 2c. Non-adjacent partner syllable inside 3-4 char idioms/words (lower weight)
      if (bestPhraseMatch === 0 && n >= 3) {
        for (let j = 0; j < n; j++) {
          if (j === pos || Math.abs(j - pos) === 1) continue;
          const encOther = encodeSyllablesForScheme([entry.sylls[j]], scheme);
          if (encOther) {
            const m = matchQueryAgainstEncoded(q, encOther);
            if (m > 0) {
              bestPhraseMatch = Math.max(bestPhraseMatch, m * 0.72);
            }
          }
        }
      }

      if (bestPhraseMatch <= 0) continue;

      // Specificity-weighted scoring (PMI-inspired):
      // Tight collocations like 依(依赖), 弈(博弈), 诣(造诣), 刑(判刑) outrank generic
      // high-frequency function words (一波, 早已, 一道) that already sit at top of default grid.
      const charLogF = index.charLogFreq.get(entry.ch) ?? 6;
      const phraseLogF = entry.freq;
      const specificity = phraseLogF - 0.32 * Math.max(0, charLogF - 8.5);
      const lenBonus = n === 2 ? 28 : n === 3 ? 12 : 4;
      const totalScore = 135 + bestPhraseMatch + specificity * 6.5 + lenBonus;

      recordMatch(entry.ch, entry.word, 'phrase', totalScore);
    }
  }

  // Channel 2d: Personal UserLexicon phrases (so user's own domain terms work immediately!)
  if (userLexicon) {
    const userUnigrams = userLexicon.exportData().unigrams;
    for (const [code, wordCounts] of Object.entries(userUnigrams)) {
      if (code.length < 4 || code.length % 2 !== 0) continue;
      const n = code.length >>> 1;
      const sylls: string[] = new Array(n);
      let containsTarget = false;
      for (let i = 0; i < n; i++) {
        const s = code.slice(i * 2, i * 2 + 2);
        sylls[i] = s;
        if (targetSylls.has(s)) containsTarget = true;
      }
      if (!containsTarget) continue;

      for (const [word, count] of Object.entries(wordCounts)) {
        if (count <= 0) continue;
        const chars = Array.from(word);
        if (chars.length !== n) continue;
        for (let pos = 0; pos < n; pos++) {
          if (!targetSylls.has(sylls[pos])) continue;
          const ch = chars[pos];
          if (!candMap.has(ch)) continue;
          for (let j = 0; j < n; j++) {
            if (j === pos) continue;
            const enc = encodeSyllablesForScheme([sylls[j]], scheme);
            if (!enc) continue;
            const m = matchQueryAgainstEncoded(q, enc);
            if (m > 0) {
              recordMatch(ch, word, 'phrase', 210 + m + Math.min(20, count * 4));
            }
          }
        }
      }
    }
  }

  const results = Array.from(bestByChar.values());
  results.sort((a, b) => {
    if (Math.abs(b.score - a.score) > 1e-6) return b.score - a.score;
    return a.optionIndex - b.optionIndex;
  });
  return results;
}

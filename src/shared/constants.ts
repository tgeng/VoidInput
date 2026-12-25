import {
  getShuangpinAdapter,
  type InputSchemeId,
} from '../core/shuangpin';
import type { DecodedSegment, SegmentLang, VoidInputSettings } from './types';

export const STORAGE_KEY_SETTINGS = 'voidinput:settings:v1';
export const STORAGE_KEY_SITE_STATES = 'voidinput:siteStates:v1';
export const STORAGE_KEY_USER_LEXICON = 'voidinput:userLexicon:v1';

/** Keywords that introduce or conclude ASCII code statements where trailing `;` stays literal. */
export const CODE_STATEMENT_KEYWORDS: ReadonlySet<string> = new Set([
  'return', 'let', 'const', 'var', 'int', 'float', 'double', 'string', 'bool', 'boolean',
  'void', 'char', 'long', 'short', 'unsigned', 'struct', 'enum', 'class', 'interface',
  'type', 'import', 'export', 'new', 'throw', 'await', 'yield', 'delete',
  'typeof', 'sizeof', 'break', 'continue', 'goto', 'print',
  'printf', 'echo', 'package',
]);

/**
 * Returns true when `lineBeforeClause` ends right after an ASCII operator/delimiter or
 * a space-terminated identifier in pure-ASCII / code-keyword context.
 */
export function isTrailingAsciiCodeClauseBoundary(
  lineBeforeClause: string,
  hasChineseContext: boolean
): boolean {
  if (!lineBeforeClause) return false;
  if (/[A-Za-z0-9_'"\]})]\s*[=<>+\-*/&|,;(\[{:]\s*$/.test(lineBeforeClause)) {
    return true;
  }
  const trailingWordMatch = lineBeforeClause.match(/([A-Za-z_][A-Za-z0-9_]*)\s+$/);
  if (trailingWordMatch) {
    return (
      !hasChineseContext ||
      CODE_STATEMENT_KEYWORDS.has(trailingWordMatch[1].toLowerCase())
    );
  }
  return false;
}

export const DEFAULT_SETTINGS: VoidInputSettings = {
  defaultActive: true,
  enableGoogleDocs: true,
  pinyinScheme: 'xiaohe',
  fuzzyPinyin: [],
  toggleHotkey: 'ctrl-space',
  secondaryHotkey: 'alt-shift-v',
  reselectHotkey: 'Shift',
  caretIndicatorStyle: 'pill-dot',
  autoSpaceCjkLatin: true,
  autoPunctuation: true,
  aiBackend: 'auto',
  openjevUrl: 'http://127.0.0.1:8765',
  openjevModel: 'openjev-local',
  openjevMinConfidence: 0.55,
  logCorrections: false,
  ollamaUrl: 'http://127.0.0.1:11434',
  ollamaModel: 'qwen2.5:0.5b',
  rescoreDelayMs: 150,
  customHotwords: [],
};

export const CHINESE_PUNCTUATION_MAP: Record<string, string> = {
  ',': '，',
  '.': '。',
  '?': '？',
  '!': '！',
  ';': '；',
  ':': '：',
  '(': '（',
  ')': '）',
  '<': '《',
  '>': '》',
  '\\': '、',
};

export const ZH_TO_ASCII_PUNCTUATION_MAP: Record<string, string> = Object.fromEntries(
  Object.entries(CHINESE_PUNCTUATION_MAP).map(([ascii, zh]) => [zh, ascii])
);

/**
 * Common file extensions and TLDs immediately glued after `.` (strictly excluding `de`, `me`
 * which frequently begin Chinese words `的`/`么`). Used for dynamic glued `.` reversal & decoding.
 */
export const ASCII_DOT_SUFFIXES: ReadonlySet<string> = new Set([
  'py', 'ts', 'tsx', 'js', 'jsx', 'mjs', 'cjs', 'mts', 'cts',
  'json', 'jsonl', 'md', 'mdx', 'rs', 'sh', 'bash', 'zsh',
  'cpp', 'cc', 'hpp', 'cs', 'kt', 'rb', 'php', 'vue',
  'css', 'scss', 'html', 'htm', 'xml', 'yaml', 'yml', 'toml',
  'ini', 'cfg', 'conf', 'env', 'sql', 'csv', 'txt', 'log',
  'pb', 'proto', 'wasm', 'lock', 'go', 'java',
  'png', 'jpg', 'jpeg', 'gif', 'svg', 'webp', 'pdf', 'zip', 'tar', 'gz',
  'com', 'org', 'net', 'io', 'dev', 'app', 'edu', 'gov',
]);

/**
 * Extensions / TLDs recognized at the tail of an existing dotted filename/domain
 * (e.g. `src/core/decoder.ts.` -> sentence-final period converts to `。`).
 */
export const KNOWN_FILE_EXTENSIONS: ReadonlySet<string> = new Set([
  ...ASCII_DOT_SUFFIXES,
  'c', 'h', 'hh', 'cxx', 'hxx', 'swift', 'scala', 'r', 'lua', 'pl',
]);

/**
 * Known high-collision bilingual homographs between English words and Xiaohe Shuangpin codes.
 * Layer 1 marks these uncertain so Layer 2 (context/SLM) resolves them bidirectionally.
 */
export const BILINGUAL_HOMOGRAPHS: Record<string, { en: string; zh: string[] }> = {
  name: { en: 'name', zh: ['那么', '那没'] },
  code: { en: 'code', zh: ['错的', '措辞'] },
  like: { en: 'like', zh: ['立刻', '理科', '利克'] },
  data: { en: 'data', zh: ['打他', '大塔'] },
  side: { en: 'side', zh: ['似的', '死的'] },
  done: { en: 'done', zh: ['多呢'] },
  line: { en: 'line', zh: ['里呢', '理呢'] },
  time: { en: 'time', zh: ['提么'] },
  made: { en: 'made', zh: ['吗的', '码的'] },
  mode: { en: 'mode', zh: ['摸的', '磨的'] },
  node: { en: 'node', zh: ['诺的'] },
  page: { en: 'page', zh: ['怕个', '爬个'] },
  path: { en: 'path', zh: ['怕烫'] },
  role: { en: 'role', zh: ['弱了', '若了'] },
  rule: { en: 'rule', zh: ['入了', '如了'] },
  sale: { en: 'sale', zh: ['撒了', '洒了'] },
  ui: { en: 'UI', zh: ['是', '时', '事', '使'] },
  ai: { en: 'AI', zh: ['爱', '矮'] },
  go: { en: 'Go', zh: ['过', '国', '果'] },
  do: { en: 'do', zh: ['多', '朵'] },
  he: { en: 'he', zh: ['和', '合', '何', '喝'] },
  me: { en: 'me', zh: ['么'] },
  no: { en: 'no', zh: ['诺'] },
  so: { en: 'so', zh: ['所', '锁'] },
  to: { en: 'to', zh: ['拖', '托'] },
};

export const AI_SETTLED_CONFIDENCE_THRESHOLD = 0.85;
export const AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD = 0.75;
export const AI_HYSTERESIS_MIN_CONFIDENCE = 0.65;
export const AI_HYSTERESIS_MARGIN = 0.12;
export const SENTENCE_STOP_RE = /(?:\.(?=\s|$)|[。!！?？\n])/;

export interface AiSettledCheckableSegment {
  raw?: string;
  userLocked: boolean;
  uncertain?: boolean;
  aiPass2Verified?: boolean;
  aiConfidence?: number;
  aiHadRightContext?: boolean;
  aiRightContextLen?: number;
}

/**
 * Truncate trailing context before the first sentence boundary so characters in
 * subsequent sentences never inflate the current sentence's right-context count.
 */
export function sliceTrailingSameSentence(trailing?: string): string {
  if (!trailing) return '';
  const m = SENTENCE_STOP_RE.exec(trailing);
  return m ? trailing.slice(0, m.index) : trailing;
}

/**
 * Count non-punctuation alphanumeric/CJK characters in a context snippet.
 */
export function countNonPunctChars(text?: string): number {
  if (!text) return 0;
  return [...text.replace(/[^\u4e00-\u9fffA-Za-z0-9]/g, '')].length;
}

/**
 * Count non-punctuation characters in the same sentence portion of external trailing text.
 */
export function countSameSentenceTrailingChars(trailing?: string): number {
  return countNonPunctChars(sliceTrailingSameSentence(trailing));
}

/**
 * Count non-punctuation, non-raw characters strictly to the right of `segIndex`.
 */
export function countRightNonPunctChars(
  segments: ReadonlyArray<{ lang: SegmentLang; text: string }>,
  segIndex: number
): number {
  let count = 0;
  for (let i = segIndex + 1; i < segments.length; i++) {
    const s = segments[i];
    if (s.lang === 'punct' || s.lang === 'raw') continue;
    const trimmed = s.text.trim();
    if (!trimmed) continue;
    count += [...trimmed].length;
  }
  return count;
}

/**
 * Count total non-punctuation right-hand context characters for `segIndex`, combining
 * subsequent segments within the clause with external trailing right context.
 */
export function countRightContextChars(
  segments: ReadonlyArray<{ lang: SegmentLang; text: string }>,
  segIndex: number,
  trailingNonPunctChars = 0
): number {
  return countRightNonPunctChars(segments, segIndex) + Math.max(0, trailingNonPunctChars);
}

/**
 * A segment is settled once Pass-2 OpenJev evaluated it at >= 0.85 confidence with
 * at least 2 non-punct right-hand characters and the right-hand context has not grown
 * since that evaluation (unless well-anchored with >= 5 right chars at >= 0.90 confidence).
 */
export function isSettledAiSegment(
  seg: AiSettledCheckableSegment,
  segIndex: number,
  totalSegments: number,
  segments?: ReadonlyArray<{ lang: SegmentLang; text: string }>,
  scheme: InputSchemeId = 'xiaohe',
  trailingNonPunctChars = 0
): boolean {
  const effectiveTrailing = Math.max(0, trailingNonPunctChars);
  if (seg.userLocked) return false;
  if (seg.uncertain) return false;
  if (seg.aiPass2Verified !== true) return false;
  if ((seg.aiConfidence ?? 0) < AI_SETTLED_CONFIDENCE_THRESHOLD) return false;
  if (seg.aiHadRightContext !== true) return false;
  if (segIndex >= totalSegments - 1 && effectiveTrailing === 0) return false;

  const isHomograph = seg.raw ? isBilingualHomographRaw(seg.raw, scheme) : false;
  const prevRightLen = seg.aiRightContextLen;
  if (prevRightLen === undefined) {
    if (isHomograph) return false;
    if (segments) {
      return countRightContextChars(segments, segIndex, effectiveTrailing) >= 2;
    }
    return true;
  }
  if (prevRightLen < 2) return false;
  if (segments) {
    const currentRightChars = countRightContextChars(segments, segIndex, effectiveTrailing);
    if (currentRightChars < 2) return false;
    const wellAnchored =
      seg.aiHadRightContext === true &&
      (seg.aiConfidence ?? 0) >= 0.90 &&
      prevRightLen >= 5;
    if (!wellAnchored && currentRightChars > prevRightLen) {
      return false;
    }
  }
  return true;
}

export interface CasingCheckableSegment {
  lang: SegmentLang;
  raw: string;
  alternatives: string[];
}

export const CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE: Record<string, string[]> = {
  er: ['而', '儿', '二'],
  en: ['嗯', '恩'],
  ao: ['奥', '澳'],
  ah: ['昂'],
  ui: ['是', '时', '事', '使'],
  ai: ['爱', '矮'],
  go: ['过', '国', '果'],
  do: ['多', '朵'],
  he: ['和', '合', '何', '喝'],
  me: ['么'],
  no: ['诺'],
  so: ['所', '锁'],
  to: ['拖', '托'],
  an: ['安', '案', '按'],
  is: ['冲', '充'],
  ug: ['生', '声', '省'],
  uv: ['水', '谁', '税'],
  uh: ['上', '商', '伤'],
  vg: ['正', '整', '证'],
  ig: ['成', '城', '程'],
  ih: ['常', '长', '场'],
  vs: ['中', '种', '重'],
  vy: ['准'],
  vi: ['之', '知', '只'],
  bk: ['并', '兵'],
  mk: ['明', '名'],
  mb: ['民', '敏'],
  if: ['陈', '沉'],
  iy: ['春', '纯'],
  ii: ['吃', '持', '池', '迟'],
  vh: ['长', '张', '章', '掌'],
  uj: ['山', '善', '删', '闪'],
  uy: ['顺', '瞬'],
  vl: ['装', '状', '撞', '壮'],
  vv: ['追', '坠', '缀'],
  bb: ['宾', '滨'],
  iv: ['吹', '垂', '锤'],
  vd: ['债', '宅', '摘'],
  ud: ['晒', '筛'],
  id: ['拆', '柴', '差'],
  iz: ['抽', '仇', '筹', '丑'],
};

const EN_DISPLAY_BY_LOWER: Record<string, string> = {
  ui: 'UI',
  ai: 'AI',
  go: 'Go',
};

const SCHEME_COLLIDING_EN_2_LETTER = new Set([
  'or', 'of', 'ok', 'oh', 'in', 'is', 'it', 'at', 'as', 'us',
  'by', 'my', 'an', 'up', 'am', 'to', 'do', 'go', 'he', 'me',
  'no', 'so', 'ui', 'ai',
]);

const QUANPIN_BILINGUAL_HOMOGRAPHS: Record<string, { en: string; zh: string[] }> = {
  you: { en: 'you', zh: ['有', '又', '由', '游'] },
  can: { en: 'can', zh: ['参', '残', '餐', '惨'] },
  man: { en: 'man', zh: ['慢', '满', '漫', '蛮'] },
  she: { en: 'she', zh: ['设', '社', '射', '舍'] },
  he: { en: 'he', zh: ['和', '合', '何', '河'] },
  me: { en: 'me', zh: ['么', '麽'] },
  an: { en: 'an', zh: ['按', '安', '暗', '案'] },
  ai: { en: 'AI', zh: ['爱', '矮', '艾'] },
  run: { en: 'run', zh: ['润'] },
  sun: { en: 'sun', zh: ['孙', '损', '笋'] },
  men: { en: 'men', zh: ['们', '门', '闷'] },
  long: { en: 'long', zh: ['龙', '隆', '笼'] },
  song: { en: 'song', zh: ['送', '松', '宋'] },
  hang: { en: 'hang', zh: ['行', '航', '杭'] },
  ping: { en: 'ping', zh: ['平', '评', '屏', '瓶'] },
  fan: { en: 'fan', zh: ['反', '烦', '饭', '翻'] },
  ban: { en: 'ban', zh: ['半', '办', '版', '班'] },
  pan: { en: 'pan', zh: ['盘', '判', '盼'] },
  pin: { en: 'pin', zh: ['品', '拼', '频'] },
  gun: { en: 'gun', zh: ['滚', '棍'] },
  die: { en: 'die', zh: ['跌', '叠', '爹'] },
  lie: { en: 'lie', zh: ['列', '烈', '裂'] },
  tie: { en: 'tie', zh: ['贴', '铁'] },
  pie: { en: 'pie', zh: ['撇'] },
  pen: { en: 'pen', zh: ['喷', '盆'] },
  bang: { en: 'bang', zh: ['帮', '棒', '绑'] },
  gang: { en: 'gang', zh: ['刚', '港', '钢'] },
  ran: { en: 'ran', zh: ['然', '燃', '染'] },
  dan: { en: 'dan', zh: ['但', '单', '淡', '蛋'] },
  ken: { en: 'ken', zh: ['肯', '啃'] },
  nan: { en: 'nan', zh: ['难', '男', '南'] },
  gui: { en: 'gui', zh: ['贵', '规', '归', '鬼'] },
  ha: { en: 'ha', zh: ['哈'] },
  like: { en: 'like', zh: ['立刻', '理科'] },
  name: { en: 'name', zh: ['那么', '那没'] },
  shanghai: { en: 'shanghai', zh: ['上海', '伤害'] },
  side: { en: 'side', zh: ['似的', '死的'] },
  made: { en: 'made', zh: ['码的', '马的'] },
};

/**
 * Resolve scheme-aware bilingual homograph metadata for `raw`.
 * In `'xiaohe'`, delegates directly to `BILINGUAL_HOMOGRAPHS`; in `'quanpin'`,
 * resolves high-frequency single-syllable & phrase Quanpin collisions; in other
 * Shuangpin schemes, excludes invalid Xiaohe-only collisions while adding
 * scheme-specific 2-letter collisions (e.g. `or/of/ok/oh` in Microsoft/Sogou).
 */
export function getBilingualHomographForScheme(
  raw: string,
  scheme: InputSchemeId = 'xiaohe'
): { en: string; zh: string[] } | undefined {
  if (!raw || /[A-Z]/.test(raw)) return undefined;
  const lower = raw.toLowerCase();
  if (scheme === 'quanpin') {
    return QUANPIN_BILINGUAL_HOMOGRAPHS[lower];
  }
  if (scheme === 'xiaohe') {
    return BILINGUAL_HOMOGRAPHS[lower];
  }
  const adapter = getShuangpinAdapter(scheme);
  const baseHomo = BILINGUAL_HOMOGRAPHS[lower];
  if (baseHomo) {
    const canon = adapter.toCanonicalSequence(lower);
    if (canon === lower) {
      return baseHomo;
    }
    if (lower.length === 2 && canon) {
      const zh = CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE[canon];
      if (zh && zh.length > 0) {
        return { en: baseHomo.en, zh };
      }
    }
    return undefined;
  }
  if (lower.length === 2 && SCHEME_COLLIDING_EN_2_LETTER.has(lower)) {
    const canon = adapter.toCanonicalPair(lower);
    const zh = canon ? CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE[canon] : undefined;
    if (zh && zh.length > 0) {
      return { en: EN_DISPLAY_BY_LOWER[lower] ?? lower, zh };
    }
  }
  return undefined;
}

/**
 * Returns true when `raw` should participate in bidirectional bilingual-homograph
 * disambiguation. Tokens with explicit Shift uppercase (`UI`, `AI`, `DP`, `Go`, `Code`)
 * are intentional English/acronyms and never invoke Chinese homograph alternatives.
 */
export function isBilingualHomographRaw(
  raw: string,
  scheme: InputSchemeId = 'xiaohe'
): boolean {
  return Boolean(getBilingualHomographForScheme(raw, scheme));
}

/**
 * True when an English segment's only alternatives are case variants of `raw`
 * (and not a known bilingual homograph). Casing-only ambiguity stays silent to
 * dotted underlines, auto-popups, and generative SLMs, while remaining open to
 * OpenJev Pass 2 and explicit Shift reselection.
 * Explicit uppercase typed by the user is NEVER treated as casing-ambiguous.
 */
export function isCasingOnlyEnSegment(
  seg: CasingCheckableSegment,
  scheme: InputSchemeId = 'xiaohe'
): boolean {
  return (
    seg.lang === 'en' &&
    !/[A-Z]/.test(seg.raw) &&
    !isBilingualHomographRaw(seg.raw, scheme) &&
    seg.alternatives.length >= 2 &&
    seg.alternatives.every((a) => a.toLowerCase() === seg.raw.toLowerCase())
  );
}

/**
 * Preserve the user's explicit capitalization whenever `raw` contains any uppercase letter:
 * - All-lowercase `raw` returns `candidate` unchanged (keeps auto-recasing like `react` -> `React`).
 * - Exact case-insensitive match returns `raw` verbatim (never alters `Github`, `REACT`, `Ios`, `Ui`, etc.).
 * - Typo/spatial corrections preserve ALL-CAPS (`TEH` -> `THE`), TitleCase (`Teh` -> `The`, `Helli` -> `Hello`),
 *   or mixed internal uppercase patterns.
 */
export function preserveUserCasing(raw: string, candidate: string): string {
  if (!raw || !candidate) return candidate;
  const rawLower = raw.toLowerCase();
  if (raw === rawLower) return candidate;
  const candLower = candidate.toLowerCase();
  if (rawLower === candLower) return raw;
  if (raw.length >= 2 && raw === raw.toUpperCase() && /^[A-Z]+$/.test(raw)) {
    return candLower.toUpperCase();
  }
  if (/^[A-Z][a-z]*$/.test(raw)) {
    return candLower[0].toUpperCase() + candLower.slice(1);
  }
  if (raw.length === candLower.length) {
    let out = '';
    for (let i = 0; i < candLower.length; i++) {
      out += raw[i] >= 'A' && raw[i] <= 'Z' ? candLower[i].toUpperCase() : candLower[i];
    }
    return out;
  }
  const chars = [...candLower];
  if (raw[0] >= 'A' && raw[0] <= 'Z' && chars.length > 0) {
    chars[0] = chars[0].toUpperCase();
  }
  for (let i = 1; i < raw.length; i++) {
    if (raw[i] >= 'A' && raw[i] <= 'Z') {
      const targetLower = raw[i].toLowerCase();
      for (const offset of [0, -1, 1, -2, 2]) {
        const idx = i + offset;
        if (idx > 0 && idx < chars.length && chars[idx] === targetLower) {
          chars[idx] = chars[idx].toUpperCase();
          break;
        }
      }
    }
  }
  return chars.join('');
}

/**
 * Filter a raw probability map down to finite non-negative scores for valid alternatives.
 */
export function sanitizeCandidateProbs(
  probabilities: Readonly<Record<string, number>> | undefined,
  validOptions: ReadonlyArray<string>
): Record<string, number> | undefined {
  if (!probabilities) return undefined;
  const allowed = new Set(validOptions);
  const out: Record<string, number> = {};
  let count = 0;
  for (const [opt, p] of Object.entries(probabilities)) {
    if (allowed.has(opt) && typeof p === 'number' && Number.isFinite(p) && p >= 0) {
      out[opt] = p;
      count++;
    }
  }
  return count > 0 ? out : undefined;
}

/**
 * Merge a fresh Layer 2 probability distribution onto an existing segment distribution
 * without letting a 1-entry healthy-skip confirmation clobber prior multi-option rankings,
 * and splicing partial-subset joint-pair posteriors without truncating tail candidates.
 */
export function mergeCandidateProbs(
  existing: Readonly<Record<string, number>> | undefined,
  incoming: Readonly<Record<string, number>> | undefined,
  validOptions: ReadonlyArray<string>,
  subsetMerge = false
): Record<string, number> | undefined {
  const cleanIncoming = sanitizeCandidateProbs(incoming, validOptions);
  const cleanExisting = sanitizeCandidateProbs(existing, validOptions);
  if (!cleanIncoming) return cleanExisting;
  if (!cleanExisting) return cleanIncoming;
  const incomingEntries = Object.entries(cleanIncoming);
  const existingKeys = Object.keys(cleanExisting);
  if (incomingEntries.length <= 1 && existingKeys.length >= 2) {
    const onlyOpt = incomingEntries[0]?.[0];
    if (onlyOpt !== undefined && cleanExisting[onlyOpt] !== undefined) {
      return cleanExisting;
    }
  }
  if (subsetMerge && existingKeys.length > incomingEntries.length) {
    let incomingSum = 0;
    let matchedMass = 0;
    const incomingKeySet = new Set<string>();
    for (const [k, v] of incomingEntries) {
      incomingKeySet.add(k);
      incomingSum += v;
      if (cleanExisting[k] !== undefined) matchedMass += cleanExisting[k];
    }
    const merged: Record<string, number> = {};
    let restSum = 0;
    for (const [k, v] of Object.entries(cleanExisting)) {
      if (!incomingKeySet.has(k)) {
        merged[k] = v;
        restSum += v;
      }
    }
    if (Object.keys(merged).length > 0 && incomingSum > 0) {
      const allocMass = matchedMass > 0 ? matchedMass : Math.max(0.01, 1 - restSum);
      for (const [k, v] of incomingEntries) {
        merged[k] = Math.round((allocMass * (v / incomingSum)) * 10000) / 10000;
      }
      return merged;
    }
  }
  return cleanIncoming;
}

/**
 * Stably reorder segment `alternatives` by descending OpenJev posterior probabilities while
 * preserving Layer-1 tie-break order and keeping any unscored manual raw escape hatch at the tail.
 */
export function sortAlternativesByAiProbs(
  alternatives: ReadonlyArray<string>,
  currentText: string,
  probabilities?: Readonly<Record<string, number>>,
  rawTail?: string
): string[] {
  const deduped: string[] = [];
  const seen = new Set<string>();
  for (const alt of alternatives) {
    if (alt && !seen.has(alt)) {
      seen.add(alt);
      deduped.push(alt);
    }
  }
  if (!probabilities || deduped.length <= 1) return deduped;

  let anyScored = false;
  for (const alt of deduped) {
    const p = probabilities[alt];
    if (typeof p === 'number' && Number.isFinite(p)) {
      anyScored = true;
      break;
    }
  }
  if (!anyScored) return deduped;

  const deferRawTail = Boolean(
    rawTail &&
      rawTail !== currentText &&
      seen.has(rawTail) &&
      !(typeof probabilities[rawTail] === 'number' && Number.isFinite(probabilities[rawTail]) && probabilities[rawTail] > 0)
  );

  const scored: Array<{ alt: string; prob: number; origIdx: number }> = [];
  const unscored: string[] = [];
  deduped.forEach((alt, origIdx) => {
    if (deferRawTail && alt === rawTail) return;
    const p = probabilities[alt];
    if (typeof p === 'number' && Number.isFinite(p)) {
      scored.push({ alt, prob: p, origIdx });
    } else {
      unscored.push(alt);
    }
  });
  scored.sort((a, b) => b.prob - a.prob || a.origIdx - b.origIdx);

  const out = [...scored.map((s) => s.alt), ...unscored];
  if (deferRawTail && rawTail) {
    out.push(rawTail);
  }
  return out;
}

/**
 * Attach Layer 2 posterior probabilities onto `seg`, reorder `seg.alternatives`, and sync
 * `seg.selectedIndex` without changing `seg.text` or overriding user-locked choices.
 */
export function applyAiProbsToSegment(
  seg: DecodedSegment,
  incomingProbs: Readonly<Record<string, number>> | undefined,
  scheme: InputSchemeId = 'xiaohe',
  subsetMerge = false
): boolean {
  if (!incomingProbs || seg.userLocked) return false;
  const merged = mergeCandidateProbs(seg.aiCandidateProbs, incomingProbs, seg.alternatives, subsetMerge);
  if (!merged) return false;

  // Only treat `seg.raw` as a deferrable manual tail if it actually occupies the tail of `seg.alternatives`
  // before sorting; promoted English words / glued ASCII tokens appear earlier and must stay eligible.
  const isAtRawTail =
    seg.alternatives.length >= 2 && seg.alternatives[seg.alternatives.length - 1] === seg.raw;
  const keepRawTail =
    isAtRawTail &&
    seg.lang === 'zh' &&
    !isBilingualHomographRaw(seg.raw, scheme) &&
    seg.raw === seg.raw.toLowerCase()
      ? seg.raw
      : undefined;
  const sortedAlts = sortAlternativesByAiProbs(seg.alternatives, seg.text, merged, keepRawTail);
  const altsChanged =
    sortedAlts.length !== seg.alternatives.length ||
    sortedAlts.some((alt, idx) => alt !== seg.alternatives[idx]);
  const prev = seg.aiCandidateProbs;
  const probsChanged =
    !prev ||
    Object.keys(prev).length !== Object.keys(merged).length ||
    Object.entries(merged).some(([k, v]) => prev[k] !== v);

  seg.aiCandidateProbs = merged;
  seg.alternatives = sortedAlts;
  const nextIdx = sortedAlts.indexOf(seg.text);
  if (nextIdx >= 0) seg.selectedIndex = nextIdx;
  return altsChanged || probsChanged;
}

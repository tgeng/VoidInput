import { pinyin, polyphonic } from 'pinyin-pro';
import {
  AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD,
  ASCII_DOT_SUFFIXES,
  CHINESE_PUNCTUATION_MAP,
  CODE_STATEMENT_KEYWORDS,
  ZH_TO_ASCII_PUNCTUATION_MAP,
  countRightNonPunctChars,
  getBilingualHomographForScheme,
  isBilingualHomographRaw,
  isSettledAiSegment,
  preserveUserCasing,
  sanitizeCandidateProbs,
  sortAlternativesByAiProbs,
} from '../shared/constants';
import type {
  AiSpanPrior,
  DecodedSegment,
  HotwordBundle,
  LexiconData,
  OneDropWindowCandidate,
  OneDropWindowInfo,
  InputSchemeId,
  RescoreSpanCandidate,
  SegmentLang,
  ShuangpinSchemeId,
  SpanSegmentBreakdownItem,
} from '../shared/types';
import {
  filterReselectOptions,
  type ReselectFilterMatch,
} from './reselect-filter';
import {
  initStatisticalBigrams,
  scoreChineseBigram,
  scoreChineseBos,
  scoreChineseBos2,
  scoreChineseTrigram,
} from './bigram';
import { getQuanpinIndex, type ExtraFuzzyQuanpinMap, type QuanpinIndex } from './quanpin';
import {
  getFuzzyPinyinIndex,
  normalizeFuzzyPinyinRules,
  type FuzzyPinyinIndex,
  type FuzzyPinyinRuleId,
} from './fuzzy-pinyin';
import { getShuangpinAdapter, type ShuangpinAdapter } from './shuangpin';
import {
  EnglishSpellChecker,
  getQwertyAdjacentKeys,
  isQwertyNeighborSubstitution,
  qwertyKeyDistance,
  type SpellCandidate,
} from './spell-correct';
import { UserLexicon } from './user-lexicon';

export interface ClauseToken {
  kind: 'word' | 'space' | 'punct';
  raw: string;
  /** Optional Layer 1 punctuation classification persisted on punct tokens */
  punctUseZh?: boolean;
  punctUncertain?: boolean;
  /** Suppress explicit Space effect when an EN homograph flips back to ZH */
  suppressSpace?: boolean;
}

export interface SemicolonRoutingContext {
  ghostKey?: string;
  lastTokenKind?: ClauseToken['kind'];
  lastTokenRaw?: string;
  lastSegLang?: SegmentLang;
  lastContentSegLang?: SegmentLang;
  lastContentSegRaw?: string;
  prevContentSegLang?: SegmentLang;
  prevContentSegRaw?: string;
  hasChineseContext: boolean;
  isAsciiCodeBeforeClause: boolean;
  preferEnglishAfterSpace?: boolean;
}

export interface DecodeOptions {
  autoSpaceCjkLatin?: boolean;
  autoPunctuation?: boolean;
  /** True when continuing immediately after an ASCII glue separator (e.g. we're, baz_qux, src/core/decoder.ts) */
  preferEnglish?: boolean;
  /** True when a clause immediately follows `.` and its token is a known file/TLD suffix */
  preferAsciiDotSuffix?: boolean;
  /** True when starting a word immediately after an explicit Space following Chinese (acts as English-switch signal) */
  preferEnglishAfterSpace?: boolean;
  /** Optional persistent Layer 2 span priors in token-stream offsets */
  spanPriors?: AiSpanPrior[];
  /** When true, finalize the trailing token as completed (used on Space/Enter boundary finalization) */
  finalizeTrailing?: boolean;
  /** When true (touchscreen / mobile), apply more aggressive QWERTY-aware English spell correction */
  touchMode?: boolean;
  /** Explicitly control 1-key QWERTY neighbor / adjacent-key typo correction (default false on desktop; true on touch) */
  enableNeighborKeyCorrection?: boolean;
  /** Optional committed text immediately preceding the active clause (without trailing trim) */
  leftContext?: string;
  /** Optional committed text immediately following the active clause on the same line */
  trailingContext?: string;
}

export interface RenderedSpan {
  segmentId: string;
  index: number;
  start: number;
  end: number;
  prefixSpaceLen: number;
}

export interface RenderedClause {
  text: string;
  spans: RenderedSpan[];
}

export interface ReselectOption {
  /** Primary display text in the candidate reel (1 char for Chinese char-mode, or word for EN/raw) */
  text: string;
  /** Full text replacing segments[startSegIndex..endSegIndex] (includes dynamic neighbor adjustment) */
  replacementText: string;
  startSegIndex: number;
  endSegIndex: number;
  raw: string;
  kind: 'phrase' | 'char' | 'en' | 'raw' | 'punct';
  /** Raw code and chosen text to record into UserLexicon */
  learnRaw: string;
  learnText: string;
  /** Optional secondary phrase/context learning entry when dynamic neighbor adjustment produced a better phrase */
  extraLearn?: { raw: string; text: string };
  /** Preferred caret offset relative to the start of `replacementText` after preview/apply */
  caretOffsetInReplacement?: number;
  /** UTF-16 range inside `replacementText` that the inline Slot-Machine drum overlays */
  highlightRangeInReplacement?: { start: number; end: number };
  /** Resulting per-character permanent pin map for `replacementText` if chosen */
  pinnedCharsInReplacement?: Record<number, string>;
  /** Canonical even-length Xiaohe code preserved on 1-drop or Quanpin Chinese reselect options */
  canonicalRaw?: string;
  /** Per-character physical syllables preserved on Quanpin / Mode-A reselect options */
  syllables?: string[];
  /** True when option replaces or adjusts a 1-drop recovered Chinese segment/window */
  isOneDrop?: boolean;
  /** Optional subtle hint */
  detail?: string;
}

export interface TokenSpanInfo {
  startSegIndex: number;
  endSegIndex: number;
  raw: string;
}

export interface SlotMachineCandidates {
  /** Ordered reel: [upper EN/raw options..., current char/word at centerIndex, ...all Chinese options] */
  options: ReselectOption[];
  /** Index of the currently displayed char/word (centered directly over the text in the input) */
  centerIndex: number;
  /** Number of English/raw options strictly above centerIndex */
  enCount: number;
  /** Number of Chinese options strictly below centerIndex */
  zhCount: number;
  /** 'char' when spinning the single Chinese character before the caret; 'word' for English/raw tokens */
  targetMode: 'char' | 'word';
  /** Xiaohe syllable (2 chars) or English raw token currently targeted */
  targetRaw: string;
  /** True when broken raw-skip recovery (`整词原文`) should be 1-tap Shift default */
  preferWholeTokenOnShift?: boolean;
}

export interface SynthesizedDomClause {
  anchorOffset: number;
  renderedText: string;
  tokens: ClauseToken[];
  segments: DecodedSegment[];
  spans: RenderedSpan[];
  relCaret: number;
}

/** High-frequency core 2-letter English words that legitimately compete in lowercase. */
const CORE_EN_2_LETTER = new Set([
  'is', 'at', 'as', 'to', 'in', 'on', 'of', 'or', 'no', 'me', 'do', 'so',
  'we', 'he', 'be', 'it', 'if', 'by', 'up', 'my', 'go', 'an', 'ok', 'oh',
  'am', 'us', 'hi',
]);

/**
 * Core 2-letter English function words shielded with illegal-pair parity when a Shuangpin
 * scheme defines them as valid zero-initial or consonant-vowel syllables (e.g. `or`/`of`/`ok`/`oh`
 * in Microsoft/Sogou, `in`/`as`/`at`/`us`/`is` in Ziguang/ABC), without altering `do/go/he/me/so/to/no/an`.
 */
const HIGH_FREQ_EN_2_LETTER_SHIELD = new Set([
  'or', 'of', 'ok', 'oh', 'in', 'is', 'at', 'as', 'it', 'on',
  'if', 'by', 'up', 'my', 'us', 'am', 'we', 'be', 'hi',
]);

const CHAR_BASELINE = 16.2;
const PHRASE_BASELINE = 13.0;
const MULTI_CHAR_BONUS = 3.0;
const EN_BASELINE = 16.8;
const ILLEGAL_XIAOHE_EN_BONUS = 2.5;
const LIVE_PREFIX_SCORE = -4.5;
const TRAILING_RAW_PENALTY = -4.0;
const NON_TRAILING_RAW_PENALTY = -10.0;
const UNMATCHED_RAW_SCORE = -25.0;
const TYPO_PENALTY_PER_EDIT = 6.0;

const ZH_SAME_LANG_BONUS = 2.6;
const ZH_SPACE_SAME_LANG_PENALTY = -3.2;
const EN_SAME_LANG_BONUS = 2.4;
const EN_SPACE_SAME_LANG_BONUS = 4.6;
const TRAILING_SPACE_EN_WORD_BONUS = 4.6;
const TRAILING_SPACE_EN_SHORT_BONUS = 2.2;
const SWITCH_LANG_PENALTY = -2.5;
const MARGIN_UNCERTAIN_THRESHOLD = 1.6;

const HOTWORD_ZH_CHAR_SCORE = 16.8;
const HOTWORD_ZH_PHRASE_SCORE = 15.8;

const CJK_PUNCT_REGEX = /^[，。？！；：（）《》、]$/;
const EN_MORPH_PREFIXES = [
  'pseudo',
  'multi',
  'micro',
  'macro',
  'inter',
  'super',
  'trans',
  'under',
  'over',
  'auto',
  'anti',
  'semi',
  'non',
  'sub',
  'mis',
  'pre',
  'dis',
  'out',
  'de',
  're',
  'un',
  'co',
] as const;
const EN_MORPH_SUFFIXES = ['s', 'es', 'ed', 'ing', 'er', 'or'] as const;
const DE_PRODUCTIVE_MORPH_STEM_RE =
  /(?:ate|ated|ates|ating|ation|ations|ator|ators|ize|ized|izes|izing|ization|izations|izer|izers|ify|ified|ifies|ifying|ification|ment|ments|able|ible|ive|ity|ance|ence|alloc\w*|sync\w*|init\w*|serial\w*|quant\w*|compress\w*|compile\w*|duplicate\w*|register\w*|reference\w*|fragment\w*|couple\w*|virtual\w*|provision\w*)$/;
const DE_PRODUCTIVE_MORPH_PREFIX_RE =
  /^(?:alloc|sync|init|serial|quant|compress|compil|duplic|regist|referen|fragmen|coupl|virtu|provis|activat)/;
const SYNTH_CJK_CHAR_RE = /^[\u4e00-\u9fff]$/;
const SYNTH_ASCII_WORD_START_RE = /^[A-Za-z0-9]$/;
const SYNTH_ASCII_CORE_RE = /^[A-Za-z0-9_]$/;
const SYNTH_ASCII_GLUE_RE = /^[.'/-]$/;

export function isAsciiWordCharAt(text: string, idx: number): boolean {
  if (idx < 0 || idx >= text.length) return false;
  const ch = text[idx];
  if (SYNTH_ASCII_CORE_RE.test(ch)) return true;
  return (
    SYNTH_ASCII_GLUE_RE.test(ch) &&
    idx > 0 &&
    idx + 1 < text.length &&
    SYNTH_ASCII_CORE_RE.test(text[idx - 1]) &&
    SYNTH_ASCII_CORE_RE.test(text[idx + 1])
  );
}

/**
 * Look-Right-First editability check at `caretOffset`:
 * returns `'zh'` for a CJK character at `caretOffset`, `'en'` when `caretOffset`
 * begins a contiguous ASCII word token containing `[A-Za-z]`, or `null` otherwise
 * (including pure numbers such as `3` or `2026`).
 */
export function getEditableRightTargetKind(
  text: string,
  caretOffset: number
): 'zh' | 'en' | null {
  if (caretOffset < 0 || caretOffset >= text.length) return null;
  const norm = text.replace(/\u00A0/g, ' ');
  const ch = norm[caretOffset];
  if (SYNTH_CJK_CHAR_RE.test(ch)) return 'zh';
  if (!SYNTH_ASCII_WORD_START_RE.test(ch)) return null;
  let end = caretOffset + 1;
  while (end < norm.length && isAsciiWordCharAt(norm, end)) {
    end++;
  }
  return /[A-Za-z]/.test(norm.slice(caretOffset, end)) ? 'en' : null;
}

function clampConfidence(margin: number): number {
  const raw = 1 / (1 + Math.exp(-(margin - 1.0)));
  return Math.round(Math.min(0.99, Math.max(0.1, raw)) * 1000) / 1000;
}

function dedupeStrings(items: string[], maxCount = 16): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    if (!item || seen.has(item)) continue;
    seen.add(item);
    out.push(item);
    if (out.length >= maxCount) break;
  }
  return out;
}

function ensureRawFallback(alts: string[], raw: string): string[] {
  const deduped = dedupeStrings(alts, 17);
  if (!deduped.includes(raw)) {
    deduped.push(raw);
  }
  return deduped;
}

interface ScoredCandidate {
  text: string;
  score: number;
  fromScrapedHotword?: boolean;
}

interface SegmentDraft {
  raw: string;
  text: string;
  lang: SegmentLang;
  alternatives: string[];
  score: number;
  secondScore: number;
  spaceBefore: boolean;
  prior?: AiSpanPrior;
  isOneDrop?: boolean;
  canonicalRaw?: string;
  syllables?: string[];
  oneDropWindow?: OneDropWindowInfo;
}

interface TokenHypothesis {
  lang: SegmentLang;
  totalScore: number;
  segments: SegmentDraft[];
  /** Best non-selected alternative text(s) for cross-language merging */
  topTexts: string[];
  /** True when the English hypothesis is an exact match, high-confidence typo fix, or explicit English glue */
  strongEn?: boolean;
  /** True when the English hypothesis came from OOV derivational prefix+stem morphology */
  isMorphologicalEn?: boolean;
  /** Pre-prior strongEn flag before wholePrior?.lang === 'en' mutates strongEn */
  prePriorStrongEn?: boolean;
  /** Pre-prior totalScore before a prior synthetically boosts totalScore */
  prePriorTotalScore?: number;
  /** True when hypothesis is a non-dictionary raw ASCII/Xiaohe fallback */
  isRawFallback?: boolean;
  /** Applied longRawPenalty (negative delta) to prevent double penalization */
  longRawPenaltyApplied?: number;
  /** True when the English hypothesis is an unverified live-prefix guess (not an exact/hotword/learned word) */
  isLivePrefix?: boolean;
  /** Preserve Chinese cross-alternatives even when glued English wins cleanly */
  keepCjkCrossAlts?: boolean;
  /** Force uncertain=true when a glued-ASCII word boundary collides with a standalone neighbor */
  forceUncertainOnGlue?: boolean;
  /** True when evaluated in an immediately glued left/right ASCII context */
  isGluedAsciiCandidate?: boolean;
}

interface WordItem {
  tokenIndex: number;
  raw: string;
  lower: string;
  spaceBefore: boolean;
  spaceAfter?: boolean;
  suppressedSpaceBefore?: boolean;
  isTrailing: boolean;
  streamStart: number;
  streamEnd: number;
  suppressScrapedRecase?: boolean;
  leftGluedWord?: string;
  rightGluedWord?: string;
}

interface PunctItem {
  tokenIndex: number;
  raw: string;
  spaceBefore: boolean;
  streamStart: number;
  streamEnd: number;
  punctUseZh?: boolean;
  punctUncertain?: boolean;
}

/**
 * Renders decoded segments into a plain string plus UTF-16 offset spans for caret mapping.
 */
export function renderSegmentsWithSpans(
  segments: DecodedSegment[],
  autoSpaceCjkLatin = true
): RenderedClause {
  let text = '';
  const spans: RenderedSpan[] = [];

  for (let i = 0; i < segments.length; i++) {
    const cur = segments[i];
    let prefixSpaceLen = 0;

    if (i > 0) {
      const prev = segments[i - 1];
      const prevIsLatin = prev.lang === 'en';
      const curIsLatin = cur.lang === 'en';

      if (cur.lang === 'zh') {
        if (prevIsLatin) {
          prefixSpaceLen = autoSpaceCjkLatin ? 1 : 0;
        } else if (cur.spaceBefore) {
          // Always preserve explicit Space typed by the user (never silently eat Space after Chinese!)
          prefixSpaceLen = 1;
        } else {
          prefixSpaceLen = 0;
        }
      } else if (curIsLatin) {
        if (prev.lang === 'zh') {
          prefixSpaceLen = autoSpaceCjkLatin ? 1 : 0;
        } else if (prevIsLatin || prev.lang === 'raw') {
          prefixSpaceLen = cur.spaceBefore ? 1 : 0;
        } else if (prev.lang === 'punct') {
          const isFullwidth = CJK_PUNCT_REGEX.test(prev.text);
          const isOpener = prev.text === '(' || prev.text === '[' || prev.text === '（' || prev.text === '《';
          prefixSpaceLen = !isFullwidth && !isOpener && cur.spaceBefore ? 1 : 0;
        }
      } else if (cur.lang === 'raw') {
        // Incomplete Xiaohe trailing keystroke ('nih' -> '你h') has spaceBefore=false -> no CJK-Latin gap.
        prefixSpaceLen = cur.spaceBefore ? 1 : 0;
      } else if (cur.lang === 'punct') {
        if (
          cur.spaceBefore &&
          (cur.text === '(' || cur.text === '[') &&
          (prevIsLatin || prev.lang === 'raw')
        ) {
          prefixSpaceLen = 1;
        } else {
          prefixSpaceLen = 0;
        }
      }
    }

    if (prefixSpaceLen > 0) {
      text += ' ';
    }
    const start = text.length;
    text += cur.text;
    const end = text.length;

    spans.push({
      segmentId: cur.id,
      index: i,
      start,
      end,
      prefixSpaceLen,
    });
  }

  return { text, spans };
}

function isSingleTransposition(a: string, b: string): boolean {
  if (a.length !== b.length || a.length < 4) return false;
  let first = -1;
  let second = -1;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      if (first === -1) {
        first = i;
      } else if (second === -1) {
        second = i;
      } else {
        return false;
      }
    }
  }
  return (
    first !== -1 &&
    second === first + 1 &&
    a[first] === b[second] &&
    a[second] === b[first]
  );
}

export class JointDecoder {
  private readonly lexicon: LexiconData;
  private readonly spellChecker: EnglishSpellChecker;
  private hotwords: HotwordBundle | null = null;
  private trendingZhMap: Record<string, string[]> = {};
  private trendingEnMap: Record<string, string> = {};
  private userLexicon: UserLexicon = new UserLexicon();
  private maxPhraseKeyLen = 8;
  private charToReadings: Map<string, Array<{ code: string; freq: number }>> | null = null;
  private pinyinScheme: InputSchemeId = 'xiaohe';
  private adapter: ShuangpinAdapter = getShuangpinAdapter('xiaohe');
  private fuzzyRules: FuzzyPinyinRuleId[] = [];
  private fuzzyIndex: FuzzyPinyinIndex = getFuzzyPinyinIndex('xiaohe', []);
  private fuzzyRawCharCache = new Map<string, Array<[string, number]> | undefined>();
  private fuzzyRawPhraseCache = new Map<string, Array<[string, number]> | undefined>();
  private fuzzyCanonCharCache = new Map<string, Array<[string, number]> | undefined>();
  private fuzzyCanonPhraseCache = new Map<string, Array<[string, number]> | undefined>();
  private touchMode = false;
  private activeTouchMode = false;
  private explicitNeighborKeyCorrection: boolean | undefined = undefined;
  private activeNeighborKeyCorrection = false;
  private compositionalPairPoolCache = new Map<
    string,
    Array<{ text: string; c1: string; c2: string; score: number }>
  >();
  private promotedNeighborCache = new Map<string, string[]>();
  private promotedRawPoolCache = new Map<string, string[]>();

  constructor(
    lexicon: LexiconData,
    userLexicon?: UserLexicon,
    options?:
      | {
          pinyinScheme?: InputSchemeId;
          fuzzyPinyin?: readonly FuzzyPinyinRuleId[];
          touchMode?: boolean;
          enableNeighborKeyCorrection?: boolean;
        }
      | InputSchemeId
  ) {
    this.lexicon = lexicon;
    initStatisticalBigrams(lexicon.bigramPack);
    this.spellChecker = new EnglishSpellChecker(lexicon.english);
    const scheme = typeof options === 'string' ? options : options?.pinyinScheme;
    if (scheme) {
      this.pinyinScheme = scheme === 'quanpin' ? 'quanpin' : getShuangpinAdapter(scheme).id;
      this.adapter = getShuangpinAdapter(this.pinyinScheme);
    }
    if (typeof options === 'object') {
      if (options?.fuzzyPinyin) {
        this.fuzzyRules = normalizeFuzzyPinyinRules(options.fuzzyPinyin);
      }
      if (options?.touchMode) {
        this.touchMode = true;
      }
      if (options?.enableNeighborKeyCorrection !== undefined) {
        this.explicitNeighborKeyCorrection = Boolean(options.enableNeighborKeyCorrection);
      }
    }
    this.fuzzyIndex = getFuzzyPinyinIndex(this.adapter.id, this.fuzzyRules);
    if (userLexicon) {
      this.userLexicon = userLexicon;
      this.recomputeMaxPhraseKeyLen();
    }
    this.userLexicon.setScheme(this.pinyinScheme);
  }

  private get isQuanpin(): boolean {
    return this.pinyinScheme === 'quanpin';
  }

  private get quanpin(): QuanpinIndex {
    return getQuanpinIndex();
  }

  setTouchMode(enabled: boolean): void {
    this.touchMode = Boolean(enabled);
  }

  isTouchMode(): boolean {
    return this.touchMode;
  }

  setEnableNeighborKeyCorrection(enabled: boolean): void {
    this.explicitNeighborKeyCorrection = Boolean(enabled);
  }

  isNeighborKeyCorrectionEnabled(): boolean {
    return this.explicitNeighborKeyCorrection ?? this.touchMode;
  }

  getPinyinScheme(): InputSchemeId {
    return this.pinyinScheme;
  }

  getShuangpinAdapter(): ShuangpinAdapter {
    return this.adapter;
  }

  getLexiconData(): LexiconData {
    return this.lexicon;
  }

  /**
   * Filter character-level reselect candidates using the unified Association Phrase +
   * Radical/Component direct-filter query (e.g. `ld` -> 依·依赖, `lizc` -> 章·立早, `uz` -> 把·扌手).
   */
  filterReselectCandidates(
    options: readonly ReselectOption[],
    targetRaw: string,
    query: string
  ): ReselectFilterMatch[] {
    return filterReselectOptions(
      options,
      targetRaw,
      query,
      this.pinyinScheme,
      this.lexicon,
      this.userLexicon
    );
  }

  setPinyinScheme(scheme: InputSchemeId): void {
    const nextScheme: InputSchemeId =
      scheme === 'quanpin' ? 'quanpin' : getShuangpinAdapter(scheme).id;
    if (nextScheme === this.pinyinScheme) return;
    this.pinyinScheme = nextScheme;
    this.adapter = getShuangpinAdapter(nextScheme);
    this.fuzzyIndex = getFuzzyPinyinIndex(this.adapter.id, this.fuzzyRules);
    this.clearFuzzyCaches();
    this.compositionalPairPoolCache.clear();
    this.promotedNeighborCache.clear();
    this.promotedRawPoolCache.clear();
    this.userLexicon.setScheme(this.pinyinScheme);
    this.syncSpellCheckerHotwords();
  }

  /** Update active Fuzzy Pinyin (模糊音) rules (empty array disables fuzzy expansion with 0 overhead). */
  setFuzzyPinyin(rules: readonly FuzzyPinyinRuleId[]): void {
    const norm = normalizeFuzzyPinyinRules(rules);
    if (
      norm.length === this.fuzzyRules.length &&
      norm.every((r, idx) => r === this.fuzzyRules[idx])
    ) {
      return;
    }
    this.fuzzyRules = norm;
    this.fuzzyIndex = getFuzzyPinyinIndex(this.adapter.id, this.fuzzyRules);
    this.clearFuzzyCaches();
    this.compositionalPairPoolCache.clear();
    this.promotedNeighborCache.clear();
    this.promotedRawPoolCache.clear();
  }

  getFuzzyPinyin(): readonly FuzzyPinyinRuleId[] {
    return this.fuzzyRules;
  }

  /** True if `seq` is a complete even-length Shuangpin sequence (including active fuzzy-only pairs). */
  isCompleteShuangpinSequence(seq: string): boolean {
    return this.isCompleteSequenceWithFuzzy(seq.toLowerCase());
  }

  private clearFuzzyCaches(): void {
    this.fuzzyRawCharCache.clear();
    this.fuzzyRawPhraseCache.clear();
    this.fuzzyCanonCharCache.clear();
    this.fuzzyCanonPhraseCache.clear();
  }

  private getFuzzyQuanpinMap(): ExtraFuzzyQuanpinMap | undefined {
    return this.fuzzyIndex.isEmpty ? undefined : this.fuzzyIndex.getFuzzyOnlyQuanpinSyllables();
  }

  private isValidPairWithFuzzy(pair: string): boolean {
    if (this.adapter.isValidPair(pair)) return true;
    return !this.fuzzyIndex.isEmpty && this.fuzzyIndex.isValidFuzzyRawPair(pair);
  }

  private hasIllegalPairWithFuzzy(seq: string): boolean {
    if (this.fuzzyIndex.isEmpty) return this.adapter.hasIllegalPair(seq);
    const len = seq.length;
    for (let i = 0; i + 1 < len; i += 2) {
      if (!this.isValidPairWithFuzzy(seq.slice(i, i + 2))) return true;
    }
    return false;
  }

  private isCompleteSequenceWithFuzzy(seq: string): boolean {
    if (this.fuzzyIndex.isEmpty) return this.adapter.isCompleteSequence(seq);
    if (seq.length < 2 || seq.length % 2 !== 0) return false;
    return !this.hasIllegalPairWithFuzzy(seq);
  }

  private getCanonCharsWithFuzzy(canon: string): Array<[string, number]> | undefined {
    if (this.fuzzyIndex.isEmpty) return this.lexicon.chars[canon];
    if (this.fuzzyCanonCharCache.has(canon)) return this.fuzzyCanonCharCache.get(canon);
    const variants = this.fuzzyIndex.expandCanonPair(canon);
    const merged = new Map<string, number>();
    for (const v of variants) {
      const list = this.lexicon.chars[v.canon];
      if (!list) continue;
      for (const [ch, freq] of list) {
        const eff = freq + v.penalty;
        const prev = merged.get(ch);
        if (prev === undefined || eff > prev) merged.set(ch, eff);
      }
    }
    const out =
      merged.size > 0
        ? Array.from(merged.entries()).sort((a, b) => b[1] - a[1])
        : undefined;
    if (this.fuzzyCanonCharCache.size > 512) this.fuzzyCanonCharCache.clear();
    this.fuzzyCanonCharCache.set(canon, out);
    return out;
  }

  private getCanonPhrasesWithFuzzy(canon: string): Array<[string, number]> | undefined {
    if (this.fuzzyIndex.isEmpty) return this.lexicon.phrases[canon];
    if (this.fuzzyCanonPhraseCache.has(canon)) return this.fuzzyCanonPhraseCache.get(canon);
    const variants = this.fuzzyIndex.expandCanonSequence(canon, 16);
    const merged = new Map<string, number>();
    for (const v of variants) {
      const list = this.lexicon.phrases[v.canon];
      if (!list) continue;
      for (const [p, freq] of list) {
        const eff = freq + v.penalty;
        const prev = merged.get(p);
        if (prev === undefined || eff > prev) merged.set(p, eff);
      }
    }
    const out =
      merged.size > 0
        ? Array.from(merged.entries()).sort((a, b) => b[1] - a[1])
        : undefined;
    if (this.fuzzyCanonPhraseCache.size > 1024) this.fuzzyCanonPhraseCache.clear();
    this.fuzzyCanonPhraseCache.set(canon, out);
    return out;
  }

  setUserLexicon(userLexicon: UserLexicon): void {
    this.userLexicon = userLexicon;
    this.compositionalPairPoolCache.clear();
    this.promotedNeighborCache.clear();
    this.promotedRawPoolCache.clear();
    this.userLexicon.setScheme(this.pinyinScheme);
    this.recomputeMaxPhraseKeyLen();
  }

  getUserLexicon(): UserLexicon {
    return this.userLexicon;
  }

  recordUserSelection(raw: string, text: string, prevText?: string, now?: number): void {
    this.userLexicon.recordSelection(raw, text, prevText, now);
    this.recomputeMaxPhraseKeyLen();
  }

  revertUserSelection(raw: string, text: string, prevText?: string): void {
    this.userLexicon.revertSelection(raw, text, prevText);
    this.recomputeMaxPhraseKeyLen();
  }

  markUserWordAppeared(raw: string, text: string, now?: number): void {
    this.userLexicon.markAppeared(raw, text, now);
  }

  demoteRejectedUserWord(
    raw: string,
    rejectedText: string,
    prevText?: string,
    opts?: { appearedInSameClause?: boolean; now?: number }
  ): boolean {
    const changed = this.userLexicon.demoteIfLowCountAndRecent(raw, rejectedText, prevText, opts);
    if (changed) {
      this.recomputeMaxPhraseKeyLen();
    }
    return changed;
  }

  demoteCompetingRecentLowCountWords(
    raw: string,
    chosenText: string,
    prevText?: string,
    now?: number
  ): string[] {
    const demoted = this.userLexicon.demoteCompetingRecentLowCountWords(
      raw,
      chosenText,
      prevText,
      now,
      this.pinyinScheme
    );
    if (demoted.length > 0) {
      this.recomputeMaxPhraseKeyLen();
    }
    return demoted;
  }

  setHotwords(bundle: HotwordBundle): void {
    this.hotwords = bundle;
    this.syncSpellCheckerHotwords();
    this.recomputeMaxPhraseKeyLen();
  }

  /**
   * Inject daily synced trending hotwords (`zhMap` keyed by canonical 2-key-per-char Xiaohe code,
   * `enMap` keyed by lowercase token -> canonical casing) independently from per-page `setHotwords()`.
   */
  setTrendingHotwords(
    zhMap: Record<string, string[]>,
    enMap: Record<string, string>
  ): void {
    this.trendingZhMap = zhMap ?? {};
    this.trendingEnMap = enMap ?? {};
    this.syncSpellCheckerHotwords();
    this.recomputeMaxPhraseKeyLen();
  }

  private syncSpellCheckerHotwords(): void {
    const filteredEnMap: Record<string, string> = {};
    const addFiltered = (source?: Record<string, string>) => {
      if (!source) return;
      for (const [rawKey, canonical] of Object.entries(source)) {
        const lower = rawKey.trim().toLowerCase();
        const display = canonical.trim();
        if (!lower || !display) continue;
        const isCustom = Boolean(this.hotwords?.customEnMap?.[lower]);
        // Protect Chinese Shuangpin input from accidental hijack by pure-lowercase non-dictionary
        // tokens (e.g. `antvge` = "按退格") unless explicitly user-configured.
        if (
          !isCustom &&
          display === display.toLowerCase() &&
          lower.length >= 2 &&
          this.adapter.isCompleteSequence(lower) &&
          !this.spellChecker.hasBaseWord(lower)
        ) {
          continue;
        }
        filteredEnMap[lower] = display;
      }
    };
    // Trending terms first, then per-page hotwords take precedence if both define the same token.
    addFiltered(this.trendingEnMap);
    addFiltered(this.hotwords?.enMap);
    this.spellChecker.setHotwords(filteredEnMap, this.hotwords?.customEnMap);
  }

  getEnglishLexicon(): LexiconData['english'] {
    return this.lexicon.english;
  }

  isBaseEnglishWord(word: string): boolean {
    if (!word) return false;
    return this.spellChecker.hasBaseWord(word);
  }

  isValidEnglishPrefix(prefix: string): boolean {
    if (!prefix) return false;
    const lower = prefix.toLowerCase();
    return this.spellChecker.isValidPrefix(lower) || this.userLexicon.hasEnglishPrefix(lower);
  }

  private matchesExactMorphStem(remainder: string): boolean {
    if (remainder.length < 4) return false;
    const hasStemMatch = (stem: string): boolean => {
      const cand = this.spellChecker.lookupExact(stem);
      if (!cand) return false;
      const stemFreq = cand.baseFreq > 0 ? cand.baseFreq : cand.freq;
      return stem.length <= 5 ? stemFreq >= 5.5 : stemFreq >= 2.5;
    };
    if (hasStemMatch(remainder)) return true;
    for (const suffix of EN_MORPH_SUFFIXES) {
      if (!remainder.endsWith(suffix)) continue;
      const base = remainder.slice(0, -suffix.length);
      if (base.length >= 4 && hasStemMatch(base)) {
        return true;
      }
      if (
        suffix !== 's' &&
        suffix !== 'es' &&
        base.length >= (suffix === 'or' ? 4 : 3) &&
        hasStemMatch(`${base}e`)
      ) {
        return true;
      }
    }
    return false;
  }

  isCompoundEnglishWord(lower: string): boolean {
    if (lower.length < 7 || !/^[a-z]+$/.test(lower)) return false;
    for (let i = 3; i <= lower.length - 3; i++) {
      const a = lower.slice(0, i);
      const b = lower.slice(i);
      const ea = this.spellChecker.lookupExact(a);
      const eb = this.spellChecker.lookupExact(b);
      if (!ea || !eb) continue;
      const fa = ea.baseFreq > 0 ? ea.baseFreq : ea.freq;
      const fb = eb.baseFreq > 0 ? eb.baseFreq : eb.freq;
      const okA = a.length >= 4 ? fa >= 4.0 : fa >= 7.0;
      const okB = b.length >= 4 ? fb >= 4.0 : fb >= 7.0;
      if (okA && okB) return true;
    }
    return false;
  }

  isMorphologicalEnglishWord(word: string): boolean {
    const lower = word.toLowerCase();
    if (lower.length < 6 || !/^[a-z]+$/.test(lower)) return false;
    if (this.hasExactChinesePhrase(lower)) return false;
    if (!this.adapter.hasIllegalPair(lower) && this.adapter.isCompleteSequence(lower)) return false;
    const topEdit1 = this.spellChecker.suggest(lower, 1)[0];
    const isSuffixInflectionOfTopEdit1 =
      Boolean(topEdit1) &&
      ((lower === `${topEdit1.lower}s` &&
        !/(?:s|x|z|ch|sh|ed|ly)$/.test(topEdit1.lower)) ||
        (lower === `${topEdit1.lower}d` &&
          /(?:ate|ize)$/.test(topEdit1.lower)));
    if (
      topEdit1 &&
      topEdit1.distance === 1 &&
      topEdit1.freq >= 7.5 &&
      !isSuffixInflectionOfTopEdit1
    ) {
      return false;
    }
    for (const prefix of EN_MORPH_PREFIXES) {
      if (!lower.startsWith(prefix)) continue;
      const rem = lower.slice(prefix.length);
      if (rem.length < 4) continue;
      if (prefix === 'de' && !DE_PRODUCTIVE_MORPH_STEM_RE.test(rem)) {
        continue;
      }
      if (this.matchesExactMorphStem(rem)) {
        return true;
      }
    }
    return false;
  }

  private isMorphologicalEnglishPrefix(lower: string): boolean {
    if (lower.length < 5 || !/^[a-z]+$/.test(lower)) return false;
    if (this.hasExactChinesePhrase(lower)) return false;
    const illegal = this.adapter.hasIllegalPair(lower);
    if (!illegal && this.adapter.isCompleteSequence(lower)) return false;
    for (const prefix of EN_MORPH_PREFIXES) {
      if (!lower.startsWith(prefix)) continue;
      const rem = lower.slice(prefix.length);
      if (prefix === 'de') {
        if (
          rem.length >= 3 &&
          (illegal || rem.length >= 5) &&
          !this.spellChecker.lookupExact(rem) &&
          (DE_PRODUCTIVE_MORPH_STEM_RE.test(rem) || DE_PRODUCTIVE_MORPH_PREFIX_RE.test(rem)) &&
          this.spellChecker.isValidPrefix(rem)
        ) {
          return true;
        }
        continue;
      }
      if (rem.length >= 3 && (illegal || rem.length >= 5) && this.spellChecker.isValidPrefix(rem)) {
        return true;
      }
    }
    return false;
  }

  private getLexiconChars(code: string): Array<[string, number]> | undefined {
    if (this.fuzzyIndex.isEmpty) {
      const canon = this.adapter.toCanonicalPair(code);
      return canon ? this.lexicon.chars[canon] : undefined;
    }
    if (this.fuzzyRawCharCache.has(code)) return this.fuzzyRawCharCache.get(code);
    const variants = this.fuzzyIndex.expandRawPairToCanons(code);
    if (variants.length === 0) {
      const canon = this.adapter.toCanonicalPair(code);
      return canon ? this.lexicon.chars[canon] : undefined;
    }
    const merged = new Map<string, number>();
    for (const v of variants) {
      const list = this.lexicon.chars[v.canon];
      if (!list) continue;
      for (const [ch, freq] of list) {
        const eff = freq + v.penalty;
        const prev = merged.get(ch);
        if (prev === undefined || eff > prev) merged.set(ch, eff);
      }
    }
    const out =
      merged.size > 0
        ? Array.from(merged.entries()).sort((a, b) => b[1] - a[1])
        : undefined;
    if (this.fuzzyRawCharCache.size > 512) this.fuzzyRawCharCache.clear();
    this.fuzzyRawCharCache.set(code, out);
    return out;
  }

  private getLexiconPhrases(code: string): Array<[string, number]> | undefined {
    if (this.fuzzyIndex.isEmpty) {
      const canon = this.adapter.toCanonicalSequence(code);
      return canon ? this.lexicon.phrases[canon] : undefined;
    }
    if (this.fuzzyRawPhraseCache.has(code)) return this.fuzzyRawPhraseCache.get(code);
    const variants = this.fuzzyIndex.expandRawSequenceToCanons(code, 16);
    if (variants.length === 0) {
      const canon = this.adapter.toCanonicalSequence(code);
      return canon ? this.lexicon.phrases[canon] : undefined;
    }
    const merged = new Map<string, number>();
    for (const v of variants) {
      const list = this.lexicon.phrases[v.canon];
      if (!list) continue;
      for (const [p, freq] of list) {
        const eff = freq + v.penalty;
        const prev = merged.get(p);
        if (prev === undefined || eff > prev) merged.set(p, eff);
      }
    }
    const out =
      merged.size > 0
        ? Array.from(merged.entries()).sort((a, b) => b[1] - a[1])
        : undefined;
    if (this.fuzzyRawPhraseCache.size > 1024) this.fuzzyRawPhraseCache.clear();
    this.fuzzyRawPhraseCache.set(code, out);
    return out;
  }

  private getVerifiedChinesePhrases(code: string): string[] {
    const out: string[] = [];
    const seen = new Set<string>();
    const push = (t: string): void => {
      if (t && [...t].length >= 2 && !seen.has(t)) {
        seen.add(t);
        out.push(t);
      }
    };
    const lexList = this.getLexiconPhrases(code);
    if (lexList) {
      for (const [pText] of lexList) push(pText);
    }
    const { explicitList } = this.getChineseHotwordLists(code);
    for (const term of explicitList) push(term);
    for (const learned of this.userLexicon.getLearnedCandidates(code)) {
      if (/^[\u4e00-\u9fff]+$/.test(learned.text)) push(learned.text);
    }
    return out;
  }

  isVerifiedChinesePhrase(rawLower: string, text: string): boolean {
    if (!rawLower || !text) return false;
    const chars = [...text];
    if (chars.length < 2 || rawLower.length !== chars.length * 2 || !this.adapter.isCodeString(rawLower)) {
      return false;
    }
    if (this.getVerifiedChinesePhrases(rawLower).includes(text)) {
      return true;
    }
    if (rawLower.length === 6 || rawLower.length === 8) {
      return this.getProductiveChineseConstructionCandidates(rawLower).some((c) => c.text === text);
    }
    return false;
  }

  private getVerifiedDictPhraseInfo(
    rawLower: string,
    text: string
  ): { isDictPhrase?: boolean; dictPhrases?: string[] } {
    if (
      !rawLower ||
      rawLower.length < 4 ||
      rawLower.length % 2 !== 0 ||
      !this.adapter.isCodeString(rawLower) ||
      [...text].length < 2
    ) {
      return {};
    }
    const dictPhrases = this.getVerifiedChinesePhrases(rawLower);
    const isProductive =
      (rawLower.length === 6 || rawLower.length === 8) &&
      this.getProductiveChineseConstructionCandidates(rawLower).some((c) => c.text === text);
    if (dictPhrases.length === 0 && !isProductive) {
      return { isDictPhrase: false };
    }
    const allVerified = isProductive && !dictPhrases.includes(text) ? [...dictPhrases, text] : dictPhrases;
    return {
      isDictPhrase: allVerified.includes(text),
      dictPhrases: allVerified,
    };
  }

  private findPromotedNeighborChars(
    code2: string,
    baseChars: ScoredCandidate[],
    neighbors?: {
      leftRaw?: string;
      leftText?: string;
      rightRaw?: string;
      rightText?: string;
    }
  ): string[] {
    if (!neighbors || baseChars.length === 0) return [];
    const leftRawLower = neighbors.leftRaw?.toLowerCase();
    const rightRawLower = neighbors.rightRaw?.toLowerCase();
    const cacheKey = `${this.pinyinScheme}|${this.userLexicon.getUpdatedAt()}|${code2}|${leftRawLower ?? ''}|${neighbors.leftText ?? ''}|${rightRawLower ?? ''}|${neighbors.rightText ?? ''}`;
    const cached = this.promotedNeighborCache.get(cacheKey);
    if (cached !== undefined) {
      return cached;
    }
    const promoted: string[] = [];
    const seen = new Set<string>();
    const addProm = (ch: string): void => {
      if (ch && !seen.has(ch)) {
        seen.add(ch);
        promoted.push(ch);
      }
    };

    const leftCharsPool =
      leftRawLower && this.adapter.isValidPair(leftRawLower)
        ? this.getLexiconChars(leftRawLower)?.slice(0, 32).map((x) => x[0]) ?? []
        : [];
    const rightCharsPool =
      rightRawLower && this.adapter.isValidPair(rightRawLower)
        ? this.getLexiconChars(rightRawLower)?.slice(0, 32).map((x) => x[0]) ?? []
        : [];

    const leftPhraseTailChars = new Set<string>();
    if (
      leftRawLower &&
      leftRawLower.length >= 2 &&
      leftRawLower.length <= 4 &&
      this.adapter.isCodeString(leftRawLower)
    ) {
      const lp = this.getLexiconPhrases(leftRawLower + code2);
      if (lp) {
        for (const [pText] of lp.slice(0, 12)) {
          const chars = [...pText];
          if (chars.length >= 2) leftPhraseTailChars.add(chars[chars.length - 1]);
        }
      }
    }
    const rightPhraseHeadChars = new Set<string>();
    if (
      rightRawLower &&
      rightRawLower.length >= 2 &&
      rightRawLower.length <= 4 &&
      this.adapter.isCodeString(rightRawLower)
    ) {
      const rp = this.getLexiconPhrases(code2 + rightRawLower);
      if (rp) {
        for (const [pText] of rp.slice(0, 12)) {
          const chars = [...pText];
          if (chars.length >= 2) rightPhraseHeadChars.add(chars[0]);
        }
      }
    }

    const leftLastChar = neighbors.leftText ? [...neighbors.leftText].pop() : undefined;
    const rightFirstChar = neighbors.rightText ? [...neighbors.rightText][0] : undefined;

    // Split out the expensive O(|baseChars| * 64) raw-syllable pool scan (depends only on
    // scheme + userLexicon version + code2 + leftRaw + rightRaw) so varying leftText/rightText
    // across N-best hypotheses hits the cache in O(1) instead of repeating thousands of JNI calls.
    const rawPoolKey = `${this.pinyinScheme}|${this.userLexicon.getUpdatedAt()}|${code2}|${leftRawLower ?? ''}|${rightRawLower ?? ''}`;
    let poolHits = this.promotedRawPoolCache.get(rawPoolKey);
    if (poolHits === undefined) {
      poolHits = [];
      for (const c of baseChars) {
        const ch = c.text;
        if (!ch || [...ch].length !== 1) continue;
        if (
          leftPhraseTailChars.has(ch) ||
          rightPhraseHeadChars.has(ch) ||
          leftCharsPool.some((lc) => scoreChineseBigram(lc, ch) > 0) ||
          rightCharsPool.some((rc) => scoreChineseBigram(ch, rc) > 0)
        ) {
          poolHits.push(ch);
        }
      }
      if (this.promotedRawPoolCache.size >= 2048) {
        this.promotedRawPoolCache.clear();
      }
      this.promotedRawPoolCache.set(rawPoolKey, poolHits);
    }

    for (const ch of poolHits) {
      addProm(ch);
    }
    if (neighbors.leftText || neighbors.rightText) {
      for (const c of baseChars) {
        const ch = c.text;
        if (!ch || seen.has(ch) || [...ch].length !== 1) continue;
        if (
          (neighbors.leftText && scoreChineseBigram(neighbors.leftText, ch) > 0) ||
          (leftLastChar && leftLastChar !== neighbors.leftText && scoreChineseBigram(leftLastChar, ch) > 0) ||
          (neighbors.rightText && scoreChineseBigram(ch, neighbors.rightText) > 0) ||
          (rightFirstChar && rightFirstChar !== neighbors.rightText && scoreChineseBigram(ch, rightFirstChar) > 0)
        ) {
          addProm(ch);
        }
      }
    }
    if (this.promotedNeighborCache.size >= 2048) {
      this.promotedNeighborCache.clear();
    }
    this.promotedNeighborCache.set(cacheKey, promoted);
    return promoted;
  }

  private buildPromoted1CharAlts(
    code2: string,
    chosenText: string,
    neighbors?: {
      leftRaw?: string;
      leftText?: string;
      rightRaw?: string;
      rightText?: string;
    },
    extraPrefix: string[] = [],
    maxNonRaw = 16
  ): string[] {
    const baseChars = this.getZhCharCandidates(code2);
    const ranked = dedupeStrings(
      [chosenText, ...extraPrefix, ...baseChars.map((c) => c.text)],
      Math.max(maxNonRaw, baseChars.length + extraPrefix.length + 2)
    );
    const topHead = ranked.slice(0, maxNonRaw);
    const topSet = new Set(topHead);
    const promoted = this.findPromotedNeighborChars(code2, baseChars, neighbors).filter(
      (ch) => !topSet.has(ch)
    );
    if (promoted.length === 0) {
      return topHead;
    }
    const inject = promoted.slice(0, 4);
    const keepLen = Math.max(1, maxNonRaw - inject.length);
    return [...topHead.slice(0, keepLen), ...inject];
  }

  /** Returns true when `schemeRaw` maps cleanly to at least one Chinese lexicon phrase in the active scheme. */
  hasExactChinesePhrase(schemeRaw: string): boolean {
    if (!schemeRaw) return false;
    return Boolean(this.getLexiconPhrases(schemeRaw.toLowerCase())?.length);
  }

  /**
   * Decides whether an unshifted `;` at the active clause end should be routed as a Shuangpin
   * `ing` final key in semicolon-using schemes (Microsoft, Sogou, Ziguang) rather than literal `;`.
   */
  shouldRouteSemicolonAsShuangpin(ctx: SemicolonRoutingContext): boolean {
    if (!this.adapter.usesSemicolon) return false;
    const isCodeKeyword = (raw?: string): boolean =>
      Boolean(raw && CODE_STATEMENT_KEYWORDS.has(raw.toLowerCase()));

    if (ctx.ghostKey) {
      if (!/^[a-z]$/.test(ctx.ghostKey)) return false;
      if (!this.adapter.semicolonInitials.has(ctx.ghostKey)) return false;
      // Mid-Chinese word (e.g. `本地 AI mo` + ghost `x` -> `;` in `模型`): always route `;`
      if (ctx.lastTokenKind === 'word' && ctx.lastSegLang === 'zh') {
        return true;
      }
      if (ctx.lastTokenKind === 'word' && ctx.lastSegLang === 'en') {
        return false;
      }
      // At start of a new word after Space/Punct/clause start: protect pure-EN/code semicolons like `return x;`
      if (
        ctx.lastContentSegLang === 'en' &&
        (!ctx.hasChineseContext || isCodeKeyword(ctx.lastContentSegRaw))
      ) {
        return false;
      }
      return !ctx.isAsciiCodeBeforeClause;
    }

    if (ctx.lastTokenKind !== 'word' || !ctx.lastTokenRaw || /[A-Z]/.test(ctx.lastTokenRaw)) {
      return false;
    }
    const rawLower = ctx.lastTokenRaw.toLowerCase();
    if (!this.adapter.isCodeString(rawLower)) return false;
    const lastCh = rawLower.slice(-1);
    if (!this.adapter.semicolonInitials.has(lastCh)) return false;
    if (ctx.isAsciiCodeBeforeClause) return false;

    const prefix = rawLower.slice(0, -1);
    const prevIsCodeOrPureEn =
      ctx.prevContentSegLang === 'en' &&
      (!ctx.hasChineseContext || isCodeKeyword(ctx.prevContentSegRaw));

    if (rawLower.length % 2 === 1) {
      if (prefix.length === 0) {
        if (ctx.lastSegLang === 'en' || prevIsCodeOrPureEn) {
          return false;
        }
        return true;
      }
      if (!this.adapter.isCompleteSequence(prefix)) return false;
      if (prevIsCodeOrPureEn) return false;

      const isZhPhraseWithSemi = this.hasExactChinesePhrase(`${rawLower};`);
      if (this.isExactEnglishWord(rawLower)) {
        return isZhPhraseWithSemi && !isCodeKeyword(rawLower);
      }
      if (ctx.lastSegLang === 'en') {
        if (
          (!isZhPhraseWithSemi || isCodeKeyword(rawLower)) &&
          !ctx.hasChineseContext
        ) {
          return false;
        }
      }
      return true;
    }

    if (this.isExactEnglishWord(rawLower)) return false;
    return (
      rawLower.length >= 4 &&
      ctx.lastSegLang !== 'en' &&
      !this.isValidEnglishPrefix(rawLower) &&
      this.adapter.findValidOneDropPositions(prefix).length > 0
    );
  }

  private getChineseHotwordLists(code: string): {
    explicitList: string[];
    scrapedList: string[];
  } {
    if (!this.hotwords) {
      return { explicitList: [], scrapedList: [] };
    }
    const schemeCanon = this.adapter.canonicalizeSequence(code);
    const xhCanon = this.adapter.toCanonicalSequence(code);
    const mergeMap = (map?: Record<string, string[]>): string[] => {
      if (!map) return [];
      if (this.pinyinScheme !== 'xiaohe') {
        if (!xhCanon) return [];
        const vals = map[xhCanon];
        return vals && vals.length > 0 ? dedupeStrings(vals, 32) : [];
      }
      const keys = [code];
      if (schemeCanon !== code) keys.push(schemeCanon);
      if (xhCanon && xhCanon !== code && xhCanon !== schemeCanon) keys.push(xhCanon);
      const lists: string[] = [];
      for (const k of keys) {
        const vals = map[k];
        if (vals && vals.length > 0) lists.push(...vals);
      }
      return lists.length > 0 ? dedupeStrings(lists, 32) : [];
    };
    const hasSplitMaps = Boolean(
      this.hotwords.customZhMap || this.hotwords.scrapedZhMap
    );
    if (hasSplitMaps) {
      return {
        explicitList: mergeMap(this.hotwords.customZhMap),
        scrapedList: mergeMap(this.hotwords.scrapedZhMap),
      };
    }
    return {
      explicitList: mergeMap(this.hotwords.zhMap),
      scrapedList: [],
    };
  }

  private getLearnedEnglishCandidate(lower: string): { text: string; count: number } | null {
    if (!lower || !/^[a-z0-9_.'/-]+$/i.test(lower)) return null;
    const learned = this.userLexicon.getLearnedCandidates(lower);
    let bestEn: { text: string; count: number } | null = null;
    let bestZhWeight = -Infinity;
    for (const item of learned) {
      if (/[\u4e00-\u9fff]/.test(item.text)) {
        if (item.count > bestZhWeight) {
          bestZhWeight = item.count;
        }
      } else if (!bestEn && /^[A-Za-z0-9_.'/-]+$/.test(item.text)) {
        bestEn = item;
      }
    }
    if (!bestEn || bestZhWeight >= bestEn.count) {
      return null;
    }
    return bestEn;
  }

  private recomputeMaxPhraseKeyLen(): void {
    let maxLen = 8;
    const scanKeys = (map?: Record<string, string[]>) => {
      if (!map) return;
      for (const key of Object.keys(map)) {
        if (key.length > maxLen && key.length <= 16 && key.length % 2 === 0) {
          maxLen = key.length;
        }
      }
    };
    scanKeys(this.hotwords?.zhMap);
    scanKeys(this.hotwords?.customZhMap);
    scanKeys(this.hotwords?.scrapedZhMap);
    scanKeys(this.trendingZhMap);
    const userMax = this.userLexicon.getMaxLearnedKeyLength();
    if (userMax > maxLen) {
      maxLen = userMax;
    }
    this.maxPhraseKeyLen = maxLen;
  }

  /**
   * Return ranked English dictionary + edit-distance 1..2 suggestions for a raw ASCII token
   * (used by Android Honeycomb to populate rich English candidates, especially around Spaces).
   */
  suggestEnglishWords(rawInput: string, maxResults = 8): string[] {
    const lower = rawInput.trim().toLowerCase();
    if (!lower || !/^[a-z]+$/.test(lower)) return [];
    const out: string[] = [];
    const seen = new Set<string>();
    const push = (w: string) => {
      if (!w) return;
      const key = w.toLowerCase();
      if (seen.has(key)) return;
      seen.add(key);
      out.push(w);
    };

    const exact = this.spellChecker.lookupExact(lower);
    if (exact && !this.isSuppressedScraped2Letter(rawInput, lower, exact, true)) {
      push(exact.word);
      if (exact.word !== lower) push(lower);
    }

    const learned = this.getLearnedEnglishCandidate(lower);
    if (learned) {
      push(learned.text);
    }

    if (lower.length >= 2) {
      const maxDist = lower.length <= 3 ? 1 : 2;
      const hits = this.spellChecker.suggest(lower, maxDist, {
        touchMode: this.isNeighborKeyCorrectionEnabled(),
      });
      for (const h of hits) {
        if (out.length >= maxResults) break;
        if (lower.length === 2 && h.lower.length > 3) continue;
        push(h.word);
      }
    }

    return out.slice(0, maxResults);
  }

  getZhCharCandidates(code: string, includeScrapedHotwords = true): ScoredCandidate[] {
    const out: ScoredCandidate[] = [];
    const seen = new Set<string>();
    const { explicitList, scrapedList } = this.getChineseHotwordLists(code);

    for (let i = 0; i < explicitList.length; i++) {
      const term = explicitList[i];
      if (!term || seen.has(term)) continue;
      seen.add(term);
      out.push({ text: term, score: HOTWORD_ZH_CHAR_SCORE - i * 0.1 });
    }

    const lexList = this.getLexiconChars(code);
    if (lexList) {
      for (const [ch, freq] of lexList) {
        if (seen.has(ch)) continue;
        seen.add(ch);
        out.push({ text: ch, score: freq });
      }
    }

    const homo = getBilingualHomographForScheme(code, this.pinyinScheme);
    if (homo) {
      for (let i = 0; i < homo.zh.length; i++) {
        const term = homo.zh[i];
        if ([...term].length === 1 && !seen.has(term)) {
          seen.add(term);
          out.push({ text: term, score: 8.5 - i * 0.2 });
        }
      }
    }

    // Inject & boost user-learned single-char preferences.
    // Cap 1-char CJK unigram boost gently (<= 1.15) so two adjacent learned single chars
    // (e.g. "大"+"只", "是"+"头", "显"+"在") can NEVER overpower a genuine 2-char dictionary
    // phrase ("大致", "石头", "现在"), while still breaking ties among single-char homophones!
    const learned = this.userLexicon.getLearnedCandidates(code);
    for (const item of learned) {
      if ([...item.text].length !== 1 || !/[\u4e00-\u9fff]/.test(item.text)) continue;
      const rawBoost = this.userLexicon.getUnigramBoost(code, item.text);
      const charBoost = Math.min(1.15, rawBoost * 0.28);
      const existing = out.find((c) => c.text === item.text);
      if (existing) {
        existing.score += charBoost;
      } else {
        out.push({ text: item.text, score: 10.5 + charBoost });
      }
    }

    let addedScraped = false;
    if (includeScrapedHotwords && scrapedList.length > 0) {
      const topLexScore = lexList?.[0]?.[1] ?? 10.5;
      const scrapedBase = Math.min(8.5, topLexScore - 2.5);
      for (let i = 0; i < scrapedList.length; i++) {
        const term = scrapedList[i];
        if (!term || seen.has(term)) continue;
        seen.add(term);
        addedScraped = true;
        out.push({
          text: term,
          score: scrapedBase - i * 0.2,
          fromScrapedHotword: true,
        });
      }
    }

    if (learned.length > 0 || addedScraped) {
      out.sort((a, b) => b.score - a.score);
    }

    return out;
  }

  private getZhPhraseCandidates(code: string, includeScrapedHotwords = true): ScoredCandidate[] {
    const out: ScoredCandidate[] = [];
    const seen = new Set<string>();
    const { explicitList, scrapedList } = this.getChineseHotwordLists(code);

    for (let i = 0; i < explicitList.length; i++) {
      const term = explicitList[i];
      if (!term || seen.has(term)) continue;
      seen.add(term);
      out.push({ text: term, score: HOTWORD_ZH_PHRASE_SCORE - i * 0.1 });
    }

    const lexList = this.getLexiconPhrases(code);
    if (lexList) {
      for (const [phrase, freq] of lexList) {
        if (seen.has(phrase)) continue;
        seen.add(phrase);
        out.push({ text: phrase, score: freq });
      }
    }

    const homo = getBilingualHomographForScheme(code, this.pinyinScheme);
    if (homo) {
      for (let i = 0; i < homo.zh.length; i++) {
        const term = homo.zh[i];
        if ([...term].length >= 2 && !seen.has(term)) {
          seen.add(term);
          out.push({ text: term, score: 7.8 - i * 0.2 });
        }
      }
    }

    // Inject & boost user-learned phrase preferences
    const expectedChars = code.length / 2;
    const learned = this.userLexicon.getLearnedCandidates(code);
    for (const item of learned) {
      if ([...item.text].length !== expectedChars || !/^[\u4e00-\u9fff]+$/.test(item.text)) continue;
      const boost = this.userLexicon.getUnigramBoost(code, item.text);
      const existing = out.find((c) => c.text === item.text);
      if (existing) {
        if (boost > 0) {
          const baseFloor = boost >= 3.0 ? 7.6 : 6.2;
          existing.score = Math.max(existing.score, baseFloor) + boost;
        }
      } else {
        out.push({ text: item.text, score: 9.4 + boost });
      }
    }

    // Daily synced trending hotwords: boost brand-new OOV trending phrases cleanly while NEVER
    // overriding existing high-frequency dictionary phrases (still available in Honeycomb/OpenJev).
    const xhCanon = this.adapter.toCanonicalSequence(code);
    const trendingList = xhCanon ? this.trendingZhMap[xhCanon] : undefined;
    if (trendingList && trendingList.length > 0) {
      const trendingBase =
        lexList && lexList.length > 0
          ? Math.min(7.5, lexList[0][1] - 1.5)
          : code.length === 4
            ? 8.6
            : 9.6;
      for (let i = 0; i < trendingList.length; i++) {
        const term = trendingList[i];
        if (!term || seen.has(term) || [...term].length !== expectedChars) continue;
        seen.add(term);
        out.push({
          text: term,
          score: trendingBase - i * 0.15,
        });
      }
    }

    // Auto-scraped webpage hotwords NEVER override exact multi-syllable dictionary phrases,
    // and OOV scraped phrases stay gently below natural common combos unless confirmed by context.
    let addedScraped = false;
    if (includeScrapedHotwords && scrapedList.length > 0) {
      const scrapedBase =
        lexList && lexList.length > 0
          ? Math.min(6.5, lexList[0][1] - 2.5)
          : code.length === 4
            ? 6.8
            : 8.0;
      for (let i = 0; i < scrapedList.length; i++) {
        const term = scrapedList[i];
        if (!term || seen.has(term)) continue;
        seen.add(term);
        addedScraped = true;
        out.push({
          text: term,
          score: scrapedBase - i * 0.2,
          fromScrapedHotword: true,
        });
      }
    }

    if (learned.length > 0 || addedScraped) {
      out.sort((a, b) => b.score - a.score);
    }

    return out;
  }

  private getLexiconDecompositions(
    lowerSlice: string,
    exclude: Set<string>,
    limit = 6
  ): string[] {
    const n = lowerSlice.length;
    if (n < 2 || n % 2 !== 0 || !this.adapter.isCodeString(lowerSlice) || this.adapter.hasIllegalPair(lowerSlice)) {
      return [];
    }
    if (n === 2) {
      const out: string[] = [];
      for (const c of this.getZhCharCandidates(lowerSlice, false)) {
        if (!exclude.has(c.text)) {
          out.push(c.text);
          if (out.length >= limit) break;
        }
      }
      return out;
    }

    type MiniNode = { score: number; text: string };
    const BEAM = 8;
    const buckets: MiniNode[][] = Array.from({ length: n + 1 }, () => []);
    buckets[0].push({ score: 0, text: '' });

    for (let pos = 0; pos < n; pos += 2) {
      const cur = buckets[pos];
      if (cur.length === 0) continue;
      const syl = lowerSlice.slice(pos, pos + 2);
      const charCands = this.getZhCharCandidates(syl, false).slice(0, 4);
      for (const prev of cur) {
        for (const c of charCands) {
          const prevLast = prev.text ? prev.text[prev.text.length - 1] : '';
          const bg = prevLast ? scoreChineseBigram(prevLast, c.text) : 0;
          buckets[pos + 2].push({
            score: prev.score + (c.score - CHAR_BASELINE) + (pos > 0 ? -0.8 : 0) + bg,
            text: prev.text + c.text,
          });
        }
      }
      const maxEl = Math.min(8, n - pos);
      for (let el = 4; el <= maxEl; el += 2) {
        const sub = lowerSlice.slice(pos, pos + el);
        const phrases = this.getZhPhraseCandidates(sub, false).slice(0, 4);
        const bonus = (el / 2 - 2) * MULTI_CHAR_BONUS;
        for (const prev of cur) {
          for (const p of phrases) {
            const bg = prev.text ? scoreChineseBigram(prev.text, p.text) : 0;
            buckets[pos + el].push({
              score: prev.score + (p.score - PHRASE_BASELINE) + bonus + bg,
              text: prev.text + p.text,
            });
          }
        }
      }
      for (let t = pos + 2; t <= Math.min(n, pos + 8); t += 2) {
        if (buckets[t].length <= BEAM) continue;
        buckets[t].sort((a, b) => b.score - a.score);
        const kept: MiniNode[] = [];
        const seenT = new Set<string>();
        for (const nd of buckets[t]) {
          if (seenT.has(nd.text)) continue;
          seenT.add(nd.text);
          kept.push(nd);
          if (kept.length >= BEAM) break;
        }
        buckets[t] = kept;
      }
    }

    const end = buckets[n].sort((a, b) => b.score - a.score);
    const results: string[] = [];
    for (const nd of end) {
      if (!exclude.has(nd.text) && !results.includes(nd.text)) {
        results.push(nd.text);
        if (results.length >= limit) break;
      }
    }
    return results;
  }

  private getZhCandidatesForSlice(lowerSlice: string): ScoredCandidate[] {
    if (lowerSlice.length === 2) {
      // Never synthesize an ASCII pinyin string (e.g. "zhei" for empty `vw`) as a `zh` candidate;
      // returning [] lets spatial/1-key neighbor correction resolve the true Hanzi instead of leaking pinyin.
      return this.getZhCharCandidates(lowerSlice);
    }
    if (lowerSlice.length >= 4 && lowerSlice.length % 2 === 0) {
      const phrases = [...this.getZhPhraseCandidates(lowerSlice)];
      if (lowerSlice.length === 6 || lowerSlice.length === 8) {
        const seen = new Set(phrases.map((p) => p.text));
        for (const c of this.getProductiveChineseConstructionCandidates(lowerSlice)) {
          if (!seen.has(c.text)) {
            seen.add(c.text);
            phrases.push(c);
          }
        }
      }
      return phrases;
    }
    return [];
  }

  private selectDiverseCompositionalPairs<
    T extends { text: string; c1: string; c2: string },
  >(sortedPairs: readonly T[], limit: number): T[] {
    const selected: T[] = [];
    const pickedTexts = new Set<string>();
    const c1Counts = new Map<string, number>();
    const c2Counts = new Map<string, number>();
    for (const cp of sortedPairs) {
      const cnt1 = c1Counts.get(cp.c1) ?? 0;
      const cnt2 = c2Counts.get(cp.c2) ?? 0;
      if (cnt1 >= 3 || cnt2 >= 3) continue;
      c1Counts.set(cp.c1, cnt1 + 1);
      c2Counts.set(cp.c2, cnt2 + 1);
      pickedTexts.add(cp.text);
      selected.push(cp);
      if (selected.length >= limit) return selected;
    }
    for (const cp of sortedPairs) {
      if (pickedTexts.has(cp.text)) continue;
      pickedTexts.add(cp.text);
      selected.push(cp);
      if (selected.length >= limit) break;
    }
    return selected;
  }

  private getCompositional2CharCandidates(
    lower4: string,
    exclude?: Set<string>,
    limit = 10,
    anchorText?: string
  ): string[] {
    if (lower4.length !== 4 || !this.adapter.isCodeString(lower4) || this.adapter.hasIllegalPair(lower4)) return [];
    const syl1 = lower4.slice(0, 2);
    const syl2 = lower4.slice(2, 4);
    const c1List = this.getZhCharCandidates(syl1).slice(0, 14);
    const c2List = this.getZhCharCandidates(syl2).slice(0, 14);

    // Reserve top 1-char homophone mutations anchored on the current 2-char text (e.g. "万字" -> "完字"),
    // so when one character sits below rank 2 of its syllable ("字" behind "子/自/资"), OpenJev ALWAYS sees
    // the exact 1-char swap instead of having all compositional slots filled by Cartesian "子/自" pairs!
    const anchoredOut: string[] = [];
    const anchoredSeen = new Set<string>();
    const anchorChars = anchorText ? [...anchorText] : [];
    if (anchorChars.length === 2 && limit > 0) {
      const [a0, a1] = anchorChars;
      const mut1: string[] = [];
      for (const a of c1List) {
        if (a.text === a0) continue;
        const pair = a.text + a1;
        if (!exclude?.has(pair) && !anchoredSeen.has(pair)) {
          anchoredSeen.add(pair);
          mut1.push(pair);
          if (mut1.length >= 3) break;
        }
      }
      const mut2: string[] = [];
      for (const b of c2List) {
        if (b.text === a1) continue;
        const pair = a0 + b.text;
        if (!exclude?.has(pair) && !anchoredSeen.has(pair)) {
          anchoredSeen.add(pair);
          mut2.push(pair);
          if (mut2.length >= 3) break;
        }
      }
      const maxAnchored = Math.min(limit, 6);
      let i1 = 0;
      let i2 = 0;
      while (anchoredOut.length < maxAnchored && (i1 < mut1.length || i2 < mut2.length)) {
        if (i1 < mut1.length && anchoredOut.length < maxAnchored) {
          anchoredOut.push(mut1[i1++]);
        }
        if (i2 < mut2.length && anchoredOut.length < maxAnchored) {
          anchoredOut.push(mut2[i2++]);
        }
      }
    }

    const remaining = limit - anchoredOut.length;
    if (remaining <= 0) return anchoredOut;

    let cachedPool = this.compositionalPairPoolCache.get(lower4);
    if (!cachedPool) {
      const pool: Array<{ text: string; c1: string; c2: string; score: number }> = [];
      const seenPairs = new Set<string>();
      const pushPair = (c1Text: string, c1Score: number, c2Text: string, c2Score: number): void => {
        const pair = c1Text + c2Text;
        if (seenPairs.has(pair)) return;
        seenPairs.add(pair);
        pool.push({
          text: pair,
          c1: c1Text,
          c2: c2Text,
          score: c1Score + c2Score + scoreChineseBigram(c1Text, c2Text) * 4.0,
        });
      };

      const top1 = c1List.slice(0, 12);
      const top2 = c2List.slice(0, 12);
      for (const a of top1) {
        for (const b of top2) {
          pushPair(a.text, a.score, b.text, b.score);
        }
      }
      const tail1 = this.getLexiconChars(syl1)?.slice(0, 16) ?? [];
      const tail2 = this.getLexiconChars(syl2)?.slice(0, 16) ?? [];
      for (const [t1, s1] of tail1) {
        for (const [t2, s2] of tail2) {
          if (!seenPairs.has(t1 + t2) && scoreChineseBigram(t1, t2) > 0) {
            pushPair(t1, s1, t2, s2);
          }
        }
      }

      pool.sort((x, y) => y.score - x.score);
      cachedPool = pool.slice(0, 32);
      if (this.compositionalPairPoolCache.size >= 512) {
        this.compositionalPairPoolCache.clear();
      }
      this.compositionalPairPoolCache.set(lower4, cachedPool);
    }

    const filteredPool =
      exclude || anchoredSeen.size > 0
        ? cachedPool.filter((cp) => !exclude?.has(cp.text) && !anchoredSeen.has(cp.text))
        : cachedPool;
    const diverse = this.selectDiverseCompositionalPairs(filteredPool, remaining).map((cp) => cp.text);
    return [...anchoredOut, ...diverse];
  }

  /**
   * Returns true if `lower` has at least one 2..4-syllable Quanpin segmentation matching
   * a verified multi-char phrase in lexicon, hotwords, or UserLexicon.
   */
  private hasExactQuanpinPhrase(lower: string): boolean {
    const n = lower.length;
    if (n < 2 || n > 28) return false;
    const edges = this.quanpin.buildSyllableEdges(lower, this.getFuzzyQuanpinMap());
    const dfs = (pos: number, depth: number, canonAcc: string, hasMidSingleVowel: boolean): boolean => {
      if (pos === n) {
        if (depth < 2) return false;
        const phrases = this.getCanonPhrasesWithFuzzy(canonAcc);
        if (phrases && phrases.length > 0) {
          const topFreq = phrases[0][1];
          // Rare phrases (e.g. `change` -> `嫦娥` freq 5.22) or un-apostrophized mid-word single-vowel splits
          // should not suppress `noZhPhraseBonus` on common English words!
          if (hasMidSingleVowel ? topFreq >= 12.0 : topFreq >= 8.0) return true;
        }
        if (this.hotwords?.customZhMap?.[canonAcc]?.length) return true;
        if (this.hotwords?.zhMap?.[canonAcc]?.length && !hasMidSingleVowel) return true;
        if (this.userLexicon.getLearnedCandidates(canonAcc, 'xiaohe').some((c) => [...c.text].length === depth)) {
          return true;
        }
        return false;
      }
      if (depth >= 4) return false;
      for (const e of edges[pos]) {
        const midSingle =
          hasMidSingleVowel || (depth > 0 && e.isSingleVowel && e.letterStart === pos);
        if (dfs(e.end, depth + 1, canonAcc + e.canon, midSingle)) return true;
      }
      return false;
    };
    return dfs(0, 0, '', false);
  }

  /**
   * Variable-length Full Pinyin (全拼 / Quanpin) Syllable-DAG Beam Viterbi solver.
   *
   * Operates directly on the 411-syllable Quanpin DAG while looking up characters,
   * phrases, hotwords, productive constructions (`X不X`/`X一X`), and UserLexicon
   * through canonical 2-char Xiaohe keys (0 KB extra lexicon storage, automatic
   * resolution of split ambiguities like `fangan` = 方案 vs 反感 and `xian` = 西安 vs 先).
   */
  private solveQuanpinChineseHypothesis(
    word: WordItem,
    priors: AiSpanPrior[] = []
  ): TokenHypothesis | null {
    const { raw, lower, spaceBefore, isTrailing } = word;
    if (/[A-Z]/.test(raw)) return null;
    const len = lower.length;
    if (len < 1 || len > 160) return null;

    const edges = this.quanpin.buildSyllableEdges(lower, this.getFuzzyQuanpinMap());
    const reach = new Uint8Array(len + 1);
    reach[0] = 1;
    for (let i = 0; i < len; i++) {
      if (!reach[i]) continue;
      for (const e of edges[i]) {
        reach[e.end] = 1;
      }
    }

    // Determine effective Chinese end position:
    // - Full segmentation (`reach[len] === 1`): solve through `len`
    // - Trailing incomplete syllable prefix (`isTrailing` and `lower.slice(settledEnd)` is valid prefix, e.g. `zhongg` -> `中` + `g`)
    let targetEnd = len;
    let trailingTailRaw = '';
    if (reach[len] !== 1) {
      if (!isTrailing) {
        return null;
      }
      let bestSettled = 0;
      for (let split = len - 1; split >= 1; split--) {
        if (!reach[split]) continue;
        const tailStart = lower[split] === "'" ? split + 1 : split;
        const tail = lower.slice(tailStart);
        if (tail.length === 0 || this.quanpin.isValidPrefix(tail)) {
          bestSettled = split;
          break;
        }
      }
      if (bestSettled === 0) {
        return null;
      }
      targetEnd = bestSettled;
      trailingTailRaw = raw.slice(bestSettled);
    }

    const BEAM_WIDTH = 6;
    const TOP_CHAR_CANDS = 8;
    const TOP_PHRASE_CANDS = 4;
    const SINGLE_VOWEL_MIDWORD_PENALTY = -2.5;

    const validPriors = priors.filter((p) => p.start >= 0 && p.end <= targetEnd && p.start < p.end);
    const zhPriorByStart = new Map<number, AiSpanPrior>();
    for (const p of validPriors) {
      if (p.lang === 'zh') {
        zhPriorByStart.set(p.start, p);
      }
    }
    const crossesAnyPrior = (fromPos: number, toPos: number): boolean => {
      for (const p of validPriors) {
        if (fromPos < p.end && toPos > p.start) {
          if (fromPos !== p.start || toPos !== p.end) return true;
        }
      }
      return false;
    };

    interface QpBeamState {
      score: number;
      prevPos: number;
      prevStateIdx: number;
      seg: SegmentDraft;
      lastText: string;
    }

    const beams: QpBeamState[][] = Array.from({ length: targetEnd + 1 }, () => []);

    const pushState = (toPos: number, st: QpBeamState): void => {
      const list = beams[toPos];
      list.push(st);
      list.sort((a, b) => b.score - a.score);
      if (list.length > BEAM_WIDTH) {
        list.length = BEAM_WIDTH;
      }
    };

    const getPriorTransitions = (
      fromPos: number
    ): Array<{ baseScore: number; prevStateIdx: number; prevText: string }> => {
      if (fromPos === 0) {
        return [{ baseScore: 0, prevStateIdx: -1, prevText: '' }];
      }
      return beams[fromPos].map((st, idx) => ({
        baseScore: st.score,
        prevStateIdx: idx,
        prevText: st.lastText,
      }));
    };

    // Helper: lookup canonical 1-char candidates (lexicon + fuzzy + hotwords + UserLexicon)
    const getCanonCharCands = (canon: string): ScoredCandidate[] => {
      const merged = new Map<string, number>();
      const base = this.getCanonCharsWithFuzzy(canon);
      if (base) {
        for (const [ch, freq] of base) {
          merged.set(ch, Math.max(merged.get(ch) ?? -Infinity, freq));
        }
      }
      const learned = this.userLexicon.getLearnedCandidates(canon, 'xiaohe');
      for (const item of learned) {
        if ([...item.text].length !== 1) continue;
        const baseScore = merged.get(item.text) ?? 10.5;
        const rawBoost = this.userLexicon.getUnigramBoost(canon, item.text, 'xiaohe');
        const charBoost = Math.min(1.15, rawBoost * 0.28);
        merged.set(item.text, Math.max(merged.get(item.text) ?? -Infinity, baseScore + charBoost));
      }
      return Array.from(merged.entries())
        .map(([text, score]) => ({ text, score }))
        .sort((a, b) => b.score - a.score);
    };

    // Helper: lookup canonical 2..4-char phrase candidates (lexicon + fuzzy + hotwords + UserLexicon + productive X不X/X一X)
    const getCanonPhraseCands = (canon: string, charCount: number): ScoredCandidate[] => {
      const merged = new Map<string, number>();
      const base = this.getCanonPhrasesWithFuzzy(canon);
      if (base) {
        for (const [p, freq] of base) {
          if ([...p].length !== charCount) continue;
          merged.set(p, Math.max(merged.get(p) ?? -Infinity, freq));
        }
      }
      const customHw = this.hotwords?.customZhMap?.[canon];
      if (customHw) {
        for (const p of customHw) {
          if ([...p].length !== charCount) continue;
          merged.set(p, Math.max(merged.get(p) ?? -Infinity, 17.5));
        }
      }
      const scrapedHw = this.hotwords?.zhMap?.[canon];
      if (scrapedHw) {
        for (const p of scrapedHw) {
          if ([...p].length !== charCount) continue;
          const prev = merged.get(p);
          merged.set(p, prev !== undefined ? prev + 3.0 : 12.5);
        }
      }
      const trendingHw = this.trendingZhMap[canon];
      if (trendingHw && trendingHw.length > 0) {
        const topBase = base && base.length > 0 ? base[0][1] : undefined;
        const trendingBase =
          topBase !== undefined
            ? Math.min(7.5, topBase - 1.5)
            : charCount === 2
              ? 8.6
              : 9.6;
        for (let i = 0; i < trendingHw.length; i++) {
          const p = trendingHw[i];
          if ([...p].length !== charCount) continue;
          if (!merged.has(p)) {
            merged.set(p, trendingBase - i * 0.15);
          }
        }
      }
      const learned = this.userLexicon.getLearnedCandidates(canon, 'xiaohe');
      for (const item of learned) {
        if ([...item.text].length !== charCount) continue;
        const rawPrev = merged.get(item.text);
        const boost = this.userLexicon.getUnigramBoost(canon, item.text, 'xiaohe');
        const base =
          rawPrev === undefined
            ? 10.5
            : boost > 0
              ? Math.max(rawPrev, boost >= 3.0 ? 7.6 : 6.2)
              : rawPrev;
        merged.set(item.text, Math.max(rawPrev ?? -Infinity, base + boost));
      }
      if (charCount === 3 || charCount === 4) {
        for (const prod of this.getProductiveChineseConstructionCandidates(canon)) {
          if ([...prod.text].length !== charCount) continue;
          merged.set(prod.text, Math.max(merged.get(prod.text) ?? -Infinity, prod.score));
        }
      }
      return Array.from(merged.entries())
        .map(([text, score]) => ({ text, score }))
        .sort((a, b) => b.score - a.score);
    };

    for (let pos = 0; pos < targetEnd; pos++) {
      if (pos > 0 && beams[pos].length === 0) continue;
      const incoming = getPriorTransitions(pos);

      // 0. Respect Layer 2 / User-locked Zh span priors pinned at `pos`
      const pinned = zhPriorByStart.get(pos);
      if (pinned && pinned.end <= targetEnd) {
        const sliceRaw = raw.slice(pinned.start, pinned.end);
        const sliceLower = lower.slice(pinned.start, pinned.end);
        const canonKey =
          this.quanpin.canonicalizeSequenceForText(sliceLower, pinned.text, this.lexicon) ??
          this.quanpin.segmentQuick(sliceLower)?.canons.join('');
        const segSyls = this.quanpin.segmentQuick(sliceLower)?.syllables;
        const charCount = [...pinned.text].length;
        const cands =
          canonKey && charCount === 1
            ? getCanonCharCands(canonKey)
            : canonKey
              ? getCanonPhraseCands(canonKey, charCount)
              : [];
        const alts = dedupeStrings([pinned.text, ...cands.slice(0, 11).map((c) => c.text)]);
        const baseEdgeScore = (cands[0]?.score ?? 13.0) - (charCount === 1 ? CHAR_BASELINE : PHRASE_BASELINE) + 3.0;
        for (const inc of incoming) {
          pushState(pinned.end, {
            score: inc.baseScore + baseEdgeScore,
            prevPos: pos,
            prevStateIdx: inc.prevStateIdx,
            lastText: pinned.text,
            seg: {
              raw: sliceRaw,
              text: pinned.text,
              lang: 'zh',
              alternatives: alts,
              score: baseEdgeScore,
              secondScore: baseEdgeScore - 3.0,
              spaceBefore: pos === 0 ? spaceBefore : false,
              prior: pinned,
              ...(canonKey ? { canonicalRaw: canonKey } : {}),
              ...(segSyls && segSyls.length === charCount ? { syllables: segSyls } : {}),
            },
          });
        }
        continue;
      }

      // 1. Single-syllable (1-char) Chinese edges
      for (const e1 of edges[pos]) {
        if (e1.end > targetEnd || crossesAnyPrior(pos, e1.end)) continue;
        const cands = getCanonCharCands(e1.canon);
        if (cands.length === 0) continue;
        const sliceRaw = raw.slice(pos, e1.end);
        // Penalize standalone 1-letter vowels (`a`/`e`/`o`) when glued inside a longer multi-syllable word
        // so English words like `are` (`a+re`), `one` (`o+ne`), `see` (`se+e`), `mean` (`me+an`) don't turn into junk Chinese!
        const vowelPen =
          e1.isSingleVowel && targetEnd > 1 && e1.letterStart === pos
            ? SINGLE_VOWEL_MIDWORD_PENALTY
            : 0;
        const joinPenalty = pos > 0 ? -0.9 : 0;

        for (const inc of incoming) {
          const rescored = cands.slice(0, TOP_CHAR_CANDS).map((c) => {
            const bg =
              inc.prevText
                ? scoreChineseBigram(inc.prevText, c.text) +
                  this.userLexicon.getBigramBoost(inc.prevText, e1.canon, c.text, 'xiaohe')
                : 0;
            return { text: c.text, total: c.score - CHAR_BASELINE + joinPenalty + bg + vowelPen };
          });
          rescored.sort((a, b) => b.total - a.total);
          const alts = dedupeStrings([
            ...rescored.map((r) => r.text),
            ...cands.slice(0, 12).map((c) => c.text),
          ]);
          const keepCount = Math.min(3, rescored.length);
          for (let ci = 0; ci < keepCount; ci++) {
            const picked = rescored[ci];
            const runner = rescored[ci === 0 ? 1 : 0];
            pushState(e1.end, {
              score: inc.baseScore + picked.total,
              prevPos: pos,
              prevStateIdx: inc.prevStateIdx,
              lastText: picked.text,
              seg: {
                raw: sliceRaw,
                text: picked.text,
                lang: 'zh',
                alternatives:
                  ci === 0 ? alts : dedupeStrings([picked.text, ...alts], 12),
                score: picked.total,
                secondScore: runner ? runner.total : picked.total - 4.0,
                spaceBefore: pos === 0 ? spaceBefore : false,
                canonicalRaw: e1.canon,
                syllables: [e1.rawSyl],
              },
            });
          }
        }
      }

      // 2. Multi-syllable (2..4-char) Chinese phrase edges via DAG path enumeration
      const expandPhrase = (
        curPos: number,
        depth: number,
        canonAcc: string,
        sylsAcc: string[],
        hasMidSingleVowel: boolean
      ): void => {
        if (depth >= 2) {
          if (!crossesAnyPrior(pos, curPos)) {
            const cands = getCanonPhraseCands(canonAcc, depth);
            if (cands.length > 0) {
              const sliceRaw = raw.slice(pos, curPos);
              const lengthBonus = depth >= 3 ? (depth - 2) * 1.4 : 0;
              const phraseVowelPen = hasMidSingleVowel ? SINGLE_VOWEL_MIDWORD_PENALTY : 0;
              for (const inc of incoming) {
                const rescored = cands.slice(0, TOP_PHRASE_CANDS).map((c) => {
                  const bg =
                    inc.prevText
                      ? scoreChineseBigram(inc.prevText, c.text) +
                        this.userLexicon.getBigramBoost(inc.prevText, canonAcc, c.text, 'xiaohe')
                      : 0;
                  return {
                    text: c.text,
                    total: c.score - PHRASE_BASELINE + lengthBonus + phraseVowelPen + bg,
                  };
                });
                rescored.sort((a, b) => b.total - a.total);
                const best = rescored[0];
                const second = rescored[1];
                const alts = dedupeStrings([
                  ...rescored.map((r) => r.text),
                  ...cands.slice(0, 10).map((c) => c.text),
                ]);
                if (depth === 2 && alts.length < 8) {
                  for (const comp of this.getCompositional2CharCandidates(canonAcc, new Set(alts), 6)) {
                    alts.push(comp);
                  }
                }
                pushState(curPos, {
                  score: inc.baseScore + best.total,
                  prevPos: pos,
                  prevStateIdx: inc.prevStateIdx,
                  lastText: best.text,
                  seg: {
                    raw: sliceRaw,
                    text: best.text,
                    lang: 'zh',
                    alternatives: alts,
                    score: best.total,
                    secondScore: second ? second.total : best.total - 4.0,
                    spaceBefore: pos === 0 ? spaceBefore : false,
                    canonicalRaw: canonAcc,
                    syllables: [...sylsAcc],
                  },
                });
              }
            }
          }
        }
        if (depth >= 4 || curPos >= targetEnd) return;
        for (const nextEdge of edges[curPos]) {
          if (nextEdge.end > targetEnd) continue;
          const nextMidSingle =
            hasMidSingleVowel || (nextEdge.isSingleVowel && nextEdge.letterStart === curPos);
          sylsAcc.push(nextEdge.rawSyl);
          expandPhrase(nextEdge.end, depth + 1, canonAcc + nextEdge.canon, sylsAcc, nextMidSingle);
          sylsAcc.pop();
        }
      };

      for (const e1 of edges[pos]) {
        if (e1.end > targetEnd) continue;
        expandPhrase(e1.end, 1, e1.canon, [e1.rawSyl], false);
      }
    }

    const endBeam = beams[targetEnd];
    if (endBeam.length === 0) return null;

    const reconstruct = (stateIdx: number): { segments: SegmentDraft[]; fullText: string } => {
      const segs: SegmentDraft[] = [];
      let curPos = targetEnd;
      let curIdx = stateIdx;
      while (curPos > 0) {
        const st = beams[curPos][curIdx];
        if (!st) break;
        segs.push(st.seg);
        curPos = st.prevPos;
        curIdx = st.prevStateIdx;
      }
      segs.reverse();
      return { segments: segs, fullText: segs.map((s) => s.text).join('') };
    };

    const bestPath = reconstruct(0);
    const segments = bestPath.segments.map((s) => ({ ...s, alternatives: [...s.alternatives] }));

    // Merge close competing split-ambiguity runner-ups (e.g. `fangan`: 方案 vs 反感, `xian`: 西安 vs 先)
    // into `alternatives` when a single segment covers the entire span!
    if (segments.length === 1 && endBeam.length > 1) {
      const topScore = endBeam[0].score;
      for (let i = 1; i < endBeam.length; i++) {
        const altPath = reconstruct(i);
        if (topScore - endBeam[i].score <= 4.5 && altPath.fullText && !segments[0].alternatives.includes(altPath.fullText)) {
          segments[0].alternatives.splice(1, 0, altPath.fullText);
          if (endBeam[i].score > segments[0].secondScore) {
            segments[0].secondScore = endBeam[i].score;
          }
        }
      }
    }

    let totalScore = endBeam[0].score;
    if (trailingTailRaw) {
      totalScore += -4.2;
      segments.push({
        raw: trailingTailRaw,
        text: trailingTailRaw,
        lang: 'raw',
        alternatives: [trailingTailRaw],
        score: -4.2,
        secondScore: -8.0,
        spaceBefore: false,
      });
    }

    const topTexts = dedupeStrings(
      endBeam.slice(0, 3).map((_, idx) => reconstruct(idx).fullText + trailingTailRaw)
    );

    return {
      lang: 'zh',
      totalScore,
      segments,
      topTexts,
    };
  }

  private solveChineseHypothesis(
    word: WordItem,
    priors: AiSpanPrior[] = []
  ): TokenHypothesis | null {
    if (this.isQuanpin) {
      return this.solveQuanpinChineseHypothesis(word, priors);
    }
    const { raw, lower, spaceBefore, isTrailing } = word;
    if (/[A-Z]/.test(raw)) {
      return null;
    }
    const len = lower.length;
    if (len < 2) {
      return null;
    }

    const hasIllegal = this.hasIllegalPairWithFuzzy(lower);
    const hasZhPrior = priors.some(
      (p) => p.lang === 'zh' && p.start >= 0 && p.end <= len && p.start < p.end
    );
    // For short tokens (len <= 5), any illegal Xiaohe pair immediately prunes Chinese
    // so short English words/identifiers/typos ("in", "st", "be", "ctx", "raect", "serde") stay pure English.
    // For streams of len >= 6, allow fault-tolerant beam decoding so ONE mistyped/missed/extra key
    // NEVER collapses an entire Chinese sentence into raw letters!
    if (hasIllegal && len < 6 && !hasZhPrior) {
      return null;
    }

    // Also allow 1-char phase-shift recovery on long odd-length streams (len >= 9, e.g. 1 missed/extra key
    // inside a continuous Chinese sentence whose shifted pairs accidentally remained legal Xiaohe).
    const hasOddZhPrior = priors.some(
      (p) =>
        p.lang === 'zh' &&
        p.start >= 0 &&
        p.end <= len &&
        p.start < p.end &&
        (p.isOneDrop || p.start % 2 === 1 || p.end % 2 === 1 || (p.end === len && len % 2 === 1))
    );
    const allowFaultTolerant = hasIllegal || (len >= 9 && len % 2 === 1);
    const evenLen = allowFaultTolerant || hasOddZhPrior ? len : len - (len % 2);
    const hasTrailingKey = !allowFaultTolerant && !hasOddZhPrior && len % 2 === 1;
    const BEAM_WIDTH = 6;
    const TOP_CANDS_PER_EDGE = 4;
    const TOP_CHAR_CANDS_PER_EDGE = 8;
    const MAX_RAW_SKIPS = Math.min(5, Math.floor(len / 5) + 1);
    const RAW_SKIP_2_PENALTY = -9.0;
    const RAW_SKIP_1_PENALTY = -9.6;

    const validPriors = priors.filter((p) => p.start >= 0 && p.end <= evenLen && p.start < p.end);
    const zhPriorByStart = new Map<number, AiSpanPrior>();
    for (const p of validPriors) {
      if (p.lang === 'zh') {
        zhPriorByStart.set(p.start, p);
      }
    }
    const crossesAnyPrior = (fromPos: number, toPos: number): boolean => {
      for (const p of validPriors) {
        if (fromPos < p.end && toPos > p.start) {
          if (p.lang !== 'zh' || fromPos !== p.start || toPos !== p.end) {
            return true;
          }
        }
      }
      return false;
    };

    interface BeamNode {
      score: number;
      prevNode: BeamNode | null;
      prevPos: number;
      sliceRaw: string;
      chosenText: string;
      lang: 'zh' | 'raw';
      cands: ScoredCandidate[];
      edgeScore: number;
      secondEdgeScore: number;
      zhCount: number;
      phraseCount: number;
      skipCount: number;
      priorRef?: AiSpanPrior;
      fromScrapedHotword?: boolean;
    }

    const beams: BeamNode[][] = Array.from({ length: evenLen + 1 }, () => []);
    beams[0].push({
      score: 0,
      prevNode: null,
      prevPos: -1,
      sliceRaw: '',
      chosenText: '',
      lang: 'zh',
      cands: [],
      edgeScore: 0,
      secondEdgeScore: -Infinity,
      zhCount: 0,
      phraseCount: 0,
      skipCount: 0,
    });

    const insertBeam = (targetPos: number, node: BeamNode): void => {
      if (targetPos > evenLen) return;
      const bucket = beams[targetPos];
      if (bucket.length >= BEAM_WIDTH && node.score <= bucket[BEAM_WIDTH - 1].score) {
        return;
      }
      // Deduplicate by chosenText + lang at the same position, keeping the highest score
      const existingIdx = bucket.findIndex(
        (b) => b.chosenText === node.chosenText && b.lang === node.lang
      );
      if (existingIdx >= 0) {
        if (node.score > bucket[existingIdx].score) {
          bucket[existingIdx] = node;
          bucket.sort((a, b) => b.score - a.score);
        }
        return;
      }
      bucket.push(node);
      bucket.sort((a, b) => b.score - a.score);
      if (bucket.length > BEAM_WIDTH) {
        bucket.length = BEAM_WIDTH;
      }
    };

    const scoreZhTransition = (
      prev: BeamNode,
      pos: number,
      candText: string,
      code: string
    ): number => {
      if (prev.chosenText && prev.lang === 'zh') {
        const prev2Text =
          prev.prevNode && prev.prevNode.lang === 'zh' ? prev.prevNode.chosenText : '';
        const isBos2 =
          prev.prevPos === 0 &&
          evenLen >= 4 &&
          (!prev.prevNode || prev.prevNode.chosenText === '');
        return (
          scoreChineseBigram(prev.chosenText, candText) +
          scoreChineseTrigram(prev2Text, prev.chosenText, candText) +
          (isBos2 ? scoreChineseBos2(prev.chosenText, candText) : 0) +
          this.userLexicon.getBigramBoost(prev.chosenText, code, candText)
        );
      }
      return pos === 0 && evenLen >= 4 ? scoreChineseBos(candText) : 0;
    };

    const stepInc = allowFaultTolerant || hasOddZhPrior ? 1 : 2;
    for (let pos = 0; pos < evenLen; pos += stepInc) {
      const curBeam = beams[pos];
      if (curBeam.length === 0) continue;

      let matchedZhAtPos = false;
      const pinnedZh = zhPriorByStart.get(pos);

      // 0. Enforced Layer-2 Chinese span prior starting at `pos`
      if (pinnedZh) {
        matchedZhAtPos = true;
        const sliceLower = lower.slice(pos, pinnedZh.end);
        const canonLower = pinnedZh.canonicalRaw?.toLowerCase();
        const codeForCands =
          pinnedZh.isOneDrop &&
          canonLower &&
          this.adapter.isCodeString(canonLower) &&
          canonLower.length % 2 === 0
            ? canonLower
            : sliceLower;
        const baseCands = this.getZhCandidatesForSlice(codeForCands);
        const cands = baseCands.some((c) => c.text === pinnedZh.text)
          ? baseCands
          : [{ text: pinnedZh.text, score: 50 }, ...baseCands];
        const charCount = Math.max(1, Math.floor(codeForCands.length / 2));
        for (const prev of curBeam) {
          const bigramBonus = scoreZhTransition(prev, pos, pinnedZh.text, codeForCands);
          const edgeScore = 50 + bigramBonus;
          insertBeam(pinnedZh.end, {
            score: prev.score + edgeScore,
            prevNode: prev,
            prevPos: pos,
            sliceRaw: raw.slice(pos, pinnedZh.end),
            chosenText: pinnedZh.text,
            lang: 'zh',
            cands,
            edgeScore,
            secondEdgeScore: 0,
            zhCount: prev.zhCount + charCount,
            phraseCount: prev.phraseCount + (charCount >= 2 ? 1 : 0),
            skipCount: prev.skipCount,
            priorRef: pinnedZh,
          });
        }
        continue;
      }

      // 1. Single 2-key Xiaohe syllable
      if (pos + 2 <= evenLen && !crossesAnyPrior(pos, pos + 2)) {
        const code2 = lower.slice(pos, pos + 2);
        const effectiveCharCands = this.getZhCharCandidates(code2);
        if (effectiveCharCands.length > 0) {
          matchedZhAtPos = true;
          const joinPenalty = pos > 0 ? -0.9 : 0;
          const limit = Math.min(TOP_CHAR_CANDS_PER_EDGE, effectiveCharCands.length);
          for (const prev of curBeam) {
            const charEdgeScores = new Array<number>(limit);
            let top1Idx = -1;
            let top1Score = -Infinity;
            let top2Score = -Infinity;
            for (let ci = 0; ci < limit; ci++) {
              const cand = effectiveCharCands[ci];
              const bigramBonus = scoreZhTransition(prev, pos, cand.text, code2);
              const s = cand.score - CHAR_BASELINE + joinPenalty + bigramBonus;
              charEdgeScores[ci] = s;
              if (s > top1Score) {
                top2Score = top1Score;
                top1Score = s;
                top1Idx = ci;
              } else if (s > top2Score) {
                top2Score = s;
              }
            }
            for (let ci = 0; ci < limit; ci++) {
              const cand = effectiveCharCands[ci];
              const edgeScore = charEdgeScores[ci];
              const altBest = ci === top1Idx ? top2Score : top1Score;
              const secondEdgeScore = altBest > edgeScore - 8.0 ? altBest : edgeScore - 8.0;
              insertBeam(pos + 2, {
                score: prev.score + edgeScore,
                prevNode: prev,
                prevPos: pos,
                sliceRaw: raw.slice(pos, pos + 2),
                chosenText: cand.text,
                lang: 'zh',
                cands: effectiveCharCands,
                edgeScore,
                secondEdgeScore,
                zhCount: prev.zhCount + 1,
                phraseCount: prev.phraseCount,
                skipCount: prev.skipCount,
                fromScrapedHotword: Boolean(cand.fromScrapedHotword),
              });
            }
          }
        }
      }

      // 2. Multi-syllable Xiaohe phrases (len 4, 6, 8, ... up to maxPhraseKeyLen)
      const maxEdge = Math.min(this.maxPhraseKeyLen, evenLen - pos);
      for (let edgeLen = 4; edgeLen <= maxEdge; edgeLen += 2) {
        if (crossesAnyPrior(pos, pos + edgeLen)) continue;
        const phraseCode = lower.slice(pos, pos + edgeLen);
        const phraseCands = this.getZhPhraseCandidates(phraseCode);
        if (phraseCands.length === 0) continue;

        matchedZhAtPos = true;
        const charCount = edgeLen / 2;
        const bonus = (charCount - 2) * MULTI_CHAR_BONUS;
        const limit = Math.min(TOP_CANDS_PER_EDGE, phraseCands.length);
        const targetPos = pos + edgeLen;

        const compC1s = edgeLen === 4 ? this.getZhCharCandidates(phraseCode.slice(0, 2)).slice(0, 6) : [];
        const compC2s = edgeLen === 4 ? this.getZhCharCandidates(phraseCode.slice(2, 4)).slice(0, 6) : [];
        const syl1Code = edgeLen === 4 ? phraseCode.slice(0, 2) : '';
        const syl2Code = edgeLen === 4 ? phraseCode.slice(2, 4) : '';
        const c1Join = pos > 0 ? -0.9 : 0;

        // Precompute prev-independent c1+c2 bigram/BOS2/user-lexicon base scores once across the beam.
        const isPos0 = pos === 0 && evenLen >= 4;
        const compPairBase =
          edgeLen === 4
            ? compC1s.map((c1) =>
                compC2s.map((c2) => ({
                  c2Text: c2.text,
                  pairText: c1.text + c2.text,
                  base2:
                    c2.score -
                    CHAR_BASELINE -
                    0.9 +
                    scoreChineseBigram(c1.text, c2.text) +
                    (isPos0 ? scoreChineseBos2(c1.text, c2.text) : 0) +
                    this.userLexicon.getBigramBoost(c1.text, syl2Code, c2.text),
                }))
              )
            : null;

        for (const prev of curBeam) {
          let top1CompText = '';
          let top1CompScore = -Infinity;
          let top2CompScore = -Infinity;
          if (compPairBase) {
            const prevZh = prev.chosenText && prev.lang === 'zh' ? prev.chosenText : '';
            for (let i1 = 0; i1 < compC1s.length; i1++) {
              const c1 = compC1s[i1];
              const bg1 = scoreZhTransition(prev, pos, c1.text, syl1Code);
              const s1 = c1.score - CHAR_BASELINE + c1Join + bg1;
              const row = compPairBase[i1];
              for (let i2 = 0; i2 < row.length; i2++) {
                const p2 = row[i2];
                const s11 = s1 + p2.base2 + (prevZh ? scoreChineseTrigram(prevZh, c1.text, p2.c2Text) : 0);
                if (s11 > top1CompScore) {
                  if (p2.pairText !== top1CompText) {
                    top2CompScore = top1CompScore;
                  }
                  top1CompScore = s11;
                  top1CompText = p2.pairText;
                } else if (s11 > top2CompScore && p2.pairText !== top1CompText) {
                  top2CompScore = s11;
                }
              }
            }
          }

          const phraseEdgeScores = new Array<number>(limit);
          let pTop1Idx = -1;
          let pTop1Score = -Infinity;
          let pTop2Score = -Infinity;
          for (let ci = 0; ci < limit; ci++) {
            const cand = phraseCands[ci];
            const bigramBonus = scoreZhTransition(prev, pos, cand.text, phraseCode);
            const s = cand.score - PHRASE_BASELINE + bonus + bigramBonus;
            phraseEdgeScores[ci] = s;
            if (s > pTop1Score) {
              pTop2Score = pTop1Score;
              pTop1Score = s;
              pTop1Idx = ci;
            } else if (s > pTop2Score) {
              pTop2Score = s;
            }
          }

          for (let ci = 0; ci < limit; ci++) {
            const cand = phraseCands[ci];
            const edgeScore = phraseEdgeScores[ci];
            const altBest = ci === pTop1Idx ? pTop2Score : pTop1Score;
            let secondEdgeScore = altBest > edgeScore - 8.0 ? altBest : edgeScore - 8.0;
            if (edgeLen === 4) {
              const compAltScore = top1CompText === cand.text ? top2CompScore : top1CompScore;
              if (compAltScore > secondEdgeScore) {
                secondEdgeScore = compAltScore;
              }
              // Low-frequency 2-char phrases whose constituent single chars are both high-frequency
              // (e.g. 革新 6.77 vs 个+新, 现象 9.37 vs 先+想, 在座 6.58 vs 再+做) stay uncertain for Layer 2.
              if (
                !cand.fromScrapedHotword &&
                cand.score < 10.0 &&
                (compC1s[0]?.score ?? 0) >= 12.0 &&
                (compC2s[0]?.score ?? 0) >= 12.0 &&
                this.userLexicon.getUnigramBoost(phraseCode, cand.text) <= 0
              ) {
                secondEdgeScore = Math.max(
                  secondEdgeScore,
                  edgeScore - (MARGIN_UNCERTAIN_THRESHOLD - 0.1)
                );
              }
            }
            insertBeam(targetPos, {
              score: prev.score + edgeScore,
              prevNode: prev,
              prevPos: pos,
              sliceRaw: raw.slice(pos, pos + edgeLen),
              chosenText: cand.text,
              lang: 'zh',
              cands: phraseCands,
              edgeScore,
              secondEdgeScore,
              zhCount: prev.zhCount + charCount,
              phraseCount: prev.phraseCount + 1,
              skipCount: prev.skipCount,
              fromScrapedHotword: Boolean(cand.fromScrapedHotword),
            });
          }
        }
      }

      // 2b. Productive Chinese morphological & syntactic constructions (6-key & 8-key):
      //     X不X (行不行/爽不爽), X不XY (开不开会/跑不跑步/喜不喜欢/可不可以), X没X / X没XY (有没有/吃没吃饭),
      //     X一X (试一试/刷一刷), X了X (试了试/改了改), X来X去 (改来改去/想来想去),
      //     AABB (清清楚楚/认认真真), ABAB (测试测试/考虑考虑), 一A一A (一步一步/一个一个)
      for (const edgeLen of [6, 8] as const) {
        if (pos + edgeLen > evenLen || crossesAnyPrior(pos, pos + edgeLen)) continue;
        const sliceLower = lower.slice(pos, pos + edgeLen);
        const constructCands = this.getProductiveChineseConstructionCandidates(sliceLower);
        if (constructCands.length === 0) continue;

        matchedZhAtPos = true;
        const targetPos = pos + edgeLen;
        const charCount = edgeLen / 2;
        const bonus = (charCount - 2) * MULTI_CHAR_BONUS + (charCount >= 4 ? 3.4 : 0.8);
        const limit = Math.min(TOP_CANDS_PER_EDGE, constructCands.length);
        for (const prev of curBeam) {
          for (let ci = 0; ci < limit; ci++) {
            const cand = constructCands[ci];
            const bigramBonus = scoreZhTransition(prev, pos, cand.text, sliceLower);
            const edgeScore = cand.score - PHRASE_BASELINE + bonus + bigramBonus;
            const secondEdgeScore =
              constructCands.length > 1
                ? constructCands[ci === 0 ? 1 : 0].score - PHRASE_BASELINE + bonus + bigramBonus
                : edgeScore - 1.5;
            insertBeam(targetPos, {
              score: prev.score + edgeScore,
              prevNode: prev,
              prevPos: pos,
              sliceRaw: raw.slice(pos, targetPos),
              chosenText: cand.text,
              lang: 'zh',
              cands: constructCands,
              edgeScore,
              secondEdgeScore,
              zhCount: prev.zhCount + charCount,
              phraseCount: prev.phraseCount + 1,
              skipCount: prev.skipCount,
              fromScrapedHotword: Boolean(cand.fromScrapedHotword),
            });
          }
        }
      }

      // 3. Fault-tolerant typo / phase-shift recovery inside Chinese streams (keeps all surrounding Chinese intact!)
      if (allowFaultTolerant) {
        // 3a. QWERTY-Adjacent 1-Key Shuangpin Phrase Self-Healing (touchscreen / neighbor-key mode only):
        //     When a 2- or 3-char slice has EXACTLY ONE illegal Xiaohe pair (e.g. "uursfa" -> "uurufa" 输入法,
        //     "womfjmts" -> "womfjmtr" 今天), probe physically adjacent QWERTY keys for that illegal pair
        //     and emit matching dictionary phrases with a modest typo penalty + uncertain flag for Layer 2.
        const isGuardedEnWord =
          !this.activeNeighborKeyCorrection ||
          (len <= 10 &&
            (this.spellChecker.hasBaseWord(lower) ||
              this.spellChecker
                .suggest(lower, 3)
                .some((s) => s.distance <= 1 && s.freq >= 8.2)));
        if (!isGuardedEnWord) {
          for (const edgeLen of [4, 6] as const) {
            if (pos + edgeLen > evenLen || crossesAnyPrior(pos, pos + edgeLen)) continue;
            const sliceLower = lower.slice(pos, pos + edgeLen);
            let badOffset = -1;
            let badCount = 0;
            for (let k = 0; k < edgeLen; k += 2) {
              if (!this.adapter.isValidPair(sliceLower.slice(k, k + 2))) {
                badOffset = k;
                badCount++;
              }
            }
            if (badCount !== 1 || badOffset < 0) continue;

            const targetPos = pos + edgeLen;
            const charCount = edgeLen / 2;
            const bonus = (charCount - 2) * MULTI_CHAR_BONUS;
            const QWERTY_TYPO_PENALTY = -3.8;
            const seenHealed = new Map<string, { cand: ScoredCandidate; healedCode: string }>();

            for (const subIdx of [badOffset, badOffset + 1]) {
              const origCh = sliceLower[subIdx];
              const neighbors = getQwertyAdjacentKeys(origCh);
              for (const nb of neighbors) {
                if (!this.adapter.isValidCodeChar(nb)) continue;
                const healedCode =
                  sliceLower.slice(0, subIdx) + nb + sliceLower.slice(subIdx + 1);
                if (!this.adapter.isValidPair(healedCode.slice(badOffset, badOffset + 2))) continue;
                const phraseCands = this.getZhPhraseCandidates(healedCode);
                if (phraseCands.length === 0) continue;
                const topCand = phraseCands[0];
                if (topCand.score < 7.5) continue;
                const existing = seenHealed.get(topCand.text);
                if (!existing || topCand.score > existing.cand.score) {
                  seenHealed.set(topCand.text, { cand: topCand, healedCode });
                }
              }
            }

            if (seenHealed.size > 0) {
              const healedList = Array.from(seenHealed.values())
                .sort((a, b) => b.cand.score - a.cand.score)
                .slice(0, 3);
              const allCands = healedList.map((h) => h.cand);
              for (const prev of curBeam) {
                if (prev.skipCount >= MAX_RAW_SKIPS) continue;
                for (const h of healedList) {
                  const bigramBonus = scoreZhTransition(prev, pos, h.cand.text, h.healedCode);
                  const edgeScore =
                    h.cand.score - PHRASE_BASELINE + bonus + bigramBonus + QWERTY_TYPO_PENALTY;
                  insertBeam(targetPos, {
                    score: prev.score + edgeScore,
                    prevNode: prev,
                    prevPos: pos,
                    sliceRaw: raw.slice(pos, targetPos),
                    chosenText: h.cand.text,
                    lang: 'zh',
                    cands: allCands,
                    edgeScore,
                    // Mark uncertain so Layer 2 OpenJev & Honeycomb/Slot-Machine can confirm or swap
                    secondEdgeScore: edgeScore - 0.5,
                    zhCount: prev.zhCount + charCount,
                    phraseCount: prev.phraseCount + 1,
                    skipCount: prev.skipCount + 1,
                  });
                }
              }
            }
          }
        }

        for (const prev of curBeam) {
          if (prev.skipCount >= MAX_RAW_SKIPS) continue;
          // 1-char slip skip (handles missing/extra keystroke phase shift or trailing single key)
          const isFinalSingle = pos + 1 === evenLen;
          if (
            !crossesAnyPrior(pos, pos + 1) &&
            (isFinalSingle ||
              !matchedZhAtPos ||
              (pos === 0 &&
                pos + 4 <= evenLen &&
                this.adapter.hasIllegalPair(lower.slice(2, 4)) &&
                !this.adapter.hasIllegalPair(lower.slice(1, 3))) ||
              (pos >= 2 &&
                pos + 3 <= evenLen &&
                !this.adapter.hasIllegalPair(lower.slice(pos + 1, pos + 3))))
          ) {
            const ch = raw[pos];
            const pen = isFinalSingle && isTrailing ? TRAILING_RAW_PENALTY : RAW_SKIP_1_PENALTY;
            insertBeam(pos + 1, {
              score: prev.score + pen,
              prevNode: prev,
              prevPos: pos,
              sliceRaw: ch,
              chosenText: ch,
              lang: 'raw',
              cands: [{ text: ch, score: pen }],
              edgeScore: pen,
              secondEdgeScore: pen - 5.0,
              zhCount: prev.zhCount,
              phraseCount: prev.phraseCount,
              skipCount: isFinalSingle && isTrailing ? prev.skipCount : prev.skipCount + 1,
            });
          }
          // 2-char illegal pair skip (e.g. mistyped "qa" in the middle of a Chinese clause)
          if (!matchedZhAtPos && pos + 2 <= evenLen && !crossesAnyPrior(pos, pos + 2)) {
            const pair = raw.slice(pos, pos + 2);
            insertBeam(pos + 2, {
              score: prev.score + RAW_SKIP_2_PENALTY,
              prevNode: prev,
              prevPos: pos,
              sliceRaw: pair,
              chosenText: pair,
              lang: 'raw',
              cands: [{ text: pair, score: RAW_SKIP_2_PENALTY }],
              edgeScore: RAW_SKIP_2_PENALTY,
              secondEdgeScore: RAW_SKIP_2_PENALTY - 5.0,
              zhCount: prev.zhCount,
              phraseCount: prev.phraseCount,
              skipCount: prev.skipCount + 1,
            });
          }
        }
      }
    }

    const endBeam = beams[evenLen];
    if (endBeam.length === 0) return null;
    const endNode = endBeam[0];
    // For fault-tolerant parses, require real Chinese majority (so English words like "prosemiror" never match)
    if (
      allowFaultTolerant &&
      endNode.skipCount > 0 &&
      (endNode.zhCount < 2 ||
        endNode.zhCount < endNode.skipCount * 2 ||
        (endNode.skipCount >= 2 && endNode.phraseCount === 0))
    ) {
      return null;
    }
    const endSecondScore = endBeam.length > 1 ? endBeam[1].score : -Infinity;

    // Backtrack optimal segmentation
    const chain: BeamNode[] = [];
    let cur: BeamNode | null = endNode;
    while (cur && cur.prevPos >= 0) {
      chain.push(cur);
      cur = cur.prevNode;
    }
    chain.reverse();
    if (chain.length === 0) return null;

    const segments: SegmentDraft[] = [];
    for (let i = 0; i < chain.length; i++) {
      const step = chain[i];
      let stepSecond = step.secondEdgeScore;
      if (chain.length === 1 && endSecondScore > -Infinity && endSecondScore > stepSecond) {
        stepSecond = endSecondScore;
      }
      const stepTopScore = chain.length === 1 ? endNode.score : step.edgeScore;
      if (step.fromScrapedHotword) {
        stepSecond = Math.max(stepSecond, stepTopScore - 0.4);
      }

      let orderedAlts: string[];
      if (step.lang === 'raw') {
        orderedAlts = [step.chosenText];
      } else {
        const baseAlts = [
          step.chosenText,
          ...step.cands.slice(0, 16).map((c) => c.text).filter((t) => t !== step.chosenText),
        ];
        // Enrich 2-char Chinese phrase segments with top compositional char1+char2 alternatives
        // (e.g. juhx "菊花" -> +"句话", ybzi "因子" -> +"音字", viiu "指出" -> +"直出")
        // so OpenJev / Layer 2 can ALWAYS score compositional readings that aren't standalone dictionary entries!
        const codeForComp =
          step.priorRef?.isOneDrop &&
          step.priorRef.canonicalRaw &&
          this.adapter.isCodeString(step.priorRef.canonicalRaw.toLowerCase()) &&
          step.priorRef.canonicalRaw.length % 2 === 0
            ? step.priorRef.canonicalRaw.toLowerCase()
            : step.sliceRaw.toLowerCase();
        if (codeForComp.length === 4) {
          for (const pair of this.getCompositional2CharCandidates(
            codeForComp,
            new Set(baseAlts),
            10,
            step.chosenText
          )) {
            baseAlts.push(pair);
          }
        }
        // When an auto-scraped webpage hotword matched (e.g. OOV "资上屏"), always supply normal
        // lexicon-derived decompositions so OpenJev Pass 2 sees >= 2 choices and never locks typos!
        if (step.fromScrapedHotword || step.cands.some((c) => c.fromScrapedHotword)) {
          for (const lexDec of this.getLexiconDecompositions(
            step.sliceRaw.toLowerCase(),
            new Set(baseAlts),
            5
          )) {
            baseAlts.push(lexDec);
          }
        }
        orderedAlts = baseAlts;
      }

      segments.push({
        raw: step.sliceRaw,
        text: step.chosenText,
        lang: step.lang,
        alternatives: orderedAlts,
        score: stepTopScore,
        secondScore: stepSecond,
        spaceBefore: i === 0 ? spaceBefore : false,
        prior: step.priorRef,
        ...(step.priorRef?.isOneDrop ? { isOneDrop: true } : {}),
        ...(step.priorRef?.canonicalRaw ? { canonicalRaw: step.priorRef.canonicalRaw } : {}),
      });
    }

    let totalScore = endNode.score;
    const upperMatches = raw.match(/[A-Z]/g);
    if (upperMatches) {
      // Users never hold Shift to type Xiaohe Chinese; explicit uppercase signals embedded English (e.g. "UI", "React")
      totalScore -= upperMatches.length * 7.5;
    }
    if (hasTrailingKey) {
      const trailingChar = raw[len - 1];
      const penalty = isTrailing ? TRAILING_RAW_PENALTY : NON_TRAILING_RAW_PENALTY;
      totalScore += penalty;
      segments.push({
        raw: trailingChar,
        text: trailingChar,
        lang: 'raw',
        alternatives: [trailingChar],
        score: penalty,
        secondScore: penalty - 5.0,
        spaceBefore: false,
      });
    }

    return {
      lang: 'zh',
      totalScore,
      segments,
      topTexts:
        chain.length === 1
          ? segments[0].alternatives.slice(0, 4)
          : [segments.map((s) => s.text).join('')],
    };
  }

  /**
   * Recover a single dropped Xiaohe key on a completed (`!isTrailing`), odd-length
   * (`len >= 5`) lowercase token when strong English/typo/morphology checks do not claim it.
   * Produces Layer 1 Chinese segments (with `uncertain: true` on the dropped syllable),
   * preserves physical `seg.raw` slices alongside `canonicalRaw`, and attaches non-slicing
   * code-diverse Top-16 window candidates for OpenJev Pass 1 & ReselectBar.
   */
  private solveOneDropChineseHypothesis(
    word: WordItem,
    priors: AiSpanPrior[] = []
  ): TokenHypothesis | null {
    if (this.isQuanpin) {
      return null;
    }
    const { raw, lower, spaceBefore, isTrailing } = word;
    const len = lower.length;
    if (
      isTrailing ||
      len < 5 ||
      len > 35 ||
      len % 2 !== 1 ||
      /[A-Z]/.test(raw) ||
      !this.adapter.hasValidSemicolonPlacement(lower, true)
    ) {
      return null;
    }

    const zhPriors = priors.filter(
      (p) => p.lang === 'zh' && p.start >= 0 && p.end <= raw.length && p.start < p.end
    );
    const hasZhPrior = zhPriors.length > 0;

    if (!hasZhPrior) {
      if (this.getLearnedEnglishCandidate(lower)) return null;
      if (this.isExactEnglishWord(lower)) return null;
      if (this.isMorphologicalEnglishWord(lower)) return null;
      if (this.isCompoundEnglishWord(lower)) return null;
      if (lower.length <= 24) {
        const spellHits = this.spellChecker.suggest(lower, 2);
        if (spellHits.some((s) => s.distance === 1 || (lower.length >= 7 && s.freq >= 5.0))) {
          return null;
        }
      }
    }

    const dropPositions = this.adapter.findValidOneDropPositions(lower);
    if (dropPositions.length === 0) {
      return null;
    }

    const L = (len + 1) >> 1;
    const priorByRange = new Map<string, AiSpanPrior>();
    for (const p of zhPriors) {
      priorByRange.set(`${p.start}:${p.end}`, p);
    }
    const crossesZhPrior = (fromPhys: number, toPhys: number): boolean => {
      for (const p of zhPriors) {
        if (fromPhys < p.end && toPhys > p.start) {
          if (fromPhys !== p.start || toPhys !== p.end) return true;
        }
      }
      return false;
    };

    interface DropDpSeg {
      sFrom: number;
      sTo: number;
      physStart: number;
      physEnd: number;
      raw: string;
      canonicalRaw: string;
      text: string;
      isOneDrop: boolean;
      expCode: string;
      isPhrase: boolean;
      isDictPhrase: boolean;
      phraseFreq: number;
      edgeScore: number;
      secondEdgeScore: number;
      cands: ScoredCandidate[];
      priorRef?: AiSpanPrior;
    }

    interface DropDpNode {
      score: number;
      lastText: string;
      seg: DropDpSeg | null;
      prev: DropDpNode | null;
      phraseCount: number;
      dropCoveredByDictPhrase: boolean;
    }

    interface DropPathResult {
      score: number;
      segs: DropDpSeg[];
      text: string;
      dropK: number;
      expCode: string;
      phraseCount: number;
      dropCoveredByDictPhrase: boolean;
    }

    const physForDrop = (sylIdx: number, dropK: number): number =>
      sylIdx <= dropK ? 2 * sylIdx : 2 * sylIdx - 1;

    const getPhraseCandsWithConstruct = (
      canonCode: string,
      dictPhrasesOnly = false
    ): ScoredCandidate[] => {
      const base = this.getZhPhraseCandidates(canonCode, !dictPhrasesOnly);
      if (dictPhrasesOnly) {
        const verifiedSet = new Set(this.getVerifiedChinesePhrases(canonCode));
        return base.filter((c) => !c.fromScrapedHotword && verifiedSet.has(c.text));
      }
      const cands = [...base];
      if (canonCode.length === 6 || canonCode.length === 8) {
        const seen = new Set(cands.map((c) => c.text));
        for (const pc of this.getProductiveChineseConstructionCandidates(canonCode)) {
          if (!seen.has(pc.text)) {
            seen.add(pc.text);
            cands.push(pc);
          }
        }
      }
      return cands;
    };

    const runWindowOrFullDP = (
      sBegin: number,
      sEnd: number,
      dropK: number,
      maxResults: number,
      leftBoundaryText: string,
      rightBoundaryText: string,
      enforcePriors: boolean
    ): DropPathResult[] => {
      const sylCount = sEnd - sBegin;
      if (sylCount <= 0) return [];
      const localDrop = dropK - sBegin;
      const expandedAtDrop = this.adapter.expandSingleKey(lower[2 * dropK]);
      if (expandedAtDrop.length === 0) return [];

      const beamWidth = 24;
      const dropBeamWidth = 160;
      const charLimitNormal = 10;
      const charLimitDropPerCode = 8;
      const phraseLimit = 6;
      const states: DropDpNode[][] = Array.from({ length: sylCount + 1 }, () => []);
      states[0].push({
        score: 0,
        lastText: leftBoundaryText,
        seg: null,
        prev: null,
        phraseCount: 0,
        dropCoveredByDictPhrase: false,
      });

      const maxEdgeSyl = Math.min(4, Math.max(2, this.maxPhraseKeyLen >> 1), sylCount);

      for (let i = 0; i < sylCount; i++) {
        const cur = states[i];
        if (cur.length === 0) continue;
        const gFrom = sBegin + i;
        const pFrom = physForDrop(gFrom, dropK);
        const joinPen = gFrom > 0 ? -0.9 : 0;

        // 0. Enforced Chinese span priors matching [pFrom, physEnd)
        let matchedExactPriorStartingHere = false;
        if (enforcePriors && hasZhPrior) {
          for (let m = 1; i + m <= sylCount; m++) {
            const pTo = physForDrop(gFrom + m, dropK);
            const pinned = priorByRange.get(`${pFrom}:${pTo}`);
            if (!pinned) continue;
            matchedExactPriorStartingHere = true;
            const spansDrop = i <= localDrop && localDrop < i + m;
            let canonCode = '';
            let expCode = '';
            if (pinned.canonicalRaw && pinned.canonicalRaw.length === m * 2) {
              canonCode = this.adapter.canonicalizeSequence(pinned.canonicalRaw.toLowerCase());
              if (spansDrop) {
                const rel = localDrop - i;
                expCode = canonCode.slice(rel * 2, rel * 2 + 2);
              }
            } else if (!spansDrop) {
              canonCode = this.adapter.canonicalizeSequence(lower.slice(pFrom, pTo));
            } else {
              const pre = this.adapter.canonicalizeSequence(lower.slice(pFrom, 2 * dropK));
              const suf = this.adapter.canonicalizeSequence(lower.slice(2 * dropK + 1, pTo));
              expCode = expandedAtDrop[0];
              canonCode = pre + expCode + suf;
            }
            const baseCands = this.getZhCandidatesForSlice(canonCode);
            const cands = baseCands.some((c) => c.text === pinned.text)
              ? baseCands
              : [{ text: pinned.text, score: 50 }, ...baseCands];
            const seg: DropDpSeg = {
              sFrom: gFrom,
              sTo: gFrom + m,
              physStart: pFrom,
              physEnd: pTo,
              raw: raw.slice(pFrom, pTo),
              canonicalRaw: canonCode,
              text: pinned.text,
              isOneDrop: spansDrop,
              expCode,
              isPhrase: m >= 2,
              isDictPhrase: true,
              phraseFreq: 50,
              edgeScore: 50,
              secondEdgeScore: 0,
              cands,
              priorRef: pinned,
            };
            for (const prev of cur) {
              const bg =
                prev.lastText
                  ? scoreChineseBigram(prev.lastText, pinned.text, true) +
                    this.userLexicon.getBigramBoost(prev.lastText, canonCode, pinned.text)
                  : 0;
              states[i + m].push({
                score: prev.score + 50 + bg,
                lastText: pinned.text,
                seg,
                prev,
                phraseCount: prev.phraseCount + (m >= 2 ? 1 : 0),
                dropCoveredByDictPhrase: prev.dropCoveredByDictPhrase || spansDrop,
              });
            }
          }
          if (matchedExactPriorStartingHere) continue;
        }

        // 1. Single syllable edge
        {
          const pTo = physForDrop(gFrom + 1, dropK);
          if (!enforcePriors || !crossesZhPrior(pFrom, pTo)) {
            if (i === localDrop) {
              if (!hasZhPrior && maxResults === 1) {
                // Never expand standalone 1-char segments at dropPos for top-1 1-drop decoding.
              } else {
                for (const expCode of expandedAtDrop) {
                  const cCands = this.getZhCharCandidates(expCode).slice(0, charLimitDropPerCode);
                  for (let ci = 0; ci < cCands.length; ci++) {
                    const cand = cCands[ci];
                    const secondCandScore =
                      cCands.length > 1
                        ? cCands[ci === 0 ? 1 : 0].score - CHAR_BASELINE + joinPen
                        : cand.score - CHAR_BASELINE + joinPen - 5.0;
                    const seg: DropDpSeg = {
                      sFrom: gFrom,
                      sTo: gFrom + 1,
                      physStart: pFrom,
                      physEnd: pTo,
                      raw: raw.slice(pFrom, pTo),
                      canonicalRaw: expCode,
                      text: cand.text,
                      isOneDrop: true,
                      expCode,
                      isPhrase: false,
                      isDictPhrase: false,
                      phraseFreq: cand.score,
                      edgeScore: cand.score - CHAR_BASELINE + joinPen,
                      secondEdgeScore: secondCandScore,
                      cands: cCands,
                    };
                    for (const prev of cur) {
                      const bg =
                        prev.lastText
                          ? scoreChineseBigram(prev.lastText, cand.text, true) +
                            this.userLexicon.getBigramBoost(prev.lastText, expCode, cand.text)
                          : 0;
                      states[i + 1].push({
                        score: prev.score + (cand.score - CHAR_BASELINE) + joinPen + bg,
                        lastText: cand.text,
                        seg,
                        prev,
                        phraseCount: prev.phraseCount,
                        dropCoveredByDictPhrase: prev.dropCoveredByDictPhrase,
                      });
                    }
                  }
                }
              }
            } else {
              const code2 = this.adapter.canonicalizePair(lower.slice(pFrom, pTo));
              const cCands = this.getZhCharCandidates(code2).slice(0, charLimitNormal);
              for (let ci = 0; ci < cCands.length; ci++) {
                const cand = cCands[ci];
                const secondCandScore =
                  cCands.length > 1
                    ? cCands[ci === 0 ? 1 : 0].score - CHAR_BASELINE + joinPen
                    : cand.score - CHAR_BASELINE + joinPen - 5.0;
                const seg: DropDpSeg = {
                  sFrom: gFrom,
                  sTo: gFrom + 1,
                  physStart: pFrom,
                  physEnd: pTo,
                  raw: raw.slice(pFrom, pTo),
                  canonicalRaw: code2,
                  text: cand.text,
                  isOneDrop: false,
                  expCode: '',
                  isPhrase: false,
                  isDictPhrase: false,
                  phraseFreq: cand.score,
                  edgeScore: cand.score - CHAR_BASELINE + joinPen,
                  secondEdgeScore: secondCandScore,
                  cands: cCands,
                };
                for (const prev of cur) {
                  const bg =
                    prev.lastText
                      ? scoreChineseBigram(prev.lastText, cand.text, true) +
                        this.userLexicon.getBigramBoost(prev.lastText, code2, cand.text)
                      : 0;
                  states[i + 1].push({
                    score: prev.score + (cand.score - CHAR_BASELINE) + joinPen + bg,
                    lastText: cand.text,
                    seg,
                    prev,
                    phraseCount: prev.phraseCount,
                    dropCoveredByDictPhrase: prev.dropCoveredByDictPhrase,
                  });
                }
              }
            }
          }
        }

        // 2. Multi-syllable phrase edges (m = 2..4)
        for (let m = 2; m <= maxEdgeSyl && i + m <= sylCount; m++) {
          const pTo = physForDrop(gFrom + m, dropK);
          if (enforcePriors && crossesZhPrior(pFrom, pTo)) continue;
          const bonus = (m - 2) * MULTI_CHAR_BONUS;
          const spansDrop = i <= localDrop && localDrop < i + m;

          if (spansDrop) {
            const pre = this.adapter.canonicalizeSequence(lower.slice(pFrom, 2 * dropK));
            const suf = this.adapter.canonicalizeSequence(lower.slice(2 * dropK + 1, pTo));
            const requireDictForDrop = !hasZhPrior && maxResults === 1;
            for (const expCode of expandedAtDrop) {
              const fullCanon = pre + expCode + suf;
              const pCands = getPhraseCandsWithConstruct(fullCanon, requireDictForDrop).slice(
                0,
                phraseLimit
              );
              const verifiedSet = requireDictForDrop
                ? null
                : new Set(this.getVerifiedChinesePhrases(fullCanon));
              for (let ci = 0; ci < pCands.length; ci++) {
                const cand = pCands[ci];
                const isDict =
                  requireDictForDrop ||
                  (!cand.fromScrapedHotword && Boolean(verifiedSet?.has(cand.text)));
                const edgeBase = cand.score - PHRASE_BASELINE + bonus;
                const secondEdgeScore =
                  pCands.length > 1
                    ? pCands[ci === 0 ? 1 : 0].score - PHRASE_BASELINE + bonus
                    : edgeBase - 1.5;
                const seg: DropDpSeg = {
                  sFrom: gFrom,
                  sTo: gFrom + m,
                  physStart: pFrom,
                  physEnd: pTo,
                  raw: raw.slice(pFrom, pTo),
                  canonicalRaw: fullCanon,
                  text: cand.text,
                  isOneDrop: true,
                  expCode,
                  isPhrase: true,
                  isDictPhrase: isDict,
                  phraseFreq: cand.score,
                  edgeScore: edgeBase,
                  secondEdgeScore,
                  cands: pCands,
                };
                for (const prev of cur) {
                  const bg =
                    prev.lastText
                      ? scoreChineseBigram(prev.lastText, cand.text, true) +
                        this.userLexicon.getBigramBoost(prev.lastText, fullCanon, cand.text)
                      : 0;
                  states[i + m].push({
                    score: prev.score + edgeBase + bg,
                    lastText: cand.text,
                    seg,
                    prev,
                    phraseCount: prev.phraseCount + 1,
                    dropCoveredByDictPhrase: prev.dropCoveredByDictPhrase || isDict,
                  });
                }
              }
            }
          } else {
            const fullCanon = this.adapter.canonicalizeSequence(lower.slice(pFrom, pTo));
            const pCands = getPhraseCandsWithConstruct(fullCanon).slice(0, phraseLimit);
            const verifiedSet = new Set(this.getVerifiedChinesePhrases(fullCanon));
            for (let ci = 0; ci < pCands.length; ci++) {
              const cand = pCands[ci];
              const isDict = !cand.fromScrapedHotword && verifiedSet.has(cand.text);
              const edgeBase = cand.score - PHRASE_BASELINE + bonus;
              const secondEdgeScore =
                pCands.length > 1
                  ? pCands[ci === 0 ? 1 : 0].score - PHRASE_BASELINE + bonus
                  : edgeBase - 1.5;
              const seg: DropDpSeg = {
                sFrom: gFrom,
                sTo: gFrom + m,
                physStart: pFrom,
                physEnd: pTo,
                raw: raw.slice(pFrom, pTo),
                canonicalRaw: fullCanon,
                text: cand.text,
                isOneDrop: false,
                expCode: '',
                isPhrase: true,
                isDictPhrase: isDict,
                phraseFreq: cand.score,
                edgeScore: edgeBase,
                secondEdgeScore,
                cands: pCands,
              };
              for (const prev of cur) {
                const bg =
                  prev.lastText
                    ? scoreChineseBigram(prev.lastText, cand.text, true) +
                      this.userLexicon.getBigramBoost(prev.lastText, fullCanon, cand.text)
                    : 0;
                states[i + m].push({
                  score: prev.score + edgeBase + bg,
                  lastText: cand.text,
                  seg,
                  prev,
                  phraseCount: prev.phraseCount + 1,
                  dropCoveredByDictPhrase: prev.dropCoveredByDictPhrase,
                });
              }
            }
          }
        }

        // Prune beam at i + 1
        const nextCap =
          i + 1 === localDrop + 1
            ? dropBeamWidth
            : maxResults > 1
              ? 80
              : beamWidth;
        if (states[i + 1].length > nextCap) {
          states[i + 1].sort((a, b) => b.score - a.score);
          const kept: DropDpNode[] = [];
          const seenLast = new Set<string>();
          for (const st of states[i + 1]) {
            if (maxResults === 1 && i + 1 < sylCount) {
              if (seenLast.has(st.lastText)) continue;
              seenLast.add(st.lastText);
            }
            kept.push(st);
            if (kept.length >= nextCap) break;
          }
          states[i + 1] = kept;
        }
      }

      let endStates = states[sylCount];
      if (!hasZhPrior && maxResults === 1) {
        endStates = endStates.filter((st) => st.dropCoveredByDictPhrase);
      }
      if (endStates.length === 0) return [];
      if (rightBoundaryText) {
        endStates = endStates.map((st) => ({
          ...st,
          score: st.score + scoreChineseBigram(st.lastText, rightBoundaryText, true),
        }));
      }
      endStates.sort((a, b) => b.score - a.score);

      const seenFull = new Set<string>();
      const out: DropPathResult[] = [];
      for (const st of endStates) {
        const segs: DropDpSeg[] = [];
        for (let p: DropDpNode | null = st; p && p.seg; p = p.prev) {
          segs.push(p.seg);
        }
        segs.reverse();
        const text = segs.map((s) => s.text).join('');
        const expSeg = segs.find((s) => s.isOneDrop);
        const dedupeKey = maxResults > 1 ? `${text}\u0000${expSeg?.expCode ?? ''}` : text;
        if (seenFull.has(dedupeKey)) continue;
        seenFull.add(dedupeKey);
        out.push({
          score: st.score,
          segs,
          text,
          dropK,
          expCode: expSeg?.expCode ?? '',
          phraseCount: st.phraseCount,
          dropCoveredByDictPhrase: st.dropCoveredByDictPhrase,
        });
        if (out.length >= maxResults) break;
      }
      return out;
    };

    const validEvenPrefix = !hasZhPrior && !this.adapter.hasIllegalPair(lower.slice(0, -1));
    let prefixLastPhraseSpan: { start: number; end: number } | null = null;
    let prefAvgPerChar = -Infinity;
    if (validEvenPrefix) {
      const prefRaw = raw.slice(0, -1);
      const prefHyp = this.solveChineseHypothesis(
        {
          ...word,
          raw: prefRaw,
          lower: prefRaw.toLowerCase(),
          isTrailing: false,
          streamEnd: word.streamStart + prefRaw.length,
        },
        []
      );
      if (prefHyp && prefHyp.segments.length > 0) {
        prefAvgPerChar = prefHyp.totalScore / ((len - 1) >> 1);
        let off = 0;
        for (let idx = 0; idx < prefHyp.segments.length; idx++) {
          const ps = prefHyp.segments[idx];
          const pEnd = off + ps.raw.length;
          if (
            idx === prefHyp.segments.length - 1 &&
            ps.lang === 'zh' &&
            ps.raw.length >= 4 &&
            this.getVerifiedChinesePhrases(ps.raw.toLowerCase()).includes(ps.text)
          ) {
            prefixLastPhraseSpan = { start: off, end: pEnd };
          }
          off = pEnd;
        }
      }
    }

    const isValidOneDropCandidate = (top1: DropPathResult, dropK: number): boolean => {
      if (hasZhPrior) return true;
      const dpAvg = top1.score / L;
      if (!top1.dropCoveredByDictPhrase || top1.phraseCount < 1 || dpAvg <= -3.2) {
        return false;
      }
      const dropSeg = top1.segs.find((s) => s.isOneDrop);
      if (!dropSeg || !dropSeg.isDictPhrase) return false;
      if (!validEvenPrefix) return true;

      const dropChars = dropSeg.sTo - dropSeg.sFrom;
      if (dropK === L - 1) {
        // When expanding the very last key after a 100%-legal Shuangpin prefix, require
        // a strong dict phrase and never slice an intact trailing prefix phrase in half.
        if (dropChars === 2 && dropSeg.phraseFreq < 9.5) return false;
        if (dropChars >= 3 && dropSeg.phraseFreq < 9.0) return false;
        if (prefixLastPhraseSpan && dropSeg.physStart > prefixLastPhraseSpan.start) {
          return false;
        }
      } else {
        if (prefixLastPhraseSpan) {
          const extendsIntactPrefixPhrase =
            dropSeg.physStart <= prefixLastPhraseSpan.start && dropSeg.physEnd === len;
          if (!extendsIntactPrefixPhrase) {
            if (dropSeg.physEnd > prefixLastPhraseSpan.start + 1) {
              return false;
            }
            const hasTailDictPhraseAtEnd = top1.segs.some(
              (s) => !s.isOneDrop && s.physEnd === len && s.isDictPhrase
            );
            const beatsPrefixWithMultiplePhrases =
              dpAvg >= prefAvgPerChar && top1.phraseCount >= 2;
            if (!hasTailDictPhraseAtEnd && !beatsPrefixWithMultiplePhrases) {
              return false;
            }
          }
        }
        // Reject mid-word shifted low-freq tail absorption (e.g. 'uibul' -> '是不爽' via 'buul':7.01)
        // unless the 1-drop genuinely rescues a corrupted trailing syllable (e.g. 'lmhesyb', 'womfbgd').
        if (
          dropSeg.physEnd === len &&
          dropChars === 2 &&
          dropSeg.phraseFreq < 9.5 &&
          prefAvgPerChar > -Infinity &&
          dpAvg < prefAvgPerChar + 0.5
        ) {
          return false;
        }
      }
      return true;
    };

    const kResults: Array<{ dropK: number; top1: DropPathResult }> = [];
    for (const k of dropPositions) {
      const res = runWindowOrFullDP(0, L, k, 1, '', '', true);
      if (res.length > 0 && isValidOneDropCandidate(res[0], k)) {
        kResults.push({ dropK: k, top1: res[0] });
      }
    }
    if (kResults.length === 0) {
      return null;
    }

    kResults.sort((a, b) => b.top1.score - a.top1.score);
    const best = kResults[0].top1;
    const dropKTop = kResults[0].dropK;
    const dpAvgPerChar = best.score / L;

    // Build non-slicing code-diverse Top-16 window around plausible drop positions
    const plausible = kResults.filter((r) => r.top1.score >= best.score - 8.5).slice(0, 4);
    const kMin = Math.min(...plausible.map((r) => r.dropK));
    const kMax = Math.max(...plausible.map((r) => r.dropK));
    const dropSegIdx = best.segs.findIndex((s) => s.isOneDrop);
    if (dropSegIdx < 0) return null;

    let segWinStart = dropSegIdx;
    let segWinEnd = dropSegIdx;
    const winLen = () => best.segs[segWinEnd].sTo - best.segs[segWinStart].sFrom;

    if (!hasZhPrior && L <= 6 && dpAvgPerChar < -2.2) {
      segWinStart = 0;
      segWinEnd = best.segs.length - 1;
    } else {
      const targetStart = Math.max(0, kMin - 1);
      const targetEnd = Math.min(L - 1, kMax + 1);
      let expanded = true;
      while (expanded) {
        expanded = false;
        if (segWinStart > 0 && best.segs[segWinStart - 1].sTo - 1 >= targetStart) {
          const newChars = best.segs[segWinEnd].sTo - best.segs[segWinStart - 1].sFrom;
          if (newChars <= 8) {
            segWinStart--;
            expanded = true;
          }
        }
        if (segWinEnd + 1 < best.segs.length && best.segs[segWinEnd + 1].sFrom <= targetEnd) {
          const newChars = best.segs[segWinEnd + 1].sTo - best.segs[segWinStart].sFrom;
          if (newChars <= 8) {
            segWinEnd++;
            expanded = true;
          }
        }
      }
      if (winLen() === 1 && best.segs.length > 1) {
        if (segWinStart > 0 && best.segs[segWinEnd].sTo - best.segs[segWinStart - 1].sFrom <= 8) {
          segWinStart--;
        } else if (
          segWinEnd + 1 < best.segs.length &&
          best.segs[segWinEnd + 1].sTo - best.segs[segWinStart].sFrom <= 8
        ) {
          segWinEnd++;
        }
      }
    }

    const winStart = best.segs[segWinStart].sFrom;
    const winEnd = best.segs[segWinEnd].sTo - 1;
    const coversWholeToken = winStart === 0 && winEnd === L - 1;
    const windowRaw = raw.slice(physForDrop(winStart, dropKTop), physForDrop(winEnd + 1, dropKTop));
    const leftBoundaryText = segWinStart > 0 ? best.segs[segWinStart - 1].text : '';
    const rightBoundaryText =
      segWinEnd + 1 < best.segs.length ? best.segs[segWinEnd + 1].text : '';

    const toWindowBreakdown = (segs: DropDpSeg[]): SpanSegmentBreakdownItem[] => {
      const out: SpanSegmentBreakdownItem[] = [];
      for (let idx = 0; idx < segs.length; idx++) {
        const s = segs[idx];
        const prev = idx > 0 ? segs[idx - 1] : undefined;
        const next = idx + 1 < segs.length ? segs[idx + 1] : undefined;
        const canon = s.canonicalRaw.toLowerCase();
        let alts: string[];
        let dictInfo: { isDictPhrase?: boolean; dictPhrases?: string[] } = {};
        if (canon.length === 2) {
          alts = this.buildPromoted1CharAlts(
            canon,
            s.text,
            {
              leftRaw: prev?.canonicalRaw,
              leftText: prev?.text,
              rightRaw: next?.canonicalRaw,
              rightText: next?.text,
            },
            [],
            16
          );
        } else {
          const seenA = new Set<string>([s.text]);
          alts = [s.text];
          for (const p of this.getZhPhraseCandidates(canon).slice(0, 10)) {
            if (!seenA.has(p.text) && alts.length < 16) {
              seenA.add(p.text);
              alts.push(p.text);
            }
          }
          if (canon.length === 4) {
            for (const pair of this.getCompositional2CharCandidates(canon, seenA, 10)) {
              if (!seenA.has(pair) && alts.length < 16) {
                seenA.add(pair);
                alts.push(pair);
              }
            }
          }
          dictInfo = this.getVerifiedDictPhraseInfo(canon, s.text);
        }
        out.push({
          raw: s.raw,
          text: s.text,
          alternatives: alts,
          ...dictInfo,
          ...(s.isOneDrop ? { isOneDrop: true, canonicalRaw: s.canonicalRaw } : {}),
        });
      }
      return out;
    };

    const top1WinSegs = best.segs.slice(segWinStart, segWinEnd + 1);
    const top1WinText = top1WinSegs.map((s) => s.text).join('');

    interface ScoredWindowPath {
      text: string;
      score: number;
      dropK: number;
      expCode: string;
      segs: DropDpSeg[];
    }
    const allWinCands: ScoredWindowPath[] = [
      {
        text: top1WinText,
        score: best.score + 1e-6,
        dropK: dropKTop,
        expCode: best.segs[dropSegIdx].expCode,
        segs: top1WinSegs,
      },
    ];

    for (const { dropK, top1 } of plausible) {
      if (dropK < winStart || dropK > winEnd) continue;
      const paths = runWindowOrFullDP(
        winStart,
        winEnd + 1,
        dropK,
        24,
        leftBoundaryText,
        rightBoundaryText,
        false
      );
      const anchorOffset = paths.length > 0 ? top1.score - paths[0].score : 0;
      for (const p of paths) {
        allWinCands.push({
          text: p.text,
          score: p.score + anchorOffset,
          dropK,
          expCode: p.expCode,
          segs: p.segs,
        });
      }
    }

    allWinCands.sort((a, b) => b.score - a.score);

    const includeRawAscii = !hasZhPrior && coversWholeToken && dpAvgPerChar < -2.2;
    const zhCap = includeRawAscii ? 15 : 16;

    const selectedWinCands: ScoredWindowPath[] = [];
    const divSeen = new Set<string>();
    const codeCount = new Map<string, number>();

    const pushWinCand = (c: ScoredWindowPath): void => {
      divSeen.add(c.text);
      const key = `${c.dropK}:${c.expCode}`;
      codeCount.set(key, (codeCount.get(key) ?? 0) + 1);
      selectedWinCands.push(c);
    };

    // Always seed #0 with current Layer-1 window text
    pushWinCand(allWinCands[0]);

    // Pass A: preserve 1 top candidate per unique (dropK, expCode) up to 10
    for (const c of allWinCands) {
      if (selectedWinCands.length >= Math.min(10, zhCap)) break;
      if (divSeen.has(c.text)) continue;
      const key = `${c.dropK}:${c.expCode}`;
      if ((codeCount.get(key) ?? 0) >= 1) continue;
      pushWinCand(c);
    }
    // Pass B: up to 3 per (dropK, expCode) up to zhCap
    for (const c of allWinCands) {
      if (selectedWinCands.length >= zhCap) break;
      if (divSeen.has(c.text)) continue;
      const key = `${c.dropK}:${c.expCode}`;
      if ((codeCount.get(key) ?? 0) >= 3) continue;
      pushWinCand(c);
    }
    // Pass C: backfill unconditionally to zhCap
    for (const c of allWinCands) {
      if (selectedWinCands.length >= zhCap) break;
      if (divSeen.has(c.text)) continue;
      pushWinCand(c);
    }

    const windowCandidates: OneDropWindowCandidate[] = selectedWinCands.map((c) => ({
      text: c.text,
      segments: toWindowBreakdown(c.segs),
    }));
    if (includeRawAscii && !divSeen.has(raw)) {
      windowCandidates.push({
        text: raw,
        segments: [{ raw, text: raw, alternatives: [raw] }],
      });
    }

    const oneDropWindow: OneDropWindowInfo = {
      segsBefore: dropSegIdx - segWinStart,
      segsAfter: segWinEnd - dropSegIdx,
      windowRaw,
      coversWholeToken,
      wholeTokenRaw: raw,
      dpAvgPerChar: Math.round(dpAvgPerChar * 1000) / 1000,
      candidates: windowCandidates,
    };

    // Build TokenHypothesis SegmentDrafts reusing canonical alternatives
    const segments: SegmentDraft[] = best.segs.map((step, idx) => {
      const canon = step.canonicalRaw.toLowerCase();
      let alts: string[];
      if (step.isOneDrop) {
        const dropAlts = [step.text];
        const seenDA = new Set<string>([step.text]);
        const addDA = (t: string) => {
          if (t && !seenDA.has(t) && dropAlts.length < 16) {
            seenDA.add(t);
            dropAlts.push(t);
          }
        };
        if (best.segs.length === 1) {
          for (const wc of windowCandidates) {
            addDA(wc.text);
          }
        } else {
          for (const wc of windowCandidates) {
            const matchSeg = wc.segments.find((ws) => ws.isOneDrop && ws.raw === step.raw);
            if (matchSeg) addDA(matchSeg.text);
          }
        }
        for (const c of step.cands.slice(0, 12)) {
          addDA(c.text);
        }
        alts = dropAlts;
      } else {
        const baseAlts = [
          step.text,
          ...step.cands.slice(0, 16).map((c) => c.text).filter((t) => t !== step.text),
        ];
        if (canon.length === 4) {
          for (const pair of this.getCompositional2CharCandidates(canon, new Set(baseAlts), 10)) {
            baseAlts.push(pair);
          }
        }
        alts = baseAlts;
      }

      return {
        raw: step.raw,
        text: step.text,
        lang: 'zh',
        alternatives: alts,
        score: step.edgeScore,
        secondScore: step.secondEdgeScore,
        spaceBefore: idx === 0 ? spaceBefore : false,
        prior: step.priorRef,
        ...(step.isOneDrop
          ? {
              isOneDrop: true,
              canonicalRaw: step.canonicalRaw,
              oneDropWindow,
            }
          : {}),
      };
    });

    // Scaled totalScore in [-3.0, -0.8] so standalone 1-drop beats raw-odd EN (-3.7) while
    // Space-preceded EN (-1.3 vs -3.3..-5.5) and mixed de+EN tokens cleanly beat 1-drop offline.
    const totalScore = Math.min(-0.8, Math.max(-3.0, -2.0 + (dpAvgPerChar + 2.5) * 1.4));

    return {
      lang: 'zh',
      totalScore,
      segments,
      topTexts:
        best.segs.length === 1
          ? segments[0].alternatives.slice(0, 4)
          : [segments.map((s) => s.text).join('')],
    };
  }

  isExactEnglishWord(word: string): boolean {
    if (!word) return false;
    const lower = word.toLowerCase();
    if (this.spellChecker.lookupExact(lower)) return true;
    const learned = this.getLearnedEnglishCandidate(lower);
    if (!learned) return false;
    return lower.length >= 3 || this.adapter.hasIllegalPair(lower);
  }

  private isGluedCombinedExactWord(combinedLower: string): { freq: number } | null {
    if (!combinedLower || !/^[a-z]+$/.test(combinedLower)) return null;
    const exact = this.spellChecker.lookupExact(combinedLower);
    if (exact && (!exact.isHotword || exact.isCustomHotword || exact.baseFreq > 0 || combinedLower.length >= 3)) {
      const freq = exact.baseFreq > 0 ? exact.baseFreq : exact.freq;
      return { freq };
    }
    const learned = this.getLearnedEnglishCandidate(combinedLower);
    if (learned && (combinedLower.length >= 3 || this.adapter.hasIllegalPair(combinedLower))) {
      return { freq: Math.min(10.5, 6.0 + Math.log1p(learned.count) * 1.4) };
    }
    return null;
  }

  private resolveGluedAsciiBoundary(
    gluedRaw: string,
    hasOppositeGlue: boolean,
    activeRaw: string
  ): { isStandalone: boolean; freq: number } {
    if (!gluedRaw) {
      return { isStandalone: false, freq: 0 };
    }
    const activeAllLower = activeRaw === activeRaw.toLowerCase();
    const isStandaloneAllCaps =
      !hasOppositeGlue &&
      activeAllLower &&
      ((gluedRaw.length >= 2 && /^[A-Z]+$/.test(gluedRaw)) || gluedRaw === 'I' || gluedRaw === 'A');
    const gluedLower = gluedRaw.toLowerCase();
    const exact = this.spellChecker.lookupExact(gluedLower);
    if (exact && (!exact.isHotword || exact.isCustomHotword || exact.baseFreq >= 3.0)) {
      const freq = exact.baseFreq > 0 ? exact.baseFreq : exact.freq;
      return {
        isStandalone: true,
        freq: isStandaloneAllCaps ? Math.max(freq, 11.0) : freq,
      };
    }
    const learned = this.getLearnedEnglishCandidate(gluedLower);
    if (learned && gluedLower.length >= 3) {
      return {
        isStandalone: true,
        freq: Math.max(8.5, 6.5 + Math.log1p(learned.count) * 1.2),
      };
    }
    if (isStandaloneAllCaps) {
      return { isStandalone: true, freq: 11.0 };
    }
    return { isStandalone: false, freq: 0 };
  }

  /**
   * Bypass the 1-letter `ghostKey` deferral when typing directly against a glued ASCII word fragment
   * (e.g. `fa|se + l`, `ex|mple + a`, `debu| + g`, `fal| + s`, `bi| + n`), while keeping `ghostKey`
   * active after standalone words (`in| + d`, `jev| + d`, `false| + d`, `CPU| + l`).
   */
  shouldBypassGhostKeyForGluedAscii(
    ch: string,
    leftContext = '',
    trailingContext = ''
  ): boolean {
    if (ch.length !== 1 || !/[A-Za-z]/.test(ch)) return false;
    const leftRaw = leftContext.match(/([A-Za-z]+)$/)?.[1] ?? '';
    const rightRaw = trailingContext.match(/^([A-Za-z]+)/)?.[1] ?? '';
    if (!leftRaw && !rightRaw) return false;
    if (rightRaw.length > 0) {
      const rightBoundary = this.resolveGluedAsciiBoundary(rightRaw, leftRaw.length > 0, ch);
      if (!leftRaw) {
        if (!rightBoundary.isStandalone) return true;
        return Boolean(
          this.isGluedCombinedExactWord(`${ch.toLowerCase()}${rightRaw.toLowerCase()}`)
        );
      }
      const leftBoundary = this.resolveGluedAsciiBoundary(leftRaw, true, ch);
      if (leftBoundary.isStandalone && rightBoundary.isStandalone) {
        return Boolean(
          this.isGluedCombinedExactWord(
            `${leftRaw.toLowerCase()}${ch.toLowerCase()}${rightRaw.toLowerCase()}`
          )
        );
      }
      return true;
    }
    const leftBoundary = this.resolveGluedAsciiBoundary(leftRaw, false, ch);
    if (leftBoundary.isStandalone) return false;
    const combinedLower = `${leftRaw.toLowerCase()}${ch.toLowerCase()}`;
    return Boolean(
      this.isGluedCombinedExactWord(combinedLower) ||
        this.isValidEnglishPrefix(combinedLower) ||
        this.isMorphologicalEnglishPrefix(combinedLower)
    );
  }

  private resolveEnglishCandidatePresentation(
    raw: string,
    lower: string,
    exact: SpellCandidate | null,
    learnedEn: { text: string; count: number } | null,
    score: number,
    isTrailing: boolean,
    suppressScrapedRecase = false
  ): { displayText: string; extraAlts: string[]; secondScore: number; needsCasingGate: boolean } {
    // Whenever the user explicitly typed ANY uppercase letter, ALWAYS preserve their exact casing!
    if (raw !== lower) {
      const altForm = exact && exact.word !== raw ? exact.word : learnedEn && learnedEn.text !== raw ? learnedEn.text : '';
      return {
        displayText: raw,
        extraAlts: altForm ? [altForm] : [],
        secondScore: score - 6.0,
        needsCasingGate: false,
      };
    }

    if (learnedEn) {
      return { displayText: learnedEn.text, extraAlts: [], secondScore: score - 6.0, needsCasingGate: false };
    }

    if (!exact) {
      return { displayText: raw, extraAlts: [], secondScore: score - 6.0, needsCasingGate: false };
    }

    // Never apply scraped hotword CamelCase re-casing when user typed all-lowercase glued
    // directly to ASCII code punctuation (`openjev-server`, `openjev.ts`, `foo_bar`).
    if (suppressScrapedRecase && raw === lower && exact.isHotword && !exact.isCustomHotword) {
      const literalDisplay =
        exact.baseWord && exact.baseWord === lower ? raw : exact.baseWord && /^[a-z]+$/.test(exact.baseWord) ? exact.baseWord : raw;
      return {
        displayText: literalDisplay,
        extraAlts: [],
        secondScore: score - 6.0,
        needsCasingGate: false,
      };
    }

    const baseWord = exact.baseWord;
    const isStandardLowerBase = baseWord === lower;
    const isTitleCaseBase =
      baseWord !== undefined && /^[A-Z][a-z]+$/.test(baseWord);

    if (
      isTrailing &&
      exact.word === 'IDE' &&
      this.spellChecker.isValidPrefix('idea')
    ) {
      // Avoid mid-word ALL-CAPS flicker while typing "idea" / "ideal"
      return { displayText: raw, extraAlts: [], secondScore: score - 6.0, needsCasingGate: false };
    }

    if (
      exact.isHotword &&
      !exact.isCustomHotword &&
      exact.word !== lower &&
      baseWord !== undefined
    ) {
      const isAllCapsHotword =
        exact.word === exact.word.toUpperCase() && /[A-Z]/.test(exact.word);
      const hasInternalUpper = /^[a-z].*[A-Z]|^[A-Z].*[a-z].*[A-Z]/.test(exact.word);
      const baseFreq = exact.baseFreq ?? 0;

      // Case A: Non-internal-CamelCase scraped hotwords (ALL-CAPS or plain TitleCase headings)
      // colliding with standard lowercase English words (baseFreq >= 4.0) stay lowercase in Layer 1.
      if (isStandardLowerBase && !hasInternalUpper && baseFreq >= 4.0) {
        return {
          displayText: raw,
          extraAlts: [exact.word],
          secondScore: score - 0.5,
          needsCasingGate: true,
        };
      }

      // Curated TitleCase/mixed-case base words (Gemini, Ollama, Slack, Nano, React, Chrome, TypeScript)
      // must never degrade to lowercase when scraped as ALL-CAPS (GEMINI, OLLAMA, REACT).
      const isMixedCaseBase =
        baseWord !== lower && baseWord !== baseWord.toUpperCase();
      if ((isTitleCaseBase || isMixedCaseBase) && isAllCapsHotword) {
        return {
          displayText: baseWord,
          extraAlts: [raw, exact.word].filter((w) => w !== baseWord),
          secondScore: score - 0.5,
          needsCasingGate: true,
        };
      }

      if (isStandardLowerBase || isTitleCaseBase || isMixedCaseBase) {
        // Case B: True internal CamelCase on lowercase base (OpenJev) or TitleCase brand hotword
        // (react -> React, chrome -> Chrome) keeps exact.word in Layer 1 with raw fallback for OpenJev.
        return {
          displayText: exact.word,
          extraAlts: [raw],
          secondScore: score - 0.5,
          needsCasingGate: true,
        };
      }
    }

    return { displayText: exact.word, extraAlts: [], secondScore: score - 6.0, needsCasingGate: false };
  }

  private resolveTypoPresentation(
    raw: string,
    lower: string,
    best: SpellCandidate,
    score: number,
    isTrailing: boolean,
    fallbackSecondScore: number,
    otherAlts: string[]
  ): { text: string; alternatives: string[]; secondScore: number } {
    let text = best.word;
    let extraAlts: string[] = [];
    let needsCasingGate = false;
    let mappedOtherAlts = otherAlts;

    if (raw === lower) {
      const resolved = this.resolveEnglishCandidatePresentation(
        best.lower,
        best.lower,
        best,
        null,
        score,
        isTrailing
      );
      text = resolved.displayText;
      extraAlts = resolved.extraAlts;
      needsCasingGate = resolved.needsCasingGate;
    } else {
      text = preserveUserCasing(raw, best.word);
      mappedOtherAlts = otherAlts.map((a) => preserveUserCasing(raw, a));
    }

    return {
      text,
      alternatives: dedupeStrings([text, ...extraAlts, ...mappedOtherAlts]),
      secondScore: needsCasingGate ? score - 0.5 : fallbackSecondScore,
    };
  }

  private buildEnglishHypothesis(
    word: WordItem,
    preferEnglish = false,
    preferEnglishAfterSpace = false,
    preferDotSuffix = false
  ): (TokenHypothesis & { strongEn?: boolean }) | null {
    const {
      raw,
      lower,
      spaceBefore,
      spaceAfter,
      isTrailing,
      suppressScrapedRecase,
      leftGluedWord,
      rightGluedWord,
    } = word;
    if (raw.includes(';')) return null;

    const startsUpper = raw.length > 0 && raw[0] >= 'A' && raw[0] <= 'Z';
    const hasExplicitUpper = /[A-Z]/.test(raw);
    const capBonus = hasExplicitUpper ? 6.5 : 0;

    // Immediately glued-ASCII evaluation (zero whitespace between typed ASCII letters and adjacent
    // leftContext/trailingContext ASCII letters): preserves Layer 1 fairness when editing mid-word
    // (e.g. "fal| + se -> false", "fa|l|se -> false", "debu| + g -> debug", "co| + de -> code",
    // "us| + er -> user"), while keeping standalone words ("jev| + de", "in| + de", "false| + de",
    // "AI| + de", "CPU| + limf") in Chinese.
    const leftGluedRaw = leftGluedWord ?? '';
    const rightGluedRaw = rightGluedWord ?? '';
    const isGluedAlphaWord = (leftGluedRaw.length > 0 || rightGluedRaw.length > 0) && /^[A-Za-z]+$/.test(raw);
    if (isGluedAlphaWord) {
      const leftBoundary = this.resolveGluedAsciiBoundary(leftGluedRaw, rightGluedRaw.length > 0, raw);
      const rightBoundary = this.resolveGluedAsciiBoundary(rightGluedRaw, leftGluedRaw.length > 0, raw);
      const hasStandaloneAllCapsLeft =
        rightGluedRaw.length === 0 &&
        raw === lower &&
        ((leftGluedRaw.length >= 2 && /^[A-Z]+$/.test(leftGluedRaw)) ||
          leftGluedRaw === 'I' ||
          leftGluedRaw === 'A');
      if (!hasStandaloneAllCapsLeft) {
        const combinedLower = `${leftGluedRaw.toLowerCase()}${lower}${rightGluedRaw.toLowerCase()}`;
        const combinedEntry = this.isGluedCombinedExactWord(combinedLower);
        if (combinedEntry) {
          const hasStandaloneNeighbor = leftBoundary.isStandalone || rightBoundary.isStandalone;
          if (!hasStandaloneNeighbor) {
            const score = Math.max(2.5, combinedEntry.freq - EN_BASELINE + 10.5) + capBonus;
            return {
              lang: 'en',
              totalScore: score,
              strongEn: true,
              keepCjkCrossAlts: true,
              isGluedAsciiCandidate: true,
              segments: [
                {
                  raw,
                  text: raw,
                  lang: 'en',
                  alternatives: [raw],
                  score,
                  secondScore: score - 6.0,
                  spaceBefore,
                },
              ],
              topTexts: [raw],
            };
          }
          const boundaryFreq = Math.max(leftBoundary.freq, rightBoundary.freq);
          const score =
            combinedEntry.freq -
            EN_BASELINE +
            10.2 -
            Math.max(0, boundaryFreq - combinedEntry.freq) * 0.22 +
            capBonus;
          return {
            lang: 'en',
            totalScore: score,
            strongEn: score >= 0,
            keepCjkCrossAlts: true,
            forceUncertainOnGlue: true,
            isGluedAsciiCandidate: true,
            segments: [
              {
                raw,
                text: raw,
                lang: 'en',
                alternatives: [raw],
                score,
                secondScore: score - 0.5,
                spaceBefore,
              },
            ],
            topTexts: [raw],
          };
        }

        if (
          isTrailing &&
          !leftBoundary.isStandalone &&
          (this.isValidEnglishPrefix(combinedLower) ||
            this.isMorphologicalEnglishPrefix(combinedLower))
        ) {
          const score = 0.5 + capBonus;
          return {
            lang: 'en',
            totalScore: score,
            isLivePrefix: true,
            keepCjkCrossAlts: true,
            isGluedAsciiCandidate: true,
            segments: [
              {
                raw,
                text: raw,
                lang: 'en',
                alternatives: [raw],
                score,
                secondScore: score - 1.5,
                spaceBefore,
              },
            ],
            topTexts: [raw],
          };
        }
      }
    }

    const CONTRACTION_SUFFIXES = new Set(['re', 'll', 've', 'm', 's', 't', 'd']);
    if (preferEnglish && CONTRACTION_SUFFIXES.has(lower)) {
      const score = -1.5;
      return {
        lang: 'en',
        totalScore: score,
        strongEn: true,
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: [raw],
            score,
            secondScore: score - 5.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      };
    }

    // Support common 1-letter English words ("i" / "I" / "a" / "A") and ANY explicit uppercase letter ("X", "W", "B")
    if (lower.length === 1) {
      if (startsUpper || lower === 'i' || lower === 'a' || preferEnglish || preferEnglishAfterSpace) {
        const score = startsUpper ? (spaceAfter || spaceBefore ? 4.5 : 3.5) : spaceAfter || spaceBefore ? 0.8 : -2.2;
        return {
          lang: 'en',
          totalScore: score,
          strongEn: true,
          segments: [
            {
              raw,
              text: raw,
              lang: 'en',
              alternatives: !startsUpper && lower === 'i' ? [raw, 'I'] : [raw],
              score,
              secondScore: score - 5.0,
              spaceBefore,
            },
          ],
          topTexts: [raw],
        };
      }
      return null;
    }

    const illegalXiaohe = this.isQuanpin
      ? isTrailing
        ? !this.quanpin.canSegmentWithTrailingPrefix(lower, this.getFuzzyQuanpinMap())
        : !this.quanpin.canSegmentFull(lower, this.getFuzzyQuanpinMap())
      : this.hasIllegalPairWithFuzzy(lower);
    const shieldBonus =
      !this.isQuanpin &&
      this.pinyinScheme !== 'xiaohe' &&
      !illegalXiaohe &&
      lower.length === 2 &&
      raw === lower &&
      HIGH_FREQ_EN_2_LETTER_SHIELD.has(lower)
        ? ILLEGAL_XIAOHE_EN_BONUS
        : 0;
    const illegalBonus = illegalXiaohe ? ILLEGAL_XIAOHE_EN_BONUS : shieldBonus;
    // Users never hold Shift to type Chinese; explicit uppercase strongly signals English (e.g. "Next", "PR", "Edge")

    // 1. Exact lexicon, hotword, or user-learned English/ASCII match
    const exact = this.spellChecker.lookupExact(lower);
    const learnedEn = this.getLearnedEnglishCandidate(lower);
    if (exact || learnedEn) {
      const isHomo = isBilingualHomographRaw(raw, this.pinyinScheme);
      const homo = isHomo ? getBilingualHomographForScheme(raw, this.pinyinScheme) : undefined;
      // Odd-length exact English words (e.g. "bug", "src", "dir", "fix") cannot be complete Shuangpin;
      // disabled in Quanpin where syllables are 1..6 chars (e.g. "can", "you", "she", "men", "zhong").
      const oddExactBonus = !this.isQuanpin && lower.length >= 3 && lower.length % 2 === 1 ? 5.5 : 0;
      // A real English word with no matching Chinese dictionary phrase beats unrelated glued single chars
      // (Shuangpin: len >= 4; Quanpin: len >= 3 high-freq EN words like "make", "time", "here", "are", "one", "see", "china").
      const noZhPhraseBonus = this.isQuanpin
        ? lower.length >= 3 &&
          !isHomo &&
          !this.quanpin.isValidSyllable(lower) &&
          !this.hasExactQuanpinPhrase(lower) &&
          Boolean(exact && (exact.baseFreq >= 7.0 || exact.isHotword))
          ? lower.length >= 5
            ? 5.8
            : lower.length === 4
              ? 4.6
              : 3.8
          : 0
        : lower.length >= 4 && !isHomo && this.getZhPhraseCandidates(lower).length === 0
          ? 3.0
          : 0;
      const learnedBoost = learnedEn
        ? this.userLexicon.getUnigramBoost(lower, learnedEn.text)
        : 0;
      const isShortLegalXiaohe = lower.length <= 2 && !illegalXiaohe;
      const hasExplicitEnContext = preferEnglish || preferEnglishAfterSpace || hasExplicitUpper;
      const suppressScraped2Letter = this.isSuppressedScraped2Letter(
        raw,
        lower,
        exact,
        hasExplicitEnContext
      );
      const zhTopFreq = suppressScraped2Letter
        ? this.getLexiconChars(lower)?.[0]?.[1] ?? 0
        : 0;
      const baseExactFreq = suppressScraped2Letter && exact
        ? Math.min(exact.baseFreq > 0 ? exact.baseFreq : zhTopFreq - 2.0, zhTopFreq - 1.5)
        : exact?.freq ?? 0;
      const canApplyStrongLearned =
        Boolean(learnedEn) && (!isShortLegalXiaohe || hasExplicitEnContext);
      const effectiveFreq = canApplyStrongLearned
        ? Math.max(exact ? baseExactFreq : 15.5, 15.5) + learnedBoost
        : exact
          ? baseExactFreq + learnedBoost
          : 7.5 + learnedBoost;
      // Explicit trailing Space immediately after a genuine English word strongly hints English
      // (in VoidInput, Chinese flows continuously without Space), while leaving zh-sandwiched
      // words (e.g. "wo he ni", "womf core dhui") and "v0.3.9 和 127.0.0.1" intact.
      const isGenuineEnForSpace =
        !suppressScraped2Letter &&
        (lower.length >= 3 || CORE_EN_2_LETTER.has(lower) || Boolean(exact?.isHotword && lower.length >= 2));
      const spaceHintBonus =
        spaceAfter && isGenuineEnForSpace && lower !== 'he'
          ? lower.length >= 3
            ? TRAILING_SPACE_EN_WORD_BONUS
            : TRAILING_SPACE_EN_SHORT_BONUS
          : 0;
      const rawScore =
        effectiveFreq - EN_BASELINE + illegalBonus + oddExactBonus + noZhPhraseBonus + capBonus + spaceHintBonus;
      const baseResolvedScore = preferDotSuffix && ASCII_DOT_SUFFIXES.has(lower)
        ? 8.0 + capBonus
        : preferEnglishAfterSpace
          ? Math.max(
              rawScore,
              isGenuineEnForSpace ? (lower.length >= 3 ? 5.8 : 3.8) : 2.4
            )
          : preferEnglish
            ? Math.max(rawScore, 1.5)
            : rawScore;
      const score = startsUpper ? Math.max(baseResolvedScore, 4.5) : baseResolvedScore;

      const { displayText, extraAlts, secondScore } = this.resolveEnglishCandidatePresentation(
        raw,
        lower,
        exact,
        learnedEn,
        score,
        isTrailing,
        Boolean(suppressScrapedRecase)
      );

      const alts = [displayText];
      for (const ea of extraAlts) {
        if (ea && !alts.includes(ea)) {
          alts.push(ea);
        }
      }
      if (!hasExplicitUpper && !suppressScrapedRecase && exact && exact.word !== displayText && !alts.includes(exact.word)) {
        alts.push(exact.word);
      }
      if (!hasExplicitUpper && homo && homo.en !== displayText && !alts.includes(homo.en)) {
        alts.push(homo.en);
      }

      return {
        lang: 'en',
        totalScore: score,
        strongEn: Boolean(exact || canApplyStrongLearned || hasExplicitUpper),
        segments: [
          {
            raw,
            text: displayText,
            lang: 'en',
            alternatives: alts,
            score,
            secondScore,
            spaceBefore,
          },
        ],
        topTexts: alts.slice(0, 3),
      };
    }

    // 1a. Explicit internal camelCase / PascalCase code identifiers (e.g. className, onClick, userName, getElementById)
    //     whose camelCase subwords are all known English words are ALWAYS intentional verbatim identifiers —
    //     while unspaced mixed Chinese+English streams (e.g. "woysReactxpqmdr" -> "我用 React 写前端") delegate to mixed DP.
    if (/[a-z][A-Z]/.test(raw)) {
      const parts = raw.split(/(?=[A-Z])/).filter(Boolean);
      const isTrueCamelCase =
        parts.length >= 2 &&
        parts.every((p) => this.spellChecker.lookupExact(p.toLowerCase()) !== null);
      if (isTrueCamelCase) {
        const score = Math.max(4.5, 2.0 + illegalBonus);
        return {
          lang: 'en',
          totalScore: score,
          strongEn: true,
          segments: [
            {
              raw,
              text: raw,
              lang: 'en',
              alternatives: [raw],
              score,
              secondScore: score - 6.0,
              spaceBefore,
            },
          ],
          topTexts: [raw],
        };
      }
    }

    // 1b. Curated ultra-common 3-4 letter keyboard transpositions (only when word is completed or in English glue)
    const COMMON_SHORT_TYPOS: Record<string, string> = {
      teh: 'the',
      hte: 'the',
      adn: 'and',
      nad: 'and',
      wiht: 'with',
      taht: 'that',
      waht: 'what',
      jsut: 'just',
      yuo: 'you',
      fro: 'for',
    };
    const shortFix = COMMON_SHORT_TYPOS[lower];
    if (shortFix && (!isTrailing || preferEnglish || preferEnglishAfterSpace)) {
      const fixedText = preserveUserCasing(raw, shortFix);
      const score = startsUpper ? Math.max(4.5, -3.8 + illegalBonus + capBonus) : -3.8 + illegalBonus;
      return {
        lang: 'en',
        totalScore: score,
        strongEn: true,
        segments: [
          {
            raw,
            text: fixedText,
            lang: 'en',
            alternatives: dedupeStrings([fixedText, raw]),
            score,
            secondScore: score - 4.0,
            spaceBefore,
          },
        ],
        topTexts: dedupeStrings([fixedText, raw]),
      };
    }

    // 1c. Conservative derivational English prefix+stem morphology (e.g. "misallocation", "reprovision", "revalue")
    if (this.isMorphologicalEnglishWord(lower)) {
      const baseScore = -1.5 + illegalBonus + capBonus;
      const score = startsUpper ? Math.max(4.5, baseScore) : baseScore;
      const isStrongMorph = startsUpper || illegalXiaohe || (!isTrailing && lower.length % 2 === 1);
      const secondScore = isStrongMorph ? score - 6.0 : score - 0.5;
      const alts = dedupeStrings([
        raw,
        ...this.spellChecker
          .suggest(lower, 1)
          .slice(0, 4)
          .map((s) => preserveUserCasing(raw, s.word)),
      ]);
      return {
        lang: 'en',
        totalScore: score,
        strongEn: isStrongMorph,
        isMorphologicalEn: true,
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: alts,
            score,
            secondScore,
            spaceBefore,
          },
        ],
        topTexts: alts.slice(0, 3),
      };
    }

    // 2. Live trailing English prefix while user is mid-word (e.g. "th", "typescri", "gith", "goo", "de" after Chinese+Space)
    //    Explicit Shift-typed ALL-CAPS acronyms (e.g. "DP", "UI", "GC") are complete acronyms, NOT lowercase prefixes (e.g. "dpkg").
    const isExplicitAllCapsAcronym =
      raw.length >= 2 && raw.length <= 5 && raw === raw.toUpperCase() && /^[A-Z]+$/.test(raw);
    const isPrefix =
      !isExplicitAllCapsAcronym &&
      (this.isValidEnglishPrefix(lower) || this.isMorphologicalEnglishPrefix(lower));
    const isKnownDotSuffix = preferDotSuffix && ASCII_DOT_SUFFIXES.has(lower);
    if (isTrailing && (isPrefix || isKnownDotSuffix)) {
      // When the user explicitly pressed Space right after Chinese (English-switch signal),
      // keep live English prefixes like "de" (on the way to "dev"/"default") in English instead of flickering to "的".
      const baseScore = isKnownDotSuffix
        ? 8.0 + capBonus
        : preferEnglishAfterSpace
          ? 1.2 + (illegalXiaohe ? 1.5 : 0) + capBonus
          : !illegalXiaohe && lower.length === 2 && !hasExplicitUpper
            ? -8.6
            : LIVE_PREFIX_SCORE + (illegalXiaohe ? 2.0 : 0.8) + capBonus;
      const score = startsUpper ? Math.max(4.5, baseScore) : baseScore;
      return {
        lang: 'en',
        totalScore: score,
        ...(isKnownDotSuffix || startsUpper ? { strongEn: true } : { isLivePrefix: true }),
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: [raw],
            score,
            secondScore: score - 3.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      };
    }

    // 3. Typo correction:
    // - Desktop (!activeTouchMode): calm, programmer-safe typo correction (unchanged).
    // - Touchscreen (activeTouchMode): aggressive QWERTY-aware correction covering 3-4 letter
    //   thumb slips ("tge"->"the", "thst"->"that", "wirh"->"with", "frok"->"from"), 5-letter
    //   neighbor/edit-1 slips ("helli"->"hello", "wirld"->"world", "reavt"->"React", "abour"->"about"),
    //   and >=6-letter edit-2 slips ("definatly"->"definitely", "probaly"->"probably", "becasue"->"because"),
    //   while still protecting valid live prefixes, ALL-CAPS acronyms, mixed-case identifiers, and exact Chinese phrases.
    const isTouchMode = this.activeTouchMode && this.activeNeighborKeyCorrection;
    const isShortAllCapsAcronym =
      raw.length <= 5 && raw === raw.toUpperCase() && /[A-Z]/.test(raw);
    const hasInternalCamelUpper = /[a-z][A-Z]/.test(raw);
    const minTypoLen = isTouchMode ? 3 : 5;
    if (lower.length >= minTypoLen && !isShortAllCapsAcronym && !hasInternalCamelUpper) {
      const maxDist = lower.length <= 4 ? 1 : 2;
      const suggestions = this.spellChecker.suggest(lower, maxDist, { touchMode: isTouchMode });
      if (suggestions.length > 0) {
        const best = suggestions[0];
        const isTransposition = isSingleTransposition(lower, best.word.toLowerCase());
        const hasTripleRepeat = /(.)\1\1/.test(lower);
        const isKeyBounce =
          best.distance === 1 &&
          best.word.length === lower.length - 1 &&
          /(.)\1/.test(lower);
        const isQwertySub =
          best.distance === 1 && isQwertyNeighborSubstitution(lower, best.lower);
        const isHighFreqMissingChar5 =
          lower.length === 5 &&
          best.distance === 1 &&
          best.word.length === 6 &&
          best.freq >= 8.5;

        let isAutoCorrectEligible = false;
        if (isTouchMode) {
          const isValidZhPhrase =
            !preferEnglish &&
            !preferEnglishAfterSpace &&
            !startsUpper &&
            (this.isQuanpin
              ? this.quanpin.isValidSyllable(lower) || this.hasExactQuanpinPhrase(lower)
              : lower.length % 2 === 0 && this.hasExactChinesePhrase(lower));
          const isLiveValidEnPrefix =
            isTrailing && !hasTripleRepeat && this.spellChecker.isValidPrefix(lower);
          if (!isValidZhPhrase && !isLiveValidEnPrefix) {
            if (lower.length === 3) {
              isAutoCorrectEligible =
                best.distance === 1 &&
                best.lower.length >= 3 &&
                (((isQwertySub || isTransposition) && best.freq >= 10.5) ||
                  (!isTrailing && best.lower.length === 4 && best.freq >= 11.8));
            } else if (lower.length === 4) {
              isAutoCorrectEligible =
                best.distance === 1 &&
                (((isQwertySub || isTransposition || isKeyBounce) && best.freq >= 7.5) ||
                  (!isTrailing && best.freq >= 9.2) ||
                  (best.isHotword && best.freq >= 12.0));
            } else if (lower.length === 5) {
              isAutoCorrectEligible =
                best.distance === 1 &&
                (((isQwertySub || isTransposition || hasTripleRepeat || isKeyBounce) &&
                  best.freq >= 5.5) ||
                  best.freq >= 7.0 ||
                  best.isHotword);
            } else {
              // >= 6 chars: aggressive edit-1 and high-confidence edit-2
              isAutoCorrectEligible =
                (best.distance === 1 && (best.freq >= 4.2 || best.isHotword)) ||
                (best.distance === 2 && (best.freq >= 7.2 || best.isHotword));
            }
          }
        } else {
          isAutoCorrectEligible =
            lower.length === 5
              ? isTransposition || hasTripleRepeat || isHighFreqMissingChar5
              : isTransposition || isKeyBounce || lower.length >= 7
                ? (best.distance === 1 || isTransposition) && best.freq >= 5.0
                : best.distance === 1 && best.freq >= 6.5;
        }

        const remAfterDe =
          lower.startsWith('de') && lower.length >= 5 ? lower.slice(2) : '';
        const remExact = remAfterDe ? this.spellChecker.lookupExact(remAfterDe) : null;
        const blocksDeSplitForLowFreqTypo =
          Boolean(remAfterDe) &&
          !best.lower.startsWith('de') &&
          !hasExplicitUpper &&
          !preferEnglish &&
          !preferEnglishAfterSpace &&
          best.freq < 8.5 &&
          remExact !== null &&
          (remExact.freq >= 5.5 || remExact.isHotword);
        const allowAutoCorrect =
          isAutoCorrectEligible &&
          !blocksDeSplitForLowFreqTypo &&
          (!isTrailing ||
            illegalXiaohe ||
            startsUpper ||
            preferEnglish ||
            preferEnglishAfterSpace ||
            hasTripleRepeat ||
            lower.length >= (isTouchMode ? 5 : 6));

        if (allowAutoCorrect) {
          const effDist = isTransposition ? 1 : best.distance;
          const editPenalty = isTouchMode ? (isQwertySub ? 2.6 : 3.4) : 4.5;
          const typoSpaceBonus = spaceBefore || spaceAfter ? 1.8 : 0;
          const rawScore =
            best.freq - EN_BASELINE - effDist * editPenalty + illegalBonus + capBonus + typoSpaceBonus;
          const score = startsUpper ? Math.max(4.5, rawScore) : rawScore;
          const fallbackSecondScore =
            suggestions.length > 1
              ? suggestions[1].freq -
                EN_BASELINE -
                suggestions[1].distance * TYPO_PENALTY_PER_EDIT +
                illegalBonus
              : score - 6.0;
          const { text: chosenText, alternatives: alts, secondScore } =
            this.resolveTypoPresentation(
              raw,
              lower,
              best,
              score,
              isTrailing,
              fallbackSecondScore,
              suggestions.slice(1, 5).map((s) => s.word)
            );

          return {
            lang: 'en',
            totalScore: score,
            strongEn: true,
            segments: [
              {
                raw,
                text: chosenText,
                lang: 'en',
                alternatives: alts,
                score,
                secondScore,
                spaceBefore,
              },
            ],
            topTexts: alts.slice(0, 3),
          };
        }

        // Otherwise keep user's exact typed text verbatim and quietly offer suggestions in alternatives
        const isLongPureShuangpinAfterSpace =
          preferEnglishAfterSpace &&
          !preferEnglish &&
          !preferDotSuffix &&
          !this.isQuanpin &&
          !illegalXiaohe &&
          !hasExplicitUpper &&
          lower.length >= 6 &&
          lower.length % 2 === 0 &&
          suggestions[0].distance > 1 &&
          !this.isValidEnglishPrefix(lower);
        if (
          !isLongPureShuangpinAfterSpace &&
          lower.length >= 5 &&
          (illegalXiaohe || startsUpper || preferEnglish || preferEnglishAfterSpace)
        ) {
          const remAfterDe =
            lower.startsWith('de') && lower.length >= 5
              ? this.spellChecker.lookupExact(lower.slice(2))
              : null;
          const isUnspacedDeExactEn =
            remAfterDe !== null && (remAfterDe.freq >= 4.5 || remAfterDe.isHotword);
          const longRawPenalty =
            isUnspacedDeExactEn && !preferEnglish && !preferEnglishAfterSpace && !hasExplicitUpper
              ? (lower.length - 5) * -4.0
              : 0;
          const rawScore = LIVE_PREFIX_SCORE - 1.0 + illegalBonus + capBonus + longRawPenalty;
          const score = startsUpper ? Math.max(4.5, rawScore) : rawScore;
          const alts = dedupeStrings([
            raw,
            ...suggestions.slice(0, 5).map((s) => preserveUserCasing(raw, s.word)),
          ]);
          return {
            lang: 'en',
            totalScore: score,
            ...(startsUpper ? { strongEn: true } : {}),
            segments: [
              {
                raw,
                text: raw,
                lang: 'en',
                alternatives: alts,
                score,
                secondScore: startsUpper ? score - 6.0 : score - 0.8,
                spaceBefore,
              },
            ],
            topTexts: alts.slice(0, 3),
          };
        }
      }
    }

    // 3b. Shift-typed explicit uppercase acronyms & capitalized identifiers (e.g. DP, PR, Wo, Ni, Gboard, VoidInput):
    //     Nobody holds Shift to type Chinese; force definite English and preserve exact user capitalization.
    if (/^[A-Z][A-Za-z]*$/.test(raw)) {
      const score = Math.max(4.5, 3.5 + illegalBonus);
      return {
        lang: 'en',
        totalScore: score,
        strongEn: true,
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: [raw],
            score,
            secondScore: score - 6.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      };
    }

    // 4. Raw English preservation for completed odd-length words, ASCII-glued tokens (we're, baz_qux, decoder.ts),
    // illegal-Xiaohe identifiers, Space-switched English tokens (会变成 isis), or short unknown trailing fragments.
    if (preferEnglish || preferEnglishAfterSpace || preferDotSuffix) {
      const isKnownDotSuffix = preferDotSuffix && ASCII_DOT_SUFFIXES.has(lower);
      // Long non-English Shuangpin strings typed after a Space (e.g. user pressed Space after Chinese
      // then continued typing a Chinese phrase in Shuangpin) must NOT stay trapped in raw ASCII via
      // a flat strongEn score — scale down past 4 chars so the valid Chinese decoding wins automatically!
      const isLongShuangpinAfterSpace =
        preferEnglishAfterSpace &&
        !preferEnglish &&
        !preferDotSuffix &&
        !this.isQuanpin &&
        !hasExplicitUpper &&
        !this.isValidEnglishPrefix(lower) &&
        ((!illegalXiaohe && lower.length >= 6 && lower.length % 2 === 0) ||
          (lower.length >= 7 &&
            lower.length % 2 === 1 &&
            !this.spellChecker.suggest(lower, 1).some((s) => s.distance === 1)));
      if (isLongShuangpinAfterSpace) {
        const excessChars = lower.length % 2 === 0 ? lower.length - 4 : lower.length - 5;
        const score = -5.2 + excessChars * -4.5 + capBonus;
        return {
          lang: 'en',
          totalScore: score,
          isRawFallback: true,
          segments: [
            {
              raw,
              text: raw,
              lang: 'en',
              alternatives: [raw],
              score,
              secondScore: score - 5.0,
              spaceBefore,
            },
          ],
          topTexts: [raw],
        };
      }
      const base = isKnownDotSuffix ? 8.0 : preferEnglish ? -3.8 : -5.2;
      const score = base + illegalBonus + capBonus;
      return {
        lang: 'en',
        totalScore: score,
        strongEn: true,
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: [raw],
            score,
            secondScore: score - 5.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      };
    }

    if (!this.isQuanpin && !isTrailing && lower.length >= 3 && lower.length % 2 === 1) {
      // A completed odd-length word cannot be pure Xiaohe: preserve exact raw instead of "zh + 1-char raw",
      // while scaling penalty past 5 chars so unspaced "的 + <EN>" (e.g. "deerror", "detoken", "debuild") is never eclipsed.
      const remAfterDe =
        lower.startsWith('de') && lower.length >= 5
          ? this.spellChecker.lookupExact(lower.slice(2))
          : null;
      const isUnspacedDeExactEn =
        remAfterDe !== null && (remAfterDe.freq >= 4.5 || remAfterDe.isHotword);
      const longRawPenalty =
        isUnspacedDeExactEn && !preferEnglish && !preferEnglishAfterSpace && !hasExplicitUpper
          ? (lower.length - 5) * -4.0
          : 0;
      const score = -6.2 + illegalBonus + capBonus + longRawPenalty;
      return {
        lang: 'en',
        totalScore: score,
        isRawFallback: true,
        ...(longRawPenalty !== 0 ? { longRawPenaltyApplied: longRawPenalty } : {}),
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: [raw],
            score,
            secondScore: score - 5.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      };
    }

    if (illegalXiaohe) {
      // Scale raw fallback penalty past 5 chars so long unspaced mixed streams ("woysReactxpqmdr")
      // and Chinese sentences with 1 typo ("womfqajb" -> "我们qa今") NEVER collapse into raw gibberish,
      // while short identifiers ("ctx", "btn", "mycfg", "serde") remain untouched.
      const longRawPenalty = lower.length > 5 ? (lower.length - 5) * -4.0 : 0;
      const score = NON_TRAILING_RAW_PENALTY + illegalBonus + longRawPenalty;
      return {
        lang: 'en',
        totalScore: score,
        isRawFallback: true,
        ...(longRawPenalty !== 0 ? { longRawPenaltyApplied: longRawPenalty } : {}),
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: [raw],
            score,
            secondScore: score - 5.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      };
    }

    // Mild English raw fallback ONLY for short (2-4 char) trailing fragments during mid-typing/backspace
    // (capped at <=4 chars so continuous Xiaohe sentences like "wojbtmysxnheulpbxpddma" are NEVER hijacked!)
    if (isTrailing && lower.length >= 2 && lower.length <= 4) {
      const score = -9.6 + capBonus;
      return {
        lang: 'en',
        totalScore: score,
        isRawFallback: true,
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: [raw],
            score,
            secondScore: score - 5.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      };
    }

    return null;
  }

  /**
   * Intra-token joint Viterbi DP for unspaced mixed Quanpin Chinese + English streams
   * (e.g. "womenyongReactchonggoulezhenggeUI" -> "我们用 React 重构了整个 UI", "zhongwenAPI" -> "中文 API").
   */
  private solveQuanpinMixedTokenHypothesis(
    word: WordItem,
    priors: AiSpanPrior[] = []
  ): TokenHypothesis | null {
    const { raw, lower, spaceBefore, isTrailing } = word;
    const len = lower.length;
    if (len < 4 || len > 160) return null;

    const edges = this.quanpin.buildSyllableEdges(lower, this.getFuzzyQuanpinMap());
    const validPriors = priors.filter((p) => p.start >= 0 && p.end <= len && p.start < p.end);
    const priorByStart = new Map<number, AiSpanPrior>();
    for (const p of validPriors) priorByStart.set(p.start, p);
    const crossesAnyPrior = (fromPos: number, toPos: number): boolean => {
      for (const p of validPriors) {
        if (fromPos < p.end && toPos > p.start && (fromPos !== p.start || toPos !== p.end)) {
          return true;
        }
      }
      return false;
    };

    interface MixedDpNode {
      score: number;
      prevPos: number;
      prevIdx: number;
      seg: SegmentDraft;
      hasZh: boolean;
      hasEn: boolean;
      priorCount: number;
    }

    const MIXED_BEAM = 4;
    const dp: MixedDpNode[][] = Array.from({ length: len + 1 }, () => []);
    const INTRA_SWITCH_PENALTY = -1.6;
    const SHORT_EN_ACRONYMS = new Set(['ui', 'ai', 'pr', 'go', 'js', 'ts', 'db', 'os', 'io', 'ip', 'id', 'ok', 'ci', 'cd']);

    const pushMixedNode = (toPos: number, node: MixedDpNode): void => {
      const list = dp[toPos];
      const key = `${node.seg.lang}|${node.seg.text}|${node.hasZh ? 1 : 0}${node.hasEn ? 1 : 0}`;
      for (let i = 0; i < list.length; i++) {
        const cur = list[i];
        const curKey = `${cur.seg.lang}|${cur.seg.text}|${cur.hasZh ? 1 : 0}${cur.hasEn ? 1 : 0}`;
        if (curKey === key) {
          if (node.score > cur.score) {
            list[i] = node;
            list.sort((a, b) => b.score - a.score);
          }
          return;
        }
      }
      list.push(node);
      list.sort((a, b) => b.score - a.score);
      if (list.length > MIXED_BEAM) {
        list.length = MIXED_BEAM;
      }
    };

    const tryRelax = (fromPos: number, toPos: number, seg: SegmentDraft, edgeScore: number): void => {
      if (fromPos === 0) {
        const bosBonus = seg.lang === 'zh' && len >= 4 ? scoreChineseBos(seg.text) : 0;
        pushMixedNode(toPos, {
          score: edgeScore + bosBonus,
          prevPos: 0,
          prevIdx: -1,
          seg,
          hasZh: seg.lang === 'zh',
          hasEn: seg.lang === 'en',
          priorCount: seg.prior ? 1 : 0,
        });
        return;
      }
      const prevList = dp[fromPos];
      if (prevList.length === 0) return;
      for (let prevIdx = 0; prevIdx < prevList.length; prevIdx++) {
        const prev = prevList[prevIdx];
        let switchPen = 0;
        if (prev.seg.lang !== seg.lang && prev.seg.lang !== 'raw' && seg.lang !== 'raw') {
          switchPen = INTRA_SWITCH_PENALTY;
        }
        let bigramBonus = 0;
        if (prev.seg.lang === 'zh' && seg.lang === 'zh') {
          const prev2Node =
            prev.prevIdx >= 0 && prev.prevPos >= 0 ? dp[prev.prevPos]?.[prev.prevIdx] : null;
          const prev2Text = prev2Node && prev2Node.seg.lang === 'zh' ? prev2Node.seg.text : '';
          const isBos2 = prev.prevIdx === -1 && prev.prevPos === 0 && len >= 4;
          bigramBonus =
            scoreChineseBigram(prev.seg.text, seg.text) +
            scoreChineseTrigram(prev2Text, prev.seg.text, seg.text) +
            (isBos2 ? scoreChineseBos2(prev.seg.text, seg.text) : 0) +
            this.userLexicon.getBigramBoost(
              prev.seg.text,
              seg.canonicalRaw ?? seg.raw.toLowerCase(),
              seg.text,
              seg.canonicalRaw ? 'xiaohe' : 'quanpin'
            );
        }
        const nextScore = prev.score + edgeScore + switchPen + bigramBonus;
        pushMixedNode(toPos, {
          score: nextScore,
          prevPos: fromPos,
          prevIdx,
          seg,
          hasZh: prev.hasZh || seg.lang === 'zh',
          hasEn: prev.hasEn || seg.lang === 'en',
          priorCount: prev.priorCount + (seg.prior ? 1 : 0),
        });
      }
    };

    for (let pos = 0; pos < len; pos++) {
      if (pos > 0 && dp[pos].length === 0) continue;

      const pinned = priorByStart.get(pos);
      if (pinned) {
        const sliceRaw = raw.slice(pinned.start, pinned.end);
        const subLower = lower.slice(pinned.start, pinned.end);
        const canonKey =
          pinned.lang === 'zh'
            ? (this.quanpin.canonicalizeSequenceForText(subLower, pinned.text, this.lexicon) ??
              this.quanpin.segmentQuick(subLower)?.canons.join(''))
            : undefined;
        const syls =
          pinned.lang === 'zh' ? this.quanpin.segmentQuick(subLower)?.syllables : undefined;
        const edgeScore = 6.0;
        tryRelax(
          pinned.start,
          pinned.end,
          {
            raw: sliceRaw,
            text: pinned.text,
            lang: pinned.lang,
            alternatives: [pinned.text],
            score: edgeScore,
            secondScore: edgeScore - 3.0,
            spaceBefore: pos === 0 ? spaceBefore : false,
            prior: pinned,
            ...(canonKey ? { canonicalRaw: canonKey } : {}),
            ...(syls && syls.length === [...pinned.text].length ? { syllables: syls } : {}),
          },
          edgeScore
        );
        continue;
      }

      // 1. Quanpin Chinese edges (1-syllable char + 2..4-syllable phrases)
      const relaxZhPath = (curPos: number, depth: number, canonAcc: string, sylsAcc: string[]): void => {
        if (!crossesAnyPrior(pos, curPos)) {
          const sliceRaw = raw.slice(pos, curPos);
          if (depth === 1) {
            const base = this.getCanonCharsWithFuzzy(canonAcc);
            if (base && base.length > 0) {
              const singleVowelPen = sylsAcc[0].length === 1 ? -2.5 : 0;
              const joinPenalty = pos > 0 ? -0.9 : 0;
              const alts = base.slice(0, 10).map(([c]) => c);
              const topN = Math.min(4, base.length);
              for (let ci = 0; ci < topN; ci++) {
                const picked = base[ci];
                const runner = base[ci === 0 ? 1 : 0];
                const edgeScore = picked[1] - CHAR_BASELINE + joinPenalty + singleVowelPen;
                tryRelax(
                  pos,
                  curPos,
                  {
                    raw: sliceRaw,
                    text: picked[0],
                    lang: 'zh',
                    alternatives: ci === 0 ? alts : dedupeStrings([picked[0], ...alts], 10),
                    score: edgeScore,
                    secondScore: runner
                      ? runner[1] - CHAR_BASELINE + joinPenalty + singleVowelPen
                      : edgeScore - 4.0,
                    spaceBefore: pos === 0 ? spaceBefore : false,
                    canonicalRaw: canonAcc,
                    syllables: [...sylsAcc],
                  },
                  edgeScore
                );
              }
            }
          } else {
            const base = this.getCanonPhrasesWithFuzzy(canonAcc);
            const learned = this.userLexicon.getLearnedCandidates(canonAcc, 'xiaohe').filter((c) => [...c.text].length === depth);
            const hw = this.hotwords?.customZhMap?.[canonAcc] ?? this.hotwords?.zhMap?.[canonAcc];
            const prod =
              depth === 3 || depth === 4
                ? this.getProductiveChineseConstructionCandidates(canonAcc)
                : [];
            const topText = learned[0]?.text ?? hw?.[0] ?? base?.[0]?.[0] ?? prod[0]?.text;
            if (topText) {
              const freq = learned[0]
                ? 15.0
                : hw?.[0]
                  ? 16.0
                  : base?.[0]
                    ? base[0][1]
                    : prod[0].score;
              const secondFreq = base?.[1]?.[1] ?? prod[1]?.score ?? freq - 4.0;
              const lengthBonus = depth >= 3 ? (depth - 2) * 1.4 : 0;
              const edgeScore = freq - PHRASE_BASELINE + lengthBonus;
              const alts = dedupeStrings([
                topText,
                ...(base?.slice(0, 8).map(([p]) => p) ?? []),
                ...prod.slice(0, 4).map((p) => p.text),
              ]);
              tryRelax(
                pos,
                curPos,
                {
                  raw: sliceRaw,
                  text: topText,
                  lang: 'zh',
                  alternatives: alts,
                  score: edgeScore,
                  secondScore: secondFreq - PHRASE_BASELINE + lengthBonus,
                  spaceBefore: pos === 0 ? spaceBefore : false,
                  canonicalRaw: canonAcc,
                  syllables: [...sylsAcc],
                },
                edgeScore
              );
            }
          }
        }
        if (depth >= 4 || curPos >= len) return;
        for (const ne of edges[curPos]) {
          if (/[A-Z]/.test(raw.slice(curPos, ne.end))) continue;
          sylsAcc.push(ne.rawSyl);
          relaxZhPath(ne.end, depth + 1, canonAcc + ne.canon, sylsAcc);
          sylsAcc.pop();
        }
      };

      for (const e1 of edges[pos]) {
        // Don't start a Chinese syllable on an uppercase letter (e.g. `React` inside `woyongReact`)
        if (/[A-Z]/.test(raw.slice(pos, e1.end))) continue;
        relaxZhPath(e1.end, 1, e1.canon, [e1.rawSyl]);
      }

      // 2. Embedded English word / acronym edges
      const maxEnLen = Math.min(20, len - pos);
      for (let edgeLen = 2; edgeLen <= maxEnLen; edgeLen++) {
        if (pos === 0 && edgeLen === len) continue;
        if (crossesAnyPrior(pos, pos + edgeLen)) continue;
        const sliceRaw = raw.slice(pos, pos + edgeLen);
        if (sliceRaw.includes("'")) continue;
        const sub = lower.slice(pos, pos + edgeLen);
        const hasUpper = /[A-Z]/.test(sliceRaw);
        const exact = this.spellChecker.lookupExact(sub);
        const learnedEn = !exact ? this.getLearnedEnglishCandidate(sub) : null;

        if (!exact && !learnedEn) {
          const isAllCapsOov = edgeLen >= 2 && edgeLen <= 8 && /^[A-Z]{2,8}$/.test(sliceRaw);
          const isTrailingTitleOov =
            pos > 0 && pos + edgeLen === len && edgeLen >= 2 && edgeLen <= 12 && /^[A-Z][A-Za-z]+$/.test(sliceRaw);
          if (isAllCapsOov || isTrailingTitleOov) {
            const edgeScore = isAllCapsOov
              ? 3.5 + (!this.quanpin.canSegmentFull(sub) ? ILLEGAL_XIAOHE_EN_BONUS : 0)
              : -20.0;
            tryRelax(
              pos,
              pos + edgeLen,
              {
                raw: sliceRaw,
                text: sliceRaw,
                lang: 'en',
                alternatives: [sliceRaw],
                score: edgeScore,
                secondScore: edgeScore - 6.0,
                spaceBefore: pos === 0 ? spaceBefore : false,
              },
              edgeScore
            );
            continue;
          }
        }

        if (exact || learnedEn) {
          const isStrongShort =
            edgeLen >= 3 ||
            hasUpper ||
            Boolean(exact?.isHotword) ||
            Boolean(learnedEn) ||
            SHORT_EN_ACRONYMS.has(sub);
          const cannotBeZh = !this.quanpin.canSegmentFull(sub);
          if (
            isStrongShort &&
            (cannotBeZh ||
              hasUpper ||
              Boolean(exact?.isHotword) ||
              Boolean(learnedEn) ||
              SHORT_EN_ACRONYMS.has(sub) ||
              (edgeLen >= 4 && (exact?.baseFreq ?? 0) >= 8.0 && !this.hasExactQuanpinPhrase(sub)))
          ) {
            const capBonus = hasUpper ? 6.5 : 0;
            const illegalBonus = cannotBeZh ? ILLEGAL_XIAOHE_EN_BONUS : 0;
            const baseFreq = exact ? exact.freq : 15.5;
            const edgeScore =
              baseFreq - EN_BASELINE + illegalBonus + capBonus + (edgeLen >= 4 ? 1.5 : 0.4);
            const canonicalWord = learnedEn ? learnedEn.text : exact!.word;
            const displayText = hasUpper ? sliceRaw : canonicalWord;
            const alts = hasUpper
              ? dedupeStrings([displayText, ...(canonicalWord !== displayText ? [canonicalWord] : [])])
              : dedupeStrings([displayText, canonicalWord, sliceRaw]);
            tryRelax(
              pos,
              pos + edgeLen,
              {
                raw: sliceRaw,
                text: displayText,
                lang: 'en',
                alternatives: alts,
                score: edgeScore,
                secondScore: edgeScore - 5.0,
                spaceBefore: pos === 0 ? spaceBefore : false,
              },
              edgeScore
            );
          }
        } else if (
          this.activeTouchMode &&
          this.activeNeighborKeyCorrection &&
          edgeLen >= 4 &&
          !/[a-z][A-Z]/.test(sliceRaw) &&
          !this.quanpin.canSegmentFull(sub)
        ) {
          const suggestions = this.spellChecker.suggest(sub, edgeLen <= 4 ? 1 : 2, { touchMode: true });
          const best = suggestions[0];
          if (best && best.word.length >= 4 && best.distance === 1 && best.freq >= 7.5) {
            const fixedWord = preserveUserCasing(sliceRaw, best.word);
            const edgeScore = best.freq - EN_BASELINE - 3.2 + ILLEGAL_XIAOHE_EN_BONUS + 1.0;
            tryRelax(
              pos,
              pos + edgeLen,
              {
                raw: sliceRaw,
                text: fixedWord,
                lang: 'en',
                alternatives: dedupeStrings([fixedWord, sliceRaw]),
                score: edgeScore,
                secondScore: edgeScore - 4.0,
                spaceBefore: pos === 0 ? spaceBefore : false,
              },
              edgeScore
            );
          }
        }
      }

      // 3. Live trailing incomplete prefix at end of mixed token
      if (isTrailing && pos > 0 && !crossesAnyPrior(pos, len)) {
        const rem = len - pos;
        const tailRaw = raw.slice(pos);
        const tailLower = lower.slice(pos);
        if (rem <= 6 && (this.quanpin.isValidPrefix(tailLower) || this.spellChecker.isValidPrefix(tailLower))) {
          const tailLang: SegmentLang = this.quanpin.isValidPrefix(tailLower) && !/[A-Z]/.test(tailRaw) ? 'raw' : 'en';
          tryRelax(
            pos,
            len,
            {
              raw: tailRaw,
              text: tailRaw,
              lang: tailLang,
              alternatives: [tailRaw],
              score: -6.2,
              secondScore: -10.0,
              spaceBefore: false,
            },
            -6.2
          );
        }
      }
    }

    const endIdx = dp[len].findIndex((n) => n.hasZh && n.hasEn);
    if (endIdx === -1) return null;
    const endNode = dp[len][endIdx];

    const segments: SegmentDraft[] = [];
    let cur = len;
    let curIdx = endIdx;
    while (cur > 0) {
      const node = dp[cur][curIdx];
      if (!node) return null;
      segments.push(node.seg);
      cur = node.prevPos;
      curIdx = node.prevIdx;
    }
    segments.reverse();
    const fullText = segments.map((s) => s.text).join('');
    const lastLang = segments[segments.length - 1]?.lang === 'en' ? 'en' : 'zh';
    return {
      lang: lastLang,
      totalScore: endNode.score,
      segments,
      topTexts: [fullText],
    };
  }

  /**
   * Intra-token joint Viterbi DP for unspaced mixed Chinese + English streams
   * (e.g. "womfysreact" -> "我们用 React", "vegecodeyzbug" -> "这个 code 有 bug",
   * "womfysraectisgzlevggeui" -> "我们用 React 重构了整个是").
   */
  private solveMixedTokenHypothesis(
    word: WordItem,
    priors: AiSpanPrior[] = []
  ): TokenHypothesis | null {
    if (this.isQuanpin) {
      return this.solveQuanpinMixedTokenHypothesis(word, priors);
    }
    const { raw, lower, spaceBefore, isTrailing } = word;
    const len = lower.length;
    const minLen = priors.length > 0 ? 3 : 4;
    if (len < minLen || len > 160) return null;

    const validPriors = priors.filter((p) => p.start >= 0 && p.end <= len && p.start < p.end);
    const priorByStart = new Map<number, AiSpanPrior>();
    for (const p of validPriors) {
      priorByStart.set(p.start, p);
    }
    const crossesAnyPrior = (fromPos: number, toPos: number): boolean => {
      for (const p of validPriors) {
        if (fromPos < p.end && toPos > p.start) {
          if (fromPos !== p.start || toPos !== p.end) {
            return true;
          }
        }
      }
      return false;
    };

    interface MixedDpNode {
      score: number;
      prevPos: number;
      seg: SegmentDraft;
      hasZh: boolean;
      hasEn: boolean;
      priorCount: number;
    }

    const dp: Array<MixedDpNode | null> = new Array(len + 1).fill(null);
    const INTRA_SWITCH_PENALTY = -1.6;
    const SHORT_EN_ACRONYMS = new Set(['ui', 'ai', 'pr', 'go', 'js', 'ts', 'db', 'os', 'io', 'ip', 'id', 'ok', 'ci', 'cd']);

    const tryRelax = (
      fromPos: number,
      toPos: number,
      seg: SegmentDraft,
      edgeScore: number
    ): void => {
      const prev = fromPos === 0 ? null : dp[fromPos];
      if (fromPos > 0 && !prev) return;

      let switchPen = 0;
      if (prev && prev.seg.lang !== seg.lang && prev.seg.lang !== 'raw' && seg.lang !== 'raw') {
        switchPen = INTRA_SWITCH_PENALTY;
      }
      const bigramBonus =
        prev && prev.seg.lang === 'zh' && seg.lang === 'zh'
          ? scoreChineseBigram(prev.seg.text, seg.text) +
            this.userLexicon.getBigramBoost(prev.seg.text, seg.raw.toLowerCase(), seg.text)
          : 0;
      const nextScore = (prev ? prev.score : 0) + edgeScore + switchPen + bigramBonus;
      const existing = dp[toPos];
      if (!existing || nextScore > existing.score) {
        dp[toPos] = {
          score: nextScore,
          prevPos: fromPos,
          seg,
          hasZh: (prev?.hasZh ?? false) || seg.lang === 'zh',
          hasEn: (prev?.hasEn ?? false) || seg.lang === 'en',
          priorCount: (prev?.priorCount ?? 0) + (seg.prior ? 1 : 0),
        };
      }
    };

    for (let pos = 0; pos < len; pos++) {
      if (pos > 0 && !dp[pos]) continue;

      const pinned = priorByStart.get(pos);
      if (pinned) {
        const rawSlice = raw.slice(pinned.start, pinned.end);
        const subLower = lower.slice(pinned.start, pinned.end);
        const alts: string[] = [pinned.text];
        if (pinned.lang === 'zh') {
          for (const c of this.getZhCandidatesForSlice(subLower).slice(0, 11)) {
            if (!alts.includes(c.text)) alts.push(c.text);
          }
          if (rawSlice.length === 4) {
            for (const pair of this.getCompositional2CharCandidates(subLower, new Set(alts), 8)) {
              alts.push(pair);
            }
          }
        } else {
          const exactEn = this.spellChecker.lookupExact(subLower);
          if (exactEn && !alts.includes(exactEn.word)) {
            alts.push(exactEn.word);
          }
          if (
            this.adapter.isCodeString(subLower) &&
            subLower.length >= 2 &&
            subLower.length % 2 === 0 &&
            !this.adapter.hasIllegalPair(subLower)
          ) {
            for (const c of this.getZhCandidatesForSlice(subLower).slice(0, 10)) {
              if (!alts.includes(c.text)) alts.push(c.text);
            }
            if (subLower.length === 4) {
              for (const pair of this.getCompositional2CharCandidates(subLower, new Set(alts), 8)) {
                alts.push(pair);
              }
            }
          }
        }
        tryRelax(
          pinned.start,
          pinned.end,
          {
            raw: rawSlice,
            text: pinned.text,
            lang: pinned.lang,
            alternatives: alts,
            score: 50,
            secondScore: 0,
            spaceBefore: pos === 0 ? spaceBefore : false,
            prior: pinned,
          },
          50
        );
        continue;
      }

      // 1. Chinese Xiaohe single char (len 2) and phrases (len 4..maxPhraseKeyLen)
      const maxZhEdge = Math.min(this.maxPhraseKeyLen, len - pos);
      for (let edgeLen = 2; edgeLen <= maxZhEdge; edgeLen += 2) {
        if (crossesAnyPrior(pos, pos + edgeLen)) continue;
        const rawSlice = raw.slice(pos, pos + edgeLen);
        if (/[A-Z]/.test(rawSlice)) break;
        const sub = lower.slice(pos, pos + edgeLen);
        if (this.hasIllegalPairWithFuzzy(sub)) break;

        if (edgeLen === 2) {
          const charCands = this.getZhCharCandidates(sub);
          if (charCands.length === 0) continue;
          const joinPenalty = pos > 0 ? -0.9 : 0;
          const edgeScore = charCands[0].score - CHAR_BASELINE + joinPenalty;
          let secondEdgeScore =
            charCands.length > 1
              ? charCands[1].score - CHAR_BASELINE + joinPenalty
              : edgeScore - 8.0;
          const alts = charCands.slice(0, 12).map((c) => c.text);
          if (charCands[0].fromScrapedHotword) {
            secondEdgeScore = Math.max(secondEdgeScore, edgeScore - 0.4);
            for (const d of this.getLexiconDecompositions(sub, new Set(alts), 4)) {
              alts.push(d);
            }
          }
          tryRelax(
            pos,
            pos + 2,
            {
              raw: rawSlice,
              text: charCands[0].text,
              lang: 'zh',
              alternatives: alts,
              score: edgeScore,
              secondScore: secondEdgeScore,
              spaceBefore: pos === 0 ? spaceBefore : false,
            },
            edgeScore
          );
        } else {
          const phraseCands = this.getZhPhraseCandidates(sub);
          if (phraseCands.length === 0) continue;
          const charCount = edgeLen / 2;
          const bonus = (charCount - 2) * MULTI_CHAR_BONUS;
          const edgeScore = phraseCands[0].score - PHRASE_BASELINE + bonus;
          let secondEdgeScore =
            phraseCands.length > 1
              ? phraseCands[1].score - PHRASE_BASELINE + bonus
              : edgeScore - 8.0;
          const alts = phraseCands.slice(0, 12).map((c) => c.text);
          if (edgeLen === 4) {
            if (
              !phraseCands[0].fromScrapedHotword &&
              phraseCands[0].score < 10.0 &&
              this.userLexicon.getUnigramBoost(sub, phraseCands[0].text) <= 0
            ) {
              const c1Top = this.getZhCharCandidates(sub.slice(0, 2))[0]?.score ?? 0;
              const c2Top = this.getZhCharCandidates(sub.slice(2, 4))[0]?.score ?? 0;
              if (c1Top >= 12.0 && c2Top >= 12.0) {
                secondEdgeScore = Math.max(
                  secondEdgeScore,
                  edgeScore - (MARGIN_UNCERTAIN_THRESHOLD - 0.1)
                );
              }
            }
          }
          if (phraseCands[0].fromScrapedHotword || phraseCands.some((c) => c.fromScrapedHotword)) {
            if (phraseCands[0].fromScrapedHotword) {
              secondEdgeScore = Math.max(secondEdgeScore, edgeScore - 0.4);
            }
            for (const d of this.getLexiconDecompositions(sub, new Set(alts), 5)) {
              alts.push(d);
            }
          }
          tryRelax(
            pos,
            pos + edgeLen,
            {
              raw: rawSlice,
              text: phraseCands[0].text,
              lang: 'zh',
              alternatives: alts,
              score: edgeScore,
              secondScore: secondEdgeScore,
              spaceBefore: pos === 0 ? spaceBefore : false,
            },
            edgeScore
          );
        }
      }

      // 2. Embedded English word (len 3..16, known 2-letter tech acronyms, or explicit uppercase suffix)
      const maxEnEdge = Math.min(16, len - pos);
      for (let edgeLen = 2; edgeLen <= maxEnEdge; edgeLen++) {
        // Avoid consuming the entire string (already covered by buildEnglishHypothesis)
        if (pos === 0 && edgeLen === len) continue;
        if (crossesAnyPrior(pos, pos + edgeLen)) continue;
        const sliceRawPre = raw.slice(pos, pos + edgeLen);
        const sub = lower.slice(pos, pos + edgeLen);
        if (sub.includes(';')) continue;
        const startsUpperEdge = sliceRawPre.length > 0 && sliceRawPre[0] >= 'A' && sliceRawPre[0] <= 'Z';
        if (edgeLen === 2 && !startsUpperEdge && !SHORT_EN_ACRONYMS.has(sub)) continue;

        const exact = this.spellChecker.lookupExact(sub);
        const learnedEn = !exact ? this.getLearnedEnglishCandidate(sub) : null;
        if (!exact && !learnedEn) {
          const isAllCapsOov = edgeLen >= 2 && edgeLen <= 8 && /^[A-Z]{2,8}$/.test(sliceRawPre);
          const isTrailingTitleOov =
            pos > 0 &&
            pos + edgeLen === len &&
            edgeLen >= 2 &&
            edgeLen <= 12 &&
            /^[A-Z][A-Za-z]+$/.test(sliceRawPre);
          if (isAllCapsOov || isTrailingTitleOov) {
            const score = isAllCapsOov
              ? 3.5 + (this.adapter.hasIllegalPair(sub) ? ILLEGAL_XIAOHE_EN_BONUS : 0)
              : -20.0;
            tryRelax(
              pos,
              pos + edgeLen,
              {
                raw: sliceRawPre,
                text: sliceRawPre,
                lang: 'en',
                alternatives: [sliceRawPre],
                score,
                secondScore: score - 6.0,
                spaceBefore: pos === 0 ? spaceBefore : false,
              },
              score
            );
            continue;
          }
        }
        if (exact || learnedEn) {
          // Guard against slicing ordinary Chinese syllables into noisy short/obscure English words
          // (e.g. obscure freq-2.57 "lene" hijacking "可以了呢") or unspaced scraped short hotwords (e.g. "eng" in "fgeng").
          const sliceRaw = raw.slice(pos, pos + edgeLen);
          const hasUpper = /[A-Z]/.test(sliceRaw);
          const illegalXiaohe = this.adapter.hasIllegalPair(sub);
          const suppressScraped2Letter = this.isSuppressedScraped2Letter(
            sliceRaw,
            sub,
            exact,
            hasUpper
          );
          const baseFreq = exact ? exact.baseFreq : 16.0;
          const isHotword = Boolean(exact?.isHotword) && !suppressScraped2Letter;
          const alignsRightToXiaoheOrEnd =
            pos + edgeLen === len ||
            (pos + edgeLen + 2 <= len &&
              this.adapter.isCodeString(lower.slice(pos + edgeLen, pos + edgeLen + 2)) &&
              !this.adapter.hasIllegalPair(lower.slice(pos + edgeLen, pos + edgeLen + 2)));
          const lowFreq3LetterEn =
            edgeLen === 3 &&
            exact !== null &&
            baseFreq >= 1.5 &&
            (!isTrailing || pos + edgeLen < len) &&
            alignsRightToXiaoheOrEnd;
          const isStrongEn =
            (isHotword && (hasUpper || illegalXiaohe || edgeLen >= 4)) ||
            (learnedEn !== null && (hasUpper || illegalXiaohe || edgeLen >= 4)) ||
            hasUpper ||
            illegalXiaohe ||
            (edgeLen >= 5 && baseFreq >= 5.0) ||
            (edgeLen === 4 && baseFreq >= 7.5) ||
            (edgeLen === 3 && baseFreq >= 5.5) ||
            lowFreq3LetterEn ||
            (!suppressScraped2Letter && SHORT_EN_ACRONYMS.has(sub));
          if (!isStrongEn) continue;

          const illegalBonus = illegalXiaohe ? ILLEGAL_XIAOHE_EN_BONUS : 0;
          const capBonus = hasUpper ? 6.5 : 0;
          const lengthBonus = edgeLen >= 5 ? 1.8 : edgeLen === 4 ? 0.8 : 0;
          const zhTopFreq = suppressScraped2Letter
            ? this.getLexiconChars(sub)?.[0]?.[1] ?? 0
            : 0;
          const useLowFreq3BaseScore =
            edgeLen === 3 &&
            baseFreq < 5.5 &&
            !hasUpper &&
            !illegalXiaohe &&
            !(isHotword && exact?.isCustomHotword);
          const baseEffectiveFreq = exact
            ? suppressScraped2Letter
              ? Math.min(exact.baseFreq > 0 ? exact.baseFreq : zhTopFreq - 2.0, zhTopFreq - 1.5)
              : useLowFreq3BaseScore
                ? baseFreq
                : exact.freq
            : 16.0;
          const canApplyStrongLearned =
            Boolean(learnedEn) &&
            !suppressScraped2Letter &&
            (edgeLen >= 3 || illegalXiaohe || hasUpper);
          const effectiveFreq = canApplyStrongLearned
            ? Math.max(baseEffectiveFreq, 16.0) +
              this.userLexicon.getUnigramBoost(sub, learnedEn!.text)
            : baseEffectiveFreq;
          const edgeScore = effectiveFreq - EN_BASELINE + illegalBonus + lengthBonus + capBonus;
          const { displayText, extraAlts, secondScore } =
            this.resolveEnglishCandidatePresentation(
              sliceRaw,
              sub,
              exact,
              learnedEn,
              edgeScore,
              isTrailing && pos + edgeLen === len
            );

          tryRelax(
            pos,
            pos + edgeLen,
            {
              raw: sliceRaw,
              text: displayText,
              lang: 'en',
              alternatives: dedupeStrings([displayText, ...extraAlts], 10),
              score: edgeScore,
              secondScore: Math.max(secondScore, edgeScore - 5.0),
              spaceBefore: pos === 0 ? spaceBefore : false,
            },
            edgeScore
          );
          continue;
        }

        // Typo-corrected embedded English word (desktop: len >= 5 edit-1/transposition; touchMode: also len 4 QWERTY/transposition and len >= 6 edit-2)
        const embeddedNeighborTouch = this.activeTouchMode && this.activeNeighborKeyCorrection;
        const minEmbeddedTypoLen = embeddedNeighborTouch ? 4 : 5;
        if (edgeLen >= minEmbeddedTypoLen && this.adapter.hasIllegalPair(sub)) {
          const suggestions = this.spellChecker.suggest(sub, edgeLen <= 4 ? 1 : 2, {
            touchMode: embeddedNeighborTouch,
          });
          if (suggestions.length > 0 && suggestions[0].word.length >= 4) {
            const best = suggestions[0];
            const isTrans = isSingleTransposition(sub, best.word.toLowerCase());
            const isNeighbor =
              best.distance === 1 && isQwertyNeighborSubstitution(sub, best.lower);
            const eligibleEmbedded = embeddedNeighborTouch
              ? edgeLen === 4
                ? best.distance === 1 && (isNeighbor || isTrans) && best.freq >= 8.0
                : best.distance === 1 ||
                  isTrans ||
                  (edgeLen >= 6 && best.distance === 2 && (best.freq >= 7.5 || best.isHotword))
              : best.distance === 1 || isTrans;
            if (eligibleEmbedded) {
              const penaltyPerEdit = embeddedNeighborTouch
                ? isNeighbor
                  ? 3.2
                  : 4.2
                : TYPO_PENALTY_PER_EDIT;
              const edgeScore =
                best.freq -
                EN_BASELINE -
                best.distance * penaltyPerEdit +
                ILLEGAL_XIAOHE_EN_BONUS +
                (edgeLen >= 5 ? 1.2 : 0.3);
              const sliceRaw = raw.slice(pos, pos + edgeLen);
              const { text: chosenText, alternatives: alts, secondScore } =
                this.resolveTypoPresentation(
                  sliceRaw,
                  sub,
                  best,
                  edgeScore,
                  isTrailing && pos + edgeLen === len,
                  edgeScore - 4.0,
                  suggestions.slice(1, 4).map((s) => s.word)
                );
              tryRelax(
                pos,
                pos + edgeLen,
                {
                  raw: sliceRaw,
                  text: chosenText,
                  lang: 'en',
                  alternatives: alts,
                  score: edgeScore,
                  secondScore,
                  spaceBefore: pos === 0 ? spaceBefore : false,
                },
                edgeScore
              );
            }
          }
        }
      }

      // 3. Live trailing English prefix or odd Xiaohe trailing key at end of token
      if (isTrailing && pos > 0 && !crossesAnyPrior(pos, len)) {
        const rem = len - pos;
        const tailLower = lower.slice(pos);
        const tailRaw = raw.slice(pos);
        const tailIllegal = this.adapter.hasIllegalPair(tailLower);
        const tailHasUpper = /[A-Z]/.test(tailRaw);
        if (rem === 1) {
          tryRelax(
            pos,
            len,
            {
              raw: tailRaw,
              text: tailRaw,
              lang: 'raw',
              alternatives: [tailRaw],
              score: TRAILING_RAW_PENALTY,
              secondScore: TRAILING_RAW_PENALTY - 5.0,
              spaceBefore: false,
            },
            TRAILING_RAW_PENALTY
          );
        } else if (
          rem <= 12 &&
          !tailLower.includes(';') &&
          !(rem === 2 && SHORT_EN_ACRONYMS.has(tailLower) && this.spellChecker.lookupExact(tailLower)) &&
          // NEVER hijack an even-length lowercase legal-Shuangpin Chinese tail ("lene" -> "了呢")
          // or a 3-char "2-char syllable + 1 trailing key" ("nih" -> "你h") into a raw English prefix!
          (tailIllegal || tailHasUpper || (rem >= 5 && rem % 2 === 1)) &&
          this.isValidEnglishPrefix(tailLower)
        ) {
          const prefixScore =
            LIVE_PREFIX_SCORE + (tailIllegal ? 1.5 : 0) + (tailHasUpper ? 4.5 : 0);
          tryRelax(
            pos,
            len,
            {
              raw: tailRaw,
              text: tailRaw,
              lang: 'en',
              alternatives: [tailRaw],
              score: prefixScore,
              secondScore: prefixScore - 3.0,
              spaceBefore: false,
            },
            prefixScore
          );
        }
      }
    }

    const endNode = dp[len];
    if (
      !endNode ||
      (!(endNode.hasZh && endNode.hasEn) &&
        !(endNode.priorCount > 0 && endNode.hasEn && !this.isValidEnglishPrefix(lower)))
    ) {
      return null;
    }

    const segments: SegmentDraft[] = [];
    let cursor = len;
    while (cursor > 0) {
      const node = dp[cursor];
      if (!node || node.prevPos < 0) return null;
      segments.push(node.seg);
      cursor = node.prevPos;
    }
    segments.reverse();
    for (const seg of segments) {
      if (seg.lang === 'zh' && !seg.prior) {
        const sub = seg.raw.toLowerCase();
        if (sub.length === 4) {
          const seen = new Set(seg.alternatives);
          for (const pair of this.getCompositional2CharCandidates(sub, seen, 8, seg.text)) {
            seg.alternatives.push(pair);
          }
        }
      }
    }

    return {
      lang: segments[segments.length - 1]?.lang ?? 'zh',
      totalScore: endNode.score,
      segments,
      topTexts: [segments.map((s) => s.text).join('')],
    };
  }

  private filterGrowthBypassedPriors(
    word: WordItem,
    priors: AiSpanPrior[],
    enHyp: TokenHypothesis | null
  ): AiSpanPrior[] {
    if (priors.length === 0) return [];
    const active: AiSpanPrior[] = [];
    for (const p of priors) {
      const isSubwordPrior = p.start > 0 || p.end < word.raw.length;
      const canBypassSubwordZhWithStrongEn =
        isSubwordPrior &&
        !p.userLocked &&
        p.lang === 'zh' &&
        Boolean(enHyp?.strongEn) &&
        (this.adapter.hasIllegalPair(word.lower) ||
          ((!word.isTrailing || p.start > 0) &&
            !this.adapter.isCompleteSequence(word.lower)) ||
          (this.isExactEnglishWord(word.lower) &&
            word.raw.length >= 6 &&
            !this.hasExactChinesePhrase(word.lower)));
      if (canBypassSubwordZhWithStrongEn) {
        continue;
      }
      if (p.userLocked || (p.lang === 'zh' && p.hadRightContext)) {
        active.push(p);
        continue;
      }
      if (p.end < word.raw.length) {
        const suffix = word.lower.slice(p.end);
        const grownSlice = word.lower.slice(p.start);
        const isEvictableLowerEnHomograph =
          p.lang === 'en' &&
          !p.userLocked &&
          !p.hadRightContext &&
          p.raw === p.raw.toLowerCase() &&
          isBilingualHomographRaw(p.raw, this.pinyinScheme);
        if (p.lang === 'zh' || isEvictableLowerEnHomograph) {
          const ovLen = p.end - p.start;
          let matchedLexPhrase = false;
          for (
            let subStart = p.start;
            subStart >= 0 && p.end - subStart <= this.maxPhraseKeyLen;
            subStart -= 2
          ) {
            const maxEnd = Math.min(word.lower.length, subStart + this.maxPhraseKeyLen);
            for (let subEnd = p.end + 2; subEnd <= maxEnd; subEnd += 2) {
              if (subEnd - subStart <= ovLen) continue;
              // Never merge across another distinct prior segment (preserves Pass-1 cross-boundary splits like `点|复制|调试`)
              if (
                priors.some(
                  (other) => other !== p && other.start < subEnd && other.end > subStart
                )
              ) {
                continue;
              }
              if (/[A-Z]/.test(word.raw.slice(subStart, subEnd))) {
                continue;
              }
              const subRaw = word.lower.slice(subStart, subEnd);
              if (this.hasExactChinesePhrase(subRaw)) {
                matchedLexPhrase = true;
                break;
              }
            }
            if (matchedLexPhrase) break;
          }
          if (matchedLexPhrase) {
            const unconstrained = this.solveChineseHypothesis(
              word,
              priors.filter((other) => other !== p)
            );
            let cursor = 0;
            let selectedCoveringPhrase = false;
            if (unconstrained) {
              for (const seg of unconstrained.segments) {
                const segStart = cursor;
                const segEnd = cursor + seg.raw.length;
                cursor = segEnd;
                if (
                  seg.lang === 'zh' &&
                  segStart <= p.start &&
                  segEnd >= p.end &&
                  seg.raw.length > ovLen
                ) {
                  selectedCoveringPhrase = true;
                  break;
                }
              }
            }
            if (selectedCoveringPhrase) {
              continue;
            }
          }
        }
        if (p.start === 0) {
          if (enHyp?.strongEn) {
            continue;
          }
          if (
            p.lang === 'en' &&
            suffix.length <= 3 &&
            this.isValidEnglishPrefix(word.lower) &&
            (suffix.length === 1 ||
              this.adapter.hasIllegalPair(suffix) ||
              /^(?:s|es|ed|er|ly|ing|al|ty)$/.test(suffix))
          ) {
            continue;
          }
        } else {
          if (
            this.isExactEnglishWord(grownSlice) ||
            this.isMorphologicalEnglishWord(grownSlice)
          ) {
            continue;
          }
        }
      }
      active.push(p);
    }
    return active;
  }

  private buildTokenHypotheses(
    word: WordItem,
    preferEnglish = false,
    preferEnglishAfterSpace = false,
    wordPriors: AiSpanPrior[] = [],
    preferDotSuffix = false
  ): TokenHypothesis[] {
    const { raw, lower, spaceBefore } = word;

    // Non-ASCII or alphanumeric/symbol tokens stay raw (unless exact hotword or learned match like "next.js")
    const mayBeChineseWithSemicolon =
      this.adapter.usesSemicolon &&
      raw.includes(';') &&
      !/[A-Z];/.test(raw) &&
      this.adapter.hasValidSemicolonPlacement(lower, true) &&
      !(
        raw.endsWith(';') &&
        this.isExactEnglishWord(lower.slice(0, -1)) &&
        !this.hasExactChinesePhrase(lower)
      );
    const mayBeQuanpinWithApostrophe =
      this.isQuanpin &&
      raw.includes("'") &&
      /^[a-zA-Z]+(?:'[a-zA-Z]*)*$/.test(raw) &&
      !this.spellChecker.lookupExact(lower) &&
      !/^(?:i|it|he|she|we|you|they|that|what|who|where|there|here|can|don|won|isn|aren|wasn|weren|hasn|haven|hadn|doesn|didn|wouldn|couldn|shouldn|let)'(?:re|ll|ve|d|m|s|t)$/i.test(
        lower
      ) &&
      this.quanpin.canSegmentFull(lower.replace(/'+$/, ''), this.getFuzzyQuanpinMap());
    if (!/^[a-zA-Z]+$/.test(raw) && !mayBeChineseWithSemicolon && !mayBeQuanpinWithApostrophe) {
      const exactNonAlpha = this.spellChecker.lookupExact(lower);
      const learnedNonAlpha = !exactNonAlpha ? this.getLearnedEnglishCandidate(lower) : null;
      if (exactNonAlpha || learnedNonAlpha) {
        const canonicalWord = learnedNonAlpha ? learnedNonAlpha.text : exactNonAlpha!.word;
        const baseFreq = exactNonAlpha ? exactNonAlpha.freq : 16.0;
        const wholePrior = wordPriors.find((p) => p.start === 0 && p.end === raw.length);
        const preferredForm = /[A-Z]/.test(raw) ? raw : canonicalWord;
        const chosenText = wholePrior?.lang === 'en' ? wholePrior.text : preferredForm;
        return [
          {
            lang: 'en',
            totalScore: baseFreq - EN_BASELINE + 2.0,
            segments: [
              {
                raw,
                text: chosenText,
                lang: 'en',
                alternatives: dedupeStrings([chosenText, canonicalWord, raw], 10),
                score: 5.0,
                secondScore: 0,
                spaceBefore,
                ...(wholePrior?.lang === 'en' ? { prior: wholePrior } : {}),
              },
            ],
            topTexts: [chosenText],
          },
        ];
      }
      return [
        {
          lang: 'raw',
          totalScore: 0,
          segments: [
            {
              raw,
              text: raw,
              lang: 'raw',
              alternatives: [raw],
              score: 5.0,
              secondScore: 0,
              spaceBefore,
            },
          ],
          topTexts: [raw],
        },
      ];
    }

    const enHyp = this.buildEnglishHypothesis(
      word,
      preferEnglish,
      preferEnglishAfterSpace,
      preferDotSuffix
    );
    const activePriors = this.filterGrowthBypassedPriors(word, wordPriors, enHyp);

    const wholePrior =
      activePriors.length === 1 &&
      activePriors[0].start === 0 &&
      activePriors[0].end === raw.length
        ? activePriors[0]
        : null;

    const hypotheses: TokenHypothesis[] = [];
    const bypassChineseForOneDropWholePrior = Boolean(
      wholePrior?.lang === 'zh' && wholePrior.isOneDrop
    );
    let zhHyp = bypassChineseForOneDropWholePrior
      ? null
      : this.solveChineseHypothesis(
          word,
          wholePrior ? (wholePrior.lang === 'zh' ? [wholePrior] : []) : activePriors
        );

    if (
      !this.isQuanpin &&
      !preferEnglish &&
      !preferEnglishAfterSpace &&
      !preferDotSuffix &&
      !enHyp?.strongEn &&
      !wholePrior &&
      !word.isTrailing &&
      word.lower.length >= 5 &&
      word.lower.length % 2 === 1
    ) {
      const oneDropHyp = this.solveOneDropChineseHypothesis(word, activePriors);
      if (oneDropHyp) {
        zhHyp = oneDropHyp;
      } else if (
        zhHyp &&
        enHyp?.isRawFallback &&
        !/[A-Z]/.test(raw) &&
        !this.isCompoundEnglishWord(lower) &&
        !this.isMorphologicalEnglishWord(lower) &&
        !this.adapter.hasIllegalPair(lower.slice(0, -1)) &&
        zhHyp.segments.length >= 2
      ) {
        const straySpellHits = lower.length <= 24 ? this.spellChecker.suggest(lower, 2) : [];
        const nearEnglishWord = straySpellHits.some(
          (s) => s.distance === 1 || (lower.length >= 7 && s.freq >= 5.0)
        );
        const prefixSegs = zhHyp.segments.slice(0, -1);
        const tailSeg = zhHyp.segments[zhHyp.segments.length - 1];
        if (
          !nearEnglishWord &&
          tailSeg.lang === 'raw' &&
          tailSeg.raw.length === 1 &&
          prefixSegs.every((s) => s.lang === 'zh')
        ) {
          let maxDictPhraseFreq = 0;
          let dictCoveredChars = 0;
          let prefixCharCount = 0;
          for (const seg of prefixSegs) {
            prefixCharCount += seg.text.length;
            if (seg.raw.length < 4) continue;
            const cands = this.getZhPhraseCandidates(seg.raw.toLowerCase(), false);
            const matched = cands.find((c) => !c.fromScrapedHotword && c.text === seg.text);
            if (matched) {
              dictCoveredChars += seg.text.length;
              if (matched.score > maxDictPhraseFreq) {
                maxDictPhraseFreq = matched.score;
              }
            }
          }
          const hasStrongPrefixEvidence =
            maxDictPhraseFreq >= 9.5 &&
            (lower.length === 5 || (prefixCharCount > 0 && dictCoveredChars / prefixCharCount >= 0.5));
          if (hasStrongPrefixEvidence) {
            tailSeg.score = TRAILING_RAW_PENALTY;
            tailSeg.secondScore = TRAILING_RAW_PENALTY - 5.0;
            zhHyp.totalScore = Math.max(
              zhHyp.totalScore + (TRAILING_RAW_PENALTY - NON_TRAILING_RAW_PENALTY),
              enHyp.totalScore + 2.0
            );
          }
        }
      }
    }

    if (wholePrior?.lang === 'zh') {
      if (!zhHyp || wholePrior.isOneDrop) {
        const canonCode = wholePrior.canonicalRaw?.toLowerCase();
        const sliceForAlts =
          canonCode && this.adapter.isCodeString(canonCode) && canonCode.length % 2 === 0
            ? canonCode
            : lower;
        const baseFallbackAlts = [
          wholePrior.text,
          ...this.getZhCandidatesForSlice(sliceForAlts).slice(0, 12).map((c) => c.text),
        ];
        if (sliceForAlts.length === 4) {
          baseFallbackAlts.push(
            ...this.getCompositional2CharCandidates(sliceForAlts, new Set(baseFallbackAlts), 10, wholePrior.text)
          );
        }
        const fallbackAlts = dedupeStrings(baseFallbackAlts, 14);
        zhHyp = {
          lang: 'zh',
          totalScore: 50,
          prePriorTotalScore: -Infinity,
          segments: [
            {
              raw,
              text: wholePrior.text,
              lang: 'zh',
              alternatives: fallbackAlts,
              score: 50,
              secondScore: 0,
              spaceBefore,
              prior: wholePrior,
              ...(wholePrior.isOneDrop ? { isOneDrop: true } : {}),
              ...(wholePrior.canonicalRaw ? { canonicalRaw: wholePrior.canonicalRaw } : {}),
            },
          ],
          topTexts: [wholePrior.text],
        };
      }
      const otherMax = enHyp ? enHyp.totalScore : 0;
      zhHyp.prePriorTotalScore ??= zhHyp.totalScore;
      zhHyp.totalScore = Math.max(zhHyp.totalScore, otherMax + 50);
      hypotheses.push(zhHyp);
      if (enHyp) hypotheses.push(enHyp);
    } else if (wholePrior?.lang === 'en') {
      if (zhHyp) hypotheses.push(zhHyp);
      const otherMax = zhHyp ? zhHyp.totalScore : 0;
      let targetEnHyp = enHyp;
      if (targetEnHyp && targetEnHyp.segments.length === 1) {
        targetEnHyp.prePriorStrongEn = Boolean(targetEnHyp.strongEn);
        targetEnHyp.prePriorTotalScore = targetEnHyp.totalScore;
        const seg = targetEnHyp.segments[0];
        seg.text = wholePrior.text;
        seg.lang = 'en';
        seg.alternatives = dedupeStrings([wholePrior.text, ...seg.alternatives], 14);
        seg.prior = wholePrior;
        if (wholePrior.pass2Verified && wholePrior.uncertain === false) {
          seg.secondScore = Math.min(seg.secondScore, seg.score - 6.0);
        }
        targetEnHyp.strongEn = true;
        targetEnHyp.topTexts = dedupeStrings([wholePrior.text, ...targetEnHyp.topTexts], 4);
      } else {
        targetEnHyp = {
          lang: 'en',
          totalScore: otherMax + 50,
          strongEn: true,
          prePriorStrongEn: false,
          prePriorTotalScore: -Infinity,
          segments: [
            {
              raw,
              text: wholePrior.text,
              lang: 'en',
              alternatives: dedupeStrings([wholePrior.text, raw], 10),
              score: 50,
              secondScore: 0,
              spaceBefore,
              prior: wholePrior,
            },
          ],
          topTexts: [wholePrior.text],
        };
      }
      targetEnHyp.totalScore = Math.max(targetEnHyp.totalScore, otherMax + 50);
      hypotheses.push(targetEnHyp);
    } else {
      if (zhHyp) hypotheses.push(zhHyp);
      if (enHyp) hypotheses.push(enHyp);
    }

    // Do not chop strong English words or high-confidence English typos (like "moduel"->"module",
    // "commmit"->"commit") into bogus mixed Chinese+English halves — unless sub-word priors apply
    // or the hypothesis is a non-dictionary morphological guess starting with "de" (where "的 + <EN>" may compete).
    const hasSubwordPriors = !wholePrior && activePriors.length > 0;
    const isDeMorphGuess = Boolean(
      enHyp?.isMorphologicalEn && !this.isExactEnglishWord(lower) && lower.startsWith('de')
    );
    const skipMixed =
      /^[A-Z]/.test(raw) ||
      (Boolean(enHyp?.prePriorStrongEn ?? enHyp?.strongEn) &&
        !isDeMorphGuess &&
        !hasSubwordPriors);
    if (!skipMixed) {
      const mixedHyp = this.solveMixedTokenHypothesis(
        word,
        wholePrior ? [] : activePriors
      );
      if (mixedHyp) {
        hypotheses.push(mixedHyp);
      }

      if (
        enHyp?.isRawFallback &&
        !word.isTrailing &&
        lower.length >= 9 &&
        lower.length % 2 === 1 &&
        !preferEnglish &&
        !preferEnglishAfterSpace &&
        !/[A-Z]/.test(raw) &&
        !this.isCompoundEnglishWord(lower) &&
        !this.isMorphologicalEnglishWord(lower)
      ) {
        const hasIllegal = this.hasIllegalPairWithFuzzy(lower);
        const mixedHasDictPhrase = Boolean(
          mixedHyp?.segments.some(
            (s) =>
              s.lang === 'zh' &&
              [...s.text].length >= 2 &&
              this.getVerifiedDictPhraseInfo(s.raw.toLowerCase(), s.text).isDictPhrase === true
          )
        );
        const zhHasDictPhrase = Boolean(
          zhHyp?.segments.some(
            (s) =>
              s.lang === 'zh' &&
              [...s.text].length >= 2 &&
              this.getVerifiedDictPhraseInfo(s.raw.toLowerCase(), s.text).isDictPhrase === true
          )
        );
        const isNearEnglish =
          lower.length <= 16 &&
          this.spellChecker
            .suggest(lower, 2)
            .some((s) => s.distance === 1 || (lower.length >= 7 && s.freq >= 5.0));
        if (!isNearEnglish && ((hasIllegal && lower.length >= 11) || mixedHasDictPhrase || zhHasDictPhrase)) {
          // Match LIVE raw-fallback penalty baseline (-10.0 instead of -6.2) + length scaling
          // so missing 1 keystroke in a Chinese sentence cleanly splits at the broken boundary
          // instead of collapsing the entire sentence into unreadable lowercase ASCII!
          const longRawPenalty = -3.8 + (lower.length - 5) * -4.5;
          const alreadyApplied = enHyp.longRawPenaltyApplied ?? 0;
          const delta = longRawPenalty - alreadyApplied;
          if (delta < 0) {
            enHyp.totalScore += delta;
            enHyp.segments[0].score += delta;
            enHyp.segments[0].secondScore = enHyp.segments[0].score - 5.0;
            enHyp.longRawPenaltyApplied = longRawPenalty;
          }
        }
      }
    }

    if (hasSubwordPriors && hypotheses.length > 1) {
      const matchCounts = hypotheses.map((h) => h.segments.filter((s) => Boolean(s.prior)).length);
      const maxMatches = Math.max(...matchCounts);
      if (maxMatches > 0) {
        const bestUnmatchedScore = Math.max(
          ...hypotheses.filter((_, idx) => matchCounts[idx] < maxMatches).map((h) => h.totalScore),
          0
        );
        let maxMatchedScore = -Infinity;
        for (let idx = 0; idx < hypotheses.length; idx++) {
          if (matchCounts[idx] === maxMatches && hypotheses[idx].totalScore > maxMatchedScore) {
            maxMatchedScore = hypotheses[idx].totalScore;
          }
        }
        const priorLift = Math.max(0, bestUnmatchedScore + 50 - maxMatchedScore);
        if (priorLift > 0) {
          for (let idx = 0; idx < hypotheses.length; idx++) {
            if (matchCounts[idx] === maxMatches) {
              hypotheses[idx].prePriorTotalScore ??= hypotheses[idx].totalScore;
              hypotheses[idx].totalScore += priorLift;
            }
          }
        }
      }
    }

    if (hypotheses.length === 0) {
      const rawScore = raw.length === 1 ? TRAILING_RAW_PENALTY : UNMATCHED_RAW_SCORE;
      hypotheses.push({
        lang: 'raw',
        totalScore: rawScore,
        segments: [
          {
            raw,
            text: raw,
            lang: 'raw',
            alternatives: [raw],
            score: rawScore,
            secondScore: rawScore - 5.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      });
    }

    return hypotheses;
  }

  private transitionScore(
    prevHyp: TokenHypothesis | SegmentLang,
    curHyp: TokenHypothesis | SegmentLang,
    spaceBefore = false,
    allStrongEnSpaced = false,
    usePrePrior = false
  ): number {
    const prevLang = typeof prevHyp === 'string' ? prevHyp : prevHyp.lang;
    const curLang = typeof curHyp === 'string' ? curHyp : curHyp.lang;
    if (prevLang === 'raw' || curLang === 'raw') return 0;

    if (prevLang === curLang) {
      if (curLang === 'en') {
        const prevStrong =
          typeof prevHyp !== 'string' &&
          (usePrePrior ? (prevHyp.prePriorStrongEn ?? prevHyp.strongEn) : prevHyp.strongEn);
        const curStrong =
          typeof curHyp !== 'string' &&
          (usePrePrior ? (curHyp.prePriorStrongEn ?? curHyp.strongEn) : curHyp.strongEn);
        const bothStrongEn = Boolean(prevStrong && curStrong);
        if (
          spaceBefore &&
          typeof curHyp !== 'string' &&
          curHyp.isLivePrefix &&
          !curStrong &&
          curHyp.segments.length === 1 &&
          curHyp.segments[0].raw.length <= 2
        ) {
          return 0;
        }
        if (spaceBefore && bothStrongEn) {
          return EN_SPACE_SAME_LANG_BONUS;
        }
        return EN_SAME_LANG_BONUS;
      }
      // In VoidInput, Chinese flows continuously without Space.
      // Explicit Space never grants ZH_SAME_LANG_BONUS; when all spaced words are strong English
      // (e.g. "he made a new file"), strongly penalize accidental `zh [Space] zh` parses.
      if (spaceBefore) {
        return allStrongEnSpaced ? ZH_SPACE_SAME_LANG_PENALTY : 0;
      }
      return ZH_SAME_LANG_BONUS;
    }
    if (
      spaceBefore &&
      prevLang === 'en' &&
      curLang === 'zh' &&
      !allStrongEnSpaced &&
      typeof curHyp !== 'string' &&
      curHyp.segments.length === 1 &&
      curHyp.segments[0].raw.length === 2 &&
      !curHyp.segments[0].isOneDrop
    ) {
      return 0;
    }
    return SWITCH_LANG_PENALTY;
  }

  private resolveWordPriors(
    word: WordItem,
    spanPriors?: AiSpanPrior[]
  ): AiSpanPrior[] {
    if (!spanPriors || spanPriors.length === 0) return [];
    const candidates: AiSpanPrior[] = [];

    for (const p of spanPriors) {
      if (p.probsOnly || p.lang === 'punct') continue;
      if (!p.text || !p.raw) continue;
      if (p.start < word.streamStart || p.end > word.streamEnd) continue;
      const localStart = p.start - word.streamStart;
      const localEnd = p.end - word.streamStart;
      if (localStart < 0 || localEnd > word.raw.length || localStart >= localEnd) continue;
      if (word.raw.slice(localStart, localEnd).toLowerCase() !== p.raw.toLowerCase()) continue;
      candidates.push({
        ...p,
        start: localStart,
        end: localEnd,
      });
    }

    if (candidates.length <= 1) return candidates;
    candidates.sort((a, b) => a.start - b.start || b.end - b.start - (a.end - a.start));
    const nonOverlapping: AiSpanPrior[] = [];
    let cursor = 0;
    for (const c of candidates) {
      if (c.start >= cursor) {
        nonOverlapping.push(c);
        cursor = c.end;
      }
    }
    return nonOverlapping;
  }

  decodeClause(tokens: ClauseToken[], options: DecodeOptions = {}): DecodedSegment[] {
    const prevTouchMode = this.activeTouchMode;
    const prevNeighborKey = this.activeNeighborKeyCorrection;
    this.activeTouchMode = options.touchMode ?? this.touchMode;
    this.activeNeighborKeyCorrection =
      options.enableNeighborKeyCorrection !== undefined
        ? Boolean(options.enableNeighborKeyCorrection)
        : this.explicitNeighborKeyCorrection !== undefined
          ? this.explicitNeighborKeyCorrection
          : options.touchMode !== undefined
            ? Boolean(options.touchMode)
            : this.touchMode;
    try {
      return this.decodeClauseInternal(tokens, options);
    } finally {
      this.activeTouchMode = prevTouchMode;
      this.activeNeighborKeyCorrection = prevNeighborKey;
    }
  }

  private decodeClauseInternal(tokens: ClauseToken[], options: DecodeOptions = {}): DecodedSegment[] {
    if (!tokens || tokens.length === 0) return [];

    const autoPunctuation = options.autoPunctuation ?? true;
    const preferEnglish = options.preferEnglish ?? false;
    const preferEnglishAfterSpace = options.preferEnglishAfterSpace ?? false;

    const wordItems: WordItem[] = [];
    const punctItems: PunctItem[] = [];
    let pendingSpace = false;
    let pendingSuppressedSpace = false;
    let streamOffset = 0;
    let lastNonEmptyTokenIndex = -1;
    for (let i = tokens.length - 1; i >= 0; i--) {
      if (tokens[i]?.raw) {
        lastNonEmptyTokenIndex = i;
        break;
      }
    }

    // Identify index of final token to detect live trailing typing
    const lastTokenIndex = tokens.length - 1;

    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (!tok.raw) continue;
      const tokStart = streamOffset;
      const tokEnd = tokStart + tok.raw.length;
      streamOffset = tokEnd;
      if (tok.kind === 'space') {
        if (tok.suppressSpace) {
          pendingSuppressedSpace = true;
        } else {
          pendingSpace = true;
          pendingSuppressedSpace = false;
        }
      } else if (tok.kind === 'word') {
        const GLUE_PUNCT = new Set(['-', '_', '/', ':']);
        const prevTok = i > 0 ? tokens[i - 1] : null;
        const nextTok = i + 1 < tokens.length ? tokens[i + 1] : null;
        const nextWordTok = i + 2 < tokens.length ? tokens[i + 2] : null;
        const spaceAfter = Boolean(
          i + 1 === lastTokenIndex && nextTok?.kind === 'space' && !nextTok.suppressSpace
        );
        const gluedToPunct =
          (prevTok?.kind === 'punct' && (GLUE_PUNCT.has(prevTok.raw) || prevTok.raw === '.')) ||
          (nextTok?.kind === 'punct' &&
            (GLUE_PUNCT.has(nextTok.raw) ||
              (nextTok.raw === '.' && nextWordTok?.kind === 'word')));
        wordItems.push({
          tokenIndex: i,
          raw: tok.raw,
          lower: tok.raw.toLowerCase(),
          spaceBefore: pendingSpace,
          ...(spaceAfter ? { spaceAfter: true } : {}),
          ...(pendingSuppressedSpace ? { suppressedSpaceBefore: true } : {}),
          isTrailing: !options.finalizeTrailing && i === lastTokenIndex,
          streamStart: tokStart,
          streamEnd: tokEnd,
          suppressScrapedRecase: (gluedToPunct || ((preferEnglish || Boolean(options.preferAsciiDotSuffix)) && i === 0)) && tok.raw === tok.raw.toLowerCase(),
        });
        pendingSpace = false;
        pendingSuppressedSpace = false;
      } else if (tok.kind === 'punct') {
        punctItems.push({
          tokenIndex: i,
          raw: tok.raw,
          spaceBefore: pendingSpace,
          streamStart: tokStart,
          streamEnd: tokEnd,
          punctUseZh: tok.punctUseZh,
          punctUncertain: tok.punctUncertain,
        });
        pendingSpace = false;
        pendingSuppressedSpace = false;
      }
    }

    if (wordItems.length > 0) {
      const firstWord = wordItems[0];
      if (
        firstWord.tokenIndex === 0 &&
        !firstWord.spaceBefore &&
        options.leftContext &&
        /^[A-Za-z]+$/.test(firstWord.raw)
      ) {
        const leftMatch = options.leftContext.match(/([A-Za-z]+)$/);
        if (leftMatch) {
          firstWord.leftGluedWord = leftMatch[1];
        }
      }
      const lastWord = wordItems[wordItems.length - 1];
      if (
        lastWord.tokenIndex === lastNonEmptyTokenIndex &&
        !lastWord.spaceAfter &&
        options.trailingContext &&
        /^[A-Za-z]+$/.test(lastWord.raw)
      ) {
        const rightMatch = options.trailingContext.match(/^([A-Za-z]+)/);
        if (rightMatch) {
          lastWord.rightGluedWord = rightMatch[1];
        }
      }
      for (const w of wordItems) {
        if ((w.leftGluedWord || w.rightGluedWord) && w.raw === w.lower) {
          w.suppressScrapedRecase = true;
        }
      }
    }

    const CODE_DECL_KEYWORDS = new Set([
      'const',
      'let',
      'var',
      'function',
      'interface',
      'struct',
      'enum',
      'import',
      'export',
      'typeof',
      'keyof',
      'def',
      'fn',
      'func',
    ]);

    // Build per-word hypotheses (first word inherits ASCII-glue `preferEnglish` or `preferEnglishAfterSpace`;
    // words immediately after a clause-initial code declaration keyword like `const re`, `let lo` also prefer English,
    // or immediately after intra-clause code glue punctuation `.`, `-`, `_`, `/` following an ASCII token,
    // except when the clause itself follows Chinese+Space like "这个 function 返回 null")
    const wordHypotheses: TokenHypothesis[][] = [];
    const clauseStartedUpperEn =
      wordItems.length > 0 && /^[A-Z]/.test(wordItems[0].raw);
    let allPrevWordsEn = true;
    for (let idx = 0; idx < wordItems.length; idx++) {
      const w = wordItems[idx];
      const afterCodeDecl =
        !preferEnglishAfterSpace &&
        idx === 1 &&
        w.spaceBefore &&
        CODE_DECL_KEYWORDS.has(wordItems[0].lower);
      const afterUpperStartedEn =
        clauseStartedUpperEn &&
        idx > 0 &&
        w.spaceBefore &&
        allPrevWordsEn &&
        w.lower !== 'he' &&
        this.isExactEnglishWord(w.lower);
      let afterIntraPunctGlue = false;
      let afterDotGlue = Boolean(idx === 0 && options.preferAsciiDotSuffix);
      if (idx > 0 && !w.spaceBefore && w.tokenIndex >= 2) {
        const prevPunct = tokens[w.tokenIndex - 1];
        const prevWordTok = tokens[w.tokenIndex - 2];
        if (
          prevWordTok?.kind === 'word' &&
          prevPunct?.kind === 'punct' &&
          (prevPunct.raw === '.' || prevPunct.raw === '-' || prevPunct.raw === '_' || prevPunct.raw === '/')
        ) {
          const prevBest = wordHypotheses[idx - 1].reduce((best, cur) =>
            cur.totalScore > best.totalScore ? cur : best
          );
          if (prevBest.lang !== 'zh') {
            afterIntraPunctGlue =
              prevPunct.raw === '.'
                ? !(
                    w.lower.length >= 4 &&
                    w.raw === w.lower &&
                    this.adapter.isCompleteSequence(w.lower) &&
                    !this.isExactEnglishWord(w.lower) &&
                    !this.isValidEnglishPrefix(w.lower)
                  )
                : true;
            if (afterIntraPunctGlue && prevPunct.raw === '.') {
              afterDotGlue = true;
            }
          }
        }
      }
      const wordPriors = this.resolveWordPriors(w, options.spanPriors);
      const hyps = this.buildTokenHypotheses(
        w,
        (preferEnglish && idx === 0) || afterCodeDecl || afterIntraPunctGlue,
        (preferEnglishAfterSpace && idx === 0) || afterUpperStartedEn,
        wordPriors,
        afterDotGlue
      );
      wordHypotheses.push(hyps);
      const bestHyp = hyps.reduce((best, cur) => (cur.totalScore > best.totalScore ? cur : best));
      if (bestHyp.lang !== 'en') {
        allPrevWordsEn = false;
      }
    }

    // Space-rhythm English signal: Chinese typing in VoidInput does not use Space between words.
    // When a clause has >= 2 completed space-separated words and EVERY completed word has a strong
    // English match, Spaces strongly signal English — even while the user is halfway through typing
    // the next English word (e.g. "I am not sure why this happ..."), preventing earlier short words
    // like "am" / "he" / "so" from flickering mid-sentence.
    const hasInterWordSpace = wordItems.some((w, idx) => idx > 0 && w.spaceBefore);
    const completedWordHyps =
      wordItems.length >= 3 && wordItems[wordItems.length - 1].isTrailing
        ? wordHypotheses.slice(0, -1)
        : wordHypotheses;
    const allStrongEnSpaced =
      !preferEnglishAfterSpace &&
      completedWordHyps.length >= 2 &&
      hasInterWordSpace &&
      completedWordHyps.every((hyps) => hyps.some((h) => h.lang === 'en' && h.strongEn));
    const prePriorAllStrongEnSpaced =
      !preferEnglishAfterSpace &&
      completedWordHyps.length >= 2 &&
      hasInterWordSpace &&
      completedWordHyps.every((hyps) =>
        hyps.some((h) => h.lang === 'en' && (h.prePriorStrongEn ?? h.strongEn))
      );

    // Clause-level Viterbi across wordItems
    const chosenHypotheses: TokenHypothesis[] = new Array(wordItems.length);
    const runnerUpEffectiveScores: number[] = new Array(wordItems.length).fill(-Infinity);
    const prePriorRunnerUpEffectiveScores: number[] = new Array(wordItems.length).fill(-Infinity);

    if (wordItems.length > 0) {
      const scores: number[][] = [];
      const backPtrs: number[][] = [];

      for (let t = 0; t < wordItems.length; t++) {
        const hyps = wordHypotheses[t];
        const curScores = new Array<number>(hyps.length).fill(-Infinity);
        const curPrev = new Array<number>(hyps.length).fill(-1);

        if (t === 0) {
          for (let h = 0; h < hyps.length; h++) {
            const startBias = preferEnglish
              ? this.transitionScore('en', hyps[h], wordItems[t].spaceBefore, allStrongEnSpaced)
              : 0;
            curScores[h] = hyps[h].totalScore + startBias;
          }
        } else {
          const prevHyps = wordHypotheses[t - 1];
          const prevScores = scores[t - 1];
          const hasSpaceBetween = wordItems[t].spaceBefore;
          for (let h = 0; h < hyps.length; h++) {
            for (let p = 0; p < prevHyps.length; p++) {
              const trans = this.transitionScore(
                prevHyps[p],
                hyps[h],
                hasSpaceBetween,
                allStrongEnSpaced
              );
              const candidate = prevScores[p] + trans + hyps[h].totalScore;
              if (candidate > curScores[h]) {
                curScores[h] = candidate;
                curPrev[h] = p;
              }
            }
          }
        }
        scores.push(curScores);
        backPtrs.push(curPrev);
      }

      // Backtrack optimal sequence
      let bestLast = 0;
      const lastScores = scores[wordItems.length - 1];
      for (let h = 1; h < lastScores.length; h++) {
        if (lastScores[h] > lastScores[bestLast]) {
          bestLast = h;
        }
      }

      const chosenIdx = new Array<number>(wordItems.length);
      let curIdx = bestLast;
      for (let t = wordItems.length - 1; t >= 0; t--) {
        chosenIdx[t] = curIdx;
        chosenHypotheses[t] = wordHypotheses[t][curIdx];
        curIdx = backPtrs[t][curIdx];
      }

      // Compute runner-up hypothesis score conditioned on selected neighbor states for accurate margin
      for (let t = 0; t < wordItems.length; t++) {
        const hyps = wordHypotheses[t];
        if (hyps.length <= 1) continue;
        const winIdx = chosenIdx[t];
        let bestOther = -Infinity;
        let bestPrePriorOther = -Infinity;
        for (let h = 0; h < hyps.length; h++) {
          if (h === winIdx) continue;
          let eff = hyps[h].totalScore - hyps[winIdx].totalScore;
          const hypPrePriorScore = hyps[h].prePriorTotalScore ?? hyps[h].totalScore;
          let prePriorTransDelta = 0;
          if (t > 0) {
            const leftSpace = wordItems[t].spaceBefore;
            eff +=
              this.transitionScore(chosenHypotheses[t - 1], hyps[h], leftSpace, allStrongEnSpaced) -
              this.transitionScore(chosenHypotheses[t - 1], hyps[winIdx], leftSpace, allStrongEnSpaced);
            prePriorTransDelta +=
              this.transitionScore(
                chosenHypotheses[t - 1],
                hyps[h],
                leftSpace,
                prePriorAllStrongEnSpaced,
                true
              ) -
              this.transitionScore(
                chosenHypotheses[t - 1],
                hyps[winIdx],
                leftSpace,
                prePriorAllStrongEnSpaced,
                true
              );
          }
          if (t + 1 < wordItems.length) {
            const rightSpace = wordItems[t + 1].spaceBefore;
            eff +=
              this.transitionScore(hyps[h], chosenHypotheses[t + 1], rightSpace, allStrongEnSpaced) -
              this.transitionScore(hyps[winIdx], chosenHypotheses[t + 1], rightSpace, allStrongEnSpaced);
            prePriorTransDelta +=
              this.transitionScore(
                hyps[h],
                chosenHypotheses[t + 1],
                rightSpace,
                prePriorAllStrongEnSpaced,
                true
              ) -
              this.transitionScore(
                hyps[winIdx],
                chosenHypotheses[t + 1],
                rightSpace,
                prePriorAllStrongEnSpaced,
                true
              );
          }
          const otherAbs = chosenHypotheses[t].totalScore + eff;
          if (otherAbs > bestOther) bestOther = otherAbs;
          const prePriorOtherAbs = hypPrePriorScore + prePriorTransDelta;
          if (prePriorOtherAbs > bestPrePriorOther) bestPrePriorOther = prePriorOtherAbs;
        }
        runnerUpEffectiveScores[t] = bestOther;
        prePriorRunnerUpEffectiveScores[t] = bestPrePriorOther;
      }
    }

    // Check if clause has any Chinese segment (determines punctuation localization)
    const hasZh = chosenHypotheses.some((h) => h.segments.some((s) => s.lang === 'zh'));

    // Merge word and punct items back into token order
    const decoded: DecodedSegment[] = [];
    const gluedPromoteRawSegIds = new Set<string>();
    let wPtr = 0;
    let pPtr = 0;
    let segCounter = 0;

    while (wPtr < wordItems.length || pPtr < punctItems.length) {
      const nextWordIdx = wPtr < wordItems.length ? wordItems[wPtr].tokenIndex : Infinity;
      const nextPunctIdx = pPtr < punctItems.length ? punctItems[pPtr].tokenIndex : Infinity;

      if (nextWordIdx < nextPunctIdx) {
        const wordItem = wordItems[wPtr];
        const chosen = chosenHypotheses[wPtr];
        const allHyps = wordHypotheses[wPtr];
        const runnerUpScore = runnerUpEffectiveScores[wPtr];
        const prePriorRunnerUpScore = prePriorRunnerUpEffectiveScores[wPtr];
        const isGluedAlphaWord = Boolean(
          chosen.segments.length === 1 &&
            (wordItem.leftGluedWord || wordItem.rightGluedWord) &&
            /^[A-Za-z]+$/.test(wordItem.raw)
        );
        let gluedUncertainEligible = false;
        if (isGluedAlphaWord) {
          const leftRawGlue = wordItem.leftGluedWord ?? '';
          const rightRawGlue = wordItem.rightGluedWord ?? '';
          const leftBoundary = this.resolveGluedAsciiBoundary(
            leftRawGlue,
            rightRawGlue.length > 0,
            wordItem.raw
          );
          const combinedEntry = this.isGluedCombinedExactWord(
            `${leftRawGlue.toLowerCase()}${wordItem.lower}${rightRawGlue.toLowerCase()}`
          );
          const hasStandaloneAllCapsLeft =
            rightRawGlue.length === 0 &&
            wordItem.raw === wordItem.lower &&
            ((leftRawGlue.length >= 2 && /^[A-Z]+$/.test(leftRawGlue)) ||
              leftRawGlue === 'I' ||
              leftRawGlue === 'A');
          gluedUncertainEligible =
            !hasStandaloneAllCapsLeft &&
            (!leftBoundary.isStandalone || rightRawGlue.length > 0 || Boolean(combinedEntry));
        }

        let localRawOff = 0;
        for (let sIdx = 0; sIdx < chosen.segments.length; sIdx++) {
          const seg = chosen.segments[sIdx];
          const segStreamStart = wordItem.streamStart + localRawOff;
          const segStreamEnd = segStreamStart + seg.raw.length;
          localRawOff += seg.raw.length;
          const segLower = seg.raw.toLowerCase();
          const homo = getBilingualHomographForScheme(seg.raw, this.pinyinScheme);
          const isExplicitUpperEn = seg.lang === 'en' && /[A-Z]/.test(seg.raw);

          let margin = seg.score - seg.secondScore;
          const crossMargin =
            chosen.segments.length === 1 && runnerUpScore > -Infinity
              ? chosen.totalScore - runnerUpScore
              : Infinity;
          if (crossMargin < margin) {
            margin = crossMargin;
          }

          const prePriorChosenScore = chosen.prePriorTotalScore ?? chosen.totalScore;
          const prePriorCrossMargin =
            chosen.segments.length === 1 && prePriorRunnerUpScore > -Infinity
              ? prePriorChosenScore - prePriorRunnerUpScore
              : Infinity;
          const prePriorStrongEn = chosen.prePriorStrongEn ?? chosen.strongEn;

          const isExplicitPostSpaceEn =
            preferEnglishAfterSpace &&
            wPtr === 0 &&
            chosen.segments.length === 1 &&
            chosen.lang === 'en' &&
            !homo &&
            segLower.length >= 3;

          const skipLosingCjkCrossAlts =
            !chosen.keepCjkCrossAlts &&
            chosen.segments.length === 1 &&
            prePriorStrongEn &&
            seg.lang === 'en' &&
            !homo &&
            (prePriorCrossMargin >= MARGIN_UNCERTAIN_THRESHOLD || isExplicitUpperEn);

          const crossAlts: string[] = [];
          if (chosen.segments.length === 1) {
            for (const hyp of allHyps) {
              if (hyp === chosen) continue;
              // Do not promote weak non-dictionary raw English fallbacks into top cross-alternatives;
              // `ensureRawFallback` already appends `seg.raw` at the tail for manual Ctrl+Space selection.
              if (hyp.lang === 'en' && !hyp.strongEn && hyp.totalScore < -7.0 && !gluedUncertainEligible) {
                continue;
              }
              // Do not pollute strong English words with incomplete "zh + trailing raw char" hybrids (e.g. "提么欧t")
              if (chosen.strongEn && hyp.segments.some((s) => s.lang === 'raw')) continue;
              for (const t of hyp.topTexts) {
                if (skipLosingCjkCrossAlts && /[\u4e00-\u9fff]/.test(t)) continue;
                crossAlts.push(t);
              }
            }
          }

          const mergedAlts =
            gluedUncertainEligible && seg.lang === 'zh'
              ? [
                  seg.text,
                  seg.raw,
                  ...seg.alternatives.slice(0, 2),
                  ...crossAlts,
                  ...(homo ? [homo.en, ...homo.zh] : []),
                  ...seg.alternatives.slice(2),
                ]
              : [
                  ...seg.alternatives.slice(0, 2),
                  ...crossAlts,
                  ...(homo ? [homo.en, ...homo.zh] : []),
                  ...seg.alternatives.slice(2),
                ];

          const prior = seg.prior;
          const probOnlyPrior = !prior
            ? options.spanPriors?.find(
                (p) =>
                  p.probsOnly &&
                  p.lang !== 'punct' &&
                  p.start === segStreamStart &&
                  p.end === segStreamEnd &&
                  p.raw.toLowerCase() === segLower &&
                  Boolean(p.aiCandidateProbs)
              )
            : undefined;
          const inheritedProbs = prior?.aiCandidateProbs ?? probOnlyPrior?.aiCandidateProbs;
          const rawFinalAlts = ensureRawFallback(mergedAlts, seg.raw);
          const isAtRawTail =
            rawFinalAlts.length >= 2 && rawFinalAlts[rawFinalAlts.length - 1] === seg.raw;
          const keepZhRawTail =
            isAtRawTail &&
            seg.lang === 'zh' &&
            !homo &&
            !gluedUncertainEligible &&
            seg.raw === segLower
              ? seg.raw
              : undefined;
          const cleanInheritedProbs = inheritedProbs
            ? sanitizeCandidateProbs(inheritedProbs, rawFinalAlts)
            : undefined;
          const finalAlts = cleanInheritedProbs
            ? sortAlternativesByAiProbs(rawFinalAlts, seg.text, cleanInheritedProbs, keepZhRawTail)
            : rawFinalAlts;
          const finalSelectedIndex = Math.max(0, finalAlts.indexOf(seg.text));
          const isPureEnglishSentence =
            allStrongEnSpaced &&
            !hasZh &&
            chosenHypotheses.length >= 4 &&
            chosenHypotheses.every((h) => h.lang === 'en');
          const isOneDropSeg = Boolean(seg.isOneDrop || prior?.isOneDrop);
          const resolvedCanonicalRaw = seg.canonicalRaw ?? prior?.canonicalRaw;
          const intraMargin = seg.score - seg.secondScore;
          const lostValidMixedToRaw =
            Boolean(chosen.isRawFallback) &&
            !chosen.strongEn &&
            allHyps.some((h) => h !== chosen && h.segments.some((s) => s.lang === 'zh'));
          const forceGluedUncertain =
            !prior &&
            finalAlts.length > 1 &&
            (Boolean(chosen.forceUncertainOnGlue) || (seg.lang === 'zh' && gluedUncertainEligible));
          const isUncertain = prior
            ? prior.uncertain !== undefined
              ? prior.uncertain && finalAlts.length > 1
              : !(
                  prior.pass2Verified &&
                  (prior.confidence ?? 0) >= AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD
                )
            : isOneDropSeg || lostValidMixedToRaw || forceGluedUncertain
              ? true
              : (isExplicitUpperEn || isExplicitPostSpaceEn) && chosen.strongEn
                ? false
                : isPureEnglishSentence && seg.lang === 'en' && chosen.strongEn
                  ? intraMargin < MARGIN_UNCERTAIN_THRESHOLD
                  : margin < MARGIN_UNCERTAIN_THRESHOLD || Boolean(homo);

          const dictCode = resolvedCanonicalRaw?.toLowerCase() ?? segLower;
          const dictInfo =
            seg.lang === 'zh' ? this.getVerifiedDictPhraseInfo(dictCode, seg.text) : {};
          const segId = `seg-${segCounter++}`;
          if (seg.lang === 'zh' && gluedUncertainEligible) {
            gluedPromoteRawSegIds.add(segId);
          }
          decoded.push({
            id: segId,
            raw: seg.raw,
            text: seg.text,
            lang: seg.lang,
            alternatives: finalAlts,
            selectedIndex: finalSelectedIndex,
            confidence: clampConfidence(Math.max(0, margin)),
            uncertain: isUncertain,
            userLocked: false,
            spaceBefore: seg.spaceBefore,
            ...(sIdx === 0 && wordItems[wPtr].suppressedSpaceBefore
              ? { suppressedSpaceBefore: true }
              : {}),
            ...dictInfo,
            ...(isOneDropSeg ? { isOneDrop: true } : {}),
            ...(resolvedCanonicalRaw ? { canonicalRaw: resolvedCanonicalRaw } : {}),
            ...(seg.syllables ? { syllables: seg.syllables } : {}),
            ...(seg.oneDropWindow ? { oneDropWindow: seg.oneDropWindow } : {}),
            ...(prior
              ? {
                  patched: true,
                  aiResolved: true,
                  aiConfidence: prior.confidence,
                  aiPass2Verified: prior.pass2Verified,
                  aiHadRightContext: prior.hadRightContext,
                  ...(prior.rightContextLen !== undefined
                    ? { aiRightContextLen: prior.rightContextLen }
                    : {}),
                  ...(cleanInheritedProbs ? { aiCandidateProbs: cleanInheritedProbs } : {}),
                }
              : cleanInheritedProbs
                ? { aiCandidateProbs: cleanInheritedProbs }
                : {}),
          });
        }
        wPtr++;
      } else {
        const pItem = punctItems[pPtr];
        const punctPrior = options.spanPriors?.find(
          (p) =>
            !p.probsOnly &&
            p.lang === 'punct' &&
            p.start === pItem.streamStart &&
            p.end === pItem.streamEnd &&
            p.raw === pItem.raw
        );
        const punctProbPrior = !punctPrior
          ? options.spanPriors?.find(
              (p) =>
                p.probsOnly &&
                p.lang === 'punct' &&
                p.start === pItem.streamStart &&
                p.end === pItem.streamEnd &&
                p.raw === pItem.raw &&
                Boolean(p.aiCandidateProbs)
            )
          : undefined;
        const mapped = CHINESE_PUNCTUATION_MAP[pItem.raw];
        const revAscii = ZH_TO_ASCII_PUNCTUATION_MAP[pItem.raw];
        let text: string;
        let uncertain = false;

        if (punctPrior) {
          text = punctPrior.text;
          uncertain = false;
        } else if (pItem.punctUseZh !== undefined) {
          const useZhPunct = autoPunctuation && pItem.punctUseZh && Boolean(mapped);
          text = useZhPunct && mapped ? mapped : pItem.raw;
          uncertain = Boolean(pItem.punctUncertain) && Boolean(mapped);
        } else {
          // Keep ASCII dot/colon when glued between Latin/numeric tokens (e.g. "Next.js", "v1.0", "12:30")
          const prevToken = pItem.tokenIndex > 0 ? tokens[pItem.tokenIndex - 1] : null;
          const nextToken =
            pItem.tokenIndex + 1 < tokens.length ? tokens[pItem.tokenIndex + 1] : null;
          const prevDecodedLang = wPtr > 0 ? chosenHypotheses[wPtr - 1]?.lang : null;
          const nextDecodedLang =
            wPtr < chosenHypotheses.length ? chosenHypotheses[wPtr]?.lang : null;
          const isGluedAscii =
            (pItem.raw === '.' || pItem.raw === ':') &&
            !pItem.spaceBefore &&
            prevToken?.kind === 'word' &&
            nextToken?.kind === 'word' &&
            prevDecodedLang !== 'zh' &&
            nextDecodedLang !== 'zh' &&
            /^[a-z0-9]+$/i.test(prevToken.raw) &&
            /^[a-z0-9]+$/i.test(nextToken.raw);

          const useZhPunct = autoPunctuation && hasZh && Boolean(mapped) && !isGluedAscii;
          text = useZhPunct && mapped ? mapped : pItem.raw;
        }

        const rawPunctAlts = mapped
          ? text === mapped
            ? [mapped, pItem.raw]
            : [pItem.raw, mapped]
          : revAscii
            ? text === revAscii
              ? [revAscii, pItem.raw]
              : [pItem.raw, revAscii]
            : [pItem.raw];
        const rawPunctProbs = punctPrior?.aiCandidateProbs ?? punctProbPrior?.aiCandidateProbs;
        const cleanPunctProbs = rawPunctProbs
          ? sanitizeCandidateProbs(rawPunctProbs, rawPunctAlts)
          : undefined;
        const punctAlts = cleanPunctProbs
          ? sortAlternativesByAiProbs(rawPunctAlts, text, cleanPunctProbs)
          : rawPunctAlts;

        decoded.push({
          id: `seg-${segCounter++}`,
          raw: pItem.raw,
          text,
          lang: 'punct',
          alternatives: punctAlts,
          selectedIndex: Math.max(0, punctAlts.indexOf(text)),
          confidence: 0.99,
          uncertain,
          userLocked: false,
          spaceBefore: pItem.spaceBefore,
          ...(punctPrior
            ? {
                patched: true,
                aiResolved: true,
                aiConfidence: punctPrior.confidence,
                aiPass2Verified: punctPrior.pass2Verified,
                aiHadRightContext: punctPrior.hadRightContext,
                ...(punctPrior.rightContextLen !== undefined
                  ? { aiRightContextLen: punctPrior.rightContextLen }
                  : {}),
                ...(cleanPunctProbs ? { aiCandidateProbs: cleanPunctProbs } : {}),
              }
            : cleanPunctProbs
              ? { aiCandidateProbs: cleanPunctProbs }
              : {}),
        });
        pPtr++;
      }
    }

    // Neighbor-promoted 1-char alternative widening (covers top 16 + rare bigram/phrase chars like 剪/枝/截)
    for (let i = 0; i < decoded.length; i++) {
      const seg = decoded[i];
      const rl = (seg.isOneDrop && seg.canonicalRaw ? seg.canonicalRaw : seg.raw).toLowerCase();
      if (seg.lang !== 'zh' || !this.adapter.isValidPair(rl)) continue;
      const leftSeg = i > 0 && !seg.spaceBefore && decoded[i - 1].lang === 'zh' ? decoded[i - 1] : undefined;
      const rightSeg =
        i + 1 < decoded.length && !decoded[i + 1].spaceBefore && decoded[i + 1].lang === 'zh'
          ? decoded[i + 1]
          : undefined;
      const prefix = seg.alternatives.filter((a) => a !== seg.raw && a !== seg.text).slice(0, 6);
      const promotedAlts = this.buildPromoted1CharAlts(
        rl,
        seg.text,
        {
          leftRaw: leftSeg?.canonicalRaw ?? leftSeg?.raw,
          leftText: leftSeg?.text,
          rightRaw: rightSeg?.canonicalRaw ?? rightSeg?.raw,
          rightText: rightSeg?.text,
        },
        prefix,
        16
      );
      seg.alternatives = gluedPromoteRawSegIds.has(seg.id)
        ? dedupeStrings([seg.text, seg.raw, ...promotedAlts], 17)
        : ensureRawFallback(promotedAlts, seg.raw);
      if (seg.aiCandidateProbs) {
        const isAtRawTail =
          seg.alternatives.length >= 2 && seg.alternatives[seg.alternatives.length - 1] === seg.raw;
        const keepRawTail =
          isAtRawTail &&
          !gluedPromoteRawSegIds.has(seg.id) &&
          !isBilingualHomographRaw(seg.raw, this.pinyinScheme) &&
          seg.raw === seg.raw.toLowerCase()
            ? seg.raw
            : undefined;
        seg.alternatives = sortAlternativesByAiProbs(
          seg.alternatives,
          seg.text,
          seg.aiCandidateProbs,
          keepRawTail
        );
        seg.selectedIndex = Math.max(0, seg.alternatives.indexOf(seg.text));
      }
    }

    // General 1-key QWERTY neighbor CJK candidate injection for OpenJev & Honeycomb (touchscreen / neighbor-key mode only):
    // Whenever a 2-letter lowercase illegal Shuangpin pair (e.g. "ms", "je", "fe", "oe", "bs")
    // is glued directly after Chinese with NO space/digit and is not a tech acronym, attach its
    // 1-key QWERTY neighbor valid-Shuangpin Chinese characters ranked by corpus freq + bigram and
    // mark uncertain so OpenJev decides semantically instead of dropping the slot!
    if (this.activeNeighborKeyCorrection && !this.isQuanpin) {
      const SKIP_SHORT_ACRONYMS = new Set([
        'ui', 'ai', 'pr', 'go', 'js', 'ts', 'db', 'os', 'io', 'ip', 'id', 'ok', 'ci', 'cd',
      ]);
      const leftCtxZhMatch =
        !preferEnglish && !preferEnglishAfterSpace && options.leftContext
          ? options.leftContext.match(/[\u4e00-\u9fff]{1,2}$/)
          : null;
      for (let i = 0; i < decoded.length; i++) {
        const seg = decoded[i];
        if (seg.userLocked || (seg.lang !== 'en' && seg.lang !== 'raw')) continue;
        if (seg.spaceBefore || seg.raw.length !== 2) continue;
        const rawLower = seg.raw.toLowerCase();
        if (seg.raw !== rawLower || SKIP_SHORT_ACRONYMS.has(rawLower)) continue;
        if (this.adapter.isValidPair(rawLower)) continue;

        let prevZhText = '';
        if (i > 0 && decoded[i - 1].lang === 'zh') {
          prevZhText = decoded[i - 1].text;
        } else if (i === 0 && leftCtxZhMatch) {
          prevZhText = leftCtxZhMatch[0];
        }
        if (!prevZhText) continue;

        const prevZhTail = prevZhText.slice(-1);
        const scoredNeighbors = new Map<string, number>();
        for (const subIdx of [0, 1] as const) {
          const origCh = rawLower[subIdx];
          for (const nb of getQwertyAdjacentKeys(origCh)) {
            if (!this.adapter.isValidCodeChar(nb)) continue;
            const neighborPair = subIdx === 0 ? nb + rawLower[1] : rawLower[0] + nb;
            if (!this.adapter.isValidPair(neighborPair)) continue;
            const cands = this.getZhCharCandidates(neighborPair);
            for (let ci = 0; ci < Math.min(2, cands.length); ci++) {
              const c = cands[ci];
              if (c.score < 9.5) continue;
              const rank =
                c.score +
                (ci === 0 ? 0.6 : 0) +
                scoreChineseBigram(prevZhText, c.text) * 2.2 +
                (prevZhText.length > 1 ? scoreChineseBigram(prevZhTail, c.text) * 1.2 : 0);
              const existing = scoredNeighbors.get(c.text);
              if (existing === undefined || rank > existing) {
                scoredNeighbors.set(c.text, rank);
              }
            }
          }
        }
        if (scoredNeighbors.size > 0) {
          // Fit up to 7 CJK candidates alongside seg.text (total 8 = mobile OpenJev fast-profile cap)
          const topZhChars = Array.from(scoredNeighbors.entries())
            .sort((a, b) => b[1] - a[1])
            .slice(0, 7)
            .map(([ch]) => ch);
          const merged = dedupeStrings([seg.text, ...seg.alternatives, ...topZhChars], 12);
          if (merged.length > seg.alternatives.length || topZhChars.some((ch) => !seg.alternatives.includes(ch))) {
            seg.alternatives = merged;
            seg.uncertain = true;
          }
        }
      }
    }

    return decoded;
  }

  /**
   * Build a rich, deduplicated list of vertical candidate options mixing:
   * 1. Direct phrase / word / bilingual alternatives for `segments[segIndex]`
   * 2. Cross-boundary multi-char phrases combining adjacent Chinese segments
   * 3. Single-char in-place splice candidates for the character under/before the caret
   * 4. Raw keystroke fallback as the escape hatch at the bottom
   */
  getMixedCandidatesForClause(
    segments: DecodedSegment[],
    segIndex: number,
    charOffsetInSeg = 0
  ): ReselectOption[] {
    const seg = segments[segIndex];
    if (!seg) return [];

    const options: ReselectOption[] = [];
    const seen = new Set<string>();

    const pushOpt = (opt: ReselectOption): void => {
      const key = `${opt.startSegIndex}:${opt.endSegIndex}:${opt.replacementText}`;
      if (!opt.replacementText || seen.has(key)) return;
      seen.add(key);
      options.push(opt);
    };

    const rawLower = seg.raw.toLowerCase();
    const isZh = seg.lang === 'zh';
    const segChars = [...seg.text];

    const classifyKind = (text: string): ReselectOption['kind'] => {
      if (text === seg.raw && seg.lang !== 'en') return 'raw';
      if (/^[A-Za-z0-9_.-]+$/.test(text)) return 'en';
      return [...text].length >= 2 ? 'phrase' : 'char';
    };

    // 0. Always put current text first
    pushOpt({
      text: seg.text,
      replacementText: seg.text,
      startSegIndex: segIndex,
      endSegIndex: segIndex,
      raw: seg.raw,
      kind: classifyKind(seg.text),
      learnRaw: seg.raw,
      learnText: seg.text,
    });

    // 1. Collect direct phrase / char / bilingual alternatives for this segment
    const directTexts: string[] = [];
    for (const alt of seg.alternatives) {
      if (alt && alt !== seg.text && alt !== seg.raw) {
        directTexts.push(alt);
      }
    }
    if (isZh && rawLower.length === 2) {
      for (const c of this.getZhCharCandidates(rawLower)) {
        if (!directTexts.includes(c.text) && c.text !== seg.text) {
          directTexts.push(c.text);
        }
      }
    } else if (isZh && rawLower.length >= 4 && rawLower.length % 2 === 0) {
      for (const p of this.getZhPhraseCandidates(rawLower)) {
        if (!directTexts.includes(p.text) && p.text !== seg.text) {
          directTexts.push(p.text);
        }
      }
    }

    // 2. Collect cross-boundary phrase options (when caret is on a single char or short zh segment)
    const crossPhraseOpts: ReselectOption[] = [];
    const tryCrossSpan = (startIdx: number, endIdx: number): void => {
      if (startIdx < 0 || endIdx >= segments.length || startIdx >= endIdx) return;
      let combinedRaw = '';
      for (let i = startIdx; i <= endIdx; i++) {
        const s = segments[i];
        if (!s || s.lang !== 'zh' || /[A-Z]/.test(s.raw) || !this.adapter.isCodeString(s.raw.toLowerCase())) return;
        combinedRaw += s.raw;
      }
      const lower = combinedRaw.toLowerCase();
      if (lower.length < 4 || lower.length > 8 || lower.length % 2 !== 0) return;
      const cands = this.getZhPhraseCandidates(lower);
      for (const c of cands) {
        crossPhraseOpts.push({
          text: c.text,
          replacementText: c.text,
          startSegIndex: startIdx,
          endSegIndex: endIdx,
          raw: combinedRaw,
          kind: 'phrase',
          learnRaw: combinedRaw,
          learnText: c.text,
          detail: '合并词组',
        });
      }
    };

    if (isZh) {
      tryCrossSpan(segIndex, segIndex + 1);
      tryCrossSpan(segIndex - 1, segIndex);
      tryCrossSpan(segIndex - 1, segIndex + 1);
    }

    // 3. Collect ALL single-char splice options when editing inside/at end of a multi-char zh segment
    const charSpliceOpts: ReselectOption[] = [];
    if (isZh && segChars.length >= 2 && seg.raw.length === segChars.length * 2) {
      const chIdx =
        charOffsetInSeg > 0
          ? Math.min(charOffsetInSeg - 1, segChars.length - 1)
          : 0;
      const syl = rawLower.slice(chIdx * 2, chIdx * 2 + 2);
      const charCands = this.getZhCharCandidates(syl);
      const prefix = segChars.slice(0, chIdx).join('');
      const suffix = segChars.slice(chIdx + 1).join('');
      for (const c of charCands) {
        if (c.text === segChars[chIdx]) continue;
        const spliced = `${prefix}${c.text}${suffix}`;
        charSpliceOpts.push({
          text: spliced,
          replacementText: spliced,
          startSegIndex: segIndex,
          endSegIndex: segIndex,
          raw: seg.raw,
          kind: 'char',
          learnRaw: seg.raw,
          learnText: spliced,
          detail: `改「${segChars[chIdx]}→${c.text}」`,
        });
      }
    }

    // 4. Interleave direct alternatives, cross-boundary phrases, and single-char splices cleanly (no truncation!)
    for (const t of directTexts.slice(0, 3)) {
      pushOpt({
        text: t,
        replacementText: t,
        startSegIndex: segIndex,
        endSegIndex: segIndex,
        raw: seg.raw,
        kind: classifyKind(t),
        learnRaw: seg.raw,
        learnText: t,
      });
    }
    for (const opt of crossPhraseOpts.slice(0, 3)) {
      pushOpt(opt);
    }
    for (const opt of charSpliceOpts.slice(0, 4)) {
      pushOpt(opt);
    }
    for (const t of directTexts.slice(3)) {
      pushOpt({
        text: t,
        replacementText: t,
        startSegIndex: segIndex,
        endSegIndex: segIndex,
        raw: seg.raw,
        kind: classifyKind(t),
        learnRaw: seg.raw,
        learnText: t,
      });
    }
    for (const opt of crossPhraseOpts.slice(3)) {
      pushOpt(opt);
    }
    for (const opt of charSpliceOpts.slice(4)) {
      pushOpt(opt);
    }

    // 5. Escape hatch: raw keystroke string at the bottom
    if (seg.raw && seg.raw !== seg.text) {
      pushOpt({
        text: seg.raw,
        replacementText: seg.raw,
        startSegIndex: segIndex,
        endSegIndex: segIndex,
        raw: seg.raw,
        kind: 'raw',
        learnRaw: seg.raw,
        learnText: seg.raw,
      });
    }

    return options;
  }

  /**
   * Constrained Viterbi solver over a contiguous Chinese Xiaohe run (`syls`):
   * - EVERY index in `pinnedMap` (both previously user-selected characters AND the newly chosen
   *   `pinIdx -> pinChar`) is enforced as a HARD constraint — once the user manually chooses a
   *   character, editing ANY other character before or after it can NEVER alter that pinned character!
   * - Unpinned syllables inside `[freeStart, freeEnd)` re-decode freely so e.g. `泰达` (`tdda`) +
   *   pinning `太` at 0 automatically snaps unpinned `达` -> `大` (`太大`), and pinning `大` at 1
   *   automatically snaps unpinned `泰` -> `太` (`太大`)!
   * - Unpinned syllables outside `[freeStart, freeEnd)` receive a gentle stability bonus to avoid
   *   jitter unless a stronger multi-char phrase or bigram explicitly upgrades them.
   */
  private solveConstrainedChineseRun(
    syls: string[],
    pinIdx: number,
    pinChar: string,
    curChars: string[],
    freeStart: number,
    freeEnd: number,
    pinnedMap?: ReadonlyMap<number, string>
  ): { text: string; score: number } {
    const n = syls.length;
    const hardPins = new Map<number, string>();
    if (pinnedMap) {
      for (const [idx, ch] of pinnedMap) {
        if (idx >= 0 && idx < n && ch) {
          hardPins.set(idx, ch);
        }
      }
    }
    hardPins.set(pinIdx, pinChar);

    interface Node {
      score: number;
      prevPos: number;
      text: string;
    }
    const dp: Array<Node | null> = new Array(n + 1).fill(null);
    dp[0] = { score: 0, prevPos: -1, text: '' };

    const STAY_BONUS = 0.85;
    const PINNED_PHRASE_COHESION = 1.4;

    for (let pos = 0; pos < n; pos++) {
      const prev = dp[pos];
      if (!prev) continue;

      const maxEdge = Math.min(4, n - pos);
      for (let edgeLen = 1; edgeLen <= maxEdge; edgeLen++) {
        const end = pos + edgeLen;
        const includesActivePin = pinIdx >= pos && pinIdx < end;
        const subRaw = syls.slice(pos, end).join('');

        if (edgeLen === 1) {
          const cands: Array<{ text: string; score: number }> = [];
          const allChars = this.getZhCharCandidates(subRaw);
          const hardPinChar = hardPins.get(pos);
          if (hardPinChar !== undefined) {
            const matched = allChars.find((c) => c.text === hardPinChar);
            cands.push({ text: hardPinChar, score: matched ? matched.score : 8.0 });
          } else {
            const top = allChars.slice(0, 6);
            const isFree = pos >= freeStart && pos < freeEnd;
            for (const c of top) {
              const stay = !isFree && c.text === curChars[pos] ? STAY_BONUS : 0;
              cands.push({ text: c.text, score: c.score + stay });
            }
            if (!cands.some((c) => c.text === curChars[pos]) && curChars[pos]) {
              cands.push({ text: curChars[pos], score: 7.5 + (isFree ? 0 : STAY_BONUS) });
            }
          }

          for (const c of cands) {
            const bigram =
              prev.text
                ? scoreChineseBigram(prev.text, c.text) +
                  this.userLexicon.getBigramBoost(prev.text, subRaw, c.text)
                : 0;
            const joinPen = pos > 0 ? -0.6 : 0;
            const nextScore = prev.score + (c.score - CHAR_BASELINE) + joinPen + bigram;
            const existing = dp[end];
            if (!existing || nextScore > existing.score) {
              dp[end] = { score: nextScore, prevPos: pos, text: c.text };
            }
          }
        } else {
          const phrases = this.getZhPhraseCandidates(subRaw);
          if (phrases.length === 0) continue;
          let tried = 0;
          for (const p of phrases) {
            const chars = [...p.text];
            if (chars.length !== edgeLen) continue;

            // Enforce EVERY hard pin inside [pos, end)
            let pinConflict = false;
            let includesAnyPin = false;
            for (let k = 0; k < edgeLen; k++) {
              const required = hardPins.get(pos + k);
              if (required !== undefined) {
                includesAnyPin = true;
                if (chars[k] !== required) {
                  pinConflict = true;
                  break;
                }
              }
            }
            if (pinConflict) continue;

            const bigram =
              prev.text
                ? scoreChineseBigram(prev.text, p.text) +
                  this.userLexicon.getBigramBoost(prev.text, subRaw, p.text)
                : 0;
            const bonus =
              (edgeLen - 2) * MULTI_CHAR_BONUS +
              (includesActivePin || includesAnyPin ? PINNED_PHRASE_COHESION : 0);
            // Gentle stay bonus if this entire neighbor phrase is unchanged outside the free segment
            let allUnchangedOutside = !includesActivePin;
            if (allUnchangedOutside) {
              for (let k = 0; k < edgeLen; k++) {
                if ((pos + k >= freeStart && pos + k < freeEnd) || chars[k] !== curChars[pos + k]) {
                  allUnchangedOutside = false;
                  break;
                }
              }
            }
            const nextScore =
              prev.score +
              (p.score - PHRASE_BASELINE) +
              bonus +
              (allUnchangedOutside ? STAY_BONUS : 0) +
              bigram;
            const existing = dp[end];
            if (!existing || nextScore > existing.score) {
              dp[end] = { score: nextScore, prevPos: pos, text: p.text };
            }
            if (++tried >= 4) break;
          }
        }
      }
    }

    const endNode = dp[n];
    if (!endNode) {
      const fallback = [...curChars];
      for (const [idx, ch] of hardPins) {
        if (idx >= 0 && idx < fallback.length) {
          fallback[idx] = ch;
        }
      }
      return { text: fallback.join(''), score: -999 };
    }

    const parts: string[] = [];
    let cursor = n;
    while (cursor > 0) {
      const node = dp[cursor];
      if (!node || node.prevPos < 0) break;
      parts.push(node.text);
      cursor = node.prevPos;
    }
    parts.reverse();
    return { text: parts.join(''), score: endNode.score };
  }

  /**
   * Build Slot-Machine (老虎机) reel candidates anchored directly to the targeted unit:
   * - **Chinese (`targetMode = 'char'`)**: Targets ONLY the 1 Chinese character at
   *   `charOffsetInSeg` (when `preferRight` is true) or `charOffsetInSeg - 1` (when false)!
   *   Upper Wing (`↑`) offers English/raw escape options; Center is that 1 character;
   *   Lower Wing (`↓`) lists EVERY single-char candidate for that syllable (unlimited!), and each
   *   candidate dynamically re-decodes its unpinned neighborhood via `solveConstrainedChineseRun`
   *   while strictly preserving EVERY previously manually-pinned character.
   * - **English / raw (`targetMode = 'word'`)**: Upper Wing (`↑`) offers raw/spell/case options;
   *   Center is the current word; Lower Wing (`↓`) offers all Chinese decodings.
   */
  getSlotMachineCandidatesForClause(
    segments: DecodedSegment[],
    segIndex: number,
    charOffsetInSeg = 0,
    tokenSpan?: TokenSpanInfo,
    opts?: { preferRight?: boolean }
  ): SlotMachineCandidates {
    const seg = segments[segIndex];
    if (!seg) {
      return {
        options: [],
        centerIndex: 0,
        enCount: 0,
        zhCount: 0,
        targetMode: 'word',
        targetRaw: '',
      };
    }

    const aiProbs = seg.aiCandidateProbs;
    const rankByAiProbs = (
      optsList: ReselectOption[],
      singleSegOnly = false,
      keepFirstFixed = false
    ): ReselectOption[] => {
      if (!aiProbs || optsList.length <= 1) return optsList;
      const eligibleIndices: number[] = [];
      const eligibleItems: Array<{ opt: ReselectOption; origIdx: number; aiProb?: number }> = [];
      optsList.forEach((opt, origIdx) => {
        if (keepFirstFixed && origIdx === 0) return;
        const eligible =
          !singleSegOnly || (opt.startSegIndex === segIndex && opt.endSegIndex === segIndex);
        if (!eligible) return;
        const p = aiProbs[opt.text] ?? aiProbs[opt.replacementText];
        const aiProb = typeof p === 'number' && Number.isFinite(p) ? p : undefined;
        eligibleIndices.push(origIdx);
        eligibleItems.push({ opt, origIdx, aiProb });
      });
      if (eligibleItems.length <= 1 || !eligibleItems.some((item) => item.aiProb !== undefined)) {
        return optsList;
      }
      eligibleItems.sort((a, b) => {
        const aHas = a.aiProb !== undefined ? 1 : 0;
        const bHas = b.aiProb !== undefined ? 1 : 0;
        if (aHas !== bHas) return bHas - aHas;
        if (a.aiProb !== undefined && b.aiProb !== undefined && a.aiProb !== b.aiProb) {
          return b.aiProb - a.aiProb;
        }
        return a.origIdx - b.origIdx;
      });
      const out = [...optsList];
      eligibleIndices.forEach((targetIdx, k) => {
        out[targetIdx] = eligibleItems[k].opt;
      });
      return out;
    };

    // Mode P: Punctuation toggle (`。 <-> .`, `， <-> ,`, etc.) — half-width in ↑ upperWing, full-width in ↓ lowerWing
    if (seg.lang === 'punct') {
      const asciiForm =
        ZH_TO_ASCII_PUNCTUATION_MAP[seg.text] ??
        (CHINESE_PUNCTUATION_MAP[seg.raw] ? seg.raw : seg.alternatives.find((a) => CHINESE_PUNCTUATION_MAP[a]));
      const zhForm = asciiForm ? CHINESE_PUNCTUATION_MAP[asciiForm] : undefined;
      if (!asciiForm || !zhForm || asciiForm === zhForm || seg.alternatives.length < 2) {
        return {
          options: [],
          centerIndex: 0,
          enCount: 0,
          zhCount: 0,
          targetMode: 'word',
          targetRaw: seg.raw,
        };
      }
      const isFullwidth = seg.text === zhForm;
      const asciiOpt: ReselectOption = {
        text: asciiForm,
        replacementText: asciiForm,
        startSegIndex: segIndex,
        endSegIndex: segIndex,
        raw: seg.raw,
        kind: 'punct',
        learnRaw: '',
        learnText: '',
        caretOffsetInReplacement: asciiForm.length,
        highlightRangeInReplacement: { start: 0, end: asciiForm.length },
        detail: '半角',
      };
      const zhOpt: ReselectOption = {
        text: zhForm,
        replacementText: zhForm,
        startSegIndex: segIndex,
        endSegIndex: segIndex,
        raw: seg.raw,
        kind: 'punct',
        learnRaw: '',
        learnText: '',
        caretOffsetInReplacement: zhForm.length,
        highlightRangeInReplacement: { start: 0, end: zhForm.length },
        detail: '全角',
      };
      const centerOpt: ReselectOption = {
        ...(isFullwidth ? zhOpt : asciiOpt),
        detail: '当前',
      };
      const upperWing = isFullwidth ? [asciiOpt] : [];
      const lowerWing = isFullwidth ? [] : [zhOpt];
      return {
        options: [...upperWing, centerOpt, ...lowerWing],
        centerIndex: upperWing.length,
        enCount: upperWing.length,
        zhCount: lowerWing.length,
        targetMode: 'word',
        targetRaw: asciiForm,
      };
    }

    const rawLower = seg.raw.toLowerCase();
    const isAsciiWord = (text: string): boolean => /^[A-Za-z0-9_.'/-]+$/.test(text);
    const hasValidTokenSpan = Boolean(
      tokenSpan &&
        tokenSpan.startSegIndex <= segIndex &&
        tokenSpan.endSegIndex >= segIndex &&
        tokenSpan.endSegIndex < segments.length
    );
    const isBrokenSkipSeg = (s: DecodedSegment): boolean =>
      s.lang === 'raw' ||
      (s.lang === 'en' &&
        s.raw.length <= 3 &&
        !/[A-Z]/.test(s.raw) &&
        !this.isExactEnglishWord(s.raw));
    const isPureMultiCharZhPhraseSeg = (s: DecodedSegment): boolean => {
      const rl = s.raw.toLowerCase();
      const chars = [...s.text];
      return (
        s.lang === 'zh' &&
        chars.length >= 2 &&
        this.adapter.isCodeString(rl) &&
        rl.length === chars.length * 2 &&
        !this.adapter.hasIllegalPair(rl)
      );
    };

    let effectiveSpan = hasValidTokenSpan ? tokenSpan : undefined;
    let isLeadingChineseBeforeBrokenTail = false;
    if (effectiveSpan) {
      let subStart = effectiveSpan.startSegIndex;
      while (
        subStart <= effectiveSpan.endSegIndex &&
        isPureMultiCharZhPhraseSeg(segments[subStart])
      ) {
        subStart++;
      }
      const hasNonZhAfterSubStart =
        subStart > effectiveSpan.startSegIndex &&
        subStart <= effectiveSpan.endSegIndex &&
        segments.slice(subStart, effectiveSpan.endSegIndex + 1).some((s) => s.lang !== 'zh');
      isLeadingChineseBeforeBrokenTail = Boolean(hasNonZhAfterSubStart && segIndex < subStart);
      if (
        subStart > effectiveSpan.startSegIndex &&
        segIndex >= subStart &&
        effectiveSpan.endSegIndex > subStart
      ) {
        const tailSegs = segments.slice(subStart, effectiveSpan.endSegIndex + 1);
        const tailRaw = tailSegs.map((s) => s.raw).join('');
        const tailRawSkips = tailSegs.filter(isBrokenSkipSeg).length;
        const tailHasMultiCharZh = tailSegs.some(
          (s) => s.lang === 'zh' && [...s.text].length >= 2
        );
        const tailHasStrongLongEn = tailSegs.some((s) => s.lang === 'en' && s.raw.length >= 4);
        const tailIsBrokenRawSkip =
          tailRaw.length <= 24 &&
          !tailHasStrongLongEn &&
          (tailRawSkips >= 2 || (tailRawSkips === 1 && !tailHasMultiCharZh));
        if (tailIsBrokenRawSkip) {
          effectiveSpan = {
            startSegIndex: subStart,
            endSegIndex: effectiveSpan.endSegIndex,
            raw: tailRaw,
          };
        }
      }
    }

    const spanSegs = effectiveSpan
      ? segments.slice(effectiveSpan.startSegIndex, effectiveSpan.endSegIndex + 1)
      : [];
    const spanHasNonZh = spanSegs.some((s) => s.lang === 'en' || s.lang === 'raw');
    const spanHasBrokenNonZh = spanSegs.some(
      (s) => s.lang === 'raw' || (s.lang === 'en' && s.raw.length <= 3 && !/[A-Z]/.test(s.raw))
    );
    const spanZhChars = spanSegs.reduce(
      (n, s) => n + (s.lang === 'zh' ? [...s.text].length : 0),
      0
    );
    const rawSkipCount = spanSegs.filter(isBrokenSkipSeg).length;
    const hasMultiCharZhPhrase = spanSegs.some(
      (s) => s.lang === 'zh' && [...s.text].length >= 2
    );
    const hasStrongLongEn = spanSegs.some((s) => s.lang === 'en' && s.raw.length >= 4);
    const startsWithMultiCharZhPhrase = Boolean(
      spanSegs[0] && spanSegs[0].lang === 'zh' && [...spanSegs[0].text].length >= 2
    );
    const isBrokenRawSkipToken = Boolean(
      effectiveSpan &&
        !isLeadingChineseBeforeBrokenTail &&
        !startsWithMultiCharZhPhrase &&
        effectiveSpan.raw.length <= 24 &&
        !hasStrongLongEn &&
        (rawSkipCount >= 2 || (rawSkipCount === 1 && !hasMultiCharZhPhrase))
    );
    const isBrokenAsciiWord = Boolean(
      effectiveSpan &&
        !isLeadingChineseBeforeBrokenTail &&
        ((spanHasBrokenNonZh && spanZhChars <= 2 && effectiveSpan.raw.length <= 12) ||
          isBrokenRawSkipToken)
    );
    const tokenCombinedText = spanSegs.map((s) => s.text).join('');
    const hasOtherLockedInTokenSpan = spanSegs.some(
      (s, off) =>
        effectiveSpan!.startSegIndex + off !== segIndex &&
        (s.userLocked || Boolean(s.pinnedChars && Object.keys(s.pinnedChars).length > 0))
    );
    const hasOtherLockedInRawTokenSpan = Boolean(
      hasValidTokenSpan &&
        tokenSpan &&
        segments
          .slice(tokenSpan.startSegIndex, tokenSpan.endSegIndex + 1)
          .some(
            (s, off) =>
              tokenSpan.startSegIndex + off !== segIndex &&
              (s.userLocked || Boolean(s.pinnedChars && Object.keys(s.pinnedChars).length > 0))
          )
    );
    const hasSpaceDelimitedBoundary = Boolean(
      effectiveSpan &&
        (segments[effectiveSpan.startSegIndex]?.spaceBefore ||
          segments[effectiveSpan.endSegIndex + 1]?.spaceBefore)
    );
    const isPlausibleWholeAscii = Boolean(
      effectiveSpan &&
        !isLeadingChineseBeforeBrokenTail &&
        (isBrokenAsciiWord ||
          (!spanHasNonZh && effectiveSpan.raw.length <= 10) ||
          (hasSpaceDelimitedBoundary && effectiveSpan.raw.length <= 24) ||
          (this.adapter.hasIllegalPair(effectiveSpan.raw.toLowerCase()) &&
            spanZhChars <= 2 &&
            effectiveSpan.raw.length <= 12))
    );
    const canOfferWholeTokenAscii = Boolean(
      effectiveSpan &&
        !isLeadingChineseBeforeBrokenTail &&
        effectiveSpan.startSegIndex < effectiveSpan.endSegIndex &&
        !hasOtherLockedInTokenSpan &&
        /[a-zA-Z]/.test(effectiveSpan.raw) &&
        isAsciiWord(effectiveSpan.raw) &&
        tokenCombinedText !== effectiveSpan.raw &&
        isPlausibleWholeAscii
    );
    const segChars = [...seg.text];
    const isOneDropZh =
      seg.lang === 'zh' &&
      (Boolean(seg.isOneDrop) ||
        (!this.isQuanpin && this.adapter.isCodeString(rawLower) && rawLower.length % 2 === 1));

    // === MODE 1-DROP: RECOVERED DROPPED-KEY WINDOW + SAFE CANONICAL HOMOPHONES ===
    if (isOneDropZh) {
      const targetCharIdxInSeg = opts?.preferRight
        ? Math.max(0, Math.min(charOffsetInSeg, segChars.length - 1))
        : charOffsetInSeg > 0
          ? Math.min(charOffsetInSeg - 1, segChars.length - 1)
          : 0;
      const w = seg.oneDropWindow;
      const winStartSeg = w ? segIndex - w.segsBefore : segIndex;
      const winEndSeg = w ? segIndex + w.segsAfter : segIndex;
      const hasLockedSiblingInWindow = Boolean(
        w &&
          winStartSeg >= 0 &&
          winEndSeg < segments.length &&
          segments
            .slice(winStartSeg, winEndSeg + 1)
            .some(
              (s, off) =>
                winStartSeg + off !== segIndex &&
                (s.userLocked || Boolean(s.pinnedChars && Object.keys(s.pinnedChars).length > 0))
            )
      );
      const hasAlignedWindow = Boolean(
        w &&
          winStartSeg >= 0 &&
          winEndSeg < segments.length &&
          winStartSeg <= winEndSeg &&
          !hasLockedSiblingInWindow &&
          segments
            .slice(winStartSeg, winEndSeg + 1)
            .map((s) => s.raw)
            .join('') === w.windowRaw
      );

      const useWinStart = hasAlignedWindow ? winStartSeg : segIndex;
      const useWinEnd = hasAlignedWindow ? winEndSeg : segIndex;
      const winRaw = hasAlignedWindow ? w!.windowRaw : seg.raw;
      const winText = segments
        .slice(useWinStart, useWinEnd + 1)
        .map((s) => s.text)
        .join('');
      const windowCanonicalRaw = segments
        .slice(useWinStart, useWinEnd + 1)
        .map((s) => s.canonicalRaw ?? s.raw)
        .join('');
      const prefixTextWin = segments
        .slice(useWinStart, segIndex)
        .map((s) => s.text)
        .join('');
      const suffixTextWin = segments
        .slice(segIndex + 1, useWinEnd + 1)
        .map((s) => s.text)
        .join('');
      const segStartInWin = [...prefixTextWin].length;
      const targetCharIdxInWin = segStartInWin + targetCharIdxInSeg;
      const winChars = [...winText];

      const winPinned = new Map<number, string>();
      {
        let charCursor = 0;
        for (let wi = useWinStart; wi <= useWinEnd; wi++) {
          const ws = segments[wi];
          const wsc = [...ws.text];
          if (!(ws.synthesizedFromDom && !ws.userLocked)) {
            const pEntries = ws.pinnedChars ? Object.entries(ws.pinnedChars) : [];
            if (pEntries.length > 0) {
              for (const [k, ch] of pEntries) {
                const rel = Number(k);
                if (Number.isInteger(rel) && rel >= 0 && rel < wsc.length && ch) {
                  winPinned.set(charCursor + rel, ch);
                }
              }
            } else if (ws.userLocked) {
              for (let k = 0; k < wsc.length; k++) {
                winPinned.set(charCursor + k, wsc[k]);
              }
            }
          }
          charCursor += wsc.length;
        }
      }

      const buildOneDropPinnedMap = (
        repText: string,
        fallbackStart: number,
        fallbackEnd: number
      ): { pins: Record<number, string>; hlStart: number; hlEnd: number } => {
        const repChars = [...repText];
        const nextPins = new Map<number, string>();
        let hlStart = fallbackStart;
        let hlEnd = fallbackEnd;

        if (repChars.length === winChars.length) {
          for (const [idx, ch] of winPinned) {
            if (idx >= 0 && idx < repChars.length && repChars[idx] === ch) {
              nextPins.set(idx, ch);
            }
          }
          let firstDiff = -1;
          let lastDiff = -1;
          for (let ci = 0; ci < repChars.length; ci++) {
            if (repChars[ci] !== winChars[ci]) {
              nextPins.set(ci, repChars[ci]);
              if (firstDiff < 0) firstDiff = ci;
              lastDiff = ci;
            }
          }
          if (firstDiff >= 0) {
            hlStart = firstDiff;
            hlEnd = lastDiff + 1;
          } else {
            nextPins.set(targetCharIdxInWin, repChars[targetCharIdxInWin] ?? '');
          }
        } else {
          let lcp = 0;
          while (
            lcp < repChars.length &&
            lcp < winChars.length &&
            repChars[lcp] === winChars[lcp]
          ) {
            lcp++;
          }
          let lcs = 0;
          while (
            lcs < repChars.length - lcp &&
            lcs < winChars.length - lcp &&
            repChars[repChars.length - 1 - lcs] === winChars[winChars.length - 1 - lcs]
          ) {
            lcs++;
          }
          const modStart = Math.min(lcp, repChars.length);
          const modEnd = Math.max(modStart, repChars.length - lcs);
          for (let ci = modStart; ci < modEnd; ci++) {
            nextPins.set(ci, repChars[ci]);
          }
          if (modEnd > modStart) {
            hlStart = modStart;
            hlEnd = modEnd;
          } else {
            for (let ci = 0; ci < repChars.length; ci++) {
              nextPins.set(ci, repChars[ci]);
            }
          }
          for (const [idx, ch] of winPinned) {
            if (idx < modStart && repChars[idx] === ch) {
              nextPins.set(idx, ch);
            } else if (idx >= winChars.length - lcs) {
              const mapped = repChars.length - (winChars.length - idx);
              if (mapped >= 0 && mapped < repChars.length && repChars[mapped] === ch) {
                nextPins.set(mapped, ch);
              }
            }
          }
        }

        return {
          pins: Object.fromEntries(nextPins),
          hlStart,
          hlEnd,
        };
      };

      const centerOpt: ReselectOption = {
        text: winText,
        replacementText: winText,
        startSegIndex: useWinStart,
        endSegIndex: useWinEnd,
        raw: winRaw,
        kind: [...winText].length >= 2 ? 'phrase' : 'char',
        learnRaw: '',
        learnText: '',
        canonicalRaw: windowCanonicalRaw,
        isOneDrop: true,
        caretOffsetInReplacement: winText.length,
        highlightRangeInReplacement: { start: 0, end: winText.length },
        ...(winPinned.size > 0
          ? { pinnedCharsInReplacement: Object.fromEntries(winPinned) }
          : {}),
      };

      const seenOpts = new Set<string>([winText]);
      const upperFromCenter: ReselectOption[] = [];
      const isTokenSpanValidAndUnlocked = Boolean(
        hasValidTokenSpan &&
          tokenSpan &&
          !hasOtherLockedInRawTokenSpan &&
          segments
            .slice(tokenSpan.startSegIndex, tokenSpan.endSegIndex + 1)
            .map((s) => s.raw)
            .join('') === tokenSpan.raw
      );
      const canUseWholeFromWindow = Boolean(
        w?.wholeTokenRaw &&
          ((isTokenSpanValidAndUnlocked && tokenSpan?.raw === w.wholeTokenRaw) ||
            (hasAlignedWindow && w.coversWholeToken && winRaw === w.wholeTokenRaw))
      );
      const wholeRaw = canUseWholeFromWindow
        ? w!.wholeTokenRaw
        : isTokenSpanValidAndUnlocked && tokenSpan && !w?.wholeTokenRaw
          ? tokenSpan.raw
          : winRaw;
      const wholeStart =
        isTokenSpanValidAndUnlocked && tokenSpan && wholeRaw === tokenSpan.raw
          ? tokenSpan.startSegIndex
          : useWinStart;
      const wholeEnd =
        isTokenSpanValidAndUnlocked && tokenSpan && wholeRaw === tokenSpan.raw
          ? tokenSpan.endSegIndex
          : useWinEnd;
      const wholeCoversCompleteToken =
        (isTokenSpanValidAndUnlocked && tokenSpan && wholeRaw === tokenSpan.raw) ||
        Boolean(hasAlignedWindow && w?.coversWholeToken && wholeRaw === w.wholeTokenRaw) ||
        (!tokenSpan && !w && wholeRaw === seg.raw);

      if (wholeCoversCompleteToken) {
        if (wholeRaw && !seenOpts.has(wholeRaw)) {
          seenOpts.add(wholeRaw);
          upperFromCenter.push({
            text: wholeRaw,
            replacementText: wholeRaw,
            startSegIndex: wholeStart,
            endSegIndex: wholeEnd,
            raw: wholeRaw,
            kind: 'en',
            learnRaw: wholeRaw,
            learnText: wholeRaw,
            caretOffsetInReplacement: wholeRaw.length,
            highlightRangeInReplacement: { start: 0, end: wholeRaw.length },
            detail: '整词原文',
          });
        }
        if (/^[a-z]{3,24}$/.test(wholeRaw)) {
          const capWhole = wholeRaw[0].toUpperCase() + wholeRaw.slice(1);
          if (!seenOpts.has(capWhole)) {
            seenOpts.add(capWhole);
            upperFromCenter.push({
              text: capWhole,
              replacementText: capWhole,
              startSegIndex: wholeStart,
              endSegIndex: wholeEnd,
              raw: wholeRaw,
              kind: 'en',
              learnRaw: wholeRaw,
              learnText: capWhole,
              caretOffsetInReplacement: capWhole.length,
              highlightRangeInReplacement: { start: 0, end: capWhole.length },
            });
          }
        }
      } else if (winRaw && winRaw !== seg.raw && !seenOpts.has(winRaw)) {
        seenOpts.add(winRaw);
        upperFromCenter.push({
          text: winRaw,
          replacementText: winRaw,
          startSegIndex: useWinStart,
          endSegIndex: useWinEnd,
          raw: winRaw,
          kind: 'raw',
          learnRaw: '',
          learnText: '',
          caretOffsetInReplacement: winRaw.length,
          highlightRangeInReplacement: { start: 0, end: winRaw.length },
          detail: '原文',
        });
      }
      if (seg.raw && !seenOpts.has(seg.raw)) {
        seenOpts.add(seg.raw);
        upperFromCenter.push({
          text: seg.raw,
          replacementText: seg.raw,
          startSegIndex: segIndex,
          endSegIndex: segIndex,
          raw: seg.raw,
          kind: 'raw',
          learnRaw: '',
          learnText: '',
          caretOffsetInReplacement: seg.raw.length,
          highlightRangeInReplacement: { start: 0, end: seg.raw.length },
          detail: '原文',
        });
      }
      const upperWing = rankByAiProbs(upperFromCenter, true).reverse();

      const lowerWing: ReselectOption[] = [];
      if (hasAlignedWindow && w) {
        for (const cand of w.candidates) {
          if (!cand.text || isAsciiWord(cand.text) || seenOpts.has(cand.text)) continue;
          seenOpts.add(cand.text);
          const candRaw = cand.segments.map((s) => s.raw).join('');
          let candCanonicalRaw: string | undefined;
          if (candRaw.toLowerCase() === winRaw.toLowerCase()) {
            candCanonicalRaw = cand.segments.map((s) => s.canonicalRaw ?? s.raw).join('');
          } else if (candRaw.toLowerCase() === seg.raw.toLowerCase()) {
            const leftCanon = segments
              .slice(useWinStart, segIndex)
              .map((s) => s.canonicalRaw ?? s.raw)
              .join('');
            const rightCanon = segments
              .slice(segIndex + 1, useWinEnd + 1)
              .map((s) => s.canonicalRaw ?? s.raw)
              .join('');
            candCanonicalRaw = `${leftCanon}${cand.segments.map((s) => s.canonicalRaw ?? s.raw).join('')}${rightCanon}`;
          } else {
            candCanonicalRaw = cand.segments.find((s) => s.isOneDrop)?.canonicalRaw;
          }
          const pinInfo = buildOneDropPinnedMap(cand.text, 0, cand.text.length);
          lowerWing.push({
            text: cand.text,
            replacementText: cand.text,
            startSegIndex: useWinStart,
            endSegIndex: useWinEnd,
            raw: winRaw,
            kind: [...cand.text].length >= 2 ? 'phrase' : 'char',
            learnRaw: '',
            learnText: '',
            canonicalRaw: candCanonicalRaw,
            isOneDrop: true,
            caretOffsetInReplacement: pinInfo.hlEnd,
            highlightRangeInReplacement: { start: pinInfo.hlStart, end: pinInfo.hlEnd },
            pinnedCharsInReplacement: pinInfo.pins,
          });
        }
      } else {
        for (const alt of seg.alternatives) {
          if (!alt || isAsciiWord(alt) || seenOpts.has(alt)) continue;
          seenOpts.add(alt);
          const altChars = [...alt];
          const altPins = new Map<number, string>();
          if (altChars.length === segChars.length) {
            for (const [idx, ch] of winPinned) {
              const rel = idx - segStartInWin;
              if (rel >= 0 && rel < altChars.length && altChars[rel] === ch) {
                altPins.set(rel, ch);
              }
            }
            for (let ci = 0; ci < altChars.length; ci++) {
              if (altChars[ci] !== segChars[ci]) {
                altPins.set(ci, altChars[ci]);
              }
            }
          } else {
            for (let ci = 0; ci < altChars.length; ci++) {
              altPins.set(ci, altChars[ci]);
            }
          }
          lowerWing.push({
            text: alt,
            replacementText: alt,
            startSegIndex: segIndex,
            endSegIndex: segIndex,
            raw: seg.raw,
            kind: [...alt].length >= 2 ? 'phrase' : 'char',
            learnRaw: '',
            learnText: '',
            canonicalRaw: seg.canonicalRaw,
            isOneDrop: true,
            caretOffsetInReplacement: alt.length,
            highlightRangeInReplacement: { start: 0, end: alt.length },
            ...(altPins.size > 0
              ? { pinnedCharsInReplacement: Object.fromEntries(altPins) }
              : {}),
          });
        }
      }

      // Safely add single-char homophones using canonicalRaw (never slicing odd physical raw)
      const canonLower = seg.canonicalRaw?.toLowerCase() ?? '';
      if (
        this.adapter.isCodeString(canonLower) &&
        canonLower.length >= 2 &&
        canonLower.length === segChars.length * 2 &&
        !this.adapter.hasIllegalPair(canonLower)
      ) {
        const targetSyl = canonLower.slice(targetCharIdxInSeg * 2, targetCharIdxInSeg * 2 + 2);
        const prefixText = prefixTextWin;
        const suffixText = suffixTextWin;
        for (const c of this.getZhCharCandidates(targetSyl).slice(0, 8)) {
          if (!c.text || c.text === segChars[targetCharIdxInSeg]) continue;
          const nextSegText = segChars
            .map((ch, idx) => (idx === targetCharIdxInSeg ? c.text : ch))
            .join('');
          const nextWinText = prefixText + nextSegText + suffixText;
          if (seenOpts.has(nextWinText)) continue;
          seenOpts.add(nextWinText);
          const charPins = new Map(winPinned);
          charPins.set(targetCharIdxInWin, c.text);
          lowerWing.push({
            text: segChars.length === 1 && !hasAlignedWindow ? c.text : nextWinText,
            replacementText: nextWinText,
            startSegIndex: useWinStart,
            endSegIndex: useWinEnd,
            raw: winRaw,
            kind: [...nextWinText].length >= 2 ? 'phrase' : 'char',
            learnRaw: '',
            learnText: '',
            canonicalRaw: windowCanonicalRaw,
            isOneDrop: true,
            caretOffsetInReplacement: targetCharIdxInWin + 1,
            highlightRangeInReplacement: {
              start: targetCharIdxInWin,
              end: targetCharIdxInWin + 1,
            },
            pinnedCharsInReplacement: Object.fromEntries(charPins),
          });
        }
      }

      const rankedLower = rankByAiProbs(lowerWing, !hasAlignedWindow);
      const options = [...upperWing, centerOpt, ...rankedLower];
      return {
        options,
        centerIndex: upperWing.length,
        enCount: upperWing.length,
        zhCount: rankedLower.length,
        targetMode: 'word',
        targetRaw: seg.raw,
      };
    }

    const getZhCanonRaw = (s: DecodedSegment | undefined): string | null => {
      if (!s || s.lang !== 'zh') return null;
      const sc = [...s.text];
      if (this.isQuanpin) {
        const canon =
          s.canonicalRaw?.toLowerCase() ??
          this.quanpin.canonicalizeSequenceForText(s.raw.toLowerCase(), s.text, this.lexicon) ??
          null;
        return canon && canon.length === sc.length * 2 ? canon : null;
      }
      const rl = s.raw.toLowerCase();
      return this.adapter.isCodeString(rl) && rl.length === sc.length * 2 && !this.adapter.hasIllegalPair(rl)
        ? rl
        : null;
    };

    const segCanonRaw = getZhCanonRaw(seg);
    const isPureXiaoheZh = segCanonRaw !== null && segCanonRaw.length >= 2;

    // === MODE A: SINGLE TARGET CHINESE CHARACTER + DYNAMIC NEIGHBOR ADJUSTMENT ===
    if (isPureXiaoheZh && segCanonRaw) {
      const targetCharIdxInSeg = opts?.preferRight
        ? Math.max(0, Math.min(charOffsetInSeg, segChars.length - 1))
        : charOffsetInSeg > 0
          ? Math.min(charOffsetInSeg - 1, segChars.length - 1)
          : 0;
      const targetSyl = segCanonRaw.slice(targetCharIdxInSeg * 2, targetCharIdxInSeg * 2 + 2);
      const currentChar = segChars[targetCharIdxInSeg];

      // Build local contiguous Chinese neighborhood [runStart .. runEnd] (max ~6 chars)
      const isJoinableZh = (s: DecodedSegment | undefined): boolean => getZhCanonRaw(s) !== null;

      let runStart = segIndex;
      let runEnd = segIndex;
      let runCharCount = segChars.length;

      // Expand at most 1 short contiguous zh segment to the left (without crossing explicit space)
      if (
        runStart > 0 &&
        !segments[runStart].spaceBefore &&
        isJoinableZh(segments[runStart - 1]) &&
        runCharCount + [...segments[runStart - 1].text].length <= 6
      ) {
        runStart -= 1;
        runCharCount += [...segments[runStart].text].length;
      }
      // Expand at most 1 short contiguous zh segment to the right (without crossing explicit space)
      if (
        runEnd + 1 < segments.length &&
        !segments[runEnd + 1].spaceBefore &&
        isJoinableZh(segments[runEnd + 1]) &&
        runCharCount + [...segments[runEnd + 1].text].length <= 6
      ) {
        runEnd += 1;
        runCharCount += [...segments[runEnd].text].length;
      }

      const syls: string[] = [];
      const physSyls: string[] = [];
      const curChars: string[] = [];
      const basePinned = new Map<number, string>();
      const userBasePinned = new Map<number, string>();
      let runRaw = '';
      let freeStart = 0;
      let freeEnd = 0;
      let globalCharIdx = 0;

      for (let i = runStart; i <= runEnd; i++) {
        const s = segments[i];
        const sc = [...s.text];
        const rl = getZhCanonRaw(s) ?? s.raw.toLowerCase();
        const segPhysSyls = this.isQuanpin
          ? s.syllables && s.syllables.length === sc.length
            ? s.syllables
            : this.quanpin.alignSyllablesForText(s.raw.toLowerCase(), s.text, this.lexicon)
                ?.syllables ??
              sc.map((_, k) => {
                const c2 = rl.slice(k * 2, k * 2 + 2);
                return this.quanpin.fromCanonicalSyllable(c2) ?? c2;
              })
          : sc.map((_, k) => s.raw.slice(k * 2, k * 2 + 2) || rl.slice(k * 2, k * 2 + 2));

        const segBaseOffset = curChars.length;
        if (i === segIndex) {
          freeStart = segBaseOffset;
          freeEnd = segBaseOffset + sc.length;
          globalCharIdx = segBaseOffset + targetCharIdxInSeg;
        }
        // Carry forward EVERY previously user-pinned character in this run as a hard lock!
        // Note: temporary `pinnedChars` on DOM-synthesized segments (`synthesizedFromDom && !userLocked`)
        // freeze neighboring pasted characters during Mode-A L1 candidate preview, but MUST NOT
        // pollute `pinnedCharsInReplacement` so unedited neighbors remain unlocked for OpenJev.
        const isSynthHintOnly = Boolean(s.synthesizedFromDom && !s.userLocked);
        const pinnedEntries = s.pinnedChars ? Object.entries(s.pinnedChars) : [];
        if (pinnedEntries.length > 0) {
          for (const [relKey, ch] of pinnedEntries) {
            const relIdx = Number(relKey);
            if (Number.isInteger(relIdx) && relIdx >= 0 && relIdx < sc.length && ch) {
              basePinned.set(segBaseOffset + relIdx, ch);
              if (!isSynthHintOnly) {
                userBasePinned.set(segBaseOffset + relIdx, ch);
              }
            }
          }
        } else if (s.userLocked) {
          for (let k = 0; k < sc.length; k++) {
            basePinned.set(segBaseOffset + k, sc[k]);
            userBasePinned.set(segBaseOffset + k, sc[k]);
          }
        }
        runRaw += s.raw;
        for (let k = 0; k < sc.length; k++) {
          curChars.push(sc[k]);
          syls.push(rl.slice(k * 2, k * 2 + 2));
          physSyls.push(segPhysSyls[k] ?? rl.slice(k * 2, k * 2 + 2));
        }
      }

      const baseRunText = curChars.join('');
      const basePinnedRecord =
        userBasePinned.size > 0 ? Object.fromEntries(userBasePinned) : undefined;

      // Center option: the exact 1 character right before the caret
      const centerOpt: ReselectOption = {
        text: currentChar,
        replacementText: baseRunText,
        startSegIndex: runStart,
        endSegIndex: runEnd,
        raw: runRaw,
        kind: 'char',
        learnRaw: targetSyl,
        learnText: currentChar,
        caretOffsetInReplacement: globalCharIdx + 1,
        highlightRangeInReplacement: { start: globalCharIdx, end: globalCharIdx + 1 },
        pinnedCharsInReplacement: basePinnedRecord,
        canonicalRaw: syls.join(''),
        syllables: [...physSyls],
      };

      // Check whether `seg` contains any OTHER user-pinned characters outside `targetCharIdxInSeg`.
      // If so, Upper Wing (`↑`) must not overwrite the entire merged segment and destroy those pins!
      let hasOtherPinnedInSeg = false;
      for (const pinnedPos of userBasePinned.keys()) {
        if (pinnedPos >= freeStart && pinnedPos < freeEnd && pinnedPos !== globalCharIdx) {
          hasOtherPinnedInSeg = true;
          break;
        }
      }

      // Upper Wing (↑): English / raw escape options for the current segment (when safe for pins)
      const seenUpper = new Set<string>([currentChar]);
      const upperFromCenter: ReselectOption[] = [];
      const pushUpper = (text: string, kind: 'en' | 'raw', detail?: string): void => {
        if (!text || seenUpper.has(text)) return;
        seenUpper.add(text);
        upperFromCenter.push({
          text,
          replacementText: text,
          startSegIndex: segIndex,
          endSegIndex: segIndex,
          raw: seg.raw,
          kind,
          learnRaw: seg.raw,
          learnText: text,
          caretOffsetInReplacement: text.length,
          highlightRangeInReplacement: { start: 0, end: text.length },
          detail,
        });
      };

      if (!hasOtherPinnedInSeg) {
        const homo = getBilingualHomographForScheme(rawLower, this.pinyinScheme);
        const exactEn = this.spellChecker.lookupExact(rawLower);
        const pushWholeTokenModeA = (): void => {
          if (!canOfferWholeTokenAscii || !effectiveSpan) return;
          const exactWhole = this.spellChecker.lookupExact(effectiveSpan.raw.toLowerCase());
          const hasUpper = /[A-Z]/.test(effectiveSpan.raw);
          if (exactWhole && !hasUpper && exactWhole.word !== effectiveSpan.raw && !seenUpper.has(exactWhole.word)) {
            seenUpper.add(exactWhole.word);
            upperFromCenter.push({
              text: exactWhole.word,
              replacementText: exactWhole.word,
              startSegIndex: effectiveSpan.startSegIndex,
              endSegIndex: effectiveSpan.endSegIndex,
              raw: effectiveSpan.raw,
              kind: 'en',
              learnRaw: effectiveSpan.raw.toLowerCase(),
              learnText: exactWhole.word,
              caretOffsetInReplacement: exactWhole.word.length,
              highlightRangeInReplacement: { start: 0, end: exactWhole.word.length },
              detail: '整词转英文',
            });
          }
          if (!seenUpper.has(effectiveSpan.raw)) {
            seenUpper.add(effectiveSpan.raw);
            upperFromCenter.push({
              text: effectiveSpan.raw,
              replacementText: effectiveSpan.raw,
              startSegIndex: effectiveSpan.startSegIndex,
              endSegIndex: effectiveSpan.endSegIndex,
              raw: effectiveSpan.raw,
              kind: 'en',
              learnRaw: effectiveSpan.raw,
              learnText: effectiveSpan.raw,
              caretOffsetInReplacement: effectiveSpan.raw.length,
              highlightRangeInReplacement: { start: 0, end: effectiveSpan.raw.length },
              detail: hasSpaceDelimitedBoundary ? '整词转英文' : '整词原文',
            });
          }
          if (
            (isBrokenRawSkipToken || hasSpaceDelimitedBoundary) &&
            /^[a-z]{3,24}$/.test(effectiveSpan.raw)
          ) {
            const titleWhole = effectiveSpan.raw[0].toUpperCase() + effectiveSpan.raw.slice(1);
            if (!seenUpper.has(titleWhole)) {
              seenUpper.add(titleWhole);
              upperFromCenter.push({
                text: titleWhole,
                replacementText: titleWhole,
                startSegIndex: effectiveSpan.startSegIndex,
                endSegIndex: effectiveSpan.endSegIndex,
                raw: effectiveSpan.raw,
                kind: 'en',
                learnRaw: effectiveSpan.raw,
                learnText: titleWhole,
                caretOffsetInReplacement: titleWhole.length,
                highlightRangeInReplacement: { start: 0, end: titleWhole.length },
              });
            }
          }
        };
        if (isBrokenRawSkipToken || hasSpaceDelimitedBoundary) {
          pushWholeTokenModeA();
        }
        if (homo?.en) pushUpper(homo.en, 'en');
        if (exactEn) pushUpper(exactEn.word, 'en');
        if (!isBrokenRawSkipToken && !hasSpaceDelimitedBoundary && isBrokenAsciiWord && !homo?.en && !exactEn) {
          pushWholeTokenModeA();
        }
        if (seg.raw) pushUpper(seg.raw, exactEn ? 'en' : 'raw', exactEn ? undefined : '原文');
        if (!isBrokenRawSkipToken && !hasSpaceDelimitedBoundary && (!isBrokenAsciiWord || homo?.en || exactEn)) {
          pushWholeTokenModeA();
        }
        for (const alt of seg.alternatives) {
          if (alt && isAsciiWord(alt)) {
            pushUpper(alt, alt === seg.raw && !exactEn ? 'raw' : 'en');
          }
        }
        if (rawLower.length >= 2 && rawLower.length <= 20) {
          for (const s of this.spellChecker.suggest(rawLower, 1)) {
            if (upperFromCenter.length >= 9) break;
            pushUpper(s.word, 'en');
          }
          if (upperFromCenter.length < 9 && rawLower.length >= 3) {
            for (const s of this.spellChecker.suggest(rawLower, 2)) {
              if (upperFromCenter.length >= 9) break;
              pushUpper(s.word, 'en');
            }
          }
        }
      }
      const upperWing = rankByAiProbs(upperFromCenter, true, isBrokenRawSkipToken).reverse();

      // Lower Wing (↓): EVERY single Chinese character for `targetSyl`, dynamically re-decoding
      // ONLY unpinned neighbors while keeping EVERY previously pinned character 100% frozen!
      const seenLower = new Set<string>([currentChar]);
      const buildLowerForReading = (
        sylCode: string,
        sylsForRun: string[],
        rawForRun: string,
        physSylsForRun: string[]
      ): Array<{ opt: ReselectOption; rankScore: number; aiProb?: number }> => {
        const items: Array<{ opt: ReselectOption; rankScore: number; aiProb?: number }> = [];
        for (const c of this.getZhCharCandidates(sylCode)) {
          if (!c.text || seenLower.has(c.text)) continue;
          seenLower.add(c.text);

          const nextPinned = new Map(basePinned);
          nextPinned.set(globalCharIdx, c.text);
          const nextUserPinned = new Map(userBasePinned);
          nextUserPinned.set(globalCharIdx, c.text);

          const solved = this.solveConstrainedChineseRun(
            sylsForRun,
            globalCharIdx,
            c.text,
            curChars,
            freeStart,
            freeEnd,
            nextPinned
          );
          const solvedChars = [...solved.text];
          const adjustedSegText = solvedChars.slice(freeStart, freeEnd).join('');
          const adjustedSegRaw = (this.isQuanpin ? physSylsForRun : sylsForRun)
            .slice(freeStart, freeEnd)
            .join('');
          const extraLearn =
            freeEnd - freeStart >= 2 && adjustedSegText !== seg.text
              ? { raw: adjustedSegRaw, text: adjustedSegText }
              : undefined;

          const rawAiProb =
            aiProbs?.[adjustedSegText] ??
            (segChars.length === 1 ? aiProbs?.[c.text] : undefined);
          const aiProb =
            typeof rawAiProb === 'number' && Number.isFinite(rawAiProb) ? rawAiProb : undefined;

          items.push({
            rankScore: solved.score * 0.7 + c.score * 0.3,
            aiProb,
            opt: {
              text: c.text,
              replacementText: solved.text,
              startSegIndex: runStart,
              endSegIndex: runEnd,
              raw: rawForRun,
              kind: 'char',
              learnRaw: this.isQuanpin
                ? physSylsForRun[globalCharIdx] ?? sylCode
                : sylCode,
              learnText: c.text,
              extraLearn,
              caretOffsetInReplacement: globalCharIdx + 1,
              highlightRangeInReplacement: { start: globalCharIdx, end: globalCharIdx + 1 },
              pinnedCharsInReplacement: Object.fromEntries(nextUserPinned),
              canonicalRaw: sylsForRun.join(''),
              syllables: [...physSylsForRun],
            },
          });
        }
        items.sort((a, b) => {
          const aHas = a.aiProb !== undefined ? 1 : 0;
          const bHas = b.aiProb !== undefined ? 1 : 0;
          if (aHas !== bHas) return bHas - aHas;
          if (a.aiProb !== undefined && b.aiProb !== undefined && a.aiProb !== b.aiProb) {
            return b.aiProb - a.aiProb;
          }
          return b.rankScore - a.rankScore;
        });
        return items;
      };

      // Rank primary reading candidates first.
      // ONLY expand secondary polyphonic readings (e.g. 行: xing -> hang, 的: de -> di) when
      // the clause was statelessly reverse-synthesized from pasted/pre-existing DOM text where
      // original keystrokes are unknown! When the user explicitly typed `xk`, NEVER leak `hang`!
      const scoredLower = buildLowerForReading(targetSyl, syls, runRaw, physSyls);
      const lowerWing = scoredLower.map((item) => item.opt);
      if (seg.synthesizedFromDom) {
        const allReadings = this.getAllSchemeCodesForChar(currentChar);
        if (allReadings.length > 1) {
          let secondaryCount = 0;
          for (const altSyl of allReadings) {
            if (this.adapter.canonicalizePair(altSyl) === this.adapter.canonicalizePair(targetSyl)) continue;
            const altSyls = [...syls];
            altSyls[globalCharIdx] = altSyl;
            const altPhysSyls = [...physSyls];
            altPhysSyls[globalCharIdx] = this.isQuanpin
              ? this.quanpin.fromCanonicalSyllable(altSyl) ?? altSyl
              : altSyl;
            const altRunRaw = (this.isQuanpin ? altPhysSyls : altSyls).join('');
            for (const item of buildLowerForReading(
              altSyl,
              altSyls,
              altRunRaw,
              altPhysSyls
            ).slice(0, 6)) {
              lowerWing.push(item.opt);
            }
            secondaryCount++;
            if (secondaryCount >= 2) break;
          }
        }
      }

      const options = [...upperWing, centerOpt, ...lowerWing];
      return {
        options,
        centerIndex: upperWing.length,
        enCount: upperWing.length,
        zhCount: lowerWing.length,
        targetMode: 'char',
        targetRaw: targetSyl,
        preferWholeTokenOnShift: isBrokenRawSkipToken || undefined,
      };
    }

    // === MODE B: ENGLISH / RAW WORD ===
    const classifyKind = (text: string): ReselectOption['kind'] => {
      if (text === seg.raw && seg.lang !== 'en') return 'raw';
      if (isAsciiWord(text)) return 'en';
      return [...text].length >= 2 ? 'phrase' : 'char';
    };

    const centerOpt: ReselectOption = {
      text: seg.text,
      replacementText: seg.text,
      startSegIndex: segIndex,
      endSegIndex: segIndex,
      raw: seg.raw,
      kind: classifyKind(seg.text),
      learnRaw: seg.raw,
      learnText: seg.text,
      caretOffsetInReplacement: seg.text.length,
      highlightRangeInReplacement: { start: 0, end: seg.text.length },
    };

    const seen = new Set<string>([`${segIndex}:${segIndex}:${seg.text}`]);

    const upperFromCenter: ReselectOption[] = [];
    const pushUpper = (text: string, kind: 'en' | 'raw', detail?: string): void => {
      if (!text) return;
      const key = `${segIndex}:${segIndex}:${text}`;
      if (seen.has(key)) return;
      seen.add(key);
      upperFromCenter.push({
        text,
        replacementText: text,
        startSegIndex: segIndex,
        endSegIndex: segIndex,
        raw: seg.raw,
        kind,
        learnRaw: seg.raw,
        learnText: text,
        caretOffsetInReplacement: text.length,
        highlightRangeInReplacement: { start: 0, end: text.length },
        detail,
      });
    };

    const exactEn = /^[a-z]+$/.test(rawLower) ? this.spellChecker.lookupExact(rawLower) : null;
    const rawEnKind: 'en' | 'raw' =
      exactEn || (seg.lang === 'en' && rawLower === seg.text.toLowerCase()) ? 'en' : 'raw';
    const rawDetail = rawEnKind === 'raw' ? '原文' : undefined;
    const preferLocalEnAlts =
      seg.lang === 'en' && (Boolean(seg.isSwiped) || seg.raw.length >= 4 || /[A-Z]/.test(seg.raw));
    const pushDirectLocalEnAlts = (): void => {
      if (seg.raw && seg.raw !== seg.text) {
        pushUpper(seg.raw, rawEnKind, rawDetail);
      }
      if (exactEn && exactEn.word !== seg.text) {
        pushUpper(exactEn.word, 'en');
      }
      for (const alt of seg.alternatives) {
        if (alt && isAsciiWord(alt)) {
          pushUpper(alt, alt === seg.raw && !exactEn ? 'raw' : 'en');
        }
      }
      if (/^[a-z]{2,20}$/.test(rawLower)) {
        const cap = rawLower[0].toUpperCase() + rawLower.slice(1);
        if (exactEn || seg.lang === 'en') {
          pushUpper(rawLower, 'en');
          pushUpper(cap, 'en');
        }
      }
    };
    const pushSuggestedEnAlts = (): void => {
      // Swiped English words already carry ranked geometric swipe alternatives; only pad with
      // edit-distance suggestions when the swipe decoder returned very few candidates.
      if (seg.isSwiped && upperFromCenter.length >= 5) return;
      if (/^[a-z]{2,20}$/.test(rawLower)) {
        for (const s of this.spellChecker.suggest(rawLower, 1)) {
          pushUpper(s.word, 'en');
        }
      }
    };
    const pushWholeTokenModeB = (): void => {
      if (!canOfferWholeTokenAscii || !effectiveSpan) return;
      const wtKey = `${effectiveSpan.startSegIndex}:${effectiveSpan.endSegIndex}:${effectiveSpan.raw}`;
      if (!seen.has(wtKey)) {
        seen.add(wtKey);
        upperFromCenter.push({
          text: effectiveSpan.raw,
          replacementText: effectiveSpan.raw,
          startSegIndex: effectiveSpan.startSegIndex,
          endSegIndex: effectiveSpan.endSegIndex,
          raw: effectiveSpan.raw,
          kind: 'en',
          learnRaw: effectiveSpan.raw,
          learnText: effectiveSpan.raw,
          caretOffsetInReplacement: effectiveSpan.raw.length,
          highlightRangeInReplacement: { start: 0, end: effectiveSpan.raw.length },
          detail: '整词原文',
        });
      }
      if (isBrokenRawSkipToken && /^[a-z]{3,24}$/.test(effectiveSpan.raw)) {
        const titleWhole = effectiveSpan.raw[0].toUpperCase() + effectiveSpan.raw.slice(1);
        const titleKey = `${effectiveSpan.startSegIndex}:${effectiveSpan.endSegIndex}:${titleWhole}`;
        if (!seen.has(titleKey)) {
          seen.add(titleKey);
          upperFromCenter.push({
            text: titleWhole,
            replacementText: titleWhole,
            startSegIndex: effectiveSpan.startSegIndex,
            endSegIndex: effectiveSpan.endSegIndex,
            raw: effectiveSpan.raw,
            kind: 'en',
            learnRaw: effectiveSpan.raw,
            learnText: titleWhole,
            caretOffsetInReplacement: titleWhole.length,
            highlightRangeInReplacement: { start: 0, end: titleWhole.length },
          });
        }
      }
    };
    if (isBrokenRawSkipToken) {
      pushWholeTokenModeB();
      pushDirectLocalEnAlts();
      pushSuggestedEnAlts();
    } else if (preferLocalEnAlts) {
      pushDirectLocalEnAlts();
      pushWholeTokenModeB();
      pushSuggestedEnAlts();
    } else {
      if (seg.lang === 'en' && seg.raw && seg.raw !== seg.text) {
        pushUpper(seg.raw, rawEnKind, rawDetail);
      }
      pushDirectLocalEnAlts();
      pushWholeTokenModeB();
      pushSuggestedEnAlts();
    }
    const upperWing = (isBrokenRawSkipToken ? upperFromCenter : rankByAiProbs(upperFromCenter, true)).reverse();

    const lowerWing: ReselectOption[] = [];
    const pushLowerZh = (text: string): void => {
      if (!text || isAsciiWord(text) || text === seg.text) return;
      const key = `${segIndex}:${segIndex}:${text}`;
      if (seen.has(key)) return;
      seen.add(key);
      lowerWing.push({
        text,
        replacementText: text,
        startSegIndex: segIndex,
        endSegIndex: segIndex,
        raw: seg.raw,
        kind: [...text].length >= 2 ? 'phrase' : 'char',
        learnRaw: seg.raw,
        learnText: text,
        caretOffsetInReplacement: text.length,
        highlightRangeInReplacement: { start: 0, end: text.length },
      });
    };

    for (const alt of seg.alternatives) {
      if (alt && !isAsciiWord(alt)) {
        pushLowerZh(alt);
      }
    }

    const canDecodeXiaohe =
      !seg.isSwiped &&
      this.adapter.isCodeString(rawLower) &&
      rawLower.length >= 2 &&
      rawLower.length % 2 === 0 &&
      !this.adapter.hasIllegalPair(rawLower);

    if (canDecodeXiaohe) {
      if (rawLower.length === 2) {
        for (const c of this.getZhCharCandidates(rawLower)) {
          pushLowerZh(c.text);
        }
      } else {
        for (const p of this.getZhPhraseCandidates(rawLower)) {
          pushLowerZh(p.text);
        }
        const zhHyp = this.solveChineseHypothesis({
          tokenIndex: 0,
          raw: seg.raw,
          lower: rawLower,
          spaceBefore: false,
          isTrailing: false,
          streamStart: 0,
          streamEnd: seg.raw.length,
        });
        if (zhHyp) {
          for (const t of zhHyp.topTexts) {
            pushLowerZh(t);
          }
        }
      }
    }

    const rankedLower = rankByAiProbs(lowerWing, true);
    const options = [...upperWing, centerOpt, ...rankedLower];
    return {
      options,
      centerIndex: upperWing.length,
      enCount: upperWing.length,
      zhCount: rankedLower.length,
      targetMode: 'word',
      targetRaw: seg.raw,
      preferWholeTokenOnShift: isBrokenRawSkipToken || undefined,
    };
  }

  /**
   * Generate shape-diverse N-Best Xiaohe Chinese decodings over a short contiguous syllable run
   * (`raw`, 4..14 ASCII chars = 2..7 Chinese chars) for OpenJev cross-boundary lattice rescoring.
   * Preserves up to 2 candidates per distinct segmentation shape (`122` vs `221` vs `112` vs `22`)
   * so alternate word boundaries (e.g. `点|复制|调试` vs `颠覆|纸条|是`, `为|任务|里` vs `为人|物理`)
   * ALWAYS survive into the Top-8 options scored by Qwen2.5.
   */
  generateDiverseNBestChinese(
    raw: string,
    currentText: string,
    maxPaths = 12
  ): {
    alternatives: string[];
    alternativeSegments: Record<string, SpanSegmentBreakdownItem[]>;
  } {
    const lower = raw.toLowerCase();
    const n = lower.length;
    if (n < 4 || n > 14 || n % 2 !== 0 || this.adapter.hasIllegalPair(lower)) {
      return { alternatives: currentText ? [currentText] : [], alternativeSegments: {} };
    }

    interface NBestNode {
      score: number;
      sliceRaw: string;
      text: string;
      segShape: string;
      prev: NBestNode | null;
      splitTwo?: { raw1: string; text1: string; raw2: string; text2: string };
    }

    const BEAM = 96;
    const NB_CHAR_BASE = 15.2;
    const NB_PHRASE_BASE = 13.4;
    const NB_JOIN_PEN = -0.6;
    const NB_MULTI_BONUS = 2.4;

    const beams: NBestNode[][] = Array.from({ length: n + 1 }, () => []);
    beams[0].push({ score: 0, sliceRaw: '', text: '', segShape: '', prev: null });

    const verifiedPhraseCache = new Map<string, boolean>();
    const isVerifiedCached = (rl: string, text: string): boolean => {
      const key = `${rl}\u0000${text}`;
      const cached = verifiedPhraseCache.get(key);
      if (cached !== undefined) return cached;
      const res = this.isVerifiedChinesePhrase(rl, text);
      verifiedPhraseCache.set(key, res);
      return res;
    };

    const materialize = (
      nd: NBestNode
    ): {
      full: string;
      segs: SpanSegmentBreakdownItem[];
    } => {
      const segs: SpanSegmentBreakdownItem[] = [];
      for (let p: NBestNode | null = nd; p && p.prev; p = p.prev) {
        if (p.splitTwo) {
          segs.push({ raw: p.splitTwo.raw2, text: p.splitTwo.text2 });
          segs.push({ raw: p.splitTwo.raw1, text: p.splitTwo.text1 });
        } else {
          const rl = p.sliceRaw.toLowerCase();
          const chars = [...p.text];
          if (rl.length === 4 && chars.length === 2 && !isVerifiedCached(rl, p.text)) {
            segs.push({ raw: p.sliceRaw.slice(2, 4), text: chars[1] });
            segs.push({ raw: p.sliceRaw.slice(0, 2), text: chars[0] });
          } else {
            segs.push({ raw: p.sliceRaw, text: p.text });
          }
        }
      }
      segs.reverse();
      return { full: segs.map((s) => s.text).join(''), segs };
    };

    const attachSegmentAlternatives = (segs: SpanSegmentBreakdownItem[]): void => {
      for (let idx = 0; idx < segs.length; idx++) {
        const s = segs[idx];
        if (s.alternatives) continue;
        const rl = s.raw.toLowerCase();
        if (this.adapter.isCodeString(rl) && rl.length === 2) {
          const left = idx > 0 ? segs[idx - 1] : undefined;
          const right = idx + 1 < segs.length ? segs[idx + 1] : undefined;
          s.alternatives = this.buildPromoted1CharAlts(
            rl,
            s.text,
            {
              leftRaw: left?.raw,
              leftText: left?.text,
              rightRaw: right?.raw,
              rightText: right?.text,
            },
            [],
            16
          );
        } else if (this.adapter.isCodeString(rl) && rl.length >= 4 && rl.length % 2 === 0) {
          const segAlts = [s.text];
          const segSeen = new Set<string>([s.text]);
          const addAlt = (t: string) => {
            if (t && !segSeen.has(t) && segAlts.length < 16) {
              segSeen.add(t);
              segAlts.push(t);
            }
          };
          for (const p of this.getZhPhraseCandidates(rl).slice(0, 10)) {
            addAlt(p.text);
          }
          if (rl.length === 4) {
            for (const pair of this.getCompositional2CharCandidates(rl, segSeen, 10, s.text)) {
              addAlt(pair);
            }
          }
          s.alternatives = segAlts;
          const dictInfo = this.getVerifiedDictPhraseInfo(rl, s.text);
          if (dictInfo.isDictPhrase !== undefined) s.isDictPhrase = dictInfo.isDictPhrase;
          if (dictInfo.dictPhrases) s.dictPhrases = dictInfo.dictPhrases;
        } else {
          s.alternatives = [s.text];
        }
      }
    };

    const countDictPhrases = (segs: SpanSegmentBreakdownItem[]): number => {
      let count = 0;
      for (const s of segs) {
        if (s.raw.length >= 4 && [...s.text].length >= 2) {
          if (
            s.isDictPhrase === true ||
            (s.isDictPhrase === undefined &&
              isVerifiedCached(s.raw.toLowerCase(), s.text))
          ) {
            count++;
          }
        }
      }
      return count;
    };

    for (let pos = 0; pos < n; pos += 2) {
      const cur = beams[pos];
      if (cur.length === 0) continue;

      // 1-char edges (top 10 unigram chars + neighbor-promoted bigram/phrase chars per syllable)
      const syl2 = lower.slice(pos, pos + 2);
      const raw2 = raw.slice(pos, pos + 2);
      const baseChars = this.getZhCharCandidates(syl2);
      const promotedChars = this.findPromotedNeighborChars(syl2, baseChars, {
        leftRaw: pos >= 2 ? lower.slice(pos - 2, pos) : undefined,
        rightRaw: pos + 4 <= n ? lower.slice(pos + 2, pos + 4) : undefined,
      });
      const charCandByText = new Map<string, ScoredCandidate>();
      for (const c of baseChars) {
        if (!charCandByText.has(c.text)) charCandByText.set(c.text, c);
      }
      const charCands = baseChars.slice(0, 10);
      const seenCharEdge = new Set(charCands.map((c) => c.text));
      for (const pch of promotedChars) {
        if (seenCharEdge.has(pch)) continue;
        const found = charCandByText.get(pch);
        if (found) {
          seenCharEdge.add(pch);
          charCands.push(found);
          if (charCands.length >= 14) break;
        }
      }
      for (const prev of cur) {
        for (const c of charCands) {
          const bg = prev.text
            ? scoreChineseBigram(prev.text, c.text, true) * 2.0 +
              this.userLexicon.getBigramBoost(prev.text, syl2, c.text)
            : 0;
          const ns = prev.score + (c.score - NB_CHAR_BASE) + (pos > 0 ? NB_JOIN_PEN : 0) + bg;
          beams[pos + 2].push({
            score: ns,
            sliceRaw: raw2,
            text: c.text,
            segShape: `${prev.segShape}1`,
            prev,
          });
        }
      }

      // Multi-char verified phrase edges (len 2..4 chars), plus explicit 1+1 compositional
      // decompositions whenever a 4-key dictionary phrase exists so Pass 1 can split phrases like
      // 证据 -> 整|句, 大腕 -> 打|完, 举手 -> 句|首, 末尾 -> 末|未, 吱声 -> 只|剩, 简直 -> 剪|枝
      // without collapsing non-dictionary 1+1 slots into bogus 4-key pseudo-phrases!
      const maxEdge = Math.min(8, n - pos);
      for (let el = 4; el <= maxEdge; el += 2) {
        const sub = lower.slice(pos, pos + el);
        const subRaw = raw.slice(pos, pos + el);
        const phraseCands = this.getZhPhraseCandidates(sub).slice(0, 6);
        const seenEdge = new Set(phraseCands.map((p) => p.text));
        if (el === 6 || el === 8) {
          for (const pc of this.getProductiveChineseConstructionCandidates(sub).slice(0, 4)) {
            if (!seenEdge.has(pc.text)) {
              seenEdge.add(pc.text);
              phraseCands.push(pc);
            }
          }
        }
        if (phraseCands.length === 0 && el !== 4) continue;

        if (phraseCands.length > 0) {
          const cc = el / 2;
          const bonus = (cc - 2) * NB_MULTI_BONUS;
          for (const prev of cur) {
            for (const p of phraseCands) {
              const bg = prev.text
                ? scoreChineseBigram(prev.text, p.text, true) +
                  this.userLexicon.getBigramBoost(prev.text, sub, p.text)
                : 0;
              const ns = prev.score + (p.score - NB_PHRASE_BASE) + bonus + bg;
              beams[pos + el].push({
                score: ns,
                sliceRaw: subRaw,
                text: p.text,
                segShape: `${prev.segShape}${cc}`,
                prev,
              });
            }
          }
        }

        if (el === 4) {
          const syl1 = sub.slice(0, 2);
          const syl2 = sub.slice(2, 4);
          const c1s = this.getZhCharCandidates(syl1).slice(0, 14);
          const c2s = this.getZhCharCandidates(syl2).slice(0, 14);
          const compPairs: Array<{
            text: string;
            c1: string;
            c2: string;
            rankScore: number;
            edgeScore: number;
          }> = [];
          const seenComp = new Set(phraseCands.map((p) => p.text));
          const compCap = phraseCands.length > 0 ? Math.min(phraseCands[0].score - 0.35, 8.2) : 8.2;
          const pushCompPair = (t1: string, s1: number, t2: string, s2: number): void => {
            const pairText = t1 + t2;
            if (seenComp.has(pairText)) return;
            seenComp.add(pairText);
            const bgPair = scoreChineseBigram(t1, t2, true);
            const rankScore = s1 + s2 + bgPair * 4.0;
            const edgeScore = Math.min(compCap, s1 + s2 - 17.55 + bgPair * 4.0);
            compPairs.push({ text: pairText, c1: t1, c2: t2, rankScore, edgeScore });
          };
          if (phraseCands.length > 0) {
            for (const c1 of c1s) {
              for (const c2 of c2s) {
                pushCompPair(c1.text, c1.score, c2.text, c2.score);
              }
            }
          }
          const full1 = this.getLexiconChars(syl1)?.slice(0, 32) ?? [];
          const full2 = this.getLexiconChars(syl2)?.slice(0, 32) ?? [];
          for (const [t1, s1] of full1) {
            for (const [t2, s2] of full2) {
              if (scoreChineseBigram(t1, t2, true) > 0) {
                pushCompPair(t1, s1, t2, s2);
              }
            }
          }
          if (compPairs.length === 0) continue;
          compPairs.sort((a, b) => b.rankScore - a.rankScore);
          const selectedComps = this.selectDiverseCompositionalPairs(
            compPairs,
            phraseCands.length > 0 ? 10 : 4
          );

          const raw1 = subRaw.slice(0, 2);
          const raw2 = subRaw.slice(2, 4);
          for (const prev of cur) {
            for (const cp of selectedComps) {
              const bg = prev.text
                ? scoreChineseBigram(prev.text, cp.c1, true) +
                  this.userLexicon.getBigramBoost(prev.text, syl1, cp.c1)
                : 0;
              const ns = prev.score + (cp.edgeScore - NB_PHRASE_BASE) + bg;
              beams[pos + 4].push({
                score: ns,
                sliceRaw: subRaw,
                text: cp.text,
                segShape: `${prev.segShape}11`,
                prev,
                splitTwo: { raw1, text1: cp.c1, raw2, text2: cp.c2 },
              });
            }
          }
        }
      }

      // Prune intermediate DP beams while preserving both shape diversity and secondary
      // multi-char dictionary phrases (e.g. 耗时 behind 好事 in 总耗时超).
      for (let t = pos + 2; t <= Math.min(n, pos + 8); t += 2) {
        if (beams[t].length <= BEAM) continue;
        beams[t].sort((a, b) => b.score - a.score);
        const kept: NBestNode[] = [];
        const seenFull = new Set<string>();
        const shapeKept = new Map<string, number>();
        const phraseKept = new Map<string, number>();
        const overflow: NBestNode[] = [];
        for (const nd of beams[t]) {
          const { full, segs } = materialize(nd);
          const dictCount = countDictPhrases(segs);
          const fullKey = dictCount > 0 ? `${full}#d${dictCount}` : full;
          if (seenFull.has(fullKey)) continue;
          seenFull.add(fullKey);
          const sc = shapeKept.get(nd.segShape) ?? 0;
          const multi = segs.filter((s) => s.raw.length >= 4).map((s) => s.text);
          const pk = multi.length > 0 ? `${nd.segShape}:${multi.join('|')}` : '';
          const pc = pk ? phraseKept.get(pk) ?? 0 : 0;
          if (sc < 12 && (!pk || pc < 4)) {
            shapeKept.set(nd.segShape, sc + 1);
            if (pk) phraseKept.set(pk, pc + 1);
            kept.push(nd);
            if (kept.length >= BEAM) break;
          } else {
            overflow.push(nd);
          }
        }
        for (const nd of overflow) {
          if (kept.length >= BEAM) break;
          kept.push(nd);
        }
        beams[t] = kept;
      }
    }

    const endNodes = beams[n];
    endNodes.sort((a, b) => b.score - a.score);

    const alternatives: string[] = [];
    const alternativeSegments: Record<string, SpanSegmentBreakdownItem[]> = {};
    const seen = new Set<string>();

    if (currentText) {
      alternatives.push(currentText);
      seen.add(currentText);
    }

    const bestEndScore = endNodes[0]?.score ?? -Infinity;
    const shapeCount = new Map<string, number>();
    const shapePhraseCount = new Map<string, number>();
    const getPhraseSig = (shape: string, segs: SpanSegmentBreakdownItem[]): string => {
      const multi = segs.filter((s) => s.raw.length >= 4).map((s) => s.text);
      return multi.length > 0 ? `${shape}:${multi.join('|')}` : '';
    };

    const recordAlternativeSegments = (full: string, segs: SpanSegmentBreakdownItem[]): void => {
      const existing = alternativeSegments[full];
      if (!existing) {
        attachSegmentAlternatives(segs);
        alternativeSegments[full] = segs;
        return;
      }
      if (countDictPhrases(segs) > countDictPhrases(existing)) {
        attachSegmentAlternatives(segs);
        alternativeSegments[full] = segs;
      }
    };

    // Pass 1a: reserve 1 best candidate per distinct competitive segShape (score within 3.6 of top,
    // capped at up to 5 shapes) right at the front of `alternatives` so even Android's Top-8 mobile
    // fast profile ALWAYS sees competing phrase boundaries alongside the top lexical variants.
    const pass1aCap = Math.max(1, Math.min(5, maxPaths - 3, Math.ceil(maxPaths * 0.55)));
    for (const nd of endNodes) {
      if (nd.score < bestEndScore - 3.6) break;
      const { full, segs } = materialize(nd);
      recordAlternativeSegments(full, segs);
      if (seen.has(full)) continue;
      if ((shapeCount.get(nd.segShape) ?? 0) >= 1) continue;
      seen.add(full);
      shapeCount.set(nd.segShape, 1);
      const sig = getPhraseSig(nd.segShape, segs);
      if (sig) shapePhraseCount.set(sig, (shapePhraseCount.get(sig) ?? 0) + 1);
      attachSegmentAlternatives(alternativeSegments[full]);
      alternatives.push(full);
      if (alternatives.length >= pass1aCap || alternatives.length >= maxPaths) break;
    }

    // Pass 1b: fill remaining competitive slots while capping per segShape (4..6) and per-phrase-combo (2)
    // so secondary dictionary phrases (e.g. 耗时 behind 好事) & compositional variants survive alongside cross-boundary winners.
    const pass1bMaxPerShape = maxPaths >= 14 ? 6 : 4;
    const pass1bMaxDrop = maxPaths >= 14 ? 4.2 : 2.2;
    if (alternatives.length < maxPaths) {
      for (const nd of endNodes) {
        if (nd.score < bestEndScore - pass1bMaxDrop) break;
        const { full, segs } = materialize(nd);
        recordAlternativeSegments(full, segs);
        if (seen.has(full)) continue;
        const sc = shapeCount.get(nd.segShape) ?? 0;
        if (sc >= pass1bMaxPerShape) continue;
        const sig = maxPaths >= 14 ? getPhraseSig(nd.segShape, segs) : '';
        if (sig && (shapePhraseCount.get(sig) ?? 0) >= 3) continue;
        seen.add(full);
        shapeCount.set(nd.segShape, sc + 1);
        if (sig) shapePhraseCount.set(sig, (shapePhraseCount.get(sig) ?? 0) + 1);
        attachSegmentAlternatives(alternativeSegments[full]);
        alternatives.push(full);
        if (alternatives.length >= maxPaths) break;
      }
    }

    // Pass 2: fill any remaining slots unconditionally by top lattice score
    if (alternatives.length < maxPaths) {
      for (const nd of endNodes) {
        const { full, segs } = materialize(nd);
        recordAlternativeSegments(full, segs);
        if (seen.has(full)) continue;
        seen.add(full);
        attachSegmentAlternatives(alternativeSegments[full]);
        alternatives.push(full);
        if (alternatives.length >= maxPaths) break;
      }
    }

    if (currentText && alternativeSegments[currentText]) {
      attachSegmentAlternatives(alternativeSegments[currentText]);
    }

    return { alternatives, alternativeSegments };
  }

  /**
   * Generate high-value 1-key QWERTY adjacent-key typo phrase candidates for a pure-Shuangpin
   * Chinese span (e.g. `uutufa` "输突发" -> `uurufa` "输入法", `yguutufa` "用输突发" -> "用输入法").
   * Runs in O(L * 5) hash lookups (~0.05ms) and feeds strictly dictionary-verified phrases into
   * OpenJev's Pass-1 span choices with `typoAlternatives` confidence gating (0% hallucination).
   */
  private findQwertyTypoSpanAlternatives(
    combinedRaw: string,
    currentText: string,
    windowSegments: DecodedSegment[],
    maxResults = 4
  ): Array<{ text: string; score: number; breakdown: SpanSegmentBreakdownItem[] }> {
    const rawLower = combinedRaw.toLowerCase();
    const rawLen = rawLower.length;
    if (rawLen < 4 || rawLen > 14 || rawLen % 2 !== 0) return [];
    const currentChars = [...currentText];
    const totalChars = rawLen / 2;
    if (currentChars.length !== totalChars) return [];

    // Track single-segment dict phrases inside this window so we don't needlessly mutate
    // already-solid 2-char phrases inside longer spans
    const dictRangeSet = new Set<string>();
    let segRawCursor = 0;
    for (const seg of windowSegments) {
      const len = seg.raw.length;
      if (seg.lang === 'zh' && seg.isDictPhrase) {
        dictRangeSet.add(`${segRawCursor}:${segRawCursor + len}`);
      }
      segRawCursor += len;
    }

    const buildSliceBreakdown = (startChar: number, endChar: number): SpanSegmentBreakdownItem[] => {
      const items: SpanSegmentBreakdownItem[] = [];
      for (let c = startChar; c < endChar; c++) {
        const ch = currentChars[c];
        const r = rawLower.slice(c * 2, c * 2 + 2);
        items.push({
          raw: r,
          text: ch,
          alternatives: [ch],
          isDictPhrase: false,
        });
      }
      return items;
    };

    const bestByText = new Map<
      string,
      { text: string; score: number; breakdown: SpanSegmentBreakdownItem[] }
    >();

    const recordCandidate = (
      text: string,
      score: number,
      breakdown: SpanSegmentBreakdownItem[]
    ): void => {
      if (!text || text === currentText) return;
      const existing = bestByText.get(text);
      if (!existing || score > existing.score) {
        bestByText.set(text, { text, score, breakdown });
      }
    };

    // 1. Whole-span 1-key QWERTY substitution for 2..4 char spans (rawLen 4, 6, 8)
    if (rawLen <= 8) {
      const minFreq = totalChars >= 3 ? 3.5 : 6.0;
      const lenBonus = totalChars >= 3 ? 2.8 : 0;
      for (let p = 0; p < rawLen; p++) {
        const origCh = rawLower[p];
        const neighbors = getQwertyAdjacentKeys(origCh);
        if (neighbors.length === 0) continue;
        const pairStart = p & ~1;
        for (const nb of neighbors) {
          if (!this.adapter.isValidCodeChar(nb)) continue;
          const mutatedPair =
            p === pairStart
              ? nb + rawLower[pairStart + 1]
              : rawLower[pairStart] + nb;
          if (!this.adapter.isValidPair(mutatedPair)) continue;
          const mutatedRaw = rawLower.slice(0, p) + nb + rawLower.slice(p + 1);
          const canon = this.adapter.toCanonicalSequence(mutatedRaw) ?? mutatedRaw;
          const entries = this.lexicon.phrases[canon];
          if (!entries || entries.length === 0) continue;
          const keyDist = qwertyKeyDistance(origCh, nb);
          for (let e = 0; e < Math.min(2, entries.length); e++) {
            const [phrase, freq] = entries[e];
            if (freq < minFreq) break;
            if ([...phrase].length !== totalChars) continue;
            const score = freq + lenBonus - keyDist * 1.3;
            recordCandidate(phrase, score, [
              {
                raw: mutatedRaw,
                text: phrase,
                alternatives: [phrase],
                isDictPhrase: true,
                dictPhrases: [phrase],
                canonicalRaw: canon,
              },
            ]);
          }
        }
      }
    }

    // 2. Syllable-aligned sub-phrase 1-key QWERTY substitution inside longer spans (e.g. "用输突发" -> "用输入法")
    if (rawLen >= 6) {
      for (const subChars of [4, 3, 2]) {
        const subRawLen = subChars * 2;
        if (subRawLen >= rawLen) continue;
        const minFreq = subChars >= 3 ? 4.2 : 7.2;
        const lenBonus = subChars >= 3 ? 2.4 : -0.4;
        for (let subStart = 0; subStart <= rawLen - subRawLen; subStart += 2) {
          const subEnd = subStart + subRawLen;
          // Skip 2-char sub-spans that are ALREADY a solid single dictionary phrase
          if (subChars === 2 && dictRangeSet.has(`${subStart}:${subEnd}`)) continue;
          const subRaw = rawLower.slice(subStart, subEnd);
          const subCharStart = subStart / 2;
          const subCharEnd = subEnd / 2;
          const prefixText = currentChars.slice(0, subCharStart).join('');
          const suffixText = currentChars.slice(subCharEnd).join('');

          for (let p = 0; p < subRawLen; p++) {
            const origCh = subRaw[p];
            const neighbors = getQwertyAdjacentKeys(origCh);
            if (neighbors.length === 0) continue;
            const pairStart = p & ~1;
            for (const nb of neighbors) {
              if (!this.adapter.isValidCodeChar(nb)) continue;
              const mutatedPair =
                p === pairStart
                  ? nb + subRaw[pairStart + 1]
                  : subRaw[pairStart] + nb;
              if (!this.adapter.isValidPair(mutatedPair)) continue;
              const mutatedSub = subRaw.slice(0, p) + nb + subRaw.slice(p + 1);
              const canon = this.adapter.toCanonicalSequence(mutatedSub) ?? mutatedSub;
              const entries = this.lexicon.phrases[canon];
              if (!entries || entries.length === 0) continue;
              const [phrase, freq] = entries[0];
              if (freq < minFreq) continue;
              if ([...phrase].length !== subChars) continue;
              const fullText = prefixText + phrase + suffixText;
              const keyDist = qwertyKeyDistance(origCh, nb);
              const score = freq + lenBonus - keyDist * 1.3;
              recordCandidate(fullText, score, [
                ...buildSliceBreakdown(0, subCharStart),
                {
                  raw: mutatedSub,
                  text: phrase,
                  alternatives: [phrase],
                  isDictPhrase: true,
                  dictPhrases: [phrase],
                  canonicalRaw: canon,
                },
                ...buildSliceBreakdown(subCharEnd, totalChars),
              ]);
            }
          }
        }
      }
    }

    return Array.from(bestByText.values())
      .sort((a, b) => b.score - a.score)
      .slice(0, maxResults);
  }

  /**
   * Build diverse N-Best Chinese lattice span candidates (`RescoreSpanCandidate[]`) across a
   * decoded clause so OpenJev Pass 1 can fix cross-boundary segmentation errors (e.g.
   * `颠覆|纸条|是` -> `点|复制|调试`, `为人|物理` -> `为|任务|里`, `冰柜|当道` -> `并|归档|到`)
   * and 1-key QWERTY mis-taps (e.g. `输突发` -> `输入法`) without touching any `userLocked`
   * or `pinnedChars` segments.
   */
  buildChineseSpanCandidates(
    segments: DecodedSegment[],
    maxSpans = 8,
    options?: { allowSingleDictPhrase?: boolean; enableNeighborKeyCorrection?: boolean }
  ): RescoreSpanCandidate[] {
    const isUnanchoredEnHomograph = (
      seg: DecodedSegment | undefined,
      segIdx: number
    ): boolean => {
      if (!seg || seg.lang !== 'en' || seg.userLocked || seg.isOneDrop) return false;
      if (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0) return false;
      if (seg.aiHadRightContext === true) return false;
      if (seg.raw !== seg.raw.toLowerCase()) return false;
      if (!isBilingualHomographRaw(seg.raw, this.pinyinScheme)) return false;
      const rl = seg.raw.toLowerCase();
      if (!this.adapter.isCodeString(rl) || rl.length !== 2 || this.adapter.hasIllegalPair(rl)) {
        return false;
      }
      const prev = segIdx > 0 ? segments[segIdx - 1] : undefined;
      const next = segIdx + 1 < segments.length ? segments[segIdx + 1] : undefined;
      return Boolean(
        (prev && prev.lang === 'zh' && !seg.spaceBefore) ||
          (next && next.lang === 'zh' && !next.spaceBefore)
      );
    };

    const segCharCount = (seg: DecodedSegment): number =>
      seg.lang === 'zh' ? [...seg.text].length : Math.floor(seg.raw.length / 2);

    const firstUnverifiedIdx = segments.findIndex(
      (s, idx) => !s.userLocked && (s.lang === 'zh' || isUnanchoredEnHomograph(s, idx)) && !s.aiPass2Verified
    );
    const firstNonSettledIdx = segments.findIndex(
      (s, idx) =>
        !s.userLocked &&
        (s.lang === 'zh' || isUnanchoredEnHomograph(s, idx)) &&
        !isSettledAiSegment(s, idx, segments.length, segments, this.pinyinScheme)
    );
    const tailAnchorIdx = firstUnverifiedIdx !== -1 ? firstUnverifiedIdx : firstNonSettledIdx;
    if (tailAnchorIdx === -1) return [];

    // Skip settled prefix segments strictly left of the active tail while allowing the
    // trailing 1-2 segments immediately adjacent to newly typed/unverified Chinese syllables
    // to participate in cross-boundary re-segmentation if needed.
    const minSettledBoundaryIdx =
      firstUnverifiedIdx !== -1 ? Math.max(0, firstUnverifiedIdx - 2) : tailAnchorIdx;

    const sliceQuanpinSegSyllables = (seg: DecodedSegment): string[] | null => {
      const syls = seg.syllables;
      const charLen = [...seg.text].length;
      if (!Array.isArray(syls) || syls.length !== charLen || charLen === 0) return null;
      const raw = seg.raw;
      const out: string[] = [];
      let cursor = 0;
      for (let si = 0; si < syls.length; si++) {
        const sylLower = syls[si].toLowerCase();
        if (!sylLower) return null;
        const start = cursor;
        let matched = 0;
        while (cursor < raw.length && matched < sylLower.length) {
          const ch = raw[cursor];
          if (ch === "'") {
            cursor++;
            continue;
          }
          if (ch.toLowerCase() !== sylLower[matched]) return null;
          cursor++;
          matched++;
        }
        if (matched !== sylLower.length) return null;
        if (si === syls.length - 1) {
          while (cursor < raw.length && raw[cursor] === "'") cursor++;
        }
        out.push(raw.slice(start, cursor));
      }
      if (cursor !== raw.length || out.join('') !== raw) return null;
      return out;
    };

    const isEligibleZh = (seg: DecodedSegment | undefined, segIdx: number): boolean => {
      if (!seg || seg.userLocked || seg.isOneDrop) return false;
      if (seg.lang === 'en') {
        return !this.isQuanpin && isUnanchoredEnHomograph(seg, segIdx);
      }
      if (seg.lang !== 'zh') return false;
      if (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0) return false;
      if (
        isSettledAiSegment(seg, segIdx, segments.length, segments, this.pinyinScheme) &&
        segIdx < minSettledBoundaryIdx
      ) {
        return false;
      }
      const charLen = [...seg.text].length;
      if (this.isQuanpin) {
        const canon = (seg.canonicalRaw ?? '').toLowerCase();
        return (
          canon.length >= 2 &&
          canon.length === charLen * 2 &&
          this.adapter.isCodeString(canon) &&
          !this.adapter.hasIllegalPair(canon) &&
          sliceQuanpinSegSyllables(seg) !== null
        );
      }
      const rl = seg.raw.toLowerCase();
      return (
        this.adapter.isCodeString(rl) &&
        rl.length >= 2 &&
        rl.length === charLen * 2 &&
        !this.adapter.hasIllegalPair(rl)
      );
    };

    const ANCHOR_BREAK_CHARS = new Set(['的', '了', '在', '是', '和', '与', '把', '将', '对', '从']);
    const rawSpans: Array<{
      span: RescoreSpanCandidate;
      priority: number;
    }> = [];
    const reservedIndices = new Set<number>();

    // 0. Dedicated 1-drop recovery span windows (non-slicing code-diverse Top-16 candidates)
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      const w = seg?.oneDropWindow;
      if (!seg || seg.lang !== 'zh' || !w || w.candidates.length < 2) continue;
      const startIdx = i - w.segsBefore;
      const endIdx = i + w.segsAfter;
      if (startIdx < 0 || endIdx >= segments.length || startIdx > endIdx) continue;
      let combinedRaw = '';
      let currentText = '';
      let blocked = false;
      let allSettled = true;
      let hasNeedSpanEval = false;
      for (let k = startIdx; k <= endIdx; k++) {
        const s = segments[k];
        if (
          !s ||
          s.lang !== 'zh' ||
          s.userLocked ||
          (s.pinnedChars && Object.keys(s.pinnedChars).length > 0) ||
          (k > startIdx && (s.spaceBefore || s.suppressedSpaceBefore))
        ) {
          blocked = true;
          break;
        }
        if (!isSettledAiSegment(s, k, segments.length, segments, this.pinyinScheme)) {
          allSettled = false;
        }
        const curRightLen = countRightNonPunctChars(segments, k);
        if (
          !s.aiPass2Verified ||
          (!s.aiHadRightContext && curRightLen > 0) ||
          (s.aiRightContextLen !== undefined && s.aiRightContextLen < 2 && curRightLen >= 2)
        ) {
          hasNeedSpanEval = true;
        }
        combinedRaw += s.raw;
        currentText += s.text;
      }
      if (blocked || allSettled || !hasNeedSpanEval || combinedRaw !== w.windowRaw) continue;
      let overlapsReserved = false;
      for (let k = startIdx; k <= endIdx; k++) {
        if (reservedIndices.has(k)) {
          overlapsReserved = true;
          break;
        }
      }
      if (overlapsReserved) continue;

      const alternatives: string[] = [];
      const alternativeSegments: Record<string, SpanSegmentBreakdownItem[]> = {};
      const seenAlt = new Set<string>();
      const currentBreakdown: SpanSegmentBreakdownItem[] = [];
      for (let k = startIdx; k <= endIdx; k++) {
        const s = segments[k];
        currentBreakdown.push({
          raw: s.raw,
          text: s.text,
          alternatives: s.alternatives.filter((a) => a !== s.raw || a === s.text),
          ...(s.isDictPhrase !== undefined ? { isDictPhrase: s.isDictPhrase } : {}),
          ...(s.dictPhrases ? { dictPhrases: s.dictPhrases } : {}),
          ...(s.canonicalRaw ? { canonicalRaw: s.canonicalRaw } : {}),
          ...(s.isOneDrop ? { isOneDrop: true } : {}),
        });
      }
      if (currentText) {
        alternatives.push(currentText);
        alternativeSegments[currentText] = currentBreakdown;
        seenAlt.add(currentText);
      }
      const MAX_ONE_DROP_SPAN_OPTIONS = 16;
      const asciiCand = w.candidates.find(
        (c) =>
          c.text &&
          /^[A-Za-z0-9_.'/-]+$/.test(c.text) &&
          (c.text === w.wholeTokenRaw || c.text === combinedRaw)
      );
      if (asciiCand && !alternativeSegments[asciiCand.text]) {
        alternativeSegments[asciiCand.text] = asciiCand.segments;
      }
      const reserveAsciiSlot = Boolean(asciiCand && !seenAlt.has(asciiCand.text));
      const cjkLimit = reserveAsciiSlot ? MAX_ONE_DROP_SPAN_OPTIONS - 1 : MAX_ONE_DROP_SPAN_OPTIONS;

      for (const cand of w.candidates) {
        if (!cand.text) continue;
        if (!alternativeSegments[cand.text]) {
          alternativeSegments[cand.text] = cand.segments;
        }
        if (seenAlt.has(cand.text)) continue;
        if (asciiCand && cand.text === asciiCand.text) continue;
        if (alternatives.length >= cjkLimit) continue;
        seenAlt.add(cand.text);
        alternatives.push(cand.text);
      }
      if (asciiCand && !seenAlt.has(asciiCand.text) && alternatives.length < MAX_ONE_DROP_SPAN_OPTIONS) {
        seenAlt.add(asciiCand.text);
        alternatives.push(asciiCand.text);
      }
      if (alternatives.length < 2) continue;

      for (let k = startIdx; k <= endIdx; k++) {
        reservedIndices.add(k);
      }
      rawSpans.push({
        priority: -1,
        span: {
          spanId: `span:${startIdx}..${endIdx}`,
          startSegIndex: startIdx,
          endSegIndex: endIdx,
          raw: combinedRaw,
          currentText,
          alternatives,
          alternativeSegments,
          isOneDropSpan: true,
        },
      });
    }

    const isEligibleCleanZh = (seg: DecodedSegment | undefined, segIdx: number): boolean =>
      !reservedIndices.has(segIdx) && isEligibleZh(seg, segIdx);

    const emitWindow = (startIdx: number, endIdx: number): void => {
      let combinedRaw = '';
      let currentText = '';
      let charLen = 0;
      let hasZhSeg = false;
      let hasUncertain = false;
      let hasNonSettled = false;
      let hasNeedSpanEval = false;
      for (let k = startIdx; k <= endIdx; k++) {
        const seg = segments[k];
        combinedRaw += seg.raw;
        currentText += seg.text;
        charLen += segCharCount(seg);
        if (seg.lang === 'zh') hasZhSeg = true;
        if (seg.uncertain) hasUncertain = true;
        if (!isSettledAiSegment(seg, k, segments.length, segments, this.pinyinScheme)) {
          hasNonSettled = true;
        }
        const curRightLen = countRightNonPunctChars(segments, k);
        if (
          !seg.aiPass2Verified ||
          (!seg.aiHadRightContext && curRightLen > 0) ||
          (seg.aiRightContextLen !== undefined && seg.aiRightContextLen < 2 && curRightLen >= 2)
        ) {
          hasNeedSpanEval = true;
        }
      }
      if (!hasZhSeg || !hasNonSettled || !hasNeedSpanEval) return;
      if (charLen < 2 || charLen > 7) return;

      const windowSegs = segments.slice(startIdx, endIdx + 1);
      const allowNeighborKey =
        !this.isQuanpin &&
        (options?.enableNeighborKeyCorrection ?? this.isNeighborKeyCorrectionEnabled());
      const typoCands = allowNeighborKey
        ? this.findQwertyTypoSpanAlternatives(
            combinedRaw,
            currentText,
            windowSegs,
            4
          )
        : [];

      // Skip single 1-char segments (per-slot scoring) AND 2-char verified low-ambiguity
      // dict phrases UNLESS post-edit/stabilize re-scoring is explicitly active.
      if (
        startIdx === endIdx &&
        (charLen < 2 ||
          (charLen <= 2 &&
            segments[startIdx].isDictPhrase === true &&
            !segments[startIdx].uncertain &&
            !options?.allowSingleDictPhrase))
      ) {
        return;
      }

      let rawAlts: string[];
      let alternativeSegments: Record<string, SpanSegmentBreakdownItem[]>;
      const syllableChars: string[][] = [];
      const syllableRaws: string[] = [];
      const syllableCanonicalRaws: string[] = [];
      if (this.isQuanpin) {
        const sylRawSlices: string[] = [];
        let combinedCanon = '';
        for (const ws of windowSegs) {
          const slices = sliceQuanpinSegSyllables(ws);
          if (!slices || !ws.canonicalRaw) return;
          sylRawSlices.push(...slices);
          combinedCanon += ws.canonicalRaw.toLowerCase();
        }
        for (let si = 0; si < sylRawSlices.length && si * 2 + 2 <= combinedCanon.length; si++) {
          const canonSyl = combinedCanon.slice(si * 2, si * 2 + 2);
          const chars = (this.getLexiconChars(canonSyl) ?? []).map((entry) => entry[0]);
          if (chars.length === 0) {
            syllableChars.length = 0;
            break;
          }
          syllableRaws.push(sylRawSlices[si]);
          syllableCanonicalRaws.push(canonSyl);
          syllableChars.push(chars);
        }
        const nbest = this.generateDiverseNBestChinese(combinedCanon, currentText, 16);
        rawAlts = nbest.alternatives;
        alternativeSegments = {};
        for (const [altText, items] of Object.entries(nbest.alternativeSegments)) {
          let sylCursor = 0;
          let valid = true;
          const remapped: SpanSegmentBreakdownItem[] = [];
          for (const item of items) {
            const sylCount = Math.floor(item.raw.length / 2);
            if (sylCount <= 0 || sylCursor + sylCount > sylRawSlices.length) {
              valid = false;
              break;
            }
            const physRaw = sylRawSlices.slice(sylCursor, sylCursor + sylCount).join('');
            sylCursor += sylCount;
            remapped.push({
              ...item,
              raw: physRaw,
              canonicalRaw: item.raw.toLowerCase(),
            });
          }
          if (valid && sylCursor === sylRawSlices.length) {
            alternativeSegments[altText] = remapped;
          }
        }
      } else {
        const lowerCombined = combinedRaw.toLowerCase();
        if (lowerCombined.length === charLen * 2) {
          for (let ci = 0; ci < lowerCombined.length; ci += 2) {
            const physSyl = lowerCombined.slice(ci, ci + 2);
            const chars = (this.getLexiconChars(physSyl) ?? []).map((entry) => entry[0]);
            if (chars.length === 0) {
              syllableChars.length = 0;
              break;
            }
            syllableRaws.push(combinedRaw.slice(ci, ci + 2));
            syllableChars.push(chars);
          }
        }
        const nbest = this.generateDiverseNBestChinese(combinedRaw, currentText, 16);
        rawAlts = nbest.alternatives;
        alternativeSegments = nbest.alternativeSegments;
      }

      // Reserve slots inside the 16-option OpenJev cap so high-value QWERTY adjacent-key typo
      // phrases (e.g. "输入法" for "输突发") are NEVER crowded out by low-rank exact homophones!
      const newTypoCands = typoCands.filter((tc) => !rawAlts.includes(tc.text));
      const typoTexts: string[] = [];
      const maxExact = Math.max(1, 16 - newTypoCands.length);
      const alternatives = rawAlts.slice(0, maxExact);
      for (const tc of newTypoCands) {
        if (alternatives.length >= 16) break;
        alternatives.push(tc.text);
        alternativeSegments[tc.text] = tc.breakdown;
        typoTexts.push(tc.text);
      }
      if (alternatives.length < 2) return;

      const isMultiSeg = endIdx > startIdx;
      const priority = (hasUncertain ? 0 : 2) + (isMultiSeg ? 0 : 1);
      const hasValidSyllables =
        syllableChars.length === charLen && syllableRaws.length === charLen;
      rawSpans.push({
        priority,
        span: {
          spanId: `span:${startIdx}..${endIdx}`,
          startSegIndex: startIdx,
          endSegIndex: endIdx,
          raw: combinedRaw,
          currentText,
          alternatives,
          alternativeSegments,
          ...(typoTexts.length > 0 ? { typoAlternatives: typoTexts } : {}),
          ...(hasValidSyllables ? { syllableChars, syllableRaws } : {}),
          ...(hasValidSyllables && syllableCanonicalRaws.length === charLen
            ? { syllableCanonicalRaws }
            : {}),
        },
      });
    };

    // Walk contiguous runs of eligible pure-Xiaohe Chinese segments
    let i = 0;
    while (i < segments.length) {
      if (!isEligibleCleanZh(segments[i], i)) {
        i++;
        continue;
      }
      let j = i;
      while (
        j + 1 < segments.length &&
        !segments[j + 1].spaceBefore &&
        !segments[j + 1].suppressedSpaceBefore &&
        isEligibleCleanZh(segments[j + 1], j + 1)
      ) {
        j++;
      }

      // Partition run [i..j] into clean 3..6 (up to 7 for lone 1-char tails) char windows
      // aligned on segment boundaries, keeping uncertain clusters and settled-to-uncertain pairs intact.
      let winStart = i;
      let winChars = 0;
      let winHasUncertain = false;
      let winHasNonSettled = false;
      const recomputeWinFlags = (fromIdx: number, toIdx: number): void => {
        winHasUncertain = false;
        winHasNonSettled = false;
        for (let w = fromIdx; w <= toIdx; w++) {
          if (segments[w].uncertain) winHasUncertain = true;
          if (!isSettledAiSegment(segments[w], w, segments.length, segments, this.pinyinScheme)) {
            winHasNonSettled = true;
          }
        }
      };

      for (let k = i; k <= j; k++) {
        const segChars = segCharCount(segments[k]);
        const segUnc = Boolean(segments[k].uncertain);
        const segNonSettled = !isSettledAiSegment(segments[k], k, segments.length, segments, this.pinyinScheme);
        let remainingFromK = 0;
        let remainingToAnchor = 0;
        let hitAnchor = false;
        for (let r = k; r <= j; r++) {
          const rLen = segCharCount(segments[r]);
          remainingFromK += rLen;
          if (!hitAnchor) {
            remainingToAnchor += rLen;
            if (ANCHOR_BREAK_CHARS.has(segments[r].text) && remainingToAnchor >= 2) {
              hitAnchor = true;
            }
          }
        }

        // Trim older settled prefix segments before splitting/overflow so settled boundary segments
        // immediately left of an uncertain cluster (e.g. 回想 + 之删除, 地 + 一个资的) remain
        // eligible to co-participate in Pass 1 whenever they fit cleanly inside 6 chars.
        while (
          !winHasNonSettled &&
          winStart < k - 1 &&
          winChars + remainingToAnchor > 6 &&
          isSettledAiSegment(segments[winStart], winStart, segments.length, segments, this.pinyinScheme)
        ) {
          winChars -= segCharCount(segments[winStart]);
          winStart++;
          recomputeWinFlags(winStart, k - 1);
        }

        // Break cleanly before an uncertain cluster when the confident prefix is genuinely large/independent
        // (`winChars + remainingToAnchor > 6`), without splitting apart coupled settled/confident stems
        // like `是+处在+那里+呢` or `回想+之删除` that fit in one window.
        if (
          winChars >= 2 &&
          !winHasUncertain &&
          segUnc &&
          remainingFromK >= 2 &&
          winChars + remainingToAnchor > 6
        ) {
          emitWindow(winStart, k - 1);
          winStart = k;
          winChars = segChars;
          winHasUncertain = segUnc;
          winHasNonSettled = segNonSettled;
          continue;
        }

        // Avoid stranding a single 1-char tail segment alone at the end of a run
        // (`generateDiverseNBestChinese` supports up to 7 chars / 14 keys).
        const maxWinChars = k === j && segChars === 1 ? 7 : 6;
        while (
          winChars > 0 &&
          winChars + segChars > maxWinChars &&
          winStart < k &&
          isSettledAiSegment(segments[winStart], winStart, segments.length, segments, this.pinyinScheme)
        ) {
          winChars -= segCharCount(segments[winStart]);
          winStart++;
          recomputeWinFlags(winStart, k - 1);
        }

        if (winChars > 0 && winChars + segChars > maxWinChars) {
          emitWindow(winStart, k - 1);
          winStart = k;
          winChars = segChars;
          winHasUncertain = segUnc;
          winHasNonSettled = segNonSettled;
        } else {
          winChars += segChars;
          if (segUnc) winHasUncertain = true;
          if (segNonSettled) winHasNonSettled = true;
          const remainingAfterK = remainingFromK - segChars;
          // Prefer natural clause sub-breaks after 4..5 chars on high-frequency anchor words,
          // without stranding a lone 1-char segment at the end of the run.
          if (
            k < j &&
            remainingAfterK >= 2 &&
            winChars >= 4 &&
            (ANCHOR_BREAK_CHARS.has(segments[k].text) || (!segUnc && segChars >= 3))
          ) {
            emitWindow(winStart, k);
            winStart = k + 1;
            winChars = 0;
            winHasUncertain = false;
            winHasNonSettled = false;
          }
        }
      }
      if (winStart <= j && winChars > 0) {
        emitWindow(winStart, j);
      }

      i = j + 1;
    }

    if (rawSpans.length > maxSpans) {
      rawSpans.sort(
        (a, b) => a.priority - b.priority || b.span.startSegIndex - a.span.startSegIndex
      );
      rawSpans.length = maxSpans;
      rawSpans.sort((a, b) => a.span.startSegIndex - b.span.startSegIndex);
    }

    return rawSpans.map((r) => r.span);
  }

  /**
   * Build a clean `DecodedSegment` with full ranked alternatives (including compositional 2-char
   * pairs) from a re-segmented `{ raw, text }` item returned by an OpenJev `RescoreSpanPatch`.
   */
  buildDecodedSegmentFromRawText(
    id: string,
    raw: string,
    text: string,
    spaceBefore: boolean,
    opts?: {
      preferredAlts?: string[];
      leftRaw?: string;
      leftText?: string;
      rightRaw?: string;
      rightText?: string;
      canonicalRaw?: string;
      isOneDrop?: boolean;
    }
  ): DecodedSegment {
    const lower = raw.toLowerCase();
    const canonLower = opts?.canonicalRaw?.toLowerCase() ?? '';
    const isAscii = /^[\x00-\x7F]+$/.test(text);
    const codeForZh =
      !isAscii &&
      opts?.isOneDrop &&
      this.adapter.isCodeString(canonLower) &&
      canonLower.length >= 2 &&
      canonLower.length % 2 === 0 &&
      !this.adapter.hasIllegalPair(canonLower)
        ? canonLower
        : lower;
    let alts: string[] = [];
    let dictInfo: { isDictPhrase?: boolean; dictPhrases?: string[] } = {};

    if (this.adapter.isCodeString(codeForZh) && codeForZh.length === 2 && !isAscii) {
      alts = this.buildPromoted1CharAlts(
        codeForZh,
        text,
        opts
          ? {
              leftRaw: opts.leftRaw,
              leftText: opts.leftText,
              rightRaw: opts.rightRaw,
              rightText: opts.rightText,
            }
          : undefined,
        opts?.preferredAlts ?? [],
        16
      );
    } else {
      alts = [text];
      const seen = new Set<string>([text]);
      const pushAlt = (t: string): void => {
        if (t && !seen.has(t)) {
          seen.add(t);
          alts.push(t);
        }
      };
      if (opts?.preferredAlts) {
        for (const pa of opts.preferredAlts) pushAlt(pa);
      }
      if (this.adapter.isCodeString(codeForZh) && codeForZh.length >= 4 && codeForZh.length % 2 === 0 && !isAscii) {
        for (const p of this.getZhPhraseCandidates(codeForZh).slice(0, 12)) {
          pushAlt(p.text);
        }
        if (codeForZh.length === 4) {
          for (const pair of this.getCompositional2CharCandidates(codeForZh, seen, 10, text)) {
            pushAlt(pair);
          }
        }
        dictInfo = this.getVerifiedDictPhraseInfo(codeForZh, text);
      }
    }

    const finalAlts = ensureRawFallback(alts, raw);
    return {
      id,
      raw,
      text,
      lang: isAscii ? 'en' : 'zh',
      alternatives: finalAlts,
      selectedIndex: 0,
      confidence: 0.85,
      uncertain: false,
      userLocked: false,
      spaceBefore,
      patched: true,
      ...dictInfo,
      ...(opts?.isOneDrop && !isAscii ? { isOneDrop: true } : {}),
      ...(opts?.canonicalRaw && !isAscii ? { canonicalRaw: opts.canonicalRaw } : {}),
    };
  }

  /**
   * Detect all previously learned UserLexicon words that surfaced in Layer 1 output
   * for a decoded clause (both direct segments and 2..4-char Chinese spans).
   */
  findSurfacedUserWords(segments: DecodedSegment[]): SurfacedUserWord[] {
    const found: SurfacedUserWord[] = [];
    const seen = new Set<string>();
    let rawOffset = 0;

    // 1. Direct segment matches (covers zh chars/phrases and EN/raw user overrides, skipping 1-drop odd CJK)
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      const rawLower = seg.raw.toLowerCase();
      const prevText = i > 0 ? segments[i - 1].text : undefined;
      const isOddOrOneDropZh =
        seg.lang === 'zh' &&
        (Boolean(seg.isOneDrop) || rawLower.length % 2 === 1 || this.adapter.hasIllegalPair(rawLower));
      if (!isOddOrOneDropZh && this.userLexicon.hasLearnedWord(rawLower, seg.text)) {
        const key = `${rawOffset}:${rawLower}:${seg.text}`;
        if (!seen.has(key)) {
          seen.add(key);
          found.push({
            raw: rawLower,
            text: seg.text,
            prevText,
            rawStart: rawOffset,
            rawEnd: rawOffset + seg.raw.length,
          });
        }
      }
      rawOffset += seg.raw.length;
    }

    // 2. Contiguous 2..4-char pure-Xiaohe spans (catches user phrases that appeared across segments)
    let segIdx = 0;
    let curRawOffset = 0;
    while (segIdx < segments.length) {
      const seg = segments[segIdx];
      const rl = seg.raw.toLowerCase();
      const isPureZh =
        seg.lang === 'zh' &&
        this.adapter.isCodeString(rl) &&
        rl.length >= 2 &&
        rl.length === [...seg.text].length * 2;
      if (!isPureZh) {
        curRawOffset += seg.raw.length;
        segIdx++;
        continue;
      }

      const runRawStart = curRawOffset;
      const runPrevText = segIdx > 0 ? segments[segIdx - 1].text : undefined;
      let runRaw = rl;
      let runText = seg.text;
      curRawOffset += seg.raw.length;
      segIdx++;

      while (segIdx < segments.length && !segments[segIdx].spaceBefore) {
        const nextSeg = segments[segIdx];
        const nrl = nextSeg.raw.toLowerCase();
        if (
          nextSeg.lang !== 'zh' ||
          !this.adapter.isCodeString(nrl) ||
          nrl.length < 2 ||
          nrl.length !== [...nextSeg.text].length * 2
        ) {
          break;
        }
        runRaw += nrl;
        runText += nextSeg.text;
        curRawOffset += nextSeg.raw.length;
        segIdx++;
      }

      const chars = [...runText];
      const maxChars = Math.min(4, Math.floor(this.maxPhraseKeyLen / 2));
      for (let c = 0; c < chars.length; c++) {
        for (let len = 2; len <= maxChars && c + len <= chars.length; len++) {
          const subRaw = runRaw.slice(c * 2, (c + len) * 2);
          const subText = chars.slice(c, c + len).join('');
          if (this.userLexicon.hasLearnedWord(subRaw, subText)) {
            const absStart = runRawStart + c * 2;
            const key = `${absStart}:${subRaw}:${subText}`;
            if (!seen.has(key)) {
              seen.add(key);
              const prevCtx = c > 0 ? chars.slice(Math.max(0, c - 2), c).join('') : runPrevText;
              found.push({
                raw: subRaw,
                text: subText,
                prevText: prevCtx,
                rawStart: absStart,
                rawEnd: absStart + len * 2,
              });
            }
          }
        }
      }
    }

    return found;
  }

  /**
   * Automatic exact-character DP word segmentation over a pure-Xiaohe Chinese run.
   * Because the final characters are already known, this snaps cleanly to built-in lexicon
   * phrases, webpage hotwords, user-learned words, and strong bigram collocations.
   */
  segmentFinalChineseRun(raw: string, text: string): SegmentedChineseWord[] {
    const rawLower = raw.toLowerCase();
    const chars = [...text];
    const n = chars.length;
    if (n === 0 || rawLower.length !== n * 2) return [];

    interface SegNode {
      score: number;
      prev: number;
      word: SegmentedChineseWord;
    }

    const dp: Array<SegNode | null> = new Array(n + 1).fill(null);
    const maxWordChars = Math.min(4, Math.max(4, Math.floor(this.maxPhraseKeyLen / 2)));

    const lookupExactPhrase = (subRaw: string, subText: string): number | null => {
      let best: number | null = null;
      const lexEntries = this.getLexiconPhrases(subRaw);
      if (lexEntries) {
        for (const [pText, freq] of lexEntries) {
          if (pText === subText) {
            best = best === null ? freq : Math.max(best, freq);
          }
        }
      }
      const { explicitList } = this.getChineseHotwordLists(subRaw);
      if (explicitList.includes(subText)) {
        const hwScore = 11.5;
        best = best === null ? hwScore : Math.max(best, hwScore);
      }
      const uBoost = this.userLexicon.getUnigramBoost(subRaw, subText);
      if (uBoost > 0) {
        const uScore = 8.8 + uBoost;
        best = best === null ? uScore : Math.max(best, uScore);
      }
      return best;
    };

    const lookupExactChar = (syl: string, ch: string): number => {
      const entries = this.getLexiconChars(syl);
      if (entries) {
        for (const [cText, freq] of entries) {
          if (cText === ch) return freq;
        }
      }
      return 4.0;
    };

    const CHAR_SEG_BASE = 13.8;
    const PHRASE_SEG_BASE = 10.2;

    for (let i = 0; i < n; i++) {
      const prevNode = i === 0 ? null : dp[i];
      if (i > 0 && !prevNode) continue;
      const baseScore = prevNode ? prevNode.score : 0;
      const prevText = prevNode ? prevNode.word.text : '';

      // 1-char edge
      const syl = rawLower.slice(i * 2, i * 2 + 2);
      const ch = chars[i];
      const cScore = lookupExactChar(syl, ch);
      const cBigram = prevText
        ? scoreChineseBigram(prevText, ch) + this.userLexicon.getBigramBoost(prevText, syl, ch)
        : 0;
      const next1Score = baseScore + (cScore - CHAR_SEG_BASE) + (i > 0 ? -1.2 : 0) + cBigram;
      if (!dp[i + 1] || next1Score > dp[i + 1]!.score) {
        dp[i + 1] = {
          score: next1Score,
          prev: i,
          word: {
            startChar: i,
            endChar: i + 1,
            raw: syl,
            text: ch,
            inDict: false,
          },
        };
      }

      // 2..maxWordChars phrase edges (only exact known phrases or strong 2-char collocations)
      for (let len = 2; len <= maxWordChars && i + len <= n; len++) {
        const subRaw = rawLower.slice(i * 2, (i + len) * 2);
        const subText = chars.slice(i, i + len).join('');
        let pScore = lookupExactPhrase(subRaw, subText);
        let inDict = pScore !== null;

        if (pScore === null && len === 2) {
          const bg = scoreChineseBigram(chars[i], chars[i + 1]);
          if (bg >= 1.8) {
            pScore = 8.8 + bg;
            inDict = true;
          }
        }
        if (pScore === null) continue;

        const pBigram = prevText
          ? scoreChineseBigram(prevText, subText) +
            this.userLexicon.getBigramBoost(prevText, subRaw, subText)
          : 0;
        // Cohesion bonus favors natural dictionary multi-char words over split singletons
        const cohesion = (len - 1) * 2.4;
        const nextPScore = baseScore + (pScore - PHRASE_SEG_BASE) + cohesion + pBigram;
        if (!dp[i + len] || nextPScore > dp[i + len]!.score) {
          dp[i + len] = {
            score: nextPScore,
            prev: i,
            word: {
              startChar: i,
              endChar: i + len,
              raw: subRaw,
              text: subText,
              inDict,
            },
          };
        }
      }
    }

    const tokens: SegmentedChineseWord[] = [];
    let cur = n;
    while (cur > 0 && dp[cur]) {
      tokens.push(dp[cur]!.word);
      cur = dp[cur]!.prev;
    }
    tokens.reverse();
    return tokens;
  }

  /**
   * Extract clean words/characters to learn (and original pre-edit words that were rejected)
   * strictly focusing on the user's manual corrections in a clause.
   *
   * - Unedited words are NEVER learned.
   * - Final Chinese runs are automatically segmented via `segmentFinalChineseRun` + OOV
   *   non-particle cohesion (2..4 chars, e.g. `忘筌`, `张小明`) so multi-char user terms
   *   are learned as whole words instead of fractured chars or whole sentences.
   * - If the user edited a word and later reverted it back to the original pre-edit text,
   *   nothing is learned.
   */
  extractLearnedWordsFromEditedClause(
    finalSegments: DecodedSegment[],
    initialSnapshot: ClauseInitialSegmentSnapshot[],
    context?: { leftContext?: string; trailingContext?: string }
  ): EditedClauseExtractionResult {
    const toLearn: EditedClauseLearnItem[] = [];
    const rejected: EditedClauseLearnItem[] = [];
    if (finalSegments.length === 0 || initialSnapshot.length === 0) {
      return { toLearn, rejected };
    }

    const isGluedAsciiSegAt = (segIdx: number): boolean => {
      const seg = finalSegments[segIdx];
      if (!seg || !/^[A-Za-z]+$/.test(seg.raw)) return false;
      const leftNeighbor =
        seg.spaceBefore
          ? ''
          : segIdx > 0
            ? finalSegments[segIdx - 1].text
            : (context?.leftContext ?? '');
      const rightNeighbor =
        segIdx + 1 < finalSegments.length
          ? finalSegments[segIdx + 1].spaceBefore
            ? ''
            : finalSegments[segIdx + 1].text
          : (context?.trailingContext ?? '');
      return /[A-Za-z]$/.test(leftNeighbor) || /^[A-Za-z]/.test(rightNeighbor);
    };

    // Build an initial-clause map from raw offset -> character/segment text so we can align
    // accurately even when segments split, merge, or switch languages (zh <-> en).
    interface RawAlignedEntry {
      rawStart: number;
      rawEnd: number;
      raw: string;
      text: string;
      lang: DecodedSegment['lang'];
    }
    const initAligned: RawAlignedEntry[] = [];
    let initRawCursor = 0;
    for (const s of initialSnapshot) {
      initAligned.push({
        rawStart: initRawCursor,
        rawEnd: initRawCursor + s.raw.length,
        raw: s.raw.toLowerCase(),
        text: s.text,
        lang: s.lang,
      });
      initRawCursor += s.raw.length;
    }

    const getInitialTextForRawRange = (rawStart: number, rawEnd: number): string | null => {
      let out = '';
      let covered = rawStart;
      for (const entry of initAligned) {
        if (entry.rawEnd <= rawStart) continue;
        if (entry.rawStart >= rawEnd) break;
        if (entry.rawStart === covered && entry.rawEnd <= rawEnd) {
          out += entry.text;
          covered = entry.rawEnd;
        } else if (
          entry.lang === 'zh' &&
          entry.raw.length === [...entry.text].length * 2 &&
          covered >= entry.rawStart &&
          (covered - entry.rawStart) % 2 === 0
        ) {
          const sliceEnd = Math.min(rawEnd, entry.rawEnd);
          if ((sliceEnd - covered) % 2 !== 0) return null;
          const cStart = (covered - entry.rawStart) / 2;
          const cEnd = (sliceEnd - entry.rawStart) / 2;
          out += [...entry.text].slice(cStart, cEnd).join('');
          covered = sliceEnd;
        } else {
          return null;
        }
      }
      return covered === rawEnd ? out : null;
    };

    const isPureZhSeg = (seg: DecodedSegment): boolean => {
      const rl = seg.raw.toLowerCase();
      return (
        seg.lang === 'zh' &&
        this.adapter.isCodeString(rl) &&
        rl.length >= 2 &&
        rl.length === [...seg.text].length * 2 &&
        !this.adapter.hasIllegalPair(rl)
      );
    };

    let idx = 0;
    let rawCursor = 0;
    let prevTokenText: string | undefined;

    while (idx < finalSegments.length) {
      const curSegIdx = idx;
      const seg = finalSegments[idx];

      if (!isPureZhSeg(seg)) {
        const segRawStart = rawCursor;
        const segRawEnd = rawCursor + seg.raw.length;
        rawCursor = segRawEnd;
        idx++;

        const isGluedAsciiFrag =
          isGluedAsciiSegAt(curSegIdx) && /^[A-Za-z]+$/.test(seg.text);
        const isOddOrOneDropZh =
          seg.lang === 'zh' &&
          (Boolean(seg.isOneDrop) ||
            seg.raw.length % 2 === 1 ||
            this.adapter.hasIllegalPair(seg.raw.toLowerCase()));
        if (
          seg.userLocked &&
          seg.lang !== 'punct' &&
          seg.lang !== 'raw' &&
          !isOddOrOneDropZh &&
          !isGluedAsciiFrag
        ) {
          const initText = getInitialTextForRawRange(segRawStart, segRawEnd);
          if (initText !== null && initText !== seg.text) {
            const rawLower = seg.raw.toLowerCase();
            toLearn.push({
              raw: rawLower,
              text: seg.text,
              prevText: prevTokenText,
              replacedText: initText,
            });
            if (seg.lang === 'en' && !isPureZhSeg({ ...seg, lang: 'zh' })) {
              // Do not record rejected odd-raw guesses when reverting 1-drop ASCII
            } else {
              rejected.push({ raw: rawLower, text: initText, prevText: prevTokenText });
            }
          }
        }
        if (seg.lang !== 'punct') {
          prevTokenText = seg.text;
        }
        continue;
      }

      // Collect contiguous pure-Xiaohe Chinese run (without spaceBefore breaks)
      const runRawStart = rawCursor;
      const runPrevText = prevTokenText;
      let runRaw = '';
      let runText = '';
      const editedCharIndices = new Set<number>();

      while (idx < finalSegments.length) {
        const curSeg = finalSegments[idx];
        if (runRaw.length > 0 && curSeg.spaceBefore) break;
        if (!isPureZhSeg(curSeg)) break;

        const segCharBase = [...runText].length;
        const segChars = [...curSeg.text];
        if (curSeg.pinnedChars) {
          for (const key of Object.keys(curSeg.pinnedChars)) {
            const localIdx = Number(key);
            if (Number.isInteger(localIdx) && localIdx >= 0 && localIdx < segChars.length) {
              editedCharIndices.add(segCharBase + localIdx);
            }
          }
        }
        // Also compare each character against initialSnapshot in case user locked without pinnedChars
        const segInit = getInitialTextForRawRange(rawCursor, rawCursor + curSeg.raw.length);
        if (segInit !== null) {
          const initChars = [...segInit];
          if (initChars.length === segChars.length) {
            for (let c = 0; c < segChars.length; c++) {
              if (segChars[c] !== initChars[c]) {
                editedCharIndices.add(segCharBase + c);
              }
            }
          } else if (curSeg.userLocked && segInit !== curSeg.text) {
            for (let c = 0; c < segChars.length; c++) {
              editedCharIndices.add(segCharBase + c);
            }
          }
        }

        runRaw += curSeg.raw.toLowerCase();
        runText += curSeg.text;
        rawCursor += curSeg.raw.length;
        idx++;
      }

      const runChars = [...runText];
      if (editedCharIndices.size === 0) {
        prevTokenText = runChars.slice(-2).join('');
        continue;
      }

      // Step 1: Automatic exact-character DP word segmentation over the final Chinese run
      const baseTokens = this.segmentFinalChineseRun(runRaw, runText);

      // Step 2: OOV user-coined term cohesion — merge contiguous non-boundary 1-char orphans
      // (length 2..4) that contain at least 1 manually edited character (e.g. `忘筌`, `张小明`).
      const mergedTokens: SegmentedChineseWord[] = [];
      let t = 0;
      while (t < baseTokens.length) {
        const tok = baseTokens[t];
        const isMergeableSingle =
          tok.endChar - tok.startChar === 1 && !OOV_MERGE_BOUNDARY_CHARS.has(tok.text);

        if (!isMergeableSingle) {
          mergedTokens.push(tok);
          t++;
          continue;
        }

        let u = t;
        let hasEditedInRun = false;
        while (
          u < baseTokens.length &&
          u - t < 4 &&
          baseTokens[u].endChar - baseTokens[u].startChar === 1 &&
          !OOV_MERGE_BOUNDARY_CHARS.has(baseTokens[u].text)
        ) {
          if (editedCharIndices.has(baseTokens[u].startChar)) {
            hasEditedInRun = true;
          }
          u++;
        }

        if (u - t >= 2 && hasEditedInRun) {
          const startChar = baseTokens[t].startChar;
          const endChar = baseTokens[u - 1].endChar;
          mergedTokens.push({
            startChar,
            endChar,
            raw: runRaw.slice(startChar * 2, endChar * 2),
            text: runChars.slice(startChar, endChar).join(''),
            inDict: false,
          });
        } else {
          for (let k = t; k < u; k++) {
            mergedTokens.push(baseTokens[k]);
          }
        }
        t = u;
      }

      // Step 3: Emit ONLY tokens overlapping at least 1 manually edited char whose final text
      // actually differs from the initial pre-edit text!
      for (let m = 0; m < mergedTokens.length; m++) {
        const tok = mergedTokens[m];
        let touchesEdit = false;
        for (let c = tok.startChar; c < tok.endChar; c++) {
          if (editedCharIndices.has(c)) {
            touchesEdit = true;
            break;
          }
        }
        if (!touchesEdit) continue;

        const tokRawStart = runRawStart + tok.startChar * 2;
        const tokRawEnd = runRawStart + tok.endChar * 2;
        const initText = getInitialTextForRawRange(tokRawStart, tokRawEnd);
        if (initText !== null && initText === tok.text) {
          // User edited back to original text -> nothing changed, do NOT learn
          continue;
        }

        const ctxPrev = m > 0 ? mergedTokens[m - 1].text : runPrevText;
        toLearn.push({
          raw: tok.raw,
          text: tok.text,
          prevText: ctxPrev,
          ...(initText !== null ? { replacedText: initText } : {}),
        });
        if (initText && initText !== tok.text && !(isGluedAsciiSegAt(idx - 1) && /^[A-Za-z]+$/.test(initText))) {
          rejected.push({
            raw: tok.raw,
            text: initText,
            prevText: ctxPrev,
          });
        }
      }

      prevTokenText = mergedTokens.length > 0 ? mergedTokens[mergedTokens.length - 1].text : runPrevText;
    }

    return { toLearn, rejected };
  }

  /**
   * Generate native candidates for productive Chinese morphological & syntactic constructions
   * that have exact Xiaohe keystroke symmetry (zero hardcoded phrase lists needed):
   * - 6 keys: `X不X` (行不行/爽不爽), `X没X` (有没有/去没去), `X一X` (试一试/刷一刷), `X了X` (试了试/改了改)
   * - 8 keys: `X不XY` (开不开会/跑不跑步/喜不喜欢/可不可以), `X没XY` (吃没吃饭/开没开会),
   *           `X来X去` (改来改去/想来想去), `AABB` (清清楚楚/认认真真), `ABAB` (测试测试/考虑考虑),
   *           `一A一A` (一步一步/一个一个)
   */
  private getProductiveChineseConstructionCandidates(lowerSlice: string): ScoredCandidate[] {
    if (lowerSlice.length !== 6 && lowerSlice.length !== 8) return [];
    const canonSlice = this.adapter.toCanonicalSequence(lowerSlice);
    if (!canonSlice) return [];
    const activeNorm = this.adapter.fromCanonicalSequence(canonSlice) ?? lowerSlice;
    const len = canonSlice.length;

    const out: ScoredCandidate[] = [];
    const seen = new Set<string>();
    const addCand = (text: string, score: number): void => {
      if (!text) return;
      const existing = out.find((c) => c.text === text);
      if (existing) {
        if (score > existing.score) existing.score = score;
        return;
      }
      seen.add(text);
      out.push({ text, score });
    };

    // Preserve any existing dictionary/user phrases for this exact keystroke slice first
    const existingPhrases = this.getZhPhraseCandidates(activeNorm);
    const buCode = this.adapter.fromCanonicalPair('bu') ?? 'bu';
    const mwCode = this.adapter.fromCanonicalPair('mw') ?? 'mw';

    if (len === 6) {
      const s0 = canonSlice.slice(0, 2);
      const s1 = canonSlice.slice(2, 4);
      const s2 = canonSlice.slice(4, 6);
      const a0 = activeNorm.slice(0, 2);
      if (s0 !== s2) return [];

      // 1. X 不 X (A-not-A question: 行不行, 爽不爽, 好不好, 对不对, 卡不卡, 稳不稳, 准不准, 要不要)
      if (s1 === 'bu' && s0 !== 'bu') {
        for (const p of existingPhrases) addCand(p.text, p.score);
        // Check dictionary `不 + X` phrases (e.g. 不爽 -> 爽, 不行 -> 行, 不好 -> 好) for super-accurate X ranking!
        const buPhraseScore = new Map<string, number>();
        for (const bp of this.getZhPhraseCandidates(`${buCode}${a0}`)) {
          if (bp.text.length === 2 && bp.text[0] === '不') {
            const xCh = bp.text[1];
            buPhraseScore.set(xCh, Math.max(buPhraseScore.get(xCh) ?? 0, bp.score));
          }
        }
        const charPool = this.getZhCharCandidates(a0).slice(0, 14);
        for (const ch of charPool) {
          const buBoost = buPhraseScore.get(ch.text);
          const isPred = PREDICATE_CHARS_FOR_BU.has(ch.text);
          let sc = Math.min(8.0, Math.max(5.2, ch.score - 5.2));
          if (buBoost !== undefined) {
            sc = Math.max(sc, Math.min(9.9, 6.8 + buBoost * 0.28));
          } else if (isPred) {
            sc = Math.max(sc, Math.min(9.4, ch.score - 3.0));
          } else {
            sc = Math.min(6.4, sc);
          }
          addCand(`${ch.text}不${ch.text}`, sc);
        }
      } else if (s1 === 'mw' && s0 !== 'mw') {
        // 2. X 没 X (perfective A-not-A question: 有没有, 去没去, 看没看, 吃没吃, 改没改, 测没测)
        for (const p of existingPhrases) addCand(p.text, p.score);
        const mwPhraseScore = new Map<string, number>();
        for (const mp of this.getZhPhraseCandidates(`${mwCode}${a0}`)) {
          if (mp.text.length === 2 && mp.text[0] === '没') {
            const xCh = mp.text[1];
            mwPhraseScore.set(xCh, Math.max(mwPhraseScore.get(xCh) ?? 0, mp.score));
          }
        }
        const charPool = this.getZhCharCandidates(a0).slice(0, 14);
        for (const ch of charPool) {
          const mwBoost = mwPhraseScore.get(ch.text);
          const isAct = REDUPLICABLE_ACTION_CHARS.has(ch.text) || ch.text === '有';
          let sc = Math.min(7.6, Math.max(5.0, ch.score - 5.4));
          if (mwBoost !== undefined) {
            sc = Math.max(sc, Math.min(9.8, 6.8 + mwBoost * 0.28));
          } else if (isAct) {
            sc = Math.max(sc, Math.min(9.2, ch.score - 3.2));
          } else {
            sc = Math.min(6.2, sc);
          }
          addCand(`${ch.text}没${ch.text}`, sc);
        }
      } else if ((s1 === 'yi' && s0 !== 'yi') || (s1 === 'le' && s0 !== 'le')) {
        // 3 & 4. X 一 X (试一试, 看一看, 刷一刷) & X 了 X (试了试, 看了看, 改了改, 想了想)
        const mid = s1 === 'yi' ? '一' : '了';
        for (const p of existingPhrases) addCand(p.text, p.score);
        const charPool = this.getZhCharCandidates(a0).slice(0, 18);
        for (const ch of charPool) {
          const isVerb = REDUPLICABLE_ACTION_CHARS.has(ch.text);
          const sc = isVerb
            ? Math.min(9.1, Math.max(7.2, ch.score - 3.2))
            : Math.min(6.2, Math.max(4.4, ch.score - 8.2));
          addCand(`${ch.text}${mid}${ch.text}`, sc);
        }
      } else {
        return [];
      }
    } else if (len === 8) {
      const s0 = canonSlice.slice(0, 2);
      const s1 = canonSlice.slice(2, 4);
      const s2 = canonSlice.slice(4, 6);
      const s3 = canonSlice.slice(6, 8);
      const a0 = activeNorm.slice(0, 2);
      const a1 = activeNorm.slice(2, 4);
      const a2 = activeNorm.slice(4, 6);
      const a3 = activeNorm.slice(6, 8);
      let matchedPattern = false;

      // 5. X 不 XY (离合词 & 双音节正反问句: 开不开会, 跑不跑步, 喜不喜欢, 可不可以, 高不高兴, 知不知道)
      if (s1 === 'bu' && s0 === s2 && s0 !== 'bu') {
        const dominantXbuX = this.getZhPhraseCandidates(a0 + a1 + a2).some((c) => c.score >= 7.5);
        const buXyPhraseTexts = dominantXbuX
          ? new Set(this.getZhPhraseCandidates(buCode + a2 + a3).map((c) => c.text))
          : null;
        const xyCands = this.getZhPhraseCandidates(a2 + a3).filter((c) => c.score >= 5.0).slice(0, 6);
        for (const xy of xyCands) {
          const chars = [...xy.text];
          if (chars.length !== 2 || chars[0] === '一') continue;
          // When X不X is already a dominant standalone phrase (e.g. 是不是, 能不能, 要不要, 好不好),
          // only synthesize X不XY when `不+XY` is itself a real dictionary phrase (e.g. 不适合 -> 适不适合),
          // preventing false noun collisions like 事不事态 (是不是+太), 石不石油 (是不是+有), 诗不诗人 (是不是+人).
          if (buXyPhraseTexts && !buXyPhraseTexts.has(`不${xy.text}`)) continue;
          matchedPattern = true;
          const boosted = dominantXbuX
            ? Math.min(10.6, Math.max(7.8, xy.score + 0.9))
            : Math.min(11.4, Math.max(8.4, xy.score + 1.6));
          addCand(`${chars[0]}不${xy.text}`, boosted);
        }
      }

      // 6. X 没 XY (已完成体离合词正反问句: 吃没吃饭, 开没开会, 跑没跑步, 看没看见, 睡没睡觉)
      if (s1 === 'mw' && s0 === s2 && s0 !== 'mw') {
        const dominantXmwX = this.getZhPhraseCandidates(a0 + a1 + a2).some((c) => c.score >= 7.5);
        const mwXyPhraseTexts = dominantXmwX
          ? new Set(this.getZhPhraseCandidates(mwCode + a2 + a3).map((c) => c.text))
          : null;
        const xyCands = this.getZhPhraseCandidates(a2 + a3).filter((c) => c.score >= 5.0).slice(0, 6);
        for (const xy of xyCands) {
          const chars = [...xy.text];
          if (chars.length !== 2 || chars[0] === '一') continue;
          if (mwXyPhraseTexts && !mwXyPhraseTexts.has(`没${xy.text}`)) continue;
          matchedPattern = true;
          const boosted = dominantXmwX
            ? Math.min(10.4, Math.max(7.6, xy.score + 0.8))
            : Math.min(11.2, Math.max(8.2, xy.score + 1.5));
          addCand(`${chars[0]}没${xy.text}`, boosted);
        }
      }

      // 7. X 来 X 去 (动词反复式: 想来想去, 看来看去, 改来改去, 跑来跑去, 切来切去, 试来试去)
      if (s0 === s2 && s1 === 'ld' && s3 === 'qu' && s0 !== 'ld' && s0 !== 'qu') {
        matchedPattern = true;
        const charPool = this.getZhCharCandidates(a0).slice(0, 14);
        for (const ch of charPool) {
          const isVerb = REDUPLICABLE_ACTION_CHARS.has(ch.text);
          const sc = isVerb
            ? Math.min(10.4, Math.max(8.4, ch.score - 2.0))
            : Math.min(6.4, Math.max(4.8, ch.score - 6.8));
          addCand(`${ch.text}来${ch.text}去`, sc);
        }
      }

      // 8. AABB 重叠式 (高高兴兴, 清清楚楚, 明明白白, 简简单单, 认认真真, 干干净净, 轻轻松松)
      if (s0 === s1 && s2 === s3 && s0 !== s2) {
        const abCands = this.getZhPhraseCandidates(a0 + a2).filter((c) => c.score >= 6.0).slice(0, 5);
        if (abCands.length > 0) {
          matchedPattern = true;
          for (const ab of abCands) {
            const chars = [...ab.text];
            if (chars.length === 2 && chars[0] !== chars[1]) {
              addCand(
                `${chars[0]}${chars[0]}${chars[1]}${chars[1]}`,
                Math.min(10.8, Math.max(8.0, ab.score + 1.1))
              );
            }
          }
        }
      }

      // 9. ABAB 双音节动词重叠 (测试测试, 讨论讨论, 考虑考虑, 整理整理, 休息休息, 学习学习)
      if (s0 === s2 && s1 === s3 && s0 !== s1) {
        const abCands = this.getZhPhraseCandidates(a0 + a1).filter((c) => c.score >= 6.0).slice(0, 5);
        if (abCands.length > 0) {
          matchedPattern = true;
          for (const ab of abCands) {
            const chars = [...ab.text];
            if (chars.length === 2) {
              // When s1 === 'bu' (e.g. pcbupcbu), keep X不XY ("跑不跑步") ahead of ABAB ("跑步跑步")
              const bonus = s1 === 'bu' ? 0.6 : 1.3;
              addCand(`${ab.text}${ab.text}`, Math.min(10.6, Math.max(7.6, ab.score + bonus)));
            }
          }
        }
      }

      // 10. 一 A 一 A 逐一数量叠词 (一步一步, 一个一个, 一次一次, 一天一天, 一句一句, 一点一点)
      if (s0 === 'yi' && s2 === 'yi' && s1 === s3 && s1 !== 'yi') {
        matchedPattern = true;
        const charPool = this.getZhCharCandidates(a1).slice(0, 14);
        for (const ch of charPool) {
          const isCls = ONE_A_ONE_A_CLASSIFIERS.has(ch.text);
          const sc = isCls
            ? Math.min(10.5, Math.max(8.6, ch.score - 1.8))
            : Math.min(6.4, Math.max(4.8, ch.score - 6.6));
          addCand(`一${ch.text}一${ch.text}`, sc);
        }
      }

      if (!matchedPattern) return [];
      for (const p of existingPhrases) addCand(p.text, p.score);
    }

    if (out.length === 0) return [];
    out.sort((a, b) => b.score - a.score);
    return out;
  }

  private isSuppressedScraped2Letter(
    raw: string,
    lower: string,
    exact: SpellCandidate | null,
    hasExplicitEnContext: boolean
  ): boolean {
    return Boolean(
      lower.length === 2 &&
        raw === lower &&
        !hasExplicitEnContext &&
        exact &&
        exact.isHotword &&
        !exact.isCustomHotword &&
        !CORE_EN_2_LETTER.has(lower) &&
        !this.adapter.hasIllegalPair(lower) &&
        (this.getLexiconChars(lower)?.length ?? 0) > 0
    );
  }

  private pinyinToXiaohe(rawPy: string): string | null {
    const norm = rawPy
      .trim()
      .toLowerCase()
      .replace(/ü/g, 'v')
      .replace(/u:/g, 'v')
      .replace(/[1-5]/g, '');
    if (!norm) return null;
    const mapped = norm === 'ng' || norm === 'n' || norm === 'm' ? 'en' : norm;
    return getShuangpinAdapter('xiaohe').pinyinToCode(mapped);
  }

  private ensureCharToReadings(): Map<string, Array<{ code: string; freq: number }>> {
    if (this.charToReadings) {
      return this.charToReadings;
    }
    const map = new Map<string, Array<{ code: string; freq: number }>>();
    for (const [code, list] of Object.entries(this.lexicon.chars)) {
      if (!Array.isArray(list)) continue;
      for (const [ch, freq] of list) {
        if (!ch) continue;
        let bucket = map.get(ch);
        if (!bucket) {
          bucket = [];
          map.set(ch, bucket);
        }
        bucket.push({ code, freq });
      }
    }
    for (const bucket of map.values()) {
      if (bucket.length > 1) {
        bucket.sort((a, b) => b.freq - a.freq);
      }
    }
    this.charToReadings = map;
    return map;
  }

  private getCharReadings(ch: string): Array<{ code: string; freq: number }> {
    return this.ensureCharToReadings().get(ch) ?? [];
  }

  getAllSchemeCodesForChar(ch: string): string[] {
    const canonCodes: string[] = [];
    const seen = new Set<string>();
    const addCode = (canonCode: string | null | undefined): void => {
      if (!canonCode) return;
      const schemeCode = this.adapter.fromCanonicalPair(canonCode) ?? canonCode;
      if (schemeCode && !seen.has(schemeCode)) {
        seen.add(schemeCode);
        canonCodes.push(schemeCode);
      }
    };
    for (const entry of this.getCharReadings(ch)) {
      addCode(entry.code);
    }
    try {
      const primaryArr = pinyin(ch, { toneType: 'none', type: 'array', v: true });
      if (primaryArr[0]) {
        addCode(this.pinyinToXiaohe(primaryArr[0]));
      }
      const polyArr = polyphonic(ch, { toneType: 'none', type: 'array', v: true });
      for (const py of polyArr[0] ?? []) {
        addCode(this.pinyinToXiaohe(py));
      }
    } catch {
      // Fallback safely if pinyin lookup fails
    }
    return canonCodes;
  }

  private disambiguateChineseWindowScheme(windowText: string): string[] | null {
    const chars = [...windowText];
    const n = chars.length;
    if (n === 0) return null;

    let contextPinyinCodes: Array<string | null> = new Array(n).fill(null);
    try {
      const pyArr = pinyin(windowText, { toneType: 'none', type: 'array', v: true });
      if (pyArr.length === n) {
        contextPinyinCodes = pyArr.map((py) => this.pinyinToXiaohe(py));
      }
    } catch {
      // Continue with lexicon + polyphonic readings
    }

    const candCodes: Array<Array<{ code: string; score: number }>> = [];
    for (let i = 0; i < n; i++) {
      const ch = chars[i];
      const byCode = new Map<string, number>();
      for (const r of this.getCharReadings(ch)) {
        const prev = byCode.get(r.code);
        if (prev === undefined || r.freq > prev) {
          byCode.set(r.code, r.freq);
        }
      }
      const ctxCode = contextPinyinCodes[i];
      if (ctxCode) {
        byCode.set(ctxCode, (byCode.get(ctxCode) ?? 4.0) + 2.5);
      }
      try {
        const polyArr = polyphonic(ch, { toneType: 'none', type: 'array', v: true });
        for (const py of polyArr[0] ?? []) {
          const c = this.pinyinToXiaohe(py);
          if (c && !byCode.has(c)) {
            byCode.set(c, 1.0);
          }
        }
      } catch {
        // Ignore polyphonic lookup failure
      }
      const list = Array.from(byCode.entries())
        .map(([code, score]) => ({ code, score }))
        .sort((a, b) => b.score - a.score)
        .slice(0, 4);
      if (list.length === 0) {
        return null;
      }
      candCodes.push(list);
    }

    interface ReverseDpNode {
      score: number;
      prevPos: number;
      codes: string[];
    }
    const dp: Array<ReverseDpNode | null> = new Array(n + 1).fill(null);
    dp[0] = { score: 0, prevPos: -1, codes: [] };

    for (let pos = 0; pos < n; pos++) {
      const prev = dp[pos];
      if (!prev) continue;

      // 1-char step
      for (const c of candCodes[pos]) {
        const nextScore = prev.score + c.score;
        if (!dp[pos + 1] || nextScore > dp[pos + 1]!.score) {
          dp[pos + 1] = { score: nextScore, prevPos: pos, codes: [c.code] };
        }
      }

      // 2..4-char phrase probe against lexicon.phrases
      const maxLen = Math.min(4, n - pos);
      for (let len = 2; len <= maxLen; len++) {
        const subText = chars.slice(pos, pos + len).join('');
        // Enumerate Cartesian combinations of candidate codes over this 2..4-char sub-window
        const enumerateCombos = (idx: number, acc: string[], accFreq: number): void => {
          if (idx === len) {
            const subRaw = acc.join('');
            const lexEntries = this.lexicon.phrases[subRaw];
            if (!lexEntries) return;
            const matched = lexEntries.find(([pText]) => pText === subText);
            if (!matched) return;
            const phraseScore =
              prev.score + accFreq * 0.3 + matched[1] * 2.5 + (len - 1) * 8.0;
            if (!dp[pos + len] || phraseScore > dp[pos + len]!.score) {
              dp[pos + len] = {
                score: phraseScore,
                prevPos: pos,
                codes: [...acc],
              };
            }
            return;
          }
          for (const c of candCodes[pos + idx]) {
            acc.push(c.code);
            enumerateCombos(idx + 1, acc, accFreq + c.score);
            acc.pop();
          }
        };
        enumerateCombos(0, [], 0);
      }
    }

    if (!dp[n]) {
      return candCodes.map((c) => this.adapter.fromCanonicalPair(c[0].code) ?? c[0].code);
    }
    const reversedChunks: string[][] = [];
    let cursor = n;
    while (cursor > 0 && dp[cursor]) {
      reversedChunks.push(dp[cursor]!.codes);
      cursor = dp[cursor]!.prevPos;
    }
    reversedChunks.reverse();
    return reversedChunks.flat().map((c) => this.adapter.fromCanonicalPair(c) ?? c);
  }

  /**
   * Stateless DOM-backed reverse lookup: synthesize an editable `ActiveClause` payload
   * around `caretOffset` in `blockText` for pasted, pre-existing, or evicted text.
   * Follows Look-Right-First (`preferRight !== false`) when `blockText[caretOffset]` is
   * an editable CJK/ASCII word character, falling back to `caretOffset - 1` at end-of-text
   * or before whitespace / punctuation.
   */
  synthesizeClauseFromDom(
    blockText: string,
    caretOffset: number,
    options?: { preferRight?: boolean; maxWindowChars?: number }
  ): SynthesizedDomClause | null {
    if (!blockText) return null;
    const norm = blockText.replace(/\u00A0/g, ' ');
    const safeCaret = Math.max(0, Math.min(caretOffset, norm.length));
    const preferRight = options?.preferRight !== false;

    let targetKind: 'zh' | 'en' | 'punct' | null = null;
    let targetIdx = -1;

    // Pass 1 (Look-Right-First): editable word char at caret (ASCII must contain [A-Za-z])
    if (preferRight && safeCaret < norm.length) {
      const rightKind = getEditableRightTargetKind(norm, safeCaret);
      if (rightKind) {
        targetKind = rightKind;
        targetIdx = safeCaret;
      }
    }
    // Pass 2 (Fallback Left / preferLeft): character immediately before caret
    if (!targetKind && safeCaret > 0) {
      const chBefore = norm[safeCaret - 1];
      if (SYNTH_CJK_CHAR_RE.test(chBefore)) {
        targetKind = 'zh';
        targetIdx = safeCaret - 1;
      } else if (isAsciiWordCharAt(norm, safeCaret - 1)) {
        targetKind = 'en';
        targetIdx = safeCaret - 1;
      } else if (CHINESE_PUNCTUATION_MAP[chBefore] || ZH_TO_ASCII_PUNCTUATION_MAP[chBefore]) {
        targetKind = 'punct';
        targetIdx = safeCaret - 1;
      }
    }

    if (!targetKind || targetIdx < 0) {
      return null;
    }

    if (targetKind === 'punct') {
      const pText = norm[targetIdx];
      const asciiForm = ZH_TO_ASCII_PUNCTUATION_MAP[pText] ?? pText;
      const zhForm = CHINESE_PUNCTUATION_MAP[asciiForm];
      if (!zhForm) return null;
      const alts = pText === zhForm ? [zhForm, asciiForm] : [asciiForm, zhForm];
      const segment: DecodedSegment = {
        id: 'seg-0',
        raw: asciiForm,
        text: pText,
        lang: 'punct',
        alternatives: alts,
        selectedIndex: 0,
        confidence: 0.99,
        uncertain: false,
        userLocked: false,
        spaceBefore: false,
      };
      return {
        anchorOffset: targetIdx,
        renderedText: pText,
        tokens: [
          {
            kind: 'punct',
            raw: asciiForm,
            punctUseZh: pText === zhForm,
            punctUncertain: true,
          },
        ],
        segments: [segment],
        spans: [
          { segmentId: 'seg-0', index: 0, start: 0, end: pText.length, prefixSpaceLen: 0 },
        ],
        relCaret: safeCaret - targetIdx,
      };
    }

    if (targetKind === 'zh') {
      let cjkStart = targetIdx;
      let cjkEnd = targetIdx + 1;
      while (cjkStart > 0 && SYNTH_CJK_CHAR_RE.test(norm[cjkStart - 1])) cjkStart--;
      while (cjkEnd < norm.length && SYNTH_CJK_CHAR_RE.test(norm[cjkEnd])) cjkEnd++;

      // Bounded window centered around targetIdx (default <=6 chars for Mode A, wider up to ~20 chars for mid-sentence reconciliation)
      const maxWin = Math.max(1, options?.maxWindowChars ?? 6);
      const halfWin = Math.floor(maxWin / 2);
      let winStart = Math.max(cjkStart, targetIdx - halfWin);
      let winEnd = Math.min(cjkEnd, winStart + maxWin);
      if (winEnd - winStart < maxWin && winStart > cjkStart) {
        winStart = Math.max(cjkStart, winEnd - maxWin);
      }

      let windowText = norm.slice(winStart, winEnd);
      let syls = this.disambiguateChineseWindowScheme(windowText);
      if (!syls) {
        winStart = targetIdx;
        winEnd = targetIdx + 1;
        windowText = norm.slice(winStart, winEnd);
        syls = this.disambiguateChineseWindowScheme(windowText);
        if (!syls) return null;
      }

      const runRaw = syls.join('');
      const wordSegs = this.segmentFinalChineseRun(runRaw, windowText);
      const segments: DecodedSegment[] = [];
      if (wordSegs.length === 0) {
        const alts = dedupeStrings(
          [windowText, ...this.getZhCharCandidates(runRaw).slice(0, 10).map((c) => c.text)],
          12
        );
        const winChars = [...windowText];
        const pinnedChars: Record<number, string> = {};
        for (let k = 0; k < winChars.length; k++) {
          pinnedChars[k] = winChars[k];
        }
        segments.push({
          id: 'seg-0',
          raw: runRaw,
          text: windowText,
          lang: 'zh',
          alternatives: ensureRawFallback(alts, runRaw),
          selectedIndex: 0,
          confidence: 0.9,
          uncertain: false,
          userLocked: false,
          spaceBefore: false,
          pinnedChars,
          synthesizedFromDom: true,
        });
      } else {
        for (let i = 0; i < wordSegs.length; i++) {
          const w = wordSegs[i];
          const cands =
            w.raw.length === 2
              ? this.getZhCharCandidates(w.raw).slice(0, 10).map((c) => c.text)
              : this.getZhPhraseCandidates(w.raw).slice(0, 10).map((c) => c.text);
          const alts = ensureRawFallback(dedupeStrings([w.text, ...cands], 12), w.raw);
          const wChars = [...w.text];
          const pinnedChars: Record<number, string> = {};
          for (let k = 0; k < wChars.length; k++) {
            pinnedChars[k] = wChars[k];
          }
          segments.push({
            id: `seg-${i}`,
            raw: w.raw,
            text: w.text,
            lang: 'zh',
            alternatives: alts,
            selectedIndex: 0,
            confidence: 0.9,
            uncertain: false,
            userLocked: false,
            spaceBefore: false,
            pinnedChars,
            synthesizedFromDom: true,
          });
        }
      }

      const rendered = renderSegmentsWithSpans(segments, true);
      if (rendered.text !== windowText) {
        return null;
      }
      return {
        anchorOffset: winStart,
        renderedText: windowText,
        tokens: [{ kind: 'word', raw: runRaw }],
        segments,
        spans: rendered.spans,
        relCaret: safeCaret - winStart,
      };
    }

    // ASCII / English word target
    let wordStart = targetIdx;
    let wordEnd = targetIdx + 1;
    while (wordStart > 0 && isAsciiWordCharAt(norm, wordStart - 1)) wordStart--;
    while (wordEnd < norm.length && isAsciiWordCharAt(norm, wordEnd)) wordEnd++;
    while (wordStart < wordEnd && SYNTH_ASCII_GLUE_RE.test(norm[wordStart])) wordStart++;
    while (wordEnd > wordStart && SYNTH_ASCII_GLUE_RE.test(norm[wordEnd - 1])) wordEnd--;

    const wordText = norm.slice(wordStart, wordEnd);
    if (!wordText || !/[A-Za-z]/.test(wordText)) {
      return null;
    }

    const lower = wordText.toLowerCase();
    const exact = this.spellChecker.lookupExact(lower);
    const alts: string[] = [wordText];
    if (exact) {
      alts.push(exact.word);
      if (exact.baseWord) alts.push(exact.baseWord);
    }
    if (/^[a-z0-9]{2,24}$/.test(lower)) {
      alts.push(lower);
      alts.push(lower.replace(/[a-z]/, (c) => c.toUpperCase()));
      if (lower.length <= 6 || exact?.word === lower.toUpperCase()) {
        alts.push(lower.toUpperCase());
      }
    }
    if (/^[a-z]+$/.test(lower) && lower.length >= 2 && lower.length <= 24) {
      for (const s of this.spellChecker.suggest(lower, 2).slice(0, 6)) {
        alts.push(s.word);
      }
    }
    if (this.adapter.isCodeString(lower) && this.adapter.isCompleteSequence(lower)) {
      if (lower.length === 2) {
        for (const c of this.getZhCharCandidates(lower).slice(0, 8)) {
          alts.push(c.text);
        }
      } else {
        for (const p of this.getZhPhraseCandidates(lower).slice(0, 6)) {
          alts.push(p.text);
        }
        const zhHyp = this.solveChineseHypothesis({
          tokenIndex: 0,
          raw: wordText,
          lower,
          spaceBefore: false,
          isTrailing: false,
          streamStart: 0,
          streamEnd: wordText.length,
        });
        if (zhHyp) {
          for (const t of zhHyp.topTexts) {
            alts.push(t);
          }
        }
      }
    }

    const dedupedAlts = dedupeStrings(alts, 16);
    const segment: DecodedSegment = {
      id: 'seg-0',
      raw: wordText,
      text: wordText,
      lang: 'en',
      alternatives: dedupedAlts,
      selectedIndex: 0,
      confidence: 0.9,
      uncertain: false,
      userLocked: false,
      spaceBefore: false,
    };
    return {
      anchorOffset: wordStart,
      renderedText: wordText,
      tokens: [{ kind: 'word', raw: wordText }],
      segments: [segment],
      spans: [{ segmentId: 'seg-0', index: 0, start: 0, end: wordText.length, prefixSpaceLen: 0 }],
      relCaret: safeCaret - wordStart,
    };
  }

  /**
   * Force-decode an arbitrary selected text span strictly as Chinese under the active input scheme
   * (bypassing English word competition and OOV English protection). Used as a one-tap recovery
   * fallback when a long typed Chinese span was mis-decoded as English/raw letters.
   */
  /**
   * Force-decode a selected text span strictly as Chinese under the active Pinyin/Shuangpin
   * scheme, returning BOTH the decoded text AND properly split `DecodedSegment[]` so every
   * individual character inside the converted span remains single-character editable afterward.
   */
  forceDecodeChineseSegments(
    input: string,
    leftContext = ''
  ): { text: string; segments: DecodedSegment[] } {
    if (!input) return { text: input, segments: [] };

    const makeNonZhSeg = (rawText: string, kind: 'punct' | 'en' | 'raw'): DecodedSegment => ({
      id: `fzh_raw_${rawText.length}`,
      raw: rawText,
      text: rawText,
      lang: kind,
      alternatives: [rawText],
      selectedIndex: 0,
      confidence: 1,
      uncertain: false,
      userLocked: false,
      spaceBefore: false,
    });

    const pushNonLatinChunk = (chunk: string, outSegs: DecodedSegment[]): void => {
      if (!chunk) return;
      const cjkOrOtherRe = /([\u4e00-\u9fff]+|[^\u4e00-\u9fff]+)/g;
      let m: RegExpExecArray | null;
      while ((m = cjkOrOtherRe.exec(chunk)) !== null) {
        const piece = m[0];
        if (!piece) continue;
        if (/^[\u4e00-\u9fff]+$/.test(piece)) {
          const synth = this.synthesizeClauseFromDom(piece, 0);
          if (synth && synth.renderedText === piece && synth.segments.length > 0) {
            for (const s of synth.segments) {
              outSegs.push({ ...s, userLocked: false, spaceBefore: false });
            }
          } else {
            for (const ch of [...piece]) {
              const r = this.recoverEnglishFromChineseText(ch).toLowerCase();
              outSegs.push({
                id: `fzh_ch_${ch}`,
                raw: r || ch,
                text: ch,
                lang: 'zh',
                alternatives: [ch],
                selectedIndex: 0,
                confidence: 0.9,
                uncertain: false,
                userLocked: false,
                spaceBefore: false,
              });
            }
          }
        } else {
          outSegs.push(makeNonZhSeg(piece, 'punct'));
        }
      }
    };

    const decodeLatinChunk = (
      rawChunk: string,
      ctx: string
    ): { text: string; segments: DecodedSegment[] } | null => {
      const lower = rawChunk.toLowerCase();
      if (!lower) return null;
      const toDecodedSegments = (
        rawSegs: NonNullable<ReturnType<JointDecoder['solveChineseHypothesis']>>['segments']
      ): DecodedSegment[] =>
        rawSegs.map((seg, idx) => ({
          id: `fzh_seg_${idx}`,
          raw: seg.raw,
          text: seg.text,
          lang: seg.lang,
          alternatives: seg.alternatives.length > 0 ? seg.alternatives : [seg.text],
          selectedIndex: 0,
          confidence: 0.92,
          uncertain: false,
          userLocked: false,
          spaceBefore: false,
          ...(seg.canonicalRaw ? { canonicalRaw: seg.canonicalRaw } : {}),
          ...(seg.syllables ? { syllables: seg.syllables } : {}),
          ...(seg.isOneDrop ? { isOneDrop: seg.isOneDrop } : {}),
          ...(seg.oneDropWindow ? { oneDropWindow: seg.oneDropWindow } : {}),
        }));

      const trySolve = (s: string): DecodedSegment[] | null => {
        if (!s || s.length < 2) return null;
        if (!this.isQuanpin && !this.adapter.isCodeString(s)) return null;
        if (this.isQuanpin && !/^[a-z']+$/.test(s)) return null;
        const wordItem: WordItem = {
          tokenIndex: 0,
          raw: s,
          lower: s,
          spaceBefore: false,
          isTrailing: false,
          streamStart: 0,
          streamEnd: s.length,
        };
        const direct = this.solveChineseHypothesis(wordItem);
        if (direct?.segments?.length) {
          return toDecodedSegments(direct.segments);
        }
        // Retry with synthetic zh prior for short tokens that had 1 illegal pair
        const withPrior = this.solveChineseHypothesis(wordItem, [
          { start: 0, end: s.length, raw: s, text: '', lang: 'zh' },
        ]);
        if (withPrior?.segments?.length) {
          return toDecodedSegments(withPrior.segments);
        }
        return null;
      };

      // If the chunk contains multiple space-separated Latin words (e.g. "womf jbtm"),
      // try decoding them joined first for fluent cross-word Bigram/Trigram segmentation.
      const joined = lower.replace(/\s+/g, '');
      if (joined !== lower && joined.length >= 2) {
        const joinedSegs = trySolve(joined);
        if (joinedSegs) {
          return { text: joinedSegs.map((s) => s.text).join(''), segments: joinedSegs };
        }
      }

      // Decode token-by-token preserving spaces between non-decodable tokens
      const parts = rawChunk.split(/(\s+)/);
      let anyChanged = false;
      const outTextParts: string[] = [];
      const outSegs: DecodedSegment[] = [];
      let runningCtx = ctx;
      for (const part of parts) {
        if (!part || /^\s+$/.test(part)) {
          if (part) {
            outTextParts.push(part);
            outSegs.push(makeNonZhSeg(part, 'punct'));
          }
          continue;
        }
        const decodedSegs = trySolve(part.toLowerCase());
        if (decodedSegs) {
          // Collapse ASCII separator spaces between consecutive newly-decoded CJK words
          if (outTextParts.length > 0 && /^\s+$/.test(outTextParts[outTextParts.length - 1])) {
            outTextParts.pop();
            if (outSegs.length > 0 && /^\s+$/.test(outSegs[outSegs.length - 1].text)) {
              outSegs.pop();
            }
          }
          const decodedStr = decodedSegs.map((s) => s.text).join('');
          outTextParts.push(decodedStr);
          outSegs.push(...decodedSegs);
          runningCtx = (runningCtx + decodedStr).slice(-16);
          anyChanged = true;
        } else {
          outTextParts.push(part);
          outSegs.push(makeNonZhSeg(part, /^[A-Za-z]+$/.test(part) ? 'en' : 'raw'));
        }
      }
      void runningCtx;
      return anyChanged ? { text: outTextParts.join(''), segments: outSegs } : null;
    };

    // Split into contiguous Latin+space runs vs CJK/punctuation/digit runs
    const tokenRe = /([A-Za-z;']+(?:\s+[A-Za-z;']+)*)/g;
    let result = '';
    const allSegments: DecodedSegment[] = [];
    let lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = tokenRe.exec(input)) !== null) {
      const prefix = input.slice(lastIndex, match.index);
      if (prefix) {
        result += prefix;
        pushNonLatinChunk(prefix, allSegments);
      }
      const latinRun = match[0];
      const decoded = decodeLatinChunk(latinRun, (leftContext + result).slice(-16));
      if (decoded) {
        // Strip single auto-inserted space directly between preceding CJK and newly decoded CJK
        if (result.endsWith(' ') && /[\u4e00-\u9fff]\s$/.test(result)) {
          result = result.slice(0, -1);
          const lastSeg = allSegments[allSegments.length - 1];
          if (lastSeg) {
            if (lastSeg.text === ' ') {
              allSegments.pop();
            } else if (lastSeg.text.endsWith(' ')) {
              lastSeg.text = lastSeg.text.slice(0, -1);
              lastSeg.raw = lastSeg.raw.slice(0, -1);
            }
          }
        }
        result += decoded.text;
        allSegments.push(...decoded.segments);
      } else {
        result += latinRun;
        allSegments.push(makeNonZhSeg(latinRun, /^[A-Za-z]+$/.test(latinRun) ? 'en' : 'raw'));
      }
      lastIndex = match.index + latinRun.length;
    }
    if (lastIndex < input.length) {
      let tail = input.slice(lastIndex);
      if (tail.startsWith(' ') && /[\u4e00-\u9fff]$/.test(result) && /^ [\u4e00-\u9fff]/.test(tail)) {
        tail = tail.slice(1);
      }
      result += tail;
      pushNonLatinChunk(tail, allSegments);
    }
    return { text: result, segments: allSegments };
  }

  forceDecodeChineseText(input: string, leftContext = ''): string {
    return this.forceDecodeChineseSegments(input, leftContext).text;
  }

  /**
   * Convert a Chinese text span back into its Latin/English keystroke spelling under the active
   * input scheme (used when selected garbled Chinese is no longer present in `committedHistory`).
   */
  recoverEnglishFromChineseText(input: string): string {
    if (!input) return input;
    // Build lazy char -> top canonical Xiaohe code lookup from lexicon.chars
    const bestCode = new Map<string, [string, number]>();
    for (const [code, entries] of Object.entries(this.lexicon.chars)) {
      for (const [ch, freq] of entries) {
        const cur = bestCode.get(ch);
        if (!cur || freq > cur[1]) {
          bestCode.set(ch, [code, freq]);
        }
      }
    }
    const qp = this.isQuanpin ? getQuanpinIndex() : null;
    let out = '';
    for (const ch of Array.from(input)) {
      if (/^[\u4e00-\u9fff]$/.test(ch)) {
        const canon = bestCode.get(ch)?.[0];
        if (canon) {
          const typed = this.isQuanpin
            ? qp?.fromCanonicalSyllable(canon) ?? canon
            : this.adapter.fromCanonicalPair(canon) ?? canon;
          out += typed;
        } else {
          out += ch;
        }
      } else {
        out += ch;
      }
    }
    // Restore canonical English casing for known lexicon English words (e.g. "react" -> "React")
    const trimmed = out.trim();
    if (/^[a-z]+$/.test(trimmed)) {
      const enEntry = this.lexicon.english[trimmed];
      if (enEntry) {
        return out.replace(trimmed, enEntry[0]);
      }
    }
    return out;
  }
}

/** Predicate adjectives & verbs common in Chinese `X不X` questions (爽不爽, 行不行, 卡不卡, 稳不稳...). */
const PREDICATE_CHARS_FOR_BU = new Set([
  '行', '爽', '好', '对', '要', '能', '会', '是', '准', '稳', '卡', '快', '慢', '贵', '累',
  '冷', '热', '香', '甜', '辣', '咸', '酸', '苦', '臭', '痛', '疼', '痒', '饿', '渴', '困',
  '美', '帅', '胖', '瘦', '值', '配', '算', '管', '怕', '信', '懂', '像', '够', '敢', '肯',
  '愿', '想', '爱', '恨', '忙', '闲', '急', '吵', '挤', '脏', '重', '轻', '远', '近', '早',
  '晚', '多', '少', '大', '小', '高', '低', '长', '短', '难', '易', '强', '弱', '深', '浅',
  '亮', '暗', '新', '旧', '真', '假', '试', '买', '吃', '喝', '去', '来', '看', '写', '做',
  '说', '玩', '打', '发', '改', '测', '加', '删', '换', '用', '开', '关', '成', '留', '走',
  '跑', '飞', '坐', '站', '睡', '洗', '听', '问', '找', '查', '选', '点', '按', '切', '刷',
]);

/** Everyday action verbs natural in `X一X`, `X了X`, `X没X`, and `X来X去` (试/看/想/改/刷/测/聊...). */
const REDUPLICABLE_ACTION_CHARS = new Set([
  '试', '看', '想', '改', '测', '刷', '点', '聊', '说', '笑', '走', '跑', '跳', '飞', '找',
  '翻', '切', '摸', '查', '问', '听', '写', '画', '读', '数', '算', '换', '调', '动', '摇',
  '晃', '转', '拉', '推', '拖', '按', '敲', '拍', '打', '买', '卖', '吃', '喝', '玩', '逛',
  '歇', '坐', '站', '躺', '睡', '洗', '擦', '扫', '穿', '戴', '拿', '放', '搬', '借', '还',
  '送', '寄', '发', '收', '存', '删', '加', '减', '分', '合', '开', '关', '锁', '解', '拆',
  '装', '修', '补', '做', '干', '搞', '弄', '整', '理', '排', '选', '挑', '比', '评', '验',
  '核', '校', '对', '配', '接', '连', '断', '停', '等', '留', '退', '进', '出', '上', '下',
  '过', '回', '来', '去', '学', '练', '背', '记', '忘', '猜', '追', '逃', '躲', '藏', '帮',
  '带', '管', '绕', '折', '剪', '贴', '涂', '抹', '泡', '冲', '倒', '唱', '弹', '吹', '演',
  '用', '读', '念', '讲', '谈', '闻', '尝', '咬', '嚼', '咽', '吹', '吸', '吐', '睁', '闭',
]);

/** Common classifiers / nouns natural in `一A一A` (一步一步, 一个一个, 一次一次, 一点一点...). */
const ONE_A_ONE_A_CLASSIFIERS = new Set([
  '步', '个', '次', '天', '句', '点', '行', '字', '词', '条', '段', '项', '种', '套', '份',
  '张', '页', '块', '组', '排', '列', '遍', '下', '件', '位', '声', '口', '眼', '轮', '批',
  '波', '场', '回', '年', '月', '日', '周', '层', '圈', '滴', '粒', '颗', '根', '支', '本',
  '片', '把', '家', '户', '座', '辆', '架', '艘', '台', '首', '篇', '封', '顿', '趟',
]);

export interface ClauseInitialSegmentSnapshot {
  raw: string;
  text: string;
  lang: DecodedSegment['lang'];
}

export interface SegmentedChineseWord {
  startChar: number;
  endChar: number;
  raw: string;
  text: string;
  inDict: boolean;
}

export interface SurfacedUserWord {
  raw: string;
  text: string;
  prevText?: string;
  rawStart: number;
  rawEnd: number;
}

export interface EditedClauseLearnItem {
  raw: string;
  text: string;
  prevText?: string;
  /** Original pre-edit text replaced by this learned item (distinct from `prevText` left-context). */
  replacedText?: string;
}

export interface EditedClauseExtractionResult {
  toLearn: EditedClauseLearnItem[];
  rejected: EditedClauseLearnItem[];
}

/**
 * Pure grammatical particles, pronouns, numbers, measure words, and high-frequency glue verbs
 * that act as natural boundaries so OOV user-coined term cohesion (`忘筌`, `张小明`) never
 * accidentally swallows adjacent sentence glue.
 */
const OOV_MERGE_BOUNDARY_CHARS = new Set([
  // Structural particles & sentence-final particles
  '的', '了', '得', '地', '着', '过', '吗', '呢', '吧', '啊', '哦', '嗯', '呀', '嘛', '啦',
  // Prepositions, conjunctions, adverbs
  '在', '是', '和', '与', '或', '跟', '把', '将', '被', '让', '给', '对', '从', '向', '往',
  '到', '为', '因', '但', '却', '而', '就', '才', '也', '都', '很', '太', '挺', '真', '更',
  '最', '不', '没', '别', '莫', '再', '又', '还', '已', '正', '只', '先', '刚', '常',
  // Pronouns & demonstratives
  '我', '你', '他', '她', '它', '们', '这', '那', '哪', '谁', '啥', '每', '各', '某', '几',
  // Common single-char standalone glue verbs
  '叫', '去', '来', '做', '打', '买', '吃', '写', '发', '看', '听', '问', '找', '开', '关',
  '点', '按', '删', '改', '选', '放', '拿', '说', '想', '要', '能', '会', '可', '用', '有',
  '无', '像', '比', '等',
  // Numbers & common measure words
  '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '百', '千', '万', '两', '零',
  '个', '条', '段', '句', '字', '词', '次', '遍', '下', '种', '件', '份', '位', '天', '年',
  '月', '日',
]);


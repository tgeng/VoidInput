import { rescoreHeuristically, setHeuristicEnglishLexicon } from '../ai/heuristic-rescorer';
import {
  buildOpenJevJointPairRequest,
  buildOpenJevRequestForSlots,
  buildOpenJevSpanRequest,
  getOpenJevTargetSlotBatches,
  getOpenJevTargetSlots,
  parseOpenJevJointPairResponse,
  parseOpenJevResponseDetailed,
  parseOpenJevSpanResponse,
  snapPrefixForKvCache,
  type OpenJevJointPairMeta,
  type OpenJevSlotTelemetry,
  type OpenJevTargetSlot,
} from '../ai/openjev';
import {
  applySurvivingPinsToSynthesizedSegments,
  extractTypedReadingsFromSegments,
  splitReplacementAroundPins,
  type TypedCharReading,
} from '../core/pinned-replacement';
import {
  JointDecoder,
  renderSegmentsWithSpans,
  type ClauseToken,
  type RenderedSpan,
  type ReselectOption,
  type SlotMachineCandidates,
} from '../core/decoder';
import {
  decodeClauseWithSpatialModel,
  type TouchKeyDistribution,
} from '../core/spatial-decoder';
import { scoreChineseBigram, setNativeLmBackend } from '../core/bigram';
import {
  INPUT_SCHEME_META,
  isQuanpinScheme,
  isShuangpinSchemeId,
  type InputSchemeId,
  type ShuangpinSchemeId,
} from '../core/shuangpin';
import { getQuanpinIndex } from '../core/quanpin';
import { normalizeFuzzyPinyinRules, type FuzzyPinyinRuleId } from '../core/fuzzy-pinyin';
import { UserLexicon } from '../core/user-lexicon';
import {
  CHINESE_PUNCTUATION_MAP,
  applyAiProbsToSegment,
  countRightNonPunctChars,
  isCasingOnlyEnSegment,
  isTrailingAsciiCodeClauseBoundary,
  mergeCandidateProbs,
  preserveUserCasing,
} from '../shared/constants';
import type {
  AiSpanOverride,
  AiSpanPrior,
  CorrectionLogEdit,
  CorrectionLogEntry,
  CorrectionLogOverride,
  CorrectionLogSegment,
  DecodedSegment,
  HotwordBundle,
  LexiconData,
  RescoreRequest,
  RescoreSegmentInput,
  RescoreSpanPatch,
  UserLexiconData,
} from '../shared/types';

export interface AndroidEngineSettings {
  autoPunctuation: boolean;
  autoSpaceCjkLatin: boolean;
  /** Auto-capitalize sentence-start English words & standalone `I` / `I'm` / `I've` (default false in headless tests; true on Android IME). */
  autoCapitalizeEnglish?: boolean;
  inputScheme: ShuangpinSchemeId | 'quanpin' | 'ziranma' | 'ms_shuangpin';
  /** Enabled Fuzzy Pinyin (模糊音) rules, e.g. ['en_eng', 'in_ing', 'z_zh'] */
  fuzzyPinyin?: FuzzyPinyinRuleId[];
  openjevMinConfidence: number;
  openjevEnabled?: boolean;
  openjevModel?: string;
  pageSummary?: string;
}

const EN_ABBREVIATIONS_BEFORE_DOT = new Set([
  'e.g', 'i.e', 'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr',
  'vs', 'etc', 'st', 'inc', 'ltd', 'no', 'fig', 'vol', 'al',
]);

const EN_ALWAYS_CAP_WORDS: Record<string, string> = {
  "i'm": "I'm",
  "i've": "I've",
  "i'll": "I'll",
  "i'd": "I'd",
  monday: 'Monday',
  tuesday: 'Tuesday',
  wednesday: 'Wednesday',
  thursday: 'Thursday',
  friday: 'Friday',
  saturday: 'Saturday',
  sunday: 'Sunday',
  january: 'January',
  february: 'February',
  april: 'April',
  june: 'June',
  july: 'July',
  september: 'September',
  october: 'October',
  november: 'November',
  december: 'December',
};

function isAtEnglishSentenceStart(textBefore: string): boolean {
  const clean = (textBefore ?? '').replace(/[\u200B\u200C\u200D\uFEFF]+/g, '');
  if (!clean) return true;
  let idx = clean.length - 1;
  let sawSpace = false;
  while (idx >= 0 && (clean[idx] === ' ' || clean[idx] === '\t' || clean[idx] === '\u00A0')) {
    sawSpace = true;
    idx -= 1;
  }
  if (idx < 0) return true;
  const ch = clean[idx];
  if (ch === '\n' || ch === '\r') return true;
  if (ch === '。' || ch === '！' || ch === '？') return true;

  let punctIdx = idx;
  if (sawSpace && (ch === '"' || ch === "'" || ch === ')' || ch === ']' || ch === '”' || ch === '’')) {
    punctIdx -= 1;
  }
  if (!sawSpace || punctIdx < 0) return false;
  const pCh = clean[punctIdx];
  if (pCh === '!' || pCh === '?') return true;
  if (pCh === '.') {
    if (punctIdx > 0 && clean[punctIdx - 1] === '.') return false;
    let wStart = punctIdx - 1;
    while (wStart >= 0 && /[A-Za-z.]/.test(clean[wStart])) {
      wStart -= 1;
    }
    const tokenBeforeDot = clean.slice(wStart + 1, punctIdx).toLowerCase();
    return !EN_ABBREVIATIONS_BEFORE_DOT.has(tokenBeforeDot);
  }
  return false;
}

function resolveAndroidScheme(inputScheme: AndroidEngineSettings['inputScheme'] | undefined): InputSchemeId {
  if (inputScheme === 'ziranma') return 'zrm';
  if (inputScheme === 'ms_shuangpin') return 'microsoft';
  if (isQuanpinScheme(inputScheme)) return 'quanpin';
  return isShuangpinSchemeId(inputScheme) ? inputScheme : 'xiaohe';
}

export interface AndroidReselectItem {
  index: number;
  /** Short display label for Honeycomb hex cell (e.g. single char or word) */
  text: string;
  /** Full replacement preview string */
  replacementText: string;
  kind: 'en' | 'zh' | 'raw';
  isCurrent: boolean;
  /** 0..1 relative probability rank within its semantic group (higher = closer to center!) */
  priority: number;
  /** Semantic sector group ID (e.g. "zh:fa", "zh:da", "en") */
  groupId: string;
  /** Short human-readable sector tag (e.g. "fa", "da", "EN") */
  groupLabel: string;
  /** Confidence-proportional share (0..1) of Honeycomb angular space for this group */
  groupWeight: number;
}

export interface AndroidCommittedEdit {
  /** UTF-16 characters to delete immediately before the current caret */
  deleteBefore: number;
  /** UTF-16 characters to delete immediately after the current caret */
  deleteAfter: number;
  /** Replacement text to commit before the caret (caret lands immediately after insertText) */
  insertText: string;
  /** Optional replacement text to commit immediately AFTER the caret (caret stays before insertAfterText) */
  insertAfterText?: string;
}

export interface AndroidFallbackCandidates {
  active: boolean;
  centerText: string;
  options: AndroidReselectItem[];
  wholeSpanEnIndex?: number;
  wholeSpanEnText?: string;
  wholeSpanAltEnIndex?: number;
  wholeSpanAltEnText?: string;
}

export interface AndroidEngineSnapshot {
  /** Current composing text to pass to InputConnection.setComposingText() */
  composingText: string;
  /** Optional text that should be committed immediately via InputConnection.commitText() */
  commitText?: string;
  /** Optional targeted in-place replacement on already-committed host text (for tap-to-reselect or post-commit AI healing) */
  committedEdit?: AndroidCommittedEdit;
  /** Whether the keystroke was consumed by the engine (if false, Android handles native key) */
  handled: boolean;
  /** Pending odd Xiaohe key (displayed subtly on spacebar without churning InputConnection) */
  ghostKey: string;
  /** [start, end] UTF-16 ranges inside composingText that are uncertain (subtle underline only) */
  uncertainRanges: [number, number][];
  /** Center character/word currently being modified in Honeycomb picker */
  reselectCenterText: string;
  /** Probability-ranked candidate options for Honeycomb radial picker (closest first!) */
  reselectOptions: AndroidReselectItem[];
  reselectSelectedIndex: number;
  reselectActive: boolean;
  /** Option index in reselectOptions that converts the ENTIRE space-delimited span to English in 1 tap */
  wholeSpanEnIndex?: number;
  /** Display text for the 1-tap whole-span English conversion pill (e.g. "Lego" or "openclaw") */
  wholeSpanEnText?: string;
  /** Optional secondary casing whole-span English option index (e.g. lowercase "lego" alongside "Lego") */
  wholeSpanAltEnIndex?: number;
  /** Optional secondary casing whole-span English display text */
  wholeSpanAltEnText?: string;
  /** Monotonic clause revision for out-of-band OpenJev coalescing */
  revision: number;
  /** Whether this active clause has targets suitable for async OpenJev rescoring */
  needsRescore: boolean;
  /** Non-null when a just-committed clause (on punct/Space) should run a post-commit OpenJev pass */
  committedRescoreId?: number;
  /** Adjacent same-sentence committed clause IDs invalidated for bounded OpenJev propagation */
  extraCommittedRescoreIds?: number[];
  /** Existing committed history IDs superseded and removed by mid-sentence reconciliation */
  supersededCommittedRescoreIds?: number[];
  /** True when the iterative OpenJev fixpoint loop has another neighbor/joint pass queued */
  hasMorePasses?: boolean;
  /** Serialized UserLexicon JSON when dirty after manual candidate selection */
  userLexiconDirty?: boolean;
  /** Resolved intended key sequence for online personal touch-offset EMA calibration */
  resolvedLastRaw?: string;
  /** Serialized `CorrectionLogEntry` JSON emitted when user confirms a text correction (for local accuracy diagnostics) */
  correctionLogEntry?: string;
}

interface OpenJevFixpointSession {
  req: RescoreRequest;
  model: string;
  iteration: number;
  phase: 'main' | 'batch' | 'neighbor' | 'joint';
  telemetry: Map<string, OpenJevSlotTelemetry>;
  seenStates: Set<string>;
  oscillatingIds: Set<string>;
  jointMetas?: OpenJevJointPairMeta[];
  pendingBatches: OpenJevTargetSlot[][];
  hasMorePasses: boolean;
  lastChangedIds: Set<string>;
  jointAttempted: boolean;
}

interface ActiveAndroidClause {
  tokens: ClauseToken[];
  /** Parallel per-token spatial touch streams so EVERY character in the clause retains its tap uncertainty */
  tokenTouchStreams: (TouchKeyDistribution[] | null)[];
  /** Parallel spatial touch distributions for the trailing word token (length == last word token raw.length) */
  lastWordTouchStream: TouchKeyDistribution[];
  ghostKey: string;
  ghostTouchDists: TouchKeyDistribution[];
  segments: DecodedSegment[];
  spans: RenderedSpan[];
  renderedText: string;
  trailingSpace: boolean;
  revision: number;
  lockedChoices: Map<string, string>;
  aiOverrides: AiSpanOverride[];
  userLockedOverrides: AiSpanOverride[];
  resolvedLastRaw?: string;
  resolvedTokens?: ClauseToken[];
  resolvedTokenTouchStreams?: (TouchKeyDistribution[] | null)[];
  preferEnglishAfterSpace?: boolean;
  shrunkFromEnglish?: boolean;
}

interface CommittedClauseRecord {
  id: number;
  renderedText: string;
  /** Trailing punctuation or space committed together with this clause (e.g. "，", "。", " ") */
  trailingSuffix: string;
  /** Left context immediately preceding this committed clause */
  leftContext: string;
  /** Same-line trailing context immediately following this committed clause */
  trailingContext?: string;
  /** Guard preventing recursive ping-pong propagation between adjacent committed clauses */
  isPropagationTarget?: boolean;
  segments: DecodedSegment[];
  spans: RenderedSpan[];
  tokens: ClauseToken[];
  tokenTouchStreams: (TouchKeyDistribution[] | null)[];
  aiOverrides?: CorrectionLogOverride[];
  lastOpenJevReq?: RescoreRequest | null;
  fixpointSession?: OpenJevFixpointSession | null;
}

interface CommittedReselectTarget {
  /** Unchanged text before the editable replacement window inside baseRenderedText */
  prefixBeforeWindow: string;
  /** Unchanged text after the editable replacement window inside baseRenderedText */
  suffixAfterWindow: string;
  /** Original window text before any preview edits */
  origWindowText: string;
  /** Original UTF-16 caret offset inside origWindowText */
  origBefore: number;
  /** Keep caret immediately AFTER the replaced character/word (used for end-of-word left fallback). */
  keepCaretAfterReplacement?: boolean;
  /** Currently displayed window text in host editor */
  curWindowText: string;
  /** UTF-16 chars of curWindowText before current caret */
  curBefore: number;
  /** UTF-16 chars of curWindowText after current caret */
  curAfter: number;
  /** Exact snapped left context preceding `baseRenderedText` for promoted history records */
  leftContextForClause?: string;
  /** Exact same-line trailing context immediately after `baseRenderedText` */
  trailingContextForClause?: string;
  /** Optional reference into committedHistory so confirmed edits update history in place */
  historyRef?: CommittedClauseRecord;
}

interface ReselectOptionMeta {
  groupId: string;
  groupLabel: string;
  groupWeight: number;
  priority: number;
}

interface ReselectState {
  centerText: string;
  options: ReselectOption[];
  optionMeta: ReselectOptionMeta[];
  selectedIndex: number;
  centerIndex: number;
  wholeSpanEnIndex?: number;
  wholeSpanEnText?: string;
  wholeSpanAltEnIndex?: number;
  wholeSpanAltEnText?: string;
  baseSegments: DecodedSegment[];
  baseSpans: RenderedSpan[];
  baseRenderedText: string;
  dirty: boolean;
  committedTarget?: CommittedReselectTarget;
}

const DEFAULT_ANDROID_SETTINGS: AndroidEngineSettings = {
  autoPunctuation: true,
  autoSpaceCjkLatin: true,
  inputScheme: 'xiaohe',
  openjevMinConfidence: 0.55,
  openjevEnabled: false,
  openjevModel: 'qwen3-0.6b-q4',
  pageSummary: 'Android',
};

function isLetter(ch: string): boolean {
  return ch.length === 1 && /^[a-zA-Z]$/.test(ch);
}

function hasAmbiguousAlphaInBoundaryDist(touchDist?: TouchKeyDistribution | null): boolean {
  if (!touchDist || touchDist.length < 2) return false;
  const topLog = touchDist[0].logProb;
  for (let i = 1; i < touchDist.length; i++) {
    const c = touchDist[i];
    if (/^[a-zA-Z]$/.test(c.key) && c.logProb - topLog >= -2.4) {
      return true;
    }
  }
  return false;
}

function isBoundaryPunct(ch: string): boolean {
  return ch.length === 1 && Object.prototype.hasOwnProperty.call(CHINESE_PUNCTUATION_MAP, ch);
}

function cloneSegments(segs: DecodedSegment[]): DecodedSegment[] {
  return segs.map((s) => ({
    ...s,
    alternatives: [...s.alternatives],
    ...(s.swipeRescoreAlternatives
      ? { swipeRescoreAlternatives: [...s.swipeRescoreAlternatives] }
      : {}),
    pinnedChars: s.pinnedChars ? { ...s.pinnedChars } : undefined,
  }));
}

function rebuildTokensFromSegments(segs: DecodedSegment[]): ClauseToken[] {
  const tokens: ClauseToken[] = [];
  for (let i = 0; i < segs.length; i++) {
    const seg = segs[i];
    if (i > 0 && seg.spaceBefore) {
      tokens.push({ kind: 'space', raw: ' ' });
    }
    if (seg.lang === 'punct') {
      tokens.push({ kind: 'punct', raw: seg.raw });
    } else {
      tokens.push({ kind: 'word', raw: seg.raw });
    }
  }
  return tokens;
}

interface AndroidSegmentStreamRange {
  segIndex: number;
  rawStart: number;
  rawEnd: number;
  raw: string;
}

function getAndroidTokenStreamText(tokens: ClauseToken[]): string {
  let out = '';
  for (const tok of tokens) {
    if (tok.raw) out += tok.raw;
  }
  return out;
}

function computeAndroidSegmentStreamRanges(
  tokens: ClauseToken[],
  segments: DecodedSegment[]
): AndroidSegmentStreamRange[] | null {
  const ranges: AndroidSegmentStreamRange[] = [];
  let streamCursor = 0;
  let segIdx = 0;

  for (const tok of tokens) {
    if (!tok.raw) continue;
    if (tok.kind === 'space') {
      streamCursor += tok.raw.length;
      continue;
    }
    if (tok.kind === 'punct') {
      const seg = segments[segIdx];
      if (!seg || seg.raw !== tok.raw) return null;
      ranges.push({
        segIndex: segIdx,
        rawStart: streamCursor,
        rawEnd: streamCursor + tok.raw.length,
        raw: seg.raw,
      });
      streamCursor += tok.raw.length;
      segIdx++;
      continue;
    }
    const tokLower = tok.raw.toLowerCase();
    let consumed = 0;
    while (consumed < tok.raw.length && segIdx < segments.length) {
      const seg = segments[segIdx];
      if (!seg.raw) return null;
      const nextConsumed = consumed + seg.raw.length;
      if (nextConsumed > tok.raw.length) return null;
      if (tokLower.slice(consumed, nextConsumed) !== seg.raw.toLowerCase()) {
        return null;
      }
      ranges.push({
        segIndex: segIdx,
        rawStart: streamCursor + consumed,
        rawEnd: streamCursor + nextConsumed,
        raw: seg.raw,
      });
      consumed = nextConsumed;
      segIdx++;
    }
    if (consumed !== tok.raw.length) return null;
    streamCursor += tok.raw.length;
  }

  return segIdx === segments.length ? ranges : null;
}

function isAndroidOverrideValidForTokens(
  ov: AiSpanOverride,
  tokens: ClauseToken[],
  streamText: string
): boolean {
  if (ov.rawStart < 0 || ov.rawEnd > streamText.length || ov.rawStart >= ov.rawEnd) {
    return false;
  }
  if (streamText.slice(ov.rawStart, ov.rawEnd).toLowerCase() !== ov.raw.toLowerCase()) {
    return false;
  }
  let cursor = 0;
  for (const tok of tokens) {
    if (!tok.raw) continue;
    const tokEnd = cursor + tok.raw.length;
    if (tok.kind === 'word' && ov.rawStart >= cursor && ov.rawEnd <= tokEnd) {
      return true;
    }
    if (tok.kind === 'punct' && ov.rawStart === cursor && ov.rawEnd === tokEnd) {
      return true;
    }
    cursor = tokEnd;
  }
  return false;
}

function upsertAndroidAiOverride(overrides: AiSpanOverride[], next: AiSpanOverride): void {
  for (let i = overrides.length - 1; i >= 0; i--) {
    const o = overrides[i];
    if (o.rawStart < next.rawEnd && o.rawEnd > next.rawStart) {
      overrides.splice(i, 1);
    }
  }
  overrides.push({ ...next });
  overrides.sort((a, b) => a.rawStart - b.rawStart);
}

/**
 * Pure, DOM-free headless VoidInput engine designed to run inside Android QuickJS
 * (and tested directly under Vitest / Node) with 100% shared JointDecoder + UserLexicon
 * + Bayesian SpatialTouchDecoder + Honeycomb Radial Reselect support.
 */
export class AndroidVoidInputEngine {
  private static readonly MAX_COMMITTED_HISTORY = 80;
  /** Time window after a 2-key Shuangpin Chinese char lands where single Backspace deletes only the final (restoring initial ghostKey) */
  private static readonly ZH_FINAL_BACKSPACE_WINDOW_MS = 1200;

  private lexicon: LexiconData | null = null;
  private decoder: JointDecoder | null = null;
  private userLexicon = new UserLexicon();
  private settings: AndroidEngineSettings = { ...DEFAULT_ANDROID_SETTINGS };
  private clause: ActiveAndroidClause | null = null;
  private reselect: ReselectState | null = null;
  private fallbackStrip: ReselectState | null = null;
  private committedHistory: CommittedClauseRecord[] = [];
  private userLexiconDirty = false;
  private lastRescoreReq: RescoreRequest | null = null;
  private liveFixpointSession: OpenJevFixpointSession | null = null;
  private lastLeftContext = '';
  private lastTrailingContext = '';
  private requestCounter = 0;
  private pendingEnglishAfterSpace = false;
  private lastZhSyllableLandedAt = 0;

  init(
    lexicon: LexiconData,
    userLexiconData?: UserLexiconData | null,
    settings?: Partial<AndroidEngineSettings>
  ): void {
    const g = globalThis as unknown as {
      __voidinputNativeLmLookup?: (tableId: number, left: string, right: string) => number;
      __voidinputNativeLmSizes?: () => string;
    };
    if (typeof g.__voidinputNativeLmLookup === 'function') {
      const nativeLookup = g.__voidinputNativeLmLookup;
      const nativeSizes = g.__voidinputNativeLmSizes;
      setNativeLmBackend({
        lookup(tableId, left, right) {
          const val = nativeLookup(tableId, left, right);
          return typeof val === 'number' && !Number.isNaN(val) ? val : undefined;
        },
        getTableSizes:
          typeof nativeSizes === 'function'
            ? () =>
                nativeSizes()
                  .split(',')
                  .map((s) => parseInt(s, 10) || 0)
            : undefined,
      });
    }
    this.lexicon = lexicon;
    this.settings = { ...DEFAULT_ANDROID_SETTINGS, ...(settings ?? {}) };
    const scheme = resolveAndroidScheme(this.settings.inputScheme);
    this.userLexicon = new UserLexicon(undefined, scheme);
    if (userLexiconData) {
      this.userLexicon.load(userLexiconData);
    }
    this.decoder = new JointDecoder(lexicon, this.userLexicon, {
      pinyinScheme: scheme,
      fuzzyPinyin: normalizeFuzzyPinyinRules(this.settings.fuzzyPinyin),
      touchMode: true,
      enableNeighborKeyCorrection: true,
    });
    setHeuristicEnglishLexicon(lexicon.english);
    this.clause = null;
    this.reselect = null;
    this.fallbackStrip = null;
    this.committedHistory = [];
    this.userLexiconDirty = false;
    this.lastRescoreReq = null;
    this.liveFixpointSession = null;
    this.lastLeftContext = '';
    this.lastTrailingContext = '';
    this.pendingEnglishAfterSpace = false;
    this.lastZhSyllableLandedAt = 0;
  }

  updateSettings(partial: Partial<AndroidEngineSettings>): void {
    const prevScheme = resolveAndroidScheme(this.settings.inputScheme);
    this.settings = { ...this.settings, ...partial };
    const scheme = resolveAndroidScheme(this.settings.inputScheme);
    if (scheme !== prevScheme) {
      this.clause = null;
      this.reselect = null;
      this.committedHistory = [];
      this.lastRescoreReq = null;
      this.liveFixpointSession = null;
      this.pendingEnglishAfterSpace = false;
      this.lastZhSyllableLandedAt = 0;
    }
    this.userLexicon.setScheme(scheme);
    this.decoder?.setPinyinScheme(scheme);
    this.decoder?.setFuzzyPinyin(normalizeFuzzyPinyinRules(this.settings.fuzzyPinyin));
  }

  setHotwords(hotwords: HotwordBundle): void {
    this.decoder?.setHotwords(hotwords);
  }

  exportUserLexicon(): UserLexiconData {
    this.userLexiconDirty = false;
    return this.userLexicon.exportData();
  }

  private committedIdCounter = 0;

  private sanitizeTrailingContext(raw = ''): string {
    if (!raw) return '';
    const norm = raw.replace(/\u00A0/g, ' ');
    const nl = norm.indexOf('\n');
    const sameLine = (nl >= 0 ? norm.slice(0, nl) : norm).slice(0, 160);
    return sameLine.trim().length > 0 ? sameLine : '';
  }

  private recordCommittedClause(
    clause: ActiveAndroidClause | null,
    trailingSuffix = '',
    leftContext = this.lastLeftContext,
    trailingContext = ''
  ): CommittedClauseRecord | null {
    if (!clause || clause.segments.length === 0) return null;
    const trimmedText = clause.renderedText.trimEnd();
    if (!trimmedText) return null;
    const cleanTrailing = this.sanitizeTrailingContext(trailingContext);
    const rec: CommittedClauseRecord = {
      id: ++this.committedIdCounter,
      renderedText: trimmedText,
      trailingSuffix,
      leftContext: snapPrefixForKvCache(leftContext, 240, 120),
      ...(cleanTrailing ? { trailingContext: cleanTrailing } : {}),
      isPropagationTarget: false,
      segments: cloneSegments(clause.segments),
      spans: clause.spans.map((sp) => ({ ...sp })),
      tokens: (clause.resolvedTokens ?? clause.tokens).map((t) => ({ ...t })),
      tokenTouchStreams: (clause.resolvedTokenTouchStreams ?? clause.tokenTouchStreams).map((stream) =>
        stream ? stream.map((d) => d.map((c) => ({ ...c }))) : null
      ),
      ...(clause.aiOverrides.length > 0
        ? {
            aiOverrides: clause.aiOverrides.map((ov) => ({
              rawStart: ov.rawStart,
              rawEnd: ov.rawEnd,
              raw: ov.raw,
              text: ov.text,
              lang: ov.lang,
              ...(typeof ov.confidence === 'number' ? { confidence: ov.confidence } : {}),
              ...(ov.pass2Verified ? { pass2Verified: true } : {}),
            })),
          }
        : {}),
    };
    this.committedHistory.push(rec);
    if (this.committedHistory.length > AndroidVoidInputEngine.MAX_COMMITTED_HISTORY) {
      this.committedHistory.splice(
        0,
        this.committedHistory.length - AndroidVoidInputEngine.MAX_COMMITTED_HISTORY
      );
    }
    return rec;
  }

  private ensureClause(leftContext = this.lastLeftContext): ActiveAndroidClause {
    if (!this.clause) {
      const normBefore = leftContext.replace(/\u00A0/g, ' ');
      const afterChineseSpace = /[\u4e00-\u9fff] $/.test(normBefore);
      const preferEnAfterSpace = this.pendingEnglishAfterSpace || afterChineseSpace;
      this.pendingEnglishAfterSpace = false;
      this.clause = {
        tokens: [],
        tokenTouchStreams: [],
        lastWordTouchStream: [],
        ghostKey: '',
        ghostTouchDists: [],
        segments: [],
        spans: [],
        renderedText: '',
        trailingSpace: false,
        revision: 0,
        lockedChoices: new Map(),
        aiOverrides: [],
        userLockedOverrides: [],
        preferEnglishAfterSpace: preferEnAfterSpace,
      };
    }
    return this.clause;
  }

  private isSegUserPinned(seg: DecodedSegment | undefined): boolean {
    if (!seg) return false;
    if (seg.userLocked) return true;
    if (seg.synthesizedFromDom) return false;
    return Boolean(seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0);
  }

  private isChineseContext(leftContext = ''): boolean {
    if (this.clause && this.clause.segments.length > 0) {
      const nonPunct = this.clause.segments.filter((s) => s.lang !== 'punct');
      const last = nonPunct[nonPunct.length - 1];
      if (last) {
        if (last.lang === 'zh') return true;
        if (last.lang === 'en' && !nonPunct.some((s) => s.lang === 'zh')) {
          return false;
        }
        return nonPunct.some((s) => s.lang === 'zh');
      }
    }
    const tail = leftContext.trimEnd();
    if (!tail) return false;
    const lastChar = tail[tail.length - 1];
    return /[\u4e00-\u9fff，。！？；：、（）《》“”‘’]/.test(lastChar);
  }

  private getSpanPriorsForClause(c: ActiveAndroidClause): AiSpanPrior[] {
    if (c.userLockedOverrides.length === 0 && c.aiOverrides.length === 0) return [];
    const streamText = getAndroidTokenStreamText(c.tokens);
    c.userLockedOverrides = c.userLockedOverrides.filter((ov) =>
      isAndroidOverrideValidForTokens(ov, c.tokens, streamText)
    );
    c.aiOverrides = c.aiOverrides.filter(
      (ov) =>
        isAndroidOverrideValidForTokens(ov, c.tokens, streamText) &&
        !c.userLockedOverrides.some(
          (u) => u.rawStart < ov.rawEnd && u.rawEnd > ov.rawStart
        )
    );
    const out: AiSpanPrior[] = [];
    for (const ov of c.userLockedOverrides) {
      out.push({
        start: ov.rawStart,
        end: ov.rawEnd,
        raw: ov.raw,
        text: ov.text,
        lang: ov.lang,
        userLocked: true,
        pass2Verified: true,
        hadRightContext: true,
        uncertain: false,
        ...(ov.canonicalRaw ? { canonicalRaw: ov.canonicalRaw } : {}),
        ...(ov.isOneDrop ? { isOneDrop: true } : {}),
        ...(ov.aiCandidateProbs ? { aiCandidateProbs: { ...ov.aiCandidateProbs } } : {}),
      });
    }
    for (const ov of c.aiOverrides) {
      out.push({
        start: ov.rawStart,
        end: ov.rawEnd,
        raw: ov.raw,
        text: ov.text,
        lang: ov.lang,
        confidence: ov.confidence,
        pass2Verified: ov.pass2Verified,
        hadRightContext: ov.hadRightContext,
        ...(ov.rightContextLen !== undefined ? { rightContextLen: ov.rightContextLen } : {}),
        ...(ov.uncertain !== undefined ? { uncertain: ov.uncertain } : {}),
        ...(ov.canonicalRaw ? { canonicalRaw: ov.canonicalRaw } : {}),
        ...(ov.isOneDrop ? { isOneDrop: true } : {}),
        ...(ov.probsOnly ? { probsOnly: true } : {}),
        ...(ov.aiCandidateProbs ? { aiCandidateProbs: { ...ov.aiCandidateProbs } } : {}),
      });
    }
    return out;
  }

  private persistClauseUserLockedOverrides(c: ActiveAndroidClause): void {
    const effTokens = c.resolvedTokens ?? c.tokens;
    const ranges = computeAndroidSegmentStreamRanges(effTokens, c.segments);
    if (!ranges) return;
    const nextLocked: AiSpanOverride[] = [];
    for (let i = 0; i < c.segments.length; i++) {
      const seg = c.segments[i];
      const range = ranges[i];
      if (!range) continue;
      if (seg.lang !== 'zh' && seg.lang !== 'en' && seg.lang !== 'punct') continue;
      const pinEntries = seg.pinnedChars ? Object.entries(seg.pinnedChars) : [];
      if (seg.userLocked) {
        upsertAndroidAiOverride(nextLocked, {
          rawStart: range.rawStart,
          rawEnd: range.rawEnd,
          raw: seg.raw,
          text: seg.text,
          lang: seg.lang,
          pass2Verified: true,
          hadRightContext: true,
          uncertain: false,
          sourceRevision: c.revision,
          ...(seg.canonicalRaw ? { canonicalRaw: seg.canonicalRaw } : {}),
          ...(seg.isOneDrop ? { isOneDrop: true } : {}),
        });
      } else if (seg.lang === 'zh' && pinEntries.length > 0 && seg.raw.length === [...seg.text].length * 2) {
        // Persist individual pinned characters inside partially locked multi-char segments
        for (const [relKey, ch] of pinEntries) {
          const ci = Number(relKey);
          if (!Number.isInteger(ci) || ci < 0 || !ch) continue;
          const charStart = range.rawStart + ci * 2;
          const charEnd = charStart + 2;
          if (charEnd > range.rawEnd) continue;
          upsertAndroidAiOverride(nextLocked, {
            rawStart: charStart,
            rawEnd: charEnd,
            raw: seg.raw.slice(ci * 2, ci * 2 + 2),
            text: ch,
            lang: 'zh',
            pass2Verified: true,
            hadRightContext: true,
            uncertain: false,
            sourceRevision: c.revision,
          });
        }
      }
    }
    c.userLockedOverrides = nextLocked;
  }

  private persistClauseAiOverrides(c: ActiveAndroidClause): void {
    const effTokens = c.resolvedTokens ?? c.tokens;
    const ranges = computeAndroidSegmentStreamRanges(effTokens, c.segments);
    if (!ranges) return;
    for (let i = 0; i < c.segments.length; i++) {
      const seg = c.segments[i];
      const range = ranges[i];
      const hasRichProbs = Boolean(
        seg.aiCandidateProbs && Object.keys(seg.aiCandidateProbs).length >= 2
      );
      if (!range || this.isSegUserPinned(seg) || (!seg.aiPass2Verified && !hasRichProbs)) continue;
      if (seg.lang !== 'zh' && seg.lang !== 'en' && seg.lang !== 'punct') continue;
      upsertAndroidAiOverride(c.aiOverrides, {
        rawStart: range.rawStart,
        rawEnd: range.rawEnd,
        raw: seg.raw,
        text: seg.text,
        lang: seg.lang,
        confidence: seg.aiConfidence,
        pass2Verified: Boolean(seg.aiPass2Verified),
        hadRightContext: Boolean(seg.aiHadRightContext),
        ...(seg.aiRightContextLen !== undefined
          ? { rightContextLen: seg.aiRightContextLen }
          : {}),
        uncertain: seg.uncertain,
        ...(!seg.aiPass2Verified ? { probsOnly: true } : {}),
        sourceRevision: c.revision,
        ...(seg.canonicalRaw ? { canonicalRaw: seg.canonicalRaw } : {}),
        ...(seg.isOneDrop ? { isOneDrop: true } : {}),
        ...(seg.aiCandidateProbs ? { aiCandidateProbs: { ...seg.aiCandidateProbs } } : {}),
      });
    }
  }

  private materializeResolvedTokens(c: ActiveAndroidClause): void {
    if (c.resolvedTokens && c.resolvedTokens.length > 0) {
      c.tokens = c.resolvedTokens.map((t) => ({ ...t }));
      c.tokenTouchStreams =
        c.resolvedTokenTouchStreams && c.resolvedTokenTouchStreams.length === c.tokens.length
          ? c.resolvedTokenTouchStreams.map((stream) =>
              stream ? stream.map((d) => d.map((x) => ({ ...x }))) : null
            )
          : c.tokens.map((t) =>
              t.kind === 'word' ? Array.from(t.raw, (ch) => [{ key: ch, logProb: 0 }]) : null
            );
      const lastIdx = c.tokens.length - 1;
      c.lastWordTouchStream =
        lastIdx >= 0 && c.tokens[lastIdx].kind === 'word' && c.tokenTouchStreams[lastIdx]
          ? c.tokenTouchStreams[lastIdx]!
          : [];
      c.resolvedTokens = undefined;
      c.resolvedTokenTouchStreams = undefined;
      c.resolvedLastRaw = undefined;
      return;
    }
    const lastTok = c.tokens[c.tokens.length - 1];
    if (lastTok && lastTok.kind === 'word' && c.resolvedLastRaw) {
      lastTok.raw = c.resolvedLastRaw;
    }
  }

  private shouldBypassGhostForAmbiguousBoundary(
    c: ActiveAndroidClause,
    ch: string,
    adapter: ReturnType<JointDecoder['getShuangpinAdapter']>,
    isQuanpin: boolean
  ): boolean {
    const lastIdx = c.tokens.length - 1;
    if (lastIdx < 1) return false;
    const lastTok = c.tokens[lastIdx];
    const chLower = ch.toLowerCase();

    if (
      (lastTok.kind === 'space' || (lastTok.kind === 'punct' && lastTok.raw === '.')) &&
      c.tokens[lastIdx - 1]?.kind === 'word'
    ) {
      const dist = c.tokenTouchStreams[lastIdx]?.[0];
      if (!hasAmbiguousAlphaInBoundaryDist(dist)) return false;
      if (isQuanpin || lastTok.kind === 'punct') return true;
      const topLog = dist![0].logProb;
      for (let i = 1; i < dist!.length; i++) {
        const alt = dist![i];
        if (!/^[a-zA-Z]$/.test(alt.key) || alt.logProb - topLog < -2.4) continue;
        if (adapter.isValidPair(alt.key.toLowerCase() + chLower)) {
          return true;
        }
      }
      const prevRaw = c.tokens[lastIdx - 1].raw.toLowerCase();
      if (prevRaw.length % 2 === 1 || adapter.hasIllegalPair(prevRaw)) {
        return true;
      }
    }

    // If a 1-char word immediately follows an ambiguous boundary (e.g. `bu + [space≈n] + g`),
    // keep the next keystroke live so `g + o` immediately switches back to `不 go` without ghost lag!
    if (lastTok.kind === 'word' && lastTok.raw.length === 1 && lastIdx >= 2) {
      const prevTok = c.tokens[lastIdx - 1];
      if (
        (prevTok.kind === 'space' || (prevTok.kind === 'punct' && prevTok.raw === '.')) &&
        hasAmbiguousAlphaInBoundaryDist(c.tokenTouchStreams[lastIdx - 1]?.[0])
      ) {
        return true;
      }
    }
    return false;
  }

  private redecodeClause(
    leftContext = this.lastLeftContext,
    trailingContext = this.lastTrailingContext
  ): void {
    if (!this.decoder || !this.lexicon || !this.clause) return;
    this.lastLeftContext = leftContext;
    this.lastTrailingContext = trailingContext;
    const c = this.clause;
    if (c.tokens.length === 0) {
      c.segments = [];
      c.spans = [];
      c.renderedText = '';
      c.trailingSpace = false;
      c.resolvedLastRaw = undefined;
      c.resolvedTokens = undefined;
      c.resolvedTokenTouchStreams = undefined;
      c.aiOverrides = [];
      c.userLockedOverrides = [];
      c.revision += 1;
      return;
    }

    const spanPriors = this.getSpanPriorsForClause(c);
    const cleanTrailing = this.sanitizeTrailingContext(trailingContext);
    const spatialRes = decodeClauseWithSpatialModel(
      this.decoder,
      this.lexicon,
      c.tokens,
      c.lastWordTouchStream.length > 0 ? c.lastWordTouchStream : null,
      {
        autoPunctuation: this.settings.autoPunctuation,
        autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
        preferEnglishAfterSpace: Boolean(c.preferEnglishAfterSpace),
        leftContext,
        tokenTouchStreams: c.tokenTouchStreams,
        ...(cleanTrailing ? { trailingContext: cleanTrailing } : {}),
        ...(spanPriors.length > 0 ? { spanPriors } : {}),
      }
    );
    const decoded = spatialRes.segments;
    c.resolvedLastRaw = spatialRes.resolvedLastRaw;
    c.resolvedTokens = spatialRes.resolvedTokens;
    c.resolvedTokenTouchStreams = spatialRes.resolvedTokenTouchStreams;

    // Once a post-Space clause naturally switches into a multi-char Chinese phrase (e.g. long
    // Shuangpin typed after Chinese + Space), drop `preferEnglishAfterSpace` so subsequent Chinese
    // keystrokes stream natively with ghostKey instead of fighting English bias!
    if (
      c.preferEnglishAfterSpace &&
      decoded.some((s) => s.lang === 'zh' && [...s.text].length >= 2)
    ) {
      c.preferEnglishAfterSpace = false;
    }

    for (let i = 0; i < decoded.length; i++) {
      const seg = decoded[i];
      const locked = c.lockedChoices.get(`${i}:${seg.raw}`);
      if (locked && seg.alternatives.includes(locked)) {
        seg.text = locked;
        seg.selectedIndex = seg.alternatives.indexOf(locked);
        seg.userLocked = true;
        seg.uncertain = false;
      }
    }

    const effectiveTokens = c.resolvedTokens ?? c.tokens;
    const trailingSpaceToken =
      effectiveTokens.length > 0 && effectiveTokens[effectiveTokens.length - 1].kind === 'space';
    if (this.settings.autoCapitalizeEnglish) {
      this.applyEnglishAutoCapitalization(decoded, leftContext, trailingSpaceToken);
    }

    const rendered = renderSegmentsWithSpans(decoded, this.settings.autoSpaceCjkLatin);
    const trailingSpace = trailingSpaceToken && rendered.text.length > 0;

    c.segments = decoded;
    c.spans = rendered.spans;
    c.renderedText = trailingSpace ? `${rendered.text} ` : rendered.text;
    c.trailingSpace = trailingSpace;
    c.revision += 1;

    if (!this.settings.openjevEnabled) {
      this.applyHeuristicOffline(
        leftContext,
        this.settings.pageSummary || 'Android',
        trailingContext
      );
    }
  }

  private applyEnglishAutoCapitalization(
    segments: DecodedSegment[],
    leftContext: string,
    tailSettled: boolean
  ): boolean {
    if (segments.length === 0) return false;
    let atSentenceStart = isAtEnglishSentenceStart(leftContext);
    let anyChanged = false;

    const promoteCased = (seg: DecodedSegment, target: string): void => {
      if (seg.text === target) return;
      const orig = seg.text;
      seg.text = target;
      const nextAlts = [target, ...seg.alternatives.filter((a) => a !== target)];
      if (!nextAlts.includes(orig)) {
        nextAlts.splice(1, 0, orig);
      }
      seg.alternatives = nextAlts;
      seg.selectedIndex = 0;
      anyChanged = true;
    };

    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      const isSettled = tailSettled || i < segments.length - 1;
      const prevSeg = i > 0 ? segments[i - 1] : null;
      const prevIsCodeDotOrIdent = Boolean(
        prevSeg &&
          !seg.spaceBefore &&
          (prevSeg.text === '.' ||
            prevSeg.text === '_' ||
            prevSeg.text === '/' ||
            prevSeg.text === '@' ||
            /[A-Za-z0-9_]$/.test(prevSeg.text))
      );

      if (!seg.userLocked && (seg.lang === 'en' || seg.lang === 'raw')) {
        const txt = seg.text;
        const isPureLower = txt === txt.toLowerCase();
        // 1. Standalone pronoun `i` -> `I` (only once boundary-settled & not attached to code token)
        if (txt === 'i' && isSettled && !prevIsCodeDotOrIdent) {
          seg.lang = 'en';
          promoteCased(seg, 'I');
        } else if (isPureLower && EN_ALWAYS_CAP_WORDS[txt]) {
          // 2. Always-capitalized contractions (`I'm`, `I've`, `I'll`, `I'd`) & unambiguous days/months
          if (seg.lang === 'en' || /^i'(m|ve|ll|d)$/.test(txt)) {
            seg.lang = 'en';
            promoteCased(seg, EN_ALWAYS_CAP_WORDS[txt]);
          }
        } else if (
          atSentenceStart &&
          seg.lang === 'en' &&
          isPureLower &&
          !prevIsCodeDotOrIdent &&
          /^[a-z][a-z']*$/.test(txt) &&
          (txt.length >= 2 || (isSettled && (txt === 'a' || txt === 'i')))
        ) {
          // 3. Sentence-start English word capitalization (keep original lowercase in alternatives)
          promoteCased(seg, txt[0].toUpperCase() + txt.slice(1));
        }
      }

      // Advance sentence-start tracker across segments inside this clause
      if (seg.lang === 'punct') {
        if (/[.!?。！？]$/.test(seg.text)) {
          const prevWord = prevSeg?.text?.toLowerCase() ?? '';
          atSentenceStart = !(seg.text === '.' && EN_ABBREVIATIONS_BEFORE_DOT.has(prevWord));
        } else if (!/["')\]”’\s]+$/.test(seg.text)) {
          atSentenceStart = false;
        }
      } else if (seg.text.trim().length > 0) {
        atSentenceStart = false;
      }
    }
    return anyChanged;
  }

  private flushGhostKey(
    leftContext = this.lastLeftContext,
    trailingContext = this.lastTrailingContext
  ): void {
    if (!this.clause || !this.clause.ghostKey) return;
    const g = this.clause.ghostKey;
    const gDists: TouchKeyDistribution[] =
      this.clause.ghostTouchDists.length === g.length
        ? this.clause.ghostTouchDists
        : Array.from(g, (ch) => [{ key: ch, logProb: 0 }]);
    this.clause.ghostKey = '';
    this.clause.ghostTouchDists = [];
    const lastIdx = this.clause.tokens.length - 1;
    const last = this.clause.tokens[lastIdx];
    if (last && last.kind === 'word') {
      last.raw += g;
      this.clause.lastWordTouchStream.push(...gDists);
      this.clause.tokenTouchStreams[lastIdx] = this.clause.lastWordTouchStream;
    } else {
      const stream = [...gDists];
      this.clause.tokens.push({ kind: 'word', raw: g });
      this.clause.tokenTouchStreams.push(stream);
      this.clause.lastWordTouchStream = stream;
    }
    this.redecodeClause(leftContext, trailingContext);
  }

  /**
   * Auto-settle a buffered Quanpin ghost tail (e.g. extendable complete syllable `ni`, `gu`, `chang`)
   * after a brief pause when the user stops typing without pressing Space or a next syllable.
   */
  settleQuanpinGhostKey(
    leftContext: string | null = null,
    trailingContext: string | null = null
  ): AndroidEngineSnapshot {
    if (!this.decoder || !this.clause || !this.clause.ghostKey) {
      return this.buildSnapshot(false);
    }
    if (this.decoder.getPinyinScheme() !== 'quanpin') {
      return this.buildSnapshot(false);
    }
    if (!getQuanpinIndex().canSegmentFull(this.clause.ghostKey.toLowerCase())) {
      return this.buildSnapshot(false);
    }
    const effLeft = leftContext === null ? this.lastLeftContext : leftContext;
    const effTrailing = trailingContext === null ? this.lastTrailingContext : trailingContext;
    this.flushGhostKey(effLeft, effTrailing);
    return this.buildSnapshot(true);
  }

  private hasOpenJevTargetsForSegments(
    segments: DecodedSegment[],
    ignoreSettled = false,
    trailingContext = this.lastTrailingContext
  ): boolean {
    if (!this.decoder || segments.length === 0) return false;
    const req = this.buildRescoreRequestFromSegments(
      segments,
      this.lastLeftContext,
      this.settings.pageSummary || 'Android',
      this.settings.openjevModel || 'qwen3-0.6b-q4',
      ignoreSettled,
      trailingContext
    );
    if (!req) return false;
    if ((req.spanCandidates?.length ?? 0) > 0) return true;
    return (
      getOpenJevTargetSlots(req, true, {
        ignoreSettled,
        maxSlots: Number.POSITIVE_INFINITY,
      }).length > 0
    );
  }

  /**
   * O(N) zero-allocation check used inside `buildSnapshot()` on every keystroke so typing NEVER
   * runs `buildChineseSpanCandidates()` / `generateDiverseNBestChinese()` synchronously per key!
   * The full span/slot request is built lazily ONLY once when the post-typing debounce fires.
   */
  private hasQuickOpenJevTargets(segments: DecodedSegment[]): boolean {
    if (!this.decoder || segments.length === 0) return false;
    const scheme = this.decoder.getPinyinScheme();
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      if (!seg || this.isSegUserPinned(seg) || seg.lang === 'punct') continue;
      if (seg.lang === 'zh') {
        // Unlocked Chinese segment that hasn't completed Pass-2 verification or gained new right context
        if (!seg.aiPass2Verified) return true;
        let rightNonPunct = 0;
        for (let k = i + 1; k < segments.length; k++) {
          const ns = segments[k];
          if (ns && ns.lang !== 'punct') {
            rightNonPunct += [...ns.text].length;
            if (rightNonPunct >= 2) break;
          }
        }
        if (!seg.aiHadRightContext && rightNonPunct > 0) return true;
        if (seg.aiRightContextLen !== undefined && seg.aiRightContextLen < 2 && rightNonPunct >= 2) {
          return true;
        }
        continue;
      }
      if (
        seg.uncertain &&
        seg.alternatives.length > 1 &&
        !isCasingOnlyEnSegment(seg, scheme)
      ) {
        return true;
      }
      if (
        seg.lang === 'en' &&
        !seg.aiHadRightContext &&
        seg.raw.length === 2 &&
        seg.raw === seg.raw.toLowerCase()
      ) {
        const prev = i > 0 ? segments[i - 1] : undefined;
        const next = i + 1 < segments.length ? segments[i + 1] : undefined;
        if (
          (prev && prev.lang === 'zh' && !seg.spaceBefore) ||
          (next && next.lang === 'zh' && !next.spaceBefore)
        ) {
          return true;
        }
      }
    }
    return false;
  }

  private insertCommittedRecordInDocumentOrder(
    rec: CommittedClauseRecord,
    hints?: {
      anchorIdx?: number;
      preEditText?: string;
    }
  ): void {
    const hist = this.committedHistory;
    if (hist.length === 0) {
      hist.push(rec);
      return;
    }

    const recNeedle = rec.renderedText;
    const altNeedle =
      hints?.preEditText && hints.preEditText !== recNeedle ? hints.preEditText : undefined;

    const matchPrefixAlignment = (
      textBeforeCandidate: string,
      candidateLeftCtx: string
    ): boolean => {
      if (textBeforeCandidate.length >= 2 && candidateLeftCtx.length === 0) return false;
      const cmpLen = Math.min(8, textBeforeCandidate.length, candidateLeftCtx.length);
      if (cmpLen < 2) return true;
      return textBeforeCandidate.slice(-cmpLen) === candidateLeftCtx.slice(-cmpLen);
    };

    const containsRec = (haystack: string): boolean => {
      for (const needle of altNeedle ? [recNeedle, altNeedle] : [recNeedle]) {
        if (!needle) continue;
        let pos = haystack.indexOf(needle);
        while (pos >= 0) {
          if (matchPrefixAlignment(haystack.slice(0, pos), rec.leftContext)) {
            return true;
          }
          pos = haystack.indexOf(needle, pos + 1);
        }
      }
      return false;
    };

    const isExistingBeforeNew = (existing: CommittedClauseRecord, idx: number): boolean => {
      if (hints?.anchorIdx !== undefined && idx < hints.anchorIdx) {
        return true;
      }
      if (existing.renderedText) {
        let pos = rec.leftContext.lastIndexOf(existing.renderedText);
        while (pos >= 0) {
          if (matchPrefixAlignment(rec.leftContext.slice(0, pos), existing.leftContext)) {
            return true;
          }
          pos = pos > 0 ? rec.leftContext.lastIndexOf(existing.renderedText, pos - 1) : -1;
        }
      }
      if (existing.trailingContext) {
        for (const needle of altNeedle ? [recNeedle, altNeedle] : [recNeedle]) {
          if (!needle) continue;
          let pos = existing.trailingContext.indexOf(needle);
          while (pos >= 0) {
            if (
              matchPrefixAlignment(
                `${existing.leftContext}${existing.renderedText}${existing.trailingContext.slice(0, pos)}`,
                rec.leftContext
              )
            ) {
              return true;
            }
            pos = existing.trailingContext.indexOf(needle, pos + 1);
          }
        }
      }
      return false;
    };

    const isNewBeforeExisting = (existing: CommittedClauseRecord, idx: number): boolean => {
      if (hints?.anchorIdx !== undefined && idx >= hints.anchorIdx) {
        return true;
      }
      if (rec.trailingContext && existing.renderedText) {
        let pos = rec.trailingContext.indexOf(existing.renderedText);
        while (pos >= 0) {
          if (
            matchPrefixAlignment(
              `${rec.leftContext}${rec.renderedText}${rec.trailingContext.slice(0, pos)}`,
              existing.leftContext
            )
          ) {
            return true;
          }
          pos = rec.trailingContext.indexOf(existing.renderedText, pos + 1);
        }
      }
      if (existing.leftContext && containsRec(existing.leftContext)) {
        return true;
      }
      return false;
    };

    let insertIdx = hist.length;
    if (hints?.anchorIdx !== undefined) {
      insertIdx = Math.max(0, Math.min(hints.anchorIdx, hist.length));
    } else {
      let lastBefore = -1;
      let firstAfter = hist.length;
      for (let i = 0; i < hist.length; i++) {
        const existing = hist[i];
        const before = isExistingBeforeNew(existing, i);
        const after = isNewBeforeExisting(existing, i);
        if (before && !after) {
          lastBefore = i;
        } else if (after && !before && firstAfter === hist.length) {
          firstAfter = i;
        }
      }
      if (firstAfter < hist.length) {
        insertIdx = Math.max(lastBefore + 1, firstAfter);
      } else if (lastBefore >= 0) {
        insertIdx = lastBefore + 1;
      }
    }

    hist.splice(insertIdx, 0, rec);
    while (hist.length > AndroidVoidInputEngine.MAX_COMMITTED_HISTORY) {
      const evictIdx = hist[0] === rec && hist.length > 1 ? 1 : 0;
      hist.splice(evictIdx, 1);
    }
  }

  private serializeReselectOptions(rs: ReselectState | null): AndroidReselectItem[] {
    if (!rs) return [];
    const out: AndroidReselectItem[] = [];
    const { options, optionMeta, centerIndex } = rs;
    const orderedIndices: number[] = [];
    // Emit center first, then all remaining options ordered by within-group priority descending
    if (centerIndex >= 0 && centerIndex < options.length) {
      orderedIndices.push(centerIndex);
    }
    const rest: number[] = [];
    for (let i = 0; i < options.length; i++) {
      if (i !== centerIndex) rest.push(i);
    }
    rest.sort((a, b) => {
      const ma = optionMeta[a];
      const mb = optionMeta[b];
      const wa = ma?.groupWeight ?? 0.5;
      const wb = mb?.groupWeight ?? 0.5;
      const pa = ma?.priority ?? 0.5;
      const pb = mb?.priority ?? 0.5;
      if (pb !== pa) return pb - pa;
      return wb - wa;
    });
    orderedIndices.push(...rest);

    for (const origIdx of orderedIndices) {
      const opt = options[origIdx];
      const meta = optionMeta[origIdx];
      out.push({
        index: origIdx,
        text: opt.text || opt.replacementText,
        replacementText: opt.replacementText,
        kind: opt.kind === 'en' ? 'en' : opt.kind === 'raw' ? 'raw' : 'zh',
        // Keep center anchor fixed so live previewing never shuffles surrounding hex cells
        isCurrent: origIdx === centerIndex,
        priority: meta?.priority ?? 0.5,
        groupId: meta?.groupId ?? (opt.kind === 'en' || opt.kind === 'raw' ? 'en' : 'zh'),
        groupLabel: meta?.groupLabel ?? (opt.kind === 'en' || opt.kind === 'raw' ? 'EN' : '中'),
        groupWeight: meta?.groupWeight ?? 1.0,
      });
    }
    return out;
  }

  private buildSnapshot(
    handled: boolean,
    commitText?: string,
    committedEdit?: AndroidCommittedEdit,
    committedRescoreId?: number,
    hasMorePasses?: boolean,
    extraCommittedRescoreIds?: number[],
    supersededCommittedRescoreIds?: number[],
    correctionLogEntry?: string
  ): AndroidEngineSnapshot {
    const c = this.clause;
    const uncertainRanges: [number, number][] = [];
    let needsRescore = false;

    if (c) {
      for (let i = 0; i < c.segments.length; i++) {
        const seg = c.segments[i];
        const span = c.spans[i];
        if (!seg || !span) continue;
        if (
          !seg.userLocked &&
          seg.uncertain &&
          seg.alternatives.length > 1 &&
          !isCasingOnlyEnSegment(seg, this.decoder?.getPinyinScheme() ?? 'xiaohe')
        ) {
          uncertainRanges.push([span.start, span.end]);
          needsRescore = true;
        }
      }
      // When local/remote OpenJev is enabled, ALSO trigger on confident-looking Chinese homophones & spans
      // (e.g. "是一是"->"试一试", "多因子"->"同音字", "问题是处在"->"问题是出在"), matching Chrome!
      if (!needsRescore && this.settings.openjevEnabled && c.segments.length > 0) {
        needsRescore = this.hasQuickOpenJevTargets(c.segments);
      }
    }

    const reselectOptions = this.serializeReselectOptions(this.reselect);

    return {
      composingText: c?.renderedText ?? '',
      commitText,
      committedEdit,
      handled,
      ghostKey: c?.ghostKey ?? '',
      uncertainRanges,
      reselectCenterText: this.reselect?.centerText ?? '',
      reselectOptions,
      reselectSelectedIndex: this.reselect?.selectedIndex ?? 0,
      reselectActive: Boolean(this.reselect && reselectOptions.length > 1),
      wholeSpanEnIndex: this.reselect?.wholeSpanEnIndex,
      wholeSpanEnText: this.reselect?.wholeSpanEnText,
      wholeSpanAltEnIndex: this.reselect?.wholeSpanAltEnIndex,
      wholeSpanAltEnText: this.reselect?.wholeSpanAltEnText,
      revision: c?.revision ?? 0,
      needsRescore,
      committedRescoreId,
      ...(extraCommittedRescoreIds && extraCommittedRescoreIds.length > 0
        ? { extraCommittedRescoreIds }
        : {}),
      ...(supersededCommittedRescoreIds && supersededCommittedRescoreIds.length > 0
        ? { supersededCommittedRescoreIds }
        : {}),
      ...(hasMorePasses ? { hasMorePasses: true } : {}),
      userLexiconDirty: this.userLexiconDirty || undefined,
      resolvedLastRaw: c?.resolvedLastRaw,
      ...(correctionLogEntry ? { correctionLogEntry } : {}),
    };
  }

  private markZhSyllableLandedIfApplicable(clause: ActiveAndroidClause): void {
    if (!this.decoder || this.decoder.getPinyinScheme() === 'quanpin') {
      this.lastZhSyllableLandedAt = 0;
      return;
    }
    const lastSeg = clause.segments[clause.segments.length - 1];
    const lastTok = clause.tokens[clause.tokens.length - 1];
    const adapter = this.decoder.getShuangpinAdapter();
    if (
      lastSeg?.lang === 'zh' &&
      lastTok?.kind === 'word' &&
      lastTok.raw.length >= 2 &&
      adapter.isValidPair(lastTok.raw.slice(-2).toLowerCase()) &&
      lastSeg.raw.length >= 2 &&
      lastSeg.raw.length % 2 === 0
    ) {
      this.lastZhSyllableLandedAt = Date.now();
    } else {
      this.lastZhSyllableLandedAt = 0;
    }
  }

  onLetter(
    ch: string,
    leftContext: string | null = '',
    touchDist?: TouchKeyDistribution | null,
    trailingContext: string | null = ''
  ): AndroidEngineSnapshot {
    if (!this.decoder) {
      return this.buildSnapshot(false);
    }
    const adapter = this.decoder.getShuangpinAdapter();
    const isCodeKey = isLetter(ch) || (adapter.usesSemicolon && ch === ';');
    if (!isCodeKey) {
      return this.buildSnapshot(false);
    }

    // Typing a new letter confirms/dismisses open reselect picker
    this.reselect = null;
    const effLeft = leftContext === null ? this.lastLeftContext : leftContext;
    const effTrailing = trailingContext === null ? this.lastTrailingContext : trailingContext;
    this.lastLeftContext = effLeft;
    this.lastTrailingContext = effTrailing;
    const c = this.ensureClause(effLeft);
    c.shrunkFromEnglish = false;
    const effectiveDist: TouchKeyDistribution =
      touchDist && touchDist.length > 0 ? touchDist : [{ key: ch, logProb: 0 }];

    const lastIdx = c.tokens.length - 1;
    const lastTok = c.tokens[lastIdx];
    const isLower = ch >= 'a' && ch <= 'z';
    const isQuanpin = this.decoder.getPinyinScheme() === 'quanpin';

    if (isQuanpin) {
      const quanpin = getQuanpinIndex();
      const lastSegQp = c.segments[c.segments.length - 1];
      const hasPriorZh = lastTok?.kind === 'word' && lastSegQp?.lang === 'zh';
      const ghostLeftContext = c.tokens.length === 0 ? effLeft : '';
      const bypassGhostNewWord = this.decoder.shouldBypassGhostKeyForGluedAscii(
        ch,
        ghostLeftContext,
        effTrailing
      );

      if (c.ghostKey) {
        const combined = c.ghostKey + ch;
        const baseDists =
          c.ghostTouchDists.length === c.ghostKey.length
            ? c.ghostTouchDists
            : Array.from(c.ghostKey, (k) => [{ key: k, logProb: 0 }]);
        const combinedDists = [...baseDists, effectiveDist];
        const { flushPrefix, nextGhostTail } = quanpin.analyzeGhostTail(
          combined,
          (s) => this.decoder!.isValidEnglishPrefix(s),
          (s) => this.decoder!.isExactEnglishWord(s),
          hasPriorZh
        );
        if (!flushPrefix) {
          c.ghostKey = nextGhostTail;
          c.ghostTouchDists = combinedDists.slice(combined.length - nextGhostTail.length);
          this.lastZhSyllableLandedAt = 0;
          return this.buildSnapshot(true);
        }
        const flushDists = combinedDists.slice(0, flushPrefix.length);
        const nextDists = combinedDists.slice(flushPrefix.length);
        c.ghostKey = '';
        c.ghostTouchDists = [];
        if (lastTok && lastTok.kind === 'word') {
          lastTok.raw += flushPrefix;
          c.lastWordTouchStream.push(...flushDists);
          c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
        } else {
          const stream = [...flushDists];
          c.tokens.push({ kind: 'word', raw: flushPrefix });
          c.tokenTouchStreams.push(stream);
          c.lastWordTouchStream = stream;
        }
        this.redecodeClause(effLeft, effTrailing);
        if (nextGhostTail) {
          c.ghostKey = nextGhostTail;
          c.ghostTouchDists = nextDists;
        }
        this.lastZhSyllableLandedAt = 0;
        return this.buildSnapshot(true);
      }

      if (
        isLower &&
        (!lastTok || lastTok.kind !== 'word' || hasPriorZh) &&
        !(!hasPriorZh && bypassGhostNewWord) &&
        !this.shouldBypassGhostForAmbiguousBoundary(c, ch, adapter, true)
      ) {
        const { flushPrefix, nextGhostTail } = quanpin.analyzeGhostTail(
          ch,
          (s) => this.decoder!.isValidEnglishPrefix(s),
          (s) => this.decoder!.isExactEnglishWord(s),
          hasPriorZh
        );
        if (!flushPrefix && nextGhostTail) {
          c.ghostKey = nextGhostTail;
          c.ghostTouchDists = [effectiveDist];
          this.lastZhSyllableLandedAt = 0;
          return this.buildSnapshot(true);
        }
      }

      if (lastTok && lastTok.kind === 'word') {
        lastTok.raw += ch;
        c.lastWordTouchStream.push(effectiveDist);
        c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
      } else {
        const stream = [effectiveDist];
        c.tokens.push({ kind: 'word', raw: ch });
        c.tokenTouchStreams.push(stream);
        c.lastWordTouchStream = stream;
      }
      this.redecodeClause(effLeft, effTrailing);
      this.lastZhSyllableLandedAt = 0;
      return this.buildSnapshot(true);
    }

    if (c.ghostKey) {
      const gKey = c.ghostKey;
      const gDists =
        c.ghostTouchDists.length === gKey.length
          ? c.ghostTouchDists
          : Array.from(gKey, (k) => [{ key: k, logProb: 0 }]);
      c.ghostKey = '';
      c.ghostTouchDists = [];
      const combined = gKey + ch;
      if (lastTok && lastTok.kind === 'word') {
        lastTok.raw += combined;
        c.lastWordTouchStream.push(...gDists, effectiveDist);
        c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
      } else {
        const stream = [...gDists, effectiveDist];
        c.tokens.push({ kind: 'word', raw: combined });
        c.tokenTouchStreams.push(stream);
        c.lastWordTouchStream = stream;
      }
      this.redecodeClause(effLeft, effTrailing);
      this.markZhSyllableLandedIfApplicable(c);
      return this.buildSnapshot(true);
    }

    const lastSeg = c.segments[c.segments.length - 1];
    const ghostLeftContext = c.tokens.length === 0 ? effLeft : '';
    const bypassGhostNewWord = this.decoder.shouldBypassGhostKeyForGluedAscii(
      ch,
      ghostLeftContext,
      effTrailing
    );
    const oddZhLeft =
      c.tokens.length === 1 && !lastSeg?.spaceBefore ? effLeft : '';
    const bypassOddZhAfterGlued =
      lastTok?.kind === 'word' &&
      lastSeg?.lang === 'zh' &&
      !/[A-Z]/.test(lastTok.raw) &&
      this.decoder.isExactEnglishWord(
        `${oddZhLeft.match(/([A-Za-z]+)$/)?.[1] ?? ''}${lastTok.raw}${ch}${effTrailing.match(/^([A-Za-z]+)/)?.[1] ?? ''}`.toLowerCase()
      );
    const canHoldOddGhost =
      isLower &&
      !this.shouldBypassGhostForAmbiguousBoundary(c, ch, adapter, false) &&
      (!lastTok || lastTok.kind === 'space' || lastTok.kind === 'punct'
        ? !bypassGhostNewWord
        : !/[A-Z]/.test(lastTok.raw) &&
          lastSeg?.lang === 'zh' &&
          this.decoder.isCompleteShuangpinSequence(lastTok.raw) &&
          !bypassOddZhAfterGlued);

    if (canHoldOddGhost) {
      c.ghostKey = ch;
      c.ghostTouchDists = [effectiveDist];
      this.lastZhSyllableLandedAt = 0;
      return this.buildSnapshot(true);
    }

    if (lastTok && lastTok.kind === 'word') {
      lastTok.raw += ch;
      c.lastWordTouchStream.push(effectiveDist);
      c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
    } else {
      const stream = [effectiveDist];
      c.tokens.push({ kind: 'word', raw: ch });
      c.tokenTouchStreams.push(stream);
      c.lastWordTouchStream = stream;
    }
    this.redecodeClause(effLeft, effTrailing);
    this.markZhSyllableLandedIfApplicable(c);
    return this.buildSnapshot(true);
  }

  /**
   * Coalesce a burst of queued rapid taps into a SINGLE `redecodeClause()` pass while
   * preserving exact Shuangpin ghostKey & per-key TouchKeyDistribution semantics.
   */
  onLettersBatch(
    items: Array<{ ch: string; touchDist?: TouchKeyDistribution | null }>,
    leftContext: string | null = '',
    trailingContext: string | null = ''
  ): AndroidEngineSnapshot {
    if (!this.decoder || items.length === 0) {
      return this.buildSnapshot(false);
    }
    const effLeft = leftContext === null ? this.lastLeftContext : leftContext;
    const effTrailing = trailingContext === null ? this.lastTrailingContext : trailingContext;
    if (items.length === 1) {
      return this.onLetter(items[0].ch, effLeft, items[0].touchDist, effTrailing);
    }

    const adapter = this.decoder.getShuangpinAdapter();
    const isQuanpin = this.decoder.getPinyinScheme() === 'quanpin';
    const quanpin = isQuanpin ? getQuanpinIndex() : null;
    this.reselect = null;
    this.lastLeftContext = effLeft;
    this.lastTrailingContext = effTrailing;
    const c = this.ensureClause(effLeft);
    c.shrunkFromEnglish = false;

    let anyHandled = false;
    let needsDecode = false;

    for (const item of items) {
      const ch = item.ch;
      const isCodeKey = isLetter(ch) || (!isQuanpin && adapter.usesSemicolon && ch === ';');
      if (!isCodeKey) continue;
      anyHandled = true;
      const effectiveDist: TouchKeyDistribution =
        item.touchDist && item.touchDist.length > 0 ? item.touchDist : [{ key: ch, logProb: 0 }];
      const lastIdx = c.tokens.length - 1;
      const lastTok = c.tokens[lastIdx];
      const isLower = ch >= 'a' && ch <= 'z';

      if (isQuanpin && quanpin) {
        const lastSegQp = c.segments[c.segments.length - 1];
        const hasPriorZh =
          lastTok?.kind === 'word' &&
          (lastSegQp ? lastSegQp.lang === 'zh' : quanpin.canSegmentFull(lastTok.raw.toLowerCase()));
        const ghostLeftContext = c.tokens.length === 0 ? effLeft : '';
        const bypassGhostNewWord = this.decoder.shouldBypassGhostKeyForGluedAscii(
          ch,
          ghostLeftContext,
          effTrailing
        );

        if (c.ghostKey) {
          const combined = c.ghostKey + ch;
          const baseDists =
            c.ghostTouchDists.length === c.ghostKey.length
              ? c.ghostTouchDists
              : Array.from(c.ghostKey, (k) => [{ key: k, logProb: 0 }]);
          const combinedDists = [...baseDists, effectiveDist];
          const { flushPrefix, nextGhostTail } = quanpin.analyzeGhostTail(
            combined,
            (s) => this.decoder!.isValidEnglishPrefix(s),
            (s) => this.decoder!.isExactEnglishWord(s),
            hasPriorZh
          );
          if (!flushPrefix) {
            c.ghostKey = nextGhostTail;
            c.ghostTouchDists = combinedDists.slice(combined.length - nextGhostTail.length);
            continue;
          }
          const flushDists = combinedDists.slice(0, flushPrefix.length);
          const nextDists = combinedDists.slice(flushPrefix.length);
          c.ghostKey = nextGhostTail;
          c.ghostTouchDists = nextDists;
          if (lastTok && lastTok.kind === 'word') {
            lastTok.raw += flushPrefix;
            c.lastWordTouchStream.push(...flushDists);
            c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
          } else {
            const stream = [...flushDists];
            c.tokens.push({ kind: 'word', raw: flushPrefix });
            c.tokenTouchStreams.push(stream);
            c.lastWordTouchStream = stream;
          }
          needsDecode = true;
          continue;
        }

        if (
          isLower &&
          (!lastTok || lastTok.kind !== 'word' || hasPriorZh) &&
          !(!hasPriorZh && bypassGhostNewWord) &&
          !this.shouldBypassGhostForAmbiguousBoundary(c, ch, adapter, true)
        ) {
          const { flushPrefix, nextGhostTail } = quanpin.analyzeGhostTail(
            ch,
            (s) => this.decoder!.isValidEnglishPrefix(s),
            (s) => this.decoder!.isExactEnglishWord(s),
            hasPriorZh
          );
          if (!flushPrefix && nextGhostTail) {
            c.ghostKey = nextGhostTail;
            c.ghostTouchDists = [effectiveDist];
            continue;
          }
        }

        if (lastTok && lastTok.kind === 'word') {
          lastTok.raw += ch;
          c.lastWordTouchStream.push(effectiveDist);
          c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
        } else {
          const stream = [effectiveDist];
          c.tokens.push({ kind: 'word', raw: ch });
          c.tokenTouchStreams.push(stream);
          c.lastWordTouchStream = stream;
        }
        needsDecode = true;
        continue;
      }

      if (c.ghostKey) {
        const gKey = c.ghostKey;
        const gDists =
          c.ghostTouchDists.length === gKey.length
            ? c.ghostTouchDists
            : Array.from(gKey, (k) => [{ key: k, logProb: 0 }]);
        c.ghostKey = '';
        c.ghostTouchDists = [];
        const combined = gKey + ch;
        if (lastTok && lastTok.kind === 'word') {
          lastTok.raw += combined;
          c.lastWordTouchStream.push(...gDists, effectiveDist);
          c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
        } else {
          const stream = [...gDists, effectiveDist];
          c.tokens.push({ kind: 'word', raw: combined });
          c.tokenTouchStreams.push(stream);
          c.lastWordTouchStream = stream;
        }
        needsDecode = true;
        continue;
      }

      const lastSeg = c.segments[c.segments.length - 1];
      const ghostLeftContext = c.tokens.length === 0 ? effLeft : '';
      const bypassGhostNewWord = this.decoder.shouldBypassGhostKeyForGluedAscii(
        ch,
        ghostLeftContext,
        effTrailing
      );
      const oddZhLeft =
        c.tokens.length === 1 && !lastSeg?.spaceBefore ? effLeft : '';
      const bypassOddZhAfterGlued =
        lastTok?.kind === 'word' &&
        (!lastSeg || lastSeg.lang === 'zh') &&
        !/[A-Z]/.test(lastTok.raw) &&
        this.decoder.isExactEnglishWord(
          `${oddZhLeft.match(/([A-Za-z]+)$/)?.[1] ?? ''}${lastTok.raw}${ch}${effTrailing.match(/^([A-Za-z]+)/)?.[1] ?? ''}`.toLowerCase()
        );
      const canHoldOddGhost =
        isLower &&
        !this.shouldBypassGhostForAmbiguousBoundary(c, ch, adapter, false) &&
        (!lastTok || lastTok.kind === 'space' || lastTok.kind === 'punct'
          ? !bypassGhostNewWord
          : !/[A-Z]/.test(lastTok.raw) &&
            (!lastSeg || lastSeg.lang === 'zh') &&
            this.decoder.isCompleteShuangpinSequence(lastTok.raw) &&
            !bypassOddZhAfterGlued);

      if (canHoldOddGhost) {
        c.ghostKey = ch;
        c.ghostTouchDists = [effectiveDist];
        continue;
      }

      if (lastTok && lastTok.kind === 'word') {
        lastTok.raw += ch;
        c.lastWordTouchStream.push(effectiveDist);
        c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
      } else {
        const stream = [effectiveDist];
        c.tokens.push({ kind: 'word', raw: ch });
        c.tokenTouchStreams.push(stream);
        c.lastWordTouchStream = stream;
      }
      needsDecode = true;
    }

    if (!anyHandled) {
      return this.buildSnapshot(false);
    }
    if (needsDecode) {
      this.redecodeClause(effLeft, effTrailing);
      if (!c.ghostKey) {
        this.markZhSyllableLandedIfApplicable(c);
      } else {
        this.lastZhSyllableLandedAt = 0;
      }
    } else {
      this.lastZhSyllableLandedAt = 0;
    }
    return this.buildSnapshot(true);
  }

  onSpace(
    leftContext = '',
    trailingContext = '',
    touchDist?: TouchKeyDistribution | null
  ): AndroidEngineSnapshot {
    this.reselect = null;
    this.lastZhSyllableLandedAt = 0;
    this.lastLeftContext = leftContext;
    this.lastTrailingContext = trailingContext;
    if (!this.clause || (this.clause.tokens.length === 0 && !this.clause.ghostKey)) {
      const normBefore = leftContext.replace(/\u00A0/g, ' ');
      if (/[\u4e00-\u9fff]$/.test(normBefore)) {
        this.pendingEnglishAfterSpace = true;
      }
      return this.buildSnapshot(false);
    }

    if (this.clause.ghostKey) {
      this.flushGhostKey(leftContext, trailingContext);
    }

    // Lock in any previously resolved spatial spelling / split / merge before handling this Space!
    const c = this.clause;
    this.materializeResolvedTokens(c);
    const lastTok = c.tokens[c.tokens.length - 1];
    const isAmbiguousSpace = hasAmbiguousAlphaInBoundaryDist(touchDist);

    if (lastTok && (lastTok.kind === 'space' || lastTok.kind === 'punct')) {
      const committed = `${c.renderedText.trimEnd()} `;
      const cleanTail = this.sanitizeTrailingContext(trailingContext);
      const trailingWithSpace = cleanTail
        ? /^\s/.test(cleanTail)
          ? cleanTail
          : ` ${cleanTail}`
        : '';
      const rec = this.recordCommittedClause(c, ' ', leftContext, trailingWithSpace);
      const rescoreId =
        rec &&
        this.settings.openjevEnabled &&
        this.hasOpenJevTargetsForSegments(rec.segments, true, trailingWithSpace)
          ? rec.id
          : undefined;
      this.clause = null;
      this.lastTrailingContext = '';
      return this.buildSnapshot(true, committed, undefined, rescoreId);
    }

    // If `preferEnglishAfterSpace` kept a single non-exact-English live-prefix word in EN (e.g. "这个 da "),
    // re-decode neutrally on Space so genuine Chinese commits cleanly and Space signals English next.
    if (
      this.decoder &&
      c.preferEnglishAfterSpace &&
      c.tokens.length === 1 &&
      lastTok?.kind === 'word' &&
      !this.decoder.isExactEnglishWord(lastTok.raw) &&
      c.segments[c.segments.length - 1]?.lang === 'en'
    ) {
      c.preferEnglishAfterSpace = false;
      this.redecodeClause(leftContext, trailingContext);
    }

    const lastSeg = c.segments[c.segments.length - 1];
    const isStandaloneBilingualHomograph = Boolean(
      this.decoder &&
        c.tokens.length === 1 &&
        lastTok?.kind === 'word' &&
        lastSeg?.lang === 'zh' &&
        this.decoder.isExactEnglishWord(lastTok.raw.toLowerCase())
    );

    // Space after Chinese commits Chinese + literal Space and strongly signals English next —
    // EXCEPT when the tap landed near the top edge of Spacebar adjacent to bottom-row letters
    // (e.g. `bu + [space≈n] + g -> 不能` or `我m + [space≈n] -> 我们`), in which case keep it
    // reversible inside the active clause so Bayesian decoding can heal it on the spot!
    if (lastSeg?.lang === 'zh' && !isStandaloneBilingualHomograph && !isAmbiguousSpace) {
      const committed = `${c.renderedText.trimEnd()} `;
      const cleanTail = this.sanitizeTrailingContext(trailingContext);
      const trailingWithSpace = cleanTail
        ? /^\s/.test(cleanTail)
          ? cleanTail
          : ` ${cleanTail}`
        : '';
      const rec = this.recordCommittedClause(c, ' ', leftContext, trailingWithSpace);
      const rescoreId =
        rec &&
        this.settings.openjevEnabled &&
        this.hasOpenJevTargetsForSegments(rec.segments, true, trailingWithSpace)
          ? rec.id
          : undefined;
      this.clause = null;
      this.lastTrailingContext = '';
      this.pendingEnglishAfterSpace = true;
      return this.buildSnapshot(true, committed, undefined, rescoreId);
    }

    c.tokens.push({ kind: 'space', raw: ' ' });
    c.tokenTouchStreams.push(isAmbiguousSpace && touchDist ? [touchDist] : null);
    c.lastWordTouchStream = [];
    this.redecodeClause(leftContext, trailingContext);
    return this.buildSnapshot(true);
  }

  onPunctuation(
    ch: string,
    leftContext = '',
    trailingContext = '',
    touchDist?: TouchKeyDistribution | null
  ): AndroidEngineSnapshot {
    this.reselect = null;
    if (!this.decoder) {
      return this.buildSnapshot(false);
    }
    const adapter = this.decoder.getShuangpinAdapter();
    const isQuanpin = this.decoder.getPinyinScheme() === 'quanpin';

    // In Quanpin mode, treat apostrophe `'` after a Chinese syllable (e.g. `xi'an`, `fang'an`)
    // as a zero-cost hard syllable boundary instead of committing or breaking into English!
    if (isQuanpin && ch === "'" && this.clause) {
      const c = this.clause;
      const lastSeg = c.segments[c.segments.length - 1];
      const ghostLower = c.ghostKey.toLowerCase();
      const EN_CONTRACTION_PREFIXES = new Set([
        'i', 'it', 'he', 'she', 'we', 'you', 'they', 'that', 'what', 'who',
        'where', 'there', 'here', 'can', 'don', 'won', 'isn', 'aren', 'wasn',
        'weren', 'hasn', 'haven', 'hadn', 'doesn', 'didn', 'wouldn', 'couldn',
        'shouldn', 'let',
      ]);
      const afterZhForApostrophe =
        (ghostLower.length > 0 &&
          /^[a-z]+$/.test(ghostLower) &&
          getQuanpinIndex().canSegmentFull(ghostLower) &&
          !EN_CONTRACTION_PREFIXES.has(ghostLower)) ||
        (!ghostLower && lastSeg?.lang === 'zh');
      if (afterZhForApostrophe) {
        this.lastLeftContext = leftContext;
        this.lastTrailingContext = trailingContext;
        this.lastZhSyllableLandedAt = 0;
        const g = c.ghostKey;
        const gDists: TouchKeyDistribution[] =
          g.length > 0
            ? c.ghostTouchDists.length === g.length
              ? c.ghostTouchDists
              : Array.from(g, (k) => [{ key: k, logProb: 0 }])
            : [];
        c.ghostKey = '';
        c.ghostTouchDists = [];
        const addStr = `${g}'`;
        const addDists: TouchKeyDistribution[] = [...gDists, [{ key: "'", logProb: 0 }]];
        const lastIdx = c.tokens.length - 1;
        const lastTok = c.tokens[lastIdx];
        if (lastTok && lastTok.kind === 'word') {
          lastTok.raw += addStr;
          c.lastWordTouchStream.push(...addDists);
          c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
        } else {
          const stream = [...addDists];
          c.tokens.push({ kind: 'word', raw: addStr });
          c.tokenTouchStreams.push(stream);
          c.lastWordTouchStream = stream;
        }
        this.redecodeClause(leftContext, trailingContext);
        return this.buildSnapshot(true);
      }
    }

    if (!isQuanpin && adapter.usesSemicolon && ch === ';' && this.clause) {
      const c = this.clause;
      const lastTok = c.tokens[c.tokens.length - 1];
      const lastSeg = c.segments[c.segments.length - 1];
      const contentSegs = c.segments.filter((s) => s.lang !== 'punct');
      const lastContentSeg = contentSegs[contentSegs.length - 1];
      const prevContentSeg =
        contentSegs.length >= 2 ? contentSegs[contentSegs.length - 2] : undefined;
      const hasZhInClause = c.segments.some((s) => s.lang === 'zh');
      const hasChineseContext =
        hasZhInClause || (Boolean(leftContext) && /[\u4e00-\u9fff]/.test(leftContext));
      const lineBeforeClause = leftContext.slice(leftContext.lastIndexOf('\n') + 1);
      const isAsciiCodeBeforeClause = isTrailingAsciiCodeClauseBoundary(
        lineBeforeClause,
        hasChineseContext
      );
      if (
        this.decoder.shouldRouteSemicolonAsShuangpin({
          ghostKey: c.ghostKey,
          lastTokenKind: lastTok?.kind,
          lastTokenRaw: lastTok?.raw,
          lastSegLang: lastSeg?.lang,
          lastContentSegLang: lastContentSeg?.lang,
          lastContentSegRaw: lastContentSeg?.raw,
          prevContentSegLang: prevContentSeg?.lang,
          prevContentSegRaw: prevContentSeg?.raw,
          hasChineseContext,
          isAsciiCodeBeforeClause,
        })
      ) {
        return this.onLetter(ch, leftContext, undefined, trailingContext);
      }
    }

    this.lastLeftContext = leftContext;
    this.lastTrailingContext = trailingContext;
    this.lastZhSyllableLandedAt = 0;
    if (this.clause?.ghostKey) {
      this.flushGhostKey(leftContext, trailingContext);
    }
    if (this.clause) {
      this.materializeResolvedTokens(this.clause);
    }

    const isZh = this.isChineseContext(leftContext);
    const shouldLocalize =
      this.settings.autoPunctuation && isBoundaryPunct(ch) && isZh;

    const currentText = this.clause?.renderedText ?? '';
    const beforeChar = (currentText || leftContext).slice(-1);
    const isNumericOrAsciiDot =
      (ch === '.' || ch === ':' || ch === ',') && /[0-9]/.test(beforeChar);

    // If `.` was tapped right next to `m`/`l`/`n` during an active non-numeric clause, keep it
    // reversible inside the clause so Bayesian decoding can heal `x[dot≈m] -> 现`,
    // `so[dot≈m]ething -> something`, or `wo[dot≈m]n -> 我们` while still displaying `.`/`。`
    // cleanly if the user truly ended the sentence!
    if (
      ch === '.' &&
      !isNumericOrAsciiDot &&
      this.clause &&
      this.clause.tokens.length > 0 &&
      this.clause.tokens[this.clause.tokens.length - 1].kind === 'word' &&
      hasAmbiguousAlphaInBoundaryDist(touchDist)
    ) {
      this.clause.tokens.push({ kind: 'punct', raw: '.' });
      this.clause.tokenTouchStreams.push([touchDist!]);
      this.clause.lastWordTouchStream = [];
      this.redecodeClause(leftContext, trailingContext);
      return this.buildSnapshot(true);
    }

    const outPunct =
      shouldLocalize && !isNumericOrAsciiDot
        ? CHINESE_PUNCTUATION_MAP[ch] ?? ch
        : ch;

    if (this.clause && this.clause.renderedText.length > 0) {
      const committed = `${this.clause.renderedText.trimEnd()}${outPunct}`;
      const cleanTail = this.sanitizeTrailingContext(trailingContext);
      const trailingWithPunct = cleanTail ? `${outPunct}${cleanTail}` : '';
      const rec = this.recordCommittedClause(this.clause, outPunct, leftContext, trailingWithPunct);
      const rescoreId =
        rec &&
        this.settings.openjevEnabled &&
        this.hasOpenJevTargetsForSegments(rec.segments, true, trailingWithPunct)
          ? rec.id
          : undefined;
      this.clause = null;
      this.lastRescoreReq = null;
      this.lastLeftContext = '';
      this.lastTrailingContext = '';
      return this.buildSnapshot(true, committed, undefined, rescoreId);
    }

    if (shouldLocalize && !isNumericOrAsciiDot) {
      return this.buildSnapshot(true, outPunct);
    }

    return this.buildSnapshot(false);
  }

  onBackspace(
    isRepeat = false,
    nowMs = Date.now(),
    trailingContext: string | null = null
  ): AndroidEngineSnapshot {
    this.reselect = null;
    const prevZhLandedAt = this.lastZhSyllableLandedAt;
    this.lastZhSyllableLandedAt = 0;
    if (trailingContext !== null) {
      this.lastTrailingContext = trailingContext;
    }

    if (!this.clause) {
      return this.buildSnapshot(false);
    }

    if (this.clause.ghostKey) {
      if (this.clause.ghostKey.length > 1) {
        this.clause.ghostKey = this.clause.ghostKey.slice(0, -1);
        if (this.clause.ghostTouchDists.length > this.clause.ghostKey.length) {
          this.clause.ghostTouchDists = this.clause.ghostTouchDists.slice(
            0,
            this.clause.ghostKey.length
          );
        }
      } else {
        this.clause.ghostKey = '';
        this.clause.ghostTouchDists = [];
      }
      if (!this.clause.ghostKey && this.clause.tokens.length === 0) {
        this.clause = null;
      }
      return this.buildSnapshot(true);
    }

    if (this.clause.tokens.length === 0) {
      this.clause = null;
      return this.buildSnapshot(false);
    }

    const lastIdx = this.clause.tokens.length - 1;
    const lastTok = this.clause.tokens[lastIdx];
    const lastSeg = this.clause.segments[this.clause.segments.length - 1];
    let restoredGhostKey = '';
    let restoredGhostTouchDists: TouchKeyDistribution[] = [];
    let nextShrunkFromEnglish = false;

    if (lastTok.kind === 'space' || lastTok.kind === 'punct') {
      this.clause.tokens.pop();
      this.clause.tokenTouchStreams.pop();
    } else if (lastTok.kind === 'word' && lastTok.raw.length > 1) {
      const wasEnglishWord = lastSeg?.lang === 'en';
      const isResumedFromEnglishBackspace =
        Boolean(this.clause.shrunkFromEnglish) && lastSeg?.lang === 'zh';
      const inEnglishContext =
        wasEnglishWord ||
        lastSeg?.lang !== 'zh' ||
        isResumedFromEnglishBackspace;
      const curStream = this.clause.tokenTouchStreams[lastIdx];

      if (
        this.decoder?.getPinyinScheme() === 'quanpin' &&
        !inEnglishContext &&
        lastSeg?.lang === 'zh'
      ) {
        // Quanpin: delete trailing apostrophe if any, then remove the exact last syllable (1..6 chars = 1 Hanzi)
        if (lastTok.raw.endsWith("'")) {
          lastTok.raw = lastTok.raw.slice(0, -1);
        }
        const alignedSyls =
          lastSeg.syllables && lastSeg.syllables.length > 0
            ? lastSeg.syllables
            : getQuanpinIndex().alignSyllablesForText(lastSeg.raw, lastSeg.text, this.lexicon)
                ?.syllables;
        const lastSyl = alignedSyls?.[alignedSyls.length - 1];
        let trimLen = lastSyl ? Math.min(lastTok.raw.length, lastSyl.length) : 1;
        if (
          trimLen < lastTok.raw.length &&
          lastTok.raw[lastTok.raw.length - trimLen - 1] === "'"
        ) {
          trimLen += 1;
        }
        lastTok.raw = lastTok.raw.slice(0, -trimLen);
        if (curStream) {
          curStream.length = Math.min(curStream.length, lastTok.raw.length);
        }
        if (!lastTok.raw) {
          this.clause.tokens.pop();
          this.clause.tokenTouchStreams.pop();
        }
      } else {
        const isCleanXiaoheTail =
          !inEnglishContext &&
          lastSeg?.lang === 'zh' &&
          lastTok.raw.length >= 2 &&
          this.decoder != null &&
          this.decoder.getShuangpinAdapter().isValidPair(lastTok.raw.slice(-2).toLowerCase()) &&
          lastSeg.raw.length >= 2 &&
          lastSeg.raw.length % 2 === 0;

        // Chrome-matching sub-syllable Backspace: if a 2-key Shuangpin Chinese char JUST landed
        // within 1200ms and this is a single (non-repeat) Backspace, delete ONLY the final key
        // and restore the initial key into `ghostKey` so fixing a mistyped final takes 1 tap!
        const shouldSplitToInitial =
          isCleanXiaoheTail &&
          !isRepeat &&
          prevZhLandedAt > 0 &&
          nowMs - prevZhLandedAt < AndroidVoidInputEngine.ZH_FINAL_BACKSPACE_WINDOW_MS;

        if (shouldSplitToInitial) {
          restoredGhostKey = lastTok.raw.slice(-2, -1);
          restoredGhostTouchDists = [
            curStream && curStream.length >= 2
              ? curStream[curStream.length - 2]
              : [{ key: restoredGhostKey, logProb: 0 }],
          ];
          lastTok.raw = lastTok.raw.slice(0, -2);
          if (curStream) {
            curStream.length = Math.min(curStream.length, lastTok.raw.length);
          }
          if (!lastTok.raw) {
            this.clause.tokens.pop();
            this.clause.tokenTouchStreams.pop();
          }
        } else {
          const trimLen = !inEnglishContext && lastSeg?.lang === 'zh' && lastTok.raw.length >= 2 ? 2 : 1;
          nextShrunkFromEnglish =
            trimLen === 1 && (wasEnglishWord || isResumedFromEnglishBackspace);
          lastTok.raw = lastTok.raw.slice(0, -trimLen);
          if (curStream) {
            curStream.length = Math.min(curStream.length, lastTok.raw.length);
          }
          if (!lastTok.raw) {
            this.clause.tokens.pop();
            this.clause.tokenTouchStreams.pop();
            nextShrunkFromEnglish = false;
          }
        }
      }
    } else {
      this.clause.tokens.pop();
      this.clause.tokenTouchStreams.pop();
    }

    this.clause.shrunkFromEnglish = nextShrunkFromEnglish;

    if (this.clause.tokens.length === 0) {
      if (restoredGhostKey) {
        this.clause.segments = [];
        this.clause.spans = [];
        this.clause.renderedText = '';
        this.clause.trailingSpace = false;
        this.clause.lastWordTouchStream = [];
        this.clause.ghostKey = restoredGhostKey;
        this.clause.ghostTouchDists = restoredGhostTouchDists;
        this.clause.revision += 1;
        return this.buildSnapshot(true);
      }
      this.clause = null;
      return this.buildSnapshot(true);
    }

    const newLastIdx = this.clause.tokens.length - 1;
    const newLastTok = this.clause.tokens[newLastIdx];
    this.clause.lastWordTouchStream =
      newLastTok?.kind === 'word' && this.clause.tokenTouchStreams[newLastIdx]
        ? this.clause.tokenTouchStreams[newLastIdx]!
        : [];

    this.redecodeClause();
    if (restoredGhostKey) {
      this.clause.ghostKey = restoredGhostKey;
      this.clause.ghostTouchDists = restoredGhostTouchDists;
    }
    return this.buildSnapshot(true);
  }

  commit(preserveSpace = false, trailingContext = ''): AndroidEngineSnapshot {
    this.reselect = null;
    this.lastZhSyllableLandedAt = 0;
    if (!this.clause) {
      return this.buildSnapshot(false);
    }
    if (this.clause.ghostKey) {
      this.flushGhostKey();
    }
    this.materializeResolvedTokens(this.clause);
    if (this.settings.autoCapitalizeEnglish && this.clause.segments.length > 0) {
      const changed = this.applyEnglishAutoCapitalization(
        this.clause.segments,
        this.lastLeftContext,
        true
      );
      if (changed) {
        const reRendered = renderSegmentsWithSpans(
          this.clause.segments,
          this.settings.autoSpaceCjkLatin
        );
        this.clause.spans = reRendered.spans;
        this.clause.renderedText = this.clause.trailingSpace
          ? `${reRendered.text} `
          : reRendered.text;
      }
    }
    const text = preserveSpace
      ? this.clause.renderedText
      : this.clause.renderedText.trimEnd();
    const rec = this.recordCommittedClause(
      this.clause,
      '',
      snapPrefixForKvCache(this.lastLeftContext, 240, 120),
      trailingContext
    );
    const rescoreId =
      rec &&
      this.settings.openjevEnabled &&
      this.hasOpenJevTargetsForSegments(rec.segments, true, trailingContext)
        ? rec.id
        : undefined;
    this.clause = null;
    this.lastRescoreReq = null;
    this.liveFixpointSession = null;
    this.lastLeftContext = '';
    this.lastTrailingContext = '';
    return this.buildSnapshot(true, text, undefined, rescoreId);
  }

  /**
   * Record an Android glide/swipe-decoded English word into `committedHistory` so:
   * 1. Double-tapping or spacebar-trackpad framing ANY letter of the word opens Honeycomb
   *    with all ranked swipe alternatives for whole-word replacement (`userLocked`).
   * 2. Layer 2 OpenJev can asynchronously rescore ONLY the geometrically close `rescoreAlternatives`
   *    (skipping OpenJev completely when the swipe trajectory is unambiguous).
   */
  commitSwipedEnglishWord(
    word: string,
    alternatives: string[],
    leftContext = '',
    trailingContext = '',
    rescoreAlternatives?: string[]
  ): AndroidEngineSnapshot {
    this.lastZhSyllableLandedAt = 0;
    this.reselect = null;
    this.clause = null;
    this.lastRescoreReq = null;
    this.liveFixpointSession = null;
    this.pendingEnglishAfterSpace = false;

    const cleanWord = (word ?? '').trim();
    if (!cleanWord) {
      return this.buildSnapshot(false);
    }

    const dedupAlts: string[] = [cleanWord];
    const seen = new Set<string>([cleanWord]);
    for (const alt of alternatives ?? []) {
      const a = (alt ?? '').trim();
      if (!a || seen.has(a)) continue;
      seen.add(a);
      dedupAlts.push(a);
      if (dedupAlts.length >= 12) break;
    }

    let swipeRescoreAlts: string[] | undefined;
    if (rescoreAlternatives !== undefined) {
      const allowedSet = new Set(dedupAlts);
      const dedupRescore: string[] = [cleanWord];
      const seenRescore = new Set<string>([cleanWord]);
      for (const alt of rescoreAlternatives) {
        const a = (alt ?? '').trim();
        if (!a || seenRescore.has(a) || !allowedSet.has(a)) continue;
        seenRescore.add(a);
        dedupRescore.push(a);
        if (dedupRescore.length >= 4) break;
      }
      swipeRescoreAlts = dedupRescore;
    }

    const canRescore = swipeRescoreAlts ? swipeRescoreAlts.length > 1 : dedupAlts.length > 1;

    const seg: DecodedSegment = {
      id: 'seg-0',
      raw: cleanWord.toLowerCase(),
      text: cleanWord,
      lang: 'en',
      alternatives: dedupAlts,
      selectedIndex: 0,
      confidence: canRescore ? 0.68 : 0.96,
      uncertain: canRescore,
      userLocked: false,
      spaceBefore: false,
      isSwiped: true,
      ...(swipeRescoreAlts ? { swipeRescoreAlternatives: swipeRescoreAlts } : {}),
    };

    const synthClause: ActiveAndroidClause = {
      tokens: [{ kind: 'word', raw: cleanWord }],
      tokenTouchStreams: [null],
      lastWordTouchStream: [],
      ghostKey: '',
      ghostTouchDists: [],
      segments: [seg],
      spans: [{ segmentId: 'seg-0', index: 0, start: 0, end: cleanWord.length, prefixSpaceLen: 0 }],
      renderedText: cleanWord,
      trailingSpace: false,
      preferEnglishAfterSpace: false,
      revision: 1,
      lockedChoices: new Map(),
      aiOverrides: [],
      userLockedOverrides: [],
    };

    const snappedLeft = snapPrefixForKvCache(leftContext, 240, 120);
    this.lastLeftContext = snappedLeft;
    this.lastTrailingContext = this.sanitizeTrailingContext(trailingContext);
    const rec = this.recordCommittedClause(synthClause, '', snappedLeft, trailingContext);
    const rescoreId =
      rec &&
      this.settings.openjevEnabled &&
      canRescore &&
      this.hasOpenJevTargetsForSegments(rec.segments, true, trailingContext)
        ? rec.id
        : undefined;
    this.lastLeftContext = '';
    this.lastTrailingContext = '';
    return this.buildSnapshot(true, cleanWord, undefined, rescoreId);
  }

  /**
   * Finish the active composing clause in engine memory while retaining its exact
   * decoded segments inside committedHistory (used when user taps outside composing
   * onto already-committed text).
   */
  clearComposingKeepHistory(trailingContext = ''): AndroidEngineSnapshot {
    this.lastZhSyllableLandedAt = 0;
    let rescoreId: number | undefined;
    if (this.clause) {
      if (this.clause.ghostKey) {
        this.flushGhostKey();
      }
      const rec = this.recordCommittedClause(
        this.clause,
        '',
        snapPrefixForKvCache(this.lastLeftContext, 240, 120),
        trailingContext
      );
      if (
        rec &&
        this.settings.openjevEnabled &&
        this.hasOpenJevTargetsForSegments(rec.segments, true, trailingContext)
      ) {
        rescoreId = rec.id;
      }
    }
    this.clause = null;
    this.reselect = null;
    this.fallbackStrip = null;
    this.lastRescoreReq = null;
    this.liveFixpointSession = null;
    this.lastLeftContext = '';
    this.lastTrailingContext = '';
    this.pendingEnglishAfterSpace = false;
    return this.buildSnapshot(false, undefined, undefined, rescoreId);
  }

  private extractCommittedRecordPins(
    rec: CommittedClauseRecord,
    recStartOffset: number
  ): Array<{ absOffset: number; ch: string }> {
    const out: Array<{ absOffset: number; ch: string }> = [];
    for (let i = 0; i < rec.segments.length && i < rec.spans.length; i++) {
      const seg = rec.segments[i];
      const sp = rec.spans[i];
      if (!seg || !sp || seg.lang === 'punct' || seg.lang === 'raw') continue;
      if (seg.synthesizedFromDom && !seg.userLocked) continue;
      const chars = [...seg.text];
      const entries = seg.pinnedChars ? Object.entries(seg.pinnedChars) : [];
      if (entries.length > 0) {
        for (const [k, ch] of entries) {
          const rel = Number(k);
          if (Number.isInteger(rel) && rel >= 0 && rel < chars.length && ch) {
            let off = recStartOffset + sp.start;
            for (let c = 0; c < rel; c++) off += chars[c].length;
            out.push({ absOffset: off, ch });
          }
        }
      } else if (seg.userLocked) {
        let off = recStartOffset + sp.start;
        for (const ch of chars) {
          out.push({ absOffset: off, ch });
          off += ch.length;
        }
      }
    }
    return out;
  }

  private collectSurvivingCommittedPins(
    combined: string,
    preCombined?: string,
    delStart = 0,
    delEnd = 0,
    extraSourceRecs: ReadonlyArray<{ rec: CommittedClauseRecord; startOffset: number }> = []
  ): Map<number, string> {
    const pins = new Map<number, string>();
    const addMapped = (absOffset: number, ch: string, wasFromPreCombined: boolean): void => {
      if (!ch) return;
      let targetOffset = absOffset;
      if (wasFromPreCombined && preCombined !== undefined && delEnd > delStart) {
        if (absOffset >= delEnd) {
          targetOffset = absOffset - (delEnd - delStart);
        } else if (absOffset >= delStart) {
          return;
        }
      }
      if (
        targetOffset >= 0 &&
        combined.slice(targetOffset, targetOffset + ch.length) === ch
      ) {
        pins.set(targetOffset, ch);
      }
    };

    for (const { rec, startOffset } of extraSourceRecs) {
      for (const p of this.extractCommittedRecordPins(rec, startOffset)) {
        addMapped(p.absOffset, p.ch, false);
      }
    }

    const searchText = preCombined ?? combined;
    const fromPre = preCombined !== undefined;
    for (let h = this.committedHistory.length - 1; h >= 0; h--) {
      const rec = this.committedHistory[h];
      if (!rec.renderedText || !rec.segments.some((s) => this.isSegUserPinned(s))) {
        continue;
      }
      const pos = searchText.lastIndexOf(rec.renderedText);
      if (pos < 0) continue;
      for (const p of this.extractCommittedRecordPins(rec, pos)) {
        addMapped(p.absOffset, p.ch, fromPre);
      }
    }
    return pins;
  }

  /**
   * Recover original user-typed per-character Chinese readings (e.g. `觉` typed as `jn`/`jiao`)
   * inside `[winStart..winEnd)` from non-synthesized `committedHistory` records, surviving both
   * verbatim matches, `preCombined`-mapped deletions, and single-edit mid-clause mutations so
   * polyphones never silently revert to `pinyin-pro`'s default reading (`jue`).
   */
  private collectSurvivingTypedReadings(
    combined: string,
    winStart: number,
    winEnd: number,
    preCombined?: string,
    delStart = 0,
    delEnd = 0,
    extraSourceRecs: ReadonlyArray<{ rec: CommittedClauseRecord; startOffset: number }> = []
  ): Map<number, TypedCharReading> {
    const readings = new Map<number, TypedCharReading>();
    const scores = new Map<number, number>();
    if (!this.decoder || winEnd <= winStart) return readings;
    const normCombined = combined.replace(/\u00A0/g, ' ');
    const normPre = preCombined !== undefined ? preCombined.replace(/\u00A0/g, ' ') : undefined;

    const put = (
      absOffset: number,
      reading: TypedCharReading,
      score: number,
      wasFromPre: boolean
    ): void => {
      let targetOffset = absOffset;
      if (wasFromPre && normPre !== undefined && delEnd > delStart) {
        if (absOffset >= delEnd) {
          targetOffset = absOffset - (delEnd - delStart);
        } else if (absOffset >= delStart) {
          return;
        }
      }
      if (targetOffset < winStart || targetOffset >= winEnd) return;
      if (normCombined.slice(targetOffset, targetOffset + reading.ch.length) !== reading.ch) return;
      const prevScore = scores.get(targetOffset) ?? -1;
      if (score > prevScore) {
        scores.set(targetOffset, score);
        readings.set(targetOffset, reading);
      }
    };

    for (const { rec, startOffset } of extraSourceRecs) {
      for (const item of extractTypedReadingsFromSegments(
        rec.segments,
        rec.spans,
        startOffset,
        this.decoder,
        this.lexicon
      )) {
        put(item.absOffset, item.reading, 3, false);
      }
    }

    for (let h = this.committedHistory.length - 1; h >= 0; h--) {
      const rec = this.committedHistory[h];
      const recText = rec.renderedText.replace(/\u00A0/g, ' ');
      if (!recText) continue;
      if (!rec.segments.some((s) => s.lang === 'zh' && !s.synthesizedFromDom)) continue;

      const relItems = extractTypedReadingsFromSegments(
        rec.segments,
        rec.spans,
        0,
        this.decoder,
        this.lexicon
      );
      if (relItems.length === 0) continue;

      const recLeft = rec.leftContext.replace(/\u00A0/g, ' ');
      const recTrailing = (rec.trailingContext ?? '').replace(/\u00A0/g, ' ');

      // 1. Exact record match inside `combined` (score 3)
      let exactMatchedInWindow = false;
      let pos = normCombined.indexOf(recText);
      while (pos >= 0) {
        if (pos + recText.length > winStart && pos < winEnd) {
          const domPrefix = normCombined.slice(Math.max(0, pos - 40), pos);
          const tailLen = Math.min(recLeft.length, domPrefix.length);
          const prefixOk =
            recText.length >= 2
              ? tailLen < 2 || domPrefix.endsWith(recLeft.slice(-tailLen))
              : tailLen >= 1 && domPrefix.endsWith(recLeft.slice(-tailLen));
          if (prefixOk) {
            exactMatchedInWindow = true;
            for (const item of relItems) {
              put(pos + item.absOffset, item.reading, 3, false);
            }
          }
        }
        pos = normCombined.indexOf(recText, pos + 1);
      }

      // 2. Exact record match inside `preCombined` mapped across `[delStart, delEnd)` (score 2)
      if (!exactMatchedInWindow && normPre !== undefined && delEnd > delStart) {
        const preWinEnd = winEnd + (delEnd - delStart);
        let prePos = normPre.indexOf(recText);
        while (prePos >= 0) {
          if (prePos + recText.length > winStart && prePos < preWinEnd) {
            for (const item of relItems) {
              put(prePos + item.absOffset, item.reading, 2, true);
            }
          }
          prePos = normPre.indexOf(recText, prePos + 1);
        }
      }

      // 3. Partial / single-edit alignment inside `[winStart..winEnd)` when `rec` was edited
      //    in place (e.g. `睡觉。` -> `觉。`, `我要觉` -> `我要去觉`) without `preCombined` (score 1)
      if (!exactMatchedInWindow) {
        const recFull = `${recLeft}${recText}${rec.trailingSuffix}${recTrailing}`;
        for (const item of relItems) {
          const ch = item.reading.ch;
          const ri = item.absOffset;
          const recPos = recLeft.length + ri;
          const recPrefix = recText.slice(0, ri);
          const recSuffix = recText.slice(ri + ch.length);
          let tPos = normCombined.indexOf(ch, winStart);
          while (tPos >= 0 && tPos < winEnd) {
            if ((scores.get(tPos) ?? -1) < 1) {
              const leftNeighborMatch =
                tPos > 0 && recPos > 0 && normCombined[tPos - 1] === recFull[recPos - 1];
              const rightNeighborMatch =
                tPos + ch.length < normCombined.length &&
                recPos + ch.length < recFull.length &&
                normCombined[tPos + ch.length] === recFull[recPos + ch.length];
              const leftGapMatch =
                recPrefix.length >= 2 &&
                normCombined
                  .slice(Math.max(0, tPos - recPrefix.length - 4), tPos)
                  .includes(recPrefix);
              const rightGapMatch =
                recSuffix.length >= 2 &&
                normCombined
                  .slice(tPos + ch.length, tPos + ch.length + recSuffix.length + 4)
                  .includes(recSuffix);
              const soleRemainingMatch =
                recText.length >= 2 &&
                tPos === 0 &&
                tPos + ch.length === normCombined.length &&
                recLeft.length === 0 &&
                rec.trailingSuffix.length === 0 &&
                recTrailing.length === 0;
              if (
                leftNeighborMatch ||
                rightNeighborMatch ||
                leftGapMatch ||
                rightGapMatch ||
                soleRemainingMatch
              ) {
                put(tPos, item.reading, 1, false);
              }
            }
            tPos = normCombined.indexOf(ch, tPos + 1);
          }
        }
      }
    }

    return readings;
  }

  /**
   * Reconcile a mid-sentence native edit (Backspace when composing is empty, OR mid-sentence
   * retype commit) into a sentence-scoped CJK window (`<= maxWindowChars`, stopping at sentence
   * punctuation / newline), preserving ALL surviving `userLocked` pins from overlapping
   * `committedHistory` records and scheduling OpenJev re-evaluation on the FIFO queue.
   */
  reconcileMidSentenceWindow(
    currentTextBeforeCursor: string,
    currentTextAfterCursor = '',
    preDeleteTextBefore?: string,
    maxWindowChars = 20
  ): AndroidEngineSnapshot {
    if (!this.decoder) {
      return this.buildSnapshot(false);
    }
    const normBefore = (currentTextBeforeCursor ?? '').replace(/\u00A0/g, ' ');
    const normAfter = (currentTextAfterCursor ?? '').replace(/\u00A0/g, ' ');
    const combined = normBefore + normAfter;
    const caret = normBefore.length;
    if (!combined) return this.buildSnapshot(false);

    const hasRightCjk = caret < combined.length && /[\u4e00-\u9fff]/.test(combined[caret]);
    const hasLeftCjk = caret > 0 && /[\u4e00-\u9fff]/.test(combined[caret - 1]);
    if (!hasRightCjk && !hasLeftCjk) {
      return this.buildSnapshot(false);
    }

    const synth = this.decoder.synthesizeClauseFromDom(combined, caret, {
      preferRight: hasRightCjk,
      maxWindowChars,
    });
    if (!synth || synth.segments.length === 0 || !synth.segments.some((s) => s.lang === 'zh')) {
      return this.buildSnapshot(false);
    }

    const winStart = synth.anchorOffset;
    const winEnd = winStart + synth.renderedText.length;

    const preCombined =
      preDeleteTextBefore !== undefined
        ? preDeleteTextBefore.replace(/\u00A0/g, ' ') + normAfter
        : undefined;
    const delStart = caret;
    const delEnd =
      preDeleteTextBefore !== undefined
        ? preDeleteTextBefore.replace(/\u00A0/g, ' ').length
        : caret;

    // Identify recently committed records sitting inside `[winStart..winEnd)` so their exact typed
    // raw codes and userLocked choices can be preserved while neighbors are reconciled.
    const extraPinSources: Array<{ rec: CommittedClauseRecord; startOffset: number }> = [];
    const overlappedIndices = new Set<number>();
    let bestAnchorRec: { rec: CommittedClauseRecord; startPos: number } | null = null;
    for (let h = this.committedHistory.length - 1; h >= 0; h--) {
      const rec = this.committedHistory[h];
      if (!rec.renderedText) continue;
      let idx = combined.lastIndexOf(rec.renderedText, winEnd);
      while (idx >= 0 && idx + rec.renderedText.length > winStart) {
        const recEnd = idx + rec.renderedText.length;
        if (idx >= winStart && recEnd <= winEnd) {
          extraPinSources.push({ rec, startOffset: idx });
          overlappedIndices.add(h);
          if (
            !bestAnchorRec ||
            rec.renderedText.length > bestAnchorRec.rec.renderedText.length
          ) {
            bestAnchorRec = { rec, startPos: idx };
          }
          break;
        }
        idx = idx > 0 ? combined.lastIndexOf(rec.renderedText, idx - 1) : -1;
      }
      if (preCombined !== undefined && delEnd > delStart) {
        const preWinEnd = winEnd + (delEnd - delStart);
        let preIdx =
          preWinEnd > 0 ? preCombined.lastIndexOf(rec.renderedText, preWinEnd - 1) : -1;
        while (preIdx >= 0 && preIdx + rec.renderedText.length > winStart) {
          const preRecEnd = preIdx + rec.renderedText.length;
          if (preIdx < preWinEnd && preRecEnd > winStart) {
            let isDownstreamDuplicate = false;
            const laterIdx = preCombined.indexOf(rec.renderedText, preWinEnd);
            if (laterIdx >= preWinEnd && rec.leftContext.length >= 2) {
              const laterPrefix = preCombined.slice(Math.max(0, laterIdx - 40), laterIdx);
              const prePrefix = preCombined.slice(Math.max(0, preIdx - 40), preIdx);
              const tailLater = laterPrefix.slice(
                -Math.min(rec.leftContext.length, laterPrefix.length)
              );
              const tailPre = prePrefix.slice(-Math.min(rec.leftContext.length, prePrefix.length));
              if (
                tailLater.length >= 2 &&
                rec.leftContext.endsWith(tailLater) &&
                !rec.leftContext.endsWith(tailPre || '\u0000')
              ) {
                isDownstreamDuplicate = true;
              }
            }
            if (!isDownstreamDuplicate) {
              overlappedIndices.add(h);
              break;
            }
          }
          preIdx = preIdx > 0 ? preCombined.lastIndexOf(rec.renderedText, preIdx - 1) : -1;
        }
      }
    }

    const pins = this.collectSurvivingCommittedPins(
      combined,
      preCombined,
      delStart,
      delEnd,
      extraPinSources
    );
    const typedReadings = this.collectSurvivingTypedReadings(
      combined,
      winStart,
      winEnd,
      preCombined,
      delStart,
      delEnd,
      extraPinSources
    );

    let finalSegments: DecodedSegment[] = [];
    if (
      bestAnchorRec &&
      bestAnchorRec.rec.segments.some((s) => s.lang === 'zh' && !s.synthesizedFromDom)
    ) {
      const anchorStart = bestAnchorRec.startPos;
      const anchorEnd = anchorStart + bestAnchorRec.rec.renderedText.length;
      const leftLen = anchorStart - winStart;
      const rightLen = winEnd - anchorEnd;
      const leftSide =
        leftLen > 0
          ? this.decoder.synthesizeClauseFromDom(combined.slice(winStart, anchorStart), leftLen, {
              preferRight: false,
              maxWindowChars: leftLen,
            })
          : null;
      const rightSide =
        rightLen > 0
          ? this.decoder.synthesizeClauseFromDom(combined.slice(anchorEnd, winEnd), 0, {
              preferRight: true,
              maxWindowChars: rightLen,
            })
          : null;

      if (
        (leftLen === 0 || (leftSide && leftSide.renderedText === combined.slice(winStart, anchorStart))) &&
        (rightLen === 0 || (rightSide && rightSide.renderedText === combined.slice(anchorEnd, winEnd)))
      ) {
        const leftPinned = leftSide
          ? applySurvivingPinsToSynthesizedSegments(
              leftSide.segments,
              leftSide.spans,
              winStart,
              pins,
              this.decoder,
              this.lexicon,
              (baseId, ci) => `${baseId}_ml${ci}_${++this.requestCounter}`,
              typedReadings
            )
          : [];
        const rightPinned = rightSide
          ? applySurvivingPinsToSynthesizedSegments(
              rightSide.segments,
              rightSide.spans,
              anchorEnd,
              pins,
              this.decoder,
              this.lexicon,
              (baseId, ci) => `${baseId}_mr${ci}_${++this.requestCounter}`,
              typedReadings
            )
          : [];
        const midSegs = cloneSegments(bestAnchorRec.rec.segments);
        this.resetUnlockedAiStateForRescore(midSegs);
        finalSegments = [...leftPinned, ...midSegs, ...rightPinned].map((s, idx) => ({
          ...s,
          id: `seg-${idx}`,
          ...(idx === 0 ? {} : { spaceBefore: false }),
        }));
      }
    }

    if (finalSegments.length === 0) {
      finalSegments = applySurvivingPinsToSynthesizedSegments(
        synth.segments,
        synth.spans,
        winStart,
        pins,
        this.decoder,
        this.lexicon,
        (baseId, ci) => `${baseId}_ms${ci}_${++this.requestCounter}`,
        typedReadings
      ).map((s, idx) => ({ ...s, id: `seg-${idx}` }));
    }

    const rendered = renderSegmentsWithSpans(
      finalSegments,
      this.settings.autoSpaceCjkLatin
    );
    if (rendered.text !== synth.renderedText) {
      return this.buildSnapshot(false);
    }

    // Remove superseded overlapping history records cleanly so back-patch & Honeycomb stay aligned
    let firstOverlappedIdx: number | undefined;
    const supersededIds: number[] = [];
    if (overlappedIndices.size > 0) {
      const sortedOverlapped = Array.from(overlappedIndices).sort((a, b) => a - b);
      firstOverlappedIdx = sortedOverlapped[0];
      for (const idx of sortedOverlapped) {
        const removed = this.committedHistory[idx];
        if (removed) supersededIds.push(removed.id);
      }
      this.committedHistory = this.committedHistory.filter((_, idx) => !overlappedIndices.has(idx));
    }

    const cleanTrailing = this.sanitizeTrailingContext(combined.slice(winEnd));
    const rec: CommittedClauseRecord = {
      id: ++this.committedIdCounter,
      renderedText: rendered.text,
      trailingSuffix: '',
      leftContext: snapPrefixForKvCache(combined.slice(0, winStart), 240, 120),
      ...(cleanTrailing ? { trailingContext: cleanTrailing } : {}),
      isPropagationTarget: false,
      segments: finalSegments,
      spans: rendered.spans.map((sp) => ({ ...sp })),
      tokens: rebuildTokensFromSegments(finalSegments),
      tokenTouchStreams: [],
    };
    this.insertCommittedRecordInDocumentOrder(rec, { anchorIdx: firstOverlappedIdx });

    const rescoreId =
      this.settings.openjevEnabled &&
      this.hasOpenJevTargetsForSegments(rec.segments, true, cleanTrailing)
        ? rec.id
        : undefined;
    return this.buildSnapshot(
      true,
      undefined,
      undefined,
      rescoreId,
      undefined,
      undefined,
      supersededIds.length > 0 ? supersededIds : undefined
    );
  }

  reset(): AndroidEngineSnapshot {
    this.lastZhSyllableLandedAt = 0;
    this.clause = null;
    this.reselect = null;
    this.fallbackStrip = null;
    this.committedHistory = [];
    this.lastRescoreReq = null;
    this.liveFixpointSession = null;
    this.lastLeftContext = '';
    this.lastTrailingContext = '';
    this.pendingEnglishAfterSpace = false;
    return this.buildSnapshot(true);
  }

  /**
   * Align `baseSegments[targetSegIdx]` back to its originating word token's spatial
   * touch stream so Honeycomb can surface nearby-key alternatives (e.g. `fa` + `da`
   * when the tap landed between `f` and `d`).
   */
  private extractTargetTouchDists(
    baseSegments: DecodedSegment[],
    targetSegIdx: number,
    tokens?: ClauseToken[],
    tokenTouchStreams?: (TouchKeyDistribution[] | null)[]
  ): TouchKeyDistribution[] | null {
    if (!tokens || !tokenTouchStreams || tokens.length === 0) return null;
    let tokIdx = 0;
    let rawPosInTok = 0;

    const advanceToNextWord = () => {
      while (tokIdx < tokens.length && tokens[tokIdx].kind !== 'word') {
        tokIdx++;
      }
      rawPosInTok = 0;
    };
    advanceToNextWord();

    for (let i = 0; i <= targetSegIdx && i < baseSegments.length; i++) {
      const s = baseSegments[i];
      if (s.lang === 'punct') {
        if (tokIdx < tokens.length && tokens[tokIdx].kind === 'punct') {
          tokIdx++;
        }
        advanceToNextWord();
        continue;
      }
      if (i > 0 && s.spaceBefore && rawPosInTok > 0) {
        tokIdx++;
        advanceToNextWord();
      }
      if (tokIdx >= tokens.length) return null;
      const tok = tokens[tokIdx];
      const segRawLen = s.raw.length;
      if (rawPosInTok + segRawLen > tok.raw.length && rawPosInTok > 0) {
        tokIdx++;
        advanceToNextWord();
      }
      if (tokIdx >= tokens.length) return null;
      const curTok = tokens[tokIdx];
      const startPos = rawPosInTok;
      rawPosInTok += segRawLen;

      if (i === targetSegIdx) {
        const stream = tokenTouchStreams[tokIdx];
        if (!stream || stream.length !== curTok.raw.length) return null;
        if (startPos + segRawLen <= stream.length) {
          return stream.slice(startPos, startPos + segRawLen);
        }
        return null;
      }

      if (rawPosInTok >= curTok.raw.length) {
        tokIdx++;
        advanceToNextWord();
      }
    }
    return null;
  }

  private computeSpaceDelimitedTokenSpan(
    baseSegments: DecodedSegment[],
    targetSegIdx: number
  ): { startSegIndex: number; endSegIndex: number; raw: string } | undefined {
    if (targetSegIdx < 0 || targetSegIdx >= baseSegments.length) return undefined;
    if (baseSegments[targetSegIdx]?.lang === 'punct') return undefined;
    let start = targetSegIdx;
    while (
      start > 0 &&
      !baseSegments[start].spaceBefore &&
      baseSegments[start - 1].lang !== 'punct'
    ) {
      start--;
    }
    let end = targetSegIdx;
    while (
      end + 1 < baseSegments.length &&
      !baseSegments[end + 1].spaceBefore &&
      baseSegments[end + 1].lang !== 'punct'
    ) {
      end++;
    }
    const raw = baseSegments
      .slice(start, end + 1)
      .map((s) => s.raw)
      .join('');
    if (!raw) return undefined;
    return { startSegIndex: start, endSegIndex: end, raw };
  }

  /**
   * Recover the exact, semantic-free, pure nearest-key raw string tapped by the user
   * for the space/punctuation-delimited word span starting at `wordStartSeg`.
   * Even when `SpatialTouchDecoder` or English spell-correction rewrites `segment.raw`,
   * `tokens` / `tokenTouchStreams` preserve the literal nearest-key sequence so users
   * can ALWAYS carefully type any OOV word and pick it directly from Honeycomb!
   */
  private extractLiteralTokenForSpan(
    baseSegments: DecodedSegment[],
    wordStartSeg: number,
    tokens?: ClauseToken[],
    tokenTouchStreams?: (TouchKeyDistribution[] | null)[]
  ): string | null {
    if (!tokens || tokens.length === 0 || wordStartSeg < 0 || wordStartSeg >= baseSegments.length) {
      return null;
    }
    let spanOrdinal = 0;
    for (let i = 0; i < wordStartSeg; i++) {
      const cur = baseSegments[i];
      const next = baseSegments[i + 1];
      if (cur.lang === 'punct') continue;
      if (next && (next.lang === 'punct' || next.spaceBefore)) {
        spanOrdinal++;
      }
    }
    let wordTokIdx = -1;
    let seenWords = 0;
    for (let t = 0; t < tokens.length; t++) {
      if (tokens[t].kind !== 'word') continue;
      if (seenWords === spanOrdinal) {
        wordTokIdx = t;
        break;
      }
      seenWords++;
    }
    if (wordTokIdx < 0) return null;
    const stream = tokenTouchStreams?.[wordTokIdx];
    if (stream && stream.length > 0) {
      const nearest = stream.map((d) => d[0]?.key ?? '').join('');
      if (nearest) return nearest;
    }
    return tokens[wordTokIdx].raw || null;
  }

  /**
   * Expand Slot-Machine candidates with:
   * 1. Deeper same-sound homophones (up to 22 chars so organic Honeycomb can grow beyond 3 layers)
   * 2. Spatial nearby-key syllables (e.g. tap between `f` and `d` -> both `fa` AND `da` sectors!)
   * 3. Spatial nearby-key English words for ambiguous taps
   * 4. Whole space-delimited span English conversion at Ring-1 priority #1 (1 tap switches the entire
   *    space-delimited Chinese span to English instead of character-by-character!)
   * 5. Confidence-proportional `groupWeight` per sector (`zh:fa` vs `zh:da`, or `zh` vs `en`)
   */
  private buildGroupedHoneycombOptions(
    baseSegments: DecodedSegment[],
    targetSegIdx: number,
    charOffsetInSeg: number,
    preferRight: boolean,
    slot: SlotMachineCandidates,
    tokens?: ClauseToken[],
    tokenTouchStreams?: (TouchKeyDistribution[] | null)[],
    surroundingChars?: { leftChar?: string; rightChar?: string }
  ): {
    options: ReselectOption[];
    optionMeta: ReselectOptionMeta[];
    centerIndex: number;
    wholeSpanEnIndex?: number;
    wholeSpanEnText?: string;
    wholeSpanAltEnIndex?: number;
    wholeSpanAltEnText?: string;
  } {
    const seg = baseSegments[targetSegIdx];
    const adapter = this.decoder!.getShuangpinAdapter();
    const isQuanpin = this.decoder!.getPinyinScheme() === 'quanpin';
    const quanpin = isQuanpin ? getQuanpinIndex() : null;
    const chars = [...seg.text];
    const qpAlignedSyllables =
      isQuanpin && quanpin && seg.lang === 'zh' && chars.length > 0
        ? seg.syllables && seg.syllables.length === chars.length
          ? seg.syllables
          : (quanpin.alignSyllablesForText(seg.raw, seg.text, this.lexicon)?.syllables ??
            (seg.canonicalRaw && seg.canonicalRaw.length === chars.length * 2
              ? Array.from({ length: chars.length }, (_, idx) => {
                  const canon = seg.canonicalRaw!.slice(idx * 2, idx * 2 + 2);
                  return quanpin.fromCanonicalSyllable(canon) ?? canon;
                })
              : null))
        : null;
    const isShuangpinZhSeg =
      !isQuanpin &&
      seg.lang === 'zh' &&
      chars.length > 0 &&
      seg.raw.length === chars.length * 2 &&
      adapter.isCodeString(seg.raw.toLowerCase());
    const isQuanpinZhSeg = Boolean(
      isQuanpin && qpAlignedSyllables && qpAlignedSyllables.length === chars.length
    );
    const isZhCharAlignedSeg = isShuangpinZhSeg || isQuanpinZhSeg;
    const targetCharIdx = isZhCharAlignedSeg
      ? preferRight
        ? Math.max(0, Math.min(charOffsetInSeg, chars.length - 1))
        : charOffsetInSeg > 0
          ? Math.min(charOffsetInSeg - 1, chars.length - 1)
          : 0
      : 0;
    const primaryRawSyl = isQuanpinZhSeg && qpAlignedSyllables
      ? qpAlignedSyllables[targetCharIdx].toLowerCase()
      : isShuangpinZhSeg
        ? seg.raw.slice(targetCharIdx * 2, targetCharIdx * 2 + 2).toLowerCase()
        : isQuanpin && quanpin && quanpin.isValidSyllable(seg.raw.toLowerCase())
          ? seg.raw.toLowerCase()
          : !isQuanpin && seg.raw.length === 2 && adapter.isValidPair(seg.raw.toLowerCase())
            ? seg.raw.toLowerCase()
            : '';
    // Code used for `decoder.getZhCharCandidates(...)` (2-char canonical Xiaohe in Quanpin; scheme code in Shuangpin)
    const primaryLookupCode = isQuanpin && quanpin
      ? (primaryRawSyl ? (quanpin.toCanonicalSyllable(primaryRawSyl) ?? '') : '')
      : primaryRawSyl;
    const primarySyl = primaryRawSyl;

    const primaryZhGroupId = primarySyl ? `zh:${primarySyl}` : 'zh';
    const primaryZhLabel = primarySyl || '中';
    const primarySylCharSet = new Set<string>();
    if (primaryLookupCode && adapter.isValidPair(primaryLookupCode)) {
      for (const cand of this.decoder!.getZhCharCandidates(primaryLookupCode)) {
        primarySylCharSet.add(cand.text);
      }
    }
    const segDistsPre = this.extractTargetTouchDists(
      baseSegments,
      targetSegIdx,
      tokens,
      tokenTouchStreams
    );
    const hasSpatialBorderAmbiguity = Boolean(
      segDistsPre &&
        isShuangpinZhSeg &&
        targetCharIdx * 2 + 2 <= segDistsPre.length &&
        [segDistsPre[targetCharIdx * 2], segDistsPre[targetCharIdx * 2 + 1]].some(
          (d) => d && d.length >= 2 && d[1].logProb - d[0].logProb >= -1.2
        )
    );
    // Identify the enclosing space/punctuation-delimited word span `[wordStartSeg..wordEndSeg]`
    const spanInfo = this.computeSpaceDelimitedTokenSpan(baseSegments, targetSegIdx);
    const wordStartSeg = spanInfo?.startSegIndex ?? targetSegIdx;
    const wordEndSeg = spanInfo?.endSegIndex ?? targetSegIdx;
    const wordSpanRaw = spanInfo?.raw ?? seg.raw;
    const literalSpanRaw =
      this.extractLiteralTokenForSpan(baseSegments, wordStartSeg, tokens, tokenTouchStreams) ??
      wordSpanRaw;
    const wordSpanText = baseSegments
      .slice(wordStartSeg, wordEndSeg + 1)
      .map((s) => s.text)
      .join('');
    const segRawLower = seg.raw.toLowerCase();
    const wordRawLower = wordSpanRaw.toLowerCase();
    const literalLower = literalSpanRaw.toLowerCase();
    const isMultiSegSpan = wordEndSeg > wordStartSeg;
    const spanCharCount = [...wordSpanText].length;

    const centerCharForReadings = chars[targetCharIdx] ?? '';
    const isPhraseDisambiguatedSynth = Boolean(
      seg.synthesizedFromDom &&
        spanCharCount >= 2 &&
        centerCharForReadings !== '的' &&
        primaryLookupCode &&
        primarySylCharSet.size > 0
    );
    const centerReadings = new Set<string>(
      seg.synthesizedFromDom &&
        !isPhraseDisambiguatedSynth &&
        !hasSpatialBorderAmbiguity &&
        centerCharForReadings &&
        /[\u4e00-\u9fff]/.test(centerCharForReadings)
        ? this.decoder!.getAllSchemeCodesForChar(centerCharForReadings)
        : []
    );
    const resolveZhGroup = (displayLabel: string): { gid: string; label: string } => {
      if (!primarySyl || primarySylCharSet.size === 0) {
        return { gid: primaryZhGroupId, label: primaryZhLabel };
      }
      if ([...displayLabel].length === 1 && /[\u4e00-\u9fff]/.test(displayLabel)) {
        if (primarySylCharSet.has(displayLabel)) {
          return { gid: primaryZhGroupId, label: primaryZhLabel };
        }
        const codes = this.decoder!.getAllSchemeCodesForChar(displayLabel);
        if (primaryLookupCode && codes.includes(primaryLookupCode)) {
          return { gid: primaryZhGroupId, label: primaryZhLabel };
        }
        // Only split into a separate reading sector if the char belongs to another genuine
        // reading of the polyphonic center character (e.g. `的` -> `de` vs `di`).
        const polyCode = codes.find((c) => c !== primaryLookupCode && centerReadings.has(c));
        if (polyCode) {
          const polyLabel = isQuanpin && quanpin
            ? (quanpin.fromCanonicalSyllable(polyCode) ?? polyCode)
            : polyCode;
          return { gid: `zh:${polyLabel}`, label: polyLabel };
        }
      }
      return { gid: primaryZhGroupId, label: primaryZhLabel };
    };
    const hasExplicitSpaceBoundary = Boolean(
      baseSegments[wordStartSeg]?.spaceBefore ||
        baseSegments[wordEndSeg + 1]?.spaceBefore ||
        (this.clause?.segments === baseSegments &&
          (this.clause.trailingSpace || this.clause.preferEnglishAfterSpace))
    );
    const hasSpaceContext = Boolean(
      seg.lang === 'en' ||
        seg.lang === 'raw' ||
        hasExplicitSpaceBoundary ||
        (tokens && tokens.some((t) => t.kind === 'space'))
    );
    const isEligibleWholeSpanAscii =
      /^[A-Za-z][A-Za-z0-9_'-]{1,31}$/.test(wordSpanRaw) && wordSpanText !== wordSpanRaw;
    const isEligibleLiteralAscii =
      /^[A-Za-z][A-Za-z0-9_'-]{1,31}$/.test(literalSpanRaw) && wordSpanText !== literalSpanRaw;

    const options: ReselectOption[] = [];
    const optGroupIds: string[] = [];
    const optGroupLabels: string[] = [];
    const optOrigSlotDist: number[] = [];
    const optPriorityBoost: number[] = [];
    const seenDisplayLabels = new Set<string>();

    // Always place the center option first at index 0 so centerIndex = 0 and its label is reserved
    const rawCenterOpt = slot.options[slot.centerIndex] ?? slot.options[0];
    const centerDisplayLabel = (rawCenterOpt?.text || rawCenterOpt?.replacementText || seg.text).trim();
    if (rawCenterOpt) {
      const isEnCenter = rawCenterOpt.kind === 'en' || rawCenterOpt.kind === 'raw';
      options.push(rawCenterOpt);
      optGroupIds.push(isEnCenter ? 'en' : primaryZhGroupId);
      optGroupLabels.push(isEnCenter ? 'EN' : primaryZhLabel);
      optOrigSlotDist.push(0);
      optPriorityBoost.push(0);
      if (centerDisplayLabel) {
        seenDisplayLabels.add(centerDisplayLabel);
      }
    }
    const centerIndex = 0;

    // Visit remaining Slot-Machine options in center-outward order so the highest-priority
    // option for any display label wins and zero duplicate characters ever enter the Honeycomb!
    // When tapping inside a multi-segment space-delimited span (e.g. `乐过` from `lego`),
    // skip partial 1-segment raw fallbacks (`le`) from stealing Ring 1 away from whole-span `lego`.
    const slotVisitOrder: number[] = [];
    for (let step = 1; step < slot.options.length; step++) {
      const below = slot.centerIndex + step;
      if (below >= 0 && below < slot.options.length) slotVisitOrder.push(below);
      const above = slot.centerIndex - step;
      if (above >= 0 && above < slot.options.length) slotVisitOrder.push(above);
    }
    for (const origIdx of slotVisitOrder) {
      const opt = slot.options[origIdx];
      const displayLabel = (opt.text || opt.replacementText).trim();
      if (!displayLabel || seenDisplayLabels.has(displayLabel)) continue;
      const isEnLike = opt.kind === 'en' || opt.kind === 'raw';
      const isPartialSingleSegEn =
        isEnLike &&
        isMultiSegSpan &&
        isEligibleWholeSpanAscii &&
        (opt.startSegIndex > wordStartSeg || opt.endSegIndex < wordEndSeg) &&
        displayLabel.toLowerCase() === segRawLower &&
        segRawLower !== wordRawLower;
      if (isPartialSingleSegEn) continue;
      if (
        !isEnLike &&
        isPhraseDisambiguatedSynth &&
        [...displayLabel].length === 1 &&
        /[\u4e00-\u9fff]/.test(displayLabel) &&
        !primarySylCharSet.has(displayLabel) &&
        !(primaryLookupCode && this.decoder!.getAllSchemeCodesForChar(displayLabel).includes(primaryLookupCode))
      ) {
        continue;
      }

      seenDisplayLabels.add(displayLabel);
      options.push(opt);
      if (isEnLike) {
        optGroupIds.push('en');
        optGroupLabels.push('EN');
      } else {
        const zhGrp = resolveZhGroup(displayLabel);
        optGroupIds.push(zhGrp.gid);
        optGroupLabels.push(zhGrp.label);
      }
      optOrigSlotDist.push(Math.abs(origIdx - slot.centerIndex));
      const coversWholeSpan =
        isEnLike && opt.startSegIndex === wordStartSeg && opt.endSegIndex === wordEndSeg;
      optPriorityBoost.push(
        coversWholeSpan &&
          (displayLabel.toLowerCase() === wordRawLower ||
            this.lexicon?.english[displayLabel.toLowerCase()] !== undefined)
          ? 2
          : coversWholeSpan
            ? 1
            : 0
      );
    }
    const origSlotCount = options.length;

    const pushOption = (
      opt: ReselectOption,
      groupId: string,
      groupLabel: string,
      priorityBoost = 0
    ): number => {
      const displayLabel = (opt.text || opt.replacementText).trim();
      if (!displayLabel) return -1;
      if (seenDisplayLabels.has(displayLabel)) {
        const existingIdx = options.findIndex(
          (o) => (o.text || o.replacementText).trim() === displayLabel
        );
        if (existingIdx >= 0 && priorityBoost > optPriorityBoost[existingIdx]) {
          optPriorityBoost[existingIdx] = priorityBoost;
          // Upgrade partial single-segment option to whole-span option if same display label
          if (
            groupId === 'en' &&
            opt.startSegIndex <= options[existingIdx].startSegIndex &&
            opt.endSegIndex >= options[existingIdx].endSegIndex
          ) {
            options[existingIdx] = opt;
          }
        }
        return existingIdx;
      }
      seenDisplayLabels.add(displayLabel);
      options.push(opt);
      optGroupIds.push(groupId);
      optGroupLabels.push(groupLabel);
      optOrigSlotDist.push(Number.MAX_SAFE_INTEGER);
      optPriorityBoost.push(priorityBoost);
      return options.length - 1;
    };

    // Build a pinnedChars map preserving every already-pinned char inside `seg` plus the newly chosen char
    const buildPinnedRecordForTargetSeg = (chosenCh: string): Record<number, string> => {
      const nextPinned: Record<number, string> = {};
      const existingEntries = seg.pinnedChars ? Object.entries(seg.pinnedChars) : [];
      if (existingEntries.length > 0) {
        for (const [k, v] of existingEntries) {
          const ci = Number(k);
          if (Number.isInteger(ci) && ci >= 0 && ci < chars.length && v) {
            nextPinned[ci] = v;
          }
        }
      } else if (seg.userLocked) {
        for (let ci = 0; ci < chars.length; ci++) {
          nextPinned[ci] = chars[ci];
        }
      }
      nextPinned[targetCharIdx] = chosenCh;
      return nextPinned;
    };

    // 1. Expand primary Chinese syllable homophones (up to 64 chars) for rich organic multi-ring growth,
    //    promoting any homophone with strong contextual bigram affinity to the immediate left/right char
    //    (e.g. "自动|一动" -> "移" + "动" = 移动 -> Ring 1!)
    if (isZhCharAlignedSeg && primaryLookupCode && adapter.isValidPair(primaryLookupCode)) {
      const leftNeighbor =
        targetCharIdx > 0
          ? chars[targetCharIdx - 1]
          : surroundingChars?.leftChar ||
            (targetSegIdx > 0 && baseSegments[targetSegIdx - 1].lang === 'zh'
              ? [...baseSegments[targetSegIdx - 1].text].slice(-1)[0]
              : '');
      const rightNeighbor =
        targetCharIdx + 1 < chars.length
          ? chars[targetCharIdx + 1]
          : surroundingChars?.rightChar ||
            (targetSegIdx + 1 < baseSegments.length && baseSegments[targetSegIdx + 1].lang === 'zh'
              ? [...baseSegments[targetSegIdx + 1].text][0]
              : '');
      const extraChars = this.decoder!.getZhCharCandidates(primaryLookupCode).slice(0, 64);
      for (const cand of extraChars) {
        const nextSegText =
          chars.slice(0, targetCharIdx).join('') +
          cand.text +
          chars.slice(targetCharIdx + 1).join('');
        let ctxBoost = 0;
        if (leftNeighbor && /[\u4e00-\u9fff]/.test(leftNeighbor)) {
          if (scoreChineseBigram(leftNeighbor, cand.text) >= 0.9) ctxBoost += 2;
        }
        if (rightNeighbor && /[\u4e00-\u9fff]/.test(rightNeighbor)) {
          if (scoreChineseBigram(cand.text, rightNeighbor) >= 0.9) ctxBoost += 2;
        }
        pushOption(
          {
            text: cand.text,
            replacementText: nextSegText,
            startSegIndex: targetSegIdx,
            endSegIndex: targetSegIdx,
            raw: seg.raw,
            kind: 'char',
            learnRaw: primarySyl,
            learnText: cand.text,
            highlightRangeInReplacement: { start: targetCharIdx, end: targetCharIdx + 1 },
            pinnedCharsInReplacement: buildPinnedRecordForTargetSeg(cand.text),
          },
          primaryZhGroupId,
          primaryZhLabel,
          ctxBoost
        );
      }
    }

    // 2. Spatial nearby-key expansion from preserved per-key TouchKeyDistribution[]
    const spatialSylProb = new Map<string, number>();
    if (primarySyl) {
      spatialSylProb.set(primaryZhGroupId, 1.0);
    }

    const segDists = this.extractTargetTouchDists(
      baseSegments,
      targetSegIdx,
      tokens,
      tokenTouchStreams
    );

    const normalizeTap = (d: TouchKeyDistribution): TouchKeyDistribution => {
      if (d.length === 0) return [];
      const top = d[0].logProb;
      return d.slice(0, 4).map((c) => ({
        key: c.key.toLowerCase(),
        logProb: Math.min(0, c.logProb - top),
      }));
    };

    // 2a. Nearby-key Chinese syllable expansion (e.g. tap between 'f' & 'd' + 'a' -> both 'fa' and 'da'!)
    // Never inject Chinese syllable neighbors into an explicit-uppercase English segment.
    const segHasUpper = /[A-Z]/.test(seg.raw);
    const sylDists = segHasUpper || isQuanpin
      ? null
      : segDists && isShuangpinZhSeg && targetCharIdx * 2 + 2 <= segDists.length
        ? [normalizeTap(segDists[targetCharIdx * 2]), normalizeTap(segDists[targetCharIdx * 2 + 1])]
        : segDists && segDists.length === 2
          ? [normalizeTap(segDists[0]), normalizeTap(segDists[1])]
          : null;

    if (sylDists && sylDists[0].length > 0 && sylDists[1].length > 0) {
      const [d0, d1] = sylDists;
      let primaryLp = 0;
      let foundPrimary = false;
      const altPairs: Array<{ syl: string; lp: number; score: number }> = [];

      for (const c0 of d0) {
        if (!adapter.isValidCodeChar(c0.key)) continue;
        for (const c1 of d1) {
          if (!adapter.isValidCodeChar(c1.key)) continue;
          const lp = c0.logProb + c1.logProb;
          if (lp < -3.0) continue;
          const syl = c0.key + c1.key;
          if (!adapter.isValidPair(syl)) continue;
          if (syl === primarySyl) {
            primaryLp = Math.max(foundPrimary ? primaryLp : -99, lp);
            foundPrimary = true;
            continue;
          }
          const canon = adapter.toCanonicalPair(syl) ?? syl;
          const topFreq = this.lexicon?.chars[canon]?.[0]?.[1] ?? 1.0;
          altPairs.push({ syl, lp, score: lp + topFreq * 0.08 });
        }
      }

      const pPrimary = Math.exp(foundPrimary ? primaryLp : 0);
      if (primarySyl) {
        spatialSylProb.set(primaryZhGroupId, pPrimary);
      }

      altPairs.sort((a, b) => b.score - a.score);
      const seenAltSyls = new Set<string>();
      let addedAltGroups = 0;

      for (const pair of altPairs) {
        if (addedAltGroups >= 2) break;
        if (seenAltSyls.has(pair.syl)) continue;
        const pAlt = Math.exp(pair.lp);
        // Include nearby key syllable whenever its relative spatial probability is >= 14%
        if (pAlt / (pPrimary + pAlt) < 0.14) continue;
        seenAltSyls.add(pair.syl);

        const altCands = this.decoder!.getZhCharCandidates(pair.syl).slice(0, 14);
        if (altCands.length === 0) continue;

        const altGid = `zh:${pair.syl}`;
        spatialSylProb.set(altGid, pAlt);
        addedAltGroups++;

        for (const cand of altCands) {
          const nextSegText = isShuangpinZhSeg
            ? chars.slice(0, targetCharIdx).join('') +
              cand.text +
              chars.slice(targetCharIdx + 1).join('')
            : cand.text;
          const nextRaw = isShuangpinZhSeg
            ? seg.raw.slice(0, targetCharIdx * 2) +
              pair.syl +
              seg.raw.slice(targetCharIdx * 2 + 2)
            : pair.syl;
          pushOption(
            {
              text: cand.text,
              replacementText: nextSegText,
              startSegIndex: targetSegIdx,
              endSegIndex: targetSegIdx,
              raw: nextRaw,
              kind: 'char',
              learnRaw: pair.syl,
              learnText: cand.text,
              highlightRangeInReplacement: { start: targetCharIdx, end: targetCharIdx + 1 },
              pinnedCharsInReplacement: buildPinnedRecordForTargetSeg(cand.text),
            },
            altGid,
            pair.syl
          );
        }
      }
    }

    // 2b. Nearby-key English spatial neighbor words (when target has ambiguous taps on an English word)
    if (
      segDists &&
      this.lexicon &&
      segDists.length >= 2 &&
      segDists.length <= 16 &&
      segDists.length === seg.raw.length
    ) {
      const normWordDists = segDists.map(normalizeTap);
      const nearestLower = normWordDists.map((d) => d[0]?.key ?? '').join('');
      const hasAmbig = normWordDists.some((d) => d.length > 1 && d[1].logProb >= -3.0);
      if (hasAmbig && /^[a-z]+$/.test(nearestLower)) {
        const enNeighbors: Array<{ word: string; score: number }> = [];
        for (let pos = 0; pos < normWordDists.length; pos++) {
          for (const alt of normWordDists[pos].slice(1)) {
            if (alt.logProb < -3.0 || !/^[a-z]$/.test(alt.key)) continue;
            const probe =
              nearestLower.slice(0, pos) + alt.key + nearestLower.slice(pos + 1);
            const entry = this.lexicon.english[probe];
            if (entry) {
              const display = preserveUserCasing(seg.raw, entry[0]);
              enNeighbors.push({ word: display, score: alt.logProb * 2.0 + entry[1] });
            }
          }
        }
        enNeighbors.sort((a, b) => b.score - a.score);
        for (const nb of enNeighbors.slice(0, 6)) {
          pushOption(
            {
              text: nb.word,
              replacementText: nb.word,
              startSegIndex: targetSegIdx,
              endSegIndex: targetSegIdx,
              raw: nb.word.toLowerCase(),
              kind: 'en',
              learnRaw: nb.word.toLowerCase(),
              learnText: nb.word,
            },
            'en',
            'EN',
            1
          );
        }
      }
    }

    // 2c. Whole-Span English Conversion & Pure Nearest-Key (Semantic-Free) Literal Fallback:
    // ALWAYS promote the exact pure nearest-key raw string (`literalSpanRaw`) — bypassing ALL
    // semantic/spatial/dictionary rewrites — to Ring 1 Priority #1 so users can carefully tap
    // out ANY OOV word (even completely unknown to the lexicon) and select it in 1 tap!
    const wholeSpanEnIndices: number[] = [];
    const recordWholeSpanEn = (idx: number) => {
      if (idx >= 0 && idx !== centerIndex && !wholeSpanEnIndices.includes(idx)) {
        wholeSpanEnIndices.push(idx);
      }
    };

    const promoteSpanAsciiForm = (
      spanRaw: string,
      spanLower: string,
      isLiteralNearest: boolean
    ) => {
      const exactLex = this.lexicon?.english[spanLower];
      const hasUserUppercase = /[A-Z]/.test(spanRaw);
      const primaryEnText = hasUserUppercase
        ? spanRaw
        : exactLex
          ? exactLex[0]
          : spanLower;
      const primaryKind: 'en' | 'raw' =
        exactLex || hasUserUppercase || hasExplicitSpaceBoundary ? 'en' : 'raw';
      const primaryBoost = isLiteralNearest ? 4 : 3;

      // #1: Primary whole-span form (exact user casing, canonical lexicon casing, or exact literal nearest-key)
      recordWholeSpanEn(
        pushOption(
          {
            text: primaryEnText,
            replacementText: primaryEnText,
            startSegIndex: wordStartSeg,
            endSegIndex: wordEndSeg,
            raw: spanRaw,
            kind: primaryKind,
            learnRaw: spanLower,
            learnText: primaryEnText,
          },
          'en',
          'EN',
          primaryBoost
        )
      );

      // #2: Distinct lowercase / TitleCase companion (e.g. "lego" alongside "Lego")
      const altCases: string[] = [];
      if (spanRaw !== primaryEnText) altCases.push(spanRaw);
      if (spanLower !== primaryEnText && !altCases.includes(spanLower)) altCases.push(spanLower);
      if (/^[a-z]/.test(spanLower)) {
        const title = spanLower[0].toUpperCase() + spanLower.slice(1);
        if (title !== primaryEnText && !altCases.includes(title)) {
          altCases.push(title);
        }
      }
      for (const altCase of altCases) {
        recordWholeSpanEn(
          pushOption(
            {
              text: altCase,
              replacementText: altCase,
              startSegIndex: wordStartSeg,
              endSegIndex: wordEndSeg,
              raw: spanRaw,
              kind: altCase === spanRaw && !exactLex ? 'raw' : 'en',
              learnRaw: spanLower,
              learnText: altCase,
            },
            'en',
            'EN',
            isLiteralNearest ? 3 : 2
          )
        );
      }
    };

    // Always promote pure nearest-key literal first whenever it is ASCII & differs from rendered text
    const shouldPromoteLiteral = isEligibleLiteralAscii;
    if (shouldPromoteLiteral) {
      promoteSpanAsciiForm(literalSpanRaw, literalLower, true);
    }

    const shouldPromoteWholeSpan =
      isEligibleWholeSpanAscii &&
      wordRawLower !== literalLower &&
      (hasExplicitSpaceBoundary || wordSpanRaw.length <= 16 || this.lexicon?.english[wordRawLower] !== undefined);

    if (shouldPromoteWholeSpan) {
      promoteSpanAsciiForm(wordSpanRaw, wordRawLower, false);
    }

    // #3: Spell-checked English suggestions across the whole space-delimited span (literal nearest-key first!)
    const enMaxCands = hasSpaceContext ? 10 : 5;
    const probeRaws: Array<{ rawStr: string; startIdx: number; endIdx: number; boost: number }> = [];
    if (/^[a-z]{2,20}$/.test(literalLower)) {
      probeRaws.push({
        rawStr: literalLower,
        startIdx: wordStartSeg,
        endIdx: wordEndSeg,
        boost: 2,
      });
    }
    if (wordRawLower !== literalLower && /^[a-z]{2,20}$/.test(wordRawLower)) {
      probeRaws.push({
        rawStr: wordRawLower,
        startIdx: wordStartSeg,
        endIdx: wordEndSeg,
        boost: 1,
      });
    }
    if (
      !isMultiSegSpan &&
      segRawLower !== wordRawLower &&
      segRawLower !== literalLower &&
      /^[a-z]{2,16}$/.test(segRawLower)
    ) {
      probeRaws.push({
        rawStr: segRawLower,
        startIdx: targetSegIdx,
        endIdx: targetSegIdx,
        boost: 0,
      });
    }

    let addedEnExtra = 0;
    for (const probe of probeRaws) {
      if (addedEnExtra >= enMaxCands) break;
      const suggested = this.decoder!.suggestEnglishWords(probe.rawStr, enMaxCands);
      for (const word of suggested) {
        if (addedEnExtra >= enMaxCands) break;
        const wLower = word.toLowerCase();
        // Skip ultra-obscure 2-letter matches unless it's an exact match or Space-context
        if (!hasSpaceContext && word.length <= 2 && wLower !== probe.rawStr) continue;
        const idx = pushOption(
          {
            text: word,
            replacementText: word,
            startSegIndex: probe.startIdx,
            endSegIndex: probe.endIdx,
            raw: wLower,
            kind: 'en',
            learnRaw: wLower,
            learnText: word,
          },
          'en',
          'EN',
          probe.boost
        );
        if (probe.startIdx === wordStartSeg && probe.endIdx === wordEndSeg) {
          recordWholeSpanEn(idx);
        }
        addedEnExtra++;
        // Also offer lowercase/TitleCase variant when Space context is strong and slot allows
        if (hasSpaceContext && word.length >= 2 && addedEnExtra < enMaxCands) {
          const altCase =
            word[0] >= 'A' && word[0] <= 'Z'
              ? wLower
              : word[0].toUpperCase() + word.slice(1);
          if (altCase !== word) {
            pushOption(
              {
                text: altCase,
                replacementText: altCase,
                startSegIndex: probe.startIdx,
                endSegIndex: probe.endIdx,
                raw: wLower,
                kind: 'en',
                learnRaw: wLower,
                learnText: altCase,
              },
              'en',
              'EN',
              Math.max(0, probe.boost - 1)
            );
            addedEnExtra++;
          }
        }
      }
    }

    // Expose 1-tap whole-span EN / literal pill metadata whenever:
    // - the target belongs to a Chinese span with ASCII keystrokes, OR
    // - the pure nearest-key literal differs from a spell-corrected / spatially rewritten English word!
    let wholeSpanEnIndex: number | undefined;
    let wholeSpanEnText: string | undefined;
    let wholeSpanAltEnIndex: number | undefined;
    let wholeSpanAltEnText: string | undefined;
    const spanContainsCjk = /[\u4e00-\u9fff]/.test(wordSpanText);
    const eligibleForWholeSpanPill =
      (spanContainsCjk &&
        (shouldPromoteLiteral || shouldPromoteWholeSpan) &&
        (hasExplicitSpaceBoundary || isMultiSegSpan || spanCharCount >= 2)) ||
      (shouldPromoteLiteral && literalLower !== wordSpanText.toLowerCase());
    if (eligibleForWholeSpanPill && wholeSpanEnIndices.length > 0) {
      wholeSpanEnIndex = wholeSpanEnIndices[0];
      wholeSpanEnText =
        options[wholeSpanEnIndex]?.text || options[wholeSpanEnIndex]?.replacementText;
      if (wholeSpanEnIndices.length > 1) {
        const secondIdx = wholeSpanEnIndices[1];
        const secondText = options[secondIdx]?.text || options[secondIdx]?.replacementText;
        if (secondText && secondText !== wholeSpanEnText) {
          wholeSpanAltEnIndex = secondIdx;
          wholeSpanAltEnText = secondText;
        }
      }
    }

    // 3. Compute confidence-proportional sector weights (`groupWeight`) & within-group priorities
    const groupIndices = new Map<string, number[]>();
    for (let i = 0; i < options.length; i++) {
      if (i === centerIndex) continue;
      const gid = optGroupIds[i];
      let arr = groupIndices.get(gid);
      if (!arr) {
        arr = [];
        groupIndices.set(gid, arr);
      }
      arr.push(i);
    }

    const zhGroupIds = Array.from(groupIndices.keys()).filter((g) => g.startsWith('zh'));
    const hasEnGroup = groupIndices.has('en');
    const enNonCenterOpts = (groupIndices.get('en') ?? []).map((i) => options[i]);
    const hasRealEnWord = enNonCenterOpts.some((o) => o.kind === 'en');
    const hasSubstantialEnWord = enNonCenterOpts.some(
      (o) =>
        o.kind === 'en' &&
        (o.text.length >= 3 ||
          (this.lexicon?.english[o.text.toLowerCase()]?.[1] ?? 0) >= 4.0)
    );

    let zhTotalWeight = 0;
    let enTotalWeight = 0;
    if (zhGroupIds.length > 0 && hasEnGroup) {
      if (seg.lang === 'zh') {
        if (!hasRealEnWord || (zhGroupIds.length >= 2 && !hasSubstantialEnWord)) {
          // Raw ASCII fallback or low-freq 2-letter EN alongside spatial ZH syllables (e.g. fa vs da)
          enTotalWeight = hasSpaceContext ? 0.34 : 0.18;
          zhTotalWeight = 1 - enTotalWeight;
        } else if (zhGroupIds.length >= 2) {
          // 2+ spatial Chinese groups + substantial English competitor -> balanced split (more EN with Space!)
          enTotalWeight = hasSpaceContext ? 0.42 : 0.3;
          zhTotalWeight = 1 - enTotalWeight;
        } else if (hasSpaceContext) {
          // Space context strongly boosts English share in Honeycomb (~48%-55% EN!)
          enTotalWeight = seg.uncertain ? 0.54 : 0.46;
          zhTotalWeight = 1 - enTotalWeight;
        } else {
          // Real English competitor without Space -> ~2/3 ZH + ~1/3 EN when confident, ~55/45 when uncertain
          zhTotalWeight = seg.uncertain ? 0.55 : 0.66;
          enTotalWeight = 1 - zhTotalWeight;
        }
      } else {
        enTotalWeight = seg.uncertain ? 0.58 : 0.72;
        zhTotalWeight = 1 - enTotalWeight;
      }
    } else if (zhGroupIds.length > 0) {
      zhTotalWeight = 1.0;
    } else if (hasEnGroup) {
      enTotalWeight = 1.0;
    }

    const groupWeightMap = new Map<string, number>();
    if (hasEnGroup) {
      groupWeightMap.set('en', enTotalWeight);
    }
    if (zhGroupIds.length === 1) {
      groupWeightMap.set(zhGroupIds[0], zhTotalWeight);
    } else if (zhGroupIds.length > 1) {
      let sumP = 0;
      for (const gid of zhGroupIds) {
        sumP += spatialSylProb.get(gid) ?? 0.35;
      }
      for (const gid of zhGroupIds) {
        const p = spatialSylProb.get(gid) ?? 0.35;
        groupWeightMap.set(gid, zhTotalWeight * (sumP > 0 ? p / sumP : 1 / zhGroupIds.length));
      }
    }

    const optionMeta: ReselectOptionMeta[] = new Array(options.length);
    // Center item meta
    if (centerIndex >= 0 && centerIndex < options.length) {
      const cGid = optGroupIds[centerIndex];
      optionMeta[centerIndex] = {
        groupId: cGid,
        groupLabel: optGroupLabels[centerIndex],
        groupWeight: groupWeightMap.get(cGid) ?? 1.0,
        priority: 1.0,
      };
    }

    // Assign descending within-group priority so each sector's top candidates sit closest to center!
    for (const [gid, indices] of groupIndices.entries()) {
      const gw = groupWeightMap.get(gid) ?? 0.5;
      // For EN sector, whole-span priorityBoost ALWAYS comes first (Ring 1!) ahead of partial 1-seg options.
      const sorted = [...indices].sort((a, b) => {
        if (gid === 'en') {
          const boostDiff = optPriorityBoost[b] - optPriorityBoost[a];
          if (boostDiff !== 0) return boostDiff;
        }
        const aOrig = a < origSlotCount;
        const bOrig = b < origSlotCount;
        if (aOrig && bOrig) {
          const dDiff = optOrigSlotDist[a] - optOrigSlotDist[b];
          if (dDiff !== 0) return dDiff;
          return a - b;
        }
        if (aOrig !== bOrig) return aOrig ? -1 : 1;
        return a - b;
      });
      const denom = Math.max(1, sorted.length);
      for (let rank = 0; rank < sorted.length; rank++) {
        const idx = sorted[rank];
        optionMeta[idx] = {
          groupId: gid,
          groupLabel: optGroupLabels[idx],
          groupWeight: gw,
          priority: Math.max(0.1, 1.0 - (rank / denom) * 0.85),
        };
      }
    }

    return {
      options,
      optionMeta,
      centerIndex,
      wholeSpanEnIndex,
      wholeSpanEnText,
      wholeSpanAltEnIndex,
      wholeSpanAltEnText,
    };
  }

  openReselect(
    caretOffsetInClause?: number,
    force = true,
    allowEndFallback = caretOffsetInClause === undefined
  ): AndroidEngineSnapshot {
    if (!this.decoder || !this.clause) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }
    if (this.clause.ghostKey) {
      this.flushGhostKey();
    }
    this.materializeResolvedTokens(this.clause);
    const c = this.clause;
    if (c.segments.length === 0) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const caret =
      caretOffsetInClause !== undefined
        ? Math.max(0, Math.min(caretOffsetInClause, c.renderedText.length))
        : c.renderedText.length;

    // When user taps the very end of the clause (cursor at end, nothing to the right),
    // do NOT pop up Honeycomb unless explicitly requested via Shift (`allowEndFallback = true`).
    if (!allowEndFallback && caret >= c.renderedText.length) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    let targetSegIdx = -1;
    let charOffsetInSeg = 0;
    let preferRight = false;

    // Look-Right-First: cursor sits to the LEFT of the selected character!
    if (caret < c.renderedText.length) {
      for (let i = 0; i < c.spans.length; i++) {
        const sp = c.spans[i];
        if (caret >= sp.start && caret < sp.end) {
          targetSegIdx = i;
          charOffsetInSeg = Math.max(0, caret - sp.start);
          preferRight = true;
          break;
        }
      }
    }
    if (targetSegIdx < 0 && !allowEndFallback) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }
    // Fallback Look-Left ONLY when explicitly allowed (e.g. manual Shift tap)
    if (targetSegIdx < 0) {
      for (let i = 0; i < c.spans.length; i++) {
        const sp = c.spans[i];
        if (caret > sp.start && caret <= sp.end) {
          targetSegIdx = i;
          charOffsetInSeg = Math.max(0, caret - sp.start);
          preferRight = false;
          break;
        }
      }
    }
    if (targetSegIdx < 0) {
      targetSegIdx = c.segments.length - 1;
      charOffsetInSeg = c.segments[targetSegIdx]?.text.length ?? 0;
      preferRight = false;
    }

    const seg = c.segments[targetSegIdx];
    if (!seg || (!force && (!seg.uncertain || seg.userLocked))) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const slot = this.decoder.getSlotMachineCandidatesForClause(
      c.segments,
      targetSegIdx,
      charOffsetInSeg,
      this.computeSpaceDelimitedTokenSpan(c.segments, targetSegIdx),
      { preferRight }
    );

    const grouped = this.buildGroupedHoneycombOptions(
      c.segments,
      targetSegIdx,
      charOffsetInSeg,
      preferRight,
      slot,
      c.tokens,
      c.tokenTouchStreams
    );

    if (grouped.options.length <= 1) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const centerOpt = grouped.options[grouped.centerIndex];
    const centerText = centerOpt?.text || seg.text;

    this.reselect = {
      centerText,
      options: grouped.options,
      optionMeta: grouped.optionMeta,
      selectedIndex: grouped.centerIndex,
      centerIndex: grouped.centerIndex,
      wholeSpanEnIndex: grouped.wholeSpanEnIndex,
      wholeSpanEnText: grouped.wholeSpanEnText,
      wholeSpanAltEnIndex: grouped.wholeSpanAltEnIndex,
      wholeSpanAltEnText: grouped.wholeSpanAltEnText,
      baseSegments: cloneSegments(c.segments),
      baseSpans: c.spans.map((sp) => ({ ...sp })),
      baseRenderedText: c.renderedText,
      dirty: false,
    };
    return this.buildSnapshot(true);
  }

  /**
   * Open Honeycomb candidate picker for already-committed text immediately to the RIGHT of the tapped caret
   * (`textBefore` left of caret, `textAfter` right of caret).
   * Strictly Look-Right-First: cursor sits to the LEFT of the selected character, and tapping the very end
   * of text (`textAfter` empty or non-editable) NEVER pops up Honeycomb!
   */
  openReselectForCommittedText(
    textBefore: string,
    textAfter: string
  ): AndroidEngineSnapshot {
    if (!this.decoder) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const safeBefore = textBefore ?? '';
    const safeAfter = textAfter ?? '';
    const rightCh = safeAfter.length > 0 ? safeAfter[0] : '';
    const isWordChar = (ch: string): boolean =>
      ch.length === 1 && /[\u4e00-\u9fffA-Za-z]/.test(ch);
    const hasRightWord = isWordChar(rightCh);

    // Do NOT pop up Honeycomb when cursor lands at the very end of text (or before space/punctuation)!
    if (!hasRightWord) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const preferRight = true;
    const combined = safeBefore + safeAfter;
    const combinedNorm = combined.replace(/\u00A0/g, ' ');
    const caret = safeBefore.length;

    let baseSegments: DecodedSegment[] | null = null;
    let baseSpans: RenderedSpan[] | null = null;
    let baseStartOffset = 0;
    let baseRenderedText = '';
    let relCaret = 0;
    let targetSegIdx = -1;
    let charOffsetInSeg = 0;
    let historyRef: CommittedClauseRecord | undefined;

    const resolveTargetInSpans = (
      spans: RenderedSpan[],
      segments: DecodedSegment[],
      caretPos: number,
      preferLeft: boolean
    ): { segIdx: number; charOffset: number } | null => {
      if (preferLeft) {
        for (let i = 0; i < spans.length; i++) {
          const sp = spans[i];
          if (caretPos > sp.start && caretPos <= sp.end) {
            if (segments[i]?.lang !== 'punct') {
              return { segIdx: i, charOffset: Math.max(0, caretPos - sp.start) };
            }
          }
        }
      }
      for (let i = 0; i < spans.length; i++) {
        const sp = spans[i];
        if (caretPos >= sp.start && caretPos < sp.end) {
          if (segments[i]?.lang !== 'punct') {
            return { segIdx: i, charOffset: Math.max(0, caretPos - sp.start) };
          }
        }
      }
      if (!preferLeft) {
        for (let i = 0; i < spans.length; i++) {
          const sp = spans[i];
          if (caretPos > sp.start && caretPos <= sp.end) {
            if (segments[i]?.lang !== 'punct') {
              return { segIdx: i, charOffset: Math.max(0, caretPos - sp.start) };
            }
          }
        }
      }
      return null;
    };

    // Pass 1: Match recently committed VoidInput clauses (prefer records whose target segment
    // carries exact user-typed keystrokes over DOM-synthesized guesses, then userLocked pins,
    // then exact left-context prefix, then longest match, tie-breaking newest).
    let bestHistMatch: {
      rec: CommittedClauseRecord;
      startPos: number;
      resolved: { segIdx: number; charOffset: number };
      targetIsTyped: boolean;
      hasLocks: boolean;
      exactPrefix: boolean;
    } | null = null;

    const isBetterHistMatch = (
      cand: {
        targetIsTyped: boolean;
        hasLocks: boolean;
        exactPrefix: boolean;
        len: number;
      },
      cur: {
        targetIsTyped: boolean;
        hasLocks: boolean;
        exactPrefix: boolean;
        len: number;
      }
    ): boolean => {
      if (cand.exactPrefix !== cur.exactPrefix) return cand.exactPrefix;
      if (cand.targetIsTyped !== cur.targetIsTyped) return cand.targetIsTyped;
      if (cand.hasLocks !== cur.hasLocks) return cand.hasLocks;
      return cand.len > cur.len;
    };

    for (let h = this.committedHistory.length - 1; h >= 0; h--) {
      const rec = this.committedHistory[h];
      const needle = rec.renderedText;
      if (!needle) continue;
      const needleNorm = needle.replace(/\u00A0/g, ' ');
      const recLeftNorm = rec.leftContext.replace(/\u00A0/g, ' ');
      const recHasLocks = rec.segments.some((s) => this.isSegUserPinned(s));

      let searchFrom = 0;
      while (searchFrom <= combinedNorm.length - needleNorm.length) {
        const pos = combinedNorm.indexOf(needleNorm, searchFrom);
        if (pos < 0) break;
        const inRange = preferRight
          ? pos <= caret && caret < pos + needleNorm.length
          : pos < caret && caret <= pos + needleNorm.length;
        if (inRange) {
          const domPrefix = combinedNorm.slice(Math.max(0, pos - 40), pos);
          const recLeftTail = recLeftNorm.slice(
            -Math.min(recLeftNorm.length, domPrefix.length)
          );
          const domLeftTail = domPrefix.slice(-recLeftTail.length);
          const prefixMatches = recLeftTail.length < 2 || domLeftTail === recLeftTail;
          const allowRelaxedPrefix =
            !prefixMatches &&
            needleNorm.length >= 3 &&
            combinedNorm.indexOf(needleNorm) === pos &&
            combinedNorm.lastIndexOf(needleNorm) === pos;
          if (!prefixMatches && !allowRelaxedPrefix) {
            searchFrom = pos + 1;
            continue;
          }
          const resolved = resolveTargetInSpans(
            rec.spans,
            rec.segments,
            caret - pos,
            !preferRight
          );
          if (resolved) {
            const targetIsTyped = !rec.segments[resolved.segIdx]?.synthesizedFromDom;
            if (
              !bestHistMatch ||
              isBetterHistMatch(
                {
                  targetIsTyped,
                  hasLocks: recHasLocks,
                  exactPrefix: prefixMatches,
                  len: needleNorm.length,
                },
                {
                  targetIsTyped: bestHistMatch.targetIsTyped,
                  hasLocks: bestHistMatch.hasLocks,
                  exactPrefix: bestHistMatch.exactPrefix,
                  len: bestHistMatch.rec.renderedText.length,
                }
              )
            ) {
              bestHistMatch = {
                rec,
                startPos: pos,
                resolved,
                targetIsTyped,
                hasLocks: recHasLocks,
                exactPrefix: prefixMatches,
              };
            }
            if (prefixMatches) break;
          }
        }
        searchFrom = pos + 1;
      }
    }

    if (bestHistMatch) {
      baseSegments = cloneSegments(bestHistMatch.rec.segments);
      baseSpans = bestHistMatch.rec.spans.map((sp) => ({ ...sp }));
      baseRenderedText = bestHistMatch.rec.renderedText;
      baseStartOffset = bestHistMatch.startPos;
      relCaret = caret - bestHistMatch.startPos;
      targetSegIdx = bestHistMatch.resolved.segIdx;
      charOffsetInSeg = bestHistMatch.resolved.charOffset;
      historyRef = bestHistMatch.rec;
    } else {
      // Pass 2: Stateless reverse lookup on arbitrary/older/pasted host text
      const synth = this.decoder.synthesizeClauseFromDom(combined, caret, {
        preferRight,
      });
      if (synth && synth.segments.length > 0) {
        const resolved = resolveTargetInSpans(
          synth.spans,
          synth.segments,
          synth.relCaret,
          !preferRight
        );
        if (resolved) {
          const survivingPins = this.collectSurvivingCommittedPins(combined);
          const survivingTypedReadings = this.collectSurvivingTypedReadings(
            combined,
            synth.anchorOffset,
            synth.anchorOffset + synth.renderedText.length
          );
          const migrated = applySurvivingPinsToSynthesizedSegments(
            synth.segments,
            synth.spans,
            synth.anchorOffset,
            survivingPins,
            this.decoder,
            this.lexicon,
            (baseId, ci) => `${baseId}_sp${ci}_${++this.requestCounter}`,
            survivingTypedReadings
          );
          // Re-align spans if partial pins split any synthesized multi-char word segment
          const migratedRendered = renderSegmentsWithSpans(
            migrated,
            this.settings.autoSpaceCjkLatin
          );
          const resolvedAfterSplit =
            migratedRendered.text === synth.renderedText
              ? resolveTargetInSpans(
                  migratedRendered.spans,
                  migrated,
                  synth.relCaret,
                  !preferRight
                )
              : null;
          if (resolvedAfterSplit) {
            baseSegments = migrated.map((s, idx) => ({ ...s, id: `seg-${idx}` }));
            baseSpans = migratedRendered.spans;
            baseRenderedText = migratedRendered.text;
            baseStartOffset = synth.anchorOffset;
            relCaret = synth.relCaret;
            targetSegIdx = resolvedAfterSplit.segIdx;
            charOffsetInSeg = resolvedAfterSplit.charOffset;
          } else {
            baseSegments = cloneSegments(synth.segments);
            baseSpans = synth.spans.map((sp) => ({ ...sp }));
            baseRenderedText = synth.renderedText;
            baseStartOffset = synth.anchorOffset;
            relCaret = synth.relCaret;
            targetSegIdx = resolved.segIdx;
            charOffsetInSeg = resolved.charOffset;
          }
        }
      }
    }

    if (!baseSegments || !baseSpans || targetSegIdx < 0) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const seg = baseSegments[targetSegIdx];
    if (!seg || seg.lang === 'punct') {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const slot = this.decoder.getSlotMachineCandidatesForClause(
      baseSegments,
      targetSegIdx,
      charOffsetInSeg,
      this.computeSpaceDelimitedTokenSpan(baseSegments, targetSegIdx),
      { preferRight }
    );

    const grouped = this.buildGroupedHoneycombOptions(
      baseSegments,
      targetSegIdx,
      charOffsetInSeg,
      preferRight,
      slot,
      historyRef?.tokens,
      historyRef?.tokenTouchStreams,
      {
        leftChar: safeBefore.length > 0 ? safeBefore[safeBefore.length - 1] : '',
        rightChar: safeAfter.length > 1 ? safeAfter[1] : '',
      }
    );

    if (grouped.options.length <= 1) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    let minStartSeg = baseSegments.length;
    let maxEndSeg = -1;
    for (const opt of grouped.options) {
      if (opt.startSegIndex < minStartSeg) minStartSeg = opt.startSegIndex;
      if (opt.endSegIndex > maxEndSeg) maxEndSeg = opt.endSegIndex;
    }
    if (minStartSeg > maxEndSeg || minStartSeg < 0 || maxEndSeg >= baseSegments.length) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    // Include adjacent CJK-Latin auto-space boundaries inside the replacement window
    // so switching between Chinese and English cleanly adds/removes boundary spaces!
    const windowStart = minStartSeg > 0 ? baseSpans[minStartSeg - 1].end : 0;
    const windowEnd =
      maxEndSeg + 1 < baseSegments.length
        ? baseSpans[maxEndSeg + 1].start
        : baseRenderedText.length;

    const prefixBeforeWindow = baseRenderedText.slice(0, windowStart);
    const suffixAfterWindow = baseRenderedText.slice(windowEnd);
    const origWindowText = baseRenderedText.slice(windowStart, windowEnd);
    const clampedRelCaret = Math.max(windowStart, Math.min(relCaret, windowEnd));

    const centerOpt = grouped.options[grouped.centerIndex];
    const centerText = centerOpt?.text || seg.text;

    const leftContextForClause = snapPrefixForKvCache(
      combined.slice(0, baseStartOffset),
      240,
      120
    );
    const cleanTrailingForClause = this.sanitizeTrailingContext(
      combined.slice(baseStartOffset + baseRenderedText.length)
    );

    const origBefore = clampedRelCaret - windowStart;
    this.reselect = {
      centerText,
      options: grouped.options,
      optionMeta: grouped.optionMeta,
      selectedIndex: grouped.centerIndex,
      centerIndex: grouped.centerIndex,
      wholeSpanEnIndex: grouped.wholeSpanEnIndex,
      wholeSpanEnText: grouped.wholeSpanEnText,
      wholeSpanAltEnIndex: grouped.wholeSpanAltEnIndex,
      wholeSpanAltEnText: grouped.wholeSpanAltEnText,
      baseSegments,
      baseSpans,
      baseRenderedText,
      dirty: false,
      committedTarget: {
        prefixBeforeWindow,
        suffixAfterWindow,
        origWindowText,
        origBefore,
        curWindowText: origWindowText,
        curBefore: origBefore,
        curAfter: windowEnd - clampedRelCaret,
        leftContextForClause,
        ...(cleanTrailingForClause
          ? { trailingContextForClause: cleanTrailingForClause }
          : {}),
        historyRef,
      },
    };
    return this.buildSnapshot(true);
  }

  /**
   * Non-modal candidate lookup for the coordinate-less fallback candidate strip
   * (e.g. WebViews / Antigravity when CursorAnchorInfo reports no coordinates).
   * Never enters modal `reselectActive` Honeycomb mode and supports both active
   * composing clauses and committed text (Look-Right-First + end-of-word left fallback).
   */
  peekFallbackCandidates(
    textBefore = '',
    textAfter = '',
    caretOffsetInComposing?: number
  ): AndroidFallbackCandidates {
    const empty: AndroidFallbackCandidates = { active: false, centerText: '', options: [] };
    if (!this.decoder) {
      this.fallbackStrip = null;
      return empty;
    }

    const prevReselect = this.reselect;
    let captured: ReselectState | null = null;
    try {
      this.reselect = null;
      if (this.clause && this.clause.segments.length > 0) {
        this.openReselect(caretOffsetInComposing, true, true);
        captured = this.reselect as ReselectState | null;
      } else {
        const safeBefore = textBefore ?? '';
        const safeAfter = textAfter ?? '';
        const isWordChar = (ch: string): boolean =>
          ch.length === 1 && /[\u4e00-\u9fffA-Za-z]/.test(ch);
        if (isWordChar(safeAfter[0] ?? '')) {
          this.openReselectForCommittedText(safeBefore, safeAfter);
          captured = this.reselect as ReselectState | null;
        } else if (safeBefore.length > 0 && isWordChar(safeBefore[safeBefore.length - 1])) {
          this.openReselectForCommittedText(
            safeBefore.slice(0, -1),
            safeBefore.slice(-1) + safeAfter
          );
          captured = this.reselect as ReselectState | null;
          // Shift caret offsets +1 back to the live unshifted cursor position so
          // selectFallbackCandidate emits exact deleteBefore/deleteAfter without moving host selection!
          if (captured?.committedTarget) {
            captured.committedTarget.origBefore = Math.min(
              captured.committedTarget.origWindowText.length,
              captured.committedTarget.origBefore + 1
            );
            captured.committedTarget.curBefore = Math.min(
              captured.committedTarget.curWindowText.length,
              captured.committedTarget.curBefore + 1
            );
            captured.committedTarget.curAfter = Math.max(
              0,
              captured.committedTarget.curWindowText.length - captured.committedTarget.curBefore
            );
            captured.committedTarget.keepCaretAfterReplacement = true;
          }
        }
      }
    } finally {
      this.reselect = prevReselect;
    }

    this.fallbackStrip = captured;
    const options = this.serializeReselectOptions(captured);
    if (!captured || options.length <= 1) {
      this.fallbackStrip = null;
      return empty;
    }
    return {
      active: true,
      centerText: captured.centerText,
      options,
      ...(captured.wholeSpanEnIndex !== undefined ? { wholeSpanEnIndex: captured.wholeSpanEnIndex } : {}),
      ...(captured.wholeSpanEnText ? { wholeSpanEnText: captured.wholeSpanEnText } : {}),
      ...(captured.wholeSpanAltEnIndex !== undefined ? { wholeSpanAltEnIndex: captured.wholeSpanAltEnIndex } : {}),
      ...(captured.wholeSpanAltEnText ? { wholeSpanAltEnText: captured.wholeSpanAltEnText } : {}),
    };
  }

  /**
   * Commit a selection from the non-modal fallback candidate strip using the exact same
   * userLocked pinning, UserLexicon learning, and OpenJev propagation pipeline as Honeycomb.
   */
  selectFallbackCandidate(optionIndex: number): AndroidEngineSnapshot {
    const target = this.fallbackStrip;
    if (!target) {
      return this.buildSnapshot(false);
    }
    this.fallbackStrip = null;
    this.reselect = target;
    return this.selectCandidate(optionIndex, 'fallback_strip');
  }

  /** Clear cached non-modal fallback candidate strip state without touching active composing. */
  clearFallbackCandidates(): void {
    this.fallbackStrip = null;
  }

  private buildReplacementResult(
    baseSegments: DecodedSegment[],
    opt: ReselectOption,
    isInitial: boolean
  ): {
    nextSegments: DecodedSegment[];
    replacementSeg: DecodedSegment;
    rendered: ReturnType<typeof renderSegmentsWithSpans>;
  } | null {
    const splitRes = splitReplacementAroundPins({
      option: opt,
      baseSegments,
      decoder: this.decoder,
      lexicon: this.lexicon,
      isInitial,
      nextId: (baseId, ci) => `${baseId}_p${ci}_${++this.requestCounter}`,
    });
    if (!splitRes) return null;

    const rendered = renderSegmentsWithSpans(
      splitRes.nextSegments,
      this.settings.autoSpaceCjkLatin
    );
    return {
      nextSegments: splitRes.nextSegments,
      replacementSeg: splitRes.replacementSeg,
      rendered,
    };
  }

  private extractCommittedWindowText(
    target: CommittedReselectTarget,
    nextFullText: string
  ): string {
    const prefix = target.prefixBeforeWindow;
    const suffix = target.suffixAfterWindow;
    if (
      nextFullText.startsWith(prefix) &&
      nextFullText.endsWith(suffix) &&
      nextFullText.length >= prefix.length + suffix.length
    ) {
      return nextFullText.slice(prefix.length, nextFullText.length - suffix.length);
    }
    return nextFullText;
  }

  /**
   * Compute the desired UTF-16 caret offset inside `nextWindowText` so the cursor stays
   * pinned immediately to the LEFT of the edited character (matching Look-Right-First
   * Honeycomb UX instead of jumping forward to the end of the 3-char dynamic window!).
   */
  private computeCommittedTargetCaretInWindow(
    target: CommittedReselectTarget,
    opt: ReselectOption,
    rendered: ReturnType<typeof renderSegmentsWithSpans>,
    nextWindowText: string
  ): number {
    const updatedSpan = rendered.spans[opt.startSegIndex];
    if (!updatedSpan) {
      return Math.max(0, Math.min(target.origBefore, nextWindowText.length));
    }
    const relSegStart = updatedSpan.start - target.prefixBeforeWindow.length;
    if (target.keepCaretAfterReplacement) {
      const hlEnd =
        opt.highlightRangeInReplacement?.end ??
        Math.max(0, updatedSpan.end - updatedSpan.start);
      return Math.max(0, Math.min(relSegStart + hlEnd, nextWindowText.length));
    }
    const hlStart = opt.highlightRangeInReplacement?.start ?? 0;
    return Math.max(0, Math.min(relSegStart + hlStart, nextWindowText.length));
  }

  /**
   * Build a minimal caret-preserving diff edit between `(oldWindow, oldCaret)` and
   * `(newWindow, newCaret)`, emitting `insertText` before the caret and `insertAfterText`
   * after the caret so unchanged surrounding characters are untouched and cursor never jumps!
   */
  private buildCommittedWindowDiffEdit(
    oldWindow: string,
    oldCaret: number,
    newWindow: string,
    newCaret: number
  ): AndroidCommittedEdit | undefined {
    const safeOldCaret = Math.max(0, Math.min(oldCaret, oldWindow.length));
    const safeNewCaret = Math.max(0, Math.min(newCaret, newWindow.length));
    if (oldWindow === newWindow && safeOldCaret === safeNewCaret) {
      return undefined;
    }

    const oldLeft = oldWindow.slice(0, safeOldCaret);
    const oldRight = oldWindow.slice(safeOldCaret);
    const newLeft = newWindow.slice(0, safeNewCaret);
    const newRight = newWindow.slice(safeNewCaret);

    let sharedLeft = 0;
    const minLeft = Math.min(oldLeft.length, newLeft.length);
    while (sharedLeft < minLeft && oldLeft[sharedLeft] === newLeft[sharedLeft]) {
      sharedLeft++;
    }
    const deleteBefore = oldLeft.length - sharedLeft;
    const insertText = newLeft.slice(sharedLeft);

    let sharedRight = 0;
    const minRight = Math.min(oldRight.length, newRight.length);
    while (
      sharedRight < minRight &&
      oldRight[oldRight.length - 1 - sharedRight] === newRight[newRight.length - 1 - sharedRight]
    ) {
      sharedRight++;
    }
    const deleteAfter = oldRight.length - sharedRight;
    const insertAfterText = newRight.slice(0, newRight.length - sharedRight);

    if (
      deleteBefore === 0 &&
      deleteAfter === 0 &&
      insertText.length === 0 &&
      insertAfterText.length === 0
    ) {
      return undefined;
    }

    return {
      deleteBefore,
      deleteAfter,
      insertText,
      ...(insertAfterText.length > 0 ? { insertAfterText } : {}),
    };
  }

  /**
   * Live-preview candidate `optionIndex` while the user drags their finger across
   * Honeycomb hex cells (updates composingText or emits targeted committedEdit live
   * without locking until release!).
   */
  previewCandidate(optionIndex: number): AndroidEngineSnapshot {
    if (!this.reselect) {
      return this.buildSnapshot(false);
    }
    const target = this.reselect.committedTarget;
    if (!target && !this.clause) {
      return this.buildSnapshot(false);
    }
    const opt = this.reselect.options[optionIndex];
    if (!opt) {
      return this.buildSnapshot(false);
    }

    const isInitial = optionIndex === this.reselect.centerIndex;
    const built = this.buildReplacementResult(this.reselect.baseSegments, opt, isInitial);
    if (!built) {
      return this.buildSnapshot(false);
    }

    this.reselect.selectedIndex = optionIndex;
    this.reselect.dirty = !isInitial;

    if (target) {
      const nextWindowText = this.extractCommittedWindowText(target, built.rendered.text);
      const nextBefore = isInitial
        ? Math.max(0, Math.min(target.origBefore, nextWindowText.length))
        : this.computeCommittedTargetCaretInWindow(target, opt, built.rendered, nextWindowText);
      const edit = this.buildCommittedWindowDiffEdit(
        target.curWindowText,
        target.curBefore,
        nextWindowText,
        nextBefore
      );
      if (edit) {
        target.curWindowText = nextWindowText;
        target.curBefore = nextBefore;
        target.curAfter = nextWindowText.length - nextBefore;
      }
      return this.buildSnapshot(true, undefined, edit);
    }

    this.clause!.segments = built.nextSegments;
    this.clause!.spans = built.rendered.spans;
    this.clause!.renderedText = this.clause!.trailingSpace
      ? `${built.rendered.text} `
      : built.rendered.text;
    return this.buildSnapshot(true);
  }

  /** Confirm and lock the currently previewed Honeycomb candidate on finger release. */
  confirmPreview(): AndroidEngineSnapshot {
    if (!this.reselect || (!this.clause && !this.reselect.committedTarget)) {
      return this.buildSnapshot(false);
    }
    const idx = this.reselect.selectedIndex;
    if (!this.reselect.dirty) {
      this.reselect = null;
      return this.buildSnapshot(true);
    }
    return this.selectCandidate(idx);
  }

  /** Cancel live Honeycomb preview and restore the pre-drag text cleanly. */
  cancelPreview(): AndroidEngineSnapshot {
    if (!this.reselect) {
      return this.buildSnapshot(true);
    }
    const target = this.reselect.committedTarget;
    if (target) {
      const edit = this.buildCommittedWindowDiffEdit(
        target.curWindowText,
        target.curBefore,
        target.origWindowText,
        target.origBefore
      );
      this.reselect = null;
      return this.buildSnapshot(true, undefined, edit);
    }

    if (this.clause) {
      this.clause.segments = cloneSegments(this.reselect.baseSegments);
      this.clause.spans = this.reselect.baseSpans.map((sp) => ({ ...sp }));
      this.clause.renderedText = this.reselect.baseRenderedText;
    }
    this.reselect = null;
    return this.buildSnapshot(true);
  }

  private resetUnlockedAiStateForRescore(segments: DecodedSegment[]): void {
    for (const seg of segments) {
      if (this.isSegUserPinned(seg)) continue;
      seg.aiResolved = false;
      seg.aiPass2Verified = false;
      seg.aiConfidence = undefined;
      seg.aiHadRightContext = undefined;
      seg.aiRightContextLen = undefined;
      if (seg.synthesizedFromDom) {
        seg.pinnedChars = undefined;
      }
    }
  }

  private serializeCorrectionSegment(seg: DecodedSegment): CorrectionLogSegment & Record<string, unknown> {
    return {
      raw: seg.raw,
      text: seg.text,
      lang: seg.lang,
      ...(seg.spaceBefore ? { spaceBefore: true } : {}),
      ...(seg.aiResolved ? { aiResolved: true } : {}),
      ...(seg.aiPass2Verified ? { aiPass2Verified: true } : {}),
      ...(seg.synthesizedFromDom ? { synthesizedFromDom: true } : {}),
      ...(seg.isSwiped ? { isSwiped: true } : {}),
      ...(typeof seg.confidence === 'number' ? { confidence: Number(seg.confidence.toFixed(3)) } : {}),
    };
  }

  private summarizeTouchStreamForSegments(
    segments: DecodedSegment[],
    startSegIdx: number,
    endSegIdx: number,
    tokenTouchStreams?: (TouchKeyDistribution[] | null)[]
  ): string[] {
    if (!tokenTouchStreams || tokenTouchStreams.length === 0) return [];
    const flat: TouchKeyDistribution[] = [];
    for (const stream of tokenTouchStreams) {
      if (stream) {
        for (const dist of stream) flat.push(dist);
      }
    }
    if (flat.length === 0) return [];
    let rawOffset = 0;
    for (let i = 0; i < startSegIdx && i < segments.length; i++) {
      rawOffset += segments[i].raw.length;
    }
    let rawLen = 0;
    for (let i = startSegIdx; i <= endSegIdx && i < segments.length; i++) {
      rawLen += segments[i].raw.length;
    }
    const slice = flat.slice(rawOffset, rawOffset + Math.min(rawLen, 16));
    return slice.map((dist) =>
      dist
        .slice(0, 2)
        .map((c) => `${c.key}:${Number(Math.exp(c.logProb).toFixed(2))}`)
        .join('/')
    );
  }

  private buildCorrectionLogEntryJson(params: {
    channel: 'honeycomb' | 'fallback_strip' | 'swipe_honeycomb' | 'force_reconvert_zh' | 'force_reconvert_en';
    leftContext: string;
    trailingContext: string;
    initialText: string;
    finalText: string;
    initialSegments: DecodedSegment[];
    finalSegments: DecodedSegment[];
    aiOverrides: CorrectionLogOverride[];
    edits: CorrectionLogEdit[];
    origSeg?: DecodedSegment;
    startSegIdx?: number;
    endSegIdx?: number;
    tokenTouchStreams?: (TouchKeyDistribution[] | null)[];
  }): string {
    const ts = Date.now();
    const scheme = resolveAndroidScheme(this.settings.inputScheme);
    const origSeg = params.origSeg;
    const primaryEdit = params.edits[0];
    const touchStreamSummary =
      params.startSegIdx !== undefined && params.endSegIdx !== undefined
        ? this.summarizeTouchStreamForSegments(
            params.initialSegments,
            params.startSegIdx,
            params.endSegIdx,
            params.tokenTouchStreams
          )
        : [];
    const entry: CorrectionLogEntry & Record<string, unknown> = {
      correctionId: `and_${ts}_${++this.requestCounter}`,
      ts,
      scheme,
      source: 'reselect',
      platform: 'android',
      channel: params.channel,
      leftContext: params.leftContext,
      trailingContext: params.trailingContext,
      initialText: params.initialText,
      finalText: params.finalText,
      initialSegments: params.initialSegments.map((s) => this.serializeCorrectionSegment(s)),
      finalSegments: params.finalSegments.map((s) => this.serializeCorrectionSegment(s)),
      aiOverrides: params.aiOverrides,
      edits: params.edits,
      openjevEnabled: Boolean(this.settings.openjevEnabled),
      openjevModel: this.settings.openjevModel || '',
      openjevRanOnSpan: Boolean(
        origSeg?.aiResolved || origSeg?.aiPass2Verified || origSeg?.aiCandidateProbs
      ),
      wasSynthesizedFromDom: Boolean(origSeg?.synthesizedFromDom),
      wasSwiped: Boolean(origSeg?.isSwiped),
      ...(origSeg && primaryEdit
        ? {
            candidateRank: origSeg.alternatives.indexOf(primaryEdit.to),
            layer1AlternativesTop8: origSeg.alternatives.slice(0, 8),
          }
        : {}),
      ...(origSeg?.aiCandidateProbs ? { aiCandidateProbs: origSeg.aiCandidateProbs } : {}),
      ...(touchStreamSummary.length > 0 ? { touchStreamSummary } : {}),
    };
    return JSON.stringify(entry);
  }

  selectCandidate(
    optionIndex: number,
    channel: 'honeycomb' | 'fallback_strip' = 'honeycomb'
  ): AndroidEngineSnapshot {
    this.lastZhSyllableLandedAt = 0;
    if (!this.reselect) {
      return this.buildSnapshot(false);
    }
    const target = this.reselect.committedTarget;
    if (!target && !this.clause) {
      return this.buildSnapshot(false);
    }
    const opt = this.reselect.options[optionIndex];
    if (!opt) {
      return this.buildSnapshot(false);
    }

    const preBaseSegments = cloneSegments(this.reselect.baseSegments);
    const preBaseRenderedText = this.reselect.baseRenderedText;
    const preAiOverrides: CorrectionLogOverride[] = target
      ? (target.historyRef?.aiOverrides ?? []).map((ov) => ({ ...ov }))
      : (this.clause?.aiOverrides ?? []).map((ov) => ({
          rawStart: ov.rawStart,
          rawEnd: ov.rawEnd,
          raw: ov.raw,
          text: ov.text,
          lang: ov.lang,
          ...(typeof ov.confidence === 'number' ? { confidence: ov.confidence } : {}),
          ...(ov.pass2Verified ? { pass2Verified: true } : {}),
        }));
    const preTouchStreams = target
      ? target.historyRef?.tokenTouchStreams
      : this.clause?.tokenTouchStreams;

    const built = this.buildReplacementResult(this.reselect.baseSegments, opt, false);
    if (!built) {
      return this.buildSnapshot(false);
    }
    const { nextSegments, replacementSeg, rendered } = built;
    const textChanged = rendered.text !== preBaseRenderedText;

    let correctionLogJson: string | undefined;
    if (textChanged && replacementSeg.lang !== 'punct') {
      const spanOrigSegs = preBaseSegments.slice(opt.startSegIndex, opt.endSegIndex + 1);
      const origSpanText = spanOrigSegs.map((s) => s.text).join('');
      const origSpanRaw = spanOrigSegs.map((s) => s.raw).join('');
      const editFrom = origSpanText || this.reselect.centerText;
      const editTo = opt.replacementText || replacementSeg.text;
      const editRaw = (opt.raw || origSpanRaw || replacementSeg.raw).toLowerCase();
      const origPrimarySeg = preBaseSegments[opt.startSegIndex];
      const effChannel =
        channel === 'fallback_strip'
          ? 'fallback_strip'
          : origPrimarySeg?.isSwiped
            ? 'swipe_honeycomb'
            : 'honeycomb';
      const logLeftCtx = target
        ? (target.leftContextForClause ?? target.historyRef?.leftContext ?? '')
        : this.lastLeftContext;
      const logTrailingCtx = target
        ? (target.trailingContextForClause ?? target.historyRef?.trailingContext ?? '')
        : this.lastTrailingContext;
      correctionLogJson = this.buildCorrectionLogEntryJson({
        channel: effChannel,
        leftContext: logLeftCtx,
        trailingContext: logTrailingCtx,
        initialText: preBaseRenderedText,
        finalText: rendered.text,
        initialSegments: preBaseSegments,
        finalSegments: nextSegments,
        aiOverrides: preAiOverrides,
        edits: [{ raw: editRaw, from: editFrom, to: editTo }],
        origSeg: origPrimarySeg,
        startSegIdx: opt.startSegIndex,
        endSegIdx: opt.endSegIndex,
        tokenTouchStreams: preTouchStreams,
      });
    }

    const learnRaw = (opt.learnRaw || replacementSeg.raw).toLowerCase();
    const learnText = opt.learnText || replacementSeg.text;
    const repIdx = nextSegments.indexOf(replacementSeg);
    const leftBound =
      opt.startSegIndex > 0
        ? !nextSegments[opt.startSegIndex]?.spaceBefore
          ? nextSegments[opt.startSegIndex - 1]?.text ?? ''
          : ''
        : !nextSegments[0]?.spaceBefore
          ? target
            ? (target.leftContextForClause ?? target.historyRef?.leftContext ?? '')
            : this.lastLeftContext
          : '';
    const rightBound =
      repIdx >= 0 && repIdx + 1 < nextSegments.length
        ? !nextSegments[repIdx + 1]?.spaceBefore
          ? nextSegments[repIdx + 1]?.text ?? ''
          : ''
        : target
          ? (target.trailingContextForClause ?? target.historyRef?.trailingContext ?? '')
          : this.lastTrailingContext;
    const isGluedAsciiSelection =
      /[A-Za-z]$/.test(leftBound) || /^[A-Za-z]/.test(rightBound);
    const isGluedAsciiLearn =
      isGluedAsciiSelection && /^[A-Za-z]+$/.test(learnText);
    const prevContextText = leftBound.trim() ? leftBound.trim().slice(-4) : undefined;

    // 1. Demote the replaced candidate immediately if it was a recent/low-count user-lexicon entry
    //    (prevents multi-tap Honeycomb hunting like 对起 -> 对气 -> 对汽 -> 对齐 from poisoning buckets!)
    if (textChanged && replacementSeg.lang !== 'punct') {
      const spanOrigSegs = preBaseSegments.slice(opt.startSegIndex, opt.endSegIndex + 1);
      const rejectedText = spanOrigSegs.map((s) => s.text).join('');
      const rejectedRaw = spanOrigSegs.map((s) => s.raw).join('').toLowerCase();
      if (rejectedRaw && rejectedText && rejectedText !== learnText) {
        if (
          this.userLexicon.demoteIfLowCountAndRecent(rejectedRaw, rejectedText, prevContextText, {
            appearedInSameClause: true,
          })
        ) {
          this.userLexiconDirty = true;
        }
        // Also demote single-char previous segment if user edited one char inside a multi-seg span
        const origSingle = preBaseSegments[opt.startSegIndex];
        if (
          origSingle &&
          origSingle.raw.toLowerCase() === learnRaw &&
          origSingle.text !== learnText &&
          this.userLexicon.demoteIfLowCountAndRecent(
            origSingle.raw.toLowerCase(),
            origSingle.text,
            prevContextText,
            { appearedInSameClause: true }
          )
        ) {
          this.userLexiconDirty = true;
        }
      }
    }

    // 2. Guard against memorizing multi-segment half-edited CJK clauses (>= 4 chars) or raw pinyin gibberish
    const isPureCjkLearn = /^[\u4e00-\u9fff]+$/.test(learnText);
    const learnCjkLen = isPureCjkLearn ? [...learnText].length : 0;
    const isMultiSegLongCjkClause =
      isPureCjkLearn && (learnCjkLen >= 5 || (learnCjkLen === 4 && opt.endSegIndex > opt.startSegIndex));
    if (learnRaw && learnText && !isGluedAsciiLearn && !isMultiSegLongCjkClause) {
      this.userLexicon.recordSelection(learnRaw, learnText, prevContextText);
      this.userLexiconDirty = true;
    }

    // 3. When a 1-char CJK fix completes an adjacent 2-char lexicon phrase (e.g. 对 + (其->齐) => 对齐,
    //    选 + (取->区) => 选区), learn the 2-char phrase directly so future typing gets it right at Layer 1!
    if (
      textChanged &&
      isPureCjkLearn &&
      learnCjkLen === 1 &&
      repIdx >= 0 &&
      replacementSeg.lang === 'zh'
    ) {
      const decoder = this.decoder;
      const lexicon = this.lexicon;
      const tryLearnAdjacent2CharPhrase = (leftSeg: DecodedSegment | undefined, rightSeg: DecodedSegment | undefined): void => {
        if (!decoder || !lexicon || !leftSeg || !rightSeg || rightSeg.spaceBefore) return;
        if (leftSeg.lang !== 'zh' || rightSeg.lang !== 'zh') return;
        const pairText = leftSeg.text + rightSeg.text;
        if (!/^[\u4e00-\u9fff]{2}$/.test(pairText)) return;
        const pairRaw = (leftSeg.raw + rightSeg.raw).toLowerCase();
        const adapter = decoder.getShuangpinAdapter();
        const canonKey =
          decoder.getPinyinScheme() === 'quanpin'
            ? null
            : adapter.isCodeString(pairRaw) && pairRaw.length === 4 && adapter.isCompleteSequence(pairRaw)
              ? adapter.toCanonicalSequence(pairRaw)
              : null;
        if (canonKey) {
          const phraseHits = lexicon.phrases[canonKey];
          if (phraseHits && phraseHits.some(([w]) => w === pairText)) {
            this.userLexicon.recordSelection(pairRaw, pairText, prevContextText);
            this.userLexiconDirty = true;
          }
        }
      };
      if (repIdx > 0) tryLearnAdjacent2CharPhrase(nextSegments[repIdx - 1], replacementSeg);
      if (repIdx + 1 < nextSegments.length) tryLearnAdjacent2CharPhrase(replacementSeg, nextSegments[repIdx + 1]);
    }

    if (
      opt.extraLearn?.raw &&
      opt.extraLearn.text &&
      !(isGluedAsciiSelection && /^[A-Za-z]+$/.test(opt.extraLearn.text)) &&
      !(/^[\u4e00-\u9fff]+$/.test(opt.extraLearn.text) && [...opt.extraLearn.text].length >= 4)
    ) {
      this.userLexicon.recordSelection(
        opt.extraLearn.raw.toLowerCase(),
        opt.extraLearn.text,
        prevContextText
      );
      this.userLexiconDirty = true;
    }

    // After the user manually corrects a character/word, clear settled AI flags on all OTHER
    // unlocked segments so OpenJev immediately re-scores surrounding words using the newly
    // userLocked choice as ground-truth context (while never overwriting userLocked segments!).
    const shouldFollowUpRescore = textChanged && replacementSeg.lang !== 'punct';
    if (shouldFollowUpRescore) {
      this.resetUnlockedAiStateForRescore(nextSegments);
    }

    if (target) {
      const nextWindowText = this.extractCommittedWindowText(target, rendered.text);
      const nextBefore = this.computeCommittedTargetCaretInWindow(
        target,
        opt,
        rendered,
        nextWindowText
      );
      const edit = this.buildCommittedWindowDiffEdit(
        target.curWindowText,
        target.curBefore,
        nextWindowText,
        nextBefore
      );
      let rescoreId: number | undefined;
      let targetRec: CommittedClauseRecord;
      if (target.historyRef) {
        const oldRecText = target.historyRef.renderedText;
        target.historyRef.segments = nextSegments;
        target.historyRef.spans = rendered.spans;
        target.historyRef.renderedText = rendered.text;
        target.historyRef.tokens = rebuildTokensFromSegments(nextSegments);
        target.historyRef.fixpointSession = null;
        target.historyRef.lastOpenJevReq = null;
        target.historyRef.isPropagationTarget = false;
        if (rendered.text !== oldRecText && oldRecText.length >= 2) {
          const recIdx = this.committedHistory.indexOf(target.historyRef);
          if (recIdx >= 0) {
            for (let j = recIdx + 1; j < this.committedHistory.length; j++) {
              const later = this.committedHistory[j];
              const lpos = later.leftContext.lastIndexOf(oldRecText);
              if (lpos >= 0) {
                later.leftContext =
                  later.leftContext.slice(0, lpos) +
                  rendered.text +
                  later.leftContext.slice(lpos + oldRecText.length);
              }
            }
          }
        }
        if (target.leftContextForClause !== undefined) {
          target.historyRef.leftContext = target.leftContextForClause;
        }
        if (target.trailingContextForClause !== undefined) {
          target.historyRef.trailingContext = target.trailingContextForClause;
        }
        targetRec = target.historyRef;
        if (
          shouldFollowUpRescore &&
          this.settings.openjevEnabled &&
          this.hasOpenJevTargetsForSegments(nextSegments, true, targetRec.trailingContext ?? '')
        ) {
          rescoreId = target.historyRef.id;
        }
      } else {
        // ALWAYS promote edited committed text into committedHistory (even when OpenJev is off!)
        // so subsequent character edits in the same sentence ALWAYS remember every userLocked pin!
        const promoted: CommittedClauseRecord = {
          id: ++this.committedIdCounter,
          renderedText: rendered.text,
          trailingSuffix: '',
          leftContext:
            target.leftContextForClause ??
            snapPrefixForKvCache(this.lastLeftContext, 240, 120),
          ...(target.trailingContextForClause
            ? { trailingContext: target.trailingContextForClause }
            : {}),
          isPropagationTarget: false,
          segments: cloneSegments(nextSegments),
          spans: rendered.spans.map((sp) => ({ ...sp })),
          tokens: rebuildTokensFromSegments(nextSegments),
          tokenTouchStreams: [],
        };
        this.insertCommittedRecordInDocumentOrder(promoted, {
          preEditText: this.reselect.baseRenderedText,
        });
        targetRec = promoted;
        if (
          shouldFollowUpRescore &&
          this.settings.openjevEnabled &&
          this.hasOpenJevTargetsForSegments(nextSegments, true, targetRec.trailingContext ?? '')
        ) {
          rescoreId = promoted.id;
        }
      }
      const extraIds = shouldFollowUpRescore
        ? this.propagateAdjacentCommittedClauses(
            targetRec,
            true,
            this.reselect.baseRenderedText
          )
        : undefined;
      this.reselect = null;
      return this.buildSnapshot(
        true,
        undefined,
        edit,
        rescoreId,
        undefined,
        extraIds,
        undefined,
        correctionLogJson
      );
    }

    this.clause!.segments = nextSegments;
    this.clause!.spans = rendered.spans;
    this.clause!.renderedText = this.clause!.trailingSpace
      ? `${rendered.text} `
      : rendered.text;
    this.clause!.tokens = rebuildTokensFromSegments(nextSegments);
    this.clause!.tokenTouchStreams = this.clause!.tokens.map(() => null);
    this.clause!.lastWordTouchStream = [];
    if (shouldFollowUpRescore) {
      // Clear stale pre-edit AI priors so subsequent keystrokes and follow-up OpenJev rescore fresh!
      this.clause!.aiOverrides = [];
    }
    this.liveFixpointSession = null;
    this.clause!.lockedChoices.set(
      `${opt.startSegIndex}:${replacementSeg.raw}`,
      replacementSeg.text
    );
    this.persistClauseUserLockedOverrides(this.clause!);
    this.clause!.revision += 1;

    this.reselect = null;
    return this.buildSnapshot(
      true,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      correctionLogJson
    );
  }

  closeReselect(): AndroidEngineSnapshot {
    return this.cancelPreview();
  }

  /**
   * Remove the exact UTF-16 range `[delStart, delEnd)` inside `baseRenderedText` from
   * `baseSegments`, preserving all surrounding segments and surviving `userLocked` pins.
   * Works cleanly whether Honeycomb's center option covers one segment, multiple segments,
   * or a single highlighted character inside a multi-char phrase.
   */
  private removeRangeFromSegments(
    baseSegments: DecodedSegment[],
    baseSpans: RenderedSpan[],
    delStart: number,
    delEnd: number
  ): DecodedSegment[] {
    const next: DecodedSegment[] = [];
    let carrySpaceBefore = false;

    for (let i = 0; i < baseSegments.length; i++) {
      const seg = baseSegments[i];
      const span = baseSpans[i];
      if (!span || span.end <= delStart || span.start >= delEnd) {
        if (carrySpaceBefore && next.length > 0 && !seg.spaceBefore) {
          next.push({ ...seg, spaceBefore: true });
        } else {
          next.push(seg);
        }
        carrySpaceBefore = false;
        continue;
      }

      if (span.start >= delStart && span.end <= delEnd) {
        if (seg.spaceBefore) carrySpaceBefore = true;
        continue;
      }

      const localStart = Math.max(0, delStart - span.start);
      const localEnd = Math.min(seg.text.length, delEnd - span.start);
      const remainingText = seg.text.slice(0, localStart) + seg.text.slice(localEnd);
      if (!remainingText) {
        if (seg.spaceBefore) carrySpaceBefore = true;
        continue;
      }

      const origChars = [...seg.text];
      const delCharStart = [...seg.text.slice(0, localStart)].length;
      const delCharCount = [...seg.text.slice(localStart, localEnd)].length;
      let nextRaw = seg.raw;
      if (seg.lang === 'zh' && seg.syllables && seg.syllables.length === origChars.length) {
        const nextSyllables = [
          ...seg.syllables.slice(0, delCharStart),
          ...seg.syllables.slice(delCharStart + delCharCount),
        ];
        nextRaw = nextSyllables.join('');
      } else if (seg.lang === 'zh' && seg.raw.length === origChars.length * 2) {
        nextRaw =
          seg.raw.slice(0, delCharStart * 2) +
          seg.raw.slice((delCharStart + delCharCount) * 2);
      }

      let nextPinned: Record<number, string> | undefined;
      if (seg.pinnedChars) {
        const shifted: Record<number, string> = {};
        for (const [kStr, ch] of Object.entries(seg.pinnedChars)) {
          const idx = Number(kStr);
          if (!Number.isFinite(idx)) continue;
          if (idx < delCharStart) {
            shifted[idx] = ch;
          } else if (idx >= delCharStart + delCharCount) {
            shifted[idx - delCharCount] = ch;
          }
        }
        if (Object.keys(shifted).length > 0) {
          nextPinned = shifted;
        }
      }

      next.push({
        ...seg,
        spaceBefore: seg.spaceBefore || (carrySpaceBefore && next.length > 0),
        raw: nextRaw || remainingText,
        text: remainingText,
        alternatives: [remainingText],
        selectedIndex: 0,
        ...(nextPinned ? { pinnedChars: nextPinned } : { pinnedChars: undefined }),
        ...(seg.syllables && seg.syllables.length === origChars.length
          ? {
              syllables: [
                ...seg.syllables.slice(0, delCharStart),
                ...seg.syllables.slice(delCharStart + delCharCount),
              ],
            }
          : {}),
      });
      carrySpaceBefore = false;
    }

    return next;
  }

  /**
   * Immediately delete the exact character or whole word currently targeted by Honeycomb
   * (used when the user taps Backspace while Honeycomb is open because none of the
   * candidates match). Works cleanly for both committed text (including swiped English words)
   * and active composing clauses, placing the caret at the exact deletion point.
   */
  deleteReselectTarget(): AndroidEngineSnapshot {
    this.lastZhSyllableLandedAt = 0;
    if (!this.reselect) {
      return this.buildSnapshot(false);
    }
    const target = this.reselect.committedTarget;
    if (!target && !this.clause) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const { baseSegments, baseSpans, baseRenderedText, options, centerIndex } = this.reselect;
    const centerOpt = options[centerIndex] ?? options[0];
    if (!centerOpt) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const startSpan = baseSpans[centerOpt.startSegIndex];
    const endSpan = baseSpans[centerOpt.endSegIndex] ?? startSpan;
    if (!startSpan || !endSpan) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const hl = centerOpt.highlightRangeInReplacement;
    const spanLen = endSpan.end - startSpan.start;
    const hasSubRange =
      hl !== undefined && hl.end > hl.start && hl.start >= 0 && hl.end <= spanLen;
    const delStart = hasSubRange ? startSpan.start + hl!.start : startSpan.start;
    const delEnd = hasSubRange ? startSpan.start + hl!.end : endSpan.end;

    const nextSegments = this.removeRangeFromSegments(baseSegments, baseSpans, delStart, delEnd);

    if (target) {
      const nextFullText = baseRenderedText.slice(0, delStart) + baseRenderedText.slice(delEnd);
      const nextWindowText = this.extractCommittedWindowText(target, nextFullText);
      const nextBefore = Math.max(
        0,
        Math.min(delStart - target.prefixBeforeWindow.length, nextWindowText.length)
      );
      const edit = this.buildCommittedWindowDiffEdit(
        target.curWindowText,
        target.curBefore,
        nextWindowText,
        nextBefore
      );
      if (target.historyRef) {
        const oldRecText = target.historyRef.renderedText;
        if (nextSegments.length === 0 || !nextFullText) {
          const histIdx = this.committedHistory.indexOf(target.historyRef);
          if (histIdx >= 0) {
            this.committedHistory.splice(histIdx, 1);
          }
        } else {
          const rendered = renderSegmentsWithSpans(nextSegments, this.settings.autoSpaceCjkLatin);
          target.historyRef.segments = nextSegments;
          target.historyRef.spans = rendered.spans;
          target.historyRef.renderedText = nextFullText;
          target.historyRef.tokens = rebuildTokensFromSegments(nextSegments);
          target.historyRef.fixpointSession = null;
          target.historyRef.lastOpenJevReq = null;
          target.historyRef.isPropagationTarget = false;
          if (nextFullText !== oldRecText && oldRecText.length >= 2) {
            const recIdx = this.committedHistory.indexOf(target.historyRef);
            if (recIdx >= 0) {
              for (let j = recIdx + 1; j < this.committedHistory.length; j++) {
                const later = this.committedHistory[j];
                const lpos = later.leftContext.lastIndexOf(oldRecText);
                if (lpos >= 0) {
                  later.leftContext =
                    later.leftContext.slice(0, lpos) +
                    nextFullText +
                    later.leftContext.slice(lpos + oldRecText.length);
                }
              }
            }
          }
        }
      }
      this.reselect = null;
      return this.buildSnapshot(true, undefined, edit);
    }

    // Active composing clause path
    if (nextSegments.length === 0) {
      this.clause = null;
      this.lastRescoreReq = null;
      this.liveFixpointSession = null;
      this.reselect = null;
      return this.buildSnapshot(true);
    }

    const rendered = renderSegmentsWithSpans(nextSegments, this.settings.autoSpaceCjkLatin);
    this.clause!.segments = nextSegments;
    this.clause!.spans = rendered.spans;
    this.clause!.renderedText = rendered.text;
    this.clause!.tokens = rebuildTokensFromSegments(nextSegments);
    this.clause!.tokenTouchStreams = this.clause!.tokens.map(() => null);
    this.clause!.lastWordTouchStream = [];
    this.clause!.ghostKey = '';
    this.clause!.ghostTouchDists = [];
    this.clause!.aiOverrides = [];
    this.clause!.revision += 1;
    this.lastRescoreReq = null;
    this.liveFixpointSession = null;
    this.reselect = null;
    return this.buildSnapshot(true);
  }

  private buildRescoreRequestFromSegments(
    segments: DecodedSegment[],
    leftContext = this.lastLeftContext,
    pageSummary = this.settings.pageSummary || 'Android',
    model = this.settings.openjevModel || 'qwen3-0.6b-q4',
    stabilizeMode = false,
    trailingContext = ''
  ): RescoreRequest | null {
    if (segments.length === 0) return null;

    const segInputs: RescoreSegmentInput[] = segments.map((s) => ({
      id: s.id,
      raw: s.raw,
      text: s.text,
      lang: s.lang,
      alternatives: s.alternatives,
      uncertain: s.uncertain,
      userLocked: this.isSegUserPinned(s),
      spaceBefore: s.spaceBefore,
      aiResolved: s.aiResolved,
      aiConfidence: s.aiConfidence,
      aiHadRightContext: s.aiHadRightContext,
      aiRightContextLen: s.aiRightContextLen,
      aiPass2Verified: s.aiPass2Verified,
      isDictPhrase: s.isDictPhrase,
      dictPhrases: s.dictPhrases,
      isOneDrop: s.isOneDrop,
      canonicalRaw: s.canonicalRaw,
      syllables: s.syllables,
      ...(s.isSwiped ? { isSwiped: true } : {}),
      ...(s.swipeRescoreAlternatives
        ? { swipeRescoreAlternatives: [...s.swipeRescoreAlternatives] }
        : {}),
    }));

    const spanCandidates = this.decoder
      ? this.decoder.buildChineseSpanCandidates(segments, 8, {
          allowSingleDictPhrase: stabilizeMode,
          enableNeighborKeyCorrection: true,
        })
      : [];

    const cleanTrailing = this.sanitizeTrailingContext(trailingContext);

    return {
      requestId: `android-${++this.requestCounter}`,
      pageSummary,
      domainKind: 'generic',
      leftContext: snapPrefixForKvCache(leftContext, 240, 120),
      ...(cleanTrailing ? { trailingContext: cleanTrailing } : {}),
      segments: segInputs,
      ...(spanCandidates.length > 0 ? { spanCandidates } : {}),
      ...(stabilizeMode ? { stabilizeMode: true } : {}),
      settings: {
        aiBackend: this.settings.openjevEnabled ? 'openjev' : 'heuristic',
        ollamaUrl: '',
        ollamaModel: '',
        openjevModel: model,
        openjevMinConfidence: this.settings.openjevMinConfidence,
        pinyinScheme: this.decoder?.getPinyinScheme() ?? 'xiaohe',
      },
    };
  }

  private buildRescoreRequest(
    leftContext = this.lastLeftContext,
    pageSummary = this.settings.pageSummary || 'Android',
    model = this.settings.openjevModel || 'qwen3-0.6b-q4',
    trailingContext = ''
  ): RescoreRequest | null {
    const c = this.clause;
    if (!c || c.segments.length === 0) return null;
    const cleanTrailing = this.sanitizeTrailingContext(trailingContext);
    const effectiveTrailing =
      c.trailingSpace && cleanTrailing && !/^\s/.test(cleanTrailing)
        ? ` ${cleanTrailing}`
        : cleanTrailing;
    return this.buildRescoreRequestFromSegments(
      c.segments,
      leftContext,
      pageSummary,
      model,
      false,
      effectiveTrailing
    );
  }

  private buildMergedOpenJevBody(
    req: RescoreRequest,
    model: string
  ): { body: Record<string, unknown>; pendingBatches: OpenJevTargetSlot[][] } | null {
    // Broaden to ALL unlocked Chinese/bilingual multi-alternative segments (matching Chrome OpenJev!)
    // and partition into 16-slot batches so long sentences NEVER drop slots #17..#N!
    const batches = getOpenJevTargetSlotBatches(req, true, {
      ignoreSettled: Boolean(req.stabilizeMode),
    });
    const firstBatch = batches[0] ?? [];
    const pendingBatches = batches.slice(1);
    const slotBody =
      firstBatch.length > 0 ? buildOpenJevRequestForSlots(req, model, firstBatch) : null;
    const spanBody =
      (req.spanCandidates?.length ?? 0) > 0 ? buildOpenJevSpanRequest(req, model) : null;
    if (!slotBody && !spanBody) return null;

    const base = (slotBody ?? spanBody)!;
    const mergedQuestions: Record<string, unknown> = {};
    if (spanBody) {
      for (const [k, v] of Object.entries(spanBody.questions)) {
        mergedQuestions[k] = v;
      }
    }
    if (slotBody) {
      for (const [k, v] of Object.entries(slotBody.questions)) {
        mergedQuestions[k] = v;
      }
    }
    return {
      body: {
        ...base,
        questions: mergedQuestions,
      },
      pendingBatches,
    };
  }

  private applySpanPatchesToSegments(
    segments: DecodedSegment[],
    spanPatches: ReadonlyArray<RescoreSpanPatch>
  ): { segments: DecodedSegment[]; changed: boolean } {
    if (spanPatches.length === 0) return { segments, changed: false };
    const next = cloneSegments(segments);
    // Apply from right to left so indices remain valid when splicing multi-segment spans
    const ordered = [...spanPatches].sort((a, b) => b.startSegIndex - a.startSegIndex);
    let changed = false;

    for (const sp of ordered) {
      if (
        sp.startSegIndex < 0 ||
        sp.endSegIndex >= next.length ||
        sp.startSegIndex > sp.endSegIndex
      ) {
        continue;
      }
      let hasLocked = false;
      let combinedRaw = '';
      let combinedCanonicalRaw = '';
      let allHaveCanonical = true;
      const combinedSyllables: string[] = [];
      let allHaveSyllables = true;
      let oldText = '';
      for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
        if (this.isSegUserPinned(next[k])) {
          hasLocked = true;
          break;
        }
        combinedRaw += next[k].raw;
        oldText += next[k].text;
        if (next[k].canonicalRaw) {
          combinedCanonicalRaw += next[k].canonicalRaw;
        } else {
          allHaveCanonical = false;
        }
        if (Array.isArray(next[k].syllables) && next[k].syllables!.length > 0) {
          combinedSyllables.push(...next[k].syllables!);
        } else {
          allHaveSyllables = false;
        }
      }
      if (hasLocked || !sp.newText || sp.newText === oldText) continue;

      const firstSeg = next[sp.startSegIndex];
      const isEnText = /^[\x00-\x7F]+$/.test(sp.newText);
      const replacement: DecodedSegment = {
        ...firstSeg,
        raw: combinedRaw,
        text: sp.newText,
        lang: isEnText ? 'en' : 'zh',
        alternatives: Array.from(new Set([sp.newText, oldText, combinedRaw])),
        selectedIndex: 0,
        uncertain: false,
        userLocked: false,
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: sp.confidence ?? 0.9,
        canonicalRaw: !isEnText && allHaveCanonical ? combinedCanonicalRaw : undefined,
        syllables:
          !isEnText && allHaveSyllables && combinedSyllables.length === [...sp.newText].length
            ? combinedSyllables
            : undefined,
      };
      next.splice(sp.startSegIndex, sp.endSegIndex - sp.startSegIndex + 1, replacement);
      changed = true;
    }

    return { segments: next, changed };
  }

  private applySegmentPatchesToList(
    segments: DecodedSegment[],
    patches: ReadonlyArray<{
      segmentId: string;
      newText: string;
      confidence?: number;
      probabilities?: Record<string, number>;
    }>,
    confirmations?: ReadonlyArray<{
      segmentId: string;
      confidence: number;
      probabilities?: Record<string, number>;
    }>,
    slotProbabilities?: Readonly<Record<string, Record<string, number>>>,
    subsetMerge = false
  ): boolean {
    let changed = false;
    const scheme = resolveAndroidScheme(this.settings.inputScheme);
    for (const patch of patches) {
      const segIdx = segments.findIndex((s) => s.id === patch.segmentId);
      const seg = segIdx >= 0 ? segments[segIdx] : undefined;
      if (!seg || this.isSegUserPinned(seg)) continue;
      if (!seg.alternatives.includes(patch.newText)) continue;
      if (seg.text !== patch.newText) {
        const nextLang: DecodedSegment['lang'] =
          seg.lang === 'punct'
            ? 'punct'
            : /^[\x00-\x7F]+$/.test(patch.newText)
              ? 'en'
              : 'zh';
        seg.text = patch.newText;
        seg.lang = nextLang;
        if (nextLang !== 'zh') {
          seg.isOneDrop = undefined;
          seg.canonicalRaw = undefined;
          seg.oneDropWindow = undefined;
          seg.isDictPhrase = undefined;
          seg.dictPhrases = undefined;
        }
        seg.selectedIndex = seg.alternatives.indexOf(patch.newText);
        seg.uncertain = false;
        if (patch.confidence !== undefined) {
          const rightLen = countRightNonPunctChars(segments, segIdx);
          seg.aiResolved = true;
          seg.aiPass2Verified = true;
          seg.aiConfidence = patch.confidence;
          seg.aiHadRightContext = rightLen > 0;
          seg.aiRightContextLen = rightLen;
        }
        changed = true;
      }
      applyAiProbsToSegment(
        seg,
        slotProbabilities?.[seg.id] ?? patch.probabilities,
        scheme,
        subsetMerge
      );
    }

    if (confirmations) {
      for (const conf of confirmations) {
        const segIdx = segments.findIndex((s) => s.id === conf.segmentId);
        const seg = segIdx >= 0 ? segments[segIdx] : undefined;
        if (seg && !this.isSegUserPinned(seg)) {
          if (conf.confidence >= this.settings.openjevMinConfidence) {
            const rightLen = countRightNonPunctChars(segments, segIdx);
            seg.uncertain = false;
            seg.aiResolved = true;
            seg.aiPass2Verified = true;
            seg.aiConfidence = conf.confidence;
            seg.aiHadRightContext = rightLen > 0;
            seg.aiRightContextLen = rightLen;
          }
          applyAiProbsToSegment(
            seg,
            slotProbabilities?.[seg.id] ?? conf.probabilities,
            scheme,
            subsetMerge
          );
        }
      }
    }

    if (slotProbabilities) {
      for (const seg of segments) {
        if (!this.isSegUserPinned(seg) && slotProbabilities[seg.id]) {
          applyAiProbsToSegment(seg, slotProbabilities[seg.id], scheme, subsetMerge);
        }
      }
    }

    return changed;
  }

  private applySegmentPatches(
    patches: ReadonlyArray<{ segmentId: string; newText: string; confidence?: number }>,
    confirmations?: ReadonlyArray<{ segmentId: string; confidence: number }>
  ): boolean {
    const c = this.clause;
    if (!c) return false;
    const changed = this.applySegmentPatchesToList(c.segments, patches, confirmations);
    if (changed) {
      const rendered = renderSegmentsWithSpans(
        c.segments,
        this.settings.autoSpaceCjkLatin
      );
      c.spans = rendered.spans;
      c.renderedText = c.trailingSpace ? `${rendered.text} ` : rendered.text;
    }
    return changed;
  }

  private applyHeuristicOffline(
    leftContext = this.lastLeftContext,
    pageSummary = this.settings.pageSummary || 'Android',
    trailingContext = this.lastTrailingContext
  ): boolean {
    if (!this.clause || this.clause.segments.length === 0 || this.reselect) {
      return false;
    }
    const req = this.buildRescoreRequest(leftContext, pageSummary, undefined, trailingContext);
    if (!req) return false;
    const patches = rescoreHeuristically(req, { englishLexicon: this.lexicon?.english });
    if (patches.length === 0) return false;
    return this.applySegmentPatches(patches);
  }

  rescoreOffline(
    leftContext = this.lastLeftContext,
    pageSummary = this.settings.pageSummary || 'Android',
    expectedRevision?: number
  ): AndroidEngineSnapshot | null {
    const c = this.clause;
    if (!c || this.reselect) return null;
    if (expectedRevision !== undefined && c.revision !== expectedRevision) {
      return null;
    }
    this.lastLeftContext = leftContext;
    const changed = this.applyHeuristicOffline(leftContext, pageSummary);
    return changed ? this.buildSnapshot(true) : null;
  }

  private static readonly MAX_FIXPOINT_FOLLOWUP_ITERS = 3;

  private createFixpointSession(
    req: RescoreRequest,
    model: string,
    initialText: string,
    pendingBatches: OpenJevTargetSlot[][] = []
  ): OpenJevFixpointSession {
    return {
      req,
      model,
      iteration: 0,
      phase: 'main',
      telemetry: new Map<string, OpenJevSlotTelemetry>(),
      seenStates: new Set<string>(initialText ? [initialText] : []),
      oscillatingIds: new Set<string>(),
      pendingBatches: pendingBatches.map((b) => [...b]),
      hasMorePasses: false,
      lastChangedIds: new Set<string>(),
      jointAttempted: false,
    };
  }

  /**
   * Shared fixpoint response processor for both live composing and committed clauses:
   * - Parses slot + span (or coupled 2-slot joint) OpenJev answers & collects per-slot telemetry.
   * - Preserves confirmed AI verification metadata even when text does not flip.
   * - Drains all >16-slot batches on long sentences without eating fixpoint convergence budget.
   * - Detects & blocks 2-cycle oscillations (A -> B -> A), handing oscillating pairs to Pillar 3 joint scoring.
   * - Decides whether another fixpoint iteration (batch / neighbor convergence / coupled 2-slot joint) should run.
   */
  private processFixpointPassOnSegments(
    currentSegments: DecodedSegment[],
    currentRenderedText: string,
    session: OpenJevFixpointSession,
    rawOpenJevJson: unknown,
    leftContext: string,
    pageSummary: string
  ): {
    nextSegments: DecodedSegment[];
    nextRendered: ReturnType<typeof renderSegmentsWithSpans>;
    changed: boolean;
    hasMorePasses: boolean;
    schemaValid: boolean;
  } {
    const nextSegs = cloneSegments(currentSegments);
    const changedIds = new Set<string>();
    let schemaValid = false;

    if (session.phase === 'joint') {
      const jointParsed =
        rawOpenJevJson == null || !session.jointMetas?.length
          ? null
          : parseOpenJevJointPairResponse(
              rawOpenJevJson,
              session.req,
              session.jointMetas,
              this.settings.openjevMinConfidence
            );
      if (jointParsed) {
        schemaValid = true;
        const jointProbsObj: Record<string, Record<string, number>> = {};
        if (jointParsed.slotProbabilities) {
          for (const [segId, probs] of jointParsed.slotProbabilities.entries()) {
            const existingTel = session.telemetry.get(segId);
            const curSeg = nextSegs.find((s) => s.id === segId);
            const merged = curSeg
              ? mergeCandidateProbs(
                  curSeg.aiCandidateProbs ?? existingTel?.probabilities,
                  probs,
                  curSeg.alternatives,
                  true
                )
              : probs;
            if (existingTel && merged) {
              session.telemetry.set(segId, { ...existingTel, probabilities: merged });
            }
            if (merged) {
              jointProbsObj[segId] = merged;
            }
          }
        }
        for (const p of jointParsed.patches) {
          const seg = nextSegs.find((s) => s.id === p.segmentId);
          if (seg && !this.isSegUserPinned(seg) && seg.text !== p.newText && seg.alternatives.includes(p.newText)) {
            changedIds.add(seg.id);
          }
        }
        this.applySegmentPatchesToList(
          nextSegs,
          jointParsed.patches,
          jointParsed.confirmations,
          Object.keys(jointProbsObj).length > 0 ? jointProbsObj : undefined,
          true
        );
      }
    } else {
      const detailed =
        rawOpenJevJson == null
          ? null
          : parseOpenJevResponseDetailed(
              rawOpenJevJson,
              session.req,
              this.settings.openjevMinConfidence
            );
      const spanPatches =
        rawOpenJevJson == null
          ? null
          : parseOpenJevSpanResponse(
              rawOpenJevJson,
              session.req,
              this.settings.openjevMinConfidence
            );
      if (detailed || spanPatches) {
        schemaValid = true;
      }
      if (detailed) {
        const detailedProbsObj: Record<string, Record<string, number>> = {};
        for (const [segId, tel] of detailed.telemetry.entries()) {
          const existingTel = session.telemetry.get(segId);
          const curSeg = nextSegs.find((s) => s.id === segId);
          const mergedProbs = curSeg
            ? mergeCandidateProbs(existingTel?.probabilities, tel.probabilities, curSeg.alternatives)
            : tel.probabilities;
          session.telemetry.set(
            segId,
            mergedProbs ? { ...tel, probabilities: mergedProbs } : tel
          );
          if (mergedProbs) detailedProbsObj[segId] = mergedProbs;
        }
        for (const p of detailed.patches) {
          const seg = nextSegs.find((s) => s.id === p.segmentId);
          if (seg && !this.isSegUserPinned(seg) && seg.text !== p.newText && seg.alternatives.includes(p.newText)) {
            changedIds.add(seg.id);
          }
        }
        this.applySegmentPatchesToList(
          nextSegs,
          detailed.patches,
          detailed.confirmations,
          detailedProbsObj
        );
      }
      if (spanPatches && spanPatches.length > 0) {
        const spanRes = this.applySpanPatchesToSegments(nextSegs, spanPatches);
        if (spanRes.changed) {
          nextSegs.splice(0, nextSegs.length, ...spanRes.segments);
          // Mark replaced/merged segments so the follow-up neighbor pass re-evaluates their surroundings!
          for (const sp of spanPatches) {
            const merged = nextSegs[sp.startSegIndex];
            if (merged) changedIds.add(merged.id);
          }
        }
      }
    }

    const nextRendered = renderSegmentsWithSpans(nextSegs, this.settings.autoSpaceCjkLatin);
    const nextText = nextRendered.text;

    // 2-cycle oscillation guard (A -> B -> A): block reverting to an already-visited sentence state
    // and escalate the oscillating slot(s) to Pillar 3 coupled 2-slot joint scoring!
    if (nextText !== currentRenderedText && session.seenStates.has(nextText)) {
      for (const id of changedIds) {
        session.oscillatingIds.add(id);
      }
      session.lastChangedIds.clear();
      const canTryJoint =
        session.pendingBatches.length > 0 ||
        (!session.jointAttempted &&
          session.iteration < AndroidVoidInputEngine.MAX_FIXPOINT_FOLLOWUP_ITERS &&
          this.canBuildJointPairForSegments(currentSegments, leftContext, pageSummary, session));
      session.hasMorePasses = canTryJoint;
      return {
        nextSegments: currentSegments,
        nextRendered: renderSegmentsWithSpans(currentSegments, this.settings.autoSpaceCjkLatin),
        changed: false,
        hasMorePasses: canTryJoint,
        schemaValid,
      };
    }

    const actuallyChanged = nextText !== currentRenderedText;
    if (actuallyChanged) {
      session.seenStates.add(nextText);
      const idsToAdd =
        changedIds.size > 0
          ? changedIds
          : new Set(nextSegs.filter((s) => !this.isSegUserPinned(s)).map((s) => s.id));
      if (session.phase === 'batch') {
        for (const id of idsToAdd) session.lastChangedIds.add(id);
      } else {
        session.lastChangedIds = idsToAdd;
      }
    } else if (session.pendingBatches.length === 0 && session.phase !== 'batch') {
      session.lastChangedIds.clear();
    }

    // Decide if another pass should run:
    // 0. If remaining >16-slot batches exist on a long sentence -> always drain them first!
    // 1. If any segment flipped (across Pass 1 / batches / neighbor pass) and iterations remain -> neighbor convergence!
    // 2. Otherwise if Pillar 3 coupled 2-slot joint scoring hasn't run yet and coupled ambiguous pairs exist -> joint pass!
    let hasMorePasses = false;
    if (schemaValid) {
      if (session.pendingBatches.length > 0) {
        hasMorePasses = true;
      } else if (session.iteration < AndroidVoidInputEngine.MAX_FIXPOINT_FOLLOWUP_ITERS) {
        if ((actuallyChanged || session.lastChangedIds.size > 0) && nextSegs.length > 1) {
          const hasUnlockedNeighbor = nextSegs.some(
            (s) =>
              !this.isSegUserPinned(s) &&
              s.lang !== 'punct' &&
              s.lang !== 'raw' &&
              !session.lastChangedIds.has(s.id)
          );
          if (hasUnlockedNeighbor) {
            hasMorePasses = true;
          }
        }
        if (
          !hasMorePasses &&
          !session.jointAttempted &&
          this.canBuildJointPairForSegments(nextSegs, leftContext, pageSummary, session)
        ) {
          hasMorePasses = true;
        }
      }
    }
    session.hasMorePasses = hasMorePasses;

    return {
      nextSegments: schemaValid ? nextSegs : currentSegments,
      nextRendered: actuallyChanged
        ? nextRendered
        : renderSegmentsWithSpans(currentSegments, this.settings.autoSpaceCjkLatin),
      changed: actuallyChanged,
      hasMorePasses,
      schemaValid,
    };
  }

  private canBuildJointPairForSegments(
    segments: DecodedSegment[],
    leftContext: string,
    pageSummary: string,
    session: OpenJevFixpointSession
  ): boolean {
    if (segments.length < 2) return false;
    const req = this.buildRescoreRequestFromSegments(
      segments,
      leftContext,
      pageSummary,
      session.model,
      true
    );
    if (!req) return false;
    return (
      buildOpenJevJointPairRequest(
        req,
        session.model,
        session.telemetry,
        session.oscillatingIds
      ) != null
    );
  }

  /**
   * Build the next OpenJev `/v1/systemone` payload in an active fixpoint session:
   * - Path 0: Drain remaining >16-slot batches on long sentences using freshly updated segments
   * - Path A: Neighbor convergence pass (distance <= 2 around recently flipped slots + any new spans)
   * - Path B: Pillar 3 coupled adjacent 2-slot joint scoring for local-optimum / oscillating pairs
   */
  private buildNextFixpointBody(
    segments: DecodedSegment[],
    leftContext: string,
    pageSummary: string,
    model: string,
    session: OpenJevFixpointSession
  ): Record<string, unknown> | null {
    if (!session.hasMorePasses || segments.length === 0) {
      session.hasMorePasses = false;
      return null;
    }

    // Path 0: Drain remaining >16-slot batches on long sentences without consuming convergence budget!
    while (session.pendingBatches.length > 0) {
      const rawBatch = session.pendingBatches.shift()!;
      const batchReq = this.buildRescoreRequestFromSegments(
        segments,
        leftContext,
        pageSummary,
        model,
        Boolean(session.req.stabilizeMode)
      );
      if (!batchReq) break;
      const wantedIds = new Set(rawBatch.map((s) => s.seg.id));
      const targetIndexSet = new Set<number>();
      for (let i = 0; i < batchReq.segments.length; i++) {
        if (wantedIds.has(batchReq.segments[i].id)) {
          targetIndexSet.add(i);
        }
      }
      if (targetIndexSet.size === 0) continue;
      const resolvedSlots = getOpenJevTargetSlots(batchReq, true, {
        ignoreSettled: Boolean(batchReq.stabilizeMode),
        targetIndexSet,
        maxSlots: Number.POSITIVE_INFINITY,
      });
      if (resolvedSlots.length === 0) continue;
      const slotBody = buildOpenJevRequestForSlots(batchReq, model, resolvedSlots);
      if (slotBody) {
        session.req = batchReq;
        session.model = model;
        session.phase = 'batch';
        session.jointMetas = undefined;
        session.hasMorePasses = false;
        return slotBody as unknown as Record<string, unknown>;
      }
    }

    if (session.iteration >= AndroidVoidInputEngine.MAX_FIXPOINT_FOLLOWUP_ITERS) {
      session.hasMorePasses = false;
      return null;
    }

    const req = this.buildRescoreRequestFromSegments(
      segments,
      leftContext,
      pageSummary,
      model,
      true,
      session.req.trailingContext ?? ''
    );
    if (!req) {
      session.hasMorePasses = false;
      return null;
    }

    // Path A: Focused neighbor convergence after previous pass changed >= 1 segment
    if (session.lastChangedIds.size > 0) {
      const changedIndices: number[] = [];
      for (let i = 0; i < req.segments.length; i++) {
        if (session.lastChangedIds.has(req.segments[i].id)) {
          changedIndices.push(i);
        }
      }
      const allSlots = getOpenJevTargetSlots(req, true, {
        ignoreSettled: true,
        maxSlots: Number.POSITIVE_INFINITY,
      });
      const neighborSlots =
        changedIndices.length > 0
          ? allSlots.filter(({ seg, index }) => {
              if (session.lastChangedIds.has(seg.id)) return false;
              const minDist = Math.min(...changedIndices.map((ci) => Math.abs(index - ci)));
              return minDist <= 2;
            })
          : allSlots;

      const slotBody =
        neighborSlots.length > 0 ? buildOpenJevRequestForSlots(req, model, neighborSlots) : null;
      const scopedSpanCandidates =
        changedIndices.length > 0 && (req.spanCandidates?.length ?? 0) > 0
          ? req.spanCandidates!.filter((sp) =>
              changedIndices.some(
                (ci) => sp.endSegIndex >= ci - 1 && sp.startSegIndex <= ci + 1
              )
            )
          : req.spanCandidates;
      const spanBody =
        (scopedSpanCandidates?.length ?? 0) > 0
          ? buildOpenJevSpanRequest({ ...req, spanCandidates: scopedSpanCandidates }, model)
          : null;

      if (slotBody || spanBody) {
        const base = (slotBody ?? spanBody)!;
        const mergedQuestions: Record<string, unknown> = {};
        if (spanBody) {
          for (const [k, v] of Object.entries(spanBody.questions)) {
            mergedQuestions[k] = v;
          }
        }
        if (slotBody) {
          for (const [k, v] of Object.entries(slotBody.questions)) {
            mergedQuestions[k] = v;
          }
        }
        session.req = req;
        session.model = model;
        session.phase = 'neighbor';
        session.jointMetas = undefined;
        session.iteration += 1;
        session.hasMorePasses = false;
        session.lastChangedIds.clear();
        return {
          ...base,
          questions: mergedQuestions,
        };
      }
      session.lastChangedIds.clear();
    }

    // Path B: Pillar 3 coupled adjacent 2-slot joint scoring
    if (!session.jointAttempted) {
      session.jointAttempted = true;
      const jointBuilt = buildOpenJevJointPairRequest(
        req,
        model,
        session.telemetry,
        session.oscillatingIds
      );
      if (jointBuilt) {
        session.req = req;
        session.model = model;
        session.phase = 'joint';
        session.jointMetas = jointBuilt.pairMetas;
        session.iteration += 1;
        session.hasMorePasses = false;
        return jointBuilt.payload as unknown as Record<string, unknown>;
      }
    }

    session.hasMorePasses = false;
    return null;
  }

  buildOpenJevScoreRequest(
    leftContext: string,
    pageSummary = this.settings.pageSummary || 'Android',
    model = this.settings.openjevModel || 'qwen3-0.6b-q4',
    trailingContext = ''
  ): { revision: number; body: Record<string, unknown> } | null {
    const c = this.clause;
    if (!c || c.segments.length === 0) return null;
    this.lastLeftContext = leftContext;

    const req = this.buildRescoreRequest(leftContext, pageSummary, model, trailingContext);
    if (!req) return null;

    const built = this.buildMergedOpenJevBody(req, model);
    if (!built) return null;
    this.lastRescoreReq = req;
    const baseText = c.trailingSpace ? c.renderedText.trimEnd() : c.renderedText;
    this.liveFixpointSession = this.createFixpointSession(
      req,
      model,
      baseText,
      built.pendingBatches
    );
    return { revision: c.revision, body: built.body };
  }

  buildNextOpenJevScoreRequest(
    expectedRevision: number,
    leftContext: string,
    pageSummary = this.settings.pageSummary || 'Android',
    model = this.settings.openjevModel || 'qwen3-0.6b-q4',
    trailingContext?: string
  ): { revision: number; body: Record<string, unknown> } | null {
    const c = this.clause;
    const session = this.liveFixpointSession;
    if (!c || !session || c.revision !== expectedRevision) return null;
    this.lastLeftContext = leftContext;
    if (trailingContext !== undefined) {
      const cleanTrailing = this.sanitizeTrailingContext(trailingContext);
      const effectiveTrailing =
        c.trailingSpace && cleanTrailing && !/^\s/.test(cleanTrailing)
          ? ` ${cleanTrailing}`
          : cleanTrailing;
      session.req = {
        ...session.req,
        ...(effectiveTrailing ? { trailingContext: effectiveTrailing } : { trailingContext: undefined }),
      };
    }

    const body = this.buildNextFixpointBody(c.segments, leftContext, pageSummary, model, session);
    if (!body) return null;
    this.lastRescoreReq = session.req;
    return { revision: c.revision, body };
  }

  applyOpenJevScoreResponse(
    expectedRevision: number,
    rawOpenJevJson: unknown
  ): AndroidEngineSnapshot | null {
    const c = this.clause;
    if (!c || !this.lastRescoreReq || c.revision !== expectedRevision) {
      return null;
    }

    const baseText = c.trailingSpace ? c.renderedText.trimEnd() : c.renderedText;
    const session =
      this.liveFixpointSession ??
      this.createFixpointSession(
        this.lastRescoreReq,
        this.settings.openjevModel || 'qwen3-0.6b-q4',
        baseText
      );
    this.liveFixpointSession = session;

    const result = this.processFixpointPassOnSegments(
      c.segments,
      baseText,
      session,
      rawOpenJevJson,
      session.req.leftContext,
      session.req.pageSummary
    );

    if (!result.schemaValid) {
      // OpenJev failed/timed out or returned invalid schema on Pass 1 -> instant 0-MB heuristic fallback!
      session.hasMorePasses = false;
      if (session.iteration === 0) {
        this.applyHeuristicOffline(
          this.lastRescoreReq.leftContext,
          this.lastRescoreReq.pageSummary,
          this.lastRescoreReq.trailingContext ?? this.lastTrailingContext
        );
      }
      return this.buildSnapshot(true, undefined, undefined, undefined, false);
    }

    // Always retain updated AI confirmation metadata on segments & persist into `aiOverrides`
    // so subsequent keystrokes NEVER wipe earlier OpenJev heals or re-score settled prefixes!
    c.segments = result.nextSegments;
    if (result.changed) {
      c.spans = result.nextRendered.spans;
      c.renderedText = c.trailingSpace
        ? `${result.nextRendered.text} `
        : result.nextRendered.text;
    }
    this.persistClauseAiOverrides(c);

    return this.buildSnapshot(true, undefined, undefined, undefined, result.hasMorePasses);
  }

  private resolveCommittedTrailingContext(
    rec: CommittedClauseRecord,
    explicitTrailing = '',
    currentTextBeforeCursor?: string,
    currentTextAfterCursor?: string
  ): string {
    const direct = this.sanitizeTrailingContext(explicitTrailing);
    if (direct) return direct;

    if (currentTextBeforeCursor !== undefined || currentTextAfterCursor !== undefined) {
      const before = (currentTextBeforeCursor ?? '').replace(/\u00A0/g, ' ');
      const after = (currentTextAfterCursor ?? '').replace(/\u00A0/g, ' ');
      const oldRendered = rec.renderedText;
      const expectedTail = `${oldRendered}${rec.trailingSuffix}`;
      if (expectedTail && before.endsWith(expectedTail)) {
        const cleanAfter = this.sanitizeTrailingContext(after);
        return cleanAfter && rec.trailingSuffix
          ? this.sanitizeTrailingContext(`${rec.trailingSuffix}${cleanAfter}`)
          : cleanAfter;
      }
      if (oldRendered.length >= 2 || after.startsWith(rec.trailingSuffix || '')) {
        for (let split = oldRendered.length; split >= 0; split--) {
          const bp = oldRendered.slice(0, split);
          const ap = oldRendered.slice(split);
          if (bp.length > 0 && !before.endsWith(bp)) continue;
          if (ap.length > 0 && !after.startsWith(ap)) continue;
          if (split === 0 && rec.leftContext.length > 0) {
            const ctxTail = rec.leftContext.slice(-Math.min(4, rec.leftContext.length));
            if (!before.endsWith(ctxTail)) continue;
          }
          const tailAfterRecord = after.slice(ap.length);
          const strippedSuffix =
            rec.trailingSuffix && tailAfterRecord.startsWith(rec.trailingSuffix)
              ? tailAfterRecord.slice(rec.trailingSuffix.length)
              : tailAfterRecord;
          return this.sanitizeTrailingContext(
            rec.trailingSuffix ? `${rec.trailingSuffix}${strippedSuffix}` : strippedSuffix
          );
        }
      }
      if (expectedTail.length >= 2) {
        const idx = before.lastIndexOf(expectedTail);
        if (idx >= 0 && before.length - (idx + expectedTail.length) <= 140) {
          const between = before.slice(idx + expectedTail.length);
          return this.sanitizeTrailingContext(`${rec.trailingSuffix}${between}${after}`);
        }
      }
    }

    return this.sanitizeTrailingContext(rec.trailingContext ?? '');
  }

  private propagateAdjacentCommittedClauses(
    sourceRec: CommittedClauseRecord,
    fromUserEdit: boolean,
    preEditSourceText?: string
  ): number[] {
    const srcIdx = this.committedHistory.indexOf(sourceRec);
    if (srcIdx < 0) return [];

    const SENTENCE_STOP_RE = /[.。!！?？\n]/;
    const neighborEntries: Array<{ idx: number; gapFromSource: string }> = [];

    // Scan up to 2 clauses LEFT (stop immediately when non-adjacent in leftContext or at sentence stop)
    let prevCursor = sourceRec;
    let accumGapLeft = '';
    for (let i = srcIdx - 1, visited = 0; i >= 0 && visited < 2; i--) {
      if (/[.。!！?？\n]\s*$/.test(prevCursor.leftContext)) {
        break;
      }
      const adj = this.committedHistory[i];
      if (
        !adj.renderedText ||
        SENTENCE_STOP_RE.test(adj.trailingSuffix) ||
        SENTENCE_STOP_RE.test(adj.renderedText)
      ) {
        break;
      }
      const lc = prevCursor.leftContext;
      const adjInLc = lc.lastIndexOf(adj.renderedText);
      if (adjInLc < 0) {
        break;
      }
      const gapAfterAdj = lc.slice(adjInLc + adj.renderedText.length);
      if (SENTENCE_STOP_RE.test(gapAfterAdj)) {
        break;
      }
      if (adj.leftContext.length >= 2 && adjInLc >= 2) {
        const cmpLen = Math.min(8, adjInLc, adj.leftContext.length);
        if (cmpLen >= 2 && lc.slice(adjInLc - cmpLen, adjInLc) !== adj.leftContext.slice(-cmpLen)) {
          break;
        }
      }
      const nextAccum =
        i === srcIdx - 1
          ? gapAfterAdj
          : `${gapAfterAdj}${prevCursor.renderedText}${accumGapLeft}`;
      neighborEntries.push({ idx: i, gapFromSource: nextAccum });
      accumGapLeft = nextAccum;
      prevCursor = adj;
      if (adj.segments.some((s) => s.lang !== 'punct')) {
        visited += 1;
      }
    }

    // Scan up to 2 clauses RIGHT (verify adjacency against leftContext / trailingContext!)
    let nextPrev = sourceRec;
    let accumPrefixRight = `${sourceRec.leftContext}${sourceRec.renderedText}`;
    for (let i = srcIdx + 1, visited = 0; i < this.committedHistory.length && visited < 2; i++) {
      if (
        SENTENCE_STOP_RE.test(nextPrev.trailingSuffix) ||
        SENTENCE_STOP_RE.test(nextPrev.renderedText)
      ) {
        break;
      }
      const adj = this.committedHistory[i];
      if (!adj.renderedText) break;

      const prevNeedles =
        nextPrev === sourceRec && preEditSourceText && preEditSourceText !== nextPrev.renderedText
          ? [nextPrev.renderedText, preEditSourceText]
          : [nextPrev.renderedText];

      let matchedGap: string | null = null;
      if (nextPrev.trailingContext) {
        const adjInTrailing = nextPrev.trailingContext.indexOf(adj.renderedText);
        if (adjInTrailing >= 0) {
          const gap = nextPrev.trailingContext.slice(0, adjInTrailing);
          if (SENTENCE_STOP_RE.test(gap)) {
            break;
          }
          matchedGap = gap;
        }
      }

      let adjLcMatched = false;
      for (const needle of prevNeedles) {
        if (!needle) continue;
        const prevInAdjLc = adj.leftContext.lastIndexOf(needle);
        if (prevInAdjLc >= 0) {
          if (needle.length === 1 && nextPrev.leftContext.length >= 2 && prevInAdjLc >= 2) {
            const cmpLen = Math.min(8, prevInAdjLc, nextPrev.leftContext.length);
            if (
              cmpLen >= 2 &&
              adj.leftContext.slice(prevInAdjLc - cmpLen, prevInAdjLc) !==
                nextPrev.leftContext.slice(-cmpLen)
            ) {
              continue;
            }
          }
          const gapInLc = adj.leftContext.slice(prevInAdjLc + needle.length);
          if (SENTENCE_STOP_RE.test(gapInLc)) {
            adjLcMatched = false;
            matchedGap = null;
            break;
          }
          if (matchedGap === null) {
            matchedGap = gapInLc;
          }
          adjLcMatched = true;
          break;
        }
      }

      if (matchedGap === null && !adjLcMatched) {
        break;
      }
      if (nextPrev.trailingContext && matchedGap === null && SENTENCE_STOP_RE.test(nextPrev.trailingContext)) {
        break;
      }

      const gapToAdj = matchedGap ?? nextPrev.trailingSuffix;
      accumPrefixRight = `${accumPrefixRight}${gapToAdj}`;
      neighborEntries.push({ idx: i, gapFromSource: accumPrefixRight });
      accumPrefixRight = `${accumPrefixRight}${adj.renderedText}`;
      nextPrev = adj;

      if (adj.segments.some((s) => s.lang !== 'punct')) {
        visited += 1;
      }
      if (SENTENCE_STOP_RE.test(adj.renderedText) || SENTENCE_STOP_RE.test(adj.trailingSuffix)) {
        break;
      }
    }

    const extraIds: number[] = [];
    for (const entry of neighborEntries) {
      const idx = entry.idx;
      const adj = this.committedHistory[idx];
      if (!adj || adj.segments.length === 0) continue;

      if (idx < srcIdx) {
        const trailing = `${entry.gapFromSource}${sourceRec.renderedText}${sourceRec.trailingSuffix}${sourceRec.trailingContext ?? ''}`;
        const cleanT = this.sanitizeTrailingContext(trailing);
        adj.trailingContext = cleanT || undefined;
      } else {
        adj.leftContext = snapPrefixForKvCache(entry.gapFromSource, 240, 120);
      }

      if (fromUserEdit) {
        for (const seg of adj.segments) {
          if (this.isSegUserPinned(seg)) continue;
          seg.aiResolved = false;
        }
      }
      this.resetUnlockedAiStateForRescore(adj.segments);
      adj.fixpointSession = null;
      adj.lastOpenJevReq = null;
      adj.isPropagationTarget = true;

      if (this.settings.openjevEnabled && this.hasOpenJevTargetsForSegments(adj.segments, true)) {
        extraIds.push(adj.id);
      }
    }
    return extraIds;
  }

  /**
   * Build an OpenJev `/v1/systemone` request for a recently committed clause (e.g. right after
   * punctuation `,` / `。`, Space committed Chinese, or Honeycomb candidate selection).
   */
  buildOpenJevScoreRequestForCommitted(
    historyId: number,
    pageSummary = this.settings.pageSummary || 'Android',
    model = this.settings.openjevModel || 'qwen3-0.6b-q4',
    trailingContext = '',
    currentTextBeforeCursor?: string,
    currentTextAfterCursor?: string
  ): { historyId: number; body: Record<string, unknown> } | null {
    const rec = this.committedHistory.find((r) => r.id === historyId);
    if (!rec || rec.segments.length === 0) return null;

    const effectiveTrailing = this.resolveCommittedTrailingContext(
      rec,
      trailingContext,
      currentTextBeforeCursor,
      currentTextAfterCursor
    );
    if (effectiveTrailing) {
      rec.trailingContext = effectiveTrailing;
    }

    const req = this.buildRescoreRequestFromSegments(
      rec.segments,
      rec.leftContext,
      pageSummary,
      model,
      true,
      effectiveTrailing
    );
    if (!req) return null;

    const built = this.buildMergedOpenJevBody(req, model);
    if (!built) return null;
    rec.lastOpenJevReq = req;
    rec.fixpointSession = this.createFixpointSession(
      req,
      model,
      rec.renderedText,
      built.pendingBatches
    );
    return { historyId: rec.id, body: built.body };
  }

  buildNextOpenJevScoreRequestForCommitted(
    historyId: number,
    pageSummary = this.settings.pageSummary || 'Android',
    model = this.settings.openjevModel || 'qwen3-0.6b-q4',
    trailingContext?: string,
    currentTextBeforeCursor?: string,
    currentTextAfterCursor?: string
  ): { historyId: number; body: Record<string, unknown> } | null {
    const rec = this.committedHistory.find((r) => r.id === historyId);
    const session = rec?.fixpointSession;
    if (!rec || !session || rec.segments.length === 0) return null;
    if (
      trailingContext !== undefined ||
      currentTextBeforeCursor !== undefined ||
      currentTextAfterCursor !== undefined
    ) {
      const resolved =
        currentTextBeforeCursor !== undefined || currentTextAfterCursor !== undefined
          ? this.resolveCommittedTrailingContext(
              rec,
              trailingContext ?? '',
              currentTextBeforeCursor,
              currentTextAfterCursor
            )
          : this.sanitizeTrailingContext(trailingContext ?? '');
      rec.trailingContext = resolved || undefined;
      session.req = {
        ...session.req,
        ...(resolved ? { trailingContext: resolved } : { trailingContext: undefined }),
      };
    }

    const body = this.buildNextFixpointBody(
      rec.segments,
      rec.leftContext,
      pageSummary,
      model,
      session
    );
    if (!body) return null;
    rec.lastOpenJevReq = session.req;
    return { historyId: rec.id, body };
  }

  /**
   * Map a UTF-16 caret offset inside `oldText` (described by `oldSegs`/`oldSpans`) to its logical
   * position in `newText` (described by `newSegs`/`newSpans`), keeping the caret anchored right
   * beside the same segment (e.g. right after a `userLocked` char the user just edited!).
   */
  private mapCaretOffsetAcrossSegments(
    oldOffset: number,
    oldText: string,
    oldSegs: DecodedSegment[],
    oldSpans: RenderedSpan[],
    newText: string,
    newSegs: DecodedSegment[],
    newSpans: RenderedSpan[]
  ): number {
    if (oldOffset <= 0) return 0;
    if (oldOffset >= oldText.length) return newText.length;

    // 1. Exact segment-end match (most common: caret sits right after edited segment)
    for (let i = 0; i < oldSpans.length && i < oldSegs.length; i++) {
      if (oldSpans[i].end === oldOffset) {
        const nextIdx = newSegs.findIndex((s) => s.id === oldSegs[i].id);
        if (nextIdx >= 0 && newSpans[nextIdx]) {
          return newSpans[nextIdx].end;
        }
      }
    }
    // 2. Exact segment-start match
    for (let i = 0; i < oldSpans.length && i < oldSegs.length; i++) {
      if (oldSpans[i].start === oldOffset) {
        const nextIdx = newSegs.findIndex((s) => s.id === oldSegs[i].id);
        if (nextIdx >= 0 && newSpans[nextIdx]) {
          return newSpans[nextIdx].start;
        }
      }
    }
    // 3. Inside a segment
    for (let i = 0; i < oldSpans.length && i < oldSegs.length; i++) {
      const sp = oldSpans[i];
      if (oldOffset > sp.start && oldOffset < sp.end) {
        const nextIdx = newSegs.findIndex((s) => s.id === oldSegs[i].id);
        if (nextIdx >= 0 && newSpans[nextIdx]) {
          const rel = oldOffset - sp.start;
          return Math.min(newSpans[nextIdx].start + rel, newSpans[nextIdx].end);
        }
      }
    }
    return Math.max(0, Math.min(oldOffset, newText.length));
  }

  /**
   * Apply a post-commit or post-selection OpenJev response to committed record `historyId`.
   * Verifies exact surrounding host text (at tail OR straddling the caret mid-clause) so it
   * achieves 0% corruption and preserves the user's cursor position in place.
   */
  applyOpenJevResponseForCommitted(
    historyId: number,
    rawOpenJevJson: unknown,
    currentTextBeforeCursor: string,
    currentTextAfterCursor = ''
  ): AndroidEngineSnapshot | null {
    const rec = this.committedHistory.find((r) => r.id === historyId);
    if (!rec || !rec.lastOpenJevReq) return null;
    const req = rec.lastOpenJevReq;
    rec.lastOpenJevReq = null;

    const oldRendered = rec.renderedText;
    if (!oldRendered) return null;

    // Locate `rec.renderedText` around the cursor:
    // Priority 1: Classic end-of-clause tail match (`oldRendered + trailingSuffix` right before cursor).
    // Priority 2: Mid-clause straddle match (cursor sits inside/around `oldRendered`, e.g. right after
    //             the user corrected a mid-sentence character via Honeycomb!).
    // Priority 3: Recent back-patch match (clause sits up to 140 chars before cursor because the user
    //             kept typing a new word/English/clause like "jev 重评估。" while OpenJev was scoring!).
    const expectedTail = `${oldRendered}${rec.trailingSuffix}`;
    let matchedSplitPos = -1;
    let includesSuffix = false;
    let trailingAfterMatch = '';

    if (expectedTail && currentTextBeforeCursor.endsWith(expectedTail)) {
      matchedSplitPos = oldRendered.length;
      includesSuffix = true;
    } else if (oldRendered.length >= 2 || currentTextAfterCursor.startsWith(rec.trailingSuffix || '')) {
      for (let split = oldRendered.length; split >= 0; split--) {
        const beforePart = oldRendered.slice(0, split);
        const afterPart = oldRendered.slice(split);
        if (beforePart.length > 0 && !currentTextBeforeCursor.endsWith(beforePart)) continue;
        if (afterPart.length > 0 && !currentTextAfterCursor.startsWith(afterPart)) continue;
        // Require non-trivial anchor if caret sits at exact start of a very short clause
        if (split === 0 && rec.leftContext.length > 0) {
          const ctxTail = rec.leftContext.slice(-Math.min(4, rec.leftContext.length));
          if (!currentTextBeforeCursor.endsWith(ctxTail)) continue;
        }
        matchedSplitPos = split;
        includesSuffix = false;
        break;
      }
    }

    if (matchedSplitPos < 0 && expectedTail.length >= 2) {
      const foundIdx = currentTextBeforeCursor.lastIndexOf(expectedTail);
      const maxTrailing = 140;
      if (
        foundIdx >= 0 &&
        currentTextBeforeCursor.length - (foundIdx + expectedTail.length) <= maxTrailing
      ) {
        let anchorOk = true;
        if (expectedTail.length <= 3 && rec.leftContext.length > 0) {
          const ctxTail = rec.leftContext.slice(-Math.min(3, rec.leftContext.length));
          anchorOk = currentTextBeforeCursor.slice(0, foundIdx).endsWith(ctxTail);
        }
        if (anchorOk) {
          matchedSplitPos = oldRendered.length;
          includesSuffix = true;
          trailingAfterMatch = currentTextBeforeCursor.slice(foundIdx + expectedTail.length);
        }
      }
    }

    if (matchedSplitPos < 0) {
      if (rec.fixpointSession) rec.fixpointSession.hasMorePasses = false;
      return null;
    }

    const propagateHealedLeftContext = (nextText: string): void => {
      if (nextText === oldRendered || oldRendered.length < 2) return;
      const recIdx = this.committedHistory.indexOf(rec);
      if (recIdx < 0) return;
      for (let j = recIdx + 1; j < this.committedHistory.length; j++) {
        const later = this.committedHistory[j];
        const pos = later.leftContext.lastIndexOf(oldRendered);
        if (pos >= 0) {
          later.leftContext =
            later.leftContext.slice(0, pos) +
            nextText +
            later.leftContext.slice(pos + oldRendered.length);
        }
      }
    };

    const session =
      rec.fixpointSession ??
      this.createFixpointSession(
        req,
        this.settings.openjevModel || 'qwen3-0.6b-q4',
        oldRendered
      );
    rec.fixpointSession = session;

    const result = this.processFixpointPassOnSegments(
      rec.segments,
      oldRendered,
      session,
      rawOpenJevJson,
      rec.leftContext,
      req.pageSummary
    );

    if (!result.schemaValid && session.iteration === 0) {
      // Heuristic fallback when OpenJev failed/timed out on Pass 1
      const heurPatches = rescoreHeuristically(req, { englishLexicon: this.lexicon?.english });
      if (heurPatches.length > 0) {
        const heurSegs = cloneSegments(rec.segments);
        if (this.applySegmentPatchesToList(heurSegs, heurPatches)) {
          const heurRendered = renderSegmentsWithSpans(heurSegs, this.settings.autoSpaceCjkLatin);
          if (heurRendered.text !== oldRendered) {
            const oldSegsSnapshot = rec.segments;
            const oldSpansSnapshot = rec.spans;
            rec.segments = heurSegs;
            rec.spans = heurRendered.spans;
            rec.renderedText = heurRendered.text;
            propagateHealedLeftContext(heurRendered.text);
            const heurExtraIds = !rec.isPropagationTarget
              ? this.propagateAdjacentCommittedClauses(rec, false)
              : undefined;
            const edit = this.buildCommittedDiffEdit(
              oldRendered,
              heurRendered.text,
              rec.trailingSuffix,
              matchedSplitPos,
              includesSuffix,
              oldSegsSnapshot,
              oldSpansSnapshot,
              heurSegs,
              heurRendered.spans,
              trailingAfterMatch
            );
            return edit
              ? this.buildSnapshot(true, undefined, edit, undefined, false, heurExtraIds)
              : null;
          }
        }
      }
      return null;
    }

    if (!result.changed) {
      if (result.schemaValid) {
        rec.segments = result.nextSegments;
      }
      // No visual change on this pass — still signal `hasMorePasses = true` if more batches or Pillar 3 joint pass are queued!
      return result.hasMorePasses
        ? this.buildSnapshot(true, undefined, undefined, undefined, true)
        : null;
    }

    const oldSegsSnapshot = rec.segments;
    const oldSpansSnapshot = rec.spans;
    rec.segments = result.nextSegments;
    rec.spans = result.nextRendered.spans;
    rec.renderedText = result.nextRendered.text;
    propagateHealedLeftContext(result.nextRendered.text);
    const extraIds = !rec.isPropagationTarget
      ? this.propagateAdjacentCommittedClauses(rec, false)
      : undefined;

    const edit = this.buildCommittedDiffEdit(
      oldRendered,
      result.nextRendered.text,
      rec.trailingSuffix,
      matchedSplitPos,
      includesSuffix,
      oldSegsSnapshot,
      oldSpansSnapshot,
      result.nextSegments,
      result.nextRendered.spans,
      trailingAfterMatch
    );
    if (!edit) {
      return result.hasMorePasses || (extraIds && extraIds.length > 0)
        ? this.buildSnapshot(
            true,
            undefined,
            undefined,
            undefined,
            result.hasMorePasses,
            extraIds
          )
        : null;
    }

    return this.buildSnapshot(true, undefined, edit, undefined, result.hasMorePasses, extraIds);
  }

  private buildCommittedDiffEdit(
    oldRendered: string,
    nextRenderedText: string,
    trailingSuffix: string,
    matchedSplitPos: number,
    includesSuffix: boolean,
    oldSegsSnapshot: DecodedSegment[],
    oldSpansSnapshot: RenderedSpan[],
    nextSegs: DecodedSegment[],
    nextSpans: RenderedSpan[],
    trailingAfterMatch = ''
  ): AndroidCommittedEdit | null {
    if (includesSuffix) {
      const expectedTail = `${oldRendered}${trailingSuffix}`;
      const nextTail = `${nextRenderedText}${trailingSuffix}`;
      if (nextTail === expectedTail) return null;
      let commonLead = 0;
      const maxLead = Math.min(expectedTail.length, nextTail.length);
      while (commonLead < maxLead && expectedTail[commonLead] === nextTail[commonLead]) {
        commonLead++;
      }
      const oldSpan = `${expectedTail.slice(commonLead)}${trailingAfterMatch}`;
      const newSpan = `${nextTail.slice(commonLead)}${trailingAfterMatch}`;
      if (oldSpan === newSpan) return null;
      return {
        deleteBefore: oldSpan.length,
        deleteAfter: 0,
        insertText: newSpan,
      };
    }

    const nextSplitPos = this.mapCaretOffsetAcrossSegments(
      matchedSplitPos,
      oldRendered,
      oldSegsSnapshot,
      oldSpansSnapshot,
      nextRenderedText,
      nextSegs,
      nextSpans
    );
    const oldLeft = oldRendered.slice(0, matchedSplitPos);
    const oldRight = oldRendered.slice(matchedSplitPos);
    const newLeft = nextRenderedText.slice(0, nextSplitPos);
    const newRight = nextRenderedText.slice(nextSplitPos);

    let leftCommon = 0;
    const maxLeftCommon = Math.min(oldLeft.length, newLeft.length);
    while (leftCommon < maxLeftCommon && oldLeft[leftCommon] === newLeft[leftCommon]) {
      leftCommon++;
    }

    let rightCommon = 0;
    const maxRightCommon = Math.min(oldRight.length, newRight.length);
    while (
      rightCommon < maxRightCommon &&
      oldRight[oldRight.length - 1 - rightCommon] === newRight[newRight.length - 1 - rightCommon]
    ) {
      rightCommon++;
    }

    const deleteBefore = oldLeft.length - leftCommon;
    const insertText = newLeft.slice(leftCommon);
    const deleteAfter = oldRight.length - rightCommon;
    const insertAfterText = newRight.slice(0, newRight.length - rightCommon);

    if (deleteBefore === 0 && deleteAfter === 0 && !insertText && !insertAfterText) {
      return null;
    }

    return {
      deleteBefore,
      deleteAfter,
      insertText,
      ...(insertAfterText ? { insertAfterText } : {}),
    };
  }

  /**
   * Force-reinterpret a user-selected span strictly as Chinese (`'zh'`) or English (`'en'`).
   *
   * Recovery strategy:
   * 1. Scan active composing segments and `committedHistory` (most recent first) to recover the
   *    EXACT verbatim typed keystrokes (`seg.raw`) for the selected text whenever available.
   * 2. For `'en'`: output recovered verbatim raw keystrokes (with canonical lexicon casing when
   *    appropriate) and teach `UserLexicon` so future typing remembers the word; fall back to
   *    scheme-aware reverse conversion (`recoverEnglishFromChineseText`) for older/pasted text.
   * 3. For `'zh'`: force-decode the recovered raw keystrokes (or selected ASCII/mixed text)
   *    strictly through the Chinese Viterbi/Bigram decoder (`forceDecodeChineseText`), bypassing
   *    English competition and OOV protection.
   */
  forceReinterpretSelection(
    selectedText: string,
    mode: 'zh' | 'en',
    leftContext = ''
  ): { text: string; changed: boolean; userLexiconDirty: boolean; correctionLogEntry?: string } {
    const decoder = this.decoder;
    if (!selectedText || !decoder) {
      return { text: selectedText, changed: false, userLexiconDirty: false };
    }

    const findVerbatimRawInSegments = (segments: DecodedSegment[]): string | null => {
      if (segments.length === 0) return null;
      const rendered = renderSegmentsWithSpans(segments, this.settings.autoSpaceCjkLatin);
      const matchIdx = rendered.text.lastIndexOf(selectedText);
      if (matchIdx < 0) return null;
      const matchEnd = matchIdx + selectedText.length;

      let rawBuf = '';
      let matchedAny = false;
      for (let i = 0; i < rendered.spans.length; i++) {
        const sp = rendered.spans[i];
        const seg = segments[i];
        if (!seg) continue;
        if (sp.end <= matchIdx || sp.start >= matchEnd) continue;
        matchedAny = true;
        if (sp.start >= matchIdx && sp.end <= matchEnd) {
          if (rawBuf.length > 0 && seg.spaceBefore) {
            rawBuf += ' ';
          }
          rawBuf += seg.raw;
        } else {
          // Partial overlap inside a multi-char Chinese phrase segment: slice matching syllables
          const overlapStart = Math.max(0, matchIdx - sp.start);
          const overlapEnd = Math.min(seg.text.length, matchEnd - sp.start);
          const textChars = Array.from(seg.text);
          if (
            seg.lang === 'zh' &&
            !decoder.getPinyinScheme().includes('quanpin') &&
            seg.raw.length === textChars.length * 2
          ) {
            rawBuf += seg.raw.slice(overlapStart * 2, overlapEnd * 2);
          } else {
            rawBuf += seg.text.slice(overlapStart, overlapEnd);
          }
        }
      }
      return matchedAny && rawBuf.length > 0 ? rawBuf : null;
    };

    let recoveredRaw: string | null = findVerbatimRawInSegments(this.clause?.segments ?? []);
    if (!recoveredRaw) {
      for (let h = this.committedHistory.length - 1; h >= 0; h--) {
        const rec = this.committedHistory[h];
        const found = findVerbatimRawInSegments(rec.segments);
        if (found) {
          recoveredRaw = found;
          break;
        }
      }
    }

    let userLexiconDirty = false;
    let outText: string;

    if (mode === 'en') {
      if (recoveredRaw) {
        const trimmedRaw = recoveredRaw.trim();
        const lex = decoder.getLexiconData();
        const canonical =
          /^[a-z]+$/.test(trimmedRaw) && lex.english[trimmedRaw]
            ? lex.english[trimmedRaw][0]
            : trimmedRaw;
        outText = recoveredRaw.replace(trimmedRaw, canonical);
        if (/^[a-zA-Z][a-zA-Z0-9_-]{1,31}$/.test(canonical)) {
          this.userLexicon.recordSelection(canonical.toLowerCase(), canonical);
          this.userLexiconDirty = true;
          userLexiconDirty = true;
        }
      } else {
        outText = decoder.recoverEnglishFromChineseText(selectedText);
        const trimmed = outText.trim();
        if (trimmed !== selectedText && /^[a-zA-Z][a-zA-Z0-9_-]{1,31}$/.test(trimmed)) {
          this.userLexicon.recordSelection(trimmed.toLowerCase(), trimmed);
          this.userLexiconDirty = true;
          userLexiconDirty = true;
        }
      }
    } else {
      // mode === 'zh'
      const sourceForZh = recoveredRaw ?? selectedText;
      const decoded = decoder.forceDecodeChineseSegments(sourceForZh, leftContext);
      outText = decoded.text || selectedText;
      // Record newly force-decoded Chinese result using its real per-word/per-char segments
      // (NEVER as one monolithic locked segment!) so every single char remains individually editable.
      if (outText && outText !== selectedText && decoded.segments.length > 0) {
        const ts = Date.now();
        const normalizedSegs: DecodedSegment[] = decoded.segments.map((s, idx) => ({
          ...s,
          id: `force_zh_${ts}_${idx}`,
          userLocked: false,
          spaceBefore: false,
        }));
        let cursor = 0;
        const spans: RenderedSpan[] = normalizedSegs.map((s, idx) => {
          const start = cursor;
          const end = start + s.text.length;
          cursor = end;
          return {
            segmentId: s.id,
            index: idx,
            start,
            end,
            prefixSpaceLen: 0,
          };
        });
        const joinedText = normalizedSegs.map((s) => s.text).join('');
        if (joinedText === outText) {
          const tokens = rebuildTokensFromSegments(normalizedSegs);
          this.committedHistory.push({
            id: ++this.committedIdCounter,
            renderedText: outText,
            trailingSuffix: '',
            leftContext: snapPrefixForKvCache(leftContext, 240, 120),
            isPropagationTarget: false,
            segments: normalizedSegs,
            spans,
            tokens,
            tokenTouchStreams: tokens.map(() => null),
          });
          if (this.committedHistory.length > AndroidVoidInputEngine.MAX_COMMITTED_HISTORY) {
            this.committedHistory.splice(
              0,
              this.committedHistory.length - AndroidVoidInputEngine.MAX_COMMITTED_HISTORY
            );
          }
        }
      }
    }

    const changed = outText.length > 0 && outText !== selectedText;
    let correctionLogEntry: string | undefined;
    if (changed) {
      const sourceRaw = (recoveredRaw ?? selectedText).trim().toLowerCase();
      const initSeg: DecodedSegment = {
        id: 'reconv_init_0',
        raw: sourceRaw || selectedText,
        text: selectedText,
        lang: mode === 'en' ? 'zh' : 'en',
        alternatives: [selectedText],
        selectedIndex: 0,
        confidence: 0.9,
        uncertain: false,
        userLocked: false,
        spaceBefore: false,
      };
      const finalSeg: DecodedSegment = {
        id: 'reconv_final_0',
        raw: sourceRaw || outText,
        text: outText,
        lang: mode,
        alternatives: [outText],
        selectedIndex: 0,
        confidence: 0.95,
        uncertain: false,
        userLocked: false,
        spaceBefore: false,
      };
      correctionLogEntry = this.buildCorrectionLogEntryJson({
        channel: mode === 'zh' ? 'force_reconvert_zh' : 'force_reconvert_en',
        leftContext,
        trailingContext: '',
        initialText: selectedText,
        finalText: outText,
        initialSegments: [initSeg],
        finalSegments: [finalSeg],
        aiOverrides: [],
        edits: [{ raw: sourceRaw || selectedText, from: selectedText, to: outText }],
      });
    }

    return {
      text: outText,
      changed,
      userLexiconDirty,
      ...(correctionLogEntry ? { correctionLogEntry } : {}),
    };
  }

  /**
   * Inject compact daily trending hotwords JSON (`{ zh: [[xiaoheCode, phrase, score?]], en: [[lower, canonical, score?]] }`)
   * into the live JointDecoder across all supported Shuangpin & Quanpin schemes.
   */
  setTrendingHotwords(payload: unknown): { ok: boolean; zhCount: number; enCount: number } {
    if (!this.decoder) return { ok: false, zhCount: 0, enCount: 0 };
    const zhMap: Record<string, string[]> = {};
    const enMap: Record<string, string> = {};
    let zhCount = 0;
    let enCount = 0;
    if (payload && typeof payload === 'object') {
      const rec = payload as { zh?: unknown; en?: unknown };
      if (Array.isArray(rec.zh)) {
        for (const row of rec.zh) {
          if (!Array.isArray(row) || row.length < 2) continue;
          const code = typeof row[0] === 'string' ? row[0].trim().toLowerCase() : '';
          const phrase = typeof row[1] === 'string' ? row[1].trim() : '';
          if (!code || !phrase || code.length < 4 || code.length > 10 || code.length % 2 !== 0) {
            continue;
          }
          if (!/^[a-z]+$/.test(code) || !/^[\u4e00-\u9fff]{2,5}$/.test(phrase)) continue;
          if ([...phrase].length * 2 !== code.length) continue;
          const bucket = zhMap[code] ?? (zhMap[code] = []);
          if (!bucket.includes(phrase) && bucket.length < 8) {
            bucket.push(phrase);
            zhCount++;
          }
        }
      }
      if (Array.isArray(rec.en)) {
        for (const row of rec.en) {
          if (!Array.isArray(row) || row.length < 2) continue;
          const lower = typeof row[0] === 'string' ? row[0].trim().toLowerCase() : '';
          const canonical = typeof row[1] === 'string' ? row[1].trim() : '';
          if (!lower || !canonical || lower.length < 2 || lower.length > 20) continue;
          if (!(lower in enMap)) {
            enMap[lower] = canonical;
            enCount++;
          }
        }
      }
    }
    this.decoder.setTrendingHotwords(zhMap, enMap);
    return { ok: true, zhCount, enCount };
  }
}

// Mount global JSON-RPC singleton for QuickJS on Android
const engine = new AndroidVoidInputEngine();

const rpc = {
  init(lexiconJson: string | LexiconData, userLexiconJson?: string, settingsJson?: string): string {
    const lex =
      typeof lexiconJson === 'string'
        ? (JSON.parse(lexiconJson) as LexiconData)
        : lexiconJson;
    const userLex = userLexiconJson ? (JSON.parse(userLexiconJson) as UserLexiconData) : null;
    const settings = settingsJson
      ? (JSON.parse(settingsJson) as Partial<AndroidEngineSettings>)
      : undefined;
    engine.init(lex, userLex, settings);
    return JSON.stringify({ ok: true });
  },
  updateSettings(settingsJson: string): string {
    engine.updateSettings(JSON.parse(settingsJson) as Partial<AndroidEngineSettings>);
    return JSON.stringify({ ok: true });
  },
  getSchemeMeta(schemeId?: string): string {
    const resolved = resolveAndroidScheme(schemeId as AndroidEngineSettings['inputScheme'] | undefined);
    const spec = INPUT_SCHEME_META[resolved];
    return JSON.stringify({
      id: spec.id,
      name: spec.name,
      shortName: spec.shortName,
      usesSemicolon: spec.usesSemicolon,
      keyHints: spec.keyHints,
    });
  },
  settleQuanpinGhostKey(leftContext: string | null = null, trailingContext: string | null = null): string {
    return JSON.stringify(engine.settleQuanpinGhostKey(leftContext, trailingContext));
  },
  exportUserLexicon(): string {
    return JSON.stringify(engine.exportUserLexicon());
  },
  onLetter(
    ch: string,
    leftContext: string | null = '',
    touchDistJson?: string,
    trailingContext: string | null = ''
  ): string {
    const dist = touchDistJson ? (JSON.parse(touchDistJson) as TouchKeyDistribution) : null;
    return JSON.stringify(engine.onLetter(ch, leftContext, dist, trailingContext));
  },
  onLettersBatch(
    batchJson: string,
    leftContext: string | null = '',
    trailingContext: string | null = ''
  ): string {
    const rawItems = JSON.parse(batchJson) as Array<{
      ch: string;
      touchDist?: TouchKeyDistribution | null;
    }>;
    return JSON.stringify(engine.onLettersBatch(rawItems, leftContext, trailingContext));
  },
  onSpace(leftContext = '', trailingContext = '', touchDistJson?: string): string {
    const dist = touchDistJson ? (JSON.parse(touchDistJson) as TouchKeyDistribution) : null;
    return JSON.stringify(engine.onSpace(leftContext, trailingContext, dist));
  },
  onPunctuation(
    ch: string,
    leftContext = '',
    trailingContext = '',
    touchDistJson?: string
  ): string {
    const dist = touchDistJson ? (JSON.parse(touchDistJson) as TouchKeyDistribution) : null;
    return JSON.stringify(engine.onPunctuation(ch, leftContext, trailingContext, dist));
  },
  onBackspace(isRepeat = false, trailingContext: string | null = null): string {
    return JSON.stringify(engine.onBackspace(Boolean(isRepeat), Date.now(), trailingContext));
  },
  commit(preserveSpace = false, trailingContext = ''): string {
    return JSON.stringify(engine.commit(preserveSpace, trailingContext));
  },
  commitSwipedEnglishWord(
    word: string,
    alternativesJson?: string | null,
    leftContext = '',
    trailingContext = '',
    rescoreAlternativesJson?: string | null
  ): string {
    let alts: string[] = [];
    if (alternativesJson && alternativesJson !== 'null') {
      try {
        const parsed = JSON.parse(alternativesJson);
        if (Array.isArray(parsed)) {
          alts = parsed.filter((x): x is string => typeof x === 'string');
        }
      } catch {
        alts = [];
      }
    }
    let rescoreAlts: string[] | undefined;
    if (rescoreAlternativesJson !== undefined && rescoreAlternativesJson !== null && rescoreAlternativesJson !== 'null') {
      try {
        const parsed = JSON.parse(rescoreAlternativesJson);
        if (Array.isArray(parsed)) {
          rescoreAlts = parsed.filter((x): x is string => typeof x === 'string');
        }
      } catch {
        rescoreAlts = undefined;
      }
    }
    return JSON.stringify(
      engine.commitSwipedEnglishWord(
        word,
        alts,
        leftContext ?? '',
        trailingContext ?? '',
        rescoreAlts
      )
    );
  },
  clearComposingKeepHistory(trailingContext = ''): string {
    return JSON.stringify(engine.clearComposingKeepHistory(trailingContext));
  },
  reconcileMidSentenceWindow(
    textBefore = '',
    textAfter = '',
    preDeleteTextBefore?: string | null,
    maxWindowChars = 20
  ): string {
    return JSON.stringify(
      engine.reconcileMidSentenceWindow(
        textBefore,
        textAfter,
        preDeleteTextBefore ?? undefined,
        maxWindowChars
      )
    );
  },
  reset(): string {
    return JSON.stringify(engine.reset());
  },
  openReselect(caretOffset?: number, force = true, allowEndFallback?: boolean): string {
    return JSON.stringify(engine.openReselect(caretOffset, force, allowEndFallback));
  },
  openReselectForCommittedText(textBefore = '', textAfter = ''): string {
    return JSON.stringify(engine.openReselectForCommittedText(textBefore, textAfter));
  },
  previewCandidate(optionIndex: number): string {
    return JSON.stringify(engine.previewCandidate(optionIndex));
  },
  confirmPreview(): string {
    return JSON.stringify(engine.confirmPreview());
  },
  cancelPreview(): string {
    return JSON.stringify(engine.cancelPreview());
  },
  selectCandidate(optionIndex: number): string {
    return JSON.stringify(engine.selectCandidate(optionIndex));
  },
  closeReselect(): string {
    return JSON.stringify(engine.closeReselect());
  },
  deleteReselectTarget(): string {
    return JSON.stringify(engine.deleteReselectTarget());
  },
  peekFallbackCandidates(textBefore = '', textAfter = '', caretOffset?: number): string {
    return JSON.stringify(engine.peekFallbackCandidates(textBefore, textAfter, caretOffset));
  },
  selectFallbackCandidate(optionIndex: number): string {
    return JSON.stringify(engine.selectFallbackCandidate(optionIndex));
  },
  clearFallbackCandidates(): string {
    engine.clearFallbackCandidates();
    return '{"ok":true}';
  },
  rescoreOffline(leftContext = '', pageSummary = 'Android', expectedRevision?: number): string {
    return JSON.stringify(engine.rescoreOffline(leftContext, pageSummary, expectedRevision));
  },
  buildOpenJevScoreRequest(
    leftContext = '',
    pageSummary = 'Android',
    model?: string,
    trailingContext = ''
  ): string {
    return JSON.stringify(
      engine.buildOpenJevScoreRequest(leftContext, pageSummary, model, trailingContext)
    );
  },
  buildNextOpenJevScoreRequest(
    expectedRevision: number,
    leftContext = '',
    pageSummary = 'Android',
    model?: string,
    trailingContext?: string
  ): string {
    return JSON.stringify(
      engine.buildNextOpenJevScoreRequest(
        expectedRevision,
        leftContext,
        pageSummary,
        model,
        trailingContext
      )
    );
  },
  applyOpenJevScoreResponse(expectedRevision: number, rawResponseJson?: string | null): string {
    let parsedJson: unknown = null;
    if (rawResponseJson && rawResponseJson !== 'null') {
      try {
        parsedJson = JSON.parse(rawResponseJson);
      } catch {
        parsedJson = null;
      }
    }
    const res = engine.applyOpenJevScoreResponse(
      expectedRevision,
      parsedJson
    );
    return JSON.stringify(res);
  },
  buildOpenJevScoreRequestForCommitted(
    historyId: number,
    pageSummary = 'Android',
    model?: string,
    trailingContext = '',
    currentTextBeforeCursor?: string,
    currentTextAfterCursor?: string
  ): string {
    return JSON.stringify(
      engine.buildOpenJevScoreRequestForCommitted(
        historyId,
        pageSummary,
        model,
        trailingContext,
        currentTextBeforeCursor,
        currentTextAfterCursor
      )
    );
  },
  buildNextOpenJevScoreRequestForCommitted(
    historyId: number,
    pageSummary = 'Android',
    model?: string,
    trailingContext?: string,
    currentTextBeforeCursor?: string,
    currentTextAfterCursor?: string
  ): string {
    return JSON.stringify(
      engine.buildNextOpenJevScoreRequestForCommitted(
        historyId,
        pageSummary,
        model,
        trailingContext,
        currentTextBeforeCursor,
        currentTextAfterCursor
      )
    );
  },
  applyOpenJevResponseForCommitted(
    historyId: number,
    rawResponseJson: string | null | undefined,
    currentTextBeforeCursor: string,
    currentTextAfterCursor = ''
  ): string {
    let parsedJson: unknown = null;
    if (rawResponseJson && rawResponseJson !== 'null') {
      try {
        parsedJson = JSON.parse(rawResponseJson);
      } catch {
        parsedJson = null;
      }
    }
    const res = engine.applyOpenJevResponseForCommitted(
      historyId,
      parsedJson,
      currentTextBeforeCursor ?? '',
      currentTextAfterCursor ?? ''
    );
    return JSON.stringify(res);
  },
  forceReinterpretSelection(
    selectedText: string,
    mode: 'zh' | 'en',
    leftContext = ''
  ): string {
    return JSON.stringify(
      engine.forceReinterpretSelection(selectedText, mode, leftContext)
    );
  },
  setTrendingHotwords(rawPayloadJson: string | null | undefined): string {
    if (!rawPayloadJson || rawPayloadJson === 'null') {
      return JSON.stringify(engine.setTrendingHotwords(null));
    }
    try {
      const parsed = JSON.parse(rawPayloadJson);
      return JSON.stringify(engine.setTrendingHotwords(parsed));
    } catch {
      return JSON.stringify({ ok: false, zhCount: 0, enCount: 0 });
    }
  },
};

(globalThis as unknown as { VoidInputEngine: typeof rpc }).VoidInputEngine = rpc;

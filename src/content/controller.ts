import { rescoreHeuristically, setHeuristicEnglishLexicon } from '../ai/heuristic-rescorer';
import {
  applySpanPatchesToRequest,
  cleanOptionsForSlot,
  getOpenJevTargetSlots,
  getSlotBoundaryAsciiGlue,
  hasMeaningfulTrailingContext,
  normalizeSpanPatchItems,
} from '../ai/openjev';
import {
  applySurvivingPinsToSynthesizedSegments,
  extractTypedReadingsFromSegments,
  splitReplacementAroundPins,
  type TypedCharReading,
} from '../core/pinned-replacement';
import {
  JointDecoder,
  getEditableRightTargetKind,
  renderSegmentsWithSpans,
  type ClauseInitialSegmentSnapshot,
  type ClauseToken,
  type EditedClauseLearnItem,
  type RenderedSpan,
  type ReselectOption,
  type SurfacedUserWord,
  type TokenSpanInfo,
} from '../core/decoder';
import { createFallbackLexicon, loadLexiconFromUrl } from '../core/lexicon-loader';
import type { ReselectFilterMatch } from '../core/reselect-filter';
import { UserLexicon } from '../core/user-lexicon';
import { extractWebpageContext, mergePlainTextIntoHotwords } from '../context/extractor';
import {
  AI_SETTLED_CONFIDENCE_THRESHOLD,
  AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD,
  ASCII_DOT_SUFFIXES,
  CHINESE_PUNCTUATION_MAP,
  DEFAULT_SETTINGS,
  KNOWN_FILE_EXTENSIONS,
  SENTENCE_STOP_RE,
  STORAGE_KEY_SETTINGS,
  ZH_TO_ASCII_PUNCTUATION_MAP,
  applyAiProbsToSegment,
  countNonPunctChars,
  countRightContextChars,
  countRightNonPunctChars,
  countSameSentenceTrailingChars,
  isBilingualHomographRaw,
  isCasingOnlyEnSegment,
  isSettledAiSegment,
  isTrailingAsciiCodeClauseBoundary,
  mergeCandidateProbs,
  sliceTrailingSameSentence,
} from '../shared/constants';
import { getQuanpinIndex } from '../core/quanpin';
import type { DebugLogSnapshot, RuntimeMessage, TabImeStateSnapshot } from '../shared/messages';
import { loadSettings, loadUserLexicon, saveUserLexicon } from '../shared/storage';
import type {
  AIBackendUsed,
  AiSpanOverride,
  AiSpanPrior,
  CorrectionLogEntry,
  CorrectionLogOverride,
  CorrectionLogSegment,
  DecodedSegment,
  HotwordBundle,
  InputSchemeId,
  LexiconData,
  RescoreConfirmation,
  RescorePatch,
  RescoreRequest,
  RescoreResponse,
  RescoreSpanPatch,
  SpanSegmentBreakdownItem,
  VoidInputSettings,
} from '../shared/types';
import { CaretIndicator, getRangeClientRect } from './caret-indicator';
import {
  EditorAdapter,
  collectAncestorShadowRoots,
  getDeepActiveElement,
  isBareModifierKey,
  isBlockElement,
  isContentEditableElement,
  type SelectionRangeInfo,
  type TextAndCaret,
} from './editor-adapter';
import {
  collectGoogleDocsAccessibilityText,
  fetchGoogleDocPlainText,
  findGoogleDocsInputTarget,
  findGoogleDocsTextEventIframe,
  googleDocsAdapter,
  isGoogleDocsInputElement,
  isGoogleDocsUrl,
  isSyntheticGoogleDocsEvent,
} from './google-docs-adapter';
import {
  RESELECT_GRID_PAGE_SIZE,
  ReselectBar,
  buildReselectTapeRows,
  getActiveTapeRowIndex,
} from './reselect-bar';
import { AppStateManager, ShiftTapDetector } from './state';

const MAX_HISTORY_CLAUSES_PER_ELEMENT = 300;
const CONTEXT_REFRESH_COOLDOWN_MS = 4000;
const GDOCS_EXPORT_COOLDOWN_MS = 30_000;
const MAX_DEBUG_LOG_EVENTS = 80;
const ZH_FINAL_BACKSPACE_WINDOW_MS = 1000;

export interface ActiveClause {
  /** Unique ID for per-clause background request coalescing */
  id?: string;
  element: HTMLElement;
  /** Active paragraph/block element inside contenteditable (null for input/textarea) */
  blockElement?: HTMLElement | null;
  /** UTF-16 offset inside element/active block where this clause starts */
  anchorOffset: number;
  /** Length of text currently written to DOM for this clause */
  renderedLength: number;
  /** Exact last rendered string written to DOM for drift detection & re-anchoring */
  renderedText: string;
  /** Whether a visible trailing space is currently rendered after English/raw tokens */
  trailingSpace: boolean;
  /** Raw token stream for the active clause */
  tokens: ClauseToken[];
  /** Latest decoded segments */
  segments: DecodedSegment[];
  /** Segment spans relative to anchorOffset */
  spans: RenderedSpan[];
  /** Locked user selections preserved across re-decodes by token key */
  lockedChoices: Map<string, string>;
  /** Single odd-length Xiaohe trailing key held in ghost indicator (not yet written to DOM) */
  ghostKey: string;
  /** True when this clause started immediately after an explicit Space following Chinese (English-switch signal) */
  preferEnglishAfterSpace?: boolean;
  /** Monotonic revision counter to drop stale async Layer 2 responses */
  revision: number;
  /** Monotonic guard for bounded 1-round Pass 2 neighbor follow-ups */
  followUpGen?: number;
  /** Persistent Layer 2 overrides/confirmations keyed by token-stream [rawStart, rawEnd) + raw */
  aiOverrides: AiSpanOverride[];
  /** Pre-edit segment snapshot captured ONCE before the first manual correction on this clause */
  initialSnapshot?: ClauseInitialSegmentSnapshot[];
  /** Rich pre-edit segment snapshot (incl. AI attribution) for opt-in local correction logging */
  initialCorrectionSegments?: CorrectionLogSegment[];
  /** Pre-edit Layer 2 overrides captured before the first manual correction on this clause */
  initialCorrectionOverrides?: CorrectionLogOverride[];
  /** Learned UserLexicon words that surfaced in Layer 1 on this clause (for mistake demotion) */
  surfacedUserWords?: SurfacedUserWord[];
  /** True when this clause has pending manual edits awaiting debounced final-state learning */
  learningDirty?: boolean;
  /** Last learnings committed from THIS clause so subsequent re-edits rewind intermediate drafts */
  lastCommittedLearnings?: EditedClauseLearnItem[];
  /** True when an earlier mid-sentence AI rescore ran before more characters were appended */
  hadIntermediateAiRescore?: boolean;
  /** Token stream length at the time of the most recent AI rescore application */
  lastAiRescoreRawLen?: number;
  /** Clause revision that already completed a history-free full-sentence stabilize pass */
  stabilizedAtRevision?: number;
  /** True while Backspace is shrinking an English word so accidental 2-letter Xiaohe decodes keep 1-char deletion */
  shrunkFromEnglish?: boolean;
  /** Timestamp of the most recent keystroke targeting this specific clause */
  lastKeystrokeAt: number;
  /** Max same-sentence trailing non-punct chars already dispatched for cross-clause retry */
  lastCrossClauseRetryTailChars?: number;
  /** Coalesced pending same-sentence trailing char count awaiting retry dispatch timer */
  pendingCrossClauseRetryTailChars?: number;
  /** Normalized immediate trailing prefix from last cross-clause retry (detects mid-line inserts) */
  lastCrossClauseRetryTailPrefix?: string;
  /** Number of retroactive cross-clause right-context retries dispatched for this clause */
  crossClauseRetryCount?: number;
  /** Last evaluated (left, renderedText, trailing) context signature for fixed-point convergence */
  lastEvaluatedContextSig?: string;
  /** Distinct context signatures already evaluated along cross-clause propagation chains */
  seenPropagationSigs?: Set<string>;
  /** Rendered text at which Pass-1 Chinese span boundaries were verified with zero patches */
  spanBoundariesSettledText?: string;
  /** True while a newly committed clause is awaiting its initial commit rescore timer */
  commitRescorePending?: boolean;
}

const MAX_CROSS_CLAUSE_RIGHT_SCAN = 6;
const MAX_CROSS_CLAUSE_RIGHT_WINDOW_CHARS = 160;
const MAX_CROSS_CLAUSE_RIGHT_RETRIES = 6;
const MAX_CROSS_CLAUSE_PROPAGATION_DEPTH = 2;

function buildEvalContextSig(
  leftContext: string,
  renderedText: string,
  trailingContext: string
): string {
  const normTrailing = trailingContext.trim().length > 0 ? trailingContext : '';
  return `${leftContext}\0${renderedText}\0${normTrailing}`;
}

function recordEvaluatedContextSig(
  clause: ActiveClause,
  leftContext: string,
  renderedText: string,
  trailingContext: string,
  propagationDepth = 0
): void {
  const sig = buildEvalContextSig(leftContext, renderedText, trailingContext);
  clause.lastEvaluatedContextSig = sig;
  if (propagationDepth > 0) {
    if (!clause.seenPropagationSigs) {
      clause.seenPropagationSigs = new Set<string>();
    }
    clause.seenPropagationSigs.add(sig);
  }
}

function resetClauseFixedPointState(clause: ActiveClause): void {
  clause.lastCrossClauseRetryTailChars = undefined;
  clause.pendingCrossClauseRetryTailChars = undefined;
  clause.lastCrossClauseRetryTailPrefix = undefined;
  clause.crossClauseRetryCount = undefined;
  clause.lastEvaluatedContextSig = undefined;
  clause.seenPropagationSigs?.clear();
  clause.spanBoundariesSettledText = undefined;
}

function normalizeTailPrefix(trailing?: string): string {
  return sliceTrailingSameSentence(trailing).replace(/\s+/g, '').slice(0, 12);
}

interface SegmentStreamRange {
  segIndex: number;
  rawStart: number;
  rawEnd: number;
  raw: string;
}

function getTokenStreamText(tokens: ClauseToken[]): string {
  let out = '';
  for (const tok of tokens) {
    if (tok.raw) out += tok.raw;
  }
  return out;
}

function computeSegmentStreamRanges(
  tokens: ClauseToken[],
  segments: DecodedSegment[]
): SegmentStreamRange[] | null {
  const ranges: SegmentStreamRange[] = [];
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

function isRangeInsideSingleWordToken(
  rawStart: number,
  rawEnd: number,
  tokens: ClauseToken[],
  allowPunct = false
): boolean {
  let cursor = 0;
  for (const tok of tokens) {
    if (!tok.raw) continue;
    const tokEnd = cursor + tok.raw.length;
    if (tok.kind === 'word' && rawStart >= cursor && rawEnd <= tokEnd) {
      return true;
    }
    if (allowPunct && tok.kind === 'punct' && rawStart === cursor && rawEnd === tokEnd) {
      return true;
    }
    cursor = tokEnd;
    if (cursor > rawStart) return false;
  }
  return false;
}

function findSplitWordTokenSpan(
  tokens: ClauseToken[],
  segments: DecodedSegment[],
  targetSegIndex: number
): TokenSpanInfo | undefined {
  let segIdx = 0;
  for (const tok of tokens) {
    if (!tok.raw) continue;
    if (tok.kind === 'space') continue;
    if (tok.kind === 'punct') {
      const seg = segments[segIdx];
      if (!seg || seg.raw !== tok.raw) return undefined;
      if (segIdx === targetSegIndex) return undefined;
      segIdx++;
      continue;
    }
    const tokLower = tok.raw.toLowerCase();
    const startSegIdx = segIdx;
    let consumed = 0;
    while (consumed < tok.raw.length && segIdx < segments.length) {
      const seg = segments[segIdx];
      if (!seg.raw) return undefined;
      const nextConsumed = consumed + seg.raw.length;
      if (nextConsumed > tok.raw.length) return undefined;
      if (tokLower.slice(consumed, nextConsumed) !== seg.raw.toLowerCase()) {
        return undefined;
      }
      consumed = nextConsumed;
      segIdx++;
    }
    if (consumed !== tok.raw.length) return undefined;
    const endSegIdx = segIdx - 1;
    if (targetSegIndex >= startSegIdx && targetSegIndex <= endSegIdx) {
      return endSegIdx > startSegIdx
        ? { startSegIndex: startSegIdx, endSegIndex: endSegIdx, raw: tok.raw }
        : undefined;
    }
  }
  return undefined;
}

function isOverrideValidForTokens(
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
  return isRangeInsideSingleWordToken(ov.rawStart, ov.rawEnd, tokens, true);
}

function upsertAiOverride(overrides: AiSpanOverride[], next: AiSpanOverride): void {
  for (let i = overrides.length - 1; i >= 0; i--) {
    const o = overrides[i];
    if (o.rawStart < next.rawEnd && o.rawEnd > next.rawStart) {
      overrides.splice(i, 1);
    }
  }
  overrides.push({ ...next });
  overrides.sort((a, b) => a.rawStart - b.rawStart);
}

function removeOverlappingAiOverrides(
  overrides: AiSpanOverride[],
  start: number,
  end: number
): AiSpanOverride[] {
  return overrides.filter((o) => !(o.rawStart < end && o.rawEnd > start));
}

export function markSingleOptionSegmentsVerified(
  segments: DecodedSegment[],
  scheme: InputSchemeId = 'xiaohe',
  leftContext?: string,
  trailingContext?: string
): boolean {
  let updated = false;
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    if (seg.userLocked) continue;
    if (seg.lang !== 'zh' && seg.lang !== 'en') continue;
    const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
      segments,
      leftContext,
      trailingContext,
      i
    );
    if (cleanOptionsForSlot(seg, scheme, { allowRawAscii: glueLeft || glueRight }).length >= 2) {
      continue;
    }
    const tailChars = countSameSentenceTrailingChars(trailingContext);
    const rightLenNow = countRightContextChars(segments, i, tailChars);
    const hadRightNow = rightLenNow > 0;
    const prevRightLen = seg.aiRightContextLen;
    if (
      seg.aiPass2Verified &&
      (seg.aiHadRightContext || !hadRightNow) &&
      (prevRightLen !== undefined ? rightLenNow <= prevRightLen : true)
    ) {
      continue;
    }
    seg.aiResolved = true;
    seg.aiPass2Verified = true;
    seg.aiConfidence = seg.aiConfidence ?? 1;
    seg.aiHadRightContext = Boolean(seg.aiHadRightContext || hadRightNow);
    seg.aiRightContextLen =
      prevRightLen !== undefined ? Math.max(prevRightLen, rightLenNow) : rightLenNow;
    seg.uncertain = false;
    updated = true;
  }
  return updated;
}

function hasOverlappingOverrideWithRevision(
  overrides: AiSpanOverride[],
  start: number,
  end: number,
  targetRevision: number,
  inclusive: boolean
): boolean {
  return overrides.some(
    (o) =>
      o.rawStart < end &&
      o.rawEnd > start &&
      (inclusive ? o.sourceRevision >= targetRevision : o.sourceRevision > targetRevision)
  );
}

function hasOverlappingPass2VerifiedOverride(
  overrides: AiSpanOverride[],
  start: number,
  end: number
): boolean {
  return overrides.some(
    (o) => o.rawStart < end && o.rawEnd > start && o.pass2Verified
  );
}

function resolvePatchedUncertain(
  currentUncertain: boolean,
  confidence: number | undefined,
  isOpenJev: boolean,
  clearConf: number,
  keepHomographUncertain = false
): boolean {
  if (keepHomographUncertain) {
    return true;
  }
  if (isOpenJev && (confidence ?? 0) >= clearConf) {
    return false;
  }
  if (confidence !== undefined && confidence < AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD) {
    return true;
  }
  return currentUncertain;
}

function syncOverrideProbsForSegments(
  segments: DecodedSegment[],
  ranges: SegmentStreamRange[] | null,
  overrides: AiSpanOverride[],
  slotProbabilities: Readonly<Record<string, Record<string, number>>> | undefined,
  scheme: InputSchemeId,
  options?: {
    targetRevision?: number;
    upsertSubThresholdProbs?: boolean;
    blockedSegIds?: ReadonlySet<string>;
    subsetMerge?: boolean;
  }
): boolean {
  if (!slotProbabilities) return false;
  let updated = false;
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    if (options?.blockedSegIds?.has(seg.id)) continue;
    if (seg.userLocked || (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0)) continue;
    const probs = slotProbabilities[seg.id];
    if (!probs) continue;
    const r = ranges?.[i];
    if (
      r &&
      options?.targetRevision !== undefined &&
      hasOverlappingOverrideWithRevision(overrides, r.rawStart, r.rawEnd, options.targetRevision, false)
    ) {
      continue;
    }
    const existingOv = r
      ? overrides.find(
          (ov) =>
            ov.rawStart === r.rawStart &&
            ov.rawEnd === r.rawEnd &&
            ov.raw.toLowerCase() === seg.raw.toLowerCase()
        )
      : undefined;
    if (existingOv?.aiCandidateProbs && !seg.aiCandidateProbs) {
      seg.aiCandidateProbs = { ...existingOv.aiCandidateProbs };
    }
    if (applyAiProbsToSegment(seg, probs, scheme, options?.subsetMerge)) {
      updated = true;
    }
    if (r && seg.aiCandidateProbs) {
      if (existingOv) {
        existingOv.aiCandidateProbs = { ...seg.aiCandidateProbs };
        if (existingOv.probsOnly && !seg.aiResolved) {
          existingOv.text = seg.text;
          if (options?.targetRevision !== undefined) {
            existingOv.sourceRevision = options.targetRevision;
          }
        }
      } else if (
        options?.upsertSubThresholdProbs &&
        options.targetRevision !== undefined &&
        !seg.aiResolved &&
        Object.keys(seg.aiCandidateProbs).length >= 2 &&
        (seg.lang === 'zh' || seg.lang === 'en' || seg.lang === 'punct')
      ) {
        upsertAiOverride(overrides, {
          rawStart: r.rawStart,
          rawEnd: r.rawEnd,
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
          probsOnly: true,
          sourceRevision: options.targetRevision,
          aiCandidateProbs: { ...seg.aiCandidateProbs },
          ...(seg.lang === 'zh' && seg.canonicalRaw ? { canonicalRaw: seg.canonicalRaw } : {}),
          ...(seg.lang === 'zh' && seg.isOneDrop ? { isOneDrop: true } : {}),
        });
        updated = true;
      }
    }
  }
  return updated;
}

function persistSingleOptionZhOverrides(
  segments: DecodedSegment[],
  ranges: SegmentStreamRange[] | null,
  overrides: AiSpanOverride[],
  targetRevision: number,
  scheme: InputSchemeId = 'xiaohe',
  leftContext?: string,
  trailingContext?: string
): boolean {
  if (!ranges) return false;
  let updated = false;
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const segRange = ranges[i];
    if (!segRange || seg.userLocked || seg.lang !== 'zh' || !seg.aiPass2Verified) continue;
    if (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0) continue;
    const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
      segments,
      leftContext,
      trailingContext,
      i
    );
    if (cleanOptionsForSlot(seg, scheme, { allowRawAscii: glueLeft || glueRight }).length >= 2) {
      continue;
    }
    if (
      hasOverlappingOverrideWithRevision(
        overrides,
        segRange.rawStart,
        segRange.rawEnd,
        targetRevision,
        false
      )
    ) {
      continue;
    }
    const hadRightContext = Boolean(seg.aiHadRightContext);
    const rightContextLen =
      seg.aiRightContextLen ?? (hadRightContext ? countRightNonPunctChars(segments, i) : 0);
    const existing = overrides.find(
      (o) =>
        o.rawStart === segRange.rawStart &&
        o.rawEnd === segRange.rawEnd &&
        o.raw === seg.raw &&
        o.text === seg.text &&
        o.pass2Verified === true &&
        o.hadRightContext === hadRightContext &&
        o.rightContextLen === rightContextLen &&
        o.uncertain === false
    );
    if (existing) continue;
    upsertAiOverride(overrides, {
      rawStart: segRange.rawStart,
      rawEnd: segRange.rawEnd,
      raw: seg.raw,
      text: seg.text,
      lang: 'zh',
      confidence: seg.aiConfidence ?? 1,
      pass2Verified: true,
      hadRightContext,
      rightContextLen,
      uncertain: false,
      sourceRevision: targetRevision,
      ...(seg.canonicalRaw ? { canonicalRaw: seg.canonicalRaw } : {}),
      ...(seg.isOneDrop ? { isOneDrop: true } : {}),
      ...(seg.aiCandidateProbs ? { aiCandidateProbs: { ...seg.aiCandidateProbs } } : {}),
    });
    updated = true;
  }
  return updated;
}

interface ReselectPreviewSession {
  clause: ActiveClause;
  targetSegIndex: number;
  targetCharOffset: number;
  /** True when Look-Right-First targeted the char/word to the right of the caret (keep caret at hlStart) */
  preferRight: boolean;
  /** Caret offset relative to `clause.anchorOffset` when preview opened */
  initialRelCaret: number;
  baseSegments: DecodedSegment[];
  baseSpans: RenderedSpan[];
  baseAiOverrides?: AiSpanOverride[];
  baseRenderedText: string;
  baseRenderedLength: number;
  baseTrailingSpace: boolean;
  options: ReselectOption[];
  /** Index of the initial unchanged center slot in the Slot-Machine reel */
  centerIndex: number;
  previewIndex: number;
  dirty: boolean;
  /** Bounds (relative to clause.anchorOffset) currently covered by the previewed run */
  previewRelStart: number;
  previewRelEnd: number;
  /** Exact UTF-16 range (relative to clause.anchorOffset) of the 1 char or word overlaid by the drum */
  highlightRelStart: number;
  highlightRelEnd: number;
  /** Number of segments inserted into clause.segments by the latest applyPreviewOption call */
  appliedChosenCount?: number;
  /** 'char' for Chinese 3x3 grid + direct filter; 'word' for English/raw drum */
  targetMode: 'char' | 'word';
  /** Raw syllable or English token currently targeted */
  targetRaw: string;
  /** Number of English/raw options placed above the initial center slot */
  enCount: number;
  /** Active lowercase direct-filter query (e.g. "ld", "lizc", "uz") */
  filterQuery: string;
  /** Current ranked matches for `filterQuery` */
  filterMatches: ReselectFilterMatch[];
  /** Highlighted index inside `filterMatches` */
  activeFilteredIndex: number;
}

export interface VoidInputControllerOptions {
  doc?: Document;
  lexicon?: LexiconData;
  lexiconUrl?: string;
  settings?: Partial<VoidInputSettings>;
  /** Optional custom Layer 2 transport (defaults to chrome.runtime.sendMessage -> local heuristic) */
  rescoreTransport?: (req: RescoreRequest, signal?: AbortSignal) => Promise<RescoreResponse>;
  /** Idle window threshold before applying Layer 2 DOM patches (default 450ms) */
  idlePatchWindowMs?: number;
  /** Debounce delay before flushing manual-edit self-learning for a clause (default 1500ms) */
  learningFlushDelayMs?: number;
  /** Explicit trusted VoidInput UI containers (e.g. virtual touch keyboard) whose focus/pointer events must not dismiss active input */
  uiContainers?: HTMLElement[];
  /** Optional custom fetch implementation for Google Docs same-origin `/export?format=txt` context fetch */
  gdocsFetch?: typeof fetch;
  /** Serialize and coalesce OpenJev rescore jobs per clause at concurrency 1 (default true; set false only in concurrent mock tests) */
  serializeOpenJevQueue?: boolean;
  /** Optional debounce delay (ms) before running a history-free Clean-Base Stabilize sweep after slow typing (default max(420, rescoreDelayMs * 2 + 120)) */
  stabilizeDelayMs?: number;
}

function isLetterKey(key: string): boolean {
  return key.length === 1 && /^[a-zA-Z]$/.test(key);
}

const CODING_PREV_OPERATOR_CHARS = new Set([
  '/', '\\', '=', '+', '*', '&', '|', '~', '^', '%', '$', '@', '#',
]);

const URL_SCHEME_TOKENS = new Set([
  'http', 'https', 'ftp', 'ftps', 'file', 'ws', 'wss',
  'mailto', 'data', 'chrome', 'about', 'localhost',
]);

const EN_CLAUSE_STRUCTURE_WORDS = new Set([
  'am', 'is', 'are', 'was', 'were', 'have', 'has', 'had', 'do', 'did',
  'will', 'would', 'can', 'could', 'should', 'the', 'a', 'an',
  'i', 'you', 'we', 'they', 'he', 'she', 'it', "don't", "it's",
  'that', 'this', 'please', 'right',
]);

const DOT_RAW_SET = new Set(['.']);
const DOT_OR_COLON_RAW_SET = new Set(['.', ':']);

export interface PunctuationLayer1Decision {
  useZh: boolean;
  uncertain: boolean;
  trackInClause: boolean;
}

/**
 * Scan backwards from caret up to 200 chars on the current line, stopping at
 * `\n`, unmatched opening `(`, `[`, `{`, or sentence terminators (`。！？；` / `[.!?;]\s+`).
 */
function extractSentenceBeforeOnLine(lineBefore: string): string {
  const startBound = Math.max(0, lineBefore.length - 200);
  const window = lineBefore.slice(startBound);
  let parenDepth = 0;
  let squareDepth = 0;
  let curlyDepth = 0;

  for (let i = window.length - 1; i >= 0; i--) {
    const ch = window[i];
    if (ch === ')') {
      parenDepth++;
    } else if (ch === '(') {
      if (parenDepth === 0) return window.slice(i + 1);
      parenDepth--;
    } else if (ch === ']') {
      squareDepth++;
    } else if (ch === '[') {
      if (squareDepth === 0) return window.slice(i + 1);
      squareDepth--;
    } else if (ch === '}') {
      curlyDepth++;
    } else if (ch === '{') {
      if (curlyDepth === 0) return window.slice(i + 1);
      curlyDepth--;
    } else if (ch === '。' || ch === '！' || ch === '？' || ch === '；') {
      return window.slice(i + 1);
    } else if (
      (ch === '.' || ch === '!' || ch === '?' || ch === ';') &&
      i + 1 < window.length &&
      /\s/.test(window[i + 1])
    ) {
      return window.slice(i + 2);
    }
  }
  return window;
}

function isCodeShapedDotToken(tok: string): boolean {
  if (!tok) return false;
  const extMatch = tok.match(/\.([A-Za-z0-9]+)$/);
  if (extMatch && KNOWN_FILE_EXTENSIONS.has(extMatch[1].toLowerCase())) {
    return false;
  }
  if (/[\/\\._]/.test(tok)) return true;
  if (/^[a-z].*[A-Z]/.test(tok)) return true;
  if (/^[a-z0-9]+(-[a-z0-9]+)+$/.test(tok)) return true;
  return false;
}

function isBoundaryPunctuation(key: string): boolean {
  return key.length === 1 && Object.prototype.hasOwnProperty.call(CHINESE_PUNCTUATION_MAP, key);
}

/**
 * Returns true when the caret is currently inside a Markdown fenced code block (``` ... ```)
 * or an inline code span (` ... `) on the current line.
 */
export function isInsideMarkdownCode(textBeforeCaret: string): boolean {
  let fenceCount = 0;
  let searchPos = 0;
  while (true) {
    const idx = textBeforeCaret.indexOf('```', searchPos);
    if (idx === -1) break;
    fenceCount++;
    searchPos = idx + 3;
  }
  if (fenceCount % 2 === 1) return true;

  const lineStart = textBeforeCaret.lastIndexOf('\n') + 1;
  const currentLine = textBeforeCaret.slice(lineStart).replace(/```/g, '');
  let backtickCount = 0;
  for (let i = 0; i < currentLine.length; i++) {
    if (currentLine[i] === '`') backtickCount++;
  }
  return backtickCount % 2 === 1;
}

/**
 * Scan backwards on the current line to match closing `)` or `>` with its nearest
 * unclosed opener (`(` vs `（`, `<` vs `《`) so brackets never mismatch.
 */
export function findUnclosedBracketPair(
  textBeforeCaret: string,
  closeKey: ')' | '>'
): 'ascii' | 'zh' | null {
  const lineStart = textBeforeCaret.lastIndexOf('\n') + 1;
  const line = textBeforeCaret.slice(Math.max(lineStart, textBeforeCaret.length - 160));
  const asciiOpen = closeKey === ')' ? '(' : '<';
  const asciiClose = closeKey;
  const zhOpen = closeKey === ')' ? '（' : '《';
  const zhClose = closeKey === ')' ? '）' : '》';

  let asciiDepth = 0;
  let zhDepth = 0;
  for (let i = line.length - 1; i >= 0; i--) {
    const ch = line[i];
    if (ch === asciiClose) {
      if (asciiClose === '>' && i > 0 && line[i - 1] === '=') {
        continue;
      }
      asciiDepth++;
    } else if (ch === asciiOpen) {
      if (
        asciiOpen === '<' &&
        i + 1 < line.length &&
        (/\s/.test(line[i + 1]) || line[i + 1] === '=')
      ) {
        continue;
      }
      if (asciiDepth === 0) return 'ascii';
      asciiDepth--;
    } else if (ch === zhClose) {
      zhDepth++;
    } else if (ch === zhOpen) {
      if (zhDepth === 0) return 'zh';
      zhDepth--;
    }
  }
  return null;
}

type AsciiContainerOpener = '(' | '[' | '{' | '<' | '"';

const PROSE_PUNCT_KEYS = new Set([',', '.', '?', '!', ';', ':']);

function findInnermostUnclosedAsciiDelimiter(
  lineBeforeCaret: string
): { opener: AsciiContainerOpener; contentAfter: string } | null {
  const stack: Array<{ opener: AsciiContainerOpener; pos: number }> = [];
  for (let i = 0; i < lineBeforeCaret.length; i++) {
    const ch = lineBeforeCaret[i];
    if (ch === '"') {
      let backslashes = 0;
      for (let b = i - 1; b >= 0 && lineBeforeCaret[b] === '\\'; b--) {
        backslashes++;
      }
      if (backslashes % 2 === 1) continue;
      let quoteIdx = -1;
      for (let s = stack.length - 1; s >= 0; s--) {
        if (stack[s].opener === '"') {
          quoteIdx = s;
          break;
        }
      }
      if (quoteIdx >= 0) {
        stack.length = quoteIdx;
      } else {
        stack.push({ opener: '"', pos: i });
      }
    } else if (ch === '(' || ch === '[' || ch === '{') {
      stack.push({ opener: ch, pos: i });
    } else if (ch === '<') {
      const nextCh = i + 1 < lineBeforeCaret.length ? lineBeforeCaret[i + 1] : '';
      if (!nextCh || (!/\s/.test(nextCh) && nextCh !== '=')) {
        stack.push({ opener: '<', pos: i });
      }
    } else if (ch === ')' || ch === ']' || ch === '}' || ch === '>') {
      if (ch === '>' && i > 0 && lineBeforeCaret[i - 1] === '=') continue;
      const targetOpener: AsciiContainerOpener =
        ch === ')' ? '(' : ch === ']' ? '[' : ch === '}' ? '{' : '<';
      let quoteFloor = -1;
      for (let s = stack.length - 1; s >= 0; s--) {
        if (stack[s].opener === '"') {
          quoteFloor = s;
          break;
        }
      }
      for (let s = stack.length - 1; s > quoteFloor; s--) {
        if (stack[s].opener === targetOpener) {
          stack.splice(s, 1);
          break;
        }
      }
    }
  }
  if (stack.length === 0) return null;
  const top = stack[stack.length - 1];
  return { opener: top.opener, contentAfter: lineBeforeCaret.slice(top.pos + 1) };
}

function isDropdownExpanded(el: HTMLElement): boolean {
  if (el.getAttribute('aria-expanded') === 'true') return true;
  const role = el.getAttribute('role');
  if (role === 'combobox' && el.getAttribute('aria-controls')) {
    const ctrlId = el.getAttribute('aria-controls')!;
    const root = el.getRootNode?.() as (Document | ShadowRoot) | undefined;
    const controlled =
      (root && typeof (root as Document).getElementById === 'function'
        ? (root as Document).getElementById(ctrlId)
        : null) ?? el.ownerDocument?.getElementById(ctrlId);
    if (controlled && controlled.getClientRects().length > 0) return true;
  }
  return false;
}

function cloneSegments(segments: DecodedSegment[]): DecodedSegment[] {
  return segments.map((s) => ({
    ...s,
    alternatives: [...s.alternatives],
    pinnedChars: s.pinnedChars ? { ...s.pinnedChars } : undefined,
  }));
}

function cloneSpans(spans: RenderedSpan[]): RenderedSpan[] {
  return spans.map((sp) => ({ ...sp }));
}

function rebuildTokensFromSegments(segments: DecodedSegment[]): ClauseToken[] {
  const tokens: ClauseToken[] = [];
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    if (i > 0 && seg.spaceBefore) {
      tokens.push({ kind: 'space', raw: ' ' });
    }
    if (seg.lang === 'punct') {
      tokens.push({
        kind: 'punct',
        raw: seg.raw,
        punctUseZh: !/^[\x00-\x7F]+$/.test(seg.text),
        punctUncertain: seg.uncertain,
      });
    } else {
      const last = tokens[tokens.length - 1];
      if (last && last.kind === 'word') {
        last.raw += seg.raw;
      } else {
        tokens.push({ kind: 'word', raw: seg.raw });
      }
    }
  }
  return tokens;
}

/**
 * Match a user-configurable hotkey chord string such as:
 * "Ctrl+Space", "Alt+Space", "Ctrl+/", "Alt+/", "Ctrl+Shift+Space", "F2", "Meta+."
 */
export function matchesHotkeyChord(e: KeyboardEvent, chord: string): boolean {
  const clean = chord?.trim();
  if (!clean) return false;

  const parts = clean.split('+').map((p) => p.trim().toLowerCase()).filter(Boolean);
  if (parts.length === 0) return false;

  let wantCtrl = false;
  let wantAlt = false;
  let wantShift = false;
  let wantMeta = false;
  let keyToken = '';

  for (const part of parts) {
    if (part === 'ctrl' || part === 'control') wantCtrl = true;
    else if (part === 'alt' || part === 'option') wantAlt = true;
    else if (part === 'shift') wantShift = true;
    else if (part === 'meta' || part === 'cmd' || part === 'command') wantMeta = true;
    else keyToken = part;
  }

  if (!keyToken) return false;
  if (e.ctrlKey !== wantCtrl) return false;
  if (e.altKey !== wantAlt) return false;
  if (e.shiftKey !== wantShift) return false;
  if (e.metaKey !== wantMeta) return false;

  if (keyToken === 'space') {
    return e.code === 'Space' || e.key === ' ';
  }
  const evKey = (e.key || '').toLowerCase();
  const evCode = (e.code || '').toLowerCase();
  if (evKey === keyToken) return true;
  if (keyToken.length === 1 && evCode === `key${keyToken}`) return true;
  return false;
}

/**
 * Main Content-Script orchestrator for VoidInput (忘筌).
 * Connects Layer 0 (Webpage Context) -> Layer 1 (0ms Joint Decoder + Bigram + UserLexicon)
 * -> Layer 2 (Async SLM Rescorer) -> Layer 3 (Minimal-Diff DOM Patcher + Persistent Clause History),
 * alongside Per-App Independent State, Top-Layer Caret Breathing Indicator, and Vertical Reselect Menu.
 */
export class VoidInputController {
  private readonly doc: Document;
  private readonly stateManager: AppStateManager;
  private readonly shiftDetector: ShiftTapDetector;
  private readonly reselectShiftDetector: ShiftTapDetector;
  private readonly caretIndicator: CaretIndicator;
  private readonly reselectBar: ReselectBar;
  private readonly editorAdapter = new EditorAdapter();
  private readonly customTransport?: (
    req: RescoreRequest,
    signal?: AbortSignal
  ) => Promise<RescoreResponse>;
  private readonly idlePatchWindowMs: number;
  private readonly learningFlushDelayMs: number;
  private readonly initialSettingsOverride?: Partial<VoidInputSettings>;
  private readonly userLexicon = new UserLexicon();
  private readonly uiContainers = new Set<HTMLElement>();

  /** Persistent spell-check-like history of committed clauses per editable element */
  private clauseHistory = new WeakMap<HTMLElement, ActiveClause[]>();
  /** Clauses with manual edits awaiting debounced final-state self-learning */
  private readonly pendingLearningClauses = new Set<ActiveClause>();

  private settings: VoidInputSettings;
  private decoder: JointDecoder;
  private hotwords: HotwordBundle;
  private activeElement: HTMLElement | null = null;
  private activeClause: ActiveClause | null = null;
  private previewSession: ReselectPreviewSession | null = null;

  private lastKeystrokeAt = 0;
  private keystrokeSeq = 0;
  private commitActionSeq = 0;
  private lastZhSyllableLandedAt = 0;
  private activeClauseJustTyped = false;
  private lastNavWasVertical = false;
  private suppressSelectionSync = false;
  private suppressSelectionSyncUntil = 0;
  private lastProgrammaticCaret: { element: HTMLElement; offset: number } | null = null;
  private lastHighlightBlock: HTMLElement | null = null;
  private suppressPreviewCloseUntil = 0;
  private pendingEnglishSwitch: { element: HTMLElement; offset: number } | null = null;
  private lastContextRefreshAt = 0;
  private lastContextUrl = '';
  private contextIdleHandle: number | null = null;

  private rescoreTimer: ReturnType<typeof setTimeout> | null = null;
  private idlePatchTimer: ReturnType<typeof setTimeout> | null = null;
  private retainedRefreshTimer: ReturnType<typeof setTimeout> | null = null;
  private learningFlushTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly followUpTimers = new Set<ReturnType<typeof setTimeout>>();
  private readonly collapsedDeleteReconcilers = new Map<HTMLElement, () => void>();
  private readonly midSentenceDeleteTimers = new Map<
    HTMLElement,
    ReturnType<typeof setTimeout>
  >();
  private readonly survivingPinsByHost = new WeakMap<
    HTMLElement,
    Map<HTMLElement | null, Map<number, string>>
  >();
  private readonly hostEditSeq = new WeakMap<HTMLElement, number>();
  private readonly nativeDeleteReconcilers = new Map<HTMLElement, () => void>();
  private readonly instanceId = Math.random().toString(36).slice(2, 8);
  private nextClauseSeq = 0;
  private readonly pendingPatches = new Map<
    ActiveClause,
    {
      clause: ActiveClause;
      revision: number;
      patches: RescorePatch[];
      spanPatches?: RescoreSpanPatch[];
      confirmations?: RescoreConfirmation[];
      backendUsed: AIBackendUsed;
      minConfidence: number;
      triggerPass2?: boolean;
      reqTokens?: ClauseToken[];
      reqSegments?: RescoreRequest['segments'];
      reqSegRanges?: SegmentStreamRange[] | null;
      res?: RescoreResponse;
      pass2Chained?: boolean;
      allowFollowUp?: boolean;
      evalLeftContext?: string;
      evalTrailingContext?: string;
      propagationDepth?: number;
    }
  >();
  private lastBackendUsed?: string;
  private lastLatencyMs?: number;
  private lastConfirmAt = 0;
  private lastFocusedAt = 0;
  private pendingMouseClickPopup: { element: HTMLElement; expiresAt: number } | null = null;
  private readonly autoFlippedDotClauses = new WeakSet<ActiveClause>();
  private readonly crossClausePunctRetried = new WeakSet<ActiveClause>();
  private readonly serializeOpenJevQueueOpt: boolean;
  private readonly stabilizeDelayMsOpt?: number;
  private stabilizeTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly maxControllerRescoreQueueSize = 24;
  private rescoreQueueInFlight = false;
  private rescoreQueueCurrentClause: ActiveClause | null = null;
  private rescoreQueueEpoch = 0;
  private activeRescoreDispatch: {
    clause: ActiveClause;
    revision: number;
    clauseId: string;
    abortController: AbortController;
    requestSentViaChrome: boolean;
  } | null = null;
  private readonly deferredCrossClauseRetries = new Map<
    ActiveClause,
    { baseRev: number; tailRaw: string; maxIterations?: number }
  >();
  private readonly pendingPass2PolishRev = new WeakMap<ActiveClause, number>();
  private readonly rescoreJobQueue: Array<{
    clause: ActiveClause;
    targetRevision: number;
    skipSpanResegment: boolean;
    allowFollowUp: boolean;
    stabilizeCleanBase?: boolean;
    forceStabilizeMode?: boolean;
    propagationDepth?: number;
    maxIterations?: number;
  }> = [];
  private lastEditorMeta: { tag: string; isContentEditable: boolean } | null = null;
  private readonly debugEvents: string[] = [];
  private mounted = false;
  private listenersAttached = false;
  private readonly attachedShadowRoots = new Set<ShadowRoot>();
  private readonly seenFocusInEvents = new WeakSet<Event>();

  private readonly gdocsFetch?: typeof fetch;
  private gdocsIframeEl: HTMLIFrameElement | null = null;
  private gdocsIframeDoc: Document | null = null;
  private gdocsObserver: MutationObserver | null = null;
  private lastGdocsExportFetchAt = 0;
  private cachedGdocsPlainText = '';
  private gdocsFetchInFlight = false;
  private gdocsSessionGen = 0;

  constructor(options: VoidInputControllerOptions = {}) {
    this.doc = options.doc ?? document;
    this.initialSettingsOverride = options.settings;
    this.settings = { ...DEFAULT_SETTINGS, ...(options.settings ?? {}) };
    this.idlePatchWindowMs = options.idlePatchWindowMs ?? 450;
    this.learningFlushDelayMs = options.learningFlushDelayMs ?? 1500;
    this.customTransport = options.rescoreTransport;
    this.gdocsFetch = options.gdocsFetch;
    this.serializeOpenJevQueueOpt = options.serializeOpenJevQueue ?? true;
    this.stabilizeDelayMsOpt = options.stabilizeDelayMs;
    if (options.uiContainers) {
      for (const el of options.uiContainers) {
        if (el) {
          this.uiContainers.add(el);
        }
      }
    }

    const initialLexicon = options.lexicon ?? createFallbackLexicon();
    setHeuristicEnglishLexicon(initialLexicon.english);
    this.decoder = new JointDecoder(
      initialLexicon,
      this.userLexicon,
      {
        pinyinScheme: this.settings.pinyinScheme,
        fuzzyPinyin: this.settings.fuzzyPinyin ?? [],
        enableNeighborKeyCorrection: false,
      }
    );
    this.hotwords = {
      zhMap: {},
      enMap: {},
      customEnMap: {},
      pageSummary: '',
      domainKind: 'generic',
      extractedAt: 0,
    };

    const loc = this.doc.defaultView?.location ?? window.location;
    this.stateManager = new AppStateManager({
      loc,
      defaultActive: this.settings.defaultActive,
    });

    this.caretIndicator = new CaretIndicator();
    this.reselectBar = new ReselectBar({
      onSelect: (candidateIndex) => {
        if (this.previewSession) {
          this.applyPreviewOption(this.previewSession, candidateIndex);
          this.confirmPreviewSession();
        }
      },
      onStep: (delta) => {
        this.stepPreviewOrFilter(delta);
      },
    });

    this.shiftDetector = new ShiftTapDetector({
      enabledHotkeys: this.getEffectiveToggleHotkeys(),
      onToggle: () => {
        void this.handleToggleActivation();
      },
    });

    this.reselectShiftDetector = new ShiftTapDetector({
      enabledHotkeys: this.isShiftReselectEnabled() ? ['shift-tap'] : [],
      onToggle: () => {
        this.handleShiftReselectTap();
      },
    });

    if (options.lexiconUrl) {
      void this.loadLexiconAsync(options.lexiconUrl);
    }
  }

  private isShiftReselectEnabled(): boolean {
    return this.settings.reselectHotkey.trim().toLowerCase() === 'shift';
  }

  private getEffectiveToggleHotkeys(): Array<'shift-tap' | 'ctrl-space' | 'alt-shift-v'> {
    const raw = [this.settings.toggleHotkey, this.settings.secondaryHotkey];
    if (this.isShiftReselectEnabled()) {
      return raw.filter((h) => h !== 'shift-tap');
    }
    return raw;
  }

  private handleShiftReselectTap(): void {
    const target = this.activeElement;
    if (!target || this.stateManager.getEffectiveMode(target) !== 'active') {
      return;
    }
    if (this.editorAdapter.hasSelection(target)) {
      return;
    }
    if (this.activeClause?.ghostKey) {
      this.flushGhostKeyToClause();
    }
    if (this.reselectBar.isVisible()) {
      this.commitFilteredOrPreviewCandidate();
    } else {
      this.pendingMouseClickPopup = null;
      this.syncReselectBarWithCaret({ force: true, autoSelectSecond: true });
    }
  }

  private readonly onStorageChanged = (
    changes: Record<string, chrome.storage.StorageChange>,
    areaName: string
  ): void => {
    if (areaName !== 'local' || !this.mounted) return;
    const nextRaw = changes[STORAGE_KEY_SETTINGS]?.newValue as Partial<VoidInputSettings> | undefined;
    if (nextRaw && typeof nextRaw === 'object') {
      this.applySettings({
        ...this.settings,
        ...nextRaw,
        ...(this.initialSettingsOverride ?? {}),
      });
    }
  };

  async init(): Promise<void> {
    if (this.mounted) return;
    this.mounted = true;

    try {
      const [storedSettings, storedUserLexicon] = await Promise.all([
        loadSettings(),
        loadUserLexicon(),
      ]);
      if (!this.mounted) return;
      this.userLexicon.load(storedUserLexicon);
      this.decoder.setUserLexicon(this.userLexicon);
      this.applySettings({
        ...storedSettings,
        ...(this.initialSettingsOverride ?? {}),
      });
    } catch {
      // Non-extension test context uses defaults
    }

    await this.stateManager.init(this.settings.defaultActive);
    if (!this.mounted) return;
    const initialActive = getDeepActiveElement(this.doc);
    this.refreshWebpageContextNow(initialActive);

    // Attach DOM listeners in capture phase so we intercept cleanly before host frameworks
    this.doc.addEventListener('focusin', this.onFocusIn, true);
    this.doc.addEventListener('focusout', this.onFocusOut, true);
    this.doc.addEventListener('keydown', this.onKeyDown, true);
    this.doc.addEventListener('keyup', this.onKeyUp, true);
    this.doc.addEventListener('selectionchange', this.onSelectionChange, true);
    this.doc.addEventListener('mousedown', this.onMouseDown, true);
    this.doc.addEventListener('mouseup', this.onMouseUp, true);
    this.doc.addEventListener('click', this.onClick, true);
    this.doc.addEventListener('pointerdown', this.onPointerDown, { capture: true, passive: true });
    this.doc.addEventListener('touchstart', this.onTouchStart, { capture: true, passive: true });
    this.doc.defaultView?.addEventListener('scroll', this.onViewportChange, true);
    this.doc.defaultView?.addEventListener('resize', this.onViewportChange, true);

    if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
      chrome.runtime.onMessage.addListener(this.onRuntimeMessage);
    }
    if (typeof chrome !== 'undefined' && chrome.storage?.onChanged) {
      chrome.storage.onChanged.addListener(this.onStorageChanged);
    }
    this.listenersAttached = true;

    if (initialActive && !this.isEventInsideVoidInputUi(initialActive)) {
      this.attachShadowRootListeners(initialActive);
    }

    if (this.editorAdapter.isEditableElement(initialActive) && !this.isGoogleDocsBlocked(initialActive)) {
      this.handleElementFocused(initialActive);
    }

    this.initGoogleDocsBridgeIfNeeded();
  }

  destroy(): void {
    if (!this.mounted) return;
    this.mounted = false;
    this.listenersAttached = false;
    this.gdocsSessionGen += 1;
    this.gdocsFetchInFlight = false;

    this.flushPendingLearnings(true);
    this.clearQuanpinGhostSettle();
    this.clearTimers();
    this.detachGoogleDocsIframeBridge();
    this.doc.removeEventListener('focusin', this.onFocusIn, true);
    this.doc.removeEventListener('focusout', this.onFocusOut, true);
    this.doc.removeEventListener('keydown', this.onKeyDown, true);
    this.doc.removeEventListener('keyup', this.onKeyUp, true);
    this.doc.removeEventListener('selectionchange', this.onSelectionChange, true);
    this.doc.removeEventListener('mousedown', this.onMouseDown, true);
    this.doc.removeEventListener('mouseup', this.onMouseUp, true);
    this.doc.removeEventListener('click', this.onClick, true);
    this.doc.removeEventListener('pointerdown', this.onPointerDown, true);
    this.doc.removeEventListener('touchstart', this.onTouchStart, true);
    this.doc.defaultView?.removeEventListener('scroll', this.onViewportChange, true);
    this.doc.defaultView?.removeEventListener('resize', this.onViewportChange, true);

    if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
      chrome.runtime.onMessage.removeListener(this.onRuntimeMessage);
    }
    if (typeof chrome !== 'undefined' && chrome.storage?.onChanged) {
      chrome.storage.onChanged.removeListener(this.onStorageChanged);
    }

    for (const sr of this.attachedShadowRoots) {
      sr.removeEventListener('focusin', this.onFocusIn as EventListener, true);
      sr.removeEventListener('focusout', this.onFocusOut as EventListener, true);
    }
    this.attachedShadowRoots.clear();

    this.caretIndicator.destroy();
    this.reselectBar.destroy();
    this.editorAdapter.cleanupHighlightStyles();
  }

  private readonly onGdocsIframeLoad = (): void => {
    if (!this.mounted || !this.settings.enableGoogleDocs) return;
    this.attachGoogleDocsIframeBridge();
  };

  private getEffectiveDocUrl(): string {
    const locHref = this.doc.location?.href || '';
    const docUrl = this.doc.URL || '';
    if (isGoogleDocsUrl(locHref)) return locHref;
    if (isGoogleDocsUrl(docUrl)) return docUrl;
    return locHref || docUrl;
  }

  private isGoogleDocsBlocked(target?: EventTarget | null): boolean {
    if (this.settings.enableGoogleDocs) {
      return false;
    }
    if (isGoogleDocsUrl(this.getEffectiveDocUrl())) {
      return true;
    }
    if (target && isGoogleDocsInputElement(target)) {
      return true;
    }
    if (this.activeElement && isGoogleDocsInputElement(this.activeElement)) {
      return true;
    }
    return false;
  }

  private initGoogleDocsBridgeIfNeeded(): void {
    if (!this.settings.enableGoogleDocs) {
      return;
    }
    const href = this.getEffectiveDocUrl();
    const existingIframe = findGoogleDocsTextEventIframe(this.doc);
    if (!isGoogleDocsUrl(href) && !existingIframe) {
      return;
    }

    this.attachGoogleDocsIframeBridge();

    const win = this.doc.defaultView;
    const ObserverCtor = win?.MutationObserver ?? (typeof MutationObserver !== 'undefined' ? MutationObserver : null);
    if (ObserverCtor && !this.gdocsObserver && (this.doc.body || this.doc.documentElement)) {
      this.gdocsObserver = new ObserverCtor(() => {
        if (!this.mounted || !this.settings.enableGoogleDocs) return;
        const iframe = findGoogleDocsTextEventIframe(this.doc);
        if (iframe && (iframe !== this.gdocsIframeEl || iframe.contentDocument !== this.gdocsIframeDoc)) {
          this.attachGoogleDocsIframeBridge();
        }
      });
      this.gdocsObserver.observe(this.doc.body ?? this.doc.documentElement, {
        childList: true,
        subtree: true,
      });
    }
  }

  private attachGoogleDocsIframeBridge(): void {
    if (!this.settings.enableGoogleDocs) return;
    const iframe = findGoogleDocsTextEventIframe(this.doc);
    if (!iframe) return;

    if (this.gdocsIframeEl && this.gdocsIframeEl !== iframe) {
      this.gdocsIframeEl.removeEventListener('load', this.onGdocsIframeLoad);
    }
    this.gdocsIframeEl = iframe;
    iframe.removeEventListener('load', this.onGdocsIframeLoad);
    iframe.addEventListener('load', this.onGdocsIframeLoad);

    let iframeDoc: Document | null = null;
    try {
      iframeDoc = iframe.contentDocument;
    } catch {
      iframeDoc = null;
    }
    if (!iframeDoc || iframeDoc === this.gdocsIframeDoc) {
      return;
    }

    if (this.gdocsIframeDoc) {
      this.gdocsIframeDoc.removeEventListener('focusin', this.onFocusIn, true);
      this.gdocsIframeDoc.removeEventListener('focusout', this.onFocusOut, true);
      this.gdocsIframeDoc.removeEventListener('keydown', this.onKeyDown, true);
      this.gdocsIframeDoc.removeEventListener('keyup', this.onKeyUp, true);
    }

    this.gdocsIframeDoc = iframeDoc;
    const target = findGoogleDocsInputTarget(this.doc);

    iframeDoc.addEventListener('focusin', this.onFocusIn, true);
    iframeDoc.addEventListener('focusout', this.onFocusOut, true);
    iframeDoc.addEventListener('keydown', this.onKeyDown, true);
    iframeDoc.addEventListener('keyup', this.onKeyUp, true);

    const iframeActive = getDeepActiveElement(iframeDoc);
    if (
      target &&
      (iframeActive === target ||
        (iframeActive && target.contains(iframeActive)) ||
        getDeepActiveElement(this.doc) === iframe)
    ) {
      this.handleElementFocused(target);
    }
  }

  private detachGoogleDocsIframeBridge(): void {
    if (this.gdocsObserver) {
      this.gdocsObserver.disconnect();
      this.gdocsObserver = null;
    }
    if (this.gdocsIframeEl) {
      this.gdocsIframeEl.removeEventListener('load', this.onGdocsIframeLoad);
      this.gdocsIframeEl = null;
    }
    if (this.gdocsIframeDoc) {
      this.gdocsIframeDoc.removeEventListener('focusin', this.onFocusIn, true);
      this.gdocsIframeDoc.removeEventListener('focusout', this.onFocusOut, true);
      this.gdocsIframeDoc.removeEventListener('keydown', this.onKeyDown, true);
      this.gdocsIframeDoc.removeEventListener('keyup', this.onKeyUp, true);
      this.gdocsIframeDoc = null;
    }
  }

  private invalidateGoogleDocsShadowClauses(target: HTMLElement): void {
    if (this.activeClause?.element === target) {
      this.pruneTrackedClause(this.activeClause);
      this.activeClause = null;
      this.activeClauseJustTyped = false;
    }
    const history = this.clauseHistory.get(target);
    if (history) {
      for (const c of history) {
        this.pruneTrackedClause(c);
      }
      this.clauseHistory.delete(target);
    }
  }

  private syncGoogleDocsNativeKey(target: HTMLElement, e: KeyboardEvent): void {
    if (!isGoogleDocsInputElement(target)) return;
    const kept = googleDocsAdapter.handleNativeKey(
      target,
      e.key,
      e.metaKey || e.ctrlKey || e.altKey,
      e.shiftKey
    );
    if (!kept) {
      this.invalidateGoogleDocsShadowClauses(target);
    }
  }

  registerUiContainer(el: HTMLElement | null | undefined): void {
    if (el) {
      this.uiContainers.add(el);
    }
  }

  refreshContextNow(): void {
    this.refreshWebpageContextNow(this.activeElement ?? getDeepActiveElement(this.doc));
  }

  private touchMode = false;

  setTouchMode(enabled: boolean): void {
    this.touchMode = Boolean(enabled);
    this.decoder.setTouchMode(this.touchMode);
    this.decoder.setEnableNeighborKeyCorrection(this.touchMode);
  }

  setLexicon(data: LexiconData): void {
    setHeuristicEnglishLexicon(data.english);
    this.decoder = new JointDecoder(data, this.userLexicon, {
      pinyinScheme: this.settings.pinyinScheme,
      fuzzyPinyin: this.settings.fuzzyPinyin ?? [],
      touchMode: this.touchMode,
      enableNeighborKeyCorrection: this.touchMode,
    });
    this.decoder.setHotwords(this.hotwords);
    if (this.mounted) {
      this.refreshWebpageContextNow(this.activeElement ?? getDeepActiveElement(this.doc));
    }
  }

  async loadLexiconAsync(url: string): Promise<void> {
    const data = await loadLexiconFromUrl(url);
    this.setLexicon(data);
  }

  applySettings(next: VoidInputSettings): void {
    const prevEnableGoogleDocs = this.settings.enableGoogleDocs;
    const prevScheme = this.decoder.getPinyinScheme();
    const prevBackend = this.settings.aiBackend;
    this.settings = {
      ...DEFAULT_SETTINGS,
      ...next,
      enableGoogleDocs: Boolean(next.enableGoogleDocs),
    };
    if (prevEnableGoogleDocs && !this.settings.enableGoogleDocs) {
      this.gdocsSessionGen += 1;
      const gdocsIframeTarget = this.gdocsIframeDoc
        ? ((this.gdocsIframeDoc.querySelector('[contenteditable="true"]') as HTMLElement | null) ??
            (this.gdocsIframeDoc.querySelector('[contenteditable]') as HTMLElement | null) ??
            this.gdocsIframeDoc.body ??
            findGoogleDocsInputTarget(this.gdocsIframeDoc))
        : null;
      const candidateGdocsTargets = [
        this.activeElement,
        this.activeClause?.element ?? null,
        this.previewSession?.clause.element ?? null,
        findGoogleDocsInputTarget(this.doc),
        gdocsIframeTarget,
      ];
      const gdocsTargets: HTMLElement[] = [];
      const seenGdocsTargets = new Set<HTMLElement>();
      for (const cand of candidateGdocsTargets) {
        if (
          cand &&
          !seenGdocsTargets.has(cand) &&
          (isGoogleDocsInputElement(cand) || cand === gdocsIframeTarget)
        ) {
          seenGdocsTargets.add(cand);
          gdocsTargets.push(cand);
        }
      }

      const onGdocsSession =
        isGoogleDocsUrl(this.getEffectiveDocUrl()) ||
        gdocsTargets.length > 0 ||
        this.gdocsIframeDoc !== null ||
        this.gdocsIframeEl !== null ||
        this.gdocsObserver !== null ||
        Boolean(this.cachedGdocsPlainText) ||
        this.gdocsFetchInFlight;

      if (onGdocsSession) {
        if (this.rescoreTimer !== null) {
          clearTimeout(this.rescoreTimer);
          this.rescoreTimer = null;
        }
        if (this.idlePatchTimer !== null) {
          clearTimeout(this.idlePatchTimer);
          this.idlePatchTimer = null;
        }
        if (this.retainedRefreshTimer !== null) {
          clearTimeout(this.retainedRefreshTimer);
          this.retainedRefreshTimer = null;
        }
        if (this.learningFlushTimer !== null) {
          clearTimeout(this.learningFlushTimer);
          this.learningFlushTimer = null;
        }
        for (const timer of this.followUpTimers) {
          clearTimeout(timer);
        }
        this.followUpTimers.clear();
        this.cancelAllNativeDeleteReconciles();
        this.pendingMouseClickPopup = null;
        this.shiftDetector.cancel();
        this.reselectShiftDetector.cancel();

        // Clear pending patches/learnings before tearing down activeClause/previewSession
        // so disable never dispatches synthetic writes into Google Docs.
        this.pendingPatches.clear();
        this.pendingLearningClauses.clear();

        if (this.previewSession) {
          if (isGoogleDocsInputElement(this.previewSession.clause.element)) {
            this.previewSession = null;
            this.reselectBar.hide();
          } else {
            this.cancelPreviewSession();
          }
        } else {
          this.reselectBar.hide();
        }
        if (this.activeClause?.ghostKey) {
          this.clearPendingGhostKey();
        }
        if (this.activeClause) {
          if (isGoogleDocsInputElement(this.activeClause.element)) {
            this.pruneTrackedClause(this.activeClause);
            this.activeClause = null;
            this.activeClauseJustTyped = false;
          } else {
            this.commitActiveClause();
          }
        }
        for (const gdocsTarget of gdocsTargets) {
          googleDocsAdapter.resetShadowState(gdocsTarget, true);
          this.invalidateGoogleDocsShadowClauses(gdocsTarget);
        }
        this.activeClause = null;
        this.activeClauseJustTyped = false;
        this.pendingEnglishSwitch = null;
        this.activeElement = null;
        this.caretIndicator.hide();
        this.reselectBar.hide();
        this.hotwords = {
          zhMap: {},
          enMap: {},
          customEnMap: {},
          pageSummary: '',
          domainKind: 'generic',
          extractedAt: 0,
        };
        this.decoder.setHotwords(this.hotwords);
      }
      this.detachGoogleDocsIframeBridge();
      this.cachedGdocsPlainText = '';
      this.lastGdocsExportFetchAt = 0;
      this.gdocsFetchInFlight = false;
    } else if (!prevEnableGoogleDocs && this.settings.enableGoogleDocs) {
      if (this.mounted && this.listenersAttached) {
        this.initGoogleDocsBridgeIfNeeded();
      }
    }
    if (
      prevBackend !== this.settings.aiBackend &&
      this.settings.aiBackend !== 'openjev' &&
      this.settings.aiBackend !== 'auto'
    ) {
      this.clearRescoreJobQueue();
      if (this.lastBackendUsed === 'openjev') {
        this.lastBackendUsed = undefined;
      }
    }
    if (this.settings.pinyinScheme !== prevScheme) {
      this.clearRescoreJobQueue();
      if (this.rescoreTimer !== null) {
        clearTimeout(this.rescoreTimer);
        this.rescoreTimer = null;
      }
      if (this.idlePatchTimer !== null) {
        clearTimeout(this.idlePatchTimer);
        this.idlePatchTimer = null;
      }
      if (this.retainedRefreshTimer !== null) {
        clearTimeout(this.retainedRefreshTimer);
        this.retainedRefreshTimer = null;
      }
      for (const timer of this.followUpTimers) {
        clearTimeout(timer);
      }
      this.followUpTimers.clear();
      this.cancelAllNativeDeleteReconciles();
      if (this.previewSession) {
        this.cancelPreviewSession();
      } else {
        this.reselectBar.hide();
      }
      this.flushPendingLearnings(true);
      this.pendingPatches.clear();
      if (this.activeClause) {
        this.commitActiveClause();
      }
      this.pendingPatches.clear();
      this.clauseHistory = new WeakMap<HTMLElement, ActiveClause[]>();
      this.pendingEnglishSwitch = null;
      if (this.activeElement) {
        this.editorAdapter.updateUncertainHighlights(this.activeElement, []);
      }
      this.decoder.setPinyinScheme(this.settings.pinyinScheme);
    }
    this.decoder.setFuzzyPinyin(this.settings.fuzzyPinyin ?? []);
    this.stateManager.setDefaultActive(this.settings.defaultActive);
    this.shiftDetector.setEnabledHotkeys(this.getEffectiveToggleHotkeys());
    this.reselectShiftDetector.setEnabledHotkeys(
      this.isShiftReselectEnabled() ? ['shift-tap'] : []
    );
    this.lastContextRefreshAt = 0; // force refresh on settings change (e.g. custom hotwords)
    this.scheduleWebpageContextRefresh(this.activeElement, true);
  }

  getStateSnapshot(): TabImeStateSnapshot {
    const mode = this.stateManager.getEffectiveMode(this.activeElement);
    const hotwordCount =
      Object.keys(this.hotwords.zhMap).length + Object.keys(this.hotwords.enMap).length;
    return {
      scopeKey: this.stateManager.getScopeKey(),
      mode,
      active: this.stateManager.isActive(),
      isPwa: this.stateManager.isPwa,
      pageTitle: this.doc.title || this.stateManager.getScopeKey(),
      hotwordCount,
      lastBackend: this.lastBackendUsed,
      lastLatencyMs: this.lastLatencyMs,
    };
  }

  private logDebug(tag: string, detail: string): void {
    const now = new Date();
    const hh = String(now.getHours()).padStart(2, '0');
    const mm = String(now.getMinutes()).padStart(2, '0');
    const ss = String(now.getSeconds()).padStart(2, '0');
    const ms = String(now.getMilliseconds()).padStart(3, '0');
    this.debugEvents.push(`${hh}:${mm}:${ss}.${ms} [${tag}] ${detail}`);
    if (this.debugEvents.length > MAX_DEBUG_LOG_EVENTS) {
      this.debugEvents.splice(0, this.debugEvents.length - MAX_DEBUG_LOG_EVENTS);
    }
  }

  getDebugLogSnapshot(): DebugLogSnapshot {
    const el = this.activeElement;
    const version =
      typeof chrome !== 'undefined' && chrome.runtime?.getManifest
        ? chrome.runtime.getManifest().version
        : 'dev';
    const editorTag = el
      ? `${el.tagName.toLowerCase()}${el.getAttribute('role') ? `[role=${el.getAttribute('role')}]` : ''}`
      : this.lastEditorMeta?.tag ?? 'none';
    const isContentEditable = el
      ? Boolean(el.isContentEditable || isContentEditableElement(el))
      : Boolean(this.lastEditorMeta?.isContentEditable);
    return {
      version,
      scopeKey: this.stateManager.getScopeKey(),
      editorTag,
      isContentEditable,
      active: this.stateManager.isActive(),
      events: [...this.debugEvents],
    };
  }

  getActiveClause(): ActiveClause | null {
    return this.activeClause;
  }

  getTrackedClauses(el: HTMLElement): ActiveClause[] {
    const host = this.editorAdapter.getHostElement(el);
    const list: ActiveClause[] = [];
    if (this.activeClause && this.activeClause.element === host) {
      list.push(this.activeClause);
    }
    const hist = this.clauseHistory.get(host);
    if (hist) {
      for (let i = hist.length - 1; i >= 0; i--) {
        if (hist[i] !== this.activeClause) {
          list.push(hist[i]);
        }
      }
    }
    return list;
  }

  getReselectBar(): ReselectBar {
    return this.reselectBar;
  }

  getCaretIndicator(): CaretIndicator {
    return this.caretIndicator;
  }

  getStateManager(): AppStateManager {
    return this.stateManager;
  }

  getDecoder(): JointDecoder {
    return this.decoder;
  }

  async handleToggleActivation(explicitActive?: boolean): Promise<TabImeStateSnapshot> {
    this.lastZhSyllableLandedAt = 0;
    if (this.previewSession) {
      this.confirmPreviewSession();
    }
    if (this.activeClause) {
      this.commitActiveClause();
    }
    const nextActive =
      typeof explicitActive === 'boolean' ? explicitActive : !this.stateManager.isActive();
    if (!nextActive) {
      this.clearRescoreJobQueue();
    }
    await this.stateManager.setActive(nextActive, {
      title: this.doc.title || undefined,
    });

    if (this.activeElement && !this.isGoogleDocsBlocked(this.activeElement)) {
      const mode = this.stateManager.getEffectiveMode(this.activeElement);
      this.caretIndicator.showPulse(this.activeElement, mode, this.settings.caretIndicatorStyle);
    }
    return this.getStateSnapshot();
  }

  private refreshWebpageContextNow(target: Element | null): void {
    try {
      const currentUrl = this.getEffectiveDocUrl();
      if (!this.settings.enableGoogleDocs && isGoogleDocsUrl(currentUrl)) {
        this.lastContextRefreshAt = Date.now();
        this.lastContextUrl = currentUrl;
        return;
      }
      this.hotwords = extractWebpageContext(
        this.doc,
        target,
        this.settings.customHotwords,
        this.decoder.getEnglishLexicon(),
        this.settings.pinyinScheme
      );
      const activeGdocsEl =
        target && isGoogleDocsInputElement(target)
          ? (target as HTMLElement)
          : this.activeElement && isGoogleDocsInputElement(this.activeElement)
            ? this.activeElement
            : null;
      const isGdocs =
        isGoogleDocsUrl(currentUrl) ||
        Boolean(activeGdocsEl) ||
        Boolean(findGoogleDocsTextEventIframe(this.doc));

      if (this.settings.enableGoogleDocs && isGdocs) {
        const a11yText = collectGoogleDocsAccessibilityText(this.doc);
        const sessionHistory = activeGdocsEl
          ? googleDocsAdapter.getSessionHistory(activeGdocsEl)
          : '';
        const combined = [this.cachedGdocsPlainText, a11yText, sessionHistory]
          .filter(Boolean)
          .join('\n');
        if (combined) {
          this.hotwords = mergePlainTextIntoHotwords(
            this.hotwords,
            combined,
            this.settings.customHotwords,
            this.decoder.getEnglishLexicon(),
            this.settings.pinyinScheme
          );
        }
        if (
          isGoogleDocsUrl(currentUrl) &&
          !this.gdocsFetchInFlight &&
          Date.now() - this.lastGdocsExportFetchAt >= GDOCS_EXPORT_COOLDOWN_MS
        ) {
          this.gdocsFetchInFlight = true;
          this.lastGdocsExportFetchAt = Date.now();
          const fetchGen = this.gdocsSessionGen;
          void fetchGoogleDocPlainText(currentUrl, this.gdocsFetch)
            .then((exported) => {
              if (
                !this.mounted ||
                !this.settings.enableGoogleDocs ||
                fetchGen !== this.gdocsSessionGen ||
                !exported
              ) {
                return;
              }
              this.cachedGdocsPlainText = exported;
              const liveHistory =
                this.activeElement && isGoogleDocsInputElement(this.activeElement)
                  ? googleDocsAdapter.getSessionHistory(this.activeElement)
                  : '';
              const nextCombined = [exported, collectGoogleDocsAccessibilityText(this.doc), liveHistory]
                .filter(Boolean)
                .join('\n');
              this.hotwords = mergePlainTextIntoHotwords(
                this.hotwords,
                nextCombined,
                this.settings.customHotwords,
                this.decoder.getEnglishLexicon(),
                this.settings.pinyinScheme
              );
              this.decoder.setHotwords(this.hotwords);
            })
            .catch(() => {
              // Ignore blocked/offline export gracefully; fallback context stays active
            })
            .finally(() => {
              if (fetchGen === this.gdocsSessionGen) {
                this.gdocsFetchInFlight = false;
              }
            });
        }
      }

      this.decoder.setHotwords(this.hotwords);
      this.lastContextRefreshAt = Date.now();
      this.lastContextUrl = currentUrl;
    } catch {
      // Ignore context extraction errors in partial DOMs
    }
  }

  /**
   * Schedule context extraction asynchronously in idle time with a 4s cooldown
   * so focusing inputs on complex SPAs never causes input lag.
   */
  private scheduleWebpageContextRefresh(target: Element | null, force = false): void {
    const currentUrl = this.doc.location?.href || this.doc.URL || '';
    if (
      !force &&
      currentUrl === this.lastContextUrl &&
      Date.now() - this.lastContextRefreshAt < CONTEXT_REFRESH_COOLDOWN_MS
    ) {
      return;
    }

    const win = this.doc.defaultView as
      | (Window & {
          requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
          cancelIdleCallback?: (id: number) => void;
        })
      | null;

    if (this.contextIdleHandle !== null) {
      if (win?.cancelIdleCallback) {
        win.cancelIdleCallback(this.contextIdleHandle);
      } else {
        clearTimeout(this.contextIdleHandle);
      }
      this.contextIdleHandle = null;
    }

    const run = (): void => {
      this.contextIdleHandle = null;
      if (!this.mounted) return;
      this.refreshWebpageContextNow(target);
    };

    if (win && typeof win.requestIdleCallback === 'function') {
      this.contextIdleHandle = win.requestIdleCallback(run, { timeout: 500 });
    } else {
      this.contextIdleHandle = setTimeout(run, 0) as unknown as number;
    }
  }

  private clearTimers(): void {
    if (this.rescoreTimer !== null) {
      clearTimeout(this.rescoreTimer);
      this.rescoreTimer = null;
    }
    if (this.stabilizeTimer !== null) {
      clearTimeout(this.stabilizeTimer);
      this.stabilizeTimer = null;
    }
    if (this.idlePatchTimer !== null) {
      clearTimeout(this.idlePatchTimer);
      this.idlePatchTimer = null;
    }
    if (this.retainedRefreshTimer !== null) {
      clearTimeout(this.retainedRefreshTimer);
      this.retainedRefreshTimer = null;
    }
    if (this.learningFlushTimer !== null) {
      clearTimeout(this.learningFlushTimer);
      this.learningFlushTimer = null;
    }
    for (const timer of this.followUpTimers) {
      clearTimeout(timer);
    }
    this.followUpTimers.clear();
    for (const timer of this.midSentenceDeleteTimers.values()) {
      clearTimeout(timer);
    }
    this.midSentenceDeleteTimers.clear();
    for (const cleanup of this.collapsedDeleteReconcilers.values()) {
      cleanup();
    }
    this.collapsedDeleteReconcilers.clear();
    this.clearRescoreJobQueue();
    this.cancelAllNativeDeleteReconciles();
    if (this.contextIdleHandle !== null) {
      const win = this.doc.defaultView as
        | (Window & { cancelIdleCallback?: (id: number) => void })
        | null;
      if (win?.cancelIdleCallback) {
        win.cancelIdleCallback(this.contextIdleHandle);
      } else {
        clearTimeout(this.contextIdleHandle);
      }
      this.contextIdleHandle = null;
    }
  }

  private isChineseBearingClause(clause: ActiveClause): boolean {
    const CJK_RE = /[\u4e00-\u9fff]/;
    return clause.segments.some(
      (s) => s.lang === 'zh' || s.alternatives.some((alt) => CJK_RE.test(alt))
    );
  }

  private recordClauseInHistory(clause: ActiveClause): void {
    if (clause.segments.length === 0 || clause.renderedLength === 0) return;
    this.markClauseSurfacedUserWords(clause);
    let hist = this.clauseHistory.get(clause.element);
    if (!hist) {
      hist = [];
      this.clauseHistory.set(clause.element, hist);
    }
    if (!hist.includes(clause)) {
      hist.push(clause);
      while (hist.length > MAX_HISTORY_CLAUSES_PER_ELEMENT) {
        const evictIdx = hist.findIndex((c) => !this.isChineseBearingClause(c));
        hist.splice(evictIdx >= 0 ? evictIdx : 0, 1);
      }
    }
  }

  /** Shift anchorOffset of all tracked clauses in the same block after `editedClause` when its length changes */
  private shiftSubsequentClauses(
    editedClause: ActiveClause,
    delta: number,
    isInitialInsert = false,
    editBoundaryOffset?: number,
    deleteEndOffset?: number
  ): void {
    if (delta === 0) return;
    const host = editedClause.element;
    const editedBlock = editedClause.blockElement ?? null;
    const all = this.getTrackedClauses(host);
    const hist = this.clauseHistory.get(host) ?? [];
    const editedIdx = hist.indexOf(editedClause);
    const editedChron = editedClause === this.activeClause ? hist.length : editedIdx;
    const splitClauses: ActiveClause[] = [];

    for (const c of all) {
      if (c === editedClause) continue;
      if ((c.blockElement ?? null) !== editedBlock) continue;
      if (c.anchorOffset > editedClause.anchorOffset) {
        c.anchorOffset = Math.max(0, c.anchorOffset + delta);
      } else if (c.anchorOffset === editedClause.anchorOffset) {
        const cIdx = hist.indexOf(c);
        const cChron = c === this.activeClause ? hist.length : cIdx;
        const isSubsequentAtSameAnchor =
          (isInitialInsert && c.renderedLength > 0) ||
          (editedChron >= 0 && cChron > editedChron);
        if (isSubsequentAtSameAnchor) {
          c.anchorOffset = Math.max(0, c.anchorOffset + delta);
        }
      } else if (
        c.anchorOffset < editedClause.anchorOffset &&
        c.anchorOffset + c.renderedLength > editedClause.anchorOffset
      ) {
        splitClauses.push(c);
      }
    }

    const boundaryOffset =
      editBoundaryOffset ?? editedClause.anchorOffset + editedClause.renderedLength;
    const delStart =
      deleteEndOffset !== undefined
        ? boundaryOffset
        : delta < 0
          ? Math.max(editedClause.anchorOffset, boundaryOffset + delta)
          : boundaryOffset;
    const delEnd = deleteEndOffset ?? boundaryOffset;

    this.saveAndShiftSurvivingPins(
      host,
      editedBlock,
      delStart,
      delEnd,
      delta,
      splitClauses
    );

    // Prune split history clauses once their surviving pins are persisted so subsequent
    // keystrokes do not repeatedly re-extract and re-shift stale pins.
    if (splitClauses.length > 0 && hist.length > 0) {
      const splitSet = new Set(splitClauses);
      for (const c of splitClauses) {
        this.pruneTrackedClause(c);
      }
      const nextHist = hist.filter((c) => !splitSet.has(c));
      if (nextHist.length > 0) {
        this.clauseHistory.set(host, nextHist);
      } else {
        this.clauseHistory.delete(host);
      }
    }
  }

  private getBlockPinMap(
    host: HTMLElement,
    block: HTMLElement | null,
    create = false
  ): Map<number, string> | null {
    let byBlock = this.survivingPinsByHost.get(host);
    if (!byBlock) {
      if (!create) return null;
      byBlock = new Map();
      this.survivingPinsByHost.set(host, byBlock);
    }
    let pinMap = byBlock.get(block);
    if (!pinMap) {
      if (!create) return null;
      pinMap = new Map();
      byBlock.set(block, pinMap);
    }
    return pinMap;
  }

  private extractPinsFromSegments(
    segments: ReadonlyArray<DecodedSegment>,
    spans: ReadonlyArray<RenderedSpan>,
    anchorOffset: number
  ): Array<{ absOffset: number; ch: string }> {
    const out: Array<{ absOffset: number; ch: string }> = [];
    for (let i = 0; i < segments.length && i < spans.length; i++) {
      const seg = segments[i];
      const sp = spans[i];
      if (!seg || !sp || seg.lang === 'punct' || seg.lang === 'raw') continue;
      if (seg.synthesizedFromDom && !seg.userLocked) continue;
      const chars = [...seg.text];
      const entries = seg.pinnedChars ? Object.entries(seg.pinnedChars) : [];
      if (entries.length > 0) {
        for (const [k, ch] of entries) {
          const rel = Number(k);
          if (Number.isInteger(rel) && rel >= 0 && rel < chars.length && ch) {
            let off = anchorOffset + sp.start;
            for (let cIdx = 0; cIdx < rel; cIdx++) off += chars[cIdx].length;
            out.push({ absOffset: off, ch });
          }
        }
      } else if (seg.userLocked) {
        let off = anchorOffset + sp.start;
        for (const ch of chars) {
          out.push({ absOffset: off, ch });
          off += ch.length;
        }
      }
    }
    return out;
  }

  private extractUserPinsFromClause(
    clause: ActiveClause
  ): Array<{ absOffset: number; ch: string }> {
    return this.extractPinsFromSegments(clause.segments, clause.spans, clause.anchorOffset);
  }

  private saveAndShiftSurvivingPins(
    host: HTMLElement,
    block: HTMLElement | null,
    delStart: number,
    delEnd: number,
    delta: number,
    overlappedClauses: ReadonlyArray<ActiveClause> = []
  ): void {
    const existing = this.getBlockPinMap(host, block, overlappedClauses.length > 0);
    if (!existing) return;

    const shifted = new Map<number, string>();
    for (const [off, ch] of existing.entries()) {
      if (off < delStart) {
        shifted.set(off, ch);
      } else if (off >= delEnd) {
        const nextOff = off + delta;
        if (nextOff >= 0) shifted.set(nextOff, ch);
      }
    }
    for (const c of overlappedClauses) {
      for (const { absOffset, ch } of this.extractUserPinsFromClause(c)) {
        if (absOffset < delStart) {
          shifted.set(absOffset, ch);
        } else if (absOffset >= delEnd) {
          const nextOff = absOffset + delta;
          if (nextOff >= 0) shifted.set(nextOff, ch);
        }
      }
    }

    existing.clear();
    for (const [k, v] of shifted) {
      existing.set(k, v);
    }
  }

  private collectAllBlockUserPins(
    host: HTMLElement,
    block: HTMLElement | null,
    blockText: string
  ): Map<number, string> {
    const pins = new Map<number, string>();
    const saved = this.getBlockPinMap(host, block, false);
    if (saved) {
      for (const [off, ch] of Array.from(saved.entries())) {
        if (off >= 0 && blockText.slice(off, off + ch.length) === ch) {
          pins.set(off, ch);
        } else {
          saved.delete(off);
        }
      }
    }
    const hist = this.clauseHistory.get(host) ?? [];
    for (const c of hist) {
      if ((c.blockElement ?? null) !== block) continue;
      if (!this.ensureClauseSyncedWithDom(c, blockText, false)) continue;
      for (const { absOffset, ch } of this.extractUserPinsFromClause(c)) {
        if (absOffset >= 0 && blockText.slice(absOffset, absOffset + ch.length) === ch) {
          pins.set(absOffset, ch);
        }
      }
    }
    return pins;
  }

  private collectAllBlockTypedReadings(
    host: HTMLElement,
    block: HTMLElement | null,
    blockText: string
  ): Map<number, TypedCharReading> {
    const readings = new Map<number, TypedCharReading>();
    const lex = this.decoder.getLexiconData();
    const hist = this.clauseHistory.get(host) ?? [];
    for (const c of hist) {
      if ((c.blockElement ?? null) !== block) continue;
      if (!this.ensureClauseSyncedWithDom(c, blockText, false)) continue;
      for (const { absOffset, reading } of extractTypedReadingsFromSegments(
        c.segments,
        c.spans,
        c.anchorOffset,
        this.decoder,
        lex
      )) {
        if (
          absOffset >= 0 &&
          blockText.slice(absOffset, absOffset + reading.ch.length) === reading.ch
        ) {
          readings.set(absOffset, reading);
        }
      }
    }
    return readings;
  }

  private recordSurvivingClausePins(
    host: HTMLElement,
    block: HTMLElement | null,
    clause: ActiveClause
  ): void {
    const pins = this.extractUserPinsFromClause(clause);
    if (pins.length === 0) return;
    const map = this.getBlockPinMap(host, block, true)!;
    for (const { absOffset, ch } of pins) {
      map.set(absOffset, ch);
    }
  }

  private isNodeStrictlyBetween(a: Node, b: Node, candidate: Node): boolean {
    if (a.contains(candidate) || b.contains(candidate)) return false;
    const afterA = (a.compareDocumentPosition(candidate) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
    const beforeB = (candidate.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
    return afterA && beforeB;
  }

  private pruneTrackedClause(clause: ActiveClause): void {
    clause.revision += 1;
    resetClauseFixedPointState(clause);
    this.pendingPatches.delete(clause);
    this.pendingLearningClauses.delete(clause);
    clause.learningDirty = false;
    for (let i = this.rescoreJobQueue.length - 1; i >= 0; i--) {
      if (this.rescoreJobQueue[i].clause === clause) {
        this.rescoreJobQueue.splice(i, 1);
      }
    }
    this.deferredCrossClauseRetries.delete(clause);
    this.pendingPass2PolishRev.delete(clause);
  }

  private buildPreSelectionClausePlan(
    host: HTMLElement,
    selInfo: SelectionRangeInfo
  ): Array<{ clause: ActiveClause; action: 'prune' | 'after-single' | 'after-merged-tail' }> {
    const hist = this.clauseHistory.get(host);
    if (!hist || hist.length === 0) return [];
    const plan: Array<{
      clause: ActiveClause;
      action: 'prune' | 'after-single' | 'after-merged-tail';
    }> = [];

    if (selInfo.kind === 'input' || !selInfo.multiBlock) {
      const selBlock = selInfo.kind === 'contenteditable' ? selInfo.block : null;
      for (const c of hist) {
        if ((c.blockElement ?? null) !== selBlock) continue;
        const cStart = c.anchorOffset;
        const cEnd = c.anchorOffset + c.renderedLength;
        if (cEnd > selInfo.start && cStart < selInfo.end) {
          plan.push({ clause: c, action: 'prune' });
        } else if (cStart >= selInfo.end) {
          plan.push({ clause: c, action: 'after-single' });
        }
      }
      return plan;
    }

    const selStartBlock = selInfo.block;
    const selEndBlock = selInfo.endBlock;
    for (const c of hist) {
      if (!c.blockElement || c.blockElement === host) {
        if (selStartBlock === host || selEndBlock === host) {
          plan.push({ clause: c, action: 'prune' });
        }
      } else if (c.blockElement === selStartBlock) {
        if (c.anchorOffset + c.renderedLength > selInfo.start) {
          plan.push({ clause: c, action: 'prune' });
        }
      } else if (c.blockElement === selEndBlock) {
        if (c.anchorOffset < selInfo.endInEndBlock) {
          plan.push({ clause: c, action: 'prune' });
        } else {
          plan.push({ clause: c, action: 'after-merged-tail' });
        }
      } else if (this.isNodeStrictlyBetween(selStartBlock, selEndBlock, c.blockElement)) {
        plan.push({ clause: c, action: 'prune' });
      }
    }
    return plan;
  }

  private applySelectionClausePlan(
    host: HTMLElement,
    plan: Array<{ clause: ActiveClause; action: 'prune' | 'after-single' | 'after-merged-tail' }>,
    selInfo: SelectionRangeInfo,
    replacementLen: number,
    survivingStartBlock: HTMLElement | null
  ): void {
    if (plan.length === 0) return;
    const hist = this.clauseHistory.get(host);
    if (!hist) return;

    const toPrune = new Set<ActiveClause>();
    const singleDelta = replacementLen - (selInfo.end - selInfo.start);
    const tailShiftAnchor =
      selInfo.kind === 'contenteditable' && selInfo.multiBlock
        ? selInfo.start + replacementLen - selInfo.endInEndBlock
        : 0;

    for (const item of plan) {
      if (item.action === 'prune') {
        this.pruneTrackedClause(item.clause);
        toPrune.add(item.clause);
      } else if (item.action === 'after-single') {
        item.clause.anchorOffset = Math.max(0, item.clause.anchorOffset + singleDelta);
      } else if (
        item.action === 'after-merged-tail' &&
        selInfo.kind === 'contenteditable' &&
        selInfo.multiBlock
      ) {
        item.clause.blockElement = survivingStartBlock ?? selInfo.block;
        item.clause.anchorOffset = Math.max(0, item.clause.anchorOffset + tailShiftAnchor);
      }
    }

    if (toPrune.size > 0) {
      const nextHist = hist.filter((c) => !toPrune.has(c));
      if (nextHist.length > 0) {
        this.clauseHistory.set(host, nextHist);
      } else {
        this.clauseHistory.delete(host);
      }
    }
  }

  private retireActiveClauseBeforeSelectionEdit(): void {
    this.lastZhSyllableLandedAt = 0;
    this.pendingMouseClickPopup = null;
    this.suppressPreviewCloseUntil = 0;
    this.lastProgrammaticCaret = null;
    this.pendingEnglishSwitch = null;
    if (this.rescoreTimer !== null) {
      clearTimeout(this.rescoreTimer);
      this.rescoreTimer = null;
    }
    if (this.previewSession) {
      this.confirmPreviewSession();
    } else {
      this.reselectBar.hide();
    }
    const prev = this.activeClause;
    if (prev) {
      if (prev.ghostKey) {
        prev.ghostKey = '';
        this.caretIndicator.hideGhostKey();
      }
      this.pendingPatches.delete(prev);
      if (prev.tokens.length > 0 && prev.renderedLength > 0) {
        this.recordClauseInHistory(prev);
      }
      this.activeClause = null;
    }
    this.activeClauseJustTyped = false;
  }

  private clearPendingGhostKey(): boolean {
    this.clearQuanpinGhostSettle();
    const clause = this.activeClause;
    if (!clause || !clause.ghostKey) return false;
    clause.ghostKey = '';
    this.caretIndicator.hideGhostKey();
    if (clause.tokens.length === 0) {
      if (this.rescoreTimer !== null) {
        clearTimeout(this.rescoreTimer);
        this.rescoreTimer = null;
      }
      this.pendingPatches.delete(clause);
      this.activeClause = null;
      this.activeClauseJustTyped = false;
    } else {
      this.activeClauseJustTyped = true;
    }
    return true;
  }

  private bumpHostEditSeq(host: HTMLElement): number {
    const next = (this.hostEditSeq.get(host) ?? 0) + 1;
    this.hostEditSeq.set(host, next);
    return next;
  }

  private cancelNativeDeleteReconcile(el: HTMLElement): void {
    const host = this.editorAdapter.getHostElement(el);
    this.bumpHostEditSeq(host);
    const cleanup = this.nativeDeleteReconcilers.get(host);
    if (cleanup) {
      cleanup();
    }
    const delTimer = this.midSentenceDeleteTimers.get(host);
    if (delTimer !== undefined) {
      clearTimeout(delTimer);
      this.midSentenceDeleteTimers.delete(host);
    }
    const collapsedCleanup = this.collapsedDeleteReconcilers.get(host);
    if (collapsedCleanup) {
      collapsedCleanup();
    }
  }

  private cancelAllNativeDeleteReconciles(): void {
    for (const [host, cleanup] of Array.from(this.nativeDeleteReconcilers.entries())) {
      this.bumpHostEditSeq(host);
      cleanup();
    }
    this.nativeDeleteReconcilers.clear();
    for (const cleanup of Array.from(this.collapsedDeleteReconcilers.values())) {
      cleanup();
    }
    this.collapsedDeleteReconcilers.clear();
    for (const timer of this.midSentenceDeleteTimers.values()) {
      clearTimeout(timer);
    }
    this.midSentenceDeleteTimers.clear();
  }

  private handleNativeNonCollapsedSelectionDelete(el: HTMLElement): boolean {
    const host = this.editorAdapter.getHostElement(el);
    const selInfo = this.editorAdapter.getSelectionInfo(host);
    if (!selInfo || selInfo.isCollapsed) {
      return false;
    }

    this.cancelNativeDeleteReconcile(host);
    const prevClause = this.activeClause;
    this.retireActiveClauseBeforeSelectionEdit();
    const plan = this.buildPreSelectionClausePlan(host, selInfo);
    const pruneOnly = plan.filter((item) => item.action === 'prune');
    const shiftItems = plan
      .filter((item) => item.action !== 'prune')
      .map((item) => ({
        clause: item.clause,
        action: item.action,
        origAnchor: item.clause.anchorOffset,
        origBlock: item.clause.blockElement,
      }));
    if (pruneOnly.length > 0) {
      this.saveAndShiftSurvivingPins(
        host,
        selInfo.kind === 'contenteditable' ? selInfo.block : null,
        selInfo.start,
        selInfo.end,
        -(selInfo.end - selInfo.start),
        pruneOnly.map((item) => item.clause)
      );
      this.applySelectionClausePlan(host, pruneOnly, selInfo, 0, null);
    }
    if (pruneOnly.length > 0 || (prevClause && prevClause.element === host)) {
      this.updateHighlightsForElement(host);
    }

    const needPostDeleteSync =
      shiftItems.length > 0 ||
      pruneOnly.length > 0 ||
      (prevClause !== null && prevClause.element === host);
    if (!needPostDeleteSync) {
      return true;
    }

    const expectedEditSeq = this.bumpHostEditSeq(host);
    const beforeBlockText = selInfo.text.replace(/\u00A0/g, ' ');
    const beforeHostText =
      selInfo.kind === 'contenteditable'
        ? (host.textContent ?? '').replace(/\u00A0/g, ' ')
        : beforeBlockText;
    const expectedShrink = selInfo.end - selInfo.start;
    let reconciled = false;
    let cancelled = false;
    let fallbackTimer: ReturnType<typeof setTimeout> | null = null;
    let inputAttached = false;

    const isStale = (): boolean =>
      reconciled ||
      cancelled ||
      !this.mounted ||
      !host.isConnected ||
      (this.hostEditSeq.get(host) ?? 0) !== expectedEditSeq;

    const cleanup = (): void => {
      cancelled = true;
      if (inputAttached) {
        inputAttached = false;
        host.removeEventListener('input', onHostInput, true);
      }
      if (fallbackTimer !== null) {
        clearTimeout(fallbackTimer);
        this.followUpTimers.delete(fallbackTimer);
        fallbackTimer = null;
      }
      if (this.nativeDeleteReconcilers.get(host) === cleanup) {
        this.nativeDeleteReconcilers.delete(host);
      }
    };

    const runPostDeleteReconcile = (): boolean => {
      if (reconciled) return true;
      if (isStale()) {
        cleanup();
        return true;
      }

      if (selInfo.kind === 'input') {
        const afterText = (selInfo.host.value ?? '').replace(/\u00A0/g, ' ');
        if (afterText === beforeBlockText) {
          return false;
        }
        reconciled = true;
        const actualShrink = beforeBlockText.length - afterText.length;
        const shiftDelta =
          actualShrink === expectedShrink
            ? expectedShrink
            : actualShrink > 0 &&
                afterText ===
                  beforeBlockText.slice(0, selInfo.start) + beforeBlockText.slice(selInfo.end)
              ? expectedShrink
              : actualShrink > 0
                ? actualShrink
                : 0;
        if (shiftDelta > 0) {
          for (const item of shiftItems) {
            if (
              item.action === 'after-single' &&
              item.clause.anchorOffset === item.origAnchor &&
              item.clause.blockElement === item.origBlock
            ) {
              item.clause.anchorOffset = Math.max(0, item.origAnchor - shiftDelta);
            }
          }
        }
        const hist = this.clauseHistory.get(host);
        if (hist && hist.length > 0) {
          const invalid = new Set<ActiveClause>();
          for (const c of hist) {
            if (!this.ensureClauseSyncedWithDom(c, afterText, false)) {
              this.pruneTrackedClause(c);
              invalid.add(c);
            }
          }
          if (invalid.size > 0) {
            const nextHist = hist.filter((c) => !invalid.has(c));
            if (nextHist.length > 0) {
              this.clauseHistory.set(host, nextHist);
            } else {
              this.clauseHistory.delete(host);
            }
          }
        }
        this.updateHighlightsForElement(host);
        const selProbe = this.editorAdapter.getTextAndCaret(host);
        if (selProbe && shiftDelta > 0) {
          this.scheduleDebouncedMidSentenceDeleteWindow(
            host,
            null,
            selProbe.caretOffset,
            expectedEditSeq,
            pruneOnly.length > 0
          );
        }
        cleanup();
        return true;
      }

      const afterHostText = (host.textContent ?? '').replace(/\u00A0/g, ' ');
      const activeBlockNow = this.editorAdapter.getActiveBlock(host);
      if (!selInfo.multiBlock) {
        const liveBlock = selInfo.block.isConnected
          ? selInfo.block
          : activeBlockNow && activeBlockNow.isConnected
            ? activeBlockNow
            : null;
        const afterBlockText = liveBlock
          ? (this.editorAdapter.getBlockText(host, liveBlock) ?? '').replace(/\u00A0/g, ' ')
          : null;
        const domMutated =
          !selInfo.block.isConnected ||
          afterHostText !== beforeHostText ||
          (afterBlockText !== null && afterBlockText !== beforeBlockText);
        if (!domMutated) {
          return false;
        }
        reconciled = true;
        const actualShrink =
          afterBlockText !== null ? beforeBlockText.length - afterBlockText.length : 0;
        const shiftDelta =
          actualShrink === expectedShrink
            ? expectedShrink
            : actualShrink > 0
              ? actualShrink
              : 0;
        if (shiftDelta > 0) {
          for (const item of shiftItems) {
            if (
              item.action === 'after-single' &&
              item.clause.anchorOffset === item.origAnchor &&
              item.clause.blockElement === item.origBlock
            ) {
              if (liveBlock && item.clause.blockElement === selInfo.block) {
                item.clause.blockElement = liveBlock;
              }
              item.clause.anchorOffset = Math.max(0, item.origAnchor - shiftDelta);
            }
          }
        }
      } else {
        const domMutated =
          afterHostText !== beforeHostText ||
          !selInfo.block.isConnected ||
          !selInfo.endBlock.isConnected;
        if (!domMutated) {
          return false;
        }
        reconciled = true;
        const survivingStartBlock = selInfo.block.isConnected
          ? selInfo.block
          : activeBlockNow && activeBlockNow.isConnected
            ? activeBlockNow
            : selInfo.block;
        const endBlockMerged =
          !selInfo.endBlock.isConnected || selInfo.endBlock === survivingStartBlock;
        for (const item of shiftItems) {
          if (
            item.action !== 'after-merged-tail' ||
            item.clause.anchorOffset !== item.origAnchor ||
            item.clause.blockElement !== item.origBlock
          ) {
            continue;
          }
          if (endBlockMerged) {
            item.clause.blockElement = survivingStartBlock;
            item.clause.anchorOffset = Math.max(
              0,
              item.origAnchor + selInfo.start - selInfo.endInEndBlock
            );
          } else {
            item.clause.anchorOffset = Math.max(
              0,
              item.origAnchor - selInfo.endInEndBlock
            );
          }
        }
      }

      const hist = this.clauseHistory.get(host);
      if (hist && hist.length > 0) {
        const invalid = new Set<ActiveClause>();
        for (const c of hist) {
          if (
            c.blockElement &&
            !c.blockElement.isConnected &&
            activeBlockNow &&
            activeBlockNow.isConnected
          ) {
            const activeText = this.editorAdapter.getBlockText(host, activeBlockNow);
            this.tryRebindDetachedBlock(c, activeBlockNow, activeText);
          }
          if (c.blockElement && !c.blockElement.isConnected) {
            this.pruneTrackedClause(c);
            invalid.add(c);
            continue;
          }
          const cBlockText = c.blockElement
            ? this.editorAdapter.getBlockText(host, c.blockElement)
            : afterHostText;
          if (cBlockText === null || !this.ensureClauseSyncedWithDom(c, cBlockText, false)) {
            this.pruneTrackedClause(c);
            invalid.add(c);
          }
        }
        if (invalid.size > 0) {
          const nextHist = hist.filter((c) => !invalid.has(c));
          if (nextHist.length > 0) {
            this.clauseHistory.set(host, nextHist);
          } else {
            this.clauseHistory.delete(host);
          }
        }
      }
      this.updateHighlightsForElement(host);
      if (!selInfo.multiBlock) {
        const liveBlk = selInfo.block.isConnected
          ? selInfo.block
          : activeBlockNow && activeBlockNow.isConnected
            ? activeBlockNow
            : null;
        const posAfter = this.editorAdapter.getTextAndCaret(host);
        if (posAfter) {
          this.scheduleDebouncedMidSentenceDeleteWindow(
            host,
            liveBlk,
            posAfter.caretOffset,
            expectedEditSeq,
            pruneOnly.length > 0
          );
        }
      }
      cleanup();
      return true;
    };

    const onHostInput = (): void => {
      if (inputAttached) {
        inputAttached = false;
        host.removeEventListener('input', onHostInput, true);
      }
      if (isStale()) {
        cleanup();
        return;
      }
      if (runPostDeleteReconcile()) {
        cleanup();
      }
    };

    inputAttached = true;
    host.addEventListener('input', onHostInput, true);
    this.nativeDeleteReconcilers.set(host, cleanup);

    if (typeof queueMicrotask === 'function') {
      queueMicrotask(() => {
        if (isStale() || runPostDeleteReconcile()) {
          cleanup();
        }
      });
    }
    fallbackTimer = setTimeout(() => {
      if (fallbackTimer !== null) {
        this.followUpTimers.delete(fallbackTimer);
        fallbackTimer = null;
      }
      if (!isStale()) {
        runPostDeleteReconcile();
      }
      cleanup();
    }, 0);
    this.followUpTimers.add(fallbackTimer);

    return true;
  }

  private executeSelectionReplacement(
    el: HTMLElement,
    selInfo: SelectionRangeInfo,
    replacement: string,
    newCaretOffset: number,
    clauseForCallback?: ActiveClause
  ): { ok: boolean; settledBlock: HTMLElement | null } {
    const host = selInfo.host;
    this.cancelNativeDeleteReconcile(host);
    const plan = this.buildPreSelectionClausePlan(host, selInfo);
    const targetBlockPre =
      selInfo.kind === 'contenteditable' ? selInfo.block : null;

    const onAsyncSettled = (settledBlock?: HTMLElement): void => {
      if (!this.mounted || !host.isConnected) return;
      const activeBlock =
        settledBlock && settledBlock.isConnected
          ? settledBlock
          : this.editorAdapter.getActiveBlock(host);
      if (clauseForCallback && clauseForCallback.blockElement) {
        if ((clauseForCallback.blockElement ?? null) !== activeBlock) {
          const posNow = this.editorAdapter.getTextAndCaret(host);
          const blockTextNow =
            settledBlock && settledBlock.isConnected
              ? this.editorAdapter.getBlockText(host, settledBlock)
              : posNow?.text ?? null;
          this.tryRebindDetachedBlock(clauseForCallback, activeBlock, blockTextNow);
        }
      }
      const history = this.clauseHistory.get(host);
      if (history && activeBlock && activeBlock.isConnected) {
        const blockTextNow = this.editorAdapter.getBlockText(host, activeBlock);
        for (const hc of history) {
          if (hc !== clauseForCallback && hc.blockElement && !hc.blockElement.isConnected) {
            this.tryRebindDetachedBlock(hc, activeBlock, blockTextNow);
          }
        }
      }
      this.updateHighlightsForElement(host);
      if (this.activeElement === host) {
        this.caretIndicator.updatePosition(host);
        this.repositionReselectDrum(host);
      }
    };

    this.suppressSelectionSyncUntil = Math.max(this.suppressSelectionSyncUntil, Date.now() + 80);
    const prevSuppress = this.suppressSelectionSync;
    this.suppressSelectionSync = true;
    this.lastProgrammaticCaret = { element: host, offset: newCaretOffset };
    let ok = false;
    try {
      ok = this.editorAdapter.replaceSelection(
        el,
        replacement,
        newCaretOffset,
        onAsyncSettled,
        selInfo
      );
    } finally {
      this.suppressSelectionSync = prevSuppress;
    }
    if (!ok) {
      return { ok: false, settledBlock: targetBlockPre };
    }

    let resolvedBlock = targetBlockPre;
    if (selInfo.kind === 'contenteditable') {
      if (
        resolvedBlock &&
        (!resolvedBlock.isConnected ||
          (resolvedBlock === host && this.editorAdapter.getBlockText(host, host) === ''))
      ) {
        const refreshed = this.editorAdapter.getActiveBlock(host);
        if (refreshed && refreshed.isConnected) {
          resolvedBlock = refreshed;
        }
      }
    }
    this.applySelectionClausePlan(host, plan, selInfo, replacement.length, resolvedBlock);
    this.updateHighlightsForElement(host);
    this.caretIndicator.updatePosition(host);
    return { ok: true, settledBlock: resolvedBlock };
  }

  private shouldTryRebindBlock(
    clause: ActiveClause,
    activeBlock: HTMLElement | null
  ): boolean {
    if (!clause.blockElement || (clause.blockElement ?? null) === activeBlock) {
      return false;
    }
    if (!clause.blockElement.isConnected) {
      return true;
    }
    if (!activeBlock || !activeBlock.isConnected) {
      return false;
    }
    return (
      (clause.blockElement === clause.element ||
        clause.blockElement.contains(activeBlock)) &&
      this.editorAdapter.getBlockText(clause.element, clause.blockElement) === ''
    );
  }

  /** Re-bind a detached (or transitioned ancestor/empty) blockElement when an async rich editor wraps/recreates the paragraph node. */
  private tryRebindDetachedBlock(
    clause: ActiveClause,
    activeBlock: HTMLElement | null,
    activeBlockText: string | null
  ): boolean {
    if (!clause.blockElement) {
      return activeBlock === null;
    }
    if ((clause.blockElement ?? null) === activeBlock) {
      return true;
    }
    if (!this.shouldTryRebindBlock(clause, activeBlock)) {
      return false;
    }
    if (!activeBlock || !activeBlock.isConnected || activeBlockText === null) {
      return false;
    }
    const normFull = activeBlockText.replace(/\u00A0/g, ' ');
    const expected = clause.renderedText.replace(/\u00A0/g, ' ');
    if (!expected) {
      if (
        clause === this.activeClause &&
        clause.renderedLength === 0 &&
        normFull.length >= clause.anchorOffset
      ) {
        clause.blockElement = activeBlock;
        return true;
      }
      return false;
    }
    const exactSlice = normFull.slice(clause.anchorOffset, clause.anchorOffset + expected.length);
    const matchIdx =
      exactSlice === expected
        ? clause.anchorOffset
        : this.findClosestOccurrence(normFull, expected, clause.anchorOffset);
    if (matchIdx < 0) {
      return false;
    }
    const matchEnd = matchIdx + expected.length;
    const conflict = this.getTrackedClauses(clause.element).some(
      (other) =>
        other !== clause &&
        other.blockElement === activeBlock &&
        other.anchorOffset < matchEnd &&
        other.anchorOffset + other.renderedLength > matchIdx
    );
    if (conflict) {
      return false;
    }
    clause.blockElement = activeBlock;
    clause.anchorOffset = matchIdx;
    clause.renderedLength = expected.length;
    return true;
  }

  private findClosestOccurrence(
    haystack: string,
    needle: string,
    targetOffset: number
  ): number {
    if (!needle) return -1;
    let bestIdx = -1;
    let bestDist = Infinity;
    let from = 0;
    while (from <= haystack.length - needle.length) {
      const idx = haystack.indexOf(needle, from);
      if (idx === -1) break;
      const dist = Math.abs(idx - targetOffset);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = idx;
        if (dist === 0) break;
      }
      from = idx + 1;
    }
    return bestIdx;
  }

  /** Verify clause anchor matches current DOM text; re-anchor anywhere in block or salvage intact Chinese slices */
  private ensureClauseSyncedWithDom(
    clause: ActiveClause,
    fullText: string,
    allowSalvage = false
  ): boolean {
    if (!clause.renderedText) return clause.renderedLength === 0;
    const normFull = fullText.replace(/\u00A0/g, ' ');
    const expected = clause.renderedText.replace(/\u00A0/g, ' ');
    const exactSlice = normFull.slice(clause.anchorOffset, clause.anchorOffset + expected.length);
    if (exactSlice === expected) {
      clause.renderedLength = expected.length;
      return true;
    }

    const foundIdx = this.findClosestOccurrence(normFull, expected, clause.anchorOffset);
    if (foundIdx >= 0) {
      clause.anchorOffset = foundIdx;
      clause.renderedLength = expected.length;
      return true;
    }

    if (!allowSalvage) {
      return false;
    }

    // Whole-clause exact text no longer matches (e.g. user natively edited trailing English/punctuation).
    // Salvage the longest intact contiguous Chinese-bearing segment slice so earlier Chinese remains reselectable.
    if (clause.segments.length === 0) {
      return false;
    }

    const CJK_RE = /[\u4e00-\u9fff]/;
    const trySalvageSlice = (startIdx: number, endIdx: number): boolean => {
      const slice = clause.segments.slice(startIdx, endIdx + 1);
      if (
        !slice.some(
          (s) => s.lang === 'zh' || s.alternatives.some((alt) => CJK_RE.test(alt))
        )
      ) {
        return false;
      }
      const cloned = cloneSegments(slice);
      cloned[0].spaceBefore = false;
      for (let i = 0; i < cloned.length; i++) {
        cloned[i].id = `seg-${i}`;
      }
      const rendered = renderSegmentsWithSpans(cloned, this.settings.autoSpaceCjkLatin);
      const sliceText = rendered.text.replace(/\u00A0/g, ' ');
      if (!sliceText) return false;

      const expectedStart = clause.anchorOffset + (clause.spans[startIdx]?.start ?? 0);
      let matchIdx = -1;
      if (normFull.slice(expectedStart, expectedStart + sliceText.length) === sliceText) {
        matchIdx = expectedStart;
      } else {
        const candidateIdx = this.findClosestOccurrence(normFull, sliceText, expectedStart);
        if (
          candidateIdx >= 0 &&
          (sliceText.length >= 2 || Math.abs(candidateIdx - expectedStart) <= 256)
        ) {
          matchIdx = candidateIdx;
        }
      }
      if (matchIdx < 0) {
        return false;
      }

      const oldRanges =
        startIdx > 0 ? computeSegmentStreamRanges(clause.tokens, clause.segments) : null;
      const removedRawLen =
        startIdx > 0
          ? (oldRanges?.[startIdx]?.rawStart ??
              clause.segments
                .slice(0, startIdx)
                .reduce(
                  (sum, s, idx) => sum + s.raw.length + (idx > 0 && s.spaceBefore ? 1 : 0),
                  0
                ) + (slice[0]?.spaceBefore ? 1 : 0))
          : 0;

      const nextLocked = new Map<string, string>();
      for (let i = 0; i < cloned.length; i++) {
        const oldIdx = startIdx + i;
        const val = clause.lockedChoices.get(`${oldIdx}:${cloned[i].raw}`);
        if (val !== undefined) {
          nextLocked.set(`${i}:${cloned[i].raw}`, val);
        }
      }

      const nextTokens = rebuildTokensFromSegments(cloned);
      const newStream = getTokenStreamText(nextTokens);
      clause.anchorOffset = matchIdx;
      clause.segments = cloned;
      clause.spans = rendered.spans;
      clause.renderedText = rendered.text;
      clause.renderedLength = rendered.text.length;
      clause.trailingSpace = false;
      clause.ghostKey = '';
      clause.lockedChoices = nextLocked;
      clause.tokens = nextTokens;
      clause.initialSnapshot = undefined;
      clause.initialCorrectionSegments = undefined;
      clause.initialCorrectionOverrides = undefined;
      clause.surfacedUserWords = undefined;
      clause.revision += 1;
      this.pendingPatches.delete(clause);
      if (clause.aiOverrides.length > 0) {
        clause.aiOverrides = clause.aiOverrides
          .map((ov) =>
            removedRawLen > 0
              ? {
                  ...ov,
                  rawStart: ov.rawStart - removedRawLen,
                  rawEnd: ov.rawEnd - removedRawLen,
                }
              : ov
          )
          .filter(
            (ov) =>
              ov.rawStart >= 0 &&
              ov.rawEnd <= newStream.length &&
              isOverrideValidForTokens(ov, nextTokens, newStream)
          );
      }
      return true;
    };

    // 1. Longest intact contiguous segment prefix (0 .. endIdx)
    for (let endIdx = clause.segments.length - 1; endIdx >= 0; endIdx--) {
      if (trySalvageSlice(0, endIdx)) {
        return true;
      }
    }

    // 2. Fallback: longest intact non-prefix Chinese-bearing slice (startIdx .. endIdx)
    for (let len = clause.segments.length - 1; len >= 1; len--) {
      for (let startIdx = 1; startIdx <= clause.segments.length - len; startIdx++) {
        if (trySalvageSlice(startIdx, startIdx + len - 1)) {
          return true;
        }
      }
    }

    return false;
  }

  private pruneDisconnectedShadowRoots(): void {
    for (const sr of this.attachedShadowRoots) {
      if (!sr.host?.isConnected) {
        sr.removeEventListener('focusin', this.onFocusIn as EventListener, true);
        sr.removeEventListener('focusout', this.onFocusOut as EventListener, true);
        this.attachedShadowRoots.delete(sr);
      }
    }
  }

  private attachShadowRootListeners(node: Node): void {
    this.pruneDisconnectedShadowRoots();
    for (const sr of collectAncestorShadowRoots(node)) {
      if (this.attachedShadowRoots.has(sr)) {
        continue;
      }
      this.attachedShadowRoots.add(sr);
      sr.addEventListener('focusin', this.onFocusIn as EventListener, true);
      sr.addEventListener('focusout', this.onFocusOut as EventListener, true);
    }
  }

  private attachShadowRootListenersForEvent(e: Event, path?: EventTarget[]): void {
    const effectivePath =
      path ?? (typeof e.composedPath === 'function' ? e.composedPath() : undefined);
    if (this.isEventInsideVoidInputUi(e.target, effectivePath)) {
      return;
    }
    this.pruneDisconnectedShadowRoots();
    if (effectivePath) {
      for (const item of effectivePath) {
        if (item && typeof item === 'object' && 'nodeType' in item) {
          const node = item as Node;
          if (node.nodeType === 11 && 'host' in node) {
            const sr = node as ShadowRoot;
            if (!this.attachedShadowRoots.has(sr)) {
              this.attachedShadowRoots.add(sr);
              sr.addEventListener('focusin', this.onFocusIn as EventListener, true);
              sr.addEventListener('focusout', this.onFocusOut as EventListener, true);
            }
          }
        }
      }
    }
    if (e.target && typeof e.target === 'object' && 'nodeType' in e.target) {
      this.attachShadowRootListeners(e.target as Node);
    }
  }

  private handleElementFocused(el: HTMLElement): void {
    if (this.isGoogleDocsBlocked(el)) {
      return;
    }
    const host = this.editorAdapter.getHostElement(el);
    this.attachShadowRootListeners(host);
    const role = host.getAttribute('role');
    this.lastFocusedAt = Date.now();
    this.lastEditorMeta = {
      tag: `${host.tagName.toLowerCase()}${role ? `[role=${role}]` : ''}`,
      isContentEditable: Boolean(host.isContentEditable || isContentEditableElement(host)),
    };
    if (this.activeElement !== host) {
      this.lastZhSyllableLandedAt = 0;
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      this.commitActiveClause();
      this.flushPendingLearnings();
      this.reselectBar.hide();
      this.activeElement = host;
    }

    this.scheduleWebpageContextRefresh(host);
    const mode = this.stateManager.getEffectiveMode(host);
    this.caretIndicator.showPulse(host, mode, this.settings.caretIndicatorStyle);
    this.updateHighlightsForElement(host);
  }

  private readonly onFocusIn = (e: FocusEvent): void => {
    if (this.seenFocusInEvents.has(e)) {
      return;
    }
    this.seenFocusInEvents.add(e);
    const path = typeof e.composedPath === 'function' ? e.composedPath() : undefined;
    this.attachShadowRootListenersForEvent(e, path);
    const target = this.resolveEditableTargetFromEvent(e);
    if (target) {
      this.handleElementFocused(target);
    }
  };

  private clearActiveFocusSession(): void {
    this.lastZhSyllableLandedAt = 0;
    this.activeClauseJustTyped = false;
    this.pendingMouseClickPopup = null;
    if (this.previewSession) {
      this.confirmPreviewSession();
    }
    this.commitActiveClause();
    this.flushPendingLearnings();
    this.reselectBar.hide();
    this.caretIndicator.hide();
    this.lastHighlightBlock = null;
    this.activeElement = null;
  }

  private readonly onFocusOut = (e: FocusEvent): void => {
    const rawTarget = e.target;
    const targetHost = this.resolveEditableTargetFromEvent(e) ?? rawTarget;
    const path = typeof e.composedPath === 'function' ? e.composedPath() : undefined;
    const leavingActiveOrUi =
      targetHost === this.activeElement ||
      (this.activeElement !== null && this.isEventInsideVoidInputUi(rawTarget, path));
    if (!leavingActiveOrUi) {
      return;
    }
    const related = e.relatedTarget as Node | null;
    if (related && this.activeElement) {
      if (
        related === this.activeElement ||
        this.activeElement.contains(related) ||
        this.isEventInsideVoidInputUi(related)
      ) {
        return;
      }
      // When focus moves within a shadow-hosted editor, document-level FocusEvent
      // retargets relatedTarget to the enclosing shadow host.
      const relatedEl = related.nodeType === 1 ? (related as Element) : null;
      if (
        relatedEl?.shadowRoot &&
        collectAncestorShadowRoots(this.activeElement).some((sr) => sr.host === relatedEl)
      ) {
        const deepActive = getDeepActiveElement(this.doc);
        if (
          deepActive &&
          (deepActive === this.activeElement || this.activeElement.contains(deepActive))
        ) {
          return;
        }
        const expectedActive = this.activeElement;
        if (typeof queueMicrotask === 'function') {
          queueMicrotask(() => {
            if (!this.mounted || this.activeElement !== expectedActive) return;
            const settled = getDeepActiveElement(this.doc);
            if (
              settled &&
              (settled === expectedActive ||
                expectedActive.contains(settled) ||
                this.isEventInsideVoidInputUi(settled))
            ) {
              return;
            }
            this.clearActiveFocusSession();
          });
          return;
        }
      }
    }
    this.clearActiveFocusSession();
  };

  private repositionReselectDrum(el: HTMLElement): void {
    if (!this.reselectBar.isVisible()) return;
    if (this.previewSession) {
      const { clause, highlightRelStart, highlightRelEnd } = this.previewSession;
      const rect = getRangeClientRect(
        el,
        clause.anchorOffset + highlightRelStart,
        clause.anchorOffset + highlightRelEnd,
        clause.blockElement
      );
      if (rect) {
        this.reselectBar.updatePosition(rect);
        return;
      }
    }
    this.reselectBar.updatePosition(el);
  }

  private isEventInsideVoidInputUi(target: EventTarget | null, path?: EventTarget[]): boolean {
    const barHost = this.reselectBar.getHostElement();
    const matchesContainer = (item: unknown): boolean => {
      if (!item || typeof item !== 'object') return false;
      if (barHost && item === barHost) return true;
      if (this.uiContainers.has(item as HTMLElement)) return true;
      if ('nodeType' in item) {
        const node = item as Node;
        if (barHost && barHost.contains(node)) return true;
        for (const container of this.uiContainers) {
          if (container.contains(node)) return true;
        }
      }
      return false;
    };
    if (matchesContainer(target)) return true;
    if (path) {
      for (const item of path) {
        if (matchesContainer(item)) return true;
      }
    }
    return false;
  }

  private dismissPendingPreviewOnOutsidePointer(e: Event): void {
    // CRITICAL: Capture-phase document mousedown/touchstart MUST ignore interactions inside
    // the Slot-Machine ReselectBar Shadow DOM or virtual TouchKeyboard, otherwise
    // `confirmPreviewSession()` clears `previewSession` before the target handler executes!
    const path = typeof e.composedPath === 'function' ? e.composedPath() : undefined;
    if (this.isEventInsideVoidInputUi(e.target, path)) {
      return;
    }

    this.shiftDetector.cancel();
    this.reselectShiftDetector.cancel();
    this.lastZhSyllableLandedAt = 0;
    this.lastNavWasVertical = false;
    this.suppressPreviewCloseUntil = 0;
    this.suppressSelectionSyncUntil = 0;
    this.lastProgrammaticCaret = null;
    this.pendingEnglishSwitch = null;
    if (this.activeClause?.ghostKey) {
      this.flushGhostKeyToClause();
    }
    this.activeClauseJustTyped = false;
    if (this.previewSession) {
      this.confirmPreviewSession();
    }
    if (this.activeElement && isGoogleDocsInputElement(this.activeElement)) {
      if (this.activeClause) {
        this.commitActiveClause();
      }
      googleDocsAdapter.resetShadowState(this.activeElement, true);
      this.invalidateGoogleDocsShadowClauses(this.activeElement);
    }
  }

  private isSelectionCollapsed(host: HTMLElement): boolean {
    return !this.editorAdapter.hasSelection(host);
  }

  private resolveEditableTargetFromEvent(e: Event): HTMLElement | null {
    const checkCandidate = (candidate: EventTarget | null): HTMLElement | null => {
      if (this.editorAdapter.isEditableElement(candidate)) {
        const host = this.editorAdapter.getHostElement(candidate);
        return this.isGoogleDocsBlocked(host) ? null : host;
      }
      if (
        candidate &&
        typeof candidate === 'object' &&
        'nodeType' in candidate &&
        (candidate as Node).nodeType === 3
      ) {
        const parent = (candidate as Node).parentElement;
        if (this.editorAdapter.isEditableElement(parent)) {
          const host = this.editorAdapter.getHostElement(parent);
          return this.isGoogleDocsBlocked(host) ? null : host;
        }
      }
      return null;
    };

    const path = typeof e.composedPath === 'function' ? e.composedPath() : null;
    if (path && path.length > 0) {
      for (const item of path) {
        const resolved = checkCandidate(item);
        if (resolved) {
          return resolved;
        }
        if (
          item &&
          typeof item === 'object' &&
          'nodeType' in item &&
          (item as Node).nodeType === 1
        ) {
          const el = item as Element;
          const tag = el.tagName?.toUpperCase();
          if (
            el.getAttribute?.('contenteditable')?.toLowerCase() === 'false' ||
            tag === 'INPUT' ||
            tag === 'BUTTON' ||
            tag === 'SELECT'
          ) {
            return null;
          }
        }
      }
    }

    return checkCandidate(e.target);
  }

  private markMouseClickPopupIntent(e: Event): void {
    const path = typeof e.composedPath === 'function' ? e.composedPath() : undefined;
    if (this.isEventInsideVoidInputUi(e.target, path)) {
      this.pendingMouseClickPopup = null;
      return;
    }
    if ('button' in e && typeof (e as MouseEvent).button === 'number' && (e as MouseEvent).button !== 0) {
      this.pendingMouseClickPopup = null;
      return;
    }
    const host = this.resolveEditableTargetFromEvent(e);
    if (!host) {
      this.pendingMouseClickPopup = null;
      return;
    }
    if (this.stateManager.getEffectiveMode(host) === 'active') {
      this.pendingMouseClickPopup = { element: host, expiresAt: Date.now() + 800 };
    } else {
      this.pendingMouseClickPopup = null;
    }
  }

  private handleMousePopupTrigger(e: MouseEvent, clearIntentOnMiss: boolean): void {
    const path = typeof e.composedPath === 'function' ? e.composedPath() : undefined;
    if (this.isEventInsideVoidInputUi(e.target, path)) {
      this.pendingMouseClickPopup = null;
      return;
    }
    if (typeof e.button === 'number' && e.button !== 0) {
      this.pendingMouseClickPopup = null;
      return;
    }
    const host = this.resolveEditableTargetFromEvent(e);
    if (!host) {
      this.pendingMouseClickPopup = null;
      return;
    }
    if (!this.isSelectionCollapsed(host)) {
      this.pendingMouseClickPopup = null;
      return;
    }
    if (this.activeElement !== host) {
      if (clearIntentOnMiss) this.pendingMouseClickPopup = null;
      return;
    }
    if (this.stateManager.getEffectiveMode(host) !== 'active') {
      this.pendingMouseClickPopup = null;
      return;
    }
    const hasPendingIntent =
      this.pendingMouseClickPopup !== null &&
      this.pendingMouseClickPopup.element === host &&
      Date.now() <= this.pendingMouseClickPopup.expiresAt;
    if (!hasPendingIntent) {
      if (clearIntentOnMiss) this.pendingMouseClickPopup = null;
      return;
    }
    this.lastNavWasVertical = false;
    if (!this.previewSession && !this.editorAdapter.isAsyncFlushPending(host)) {
      if (this.syncReselectBarWithCaret({ force: false, autoSelectSecond: true })) {
        this.pendingMouseClickPopup = null;
        return;
      }
    }
    if (clearIntentOnMiss) {
      this.pendingMouseClickPopup = null;
    }
  }

  private readonly onMouseDown = (e: MouseEvent): void => {
    this.dismissPendingPreviewOnOutsidePointer(e);
    this.markMouseClickPopupIntent(e);
  };

  private readonly onMouseUp = (e: MouseEvent): void => {
    this.handleMousePopupTrigger(e, false);
  };

  private readonly onClick = (e: MouseEvent): void => {
    this.handleMousePopupTrigger(e, true);
  };

  private readonly onPointerDown = (e: PointerEvent): void => {
    this.dismissPendingPreviewOnOutsidePointer(e);
    this.markMouseClickPopupIntent(e);
  };

  private readonly onTouchStart = (e: TouchEvent): void => {
    this.dismissPendingPreviewOnOutsidePointer(e);
    this.markMouseClickPopupIntent(e);
  };

  private readonly onViewportChange = (): void => {
    if (!this.activeElement) return;
    this.caretIndicator.updatePosition(this.activeElement);
    this.repositionReselectDrum(this.activeElement);
  };

  private readonly onSelectionChange = (): void => {
    if (this.suppressSelectionSync || !this.activeElement) return;
    if (this.isGoogleDocsBlocked(this.activeElement)) return;
    if (Date.now() < this.suppressSelectionSyncUntil) {
      this.caretIndicator.updatePosition(this.activeElement);
      return;
    }
    if (isContentEditableElement(this.activeElement)) {
      this.editorAdapter.clearAsyncSelectionTracking(this.activeElement);
    }
    this.caretIndicator.updatePosition(this.activeElement);

    const host = this.editorAdapter.getHostElement(this.activeElement);
    const activeBlock = this.editorAdapter.getActiveBlock(host);
    if (
      activeBlock !== this.lastHighlightBlock &&
      !this.editorAdapter.isAsyncFlushPending(this.activeElement)
    ) {
      this.updateHighlightsForElement(this.activeElement);
    }

    // If user moved caret outside the active preview target, auto-confirm the previewed choice!
    // Ignore Chrome's async selectionchange echo during programmatic ↑/↓ preview replacement.
    if (this.previewSession) {
      if (!this.isSelectionCollapsed(host)) {
        this.confirmPreviewSession();
      } else if (Date.now() < this.suppressPreviewCloseUntil) {
        this.repositionReselectDrum(this.activeElement);
        return;
      } else {
        const pos = this.editorAdapter.getTextAndCaret(this.activeElement);
        if (pos) {
          const { clause, highlightRelStart, highlightRelEnd } = this.previewSession;
          const rel = pos.caretOffset - clause.anchorOffset;
          if (rel < highlightRelStart || rel > highlightRelEnd) {
            this.logDebug(
              'selChange',
              `exitPreview caret=${pos.caretOffset} rel=${rel} hl=${highlightRelStart}..${highlightRelEnd}`
            );
            this.confirmPreviewSession();
          } else {
            this.repositionReselectDrum(this.activeElement);
            return;
          }
        }
      }
    } else {
      const pos = this.editorAdapter.getTextAndCaret(this.activeElement);
      if (
        pos &&
        this.lastProgrammaticCaret &&
        this.lastProgrammaticCaret.element === this.activeElement &&
        pos.caretOffset === this.lastProgrammaticCaret.offset
      ) {
        // Deterministic guard: async selectionchange echo from our own writeClauseToDom()
        // (even after a GC pause > 80ms) must NEVER auto-open the candidate drum on Happy Path.
        return;
      }
      if (pos && Date.now() - this.lastConfirmAt < 600) {
        this.logDebug('selPostConfirm', `caret=${pos.caretOffset} textLen=${pos.text.length}`);
      }
    }

    if (this.editorAdapter.isAsyncFlushPending(this.activeElement)) {
      if (this.previewSession) {
        this.repositionReselectDrum(this.activeElement);
      }
      return;
    }

    if (
      this.activeClauseJustTyped &&
      !this.previewSession &&
      !this.isCaretAtActiveClauseEnd(this.activeElement)
    ) {
      this.activeClauseJustTyped = false;
    }

    const hasMousePopupIntent =
      this.pendingMouseClickPopup !== null &&
      this.pendingMouseClickPopup.element === host &&
      Date.now() <= this.pendingMouseClickPopup.expiresAt &&
      this.stateManager.getEffectiveMode(host) === 'active' &&
      this.isSelectionCollapsed(host);
    if (hasMousePopupIntent && !this.lastNavWasVertical) {
      if (this.syncReselectBarWithCaret({ force: false, autoSelectSecond: true })) {
        this.pendingMouseClickPopup = null;
      }
    }
  };

  private readonly onRuntimeMessage = (
    message: RuntimeMessage,
    _sender: chrome.runtime.MessageSender,
    sendResponse: (response?: unknown) => void
  ): boolean | void => {
    if (!message || typeof message !== 'object') return;
    const win = this.doc.defaultView;
    let isTopFrame = true;
    try {
      isTopFrame = !win || win === win.top;
    } catch {
      isTopFrame = false;
    }
    const isFocused = this.activeElement !== null;
    const hasHistory = this.debugEvents.length > 0 || this.lastFocusedAt > 0;
    const hasIframes = isTopFrame && this.doc.querySelector('iframe') !== null;

    if (message.type === 'GET_TAB_IME_STATE' || message.type === 'GET_DEBUG_LOG') {
      const respond = (): void => {
        sendResponse(
          message.type === 'GET_TAB_IME_STATE'
            ? this.getStateSnapshot()
            : this.getDebugLogSnapshot()
        );
      };
      if (isFocused) {
        respond();
        return;
      }
      if (!isTopFrame) {
        if (!hasHistory) {
          return;
        }
        setTimeout(() => {
          if (!this.mounted) return;
          respond();
        }, 10);
        return true;
      }
      if (hasIframes) {
        setTimeout(() => {
          if (!this.mounted) return;
          respond();
        }, 25);
        return true;
      }
      respond();
      return;
    }
    if (message.type === 'TOGGLE_TAB_IME_STATE') {
      const togglePromise = this.handleToggleActivation(message.payload?.active);
      if (isFocused) {
        void togglePromise.then((snap) => {
          if (!this.mounted) return;
          sendResponse(snap);
        });
        return true;
      }
      if (!isTopFrame) {
        if (!hasHistory) {
          void togglePromise;
          return;
        }
        void Promise.all([
          togglePromise,
          new Promise<void>((resolve) => setTimeout(resolve, 10)),
        ]).then(([snap]) => {
          if (!this.mounted) return;
          sendResponse(snap);
        });
        return true;
      }
      if (hasIframes) {
        void Promise.all([
          togglePromise,
          new Promise<void>((resolve) => setTimeout(resolve, 25)),
        ]).then(([snap]) => {
          if (!this.mounted) return;
          sendResponse(snap);
        });
        return true;
      }
      void togglePromise.then((snap) => {
        if (!this.mounted) return;
        sendResponse(snap);
      });
      return true;
    }
    if (message.type === 'SETTINGS_UPDATED') {
      this.applySettings(message.payload);
      sendResponse({ ok: true });
      return;
    }
  };

  private readonly onKeyUp = (e: KeyboardEvent): void => {
    if (isSyntheticGoogleDocsEvent(e) || this.isGoogleDocsBlocked(e.target)) {
      return;
    }
    this.reselectShiftDetector.handleKeyUp(e);
    this.shiftDetector.handleKeyUp(e);
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'Home' || e.key === 'End') {
      this.lastNavWasVertical = false;
      if (this.activeElement) {
        this.caretIndicator.updatePosition(this.activeElement);
      }
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      if (this.activeElement) {
        this.caretIndicator.updatePosition(this.activeElement);
        this.repositionReselectDrum(this.activeElement);
      }
    }
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (isSyntheticGoogleDocsEvent(e)) {
      return;
    }
    // Never fight an active native OS IME composition (e.g. if user forgot to switch OS keyboard to ABC)
    if (e.isComposing || e.keyCode === 229) {
      return;
    }
    if (this.isGoogleDocsBlocked(e.target)) {
      return;
    }

    const target =
      this.resolveEditableTargetFromEvent(e) ??
      (this.activeElement ? this.editorAdapter.getHostElement(this.activeElement) : null);
    if (target && isContentEditableElement(target)) {
      this.editorAdapter.restorePendingOutsideSelection(target, e);
    }
    if (target && !isBareModifierKey(e)) {
      this.cancelNativeDeleteReconcile(target);
    }

    // Track single-tap Shift force-reselect (fires cleanly on keyup when no other key was pressed)
    this.reselectShiftDetector.handleKeyDown(e);

    // 0. Check custom force-reselect chord shortcut (e.g. Ctrl+Space when user rebinds it, plus Alt+Space fallback)
    // BEFORE toggle hotkeys when IME is active on an editable target
    const customChordMatch =
      !this.isShiftReselectEnabled() && matchesHotkeyChord(e, this.settings.reselectHotkey);
    const matchesForceReselect =
      customChordMatch || matchesHotkeyChord(e, 'Alt+Space');
    if (
      target &&
      this.stateManager.getEffectiveMode(target) === 'active' &&
      !e.repeat &&
      matchesForceReselect
    ) {
      if (this.activeElement !== target) {
        this.handleElementFocused(target);
      }
      if (this.activeClause?.ghostKey && !this.editorAdapter.hasSelection(target)) {
        this.flushGhostKeyToClause();
      }
      const opened = this.reselectBar.isVisible()
        ? (this.commitFilteredOrPreviewCandidate(), true)
        : this.syncReselectBarWithCaret({ force: true });
      if (opened) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.shiftDetector.cancel();
        this.reselectShiftDetector.cancel();
        return;
      }
    }

    // Allow toggle hotkeys even if inactive/bypassed (default: Ctrl+Space and Alt+Shift+V)
    const toggledByKeyDown = this.shiftDetector.handleKeyDown(e);
    if (toggledByKeyDown) {
      this.reselectShiftDetector.cancel();
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation?.();
      return;
    }

    if (!target) return;
    if (this.activeElement !== target) {
      this.handleElementFocused(target);
    }

    // Respect L1/L2/L3 activation mode (inactive or bypassed password/code field passes straight through!)
    const mode = this.stateManager.getEffectiveMode(target);
    if (mode !== 'active') {
      if (isGoogleDocsInputElement(target) && !isBareModifierKey(e)) {
        googleDocsAdapter.resetShadowState(target, true);
        this.invalidateGoogleDocsShadowClauses(target);
      }
      return;
    }

    // Ignore bare modifier presses (Ctrl/Meta/Alt/Shift/CapsLock/AltGraph alone) so resting a finger on Ctrl
    // or starting a shortcut chord NEVER dismisses an open candidate menu or commits the clause!
    if (isBareModifierKey(e)) {
      return;
    }

    // Any real non-modifier keystroke supersedes any pending mouse-click popup intent.
    this.pendingMouseClickPopup = null;

    // Never intercept OS/browser shortcut chords (Cmd/Ctrl + key)
    if (e.metaKey || e.ctrlKey) {
      this.lastZhSyllableLandedAt = 0;
      this.suppressSelectionSyncUntil = 0;
      if (isContentEditableElement(target)) {
        this.editorAdapter.clearAsyncSelectionTracking(target);
      }
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause) {
        this.commitActiveClause();
      }
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    // 1. Slot-Machine candidate reel navigation with bare ↑/↓ (or Alt+↑/↓) when menu is visible!
    // When menu is NOT visible, bare ↑/↓ is NEVER intercepted and sets `lastNavWasVertical = true`
    // so normal multiline line-by-line scrolling never triggers popups.
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      this.lastZhSyllableLandedAt = 0;
      if (this.previewSession && this.editorAdapter.hasSelection(target)) {
        this.confirmPreviewSession();
      }
      if (this.previewSession && this.reselectBar.isVisible() && !isDropdownExpanded(target)) {
        const opts = this.previewSession.options;
        if (opts.length > 1) {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation?.();
          const delta = e.key === 'ArrowDown' ? 1 : -1;
          this.stepPreviewOrFilter(delta);
          return;
        }
      }

      // Allow Alt+↑/↓ to force-open and step into English (↑) or Chinese (↓) on any word
      if (e.altKey && !this.reselectBar.isVisible()) {
        if (this.activeClause?.ghostKey) {
          this.flushGhostKeyToClause();
        }
        const opened = this.syncReselectBarWithCaret({ force: true });
        if (opened && this.previewSession && this.previewSession.options.length > 1) {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation?.();
          const delta = e.key === 'ArrowDown' ? 1 : -1;
          const nextIdx = Math.max(
            0,
            Math.min(this.previewSession.options.length - 1, this.previewSession.previewIndex + delta)
          );
          if (nextIdx !== this.previewSession.previewIndex) {
            this.applyPreviewOption(this.previewSession, nextIdx);
          }
          return;
        }
      }

      // Native vertical navigation: NEVER call preventDefault()!
      this.lastNavWasVertical = true;
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      this.activeClauseJustTyped = false;
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    if (e.key === 'PageUp' || e.key === 'PageDown') {
      if (
        this.previewSession &&
        this.reselectBar.isVisible() &&
        this.previewSession.targetMode === 'char'
      ) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.stepTapeRow(e.key === 'PageDown' ? 1 : -1);
        return;
      }
      this.lastZhSyllableLandedAt = 0;
      this.lastNavWasVertical = true;
      this.suppressPreviewCloseUntil = 0;
      this.suppressSelectionSyncUntil = 0;
      this.lastProgrammaticCaret = null;
      this.pendingEnglishSwitch = null;
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      this.activeClauseJustTyped = false;
      this.applyPendingPatchesIfAny(true);
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    // 2. While reselect is open (with no selection and no Shift/Alt modifier), ArrowLeft / ArrowRight
    //    step candidates horizontally instead of confirming & moving the caret.
    if (
      (e.key === 'ArrowLeft' || e.key === 'ArrowRight') &&
      !e.shiftKey &&
      !e.altKey &&
      this.previewSession &&
      this.reselectBar.isVisible() &&
      !this.editorAdapter.hasSelection(target) &&
      !isDropdownExpanded(target)
    ) {
      this.lastZhSyllableLandedAt = 0;
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation?.();
      this.stepTapeItem(e.key === 'ArrowRight' ? 1 : -1);
      return;
    }

    if (
      e.key === 'ArrowLeft' ||
      e.key === 'ArrowRight' ||
      e.key === 'Home' ||
      e.key === 'End'
    ) {
      this.lastZhSyllableLandedAt = 0;
      this.lastNavWasVertical = false;
      this.suppressPreviewCloseUntil = 0;
      this.suppressSelectionSyncUntil = 0;
      this.lastProgrammaticCaret = null;
      this.pendingEnglishSwitch = null;
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      this.activeClauseJustTyped = false;
      this.applyPendingPatchesIfAny(true);
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    if (e.altKey) {
      return;
    }

    if (e.key === 'Delete') {
      this.lastZhSyllableLandedAt = 0;
      if (this.handleNativeNonCollapsedSelectionDelete(target)) {
        this.syncGoogleDocsNativeKey(target, e);
        return;
      }
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      this.activeClauseJustTyped = false;
      const delHost = this.editorAdapter.getHostElement(target);
      if (this.activeClause && this.activeClause.element === delHost) {
        this.commitActiveClause();
      }
      const prePos = this.editorAdapter.getTextAndCaret(delHost);
      const preBlock = this.editorAdapter.getActiveBlock(delHost);
      if (prePos && prePos.caretOffset < prePos.text.length) {
        this.scheduleCollapsedDeleteReconcile(delHost, 'Delete', prePos, preBlock);
      }
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    // 3. Escape cancels live candidate preview & hides menu, or clears pending ghost key
    if (e.key === 'Escape') {
      this.lastZhSyllableLandedAt = 0;
      if (this.previewSession || this.reselectBar.isVisible()) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.cancelPreviewSession();
        return;
      }
      if (this.activeClause?.ghostKey && this.clearPendingGhostKey()) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        return;
      }
      return;
    }

    // 3b. Tab / Shift+Tab flips rows inside open char reselect so focus never leaks out of the editor.
    if (
      e.key === 'Tab' &&
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      this.previewSession &&
      this.reselectBar.isVisible() &&
      this.previewSession.targetMode === 'char'
    ) {
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation?.();
      this.stepTapeRow(e.shiftKey ? -1 : 1);
      return;
    }

    // 4. Enter confirms active preview (always swallowing Enter while the popup is open to prevent
    //    accidental form submit) or commits active clause and lets host handle submit/newline natively
    if (e.key === 'Enter') {
      this.lastZhSyllableLandedAt = 0;
      if (this.previewSession) {
        if (this.reselectBar.isVisible()) {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation?.();
          this.commitFilteredOrPreviewCandidate();
          return;
        }
        this.confirmPreviewSession();
      }
      if (this.activeClause) {
        this.commitActiveClause(false, true);
      }
      this.flushPendingLearnings();
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    // 5. Backspace inside active clause (or trim active reselect filter / clear ghost key)
    if (e.key === 'Backspace') {
      if (
        this.previewSession &&
        this.reselectBar.isVisible() &&
        this.previewSession.filterQuery.length > 0
      ) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.updatePreviewFilter(this.previewSession.filterQuery.slice(0, -1));
        return;
      }
      if (
        this.previewSession &&
        !this.previewSession.dirty &&
        this.activeClause &&
        this.previewSession.clause === this.activeClause
      ) {
        this.dismissPassivePreviewSession();
      } else if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.handleBackspace(target, e.repeat)) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
      } else {
        this.syncGoogleDocsNativeKey(target, e);
      }
      return;
    }

    // 5b. Inside Markdown inline code (`...`) or fenced code blocks (```...```),
    // pass printable keys straight through as verbatim ASCII code (zero Chinese hijack / zero punctuation conversion).
    if (e.key.length === 1 && this.isCaretInsideMarkdownCode(target)) {
      this.lastZhSyllableLandedAt = 0;
      const selInfo = this.editorAdapter.getSelectionInfo(target);
      if (selInfo && !selInfo.isCollapsed) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.retireActiveClauseBeforeSelectionEdit();
        this.executeSelectionReplacement(target, selInfo, e.key, selInfo.start + e.key.length);
        return;
      }
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause) {
        this.commitActiveClause();
      }
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    // 6. Space replaces any non-collapsed selection, or separates tokens inside active clause
    if (e.key === ' ') {
      const selInfo = this.editorAdapter.getSelectionInfo(target);
      if (selInfo && !selInfo.isCollapsed) {
        this.lastZhSyllableLandedAt = 0;
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.retireActiveClauseBeforeSelectionEdit();
        this.executeSelectionReplacement(target, selInfo, ' ', selInfo.start + 1);
        return;
      }
      if (this.previewSession) {
        if (this.reselectBar.isVisible()) {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation?.();
          this.commitFilteredOrPreviewCandidate();
          return;
        }
        this.confirmPreviewSession();
      }
      if (this.activeClause && this.isCaretAtActiveClauseEnd(target)) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.handleSpaceKey(target);
        return;
      }
      this.lastZhSyllableLandedAt = 0;
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    // 6b. Open Chinese char reselect sliding-tape shortcuts:
    //     - `1`–`9`, `0`: immediate direct pick & lock on active 10-item row
    //     - `=` / `-`: shift tape row down/up
    //     - `;` (in semicolon-using Shuangpin schemes): append `ing` key to direct-filter query
    if (
      this.previewSession &&
      this.reselectBar.isVisible() &&
      this.previewSession.targetMode === 'char' &&
      !e.shiftKey &&
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey
    ) {
      if (e.key >= '0' && e.key <= '9') {
        const slot = e.key === '0' ? 9 : Number(e.key) - 1;
        const picks = this.reselectBar.getVisiblePickOptionIndices();
        const optIdx = picks[slot];
        if (optIdx !== undefined) {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation?.();
          this.applyPreviewOption(this.previewSession, optIdx);
          this.confirmPreviewSession();
          return;
        }
      }
      if (e.key === '=' || e.key === '-') {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.stepTapeRow(e.key === '=' ? 1 : -1);
        return;
      }
      if (
        e.key === ';' &&
        this.decoder.getPinyinScheme() !== 'quanpin' &&
        this.decoder.getShuangpinAdapter().spec.usesSemicolon &&
        this.previewSession.filterQuery.length % 2 === 1 &&
        this.previewSession.filterQuery.length < 12
      ) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.updatePreviewFilter(this.previewSession.filterQuery + ';');
        return;
      }
    }

    // 7. Punctuation commits/extends active clause with smart Layer 1 classification & dynamic glued reversal
    //    Wait: in semicolon-using Shuangpin schemes (Microsoft, Sogou, Ziguang), unshifted ';'
    //    following a valid initial inside an active Chinese syllable serves as the `ing` key.
    if (
      e.key === ';' &&
      !e.shiftKey &&
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      this.shouldRouteSemicolonAsShuangpinKey(target)
    ) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation?.();
      this.handleLetterKey(target, ';');
      return;
    }

    // In Quanpin mode, treat apostrophe `'` after a Chinese syllable (e.g. `xi'an`, `fang'an`)
    // as a zero-cost hard syllable boundary instead of committing or switching to English!
    if (
      e.key === "'" &&
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey &&
      this.decoder.getPinyinScheme() === 'quanpin' &&
      this.activeClause &&
      this.activeClause.element === target &&
      this.isCaretAtActiveClauseEnd(target)
    ) {
      const lastSeg = this.activeClause.segments[this.activeClause.segments.length - 1];
      const ghostLower = this.activeClause.ghostKey.toLowerCase();
      const EN_CONTRACTION_PREFIXES = new Set([
        'i',
        'it',
        'he',
        'she',
        'we',
        'you',
        'they',
        'that',
        'what',
        'who',
        'where',
        'there',
        'here',
        'can',
        'don',
        'won',
        'isn',
        'aren',
        'wasn',
        'weren',
        'hasn',
        'haven',
        'hadn',
        'doesn',
        'didn',
        'wouldn',
        'couldn',
        'shouldn',
        'let',
      ]);
      const afterZhForApostrophe =
        (ghostLower.length > 0 &&
          /^[a-z]+$/.test(ghostLower) &&
          getQuanpinIndex().canSegmentFull(ghostLower) &&
          !EN_CONTRACTION_PREFIXES.has(ghostLower)) ||
        (!ghostLower && lastSeg?.lang === 'zh');
      if (afterZhForApostrophe) {
        if (this.previewSession) {
          this.confirmPreviewSession();
        }
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.clearQuanpinGhostSettle();
        if (this.activeClause.ghostKey) {
          const flushed = this.activeClause.ghostKey;
          this.activeClause.ghostKey = '';
          this.activeClause.trailingSpace = false;
          this.caretIndicator.hideGhostKey();
          this.appendLettersToTokens(this.activeClause, flushed);
          this.finishLetterDecodeOnClause(this.activeClause);
        }
        const curTok = this.activeClause.tokens[this.activeClause.tokens.length - 1];
        if (curTok && curTok.kind === 'word' && !curTok.raw.endsWith("'")) {
          curTok.raw += "'";
        }
        return;
      }
    }

    if (isBoundaryPunctuation(e.key)) {
      this.lastZhSyllableLandedAt = 0;
      const selInfo = this.editorAdapter.getSelectionInfo(target);
      if (selInfo && !selInfo.isCollapsed) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.retireActiveClauseBeforeSelectionEdit();
        const beforeCaret = selInfo.text.slice(0, selInfo.start);
        const { decision } = this.settings.autoPunctuation
          ? this.classifyPunctuationLayer1Internal(e.key, null, beforeCaret)
          : { decision: { useZh: false, uncertain: false, trackInClause: false } };
        if (decision.trackInClause) {
          this.handlePunctuationSelectionReplacement(selInfo, e.key, decision);
        } else {
          this.executeSelectionReplacement(target, selInfo, e.key, selInfo.start + e.key.length);
        }
        return;
      }

      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      const isAtActiveEnd = Boolean(
        this.activeClause && this.isCaretAtActiveClauseEnd(target)
      );

      // Dynamic Glued Reversal Rule 3(c): immediate '(' or '.' after an English/raw post-dot clause (`foo.bar()`, `a.b.c`)
      if ((e.key === '(' || e.key === '.') && this.activeClause && isAtActiveEnd) {
        this.maybeFlipGluedDotBeforeOperatorOrSuffixClause(this.activeClause, e.key);
      }

      const posNow = this.getEffectiveTextAndCaret(target);
      const beforeCaret = posNow ? posNow.text.slice(0, posNow.caretOffset) : '';

      // Dynamic Glued Reversal Rule 2a: immediate '.' after '。' (`..`) or ':' after '：' (`std::vector`)
      if (
        (e.key === '.' || e.key === ':') &&
        posNow &&
        (!this.activeClause ||
          (this.activeClause.renderedLength === 0 && !this.activeClause.ghostKey))
      ) {
        const adj = this.findAdjacentTrailingPunctClause(
          target,
          posNow.caretOffset,
          e.key === '.' ? DOT_RAW_SET : DOT_OR_COLON_RAW_SET
        );
        const adjLast = adj?.segments[adj.segments.length - 1];
        if (adj && adjLast && adjLast.raw === e.key && adjLast.text !== e.key) {
          this.flipTrailingPunctInClause(adj, 'ascii', posNow.caretOffset, 'glued-repeat-punct');
          if (e.key === ':') {
            this.restoreGluedLowercaseBeforePunctInClause(adj);
          }
          this.syncGoogleDocsNativeKey(target, e);
          return;
        }
      }

      const clauseForPunct =
        this.activeClause && (!this.activeClause.ghostKey || isAtActiveEnd)
          ? this.activeClause
          : null;
      const { decision, predecodedSegments, predecodedSpanPriors } = this.settings.autoPunctuation
        ? this.classifyPunctuationLayer1Internal(e.key, clauseForPunct, beforeCaret)
        : {
            decision: { useZh: false, uncertain: false, trackInClause: false },
            predecodedSegments: undefined,
            predecodedSpanPriors: undefined,
          };

      if (
        decision.trackInClause &&
        (posNow || (this.activeClause && this.isCaretAtActiveClauseEnd(target)))
      ) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.handlePunctuationKey(
          target,
          e.key,
          decision,
          predecodedSegments,
          predecodedSpanPriors
        );
        return;
      }

      if (this.activeClause) {
        if (e.key === ':') {
          this.restoreGluedLowercaseIfAutoCased(this.activeClause);
        }
        const keepSpace = e.key === '(' || e.key === '<';
        const finalizeOneDrop = PROSE_PUNCT_KEYS.has(e.key) || e.key === '\\';
        this.commitActiveClause(keepSpace, finalizeOneDrop);
      }
      this.syncGoogleDocsNativeKey(target, e);
      return;
    }

    // 8. Alphabetic keystrokes -> direct filter inside open Chinese char reselect (when in Chinese wing),
    //    else 0ms Layer 1 stream!
    if (isLetterKey(e.key)) {
      if (
        this.previewSession &&
        this.reselectBar.isVisible() &&
        this.previewSession.targetMode === 'char' &&
        (this.previewSession.filterQuery.length > 0 ||
          this.previewSession.previewIndex >= this.previewSession.enCount) &&
        !e.shiftKey &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey
      ) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        if (this.previewSession.filterQuery.length < 12) {
          this.updatePreviewFilter(this.previewSession.filterQuery + e.key.toLowerCase());
        }
        return;
      }
      if (
        !this.editorAdapter.getTextAndCaret(target) &&
        !this.editorAdapter.getSelectionInfo(target)
      ) {
        return;
      }
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation?.();
      this.handleLetterKey(target, e.key);
      return;
    }

    // 9. Any other printable char (digits, backticks, brackets, operators) commits active clause first
    //    while preserving any explicit Space the user typed before the digit/symbol (e.g. "圆周率是 3.14", "用 `name`").
    if (e.key.length === 1) {
      this.lastZhSyllableLandedAt = 0;
      const selInfo = this.editorAdapter.getSelectionInfo(target);
      if (selInfo && !selInfo.isCollapsed) {
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation?.();
        this.retireActiveClauseBeforeSelectionEdit();
        this.executeSelectionReplacement(target, selInfo, e.key, selInfo.start + e.key.length);
        return;
      }
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause?.ghostKey && this.isCaretAtActiveClauseEnd(target)) {
        this.flushGhostKeyToClause();
      }
      if ((e.key === '[' || e.key === '=') && this.activeClause && this.isCaretAtActiveClauseEnd(target)) {
        this.maybeFlipGluedDotBeforeOperatorOrSuffixClause(this.activeClause, e.key);
      }
      const posNow = this.getEffectiveTextAndCaret(target);
      // Dynamic Glued Reversal Rules 1 & 2b: `[0-9]` after `。`/`：` or `/` after `：` preceded by `'en'`/`'raw'`
      if (
        posNow &&
        (!this.activeClause || this.activeClause.renderedLength === 0) &&
        (/^[0-9]$/.test(e.key) || e.key === '/')
      ) {
        const expectedSet = e.key === '/' ? new Set([':']) : DOT_OR_COLON_RAW_SET;
        const adj = this.findAdjacentTrailingPunctClause(target, posNow.caretOffset, expectedSet);
        const adjLast = adj?.segments[adj.segments.length - 1];
        if (
          adj &&
          adjLast &&
          adjLast.text !== adjLast.raw &&
          this.isPunctClausePrecededByLatinOrDigit(adj, posNow.text)
        ) {
          this.flipTrailingPunctInClause(
            adj,
            'ascii',
            posNow.caretOffset,
            e.key === '/' ? 'glued-slash' : 'glued-digit'
          );
          if (e.key === '/') {
            this.restoreGluedLowercaseBeforePunctInClause(adj);
          }
        }
      }
      if (this.activeClause) {
        if (/^[0-9/\-_]$/.test(e.key)) {
          this.restoreGluedLowercaseIfAutoCased(this.activeClause);
        }
        this.commitActiveClause(true);
      }
      this.syncGoogleDocsNativeKey(target, e);
    }
  };

  /**
   * When a user types a lowercase tech word (e.g. "http" -> "HTTP", "python" -> "Python", "docker" -> "Docker")
   * and immediately glues it (no Space) to a URL/CLI/digit character (`:`, `/`, `-`, `_`, `0-9`),
   * restore the user's literal lowercase spelling so `http://`, `python3`, `docker-compose` stay valid code.
   */
  private restoreGluedLowercaseIfAutoCased(clause: ActiveClause): void {
    if (clause.ghostKey || clause.trailingSpace) return;
    const lastTok = clause.tokens[clause.tokens.length - 1];
    if (!lastTok || lastTok.kind !== 'word') return;
    const lastSeg = clause.segments[clause.segments.length - 1];
    const lastSpan = clause.spans[clause.spans.length - 1];
    if (!lastSeg || !lastSpan || lastSeg.lang !== 'en') return;
    if (lastSeg.raw === lastSeg.raw.toLowerCase() && lastSeg.text !== lastSeg.raw) {
      const nextSegs = cloneSegments(clause.segments);
      const targetSeg = nextSegs[nextSegs.length - 1];
      targetSeg.text = lastSeg.raw;
      targetSeg.alternatives = [lastSeg.raw];
      targetSeg.uncertain = false;
      targetSeg.userLocked = true;
      const rendered = renderSegmentsWithSpans(nextSegs, this.settings.autoSpaceCjkLatin);
      const nextCaret = clause.anchorOffset + rendered.text.length;
      this.writeClauseToDom(clause, nextSegs, rendered.spans, rendered.text, nextCaret);
    }
  }

  private isCaretInsideMarkdownCode(el: HTMLElement): boolean {
    const selInfo = this.editorAdapter.getSelectionInfo(el);
    if (selInfo && !selInfo.isCollapsed) {
      if (selInfo.start === 0) return false;
      return isInsideMarkdownCode(selInfo.text.slice(0, selInfo.start));
    }
    const pos = this.getEffectiveTextAndCaret(el);
    if (!pos || pos.caretOffset === 0) return false;
    return isInsideMarkdownCode(pos.text.slice(0, pos.caretOffset));
  }

  private getEffectiveTextAndCaret(el: HTMLElement): TextAndCaret | null {
    const pos = this.editorAdapter.getTextAndCaret(el);
    if (!pos) return null;
    const pending = this.editorAdapter.getPendingAsyncFlush(el);
    if (!pending) return pos;
    const host = this.editorAdapter.getHostElement(el);
    if (pending.isMultiBlock && pending.beforeHostText !== undefined) {
      const normHostDom = (host.textContent ?? '').replace(/\u00A0/g, ' ');
      if (
        normHostDom === pending.beforeHostText.replace(/\u00A0/g, ' ') &&
        pending.block.isConnected &&
        (!pending.endBlock || pending.endBlock.isConnected)
      ) {
        return {
          text: pending.latestExpectedText,
          caretOffset: pending.latestExpectedCaret,
        };
      }
      return pos;
    }
    const activeBlock = this.editorAdapter.getActiveBlock(el);
    if (
      activeBlock &&
      activeBlock !== pending.block &&
      !(activeBlock === el && el.contains(pending.block))
    ) {
      return pos;
    }
    const normDom = pos.text.replace(/\u00A0/g, ' ');
    const normBefore = pending.beforeText.replace(/\u00A0/g, ' ');
    if (normDom !== normBefore) {
      return pos;
    }
    return {
      text: pending.latestExpectedText,
      caretOffset: pending.latestExpectedCaret,
    };
  }

  private isClauseSyncedWithPendingAsync(clause: ActiveClause, domText: string): boolean {
    const pending = this.editorAdapter.getPendingAsyncFlush(clause.element);
    if (!pending) return false;
    const normExpected = pending.latestExpectedText.replace(/\u00A0/g, ' ');
    const normClause = clause.renderedText.replace(/\u00A0/g, ' ');
    if (pending.isMultiBlock && pending.beforeHostText !== undefined) {
      const normHostDom = (clause.element.textContent ?? '').replace(/\u00A0/g, ' ');
      if (
        normHostDom !== pending.beforeHostText.replace(/\u00A0/g, ' ') ||
        !pending.block.isConnected ||
        (pending.endBlock && !pending.endBlock.isConnected)
      ) {
        return false;
      }
      return (
        clause.anchorOffset >= 0 &&
        clause.anchorOffset + normClause.length <= normExpected.length &&
        normExpected.slice(clause.anchorOffset, clause.anchorOffset + normClause.length) ===
          normClause
      );
    }
    if (
      clause.blockElement &&
      clause.blockElement !== pending.block &&
      !(clause.blockElement === clause.element && clause.element.contains(pending.block))
    ) {
      return false;
    }
    const normDom = domText.replace(/\u00A0/g, ' ');
    const normBefore = pending.beforeText.replace(/\u00A0/g, ' ');
    if (normDom !== normBefore) {
      return false;
    }
    if (
      clause.anchorOffset === pending.replaceStart &&
      pending.replaceEnd <= normDom.length
    ) {
      const expectedFromClause =
        normDom.slice(0, pending.replaceStart) +
        normClause +
        normDom.slice(pending.replaceEnd);
      if (normExpected === expectedFromClause) {
        return true;
      }
    }
    return (
      clause.anchorOffset >= 0 &&
      clause.anchorOffset + normClause.length <= normExpected.length &&
      normExpected.slice(clause.anchorOffset, clause.anchorOffset + normClause.length) === normClause
    );
  }

  private ensureClauseAtCaret(el: HTMLElement): ActiveClause | null {
    const host = this.editorAdapter.getHostElement(el);
    const pos = this.editorAdapter.getTextAndCaret(host);
    if (!pos) return null;
    const activeBlock = this.editorAdapter.getActiveBlock(host);
    const asyncPending = this.editorAdapter.isAsyncFlushPending(host);

    if (
      this.activeClause &&
      this.activeClause.element === host &&
      ((this.activeClause.blockElement ?? null) === activeBlock ||
        this.tryRebindDetachedBlock(this.activeClause, activeBlock, pos.text))
    ) {
      const pendingAsync = asyncPending ? this.editorAdapter.getPendingAsyncFlush(host) : null;
      const syncedPending = Boolean(
        pendingAsync && this.isClauseSyncedWithPendingAsync(this.activeClause, pos.text)
      );
      if (syncedPending && pendingAsync) {
        const effectiveCaret = pendingAsync.latestExpectedCaret;
        if (
          this.activeClauseJustTyped &&
          (this.activeClause.renderedLength > 0 || Boolean(this.activeClause.ghostKey)) &&
          effectiveCaret >= this.activeClause.anchorOffset &&
          effectiveCaret <=
            Math.max(
              this.activeClause.anchorOffset + this.activeClause.renderedLength,
              pendingAsync.replaceEnd
            )
        ) {
          return this.activeClause;
        }
      } else {
        const synced = this.ensureClauseSyncedWithDom(this.activeClause, pos.text, !asyncPending);
        const atEnd =
          pos.caretOffset === this.activeClause.anchorOffset + this.activeClause.renderedLength;
        if (synced && atEnd) {
          return this.activeClause;
        }
      }
    }

    // Caret moved elsewhere: finalize previous clause and open fresh clause at caret.
    // Refresh webpage context lazily (4s cooldown, idle callback) so new chat replies
    // arriving without blur immediately feed hotwords & recentContext to Layer 1 & Layer 2.
    this.commitActiveClause();
    this.scheduleWebpageContextRefresh(host);
    const effectivePos = this.getEffectiveTextAndCaret(host) ?? pos;
    const normBefore = effectivePos.text.slice(0, effectivePos.caretOffset).replace(/\u00A0/g, ' ');
    const matchedPendingSwitch =
      this.pendingEnglishSwitch !== null &&
      this.pendingEnglishSwitch.element === host &&
      this.pendingEnglishSwitch.offset === effectivePos.caretOffset;
    const afterChineseSpace = /[\u4e00-\u9fff] $/.test(normBefore);
    this.pendingEnglishSwitch = null;

    const clause: ActiveClause = {
      id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
      element: host,
      blockElement: activeBlock,
      anchorOffset: effectivePos.caretOffset,
      renderedLength: 0,
      renderedText: '',
      trailingSpace: false,
      tokens: [],
      segments: [],
      spans: [],
      lockedChoices: new Map(),
      ghostKey: '',
      preferEnglishAfterSpace: matchedPendingSwitch || afterChineseSpace,
      revision: 0,
      aiOverrides: [],
      lastKeystrokeAt: Date.now(),
    };
    this.activeClause = clause;
    return clause;
  }

  private getSpanPriorsForClause(clause: ActiveClause): AiSpanPrior[] {
    if (clause.aiOverrides.length === 0) return [];
    const streamText = getTokenStreamText(clause.tokens);
    clause.aiOverrides = clause.aiOverrides.filter((ov) =>
      isOverrideValidForTokens(ov, clause.tokens, streamText)
    );
    return clause.aiOverrides.map((ov) => ({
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
    }));
  }

  private isCaretAtActiveClauseEnd(el: HTMLElement): boolean {
    const host = this.editorAdapter.getHostElement(el);
    if (this.editorAdapter.hasSelection(host)) return false;
    if (!this.activeClause || this.activeClause.element !== host) return false;
    const activeBlock = this.editorAdapter.getActiveBlock(host);
    const pos = this.editorAdapter.getTextAndCaret(host);
    if (!pos) return false;
    if (
      (this.activeClause.blockElement ?? null) !== activeBlock &&
      !this.tryRebindDetachedBlock(this.activeClause, activeBlock, pos.text)
    ) {
      return false;
    }
    const pendingAsync = this.editorAdapter.getPendingAsyncFlush(host);
    if (pendingAsync && this.isClauseSyncedWithPendingAsync(this.activeClause, pos.text)) {
      return (
        pendingAsync.latestExpectedCaret ===
        this.activeClause.anchorOffset + this.activeClause.renderedLength
      );
    }
    if (!this.ensureClauseSyncedWithDom(this.activeClause, pos.text)) return false;
    return pos.caretOffset === this.activeClause.anchorOffset + this.activeClause.renderedLength;
  }

  private getClauseBlockDecodeContext(
    clause: ActiveClause,
    overrideBlockText?: string | null
  ): { leftContext: string; trailingContext: string } {
    let blockText = overrideBlockText ?? null;
    if (blockText === null) {
      const currentBlock = this.editorAdapter.getActiveBlock(clause.element);
      const isInClauseBlock =
        !clause.blockElement || (clause.blockElement ?? null) === currentBlock;
      if (isInClauseBlock) {
        blockText = this.getEffectiveTextAndCaret(clause.element)?.text ?? null;
      } else {
        blockText = this.editorAdapter.getBlockText(clause.element, clause.blockElement);
      }
    }
    if (blockText === null) {
      return { leftContext: '', trailingContext: '' };
    }
    const leftContext = blockText
      .slice(Math.max(0, clause.anchorOffset - 220), clause.anchorOffset)
      .replace(/\u00A0/g, ' ');
    const clauseEnd = Math.min(blockText.length, clause.anchorOffset + clause.renderedLength);
    const afterRaw = blockText
      .slice(clauseEnd, clauseEnd + 160)
      .replace(/\u00A0/g, ' ');
    const nlIdx = afterRaw.indexOf('\n');
    const rawTrailing = nlIdx >= 0 ? afterRaw.slice(0, nlIdx) : afterRaw;
    const trailingContext =
      clause.trailingSpace && rawTrailing && !/^\s/.test(rawTrailing)
        ? ` ${rawTrailing}`
        : rawTrailing;
    return { leftContext, trailingContext };
  }

  private isSegmentGluedToAsciiCodeInBlock(
    blockText: string | null,
    clauseAnchor: number,
    spanStart: number | undefined,
    spanEnd: number | undefined
  ): boolean {
    if (blockText === null || spanStart === undefined || spanEnd === undefined) return false;
    const absStart = clauseAnchor + spanStart;
    const absEnd = clauseAnchor + spanEnd;
    const leftCh = absStart > 0 ? blockText[absStart - 1] : '';
    const left2Ch = absStart > 1 ? blockText[absStart - 2] : '';
    const rightCh = absEnd < blockText.length ? blockText[absEnd] : '';
    const right2Ch = absEnd + 1 < blockText.length ? blockText[absEnd + 1] : '';
    const gluedLeft =
      leftCh === '-' ||
      leftCh === '_' ||
      leftCh === '/' ||
      (leftCh === '.' && /[A-Za-z0-9]/.test(left2Ch));
    const gluedRight =
      rightCh === '-' ||
      rightCh === '_' ||
      rightCh === '/' ||
      (rightCh === '.' && /[A-Za-z0-9]/.test(right2Ch));
    return gluedLeft || gluedRight;
  }

  private isClauseContinuingAsciiGlue(clause: ActiveClause): boolean {
    if (clause.anchorOffset <= 0) return false;
    const pos = this.getEffectiveTextAndCaret(clause.element);
    if (!pos) return false;
    const beforeAll = pos.text.slice(0, clause.anchorOffset).replace(/\u00A0/g, ' ');
    const before = beforeAll.slice(Math.max(0, beforeAll.length - 16));
    if (/[A-Za-z0-9]\.$/.test(before)) {
      const afterDotRaw =
        clause.tokens.length > 0 && clause.tokens[0].kind === 'word'
          ? clause.tokens[0].raw
          : clause.ghostKey;
      // Break out of `.` ASCII glue once a >=4-char pure-lowercase legal Xiaohe sequence appears
      // that is NOT a known English word or prefix (e.g. `strongRelativeWin.xlniviqm` -> "像你之前").
      const isAfterDotZh =
        this.decoder.getPinyinScheme() === 'quanpin'
          ? /^[a-z]+$/.test(afterDotRaw) && getQuanpinIndex().canSegmentFull(afterDotRaw)
          : this.decoder.getShuangpinAdapter().isCodeString(afterDotRaw) &&
            this.decoder.getShuangpinAdapter().isCompleteSequence(afterDotRaw);
      if (
        afterDotRaw.length >= 4 &&
        isAfterDotZh &&
        !this.decoder.isExactEnglishWord(afterDotRaw) &&
        !this.decoder.isValidEnglishPrefix(afterDotRaw)
      ) {
        return false;
      }
      return true;
    }
    if (
      /[A-Za-z0-9]['/_-]$/.test(before) ||
      /[A-Za-z0-9][(\[{<]$/.test(before) ||
      /(?:^|[\s])[{\[]\s*$/.test(before) ||
      /(?:^|[\s(])(?:<\/?|--|@|\$)$/.test(before) ||
      /[A-Za-z0-9_)\]}]\s*[=<>+\-*/&|]\s*$/.test(before)
    ) {
      return true;
    }
    // Continuation after comma inside ASCII parens/generics (e.g. "foo(a, name)", "Map<string, code>")
    if (
      /[A-Za-z0-9_'"\]})],\s*$/.test(before) &&
      (findUnclosedBracketPair(beforeAll, ')') === 'ascii' ||
        findUnclosedBracketPair(beforeAll, '>') === 'ascii')
    ) {
      return true;
    }
    return false;
  }

  private markZhSyllableLandedIfApplicable(clause: ActiveClause): void {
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

  private findAdjacentTrailingPunctClause(
    el: HTMLElement,
    caretOffset: number,
    expectedRawSet?: ReadonlySet<string>
  ): ActiveClause | null {
    const host = this.editorAdapter.getHostElement(el);
    const activeBlock = this.editorAdapter.getActiveBlock(host);
    const pos = this.getEffectiveTextAndCaret(host);
    const fullText = pos?.text ?? null;
    const history = this.clauseHistory.get(host) ?? [];
    for (let i = history.length - 1; i >= 0; i--) {
      const c = history[i];
      if (c === this.activeClause) continue;
      if (
        (c.blockElement ?? null) !== activeBlock &&
        !this.tryRebindDetachedBlock(c, activeBlock, fullText)
      ) {
        continue;
      }
      if (fullText !== null && !this.ensureClauseSyncedWithDom(c, fullText, false)) continue;
      if (c.trailingSpace) continue;
      if (c.anchorOffset + c.renderedLength !== caretOffset) continue;
      const lastSeg = c.segments[c.segments.length - 1];
      if (!lastSeg || lastSeg.lang !== 'punct' || lastSeg.userLocked) continue;
      if (expectedRawSet && !expectedRawSet.has(lastSeg.raw)) continue;
      return c;
    }
    return null;
  }

  private isPunctClausePrecededByLatinOrDigit(
    clause: ActiveClause,
    fullText: string
  ): boolean {
    if (clause.segments.length >= 2) {
      const prevSeg = clause.segments[clause.segments.length - 2];
      if (prevSeg && !clause.segments[clause.segments.length - 1]?.spaceBefore) {
        return prevSeg.lang === 'en' || prevSeg.lang === 'raw';
      }
    }
    const lastSpan = clause.spans[clause.spans.length - 1];
    const punctStart = clause.anchorOffset + (lastSpan?.start ?? 0);
    if (punctStart <= 0) return false;
    const prevCh = fullText[punctStart - 1] ?? '';
    return /[A-Za-z0-9_)\]}]/.test(prevCh);
  }

  private flipTrailingPunctInClause(
    clause: ActiveClause,
    targetForm: 'ascii' | 'zh',
    preserveCaretOffset: number,
    reason: string,
    markUncertain = false
  ): boolean {
    if (clause.segments.length === 0) return false;
    const lastIdx = clause.segments.length - 1;
    const lastSeg = clause.segments[lastIdx];
    if (!lastSeg || lastSeg.lang !== 'punct' || lastSeg.userLocked) return false;

    const asciiForm =
      ZH_TO_ASCII_PUNCTUATION_MAP[lastSeg.text] ??
      (CHINESE_PUNCTUATION_MAP[lastSeg.raw] ? lastSeg.raw : lastSeg.text);
    const zhForm = CHINESE_PUNCTUATION_MAP[asciiForm];
    if (!zhForm || asciiForm === zhForm) return false;

    const nextText = targetForm === 'ascii' ? asciiForm : zhForm;
    if (lastSeg.text === nextText) return false;
    const counterpart = targetForm === 'ascii' ? zhForm : asciiForm;

    const nextSegs = cloneSegments(clause.segments);
    const targetSeg = nextSegs[lastIdx];
    targetSeg.text = nextText;
    targetSeg.lang = 'punct';
    targetSeg.alternatives = [nextText, counterpart];
    targetSeg.selectedIndex = 0;
    targetSeg.uncertain = markUncertain;
    targetSeg.aiResolved = false;
    targetSeg.aiPass2Verified = false;
    targetSeg.aiConfidence = undefined;
    targetSeg.aiHadRightContext = undefined;
    targetSeg.aiRightContextLen = undefined;

    const ranges = computeSegmentStreamRanges(clause.tokens, nextSegs);
    const tailRange = ranges?.[lastIdx];
    if (tailRange && clause.aiOverrides.length > 0) {
      clause.aiOverrides = removeOverlappingAiOverrides(
        clause.aiOverrides,
        tailRange.rawStart,
        tailRange.rawEnd
      );
    }
    clause.revision += 1;
    const tokIdx = clause.tokens.length - 1;
    if (tokIdx >= 0 && clause.tokens[tokIdx]?.kind === 'punct') {
      clause.tokens[tokIdx].punctUseZh = targetForm === 'zh';
      clause.tokens[tokIdx].punctUncertain = markUncertain;
    }

    const rendered = renderSegmentsWithSpans(nextSegs, this.settings.autoSpaceCjkLatin);
    const finalText = clause.trailingSpace ? `${rendered.text} ` : rendered.text;
    const nextCaret =
      preserveCaretOffset >= clause.anchorOffset + clause.renderedLength
        ? clause.anchorOffset + finalText.length + (preserveCaretOffset - (clause.anchorOffset + clause.renderedLength))
        : preserveCaretOffset;
    const ok = this.writeClauseToDom(clause, nextSegs, rendered.spans, finalText, nextCaret);
    if (ok) {
      this.logDebug('gluedPunctFlip', `${reason} ${lastSeg.text}->${nextText}`);
    }
    return ok;
  }

  private restoreGluedLowercaseBeforePunctInClause(clause: ActiveClause): void {
    if (clause.segments.length < 2) return;
    const targetIdx = clause.segments.length - 2;
    const targetSeg = clause.segments[targetIdx];
    if (!targetSeg || targetSeg.lang !== 'en') return;
    if (targetSeg.raw === targetSeg.raw.toLowerCase() && targetSeg.text !== targetSeg.raw) {
      const nextSegs = cloneSegments(clause.segments);
      const upd = nextSegs[targetIdx];
      upd.text = targetSeg.raw;
      upd.alternatives = [targetSeg.raw];
      upd.uncertain = false;
      upd.userLocked = true;
      const rendered = renderSegmentsWithSpans(nextSegs, this.settings.autoSpaceCjkLatin);
      const finalText = clause.trailingSpace ? `${rendered.text} ` : rendered.text;
      const nextCaret = clause.anchorOffset + finalText.length;
      this.writeClauseToDom(clause, nextSegs, rendered.spans, finalText, nextCaret);
    }
  }

  private maybeFlipGluedDotBeforeOperatorOrSuffixClause(
    clause: ActiveClause,
    triggerKey: string
  ): void {
    if (clause.trailingSpace) return;
    if (!clause.ghostKey && clause.segments.length === 0) return;
    if (triggerKey !== '(' && triggerKey !== '.' && triggerKey !== '[' && triggerKey !== '=') {
      return;
    }
    const pos = this.getEffectiveTextAndCaret(clause.element);
    if (!pos) return;
    const adj = this.findAdjacentTrailingPunctClause(
      clause.element,
      clause.anchorOffset,
      DOT_RAW_SET
    );
    const adjLast = adj?.segments[adj.segments.length - 1];
    if (!adj || !adjLast || adjLast.text !== '。' || adjLast.userLocked) return;
    if (!this.isPunctClausePrecededByLatinOrDigit(adj, pos.text)) return;
    let isAllAsciiOrRaw =
      clause.segments.length > 0 &&
      clause.segments.every((s) => s.lang === 'en' || s.lang === 'raw');
    if (clause.ghostKey) {
      const effectiveTokens: ClauseToken[] = clause.tokens.map((t) => ({ ...t }));
      const lastTok = effectiveTokens[effectiveTokens.length - 1];
      if (lastTok && lastTok.kind === 'word') {
        lastTok.raw += clause.ghostKey;
      } else {
        effectiveTokens.push({ kind: 'word', raw: clause.ghostKey });
      }
      const decodeCtx = this.getClauseBlockDecodeContext(clause, pos.text);
      const trial = this.decoder.decodeClause(effectiveTokens, {
        autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
        autoPunctuation: this.settings.autoPunctuation,
        preferEnglish: this.isClauseContinuingAsciiGlue(clause),
        preferEnglishAfterSpace: Boolean(clause.preferEnglishAfterSpace),
        preferAsciiDotSuffix: this.shouldPreferAsciiDotSuffix(clause),
        spanPriors: this.getSpanPriorsForClause(clause),
        leftContext: decodeCtx.leftContext,
        trailingContext: decodeCtx.trailingContext,
      });
      isAllAsciiOrRaw =
        trial.length > 0 && trial.every((s) => s.lang === 'en' || s.lang === 'raw');
    }
    if (!isAllAsciiOrRaw) return;
    this.flipTrailingPunctInClause(
      adj,
      'ascii',
      pos.caretOffset,
      `glued-member-${triggerKey}`
    );
    this.autoFlippedDotClauses.delete(adj);
  }

  private maybeRetryPrecedingUncertainClauses(
    laterClause: ActiveClause,
    punctOnly = false
  ): void {
    const host = laterClause.element;
    const history = this.clauseHistory.get(host);
    if (!history || history.length === 0) return;
    const hasContent = laterClause.segments.some(
      (s) => s.lang !== 'punct' && s.lang !== 'raw' && s.text.trim().length > 0
    );
    if (!hasContent || laterClause.renderedLength === 0) return;

    const pos = this.getEffectiveTextAndCaret(host);
    const blockText = pos?.text ?? this.editorAdapter.getBlockText(host, laterClause.blockElement);
    const laterBlock = laterClause.blockElement ?? null;
    const scheme = this.settings.pinyinScheme;
    let scannedNonPunct = 0;

    for (let i = history.length - 1; i >= 0; i--) {
      const c1 = history[i];
      if (c1 === laterClause) continue;
      if (
        (c1.blockElement ?? null) !== laterBlock &&
        !this.tryRebindDetachedBlock(c1, laterBlock, blockText)
      ) {
        continue;
      }
      const c1End = c1.anchorOffset + c1.renderedLength;
      if (laterClause.anchorOffset < c1End) continue;

      const c1Last = c1.segments[c1.segments.length - 1];
      const isPunctTail = Boolean(c1Last && c1Last.lang === 'punct');

      if (punctOnly) {
        if (this.crossClausePunctRetried.has(c1)) continue;
        if (laterClause.anchorOffset - c1End > 3) continue;
        if (
          !c1Last ||
          c1Last.lang !== 'punct' ||
          c1Last.userLocked ||
          (!c1Last.uncertain &&
            !(c1Last.aiResolved === true && c1Last.aiHadRightContext === false)) ||
          c1Last.aiHadRightContext
        ) {
          continue;
        }
        const tailRaw =
          blockText !== null
            ? blockText
                .slice(c1End, c1End + 160)
                .replace(/\u00A0/g, ' ')
                .split('\n')[0] ?? ''
            : laterClause.renderedText;
        const trailingContext = tailRaw.trim().length > 0 ? tailRaw : '';
        if (!hasMeaningfulTrailingContext(trailingContext)) {
          continue;
        }
        if (this.clauseHasLayer2Targets(c1, trailingContext)) {
          this.crossClausePunctRetried.add(c1);
          const c1Ranges = computeSegmentStreamRanges(c1.tokens, c1.segments);
          const tailRange = c1Ranges?.[c1.segments.length - 1];
          if (tailRange && c1.aiOverrides.length > 0) {
            for (const ov of c1.aiOverrides) {
              if (
                ov.rawStart < tailRange.rawEnd &&
                ov.rawEnd > tailRange.rawStart &&
                !ov.hadRightContext
              ) {
                ov.pass2Verified = false;
                ov.rightContextLen = undefined;
              }
            }
          }
          c1.revision += 1;
          const rev = c1.revision;
          setTimeout(() => {
            if (this.mounted && c1.revision === rev) {
              this.enqueueLayer2Rescore(c1, rev, true, false);
            }
          }, Math.min(40, this.settings.rescoreDelayMs));
        }
        break;
      }

      const contentSegs = c1.segments.some(
        (s) => s.lang !== 'punct' && s.lang !== 'raw' && s.text.trim().length > 0
      );
      if (!contentSegs) {
        if (SENTENCE_STOP_RE.test(c1.renderedText)) break;
        continue;
      }
      if (SENTENCE_STOP_RE.test(c1.renderedText)) break;
      const gapText = blockText !== null ? blockText.slice(c1End, laterClause.anchorOffset) : '';
      if (SENTENCE_STOP_RE.test(gapText)) break;
      if (laterClause.anchorOffset - c1End > MAX_CROSS_CLAUSE_RIGHT_WINDOW_CHARS) break;
      if (scannedNonPunct >= MAX_CROSS_CLAUSE_RIGHT_SCAN) break;
      scannedNonPunct++;

      const tailRaw =
        blockText !== null
          ? blockText
              .slice(c1End, c1End + MAX_CROSS_CLAUSE_RIGHT_WINDOW_CHARS)
              .replace(/\u00A0/g, ' ')
              .split('\n')[0] ?? ''
          : laterClause.renderedText;
      if (!hasMeaningfulTrailingContext(tailRaw)) continue;
      const tailChars = countSameSentenceTrailingChars(tailRaw);
      const curTailNorm = sliceTrailingSameSentence(tailRaw).replace(/\s+/g, '');
      const curTailPrefix = curTailNorm.slice(0, 12);
      const prevPrefix = c1.lastCrossClauseRetryTailPrefix;
      const midLineInserted = Boolean(
        prevPrefix && !(curTailNorm.startsWith(prevPrefix) || prevPrefix.startsWith(curTailNorm))
      );
      if (midLineInserted) {
        resetClauseFixedPointState(c1);
        for (const s of c1.segments) {
          if (s.userLocked || s.lang === 'punct' || s.lang === 'raw') continue;
          s.aiHadRightContext = false;
          s.aiRightContextLen = undefined;
        }
      } else if (
        c1.lastCrossClauseRetryTailChars !== undefined &&
        tailChars < c1.lastCrossClauseRetryTailChars
      ) {
        c1.lastCrossClauseRetryTailChars = tailChars;
        c1.pendingCrossClauseRetryTailChars = undefined;
      }

      const retryCount = c1.crossClauseRetryCount ?? 0;
      const prevScheduledTail = Math.max(
        c1.lastCrossClauseRetryTailChars ?? 0,
        c1.pendingCrossClauseRetryTailChars ?? 0
      );
      if (
        retryCount >= MAX_CROSS_CLAUSE_RIGHT_RETRIES ||
        (!midLineInserted && tailChars <= prevScheduledTail)
      ) {
        continue;
      }

      const skipSpanDueToSettled =
        c1.spanBoundariesSettledText === c1.renderedText && !midLineInserted;
      const hasSpanCands =
        !skipSpanDueToSettled && this.decoder.buildChineseSpanCandidates(c1.segments).length > 0;
      const hasRetryableSeg = c1.segments.some((s, idx) => {
        if (s.userLocked || s.lang === 'punct' || s.lang === 'raw') return false;
        const hasChoice =
          s.alternatives.length > 1 ||
          (s.lang === 'zh' && cleanOptionsForSlot(s, scheme).length >= 2);
        if (!hasChoice && !hasSpanCands) {
          return false;
        }
        const isHomograph = isBilingualHomographRaw(s.raw, scheme);
        const relevantLang = s.lang === 'zh' || isHomograph || s.uncertain;
        if (!relevantLang) return false;
        return !isSettledAiSegment(s, idx, c1.segments.length, c1.segments, scheme, tailChars);
      });
      if (!hasRetryableSeg) continue;

      const baseRev = c1.revision;
      const queuedIdx = this.rescoreJobQueue.findIndex((j) => j.clause === c1);
      if (queuedIdx >= 0) {
        // Queued job for c1 will read fresh DOM trailingContext at dispatch time without consuming retry budget.
        this.rescoreJobQueue[queuedIdx].maxIterations = Math.max(
          this.rescoreJobQueue[queuedIdx].maxIterations ?? 1,
          3
        );
        c1.lastCrossClauseRetryTailChars = tailChars;
        c1.pendingCrossClauseRetryTailChars = undefined;
        c1.lastCrossClauseRetryTailPrefix = curTailPrefix;
        continue;
      }
      if (this.rescoreQueueCurrentClause === c1) {
        // Wait until the currently in-flight job finishes writing c1.segments before bumping revision.
        this.deferredCrossClauseRetries.set(c1, { baseRev, tailRaw, maxIterations: 3 });
        continue;
      }
      c1.pendingCrossClauseRetryTailChars = tailChars;
      const timer = setTimeout(() => {
        this.followUpTimers.delete(timer);
        if (c1.pendingCrossClauseRetryTailChars === tailChars) {
          c1.pendingCrossClauseRetryTailChars = undefined;
        }
        if (!this.mounted || c1.revision !== baseRev) return;
        if (this.pendingPatches.has(c1) || this.rescoreQueueCurrentClause === c1) {
          this.deferredCrossClauseRetries.set(c1, { baseRev, tailRaw, maxIterations: 3 });
          return;
        }
        const innerQueuedIdx = this.rescoreJobQueue.findIndex((j) => j.clause === c1);
        if (innerQueuedIdx >= 0) {
          this.rescoreJobQueue[innerQueuedIdx].maxIterations = Math.max(
            this.rescoreJobQueue[innerQueuedIdx].maxIterations ?? 1,
            3
          );
          c1.lastCrossClauseRetryTailChars = tailChars;
          c1.lastCrossClauseRetryTailPrefix = curTailPrefix;
          return;
        }
        if (!this.clauseHasLayer2Targets(c1, tailRaw)) return;
        c1.lastCrossClauseRetryTailChars = tailChars;
        c1.lastCrossClauseRetryTailPrefix = curTailPrefix;
        c1.crossClauseRetryCount = (c1.crossClauseRetryCount ?? 0) + 1;
        // If Pass-1 just re-segmented `c1` and its 30ms Pass-2 per-slot polish is still pending on
        // `baseRev`, preserve `skipSpanResegment = true` so right-context retry finishes Pass-2 polish
        // with the new trailing text instead of clobbering it back into a redundant Pass-1 span pass.
        const awaitingPass2Polish = this.pendingPass2PolishRev.get(c1) === baseRev;
        if (awaitingPass2Polish) {
          this.pendingPass2PolishRev.delete(c1);
        }
        const latestHasSpanCands =
          awaitingPass2Polish ||
          (c1.spanBoundariesSettledText === c1.renderedText && !midLineInserted)
            ? false
            : this.decoder.buildChineseSpanCandidates(c1.segments).length > 0;
        const nextRev = ++c1.revision;
        this.enqueueLayer2Rescore(c1, nextRev, !latestHasSpanCands, false, false, false, 0, 3);
      }, Math.min(20, this.settings.rescoreDelayMs));
      this.followUpTimers.add(timer);
    }
  }

  private finishLetterDecodeOnClause(clause: ActiveClause): void {
    const firstWordTok = clause.tokens.length >= 1 && clause.tokens[0]?.kind === 'word'
      ? clause.tokens[0]
      : null;
    const singleUnspacedWord = clause.tokens.length === 1 && firstWordTok !== null;
    const adjDotClause = singleUnspacedWord
      ? this.findAdjacentTrailingPunctClause(clause.element, clause.anchorOffset, DOT_RAW_SET)
      : null;
    const adjLast = adjDotClause?.segments[adjDotClause.segments.length - 1];
    const firstLower = firstWordTok ? firstWordTok.raw.toLowerCase() : '';
    const firstRaw = firstWordTok ? firstWordTok.raw : '';

    // Rule 3(a): Immediately flip '。' -> '.' when starting token matches ASCII_DOT_SUFFIXES (`decoder.ts`)
    // Exclude TitleCase prefixes (`Py`, `App`, `Go`) so `jev.Python` stays `jev。Python`.
    if (
      adjDotClause &&
      adjLast &&
      adjLast.text === '。' &&
      !adjLast.userLocked &&
      !/^[A-Z][a-z]/.test(firstRaw) &&
      ASCII_DOT_SUFFIXES.has(firstLower)
    ) {
      const posBefore = this.getEffectiveTextAndCaret(clause.element);
      if (posBefore && this.isPunctClausePrecededByLatinOrDigit(adjDotClause, posBefore.text)) {
        if (
          this.flipTrailingPunctInClause(
            adjDotClause,
            'ascii',
            posBefore.caretOffset,
            'dot-suffix',
            false
          )
        ) {
          this.autoFlippedDotClauses.add(adjDotClause);
        }
        const ok = this.redecodeAndRenderClause(clause);
        this.activeClauseJustTyped = ok && this.activeClause === clause;
        this.markZhSyllableLandedIfApplicable(clause);
        this.scheduleLayer2Rescore(clause);
        return;
      }
    }

    const ok = this.redecodeAndRenderClause(clause);

    // Rule 3(b) & Rule 3 Auto-Restore: inspect post-decode language of C2
    if (ok && adjDotClause && adjLast && !adjLast.userLocked) {
      const firstSeg = clause.segments[0];
      const posAfter = this.getEffectiveTextAndCaret(clause.element);
      if (adjLast.text === '。' && firstSeg?.lang === 'en' && singleUnspacedWord && posAfter) {
        const isTitleCaseWord = /^[A-Z][a-z]+$/.test(firstRaw);
        const isAllowedDotMemberShape =
          firstRaw === firstLower ||
          /^[a-z].*[A-Z]/.test(firstRaw) ||
          /^[A-Z]{2,3}$/.test(firstRaw);
        if (
          !isTitleCaseWord &&
          isAllowedDotMemberShape &&
          this.isPunctClausePrecededByLatinOrDigit(adjDotClause, posAfter.text)
        ) {
          if (
            this.flipTrailingPunctInClause(
              adjDotClause,
              'ascii',
              posAfter.caretOffset,
              'glued-en-member',
              false
            )
          ) {
            this.autoFlippedDotClauses.add(adjDotClause);
          }
          if (firstRaw === firstLower && firstSeg.text !== firstRaw) {
            this.redecodeAndRenderClause(clause);
          }
        }
      } else if (
        adjLast.text === '.' &&
        this.autoFlippedDotClauses.has(adjDotClause) &&
        !ASCII_DOT_SUFFIXES.has(firstLower) &&
        firstSeg?.lang === 'zh' &&
        posAfter
      ) {
        this.flipTrailingPunctInClause(
          adjDotClause,
          'zh',
          posAfter.caretOffset,
          'dot-suffix-zh-restore',
          true
        );
        this.autoFlippedDotClauses.delete(adjDotClause);
      }
    }

    this.activeClauseJustTyped = ok && this.activeClause === clause;
    this.markZhSyllableLandedIfApplicable(clause);
    if (ok) {
      this.maybeRetryPrecedingUncertainClauses(clause, true);
    }
    this.scheduleLayer2Rescore(clause);
  }

  private handleLetterKey(el: HTMLElement, key: string): void {
    this.lastKeystrokeAt = Date.now();
    this.keystrokeSeq += 1;
    this.lastNavWasVertical = false;
    this.reselectBar.hide();

    const ch = key;
    const selInfo = this.editorAdapter.getSelectionInfo(el);
    if (selInfo && !selInfo.isCollapsed) {
      this.retireActiveClauseBeforeSelectionEdit();
      const isUpperChar = ch >= 'A' && ch <= 'Z';
      const normBefore = selInfo.text
        .slice(0, selInfo.start)
        .replace(/\u00A0/g, ' ');
      const normAfterSel = selInfo.text
        .slice(selInfo.end)
        .replace(/\u00A0/g, ' ')
        .split('\n')[0] ?? '';
      const preferEn = /[\u4e00-\u9fff] $/.test(normBefore);
      const initialBlock =
        selInfo.kind === 'contenteditable' ? selInfo.block : null;
      const bypassGhost = this.decoder.shouldBypassGhostKeyForGluedAscii(
        ch,
        normBefore,
        normAfterSel
      );

      if (!isUpperChar && !bypassGhost) {
        const res = this.executeSelectionReplacement(
          el,
          selInfo,
          '',
          selInfo.start
        );
        if (!res.ok) return;
        const clause: ActiveClause = {
          id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
          element: selInfo.host,
          blockElement: res.settledBlock ?? initialBlock,
          anchorOffset: selInfo.start,
          renderedLength: 0,
          renderedText: '',
          trailingSpace: false,
          tokens: [],
          segments: [],
          spans: [],
          lockedChoices: new Map(),
          ghostKey: ch,
          preferEnglishAfterSpace: preferEn,
          revision: 0,
          aiOverrides: [],
          lastKeystrokeAt: this.lastKeystrokeAt,
        };
        this.activeClause = clause;
        this.activeClauseJustTyped = true;
        this.lastZhSyllableLandedAt = 0;
        if (this.rescoreTimer !== null) {
          clearTimeout(this.rescoreTimer);
          this.rescoreTimer = null;
        }
        this.caretIndicator.showGhostKey(el, ch);
        return;
      }

      const tokens: ClauseToken[] = [{ kind: 'word', raw: ch }];
      const clause: ActiveClause = {
        id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
        element: selInfo.host,
        blockElement: initialBlock,
        anchorOffset: selInfo.start,
        renderedLength: 0,
        renderedText: '',
        trailingSpace: false,
        tokens,
        segments: [],
        spans: [],
        lockedChoices: new Map(),
        ghostKey: '',
        preferEnglishAfterSpace: preferEn,
        revision: 0,
        aiOverrides: [],
        lastKeystrokeAt: this.lastKeystrokeAt,
      };
      const { decoded, spans, finalText } = this.computeRedecodedClause(
        clause,
        false,
        undefined,
        {
          leftContext: normBefore.slice(-220),
          trailingContext: normAfterSel.slice(0, 160),
        }
      );
      const nextCaret = selInfo.start + finalText.length;
      const res = this.executeSelectionReplacement(
        el,
        selInfo,
        finalText,
        nextCaret,
        clause
      );
      if (res.ok) {
        clause.segments = decoded;
        clause.spans = spans;
        clause.renderedLength = finalText.length;
        clause.renderedText = finalText;
        clause.blockElement = res.settledBlock;
        this.activeClause = clause;
        this.activeClauseJustTyped = true;
        this.markZhSyllableLandedIfApplicable(clause);
        this.scheduleLayer2Rescore(clause);
      }
      return;
    }

    const clause = this.ensureClauseAtCaret(el);
    if (!clause) return;
    clause.lastKeystrokeAt = this.lastKeystrokeAt;

    // Preserve capitalization for English words (e.g. "I", "Hello", "React") while Xiaohe uses lowercase internally
    const lower = key.toLowerCase();
    const decodeCtx = this.getClauseBlockDecodeContext(clause);
    const ghostLeftContext = clause.tokens.length === 0 ? decodeCtx.leftContext : '';
    const bypassGhostForGlued = this.decoder.shouldBypassGhostKeyForGluedAscii(
      ch,
      ghostLeftContext,
      decodeCtx.trailingContext
    );

    const isQuanpin = this.decoder.getPinyinScheme() === 'quanpin';
    if (isQuanpin) {
      this.clearQuanpinGhostSettle();
      const lastTokQp = clause.tokens[clause.tokens.length - 1];
      const lastSegQp = clause.segments[clause.segments.length - 1];
      const hasPriorZh = lastTokQp?.kind === 'word' && lastSegQp?.lang === 'zh';
      const isUpperQp = ch >= 'A' && ch <= 'Z';

      if (clause.ghostKey) {
        const combined = clause.ghostKey + ch;
        const { flushPrefix, nextGhostTail } = getQuanpinIndex().analyzeGhostTail(
          combined,
          (s) => this.decoder.isValidEnglishPrefix(s),
          (s) => this.decoder.isExactEnglishWord(s),
          hasPriorZh
        );
        if (!flushPrefix) {
          clause.ghostKey = nextGhostTail;
          this.activeClauseJustTyped = true;
          this.caretIndicator.showGhostKey(el, nextGhostTail);
          this.scheduleQuanpinGhostSettle(clause);
          return;
        }
        clause.ghostKey = '';
        clause.trailingSpace = false;
        this.appendLettersToTokens(clause, flushPrefix);
        this.finishLetterDecodeOnClause(clause);
        if (nextGhostTail) {
          clause.ghostKey = nextGhostTail;
          this.caretIndicator.showGhostKey(el, nextGhostTail);
          this.scheduleQuanpinGhostSettle(clause);
        } else {
          this.caretIndicator.hideGhostKey();
        }
        return;
      }

      if (
        !isUpperQp &&
        (!lastTokQp || lastTokQp.kind !== 'word' || hasPriorZh) &&
        !(!hasPriorZh && bypassGhostForGlued)
      ) {
        const { flushPrefix, nextGhostTail } = getQuanpinIndex().analyzeGhostTail(
          ch,
          (s) => this.decoder.isValidEnglishPrefix(s),
          (s) => this.decoder.isExactEnglishWord(s),
          hasPriorZh
        );
        if (!flushPrefix && nextGhostTail) {
          if (this.rescoreTimer !== null) {
            clearTimeout(this.rescoreTimer);
            this.rescoreTimer = null;
          }
          this.lastZhSyllableLandedAt = 0;
          clause.ghostKey = nextGhostTail;
          this.activeClauseJustTyped = true;
          this.caretIndicator.showGhostKey(el, nextGhostTail);
          this.scheduleQuanpinGhostSettle(clause);
          return;
        }
      }

      clause.trailingSpace = false;
      this.appendLettersToTokens(clause, ch);
      this.finishLetterDecodeOnClause(clause);
      return;
    }

    // If there was a pending ghost key, combine it with the new letter and decode immediately
    if (clause.ghostKey) {
      const combined = clause.ghostKey + ch;
      clause.ghostKey = '';
      clause.trailingSpace = false;
      this.caretIndicator.hideGhostKey();
      this.appendLettersToTokens(clause, combined);
      this.finishLetterDecodeOnClause(clause);
      return;
    }

    // Hold 1st lowercase keystroke of a brand new word in subtle inline ghost tail to avoid DOM churn on Xiaohe syllables.
    // Uppercase letters (A-Z, e.g. "I", "In", "It", "React") are NEVER Xiaohe initials -> write directly to DOM immediately!
    const lastTok = clause.tokens[clause.tokens.length - 1];
    const startingNewWord = !lastTok || lastTok.kind !== 'word';
    const isUpperChar = ch >= 'A' && ch <= 'Z';
    if (startingNewWord && !isUpperChar && !bypassGhostForGlued) {
      if (this.rescoreTimer !== null) {
        clearTimeout(this.rescoreTimer);
        this.rescoreTimer = null;
      }
      this.lastZhSyllableLandedAt = 0;
      clause.ghostKey = ch;
      this.activeClauseJustTyped = true;
      this.caretIndicator.showGhostKey(el, ch);
      return;
    }

    // If continuing an existing Chinese word of even length (e.g. "wo" -> "我"),
    // hold the odd 1st lowercase keystroke of the next syllable in ghost tail UNLESS appending forms an exact English word (e.g. "bu"+"g" -> "bug")!
    const lastSeg = clause.segments[clause.segments.length - 1];
    if (
      !isUpperChar &&
      lastTok &&
      lastTok.kind === 'word' &&
      !/[A-Z]/.test(lastTok.raw) &&
      lastSeg?.lang === 'zh' &&
      lastTok.raw.length % 2 === 0
    ) {
      const candidateRaw = lastTok.raw + lower;
      if (!this.decoder.isExactEnglishWord(candidateRaw)) {
        const trialTokens: ClauseToken[] = [
          ...clause.tokens.slice(0, -1),
          { kind: 'word', raw: candidateRaw },
        ];
        const trialSegs = this.decoder.decodeClause(trialTokens, {
          autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
          autoPunctuation: this.settings.autoPunctuation,
          preferEnglish: this.isClauseContinuingAsciiGlue(clause),
          preferEnglishAfterSpace: Boolean(clause.preferEnglishAfterSpace),
          spanPriors: this.getSpanPriorsForClause(clause),
          leftContext: decodeCtx.leftContext,
          trailingContext: decodeCtx.trailingContext,
        });
        const trialLast = trialSegs[trialSegs.length - 1];
        if (trialLast && trialLast.lang === 'raw' && trialLast.raw.length === 1) {
          if (this.rescoreTimer !== null) {
            clearTimeout(this.rescoreTimer);
            this.rescoreTimer = null;
          }
          this.lastZhSyllableLandedAt = 0;
          clause.ghostKey = ch;
          this.activeClauseJustTyped = true;
          this.caretIndicator.showGhostKey(el, ch);
          return;
        }
      }
    }

    clause.trailingSpace = false;
    this.appendLettersToTokens(clause, ch);
    this.finishLetterDecodeOnClause(clause);
  }

  private appendLettersToTokens(clause: ActiveClause, letters: string): void {
    clause.shrunkFromEnglish = false;
    const lastTok = clause.tokens[clause.tokens.length - 1];
    if (lastTok && lastTok.kind === 'word') {
      lastTok.raw += letters;
    } else {
      clause.tokens.push({ kind: 'word', raw: letters });
    }
  }

  private foldGhostKeyIntoTokens(clause: ActiveClause, clearTrailingSpace = true): boolean {
    this.clearQuanpinGhostSettle();
    if (!clause.ghostKey) return false;
    const ch = clause.ghostKey;
    clause.ghostKey = '';
    if (clearTrailingSpace) {
      clause.trailingSpace = false;
    }
    this.caretIndicator.hideGhostKey();
    this.appendLettersToTokens(clause, ch);
    return true;
  }

  private flushGhostKeyToClause(): void {
    this.lastZhSyllableLandedAt = 0;
    const clause = this.activeClause;
    if (!clause || !this.foldGhostKeyIntoTokens(clause)) return;
    this.redecodeAndRenderClause(clause);
  }

  private handleSpaceKey(el: HTMLElement): void {
    this.lastKeystrokeAt = Date.now();
    this.keystrokeSeq += 1;
    this.lastZhSyllableLandedAt = 0;
    const clause = this.activeClause;
    if (!clause || clause.element !== el) return;
    clause.lastKeystrokeAt = this.lastKeystrokeAt;
    clause.shrunkFromEnglish = false;

    // Atomically fold any pending 1-letter ghostKey (e.g. 'a' or 'i') into tokens WITHOUT
    // performing an intermediate DOM write — avoids 2 back-to-back execCommands that caused
    // single-letter Space swallowing in Lexical / ProseMirror / React editors!
    const hadGhost = this.foldGhostKeyIntoTokens(clause, false);

    const lastTok = clause.tokens[clause.tokens.length - 1];
    if (!lastTok || lastTok.kind === 'space') {
      // Explicit double-space inserts a literal space and commits
      const alreadyHadSpace = clause.trailingSpace;
      this.commitActiveClause();
      if (!alreadyHadSpace) {
        const spaceOffset = clause.anchorOffset + clause.renderedLength;
        const ok = this.replaceRangeSuppressed(
          el,
          spaceOffset,
          spaceOffset,
          ' ',
          spaceOffset + 1,
          clause.blockElement
        );
        if (ok) {
          this.shiftSubsequentClauses(clause, 1);
          this.caretIndicator.updatePosition(el);
        }
      }
      return;
    }

    const shouldTryOneDropFinalize = this.canFinalizeOneDropTrailing(clause);
    if (hadGhost || shouldTryOneDropFinalize) {
      this.flushPendingOverridesForClause(clause);
    }
    let spanPriors =
      hadGhost || shouldTryOneDropFinalize ? this.getSpanPriorsForClause(clause) : [];
    let continueAsciiGlue =
      hadGhost || shouldTryOneDropFinalize ? this.isClauseContinuingAsciiGlue(clause) : false;
    let preferAsciiDotSuffix =
      hadGhost || shouldTryOneDropFinalize ? this.shouldPreferAsciiDotSuffix(clause) : false;

    const spaceDecodeCtx =
      hadGhost ||
      shouldTryOneDropFinalize ||
      (clause.preferEnglishAfterSpace &&
        clause.tokens.length === 1 &&
        lastTok.kind === 'word' &&
        !this.decoder.isExactEnglishWord(lastTok.raw))
        ? this.getClauseBlockDecodeContext(clause)
        : null;

    // If a ghost key was folded in or an odd lowercase trailing word may recover via 1-drop, decode once
    let effectiveSegs =
      hadGhost || shouldTryOneDropFinalize
        ? this.decoder.decodeClause(clause.tokens, {
            autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
            autoPunctuation: this.settings.autoPunctuation,
            preferEnglish: continueAsciiGlue,
            preferEnglishAfterSpace: Boolean(clause.preferEnglishAfterSpace),
            preferAsciiDotSuffix,
            spanPriors,
            leftContext: spaceDecodeCtx?.leftContext ?? '',
            trailingContext: spaceDecodeCtx?.trailingContext ?? '',
            ...(shouldTryOneDropFinalize ? { finalizeTrailing: true } : {}),
          })
        : clause.segments;
    let decodedMatchesFinalize = shouldTryOneDropFinalize;

    let lastSeg = effectiveSegs[effectiveSegs.length - 1];
    const oneDropTriggered = Boolean(
      shouldTryOneDropFinalize && lastSeg?.lang === 'zh' && effectiveSegs.some((s) => s.isOneDrop)
    );
    let needRenderBeforeCommit = hadGhost || oneDropTriggered;

    // Prevent space-after-Chinese fusion: when `preferEnglishAfterSpace` kept a single trailing
    // non-exact-English word (e.g. "这个 da ") in English solely due to live-prefix heuristics,
    // re-decode on Space without trailing-prefix bias so Chinese commits cleanly and English starts fresh.
    if (
      clause.preferEnglishAfterSpace &&
      clause.tokens.length === 1 &&
      lastTok.kind === 'word' &&
      !this.decoder.isExactEnglishWord(lastTok.raw) &&
      lastSeg?.lang === 'en'
    ) {
      if (!(hadGhost || shouldTryOneDropFinalize)) {
        this.flushPendingOverridesForClause(clause);
        spanPriors = this.getSpanPriorsForClause(clause);
        continueAsciiGlue = this.isClauseContinuingAsciiGlue(clause);
        preferAsciiDotSuffix = this.shouldPreferAsciiDotSuffix(clause);
      }
      const neutralSegs = this.decoder.decodeClause(clause.tokens, {
        autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
        autoPunctuation: this.settings.autoPunctuation,
        preferEnglish: continueAsciiGlue,
        preferEnglishAfterSpace: false,
        preferAsciiDotSuffix,
        spanPriors,
        leftContext: spaceDecodeCtx?.leftContext ?? '',
        trailingContext: spaceDecodeCtx?.trailingContext ?? '',
      });
      const neutralLast = neutralSegs[neutralSegs.length - 1];
      if (neutralLast?.lang === 'zh') {
        clause.preferEnglishAfterSpace = false;
        effectiveSegs = neutralSegs;
        decodedMatchesFinalize = false;
        lastSeg = neutralLast;
        needRenderBeforeCommit = true;
      }
    }

    const isStandaloneBilingualHomograph =
      clause.tokens.length === 1 &&
      lastTok.kind === 'word' &&
      lastSeg?.lang === 'zh' &&
      this.decoder.isExactEnglishWord(lastTok.raw.toLowerCase());
    // Space immediately after Chinese is NEVER eaten: commit the Chinese clause cleanly,
    // render a literal visible ' ' right away, and signal the next clause to prefer English!
    // (Only a standalone clause-initial bilingual homograph like "he" / "name" stays in-clause
    // with `trailingSpace = true` so "he made a new file" can disambiguate retroactively.)
    if (lastSeg?.lang === 'zh' && !isStandaloneBilingualHomograph) {
      if (needRenderBeforeCommit) {
        this.lastZhSyllableLandedAt = 0;
        const canReuseEffective =
          (hadGhost || shouldTryOneDropFinalize) &&
          decodedMatchesFinalize === oneDropTriggered;
        const { decoded, spans, finalText } = this.computeRedecodedClause(
          clause,
          oneDropTriggered,
          canReuseEffective ? { decoded: effectiveSegs, spanPriors } : undefined
        );
        const spaceCaret = clause.anchorOffset + finalText.length + 1;
        const ok = this.writeClauseToDom(
          clause,
          decoded,
          spans,
          finalText,
          spaceCaret,
          ' '
        );
        this.pendingPatches.delete(clause);
        this.applyPendingPatchesIfAny(true);
        this.recordClauseInHistory(clause);
        this.maybeRetryPrecedingUncertainClauses(clause, false);
        if (this.activeClause === clause) {
          this.activeClause = null;
          this.activeClauseJustTyped = false;
        }
        if (ok) {
          this.pendingEnglishSwitch = {
            element: el,
            offset: clause.anchorOffset + clause.renderedLength + 1,
          };
          this.caretIndicator.updatePosition(el);
        }
        if (this.rescoreTimer !== null) {
          clearTimeout(this.rescoreTimer);
          this.rescoreTimer = null;
        }
        let rescoreTargetClause = clause;
        let forceMidStabilize = false;
        const spacePosNow = this.getEffectiveTextAndCaret(el);
        const spaceBlockNow =
          spacePosNow?.text ?? this.editorAdapter.getBlockText(el, clause.blockElement);
        if (spaceBlockNow && this.shouldReconcileMidSentenceClause(clause, spaceBlockNow)) {
          rescoreTargetClause = this.reconcileCommittedMidSentenceClause(clause);
          forceMidStabilize = rescoreTargetClause !== clause;
        }
        if (forceMidStabilize || this.clauseHasLayer2Targets(rescoreTargetClause)) {
          this.scheduleCommitLayer2Rescore(rescoreTargetClause, forceMidStabilize, false);
        } else {
          this.commitActionSeq = this.keystrokeSeq;
        }
        return;
      }
      this.commitActiveClause(false);
      const spaceOffset = clause.anchorOffset + clause.renderedLength;
      const ok = this.replaceRangeSuppressed(
        el,
        spaceOffset,
        spaceOffset,
        ' ',
        spaceOffset + 1,
        clause.blockElement
      );
      if (ok) {
        this.shiftSubsequentClauses(clause, 1);
        this.pendingEnglishSwitch = { element: el, offset: spaceOffset + 1 };
        this.caretIndicator.updatePosition(el);
      }
      return;
    }

    clause.tokens.push({ kind: 'space', raw: ' ' });
    // Render visible trailing space immediately in ONE single atomic DOM write (e.g. "I ", "a ", "i think ")
    clause.trailingSpace = true;

    const renderedOk = this.redecodeAndRenderClause(
      clause,
      false,
      decodedMatchesFinalize ? { decoded: effectiveSegs, spanPriors } : undefined
    );
    this.applyPendingPatchesIfAny(true);
    const hasSettledTrailingWord = clause.segments.some(
      (s) =>
        s.lang !== 'punct' &&
        s.lang !== 'raw' &&
        s.text.trim().length > 0 &&
        !(isBilingualHomographRaw(s.raw, this.settings.pinyinScheme) && s.uncertain)
    );
    if (renderedOk && this.activeClause === clause && hasSettledTrailingWord) {
      this.maybeRetryPrecedingUncertainClauses(clause, false);
    }
    this.scheduleLayer2Rescore(clause, 40);
  }

  /**
   * Layer 1 sentence-context punctuation classifier replacing blind English-token suppression.
   * Returns whether to convert to full-width, whether Layer 2 may verify/override it,
   * and whether to track the punctuation inside `clause.segments` with ASCII `raw`.
   */
  classifyPunctuationLayer1(
    key: string,
    activeClause: ActiveClause | null,
    beforeCaret: string
  ): PunctuationLayer1Decision {
    return this.classifyPunctuationLayer1Internal(key, activeClause, beforeCaret).decision;
  }

  private shouldRouteSemicolonAsShuangpinKey(target: HTMLElement): boolean {
    if (this.editorAdapter.hasSelection(target)) return false;
    const adapter = this.decoder.getShuangpinAdapter();
    if (!adapter.usesSemicolon) return false;
    const clause = this.activeClause;
    if (!clause || clause.element !== target) return false;
    if (!this.isCaretAtActiveClauseEnd(target)) return false;
    if (clause.trailingSpace && !clause.ghostKey) return false;
    if (this.isClauseContinuingAsciiGlue(clause)) return false;

    const lastSeg = clause.segments[clause.segments.length - 1];
    const lastTok = clause.tokens[clause.tokens.length - 1];
    const contentSegs = clause.segments.filter((s) => s.lang !== 'punct');
    const lastContentSeg = contentSegs[contentSegs.length - 1];
    const prevContentSeg = contentSegs.length >= 2 ? contentSegs[contentSegs.length - 2] : undefined;
    const hasZhInClause = clause.segments.some((s) => s.lang === 'zh');

    const posNow = this.getEffectiveTextAndCaret(target);
    const beforeClause = posNow
      ? posNow.text.slice(0, clause.anchorOffset).replace(/\u00A0/g, ' ')
      : '';
    const hasChineseBeforeOrInClause =
      hasZhInClause || (Boolean(beforeClause) && /[\u4e00-\u9fff]/.test(beforeClause));

    const isAsciiCodeContextBeforeClause = (): boolean => {
      if (!beforeClause) return false;
      const lineBeforeClause = beforeClause.slice(beforeClause.lastIndexOf('\n') + 1);
      if (
        findUnclosedBracketPair(beforeClause, ')') === 'ascii' ||
        findUnclosedBracketPair(beforeClause, '>') === 'ascii'
      ) {
        return true;
      }
      const unclosedDelim = findInnermostUnclosedAsciiDelimiter(lineBeforeClause);
      if (unclosedDelim && !/[\u4e00-\u9fff]/.test(unclosedDelim.contentAfter)) {
        return true;
      }
      return isTrailingAsciiCodeClauseBoundary(lineBeforeClause, hasChineseBeforeOrInClause);
    };

    return this.decoder.shouldRouteSemicolonAsShuangpin({
      ghostKey: clause.ghostKey,
      lastTokenKind: lastTok?.kind,
      lastTokenRaw: lastTok?.raw,
      lastSegLang: lastSeg?.lang,
      lastContentSegLang: lastContentSeg?.lang,
      lastContentSegRaw: lastContentSeg?.raw,
      prevContentSegLang: prevContentSeg?.lang,
      prevContentSegRaw: prevContentSeg?.raw,
      hasChineseContext: hasChineseBeforeOrInClause,
      isAsciiCodeBeforeClause: isAsciiCodeContextBeforeClause(),
      preferEnglishAfterSpace: clause.preferEnglishAfterSpace,
    });
  }

  private canFinalizeOneDropTrailing(clause: ActiveClause): boolean {
    if (
      clause.trailingSpace ||
      clause.preferEnglishAfterSpace ||
      this.isClauseContinuingAsciiGlue(clause)
    ) {
      return false;
    }
    const lastTok = clause.tokens[clause.tokens.length - 1];
    const rawLower = lastTok?.raw.toLowerCase() ?? '';
    return Boolean(
      lastTok &&
        lastTok.kind === 'word' &&
        !/[A-Z]/.test(lastTok.raw) &&
        lastTok.raw.length >= 5 &&
        lastTok.raw.length % 2 === 1 &&
        this.decoder.getShuangpinAdapter().isCodeString(rawLower)
    );
  }

  private classifyPunctuationLayer1Internal(
    key: string,
    activeClause: ActiveClause | null,
    beforeCaret: string
  ): {
    decision: PunctuationLayer1Decision;
    predecodedSegments?: DecodedSegment[];
    predecodedSpanPriors?: AiSpanPrior[];
  } {
    const mapped = CHINESE_PUNCTUATION_MAP[key];
    if (!mapped || mapped === key) {
      return { decision: { useZh: false, uncertain: false, trackInClause: false } };
    }

    const ghostSuffix = activeClause?.ghostKey ?? '';
    const effectiveBefore = ghostSuffix ? `${beforeCaret}${ghostSuffix}` : beforeCaret;
    const normBefore = effectiveBefore.replace(/\u00A0/g, ' ');
    const lineStart = normBefore.lastIndexOf('\n') + 1;
    const lineBefore = normBefore.slice(lineStart);
    const prevChar = normBefore.length > 0 ? normBefore[normBefore.length - 1] : '';

    // 1. Inside Markdown inline/fenced code: ALWAYS hard ASCII
    if (normBefore && isInsideMarkdownCode(normBefore)) {
      return { decision: { useZh: false, uncertain: false, trackInClause: false } };
    }

    // 2. Match closing ')' or '>' with its nearest unclosed opener ('(' vs '（', '<' vs '《')
    if (key === ')' || key === '>') {
      const matched = findUnclosedBracketPair(normBefore, key);
      if (matched === 'ascii') {
        return { decision: { useZh: false, uncertain: false, trackInClause: false } };
      }
      if (matched === 'zh') {
        return { decision: { useZh: true, uncertain: false, trackInClause: true } };
      }
    }

    const activeLastSeg =
      activeClause &&
      !activeClause.trailingSpace &&
      !ghostSuffix &&
      activeClause.segments.length > 0
        ? activeClause.segments[activeClause.segments.length - 1]
        : null;
    const directlyAfterZh =
      Boolean(activeLastSeg && activeLastSeg.lang === 'zh') ||
      /[\u4e00-\u9fff]$/.test(normBefore);

    // 3. Inside unclosed ASCII brackets or double quote -> hard ASCII, EXCEPT prose punctuation
    //    directly after Chinese or inside an unclosed `(` / `"` whose local content already has CJK.
    const unclosedDelimiter = findInnermostUnclosedAsciiDelimiter(lineBefore);
    if (unclosedDelimiter) {
      const allowZhInContainer =
        PROSE_PUNCT_KEYS.has(key) &&
        (directlyAfterZh ||
          ((unclosedDelimiter.opener === '(' || unclosedDelimiter.opener === '"') &&
            /[\u4e00-\u9fff]/.test(unclosedDelimiter.contentAfter)));
      if (!allowZhInContainer) {
        return { decision: { useZh: false, uncertain: false, trackInClause: false } };
      }
    }

    // 4. Operators / path separators / ellipsis / '::' / Windows drive colon
    if (
      CODING_PREV_OPERATOR_CHARS.has(prevChar) ||
      (key === '.' && normBefore.endsWith('..')) ||
      (key === ':' && prevChar === ':') ||
      (key === '\\' && prevChar === ':')
    ) {
      return { decision: { useZh: false, uncertain: false, trackInClause: false } };
    }

    // 5. URL schemes & single Windows drive letter (`http:`, `localhost:`, `C:`)
    if (key === ':') {
      const colonTokMatch = lineBefore.match(/(^|[\s(\[{<"'])([A-Za-z][A-Za-z0-9+.-]*)$/);
      if (colonTokMatch) {
        const tok = colonTokMatch[2];
        if (tok.length === 1 || URL_SCHEME_TOKENS.has(tok.toLowerCase())) {
          return { decision: { useZh: false, uncertain: false, trackInClause: false } };
        }
      }
    }

    // 6. Digit guard for '.', ':', ',' (keeps `3.14`, `192.168.1.1`, `10:30`, `1,000`, `v0.4.0`)
    if ((key === '.' || key === ':' || key === ',') && /[0-9]/.test(prevChar)) {
      return { decision: { useZh: false, uncertain: false, trackInClause: false } };
    }

    // 7. Angle brackets `<` and `>`: only convert directly after Chinese (`看<红楼梦>`);
    //    stay ASCII after `'en'` / `'raw'` / digit / operator / Space (`Array<string>`, `x < 20`).
    if (key === '<' || key === '>') {
      return {
        decision: directlyAfterZh
          ? { useZh: true, uncertain: false, trackInClause: true }
          : { useZh: false, uncertain: false, trackInClause: false },
      };
    }

    // 8. Opening `(`: ASCII when glued after `'en'` / `'raw'` / digit (`foo(bar)`) OR after explicit Space (`"用 (OpenJev)"`);
    //    convert to `（` directly after Chinese with no space (`"用(OpenJev)" -> "用（OpenJev）"`).
    if (key === '(') {
      return {
        decision: directlyAfterZh
          ? { useZh: true, uncertain: false, trackInClause: true }
          : { useZh: false, uncertain: false, trackInClause: false },
      };
    }

    // 9. Code-shaped token guard for `.`: keep tentatively `.` (tracked & uncertain)
    //    for paths, dotfiles/dotted chains, snake_case, lowercase camelCase, or kebab-case,
    //    EXCEPT when `lastAsciiTok` already ends with `.<knownExt>` (`src/core/decoder.ts.`).
    if (key === '.') {
      const asciiTokMatch = lineBefore.match(/([A-Za-z0-9_./\\-]+)$/);
      const lastAsciiTok = asciiTokMatch?.[1] ?? '';
      if (isCodeShapedDotToken(lastAsciiTok)) {
        return { decision: { useZh: false, uncertain: true, trackInClause: true } };
      }
    }

    // 10. Sentence-context check (isChineseSentenceContext)
    //     First, if all CJK before the caret came only from transient in-clause raw-skip prefixes
    //     of an English/ASCII token that finalizes purely to English with this prose punct, keep ASCII.
    let trialWithPunct: DecodedSegment[] | undefined;
    let trialSpanPriors: AiSpanPrior[] | undefined;
    let trialContinueAsciiGlue = false;
    let trialPreferEnAfterSpace = false;
    if (
      activeClause &&
      (!activeClause.trailingSpace || Boolean(ghostSuffix)) &&
      PROSE_PUNCT_KEYS.has(key) &&
      activeClause.anchorOffset >= lineStart
    ) {
      const sentenceBeforeActive = extractSentenceBeforeOnLine(
        lineBefore.slice(0, activeClause.anchorOffset - lineStart)
      );
      if (!/[\u4e00-\u9fff]/.test(sentenceBeforeActive)) {
        this.flushPendingOverridesForClause(activeClause);
        trialSpanPriors = this.getSpanPriorsForClause(activeClause);
        trialContinueAsciiGlue = this.isClauseContinuingAsciiGlue(activeClause);
        trialPreferEnAfterSpace = Boolean(activeClause.preferEnglishAfterSpace);
        const trialTokens: ClauseToken[] = activeClause.tokens.map((t) => ({ ...t }));
        if (ghostSuffix) {
          const lastActiveTok = trialTokens[trialTokens.length - 1];
          if (!activeClause.trailingSpace && lastActiveTok && lastActiveTok.kind === 'word') {
            lastActiveTok.raw += ghostSuffix;
          } else {
            trialTokens.push({ kind: 'word', raw: ghostSuffix });
          }
        }
        trialTokens.push({ kind: 'punct', raw: key });
        const punctDecodeCtx = this.getClauseBlockDecodeContext(activeClause);
        trialWithPunct = this.decoder.decodeClause(trialTokens, {
          autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
          autoPunctuation: this.settings.autoPunctuation,
          preferEnglish: trialContinueAsciiGlue,
          preferEnglishAfterSpace: trialPreferEnAfterSpace,
          preferAsciiDotSuffix: this.shouldPreferAsciiDotSuffix(activeClause),
          spanPriors: trialSpanPriors,
          leftContext: punctDecodeCtx.leftContext,
          trailingContext: punctDecodeCtx.trailingContext,
        });
        if (!trialWithPunct.some((s) => s.lang === 'zh')) {
          const track = activeClause.segments.some((s) => s.lang === 'zh');
          return {
            decision: {
              useZh: false,
              uncertain: false,
              trackInClause: track,
            },
            ...(track
              ? { predecodedSegments: trialWithPunct, predecodedSpanPriors: trialSpanPriors }
              : {}),
          };
        }
      }
    }

    const sentenceBefore = extractSentenceBeforeOnLine(lineBefore);
    const lastCjkMatch = [...sentenceBefore.matchAll(/[\u4e00-\u9fff]/g)].pop();
    if (!lastCjkMatch) {
      if (
        (PROSE_PUNCT_KEYS.has(key) || key === '\\') &&
        activeClause &&
        this.canFinalizeOneDropTrailing(activeClause)
      ) {
        let trialSegs: DecodedSegment[];
        if (
          trialWithPunct &&
          key !== ':' &&
          !trialContinueAsciiGlue &&
          !trialPreferEnAfterSpace
        ) {
          trialSegs = trialWithPunct.slice(0, -1);
        } else {
          this.flushPendingOverridesForClause(activeClause);
          const spanPriors = this.getSpanPriorsForClause(activeClause);
          const punctFinalCtx = this.getClauseBlockDecodeContext(activeClause);
          trialSegs = this.decoder.decodeClause(activeClause.tokens, {
            autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
            autoPunctuation: this.settings.autoPunctuation,
            preferEnglish: false,
            preferEnglishAfterSpace: false,
            preferAsciiDotSuffix: this.shouldPreferAsciiDotSuffix(activeClause),
            spanPriors,
            leftContext: punctFinalCtx.leftContext,
            trailingContext: punctFinalCtx.trailingContext,
            finalizeTrailing: true,
          });
        }
        const trialLast = trialSegs[trialSegs.length - 1];
        if (trialLast?.lang === 'zh' && trialSegs.some((s) => s.isOneDrop)) {
          return {
            decision: { useZh: true, uncertain: true, trackInClause: true },
            ...(trialWithPunct
              ? { predecodedSegments: trialWithPunct, predecodedSpanPriors: trialSpanPriors }
              : {}),
          };
        }
      }
      return { decision: { useZh: false, uncertain: false, trackInClause: false } };
    }

    const trailingAfterCjk = sentenceBefore.slice((lastCjkMatch.index ?? 0) + 1);
    const trailingAsciiWords = trailingAfterCjk.match(/[A-Za-z0-9'-]+/g) ?? [];
    if (
      trailingAsciiWords.length >= 3 &&
      trailingAsciiWords.some((w) => EN_CLAUSE_STRUCTURE_WORDS.has(w.toLowerCase()))
    ) {
      return {
        decision: { useZh: false, uncertain: true, trackInClause: true },
        ...(trialWithPunct
          ? { predecodedSegments: trialWithPunct, predecodedSpanPriors: trialSpanPriors }
          : {}),
      };
    }

    return {
      decision: {
        useZh: true,
        uncertain: !directlyAfterZh,
        trackInClause: true,
      },
      ...(trialWithPunct
        ? { predecodedSegments: trialWithPunct, predecodedSpanPriors: trialSpanPriors }
        : {}),
    };
  }

  private handlePunctuationSelectionReplacement(
    selInfo: SelectionRangeInfo,
    key: string,
    decision: PunctuationLayer1Decision
  ): void {
    this.lastKeystrokeAt = Date.now();
    this.lastZhSyllableLandedAt = 0;
    this.flushPendingLearnings();
    const punctTokens: ClauseToken[] = [
      {
        kind: 'punct',
        raw: key,
        punctUseZh: decision.useZh,
        punctUncertain: decision.uncertain,
      },
    ];
    const decoded = this.decoder.decodeClause(punctTokens, {
      autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
      autoPunctuation: this.settings.autoPunctuation,
      leftContext: selInfo.text
        .slice(Math.max(0, selInfo.start - 220), selInfo.start)
        .replace(/\u00A0/g, ' '),
      trailingContext: (
        selInfo.text
          .slice(selInfo.end, selInfo.end + 160)
          .replace(/\u00A0/g, ' ')
          .split('\n')[0] ?? ''
      ),
    });
    const rendered = renderSegmentsWithSpans(decoded, this.settings.autoSpaceCjkLatin);
    const clause: ActiveClause = {
      id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
      element: selInfo.host,
      blockElement: selInfo.kind === 'contenteditable' ? selInfo.block : null,
      anchorOffset: selInfo.start,
      renderedLength: 0,
      renderedText: '',
      trailingSpace: false,
      tokens: punctTokens,
      segments: decoded,
      spans: rendered.spans,
      lockedChoices: new Map(),
      ghostKey: '',
      revision: 1,
      aiOverrides: [],
      lastKeystrokeAt: this.lastKeystrokeAt,
    };
    const nextCaret = selInfo.start + rendered.text.length;
    const res = this.executeSelectionReplacement(
      selInfo.host,
      selInfo,
      rendered.text,
      nextCaret,
      clause
    );
    if (res.ok) {
      clause.segments = decoded;
      clause.spans = rendered.spans;
      clause.renderedLength = rendered.text.length;
      clause.renderedText = rendered.text;
      clause.blockElement = res.settledBlock;
      this.recordClauseInHistory(clause);
      this.maybeRetryPrecedingUncertainClauses(clause, false);
      this.updateHighlightsForElement(selInfo.host);
      if (this.rescoreTimer !== null) {
        clearTimeout(this.rescoreTimer);
        this.rescoreTimer = null;
      }
      this.scheduleCommitLayer2Rescore(clause, false, true);
    }
  }

  private handlePunctuationKey(
    el: HTMLElement,
    key: string,
    decision: PunctuationLayer1Decision,
    predecodedSegments?: DecodedSegment[],
    predecodedSpanPriors?: AiSpanPrior[]
  ): void {
    this.lastKeystrokeAt = Date.now();
    this.lastZhSyllableLandedAt = 0;

    if (this.activeClause && this.isCaretAtActiveClauseEnd(el)) {
      this.activeClause.lastKeystrokeAt = this.lastKeystrokeAt;
      const validPredecoded = predecodedSegments;
      this.foldGhostKeyIntoTokens(this.activeClause);
      this.activeClause.trailingSpace = false;
      this.activeClause.tokens.push({
        kind: 'punct',
        raw: key,
        punctUseZh: decision.useZh,
        punctUncertain: decision.uncertain,
      });
      let precomputed: { decoded: DecodedSegment[]; spanPriors: AiSpanPrior[] } | undefined;
      if (validPredecoded && validPredecoded.length > 0 && predecodedSpanPriors) {
        const tailSeg = validPredecoded[validPredecoded.length - 1];
        const mapped = CHINESE_PUNCTUATION_MAP[key];
        if (tailSeg && tailSeg.lang === 'punct' && tailSeg.raw === key && !tailSeg.aiResolved && mapped) {
          const useZhPunct = this.settings.autoPunctuation && decision.useZh;
          const nextPunctText = useZhPunct ? mapped : key;
          tailSeg.text = nextPunctText;
          tailSeg.uncertain = Boolean(decision.uncertain);
          tailSeg.alternatives = nextPunctText === mapped ? [mapped, key] : [key, mapped];
          precomputed = { decoded: validPredecoded, spanPriors: predecodedSpanPriors };
        }
      }
      this.redecodeAndRenderClause(this.activeClause, false, precomputed);
      // Trigger fast independent final rescore on clause boundary (cannot be cancelled by next clause),
      // and persist clause in editor history
      const finished = this.activeClause;
      this.recordClauseInHistory(finished);
      this.maybeRetryPrecedingUncertainClauses(finished, false);
      this.flushPendingLearnings();
      if (this.rescoreTimer !== null) {
        clearTimeout(this.rescoreTimer);
        this.rescoreTimer = null;
      }
      this.activeClause = null;
      this.activeClauseJustTyped = false;
      this.scheduleCommitLayer2Rescore(finished, false, true);
      return;
    }

    if (this.activeClause) {
      this.commitActiveClause();
    }
    this.flushPendingLearnings();
    const host = this.editorAdapter.getHostElement(el);
    const pos = this.getEffectiveTextAndCaret(host);
    if (!pos) return;
    const activeBlock = this.editorAdapter.getActiveBlock(host);
    const punctTokens: ClauseToken[] = [
      {
        kind: 'punct',
        raw: key,
        punctUseZh: decision.useZh,
        punctUncertain: decision.uncertain,
      },
    ];
    const decoded = this.decoder.decodeClause(punctTokens, {
      autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
      autoPunctuation: this.settings.autoPunctuation,
      leftContext: pos.text
        .slice(Math.max(0, pos.caretOffset - 220), pos.caretOffset)
        .replace(/\u00A0/g, ' '),
      trailingContext: (
        pos.text
          .slice(pos.caretOffset, pos.caretOffset + 160)
          .replace(/\u00A0/g, ' ')
          .split('\n')[0] ?? ''
      ),
    });
    const rendered = renderSegmentsWithSpans(decoded, this.settings.autoSpaceCjkLatin);
    const clause: ActiveClause = {
      id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
      element: host,
      blockElement: activeBlock,
      anchorOffset: pos.caretOffset,
      renderedLength: 0,
      renderedText: '',
      trailingSpace: false,
      tokens: punctTokens,
      segments: decoded,
      spans: rendered.spans,
      lockedChoices: new Map(),
      ghostKey: '',
      revision: 1,
      aiOverrides: [],
      lastKeystrokeAt: this.lastKeystrokeAt,
    };
    const nextCaret = pos.caretOffset + rendered.text.length;
    const ok = this.writeClauseToDom(clause, decoded, rendered.spans, rendered.text, nextCaret);
    if (ok) {
      this.recordClauseInHistory(clause);
      this.maybeRetryPrecedingUncertainClauses(clause, false);
      this.scheduleCommitLayer2Rescore(clause, false, true);
    }
  }

  private quanpinGhostSettleTimer: ReturnType<typeof setTimeout> | null = null;

  private clearQuanpinGhostSettle(): void {
    if (this.quanpinGhostSettleTimer !== null) {
      clearTimeout(this.quanpinGhostSettleTimer);
      this.quanpinGhostSettleTimer = null;
    }
  }

  private scheduleQuanpinGhostSettle(clause: ActiveClause): void {
    this.clearQuanpinGhostSettle();
    if (!clause.ghostKey) return;
    const lower = clause.ghostKey.toLowerCase();
    // Only auto-settle if the buffered ghostTail already forms a complete Quanpin syllable (e.g. `ni`, `gu`, `chang`)
    if (!getQuanpinIndex().canSegmentFull(lower)) return;
    this.quanpinGhostSettleTimer = setTimeout(() => {
      this.quanpinGhostSettleTimer = null;
      if (this.activeClause === clause && clause.ghostKey && this.mounted) {
        this.flushGhostKeyToClause();
      }
    }, 450);
  }

  private handleBackspace(el: HTMLElement, isRepeat = false): boolean {
    this.clearQuanpinGhostSettle();
    const prevZhLandedAt = this.lastZhSyllableLandedAt;
    this.lastZhSyllableLandedAt = 0;
    this.lastKeystrokeAt = Date.now();
    this.keystrokeSeq += 1;

    const host = this.editorAdapter.getHostElement(el);
    if (this.handleNativeNonCollapsedSelectionDelete(host)) {
      return false;
    }

    const clause = this.activeClause;
    if (!clause || clause.element !== host) {
      const prePos = this.editorAdapter.getTextAndCaret(host);
      const preBlock = this.editorAdapter.getActiveBlock(host);
      if (prePos && prePos.caretOffset > 0) {
        this.scheduleCollapsedDeleteReconcile(host, 'Backspace', prePos, preBlock);
      }
      return false;
    }

    if (clause.ghostKey) {
      if (clause.ghostKey.length > 1) {
        clause.ghostKey = clause.ghostKey.slice(0, -1);
        this.caretIndicator.showGhostKey(el, clause.ghostKey);
        this.scheduleQuanpinGhostSettle(clause);
        return true;
      }
      return this.clearPendingGhostKey();
    }

    if (!this.isCaretAtActiveClauseEnd(el) || clause.tokens.length === 0) {
      this.commitActiveClause();
      this.lastKeystrokeAt = Date.now();
      this.keystrokeSeq += 1;
      const prePos = this.editorAdapter.getTextAndCaret(host);
      const preBlock = this.editorAdapter.getActiveBlock(host);
      if (prePos && prePos.caretOffset > 0) {
        this.scheduleCollapsedDeleteReconcile(host, 'Backspace', prePos, preBlock);
      }
      return false;
    }

    this.lastKeystrokeAt = Date.now();
    clause.lastKeystrokeAt = this.lastKeystrokeAt;
    const lastTok = clause.tokens[clause.tokens.length - 1];
    let restoredGhostKey = '';
    let nextShrunkFromEnglish = false;
    if (lastTok.kind === 'space') {
      clause.tokens.pop();
      clause.trailingSpace = false;
    } else if (lastTok.kind === 'word' && lastTok.raw.length > 1) {
      const lastSeg = clause.segments[clause.segments.length - 1];
      const wasEnglishWord = lastSeg?.lang === 'en';
      const isResumedFromEnglishBackspace =
        Boolean(clause.shrunkFromEnglish) && lastSeg?.lang === 'zh';
      const inEnglishContext =
        wasEnglishWord ||
        lastSeg?.lang !== 'zh' ||
        isResumedFromEnglishBackspace;

      if (this.decoder.getPinyinScheme() === 'quanpin' && !inEnglishContext && lastSeg?.lang === 'zh') {
        // Delete trailing apostrophe if any, then remove the exact last syllable (1..6 chars = 1 Chinese character)
        if (lastTok.raw.endsWith("'")) {
          lastTok.raw = lastTok.raw.slice(0, -1);
        }
        const lastSyl = lastSeg.syllables?.[lastSeg.syllables.length - 1];
        let trimLen = lastSyl ? Math.min(lastTok.raw.length, lastSyl.length) : 1;
        // Also eat any leading apostrophe immediately preceding the deleted syllable
        if (trimLen < lastTok.raw.length && lastTok.raw[lastTok.raw.length - trimLen - 1] === "'") {
          trimLen += 1;
        }
        lastTok.raw = lastTok.raw.slice(0, -trimLen);
        if (lastTok.raw.length === 0) {
          clause.tokens.pop();
        }
      } else {
        const isCleanXiaoheTail =
          !inEnglishContext &&
          lastSeg?.lang === 'zh' &&
          lastTok.raw.length >= 2 &&
          this.decoder.getShuangpinAdapter().isValidPair(lastTok.raw.slice(-2).toLowerCase()) &&
          lastSeg.raw.length >= 2 &&
          lastSeg.raw.length % 2 === 0;
        const shouldSplitToInitial =
          isCleanXiaoheTail &&
          !isRepeat &&
          prevZhLandedAt > 0 &&
          Date.now() - prevZhLandedAt < ZH_FINAL_BACKSPACE_WINDOW_MS;

        if (shouldSplitToInitial) {
          restoredGhostKey = lastTok.raw.slice(-2, -1);
          lastTok.raw = lastTok.raw.slice(0, -2);
          if (lastTok.raw.length === 0) {
            clause.tokens.pop();
          }
        } else {
          const trimLen = !inEnglishContext && lastSeg?.lang === 'zh' && lastTok.raw.length >= 2 ? 2 : 1;
          nextShrunkFromEnglish =
            trimLen === 1 && (wasEnglishWord || isResumedFromEnglishBackspace);
          lastTok.raw = lastTok.raw.slice(0, -trimLen);
          if (lastTok.raw.length === 0) {
            clause.tokens.pop();
            nextShrunkFromEnglish = false;
          }
        }
      }
    } else {
      clause.tokens.pop();
    }
    clause.shrunkFromEnglish = nextShrunkFromEnglish;

    // Invalidate any AI override touched by Backspace while preserving earlier intact overrides.
    const newStream = getTokenStreamText(clause.tokens);
    const newStreamLen = newStream.length;
    if (clause.tokens.length === 0) {
      clause.aiOverrides = [];
    } else if (clause.aiOverrides.length > 0) {
      clause.aiOverrides = clause.aiOverrides.filter(
        (ov) => ov.rawEnd <= newStreamLen && isOverrideValidForTokens(ov, clause.tokens, newStream)
      );
      // Clear `hadRightContext` / `rightContextLen` if an override's right-hand context was removed.
      for (const ov of clause.aiOverrides) {
        if (newStream.slice(ov.rawEnd).trim().length === 0) {
          ov.hadRightContext = false;
          ov.rightContextLen = 0;
        }
      }
    }

    // Re-sync trailingSpace: if deleting the word exposed a preceding space token,
    // keep that space visibly rendered so the caret stays AFTER the space instead of jumping
    // before it (which previously made the space appear deleted and then magically reappear).
    const newLastTok = clause.tokens[clause.tokens.length - 1];
    clause.trailingSpace = Boolean(newLastTok?.kind === 'space' && !newLastTok.suppressSpace);

    this.logDebug(
      'backspace',
      `tokens=${clause.tokens.length} trailingSpace=${clause.trailingSpace} lastKind=${newLastTok?.kind ?? 'none'} ghost=${restoredGhostKey}`
    );

    const wrote = this.redecodeAndRenderClause(clause);
    if (wrote && clause.aiOverrides.length > 0) {
      const curRanges = computeSegmentStreamRanges(clause.tokens, clause.segments);
      if (curRanges) {
        for (const ov of clause.aiOverrides) {
          const matched = curRanges.find(
            (r) => r.rawStart === ov.rawStart && r.rawEnd === ov.rawEnd
          );
          if (matched) {
            const curRightLen = countRightNonPunctChars(clause.segments, matched.segIndex);
            if (ov.rightContextLen === undefined || curRightLen < ov.rightContextLen) {
              ov.rightContextLen = curRightLen;
            }
            ov.hadRightContext = curRightLen > 0;
            const seg = clause.segments[matched.segIndex];
            if (seg) {
              seg.aiHadRightContext = curRightLen > 0;
              seg.aiRightContextLen = ov.rightContextLen;
            }
          }
        }
      }
    }
    if (wrote && restoredGhostKey) {
      clause.ghostKey = restoredGhostKey;
      this.caretIndicator.showGhostKey(el, restoredGhostKey);
      const refreshGhost = (): void => {
        if (
          this.mounted &&
          this.activeElement === el &&
          this.activeClause === clause &&
          clause.ghostKey === restoredGhostKey
        ) {
          this.caretIndicator.showGhostKey(el, restoredGhostKey);
        }
      };
      if (typeof queueMicrotask === 'function') {
        queueMicrotask(refreshGhost);
      }
      const raf =
        this.doc.defaultView?.requestAnimationFrame?.bind(this.doc.defaultView) ??
        (typeof requestAnimationFrame === 'function' ? requestAnimationFrame : null);
      if (raf) {
        raf(refreshGhost);
      }
    }

    if (clause.tokens.length === 0 || clause.ghostKey) {
      if (this.rescoreTimer !== null) {
        clearTimeout(this.rescoreTimer);
        this.rescoreTimer = null;
      }
      if (clause.tokens.length === 0) {
        this.pendingPatches.delete(clause);
        if (this.activeRescoreDispatch?.clause === clause) {
          this.activeRescoreDispatch.abortController.abort();
          if (this.activeRescoreDispatch.requestSentViaChrome) {
            this.sendCancelRescore(this.activeRescoreDispatch.clauseId);
          }
          this.activeRescoreDispatch = null;
        }
        if (!clause.ghostKey) {
          this.activeClause = null;
        }
      }
    } else {
      this.scheduleLayer2Rescore(clause);
    }
    this.activeClauseJustTyped = wrote && this.activeClause === clause;
    return true;
  }

  private replaceRangeSuppressed(
    el: HTMLElement,
    start: number,
    end: number,
    replacement: string,
    newCaretOffset?: number,
    targetBlock?: HTMLElement | null,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void
  ): boolean {
    this.cancelNativeDeleteReconcile(el);
    const prevSuppress = this.suppressSelectionSync;
    this.suppressSelectionSync = true;
    if (newCaretOffset !== undefined) {
      this.lastProgrammaticCaret = { element: el, offset: newCaretOffset };
    }
    try {
      return this.editorAdapter.replaceRange(
        el,
        start,
        end,
        replacement,
        newCaretOffset,
        targetBlock,
        onAsyncFlushSettled
      );
    } finally {
      this.suppressSelectionSync = prevSuppress;
    }
  }

  private writeClauseToDom(
    clause: ActiveClause,
    nextSegments: DecodedSegment[],
    nextSpans: RenderedSpan[],
    nextText: string,
    nextCaret: number,
    trailingInsertAfterClause = ''
  ): boolean {
    const currentBlock = this.editorAdapter.getActiveBlock(clause.element);
    let isInClauseBlock =
      !clause.blockElement || (clause.blockElement ?? null) === currentBlock;
    const prevAnchor = clause.anchorOffset;
    if (!isInClauseBlock) {
      if (this.shouldTryRebindBlock(clause, currentBlock)) {
        const curPos = this.editorAdapter.getTextAndCaret(clause.element);
        if (this.tryRebindDetachedBlock(clause, currentBlock, curPos?.text ?? null)) {
          isInClauseBlock = true;
        } else {
          return false;
        }
      } else {
        const blockText = this.editorAdapter.getBlockText(
          clause.element,
          clause.blockElement
        );
        if (blockText !== null && clause.renderedLength > 0) {
          const asyncPending = this.editorAdapter.isAsyncFlushPending(clause.element);
          const syncedPending =
            asyncPending && this.isClauseSyncedWithPendingAsync(clause, blockText);
          if (!syncedPending && !this.ensureClauseSyncedWithDom(clause, blockText)) {
            return false;
          }
        }
      }
    }
    if (isInClauseBlock) {
      const pos = this.editorAdapter.getTextAndCaret(clause.element);
      if (pos && clause.renderedLength > 0) {
        const asyncPending = this.editorAdapter.isAsyncFlushPending(clause.element);
        const syncedPending =
          asyncPending && this.isClauseSyncedWithPendingAsync(clause, pos.text);
        if (!syncedPending && !this.ensureClauseSyncedWithDom(clause, pos.text)) {
          return false;
        }
      }
    }

    const anchorDelta = clause.anchorOffset - prevAnchor;
    if (anchorDelta !== 0) {
      nextCaret = Math.max(0, nextCaret + anchorDelta);
    }

    const start = clause.anchorOffset;
    const prevLen = clause.renderedLength;
    const end = start + prevLen;
    const domReplacement = trailingInsertAfterClause
      ? `${nextText}${trailingInsertAfterClause}`
      : nextText;

    const onAsyncSettled = (settledBlock?: HTMLElement): void => {
      if (!this.mounted || !clause.element.isConnected) return;
      const activeBlock =
        settledBlock && settledBlock.isConnected
          ? settledBlock
          : this.editorAdapter.getActiveBlock(clause.element);
      if (clause.blockElement && (clause.blockElement ?? null) !== activeBlock) {
        const posNow = this.editorAdapter.getTextAndCaret(clause.element);
        const blockTextNow =
          settledBlock && settledBlock.isConnected
            ? this.editorAdapter.getBlockText(clause.element, settledBlock)
            : posNow?.text ?? null;
        this.tryRebindDetachedBlock(clause, activeBlock, blockTextNow);
        const history = this.clauseHistory.get(clause.element);
        if (history) {
          for (const hc of history) {
            if (hc !== clause && hc.blockElement && !hc.blockElement.isConnected) {
              this.tryRebindDetachedBlock(hc, activeBlock, blockTextNow);
            }
          }
        }
      }
      this.updateHighlightsForElement(clause.element);
      if (this.activeElement === clause.element) {
        this.caretIndicator.updatePosition(clause.element);
        this.repositionReselectDrum(clause.element);
      }
    };

    this.suppressSelectionSyncUntil = Math.max(this.suppressSelectionSyncUntil, Date.now() + 80);
    const ok = this.replaceRangeSuppressed(
      clause.element,
      start,
      end,
      domReplacement,
      nextCaret,
      clause.blockElement,
      onAsyncSettled
    );

    const afterPos = this.editorAdapter.getTextAndCaret(clause.element);
    this.logDebug(
      'writeDom',
      `ok=${ok} anchor=${start} len=${prevLen}->${domReplacement.length} targetCaret=${nextCaret} actualCaret=${afterPos?.caretOffset ?? -1}`
    );

    if (ok) {
      if (
        isInClauseBlock &&
        clause.blockElement &&
        (!clause.blockElement.isConnected ||
          (clause.blockElement === clause.element &&
            this.editorAdapter.getBlockText(clause.element, clause.element) === ''))
      ) {
        const refreshedBlock = this.editorAdapter.getActiveBlock(clause.element);
        if (refreshedBlock && refreshedBlock.isConnected) {
          clause.blockElement = refreshedBlock;
        }
      }
      const delta = domReplacement.length - prevLen;
      clause.segments = nextSegments;
      clause.spans = nextSpans;
      clause.renderedLength = nextText.length;
      clause.renderedText = nextText;
      this.shiftSubsequentClauses(clause, delta, prevLen === 0, start + prevLen);

      const postBlockText = isInClauseBlock
        ? afterPos?.text ?? null
        : this.editorAdapter.getBlockText(clause.element, clause.blockElement);
      const normDomReplacement = domReplacement.replace(/\u00A0/g, ' ');
      const domMatchedSync =
        postBlockText !== null &&
        postBlockText
          .replace(/\u00A0/g, ' ')
          .slice(start, start + normDomReplacement.length) === normDomReplacement;
      if (domMatchedSync) {
        this.updateHighlightsForElement(clause.element);
        this.caretIndicator.updatePosition(clause.element);
      } else if (
        !this.editorAdapter.isAsyncFlushPending(clause.element) &&
        typeof queueMicrotask === 'function'
      ) {
        queueMicrotask(onAsyncSettled);
      }
    }
    return ok;
  }

  private flushPendingOverridesForClause(clause: ActiveClause): void {
    const pending = this.pendingPatches.get(clause);
    if (
      pending &&
      pending.clause === clause &&
      pending.revision === clause.revision &&
      pending.reqTokens &&
      pending.reqSegments &&
      pending.reqSegRanges &&
      pending.res
    ) {
      this.pendingPatches.delete(clause);
      this.retainSafeOverridesFromResponse(
        clause,
        pending.reqTokens,
        pending.reqSegments,
        pending.reqSegRanges,
        pending.res,
        pending.revision,
        true
      );
    }
  }

  private shouldPreferAsciiDotSuffix(clause: ActiveClause): boolean {
    const beforeClauseText =
      this.getEffectiveTextAndCaret(clause.element)
        ?.text.slice(0, clause.anchorOffset)
        .replace(/\u00A0/g, ' ') ?? '';
    const firstWordRaw = clause.tokens[0]?.kind === 'word' ? clause.tokens[0].raw : '';
    const firstWordLower = firstWordRaw.toLowerCase();
    return (
      /[A-Za-z0-9]\.$/.test(beforeClauseText) &&
      !/^[A-Z][a-z]/.test(firstWordRaw) &&
      firstWordLower.length >= 2 &&
      ASCII_DOT_SUFFIXES.has(firstWordLower)
    );
  }

  private computeRedecodedClause(
    clause: ActiveClause,
    finalizeTrailing = false,
    precomputed?: { decoded: DecodedSegment[]; spanPriors: AiSpanPrior[] },
    overrideDecodeCtx?: { leftContext: string; trailingContext: string }
  ): {
    decoded: DecodedSegment[];
    spans: RenderedSpan[];
    finalText: string;
  } {
    const hadPending = this.pendingPatches.has(clause);
    this.flushPendingOverridesForClause(clause);
    const canUsePrecomputed = Boolean(precomputed) && !hadPending;

    clause.revision += 1;
    clause.spanBoundariesSettledText = undefined;
    this.abortActiveRescoreIfStale(clause);
    if (this.stabilizeTimer !== null) {
      clearTimeout(this.stabilizeTimer);
      this.stabilizeTimer = null;
    }
    const streamLenNow = getTokenStreamText(clause.tokens).length;
    if (
      clause.lastAiRescoreRawLen !== undefined &&
      streamLenNow > clause.lastAiRescoreRawLen
    ) {
      clause.hadIntermediateAiRescore = true;
    }
    const spanPriors = canUsePrecomputed
      ? precomputed!.spanPriors
      : this.getSpanPriorsForClause(clause);
    const decodeCtx = canUsePrecomputed
      ? null
      : (overrideDecodeCtx ?? this.getClauseBlockDecodeContext(clause));
    const decoded = canUsePrecomputed
      ? precomputed!.decoded
      : this.decoder.decodeClause(clause.tokens, {
          autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
          autoPunctuation: this.settings.autoPunctuation,
          preferEnglish: this.isClauseContinuingAsciiGlue(clause),
          preferEnglishAfterSpace: Boolean(clause.preferEnglishAfterSpace),
          preferAsciiDotSuffix: this.shouldPreferAsciiDotSuffix(clause),
          spanPriors,
          leftContext: decodeCtx?.leftContext ?? '',
          trailingContext: decodeCtx?.trailingContext ?? '',
          ...(finalizeTrailing ? { finalizeTrailing: true } : {}),
        });

    const decodedRanges = computeSegmentStreamRanges(clause.tokens, decoded);

    // Evict stale overrides bypassed by English word growth (e.g., "go" -> "good", "code" -> "codes")
    // or multi-syllable Chinese lexicon phrase growth (e.g., "令"+"wd" -> "另外", "地"+"yi" -> "第一", "候选"+"ci" -> "候选词").
    if (decodedRanges && clause.aiOverrides.length > 0) {
      clause.aiOverrides = clause.aiOverrides.filter((ov) => {
        for (const r of decodedRanges) {
          if (
            r.rawStart <= ov.rawStart &&
            r.rawEnd >= ov.rawEnd &&
            (r.rawStart < ov.rawStart || r.rawEnd > ov.rawEnd)
          ) {
            const seg = decoded[r.segIndex];
            if (
              seg &&
              seg.lang === 'en' &&
              !seg.aiResolved &&
              (this.decoder.isExactEnglishWord(seg.raw) ||
                this.decoder.isMorphologicalEnglishWord(seg.raw) ||
                /[a-z][A-Z]/.test(seg.raw) ||
                seg.text.toLowerCase() !== seg.raw.toLowerCase())
            ) {
              return false;
            }
            const isGrowthEvictableZh = seg && seg.lang === 'zh' && ov.lang === 'zh';
            const isGrowthEvictableEnHomograph =
              seg &&
              seg.lang === 'zh' &&
              ov.lang === 'en' &&
              ov.raw === ov.raw.toLowerCase() &&
              isBilingualHomographRaw(ov.raw, this.settings.pinyinScheme);
            if (
              (isGrowthEvictableZh || isGrowthEvictableEnHomograph) &&
              !ov.hadRightContext &&
              !seg.aiResolved &&
              !seg.userLocked &&
              this.decoder.hasExactChinesePhrase(seg.raw)
            ) {
              return false;
            }
          }
        }
        return true;
      });
    }

    // Preserve any user-locked choices from earlier manual selection
    for (let i = 0; i < decoded.length; i++) {
      const seg = decoded[i];
      const lockKey = `${i}:${seg.raw}`;
      const lockedText = clause.lockedChoices.get(lockKey);
      if (lockedText) {
        seg.text = lockedText;
        if (!seg.alternatives.includes(lockedText)) {
          seg.alternatives.unshift(lockedText);
        }
        seg.selectedIndex = seg.alternatives.indexOf(lockedText);
        seg.userLocked = true;
        seg.uncertain = false;
        const r = decodedRanges?.[i];
        if (r && clause.aiOverrides.length > 0) {
          clause.aiOverrides = removeOverlappingAiOverrides(
            clause.aiOverrides,
            r.rawStart,
            r.rawEnd
          );
        }
      }
    }

    const rendered = renderSegmentsWithSpans(decoded, this.settings.autoSpaceCjkLatin);
    const lastTok = clause.tokens[clause.tokens.length - 1];
    const shouldRenderTrailingSpace = clause.trailingSpace && lastTok?.kind === 'space';

    const finalText = shouldRenderTrailingSpace ? `${rendered.text} ` : rendered.text;
    clause.trailingSpace = shouldRenderTrailingSpace;

    return { decoded, spans: rendered.spans, finalText };
  }

  private redecodeAndRenderClause(
    clause: ActiveClause,
    finalizeTrailing = false,
    precomputed?: { decoded: DecodedSegment[]; spanPriors: AiSpanPrior[] }
  ): boolean {
    const { decoded, spans, finalText } = this.computeRedecodedClause(
      clause,
      finalizeTrailing,
      precomputed
    );
    const nextCaret = clause.anchorOffset + finalText.length;
    const ok = this.writeClauseToDom(clause, decoded, spans, finalText, nextCaret);
    if (!ok) {
      const rebuilt = rebuildTokensFromSegments(clause.segments);
      const lastSeg = clause.segments[clause.segments.length - 1];
      const hadRenderedTrailingSpace =
        clause.renderedText.endsWith(' ') && !(lastSeg?.text.endsWith(' ') ?? false);
      if (hadRenderedTrailingSpace) {
        rebuilt.push({ kind: 'space', raw: ' ' });
      }
      clause.tokens = rebuilt;
      clause.trailingSpace = hadRenderedTrailingSpace;
      if (clause === this.activeClause) {
        const pos = this.editorAdapter.getTextAndCaret(clause.element);
        if (
          clause.renderedLength === 0 ||
          (pos && !this.ensureClauseSyncedWithDom(clause, pos.text, false))
        ) {
          this.activeClause = null;
          this.activeClauseJustTyped = false;
        }
      }
    }
    return ok;
  }

  /**
   * Paint CSS.highlights dotted underlines across ALL uncertain, unlocked segments
   * in ALL valid tracked clauses of the editor (persistent spell-check experience).
   */
  private updateHighlightsForElement(el: HTMLElement): void {
    const host = this.editorAdapter.getHostElement(el);
    const activeBlock = this.editorAdapter.getActiveBlock(host);
    this.lastHighlightBlock = activeBlock;
    const pos = this.editorAdapter.getTextAndCaret(host);
    const fullText = pos?.text ?? '';
    const clauses = this.getTrackedClauses(host);
    const ranges: Array<{ start: number; end: number }> = [];

    for (const clause of clauses) {
      const hasUncertain = clause.segments.some(
        (seg) =>
          seg.lang !== 'punct' &&
          seg.uncertain &&
          !seg.userLocked &&
          seg.alternatives.length > 1 &&
          !isCasingOnlyEnSegment(seg, this.settings.pinyinScheme)
      );
      if (!hasUncertain) {
        continue;
      }
      if (
        (clause.blockElement ?? null) !== activeBlock &&
        !this.tryRebindDetachedBlock(clause, activeBlock, fullText || null)
      ) {
        continue;
      }
      if (fullText && !this.ensureClauseSyncedWithDom(clause, fullText, false)) {
        continue;
      }
      for (const sp of clause.spans) {
        const seg = clause.segments[sp.index];
        if (
          seg &&
          seg.lang !== 'punct' &&
          seg.uncertain &&
          !seg.userLocked &&
          seg.alternatives.length > 1 &&
          !isCasingOnlyEnSegment(seg, this.settings.pinyinScheme)
        ) {
          ranges.push({
            start: clause.anchorOffset + sp.start,
            end: clause.anchorOffset + sp.end,
          });
        }
      }
    }

    this.editorAdapter.updateUncertainHighlights(host, ranges, activeBlock);
  }

  private isClauseTracked(clause: ActiveClause): boolean {
    if (this.activeClause === clause) return true;
    return Boolean(this.clauseHistory.get(clause.element)?.includes(clause));
  }

  private clauseHasLayer2Targets(clause: ActiveClause, trailingContext = ''): boolean {
    const openjevLikelyActive =
      this.settings.aiBackend === 'openjev' ||
      this.lastBackendUsed === 'openjev' ||
      (this.settings.aiBackend === 'auto' && Boolean(this.settings.openjevUrl));
    const segs = clause.segments;
    const blockCtx = this.getClauseBlockDecodeContext(clause);
    const effTrailing = trailingContext || blockCtx.trailingContext;
    if (openjevLikelyActive) {
      const reqLike: RescoreRequest = {
        requestId: 'check',
        pageSummary: '',
        domainKind: this.hotwords.domainKind,
        leftContext: blockCtx.leftContext,
        ...(effTrailing ? { trailingContext: effTrailing } : {}),
        segments: segs.map((s) => ({
          id: s.id,
          raw: s.raw,
          text: s.text,
          alternatives: s.alternatives,
          uncertain: s.uncertain,
          userLocked: s.userLocked,
          lang: s.lang,
          spaceBefore: s.spaceBefore,
          aiResolved: s.aiResolved,
          aiConfidence: s.aiConfidence,
          aiHadRightContext: s.aiHadRightContext,
          aiRightContextLen: s.aiRightContextLen,
          aiPass2Verified: s.aiPass2Verified,
          ...(s.isOneDrop ? { isOneDrop: true } : {}),
          ...(s.canonicalRaw ? { canonicalRaw: s.canonicalRaw } : {}),
        })),
        settings: {
          aiBackend: this.settings.aiBackend,
          ollamaUrl: this.settings.ollamaUrl,
          ollamaModel: this.settings.ollamaModel,
          pinyinScheme: this.settings.pinyinScheme,
        },
      };
      const slots = getOpenJevTargetSlots(reqLike, true, {
        maxSlots: Number.POSITIVE_INFINITY,
      });
      const hasUnverifiedNeighbor = segs.some(
        (other) =>
          !other.aiPass2Verified &&
          other.lang !== 'punct' &&
          other.lang !== 'raw'
      );
      const trailingNonPunctLen = countSameSentenceTrailingChars(effTrailing);
      const needsSlotEval = slots.some(({ seg, index }) => {
        if (!seg.aiPass2Verified) return true;
        const curRightLen = countRightContextChars(segs, index, trailingNonPunctLen);
        const prevRightLen = seg.aiRightContextLen;
        if (
          !isSettledAiSegment(
            seg,
            index,
            segs.length,
            segs,
            this.settings.pinyinScheme,
            trailingNonPunctLen
          )
        ) {
          if (prevRightLen !== undefined) {
            if (curRightLen > prevRightLen || (prevRightLen >= 2 && curRightLen < 2)) {
              return true;
            }
          } else if (!seg.aiHadRightContext && curRightLen > 0) {
            return true;
          }
        }
        if (
          (seg.uncertain || (seg.aiConfidence ?? 0) < AI_SETTLED_CONFIDENCE_THRESHOLD) &&
          hasUnverifiedNeighbor
        ) {
          return true;
        }
        return false;
      });
      if (needsSlotEval) return true;
      return this.decoder.buildChineseSpanCandidates(segs).length > 0;
    }
    const hasTrailingRight = hasMeaningfulTrailingContext(effTrailing);
    return segs.some(
      (s) =>
        !s.userLocked &&
        s.alternatives.length > 1 &&
        (s.uncertain ||
          (s.lang === 'punct' &&
            s.aiResolved === true &&
            s.aiHadRightContext === false &&
            hasTrailingRight)) &&
        !isCasingOnlyEnSegment(s, this.settings.pinyinScheme)
    );
  }

  private commitActiveClause(
    preservePendingSpace = false,
    finalizeOneDropBeforeCommit = false
  ): void {
    this.lastZhSyllableLandedAt = 0;
    this.activeClauseJustTyped = false;
    if (!this.activeClause) return;
    const clause = this.activeClause;
    const atEnd = !finalizeOneDropBeforeCommit || this.isCaretAtActiveClauseEnd(clause.element);
    let hadGhost = false;
    if (clause.ghostKey) {
      if (finalizeOneDropBeforeCommit) {
        if (atEnd) {
          hadGhost = this.foldGhostKeyIntoTokens(clause);
        } else {
          clause.ghostKey = '';
          this.caretIndicator.hideGhostKey();
        }
      } else {
        this.flushGhostKeyToClause();
        if (!this.activeClause) return;
      }
    }

    let shouldFinalize = false;
    let precomputedTrial: { decoded: DecodedSegment[]; spanPriors: AiSpanPrior[] } | undefined;
    if (finalizeOneDropBeforeCommit && atEnd && this.canFinalizeOneDropTrailing(clause)) {
      this.flushPendingOverridesForClause(clause);
      const spanPriors = this.getSpanPriorsForClause(clause);
      const commitDecodeCtx = this.getClauseBlockDecodeContext(clause);
      const trialSegs = this.decoder.decodeClause(clause.tokens, {
        autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
        autoPunctuation: this.settings.autoPunctuation,
        preferEnglish: false,
        preferEnglishAfterSpace: false,
        preferAsciiDotSuffix: this.shouldPreferAsciiDotSuffix(clause),
        spanPriors,
        leftContext: commitDecodeCtx.leftContext,
        trailingContext: commitDecodeCtx.trailingContext,
        finalizeTrailing: true,
      });
      const trialLast = trialSegs[trialSegs.length - 1];
      const finalizedToOneDropZh =
        trialLast?.lang === 'zh' && trialSegs.some((s) => s.isOneDrop);
      const finalizedToCleanEn =
        trialLast?.lang === 'en' &&
        clause.segments.some((s) => s.lang === 'zh') &&
        !trialSegs.some((s) => s.lang === 'zh');
      shouldFinalize = Boolean(finalizedToOneDropZh || finalizedToCleanEn);
      if (shouldFinalize) {
        precomputedTrial = { decoded: trialSegs, spanPriors };
      }
    }
    if (shouldFinalize || hadGhost) {
      this.redecodeAndRenderClause(clause, shouldFinalize, precomputedTrial);
      if (!this.activeClause) return;
    }
    const hadUnrenderedSpace =
      preservePendingSpace &&
      !this.activeClause.trailingSpace &&
      this.activeClause.tokens[this.activeClause.tokens.length - 1]?.kind === 'space' &&
      this.isCaretAtActiveClauseEnd(this.activeClause.element);

    const committed = this.activeClause;
    const wasAsyncPending = this.editorAdapter.isAsyncFlushPending(committed.element);
    const host = committed.element;
    if (isGoogleDocsInputElement(host)) {
      googleDocsAdapter.commitComposition(host);
    }
    const prevBlockIndex =
      committed.blockElement &&
      committed.blockElement !== host &&
      committed.blockElement.parentElement === host
        ? Array.prototype.indexOf.call(host.children, committed.blockElement)
        : -1;
    this.recordClauseInHistory(committed);
    this.maybeRetryPrecedingUncertainClauses(committed, false);
    this.activeClause = null;
    this.applyPendingPatchesIfAny(true);

    if (wasAsyncPending && typeof queueMicrotask === 'function') {
      queueMicrotask(() => {
        if (!this.mounted || !host.isConnected) return;
        if (!this.clauseHistory.get(host)?.includes(committed)) return;
        const activeBlock = this.editorAdapter.getActiveBlock(host);
        if ((committed.blockElement ?? null) !== activeBlock) {
          const posNow = this.editorAdapter.getTextAndCaret(host);
          let rebound = this.tryRebindDetachedBlock(
            committed,
            activeBlock,
            posNow?.text ?? null
          );
          if (
            !rebound &&
            ((committed.blockElement === host &&
              this.editorAdapter.getBlockText(host, host) === '') ||
              (committed.blockElement && !committed.blockElement.isConnected))
          ) {
            const indexedChild =
              prevBlockIndex >= 0 && prevBlockIndex < host.children.length
                ? host.children[prevBlockIndex]
                : null;
            if (indexedChild && isBlockElement(indexedChild)) {
              const indexedText = this.editorAdapter.getBlockText(host, indexedChild);
              rebound = this.tryRebindDetachedBlock(committed, indexedChild, indexedText);
            }
            if (!rebound) {
              for (const child of Array.from(host.children)) {
                if (child === indexedChild || !isBlockElement(child)) continue;
                const childText = this.editorAdapter.getBlockText(host, child);
                if (this.tryRebindDetachedBlock(committed, child, childText)) {
                  break;
                }
              }
            }
          }
        }
        this.updateHighlightsForElement(host);
      });
    }

    if (hadUnrenderedSpace) {
      const spaceOffset = committed.anchorOffset + committed.renderedLength;
      const ok = this.replaceRangeSuppressed(
        committed.element,
        spaceOffset,
        spaceOffset,
        ' ',
        spaceOffset + 1,
        committed.blockElement
      );
      if (ok) {
        this.shiftSubsequentClauses(committed, 1);
      }
    }

    if (this.rescoreTimer !== null) {
      clearTimeout(this.rescoreTimer);
      this.rescoreTimer = null;
    }
    if (this.stabilizeTimer !== null) {
      clearTimeout(this.stabilizeTimer);
      this.stabilizeTimer = null;
    }
    // Run an independent final async Layer 2 rescore for the committed clause so subsequent
    // typing in a new clause (e.g. after `_` or `.`) does not cancel disambiguation.
    let rescoreCommitted = committed;
    let forceCommittedMidStabilize = false;
    const commitPos = this.editorAdapter.getTextAndCaret(host);
    const commitActiveBlock = this.editorAdapter.getActiveBlock(host);
    const commitBlockText =
      (committed.blockElement ?? null) === commitActiveBlock
        ? commitPos?.text ?? null
        : this.editorAdapter.getBlockText(host, committed.blockElement);
    if (commitBlockText && this.shouldReconcileMidSentenceClause(committed, commitBlockText)) {
      rescoreCommitted = this.reconcileCommittedMidSentenceClause(committed);
      forceCommittedMidStabilize = rescoreCommitted !== committed;
    }
    let triggeredDirectCleanBase = false;
    if (forceCommittedMidStabilize || this.clauseHasLayer2Targets(rescoreCommitted)) {
      triggeredDirectCleanBase = this.scheduleCommitLayer2Rescore(
        rescoreCommitted,
        forceCommittedMidStabilize,
        false
      );
    } else {
      this.commitActionSeq = this.keystrokeSeq;
    }
    if (
      !triggeredDirectCleanBase &&
      committed.hadIntermediateAiRescore &&
      committed.stabilizedAtRevision !== committed.revision &&
      this.isOpenJevLikelyActive() &&
      committed.segments.length >= 2
    ) {
      const targetRev = committed.revision;
      const delay =
        this.stabilizeDelayMsOpt ?? Math.max(420, this.settings.rescoreDelayMs * 2 + 120);
      const timer = setTimeout(() => {
        this.followUpTimers.delete(timer);
        if (!this.mounted || !this.isClauseTracked(committed)) return;
        if (committed.revision !== targetRev || committed.stabilizedAtRevision === targetRev) {
          return;
        }
        this.enqueueLayer2Rescore(committed, targetRev, false, false, true);
      }, delay);
      this.followUpTimers.add(timer);
    }
  }

  private scheduleCommitLayer2Rescore(
    clause: ActiveClause,
    forceMidStabilize = false,
    allowFollowUp = false
  ): boolean {
    this.commitActionSeq = this.keystrokeSeq;
    if (!forceMidStabilize && !this.clauseHasLayer2Targets(clause)) {
      return false;
    }

    const openjevConfirmed =
      this.settings.aiBackend === 'openjev' || this.lastBackendUsed === 'openjev';
    const hasOpenJevHistory =
      clause.hadIntermediateAiRescore || clause.aiOverrides.some((ov) => ov.pass2Verified);
    const useDirectCleanBase =
      !this.customTransport &&
      !forceMidStabilize &&
      openjevConfirmed &&
      hasOpenJevHistory &&
      clause.stabilizedAtRevision !== clause.revision &&
      clause.segments.length >= 2;

    const targetRev = clause.revision;
    clause.commitRescorePending = true;
    const timer = setTimeout(() => {
      this.followUpTimers.delete(timer);
      clause.commitRescorePending = false;
      if (!this.mounted || !this.isClauseTracked(clause) || clause.revision !== targetRev) {
        return;
      }
      this.enqueueLayer2Rescore(
        clause,
        targetRev,
        false,
        useDirectCleanBase ? false : allowFollowUp,
        useDirectCleanBase,
        forceMidStabilize
      );
    }, Math.min(20, this.settings.rescoreDelayMs));
    this.followUpTimers.add(timer);
    return useDirectCleanBase;
  }

  private sendCancelRescore(clauseId: string): void {
    if (!clauseId || this.customTransport) return;
    if (typeof chrome !== 'undefined' && chrome.runtime?.sendMessage) {
      const msg: RuntimeMessage = { type: 'CANCEL_RESCORE', payload: { clauseId } };
      try {
        void chrome.runtime.sendMessage(msg).catch(() => {});
      } catch {
        // Ignore closed extension channel
      }
    }
  }

  private abortActiveRescoreIfStale(clause: ActiveClause): void {
    const active = this.activeRescoreDispatch;
    if (
      !active ||
      active.clause !== clause ||
      clause.revision === active.revision ||
      active.abortController.signal.aborted
    ) {
      return;
    }
    if (!active.requestSentViaChrome) {
      return;
    }
    active.abortController.abort();
    this.activeRescoreDispatch = null;
    this.sendCancelRescore(active.clauseId);
  }

  private isOpenJevLikelyActive(): boolean {
    return (
      this.settings.aiBackend === 'openjev' ||
      this.lastBackendUsed === 'openjev' ||
      (this.settings.aiBackend === 'auto' && Boolean(this.settings.openjevUrl))
    );
  }

  private clearRescoreJobQueue(): void {
    this.rescoreQueueEpoch += 1;
    this.rescoreJobQueue.length = 0;
    this.rescoreQueueCurrentClause = null;
    this.deferredCrossClauseRetries.clear();
    if (this.activeRescoreDispatch) {
      const active = this.activeRescoreDispatch;
      active.abortController.abort();
      if (active.requestSentViaChrome) {
        this.sendCancelRescore(active.clauseId);
      }
      this.activeRescoreDispatch = null;
    }
  }

  private enqueueLayer2Rescore(
    clause: ActiveClause,
    targetRevision: number,
    skipSpanResegment = false,
    allowFollowUp = true,
    stabilizeCleanBase = false,
    forceStabilizeMode = false,
    propagationDepth = 0,
    maxIterations?: number
  ): void {
    if (!this.mounted) return;
    if (!this.serializeOpenJevQueueOpt || !this.isOpenJevLikelyActive()) {
      void this.executeLayer2Rescore(
        clause,
        targetRevision,
        skipSpanResegment,
        allowFollowUp,
        stabilizeCleanBase,
        forceStabilizeMode,
        propagationDepth,
        maxIterations
      );
      return;
    }

    const nextJob = {
      clause,
      targetRevision,
      skipSpanResegment,
      allowFollowUp,
      stabilizeCleanBase,
      forceStabilizeMode,
      propagationDepth,
      ...(maxIterations !== undefined ? { maxIterations } : {}),
    };
    if (
      this.activeRescoreDispatch &&
      this.activeRescoreDispatch.clause === clause &&
      this.activeRescoreDispatch.revision !== targetRevision &&
      !this.activeRescoreDispatch.abortController.signal.aborted
    ) {
      const superseded = this.activeRescoreDispatch;
      superseded.abortController.abort();
      this.activeRescoreDispatch = null;
      if (superseded.requestSentViaChrome) {
        this.sendCancelRescore(superseded.clauseId);
      }
    }
    const existingIdx = this.rescoreJobQueue.findIndex((item) => item.clause === clause);
    if (existingIdx >= 0) {
      const prevMaxIter = this.rescoreJobQueue[existingIdx].maxIterations;
      if (prevMaxIter !== undefined && (nextJob.maxIterations ?? 1) < prevMaxIter) {
        nextJob.maxIterations = prevMaxIter;
      }
      this.rescoreJobQueue[existingIdx] = nextJob;
    } else {
      if (this.rescoreJobQueue.length >= this.maxControllerRescoreQueueSize) {
        this.rescoreJobQueue.shift();
      }
      this.rescoreJobQueue.push(nextJob);
    }
    if (!this.rescoreQueueInFlight) {
      void this.drainRescoreJobQueue();
    }
  }

  private async drainRescoreJobQueue(): Promise<void> {
    if (this.rescoreQueueInFlight) return;
    const epoch = this.rescoreQueueEpoch;
    this.rescoreQueueInFlight = true;
    try {
      while (
        this.mounted &&
        epoch === this.rescoreQueueEpoch &&
        this.rescoreJobQueue.length > 0
      ) {
        const job = this.rescoreJobQueue.shift()!;
        if (!this.isClauseTracked(job.clause) || job.clause.revision !== job.targetRevision) {
          continue;
        }
        try {
          this.rescoreQueueCurrentClause = job.clause;
          await this.executeLayer2Rescore(
            job.clause,
            job.targetRevision,
            job.skipSpanResegment,
            job.allowFollowUp,
            Boolean(job.stabilizeCleanBase),
            Boolean(job.forceStabilizeMode),
            job.propagationDepth ?? 0,
            job.maxIterations
          );
        } catch {
          // Keep serialized queue flowing on unexpected transport error
        } finally {
          if (this.rescoreQueueCurrentClause === job.clause) {
            this.rescoreQueueCurrentClause = null;
          }
          this.triggerDeferredCrossClauseRetry(job.clause);
        }
      }
    } finally {
      this.rescoreQueueInFlight = false;
      if (this.mounted && this.rescoreJobQueue.length > 0) {
        void this.drainRescoreJobQueue();
      }
    }
  }

  private triggerDeferredCrossClauseRetry(clause: ActiveClause): void {
    const deferred = this.deferredCrossClauseRetries.get(clause);
    if (!deferred) return;
    if (this.pendingPatches.has(clause) || this.rescoreQueueCurrentClause === clause) {
      return;
    }
    this.deferredCrossClauseRetries.delete(clause);
    this.pendingPass2PolishRev.delete(clause);
    if (
      !this.mounted ||
      !this.isClauseTracked(clause) ||
      clause.revision !== deferred.baseRev ||
      this.rescoreJobQueue.some((j) => j.clause === clause)
    ) {
      return;
    }
    const liveTrailing = this.getClauseBlockDecodeContext(clause).trailingContext;
    const effTailRaw = liveTrailing.trim().length > 0 ? liveTrailing : deferred.tailRaw;
    if (!this.clauseHasLayer2Targets(clause, effTailRaw)) {
      return;
    }
    const retryCount = clause.crossClauseRetryCount ?? 0;
    if (retryCount >= MAX_CROSS_CLAUSE_RIGHT_RETRIES) return;
    clause.lastCrossClauseRetryTailChars = countSameSentenceTrailingChars(effTailRaw);
    clause.lastCrossClauseRetryTailPrefix = normalizeTailPrefix(effTailRaw);
    clause.pendingCrossClauseRetryTailChars = undefined;
    clause.crossClauseRetryCount = retryCount + 1;
    const hasSpanCands = this.decoder.buildChineseSpanCandidates(clause.segments).length > 0;
    const nextRev = ++clause.revision;
    this.enqueueLayer2Rescore(
      clause,
      nextRev,
      !hasSpanCands,
      false,
      false,
      false,
      0,
      deferred.maxIterations ?? 3
    );
  }

  private scheduleLayer2Rescore(clause: ActiveClause, overrideDelayMs?: number): void {
    if (this.rescoreTimer !== null) {
      clearTimeout(this.rescoreTimer);
      this.rescoreTimer = null;
    }
    if (this.stabilizeTimer !== null) {
      clearTimeout(this.stabilizeTimer);
      this.stabilizeTimer = null;
    }

    if (!this.clauseHasLayer2Targets(clause)) return;

    const delay = overrideDelayMs ?? this.settings.rescoreDelayMs;
    const targetRevision = clause.revision;

    this.rescoreTimer = setTimeout(() => {
      this.rescoreTimer = null;
      this.enqueueLayer2Rescore(clause, targetRevision);
    }, delay);
  }

  /**
   * Schedule a history-free Clean-Base Stabilize sweep for a clause that experienced
   * intermediate mid-sentence AI rescores (slow typing), so its converged final text
   * matches fast typing bit-for-bit without mid-typing DOM flicker.
   */
  private scheduleStabilizeRescore(clause: ActiveClause): void {
    if (!this.mounted || !this.isOpenJevLikelyActive()) return;
    if (!clause.hadIntermediateAiRescore) return;
    if (clause.stabilizedAtRevision === clause.revision) return;
    if (clause.ghostKey || clause.segments.length < 2) return;
    if (this.previewSession?.clause === clause) return;

    if (this.stabilizeTimer !== null) {
      clearTimeout(this.stabilizeTimer);
      this.stabilizeTimer = null;
    }

    const delay =
      this.stabilizeDelayMsOpt ?? Math.max(420, this.settings.rescoreDelayMs * 2 + 120);
    const targetRevision = clause.revision;

    this.stabilizeTimer = setTimeout(() => {
      this.stabilizeTimer = null;
      if (!this.mounted || !this.isClauseTracked(clause)) return;
      if (clause.revision !== targetRevision) return;
      if (clause.stabilizedAtRevision === targetRevision) return;
      if (clause.ghostKey || this.previewSession?.clause === clause) return;
      this.enqueueLayer2Rescore(clause, targetRevision, false, false, true);
    }, delay);
  }

  /**
   * Decode `clause.tokens` strictly in memory using ONLY `userLocked` / `pinnedChars`
   * manual constraints (zero intermediate AI overrides), producing the exact same
   * history-free Layer 1 base that fast typing sees.
   */
  private computeCleanBaseForStabilize(clause: ActiveClause): {
    segments: DecodedSegment[];
    spans: RenderedSpan[];
    spanCandidates: RescoreRequest['spanCandidates'];
  } {
    const curRanges = computeSegmentStreamRanges(clause.tokens, clause.segments);
    const userLockedPriors: AiSpanPrior[] = [];
    const pinnedMetaByRange = new Map<
      string,
      { userLocked: boolean; pinnedChars?: Record<number, string> }
    >();

    if (curRanges) {
      for (const r of curRanges) {
        const seg = clause.segments[r.segIndex];
        if (!seg) continue;
        const hasPinned = Boolean(seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0);
        if (!seg.userLocked && !hasPinned) continue;
        const lang: 'zh' | 'en' | 'punct' =
          seg.lang === 'punct' ? 'punct' : seg.lang === 'en' ? 'en' : 'zh';
        userLockedPriors.push({
          start: r.rawStart,
          end: r.rawEnd,
          raw: seg.raw,
          text: seg.text,
          lang,
          confidence: 1,
          userLocked: true,
          ...(seg.canonicalRaw ? { canonicalRaw: seg.canonicalRaw } : {}),
          ...(seg.isOneDrop ? { isOneDrop: true } : {}),
        });
        pinnedMetaByRange.set(`${r.rawStart}:${r.rawEnd}:${seg.raw.toLowerCase()}`, {
          userLocked: Boolean(seg.userLocked),
          ...(hasPinned ? { pinnedChars: { ...seg.pinnedChars! } } : {}),
        });
      }
    }

    const cleanDecodeCtx = this.getClauseBlockDecodeContext(clause);
    const decoded = this.decoder.decodeClause(clause.tokens, {
      autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
      autoPunctuation: this.settings.autoPunctuation,
      preferEnglish: this.isClauseContinuingAsciiGlue(clause),
      preferEnglishAfterSpace: Boolean(clause.preferEnglishAfterSpace),
      preferAsciiDotSuffix: this.shouldPreferAsciiDotSuffix(clause),
      spanPriors: userLockedPriors,
      leftContext: cleanDecodeCtx.leftContext,
      trailingContext: cleanDecodeCtx.trailingContext,
      finalizeTrailing: !clause.ghostKey,
    });

    const cleanRanges = computeSegmentStreamRanges(clause.tokens, decoded);
    if (cleanRanges) {
      for (const r of cleanRanges) {
        const seg = decoded[r.segIndex];
        const meta = pinnedMetaByRange.get(`${r.rawStart}:${r.rawEnd}:${r.raw.toLowerCase()}`);
        if (meta) {
          if (meta.userLocked) {
            seg.userLocked = true;
            seg.uncertain = false;
          }
          if (meta.pinnedChars) {
            seg.pinnedChars = { ...meta.pinnedChars };
          }
        }
      }
    }
    for (let i = 0; i < decoded.length; i++) {
      const seg = decoded[i];
      const lockedText = clause.lockedChoices.get(`${i}:${seg.raw}`);
      if (lockedText) {
        seg.text = lockedText;
        if (seg.lang !== 'punct') {
          seg.lang = /^[\x00-\x7F]+$/.test(lockedText) ? 'en' : 'zh';
        }
        seg.userLocked = true;
        seg.uncertain = false;
        if (!seg.alternatives.includes(lockedText)) {
          seg.alternatives.unshift(lockedText);
        }
        seg.selectedIndex = seg.alternatives.indexOf(lockedText);
      }
    }

    const rendered = renderSegmentsWithSpans(decoded, this.settings.autoSpaceCjkLatin);
    const spanCandidates = this.decoder.buildChineseSpanCandidates(decoded);
    return {
      segments: decoded,
      spans: rendered.spans,
      spanCandidates,
    };
  }

  /**
   * Apply a history-free Stabilize OpenJev response onto `cleanBase.segments` purely in memory,
   * and atomically update the DOM ONLY if the converged text actually differs from screen.
   */
  private applyStabilizedCleanBaseResponse(
    clause: ActiveClause,
    cleanBase: { segments: DecodedSegment[]; spans: RenderedSpan[] },
    res: RescoreResponse,
    targetRevision: number,
    minConfidence: number,
    evalLeftContext = '',
    evalTrailingContext = '',
    propagationDepth = 0
  ): void {
    if (!this.mounted || !this.isClauseTracked(clause)) return;
    if (clause.revision !== targetRevision) return;
    if (this.previewSession?.clause === clause) return;

    const nextSegments: DecodedSegment[] = cleanBase.segments.map((s) => ({
      ...s,
      alternatives: [...s.alternatives],
      ...(s.dictPhrases ? { dictPhrases: [...s.dictPhrases] } : {}),
      ...(s.pinnedChars ? { pinnedChars: { ...s.pinnedChars } } : {}),
      ...(s.syllables ? { syllables: [...s.syllables] } : {}),
    }));

    // Carry forward existing multi-option AI posterior distributions per span BEFORE applying
    // Stage-1 skip confirmations or partial batches so healthy skips ({ cur: 0.92 }) or omitted
    // slots never erase richer previously recorded candidate rankings.
    const priorProbsBySpan = new Map<string, Record<string, number>>();
    for (const ov of clause.aiOverrides) {
      if (ov.aiCandidateProbs && Object.keys(ov.aiCandidateProbs).length > 0) {
        priorProbsBySpan.set(`${ov.rawStart}:${ov.rawEnd}:${ov.raw.toLowerCase()}`, {
          ...ov.aiCandidateProbs,
        });
      }
    }
    const prevClauseRanges = computeSegmentStreamRanges(clause.tokens, clause.segments);
    if (prevClauseRanges) {
      for (const r of prevClauseRanges) {
        const prevSeg = clause.segments[r.segIndex];
        if (prevSeg?.aiCandidateProbs && Object.keys(prevSeg.aiCandidateProbs).length > 0) {
          const key = `${r.rawStart}:${r.rawEnd}:${r.raw.toLowerCase()}`;
          if (!priorProbsBySpan.has(key)) {
            priorProbsBySpan.set(key, { ...prevSeg.aiCandidateProbs });
          }
        }
      }
    }
    const cleanBaseRanges = computeSegmentStreamRanges(clause.tokens, nextSegments);
    if (cleanBaseRanges && priorProbsBySpan.size > 0) {
      for (const r of cleanBaseRanges) {
        const seg = nextSegments[r.segIndex];
        if (!seg || seg.userLocked || (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0)) {
          continue;
        }
        const savedProbs = priorProbsBySpan.get(`${r.rawStart}:${r.rawEnd}:${r.raw.toLowerCase()}`);
        if (savedProbs) {
          applyAiProbsToSegment(seg, savedProbs, this.settings.pinyinScheme);
        }
      }
    }

    const clearConf = Math.max(minConfidence, AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD);

    // 1. Apply Pass-1 span re-segmentation patches onto cleanBase in memory
    if (res.spanPatches && res.spanPatches.length > 0) {
      const sortedSpans = [...res.spanPatches].sort((a, b) => b.startSegIndex - a.startSegIndex);
      let lastTouchedStart = Infinity;
      for (const sp of sortedSpans) {
        if (
          sp.startSegIndex < 0 ||
          sp.endSegIndex >= nextSegments.length ||
          sp.startSegIndex > sp.endSegIndex ||
          sp.endSegIndex >= lastTouchedStart
        ) {
          continue;
        }
        let hasLockedOrPinned = false;
        let origRaw = '';
        let origText = '';
        for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
          const seg = nextSegments[k];
          if (seg.userLocked || (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0)) {
            hasLockedOrPinned = true;
            break;
          }
          origRaw += seg.raw;
          origText += seg.text;
        }
        if (hasLockedOrPinned || !sp.newText || sp.newText === origText) continue;

        const firstSpaceBefore = nextSegments[sp.startSegIndex].spaceBefore;
        const validBreakdown =
          Array.isArray(sp.newSegments) &&
          sp.newSegments.length > 0 &&
          sp.newSegments.map((s) => s.text).join('') === sp.newText &&
          sp.newSegments.map((s) => s.raw).join('').toLowerCase() === origRaw.toLowerCase();
        const rawItems: SpanSegmentBreakdownItem[] = validBreakdown
          ? sp.newSegments!
          : [{ raw: origRaw, text: sp.newText }];
        const items = normalizeSpanPatchItems(
          rawItems,
          this.decoder.getShuangpinAdapter().usesSemicolon
        );
        const outerLeftSeg = sp.startSegIndex > 0 ? nextSegments[sp.startSegIndex - 1] : undefined;
        const outerRightSeg =
          sp.endSegIndex + 1 < nextSegments.length ? nextSegments[sp.endSegIndex + 1] : undefined;
        const replacementSegs: DecodedSegment[] = items.map((item, idx) => {
          const leftNeighbor =
            idx > 0 ? items[idx - 1] : outerLeftSeg?.lang === 'zh' ? outerLeftSeg : undefined;
          const rightNeighbor =
            idx + 1 < items.length
              ? items[idx + 1]
              : outerRightSeg?.lang === 'zh'
                ? outerRightSeg
                : undefined;
          const seg = this.decoder.buildDecodedSegmentFromRawText(
            `seg-st-${sp.startSegIndex}-${idx}`,
            item.raw,
            item.text,
            idx === 0 ? firstSpaceBefore : false,
            {
              preferredAlts: item.alternatives,
              leftRaw: leftNeighbor?.canonicalRaw ?? leftNeighbor?.raw,
              leftText: leftNeighbor?.text,
              rightRaw: rightNeighbor?.canonicalRaw ?? rightNeighbor?.raw,
              rightText: rightNeighbor?.text,
              canonicalRaw: item.canonicalRaw,
              isOneDrop: item.isOneDrop,
            }
          );
          seg.patched = true;
          seg.aiResolved = true;
          seg.aiPass2Verified = Boolean(res.pass2Chained);
          seg.aiConfidence = sp.confidence;
          seg.uncertain =
            seg.alternatives.length > 1 &&
            (sp.confidence === undefined || sp.confidence < clearConf);
          return seg;
        });
        nextSegments.splice(
          sp.startSegIndex,
          sp.endSegIndex - sp.startSegIndex + 1,
          ...replacementSegs
        );
        lastTouchedStart = sp.startSegIndex;
      }
      for (let i = 0; i < nextSegments.length; i++) {
        nextSegments[i].id = `seg-${i}`;
      }
    }

    // 2. Apply Pass-2 per-slot & joint-pair patches (0% hallucination + userLocked safe)
    const segById = new Map<string, { seg: DecodedSegment; index: number }>();
    for (let i = 0; i < nextSegments.length; i++) {
      segById.set(nextSegments[i].id, { seg: nextSegments[i], index: i });
    }
    for (const patch of res.patches) {
      const hit = segById.get(patch.segmentId);
      if (!hit) continue;
      const { seg } = hit;
      if (seg.userLocked || (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0)) continue;
      if (!seg.alternatives.includes(patch.newText)) continue;
      seg.text = patch.newText;
      if (seg.lang !== 'punct') {
        seg.lang = /^[\x00-\x7F]+$/.test(patch.newText) ? 'en' : 'zh';
      }
      if (seg.lang !== 'zh') {
        seg.isOneDrop = undefined;
        seg.canonicalRaw = undefined;
        seg.oneDropWindow = undefined;
        seg.isDictPhrase = undefined;
        seg.dictPhrases = undefined;
      }
      seg.selectedIndex = seg.alternatives.indexOf(patch.newText);
      seg.patched = true;
      seg.aiResolved = true;
      seg.aiPass2Verified = true;
      seg.aiConfidence = patch.confidence;
      seg.uncertain =
        seg.uncertain && (patch.confidence === undefined || patch.confidence < clearConf);
      applyAiProbsToSegment(
        seg,
        res.slotProbabilities?.[patch.segmentId] ?? patch.probabilities,
        this.settings.pinyinScheme
      );
    }

    // 3. Apply confirmations
    for (const conf of res.confirmations ?? []) {
      const hit = segById.get(conf.segmentId);
      if (!hit) continue;
      const { seg } = hit;
      if (seg.userLocked || seg.text !== conf.text) continue;
      seg.aiResolved = true;
      seg.aiPass2Verified = true;
      seg.aiConfidence = conf.confidence;
      seg.uncertain = seg.uncertain && conf.confidence < AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD;
      applyAiProbsToSegment(
        seg,
        res.slotProbabilities?.[conf.segmentId] ?? conf.probabilities,
        this.settings.pinyinScheme
      );
    }

    const hasJointEval = Boolean(res.jointPairsEvaluated && res.jointPairsEvaluated > 0);
    // 3b. Apply any remaining per-slot OpenJev probabilities (including sub-threshold candidates)
    syncOverrideProbsForSegments(
      nextSegments,
      null,
      [],
      res.slotProbabilities,
      this.settings.pinyinScheme,
      { subsetMerge: hasJointEval }
    );

    // 4. Refresh right-context metadata using request-time context and rebuild clean aiOverrides
    const cleanRightExtra = countSameSentenceTrailingChars(evalTrailingContext);
    const convergedOverrides: AiSpanOverride[] = [];
    const convergedRanges = computeSegmentStreamRanges(clause.tokens, nextSegments);
    for (let i = 0; i < nextSegments.length; i++) {
      const seg = nextSegments[i];
      const hasRichProbs = Boolean(
        seg.aiCandidateProbs && Object.keys(seg.aiCandidateProbs).length >= 2
      );
      if (!seg.aiResolved && !hasRichProbs) continue;
      const rightLen = countRightContextChars(nextSegments, i, cleanRightExtra);
      if (seg.aiResolved) {
        seg.aiHadRightContext = rightLen > 0;
        seg.aiRightContextLen = rightLen;
      }
      const r = convergedRanges?.[i];
      if (r && !seg.userLocked && (seg.lang === 'zh' || seg.lang === 'en' || seg.lang === 'punct')) {
        upsertAiOverride(convergedOverrides, {
          rawStart: r.rawStart,
          rawEnd: r.rawEnd,
          raw: seg.raw,
          text: seg.text,
          lang: seg.lang,
          confidence: seg.aiConfidence,
          pass2Verified: Boolean(seg.aiPass2Verified),
          hadRightContext: rightLen > 0,
          rightContextLen: rightLen,
          uncertain: seg.uncertain,
          ...(!seg.aiResolved ? { probsOnly: true } : {}),
          sourceRevision: targetRevision,
          ...(seg.lang === 'zh' && seg.canonicalRaw ? { canonicalRaw: seg.canonicalRaw } : {}),
          ...(seg.lang === 'zh' && seg.isOneDrop ? { isOneDrop: true } : {}),
          ...(seg.aiCandidateProbs ? { aiCandidateProbs: { ...seg.aiCandidateProbs } } : {}),
        });
      }
    }
    markSingleOptionSegmentsVerified(
      nextSegments,
      this.settings.pinyinScheme,
      evalLeftContext,
      evalTrailingContext
    );
    persistSingleOptionZhOverrides(
      nextSegments,
      convergedRanges,
      convergedOverrides,
      targetRevision,
      this.settings.pinyinScheme,
      evalLeftContext,
      evalTrailingContext
    );

    const rendered = renderSegmentsWithSpans(nextSegments, this.settings.autoSpaceCjkLatin);
    const finalText = clause.trailingSpace ? `${rendered.text} ` : rendered.text;

    // Zero-flicker check: if converged text already matches what is on screen, update metadata only!
    if (finalText === clause.renderedText) {
      clause.segments = nextSegments;
      clause.spans = rendered.spans;
      clause.aiOverrides = convergedOverrides;
      clause.stabilizedAtRevision = clause.revision;
      clause.hadIntermediateAiRescore = false;
      clause.lastAiRescoreRawLen = getTokenStreamText(clause.tokens).length;
      if (
        (!res.spanPatches || res.spanPatches.length === 0) &&
        !nextSegments.some(
          (s) => s.lang === 'zh' && !s.userLocked && ((s.aiConfidence ?? 0) < 0.9 || s.uncertain)
        )
      ) {
        clause.spanBoundariesSettledText = clause.renderedText;
      }
      recordEvaluatedContextSig(
        clause,
        evalLeftContext,
        clause.renderedText,
        evalTrailingContext,
        propagationDepth
      );
      this.updateHighlightsForElement(clause.element);
      return;
    }

    // Converged text differs from stale slow-typing text -> defer if user is mid-typing/pending flush, otherwise apply!
    const typingCheck = this.shouldDeferPatchForTyping(clause, Date.now());
    const hasPendingCeFlush =
      isContentEditableElement(clause.element) &&
      (this.editorAdapter.isAsyncFlushPending(clause.element) ||
        this.editorAdapter.isFrameworkMicrotaskPending(clause.element));
    if (typingCheck.defer || hasPendingCeFlush) {
      const retryWait = hasPendingCeFlush
        ? Math.max(10, typingCheck.waitMs)
        : Math.max(10, typingCheck.waitMs + 10);
      const timer = setTimeout(() => {
        this.followUpTimers.delete(timer);
        if (!this.mounted || !this.isClauseTracked(clause) || clause.revision !== targetRevision) {
          return;
        }
        this.applyStabilizedCleanBaseResponse(
          clause,
          cleanBase,
          res,
          targetRevision,
          minConfidence,
          evalLeftContext,
          evalTrailingContext,
          propagationDepth
        );
      }, retryWait);
      this.followUpTimers.add(timer);
      return;
    }

    const currentBlock = this.editorAdapter.getActiveBlock(clause.element);
    const isInClauseBlock =
      !clause.blockElement || (clause.blockElement ?? null) === currentBlock;
    const pos = isInClauseBlock ? this.editorAdapter.getTextAndCaret(clause.element) : null;
    const blockText = isInClauseBlock
      ? pos?.text ?? null
      : this.editorAdapter.getBlockText(clause.element, clause.blockElement);
    if (blockText !== null && !this.ensureClauseSyncedWithDom(clause, blockText)) return;

    const currentCaret = pos?.caretOffset ?? clause.anchorOffset + clause.renderedLength;
    const prevEnd = clause.anchorOffset + clause.renderedLength;
    const delta = finalText.length - clause.renderedLength;
    let nextCaret: number;
    if (currentCaret < clause.anchorOffset) {
      nextCaret = currentCaret;
    } else if (currentCaret >= prevEnd) {
      nextCaret = currentCaret + delta;
    } else {
      nextCaret = Math.max(
        clause.anchorOffset,
        Math.min(clause.anchorOffset + finalText.length, currentCaret + delta)
      );
    }

    this.suppressSelectionSyncUntil = Date.now() + 80;
    const ok = this.writeClauseToDom(clause, nextSegments, rendered.spans, finalText, nextCaret);
    if (ok) {
      clause.aiOverrides = convergedOverrides;
      clause.stabilizedAtRevision = clause.revision;
      clause.hadIntermediateAiRescore = false;
      clause.lastAiRescoreRawLen = getTokenStreamText(clause.tokens).length;
      if (
        (!res.spanPatches || res.spanPatches.length === 0) &&
        !nextSegments.some(
          (s) => s.lang === 'zh' && !s.userLocked && ((s.aiConfidence ?? 0) < 0.9 || s.uncertain)
        )
      ) {
        clause.spanBoundariesSettledText = clause.renderedText;
      }
      recordEvaluatedContextSig(
        clause,
        evalLeftContext,
        clause.renderedText,
        evalTrailingContext,
        propagationDepth
      );
      if (clause !== this.activeClause) {
        const hasUnchainedSpans = Boolean(res.spanPatches?.length && !res.pass2Chained);
        if (hasUnchainedSpans) {
          clause.revision += 1;
          const pass2Rev = clause.revision;
          this.pendingPass2PolishRev.set(clause, pass2Rev);
          const timer = setTimeout(() => {
            this.followUpTimers.delete(timer);
            if (this.pendingPass2PolishRev.get(clause) === pass2Rev) {
              this.pendingPass2PolishRev.delete(clause);
            }
            if (this.mounted && clause.revision === pass2Rev) {
              this.enqueueLayer2Rescore(
                clause,
                pass2Rev,
                true,
                true,
                false,
                true,
                propagationDepth
              );
            }
          }, 30);
          this.followUpTimers.add(timer);
        } else if (propagationDepth + 1 <= MAX_CROSS_CLAUSE_PROPAGATION_DEPTH) {
          this.propagateAdjacentSentenceClauses(clause, {
            fromUserEdit: false,
            propagationDepth: propagationDepth + 1,
          });
        }
      }
    }
  }

  private async executeLayer2Rescore(
    clause: ActiveClause,
    targetRevision: number,
    skipSpanResegment = false,
    allowFollowUp = true,
    stabilizeCleanBase = false,
    forceStabilizeMode = false,
    propagationDepth = 0,
    maxIterations?: number
  ): Promise<void> {
    if (!this.mounted || clause.revision !== targetRevision) return;
    if (!this.isClauseTracked(clause) || this.isGoogleDocsBlocked(clause.element)) return;
    if (this.previewSession?.clause === clause) return; // Don't interfere while user is previewing candidates

    const currentBlock = this.editorAdapter.getActiveBlock(clause.element);
    let isInClauseBlock =
      !clause.blockElement || (clause.blockElement ?? null) === currentBlock;
    let blockText: string | null = null;
    if (isInClauseBlock) {
      blockText = this.editorAdapter.getTextAndCaret(clause.element)?.text ?? null;
    } else if (this.shouldTryRebindBlock(clause, currentBlock)) {
      const curPosText = this.editorAdapter.getTextAndCaret(clause.element)?.text ?? null;
      if (this.tryRebindDetachedBlock(clause, currentBlock, curPosText)) {
        isInClauseBlock = true;
        blockText = curPosText;
      } else {
        return;
      }
    } else {
      blockText = this.editorAdapter.getBlockText(clause.element, clause.blockElement);
    }
    if (blockText !== null && !this.ensureClauseSyncedWithDom(clause, blockText)) {
      if (!this.ensureClauseSyncedWithDom(clause, blockText, true)) return;
      targetRevision = clause.revision;
      if (!this.clauseHasLayer2Targets(clause)) return;
    }

    // Keep Layer 2 context fresh for long-lived focused chat composers (respects 4s cooldown)
    if (Date.now() - this.lastContextRefreshAt >= CONTEXT_REFRESH_COOLDOWN_MS) {
      this.refreshWebpageContextNow(clause.element);
    }

    const leftContext =
      blockText !== null
        ? blockText
            .slice(Math.max(0, clause.anchorOffset - 220), clause.anchorOffset)
            .replace(/\u00A0/g, ' ')
        : '';

    const openjevLikelyActive =
      this.settings.aiBackend === 'openjev' ||
      this.lastBackendUsed === 'openjev' ||
      (this.settings.aiBackend === 'auto' && Boolean(this.settings.openjevUrl));

    if (
      !stabilizeCleanBase &&
      !forceStabilizeMode &&
      propagationDepth === 0 &&
      !skipSpanResegment &&
      blockText !== null &&
      clause === this.activeClause &&
      this.shouldReconcileMidSentenceClause(clause, blockText)
    ) {
      const handledMid = await this.tryExecuteMidSentenceActiveRescore(
        clause,
        targetRevision,
        blockText
      );
      if (handledMid) return;
    }

    // When running a Clean-Base Stabilize sweep (slow typing convergence), compute the
    // history-free Layer 1 base + userLocked priors strictly in memory (zero DOM churn).
    const cleanBase =
      stabilizeCleanBase && openjevLikelyActive
        ? this.computeCleanBaseForStabilize(clause)
        : null;
    const evalSegments = cleanBase ? cleanBase.segments : clause.segments;
    const evalSpans = cleanBase ? cleanBase.spans : clause.spans;

    // Fast typing (no intermediate AI rescore yet) is ALREADY on its Clean Base -> run
    // full stabilize convergence immediately on the very first OpenJev pass!
    const isAlreadyCleanBase =
      openjevLikelyActive &&
      !skipSpanResegment &&
      !clause.hadIntermediateAiRescore &&
      clause.aiOverrides.length === 0;
    const useStabilizeMode = Boolean(cleanBase || isAlreadyCleanBase || forceStabilizeMode);

    const rawTrailing =
      blockText !== null
        ? this.getClauseBlockDecodeContext(clause, blockText).trailingContext
        : '';
    const trailingContext = rawTrailing.trim().length > 0 ? rawTrailing : '';

    const spanCandidates = cleanBase
      ? cleanBase.spanCandidates
      : openjevLikelyActive && !skipSpanResegment
        ? this.decoder.buildChineseSpanCandidates(clause.segments, undefined, {
            allowSingleDictPhrase: forceStabilizeMode,
          })
        : undefined;

    const reqTokensSnapshot = clause.tokens.map((t) => ({ kind: t.kind, raw: t.raw }));
    const reqSegRanges = computeSegmentStreamRanges(reqTokensSnapshot, evalSegments);
    const minConfidence =
      this.settings.openjevMinConfidence ?? DEFAULT_SETTINGS.openjevMinConfidence;

    const effectiveMaxIterations =
      maxIterations !== undefined
        ? maxIterations
        : clause === this.activeClause && !stabilizeCleanBase && !forceStabilizeMode
          ? 2
          : undefined;

    const req: RescoreRequest = {
      requestId: `req_${Date.now()}_${targetRevision}`,
      ...(clause.id ? { clauseId: clause.id } : {}),
      pageSummary: this.hotwords.pageSummary,
      domainKind: this.hotwords.domainKind,
      leftContext,
      ...(trailingContext ? { trailingContext } : {}),
      ...(this.hotwords.recentContext ? { recentContext: this.hotwords.recentContext } : {}),
      ...(this.hotwords.topHotwords && this.hotwords.topHotwords.length > 0
        ? { hotwords: this.hotwords.topHotwords }
        : {}),
      segments: evalSegments.map((s, segIdx) => {
        const span = evalSpans[segIdx];
        const gluedCodeLower =
          s.lang === 'en' &&
          s.raw === s.raw.toLowerCase() &&
          this.isSegmentGluedToAsciiCodeInBlock(
            blockText,
            clause.anchorOffset,
            span?.start,
            span?.end
          );
        if (gluedCodeLower) {
          return {
            id: s.id,
            raw: s.raw,
            text: s.raw,
            alternatives: [s.raw],
            uncertain: false,
            userLocked: true,
            lang: s.lang,
            spaceBefore: s.spaceBefore,
          };
        }
        return {
          id: s.id,
          raw: s.raw,
          text: s.text,
          alternatives: s.alternatives,
          uncertain: s.uncertain,
          userLocked: s.userLocked,
          lang: s.lang,
          spaceBefore: s.spaceBefore,
          ...(s.aiResolved !== undefined ? { aiResolved: s.aiResolved } : {}),
          ...(s.aiConfidence !== undefined ? { aiConfidence: s.aiConfidence } : {}),
          ...(s.aiHadRightContext !== undefined ? { aiHadRightContext: s.aiHadRightContext } : {}),
          ...(s.aiRightContextLen !== undefined ? { aiRightContextLen: s.aiRightContextLen } : {}),
          ...(s.aiPass2Verified !== undefined ? { aiPass2Verified: s.aiPass2Verified } : {}),
          ...(s.isDictPhrase !== undefined ? { isDictPhrase: s.isDictPhrase } : {}),
          ...(s.dictPhrases && s.dictPhrases.length > 0 ? { dictPhrases: s.dictPhrases } : {}),
          ...(s.isOneDrop ? { isOneDrop: true } : {}),
          ...(s.canonicalRaw ? { canonicalRaw: s.canonicalRaw } : {}),
        };
      }),
      ...(spanCandidates && spanCandidates.length > 0 ? { spanCandidates } : {}),
      ...(skipSpanResegment ? { skipSpanResegment: true } : {}),
      ...(useStabilizeMode ? { stabilizeMode: true } : {}),
      ...(effectiveMaxIterations !== undefined ? { maxIterations: effectiveMaxIterations } : {}),
      settings: {
        aiBackend: this.settings.aiBackend,
        openjevUrl: this.settings.openjevUrl,
        openjevModel: this.settings.openjevModel,
        openjevMinConfidence: this.settings.openjevMinConfidence,
        ollamaUrl: this.settings.ollamaUrl,
        ollamaModel: this.settings.ollamaModel,
        pinyinScheme: this.settings.pinyinScheme,
      },
    };

    const res = await this.dispatchRescoreRequest(req, clause, targetRevision);
    if (!res || res.aborted || !this.isClauseTracked(clause)) return;

    this.lastBackendUsed = res.backendUsed;
    this.lastLatencyMs = res.latencyMs;
    const spanPatchCount = res.spanPatches?.length ?? 0;
    const confCount = res.confirmations?.length ?? 0;
    this.logDebug(
      'layer2Res',
      `backend=${res.backendUsed} ms=${res.latencyMs} patches=${res.patches.length} spanPatches=${spanPatchCount} confs=${confCount} pass=${skipSpanResegment ? 2 : 1}${useStabilizeMode ? ' stabilize=1' : ''}`
    );

    // Clean-Base Stabilize response path: apply in memory against cleanBase only when the
    // OpenJev rescorer actually executed a stabilize convergence pass (res.stabilized === true).
    if (cleanBase) {
      if (
        res.backendUsed === 'openjev' &&
        res.stabilized === true &&
        clause.revision === targetRevision
      ) {
        this.applyStabilizedCleanBaseResponse(
          clause,
          cleanBase,
          res,
          targetRevision,
          minConfidence,
          leftContext,
          trailingContext,
          propagationDepth
        );
      } else if (
        res.backendUsed !== 'openjev' &&
        clause.revision === targetRevision &&
        !skipSpanResegment
      ) {
        // OpenJev went offline/timed out while stabilizing against cleanBase; fall back once against live segments.
        void this.executeLayer2Rescore(
          clause,
          targetRevision,
          skipSpanResegment,
          allowFollowUp,
          false,
          forceStabilizeMode,
          propagationDepth,
          maxIterations
        );
      }
      return;
    }

    if (res.backendUsed === 'openjev') {
      clause.lastAiRescoreRawLen = getTokenStreamText(reqTokensSnapshot).length;
      if (useStabilizeMode && clause.revision === targetRevision) {
        clause.stabilizedAtRevision = clause.revision;
        clause.hadIntermediateAiRescore = false;
      }
    }

    const maybeScheduleSlowTypingStabilize = (): void => {
      if (
        res.backendUsed === 'openjev' &&
        clause.revision === targetRevision &&
        clause.hadIntermediateAiRescore &&
        clause.stabilizedAtRevision !== clause.revision &&
        this.activeClause === clause &&
        !clause.ghostKey
      ) {
        this.scheduleStabilizeRescore(clause);
      }
    };

    if (res.patches.length === 0 && spanPatchCount === 0 && confCount === 0) {
      if (res.backendUsed === 'openjev') {
        if (clause.revision === targetRevision && this.previewSession?.clause !== clause) {
          const curRanges = computeSegmentStreamRanges(clause.tokens, clause.segments);
          const probsUpdated = syncOverrideProbsForSegments(
            clause.segments,
            curRanges,
            clause.aiOverrides,
            res.slotProbabilities,
            this.settings.pinyinScheme,
            {
              targetRevision,
              upsertSubThresholdProbs: true,
              subsetMerge: Boolean(res.jointPairsEvaluated && res.jointPairsEvaluated > 0),
            }
          );
          const marked = markSingleOptionSegmentsVerified(
            clause.segments,
            this.settings.pinyinScheme,
            leftContext,
            trailingContext
          );
          const persisted = persistSingleOptionZhOverrides(
            clause.segments,
            curRanges,
            clause.aiOverrides,
            targetRevision,
            this.settings.pinyinScheme,
            leftContext,
            trailingContext
          );
          if (marked || persisted || probsUpdated) {
            this.updateHighlightsForElement(clause.element);
          }
          if (
            !skipSpanResegment &&
            spanCandidates &&
            spanCandidates.length > 0 &&
            spanPatchCount === 0 &&
            !clause.segments.some(
              (s) => s.lang === 'zh' && !s.userLocked && ((s.aiConfidence ?? 0) < 0.9 || s.uncertain)
            )
          ) {
            clause.spanBoundariesSettledText = clause.renderedText;
          }
          recordEvaluatedContextSig(
            clause,
            leftContext,
            clause.renderedText,
            trailingContext,
            propagationDepth
          );
          maybeScheduleSlowTypingStabilize();
        } else if (
          clause.revision > targetRevision &&
          this.activeClause === clause &&
          this.previewSession?.clause !== clause &&
          reqSegRanges
        ) {
          this.retainSafeOverridesFromResponse(
            clause,
            reqTokensSnapshot,
            req.segments,
            reqSegRanges,
            res,
            targetRevision,
            false,
            leftContext,
            trailingContext
          );
        }
      }
      return;
    }

    // Handle in-flight revision race: if user kept typing on this active clause while OpenJev was
    // in flight, retain safe non-tail overrides into `clause.aiOverrides` without splicing stale indices.
    if (clause.revision !== targetRevision) {
      if (
        clause.revision > targetRevision &&
        this.activeClause === clause &&
        this.previewSession?.clause !== clause &&
        reqSegRanges
      ) {
        this.retainSafeOverridesFromResponse(
          clause,
          reqTokensSnapshot,
          req.segments,
          reqSegRanges,
          res,
          targetRevision,
          false,
          leftContext,
          trailingContext
        );
      }
      return;
    }

    const triggerPass2 =
      !skipSpanResegment &&
      spanPatchCount > 0 &&
      res.backendUsed === 'openjev' &&
      !res.pass2Chained;

    // Confirmations-only responses never rewrite DOM text, so apply them immediately without idle gating.
    if (res.patches.length === 0 && spanPatchCount === 0 && confCount > 0) {
      this.applyPatchesToClause(
        clause,
        [],
        undefined,
        false,
        res.confirmations,
        res.backendUsed,
        minConfidence,
        targetRevision,
        Boolean(res.pass2Chained),
        allowFollowUp,
        {
          reqTokens: reqTokensSnapshot,
          reqSegments: req.segments,
          reqSegRanges,
          res,
          evalLeftContext: leftContext,
          evalTrailingContext: trailingContext,
          propagationDepth,
        }
      );
      maybeScheduleSlowTypingStabilize();
      return;
    }

    // Layer 3 Idle-Window Patching: avoid mutating DOM mid-burst keystrokes on the active clause,
    // and on contenteditable editors avoid yanking Selection onto a committed clause while the user
    // is actively typing in the same editor (so fast typing + async reconciliation never collide).
    const now = Date.now();
    const { defer, waitMs } = this.shouldDeferPatchForTyping(clause, now);
    if (!defer) {
      this.applyPatchesToClause(
        clause,
        res.patches,
        res.spanPatches,
        triggerPass2,
        res.confirmations,
        res.backendUsed,
        minConfidence,
        targetRevision,
        Boolean(res.pass2Chained),
        allowFollowUp,
        {
          reqTokens: reqTokensSnapshot,
          reqSegments: req.segments,
          reqSegRanges,
          res,
          evalLeftContext: leftContext,
          evalTrailingContext: trailingContext,
          propagationDepth,
        }
      );
      maybeScheduleSlowTypingStabilize();
    } else {
      this.enqueuePendingPatch({
        clause,
        revision: targetRevision,
        patches: res.patches,
        spanPatches: res.spanPatches,
        confirmations: res.confirmations,
        backendUsed: res.backendUsed,
        minConfidence,
        triggerPass2,
        reqTokens: reqTokensSnapshot,
        reqSegments: req.segments,
        reqSegRanges,
        res,
        pass2Chained: Boolean(res.pass2Chained),
        allowFollowUp,
        evalLeftContext: leftContext,
        evalTrailingContext: trailingContext,
        propagationDepth,
      });
      this.scheduleIdlePatchFlush(waitMs <= 2 ? 0 : waitMs + 10);
    }
  }

  private retainSafeOverridesFromResponse(
    clause: ActiveClause,
    reqTokens: ClauseToken[],
    reqSegments: RescoreRequest['segments'],
    reqSegRanges: SegmentStreamRange[],
    res: RescoreResponse,
    targetRevision: number,
    skipRefresh = false,
    reqLeftContext?: string,
    reqTrailingContext?: string
  ): void {
    const reqStream = getTokenStreamText(reqTokens);
    const curStream = getTokenStreamText(clause.tokens);
    if (!reqStream || !curStream) return;

    let identicalPrefixEnd = 0;
    const minTokCount = Math.min(reqTokens.length, clause.tokens.length);
    for (let ti = 0; ti < minTokCount; ti++) {
      if (
        reqTokens[ti].kind === clause.tokens[ti].kind &&
        reqTokens[ti].raw === clause.tokens[ti].raw
      ) {
        identicalPrefixEnd += clause.tokens[ti].raw.length;
      } else {
        break;
      }
    }

    let commonCharPrefixLen = 0;
    const minChars = Math.min(reqStream.length, curStream.length);
    while (
      commonCharPrefixLen < minChars &&
      reqStream[commonCharPrefixLen] === curStream[commonCharPrefixLen]
    ) {
      commonCharPrefixLen++;
    }

    const curSegRanges = computeSegmentStreamRanges(clause.tokens, clause.segments);
    const segmentsMatchReq =
      clause.segments.length === reqSegments.length &&
      clause.segments.every(
        (s, i) => s.id === reqSegments[i].id && s.raw === reqSegments[i].raw
      );
    const lockRanges = curSegRanges ?? (segmentsMatchReq ? reqSegRanges : null);
    const hasLockedInRange = (start: number, end: number): boolean => {
      if (!lockRanges) return true;
      for (const r of lockRanges) {
        if (r.rawStart < end && r.rawEnd > start) {
          const seg = clause.segments[r.segIndex];
          const reqSeg = segmentsMatchReq ? reqSegments[r.segIndex] : undefined;
          if (
            seg?.userLocked ||
            reqSeg?.userLocked ||
            (seg?.pinnedChars && Object.keys(seg.pinnedChars).length > 0)
          ) {
            return true;
          }
        }
      }
      return false;
    };

    const pureForwardAppended = commonCharPrefixLen === reqStream.length;
    const isSafeInflightRange = (rawStart: number, rawEnd: number, raw: string): boolean => {
      if (rawStart < 0 || rawEnd > curStream.length || rawStart >= rawEnd) return false;
      if (pureForwardAppended) {
        // Strictly before the growing boundary OR inside a token strictly unchanged before a boundary.
        if (rawEnd > identicalPrefixEnd && rawEnd >= reqStream.length) return false;
      } else {
        // Backspaced / edited: only retain strictly before the divergence offset.
        if (rawEnd >= commonCharPrefixLen) return false;
      }
      if (curStream.slice(rawStart, rawEnd).toLowerCase() !== raw.toLowerCase()) return false;
      if (!isRangeInsideSingleWordToken(rawStart, rawEnd, clause.tokens)) return false;
      if (hasLockedInRange(rawStart, rawEnd)) return false;
      return true;
    };

    const reqSegIndexById = new Map<string, number>();
    for (let i = 0; i < reqSegments.length; i++) {
      reqSegIndexById.set(reqSegments[i].id, i);
    }

    let retainedTextMismatch = false;
    let retainedMetadataUpdate = false;
    const isOpenJev = res.backendUsed === 'openjev';
    const hasSpanResponses = Boolean(res.spanPatches && res.spanPatches.length > 0);
    const minConfidence =
      this.settings.openjevMinConfidence ?? DEFAULT_SETTINGS.openjevMinConfidence;
    const clearConf = Math.max(minConfidence, AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD);
    const rejectedSpanRanges: Array<{ start: number; end: number }> = [];
    let retainedSpanCount = 0;

    // 1. Retain safe Pass-1 span patches
    if (res.spanPatches && res.spanPatches.length > 0 && isOpenJev) {
      for (const sp of res.spanPatches) {
        if (
          sp.startSegIndex < 0 ||
          sp.endSegIndex >= reqSegments.length ||
          sp.startSegIndex > sp.endSegIndex
        ) {
          continue;
        }
        const startRange = reqSegRanges[sp.startSegIndex];
        const endRange = reqSegRanges[sp.endSegIndex];
        const recordRejected = (): void => {
          if (startRange && endRange) {
            rejectedSpanRanges.push({ start: startRange.rawStart, end: endRange.rawEnd });
          }
        };
        let reqHasLocked = false;
        for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
          if (reqSegments[k]?.userLocked) {
            reqHasLocked = true;
            break;
          }
        }
        if (reqHasLocked) {
          recordRejected();
          continue;
        }

        if (!startRange || !endRange) continue;
        const spanStart = startRange.rawStart;
        const spanEnd = endRange.rawEnd;
        const spanRaw = reqStream.slice(spanStart, spanEnd);
        if (!isSafeInflightRange(spanStart, spanEnd, spanRaw)) {
          recordRejected();
          continue;
        }
        if (
          hasOverlappingOverrideWithRevision(
            clause.aiOverrides,
            spanStart,
            spanEnd,
            targetRevision,
            true
          )
        ) {
          recordRejected();
          continue;
        }

        const origText = reqSegments
          .slice(sp.startSegIndex, sp.endSegIndex + 1)
          .map((s) => s.text)
          .join('');
        if (!sp.newText || sp.newText === origText) {
          recordRejected();
          continue;
        }

        const validBreakdown =
          Array.isArray(sp.newSegments) &&
          sp.newSegments.length > 0 &&
          sp.newSegments.map((s) => s.text).join('') === sp.newText &&
          sp.newSegments.map((s) => s.raw).join('').toLowerCase() === spanRaw.toLowerCase();

        const subItems = validBreakdown
          ? sp.newSegments!
          : [{ raw: spanRaw, text: sp.newText }];

        const outerRightNonPunctChars = countRightNonPunctChars(reqSegments, sp.endSegIndex);
        const hasOuterRight =
          outerRightNonPunctChars > 0 && curStream.slice(spanEnd).trim().length > 0;
        clause.aiOverrides = removeOverlappingAiOverrides(clause.aiOverrides, spanStart, spanEnd);
        let subCursor = spanStart;
        for (let subIdx = 0; subIdx < subItems.length; subIdx++) {
          const item = subItems[subIdx];
          const subEnd = subCursor + item.raw.length;
          const hadRight = subIdx < subItems.length - 1 || hasOuterRight;
          let innerRightChars = 0;
          for (let j = subIdx + 1; j < subItems.length; j++) {
            const trimmed = subItems[j].text.trim();
            if (trimmed.length > 0 && !/^[。，、；：？！…—·.,;:!?()[\]{}"'“”‘’/\\+\-*=<>~`@#$%^&|_]+$/.test(trimmed)) {
              innerRightChars += trimmed.length;
            }
          }
          const rightContextLen = hadRight
            ? innerRightChars + (hasOuterRight ? outerRightNonPunctChars : 0)
            : 0;
          const rSeg = this.decoder.buildDecodedSegmentFromRawText(
            `tmp-${sp.spanId}-${subIdx}`,
            item.raw,
            item.text,
            false,
            {
              canonicalRaw: item.canonicalRaw,
              isOneDrop: item.isOneDrop,
            }
          );
          const rSegLang: 'en' | 'zh' = /^[\x00-\x7F]+$/.test(item.text) ? 'en' : 'zh';
          upsertAiOverride(clause.aiOverrides, {
            rawStart: subCursor,
            rawEnd: subEnd,
            raw: item.raw,
            text: item.text,
            lang: rSegLang,
            confidence: sp.confidence,
            pass2Verified: false,
            hadRightContext: hadRight,
            rightContextLen,
            uncertain: rSeg.alternatives.length > 1,
            sourceRevision: targetRevision,
            ...(rSegLang === 'zh' && rSeg.canonicalRaw ? { canonicalRaw: rSeg.canonicalRaw } : {}),
            ...(rSegLang === 'zh' && rSeg.isOneDrop ? { isOneDrop: true } : {}),
          });
          subCursor = subEnd;
        }
        retainedSpanCount++;
        retainedTextMismatch = true;
      }
    }

    // Resolve segment index/range table for Step 2..4 (using post-span indices when Pass 2 ran in-flight)
    let evalReqSegments = reqSegments;
    let evalReqSegRanges = reqSegRanges;
    let evalSegIndexById = reqSegIndexById;
    if (isOpenJev && res.pass2Chained && hasSpanResponses && res.spanPatches) {
      const postApplied = applySpanPatchesToRequest(
        {
          requestId: res.requestId,
          pageSummary: '',
          domainKind: 'generic',
          leftContext: '',
          segments: reqSegments,
          settings: {
            aiBackend: 'openjev',
            ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
            ollamaModel: DEFAULT_SETTINGS.ollamaModel,
          },
        },
        res.spanPatches
      );
      if (postApplied) {
        const postRanges = computeSegmentStreamRanges(
          reqTokens,
          postApplied.nextReq.segments as unknown as DecodedSegment[]
        );
        if (postRanges) {
          evalReqSegments = postApplied.nextReq.segments;
          evalReqSegRanges = postRanges;
          evalSegIndexById = new Map<string, number>();
          for (let i = 0; i < evalReqSegments.length; i++) {
            evalSegIndexById.set(evalReqSegments[i].id, i);
          }
        }
      }
    }
    const overlapsRejectedSpan = (start: number, end: number): boolean =>
      rejectedSpanRanges.some((rr) => rr.start < end && rr.end > start);

    const hasJointEval = Boolean(res.jointPairsEvaluated && res.jointPairsEvaluated > 0);
    const handledOrBlockedProbIds = new Set<string>();
    const findOverrideProbs = (rawStart: number, rawEnd: number, raw: string) =>
      clause.aiOverrides.find(
        (ov) =>
          ov.rawStart === rawStart &&
          ov.rawEnd === rawEnd &&
          ov.raw.toLowerCase() === raw.toLowerCase()
      )?.aiCandidateProbs;

    // 2. Retain safe single-segment patches
    for (const patch of res.patches) {
      const idx = evalSegIndexById.get(patch.segmentId);
      if (idx === undefined) continue;
      const r = evalReqSegRanges[idx];
      const reqSeg = evalReqSegments[idx];
      if (!r || !reqSeg || reqSeg.userLocked) continue;
      if (overlapsRejectedSpan(r.rawStart, r.rawEnd)) continue;
      if (!reqSeg.alternatives.includes(patch.newText)) continue;
      if (!isSafeInflightRange(r.rawStart, r.rawEnd, r.raw)) continue;
      if (
        hasOverlappingOverrideWithRevision(
          clause.aiOverrides,
          r.rawStart,
          r.rawEnd,
          targetRevision,
          !res.pass2Chained
        ) ||
        (!isOpenJev &&
          hasOverlappingPass2VerifiedOverride(clause.aiOverrides, r.rawStart, r.rawEnd))
      ) {
        handledOrBlockedProbIds.add(patch.segmentId);
        continue;
      }
      handledOrBlockedProbIds.add(patch.segmentId);

      const evalRightChars = countRightNonPunctChars(evalReqSegments, idx);
      const hadRight = evalRightChars > 0 && curStream.slice(r.rawEnd).trim().length > 0;
      const rightContextLen = hadRight ? evalRightChars : 0;
      const keepHomographUncertain =
        !hadRight && isBilingualHomographRaw(reqSeg.raw, this.settings.pinyinScheme);
      const nextUncertain =
        reqSeg.lang === 'punct' && !hadRight
          ? reqSeg.uncertain
          : resolvePatchedUncertain(
              reqSeg.uncertain,
              patch.confidence,
              isOpenJev,
              clearConf,
              keepHomographUncertain
            );
      const nextPatchLang: 'punct' | 'en' | 'zh' =
        reqSeg.lang === 'punct'
          ? 'punct'
          : /^[\x00-\x7F]+$/.test(patch.newText)
            ? 'en'
            : 'zh';
      const matchingCur = curSegRanges?.find(
        (cr) =>
          cr.rawStart === r.rawStart &&
          cr.rawEnd === r.rawEnd &&
          cr.raw.toLowerCase() === r.raw.toLowerCase()
      );
      const patchCurSeg = matchingCur ? clause.segments[matchingCur.segIndex] : undefined;
      const existingOvProbs = findOverrideProbs(r.rawStart, r.rawEnd, r.raw);
      const patchProbs = mergeCandidateProbs(
        patchCurSeg?.aiCandidateProbs ?? existingOvProbs,
        res.slotProbabilities?.[patch.segmentId] ?? patch.probabilities,
        reqSeg.alternatives,
        hasJointEval
      );
      upsertAiOverride(clause.aiOverrides, {
        rawStart: r.rawStart,
        rawEnd: r.rawEnd,
        raw: r.raw,
        text: patch.newText,
        lang: nextPatchLang,
        confidence: patch.confidence,
        pass2Verified: isOpenJev,
        hadRightContext: hadRight,
        rightContextLen,
        uncertain: nextUncertain,
        sourceRevision: targetRevision,
        ...(nextPatchLang === 'zh' && reqSeg.canonicalRaw
          ? { canonicalRaw: reqSeg.canonicalRaw }
          : {}),
        ...(nextPatchLang === 'zh' && reqSeg.isOneDrop ? { isOneDrop: true } : {}),
        ...(patchProbs ? { aiCandidateProbs: patchProbs } : {}),
      });
      if (!patchCurSeg || patchCurSeg.text !== patch.newText) {
        retainedTextMismatch = true;
      } else if (
        !skipRefresh &&
        patchProbs &&
        applyAiProbsToSegment(patchCurSeg, patchProbs, this.settings.pinyinScheme, hasJointEval)
      ) {
        retainedMetadataUpdate = true;
      }
    }

    // 3. Retain safe confirmations
    for (const conf of res.confirmations ?? []) {
      const idx = evalSegIndexById.get(conf.segmentId);
      if (idx === undefined) continue;
      const r = evalReqSegRanges[idx];
      const reqSeg = evalReqSegments[idx];
      if (!r || !reqSeg || reqSeg.userLocked) continue;
      if (overlapsRejectedSpan(r.rawStart, r.rawEnd)) continue;
      if (reqSeg.lang !== 'zh' && reqSeg.lang !== 'en' && reqSeg.lang !== 'punct') continue;
      if (!isSafeInflightRange(r.rawStart, r.rawEnd, r.raw)) continue;
      if (
        hasOverlappingOverrideWithRevision(
          clause.aiOverrides,
          r.rawStart,
          r.rawEnd,
          targetRevision,
          !res.pass2Chained
        ) ||
        (!isOpenJev &&
          hasOverlappingPass2VerifiedOverride(clause.aiOverrides, r.rawStart, r.rawEnd))
      ) {
        handledOrBlockedProbIds.add(conf.segmentId);
        continue;
      }
      handledOrBlockedProbIds.add(conf.segmentId);

      const evalRightChars = countRightNonPunctChars(evalReqSegments, idx);
      const hadRight = evalRightChars > 0 && curStream.slice(r.rawEnd).trim().length > 0;
      const rightContextLen = hadRight ? evalRightChars : 0;
      const keepHomographUncertain =
        !hadRight && isBilingualHomographRaw(reqSeg.raw, this.settings.pinyinScheme);
      const nextUncertain =
        reqSeg.lang === 'punct' && !hadRight
          ? reqSeg.uncertain
          : keepHomographUncertain
            ? true
            : reqSeg.uncertain && conf.confidence < AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD;
      const matchingCur = curSegRanges?.find(
        (cr) =>
          cr.rawStart === r.rawStart &&
          cr.rawEnd === r.rawEnd &&
          cr.raw.toLowerCase() === r.raw.toLowerCase()
      );
      const curSeg = matchingCur ? clause.segments[matchingCur.segIndex] : undefined;
      const existingOvProbs = findOverrideProbs(r.rawStart, r.rawEnd, r.raw);
      const confProbs = mergeCandidateProbs(
        curSeg?.aiCandidateProbs ?? existingOvProbs,
        res.slotProbabilities?.[conf.segmentId] ?? conf.probabilities,
        reqSeg.alternatives,
        hasJointEval
      );
      upsertAiOverride(clause.aiOverrides, {
        rawStart: r.rawStart,
        rawEnd: r.rawEnd,
        raw: r.raw,
        text: conf.text,
        lang: reqSeg.lang,
        confidence: conf.confidence,
        pass2Verified: true,
        hadRightContext: hadRight,
        rightContextLen,
        uncertain: nextUncertain,
        sourceRevision: targetRevision,
        ...(reqSeg.lang === 'zh' && reqSeg.canonicalRaw
          ? { canonicalRaw: reqSeg.canonicalRaw }
          : {}),
        ...(reqSeg.lang === 'zh' && reqSeg.isOneDrop ? { isOneDrop: true } : {}),
        ...(confProbs ? { aiCandidateProbs: confProbs } : {}),
      });

      if (curSeg && curSeg.text === conf.text && !curSeg.userLocked) {
        curSeg.aiResolved = true;
        curSeg.aiPass2Verified = true;
        curSeg.aiConfidence = conf.confidence;
        curSeg.aiHadRightContext = hadRight;
        curSeg.aiRightContextLen = rightContextLen;
        curSeg.uncertain =
          curSeg.lang === 'punct' && !hadRight
            ? curSeg.uncertain
            : curSeg.uncertain && conf.confidence < AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD;
        applyAiProbsToSegment(curSeg, confProbs, this.settings.pinyinScheme, hasJointEval);
        retainedMetadataUpdate = true;
      } else if (!curSeg || curSeg.text !== conf.text) {
        retainedTextMismatch = true;
      }
    }

    // 3b. Retain safe sub-threshold slot probabilities onto matching live segments/overrides
    if (!skipRefresh && res.slotProbabilities && curSegRanges) {
      for (const [segId, rawProbs] of Object.entries(res.slotProbabilities)) {
        if (handledOrBlockedProbIds.has(segId)) continue;
        const idx = evalSegIndexById.get(segId);
        if (idx === undefined) continue;
        const r = evalReqSegRanges[idx];
        const reqSeg = evalReqSegments[idx];
        if (!r || !reqSeg || reqSeg.userLocked || overlapsRejectedSpan(r.rawStart, r.rawEnd)) continue;
        if (!isSafeInflightRange(r.rawStart, r.rawEnd, r.raw)) continue;
        if (
          hasOverlappingOverrideWithRevision(
            clause.aiOverrides,
            r.rawStart,
            r.rawEnd,
            targetRevision,
            !res.pass2Chained
          )
        ) {
          continue;
        }
        const matchingCur = curSegRanges.find(
          (cr) =>
            cr.rawStart === r.rawStart &&
            cr.rawEnd === r.rawEnd &&
            cr.raw.toLowerCase() === r.raw.toLowerCase()
        );
        const curSeg = matchingCur ? clause.segments[matchingCur.segIndex] : undefined;
        if (
          !curSeg ||
          curSeg.userLocked ||
          (curSeg.pinnedChars && Object.keys(curSeg.pinnedChars).length > 0)
        ) {
          continue;
        }
        const existingOv = clause.aiOverrides.find(
          (ov) =>
            ov.rawStart === r.rawStart &&
            ov.rawEnd === r.rawEnd &&
            ov.raw.toLowerCase() === r.raw.toLowerCase()
        );
        if (existingOv?.aiCandidateProbs && !curSeg.aiCandidateProbs) {
          curSeg.aiCandidateProbs = { ...existingOv.aiCandidateProbs };
        }
        if (applyAiProbsToSegment(curSeg, rawProbs, this.settings.pinyinScheme, hasJointEval)) {
          if (existingOv && curSeg.aiCandidateProbs) {
            existingOv.aiCandidateProbs = { ...curSeg.aiCandidateProbs };
          } else if (
            curSeg.aiCandidateProbs &&
            Object.keys(curSeg.aiCandidateProbs).length >= 2 &&
            (curSeg.lang === 'zh' || curSeg.lang === 'en' || curSeg.lang === 'punct')
          ) {
            const evalRightChars = countRightNonPunctChars(evalReqSegments, idx);
            const hadRight = evalRightChars > 0 && curStream.slice(r.rawEnd).trim().length > 0;
            upsertAiOverride(clause.aiOverrides, {
              rawStart: r.rawStart,
              rawEnd: r.rawEnd,
              raw: r.raw,
              text: curSeg.text,
              lang: curSeg.lang,
              confidence: curSeg.aiConfidence,
              pass2Verified: Boolean(curSeg.aiPass2Verified),
              hadRightContext: hadRight,
              rightContextLen: hadRight ? evalRightChars : 0,
              uncertain: curSeg.uncertain,
              probsOnly: !curSeg.aiResolved || undefined,
              sourceRevision: targetRevision,
              aiCandidateProbs: { ...curSeg.aiCandidateProbs },
              ...(curSeg.lang === 'zh' && curSeg.canonicalRaw
                ? { canonicalRaw: curSeg.canonicalRaw }
                : {}),
              ...(curSeg.lang === 'zh' && curSeg.isOneDrop ? { isOneDrop: true } : {}),
            });
          }
          retainedMetadataUpdate = true;
        }
      }
    }

    // 4. Persist verified 1-option Chinese segments on non-span-changing (or pass2Chained) OpenJev evaluation
    if (isOpenJev && (!hasSpanResponses || (Boolean(res.pass2Chained) && retainedSpanCount > 0))) {
      for (let idx = 0; idx < evalReqSegments.length; idx++) {
        const r = evalReqSegRanges[idx];
        const reqSeg = evalReqSegments[idx];
        if (!r || !reqSeg || reqSeg.userLocked || reqSeg.lang !== 'zh') continue;
        if (overlapsRejectedSpan(r.rawStart, r.rawEnd)) continue;
        const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
          evalReqSegments,
          reqLeftContext,
          reqTrailingContext,
          idx
        );
        if (
          cleanOptionsForSlot(reqSeg, this.settings.pinyinScheme, {
            allowRawAscii: glueLeft || glueRight,
          }).length >= 2
        ) {
          continue;
        }
        if (!isSafeInflightRange(r.rawStart, r.rawEnd, r.raw)) continue;
        if (
          hasOverlappingOverrideWithRevision(
            clause.aiOverrides,
            r.rawStart,
            r.rawEnd,
            targetRevision,
            !res.pass2Chained
          )
        ) {
          continue;
        }

        const evalRightChars = countRightNonPunctChars(evalReqSegments, idx);
        const hadRight = evalRightChars > 0 && curStream.slice(r.rawEnd).trim().length > 0;
        const rightContextLen = hadRight ? evalRightChars : 0;
        const conf = reqSeg.aiConfidence ?? 1;
        upsertAiOverride(clause.aiOverrides, {
          rawStart: r.rawStart,
          rawEnd: r.rawEnd,
          raw: r.raw,
          text: reqSeg.text,
          lang: 'zh',
          confidence: conf,
          pass2Verified: true,
          hadRightContext: hadRight,
          rightContextLen,
          uncertain: false,
          sourceRevision: targetRevision,
          ...(reqSeg.canonicalRaw ? { canonicalRaw: reqSeg.canonicalRaw } : {}),
          ...(reqSeg.isOneDrop ? { isOneDrop: true } : {}),
        });

        if (!skipRefresh) {
          const matchingCur = curSegRanges?.find(
            (cr) => cr.rawStart === r.rawStart && cr.rawEnd === r.rawEnd
          );
          const curSeg = matchingCur ? clause.segments[matchingCur.segIndex] : undefined;
          if (curSeg && curSeg.text === reqSeg.text && !curSeg.userLocked) {
            curSeg.aiResolved = true;
            curSeg.aiPass2Verified = true;
            curSeg.aiConfidence = conf;
            curSeg.aiHadRightContext = hadRight;
            curSeg.aiRightContextLen = rightContextLen;
            curSeg.uncertain = false;
            retainedMetadataUpdate = true;
          } else if (!curSeg || curSeg.text !== reqSeg.text) {
            retainedTextMismatch = true;
          }
        }
      }
    }

    if (skipRefresh) return;

    if (retainedMetadataUpdate && !retainedTextMismatch) {
      this.updateHighlightsForElement(clause.element);
    }

    if (retainedTextMismatch && !clause.ghostKey && this.isCaretAtActiveClauseEnd(clause.element)) {
      const sinceLastKey = Date.now() - clause.lastKeystrokeAt;
      if (sinceLastKey >= this.idlePatchWindowMs) {
        this.redecodeAndRenderClause(clause);
        if (this.rescoreTimer === null && this.clauseHasLayer2Targets(clause)) {
          this.scheduleLayer2Rescore(clause, 20);
        }
      } else {
        this.scheduleRetainedRefresh(clause, this.idlePatchWindowMs - sinceLastKey + 10);
      }
    }
  }

  private scheduleRetainedRefresh(clause: ActiveClause, delayMs: number): void {
    if (this.retainedRefreshTimer !== null) {
      clearTimeout(this.retainedRefreshTimer);
      this.retainedRefreshTimer = null;
    }
    this.retainedRefreshTimer = setTimeout(() => {
      this.retainedRefreshTimer = null;
      if (
        !this.mounted ||
        this.activeClause !== clause ||
        this.previewSession?.clause === clause ||
        clause.ghostKey ||
        !this.isCaretAtActiveClauseEnd(clause.element)
      ) {
        return;
      }
      const sinceLastKey = Date.now() - clause.lastKeystrokeAt;
      if (sinceLastKey < this.idlePatchWindowMs) {
        this.scheduleRetainedRefresh(clause, this.idlePatchWindowMs - sinceLastKey + 10);
        return;
      }
      const curRanges = computeSegmentStreamRanges(clause.tokens, clause.segments);
      const needsRender =
        !curRanges ||
        clause.aiOverrides.some((ov) => {
          const matched = curRanges.find(
            (r) => r.rawStart === ov.rawStart && r.rawEnd === ov.rawEnd
          );
          return !matched || clause.segments[matched.segIndex]?.text !== ov.text;
        });
      if (needsRender) {
        this.redecodeAndRenderClause(clause);
        if (this.rescoreTimer === null && this.clauseHasLayer2Targets(clause)) {
          this.scheduleLayer2Rescore(clause, 20);
        }
      }
    }, Math.max(10, delayMs));
  }

  private enqueuePendingPatch(entry: {
    clause: ActiveClause;
    revision: number;
    patches: RescorePatch[];
    spanPatches?: RescoreSpanPatch[];
    confirmations?: RescoreConfirmation[];
    backendUsed: AIBackendUsed;
    minConfidence: number;
    triggerPass2?: boolean;
    reqTokens?: ClauseToken[];
    reqSegments?: RescoreRequest['segments'];
    reqSegRanges?: SegmentStreamRange[] | null;
    res?: RescoreResponse;
    pass2Chained?: boolean;
    allowFollowUp?: boolean;
    evalLeftContext?: string;
    evalTrailingContext?: string;
    propagationDepth?: number;
  }): void {
    const existingPending = this.pendingPatches.get(entry.clause);
    if (
      existingPending &&
      (existingPending.revision > entry.revision ||
        (existingPending.revision === entry.revision &&
          existingPending.backendUsed === 'openjev' &&
          entry.backendUsed !== 'openjev'))
    ) {
      return;
    }
    this.pendingPatches.set(entry.clause, entry);
  }

  private shouldDeferPatchForTyping(
    clause: ActiveClause,
    now: number
  ): { defer: boolean; waitMs: number } {
    if (clause === this.activeClause) {
      const sinceClauseKey = now - clause.lastKeystrokeAt;
      if (sinceClauseKey < this.idlePatchWindowMs) {
        return { defer: true, waitMs: this.idlePatchWindowMs - sinceClauseKey };
      }
      if (clause.ghostKey) {
        return { defer: true, waitMs: 40 };
      }
      if (isContentEditableElement(clause.element)) {
        if (this.editorAdapter.isAsyncFlushPending(clause.element)) {
          return { defer: true, waitMs: Math.max(20, this.idlePatchWindowMs) };
        }
        if (this.editorAdapter.isFrameworkMicrotaskPending(clause.element)) {
          return { defer: true, waitMs: 1 };
        }
      }
      return { defer: false, waitMs: 0 };
    }
    if (isContentEditableElement(clause.element)) {
      if (
        this.collapsedDeleteReconcilers.has(clause.element) ||
        this.midSentenceDeleteTimers.has(clause.element)
      ) {
        return { defer: true, waitMs: 40 };
      }
      if (this.editorAdapter.isAsyncFlushPending(clause.element)) {
        return { defer: true, waitMs: Math.max(20, this.idlePatchWindowMs) };
      }
      const isBurstAfterCommit =
        this.activeElement === clause.element &&
        (this.activeClause !== null || this.keystrokeSeq > this.commitActionSeq);
      if (this.editorAdapter.isFrameworkMicrotaskPending(clause.element)) {
        const sinceAnyKey = isBurstAfterCommit ? now - this.lastKeystrokeAt : Infinity;
        const waitMs =
          sinceAnyKey < this.idlePatchWindowMs ? this.idlePatchWindowMs - sinceAnyKey : 1;
        return { defer: true, waitMs };
      }
      if (isBurstAfterCommit) {
        const sinceAnyKey = now - this.lastKeystrokeAt;
        if (sinceAnyKey < this.idlePatchWindowMs) {
          return { defer: true, waitMs: this.idlePatchWindowMs - sinceAnyKey };
        }
        if (this.activeClause?.element === clause.element && this.activeClause.ghostKey) {
          return { defer: true, waitMs: 40 };
        }
      }
    }
    return { defer: false, waitMs: 0 };
  }

  private scheduleIdlePatchFlush(delayMs: number): void {
    if (this.idlePatchTimer !== null) clearTimeout(this.idlePatchTimer);
    this.idlePatchTimer = setTimeout(() => {
      this.idlePatchTimer = null;
      if (this.pendingPatches.size === 0) return;
      const now = Date.now();
      let minRemaining = Infinity;
      const readyKeys: ActiveClause[] = [];

      for (const [clause, item] of this.pendingPatches.entries()) {
        const { defer, waitMs } = this.shouldDeferPatchForTyping(item.clause, now);
        if (!defer) {
          readyKeys.push(clause);
        } else {
          minRemaining = Math.min(minRemaining, waitMs);
        }
      }

      for (const clause of readyKeys) {
        const item = this.pendingPatches.get(clause);
        if (!item) continue;
        this.pendingPatches.delete(clause);
        this.applyPendingQueueItem(item);
        if (
          item.backendUsed === 'openjev' &&
          clause.hadIntermediateAiRescore &&
          clause.stabilizedAtRevision !== clause.revision &&
          this.activeClause === clause &&
          !clause.ghostKey
        ) {
          this.scheduleStabilizeRescore(clause);
        }
      }

      if (this.pendingPatches.size > 0 && Number.isFinite(minRemaining)) {
        this.scheduleIdlePatchFlush(minRemaining <= 2 ? 0 : Math.max(10, minRemaining + 10));
      }
    }, delayMs <= 2 ? 0 : Math.max(10, delayMs));
  }

  private raceWithAbortSignal<T>(
    promise: Promise<T>,
    signal: AbortSignal,
    requestId: string
  ): Promise<T | RescoreResponse> {
    if (signal.aborted) {
      return Promise.resolve({
        requestId,
        backendUsed: 'openjev',
        latencyMs: 0,
        patches: [],
        aborted: true,
      });
    }
    return new Promise<T | RescoreResponse>((resolve, reject) => {
      const onAbort = () => {
        resolve({
          requestId,
          backendUsed: 'openjev',
          latencyMs: 0,
          patches: [],
          aborted: true,
        });
      };
      signal.addEventListener('abort', onAbort, { once: true });
      promise.then(
        (val) => {
          signal.removeEventListener('abort', onAbort);
          resolve(val);
        },
        (err) => {
          signal.removeEventListener('abort', onAbort);
          if (signal.aborted) {
            onAbort();
          } else {
            reject(err);
          }
        }
      );
    });
  }

  private async dispatchRescoreRequest(
    req: RescoreRequest,
    clause?: ActiveClause,
    targetRevision?: number
  ): Promise<RescoreResponse | null> {
    const abortController = new AbortController();
    const requestSentViaChrome = !this.customTransport;
    let activeEntry: typeof this.activeRescoreDispatch = null;
    if (clause && targetRevision !== undefined) {
      activeEntry = {
        clause,
        revision: targetRevision,
        clauseId: req.clauseId ?? clause.id ?? req.requestId,
        abortController,
        requestSentViaChrome,
      };
      this.activeRescoreDispatch = activeEntry;
    }

    try {
      if (this.customTransport) {
        return await this.raceWithAbortSignal(
          this.customTransport(req, abortController.signal),
          abortController.signal,
          req.requestId
        );
      }

      if (typeof chrome !== 'undefined' && chrome.runtime?.sendMessage) {
        try {
          const msg: RuntimeMessage = { type: 'RESCORE_CLAUSE', payload: req };
          const resp = (await this.raceWithAbortSignal(
            chrome.runtime.sendMessage(msg) as Promise<RescoreResponse | undefined>,
            abortController.signal,
            req.requestId
          )) as RescoreResponse | undefined;
          if (resp && Array.isArray(resp.patches)) {
            return resp;
          }
        } catch {
          if (abortController.signal.aborted) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 0,
              patches: [],
              aborted: true,
            };
          }
          // Fall through to local heuristic rescorer
        }
      }

      if (abortController.signal.aborted) {
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 0,
          patches: [],
          aborted: true,
        };
      }

      const t0 = performance.now();
      const patches = rescoreHeuristically(req, {
        englishLexicon: this.decoder.getEnglishLexicon(),
      });
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: Math.round(performance.now() - t0),
        patches,
      };
    } finally {
      if (activeEntry && this.activeRescoreDispatch === activeEntry) {
        this.activeRescoreDispatch = null;
      }
    }
  }

  private applyPendingQueueItem(item: {
    clause: ActiveClause;
    revision: number;
    patches: RescorePatch[];
    spanPatches?: RescoreSpanPatch[];
    confirmations?: RescoreConfirmation[];
    backendUsed: AIBackendUsed;
    minConfidence: number;
    triggerPass2?: boolean;
    reqTokens?: ClauseToken[];
    reqSegments?: RescoreRequest['segments'];
    reqSegRanges?: SegmentStreamRange[] | null;
    res?: RescoreResponse;
    pass2Chained?: boolean;
    allowFollowUp?: boolean;
    evalLeftContext?: string;
    evalTrailingContext?: string;
    propagationDepth?: number;
  }): void {
    if (this.previewSession?.clause === item.clause) return;
    if (item.clause.revision === item.revision) {
      this.applyPatchesToClause(
        item.clause,
        item.patches,
        item.spanPatches,
        item.triggerPass2,
        item.confirmations,
        item.backendUsed,
        item.minConfidence,
        item.revision,
        Boolean(item.pass2Chained),
        item.allowFollowUp ?? true,
        item.reqTokens && item.reqSegments && item.res
          ? {
              reqTokens: item.reqTokens,
              reqSegments: item.reqSegments,
              reqSegRanges: item.reqSegRanges ?? null,
              res: item.res,
              evalLeftContext: item.evalLeftContext,
              evalTrailingContext: item.evalTrailingContext,
              propagationDepth: item.propagationDepth,
            }
          : undefined
      );
      this.triggerDeferredCrossClauseRetry(item.clause);
    } else if (
      item.clause.revision > item.revision &&
      this.activeClause === item.clause &&
      item.reqTokens &&
      item.reqSegments &&
      item.reqSegRanges &&
      item.res
    ) {
      this.retainSafeOverridesFromResponse(
        item.clause,
        item.reqTokens,
        item.reqSegments,
        item.reqSegRanges,
        item.res,
        item.revision
      );
    }
  }

  private applyPendingPatchesIfAny(skipActiveTyping = false): void {
    if (this.pendingPatches.size === 0) return;
    const now = Date.now();
    let minWait = Infinity;
    for (const [clause, item] of Array.from(this.pendingPatches.entries())) {
      if (skipActiveTyping) {
        const { defer, waitMs } = this.shouldDeferPatchForTyping(item.clause, now);
        if (defer) {
          minWait = Math.min(minWait, waitMs);
          continue;
        }
      }
      this.pendingPatches.delete(clause);
      this.applyPendingQueueItem(item);
    }
    if (this.pendingPatches.size > 0 && Number.isFinite(minWait)) {
      this.scheduleIdlePatchFlush(minWait <= 2 ? 0 : Math.max(10, minWait + 10));
    }
  }

  private applyPatchesToClause(
    clause: ActiveClause,
    patches: RescorePatch[],
    spanPatches?: RescoreSpanPatch[],
    triggerPass2 = false,
    confirmations?: RescoreConfirmation[],
    backendUsed: AIBackendUsed = 'openjev',
    minConfidence: number = this.settings.openjevMinConfidence ?? DEFAULT_SETTINGS.openjevMinConfidence,
    targetRevision: number = clause.revision,
    pass2Chained = false,
    allowFollowUp = true,
    pendingMeta?: {
      reqTokens: ClauseToken[];
      reqSegments: RescoreRequest['segments'];
      reqSegRanges: SegmentStreamRange[] | null;
      res: RescoreResponse;
      evalLeftContext?: string;
      evalTrailingContext?: string;
      propagationDepth?: number;
    }
  ): void {
    if (this.previewSession?.clause === clause) return;

    if (
      isContentEditableElement(clause.element) &&
      targetRevision === clause.revision &&
      (this.editorAdapter.isAsyncFlushPending(clause.element) ||
        this.editorAdapter.isFrameworkMicrotaskPending(clause.element)) &&
      (patches.length > 0 || (spanPatches && spanPatches.length > 0))
    ) {
      this.enqueuePendingPatch({
        clause,
        revision: targetRevision,
        patches,
        spanPatches,
        confirmations,
        backendUsed,
        minConfidence,
        triggerPass2,
        ...(pendingMeta ?? {}),
        pass2Chained,
        allowFollowUp,
        propagationDepth: pendingMeta?.propagationDepth,
      });
      this.scheduleIdlePatchFlush(1);
      return;
    }

    const currentBlock = this.editorAdapter.getActiveBlock(clause.element);
    let isInClauseBlock =
      !clause.blockElement || (clause.blockElement ?? null) === currentBlock;
    let currentCaret: number;
    let currentBlockText: string | null = null;
    if (!isInClauseBlock && this.shouldTryRebindBlock(clause, currentBlock)) {
      const posNow = this.editorAdapter.getTextAndCaret(clause.element);
      if (this.tryRebindDetachedBlock(clause, currentBlock, posNow?.text ?? null)) {
        isInClauseBlock = true;
      } else {
        return;
      }
    }
    if (isInClauseBlock) {
      const pos = this.editorAdapter.getTextAndCaret(clause.element);
      if (!pos) return;
      if (!this.ensureClauseSyncedWithDom(clause, pos.text)) return;
      currentBlockText = pos.text;
      currentCaret = pos.caretOffset;
    } else {
      if (clause.blockElement && !clause.blockElement.isConnected) return;
      const blockText = this.editorAdapter.getBlockText(
        clause.element,
        clause.blockElement
      );
      if (blockText === null) return;
      if (!this.ensureClauseSyncedWithDom(clause, blockText)) return;
      currentBlockText = blockText;
      currentCaret = clause.anchorOffset + clause.renderedLength;
    }
    const nextSegments = cloneSegments(clause.segments);
    let nextOverrides: AiSpanOverride[] = clause.aiOverrides.map((ov) => ({ ...ov }));
    const preSpanRanges = computeSegmentStreamRanges(clause.tokens, nextSegments);
    const patchedIds: string[] = [];
    const pass2PatchedIds: string[] = [];
    let changed = false;
    let spanChanged = false;
    let appliedSpanCount = 0;
    let metadataChanged = false;
    const isOpenJev = backendUsed === 'openjev';
    const extraTrailingLen = (() => {
      if (pendingMeta && pendingMeta.evalTrailingContext !== undefined) {
        return countSameSentenceTrailingChars(pendingMeta.evalTrailingContext);
      }
      if (currentBlockText !== null) {
        const clauseEndNow = clause.anchorOffset + clause.renderedLength;
        const tailLine =
          currentBlockText
            .slice(clauseEndNow, clauseEndNow + MAX_CROSS_CLAUSE_RIGHT_WINDOW_CHARS)
            .split('\n')[0] ?? '';
        return countSameSentenceTrailingChars(tailLine);
      }
      return 0;
    })();

    // 1. Apply Pass-1 cross-boundary N-Best span patches in reverse index order
    if (spanPatches && spanPatches.length > 0) {
      const sortedSpans = [...spanPatches].sort((a, b) => b.startSegIndex - a.startSegIndex);
      let lastTouchedStart = Infinity;
      for (const sp of sortedSpans) {
        if (
          sp.startSegIndex < 0 ||
          sp.endSegIndex >= nextSegments.length ||
          sp.startSegIndex > sp.endSegIndex ||
          sp.endSegIndex >= lastTouchedStart
        ) {
          continue;
        }
        // Never overwrite any segment that is userLocked or contains permanently pinned chars!
        let hasLockedOrPinned = false;
        let origRaw = '';
        let origText = '';
        for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
          const seg = nextSegments[k];
          if (seg.userLocked || (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0)) {
            hasLockedOrPinned = true;
            break;
          }
          origRaw += seg.raw;
          origText += seg.text;
        }
        if (hasLockedOrPinned) continue;
        if (!sp.newText || sp.newText === origText) continue;

        const spanStartOffset = preSpanRanges?.[sp.startSegIndex]?.rawStart;
        const spanEndOffset = preSpanRanges?.[sp.endSegIndex]?.rawEnd;
        if (
          spanStartOffset !== undefined &&
          spanEndOffset !== undefined &&
          (hasOverlappingOverrideWithRevision(
            nextOverrides,
            spanStartOffset,
            spanEndOffset,
            targetRevision,
            false
          ) ||
            (!isOpenJev &&
              hasOverlappingPass2VerifiedOverride(
                nextOverrides,
                spanStartOffset,
                spanEndOffset
              )))
        ) {
          continue;
        }

        const firstSpaceBefore = nextSegments[sp.startSegIndex].spaceBefore;
        const srcOneDropWindow = nextSegments
          .slice(sp.startSegIndex, sp.endSegIndex + 1)
          .find((s) => s.oneDropWindow)?.oneDropWindow;
        const validBreakdown =
          Array.isArray(sp.newSegments) &&
          sp.newSegments.length > 0 &&
          sp.newSegments.map((s) => s.text).join('') === sp.newText &&
          sp.newSegments.map((s) => s.raw).join('').toLowerCase() === origRaw.toLowerCase();

        const rawItems: SpanSegmentBreakdownItem[] = validBreakdown
          ? sp.newSegments!
          : [{ raw: origRaw, text: sp.newText }];
        const items = normalizeSpanPatchItems(
          rawItems,
          this.decoder.getShuangpinAdapter().usesSemicolon
        );
        const outerLeftSeg = sp.startSegIndex > 0 ? nextSegments[sp.startSegIndex - 1] : undefined;
        const outerRightSeg =
          sp.endSegIndex + 1 < nextSegments.length ? nextSegments[sp.endSegIndex + 1] : undefined;
        const replacementSegs: DecodedSegment[] = items.map((item, idx) => {
          const leftNeighbor =
            idx > 0 ? items[idx - 1] : outerLeftSeg?.lang === 'zh' ? outerLeftSeg : undefined;
          const rightNeighbor =
            idx + 1 < items.length
              ? items[idx + 1]
              : outerRightSeg?.lang === 'zh'
                ? outerRightSeg
                : undefined;
          return this.decoder.buildDecodedSegmentFromRawText(
            `seg-re-${sp.startSegIndex}-${idx}`,
            item.raw,
            item.text,
            idx === 0 ? firstSpaceBefore : false,
            {
              preferredAlts: item.alternatives,
              leftRaw: leftNeighbor?.canonicalRaw ?? leftNeighbor?.raw,
              leftText: leftNeighbor?.text,
              rightRaw: rightNeighbor?.canonicalRaw ?? rightNeighbor?.raw,
              rightText: rightNeighbor?.text,
              canonicalRaw: item.canonicalRaw,
              isOneDrop: item.isOneDrop,
            }
          );
        });

        if (
          srcOneDropWindow &&
          replacementSegs.map((s) => s.raw).join('') === srcOneDropWindow.windowRaw
        ) {
          const dropRelIdx = replacementSegs.findIndex((s) => s.isOneDrop);
          if (dropRelIdx >= 0) {
            replacementSegs[dropRelIdx].oneDropWindow = {
              ...srcOneDropWindow,
              segsBefore: dropRelIdx,
              segsAfter: replacementSegs.length - 1 - dropRelIdx,
            };
          }
        }

        const outerRightLen = countRightContextChars(nextSegments, sp.endSegIndex, extraTrailingLen);
        if (spanStartOffset !== undefined && spanEndOffset !== undefined) {
          nextOverrides = removeOverlappingAiOverrides(
            nextOverrides,
            spanStartOffset,
            spanEndOffset
          );
        }

        let subCursor = spanStartOffset;
        for (let idx = 0; idx < replacementSegs.length; idx++) {
          const rSeg = replacementSegs[idx];
          const innerRightLen = countRightNonPunctChars(replacementSegs, idx);
          const rightContextLen = innerRightLen + outerRightLen;
          const rSegHasRight = rightContextLen > 0;
          rSeg.aiResolved = true;
          rSeg.aiPass2Verified = false;
          rSeg.aiConfidence = sp.confidence;
          rSeg.aiHadRightContext = rSegHasRight;
          rSeg.aiRightContextLen = rightContextLen;
          rSeg.uncertain = rSeg.alternatives.length > 1;
          if (subCursor !== undefined) {
            const subEnd = subCursor + rSeg.raw.length;
            const rSegLang: 'en' | 'zh' = rSeg.lang === 'en' ? 'en' : 'zh';
            upsertAiOverride(nextOverrides, {
              rawStart: subCursor,
              rawEnd: subEnd,
              raw: rSeg.raw,
              text: rSeg.text,
              lang: rSegLang,
              confidence: sp.confidence,
              pass2Verified: false,
              hadRightContext: rSegHasRight,
              rightContextLen,
              uncertain: rSeg.alternatives.length > 1,
              sourceRevision: targetRevision,
              ...(rSegLang === 'zh' && rSeg.canonicalRaw ? { canonicalRaw: rSeg.canonicalRaw } : {}),
              ...(rSegLang === 'zh' && rSeg.isOneDrop ? { isOneDrop: true } : {}),
            });
            subCursor = subEnd;
          }
        }

        nextSegments.splice(sp.startSegIndex, sp.endSegIndex - sp.startSegIndex + 1, ...replacementSegs);
        lastTouchedStart = sp.startSegIndex;
        patchedIds.push(sp.spanId);
        changed = true;
        spanChanged = true;
        appliedSpanCount++;
      }

      if (spanChanged) {
        for (let i = 0; i < nextSegments.length; i++) {
          nextSegments[i].id = `seg-${i}`;
        }
      }
    }

    const pass2SegsAligned =
      !pass2Chained || !spanPatches || spanPatches.length === 0
        ? true
        : appliedSpanCount === spanPatches.length;

    const activeRanges = spanChanged
      ? computeSegmentStreamRanges(clause.tokens, nextSegments)
      : preSpanRanges;
    const spaceTokensToSuppress: ClauseToken[] = [];

    // 2. Apply single-segment patches (and treat same-text OpenJev patches as confirmations so rightContextLen advances)
    const sameTextConfirmations: RescoreConfirmation[] = [];
    const blockedOrHandledPatchProbIds = new Set<string>();
    const hasJointRes = Boolean(
      pendingMeta?.res.jointPairsEvaluated && pendingMeta.res.jointPairsEvaluated > 0
    );
    if (pass2SegsAligned) {
      for (const patch of patches) {
        const segIdx = nextSegments.findIndex((s) => s.id === patch.segmentId);
        const seg = segIdx >= 0 ? nextSegments[segIdx] : undefined;
        if (!seg || seg.userLocked) continue; // NEVER overwrite user-locked words!
        if (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0) continue;
        if (!seg.alternatives.includes(patch.newText)) continue; // 0% hallucination guard
        if (seg.text === patch.newText) {
          if (isOpenJev && patch.confidence !== undefined) {
            sameTextConfirmations.push({
              segmentId: patch.segmentId,
              text: patch.newText,
              confidence: patch.confidence,
              ...(patch.probabilities ? { probabilities: patch.probabilities } : {}),
            });
          }
          continue;
        }
        const curSegSpan = spanChanged
          ? renderSegmentsWithSpans(nextSegments, this.settings.autoSpaceCjkLatin).spans[segIdx]
          : clause.spans[segIdx];
        const isGluedCodeCasingPatch =
          seg.lang === 'en' &&
          seg.raw === seg.raw.toLowerCase() &&
          patch.newText.toLowerCase() === seg.raw &&
          patch.newText !== seg.raw &&
          this.isSegmentGluedToAsciiCodeInBlock(
            currentBlockText,
            clause.anchorOffset,
            curSegSpan?.start,
            curSegSpan?.end
          );
        if (isGluedCodeCasingPatch) continue;

        const segRange = activeRanges?.[segIdx];
        if (
          segRange &&
          (hasOverlappingOverrideWithRevision(
            nextOverrides,
            segRange.rawStart,
            segRange.rawEnd,
            targetRevision,
            !pass2Chained
          ) ||
            (!isOpenJev &&
              hasOverlappingPass2VerifiedOverride(
                nextOverrides,
                segRange.rawStart,
                segRange.rawEnd
              )))
        ) {
          blockedOrHandledPatchProbIds.add(patch.segmentId);
          continue;
        }
        blockedOrHandledPatchProbIds.add(patch.segmentId);

        const rightContextLen = countRightContextChars(nextSegments, segIdx, extraTrailingLen);
        const hadRightContext = rightContextLen > 0;
        const prevLang = seg.lang;
        const nextLang: DecodedSegment['lang'] =
          seg.lang === 'punct' ? 'punct' : /^[\x00-\x7F]+$/.test(patch.newText) ? 'en' : 'zh';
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
        seg.patched = true;
        seg.aiResolved = true;
        seg.aiPass2Verified = isOpenJev;
        seg.aiConfidence = patch.confidence;
        seg.aiHadRightContext = hadRightContext;
        seg.aiRightContextLen = rightContextLen;
        const clearConf = Math.max(minConfidence, AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD);
        const keepHomographUncertain =
          !hadRightContext && isBilingualHomographRaw(seg.raw, this.settings.pinyinScheme);
        seg.uncertain =
          seg.lang === 'punct' && !hadRightContext
            ? seg.uncertain
            : resolvePatchedUncertain(
                seg.uncertain,
                patch.confidence,
                isOpenJev,
                clearConf,
                keepHomographUncertain
              );
        applyAiProbsToSegment(
          seg,
          pendingMeta?.res.slotProbabilities?.[patch.segmentId] ?? patch.probabilities,
          this.settings.pinyinScheme,
          hasJointRes
        );

        // When an un-locked bilingual homograph flips back en -> zh (e.g. "换成 UI 以后" -> "换成是以后"),
        // clear any stray spaceBefore inserted on the following Chinese segment after Space.
        if (
          prevLang === 'en' &&
          nextLang === 'zh' &&
          isBilingualHomographRaw(seg.raw, this.settings.pinyinScheme) &&
          !seg.spaceBefore
        ) {
          const nextSeg = segIdx + 1 < nextSegments.length ? nextSegments[segIdx + 1] : undefined;
          if (nextSeg && nextSeg.lang === 'zh' && nextSeg.spaceBefore === true) {
            nextSeg.spaceBefore = false;
            nextSeg.suppressedSpaceBefore = true;
            const nextRange = activeRanges?.[segIdx + 1];
            if (segRange && nextRange && nextRange.rawStart > segRange.rawEnd) {
              let cursor = 0;
              for (const tok of clause.tokens) {
                if (!tok.raw) continue;
                const tokStart = cursor;
                const tokEnd = cursor + tok.raw.length;
                cursor = tokEnd;
                if (tok.kind === 'space' && tokStart >= segRange.rawEnd && tokEnd <= nextRange.rawStart) {
                  spaceTokensToSuppress.push(tok);
                }
              }
            }
          }
        }

        const resolvedPatchLang: 'punct' | 'en' | 'zh' =
          nextLang === 'punct' ? 'punct' : nextLang === 'en' ? 'en' : 'zh';
        if (segRange) {
          upsertAiOverride(nextOverrides, {
            rawStart: segRange.rawStart,
            rawEnd: segRange.rawEnd,
            raw: seg.raw,
            text: seg.text,
            lang: resolvedPatchLang,
            confidence: patch.confidence,
            pass2Verified: isOpenJev,
            hadRightContext,
            rightContextLen,
            uncertain: seg.uncertain,
            sourceRevision: targetRevision,
            ...(resolvedPatchLang === 'zh' && seg.canonicalRaw
              ? { canonicalRaw: seg.canonicalRaw }
              : {}),
            ...(resolvedPatchLang === 'zh' && seg.isOneDrop ? { isOneDrop: true } : {}),
            ...(seg.aiCandidateProbs ? { aiCandidateProbs: { ...seg.aiCandidateProbs } } : {}),
          });
        }

        patchedIds.push(patch.segmentId);
        pass2PatchedIds.push(patch.segmentId);
        changed = true;
      }
    }

    // 3. Record Pass-2 confirmations (including same-text OpenJev patches)
    const allConfirmations =
      sameTextConfirmations.length === 0
        ? confirmations
        : [
            ...(confirmations ?? []),
            ...sameTextConfirmations.filter(
              (sc) => !(confirmations ?? []).some((c) => c.segmentId === sc.segmentId)
            ),
          ];
    if (pass2SegsAligned && allConfirmations && allConfirmations.length > 0) {
      for (const conf of allConfirmations) {
        const segIdx = nextSegments.findIndex((s) => s.id === conf.segmentId);
        const seg = segIdx >= 0 ? nextSegments[segIdx] : undefined;
        if (!seg || seg.userLocked) continue;
        if (seg.lang !== 'zh' && seg.lang !== 'en' && seg.lang !== 'punct') continue;
        if (seg.text !== conf.text) continue;

        const segRange = activeRanges?.[segIdx];
        if (
          segRange &&
          (hasOverlappingOverrideWithRevision(
            nextOverrides,
            segRange.rawStart,
            segRange.rawEnd,
            targetRevision,
            !pass2Chained
          ) ||
            (!isOpenJev &&
              hasOverlappingPass2VerifiedOverride(
                nextOverrides,
                segRange.rawStart,
                segRange.rawEnd
              )))
        ) {
          blockedOrHandledPatchProbIds.add(conf.segmentId);
          continue;
        }
        blockedOrHandledPatchProbIds.add(conf.segmentId);

        const rightContextLen = countRightContextChars(nextSegments, segIdx, extraTrailingLen);
        const hadRightContext = rightContextLen > 0;
        const keepHomographUncertain =
          !hadRightContext && isBilingualHomographRaw(seg.raw, this.settings.pinyinScheme);
        const nextUncertain =
          seg.lang === 'punct' && !hadRightContext
            ? seg.uncertain
            : keepHomographUncertain
              ? true
              : seg.uncertain && conf.confidence < AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD;
        seg.aiResolved = true;
        seg.aiPass2Verified = true;
        seg.aiConfidence = conf.confidence;
        seg.aiHadRightContext = hadRightContext;
        seg.aiRightContextLen = rightContextLen;
        seg.uncertain = nextUncertain;
        applyAiProbsToSegment(
          seg,
          pendingMeta?.res.slotProbabilities?.[conf.segmentId] ?? conf.probabilities,
          this.settings.pinyinScheme,
          hasJointRes
        );
        metadataChanged = true;

        const resolvedConfLang: 'punct' | 'en' | 'zh' =
          seg.lang === 'punct' ? 'punct' : seg.lang === 'en' ? 'en' : 'zh';
        if (segRange) {
          upsertAiOverride(nextOverrides, {
            rawStart: segRange.rawStart,
            rawEnd: segRange.rawEnd,
            raw: seg.raw,
            text: seg.text,
            lang: resolvedConfLang,
            confidence: conf.confidence,
            pass2Verified: true,
            hadRightContext,
            rightContextLen,
            uncertain: nextUncertain,
            sourceRevision: targetRevision,
            ...(resolvedConfLang === 'zh' && seg.canonicalRaw
              ? { canonicalRaw: seg.canonicalRaw }
              : {}),
            ...(resolvedConfLang === 'zh' && seg.isOneDrop ? { isOneDrop: true } : {}),
            ...(seg.aiCandidateProbs ? { aiCandidateProbs: { ...seg.aiCandidateProbs } } : {}),
          });
        }
      }
    }

    if (
      pass2SegsAligned &&
      pendingMeta?.res.slotProbabilities &&
      (!spanChanged || pass2Chained)
    ) {
      if (
        syncOverrideProbsForSegments(
          nextSegments,
          activeRanges,
          nextOverrides,
          pendingMeta.res.slotProbabilities,
          this.settings.pinyinScheme,
          {
            targetRevision,
            upsertSubThresholdProbs: true,
            blockedSegIds: blockedOrHandledPatchProbIds,
            subsetMerge: hasJointRes,
          }
        )
      ) {
        metadataChanged = true;
      }
    }

    const applyCtx = this.getClauseBlockDecodeContext(clause, currentBlockText);
    const applyLeft = pendingMeta?.evalLeftContext ?? applyCtx.leftContext;
    const applyTrailing = pendingMeta?.evalTrailingContext ?? applyCtx.trailingContext;
    if (
      isOpenJev &&
      ((!spanChanged && (!spanPatches || spanPatches.length === 0)) ||
        (pass2Chained && pass2SegsAligned))
    ) {
      if (
        markSingleOptionSegmentsVerified(
          nextSegments,
          this.settings.pinyinScheme,
          applyLeft,
          applyTrailing
        )
      ) {
        metadataChanged = true;
      }
      if (
        persistSingleOptionZhOverrides(
          nextSegments,
          activeRanges,
          nextOverrides,
          targetRevision,
          this.settings.pinyinScheme,
          applyLeft,
          applyTrailing
        )
      ) {
        metadataChanged = true;
      }
    }

    if (!changed) {
      if (metadataChanged) {
        clause.segments = nextSegments;
        clause.aiOverrides = nextOverrides;
        this.updateHighlightsForElement(clause.element);
      }
      if (isOpenJev && pendingMeta && clause.revision === targetRevision) {
        recordEvaluatedContextSig(
          clause,
          applyLeft,
          clause.renderedText,
          applyTrailing,
          pendingMeta.propagationDepth ?? 0
        );
      }
      return;
    }

    const prevEnd = clause.anchorOffset + clause.renderedLength;
    const rendered = renderSegmentsWithSpans(nextSegments, this.settings.autoSpaceCjkLatin);
    const finalText = clause.trailingSpace ? `${rendered.text} ` : rendered.text;
    const delta = finalText.length - clause.renderedLength;

    let nextCaret: number;
    if (currentCaret < clause.anchorOffset) {
      nextCaret = currentCaret;
    } else if (currentCaret >= prevEnd) {
      nextCaret = currentCaret + delta;
    } else {
      nextCaret = Math.max(
        clause.anchorOffset,
        Math.min(clause.anchorOffset + finalText.length, currentCaret + delta)
      );
    }

    // Suppress Chrome's async selectionchange echo triggered by out-of-band earlier-word patches
    // so the candidate bar never auto-pops or pulls focus back onto the patched word.
    this.suppressSelectionSyncUntil = Date.now() + 80;
    this.logDebug(
      'layer2Patch',
      `active=${clause === this.activeClause} ids=${patchedIds.join(',')} caret=${currentCaret}->${nextCaret} delta=${delta}`
    );
    const prevLastSeg = clause.segments[clause.segments.length - 1];
    const nextLastSeg = nextSegments[nextSegments.length - 1];
    const flippedTrailingAsciiToFullwidth = Boolean(
      prevLastSeg?.lang === 'punct' &&
        nextLastSeg?.lang === 'punct' &&
        /^[\x00-\x7F]+$/.test(prevLastSeg.text) &&
        !/^[\x00-\x7F]+$/.test(nextLastSeg.text)
    );
    const ok = this.writeClauseToDom(clause, nextSegments, rendered.spans, finalText, nextCaret);
    if (ok) {
      for (const tok of spaceTokensToSuppress) {
        tok.suppressSpace = true;
      }
      clause.aiOverrides = nextOverrides;
      if (isOpenJev && pendingMeta) {
        recordEvaluatedContextSig(
          clause,
          applyLeft,
          finalText,
          applyTrailing,
          pendingMeta.propagationDepth ?? 0
        );
      }
      if (
        flippedTrailingAsciiToFullwidth &&
        isInClauseBlock &&
        currentBlockText !== null &&
        !this.editorAdapter.isAsyncFlushPending(clause.element) &&
        !this.editorAdapter.isFrameworkMicrotaskPending(clause.element)
      ) {
        const afterPrev = currentBlockText.slice(prevEnd, prevEnd + 4).replace(/\u00A0/g, ' ');
        if (/^ [\u4e00-\u9fff]/.test(afterPrev)) {
          const newEnd = clause.anchorOffset + finalText.length;
          const postCaret = nextCaret >= newEnd + 1 ? nextCaret - 1 : nextCaret;
          if (
            this.replaceRangeSuppressed(
              clause.element,
              newEnd,
              newEnd + 1,
              '',
              postCaret,
              clause.blockElement
            )
          ) {
            this.shiftSubsequentClauses(clause, -1, false, newEnd, newEnd + 1);
          }
        }
      }
    }

    // After Pass 1 fixes cross-boundary segmentation (e.g. 为人物理 -> 为|任务|里),
    // automatically schedule ONE fast Pass-2 per-slot polish (skipSpanResegment=true) to
    // fix any remaining single-segment homophones (e.g. 为 -> 微 => 微任务里)!
    if (ok && spanChanged && (triggerPass2 || !pass2SegsAligned)) {
      clause.revision += 1;
      const deferredRetry = this.deferredCrossClauseRetries.get(clause);
      let polishMaxIterations: number | undefined;
      if (deferredRetry && deferredRetry.baseRev === targetRevision) {
        this.deferredCrossClauseRetries.delete(clause);
    this.pendingPass2PolishRev.delete(clause);
        polishMaxIterations = deferredRetry.maxIterations ?? 3;
      }
      const pass2Rev = clause.revision;
      this.pendingPass2PolishRev.set(clause, pass2Rev);
      const timer = setTimeout(() => {
        this.followUpTimers.delete(timer);
        if (this.pendingPass2PolishRev.get(clause) === pass2Rev) {
          this.pendingPass2PolishRev.delete(clause);
        }
        if (this.mounted && clause.revision === pass2Rev) {
          this.enqueueLayer2Rescore(
            clause,
            pass2Rev,
            true,
            true,
            false,
            Boolean(pendingMeta?.res?.stabilized),
            pendingMeta?.propagationDepth ?? 0,
            polishMaxIterations
          );
        }
      }, 30);
      this.followUpTimers.add(timer);
    } else if (
      ok &&
      allowFollowUp &&
      !pendingMeta?.res?.stabilized &&
      ((!spanChanged && !pass2Chained) || (spanChanged && pass2Chained)) &&
      pass2PatchedIds.length > 0
    ) {
      this.scheduleBoundedFollowUpPass2(clause, new Set(pass2PatchedIds));
    }

    const nextPropDepth = (pendingMeta?.propagationDepth ?? 0) + 1;
    if (
      ok &&
      (pass2PatchedIds.length > 0 || spanChanged) &&
      nextPropDepth <= MAX_CROSS_CLAUSE_PROPAGATION_DEPTH &&
      clause !== this.activeClause
    ) {
      this.propagateAdjacentSentenceClauses(clause, {
        fromUserEdit: false,
        propagationDepth: nextPropDepth,
      });
    }
  }

  /**
   * Schedule at most ONE bounded Pass-2 neighbor follow-up (skipSpanResegment=true, allowFollowUp=false)
   * when Pass 2 changes a segment's text or the user manually edits a multi-segment clause.
   */
  private scheduleBoundedFollowUpPass2(
    clause: ActiveClause,
    changedSegIds: Set<string>,
    forceFromUserEdit = false
  ): boolean {
    if (!this.mounted || !this.isClauseTracked(clause)) return false;
    const openjevLikelyActive =
      this.settings.aiBackend === 'openjev' ||
      this.lastBackendUsed === 'openjev' ||
      (this.settings.aiBackend === 'auto' && Boolean(this.settings.openjevUrl));

    const changedIndices: number[] = [];
    for (let i = 0; i < clause.segments.length; i++) {
      if (changedSegIds.has(clause.segments[i].id)) {
        changedIndices.push(i);
      }
    }

    const followUpCtx = this.getClauseBlockDecodeContext(clause);
    const neighborTargets = clause.segments.filter((seg, idx) => {
      if (changedSegIds.has(seg.id)) return false;
      if (seg.userLocked || seg.lang === 'punct' || seg.lang === 'raw') return false;
      const conf = seg.aiConfidence ?? 0;
      if (
        !forceFromUserEdit &&
        seg.aiPass2Verified === true &&
        !seg.uncertain &&
        (conf >= 0.95 || (conf >= 0.90 && seg.aiHadRightContext === true))
      ) {
        return false;
      }
      let eligible: boolean;
      if (openjevLikelyActive) {
        const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
          clause.segments,
          followUpCtx.leftContext,
          followUpCtx.trailingContext,
          idx
        );
        const opts = cleanOptionsForSlot(seg, this.settings.pinyinScheme, {
          allowRawAscii: glueLeft || glueRight,
        });
        eligible =
          opts.length >= 2 &&
          (seg.lang === 'zh' ||
            seg.uncertain ||
            isBilingualHomographRaw(seg.raw, this.settings.pinyinScheme));
      } else {
        eligible =
          seg.alternatives.length > 1 &&
          seg.uncertain &&
          !isCasingOnlyEnSegment(seg, this.settings.pinyinScheme);
      }
      if (!eligible) return false;

      if (
        !forceFromUserEdit &&
        isSettledAiSegment(seg, idx, clause.segments.length, clause.segments)
      ) {
        const minDist =
          changedIndices.length > 0
            ? Math.min(...changedIndices.map((ci) => Math.abs(idx - ci)))
            : Infinity;
        if (minDist > 2) return false;
      }
      return true;
    });
    if (neighborTargets.length === 0) return false;

    const targetIds = new Set(neighborTargets.map((s) => s.id));
    const ranges = computeSegmentStreamRanges(clause.tokens, clause.segments);
    for (let i = 0; i < clause.segments.length; i++) {
      const seg = clause.segments[i];
      if (!targetIds.has(seg.id)) continue;
      if (forceFromUserEdit) {
        seg.aiResolved = false;
        if (!seg.userLocked && seg.synthesizedFromDom) {
          seg.pinnedChars = undefined;
        }
      }
      seg.aiPass2Verified = false;
      seg.aiConfidence = undefined;
      seg.aiRightContextLen = undefined;
      const r = ranges?.[i];
      if (r) {
        for (const ov of clause.aiOverrides) {
          if (ov.rawStart < r.rawEnd && ov.rawEnd > r.rawStart) {
            ov.pass2Verified = false;
            ov.rightContextLen = undefined;
          }
        }
      }
    }

    if (forceFromUserEdit) {
      clause.stabilizedAtRevision = undefined;
    }
    const prevClauseRev = clause.revision;
    clause.revision += 1;
    const deferredRetry = this.deferredCrossClauseRetries.get(clause);
    if (deferredRetry && deferredRetry.baseRev === prevClauseRev) {
      deferredRetry.baseRev = clause.revision;
    }
    clause.followUpGen = (clause.followUpGen ?? 0) + 1;
    const followUpRev = clause.revision;
    const followUpGen = clause.followUpGen;
    const delay = Math.min(20, this.settings.rescoreDelayMs);
    const shouldSkipSpan = !forceFromUserEdit || this.decoder.buildChineseSpanCandidates(clause.segments).length === 0;
    const shouldAllowFollowUp = forceFromUserEdit;

    const scheduleAttempt = (waitMs: number, remainingDefers: number): void => {
      const timer = setTimeout(() => {
        this.followUpTimers.delete(timer);
        if (!this.mounted || !this.isClauseTracked(clause)) return;
        if (clause.revision !== followUpRev || clause.followUpGen !== followUpGen) return;
        if (this.previewSession?.clause === clause) return;
        const typingCheck = this.shouldDeferPatchForTyping(clause, Date.now());
        if (typingCheck.defer && remainingDefers > 0) {
          scheduleAttempt(Math.max(10, typingCheck.waitMs + 10), remainingDefers - 1);
          return;
        }
        this.enqueueLayer2Rescore(
          clause,
          followUpRev,
          shouldSkipSpan,
          shouldAllowFollowUp,
          false,
          forceFromUserEdit
        );
      }, Math.max(5, waitMs));
      this.followUpTimers.add(timer);
    };
    scheduleAttempt(delay, 5);
    return true;
  }

  private tryMatchClauseForReselect(
    clause: ActiveClause,
    relCaret: number,
    caretOffset: number,
    el: HTMLElement,
    opts: { force: boolean; autoSelectSecond?: boolean },
    preferRight: boolean
  ): boolean {
    let matchedSpan: RenderedSpan | null = null;
    for (const sp of clause.spans) {
      if (preferRight) {
        if (relCaret >= sp.start && relCaret < sp.end) {
          matchedSpan = sp;
          break;
        }
      } else if (relCaret > sp.start && relCaret <= sp.end) {
        matchedSpan = sp;
        break;
      }
    }

    if (!matchedSpan) return false;
    const seg = clause.segments[matchedSpan.index];
    if (!seg) return false;
    if (seg.lang === 'punct' && (!opts.force || seg.alternatives.length < 2)) {
      return false;
    }

    // Confidence gating: auto-popup ONLY for uncertain, unlocked words (never casing-only EN);
    // high-confidence, locked, or casing-only EN words require explicit `force` (`Shift`).
    const allowPopup =
      opts.force ||
      (seg.uncertain &&
        !seg.userLocked &&
        !isCasingOnlyEnSegment(seg, this.settings.pinyinScheme));
    if (!allowPopup) {
      return false;
    }

    const charOffsetInSeg = Math.max(0, relCaret - matchedSpan.start);
    const tokenSpan = findSplitWordTokenSpan(clause.tokens, clause.segments, matchedSpan.index);
    const slot = this.decoder.getSlotMachineCandidatesForClause(
      clause.segments,
      matchedSpan.index,
      charOffsetInSeg,
      tokenSpan,
      { preferRight }
    );

    if (slot.options.length <= 1) {
      return false;
    }

    const resolvedCharOffset =
      slot.targetMode === 'char'
        ? Math.max(
            0,
            Math.min(
              preferRight ? charOffsetInSeg : Math.max(0, charOffsetInSeg - 1),
              [...seg.text].length - 1
            )
          )
        : 0;

    // If already open on the exact same clause, segment, direction, AND resolved character offset, just reposition
    if (
      this.previewSession &&
      this.previewSession.clause === clause &&
      this.previewSession.targetSegIndex === matchedSpan.index &&
      this.previewSession.targetCharOffset === resolvedCharOffset &&
      this.previewSession.preferRight === preferRight &&
      this.reselectBar.isVisible()
    ) {
      this.repositionReselectDrum(el);
      return true;
    }

    const centerOpt = slot.options[slot.centerIndex];
    const runStartSpan = clause.spans[centerOpt.startSegIndex] ?? matchedSpan;
    const runEndSpan = clause.spans[centerOpt.endSegIndex] ?? matchedSpan;
    const hlRelStart =
      runStartSpan.start + (centerOpt.highlightRangeInReplacement?.start ?? 0);
    const hlRelEnd =
      runStartSpan.start +
      (centerOpt.highlightRangeInReplacement?.end ?? centerOpt.replacementText.length);

    this.captureInitialLearningState(clause);

    this.previewSession = {
      clause,
      targetSegIndex: matchedSpan.index,
      targetCharOffset: resolvedCharOffset,
      preferRight,
      initialRelCaret: relCaret,
      baseSegments: cloneSegments(clause.segments),
      baseSpans: cloneSpans(clause.spans),
      baseAiOverrides: clause.aiOverrides.map((ov) => ({ ...ov })),
      baseRenderedText: clause.renderedText,
      baseRenderedLength: clause.renderedLength,
      baseTrailingSpace: clause.trailingSpace,
      options: slot.options,
      centerIndex: slot.centerIndex,
      previewIndex: slot.centerIndex,
      dirty: false,
      previewRelStart: runStartSpan.start,
      previewRelEnd: runEndSpan.end,
      highlightRelStart: hlRelStart,
      highlightRelEnd: hlRelEnd,
      targetMode: slot.targetMode,
      targetRaw: slot.targetRaw,
      enCount: slot.enCount,
      filterQuery: '',
      filterMatches: [],
      activeFilteredIndex: 0,
    };

    const targetRect = getRangeClientRect(
      el,
      clause.anchorOffset + hlRelStart,
      clause.anchorOffset + hlRelEnd,
      clause.blockElement
    );

    this.reselectBar.show({
      element: el,
      segment: seg,
      options: slot.options,
      selectedIndex: slot.centerIndex,
      enCount: slot.enCount,
      zhCount: slot.zhCount,
      targetMode: slot.targetMode,
      targetRaw: slot.targetRaw,
      isMultiline: this.editorAdapter.isMultiline(el),
      rect: targetRect,
    });
    this.logDebug(
      'previewOpen',
      `mode=${slot.targetMode} raw=${slot.targetRaw} caret=${caretOffset} hl=${hlRelStart}..${hlRelEnd} opts=${slot.options.length}`
    );
    if (opts.autoSelectSecond && this.previewSession && slot.options.length > 1) {
      const { options, centerIndex } = slot;
      let secondIndex: number;
      if (seg.lang === 'punct') {
        secondIndex = centerIndex + 1 < options.length ? centerIndex + 1 : centerIndex - 1;
      } else if (
        slot.preferWholeTokenOnShift &&
        centerIndex > 0 &&
        options[centerIndex - 1]?.detail === '整词原文'
      ) {
        secondIndex = centerIndex - 1;
      } else if (centerIndex + 1 < options.length) {
        secondIndex = centerIndex + 1;
      } else {
        secondIndex = centerIndex - 1;
      }
      if (secondIndex >= 0 && secondIndex < options.length && secondIndex !== centerIndex) {
        this.applyPreviewOption(this.previewSession, secondIndex);
      }
    }
    return true;
  }

  /**
   * Locate the tracked segment under/adjacent to the caret and open the vertical candidate menu.
   * - When `force === false` (automatic): ONLY opens for `uncertain && !userLocked` segments
   *   so high-confidence words stay 100% distraction-free.
   * - When `force === true` (user pressed `reselectHotkey`, default `Ctrl+Space`):
   *   opens for ANY tracked word (including high-confidence or previously locked words).
   */
  private syncReselectBarWithCaret(opts: { force: boolean; autoSelectSecond?: boolean }): boolean {
    const el = this.activeElement;
    if (!el) return false;

    const host = this.editorAdapter.getHostElement(el);
    if (this.editorAdapter.hasSelection(host)) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      } else {
        this.reselectBar.hide();
      }
      return false;
    }
    const asyncPending = this.editorAdapter.isAsyncFlushPending(host);
    if (!opts.force && (this.activeClause?.ghostKey || asyncPending)) {
      if (this.activeClause?.ghostKey) {
        this.reselectBar.hide();
        this.previewSession = null;
      }
      return false;
    }

    const pos = this.editorAdapter.getTextAndCaret(host);
    if (!pos) {
      this.reselectBar.hide();
      this.previewSession = null;
      return false;
    }

    const activeBlock = this.editorAdapter.getActiveBlock(host);
    const clauses = this.getTrackedClauses(host);
    const eligible: Array<{ clause: ActiveClause; relCaret: number }> = [];

    for (const clause of clauses) {
      if (
        (clause.blockElement ?? null) !== activeBlock &&
        !this.tryRebindDetachedBlock(clause, activeBlock, pos.text)
      ) {
        continue;
      }
      if (!this.ensureClauseSyncedWithDom(clause, pos.text, !asyncPending)) {
        continue;
      }
      const relCaret = pos.caretOffset - clause.anchorOffset;
      if (relCaret < 0 || relCaret > clause.renderedLength) continue;
      eligible.push({ clause, relCaret });
    }

    // Exception: user just typed/backspaced at the end of activeClause (e.g. `这是新打的|旧的文字`) ->
    // keep targeting immediately BEFORE caret so tapping Shift edits what was just typed.
    // Moving/clicking away clears `activeClauseJustTyped` so returning to the same offset resumes Look-Right-First.
    const isAtActiveClauseEnd = Boolean(
      this.activeClauseJustTyped &&
        this.activeClause &&
        this.activeClause.element === host &&
        this.activeClause.renderedLength > 0 &&
        !this.activeClause.trailingSpace &&
        eligible.some((entry) => entry.clause === this.activeClause) &&
        pos.caretOffset === this.activeClause.anchorOffset + this.activeClause.renderedLength
    );

    const hasEditableWordRight = getEditableRightTargetKind(pos.text, pos.caretOffset) !== null;
    const preferRight = !isAtActiveClauseEnd && hasEditableWordRight;

    const tryMatchWithDirection = (dirPreferRight: boolean): boolean => {
      for (const { clause, relCaret } of eligible) {
        if (
          this.tryMatchClauseForReselect(
            clause,
            relCaret,
            pos.caretOffset,
            host,
            opts,
            dirPreferRight
          )
        ) {
          return true;
        }
      }

      // Stateless DOM-backed fallback on explicit force trigger (pasted, pre-existing, or evicted text)
      if (opts.force && !asyncPending) {
        const synth = this.decoder.synthesizeClauseFromDom(pos.text, pos.caretOffset, {
          preferRight: dirPreferRight,
        });
        if (synth) {
          const synthClause: ActiveClause = {
            id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
            element: host,
            blockElement: activeBlock,
            anchorOffset: synth.anchorOffset,
            renderedLength: synth.renderedText.length,
            renderedText: synth.renderedText,
            trailingSpace: false,
            tokens: synth.tokens,
            segments: synth.segments,
            spans: synth.spans,
            lockedChoices: new Map(),
            ghostKey: '',
            revision: 0,
            aiOverrides: [],
            lastKeystrokeAt: Date.now(),
          };
          if (
            this.tryMatchClauseForReselect(
              synthClause,
              synth.relCaret,
              pos.caretOffset,
              host,
              opts,
              dirPreferRight
            )
          ) {
            return true;
          }
        }
      }

      return false;
    };

    if (tryMatchWithDirection(preferRight)) {
      return true;
    }
    if (opts.force && preferRight && tryMatchWithDirection(false)) {
      return true;
    }

    this.reselectBar.hide();
    this.previewSession = null;
    return false;
  }

  /**
   * Update the active Chinese char reselect direct-filter query (unified phrase association +
   * radical/component decomposition) without mutating the host editor until confirmed.
   */
  private updatePreviewFilter(query: string): void {
    const session = this.previewSession;
    if (!session || !this.reselectBar.isVisible()) return;
    session.filterQuery = query;
    if (!query) {
      session.filterMatches = [];
      session.activeFilteredIndex = 0;
      this.reselectBar.setFilter('', [], 0);
      return;
    }
    const matches = this.decoder.filterReselectCandidates(
      session.options,
      session.targetRaw,
      query
    );
    session.filterMatches = matches;
    session.activeFilteredIndex = 0;
    this.reselectBar.setFilter(query, matches, 0);
  }

  /**
   * Handle ArrowUp/ArrowDown/wheel/▲▼ while reselect is open:
   * - In `char` mode: shifts the entire sliding tape by 1 row (1 EN word per row or 10 ZH chars
   *   per horizontal row) and immediately selects & live-previews the new row's first candidate.
   * - In `word` drum mode: steps the centered vertical drum by 1 word.
   */
  private stepPreviewOrFilter(delta: number): void {
    const session = this.previewSession;
    if (!session || !this.reselectBar.isVisible()) return;
    if (session.targetMode === 'char') {
      this.stepTapeRow(delta > 0 ? 1 : -1);
      return;
    }
    const opts = session.options;
    if (opts.length <= 1) return;
    const nextIdx = Math.max(0, Math.min(opts.length - 1, session.previewIndex + delta));
    if (nextIdx !== session.previewIndex) {
      this.applyPreviewOption(session, nextIdx);
    }
  }

  /** Shift the active row in the sliding tape up (-1) or down (+1) and immediately preview item 1. */
  private stepTapeRow(rowDelta: number): void {
    const session = this.previewSession;
    if (!session || !this.reselectBar.isVisible()) return;
    const rows = buildReselectTapeRows({
      targetMode: session.targetMode,
      optionCount: session.options.length,
      enCount: session.enCount,
      filterQuery: session.filterQuery,
      filterMatchCount: session.filterMatches.length,
      pageSize: RESELECT_GRID_PAGE_SIZE,
    });
    if (rows.length <= 1) return;
    if (session.filterQuery.length > 0) {
      const curRowIdx = getActiveTapeRowIndex(rows, session.activeFilteredIndex);
      const nextRowIdx = Math.max(0, Math.min(rows.length - 1, curRowIdx + rowDelta));
      if (nextRowIdx === curRowIdx) return;
      const nextMatchIdx = rows[nextRowIdx].indices[0];
      session.activeFilteredIndex = nextMatchIdx;
      const match = session.filterMatches[nextMatchIdx];
      if (match) {
        this.applyPreviewOption(session, match.optionIndex);
      }
      this.reselectBar.setActiveFilteredIndex(nextMatchIdx);
      return;
    }
    const curRowIdx = getActiveTapeRowIndex(rows, session.previewIndex);
    const nextRowIdx = Math.max(0, Math.min(rows.length - 1, curRowIdx + rowDelta));
    if (nextRowIdx === curRowIdx) return;
    const nextOptIdx = rows[nextRowIdx].indices[0];
    this.applyPreviewOption(session, nextOptIdx);
  }

  /** Step horizontally (-1 / +1) across candidates in the active sliding tape or filtered matches. */
  private stepTapeItem(delta: number): void {
    const session = this.previewSession;
    if (!session || !this.reselectBar.isVisible()) return;
    if (session.filterQuery.length > 0) {
      if (session.filterMatches.length <= 1) return;
      const nextMatchIdx = Math.max(
        0,
        Math.min(session.filterMatches.length - 1, session.activeFilteredIndex + delta)
      );
      if (nextMatchIdx === session.activeFilteredIndex) return;
      session.activeFilteredIndex = nextMatchIdx;
      const match = session.filterMatches[nextMatchIdx];
      if (match) {
        this.applyPreviewOption(session, match.optionIndex);
      }
      this.reselectBar.setActiveFilteredIndex(nextMatchIdx);
      return;
    }
    if (session.options.length <= 1) return;
    const nextIdx = Math.max(0, Math.min(session.options.length - 1, session.previewIndex + delta));
    if (nextIdx !== session.previewIndex) {
      this.applyPreviewOption(session, nextIdx);
    }
  }

  /** Commit the currently highlighted filtered match (or cancel cleanly if 0 matches). */
  private commitFilteredOrPreviewCandidate(): void {
    const session = this.previewSession;
    if (!session) return;
    if (session.filterQuery.length > 0) {
      if (session.filterMatches.length > 0) {
        const picked =
          session.filterMatches[session.activeFilteredIndex] ?? session.filterMatches[0];
        this.applyPreviewOption(session, picked.optionIndex);
        this.confirmPreviewSession();
      } else {
        this.cancelPreviewSession();
      }
      return;
    }
    this.confirmPreviewSession();
  }

  /**
   * Apply a candidate option as a live in-editor preview (losslessly computed from `session.baseSegments`),
   * keeping the inline Slot-Machine drum anchored directly over the adjusted character/word.
   */
  private applyPreviewOption(session: ReselectPreviewSession, optionIndex: number): void {
    const opt = session.options[optionIndex];
    if (!opt) return;

    const isInitialCenter = optionIndex === session.centerIndex;
    let nextSegments: DecodedSegment[];
    let nextSpans: RenderedSpan[];
    let finalText: string;
    let updatedSpan: RenderedSpan | undefined;
    let appliedEndSpan: RenderedSpan | undefined;
    let appliedChosenCount = 1;

    if (isInitialCenter) {
      nextSegments = cloneSegments(session.baseSegments);
      nextSpans = cloneSpans(session.baseSpans);
      finalText = session.baseRenderedText;
      updatedSpan = nextSpans[opt.startSegIndex];
      appliedEndSpan = nextSpans[opt.endSegIndex];
    } else {
      const splitRes = splitReplacementAroundPins({
        option: opt,
        baseSegments: session.baseSegments,
        decoder: this.decoder,
        lexicon: this.decoder.getLexiconData(),
        isInitial: false,
        nextId: (baseId, ci) => `${baseId}_p${ci}_${++this.nextClauseSeq}`,
      });
      if (!splitRes) return;
      nextSegments = splitRes.nextSegments;
      appliedChosenCount = splitRes.chosenSegments.length;

      const rendered = renderSegmentsWithSpans(nextSegments, this.settings.autoSpaceCjkLatin);
      nextSpans = rendered.spans;
      finalText = session.baseTrailingSpace ? `${rendered.text} ` : rendered.text;
      updatedSpan = nextSpans[opt.startSegIndex];
      appliedEndSpan =
        nextSpans[opt.startSegIndex + appliedChosenCount - 1] ?? updatedSpan;
    }

    const hlStart =
      (updatedSpan?.start ?? 0) + (opt.highlightRangeInReplacement?.start ?? 0);
    const hlEnd =
      (updatedSpan?.start ?? 0) +
      (opt.highlightRangeInReplacement?.end ?? opt.replacementText.length);
    const relCaretOffset =
      opt.caretOffsetInReplacement !== undefined
        ? Math.max(0, Math.min(opt.caretOffsetInReplacement, opt.replacementText.length))
        : opt.replacementText.length;
    const nextCaret = isInitialCenter
      ? session.clause.anchorOffset +
        Math.max(0, Math.min(session.initialRelCaret, finalText.length))
      : updatedSpan
        ? session.clause.anchorOffset +
          (session.preferRight ? hlStart : updatedSpan.start + relCaretOffset)
        : session.clause.anchorOffset + (session.preferRight ? 0 : finalText.length);

    // Suppress Chrome's async selectionchange echo right after programmatic preview replacement
    this.suppressPreviewCloseUntil = Date.now() + 120;
    const ok = this.writeClauseToDom(
      session.clause,
      nextSegments,
      nextSpans,
      finalText,
      nextCaret
    );

    if (ok) {
      session.previewIndex = optionIndex;
      session.dirty = !isInitialCenter;
      session.appliedChosenCount = appliedChosenCount;
      session.previewRelStart = updatedSpan?.start ?? 0;
      session.previewRelEnd = appliedEndSpan?.end ?? finalText.length;
      session.highlightRelStart = hlStart;
      session.highlightRelEnd = hlEnd;

      this.logDebug(
        'previewStep',
        `idx=${optionIndex}/${session.options.length} kind=${opt.kind} raw=${opt.raw} nextCaret=${nextCaret} hl=${hlStart}..${hlEnd}`
      );
      this.reselectBar.updateSelection(optionIndex);
      this.repositionReselectDrum(session.clause.element);
    }
  }

  /**
   * Auto-confirm the currently previewed candidate:
   * locks the chosen segment permanently against Layer 2 overwrites, removes its uncertain underline,
   * commits the active clause so subsequent typing never re-decodes or overwrites the user's choice,
   * and schedules debounced final-state self-learning for the edited clause (only remembering the
   * user's LAST edit after auto-segmentation, and demoting any low-count accidental user words).
   */
  /** Dismiss a passively auto-opened preview session without committing activeClause or clearing lastZhSyllableLandedAt. */
  private dismissPassivePreviewSession(): void {
    this.previewSession = null;
    this.reselectBar.hide();
    this.logDebug('previewDismiss', 'passive-backspace');
  }

  private confirmPreviewSession(): void {
    this.lastZhSyllableLandedAt = 0;
    this.pendingMouseClickPopup = null;
    const session = this.previewSession;
    this.previewSession = null;
    this.reselectBar.hide();

    if (!session) return;

    const opt = session.options[session.previewIndex];
    if (session.dirty && opt) {
      this.captureInitialLearningState(session.clause, session.baseSegments);
      this.captureInitialCorrectionState(
        session.clause,
        session.baseSegments,
        session.baseAiOverrides ?? session.clause.aiOverrides
      );

      const appliedCount = Math.max(1, session.appliedChosenCount ?? 1);
      const sliceEnd = Math.min(session.clause.segments.length, opt.startSegIndex + appliedCount);
      const lockedEntries: Array<{ seg: DecodedSegment; segIdx: number }> = [];
      for (let idx = opt.startSegIndex; idx < sliceEnd; idx++) {
        const seg = session.clause.segments[idx];
        if (!seg) continue;
        const segPinCount = seg.pinnedChars ? Object.keys(seg.pinnedChars).length : 0;
        const onlyPartialPins =
          seg.lang === 'zh' && segPinCount > 0 && segPinCount < [...seg.text].length;
        if (onlyPartialPins) {
          seg.userLocked = false;
          seg.uncertain = false;
          seg.aiResolved = false;
          seg.aiPass2Verified = false;
          seg.aiConfidence = undefined;
          seg.aiHadRightContext = undefined;
          seg.aiRightContextLen = undefined;
          lockedEntries.push({ seg, segIdx: idx });
        } else if (appliedCount === 1 || seg.userLocked) {
          seg.userLocked = true;
          seg.uncertain = false;
          lockedEntries.push({ seg, segIdx: idx });
        } else {
          seg.aiResolved = false;
          seg.aiPass2Verified = false;
          seg.aiConfidence = undefined;
          seg.aiHadRightContext = undefined;
          seg.aiRightContextLen = undefined;
          seg.uncertain = false;
        }
      }

      if (lockedEntries.length > 0) {
        const rebuiltTokens = rebuildTokensFromSegments(session.clause.segments);
        if (session.clause.trailingSpace) {
          rebuiltTokens.push({ kind: 'space', raw: ' ' });
        }
        session.clause.tokens = rebuiltTokens;
        for (const { seg, segIdx } of lockedEntries) {
          session.clause.lockedChoices.set(`${segIdx}:${seg.raw}`, seg.text);
        }
        const ranges = computeSegmentStreamRanges(session.clause.tokens, session.clause.segments);
        const firstRange = ranges?.[opt.startSegIndex];
        const lastRange = ranges?.[sliceEnd - 1];
        if (firstRange && lastRange && session.clause.aiOverrides.length > 0) {
          session.clause.aiOverrides = removeOverlappingAiOverrides(
            session.clause.aiOverrides,
            firstRange.rawStart,
            lastRange.rawEnd
          );
        }
        session.clause.revision += 1; // Drop any in-flight stale Layer 2 rescore for this clause
        this.scheduleClauseLearningFlush(session.clause);
      }

      this.pendingPatches.delete(session.clause);
      this.recordClauseInHistory(session.clause);

      // CRITICAL: Commit the active clause immediately after a manual candidate confirmation so
      // subsequent keystrokes open a fresh clause at the caret instead of appending to `clause.tokens`
      // and re-decoding/overwriting the user's chosen text (e.g. chosen "UI" reverting back to "是").
      if (this.activeClause === session.clause) {
        if (this.rescoreTimer !== null) {
          clearTimeout(this.rescoreTimer);
          this.rescoreTimer = null;
        }
        this.activeClause = null;
        this.activeClauseJustTyped = false;
        this.pendingEnglishSwitch = null;
      }

      if (isGoogleDocsInputElement(session.clause.element)) {
        googleDocsAdapter.commitComposition(session.clause.element);
      }

      this.lastConfirmAt = Date.now();
      const postPos = this.editorAdapter.getTextAndCaret(session.clause.element);
      this.logDebug(
        'previewConfirm',
        `dirty=true kind=${opt.kind} raw=${opt.raw} caret=${postPos?.caretOffset ?? -1}`
      );
      this.updateHighlightsForElement(session.clause.element);
      const primaryChosen = lockedEntries[0]?.seg ?? session.clause.segments[opt.startSegIndex];
      if (primaryChosen?.lang !== 'punct') {
        const changedIds = new Set<string>(lockedEntries.map((e) => e.seg.id));
        this.scheduleBoundedFollowUpPass2(session.clause, changedIds, true);
        this.propagateAdjacentSentenceClauses(session.clause, { fromUserEdit: true });
      }
    } else {
      this.logDebug('previewConfirm', 'dirty=false');
    }
  }

  private shouldReconcileMidSentenceClause(
    clause: ActiveClause,
    blockText: string
  ): boolean {
    if (clause.ghostKey || clause.renderedLength === 0) return false;
    if (!clause.segments.some((s) => s.lang === 'zh')) return false;
    const norm = blockText.replace(/\u00A0/g, ' ');
    const clauseEnd = clause.anchorOffset + clause.renderedLength;
    if (clause.anchorOffset < 0 || clauseEnd > norm.length) return false;
    const afterText = norm.slice(clauseEnd);
    const sameLineAfter = afterText.split('\n')[0] ?? '';
    const sameSentenceAfter = sameLineAfter.split(/[.。!！?？]/)[0] ?? '';
    if (!/[\u4e00-\u9fff]/.test(sameSentenceAfter)) return false;

    const hasAdjacentLeftCjk =
      clause.anchorOffset > 0 && /[\u4e00-\u9fff]/.test(norm[clause.anchorOffset - 1]);
    const hasAdjacentRightCjk =
      clauseEnd < norm.length && /[\u4e00-\u9fff]/.test(norm[clauseEnd]);
    return hasAdjacentLeftCjk || hasAdjacentRightCjk;
  }

  private scheduleCollapsedDeleteReconcile(
    host: HTMLElement,
    key: 'Backspace' | 'Delete',
    prePos: TextAndCaret,
    preBlock: HTMLElement | null
  ): void {
    const existingCleanup = this.collapsedDeleteReconcilers.get(host);
    if (existingCleanup) existingCleanup();

    const expectedEditSeq = this.hostEditSeq.get(host) ?? 0;
    const beforeBlockText = prePos.text.replace(/\u00A0/g, ' ');
    const beforeCaret = prePos.caretOffset;
    const expectedDelStart =
      key === 'Backspace' ? Math.max(0, beforeCaret - 1) : beforeCaret;
    let reconciled = false;
    let cancelled = false;
    let fallbackTimer: ReturnType<typeof setTimeout> | null = null;
    let inputAttached = false;

    const isStale = (): boolean =>
      reconciled ||
      cancelled ||
      !this.mounted ||
      !host.isConnected ||
      (this.hostEditSeq.get(host) ?? 0) !== expectedEditSeq;

    const cleanup = (): void => {
      cancelled = true;
      if (inputAttached) {
        inputAttached = false;
        host.removeEventListener('input', onHostInput, true);
      }
      if (fallbackTimer !== null) {
        clearTimeout(fallbackTimer);
        this.followUpTimers.delete(fallbackTimer);
        fallbackTimer = null;
      }
      if (this.collapsedDeleteReconcilers.get(host) === cleanup) {
        this.collapsedDeleteReconcilers.delete(host);
      }
    };

    const runPostDelete = (): boolean => {
      if (reconciled) return true;
      if (isStale()) {
        cleanup();
        return true;
      }
      const liveBlock =
        preBlock && preBlock.isConnected
          ? preBlock
          : this.editorAdapter.getActiveBlock(host);
      const afterPos = this.editorAdapter.getTextAndCaret(host);
      const afterBlockRaw =
        afterPos && (this.editorAdapter.getActiveBlock(host) ?? null) === liveBlock
          ? afterPos.text
          : liveBlock
            ? this.editorAdapter.getBlockText(host, liveBlock)
            : afterPos?.text ?? null;
      if (afterBlockRaw === null) return false;
      const afterBlockText = afterBlockRaw.replace(/\u00A0/g, ' ');
      if (afterBlockText === beforeBlockText) {
        return false;
      }
      reconciled = true;
      const shrink = beforeBlockText.length - afterBlockText.length;
      if (shrink <= 0) {
        cleanup();
        return true;
      }

      const afterCaret = afterPos?.caretOffset ?? expectedDelStart;
      const delStart =
        key === 'Backspace'
          ? Math.max(0, Math.min(afterCaret, beforeCaret - shrink))
          : Math.max(0, Math.min(afterCaret, beforeCaret));
      const delEnd = delStart + shrink;

      const hist = this.clauseHistory.get(host) ?? [];
      const overlapped: ActiveClause[] = [];
      const toRemove = new Set<ActiveClause>();
      const origAnchors = new Map<ActiveClause, number>();
      for (const c of hist) {
        if ((c.blockElement ?? null) !== liveBlock) continue;
        const cStart = c.anchorOffset;
        const cEnd = c.anchorOffset + c.renderedLength;
        if (cEnd > delStart && cStart < delEnd) {
          overlapped.push(c);
          toRemove.add(c);
        } else if (cStart >= delEnd) {
          origAnchors.set(c, cStart);
          c.anchorOffset = Math.max(0, cStart - shrink);
        }
      }

      for (const c of hist) {
        if (toRemove.has(c)) continue;
        if ((c.blockElement ?? null) !== liveBlock) continue;
        if (!this.ensureClauseSyncedWithDom(c, afterBlockText, false)) {
          const preShiftAnchor = origAnchors.get(c);
          if (preShiftAnchor !== undefined) {
            c.anchorOffset = preShiftAnchor;
          }
          overlapped.push(c);
          toRemove.add(c);
        }
      }

      this.saveAndShiftSurvivingPins(
        host,
        liveBlock,
        delStart,
        delEnd,
        -shrink,
        overlapped
      );
      if (toRemove.size > 0) {
        for (const c of toRemove) {
          this.pruneTrackedClause(c);
        }
        const nextHist = hist.filter((c) => !toRemove.has(c));
        if (nextHist.length > 0) {
          this.clauseHistory.set(host, nextHist);
        } else {
          this.clauseHistory.delete(host);
        }
      }
      this.updateHighlightsForElement(host);

      const deletedText = beforeBlockText.slice(delStart, delEnd);
      const deletedHadCjk = /[\u4e00-\u9fff]/.test(deletedText);
      this.scheduleDebouncedMidSentenceDeleteWindow(
        host,
        liveBlock,
        afterCaret,
        expectedEditSeq,
        deletedHadCjk || overlapped.some((c) => this.isChineseBearingClause(c))
      );
      cleanup();
      return true;
    };

    const onHostInput = (): void => {
      if (inputAttached) {
        inputAttached = false;
        host.removeEventListener('input', onHostInput, true);
      }
      if (!isStale()) {
        runPostDelete();
      } else {
        cleanup();
      }
    };

    inputAttached = true;
    host.addEventListener('input', onHostInput, true);
    this.collapsedDeleteReconcilers.set(host, cleanup);

    if (typeof queueMicrotask === 'function') {
      queueMicrotask(() => {
        if (!isStale() && runPostDelete()) {
          cleanup();
        }
      });
    }
    fallbackTimer = setTimeout(() => {
      if (fallbackTimer !== null) {
        this.followUpTimers.delete(fallbackTimer);
        fallbackTimer = null;
      }
      if (!isStale()) {
        runPostDelete();
      }
      cleanup();
    }, 0);
    this.followUpTimers.add(fallbackTimer);
  }

  private scheduleDebouncedMidSentenceDeleteWindow(
    host: HTMLElement,
    block: HTMLElement | null,
    caretOffset: number,
    expectedEditSeq: number,
    deletedHadCjk: boolean
  ): void {
    const prevTimer = this.midSentenceDeleteTimers.get(host);
    if (prevTimer !== undefined) {
      clearTimeout(prevTimer);
      this.midSentenceDeleteTimers.delete(host);
    }

    const debounceMs = Math.max(40, Math.min(180, this.settings.rescoreDelayMs));
    const timer = setTimeout(() => {
      if (this.midSentenceDeleteTimers.get(host) === timer) {
        this.midSentenceDeleteTimers.delete(host);
      }
      if (!this.mounted || !host.isConnected) return;
      if ((this.hostEditSeq.get(host) ?? 0) !== expectedEditSeq) return;
      if (this.activeClause?.element === host || this.previewSession) return;
      const pos = this.editorAdapter.getTextAndCaret(host);
      if (!pos) return;
      const activeBlock =
        block && block.isConnected ? block : this.editorAdapter.getActiveBlock(host);
      const rawBlockText =
        (this.editorAdapter.getActiveBlock(host) ?? null) === activeBlock
          ? pos.text
          : activeBlock
            ? this.editorAdapter.getBlockText(host, activeBlock)
            : pos.text;
      if (!rawBlockText) return;
      this.reconcileDeletedMidSentenceWindow(
        host,
        activeBlock,
        rawBlockText.replace(/\u00A0/g, ' '),
        pos.caretOffset ?? caretOffset,
        deletedHadCjk
      );
    }, debounceMs);
    this.midSentenceDeleteTimers.set(host, timer);
  }

  private reconcileDeletedMidSentenceWindow(
    host: HTMLElement,
    block: HTMLElement | null,
    blockText: string,
    caretOffset: number,
    deletedHadCjk: boolean
  ): void {
    if (!blockText) return;
    const safeCaret = Math.max(0, Math.min(caretOffset, blockText.length));
    const afterLine = (blockText.slice(safeCaret).split('\n')[0] ?? '').split(/[.。!！?？]/)[0] ?? '';
    const hasCjkAfter =
      safeCaret < blockText.length && /[\u4e00-\u9fff]/.test(blockText[safeCaret]);
    const hasCjkBefore =
      safeCaret > 0 && /[\u4e00-\u9fff]/.test(blockText[safeCaret - 1]);
    if (!hasCjkAfter && !hasCjkBefore) return;
    if (!deletedHadCjk && !/[\u4e00-\u9fff]/.test(afterLine)) return;

    const synth = this.decoder.synthesizeClauseFromDom(blockText, safeCaret, {
      preferRight: hasCjkAfter,
      maxWindowChars: 20,
    });
    if (!synth || synth.segments.length === 0 || !synth.segments.some((s) => s.lang === 'zh')) {
      return;
    }

    const winStart = synth.anchorOffset;
    const winEnd = winStart + synth.renderedText.length;
    const hist = this.clauseHistory.get(host) ?? [];
    const exactMatch = hist.find(
      (c) =>
        (c.blockElement ?? null) === block &&
        c.anchorOffset === winStart &&
        c.renderedLength === synth.renderedText.length &&
        this.ensureClauseSyncedWithDom(c, blockText, false)
    );
    if (exactMatch) {
      if (!deletedHadCjk && !/[\u4e00-\u9fff]/.test(afterLine)) return;
      for (const seg of exactMatch.segments) {
        if (!seg.userLocked && seg.lang !== 'punct' && seg.lang !== 'raw') {
          seg.aiResolved = false;
          seg.aiPass2Verified = false;
          seg.aiConfidence = undefined;
          seg.aiHadRightContext = undefined;
          seg.aiRightContextLen = undefined;
        }
      }
      exactMatch.stabilizedAtRevision = undefined;
      if (this.clauseHasLayer2Targets(exactMatch, blockText.slice(winEnd, winEnd + 160))) {
        const nextRev = ++exactMatch.revision;
        const hasSpanCands =
          this.decoder.buildChineseSpanCandidates(exactMatch.segments, undefined, {
            allowSingleDictPhrase: true,
          }).length > 0;
        this.enqueueLayer2Rescore(
          exactMatch,
          nextRev,
          !hasSpanCands,
          false,
          false,
          true
        );
      }
      return;
    }

    const pins = this.collectAllBlockUserPins(host, block, blockText);
    const typedReadings = this.collectAllBlockTypedReadings(host, block, blockText);
    const mergedSegs = applySurvivingPinsToSynthesizedSegments(
      synth.segments,
      synth.spans,
      winStart,
      pins,
      this.decoder,
      this.decoder.getLexiconData(),
      (baseId, idx) => `${baseId}_p${idx}_${++this.nextClauseSeq}`,
      typedReadings
    );
    const rendered = renderSegmentsWithSpans(mergedSegs, this.settings.autoSpaceCjkLatin);
    if (rendered.text !== synth.renderedText) return;

    // Replace any overlapping CJK fragments inside [winStart..winEnd) cleanly
    const prunedContained: ActiveClause[] = [];
    for (const c of hist) {
      if ((c.blockElement ?? null) !== block) continue;
      const cStart = c.anchorOffset;
      const cEnd = c.anchorOffset + c.renderedLength;
      if (cEnd > winStart && cStart < winEnd) {
        this.recordSurvivingClausePins(host, block, c);
        this.pruneTrackedClause(c);
        prunedContained.push(c);
      }
    }
    if (prunedContained.length > 0) {
      const nextHist = hist.filter((c) => !prunedContained.includes(c));
      if (nextHist.length > 0) {
        this.clauseHistory.set(host, nextHist);
      } else {
        this.clauseHistory.delete(host);
      }
    }

    const reconciledClause: ActiveClause = {
      id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
      element: host,
      blockElement: block,
      anchorOffset: winStart,
      renderedLength: rendered.text.length,
      renderedText: rendered.text,
      trailingSpace: false,
      tokens: rebuildTokensFromSegments(mergedSegs),
      segments: mergedSegs,
      spans: rendered.spans,
      lockedChoices: new Map(),
      ghostKey: '',
      revision: 0,
      aiOverrides: [],
      lastKeystrokeAt: Date.now(),
    };
    this.recordClauseInHistory(reconciledClause);

    const leftProbe = blockText.slice(Math.max(0, winStart - 220), winStart).replace(/\u00A0/g, ' ');
    const trailingProbe = blockText.slice(winEnd, winEnd + 160).split('\n')[0] ?? '';
    const hasUnlockedTarget =
      this.isOpenJevLikelyActive() &&
      (reconciledClause.segments.some((s, sIdx) => {
        if (s.userLocked || s.lang !== 'zh') return false;
        const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
          reconciledClause.segments,
          leftProbe,
          trailingProbe,
          sIdx
        );
        return (
          cleanOptionsForSlot(s, this.settings.pinyinScheme, {
            allowRawAscii: glueLeft || glueRight,
          }).length >= 2
        );
      }) ||
        this.decoder.buildChineseSpanCandidates(reconciledClause.segments, undefined, {
          allowSingleDictPhrase: true,
        }).length > 0);
    if (hasUnlockedTarget || this.clauseHasLayer2Targets(reconciledClause, trailingProbe)) {
      const hasSpanCands =
        this.decoder.buildChineseSpanCandidates(reconciledClause.segments, undefined, {
          allowSingleDictPhrase: true,
        }).length > 0;
      const targetRev = ++reconciledClause.revision;
      this.enqueueLayer2Rescore(
        reconciledClause,
        targetRev,
        !hasSpanCands,
        false,
        false,
        true
      );
    }
  }

  private buildMidSentenceWindowSegments(
    clause: ActiveClause,
    blockText: string
  ): {
    winStart: number;
    winEnd: number;
    leftText: string;
    midText: string;
    rightText: string;
    winSegments: DecodedSegment[];
    midStartIdx: number;
    midEndIdx: number;
  } | null {
    const norm = blockText.replace(/\u00A0/g, ' ');
    const midStart = clause.anchorOffset;
    const midEnd = clause.anchorOffset + clause.renderedLength;
    if (midStart < 0 || midEnd > norm.length) return null;

    const midText = norm.slice(midStart, midEnd);
    const midCharLen = [...midText].length;
    if (midCharLen === 0 || midCharLen >= 20) return null;
    if (clause.trailingSpace) return null;

    const CJK_CHAR_RE = /[\u4e00-\u9fff]/;
    let cjkStart = midStart;
    while (cjkStart > 0 && CJK_CHAR_RE.test(norm[cjkStart - 1])) cjkStart--;
    let cjkEnd = midEnd;
    while (cjkEnd < norm.length && CJK_CHAR_RE.test(norm[cjkEnd])) cjkEnd++;

    const leftAvail = midStart - cjkStart;
    const rightAvail = cjkEnd - midEnd;
    if (leftAvail === 0 && rightAvail === 0) return null;

    const budget = Math.max(0, 20 - midCharLen);
    let takeRight = Math.min(rightAvail, Math.ceil(budget * 0.5));
    let takeLeft = Math.min(leftAvail, budget - takeRight);
    if (takeLeft < budget - takeRight && rightAvail > takeRight) {
      takeRight = Math.min(rightAvail, budget - takeLeft);
    }

    const winStart = midStart - takeLeft;
    const winEnd = midEnd + takeRight;
    const leftText = norm.slice(winStart, midStart);
    const rightText = norm.slice(midEnd, winEnd);
    if (!leftText && !rightText) return null;

    const pins = this.collectAllBlockUserPins(
      clause.element,
      clause.blockElement ?? null,
      norm
    );
    const typedReadings = this.collectAllBlockTypedReadings(
      clause.element,
      clause.blockElement ?? null,
      norm
    );
    const lex = this.decoder.getLexiconData();

    const synthSide = (
      sideText: string,
      sideStartOffset: number,
      preferRight: boolean
    ): DecodedSegment[] | null => {
      if (!sideText) return [];
      const synth = this.decoder.synthesizeClauseFromDom(
        sideText,
        preferRight ? 0 : sideText.length,
        { preferRight, maxWindowChars: [...sideText].length }
      );
      if (!synth || synth.renderedText !== sideText) return null;
      return applySurvivingPinsToSynthesizedSegments(
        synth.segments,
        synth.spans,
        sideStartOffset,
        pins,
        this.decoder,
        lex,
        (baseId, idx) => `${baseId}_ms${idx}_${++this.nextClauseSeq}`,
        typedReadings
      );
    };

    const leftSegs = synthSide(leftText, winStart, false);
    const rightSegs = synthSide(rightText, midEnd, true);
    if (!leftSegs || !rightSegs) return null;

    const midSegs = cloneSegments(clause.segments);
    const combined = [...leftSegs, ...midSegs, ...rightSegs];
    for (let i = 0; i < combined.length; i++) {
      combined[i] = {
        ...combined[i],
        id: `seg-${i}`,
        ...(i === 0 ? {} : { spaceBefore: false }),
      };
    }
    const rendered = renderSegmentsWithSpans(combined, this.settings.autoSpaceCjkLatin);
    if (rendered.text !== norm.slice(winStart, winEnd)) {
      return null;
    }

    return {
      winStart,
      winEnd,
      leftText,
      midText,
      rightText,
      winSegments: combined,
      midStartIdx: leftSegs.length,
      midEndIdx: leftSegs.length + midSegs.length - 1,
    };
  }

  private reconcileCommittedMidSentenceClause(clause: ActiveClause): ActiveClause {
    const pos = this.editorAdapter.getTextAndCaret(clause.element);
    const activeBlock = this.editorAdapter.getActiveBlock(clause.element);
    const blockText =
      (clause.blockElement ?? null) === activeBlock
        ? pos?.text ?? null
        : this.editorAdapter.getBlockText(clause.element, clause.blockElement);
    if (!blockText || !this.shouldReconcileMidSentenceClause(clause, blockText)) {
      return clause;
    }
    const win = this.buildMidSentenceWindowSegments(clause, blockText);
    if (!win) return clause;

    const host = clause.element;
    const block = clause.blockElement ?? null;
    const hist = this.clauseHistory.get(host) ?? [];
    const overlapped: ActiveClause[] = [];
    for (const c of hist) {
      if ((c.blockElement ?? null) !== block) continue;
      const cStart = c.anchorOffset;
      const cEnd = c.anchorOffset + c.renderedLength;
      if (cEnd > win.winStart && cStart < win.winEnd) {
        this.recordSurvivingClausePins(host, block, c);
        this.pruneTrackedClause(c);
        overlapped.push(c);
      }
    }
    if (overlapped.length > 0) {
      const nextHist = hist.filter((c) => !overlapped.includes(c));
      if (nextHist.length > 0) {
        this.clauseHistory.set(host, nextHist);
      } else {
        this.clauseHistory.delete(host);
      }
    }

    const rendered = renderSegmentsWithSpans(win.winSegments, this.settings.autoSpaceCjkLatin);
    const unified: ActiveClause = {
      id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
      element: host,
      blockElement: block,
      anchorOffset: win.winStart,
      renderedLength: rendered.text.length,
      renderedText: rendered.text,
      trailingSpace: false,
      tokens: rebuildTokensFromSegments(win.winSegments),
      segments: win.winSegments,
      spans: rendered.spans,
      lockedChoices: new Map(),
      ghostKey: '',
      revision: 0,
      aiOverrides: [],
      lastKeystrokeAt: Date.now(),
    };
    this.recordClauseInHistory(unified);
    return unified;
  }

  private propagateAdjacentSentenceClauses(
    sourceClause: ActiveClause,
    options: { fromUserEdit: boolean; propagationDepth?: number }
  ): number {
    if (!this.mounted || !this.isOpenJevLikelyActive()) return 0;
    const propDepth = options.propagationDepth ?? 1;
    if (options.fromUserEdit) {
      resetClauseFixedPointState(sourceClause);
    }
    const host = sourceClause.element;
    const hist = this.clauseHistory.get(host);
    if (!hist || hist.length === 0) return 0;

    const currentBlock = this.editorAdapter.getActiveBlock(host);
    const sourceBlock = sourceClause.blockElement ?? null;
    const pos =
      sourceBlock === currentBlock ? this.editorAdapter.getTextAndCaret(host) : null;
    const blockTextRaw =
      pos?.text ?? this.editorAdapter.getBlockText(host, sourceClause.blockElement);
    if (blockTextRaw === null) return 0;
    const blockText = blockTextRaw.replace(/\u00A0/g, ' ');

    const sameBlockSynced: ActiveClause[] = [];
    for (const c of hist) {
      if ((c.blockElement ?? null) !== sourceBlock) continue;
      if (!this.ensureClauseSyncedWithDom(c, blockText, false)) continue;
      sameBlockSynced.push(c);
    }
    if (!sameBlockSynced.includes(sourceClause)) {
      if (!this.ensureClauseSyncedWithDom(sourceClause, blockText, false)) {
        return 0;
      }
      sameBlockSynced.push(sourceClause);
    }
    sameBlockSynced.sort((a, b) => a.anchorOffset - b.anchorOffset);

    const srcIdx = sameBlockSynced.indexOf(sourceClause);
    if (srcIdx < 0) return 0;

    const targets: ActiveClause[] = [];

    const scanSide = (dir: -1 | 1): void => {
      let cur = sourceClause;
      let contentVisited = 0;
      for (
        let i = srcIdx + dir;
        i >= 0 && i < sameBlockSynced.length && contentVisited < 2;
        i += dir
      ) {
        const adj = sameBlockSynced[i];
        const curStart = cur.anchorOffset;
        const curEnd = cur.anchorOffset + cur.renderedLength;
        const adjStart = adj.anchorOffset;
        const adjEnd = adj.anchorOffset + adj.renderedLength;

        if (dir === -1) {
          if (adjEnd > curStart) continue;
          const gap = blockText.slice(adjEnd, curStart);
          if (SENTENCE_STOP_RE.test(gap) || SENTENCE_STOP_RE.test(adj.renderedText)) {
            break;
          }
        } else {
          if (adjStart < curEnd) continue;
          const gap = blockText.slice(curEnd, adjStart);
          if (SENTENCE_STOP_RE.test(gap)) {
            break;
          }
        }

        cur = adj;
        const isOnlyPunct = adj.segments.every((s) => s.lang === 'punct' || !s.text.trim());
        if (dir === 1 && SENTENCE_STOP_RE.test(adj.renderedText)) {
          if (!isOnlyPunct && adj !== this.activeClause) {
            targets.push(adj);
          }
          break;
        }
        if (isOnlyPunct) continue;

        contentVisited += 1;
        if (adj !== this.activeClause) {
          targets.push(adj);
        }
      }
    };

    scanSide(-1);
    scanSide(1);

    let scheduled = 0;
    const delay = Math.min(25, this.settings.rescoreDelayMs);
    for (const adj of targets) {
      if (this.previewSession?.clause === adj) continue;

      const srcEnd = sourceClause.anchorOffset + sourceClause.renderedLength;
      const adjEnd = adj.anchorOffset + adj.renderedLength;
      const isUpstream = adjEnd <= sourceClause.anchorOffset;
      const charGap = isUpstream
        ? sourceClause.anchorOffset - adjEnd
        : Math.max(0, adj.anchorOffset - srcEnd);
      if (!options.fromUserEdit && isUpstream && charGap >= 24) {
        continue;
      }

      const queuedIdx = this.rescoreJobQueue.findIndex((j) => j.clause === adj);
      const hasActiveTimer = Boolean(
        adj.commitRescorePending || (adj === this.activeClause && this.rescoreTimer !== null)
      );
      const isCurrentInQueue = this.rescoreQueueCurrentClause === adj;
      if (!options.fromUserEdit) {
        if (hasActiveTimer || queuedIdx >= 0 || isCurrentInQueue) {
          continue;
        }
        const preCtx = this.getClauseBlockDecodeContext(adj, blockText);
        const preSig = buildEvalContextSig(preCtx.leftContext, adj.renderedText, preCtx.trailingContext);
        if (adj.lastEvaluatedContextSig === preSig || adj.seenPropagationSigs?.has(preSig)) {
          continue;
        }
      } else {
        resetClauseFixedPointState(adj);
      }

      const ranges = computeSegmentStreamRanges(adj.tokens, adj.segments);
      let hasEligible = false;
      const preservedIndices = new Set<number>();
      const prevMeta = adj.segments.map((seg) => ({
        pinnedChars: seg.pinnedChars,
        aiResolved: seg.aiResolved,
        aiPass2Verified: seg.aiPass2Verified,
        aiConfidence: seg.aiConfidence,
        aiHadRightContext: seg.aiHadRightContext,
        aiRightContextLen: seg.aiRightContextLen,
      }));
      const adjCtx = this.getClauseBlockDecodeContext(adj, blockText);
      for (let i = 0; i < adj.segments.length; i++) {
        const seg = adj.segments[i];
        if (seg.userLocked || seg.lang === 'punct' || seg.lang === 'raw') continue;
        if (seg.synthesizedFromDom) {
          seg.pinnedChars = undefined;
        }
        if (options.fromUserEdit) {
          seg.aiResolved = false;
        }
        const preserveHighConf =
          !options.fromUserEdit &&
          seg.aiPass2Verified === true &&
          (seg.aiConfidence ?? 0) >= 0.95 &&
          !seg.uncertain &&
          !isBilingualHomographRaw(seg.raw, this.settings.pinyinScheme) &&
          ((seg.isDictPhrase === true && [...seg.text].length >= 2) || charGap > 12);
        if (preserveHighConf) {
          preservedIndices.add(i);
          continue;
        }
        seg.aiPass2Verified = false;
        seg.aiConfidence = undefined;
        seg.aiHadRightContext = undefined;
        seg.aiRightContextLen = undefined;
        const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
          adj.segments,
          adjCtx.leftContext,
          adjCtx.trailingContext,
          i
        );
        if (
          cleanOptionsForSlot(seg, this.settings.pinyinScheme, {
            allowRawAscii: glueLeft || glueRight,
          }).length >= 2 &&
          (seg.lang === 'zh' ||
            seg.uncertain ||
            isBilingualHomographRaw(seg.raw, this.settings.pinyinScheme))
        ) {
          hasEligible = true;
        }
      }

      const skipSettledSpan =
        !options.fromUserEdit && adj.spanBoundariesSettledText === adj.renderedText;
      const spanCands = skipSettledSpan
        ? []
        : this.decoder.buildChineseSpanCandidates(adj.segments, undefined, {
            allowSingleDictPhrase: true,
          });
      if (!hasEligible && spanCands.length === 0) {
        for (let i = 0; i < adj.segments.length; i++) {
          const seg = adj.segments[i];
          const prev = prevMeta[i];
          seg.pinnedChars = prev.pinnedChars;
          seg.aiResolved = prev.aiResolved;
          seg.aiPass2Verified = prev.aiPass2Verified;
          seg.aiConfidence = prev.aiConfidence;
          seg.aiHadRightContext = prev.aiHadRightContext;
          seg.aiRightContextLen = prev.aiRightContextLen;
        }
        continue;
      }

      for (let i = 0; i < adj.segments.length; i++) {
        if (preservedIndices.has(i)) continue;
        const r = ranges?.[i];
        if (!r) continue;
        for (const ov of adj.aiOverrides) {
          if (ov.rawStart < r.rawEnd && ov.rawEnd > r.rawStart) {
            ov.pass2Verified = false;
            ov.hadRightContext = false;
            ov.rightContextLen = undefined;
          }
        }
      }

      const hasSpanCands = spanCands.length > 0;
      const autoPropMaxIter = !options.fromUserEdit ? (propDepth >= 2 ? 1 : 2) : undefined;
      if (options.fromUserEdit && queuedIdx >= 0) {
        this.rescoreJobQueue[queuedIdx] = {
          ...this.rescoreJobQueue[queuedIdx],
          skipSpanResegment: !hasSpanCands,
          allowFollowUp: false,
          stabilizeCleanBase: false,
          forceStabilizeMode: true,
          propagationDepth: propDepth,
          ...(autoPropMaxIter !== undefined ? { maxIterations: autoPropMaxIter } : {}),
        };
        adj.stabilizedAtRevision = undefined;
        scheduled += 1;
        continue;
      }

      if (adj === this.activeClause && this.rescoreTimer !== null) {
        clearTimeout(this.rescoreTimer);
        this.rescoreTimer = null;
      }
      adj.commitRescorePending = false;
      adj.stabilizedAtRevision = undefined;
      const targetRev = ++adj.revision;
      adj.followUpGen = (adj.followUpGen ?? 0) + 1;
      const followUpGen = adj.followUpGen;
      scheduled += 1;

      const attempt = (waitMs: number, remainingDefers: number): void => {
        const timer = setTimeout(() => {
          this.followUpTimers.delete(timer);
          if (!this.mounted || !this.isClauseTracked(adj)) return;
          if (adj.revision !== targetRev || adj.followUpGen !== followUpGen) return;
          if (this.previewSession?.clause === adj) return;
          const typingCheck = this.shouldDeferPatchForTyping(adj, Date.now());
          if (typingCheck.defer && remainingDefers > 0) {
            attempt(Math.max(10, typingCheck.waitMs + 10), remainingDefers - 1);
            return;
          }
          this.enqueueLayer2Rescore(
            adj,
            targetRev,
            !hasSpanCands,
            false,
            false,
            true,
            propDepth,
            autoPropMaxIter
          );
        }, Math.max(5, waitMs));
        this.followUpTimers.add(timer);
      };
      attempt(delay, 5);
    }

    return scheduled;
  }

  /**
   * Re-decode and patch a mid-sentence active clause together with up to 20 chars of
   * surrounding same-sentence CJK context when paused mid-sentence.
   */
  private async tryExecuteMidSentenceActiveRescore(
    clause: ActiveClause,
    targetRevision: number,
    blockText: string
  ): Promise<boolean> {
    const win = this.buildMidSentenceWindowSegments(clause, blockText);
    if (!win) return false;

    const normBlock = blockText.replace(/\u00A0/g, ' ');
    const leftContext = normBlock.slice(Math.max(0, win.winStart - 220), win.winStart);
    const afterWinRaw = normBlock.slice(win.winEnd, win.winEnd + 160);
    const nlIdx = afterWinRaw.indexOf('\n');
    const sameLineAfter = nlIdx >= 0 ? afterWinRaw.slice(0, nlIdx) : afterWinRaw;
    const trailingContext = sameLineAfter.trim().length > 0 ? sameLineAfter : '';

    const openjevLikelyActive = this.isOpenJevLikelyActive();
    const spanCandidates = openjevLikelyActive
      ? this.decoder.buildChineseSpanCandidates(win.winSegments, undefined, {
          allowSingleDictPhrase: true,
        })
      : undefined;

    const req: RescoreRequest = {
      requestId: `req_${Date.now()}_${targetRevision}`,
      ...(clause.id ? { clauseId: clause.id } : {}),
      pageSummary: this.hotwords.pageSummary,
      domainKind: this.hotwords.domainKind,
      leftContext,
      ...(trailingContext ? { trailingContext } : {}),
      ...(this.hotwords.recentContext ? { recentContext: this.hotwords.recentContext } : {}),
      ...(this.hotwords.topHotwords && this.hotwords.topHotwords.length > 0
        ? { hotwords: this.hotwords.topHotwords }
        : {}),
      segments: win.winSegments.map((s) => ({
        id: s.id,
        raw: s.raw,
        text: s.text,
        alternatives: s.alternatives,
        uncertain: s.uncertain,
        userLocked: s.userLocked,
        lang: s.lang,
        spaceBefore: s.spaceBefore,
        ...(s.aiResolved !== undefined ? { aiResolved: s.aiResolved } : {}),
        ...(s.aiConfidence !== undefined ? { aiConfidence: s.aiConfidence } : {}),
        ...(s.aiHadRightContext !== undefined
          ? { aiHadRightContext: s.aiHadRightContext }
          : {}),
        ...(s.aiRightContextLen !== undefined
          ? { aiRightContextLen: s.aiRightContextLen }
          : {}),
        ...(s.aiPass2Verified !== undefined ? { aiPass2Verified: s.aiPass2Verified } : {}),
        ...(s.isDictPhrase !== undefined ? { isDictPhrase: s.isDictPhrase } : {}),
        ...(s.dictPhrases && s.dictPhrases.length > 0 ? { dictPhrases: s.dictPhrases } : {}),
        ...(s.isOneDrop ? { isOneDrop: true } : {}),
        ...(s.canonicalRaw ? { canonicalRaw: s.canonicalRaw } : {}),
      })),
      ...(spanCandidates && spanCandidates.length > 0 ? { spanCandidates } : {}),
      ...(openjevLikelyActive ? { stabilizeMode: true } : {}),
      settings: {
        aiBackend: this.settings.aiBackend,
        openjevUrl: this.settings.openjevUrl,
        openjevModel: this.settings.openjevModel,
        openjevMinConfidence: this.settings.openjevMinConfidence,
        ollamaUrl: this.settings.ollamaUrl,
        ollamaModel: this.settings.ollamaModel,
        pinyinScheme: this.settings.pinyinScheme,
      },
    };

    const res = await this.dispatchRescoreRequest(req, clause, targetRevision);
    if (!res || res.aborted || !this.mounted || !this.isClauseTracked(clause)) return true;
    this.lastBackendUsed = res.backendUsed;
    this.lastLatencyMs = res.latencyMs;
    if (clause.revision !== targetRevision || this.previewSession?.clause === clause) return true;

    const applyWinResult = (): boolean => {
      if (!this.mounted || !this.isClauseTracked(clause)) return true;
      if (clause.revision !== targetRevision || this.previewSession?.clause === clause) {
        return true;
      }
      const typing = this.shouldDeferPatchForTyping(clause, Date.now());
      if (typing.defer) return false;

      const curBlock = this.editorAdapter.getActiveBlock(clause.element);
      const inBlock = (clause.blockElement ?? null) === curBlock;
      const curPos = inBlock ? this.editorAdapter.getTextAndCaret(clause.element) : null;
      const curBlockTextRaw =
        curPos?.text ?? this.editorAdapter.getBlockText(clause.element, clause.blockElement);
      if (curBlockTextRaw === null) return true;
      const curBlockText = curBlockTextRaw.replace(/\u00A0/g, ' ');
      const expectedWin = `${win.leftText}${win.midText}${win.rightText}`;
      if (curBlockText.slice(win.winStart, win.winEnd) !== expectedWin) {
        return true;
      }

      const nextWinSegs = cloneSegments(win.winSegments);
      let winChanged = false;
      let boundaryMerged = false;
      let mergedRightBoundary = false;
      let nextMidStartIdx = win.midStartIdx;
      let nextMidEndIdx = win.midEndIdx;
      let appliedSpanCount = 0;

      if (res.spanPatches && res.spanPatches.length > 0) {
        const sortedSpans = [...res.spanPatches].sort(
          (a, b) => b.startSegIndex - a.startSegIndex
        );
        let lastTouchedStart = Infinity;
        for (const sp of sortedSpans) {
          if (
            sp.startSegIndex < 0 ||
            sp.endSegIndex >= nextWinSegs.length ||
            sp.startSegIndex > sp.endSegIndex ||
            sp.endSegIndex >= lastTouchedStart
          ) {
            continue;
          }
          let locked = false;
          let origRaw = '';
          let origText = '';
          for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
            const ws = nextWinSegs[k];
            if (ws.userLocked || (!ws.synthesizedFromDom && ws.pinnedChars && Object.keys(ws.pinnedChars).length > 0)) {
              locked = true;
              break;
            }
            origRaw += ws.raw;
            origText += ws.text;
          }
          if (locked || !sp.newText || sp.newText === origText) continue;

          const crossesLeftMid =
            sp.startSegIndex < nextMidStartIdx && sp.endSegIndex >= nextMidStartIdx;
          const crossesMidRight =
            sp.startSegIndex <= nextMidEndIdx && sp.endSegIndex > nextMidEndIdx;
          if (crossesLeftMid || crossesMidRight) {
            boundaryMerged = true;
            if (crossesMidRight) mergedRightBoundary = true;
          }

          const validBreakdown =
            Array.isArray(sp.newSegments) &&
            sp.newSegments.length > 0 &&
            sp.newSegments.map((s) => s.text).join('') === sp.newText &&
            sp.newSegments.map((s) => s.raw).join('').toLowerCase() === origRaw.toLowerCase();
          const rawItems: SpanSegmentBreakdownItem[] = validBreakdown
            ? sp.newSegments!
            : [{ raw: origRaw, text: sp.newText }];
          const items = normalizeSpanPatchItems(
            rawItems,
            this.decoder.getShuangpinAdapter().usesSemicolon
          );
          const outerLeftSeg = sp.startSegIndex > 0 ? nextWinSegs[sp.startSegIndex - 1] : undefined;
          const outerRightSeg =
            sp.endSegIndex + 1 < nextWinSegs.length ? nextWinSegs[sp.endSegIndex + 1] : undefined;
          const firstSpaceBefore = nextWinSegs[sp.startSegIndex].spaceBefore;
          const replacementSegs: DecodedSegment[] = items.map((item, idx) => {
            const leftNeighbor =
              idx > 0 ? items[idx - 1] : outerLeftSeg?.lang === 'zh' ? outerLeftSeg : undefined;
            const rightNeighbor =
              idx + 1 < items.length
                ? items[idx + 1]
                : outerRightSeg?.lang === 'zh'
                  ? outerRightSeg
                  : undefined;
            const seg = this.decoder.buildDecodedSegmentFromRawText(
              `seg-mid-${sp.startSegIndex}-${idx}`,
              item.raw,
              item.text,
              idx === 0 ? firstSpaceBefore : false,
              {
                preferredAlts: item.alternatives ?? (items.length === 1 ? [origText] : undefined),
                leftRaw: leftNeighbor?.canonicalRaw ?? leftNeighbor?.raw,
                leftText: leftNeighbor?.text,
                rightRaw: rightNeighbor?.canonicalRaw ?? rightNeighbor?.raw,
                rightText: rightNeighbor?.text,
                canonicalRaw: item.canonicalRaw,
                isOneDrop: item.isOneDrop,
              }
            );
            seg.aiResolved = true;
            seg.aiPass2Verified = false;
            seg.aiConfidence = sp.confidence ?? 0.9;
            seg.uncertain = false;
            return seg;
          });

          const oldSpanLen = sp.endSegIndex - sp.startSegIndex + 1;
          const idxDelta = replacementSegs.length - oldSpanLen;
          nextWinSegs.splice(sp.startSegIndex, oldSpanLen, ...replacementSegs);

          if (sp.endSegIndex < nextMidStartIdx) {
            nextMidStartIdx += idxDelta;
            nextMidEndIdx += idxDelta;
          } else if (sp.startSegIndex >= nextMidStartIdx && sp.endSegIndex <= nextMidEndIdx) {
            nextMidEndIdx += idxDelta;
          } else if (crossesLeftMid && sp.endSegIndex <= nextMidEndIdx) {
            nextMidStartIdx = sp.startSegIndex;
            nextMidEndIdx += idxDelta;
          } else if (crossesMidRight && sp.startSegIndex >= nextMidStartIdx) {
            nextMidEndIdx = sp.startSegIndex + replacementSegs.length - 1;
          } else if (sp.startSegIndex < nextMidStartIdx && sp.endSegIndex > nextMidEndIdx) {
            nextMidStartIdx = sp.startSegIndex;
            nextMidEndIdx = sp.startSegIndex + replacementSegs.length - 1;
          }

          lastTouchedStart = sp.startSegIndex;
          appliedSpanCount++;
          winChanged = true;
        }
        if (winChanged) {
          for (let i = 0; i < nextWinSegs.length; i++) {
            nextWinSegs[i].id = `seg-${i}`;
          }
        }
      }

      const pass2SegsAligned =
        !res.pass2Chained || !res.spanPatches || res.spanPatches.length === 0
          ? true
          : appliedSpanCount === res.spanPatches.length;

      if (pass2SegsAligned && (!winChanged || res.pass2Chained)) {
        for (const p of res.patches) {
          const segIdx = nextWinSegs.findIndex((s) => s.id === p.segmentId);
          const ws = segIdx >= 0 ? nextWinSegs[segIdx] : undefined;
          if (!ws || ws.userLocked) continue;
          if (!ws.synthesizedFromDom && ws.pinnedChars && Object.keys(ws.pinnedChars).length > 0) {
            continue;
          }
          if (!ws.alternatives.includes(p.newText) || ws.text === p.newText) continue;
          const nextWsLang: DecodedSegment['lang'] =
            ws.lang === 'punct' ? 'punct' : /^[\x00-\x7F]+$/.test(p.newText) ? 'en' : 'zh';
          ws.text = p.newText;
          ws.lang = nextWsLang;
          if (nextWsLang !== 'zh') {
            ws.isOneDrop = undefined;
            ws.canonicalRaw = undefined;
            ws.oneDropWindow = undefined;
            ws.isDictPhrase = undefined;
            ws.dictPhrases = undefined;
          }
          ws.selectedIndex = ws.alternatives.indexOf(p.newText);
          ws.uncertain = false;
          ws.synthesizedFromDom = undefined;
          ws.pinnedChars = undefined;
          ws.aiResolved = true;
          ws.aiPass2Verified = res.backendUsed === 'openjev';
          ws.aiConfidence = p.confidence;
          applyAiProbsToSegment(
            ws,
            res.slotProbabilities?.[p.segmentId] ?? p.probabilities,
            this.settings.pinyinScheme
          );
          winChanged = true;
        }
        if (res.pass2Chained && res.confirmations) {
          for (const conf of res.confirmations) {
            const ws = nextWinSegs.find((s) => s.id === conf.segmentId);
            if (!ws || ws.userLocked || ws.text !== conf.text) continue;
            ws.aiResolved = true;
            ws.aiPass2Verified = res.backendUsed === 'openjev';
            ws.aiConfidence = conf.confidence;
            ws.uncertain = false;
            applyAiProbsToSegment(
              ws,
              res.slotProbabilities?.[conf.segmentId] ?? conf.probabilities,
              this.settings.pinyinScheme
            );
          }
        }
        syncOverrideProbsForSegments(
          nextWinSegs,
          null,
          [],
          res.slotProbabilities,
          this.settings.pinyinScheme,
          { subsetMerge: Boolean(res.jointPairsEvaluated && res.jointPairsEvaluated > 0) }
        );
      }

      if (!winChanged) {
        if (
          appliedSpanCount === 0 &&
          clause === this.activeClause &&
          nextMidStartIdx >= 0 &&
          nextMidEndIdx - nextMidStartIdx + 1 === clause.segments.length
        ) {
          const midRanges = computeSegmentStreamRanges(clause.tokens, clause.segments);
          const midJoint = Boolean(res.jointPairsEvaluated && res.jointPairsEvaluated > 0);
          for (let k = 0; k < clause.segments.length; k++) {
            const ws = nextWinSegs[nextMidStartIdx + k];
            const cs = clause.segments[k];
            if (
              ws &&
              cs &&
              !cs.userLocked &&
              !(cs.pinnedChars && Object.keys(cs.pinnedChars).length > 0) &&
              ws.text === cs.text &&
              ws.aiCandidateProbs
            ) {
              applyAiProbsToSegment(cs, ws.aiCandidateProbs, this.settings.pinyinScheme, midJoint);
              const r = midRanges?.[k];
              if (r && cs.aiCandidateProbs) {
                const existingOv = clause.aiOverrides.find(
                  (ov) =>
                    ov.rawStart === r.rawStart &&
                    ov.rawEnd === r.rawEnd &&
                    ov.raw.toLowerCase() === cs.raw.toLowerCase()
                );
                if (existingOv) {
                  existingOv.aiCandidateProbs = { ...cs.aiCandidateProbs };
                } else if (
                  Object.keys(cs.aiCandidateProbs).length >= 2 &&
                  (cs.lang === 'zh' || cs.lang === 'en' || cs.lang === 'punct')
                ) {
                  upsertAiOverride(clause.aiOverrides, {
                    rawStart: r.rawStart,
                    rawEnd: r.rawEnd,
                    raw: cs.raw,
                    text: cs.text,
                    lang: cs.lang,
                    confidence: cs.aiConfidence,
                    pass2Verified: Boolean(cs.aiPass2Verified),
                    hadRightContext: Boolean(cs.aiHadRightContext),
                    ...(cs.aiRightContextLen !== undefined
                      ? { rightContextLen: cs.aiRightContextLen }
                      : {}),
                    uncertain: cs.uncertain,
                    probsOnly: !cs.aiResolved || undefined,
                    sourceRevision: clause.revision,
                    aiCandidateProbs: { ...cs.aiCandidateProbs },
                    ...(cs.lang === 'zh' && cs.canonicalRaw ? { canonicalRaw: cs.canonicalRaw } : {}),
                    ...(cs.lang === 'zh' && cs.isOneDrop ? { isOneDrop: true } : {}),
                  });
                }
              }
            }
          }
        }
        return true;
      }
      if (
        nextMidStartIdx < 0 ||
        nextMidEndIdx < nextMidStartIdx ||
        nextMidEndIdx >= nextWinSegs.length
      ) {
        boundaryMerged = true;
      }

      const nextRendered = renderSegmentsWithSpans(
        nextWinSegs,
        this.settings.autoSpaceCjkLatin
      );
      const nextWinText = nextRendered.text;
      const totalDelta = nextWinText.length - expectedWin.length;
      const curCaret = curPos?.caretOffset ?? win.winStart + win.leftText.length + win.midText.length;

      const oldMidStart = win.winStart + win.leftText.length;
      const oldMidEnd = oldMidStart + win.midText.length;
      const midSpanValid =
        nextMidStartIdx >= 0 &&
        nextMidEndIdx >= nextMidStartIdx &&
        nextMidEndIdx < nextRendered.spans.length;
      const nextMidStartInWin = midSpanValid ? nextRendered.spans[nextMidStartIdx].start : 0;
      const nextMidEndInWin = midSpanValid
        ? nextRendered.spans[nextMidEndIdx].end
        : nextWinText.length;
      const nextMidText = nextWinText.slice(nextMidStartInWin, nextMidEndInWin);
      const leftDelta = nextMidStartInWin - win.leftText.length;
      const midDelta = nextMidText.length - win.midText.length;

      let nextCaret: number;
      if (curCaret <= win.winStart) {
        nextCaret = curCaret;
      } else if (curCaret >= win.winEnd) {
        nextCaret = curCaret + totalDelta;
      } else if (curCaret <= oldMidStart) {
        nextCaret = Math.max(
          win.winStart,
          Math.min(win.winStart + nextMidStartInWin, curCaret + leftDelta)
        );
      } else if (!mergedRightBoundary && curCaret === oldMidEnd) {
        nextCaret = win.winStart + nextMidEndInWin;
      } else if (!mergedRightBoundary && curCaret < oldMidEnd) {
        nextCaret = Math.max(
          win.winStart + nextMidStartInWin,
          Math.min(win.winStart + nextMidEndInWin, curCaret + leftDelta)
        );
      } else if (!mergedRightBoundary && curCaret > oldMidEnd) {
        nextCaret = Math.max(
          win.winStart + nextMidEndInWin,
          Math.min(win.winStart + nextWinText.length, curCaret + leftDelta + midDelta)
        );
      } else {
        nextCaret = Math.max(
          win.winStart + nextMidStartInWin,
          Math.min(win.winStart + nextWinText.length, curCaret + leftDelta)
        );
      }

      this.suppressSelectionSyncUntil = Date.now() + 80;
      const ok = this.replaceRangeSuppressed(
        clause.element,
        win.winStart,
        win.winEnd,
        nextWinText,
        nextCaret,
        clause.blockElement
      );
      if (!ok) return true;

      const host = clause.element;
      const block = clause.blockElement ?? null;
      const newBlockText =
        curBlockText.slice(0, win.winStart) + nextWinText + curBlockText.slice(win.winEnd);
      const hist = this.clauseHistory.get(host) ?? [];
      const overlappedOther: ActiveClause[] = [];
      const overlappedOrigBounds = new Map<ActiveClause, { start: number; end: number }>();
      const afterWin: ActiveClause[] = [];
      for (const c of hist) {
        if (c === clause || (c.blockElement ?? null) !== block) continue;
        const cStart = c.anchorOffset;
        const cEnd = c.anchorOffset + c.renderedLength;
        if (cEnd > win.winStart && cStart < win.winEnd) {
          overlappedOther.push(c);
          overlappedOrigBounds.set(c, { start: cStart, end: cEnd });
        } else if (cStart >= win.winEnd) {
          afterWin.push(c);
        }
      }

      this.saveAndShiftSurvivingPins(
        host,
        block,
        win.winStart,
        win.winEnd,
        totalDelta,
        overlappedOther
      );
      const winPins = this.extractPinsFromSegments(nextWinSegs, nextRendered.spans, win.winStart);
      if (winPins.length > 0) {
        const targetPinMap = this.getBlockPinMap(host, block, true)!;
        for (const { absOffset, ch } of winPins) {
          targetPinMap.set(absOffset, ch);
        }
      }

      for (const c of afterWin) {
        c.anchorOffset = Math.max(0, c.anchorOffset + totalDelta);
      }

      if (boundaryMerged || clause !== this.activeClause) {
        const pruned = new Set<ActiveClause>(overlappedOther);
        if (clause !== this.activeClause && hist.includes(clause)) {
          pruned.add(clause);
        }
        for (const c of pruned) {
          this.pruneTrackedClause(c);
        }
        if (pruned.size > 0) {
          const nextHist = hist.filter((c) => !pruned.has(c));
          if (nextHist.length > 0) this.clauseHistory.set(host, nextHist);
          else this.clauseHistory.delete(host);
        }
        if (this.activeClause === clause) {
          this.activeClause = null;
          this.activeClauseJustTyped = false;
        }
        const promoted: ActiveClause = {
          id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
          element: host,
          blockElement: block,
          anchorOffset: win.winStart,
          renderedLength: nextWinText.length,
          renderedText: nextWinText,
          trailingSpace: false,
          tokens: rebuildTokensFromSegments(nextWinSegs),
          segments: nextWinSegs,
          spans: nextRendered.spans,
          lockedChoices: new Map(),
          ghostKey: '',
          revision: 0,
          aiOverrides: [],
          lastKeystrokeAt: Date.now(),
        };
        this.recordClauseInHistory(promoted);
        this.updateHighlightsForElement(host);
        this.propagateAdjacentSentenceClauses(promoted, { fromUserEdit: true });
      } else {
        const nextMidSegs = nextWinSegs
          .slice(nextMidStartIdx, nextMidEndIdx + 1)
          .map((seg, i) => ({
            ...seg,
            id: `seg-${i}`,
            ...(i === 0 ? { spaceBefore: false } : {}),
          }));
        const midRendered = renderSegmentsWithSpans(
          nextMidSegs,
          this.settings.autoSpaceCjkLatin
        );
        clause.anchorOffset = win.winStart + nextMidStartInWin;
        clause.segments = nextMidSegs;
        clause.spans = midRendered.spans;
        clause.renderedLength = midRendered.text.length;
        clause.renderedText = midRendered.text;
        clause.tokens = rebuildTokensFromSegments(nextMidSegs);

        const newLeftText = nextWinText.slice(0, nextMidStartInWin);
        const newRightText = nextWinText.slice(nextMidEndInWin);
        const leftChanged = newLeftText !== win.leftText;
        const rightChanged = newRightText !== win.rightText;
        const pruned = new Set<ActiveClause>();
        let prunedLeft = false;
        let prunedRight = false;

        for (const c of overlappedOther) {
          const orig = overlappedOrigBounds.get(c)!;
          if (orig.start >= oldMidEnd) {
            c.anchorOffset = Math.max(0, orig.start + leftDelta + midDelta);
          }
          const overlapsLeft = orig.start < oldMidStart && orig.end > win.winStart;
          const overlapsRight = orig.end > oldMidEnd && orig.start < win.winEnd;
          const invalidated =
            (leftChanged && overlapsLeft) ||
            (rightChanged && overlapsRight) ||
            !this.ensureClauseSyncedWithDom(c, newBlockText, false);
          if (invalidated) {
            this.pruneTrackedClause(c);
            pruned.add(c);
            if (overlapsLeft) prunedLeft = true;
            if (overlapsRight) prunedRight = true;
          }
        }
        if (pruned.size > 0) {
          const nextHist = hist.filter((c) => !pruned.has(c));
          if (nextHist.length > 0) this.clauseHistory.set(host, nextHist);
          else this.clauseHistory.delete(host);
        }

        const buildSideClause = (
          sideSegs: DecodedSegment[],
          anchorOffset: number
        ): ActiveClause | null => {
          if (sideSegs.length === 0) return null;
          const normalized = sideSegs.map((seg, i) => ({
            ...seg,
            id: `seg-${i}`,
            ...(i === 0 ? { spaceBefore: false } : {}),
          }));
          const sideRendered = renderSegmentsWithSpans(
            normalized,
            this.settings.autoSpaceCjkLatin
          );
          if (!sideRendered.text) return null;
          return {
            id: `clause_${this.instanceId}_${++this.nextClauseSeq}`,
            element: host,
            blockElement: block,
            anchorOffset,
            renderedLength: sideRendered.text.length,
            renderedText: sideRendered.text,
            trailingSpace: false,
            tokens: rebuildTokensFromSegments(normalized),
            segments: normalized,
            spans: sideRendered.spans,
            lockedChoices: new Map(),
            ghostKey: '',
            revision: 0,
            aiOverrides: [],
            lastKeystrokeAt: Date.now(),
          };
        };

        if ((prunedLeft || leftChanged) && nextMidStartIdx > 0) {
          const leftClause = buildSideClause(
            nextWinSegs.slice(0, nextMidStartIdx),
            win.winStart
          );
          if (leftClause) this.recordClauseInHistory(leftClause);
        }
        if ((prunedRight || rightChanged) && nextMidEndIdx + 1 < nextWinSegs.length) {
          const rightClause = buildSideClause(
            nextWinSegs.slice(nextMidEndIdx + 1),
            win.winStart + nextMidEndInWin
          );
          if (rightClause) this.recordClauseInHistory(rightClause);
        }

        this.updateHighlightsForElement(host);
        this.propagateAdjacentSentenceClauses(clause, { fromUserEdit: true });
      }
      return true;
    };

    if (!applyWinResult()) {
      const retryTimer = setTimeout(() => {
        this.followUpTimers.delete(retryTimer);
        applyWinResult();
      }, Math.max(20, this.idlePatchWindowMs + 10));
      this.followUpTimers.add(retryTimer);
    }
    return true;
  }

  /**
   * Capture a clause's initial pre-edit segment snapshot ONCE (before any manual edits mutate it)
   * and record any UserLexicon words that surfaced in Layer 1 output on this clause.
   */
  private captureInitialLearningState(
    clause: ActiveClause,
    sourceSegments: DecodedSegment[] = clause.segments
  ): void {
    if (!clause.initialSnapshot) {
      clause.initialSnapshot = sourceSegments.map((s) => ({
        raw: s.raw,
        text: s.text,
        lang: s.lang,
      }));
    }
    this.markClauseSurfacedUserWords(clause, sourceSegments);
  }

  /**
   * Capture pre-edit segment & AI-override snapshots for opt-in local correction logging
   * strictly on confirmed edits (never on preview-open) so `Esc` + continued typing or
   * subsequent Layer 2 AI patches cannot corrupt or erase the pre-edit state.
   */
  private captureInitialCorrectionState(
    clause: ActiveClause,
    sourceSegments: DecodedSegment[],
    sourceOverrides: AiSpanOverride[]
  ): void {
    if (clause.initialCorrectionSegments) return;
    clause.initialCorrectionSegments = sourceSegments.map((s) => ({
      raw: s.raw,
      text: s.text,
      lang: s.lang,
      ...(s.spaceBefore ? { spaceBefore: true } : {}),
      ...(s.aiResolved ? { aiResolved: true } : {}),
      ...(s.aiPass2Verified ? { aiPass2Verified: true } : {}),
    }));
    clause.initialCorrectionOverrides = sourceOverrides.map((ov) => ({
      rawStart: ov.rawStart,
      rawEnd: ov.rawEnd,
      raw: ov.raw,
      text: ov.text,
      lang: ov.lang,
      ...(typeof ov.confidence === 'number' ? { confidence: ov.confidence } : {}),
      ...(ov.pass2Verified ? { pass2Verified: true } : {}),
    }));
  }

  /**
   * Mark any already-learned UserLexicon words present in `sourceSegments` as having recently
   * surfaced in Layer 1 output (used later to detect low-count accidental words when edited).
   */
  private markClauseSurfacedUserWords(
    clause: ActiveClause,
    sourceSegments: DecodedSegment[] = clause.segments
  ): void {
    if (clause.surfacedUserWords) return;
    const surfaced = this.decoder.findSurfacedUserWords(sourceSegments);
    clause.surfacedUserWords = surfaced;
    if (surfaced.length > 0) {
      const now = Date.now();
      for (const sw of surfaced) {
        this.decoder.markUserWordAppeared(sw.raw, sw.text, now);
      }
    }
  }

  /**
   * Schedule debounced final-state learning for a manually edited clause.
   * Multiple edits on the same word/clause reset the timer so only the LAST edit is learned.
   */
  private scheduleClauseLearningFlush(clause: ActiveClause): void {
    clause.learningDirty = true;
    this.pendingLearningClauses.add(clause);

    if (this.learningFlushTimer !== null) {
      clearTimeout(this.learningFlushTimer);
      this.learningFlushTimer = null;
    }

    this.learningFlushTimer = setTimeout(() => {
      this.learningFlushTimer = null;
      this.flushPendingLearnings(false);
    }, this.learningFlushDelayMs);
  }

  /**
   * Flush all pending manually edited clauses into UserLexicon.
   * Skips any clause currently mid-preview unless `force === true` (e.g. during destroy).
   */
  flushPendingLearnings(force = false): void {
    if (this.learningFlushTimer !== null) {
      clearTimeout(this.learningFlushTimer);
      this.learningFlushTimer = null;
    }
    if (this.pendingLearningClauses.size === 0) return;

    for (const clause of Array.from(this.pendingLearningClauses)) {
      if (!force && this.previewSession?.clause === clause) {
        continue;
      }
      this.pendingLearningClauses.delete(clause);
      this.flushClauseLearning(clause);
    }
  }

  private flushClauseLearning(clause: ActiveClause): void {
    if (!clause.learningDirty || !clause.initialSnapshot) return;

    // 1. Rewind any tentative learnings previously committed from THIS same clause
    //    so if the user revised a word multiple times (even across pauses), ONLY the
    //    final edited result remains in UserLexicon!
    if (clause.lastCommittedLearnings && clause.lastCommittedLearnings.length > 0) {
      for (const prev of clause.lastCommittedLearnings) {
        this.decoder.revertUserSelection(prev.raw, prev.text, prev.prevText);
      }
      clause.lastCommittedLearnings = [];
    }

    // 2. Automatically segment the final edited clause and extract ONLY words overlapping
    //    the user's manual modifications (plus the original pre-edit words that were replaced).
    const learnCtx = this.getClauseBlockDecodeContext(clause);
    const { toLearn, rejected } = this.decoder.extractLearnedWordsFromEditedClause(
      clause.segments,
      clause.initialSnapshot,
      learnCtx
    );

    const now = Date.now();
    const demotedLabels: string[] = [];

    // 3. Demote any low-count learned user words that surfaced on this clause and were then
    //    modified away by the user (likely earlier accidental selections).
    if (clause.surfacedUserWords && clause.surfacedUserWords.length > 0) {
      const finalFullText = clause.segments.map((s) => s.text).join('');
      for (const sw of clause.surfacedUserWords) {
        // Compute current text at sw's raw slice (or check if sw.text disappeared from edited clause)
        const stillIntact = this.isRawSpanTextUnchanged(clause.segments, sw.rawStart, sw.rawEnd, sw.text);
        if (!stillIntact && !finalFullText.includes(sw.text)) {
          if (
            this.decoder.demoteRejectedUserWord(sw.raw, sw.text, sw.prevText, {
              appearedInSameClause: true,
              now,
            })
          ) {
            demotedLabels.push(`${sw.raw}:${sw.text}`);
          }
        }
      }
    }

    for (const rej of rejected) {
      if (
        this.decoder.demoteRejectedUserWord(rej.raw, rej.text, rej.prevText, {
          appearedInSameClause: true,
          now,
        })
      ) {
        demotedLabels.push(`${rej.raw}:${rej.text}`);
      }
    }

    // 4. Commit ONLY the final edited words/characters (and demote competing recent low-count words)
    const committed: EditedClauseLearnItem[] = [];
    for (const item of toLearn) {
      const competing = this.decoder.demoteCompetingRecentLowCountWords(
        item.raw,
        item.text,
        item.prevText,
        now
      );
      for (const comp of competing) {
        demotedLabels.push(`${item.raw}:${comp}`);
      }
      this.decoder.recordUserSelection(item.raw, item.text, item.prevText, now);
      committed.push(item);
    }

    clause.lastCommittedLearnings = committed;
    clause.learningDirty = false;

    if (committed.length > 0 || demotedLabels.length > 0) {
      void saveUserLexicon(this.userLexicon.exportData());
      this.logDebug(
        'userLearn',
        `learned=[${committed.map((c) => `${c.raw}->${c.text}`).join(',')}] demoted=[${demotedLabels.join(',')}]`
      );
      if (committed.length > 0) {
        this.emitCorrectionLog(clause, committed, learnCtx.leftContext, now);
      }
    }
  }

  private isSensitiveCorrectionTarget(el: HTMLElement): boolean {
    if (el.tagName.toUpperCase() === 'INPUT') {
      const rawType = (el.getAttribute('type') ?? (el as HTMLInputElement).type ?? '')
        .trim()
        .toLowerCase();
      if (rawType === 'password') return true;
    }
    const autocomplete = (el.getAttribute('autocomplete') ?? '').trim().toLowerCase();
    if (!autocomplete) return false;
    for (const token of autocomplete.split(/\s+/)) {
      if (
        token === 'one-time-code' ||
        token === 'current-password' ||
        token === 'new-password' ||
        token.startsWith('cc-')
      ) {
        return true;
      }
    }
    return false;
  }

  private emitCorrectionLog(
    clause: ActiveClause,
    committed: EditedClauseLearnItem[],
    leftContext: string,
    ts: number
  ): void {
    if (!this.settings.logCorrections) return;
    if (this.isSensitiveCorrectionTarget(clause.element)) return;
    const initialSegs = clause.initialCorrectionSegments;
    if (!initialSegs || initialSegs.length === 0) return;

    const initialText = initialSegs.map((s) => s.text).join('');
    const finalText = clause.segments.map((s) => s.text).join('');
    if (!initialText || !finalText || initialText === finalText) return;

    const finalSegs: CorrectionLogSegment[] = clause.segments.map((s) => ({
      raw: s.raw,
      text: s.text,
      lang: s.lang,
      ...(s.spaceBefore ? { spaceBefore: true } : {}),
      ...(s.aiResolved ? { aiResolved: true } : {}),
      ...(s.aiPass2Verified ? { aiPass2Verified: true } : {}),
    }));
    const entry: CorrectionLogEntry = {
      correctionId: clause.id || `clause_${this.instanceId}_${ts}`,
      ts,
      scheme: this.decoder.getPinyinScheme(),
      source: 'reselect',
      leftContext: (leftContext || '').slice(-80),
      initialText,
      finalText,
      initialSegments: initialSegs,
      finalSegments: finalSegs,
      aiOverrides: clause.initialCorrectionOverrides ?? [],
      edits: committed.map((c) => ({
        raw: c.raw,
        from: c.replacedText ?? '',
        to: c.text,
      })),
    };
    if (typeof chrome === 'undefined' || typeof chrome.runtime?.sendMessage !== 'function') {
      return;
    }
    const msg: RuntimeMessage = { type: 'LOG_CORRECTION', payload: entry };
    try {
      void Promise.resolve(chrome.runtime.sendMessage(msg)).catch(() => undefined);
    } catch {
      // Never block typing if extension background is unavailable
    }
  }

  private isRawSpanTextUnchanged(
    segments: DecodedSegment[],
    rawStart: number,
    rawEnd: number,
    expectedText: string
  ): boolean {
    let cursor = 0;
    let out = '';
    let covered = rawStart;
    for (const seg of segments) {
      const segStart = cursor;
      const segEnd = cursor + seg.raw.length;
      cursor = segEnd;
      if (segEnd <= rawStart) continue;
      if (segStart >= rawEnd) break;
      if (segStart === covered && segEnd <= rawEnd) {
        out += seg.text;
        covered = segEnd;
      } else if (
        seg.lang === 'zh' &&
        seg.raw.length === [...seg.text].length * 2 &&
        covered >= segStart &&
        (covered - segStart) % 2 === 0
      ) {
        const sliceEnd = Math.min(rawEnd, segEnd);
        if ((sliceEnd - covered) % 2 !== 0) return false;
        const cStart = (covered - segStart) / 2;
        const cEnd = (sliceEnd - segStart) / 2;
        out += [...seg.text].slice(cStart, cEnd).join('');
        covered = sliceEnd;
      } else {
        return false;
      }
    }
    return covered === rawEnd && out === expectedText;
  }

  /** Cancel preview on Esc: revert editor back to original segments & caret before preview and hide menu. */
  private cancelPreviewSession(): void {
    const session = this.previewSession;
    this.previewSession = null;
    this.reselectBar.hide();

    if (!session) return;

    const targetInitialCaret =
      session.clause.anchorOffset +
      Math.max(0, Math.min(session.initialRelCaret, session.baseRenderedText.length));
    if (!session.dirty) {
      if (this.editorAdapter.isAsyncFlushPending(session.clause.element)) {
        return;
      }
      const curPos = this.editorAdapter.getTextAndCaret(session.clause.element);
      if (!curPos || curPos.caretOffset === targetInitialCaret) {
        return;
      }
    }

    const restoredSegs = cloneSegments(session.baseSegments);
    const restoredSpans = cloneSpans(session.baseSpans);

    this.logDebug('previewCancel', `restoreCaret=${targetInitialCaret}`);
    this.writeClauseToDom(
      session.clause,
      restoredSegs,
      restoredSpans,
      session.baseRenderedText,
      targetInitialCaret
    );
  }
}

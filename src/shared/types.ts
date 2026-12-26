/**
 * Core shared data contracts for VoidInput (忘筌).
 * All modules (core decoder, DOM/UX content script, context/AI rescorer, UI)
 * build strictly against these interfaces.
 */

import type { InputSchemeId, ShuangpinSchemeId } from '../core/shuangpin';
import type { FuzzyPinyinRuleId } from '../core/fuzzy-pinyin';

export type { InputSchemeId, ShuangpinSchemeId, FuzzyPinyinRuleId };

export type AppScopeKey = string;

export type ActivationMode = 'active' | 'inactive' | 'bypassed';

export type AIBackendPreference = 'auto' | 'chrome-builtin' | 'openjev' | 'ollama' | 'heuristic';

export type AIBackendUsed = 'chrome-builtin' | 'openjev' | 'ollama' | 'heuristic';

export type CaretIndicatorStyle = 'pill-dot' | 'pill-caret-color' | 'pill-only';

export type ToggleHotkey = 'shift-tap' | 'ctrl-space' | 'alt-shift-v';

export type DomainKind = 'github' | 'slack' | 'gmail' | 'notion' | 'docs' | 'code' | 'generic';

export interface VoidInputSettings {
  defaultActive: boolean;
  enableGoogleDocs: boolean;
  pinyinScheme: InputSchemeId;
  /** Enabled Fuzzy Pinyin (模糊音) rules (empty = disabled with 0 overhead) */
  fuzzyPinyin?: FuzzyPinyinRuleId[];
  toggleHotkey: ToggleHotkey;
  secondaryHotkey: ToggleHotkey;
  /** Shortcut chord to force-open the candidate menu on any word (default: 'Ctrl+Space') */
  reselectHotkey: string;
  caretIndicatorStyle: CaretIndicatorStyle;
  autoSpaceCjkLatin: boolean;
  autoPunctuation: boolean;
  aiBackend: AIBackendPreference;
  openjevUrl: string;
  openjevModel: string;
  /** Minimum calibrated probability (0..1) required for OpenJev to auto-patch a segment */
  openjevMinConfidence: number;
  /** Opt-in: append finalized reselect corrections to local OpenJev server (`corrections.jsonl`, 0600). */
  logCorrections?: boolean;
  ollamaUrl: string;
  ollamaModel: string;
  rescoreDelayMs: number;
  customHotwords: string[];
}

export interface UserLexiconEntryMeta {
  /** Positive manual confirmation count */
  count: number;
  /** Effective learned weight (rises on confirmations, drops sharply on accidental demotion) */
  weight: number;
  /** Timestamp (ms) of last positive confirmation */
  lastConfirmedAt: number;
  /** Timestamp (ms) when this learned word last surfaced in Layer 1 output */
  lastAppearedAt: number;
  /** Number of times this entry was modified/rejected right after appearing */
  demotions: number;
}

export interface UserLexiconData {
  /** raw Xiaohe/EN code -> { chosenText: effectiveWeight } */
  unigrams: Record<string, Record<string, number>>;
  /** `${prevText}|${raw}` -> { chosenText: count } */
  bigrams: Record<string, Record<string, number>>;
  /** Per-entry rich metadata keyed by `${rawLower}|${text}` */
  meta?: Record<string, UserLexiconEntryMeta>;
  updatedAt: number;
}

export interface SiteStateEntry {
  active: boolean;
  updatedAt: number;
  title?: string;
  isPwa?: boolean;
}

export type SiteStateMap = Record<AppScopeKey, SiteStateEntry>;

export interface LexiconData {
  /** 2-key Xiaohe syllable -> sorted [hanzi, logFreq] pairs */
  chars: Record<string, Array<[string, number]>>;
  /** 4..8-key Xiaohe phrase -> sorted [phrase, logFreq] pairs */
  phrases: Record<string, Array<[string, number]>>;
  /** lowercase English word -> [canonicalCase, logFreq] */
  english: Record<string, [string, number]>;
  /** Compact grouped statistical Chinese word-pair + char-PMI bigram table */
  bigramPack?: string;
  /** Compact Hanzi -> normalized structural components for radical/component reselect filtering (e.g. "章": "立早") */
  charComponents?: Record<string, string>;
}

export interface HotwordBundle {
  /** Xiaohe code -> boosted Chinese terms extracted from current page */
  zhMap: Record<string, string[]>;
  /** Explicit user-configured Chinese hotwords (Xiaohe code -> terms) from Extension Options */
  customZhMap?: Record<string, string[]>;
  /** Auto-scraped webpage Chinese terms (Xiaohe code -> terms), lower priority than custom/lexicon */
  scrapedZhMap?: Record<string, string[]>;
  /** lowercase English word -> canonical casing extracted from current page */
  enMap: Record<string, string>;
  /** Explicit user-configured English hotwords (lowercase -> canonical casing) from Extension Options */
  customEnMap?: Record<string, string>;
  /** Compact webpage summary for Layer 2 SLM context */
  pageSummary: string;
  /** Most recent surrounding conversation/document text directly above the active input */
  recentContext?: string;
  /** Top ranked Chinese & English proper nouns / domain entities visible on the page */
  topHotwords?: string[];
  domainKind: DomainKind;
  extractedAt: number;
}

export type SegmentLang = 'zh' | 'en' | 'punct' | 'raw';

export interface OneDropWindowCandidate {
  text: string;
  segments: SpanSegmentBreakdownItem[];
}

export interface OneDropWindowInfo {
  /** Number of segments inside the window strictly before the 1-drop segment */
  segsBefore: number;
  /** Number of segments inside the window strictly after the 1-drop segment */
  segsAfter: number;
  /** Physical raw substring covered by this 1-drop span window */
  windowRaw: string;
  /** True when the 1-drop span window covers the entire containing ASCII token */
  coversWholeToken: boolean;
  /** Original full raw token string (for ASCII revert / `整词原文`) */
  wholeTokenRaw: string;
  /** Normalized per-char DP score used for raw-ASCII candidacy & logging */
  dpAvgPerChar: number;
  /** Non-slicing code-diverse Top-N candidates (option 0 is current window text) */
  candidates: OneDropWindowCandidate[];
}

export interface AiSpanPrior {
  /** Token-stream start offset */
  start: number;
  /** Token-stream end offset */
  end: number;
  raw: string;
  text: string;
  lang: 'zh' | 'en' | 'punct';
  confidence?: number;
  pass2Verified?: boolean;
  hadRightContext?: boolean;
  rightContextLen?: number;
  uncertain?: boolean;
  userLocked?: boolean;
  canonicalRaw?: string;
  isOneDrop?: boolean;
  /** True when this prior carries only posterior candidate probabilities without locking `text` */
  probsOnly?: boolean;
  aiCandidateProbs?: Record<string, number>;
}

export interface AiSpanOverride {
  rawStart: number;
  rawEnd: number;
  raw: string;
  text: string;
  lang: 'zh' | 'en' | 'punct';
  confidence?: number;
  pass2Verified: boolean;
  hadRightContext: boolean;
  rightContextLen?: number;
  uncertain?: boolean;
  sourceRevision: number;
  canonicalRaw?: string;
  isOneDrop?: boolean;
  /** True when this override carries only posterior candidate probabilities without locking `text` */
  probsOnly?: boolean;
  aiCandidateProbs?: Record<string, number>;
}

export interface DecodedSegment {
  id: string;
  raw: string;
  text: string;
  lang: SegmentLang;
  /** Ranked alternatives; for non-punct segments always includes raw keystroke fallback */
  alternatives: string[];
  selectedIndex: number;
  /** 0..1 confidence score based on top-1 vs top-2 margin */
  confidence: number;
  /** True when top candidates are close or segment is a known bilingual homograph */
  uncertain: boolean;
  /** True once user explicitly picked via arrow keys; Layer 2 must not overwrite */
  userLocked: boolean;
  /** Permanently pinned character indices (0-based char index within `text` -> chosen char) */
  pinnedChars?: Record<number, string>;
  /** True when statelessly reverse-synthesized from pasted/pre-existing DOM text where original keystrokes are unknown */
  synthesizedFromDom?: boolean;
  /** True if preceded by an explicit space key */
  spaceBefore: boolean;
  /** True if preceded by a suppressed space token (e.g. reverted bilingual homograph + Space) */
  suppressedSpaceBefore?: boolean;
  /** Transient visual flag after Layer 2 silent patch */
  patched?: boolean;
  /** True when Layer 2 AI resolved or confirmed this segment */
  aiResolved?: boolean;
  /** Latest calibrated Layer 2 confidence (0..1) */
  aiConfidence?: number;
  /** True when Layer 2 evaluated this segment with non-empty right-hand context */
  aiHadRightContext?: boolean;
  /** Number of non-punct characters to the right of this segment when Pass 2 evaluated it */
  aiRightContextLen?: number;
  /** True once Pass-2 per-slot Layer 2 evaluation verified or patched this segment */
  aiPass2Verified?: boolean;
  /** True when `text` is a verified multi-char phrase in lexicon/userLexicon/custom hotwords */
  isDictPhrase?: boolean;
  /** Known verified multi-char phrase alternatives for this segment's raw code */
  dictPhrases?: string[];
  /** True when this Chinese segment contains a recovered single-dropped-key syllable */
  isOneDrop?: boolean;
  /** Active-scheme even-length Shuangpin code (for 1-drop) or canonical Xiaohe 2-char code sequence (for Quanpin) */
  canonicalRaw?: string;
  /** Per-character raw pinyin syllables for variable-length Quanpin segments (e.g. ['fang', 'an'] for '方案') */
  syllables?: string[];
  /** Top-N non-slicing 1-drop window candidates attached to the 1-drop segment */
  oneDropWindow?: OneDropWindowInfo;
  /** True when this English word was committed via Android glide/swipe typing */
  isSwiped?: boolean;
  /** Geometrically close subset of swipe alternatives eligible for Layer 2 OpenJev rescoring */
  swipeRescoreAlternatives?: string[];
  /** Posterior candidate probability distribution from latest Layer 2 OpenJev evaluation */
  aiCandidateProbs?: Record<string, number>;
}

export interface RescoreSegmentInput {
  id: string;
  raw: string;
  text: string;
  alternatives: string[];
  uncertain: boolean;
  userLocked: boolean;
  lang: SegmentLang;
  spaceBefore?: boolean;
  aiResolved?: boolean;
  aiConfidence?: number;
  aiHadRightContext?: boolean;
  aiRightContextLen?: number;
  aiPass2Verified?: boolean;
  isDictPhrase?: boolean;
  dictPhrases?: string[];
  isOneDrop?: boolean;
  canonicalRaw?: string;
  syllables?: string[];
  isSwiped?: boolean;
  swipeRescoreAlternatives?: string[];
}

export interface SpanSegmentBreakdownItem {
  raw: string;
  text: string;
  alternatives?: string[];
  isDictPhrase?: boolean;
  dictPhrases?: string[];
  canonicalRaw?: string;
  isOneDrop?: boolean;
}

export interface RescoreSpanCandidate {
  /** Stable span identifier, e.g. "span:1..3" covering segments[startSegIndex..endSegIndex] */
  spanId: string;
  startSegIndex: number;
  endSegIndex: number;
  /** Concatenated raw Xiaohe keystrokes across segments[startSegIndex..endSegIndex] */
  raw: string;
  /** Current Layer 1 concatenated text across this span */
  currentText: string;
  /** Valid Xiaohe-decoded diverse N-best paths (option 0 is always currentText) */
  alternatives: string[];
  /** Exact word-boundary segment breakdown for each alternative text */
  alternativeSegments?: Record<string, SpanSegmentBreakdownItem[]>;
  /** True when this Pass-1 span represents a recovered single-dropped-key window */
  isOneDropSpan?: boolean;
  /** Subset of `alternatives` originating from 1-key QWERTY adjacent-key typo recovery (uses stricter OpenJev confidence gate) */
  typoAlternatives?: string[];
  /** Per-syllable valid single-character options from lexicon, preserving 0%-hallucination constraints for span beam search. */
  syllableChars?: string[][];
  /** Physical raw key string per syllable matching `syllableChars` length. */
  syllableRaws?: string[];
  /** Canonical 2-char syllable code per position (for Quanpin segment reconstruction). */
  syllableCanonicalRaws?: string[];
}

export interface RescoreRequest {
  requestId: string;
  /** Unique clause identifier used to coalesce superseded in-flight requests */
  clauseId?: string;
  pageSummary: string;
  domainKind: DomainKind;
  leftContext: string;
  /** Trailing text on the same line immediately after the clause (for cross-clause punct disambiguation) */
  trailingContext?: string;
  /** Most recent surrounding page/chat text immediately preceding the active input */
  recentContext?: string;
  /** Top ranked Chinese & English proper nouns / entities extracted from the page */
  hotwords?: string[];
  segments: RescoreSegmentInput[];
  /** Diverse N-best lattice spans for cross-boundary OpenJev re-segmentation (Pass 1) */
  spanCandidates?: RescoreSpanCandidate[];
  /** When true, skip Pass 1 span re-segmentation and run only Pass 2 per-slot polish */
  skipSpanResegment?: boolean;
  /**
   * When true, run a history-free full-sentence stabilize convergence pass:
   * ignores prior streaming `aiPass2Verified`/`isSettledAiSegment` skip flags,
   * covers all unlocked multi-option slots in batches (no 16-slot truncation),
   * runs iterative neighbor convergence (up to `maxIterations`), and evaluates
   * coupled adjacent low-confidence pairs jointly.
   */
  stabilizeMode?: boolean;
  /** Maximum Pass-2 coordinate-ascent iterations inside a single OpenJev job (default 3) */
  maxIterations?: number;
  settings: Pick<VoidInputSettings, 'aiBackend' | 'ollamaUrl' | 'ollamaModel'> &
    Partial<
      Pick<
        VoidInputSettings,
        'openjevUrl' | 'openjevModel' | 'openjevMinConfidence' | 'pinyinScheme'
      >
    >;
}

export interface RescorePatch {
  segmentId: string;
  newText: string;
  reason?: string;
  /** Optional calibrated probability (0..1) reported by OpenJev direct-readout */
  confidence?: number;
  /** Optional calibrated posterior distribution across evaluated alternatives */
  probabilities?: Record<string, number>;
}

export interface RescoreSpanPatch {
  spanId: string;
  startSegIndex: number;
  endSegIndex: number;
  newText: string;
  newSegments?: SpanSegmentBreakdownItem[];
  reason?: string;
  /** True when phonetic beam search (`scripts/openjev-server.py`) verified this span candidate */
  beamSearched?: boolean;
  confidence?: number;
  probabilities?: Record<string, number>;
}

export interface RescoreConfirmation {
  segmentId: string;
  text: string;
  confidence: number;
  probabilities?: Record<string, number>;
}

export interface RescoreResponse {
  requestId: string;
  backendUsed: AIBackendUsed;
  latencyMs: number;
  patches: RescorePatch[];
  spanPatches?: RescoreSpanPatch[];
  confirmations?: RescoreConfirmation[];
  /** Per-segment posterior candidate distributions across evaluated OpenJev slots */
  slotProbabilities?: Record<string, Record<string, number>>;
  /** True when Pass 2 per-slot rescoring was chained in-flight after Pass 1 span patches */
  pass2Chained?: boolean;
  /** True when this response came from a history-free full-sentence stabilize pass */
  stabilized?: boolean;
  /** Number of Pass-2 refinement iterations executed in this job */
  iterationsRun?: number;
  /** Number of coupled adjacent 2-slot joint pairs evaluated in this job */
  jointPairsEvaluated?: number;
  /** True when this request was aborted because a newer request superseded it */
  aborted?: boolean;
}

export interface CorrectionLogSegment {
  raw: string;
  text: string;
  lang: SegmentLang;
  spaceBefore?: boolean;
  aiResolved?: boolean;
  aiPass2Verified?: boolean;
}

export interface CorrectionLogOverride {
  rawStart: number;
  rawEnd: number;
  raw: string;
  text: string;
  lang: SegmentLang;
  confidence?: number;
  pass2Verified?: boolean;
}

export interface CorrectionLogEdit {
  raw: string;
  from: string;
  to: string;
}

export interface CorrectionLogEntry {
  correctionId: string;
  ts: number;
  scheme: InputSchemeId;
  source: 'reselect';
  leftContext: string;
  initialText: string;
  finalText: string;
  initialSegments: CorrectionLogSegment[];
  finalSegments: CorrectionLogSegment[];
  aiOverrides: CorrectionLogOverride[];
  edits: CorrectionLogEdit[];
}

export interface BackendHealthStatus {
  chromeBuiltinAvailable: boolean;
  chromeBuiltinDetail: string;
  openjevReachable: boolean;
  openjevDetail: string;
  ollamaReachable: boolean;
  ollamaDetail: string;
  activePreferred: AIBackendUsed;
}

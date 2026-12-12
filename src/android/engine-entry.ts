import { rescoreHeuristically } from '../ai/heuristic-rescorer';
import {
  buildOpenJevRequest,
  getOpenJevTargetSlots,
  parseOpenJevResponseWithConfirmations,
} from '../ai/openjev';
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
import {
  isShuangpinSchemeId,
  SHUANGPIN_SCHEMES,
  type ShuangpinSchemeId,
} from '../core/shuangpin';
import { UserLexicon } from '../core/user-lexicon';
import {
  CHINESE_PUNCTUATION_MAP,
  isCasingOnlyEnSegment,
  isTrailingAsciiCodeClauseBoundary,
} from '../shared/constants';
import type {
  DecodedSegment,
  HotwordBundle,
  LexiconData,
  RescoreRequest,
  RescoreSegmentInput,
  UserLexiconData,
} from '../shared/types';

export interface AndroidEngineSettings {
  autoPunctuation: boolean;
  autoSpaceCjkLatin: boolean;
  inputScheme: ShuangpinSchemeId | 'quanpin' | 'ziranma' | 'ms_shuangpin';
  openjevMinConfidence: number;
  openjevEnabled?: boolean;
  openjevModel?: string;
  pageSummary?: string;
}

function resolveAndroidScheme(inputScheme: AndroidEngineSettings['inputScheme'] | undefined): ShuangpinSchemeId {
  if (inputScheme === 'ziranma') return 'zrm';
  if (inputScheme === 'ms_shuangpin') return 'microsoft';
  if (inputScheme === 'quanpin') return 'xiaohe';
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
  /** Replacement text to commit at the caret (caret lands immediately after insertText) */
  insertText: string;
}

export interface AndroidEngineSnapshot {
  /** Current composing text to pass to InputConnection.setComposingText() */
  composingText: string;
  /** Optional text that should be committed immediately via InputConnection.commitText() */
  commitText?: string;
  /** Optional targeted in-place replacement on already-committed host text (for tap-to-reselect) */
  committedEdit?: AndroidCommittedEdit;
  /** Whether the keystroke was consumed by the engine (if false, Android handles native key) */
  handled: boolean;
  /** Pending odd Xiaohe key (displayed subtly in status bar without churning InputConnection) */
  ghostKey: string;
  /** [start, end] UTF-16 ranges inside composingText that are uncertain (subtle underline only) */
  uncertainRanges: [number, number][];
  /** Center character/word currently being modified in Honeycomb picker */
  reselectCenterText: string;
  /** Probability-ranked candidate options for Honeycomb radial picker (closest first!) */
  reselectOptions: AndroidReselectItem[];
  reselectSelectedIndex: number;
  reselectActive: boolean;
  /** Monotonic clause revision for out-of-band OpenJev coalescing */
  revision: number;
  /** Whether this clause has uncertain targets suitable for async OpenJev rescoring */
  needsRescore: boolean;
  /** Serialized UserLexicon JSON when dirty after manual candidate selection */
  userLexiconDirty?: boolean;
  /** Resolved intended key sequence for online personal touch-offset EMA calibration */
  resolvedLastRaw?: string;
}

interface ActiveAndroidClause {
  tokens: ClauseToken[];
  /** Parallel per-token spatial touch streams so EVERY character in the clause retains its tap uncertainty */
  tokenTouchStreams: (TouchKeyDistribution[] | null)[];
  /** Parallel spatial touch distributions for the trailing word token (length == last word token raw.length) */
  lastWordTouchStream: TouchKeyDistribution[];
  ghostKey: string;
  ghostTouchDist: TouchKeyDistribution | null;
  segments: DecodedSegment[];
  spans: RenderedSpan[];
  renderedText: string;
  trailingSpace: boolean;
  revision: number;
  lockedChoices: Map<string, string>;
  resolvedLastRaw?: string;
  preferEnglishAfterSpace?: boolean;
}

interface CommittedClauseRecord {
  renderedText: string;
  segments: DecodedSegment[];
  spans: RenderedSpan[];
  tokens: ClauseToken[];
  tokenTouchStreams: (TouchKeyDistribution[] | null)[];
}

interface CommittedReselectTarget {
  /** Unchanged text before the editable replacement window inside baseRenderedText */
  prefixBeforeWindow: string;
  /** Unchanged text after the editable replacement window inside baseRenderedText */
  suffixAfterWindow: string;
  /** Original window text before any preview edits */
  origWindowText: string;
  /** Currently displayed window text in host editor */
  curWindowText: string;
  /** UTF-16 chars of curWindowText before current caret */
  curBefore: number;
  /** UTF-16 chars of curWindowText after current caret */
  curAfter: number;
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
  openjevMinConfidence: 0.75,
  openjevEnabled: false,
  openjevModel: 'qwen2.5-0.5b',
  pageSummary: 'Android',
};

function isLetter(ch: string): boolean {
  return ch.length === 1 && /^[a-zA-Z]$/.test(ch);
}

function isBoundaryPunct(ch: string): boolean {
  return ch.length === 1 && Object.prototype.hasOwnProperty.call(CHINESE_PUNCTUATION_MAP, ch);
}

function cloneSegments(segs: DecodedSegment[]): DecodedSegment[] {
  return segs.map((s) => ({
    ...s,
    alternatives: [...s.alternatives],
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

/**
 * Pure, DOM-free headless VoidInput engine designed to run inside Android QuickJS
 * (and tested directly under Vitest / Node) with 100% shared JointDecoder + UserLexicon
 * + Bayesian SpatialTouchDecoder + Honeycomb Radial Reselect support.
 */
export class AndroidVoidInputEngine {
  private static readonly MAX_COMMITTED_HISTORY = 20;

  private lexicon: LexiconData | null = null;
  private decoder: JointDecoder | null = null;
  private userLexicon = new UserLexicon();
  private settings: AndroidEngineSettings = { ...DEFAULT_ANDROID_SETTINGS };
  private clause: ActiveAndroidClause | null = null;
  private reselect: ReselectState | null = null;
  private committedHistory: CommittedClauseRecord[] = [];
  private userLexiconDirty = false;
  private lastRescoreReq: RescoreRequest | null = null;
  private lastLeftContext = '';
  private requestCounter = 0;
  private pendingEnglishAfterSpace = false;

  init(
    lexicon: LexiconData,
    userLexiconData?: UserLexiconData | null,
    settings?: Partial<AndroidEngineSettings>
  ): void {
    this.lexicon = lexicon;
    this.settings = { ...DEFAULT_ANDROID_SETTINGS, ...(settings ?? {}) };
    const scheme = resolveAndroidScheme(this.settings.inputScheme);
    this.userLexicon = new UserLexicon(undefined, scheme);
    if (userLexiconData) {
      this.userLexicon.load(userLexiconData);
    }
    this.decoder = new JointDecoder(lexicon, this.userLexicon, {
      pinyinScheme: scheme,
      touchMode: true,
    });
    this.clause = null;
    this.reselect = null;
    this.committedHistory = [];
    this.userLexiconDirty = false;
    this.lastRescoreReq = null;
    this.lastLeftContext = '';
    this.pendingEnglishAfterSpace = false;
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
      this.pendingEnglishAfterSpace = false;
    }
    this.userLexicon.setScheme(scheme);
    this.decoder?.setPinyinScheme(scheme);
  }

  setHotwords(hotwords: HotwordBundle): void {
    this.decoder?.setHotwords(hotwords);
  }

  exportUserLexicon(): UserLexiconData {
    this.userLexiconDirty = false;
    return this.userLexicon.exportData();
  }

  private recordCommittedClause(clause: ActiveAndroidClause | null): void {
    if (!clause || clause.segments.length === 0) return;
    const trimmedText = clause.renderedText.trimEnd();
    if (!trimmedText) return;
    this.committedHistory.push({
      renderedText: trimmedText,
      segments: cloneSegments(clause.segments),
      spans: clause.spans.map((sp) => ({ ...sp })),
      tokens: clause.tokens.map((t) => ({ ...t })),
      tokenTouchStreams: clause.tokenTouchStreams.map((stream) =>
        stream ? stream.map((d) => d.map((c) => ({ ...c }))) : null
      ),
    });
    if (this.committedHistory.length > AndroidVoidInputEngine.MAX_COMMITTED_HISTORY) {
      this.committedHistory.splice(
        0,
        this.committedHistory.length - AndroidVoidInputEngine.MAX_COMMITTED_HISTORY
      );
    }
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
        ghostTouchDist: null,
        segments: [],
        spans: [],
        renderedText: '',
        trailingSpace: false,
        revision: 0,
        lockedChoices: new Map(),
        preferEnglishAfterSpace: preferEnAfterSpace,
      };
    }
    return this.clause;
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

  private redecodeClause(leftContext = this.lastLeftContext): void {
    if (!this.decoder || !this.lexicon || !this.clause) return;
    this.lastLeftContext = leftContext;
    const c = this.clause;
    if (c.tokens.length === 0) {
      c.segments = [];
      c.spans = [];
      c.renderedText = '';
      c.trailingSpace = false;
      c.resolvedLastRaw = undefined;
      c.revision += 1;
      return;
    }

    const spatialRes = decodeClauseWithSpatialModel(
      this.decoder,
      this.lexicon,
      c.tokens,
      c.lastWordTouchStream.length > 0 ? c.lastWordTouchStream : null,
      {
        autoPunctuation: this.settings.autoPunctuation,
        autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
        preferEnglishAfterSpace: Boolean(c.preferEnglishAfterSpace),
      }
    );
    const decoded = spatialRes.segments;
    c.resolvedLastRaw = spatialRes.resolvedLastRaw;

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

    const rendered = renderSegmentsWithSpans(decoded, this.settings.autoSpaceCjkLatin);
    const trailingSpace =
      c.tokens.length > 0 &&
      c.tokens[c.tokens.length - 1].kind === 'space' &&
      rendered.text.length > 0;

    c.segments = decoded;
    c.spans = rendered.spans;
    c.renderedText = trailingSpace ? `${rendered.text} ` : rendered.text;
    c.trailingSpace = trailingSpace;
    c.revision += 1;

    if (!this.settings.openjevEnabled) {
      this.applyHeuristicOffline(
        leftContext,
        this.settings.pageSummary || 'Android'
      );
    }
  }

  private flushGhostKey(leftContext = this.lastLeftContext): void {
    if (!this.clause || !this.clause.ghostKey) return;
    const g = this.clause.ghostKey;
    const gDist = this.clause.ghostTouchDist ?? [{ key: g, logProb: 0 }];
    this.clause.ghostKey = '';
    this.clause.ghostTouchDist = null;
    const lastIdx = this.clause.tokens.length - 1;
    const last = this.clause.tokens[lastIdx];
    if (last && last.kind === 'word') {
      last.raw += g;
      this.clause.lastWordTouchStream.push(gDist);
      this.clause.tokenTouchStreams[lastIdx] = this.clause.lastWordTouchStream;
    } else {
      const stream = [gDist];
      this.clause.tokens.push({ kind: 'word', raw: g });
      this.clause.tokenTouchStreams.push(stream);
      this.clause.lastWordTouchStream = stream;
    }
    this.redecodeClause(leftContext);
  }

  private buildSnapshot(
    handled: boolean,
    commitText?: string,
    committedEdit?: AndroidCommittedEdit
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
    }

    const reselectOptions: AndroidReselectItem[] = [];
    if (this.reselect) {
      const { options, optionMeta, centerIndex } = this.reselect;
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
        reselectOptions.push({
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
    }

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
      revision: c?.revision ?? 0,
      needsRescore,
      userLexiconDirty: this.userLexiconDirty || undefined,
      resolvedLastRaw: c?.resolvedLastRaw,
    };
  }

  onLetter(
    ch: string,
    leftContext = '',
    touchDist?: TouchKeyDistribution | null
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
    this.lastLeftContext = leftContext;
    const c = this.ensureClause(leftContext);
    const effectiveDist: TouchKeyDistribution =
      touchDist && touchDist.length > 0 ? touchDist : [{ key: ch, logProb: 0 }];

    const lastIdx = c.tokens.length - 1;
    const lastTok = c.tokens[lastIdx];
    const isLower = ch >= 'a' && ch <= 'z';

    if (c.ghostKey) {
      const gKey = c.ghostKey;
      const gDist = c.ghostTouchDist ?? [{ key: gKey, logProb: 0 }];
      c.ghostKey = '';
      c.ghostTouchDist = null;
      const combined = gKey + ch;
      if (lastTok && lastTok.kind === 'word') {
        lastTok.raw += combined;
        c.lastWordTouchStream.push(gDist, effectiveDist);
        c.tokenTouchStreams[lastIdx] = c.lastWordTouchStream;
      } else {
        const stream = [gDist, effectiveDist];
        c.tokens.push({ kind: 'word', raw: combined });
        c.tokenTouchStreams.push(stream);
        c.lastWordTouchStream = stream;
      }
      this.redecodeClause(leftContext);
      return this.buildSnapshot(true);
    }

    const lastSeg = c.segments[c.segments.length - 1];
    const canHoldOddGhost =
      isLower &&
      (!lastTok ||
        lastTok.kind === 'space' ||
        lastTok.kind === 'punct' ||
        (lastTok.kind === 'word' &&
          lastSeg?.lang === 'zh' &&
          adapter.isCompleteSequence(lastTok.raw)));

    if (canHoldOddGhost) {
      c.ghostKey = ch;
      c.ghostTouchDist = effectiveDist;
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
    this.redecodeClause(leftContext);
    return this.buildSnapshot(true);
  }

  onSpace(leftContext = ''): AndroidEngineSnapshot {
    this.reselect = null;
    this.lastLeftContext = leftContext;
    if (!this.clause || (this.clause.tokens.length === 0 && !this.clause.ghostKey)) {
      const normBefore = leftContext.replace(/\u00A0/g, ' ');
      if (/[\u4e00-\u9fff]$/.test(normBefore)) {
        this.pendingEnglishAfterSpace = true;
      }
      return this.buildSnapshot(false);
    }

    if (this.clause.ghostKey) {
      this.flushGhostKey(leftContext);
    }

    // Lock in resolved spatial spelling on word boundary before starting next token!
    const c = this.clause;
    const lastTok = c.tokens[c.tokens.length - 1];
    if (lastTok && lastTok.kind === 'word' && c.resolvedLastRaw) {
      lastTok.raw = c.resolvedLastRaw;
    }

    if (lastTok && lastTok.kind === 'space') {
      const committed = `${c.renderedText.trimEnd()} `;
      this.recordCommittedClause(c);
      this.clause = null;
      return this.buildSnapshot(true, committed);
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
      this.redecodeClause(leftContext);
    }

    const lastSeg = c.segments[c.segments.length - 1];
    const isStandaloneBilingualHomograph = Boolean(
      this.decoder &&
        c.tokens.length === 1 &&
        lastTok?.kind === 'word' &&
        lastSeg?.lang === 'zh' &&
        this.decoder.isExactEnglishWord(lastTok.raw.toLowerCase())
    );

    // Space after Chinese commits Chinese + literal Space and strongly signals English next!
    // (Standalone exact-English homographs like "go" / "he" / "name" / "code" stay in-clause with trailing Space
    // so Space immediately flips them to English.)
    if (lastSeg?.lang === 'zh' && !isStandaloneBilingualHomograph) {
      const committed = `${c.renderedText.trimEnd()} `;
      this.recordCommittedClause(c);
      this.clause = null;
      this.pendingEnglishAfterSpace = true;
      return this.buildSnapshot(true, committed);
    }

    c.tokens.push({ kind: 'space', raw: ' ' });
    c.tokenTouchStreams.push(null);
    c.lastWordTouchStream = [];
    this.redecodeClause(leftContext);
    return this.buildSnapshot(true);
  }

  onPunctuation(ch: string, leftContext = ''): AndroidEngineSnapshot {
    this.reselect = null;
    if (!this.decoder) {
      return this.buildSnapshot(false);
    }
    const adapter = this.decoder.getShuangpinAdapter();
    if (adapter.usesSemicolon && ch === ';' && this.clause) {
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
        return this.onLetter(ch, leftContext);
      }
    }

    this.lastLeftContext = leftContext;
    if (this.clause?.ghostKey) {
      this.flushGhostKey(leftContext);
    }

    const isZh = this.isChineseContext(leftContext);
    const shouldLocalize =
      this.settings.autoPunctuation && isBoundaryPunct(ch) && isZh;

    const currentText = this.clause?.renderedText ?? '';
    const beforeChar = (currentText || leftContext).slice(-1);
    const isNumericOrAsciiDot =
      (ch === '.' || ch === ':' || ch === ',') && /[0-9]/.test(beforeChar);

    const outPunct =
      shouldLocalize && !isNumericOrAsciiDot
        ? CHINESE_PUNCTUATION_MAP[ch] ?? ch
        : ch;

    if (this.clause && this.clause.renderedText.length > 0) {
      const committed = `${this.clause.renderedText.trimEnd()}${outPunct}`;
      this.recordCommittedClause(this.clause);
      this.clause = null;
      this.lastRescoreReq = null;
      this.lastLeftContext = '';
      return this.buildSnapshot(true, committed);
    }

    if (shouldLocalize && !isNumericOrAsciiDot) {
      return this.buildSnapshot(true, outPunct);
    }

    return this.buildSnapshot(false);
  }

  onBackspace(): AndroidEngineSnapshot {
    this.reselect = null;
    if (!this.clause) {
      return this.buildSnapshot(false);
    }

    if (this.clause.ghostKey) {
      this.clause.ghostKey = '';
      this.clause.ghostTouchDist = null;
      if (this.clause.tokens.length === 0) {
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

    if (lastTok.kind === 'space' || lastTok.kind === 'punct') {
      this.clause.tokens.pop();
      this.clause.tokenTouchStreams.pop();
    } else if (
      lastSeg?.lang === 'zh' &&
      lastTok.raw.length >= 2 &&
      lastTok.raw.length % 2 === 0
    ) {
      // Delete 1 full Xiaohe syllable (2 keys = 1 Chinese character) cleanly!
      lastTok.raw = lastTok.raw.slice(0, -2);
      const curStream = this.clause.tokenTouchStreams[lastIdx];
      if (curStream) {
        curStream.length = Math.min(curStream.length, lastTok.raw.length);
      }
      if (!lastTok.raw) {
        this.clause.tokens.pop();
        this.clause.tokenTouchStreams.pop();
      }
    } else {
      lastTok.raw = lastTok.raw.slice(0, -1);
      const curStream = this.clause.tokenTouchStreams[lastIdx];
      if (curStream) {
        curStream.length = Math.min(curStream.length, lastTok.raw.length);
      }
      if (!lastTok.raw) {
        this.clause.tokens.pop();
        this.clause.tokenTouchStreams.pop();
      }
    }

    if (this.clause.tokens.length === 0) {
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
    return this.buildSnapshot(true);
  }

  commit(preserveSpace = false): AndroidEngineSnapshot {
    this.reselect = null;
    if (!this.clause) {
      return this.buildSnapshot(false);
    }
    if (this.clause.ghostKey) {
      this.flushGhostKey();
    }
    const text = preserveSpace
      ? this.clause.renderedText
      : this.clause.renderedText.trimEnd();
    this.recordCommittedClause(this.clause);
    this.clause = null;
    this.lastRescoreReq = null;
    this.lastLeftContext = '';
    return this.buildSnapshot(true, text);
  }

  /**
   * Finish the active composing clause in engine memory while retaining its exact
   * decoded segments inside committedHistory (used when user taps outside composing
   * onto already-committed text).
   */
  clearComposingKeepHistory(): AndroidEngineSnapshot {
    if (this.clause) {
      if (this.clause.ghostKey) {
        this.flushGhostKey();
      }
      this.recordCommittedClause(this.clause);
    }
    this.clause = null;
    this.reselect = null;
    this.lastRescoreReq = null;
    this.lastLeftContext = '';
    this.pendingEnglishAfterSpace = false;
    return this.buildSnapshot(false);
  }

  reset(): AndroidEngineSnapshot {
    this.clause = null;
    this.reselect = null;
    this.committedHistory = [];
    this.lastRescoreReq = null;
    this.lastLeftContext = '';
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

  /**
   * Expand Slot-Machine candidates with:
   * 1. Deeper same-sound homophones (up to 22 chars so organic Honeycomb can grow beyond 3 layers)
   * 2. Spatial nearby-key syllables (e.g. tap between `f` and `d` -> both `fa` AND `da` sectors!)
   * 3. Spatial nearby-key English words for ambiguous taps
   * 4. Confidence-proportional `groupWeight` per sector (`zh:fa` vs `zh:da`, or `zh` vs `en` ~2/3 vs 1/3)
   */
  private buildGroupedHoneycombOptions(
    baseSegments: DecodedSegment[],
    targetSegIdx: number,
    charOffsetInSeg: number,
    preferRight: boolean,
    slot: SlotMachineCandidates,
    tokens?: ClauseToken[],
    tokenTouchStreams?: (TouchKeyDistribution[] | null)[]
  ): {
    options: ReselectOption[];
    optionMeta: ReselectOptionMeta[];
    centerIndex: number;
  } {
    const seg = baseSegments[targetSegIdx];
    const adapter = this.decoder!.getShuangpinAdapter();
    const chars = [...seg.text];
    const isShuangpinZhSeg =
      seg.lang === 'zh' &&
      chars.length > 0 &&
      seg.raw.length === chars.length * 2 &&
      adapter.isCodeString(seg.raw.toLowerCase());
    const targetCharIdx = isShuangpinZhSeg
      ? preferRight
        ? Math.max(0, Math.min(charOffsetInSeg, chars.length - 1))
        : charOffsetInSeg > 0
          ? Math.min(charOffsetInSeg - 1, chars.length - 1)
          : 0
      : 0;
    const primarySyl = isShuangpinZhSeg
      ? seg.raw.slice(targetCharIdx * 2, targetCharIdx * 2 + 2).toLowerCase()
      : seg.raw.length === 2 && adapter.isValidPair(seg.raw.toLowerCase())
        ? seg.raw.toLowerCase()
        : '';

    const primaryZhGroupId = primarySyl ? `zh:${primarySyl}` : 'zh';
    const primaryZhLabel = primarySyl || '中';

    const options: ReselectOption[] = [];
    const optGroupIds: string[] = [];
    const optGroupLabels: string[] = [];
    const optOrigSlotDist: number[] = [];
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
      if (centerDisplayLabel) {
        seenDisplayLabels.add(centerDisplayLabel);
      }
    }
    const centerIndex = 0;

    // Visit remaining Slot-Machine options in center-outward order so the highest-priority
    // option for any display label wins and zero duplicate characters ever enter the Honeycomb!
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
      seenDisplayLabels.add(displayLabel);
      const isEnLike = opt.kind === 'en' || opt.kind === 'raw';
      options.push(opt);
      optGroupIds.push(isEnLike ? 'en' : primaryZhGroupId);
      optGroupLabels.push(isEnLike ? 'EN' : primaryZhLabel);
      optOrigSlotDist.push(Math.abs(origIdx - slot.centerIndex));
    }
    const origSlotCount = options.length;

    const pushOption = (opt: ReselectOption, groupId: string, groupLabel: string) => {
      const displayLabel = (opt.text || opt.replacementText).trim();
      if (!displayLabel || seenDisplayLabels.has(displayLabel)) return;
      seenDisplayLabels.add(displayLabel);
      options.push(opt);
      optGroupIds.push(groupId);
      optGroupLabels.push(groupLabel);
      optOrigSlotDist.push(Number.MAX_SAFE_INTEGER);
    };

    // 1. Expand primary Chinese syllable homophones (up to 22 chars) for rich organic multi-ring growth
    if (isShuangpinZhSeg && primarySyl && adapter.isValidPair(primarySyl)) {
      const extraChars = this.decoder!.getZhCharCandidates(primarySyl).slice(0, 22);
      for (const cand of extraChars) {
        const nextSegText =
          chars.slice(0, targetCharIdx).join('') +
          cand.text +
          chars.slice(targetCharIdx + 1).join('');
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
          },
          primaryZhGroupId,
          primaryZhLabel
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
    const sylDists =
      segDists && isShuangpinZhSeg && targetCharIdx * 2 + 2 <= segDists.length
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
        const isInitCap = seg.text.length > 0 && seg.text[0] >= 'A' && seg.text[0] <= 'Z';
        const enNeighbors: Array<{ word: string; score: number }> = [];
        for (let pos = 0; pos < normWordDists.length; pos++) {
          for (const alt of normWordDists[pos].slice(1)) {
            if (alt.logProb < -3.0 || !/^[a-z]$/.test(alt.key)) continue;
            const probe =
              nearestLower.slice(0, pos) + alt.key + nearestLower.slice(pos + 1);
            const entry = this.lexicon.english[probe];
            if (entry) {
              const display = isInitCap
                ? entry[0][0].toUpperCase() + entry[0].slice(1)
                : entry[0];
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
            'EN'
          );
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
          enTotalWeight = 0.16;
          zhTotalWeight = 0.84;
        } else if (zhGroupIds.length >= 2) {
          // 2+ spatial Chinese groups + substantial English competitor -> 3-way balanced split
          zhTotalWeight = 0.72;
          enTotalWeight = 0.28;
        } else {
          // Real English competitor (e.g. "UI", "code", "make") -> ~2/3 ZH + ~1/3 EN when confident, ~55/45 when uncertain
          zhTotalWeight = seg.uncertain ? 0.55 : 0.68;
          enTotalWeight = 1 - zhTotalWeight;
        }
      } else {
        enTotalWeight = seg.uncertain ? 0.55 : 0.68;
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
      // Preserve Slot-Machine's center-outward ordering for original options, followed by expanded options
      const sorted = [...indices].sort((a, b) => {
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

    return { options, optionMeta, centerIndex };
  }

  openReselect(caretOffsetInClause?: number, force = true): AndroidEngineSnapshot {
    if (!this.decoder || !this.clause) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }
    if (this.clause.ghostKey) {
      this.flushGhostKey();
    }
    const c = this.clause;
    if (c.segments.length === 0) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const caret =
      caretOffsetInClause !== undefined
        ? Math.max(0, Math.min(caretOffsetInClause, c.renderedText.length))
        : c.renderedText.length;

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
    // Fallback Look-Left at end of clause or immediately before a space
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
      undefined,
      { preferRight }
    );

    if (slot.options.length <= 1) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const grouped = this.buildGroupedHoneycombOptions(
      c.segments,
      targetSegIdx,
      charOffsetInSeg,
      preferRight,
      slot,
      c.tokens,
      c.tokenTouchStreams
    );

    const centerOpt = grouped.options[grouped.centerIndex];
    const centerText = centerOpt?.text || seg.text;

    this.reselect = {
      centerText,
      options: grouped.options,
      optionMeta: grouped.optionMeta,
      selectedIndex: grouped.centerIndex,
      centerIndex: grouped.centerIndex,
      baseSegments: cloneSegments(c.segments),
      baseSpans: c.spans.map((sp) => ({ ...sp })),
      baseRenderedText: c.renderedText,
      dirty: false,
    };
    return this.buildSnapshot(true);
  }

  /**
   * Open Honeycomb candidate picker for already-committed text around the tapped caret
   * (`textBefore` immediately left of caret, `textAfter` immediately right of caret).
   * Follows Look-Right-First so the cursor sits cleanly to the LEFT of the selected
   * character (falling back to the character before the cursor at end-of-word/text).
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
    const leftCh = safeBefore.length > 0 ? safeBefore[safeBefore.length - 1] : '';
    const rightCh = safeAfter.length > 0 ? safeAfter[0] : '';
    const isWordChar = (ch: string): boolean =>
      ch.length === 1 && /[\u4e00-\u9fffA-Za-z]/.test(ch);
    const hasLeftWord = isWordChar(leftCh);
    const hasRightWord = isWordChar(rightCh);

    if (!hasLeftWord && !hasRightWord) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    // Look-Right-First: cursor sits to the LEFT of the selected character whenever possible!
    const preferRight = hasRightWord;
    const combined = safeBefore + safeAfter;
    const caret = safeBefore.length;

    let baseSegments: DecodedSegment[] | null = null;
    let baseSpans: RenderedSpan[] | null = null;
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

    // Pass 1: Match recently committed VoidInput clauses (prefer longest match, tie-break newest)
    let bestHistMatch: {
      rec: CommittedClauseRecord;
      startPos: number;
      resolved: { segIdx: number; charOffset: number };
    } | null = null;

    for (let h = this.committedHistory.length - 1; h >= 0; h--) {
      const rec = this.committedHistory[h];
      const needle = rec.renderedText;
      if (!needle) continue;
      if (bestHistMatch && needle.length <= bestHistMatch.rec.renderedText.length) {
        continue;
      }

      let searchFrom = 0;
      while (searchFrom <= combined.length - needle.length) {
        const pos = combined.indexOf(needle, searchFrom);
        if (pos < 0) break;
        const inRange = preferRight
          ? pos <= caret && caret < pos + needle.length
          : pos < caret && caret <= pos + needle.length;
        if (inRange) {
          const resolved = resolveTargetInSpans(
            rec.spans,
            rec.segments,
            caret - pos,
            !preferRight
          );
          if (resolved) {
            bestHistMatch = { rec, startPos: pos, resolved };
            break;
          }
        }
        searchFrom = pos + 1;
      }
    }

    if (bestHistMatch) {
      baseSegments = cloneSegments(bestHistMatch.rec.segments);
      baseSpans = bestHistMatch.rec.spans.map((sp) => ({ ...sp }));
      baseRenderedText = bestHistMatch.rec.renderedText;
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
          baseSegments = cloneSegments(synth.segments);
          baseSpans = synth.spans.map((sp) => ({ ...sp }));
          baseRenderedText = synth.renderedText;
          relCaret = synth.relCaret;
          targetSegIdx = resolved.segIdx;
          charOffsetInSeg = resolved.charOffset;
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
      undefined,
      { preferRight }
    );

    if (slot.options.length <= 1) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const grouped = this.buildGroupedHoneycombOptions(
      baseSegments,
      targetSegIdx,
      charOffsetInSeg,
      preferRight,
      slot,
      historyRef?.tokens,
      historyRef?.tokenTouchStreams
    );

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

    this.reselect = {
      centerText,
      options: grouped.options,
      optionMeta: grouped.optionMeta,
      selectedIndex: grouped.centerIndex,
      centerIndex: grouped.centerIndex,
      baseSegments,
      baseSpans,
      baseRenderedText,
      dirty: false,
      committedTarget: {
        prefixBeforeWindow,
        suffixAfterWindow,
        origWindowText,
        curWindowText: origWindowText,
        curBefore: clampedRelCaret - windowStart,
        curAfter: windowEnd - clampedRelCaret,
        historyRef,
      },
    };
    return this.buildSnapshot(true);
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
    const nextSegments = cloneSegments(baseSegments);
    const firstReplaced = nextSegments[opt.startSegIndex];
    if (!firstReplaced) {
      return null;
    }

    const chosenLang: DecodedSegment['lang'] =
      opt.kind === 'en' ? 'en' : opt.kind === 'raw' ? 'raw' : 'zh';
    const replacementSeg: DecodedSegment = {
      ...firstReplaced,
      raw: opt.raw,
      text: opt.replacementText,
      lang: chosenLang,
      alternatives: Array.from(
        new Set([opt.replacementText, ...firstReplaced.alternatives, opt.raw])
      ),
      selectedIndex: 0,
      uncertain: isInitial ? firstReplaced.uncertain : false,
      userLocked: isInitial ? firstReplaced.userLocked : true,
    };

    const removeCount = opt.endSegIndex - opt.startSegIndex + 1;
    nextSegments.splice(opt.startSegIndex, removeCount, replacementSeg);

    const rendered = renderSegmentsWithSpans(
      nextSegments,
      this.settings.autoSpaceCjkLatin
    );
    return { nextSegments, replacementSeg, rendered };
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
      let edit: AndroidCommittedEdit | undefined;
      if (nextWindowText !== target.curWindowText) {
        edit = {
          deleteBefore: target.curBefore,
          deleteAfter: target.curAfter,
          insertText: nextWindowText,
        };
        target.curWindowText = nextWindowText;
        target.curBefore = nextWindowText.length;
        target.curAfter = 0;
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
      let edit: AndroidCommittedEdit | undefined;
      if (target.curWindowText !== target.origWindowText) {
        edit = {
          deleteBefore: target.curBefore,
          deleteAfter: target.curAfter,
          insertText: target.origWindowText,
        };
      }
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

  selectCandidate(optionIndex: number): AndroidEngineSnapshot {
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

    const built = this.buildReplacementResult(this.reselect.baseSegments, opt, false);
    if (!built) {
      return this.buildSnapshot(false);
    }
    const { nextSegments, replacementSeg, rendered } = built;

    const learnRaw = (opt.learnRaw || replacementSeg.raw).toLowerCase();
    const learnText = opt.learnText || replacementSeg.text;
    if (learnRaw && learnText) {
      this.userLexicon.recordSelection(learnRaw, learnText);
      this.userLexiconDirty = true;
    }
    if (opt.extraLearn?.raw && opt.extraLearn.text) {
      this.userLexicon.recordSelection(
        opt.extraLearn.raw.toLowerCase(),
        opt.extraLearn.text
      );
      this.userLexiconDirty = true;
    }

    if (target) {
      const nextWindowText = this.extractCommittedWindowText(target, rendered.text);
      let edit: AndroidCommittedEdit | undefined;
      if (nextWindowText !== target.curWindowText) {
        edit = {
          deleteBefore: target.curBefore,
          deleteAfter: target.curAfter,
          insertText: nextWindowText,
        };
      }
      if (target.historyRef) {
        target.historyRef.segments = nextSegments;
        target.historyRef.spans = rendered.spans;
        target.historyRef.renderedText = rendered.text;
      }
      this.reselect = null;
      return this.buildSnapshot(true, undefined, edit);
    }

    this.clause!.segments = nextSegments;
    this.clause!.spans = rendered.spans;
    this.clause!.renderedText = this.clause!.trailingSpace
      ? `${rendered.text} `
      : rendered.text;
    this.clause!.tokens = rebuildTokensFromSegments(nextSegments);
    this.clause!.tokenTouchStreams = this.clause!.tokens.map(() => null);
    this.clause!.lastWordTouchStream = [];
    this.clause!.lockedChoices.set(
      `${opt.startSegIndex}:${replacementSeg.raw}`,
      replacementSeg.text
    );
    this.clause!.revision += 1;

    this.reselect = null;
    return this.buildSnapshot(true);
  }

  closeReselect(): AndroidEngineSnapshot {
    return this.cancelPreview();
  }

  private buildRescoreRequest(
    leftContext = this.lastLeftContext,
    pageSummary = this.settings.pageSummary || 'Android',
    model = this.settings.openjevModel || 'qwen2.5-0.5b'
  ): RescoreRequest | null {
    const c = this.clause;
    if (!c || c.segments.length === 0) return null;

    const segInputs: RescoreSegmentInput[] = c.segments.map((s) => ({
      id: s.id,
      raw: s.raw,
      text: s.text,
      lang: s.lang,
      alternatives: s.alternatives,
      uncertain: s.uncertain,
      userLocked: s.userLocked,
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
    }));

    return {
      requestId: `android-${++this.requestCounter}`,
      pageSummary,
      domainKind: 'generic',
      leftContext: leftContext.slice(-220),
      segments: segInputs,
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

  private applySegmentPatches(
    patches: ReadonlyArray<{ segmentId: string; newText: string; confidence?: number }>,
    confirmations?: ReadonlyArray<{ segmentId: string; confidence: number }>
  ): boolean {
    const c = this.clause;
    if (!c) return false;

    let changed = false;
    for (const patch of patches) {
      const seg = c.segments.find((s) => s.id === patch.segmentId);
      if (!seg || seg.userLocked) continue;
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
        seg.selectedIndex = seg.alternatives.indexOf(patch.newText);
        seg.uncertain = false;
        if (patch.confidence !== undefined) {
          seg.aiResolved = true;
          seg.aiPass2Verified = true;
          seg.aiConfidence = patch.confidence;
        }
        changed = true;
      }
    }

    if (confirmations) {
      for (const conf of confirmations) {
        const seg = c.segments.find((s) => s.id === conf.segmentId);
        if (seg && !seg.userLocked && conf.confidence >= this.settings.openjevMinConfidence) {
          seg.uncertain = false;
          seg.aiResolved = true;
          seg.aiPass2Verified = true;
          seg.aiConfidence = conf.confidence;
        }
      }
    }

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
    pageSummary = this.settings.pageSummary || 'Android'
  ): boolean {
    if (!this.clause || this.clause.segments.length === 0 || this.reselect) {
      return false;
    }
    const req = this.buildRescoreRequest(leftContext, pageSummary);
    if (!req) return false;
    const patches = rescoreHeuristically(req);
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

  buildOpenJevScoreRequest(
    leftContext: string,
    pageSummary = this.settings.pageSummary || 'Android',
    model = this.settings.openjevModel || 'qwen2.5-0.5b'
  ): { revision: number; body: Record<string, unknown> } | null {
    const c = this.clause;
    if (!c || c.segments.length === 0) return null;
    this.lastLeftContext = leftContext;

    const req = this.buildRescoreRequest(leftContext, pageSummary, model);
    if (!req) return null;

    const targets = getOpenJevTargetSlots(req);
    if (targets.length === 0) return null;

    const body = buildOpenJevRequest(req, model);
    if (!body) return null;
    this.lastRescoreReq = req;
    return { revision: c.revision, body: body as unknown as Record<string, unknown> };
  }

  applyOpenJevScoreResponse(
    expectedRevision: number,
    rawOpenJevJson: unknown
  ): AndroidEngineSnapshot | null {
    const c = this.clause;
    if (!c || !this.lastRescoreReq || c.revision !== expectedRevision) {
      return null;
    }

    const parsed =
      rawOpenJevJson == null
        ? null
        : parseOpenJevResponseWithConfirmations(
            rawOpenJevJson,
            this.lastRescoreReq,
            this.settings.openjevMinConfidence
          );
    if (!parsed) {
      // OpenJev failed/timed out or returned invalid schema -> instant 0-MB heuristic fallback!
      this.applyHeuristicOffline(
        this.lastRescoreReq.leftContext,
        this.lastRescoreReq.pageSummary
      );
      return this.buildSnapshot(true);
    }

    this.applySegmentPatches(parsed.patches, parsed.confirmations);
    return this.buildSnapshot(true);
  }
}

// Mount global JSON-RPC singleton for QuickJS on Android
const engine = new AndroidVoidInputEngine();

const rpc = {
  init(lexiconJson: string, userLexiconJson?: string, settingsJson?: string): string {
    const lex = JSON.parse(lexiconJson) as LexiconData;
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
    const spec = SHUANGPIN_SCHEMES[resolved];
    return JSON.stringify({
      id: spec.id,
      name: spec.name,
      shortName: spec.shortName,
      usesSemicolon: spec.usesSemicolon,
      keyHints: spec.keyHints,
    });
  },
  exportUserLexicon(): string {
    return JSON.stringify(engine.exportUserLexicon());
  },
  onLetter(ch: string, leftContext = '', touchDistJson?: string): string {
    const dist = touchDistJson ? (JSON.parse(touchDistJson) as TouchKeyDistribution) : null;
    return JSON.stringify(engine.onLetter(ch, leftContext, dist));
  },
  onSpace(leftContext = ''): string {
    return JSON.stringify(engine.onSpace(leftContext));
  },
  onPunctuation(ch: string, leftContext = ''): string {
    return JSON.stringify(engine.onPunctuation(ch, leftContext));
  },
  onBackspace(): string {
    return JSON.stringify(engine.onBackspace());
  },
  commit(preserveSpace = false): string {
    return JSON.stringify(engine.commit(preserveSpace));
  },
  clearComposingKeepHistory(): string {
    return JSON.stringify(engine.clearComposingKeepHistory());
  },
  reset(): string {
    return JSON.stringify(engine.reset());
  },
  openReselect(caretOffset?: number, force = true): string {
    return JSON.stringify(engine.openReselect(caretOffset, force));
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
  rescoreOffline(leftContext = '', pageSummary = 'Android', expectedRevision?: number): string {
    return JSON.stringify(engine.rescoreOffline(leftContext, pageSummary, expectedRevision));
  },
  buildOpenJevScoreRequest(leftContext = '', pageSummary = 'Android', model?: string): string {
    return JSON.stringify(engine.buildOpenJevScoreRequest(leftContext, pageSummary, model));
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
};

(globalThis as unknown as { VoidInputEngine: typeof rpc }).VoidInputEngine = rpc;

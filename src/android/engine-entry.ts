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
  /** 0..1 relative probability rank (higher = placed closer to center in Honeycomb!) */
  priority: number;
}

export interface AndroidEngineSnapshot {
  /** Current composing text to pass to InputConnection.setComposingText() */
  composingText: string;
  /** Optional text that should be committed immediately via InputConnection.commitText() */
  commitText?: string;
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
}

interface ReselectState {
  centerText: string;
  options: ReselectOption[];
  selectedIndex: number;
  centerIndex: number;
  baseSegments: DecodedSegment[];
  baseSpans: RenderedSpan[];
  baseRenderedText: string;
  dirty: boolean;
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
  private lexicon: LexiconData | null = null;
  private decoder: JointDecoder | null = null;
  private userLexicon = new UserLexicon();
  private settings: AndroidEngineSettings = { ...DEFAULT_ANDROID_SETTINGS };
  private clause: ActiveAndroidClause | null = null;
  private reselect: ReselectState | null = null;
  private userLexiconDirty = false;
  private lastRescoreReq: RescoreRequest | null = null;
  private lastLeftContext = '';
  private requestCounter = 0;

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
    this.userLexiconDirty = false;
    this.lastRescoreReq = null;
    this.lastLeftContext = '';
  }

  updateSettings(partial: Partial<AndroidEngineSettings>): void {
    const prevScheme = resolveAndroidScheme(this.settings.inputScheme);
    this.settings = { ...this.settings, ...partial };
    const scheme = resolveAndroidScheme(this.settings.inputScheme);
    if (scheme !== prevScheme) {
      this.clause = null;
      this.reselect = null;
      this.lastRescoreReq = null;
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

  private ensureClause(): ActiveAndroidClause {
    if (!this.clause) {
      this.clause = {
        tokens: [],
        lastWordTouchStream: [],
        ghostKey: '',
        ghostTouchDist: null,
        segments: [],
        spans: [],
        renderedText: '',
        trailingSpace: false,
        revision: 0,
        lockedChoices: new Map(),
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
      rendered.text.length > 0 &&
      !/[\u4e00-\u9fff]$/.test(rendered.text);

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
    const last = this.clause.tokens[this.clause.tokens.length - 1];
    if (last && last.kind === 'word') {
      last.raw += g;
      this.clause.lastWordTouchStream.push(gDist);
    } else {
      this.clause.tokens.push({ kind: 'word', raw: g });
      this.clause.lastWordTouchStream = [gDist];
    }
    this.redecodeClause(leftContext);
  }

  private buildSnapshot(
    handled: boolean,
    commitText?: string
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

    // Order Honeycomb options by distance from centerIndex (highest probability closest to center!)
    const reselectOptions: AndroidReselectItem[] = [];
    if (this.reselect) {
      const { options, centerIndex } = this.reselect;
      const orderedIndices: number[] = [];
      // Keep probability-ordered neighbors radiating outward from centerIndex
      for (let step = 0; step < options.length; step++) {
        const below = centerIndex + step;
        if (below >= 0 && below < options.length && !orderedIndices.includes(below)) {
          orderedIndices.push(below);
        }
        const above = centerIndex - step;
        if (above >= 0 && above < options.length && !orderedIndices.includes(above)) {
          orderedIndices.push(above);
        }
      }

      const maxRank = Math.max(1, orderedIndices.length - 1);
      for (let rank = 0; rank < orderedIndices.length; rank++) {
        const origIdx = orderedIndices[rank];
        const opt = options[origIdx];
        reselectOptions.push({
          index: origIdx,
          text: opt.text || opt.replacementText,
          replacementText: opt.replacementText,
          kind: opt.kind === 'en' ? 'en' : opt.kind === 'raw' ? 'raw' : 'zh',
          // Keep center anchor fixed so live previewing never shuffles surrounding hex cells
          isCurrent: origIdx === centerIndex,
          priority: Math.max(0.1, 1 - rank / (maxRank + 1)),
        });
      }
    }

    return {
      composingText: c?.renderedText ?? '',
      commitText,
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
    const c = this.ensureClause();
    const effectiveDist: TouchKeyDistribution =
      touchDist && touchDist.length > 0 ? touchDist : [{ key: ch, logProb: 0 }];

    const lastTok = c.tokens[c.tokens.length - 1];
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
      } else {
        c.tokens.push({ kind: 'word', raw: combined });
        c.lastWordTouchStream = [gDist, effectiveDist];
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
    } else {
      c.tokens.push({ kind: 'word', raw: ch });
      c.lastWordTouchStream = [effectiveDist];
    }
    this.redecodeClause(leftContext);
    return this.buildSnapshot(true);
  }

  onSpace(leftContext = ''): AndroidEngineSnapshot {
    this.reselect = null;
    this.lastLeftContext = leftContext;
    if (!this.clause || (this.clause.tokens.length === 0 && !this.clause.ghostKey)) {
      return this.buildSnapshot(false);
    }

    if (this.clause.ghostKey) {
      this.flushGhostKey(leftContext);
    }

    // Lock in resolved spatial spelling on word boundary before starting next token!
    const lastTok = this.clause.tokens[this.clause.tokens.length - 1];
    if (lastTok && lastTok.kind === 'word' && this.clause.resolvedLastRaw) {
      lastTok.raw = this.clause.resolvedLastRaw;
    }

    if (lastTok && lastTok.kind === 'space') {
      const committed = `${this.clause.renderedText.trimEnd()} `;
      this.clause = null;
      return this.buildSnapshot(true, committed);
    }

    this.clause.tokens.push({ kind: 'space', raw: ' ' });
    this.clause.lastWordTouchStream = [];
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
      this.clause.lastWordTouchStream = [];
    } else if (
      lastSeg?.lang === 'zh' &&
      lastTok.raw.length >= 2 &&
      lastTok.raw.length % 2 === 0
    ) {
      // Delete 1 full Xiaohe syllable (2 keys = 1 Chinese character) cleanly!
      lastTok.raw = lastTok.raw.slice(0, -2);
      this.clause.lastWordTouchStream = this.clause.lastWordTouchStream.slice(0, lastTok.raw.length);
      if (!lastTok.raw) {
        this.clause.tokens.pop();
      }
    } else {
      lastTok.raw = lastTok.raw.slice(0, -1);
      this.clause.lastWordTouchStream = this.clause.lastWordTouchStream.slice(0, lastTok.raw.length);
      if (!lastTok.raw) {
        this.clause.tokens.pop();
      }
    }

    if (this.clause.tokens.length === 0) {
      this.clause = null;
      return this.buildSnapshot(true);
    }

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
    this.clause = null;
    this.lastRescoreReq = null;
    this.lastLeftContext = '';
    return this.buildSnapshot(true, text);
  }

  reset(): AndroidEngineSnapshot {
    this.clause = null;
    this.reselect = null;
    this.lastRescoreReq = null;
    this.lastLeftContext = '';
    return this.buildSnapshot(true);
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

    let targetSegIdx = c.segments.length - 1;
    let charOffsetInSeg = 0;

    for (let i = 0; i < c.spans.length; i++) {
      const sp = c.spans[i];
      if (caret >= sp.start && caret <= sp.end) {
        targetSegIdx = i;
        charOffsetInSeg = Math.max(0, caret - sp.start - 1);
        break;
      }
    }

    const seg = c.segments[targetSegIdx];
    if (!seg || (!force && (!seg.uncertain || seg.userLocked))) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const slot = this.decoder.getSlotMachineCandidatesForClause(
      c.segments,
      targetSegIdx,
      charOffsetInSeg
    );

    if (slot.options.length <= 1) {
      this.reselect = null;
      return this.buildSnapshot(false);
    }

    const centerOpt = slot.options[slot.centerIndex];
    const centerText = centerOpt?.text || seg.text;

    this.reselect = {
      centerText,
      options: slot.options,
      selectedIndex: slot.centerIndex,
      centerIndex: slot.centerIndex,
      baseSegments: cloneSegments(c.segments),
      baseSpans: c.spans.map((sp) => ({ ...sp })),
      baseRenderedText: c.renderedText,
      dirty: false,
    };
    return this.buildSnapshot(true);
  }

  /**
   * Live-preview candidate `optionIndex` while the user drags their finger across
   * Honeycomb hex cells (updates composingText live without locking until release!).
   */
  previewCandidate(optionIndex: number): AndroidEngineSnapshot {
    if (!this.clause || !this.reselect) {
      return this.buildSnapshot(false);
    }
    const opt = this.reselect.options[optionIndex];
    if (!opt) {
      return this.buildSnapshot(false);
    }

    const nextSegments = cloneSegments(this.reselect.baseSegments);
    const firstReplaced = nextSegments[opt.startSegIndex];
    if (!firstReplaced) {
      return this.buildSnapshot(false);
    }

    const chosenLang: DecodedSegment['lang'] =
      opt.kind === 'en' ? 'en' : opt.kind === 'raw' ? 'raw' : 'zh';
    const isInitial = optionIndex === this.reselect.centerIndex;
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

    this.clause.segments = nextSegments;
    this.clause.spans = rendered.spans;
    this.clause.renderedText = this.clause.trailingSpace
      ? `${rendered.text} `
      : rendered.text;

    this.reselect.selectedIndex = optionIndex;
    this.reselect.dirty = !isInitial;
    return this.buildSnapshot(true);
  }

  /** Confirm and lock the currently previewed Honeycomb candidate on finger release. */
  confirmPreview(): AndroidEngineSnapshot {
    if (!this.clause || !this.reselect) {
      return this.buildSnapshot(false);
    }
    const idx = this.reselect.selectedIndex;
    if (!this.reselect.dirty) {
      this.reselect = null;
      return this.buildSnapshot(true);
    }
    return this.selectCandidate(idx);
  }

  /** Cancel live Honeycomb preview and restore the pre-drag composing text cleanly. */
  cancelPreview(): AndroidEngineSnapshot {
    if (!this.clause || !this.reselect) {
      this.reselect = null;
      return this.buildSnapshot(true);
    }
    this.clause.segments = cloneSegments(this.reselect.baseSegments);
    this.clause.spans = this.reselect.baseSpans.map((sp) => ({ ...sp }));
    this.clause.renderedText = this.reselect.baseRenderedText;
    this.reselect = null;
    return this.buildSnapshot(true);
  }

  selectCandidate(optionIndex: number): AndroidEngineSnapshot {
    if (!this.clause || !this.reselect) {
      return this.buildSnapshot(false);
    }
    const opt = this.reselect.options[optionIndex];
    if (!opt) {
      return this.buildSnapshot(false);
    }

    const nextSegments = cloneSegments(this.reselect.baseSegments);
    const firstReplaced = nextSegments[opt.startSegIndex];
    if (!firstReplaced) {
      return this.buildSnapshot(false);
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
      uncertain: false,
      userLocked: true,
    };

    const removeCount = opt.endSegIndex - opt.startSegIndex + 1;
    nextSegments.splice(opt.startSegIndex, removeCount, replacementSeg);

    const rendered = renderSegmentsWithSpans(
      nextSegments,
      this.settings.autoSpaceCjkLatin
    );

    this.clause.segments = nextSegments;
    this.clause.spans = rendered.spans;
    this.clause.renderedText = this.clause.trailingSpace
      ? `${rendered.text} `
      : rendered.text;
    this.clause.tokens = rebuildTokensFromSegments(nextSegments);
    this.clause.lastWordTouchStream = [];
    this.clause.lockedChoices.set(
      `${opt.startSegIndex}:${replacementSeg.raw}`,
      replacementSeg.text
    );
    this.clause.revision += 1;

    if (replacementSeg.raw && replacementSeg.text) {
      this.userLexicon.recordSelection(
        replacementSeg.raw.toLowerCase(),
        replacementSeg.text
      );
      this.userLexiconDirty = true;
    }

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
  reset(): string {
    return JSON.stringify(engine.reset());
  },
  openReselect(caretOffset?: number, force = true): string {
    return JSON.stringify(engine.openReselect(caretOffset, force));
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

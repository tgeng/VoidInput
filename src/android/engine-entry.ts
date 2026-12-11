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
import { UserLexicon } from '../core/user-lexicon';
import { isCompleteXiaoheSequence } from '../core/xiaohe';
import {
  CHINESE_PUNCTUATION_MAP,
  isCasingOnlyEnSegment,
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
  inputScheme: 'xiaohe' | 'quanpin' | 'ziranma' | 'ms_shuangpin';
  openjevMinConfidence: number;
}

export interface AndroidReselectItem {
  index: number;
  text: string;
  kind: 'en' | 'zh' | 'raw';
  isCurrent: boolean;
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
  /** Candidate reel options (populated only when reselectActive is true) */
  reselectOptions: AndroidReselectItem[];
  reselectSelectedIndex: number;
  reselectActive: boolean;
  /** Monotonic clause revision for out-of-band OpenJev coalescing */
  revision: number;
  /** Whether this clause has uncertain targets suitable for async OpenJev rescoring */
  needsRescore: boolean;
  /** Serialized UserLexicon JSON when dirty after manual candidate selection */
  userLexiconDirty?: boolean;
}

interface ActiveAndroidClause {
  tokens: ClauseToken[];
  ghostKey: string;
  segments: DecodedSegment[];
  spans: RenderedSpan[];
  renderedText: string;
  trailingSpace: boolean;
  revision: number;
  lockedChoices: Map<string, string>;
}

interface ReselectState {
  options: ReselectOption[];
  selectedIndex: number;
  baseSegments: DecodedSegment[];
}

const DEFAULT_ANDROID_SETTINGS: AndroidEngineSettings = {
  autoPunctuation: true,
  autoSpaceCjkLatin: true,
  inputScheme: 'xiaohe',
  openjevMinConfidence: 0.75,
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
 * (and tested directly under Vitest / Node) with 100% shared JointDecoder + UserLexicon logic.
 */
export class AndroidVoidInputEngine {
  private decoder: JointDecoder | null = null;
  private userLexicon = new UserLexicon();
  private settings: AndroidEngineSettings = { ...DEFAULT_ANDROID_SETTINGS };
  private clause: ActiveAndroidClause | null = null;
  private reselect: ReselectState | null = null;
  private userLexiconDirty = false;
  private lastRescoreReq: RescoreRequest | null = null;
  private requestCounter = 0;

  init(
    lexicon: LexiconData,
    userLexiconData?: UserLexiconData | null,
    settings?: Partial<AndroidEngineSettings>
  ): void {
    this.userLexicon = new UserLexicon();
    if (userLexiconData) {
      this.userLexicon.load(userLexiconData);
    }
    this.decoder = new JointDecoder(lexicon, this.userLexicon);
    this.settings = { ...DEFAULT_ANDROID_SETTINGS, ...(settings ?? {}) };
    this.clause = null;
    this.reselect = null;
    this.userLexiconDirty = false;
  }

  updateSettings(partial: Partial<AndroidEngineSettings>): void {
    this.settings = { ...this.settings, ...partial };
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
        ghostKey: '',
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

  private redecodeClause(): void {
    if (!this.decoder || !this.clause) return;
    const c = this.clause;
    if (c.tokens.length === 0) {
      c.segments = [];
      c.spans = [];
      c.renderedText = '';
      c.trailingSpace = false;
      c.revision += 1;
      return;
    }

    const decoded = this.decoder.decodeClause(c.tokens, {
      autoPunctuation: this.settings.autoPunctuation,
      autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
    });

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
  }

  private flushGhostKey(): void {
    if (!this.clause || !this.clause.ghostKey) return;
    const g = this.clause.ghostKey;
    this.clause.ghostKey = '';
    const last = this.clause.tokens[this.clause.tokens.length - 1];
    if (last && last.kind === 'word') {
      last.raw += g;
    } else {
      this.clause.tokens.push({ kind: 'word', raw: g });
    }
    this.redecodeClause();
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
          !isCasingOnlyEnSegment(seg)
        ) {
          uncertainRanges.push([span.start, span.end]);
          needsRescore = true;
        }
      }
    }

    const reselectOptions: AndroidReselectItem[] = this.reselect
      ? this.reselect.options.map((opt, idx) => ({
          index: idx,
          text: opt.replacementText,
          kind: opt.kind === 'en' ? 'en' : opt.kind === 'raw' ? 'raw' : 'zh',
          isCurrent: idx === this.reselect!.selectedIndex,
        }))
      : [];

    return {
      composingText: c?.renderedText ?? '',
      commitText,
      handled,
      ghostKey: c?.ghostKey ?? '',
      uncertainRanges,
      reselectOptions,
      reselectSelectedIndex: this.reselect?.selectedIndex ?? 0,
      reselectActive: Boolean(this.reselect && reselectOptions.length > 1),
      revision: c?.revision ?? 0,
      needsRescore,
      userLexiconDirty: this.userLexiconDirty || undefined,
    };
  }

  onLetter(ch: string, _leftContext = ''): AndroidEngineSnapshot {
    if (!this.decoder || !isLetter(ch)) {
      return this.buildSnapshot(false);
    }

    // Typing a new letter dismisses open reselect reel
    this.reselect = null;
    const c = this.ensureClause();

    // Hold 1st lowercase Xiaohe key in ghostKey ONLY when starting a new Xiaohe syllable
    // right after an empty token or complete Chinese Xiaohe sequence (zero jitter!)
    const lastTok = c.tokens[c.tokens.length - 1];
    const isLower = ch >= 'a' && ch <= 'z';

    if (c.ghostKey) {
      const combined = c.ghostKey + ch;
      c.ghostKey = '';
      if (lastTok && lastTok.kind === 'word') {
        lastTok.raw += combined;
      } else {
        c.tokens.push({ kind: 'word', raw: combined });
      }
      this.redecodeClause();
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
          isCompleteXiaoheSequence(lastTok.raw)));

    if (canHoldOddGhost) {
      c.ghostKey = ch;
      return this.buildSnapshot(true);
    }

    if (lastTok && lastTok.kind === 'word') {
      lastTok.raw += ch;
    } else {
      c.tokens.push({ kind: 'word', raw: ch });
    }
    this.redecodeClause();
    return this.buildSnapshot(true);
  }

  onSpace(_leftContext = ''): AndroidEngineSnapshot {
    this.reselect = null;
    if (!this.clause || (this.clause.tokens.length === 0 && !this.clause.ghostKey)) {
      return this.buildSnapshot(false);
    }

    if (this.clause.ghostKey) {
      this.flushGhostKey();
    }

    const lastTok = this.clause.tokens[this.clause.tokens.length - 1];
    if (lastTok && lastTok.kind === 'space') {
      // Double-space commits active clause with a single space
      const committed = `${this.clause.renderedText.trimEnd()} `;
      this.clause = null;
      return this.buildSnapshot(true, committed);
    }

    this.clause.tokens.push({ kind: 'space', raw: ' ' });
    this.redecodeClause();
    return this.buildSnapshot(true);
  }

  onPunctuation(ch: string, leftContext = ''): AndroidEngineSnapshot {
    this.reselect = null;
    if (!this.decoder) {
      return this.buildSnapshot(false);
    }

    if (this.clause?.ghostKey) {
      this.flushGhostKey();
    }

    const isZh = this.isChineseContext(leftContext);
    const shouldLocalize =
      this.settings.autoPunctuation && isBoundaryPunct(ch) && isZh;

    // Keep decimal points / URLs / code symbols ASCII right after digits or pure Latin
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
    } else if (
      lastSeg?.lang === 'zh' &&
      lastTok.raw.length >= 2 &&
      lastTok.raw.length % 2 === 0 &&
      isCompleteXiaoheSequence(lastTok.raw)
    ) {
      // Delete 1 full Xiaohe syllable (2 keys = 1 Chinese character) cleanly!
      lastTok.raw = lastTok.raw.slice(0, -2);
      if (!lastTok.raw) {
        this.clause.tokens.pop();
      }
    } else {
      lastTok.raw = lastTok.raw.slice(0, -1);
      if (!lastTok.raw) {
        this.clause.tokens.pop();
      }
    }

    // Clear locked choices that exceed new token count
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
    return this.buildSnapshot(true, text);
  }

  reset(): AndroidEngineSnapshot {
    this.clause = null;
    this.reselect = null;
    this.lastRescoreReq = null;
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

    this.reselect = {
      options: slot.options,
      selectedIndex: slot.centerIndex,
      baseSegments: cloneSegments(c.segments),
    };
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
    this.clause.lockedChoices.set(
      `${opt.startSegIndex}:${replacementSeg.raw}`,
      replacementSeg.text
    );
    this.clause.revision += 1;

    // Learn user's explicit selection into UserLexicon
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
    this.reselect = null;
    return this.buildSnapshot(true);
  }

  /**
   * Build an OpenJev System One `/v1/system_one/score` JSON request payload for the
   * active clause (Kotlin sends the HTTP POST off the UI thread!).
   */
  buildOpenJevScoreRequest(
    leftContext: string,
    pageSummary = 'Android',
    model = 'qwen2.5-0.5b'
  ): { revision: number; body: Record<string, unknown> } | null {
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
    }));

    const req: RescoreRequest = {
      requestId: `android-${++this.requestCounter}`,
      pageSummary,
      domainKind: 'generic',
      leftContext: leftContext.slice(-220),
      segments: segInputs,
      settings: {
        aiBackend: 'openjev',
        ollamaUrl: '',
        ollamaModel: '',
        openjevModel: model,
        openjevMinConfidence: this.settings.openjevMinConfidence,
      },
    };

    const targets = getOpenJevTargetSlots(req);
    if (targets.length === 0) return null;

    const body = buildOpenJevRequest(req, model);
    if (!body) return null;
    this.lastRescoreReq = req;
    return { revision: c.revision, body: body as unknown as Record<string, unknown> };
  }

  /**
   * Apply a raw OpenJev `/v1/system_one/score` JSON response safely (0% hallucination,
   * strictly inside segment.alternatives, skips userLocked segments, rejects stale revisions).
   */
  applyOpenJevScoreResponse(
    expectedRevision: number,
    rawOpenJevJson: unknown
  ): AndroidEngineSnapshot | null {
    const c = this.clause;
    if (!c || !this.lastRescoreReq || c.revision !== expectedRevision) {
      return null;
    }

    const parsed = parseOpenJevResponseWithConfirmations(
      rawOpenJevJson,
      this.lastRescoreReq,
      this.settings.openjevMinConfidence
    );
    if (!parsed) {
      return this.buildSnapshot(true);
    }

    let changed = false;
    for (const patch of parsed.patches) {
      const seg = c.segments.find((s) => s.id === patch.segmentId);
      if (!seg || seg.userLocked) continue;
      if (!seg.alternatives.includes(patch.newText)) continue;
      if (seg.text !== patch.newText) {
        seg.text = patch.newText;
        seg.selectedIndex = seg.alternatives.indexOf(patch.newText);
        seg.uncertain = false;
        changed = true;
      }
    }

    for (const conf of parsed.confirmations) {
      const seg = c.segments.find((s) => s.id === conf.segmentId);
      if (seg && !seg.userLocked && conf.confidence >= this.settings.openjevMinConfidence) {
        seg.uncertain = false;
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
  exportUserLexicon(): string {
    return JSON.stringify(engine.exportUserLexicon());
  },
  onLetter(ch: string, leftContext = ''): string {
    return JSON.stringify(engine.onLetter(ch, leftContext));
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
  selectCandidate(optionIndex: number): string {
    return JSON.stringify(engine.selectCandidate(optionIndex));
  },
  closeReselect(): string {
    return JSON.stringify(engine.closeReselect());
  },
  buildOpenJevScoreRequest(leftContext = '', pageSummary = 'Android'): string {
    return JSON.stringify(engine.buildOpenJevScoreRequest(leftContext, pageSummary));
  },
  applyOpenJevScoreResponse(expectedRevision: number, rawResponseJson: string): string {
    const res = engine.applyOpenJevScoreResponse(
      expectedRevision,
      JSON.parse(rawResponseJson)
    );
    return JSON.stringify(res);
  },
};

(globalThis as unknown as { VoidInputEngine: typeof rpc }).VoidInputEngine = rpc;

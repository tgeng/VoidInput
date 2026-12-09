import { rescoreHeuristically } from '../ai/heuristic-rescorer';
import {
  JointDecoder,
  renderSegmentsWithSpans,
  type ClauseInitialSegmentSnapshot,
  type ClauseToken,
  type EditedClauseLearnItem,
  type RenderedSpan,
  type ReselectOption,
  type SurfacedUserWord,
} from '../core/decoder';
import { createFallbackLexicon, loadLexiconFromUrl } from '../core/lexicon-loader';
import { UserLexicon } from '../core/user-lexicon';
import { extractWebpageContext } from '../context/extractor';
import { CHINESE_PUNCTUATION_MAP, DEFAULT_SETTINGS } from '../shared/constants';
import type { DebugLogSnapshot, RuntimeMessage, TabImeStateSnapshot } from '../shared/messages';
import { loadSettings, loadUserLexicon, saveUserLexicon } from '../shared/storage';
import type {
  DecodedSegment,
  HotwordBundle,
  LexiconData,
  RescorePatch,
  RescoreRequest,
  RescoreResponse,
  RescoreSpanPatch,
  VoidInputSettings,
} from '../shared/types';
import { CaretIndicator, getRangeClientRect } from './caret-indicator';
import { EditorAdapter } from './editor-adapter';
import { ReselectBar } from './reselect-bar';
import { AppStateManager, ShiftTapDetector } from './state';

const MAX_HISTORY_CLAUSES_PER_ELEMENT = 50;
const CONTEXT_REFRESH_COOLDOWN_MS = 4000;
const MAX_DEBUG_LOG_EVENTS = 80;

export interface ActiveClause {
  element: HTMLElement;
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
  /** Pre-edit segment snapshot captured ONCE before the first manual correction on this clause */
  initialSnapshot?: ClauseInitialSegmentSnapshot[];
  /** Learned UserLexicon words that surfaced in Layer 1 on this clause (for mistake demotion) */
  surfacedUserWords?: SurfacedUserWord[];
  /** True when this clause has pending manual edits awaiting debounced final-state learning */
  learningDirty?: boolean;
  /** Last learnings committed from THIS clause so subsequent re-edits rewind intermediate drafts */
  lastCommittedLearnings?: EditedClauseLearnItem[];
}

interface ReselectPreviewSession {
  clause: ActiveClause;
  targetSegIndex: number;
  targetCharOffset: number;
  baseSegments: DecodedSegment[];
  baseSpans: RenderedSpan[];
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
}

export interface VoidInputControllerOptions {
  doc?: Document;
  lexicon?: LexiconData;
  lexiconUrl?: string;
  settings?: Partial<VoidInputSettings>;
  /** Optional custom Layer 2 transport (defaults to chrome.runtime.sendMessage -> local heuristic) */
  rescoreTransport?: (req: RescoreRequest) => Promise<RescoreResponse>;
  /** Idle window threshold before applying Layer 2 DOM patches (default 450ms) */
  idlePatchWindowMs?: number;
  /** Debounce delay before flushing manual-edit self-learning for a clause (default 1500ms) */
  learningFlushDelayMs?: number;
}

function isLetterKey(key: string): boolean {
  return key.length === 1 && /^[a-zA-Z]$/.test(key);
}

const CODING_ASCII_AFTER_LATIN = new Set(['.', ':', '(', ')', '<', '>', ';', '\\']);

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
      asciiDepth++;
    } else if (ch === asciiOpen) {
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

function isDropdownExpanded(el: HTMLElement): boolean {
  if (el.getAttribute('aria-expanded') === 'true') return true;
  const role = el.getAttribute('role');
  if (role === 'combobox' && el.getAttribute('aria-controls')) {
    const controlled = el.ownerDocument?.getElementById(el.getAttribute('aria-controls')!);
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
  private readonly customTransport?: (req: RescoreRequest) => Promise<RescoreResponse>;
  private readonly idlePatchWindowMs: number;
  private readonly learningFlushDelayMs: number;
  private readonly initialSettingsOverride?: Partial<VoidInputSettings>;
  private readonly userLexicon = new UserLexicon();

  /** Persistent spell-check-like history of committed clauses per editable element */
  private readonly clauseHistory = new WeakMap<HTMLElement, ActiveClause[]>();
  /** Clauses with manual edits awaiting debounced final-state self-learning */
  private readonly pendingLearningClauses = new Set<ActiveClause>();

  private settings: VoidInputSettings;
  private decoder: JointDecoder;
  private hotwords: HotwordBundle;
  private activeElement: HTMLElement | null = null;
  private activeClause: ActiveClause | null = null;
  private previewSession: ReselectPreviewSession | null = null;

  private lastKeystrokeAt = 0;
  private lastNavWasVertical = false;
  private suppressSelectionSync = false;
  private suppressSelectionSyncUntil = 0;
  private lastProgrammaticCaret: { element: HTMLElement; offset: number } | null = null;
  private suppressPreviewCloseUntil = 0;
  private pendingEnglishSwitch: { element: HTMLElement; offset: number } | null = null;
  private lastContextRefreshAt = 0;
  private lastContextUrl = '';
  private contextIdleHandle: number | null = null;

  private rescoreTimer: ReturnType<typeof setTimeout> | null = null;
  private idlePatchTimer: ReturnType<typeof setTimeout> | null = null;
  private learningFlushTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly pendingPatches = new Map<
    ActiveClause,
    {
      clause: ActiveClause;
      revision: number;
      patches: RescorePatch[];
      spanPatches?: RescoreSpanPatch[];
      triggerPass2?: boolean;
    }
  >();
  private lastBackendUsed?: string;
  private lastLatencyMs?: number;
  private lastConfirmAt = 0;
  private readonly debugEvents: string[] = [];
  private mounted = false;

  constructor(options: VoidInputControllerOptions = {}) {
    this.doc = options.doc ?? document;
    this.initialSettingsOverride = options.settings;
    this.settings = { ...DEFAULT_SETTINGS, ...(options.settings ?? {}) };
    this.idlePatchWindowMs = options.idlePatchWindowMs ?? 450;
    this.learningFlushDelayMs = options.learningFlushDelayMs ?? 1500;
    this.customTransport = options.rescoreTransport;

    this.decoder = new JointDecoder(options.lexicon ?? createFallbackLexicon(), this.userLexicon);
    this.hotwords = {
      zhMap: {},
      enMap: {},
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
        if (this.previewSession && this.reselectBar.isVisible()) {
          const opts = this.previewSession.options;
          if (opts.length > 1) {
            const nextIdx = Math.max(
              0,
              Math.min(opts.length - 1, this.previewSession.previewIndex + delta)
            );
            if (nextIdx !== this.previewSession.previewIndex) {
              this.applyPreviewOption(this.previewSession, nextIdx);
            }
          }
        }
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
    if (this.activeClause?.ghostKey) {
      this.flushGhostKeyToClause();
    }
    if (this.reselectBar.isVisible()) {
      this.confirmPreviewSession();
    } else {
      this.syncReselectBarWithCaret({ force: true });
    }
  }

  async init(): Promise<void> {
    if (this.mounted) return;
    this.mounted = true;

    try {
      const [storedSettings, storedUserLexicon] = await Promise.all([
        loadSettings(),
        loadUserLexicon(),
      ]);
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
    this.refreshWebpageContextNow(this.doc.activeElement);

    // Attach DOM listeners in capture phase so we intercept cleanly before host frameworks
    this.doc.addEventListener('focusin', this.onFocusIn, true);
    this.doc.addEventListener('focusout', this.onFocusOut, true);
    this.doc.addEventListener('keydown', this.onKeyDown, true);
    this.doc.addEventListener('keyup', this.onKeyUp, true);
    this.doc.addEventListener('selectionchange', this.onSelectionChange, true);
    this.doc.addEventListener('mousedown', this.onMouseDown, true);
    this.doc.defaultView?.addEventListener('scroll', this.onViewportChange, true);
    this.doc.defaultView?.addEventListener('resize', this.onViewportChange, true);

    if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
      chrome.runtime.onMessage.addListener(this.onRuntimeMessage);
    }

    if (this.editorAdapter.isEditableElement(this.doc.activeElement)) {
      this.handleElementFocused(this.doc.activeElement);
    }
  }

  destroy(): void {
    if (!this.mounted) return;
    this.mounted = false;

    this.flushPendingLearnings(true);
    this.clearTimers();
    this.doc.removeEventListener('focusin', this.onFocusIn, true);
    this.doc.removeEventListener('focusout', this.onFocusOut, true);
    this.doc.removeEventListener('keydown', this.onKeyDown, true);
    this.doc.removeEventListener('keyup', this.onKeyUp, true);
    this.doc.removeEventListener('selectionchange', this.onSelectionChange, true);
    this.doc.removeEventListener('mousedown', this.onMouseDown, true);
    this.doc.defaultView?.removeEventListener('scroll', this.onViewportChange, true);
    this.doc.defaultView?.removeEventListener('resize', this.onViewportChange, true);

    if (typeof chrome !== 'undefined' && chrome.runtime?.onMessage) {
      chrome.runtime.onMessage.removeListener(this.onRuntimeMessage);
    }

    this.caretIndicator.destroy();
    this.reselectBar.destroy();
  }

  async loadLexiconAsync(url: string): Promise<void> {
    const data = await loadLexiconFromUrl(url);
    this.decoder = new JointDecoder(data, this.userLexicon);
    this.decoder.setHotwords(this.hotwords);
  }

  applySettings(next: VoidInputSettings): void {
    this.settings = { ...DEFAULT_SETTINGS, ...next };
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
      : 'none';
    return {
      version,
      scopeKey: this.stateManager.getScopeKey(),
      editorTag,
      isContentEditable: Boolean(el?.isContentEditable),
      active: this.stateManager.isActive(),
      events: [...this.debugEvents],
    };
  }

  getActiveClause(): ActiveClause | null {
    return this.activeClause;
  }

  getTrackedClauses(el: HTMLElement): ActiveClause[] {
    const list: ActiveClause[] = [];
    if (this.activeClause && this.activeClause.element === el) {
      list.push(this.activeClause);
    }
    const hist = this.clauseHistory.get(el);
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
    if (this.previewSession) {
      this.confirmPreviewSession();
    }
    if (this.activeClause) {
      this.commitActiveClause();
    }
    const nextActive =
      typeof explicitActive === 'boolean' ? explicitActive : !this.stateManager.isActive();
    await this.stateManager.setActive(nextActive, {
      title: this.doc.title || undefined,
    });

    if (this.activeElement) {
      const mode = this.stateManager.getEffectiveMode(this.activeElement);
      this.caretIndicator.showPulse(this.activeElement, mode, this.settings.caretIndicatorStyle);
    }
    return this.getStateSnapshot();
  }

  private refreshWebpageContextNow(target: Element | null): void {
    try {
      this.hotwords = extractWebpageContext(this.doc, target, this.settings.customHotwords);
      this.decoder.setHotwords(this.hotwords);
      this.lastContextRefreshAt = Date.now();
      this.lastContextUrl = this.doc.location?.href || this.doc.URL || '';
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
    if (this.idlePatchTimer !== null) {
      clearTimeout(this.idlePatchTimer);
      this.idlePatchTimer = null;
    }
    if (this.learningFlushTimer !== null) {
      clearTimeout(this.learningFlushTimer);
      this.learningFlushTimer = null;
    }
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
      if (hist.length > MAX_HISTORY_CLAUSES_PER_ELEMENT) {
        hist.splice(0, hist.length - MAX_HISTORY_CLAUSES_PER_ELEMENT);
      }
    }
  }

  /** Shift anchorOffset of all tracked clauses after `editedClause` when its length changes */
  private shiftSubsequentClauses(editedClause: ActiveClause, delta: number): void {
    if (delta === 0) return;
    const all = this.getTrackedClauses(editedClause.element);
    for (const c of all) {
      if (c === editedClause) continue;
      if (c.anchorOffset > editedClause.anchorOffset) {
        c.anchorOffset = Math.max(0, c.anchorOffset + delta);
      }
    }
  }

  /** Verify clause anchor matches current DOM text; attempt bounded re-anchor if user edited earlier text */
  private ensureClauseSyncedWithDom(clause: ActiveClause, fullText: string): boolean {
    if (!clause.renderedText) return clause.renderedLength === 0;
    const normFull = fullText.replace(/\u00A0/g, ' ');
    const expected = clause.renderedText.replace(/\u00A0/g, ' ');
    const exactSlice = normFull.slice(clause.anchorOffset, clause.anchorOffset + expected.length);
    if (exactSlice === expected) {
      clause.renderedLength = expected.length;
      return true;
    }

    // Bounded local search within ±96 chars to recover from native edits earlier in the box
    const searchStart = Math.max(0, clause.anchorOffset - 96);
    const searchEnd = Math.min(normFull.length, clause.anchorOffset + expected.length + 96);
    const windowStr = normFull.slice(searchStart, searchEnd);
    const foundIdx = windowStr.indexOf(expected);
    if (foundIdx >= 0) {
      clause.anchorOffset = searchStart + foundIdx;
      clause.renderedLength = expected.length;
      return true;
    }

    return false;
  }

  private handleElementFocused(el: HTMLElement): void {
    if (this.activeElement !== el) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      this.commitActiveClause();
      this.flushPendingLearnings();
      this.reselectBar.hide();
      this.activeElement = el;
    }

    this.scheduleWebpageContextRefresh(el);
    const mode = this.stateManager.getEffectiveMode(el);
    this.caretIndicator.showPulse(el, mode, this.settings.caretIndicatorStyle);
    this.updateHighlightsForElement(el);
  }

  private readonly onFocusIn = (e: FocusEvent): void => {
    const target = e.target;
    if (this.editorAdapter.isEditableElement(target)) {
      this.handleElementFocused(target);
    }
  };

  private readonly onFocusOut = (e: FocusEvent): void => {
    if (e.target === this.activeElement) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      this.commitActiveClause();
      this.flushPendingLearnings();
      this.reselectBar.hide();
      this.caretIndicator.hide();
      this.activeElement = null;
    }
  };

  private repositionReselectDrum(el: HTMLElement): void {
    if (!this.reselectBar.isVisible()) return;
    if (this.previewSession) {
      const { clause, highlightRelStart, highlightRelEnd } = this.previewSession;
      const rect = getRangeClientRect(
        el,
        clause.anchorOffset + highlightRelStart,
        clause.anchorOffset + highlightRelEnd
      );
      if (rect) {
        this.reselectBar.updatePosition(rect);
        return;
      }
    }
    this.reselectBar.updatePosition(el);
  }

  private readonly onMouseDown = (e: MouseEvent): void => {
    // CRITICAL: Capture-phase document mousedown MUST ignore clicks inside the Slot-Machine
    // ReselectBar Shadow DOM, otherwise `confirmPreviewSession()` clears `previewSession`
    // before the clicked candidate's own handler executes!
    const barHost = this.reselectBar.getHostElement();
    if (
      barHost &&
      (e.target === barHost ||
        (typeof e.composedPath === 'function' && e.composedPath().includes(barHost)))
    ) {
      return;
    }

    this.shiftDetector.cancel();
    this.reselectShiftDetector.cancel();
    this.lastNavWasVertical = false;
    this.suppressPreviewCloseUntil = 0;
    this.suppressSelectionSyncUntil = 0;
    this.lastProgrammaticCaret = null;
    this.pendingEnglishSwitch = null;
    if (this.activeClause?.ghostKey) {
      this.flushGhostKeyToClause();
    }
    if (this.previewSession) {
      this.confirmPreviewSession();
    }
  };

  private readonly onViewportChange = (): void => {
    if (!this.activeElement) return;
    this.caretIndicator.updatePosition(this.activeElement);
    this.repositionReselectDrum(this.activeElement);
  };

  private readonly onSelectionChange = (): void => {
    if (this.suppressSelectionSync || !this.activeElement) return;
    if (Date.now() < this.suppressSelectionSyncUntil) {
      this.caretIndicator.updatePosition(this.activeElement);
      return;
    }
    this.caretIndicator.updatePosition(this.activeElement);

    // If user moved caret outside the active preview target, auto-confirm the previewed choice!
    // Ignore Chrome's async selectionchange echo during programmatic ↑/↓ preview replacement.
    if (this.previewSession) {
      if (Date.now() < this.suppressPreviewCloseUntil) {
        this.repositionReselectDrum(this.activeElement);
        return;
      }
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

    if (!this.lastNavWasVertical) {
      this.syncReselectBarWithCaret({ force: false });
    }
  };

  private readonly onRuntimeMessage = (
    message: RuntimeMessage,
    _sender: chrome.runtime.MessageSender,
    sendResponse: (response?: unknown) => void
  ): boolean | void => {
    if (!message || typeof message !== 'object') return;
    if (message.type === 'GET_TAB_IME_STATE') {
      sendResponse(this.getStateSnapshot());
      return;
    }
    if (message.type === 'GET_DEBUG_LOG') {
      sendResponse(this.getDebugLogSnapshot());
      return;
    }
    if (message.type === 'TOGGLE_TAB_IME_STATE') {
      void this.handleToggleActivation(message.payload?.active).then((snap) => {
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
    this.reselectShiftDetector.handleKeyUp(e);
    this.shiftDetector.handleKeyUp(e);
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'Home' || e.key === 'End') {
      this.lastNavWasVertical = false;
      if (this.activeElement) {
        this.caretIndicator.updatePosition(this.activeElement);
        this.syncReselectBarWithCaret({ force: false });
      }
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      if (this.activeElement) {
        this.caretIndicator.updatePosition(this.activeElement);
        this.repositionReselectDrum(this.activeElement);
      }
    }
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    // Never fight an active native OS IME composition (e.g. if user forgot to switch OS keyboard to ABC)
    if (e.isComposing || e.keyCode === 229) {
      return;
    }

    const target = this.editorAdapter.isEditableElement(e.target)
      ? e.target
      : this.activeElement;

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
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      const opened = this.reselectBar.isVisible()
        ? (this.confirmPreviewSession(), true)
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
      return;
    }

    if (!target) return;
    if (this.activeElement !== target) {
      this.handleElementFocused(target);
    }

    // Respect L1/L2/L3 activation mode (inactive or bypassed password/code field passes straight through!)
    const mode = this.stateManager.getEffectiveMode(target);
    if (mode !== 'active') {
      return;
    }

    // Ignore bare modifier presses (Ctrl/Meta/Alt/Shift alone) so resting a finger on Ctrl
    // or starting a shortcut chord NEVER dismisses an open candidate menu or commits the clause!
    if (
      e.key === 'Control' ||
      e.key === 'Meta' ||
      e.key === 'Alt' ||
      e.key === 'Shift'
    ) {
      return;
    }

    // Never intercept OS/browser shortcut chords (Cmd/Ctrl + key)
    if (e.metaKey || e.ctrlKey) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause) {
        this.commitActiveClause();
      }
      return;
    }

    // 1. Slot-Machine candidate reel navigation with bare ↑/↓ (or Alt+↑/↓) when menu is visible!
    // When menu is NOT visible, bare ↑/↓ is NEVER intercepted and sets `lastNavWasVertical = true`
    // so normal multiline line-by-line scrolling never triggers popups.
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (this.previewSession && this.reselectBar.isVisible() && !isDropdownExpanded(target)) {
        const opts = this.previewSession.options;
        if (opts.length > 1) {
          e.preventDefault();
          e.stopPropagation();
          e.stopImmediatePropagation?.();
          const delta = e.key === 'ArrowDown' ? 1 : -1;
          const nextIdx = Math.max(
            0,
            Math.min(opts.length - 1, this.previewSession.previewIndex + delta)
          );
          if (nextIdx !== this.previewSession.previewIndex) {
            this.applyPreviewOption(this.previewSession, nextIdx);
          }
          return;
        }
      }

      // Allow Alt+↑/↓ to force-open and step into English (↑) or Chinese (↓) on any word
      if (e.altKey && !this.reselectBar.isVisible()) {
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
      return;
    }

    if (e.altKey) {
      return;
    }

    // 2. NEVER block ArrowLeft / ArrowRight / Home / End — native cursor movement is sacred!
    // Moving caret away auto-confirms any active candidate preview.
    if (
      e.key === 'ArrowLeft' ||
      e.key === 'ArrowRight' ||
      e.key === 'Home' ||
      e.key === 'End'
    ) {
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
      this.applyPendingPatchesIfAny();
      return;
    }

    // 3. Escape cancels live candidate preview & hides menu, or flushes raw ghost key
    if (e.key === 'Escape') {
      if (this.previewSession || this.reselectBar.isVisible()) {
        e.preventDefault();
        e.stopPropagation();
        this.cancelPreviewSession();
        return;
      }
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      return;
    }

    // 4. Enter confirms active preview (preventing accidental form submit if user was actively previewing)
    // or commits active clause and lets host handle submit/newline natively
    if (e.key === 'Enter') {
      if (this.previewSession) {
        const wasDirty = this.previewSession.dirty;
        this.confirmPreviewSession();
        if (wasDirty) {
          e.preventDefault();
          e.stopPropagation();
          return;
        }
      }
      if (this.activeClause) {
        this.commitActiveClause();
      }
      this.flushPendingLearnings();
      return;
    }

    // 5. Backspace inside active clause (or clear ghost key)
    if (e.key === 'Backspace') {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.handleBackspace(target)) {
        e.preventDefault();
        e.stopPropagation();
      }
      return;
    }

    // 5b. Inside Markdown inline code (`...`) or fenced code blocks (```...```),
    // pass printable keys straight through as verbatim ASCII code (zero Chinese hijack / zero punctuation conversion).
    if (e.key.length === 1 && this.isCaretInsideMarkdownCode(target)) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause) {
        this.commitActiveClause();
      }
      return;
    }

    // 6. Space separates tokens inside active clause (or confirms preview)
    if (e.key === ' ') {
      if (this.previewSession) {
        const wasDirty = this.previewSession.dirty;
        this.confirmPreviewSession();
        if (wasDirty) {
          e.preventDefault();
          e.stopPropagation();
          return;
        }
      }
      if (this.activeClause && this.isCaretAtActiveClauseEnd(target)) {
        e.preventDefault();
        e.stopPropagation();
        this.handleSpaceKey(target);
        return;
      }
      return;
    }

    // 7. Punctuation commits/extends active clause with Chinese punctuation when in Chinese context
    if (isBoundaryPunctuation(e.key)) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.settings.autoPunctuation && this.shouldConvertPunctuation(e.key)) {
        e.preventDefault();
        e.stopPropagation();
        this.handlePunctuationKey(target, e.key);
        return;
      }
      if (this.activeClause) {
        if (e.key === ':') {
          this.restoreGluedLowercaseIfAutoCased(this.activeClause);
        }
        const keepSpace = e.key === '(' || e.key === '<';
        this.commitActiveClause(keepSpace);
      }
      return;
    }

    // 8. Alphabetic keystrokes -> 0ms Layer 1 direct stream!
    if (isLetterKey(e.key)) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      e.preventDefault();
      e.stopPropagation();
      this.handleLetterKey(target, e.key);
      return;
    }

    // 9. Any other printable char (digits, backticks, brackets, operators) commits active clause first
    //    while preserving any explicit Space the user typed before the digit/symbol (e.g. "圆周率是 3.14", "用 `name`").
    if (e.key.length === 1) {
      if (this.previewSession) {
        this.confirmPreviewSession();
      }
      if (this.activeClause) {
        if (/^[0-9/\-_]$/.test(e.key)) {
          this.restoreGluedLowercaseIfAutoCased(this.activeClause);
        }
        this.commitActiveClause(true);
      }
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
      nextSegs[nextSegs.length - 1].text = lastSeg.raw;
      const rendered = renderSegmentsWithSpans(nextSegs, this.settings.autoSpaceCjkLatin);
      const nextCaret = clause.anchorOffset + rendered.text.length;
      this.writeClauseToDom(clause, nextSegs, rendered.spans, rendered.text, nextCaret);
    }
  }

  private isCaretInsideMarkdownCode(el: HTMLElement): boolean {
    const pos = this.editorAdapter.getTextAndCaret(el);
    if (!pos || pos.caretOffset === 0) return false;
    return isInsideMarkdownCode(pos.text.slice(0, pos.caretOffset));
  }

  private ensureClauseAtCaret(el: HTMLElement): ActiveClause | null {
    const pos = this.editorAdapter.getTextAndCaret(el);
    if (!pos) return null;

    if (
      this.activeClause &&
      this.activeClause.element === el &&
      this.ensureClauseSyncedWithDom(this.activeClause, pos.text) &&
      pos.caretOffset === this.activeClause.anchorOffset + this.activeClause.renderedLength
    ) {
      return this.activeClause;
    }

    // Caret moved elsewhere: finalize previous clause and open fresh clause at caret.
    // Refresh webpage context lazily (4s cooldown, idle callback) so new chat replies
    // arriving without blur immediately feed hotwords & recentContext to Layer 1 & Layer 2.
    this.commitActiveClause();
    this.scheduleWebpageContextRefresh(el);
    const normBefore = pos.text.slice(0, pos.caretOffset).replace(/\u00A0/g, ' ');
    const matchedPendingSwitch =
      this.pendingEnglishSwitch !== null &&
      this.pendingEnglishSwitch.element === el &&
      this.pendingEnglishSwitch.offset === pos.caretOffset;
    const afterChineseSpace = /[\u4e00-\u9fff] $/.test(normBefore);
    this.pendingEnglishSwitch = null;

    const clause: ActiveClause = {
      element: el,
      anchorOffset: pos.caretOffset,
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
    };
    this.activeClause = clause;
    return clause;
  }

  private isCaretAtActiveClauseEnd(el: HTMLElement): boolean {
    if (!this.activeClause || this.activeClause.element !== el) return false;
    const pos = this.editorAdapter.getTextAndCaret(el);
    if (!pos) return false;
    if (!this.ensureClauseSyncedWithDom(this.activeClause, pos.text)) return false;
    return pos.caretOffset === this.activeClause.anchorOffset + this.activeClause.renderedLength;
  }

  private isClauseContinuingAsciiGlue(clause: ActiveClause): boolean {
    if (clause.anchorOffset <= 0) return false;
    const pos = this.editorAdapter.getTextAndCaret(clause.element);
    if (!pos) return false;
    const beforeAll = pos.text.slice(0, clause.anchorOffset).replace(/\u00A0/g, ' ');
    const before = beforeAll.slice(Math.max(0, beforeAll.length - 16));
    if (
      /[A-Za-z0-9]['/_.-]$/.test(before) ||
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

  private handleLetterKey(el: HTMLElement, key: string): void {
    this.lastKeystrokeAt = Date.now();
    this.lastNavWasVertical = false;
    this.reselectBar.hide();

    const clause = this.ensureClauseAtCaret(el);
    if (!clause) return;

    // Preserve capitalization for English words (e.g. "I", "Hello", "React") while Xiaohe uses lowercase internally
    const ch = key;
    const lower = key.toLowerCase();

    // If there was a pending ghost key, combine it with the new letter and decode immediately
    if (clause.ghostKey) {
      const combined = clause.ghostKey + ch;
      clause.ghostKey = '';
      clause.trailingSpace = false;
      this.caretIndicator.hideGhostKey();
      this.appendLettersToTokens(clause, combined);
      this.redecodeAndRenderClause(clause);
      this.scheduleLayer2Rescore(clause);
      return;
    }

    // Hold 1st lowercase keystroke of a brand new word in subtle inline ghost tail to avoid DOM churn on Xiaohe syllables.
    // Uppercase letters (A-Z, e.g. "I", "In", "It", "React") are NEVER Xiaohe initials -> write directly to DOM immediately!
    const lastTok = clause.tokens[clause.tokens.length - 1];
    const startingNewWord = !lastTok || lastTok.kind !== 'word';
    const isUpperChar = ch >= 'A' && ch <= 'Z';
    if (startingNewWord && !isUpperChar) {
      clause.ghostKey = ch;
      this.caretIndicator.showGhostKey(el, ch);
      return;
    }

    // If continuing an existing Chinese word of even length (e.g. "wo" -> "我"),
    // hold the odd 1st lowercase keystroke of the next syllable in ghost tail UNLESS appending forms an exact English word (e.g. "bu"+"g" -> "bug")!
    const lastSeg = clause.segments[clause.segments.length - 1];
    if (
      !isUpperChar &&
      lastTok.kind === 'word' &&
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
        });
        const trialLast = trialSegs[trialSegs.length - 1];
        if (trialLast && trialLast.lang === 'raw' && trialLast.raw.length === 1) {
          clause.ghostKey = ch;
          this.caretIndicator.showGhostKey(el, ch);
          return;
        }
      }
    }

    clause.trailingSpace = false;
    this.appendLettersToTokens(clause, ch);
    this.redecodeAndRenderClause(clause);
    this.scheduleLayer2Rescore(clause);
  }

  private appendLettersToTokens(clause: ActiveClause, letters: string): void {
    const lastTok = clause.tokens[clause.tokens.length - 1];
    if (lastTok && lastTok.kind === 'word') {
      lastTok.raw += letters;
    } else {
      clause.tokens.push({ kind: 'word', raw: letters });
    }
  }

  private flushGhostKeyToClause(): void {
    const clause = this.activeClause;
    if (!clause || !clause.ghostKey) return;
    const ch = clause.ghostKey;
    clause.ghostKey = '';
    clause.trailingSpace = false;
    this.caretIndicator.hideGhostKey();
    this.appendLettersToTokens(clause, ch);
    this.redecodeAndRenderClause(clause);
  }

  private handleSpaceKey(el: HTMLElement): void {
    this.lastKeystrokeAt = Date.now();
    const clause = this.activeClause;
    if (!clause || clause.element !== el) return;

    // Atomically fold any pending 1-letter ghostKey (e.g. 'a' or 'i') into tokens WITHOUT
    // performing an intermediate DOM write — avoids 2 back-to-back execCommands that caused
    // single-letter Space swallowing in Lexical / ProseMirror / React editors!
    let hadGhost = false;
    if (clause.ghostKey) {
      const ch = clause.ghostKey;
      clause.ghostKey = '';
      this.caretIndicator.hideGhostKey();
      this.appendLettersToTokens(clause, ch);
      hadGhost = true;
    }

    const lastTok = clause.tokens[clause.tokens.length - 1];
    if (!lastTok || lastTok.kind === 'space') {
      // Explicit double-space inserts a literal space and commits
      const alreadyHadSpace = clause.trailingSpace;
      this.commitActiveClause();
      if (!alreadyHadSpace) {
        const pos = this.editorAdapter.getTextAndCaret(el);
        if (pos) {
          this.editorAdapter.replaceRange(
            el,
            pos.caretOffset,
            pos.caretOffset,
            ' ',
            pos.caretOffset + 1
          );
          this.shiftSubsequentClauses(clause, 1);
          this.caretIndicator.updatePosition(el);
        }
      }
      return;
    }

    // If a ghost key was folded in (without decoding yet), check its decoded segments once
    const effectiveSegs = hadGhost
      ? this.decoder.decodeClause(clause.tokens, {
          autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
          autoPunctuation: this.settings.autoPunctuation,
          preferEnglish: this.isClauseContinuingAsciiGlue(clause),
          preferEnglishAfterSpace: Boolean(clause.preferEnglishAfterSpace),
        })
      : clause.segments;

    const lastSeg = effectiveSegs[effectiveSegs.length - 1];
    const isStandaloneBilingualHomograph =
      effectiveSegs.length === 1 &&
      lastSeg?.lang === 'zh' &&
      lastTok.raw.toLowerCase() === lastSeg.raw.toLowerCase() &&
      this.decoder.isExactEnglishWord(lastSeg.raw.toLowerCase());
    // Space immediately after Chinese is NEVER eaten: commit the Chinese clause cleanly,
    // render a literal visible ' ' right away, and signal the next clause to prefer English!
    // (Only a standalone clause-initial bilingual homograph like "he" / "name" stays in-clause
    // with `trailingSpace = true` so "he made a new file" can disambiguate retroactively.)
    if (lastSeg?.lang === 'zh' && !isStandaloneBilingualHomograph) {
      if (hadGhost) {
        this.redecodeAndRenderClause(clause);
      }
      this.commitActiveClause(false);
      const pos = this.editorAdapter.getTextAndCaret(el);
      if (pos) {
        this.suppressSelectionSync = true;
        let ok = false;
        try {
          ok = this.editorAdapter.replaceRange(
            el,
            pos.caretOffset,
            pos.caretOffset,
            ' ',
            pos.caretOffset + 1
          );
        } finally {
          this.suppressSelectionSync = false;
        }
        if (ok) {
          this.shiftSubsequentClauses(clause, 1);
          this.pendingEnglishSwitch = { element: el, offset: pos.caretOffset + 1 };
          this.caretIndicator.updatePosition(el);
        }
      }
      return;
    }

    clause.tokens.push({ kind: 'space', raw: ' ' });
    // Render visible trailing space immediately in ONE single atomic DOM write (e.g. "I ", "a ", "i think ")
    clause.trailingSpace = true;

    this.redecodeAndRenderClause(clause);
    this.applyPendingPatchesIfAny();
    this.scheduleLayer2Rescore(clause, 40);
  }

  private shouldConvertPunctuation(key: string): boolean {
    const pos = this.activeElement ? this.editorAdapter.getTextAndCaret(this.activeElement) : null;
    const beforeCaret = pos ? pos.text.slice(0, pos.caretOffset) : '';

    // 1. Inside Markdown code spans/blocks, punctuation is ALWAYS ASCII
    if (beforeCaret && isInsideMarkdownCode(beforeCaret)) {
      return false;
    }

    // 2. Match closing `)` or `>` with its nearest unclosed opener (`(` vs `（`, `<` vs `《`)
    if (key === ')' || key === '>') {
      const matched = findUnclosedBracketPair(beforeCaret, key);
      if (matched === 'ascii') return false;
      if (matched === 'zh') return true;
    }

    // 3. Outside an active clause (e.g. right after digits "3", symbols "]", or caret jump):
    //    only convert if immediately preceded by a CJK character -> keeps "3.14", "10:30", "1,000" pure ASCII!
    if (!this.activeClause) {
      if (!beforeCaret) return false;
      const prevCh = beforeCaret[beforeCaret.length - 1] ?? '';
      return /[\u4e00-\u9fff]/.test(prevCh);
    }

    const lastSeg = this.activeClause.segments[this.activeClause.segments.length - 1];
    // 4. Immediately after an English/Latin/raw token, coding punctuation (`. : ( ) < > ; \`) stays ASCII
    //    so `foo(bar)`, `Array<string>`, `http://localhost:8765`, `config.json`, `const x = 1;` work seamlessly.
    if (CODING_ASCII_AFTER_LATIN.has(key) && lastSeg && (lastSeg.lang === 'en' || lastSeg.lang === 'raw')) {
      return false;
    }
    return this.activeClause.segments.some((s) => s.lang === 'zh');
  }

  private handlePunctuationKey(el: HTMLElement, key: string): void {
    this.lastKeystrokeAt = Date.now();
    const mapped = CHINESE_PUNCTUATION_MAP[key] ?? key;

    if (this.activeClause && this.isCaretAtActiveClauseEnd(el)) {
      if (this.activeClause.ghostKey) {
        this.flushGhostKeyToClause();
      }
      this.activeClause.trailingSpace = false;
      this.activeClause.tokens.push({ kind: 'punct', raw: mapped });
      this.redecodeAndRenderClause(this.activeClause);
      // Trigger fast final rescore on clause boundary, and persist clause in editor history
      const finished = this.activeClause;
      this.recordClauseInHistory(finished);
      this.flushPendingLearnings();
      this.scheduleLayer2Rescore(finished, 20);
      this.activeClause = null;
      return;
    }

    this.flushPendingLearnings();
    const pos = this.editorAdapter.getTextAndCaret(el);
    if (pos) {
      this.editorAdapter.replaceRange(
        el,
        pos.caretOffset,
        pos.caretOffset,
        mapped,
        pos.caretOffset + mapped.length
      );
      this.caretIndicator.updatePosition(el);
    }
  }

  private handleBackspace(el: HTMLElement): boolean {
    const clause = this.activeClause;
    if (!clause || clause.element !== el) return false;

    if (clause.ghostKey) {
      clause.ghostKey = '';
      this.caretIndicator.hideGhostKey();
      return true;
    }

    if (!this.isCaretAtActiveClauseEnd(el) || clause.tokens.length === 0) {
      this.commitActiveClause();
      return false;
    }

    this.lastKeystrokeAt = Date.now();
    const lastTok = clause.tokens[clause.tokens.length - 1];
    if (lastTok.kind === 'space') {
      clause.tokens.pop();
      clause.trailingSpace = false;
    } else if (lastTok.kind === 'word' && lastTok.raw.length > 1) {
      const lastSeg = clause.segments[clause.segments.length - 1];
      const prevSeg = clause.segments.length >= 2 ? clause.segments[clause.segments.length - 2] : null;
      const inEnglishContext = prevSeg?.lang === 'en' || this.isClauseContinuingAsciiGlue(clause);
      const trimLen = !inEnglishContext && lastSeg?.lang === 'zh' && lastTok.raw.length >= 2 ? 2 : 1;
      lastTok.raw = lastTok.raw.slice(0, -trimLen);
      if (lastTok.raw.length === 0) {
        clause.tokens.pop();
      }
    } else {
      clause.tokens.pop();
    }

    // Re-sync trailingSpace: if deleting the word exposed a preceding space token,
    // keep that space visibly rendered so the caret stays AFTER the space instead of jumping
    // before it (which previously made the space appear deleted and then magically reappear).
    const newLastTok = clause.tokens[clause.tokens.length - 1];
    clause.trailingSpace = newLastTok?.kind === 'space';

    this.logDebug(
      'backspace',
      `tokens=${clause.tokens.length} trailingSpace=${clause.trailingSpace} lastKind=${newLastTok?.kind ?? 'none'}`
    );

    this.redecodeAndRenderClause(clause);
    if (clause.tokens.length === 0) {
      this.activeClause = null;
    } else {
      this.scheduleLayer2Rescore(clause);
    }
    return true;
  }

  private writeClauseToDom(
    clause: ActiveClause,
    nextSegments: DecodedSegment[],
    nextSpans: RenderedSpan[],
    nextText: string,
    nextCaret: number
  ): boolean {
    const pos = this.editorAdapter.getTextAndCaret(clause.element);
    if (pos && clause.renderedLength > 0) {
      if (!this.ensureClauseSyncedWithDom(clause, pos.text)) {
        return false;
      }
    }

    const start = clause.anchorOffset;
    const prevLen = clause.renderedLength;
    const end = start + prevLen;

    this.suppressSelectionSync = true;
    this.suppressSelectionSyncUntil = Math.max(this.suppressSelectionSyncUntil, Date.now() + 80);
    this.lastProgrammaticCaret = { element: clause.element, offset: nextCaret };
    let ok = false;
    try {
      ok = this.editorAdapter.replaceRange(clause.element, start, end, nextText, nextCaret);
    } finally {
      this.suppressSelectionSync = false;
    }

    const afterPos = this.editorAdapter.getTextAndCaret(clause.element);
    this.logDebug(
      'writeDom',
      `ok=${ok} anchor=${start} len=${prevLen}->${nextText.length} targetCaret=${nextCaret} actualCaret=${afterPos?.caretOffset ?? -1}`
    );

    if (ok) {
      const delta = nextText.length - prevLen;
      clause.segments = nextSegments;
      clause.spans = nextSpans;
      clause.renderedLength = nextText.length;
      clause.renderedText = nextText;
      this.shiftSubsequentClauses(clause, delta);
      this.updateHighlightsForElement(clause.element);
      this.caretIndicator.updatePosition(clause.element);
    }
    return ok;
  }

  private redecodeAndRenderClause(clause: ActiveClause): void {
    clause.revision += 1;
    const decoded = this.decoder.decodeClause(clause.tokens, {
      autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
      autoPunctuation: this.settings.autoPunctuation,
      preferEnglish: this.isClauseContinuingAsciiGlue(clause),
      preferEnglishAfterSpace: Boolean(clause.preferEnglishAfterSpace),
    });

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
      }
    }

    const rendered = renderSegmentsWithSpans(decoded, this.settings.autoSpaceCjkLatin);
    const lastTok = clause.tokens[clause.tokens.length - 1];
    const shouldRenderTrailingSpace = clause.trailingSpace && lastTok?.kind === 'space';

    const finalText = shouldRenderTrailingSpace ? `${rendered.text} ` : rendered.text;
    clause.trailingSpace = shouldRenderTrailingSpace;

    const nextCaret = clause.anchorOffset + finalText.length;
    this.writeClauseToDom(clause, decoded, rendered.spans, finalText, nextCaret);
  }

  /**
   * Paint CSS.highlights dotted underlines across ALL uncertain, unlocked segments
   * in ALL valid tracked clauses of the editor (persistent spell-check experience).
   */
  private updateHighlightsForElement(el: HTMLElement): void {
    const pos = this.editorAdapter.getTextAndCaret(el);
    const fullText = pos?.text ?? '';
    const clauses = this.getTrackedClauses(el);
    const ranges: Array<{ start: number; end: number }> = [];

    for (const clause of clauses) {
      if (fullText && !this.ensureClauseSyncedWithDom(clause, fullText)) {
        continue;
      }
      for (const sp of clause.spans) {
        const seg = clause.segments[sp.index];
        if (seg && seg.uncertain && !seg.userLocked && seg.alternatives.length > 1) {
          ranges.push({
            start: clause.anchorOffset + sp.start,
            end: clause.anchorOffset + sp.end,
          });
        }
      }
    }

    this.editorAdapter.updateUncertainHighlights(el, ranges);
  }

  private clauseHasLayer2Targets(clause: ActiveClause): boolean {
    const openjevLikelyActive =
      this.settings.aiBackend === 'openjev' ||
      this.lastBackendUsed === 'openjev' ||
      (this.settings.aiBackend === 'auto' && Boolean(this.settings.openjevUrl));
    if (openjevLikelyActive) {
      return clause.segments.some(
        (s) =>
          !s.userLocked &&
          s.lang !== 'punct' &&
          s.lang !== 'raw' &&
          s.alternatives.length > 1 &&
          (s.uncertain || s.lang === 'zh')
      );
    }
    return clause.segments.some(
      (s) => !s.userLocked && s.alternatives.length > 1 && s.uncertain
    );
  }

  private commitActiveClause(preservePendingSpace = false): void {
    if (!this.activeClause) return;
    if (this.activeClause.ghostKey) {
      this.flushGhostKeyToClause();
    }
    const hadUnrenderedSpace =
      preservePendingSpace &&
      !this.activeClause.trailingSpace &&
      this.activeClause.tokens[this.activeClause.tokens.length - 1]?.kind === 'space' &&
      this.isCaretAtActiveClauseEnd(this.activeClause.element);

    this.applyPendingPatchesIfAny();
    const committed = this.activeClause;
    this.recordClauseInHistory(committed);
    this.activeClause = null;

    if (hadUnrenderedSpace) {
      const pos = this.editorAdapter.getTextAndCaret(committed.element);
      if (pos) {
        this.editorAdapter.replaceRange(
          committed.element,
          pos.caretOffset,
          pos.caretOffset,
          ' ',
          pos.caretOffset + 1
        );
        this.shiftSubsequentClauses(committed, 1);
      }
    }

    // Run an independent final async Layer 2 rescore for the committed clause so subsequent
    // typing in a new clause (e.g. after `_` or `.`) does not cancel disambiguation.
    if (this.clauseHasLayer2Targets(committed)) {
      const targetRev = committed.revision;
      setTimeout(() => {
        if (this.mounted) {
          void this.executeLayer2Rescore(committed, targetRev);
        }
      }, Math.min(20, this.settings.rescoreDelayMs));
    }
  }

  private scheduleLayer2Rescore(clause: ActiveClause, overrideDelayMs?: number): void {
    if (this.rescoreTimer !== null) {
      clearTimeout(this.rescoreTimer);
      this.rescoreTimer = null;
    }

    if (!this.clauseHasLayer2Targets(clause)) return;

    const delay = overrideDelayMs ?? this.settings.rescoreDelayMs;
    const targetRevision = clause.revision;

    this.rescoreTimer = setTimeout(() => {
      this.rescoreTimer = null;
      void this.executeLayer2Rescore(clause, targetRevision);
    }, delay);
  }

  private async executeLayer2Rescore(
    clause: ActiveClause,
    targetRevision: number,
    skipSpanResegment = false
  ): Promise<void> {
    if (clause.revision !== targetRevision) return;
    if (this.previewSession?.clause === clause) return; // Don't interfere while user is previewing candidates

    const pos = this.editorAdapter.getTextAndCaret(clause.element);
    if (pos && !this.ensureClauseSyncedWithDom(clause, pos.text)) return;

    // Keep Layer 2 context fresh for long-lived focused chat composers (respects 4s cooldown)
    if (Date.now() - this.lastContextRefreshAt >= CONTEXT_REFRESH_COOLDOWN_MS) {
      this.refreshWebpageContextNow(clause.element);
    }

    const leftContext = pos
      ? pos.text.slice(Math.max(0, clause.anchorOffset - 220), clause.anchorOffset)
      : '';

    const openjevLikelyActive =
      this.settings.aiBackend === 'openjev' ||
      this.lastBackendUsed === 'openjev' ||
      (this.settings.aiBackend === 'auto' && Boolean(this.settings.openjevUrl));

    const spanCandidates =
      openjevLikelyActive && !skipSpanResegment
        ? this.decoder.buildChineseSpanCandidates(clause.segments)
        : undefined;

    const req: RescoreRequest = {
      requestId: `req_${Date.now()}_${targetRevision}`,
      pageSummary: this.hotwords.pageSummary,
      domainKind: this.hotwords.domainKind,
      leftContext,
      ...(this.hotwords.recentContext ? { recentContext: this.hotwords.recentContext } : {}),
      ...(this.hotwords.topHotwords && this.hotwords.topHotwords.length > 0
        ? { hotwords: this.hotwords.topHotwords }
        : {}),
      segments: clause.segments.map((s) => ({
        id: s.id,
        raw: s.raw,
        text: s.text,
        alternatives: s.alternatives,
        uncertain: s.uncertain,
        userLocked: s.userLocked,
        lang: s.lang,
      })),
      ...(spanCandidates && spanCandidates.length > 0 ? { spanCandidates } : {}),
      ...(skipSpanResegment ? { skipSpanResegment: true } : {}),
      settings: {
        aiBackend: this.settings.aiBackend,
        openjevUrl: this.settings.openjevUrl,
        openjevModel: this.settings.openjevModel,
        openjevMinConfidence: this.settings.openjevMinConfidence,
        ollamaUrl: this.settings.ollamaUrl,
        ollamaModel: this.settings.ollamaModel,
      },
    };

    const res = await this.dispatchRescoreRequest(req);
    if (!res || clause.revision !== targetRevision) return;

    this.lastBackendUsed = res.backendUsed;
    this.lastLatencyMs = res.latencyMs;
    const spanPatchCount = res.spanPatches?.length ?? 0;
    this.logDebug(
      'layer2Res',
      `backend=${res.backendUsed} ms=${res.latencyMs} patches=${res.patches.length} spanPatches=${spanPatchCount} pass=${skipSpanResegment ? 2 : 1}`
    );
    if (res.patches.length === 0 && spanPatchCount === 0) return;

    const triggerPass2 = !skipSpanResegment && spanPatchCount > 0 && res.backendUsed === 'openjev';

    // Layer 3 Idle-Window Patching: avoid mutating DOM mid-burst keystrokes,
    // and queue per-clause so typing clause 2 NEVER overwrites clause 1's Pass 1 / Pass 2 patch!
    const sinceLastKey = Date.now() - this.lastKeystrokeAt;
    if (sinceLastKey >= this.idlePatchWindowMs) {
      this.applyPatchesToClause(clause, res.patches, res.spanPatches, triggerPass2);
    } else {
      this.pendingPatches.set(clause, {
        clause,
        revision: targetRevision,
        patches: res.patches,
        spanPatches: res.spanPatches,
        triggerPass2,
      });
      this.scheduleIdlePatchFlush(this.idlePatchWindowMs - sinceLastKey + 10);
    }
  }

  private scheduleIdlePatchFlush(delayMs: number): void {
    if (this.idlePatchTimer !== null) clearTimeout(this.idlePatchTimer);
    this.idlePatchTimer = setTimeout(() => {
      this.idlePatchTimer = null;
      const sinceLastKey = Date.now() - this.lastKeystrokeAt;
      if (sinceLastKey < this.idlePatchWindowMs && this.pendingPatches.size > 0) {
        this.scheduleIdlePatchFlush(this.idlePatchWindowMs - sinceLastKey + 10);
        return;
      }
      this.applyPendingPatchesIfAny();
    }, Math.max(10, delayMs));
  }

  private async dispatchRescoreRequest(req: RescoreRequest): Promise<RescoreResponse | null> {
    if (this.customTransport) {
      return this.customTransport(req);
    }

    if (typeof chrome !== 'undefined' && chrome.runtime?.sendMessage) {
      try {
        const msg: RuntimeMessage = { type: 'RESCORE_CLAUSE', payload: req };
        const resp = (await chrome.runtime.sendMessage(msg)) as RescoreResponse | undefined;
        if (resp && Array.isArray(resp.patches)) {
          return resp;
        }
      } catch {
        // Fall through to local heuristic rescorer
      }
    }

    const t0 = performance.now();
    const patches = rescoreHeuristically(req);
    return {
      requestId: req.requestId,
      backendUsed: 'heuristic',
      latencyMs: Math.round(performance.now() - t0),
      patches,
    };
  }

  private applyPendingPatchesIfAny(): void {
    if (this.pendingPatches.size === 0) return;
    const queued = Array.from(this.pendingPatches.values());
    this.pendingPatches.clear();
    for (const item of queued) {
      if (item.clause.revision === item.revision && this.previewSession?.clause !== item.clause) {
        this.applyPatchesToClause(item.clause, item.patches, item.spanPatches, item.triggerPass2);
      }
    }
  }

  private applyPatchesToClause(
    clause: ActiveClause,
    patches: RescorePatch[],
    spanPatches?: RescoreSpanPatch[],
    triggerPass2 = false
  ): void {
    if (this.previewSession?.clause === clause) return;

    const pos = this.editorAdapter.getTextAndCaret(clause.element);
    if (!pos) return;
    if (!this.ensureClauseSyncedWithDom(clause, pos.text)) return;

    const currentCaret = pos.caretOffset;
    const nextSegments = cloneSegments(clause.segments);
    const patchedIds: string[] = [];
    let changed = false;
    let spanChanged = false;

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

        const firstSpaceBefore = nextSegments[sp.startSegIndex].spaceBefore;
        const validBreakdown =
          Array.isArray(sp.newSegments) &&
          sp.newSegments.length > 0 &&
          sp.newSegments.map((s) => s.text).join('') === sp.newText &&
          sp.newSegments.map((s) => s.raw).join('').toLowerCase() === origRaw.toLowerCase();

        const replacementSegs: DecodedSegment[] = validBreakdown
          ? sp.newSegments!.map((item, idx) =>
              this.decoder.buildDecodedSegmentFromRawText(
                `seg-re-${sp.startSegIndex}-${idx}`,
                item.raw,
                item.text,
                idx === 0 ? firstSpaceBefore : false
              )
            )
          : [
              this.decoder.buildDecodedSegmentFromRawText(
                `seg-re-${sp.startSegIndex}`,
                origRaw,
                sp.newText,
                firstSpaceBefore
              ),
            ];

        nextSegments.splice(sp.startSegIndex, sp.endSegIndex - sp.startSegIndex + 1, ...replacementSegs);
        lastTouchedStart = sp.startSegIndex;
        patchedIds.push(sp.spanId);
        changed = true;
        spanChanged = true;
      }

      if (spanChanged) {
        for (let i = 0; i < nextSegments.length; i++) {
          nextSegments[i].id = `seg-${i}`;
        }
      }
    }

    // 2. Apply single-segment patches
    for (const patch of patches) {
      const seg = nextSegments.find((s) => s.id === patch.segmentId);
      if (!seg || seg.userLocked) continue; // NEVER overwrite user-locked words!
      if (seg.pinnedChars && Object.keys(seg.pinnedChars).length > 0) continue;
      if (!seg.alternatives.includes(patch.newText)) continue; // 0% hallucination guard
      if (seg.text === patch.newText) continue;

      seg.text = patch.newText;
      seg.lang = /^[\x00-\x7F]+$/.test(patch.newText) ? 'en' : 'zh';
      seg.selectedIndex = seg.alternatives.indexOf(patch.newText);
      seg.patched = true;
      patchedIds.push(patch.segmentId);
      changed = true;
    }

    if (!changed) return;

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
    const ok = this.writeClauseToDom(clause, nextSegments, rendered.spans, finalText, nextCaret);

    // After Pass 1 fixes cross-boundary segmentation (e.g. 为人物理 -> 为|任务|里),
    // automatically schedule ONE fast Pass-2 per-slot polish (skipSpanResegment=true) to
    // fix any remaining single-segment homophones (e.g. 为 -> 微 => 微任务里)!
    if (ok && spanChanged && triggerPass2) {
      clause.revision += 1;
      const pass2Rev = clause.revision;
      setTimeout(() => {
        if (this.mounted && clause.revision === pass2Rev) {
          void this.executeLayer2Rescore(clause, pass2Rev, true);
        }
      }, 30);
    }
  }

  /**
   * Locate the tracked segment under/adjacent to the caret and open the vertical candidate menu.
   * - When `force === false` (automatic): ONLY opens for `uncertain && !userLocked` segments
   *   so high-confidence words stay 100% distraction-free.
   * - When `force === true` (user pressed `reselectHotkey`, default `Ctrl+Space`):
   *   opens for ANY tracked word (including high-confidence or previously locked words).
   */
  private syncReselectBarWithCaret(opts: { force: boolean }): boolean {
    const el = this.activeElement;
    if (!el) return false;

    const pos = this.editorAdapter.getTextAndCaret(el);
    if (!pos) {
      this.reselectBar.hide();
      this.previewSession = null;
      return false;
    }

    const clauses = this.getTrackedClauses(el);

    for (const clause of clauses) {
      if (!this.ensureClauseSyncedWithDom(clause, pos.text)) {
        continue;
      }

      const relCaret = pos.caretOffset - clause.anchorOffset;
      if (relCaret < 0 || relCaret > clause.renderedLength) continue;

      // Prefer the segment the caret is strictly inside; fall back to the segment ending right at caret
      let matchedSpan: RenderedSpan | null = null;
      for (const sp of clause.spans) {
        if (relCaret > sp.start && relCaret <= sp.end) {
          matchedSpan = sp;
          break;
        }
      }
      if (!matchedSpan) {
        for (const sp of clause.spans) {
          if (relCaret === sp.start && sp.end > sp.start) {
            matchedSpan = sp;
            break;
          }
        }
      }

      if (!matchedSpan) continue;
      const seg = clause.segments[matchedSpan.index];
      if (!seg || seg.lang === 'punct') continue;

      // Confidence gating: auto-popup ONLY for uncertain, unlocked words;
      // high-confidence or locked words require explicit `force` (`Ctrl+Space`).
      const allowPopup = opts.force || (seg.uncertain && !seg.userLocked);
      if (!allowPopup) {
        continue;
      }

      const charOffsetInSeg = Math.max(0, relCaret - matchedSpan.start);
      const slot = this.decoder.getSlotMachineCandidatesForClause(
        clause.segments,
        matchedSpan.index,
        charOffsetInSeg
      );

      if (slot.options.length <= 1) {
        continue;
      }

      // If already open on the exact same clause, segment, AND character offset, just reposition
      if (
        this.previewSession &&
        this.previewSession.clause === clause &&
        this.previewSession.targetSegIndex === matchedSpan.index &&
        this.previewSession.targetCharOffset === charOffsetInSeg &&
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
        targetCharOffset: charOffsetInSeg,
        baseSegments: cloneSegments(clause.segments),
        baseSpans: cloneSpans(clause.spans),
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
      };

      const targetRect = getRangeClientRect(
        el,
        clause.anchorOffset + hlRelStart,
        clause.anchorOffset + hlRelEnd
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
        `mode=${slot.targetMode} raw=${slot.targetRaw} caret=${pos.caretOffset} hl=${hlRelStart}..${hlRelEnd} opts=${slot.options.length}`
      );
      return true;
    }

    this.reselectBar.hide();
    this.previewSession = null;
    return false;
  }

  /**
   * Apply a candidate option as a live in-editor preview (losslessly computed from `session.baseSegments`),
   * keeping the inline Slot-Machine drum anchored directly over the adjusted character/word.
   */
  private applyPreviewOption(session: ReselectPreviewSession, optionIndex: number): void {
    const opt = session.options[optionIndex];
    if (!opt) return;

    const nextSegments = cloneSegments(session.baseSegments);
    const firstReplaced = nextSegments[opt.startSegIndex];
    if (!firstReplaced) return;

    const previewLang: DecodedSegment['lang'] =
      opt.kind === 'en' ? 'en' : opt.kind === 'raw' ? 'raw' : 'zh';
    const isInitialCenter = optionIndex === session.centerIndex;

    const replacementSeg: DecodedSegment = {
      ...firstReplaced,
      raw: opt.raw,
      text: opt.replacementText,
      lang: previewLang,
      alternatives: Array.from(
        new Set([opt.replacementText, ...firstReplaced.alternatives, opt.raw])
      ),
      selectedIndex: 0,
      uncertain: isInitialCenter ? firstReplaced.uncertain : false,
      userLocked: isInitialCenter ? firstReplaced.userLocked : true,
      pinnedChars: isInitialCenter
        ? firstReplaced.pinnedChars
          ? { ...firstReplaced.pinnedChars }
          : undefined
        : opt.pinnedCharsInReplacement
          ? { ...opt.pinnedCharsInReplacement }
          : undefined,
    };

    const removeCount = opt.endSegIndex - opt.startSegIndex + 1;
    nextSegments.splice(opt.startSegIndex, removeCount, replacementSeg);

    const rendered = renderSegmentsWithSpans(nextSegments, this.settings.autoSpaceCjkLatin);
    const finalText = session.baseTrailingSpace ? `${rendered.text} ` : rendered.text;
    const updatedSpan = rendered.spans[opt.startSegIndex];
    const relCaretOffset =
      opt.caretOffsetInReplacement !== undefined
        ? Math.max(0, Math.min(opt.caretOffsetInReplacement, opt.replacementText.length))
        : opt.replacementText.length;
    const nextCaret = updatedSpan
      ? session.clause.anchorOffset + updatedSpan.start + relCaretOffset
      : session.clause.anchorOffset + finalText.length;

    // Suppress Chrome's async selectionchange echo right after programmatic preview replacement
    this.suppressPreviewCloseUntil = Date.now() + 120;
    const ok = this.writeClauseToDom(
      session.clause,
      nextSegments,
      rendered.spans,
      finalText,
      nextCaret
    );

    if (ok) {
      session.previewIndex = optionIndex;
      session.dirty = !isInitialCenter;
      session.previewRelStart = updatedSpan?.start ?? 0;
      session.previewRelEnd = updatedSpan?.end ?? finalText.length;
      const hlStart =
        (updatedSpan?.start ?? 0) + (opt.highlightRangeInReplacement?.start ?? 0);
      const hlEnd =
        (updatedSpan?.start ?? 0) +
        (opt.highlightRangeInReplacement?.end ?? opt.replacementText.length);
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
  private confirmPreviewSession(): void {
    const session = this.previewSession;
    this.previewSession = null;
    this.reselectBar.hide();

    if (!session) return;

    const opt = session.options[session.previewIndex];
    if (session.dirty && opt) {
      this.captureInitialLearningState(session.clause, session.baseSegments);

      const chosenSeg = session.clause.segments[opt.startSegIndex];
      if (chosenSeg) {
        chosenSeg.userLocked = true;
        chosenSeg.uncertain = false;
        session.clause.lockedChoices.set(`${opt.startSegIndex}:${chosenSeg.raw}`, chosenSeg.text);
        session.clause.revision += 1; // Drop any in-flight stale Layer 2 rescore for this clause
        this.scheduleClauseLearningFlush(session.clause);
      }

      this.pendingPatches.delete(session.clause);

      // CRITICAL: Commit the active clause immediately after a manual candidate confirmation so
      // subsequent keystrokes open a fresh clause at the caret instead of appending to `clause.tokens`
      // and re-decoding/overwriting the user's chosen text (e.g. chosen "UI" reverting back to "是").
      if (this.activeClause === session.clause) {
        if (this.rescoreTimer !== null) {
          clearTimeout(this.rescoreTimer);
          this.rescoreTimer = null;
        }
        this.recordClauseInHistory(session.clause);
        this.activeClause = null;
        this.pendingEnglishSwitch = null;
      }

      this.lastConfirmAt = Date.now();
      const postPos = this.editorAdapter.getTextAndCaret(session.clause.element);
      this.logDebug(
        'previewConfirm',
        `dirty=true kind=${opt.kind} raw=${opt.raw} caret=${postPos?.caretOffset ?? -1}`
      );
      this.updateHighlightsForElement(session.clause.element);
    } else {
      this.logDebug('previewConfirm', 'dirty=false');
    }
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
    const { toLearn, rejected } = this.decoder.extractLearnedWordsFromEditedClause(
      clause.segments,
      clause.initialSnapshot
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

  /** Cancel preview on Esc: revert editor back to original segments before preview and hide menu. */
  private cancelPreviewSession(): void {
    const session = this.previewSession;
    this.previewSession = null;
    this.reselectBar.hide();

    if (!session || !session.dirty) return;

    const restoredSegs = cloneSegments(session.baseSegments);
    const restoredSpans = cloneSpans(session.baseSpans);
    const targetSpan = restoredSpans[session.targetSegIndex];
    const nextCaret = targetSpan
      ? session.clause.anchorOffset + targetSpan.end
      : session.clause.anchorOffset + session.baseRenderedText.length;

    this.logDebug('previewCancel', `restoreCaret=${nextCaret}`);
    this.writeClauseToDom(
      session.clause,
      restoredSegs,
      restoredSpans,
      session.baseRenderedText,
      nextCaret
    );
  }
}

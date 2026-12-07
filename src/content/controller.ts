import { rescoreHeuristically } from '../ai/heuristic-rescorer';
import {
  JointDecoder,
  renderSegmentsWithSpans,
  type ClauseToken,
  type RenderedSpan,
} from '../core/decoder';
import { createFallbackLexicon, loadLexiconFromUrl } from '../core/lexicon-loader';
import { extractWebpageContext } from '../context/extractor';
import { CHINESE_PUNCTUATION_MAP, DEFAULT_SETTINGS } from '../shared/constants';
import type { RuntimeMessage, TabImeStateSnapshot } from '../shared/messages';
import { loadSettings } from '../shared/storage';
import type {
  DecodedSegment,
  HotwordBundle,
  LexiconData,
  RescorePatch,
  RescoreRequest,
  RescoreResponse,
  VoidInputSettings,
} from '../shared/types';
import { CaretIndicator } from './caret-indicator';
import { EditorAdapter } from './editor-adapter';
import { ReselectBar } from './reselect-bar';
import { AppStateManager, ShiftTapDetector } from './state';

export interface ActiveClause {
  element: HTMLElement;
  /** UTF-16 offset inside element/active block where this clause starts */
  anchorOffset: number;
  /** Length of text currently written to DOM for this clause */
  renderedLength: number;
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
  /** Monotonic revision counter to drop stale async Layer 2 responses */
  revision: number;
}

export interface VoidInputControllerOptions {
  doc?: Document;
  lexicon?: LexiconData;
  lexiconUrl?: string;
  settings?: Partial<VoidInputSettings>;
  /** Optional custom Layer 2 transport (defaults to chrome.runtime.sendMessage -> local heuristic) */
  rescoreTransport?: (req: RescoreRequest) => Promise<RescoreResponse>;
  /** Idle window threshold before applying Layer 2 DOM patches (default 120ms) */
  idlePatchWindowMs?: number;
}

function isLetterKey(key: string): boolean {
  return key.length === 1 && /^[a-zA-Z]$/.test(key);
}

function isBoundaryPunctuation(key: string): boolean {
  return key.length === 1 && Object.prototype.hasOwnProperty.call(CHINESE_PUNCTUATION_MAP, key);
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

/**
 * Main Content-Script orchestrator for VoidInput (忘筌).
 * Connects Layer 0 (Webpage Context) -> Layer 1 (0ms Joint Decoder)
 * -> Layer 2 (Async SLM Rescorer) -> Layer 3 (Idle-Window Atomic DOM Patcher),
 * alongside Per-App Independent State and Top-Layer Caret Breathing Indicator.
 */
export class VoidInputController {
  private readonly doc: Document;
  private readonly stateManager: AppStateManager;
  private readonly shiftDetector: ShiftTapDetector;
  private readonly caretIndicator: CaretIndicator;
  private readonly reselectBar: ReselectBar;
  private readonly editorAdapter = new EditorAdapter();
  private readonly customTransport?: (req: RescoreRequest) => Promise<RescoreResponse>;
  private readonly idlePatchWindowMs: number;

  private settings: VoidInputSettings;
  private decoder: JointDecoder;
  private hotwords: HotwordBundle;
  private activeElement: HTMLElement | null = null;
  private activeClause: ActiveClause | null = null;
  /** Keeps recently committed clause segments available for post-hoc caret reselection */
  private recentClause: ActiveClause | null = null;
  private activeReselectTarget: { clause: ActiveClause; segmentIndex: number } | null = null;

  private lastKeystrokeAt = 0;
  private rescoreTimer: ReturnType<typeof setTimeout> | null = null;
  private idlePatchTimer: ReturnType<typeof setTimeout> | null = null;
  private pendingPatches: { revision: number; patches: RescorePatch[] } | null = null;
  private lastBackendUsed?: string;
  private lastLatencyMs?: number;
  private mounted = false;

  constructor(options: VoidInputControllerOptions = {}) {
    this.doc = options.doc ?? document;
    this.settings = { ...DEFAULT_SETTINGS, ...(options.settings ?? {}) };
    this.idlePatchWindowMs = options.idlePatchWindowMs ?? 120;
    this.customTransport = options.rescoreTransport;

    this.decoder = new JointDecoder(options.lexicon ?? createFallbackLexicon());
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
        if (this.activeReselectTarget) {
          this.applyManualCandidateSelection(
            this.activeReselectTarget.clause,
            this.activeReselectTarget.segmentIndex,
            candidateIndex
          );
        }
      },
    });

    this.shiftDetector = new ShiftTapDetector({
      enabledHotkeys: [this.settings.toggleHotkey, this.settings.secondaryHotkey],
      onToggle: () => {
        void this.handleToggleActivation();
      },
    });

    if (options.lexiconUrl) {
      void this.loadLexiconAsync(options.lexiconUrl);
    }
  }

  async init(): Promise<void> {
    if (this.mounted) return;
    this.mounted = true;

    try {
      const storedSettings = await loadSettings();
      this.applySettings(storedSettings);
    } catch {
      // Non-extension test context uses defaults
    }

    await this.stateManager.init(this.settings.defaultActive);
    this.refreshWebpageContext(this.doc.activeElement);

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

    // If an editable element is already focused at init time, show pulse
    if (this.editorAdapter.isEditableElement(this.doc.activeElement)) {
      this.handleElementFocused(this.doc.activeElement);
    }
  }

  destroy(): void {
    if (!this.mounted) return;
    this.mounted = false;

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
    this.decoder = new JointDecoder(data);
    this.decoder.setHotwords(this.hotwords);
  }

  applySettings(next: VoidInputSettings): void {
    this.settings = { ...next };
    this.stateManager.setDefaultActive(next.defaultActive);
    this.shiftDetector.setEnabledHotkeys([next.toggleHotkey, next.secondaryHotkey]);
    this.refreshWebpageContext(this.activeElement);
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

  getActiveClause(): ActiveClause | null {
    return this.activeClause;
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

  async handleToggleActivation(explicitActive?: boolean): Promise<TabImeStateSnapshot> {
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

  private refreshWebpageContext(target: Element | null): void {
    try {
      this.hotwords = extractWebpageContext(this.doc, target, this.settings.customHotwords);
      this.decoder.setHotwords(this.hotwords);
    } catch {
      // Ignore context extraction errors in partial DOMs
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
  }

  private handleElementFocused(el: HTMLElement): void {
    if (this.activeElement !== el) {
      this.commitActiveClause();
      this.recentClause = null;
      this.reselectBar.hide();
      this.activeElement = el;
    }

    this.refreshWebpageContext(el);
    const mode = this.stateManager.getEffectiveMode(el);
    this.caretIndicator.showPulse(el, mode, this.settings.caretIndicatorStyle);
  }

  private readonly onFocusIn = (e: FocusEvent): void => {
    const target = e.target;
    if (this.editorAdapter.isEditableElement(target)) {
      this.handleElementFocused(target);
    }
  };

  private readonly onFocusOut = (e: FocusEvent): void => {
    if (e.target === this.activeElement) {
      this.commitActiveClause();
      this.reselectBar.hide();
      this.caretIndicator.hide();
      this.activeElement = null;
    }
  };

  private readonly onMouseDown = (): void => {
    this.shiftDetector.cancel();
    if (this.activeClause?.ghostKey) {
      this.flushGhostKeyToClause();
    }
  };

  private readonly onViewportChange = (): void => {
    if (!this.activeElement) return;
    this.caretIndicator.updatePosition(this.activeElement);
    if (this.reselectBar.isVisible()) {
      this.reselectBar.updatePosition(this.activeElement);
    }
  };

  private readonly onSelectionChange = (): void => {
    if (!this.activeElement) return;
    this.caretIndicator.updatePosition(this.activeElement);
    this.syncReselectBarWithCaret();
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
    this.shiftDetector.handleKeyUp(e);
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      if (this.activeElement) {
        this.caretIndicator.updatePosition(this.activeElement);
        this.syncReselectBarWithCaret();
      }
    }
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    // Allow toggle hotkeys even if inactive/bypassed
    const toggledByKeyDown = this.shiftDetector.handleKeyDown(e);
    if (toggledByKeyDown) {
      e.preventDefault();
      e.stopPropagation();
      return;
    }

    const target = this.editorAdapter.isEditableElement(e.target)
      ? e.target
      : this.activeElement;
    if (!target) return;
    if (this.activeElement !== target) {
      this.handleElementFocused(target);
    }

    // Respect L1/L2/L3 activation mode (inactive or bypassed password/code field passes straight through!)
    const mode = this.stateManager.getEffectiveMode(target);
    if (mode !== 'active') {
      return;
    }

    // Never intercept OS/browser shortcut chords (Cmd/Ctrl/Alt), except Alt+ArrowUp/Down for multiline reselection
    if (e.metaKey || e.ctrlKey) {
      if (this.activeClause) {
        this.commitActiveClause();
      }
      return;
    }

    // 1. Post-hoc 1% Reselection via ArrowUp / ArrowDown (single-line) or Alt+ArrowUp/Down (multiline)
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      const multiline = this.editorAdapter.isMultiline(target);
      const wantsReselect = multiline
        ? e.altKey
        : !e.altKey && !isDropdownExpanded(target);

      if (wantsReselect && this.activeReselectTarget && this.reselectBar.isVisible()) {
        const { clause, segmentIndex } = this.activeReselectTarget;
        const seg = clause.segments[segmentIndex];
        if (seg && seg.alternatives.length > 1) {
          e.preventDefault();
          e.stopPropagation();
          const delta = e.key === 'ArrowDown' ? 1 : -1;
          const nextIdx = (seg.selectedIndex + delta + seg.alternatives.length) % seg.alternatives.length;
          this.applyManualCandidateSelection(clause, segmentIndex, nextIdx);
          return;
        }
      }
      // Otherwise NEVER block ArrowUp / ArrowDown!
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      return;
    }

    if (e.altKey) {
      return;
    }

    // 2. NEVER block ArrowLeft / ArrowRight / Home / End — native cursor movement is sacred!
    if (
      e.key === 'ArrowLeft' ||
      e.key === 'ArrowRight' ||
      e.key === 'Home' ||
      e.key === 'End'
    ) {
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      this.applyPendingPatchesIfAny();
      return;
    }

    // 3. Escape hides reselect bar or flushes raw ghost
    if (e.key === 'Escape') {
      if (this.reselectBar.isVisible()) {
        this.reselectBar.hide();
        this.activeReselectTarget = null;
      }
      if (this.activeClause?.ghostKey) {
        this.flushGhostKeyToClause();
      }
      return;
    }

    // 4. Enter commits the active clause and lets the host handle submit/newline natively
    if (e.key === 'Enter') {
      if (this.activeClause) {
        this.commitActiveClause();
      }
      return;
    }

    // 5. Backspace inside active clause (or clear ghost key)
    if (e.key === 'Backspace') {
      if (this.handleBackspace(target)) {
        e.preventDefault();
        e.stopPropagation();
      }
      return;
    }

    // 6. Space separates tokens inside active clause (or triggers natural English spacing)
    if (e.key === ' ') {
      if (this.activeClause && this.isCaretAtActiveClauseEnd(target)) {
        e.preventDefault();
        e.stopPropagation();
        this.handleSpaceKey(target);
        return;
      }
      // Outside active clause, let native space pass through
      return;
    }

    // 7. Punctuation commits/extends active clause with Chinese punctuation when in Chinese context
    if (isBoundaryPunctuation(e.key)) {
      if (this.settings.autoPunctuation && this.shouldConvertPunctuation(e.key)) {
        e.preventDefault();
        e.stopPropagation();
        this.handlePunctuationKey(target, e.key);
        return;
      }
      if (this.activeClause) {
        this.commitActiveClause();
      }
      return;
    }

    // 8. Alphabetic keystrokes -> 0ms Layer 1 direct stream!
    if (isLetterKey(e.key)) {
      e.preventDefault();
      e.stopPropagation();
      this.handleLetterKey(target, e.key);
      return;
    }

    // 9. Any other printable char (digits, symbols) commits active clause first
    if (e.key.length === 1 && this.activeClause) {
      this.commitActiveClause();
    }
  };

  private ensureClauseAtCaret(el: HTMLElement): ActiveClause | null {
    const pos = this.editorAdapter.getTextAndCaret(el);
    if (!pos) return null;

    if (
      this.activeClause &&
      this.activeClause.element === el &&
      pos.caretOffset === this.activeClause.anchorOffset + this.activeClause.renderedLength
    ) {
      return this.activeClause;
    }

    // Caret moved elsewhere: finalize previous clause and open fresh clause at caret
    this.commitActiveClause();
    const clause: ActiveClause = {
      element: el,
      anchorOffset: pos.caretOffset,
      renderedLength: 0,
      tokens: [],
      segments: [],
      spans: [],
      lockedChoices: new Map(),
      ghostKey: '',
      revision: 0,
    };
    this.activeClause = clause;
    return clause;
  }

  private isCaretAtActiveClauseEnd(el: HTMLElement): boolean {
    if (!this.activeClause || this.activeClause.element !== el) return false;
    const pos = this.editorAdapter.getTextAndCaret(el);
    if (!pos) return false;
    return pos.caretOffset === this.activeClause.anchorOffset + this.activeClause.renderedLength;
  }

  private handleLetterKey(el: HTMLElement, key: string): void {
    this.lastKeystrokeAt = Date.now();
    this.reselectBar.hide();
    this.activeReselectTarget = null;

    const clause = this.ensureClauseAtCaret(el);
    if (!clause) return;

    const lower = key.toLowerCase();

    // If there was a pending ghost key, combine it with the new letter and decode immediately
    if (clause.ghostKey) {
      const combined = clause.ghostKey + lower;
      clause.ghostKey = '';
      this.caretIndicator.hideGhostKey();
      this.appendLettersToTokens(clause, combined);
      this.redecodeAndRenderClause(clause);
      this.scheduleLayer2Rescore(clause);
      return;
    }

    // Decide whether to hold this single letter in top-layer ghost tail to prevent DOM churn:
    // Hold when starting a brand new word token (1st keystroke of a potential 2-key Xiaohe syllable).
    const lastTok = clause.tokens[clause.tokens.length - 1];
    const startingNewWord = !lastTok || lastTok.kind !== 'word';
    if (startingNewWord) {
      clause.ghostKey = lower;
      this.caretIndicator.showGhostKey(el, lower);
      return;
    }

    // If continuing an existing Chinese word of even length (e.g. "wo" -> "我"),
    // hold the odd 1st keystroke of the next syllable in ghost tail unless it extends a valid English word!
    const lastSeg = clause.segments[clause.segments.length - 1];
    if (lastTok.kind === 'word' && lastSeg?.lang === 'zh' && lastTok.raw.length % 2 === 0) {
      // Check tentatively if appending produces a pure 1-char trailing 'raw' segment
      const trialTokens: ClauseToken[] = [
        ...clause.tokens.slice(0, -1),
        { kind: 'word', raw: lastTok.raw + lower },
      ];
      const trialSegs = this.decoder.decodeClause(trialTokens, {
        autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
        autoPunctuation: this.settings.autoPunctuation,
      });
      const trialLast = trialSegs[trialSegs.length - 1];
      if (trialLast && trialLast.lang === 'raw' && trialLast.raw.length === 1) {
        clause.ghostKey = lower;
        this.caretIndicator.showGhostKey(el, lower);
        return;
      }
    }

    this.appendLettersToTokens(clause, lower);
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
    this.caretIndicator.hideGhostKey();
    this.appendLettersToTokens(clause, ch);
    this.redecodeAndRenderClause(clause);
  }

  private handleSpaceKey(el: HTMLElement): void {
    this.lastKeystrokeAt = Date.now();
    const clause = this.activeClause;
    if (!clause || clause.element !== el) return;

    if (clause.ghostKey) {
      this.flushGhostKeyToClause();
    }

    const lastTok = clause.tokens[clause.tokens.length - 1];
    if (!lastTok || lastTok.kind === 'space') {
      // Explicit double-space inserts a literal space and commits
      this.commitActiveClause();
      const pos = this.editorAdapter.getTextAndCaret(el);
      if (pos) {
        this.editorAdapter.replaceRange(el, pos.caretOffset, pos.caretOffset, ' ', pos.caretOffset + 1);
      }
      return;
    }

    clause.tokens.push({ kind: 'space', raw: ' ' });
    this.redecodeAndRenderClause(clause);
    this.applyPendingPatchesIfAny();
    this.scheduleLayer2Rescore(clause, 40);
  }

  private shouldConvertPunctuation(key: string): boolean {
    if (!this.activeClause) {
      // Check char right before caret: if CJK, convert punctuation to Chinese punctuation
      if (!this.activeElement) return false;
      const pos = this.editorAdapter.getTextAndCaret(this.activeElement);
      if (!pos || pos.caretOffset === 0) return false;
      const prevCh = pos.text[pos.caretOffset - 1] ?? '';
      return /[\u4e00-\u9fff]/.test(prevCh);
    }

    // If the clause currently ends with an English token and key is '.' (e.g. file.ts / v1.0), keep ASCII
    const lastSeg = this.activeClause.segments[this.activeClause.segments.length - 1];
    if (key === '.' && lastSeg && (lastSeg.lang === 'en' || lastSeg.lang === 'raw')) {
      return false;
    }
    // If the clause contains any Chinese segment, use Chinese punctuation
    return this.activeClause.segments.some((s) => s.lang === 'zh');
  }

  private handlePunctuationKey(el: HTMLElement, key: string): void {
    this.lastKeystrokeAt = Date.now();
    const mapped = CHINESE_PUNCTUATION_MAP[key] ?? key;

    if (this.activeClause && this.isCaretAtActiveClauseEnd(el)) {
      if (this.activeClause.ghostKey) {
        this.flushGhostKeyToClause();
      }
      this.activeClause.tokens.push({ kind: 'punct', raw: mapped });
      this.redecodeAndRenderClause(this.activeClause);
      // Trigger fast final rescore on clause boundary, then keep clause available as recentClause
      this.scheduleLayer2Rescore(this.activeClause, 20);
      this.recentClause = this.activeClause;
      this.activeClause = null;
      return;
    }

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
    if (lastTok.kind === 'word' && lastTok.raw.length > 1) {
      // Remove last Xiaohe syllable (2 chars) if last segment is zh, else 1 char for English
      const lastSeg = clause.segments[clause.segments.length - 1];
      const trimLen = lastSeg?.lang === 'zh' && lastTok.raw.length >= 2 ? 2 : 1;
      lastTok.raw = lastTok.raw.slice(0, -trimLen);
      if (lastTok.raw.length === 0) {
        clause.tokens.pop();
      }
    } else {
      clause.tokens.pop();
    }

    this.redecodeAndRenderClause(clause);
    if (clause.tokens.length === 0) {
      this.activeClause = null;
    } else {
      this.scheduleLayer2Rescore(clause);
    }
    return true;
  }

  private redecodeAndRenderClause(clause: ActiveClause): void {
    clause.revision += 1;
    const decoded = this.decoder.decodeClause(clause.tokens, {
      autoSpaceCjkLatin: this.settings.autoSpaceCjkLatin,
      autoPunctuation: this.settings.autoPunctuation,
    });

    // Preserve any user-locked choices from earlier manual arrow reselection
    for (let i = 0; i < decoded.length; i++) {
      const seg = decoded[i];
      const lockKey = `${i}:${seg.raw}`;
      const lockedText = clause.lockedChoices.get(lockKey);
      if (lockedText && seg.alternatives.includes(lockedText)) {
        seg.text = lockedText;
        seg.selectedIndex = seg.alternatives.indexOf(lockedText);
        seg.userLocked = true;
        seg.uncertain = false;
      }
    }

    const rendered = renderSegmentsWithSpans(decoded, this.settings.autoSpaceCjkLatin);
    const start = clause.anchorOffset;
    const end = clause.anchorOffset + clause.renderedLength;
    const newCaret = start + rendered.text.length;

    const ok = this.editorAdapter.replaceRange(clause.element, start, end, rendered.text, newCaret);
    if (ok) {
      clause.segments = decoded;
      clause.spans = rendered.spans;
      clause.renderedLength = rendered.text.length;
      this.updateHighlightsForClause(clause);
      this.caretIndicator.updatePosition(clause.element);
    }
  }

  private updateHighlightsForClause(clause: ActiveClause): void {
    const ranges = clause.spans
      .filter((sp) => clause.segments[sp.index]?.uncertain)
      .map((sp) => ({
        start: clause.anchorOffset + sp.start,
        end: clause.anchorOffset + sp.end,
      }));
    this.editorAdapter.updateUncertainHighlights(clause.element, ranges);
  }

  private commitActiveClause(): void {
    if (!this.activeClause) return;
    if (this.activeClause.ghostKey) {
      this.flushGhostKeyToClause();
    }
    this.applyPendingPatchesIfAny();
    this.recentClause = this.activeClause;
    this.activeClause = null;
  }

  private scheduleLayer2Rescore(clause: ActiveClause, overrideDelayMs?: number): void {
    if (this.rescoreTimer !== null) {
      clearTimeout(this.rescoreTimer);
      this.rescoreTimer = null;
    }

    const hasUncertain = clause.segments.some(
      (s) => !s.userLocked && s.alternatives.length > 1 && s.uncertain
    );
    if (!hasUncertain) return;

    const delay = overrideDelayMs ?? this.settings.rescoreDelayMs;
    const targetRevision = clause.revision;

    this.rescoreTimer = setTimeout(() => {
      this.rescoreTimer = null;
      void this.executeLayer2Rescore(clause, targetRevision);
    }, delay);
  }

  private async executeLayer2Rescore(clause: ActiveClause, targetRevision: number): Promise<void> {
    if (clause.revision !== targetRevision) return;

    const pos = this.editorAdapter.getTextAndCaret(clause.element);
    const leftContext = pos
      ? pos.text.slice(Math.max(0, clause.anchorOffset - 120), clause.anchorOffset)
      : '';

    const req: RescoreRequest = {
      requestId: `req_${Date.now()}_${targetRevision}`,
      pageSummary: this.hotwords.pageSummary,
      domainKind: this.hotwords.domainKind,
      leftContext,
      segments: clause.segments.map((s) => ({
        id: s.id,
        raw: s.raw,
        text: s.text,
        alternatives: s.alternatives,
        uncertain: s.uncertain,
        userLocked: s.userLocked,
        lang: s.lang,
      })),
      settings: {
        aiBackend: this.settings.aiBackend,
        ollamaUrl: this.settings.ollamaUrl,
        ollamaModel: this.settings.ollamaModel,
      },
    };

    const res = await this.dispatchRescoreRequest(req);
    if (!res || clause.revision !== targetRevision) return;

    this.lastBackendUsed = res.backendUsed;
    this.lastLatencyMs = res.latencyMs;
    if (res.patches.length === 0) return;

    // Layer 3 Idle-Window Patching: avoid mutating DOM mid-burst keystrokes
    const sinceLastKey = Date.now() - this.lastKeystrokeAt;
    if (sinceLastKey >= this.idlePatchWindowMs) {
      this.applyPatchesToClause(clause, res.patches);
    } else {
      this.pendingPatches = { revision: targetRevision, patches: res.patches };
      if (this.idlePatchTimer !== null) clearTimeout(this.idlePatchTimer);
      this.idlePatchTimer = setTimeout(() => {
        this.idlePatchTimer = null;
        this.applyPendingPatchesIfAny();
      }, this.idlePatchWindowMs - sinceLastKey + 10);
    }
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
    if (!this.pendingPatches) return;
    const clause = this.activeClause ?? this.recentClause;
    const { revision, patches } = this.pendingPatches;
    this.pendingPatches = null;
    if (clause && clause.revision === revision) {
      this.applyPatchesToClause(clause, patches);
    }
  }

  private applyPatchesToClause(clause: ActiveClause, patches: RescorePatch[]): void {
    const pos = this.editorAdapter.getTextAndCaret(clause.element);
    if (!pos) return;

    const currentCaret = pos.caretOffset;
    let changed = false;

    for (const patch of patches) {
      const seg = clause.segments.find((s) => s.id === patch.segmentId);
      if (!seg || seg.userLocked) continue;
      if (!seg.alternatives.includes(patch.newText)) continue; // 0% hallucination guard
      if (seg.text === patch.newText) continue;

      seg.text = patch.newText;
      seg.selectedIndex = seg.alternatives.indexOf(patch.newText);
      seg.patched = true;
      changed = true;
    }

    if (!changed) return;

    const prevEnd = clause.anchorOffset + clause.renderedLength;
    const rendered = renderSegmentsWithSpans(clause.segments, this.settings.autoSpaceCjkLatin);
    const delta = rendered.text.length - clause.renderedLength;

    // Preserve caret accurately relative to patch edits
    const nextCaret =
      currentCaret >= prevEnd
        ? clause.anchorOffset + rendered.text.length
        : Math.max(clause.anchorOffset, Math.min(clause.anchorOffset + rendered.text.length, currentCaret + delta));

    const ok = this.editorAdapter.replaceRange(
      clause.element,
      clause.anchorOffset,
      prevEnd,
      rendered.text,
      nextCaret
    );
    if (ok) {
      clause.spans = rendered.spans;
      clause.renderedLength = rendered.text.length;
      this.updateHighlightsForClause(clause);
      this.caretIndicator.updatePosition(clause.element);
    }
  }

  private syncReselectBarWithCaret(): void {
    const el = this.activeElement;
    if (!el) return;
    const pos = this.editorAdapter.getTextAndCaret(el);
    if (!pos) {
      this.reselectBar.hide();
      this.activeReselectTarget = null;
      return;
    }

    const clauses = [this.activeClause, this.recentClause].filter(
      (c): c is ActiveClause => Boolean(c && c.element === el)
    );

    for (const clause of clauses) {
      const relCaret = pos.caretOffset - clause.anchorOffset;
      if (relCaret < 0 || relCaret > clause.renderedLength) continue;

      for (const sp of clause.spans) {
        const seg = clause.segments[sp.index];
        if (!seg || seg.alternatives.length <= 1) continue;
        // Show bar when caret rests inside an uncertain token or explicitly stepped back into any multi-candidate token
        const inside = relCaret >= sp.start && relCaret <= sp.end;
        const steppedBack = relCaret < clause.renderedLength;
        if (inside && (seg.uncertain || steppedBack)) {
          this.activeReselectTarget = { clause, segmentIndex: sp.index };
          this.reselectBar.show({
            element: el,
            segment: seg,
            isMultiline: this.editorAdapter.isMultiline(el),
          });
          return;
        }
      }
    }

    this.reselectBar.hide();
    this.activeReselectTarget = null;
  }

  private applyManualCandidateSelection(
    clause: ActiveClause,
    segmentIndex: number,
    candidateIndex: number
  ): void {
    const seg = clause.segments[segmentIndex];
    if (!seg || candidateIndex < 0 || candidateIndex >= seg.alternatives.length) return;

    const chosen = seg.alternatives[candidateIndex];
    seg.text = chosen;
    seg.selectedIndex = candidateIndex;
    seg.userLocked = true;
    seg.uncertain = false;
    clause.lockedChoices.set(`${segmentIndex}:${seg.raw}`, chosen);

    const prevEnd = clause.anchorOffset + clause.renderedLength;
    const rendered = renderSegmentsWithSpans(clause.segments, this.settings.autoSpaceCjkLatin);
    const updatedSpan = rendered.spans[segmentIndex];
    const nextCaret = updatedSpan
      ? clause.anchorOffset + updatedSpan.end
      : clause.anchorOffset + rendered.text.length;

    const ok = this.editorAdapter.replaceRange(
      clause.element,
      clause.anchorOffset,
      prevEnd,
      rendered.text,
      nextCaret
    );

    if (ok) {
      clause.spans = rendered.spans;
      clause.renderedLength = rendered.text.length;
      this.updateHighlightsForClause(clause);
      this.reselectBar.updateSelection(candidateIndex);
      this.caretIndicator.updatePosition(clause.element);
    }
  }
}

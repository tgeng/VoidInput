import type { TextAndCaret } from './editor-adapter';

const GDOCS_URL_RE = /^https:\/\/docs\.google\.com\/document\//i;
const GDOCS_ID_RE = /\/document\/(?:u\/\d+\/)?d\/([a-zA-Z0-9_-]+)/;
const GDOCS_TARGET_ATTR = 'data-voidinput-gdocs-target';
const MAX_SESSION_HISTORY_CHARS = 800;
const MAX_EXPORT_TEXT_CHARS = 12_000;
const EXPORT_FETCH_TIMEOUT_MS = 2500;

/**
 * WeakSet of synthetic events dispatched by GoogleDocsShadowAdapter so VoidInputController's
 * capture-phase listeners let them pass straight through to Google Docs' Kix engine untouched.
 */
const syntheticGoogleDocsEvents = new WeakSet<Event>();

/** Maps a Google Docs iframe editable target back to its host top-level Document. */
const gdocsTopDocMap = new WeakMap<HTMLElement, Document>();

export function isSyntheticGoogleDocsEvent(ev: Event): boolean {
  return syntheticGoogleDocsEvents.has(ev);
}

export function isGoogleDocsUrl(url: string): boolean {
  return Boolean(url && GDOCS_URL_RE.test(url.trim()));
}

export function extractGoogleDocId(url: string): string | null {
  if (!url) return null;
  const match = url.match(GDOCS_ID_RE);
  return match?.[1] ?? null;
}

/**
 * Returns true when running inside Google Docs' hidden `docs-texteventtarget-iframe`.
 * We skip mounting a duplicate VoidInputController inside that 1px iframe because the
 * top-frame controller attaches directly to its same-origin `contentDocument`.
 */
export function isInsideGoogleDocsEventIframe(win: Window | null | undefined): boolean {
  if (!win) return false;
  try {
    const frameEl = win.frameElement as Element | null;
    if (!frameEl) return false;
    return (
      frameEl.classList?.contains('docs-texteventtarget-iframe') ||
      frameEl.getAttribute('title')?.toLowerCase() === 'document content'
    );
  } catch {
    return false;
  }
}

export function findGoogleDocsTextEventIframe(doc: Document | null | undefined): HTMLIFrameElement | null {
  if (!doc?.querySelector) return null;
  const byClass = doc.querySelector('iframe.docs-texteventtarget-iframe') as HTMLIFrameElement | null;
  if (byClass) return byClass;
  return null;
}

export function findGoogleDocsInputTarget(doc: Document | null | undefined): HTMLElement | null {
  const iframe = findGoogleDocsTextEventIframe(doc);
  if (!iframe) return null;
  try {
    const iframeDoc = iframe.contentDocument;
    if (!iframeDoc) return null;
    const editable =
      (iframeDoc.querySelector('[contenteditable="true"]') as HTMLElement | null) ??
      (iframeDoc.querySelector('[contenteditable]') as HTMLElement | null) ??
      iframeDoc.body;
    if (!editable) return null;
    editable.setAttribute(GDOCS_TARGET_ATTR, '1');
    if (doc) {
      gdocsTopDocMap.set(editable, doc);
    }
    return editable;
  } catch {
    return null;
  }
}

export function isGoogleDocsInputElement(el: EventTarget | null): boolean {
  if (!el || typeof el !== 'object') return false;
  const node = el as Node;
  if (node.nodeType !== 1) return false;
  const htmlEl = el as HTMLElement;
  if (htmlEl.getAttribute?.(GDOCS_TARGET_ATTR) === '1' || gdocsTopDocMap.has(htmlEl)) {
    return true;
  }
  try {
    const win = htmlEl.ownerDocument?.defaultView;
    if (isInsideGoogleDocsEventIframe(win)) {
      const topDoc = win?.parent?.document;
      if (topDoc) {
        gdocsTopDocMap.set(htmlEl, topDoc);
      }
      htmlEl.setAttribute(GDOCS_TARGET_ATTR, '1');
      return true;
    }
  } catch {
    // Ignore cross-origin frame access errors
  }
  return false;
}

export function getGoogleDocsTopDocument(el: Element | null | undefined): Document | null {
  if (!el) return null;
  const mapped = gdocsTopDocMap.get(el as HTMLElement);
  if (mapped) return mapped;
  try {
    const parentDoc = el.ownerDocument?.defaultView?.parent?.document;
    if (parentDoc && parentDoc !== el.ownerDocument) {
      return parentDoc;
    }
  } catch {
    // Cross-origin
  }
  return el.ownerDocument ?? null;
}

/**
 * Locate the visible `.kix-cursor-caret` element rendered by Google Docs in the top-level
 * document so VoidInput's `#top-layer` caret indicator and Slot-Machine drum align pixel-accurately.
 */
export function getGoogleDocsCaretRect(el: Element): DOMRect | null {
  const topDoc = getGoogleDocsTopDocument(el);
  if (!topDoc?.querySelectorAll) return null;

  const carets = topDoc.querySelectorAll('.kix-cursor-caret');
  let bestRect: DOMRect | null = null;
  for (let i = 0; i < carets.length; i++) {
    const caret = carets[i] as HTMLElement;
    const cursorWrapper = caret.closest?.('.kix-cursor') as HTMLElement | null;
    if (cursorWrapper) {
      // Skip collaborator cursors (`.kix-cursor-other` or visible `.kix-cursor-name` label) and hidden cursors
      if (cursorWrapper.classList?.contains('kix-cursor-other')) continue;
      const wrapperStyle = cursorWrapper.getAttribute('style') ?? '';
      if (/display\s*:\s*none/i.test(wrapperStyle)) continue;
      const nameTag = cursorWrapper.querySelector('.kix-cursor-name') as HTMLElement | null;
      if (nameTag && nameTag.textContent?.trim()) continue;
    }
    const rect = caret.getBoundingClientRect();
    if (rect.height > 0 && (rect.left > 0 || rect.top > 0 || rect.width > 0)) {
      bestRect = rect;
      break;
    }
  }

  if (bestRect) {
    return bestRect;
  }

  // Fallback to first caret with non-zero height even at (0,0) in headless/jsdom tests
  for (let i = 0; i < carets.length; i++) {
    const rect = (carets[i] as HTMLElement).getBoundingClientRect();
    if (rect.height > 0) {
      return rect;
    }
  }
  return null;
}

/**
 * Estimate a character/word highlight DOMRect on Google Docs Canvas relative to `.kix-cursor-caret`
 * using the shadow buffer's current caret offset.
 */
export function getGoogleDocsRangeRect(
  el: Element,
  startOffset: number,
  endOffset: number
): DOMRect | null {
  const caretRect = getGoogleDocsCaretRect(el);
  if (!caretRect) return null;

  const pos = googleDocsAdapter.getTextAndCaret(el as HTMLElement);
  if (!pos) return caretRect;

  const avgCharWidth = Math.max(10, Math.round(caretRect.height * 0.72));
  const clampedStart = Math.max(0, Math.min(startOffset, pos.text.length));
  const clampedEnd = Math.max(clampedStart, Math.min(endOffset, pos.text.length));
  const spanLen = Math.max(1, clampedEnd - clampedStart);
  const charsBeforeCaret = pos.caretOffset - clampedStart;

  const left = Math.max(0, caretRect.left - charsBeforeCaret * avgCharWidth);
  const width = Math.max(avgCharWidth, spanLen * avgCharWidth);

  if (typeof DOMRect === 'function') {
    return new DOMRect(left, caretRect.top, width, caretRect.height);
  }
  return {
    x: left,
    y: caretRect.top,
    left,
    top: caretRect.top,
    width,
    height: caretRect.height,
    right: left + width,
    bottom: caretRect.top + caretRect.height,
    toJSON: () => ({ left, top: caretRect.top, width, height: caretRect.height }),
  } as DOMRect;
}

/**
 * Collect document title & any visible Google Docs accessibility / screen-reader DOM text
 * as a zero-network fallback when `/export?format=txt` is unavailable or blocked by enterprise policy.
 */
export function collectGoogleDocsAccessibilityText(doc: Document, maxChars = 1200): string {
  const parts: string[] = [];

  const titleInput = doc.querySelector('input.docs-title-input') as HTMLInputElement | null;
  const docTitle = titleInput?.value?.trim();
  if (docTitle) {
    parts.push(docTitle);
  }

  const a11ySelectors = [
    '.kix-appview-editor [role="textbox"]',
    '.docs-texteventtarget-iframe-a11y',
    '[aria-live="polite"]',
    '.kix-paragraphrenderer',
    '.kix-lineview-text-block',
  ];
  for (const sel of a11ySelectors) {
    const nodes = doc.querySelectorAll(sel);
    for (let i = 0; i < nodes.length && i < 20; i++) {
      const txt = nodes[i].textContent?.replace(/\s+/g, ' ').trim();
      if (txt && txt.length >= 2) {
        parts.push(txt);
      }
    }
  }

  const joined = parts.join(' ').replace(/\s+/g, ' ').trim();
  return joined.length > maxChars ? joined.slice(-maxChars).trimStart() : joined;
}

/**
 * Fetch the full plain text of the currently open Google Doc via same-origin `/export?format=txt`
 * using the browser's existing authenticated Google session (zero OAuth, zero Apps Script Add-on!).
 * Returns `null` cleanly if offline, timed out, or blocked by document download restrictions.
 */
export async function fetchGoogleDocPlainText(
  docUrl: string,
  fetchImpl: typeof fetch = fetch
): Promise<string | null> {
  const docId = extractGoogleDocId(docUrl);
  if (!docId || typeof fetchImpl !== 'function') return null;

  const exportUrl = `https://docs.google.com/document/d/${docId}/export?format=txt`;
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timer =
    controller !== null
      ? setTimeout(() => {
          controller.abort();
        }, EXPORT_FETCH_TIMEOUT_MS)
      : null;

  try {
    const resp = await fetchImpl(exportUrl, {
      method: 'GET',
      credentials: 'include',
      ...(controller ? { signal: controller.signal } : {}),
    });
    if (!resp.ok) return null;
    const contentType = (resp.headers?.get?.('content-type') ?? '').toLowerCase();
    // Reject HTML login / permission-denied pages
    if (contentType && !contentType.includes('text/plain') && contentType.includes('text/html')) {
      return null;
    }
    const rawText = await resp.text();
    const cleaned = rawText.replace(/^\uFEFF/, '').trim();
    if (!cleaned || /^<!doctype\s+html|^<html[\s>]/i.test(cleaned)) {
      return null;
    }
    return cleaned.length > MAX_EXPORT_TEXT_CHARS
      ? cleaned.slice(-MAX_EXPORT_TEXT_CHARS).trimStart()
      : cleaned;
  } catch {
    return null;
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

interface GoogleDocsShadowState {
  /** Virtual committed + live-composing text for the current uninterrupted paragraph */
  text: string;
  /** Virtual caret offset within `text` (0..text.length) */
  caretOffset: number;
  /** Active synthetic IME composition tracking (prevents Undo stack fragmentation in Docs) */
  compActive: boolean;
  compStart: number;
  compText: string;
  /** Rolling tail of recently typed text in this Docs session (feeds OpenJev recentContext) */
  sessionHistory: string;
}

const COMMIT_BOUNDARY_TAIL_RE = /[\s,.!?;:，。！？；：、（）()[\]{}"'“”‘’]$/;

function computeMinimalDiff(
  prev: string,
  next: string
): { diffStart: number; oldLen: number; diffReplacement: string } {
  let prefix = 0;
  const minLen = Math.min(prev.length, next.length);
  while (prefix < minLen && prev[prefix] === next[prefix]) {
    prefix++;
  }
  let suffix = 0;
  while (
    suffix < prev.length - prefix &&
    suffix < next.length - prefix &&
    prev[prev.length - 1 - suffix] === next[next.length - 1 - suffix]
  ) {
    suffix++;
  }
  return {
    diffStart: prefix,
    oldLen: prev.length - prefix - suffix,
    diffReplacement: next.slice(prefix, next.length - suffix),
  };
}

function getKeyCode(key: string): { code: string; keyCode: number } {
  switch (key) {
    case 'Backspace':
      return { code: 'Backspace', keyCode: 8 };
    case 'ArrowLeft':
      return { code: 'ArrowLeft', keyCode: 37 };
    case 'ArrowRight':
      return { code: 'ArrowRight', keyCode: 39 };
    default:
      return { code: key, keyCode: 0 };
  }
}

/**
 * Virtual Shadow-Buffer + Composition-First adapter for Google Docs Canvas (`docs-texteventtarget-iframe`).
 *
 * Bridges VoidInput's exact `(text, caretOffset)` + `replaceRange(start, end, replacement, targetCaret)`
 * contract onto Google Docs' hidden `contenteditable` event target:
 * - Happy Path live typing uses synthetic `compositionstart` / `compositionupdate` / `compositionend`
 *   so Google Docs renders smooth live Xiaohe decoding with ZERO Backspace churn and clean `Ctrl+Z`.
 * - Out-of-band Layer 2 OpenJev patches and Slot-Machine edits translate minimal diffs into atomic
 *   synthetic `ArrowLeft`/`ArrowRight` + `Shift+ArrowLeft` + `insertText` mutations while keeping
 *   the caret accurately restored.
 */
export class GoogleDocsShadowAdapter {
  private readonly states = new WeakMap<HTMLElement, GoogleDocsShadowState>();

  private getOrCreateState(el: HTMLElement): GoogleDocsShadowState {
    let state = this.states.get(el);
    if (!state) {
      state = {
        text: '',
        caretOffset: 0,
        compActive: false,
        compStart: 0,
        compText: '',
        sessionHistory: '',
      };
      this.states.set(el, state);
    }
    return state;
  }

  getTextAndCaret(el: HTMLElement): TextAndCaret {
    const state = this.getOrCreateState(el);
    return { text: state.text, caretOffset: state.caretOffset };
  }

  getBlockText(el: HTMLElement): string {
    return this.getOrCreateState(el).text;
  }

  getSessionHistory(el: HTMLElement | null | undefined): string {
    if (!el) return '';
    const state = this.states.get(el);
    if (!state) return '';
    const combined = `${state.sessionHistory} ${state.text}`.replace(/\s+/g, ' ').trim();
    return combined.length > MAX_SESSION_HISTORY_CHARS
      ? combined.slice(-MAX_SESSION_HISTORY_CHARS).trimStart()
      : combined;
  }

  /** Commit any active synthetic composition cleanly into Google Docs' Canvas. */
  commitComposition(el: HTMLElement): void {
    const state = this.states.get(el);
    if (!state || !state.compActive) return;

    const committedData = state.compText;
    state.compActive = false;
    state.compStart = 0;
    state.compText = '';

    this.dispatchCompositionEvent(el, 'compositionend', committedData);
    this.dispatchInputEvent(el, 'insertFromComposition', committedData, false);
    this.clearHiddenTargetDom(el);
  }

  /**
   * Reset the virtual paragraph shadow buffer (e.g. when the user clicks elsewhere on Canvas,
   * navigates vertically with ArrowUp/ArrowDown, or runs Ctrl+Z/Ctrl+V) while archiving
   * previously typed text into `sessionHistory` for OpenJev context.
   */
  resetShadowState(el: HTMLElement, commitActiveComp = true): void {
    const state = this.states.get(el);
    if (!state) return;

    if (commitActiveComp && state.compActive) {
      this.commitComposition(el);
    } else {
      state.compActive = false;
      state.compStart = 0;
      state.compText = '';
    }

    if (state.text.trim()) {
      const merged = `${state.sessionHistory} ${state.text}`.replace(/\s+/g, ' ').trim();
      state.sessionHistory =
        merged.length > MAX_SESSION_HISTORY_CHARS
          ? merged.slice(-MAX_SESSION_HISTORY_CHARS).trimStart()
          : merged;
    }
    state.text = '';
    state.caretOffset = 0;
  }

  /**
   * Keep the virtual shadow caret synchronized when the user presses native keys that
   * VoidInput passes through to Google Docs (ArrowLeft/ArrowRight stay 100% unblocked;
   * vertical/jump/selection/undo keys safely reset shadow state).
   * Returns `true` if the shadow buffer remains continuous, `false` if it was reset.
   */
  handleNativeKey(
    el: HTMLElement,
    key: string,
    hasModifier: boolean,
    shiftKey = false
  ): boolean {
    const state = this.states.get(el);
    if (!state) return true;

    if (hasModifier) {
      const lower = key.toLowerCase();
      // Ctrl/Cmd + A/Z/Y/X/V/Arrow/Backspace/Delete mutates or jumps canvas caret -> reset safely
      if (
        ['a', 'z', 'y', 'x', 'v', 'backspace', 'delete'].includes(lower) ||
        key.startsWith('Arrow')
      ) {
        this.resetShadowState(el, true);
        return false;
      }
      return true;
    }

    if (key === 'ArrowLeft') {
      if (state.compActive) this.commitComposition(el);
      if (shiftKey) {
        this.resetShadowState(el, false);
        return false;
      }
      if (state.caretOffset > 0) {
        state.caretOffset -= 1;
        return true;
      }
      this.resetShadowState(el, false);
      return false;
    }

    if (key === 'ArrowRight') {
      if (state.compActive) this.commitComposition(el);
      if (shiftKey) {
        this.resetShadowState(el, false);
        return false;
      }
      if (state.caretOffset < state.text.length) {
        state.caretOffset += 1;
        return true;
      }
      this.resetShadowState(el, false);
      return false;
    }

    if (key === 'Backspace') {
      if (state.compActive) this.commitComposition(el);
      if (state.caretOffset > 0) {
        state.text =
          state.text.slice(0, state.caretOffset - 1) + state.text.slice(state.caretOffset);
        state.caretOffset -= 1;
        return true;
      }
      this.resetShadowState(el, false);
      return false;
    }

    if (key === 'Delete') {
      if (state.compActive) this.commitComposition(el);
      if (state.caretOffset < state.text.length) {
        state.text =
          state.text.slice(0, state.caretOffset) + state.text.slice(state.caretOffset + 1);
        return true;
      }
      this.resetShadowState(el, false);
      return false;
    }

    if (key === 'Enter' || key === 'Tab') {
      this.resetShadowState(el, true);
      return false;
    }

    if (
      key === 'ArrowUp' ||
      key === 'ArrowDown' ||
      key === 'Home' ||
      key === 'End' ||
      key === 'PageUp' ||
      key === 'PageDown'
    ) {
      this.resetShadowState(el, true);
      return false;
    }

    // Native pass-through printable char (digits, ASCII punctuation, spaces outside active clause)
    if (key.length === 1) {
      if (state.compActive) this.commitComposition(el);
      state.text =
        state.text.slice(0, state.caretOffset) + key + state.text.slice(state.caretOffset);
      state.caretOffset += 1;
      return true;
    }

    return true;
  }

  replaceRange(
    el: HTMLElement,
    start: number,
    end: number,
    replacement: string,
    targetCaretOffset?: number
  ): boolean {
    const state = this.getOrCreateState(el);
    const clampedStart = Math.max(0, Math.min(start, state.text.length));
    const clampedEnd = Math.max(clampedStart, Math.min(end, state.text.length));
    const expectedText =
      state.text.slice(0, clampedStart) + replacement + state.text.slice(clampedEnd);
    const targetCaret = Math.max(
      0,
      Math.min(
        targetCaretOffset !== undefined ? targetCaretOffset : clampedStart + replacement.length,
        expectedText.length
      )
    );

    if (expectedText === state.text) {
      if (targetCaret !== state.caretOffset) {
        if (state.compActive) this.commitComposition(el);
        this.moveCanvasCaret(el, targetCaret - state.caretOffset);
        state.caretOffset = targetCaret;
      }
      return true;
    }

    const { diffStart, oldLen, diffReplacement } = computeMinimalDiff(state.text, expectedText);

    // Path A1: Start a fresh live IME composition at the caret (smooth typing, zero undo churn!)
    if (
      !state.compActive &&
      oldLen === 0 &&
      diffStart === state.caretOffset &&
      diffReplacement.length > 0 &&
      targetCaret === diffStart + diffReplacement.length &&
      !COMMIT_BOUNDARY_TAIL_RE.test(diffReplacement)
    ) {
      state.compActive = true;
      state.compStart = diffStart;
      state.compText = diffReplacement;
      state.text = expectedText;
      state.caretOffset = targetCaret;

      this.dispatchCompositionEvent(el, 'compositionstart', '');
      this.dispatchCompositionEvent(el, 'compositionupdate', diffReplacement);
      this.setHiddenTargetText(el, diffReplacement);
      this.dispatchInputEvent(el, 'insertCompositionText', diffReplacement, true);
      return true;
    }

    // Path A2: Continue or finalize an active live IME composition cleanly in place
    if (state.compActive) {
      const compEnd = state.compStart + state.compText.length;
      const editInsideComp =
        diffStart >= state.compStart &&
        diffStart + oldLen <= compEnd &&
        targetCaret === expectedText.length &&
        compEnd === state.text.length;

      if (editInsideComp) {
        const nextCompText = expectedText.slice(state.compStart);
        state.text = expectedText;
        state.caretOffset = targetCaret;

        if (nextCompText.length === 0) {
          state.compActive = false;
          state.compStart = 0;
          state.compText = '';
          this.dispatchCompositionEvent(el, 'compositionupdate', '');
          this.dispatchCompositionEvent(el, 'compositionend', '');
          this.clearHiddenTargetDom(el);
          return true;
        }

        state.compText = nextCompText;
        this.dispatchCompositionEvent(el, 'compositionupdate', nextCompText);
        this.setHiddenTargetText(el, nextCompText);
        this.dispatchInputEvent(el, 'insertCompositionText', nextCompText, true);

        // Auto-finalize composition cleanly when ending on space or boundary punctuation
        if (COMMIT_BOUNDARY_TAIL_RE.test(diffReplacement)) {
          this.commitComposition(el);
        }
        return true;
      }

      // Edit touches outside active composition (e.g., Layer 2 patching earlier word or backspacing past comp):
      // finalize current composition first so committed Canvas text matches `state.text`!
      this.commitComposition(el);
    }

    // Path B: Atomic Canvas mutation on committed text (supports out-of-band Layer 2 patches,
    // Backspace, and Slot-Machine previews anywhere inside the active shadow paragraph!)
    const committedDiff = computeMinimalDiff(state.text, expectedText);
    const editEnd = committedDiff.diffStart + committedDiff.oldLen;

    // 1. Move Canvas caret to end of the span being replaced/deleted
    if (state.caretOffset !== editEnd) {
      this.moveCanvasCaret(el, editEnd - state.caretOffset);
      state.caretOffset = editEnd;
    }

    // 2. Replace or delete `oldLen` chars before caret
    if (committedDiff.oldLen > 0) {
      if (committedDiff.diffReplacement.length > 0) {
        // Select `oldLen` chars leftward with Shift+ArrowLeft, then insert replacement atomically
        for (let i = 0; i < committedDiff.oldLen; i++) {
          this.dispatchSyntheticKey(el, 'ArrowLeft', true);
        }
        this.insertCommittedText(el, committedDiff.diffReplacement);
      } else {
        for (let i = 0; i < committedDiff.oldLen; i++) {
          this.dispatchSyntheticKey(el, 'Backspace', false);
        }
      }
    } else if (committedDiff.diffReplacement.length > 0) {
      this.insertCommittedText(el, committedDiff.diffReplacement);
    }

    const caretAfterInsert = committedDiff.diffStart + committedDiff.diffReplacement.length;
    state.text = expectedText;
    state.caretOffset = caretAfterInsert;

    // 3. Restore Canvas caret back to `targetCaret` (e.g. after patching an earlier word!)
    if (targetCaret !== caretAfterInsert) {
      this.moveCanvasCaret(el, targetCaret - caretAfterInsert);
      state.caretOffset = targetCaret;
    }

    return true;
  }

  private moveCanvasCaret(el: HTMLElement, delta: number): void {
    if (delta === 0) return;
    const key = delta < 0 ? 'ArrowLeft' : 'ArrowRight';
    const steps = Math.abs(delta);
    for (let i = 0; i < steps; i++) {
      this.dispatchSyntheticKey(el, key, false);
    }
  }

  private insertCommittedText(el: HTMLElement, text: string): void {
    if (!text) return;
    const doc = el.ownerDocument;

    // Try native execCommand('insertText') first (Google Docs' Kix target intercepts this via beforeinput/input)
    let inserted = false;
    try {
      if (typeof doc.execCommand === 'function') {
        inserted = doc.execCommand('insertText', false, text);
      }
    } catch {
      inserted = false;
    }

    if (!inserted) {
      // Fallback: atomic composition commit sequence (always honored by Google Docs Kix IME pipeline)
      this.dispatchCompositionEvent(el, 'compositionstart', '');
      this.dispatchCompositionEvent(el, 'compositionupdate', text);
      this.setHiddenTargetText(el, text);
      this.dispatchInputEvent(el, 'insertCompositionText', text, true);
      this.dispatchCompositionEvent(el, 'compositionend', text);
      this.dispatchInputEvent(el, 'insertFromComposition', text, false);
    }

    this.clearHiddenTargetDom(el);
  }

  private dispatchSyntheticKey(el: HTMLElement, key: string, shiftKey: boolean): void {
    const win = el.ownerDocument?.defaultView;
    const KeyEventCtor = win?.KeyboardEvent ?? KeyboardEvent;
    const { code, keyCode } = getKeyCode(key);
    const init: KeyboardEventInit = {
      key,
      code,
      keyCode,
      which: keyCode,
      shiftKey,
      bubbles: true,
      cancelable: true,
      composed: true,
    };

    const down = new KeyEventCtor('keydown', init);
    syntheticGoogleDocsEvents.add(down);
    el.dispatchEvent(down);

    const up = new KeyEventCtor('keyup', init);
    syntheticGoogleDocsEvents.add(up);
    el.dispatchEvent(up);
  }

  private dispatchCompositionEvent(
    el: HTMLElement,
    type: 'compositionstart' | 'compositionupdate' | 'compositionend',
    data: string
  ): void {
    const win = el.ownerDocument?.defaultView;
    const CompCtor = win?.CompositionEvent ?? (typeof CompositionEvent !== 'undefined' ? CompositionEvent : null);
    let ev: Event;
    if (CompCtor) {
      ev = new CompCtor(type, { data, bubbles: true, cancelable: true, composed: true });
    } else {
      const EvCtor = win?.Event ?? Event;
      ev = new EvCtor(type, { bubbles: true, cancelable: true, composed: true });
      try {
        Object.defineProperty(ev, 'data', { value: data });
      } catch {
        // Ignore readonly fallback
      }
    }
    syntheticGoogleDocsEvents.add(ev);
    el.dispatchEvent(ev);
  }

  private dispatchInputEvent(
    el: HTMLElement,
    inputType: string,
    data: string,
    isComposing: boolean
  ): void {
    const win = el.ownerDocument?.defaultView;
    const InputCtor = win?.InputEvent ?? (typeof InputEvent !== 'undefined' ? InputEvent : null);
    let ev: Event;
    if (InputCtor) {
      ev = new InputCtor('input', {
        data,
        inputType,
        isComposing,
        bubbles: true,
        cancelable: false,
        composed: true,
      });
    } else {
      const EvCtor = win?.Event ?? Event;
      ev = new EvCtor('input', { bubbles: true, cancelable: false, composed: true });
    }
    syntheticGoogleDocsEvents.add(ev);
    el.dispatchEvent(ev);
  }

  private setHiddenTargetText(el: HTMLElement, text: string): void {
    try {
      if (el.textContent !== text) {
        el.textContent = text;
      }
    } catch {
      // Ignore DOM restrictions
    }
  }

  private clearHiddenTargetDom(el: HTMLElement): void {
    try {
      if (el.textContent) {
        el.textContent = '';
      }
    } catch {
      // Ignore DOM restrictions
    }
  }
}

export const googleDocsAdapter = new GoogleDocsShadowAdapter();

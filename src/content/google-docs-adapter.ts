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
  /** Virtual committed text for the current uninterrupted paragraph */
  text: string;
  /** Virtual caret offset within `text` (UTF-16 index, 0..text.length) */
  caretOffset: number;
  /** Rolling tail of recently typed text in this Docs session (feeds OpenJev recentContext) */
  sessionHistory: string;
}

function countCodePoints(text: string): number {
  let count = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
      const next = text.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) {
        i++;
      }
    }
    count++;
  }
  return count;
}

function computeMinimalDiff(
  prev: string,
  next: string
): { diffStart: number; oldLen: number; diffReplacement: string } {
  let prefix = 0;
  const minLen = Math.min(prev.length, next.length);
  while (prefix < minLen && prev[prefix] === next[prefix]) {
    prefix++;
  }
  // Never split a UTF-16 surrogate pair across the prefix boundary
  if (prefix > 0 && prefix < prev.length && prefix < next.length) {
    const prevLead = prev.charCodeAt(prefix - 1);
    if (prevLead >= 0xd800 && prevLead <= 0xdbff) {
      prefix--;
    }
  }
  let suffix = 0;
  while (
    suffix < prev.length - prefix &&
    suffix < next.length - prefix &&
    prev[prev.length - 1 - suffix] === next[next.length - 1 - suffix]
  ) {
    suffix++;
  }
  // Never split a UTF-16 surrogate pair across the suffix boundary
  if (suffix > 0) {
    const prevTrail = prev.charCodeAt(prev.length - suffix);
    if (prevTrail >= 0xdc00 && prevTrail <= 0xdfff) {
      suffix--;
    }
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
 * Virtual Shadow-Buffer + Keypress/Keydown adapter for Google Docs Canvas (`docs-texteventtarget-iframe`).
 *
 * Bridges VoidInput's exact `(text, caretOffset)` + `replaceRange(start, end, replacement, targetCaret)`
 * contract onto Google Docs' hidden `contenteditable` event target:
 * - Real Google Docs Kix ignores untrusted synthetic `composition*` events and returns `false` from
 *   `iframeDoc.execCommand('insertText')`, whereas it accepts `keypress` (`charCode` / `keyCode` / `which`)
 *   and `keydown` (`Backspace` / `ArrowLeft` / `ArrowRight` / `Shift+ArrowLeft`) directly from Chrome MV3's
 *   isolated world without stripping spaces or touching the user's clipboard.
 * - Non-BMP characters (e.g. emoji, `cp > 0xFFFF`) fall back to `ClipboardEvent('paste')` with `DataTransfer`.
 * - Out-of-band Layer 2 OpenJev patches and Slot-Machine edits translate minimal diffs into atomic
 *   `ArrowLeft`/`ArrowRight` + `Shift+ArrowLeft` + `keypress` mutations while accurately restoring the caret.
 */
export class GoogleDocsShadowAdapter {
  private readonly states = new WeakMap<HTMLElement, GoogleDocsShadowState>();

  private getOrCreateState(el: HTMLElement): GoogleDocsShadowState {
    let state = this.states.get(el);
    if (!state) {
      state = {
        text: '',
        caretOffset: 0,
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

  /** No-op: every edit is committed directly to Google Docs Canvas via keypress/keydown. */
  commitComposition(_el: HTMLElement): void {
    // Intentionally empty: Kix ignores synthetic composition* events, so edits are already committed.
  }

  /**
   * Reset the virtual paragraph shadow buffer (e.g. when the user clicks elsewhere on Canvas,
   * navigates vertically with ArrowUp/ArrowDown, or runs Ctrl+Z/Ctrl+V) while archiving
   * previously typed text into `sessionHistory` for OpenJev context.
   */
  resetShadowState(el: HTMLElement, _commitActiveComp = true): void {
    const state = this.states.get(el);
    if (!state) return;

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
      if (shiftKey) {
        this.resetShadowState(el, false);
        return false;
      }
      if (state.caretOffset > 0) {
        let step = 1;
        if (state.caretOffset >= 2) {
          const prevTrail = state.text.charCodeAt(state.caretOffset - 1);
          const prevLead = state.text.charCodeAt(state.caretOffset - 2);
          if (prevTrail >= 0xdc00 && prevTrail <= 0xdfff && prevLead >= 0xd800 && prevLead <= 0xdbff) {
            step = 2;
          }
        }
        state.caretOffset -= step;
        return true;
      }
      this.resetShadowState(el, false);
      return false;
    }

    if (key === 'ArrowRight') {
      if (shiftKey) {
        this.resetShadowState(el, false);
        return false;
      }
      if (state.caretOffset < state.text.length) {
        let step = 1;
        if (state.caretOffset + 1 < state.text.length) {
          const lead = state.text.charCodeAt(state.caretOffset);
          const trail = state.text.charCodeAt(state.caretOffset + 1);
          if (lead >= 0xd800 && lead <= 0xdbff && trail >= 0xdc00 && trail <= 0xdfff) {
            step = 2;
          }
        }
        state.caretOffset += step;
        return true;
      }
      this.resetShadowState(el, false);
      return false;
    }

    if (key === 'Backspace') {
      if (state.caretOffset > 0) {
        let step = 1;
        if (state.caretOffset >= 2) {
          const prevTrail = state.text.charCodeAt(state.caretOffset - 1);
          const prevLead = state.text.charCodeAt(state.caretOffset - 2);
          if (prevTrail >= 0xdc00 && prevTrail <= 0xdfff && prevLead >= 0xd800 && prevLead <= 0xdbff) {
            step = 2;
          }
        }
        state.text =
          state.text.slice(0, state.caretOffset - step) + state.text.slice(state.caretOffset);
        state.caretOffset -= step;
        return true;
      }
      this.resetShadowState(el, false);
      return false;
    }

    if (key === 'Delete') {
      if (state.caretOffset < state.text.length) {
        let step = 1;
        if (state.caretOffset + 1 < state.text.length) {
          const lead = state.text.charCodeAt(state.caretOffset);
          const trail = state.text.charCodeAt(state.caretOffset + 1);
          if (lead >= 0xd800 && lead <= 0xdbff && trail >= 0xdc00 && trail <= 0xdfff) {
            step = 2;
          }
        }
        state.text =
          state.text.slice(0, state.caretOffset) + state.text.slice(state.caretOffset + step);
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
        this.moveCanvasCaretByOffsets(el, state.text, state.caretOffset, targetCaret);
        state.caretOffset = targetCaret;
      }
      return true;
    }

    const committedDiff = computeMinimalDiff(state.text, expectedText);
    const editEnd = committedDiff.diffStart + committedDiff.oldLen;

    // 1. Move Canvas caret to end of the span being replaced/deleted
    if (state.caretOffset !== editEnd) {
      this.moveCanvasCaretByOffsets(el, state.text, state.caretOffset, editEnd);
      state.caretOffset = editEnd;
    }

    // 2. Replace or delete the minimal diff span directly on Google Docs Canvas
    if (committedDiff.oldLen > 0) {
      const oldSpan = state.text.slice(committedDiff.diffStart, editEnd);
      const oldSteps = countCodePoints(oldSpan);
      if (committedDiff.diffReplacement.length > 0) {
        // Select `oldSteps` characters leftward with Shift+ArrowLeft, then overwrite via keypress
        for (let i = 0; i < oldSteps; i++) {
          this.dispatchSyntheticKey(el, 'ArrowLeft', true);
        }
        this.insertCommittedText(el, committedDiff.diffReplacement);
      } else {
        for (let i = 0; i < oldSteps; i++) {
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
      this.moveCanvasCaretByOffsets(el, expectedText, caretAfterInsert, targetCaret);
      state.caretOffset = targetCaret;
    }

    return true;
  }

  private moveCanvasCaretByOffsets(
    el: HTMLElement,
    text: string,
    fromOffset: number,
    toOffset: number
  ): void {
    if (fromOffset === toOffset) return;
    const movingLeft = toOffset < fromOffset;
    const slice = movingLeft ? text.slice(toOffset, fromOffset) : text.slice(fromOffset, toOffset);
    const steps = countCodePoints(slice);
    const key = movingLeft ? 'ArrowLeft' : 'ArrowRight';
    for (let i = 0; i < steps; i++) {
      this.dispatchSyntheticKey(el, key, false);
    }
  }

  /**
   * Insert text directly into Google Docs Canvas via `keypress` (`charCode`/`keyCode`/`which`).
   * - Preserves leading/trailing/multiple spaces (unlike `ClipboardEvent('paste')`, which Google Docs trims).
   * - Works directly from Chrome MV3's isolated world without touching the user's clipboard.
   * - Falls back to `ClipboardEvent('paste')` only for non-BMP characters (e.g. emoji, `cp > 0xFFFF`).
   */
  private insertCommittedText(el: HTMLElement, text: string): void {
    if (!text) return;
    for (const ch of text) {
      const cp = ch.codePointAt(0);
      if (cp === undefined) continue;
      if (cp > 0xffff) {
        this.dispatchSyntheticPaste(el, ch);
      } else {
        this.dispatchSyntheticKeyPress(el, ch, cp);
      }
    }
  }

  private dispatchSyntheticKeyPress(el: HTMLElement, ch: string, codePoint: number): void {
    const win = el.ownerDocument?.defaultView;
    const KeyEventCtor = win?.KeyboardEvent ?? KeyboardEvent;
    const ev = new KeyEventCtor('keypress', {
      key: ch,
      charCode: codePoint,
      keyCode: codePoint,
      which: codePoint,
      bubbles: true,
      cancelable: true,
      composed: true,
    });
    syntheticGoogleDocsEvents.add(ev);
    el.dispatchEvent(ev);
  }

  private dispatchSyntheticPaste(el: HTMLElement, text: string): void {
    const win = el.ownerDocument?.defaultView;
    const DataTransferCtor = win?.DataTransfer ?? (typeof DataTransfer !== 'undefined' ? DataTransfer : null);
    const ClipboardEventCtor =
      win?.ClipboardEvent ?? (typeof ClipboardEvent !== 'undefined' ? ClipboardEvent : null);
    if (!DataTransferCtor || !ClipboardEventCtor) return;
    try {
      const dt = new DataTransferCtor();
      dt.setData('text/plain', text);
      const ev = new ClipboardEventCtor('paste', {
        clipboardData: dt,
        bubbles: true,
        cancelable: true,
        composed: true,
      });
      syntheticGoogleDocsEvents.add(ev);
      el.dispatchEvent(ev);
    } catch {
      // Ignore environments without synthetic ClipboardEvent support
    }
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
}

export const googleDocsAdapter = new GoogleDocsShadowAdapter();

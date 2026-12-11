// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { VoidInputController } from '../src/content/controller';
import { getCaretClientRect, getRangeClientRect } from '../src/content/caret-indicator';
import {
  collectGoogleDocsAccessibilityText,
  extractGoogleDocId,
  fetchGoogleDocPlainText,
  findGoogleDocsInputTarget,
  getGoogleDocsCaretRect,
  googleDocsAdapter,
  isGoogleDocsInputElement,
  isGoogleDocsUrl,
  isInsideGoogleDocsEventIframe,
} from '../src/content/google-docs-adapter';
import {
  DEFAULT_SETTINGS,
  STORAGE_KEY_SETTINGS,
  STORAGE_KEY_SITE_STATES,
  STORAGE_KEY_USER_LEXICON,
} from '../src/shared/constants';
import { loadSettings, saveSettings } from '../src/shared/storage';
import type { LexiconData, RescoreRequest, RescoreResponse } from '../src/shared/types';

function loadTestLexicon(): LexiconData {
  return lexiconJson as unknown as LexiconData;
}

interface SimulatedKixEngine {
  text: string;
  caret: number;
  selectionStart: number | null;
  compActive: boolean;
  compStart: number;
  compText: string;
  compositionStartCount: number;
  compositionUpdateCount: number;
  compositionEndCount: number;
  syntheticBackspaces: number;
}

interface GoogleDocsHarness {
  iframe: HTMLIFrameElement;
  iframeDoc: Document;
  target: HTMLElement;
  caretEl: HTMLElement;
  canvasPage: HTMLElement;
  kix: SimulatedKixEngine;
  fireUserKey: (key: string, opts?: Partial<KeyboardEventInit>) => KeyboardEvent;
  typeUserString: (keys: string) => void;
}

function createGoogleDocsHarness(opts?: {
  docUrl?: string;
  title?: string;
  caretRect?: { left: number; top: number; width: number; height: number };
  lazyIframe?: boolean;
}): GoogleDocsHarness {
  const docUrl =
    opts?.docUrl ?? 'https://docs.google.com/document/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit';
  window.history.replaceState({}, '', '/document/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit');
  Object.defineProperty(document, 'URL', {
    configurable: true,
    value: docUrl,
  });
  document.title = opts?.title ?? 'QuantumKernel Architecture RFC - Google Docs';

  document.body.innerHTML = `
    <div class="kix-appview-editor">
      <div class="kix-page" id="kix-page-1">
        <canvas class="kix-canvas-tile-content" width="816" height="1056"></canvas>
      </div>
      <div class="kix-cursor kix-cursor-other">
        <div class="kix-cursor-caret" style="border-color: rgb(234, 67, 53);"></div>
      </div>
      <div class="kix-cursor" id="my-kix-cursor">
        <div class="kix-cursor-caret" id="my-kix-caret" style="border-color: rgb(0, 0, 0);"></div>
      </div>
    </div>
  `;

  const caretEl = document.getElementById('my-kix-caret') as HTMLElement;
  const otherCaret = document.querySelector('.kix-cursor-other .kix-cursor-caret') as HTMLElement;
  const rect = opts?.caretRect ?? { left: 320, top: 180, width: 2, height: 20 };

  caretEl.getBoundingClientRect = () =>
    ({
      x: rect.left,
      y: rect.top,
      left: rect.left,
      top: rect.top,
      width: rect.width,
      height: rect.height,
      right: rect.left + rect.width,
      bottom: rect.top + rect.height,
      toJSON: () => ({}),
    }) as DOMRect;

  otherCaret.getBoundingClientRect = () =>
    ({
      x: 50,
      y: 50,
      left: 50,
      top: 50,
      width: 2,
      height: 20,
      right: 52,
      bottom: 70,
      toJSON: () => ({}),
    }) as DOMRect;

  const iframe = document.createElement('iframe');
  iframe.className = 'docs-texteventtarget-iframe';
  iframe.setAttribute('title', 'Document content');
  iframe.style.width = '1px';
  iframe.style.height = '1px';
  if (!opts?.lazyIframe) {
    document.body.appendChild(iframe);
  }

  // Create a real child Document inside iframe if jsdom didn't populate one
  const iframeDoc =
    iframe.contentDocument ?? document.implementation.createHTMLDocument('gdocs-iframe');
  if (!iframe.contentDocument) {
    Object.defineProperty(iframe, 'contentDocument', {
      configurable: true,
      value: iframeDoc,
    });
  }
  iframeDoc.body.innerHTML =
    '<div id="gdocs-target" contenteditable="true" role="textbox" aria-label="Document content"></div>';
  const target = iframeDoc.getElementById('gdocs-target') as HTMLElement;

  const kix: SimulatedKixEngine = {
    text: '',
    caret: 0,
    selectionStart: null,
    compActive: false,
    compStart: 0,
    compText: '',
    compositionStartCount: 0,
    compositionUpdateCount: 0,
    compositionEndCount: 0,
    syntheticBackspaces: 0,
  };

  const insertAtKixSelection = (str: string) => {
    const start = kix.selectionStart !== null ? Math.min(kix.selectionStart, kix.caret) : kix.caret;
    const end = kix.selectionStart !== null ? Math.max(kix.selectionStart, kix.caret) : kix.caret;
    kix.text = kix.text.slice(0, start) + str + kix.text.slice(end);
    kix.caret = start + str.length;
    kix.selectionStart = null;
  };

  // Simulate Kix's execCommand('insertText') hook inside the hidden iframe
  (iframeDoc as Document & { execCommand?: (cmd: string, ui?: boolean, val?: string) => boolean }).execCommand =
    (cmd: string, _ui?: boolean, val?: string): boolean => {
      if (cmd === 'insertText' && typeof val === 'string') {
        insertAtKixSelection(val);
        return true;
      }
      return false;
    };

  // Bubble-phase Kix listeners (exactly how Google Docs consumes events that VoidInput lets through or synthesizes)
  target.addEventListener('compositionstart', () => {
    kix.compositionStartCount += 1;
    kix.compActive = true;
    kix.compStart = kix.caret;
    kix.compText = '';
  });

  target.addEventListener('compositionupdate', (ev) => {
    kix.compositionUpdateCount += 1;
    const data = (ev as CompositionEvent).data ?? '';
    if (!kix.compActive) {
      kix.compActive = true;
      kix.compStart = kix.caret;
      kix.compText = '';
    }
    kix.text =
      kix.text.slice(0, kix.compStart) +
      data +
      kix.text.slice(kix.compStart + kix.compText.length);
    kix.compText = data;
    kix.caret = kix.compStart + data.length;
  });

  target.addEventListener('compositionend', (ev) => {
    kix.compositionEndCount += 1;
    const data = (ev as CompositionEvent).data ?? kix.compText;
    if (kix.compActive) {
      kix.text =
        kix.text.slice(0, kix.compStart) +
        data +
        kix.text.slice(kix.compStart + kix.compText.length);
      kix.caret = kix.compStart + data.length;
    }
    kix.compActive = false;
    kix.compStart = 0;
    kix.compText = '';
  });

  target.addEventListener('keydown', (ev) => {
    if (ev.defaultPrevented) return;
    if (ev.key === 'ArrowLeft') {
      if (ev.shiftKey) {
        if (kix.selectionStart === null) kix.selectionStart = kix.caret;
        kix.caret = Math.max(0, kix.caret - 1);
      } else {
        kix.selectionStart = null;
        kix.caret = Math.max(0, kix.caret - 1);
      }
      return;
    }
    if (ev.key === 'ArrowRight') {
      if (ev.shiftKey) {
        if (kix.selectionStart === null) kix.selectionStart = kix.caret;
        kix.caret = Math.min(kix.text.length, kix.caret + 1);
      } else {
        kix.selectionStart = null;
        kix.caret = Math.min(kix.text.length, kix.caret + 1);
      }
      return;
    }
    if (ev.key === 'Backspace') {
      kix.syntheticBackspaces += 1;
      if (kix.selectionStart !== null) {
        insertAtKixSelection('');
      } else if (kix.caret > 0) {
        kix.text = kix.text.slice(0, kix.caret - 1) + kix.text.slice(kix.caret);
        kix.caret -= 1;
      }
      return;
    }
    if (ev.key === 'Enter') {
      insertAtKixSelection('\n');
      return;
    }
    if (!ev.ctrlKey && !ev.metaKey && !ev.altKey && ev.key.length === 1) {
      insertAtKixSelection(ev.key);
    }
  });

  const fireUserKey = (key: string, keyOpts: Partial<KeyboardEventInit> = {}): KeyboardEvent => {
    const win = iframeDoc.defaultView ?? window;
    const KeyCtor = win.KeyboardEvent ?? KeyboardEvent;
    const down = new KeyCtor('keydown', {
      key,
      bubbles: true,
      cancelable: true,
      ...keyOpts,
    });
    target.dispatchEvent(down);
    const up = new KeyCtor('keyup', {
      key,
      bubbles: true,
      cancelable: true,
      ...keyOpts,
    });
    target.dispatchEvent(up);
    return down;
  };

  const typeUserString = (keys: string): void => {
    for (const ch of keys) {
      fireUserKey(ch);
    }
  };

  return {
    iframe,
    iframeDoc,
    target,
    caretEl,
    canvasPage: document.getElementById('kix-page-1') as HTMLElement,
    kix,
    fireUserKey,
    typeUserString,
  };
}

describe('Google Docs Canvas Native Support (v0.3.7)', () => {
  const lexicon = loadTestLexicon();
  let controller: VoidInputController | null = null;

  beforeEach(() => {
    document.body.innerHTML = '';
  });

  afterEach(() => {
    controller?.destroy();
    controller = null;
    document.body.innerHTML = '';
    vi.restoreAllMocks();
  });

  it('detects Google Docs URLs, extracts Doc IDs across multi-account paths, and guards hidden iframe bootstrap', () => {
    expect(isGoogleDocsUrl('https://docs.google.com/document/d/abc123_XYZ-9/edit')).toBe(true);
    expect(isGoogleDocsUrl('https://docs.google.com/document/u/2/d/doc_999/edit#heading=h.1')).toBe(
      true
    );
    expect(isGoogleDocsUrl('https://docs.google.com/spreadsheets/d/abc123/edit')).toBe(false);
    expect(isGoogleDocsUrl('https://github.com/tgeng/VoidInput')).toBe(false);

    expect(extractGoogleDocId('https://docs.google.com/document/d/abc123_XYZ-9/edit')).toBe(
      'abc123_XYZ-9'
    );
    expect(extractGoogleDocId('https://docs.google.com/document/u/1/d/multiAcctDoc42/edit')).toBe(
      'multiAcctDoc42'
    );
    expect(extractGoogleDocId('https://example.com/')).toBeNull();

    const fakeFrame = document.createElement('iframe');
    fakeFrame.className = 'docs-texteventtarget-iframe';
    const fakeIframeWin = { frameElement: fakeFrame } as unknown as Window;
    expect(isInsideGoogleDocsEventIframe(fakeIframeWin)).toBe(true);
    expect(isInsideGoogleDocsEventIframe(window)).toBe(false);
  });

  it('locates visible own .kix-cursor-caret (ignoring collaborator cursors) and mounts #top-layer overlays in top document', async () => {
    const harness = createGoogleDocsHarness({
      caretRect: { left: 412, top: 224, width: 2, height: 22 },
    });

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, enableGoogleDocs: true, rescoreDelayMs: 30 },
      idlePatchWindowMs: 10,
      gdocsFetch: async () => new Response('', { status: 403 }),
    });
    await controller.init();

    const discovered = findGoogleDocsInputTarget(document);
    expect(discovered).toBe(harness.target);
    expect(isGoogleDocsInputElement(harness.target)).toBe(true);

    // Focus hidden iframe target
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Caret rect resolves to own .kix-cursor-caret (412, 224), NOT collaborator cursor (50, 50)
    const caretRect = getGoogleDocsCaretRect(harness.target);
    expect(caretRect).not.toBeNull();
    expect(caretRect!.left).toBe(412);
    expect(caretRect!.top).toBe(224);
    expect(getCaretClientRect(harness.target)?.left).toBe(412);

    // CaretIndicator #top-layer popover MUST live in top-level document, NOT hidden 1px iframe!
    const topPopovers = document.querySelectorAll('[data-voidinput-ui="caret-indicator"]');
    const iframePopovers = harness.iframeDoc.querySelectorAll(
      '[data-voidinput-ui="caret-indicator"]'
    );
    expect(topPopovers.length).toBeGreaterThan(0);
    expect(iframePopovers.length).toBe(0);

    // Odd Xiaohe key renders ghost key in top-level document without mutating Kix Canvas
    harness.fireUserKey('w');
    expect(harness.kix.text).toBe('');
    expect(controller.getCaretIndicator().getState().ghostText).toBe('w');
  });

  it('streams Xiaohe + English mixed input cleanly via synthetic CompositionEvents with zero Backspace churn', async () => {
    const harness = createGoogleDocsHarness();

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, enableGoogleDocs: true, rescoreDelayMs: 60 },
      idlePatchWindowMs: 10,
      gdocsFetch: async () => new Response('', { status: 403 }),
    });
    await controller.init();
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type "womfysreact" -> "我们用 React"
    harness.typeUserString('womfysreact');

    expect(harness.kix.text).toBe('我们用 React');
    expect(harness.kix.caret).toBe(harness.kix.text.length);
    expect(googleDocsAdapter.getTextAndCaret(harness.target)).toEqual({
      text: '我们用 React',
      caretOffset: '我们用 React'.length,
    });
    // Composition fast path should be used with zero synthetic Backspaces during normal forward typing!
    expect(harness.kix.compositionStartCount).toBeGreaterThanOrEqual(1);
    expect(harness.kix.compositionUpdateCount).toBeGreaterThanOrEqual(3);
    expect(harness.kix.syntheticBackspaces).toBe(0);
  });

  it('supports native ArrowLeft (never preventDefault), Slot-Machine ReselectBar in top doc, live preview, Esc cancel, and confirm', async () => {
    const harness = createGoogleDocsHarness();

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, enableGoogleDocs: true, rescoreDelayMs: 200 },
      idlePatchWindowMs: 10,
      gdocsFetch: async () => new Response('', { status: 403 }),
    });
    await controller.init();
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type "nihc" -> "你好"
    harness.typeUserString('nihc');
    expect(harness.kix.text).toBe('你好');
    expect(harness.kix.caret).toBe(2);

    // Press native ArrowLeft -> NEVER call preventDefault()!
    const leftEv = harness.fireUserKey('ArrowLeft');
    expect(leftEv.defaultPrevented).toBe(false);
    expect(harness.kix.caret).toBe(1);
    expect(googleDocsAdapter.getTextAndCaret(harness.target)?.caretOffset).toBe(1);

    // Range rect for single char at [0, 1) sits just left of .kix-cursor-caret
    const rangeRect = getRangeClientRect(harness.target, 0, 1);
    expect(rangeRect).not.toBeNull();
    expect(rangeRect!.width).toBeGreaterThan(0);

    // Force-open Slot-Machine drum with Alt+Space
    const openEv = harness.fireUserKey(' ', { altKey: true });
    expect(openEv.defaultPrevented).toBe(true);
    expect(controller.getReselectBar().isVisible()).toBe(true);

    // ReselectBar host MUST be mounted in top-level document, NOT inside hidden 1px iframe!
    const barHost = controller.getReselectBar().getHostElement();
    expect(barHost?.ownerDocument).toBe(document);
    expect(harness.iframeDoc.body.contains(barHost)).toBe(false);

    // ArrowDown previews next Chinese homophone live on Kix Canvas (may dynamically re-link context)
    // and keeps Kix caret on the LEFT of the targeted char (offset 1, NOT jumping right to 2)!
    const downEv = harness.fireUserKey('ArrowDown');
    expect(downEv.defaultPrevented).toBe(true);
    const previewedText = harness.kix.text;
    expect(previewedText).not.toBe('你好');
    expect(previewedText.length).toBe(2);
    expect(previewedText).toBe(googleDocsAdapter.getTextAndCaret(harness.target)?.text);
    expect(harness.kix.caret).toBe(1);
    expect(googleDocsAdapter.getTextAndCaret(harness.target)?.caretOffset).toBe(1);

    // Escape cancels preview and restores original "你好" with caret still at offset 1
    const escEv = harness.fireUserKey('Escape');
    expect(escEv.defaultPrevented).toBe(true);
    expect(harness.kix.text).toBe('你好');
    expect(harness.kix.caret).toBe(1);
    expect(googleDocsAdapter.getTextAndCaret(harness.target)?.caretOffset).toBe(1);
    expect(controller.getReselectBar().isVisible()).toBe(false);

    // Re-open from LEFT, step down once, confirm with Enter -> caret stays at 1 so re-pressing Alt+Space edits same char!
    harness.fireUserKey(' ', { altKey: true });
    harness.fireUserKey('ArrowDown');
    const chosenText = harness.kix.text;
    expect(harness.kix.caret).toBe(1);
    harness.fireUserKey('Enter');
    expect(controller.getReselectBar().isVisible()).toBe(false);
    expect(harness.kix.text).toBe(chosenText);
    expect(harness.kix.caret).toBe(1);

    harness.fireUserKey(' ', { altKey: true });
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().candidates[controller.getReselectBar().getState().selectedIndex]).toBe(
      chosenText[1]
    );
    harness.fireUserKey('Escape');

    // Move to end of clause (你好| -> offset 2), step down (caret stays at 2), and confirm with native ArrowRight (never preventDefault)
    const rightMoveEv = harness.fireUserKey('ArrowRight');
    expect(rightMoveEv.defaultPrevented).toBe(false);
    expect(harness.kix.caret).toBe(2);
    harness.fireUserKey(' ', { altKey: true });
    harness.fireUserKey('ArrowDown');
    expect(harness.kix.caret).toBe(2);
    const endChosen = harness.kix.text;
    const rightConfirmEv = harness.fireUserKey('ArrowRight');
    expect(rightConfirmEv.defaultPrevented).toBe(false);
    expect(controller.getReselectBar().isVisible()).toBe(false);
    expect(harness.kix.text).toBe(endChosen);
  });

  it('applies Out-of-Band Layer 2 silent patch on an earlier segment and restores Kix Canvas caret accurately', async () => {
    const harness = createGoogleDocsHarness();

    let capturedReq: RescoreRequest | null = null;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, enableGoogleDocs: true, rescoreDelayMs: 20, aiBackend: 'auto' },
      idlePatchWindowMs: 10,
      gdocsFetch: async () => new Response('', { status: 403 }),
      rescoreTransport: async (req): Promise<RescoreResponse> => {
        capturedReq = req;
        // Find an uncertain segment with an alternate candidate and silently patch to it
        const targetSeg = req.segments.find(
          (s) => s.alternatives.length > 1 && s.alternatives.some((a) => a !== s.text)
        );
        if (!targetSeg) {
          return { requestId: req.requestId, patches: [], backendUsed: 'openjev', latencyMs: 12 };
        }
        const alt = targetSeg.alternatives.find((a) => a !== targetSeg.text)!;
        return {
          requestId: req.requestId,
          patches: [
            {
              segmentId: targetSeg.id,
              newText: alt,
              confidence: 0.96,
            },
          ],
          backendUsed: 'openjev',
          latencyMs: 12,
        };
      },
    });
    await controller.init();
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type "vrysuh" (这是一个多音/歧义句子，如 "真是..." 或 "测试...") -> use "womfqlliwf" or "nihcqlliwf"
    harness.typeUserString('qrlide');
    const beforePatch = harness.kix.text;
    const beforeCaret = harness.kix.caret;
    expect(beforePatch.length).toBeGreaterThan(0);

    // Wait for async Layer 2 rescore + idle patch flush
    await new Promise((r) => setTimeout(r, 80));

    expect(capturedReq).not.toBeNull();
    // Both Kix Canvas text and shadow buffer must stay 100% identical and caret preserved at end!
    const shadowAfter = googleDocsAdapter.getTextAndCaret(harness.target);
    expect(harness.kix.text).toBe(shadowAfter?.text);
    expect(harness.kix.caret).toBe(shadowAfter?.caretOffset);
    expect(harness.kix.caret).toBe(harness.kix.text.length);
    if (beforePatch !== harness.kix.text) {
      expect(harness.kix.caret).toBe(beforeCaret);
    }
  });

  it('tracks pass-through digits/punctuation and safely resets shadow state on Canvas click, Enter, and Ctrl+Z while keeping sessionHistory', async () => {
    const harness = createGoogleDocsHarness();

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, enableGoogleDocs: true, rescoreDelayMs: 100 },
      idlePatchWindowMs: 10,
      gdocsFetch: async () => new Response('', { status: 403 }),
    });
    await controller.init();
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type Chinese + space + digits: "womf 3.14"
    harness.typeUserString('womf 3.14');
    expect(harness.kix.text).toBe('我们 3.14');
    expect(googleDocsAdapter.getTextAndCaret(harness.target)).toEqual({
      text: '我们 3.14',
      caretOffset: '我们 3.14'.length,
    });

    // Click elsewhere on Google Docs Canvas -> shadow resets, sessionHistory retains "我们 3.14"
    harness.canvasPage.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
    expect(googleDocsAdapter.getTextAndCaret(harness.target)).toEqual({
      text: '',
      caretOffset: 0,
    });
    expect(googleDocsAdapter.getSessionHistory(harness.target)).toContain('我们 3.14');

    // Type again, then press Enter -> shadow resets cleanly
    harness.typeUserString('nihc');
    expect(googleDocsAdapter.getTextAndCaret(harness.target).text).toBe('你好');
    harness.fireUserKey('Enter');
    expect(googleDocsAdapter.getTextAndCaret(harness.target)).toEqual({
      text: '',
      caretOffset: 0,
    });
    expect(googleDocsAdapter.getSessionHistory(harness.target)).toContain('你好');

    // Type again, then press Ctrl+Z -> shadow resets cleanly
    harness.typeUserString('womf');
    expect(googleDocsAdapter.getTextAndCaret(harness.target).text).toBe('我们');
    harness.fireUserKey('z', { ctrlKey: true });
    expect(googleDocsAdapter.getTextAndCaret(harness.target)).toEqual({
      text: '',
      caretOffset: 0,
    });
  });

  it('fetches same-origin /export?format=txt into Layer 1 HotwordBundle and OpenJev context, and falls back gracefully when blocked', async () => {
    const exportedDoc = [
      'SuperTransformer 架构设计文档',
      '负责人：张伟明（SuperTransformer 与 QuantumKernel 集成）',
      '张伟明：QuantumKernel 的延迟需要进一步优化。',
    ].join('\n');

    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      expect(url).toContain('/document/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/export?format=txt');
      return new Response(`\uFEFF${exportedDoc}`, {
        status: 200,
        headers: { 'content-type': 'text/plain; charset=utf-8' },
      });
    }) as unknown as typeof fetch;

    // Direct unit check on fetchGoogleDocPlainText
    const fetched = await fetchGoogleDocPlainText(
      'https://docs.google.com/document/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit',
      mockFetch
    );
    expect(fetched).not.toBeNull();
    expect(fetched!).toContain('张伟明');
    expect(fetched!).toContain('SuperTransformer');
    expect(fetched!.startsWith('\uFEFF')).toBe(false);

    // Reject HTML login redirect gracefully
    const htmlRedirectFetch = vi.fn(async () => {
      return new Response('<!DOCTYPE html><html>Sign in</html>', {
        status: 200,
        headers: { 'content-type': 'text/html' },
      });
    }) as unknown as typeof fetch;
    expect(
      await fetchGoogleDocPlainText(
        'https://docs.google.com/document/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit',
        htmlRedirectFetch
      )
    ).toBeNull();

    // End-to-end controller test with export fetch populating HotwordBundle + OpenJev request
    const harness = createGoogleDocsHarness();
    let capturedReq: RescoreRequest | null = null;

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, enableGoogleDocs: true, rescoreDelayMs: 20 },
      idlePatchWindowMs: 10,
      gdocsFetch: mockFetch,
      rescoreTransport: async (req) => {
        capturedReq = req;
        return { requestId: req.requestId, patches: [], backendUsed: 'openjev', latencyMs: 5 };
      },
    });
    await controller.init();
    // Allow async same-origin export promise to resolve
    await new Promise((r) => setTimeout(r, 20));

    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    // Type "vhwwmk" (zh+ang, w+ei, m+ing) -> "张伟明" boosted straight from Google Doc plain-text export!
    harness.typeUserString('vhwwmk');
    expect(harness.kix.text).toBe('张伟明');

    // Type an ambiguous word so Layer 2 fires and verify doc hotwords + recentContext arrive in RescoreRequest
    harness.typeUserString('qrlide');
    await new Promise((r) => setTimeout(r, 60));
    expect(capturedReq).not.toBeNull();
    expect(capturedReq!.recentContext).toContain('QuantumKernel');
    expect(
      capturedReq!.hotwords?.some(
        (w) => w === '张伟明' || w === 'QuantumKernel' || w === 'SuperTransformer'
      )
    ).toBe(true);
  });

  it('binds lazily when Google Docs injects docs-texteventtarget-iframe after init and reads accessibility DOM fallback', async () => {
    const harness = createGoogleDocsHarness({ lazyIframe: true });

    // Add simulated Google Docs accessibility DOM text (screen-reader fallback)
    const a11yLine = document.createElement('div');
    a11yLine.className = 'kix-lineview-text-block';
    a11yLine.textContent = '林思远正在审阅 VoidInput 设计草案';
    document.body.appendChild(a11yLine);

    expect(collectGoogleDocsAccessibilityText(document)).toContain('林思远正在审阅 VoidInput 设计草案');

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, enableGoogleDocs: true, rescoreDelayMs: 50 },
      idlePatchWindowMs: 10,
      gdocsFetch: async () => new Response('', { status: 403 }),
    });
    await controller.init();

    // Inject hidden iframe AFTER init -> MutationObserver attaches bridge automatically!
    document.body.appendChild(harness.iframe);
    await new Promise((r) => setTimeout(r, 15));

    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    harness.typeUserString('nihc');
    expect(harness.kix.text).toBe('你好');
  });

  it('defaults enableGoogleDocs to false across DEFAULT_SETTINGS and storage helpers', async () => {
    expect(DEFAULT_SETTINGS.enableGoogleDocs).toBe(false);
    expect((await loadSettings()).enableGoogleDocs).toBe(false);

    const store: Record<string, unknown> = {};
    const prevChrome = (globalThis as { chrome?: unknown }).chrome;
    (globalThis as { chrome?: unknown }).chrome = {
      storage: {
        local: {
          get: async (key: string) => ({ [key]: store[key] }),
          set: async (items: Record<string, unknown>) => {
            Object.assign(store, items);
          },
        },
      },
    };
    try {
      const initial = await loadSettings();
      expect(initial.enableGoogleDocs).toBe(false);

      const enabled = await saveSettings({ enableGoogleDocs: true });
      expect(enabled.enableGoogleDocs).toBe(true);
      expect((await loadSettings()).enableGoogleDocs).toBe(true);

      const disabled = await saveSettings({ enableGoogleDocs: false });
      expect(disabled.enableGoogleDocs).toBe(false);
      expect((await loadSettings()).enableGoogleDocs).toBe(false);
    } finally {
      (globalThis as { chrome?: unknown }).chrome = prevChrome;
    }
  });

  it('does not attach iframe bridge, fetch export, or intercept typing/shortcuts when enableGoogleDocs is false', async () => {
    const harness = createGoogleDocsHarness();
    const gdocsFetch = vi.fn(async () => new Response('RemoteDocTitle', { status: 200 }));

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, rescoreDelayMs: 30 },
      idlePatchWindowMs: 10,
      gdocsFetch: gdocsFetch as unknown as typeof fetch,
    });
    await controller.init();
    await new Promise((r) => setTimeout(r, 20));

    expect(gdocsFetch).not.toHaveBeenCalled();
    expect(harness.target.hasAttribute('data-voidinput-gdocs-target')).toBe(false);

    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    expect(document.querySelectorAll('[data-voidinput-ui="caret-indicator"]').length).toBe(0);

    const nEv = harness.fireUserKey('n');
    const iEv = harness.fireUserKey('i');
    const spaceEv = harness.fireUserKey(' ', { code: 'Space' });
    const toggleEv = harness.fireUserKey(' ', { ctrlKey: true, code: 'Space' });

    expect(nEv.defaultPrevented).toBe(false);
    expect(iEv.defaultPrevented).toBe(false);
    expect(spaceEv.defaultPrevented).toBe(false);
    expect(toggleEv.defaultPrevented).toBe(false);
    expect(harness.kix.text).toBe('ni ');
    expect(controller.getActiveClause()).toBeNull();
    expect(controller.getReselectBar().isVisible()).toBe(false);
    expect(document.querySelectorAll('[data-voidinput-ui="caret-indicator"]').length).toBe(0);
  });

  it('dynamically attaches and detaches the Google Docs bridge when toggling enableGoogleDocs false -> true -> false', async () => {
    const harness = createGoogleDocsHarness();
    const gdocsFetch = vi.fn(async () => new Response('QuantumKernel\nQuantumKernel', { status: 200 }));

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, rescoreDelayMs: 50 },
      idlePatchWindowMs: 10,
      gdocsFetch: gdocsFetch as unknown as typeof fetch,
    });
    await controller.init();

    // 1. Disabled initially -> passes natively without bridge attachment
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    expect(harness.fireUserKey('a').defaultPrevented).toBe(false);
    expect(harness.kix.text).toBe('a');
    expect(gdocsFetch).not.toHaveBeenCalled();

    // 2. Toggle enableGoogleDocs: false -> true live
    controller.applySettings({
      ...DEFAULT_SETTINGS,
      defaultActive: true,
      enableGoogleDocs: true,
    });
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    expect(isGoogleDocsInputElement(harness.target)).toBe(true);

    // Type "nihc" -> intercepts cleanly and streams "你好"
    const wEv = harness.fireUserKey('n');
    expect(wEv.defaultPrevented).toBe(true);
    harness.typeUserString('ihc');
    expect(harness.kix.text).toBe('a你好');

    // Open live preview bar + pending ghost key before disabling
    harness.fireUserKey(' ', { altKey: true });
    expect(controller.getReselectBar().isVisible()).toBe(true);
    harness.fireUserKey('Escape');
    harness.fireUserKey('w');
    expect(controller.getCaretIndicator().getState().ghostText).toBe('w');

    // 3. Toggle enableGoogleDocs: true -> false live -> clears overlays/clauses and detaches bridge
    controller.applySettings({
      ...DEFAULT_SETTINGS,
      defaultActive: true,
      enableGoogleDocs: false,
    });
    expect(controller.getReselectBar().isVisible()).toBe(false);
    expect(controller.getActiveClause()).toBeNull();
    expect(controller.getCaretIndicator().getState().ghostText).toBe('');
    expect(controller.getCaretIndicator().getState().phase).toBe('hidden');

    // Typing afterward passes natively untouched again (including focusin + Ctrl+Space)
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    const bEv = harness.fireUserKey('b');
    const cEv = harness.fireUserKey('c');
    const shortcutEv = harness.fireUserKey(' ', { ctrlKey: true, code: 'Space' });
    expect(bEv.defaultPrevented).toBe(false);
    expect(cEv.defaultPrevented).toBe(false);
    expect(shortcutEv.defaultPrevented).toBe(false);
    expect(harness.kix.text).toBe('a你好bc');
  });

  it('tears down shadow state, clauseHistory, hotwords, pendingPatches, and in-flight export fetch on enableGoogleDocs true -> false even when activeElement is null, without interrupting non-Docs tabs', async () => {
    const harness = createGoogleDocsHarness({
      title: 'QuantumKernel Architecture RFC - Google Docs',
    });

    let resolveFetch!: (resp: Response) => void;
    const deferredFetch = vi.fn(
      () =>
        new Promise<Response>((resolve) => {
          resolveFetch = resolve;
        })
    ) as unknown as typeof fetch;

    let rescoreCallCount = 0;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, enableGoogleDocs: true, rescoreDelayMs: 5 },
      idlePatchWindowMs: 200,
      gdocsFetch: deferredFetch,
      rescoreTransport: async (req) => {
        rescoreCallCount++;
        const zhSeg = req.segments.find((s) => s.lang === 'zh' && s.alternatives.length > 1);
        return {
          requestId: req.requestId,
          patches: zhSeg
            ? [
                {
                  segmentId: zhSeg.id,
                  newText: zhSeg.alternatives[1],
                  confidence: 0.98,
                },
              ]
            : [],
          backendUsed: 'openjev',
          latencyMs: 5,
        };
      },
    });
    await controller.init();

    // 1. Focus target, type "nihc", verify shadow state, clauseHistory, and Docs hotwords exist
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    harness.typeUserString('nihc');
    expect(harness.kix.text).toBe('你好');
    expect(controller.getTrackedClauses(harness.target).length).toBeGreaterThan(0);
    expect(controller.getStateSnapshot().hotwordCount).toBeGreaterThan(0);

    // 2. Simulate user switching to Options tab (focusout sets activeElement === null)
    harness.target.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: null }));
    expect((controller as unknown as { activeElement: unknown }).activeElement).toBeNull();

    // Toggle enableGoogleDocs: true -> false while activeElement is null
    controller.applySettings({
      ...DEFAULT_SETTINGS,
      defaultActive: true,
      enableGoogleDocs: false,
    });
    expect(googleDocsAdapter.getTextAndCaret(harness.target)).toEqual({
      text: '',
      caretOffset: 0,
    });
    expect(controller.getTrackedClauses(harness.target)).toEqual([]);
    expect(controller.getStateSnapshot().hotwordCount).toBe(0);

    // In-flight export fetch resolving AFTER disable must be discarded cleanly
    resolveFetch(
      new Response('SuperUniqueGdocHotword\nSuperUniqueGdocHotword', {
        status: 200,
        headers: { 'content-type': 'text/plain; charset=utf-8' },
      })
    );
    await new Promise((r) => setTimeout(r, 20));
    expect(controller.getStateSnapshot().hotwordCount).toBe(0);

    // 3. Queued pendingPatches must NOT dispatch synthetic Backspace/composition writes on disable
    controller.applySettings({
      ...DEFAULT_SETTINGS,
      defaultActive: true,
      enableGoogleDocs: true,
      rescoreDelayMs: 5,
    });
    harness.target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    harness.typeUserString('qrlide');
    await new Promise((r) => setTimeout(r, 30));
    expect(rescoreCallCount).toBeGreaterThan(0);
    expect(
      (controller as unknown as { pendingPatches: Map<unknown, unknown> }).pendingPatches.size
    ).toBeGreaterThan(0);

    const kixTextBeforeDisable = harness.kix.text;
    const backspacesBeforeDisable = harness.kix.syntheticBackspaces;
    controller.applySettings({
      ...DEFAULT_SETTINGS,
      defaultActive: true,
      enableGoogleDocs: false,
    });
    await new Promise((r) => setTimeout(r, 240));
    expect(harness.kix.text).toBe(kixTextBeforeDisable);
    expect(harness.kix.syntheticBackspaces).toBe(backspacesBeforeDisable);
    controller.destroy();

    // 4. Unrelated non-Google-Docs tab is NOT interrupted when toggling enableGoogleDocs off
    window.history.replaceState({}, '', '/chat');
    Object.defineProperty(document, 'URL', {
      configurable: true,
      value: 'https://example.com/chat',
    });
    document.title = 'Example Chat';
    document.body.innerHTML = '<textarea id="non-docs-area"></textarea>';
    const area = document.getElementById('non-docs-area') as HTMLTextAreaElement;

    let nonDocsRescored = false;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        enableGoogleDocs: true,
        toggleHotkey: 'shift-tap',
        reselectHotkey: 'Ctrl+Space',
        rescoreDelayMs: 35,
      },
      idlePatchWindowMs: 5,
      rescoreTransport: async (req) => {
        nonDocsRescored = true;
        return { requestId: req.requestId, patches: [], backendUsed: 'openjev', latencyMs: 2 };
      },
    });
    await controller.init();
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    for (const ch of 'qrlide') {
      area.dispatchEvent(new KeyboardEvent('keydown', { key: ch, bubbles: true, cancelable: true }));
      area.dispatchEvent(new KeyboardEvent('keyup', { key: ch, bubbles: true, cancelable: true }));
    }
    expect(controller.getActiveClause()).not.toBeNull();

    // Prime Shift tap on keydown, toggle enableGoogleDocs off, then release Shift!
    // Because non-Docs tab timers & shiftDetectors are NOT cancelled, activeClause + rescore + Shift toggle all survive!
    area.dispatchEvent(new KeyboardEvent('keydown', { key: 'Shift', bubbles: true }));
    controller.applySettings({
      ...DEFAULT_SETTINGS,
      defaultActive: true,
      enableGoogleDocs: false,
      toggleHotkey: 'shift-tap',
      reselectHotkey: 'Ctrl+Space',
      rescoreDelayMs: 35,
    });

    // Active clause and rescore timer on non-Docs tab must remain intact!
    expect(controller.getActiveClause()).not.toBeNull();
    await new Promise((r) => setTimeout(r, 60));
    expect(nonDocsRescored).toBe(true);
    area.dispatchEvent(new KeyboardEvent('keyup', { key: 'Shift', bubbles: true }));
    await new Promise((r) => setTimeout(r, 10));
    expect(controller.getStateSnapshot().active).toBe(false);
  });

  it('does not attach Google Docs bridge during init() before stateManager.init() resolves persisted site disabled state', async () => {
    const harness = createGoogleDocsHarness();
    let resolveSiteStates!: (val: Record<string, unknown>) => void;
    const siteStatesPromise = new Promise<Record<string, unknown>>((resolve) => {
      resolveSiteStates = resolve;
    });

    const prevChrome = (globalThis as { chrome?: unknown }).chrome;
    (globalThis as { chrome?: unknown }).chrome = {
      storage: {
        local: {
          get: vi.fn((key: string) => {
            if (key === STORAGE_KEY_SETTINGS) {
              return Promise.resolve({
                [STORAGE_KEY_SETTINGS]: {
                  ...DEFAULT_SETTINGS,
                  defaultActive: true,
                  enableGoogleDocs: true,
                },
              });
            }
            if (key === STORAGE_KEY_USER_LEXICON) {
              return Promise.resolve({});
            }
            if (key === STORAGE_KEY_SITE_STATES) {
              return siteStatesPromise;
            }
            return Promise.resolve({});
          }),
          set: vi.fn(async () => undefined),
        },
      },
    };

    try {
      // Simulate iframe target already active before VoidInputController.init() runs
      Object.defineProperty(document, 'activeElement', {
        configurable: true,
        value: harness.iframe,
      });

      controller = new VoidInputController({
        doc: document,
        lexicon,
        gdocsFetch: async () => new Response('', { status: 403 }),
      });

      const initPromise = controller.init();
      // Wait for loadSettings() + applySettings() to complete while stateManager.init() is still pending
      for (let i = 0; i < 6; i++) {
        await Promise.resolve();
      }

      // Bridge must NOT be attached before stateManager.init() resolves!
      expect(harness.target.hasAttribute('data-voidinput-gdocs-target')).toBe(false);
      expect(document.querySelectorAll('[data-voidinput-ui="caret-indicator"]').length).toBe(0);

      // Now resolve site state as DISABLED for this scope
      const scopeKey = controller.getStateManager().getScopeKey();
      resolveSiteStates({
        [STORAGE_KEY_SITE_STATES]: {
          [scopeKey]: {
            active: false,
            updatedAt: Date.now(),
          },
        },
      });
      await initPromise;

      expect(controller.getStateSnapshot().active).toBe(false);
      expect(isGoogleDocsInputElement(harness.target)).toBe(true);
      const ev = harness.fireUserKey('n');
      expect(ev.defaultPrevented).toBe(false);
      expect(harness.kix.text).toBe('n');
    } finally {
      delete (document as { activeElement?: unknown }).activeElement;
      (globalThis as { chrome?: unknown }).chrome = prevChrome;
    }
  });
});

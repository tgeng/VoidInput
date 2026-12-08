// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AppStateManager,
  ShiftTapDetector,
  computeAppScopeKey,
  isBypassedField,
} from '../src/content/state';
import {
  CaretIndicator,
  getCaretClientRect,
} from '../src/content/caret-indicator';
import { EditorAdapter } from '../src/content/editor-adapter';
import { ReselectBar } from '../src/content/reselect-bar';
import type { DecodedSegment } from '../src/shared/types';

function makeDecodedSegment(overrides: Partial<DecodedSegment> = {}): DecodedSegment {
  return {
    id: 'seg-1',
    raw: 'uhkl',
    text: '双拼',
    lang: 'zh',
    alternatives: ['双拼', '爽平', 'uhkl'],
    selectedIndex: 0,
    confidence: 0.6,
    uncertain: true,
    userLocked: false,
    spaceBefore: false,
    ...overrides,
  };
}

describe('computeAppScopeKey', () => {
  const origMatchMedia = window.matchMedia;
  const origStandalone = (navigator as Navigator & { standalone?: boolean }).standalone;

  afterEach(() => {
    window.matchMedia = origMatchMedia;
    Object.defineProperty(navigator, 'standalone', {
      configurable: true,
      value: origStandalone,
    });
  });

  it('returns pwa:// scope key when isPwa option is true', () => {
    const loc = new URL('https://app.slack.com/client/T123/C456');
    expect(computeAppScopeKey(loc, { isPwa: true })).toBe(
      'pwa://https://app.slack.com/'
    );
    expect(
      computeAppScopeKey(loc, { isPwa: true, manifestScope: '/client/' })
    ).toBe('pwa://https://app.slack.com/client/');
    expect(
      computeAppScopeKey(loc, {
        isPwa: true,
        manifestScope: 'https://app.slack.com/workspace',
      })
    ).toBe('pwa://https://app.slack.com/workspace');
  });

  it('auto-detects standalone PWA via matchMedia and navigator.standalone', () => {
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query === '(display-mode: standalone)',
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
    const loc = new URL('https://linear.app/team/ENG');
    expect(computeAppScopeKey(loc)).toBe('pwa://https://linear.app/');

    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
    Object.defineProperty(navigator, 'standalone', {
      configurable: true,
      value: true,
    });
    expect(computeAppScopeKey(loc)).toBe('pwa://https://linear.app/');
  });

  it('splits known multi-app origins such as docs.google.com by first path segment', () => {
    const docUrl = new URL('https://docs.google.com/document/d/abc/edit');
    const sheetUrl = new URL('https://docs.google.com/spreadsheets/d/xyz/edit');
    const slideUrl = new URL('https://docs.google.com/presentation/d/123/edit');
    const rootUrl = new URL('https://docs.google.com/');

    expect(computeAppScopeKey(docUrl, { isPwa: false })).toBe(
      'https://docs.google.com/document'
    );
    expect(computeAppScopeKey(sheetUrl, { isPwa: false })).toBe(
      'https://docs.google.com/spreadsheets'
    );
    expect(computeAppScopeKey(slideUrl, { isPwa: false })).toBe(
      'https://docs.google.com/presentation'
    );
    expect(computeAppScopeKey(rootUrl, { isPwa: false })).toBe(
      'https://docs.google.com'
    );
  });

  it('uses origin for standard web origins', () => {
    expect(
      computeAppScopeKey(new URL('https://github.com/facebook/react/issues'), {
        isPwa: false,
      })
    ).toBe('https://github.com');
    expect(
      computeAppScopeKey(new URL('https://mail.google.com/mail/u/0/#inbox'), {
        isPwa: false,
      })
    ).toBe('https://mail.google.com');
    expect(
      computeAppScopeKey(new URL('http://localhost:5173/editor'), {
        isPwa: false,
      })
    ).toBe('http://localhost:5173');
  });
});

describe('isBypassedField', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
  });

  it('returns false for null and normal editable controls including type=search', () => {
    expect(isBypassedField(null)).toBe(false);

    const textInput = document.createElement('input');
    textInput.type = 'text';
    expect(isBypassedField(textInput)).toBe(false);

    const defaultInput = document.createElement('input');
    expect(isBypassedField(defaultInput)).toBe(false);

    const searchInput = document.createElement('input');
    searchInput.type = 'search';
    expect(isBypassedField(searchInput)).toBe(false);

    const textarea = document.createElement('textarea');
    expect(isBypassedField(textarea)).toBe(false);

    const editableDiv = document.createElement('div');
    editableDiv.setAttribute('contenteditable', 'true');
    expect(isBypassedField(editableDiv)).toBe(false);
  });

  it('bypasses sensitive and structured input types', () => {
    for (const type of [
      'password',
      'email',
      'url',
      'number',
      'tel',
      'hidden',
      'date',
      'time',
      'color',
    ]) {
      const input = document.createElement('input');
      input.setAttribute('type', type);
      expect(isBypassedField(input)).toBe(true);
    }
  });

  it('bypasses OTP and credit-card autocomplete fields', () => {
    const otp = document.createElement('input');
    otp.setAttribute('autocomplete', 'one-time-code');
    expect(isBypassedField(otp)).toBe(true);

    const cc = document.createElement('input');
    cc.setAttribute('autocomplete', 'billing cc-number');
    expect(isBypassedField(cc)).toBe(true);

    const ccCsc = document.createElement('input');
    ccCsc.setAttribute('autocomplete', 'cc-csc');
    expect(isBypassedField(ccCsc)).toBe(true);
  });

  it('bypasses readonly, disabled, xterm containers, and data-voidinput-ignore', () => {
    const ro = document.createElement('input');
    ro.readOnly = true;
    expect(isBypassedField(ro)).toBe(true);

    const dis = document.createElement('textarea');
    dis.disabled = true;
    expect(isBypassedField(dis)).toBe(true);

    const xtermWrap = document.createElement('div');
    xtermWrap.className = 'xterm';
    const xtermHelper = document.createElement('textarea');
    xtermHelper.className = 'xterm-helper-textarea';
    xtermWrap.appendChild(xtermHelper);
    document.body.appendChild(xtermWrap);
    expect(isBypassedField(xtermWrap)).toBe(true);
    expect(isBypassedField(xtermHelper)).toBe(true);

    const ignoredWrap = document.createElement('div');
    ignoredWrap.setAttribute('data-voidinput-ignore', '');
    const inner = document.createElement('div');
    inner.setAttribute('contenteditable', 'true');
    ignoredWrap.appendChild(inner);
    document.body.appendChild(ignoredWrap);
    expect(isBypassedField(inner)).toBe(true);

    const optIn = document.createElement('input');
    optIn.setAttribute('data-voidinput-ignore', 'false');
    expect(isBypassedField(optIn)).toBe(false);
  });
});

describe('AppStateManager', () => {
  const store: Record<string, unknown> = {};

  beforeEach(() => {
    for (const k of Object.keys(store)) delete store[k];
    (globalThis as unknown as { chrome: unknown }).chrome = {
      storage: {
        local: {
          get: vi.fn(async (key: string) => ({ [key]: store[key] })),
          set: vi.fn(async (items: Record<string, unknown>) => {
            Object.assign(store, items);
          }),
        },
      },
    };
  });

  afterEach(() => {
    delete (globalThis as unknown as { chrome?: unknown }).chrome;
  });

  it('persists L2 site state and keeps L1 tab runtime states independent', async () => {
    const loc = new URL('https://github.com/voidinput/core');
    const tabA = new AppStateManager({ loc, isPwa: false, title: 'GitHub' });
    const tabB = new AppStateManager({ loc, isPwa: false, title: 'GitHub' });

    expect(await tabA.init(true)).toBe(true);
    expect(await tabB.init(true)).toBe(true);

    // Toggling Tab A updates Tab A L1 + persists to L2, without flipping open Tab B's L1 state
    await tabA.toggle();
    expect(tabA.isActive()).toBe(false);
    expect(tabB.isActive()).toBe(true);

    // A newly opened Tab C on the same scope hydrates the persisted L2 state (false)
    const tabC = new AppStateManager({ loc, isPwa: false });
    expect(await tabC.init(true)).toBe(false);
  });

  it('computes L3 effective mode based on L1 active and field bypass', async () => {
    const mgr = new AppStateManager({
      loc: new URL('https://example.com'),
      isPwa: false,
      defaultActive: true,
    });
    const text = document.createElement('input');
    const password = document.createElement('input');
    password.type = 'password';

    expect(mgr.getEffectiveMode(text)).toBe('active');
    expect(mgr.getEffectiveMode(password)).toBe('bypassed');

    await mgr.setActive(false, { persist: false });
    expect(mgr.getEffectiveMode(text)).toBe('inactive');
    expect(mgr.getEffectiveMode(password)).toBe('inactive');
  });
});

describe('ShiftTapDetector', () => {
  it('detects clean standalone Shift tap under 350ms and rejects held or combo presses', () => {
    let clock = 1000;
    const onToggle = vi.fn();
    const detector = new ShiftTapDetector({
      now: () => clock,
      onToggle,
    });

    // Clean Shift tap (120ms)
    expect(
      detector.handleKeyDown(new KeyboardEvent('keydown', { key: 'Shift', code: 'ShiftLeft' }))
    ).toBeNull();
    clock += 120;
    expect(
      detector.handleKeyUp(new KeyboardEvent('keyup', { key: 'Shift', code: 'ShiftLeft' }))
    ).toBe('shift-tap');
    expect(onToggle).toHaveBeenCalledTimes(1);

    // Slow Shift hold (>= 350ms) should NOT toggle
    expect(
      detector.handleKeyDown(new KeyboardEvent('keydown', { key: 'Shift', code: 'ShiftLeft' }))
    ).toBeNull();
    clock += 350;
    expect(
      detector.handleKeyUp(new KeyboardEvent('keyup', { key: 'Shift', code: 'ShiftLeft' }))
    ).toBeNull();

    // Shift + A (typing capital A) should NOT toggle
    expect(
      detector.handleKeyDown(new KeyboardEvent('keydown', { key: 'Shift', shiftKey: true }))
    ).toBeNull();
    clock += 40;
    expect(
      detector.handleKeyDown(new KeyboardEvent('keydown', { key: 'A', shiftKey: true }))
    ).toBeNull();
    clock += 40;
    expect(
      detector.handleKeyUp(new KeyboardEvent('keyup', { key: 'A', shiftKey: true }))
    ).toBeNull();
    expect(
      detector.handleKeyUp(new KeyboardEvent('keyup', { key: 'Shift' }))
    ).toBeNull();

    // Repeated Shift keydown should NOT toggle
    expect(
      detector.handleKeyDown(new KeyboardEvent('keydown', { key: 'Shift', repeat: false }))
    ).toBeNull();
    expect(
      detector.handleKeyDown(new KeyboardEvent('keydown', { key: 'Shift', repeat: true }))
    ).toBeNull();
    clock += 50;
    expect(
      detector.handleKeyUp(new KeyboardEvent('keyup', { key: 'Shift' }))
    ).toBeNull();
    expect(onToggle).toHaveBeenCalledTimes(1);
  });

  it('detects Ctrl+Space and Alt+Shift+V without triggering Shift-tap on release', () => {
    let clock = 5000;
    const detector = new ShiftTapDetector({ now: () => clock });

    expect(
      detector.handleKeyDown(
        new KeyboardEvent('keydown', { key: ' ', code: 'Space', ctrlKey: true })
      )
    ).toBe('ctrl-space');

    // Alt + Shift + V sequence
    expect(
      detector.handleKeyDown(new KeyboardEvent('keydown', { key: 'Alt', altKey: true }))
    ).toBeNull();
    expect(
      detector.handleKeyDown(
        new KeyboardEvent('keydown', { key: 'Shift', altKey: true, shiftKey: true })
      )
    ).toBeNull();
    expect(
      detector.handleKeyDown(
        new KeyboardEvent('keydown', {
          key: 'V',
          code: 'KeyV',
          altKey: true,
          shiftKey: true,
        })
      )
    ).toBe('alt-shift-v');
    clock += 60;
    expect(
      detector.handleKeyUp(new KeyboardEvent('keyup', { key: 'Shift', altKey: true }))
    ).toBeNull();
  });
});

describe('EditorAdapter', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
    document.head.innerHTML = '';
  });

  it('identifies editable elements and multiline status accurately', () => {
    const input = document.createElement('input');
    input.type = 'text';
    const search = document.createElement('input');
    search.type = 'search';
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    const textarea = document.createElement('textarea');
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    const ceSingle = document.createElement('div');
    ceSingle.setAttribute('contenteditable', 'true');
    ceSingle.setAttribute('aria-multiline', 'false');
    const btn = document.createElement('button');

    expect(EditorAdapter.isEditableElement(input)).toBe(true);
    expect(EditorAdapter.isEditableElement(search)).toBe(true);
    expect(EditorAdapter.isEditableElement(checkbox)).toBe(false);
    expect(EditorAdapter.isEditableElement(textarea)).toBe(true);
    expect(EditorAdapter.isEditableElement(ce)).toBe(true);
    expect(EditorAdapter.isEditableElement(btn)).toBe(false);

    expect(EditorAdapter.isMultiline(input)).toBe(false);
    expect(EditorAdapter.isMultiline(textarea)).toBe(true);
    expect(EditorAdapter.isMultiline(ce)).toBe(true);
    expect(EditorAdapter.isMultiline(ceSingle)).toBe(false);
  });

  it('replaces range on <input> via fallback setter + InputEvent and preserves caret', () => {
    const input = document.createElement('input');
    input.type = 'text';
    input.value = 'hello nihc world';
    input.setSelectionRange(10, 10);
    document.body.appendChild(input);

    const inputEvents: Event[] = [];
    input.addEventListener('input', (e) => inputEvents.push(e));

    const ok = EditorAdapter.replaceRange(input, 6, 10, '你好');
    expect(ok).toBe(true);
    expect(input.value).toBe('hello 你好 world');
    expect(input.selectionStart).toBe(8);
    expect(input.selectionEnd).toBe(8);
    expect(inputEvents.length).toBe(1);

    // Explicit newCaretOffset (e.g. patching earlier segment while caret is ahead)
    const ok2 = EditorAdapter.replaceRange(input, 0, 5, 'Hi', 5);
    expect(ok2).toBe(true);
    expect(input.value).toBe('Hi 你好 world');
    expect(input.selectionStart).toBe(5);
    expect(EditorAdapter.getTextAndCaret(input)).toEqual({
      text: 'Hi 你好 world',
      caretOffset: 5,
    });
  });

  it('replaces range on <input> using execCommand when available and successful', () => {
    const input = document.createElement('input');
    input.value = 'abc nihc';
    document.body.appendChild(input);

    const origExec = document.execCommand;
    const execSpy = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      if (cmd === 'insertText' && typeof val === 'string') {
        const s = input.selectionStart ?? 0;
        const e = input.selectionEnd ?? 0;
        input.value = input.value.slice(0, s) + val + input.value.slice(e);
        input.setSelectionRange(s + val.length, s + val.length);
        return true;
      }
      return false;
    });
    document.execCommand = execSpy as unknown as typeof document.execCommand;

    try {
      const ok = EditorAdapter.replaceRange(input, 4, 8, '你好');
      expect(ok).toBe(true);
      expect(execSpy).toHaveBeenCalledWith('insertText', false, '你好');
      expect(input.value).toBe('abc 你好');
      expect(input.selectionStart).toBe(6);
    } finally {
      document.execCommand = origExec;
    }
  });

  it('replaces range on <textarea> and preserves multiline caret', () => {
    const textarea = document.createElement('textarea');
    textarea.value = 'line1\nuhkl test';
    textarea.setSelectionRange(10, 10);
    document.body.appendChild(textarea);

    const ok = EditorAdapter.replaceRange(textarea, 6, 10, '双拼');
    expect(ok).toBe(true);
    expect(textarea.value).toBe('line1\n双拼 test');
    expect(textarea.selectionStart).toBe(8);
    expect(textarea.selectionEnd).toBe(8);
  });

  it('replaces range across inline nodes in contenteditable and preserves caret', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>hello <span>uhkl</span>!</p><p>other</p>';
    document.body.appendChild(ce);

    const spanText = ce.querySelector('span')!.firstChild as Text;
    const sel = window.getSelection()!;
    const initRange = document.createRange();
    initRange.setStart(spanText, 4);
    initRange.collapse(true);
    sel.removeAllRanges();
    sel.addRange(initRange);

    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
      text: 'hello uhkl!',
      caretOffset: 10,
    });

    const ok = EditorAdapter.replaceRange(ce, 6, 10, '双拼');
    expect(ok).toBe(true);
    expect(ce.querySelector('p')!.textContent).toBe('hello 双拼!');
    // Second block untouched
    expect(ce.querySelectorAll('p')[1].textContent).toBe('other');
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
      text: 'hello 双拼!',
      caretOffset: 8,
    });
    expect(sel.isCollapsed).toBe(true);

    // Explicit newCaretOffset inside contenteditable
    const ok2 = EditorAdapter.replaceRange(ce, 0, 5, 'Hi', 5);
    expect(ok2).toBe(true);
    expect(ce.querySelector('p')!.textContent).toBe('Hi 双拼!');
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
      text: 'Hi 双拼!',
      caretOffset: 5,
    });
  });

  it('inserts into an empty contenteditable <p><br></p> block cleanly', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p><br></p>';
    document.body.appendChild(ce);

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const range = document.createRange();
    range.setStart(p, 0);
    range.collapse(true);
    sel.removeAllRanges();
    sel.addRange(range);

    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: '', caretOffset: 0 });
    expect(EditorAdapter.replaceRange(ce, 0, 0, '忘筌')).toBe(true);
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: '忘筌', caretOffset: 2 });
  });

  it('handles CSS.highlights safely (no-op when absent, updates when present)', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.textContent = '这是双拼测试';
    document.body.appendChild(ce);

    // No-op in jsdom without CSS.highlights
    expect(() =>
      EditorAdapter.updateUncertainHighlights(ce, [{ start: 2, end: 4 }])
    ).not.toThrow();

    // Mock CSS.highlights + Highlight constructor
    const mockMap = new Map<string, unknown>();
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    const origCSS = (globalThis as unknown as { CSS?: unknown }).CSS;
    const origHighlight = (globalThis as unknown as { Highlight?: unknown }).Highlight;
    (globalThis as unknown as { CSS: unknown }).CSS = { highlights: mockMap };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    try {
      EditorAdapter.updateUncertainHighlights(ce, [{ start: 2, end: 4 }]);
      expect(mockMap.has('voidinput-uncertain')).toBe(true);
      const hl = mockMap.get('voidinput-uncertain') as MockHighlight;
      expect(hl.ranges.length).toBe(1);
      expect(hl.ranges[0].startOffset).toBe(2);
      expect(hl.ranges[0].endOffset).toBe(4);
      // Zero DOM mutation inside the editor itself!
      expect(ce.children.length).toBe(0);
      expect(document.getElementById('voidinput-highlight-style')).not.toBeNull();

      EditorAdapter.updateUncertainHighlights(ce, []);
      expect(mockMap.has('voidinput-uncertain')).toBe(false);
    } finally {
      (globalThis as unknown as { CSS?: unknown }).CSS = origCSS;
      (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
    }
  });
});

describe('CaretIndicator & ReselectBar', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('computes caret client rect for input/textarea and contenteditable empty paragraph', () => {
    const input = document.createElement('input');
    input.value = 'hello';
    input.setSelectionRange(3, 3);
    document.body.appendChild(input);

    const inputRect = getCaretClientRect(input);
    expect(inputRect).not.toBeNull();
    expect(inputRect!.height).toBeGreaterThan(0);

    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    const p = document.createElement('p');
    p.style.paddingLeft = '12px';
    p.style.paddingTop = '8px';
    p.appendChild(document.createElement('br'));
    ce.appendChild(p);
    document.body.appendChild(ce);
    vi.spyOn(p, 'getBoundingClientRect').mockReturnValue({
      x: 100,
      y: 200,
      left: 100,
      top: 200,
      right: 400,
      bottom: 240,
      width: 300,
      height: 40,
      toJSON: () => ({}),
    } as DOMRect);

    const sel = window.getSelection()!;
    const r = document.createRange();
    r.setStart(p, 0);
    r.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r);

    const ceRect = getCaretClientRect(ce);
    expect(ceRect).not.toBeNull();
    expect(ceRect!.left).toBe(112);
    expect(ceRect!.top).toBe(208);
  });

  it('runs 3-beat breathing lifecycle in closed shadow top-layer and supports ghost key', () => {
    let capturedShadow: ShadowRoot | null = null;
    const origAttach = Element.prototype.attachShadow;
    vi.spyOn(Element.prototype, 'attachShadow').mockImplementation(function (
      this: Element,
      init: ShadowRootInit
    ) {
      const sr = origAttach.call(this, init);
      capturedShadow = sr;
      return sr;
    });

    const input = document.createElement('input');
    document.body.appendChild(input);

    const indicator = new CaretIndicator({ pulseDurationMs: 1100 });
    indicator.showPulse(input, 'active', 'pill-dot');

    const host = indicator.getHostElement()!;
    expect(host).not.toBeNull();
    expect(host.getAttribute('popover')).toBe('manual');
    expect(host.shadowRoot).toBeNull(); // closed shadow DOM
    expect(host.style.pointerEvents).toBe('none');
    expect(host.style.userSelect).toBe('none');

    const pill = capturedShadow!.querySelector('.vi-pill')!;
    const dot = capturedShadow!.querySelector('.vi-dot')!;
    expect(pill.textContent).toBe('忘');
    expect(pill.getAttribute('data-visible')).toBe('true');
    expect(indicator.getState().phase).toBe('pulse');

    // After 1100ms, active pill-dot transitions to 4.5px dot
    vi.advanceTimersByTime(1100);
    expect(pill.getAttribute('data-visible')).toBe('false');
    expect(dot.getAttribute('data-visible')).toBe('true');
    expect(indicator.getState().phase).toBe('dot');

    // Ghost key tail
    indicator.showGhostKey(input, 'w');
    const ghost = capturedShadow!.querySelector('.vi-ghost')!;
    expect(ghost.textContent).toBe('w');
    expect(ghost.getAttribute('data-visible')).toBe('true');
    indicator.hideGhostKey();
    expect(ghost.getAttribute('data-visible')).toBe('false');

    // Inactive mode fades out completely after 1100ms
    indicator.showPulse(input, 'inactive', 'pill-dot');
    expect(pill.textContent).toBe('EN');
    vi.advanceTimersByTime(1100);
    expect(pill.getAttribute('data-visible')).toBe('false');
    expect(dot.getAttribute('data-visible')).toBe('false');
    expect(indicator.getState().phase).toBe('hidden');

    // Bypassed mode shows 🔒 EN
    indicator.showPulse(input, 'bypassed', 'pill-dot');
    expect(pill.textContent).toBe('🔒 EN');

    // pill-caret-color tints caret-color and restores on hide
    indicator.showPulse(input, 'active', 'pill-caret-color');
    vi.advanceTimersByTime(1100);
    expect(indicator.getState().phase).toBe('caret-tinted');
    expect(input.style.caretColor).not.toBe('');
    indicator.hide();
    expect(input.style.caretColor).toBe('');

    indicator.destroy();
  });

  it('renders ReselectBar with non-focus-stealing mousedown and context hints', () => {
    let capturedShadow: ShadowRoot | null = null;
    const origAttach = Element.prototype.attachShadow;
    vi.spyOn(Element.prototype, 'attachShadow').mockImplementation(function (
      this: Element,
      init: ShadowRootInit
    ) {
      const sr = origAttach.call(this, init);
      capturedShadow = sr;
      return sr;
    });

    const input = document.createElement('input');
    document.body.appendChild(input);

    const onSelect = vi.fn();
    const bar = new ReselectBar({ onSelect });

    // Single-candidate segment does NOT show bar
    bar.show({
      element: input,
      segment: makeDecodedSegment({ alternatives: ['双拼'] }),
      isMultiline: false,
    });
    expect(bar.isVisible()).toBe(false);

    // Multi-candidate shows compact inline overlay drum with counter badge
    bar.show({
      element: input,
      segment: makeDecodedSegment(),
      isMultiline: false,
    });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().layout).toBe('vertical');
    expect(bar.getState().raw).toBe('uhkl');
    expect(capturedShadow!.querySelector('.vi-meta')!.textContent).toContain('1/3');

    const cands = capturedShadow!.querySelectorAll('.vi-cand');
    expect(cands.length).toBe(3);
    expect(cands[0].getAttribute('data-active')).toBe('true');

    // Clicking candidate via mousedown prevents default (keeps editor focus) and selects
    const mousedown = new MouseEvent('mousedown', {
      bubbles: true,
      cancelable: true,
    });
    cands[1].dispatchEvent(mousedown);
    expect(mousedown.defaultPrevented).toBe(true);
    expect(onSelect).toHaveBeenCalledWith(1, '爽平');

    // Multiline also uses compact inline overlay drum when open
    bar.show({
      element: input,
      segment: makeDecodedSegment(),
      isMultiline: true,
    });
    expect(bar.getState().hint).toContain('↑/↓');

    bar.destroy();
  });

  it('invokes showPopover/hidePopover when available and tracks updatePosition', () => {
    const showSpy = vi.fn();
    const hideSpy = vi.fn();
    const proto = HTMLElement.prototype as HTMLElement & {
      showPopover?: () => void;
      hidePopover?: () => void;
    };
    const origShow = proto.showPopover;
    const origHide = proto.hidePopover;
    proto.showPopover = showSpy;
    proto.hidePopover = hideSpy;

    try {
      const input = document.createElement('input');
      document.body.appendChild(input);

      const indicator = new CaretIndicator({ pulseDurationMs: 1100 });
      indicator.showPulse(input, 'active', 'pill-dot');
      expect(showSpy).toHaveBeenCalledTimes(1);

      expect(() => indicator.updatePosition(input)).not.toThrow();

      indicator.hide();
      expect(hideSpy).toHaveBeenCalledTimes(1);
      indicator.destroy();

      const bar = new ReselectBar();
      bar.show({
        element: input,
        segment: makeDecodedSegment(),
        isMultiline: false,
      });
      expect(showSpy).toHaveBeenCalledTimes(2);
      bar.hide();
      expect(hideSpy).toHaveBeenCalledTimes(2);
      bar.destroy();
    } finally {
      proto.showPopover = origShow;
      proto.hidePopover = origHide;
    }
  });

  it('keeps ReselectBar center slot 100% transparent & click-through and removes candidate chip borders', () => {
    let capturedShadow: ShadowRoot | null = null;
    const origAttachShadow = HTMLElement.prototype.attachShadow;
    HTMLElement.prototype.attachShadow = function (init: ShadowRootInit): ShadowRoot {
      const sr = origAttachShadow.call(this, init);
      capturedShadow = sr;
      return sr;
    };

    try {
      const input = document.createElement('input');
      document.body.appendChild(input);

      const bar = new ReselectBar();
      bar.show({
        element: input,
        segment: makeDecodedSegment(),
        isMultiline: false,
      });

      const styleText = capturedShadow!.querySelector('style')?.textContent ?? '';
      expect(styleText).toContain('.vi-cand[data-active="true"]');
      expect(styleText).toContain('background: transparent !important;');
      expect(styleText).toContain('pointer-events: none !important;');
      expect(styleText).toContain('visibility: hidden;');
      expect(styleText).toContain('border: none;');

      bar.destroy();
    } finally {
      HTMLElement.prototype.attachShadow = origAttachShadow;
    }
  });

  it('does NOT force Selection backwards onto stale DOM nodes when an async contenteditable framework intercepts beforeinput', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>选词是</p>';
    document.body.appendChild(ce);

    const textNode = ce.querySelector('p')!.firstChild as Text;
    const sel = window.getSelection()!;
    const initRange = document.createRange();
    initRange.setStart(textNode, 3);
    initRange.collapse(true);
    sel.removeAllRanges();
    sel.addRange(initRange);

    // Async framework intercepts beforeinput, prevents default, and defers DOM commit to microtask
    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(new Event('beforeinput', { bubbles: true, cancelable: true }));
      return false; // Deferred async commit: DOM is still "选词是" synchronously
    }) as unknown as typeof document.execCommand;

    const addRangeSpy = vi.spyOn(sel, 'addRange');
    try {
      const ok = EditorAdapter.replaceRange(ce, 0, 3, '选词 UI', 5);
      expect(ok).toBe(true);
      // addRange was called ONCE to select "是" before execCommand, and NEVER called a second time
      // against stale DOM nodes after execCommand!
      expect(addRangeSpy).toHaveBeenCalledTimes(1);
    } finally {
      addRangeSpy.mockRestore();
      document.execCommand = origExec;
      ce.removeEventListener('beforeinput', onBeforeInput);
    }
  });

  it('restores targetCaret after async rich-editor microtask when an out-of-band patch edits an earlier uncertain word', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>这个 错的 有 bug</p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const initRange = document.createRange();
    initRange.setStart(p.firstChild as Text, 11); // Caret at end of "这个 错的 有 bug"
    initRange.collapse(true);
    sel.removeAllRanges();
    sel.addRange(initRange);

    // Simulate Lexical/Slate/ProseMirror: catches beforeinput, schedules async DOM update,
    // and mistakenly leaves Selection at the end of the patched earlier word ("code", offset 7)
    // instead of keeping it at the end of the sentence (offset 13)!
    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
      queueMicrotask(() => {
        p.textContent = '这个 code 有 bug';
        const r = document.createRange();
        r.setStart(p.firstChild as Text, 7); // Editor pulls caret back to "code"!
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      });
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(new Event('beforeinput', { bubbles: true, cancelable: true }));
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      const ok = EditorAdapter.replaceRange(ce, 0, 11, '这个 code 有 bug', 13);
      expect(ok).toBe(true);
      // Let both the framework's microtask and EditorAdapter's post-flush microtask settle
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();

      expect(p.textContent).toBe('这个 code 有 bug');
      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
        text: '这个 code 有 bug',
        caretOffset: 13,
      });
    } finally {
      document.execCommand = origExec;
      ce.removeEventListener('beforeinput', onBeforeInput);
    }
  });
});

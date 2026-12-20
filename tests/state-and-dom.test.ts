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
  getRangeClientRect,
} from '../src/content/caret-indicator';
import {
  EditorAdapter,
  resolveContentEditableDomRange,
} from '../src/content/editor-adapter';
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

  it('replaces earlier words in place (not appended to end) in Lexical/Slate-style contenteditable tracking selection via selectionchange', () => {
    const installCachedSelEditor = (ce: HTMLElement) => {
      let cached = { start: 0, end: 0 };
      const getText = () => (ce.querySelector('p')?.textContent ?? '').replace(/\u00a0/g, ' ');
      const syncFromDomSel = () => {
        const sel = window.getSelection();
        const p = ce.querySelector('p');
        if (!sel || sel.rangeCount === 0 || !p) return;
        const r = sel.getRangeAt(0);
        if (r.startContainer !== p && !p.contains(r.startContainer)) return;
        const toOffset = (node: Node, off: number): number => {
          if (node.nodeType === 3) return off;
          if (node === p) return off > 0 ? getText().length : 0;
          return 0;
        };
        cached = {
          start: toOffset(r.startContainer, r.startOffset),
          end: toOffset(r.endContainer, r.endOffset),
        };
      };
      const onBeforeInput = (ev: Event) => {
        const inputEv = ev as InputEvent;
        ev.preventDefault();
        const p = ce.querySelector('p')!;
        const txt = getText();
        const inserted = inputEv.inputType === 'deleteContentBackward' ? '' : (inputEv.data ?? '');
        const nextText = txt.slice(0, cached.start) + inserted + txt.slice(cached.end);
        const nextCaret = cached.start + inserted.length;
        p.textContent = nextText;
        cached = { start: nextCaret, end: nextCaret };
        const sel = window.getSelection()!;
        const nr = document.createRange();
        if (p.firstChild) {
          nr.setStart(p.firstChild, nextCaret);
        } else {
          nr.setStart(p, 0);
        }
        nr.collapse(true);
        sel.removeAllRanges();
        sel.addRange(nr);
      };
      document.addEventListener('selectionchange', syncFromDomSel);
      ce.addEventListener('beforeinput', onBeforeInput);
      const origExec = document.execCommand;
      document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
        const inputType = cmd === 'delete' ? 'deleteContentBackward' : 'insertText';
        const data = cmd === 'delete' ? '' : (val ?? '');
        const bie = new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType,
          data,
        });
        ce.dispatchEvent(bie);
        return !bie.defaultPrevented;
      }) as unknown as typeof document.execCommand;
      return {
        getCached: () => ({ ...cached }),
        cleanup: () => {
          document.removeEventListener('selectionchange', syncFromDomSel);
          ce.removeEventListener('beforeinput', onBeforeInput);
          document.execCommand = origExec;
        },
      };
    };

    // Case 1: "is 是我的" -> "is 时间我的" (must replace in place and flush caret back to 7)
    const ce1 = document.createElement('div');
    ce1.setAttribute('contenteditable', 'true');
    ce1.innerHTML = '<p>is 是我的</p>';
    document.body.appendChild(ce1);
    ce1.focus();

    const p1 = ce1.querySelector('p')!;
    const sel = window.getSelection()!;
    const r1 = document.createRange();
    r1.setStart(p1.firstChild as Text, 6);
    r1.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r1);
    const ed1 = installCachedSelEditor(ce1);
    document.dispatchEvent(new Event('selectionchange'));

    try {
      expect(EditorAdapter.replaceRange(ce1, 0, 6, 'is 时间我的', 7)).toBe(true);
      expect(p1.textContent).toBe('is 时间我的');
      expect(EditorAdapter.getTextAndCaret(ce1)).toEqual({
        text: 'is 时间我的',
        caretOffset: 7,
      });
      // Internal editor selection must NOT stay parked at offset 5 (end of '时间')
      expect(ed1.getCached()).toEqual({ start: 7, end: 7 });

      // Subsequent keystroke lands at end (7), not middle (5)
      document.execCommand('insertText', false, '!');
      expect(p1.textContent).toBe('is 时间我的!');
    } finally {
      ed1.cleanup();
    }

    // Case 2: "code 有 bug" -> "错的 有 bug" (sentence-start correction replaces in place)
    const ce2 = document.createElement('div');
    ce2.setAttribute('contenteditable', 'true');
    ce2.innerHTML = '<p>code 有 bug</p>';
    document.body.appendChild(ce2);
    ce2.focus();

    const p2 = ce2.querySelector('p')!;
    const r2 = document.createRange();
    r2.setStart(p2.firstChild as Text, 10);
    r2.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r2);
    const ed2 = installCachedSelEditor(ce2);
    document.dispatchEvent(new Event('selectionchange'));

    try {
      expect(EditorAdapter.replaceRange(ce2, 0, 10, '错的 有 bug', 8)).toBe(true);
      expect(p2.textContent).toBe('错的 有 bug');
      expect(EditorAdapter.getTextAndCaret(ce2)).toEqual({
        text: '错的 有 bug',
        caretOffset: 8,
      });
      expect(ed2.getCached()).toEqual({ start: 8, end: 8 });
    } finally {
      ed2.cleanup();
    }
  });

  it('returns false without raw DOM fallback when editor mutates DOM synchronously to a mismatched string (synchronousMismatch)', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>is 是我的</p><p>other</p>';
    document.body.appendChild(ce);
    ce.focus();

    const [p1, p2] = Array.from(ce.querySelectorAll('p'));
    const sel = window.getSelection()!;
    const r1 = document.createRange();
    r1.setStart(p1.firstChild as Text, 6);
    r1.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r1);

    const inputEvents: Event[] = [];
    ce.addEventListener('input', (ev) => inputEvents.push(ev));

    // Broken editor ignores selection and appends replacement to end of paragraph synchronously
    const onBrokenBeforeInput = (ev: Event) => {
      ev.preventDefault();
      const targetP = ce.querySelector('p')!;
      targetP.textContent = `${targetP.textContent ?? ''}${(ev as InputEvent).data ?? ''}`;
    };
    ce.addEventListener('beforeinput', onBrokenBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn((_cmd: string, _ui?: boolean, val?: string) => {
      ce.dispatchEvent(
        new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: 'insertText',
          data: val ?? '',
        })
      );
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      const ok = EditorAdapter.replaceRange(ce, 0, 6, 'is 时间我的', 7, p1);
      expect(ok).toBe(false);
      // Must NOT run raw DOM fallback (no double insertion!)
      expect(p1.textContent).toBe('is 是我的时间');
      expect(inputEvents.length).toBe(0);
      expect(sel.rangeCount).toBe(1);
      expect(sel.isCollapsed).toBe(true);

      // When savedOutsideRange is in p2 and targetBlock p1 mismatches, restore selection to p2 and return false
      const r2 = document.createRange();
      r2.setStart(p2.firstChild as Text, 2);
      r2.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r2);
      p1.textContent = 'is 是我的';

      const ok2 = EditorAdapter.replaceRange(ce, 0, 6, 'is 时间我的', 7, p1);
      expect(ok2).toBe(false);
      expect(p1.textContent).toBe('is 是我的时间');
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p2);
    } finally {
      ce.removeEventListener('beforeinput', onBrokenBeforeInput);
      document.execCommand = origExec;
    }
  });

  it('invokes execCommand("delete", false) for pure deletions in contenteditable', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>hello world</p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const r = document.createRange();
    r.setStart(p.firstChild as Text, 11);
    r.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r);

    const origExec = document.execCommand;
    const execSpy = vi.fn((cmd: string) => {
      if (cmd === 'delete') {
        const s = window.getSelection()!;
        if (s.rangeCount > 0) {
          s.getRangeAt(0).deleteContents();
          s.collapseToStart();
        }
        return true;
      }
      return false;
    });
    document.execCommand = execSpy as unknown as typeof document.execCommand;

    try {
      const ok = EditorAdapter.replaceRange(ce, 0, 11, 'hello', 5);
      expect(ok).toBe(true);
      expect(execSpy).toHaveBeenCalledWith('delete', false);
      expect(execSpy).not.toHaveBeenCalledWith('insertText', false, '');
      expect(p.textContent).toBe('hello');
      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: 'hello', caretOffset: 5 });
    } finally {
      document.execCommand = origExec;
    }
  });

  it('does NOT skip sel.addRange(range) when selection is empty (sel.rangeCount === 0)', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>abc</p>';
    document.body.appendChild(ce);
    ce.focus();

    const sel = window.getSelection()!;
    sel.removeAllRanges();
    expect(sel.rangeCount).toBe(0);

    let selChanges = 0;
    const onSelChange = () => {
      selChanges++;
    };
    document.addEventListener('selectionchange', onSelChange);
    const addRangeSpy = vi.spyOn(sel, 'addRange');

    try {
      // No-op text change with empty selection still attaches collapsed range and flushes selectionchange
      expect(EditorAdapter.replaceRange(ce, 3, 3, '', 3)).toBe(true);
      expect(sel.rangeCount).toBe(1);
      expect(addRangeSpy).toHaveBeenCalledTimes(1);
      expect(selChanges).toBe(1);

      // Insertion with empty selection must also call sel.addRange(range) and flush selectionchange
      sel.removeAllRanges();
      expect(sel.rangeCount).toBe(0);
      addRangeSpy.mockClear();
      selChanges = 0;

      expect(EditorAdapter.replaceRange(ce, 3, 3, 'd', 4)).toBe(true);
      expect(addRangeSpy).toHaveBeenCalled();
      expect(selChanges).toBeGreaterThanOrEqual(1);
      expect(sel.rangeCount).toBe(1);
      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: 'abcd', caretOffset: 4 });
    } finally {
      addRangeSpy.mockRestore();
      document.removeEventListener('selectionchange', onSelChange);
    }
  });

  it('runs post-flush microtask verification for ALL asyncFrameworkPending edits (including same-end edits)', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>选词</p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const initRange = document.createRange();
    initRange.setStart(p.firstChild as Text, 2);
    initRange.collapse(true);
    sel.removeAllRanges();
    sel.addRange(initRange);

    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
      queueMicrotask(() => {
        p.textContent = '选词了';
        // Async framework leaves selection at stale offset 0 instead of end (3)
        const r = document.createRange();
        r.setStart(p.firstChild as Text, 0);
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      });
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(
        new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: 'insertText',
          data: '了',
        })
      );
      return false;
    }) as unknown as typeof document.execCommand;

    let selChanges = 0;
    const onSelChange = () => {
      selChanges++;
    };
    document.addEventListener('selectionchange', onSelChange);

    try {
      // Same-end edit (diffStart === 2, diffEnd === 2, diffReplacement === '了', targetCaret === 3)
      const ok = EditorAdapter.replaceRange(ce, 0, 2, '选词了', 3);
      expect(ok).toBe(true);
      selChanges = 0;

      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();

      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
        text: '选词了',
        caretOffset: 3,
      });
      expect(selChanges).toBeGreaterThanOrEqual(1);
    } finally {
      document.removeEventListener('selectionchange', onSelChange);
      document.execCommand = origExec;
      ce.removeEventListener('beforeinput', onBeforeInput);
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
    const origAttach = HTMLElement.prototype.attachShadow;
    const attachSpy = vi
      .spyOn(HTMLElement.prototype, 'attachShadow')
      .mockImplementation(function (this: HTMLElement, init: ShadowRootInit) {
        const sr = origAttach.call(this, init);
        capturedShadow = sr;
        return sr;
      });

    try {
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
    } finally {
      attachSpy.mockRestore();
    }
  });

  it('centers CaretIndicator ghost key vertically against tight caret glyph rect to prevent half-leading drop', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.textContent = '苹果';
    document.body.appendChild(ce);

    const sel = window.getSelection()!;
    const r = document.createRange();
    r.setStart(ce.firstChild as Text, 2);
    r.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r);

    const caretRect = {
      x: 50,
      y: 100,
      left: 50,
      top: 100,
      right: 50,
      bottom: 117,
      width: 0,
      height: 17,
      toJSON: () => ({}),
    } as DOMRect;
    const rangeProto = Range.prototype as unknown as { getClientRects?: () => DOMRectList };
    const hadGetClientRects = Object.prototype.hasOwnProperty.call(rangeProto, 'getClientRects');
    const origGetClientRects = rangeProto.getClientRects;
    rangeProto.getClientRects = () => [caretRect] as unknown as DOMRectList;

    const indicator = new CaretIndicator({ pulseDurationMs: 1100 });
    try {
      indicator.showGhostKey(ce, 'u');
      const ghostEl = indicator.getGhostElement()!;

      const ghostRectSpy = vi.spyOn(ghostEl, 'getBoundingClientRect').mockReturnValue({
        x: 51,
        y: 96.5,
        left: 51,
        top: 96.5,
        right: 61,
        bottom: 120.5,
        width: 10,
        height: 24,
        toJSON: () => ({}),
      } as DOMRect);

      indicator.updatePosition(ce);
      expect(ghostEl.style.top).toBe('96.5px');

      ghostRectSpy.mockReturnValue({
        x: 51,
        y: 100,
        left: 51,
        top: 100,
        right: 61,
        bottom: 117,
        width: 10,
        height: 17,
        toJSON: () => ({}),
      } as DOMRect);

      indicator.updatePosition(ce);
      expect(parseFloat(ghostEl.style.top)).toBe(100);
    } finally {
      indicator.destroy();
      if (hadGetClientRects) {
        rangeProto.getClientRects = origGetClientRects;
      } else {
        delete rangeProto.getClientRects;
      }
    }
  });

  it('renders ReselectBar with non-focus-stealing mousedown and context hints', () => {
    let capturedShadow: ShadowRoot | null = null;
    const origAttach = HTMLElement.prototype.attachShadow;
    const attachSpy = vi
      .spyOn(HTMLElement.prototype, 'attachShadow')
      .mockImplementation(function (this: HTMLElement, init: ShadowRootInit) {
        const sr = origAttach.call(this, init);
        capturedShadow = sr;
        return sr;
      });

    try {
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
    } finally {
      attachSpy.mockRestore();
    }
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

  it('never clamps ReselectBar vertically at bottom or top of viewport so center slot stays aligned on rect', () => {
    let capturedShadow: ShadowRoot | null = null;
    const origAttachShadow = HTMLElement.prototype.attachShadow;
    HTMLElement.prototype.attachShadow = function (init: ShadowRootInit): ShadowRoot {
      const sr = origAttachShadow.call(this, init);
      capturedShadow = sr;
      return sr;
    };
    const origInnerHeight = window.innerHeight;
    Object.defineProperty(window, 'innerHeight', {
      configurable: true,
      value: 768,
    });

    try {
      const input = document.createElement('input');
      document.body.appendChild(input);

      const bar = new ReselectBar();
      const makeRect = (top: number, height = 20): DOMRect =>
        ({
          top,
          left: 100,
          width: 20,
          height,
          right: 120,
          bottom: top + height,
          x: 100,
          y: top,
          toJSON: () => ({}),
        }) as DOMRect;

      // Near bottom of viewport: center slot at 740..760 flips drum cleanly above rect.top
      // (top = 740 - barHeight(154) - 4 = 582) instead of clipping below viewport or covering text.
      bar.show({
        element: input,
        segment: makeDecodedSegment(),
        isMultiline: false,
        rect: makeRect(740, 20),
      });
      const barEl = capturedShadow!.querySelector<HTMLElement>('.vi-bar')!;
      expect(bar.getState().placement).toBe('above');
      expect(barEl.style.top).toBe('582px');

      // Near top of viewport: center slot at 10..30 stays below with negative top (-53px)
      // rather than clamping downward onto the edited text.
      bar.updatePosition(makeRect(10, 20));
      expect(bar.getState().placement).toBe('below');
      expect(barEl.style.top).toBe('-53px');

      bar.destroy();
    } finally {
      Object.defineProperty(window, 'innerHeight', {
        configurable: true,
        value: origInnerHeight,
      });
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

  it('prevents "is" -> "isis" double insertion when React 17+ bubble listener on ancestor #root claims beforeinput', () => {
    const root = document.createElement('div');
    root.id = 'root';
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p><br></p>';
    root.appendChild(ce);
    document.body.appendChild(root);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const initRange = document.createRange();
    initRange.setStart(p, 0);
    initRange.collapse(true);
    sel.removeAllRanges();
    sel.addRange(initRange);

    const inputEvents: Event[] = [];
    ce.addEventListener('input', (e) => inputEvents.push(e));

    // Case 1: React 17+ #root bubble listener mutates DOM to "is" and calls preventDefault()
    const onRootBeforeInput = (ev: Event) => {
      ev.preventDefault();
      const newP = document.createElement('p');
      newP.textContent = 'is';
      ce.innerHTML = '';
      ce.appendChild(newP);
      const r = document.createRange();
      r.setStart(newP.firstChild as Text, 2);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    root.addEventListener('beforeinput', onRootBeforeInput, false);

    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(new Event('beforeinput', { bubbles: true, cancelable: true }));
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      expect(EditorAdapter.replaceRange(ce, 0, 0, 'is', 2)).toBe(true);
      expect(ce.textContent).toBe('is');
      expect(inputEvents.length).toBe(0);

      // Case 2: Ancestor calls both preventDefault() and stopPropagation() with async DOM flush
      root.removeEventListener('beforeinput', onRootBeforeInput, false);
      ce.innerHTML = '<p><br></p>';
      const p2 = ce.querySelector('p')!;
      const r2 = document.createRange();
      r2.setStart(p2, 0);
      r2.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r2);

      const onStopProp = (ev: Event) => {
        ev.preventDefault();
        ev.stopPropagation();
      };
      root.addEventListener('beforeinput', onStopProp, false);

      expect(EditorAdapter.replaceRange(ce, 0, 0, 'is', 2)).toBe(true);
      // Must NOT fall back to raw DOM insertion when beforeinput fired and execCommand returned false
      expect(ce.textContent).toBe('');
      expect(inputEvents.length).toBe(0);
      root.removeEventListener('beforeinput', onStopProp, false);
    } finally {
      document.execCommand = origExec;
    }
  });

  it('maps <br> offsets accurately across Shift+Enter newlines and isolates Chrome Line-1 bare text', () => {
    // 1. Caret explicitly after <br><br> (e.g. Shift+Enter twice)
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '测试。<br><br>';
    document.body.appendChild(ce);
    ce.focus();

    const sel = window.getSelection()!;
    const r = document.createRange();
    r.setStart(ce, 3);
    r.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r);

    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
      text: '测试。\n\n',
      caretOffset: 5,
    });
    expect(EditorAdapter.replaceRange(ce, 5, 5, '而', 6)).toBe(true);
    expect(ce.innerHTML).toBe('测试。<br><br>而');
    expect(EditorAdapter.replaceRange(ce, 5, 6, '而且', 7)).toBe(true);
    expect(ce.innerHTML).toBe('测试。<br><br>而且');
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
      text: '测试。\n\n而且',
      caretOffset: 7,
    });

    // 2. Chrome Shift+Enter #1 layout: caret between <br>#1 and trailing placeholder <br>#2
    ce.innerHTML = '测试。<br><br>';
    const rMid = document.createRange();
    rMid.setStart(ce, 2);
    rMid.collapse(true);
    sel.removeAllRanges();
    sel.addRange(rMid);
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
      text: '测试。\n',
      caretOffset: 4,
    });
    expect(EditorAdapter.replaceRange(ce, 4, 4, '而', 5)).toBe(true);
    expect(ce.innerHTML).toBe('测试。<br>而<br>');

    // 3. Chrome Line-1 bare text quirk: <div>line1<div>line2</div></div>
    const ceQuirk = document.createElement('div');
    ceQuirk.setAttribute('contenteditable', 'true');
    ceQuirk.innerHTML = 'line1<div>line2</div>';
    document.body.appendChild(ceQuirk);
    const line1Text = ceQuirk.firstChild as Text;
    const line2Text = ceQuirk.querySelector('div')!.firstChild as Text;

    const rL1 = document.createRange();
    rL1.setStart(line1Text, 5);
    rL1.collapse(true);
    sel.removeAllRanges();
    sel.addRange(rL1);
    expect(EditorAdapter.getTextAndCaret(ceQuirk)).toEqual({
      text: 'line1',
      caretOffset: 5,
    });

    const rL2 = document.createRange();
    rL2.setStart(line2Text, 3);
    rL2.collapse(true);
    sel.removeAllRanges();
    sel.addRange(rL2);
    expect(EditorAdapter.getTextAndCaret(ceQuirk)).toEqual({
      text: 'line2',
      caretOffset: 3,
    });
  });

  it('fixes cross-node / cross-<br> getRangeClientRect boundaries, rect selection, and <br> caret fallback', () => {
    // 1. Cross-span boundary: startOffset at span boundary must bind to start of 2nd span and skip 0-width rect
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<span>测试。</span><span>而</span>';
    document.body.appendChild(ce);
    const spans = ce.querySelectorAll('span');
    const secondText = spans[1].firstChild as Text;

    let capturedStartNode: Node | null = null;
    let capturedStartOffset = -1;
    const rangeProto = Range.prototype as unknown as { getClientRects?: () => DOMRectList };
    const hadGetClientRects = Object.prototype.hasOwnProperty.call(rangeProto, 'getClientRects');
    const origGetClientRects = rangeProto.getClientRects;
    rangeProto.getClientRects = function (this: Range) {
      capturedStartNode = this.startContainer;
      capturedStartOffset = this.startOffset;
      return [
        { left: 0, top: 0, width: 0, height: 20, right: 0, bottom: 20, x: 0, y: 0, toJSON: () => ({}) },
        { left: 120, top: 240, width: 16, height: 20, right: 136, bottom: 260, x: 120, y: 240, toJSON: () => ({}) },
      ] as unknown as DOMRectList;
    };

    try {
      const rect = getRangeClientRect(ce, 3, 4);
      expect(capturedStartNode).toBe(secondText);
      expect(capturedStartOffset).toBe(0);
      expect(rect?.left).toBe(120);
      expect(rect?.top).toBe(240);
      expect(rect?.width).toBe(16);
    } finally {
      if (hadGetClientRects) {
        rangeProto.getClientRects = origGetClientRects;
      } else {
        delete rangeProto.getClientRects;
      }
    }

    // 2. Cross-<br> getRangeClientRect targets '而' after <br><br>
    const ceBr = document.createElement('div');
    ceBr.setAttribute('contenteditable', 'true');
    ceBr.innerHTML = '测试。<br><br>而';
    document.body.appendChild(ceBr);
    const erNode = ceBr.lastChild as Text;
    let brStartNode: Node | null = null;
    rangeProto.getClientRects = function (this: Range) {
      brStartNode = this.startContainer;
      return [
        { left: 50, top: 300, width: 18, height: 22, right: 68, bottom: 322, x: 50, y: 300, toJSON: () => ({}) },
      ] as unknown as DOMRectList;
    };
    try {
      const rectBr = getRangeClientRect(ceBr, 5, 6);
      expect(brStartNode).toBe(erNode);
      expect(rectBr?.top).toBe(300);
    } finally {
      if (hadGetClientRects) {
        rangeProto.getClientRects = origGetClientRects;
      } else {
        delete rangeProto.getClientRects;
      }
    }

    // 3. Collapsed Element-container caret after <br> uses next-line rect instead of Line 1 top-left
    const ceCaret = document.createElement('div');
    ceCaret.setAttribute('contenteditable', 'true');
    const p = document.createElement('p');
    p.style.paddingLeft = '10px';
    p.style.paddingTop = '4px';
    p.innerHTML = 'line1<br><br>';
    ceCaret.appendChild(p);
    document.body.appendChild(ceCaret);

    vi.spyOn(p, 'getBoundingClientRect').mockReturnValue({
      x: 50, y: 100, left: 50, top: 100, right: 350, bottom: 180, width: 300, height: 80, toJSON: () => ({}),
    } as DOMRect);
    const brs = p.querySelectorAll('br');
    vi.spyOn(brs[1], 'getBoundingClientRect').mockReturnValue({
      x: 60, y: 120, left: 60, top: 120, right: 60, bottom: 140, width: 0, height: 20, toJSON: () => ({}),
    } as DOMRect);

    const sel = window.getSelection()!;
    const rCollapsed = document.createRange();
    rCollapsed.setStart(p, 3);
    rCollapsed.collapse(true);
    sel.removeAllRanges();
    sel.addRange(rCollapsed);

    const caretRect = getCaretClientRect(ceCaret);
    expect(caretRect).not.toBeNull();
    expect(caretRect!.left).toBe(60);
    expect(caretRect!.top).toBe(140);
  });

  it('accumulates trackpad wheel deltas smoothly with cooldown, idle decay, direction reversal, deltaMode, and jitter guard', () => {
    let capturedShadow: ShadowRoot | null = null;
    const origAttach = HTMLElement.prototype.attachShadow;
    const attachSpy = vi
      .spyOn(HTMLElement.prototype, 'attachShadow')
      .mockImplementation(function (this: HTMLElement, init: ShadowRootInit) {
        const sr = origAttach.call(this, init);
        capturedShadow = sr;
        return sr;
      });

    const input = document.createElement('input');
    document.body.appendChild(input);

    const steps: number[] = [];
    const bar = new ReselectBar({
      onStep: (delta) => steps.push(delta),
    });

    bar.show({
      element: input,
      segment: makeDecodedSegment({
        alternatives: ['一', '二', '三', '四', '五'],
      }),
      isMultiline: false,
    });

    const barEl = capturedShadow!.querySelector('.vi-bar')!;
    let clock = 1000;
    const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => clock);

    try {
      const fireWheel = (deltaY: number, deltaMode = 0, deltaX = 0) => {
        barEl.dispatchEvent(
          new WheelEvent('wheel', {
            deltaY,
            deltaX,
            deltaMode,
            bubbles: true,
            cancelable: true,
          })
        );
      };

      // Horizontal-only / micro-jitter ignored
      fireWheel(0, 0, 25);
      fireWheel(0.3, 0, 0);
      expect(steps).toEqual([]);

      // Small trackpad deltas accumulate across ticks: 15 + 15 + 15 = 45 >= 40 -> 1 step
      fireWheel(15);
      clock += 16;
      fireWheel(15);
      expect(steps).toEqual([]);
      clock += 16;
      fireWheel(15);
      expect(steps).toEqual([1]);

      // Cooldown < 45ms suppresses immediate inertia spike
      clock += 20;
      fireWheel(50);
      expect(steps).toEqual([1]);
      // Once >= 45ms passes, next tick triggers step (and clears accum)
      clock += 30;
      fireWheel(5);
      expect(steps).toEqual([1, 1]);

      // Discrete 120px wheel click steps ONCE (not multiple times)
      clock += 100;
      fireWheel(120);
      expect(steps).toEqual([1, 1, 1]);

      // 220ms idle decay resets partial accumulation
      clock += 100;
      fireWheel(30);
      clock += 250; // > 220ms resets partial 30px
      fireWheel(15);
      expect(steps).toEqual([1, 1, 1]);

      // Direction reversal resets partial accumulation
      clock += 20;
      fireWheel(-30);
      expect(steps).toEqual([1, 1, 1]);
      clock += 20;
      fireWheel(-15); // -45 <= -40 -> steps -1
      expect(steps).toEqual([1, 1, 1, -1]);

      // deltaMode === 1 (line = 24px) and deltaMode === 2 (page = 240px)
      clock += 100;
      fireWheel(1, 1); // 24px < 40 -> accumulates
      expect(steps).toEqual([1, 1, 1, -1]);
      clock += 20;
      fireWheel(1, 1); // 48px >= 40 -> steps 1
      expect(steps).toEqual([1, 1, 1, -1, 1]);

      clock += 100;
      fireWheel(-1, 2); // -240px -> steps -1
      expect(steps).toEqual([1, 1, 1, -1, 1, -1]);
    } finally {
      attachSpy.mockRestore();
      nowSpy.mockRestore();
      bar.destroy();
    }
  });

  it('Finding #3: reads, highlights, resolves, and replaces bare-text host line when selection is inside sibling <div>', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = 'line1<div>line2</div>';
    document.body.appendChild(ce);
    ce.focus();

    const line2Text = ce.querySelector('div')!.firstChild as Text;
    const sel = window.getSelection()!;
    const r = document.createRange();
    r.setStart(line2Text, 3);
    r.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r);

    // 1. getBlockText targeting bare-text host while selection is in child <div>
    expect(EditorAdapter.getBlockText(ce, ce)).toBe('line1');

    // 2. resolveContentEditableDomRange targeting bare-text host
    const resolved = resolveContentEditableDomRange(ce, 0, 5, ce);
    expect(resolved).not.toBeNull();
    expect(resolved!.toString()).toBe('line1');

    // 3. updateUncertainHighlights targeting bare-text host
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
      EditorAdapter.updateUncertainHighlights(ce, [{ start: 0, end: 5 }], ce);
      const hl = mockMap.get('voidinput-uncertain') as MockHighlight | undefined;
      expect(hl?.ranges.length).toBe(1);
      expect(hl?.ranges[0].toString()).toBe('line1');
    } finally {
      (globalThis as unknown as { CSS?: unknown }).CSS = origCSS;
      (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
    }

    // 4. replaceRange targeting bare-text host while selection stays inside child <div>
    expect(EditorAdapter.replaceRange(ce, 0, 5, 'first', 5, ce)).toBe(true);
    expect(EditorAdapter.getBlockText(ce, ce)).toBe('first');
    expect(ce.querySelector('div')!.textContent).toBe('line2');
    expect(sel.getRangeAt(0).startContainer).toBe(line2Text);
    expect(sel.getRangeAt(0).startOffset).toBe(3);
  });

  it('Finding #6: strips lone sentinel <br> in empty <p><br></p> even when caret is at (p, 1) or (host, 1)', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p><br></p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;

    // Caret at (p, 1) after sentinel <br>
    const rP = document.createRange();
    rP.setStart(p, 1);
    rP.collapse(true);
    sel.removeAllRanges();
    sel.addRange(rP);
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: '', caretOffset: 0 });

    // Caret at (host, 1) after <p>
    const rHost = document.createRange();
    rHost.setStart(ce, 1);
    rHost.collapse(true);
    sel.removeAllRanges();
    sel.addRange(rHost);
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: '', caretOffset: 0 });

    // Rich editor replacing <p><br></p> -> <p>我</p> succeeds with zero synchronousMismatch
    rP.setStart(p, 1);
    rP.collapse(true);
    sel.removeAllRanges();
    sel.addRange(rP);

    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
      p.textContent = '我';
      const nr = document.createRange();
      nr.setStart(p.firstChild as Text, 1);
      nr.collapse(true);
      sel.removeAllRanges();
      sel.addRange(nr);
    };
    ce.addEventListener('beforeinput', onBeforeInput);
    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(
        new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: 'insertText',
          data: '我',
        })
      );
      return false;
    }) as unknown as typeof document.execCommand;
    try {
      expect(EditorAdapter.replaceRange(ce, 0, 0, '我', 1)).toBe(true);
      expect(p.textContent).toBe('我');
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
    }

    // Control: <p><br><br></p> with caret at (p, 2) keeps Shift+Enter newlines
    p.innerHTML = '<br><br>';
    const rDouble = document.createRange();
    rDouble.setStart(p, 2);
    rDouble.collapse(true);
    sel.removeAllRanges();
    sel.addRange(rDouble);
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: '\n\n', caretOffset: 2 });
  });

  it('Finding #7: aborts verifyCaretAfterFlush on pointerdown/keydown/newer replaceRange and skips unnecessary selectionchange', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>这个 错的 有 bug</p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const nr = document.createRange();
      nr.setStart(node, off);
      nr.collapse(true);
      sel.removeAllRanges();
      sel.addRange(nr);
    };
    setCaret(p.firstChild as Text, 11);

    // 1. User clicks (pointerdown) while async rAF verification is pending -> must NOT yank user's moved caret!
    const rafQueue: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });

    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
      // Framework defers DOM update until rAF
    };
    ce.addEventListener('beforeinput', onBeforeInput);
    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(new Event('beforeinput', { bubbles: true, cancelable: true }));
      return false;
    }) as unknown as typeof document.execCommand;

    let selChangeCount = 0;
    const onSelChange = () => {
      selChangeCount++;
    };
    document.addEventListener('selectionchange', onSelChange);

    try {
      expect(EditorAdapter.replaceRange(ce, 0, 11, '这个 code 有 bug', 13)).toBe(true);
      // Microtask runs first -> DOM not yet updated -> schedules rAF
      await Promise.resolve();
      expect(rafQueue.length).toBe(1);

      // Framework updates DOM and user clicks elsewhere (offset 2) before rAF fires
      p.textContent = '这个 code 有 bug';
      setCaret(p.firstChild as Text, 2);
      document.dispatchEvent(new Event('pointerdown', { bubbles: true }));

      selChangeCount = 0;
      rafQueue[0](16);
      // Must NOT pull caret back to 13 or dispatch selectionchange!
      expect(EditorAdapter.getTextAndCaret(ce)?.caretOffset).toBe(2);
      expect(selChangeCount).toBe(0);

      // 1b. User presses keydown while async rAF is pending -> also aborts cleanly
      rafQueue.length = 0;
      p.textContent = '这个 错的 有 bug';
      setCaret(p.firstChild as Text, 11);
      expect(EditorAdapter.replaceRange(ce, 0, 11, '这个 code 有 bug', 13)).toBe(true);
      await Promise.resolve();
      expect(rafQueue.length).toBe(1);
      p.textContent = '这个 code 有 bug';
      setCaret(p.firstChild as Text, 4);
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
      selChangeCount = 0;
      rafQueue[0](32);
      expect(EditorAdapter.getTextAndCaret(ce)?.caretOffset).toBe(4);
      expect(selChangeCount).toBe(0);

      // 1c. Newer replaceRange supersedes prior pending async rAF verification
      rafQueue.length = 0;
      p.textContent = '这个 错的 有 bug';
      setCaret(p.firstChild as Text, 11);
      expect(EditorAdapter.replaceRange(ce, 0, 11, '这个 code 有 bug', 13)).toBe(true);
      await Promise.resolve();
      expect(rafQueue.length).toBe(1);
      p.textContent = '这个 code 有 bug';
      setCaret(p.firstChild as Text, 1);
      expect(EditorAdapter.replaceRange(ce, 1, 1, 'X', 2)).toBe(true);
      p.textContent = '这X个 code 有 bug';
      setCaret(p.firstChild as Text, 2);
      selChangeCount = 0;
      rafQueue[0](48);
      expect(EditorAdapter.getTextAndCaret(ce)?.caretOffset).toBe(2);
      expect(selChangeCount).toBe(0);

      // 2. Out-of-band raw DOM fallback where caret IS already at targetCaret must NOT dispatch extra selectionchange on microtask
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
      p.textContent = '这个 错的 有 bug';
      setCaret(p.firstChild as Text, 11);
      // Make execCommand unavailable so raw DOM fallback runs (applied = false, targetCaret = 7 != end of '这个 code 有 bug')
      document.execCommand = vi.fn(() => false) as unknown as typeof document.execCommand;

      expect(EditorAdapter.replaceRange(ce, 0, 11, '这个 code 有 bug', 7)).toBe(true);
      expect(EditorAdapter.getTextAndCaret(ce)?.caretOffset).toBe(7);

      selChangeCount = 0;
      await Promise.resolve();
      await Promise.resolve();
      expect(selChangeCount).toBe(0);
    } finally {
      document.removeEventListener('selectionchange', onSelChange);
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
      vi.unstubAllGlobals();
    }
  });

  it('cleans up pointerdown/keydown listeners on microtask throw and binds doc.defaultView.requestAnimationFrame', () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>这个 错的 有 bug</p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const nr = document.createRange();
    nr.setStart(p.firstChild as Text, 11);
    nr.collapse(true);
    sel.removeAllRanges();
    sel.addRange(nr);

    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
    };
    ce.addEventListener('beforeinput', onBeforeInput);
    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(new Event('beforeinput', { bubbles: true, cancelable: true }));
      return false;
    }) as unknown as typeof document.execCommand;

    const capturedMicrotasks: VoidFunction[] = [];
    vi.stubGlobal('queueMicrotask', (cb: VoidFunction) => {
      capturedMicrotasks.push(cb);
    });

    const addSpy = vi.spyOn(document, 'addEventListener');
    const removeSpy = vi.spyOn(document, 'removeEventListener');

    const origActiveDesc = Object.getOwnPropertyDescriptor(Document.prototype, 'activeElement');

    try {
      // 1. Verify exception inside verifyCaretAfterFlush cleans up BOTH pointerdown and keydown listeners
      expect(EditorAdapter.replaceRange(ce, 0, 11, '这个 code 有 bug', 13)).toBe(true);
      expect(capturedMicrotasks.length).toBe(1);
      expect(
        addSpy.mock.calls.filter((c) => c[0] === 'pointerdown' || c[0] === 'keydown').length
      ).toBe(2);

      Object.defineProperty(document, 'activeElement', {
        get() {
          throw new Error('simulated DOM error');
        },
        configurable: true,
      });

      expect(() => capturedMicrotasks[0]()).toThrow('simulated DOM error');
      expect(
        removeSpy.mock.calls.filter((c) => c[0] === 'pointerdown' || c[0] === 'keydown').length
      ).toBe(2);

      // Restore activeElement
      delete (document as unknown as Record<string, unknown>).activeElement;
      if (origActiveDesc) {
        Object.defineProperty(document, 'activeElement', origActiveDesc);
      }

      // 2. Verify cross-document doc.defaultView.requestAnimationFrame binding & cleanup
      const iframe = document.createElement('iframe');
      document.body.appendChild(iframe);
      const iframeDoc = iframe.contentDocument!;
      const iframeWin = iframe.contentWindow! as Window & typeof globalThis;
      const iframeCe = iframeDoc.createElement('div');
      iframeCe.setAttribute('contenteditable', 'true');
      iframeCe.innerHTML = '<p>这个 错的 有 bug</p>';
      iframeDoc.body.appendChild(iframeCe);
      iframeCe.focus();
      const iframeP = iframeCe.querySelector('p')!;
      const iframeSel = iframeDoc.getSelection()!;
      const iframeRange = iframeDoc.createRange();
      iframeRange.setStart(iframeP.firstChild as Text, 11);
      iframeRange.collapse(true);
      iframeSel.removeAllRanges();
      iframeSel.addRange(iframeRange);

      const iframeBeforeInput = (ev: Event) => {
        ev.preventDefault();
      };
      iframeCe.addEventListener('beforeinput', iframeBeforeInput);
      iframeDoc.execCommand = vi.fn(() => {
        iframeCe.dispatchEvent(new Event('beforeinput', { bubbles: true, cancelable: true }));
        return false;
      }) as unknown as typeof document.execCommand;

      const iframeRafQueue: FrameRequestCallback[] = [];
      const parentRafSpy = vi.fn();
      vi.stubGlobal('requestAnimationFrame', parentRafSpy);
      iframeWin.requestAnimationFrame = vi.fn(function (
        this: unknown,
        cb: FrameRequestCallback
      ) {
        expect(this).toBe(iframeWin);
        iframeRafQueue.push(cb);
        return iframeRafQueue.length;
      });
      const iframeRemoveSpy = vi.spyOn(iframeDoc, 'removeEventListener');

      try {
        capturedMicrotasks.length = 0;
        expect(EditorAdapter.replaceRange(iframeCe, 0, 11, '这个 code 有 bug', 13)).toBe(true);
        expect(capturedMicrotasks.length).toBe(1);
        capturedMicrotasks[0]();
        expect(iframeWin.requestAnimationFrame).toHaveBeenCalledTimes(1);
        expect(parentRafSpy).not.toHaveBeenCalled();
        expect(iframeRafQueue.length).toBe(1);
        // Listeners stay attached until rAF finishes, then clean up when rAF callback runs
        expect(
          iframeRemoveSpy.mock.calls.filter((c) => c[0] === 'pointerdown' || c[0] === 'keydown')
            .length
        ).toBe(0);
        iframeRafQueue[0](16);
        expect(
          iframeRemoveSpy.mock.calls.filter((c) => c[0] === 'pointerdown' || c[0] === 'keydown')
            .length
        ).toBe(2);
      } finally {
        iframeRemoveSpy.mockRestore();
        iframeCe.removeEventListener('beforeinput', iframeBeforeInput);
        iframe.remove();
      }
    } finally {
      delete (document as unknown as Record<string, unknown>).activeElement;
      if (origActiveDesc) {
        Object.defineProperty(document, 'activeElement', origActiveDesc);
      }
      addSpy.mockRestore();
      removeSpy.mockRestore();
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
      vi.unstubAllGlobals();
    }
  });
});

describe('Batch 3 (v0.3.4): Chrome Lexical beforeinput-first & defense-in-depth', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
  });

  function installChromeAccurateLexicalEditor(
    ce: HTMLElement,
    mode: 'sync' | 'async'
  ) {
    let lexicalModel = '';
    let isDirty = false;
    let execCommandCalls = 0;

    const getP = (): HTMLParagraphElement => {
      let p = ce.querySelector('p');
      if (!p) {
        p = document.createElement('p');
        p.innerHTML = '<br>';
        ce.appendChild(p);
      }
      return p;
    };

    const syncDomToModel = (caretOffset: number) => {
      const prevP = ce.querySelector('p');
      const newP = document.createElement('p');
      if (lexicalModel.length === 0) {
        newP.innerHTML = '<br>';
      } else {
        newP.textContent = lexicalModel;
      }
      if (prevP) {
        ce.replaceChild(newP, prevP);
      } else {
        ce.innerHTML = '';
        ce.appendChild(newP);
      }
      const sel = window.getSelection()!;
      const r = document.createRange();
      if (newP.firstChild && newP.firstChild.nodeType === 3) {
        const clamped = Math.max(0, Math.min(caretOffset, lexicalModel.length));
        r.setStart(newP.firstChild, clamped);
      } else {
        r.setStart(newP, 0);
      }
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
      isDirty = false;
    };

    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') {
        return;
      }
      ev.preventDefault();

      // Determine target offsets via StaticRange targetRanges or Selection
      let start = lexicalModel.length;
      let end = lexicalModel.length;
      const trs = typeof ie.getTargetRanges === 'function' ? ie.getTargetRanges() : [];
      if (trs.length > 0) {
        const tr = trs[0];
        start = tr.startContainer.nodeType === 3 ? tr.startOffset : 0;
        end = tr.endContainer.nodeType === 3 ? tr.endOffset : lexicalModel.length;
      } else {
        const sel = window.getSelection();
        if (sel && sel.rangeCount > 0) {
          const r = sel.getRangeAt(0);
          start = r.startContainer.nodeType === 3 ? r.startOffset : 0;
          end = r.endContainer.nodeType === 3 ? r.endOffset : lexicalModel.length;
        }
      }

      const applyModel = () => {
        if (ie.inputType === 'deleteContentBackward') {
          if (start === end && start > 0) {
            lexicalModel = lexicalModel.slice(0, start - 1) + lexicalModel.slice(end);
            syncDomToModel(start - 1);
          } else {
            lexicalModel = lexicalModel.slice(0, start) + lexicalModel.slice(end);
            syncDomToModel(start);
          }
        } else {
          const text = ie.data ?? '';
          lexicalModel = lexicalModel.slice(0, start) + text + lexicalModel.slice(end);
          syncDomToModel(start + text.length);
        }
      };

      if (mode === 'sync') {
        applyModel();
      } else {
        queueMicrotask(applyModel);
      }
    };

    // Lexical's real onInput handler: skips data == null (deleteContentBackward leaves model stale!),
    // strips Chrome's unkeyed Text node via $flushMutations(), and doubles if isDirty && textLength > 1!
    const onInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.data == null) {
        // $flushMutations still strips unkeyed nodes even if data == null
        const p = getP();
        if (lexicalModel === '') {
          p.innerHTML = '<br>';
        } else {
          p.textContent = lexicalModel;
        }
        return;
      }
      const p = getP();
      isDirty = true;
      // $flushMutations strips unkeyed Chrome Text node synchronously
      if (lexicalModel === '') {
        p.innerHTML = '<br>';
      } else {
        p.textContent = lexicalModel;
      }
      // Lexical's $shouldPreventDefaultAndInsertText(isDirty && textLength > 1) doubles 2+ char edits
      if (isDirty && ie.data.length > 1) {
        lexicalModel += ie.data;
        queueMicrotask(() => syncDomToModel(lexicalModel.length));
      } else {
        lexicalModel += ie.data;
        queueMicrotask(() => syncDomToModel(lexicalModel.length));
      }
    };

    ce.addEventListener('beforeinput', onBeforeInput);
    ce.addEventListener('input', onInput);

    // Chrome's real doc.execCommand behavior: mutates DOM and fires synchronous `input` with NO `beforeinput`!
    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      execCommandCalls++;
      const p = getP();
      const sel = window.getSelection()!;
      if (cmd === 'insertText' && typeof val === 'string') {
        p.innerHTML = '';
        const tn = document.createTextNode(val);
        p.appendChild(tn);
        const r = document.createRange();
        r.setStart(tn, val.length);
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
        ce.dispatchEvent(
          new InputEvent('input', {
            bubbles: true,
            cancelable: false,
            inputType: 'insertText',
            data: val,
          })
        );
        return true;
      }
      if (cmd === 'delete') {
        p.innerHTML = '<br>';
        const r = document.createRange();
        r.setStart(p, 0);
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
        ce.dispatchEvent(
          new InputEvent('input', {
            bubbles: true,
            cancelable: false,
            inputType: 'deleteContentBackward',
          })
        );
        return true;
      }
      return false;
    }) as unknown as typeof document.execCommand;

    const resetTo = (text: string) => {
      lexicalModel = text;
      syncDomToModel(text.length);
    };

    return {
      getModel: () => lexicalModel,
      getExecCommandCalls: () => execCommandCalls,
      resetTo,
      cleanup: () => {
        ce.removeEventListener('beforeinput', onBeforeInput);
        ce.removeEventListener('input', onInput);
        document.execCommand = origExec;
      },
    };
  }

  it('prevents sentence-start 2+ char doubling (is/at/as/af/GC) and syncs delete-to-empty model in Chrome-accurate Meta Lexical (sync & async)', async () => {
    for (const mode of ['sync', 'async'] as const) {
      const ce = document.createElement('div');
      ce.setAttribute('contenteditable', 'true');
      ce.innerHTML = '<p><br></p>';
      document.body.appendChild(ce);
      ce.focus();

      const sel = window.getSelection()!;
      const pInit = ce.querySelector('p')!;
      const rInit = document.createRange();
      rInit.setStart(pInit, 0);
      rInit.collapse(true);
      sel.removeAllRanges();
      sel.addRange(rInit);

      const lex = installChromeAccurateLexicalEditor(ce, mode);
      try {
        for (const word of ['is', 'at', 'as', 'af', 'GC']) {
          lex.resetTo('');
          let settled = false;
          const ok = EditorAdapter.replaceRange(ce, 0, 0, word, word.length, null, () => {
            settled = true;
          });
          expect(ok).toBe(true);
          if (mode === 'async') {
            await Promise.resolve();
            await Promise.resolve();
            expect(settled).toBe(true);
          }
          expect(lex.getModel()).toBe(word);
          expect(ce.textContent).toBe(word);
          expect(lex.getExecCommandCalls()).toBe(0);
          expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
            text: word,
            caretOffset: word.length,
          });
        }

        // Delete-to-empty on last char ('我' -> '') must sync Lexical model to '' via beforeinput deleteContentBackward
        lex.resetTo('我');
        let deleteSettled = false;
        const delOk = EditorAdapter.replaceRange(ce, 0, 1, '', 0, null, () => {
          deleteSettled = true;
        });
        expect(delOk).toBe(true);
        if (mode === 'async') {
          await Promise.resolve();
          await Promise.resolve();
          expect(deleteSettled).toBe(true);
        }
        expect(lex.getModel()).toBe('');
        expect(ce.querySelector('p')!.innerHTML).toBe('<br>');
        expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
          text: '',
          caretOffset: 0,
        });
        expect(lex.getExecCommandCalls()).toBe(0);
      } finally {
        lex.cleanup();
        ce.remove();
      }
    }
  });

  it('defense-in-depth: suppresses raw fallback and 2nd input event when execCommand input triggers async DOM stripping', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p><br></p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const r0 = document.createRange();
    r0.setStart(p, 0);
    r0.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r0);

    const inputPayloads: Array<string | null> = [];
    // Framework ignores `beforeinput` completely and only reacts to `execCommand`'s `input` event
    // by stripping Chrome's unkeyed Text node synchronously ($flushMutations) and scheduling microtask commit.
    const onInput = (ev: Event) => {
      const ie = ev as InputEvent;
      inputPayloads.push(ie.data ?? null);
      p.innerHTML = '<br>';
      const r = document.createRange();
      r.setStart(p, 0);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
      queueMicrotask(() => {
        p.textContent = 'is';
        const nr = document.createRange();
        nr.setStart(p.firstChild as Text, 2);
        nr.collapse(true);
        sel.removeAllRanges();
        sel.addRange(nr);
      });
    };
    ce.addEventListener('input', onInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      if (cmd === 'insertText' && typeof val === 'string') {
        p.innerHTML = '';
        p.appendChild(document.createTextNode(val));
        ce.dispatchEvent(
          new InputEvent('input', {
            bubbles: true,
            cancelable: false,
            inputType: 'insertText',
            data: val,
          })
        );
        return true;
      }
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      let settled = false;
      const ok = EditorAdapter.replaceRange(ce, 0, 0, 'is', 2, p, () => {
        settled = true;
      });
      expect(ok).toBe(true);
      // Synchronously claimed via `inputFired && domUnchanged`: NO raw DOM fallback and NO 2nd input event!
      expect(inputPayloads).toEqual(['is']);
      expect(p.innerHTML).toBe('<br>');
      expect(EditorAdapter.isAsyncFlushPending(ce)).toBe(true);

      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();

      expect(p.textContent).toBe('is');
      expect(inputPayloads).toEqual(['is']);
      expect(settled).toBe(true);
      expect(EditorAdapter.isAsyncFlushPending(ce)).toBe(false);
      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: 'is', caretOffset: 2 });
    } finally {
      ce.removeEventListener('input', onInput);
      document.execCommand = origExec;
    }
  });
});

describe('Async contenteditable framework microtask & off-caret replacement safety', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
  });

  it('tracks uncommitted framework microtasks across 1-char execCommand edits and overlapping calls without premature clear', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>价格 comment</p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    setCaret(p.firstChild as Text, 10);

    let pendingCommitCount = 0;
    const onInput = () => {
      pendingCommitCount++;
      queueMicrotask(() => {
        pendingCommitCount--;
      });
    };
    ce.addEventListener('input', onInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      if (cmd === 'insertText' && typeof val === 'string' && sel.rangeCount > 0) {
        const r = sel.getRangeAt(0);
        r.deleteContents();
        const tn = document.createTextNode(val);
        r.insertNode(tn);
        const nr = document.createRange();
        nr.setStart(tn, val.length);
        nr.collapse(true);
        sel.removeAllRanges();
        sel.addRange(nr);
        ce.dispatchEvent(
          new InputEvent('input', {
            bubbles: true,
            cancelable: false,
            inputType: 'insertText',
            data: val,
          })
        );
        return true;
      }
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      // 1-char Step 2 execCommand updates DOM synchronously (isAsyncFlushPending === false)
      // while leaving an uncommitted framework microtask pending!
      expect(EditorAdapter.replaceRange(ce, 10, 10, ' ', 11, p)).toBe(true);
      expect(pendingCommitCount).toBe(1);
      expect(EditorAdapter.isAsyncFlushPending(ce)).toBe(false);
      expect(EditorAdapter.isFrameworkMicrotaskPending(ce)).toBe(true);

      // A no-op replaceRange in the same tick must NOT prematurely clear the pending token
      expect(EditorAdapter.replaceRange(ce, 11, 11, '', 11, p)).toBe(true);
      expect(EditorAdapter.isFrameworkMicrotaskPending(ce)).toBe(true);

      // Wait for microtask checkpoint to drain (FIFO after framework commit)
      await Promise.resolve();
      await Promise.resolve();
      expect(pendingCommitCount).toBe(0);
      expect(EditorAdapter.isFrameworkMicrotaskPending(ce)).toBe(false);

      // Overlapping framework edits with stubbed queueMicrotask verify monotonic token isolation
      const microQueue: VoidFunction[] = [];
      vi.stubGlobal('queueMicrotask', (cb: VoidFunction) => {
        microQueue.push(cb);
      });
      try {
        expect(EditorAdapter.replaceRange(ce, 11, 11, '吧', 12, p)).toBe(true);
        expect(EditorAdapter.isFrameworkMicrotaskPending(ce)).toBe(true);
        expect(microQueue.length).toBe(2); // framework onInput + adapter clear

        // Second overlapping edit before first edit's microtask clears
        expect(EditorAdapter.replaceRange(ce, 12, 12, '!', 13, p)).toBe(true);
        expect(EditorAdapter.isFrameworkMicrotaskPending(ce)).toBe(true);
        expect(microQueue.length).toBe(4);

        // Drain ONLY first edit's microtasks -> token 2 must still stay pending!
        microQueue[0]();
        microQueue[1]();
        expect(pendingCommitCount).toBe(1);
        expect(EditorAdapter.isFrameworkMicrotaskPending(ce)).toBe(true);

        // Drain second edit's microtasks -> now both framework and adapter are settled
        microQueue[2]();
        microQueue[3]();
        expect(pendingCommitCount).toBe(0);
        expect(EditorAdapter.isFrameworkMicrotaskPending(ce)).toBe(false);
      } finally {
        vi.unstubAllGlobals();
      }
    } finally {
      ce.removeEventListener('input', onInput);
      document.execCommand = origExec;
    }
  });

  it('queues same-tick second replaceRange while asyncFrameworkPending DOM has not flushed yet', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>价格 comment </p>';
    document.body.appendChild(ce);
    ce.focus();

    let model = '价格 comment ';
    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    setCaret(p.firstChild as Text, 11);

    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      ev.preventDefault();
      if (sel.rangeCount === 0) return;
      const r = sel.getRangeAt(0);
      const units = p.firstChild as Text;
      const start = r.startContainer === units ? r.startOffset : 0;
      const end = r.endContainer === units ? r.endOffset : model.length;
      const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
      queueMicrotask(() => {
        model = model.slice(0, start) + data + model.slice(end);
        p.textContent = model;
        setCaret(p.firstChild as Text, Math.min(start + data.length, model.length));
      });
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      ce.dispatchEvent(
        new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: cmd === 'delete' ? 'deleteContentBackward' : 'insertText',
          data: cmd === 'delete' ? '' : (val ?? ''),
        })
      );
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      // Same-tick double edits: off-caret patch [0, 2) -> "加个" followed immediately by [11, 11) -> "吧"
      expect(EditorAdapter.replaceRange(ce, 0, 2, '加个', 11, p)).toBe(true);
      expect(EditorAdapter.isAsyncFlushPending(ce)).toBe(true);
      expect(EditorAdapter.replaceRange(ce, 11, 11, '吧', 12, p)).toBe(true);

      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();

      expect(model).toBe('加个 comment 吧');
      expect(p.textContent).toBe('加个 comment 吧');
      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
        text: '加个 comment 吧',
        caretOffset: 12,
      });

      // Non-looping bound when a rAF-only framework does not flush on microtask
      const rafQueue: FrameRequestCallback[] = [];
      vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
        rafQueue.push(cb);
        return rafQueue.length;
      });
      ce.removeEventListener('beforeinput', onBeforeInput);
      let rafBeforeInputCount = 0;
      const onRafBeforeInput = (ev: Event) => {
        rafBeforeInputCount++;
        ev.preventDefault();
      };
      ce.addEventListener('beforeinput', onRafBeforeInput);

      try {
        expect(EditorAdapter.replaceRange(ce, 0, 2, '这个', 12, p)).toBe(true);
        expect(EditorAdapter.replaceRange(ce, 12, 12, '!', 13, p)).toBe(true);
        await Promise.resolve();
        await Promise.resolve();
        await Promise.resolve();
        // Should NOT spin in an infinite microtask loop while waiting for setTimeout(0)/rAF
        expect(rafBeforeInputCount).toBe(1);

        // Drain macrotask + rAF ticks -> bounded retry executes once and stops
        await new Promise((r) => setTimeout(r, 10));
        for (let i = 0; i < 6 && rafQueue.length > 0; i++) {
          const cb = rafQueue.shift()!;
          cb(16 * (i + 1));
          await Promise.resolve();
        }
        expect(rafBeforeInputCount).toBe(2);
      } finally {
        ce.removeEventListener('beforeinput', onRafBeforeInput);
        vi.unstubAllGlobals();
      }
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
    }
  });

  it('self-heals external pending-update misplaced insertion at most once and aborts if user edited in between', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>价格 comment 吧</p>';
    document.body.appendChild(ce);
    ce.focus();

    const p = ce.querySelector('p')!;
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    setCaret(p.firstChild as Text, 12);

    let mode: 'once' | 'always' = 'once';
    let externalPending = true;
    let beforeInputCount = 0;

    const onBeforeInput = (ev: Event) => {
      beforeInputCount++;
      const ie = ev as InputEvent;
      ev.preventDefault();
      const tn = p.firstChild as Text;
      const r = sel.getRangeAt(0);
      const start = r.startContainer === tn ? r.startOffset : 0;
      const end = r.endContainer === tn ? r.endOffset : tn.length;
      const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
      const curText = p.textContent ?? '';

      if (externalPending || mode === 'always') {
        externalPending = false;
        // Simulate external uncommitted framework state inserting at stale caret (end) without deleting [0, 2)
        queueMicrotask(() => {
          const next = curText + data;
          p.textContent = next;
          setCaret(p.firstChild as Text, next.length);
        });
        return;
      }

      queueMicrotask(() => {
        const next = curText.slice(0, start) + data + curText.slice(end);
        p.textContent = next;
        setCaret(p.firstChild as Text, Math.min(start + data.length, next.length));
      });
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      ce.dispatchEvent(
        new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: cmd === 'delete' ? 'deleteContentBackward' : 'insertText',
          data: cmd === 'delete' ? '' : (val ?? ''),
        })
      );
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      // 1. Misplaced insertion ("价格 comment 吧加个") self-heals to "加个 comment 吧"
      expect(EditorAdapter.replaceRange(ce, 0, 12, '加个 comment 吧', 12, p)).toBe(true);
      for (let i = 0; i < 8; i++) await Promise.resolve();
      expect(p.textContent).toBe('加个 comment 吧');
      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({
        text: '加个 comment 吧',
        caretOffset: 12,
      });

      // 2. Strict single-retry guard (zero loops even when retry still misplaces)
      mode = 'always';
      beforeInputCount = 0;
      p.textContent = '价格 comment 吧';
      setCaret(p.firstChild as Text, 12);
      expect(EditorAdapter.replaceRange(ce, 0, 2, '加个', 12, p)).toBe(true);
      for (let i = 0; i < 10; i++) await Promise.resolve();
      expect(beforeInputCount).toBeLessThanOrEqual(3);

      // 3. User keydown in between aborts self-heal
      mode = 'once';
      externalPending = true;
      p.textContent = '价格 comment 吧';
      setCaret(p.firstChild as Text, 12);
      expect(EditorAdapter.replaceRange(ce, 0, 2, '加个', 12, p)).toBe(true);
      // User interacts before microtasks finish
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'a', bubbles: true }));
      for (let i = 0; i < 8; i++) await Promise.resolve();
      // Misplaced commit from initial dispatch stays untouched without self-heal overriding user edit
      expect(p.textContent).toBe('价格 comment 吧加个');
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
    }
  });

  it('defers restoring selection to external target block until after async framework commit settles', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>价格 comment </p><p><br></p>';
    document.body.appendChild(ce);
    ce.focus();

    const [p1, p2] = Array.from(ce.querySelectorAll('p'));
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    setCaret(p2, 0);

    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      ev.preventDefault();
      const tn = p1.firstChild as Text;
      const r = sel.getRangeAt(0);
      const start = r.startContainer === tn ? r.startOffset : 0;
      const end = r.endContainer === tn ? r.endOffset : tn.length;
      const data = ie.data ?? '';
      queueMicrotask(() => {
        const cur = p1.textContent ?? '';
        p1.textContent = cur.slice(0, start) + data + cur.slice(end);
        // Simulate Meta Lexical commit yanking DOM selection to the mutated block (<p1>)!
        setCaret(p1.firstChild as Text, start + data.length);
      });
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn((_cmd: string, _ui?: boolean, val?: string) => {
      ce.dispatchEvent(
        new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: 'insertText',
          data: val ?? '',
        })
      );
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      let settled = false;
      expect(
        EditorAdapter.replaceRange(ce, 0, 11, '加个 comment ', 11, p1, () => {
          settled = true;
        })
      ).toBe(true);
      // Must NOT restore selection to <p2> synchronously while <p1> async commit is pending
      expect(EditorAdapter.isAsyncFlushPending(ce)).toBe(true);
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p1);
      expect(settled).toBe(false);

      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();

      expect(p1.textContent).toBe('加个 comment ');
      expect(settled).toBe(true);
      expect(EditorAdapter.isAsyncFlushPending(ce)).toBe(false);
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p2);
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
    }
  });

  it('restores savedOutsideRange on keydown before rAF settle and skips restore on pointerdown', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>价格 comment </p><p><br></p>';
    document.body.appendChild(ce);
    ce.focus();

    const [p1, p2] = Array.from(ce.querySelectorAll('p'));
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };

    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(
        new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: 'insertText',
          data: '加个',
        })
      );
      return false;
    }) as unknown as typeof document.execCommand;

    const rafQueue: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });

    try {
      // 1. Cross-paragraph <p1> patch while caret is in <p2>; beforeinput prevented & DOM still unmutated -> enters rAF wait
      setCaret(p2, 0);
      expect(EditorAdapter.replaceRange(ce, 0, 2, '加个', 11, p1)).toBe(true);
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p1);
      await Promise.resolve();
      expect(rafQueue.length).toBe(1);

      // User presses a key BEFORE rAF fires -> capture keydown must restore <p2> so <p2> gets the keystroke!
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'a', bubbles: true }));
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p2);
      expect(EditorAdapter.isAsyncFlushPending(ce)).toBe(false);

      // Stale rAF callback running afterwards must NOT override caret
      setCaret(p2, 0);
      rafQueue[0](16);
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p2);

      // 2. pointerdown before rAF does NOT restore old savedOutsideRange (user clicked a new location)
      rafQueue.length = 0;
      setCaret(p2, 0);
      expect(EditorAdapter.replaceRange(ce, 0, 2, '加个', 11, p1)).toBe(true);
      await Promise.resolve();
      expect(rafQueue.length).toBe(1);
      setCaret(p1.firstChild as Text, 1);
      document.dispatchEvent(new Event('pointerdown', { bubbles: true }));
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p1);
      expect(EditorAdapter.getTextAndCaret(ce)?.caretOffset).toBe(1);
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
      vi.unstubAllGlobals();
    }
  });

  it('ignores stale onKeyDown outside-restore when a newer edit bumps hostEditGen before rAF fires', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>价格 comment </p><p>第二段</p><p><br></p>';
    document.body.appendChild(ce);
    ce.focus();

    const [p1, p2, p3] = Array.from(ce.querySelectorAll('p'));
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };

    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      ce.dispatchEvent(
        new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: 'insertText',
          data: '加个',
        })
      );
      return false;
    }) as unknown as typeof document.execCommand;

    const rafQueue: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });

    try {
      // 1. First cross-paragraph edit targets <p1> while caret is in <p2> -> enters rAF wait with stale onKeyDown
      setCaret(p2.firstChild as Text, 1);
      expect(EditorAdapter.replaceRange(ce, 0, 2, '加个', 11, p1)).toBe(true);
      await Promise.resolve();
      expect(rafQueue.length).toBe(1);

      // 2. Before rAF fires, a newer edit occurs in <p3> (bumping hostEditGen)
      setCaret(p3, 0);
      expect(EditorAdapter.replaceRange(ce, 0, 0, '新', 1, p3)).toBe(true);
      await Promise.resolve();
      await Promise.resolve();
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p3);

      // 3. Keydown arrives: stale onKeyDown from edit 1 must NOT clobber <p3> caret back to <p2>
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'a', bubbles: true }));
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p3);
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
      vi.unstubAllGlobals();
    }
  });

  it('detects and atomically deletes/replaces selections across backward inputs, cross-node contentEditable, and multi-block selections', () => {
    const ta = document.createElement('textarea');
    ta.value = 'hello world!';
    document.body.appendChild(ta);
    ta.focus();
    ta.setSelectionRange(6, 11, 'backward');
    expect(EditorAdapter.hasSelection(ta)).toBe(true);
    expect(EditorAdapter.getSelectionInfo(ta)).toMatchObject({
      kind: 'input',
      isCollapsed: false,
      start: 6,
      end: 11,
    });
    expect(EditorAdapter.deleteSelection(ta)).toBe(true);
    expect(ta.value).toBe('hello !');
    expect(ta.selectionStart).toBe(6);
    expect(EditorAdapter.hasSelection(ta)).toBe(false);
    ta.remove();

    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>alpha</p><p>beta</p><p>gamma</p>';
    document.body.appendChild(ce);
    ce.focus();
    const [p1, , p3] = Array.from(ce.querySelectorAll('p'));
    const sel = window.getSelection()!;
    const r = document.createRange();
    r.setStart(p1.firstChild as Text, 2);
    r.setEnd(p3.firstChild as Text, 3);
    sel.removeAllRanges();
    sel.addRange(r);
    expect(EditorAdapter.hasSelection(ce)).toBe(true);
    expect(EditorAdapter.getSelectionInfo(ce)).toMatchObject({
      kind: 'contenteditable',
      isCollapsed: false,
      multiBlock: true,
      start: 2,
      endInEndBlock: 3,
    });
    expect(EditorAdapter.replaceSelection(ce, 'X')).toBe(true);
    expect(ce.textContent).toBe('alXma');
    expect(EditorAdapter.hasSelection(ce)).toBe(false);
    expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: 'alXma', caretOffset: 3 });
    ce.remove();
  });

  it('preserves leading empty <p> when startBlock === host and merges nested <ul>/<li> and wrapped <div>/<p> blocks in raw DOM fallback', () => {
    // 1. Leading <p></p> before direct-child text in host must NOT be removed
    const ce1 = document.createElement('div');
    ce1.setAttribute('contenteditable', 'true');
    ce1.innerHTML = '<p></p>hello<p>mid</p><p>world</p>';
    document.body.appendChild(ce1);
    ce1.focus();

    const sel = window.getSelection()!;
    const helloNode = Array.from(ce1.childNodes).find((n) => n.nodeType === 3) as Text;
    const pWorld = ce1.querySelectorAll('p')[2];
    const r1 = document.createRange();
    r1.setStart(helloNode, 2);
    r1.setEnd(pWorld.firstChild as Text, 3);
    sel.removeAllRanges();
    sel.addRange(r1);

    expect(EditorAdapter.replaceSelection(ce1, 'X')).toBe(true);
    expect(ce1.querySelectorAll('p').length).toBe(1);
    expect(ce1.firstElementChild?.tagName).toBe('P');
    expect(ce1.textContent).toBe('heXld');
    ce1.remove();

    // 2. Nested <ul><li>alpha</li><li>beta</li></ul> merges <li> cleanly
    const ce2 = document.createElement('div');
    ce2.setAttribute('contenteditable', 'true');
    ce2.innerHTML = '<ul><li>alpha</li><li>mid</li><li>beta</li></ul>';
    document.body.appendChild(ce2);
    ce2.focus();

    const [li1, , li3] = Array.from(ce2.querySelectorAll('li'));
    const r2 = document.createRange();
    r2.setStart(li1.firstChild as Text, 2);
    r2.setEnd(li3.firstChild as Text, 2);
    sel.removeAllRanges();
    sel.addRange(r2);

    expect(EditorAdapter.replaceSelection(ce2, 'X')).toBe(true);
    expect(ce2.querySelectorAll('li').length).toBe(1);
    expect(ce2.querySelector('li')?.textContent).toBe('alXta');
    ce2.remove();

    // 3. Wrapped <div><p>alpha</p></div><div><p>beta</p></div> merges <p> and cleans empty wrapper
    const ce3 = document.createElement('div');
    ce3.setAttribute('contenteditable', 'true');
    ce3.innerHTML = '<div><p>alpha</p></div><div><p>beta</p></div>';
    document.body.appendChild(ce3);
    ce3.focus();

    const [wp1, wp2] = Array.from(ce3.querySelectorAll('p'));
    const r3 = document.createRange();
    r3.setStart(wp1.firstChild as Text, 2);
    r3.setEnd(wp2.firstChild as Text, 2);
    sel.removeAllRanges();
    sel.addRange(r3);

    expect(EditorAdapter.replaceSelection(ce3, 'X')).toBe(true);
    expect(ce3.children.length).toBe(1);
    expect(ce3.querySelector('p')?.textContent).toBe('alXta');
    ce3.remove();
  });

  it('detects boundary-only multi-block async merge flush via endBlock.isConnected === false even when host.textContent is unchanged', async () => {
    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = '<p>Hello</p><p>World</p>';
    document.body.appendChild(ce);
    ce.focus();

    const [p1, p2] = Array.from(ce.querySelectorAll('p'));
    const sel = window.getSelection()!;
    const r = document.createRange();
    r.setStart(p1.firstChild as Text, 5);
    r.setEnd(p2.firstChild as Text, 0);
    sel.removeAllRanges();
    sel.addRange(r);

    let pendingMerge = false;
    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType === 'deleteContentBackward') {
        ev.preventDefault();
        pendingMerge = true;
      }
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    try {
      // 1. Delete boundary selection [p1:5 .. p2:0] asynchronously -> host.textContent stays "HelloWorld"!
      expect(EditorAdapter.deleteSelection(ce)).toBe(true);
      expect(pendingMerge).toBe(true);
      expect(EditorAdapter.isAsyncFlushPending(ce)).toBe(true);
      expect(EditorAdapter.getPendingAsyncFlush(ce)?.endBlock).toBe(p2);

      // 2. Async framework merges <p>Hello</p><p>World</p> -> <p>HelloWorld</p> (detaching p2 while host.textContent stays "HelloWorld")
      p1.textContent = 'HelloWorld';
      p2.remove();
      const mergedCaret = document.createRange();
      mergedCaret.setStart(p1.firstChild as Text, 5);
      mergedCaret.collapse(true);
      sel.removeAllRanges();
      sel.addRange(mergedCaret);

      // 3. Queued edit at offset 5 must NOT see domStillUnflushed === true (because endBlock.isConnected is false),
      //    so it applies directly onto merged <p>HelloWorld</p> without deferring or losing text!
      expect(EditorAdapter.replaceRange(ce, 5, 5, '!', 6, p1)).toBe(true);
      expect(p1.textContent).toBe('Hello!World');
      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: 'Hello!World', caretOffset: 6 });
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
      ce.remove();
    }
  });
});

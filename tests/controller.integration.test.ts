// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { buildOpenJevRequest } from '../src/ai/openjev';
import { resetStatisticalBigramScales, setStatisticalBigramScales } from '../src/core/bigram';
import { VoidInputController } from '../src/content/controller';
import { EditorAdapter } from '../src/content/editor-adapter';
import { ReselectBar } from '../src/content/reselect-bar';
import { DEFAULT_SETTINGS } from '../src/shared/constants';
import type { LexiconData, RescoreRequest } from '../src/shared/types';

function loadTestLexicon(): LexiconData {
  return lexiconJson as unknown as LexiconData;
}

function fireKey(target: HTMLElement, key: string, opts: Partial<KeyboardEventInit> = {}): KeyboardEvent {
  const ev = new KeyboardEvent('keydown', {
    key,
    bubbles: true,
    cancelable: true,
    ...opts,
  });
  target.dispatchEvent(ev);
  target.dispatchEvent(
    new KeyboardEvent('keyup', {
      key,
      bubbles: true,
      cancelable: true,
      ...opts,
    })
  );
  return ev;
}

function typeString(target: HTMLElement, keys: string): void {
  for (const ch of keys) {
    fireKey(target, ch);
  }
}

function pickCharCandidate(
  target: HTMLElement,
  bar: ReselectBar,
  pane: 'zh' | 'en',
  matcher: (text: string) => boolean
): boolean {
  if (pane === 'en') {
    while (bar.getState().activePane !== 'en') {
      const before = bar.getState().selectedIndex;
      fireKey(target, 'ArrowUp');
      if (bar.getState().selectedIndex === before) return false;
    }
    while (true) {
      const st = bar.getState();
      const cur = st.candidates[st.selectedIndex] ?? '';
      if (matcher(cur)) {
        fireKey(target, 'Enter');
        return true;
      }
      const before = st.selectedIndex;
      fireKey(target, 'ArrowUp');
      if (bar.getState().selectedIndex === before) return false;
    }
  }
  while (bar.getState().activePane !== 'zh') {
    const before = bar.getState().selectedIndex;
    fireKey(target, 'ArrowDown');
    if (bar.getState().selectedIndex === before) return false;
  }
  const visitedPages = new Set<number>();
  while (!visitedPages.has(bar.getState().pageIndex)) {
    const st = bar.getState();
    visitedPages.add(st.pageIndex);
    const picks = st.visiblePickOptionIndices;
    for (let k = 0; k < picks.length; k++) {
      const text = st.candidates[picks[k]] ?? '';
      if (matcher(text)) {
        fireKey(target, k === 9 ? '0' : String(k + 1));
        return true;
      }
    }
    fireKey(target, 'ArrowDown');
  }
  return false;
}

describe('VoidInputController end-to-end integration', () => {
  let controller: VoidInputController;
  const lexicon = loadTestLexicon();

  beforeEach(async () => {
    document.body.innerHTML = `
      <h1>PR #482 · 修复 ProseMirror 与 React 光标偏移问题</h1>
      <p>讨论：关于用户数据隐私权利与灰度发布方案</p>
      <input id="single-input" type="text" />
      <textarea id="multi-area"></textarea>
      <input id="pwd-input" type="password" />
      <div id="rich-ed" contenteditable="true"></div>
    `;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        rescoreDelayMs: 25,
      },
      idlePatchWindowMs: 10,
    });
    await controller.init();
  });

  afterEach(() => {
    controller.destroy();
    document.body.innerHTML = '';
  });

  it('commits mixed Xiaohe + English directly without Shift and auto-spaces CJK/Latin', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // womf -> 我们, ys -> 用, react -> React
    typeString(input, 'womfysreact');
    expect(input.value).toContain('我们');
    expect(input.value).toContain('React');
    expect(input.value).toMatch(/用\s+React/);
  });

  it('holds 1st odd Xiaohe key in ghost indicator without churning DOM, then commits atomically on 2nd key', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    fireKey(input, 'w');
    expect(input.value).toBe('');
    expect(controller.getCaretIndicator().getState().ghostText).toBe('w');

    fireKey(input, 'o');
    expect(input.value).toBe('我');
    expect(controller.getCaretIndicator().getState().ghostText).toBe('');
  });

  it('NEVER prevents default on ArrowLeft or ArrowRight', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'womf');
    const leftEv = fireKey(input, 'ArrowLeft');
    const rightEv = fireKey(input, 'ArrowRight');

    expect(leftEv.defaultPrevented).toBe(false);
    expect(rightEv.defaultPrevented).toBe(false);
  });

  it('auto-bypasses password fields (🔒 EN) without changing site active state', () => {
    const pwd = document.getElementById('pwd-input') as HTMLInputElement;
    pwd.focus();
    pwd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    expect(controller.getStateManager().getEffectiveMode(pwd)).toBe('bypassed');
    expect(controller.getStateManager().isActive()).toBe(true);

    const keyEv = fireKey(pwd, 'w');
    expect(keyEv.defaultPrevented).toBe(false);
  });

  it('toggles per-page activation on Ctrl+Space (default) and passes keys through when inactive', async () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    expect(controller.getStateManager().isActive()).toBe(true);

    // Default toggle hotkey: Ctrl+Space
    const toggleEv = fireKey(input, ' ', { ctrlKey: true, code: 'Space' });
    expect(toggleEv.defaultPrevented).toBe(true);
    await new Promise((r) => setTimeout(r, 15));

    expect(controller.getStateManager().isActive()).toBe(false);
    const ev = fireKey(input, 'w');
    expect(ev.defaultPrevented).toBe(false);
  });

  it('runs Layer 2 async bidirectional rescoring and silently patches bilingual homographs', async () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // "name" followed by "womf" (我们) -> Layer 2 resolves "name" to "那么"
    typeString(input, 'namewomf');
    await new Promise((r) => setTimeout(r, 80));

    expect(input.value).toContain('那么');
    expect(input.value).toContain('我们');
  });

  it('supports vertical live-preview reselection via ↑/↓, Esc cancel, auto-confirm on caret move away, and preserves bare ↑/↓ when menu is closed', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // When menu is closed, bare ArrowDown is NEVER blocked (preserves native multiline navigation)
    typeString(area, 'name');
    const closedDown = fireKey(area, 'ArrowDown');
    expect(closedDown.defaultPrevented).toBe(false);
    expect(controller.getReselectBar().isVisible()).toBe(false);

    const initialAreaVal = area.value;

    // Feature 3: Moving caret horizontally via ArrowLeft onto uncertain 'name' must NOT auto-open candidate drum
    area.setSelectionRange(1, 1);
    fireKey(area, 'ArrowLeft');
    document.dispatchEvent(new Event('selectionchange'));
    expect(controller.getReselectBar().isVisible()).toBe(false);

    // Feature 3: Clicking with the mouse on uncertain 'name' DOES open candidate drum and auto-selects #2
    area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
    area.setSelectionRange(1, 1);
    document.dispatchEvent(new Event('selectionchange'));
    area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
    area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().layout).toBe('vertical');

    // Pressing bare ArrowDown previews the next candidate directly in the textarea
    const previewDown = fireKey(area, 'ArrowDown');
    expect(previewDown.defaultPrevented).toBe(true);
    const previewedVal = area.value;
    expect(previewedVal).not.toBe(initialAreaVal);
    expect(controller.getReselectBar().isVisible()).toBe(true);

    // Pressing Esc cancels preview and reverts original text, closing menu
    const escEv = fireKey(area, 'Escape');
    expect(escEv.defaultPrevented).toBe(true);
    expect(area.value).toBe(initialAreaVal);
    expect(controller.getReselectBar().isVisible()).toBe(false);

    // Re-open with single Shift tap (auto-selects 2nd candidate), confirm with Enter (ArrowRight steps candidates now)
    area.setSelectionRange(1, 1);
    fireKey(area, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    const confirmedVal = area.value;
    expect(confirmedVal).not.toBe(initialAreaVal);

    const enterEv = fireKey(area, 'Enter');
    expect(enterEv.defaultPrevented).toBe(true);
    expect(controller.getReselectBar().isVisible()).toBe(false);
    expect(area.value).toBe(confirmedVal);

    const clauses = controller.getTrackedClauses(area);
    // Caret was at offset 1 ("那|么", Look-Right-First targets char 1): only edited neighbor is userLocked!
    expect(clauses[0].segments).toHaveLength(2);
    expect(clauses[0].segments[0].userLocked).toBe(false);
    expect(clauses[0].segments[1].userLocked).toBe(true);
  });

  it('types full English sentences with visible spaces, zero caret jumps, and calm non-aggressive spell checking', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(area, 'i think this is a good idea');
    expect(area.value).toBe('i think this is a good idea');
    expect(area.selectionStart).toBe(area.value.length);

    // Unknown identifiers / short tokens are NOT aggressively overwritten
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'mycfg btn ctx ');
    expect(area.value).toBe('mycfg btn ctx ');
  });

  it('keeps candidate history across multiple completed sentences (spell-check-like) and supports single Shift tap on high-confidence words', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Sentence 1 (finished with period), then Sentence 2 (finished with period)
    typeString(area, 'womf.');
    typeString(area, 'nihc.');
    expect(area.value).toBe('我们。你好。');
    expect(controller.getTrackedClauses(area).length).toBe(2);

    // High-confidence "我们" in sentence 1 does NOT auto-popup when moving caret onto it
    area.setSelectionRange(1, 1);
    fireKey(area, 'ArrowLeft');
    document.dispatchEvent(new Event('selectionchange'));
    expect(controller.getReselectBar().isVisible()).toBe(false);

    // Single clean Shift tap force-opens inline overlay single-char drum even on completed sentence 1!
    fireKey(area, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().targetMode).toBe('char');
    expect(controller.getReselectBar().getState().candidates.length).toBeGreaterThan(2);
    // And VoidInput remains active (Shift tap no longer disables IME!)
    expect(controller.getStateManager().isActive()).toBe(true);
  });

  it('decodes real-world Chinese sentences accurately and learns user corrections via UserLexicon', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'xxhxxmbktjiu');
    expect(input.value).toBe('下划线并弹出');

    // User self-learning: record a manual preference and verify immediate boost on next decode
    controller.getDecoder().recordUserSelection('uhpk', '上平');
    const learnedSegs = controller.getDecoder().decodeClause([{ kind: 'word', raw: 'uhpk' }]);
    expect(learnedSegs[0].text).toBe('上平');
  });

  it('allows clicking candidates in ReselectBar via mouse without capture-phase mousedown cancelling selection', () => {
    let capturedBarShadow: ShadowRoot | null = null;
    const origAttach = Element.prototype.attachShadow;
    const spy = vi.spyOn(Element.prototype, 'attachShadow').mockImplementation(function (
      this: Element,
      init: ShadowRootInit
    ) {
      const sr = origAttach.call(this, init);
      if (this.getAttribute('data-voidinput-ui') === 'reselect-bar') {
        capturedBarShadow = sr;
      }
      return sr;
    });

    try {
      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Type bilingual homograph "name" -> uncertain, force-open Slot-Machine drum with single Shift tap
      typeString(input, 'name');
      const initialVal = input.value;
      fireKey(input, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(capturedBarShadow).not.toBeNull();

      // Click a non-active, non-highlighted single-char candidate directly inside Shadow DOM
      // (bubbles + composed -> hits capture document mousedown!)
      const cands = Array.from(
        capturedBarShadow!.querySelectorAll('.vi-tape-row[data-active="true"] .vi-cand')
      );
      const targetCand = cands.find(
        (el) =>
          el.getAttribute('data-active') !== 'true' &&
          el.getAttribute('data-highlight') !== 'true'
      ) as HTMLElement;
      expect(targetCand).toBeTruthy();
      const targetText = targetCand.querySelector('.vi-text')?.textContent ?? '';
      expect(targetText).not.toBe(initialVal);

      const mouseEv = new MouseEvent('mousedown', {
        bubbles: true,
        cancelable: true,
        composed: true,
      });
      targetCand.dispatchEvent(mouseEv);

      // Candidate click MUST succeed: DOM updated with clicked char and menu closed
      expect(input.value).toBe(initialVal.slice(0, -1) + targetText);
      expect(controller.getReselectBar().isVisible()).toBe(false);
    } finally {
      spy.mockRestore();
    }
  });

  it('does NOT dismiss open candidate menu on bare Control / Meta / Alt / held Shift press', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'womf');
    fireKey(input, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);

    // Pressing bare Control, Meta, Alt, or holding Shift must keep the menu open!
    fireKey(input, 'Control', { ctrlKey: true });
    expect(controller.getReselectBar().isVisible()).toBe(true);
    fireKey(input, 'Meta', { metaKey: true });
    expect(controller.getReselectBar().isVisible()).toBe(true);
    fireKey(input, 'Alt', { altKey: true });
    expect(controller.getReselectBar().isVisible()).toBe(true);
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Shift', shiftKey: true, bubbles: true, cancelable: true }));
    expect(controller.getReselectBar().isVisible()).toBe(true);
  });

  it('renders Slot-Machine reel with English/raw above, unlimited Chinese below, and survives async selectionchange on ↑/↓', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Single Xiaohe syllable "ui" (shi) has 30+ Chinese homophones in lexicon
    typeString(input, 'ui');
    expect(input.value).toBe('是');

    // Open Slot-Machine drum via single Shift tap (default)
    fireKey(input, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);

    const state = bar.getState();
    // Upper wing has English/raw options (ui/UI) above the center slot; Shift auto-selects #2 candidate (enCount + 1)
    expect(state.enCount).toBeGreaterThan(0);
    expect(state.selectedIndex).toBe(state.enCount + 1);
    // Lower wing has ALL Chinese characters without the old 14/24 truncation cap!
    expect(state.zhCount).toBeGreaterThan(20);
    expect(state.candidates.length).toBeGreaterThan(25);

    // ArrowUp steps from ZH row 0 up into the #1 EN row (1 word per row) and live-previews it
    const valBeforeUp = input.value;
    fireKey(input, 'ArrowUp');
    document.dispatchEvent(new Event('selectionchange')); // Chrome async echo must NOT close menu!
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().activePane).toBe('en');
    expect(bar.getState().selectedIndex).toBe(state.enCount - 1);
    expect(input.value).not.toBe(valBeforeUp);
    const enPick1 = input.value;
    expect(/^[A-Za-z]+$/.test(enPick1)).toBe(true);

    // ArrowDown returns to ZH row 0, then ArrowDown shifts to ZH row 1 (page 2) selecting its #1 item
    fireKey(input, 'ArrowDown');
    expect(bar.getState().activePane).toBe('zh');
    expect(bar.getState().pageIndex).toBe(0);
    fireKey(input, 'ArrowDown');
    expect(bar.getState().pageIndex).toBe(1);
    expect(bar.getState().selectedIndex).toBe(bar.getState().visiblePickOptionIndices[0]);

    // Step back up into EN #1 and confirm with Enter
    fireKey(input, 'ArrowUp');
    fireKey(input, 'ArrowUp');
    expect(bar.getState().activePane).toBe('en');
    const finalEn = input.value;
    const enterConfirm = fireKey(input, 'Enter');
    expect(enterConfirm.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(input.value).toBe(finalEn);
    expect(/^[A-Za-z]+$/.test(input.value)).toBe(true);
  });

  it('preserves explicit Space after Chinese, switches smoothly to English without flickering, and keeps jev verbatim', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // "jev 会自动改成 dev"
    typeString(area, 'jev hvzidsgdig');
    expect(area.value).toBe('jev 会自动改成');

    // Pressing Space immediately after Chinese MUST visibly insert ' ' (never eaten!)
    fireKey(area, ' ');
    expect(area.value).toBe('jev 会自动改成 ');

    // Typing 'd' + 'e' right after Chinese+Space must stay English prefix 'de' (no flicker to '的')
    fireKey(area, 'd');
    fireKey(area, 'e');
    expect(area.value).toBe('jev 会自动改成 de');

    fireKey(area, 'v');
    expect(area.value).toBe('jev 会自动改成 dev');
    expect(area.selectionStart).toBe(area.value.length);
  });

  it('recovers gracefully from a typo inside a long continuous Chinese stream instead of collapsing to raw letters', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Long Xiaohe stream with an illegal pair ("qa" is illegal in Xiaohe) in the middle
    typeString(area, 'wojbtmxpddmaqawwufme');
    // Surrounding Chinese phrases MUST stay decoded (never collapse entire string to raw ASCII!)
    expect(area.value).toContain('我今天写代码');
    expect(area.value).toContain('为什么');
  });

  it('handles contenteditable NBSP without caret jumping or text duplication and styles ghost key as translucent inline text', () => {
    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    ce.style.color = 'rgb(30, 41, 59)';
    ce.style.fontSize = '16px';
    ce.innerHTML = '<p>dev\u00A0</p>';
    ce.focus();
    const textNode = ce.firstChild!.firstChild as Text;
    const sel = document.getSelection()!;
    const range = document.createRange();
    range.setStart(textNode, textNode.data.length);
    range.collapse(true);
    sel.removeAllRanges();
    sel.addRange(range);
    ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Verify translucent inline ghost key inherits input typography & color
    fireKey(ce, 'h');
    const ghostEl = controller.getCaretIndicator().getGhostElement();
    expect(ghostEl?.textContent).toBe('h');
    expect(ghostEl?.style.fontSize).toBe('16px');
    expect(ghostEl?.style.color).toBe('rgb(30, 41, 59)');

    // Continue typing Chinese + Space + English after NBSP in contenteditable
    typeString(ce, 'vzidsgdig dev');
    const normalized = (ce.textContent ?? '').replace(/\u00A0/g, ' ');
    expect(normalized).toBe('dev 会自动改成 dev');
  });

  it('targets ONLY the targeted single Chinese char and dynamically re-decodes neighbors (泰达 -> 太大 from either char)', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Simulate a clause where "tdda" was decoded as 2-char phrase "泰达"
    typeString(input, 'tdda');
    const clause = controller.getTrackedClauses(input)[0]!;
    // Force initial phrase "泰达" into the clause & DOM to test the user's exact scenario
    clause.segments = [
      {
        id: 'seg-0',
        raw: 'tdda',
        text: '泰达',
        lang: 'zh',
        alternatives: ['泰达'],
        selectedIndex: 0,
        confidence: 0.9,
        uncertain: false,
        userLocked: false,
        spaceBefore: false,
      },
    ];
    clause.spans = [{ segmentId: 'seg-0', index: 0, start: 0, end: 2, prefixSpaceLen: 0 }];
    clause.renderedText = '泰达';
    clause.renderedLength = 2;
    input.value = '泰达';

    // Case 1: Caret at |泰达 (offset 0, Look-Right-First) -> Alt+Space centers on 泰, Shift auto-picks #2 (太) -> dynamically turns 泰达 into 太大!
    input.setSelectionRange(0, 0);
    fireKey(input, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().targetMode).toBe('char');
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('太');
    expect(input.value).toBe('太大');
    expect(input.selectionStart).toBe(0); // Look-Right-First keeps caret at LEFT of 太 (|太大)!

    // Esc cleanly reverts back to 泰达 with caret at 0
    fireKey(input, 'Escape');
    expect(input.value).toBe('泰达');
    expect(input.selectionStart).toBe(0);

    // Case 2: Caret at 泰|达 (offset 1, Look-Right-First) -> Shift auto-picks #2 (大) -> dynamically turns 泰达 into 太大!
    input.setSelectionRange(1, 1);
    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('大');
    expect(input.value).toBe('太大');
    expect(input.selectionStart).toBe(1); // Caret stays at LEFT of 大 (太|大)!
    fireKey(input, 'Escape');
    expect(input.value).toBe('泰达');
    expect(input.selectionStart).toBe(1);

    // Case 3: Caret at 泰达| (offset 2, end-of-text left fallback) -> Shift auto-picks #2 (大) -> dynamically turns 泰达 into 太大!
    input.setSelectionRange(2, 2);
    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('大');
    expect(input.value).toBe('太大');
    expect(input.selectionStart).toBe(2);
  });

  it('never swallows Space after single-letter English words (I, a) and writes uppercase I directly without ghost lag', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Typing uppercase 'I' must land directly in DOM (no ghost delay)
    fireKey(area, 'I', { shiftKey: true });
    expect(area.value).toBe('I');
    expect(controller.getCaretIndicator().getState().ghostText).toBe('');

    const sentence =
      ' was trying to type also. In addition, I still notice when I type a single letter word';
    for (const ch of sentence) {
      const ev = fireKey(area, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
      if (!ev.defaultPrevented && ch.length === 1) {
        const s = area.selectionStart ?? area.value.length;
        const e = area.selectionEnd ?? s;
        area.value = area.value.slice(0, s) + ch + area.value.slice(e);
        area.setSelectionRange(s + 1, s + 1);
      }
    }
    expect(area.value).toBe(
      'I was trying to type also. In addition, I still notice when I type a single letter word'
    );
    expect(area.selectionStart).toBe(area.value.length);
  });

  it('does NOT double-insert text ("alal所") in Lexical/ProseMirror contenteditable when execCommand returns false after handling beforeinput', () => {
    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    ce.innerHTML = '<p></p>';
    ce.focus();
    const p = ce.firstChild as HTMLElement;
    const sel = document.getSelection()!;
    const range = document.createRange();
    range.setStart(p, 0);
    range.collapse(true);
    sel.removeAllRanges();
    sel.addRange(range);
    ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Simulate Lexical / ProseMirror / Slate: execCommand updates DOM cleanly via beforeinput,
    // calls beforeinput.preventDefault(), and therefore Chrome returns `false`!
    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      if (cmd === 'insertText' && typeof val === 'string') {
        const s = document.getSelection();
        if (s && s.rangeCount > 0) {
          const r = s.getRangeAt(0);
          r.deleteContents();
          const tn = document.createTextNode(val);
          r.insertNode(tn);
          r.setStartAfter(tn);
          r.collapse(true);
          s.removeAllRanges();
          s.addRange(r);
        }
        return false; // Framework called beforeinput.preventDefault()!
      }
      return false;
    });

    try {
      for (const ch of 'also, for English, it works.') {
        const ev = fireKey(ce, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
        if (!ev.defaultPrevented && ch.length === 1) {
          document.execCommand('insertText', false, ch);
        }
      }
      const text = (ce.textContent ?? '').replace(/\u00A0/g, ' ');
      expect(text).toBe('also, for English, it works.');
      expect(text).not.toContain('alal');
      expect(text).not.toContain('所');
    } finally {
      document.execCommand = origExec;
    }
  });

  it('never overwrites a manually selected candidate (e.g. UI replacing 是) when user continues typing', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type "uhmmui" -> "上面是" (shang=uh, mian=mm, shi=ui)
    for (const ch of 'uhmmui') {
      fireKey(input, ch);
    }
    expect(input.value).toBe('上面是');

    // Tap Shift to open single-char menu on "是", switch to EN via Tab and pick "UI" with digit key
    fireKey(input, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);
    const pickedUi = pickCharCandidate(input, bar, 'en', (t) => t.toLowerCase() === 'ui');
    expect(pickedUi).toBe(true);
    expect(input.value).toMatch(/^上面\s*UI$/i);
    const chosenPrefix = input.value;

    // Immediately continue typing Chinese ("daig" -> "打成") without pressing Enter first:
    // "UI" must be committed and NEVER re-decoded/overwritten back to "是"!
    for (const ch of 'daig') {
      fireKey(input, ch);
    }
    expect(input.value.startsWith(chosenPrefix)).toBe(true);
    expect(input.value).not.toContain('上面是');
    expect(input.selectionStart).toBe(input.value.length);

    // Verify debug log snapshot captured preview open, step, confirm, and writeDom events
    const debugSnap = controller.getDebugLogSnapshot();
    expect(debugSnap.editorTag).toBe('input');
    expect(debugSnap.events.some((e) => e.includes('[previewOpen]'))).toBe(true);
    expect(debugSnap.events.some((e) => e.includes('[previewStep]'))).toBe(true);
    expect(debugSnap.events.some((e) => e.includes('[previewConfirm]'))).toBe(true);
    expect(debugSnap.events.some((e) => e.includes('[writeDom]'))).toBe(true);
  });

  it('recovers gracefully from a single mistyped Xiaohe syllable in medium 8-10 letter Chinese streams', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // "womf" (我们) + "qa" (illegal Xiaohe typo) + "jbtm" (今天)
    for (const ch of 'womfqajbtm') {
      fireKey(input, ch);
    }
    expect(input.value).toContain('我们');
    expect(input.value).toContain('今天');
    expect(input.value).not.toBe('womfqajbtm');
  });

  it('keeps the preceding space visible when Backspace deletes an English word (never vanishes and reappears)', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    for (const ch of 'hello world') {
      fireKey(area, ch);
    }
    expect(area.value).toBe('hello world');
    expect(area.selectionStart).toBe(11);

    // Delete all 5 letters of "world"
    for (let i = 0; i < 5; i++) {
      fireKey(area, 'Backspace');
    }
    // The space after "hello" MUST remain visibly rendered and caret MUST stay AFTER it (offset 6)!
    expect(area.value).toBe('hello ');
    expect(area.selectionStart).toBe(6);

    // Typing a new word continues cleanly after the visible space (no double space, no magic reappear)
    for (const ch of 'there') {
      fireKey(area, ch);
    }
    expect(area.value).toBe('hello there');
    expect(area.selectionStart).toBe(11);

    // Deleting "there" + one extra Backspace deletes the space cleanly
    for (let i = 0; i < 6; i++) {
      fireKey(area, 'Backspace');
    }
    expect(area.value).toBe('hello');
    expect(area.selectionStart).toBe(5);
  });

  it('does NOT flicker earlier English words or mark them uncertain while typing long English sentences', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    const text = 'I am not sure why this happens';
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      fireKey(area, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
      // Once "I am not " is typed, "I am not " must NEVER flicker to Chinese while typing later prefixes ("hap", "happ")
      if (i >= 9) {
        expect(area.value.startsWith('I am not ')).toBe(true);
      }
      expect(area.selectionStart).toBe(area.value.length);
    }
    expect(area.value).toBe('I am not sure why this happens');

    // Clear strong English words in a multi-word pure-English sentence must NOT be flagged uncertain
    const clause = controller.getActiveClause();
    expect(clause).not.toBeNull();
    expect(clause!.segments.every((s) => !s.uncertain)).toBe(true);
  });

  it('permanently pins every manually chosen character so editing earlier characters NEVER alters it', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type "womftdda" -> "我们泰达" (or "我们太大")
    for (const ch of 'womftdda') {
      fireKey(input, ch);
    }
    expect(input.value.length).toBe(4);
    expect(input.value.startsWith('我们')).toBe(true);

    const bar = controller.getReselectBar();

    // 1. Put caret after the 4th char ("达"/"大") and manually pick "打" (pin index 3 = '打')
    input.setSelectionRange(4, 4);
    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    const pickedDa = pickCharCandidate(input, bar, 'zh', (t) => t === '打');
    expect(pickedDa).toBe(true);
    expect(input.value[3]).toBe('打');

    // 2. Now move caret EARLIER to the 3rd char (index 2, "泰"/"太": 我们|泰打) and manually pick "太".
    // Even though "太大" is a much higher-frequency phrase than "太打", index 3 MUST remain
    // strictly pinned to "打" and NEVER flip back to "大"!
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    const pickedTai = pickCharCandidate(input, bar, 'zh', (t) => t === '太');
    expect(pickedTai).toBe(true);
    expect(input.value.slice(2, 4)).toBe('太打');

    // 3. Now move caret even EARLIER to the 2nd char (index 1, "们": 我|们太打) and manually pick "门":
    // BOTH previously pinned chars ("太" at index 2 and "打" at index 3) MUST remain 100% frozen!
    input.setSelectionRange(1, 1);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    const pickedMen = pickCharCandidate(input, bar, 'zh', (t) => t === '门');
    expect(pickedMen).toBe(true);
    expect(input.value).toBe('我门太打');
  });

  it('runs Two-Pass OpenJev N-Best lattice re-segmentation (颠覆纸条是 -> 点复制调试) and automatic Pass-2 per-slot polish', async () => {
    setStatisticalBigramScales({
      wordExact: 0,
      wordTail: 0,
      wordHead: 0,
      charPmi1x1: 0,
      charPmiBoundary: 0,
      charNegPmi: 0,
      bos: 0,
    });
    try {
      const legacyCollapseLexicon: LexiconData = {
        ...lexicon,
        phrases: {
          ...lexicon.phrases,
          fuvi: (lexicon.phrases.fuvi ?? []).map(([w, s]) => [w, w === '复制' ? 7.0 : s] as [string, number]),
          tnui: (lexicon.phrases.tnui ?? []).map(([w, s]) => [w, w === '调试' ? 6.9 : s] as [string, number]),
        },
      };
      controller.destroy();
      const receivedReqs: RescoreRequest[] = [];
      controller = new VoidInputController({
        doc: document,
        lexicon: legacyCollapseLexicon,
        idlePatchWindowMs: 5,
        settings: {
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          receivedReqs.push(req);
          // Pass 1: fix cross-boundary collapse "颠覆|纸条|是" -> "点|复制|调试" via spanCandidates
          if (!req.skipSpanResegment && req.spanCandidates && req.spanCandidates.length > 0) {
            const sp = req.spanCandidates.find((s) => s.alternatives.includes('点复制调试'));
            if (sp) {
              return {
                requestId: req.requestId,
                backendUsed: 'openjev',
                latencyMs: 18,
                patches: [],
                spanPatches: [
                  {
                    spanId: sp.spanId,
                    startSegIndex: sp.startSegIndex,
                    endSegIndex: sp.endSegIndex,
                    newText: '点复制调试',
                    newSegments: sp.alternativeSegments?.['点复制调试'],
                    reason: 'openjev-nbest-lattice',
                    confidence: 0.96,
                  },
                ],
              };
            }
          }
          // Pass 2: verify per-slot polish runs automatically on newly re-segmented segments
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 12,
            patches: [],
          };
        },
      });
      await controller.init();

      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      for (const ch of 'vijpdmfuvitnui') {
        fireKey(input, ch);
      }
      expect(input.value).toBe('直接颠覆纸条是');

      // Wait for Pass 1 (10ms) + Pass 2 (30ms) to complete (bounded poll avoids parallel-worker jitter)
      for (let attempt = 0; attempt < 25 && receivedReqs.length < 2; attempt++) {
        await new Promise((r) => setTimeout(r, 25));
      }

      expect(input.value).toBe('直接点复制调试');
      expect(input.selectionStart).toBe(7);
      expect(receivedReqs.length).toBeGreaterThanOrEqual(2);
      expect(receivedReqs.some((r) => !r.skipSpanResegment && Boolean(r.spanCandidates?.length))).toBe(true);
      expect(receivedReqs.some((r) => r.skipSpanResegment === true)).toBe(true);
      // Segments after Pass 1 must have clean re-segmented word boundaries ("直接" | "点" | "复制" | "调试")
      const pass2Req = receivedReqs.find((r) => r.skipSpanResegment === true)!;
      expect(pass2Req.segments.map((s) => s.text)).toEqual(['直接', '点', '复制', '调试']);
    } finally {
      resetStatisticalBigramScales();
    }
  });

  it('remembers ONLY the final edit when user modifies the same word multiple times (including across flushes)', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type "womf" -> "我们"
    typeString(input, 'womf');
    expect(input.value).toBe('我们');

    // Edit #1: Tap Shift on "们" -> pick "门" ("我门") via digit key
    fireKey(input, 'Shift');
    const pickedFirst = pickCharCandidate(input, controller.getReselectBar(), 'zh', (t) => t === '门');
    expect(pickedFirst).toBe(true);
    expect(input.value).toBe('我门');

    // Simulate idle flush committing the tentative first edit ("门")
    controller.flushPendingLearnings();
    expect(controller.getDecoder().getUserLexicon().hasLearnedWord('mf', '门')).toBe(true);

    // Edit #2: User changes mind on the SAME word -> tap Shift on "门" and pick "闷" ("我闷")
    fireKey(input, 'Shift');
    const pickedSecond = pickCharCandidate(input, controller.getReselectBar(), 'zh', (t) => t === '闷');
    expect(pickedSecond).toBe(true);
    expect(input.value).toBe('我闷');

    // Flush again: intermediate "门" MUST be completely rewound; ONLY final "闷" is remembered!
    controller.flushPendingLearnings();
    const ulex = controller.getDecoder().getUserLexicon();
    expect(ulex.hasLearnedWord('mf', '门')).toBe(false);
    expect(ulex.hasLearnedWord('mf', '闷')).toBe(true);
    // Unedited char "我" was never learned
    expect(ulex.hasLearnedWord('wo', '我')).toBe(false);
  });

  it('demotes a low-count accidental user word when it surfaces in Layer 1 and is immediately modified by the user', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Seed a low-count (count=1) accidental user word: "uhpk" -> "上平"
    const dec = controller.getDecoder();
    dec.recordUserSelection('uhpk', '上平');
    expect(dec.getUserLexicon().hasLearnedWord('uhpk', '上平')).toBe(true);

    // User types "uhpk" -> Layer 1 surfaces the accidental user word "上平"
    typeString(input, 'uhpk');
    expect(input.value).toBe('上平');

    // User notices it's wrong, taps Shift on "平" and fixes it back to "屏" ("上屏")
    fireKey(input, 'Shift');
    let fixedBack = input.value === '上屏';
    for (let step = 0; !fixedBack && step < 15; step++) {
      fireKey(input, 'ArrowDown');
      if (input.value === '上屏') {
        fixedBack = true;
        break;
      }
    }
    expect(fixedBack).toBe(true);
    fireKey(input, 'Enter');
    expect(input.value).toBe('上屏');

    // Flush learning -> low-count accidental "上平" MUST be demoted/evicted!
    controller.flushPendingLearnings();
    expect(dec.getUserLexicon().hasLearnedWord('uhpk', '上平')).toBe(false);
    expect(dec.getUserLexicon().getUnigramBoost('uhpk', '上平')).toBe(0);

    // Next time user types "uhpk", Layer 1 cleanly outputs "上屏" instead of accidental "上平"!
    const nextDecoded = dec.decodeClause([{ kind: 'word', raw: 'uhpk' }]);
    expect(nextDecoded.map((s) => s.text).join('')).toBe('上屏');
  });

  it('queues pending Layer 2 patches per clause so typing Clause 2 never overwrites Clause 1 patches', async () => {
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 80,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        // Patch "此" -> "词" in Clause 1 and "时" / "是" -> "事" or "词" in Clause 2
        const patches = [];
        for (const seg of req.segments) {
          if (seg.text === '此' && seg.alternatives.includes('词')) {
            patches.push({
              segmentId: seg.id,
              newText: '词',
              reason: 'openjev-direct-readout',
              confidence: 0.96,
            });
          } else if (seg.raw === 'name' && seg.alternatives.includes('那么')) {
            patches.push({
              segmentId: seg.id,
              newText: '那么',
              reason: 'openjev-direct-readout',
              confidence: 0.96,
            });
          }
        }
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches,
        };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Clause 1 ends with comma; immediately type Clause 2 within the 80ms idlePatchWindowMs
    typeString(input, 'vegeci,');
    await new Promise((r) => setTimeout(r, 25));
    typeString(input, 'namewomf');

    // Wait for idlePatchWindowMs (80ms) + rescore flush to apply BOTH clauses cleanly
    for (let attempt = 0; attempt < 25 && (!input.value.includes('这个词') || !input.value.includes('那么')); attempt++) {
      await new Promise((r) => setTimeout(r, 25));
    }

    expect(input.value).toBe('这个词，那么我们');
  });

  it('refreshes webpage context across multi-turn chat replies without blurring input and forwards proper nouns to OpenJev', async () => {
    controller.destroy();
    document.body.innerHTML = `
      <main>
        <div id="chat-feed">
          <article class="msg">第一轮：你好</article>
        </div>
        <div class="footer-wrap"><div class="composer-box"><div class="inner">
          <textarea id="chat-input" aria-label="Ask AI"></textarea>
        </div></div></div>
      </main>
    `;

    const receivedReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 10,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        receivedReqs.push(req);
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
        };
      },
    });
    await controller.init();

    const ta = document.getElementById('chat-input') as HTMLTextAreaElement;
    ta.focus();
    ta.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Simulate a brand-new AI reply arriving in the chat feed while focus stays in textarea!
    const feed = document.getElementById('chat-feed')!;
    const reply = document.createElement('article');
    reply.className = 'msg';
    reply.innerHTML = '刚刚完成了 <code>LangGraph</code> 架构迁移，现在测试忘筌双拼效果。';
    feed.appendChild(reply);

    // Expire the 4s cooldown by advancing lastContextRefreshAt indirectly via settings or Date.now spy
    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 6000);
    try {
      typeString(ta, 'womfys langgraph');
      for (let attempt = 0; attempt < 20 && receivedReqs.length === 0; attempt++) {
        await new Promise((r) => setTimeout(r, 20));
      }
    } finally {
      nowSpy.mockRestore();
    }

    expect(receivedReqs.length).toBeGreaterThanOrEqual(1);
    const lastReq = receivedReqs[receivedReqs.length - 1];
    expect(lastReq.recentContext).toContain('LangGraph');
    expect(lastReq.recentContext).toContain('忘筌');
    expect(lastReq.hotwords?.includes('LangGraph')).toBe(true);
  });

  it('splits 韵母 to ghostKey on Backspace < 1000ms (Option A tail-only) and cleans up empty ghost clause', () => {
    let clock = Date.now() + 100;
    const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => clock);
    try {
      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Type "wo" -> "我", then Backspace < 1000ms -> splits 韵母 leaving ghost initial 'w'
      fireKey(input, 'w');
      clock += 40;
      fireKey(input, 'o');
      expect(input.value).toBe('我');

      clock += 250;
      fireKey(input, 'Backspace');
      expect(input.value).toBe('');
      expect(controller.getActiveClause()).not.toBeNull();
      expect(controller.getActiveClause()?.tokens.length).toBe(0);
      expect(controller.getActiveClause()?.ghostKey).toBe('w');
      expect(controller.getCaretIndicator().getState().ghostText).toBe('w');

      // Typing replacement 韵母 'u' decodes "wu" -> "无"
      clock += 40;
      fireKey(input, 'u');
      expect(input.value).toBe('无');
      expect(controller.getActiveClause()?.ghostKey).toBe('');

      // Second Backspace after single-char ghost cleans up activeClause to null
      clock += 200;
      fireKey(input, 'Backspace');
      expect(controller.getActiveClause()?.ghostKey).toBe('w');
      clock += 40;
      fireKey(input, 'Backspace');
      expect(input.value).toBe('');
      expect(controller.getActiveClause()).toBeNull();

      // Option A multi-char consecutive Backspaces:
      // womf -> BS #1 splits 'm' to ghostKey -> BS #2 clears ghostKey -> BS #3 deletes '我' whole
      const area = document.getElementById('multi-area') as HTMLTextAreaElement;
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      for (const ch of 'womf') {
        clock += 40;
        fireKey(area, ch);
      }
      expect(area.value).toBe('我们');

      clock += 300;
      fireKey(area, 'Backspace');
      expect(area.value).toBe('我');
      expect(controller.getActiveClause()?.ghostKey).toBe('m');
      expect(controller.getCaretIndicator().getState().ghostText).toBe('m');

      clock += 50;
      fireKey(area, 'Backspace');
      expect(area.value).toBe('我');
      expect(controller.getActiveClause()?.ghostKey).toBe('');

      clock += 50;
      fireKey(area, 'Backspace');
      expect(area.value).toBe('');
      expect(controller.getActiveClause()).toBeNull();
    } finally {
      nowSpy.mockRestore();
    }
  });

  it('deletes whole Chinese char on Backspace >= 1000ms, e.repeat, navigation, or after English words', () => {
    let clock = Date.now() + 100;
    const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => clock);
    try {
      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // 1. >= 1000ms window deletes whole char immediately
      for (const ch of 'womf') {
        clock += 30;
        fireKey(input, ch);
      }
      expect(input.value).toBe('我们');
      clock += 1050;
      fireKey(input, 'Backspace');
      expect(input.value).toBe('我');
      expect(controller.getActiveClause()?.ghostKey).toBe('');

      // 2. e.repeat = true even < 1000ms deletes whole char immediately
      clock += 30;
      fireKey(input, 'm');
      clock += 30;
      fireKey(input, 'f');
      expect(input.value).toBe('我们');
      clock += 50;
      fireKey(input, 'Backspace', { repeat: true });
      expect(input.value).toBe('我');
      expect(controller.getActiveClause()?.ghostKey).toBe('');

      // 3. Navigation (ArrowLeft) clears timestamp so subsequent Backspace deletes whole char (never splits to ghostKey)
      clock += 30;
      fireKey(input, 'm');
      clock += 30;
      fireKey(input, 'f');
      expect(input.value).toBe('我们');
      clock += 50;
      fireKey(input, 'ArrowLeft');
      clock += 50;
      fireKey(input, 'Backspace');
      expect(input.value).toBe('我');
      expect(controller.getActiveClause()?.ghostKey).toBe('');

      // 4. Chinese typed after English ("React " + "wo") deletes cleanly without leaving raw 'w'
      const area = document.getElementById('multi-area') as HTMLTextAreaElement;
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      fireKey(area, 'R', { shiftKey: true });
      for (const ch of 'eact ') {
        clock += 30;
        fireKey(area, ch);
      }
      for (const ch of 'wo') {
        clock += 30;
        fireKey(area, ch);
      }
      expect(area.value).toBe('React 我');

      clock += 100;
      fireKey(area, 'Backspace');
      expect(area.value).toBe('React ');
      expect(controller.getActiveClause()?.ghostKey).toBe('w');
      clock += 30;
      fireKey(area, 'Backspace');
      expect(area.value).toBe('React ');

      clock += 30;
      fireKey(area, 'w');
      clock += 30;
      fireKey(area, 'o');
      expect(area.value).toBe('React 我');
      clock += 1100;
      fireKey(area, 'Backspace');
      expect(area.value).toBe('React ');
      expect(controller.getActiveClause()?.ghostKey).toBe('');
      expect(controller.getActiveClause()?.renderedText).toBe('React ');
    } finally {
      nowSpy.mockRestore();
    }
  });

  it('calls stopImmediatePropagation on consumed keydown events so later document capture listeners do not double-handle', () => {
    const lateKeys: string[] = [];
    const lateCapture = (e: KeyboardEvent) => {
      lateKeys.push(e.key);
    };
    document.addEventListener('keydown', lateCapture, true);

    try {
      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Consumed keys: letters, Backspace, Space
      fireKey(input, 'w');
      fireKey(input, 'o');
      fireKey(input, 'Backspace');
      fireKey(input, 'o');
      fireKey(input, ' ');
      expect(input.value).toBe('我 ');
      expect(lateKeys).toEqual([]);

      // Shift opens ReselectBar (Shift keydown itself passes through), then Escape is consumed
      input.setSelectionRange(1, 1);
      fireKey(input, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      lateKeys.length = 0;
      fireKey(input, 'Escape');
      expect(controller.getReselectBar().isVisible()).toBe(false);
      expect(lateKeys).toEqual([]);

      // Unconsumed navigation passes through to later listeners
      fireKey(input, 'ArrowRight');
      expect(lateKeys).toEqual(['ArrowRight']);
    } finally {
      document.removeEventListener('keydown', lateCapture, true);
    }
  });

  it('types first Chinese word cleanly on a new line after Shift+Enter <br><br> without leaking onto Line 1', () => {
    const richEd = document.getElementById('rich-ed') as HTMLElement;
    richEd.focus();
    richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    richEd.innerHTML = '测试。<br><br>';

    const sel = window.getSelection()!;
    const range = document.createRange();
    range.setStart(richEd, 3);
    range.collapse(true);
    sel.removeAllRanges();
    sel.addRange(range);

    fireKey(richEd, 'Enter', { shiftKey: true });
    expect(EditorAdapter.getTextAndCaret(richEd)).toEqual({
      text: '测试。\n\n',
      caretOffset: 5,
    });

    typeString(richEd, 'erqp');
    expect(richEd.innerHTML).toBe('测试。<br><br>而且');
    expect(EditorAdapter.getTextAndCaret(richEd)).toEqual({
      text: '测试。\n\n而且',
      caretOffset: 7,
    });
  });

  it('re-positions ReselectBar on a microtask when an async contenteditable framework delays preview DOM update', async () => {
    const richEd = document.getElementById('rich-ed') as HTMLElement;
    richEd.focus();
    richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(richEd, 'ui');
    expect(richEd.textContent).toBe('是');
    fireKey(richEd, ' ', { altKey: true, code: 'Space' });
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);
    const nextCandidate = bar.getState().candidates[bar.getState().selectedIndex + 1];

    const updatePosSpy = vi.spyOn(ReselectBar.prototype, 'updatePosition');
    const rangeProto = Range.prototype as unknown as { getClientRects?: () => DOMRectList };
    const hadGetClientRects = Object.prototype.hasOwnProperty.call(rangeProto, 'getClientRects');
    const origGetClientRects = rangeProto.getClientRects;
    rangeProto.getClientRects = () => {
      const top = richEd.textContent === nextCandidate ? 260 : 100;
      return [
        { left: 40, top, width: 16, height: 20, right: 56, bottom: top + 20, x: 40, y: top, toJSON: () => ({}) },
      ] as unknown as DOMRectList;
    };

    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      richEd.dispatchEvent(new Event('beforeinput', { bubbles: true, cancelable: true }));
      return false;
    }) as unknown as typeof document.execCommand;

    const onAsyncBeforeInput = (ev: Event) => {
      ev.preventDefault();
      queueMicrotask(() => {
        richEd.textContent = nextCandidate;
        const r = document.createRange();
        r.setStart(richEd.firstChild as Text, nextCandidate.length);
        r.collapse(true);
        const sel = window.getSelection()!;
        sel.removeAllRanges();
        sel.addRange(r);
      });
    };
    richEd.addEventListener('beforeinput', onAsyncBeforeInput);

    try {
      const beforeCalls = updatePosSpy.mock.calls.length;
      const ctrlAny = controller as unknown as {
        previewSession: { previewIndex: number };
        applyPreviewOption: (s: unknown, idx: number) => void;
      };
      ctrlAny.applyPreviewOption(ctrlAny.previewSession, bar.getState().selectedIndex + 1);
      // Synchronous call(s) saw stale DOM ('是', top=100)
      const syncCalls = updatePosSpy.mock.calls.length;
      expect(syncCalls).toBeGreaterThan(beforeCalls);
      expect(richEd.textContent).toBe('是');
      expect((updatePosSpy.mock.calls[syncCalls - 1][0] as DOMRect)?.top).toBe(100);

      // Flush microtask queue: async framework updates DOM, then controller repositions drum
      await Promise.resolve();
      await Promise.resolve();

      expect(richEd.textContent).toBe(nextCandidate);
      expect(updatePosSpy.mock.calls.length).toBe(syncCalls + 1);
      const lastRectArg = updatePosSpy.mock.calls[updatePosSpy.mock.calls.length - 1][0] as DOMRect;
      expect(lastRectArg?.top).toBe(260);
    } finally {
      richEd.removeEventListener('beforeinput', onAsyncBeforeInput);
      document.execCommand = origExec;
      if (hadGetClientRects) {
        rangeProto.getClientRects = origGetClientRects;
      } else {
        delete rangeProto.getClientRects;
      }
      updatePosSpy.mockRestore();
    }
  });

  it('scopes clauseHistory per <p> block, normalizes canonical host, isolates Layer 2 patches, and aborts detached blocks', async () => {
    controller.destroy();
    const receivedReqs: RescoreRequest[] = [];
    const pendingResolvers: Array<(val: { requestId: string; backendUsed: 'openjev'; latencyMs: number; patches: Array<{ segmentId: string; newText: string; confidence: number }> }) => void> = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 10,
      serializeOpenJevQueue: false,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 5,
      },
      rescoreTransport: (req) => {
        receivedReqs.push(req);
        if (receivedReqs.length <= 2) {
          return new Promise((resolve) => {
            pendingResolvers.push(resolve);
          });
        }
        return Promise.resolve({
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 2,
          patches: [],
        });
      },
    });
    await controller.init();

    const richEd = document.getElementById('rich-ed') as HTMLElement;
    richEd.innerHTML = '<p><span></span></p><p></p><p></p>';
    const [p1, p3, p2] = Array.from(richEd.querySelectorAll('p'));
    const innerSpan = p1.querySelector('span')!;

    const sel = window.getSelection()!;
    const setCaret = (node: Node, offset: number) => {
      const r = document.createRange();
      r.setStart(node, offset);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };

    // Focus inner child <span>/block instead of host directly -> canonical host normalization
    setCaret(innerSpan, 0);
    p1.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(p1, 'womf');
    expect(p1.textContent).toBe('我们');

    // Wait for req #1 (p1) to enter flight before switching blocks
    for (let i = 0; i < 20 && pendingResolvers.length < 1; i++) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(pendingResolvers.length).toBe(1);

    // Block p3 gets its own clause + req #2 (to later test detached-block Layer 2 abort)
    setCaret(p3, 0);
    p3.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(p3, 'womf');
    expect(p3.textContent).toBe('我们');
    for (let i = 0; i < 20 && pendingResolvers.length < 2; i++) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(pendingResolvers.length).toBe(2);

    // Switch to <p> #2 and type "nihc" -> "你好" while clause #1 stays in p1
    setCaret(p2, 0);
    p2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(p2, 'nihc');
    expect(p2.textContent).toBe('你好');

    const clauses = controller.getTrackedClauses(richEd);
    expect(clauses.length).toBe(3);
    const p1Clause = clauses.find((c) => c.blockElement === p1)!;
    const p3Clause = clauses.find((c) => c.blockElement === p3)!;
    const p2Clause = clauses.find((c) => c.blockElement === p2)!;
    expect(p1Clause).toBeTruthy();
    expect(p3Clause).toBeTruthy();
    expect(p2Clause).toBeTruthy();

    // ReselectBar inside p2 opens p2's character ("好"), never p1's
    fireKey(p2, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().raw).toBe('hc');
    fireKey(p2, 'Escape');

    // Resolving Layer 2 patch on p1Clause updates p1 without touching p2 or moving caret out of p2!
    const p1Alt =
      p1Clause.segments[0].alternatives.find((a) => a !== p1Clause.segments[0].text) ??
      p1Clause.segments[0].text;
    const expectedP1 = p1Alt + p1Clause.segments.slice(1).map((s) => s.text).join('');
    pendingResolvers[0]({
      requestId: receivedReqs[0].requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [{ segmentId: 'seg-0', newText: p1Alt, confidence: 0.99 }],
    });
    await new Promise((r) => setTimeout(r, 30));
    expect(p1.textContent).toBe(expectedP1);
    expect(p2.textContent).toBe('你好');
    expect(EditorAdapter.getActiveBlock(richEd)).toBe(p2);

    // Detach p3 and resolve its Layer 2 patch -> must abort safely without mutating p2!
    p3.remove();
    const p3Alt =
      p3Clause.segments[0].alternatives.find((a) => a !== p3Clause.segments[0].text) ?? '我';
    pendingResolvers[1]({
      requestId: receivedReqs[1].requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [{ segmentId: 'seg-0', newText: p3Alt, confidence: 0.99 }],
    });
    await new Promise((r) => setTimeout(r, 30));
    expect(p2.textContent).toBe('你好');

    // Clicking back into p1 at start (|我们) + Shift opens p1's first char ('wo'),
    // and after first char (我|们) opens p1's second char ('mf') per Look-Right-First
    const p1Text = p1.firstChild as Text;
    setCaret(p1Text, 0);
    document.dispatchEvent(new Event('selectionchange'));
    fireKey(richEd, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().raw).toBe('wo');
    fireKey(richEd, 'Escape');

    setCaret(p1Text, 1);
    document.dispatchEvent(new Event('selectionchange'));
    fireKey(richEd, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().raw).toBe('mf');
    fireKey(richEd, 'Escape');

    // Re-focus p2 and confirm ReselectBar still targets 'hc' cleanly
    setCaret(p2.firstChild as Text, 2);
    expect(() => fireKey(p2, 'Shift')).not.toThrow();
    expect(controller.getReselectBar().getState().raw).toBe('hc');
  });

  it('commits "da " as Chinese after Space, preserves "大" history through "for example.", salvages native edits, honors boundary precedence, and preserves zh on eviction', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. "vege da for example." -> trailing period converts to "。" in Chinese sentence context with '大' cleanly reselectable
    typeString(input, 'vege');
    fireKey(input, ' ');
    typeString(input, 'da');
    fireKey(input, ' ');
    typeString(input, 'for example');
    const dotEv = fireKey(input, '.');
    expect(dotEv.defaultPrevented).toBe(true);
    expect(input.value).toBe('这个 大 for example。');

    const daEnd = input.value.indexOf('大') + 1;
    input.setSelectionRange(daEnd, daEnd);
    fireKey(input, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().raw).toBe('da');
    fireKey(input, 'Escape');

    // 2. Native edit salvage + >100 char offset shift in mixed clause
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(area, 'wo');
    fireKey(area, 'R', { shiftKey: true });
    typeString(area, 'eact');
    fireKey(area, '.');
    expect(area.value).toBe('我 React。');

    // Simulate user prepending 120 chars AND replacing trailing "React." with "Vue!"
    area.value = `${'x'.repeat(120)}我 Vue!`;
    area.setSelectionRange(121, 121);
    fireKey(area, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().raw).toBe('wo');
    fireKey(area, 'Escape');

    // 3. Look-Right-First boundary precedence: "我们|你好" -> caret at offset 2 selects '你' (right of caret), NOT '们'
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'womf');
    fireKey(area, 'Enter');
    typeString(area, 'nihc');
    fireKey(area, 'Enter');
    expect(area.value).toBe('我们你好');

    area.setSelectionRange(2, 2);
    fireKey(area, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().raw).toBe('ni');
    fireKey(area, 'Escape');

    // 4. Capacity (300) & Chinese-preserving eviction:
    // Record 1 Chinese clause + 305 English clauses on a fresh editable
    const ce = document.getElementById('rich-ed') as HTMLElement;
    ce.focus();
    ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(ce, 'womf.');
    for (let i = 0; i < 305; i++) {
      typeString(ce, 'test ');
      fireKey(ce, 'Enter');
    }
    const tracked = controller.getTrackedClauses(ce);
    expect(tracked.length).toBeLessThanOrEqual(300);
    expect(tracked.some((c) => c.segments.some((s) => s.lang === 'zh' && s.text === '我们'))).toBe(true);
  });

  it('Fix 3, 5, 6 E2E: phrase growth evicts short Chinese override, ghostKey cancels stale rescore timer, and ReselectBar recovers fgeng into UserLexicon', async () => {
    const sentReqs: RescoreRequest[] = [];
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      learningFlushDelayMs: 20,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 35,
      },
      rescoreTransport: async (req) => {
        sentReqs.push(req);
        if (req.segments.length === 1 && req.segments[0].raw === 'lk') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 2,
            patches: [{ segmentId: req.segments[0].id, newText: '令', confidence: 0.9 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 2, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. Fix 3 + Fix 5 ghostKey timer cancel:
    // Type 'lk' -> AI resolves '令'; start next syllable with ghostKey 'w' (within rescoreDelayMs after re-typing) ->
    // verify ghostKey clears pending rescoreTimer, and completing 'wd' decodes '另外' bypassing '令' override!
    typeString(input, 'lk');
    await new Promise((r) => setTimeout(r, 70));
    expect(input.value).toBe('令');

    typeString(input, 'wd');
    expect(input.value).toBe('另外');
    expect(controller.getActiveClause()!.aiOverrides.some((o) => o.raw === 'lk')).toBe(false);

    // Hold 'w' right after 'lkwd' starts ghostKey and cancels rescoreTimer cleanly
    const countBeforeGhost = sentReqs.length;
    fireKey(input, 'w');
    expect(controller.getActiveClause()!.ghostKey).toBe('w');
    await new Promise((r) => setTimeout(r, 60));
    expect(sentReqs.length).toBe(countBeforeGhost);
    fireKey(input, 'o');
    expect(input.value).toBe('另外我');

    // 2. Fix 6: fgeng -> 风嗯g -> Shift on trailing 'g' opens ReselectBar with 'fgeng' -> records UserLexicon!
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);

    typeString(input, 'fgeng');
    expect(input.value).toBe('风嗯g');

    fireKey(input, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    const barOpts = controller.getReselectBar().getState().candidates;
    expect(barOpts).toContain('fgeng');

    // Single Shift tap already auto-selects whole-token 'fgeng'; Enter confirms and learns into UserLexicon
    expect(input.value).toBe('fgeng');
    fireKey(input, 'Enter');

    await new Promise((r) => setTimeout(r, 50));
    controller.flushPendingLearnings(true);
    expect(controller.getDecoder().getUserLexicon().hasLearnedWord('fgeng', 'fgeng')).toBe(true);
    expect(controller.getDecoder().getUserLexicon().hasLearnedWord('fg', 'fg')).toBe(false);

    // Subsequent typing of 'fgeng' renders 'fgeng' verbatim via UserLexicon without needing Shift!
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'fgeng');
    expect(input.value).toBe('fgeng');
  }, 15_000);

  it('replaces earlier mixed EN+ZH words in place on Lexical/Slate-style contenteditable, preserves clause.renderedText on synchronousMismatch, and avoids double replaceRange on needRenderBeforeCommit Space', async () => {
    const installLexicalMock = (ce: HTMLElement, mode: 'sync' | 'async') => {
      let cached = { start: 0, end: 0 };
      let beforeInputCalls = 0;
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
      const applyEdit = (start: number, end: number, inserted: string) => {
        const p = ce.querySelector('p')!;
        const txt = getText();
        const nextText = txt.slice(0, start) + inserted + txt.slice(end);
        const nextCaret = start + inserted.length;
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
      const onBeforeInput = (ev: Event) => {
        beforeInputCalls++;
        ev.preventDefault();
        const inputEv = ev as InputEvent;
        const inserted = inputEv.inputType === 'deleteContentBackward' ? '' : (inputEv.data ?? '');
        const snapStart = cached.start;
        const snapEnd = cached.end;
        if (mode === 'sync') {
          applyEdit(snapStart, snapEnd, inserted);
        } else {
          queueMicrotask(() => applyEdit(snapStart, snapEnd, inserted));
        }
      };
      document.addEventListener('selectionchange', syncFromDomSel);
      ce.addEventListener('beforeinput', onBeforeInput);
      const origExec = document.execCommand;
      document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
        const bie = new InputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          inputType: cmd === 'delete' ? 'deleteContentBackward' : 'insertText',
          data: cmd === 'delete' ? '' : (val ?? ''),
        });
        ce.dispatchEvent(bie);
        return !bie.defaultPrevented;
      }) as unknown as typeof document.execCommand;
      return {
        getBeforeInputCalls: () => beforeInputCalls,
        resetBeforeInputCalls: () => {
          beforeInputCalls = 0;
        },
        getCached: () => ({ ...cached }),
        cleanup: () => {
          document.removeEventListener('selectionchange', syncFromDomSel);
          ce.removeEventListener('beforeinput', onBeforeInput);
          document.execCommand = origExec;
        },
      };
    };

    const richEd = document.getElementById('rich-ed') as HTMLElement;
    richEd.innerHTML = '<p><br></p>';
    richEd.focus();
    const sel = window.getSelection()!;
    const setCaretInP = (offset: number) => {
      const p = richEd.querySelector('p')!;
      const r = document.createRange();
      if (p.firstChild) {
        r.setStart(p.firstChild, offset);
      } else {
        r.setStart(p, 0);
      }
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
      document.dispatchEvent(new Event('selectionchange'));
    };

    // 1. Sync Lexical mock: sentence-start mixed EN+ZH ("is 是我的" -> "is 时我的", and "code 有 bug" -> "错的 有 bug")
    const syncMock = installLexicalMock(richEd, 'sync');
    try {
      setCaretInP(0);
      richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(richEd, 'is uiwode');
      expect(richEd.querySelector('p')!.textContent).toBe('is 是我的');

      // Move caret right before '是' (offset 3: "is |是我的") and switch candidate via ReselectBar
      setCaretInP(3);
      fireKey(richEd, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      let pickedShi = false;
      for (let i = 0; i < 10; i++) {
        fireKey(richEd, 'ArrowDown');
        const txt = richEd.querySelector('p')!.textContent ?? '';
        if (txt !== 'is 是我的' && txt.startsWith('is ') && txt.endsWith('我的')) {
          pickedShi = true;
          break;
        }
      }
      expect(pickedShi).toBe(true);
      const correctedMid = richEd.querySelector('p')!.textContent!;
      expect(correctedMid.endsWith('我的')).toBe(true);
      fireKey(richEd, 'Enter');

      // Move caret back to end and continue typing -> must append at end, not inside corrected word
      setCaretInP(correctedMid.length);
      typeString(richEd, 'le');
      expect(richEd.querySelector('p')!.textContent).toBe(`${correctedMid}了`);

      // Test "code 有 bug" <-> "错的 有 bug" (sentence-start correction replaces in place)
      richEd.innerHTML = '<p><br></p>';
      setCaretInP(0);
      fireKey(richEd, 'Enter'); // commit prior clause cleanly
      typeString(richEd, 'code yz bug');
      expect(richEd.querySelector('p')!.textContent).toBe('错的 有 bug');

      // Move caret onto "错的" (offset 2), switch to "code" via Tab + digit key -> "code 有 bug"
      setCaretInP(2);
      fireKey(richEd, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      const pickedCode = pickCharCandidate(
        richEd,
        controller.getReselectBar(),
        'en',
        (t) => t === 'code'
      );
      expect(pickedCode).toBe(true);
      expect(richEd.querySelector('p')!.textContent).toBe('code 有 bug');

      // Now switch "code" -> "错的" in "code 有 bug" via ReselectBar in place!
      setCaretInP(4);
      fireKey(richEd, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      let pickedCuoDe = richEd.querySelector('p')!.textContent === '错的 有 bug';
      for (let i = 0; !pickedCuoDe && i < 10; i++) {
        fireKey(richEd, 'ArrowDown');
        if (richEd.querySelector('p')!.textContent === '错的 有 bug') {
          pickedCuoDe = true;
          break;
        }
      }
      expect(pickedCuoDe).toBe(true);
      fireKey(richEd, 'Enter');
      expect(richEd.querySelector('p')!.textContent).toBe('错的 有 bug');
      expect(syncMock.getCached()).toEqual({ start: 2, end: 2 });
    } finally {
      syncMock.cleanup();
    }

    // 2. synchronousMismatch: broken editor appends instead of replacing -> replaceRange returns false & clause.renderedText stays intact!
    richEd.innerHTML = '<p><br></p>';
    setCaretInP(0);
    fireKey(richEd, 'Enter');
    typeString(richEd, 'womf');
    expect(richEd.textContent).toBe('我们');
    const womfClause = controller.getActiveClause()!;
    expect(womfClause.renderedText).toBe('我们');

    const onBrokenBeforeInput = (ev: Event) => {
      ev.preventDefault();
      const p = richEd.querySelector('p')!;
      p.textContent = `${p.textContent ?? ''}错`;
    };
    richEd.addEventListener('beforeinput', onBrokenBeforeInput);
    const origExec = document.execCommand;
    document.execCommand = vi.fn((_cmd: string, _ui?: boolean, val?: string) => {
      richEd.dispatchEvent(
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
      fireKey(richEd, ' ', { altKey: true, code: 'Space' });
      expect(controller.getReselectBar().isVisible()).toBe(true);
      fireKey(richEd, '2');
      // DOM was mutated to '我们错' (mismatched), so replaceRange returned false:
      // no raw DOM double-insert, and clause.renderedText stayed '我们'!
      expect(richEd.querySelector('p')!.textContent).toBe('我们错');
      expect(womfClause.renderedText).toBe('我们');
    } finally {
      richEd.removeEventListener('beforeinput', onBrokenBeforeInput);
      document.execCommand = origExec;
    }

    // 3. Async Lexical mock: handleSpaceKey with needRenderBeforeCommit === true ("vege da ") fires ONLY 1 beforeinput!
    richEd.innerHTML = '<p><br></p>';
    const asyncMock = installLexicalMock(richEd, 'async');
    try {
      setCaretInP(0);
      richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      const flush = async () => {
        await Promise.resolve();
        await Promise.resolve();
      };

      for (const ch of 'vege') {
        fireKey(richEd, ch);
        await flush();
      }
      expect(richEd.querySelector('p')!.textContent).toBe('这个');

      fireKey(richEd, ' ');
      await flush();
      expect(richEd.querySelector('p')!.textContent).toBe('这个 ');

      for (const ch of 'da') {
        fireKey(richEd, ch);
        await flush();
      }
      expect(richEd.querySelector('p')!.textContent).toBe('这个 da');

      // Press Space on "da" -> needRenderBeforeCommit === true -> MUST execute only 1 atomic replaceRange/beforeinput!
      asyncMock.resetBeforeInputCalls();
      fireKey(richEd, ' ');
      expect(asyncMock.getBeforeInputCalls()).toBe(1);
      await flush();

      expect(richEd.querySelector('p')!.textContent).toBe('这个 大 ');
      expect(EditorAdapter.getTextAndCaret(richEd)).toEqual({
        text: '这个 大 ',
        caretOffset: 5,
      });

      for (const ch of 'bug') {
        fireKey(richEd, ch);
        await flush();
      }
      expect(richEd.querySelector('p')!.textContent).toBe('这个 大 bug');
    } finally {
      asyncMock.cleanup();
    }
  });

  it('suppresses onSelectionChange across ALL replaceRange paths and adjusts nextCaret when writeClauseToDom re-anchors', () => {
    const ce = document.getElementById('rich-ed') as HTMLElement;
    ce.innerHTML = '<p><br></p>';
    ce.focus();
    const sel = window.getSelection()!;
    const setCaret = (node: Node, offset: number) => {
      const r = document.createRange();
      r.setStart(node, offset);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    setCaret(ce.querySelector('p')!, 0);
    ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Spy on controller's internal suppressSelectionSync whenever synchronous selectionchange fires
    const observedSuppressStates: boolean[] = [];
    const syncSpy = () => {
      observedSuppressStates.push(
        (controller as unknown as { suppressSelectionSync: boolean }).suppressSelectionSync
      );
    };
    document.addEventListener('selectionchange', syncSpy);

    try {
      // Path 1: writeClauseToDom (typing & preview step)
      observedSuppressStates.length = 0;
      typeString(ce, 'name');
      expect(observedSuppressStates.length).toBeGreaterThan(0);
      expect(observedSuppressStates.every(Boolean)).toBe(true);

      // Preview replacement via applyPreviewOption triggers synchronous selectionchange inside replaceRange;
      // ArrowDown only flips pages now. previewSession must NOT close on either!
      fireKey(ce, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      fireKey(ce, 'ArrowDown');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      observedSuppressStates.length = 0;
      const previewSess = (
        controller as unknown as {
          previewSession: { previewIndex: number; centerIndex: number; options: unknown[] };
          applyPreviewOption: (s: unknown, idx: number) => void;
        }
      );
      const nextIdx =
        previewSess.previewSession.previewIndex === previewSess.previewSession.centerIndex
          ? Math.min(
              previewSess.previewSession.options.length - 1,
              previewSess.previewSession.centerIndex + 1
            )
          : previewSess.previewSession.centerIndex;
      previewSess.applyPreviewOption(previewSess.previewSession, nextIdx);
      expect(observedSuppressStates.length).toBeGreaterThan(0);
      expect(observedSuppressStates.every(Boolean)).toBe(true);
      expect(controller.getReselectBar().isVisible()).toBe(true);
      fireKey(ce, 'Escape');

      // Path 2: handleSpaceKey (needRenderBeforeCommit === false, needRenderBeforeCommit === true, and double-space)
      ce.innerHTML = '<p><br></p>';
      setCaret(ce.querySelector('p')!, 0);
      fireKey(ce, 'Enter');
      typeString(ce, 'vege');
      observedSuppressStates.length = 0;
      fireKey(ce, ' ');
      expect(observedSuppressStates.length).toBeGreaterThan(0);
      expect(observedSuppressStates.every(Boolean)).toBe(true);

      // needRenderBeforeCommit === true ("da ")
      typeString(ce, 'da');
      observedSuppressStates.length = 0;
      fireKey(ce, ' ');
      expect(observedSuppressStates.length).toBeGreaterThan(0);
      expect(observedSuppressStates.every(Boolean)).toBe(true);
      expect(ce.querySelector('p')!.textContent).toBe('这个 大 ');

      // double-space branch in handleSpaceKey (space token with trailingSpace === false)
      typeString(ce, 'react ');
      const spaceClause = controller.getActiveClause()!;
      spaceClause.trailingSpace = false;
      observedSuppressStates.length = 0;
      fireKey(ce, ' ');
      expect(observedSuppressStates.length).toBeGreaterThan(0);
      expect(observedSuppressStates.every(Boolean)).toBe(true);

      // Path 3: handlePunctuationKey outside active clause
      observedSuppressStates.length = 0;
      typeString(ce, 'womf');
      fireKey(ce, 'Enter'); // commit active clause so next '.' hits outside-active-clause path
      observedSuppressStates.length = 0;
      fireKey(ce, '.');
      expect(observedSuppressStates.length).toBeGreaterThan(0);
      expect(observedSuppressStates.every(Boolean)).toBe(true);
      expect(ce.querySelector('p')!.textContent!.endsWith('我们。')).toBe(true);

      // Path 4: commitActiveClause(true) with hadUnrenderedSpace
      ce.innerHTML = '<p><br></p>';
      setCaret(ce.querySelector('p')!, 0);
      fireKey(ce, 'Enter');
      typeString(ce, 'womf');
      const unrenderedClause = controller.getActiveClause()!;
      unrenderedClause.tokens.push({ kind: 'space', raw: ' ' });
      unrenderedClause.trailingSpace = false;
      observedSuppressStates.length = 0;
      fireKey(ce, '1'); // triggers commitActiveClause(true)
      expect(observedSuppressStates.length).toBeGreaterThan(0);
      expect(observedSuppressStates.every(Boolean)).toBe(true);

      // Path 5: writeClauseToDom nextCaret adjustment when ensureClauseSyncedWithDom re-anchors clause
      ce.innerHTML = '<p><br></p>';
      setCaret(ce.querySelector('p')!, 0);
      fireKey(ce, 'Enter');
      typeString(ce, 'womf');
      expect(ce.querySelector('p')!.textContent).toBe('我们');
      fireKey(ce, ' ', { altKey: true, code: 'Space' });
      expect(controller.getReselectBar().isVisible()).toBe(true);

      // Simulate external DOM prefix insertion ("前缀：") before picking candidate '2' -> anchor shifts 0 -> 3!
      const p = ce.querySelector('p')!;
      p.textContent = '前缀：我们';
      setCaret(p.firstChild as Text, 5);

      fireKey(ce, '2');
      const updatedText = p.textContent ?? '';
      expect(updatedText.startsWith('前缀：我')).toBe(true);
      expect(updatedText).not.toBe('前缀：我们');
      // Target caret MUST be adjusted by +3 (offset 5, end of '我X'), NOT stuck at offset 2 inside '前缀：'!
      expect(EditorAdapter.getTextAndCaret(ce)?.caretOffset).toBe(5);
    } finally {
      document.removeEventListener('selectionchange', syncSpy);
    }
  });

  it('Finding #2: restricts salvage to read/reselect/cursor-sync entry points and cleans up state on non-prefix salvage', async () => {
    let resolveInFlight!: (r: {
      requestId: string;
      backendUsed: 'openjev';
      latencyMs: number;
      patches: Array<{ segmentId: string; newText: string; confidence?: number }>;
    }) => void;
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: () =>
        new Promise((resolve) => {
          resolveInFlight = resolve;
        }),
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'jbtmwomf');
    expect(input.value).toBe('今天我们');
    const clause = controller.getActiveClause()!;
    await new Promise((r) => setTimeout(r, 25));

    // Setup initialSnapshot, surfacedUserWords, and aiOverride on trailing 'womf' (4..8)
    clause.initialSnapshot = clause.segments.map((s) => ({
      raw: s.raw,
      text: s.text,
      lang: s.lang,
    }));
    clause.surfacedUserWords = [{ raw: 'jbtm', text: '今天', rawStart: 0, rawEnd: 4 }];
    clause.aiOverrides = [
      {
        rawStart: 0,
        rawEnd: 4,
        raw: 'jbtm',
        text: '今天',
        lang: 'zh',
        pass2Verified: true,
        hadRightContext: true,
        sourceRevision: clause.revision,
      },
      {
        rawStart: 4,
        rawEnd: 8,
        raw: 'womf',
        text: '我们',
        lang: 'zh',
        pass2Verified: true,
        hadRightContext: false,
        sourceRevision: clause.revision,
      },
    ];
    const revBeforeMutation = clause.revision;

    // Native edit drops leading '今天', leaving only '我们'
    input.value = '我们';
    input.setSelectionRange(2, 2);

    // 1. applyPatchesToClause must NOT salvage (allowSalvage = false) -> aborts cleanly without mutating clause or DOM!
    resolveInFlight({
      requestId: 'req-stale',
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [{ segmentId: 'seg-1', newText: '握们', confidence: 0.95 }],
    });
    await new Promise((r) => setTimeout(r, 30));
    expect(input.value).toBe('我们');
    expect(clause.segments.length).toBe(2);
    expect(clause.revision).toBe(revBeforeMutation);

    // 2. ensureClauseAtCaret (allowSalvage = true) performs non-prefix salvage and clears stale snapshot/surfacedUserWords
    fireKey(input, 'n'); // triggers ensureClauseAtCaret without opening ReselectBar (holds ghostKey 'n')
    expect(clause.ghostKey).toBe('n');
    expect(clause.segments.length).toBe(1);
    expect(clause.segments[0].id).toBe('seg-0');
    expect(clause.segments[0].text).toBe('我们');
    expect(clause.aiOverrides.length).toBe(1);
    expect(clause.aiOverrides[0]).toMatchObject({
      rawStart: 0,
      rawEnd: 4,
      raw: 'womf',
      text: '我们',
    });
    expect(clause.initialSnapshot).toBeUndefined();
    expect(clause.surfacedUserWords).toBeUndefined();
    expect(clause.revision).toBe(revBeforeMutation + 1);

    // Clear ghostKey, re-seed stale 2-segment snapshot, and test syncReselectBarWithCaret (allowSalvage = true)
    fireKey(input, 'Backspace'); // clears ghostKey
    expect(clause.ghostKey).toBe('');
    clause.initialSnapshot = [
      { raw: 'jbtm', text: '今天', lang: 'zh' },
      { raw: 'womf', text: '我们', lang: 'zh' },
    ];
    clause.surfacedUserWords = [{ raw: 'jbtm', text: '今天', rawStart: 0, rawEnd: 4 }];
    input.value = '前缀我们';
    input.setSelectionRange(4, 4);

    // Even if DOM matches '我们' via salvage or findClosestOccurrence, syncReselectBarWithCaret re-anchors cleanly;
    // test direct non-prefix salvage via syncReselectBarWithCaret with a 2-seg clause dropping leading '今天':
    typeString(input, 'nihc');
    const clause2 = controller.getActiveClause()!;
    const rev2 = clause2.revision;
    clause2.initialSnapshot = clause2.segments.map((s) => ({
      raw: s.raw,
      text: s.text,
      lang: s.lang,
    }));
    clause2.surfacedUserWords = [{ raw: 'womf', text: '我们', rawStart: 0, rawEnd: 4 }];
    input.value = '你好';
    input.setSelectionRange(2, 2);

    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(clause2.segments.map((s) => ({ id: s.id, text: s.text }))).toEqual([
      { id: 'seg-0', text: '你好' },
    ]);
    // Stale 2-segment snapshot & 'womf' surfacedUserWords were cleared by salvage, then freshly re-captured for '你好' only!
    expect(clause2.initialSnapshot).toEqual([{ raw: 'nihc', text: '你好', lang: 'zh' }]);
    expect(clause2.surfacedUserWords).toEqual([]);
    expect(clause2.revision).toBe(rev2 + 1);
    fireKey(input, 'Escape');
  });

  it('Finding #8: never rebinds detached Clause 1 blockElement to user current block p2 during out-of-band patch', async () => {
    const resolvers: Array<(res: {
      requestId: string;
      backendUsed: 'openjev';
      latencyMs: number;
      patches: Array<{ segmentId: string; newText: string; confidence?: number }>;
    }) => void> = [];
    const reqs: RescoreRequest[] = [];

    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) => {
        reqs.push(req);
        return new Promise((resolve) => resolvers.push(resolve));
      },
    });
    await controller.init();

    const richEd = document.getElementById('rich-ed') as HTMLElement;
    richEd.innerHTML = '<p><br></p><p><br></p>';
    const [p1, p2] = Array.from(richEd.querySelectorAll('p'));
    const sel = window.getSelection()!;
    const setCaret = (node: Node, offset: number) => {
      const r = document.createRange();
      r.setStart(node, offset);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };

    setCaret(p1, 0);
    p1.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(p1, 'womf');
    expect(p1.textContent).toBe('我们');
    for (let i = 0; i < 20 && resolvers.length < 1; i++) {
      await new Promise((r) => setTimeout(r, 10));
    }
    expect(resolvers.length).toBe(1);

    // Move caret to p2 and type in p2
    setCaret(p2, 0);
    p2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(p2, 'nihc');
    expect(p2.textContent).toBe('你好');

    const p1Clause = controller.getTrackedClauses(richEd).find((c) => c.blockElement === p1)!;
    expect(p1Clause).toBeTruthy();

    // Simulate a rich editor detaching p1 right during out-of-band patch beforeinput
    const onBeforeInput = () => {
      p1.remove();
    };
    richEd.addEventListener('beforeinput', onBeforeInput);
    const origExec = document.execCommand;
    document.execCommand = vi.fn(() => {
      richEd.dispatchEvent(new Event('beforeinput', { bubbles: true }));
      return false;
    }) as unknown as typeof document.execCommand;

    try {
      const p1Alt =
        p1Clause.segments[0].alternatives.find((a) => a !== p1Clause.segments[0].text) ?? '握';
      resolvers[0]({
        requestId: reqs[0].requestId,
        backendUsed: 'openjev',
        latencyMs: 5,
        patches: [{ segmentId: 'seg-0', newText: p1Alt, confidence: 0.99 }],
      });
      await new Promise((r) => setTimeout(r, 30));

      // p1Clause.blockElement MUST remain detached p1 and NEVER steal p2!
      expect(p1Clause.blockElement).toBe(p1);
      expect(p2.textContent).toBe('你好');
    } finally {
      richEd.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
    }
  });

  it('Finding #10a & #10b: cancels rescoreTimer on Option-A Backspace ghostKey and backspaces 5-letter EN words with 4-letter Xiaohe prefixes 1 char at a time', async () => {
    const sentReqs: RescoreRequest[] = [];
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 25,
      },
      rescoreTransport: async (req) => {
        sentReqs.push(req);
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 10a: Option-A Backspace restoring ghostKey on non-empty clause must NOT schedule Layer 2!
    let clock = 10_000;
    const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => clock);
    try {
      typeString(input, 'womfni');
      expect(input.value).toBe('我们你');
      const countBeforeBs = sentReqs.length;
      clock += 100; // < 1000ms -> Option-A splits 'ni' to ghostKey 'n'
      fireKey(input, 'Backspace');
      expect(input.value).toBe('我们');
      expect(controller.getActiveClause()!.ghostKey).toBe('n');
      await new Promise((r) => setTimeout(r, 60));
      expect(sentReqs.length).toBe(countBeforeBs);
    } finally {
      nowSpy.mockRestore();
    }

    // 10b: 5-letter English words with 4-letter Xiaohe prefixes backspace 1 char at a time
    fireKey(input, 'Escape');
    fireKey(input, 'Enter');

    for (const word of ['water', 'major', 'panel']) {
      input.value = '';
      input.setSelectionRange(0, 0);
      typeString(input, word);
      expect(input.value).toBe(word);
      const expectedSteps = [
        word.slice(0, 4),
        word.slice(0, 3),
        word.slice(0, 2),
        word.slice(0, 1),
        '',
      ];
      for (const expectedStep of expectedSteps) {
        fireKey(input, 'Backspace');
        if (expectedStep.length > 0) {
          expect(controller.getActiveClause()!.tokens[0]?.raw).toBe(expectedStep);
        } else {
          expect(controller.getActiveClause()).toBeNull();
        }
      }
      expect(input.value).toBe('');
    }
  });

  it('E2E: keeps casing-only EN silent to underlines/auto-popup while allowing Shift, protects Build/Settings/Today & React/Gemini/Ollama, and prevents 1 ArrowUp wipe on womfysreact', async () => {
    controller.destroy();
    document.body.innerHTML = `
      <h1>Build Settings Today</h1>
      <p>GEMINI OLLAMA REACT</p>
      <input id="single-input" type="text" />
      <div id="rich-ed" contenteditable="true"></div>
    `;

    const mockHighlights = new Map<string, unknown>();
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    const origCSS = (globalThis as unknown as { CSS?: unknown }).CSS;
    const origHighlight = (globalThis as unknown as { Highlight?: unknown }).Highlight;
    (globalThis as unknown as { CSS: unknown }).CSS = { highlights: mockHighlights };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    try {
      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'heuristic',
          rescoreDelayMs: 10,
        },
      });
      await controller.init();

      const richEd = document.getElementById('rich-ed') as HTMLDivElement;
      richEd.focus();
      const sel = window.getSelection()!;
      const initR = document.createRange();
      initR.setStart(richEd, 0);
      initR.collapse(true);
      sel.removeAllRanges();
      sel.addRange(initR);
      richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // 1. "we should build settings today" stays lowercase with ZERO dotted underlines
      typeString(richEd, 'we should build settings today');
      expect(richEd.textContent).toBe('we should build settings today');
      expect(mockHighlights.has('voidinput-uncertain')).toBe(false);

      // 2. Moving caret onto "build" does NOT auto-popup ReselectBar, while manual Shift DOES open it
      const textNode = richEd.firstChild as Text;
      const moveR = document.createRange();
      moveR.setStart(textNode, 12); // inside "build"
      moveR.collapse(true);
      sel.removeAllRanges();
      sel.addRange(moveR);
      fireKey(richEd, 'ArrowLeft');
      document.dispatchEvent(new Event('selectionchange'));
      expect(controller.getReselectBar().isVisible()).toBe(false);

      fireKey(richEd, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(controller.getReselectBar().getState().candidates).toContain('Build');
      fireKey(richEd, 'Escape');

      // 3. Input field: Shift-typed "React" on page with "REACT" + "gemini ollama" on "GEMINI OLLAMA" + "womfysreact" 1 ArrowUp
      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      for (const ch of 'React') {
        fireKey(input, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
      }
      expect(input.value).toBe('React');

      fireKey(input, 'Enter');
      input.value = '';
      input.setSelectionRange(0, 0);
      typeString(input, 'gemini ollama');
      expect(input.value).toBe('Gemini Ollama');

      fireKey(input, 'Enter');
      input.value = '';
      input.setSelectionRange(0, 0);
      typeString(input, 'womfysreact');
      expect(input.value).toBe('我们用 React');

      // Caret on "React": Shift 1-tap flips "React" -> "react" immediately, NEVER wipes to "womfysreact"
      fireKey(input, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(input.value).toBe('我们用 react');
      fireKey(input, 'Escape');
      expect(input.value).toBe('我们用 React');

      // Caret on "我们" (我|们用 React): Shift + Tab -> pick "womf", NEVER wipes to "womfysreact"
      input.setSelectionRange(1, 1);
      fireKey(input, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(
        pickCharCandidate(input, controller.getReselectBar(), 'en', (t) => t.includes('womf'))
      ).toBe(true);
      expect(input.value).not.toBe('womfysreact');
      expect(input.value).toContain('womf');
      expect(input.value).toContain('React');
    } finally {
      (globalThis as unknown as { CSS?: unknown }).CSS = origCSS;
      (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
    }
  });

  it('E2E: keeps manage/core/docs & gemini/nano silent to underlines/auto-popup/non-OpenJev SLM while still evaluated by OpenJev Pass 2, and protects woysbuild/woysReact from 1-ArrowUp wipe', async () => {
    controller.destroy();
    document.body.innerHTML = `
      <h1>Manage Core Docs Build</h1>
      <p>GEMINI NANO</p>
      <input id="single-input" type="text" />
      <div id="rich-ed" contenteditable="true"></div>
    `;

    const mockHighlights = new Map<string, unknown>();
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    const origCSS = (globalThis as unknown as { CSS?: unknown }).CSS;
    const origHighlight = (globalThis as unknown as { Highlight?: unknown }).Highlight;
    (globalThis as unknown as { CSS: unknown }).CSS = { highlights: mockHighlights };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    const sentReqs: RescoreRequest[] = [];
    const chromeMock = {
      runtime: {
        sendMessage: vi.fn(async (msg: { type: string; payload: RescoreRequest }) => {
          if (msg.type === 'RESCORE_CLAUSE') {
            sentReqs.push(msg.payload);
            return {
              requestId: msg.payload.requestId,
              backendUsed: msg.payload.settings.aiBackend,
              latencyMs: 2,
              patches: [],
            };
          }
          return undefined;
        }),
      },
    };
    (globalThis as unknown as { chrome?: unknown }).chrome = chromeMock;

    try {
      // 1. Non-OpenJev SLM ('ollama'): casing-only EN ("we manage core docs", "gemini nano")
      //    has NO dotted underline, NO auto-popup, and NO non-OpenJev SLM call
      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'ollama',
          rescoreDelayMs: 10,
        },
      });
      await controller.init();

      const richEd = document.getElementById('rich-ed') as HTMLDivElement;
      richEd.focus();
      const sel = window.getSelection()!;
      const initR = document.createRange();
      initR.setStart(richEd, 0);
      initR.collapse(true);
      sel.removeAllRanges();
      sel.addRange(initR);
      richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(richEd, 'we manage core docs');
      expect(richEd.textContent).toBe('we manage core docs');
      expect(mockHighlights.has('voidinput-uncertain')).toBe(false);
      await new Promise((r) => setTimeout(r, 40));
      expect(sentReqs.length).toBe(0);

      const textNode = richEd.firstChild as Text;
      const moveR = document.createRange();
      moveR.setStart(textNode, 5); // inside "manage"
      moveR.collapse(true);
      sel.removeAllRanges();
      sel.addRange(moveR);
      fireKey(richEd, 'ArrowLeft');
      document.dispatchEvent(new Event('selectionchange'));
      expect(controller.getReselectBar().isVisible()).toBe(false);

      fireKey(richEd, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(controller.getReselectBar().getState().candidates).toContain('Manage');
      fireKey(richEd, 'Escape');

      // 2. OpenJev backend: "gemini nano" STILL has no underline/auto-popup, AND IS evaluated by OpenJev Pass 2
      controller.destroy();
      sentReqs.length = 0;
      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
      });
      await controller.init();

      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(input, 'gemini nano');
      expect(input.value).toBe('Gemini Nano');
      await new Promise((r) => setTimeout(r, 40));
      expect(sentReqs.length).toBe(1);

      // 3. "woysbuild" ("我用 build"), "woysReact" ("我用 React"), and "fgeng" Shift-tap behavior
      fireKey(input, 'Enter');
      input.value = '';
      input.setSelectionRange(0, 0);
      typeString(input, 'woysbuild');
      expect(input.value).toBe('我用 build');
      fireKey(input, 'Shift');
      expect(input.value).toBe('我用 Build');
      fireKey(input, 'Escape');
      expect(input.value).toBe('我用 build');

      input.setSelectionRange(0, 0); // caret on '我' (|我用 build)
      fireKey(input, 'Shift');
      expect(
        pickCharCandidate(input, controller.getReselectBar(), 'en', (t) => t === 'wo')
      ).toBe(true);
      expect(input.value).not.toBe('woysbuild');
      expect(input.value).toContain('wo');
      expect(input.value).toContain('build');

      fireKey(input, 'Enter');
      input.value = '';
      input.setSelectionRange(0, 0);
      for (const ch of 'woysReact') {
        fireKey(input, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
      }
      expect(input.value).toBe('我用 React');
      fireKey(input, 'Shift');
      expect(input.value).toBe('我用 react');
      fireKey(input, 'Escape');

      fireKey(input, 'Enter');
      input.value = '';
      input.setSelectionRange(0, 0);
      typeString(input, 'fgeng');
      fireKey(input, 'Shift');
      expect(input.value).toBe('fgeng');
    } finally {
      (globalThis as unknown as { CSS?: unknown }).CSS = origCSS;
      (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
      delete (globalThis as unknown as { chrome?: unknown }).chrome;
    }
  });

  it('Batch 3: prevents Lexical 2-char doubling, syncs delete-to-empty, and preserves <1000ms Backspace 韵母-only split across passive preview, foo(hc, and detached <p>', async () => {
    controller.destroy();
    document.body.innerHTML = `
      <h1>STW-GC Optimization</h1>
      <div id="rich-ed" contenteditable="true"><p><br></p></div>
      <input id="single-input" type="text" />
    `;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 10,
      settings: { defaultActive: true, rescoreDelayMs: 20 },
    });
    await controller.init();

    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    const sel = window.getSelection()!;
    let lexicalModel = '';
    let isDirty = false;
    let detachOnCommit = false;

    const syncDom = (caret: number) => {
      const oldP = ce.querySelector('p');
      const p = detachOnCommit || !oldP ? document.createElement('p') : oldP;
      if (lexicalModel.length === 0) {
        p.innerHTML = '<br>';
      } else {
        p.textContent = lexicalModel;
      }
      if (detachOnCommit && oldP) {
        ce.replaceChild(p, oldP);
      } else if (!oldP) {
        ce.innerHTML = '';
        ce.appendChild(p);
      }
      const r = document.createRange();
      if (p.firstChild && p.firstChild.nodeType === 3) {
        r.setStart(p.firstChild, Math.max(0, Math.min(caret, lexicalModel.length)));
      } else {
        r.setStart(p, 0);
      }
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
      isDirty = false;
    };

    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
      ev.preventDefault();
      let start = lexicalModel.length;
      let end = lexicalModel.length;
      if (sel.rangeCount > 0) {
        const r = sel.getRangeAt(0);
        start = r.startContainer.nodeType === 3 ? r.startOffset : 0;
        end = r.endContainer.nodeType === 3 ? r.endOffset : lexicalModel.length;
      }
      if (ie.inputType === 'deleteContentBackward') {
        lexicalModel = lexicalModel.slice(0, start) + lexicalModel.slice(end);
        queueMicrotask(() => syncDom(start));
      } else {
        const data = ie.data ?? '';
        lexicalModel = lexicalModel.slice(0, start) + data + lexicalModel.slice(end);
        queueMicrotask(() => syncDom(start + data.length));
      }
    };
    const onInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.data == null) return;
      isDirty = true;
      if (isDirty && ie.data.length > 1) {
        lexicalModel += ie.data;
      }
      lexicalModel += ie.data;
    };
    ce.addEventListener('beforeinput', onBeforeInput);
    ce.addEventListener('input', onInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      if (cmd === 'insertText' && typeof val === 'string') {
        ce.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: val }));
        return true;
      }
      if (cmd === 'delete') {
        ce.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'deleteContentBackward' }));
        return true;
      }
      return false;
    }) as unknown as typeof document.execCommand;

    const flush = async () => {
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    };

    let clock = 50_000;
    const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => clock);

    try {
      syncDom(0);
      ce.focus();
      ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // 1. Sentence-start 2-char words (is/at/as/af/gc) land ONCE with zero doubling
      for (const [typed, expected] of [
        ['is', 'is'],
        ['at', 'at'],
        ['as', 'as'],
        ['af', 'af'],
        ['gc', '高'],
      ] as const) {
        lexicalModel = '';
        syncDom(0);
        fireKey(ce, 'Enter'); // reset clause
        for (const ch of typed) {
          clock += 30;
          fireKey(ce, ch);
          await flush();
        }
        expect(lexicalModel).toBe(expected);
        expect(ce.textContent).toBe(expected);
      }

      // 2. Delete last Chinese char to empty syncs Lexical model to ''
      lexicalModel = '';
      syncDom(0);
      fireKey(ce, 'Enter');
      fireKey(ce, 'w');
      clock += 30;
      fireKey(ce, 'o');
      await flush();
      expect(lexicalModel).toBe('我');

      clock += 1200; // >= 1000ms -> whole char deletion to empty
      fireKey(ce, 'Backspace');
      await flush();
      expect(lexicalModel).toBe('');
      expect(ce.querySelector('p')!.innerHTML).toBe('<br>');

      // 3. Passively auto-opened previewSession (dirty === false) on uncertain '是'/'这'/'大'
      //    must NOT block < 1000ms Backspace 韵母-only split!
      for (const [syllable, expectedGhost] of [
        ['ui', 'u'],
        ['ve', 'v'],
        ['da', 'd'],
      ] as const) {
        lexicalModel = '';
        syncDom(0);
        fireKey(ce, 'Enter');
        for (const ch of syllable) {
          clock += 30;
          fireKey(ce, ch);
          await flush();
        }
        // Open Alt+Space passive preview (dirty === false) on uncertain char without clearing <1000ms timer
        clock += 100; // exceed suppressSelectionSyncUntil (80ms)
        fireKey(ce, ' ', { altKey: true, code: 'Space' });
        expect(controller.getReselectBar().isVisible()).toBe(true);
        expect((controller as unknown as { previewSession: { dirty: boolean } | null }).previewSession?.dirty).toBe(false);

        clock += 50; // total < 1000ms since landing
        fireKey(ce, 'Backspace');
        await flush();
        expect(controller.getReselectBar().isVisible()).toBe(false);
        expect(controller.getActiveClause()?.ghostKey).toBe(expectedGhost);
        expect(controller.getCaretIndicator().getState().ghostText).toBe(expectedGhost);
        expect(lexicalModel).toBe('');

        // Clear the remaining ghost initial before starting the next test iteration
        fireKey(ce, 'Backspace');
        await flush();
        expect(controller.getActiveClause()).toBeNull();
      }

      // 4. Dirty previewSession (user pressed ArrowDown) still confirms on Backspace
      lexicalModel = '';
      syncDom(0);
      fireKey(ce, 'Enter');
      for (const ch of 'ui') {
        clock += 30;
        fireKey(ce, ch);
        await flush();
      }
      fireKey(ce, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      fireKey(ce, 'ArrowDown');
      await flush();
      const picked = lexicalModel;
      expect(picked).not.toBe('是');
      clock += 50;
      fireKey(ce, 'Backspace');
      expect(controller.getReselectBar().isVisible()).toBe(false);
      expect(controller.getActiveClause()).toBeNull();

      // 5. Detached <p> replacement + foo(de -> foo(的 (with isClauseContinuingAsciiGlue === true)
      //    -> Backspace <1000ms splits to ghostKey 'd', and selectionchange echo does not wipe it!
      detachOnCommit = true;
      lexicalModel = 'foo(';
      syncDom(4);
      fireKey(ce, 'Enter');
      for (const ch of 'de') {
        clock += 30;
        fireKey(ce, ch);
        await flush();
      }
      expect(lexicalModel).toBe('foo(的');

      clock += 100; // < 1000ms
      fireKey(ce, 'Backspace');
      await flush();
      expect(lexicalModel).toBe('foo(');
      expect(controller.getActiveClause()?.ghostKey).toBe('d');
      expect(controller.getCaretIndicator().getState().ghostText).toBe('d');

      // Subsequent async selectionchange echo must not wipe ghostKey or activeClause
      clock += 100;
      document.dispatchEvent(new Event('selectionchange'));
      expect(controller.getActiveClause()?.ghostKey).toBe('d');
      expect(controller.getReselectBar().isVisible()).toBe(false);

      // Typing replacement 韵母 'a' -> foo(大
      clock += 30;
      fireKey(ce, 'a');
      await flush();
      expect(lexicalModel).toBe('foo(大');
    } finally {
      nowSpy.mockRestore();
      ce.removeEventListener('beforeinput', onBeforeInput);
      ce.removeEventListener('input', onInput);
      document.execCommand = origExec;
    }
  });

  it('Batch 3: defers committed contenteditable Layer 2 patches while typing, rebinds detached <p>, rolls back failed redecode, and shifts same-anchor clauses', async () => {
    controller.destroy();
    const pendingReqs: Array<{
      req: RescoreRequest;
      resolve: (res: {
        requestId: string;
        backendUsed: 'openjev';
        latencyMs: number;
        patches: Array<{ segmentId: string; newText: string; confidence: number }>;
      }) => void;
    }> = [];

    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 80,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) =>
        new Promise((resolve) => {
          pendingReqs.push({ req, resolve });
        }),
    });
    await controller.init();

    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    ce.innerHTML = '<p><br></p>';
    const sel = window.getSelection()!;
    let model = '';
    let caretModel = 0;

    const renderP = (detachOld: boolean) => {
      const oldP = ce.querySelector('p');
      const p = detachOld || !oldP ? document.createElement('p') : oldP;
      if (model === '') {
        p.innerHTML = '<br>';
      } else {
        p.textContent = model;
      }
      if (detachOld && oldP) {
        ce.replaceChild(p, oldP);
      } else if (!oldP) {
        ce.innerHTML = '';
        ce.appendChild(p);
      }
      const r = document.createRange();
      if (p.firstChild && p.firstChild.nodeType === 3) {
        r.setStart(p.firstChild, Math.max(0, Math.min(caretModel, model.length)));
      } else {
        r.setStart(p, 0);
      }
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };

    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
      ev.preventDefault();
      const r = sel.getRangeAt(0);
      const start = r.startContainer.nodeType === 3 ? r.startOffset : 0;
      const end = r.endContainer.nodeType === 3 ? r.endOffset : model.length;
      const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
      model = model.slice(0, start) + data + model.slice(end);
      caretModel = start + data.length;
      queueMicrotask(() => renderP(true));
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const flush = async () => {
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    };

    try {
      renderP(false);
      ce.focus();
      ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // 1. Type Clause 1 ("vegecode,") -> wait for Clause 1 Layer 2 request, then immediately start Clause 2 ("womf")
      for (const ch of 'vegecode') {
        fireKey(ce, ch);
        await flush();
      }
      expect(model).toBe('这个错的');
      fireKey(ce, ',');
      await flush();
      expect(model).toBe('这个错的，');

      for (let i = 0; i < 20 && pendingReqs.length < 1; i++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      expect(pendingReqs.length).toBeGreaterThanOrEqual(1);

      // Actively type Clause 2 ("womf") right before Clause 1 OpenJev patch arrives
      for (const ch of 'wo') {
        fireKey(ce, ch);
        await flush();
      }
      expect(model).toBe('这个错的，我');

      // Resolve Clause 1's OpenJev patch while user just typed in Clause 2 (< 80ms idle window)
      const c1Req = pendingReqs.find((r) => r.req.segments.some((s) => s.raw === 'code'))!;
      const codeSeg = c1Req.req.segments.find((s) => s.raw === 'code')!;
      c1Req.resolve({
        requestId: c1Req.req.requestId,
        backendUsed: 'openjev',
        latencyMs: 5,
        patches: [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.96 }],
      });
      await flush();

      // Must be DEFERRED while actively typing -> DOM still '这个错的，我' (NOT yanking selection to Clause 1!)
      expect(model).toBe('这个错的，我');

      // Continue typing "mf" -> lands cleanly at end of Clause 2!
      for (const ch of 'mf') {
        fireKey(ce, ch);
        await flush();
      }
      expect(model).toBe('这个错的，我们');

      // Wait for idlePatchWindowMs (80ms) -> deferred Clause 1 patch flushes cleanly!
      for (let i = 0; i < 20 && !model.includes('这个 code'); i++) {
        await new Promise((r) => setTimeout(r, 20));
        await flush();
      }
      expect(model).toBe('这个 code，我们');

      // 2. Detached <p> rebinding across clauseHistory: move caret onto '个' (offset 2) in recreated <p>
      const textNode = ce.querySelector('p')!.firstChild as Text;
      const moveR = document.createRange();
      moveR.setStart(textNode, 2);
      moveR.collapse(true);
      sel.removeAllRanges();
      sel.addRange(moveR);
      fireKey(ce, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      fireKey(ce, 'Escape');

      // 3. shiftSubsequentClauses shifts a subsequent clause sharing the same anchorOffset
      const [c1, c2] = controller.getTrackedClauses(ce).sort((a, b) => a.anchorOffset - b.anchorOffset);
      // Simulate c2 having landed at the same anchorOffset as c1 after c1 was temporarily emptied
      c2.anchorOffset = c1.anchorOffset;
      (controller as unknown as { shiftSubsequentClauses: (c: unknown, d: number) => void }).shiftSubsequentClauses(
        c1,
        3
      );
      expect(c2.anchorOffset).toBe(c1.anchorOffset + 3);
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
    }

    // 4. redecodeAndRenderClause rollback when writeClauseToDom returns false (synchronousMismatch)
    const ce2 = document.createElement('div');
    ce2.setAttribute('contenteditable', 'true');
    ce2.innerHTML = '<p><br></p>';
    document.body.appendChild(ce2);
    ce2.focus();
    const p2 = ce2.querySelector('p')!;
    const r2 = document.createRange();
    r2.setStart(p2, 0);
    r2.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r2);
    ce2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(ce2, 'wo');
    expect(ce2.textContent).toBe('我');
    const active = controller.getActiveClause()!;
    expect(active.tokens.map((t) => t.raw)).toEqual(['wo']);

    const brokenBeforeInput = (ev: Event) => {
      ev.preventDefault();
      p2.textContent = 'BAD';
    };
    ce2.addEventListener('beforeinput', brokenBeforeInput);
    try {
      fireKey(ce2, 'm');
      // writeClauseToDom failed -> activeClause tokens rolled back & stale activeClause detached cleanly
      expect(active.tokens.map((t) => t.raw)).toEqual(['wo']);
      expect(active.renderedText).toBe('我');
      expect(controller.getActiveClause()).toBeNull();
    } finally {
      ce2.removeEventListener('beforeinput', brokenBeforeInput);
    }
  });

  it('Batch 3: stateless DOM-backed ReselectBar fallback opens on pasted CJK/EN/OOV text via Shift/Alt+Space and promotes confirmed edits', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. Pasted CJK text ("我去银星") with NO VoidInput typing history
    input.value = '我去银星';
    input.setSelectionRange(4, 4);
    document.dispatchEvent(new Event('selectionchange'));
    // Auto mode (force: false) must NEVER auto-popup on pasted text
    expect(controller.getReselectBar().isVisible()).toBe(false);

    // Explicit Shift tap (force: true) opens Slot-Machine on '星' (or '行' via secondary polyphone)
    fireKey(input, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);
    const bar = controller.getReselectBar();
    // Pick '行' from secondary reading 'hh' / 'xk' via paging + digit key
    const pickedHang = pickCharCandidate(input, bar, 'zh', (t) => t === '行');
    expect(pickedHang).toBe(true);
    expect(input.value).toBe('我去银行');

    // Confirmed edit promoted synthesized clause into clauseHistory!
    const tracked = controller.getTrackedClauses(input);
    expect(tracked.some((c) => c.renderedText === '我去银行')).toBe(true);

    // Neighbor edit preserves pinned '行'
    input.setSelectionRange(2, 2); // on '银' (我去|银行)
    fireKey(input, 'Alt', { code: 'AltLeft' }); // Alt+Space check below
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().raw).toBe('yb');
    expect(bar.getState().candidates.length).toBeGreaterThan(1);
    fireKey(input, 'Escape');

    // 2. Pasted rare OOV CJK char ('筌') offers 'qr' homophones via Alt+ArrowDown
    input.value = '筌';
    input.setSelectionRange(1, 1);
    fireKey(input, 'ArrowDown', { altKey: true });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates).toContain('全');
    fireKey(input, 'Escape');

    // 3. Pasted English word ('Hello world.') opens on 'world' and lets user pick 'World'
    input.value = 'Hello world.';
    input.setSelectionRange(11, 11);
    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates).toContain('World');
    let pickedCap = input.value === 'Hello World.';
    for (let i = 0; !pickedCap && i < 6; i++) {
      fireKey(input, 'ArrowUp');
      if (input.value === 'Hello World.') {
        pickedCap = true;
        break;
      }
    }
    expect(pickedCap).toBe(true);
    fireKey(input, 'Enter');
  });

  it('Batch 3: multi-frame GET_DEBUG_LOG / GET_TAB_IME_STATE / TOGGLE_TAB_IME_STATE routing & lastEditorMeta after focusout', async () => {
    controller.destroy();

    type MsgListener = (
      msg: unknown,
      sender: chrome.runtime.MessageSender,
      sendResponse: (resp?: unknown) => void
    ) => boolean | void;
    const listeners: MsgListener[] = [];
    (globalThis as unknown as { chrome?: unknown }).chrome = {
      runtime: {
        getManifest: () => ({ version: '0.3.4' }),
        onMessage: {
          addListener: (fn: MsgListener) => listeners.push(fn),
          removeListener: (fn: MsgListener) => {
            const idx = listeners.indexOf(fn);
            if (idx >= 0) listeners.splice(idx, 1);
          },
        },
      },
    };

    const dispatchTabMsg = (msg: unknown) =>
      new Promise<unknown>((resolve) => {
        let resolved = false;
        for (const fn of [...listeners]) {
          fn(msg, {} as chrome.runtime.MessageSender, (resp) => {
            if (!resolved) {
              resolved = true;
              resolve(resp);
            }
          });
        }
      });

    document.body.innerHTML = '<iframe id="child-frame"></iframe>';
    const iframe = document.getElementById('child-frame') as HTMLIFrameElement;
    const iframeDoc = iframe.contentDocument!;
    iframeDoc.body.innerHTML = '<div id="frame-ce" contenteditable="true" role="textbox"></div>';
    const frameCe = iframeDoc.getElementById('frame-ce') as HTMLDivElement;

    const topCtrl = new VoidInputController({ doc: document, lexicon });
    const frameCtrl = new VoidInputController({ doc: iframeDoc, lexicon });
    await topCtrl.init();
    await frameCtrl.init();

    try {
      // 1. When all frames are idle on a page with an iframe, top frame responds within ~25ms
      const idleSnap = (await dispatchTabMsg({ type: 'GET_TAB_IME_STATE' })) as {
        active: boolean;
      };
      expect(idleSnap.active).toBe(true);

      // 2. Focus & type inside nested iframe, then blur (simulating clicking extension popup!)
      frameCe.focus();
      frameCe.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(frameCe, 'womf');
      expect(frameCe.textContent).toBe('我们');

      // Blur iframe editor -> activeElement becomes null, but lastEditorMeta is preserved!
      frameCe.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: null }));
      expect(frameCtrl.getDebugLogSnapshot()).toMatchObject({
        version: '0.3.4',
        editorTag: 'div[role=textbox]',
        isContentEditable: true,
      });

      // 3. Active/edited nested iframe beats idle top frame at 0ms for GET_DEBUG_LOG and GET_TAB_IME_STATE
      const debugLog = (await dispatchTabMsg({ type: 'GET_DEBUG_LOG' })) as {
        editorTag: string;
        isContentEditable: boolean;
        events: string[];
      };
      expect(debugLog.editorTag).toBe('div[role=textbox]');
      expect(debugLog.isContentEditable).toBe(true);
      expect(debugLog.events.length).toBeGreaterThan(0);

      // 4. Stale top frame (lastFocusedAt > 0, activeElement === null) with an <iframe> yields to focused/historical iframe!
      const topInput = document.createElement('input');
      topInput.id = 'top-input';
      document.body.appendChild(topInput);
      topInput.focus();
      topInput.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(topInput, 'womf');
      topInput.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: null }));

      frameCe.focus();
      frameCe.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      const activeFrameState = (await dispatchTabMsg({ type: 'GET_TAB_IME_STATE' })) as {
        active: boolean;
      };
      const activeFrameLog = (await dispatchTabMsg({ type: 'GET_DEBUG_LOG' })) as {
        editorTag: string;
      };
      expect(activeFrameState.active).toBe(true);
      expect(activeFrameLog.editorTag).toBe('div[role=textbox]');

      // Even after iframe blurs (popup opened), recently-focused iframe (10ms) still beats stale top frame (25ms)
      frameCe.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: null }));
      const blurredFrameLog = (await dispatchTabMsg({ type: 'GET_DEBUG_LOG' })) as {
        editorTag: string;
      };
      expect(blurredFrameLog.editorTag).toBe('div[role=textbox]');

      // 5. TOGGLE_TAB_IME_STATE toggles BOTH top frame AND nested iframe!
      const toggledOff = (await dispatchTabMsg({
        type: 'TOGGLE_TAB_IME_STATE',
        payload: { active: false },
      })) as { active: boolean };
      expect(toggledOff.active).toBe(false);
      await new Promise((r) => setTimeout(r, 10));
      expect(topCtrl.getStateSnapshot().active).toBe(false);
      expect(frameCtrl.getStateSnapshot().active).toBe(false);
    } finally {
      frameCtrl.destroy();
      topCtrl.destroy();
      delete (globalThis as unknown as { chrome?: unknown }).chrome;
    }
  });

  it('defers off-caret Layer 2 patches during uncommitted 1-char execCommand microtasks on commitActiveClause, ArrowLeft, and direct applyPatchesToClause', async () => {
    controller.destroy();
    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    const sel = window.getSelection()!;

    const flushMicrotasks = async () => {
      for (let i = 0; i < 6; i++) await Promise.resolve();
    };

    const installAsyncLexical1CharEditor = () => {
      ce.innerHTML = '<p><br></p>';
      let committedModel = '';
      let pendingModel: string | null = null;
      let pendingCaret = 0;
      let scheduledCommit = false;

      const syncDom = (text: string, caret: number) => {
        let p = ce.querySelector('p');
        if (!p) {
          p = document.createElement('p');
          ce.appendChild(p);
        }
        if (text === '') {
          p.innerHTML = '<br>';
        } else {
          p.textContent = text;
        }
        const r = document.createRange();
        if (p.firstChild && p.firstChild.nodeType === 3) {
          r.setStart(p.firstChild, Math.max(0, Math.min(caret, text.length)));
        } else {
          r.setStart(p, 0);
        }
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const scheduleCommit = () => {
        if (scheduledCommit) return;
        scheduledCommit = true;
        queueMicrotask(() => {
          scheduledCommit = false;
          if (pendingModel !== null) {
            committedModel = pendingModel;
            pendingModel = null;
            syncDom(committedModel, pendingCaret);
          }
        });
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        // Only let collapsed 1-char insertText fall through to execCommand (matching Meta Lexical)
        if (ie.inputType === 'insertText' && data.length === 1 && r?.collapsed) return;
        ev.preventDefault();

        const p = ce.querySelector('p')!;
        const start = r && r.startContainer.nodeType === 3 ? r.startOffset : 0;
        const end = r && r.endContainer.nodeType === 3 ? r.endOffset : committedModel.length;

        if (pendingModel !== null) {
          // Reproduce Meta Lexical stale-caret insertion when beforeinput arrives with dirty _pendingEditorState
          pendingModel =
            pendingModel.slice(0, pendingCaret) + data + pendingModel.slice(pendingCaret);
          pendingCaret += data.length;
        } else {
          const base = committedModel;
          pendingModel = base.slice(0, start) + data + base.slice(end);
          pendingCaret = Math.min(start + data.length, pendingModel.length);
        }
        if (!p.isConnected) ce.appendChild(p);
        scheduleCommit();
      };

      const onInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' || !ie.data) return;
        const p = ce.querySelector('p');
        const domText = p?.textContent ?? '';
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        pendingModel = domText;
        pendingCaret = r && r.startContainer.nodeType === 3 ? r.startOffset : domText.length;
        scheduleCommit();
      };

      ce.addEventListener('beforeinput', onBeforeInput);
      ce.addEventListener('input', onInput);

      const origExec = document.execCommand;
      document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
        if (cmd === 'insertText' && typeof val === 'string' && sel.rangeCount > 0) {
          const r = sel.getRangeAt(0);
          const container = r.startContainer;
          if (container.nodeType === 3 && container === r.endContainer) {
            const tn = container as Text;
            const off = r.startOffset;
            tn.replaceData(off, r.endOffset - off, val);
            const nr = document.createRange();
            nr.setStart(tn, off + val.length);
            nr.collapse(true);
            sel.removeAllRanges();
            sel.addRange(nr);
          } else {
            r.deleteContents();
            const tn = document.createTextNode(val);
            r.insertNode(tn);
            const nr = document.createRange();
            nr.setStart(tn, val.length);
            nr.collapse(true);
            sel.removeAllRanges();
            sel.addRange(nr);
          }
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

      ce.focus();
      syncDom('', 0);
      return {
        getModel: () => pendingModel ?? committedModel,
        reset: () => {
          committedModel = '';
          pendingModel = null;
          pendingCaret = 0;
          ce.focus();
          syncDom('', 0);
        },
        cleanup: () => {
          ce.removeEventListener('beforeinput', onBeforeInput);
          ce.removeEventListener('input', onInput);
          document.execCommand = origExec;
        },
      };
    };

    const lex = installAsyncLexical1CharEditor();
    try {
      for (const trigger of ['commitActiveClause', 'ArrowLeft', 'directApply'] as const) {
        lex.reset();
        controller = new VoidInputController({
          doc: document,
          lexicon,
          idlePatchWindowMs: 120,
          settings: {
            defaultActive: true,
            aiBackend: 'openjev',
            openjevUrl: 'http://127.0.0.1:8765',
            rescoreDelayMs: 15,
            autoSpaceCjkLatin: true,
          },
          rescoreTransport: async (req) => {
            if (trigger === 'directApply') {
              return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
            }
            const seg = req.segments.find((s) => s.raw === 'jxge' && s.text === '价格');
            if (seg) {
              return {
                requestId: req.requestId,
                backendUsed: 'openjev',
                latencyMs: 5,
                patches: [{ segmentId: seg.id, newText: '加个', confidence: 0.99 }],
              };
            }
            return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
          },
        });
        await controller.init();
        ce.focus();
        lex.reset();
        ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

        const typeAsync = async (str: string, delayMs = 0) => {
          for (const ch of str) {
            fireKey(ce, ch);
            await flushMicrotasks();
            if (delayMs > 0) {
              await new Promise((r) => setTimeout(r, delayMs));
            }
          }
        };

        await typeAsync('jxge');
        fireKey(ce, ' ');
        await flushMicrotasks();
        await typeAsync('comment', 8);
        // Wait for Layer 2 rescore on "jxge" -> "价格" to arrive & queue in pendingPatches
        await new Promise((r) => setTimeout(r, 40));
        expect(lex.getModel()).toBe('价格 comment');

        // Space2 runs 1-char execCommand(' ') -> sets isFrameworkMicrotaskPending === true
        fireKey(ce, ' ');
        expect(EditorAdapter.isFrameworkMicrotaskPending(ce)).toBe(true);

        if (trigger === 'commitActiveClause') {
          // Same-tick non-letter key triggers commitActiveClause -> must defer patch until microtask settles
          fireKey(ce, '1');
          expect(controller.getActiveClause()).toBeNull();
          expect(ce.textContent).toBe('价格 comment ');
        } else if (trigger === 'ArrowLeft') {
          // Same-tick ArrowLeft calls applyPendingPatchesIfAny(true) -> must defer patch too
          fireKey(ce, 'ArrowLeft');
          expect(ce.textContent).toBe('价格 comment ');
        } else {
          // Direct applyPatchesToClause defense-in-depth re-queues while microtask is pending
          const jxgeClause = controller
            .getTrackedClauses(ce)
            .find((c) => c.segments.some((s) => s.raw === 'jxge'))!;
          const jxgeId = jxgeClause.segments.find((s) => s.raw === 'jxge')!.id;
          (
            controller as unknown as {
              applyPatchesToClause: (
                c: typeof jxgeClause,
                p: Array<{ segmentId: string; newText: string; confidence: number }>
              ) => void;
            }
          ).applyPatchesToClause(jxgeClause, [
            { segmentId: jxgeId, newText: '加个', confidence: 0.99 },
          ]);
          expect(ce.textContent).toBe('价格 comment ');
        }

        // Wait for microtask + idle timer flush
        for (let i = 0; i < 20 && ce.textContent !== '加个 comment '; i++) {
          await new Promise((r) => setTimeout(r, 15));
          await flushMicrotasks();
        }
        expect(ce.textContent).toBe('加个 comment ');
        expect(lex.getModel()).toBe('加个 comment ');
        expect(ce.textContent).not.toContain('价格 comment 加个');
        controller.destroy();
      }
    } finally {
      lex.cleanup();
    }
  });

  it('preserves caret in <p2> after pressing Enter before a deferred <p1> Layer 2 patch flushes asynchronously', async () => {
    controller.destroy();
    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    ce.innerHTML = '<p><br></p>';
    const sel = window.getSelection()!;

    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    const p1 = ce.querySelector('p')!;
    setCaret(p1, 0);

    let p2: HTMLParagraphElement | null = null;
    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
      const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
      const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
      // Let collapsed 1-char insertText use execCommand (matching Meta Lexical)
      if (ie.inputType === 'insertText' && data.length === 1 && r?.collapsed) return;
      ev.preventDefault();
      const targetP = EditorAdapter.getActiveBlock(ce) ?? p1;
      const start = r && r.startContainer.nodeType === 3 ? r.startOffset : 0;
      const end =
        r && r.endContainer.nodeType === 3 ? r.endOffset : (targetP.textContent ?? '').length;
      queueMicrotask(() => {
        const cur = targetP.textContent ?? '';
        const next = cur.slice(0, start) + data + cur.slice(end);
        targetP.textContent = next;
        // Simulate async framework placing DOM selection inside the mutated block (<p1>) on commit
        if (targetP.firstChild) {
          setCaret(targetP.firstChild, Math.min(start + data.length, next.length));
        } else {
          setCaret(targetP, 0);
        }
      });
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      if (cmd === 'insertText' && typeof val === 'string' && sel.rangeCount > 0) {
        const r = sel.getRangeAt(0);
        const container = r.startContainer;
        if (container.nodeType === 3 && container === r.endContainer) {
          const tn = container as Text;
          const off = r.startOffset;
          tn.replaceData(off, r.endOffset - off, val);
          setCaret(tn, off + val.length);
        } else {
          r.deleteContents();
          const tn = document.createTextNode(val);
          r.insertNode(tn);
          setCaret(tn, val.length);
        }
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

    const onEnterHost = (ev: KeyboardEvent) => {
      if (ev.key === 'Enter' && !ev.defaultPrevented) {
        p2 = document.createElement('p');
        p2.innerHTML = '<br>';
        ce.appendChild(p2);
        setCaret(p2, 0);
      }
    };
    ce.addEventListener('keydown', onEnterHost);

    try {
      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 40,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 15,
          autoSpaceCjkLatin: true,
        },
        rescoreTransport: async (req) => {
          const seg = req.segments.find((s) => s.raw === 'jxge' && s.text === '价格');
          if (seg) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              patches: [{ segmentId: seg.id, newText: '加个', confidence: 0.99 }],
            };
          }
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        },
      });
      await controller.init();
      ce.focus();
      setCaret(p1, 0);
      ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      const flushMicrotasks = async () => {
        for (let i = 0; i < 6; i++) await Promise.resolve();
      };

      const typeAsync = async (str: string, delayMs = 0) => {
        for (const ch of str) {
          fireKey(ce, ch);
          await flushMicrotasks();
          if (delayMs > 0) {
            await new Promise((r) => setTimeout(r, delayMs));
          }
        }
      };

      await typeAsync('jxge');
      fireKey(ce, ' ');
      await flushMicrotasks();
      await typeAsync('comment', 8);
      await new Promise((r) => setTimeout(r, 35));
      // Press Space2, then Enter in the same tick -> commits <p1> clause while <p1> patch is deferred,
      // and host moves caret into newly created <p2>!
      fireKey(ce, ' ');
      fireKey(ce, 'Enter');
      expect(p2).not.toBeNull();
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p2);

      // Wait for deferred <p1> patch to apply asynchronously and settle
      for (let i = 0; i < 25 && p1.textContent !== '加个 comment '; i++) {
        await new Promise((r) => setTimeout(r, 15));
        await flushMicrotasks();
      }
      await flushMicrotasks();

      expect(p1.textContent).toBe('加个 comment ');
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p2);
      expect(EditorAdapter.getTextAndCaret(ce)).toEqual({ text: '', caretOffset: 0 });
    } finally {
      ce.removeEventListener('keydown', onEnterHost);
      ce.removeEventListener('beforeinput', onBeforeInput);
      document.execCommand = origExec;
    }
  });

  it('does not cancel queued Pass-2 follow-up timers when pressing punctuation/Enter triggers flushPendingLearnings within 30ms', async () => {
    controller.destroy();
    const ce = document.getElementById('single-input') as HTMLInputElement;
    const reqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      learningFlushDelayMs: 50,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        reqs.push(req);
        if (!req.skipSpanResegment && req.spanCandidates?.some((sp) => sp.alternatives.includes('为任务里'))) {
          const sp = req.spanCandidates.find((s) => s.alternatives.includes('为任务里'))!;
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 2,
            pass2Chained: false,
            spanPatches: [
              {
                spanId: sp.spanId,
                startSegIndex: sp.startSegIndex,
                endSegIndex: sp.endSegIndex,
                newText: '为任务里',
                newSegments: [
                  { raw: 'ww', text: '为' },
                  { raw: 'rfwu', text: '任务' },
                  { raw: 'li', text: '里' },
                ],
                confidence: 0.9,
              },
            ],
            patches: [],
          };
        }
        const weiSeg = req.segments.find((s) => s.raw === 'ww' && s.text === '为' && s.alternatives.includes('微'));
        if (weiSeg) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 2,
            patches: [{ segmentId: weiSeg.id, newText: '微', confidence: 0.92 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 2, patches: [] };
      },
    });
    await controller.init();
    ce.focus();
    ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type Clause 1 ("wwrfwuli" -> "为人物理") + comma so Pass 1 re-segments to "为任务里" and queues 30ms Pass-2 follow-up
    typeString(ce, 'wwrfwuli');
    fireKey(ce, ',');
    for (let i = 0; i < 30 && ce.value !== '为任务里，'; i++) {
      await new Promise((r) => setTimeout(r, 2));
    }
    expect(ce.value).toBe('为任务里，');

    // Immediately type Clause 2 + Enter within <30ms (triggers flushPendingLearnings()!)
    typeString(ce, 'womf');
    fireKey(ce, 'Enter');

    // Wait for queued 30ms Pass-2 follow-up on Clause 1 -> must NOT have been cleared, turning 为 -> 微!
    for (let i = 0; i < 30 && !ce.value.startsWith('微任务里'); i++) {
      await new Promise((r) => setTimeout(r, 15));
    }
    expect(ce.value).toBe('微任务里，我们');
    expect(reqs.some((r) => r.skipSpanResegment === true)).toBe(true);
  });

  it('preserves reqTokens/reqSegments/reqSegRanges/res when applyPatchesToClause defense-in-depth re-queues during pending microtask', async () => {
    controller.destroy();
    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    ce.innerHTML = '<p><br></p>';
    const sel = window.getSelection()!;
    let model = '';
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    const syncDom = (caret: number) => {
      const p = ce.querySelector('p')!;
      p.textContent = model;
      if (p.firstChild) setCaret(p.firstChild, Math.min(caret, model.length));
    };
    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
      ev.preventDefault();
      const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
      const start = r && r.startContainer.nodeType === 3 ? r.startOffset : 0;
      const end = r && r.endContainer.nodeType === 3 ? r.endOffset : model.length;
      const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
      model = model.slice(0, start) + data + model.slice(end);
      const nextCaret = start + data.length;
      queueMicrotask(() => syncDom(nextCaret));
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    let resolveRescore: ((res: unknown) => void) | null = null;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: () =>
        new Promise((resolve) => {
          resolveRescore = resolve as (res: unknown) => void;
        }),
    });
    await controller.init();
    ce.focus();
    setCaret(ce.querySelector('p')!, 0);
    ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    try {
      for (const ch of 'jxgewomf') {
        fireKey(ce, ch);
        await Promise.resolve();
        await Promise.resolve();
      }
      expect(model).toBe('价格我们');

      // Wait for rescore request to enter flight and idle window to elapse
      for (let i = 0; i < 15 && !resolveRescore; i++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      expect(resolveRescore).not.toBeNull();
      await new Promise((r) => setTimeout(r, 10));

      const activeClause = controller.getActiveClause()!;
      const jxgeSeg = activeClause.segments.find((s) => s.raw === 'jxge')!;
      // Make shouldDeferPatchForTyping return false, then applyPatchesToClause sees isFrameworkMicrotaskPending === true
      const adapter = (controller as unknown as { editorAdapter: EditorAdapter }).editorAdapter;
      const microSpy = vi
        .spyOn(adapter, 'isFrameworkMicrotaskPending')
        .mockReturnValueOnce(false)
        .mockReturnValueOnce(true);

      resolveRescore!({
        requestId: 'req-requeue',
        backendUsed: 'openjev',
        latencyMs: 2,
        patches: [{ segmentId: jxgeSeg.id, newText: '加个', confidence: 0.96 }],
      });
      await Promise.resolve();
      microSpy.mockRestore();

      // User immediately types 'kdui' BEFORE 1ms idle flush fires, bumping clause.revision > targetRevision!
      for (const ch of 'kdui') {
        fireKey(ce, ch);
        await Promise.resolve();
        await Promise.resolve();
      }

      for (let i = 0; i < 20 && model !== '加个我们开始'; i++) {
        await new Promise((r) => setTimeout(r, 15));
      }
      expect(model).toBe('加个我们开始');
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
    }
  });

  it('restores caret to <p2> when user types a key before rAF settles a cross-paragraph <p1> patch in VoidInputController', async () => {
    controller.destroy();
    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    ce.innerHTML = '<p>价格 comment </p><p><br></p>';
    const [p1, p2] = Array.from(ce.querySelectorAll('p'));
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };

    let p1Model = '价格 comment ';
    let p2Model = '';
    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText') return;
      ev.preventDefault();
      const targetP = EditorAdapter.getActiveBlock(ce) ?? p1;
      const r = sel.getRangeAt(0);
      const start = r.startContainer.nodeType === 3 ? r.startOffset : 0;
      const end = r.endContainer.nodeType === 3 ? r.endOffset : (targetP.textContent ?? '').length;
      const data = ie.data ?? '';
      if (targetP === p1) {
        p1Model = p1Model.slice(0, start) + data + p1Model.slice(end);
        // Leave DOM unchanged until rAF / async flush so replaceRange stays in rAF wait
      } else {
        p2Model = p2Model.slice(0, start) + data + p2Model.slice(end);
        queueMicrotask(() => {
          p2.textContent = p2Model;
          if (p2.firstChild) setCaret(p2.firstChild, Math.min(start + data.length, p2Model.length));
        });
      }
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    const rafQueue: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });

    try {
      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: { defaultActive: true },
      });
      await controller.init();
      ce.focus();
      setCaret(p2, 0);
      ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Start cross-paragraph patch on <p1> while caret is in <p2>, advancing to rAF wait
      expect(EditorAdapter.replaceRange(ce, 0, 2, '加个', 11, p1)).toBe(true);
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p1);
      await Promise.resolve();
      expect(rafQueue.length).toBe(1);

      // User types "womf" BEFORE rAF runs -> <p2> MUST receive "我们" (NOT <p1>!)
      for (const ch of 'womf') {
        fireKey(ce, ch);
        await Promise.resolve();
        await Promise.resolve();
      }
      expect(p2Model).toBe('我们');
      expect(p2.textContent).toBe('我们');
      expect(p1Model).not.toContain('我们');
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
      vi.unstubAllGlobals();
    }
  });

  it('Look-Right-First ReselectBar targeting: activeClause-end exception, moved caret (start/mid/soft-wrap/end/punct/space), highlight rect, and tracked|pasted boundary', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    const bar = controller.getReselectBar();

    // 1. Exception — just typed at end of activeClause mid-sentence ("这是|旧的文字") -> targets '是' (LEFT!)
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    area.value = '旧的文字';
    area.setSelectionRange(0, 0);
    typeString(area, 'veui'); // "这是"
    expect(area.value).toBe('这是旧的文字');
    expect(area.selectionStart).toBe(2);
    expect(controller.getActiveClause()?.renderedText).toBe('这是');

    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('是');
    expect(bar.getState().raw).toBe('ui');
    // Verify digit pick switches '是' -> '时' without touching '旧的文字'
    const switchedShi = pickCharCandidate(area, bar, 'zh', (t) => t === '时');
    expect(switchedShi).toBe(true);
    expect(area.value).toBe('这时旧的文字');

    // Also test active typing at end of text ("我们打错|") -> targets '错' (LEFT!)
    fireKey(area, 'Enter');
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'womfdaco');
    expect(area.value).toBe('我们打错');
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('错');
    fireKey(area, 'Escape');

    // 2. Moved caret before soft-wrap / mid-text char ("自动换行之前的|我们") -> targets '我' (RIGHT!)
    fireKey(area, 'Enter');
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'zidshhjmviqmwomf');
    fireKey(area, 'Enter');
    const prefixIdx = area.value.indexOf('我们');
    expect(prefixIdx).toBeGreaterThan(0);

    area.setSelectionRange(prefixIdx, prefixIdx);
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('我');
    expect(bar.getState().raw).toBe('wo');
    fireKey(area, 'Escape');

    // 3. Moved caret inside 2-char phrase ("我|们") -> targets '们' (RIGHT!),
    //    and start of text ("|我们") -> targets '我' (RIGHT!)
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'womf');
    fireKey(area, 'Enter');
    expect(area.value).toBe('我们');

    // Start of text: |我们
    area.setSelectionRange(0, 0);
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('我');
    const privSession0 = (
      controller as unknown as {
        previewSession: { highlightRelStart: number; highlightRelEnd: number } | null;
      }
    ).previewSession;
    expect(privSession0).toMatchObject({ highlightRelStart: 0, highlightRelEnd: 1 });
    expect(pickCharCandidate(area, bar, 'zh', (t) => t === '握')).toBe(true);
    expect(area.value).toBe('握们');
    expect(pickCharCandidate(area, (fireKey(area, ' ', { altKey: true, code: 'Space' }), bar), 'zh', (t) => t === '我')).toBe(true);
    expect(area.value).toBe('我们');

    // Mid-phrase: 我|们
    area.setSelectionRange(1, 1);
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('们');
    const privSession1 = (
      controller as unknown as {
        previewSession: { highlightRelStart: number; highlightRelEnd: number } | null;
      }
    ).previewSession;
    expect(privSession1).toMatchObject({ highlightRelStart: 1, highlightRelEnd: 2 });
    expect(pickCharCandidate(area, bar, 'zh', (t) => t === '门')).toBe(true);
    expect(area.value).toBe('我门');
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(pickCharCandidate(area, bar, 'zh', (t) => t === '们')).toBe(true);
    expect(area.value).toBe('我们');

    // 4. Moved caret at end of text ("我们|") -> left fallback selects '们'
    area.setSelectionRange(2, 2);
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('们');
    fireKey(area, 'Escape');

    // 5. Moved caret before punctuation ("我|。") still targets '我' (while "我。|" opens Mode P and flips to '.')
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'wo.');
    expect(area.value).toBe('我。');
    area.setSelectionRange(1, 1); // 我|。
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('我');
    fireKey(area, 'Escape');
    area.setSelectionRange(2, 2); // 我。| -> Shift flips Mode P '。' -> '.'
    fireKey(area, 'Shift');
    expect(bar.isVisible()).toBe(true);
    expect(area.value).toBe('我.');
    fireKey(area, 'Escape');
    expect(area.value).toBe('我。');

    fireKey(area, 'Enter');
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'wo');
    fireKey(area, ' ');
    typeString(area, 'hello');
    fireKey(area, 'Enter');
    expect(area.value).toBe('我 hello');
    area.setSelectionRange(1, 1); // 我| hello
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('我');
    fireKey(area, 'Escape');

    // Mid-word English right after space ("我 |hello") -> selects 'hello' (RIGHT!)
    area.setSelectionRange(2, 2);
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('hello');
    fireKey(area, 'Escape');

    // 6. Pasted/untracked text via controller ("粘贴的|汉子" -> '汉', "粘贴的汉子|" -> '子')
    area.value = '粘贴的汉子';
    area.setSelectionRange(3, 3); // 粘贴的|汉子
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('汉');
    fireKey(area, 'Escape');

    area.setSelectionRange(5, 5); // 粘贴的汉子|
    fireKey(area, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('子');
    fireKey(area, 'Escape');

    // 7. Tracked clause immediately followed by pasted text ("tracked|粘贴")
    //    - with force: false (no mouse click) -> does NOT auto-popup backward onto tracked!
    //    - with force: true -> targets '粘' (RIGHT!) instead of snapping backward onto tracked clause!
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(input, 'name'); // uncertain tracked clause ("那没")
    fireKey(input, 'Enter');
    const trackedLen = input.value.length;
    input.value = `${input.value}粘贴`;
    input.setSelectionRange(trackedLen, trackedLen); // tracked|粘贴

    document.dispatchEvent(new Event('selectionchange'));
    expect(bar.isVisible()).toBe(false);

    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('粘');
    fireKey(input, 'Escape');

    // 8. Verify ReselectBar visual rect anchors directly over [targetCharStart, targetCharEnd)
    const richEd = document.getElementById('rich-ed') as HTMLDivElement;
    richEd.innerHTML = '<p>我们</p>';
    const pText = richEd.querySelector('p')!.firstChild as Text;
    const sel = window.getSelection()!;
    const setCeCaret = (off: number) => {
      const r = document.createRange();
      r.setStart(pText, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    const showSpy = vi.spyOn(ReselectBar.prototype, 'show');
    const rangeProto = Range.prototype as unknown as { getClientRects?: () => DOMRectList };
    const hadGetClientRects = Object.prototype.hasOwnProperty.call(rangeProto, 'getClientRects');
    const origGetClientRects = rangeProto.getClientRects;
    rangeProto.getClientRects = function (this: Range) {
      const left = 10 + this.startOffset * 20;
      const width = Math.max(0, (this.endOffset - this.startOffset) * 20);
      return [
        { left, top: 80, width, height: 20, right: left + width, bottom: 100, x: left, y: 80, toJSON: () => ({}) },
      ] as unknown as DOMRectList;
    };
    try {
      richEd.focus();
      setCeCaret(0); // |我们 -> rect covers [0, 1) -> left=10, width=20
      richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      fireKey(richEd, 'Shift');
      expect(bar.isVisible()).toBe(true);
      expect(showSpy.mock.calls[showSpy.mock.calls.length - 1][0].rect).toMatchObject({
        left: 10,
        width: 20,
      });
      fireKey(richEd, 'Escape');

      setCeCaret(1); // 我|们 -> rect covers [1, 2) -> left=30, width=20
      fireKey(richEd, 'Shift');
      expect(bar.isVisible()).toBe(true);
      expect(showSpy.mock.calls[showSpy.mock.calls.length - 1][0].rect).toMatchObject({
        left: 30,
        width: 20,
      });
      fireKey(richEd, 'Escape');
    } finally {
      if (hadGetClientRects) {
        rangeProto.getClientRects = origGetClientRects;
      } else {
        delete rangeProto.getClientRects;
      }
      showSpy.mockRestore();
    }
  });

  it('clears activeClauseJustTyped on navigation/pointer presses so returning to offset resumes Look-Right-First and skips backward auto-popup', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    const bar = controller.getReselectBar();

    const moveArrow = (el: HTMLInputElement, key: 'ArrowLeft' | 'ArrowRight', nextOffset: number) => {
      const kd = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true });
      el.dispatchEvent(kd);
      el.setSelectionRange(nextOffset, nextOffset);
      document.dispatchEvent(new Event('selectionchange'));
      el.dispatchEvent(new KeyboardEvent('keyup', { key, bubbles: true, cancelable: true }));
    };

    // 1. Mid-sentence typing ('这是|旧的文字') -> immediate Shift targets '是' (look-left)
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    input.value = '旧的文字';
    input.setSelectionRange(0, 0);
    typeString(input, 'veui');
    expect(input.value).toBe('这是旧的文字');
    expect(input.selectionStart).toBe(2);

    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('是');
    fireKey(input, 'Escape');

    // Ghost-key typing + Backspace keeps look-left active until caret moves
    fireKey(input, 'a');
    expect(controller.getActiveClause()?.ghostKey).toBe('a');
    fireKey(input, 'Backspace');
    expect(controller.getActiveClause()?.ghostKey).toBe('');
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('是');
    fireKey(input, 'Escape');

    // 2. ArrowRight then ArrowLeft returning to offset 2 ('这是|旧的文字') ->
    //    force: false never auto-pops on arrow movement, and Alt+Space targets '旧' (look-right!)
    moveArrow(input, 'ArrowRight', 3);
    moveArrow(input, 'ArrowLeft', 2);
    expect(bar.isVisible()).toBe(false);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('旧');
    fireKey(input, 'Escape');

    // 3. Re-arm via Backspace ('这|旧的文字'), then ArrowLeft -> ArrowRight back to offset 1 -> targets '旧'
    fireKey(input, 'Backspace');
    expect(input.value).toBe('这旧的文字');
    expect(input.selectionStart).toBe(1);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('这');
    fireKey(input, 'Escape');

    moveArrow(input, 'ArrowLeft', 0);
    moveArrow(input, 'ArrowRight', 1);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('旧');
    fireKey(input, 'Escape');

    // 4. Re-type mid-sentence ('ui' -> '这是|旧的文字'), then click inside editor at offset 2 -> targets '旧'
    typeString(input, 'ui');
    expect(input.value).toBe('这是旧的文字');
    expect(input.selectionStart).toBe(2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('是');
    fireKey(input, 'Escape');

    for (const evName of ['mousedown', 'pointerdown', 'touchstart'] as const) {
      input.dispatchEvent(new Event(evName, { bubbles: true, cancelable: true }));
      input.setSelectionRange(2, 2);
      document.dispatchEvent(new Event('selectionchange'));
      fireKey(input, ' ', { altKey: true, code: 'Space' });
      expect(bar.isVisible()).toBe(true);
      expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('旧');
      fireKey(input, 'Escape');

      // Re-arm for next pointer event type
      fireKey(input, 'Backspace');
      typeString(input, 'ui');
    }

    // 5. Mid-sentence preview cancel after moving caret must NOT re-stick activeClauseJustTyped
    moveArrow(input, 'ArrowLeft', 1); // 这|是旧的文字 (keyboard arrow does not auto-open)
    expect(bar.isVisible()).toBe(false);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('是');
    fireKey(input, 'ArrowDown');
    expect(input.selectionStart).toBe(1);
    fireKey(input, 'Escape');
    expect(input.value).toBe('这是旧的文字');
    expect(input.selectionStart).toBe(1);
    moveArrow(input, 'ArrowRight', 2); // 这是|旧的文字
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('旧');
    fireKey(input, 'ArrowDown');
    expect(input.selectionStart).toBe(2);
    fireKey(input, 'Escape');
    expect(input.value).toBe('这是旧的文字');
    expect(input.selectionStart).toBe(2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('旧');
    fireKey(input, 'Escape');

    // 6. Uncertain activeClause ('name' -> '那么') before '旧的文字': after ArrowRight+ArrowLeft,
    //    force: false auto-sync must NOT auto-popup backward onto '那么', and force targets '旧'
    input.value = '旧的文字';
    input.setSelectionRange(0, 0);
    typeString(input, 'name');
    expect(input.value).toBe('那么旧的文字');
    expect(input.selectionStart).toBe(2);
    expect(controller.getActiveClause()?.segments[0].uncertain).toBe(true);
    expect(bar.isVisible()).toBe(false);

    moveArrow(input, 'ArrowRight', 3);
    moveArrow(input, 'ArrowLeft', 2);
    expect(bar.isVisible()).toBe(false);

    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('旧');
    fireKey(input, 'Escape');

    // 7. PageDown/PageUp navigation also clears activeClauseJustTyped
    input.value = '旧的文字';
    input.setSelectionRange(0, 0);
    typeString(input, 'veui');
    expect(input.value).toBe('这是旧的文字');
    fireKey(input, 'PageDown');
    fireKey(input, 'PageUp');
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('旧');
    fireKey(input, 'Escape');

    // 8. Contenteditable click inside child node at offset 2 clears activeClauseJustTyped
    const richEd = document.getElementById('rich-ed') as HTMLDivElement;
    richEd.innerHTML = '<p>旧的文字</p>';
    const pEl = richEd.querySelector('p')!;
    const sel = window.getSelection()!;
    const setCeCaret = (off: number) => {
      const tn = pEl.firstChild as Text;
      const r = document.createRange();
      r.setStart(tn, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };
    richEd.focus();
    setCeCaret(0);
    richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(richEd, 'veui');
    expect(pEl.textContent).toBe('这是旧的文字');
    expect(EditorAdapter.getTextAndCaret(richEd)?.caretOffset).toBe(2);

    fireKey(richEd, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('是');
    fireKey(richEd, 'Escape');

    pEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true }));
    setCeCaret(2);
    document.dispatchEvent(new Event('selectionchange'));
    expect(bar.isVisible()).toBe(false);
    fireKey(richEd, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('旧');
    fireKey(richEd, 'Escape');
  });

  it('handles digits right of caret (今天|3点, 我们|2026, hello|123) via left fallback and targets 今天|3d on the right', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    const bar = controller.getReselectBar();
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    const typeNative = (ch: string) => {
      const ev = fireKey(input, ch);
      if (!ev.defaultPrevented) {
        const start = input.selectionStart ?? input.value.length;
        const end = input.selectionEnd ?? start;
        input.value = input.value.slice(0, start) + ch + input.value.slice(end);
        input.setSelectionRange(start + ch.length, start + ch.length);
      }
    };

    // 1a. Pasted 今天|3点 -> falls back left to '天'
    input.value = '今天3点';
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('天');
    fireKey(input, 'Escape');

    // 1b. Typed jbtm -> '今天', '3' commits activeClause, dm -> '点', caret back at 今天|3点 -> falls back left to '天'
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'jbtm');
    typeNative('3');
    typeString(input, 'dm');
    expect(input.value).toBe('今天3点');
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('天');
    fireKey(input, 'Escape');

    // 2. 我们|2026 (pasted) -> falls back left to '们'
    fireKey(input, 'Enter');
    input.value = '我们2026';
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('们');
    fireKey(input, 'Escape');

    // 3a. Pasted hello|123 -> opens ReselectBar (does not silently return null)
    input.value = 'hello123';
    input.setSelectionRange(5, 5);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates).toContain('Hello123');
    fireKey(input, 'Escape');

    // 3b. Typed hello + 123 -> caret back at hello|123 opens tracked 'hello'
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'hello');
    typeNative('1');
    typeNative('2');
    typeNative('3');
    expect(input.value).toBe('hello123');
    input.setSelectionRange(5, 5);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('hello');
    expect(bar.getState().candidates).toContain('Hello');
    fireKey(input, 'Escape');

    // 4a. Pasted 今天|3d -> targets '3d' on the right (contains [A-Za-z]); Shift flips directly to '3D'
    fireKey(input, 'Enter');
    input.value = '今天3d';
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('3d');
    expect(bar.getState().candidates).toContain('3D');
    fireKey(input, 'ArrowUp');
    expect(input.value).toBe('今天3D');
    fireKey(input, 'Escape');

    // 4b. Typed jbtm + '3' + 'd', caret at 今天|3d -> targets '3d' on the right
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'jbtm');
    typeNative('3');
    typeString(input, 'd');
    fireKey(input, 'Enter'); // flush ghost 'd' -> '今天3d'
    expect(input.value).toBe('今天3d');
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('3d');
    fireKey(input, 'Escape');

    // 5. Right-to-left fallback on force: true when right-side ASCII token has only 1 option (e.g. 今天|v, 今天|foo_bar)
    input.value = '今天v';
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('天');
    fireKey(input, 'Escape');

    input.value = '今天foo_bar';
    input.setSelectionRange(2, 2);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('天');
    fireKey(input, 'Escape');
  });

  it('rebinds host/empty initial block to newly wrapped Lexical <p> on empty div[role=combobox] for lkwd, fast bursts, and committed 1-char clauses', async () => {
    controller.destroy();
    const rescoreReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 20,
      },
      rescoreTransport: async (req) => {
        rescoreReqs.push(req);
        const lkSeg = req.segments.find((s) => s.raw === 'lk' && s.text === '领');
        if (lkSeg) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 3,
            patches: [{ segmentId: lkSeg.id, newText: '另', confidence: 0.96 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 3, patches: [] };
      },
    });
    await controller.init();

    const combo = document.createElement('div');
    combo.setAttribute('contenteditable', 'true');
    combo.setAttribute('role', 'combobox');
    document.body.appendChild(combo);

    const sel = window.getSelection()!;
    const flushMicrotasks = async () => {
      for (let i = 0; i < 6; i++) await Promise.resolve();
    };

    const installLexicalCombobox = () => {
      let model = '';
      let pendingModel: string | null = null;
      let pendingCaret = 0;
      let scheduled = false;

      const renderDom = (text: string, caret: number) => {
        combo.innerHTML = '';
        if (text === '') {
          const ph = document.createElement('span');
          ph.setAttribute('aria-hidden', 'true');
          ph.textContent = '';
          combo.appendChild(ph);
          const r = document.createRange();
          r.setStart(combo, 0);
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
          return;
        }
        const p = document.createElement('p');
        const span = document.createElement('span');
        span.setAttribute('data-lexical-text', 'true');
        const tn = document.createTextNode(text);
        span.appendChild(tn);
        p.appendChild(span);
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caret, text.length)));
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const scheduleFlush = () => {
        if (scheduled) return;
        scheduled = true;
        queueMicrotask(() => {
          scheduled = false;
          if (pendingModel !== null) {
            model = pendingModel;
            pendingModel = null;
            renderDom(model, pendingCaret);
          }
        });
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        ev.preventDefault();
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const curText = pendingModel ?? model;
        const curPos = EditorAdapter.getTextAndCaret(combo);
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        let start = curPos ? curPos.caretOffset : curText.length;
        let end = start;
        if (r && !r.collapsed) {
          if (r.startContainer.nodeType === 3 && r.endContainer.nodeType === 3) {
            start = r.startOffset;
            end = r.endOffset;
          } else {
            start = 0;
            end = curText.length;
          }
        }
        start = Math.max(0, Math.min(start, curText.length));
        end = Math.max(start, Math.min(end, curText.length));
        pendingModel = curText.slice(0, start) + data + curText.slice(end);
        pendingCaret = Math.min(start + data.length, pendingModel.length);
        scheduleFlush();
      };

      combo.addEventListener('beforeinput', onBeforeInput);
      const reset = () => {
        model = '';
        pendingModel = null;
        pendingCaret = 0;
        scheduled = false;
        combo.focus();
        renderDom('', 0);
      };
      reset();
      return {
        getModel: () => pendingModel ?? model,
        reset,
        cleanup: () => combo.removeEventListener('beforeinput', onBeforeInput),
      };
    };

    const lexCombo = installLexicalCombobox();
    const highlightSets = new Map<string, unknown>();
    const origCss = (globalThis as { CSS?: unknown }).CSS;
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    (globalThis as unknown as { CSS: unknown; Highlight: unknown }).CSS = {
      highlights: highlightSets,
    };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    try {
      // Scenario A: lk wraps host -> <p><span>领</span></p> on microtask, then wd arrives -> "另外" (ONE clause!)
      lexCombo.reset();
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      fireKey(combo, 'l');
      fireKey(combo, 'k');
      await flushMicrotasks();
      expect(combo.textContent).toBe('领');
      expect(combo.querySelector('p')).not.toBeNull();
      expect(controller.getActiveClause()?.blockElement).toBe(combo.querySelector('p'));
      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '领', caretOffset: 1 });

      fireKey(combo, 'w');
      fireKey(combo, 'd');
      await flushMicrotasks();
      expect(combo.textContent).toBe('另外');
      expect(lexCombo.getModel()).toBe('另外');
      expect(controller.getActiveClause()?.renderedText).toBe('另外');

      // Scenario B: Fast synchronous burst typeString(combo, 'lkwd') before microtask flushes '领'
      lexCombo.reset();
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(combo, 'lkwd');
      await flushMicrotasks();
      await flushMicrotasks();
      expect(combo.textContent).toBe('另外');
      expect(lexCombo.getModel()).toBe('另外');
      expect(controller.getActiveClause()?.renderedText).toBe('另外');
      expect(controller.getActiveClause()?.blockElement).toBe(combo.querySelector('p'));

      // Scenario C: 1-char '领' committed while still on host -> rebinds to <p>, gets underlined, Layer 2 rescored, and ReselectBar editable
      rescoreReqs.length = 0;
      lexCombo.reset();
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      fireKey(combo, 'l');
      fireKey(combo, 'k');
      fireKey(combo, 'Enter'); // commit before microtask wraps into <p>
      expect(controller.getActiveClause()).toBeNull();
      await flushMicrotasks();
      expect(combo.textContent).toBe('领');
      const committed = controller.getTrackedClauses(combo)[0];
      expect(committed.blockElement).toBe(combo.querySelector('p'));
      expect(highlightSets.has('voidinput-uncertain')).toBe(true);

      // Verify Layer 2 OpenJev rescore runs on the rebound clause and updates '领' -> '另'
      await new Promise((r) => setTimeout(r, 50));
      await flushMicrotasks();
      expect(rescoreReqs.some((r) => r.segments.some((s) => s.raw === 'lk'))).toBe(true);
      expect(combo.textContent).toBe('另');

      // Verify ReselectBar opens cleanly on the rebound clause via Alt+Space (centered) and Shift (#2)
      fireKey(combo, ' ', { altKey: true, code: 'Space' });
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(controller.getReselectBar().getState().candidates[controller.getReselectBar().getState().selectedIndex]).toBe('另');
      fireKey(combo, 'Escape');

      // Scenario D: resolveBlockAndAnchor prefers <p> when anchorNode === host and prevChild is aria-hidden placeholder
      combo.innerHTML = '';
      const ph = document.createElement('span');
      ph.setAttribute('aria-hidden', 'true');
      ph.textContent = 'Type here...';
      const pNode = document.createElement('p');
      pNode.textContent = '领';
      combo.appendChild(ph);
      combo.appendChild(pNode);
      const rHost = document.createRange();
      rHost.setStart(combo, 1);
      rHost.collapse(true);
      sel.removeAllRanges();
      sel.addRange(rHost);
      expect(EditorAdapter.getActiveBlock(combo)).toBe(pNode);
      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '领', caretOffset: 0 });
    } finally {
      lexCombo.cleanup();
      if (origCss !== undefined) {
        (globalThis as unknown as { CSS: unknown }).CSS = origCss;
      } else {
        delete (globalThis as unknown as { CSS?: unknown }).CSS;
      }
      delete (globalThis as unknown as { Highlight?: unknown }).Highlight;
    }
  });

  it('Bug 1: preserves cross-paragraph Layer 2 patches on standard contenteditable and never steals connected sibling <p> blocks', async () => {
    controller.destroy();
    const rescoreReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 20,
      },
      rescoreTransport: async (req) => {
        rescoreReqs.push(req);
        const lkSeg = req.segments.find((s) => s.raw === 'lk' && s.text === '领');
        if (lkSeg) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 3,
            patches: [{ segmentId: lkSeg.id, newText: '另', confidence: 0.96 }],
          };
        }
        const nhSeg = req.segments.find((s) => s.raw === 'nh' && s.text === '你');
        if (nhSeg) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 3,
            patches: [{ segmentId: nhSeg.id, newText: '拟', confidence: 0.96 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 3, patches: [] };
      },
    });
    await controller.init();

    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };

    // 1a. Standard contenteditable: <div>领<div>世界</div></div> and <div>领<div>领导</div></div>
    for (const line2Text of ['世界', '领导']) {
      rescoreReqs.length = 0;
      const ce = document.getElementById('rich-ed') as HTMLDivElement;
      ce.innerHTML = '';
      ce.focus();
      setCaret(ce, 0);
      ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(ce, 'lk');
      expect(ce.textContent).toBe('领');
      const line1Clause = controller.getActiveClause()!;
      expect(line1Clause.blockElement).toBe(ce);

      // Simulate pressing Enter creating a child <div> line without clearing host's direct text
      fireKey(ce, 'Enter');
      const line2 = document.createElement('div');
      line2.textContent = line2Text;
      ce.appendChild(line2);
      setCaret(line2.firstChild!, line2Text.length);
      document.dispatchEvent(new Event('selectionchange'));

      // Wait for Line 1's committed 20ms Layer 2 rescore to patch '领' -> '另'
      await new Promise((r) => setTimeout(r, 50));

      expect(ce.firstChild?.nodeType).toBe(Node.TEXT_NODE);
      expect(ce.firstChild?.textContent).toBe('另');
      expect(line2.textContent).toBe(line2Text);
      expect(line1Clause.blockElement).toBe(ce);
      expect(EditorAdapter.getActiveBlock(ce)).toBe(line2);

      // Opening ReselectBar in Line 2 must not hijack Line 1's clause
      fireKey(ce, 'Shift');
      expect(line1Clause.blockElement).toBe(ce);
      fireKey(ce, 'Escape');
    }

    // 1b. Connected sibling <p1> cleared to empty (<p1><br></p1>) must NEVER steal <p2>你好世界</p2>
    rescoreReqs.length = 0;
    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    ce.innerHTML = '<p><br></p><p>你好世界</p>';
    const p1 = ce.children[0] as HTMLParagraphElement;
    const p2 = ce.children[1] as HTMLParagraphElement;
    ce.focus();
    setCaret(p1, 0);
    ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(ce, 'nihc');
    expect(p1.textContent).toBe('你好');
    const p1Clause = controller.getActiveClause()!;
    expect(p1Clause.blockElement).toBe(p1);

    // Commit p1 clause by moving caret to p2, then clear p1 to empty <p><br></p> while connected
    setCaret(p2.firstChild!, 2);
    document.dispatchEvent(new Event('selectionchange'));
    p1.innerHTML = '<br>';

    await new Promise((r) => setTimeout(r, 50));

    expect(p1Clause.blockElement).toBe(p1);
    expect(p1.textContent).toBe('');
    expect(p2.textContent).toBe('你好世界');
    fireKey(ce, 'Shift');
    expect(p1Clause.blockElement).toBe(p1);
    expect(p2.textContent).not.toBe('你好世界');
    fireKey(ce, 'Escape');
    expect(p2.textContent).toBe('你好世界');
  });

  it('Bug 2: verifyCaretAfterFlush never rebinds empty <p1> async patch onto <p2> (savedOutsideBlock) whose text matches expectedText', async () => {
    const ce = document.getElementById('rich-ed') as HTMLDivElement;
    ce.innerHTML = '<p><br></p><p>另</p>';
    const p1 = ce.children[0] as HTMLParagraphElement;
    const p2 = ce.children[1] as HTMLParagraphElement;
    const sel = window.getSelection()!;
    ce.focus();
    const r = document.createRange();
    r.setStart(p2.firstChild!, 1);
    r.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r);

    // Async editor cancels beforeinput and never flushes into <p1> (leaves <p1> empty)
    const onBeforeInput = (ev: Event) => {
      ev.preventDefault();
    };
    ce.addEventListener('beforeinput', onBeforeInput);

    try {
      const settledBlocks: Array<HTMLElement | undefined> = [];
      const ok = EditorAdapter.replaceRange(ce, 0, 0, '另', 1, p1, (settledBlock) => {
        settledBlocks.push(settledBlock);
      });
      expect(ok).toBe(true);

      await new Promise((resolve) => setTimeout(resolve, 40));

      expect(settledBlocks).toEqual([]);
      expect(p1.textContent).toBe('');
      expect(p2.textContent).toBe('另');
      expect(EditorAdapter.getActiveBlock(ce)).toBe(p2);
    } finally {
      ce.removeEventListener('beforeinput', onBeforeInput);
    }
  });

  it('Bug 3: keeps fast multi-syllable async Lexical typing (2nd+ syllable, 3-syllable burst, setTimeout(0) delayed flush) in order', async () => {
    const combo = document.createElement('div');
    combo.setAttribute('contenteditable', 'true');
    combo.setAttribute('role', 'combobox');
    document.body.appendChild(combo);
    const sel = window.getSelection()!;

    const flushMicrotasks = async () => {
      for (let i = 0; i < 10; i++) await Promise.resolve();
    };

    const installAsyncCombobox = (mode: 'microtask' | 'setTimeout0') => {
      let model = '';
      let pendingModel: string | null = null;
      let pendingCaret = 0;
      let scheduled = false;

      const renderDom = (text: string, caret: number) => {
        combo.innerHTML = '';
        if (text === '') {
          const ph = document.createElement('span');
          ph.setAttribute('aria-hidden', 'true');
          combo.appendChild(ph);
          const r = document.createRange();
          r.setStart(combo, 0);
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
          return;
        }
        const p = document.createElement('p');
        const span = document.createElement('span');
        span.setAttribute('data-lexical-text', 'true');
        const tn = document.createTextNode(text);
        span.appendChild(tn);
        p.appendChild(span);
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caret, text.length)));
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const scheduleFlush = () => {
        if (scheduled) return;
        scheduled = true;
        const flushFn = () => {
          scheduled = false;
          if (pendingModel !== null) {
            model = pendingModel;
            pendingModel = null;
            renderDom(model, pendingCaret);
          }
        };
        if (mode === 'microtask') {
          queueMicrotask(flushFn);
        } else {
          setTimeout(flushFn, 0);
        }
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        ev.preventDefault();
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const curText = pendingModel ?? model;
        const curPos = EditorAdapter.getTextAndCaret(combo);
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        let start = curPos ? curPos.caretOffset : curText.length;
        let end = start;
        if (r && !r.collapsed) {
          if (r.startContainer.nodeType === 3 && r.endContainer.nodeType === 3) {
            start = r.startOffset;
            end = r.endOffset;
          } else {
            start = 0;
            end = curText.length;
          }
        }
        start = Math.max(0, Math.min(start, curText.length));
        end = Math.max(start, Math.min(end, curText.length));
        pendingModel = curText.slice(0, start) + data + curText.slice(end);
        pendingCaret = Math.min(start + data.length, pendingModel.length);
        scheduleFlush();
      };

      combo.addEventListener('beforeinput', onBeforeInput);
      const reset = () => {
        model = '';
        pendingModel = null;
        pendingCaret = 0;
        scheduled = false;
        combo.focus();
        renderDom('', 0);
      };
      reset();
      return {
        getModel: () => pendingModel ?? model,
        reset,
        cleanup: () => combo.removeEventListener('beforeinput', onBeforeInput),
      };
    };

    // 3a & 3b: queueMicrotask Lexical combobox
    const microCombo = installAsyncCombobox('microtask');
    try {
      // 3a: 2nd+ syllable fast typing: lk -> flush <p>领</p> -> wd + ma before flush -> "另外吗"
      microCombo.reset();
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(combo, 'lk');
      await flushMicrotasks();
      expect(combo.textContent).toBe('领');

      typeString(combo, 'wdma');
      await flushMicrotasks();
      await flushMicrotasks();
      expect(combo.textContent).toBe('另外吗');
      expect(microCombo.getModel()).toBe('另外吗');
      expect(controller.getActiveClause()?.renderedText).toBe('另外吗');

      // 3b: 3-syllable same-tick burst on empty host
      microCombo.reset();
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(combo, 'lkwdma');
      await flushMicrotasks();
      await flushMicrotasks();
      expect(combo.textContent).toBe('另外吗');
      expect(microCombo.getModel()).toBe('另外吗');
      expect(controller.getActiveClause()?.renderedText).toBe('另外吗');
      expect(controller.getActiveClause()?.blockElement).toBe(combo.querySelector('p'));
    } finally {
      microCombo.cleanup();
    }

    // 3c: setTimeout(0) delayed flush with 2nd syllable queued -> settles to "另外" (NOT "领另外")
    const timeoutCombo = installAsyncCombobox('setTimeout0');
    try {
      timeoutCombo.reset();
      // Start on a fresh animation frame so jsdom's 16ms rAF phase never beats setTimeout(0).
      await new Promise((r) => requestAnimationFrame(() => r(undefined)));
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(combo, 'lkwd');
      for (
        let i = 0;
        i < 50 &&
        (combo.textContent !== '另外' || EditorAdapter.isAsyncFlushPending(combo));
        i++
      ) {
        await new Promise((r) => setTimeout(r, 10));
        await flushMicrotasks();
      }
      expect(combo.textContent).toBe('另外');
      expect(timeoutCombo.getModel()).toBe('另外');
      expect(controller.getActiveClause()?.renderedText).toBe('另外');
      expect(controller.getActiveClause()?.blockElement).toBe(combo.querySelector('p'));
    } finally {
      timeoutCombo.cleanup();
    }
  });

  it('Bug 4a: recovers committed <p1> on immediate Enter after lk on empty Lexical host so highlights and Layer 2 rescore work', async () => {
    controller.destroy();
    const rescoreReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 20,
      },
      rescoreTransport: async (req) => {
        rescoreReqs.push(req);
        const lkSeg = req.segments.find((s) => s.raw === 'lk' && s.text === '领');
        if (lkSeg) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 3,
            patches: [{ segmentId: lkSeg.id, newText: '另', confidence: 0.96 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 3, patches: [] };
      },
    });
    await controller.init();

    const combo = document.createElement('div');
    combo.setAttribute('contenteditable', 'true');
    combo.setAttribute('role', 'combobox');
    document.body.appendChild(combo);
    const sel = window.getSelection()!;
    const flushMicrotasks = async () => {
      for (let i = 0; i < 8; i++) await Promise.resolve();
    };

    const highlightSets = new Map<string, unknown>();
    const origCss = (globalThis as { CSS?: unknown }).CSS;
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    (globalThis as unknown as { CSS: unknown; Highlight: unknown }).CSS = {
      highlights: highlightSets,
    };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    let paragraphs: string[] = [];
    let pendingParagraphs: string[] | null = null;
    let scheduled = false;

    const renderParagraphs = (lines: string[]) => {
      combo.innerHTML = '';
      for (const line of lines) {
        const p = document.createElement('p');
        if (line === '') {
          p.appendChild(document.createElement('br'));
        } else {
          const span = document.createElement('span');
          span.setAttribute('data-lexical-text', 'true');
          span.textContent = line;
          p.appendChild(span);
        }
        combo.appendChild(p);
      }
      const lastP = combo.lastElementChild as HTMLElement | null;
      if (lastP) {
        const r = document.createRange();
        r.setStart(lastP, 0);
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      }
    };

    const onBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText') return;
      ev.preventDefault();
      const base = pendingParagraphs ?? (paragraphs.length > 0 ? [...paragraphs] : ['']);
      const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
      let pIdx = 0;
      if (r) {
        let curNode: Node | null = r.startContainer;
        while (curNode && curNode !== combo) {
          if (curNode.parentNode === combo && curNode instanceof HTMLElement && curNode.tagName === 'P') {
            const foundIdx = Array.prototype.indexOf.call(combo.children, curNode);
            if (foundIdx >= 0) pIdx = foundIdx;
            break;
          }
          curNode = curNode.parentNode;
        }
      }
      const curText = base[pIdx] ?? '';
      let start = curText.length;
      let end = curText.length;
      if (r) {
        if (r.startContainer.nodeType === 3 && r.endContainer.nodeType === 3) {
          start = r.startOffset;
          end = r.endOffset;
        } else if (r.collapsed) {
          start = curText.length;
          end = curText.length;
        } else {
          start = 0;
          end = curText.length;
        }
      }
      start = Math.max(0, Math.min(start, curText.length));
      end = Math.max(start, Math.min(end, curText.length));
      base[pIdx] = curText.slice(0, start) + (ie.data ?? '') + curText.slice(end);
      pendingParagraphs = base;
      if (!scheduled) {
        scheduled = true;
        queueMicrotask(() => {
          scheduled = false;
          if (pendingParagraphs) {
            paragraphs = pendingParagraphs;
            pendingParagraphs = null;
            renderParagraphs(paragraphs);
          }
        });
      }
    };

    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Enter') {
        ev.preventDefault();
        const base = pendingParagraphs ?? (paragraphs.length > 0 ? [...paragraphs] : ['']);
        base.push('');
        pendingParagraphs = base;
        if (!scheduled) {
          scheduled = true;
          queueMicrotask(() => {
            scheduled = false;
            if (pendingParagraphs) {
              paragraphs = pendingParagraphs;
              pendingParagraphs = null;
              renderParagraphs(paragraphs);
            }
          });
        }
      }
    };

    combo.addEventListener('beforeinput', onBeforeInput);
    combo.addEventListener('keydown', onKeyDown);

    try {
      combo.focus();
      const r0 = document.createRange();
      r0.setStart(combo, 0);
      r0.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r0);
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(combo, 'lk');
      fireKey(combo, 'Enter');

      await flushMicrotasks();
      const p1 = combo.children[0] as HTMLElement;
      const p2 = combo.children[1] as HTMLElement;
      expect(p1.textContent).toBe('领');
      expect(p2.textContent).toBe('');

      const committed = controller.getTrackedClauses(combo)[0];
      expect(committed.blockElement).toBe(p1);

      // Move caret back to p1 briefly to verify uncertain highlight works on rebound p1
      const rBack = document.createRange();
      rBack.setStart(p1.firstChild!.firstChild!, 1);
      rBack.collapse(true);
      sel.removeAllRanges();
      sel.addRange(rBack);
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      expect(highlightSets.has('voidinput-uncertain')).toBe(true);

      // Move caret back to p2 before 20ms Layer 2 rescore executes
      const rP2 = document.createRange();
      rP2.setStart(p2, 0);
      rP2.collapse(true);
      sel.removeAllRanges();
      sel.addRange(rP2);
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      await new Promise((r) => setTimeout(r, 50));
      await flushMicrotasks();
      const updatedP1 = combo.children[0] as HTMLElement;
      const updatedP2 = combo.children[1] as HTMLElement;
      expect(rescoreReqs.some((req) => req.segments.some((s) => s.raw === 'lk'))).toBe(true);
      expect(updatedP1.textContent).toBe('另');
      expect(updatedP2.textContent).toBe('');
      expect(EditorAdapter.getActiveBlock(combo)).toBe(updatedP2);

      // Verify ReselectBar also opens on recovered p1
      const rP1End = document.createRange();
      rP1End.setStart(updatedP1.firstChild!.firstChild!, 1);
      rP1End.collapse(true);
      sel.removeAllRanges();
      sel.addRange(rP1End);
      fireKey(combo, ' ', { altKey: true, code: 'Space' });
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(
        controller.getReselectBar().getState().candidates[
          controller.getReselectBar().getState().selectedIndex
        ]
      ).toBe('另');
      fireKey(combo, 'Escape');
    } finally {
      combo.removeEventListener('beforeinput', onBeforeInput);
      combo.removeEventListener('keydown', onKeyDown);
      if (origCss !== undefined) {
        (globalThis as unknown as { CSS: unknown }).CSS = origCss;
      } else {
        delete (globalThis as unknown as { CSS?: unknown }).CSS;
      }
      delete (globalThis as unknown as { Highlight?: unknown }).Highlight;
    }
  });

  it('Bug 4b: measureDomResult recognizes synchronous beforeinput and execCommand host -> <p> wraps without duplicating text nodes', () => {
    const sel = window.getSelection()!;
    const setCaret = (node: Node, off: number) => {
      const r = document.createRange();
      r.setStart(node, off);
      r.collapse(true);
      sel.removeAllRanges();
      sel.addRange(r);
    };

    // Case 1: synchronous beforeinput wraps empty host into <p>领</p>
    const ce1 = document.getElementById('rich-ed') as HTMLDivElement;
    ce1.innerHTML = '';
    const syncBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText') return;
      ev.preventDefault();
      let p = ce1.querySelector('p');
      if (!p) {
        p = document.createElement('p');
        ce1.innerHTML = '';
        ce1.appendChild(p);
      }
      const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
      const cur = p.textContent ?? '';
      const start = r && r.startContainer.nodeType === 3 ? r.startOffset : 0;
      const end = r && r.endContainer.nodeType === 3 ? r.endOffset : cur.length;
      const next = cur.slice(0, start) + (ie.data ?? '') + cur.slice(end);
      p.textContent = next;
      if (p.firstChild) {
        setCaret(p.firstChild, Math.min(start + (ie.data ?? '').length, next.length));
      }
    };
    ce1.addEventListener('beforeinput', syncBeforeInput);
    try {
      ce1.focus();
      setCaret(ce1, 0);
      ce1.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(ce1, 'lk');
      expect(ce1.innerHTML).toBe('<p>领</p>');
      expect(ce1.textContent).toBe('领');
      expect(EditorAdapter.isAsyncFlushPending(ce1)).toBe(false);
      expect(controller.getActiveClause()?.blockElement).toBe(ce1.querySelector('p'));

      typeString(ce1, 'wd');
      expect(ce1.innerHTML).toBe('<p>另外</p>');
    } finally {
      ce1.removeEventListener('beforeinput', syncBeforeInput);
    }

    // Case 2: synchronous execCommand wraps empty host into <p>领</p> without duplicate text nodes
    const ce2 = document.createElement('div');
    ce2.setAttribute('contenteditable', 'true');
    document.body.appendChild(ce2);
    const origExec = document.execCommand;
    document.execCommand = vi.fn((cmd: string, _ui?: boolean, val?: string) => {
      if (cmd === 'insertText' && typeof val === 'string') {
        let p = ce2.querySelector('p');
        if (!p) {
          p = document.createElement('p');
          const tn = document.createTextNode(val);
          p.appendChild(tn);
          ce2.innerHTML = '';
          ce2.appendChild(p);
          setCaret(tn, val.length);
        } else {
          const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
          const cur = p.textContent ?? '';
          const start = r && r.startContainer.nodeType === 3 ? r.startOffset : 0;
          const end = r && r.endContainer.nodeType === 3 ? r.endOffset : cur.length;
          const next = cur.slice(0, start) + val + cur.slice(end);
          p.textContent = next;
          if (p.firstChild) {
            setCaret(p.firstChild, Math.min(start + val.length, next.length));
          }
        }
        ce2.dispatchEvent(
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
      ce2.focus();
      setCaret(ce2, 0);
      ce2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(ce2, 'lk');
      expect(ce2.innerHTML).toBe('<p>领</p>');
      expect(ce2.textContent).toBe('领');
      expect(EditorAdapter.isAsyncFlushPending(ce2)).toBe(false);
      expect(controller.getActiveClause()?.blockElement).toBe(ce2.querySelector('p'));

      typeString(ce2, 'wd');
      expect(ce2.innerHTML).toBe('<p>另外</p>');
    } finally {
      document.execCommand = origExec;
      ce2.remove();
    }
  });

  it('R5 Fix 1 & 2: checks isClauseSyncedWithPendingAsync before ensureClauseSyncedWithDom and allows shrinking async caret at pending.replaceEnd', async () => {
    const combo = document.createElement('div');
    combo.setAttribute('contenteditable', 'true');
    combo.setAttribute('role', 'combobox');
    document.body.appendChild(combo);
    const sel = window.getSelection()!;

    const flushMicrotasks = async () => {
      for (let i = 0; i < 10; i++) await Promise.resolve();
    };

    const installAsyncParagraphEditor = (initialText: string) => {
      let model = initialText;
      let pendingModel: string | null = null;
      let pendingCaret = initialText.length;
      let scheduled = false;

      const render = (text: string, caret: number) => {
        combo.innerHTML = '';
        const p = document.createElement('p');
        if (text === '') {
          p.appendChild(document.createElement('br'));
          combo.appendChild(p);
          const r = document.createRange();
          r.setStart(p, 0);
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
          return;
        }
        const tn = document.createTextNode(text);
        p.appendChild(tn);
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caret, text.length)));
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        ev.preventDefault();
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const curText = pendingModel ?? model;
        const curPos = EditorAdapter.getTextAndCaret(combo);
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        let start = curPos ? curPos.caretOffset : curText.length;
        let end = start;
        if (r && !r.collapsed) {
          if (r.startContainer.nodeType === 3 && r.endContainer.nodeType === 3) {
            start = r.startOffset;
            end = r.endOffset;
          } else {
            start = 0;
            end = curText.length;
          }
        }
        start = Math.max(0, Math.min(start, curText.length));
        end = Math.max(start, Math.min(end, curText.length));
        pendingModel = curText.slice(0, start) + data + curText.slice(end);
        pendingCaret = Math.min(start + data.length, pendingModel.length);
        if (!scheduled) {
          scheduled = true;
          queueMicrotask(() => {
            scheduled = false;
            if (pendingModel !== null) {
              model = pendingModel;
              pendingModel = null;
              render(model, pendingCaret);
            }
          });
        }
      };

      combo.addEventListener('beforeinput', onBeforeInput);
      const reset = (text: string) => {
        model = text;
        pendingModel = null;
        pendingCaret = text.length;
        scheduled = false;
        combo.focus();
        render(text, text.length);
        combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      };
      reset(initialText);
      return {
        getModel: () => pendingModel ?? model,
        reset,
        cleanup: () => combo.removeEventListener('beforeinput', onBeforeInput),
      };
    };

    const editor = installAsyncParagraphEditor('看');
    try {
      // 1a. <p>看</p> + same-tick kj + ba -> must not re-anchor onto earlier '看' at offset 0
      typeString(combo, 'kjba');
      await flushMicrotasks();
      expect(combo.textContent).toBe('看' + '看吧');
      expect(editor.getModel()).toBe('看看吧');
      expect(controller.getActiveClause()?.anchorOffset).toBe(1);
      expect(controller.getActiveClause()?.renderedText).toBe('看吧');

      // 1b. <p>我觉得不错，</p> + same-tick wo + mf -> "我觉得不错，我们" (not "我们觉得不错，我")
      editor.reset('我觉得不错，');
      typeString(combo, 'womf');
      await flushMicrotasks();
      expect(combo.textContent).toBe('我觉得不错，我们');
      expect(editor.getModel()).toBe('我觉得不错，我们');
      expect(controller.getActiveClause()?.anchorOffset).toBe(6);

      // 2. Shrinking async edit: <p>你好</p> + Backspace (splits to '你' + ghost 'h') + same-tick 'a' -> "你哈" (not "你h")
      editor.reset('');
      typeString(combo, 'nihc');
      await flushMicrotasks();
      expect(combo.textContent).toBe('你好');

      fireKey(combo, 'Backspace');
      fireKey(combo, 'a');
      await flushMicrotasks();
      await flushMicrotasks();
      expect(combo.textContent).toBe('你哈');
      expect(editor.getModel()).toBe('你哈');
      expect(controller.getActiveClause()?.renderedText).toBe('你哈');

      // 2b. Shrinking async edit without Backspace: <p>bug</p> + 'o' ('不过', len 2 < 3) + same-tick 'ba' -> '不过把'
      editor.reset('');
      typeString(combo, 'bug');
      await flushMicrotasks();
      expect(combo.textContent).toBe('bug');

      typeString(combo, 'oba');
      await flushMicrotasks();
      await flushMicrotasks();
      expect(combo.textContent).toBe('不过把');
      expect(editor.getModel()).toBe('不过把');
      expect(controller.getActiveClause()?.renderedText).toBe('不过把');
    } finally {
      editor.cleanup();
      combo.remove();
    }
  });

  it('R5 Fix 3 & 4: keeps same-tick lkwd + Enter in <p1>, preserves <p2> caret, and rebinds detached <p1> on immediate Enter after lk', async () => {
    controller.destroy();
    const rescoreReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 20,
      },
      rescoreTransport: async (req) => {
        rescoreReqs.push(req);
        const lkSeg = req.segments.find((s) => s.raw === 'lk' && s.text === '领');
        if (lkSeg) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 3,
            patches: [{ segmentId: lkSeg.id, newText: '另', confidence: 0.96 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 3, patches: [] };
      },
    });
    await controller.init();

    const createCombobox = () => {
      const el = document.createElement('div');
      el.setAttribute('contenteditable', 'true');
      el.setAttribute('role', 'combobox');
      document.body.appendChild(el);
      return el;
    };
    const sel = window.getSelection()!;
    const flushMicrotasks = async () => {
      for (let i = 0; i < 10; i++) await Promise.resolve();
    };

    const highlightSets = new Map<string, unknown>();
    const origCss = (globalThis as { CSS?: unknown }).CSS;
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    (globalThis as unknown as { CSS: unknown; Highlight: unknown }).CSS = {
      highlights: highlightSets,
    };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    const installMultiParagraphLexical = (combo: HTMLElement, startEmptyHost: boolean) => {
      let paragraphs: string[] = startEmptyHost ? [] : [''];
      let pendingParagraphs: string[] | null = null;
      let activeParaIdx = 0;
      let pendingParaCaret = 0;
      let scheduled = false;

      const render = (lines: string[], caretParaIdx: number, caretOffset: number) => {
        combo.innerHTML = '';
        if (lines.length === 0) {
          const ph = document.createElement('span');
          ph.setAttribute('aria-hidden', 'true');
          combo.appendChild(ph);
          const r = document.createRange();
          r.setStart(combo, 0);
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
          return;
        }
        for (const line of lines) {
          const p = document.createElement('p');
          if (line === '') {
            p.appendChild(document.createElement('br'));
          } else {
            const span = document.createElement('span');
            span.setAttribute('data-lexical-text', 'true');
            span.textContent = line;
            p.appendChild(span);
          }
          combo.appendChild(p);
        }
        const targetP = combo.children[
          Math.max(0, Math.min(caretParaIdx, combo.children.length - 1))
        ] as HTMLElement | undefined;
        if (targetP) {
          const tn = targetP.querySelector('span')?.firstChild;
          const r = document.createRange();
          if (tn && tn.nodeType === 3) {
            r.setStart(tn, Math.max(0, Math.min(caretOffset, tn.textContent?.length ?? 0)));
          } else {
            r.setStart(targetP, 0);
          }
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
        }
      };

      const scheduleFlush = () => {
        if (scheduled) return;
        scheduled = true;
        queueMicrotask(() => {
          scheduled = false;
          if (pendingParagraphs) {
            paragraphs = pendingParagraphs;
            pendingParagraphs = null;
            render(paragraphs, activeParaIdx, pendingParaCaret);
          }
        });
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText') return;
        ev.preventDefault();
        const base = pendingParagraphs ?? (paragraphs.length > 0 ? [...paragraphs] : ['']);
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        let pIdx = 0;
        if (r) {
          let curNode: Node | null = r.startContainer;
          while (curNode && curNode !== combo) {
            if (curNode.parentNode === combo && curNode instanceof HTMLElement && curNode.tagName === 'P') {
              const foundIdx = Array.prototype.indexOf.call(combo.children, curNode);
              if (foundIdx >= 0) pIdx = foundIdx;
              break;
            }
            curNode = curNode.parentNode;
          }
        }
        const curText = base[pIdx] ?? '';
        let start = curText.length;
        let end = curText.length;
        if (r) {
          if (r.startContainer.nodeType === 3 && r.endContainer.nodeType === 3) {
            start = r.startOffset;
            end = r.endOffset;
          } else if (r.collapsed) {
            start = curText.length;
            end = curText.length;
          } else {
            start = 0;
            end = curText.length;
          }
        }
        start = Math.max(0, Math.min(start, curText.length));
        end = Math.max(start, Math.min(end, curText.length));
        base[pIdx] = curText.slice(0, start) + (ie.data ?? '') + curText.slice(end);
        pendingParagraphs = base;
        activeParaIdx = pIdx;
        pendingParaCaret = start + (ie.data ?? '').length;
        scheduleFlush();
      };

      const onKeyDown = (ev: KeyboardEvent) => {
        if (ev.key === 'Enter') {
          ev.preventDefault();
          const base = pendingParagraphs ?? (paragraphs.length > 0 ? [...paragraphs] : ['']);
          base.push('');
          pendingParagraphs = base;
          activeParaIdx = base.length - 1;
          pendingParaCaret = 0;
          scheduleFlush();
        }
      };

      combo.addEventListener('beforeinput', onBeforeInput);
      combo.addEventListener('keydown', onKeyDown);
      combo.focus();
      render(paragraphs, 0, 0);
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      return {
        getParagraphs: () => pendingParagraphs ?? paragraphs,
        cleanup: () => {
          combo.removeEventListener('beforeinput', onBeforeInput);
          combo.removeEventListener('keydown', onKeyDown);
          combo.remove();
        },
      };
    };

    try {
      // 3a. Same-tick lkwd + Enter starting from <p><br></p> where <p1> is detached & replaced
      const combo1 = createCombobox();
      const pEditor = installMultiParagraphLexical(combo1, false);
      try {
        typeString(combo1, 'lkwd');
        fireKey(combo1, 'Enter');
        await flushMicrotasks();

        expect(pEditor.getParagraphs()).toEqual(['另外', '']);
        expect(combo1.children.length).toBe(2);
        const p1 = combo1.children[0] as HTMLElement;
        const p2 = combo1.children[1] as HTMLElement;
        expect(p1.textContent).toBe('另外');
        expect(p2.textContent).toBe('');
        // EditorAdapter must restore outside selection to <p2> after patching <p1>
        expect(EditorAdapter.getActiveBlock(combo1)).toBe(p2);
        const tracked = controller.getTrackedClauses(combo1);
        expect(tracked).toHaveLength(1);
        expect(tracked[0]?.blockElement).toBe(p1);
      } finally {
        pEditor.cleanup();
      }

      // 3b. Same-tick lkwd + Enter starting from empty host (div[role=combobox])
      const combo2 = createCombobox();
      const hostEditor = installMultiParagraphLexical(combo2, true);
      try {
        typeString(combo2, 'lkwd');
        fireKey(combo2, 'Enter');
        await flushMicrotasks();

        expect(hostEditor.getParagraphs()).toEqual(['另外', '']);
        expect(combo2.children.length).toBe(2);
        const p1 = combo2.children[0] as HTMLElement;
        const p2 = combo2.children[1] as HTMLElement;
        expect(p1.textContent).toBe('另外');
        expect(p2.textContent).toBe('');
        expect(EditorAdapter.getActiveBlock(combo2)).toBe(p2);
        const tracked = controller.getTrackedClauses(combo2);
        expect(tracked).toHaveLength(1);
        expect(tracked[0]?.blockElement).toBe(p1);
      } finally {
        hostEditor.cleanup();
      }

      // 3c. Same-tick 3-syllable lkwdma + Enter starting from empty host
      const combo3 = createCombobox();
      const burstEditor = installMultiParagraphLexical(combo3, true);
      try {
        typeString(combo3, 'lkwdma');
        fireKey(combo3, 'Enter');
        await flushMicrotasks();
        await flushMicrotasks();

        expect(burstEditor.getParagraphs()).toEqual(['另外吗', '']);
        expect(combo3.children.length).toBe(2);
        const p1 = combo3.children[0] as HTMLElement;
        const p2 = combo3.children[1] as HTMLElement;
        expect(p1.textContent).toBe('另外吗');
        expect(p2.textContent).toBe('');
        expect(EditorAdapter.getActiveBlock(combo3)).toBe(p2);
        const tracked = controller.getTrackedClauses(combo3);
        expect(tracked).toHaveLength(1);
        expect(tracked[0]?.blockElement).toBe(p1);
      } finally {
        burstEditor.cleanup();
      }

      // 4. Same-tick lk + Enter starting from <p><br></p> where <p1_old> is detached & replaced by [p1_new('领'), p2_new('')]
      rescoreReqs.length = 0;
      const combo4 = createCombobox();
      const pCommitEditor = installMultiParagraphLexical(combo4, false);
      try {
        const oldP1 = combo4.children[0] as HTMLElement;
        typeString(combo4, 'lk');
        fireKey(combo4, 'Enter');
        await flushMicrotasks();

        expect(oldP1.isConnected).toBe(false);
        const p1New = combo4.children[0] as HTMLElement;
        const p2New = combo4.children[1] as HTMLElement;
        expect(p1New.textContent).toBe('领');
        expect(p2New.textContent).toBe('');
        expect(EditorAdapter.getActiveBlock(combo4)).toBe(p2New);

        const tracked = controller.getTrackedClauses(combo4);
        expect(tracked).toHaveLength(1);
        const committed = tracked[0]!;
        expect(committed.blockElement).toBe(p1New);

        // Layer 2 OpenJev rescore runs on recovered p1_new ('领' -> '另') while caret stays in p2_new
        await new Promise((r) => setTimeout(r, 50));
        await flushMicrotasks();
        const p1AfterRescore = combo4.children[0] as HTMLElement;
        const p2AfterRescore = combo4.children[1] as HTMLElement;
        expect(rescoreReqs.some((req) => req.segments.some((s) => s.raw === 'lk'))).toBe(true);
        expect(p1AfterRescore.textContent).toBe('另');
        expect(p2AfterRescore.textContent).toBe('');
        expect(EditorAdapter.getActiveBlock(combo4)).toBe(p2AfterRescore);
      } finally {
        pCommitEditor.cleanup();
      }
    } finally {
      if (origCss !== undefined) {
        (globalThis as unknown as { CSS: unknown }).CSS = origCss;
      } else {
        delete (globalThis as unknown as { CSS?: unknown }).CSS;
      }
      delete (globalThis as unknown as { Highlight?: unknown }).Highlight;
    }
  });

  it('types deallocation and OOV misallocation interactively with simulated OpenJev de/mi priors without splitting', async () => {
    controller.destroy();
    document.body.innerHTML = `<input id="oov-input" type="text" />`;
    const priorReqs: string[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req: RescoreRequest) => {
        priorReqs.push(req.segments.map((s) => `${s.raw}:${s.text}`).join('|'));
        const deSeg = req.segments.find((s) => s.raw === 'de' && s.text === '的');
        const miSeg = req.segments.find((s) => s.raw === 'mi' && (s.text === '迷' || s.text === '密'));
        const target = deSeg ?? miSeg;
        if (target) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 3,
            patches: [],
            confirmations: [{ segmentId: target.id, text: target.text, confidence: 0.94 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 3, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('oov-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Simulate typing "deallo" and pausing so OpenJev confirms de=[的] prior (or mid-word prior)
    typeString(input, 'de');
    await new Promise((r) => setTimeout(r, 25));
    typeString(input, 'allocation');
    expect(input.value).toBe('deallocation');
    expect(controller.getActiveClause()?.aiOverrides.some((o) => o.raw === 'de')).toBe(false);

    fireKey(input, ' ');
    // Simulate OOV morphological word "misallocation" with mi=[密] prior mid-word
    typeString(input, 'mi');
    await new Promise((r) => setTimeout(r, 25));
    typeString(input, 'sa');
    await new Promise((r) => setTimeout(r, 25));
    typeString(input, 'llocation');
    expect(input.value).toBe('deallocation misallocation');
    expect(controller.getActiveClause()?.aiOverrides.some((o) => o.raw === 'mi')).toBe(false);
    expect(priorReqs.length).toBeGreaterThanOrEqual(1);
  });

  it('recovers broken OOV token (deqlloc and vegedeqlloc) in 1 ArrowUp via ReselectBar and learns prefix protection into UserLexicon', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. Standalone broken OOV word "deqlloc" -> single Shift tap immediately recovers whole span "deqlloc"!
    typeString(input, 'deqlloc');
    expect(input.value).not.toBe('deqlloc');

    fireKey(input, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);
    expect(input.value).toBe('deqlloc');
    fireKey(input, 'Enter');
    expect(bar.isVisible()).toBe(false);
    controller.flushPendingLearnings(true);

    // Re-typing prefix "deqllo" and full "deqlloc" stays English cleanly via UserLexicon
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'deqllo');
    expect(input.value).toBe('deqllo');
    fireKey(input, 'c');
    expect(input.value).toBe('deqlloc');

    // 2. Leading unspaced Chinese phrase + broken OOV tail ("vegedexyz" -> "这个的寻z" -> single Shift tap -> "这个 dexyz")
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'vegedexyz');
    expect(input.value.startsWith('这个')).toBe(true);
    expect(input.value).not.toBe('这个 dexyz');

    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    expect(input.value).toBe('这个 dexyz');
    fireKey(input, 'Enter');
    expect(bar.isVisible()).toBe(false);
  });

  it('types aj->an Chinese words and phrases interactively while keeping ajax/major in English', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'ajqrfhajdaaj');
    expect(input.value).toBe('安全方案答案');

    fireKey(input, ' ');
    typeString(input, 'ajax');
    expect(input.value).toBe('安全方案答案 ajax');

    fireKey(input, ' ');
    typeString(input, 'major');
    expect(input.value).toBe('安全方案答案 ajax major');

    // Continuing with ajqr switches back cleanly to Chinese 安全 after English
    fireKey(input, ' ');
    typeString(input, 'ajqr');
    expect(input.value).toBe('安全方案答案 ajax major 安全');

    // Single syllable aj in a fresh clause decodes to Chinese and opens ReselectBar with an-series characters and raw "aj"
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'aj');
    expect(input.value).toMatch(/^[安按案]$/);
    fireKey(input, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);
    const cands = bar.getState().candidates;
    expect(cands).toContain('aj');
    expect(cands).toContain('按');
    expect(cands).toContain('安');
  });

  it('keeps caret on the LEFT during Look-Right candidate stepping, confirm, cancel, and re-Shift across input, contenteditable, and async Lexical, while keeping end-of-clause caret on the RIGHT', async () => {
    const bar = controller.getReselectBar();

    // === Part 1: Standard <input> — Look-Right-First keeps caret on LEFT ===
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    const moveInputLeft = (el: HTMLInputElement, nextOffset: number) => {
      el.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
      el.setSelectionRange(nextOffset, nextOffset);
      document.dispatchEvent(new Event('selectionchange'));
      el.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
    };

    // 1a. Same-length Chinese char: 今天|我 -> Alt+Space centers on '我', ArrowDown -> 今天|握 (caret stays at 2), Enter confirms at 2, Shift/Alt+Space re-opens!
    typeString(input, 'jbtmwo');
    expect(input.value).toBe('今天我');
    moveInputLeft(input, 2); // 今天|我

    if (!bar.isVisible()) {
      fireKey(input, ' ', { altKey: true, code: 'Space' });
    }
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('我');

    const pickedSecond = bar.getState().candidates[bar.getState().visiblePickOptionIndices[1]];
    fireKey(input, '2');
    expect(bar.isVisible()).toBe(false);
    expect(input.value).toBe(`今天${pickedSecond}`);
    expect(input.selectionStart).toBe(2);

    // Re-opening right after confirm targets the SAME edited character!
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe(pickedSecond);
    fireKey(input, 'Escape');
    expect(input.selectionStart).toBe(2);

    // 1b. Length-changing Chinese -> Upper-wing raw/EN: 今天|测试 -> Tab + pick ceui (caret at LEFT of ceui)
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'jbtmceui');
    expect(input.value).toBe('今天测试');
    moveInputLeft(input, 2); // 今天|测试

    if (!bar.isVisible()) {
      fireKey(input, ' ', { altKey: true, code: 'Space' });
    }
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('测');

    expect(pickCharCandidate(input, bar, 'en', (t) => t === 'ceui')).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(input.selectionStart).toBe(input.value.indexOf('ceui'));
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('ceui');
    fireKey(input, 'Escape');

    // 1c. English -> Chinese length change from left: 今天 |de -> ArrowDown -> 今天 |的 (caret stays at 3)
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'jbtm');
    fireKey(input, ' ');
    typeString(input, 'de');
    expect(input.value).toBe('今天 de');
    moveInputLeft(input, 3); // 今天 |de
    if (!bar.isVisible()) {
      fireKey(input, ' ', { altKey: true, code: 'Space' });
    }
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('de');
    fireKey(input, 'ArrowDown');
    expect(input.value).toBe('今天 的');
    expect(input.selectionStart).toBe(3);
    fireKey(input, 'Enter');
    expect(input.selectionStart).toBe(3);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('的');
    fireKey(input, 'Escape');

    // 1d. Broken OOV whole-word recovery from mid-token left caret:
    //     - `这个|的寻z` -> Shift -> `这个 |dexyz`, Escape restores caret to 2!
    //     - `<textarea>` `deqlloc` (caret mid-token at 1) -> Shift -> `|deqlloc` (caret at 0), Escape restores 1!
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'vegedexyz');
    expect(input.value.startsWith('这个')).toBe(true);
    moveInputLeft(input, 2); // 这个|的寻z
    if (!bar.isVisible()) {
      fireKey(input, 'Shift');
    }
    expect(bar.isVisible()).toBe(true);
    expect(input.value).toBe('这个 dexyz');
    expect(input.selectionStart).toBe(3); // `这个 |dexyz`
    fireKey(input, 'Escape');
    expect(input.selectionStart).toBe(2);

    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(area, 'deqlloc');
    expect(area.value).not.toBe('deqlloc');
    area.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
    area.setSelectionRange(1, 1);
    document.dispatchEvent(new Event('selectionchange'));
    area.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
    if (!bar.isVisible()) {
      fireKey(area, 'Shift');
    }
    expect(bar.isVisible()).toBe(true);
    expect(area.value).toBe('deqlloc');
    expect(area.selectionStart).toBe(0);
    fireKey(area, 'Escape');
    expect(area.value).not.toBe('deqlloc');
    expect(area.selectionStart).toBe(1);

    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1e. End-of-clause fallback (`今天我|`): caret MUST stay at RIGHT (offset 3) so user can keep typing immediately!
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'jbtmwo');
    expect(input.value).toBe('今天我');
    expect(input.selectionStart).toBe(3);
    fireKey(input, ' ', { altKey: true, code: 'Space' });
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('我');
    fireKey(input, 'ArrowDown');
    expect(input.selectionStart).toBe(3);
    const endChosen = input.value;
    fireKey(input, 'Enter');
    expect(input.selectionStart).toBe(3);
    typeString(input, 'ma');
    expect(input.value).toBe(`${endChosen}吗`);
    expect(input.selectionStart).toBe(4);

    // === Part 2: Synchronous contenteditable + mouse click candidate selection ===
    let capturedBarShadow: ShadowRoot | null = null;
    const origAttach = Element.prototype.attachShadow;
    const attachSpy = vi.spyOn(Element.prototype, 'attachShadow').mockImplementation(function (
      this: Element,
      init: ShadowRootInit
    ) {
      const sr = origAttach.call(this, init);
      if (this.getAttribute('data-voidinput-ui') === 'reselect-bar') {
        capturedBarShadow = sr;
      }
      return sr;
    });

    try {
      controller.destroy();
      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 10,
        settings: { defaultActive: true, rescoreDelayMs: 120 },
      });
      await controller.init();
      const ceBar = controller.getReselectBar();

      const richEd = document.getElementById('rich-ed') as HTMLDivElement;
      richEd.innerHTML = '<p></p>';
      const pEl = richEd.firstElementChild as HTMLElement;
      const sel = window.getSelection()!;
      const setRichCaret = (off: number) => {
        const tn = pEl.firstChild as Text | null;
        const r = document.createRange();
        if (tn && tn.nodeType === 3) {
          r.setStart(tn, Math.max(0, Math.min(off, tn.data.length)));
        } else {
          r.setStart(pEl, 0);
        }
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      richEd.focus();
      setRichCaret(0);
      richEd.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(richEd, 'jbtmwo');
      expect(pEl.textContent).toBe('今天我');

      // Move caret to LEFT of '我' (今天|我, offset 2)
      richEd.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
      setRichCaret(2);
      document.dispatchEvent(new Event('selectionchange'));
      richEd.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowLeft', bubbles: true, cancelable: true }));

      if (!ceBar.isVisible()) {
        fireKey(richEd, ' ', { altKey: true, code: 'Space' });
      }
      expect(ceBar.isVisible()).toBe(true);
      expect(ceBar.getState().candidates[ceBar.getState().selectedIndex]).toBe('我');

      fireKey(richEd, 'ArrowDown');
      expect(EditorAdapter.getTextAndCaret(richEd)?.caretOffset).toBe(2);

      // Click a candidate directly in ReselectBar Shadow DOM -> confirms AND keeps caret at 2!
      const clickCand = Array.from(capturedBarShadow!.querySelectorAll('.vi-cand')).find(
        (el) => el.getAttribute('data-active') !== 'true' && Number(el.getAttribute('data-index')) > ceBar.getState().selectedIndex
      ) as HTMLElement;
      expect(clickCand).toBeTruthy();
      const clickedChar = clickCand.querySelector('.vi-text')?.textContent ?? '';
      clickCand.dispatchEvent(
        new MouseEvent('mousedown', { bubbles: true, cancelable: true, composed: true })
      );
      expect(ceBar.isVisible()).toBe(false);
      expect(pEl.textContent).toBe(`今天${clickedChar}`);
      expect(EditorAdapter.getTextAndCaret(richEd)?.caretOffset).toBe(2);

      // Re-opening targets the clicked character cleanly
      fireKey(richEd, ' ', { altKey: true, code: 'Space' });
      expect(ceBar.isVisible()).toBe(true);
      expect(ceBar.getState().candidates[ceBar.getState().selectedIndex]).toBe(clickedChar);
      fireKey(richEd, 'Escape');
      expect(EditorAdapter.getTextAndCaret(richEd)?.caretOffset).toBe(2);
    } finally {
      attachSpy.mockRestore();
    }

    // === Part 3: Lexical-style async contenteditable (recreates <p><span> on microtask and pushes caret to end of inserted char) ===
    const combo = document.createElement('div');
    combo.setAttribute('contenteditable', 'true');
    combo.setAttribute('role', 'combobox');
    document.body.appendChild(combo);

    let lexModel = '';
    let lexPendingModel: string | null = null;
    let lexPendingCaret = 0;
    let lexScheduled = false;
    const lexSel = window.getSelection()!;

    const lexRender = (text: string, caret: number) => {
      combo.innerHTML = '';
      const p = document.createElement('p');
      if (text) {
        const span = document.createElement('span');
        span.setAttribute('data-lexical-text', 'true');
        const tn = document.createTextNode(text);
        span.appendChild(tn);
        p.appendChild(span);
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caret, tn.data.length)));
        r.collapse(true);
        lexSel.removeAllRanges();
        lexSel.addRange(r);
      } else {
        p.appendChild(document.createElement('br'));
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(p, 0);
        r.collapse(true);
        lexSel.removeAllRanges();
        lexSel.addRange(r);
      }
    };

    const onLexBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
      ev.preventDefault();
      const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
      const curText = lexPendingModel ?? lexModel;
      const curPos = EditorAdapter.getTextAndCaret(combo);
      const r = lexSel.rangeCount > 0 ? lexSel.getRangeAt(0) : null;
      let start = curPos ? curPos.caretOffset : curText.length;
      let end = start;
      if (r && !r.collapsed) {
        if (r.startContainer.nodeType === 3 && r.endContainer.nodeType === 3) {
          start = r.startOffset;
          end = r.endOffset;
        } else {
          start = 0;
          end = curText.length;
        }
      }
      start = Math.max(0, Math.min(start, curText.length));
      end = Math.max(start, Math.min(end, curText.length));
      lexPendingModel = curText.slice(0, start) + data + curText.slice(end);
      // Lexical natively moves caret to end of inserted replacement (`start + data.length`)!
      lexPendingCaret = Math.min(start + data.length, lexPendingModel.length);
      if (!lexScheduled) {
        lexScheduled = true;
        queueMicrotask(() => {
          lexScheduled = false;
          if (lexPendingModel !== null) {
            lexModel = lexPendingModel;
            lexPendingModel = null;
            lexRender(lexModel, lexPendingCaret);
          }
        });
      }
    };

    const flushLexMicrotasks = async () => {
      for (let i = 0; i < 6; i++) {
        await Promise.resolve();
      }
    };

    combo.addEventListener('beforeinput', onLexBeforeInput);
    try {
      lexRender('', 0);
      combo.focus();
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      for (const ch of 'jbtmwo') {
        fireKey(combo, ch);
        await flushLexMicrotasks();
      }
      expect(combo.textContent).toBe('今天我');
      expect(EditorAdapter.getTextAndCaret(combo)?.caretOffset).toBe(3);

      // Move caret to LEFT of '我' (今天|我, offset 2)
      combo.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
      lexRender('今天我', 2);
      document.dispatchEvent(new Event('selectionchange'));
      combo.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowLeft', bubbles: true, cancelable: true }));

      const lexBar = controller.getReselectBar();
      if (!lexBar.isVisible()) {
        fireKey(combo, ' ', { altKey: true, code: 'Space' });
      }
      expect(lexBar.isVisible()).toBe(true);
      expect(lexBar.getState().candidates[lexBar.getState().selectedIndex]).toBe('我');

      // Preview in Lexical async -> EditorAdapter restores caret from 3 back to 2 (LEFT of replaced char)!
      const ctrlAnyLex = controller as unknown as {
        previewSession: { enCount: number };
        applyPreviewOption: (s: unknown, idx: number) => void;
      };
      ctrlAnyLex.applyPreviewOption(ctrlAnyLex.previewSession, lexBar.getState().selectedIndex + 1);
      await flushLexMicrotasks();
      const afterLexDown = EditorAdapter.getTextAndCaret(combo);
      expect(afterLexDown?.text).not.toBe('今天我');
      expect(afterLexDown?.caretOffset).toBe(2);
      expect(lexBar.isVisible()).toBe(true);
      const lexPreviewedChar = afterLexDown!.text[2];

      // Escape in Lexical async reverts to 今天我 AND restores caret to 2
      fireKey(combo, 'Escape');
      await flushLexMicrotasks();
      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '今天我', caretOffset: 2 });
      expect(lexBar.isVisible()).toBe(false);

      // Re-open and pick 2nd candidate with digit key -> caret remains at 2, re-open edits same char!
      fireKey(combo, ' ', { altKey: true, code: 'Space' });
      expect(lexBar.isVisible()).toBe(true);
      fireKey(combo, '2');
      await flushLexMicrotasks();
      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({
        text: `今天${lexPreviewedChar}`,
        caretOffset: 2,
      });
      expect(lexBar.isVisible()).toBe(false);
      expect(EditorAdapter.getTextAndCaret(combo)?.caretOffset).toBe(2);

      fireKey(combo, ' ', { altKey: true, code: 'Space' });
      expect(lexBar.isVisible()).toBe(true);
      expect(lexBar.getState().candidates[lexBar.getState().selectedIndex]).toBe(lexPreviewedChar);
      fireKey(combo, 'Escape');

      // End-of-clause fallback in Lexical async (caret at 3) keeps caret at 3 after async flush
      combo.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
      lexRender(`今天${lexPreviewedChar}`, 3);
      document.dispatchEvent(new Event('selectionchange'));
      combo.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowRight', bubbles: true, cancelable: true }));
      if (!lexBar.isVisible()) {
        fireKey(combo, 'Shift');
      }
      expect(lexBar.isVisible()).toBe(true);
      fireKey(combo, 'ArrowDown');
      await flushLexMicrotasks();
      expect(EditorAdapter.getTextAndCaret(combo)?.caretOffset).toBe(3);
      fireKey(combo, 'Enter');
      expect(EditorAdapter.getTextAndCaret(combo)?.caretOffset).toBe(3);
    } finally {
      combo.removeEventListener('beforeinput', onLexBeforeInput);
      combo.remove();
    }
  });

  it('restores mid-word caretOffset (de|bug -> |Debug -> de|bug) when stepping back to centerIndex, for both Space and Escape', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Pass 1: type "debug", move caret to 2 (de|bug), Shift 1-tap -> |Debug -> ArrowDown -> de|bug -> Space
    typeString(input, 'debug');
    expect(input.value).toBe('debug');
    input.setSelectionRange(2, 2);
    document.dispatchEvent(new Event('selectionchange'));

    const bar = controller.getReselectBar();
    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    expect(input.value).toBe('Debug');
    expect(input.selectionStart).toBe(0);

    fireKey(input, 'ArrowDown');
    expect(input.value).toBe('debug');
    expect(input.selectionStart).toBe(2);

    const spaceEv = fireKey(input, ' ');
    expect(spaceEv.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(input.selectionStart).toBe(2);
    expect(input.value).toBe('debug');

    // Pass 2: fresh input, type "debug", move caret to 2, Shift 1-tap -> |Debug -> ArrowDown -> de|bug -> Escape
    input.value = '';
    input.setSelectionRange(0, 0);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    typeString(input, 'debug');
    expect(input.value).toBe('debug');
    input.setSelectionRange(2, 2);
    document.dispatchEvent(new Event('selectionchange'));

    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    expect(input.value).toBe('Debug');
    expect(input.selectionStart).toBe(0);

    fireKey(input, 'ArrowDown');
    expect(input.value).toBe('debug');
    expect(input.selectionStart).toBe(2);

    fireKey(input, 'Escape');
    expect(bar.isVisible()).toBe(false);
    expect(input.value).toBe('debug');
    expect(input.selectionStart).toBe(2);
  });

  it('does not double-paste "今天 dede" in async Lexical when stepping back to centerIndex and pressing Escape before microtask flush', async () => {
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        rescoreDelayMs: 25,
        autoSpaceCjkLatin: true,
      },
      idlePatchWindowMs: 10,
    });
    await controller.init();

    const combo = document.createElement('div');
    combo.setAttribute('contenteditable', 'true');
    combo.setAttribute('role', 'combobox');
    document.body.appendChild(combo);

    let lexModel = '';
    let lexPendingModel: string | null = null;
    let lexPendingCaret = 0;
    let lexScheduled = false;
    const lexSel = window.getSelection()!;

    const lexRender = (text: string, caret: number) => {
      combo.innerHTML = '';
      const p = document.createElement('p');
      if (text) {
        const span = document.createElement('span');
        span.setAttribute('data-lexical-text', 'true');
        const tn = document.createTextNode(text);
        span.appendChild(tn);
        p.appendChild(span);
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caret, tn.data.length)));
        r.collapse(true);
        lexSel.removeAllRanges();
        lexSel.addRange(r);
      } else {
        p.appendChild(document.createElement('br'));
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(p, 0);
        r.collapse(true);
        lexSel.removeAllRanges();
        lexSel.addRange(r);
      }
    };

    const onLexBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
      ev.preventDefault();
      const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
      const curText = lexPendingModel ?? lexModel;
      const curPos = EditorAdapter.getTextAndCaret(combo);
      const r = lexSel.rangeCount > 0 ? lexSel.getRangeAt(0) : null;
      let start = curPos ? curPos.caretOffset : curText.length;
      let end = start;
      if (r && !r.collapsed) {
        if (r.startContainer.nodeType === 3 && r.endContainer.nodeType === 3) {
          start = r.startOffset;
          end = r.endOffset;
        } else {
          start = 0;
          end = curText.length;
        }
      }
      start = Math.max(0, Math.min(start, curText.length));
      end = Math.max(start, Math.min(end, curText.length));
      lexPendingModel = curText.slice(0, start) + data + curText.slice(end);
      lexPendingCaret = Math.min(start + data.length, lexPendingModel.length);
      if (!lexScheduled) {
        lexScheduled = true;
        queueMicrotask(() => {
          lexScheduled = false;
          if (lexPendingModel !== null) {
            lexModel = lexPendingModel;
            lexPendingModel = null;
            lexRender(lexModel, lexPendingCaret);
          }
        });
      }
    };

    const flushLexMicrotasks = async () => {
      for (let i = 0; i < 6; i++) {
        await Promise.resolve();
      }
    };

    combo.addEventListener('beforeinput', onLexBeforeInput);
    try {
      lexRender('', 0);
      combo.focus();
      combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      for (const ch of 'jbtmde') {
        fireKey(combo, ch);
        await flushLexMicrotasks();
      }
      expect(combo.textContent).toBe('今天的');
      expect(EditorAdapter.getTextAndCaret(combo)?.caretOffset).toBe(3);

      // Switch '的' -> 'de' and confirm so editor has "今天de" with caret at 2 (今天|de)
      combo.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
      lexModel = '今天的';
      lexRender('今天的', 2);
      document.dispatchEvent(new Event('selectionchange'));
      combo.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowLeft', bubbles: true, cancelable: true }));

      const lexBar = controller.getReselectBar();
      if (!lexBar.isVisible()) {
        fireKey(combo, ' ', { altKey: true, code: 'Space' });
      }
      expect(lexBar.isVisible()).toBe(true);
      expect(pickCharCandidate(combo, lexBar, 'en', (t) => t === 'de')).toBe(true);
      await flushLexMicrotasks();
      expect(lexBar.isVisible()).toBe(false);
      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '今天de', caretOffset: 2 });

      // Re-open on 今天|de with Shift -> directly selects #2 ("的"), caret stays at 2
      fireKey(combo, 'Shift');
      expect(lexBar.isVisible()).toBe(true);
      await flushLexMicrotasks();
      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '今天的', caretOffset: 2 });

      // Preview back to centerIndex, then press Escape IMMEDIATELY before flushing microtasks
      const ctrlAny = controller as unknown as {
        previewSession: { centerIndex: number };
        applyPreviewOption: (s: unknown, idx: number) => void;
      };
      ctrlAny.applyPreviewOption(ctrlAny.previewSession, ctrlAny.previewSession.centerIndex);
      fireKey(combo, 'Escape');
      await flushLexMicrotasks();

      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '今天de', caretOffset: 2 });
      expect(lexBar.isVisible()).toBe(false);
    } finally {
      combo.removeEventListener('beforeinput', onLexBeforeInput);
      combo.remove();
    }
  });

  it('Feature 1: Layer 1 smart fullwidth/halfwidth punctuation, dynamic glued reversal, Mode P ReselectBar, and zero dotted underline on punct', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    const origCSS = (globalThis as unknown as { CSS?: unknown }).CSS;
    const origHighlight = (globalThis as unknown as { Highlight?: unknown }).Highlight;
    const mockHighlights = new Map<string, unknown>();
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    (globalThis as unknown as { CSS: unknown }).CSS = { highlights: mockHighlights };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    const typeReal = (str: string) => {
      for (const ch of str) {
        const ev = fireKey(area, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
        if (!ev.defaultPrevented && ch.length === 1) {
          const s = area.selectionStart ?? area.value.length;
          const e = area.selectionEnd ?? s;
          area.value = area.value.slice(0, s) + ch + area.value.slice(e);
          area.setSelectionRange(s + 1, s + 1);
        }
      }
    };
    const resetArea = () => {
      area.value = '';
      area.setSelectionRange(0, 0);
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    };

    try {
      // 1. Sentence-final English acronyms, units, & nouns inside Chinese prose -> fullwidth '。'
      resetArea();
      typeReal('biruwfyixx jev.');
      expect(area.value).toBe('比如问一下 jev。');

      resetArea();
      typeReal('uidaigle UI.');
      expect(area.value).toBe('是达成了 UI。');

      resetArea();
      typeReal('yjiijldcle 25ms.');
      expect(area.value).toBe('延迟降到了 25ms。');

      resetArea();
      typeReal('buhv OOM.');
      expect(area.value).toBe('不会 OOM。');

      resetArea();
      typeReal('bhwokjxx cl.');
      expect(area.value).toBe('帮我看下 cl。');

      // Double quotes remain ASCII half-width by default
      resetArea();
      typeReal('tauo "ok" ba.');
      expect(area.value).toBe('他说 "ok" 把。');

      // 2. Dotted underlines must NEVER render on uncertain punctuation segments
      expect(mockHighlights.has('voidinput-uncertain')).toBe(false);

      // 3. Embedded English clauses & sentence terminators
      resetArea();
      typeReal('wozdkjuu.This is a test.');
      expect(area.value).toBe('我在看书。This is a test.');

      resetArea();
      typeReal('tauo let me think about it.');
      expect(area.value).toBe('他说 let me think about it.');

      // 4. Parentheses, angle brackets, colons, versions, IPs
      resetArea();
      typeReal('ys(OpenJev)');
      expect(area.value).toBe('用（OpenJev）');

      resetArea();
      typeReal('ys (OpenJev)');
      expect(area.value).toBe('用 (OpenJev)');

      resetArea();
      typeReal('kj<hslzmg>');
      expect(area.value).toBe('看《红楼梦》');

      resetArea();
      typeReal('v0.3.9 he 127.0.0.1:8765');
      expect(area.value).toBe('v0.3.9 和 127.0.0.1:8765');

      // 5. Dynamic glued reversal across adjacent clauses:
      // 5a: File extension '.ts.' -> inner '.' flips '。 -> .', final '.' after known ext -> '。'
      resetArea();
      typeReal('jmia decoder.ts.');
      expect(area.value).toBe('检查 decoder.ts。');

      // 5b: '.tsui' auto-restores '.' -> '。' once C2 breaks out to Chinese ('同时')
      resetArea();
      typeReal('jmia decoder.tsui');
      expect(area.value).toBe('检查 decoder。同时');

      // 5c: Lowercase member 'foo.bar()' & ALL-CAPS 'React.FC' vs TitleCase 'jev.Python'
      resetArea();
      typeReal('ys foo.bar() gf React.FC');
      expect(area.value).toBe('用 foo.bar() 跟 React.FC');

      resetArea();
      typeReal('wfyixx jev.Python');
      expect(area.value).toBe('问一下 jev。Python');

      // 5d: 'std::vector', 'custom://foo', 'localhost:8765', vs 'uull:10'
      resetArea();
      typeReal('ys std::vector gf custom://foo');
      expect(area.value).toBe('用 std::vector 跟 custom://foo');

      resetArea();
      typeReal('uull:10');
      expect(area.value).toBe('数量：10');

      // 6. Mode P ReselectBar on tracked & pasted punctuation, while '我|。' still targets '我'
      resetArea();
      typeReal('wo.');
      expect(area.value).toBe('我。');
      area.setSelectionRange(1, 1); // 我|。
      fireKey(area, ' ', { altKey: true, code: 'Space' });
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(controller.getReselectBar().getState().raw).toBe('wo');
      fireKey(area, 'Escape');

      area.setSelectionRange(2, 2); // 我。| -> Shift flips 1-tap to '.'
      fireKey(area, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(area.value).toBe('我.');
      fireKey(area, 'Escape');
      expect(area.value).toBe('我。');
      // Confirm flip via 2nd Shift tap
      fireKey(area, 'Shift');
      expect(area.value).toBe('我.');
      fireKey(area, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(false);
      expect(area.value).toBe('我.');

      // Pasted punctuation fallback via synthesizeClauseFromDom
      area.value = '你好，';
      area.setSelectionRange(3, 3);
      fireKey(area, 'Shift');
      expect(area.value).toBe('你好,');
      fireKey(area, 'Shift');
      expect(area.value).toBe('你好,');
    } finally {
      (globalThis as unknown as { CSS?: unknown }).CSS = origCSS;
      (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
    }
  });

  it('Feature 2 & 3: Shift auto-selects 2nd candidate without blocking mouse/Esc, and dotted-underline opens ONLY on mouse click (never arrow navigation)', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. Shift tap auto-selects 2nd Chinese candidate, 2nd Shift confirms, Esc cancels
    typeString(area, 'zo');
    expect(area.value).toBe('作');
    fireKey(area, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);
    const secondZh = area.value;
    expect(secondZh).not.toBe('作');
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe(secondZh);
    fireKey(area, 'Escape');
    expect(area.value).toBe('作');
    expect(bar.isVisible()).toBe(false);

    fireKey(area, 'Shift');
    expect(area.value).toBe(secondZh);
    fireKey(area, 'Shift'); // confirms!
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(secondZh);

    // 2. Keyboard caret navigation across dotted-underline words MUST NOT auto-open ReselectBar
    area.value = '';
    area.setSelectionRange(0, 0);
    fireKey(area, 'Enter');
    typeString(area, 'womf');
    fireKey(area, ' ');
    typeString(area, 'name');
    expect(area.value).toBe('我们 name');

    for (const navKey of ['ArrowLeft', 'ArrowRight', 'Home', 'End'] as const) {
      const targetOff = navKey === 'Home' ? 3 : 4;
      area.dispatchEvent(new KeyboardEvent('keydown', { key: navKey, bubbles: true, cancelable: true }));
      area.setSelectionRange(targetOff, targetOff);
      document.dispatchEvent(new Event('selectionchange'));
      area.dispatchEvent(new KeyboardEvent('keyup', { key: navKey, bubbles: true, cancelable: true }));
      expect(bar.isVisible()).toBe(false);
    }

    // 3. Mouse drag (non-collapsed selection) does NOT auto-open ReselectBar
    area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
    area.setSelectionRange(3, 5);
    document.dispatchEvent(new Event('selectionchange'));
    area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
    area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
    expect(bar.isVisible()).toBe(false);

    // 4. Collapsed mouse click on dotted-underline word opens ReselectBar and auto-selects 2nd candidate (Esc restores)
    area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
    area.setSelectionRange(4, 4);
    document.dispatchEvent(new Event('selectionchange'));
    area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
    area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
    expect(bar.isVisible()).toBe(true);
    expect(area.value).toBe('我们 那么');
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('那么');
    fireKey(area, 'Escape');
    expect(area.value).toBe('我们 name');
  });

  it('v0.3.9 Finding 1: keeps Chinese prose punctuation after comparison `<` and inside CJK `"` / `(`, while preserving pure-ASCII containers', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    const typeReal = (str: string) => {
      for (const ch of str) {
        const ev = fireKey(area, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
        if (!ev.defaultPrevented && ch.length === 1) {
          const s = area.selectionStart ?? area.value.length;
          const e = area.selectionEnd ?? s;
          area.value = area.value.slice(0, s) + ch + area.value.slice(e);
          area.setSelectionRange(s + 1, s + 1);
        }
      }
    };
    const resetArea = () => {
      area.value = '';
      area.setSelectionRange(0, 0);
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    };

    // 当 x < 10 时，我们输出错误。
    resetArea();
    typeReal('dh x < 10 ui');
    fireKey(area, 'Shift'); // select 2nd candidate 时
    fireKey(area, 'Shift'); // confirm 时
    typeReal(',womfuuiucowu.');
    expect(area.value).toBe('当 x < 10 时，我们输出错误。');

    // 他说 "你好，世界。"
    resetArea();
    typeReal('tauo "nihc,uijp."');
    expect(area.value).toBe('他说 "你好，世界。"');

    // 用 (中文，测试)
    resetArea();
    typeReal('ys (vswf,ceui)');
    expect(area.value).toBe('用 (中文，测试)');

    // Pure-ASCII containers remain hard ASCII
    resetArea();
    typeReal('foo(a, b)');
    expect(area.value).toBe('foo(a, b)');

    resetArea();
    typeReal('Array<string, number>');
    expect(area.value).toBe('Array<string, number>');

    resetArea();
    typeReal('const s = "a, b."');
    expect(area.value).toBe('const s = "a, b."');

    resetArea();
    typeReal('arr[0, 1]');
    expect(area.value).toBe('arr[0, 1]');
  });

  it('v0.3.9 Finding 2: Rule 3(b) records autoFlippedDotClauses so 4th-key Chinese breakouts restore `。` without breaking foo.bar()', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    const typeReal = (str: string) => {
      for (const ch of str) {
        const ev = fireKey(area, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
        if (!ev.defaultPrevented && ch.length === 1) {
          const s = area.selectionStart ?? area.value.length;
          const e = area.selectionEnd ?? s;
          area.value = area.value.slice(0, s) + ch + area.value.slice(e);
          area.setSelectionRange(s + 1, s + 1);
        }
      }
    };
    const resetArea = () => {
      area.value = '';
      area.setSelectionRange(0, 0);
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    };

    // 3rd key 'rug' (EN) flips 。-> . ; 4th key 'rugo' (如果, zh) auto-restores . -> 。
    resetArea();
    typeReal('jmia decoder.rug');
    expect(area.value).toBe('检查 decoder.rug');
    typeReal('o');
    expect(area.value).toBe('检查 decoder。如果');

    // 3rd key 'tam' (EN) flips 。-> . ; 4th key 'tamf' (他们, zh) auto-restores . -> 。
    resetArea();
    typeReal('jmia decoder.tam');
    expect(area.value).toBe('检查 decoder.tam');
    typeReal('f');
    expect(area.value).toBe('检查 decoder。他们');

    // 3rd key 'may' (EN) flips 。-> . ; 4th key 'mayi' (蚂蚁, zh) auto-restores . -> 。
    resetArea();
    typeReal('jmia decoder.may');
    expect(area.value).toBe('检查 decoder.may');
    typeReal('i');
    expect(area.value).toBe('检查 decoder。蚂蚁');

    // foo.bar() still stays ASCII '.'
    resetArea();
    typeReal('ys foo.bar()');
    expect(area.value).toBe('用 foo.bar()');
  });

  it('v0.3.9 Finding 3: retries cross-clause uncertain punct in BOTH Heuristic & mocked OpenJev and strips space before CJK without burning on single letter', async () => {
    const typeReal = (target: HTMLTextAreaElement, str: string) => {
      for (const ch of str) {
        const ev = fireKey(target, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
        if (!ev.defaultPrevented && ch.length === 1) {
          const s = target.selectionStart ?? target.value.length;
          const e = target.selectionEnd ?? s;
          target.value = target.value.slice(0, s) + ch + target.value.slice(e);
          target.setSelectionRange(s + 1, s + 1);
        }
      }
    };

    // === Part 1: Heuristic backend ===
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'heuristic',
        autoPunctuation: true,
        autoSpaceCjkLatin: true,
        rescoreDelayMs: 10,
      },
    });
    await controller.init();

    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.value = '';
    area.setSelectionRange(0, 0);
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeReal(area, 'biruwfyixx my_var. xl');
    fireKey(area, 'Shift');
    expect(
      pickCharCandidate(area, controller.getReselectBar(), 'zh', (t) => t === '像')
    ).toBe(true);
    typeReal(area, 'xmzd');
    await new Promise((r) => setTimeout(r, 80));
    expect(area.value).toBe('比如问一下 my_var。像现在');

    // === Part 2: Mocked OpenJev backend ===
    const openJevCalls: Array<{ questions: Record<string, { prefix?: string; suffix?: string }>; trailingContext?: string }> = [];
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        autoPunctuation: true,
        autoSpaceCjkLatin: true,
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        const oj = buildOpenJevRequest(req, 'openjev-local', true);
        if (oj) {
          openJevCalls.push({
            questions: Object.fromEntries(
              Object.entries(oj.questions).map(([k, q]) => [k, { prefix: q.prefix, suffix: q.suffix }])
            ),
            trailingContext: req.trailingContext,
          });
        }
        const punctSeg = req.segments.find((s) => s.lang === 'punct' && s.raw === '.');
        if (punctSeg && !req.trailingContext) {
          // Initial no-right-context evaluation returns confirmation at conf=0.85
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: [{ segmentId: punctSeg.id, text: '.', confidence: 0.85 }],
          };
        }
        if (punctSeg && req.trailingContext && /[\u4e00-\u9fff]/.test(req.trailingContext)) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: punctSeg.id, newText: '。', confidence: 0.94 }],
          };
        }
        const xlSeg = req.segments.find((s) => s.raw === 'xl' && s.alternatives.includes('像'));
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: xlSeg ? [{ segmentId: xlSeg.id, newText: '像', confidence: 0.91 }] : [],
        };
      },
    });
    await controller.init();

    const area2 = document.getElementById('multi-area') as HTMLTextAreaElement;
    area2.value = '';
    area2.setSelectionRange(0, 0);
    area2.focus();
    area2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeReal(area2, 'biruwfyixx my_var.');
    await new Promise((r) => setTimeout(r, 60));
    expect(area2.value).toBe('比如问一下 my_var.');
    const callsBeforeNext = openJevCalls.length;
    const varClause = controller.getTrackedClauses(area2).find((c) => c.renderedText.endsWith('.'));
    expect(varClause?.segments[varClause.segments.length - 1]?.uncertain).toBe(true);
    expect(varClause?.segments[varClause.segments.length - 1]?.aiHadRightContext).toBe(false);

    // Single ASCII letter 'T' MUST NOT burn crossClausePunctRetried; growing to 'Th' triggers retry!
    typeReal(area2, ' T');
    await new Promise((r) => setTimeout(r, 50));
    expect(openJevCalls.length).toBe(callsBeforeNext);

    typeReal(area2, 'his');
    await new Promise((r) => setTimeout(r, 60));
    expect(openJevCalls.length).toBeGreaterThan(callsBeforeNext);
    expect(area2.value).toBe('比如问一下 my_var. This');

    // Fresh sentence: 比如问一下 my_var. 像现在 -> OpenJev upgrades '.' -> '。' and strips redundant space
    area2.value = '';
    area2.setSelectionRange(0, 0);
    area2.focus();
    area2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeReal(area2, 'biruwfyixx my_var.');
    await new Promise((r) => setTimeout(r, 60));
    typeReal(area2, ' xlxmzd');
    await new Promise((r) => setTimeout(r, 100));
    expect(area2.value).toBe('比如问一下 my_var。像现在');
  });

  it('v0.3.9 Finding 4: guards mouse popup strictly to editable event target, requires mousedown intent on click, clears on blur, and supports Shadow DOM', () => {
    const toolbarBtn = document.createElement('button');
    toolbarBtn.textContent = 'Toolbar';
    toolbarBtn.addEventListener('mousedown', (e) => e.preventDefault());
    document.body.appendChild(toolbarBtn);

    let capturedShadow: ShadowRoot | null = null;
    const bar = controller.getReselectBar();
    const origAttach = HTMLElement.prototype.attachShadow;
    HTMLElement.prototype.attachShadow = function (init: ShadowRootInit): ShadowRoot {
      const root = origAttach.call(this, init);
      if ((this as HTMLElement).getAttribute?.('data-voidinput-ui') === 'reselect-bar') {
        capturedShadow = root;
      }
      return root;
    };

    try {
      const area = document.getElementById('multi-area') as HTMLTextAreaElement;
      area.value = '';
      area.setSelectionRange(0, 0);
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(area, 'uide');
      area.setSelectionRange(1, 1); // 是|的 (both adjacent segments are uncertain!)

      // 1. Clicking external toolbar button with mousedown.preventDefault() MUST NOT open ReselectBar
      toolbarBtn.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
      toolbarBtn.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      toolbarBtn.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(bar.isVisible()).toBe(false);

      // 2. Bare synthetic click without mousedown/pointerdown MUST NOT open ReselectBar
      area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(bar.isVisible()).toBe(false);

      // 3. Open ReselectBar via Shift at 是|的 (Look-Right targets '的'), then click a different char candidate
      //    -> confirms cleanly & subsequent mouseup/click on document.body OR underlying textarea does NOT
      //    reopen ReselectBar onto adjacent uncertain '是'!
      fireKey(area, 'Shift');
      expect(bar.isVisible()).toBe(true);
      const clickCand = Array.from(capturedShadow!.querySelectorAll('.vi-cand')).find(
        (el) =>
          el.getAttribute('data-kind') === 'char' &&
          el.getAttribute('data-active') === 'false' &&
          el.getAttribute('data-highlight') !== 'true' &&
          el.querySelector('.vi-text')?.textContent !== '的'
      ) as HTMLElement | undefined;
      expect(clickCand).toBeTruthy();
      const picked = clickCand!.querySelector('.vi-text')?.textContent ?? '';
      clickCand!.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, composed: true, button: 0 }));
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe(`是${picked}`);

      // Simulate browser mouseup/click landing either on document.body or underlying textarea
      document.body.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      document.body.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(bar.isVisible()).toBe(false);
      area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(bar.isVisible()).toBe(false);

      // 4. Blur clears pendingMouseClickPopup so refocus + bare click/mouseup cannot fire stale intent
      area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: document.body }));
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(bar.isVisible()).toBe(false);

      // 5. Shadow DOM editor resolves via composedPath() and opens ReselectBar on mouse click
      const shadowHost = document.createElement('div');
      const shadowRoot = shadowHost.attachShadow({ mode: 'open' });
      const shadowTa = document.createElement('textarea');
      shadowRoot.appendChild(shadowTa);
      document.body.appendChild(shadowHost);

      shadowTa.focus();
      shadowTa.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
      for (const ch of 'name') {
        fireKey(shadowTa, ch, { composed: true });
      }
      expect(shadowTa.value).toBe('那么');
      shadowTa.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, composed: true, button: 0 }));
      shadowTa.setSelectionRange(1, 1);
      document.dispatchEvent(new Event('selectionchange'));
      shadowTa.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, composed: true, button: 0 }));
      shadowTa.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, composed: true, button: 0 }));
      expect(bar.isVisible()).toBe(true);
      fireKey(shadowTa, 'Escape', { composed: true });
      shadowHost.remove();
    } finally {
      HTMLElement.prototype.attachShadow = origAttach;
      toolbarBtn.remove();
    }
  });

  it('v0.3.9 Finding 5: handles async Lexical stale pre-flush DOM on decoder.ts, decoder.tsui, decoder.go, and decoder.rugo', async () => {
    const combo = document.createElement('div');
    combo.setAttribute('contenteditable', 'true');
    combo.setAttribute('role', 'combobox');
    document.body.appendChild(combo);

    let lexModel = '';
    let lexPendingModel: string | null = null;
    let lexPendingCaret = 0;
    let lexScheduled = false;
    const lexSel = window.getSelection()!;

    const lexRender = (text: string, caret: number) => {
      combo.innerHTML = '';
      const p = document.createElement('p');
      if (text) {
        const span = document.createElement('span');
        span.setAttribute('data-lexical-text', 'true');
        const tn = document.createTextNode(text);
        span.appendChild(tn);
        p.appendChild(span);
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caret, tn.data.length)));
        r.collapse(true);
        lexSel.removeAllRanges();
        lexSel.addRange(r);
      } else {
        p.appendChild(document.createElement('br'));
        combo.appendChild(p);
        const r = document.createRange();
        r.setStart(p, 0);
        r.collapse(true);
        lexSel.removeAllRanges();
        lexSel.addRange(r);
      }
    };

    const onLexBeforeInput = (ev: Event) => {
      const ie = ev as InputEvent;
      if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
      ev.preventDefault();
      const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
      const curText = lexPendingModel ?? lexModel;
      const curPos = EditorAdapter.getTextAndCaret(combo);
      const r = lexSel.rangeCount > 0 ? lexSel.getRangeAt(0) : null;
      let start = curPos ? curPos.caretOffset : curText.length;
      let end = start;
      if (r && !r.collapsed && r.startContainer.nodeType === 3 && r.endContainer.nodeType === 3) {
        start = r.startOffset;
        end = r.endOffset;
      }
      start = Math.max(0, Math.min(start, curText.length));
      end = Math.max(start, Math.min(end, curText.length));
      lexPendingModel = curText.slice(0, start) + data + curText.slice(end);
      lexPendingCaret = Math.min(start + data.length, lexPendingModel.length);
      if (!lexScheduled) {
        lexScheduled = true;
        queueMicrotask(() => {
          lexScheduled = false;
          if (lexPendingModel !== null) {
            lexModel = lexPendingModel;
            lexPendingModel = null;
            lexRender(lexModel, lexPendingCaret);
          }
        });
      }
    };

    const flushLex = async () => {
      for (let i = 0; i < 8; i++) {
        await Promise.resolve();
      }
    };

    combo.addEventListener('beforeinput', onLexBeforeInput);
    try {
      const typeLex = async (keys: string) => {
        lexModel = '';
        lexPendingModel = null;
        lexRender('', 0);
        combo.focus();
        combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        for (const ch of keys) {
          fireKey(combo, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
          await flushLex();
        }
      };

      // 1. jmia decoder.ts -> 检查 decoder.ts (NOT 检查 decoder.同!)
      await typeLex('jmia decoder.ts');
      expect(combo.textContent).toBe('检查 decoder.ts');
      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '检查 decoder.ts', caretOffset: 13 });

      // 2. Continue typing 'ui' -> 检查 decoder。同时
      fireKey(combo, 'u');
      await flushLex();
      fireKey(combo, 'i');
      await flushLex();
      expect(combo.textContent).toBe('检查 decoder。同时');
      expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '检查 decoder。同时', caretOffset: 13 });

      // 3. jmia decoder.go -> Rule 3(a) flips 。-> . and afterDotGlue keeps Go -> go cleanly under async flush
      await typeLex('jmia decoder.go');
      expect(combo.textContent).toBe('检查 decoder.go');

      // 4. jmia decoder.rugo -> Rule 3(b) flips 。-> . on 'rug' and auto-restores . -> 。 on 'rugo' ('如果')
      await typeLex('jmia decoder.rug');
      expect(combo.textContent).toBe('检查 decoder.rug');
      fireKey(combo, 'o');
      await flushLex();
      expect(combo.textContent).toBe('检查 decoder。如果');

      // 5. R2 Fix 2: fast same-tick async Lexical typing of '.ts' WITHOUT flushing between '.', 't', and 's'
      await typeLex('jmia decoder');
      expect(combo.textContent).toBe('检查 decoder');
      fireKey(combo, '.');
      fireKey(combo, 't');
      fireKey(combo, 's');
      await flushLex();
      expect(combo.textContent).toBe('检查 decoder.ts');
    } finally {
      combo.removeEventListener('beforeinput', onLexBeforeInput);
      combo.remove();
    }
  });

  it('v0.3.9 R2 Fix 1: Rule 3(a) flipped decoder.ts does not trigger cross-clause Layer 2 retry on dot when typing next Chinese clause', async () => {
    vi.useFakeTimers();
    const editor = document.createElement('textarea');
    document.body.appendChild(editor);
    editor.value = '';
    editor.setSelectionRange(0, 0);
    editor.focus();
    editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    for (const ch of 'jmia decoder.ts') {
      fireKey(editor, ch);
    }
    expect(editor.value).toBe('检查 decoder.ts');

    // Type space + 'de' (new clause with Chinese content after 'decoder.ts ')
    fireKey(editor, ' ');
    fireKey(editor, 'd');
    fireKey(editor, 'e');
    fireKey(editor, ' ');
    await vi.advanceTimersByTimeAsync(150);

    // '.' in 'decoder.ts' must remain '.' and NOT be retried/flipped back to '。'
    expect(editor.value).toBe('检查 decoder.ts 的 ');
    vi.useRealTimers();
    editor.remove();
  });

  it('v0.3.9 R2 Fix 4: resolveEditableTargetFromEvent stops at non-text input inside contenteditable="true"', () => {
    const host = document.createElement('div');
    host.setAttribute('contenteditable', 'true');
    const textSpan = document.createElement('span');
    textSpan.textContent = '待办事项';
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    host.appendChild(textSpan);
    host.appendChild(checkbox);
    document.body.appendChild(host);

    const resolveFn = (controller as unknown as { resolveEditableTargetFromEvent: (e: Event) => HTMLElement | null }).resolveEditableTargetFromEvent.bind(controller);
    const clickEvent = new MouseEvent('mousedown', { bubbles: true });
    Object.defineProperty(clickEvent, 'composedPath', {
      value: () => [checkbox, host, document.body, document, window],
    });
    expect(resolveFn(clickEvent)).toBeNull();

    // Clicking the textSpan inside the same contenteditable host still resolves to host
    const textClickEvent = new MouseEvent('mousedown', { bubbles: true });
    Object.defineProperty(textClickEvent, 'composedPath', {
      value: () => [textSpan, host, document.body, document, window],
    });
    expect(resolveFn(textClickEvent)).toBe(host);

    host.remove();
  });

  describe('Selected-text replacement regression suite (v0.5.1)', () => {
    it('replaces selected substring (forward, backward, and Cmd+A) in <textarea> and <input>', () => {
      const area = document.getElementById('multi-area') as HTMLTextAreaElement;
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // 1. Middle selection in <textarea>: "你好世界再见" selecting "世界" -> type "womf" -> "你好我们再见"
      area.value = '你好世界再见';
      area.setSelectionRange(2, 4);
      typeString(area, 'womf');
      expect(area.value).toBe('你好我们再见');
      expect(area.selectionStart).toBe(4);
      expect(area.selectionEnd).toBe(4);

      // 2. Backward selection in <textarea>: select "我们" backward -> type "nihc" -> "你好你好再见"
      area.setSelectionRange(2, 4, 'backward');
      typeString(area, 'nihc');
      expect(area.value).toBe('你好你好再见');
      expect(area.selectionStart).toBe(4);
      expect(area.selectionEnd).toBe(4);

      // 3. Cmd+A (select all) on <textarea> -> type "womf" -> "我们"
      area.setSelectionRange(0, area.value.length);
      typeString(area, 'womf');
      expect(area.value).toBe('我们');
      expect(area.selectionStart).toBe(2);

      // 4. <input type="text"> select all -> type uppercase "Hello" -> "Hello"
      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      input.value = '你好世界';
      input.setSelectionRange(0, input.value.length);
      typeString(input, 'Hello');
      expect(input.value).toBe('Hello');
      expect(input.selectionStart).toBe(5);
    });

    it('deletes selection immediately on 1st ghostKey and leaves it deleted on Backspace or Escape', () => {
      const area = document.getElementById('multi-area') as HTMLTextAreaElement;
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Case A: select middle text, type 'n' (ghostKey) -> deletes selection, Backspace clears ghostKey
      area.value = '你好世界再见';
      area.setSelectionRange(2, 4);
      fireKey(area, 'n');
      expect(area.value).toBe('你好再见');
      expect(area.selectionStart).toBe(2);
      expect(controller.getCaretIndicator().getState().ghostText).toBe('n');

      const bsEv = fireKey(area, 'Backspace');
      expect(bsEv.defaultPrevented).toBe(true);
      expect(area.value).toBe('你好再见');
      expect(area.selectionStart).toBe(2);
      expect(controller.getCaretIndicator().getState().ghostText).toBe('');
      expect(controller.getActiveClause()).toBeNull();

      // Case B: select range, type 'n' -> Escape cancels ghostKey cleanly without writing 'n'
      area.value = '你好世界再见';
      area.setSelectionRange(2, 4);
      fireKey(area, 'n');
      expect(area.value).toBe('你好再见');
      expect(controller.getCaretIndicator().getState().ghostText).toBe('n');

      const escEv = fireKey(area, 'Escape');
      expect(escEv.defaultPrevented).toBe(true);
      expect(area.value).toBe('你好再见');
      expect(area.selectionStart).toBe(2);
      expect(controller.getCaretIndicator().getState().ghostText).toBe('');
      expect(controller.getActiveClause()).toBeNull();

      // Case C: select range, type 'n', then 'i', 'h', 'c' -> replaces with '你好' at selStart
      area.value = '今天世界再见';
      area.setSelectionRange(2, 4);
      fireKey(area, 'n');
      expect(area.value).toBe('今天再见');
      fireKey(area, 'i');
      expect(area.value).toBe('今天你再见');
      expect(area.selectionStart).toBe(3);
      fireKey(area, 'h');
      fireKey(area, 'c');
      expect(area.value).toBe('今天你好再见');
      expect(area.selectionStart).toBe(4);
    });

    it('replaces cross-node and multi-line selections cleanly in contentEditable', () => {
      const rich = document.getElementById('rich-ed') as HTMLDivElement;
      const sel = window.getSelection()!;
      rich.focus();
      rich.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Cross-node inline selection: <div>hello <b>world</b>!</div> selecting "world!" -> "nihc"
      rich.innerHTML = 'hello <b>world</b>!';
      const bText = rich.querySelector('b')!.firstChild as Text;
      const bangText = rich.lastChild as Text;
      const r1 = document.createRange();
      r1.setStart(bText, 0);
      r1.setEnd(bangText, 1);
      sel.removeAllRanges();
      sel.addRange(r1);
      document.dispatchEvent(new Event('selectionchange'));

      typeString(rich, 'nihc');
      expect(EditorAdapter.getTextAndCaret(rich)).toEqual({
        text: 'hello 你好',
        caretOffset: 8,
      });

      // Multi-block selection across <p>第一行</p><p>第二行</p>
      fireKey(rich, 'Enter');
      rich.innerHTML = '<p>第一行</p><p>第二行</p>';
      const [p1, p2] = Array.from(rich.querySelectorAll('p'));
      const r2 = document.createRange();
      r2.setStart(p1.firstChild as Text, 1);
      r2.setEnd(p2.firstChild as Text, 2);
      sel.removeAllRanges();
      sel.addRange(r2);
      document.dispatchEvent(new Event('selectionchange'));

      typeString(rich, 'nihc');
      expect(rich.textContent).toBe('第你好行');
      expect(EditorAdapter.getTextAndCaret(rich)).toEqual({
        text: '第你好行',
        caretOffset: 3,
      });

      // Cmd+A select all across multiple <p> blocks -> replace with "womf" -> "我们"
      fireKey(rich, 'Enter');
      rich.innerHTML = '<p>第一段</p><p>第二段</p>';
      const [b1, b2] = Array.from(rich.querySelectorAll('p'));
      const rAll = document.createRange();
      rAll.setStart(b1.firstChild as Text, 0);
      rAll.setEnd(b2.firstChild as Text, 3);
      sel.removeAllRanges();
      sel.addRange(rAll);
      document.dispatchEvent(new Event('selectionchange'));

      typeString(rich, 'womf');
      expect(rich.textContent).toBe('我们');
      expect(EditorAdapter.getTextAndCaret(rich)).toEqual({
        text: '我们',
        caretOffset: 2,
      });
    });

    it('replaces selected text cleanly during rapid typing in async Lexical-style contentEditable', async () => {
      const combo = document.createElement('div');
      combo.setAttribute('contenteditable', 'true');
      combo.setAttribute('role', 'combobox');
      document.body.appendChild(combo);

      const sel = window.getSelection()!;
      const flushMicrotasks = async () => {
        for (let i = 0; i < 8; i++) await Promise.resolve();
      };

      let blocks = ['你好世界再见'];
      let pendingBlocks: string[] | null = null;
      let pendingCarets: { blockIdx: number; offset: number } | null = null;
      let scheduled = false;

      const renderLexDom = (lines: string[], caretBlock: number, caretOff: number) => {
        combo.innerHTML = '';
        if (lines.length === 1 && lines[0] === '') {
          const ph = document.createElement('span');
          ph.setAttribute('aria-hidden', 'true');
          combo.appendChild(ph);
          const r = document.createRange();
          r.setStart(combo, 0);
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
          return;
        }
        const pEls: HTMLElement[] = [];
        for (const line of lines) {
          const p = document.createElement('p');
          const span = document.createElement('span');
          span.setAttribute('data-lexical-text', 'true');
          span.appendChild(document.createTextNode(line));
          p.appendChild(span);
          combo.appendChild(p);
          pEls.push(p);
        }
        const targetP = pEls[Math.max(0, Math.min(caretBlock, pEls.length - 1))];
        const tn = targetP.querySelector('span')!.firstChild as Text;
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caretOff, tn.length)));
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const scheduleFlush = () => {
        if (scheduled) return;
        scheduled = true;
        queueMicrotask(() => {
          scheduled = false;
          if (pendingBlocks !== null && pendingCarets !== null) {
            blocks = pendingBlocks;
            pendingBlocks = null;
            const c = pendingCarets;
            pendingCarets = null;
            renderLexDom(blocks, c.blockIdx, c.offset);
          }
        });
      };

      const getLexBlockAndOff = (node: Node, off: number): { bIdx: number; textOff: number } => {
        const ps = Array.from(combo.querySelectorAll('p'));
        for (let i = 0; i < ps.length; i++) {
          if (ps[i] === node || ps[i].contains(node)) {
            const tn = ps[i].querySelector('span')?.firstChild as Text | undefined;
            const clamped = tn && node === tn ? off : off === 0 ? 0 : tn?.length ?? 0;
            return { bIdx: i, textOff: clamped };
          }
        }
        return { bIdx: 0, textOff: 0 };
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        ev.preventDefault();
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const cur = [...(pendingBlocks ?? blocks)];
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        if (r && !r.collapsed) {
          const sLoc = getLexBlockAndOff(r.startContainer, r.startOffset);
          const eLoc = getLexBlockAndOff(r.endContainer, r.endOffset);
          const prefix = (cur[sLoc.bIdx] ?? '').slice(0, sLoc.textOff);
          const suffix = (cur[eLoc.bIdx] ?? '').slice(eLoc.textOff);
          cur.splice(sLoc.bIdx, eLoc.bIdx - sLoc.bIdx + 1, prefix + data + suffix);
          pendingBlocks = cur;
          pendingCarets = { blockIdx: sLoc.bIdx, offset: prefix.length + data.length };
        } else {
          const domPos =
            r && r.collapsed
              ? getLexBlockAndOff(r.startContainer, r.startOffset)
              : null;
          const caret = pendingCarets ?? {
            blockIdx: domPos ? domPos.bIdx : 0,
            offset: domPos ? domPos.textOff : (cur[0] ?? '').length,
          };
          const bIdx = caret.blockIdx;
          const off = caret.offset;
          const line = cur[bIdx] ?? '';
          cur[bIdx] = line.slice(0, off) + data + line.slice(off);
          pendingBlocks = cur;
          pendingCarets = { blockIdx: bIdx, offset: off + data.length };
        }
        scheduleFlush();
      };

      combo.addEventListener('beforeinput', onBeforeInput);
      try {
        combo.focus();
        combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

        // Scenario A: Select all ("你好世界再见") -> rapidly type n, i, h, c in same tick BEFORE flush
        renderLexDom(['你好世界再见'], 0, 6);
        const tnA = combo.querySelector('p span')!.firstChild as Text;
        const rA = document.createRange();
        rA.setStart(tnA, 0);
        rA.setEnd(tnA, 6);
        sel.removeAllRanges();
        sel.addRange(rA);
        document.dispatchEvent(new Event('selectionchange'));

        fireKey(combo, 'n');
        fireKey(combo, 'i');
        fireKey(combo, 'h');
        fireKey(combo, 'c');
        await flushMicrotasks();
        expect(combo.textContent).toBe('你好');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '你好', caretOffset: 2 });

        // Scenario B: Select middle "世界" in "今天世界再见" -> type w, o, m, f rapidly before flush
        fireKey(combo, 'Enter');
        blocks = ['今天世界再见'];
        pendingBlocks = null;
        pendingCarets = null;
        renderLexDom(['今天世界再见'], 0, 6);
        const tnB = combo.querySelector('p span')!.firstChild as Text;
        const rB = document.createRange();
        rB.setStart(tnB, 2);
        rB.setEnd(tnB, 4);
        sel.removeAllRanges();
        sel.addRange(rB);
        document.dispatchEvent(new Event('selectionchange'));

        fireKey(combo, 'w');
        fireKey(combo, 'o');
        fireKey(combo, 'm');
        fireKey(combo, 'f');
        await flushMicrotasks();
        expect(combo.textContent).toBe('今天我们再见');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '今天我们再见', caretOffset: 4 });

        // Scenario C: Multi-block Cmd+A across two <p> nodes -> rapidly type n, i, h, c before flush
        fireKey(combo, 'Enter');
        blocks = ['第一段', '第二段'];
        pendingBlocks = null;
        pendingCarets = null;
        renderLexDom(['第一段', '第二段'], 0, 3);
        const [p1, p2] = Array.from(combo.querySelectorAll('p'));
        const rMulti = document.createRange();
        rMulti.setStart(p1.querySelector('span')!.firstChild as Text, 0);
        rMulti.setEnd(p2.querySelector('span')!.firstChild as Text, 3);
        sel.removeAllRanges();
        sel.addRange(rMulti);
        document.dispatchEvent(new Event('selectionchange'));

        fireKey(combo, 'n');
        fireKey(combo, 'i');
        fireKey(combo, 'h');
        fireKey(combo, 'c');
        await flushMicrotasks();
        expect(combo.textContent).toBe('你好');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '你好', caretOffset: 2 });
      } finally {
        combo.removeEventListener('beforeinput', onBeforeInput);
        combo.remove();
      }
    });

    it('prevents activeClause corruption when selecting part or all of activeClause before typing', () => {
      const rich = document.getElementById('rich-ed') as HTMLDivElement;
      const sel = window.getSelection()!;
      rich.focus();
      rich.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // 1. Type "nihc" -> "你好" (activeClause = [0, 2)), forward-select "好" [1, 2) -> type "womf" -> "你我们"
      typeString(rich, 'nihc');
      expect(rich.textContent).toBe('你好');
      expect(controller.getActiveClause()?.renderedText).toBe('你好');

      const tn1 = rich.firstChild as Text;
      const rTail = document.createRange();
      rTail.setStart(tn1, 1);
      rTail.setEnd(tn1, 2);
      sel.removeAllRanges();
      sel.addRange(rTail);
      document.dispatchEvent(new Event('selectionchange'));

      typeString(rich, 'womf');
      expect(rich.textContent).toBe('你我们');
      expect(controller.getActiveClause()?.renderedText).toBe('我们');

      // ReselectBar works cleanly on newly typed "我们"
      fireKey(rich, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(controller.getReselectBar().getState().candidates).toContain('们');
      fireKey(rich, 'Escape');

      // 2. Active clause "我们", forward-select all [1, 3) -> type uppercase "Hello" in one atomic replacement -> "你Hello"
      const rWord = document.createRange();
      const unitsNode = rich.firstChild as Text;
      rWord.setStart(unitsNode, 1);
      rWord.setEnd(unitsNode, 3);
      sel.removeAllRanges();
      sel.addRange(rWord);
      document.dispatchEvent(new Event('selectionchange'));

      typeString(rich, 'Hello');
      expect(rich.textContent).toBe('你Hello');
      expect(controller.getActiveClause()?.renderedText).toBe('Hello');

      // 3. Active clause holds pending ghostKey 'n', user selects "Hello" -> types 'A' -> ghostKey 'n' must NOT leak into DOM
      fireKey(rich, 'Enter');
      fireKey(rich, 'n');
      expect(controller.getCaretIndicator().getState().ghostText).toBe('n');
      const rEn = document.createRange();
      const tnEn = rich.firstChild as Text;
      rEn.setStart(tnEn, 1);
      rEn.setEnd(tnEn, 6);
      sel.removeAllRanges();
      sel.addRange(rEn);
      document.dispatchEvent(new Event('selectionchange'));

      fireKey(rich, 'A');
      expect(rich.textContent).toBe('你A');
      expect(controller.getCaretIndicator().getState().ghostText).toBe('');
    });

    it('replaces selection cleanly on Space, punctuation (., , and ; in microsoft scheme), uppercase A, digit, and markdown code', () => {
      const area = document.getElementById('multi-area') as HTMLTextAreaElement;
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // 1. Chinese sentence + '.' replaces selected substring with '。'
      area.value = '今天你好再见';
      area.setSelectionRange(2, 4);
      fireKey(area, '.');
      expect(area.value).toBe('今天。再见');
      expect(area.selectionStart).toBe(3);

      // 2. Leading range + ',' -> replaces cleanly with ASCII ','
      area.value = '今天你好再见';
      area.setSelectionRange(0, 4);
      fireKey(area, ',');
      expect(area.value).toBe(',再见');
      expect(area.selectionStart).toBe(1);

      // 3. Space replaces selected text (both when no activeClause and when forward-selecting inside activeClause)
      area.value = '你好世界再见';
      area.setSelectionRange(2, 4);
      fireKey(area, ' ', { code: 'Space' });
      expect(area.value).toBe('你好 再见');
      expect(area.selectionStart).toBe(3);

      area.value = '';
      area.setSelectionRange(0, 0);
      typeString(area, 'nihc');
      expect(area.value).toBe('你好');
      area.setSelectionRange(1, 2);
      fireKey(area, ' ', { code: 'Space' });
      expect(area.value).toBe('你 ');
      expect(area.selectionStart).toBe(2);

      // 4. Uppercase 'A' and digit '5' replace selection cleanly
      area.value = '你好世界再见';
      area.setSelectionRange(2, 4);
      fireKey(area, 'A');
      expect(area.value).toBe('你好A再见');
      expect(area.selectionStart).toBe(3);

      area.value = '你好世界再见';
      area.setSelectionRange(2, 4);
      fireKey(area, '5');
      expect(area.value).toBe('你好5再见');
      expect(area.selectionStart).toBe(3);

      // 5. Inline Markdown code selection replaces selected text cleanly
      area.value = '`foo bar`';
      area.setSelectionRange(5, 8);
      fireKey(area, 'b');
      expect(area.value).toBe('`foo b`');
      expect(area.selectionStart).toBe(6);

      // 6. Microsoft scheme: selecting text while activeClause exists + pressing ';' must NOT route ';' as `ing`, must replace selection with punctuation!
      controller.applySettings({
        ...DEFAULT_SETTINGS,
        defaultActive: true,
        pinyinScheme: 'microsoft',
      });
      area.value = '';
      area.setSelectionRange(0, 0);
      typeString(area, 'nihk');
      expect(area.value).toBe('你好');
      area.setSelectionRange(1, 2);
      fireKey(area, ';');
      expect(area.value).toBe('你；');
      expect(area.selectionStart).toBe(2);
    });

    it('invalidates overwritten clauseHistory entries and shifts subsequent clauses so ReselectBar never uses stale offsets', () => {
      const area = document.getElementById('multi-area') as HTMLTextAreaElement;
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Create 3 committed clauses: [0,2)="你好", [2,4)="我们", [4,6)="你好"
      typeString(area, 'nihc');
      fireKey(area, 'Enter');
      typeString(area, 'womf');
      fireKey(area, 'Enter');
      typeString(area, 'nihc');
      fireKey(area, 'Enter');
      expect(area.value).toBe('你好我们你好');

      // Replace middle clause "我们" [2, 4) with 'A' (length 1, delta = -1 -> trailing "你好" shifts from [4,6) to [3,5)!)
      area.setSelectionRange(2, 4);
      fireKey(area, 'A');
      fireKey(area, 'Enter');
      expect(area.value).toBe('你好A你好');

      // Moving caret into trailing "你好" (offset 4 -> right after "你", before "好") and pressing Shift targets "好" at shifted offset [3,5)!
      area.setSelectionRange(4, 4);
      fireKey(area, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      expect(controller.getReselectBar().getState().candidates).toContain('好');
      fireKey(area, 'Escape');

      // Partially overwrite first clause [1, 3) ("好A") with "womf" ("我们", delta = 0)
      area.setSelectionRange(1, 3);
      typeString(area, 'womf');
      expect(area.value).toBe('你我们你好');

      // Old overwritten clause "你好" at [0, 2) must be pruned, so tapping Shift on '你' at offset 1 must NOT open stale "你好" candidates!
      area.setSelectionRange(1, 1);
      fireKey(area, 'Shift');
      expect(controller.getReselectBar().isVisible()).toBe(true);
      // Look-Right-First targets "我" of the valid new clause "我们" [1, 3), NEVER stale "好" from pruned [0, 2)!
      const postOverwriteState = controller.getReselectBar().getState();
      expect(postOverwriteState.candidates).toContain('我');
      expect(postOverwriteState.candidates).not.toContain('好');
      fireKey(area, 'Escape');
    });

    it('handles rapid async Lexical Cmd+A follow-ups before DOM flush (; in Microsoft, Space, Backspace, Enter, unclosed backtick, and bare Shift)', async () => {
      const combo = document.createElement('div');
      combo.setAttribute('contenteditable', 'true');
      combo.setAttribute('role', 'combobox');
      document.body.appendChild(combo);

      const sel = window.getSelection()!;
      const flushMicrotasks = async () => {
        for (let i = 0; i < 10; i++) await Promise.resolve();
      };

      let blocks = ['Hello'];
      let pendingBlocks: string[] | null = null;
      let pendingCarets: { blockIdx: number; offset: number } | null = null;
      let scheduled = false;

      const renderLexDom = (lines: string[], caretBlock: number, caretOff: number) => {
        combo.innerHTML = '';
        if (lines.length === 1 && lines[0] === '') {
          const ph = document.createElement('span');
          ph.setAttribute('aria-hidden', 'true');
          combo.appendChild(ph);
          const r = document.createRange();
          r.setStart(combo, 0);
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
          return;
        }
        const pEls: HTMLElement[] = [];
        for (const line of lines) {
          const p = document.createElement('p');
          const span = document.createElement('span');
          span.setAttribute('data-lexical-text', 'true');
          span.appendChild(document.createTextNode(line));
          p.appendChild(span);
          combo.appendChild(p);
          pEls.push(p);
        }
        const targetP = pEls[Math.max(0, Math.min(caretBlock, pEls.length - 1))];
        const tn = targetP.querySelector('span')!.firstChild as Text;
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caretOff, tn.length)));
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const scheduleFlush = () => {
        if (scheduled) return;
        scheduled = true;
        queueMicrotask(() => {
          scheduled = false;
          if (pendingBlocks !== null && pendingCarets !== null) {
            blocks = pendingBlocks;
            pendingBlocks = null;
            const c = pendingCarets;
            pendingCarets = null;
            renderLexDom(blocks, c.blockIdx, c.offset);
          }
        });
      };

      const getLexBlockAndOff = (node: Node, off: number): { bIdx: number; textOff: number } => {
        const ps = Array.from(combo.querySelectorAll('p'));
        for (let i = 0; i < ps.length; i++) {
          if (ps[i] === node || ps[i].contains(node)) {
            const tn = ps[i].querySelector('span')?.firstChild as Text | undefined;
            const clamped = tn && node === tn ? off : off === 0 ? 0 : tn?.length ?? 0;
            return { bIdx: i, textOff: clamped };
          }
        }
        return { bIdx: 0, textOff: 0 };
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        ev.preventDefault();
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const cur = [...(pendingBlocks ?? blocks)];
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        if (r && !r.collapsed) {
          const sLoc = getLexBlockAndOff(r.startContainer, r.startOffset);
          const eLoc = getLexBlockAndOff(r.endContainer, r.endOffset);
          const prefix = (cur[sLoc.bIdx] ?? '').slice(0, sLoc.textOff);
          const suffix = (cur[eLoc.bIdx] ?? '').slice(eLoc.textOff);
          cur.splice(sLoc.bIdx, eLoc.bIdx - sLoc.bIdx + 1, prefix + data + suffix);
          pendingBlocks = cur;
          pendingCarets = { blockIdx: sLoc.bIdx, offset: prefix.length + data.length };
        } else {
          const domPos =
            r && r.collapsed ? getLexBlockAndOff(r.startContainer, r.startOffset) : null;
          const caret = pendingCarets ?? {
            blockIdx: domPos ? domPos.bIdx : 0,
            offset: domPos ? domPos.textOff : (cur[0] ?? '').length,
          };
          const bIdx = caret.blockIdx;
          const off = caret.offset;
          const line = cur[bIdx] ?? '';
          cur[bIdx] = line.slice(0, off) + data + line.slice(off);
          pendingBlocks = cur;
          pendingCarets = { blockIdx: bIdx, offset: off + data.length };
        }
        scheduleFlush();
      };

      const selectAllFirstBlock = (text: string) => {
        blocks = [text];
        pendingBlocks = null;
        pendingCarets = null;
        renderLexDom([text], 0, text.length);
        const tn = combo.querySelector('p span')!.firstChild as Text;
        const r = document.createRange();
        r.setStart(tn, 0);
        r.setEnd(tn, text.length);
        sel.removeAllRanges();
        sel.addRange(r);
        document.dispatchEvent(new Event('selectionchange'));
      };

      combo.addEventListener('beforeinput', onBeforeInput);
      try {
        combo.focus();
        combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

        // 1a. Microsoft scheme: Cmd+A on "Hello" -> rapid 'b' -> ';' before flush -> "并"
        controller.applySettings({
          ...DEFAULT_SETTINGS,
          defaultActive: true,
          pinyinScheme: 'microsoft',
        });
        selectAllFirstBlock('Hello');
        fireKey(combo, 'b');
        fireKey(combo, ';');
        await flushMicrotasks();
        expect(combo.textContent).toBe('并');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '并', caretOffset: 1 });
        fireKey(combo, 'Enter');

        // Restore Xiaohe scheme
        controller.applySettings({
          ...DEFAULT_SETTINGS,
          defaultActive: true,
          pinyinScheme: 'xiaohe',
        });

        // 1b. Cmd+A on "Hello" -> rapid 'n' -> ' ' before flush -> "n "
        selectAllFirstBlock('Hello');
        fireKey(combo, 'n');
        fireKey(combo, ' ', { code: 'Space' });
        await flushMicrotasks();
        expect(combo.textContent).toBe('n ');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: 'n ', caretOffset: 2 });
        fireKey(combo, 'Enter');

        // 1c. Cmd+A on "Hello" -> rapid 'A' -> Backspace before flush -> ""
        selectAllFirstBlock('Hello');
        fireKey(combo, 'A');
        fireKey(combo, 'Backspace');
        await flushMicrotasks();
        expect(combo.textContent).toBe('');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '', caretOffset: 0 });
        expect(controller.getActiveClause()).toBeNull();

        // 1d. Cmd+A on "Hello" -> rapid 'n' -> Enter before flush -> "n"
        selectAllFirstBlock('Hello');
        fireKey(combo, 'n');
        fireKey(combo, 'Enter');
        await flushMicrotasks();
        expect(combo.textContent).toBe('n');
        expect(controller.getActiveClause()).toBeNull();

        // 1e. Unclosed backtick code: <p>text `unclosed</p> -> Cmd+A -> 'n' -> 'i' before flush -> "你"
        selectAllFirstBlock('text `unclosed');
        fireKey(combo, 'n');
        fireKey(combo, 'i');
        await flushMicrotasks();
        expect(combo.textContent).toBe('你');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '你', caretOffset: 1 });
        fireKey(combo, 'Enter');

        // 2. Bare Shift mid-word: Cmd+A on "Hello world" -> 'i' -> Shift -> 'O' before flush -> "iO"
        selectAllFirstBlock('Hello world');
        fireKey(combo, 'i');
        fireKey(combo, 'Shift');
        fireKey(combo, 'O', { shiftKey: true });
        await flushMicrotasks();
        expect(combo.textContent).toBe('iO');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: 'iO', caretOffset: 2 });
        fireKey(combo, 'Enter');
      } finally {
        combo.removeEventListener('beforeinput', onBeforeInput);
        combo.remove();
      }
    });

    it('clears highlights and shifts subsequent clauseHistory clauses on native Backspace/Delete when activeClause is null, and clears preview on selection', async () => {
      const mockHighlights = new Map<string, { ranges: AbstractRange[] }>();
      class MockHighlight {
        ranges: AbstractRange[];
        constructor(...ranges: AbstractRange[]) {
          this.ranges = ranges;
        }
      }
      const origHighlight = (globalThis as unknown as { Highlight?: unknown }).Highlight;
      const origCss = (globalThis as unknown as { CSS?: unknown }).CSS;
      (globalThis as unknown as { CSS: unknown }).CSS = { highlights: mockHighlights };
      (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

      const rich = document.getElementById('rich-ed') as HTMLDivElement;
      const sel = window.getSelection()!;
      const setRangeInP = (p: HTMLElement, start: number, end: number) => {
        const tn = p.firstChild as Text;
        const r = document.createRange();
        r.setStart(tn, start);
        r.setEnd(tn, end);
        sel.removeAllRanges();
        sel.addRange(r);
        document.dispatchEvent(new Event('selectionchange'));
      };
      const simulateNativeRangeDelete = (p: HTMLElement, start: number, end: number) => {
        const txt = p.textContent ?? '';
        p.textContent = txt.slice(0, start) + txt.slice(end);
        const tn = p.firstChild;
        const r = document.createRange();
        if (tn) {
          r.setStart(tn, start);
        } else {
          r.setStart(p, 0);
        }
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      try {
        // 1. Committed uncertain clause "是" [0,1) + committed uncertain clause "时" [1,2), activeClause === null
        //    Wait: use 2 separate clauses with uncertain segments: "uhkl" ("双拼", uncertain) + "uhkl" ("双拼", uncertain)
        rich.innerHTML = '<p><br></p>';
        const p1 = rich.querySelector('p') as HTMLElement;
        setRangeInP(p1, 0, 0);
        rich.focus();
        rich.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

        typeString(rich, 'qrlide'); // uncertain clause 1
        fireKey(rich, 'Enter');
        typeString(rich, 'womf');
        fireKey(rich, 'Enter');
        expect(controller.getActiveClause()).toBeNull();
        expect(mockHighlights.has('voidinput-uncertain')).toBe(true);
        const fullText1 = p1.textContent ?? '';
        const clause1Len = fullText1.length - '我们'.length;
        expect(clause1Len).toBeGreaterThan(0);

        // Native Backspace deletes clause 1 [0, clause1Len) -> activeClause === null!
        // Must clear stale underline highlight immediately AND shift "我们" to offset 0!
        setRangeInP(p1, 0, clause1Len);
        const bsEv = fireKey(rich, 'Backspace');
        expect(bsEv.defaultPrevented).toBe(false);
        expect(mockHighlights.has('voidinput-uncertain')).toBe(false);
        simulateNativeRangeDelete(p1, 0, clause1Len);
        await new Promise((r) => setTimeout(r, 10));
        expect(p1.textContent).toBe('我们');

        // Verify "我们" shifted from clause1Len -> 0 so tapping Shift at offset 1 opens "们" candidates!
        setRangeInP(p1, 1, 1);
        fireKey(rich, 'Shift');
        expect(controller.getReselectBar().isVisible()).toBe(true);
        expect(controller.getReselectBar().getState().candidates).toContain('们');

        // While previewSession is open, a non-collapsed selection + Alt+↑ must cleanly clear previewSession!
        setRangeInP(p1, 0, 2);
        fireKey(rich, 'ArrowUp', { altKey: true });
        expect(controller.getReselectBar().isVisible()).toBe(false);
        expect((controller as unknown as { previewSession: unknown }).previewSession).toBeNull();

        // 2. Native Delete on uncertain clause [0, clause2Len) when activeClause === null clears highlight and shifts trailing clause!
        rich.innerHTML = '<p><br></p>';
        const p2 = rich.querySelector('p') as HTMLElement;
        setRangeInP(p2, 0, 0);
        typeString(rich, 'nihc'); // "你好" [0, 2)
        fireKey(rich, 'Enter');
        typeString(rich, 'qrlide'); // uncertain clause 2 at [2, ...)
        fireKey(rich, 'Enter');
        expect(controller.getActiveClause()).toBeNull();
        expect(mockHighlights.has('voidinput-uncertain')).toBe(true);

        // Delete "你好" [0, 2) via native Delete -> uncertain clause shifts to [0, ...) and highlight shifts cleanly!
        setRangeInP(p2, 0, 2);
        const delEv = fireKey(rich, 'Delete');
        expect(delEv.defaultPrevented).toBe(false);
        simulateNativeRangeDelete(p2, 0, 2);
        await new Promise((r) => setTimeout(r, 10));

        const hlAfterShift = mockHighlights.get('voidinput-uncertain');
        expect(hlAfterShift).toBeDefined();
        expect(hlAfterShift!.ranges[0].startOffset).toBe(0);

        // Now Delete the uncertain clause itself [0, p2.textContent.length) -> highlight clears!
        setRangeInP(p2, 0, (p2.textContent ?? '').length);
        fireKey(rich, 'Delete');
        expect(mockHighlights.has('voidinput-uncertain')).toBe(false);
        simulateNativeRangeDelete(p2, 0, (p2.textContent ?? '').length);
        await new Promise((r) => setTimeout(r, 10));
        expect(mockHighlights.has('voidinput-uncertain')).toBe(false);

        // 3. Punctuation selection replacement updates highlights cleanly after recording clause
        p2.textContent = '你好世界';
        setRangeInP(p2, 2, 4);
        fireKey(rich, '.');
        expect(p2.textContent).toBe('你好。');
        const tracked = controller.getTrackedClauses(rich);
        expect(tracked.some((c) => c.renderedText === '。' && c.renderedLength === 1)).toBe(true);
      } finally {
        (globalThis as unknown as { CSS?: unknown }).CSS = origCss;
        (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
      }
    });

    it('[R2-1]: multi-block native Backspace avoids double-shift when selectionchange fires before setTimeout(0) and cancels pending reconcile on non-modifier keydown', async () => {
      const rich = document.getElementById('rich-ed') as HTMLDivElement;
      const sel = window.getSelection()!;
      const setCollapsed = (node: Node, off: number) => {
        const r = document.createRange();
        r.setStart(node, off);
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const runMultiBlockScenario = async (withNativeInput: boolean) => {
        rich.innerHTML = '<p><br></p><p><br></p>';
        const [p1, p2] = Array.from(rich.querySelectorAll('p')) as HTMLParagraphElement[];
        rich.focus();
        setCollapsed(p1, 0);
        rich.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

        // p1: "世界" [0,2) + "你好" [2,4)
        typeString(rich, 'uijp');
        fireKey(rich, 'Enter');
        typeString(rich, 'nihc');
        fireKey(rich, 'Enter');
        expect(p1.textContent).toBe('世界你好');

        // p2: "大家" + "啊啊" [0,p2PrefixLen) + Clause 2 "世界" [p2PrefixLen, p2PrefixLen+2)
        setCollapsed(p2, 0);
        document.dispatchEvent(new Event('selectionchange'));
        typeString(rich, 'dajx');
        fireKey(rich, 'Enter');
        typeString(rich, 'nihc');
        fireKey(rich, 'Enter');
        const p2PrefixLen = (p2.textContent ?? '').length;
        expect(p2PrefixLen).toBeGreaterThan(0);

        typeString(rich, 'uijp');
        fireKey(rich, 'Enter');
        const clause2 = controller
          .getTrackedClauses(rich)
          .find((c) => c.blockElement === p2 && c.renderedText === '世界' && c.anchorOffset === p2PrefixLen);
        expect(clause2).toBeDefined();
        // Force selectionchange in p2 so controller.lastHighlightBlock === p2 before merging into p1
        setCollapsed(p2.firstChild!, p2PrefixLen + 2);
        document.dispatchEvent(new Event('selectionchange'));

        // Select <p>世界[你好</p><p>大家...]世界</p> across p1..p2 and fire native Backspace
        const range = document.createRange();
        range.setStart(p1.firstChild as Text, 2);
        range.setEnd(p2.firstChild as Text, p2PrefixLen);
        sel.removeAllRanges();
        sel.addRange(range);

        const bsEv = fireKey(rich, 'Backspace');
        expect(bsEv.defaultPrevented).toBe(false);

        // Native merge into p1: p2 detaches, p1 becomes "世界世界"
        p1.textContent = '世界世界';
        p2.remove();
        setCollapsed(p1.firstChild as Text, 2);

        if (withNativeInput) {
          rich.dispatchEvent(
            new InputEvent('input', { bubbles: true, inputType: 'deleteContentBackward' })
          );
          expect(clause2!.blockElement).toBe(p1);
          expect(clause2!.anchorOffset).toBe(2);
          document.dispatchEvent(new Event('selectionchange'));
        } else {
          // selectionchange triggers updateHighlightsForElement -> tryRebindDetachedBlock BEFORE setTimeout(0)
          document.dispatchEvent(new Event('selectionchange'));
        }

        await new Promise((r) => setTimeout(r, 15));
        expect(clause2!.blockElement).toBe(p1);
        expect(clause2!.anchorOffset).toBe(2);

        // Reset Shift detector / verify Shift at offset 3 opens Clause 2 ("世界"), NOT Clause 1 at offset 0
        setCollapsed(p1.firstChild as Text, 3);
        document.dispatchEvent(new Event('selectionchange'));
        fireKey(rich, 'Shift');
        expect(controller.getReselectBar().isVisible()).toBe(true);
        expect(controller.getReselectBar().getState().candidates).toContain('界');
        fireKey(rich, 'Escape');
      };

      await runMultiBlockScenario(false);
      await runMultiBlockScenario(true);

      // Subsequent non-modifier keydown cancels any pending native-delete reconciler
      rich.innerHTML = '<p><br></p>';
      const pOnly = rich.querySelector('p') as HTMLParagraphElement;
      setCollapsed(pOnly, 0);
      document.dispatchEvent(new Event('selectionchange'));
      typeString(rich, 'nihc');
      fireKey(rich, 'Enter');
      typeString(rich, 'womf');
      fireKey(rich, 'Enter');
      // Let commit Layer 2 rescore timers settle before intentionally creating an unreconciled DOM state below.
      await new Promise((r) => setTimeout(r, 35));
      const trailingClause = controller
        .getTrackedClauses(rich)
        .find((c) => c.blockElement === pOnly && c.renderedText === '我们' && c.anchorOffset === 2)!;
      expect(trailingClause).toBeDefined();

      const delRange = document.createRange();
      delRange.setStart(pOnly.firstChild as Text, 0);
      delRange.setEnd(pOnly.firstChild as Text, 2);
      sel.removeAllRanges();
      sel.addRange(delRange);
      fireKey(rich, 'Backspace');

      // Bare Shift does NOT cancel, but non-modifier ArrowRight immediately cancels pending reconciler
      fireKey(rich, 'Shift');
      fireKey(rich, 'ArrowRight');
      pOnly.textContent = '我们';
      rich.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'deleteContentBackward' }));
      await new Promise((r) => setTimeout(r, 15));
      expect(trailingClause.anchorOffset).toBe(2);
    });

    it('[R2-2]: pressing bare Shift while an async out-of-band patch with savedOutsideRange is pending does NOT prematurely restore outside selection or abort verifyCaretAfterFlush', async () => {
      const combo = document.createElement('div');
      combo.setAttribute('contenteditable', 'true');
      combo.setAttribute('role', 'combobox');
      document.body.appendChild(combo);

      const sel = window.getSelection()!;
      const flushMicrotasks = async () => {
        for (let i = 0; i < 10; i++) await Promise.resolve();
      };

      let blocks = ['领', '第二行'];
      let pendingBlocks: string[] | null = null;
      let pendingCarets: { blockIdx: number; offset: number } | null = null;
      let scheduled = false;

      const renderLexDom = (lines: string[], caretBlock: number, caretOff: number) => {
        combo.innerHTML = '';
        const pEls: HTMLElement[] = [];
        for (const line of lines) {
          const p = document.createElement('p');
          const span = document.createElement('span');
          span.setAttribute('data-lexical-text', 'true');
          span.appendChild(document.createTextNode(line));
          p.appendChild(span);
          combo.appendChild(p);
          pEls.push(p);
        }
        const targetP = pEls[Math.max(0, Math.min(caretBlock, pEls.length - 1))];
        const tn = targetP.querySelector('span')!.firstChild as Text;
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caretOff, tn.length)));
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const scheduleFlush = () => {
        if (scheduled) return;
        scheduled = true;
        queueMicrotask(() => {
          scheduled = false;
          if (pendingBlocks !== null && pendingCarets !== null) {
            blocks = pendingBlocks;
            pendingBlocks = null;
            const c = pendingCarets;
            pendingCarets = null;
            renderLexDom(blocks, c.blockIdx, c.offset);
          }
        });
      };

      const getLexBlockAndOff = (node: Node, off: number): { bIdx: number; textOff: number } => {
        const ps = Array.from(combo.querySelectorAll('p'));
        for (let i = 0; i < ps.length; i++) {
          if (ps[i] === node || ps[i].contains(node)) {
            const tn = ps[i].querySelector('span')?.firstChild as Text | undefined;
            const clamped = tn && node === tn ? off : off === 0 ? 0 : tn?.length ?? 0;
            return { bIdx: i, textOff: clamped };
          }
        }
        return { bIdx: 0, textOff: 0 };
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        ev.preventDefault();
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const cur = [...(pendingBlocks ?? blocks)];
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        if (r && !r.collapsed) {
          const sLoc = getLexBlockAndOff(r.startContainer, r.startOffset);
          const eLoc = getLexBlockAndOff(r.endContainer, r.endOffset);
          const prefix = (cur[sLoc.bIdx] ?? '').slice(0, sLoc.textOff);
          const suffix = (cur[eLoc.bIdx] ?? '').slice(eLoc.textOff);
          cur.splice(sLoc.bIdx, eLoc.bIdx - sLoc.bIdx + 1, prefix + data + suffix);
          pendingBlocks = cur;
          pendingCarets = { blockIdx: sLoc.bIdx, offset: prefix.length + data.length };
        } else {
          const domPos = r && r.collapsed ? getLexBlockAndOff(r.startContainer, r.startOffset) : null;
          const bIdx = domPos ? domPos.bIdx : 0;
          const off = domPos ? domPos.textOff : (cur[bIdx] ?? '').length;
          const line = cur[bIdx] ?? '';
          cur[bIdx] = line.slice(0, off) + data + line.slice(off);
          pendingBlocks = cur;
          pendingCarets = { blockIdx: bIdx, offset: off + data.length };
        }
        scheduleFlush();
      };

      combo.addEventListener('beforeinput', onBeforeInput);
      try {
        combo.focus();
        combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        renderLexDom(blocks, 1, 2);

        const [p1, p2] = Array.from(combo.querySelectorAll('p'));
        expect(EditorAdapter.getActiveBlock(combo)).toBe(p2);
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '第二行', caretOffset: 2 });

        let settledCount = 0;
        const ok = EditorAdapter.replaceRange(combo, 0, 1, '另', 1, p1, () => {
          settledCount += 1;
        });
        expect(ok).toBe(true);
        expect(EditorAdapter.isAsyncFlushPending(combo)).toBe(true);

        // Pressing bare Shift (or other bare modifiers) must NOT prematurely invoke restoreFn or abort verifyCaretAfterFlush
        fireKey(combo, 'Shift');
        expect(EditorAdapter.isAsyncFlushPending(combo)).toBe(true);

        await flushMicrotasks();
        expect(settledCount).toBe(1);
        expect(EditorAdapter.isAsyncFlushPending(combo)).toBe(false);
        const [newP1, newP2] = Array.from(combo.querySelectorAll('p'));
        expect(newP1.textContent).toBe('另');
        expect(EditorAdapter.getActiveBlock(combo)).toBe(newP2);
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '第二行', caretOffset: 2 });
      } finally {
        combo.removeEventListener('beforeinput', onBeforeInput);
        combo.remove();
      }
    });

    it('[R2-3]: standalone punctuation uses getEffectiveTextAndCaret after unflushed async edit and glued-dot reversal preserves latestExpectedCaret', async () => {
      const combo = document.createElement('div');
      combo.setAttribute('contenteditable', 'true');
      combo.setAttribute('role', 'combobox');
      document.body.appendChild(combo);

      const sel = window.getSelection()!;
      const flushMicrotasks = async () => {
        for (let i = 0; i < 10; i++) await Promise.resolve();
      };

      let blocks = [''];
      let pendingBlocks: string[] | null = null;
      let pendingCarets: { blockIdx: number; offset: number } | null = null;
      let scheduled = false;

      const renderLexDom = (lines: string[], caretBlock: number, caretOff: number) => {
        combo.innerHTML = '';
        if (lines.length === 1 && lines[0] === '') {
          const ph = document.createElement('span');
          ph.setAttribute('aria-hidden', 'true');
          combo.appendChild(ph);
          const r = document.createRange();
          r.setStart(combo, 0);
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
          return;
        }
        const pEls: HTMLElement[] = [];
        for (const line of lines) {
          const p = document.createElement('p');
          const span = document.createElement('span');
          span.setAttribute('data-lexical-text', 'true');
          span.appendChild(document.createTextNode(line));
          p.appendChild(span);
          combo.appendChild(p);
          pEls.push(p);
        }
        const targetP = pEls[Math.max(0, Math.min(caretBlock, pEls.length - 1))];
        const tn = targetP.querySelector('span')!.firstChild as Text;
        const r = document.createRange();
        r.setStart(tn, Math.max(0, Math.min(caretOff, tn.length)));
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
      };

      const scheduleFlush = () => {
        if (scheduled) return;
        scheduled = true;
        queueMicrotask(() => {
          scheduled = false;
          if (pendingBlocks !== null && pendingCarets !== null) {
            blocks = pendingBlocks;
            pendingBlocks = null;
            const c = pendingCarets;
            pendingCarets = null;
            renderLexDom(blocks, c.blockIdx, c.offset);
          }
        });
      };

      const getLexBlockAndOff = (node: Node, off: number): { bIdx: number; textOff: number } => {
        const ps = Array.from(combo.querySelectorAll('p'));
        for (let i = 0; i < ps.length; i++) {
          if (ps[i] === node || ps[i].contains(node)) {
            const tn = ps[i].querySelector('span')?.firstChild as Text | undefined;
            const clamped = tn && node === tn ? off : off === 0 ? 0 : tn?.length ?? 0;
            return { bIdx: i, textOff: clamped };
          }
        }
        return { bIdx: 0, textOff: 0 };
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        ev.preventDefault();
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const cur = [...(pendingBlocks ?? blocks)];
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        if (r && !r.collapsed) {
          const sLoc = getLexBlockAndOff(r.startContainer, r.startOffset);
          const eLoc = getLexBlockAndOff(r.endContainer, r.endOffset);
          const prefix = (cur[sLoc.bIdx] ?? '').slice(0, sLoc.textOff);
          const suffix = (cur[eLoc.bIdx] ?? '').slice(eLoc.textOff);
          cur.splice(sLoc.bIdx, eLoc.bIdx - sLoc.bIdx + 1, prefix + data + suffix);
          pendingBlocks = cur;
          pendingCarets = { blockIdx: sLoc.bIdx, offset: prefix.length + data.length };
        } else {
          const domPos = r && r.collapsed ? getLexBlockAndOff(r.startContainer, r.startOffset) : null;
          const caret = pendingCarets ?? {
            blockIdx: domPos ? domPos.bIdx : 0,
            offset: domPos ? domPos.textOff : (cur[0] ?? '').length,
          };
          const bIdx = caret.blockIdx;
          const off = caret.offset;
          const line = cur[bIdx] ?? '';
          cur[bIdx] = line.slice(0, off) + data + line.slice(off);
          pendingBlocks = cur;
          pendingCarets = { blockIdx: bIdx, offset: off + data.length };
        }
        scheduleFlush();
      };

      combo.addEventListener('beforeinput', onBeforeInput);
      try {
        // 1. Standalone punctuation after unflushed async nihc + Space -> ',' inserts '，' at offset 3 (NOT stale 0)
        renderLexDom([''], 0, 0);
        combo.focus();
        combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

        typeString(combo, 'nihc');
        fireKey(combo, ' ', { code: 'Space' });
        fireKey(combo, ',');

        const punctClause = controller
          .getTrackedClauses(combo)
          .find((c) => c.renderedText === '，');
        expect(punctClause?.anchorOffset).toBe(3);
        expect(EditorAdapter.getPendingAsyncFlush(combo)?.latestExpectedText).toBe('你好 ，');
        expect(EditorAdapter.getPendingAsyncFlush(combo)?.latestExpectedCaret).toBe(4);

        await new Promise((r) => setTimeout(r, 40));
        await flushMicrotasks();
        expect(combo.textContent).toBe('你好 ，');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '你好 ，', caretOffset: 4 });

        // 2. Glued-dot reversal (用 foo。Bar + '(') with unflushed async Bar preserves latestExpectedCaret
        fireKey(combo, 'Enter');
        blocks = [''];
        pendingBlocks = null;
        pendingCarets = null;
        renderLexDom([''], 0, 0);

        typeString(combo, 'ys foo.');
        await new Promise((r) => setTimeout(r, 40));
        await flushMicrotasks();
        expect(combo.textContent).toBe('用 foo。');

        fireKey(combo, 'B', { shiftKey: true });
        fireKey(combo, 'a');
        fireKey(combo, 'r');
        expect(EditorAdapter.getPendingAsyncFlush(combo)?.latestExpectedText).toBe('用 foo。Bar');
        expect(EditorAdapter.getPendingAsyncFlush(combo)?.latestExpectedCaret).toBe(9);

        const openParenEv = fireKey(combo, '(');
        expect(openParenEv.defaultPrevented).toBe(false);

        await new Promise((r) => setTimeout(r, 40));
        await flushMicrotasks();
        expect(combo.textContent).toBe('用 foo.Bar');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '用 foo.Bar', caretOffset: 9 });

        // Also verify '.' glued-dot reversal synchronously preserves latestExpectedCaret while unflushed
        fireKey(combo, 'Enter');
        blocks = [''];
        pendingBlocks = null;
        pendingCarets = null;
        renderLexDom([''], 0, 0);

        typeString(combo, 'ys foo.');
        await new Promise((r) => setTimeout(r, 40));
        await flushMicrotasks();
        expect(combo.textContent).toBe('用 foo。');

        fireKey(combo, 'B', { shiftKey: true });
        fireKey(combo, 'a');
        fireKey(combo, 'r');
        const dotEv = fireKey(combo, '.');
        expect(dotEv.defaultPrevented).toBe(true);
        expect(EditorAdapter.getPendingAsyncFlush(combo)?.latestExpectedText).toBe('用 foo.Bar.');
        expect(EditorAdapter.getPendingAsyncFlush(combo)?.latestExpectedCaret).toBe(10);

        await new Promise((r) => setTimeout(r, 40));
        await flushMicrotasks();
        expect(combo.textContent).toBe('用 foo.Bar.');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({ text: '用 foo.Bar.', caretOffset: 10 });
      } finally {
        combo.removeEventListener('beforeinput', onBeforeInput);
        combo.remove();
      }
    });

    it('auto-selects 2nd candidate once on clicking an uncertain word, supports ArrowUp/Esc/Enter/click-away, and preserves drag & arrow guards', () => {
      const area = document.getElementById('multi-area') as HTMLTextAreaElement;
      const bar = controller.getReselectBar();
      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Type "womf," + uncertain "zo" ("我们，作")
      typeString(area, 'womf,zo');
      expect(area.value).toBe('我们，作');

      // Find exact 2nd candidate via Shift first, then cancel back to "我们，作"
      fireKey(area, 'Shift');
      const shiftState = bar.getState();
      const secondCand = shiftState.candidates[shiftState.selectedIndex];
      const secondIdx = shiftState.selectedIndex;
      expect(secondCand).not.toBe('作');
      fireKey(area, 'Escape');
      expect(area.value).toBe('我们，作');
      expect(bar.isVisible()).toBe(false);

      // 1. Arrow navigation & non-collapsed drag selection over uncertain "作" must NOT open ReselectBar or mutate text
      area.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
      area.setSelectionRange(3, 3);
      document.dispatchEvent(new Event('selectionchange'));
      area.dispatchEvent(new KeyboardEvent('keyup', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe('我们，作');

      area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
      area.setSelectionRange(3, 4);
      document.dispatchEvent(new Event('selectionchange'));
      area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe('我们，作');

      // 2. Full browser click sequence (pointerdown + mousedown -> selectionchange -> mouseup + click)
      //    opens ReselectBar and selects 2nd candidate EXACTLY ONCE (no double-step to 3rd!)
      area.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
      area.setSelectionRange(3, 3);
      document.dispatchEvent(new Event('selectionchange'));
      area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));

      expect(bar.isVisible()).toBe(true);
      expect(bar.getState().selectedIndex).toBe(secondIdx);
      expect(area.value).toBe(`我们，${secondCand}`);

      // ArrowDown shifts to ZH row 1 (page 2) and immediately live-previews item 1; Esc restores original 1st candidate ("作")
      const pageBefore = bar.getState().pageIndex;
      fireKey(area, 'ArrowDown');
      expect(bar.getState().pageIndex).not.toBe(pageBefore);
      expect(area.value).not.toBe(`我们，${secondCand}`);
      fireKey(area, 'Escape');
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe('我们，作');

      // 3. Mouseup-before-selectionchange order also opens once and selects 2nd candidate; Enter confirms & locks it
      area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
      area.setSelectionRange(4, 4);
      area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      document.dispatchEvent(new Event('selectionchange'));

      expect(bar.isVisible()).toBe(true);
      expect(bar.getState().selectedIndex).toBe(secondIdx);
      expect(area.value).toBe(`我们，${secondCand}`);

      const enterEv = fireKey(area, 'Enter');
      expect(enterEv.defaultPrevented).toBe(true);
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe(`我们，${secondCand}`);
      const lockedClause = controller.getTrackedClauses(area)[0];
      expect(lockedClause.segments[0].userLocked).toBe(true);
      expect(lockedClause.segments[0].uncertain).toBe(false);

      // 4. Clicking away onto another word confirms the auto-selected 2nd candidate cleanly
      area.value = '';
      area.setSelectionRange(0, 0);
      fireKey(area, 'Enter');
      typeString(area, 'womf,da');
      expect(area.value).toBe('我们，大');

      fireKey(area, 'Shift');
      const daSecondCand = bar.getState().candidates[bar.getState().selectedIndex];
      expect(daSecondCand).not.toBe('大');
      fireKey(area, 'Escape');
      expect(area.value).toBe('我们，大');

      area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
      area.setSelectionRange(3, 3);
      document.dispatchEvent(new Event('selectionchange'));
      area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(bar.isVisible()).toBe(true);
      expect(area.value).toBe(`我们，${daSecondCand}`);

      // Click away onto "我们" (offset 1) -> confirms 2nd candidate and closes ReselectBar
      area.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
      area.setSelectionRange(1, 1);
      document.dispatchEvent(new Event('selectionchange'));
      area.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      area.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe(`我们，${daSecondCand}`);
    });

    it('[v0.6.1]: pressing ? with non-empty activeClause.ghostKey performs at most 1 DOM write and keeps actualCaret === targetCaret on async contentEditable', async () => {
      const combo = document.createElement('div');
      combo.setAttribute('contenteditable', 'true');
      combo.setAttribute('role', 'combobox');
      document.body.appendChild(combo);

      const sel = window.getSelection()!;
      const flushMicrotasks = async () => {
        for (let i = 0; i < 10; i++) await Promise.resolve();
      };

      let lineText = '';
      let pendingText: string | null = null;
      let pendingCaret: number | null = null;
      let scheduled = false;
      let beforeInputCalls = 0;

      const renderLexDom = (text: string, caretOff: number) => {
        combo.innerHTML = '';
        const p = document.createElement('p');
        if (text) {
          const span = document.createElement('span');
          span.setAttribute('data-lexical-text', 'true');
          const tn = document.createTextNode(text);
          span.appendChild(tn);
          p.appendChild(span);
          combo.appendChild(p);
          const r = document.createRange();
          r.setStart(tn, Math.max(0, Math.min(caretOff, tn.length)));
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
        } else {
          p.appendChild(document.createElement('br'));
          combo.appendChild(p);
          const r = document.createRange();
          r.setStart(p, 0);
          r.collapse(true);
          sel.removeAllRanges();
          sel.addRange(r);
        }
      };

      const onBeforeInput = (ev: Event) => {
        const ie = ev as InputEvent;
        if (ie.inputType !== 'insertText' && ie.inputType !== 'deleteContentBackward') return;
        beforeInputCalls++;
        ev.preventDefault();
        const data = ie.inputType === 'deleteContentBackward' ? '' : (ie.data ?? '');
        const cur = pendingText ?? lineText;
        const r = sel.rangeCount > 0 ? sel.getRangeAt(0) : null;
        let start = pendingCaret ?? cur.length;
        let end = start;
        if (pendingCaret === null && r) {
          const tn = combo.querySelector('span')?.firstChild;
          if (tn && r.startContainer === tn && r.endContainer === tn) {
            start = r.startOffset;
            end = r.endOffset;
          }
        }
        start = Math.max(0, Math.min(start, cur.length));
        end = Math.max(start, Math.min(end, cur.length));
        pendingText = cur.slice(0, start) + data + cur.slice(end);
        pendingCaret = start + data.length;
        if (!scheduled) {
          scheduled = true;
          queueMicrotask(() => {
            scheduled = false;
            if (pendingText !== null && pendingCaret !== null) {
              lineText = pendingText;
              pendingText = null;
              const c = pendingCaret;
              pendingCaret = null;
              renderLexDom(lineText, c);
            }
          });
        }
      };

      const replaceSpy = vi.spyOn(EditorAdapter.prototype, 'replaceRange');
      combo.addEventListener('beforeinput', onBeforeInput);
      try {
        const resetEditor = () => {
          lineText = '';
          pendingText = null;
          pendingCaret = null;
          renderLexDom('', 0);
          combo.focus();
          combo.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        };

        // 1. Trailing accidental key held in ghostKey ('ufme' -> '什么' + ghost 'l'), then '?':
        //    MUST execute ONLY 1 DOM write (replaceRange + beforeinput) and keep actualCaret === targetCaret.
        resetEditor();
        typeString(combo, 'ufmel');
        await flushMicrotasks();
        expect(combo.textContent).toBe('什么');
        expect(controller.getActiveClause()?.ghostKey).toBe('l');

        replaceSpy.mockClear();
        beforeInputCalls = 0;
        const debugBefore = controller.getDebugLogSnapshot().events.length;
        fireKey(combo, '?');
        expect(replaceSpy).toHaveBeenCalledTimes(1);
        expect(beforeInputCalls).toBe(1);
        const newWriteEvents = controller
          .getDebugLogSnapshot()
          .events.slice(debugBefore)
          .filter((ev) => ev.includes('[writeDom]'));
        expect(newWriteEvents).toHaveLength(1);

        await flushMicrotasks();
        expect(combo.textContent).not.toContain('什么了');
        expect(combo.textContent).toBe('什么l？');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({
          text: '什么l？',
          caretOffset: 4,
        });

        // 2. Real 1-drop trailing ghostKey ('uibu' -> '是不' + ghost 'i'), then '?':
        //    MUST perform 1 atomic DOM write -> '是不是？' with exact caret at end.
        resetEditor();
        typeString(combo, 'uibui');
        await flushMicrotasks();
        expect(combo.textContent).toBe('是不');
        expect(controller.getActiveClause()?.ghostKey).toBe('i');

        replaceSpy.mockClear();
        beforeInputCalls = 0;
        fireKey(combo, '?');
        expect(replaceSpy).toHaveBeenCalledTimes(1);
        expect(beforeInputCalls).toBe(1);

        await flushMicrotasks();
        expect(combo.textContent).toBe('是不是？');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({
          text: '是不是？',
          caretOffset: 4,
        });

        // 3. Clause-start ghostKey after Chinese+Space ('nihc ' + 'a' -> ghost 'a'), then '?':
        //    MUST perform 1 atomic DOM write -> '你好 a？' with exact caret at end.
        resetEditor();
        typeString(combo, 'nihc');
        fireKey(combo, ' ', { code: 'Space' });
        await flushMicrotasks();
        fireKey(combo, 'a');
        expect(controller.getActiveClause()?.ghostKey).toBe('a');

        replaceSpy.mockClear();
        beforeInputCalls = 0;
        fireKey(combo, '?');
        expect(replaceSpy).toHaveBeenCalledTimes(1);
        expect(beforeInputCalls).toBe(1);

        await flushMicrotasks();
        expect(combo.textContent).toBe('你好 a？');
        expect(EditorAdapter.getTextAndCaret(combo)).toEqual({
          text: '你好 a？',
          caretOffset: 5,
        });
      } finally {
        replaceSpy.mockRestore();
        combo.removeEventListener('beforeinput', onBeforeInput);
        combo.remove();
      }
    });

    it('keeps ASCII punctuation for OOV English/tech tokens with ghostKey at line start (bazel?, xprof.)', () => {
      const editor = document.getElementById('single-input') as HTMLInputElement;
      const cases = [
        { word: 'bazel', punct: '?', expected: 'bazel?' },
        { word: 'xprof', punct: '.', expected: 'xprof.' },
      ];
      for (const { word, punct, expected } of cases) {
        editor.value = '';
        editor.setSelectionRange(0, 0);
        editor.focus();
        editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        typeString(editor, word);
        fireKey(editor, punct);
        expect(editor.value).toBe(expected);
      }
    });

    it('forces English mode and preserves exact user capitalization on Chrome whenever uppercase is typed (v0.10.9)', () => {
      const editor = document.getElementById('single-input') as HTMLInputElement;
      const cases = [
        { typed: 'Wo', expected: 'Wo' },
        { typed: 'Ni', expected: 'Ni' },
        { typed: 'Womf', expected: 'Womf' },
        { typed: 'Github', expected: 'Github' },
        { typed: 'REACT', expected: 'REACT' },
        { typed: 'Ios', expected: 'Ios' },
        { typed: 'Code', expected: 'Code' },
        { typed: 'X', expected: 'X' },
        { typed: 'Teh ', expected: 'The ' },
        { typed: 'TEH ', expected: 'THE ' },
        { typed: 'I do', expected: 'I do' },
      ];
      for (const { typed, expected } of cases) {
        editor.value = '';
        editor.setSelectionRange(0, 0);
        editor.focus();
        editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        typeString(editor, typed);
        expect(controller.getActiveClause()?.ghostKey ?? '').toBe('');
        expect(editor.value, `typed=${typed}`).toBe(expected);
      }
    });

    it('repairs glued ASCII mid-word edits on Chrome without ghostKey trap while keeping Chinese after standalone words (v0.10.11)', () => {
      const editor = document.getElementById('single-input') as HTMLInputElement;

      // 1a. Active typing flow with Space + glued trailing edit
      editor.value = '';
      editor.setSelectionRange(0, 0);
      editor.focus();
      editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(editor, 'vege');
      fireKey(editor, ' ', { code: 'Space' });
      typeString(editor, 'false');
      fireKey(editor, ' ', { code: 'Space' });
      typeString(editor, 'de');
      fireKey(editor, 'Enter');
      expect(editor.value).toBe('这个 false 的');

      // Delete "se" before " 的", leaving caret at "这个 false| -> fal| 的"
      editor.value = '这个 fal 的';
      editor.setSelectionRange(6, 6);
      document.dispatchEvent(new Event('selectionchange'));
      fireKey(editor, 's');
      expect(controller.getActiveClause()?.ghostKey ?? '').toBe('');
      fireKey(editor, 'e');
      expect(editor.value).toBe('这个 false 的');

      // 1b. Exact user repro: "这个值是 false 的" -> delete "se" -> retype "se" -> "这个值是 false 的"
      fireKey(editor, 'Enter');
      editor.value = '这个值是 false 的';
      // Backspace x2 at end of "false" (offset 10 -> 8)
      editor.value = '这个值是 fal 的';
      editor.setSelectionRange(8, 8);
      document.dispatchEvent(new Event('selectionchange'));
      fireKey(editor, 's');
      expect(controller.getActiveClause()?.ghostKey ?? '').toBe('');
      fireKey(editor, 'e');
      expect(editor.value).toBe('这个值是 false 的');

      // 2. Single-letter mid-word insertion bypasses ghostKey ("fa|se" + "l" -> "false")
      fireKey(editor, 'Enter');
      editor.value = 'fase';
      editor.setSelectionRange(2, 2);
      document.dispatchEvent(new Event('selectionchange'));
      fireKey(editor, 'l');
      expect(controller.getActiveClause()?.ghostKey ?? '').toBe('');
      expect(editor.value).toBe('false');

      // 3. Standalone English words still hold ghostKey and type Chinese immediately after
      for (const word of ['jev', 'false', 'in']) {
        fireKey(editor, 'Enter');
        editor.value = word;
        editor.setSelectionRange(word.length, word.length);
        document.dispatchEvent(new Event('selectionchange'));
        fireKey(editor, 'd');
        expect(controller.getActiveClause()?.ghostKey, `word=${word}`).toBe('d');
        fireKey(editor, 'e');
        expect(editor.value, `word=${word}`).toBe(`${word}的`);
      }
    });

    it('[HIGH-2 + HIGH-3] stops leftContext leaking across spaces, preserves ghostKey before standalone ASCII (incl. Quanpin), and keeps trailingSpace in trailingContext', () => {
      const editor = document.getElementById('single-input') as HTMLInputElement;

      // 1. [HIGH-2] "fal|" -> type "se " -> type 's' MUST keep 's' in ghostKey (NOT leak 'fal' across Space!)
      editor.value = 'fal';
      editor.setSelectionRange(3, 3);
      editor.focus();
      editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      document.dispatchEvent(new Event('selectionchange'));
      typeString(editor, 'se');
      expect(editor.value).toBe('false');
      fireKey(editor, ' ', { code: 'Space' });
      expect(controller.getActiveClause()?.trailingSpace).toBe(true);
      fireKey(editor, 's');
      expect(controller.getActiveClause()?.ghostKey).toBe('s');
      fireKey(editor, 'i');
      expect(editor.value).toBe('false 斯');
      fireKey(editor, 'Enter');

      // 2. [HIGH-2] Typing Chinese before standalone English words preserves normal ghostKey buffering
      for (const [before, after] of [
        ['我们', 'React'],
        ['你好', 'world'],
        ['hello ', 'world'],
      ] as const) {
        editor.value = `${before}${after}`;
        editor.setSelectionRange(before.length, before.length);
        document.dispatchEvent(new Event('selectionchange'));
        fireKey(editor, 'w');
        expect(controller.getActiveClause()?.ghostKey, `${before}|${after}`).toBe('w');
        fireKey(editor, 'o');
        expect(editor.value, `${before}|${after}`).toBe(`${before}我${after}`);
        fireKey(editor, 'Enter');
      }

      // 3. [HIGH-3] "|world" -> type "go " (trailingSpace=true) preserves leading ' ' in trailingContext for getClauseBlockDecodeContext
      editor.value = '这个值是 world';
      editor.setSelectionRange(5, 5);
      document.dispatchEvent(new Event('selectionchange'));
      typeString(editor, 'go');
      fireKey(editor, ' ', { code: 'Space' });
      expect(editor.value).toBe('这个值是 go world');
      const activeClause = controller.getActiveClause();
      expect(activeClause?.trailingSpace).toBe(true);
      const decodeCtx = controller['getClauseBlockDecodeContext'](activeClause!);
      expect(decodeCtx.trailingContext).toBe(' world');
      fireKey(editor, 'Enter');

      // 4. [HIGH-2] Quanpin: typing before standalone ASCII ("我们|React") and after Space ("fal|se ") preserves ghostKey
      controller.applySettings({
        ...DEFAULT_SETTINGS,
        defaultActive: true,
        pinyinScheme: 'quanpin',
        rescoreDelayMs: 25,
      });
      editor.value = '我们React';
      editor.setSelectionRange(2, 2);
      document.dispatchEvent(new Event('selectionchange'));
      fireKey(editor, 'z');
      expect(controller.getActiveClause()?.ghostKey).toBe('z');
      typeString(editor, 'hong');
      expect(editor.value).toBe('我们中React');
      fireKey(editor, 'Enter');

      editor.value = 'fal';
      editor.setSelectionRange(3, 3);
      document.dispatchEvent(new Event('selectionchange'));
      typeString(editor, 'se');
      fireKey(editor, ' ', { code: 'Space' });
      fireKey(editor, 's');
      expect(controller.getActiveClause()?.ghostKey).toBe('s');
    });
  });
});

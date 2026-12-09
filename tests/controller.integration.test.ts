// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { VoidInputController } from '../src/content/controller';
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

    // Moving caret horizontally into the uncertain 'name' token auto-opens vertical candidate drum
    area.setSelectionRange(1, 1);
    fireKey(area, 'ArrowLeft');
    document.dispatchEvent(new Event('selectionchange'));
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

    // Re-open with single Shift tap (default), preview with ArrowDown, then move caret away with ArrowRight -> auto-confirms & locks!
    area.setSelectionRange(1, 1);
    fireKey(area, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(true);

    fireKey(area, 'ArrowDown');
    const confirmedVal = area.value;
    expect(confirmedVal).not.toBe(initialAreaVal);

    const rightEv = fireKey(area, 'ArrowRight');
    expect(rightEv.defaultPrevented).toBe(false); // ArrowRight is NEVER blocked!
    expect(controller.getReselectBar().isVisible()).toBe(false);
    expect(area.value).toBe(confirmedVal);

    const clauses = controller.getTrackedClauses(area);
    expect(clauses[0].segments[0].userLocked).toBe(true);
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

      // Click a non-active candidate directly inside Shadow DOM (bubbles + composed -> hits capture document mousedown!)
      const cands = Array.from(capturedBarShadow!.querySelectorAll('.vi-cand'));
      const targetCand = cands.find((el) => el.getAttribute('data-active') !== 'true') as HTMLElement;
      expect(targetCand).toBeTruthy();
      const targetText = targetCand.querySelector('.vi-text')?.textContent ?? '';
      expect(targetText).not.toBe(initialVal);

      const mouseEv = new MouseEvent('mousedown', {
        bubbles: true,
        cancelable: true,
        composed: true,
      });
      targetCand.dispatchEvent(mouseEv);

      // Candidate click MUST succeed: DOM updated to clicked text and menu closed
      expect(input.value).toBe(targetText);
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
    // Upper wing has English/raw options (ui/UI) above the center slot
    expect(state.enCount).toBeGreaterThan(0);
    expect(state.selectedIndex).toBe(state.enCount);
    // Lower wing has ALL Chinese characters without the old 14/24 truncation cap!
    expect(state.zhCount).toBeGreaterThan(20);
    expect(state.candidates.length).toBeGreaterThan(25);

    // Pressing ↑ moves into Upper Wing (English / raw)
    fireKey(input, 'ArrowUp');
    document.dispatchEvent(new Event('selectionchange')); // Chrome async echo must NOT close menu!
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().selectedIndex).toBe(state.enCount - 1);
    expect(/^[A-Za-z]+$/.test(input.value)).toBe(true);

    // Pressing ↓ back to center, then ↓ twice into Lower Wing (Chinese candidates)
    fireKey(input, 'ArrowDown');
    fireKey(input, 'ArrowDown');
    fireKey(input, 'ArrowDown');
    document.dispatchEvent(new Event('selectionchange'));
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().selectedIndex).toBe(state.enCount + 2);
    expect(/[\u4e00-\u9fff]/.test(input.value)).toBe(true);
  });

  it('preserves explicit Space after Chinese, switches smoothly to English without flickering, and keeps jev verbatim', () => {
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // "jev 会自动改称 dev"
    typeString(area, 'jev hvzidsgdig');
    expect(area.value).toBe('jev 会自动改称');

    // Pressing Space immediately after Chinese MUST visibly insert ' ' (never eaten!)
    fireKey(area, ' ');
    expect(area.value).toBe('jev 会自动改称 ');

    // Typing 'd' + 'e' right after Chinese+Space must stay English prefix 'de' (no flicker to '的')
    fireKey(area, 'd');
    fireKey(area, 'e');
    expect(area.value).toBe('jev 会自动改称 de');

    fireKey(area, 'v');
    expect(area.value).toBe('jev 会自动改称 dev');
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
    expect(normalized).toBe('dev 会自动改称 dev');
  });

  it('targets ONLY the single Chinese char before caret and dynamically re-decodes neighbors (泰达 -> 太大 from either char)', () => {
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

    // Case 1: Caret at 泰|达 (offset 1) -> Shift opens single-char drum for 泰; ↓ picks 太 -> dynamically turns 泰达 into 太大!
    input.setSelectionRange(1, 1);
    fireKey(input, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().targetMode).toBe('char');
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('泰');

    fireKey(input, 'ArrowDown');
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('太');
    expect(input.value).toBe('太大');
    expect(input.selectionStart).toBe(1); // Caret stays right after 太 (太|大)!

    // Esc cleanly reverts back to 泰达
    fireKey(input, 'Escape');
    expect(input.value).toBe('泰达');

    // Case 2: Caret at 泰达| (offset 2) -> Shift opens single-char drum for 达; ↓ picks 大 -> dynamically turns 泰达 into 太大!
    input.setSelectionRange(2, 2);
    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().candidates[bar.getState().selectedIndex]).toBe('达');

    fireKey(input, 'ArrowDown');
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

    // Tap Shift to open single-char drum on "是", press ArrowUp to pick "UI"
    fireKey(input, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);
    let pickedUi = false;
    for (let step = 0; step < 5; step++) {
      fireKey(input, 'ArrowUp');
      const st = bar.getState();
      if (st.candidates[st.selectedIndex]?.toLowerCase() === 'ui') {
        pickedUi = true;
        break;
      }
    }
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
    let pickedDa = false;
    for (let step = 0; step < 30; step++) {
      const st = bar.getState();
      if (st.candidates[st.selectedIndex] === '打') {
        pickedDa = true;
        break;
      }
      fireKey(input, 'ArrowDown');
    }
    expect(pickedDa).toBe(true);
    // Confirm selection via Enter
    fireKey(input, 'Enter');
    expect(input.value[3]).toBe('打');

    // 2. Now move caret EARLIER to the 3rd char (index 2, "泰"/"太") and manually pick "太".
    // Even though "太大" is a much higher-frequency phrase than "太打", index 3 MUST remain
    // strictly pinned to "打" and NEVER flip back to "大"!
    input.setSelectionRange(3, 3);
    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    let pickedTai = false;
    for (let step = 0; step < 30; step++) {
      const st = bar.getState();
      if (st.candidates[st.selectedIndex] === '太') {
        pickedTai = true;
        break;
      }
      fireKey(input, 'ArrowDown');
    }
    expect(pickedTai).toBe(true);
    fireKey(input, 'Enter');
    expect(input.value.slice(2, 4)).toBe('太打');

    // 3. Now move caret even EARLIER to the 2nd char (index 1, "们") and manually pick "门":
    // BOTH previously pinned chars ("太" at index 2 and "打" at index 3) MUST remain 100% frozen!
    input.setSelectionRange(2, 2);
    fireKey(input, 'Shift');
    expect(bar.isVisible()).toBe(true);
    let pickedMen = false;
    for (let step = 0; step < 30; step++) {
      const st = bar.getState();
      if (st.candidates[st.selectedIndex] === '门') {
        pickedMen = true;
        break;
      }
      fireKey(input, 'ArrowDown');
    }
    expect(pickedMen).toBe(true);
    fireKey(input, 'Enter');
    expect(input.value).toBe('我门太打');
  });

  it('runs Two-Pass OpenJev N-Best lattice re-segmentation (颠覆纸条是 -> 点复制调试) and automatic Pass-2 per-slot polish', async () => {
    controller.destroy();
    const receivedReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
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
  });

  it('remembers ONLY the final edit when user modifies the same word multiple times (including across flushes)', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type "womf" -> "我们"
    typeString(input, 'womf');
    expect(input.value).toBe('我们');

    // Edit #1: Tap Shift on "们" -> pick "门" ("我门"), confirm
    fireKey(input, 'Shift');
    let pickedFirst = false;
    for (let step = 0; step < 10; step++) {
      fireKey(input, 'ArrowDown');
      if (input.value === '我门') {
        pickedFirst = true;
        break;
      }
    }
    expect(pickedFirst).toBe(true);
    fireKey(input, 'Enter');
    expect(input.value).toBe('我门');

    // Simulate idle flush committing the tentative first edit ("门")
    controller.flushPendingLearnings();
    expect(controller.getDecoder().getUserLexicon().hasLearnedWord('mf', '门')).toBe(true);

    // Edit #2: User changes mind on the SAME word -> tap Shift on "门" and pick "闷" ("我闷")
    fireKey(input, 'Shift');
    let pickedSecond = false;
    for (let step = 0; step < 12; step++) {
      fireKey(input, 'ArrowDown');
      if (input.value === '我闷') {
        pickedSecond = true;
        break;
      }
    }
    expect(pickedSecond).toBe(true);
    fireKey(input, 'Enter');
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
    let fixedBack = false;
    for (let step = 0; step < 15; step++) {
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
});

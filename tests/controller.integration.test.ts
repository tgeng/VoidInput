// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { VoidInputController } from '../src/content/controller';
import type { LexiconData } from '../src/shared/types';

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

  it('toggles per-page activation on clean Shift tap and passes keys through when inactive', async () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    expect(controller.getStateManager().isActive()).toBe(true);

    // Clean standalone Shift tap
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Shift', bubbles: true, cancelable: true }));
    input.dispatchEvent(new KeyboardEvent('keyup', { key: 'Shift', bubbles: true, cancelable: true }));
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

    // Moving caret horizontally into the uncertain 'name' token auto-opens vertical candidate menu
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

    // Re-open with Ctrl+Space, preview with ArrowDown, then move caret away with ArrowRight -> auto-confirms & locks!
    area.setSelectionRange(1, 1);
    const forceEv = fireKey(area, ' ', { ctrlKey: true, code: 'Space' });
    expect(forceEv.defaultPrevented).toBe(true);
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

  it('keeps candidate history across multiple completed sentences (spell-check-like) and supports Ctrl+Space on high-confidence words', () => {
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

    // Pressing Ctrl+Space force-opens vertical candidate menu even on completed sentence 1!
    const forceEv = fireKey(area, ' ', { ctrlKey: true, code: 'Space' });
    expect(forceEv.defaultPrevented).toBe(true);
    expect(controller.getReselectBar().isVisible()).toBe(true);
    expect(controller.getReselectBar().getState().candidates.length).toBeGreaterThan(2);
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

      // Type bilingual homograph "name" -> uncertain, force-open Slot-Machine menu
      typeString(input, 'name');
      const initialVal = input.value;
      fireKey(input, ' ', { ctrlKey: true, code: 'Space' });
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

  it('does NOT dismiss open candidate menu on bare Control / Meta / Alt / Shift press', () => {
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'womf');
    fireKey(input, ' ', { ctrlKey: true, code: 'Space' });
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

    // Open Slot-Machine menu via Alt+Space (macOS-safe fallback)
    fireKey(input, ' ', { altKey: true, code: 'Space' });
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
});

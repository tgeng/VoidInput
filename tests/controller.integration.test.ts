// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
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

  it('supports 1% post-hoc reselection on single-line input (ArrowDown) and preserves bare ArrowDown on multiline textarea', () => {
    // 1. Single-line input: ArrowDown cycles candidate when caret rests inside uncertain token
    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'name');
    const clause = controller.getActiveClause();
    expect(clause).not.toBeNull();
    const initialVal = input.value;

    // Move caret inside the uncertain 'name' token
    input.setSelectionRange(1, 1);
    document.dispatchEvent(new Event('selectionchange'));
    expect(controller.getReselectBar().isVisible()).toBe(true);

    const downEv = fireKey(input, 'ArrowDown');
    expect(downEv.defaultPrevented).toBe(true);
    expect(input.value).not.toBe(initialVal);
    expect(clause!.segments[0].userLocked).toBe(true);

    // 2. Multiline textarea: bare ArrowDown is NEVER blocked; Alt+ArrowDown cycles candidate!
    const area = document.getElementById('multi-area') as HTMLTextAreaElement;
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(area, 'name');
    const initialAreaVal = area.value;
    area.setSelectionRange(1, 1);
    document.dispatchEvent(new Event('selectionchange'));
    expect(controller.getReselectBar().isVisible()).toBe(true);

    const bareDown = fireKey(area, 'ArrowDown');
    expect(bareDown.defaultPrevented).toBe(false);

    const altDown = fireKey(area, 'ArrowDown', { altKey: true });
    expect(altDown.defaultPrevented).toBe(true);
    expect(area.value).not.toBe(initialAreaVal);
  });
});

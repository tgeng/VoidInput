// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { VoidInputController } from '../src/content/controller';
import type { LexiconData } from '../src/shared/types';
import {
  MIXED_BACKSPACE_E2E_CASES,
  MIXED_E2E_CASES,
  type MixedCaseCategory,
} from './fixtures/mixed-e2e-cases';

const lexicon = lexiconJson as unknown as LexiconData;

function simulateKeyOnTextarea(ta: HTMLTextAreaElement, key: string): KeyboardEvent {
  const isUpper = key.length === 1 && key >= 'A' && key <= 'Z';
  const ev = new KeyboardEvent('keydown', {
    key,
    shiftKey: isUpper,
    bubbles: true,
    cancelable: true,
  });
  ta.dispatchEvent(ev);

  if (!ev.defaultPrevented) {
    const start = ta.selectionStart ?? ta.value.length;
    const end = ta.selectionEnd ?? start;
    if (key === 'Backspace') {
      if (start !== end) {
        ta.value = ta.value.slice(0, start) + ta.value.slice(end);
        ta.setSelectionRange(start, start);
      } else if (start > 0) {
        ta.value = ta.value.slice(0, start - 1) + ta.value.slice(end);
        ta.setSelectionRange(start - 1, start - 1);
      }
    } else if (key.length === 1) {
      ta.value = ta.value.slice(0, start) + key + ta.value.slice(end);
      ta.setSelectionRange(start + 1, start + 1);
    }
  }

  ta.dispatchEvent(
    new KeyboardEvent('keyup', {
      key,
      shiftKey: isUpper,
      bubbles: true,
      cancelable: true,
    })
  );
  return ev;
}

function simulateKeyOnContentEditable(ce: HTMLDivElement, key: string): KeyboardEvent {
  const isUpper = key.length === 1 && key >= 'A' && key <= 'Z';
  const ev = new KeyboardEvent('keydown', {
    key,
    shiftKey: isUpper,
    bubbles: true,
    cancelable: true,
  });
  ce.dispatchEvent(ev);

  if (!ev.defaultPrevented) {
    const sel = document.getSelection();
    if (key === 'Backspace') {
      const txt = ce.textContent ?? '';
      if (txt.length > 0) {
        ce.textContent = txt.slice(0, -1);
      }
    } else if (key.length === 1) {
      if (sel && sel.rangeCount > 0) {
        const range = sel.getRangeAt(0);
        range.deleteContents();
        const node = document.createTextNode(key);
        range.insertNode(node);
        range.setStartAfter(node);
        range.collapse(true);
        sel.removeAllRanges();
        sel.addRange(range);
      } else {
        ce.textContent = (ce.textContent ?? '') + key;
      }
    }
  }

  ce.dispatchEvent(
    new KeyboardEvent('keyup', {
      key,
      shiftKey: isUpper,
      bubbles: true,
      cancelable: true,
    })
  );
  return ev;
}

function typeKeysOnTextarea(ta: HTMLTextAreaElement, text: string): void {
  ta.value = '';
  ta.focus();
  ta.setSelectionRange(0, 0);
  ta.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
  for (const ch of text) {
    simulateKeyOnTextarea(ta, ch);
  }
}

function typeKeysOnContentEditable(ce: HTMLDivElement, text: string): void {
  ce.textContent = '';
  ce.focus();
  const sel = document.getSelection();
  if (sel) {
    const range = document.createRange();
    range.setStart(ce, 0);
    range.collapse(true);
    sel.removeAllRanges();
    sel.addRange(range);
  }
  ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
  for (const ch of text) {
    simulateKeyOnContentEditable(ce, ch);
  }
}

describe('Mixed Chinese-English & Xiaohe Keystroke End-to-End Integration Suite', () => {
  let controller: VoidInputController;
  let textarea: HTMLTextAreaElement;
  let contentEditable: HTMLDivElement;

  async function setupHarness(pageHeading = 'VoidInput Mixed Typing E2E Harness'): Promise<void> {
    if (controller) {
      controller.destroy();
    }
    document.body.innerHTML = `
      <main>
        <h1>${pageHeading}</h1>
        <textarea id="ta"></textarea>
        <div id="ce" contenteditable="true"></div>
      </main>
    `;
    textarea = document.getElementById('ta') as HTMLTextAreaElement;
    contentEditable = document.getElementById('ce') as HTMLDivElement;

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        rescoreDelayMs: 10,
      },
      idlePatchWindowMs: 5,
    });
    await controller.init();
  }

  beforeEach(async () => {
    await setupHarness();
  });

  afterEach(() => {
    controller.destroy();
    document.body.innerHTML = '';
  });

  it('passes all verified baseline mixed Chinese-English E2E cases with exact text and caret position', async () => {
    const passingCases = MIXED_E2E_CASES.filter((c) => c.baselinePassing);
    for (const tc of passingCases) {
      if (tc.pageHeading) {
        await setupHarness(tc.pageHeading);
      }
      typeKeysOnTextarea(textarea, tc.typed);
      await new Promise((r) => setTimeout(r, 40));

      expect(textarea.value, `[${tc.id}] typed=${JSON.stringify(tc.typed)}`).toBe(tc.expected);
      expect(textarea.selectionStart, `[${tc.id}] caret should stay at end`).toBe(
        textarea.value.length
      );
      if (tc.pageHeading) {
        await setupHarness();
      }
    }
  }, 30_000);

  it('handles interactive Backspace self-correction cleanly in mixed Chinese-English typing', async () => {
    const passingBs = MIXED_BACKSPACE_E2E_CASES.filter((c) => c.baselinePassing);
    for (const tc of passingBs) {
      textarea.value = '';
      textarea.focus();
      textarea.setSelectionRange(0, 0);
      textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      for (const token of tc.keys) {
        const key = token === '{Backspace}' ? 'Backspace' : token;
        simulateKeyOnTextarea(textarea, key);
      }
      await new Promise((r) => setTimeout(r, 40));

      expect(textarea.value, `[${tc.id}]`).toBe(tc.expected);
      expect(textarea.selectionStart, `[${tc.id}] caret`).toBe(textarea.value.length);
    }
  }, 15_000);

  it('maintains contenteditable parity on mixed Chinese-English sentences', async () => {
    const sampleMixed = MIXED_E2E_CASES.filter(
      (c) => c.baselinePassing && !c.pageHeading
    ).slice(0, 8);

    for (const tc of sampleMixed) {
      typeKeysOnContentEditable(contentEditable, tc.typed);
      await new Promise((r) => setTimeout(r, 40));
      expect(contentEditable.textContent, `[ce:${tc.id}]`).toBe(tc.expected);
    }
  }, 15_000);

  it('collects full mixed-typing benchmark telemetry across all 57 cases + 6 Backspace cases (EVAL_REPORT=1)', async () => {
    const byCategory = new Map<
      MixedCaseCategory,
      {
        total: number;
        passed: number;
        diffs: Array<{ id: string; typed: string; expected: string; actual: string }>;
      }
    >();

    let caretMismatches = 0;
    const caretMismatchIds: string[] = [];

    for (const tc of MIXED_E2E_CASES) {
      if (tc.pageHeading) {
        await setupHarness(tc.pageHeading);
      }
      typeKeysOnTextarea(textarea, tc.typed);
      await new Promise((r) => setTimeout(r, 40));

      const actual = textarea.value;
      if (textarea.selectionStart !== actual.length) {
        caretMismatches++;
        caretMismatchIds.push(`${tc.id} (caret=${textarea.selectionStart}, len=${actual.length}, text=${JSON.stringify(actual)})`);
      }

      let stats = byCategory.get(tc.category);
      if (!stats) {
        stats = { total: 0, passed: 0, diffs: [] };
        byCategory.set(tc.category, stats);
      }
      stats.total++;
      if (actual === tc.expected) {
        stats.passed++;
      } else {
        stats.diffs.push({ id: tc.id, typed: tc.typed, expected: tc.expected, actual });
      }
      if (tc.pageHeading) {
        await setupHarness();
      }
    }

    let bsPassed = 0;
    const bsDiffs: Array<{ id: string; expected: string; actual: string }> = [];
    for (const tc of MIXED_BACKSPACE_E2E_CASES) {
      textarea.value = '';
      textarea.focus();
      textarea.setSelectionRange(0, 0);
      textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      for (const token of tc.keys) {
        simulateKeyOnTextarea(textarea, token === '{Backspace}' ? 'Backspace' : token);
      }
      await new Promise((r) => setTimeout(r, 40));
      const actual = textarea.value;
      if (textarea.selectionStart !== actual.length) {
        caretMismatches++;
        caretMismatchIds.push(`${tc.id} (caret=${textarea.selectionStart}, len=${actual.length}, text=${JSON.stringify(actual)})`);
      }
      if (actual === tc.expected) {
        bsPassed++;
      } else {
        bsDiffs.push({ id: tc.id, expected: tc.expected, actual });
      }
    }

    const evalReport = (
      globalThis as unknown as { process?: { env?: Record<string, string | undefined> } }
    ).process?.env?.EVAL_REPORT;
    if (evalReport === '1') {
      let totalAll = 0;
      let passedAll = 0;
      console.log('\n========== VoidInput Mixed Chinese-English E2E Benchmark ==========');
      for (const [cat, st] of byCategory.entries()) {
        totalAll += st.total;
        passedAll += st.passed;
        console.log(
          `\n[${cat}] ${st.passed}/${st.total} exact (${Math.round((st.passed / st.total) * 100)}%)`
        );
        for (const d of st.diffs) {
          console.log(`  - ${d.id}: typed=${JSON.stringify(d.typed)}`);
          console.log(`      expected: ${JSON.stringify(d.expected)}`);
          console.log(`      actual:   ${JSON.stringify(d.actual)}`);
        }
      }
      console.log(
        `\n[mixed-backspace] ${bsPassed}/${MIXED_BACKSPACE_E2E_CASES.length} exact (${Math.round((bsPassed / MIXED_BACKSPACE_E2E_CASES.length) * 100)}%)`
      );
      for (const d of bsDiffs) {
        console.log(`  - ${d.id}: expected=${JSON.stringify(d.expected)} | actual=${JSON.stringify(d.actual)}`);
      }
      if (caretMismatchIds.length > 0) {
        console.log(`\n[caret-mismatches] ${caretMismatchIds.join('; ')}`);
      }
      console.log(
        `\nTOTAL: ${passedAll}/${totalAll} exact (${Math.round((passedAll / totalAll) * 100)}%), backspace: ${bsPassed}/${MIXED_BACKSPACE_E2E_CASES.length}, caret mismatches: ${caretMismatches}\n`
      );
    }

    // Caret integrity invariant must NEVER break on any mixed sentence
    expect(caretMismatchIds).toEqual([]);
  }, 30_000);
});

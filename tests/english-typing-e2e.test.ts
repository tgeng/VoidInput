// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { VoidInputController } from '../src/content/controller';
import type { LexiconData } from '../src/shared/types';
import {
  BACKSPACE_E2E_CASES,
  ENGLISH_E2E_CASES,
  type EnglishCaseCategory,
} from './fixtures/english-e2e-cases';

const lexicon = lexiconJson as unknown as LexiconData;
const CJK_RE = /[\u4e00-\u9fff]/;

function simulateKeyOnTextarea(ta: HTMLTextAreaElement, key: string): KeyboardEvent {
  const isUpper = key.length === 1 && key >= 'A' && key <= 'Z';
  const ev = new KeyboardEvent('keydown', {
    key,
    shiftKey: isUpper,
    bubbles: true,
    cancelable: true,
  });
  ta.dispatchEvent(ev);

  // If VoidInput did NOT intercept the key, apply native browser text editing behavior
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

describe('English & Typo Keystroke End-to-End Integration Suite', () => {
  let controller: VoidInputController;
  let textarea: HTMLTextAreaElement;
  let contentEditable: HTMLDivElement;

  beforeEach(async () => {
    document.body.innerHTML = `
      <main>
        <h1>VoidInput English Typing E2E Harness</h1>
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
  });

  afterEach(() => {
    controller.destroy();
    document.body.innerHTML = '';
  });

  it('passes all verified baseline English & typo E2E keystroke cases with exact text and caret position', async () => {
    const passingCases = ENGLISH_E2E_CASES.filter((c) => c.baselinePassing);
    expect(passingCases.length).toBeGreaterThanOrEqual(20);

    for (const tc of passingCases) {
      typeKeysOnTextarea(textarea, tc.typed);
      await new Promise((r) => setTimeout(r, 20));

      expect(textarea.value, `[${tc.id}] typed=${JSON.stringify(tc.typed)}`).toBe(tc.expected);
      expect(textarea.selectionStart, `[${tc.id}] caret should stay at end`).toBe(
        textarea.value.length
      );
    }
  }, 15_000);

  it('handles interactive Backspace self-correction and logs any mid-word Backspace anomalies', async () => {
    const diffs: Array<{ id: string; expected: string; actual: string }> = [];
    for (const tc of BACKSPACE_E2E_CASES) {
      textarea.value = '';
      textarea.focus();
      textarea.setSelectionRange(0, 0);
      textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      for (const token of tc.keys) {
        const key = token === '{Backspace}' ? 'Backspace' : token;
        simulateKeyOnTextarea(textarea, key);
      }
      await new Promise((r) => setTimeout(r, 20));

      expect(textarea.selectionStart, `[${tc.id}] caret`).toBe(textarea.value.length);
      if (textarea.value !== tc.expected) {
        diffs.push({ id: tc.id, expected: tc.expected, actual: textarea.value });
      }
    }

    const evalReport = (
      globalThis as unknown as { process?: { env?: Record<string, string | undefined> } }
    ).process?.env?.EVAL_REPORT;
    if (evalReport === '1') {
      console.log(
        `\n[backspace] ${BACKSPACE_E2E_CASES.length - diffs.length}/${BACKSPACE_E2E_CASES.length} exact`
      );
      for (const d of diffs) {
        console.log(`  - ${d.id}: expected=${JSON.stringify(d.expected)}, actual=${JSON.stringify(d.actual)}`);
      }
    }
  });

  it('maintains contenteditable parity on clean English sentences with zero scrambling', async () => {
    const sampleClean = ENGLISH_E2E_CASES.filter(
      (c) => c.category === 'clean' && c.baselinePassing
    ).slice(0, 6);

    for (const tc of sampleClean) {
      typeKeysOnContentEditable(contentEditable, tc.typed);
      await new Promise((r) => setTimeout(r, 20));
      expect(contentEditable.textContent, `[ce:${tc.id}]`).toBe(tc.expected);
    }
  });

  it('collects full benchmark telemetry across all 43 cases (caret integrity = 100%, optional report via EVAL_REPORT=1)', async () => {
    const byCategory = new Map<
      EnglishCaseCategory,
      { total: number; passed: number; chineseHijacks: number; diffs: Array<{ id: string; typed: string; expected: string; actual: string }> }
    >();

    let caretMismatches = 0;

    for (const tc of ENGLISH_E2E_CASES) {
      typeKeysOnTextarea(textarea, tc.typed);
      await new Promise((r) => setTimeout(r, 20));

      const actual = textarea.value;
      const caretOk = textarea.selectionStart === actual.length;
      if (!caretOk) caretMismatches++;

      let stats = byCategory.get(tc.category);
      if (!stats) {
        stats = { total: 0, passed: 0, chineseHijacks: 0, diffs: [] };
        byCategory.set(tc.category, stats);
      }
      stats.total++;

      if (actual === tc.expected) {
        stats.passed++;
      } else {
        if (tc.category !== 'mixed-with-typos' && CJK_RE.test(actual)) {
          stats.chineseHijacks++;
        }
        stats.diffs.push({
          id: tc.id,
          typed: tc.typed,
          expected: tc.expected,
          actual,
        });
      }
    }

    // Hard invariant across EVERY case (even cases with typos or missing vocab): caret NEVER jumps or desyncs!
    expect(caretMismatches).toBe(0);

    const evalReport = (
      globalThis as unknown as { process?: { env?: Record<string, string | undefined> } }
    ).process?.env?.EVAL_REPORT;
    if (evalReport === '1') {
      let totalAll = 0;
      let passedAll = 0;
      let hijacksAll = 0;
      console.log('\n========== VoidInput English Keystroke E2E Benchmark ==========');
      for (const [cat, st] of byCategory.entries()) {
        totalAll += st.total;
        passedAll += st.passed;
        hijacksAll += st.chineseHijacks;
        console.log(
          `\n[${cat}] ${st.passed}/${st.total} exact (${Math.round((st.passed / st.total) * 100)}%) | Chinese hijacks: ${st.chineseHijacks}`
        );
        for (const d of st.diffs) {
          console.log(`  - ${d.id}: typed=${JSON.stringify(d.typed)}`);
          console.log(`      expected: ${JSON.stringify(d.expected)}`);
          console.log(`      actual:   ${JSON.stringify(d.actual)}`);
        }
      }
      console.log(
        `\nTOTAL: ${passedAll}/${totalAll} exact (${Math.round((passedAll / totalAll) * 100)}%), caret mismatches: ${caretMismatches}, Chinese hijacks on EN: ${hijacksAll}\n`
      );
    }
  }, 20_000);
});

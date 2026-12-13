// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import {
  findUnclosedBracketPair,
  isInsideMarkdownCode,
  VoidInputController,
} from '../src/content/controller';
import type { LexiconData } from '../src/shared/types';

const lexicon = lexiconJson as unknown as LexiconData;

interface CodingCase {
  id: string;
  typed: string;
  expected: string;
}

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
    } else if (key === 'Enter') {
      ta.value = ta.value.slice(0, start) + '\n' + ta.value.slice(end);
      ta.setSelectionRange(start + 1, start + 1);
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

function typeKeysOnTextarea(ta: HTMLTextAreaElement, text: string): void {
  ta.value = '';
  ta.focus();
  ta.setSelectionRange(0, 0);
  ta.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
  for (const ch of text) {
    simulateKeyOnTextarea(ta, ch === '\n' ? 'Enter' : ch);
  }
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
    if (key.length === 1) {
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

describe('Markdown code-span & bracket-pair helper unit checks', () => {
  it('detects inline backtick spans and multi-line fenced code blocks accurately', () => {
    expect(isInsideMarkdownCode('')).toBe(false);
    expect(isInsideMarkdownCode('修改 `')).toBe(true);
    expect(isInsideMarkdownCode('修改 `name')).toBe(true);
    expect(isInsideMarkdownCode('修改 `name`')).toBe(false);
    expect(isInsideMarkdownCode('修改 `name` 和 `mode')).toBe(true);
    expect(isInsideMarkdownCode('修改 `name` 和 `mode`')).toBe(false);
    expect(isInsideMarkdownCode('```ts\nconst x = 1;')).toBe(true);
    expect(isInsideMarkdownCode('```ts\nconst x = 1;\n```')).toBe(false);
    expect(isInsideMarkdownCode('```ts\nconst x = 1;\n```\n你好')).toBe(false);
  });

  it('matches closing ) and > with their nearest unclosed opener', () => {
    expect(findUnclosedBracketPair('foo(bar', ')')).toBe('ascii');
    expect(findUnclosedBracketPair('调用 fn(中文', ')')).toBe('ascii');
    expect(findUnclosedBracketPair('你好（测试', ')')).toBe('zh');
    expect(findUnclosedBracketPair('你好（React', ')')).toBe('zh');
    expect(findUnclosedBracketPair('你好（a(b)', ')')).toBe('zh');
    expect(findUnclosedBracketPair('Array<string', '>')).toBe('ascii');
    expect(findUnclosedBracketPair('看《红楼梦', '>')).toBe('zh');
    expect(findUnclosedBracketPair('plain text', ')')).toBeNull();
    expect(findUnclosedBracketPair('x < 10', '>')).toBeNull();
    expect(findUnclosedBracketPair('当 x < 10 时', '>')).toBeNull();
    expect(findUnclosedBracketPair('Array<T> && x < 10', '>')).toBeNull();
  });
});

describe('Numbers, Decimals, Brackets, Backticks & Coding E2E Suite', () => {
  let controller: VoidInputController;
  let textarea: HTMLTextAreaElement;
  let contentEditable: HTMLDivElement;

  beforeEach(async () => {
    document.body.innerHTML = `
      <main>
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
        autoPunctuation: true,
        autoSpaceCjkLatin: true,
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

  const NUMBER_AND_DECIMAL_CASES: CodingCase[] = [
    { id: 'num-01', typed: '3.14', expected: '3.14' },
    { id: 'num-02', typed: '0.55', expected: '0.55' },
    { id: 'num-03', typed: '192.168.1.1', expected: '192.168.1.1' },
    { id: 'num-04', typed: '127.0.0.1:8765', expected: '127.0.0.1:8765' },
    { id: 'num-05', typed: '10:30', expected: '10:30' },
    { id: 'num-06', typed: '1,000.50', expected: '1,000.50' },
    { id: 'num-07', typed: 'v0.2.4', expected: 'v0.2.4' },
    {
      id: 'num-08',
      typed: 'bjbf 0.2.4',
      expected: '版本 0.2.4',
    },
    {
      id: 'num-09',
      typed: 'womdle 3.14 gsjb',
      expected: '我买了 3.14 公斤',
    },
    {
      id: 'num-10',
      typed: 'jbtm 10:30 kdhv,bpwhji.',
      expected: '今天 10:30 开会，别忘记。',
    },
    {
      id: 'num-11',
      typed: 'womfzd v0.2.4 bjbfba 3.14 xqfule.',
      expected: '我们在 v0.2.4 版本把 3.14 修复了。',
    },
  ];

  const BRACKET_AND_PAIRING_CASES: CodingCase[] = [
    {
      id: 'brk-01',
      typed: 'dnys foo(name, code)',
      expected: '调用 foo(name, code)',
    },
    {
      id: 'brk-02',
      typed: 'fjhv Array<string> he Map<string, code>',
      expected: '返回 Array<string> 和 Map<string, code>',
    },
    {
      id: 'brk-03',
      typed: 'duqu arr[0] he obj[line]',
      expected: '读取 arr[0] 和 obj[line]',
    },
    {
      id: 'brk-04',
      typed: 'pwvi { mode: "dark", port: 8765 }',
      expected: '配置 { mode: "dark", port: 8765 }',
    },
    {
      id: 'brk-05',
      typed: 'dakd http://127.0.0.1:8765/health',
      expected: '打开 http://127.0.0.1:8765/health',
    },
    {
      id: 'brk-06',
      typed: 'pjdr count >= 10 && x < 20',
      expected: '判断 count >= 10 && x < 20',
    },
    {
      id: 'brk-07',
      typed: 'nihc(ceui)',
      expected: '你好（测试）',
    },
    {
      id: 'brk-08',
      typed: 'nihc(React)',
      expected: '你好（React）',
    },
    {
      id: 'brk-09',
      typed: 'kj<hslzmg>',
      expected: '看《红楼梦》',
    },
    {
      id: 'brk-10',
      typed: 'dnys fn(vswf)',
      expected: '调用 fn(中文)',
    },
  ];

  const BACKTICK_AND_CODE_CASES: CodingCase[] = [
    {
      id: 'bt-01',
      typed: 'xqgd `name` he `mode` zidr',
      expected: '修改 `name` 和 `mode` 字段',
    },
    {
      id: 'bt-02',
      typed: 'yyxk `npm run build` rjhzjmia `src/core/decoder.ts`',
      expected: '运行 `npm run build` 然后检查 `src/core/decoder.ts`',
    },
    {
      id: 'bt-03',
      typed: 'ys `Array<number>` he `foo(a, b)` ceui',
      expected: '用 `Array<number>` 和 `foo(a, b)` 测试',
    },
    {
      id: 'bt-04',
      typed: 'ba `let x = 3.14;` gdig `const x = 2.71;`',
      expected: '把 `let x = 3.14;` 改成 `const x = 2.71;`',
    },
    {
      id: 'bt-05',
      typed:
        'kjvedrddma:\n```ts\nconst name = 3.14;\nfunction check(line: number): boolean { return line < 10; }\n```\nmkbdlema?',
      expected:
        '看这段代码：\n```ts\nconst name = 3.14;\nfunction check(line: number): boolean { return line < 10; }\n```\n明白了吗？',
    },
    {
      id: 'code-expr-01',
      typed: 'const sum = (a: number, b: number) => a + b;',
      expected: 'const sum = (a: number, b: number) => a + b;',
    },
    {
      id: 'code-expr-02',
      typed: '<div className="box"><span>hello</span></div>',
      expected: '<div className="box"><span>hello</span></div>',
    },
    {
      id: 'code-expr-03',
      typed: 'python3 scripts/openjev-server.py --preset qwen2.5-0.5b --port 8765',
      expected: 'python3 scripts/openjev-server.py --preset qwen2.5-0.5b --port 8765',
    },
    {
      id: 'code-expr-04',
      typed: '{"model": "qwen2.5-0.5b", "confidence": 0.95, "ok": true}',
      expected: '{"model": "qwen2.5-0.5b", "confidence": 0.95, "ok": true}',
    },
    {
      id: 'code-expr-05',
      typed: 'const re = /^[a-z0-9_.-]+$/i;',
      expected: 'const re = /^[a-z0-9_.-]+$/i;',
    },
    {
      id: 'code-expr-06',
      typed: "import { JointDecoder } from './decoder';",
      expected: "import { JointDecoder } from './decoder';",
    },
  ];

  it('keeps decimal points, IPs, ports, times, and formatted numbers strictly ASCII', async () => {
    for (const tc of NUMBER_AND_DECIMAL_CASES) {
      typeKeysOnTextarea(textarea, tc.typed);
      await new Promise((r) => setTimeout(r, 35));
      expect(textarea.value, `[${tc.id}] typed=${JSON.stringify(tc.typed)}`).toBe(tc.expected);
      expect(textarea.selectionStart, `[${tc.id}] caret`).toBe(textarea.value.length);
    }
  }, 20_000);

  it('handles coding brackets (), [], {}, <>, URLs, operators, and smart Chinese bracket pairing', async () => {
    for (const tc of BRACKET_AND_PAIRING_CASES) {
      typeKeysOnTextarea(textarea, tc.typed);
      await new Promise((r) => setTimeout(r, 35));
      expect(textarea.value, `[${tc.id}] typed=${JSON.stringify(tc.typed)}`).toBe(tc.expected);
      expect(textarea.selectionStart, `[${tc.id}] caret`).toBe(textarea.value.length);
    }
  }, 20_000);

  it('passes inline backticks, fenced Markdown code blocks, and pure coding expressions cleanly', async () => {
    for (const tc of BACKTICK_AND_CODE_CASES) {
      typeKeysOnTextarea(textarea, tc.typed);
      await new Promise((r) => setTimeout(r, 35));
      expect(textarea.value, `[${tc.id}] typed=${JSON.stringify(tc.typed)}`).toBe(tc.expected);
      expect(textarea.selectionStart, `[${tc.id}] caret`).toBe(textarea.value.length);
    }
  }, 25_000);

  it('maintains contenteditable parity on decimals, brackets, and inline backticks', async () => {
    const samples: CodingCase[] = [
      NUMBER_AND_DECIMAL_CASES[0],
      NUMBER_AND_DECIMAL_CASES[7],
      BRACKET_AND_PAIRING_CASES[0],
      BRACKET_AND_PAIRING_CASES[6],
      BACKTICK_AND_CODE_CASES[0],
    ];
    for (const tc of samples) {
      typeKeysOnContentEditable(contentEditable, tc.typed);
      await new Promise((r) => setTimeout(r, 35));
      expect(contentEditable.textContent, `[ce:${tc.id}]`).toBe(tc.expected);
    }
  }, 15_000);

  it('Fixes C & E E2E: breaks dot ASCII glue on Chinese after identifiers, localizes prose commas after EN/units, and protects glued/Xiaohe hotwords', async () => {
    document.body.innerHTML = `
      <main>
        <p>Use <code>openjev-server</code> and <code>antvge</code> with <code>OpenJev</code>.</p>
        <textarea id="ta-hot"></textarea>
      </main>
    `;
    const hotTa = document.getElementById('ta-hot') as HTMLTextAreaElement;
    const hotCtrl = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        autoPunctuation: true,
        autoSpaceCjkLatin: true,
        rescoreDelayMs: 10,
      },
      idlePatchWindowMs: 5,
    });
    await hotCtrl.init();

    try {
      // Fix E.1: strongRelativeWin.xlniviqm -> breaks dot glue into Chinese while keeping self.lock ASCII
      typeKeysOnTextarea(hotTa, 'grdn strongRelativeWin.xlniviqm');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toMatch(/^关掉 strongRelativeWin\.[\u4e00-\u9fff]{4}$/);
      expect(hotTa.value).not.toContain('xlniviqm');

      typeKeysOnTextarea(hotTa, 'zd self.lock hzpd ');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('在 self.lock 后排 ');

      typeKeysOnTextarea(hotTa, 'zd self.lock hzpddv');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('在 self.lock 后排队');

      // Fix E.2: Prose comma after unit / English word in Chinese sentence converts to Chinese comma
      typeKeysOnTextarea(hotTa, 'tkdy 150ms,OpenJev kjdc');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('停顿 150ms，OpenJev 看到');

      typeKeysOnTextarea(hotTa, 'mwzo abort,hvzd');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('没做 abort，会在');

      // Fix C: lowercase openjev-server stays lowercase even with OpenJev hotword; lowercase antvge doesn't hijack
      typeKeysOnTextarea(hotTa, 'openjev-server zd');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('openjev-server 在');

      typeKeysOnTextarea(hotTa, 'zdbiruantvgebmig');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).not.toContain('antvge');

      // v0.3.9 Finding 1: comparison `<` and CJK inside ASCII `"` / `(` allow Chinese prose punctuation
      typeKeysOnTextarea(hotTa, 'dh x < 10 deuihz,womfuuiucowu.');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('当 x < 10 的时候，我们输出错误。');

      typeKeysOnTextarea(hotTa, 'tauo "nihc,uijp."');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('他说 "你好，世界。"');

      typeKeysOnTextarea(hotTa, 'ys (vswf,ceui)');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('用 (中文，测试)');

      // Pure-ASCII content inside (...), foo<...>, [...], {...}, "..." stays hard ASCII
      typeKeysOnTextarea(hotTa, 'foo(a, b) Array<string, number> arr[0, 1]');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('foo(a, b) Array<string, number> arr[0, 1]');

      typeKeysOnTextarea(hotTa, 'const s = "a, b."');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('const s = "a, b."');

      typeKeysOnTextarea(hotTa, 'tauo "a, b."');
      await new Promise((r) => setTimeout(r, 35));
      expect(hotTa.value).toBe('他说 "a, b."');
    } finally {
      hotCtrl.destroy();
    }
  }, 15_000);
});

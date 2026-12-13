// @vitest-environment jsdom
import { describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { normalizeSpanPatchItems, cleanOptionsForSlot } from '../src/ai/openjev';
import { rescoreHeuristically } from '../src/ai/heuristic-rescorer';
import { buildRescorePrompt, getAmbiguousSegments } from '../src/ai/prompt';
import { AndroidVoidInputEngine } from '../src/android/engine-entry';
import { VoidInputController, markSingleOptionSegmentsVerified } from '../src/content/controller';
import { JointDecoder } from '../src/core/decoder';
import { decodeClauseWithSpatialModel } from '../src/core/spatial-decoder';
import {
  SHUANGPIN_SCHEMES,
  SHUANGPIN_SCHEME_IDS,
  STANDARD_PINYIN_SYLLABLES,
  getShuangpinAdapter,
  type ShuangpinSchemeId,
} from '../src/core/shuangpin';
import { UserLexicon } from '../src/core/user-lexicon';
import { XIAOHE_TO_PINYIN_MAP } from '../src/core/xiaohe';
import { translateDemoPreset } from '../src/demo/demo';
import { TouchKeyboard, XIAOHE_KEY_HINTS } from '../src/demo/touch-keyboard';
import {
  CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE,
  DEFAULT_SETTINGS,
  getBilingualHomographForScheme,
  isCasingOnlyEnSegment,
} from '../src/shared/constants';
import type { DecodedSegment, LexiconData, RescoreRequest } from '../src/shared/types';
import { MIXED_E2E_CASES } from './fixtures/mixed-e2e-cases';

const lexicon = lexiconJson as unknown as LexiconData;

function fireKey(
  target: HTMLElement,
  key: string,
  opts: Partial<KeyboardEventInit> = {}
): KeyboardEvent {
  const isUpper = key.length === 1 && key >= 'A' && key <= 'Z';
  const shiftKey = opts.shiftKey ?? isUpper;
  const ev = new KeyboardEvent('keydown', {
    key,
    shiftKey,
    bubbles: true,
    cancelable: true,
    ...opts,
  });
  target.dispatchEvent(ev);
  if (!ev.defaultPrevented && (target instanceof HTMLTextAreaElement || target instanceof HTMLInputElement)) {
    const start = target.selectionStart ?? target.value.length;
    const end = target.selectionEnd ?? start;
    if (key === 'Backspace') {
      if (start !== end) {
        target.value = target.value.slice(0, start) + target.value.slice(end);
        target.setSelectionRange(start, start);
      } else if (start > 0) {
        target.value = target.value.slice(0, start - 1) + target.value.slice(end);
        target.setSelectionRange(start - 1, start - 1);
      }
    } else if (key === 'Enter') {
      target.value = target.value.slice(0, start) + '\n' + target.value.slice(end);
      target.setSelectionRange(start + 1, start + 1);
    } else if (key.length === 1) {
      target.value = target.value.slice(0, start) + key + target.value.slice(end);
      target.setSelectionRange(start + 1, start + 1);
    }
  }
  target.dispatchEvent(
    new KeyboardEvent('keyup', {
      key,
      shiftKey,
      bubbles: true,
      cancelable: true,
      ...opts,
    })
  );
  return ev;
}

function resetEditor(target: HTMLTextAreaElement): void {
  fireKey(target, 'Enter', { code: 'Enter' });
  target.value = '';
  target.setSelectionRange(0, 0);
  target.focus();
  target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
}

function typeText(target: HTMLElement, text: string): void {
  for (const ch of text) {
    if (ch === '\n') {
      fireKey(target, 'Enter', { code: 'Enter' });
      continue;
    }
    fireKey(target, ch, {
      code: ch === ';' ? 'Semicolon' : ch === ' ' ? 'Space' : undefined,
    });
  }
}

async function setupControllerHarness(scheme: ShuangpinSchemeId, bodyHtml = '<textarea id="ed"></textarea>'): Promise<{
  controller: VoidInputController;
  editor: HTMLTextAreaElement;
}> {
  document.body.innerHTML = bodyHtml;
  const editor = document.getElementById('ed') as HTMLTextAreaElement;
  const controller = new VoidInputController({
    doc: document,
    lexicon,
    settings: {
      pinyinScheme: scheme,
      defaultActive: true,
      rescoreDelayMs: 10,
    },
    idlePatchWindowMs: 5,
  });
  await controller.init();
  editor.focus();
  editor.setSelectionRange(0, 0);
  editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
  return { controller, editor };
}

describe('Multi-Shuangpin scheme architecture & compatibility (v0.5.0)', () => {
  describe('1. All 7 scheme keymap tables & bijective invariants', () => {
    it('maps all 411 Mandarin syllables cleanly with zero missing/ambiguous codes and exact canonical round-trips', () => {
      const canonicalXiaoheCodes = Object.keys(XIAOHE_TO_PINYIN_MAP).filter(
        (code) => !['aj', 'jv', 'qv', 'xv', 'yv'].includes(code)
      );

      for (const schemeId of SHUANGPIN_SCHEME_IDS) {
        const adapter = getShuangpinAdapter(schemeId);
        const expectedSemi = schemeId === 'microsoft' || schemeId === 'sogou' || schemeId === 'ziguang';
        expect(adapter.usesSemicolon).toBe(expectedSemi);
        expect(adapter.semicolonInitials.size).toBe(expectedSemi ? 11 : 0);

        const mappedCodes = new Map<string, string[]>();
        for (const syllable of STANDARD_PINYIN_SYLLABLES) {
          const code = adapter.pinyinToCode(syllable);
          expect(code, `[${schemeId}] missing code for ${syllable}`).toBeTruthy();
          expect(code!.length, `[${schemeId}] code length for ${syllable}`).toBe(2);
          expect(adapter.isValidPair(code!), `[${schemeId}] invalid pair ${code}`).toBe(true);
          expect(adapter.isCompleteSequence(code!), `[${schemeId}] incomplete ${code}`).toBe(true);

          const prev = mappedCodes.get(code!) ?? [];
          prev.push(syllable);
          mappedCodes.set(code!, prev);

          // Every generated code must round-trip cleanly through canonical Xiaohe
          const canon = adapter.toCanonicalPair(code!);
          expect(canon, `[${schemeId}] toCanonicalPair(${code})`).toBeTruthy();
          expect(adapter.fromCanonicalPair(canon!), `[${schemeId}] fromCanonicalPair(${canon})`).toBe(code);
        }

        // Verify zero collisions among Mandarin syllables
        for (const [code, syls] of mappedCodes.entries()) {
          expect(syls.length, `[${schemeId}] code ${code} collided: ${syls.join(',')}`).toBe(1);
        }

        // Reverse check: every canonical Xiaohe primary code maps cleanly into this scheme and back
        for (const canonCode of canonicalXiaoheCodes) {
          const schemeCode = adapter.fromCanonicalPair(canonCode);
          expect(schemeCode, `[${schemeId}] missing mapping for canonical ${canonCode}`).toBeTruthy();
          const back = adapter.toCanonicalPair(schemeCode!);
          expect(back, `[${schemeId}] round-trip mismatch for ${canonCode} -> ${schemeCode}`).toBe(canonCode);
        }
      }
    });

    it('verifies scheme-specific zero-initial rules, ü mappings, aliases, and semicolon initial sets', () => {
      // Xiaohe: aj -> an alias + jv/qv/xv/yv -> ju/qu/xu/yu
      const xh = getShuangpinAdapter('xiaohe');
      expect(xh.toCanonicalPair('aj')).toBe('an');
      expect(xh.fromCanonicalPair('aj')).toBe('an');
      expect(xh.toCanonicalPair('jv')).toBe('ju');
      expect(xh.pinyinToCode('lv')).toBe('lv');
      expect(xh.pinyinToCode('lve')).toBe('lt');
      expect(xh.expandSingleKey(';')).toEqual([]);

      // ZRM: ai=l, ing=y, zero-initial aliases o*/a*/e*
      const zrm = getShuangpinAdapter('zrm');
      expect(zrm.pinyinListToCode(['ying', 'gai'])).toBe('yygl');
      expect(zrm.toCanonicalSequence('ojogob')).toBe('anegou');
      expect(zrm.fromCanonicalSequence('ykgd')).toBe('yygl');

      // Microsoft & Sogou: ing=;, ly=lü, lt/lv=lüe, zero-initial o*
      for (const s of ['microsoft', 'sogou'] as const) {
        const ms = getShuangpinAdapter(s);
        expect(ms.usesSemicolon).toBe(true);
        expect([...ms.semicolonInitials].sort().join('')).toBe('bdjlmnpqtxy');
        expect(ms.pinyinToCode('lv')).toBe('ly');
        expect(ms.pinyinToCode('nv')).toBe('ny');
        expect(ms.pinyinToCode('lve')).toBe('lt');
        expect(ms.toCanonicalPair('ly')).toBe('lv');
        expect(ms.toCanonicalPair('lv')).toBe('lt');
        expect(ms.pinyinListToCode(['ying', 'gai'])).toBe('y;gl');
        expect(ms.pinyinListToCode(['er', 'qie'])).toBe('orqx');
        expect(ms.toCanonicalSequence('y;gl')).toBe('ykgd');
        expect(ms.expandSingleKey(';')).toEqual(
          ['b;', 'p;', 'm;', 'd;', 't;', 'n;', 'l;', 'j;', 'q;', 'x;', 'y;']
        );
      }

      // 智能ABC: zh=a, ch=e, sh=v
      const abc = getShuangpinAdapter('abc');
      expect(abc.pinyinListToCode(['shi'])).toBe('vi');
      expect(abc.pinyinListToCode(['ying', 'gai'])).toBe('yygl');
      expect(abc.pinyinListToCode(['er', 'qie'])).toBe('orqx');
      expect(abc.toCanonicalSequence('vi')).toBe('ui');

      // 紫光: zh=u, ch=a, sh=i, ing=;
      const zg = getShuangpinAdapter('ziguang');
      expect(zg.usesSemicolon).toBe(true);
      expect(zg.pinyinListToCode(['ying', 'gai'])).toBe('y;gp');
      expect(zg.pinyinListToCode(['er', 'qie'])).toBe('ojqd');
      expect(zg.pinyinListToCode(['zhi', 'shi'])).toBe('uiii');

      // 拼音加加: zh=v, ch=u, sh=i, zero-initial o/a/e aliases
      const jj = getShuangpinAdapter('jiajia');
      expect(jj.pinyinListToCode(['ying', 'gai'])).toBe('yqgs');
      expect(jj.pinyinListToCode(['er', 'qie'])).toBe('oqqm');
      expect(jj.toCanonicalSequence('aqqm')).toBe('erqp');
      expect(jj.toCanonicalSequence('eqqm')).toBe('erqp');
      expect(jj.toCanonicalSequence('ar')).toBe('en');
    });
  });

  describe('2. Cross-scheme Layer 1 decoding parity (representative E2E cases)', () => {
    const SELECTED_IDS = new Set([
      'daily-01',
      'daily-02',
      'daily-03',
      'daily-04',
      'daily-05',
      'daily-07',
      'daily-12',
      'daily-14',
      'homo-01',
      'homo-06',
      'homo-10',
      'code-01',
      'code-03',
    ]);
    const ENGLISH_WORDS = new Set([
      'review',
      'pr',
      'push',
      'main',
      'issue',
      'comment',
      'react',
      'typescript',
      'timeout',
      'local',
      'test',
      'deploy',
      'sync',
      'roadmap',
      'ai',
      'src',
      'core',
      'decoder',
      'ts',
      'useeffect',
      'usestate',
    ]);
    const cases = MIXED_E2E_CASES.filter((c) => SELECTED_IDS.has(c.id));

    it('produces identical decoded mixed Chinese/English output across all 7 schemes in VoidInputController', async () => {
      for (const schemeId of SHUANGPIN_SCHEME_IDS) {
        const adapter = getShuangpinAdapter(schemeId);
        const { controller, editor } = await setupControllerHarness(schemeId);
        try {
          for (const tc of cases) {
            const translatedTyped = adapter.translateFromXiaoheText(tc.typed, {
              englishSet: ENGLISH_WORDS,
            });
            resetEditor(editor);
            typeText(editor, translatedTyped);
            await new Promise((r) => setTimeout(r, 25));

            expect(
              editor.value,
              `[${schemeId}][${tc.id}] typed=${JSON.stringify(translatedTyped)}`
            ).toBe(tc.expected);
          }
        } finally {
          controller.destroy();
        }
      }
    }, 60_000);
  });

  describe('3. Microsoft / Sogou / Ziguang `; = ing`, bilingual 2-letter shield, and code semicolon safety', () => {
    it('decodes Chinese `; = ing` phrases and <1s Backspace splits back to ghost key', async () => {
      const topYkChar = lexicon.chars['yk']?.[0]?.[0] ?? '应';

      for (const scheme of ['microsoft', 'sogou'] as const) {
        const { controller, editor } = await setupControllerHarness(scheme);
        try {
          typeText(editor, 'y;gl');
          expect(editor.value).toBe('应该');

          resetEditor(editor);
          typeText(editor, 'b;q; ');
          expect(editor.value).toBe('病情 ');

          resetEditor(editor);
          typeText(editor, 'm;tmq;kdorqxorts');
          expect(editor.value).toBe('明天情况而且儿童');

          // Standalone `orts` (`儿童`) and `orzi` (`儿子`) under `;`-schemes
          const msDec = new JointDecoder(lexicon, undefined, { pinyinScheme: scheme });
          expect(msDec.decodeClause([{ kind: 'word', raw: 'orts' }])[0]?.text).toBe('儿童');
          expect(msDec.decodeClause([{ kind: 'word', raw: 'orzi' }])[0]?.text).toBe('儿子');

          // Backspace <1s after typing `y;` deletes `;` and restores ghostKey `'y'`
          resetEditor(editor);
          typeText(editor, 'y;');
          expect(editor.value).toBe(topYkChar);
          fireKey(editor, 'Backspace', { code: 'Backspace' });
          expect(editor.value).toBe('');
          expect(controller.getActiveClause()?.ghostKey).toBe('y');
          fireKey(editor, ';', { code: 'Semicolon' });
          expect(editor.value).toBe(topYkChar);
          // Also verify mid-Chinese `;` after Space (`我们用 TypeScript 应该`) vs EN code after Chinese (`中文 return x;`)
          if (scheme === 'microsoft' || scheme === 'sogou') {
            resetEditor(editor);
            typeText(editor, 'womfys TypeScript y;gl');
            expect(editor.value).toBe('我们用 TypeScript 应该');

            resetEditor(editor);
            typeText(editor, 'womf\nreturn x;');
            expect(editor.value).toBe('我们\nreturn x;');

            // Even inline after Chinese, `return x;` does NOT turn `x;` into `行`
            resetEditor(editor);
            typeText(editor, 'womf return x;');
            expect(editor.value).not.toContain('行');
            expect(editor.value).toContain('return x');
          }
        } finally {
          controller.destroy();
        }
      }

      // Ziguang `; = ing`
      const zgHarness = await setupControllerHarness('ziguang');
      try {
        typeText(zgHarness.editor, 'y;gp m;tf q;kg ojqd');
        expect(zgHarness.editor.value).toBe('应该 明天 情况 而且');
      } finally {
        zgHarness.controller.destroy();
      }
    });

    it('never treats code or English statement semicolons as Shuangpin `ing`', async () => {
      const codeSnippets = [
        'return x;',
        'int n;',
        'for (int i = 0; i < n; i++)',
        'index;',
        'print;',
        '`x;`',
        'foo(x;)',
      ];
      for (const scheme of ['microsoft', 'sogou', 'ziguang'] as const) {
        const { controller, editor } = await setupControllerHarness(scheme);
        try {
          for (const snippet of codeSnippets) {
            resetEditor(editor);
            typeText(editor, snippet);
            expect(editor.value, `[${scheme}] snippet=${snippet}`).toBe(snippet);
          }
        } finally {
          controller.destroy();
        }
      }
    });

    it('keeps `A or B`, `one of the`, `ok`, `oh` in English under Microsoft & Sogou while `orqx` decodes as 而且', async () => {
      for (const scheme of ['microsoft', 'sogou'] as const) {
        const { controller, editor } = await setupControllerHarness(scheme);
        try {
          for (const enCase of ['A or B', 'one of the', 'ok', 'oh']) {
            resetEditor(editor);
            typeText(editor, enCase);
            expect(editor.value, `[${scheme}] ${enCase}`).toBe(enCase);
          }

          resetEditor(editor);
          typeText(editor, 'orqx');
          expect(editor.value).toBe('而且');
        } finally {
          controller.destroy();
        }
      }
    });

    it('normalizes `;`-containing 4-char OpenJev span items only when `usesSemicolon` is true', () => {
      const item = [{ raw: 'y;xl', text: '影写', isDictPhrase: false }];
      expect(normalizeSpanPatchItems(item, false)).toEqual(item);
      expect(normalizeSpanPatchItems(item, true)).toEqual([
        { raw: 'y;', text: '影' },
        { raw: 'xl', text: '写' },
      ]);
      expect(normalizeSpanPatchItems([{ raw: 'ykxp', text: '影写', isDictPhrase: false }], false)).toEqual([
        { raw: 'yk', text: '影' },
        { raw: 'xp', text: '写' },
      ]);
    });
  });

  describe('4. Cross-scheme UserLexicon portability & collision isolation', () => {
    it('learns Chinese words under Xiaohe and recalls them seamlessly in ZRM, Microsoft, ABC, Ziguang, and Jiajia', () => {
      const userLex = new UserLexicon();
      const decoder = new JointDecoder(lexicon, userLex, { pinyinScheme: 'xiaohe' });

      // Teach non-default disambiguation `'ceui' -> '策士'` (instead of `'测试'`) under Xiaohe
      decoder.recordUserSelection('ceui', '策士');
      decoder.recordUserSelection('ceui', '策士');
      expect(decoder.decodeClause([{ kind: 'word', raw: 'ceui' }])[0]?.text).toBe('策士');

      // Reload persisted canonical JSON into a fresh UserLexicon & switch to every scheme
      const reloaded = new UserLexicon(JSON.parse(JSON.stringify(userLex.exportData())));
      const schemeCodes: Array<[ShuangpinSchemeId, string]> = [
        ['zrm', 'ceui'],
        ['microsoft', 'ceui'],
        ['sogou', 'ceui'],
        ['abc', 'cevi'],
        ['ziguang', 'ceii'],
        ['jiajia', 'ceii'],
      ];
      for (const [scheme, code] of schemeCodes) {
        const expectedCode = getShuangpinAdapter(scheme).pinyinListToCode(['ce', 'shi'])!;
        expect(code).toBe(expectedCode);
        const d2 = new JointDecoder(lexicon, reloaded, { pinyinScheme: scheme });
        expect(d2.decodeClause([{ kind: 'word', raw: code }])[0]?.text, `[${scheme}] ${code}`).toBe(
          '策士'
        );
      }
    }, 15_000);

    it('isolates cross-scheme 2-char CJK key collisions and preserves English casing keys verbatim', () => {
      const userLex = new UserLexicon();
      const decoder = new JointDecoder(lexicon, userLex, { pinyinScheme: 'xiaohe' });

      // In Xiaohe, `'ui'` = shi (`试`). In Ziguang, `'ui'` = zhi (`之`/`只`), while shi = `'ii'`.
      decoder.recordUserSelection('ui', '试');
      decoder.recordUserSelection('ui', '试');
      decoder.recordUserSelection('ui', 'UI');

      decoder.setPinyinScheme('ziguang');
      const ziguangUiSeg = decoder.decodeClause([{ kind: 'word', raw: 'ui' }])[0];
      expect(ziguangUiSeg?.text).not.toBe('试');

      const ziguangIiSeg = decoder.decodeClause([{ kind: 'word', raw: 'ii' }])[0];
      expect(ziguangIiSeg?.alternatives).toContain('试');
    });
  });

  describe('5. One-drop recovery across non-Xiaohe schemes + OOV English safety', () => {
    it('recovers 1 dropped key in ZRM, Microsoft (including `;` syllables), and Jiajia while preserving OOV English', async () => {
      // ZRM: `'我们应该'` = `'womfyygl'`, drop `'f'` -> `'womyygl'`
      const zrmDecoder = new JointDecoder(lexicon, undefined, { pinyinScheme: 'zrm' });
      expect(
        zrmDecoder.decodeClause([{ kind: 'word', raw: 'womyygl' }], { finalizeTrailing: true })
          .map((s) => s.text)
          .join('')
      ).toBe('我们应该');

      // Microsoft: `'我们应该'` = `'womfy;gl'`, drop `'f'` -> `'womy;gl'` (uses `;` in suffix)
      // and drop `'y'` -> `'womf;gl'` (expands single `;` key!)
      const msDecoder = new JointDecoder(lexicon, undefined, { pinyinScheme: 'microsoft' });
      expect(
        msDecoder.decodeClause([{ kind: 'word', raw: 'womy;gl' }], { finalizeTrailing: true })
          .map((s) => s.text)
          .join('')
      ).toBe('我们应该');
      expect(
        msDecoder.decodeClause([{ kind: 'word', raw: 'womf;gl' }], { finalizeTrailing: true })
          .map((s) => s.text)
          .join('')
      ).toBe('我们应该');

      // Jiajia: `'我们应该'` = `'womryqgs'`, drop `'r'` -> `'womyqgs'`
      const jjDecoder = new JointDecoder(lexicon, undefined, { pinyinScheme: 'jiajia' });
      expect(
        jjDecoder.decodeClause([{ kind: 'word', raw: 'womyqgs' }], { finalizeTrailing: true })
          .map((s) => s.text)
          .join('')
      ).toBe('我们应该');

      // OOV English tokens must never trigger false 1-drop Chinese across non-Xiaohe schemes
      for (const scheme of ['zrm', 'microsoft', 'abc', 'ziguang', 'jiajia'] as const) {
        const { controller, editor } = await setupControllerHarness(scheme);
        try {
          for (const enWord of ['datatypes', 'langgraph', 'codepaths']) {
            resetEditor(editor);
            typeText(editor, `${enWord} `);
            expect(editor.value, `[${scheme}] ${enWord}`).toBe(`${enWord} `);
          }
        } finally {
          controller.destroy();
        }
      }
    }, 20_000);
  });

  describe('6. TouchKeyboard, AndroidVoidInputEngine, and Demo preset translation', () => {
    it('renders scheme-specific key hints and conditional `;` (`ing`) key on TouchKeyboard', () => {
      const container = document.createElement('div');
      const ta = document.createElement('textarea');
      document.body.append(container, ta);

      expect(XIAOHE_KEY_HINTS.k).toBe('ing');
      const kbd = new TouchKeyboard({
        container,
        scheme: 'xiaohe',
        getTarget: () => ta,
      });

      expect(container.querySelector('[data-key=";"]')).toBeNull();
      expect(container.querySelector('.vi-kbd-row-offset')).not.toBeNull();

      kbd.setScheme('microsoft');
      const semiBtn = container.querySelector<HTMLButtonElement>('[data-key=";"]');
      expect(semiBtn).not.toBeNull();
      expect(semiBtn!.querySelector('.vi-kbd-hint')?.textContent).toBe('ing');
      expect(container.querySelector('.vi-kbd-row-10')).not.toBeNull();
      expect(container.querySelector('[data-action="toggle-hints"]')?.textContent).toBe('显示微软助记');

      const dispatched: Array<{ key: string; code: string; shiftKey: boolean }> = [];
      ta.addEventListener('keydown', (e) => {
        dispatched.push({ key: e.key, code: e.code, shiftKey: e.shiftKey });
      });
      semiBtn!.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true }));
      expect(dispatched).toEqual([{ key: ';', code: 'Semicolon', shiftKey: false }]);

      kbd.setScheme('xiaohe');
      expect(container.querySelector('[data-key=";"]')).toBeNull();
      expect(container.querySelector('[data-action="toggle-hints"]')?.textContent).toBe('显示小鹤助记');
      kbd.destroy();
      container.remove();
      ta.remove();
    });

    it('supports scheme switching & semicolon disambiguation in AndroidVoidInputEngine', () => {
      const engine = new AndroidVoidInputEngine();
      engine.init(lexicon, undefined, { inputScheme: 'microsoft' });

      let snap = engine.onLetter('y');
      expect(snap.ghostKey).toBe('y');
      snap = engine.onPunctuation(';');
      expect(snap.handled).toBe(true);
      for (const ch of 'gl') {
        snap = engine.onLetter(ch);
      }
      expect(snap.composingText).toBe('应该');
      engine.commit();

      for (const ch of 'return') {
        engine.onLetter(ch);
      }
      engine.onSpace();
      engine.onLetter('x');
      const codeSemi = engine.onPunctuation(';');
      expect(codeSemi.handled).toBe(true);
      expect(codeSemi.commitText).toBe('return x;');

      const idleSemi = engine.onPunctuation(';', 'int x');
      expect(idleSemi.handled).toBe(false);
    });

    it('translates Demo preset chips accurately across all 7 schemes', async () => {
      for (const scheme of SHUANGPIN_SCHEME_IDS) {
        const reactTranslated = translateDemoPreset(
          'womfysreactisgzlevggeui',
          'womf ys React isgz le vg ge UI',
          scheme
        );
        expect(reactTranslated.raw.toLowerCase()).toContain('react');
        expect(reactTranslated.raw.toLowerCase()).toContain('ui');
        expect(reactTranslated.spaced).toContain('React');
        expect(reactTranslated.spaced).toContain('UI');

        const baTranslated = translateDemoPreset(
          'bauserdenamegdyixx',
          'ba user de name gd yixx',
          scheme
        );
        expect(baTranslated.raw).toContain('user');
        expect(baTranslated.raw).toContain('name');
        const baSpacedMixed = getShuangpinAdapter(scheme).translateFromXiaoheText(
          'ba user de name gdyixx',
          { englishSet: new Set(['user', 'name']) }
        );
        const { controller, editor } = await setupControllerHarness(scheme);
        try {
          typeText(editor, baSpacedMixed);
          await new Promise((r) => setTimeout(r, 25));
          expect(editor.value, `[${scheme}] ${baSpacedMixed}`).toBe('把 user 的 name 改一下');
        } finally {
          controller.destroy();
        }

        const tsTranslated = translateDemoPreset(
          'womfysTypeScriptxpleddma',
          'womf ys TypeScript xp le ddma',
          scheme
        );
        expect(tsTranslated.raw).toContain('TypeScript');
      }

      const msPreset = translateDemoPreset(
        'womfysreactisgzlevggeui',
        'womf ys React isgz le vg ge UI',
        'microsoft'
      );
      expect(msPreset.spaced).toBe('womf ys React isgb le vg ge UI');
      expect(msPreset.raw).toBe('womfysreactisgblevggeui');
      expect(SHUANGPIN_SCHEMES.microsoft.name).toBe('微软双拼');
    }, 30_000);
  });

  describe('7. Goldfish R1 review regression suite ([G1]-[G7] + [G8]-[G9])', () => {
    it('[G1] unblocks everyday Chinese `; = ing` phrases (yid;, mom;qimc, fry;, etc.) while protecting code & uppercase `X;` in Web & Android', async () => {
      const msSogouPhrases: Array<[string, string]> = [
        ['yid;', '一定'],
        ['jwt;', '家庭'],
        ['gem;', '革命'],
        ['hep;', '和平'],
        ['fax;', '发行'],
        ['req;', '热情'],
        ['day;', '答应'],
        ['fat;', '法庭'],
        ['pip;', '批评'],
        ['but;', '不停'],
        ['mom;qimc', '莫名其妙'],
      ];
      const literalSemicolons = [
        'index;',
        'print;',
        'const;',
        'return;',
        'break;',
        'class;',
        'return x;',
        'X;',
      ];

      for (const scheme of ['microsoft', 'sogou'] as const) {
        const { controller, editor } = await setupControllerHarness(scheme);
        try {
          for (const [typed, expected] of msSogouPhrases) {
            resetEditor(editor);
            typeText(editor, typed);
            expect(editor.value, `[${scheme}] ${typed}`).toBe(expected);
          }
          for (const codeCase of literalSemicolons) {
            resetEditor(editor);
            typeText(editor, codeCase);
            expect(editor.value, `[${scheme}] ${codeCase}`).toBe(codeCase);
          }
          resetEditor(editor);
          typeText(editor, 'womf return x;');
          expect(editor.value, `[${scheme}] womf return x;`).not.toContain('行');
          expect(editor.value, `[${scheme}] womf return x;`).toContain('return x');
        } finally {
          controller.destroy();
        }
      }

      // Ziguang `fry;` -> `反应`, `yid;` -> `一定`, `mom;qimb` -> `莫名其妙`, literal code & `X;`
      const zgHarness = await setupControllerHarness('ziguang');
      try {
        for (const [typed, expected] of [
          ['fry;', '反应'],
          ['yid;', '一定'],
          ['gem;', '革命'],
          ['hep;', '和平'],
          ['but;', '不停'],
          ['mom;qimb', '莫名其妙'],
        ] as const) {
          resetEditor(zgHarness.editor);
          typeText(zgHarness.editor, typed);
          expect(zgHarness.editor.value, `[ziguang] ${typed}`).toBe(expected);
        }
        for (const codeCase of literalSemicolons) {
          resetEditor(zgHarness.editor);
          typeText(zgHarness.editor, codeCase);
          expect(zgHarness.editor.value, `[ziguang] ${codeCase}`).toBe(codeCase);
        }
        resetEditor(zgHarness.editor);
        typeText(zgHarness.editor, 'womf return x;');
        expect(zgHarness.editor.value, '[ziguang] womf return x;').not.toContain('行');
        expect(zgHarness.editor.value, '[ziguang] womf return x;').toContain('return x');
      } finally {
        zgHarness.controller.destroy();
      }

      // AndroidVoidInputEngine parity
      const typeAndroid = (engine: AndroidVoidInputEngine, s: string): string => {
        let committed = '';
        for (const ch of s) {
          const snap =
            ch === ' '
              ? engine.onSpace()
              : ch === ';'
                ? engine.onPunctuation(';')
                : engine.onLetter(ch);
          if (snap.commitText) committed += snap.commitText;
        }
        const finalSnap = engine.commit();
        return committed + (finalSnap.commitText ?? '');
      };

      for (const scheme of ['microsoft', 'sogou'] as const) {
        const eng = new AndroidVoidInputEngine();
        eng.init(lexicon, undefined, { inputScheme: scheme });
        for (const [typed, expected] of msSogouPhrases) {
          eng.reset();
          expect(typeAndroid(eng, typed), `[Android ${scheme}] ${typed}`).toBe(expected);
        }
        for (const codeCase of literalSemicolons) {
          eng.reset();
          expect(typeAndroid(eng, codeCase), `[Android ${scheme}] ${codeCase}`).toBe(codeCase);
        }
        eng.reset();
        const womfRet = typeAndroid(eng, 'womf return x;');
        expect(womfRet, `[Android ${scheme}] womf return x;`).not.toContain('行');
        expect(womfRet, `[Android ${scheme}] womf return x;`).toContain('return x');
      }

      // Android `!ghostKey` path when 2-letter prefix decoded as `'en'` (`he` -> `hep;` -> `'和平'`)
      const msHeEng = new AndroidVoidInputEngine();
      msHeEng.init(lexicon, undefined, { inputScheme: 'microsoft' });
      expect(typeAndroid(msHeEng, 'hep;')).toBe('和平');

      const zgEng = new AndroidVoidInputEngine();
      zgEng.init(lexicon, undefined, { inputScheme: 'ziguang' });
      expect(typeAndroid(zgEng, 'fry;')).toBe('反应');
      zgEng.reset();
      expect(typeAndroid(zgEng, 'yid;')).toBe('一定');
      zgEng.reset();
      const zgWomfRet = typeAndroid(zgEng, 'womf return x;');
      expect(zgWomfRet).not.toContain('行');
      expect(zgWomfRet).toContain('return x');
      zgEng.reset();
      expect(typeAndroid(zgEng, 'X;')).toBe('X;');
    }, 20_000);

    it('[G2] translates and decodes ALL 4 Demo presets accurately across all 7 schemes', async () => {
      const presets = [
        {
          id: '#1',
          raw: 'womfysreactisgzlevggeui',
          spaced: 'womf ys React isgz le vg ge UI',
          expected: '我们用 React 重构了整个 UI',
        },
        {
          id: '#2',
          raw: 'bauserdenamegdyixx',
          spaced: 'ba user de name gd yixx',
          expected: '把 user 的 name 改一下',
        },
        {
          id: '#3',
          raw: 'daanuicode',
          spaced: 'da an ui code',
          expected: '答案是错的',
        },
        {
          id: '#4',
          raw: 'womfysTypeScriptxpleddma',
          spaced: 'womf ys TypeScript xp le ddma',
          expected: '我们用 TypeScript 写了代码',
        },
      ];

      expect(translateDemoPreset('daanuicode', 'da an ui code', 'abc').raw).toBe('daojvicode');
      expect(translateDemoPreset('daanuicode', 'da an ui code', 'ziguang').raw).toBe('daoriicode');
      expect(translateDemoPreset('daanuicode', 'da an ui code', 'jiajia').raw).toBe('daofiicode');

      for (const scheme of SHUANGPIN_SCHEME_IDS) {
        const { controller, editor } = await setupControllerHarness(scheme);
        try {
          for (const preset of presets) {
            const translated = translateDemoPreset(preset.raw, preset.spaced, scheme);
            resetEditor(editor);
            typeText(editor, translated.raw);
            await new Promise((r) => setTimeout(r, 30));
            expect(
              editor.value,
              `[${scheme}] preset ${preset.id} raw=${translated.raw}`
            ).toBe(preset.expected);
          }
        } finally {
          controller.destroy();
        }
      }
    }, 30_000);

    it('[G3] validates CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE keys and prevents asymmetric BILINGUAL_RULES misfires', () => {
      const xh = getShuangpinAdapter('xiaohe');
      const keys = Object.keys(CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE);
      expect(keys.length).toBeGreaterThanOrEqual(35);
      for (const k of keys) {
        expect(xh.isValidPair(k), `Invalid Xiaohe key in CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE: ${k}`).toBe(
          true
        );
      }
      expect('vb' in CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE).toBe(false);
      expect('in' in CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE).toBe(false);
      for (const required of ['vy', 'iy', 'ii', 'vh', 'uj', 'uy', 'vl', 'vv']) {
        expect(required in CANONICAL_HOMOGRAPH_ZH_BY_XIAOHE, `Missing key ${required}`).toBe(true);
      }

      expect(getBilingualHomographForScheme('ui', 'jiajia')).toEqual({
        en: 'UI',
        zh: ['吃', '持', '池', '迟'],
      });

      // Under Jiajia, `我们用 React 重构了整个 ui` resolves `持` -> `UI`
      const jjUiReq: RescoreRequest = {
        requestId: 'g3-jj-ui',
        pageSummary: 'PR React TypeScript',
        domainKind: 'github',
        leftContext: '',
        segments: [
          { id: 's0', raw: 'womr', text: '我们', lang: 'zh', alternatives: ['我们'], uncertain: false, userLocked: false },
          { id: 's1', raw: 'yy', text: '用', lang: 'zh', alternatives: ['用'], uncertain: false, userLocked: false },
          { id: 's2', raw: 'react', text: 'React', lang: 'en', alternatives: ['React', 'react'], uncertain: false, userLocked: false, spaceBefore: false },
          { id: 's3', raw: 'uygp', text: '重构', lang: 'zh', alternatives: ['重构'], uncertain: false, userLocked: false },
          { id: 's4', raw: 'le', text: '了', lang: 'zh', alternatives: ['了'], uncertain: false, userLocked: false },
          { id: 's5', raw: 'vtge', text: '整个', lang: 'zh', alternatives: ['整个'], uncertain: false, userLocked: false },
          { id: 's6', raw: 'ui', text: '持', lang: 'zh', alternatives: ['持', '吃', '池', '迟', 'UI'], uncertain: true, userLocked: false },
        ],
        settings: { aiBackend: 'heuristic', ollamaUrl: '', ollamaModel: '', pinyinScheme: 'jiajia' },
      };
      expect(rescoreHeuristically(jjUiReq)).toEqual([
        { segmentId: 's6', newText: 'UI', reason: 'heuristic-context' },
      ]);

      // Under Jiajia, pure Chinese `他吃吗` and Xiaohe-only `zhMap` (`是`) do NOT falsely flip or trigger Xiaohe-only biases
      const jjZhReq: RescoreRequest = {
        requestId: 'g3-jj-zh',
        pageSummary: '',
        domainKind: 'generic',
        leftContext: '',
        segments: [
          { id: 's0', raw: 'ta', text: '他', lang: 'zh', alternatives: ['他'], uncertain: false, userLocked: false },
          { id: 's1', raw: 'ui', text: '吃', lang: 'zh', alternatives: ['吃', '持', 'UI'], uncertain: true, userLocked: false },
          { id: 's2', raw: 'ma', text: '吗', lang: 'zh', alternatives: ['吗'], uncertain: false, userLocked: false },
        ],
        settings: { aiBackend: 'heuristic', ollamaUrl: '', ollamaModel: '', pinyinScheme: 'jiajia' },
      };
      expect(rescoreHeuristically(jjZhReq)).toEqual([]);

      // Even if a Xiaohe-only char (`是`) somehow sat in alternatives alongside `'吃'`, Jiajia `ui` (`chi`) must NOT apply Xiaohe's `是` zhMap rule
      const jjNoXiaoheZhMapReq: RescoreRequest = {
        requestId: 'g3-jj-no-xh-zhmap',
        pageSummary: '',
        domainKind: 'generic',
        leftContext: '答案',
        segments: [
          { id: 's0', raw: 'ui', text: '吃', lang: 'zh', alternatives: ['吃', '是', 'UI'], uncertain: true, userLocked: false },
          { id: 's1', raw: 'code', text: '错的', lang: 'zh', alternatives: ['错的'], uncertain: false, userLocked: false },
        ],
        settings: { aiBackend: 'heuristic', ollamaUrl: '', ollamaModel: '', pinyinScheme: 'jiajia' },
      };
      expect(rescoreHeuristically(jjNoXiaoheZhMapReq)).toEqual([]);
    });

    it('[G4] clears stale-scheme clauseHistory, pendingPatches, reselectBar, and rescoreTimer on mid-session scheme switch (Web & Android)', async () => {
      const { controller, editor } = await setupControllerHarness('xiaohe');
      try {
        // 1. Commit a Xiaohe clause into clauseHistory, then start another with open reselectBar + pending patch + active timer
        typeText(editor, 'nihc');
        fireKey(editor, 'Enter', { code: 'Enter' });
        typeText(editor, 'womf');
        fireKey(editor, 'Shift', { code: 'ShiftLeft', shiftKey: true });
        expect((controller as any).reselectBar.isVisible()).toBe(true);
        expect((controller as any).clauseHistory.get(editor)?.length).toBeGreaterThan(0);

        // Seed a synthetic pendingPatch & rescoreTimer to confirm full teardown
        const fakeClause = (controller as any).activeClause;
        (controller as any).pendingPatches.set(fakeClause, {
          clause: fakeClause,
          revision: 99,
          patches: [],
          backendUsed: 'heuristic',
          minConfidence: 0.55,
        });
        (controller as any).rescoreTimer = setTimeout(() => {}, 10_000);

        controller.applySettings({ ...DEFAULT_SETTINGS, pinyinScheme: 'microsoft', rescoreDelayMs: 10 });

        expect((controller as any).decoder.getPinyinScheme()).toBe('microsoft');
        expect((controller as any).reselectBar.isVisible()).toBe(false);
        expect((controller as any).previewSession).toBeNull();
        expect((controller as any).rescoreTimer).toBeNull();
        expect((controller as any).pendingPatches.size).toBe(0);
        expect((controller as any).clauseHistory.get(editor)).toBeUndefined();

        resetEditor(editor);
        typeText(editor, 'y;gl');
        expect(editor.value).toBe('应该');
      } finally {
        controller.destroy();
      }

      // Android mid-session scheme switch resets active clause, reselect, and lastRescoreReq
      const eng = new AndroidVoidInputEngine();
      eng.init(lexicon, undefined, { inputScheme: 'xiaohe' });
      for (const ch of 'daanuicode') eng.onLetter(ch);
      const reselectSnap = eng.openReselect();
      expect(reselectSnap.reselectActive).toBe(true);
      const req = eng.buildOpenJevScoreRequest('');
      expect(req).not.toBeNull();

      eng.updateSettings({ inputScheme: 'microsoft' });
      const postSwitchCommit = eng.commit();
      expect(postSwitchCommit.handled).toBe(false);
      expect(postSwitchCommit.composingText).toBe('');
      expect(eng.applyOpenJevScoreResponse(req!.revision, { answers: {} })).toBeNull();

      for (const ch of 'y;gl') {
        if (ch === ';') eng.onPunctuation(';');
        else eng.onLetter(ch);
      }
      expect(eng.commit().commitText).toBe('应该');
    });

    it('[G5] allows `y;gl` (`应该`) after committed mixed `"我们用 TypeScript "` in semicolon schemes', async () => {
      for (const [scheme, code] of [
        ['microsoft', 'y;gl'],
        ['sogou', 'y;gl'],
        ['ziguang', 'y;gp'],
      ] as const) {
        const { controller, editor } = await setupControllerHarness(scheme);
        try {
          editor.value = '我们用 TypeScript ';
          editor.setSelectionRange(editor.value.length, editor.value.length);
          typeText(editor, code);
          expect(editor.value, `[${scheme}]`).toBe('我们用 TypeScript 应该');
        } finally {
          controller.destroy();
        }

        const eng = new AndroidVoidInputEngine();
        eng.init(lexicon, undefined, { inputScheme: scheme });
        let snap = eng.onLetter('y', '我们用 TypeScript ');
        for (const ch of code.slice(1)) {
          snap = ch === ';' ? eng.onPunctuation(';', '我们用 TypeScript ') : eng.onLetter(ch, '我们用 TypeScript ');
        }
        expect(snap.composingText, `[Android ${scheme}]`).toBe('应该');
      }
    });

    it('[G6] threads pinyinScheme into markSingleOptionSegmentsVerified, cleanOptionsForSlot, and getAmbiguousSegments', () => {
      const orSeg: DecodedSegment = {
        id: 'seg-or',
        raw: 'or',
        text: '而',
        lang: 'zh',
        alternatives: ['而', 'or'],
        selectedIndex: 0,
        confidence: 0.55,
        uncertain: true,
        userLocked: false,
        spaceBefore: false,
      };
      expect(cleanOptionsForSlot(orSeg, 'microsoft')).toEqual(['而', 'or']);
      expect(cleanOptionsForSlot(orSeg, 'xiaohe')).toEqual(['而']);

      const msSeg = { ...orSeg };
      expect(markSingleOptionSegmentsVerified([msSeg], 'microsoft')).toBe(false);
      expect(msSeg.uncertain).toBe(true);
      expect(msSeg.aiPass2Verified).not.toBe(true);

      // Casing-only EN segment (`UI`/`ui`) in ABC (where `ui` is NOT a valid syllable) vs Microsoft (`ui` = `是`)
      const uiCasingSeg = {
        id: 'seg-ui',
        raw: 'ui',
        text: 'UI',
        lang: 'en' as const,
        alternatives: ['UI', 'ui'],
        uncertain: true,
        userLocked: false,
      };
      expect(isCasingOnlyEnSegment(uiCasingSeg, 'abc')).toBe(true);
      expect(isCasingOnlyEnSegment(uiCasingSeg, 'microsoft')).toBe(false);

      const abcReq: RescoreRequest = {
        requestId: 'g6-abc',
        pageSummary: '',
        domainKind: 'generic',
        leftContext: '',
        segments: [uiCasingSeg],
        settings: { aiBackend: 'heuristic', ollamaUrl: '', ollamaModel: '', pinyinScheme: 'abc' },
      };
      expect(getAmbiguousSegments(abcReq)).toEqual([]);
      expect(buildRescorePrompt(abcReq)).not.toContain('[seg-ui:');

      // `ai` is casing-only EN in Microsoft (`ai` is not a valid MS syllable),
      // while it IS a bilingual homograph in ABC (`ai`=`zhi`) and Xiaohe (`ai`=`ai`).
      const aiSeg = {
        id: 'seg-ai',
        raw: 'ai',
        text: 'AI',
        lang: 'en' as const,
        alternatives: ['AI', 'ai'],
        uncertain: true,
        userLocked: false,
      };
      expect(isCasingOnlyEnSegment(aiSeg, 'microsoft')).toBe(true);
      expect(isCasingOnlyEnSegment(aiSeg, 'abc')).toBe(false);
      expect(
        getAmbiguousSegments({
          ...abcReq,
          segments: [aiSeg],
          settings: { aiBackend: 'heuristic', ollamaUrl: '', ollamaModel: '', pinyinScheme: 'microsoft' },
        })
      ).toEqual([]);
      expect(
        getAmbiguousSegments({
          ...abcReq,
          segments: [aiSeg],
          settings: { aiBackend: 'heuristic', ollamaUrl: '', ollamaModel: '', pinyinScheme: 'abc' },
        })
      ).toEqual([aiSeg]);
    });

    it('[G7] UserLexicon.demoteCompetingRecentLowCountWords isolates cross-scheme buckets (`ui` under Ziguang vs Xiaohe)', () => {
      const now = Date.now();
      const ul = new UserLexicon(undefined, 'xiaohe');
      ul.recordSelection('ui', '是', undefined, now, 'xiaohe');

      ul.setScheme('ziguang');
      ul.recordSelection('ui', '之', undefined, now, 'ziguang');
      ul.recordSelection('ui', 'UI', undefined, now, 'ziguang');

      // Confirming 'UI' under Ziguang 'ui' demotes Ziguang '之' (in 'vi') without touching Xiaohe '是' (in 'ui')
      const demotedOnUi = ul.demoteCompetingRecentLowCountWords('ui', 'UI', undefined, now + 1000, 'ziguang');
      expect(demotedOnUi).toEqual(['之']);
      expect(ul.hasLearnedWord('ui', '之', 'ziguang')).toBe(false);
      expect(ul.hasLearnedWord('ui', '是', 'xiaohe')).toBe(true);
      expect(ul.hasLearnedWord('ui', 'UI', 'ziguang')).toBe(true);

      // Re-record Ziguang '之', then confirm '之' -> demotes competing 'UI' without touching Xiaohe '是'
      ul.recordSelection('ui', '之', undefined, now + 2000, 'ziguang');
      const demotedOnZhi = ul.demoteCompetingRecentLowCountWords('ui', '之', undefined, now + 3000, 'ziguang');
      expect(demotedOnZhi).toEqual(['UI']);
      expect(ul.hasLearnedWord('ui', 'UI', 'ziguang')).toBe(false);
      expect(ul.hasLearnedWord('ui', '是', 'xiaohe')).toBe(true);
    });

    it('[G8]-[G9] preserves Xiaohe parity on `is`/`if` shield and scores spatial 1-drop segments via canonicalRaw', () => {
      const xh = new JointDecoder(lexicon, undefined, { pinyinScheme: 'xiaohe' });
      const xhIs = xh.decodeClause([{ kind: 'word', raw: 'is' }])[0];
      const xhIf = xh.decodeClause([{ kind: 'word', raw: 'if' }])[0];
      expect(xhIs?.text).toBe('is');
      expect(xhIf?.text).toBe('if');
      // Without shieldBonus, Xiaohe keeps its exact v0.4.0 confidence margin (not inflated by +2.5)
      expect(xhIs!.confidence).toBeLessThan(0.92);
      expect(xhIf!.confidence).toBeLessThan(0.8);

      const ms = new JointDecoder(lexicon, undefined, { pinyinScheme: 'microsoft' });
      const msIf = ms.decodeClause([{ kind: 'word', raw: 'if' }])[0];
      expect(msIf?.text).toBe('if');
      expect(msIf!.confidence).toBeGreaterThan(0.92);

      const touchStream = Array.from('womy;gl', (ch, idx) =>
        idx === 2
          ? [
              { key: ch, logProb: -0.1 },
              { key: 'n', logProb: -1.2 },
            ]
          : [{ key: ch, logProb: -0.05 }]
      );
      const spatial = decodeClauseWithSpatialModel(
        ms,
        lexicon,
        [{ kind: 'word', raw: 'womy;gl' }],
        touchStream,
        { finalizeTrailing: true }
      );
      expect(spatial.segments.map((s) => s.text).join('')).toBe('我们应该');
      expect(spatial.segments.some((s) => s.isOneDrop && Boolean(s.canonicalRaw))).toBe(true);
    });
  });

  describe('8. Goldfish R2 review regression suite ([R2-1]-[R2-3])', () => {
    it('[R2-1] decodes unspaced mixed `; = ing` ZH+EN tokens and keeps trailing-`;` English words like `index;` raw', async () => {
      const msDec = new JointDecoder(lexicon, undefined, { pinyinScheme: 'microsoft' });
      const decodeText = (dec: JointDecoder, raw: string): string =>
        dec.decodeClause([{ kind: 'word', raw }]).map((s) => s.text).join('');

      expect(decodeText(msDec, 'y;glReact')).toBe('应该React');
      expect(['应该React', '应该react']).toContain(decodeText(msDec, 'y;glreact'));
      expect(decodeText(msDec, 'm;tmTypeScript')).toBe('明天TypeScript');
      expect(decodeText(msDec, 'q;kdreview')).toBe('情况review');

      const { controller, editor } = await setupControllerHarness('microsoft');
      try {
        for (const [typed, accepted] of [
          ['y;glReact', ['应该React', '应该 React']],
          ['y;glreact', ['应该react', '应该 react', '应该React', '应该 React']],
          ['m;tmTypeScript', ['明天TypeScript', '明天 TypeScript']],
          ['q;kdreview', ['情况review', '情况 review']],
        ] as const) {
          resetEditor(editor);
          typeText(editor, typed);
          expect(accepted, `[microsoft] ${typed}`).toContain(editor.value);
        }
      } finally {
        controller.destroy();
      }

      // Direct decoder safety for odd-length English words + trailing `;` (even token length) under Ziguang & Microsoft
      const zgDec = new JointDecoder(lexicon, undefined, { pinyinScheme: 'ziguang' });
      for (const literalWord of ['index;', 'print;', 'const;', 'return;', 'foo;', 'X;', 'a;b']) {
        expect(decodeText(zgDec, literalWord), `[ziguang] ${literalWord}`).toBe(literalWord);
        expect(decodeText(msDec, literalWord), `[microsoft] ${literalWord}`).toBe(literalWord);
      }
    });

    it('[R2-2] cancels active unconfirmed preview BEFORE flushing learnings on applySettings scheme switch', async () => {
      const { controller, editor } = await setupControllerHarness('xiaohe');
      try {
        typeText(editor, 'womfceui');
        expect(editor.value).toBe('我们测试');

        // Confirm an edit on `们` (`mf` -> e.g. `门`) so `clause` enters `pendingLearningClauses`
        editor.setSelectionRange(1, 1);
        fireKey(editor, 'Shift', { code: 'ShiftLeft', shiftKey: true });
        expect((controller as any).previewSession).not.toBeNull();
        let confirmedChar = editor.value.slice(1, 2);
        if (confirmedChar === '们') {
          fireKey(editor, 'ArrowDown', { code: 'ArrowDown' });
          confirmedChar = editor.value.slice(1, 2);
        }
        expect(confirmedChar).not.toBe('们');
        fireKey(editor, 'Enter', { code: 'Enter' });
        expect((controller as any).pendingLearningClauses.size).toBe(1);

        // Open a second preview on `试` (`ui`) and step to an unconfirmed candidate WITHOUT confirming
        const endPos = editor.value.length;
        editor.setSelectionRange(endPos, endPos);
        fireKey(editor, 'Shift', { code: 'ShiftLeft', shiftKey: true });
        const activePreview = (controller as any).previewSession;
        expect(activePreview).not.toBeNull();
        let unconfirmedText = editor.value.slice(-1);
        if (unconfirmedText === '试') {
          fireKey(editor, 'ArrowDown', { code: 'ArrowDown' });
          unconfirmedText = editor.value.slice(-1);
        }
        expect((controller as any).previewSession.dirty).toBe(true);
        const opt = activePreview.options[activePreview.previewIndex];
        const unconfirmedRaw = opt.raw;
        expect(unconfirmedText).not.toBe('试');

        // Switch scheme while unconfirmed preview is open
        controller.applySettings({ ...DEFAULT_SETTINGS, pinyinScheme: 'microsoft', rescoreDelayMs: 10 });

        // Unconfirmed preview MUST be cancelled/reverted BEFORE flushing learnings
        expect((controller as any).previewSession).toBeNull();
        expect((controller as any).reselectBar.isVisible()).toBe(false);
        expect(editor.value).toBe(`我${confirmedChar}测试`);

        const userLex = (controller as any).userLexicon as UserLexicon;
        expect(userLex.hasLearnedWord(unconfirmedRaw, unconfirmedText, 'xiaohe')).toBe(false);
        expect(userLex.hasLearnedWord('ui', unconfirmedText, 'xiaohe')).toBe(false);
        expect(userLex.hasLearnedWord('ceui', `测${unconfirmedText}`, 'xiaohe')).toBe(false);
        // Earlier confirmed edit on `mf` WAS still flushed under Xiaohe
        expect(userLex.hasLearnedWord('mf', confirmedChar, 'xiaohe')).toBe(true);
      } finally {
        controller.destroy();
      }
    });

    it('[R2-3] routes `;` as `ing` in bilingual tech prose (`这个 case y;gl`) under Microsoft', async () => {
      const { controller, editor } = await setupControllerHarness('microsoft');
      try {
        typeText(editor, 'vege case y;gl');
        expect(editor.value).toBe('这个 case 应该');
      } finally {
        controller.destroy();
      }
    });
  });
});

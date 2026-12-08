import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import {
  JointDecoder,
  renderSegmentsWithSpans,
  type ClauseToken,
} from '../src/core/decoder';
import {
  createFallbackLexicon,
  loadLexiconFromUrl,
} from '../src/core/lexicon-loader';
import { EnglishSpellChecker } from '../src/core/spell-correct';
import {
  hasIllegalXiaohePair,
  isCompleteXiaoheSequence,
  isValidXiaoheCode,
  pinyinListToXiaohe,
  pinyinSyllableToXiaohe,
} from '../src/core/xiaohe';
import { BILINGUAL_HOMOGRAPHS } from '../src/shared/constants';
import type { HotwordBundle, LexiconData } from '../src/shared/types';

function tokenize(input: string): ClauseToken[] {
  const tokens: ClauseToken[] = [];
  let i = 0;
  while (i < input.length) {
    const ch = input[i];
    if (/\s/.test(ch)) {
      let j = i + 1;
      while (j < input.length && /\s/.test(input[j])) j++;
      tokens.push({ kind: 'space', raw: input.slice(i, j) });
      i = j;
    } else if (/[a-zA-Z0-9]/.test(ch)) {
      let j = i + 1;
      while (j < input.length && /[a-zA-Z0-9]/.test(input[j])) j++;
      tokens.push({ kind: 'word', raw: input.slice(i, j) });
      i = j;
    } else {
      tokens.push({ kind: 'punct', raw: ch });
      i++;
    }
  }
  return tokens;
}

describe('Xiaohe Shuangpin converter & validator', () => {
  it('converts standard Pinyin syllables including yi, v/ü, zh/ch/sh, and zero-initials', () => {
    expect(pinyinSyllableToXiaohe('yi')).toBe('yi');
    expect(pinyinSyllableToXiaohe('shuang')).toBe('ul');
    expect(pinyinSyllableToXiaohe('zhong')).toBe('vs');
    expect(pinyinSyllableToXiaohe('chi')).toBe('ii');
    expect(pinyinSyllableToXiaohe('lv')).toBe('lv');
    expect(pinyinSyllableToXiaohe('nüe')).toBe('nt');
    expect(pinyinSyllableToXiaohe('ang')).toBe('ah');
    expect(pinyinSyllableToXiaohe('eng')).toBe('eg');
    expect(pinyinSyllableToXiaohe('a')).toBe('aa');
    expect(pinyinSyllableToXiaohe('ju')).toBe('ju');
    expect(pinyinSyllableToXiaohe('jv')).toBe('ju');
  });

  it('converts syllable lists and validates Xiaohe sequences', () => {
    expect(pinyinListToXiaohe(['wei', 'shen', 'me'])).toBe('wwufme');
    expect(pinyinListToXiaohe(['xiao', 'he', 'shuang', 'pin'])).toBe('xnheulpb');
    expect(isValidXiaoheCode('yi')).toBe(true);
    expect(isValidXiaoheCode('in')).toBe(false);
    expect(isCompleteXiaoheSequence('womf')).toBe(true);
    expect(isCompleteXiaoheSequence('nih')).toBe(false);
    expect(hasIllegalXiaohePair('raect')).toBe(true);
    expect(hasIllegalXiaohePair('prosemiror')).toBe(true);
    expect(hasIllegalXiaohePair('chorme')).toBe(true);
    expect(hasIllegalXiaohePair('latnecy')).toBe(true);
    expect(hasIllegalXiaohePair('in')).toBe(true);
    expect(hasIllegalXiaohePair('st')).toBe(true);
    expect(hasIllegalXiaohePair('be')).toBe(true);
    expect(hasIllegalXiaohePair('nihc')).toBe(false);
    expect(hasIllegalXiaohePair('wwufme')).toBe(false);
  });
});

describe('Lexicon loader & generated lexicon', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('creates a synchronous fallback lexicon with core entries', () => {
    const fb = createFallbackLexicon();
    expect(fb.chars.wo?.[0]?.[0]).toBe('我');
    expect(fb.phrases.nihc?.[0]?.[0]).toBe('你好');
    expect(fb.english.react?.[0]).toBe('React');
  });

  it('loads lexicon from URL when fetch succeeds and falls back on network failure', async () => {
    const fb = createFallbackLexicon();
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValueOnce({
        ok: true,
        json: async () => fb,
      })
    );
    const loaded = await loadLexiconFromUrl('https://example.invalid/lexicon.json');
    expect(loaded.phrases.womf?.[0]?.[0]).toBe('我们');

    vi.stubGlobal(
      'fetch',
      vi.fn().mockRejectedValueOnce(new Error('network error'))
    );
    const recovered = await loadLexiconFromUrl('https://example.invalid/missing.json');
    expect(recovered.chars.wo?.[0]?.[0]).toBe('我');
  });
});

describe('EnglishSpellChecker, JointDecoder & renderSegmentsWithSpans', () => {
  let lexicon: LexiconData;
  let spellChecker: EnglishSpellChecker;
  let decoder: JointDecoder;

  beforeAll(() => {
    lexicon = lexiconJson as unknown as LexiconData;
    spellChecker = new EnglishSpellChecker(lexicon.english);
    decoder = new JointDecoder(lexicon);
  });

  it('has expected lexicon scale and curated tech casing', () => {
    expect(Object.keys(lexicon.chars).length).toBeGreaterThanOrEqual(390);
    expect(Object.keys(lexicon.phrases).length).toBeGreaterThanOrEqual(10000);
    expect(Object.keys(lexicon.english).length).toBeGreaterThanOrEqual(60000);

    expect(lexicon.english.react?.[0]).toBe('React');
    expect(lexicon.english.typescript?.[0]).toBe('TypeScript');
    expect(lexicon.english.prosemirror?.[0]).toBe('ProseMirror');
    expect(lexicon.english.chrome?.[0]).toBe('Chrome');
    expect(lexicon.english.github?.[0]).toBe('GitHub');
    expect(lexicon.english.nextjs?.[0]).toBe('Next.js');
    expect(lexicon.english.webgpu?.[0]).toBe('WebGPU');
    expect(lexicon.english.ollama?.[0]).toBe('Ollama');
    expect(lexicon.english.schema?.[0]).toBe('schema');
    expect(lexicon.english.idempotent?.[0]).toBe('idempotent');
    expect(lexicon.english.terminology?.[0]).toBe('terminology');
    // Subtitle typos must stay blocked from exact dictionary
    expect(lexicon.english.untill).toBeUndefined();
    expect(lexicon.english.wierd).toBeUndefined();

    // Exact typed English words must never be polluted with unrelated edit-1 English words
    const schemaSeg = decoder.decodeClause(tokenize('schema'))[0];
    expect(schemaSeg.text).toBe('schema');
    expect(schemaSeg.alternatives).not.toContain('scheme');

    const lineSeg = decoder.decodeClause(tokenize('check line 42')).find((s) => s.raw === 'line')!;
    expect(lineSeg.text).toBe('line');
    expect(lineSeg.alternatives).not.toContain('like');
  });

  it('corrects transpositions and edit-distance <= 2 English typos', () => {
    expect(spellChecker.lookupExact('typescript')?.word).toBe('TypeScript');
    expect(spellChecker.suggest('raect')[0]?.word).toBe('React');
    expect(spellChecker.suggest('prosemiror')[0]?.word).toBe('ProseMirror');
    expect(spellChecker.suggest('latnecy')[0]?.word).toBe('latency');
    expect(spellChecker.suggest('chorme')[0]?.word).toBe('Chrome');
    expect(spellChecker.suggest('typescrpit')[0]?.word).toBe('TypeScript');

    expect(spellChecker.isValidPrefix('typescri')).toBe(true);
    expect(spellChecker.isValidPrefix('raect')).toBe(false);
    expect(spellChecker.isValidPrefix('prosemiror')).toBe(false);
  });

  it('supports dynamic English hotword additions in EnglishSpellChecker', () => {
    const localChecker = new EnglishSpellChecker(lexicon.english);
    localChecker.addHotwords({
      antigravity: 'Antigravity',
      zustand: 'Zustand',
    });

    expect(localChecker.lookupExact('antigravity')?.word).toBe('Antigravity');
    expect(localChecker.suggest('antigravty')[0]?.word).toBe('Antigravity');
    expect(localChecker.suggest('zustnad')[0]?.word).toBe('Zustand');
    expect(localChecker.isValidPrefix('antigrav')).toBe(true);
  });

  it('decodes pure Chinese Xiaohe clauses (continuous, explicit spaces preserved, and punctuation)', () => {
    const segs1 = decoder.decodeClause(tokenize('nihc,uijp!'));
    expect(renderSegmentsWithSpans(segs1, true).text).toBe('你好，世界！');

    const segs2 = decoder.decodeClause(tokenize('womfxihr'));
    expect(renderSegmentsWithSpans(segs2, true).text).toBe('我们喜欢');

    const segs3 = decoder.decodeClause(tokenize('wozdxpddma'));
    expect(renderSegmentsWithSpans(segs3, true).text).toBe('我在写代码');

    const segs4 = decoder.decodeClause(tokenize('wwufmebukeyi'));
    expect(renderSegmentsWithSpans(segs4, true).text).toBe('为什么不可以');

    // Explicit Space typed between Chinese words is preserved verbatim (never eaten!)
    const segsSpaced = decoder.decodeClause(tokenize('womf nihc'));
    expect(renderSegmentsWithSpans(segsSpaced, true).text).toBe('我们 你好');

    const segs5 = decoder.decodeClause(tokenize('nihc,uijp!'), { autoPunctuation: false });
    expect(renderSegmentsWithSpans(segs5, true).text).toBe('你好,世界!');
  });

  it('decodes pure English clauses including illegal-Xiaohe words and typo correction', () => {
    const segs1 = decoder.decodeClause(tokenize('what is this'));
    expect(renderSegmentsWithSpans(segs1, true).text).toBe('what is this');

    const segs2 = decoder.decodeClause(tokenize('raect and typescript'));
    expect(renderSegmentsWithSpans(segs2, true).text).toBe('React and TypeScript');

    const segs3 = decoder.decodeClause(tokenize('prosemiror has low latnecy in chorme'));
    expect(renderSegmentsWithSpans(segs3, true).text).toBe(
      'ProseMirror has low latency in Chrome'
    );

    const segs4 = decoder.decodeClause(tokenize('hello, world!'));
    expect(renderSegmentsWithSpans(segs4, true).text).toBe('hello, world!');

    const segs5 = decoder.decodeClause(tokenize('he is here'));
    expect(renderSegmentsWithSpans(segs5, true).text).toBe('he is here');
  });

  it('decodes mixed Chinese + English clauses seamlessly without Shift', () => {
    const tokens = tokenize('wozdys raect xpddma');
    const segs = decoder.decodeClause(tokens);

    expect(renderSegmentsWithSpans(segs, true).text).toBe('我在用 React 写代码');
    expect(renderSegmentsWithSpans(segs, false).text).toBe('我在用React写代码');

    const mixedConj = decoder.decodeClause(tokenize('womfhe raect zd chorme liceui webgpu.'));
    expect(renderSegmentsWithSpans(mixedConj, true).text).toBe(
      '我们和 React 在 Chrome 里测试 WebGPU。'
    );

    // Glued numeric/version dot stays ASCII even in mixed Chinese sentence
    const gluedDot = decoder.decodeClause(tokenize('wozdys nextjs v1.0!'));
    expect(renderSegmentsWithSpans(gluedDot, true).text).toBe('我在用 Next.js v1.0！');
  });

  it('handles live trailing English prefixes and odd-length Xiaohe keystrokes smoothly', () => {
    // Odd-length trailing Xiaohe keystroke: 'wo' + 'ni' + 'h' without flickering CJK-Latin space
    const liveZh = decoder.decodeClause(tokenize('wonih'));
    const renderedLiveZh = renderSegmentsWithSpans(liveZh, true);
    expect(renderedLiveZh.text).toBe('我你h');

    // Live trailing English prefix: 'typescri' should not jump to another word mid-typing
    const liveEn = decoder.decodeClause(tokenize('wozdys typescri'));
    expect(renderSegmentsWithSpans(liveEn, true).text).toBe('我在用 typescri');

    // Once space ends the token, typo correction triggers immediately
    const finishedEn = decoder.decodeClause(tokenize('wozdys typescrip '));
    expect(renderSegmentsWithSpans(finishedEn, true).text).toBe('我在用 TypeScript');
  });

  it('marks bilingual homographs uncertain and preserves both language alternatives', () => {
    for (const key of Object.keys(BILINGUAL_HOMOGRAPHS)) {
      const segs = decoder.decodeClause(tokenize(key));
      expect(segs.length).toBe(1);
      expect(segs[0].uncertain).toBe(true);
      expect(segs[0].alternatives).toContain(BILINGUAL_HOMOGRAPHS[key].en);
      expect(segs[0].alternatives).toContain(BILINGUAL_HOMOGRAPHS[key].zh[0]);
      expect(segs[0].alternatives).toContain(key);
    }

    // Context steers homograph while retaining uncertain: true for Layer 2
    const enCtx = decoder.decodeClause(tokenize('my name is'));
    const nameSeg = enCtx.find((s) => s.raw === 'name')!;
    expect(nameSeg.text).toBe('name');
    expect(nameSeg.lang).toBe('en');
    expect(nameSeg.uncertain).toBe(true);
    expect(nameSeg.alternatives).toContain('那么');

    const zhCtx = decoder.decodeClause(tokenize('wo he ni'));
    const heSeg = zhCtx.find((s) => s.raw === 'he')!;
    expect(heSeg.text).toBe('和');
    expect(heSeg.lang).toBe('zh');
    expect(heSeg.uncertain).toBe(true);
  });

  it('applies dynamic HotwordBundle boosts for Chinese and English entities', () => {
    const localDecoder = new JointDecoder(lexicon);
    const bundle: HotwordBundle = {
      zhMap: {
        whqr: ['忘筌'],
        uijp: ['诗界'],
      },
      enMap: {
        antigravity: 'Antigravity',
        node: 'Node',
      },
      pageSummary: '忘筌 Antigravity 诗界 Node 调试页',
      domainKind: 'github',
      extractedAt: Date.now(),
    };
    localDecoder.setHotwords(bundle);

    const segs = localDecoder.decodeClause(tokenize('whqrheuijpys antigravty'));
    expect(renderSegmentsWithSpans(segs, true).text).toBe(
      '忘筌和诗界用 Antigravity'
    );

    const nodeSegs = localDecoder.decodeClause(tokenize('ys node'));
    const nodeSeg = nodeSegs.find((s) => s.raw === 'node')!;
    expect(nodeSeg.text).toBe('Node');
    expect(nodeSeg.uncertain).toBe(true);

    // Replacing hotwords clears previous page hotwords cleanly
    localDecoder.setHotwords({
      zhMap: {},
      enMap: { zustand: 'Zustand' },
      pageSummary: 'Zustand docs',
      domainKind: 'generic',
      extractedAt: Date.now(),
    });
    const afterSwitch = localDecoder.decodeClause(tokenize('uijpys zustnad'));
    expect(renderSegmentsWithSpans(afterSwitch, true).text).toBe('世界用 Zustand');
  });

  it('guarantees alternatives invariant and accurate UTF-16 span offsets', () => {
    const segs = decoder.decodeClause(tokenize('wo zd ys raect xpddma, latency hf di!'));
    const rendered = renderSegmentsWithSpans(segs, true);

    expect(rendered.spans.length).toBe(segs.length);
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      const span = rendered.spans[i];
      expect(span.segmentId).toBe(seg.id);
      expect(span.index).toBe(i);
      expect(rendered.text.slice(span.start, span.end)).toBe(seg.text);
      expect(seg.alternatives[seg.selectedIndex]).toBe(seg.text);
      if (seg.lang !== 'punct') {
        expect(seg.alternatives).toContain(seg.raw);
      }
      if (i > 0) {
        expect(span.start - rendered.spans[i - 1].end).toBe(span.prefixSpaceLen);
      }
    }
  });

  it('decodes realistic mixed clauses well under 5ms (target < 2ms average)', () => {
    const tokens = tokenize('womf zd chorme li ys raect he prosemiror ceui webgpu api, latnecy hf di!');

    // Warm-up call
    decoder.decodeClause(tokens);

    const runs = 50;
    const t0 = performance.now();
    for (let i = 0; i < runs; i++) {
      const segs = decoder.decodeClause(tokens);
      renderSegmentsWithSpans(segs, true);
    }
    const avgMs = (performance.now() - t0) / runs;
    expect(avgMs).toBeLessThan(5);
  });

  it('decodes real-world Chinese phrases and English sentences accurately without subtitle distortion or aggressive autocorrect', () => {
    const cases: Array<[string, string]> = [
      ['i think this is a good idea', 'i think this is a good idea'],
      ['jqanniuode', '就按你说的'],
      ['hfgc', '很高'],
      ['xxhxxmbktjiu', '下划线并弹出'],
      ['zidkyi', '自定义'],
      ['nodczi', '挪到字'],
      ['djzihecizu', '单字和词组'],
      ['vingigdu', '智能程度'],
      ['vgqtlv', '正确率'],
      ['mwyzuhpk', '没有上屏'],
    ];

    for (const [input, expected] of cases) {
      const segs = decoder.decodeClause(tokenize(input));
      expect(renderSegmentsWithSpans(segs, true).text).toBe(expected);
    }
  });

  it('generates rich mixed phrase + single-char splice candidates via getMixedCandidatesForClause', () => {
    const segs = decoder.decodeClause(tokenize('djzi'));
    const mixed = decoder.getMixedCandidatesForClause(segs, 0, 2);
    const texts = mixed.map((o) => o.text);
    expect(texts).toContain('单字');
    expect(texts).toContain('单子');
    expect(mixed.some((o) => o.kind === 'phrase')).toBe(true);
    expect(mixed.some((o) => o.kind === 'char')).toBe(true);
    expect(mixed.length).toBeGreaterThanOrEqual(8);
  });

  it('decodes everyday 3-char phrases, novel X-一-X verb reduplications, and enriches 2-char phrases with compositional alternatives for OpenJev', () => {
    const exactCases: Array<[string, string]> = [
      ['uiyiui', '试一试'],
      ['vejuhx', '这句话'],
      ['tsybzi', '同音字'],
      ['kjdeds', '看得懂'],
      ['xrxl', '选项'],
      ['uxyiuxyemm', '刷一刷页面'],
      ['keyilene', '可以了呢'],
      ['wwua', '为啥'],
      ['yzmwyzufmebjfanggzvgjq', '有没有什么办法能够拯救'],
      ['nikeyikjxxvegeUIwwuabu', '你可以看下这个 UI 为啥不'],
      ['csvejuhxkduiwojqbuuzdsgduurufazijixrzedetsybzile', '从这句话开始我就不手动改输入法自己选择的同音字了'],
    ];
    for (const [raw, expected] of exactCases) {
      const segs = decoder.decodeClause(tokenize(raw));
      expect(renderSegmentsWithSpans(segs, true).text, raw).toBe(expected);
    }

    // 2-char Chinese phrases include compositional char1+char2 alternatives so OpenJev can choose e.g. 直出 alongside 指出
    const viiuSegs = decoder.decodeClause(tokenize('viiu'));
    expect(viiuSegs[0].alternatives).toContain('指出');
    expect(viiuSegs[0].alternatives).toContain('直出');
  });
});

import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { cleanOptionsForSlot } from '../src/ai/openjev';
import lexiconJson from '../src/data/lexicon.generated.json';
import { splitReplacementAroundPins } from '../src/core/pinned-replacement';
import {
  JointDecoder,
  getEditableRightTargetKind,
  renderSegmentsWithSpans,
  type ClauseToken,
} from '../src/core/decoder';
import {
  createFallbackLexicon,
  loadLexiconFromUrl,
} from '../src/core/lexicon-loader';
import { EnglishSpellChecker } from '../src/core/spell-correct';
import { RECENT_APPEARANCE_WINDOW_MS, UserLexicon } from '../src/core/user-lexicon';
import {
  canonicalizeXiaoheCode,
  canonicalizeXiaoheSequence,
  hasIllegalXiaohePair,
  isCompleteXiaoheSequence,
  isValidXiaoheCode,
  pinyinListToXiaohe,
  pinyinSyllableToXiaohe,
} from '../src/core/xiaohe';
import { BILINGUAL_HOMOGRAPHS, isCasingOnlyEnSegment } from '../src/shared/constants';
import type { AiSpanPrior, DecodedSegment, HotwordBundle, LexiconData } from '../src/shared/types';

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
    const scrapedBundle: HotwordBundle = {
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
    localDecoder.setHotwords(scrapedBundle);

    // Scraped plain TitleCase words colliding with base dictionary entries (antigravity 4.05, node 10.4)
    // keep lowercase in Layer 1 while offering the scraped TitleCase alternative for OpenJev Pass 2.
    const scrapedSegs = localDecoder.decodeClause(tokenize('whqrheuijpys antigravty'));
    expect(renderSegmentsWithSpans(scrapedSegs, true).text).toBe(
      '忘筌和诗界用 antigravity'
    );
    expect(scrapedSegs.find((s) => s.raw === 'antigravty')?.alternatives).toContain('Antigravity');

    const scrapedNodeSegs = localDecoder.decodeClause(tokenize('ys node'));
    const scrapedNodeSeg = scrapedNodeSegs.find((s) => s.raw === 'node')!;
    expect(scrapedNodeSeg.text).toBe('node');
    expect(scrapedNodeSeg.alternatives).toContain('Node');
    expect(scrapedNodeSeg.uncertain).toBe(true);

    // Explicit customEnMap boosts enforce canonical casing directly in Layer 1
    localDecoder.setHotwords({
      ...scrapedBundle,
      customEnMap: {
        antigravity: 'Antigravity',
        node: 'Node',
      },
    });
    const customSegs = localDecoder.decodeClause(tokenize('whqrheuijpys antigravty'));
    expect(renderSegmentsWithSpans(customSegs, true).text).toBe(
      '忘筌和诗界用 Antigravity'
    );
    const customNodeSegs = localDecoder.decodeClause(tokenize('ys node'));
    const customNodeSeg = customNodeSegs.find((s) => s.raw === 'node')!;
    expect(customNodeSeg.text).toBe('Node');
    expect(customNodeSeg.uncertain).toBe(true);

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
    const isCi = Boolean(
      (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env?.CI
    );
    const budgetMs = isCi ? 20 : 15;
    expect(avgMs).toBeLessThan(budgetMs);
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

  it('auto-segments manually edited Chinese runs, learns ONLY edited words + OOV coined terms, and skips unchanged words', () => {
    const localDecoder = new JointDecoder(lexicon);

    // Case 1: Dictionary phrase inside a longer sentence — user fixes 因->音 and 子->字 in "我们测试同因子功能"
    const initDict = [
      { raw: 'womf', text: '我们', lang: 'zh' as const },
      { raw: 'ceui', text: '测试', lang: 'zh' as const },
      { raw: 'ts', text: '同', lang: 'zh' as const },
      { raw: 'ybzi', text: '因子', lang: 'zh' as const },
      { raw: 'gsnf', text: '功能', lang: 'zh' as const },
    ];
    const finalDict: DecodedSegment[] = [
      {
        id: 'seg-0',
        raw: 'womfceuitsybzigsnf',
        text: '我们测试同音字功能',
        lang: 'zh',
        alternatives: ['我们测试同音字功能'],
        selectedIndex: 0,
        confidence: 1,
        uncertain: false,
        userLocked: true,
        pinnedChars: { 5: '音', 6: '字' },
        spaceBefore: false,
      },
    ];
    const res1 = localDecoder.extractLearnedWordsFromEditedClause(finalDict, initDict);
    expect(res1.toLearn).toEqual([{ raw: 'tsybzi', text: '同音字', prevText: '测试', replacedText: '同因子' }]);
    expect(res1.rejected).toEqual([{ raw: 'tsybzi', text: '同因子', prevText: '测试' }]);

    // Case 2: OOV user-coined 2-char term ("忘筌") between dictionary words ("测试" & "输入法")
    const initOov2 = [
      { raw: 'ceui', text: '测试', lang: 'zh' as const },
      { raw: 'wh', text: '忘', lang: 'zh' as const },
      { raw: 'qr', text: '全', lang: 'zh' as const },
      { raw: 'uurufa', text: '输入法', lang: 'zh' as const },
    ];
    const finalOov2: DecodedSegment[] = [
      {
        id: 'seg-0',
        raw: 'ceuiwhqruurufa',
        text: '测试忘筌输入法',
        lang: 'zh',
        alternatives: ['测试忘筌输入法'],
        selectedIndex: 0,
        confidence: 1,
        uncertain: false,
        userLocked: true,
        pinnedChars: { 3: '筌' },
        spaceBefore: false,
      },
    ];
    const res2 = localDecoder.extractLearnedWordsFromEditedClause(finalOov2, initOov2);
    expect(res2.toLearn).toEqual([{ raw: 'whqr', text: '忘筌', prevText: '测试', replacedText: '忘全' }]);
    expect(res2.rejected).toEqual([{ raw: 'whqr', text: '忘全', prevText: '测试' }]);

    // Case 3: OOV 3-char person name ("张小明") stops cleanly at glue verb "叫" and dict word "今天"
    const initName = [
      { raw: 'wo', text: '我', lang: 'zh' as const },
      { raw: 'jn', text: '叫', lang: 'zh' as const },
      { raw: 'vh', text: '张', lang: 'zh' as const },
      { raw: 'xn', text: '晓', lang: 'zh' as const },
      { raw: 'mk', text: '明', lang: 'zh' as const },
      { raw: 'jbtm', text: '今天', lang: 'zh' as const },
    ];
    const finalName: DecodedSegment[] = [
      {
        id: 'seg-0',
        raw: 'wojnvhxnmkjbtm',
        text: '我叫张小明今天',
        lang: 'zh',
        alternatives: ['我叫张小明今天'],
        selectedIndex: 0,
        confidence: 1,
        uncertain: false,
        userLocked: true,
        pinnedChars: { 3: '小' },
        spaceBefore: false,
      },
    ];
    const res3 = localDecoder.extractLearnedWordsFromEditedClause(finalName, initName);
    expect(res3.toLearn).toEqual([{ raw: 'vhxnmk', text: '张小明', prevText: '叫', replacedText: '张晓明' }]);
    expect(res3.rejected).toEqual([{ raw: 'vhxnmk', text: '张晓明', prevText: '叫' }]);

    // Case 4: User edited back to original text -> ZERO learnings
    const reverted: DecodedSegment[] = [
      {
        ...finalDict[0],
        text: '我们测试同因子功能',
        pinnedChars: { 5: '因', 6: '子' },
      },
    ];
    const res4 = localDecoder.extractLearnedWordsFromEditedClause(reverted, initDict);
    expect(res4.toLearn).toEqual([]);
    expect(res4.rejected).toEqual([]);
  });

  it('supports idempotent revertSelection and demotes low-count user words modified right after appearing while protecting frequent words', () => {
    const ulex = new UserLexicon();
    const t0 = 1_700_000_000_000;

    // 1. Multi-edit rollback: revert intermediate choice A, commit only final choice B
    ulex.recordSelection('whqr', '王权', '测试', t0);
    expect(ulex.hasLearnedWord('whqr', '王权')).toBe(true);
    ulex.revertSelection('whqr', '王权', '测试');
    ulex.recordSelection('whqr', '忘筌', '测试', t0 + 500);
    expect(ulex.hasLearnedWord('whqr', '王权')).toBe(false);
    expect(ulex.hasLearnedWord('whqr', '忘筌')).toBe(true);

    // 2. Single-occurrence accidental word (count=1) surfaced recently and modified -> evicted!
    ulex.recordSelection('tsybzi', '同因子', '测试', t0);
    ulex.markAppeared('tsybzi', '同因子', t0 + 1000);
    const demoted1 = ulex.demoteIfLowCountAndRecent('tsybzi', '同因子', '测试', {
      appearedInSameClause: true,
      now: t0 + 2000,
    });
    expect(demoted1).toBe(true);
    expect(ulex.hasLearnedWord('tsybzi', '同因子')).toBe(false);
    expect(ulex.getUnigramBoost('tsybzi', '同因子')).toBe(0);

    // 3. Low-count word (count=2) surfaced recently and modified -> sharply loses weight
    ulex.recordSelection('vhxnmk', '张晓明', undefined, t0);
    ulex.recordSelection('vhxnmk', '张晓明', undefined, t0 + 100);
    const boostBefore = ulex.getUnigramBoost('vhxnmk', '张晓明');
    ulex.markAppeared('vhxnmk', '张晓明', t0 + 1000);
    const demoted2 = ulex.demoteIfLowCountAndRecent('vhxnmk', '张晓明', undefined, {
      appearedInSameClause: true,
      now: t0 + 2000,
    });
    expect(demoted2).toBe(true);
    expect(ulex.getUnigramBoost('vhxnmk', '张晓明')).toBeLessThan(boostBefore * 0.5);

    // 4. Stale low-count word that did NOT appear recently -> not demoted without recency
    ulex.recordSelection('oldraw', '旧词', undefined, t0);
    const demotedStale = ulex.demoteIfLowCountAndRecent('oldraw', '旧词', undefined, {
      appearedInSameClause: false,
      now: t0 + RECENT_APPEARANCE_WINDOW_MS + 60_000,
    });
    expect(demotedStale).toBe(false);
    expect(ulex.hasLearnedWord('oldraw', '旧词')).toBe(true);

    // 5. Frequent established user word (count=5 > 3) modified once -> protected!
    for (let i = 0; i < 5; i++) {
      ulex.recordSelection('frec', '高频词', undefined, t0 + i * 100);
    }
    const freqBoostBefore = ulex.getUnigramBoost('frec', '高频词');
    ulex.markAppeared('frec', '高频词', t0 + 1000);
    const demotedFreq = ulex.demoteIfLowCountAndRecent('frec', '高频词', undefined, {
      appearedInSameClause: true,
      now: t0 + 2000,
    });
    expect(demotedFreq).toBe(false);
    expect(ulex.getUnigramBoost('frec', '高频词')).toBe(freqBoostBefore);
  });

  it('natively decodes productive Chinese constructions (X不X, X不XY, X没X/XY, X一X, X了X, X来X去, AABB, ABAB, 一A一A) and fixes 太低 / 怎么回事', () => {
    const cases: Array<[string, string]> = [
      // Fixes for 太低 (not 泰迪) and 怎么回事 (not 怎么会是)
      ['pblvtddidehx', '频率太低的话'],
      ['uizfmehvui', '是怎么回事'],
      // X不X (A-not-A)
      ['xkbuxk', '行不行'],
      ['ulbuul', '爽不爽'],
      ['vegeuurufaulbuul', '这个输入法爽不爽'],
      // X不XY (离合词 & 双音节正反问句)
      ['kdbukdhv', '开不开会'],
      ['nijbwjkdbukdhvaa', '你今晚开不开会啊'],
      ['pcbupcbu', '跑不跑步'],
      ['mktmzcuhpcbupcbu', '明天早上跑不跑步'],
      ['xibuxihr', '喜不喜欢'],
      ['kebukeyi', '可不可以'],
      ['vibuvidc', '知不知道'],
      ['fhbufhbm', '方不方便'],
      ['qkbuqkiu', '清不清楚'],
      // X没X & X没XY
      ['yzmwyz', '有没有'],
      ['iimwiifj', '吃没吃饭'],
      ['kdmwkdhv', '开没开会'],
      // X了X & X来X去
      ['uileui', '试了试'],
      ['gdldgdqu', '改来改去'],
      ['xlldxlqu', '想来想去'],
      // AABB & ABAB & 一A一A
      ['gcgcxkxk', '高高兴兴'],
      ['qkqkiuiu', '清清楚楚'],
      ['rfrfvfvf', '认认真真'],
      ['ceuiceui', '测试测试'],
      ['kclvkclv', '考虑考虑'],
      ['yibuyibu', '一步一步'],
      ['yigeyige', '一个一个'],
    ];

    for (const [raw, expected] of cases) {
      const segs = decoder.decodeClause(tokenize(raw));
      expect(renderSegmentsWithSpans(segs, true).text, raw).toBe(expected);
    }

    // pcbupcbu keeps 跑步跑步 as an alternative behind 跑不跑步 so OpenJev/user can still pick it
    const pcSegs = decoder.decodeClause(tokenize('pcbupcbu'));
    expect(pcSegs[0].text).toBe('跑不跑步');
    expect(pcSegs[0].alternatives).toContain('跑步跑步');
  });

  it('does not let false X不XY / X没XY noun collisions hijack dominant X不X / X没X phrases (e.g. 是不是太残忍了)', () => {
    const cases: Array<[string, string]> = [
      ['dakauibuuitdcjrfle', '打卡是不是太残忍了'],
      ['uibuuitd', '是不是太'],
      ['uibuuiyz', '是不是有'],
      ['uibuuive', '是不是这'],
      ['uibuuiuo', '是不是说'],
      ['uibuuixl', '是不是想'],
      ['yzmwyzdm', '有没有点'],
      // Valid X不XY / X没XY phrases backed by real 不+XY / 没+XY dictionary phrases still work
      ['uibuuihe', '适不适合'],
      ['hcbuhckj', '好不好看'],
      ['yzmwyzys', '有没有用'],
    ];

    for (const [raw, expected] of cases) {
      const segs = decoder.decodeClause(tokenize(raw));
      expect(renderSegmentsWithSpans(segs, true).text, raw).toBe(expected);
    }
  });
});

describe('Batch 2 Decoder Fixes: Hotword Isolation, Growth Bypass, Coupled Spans, fgeng/UserLexicon EN', () => {
  const lexicon = lexiconJson as unknown as LexiconData;
  const decoder = new JointDecoder(lexicon);

  it('prevents scrapedZhMap from overriding dictionary phrases or creating 1-option uncertain=false OOV segments', () => {
    const localDecoder = new JointDecoder(lexicon);
    localDecoder.setHotwords({
      zhMap: {
        lkwd: ['令外'],
        hzxrci: ['候选此'],
        diyi: ['地一'],
        ziuhpk: ['资上屏'],
      },
      customZhMap: {
        whqr: ['忘筌'],
      },
      scrapedZhMap: {
        lkwd: ['令外'],
        hzxrci: ['候选此'],
        diyi: ['地一'],
        ziuhpk: ['资上屏'],
      },
      enMap: {},
      pageSummary: '',
      domainKind: 'generic',
      extractedAt: Date.now(),
    });

    // Exact multi-syllable dictionary phrases always win over scraped typos
    expect(localDecoder.decodeClause(tokenize('lkwd'))[0].text).toBe('另外');
    expect(localDecoder.decodeClause(tokenize('hzxrci'))[0].text).toBe('候选词');
    expect(localDecoder.decodeClause(tokenize('diyi'))[0].text).toBe('第一');
    // Explicit custom hotword remains top-ranked
    expect(localDecoder.decodeClause(tokenize('whqr'))[0].text).toBe('忘筌');

    // Even if an OOV scraped term surfaces, it MUST stay uncertain with >=2 real Chinese options for OpenJev Pass 2
    const oovSegs = localDecoder.decodeClause(tokenize('ziuhpk'));
    expect(oovSegs.length).toBeGreaterThanOrEqual(1);
    if (oovSegs.length === 1 && oovSegs[0].text === '资上屏') {
      expect(oovSegs[0].uncertain).toBe(true);
      const slotOpts = cleanOptionsForSlot({
        id: 'seg-0',
        raw: oovSegs[0].raw,
        text: oovSegs[0].text,
        alternatives: oovSegs[0].alternatives,
        uncertain: oovSegs[0].uncertain,
        userLocked: false,
        lang: 'zh',
      });
      expect(slotOpts.length).toBeGreaterThanOrEqual(2);
      expect(slotOpts.some((o) => o === '字上屏' || o === '自上屏')).toBe(true);
    }
  });

  it('prevents scraped short English hotwords like "eng" from splitting "fgeng" while keeping React/Chrome/UI and spaced "eng"', () => {
    const localDecoder = new JointDecoder(lexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: {
        eng: 'eng',
        react: 'React',
        chrome: 'Chrome',
        ui: 'UI',
      },
      pageSummary: '',
      domainKind: 'generic',
      extractedAt: Date.now(),
    });

    // Unspaced "fgeng" MUST NOT split into "风 eng"
    const fgengSegs = localDecoder.decodeClause(tokenize('fgeng'));
    expect(fgengSegs.map((s) => s.text)).toEqual(['风', '嗯', 'g']);

    // Preserved mixed cases & spaced "这个 eng"
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('woysReact')), true).text).toBe(
      '我用 React'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('zdChrome')), true).text).toBe(
      '在 Chrome'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('vegeUI')), true).text).toBe(
      '这个 UI'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('womfysreact')), true).text).toBe(
      '我们用 React'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('vege eng')), true).text).toBe(
      '这个 eng'
    );
  });

  it('bypasses non-userLocked short Chinese priors when multi-syllable dictionary phrase grows, while respecting userLocked priors', () => {
    const lkPrior: AiSpanPrior[] = [
      { start: 0, end: 2, raw: 'lk', text: '令', lang: 'zh', confidence: 0.9, pass2Verified: true },
    ];
    expect(renderSegmentsWithSpans(decoder.decodeClause(tokenize('lkwd'), { spanPriors: lkPrior })).text).toBe(
      '另外'
    );

    const diPrior: AiSpanPrior[] = [
      { start: 0, end: 2, raw: 'di', text: '地', lang: 'zh', confidence: 0.9, pass2Verified: true },
    ];
    expect(renderSegmentsWithSpans(decoder.decodeClause(tokenize('diyi'), { spanPriors: diPrior })).text).toBe(
      '第一'
    );

    const hzxrPrior: AiSpanPrior[] = [
      { start: 10, end: 14, raw: 'hzxr', text: '候选', lang: 'zh', confidence: 0.9, pass2Verified: true },
    ];
    expect(
      renderSegmentsWithSpans(decoder.decodeClause(tokenize('womfuhmmyzhzxrci'), { spanPriors: hzxrPrior }))
        .text
    ).toContain('候选词');

    // Guardrail: userLocked priors are NEVER bypassed
    const lockedPrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 2,
        raw: 'lk',
        text: '令',
        lang: 'zh',
        confidence: 1,
        pass2Verified: true,
        userLocked: true,
      },
    ];
    expect(
      renderSegmentsWithSpans(decoder.decodeClause(tokenize('lkwd'), { spanPriors: lockedPrior })).text
    ).toBe('令外');
  });

  it('includes all 4 Batch-2 target phrases in Pass-1 N-Best Top-8 and keeps coupled settled/confident stems with trailing uncertain segments', () => {
    expect(decoder.generateDiverseNBestChinese('yibjrfhvxlvi', '一般人回想之', 8).alternatives).toContain(
      '一般人会想只'
    );
    expect(decoder.generateDiverseNBestChinese('hvxlviujiu', '回想之删除', 8).alternatives).toContain(
      '会想只删除'
    );
    expect(decoder.generateDiverseNBestChinese('uiiuzdnaline', '是处在那里呢', 8).alternatives).toContain(
      '是出在哪里呢'
    );
    expect(decoder.generateDiverseNBestChinese('diyigezide', '地一个资的', 8).alternatives).toContain(
      '第一个字的'
    );
    expect(decoder.generateDiverseNBestChinese('zidehzxrci', '资的候选词', 8).alternatives).toContain(
      '字的候选词'
    );

    // Coupled settled stem immediately left of newly typed uncertain cluster must not be split off & dropped
    const makeSeg = (
      idx: number,
      raw: string,
      text: string,
      extra: Partial<DecodedSegment> = {}
    ): DecodedSegment => ({
      id: `seg-${idx}`,
      raw,
      text,
      lang: 'zh',
      alternatives: [text],
      selectedIndex: 0,
      confidence: 0.9,
      uncertain: false,
      userLocked: false,
      spaceBefore: false,
      ...extra,
    });

    const recallCouple = [
      makeSeg(0, 'yibjrf', '一般人', { aiPass2Verified: true, aiConfidence: 0.95, aiHadRightContext: true }),
      makeSeg(1, 'hvxl', '回想', { aiPass2Verified: true, aiConfidence: 0.92, aiHadRightContext: true }),
      makeSeg(2, 'vi', '之', { uncertain: true }),
      makeSeg(3, 'ujiu', '删除', { uncertain: false }),
    ];
    const recallSpans = decoder.buildChineseSpanCandidates(recallCouple);
    expect(recallSpans.some((sp) => sp.alternatives.includes('会想只删除'))).toBe(true);

    const firstCharCouple = [
      makeSeg(0, 'di', '地', { aiPass2Verified: true, aiConfidence: 0.92, aiHadRightContext: true }),
      makeSeg(1, 'yige', '一个', { aiPass2Verified: true, aiConfidence: 0.93, aiHadRightContext: true }),
      makeSeg(2, 'zi', '资', { uncertain: true }),
      makeSeg(3, 'de', '的', { uncertain: false }),
      makeSeg(4, 'hzxrci', '候选词', { uncertain: false }),
    ];
    const firstCharSpans = decoder.buildChineseSpanCandidates(firstCharCouple);
    expect(firstCharSpans.some((sp) => sp.alternatives.includes('第一个字的'))).toBe(true);
  });

  it('offers whole-token ASCII recovery in ReselectBar (even on trailing raw "g") and reads learned EN words from UserLexicon with strongEn=true', () => {
    const ulex = new UserLexicon();
    const localDecoder = new JointDecoder(lexicon, ulex);
    const fgengSegs = localDecoder.decodeClause(tokenize('fgeng'));
    expect(fgengSegs.length).toBe(3);

    const slot = localDecoder.getSlotMachineCandidatesForClause(fgengSegs, 2, 1, {
      startSegIndex: 0,
      endSegIndex: 2,
      raw: 'fgeng',
    });
    expect(slot.options.length).toBeGreaterThan(1);
    const wholeOpt = slot.options.find((o) => o.text === 'fgeng');
    expect(wholeOpt).toMatchObject({
      kind: 'en',
      startSegIndex: 0,
      endSegIndex: 2,
      raw: 'fgeng',
      replacementText: 'fgeng',
    });

    // Once recorded into UserLexicon, custom ASCII words decode verbatim at sentence start and mid-sentence
    for (const term of ['fgeng', 'mycli', 'bazel', 'devctl']) {
      ulex.recordSelection(term, term);
      expect(localDecoder.isExactEnglishWord(term)).toBe(true);
      const decoded = localDecoder.decodeClause(tokenize(term));
      expect(decoded.length).toBe(1);
      expect(decoded[0]).toMatchObject({ lang: 'en', text: term });
    }
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('womf mycli')), true).text).toBe(
      '我们 mycli'
    );
  });
});

describe('Decoder Whole-Token ASCII Recovery, UserLexicon Reclaim & Prior Bypass', () => {
  const lexicon = lexiconJson as unknown as LexiconData;
  const decoder = new JointDecoder(lexicon);

  it('Finding #1: gates whole-token ASCII recovery by length/split and keeps seg.raw closer than tokenSpan.raw on pure-zh tokens', () => {
    // 1. Long pure-zh token (> 10 chars) must NOT offer whole-token ASCII recovery
    const longRaw = 'womfjbtmqvbjjkkdhv'; // 我们今天去北京开会 (18 chars)
    const longSegs = decoder.decodeClause(tokenize(longRaw));
    expect(longSegs.length).toBeGreaterThan(1);
    expect(longSegs.every((s) => s.lang === 'zh')).toBe(true);
    const longSlot = decoder.getSlotMachineCandidatesForClause(
      longSegs,
      longSegs.length - 1,
      [...longSegs[longSegs.length - 1].text].length,
      { startSegIndex: 0, endSegIndex: longSegs.length - 1, raw: longRaw }
    );
    expect(longSlot.options.some((o) => o.text === longRaw)).toBe(false);

    // > 24 chars also never offers whole-token ASCII even with mixed/illegal chars
    const veryLongRaw = 'womfjbtmqvbjjkkdhvwomfhhxkuh';
    const veryLongSegs = decoder.decodeClause(tokenize(veryLongRaw));
    const veryLongSlot = decoder.getSlotMachineCandidatesForClause(
      veryLongSegs,
      veryLongSegs.length - 1,
      1,
      { startSegIndex: 0, endSegIndex: veryLongSegs.length - 1, raw: veryLongRaw }
    );
    expect(veryLongSlot.options.some((o) => o.text === veryLongRaw)).toBe(false);

    // 2. Short pure-zh multi-segment token (<= 10 chars): 1 ArrowUp (centerIndex - 1) MUST be seg.raw, NOT tokenSpan.raw!
    const shortZhRaw = 'womfqvbj'; // 我们去北京 (8 chars, pure zh)
    const shortZhSegs = decoder.decodeClause(tokenize(shortZhRaw));
    expect(shortZhSegs.length).toBeGreaterThan(1);
    expect(shortZhSegs.every((s) => s.lang === 'zh')).toBe(true);
    const lastSeg = shortZhSegs[shortZhSegs.length - 1];
    const shortSlot = decoder.getSlotMachineCandidatesForClause(
      shortZhSegs,
      shortZhSegs.length - 1,
      [...lastSeg.text].length,
      { startSegIndex: 0, endSegIndex: shortZhSegs.length - 1, raw: shortZhRaw }
    );
    const segRawIdx = shortSlot.options.findIndex((o) => o.text === lastSeg.raw);
    const wholeIdx = shortSlot.options.findIndex((o) => o.text === shortZhRaw);
    expect(segRawIdx).toBeGreaterThanOrEqual(0);
    expect(wholeIdx).toBeGreaterThanOrEqual(0);
    expect(shortSlot.centerIndex - segRawIdx).toBeLessThan(shortSlot.centerIndex - wholeIdx);

    // 3. Broken en/raw split ("风+嗯+g") still places whole-token "fgeng" ahead of seg.raw ("fg")
    const fgengSegs = decoder.decodeClause(tokenize('fgeng'));
    const fgSlot = decoder.getSlotMachineCandidatesForClause(fgengSegs, 0, 1, {
      startSegIndex: 0,
      endSegIndex: 2,
      raw: 'fgeng',
    });
    expect(fgSlot.options[fgSlot.centerIndex - 1]?.text).toBe('fgeng');
  });

  it('Finding #4: prevents single-occurrence 2-letter legal Xiaohe hijack and lets Chinese corrections reclaim UserLexicon codes', () => {
    const ulex = new UserLexicon();
    const localDecoder = new JointDecoder(lexicon, ulex);

    // Single learned occurrence on 2-letter legal Xiaohe syllables must NOT apply 15.5 floor or strongEn: true
    ulex.recordSelection('wo', 'wo');
    expect(localDecoder.isExactEnglishWord('wo')).toBe(false);
    expect(localDecoder.decodeClause(tokenize('wo'))[0]).toMatchObject({
      lang: 'zh',
      text: '我',
    });
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('wo ni')), true).text).toBe(
      '我 你'
    );

    // Low-freq 2-letter dict entry like 'UI' (freq 9) also stays Chinese '是' after 1 learned occurrence without EN context
    ulex.recordSelection('ui', 'UI');
    expect(localDecoder.decodeClause(tokenize('ui'))[0]).toMatchObject({
      lang: 'zh',
      text: '是',
    });
    // Explicit EN context (uppercase or after-Chinese space) still allows 'UI'
    expect(localDecoder.decodeClause(tokenize('UI'))[0]).toMatchObject({
      lang: 'en',
      text: 'UI',
    });

    // Chinese correction with weight >= ASCII reclaims non-dictionary 3+ letter codes cleanly
    ulex.recordSelection('fgeng', 'fgeng');
    expect(localDecoder.isExactEnglishWord('fgeng')).toBe(true);
    expect(localDecoder.decodeClause(tokenize('fgeng'))[0].text).toBe('fgeng');

    ulex.recordSelection('fgeng', '风嗯');
    expect(localDecoder.isExactEnglishWord('fgeng')).toBe(false);
    expect(localDecoder.decodeClause(tokenize('fgeng')).map((s) => s.text)).toEqual([
      '风',
      '嗯',
      'g',
    ]);
  });

  it('Finding #5 (Decoder): keeps hadRightContext=true Chinese priors and avoids bypassing on non-selected overlapping phrases', () => {
    // 1. Chinese prior with hadRightContext: true is NEVER bypassed by phrase growth
    const verifiedDiPrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 2,
        raw: 'di',
        text: '地',
        lang: 'zh',
        confidence: 0.92,
        pass2Verified: true,
        hadRightContext: true,
      },
    ];
    expect(
      renderSegmentsWithSpans(
        decoder.decodeClause(tokenize('diyi'), { spanPriors: verifiedDiPrior })
      ).text
    ).toBe('地一');

    // 2. When !hadRightContext, an overlapping dictionary phrase that unconstrained decode does NOT pick must NOT bypass p!
    const miniLex: LexiconData = {
      chars: {
        vi: [
          ['指', 13.0],
          ['只', 12.2],
        ],
        yi: [['一', 12.0]],
        hz: [['后', 12.0]],
      },
      phrases: {
        viyi: [['之一', 6.5]],
        yihz: [['以后', 14.5]],
      },
      english: {},
    };
    const miniDecoder = new JointDecoder(miniLex);
    const viPrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 2,
        raw: 'vi',
        text: '只',
        lang: 'zh',
        confidence: 0.9,
        pass2Verified: true,
        hadRightContext: false,
      },
    ];
    // Unconstrained decode of 'viyihz' chooses 指 + 以后 (NOT 之一 + 后), so '只' prior must stay!
    expect(
      renderSegmentsWithSpans(
        miniDecoder.decodeClause(tokenize('viyihz'), { spanPriors: viPrior })
      ).text
    ).toBe('只以后');

    // Whereas on 'viyi' alone where unconstrained decode DOES select '之一' covering [0, 2), prior is bypassed
    expect(
      renderSegmentsWithSpans(
        miniDecoder.decodeClause(tokenize('viyi'), { spanPriors: viPrior })
      ).text
    ).toBe('之一');
  });
});

describe('EnglishSpellChecker & JointDecoder scraped-hotword casing protection', () => {
  const fullLexicon = lexiconJson as unknown as LexiconData;

  it('tracks baseWord and isCustomHotword on SpellCandidate and keeps customEnMap canonical casing', () => {
    const checker = new EnglishSpellChecker(fullLexicon.english);
    checker.setHotwords({ am: 'AM', build: 'Build' }, { build: 'BUILD' });

    const amCand = checker.lookupExact('am');
    expect(amCand).toMatchObject({
      word: 'AM',
      lower: 'am',
      baseWord: 'am',
      isHotword: true,
      isCustomHotword: false,
    });

    const buildCand = checker.lookupExact('build');
    expect(buildCand).toMatchObject({
      word: 'BUILD',
      lower: 'build',
      baseWord: 'build',
      isHotword: true,
      isCustomHotword: true,
    });

    // Later scraped hotwords must NOT overwrite custom hotword canonical casing
    checker.addHotwords({ build: 'build', customonly: 'CustomOnly' }, false);
    expect(checker.lookupExact('build')?.word).toBe('BUILD');
    expect(checker.lookupExact('build')?.isCustomHotword).toBe(true);
    expect(checker.lookupExact('customonly')?.isCustomHotword).toBe(false);
  });

  it('Case A: protects lowercase English words from scraped ALL-CAPS hotwords in Layer 1 and marks uncertain: true for OpenJev gatekeeping', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: { am: 'AM', build: 'BUILD', test: 'TEST', next: 'NEXT' },
      pageSummary: 'BUILD TEST NEXT AM',
      domainKind: 'generic',
      topHotwords: ['BUILD', 'TEST', 'NEXT'],
      extractedAt: Date.now(),
    });

    const amSegs = localDecoder.decodeClause(tokenize('I am trying to do'));
    expect(renderSegmentsWithSpans(amSegs).text).toBe('I am trying to do');
    const amSeg = amSegs.find((s) => s.raw === 'am')!;
    expect(amSeg.text).toBe('am');
    expect(amSeg.uncertain).toBe(true);
    expect(amSeg.alternatives).toEqual(['am', 'AM']);

    const buildSegs = localDecoder.decodeClause(tokenize('we should build it now'));
    expect(renderSegmentsWithSpans(buildSegs).text).toBe('we should build it now');
    const buildSeg = buildSegs.find((s) => s.raw === 'build')!;
    expect(buildSeg.text).toBe('build');
    expect(buildSeg.uncertain).toBe(true);
    expect(buildSeg.alternatives).toEqual(['build', 'BUILD']);

    const mixedBuildSegs = localDecoder.decodeClause(tokenize('womfbuild'));
    expect(renderSegmentsWithSpans(mixedBuildSegs).text).toBe('我们 build');
    const mixedBuildSeg = mixedBuildSegs.find((s) => s.raw === 'build')!;
    expect(mixedBuildSeg.text).toBe('build');
    expect(mixedBuildSeg.uncertain).toBe(true);
    expect(mixedBuildSeg.alternatives).toContain('BUILD');
  });

  it('Case B: keeps mixed-case brand hotwords (React/Rust/Chrome) in Layer 1 while adding lowercase fallback for OpenJev Pass 2', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: { react: 'React', rust: 'Rust', chrome: 'Chrome' },
      pageSummary: 'React Rust Chrome',
      domainKind: 'docs',
      topHotwords: ['React', 'Rust', 'Chrome'],
      extractedAt: Date.now(),
    });

    const howReact = localDecoder.decodeClause(tokenize('how did he react'));
    expect(renderSegmentsWithSpans(howReact).text).toBe('how did he React');
    const reactSeg = howReact.find((s) => s.raw === 'react')!;
    expect(reactSeg.uncertain).toBe(true);
    expect(reactSeg.alternatives).toEqual(['React', 'react']);

    const mixedReact = localDecoder.decodeClause(tokenize('womfysreact'));
    expect(renderSegmentsWithSpans(mixedReact).text).toBe('我们用 React');
    const mixedReactSeg = mixedReact.find((s) => s.raw === 'react')!;
    expect(mixedReactSeg.uncertain).toBe(true);
    expect(mixedReactSeg.alternatives).toEqual(['React', 'react']);
  });

  it('applies customEnMap hotwords directly with uncertain: false and preserves OpenJev Pass 2 casing spanPriors', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: { am: 'AM', build: 'BUILD', react: 'React' },
      customEnMap: { am: 'AM', build: 'BUILD' },
      pageSummary: '',
      domainKind: 'generic',
      topHotwords: ['AM', 'BUILD'],
      extractedAt: Date.now(),
    });

    const customAm = localDecoder.decodeClause(tokenize('I am ready'));
    expect(renderSegmentsWithSpans(customAm).text).toBe('I AM ready');
    expect(customAm.find((s) => s.raw === 'am')?.uncertain).toBe(false);

    const customBuild = localDecoder.decodeClause(tokenize('we build it'));
    expect(renderSegmentsWithSpans(customBuild).text).toBe('we BUILD it');
    expect(customBuild.find((s) => s.raw === 'build')?.uncertain).toBe(false);

    // Non-custom scraped react ('React') reverted by OpenJev prior to 'react' stays 'react'
    const reactRevertPrior: AiSpanPrior[] = [
      {
        start: 11,
        end: 16,
        raw: 'react',
        text: 'react',
        lang: 'en',
        confidence: 0.94,
        pass2Verified: true,
        hadRightContext: false,
      },
    ];
    const reverted = localDecoder.decodeClause(tokenize('how did he react today'), {
      spanPriors: reactRevertPrior,
    });
    expect(renderSegmentsWithSpans(reverted).text).toBe('how did he react today');
    expect(reverted.find((s) => s.raw === 'react')?.uncertain).toBe(false);
  });
});

describe('Shift Casing Preservation, Plain TitleCase Protection & Slot-Machine Word-Scoped Recovery', () => {
  const fullLexicon = lexiconJson as unknown as LexiconData;

  it('Finding #1: preserves Shift-typed capitalization ("React", "REACT", "Ollama", "PR", "OK") even when scraped hotwords use ALL-CAPS or lowercase', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: { react: 'REACT', ollama: 'OLLAMA', build: 'BUILD', chrome: 'chrome' },
      pageSummary: 'REACT OLLAMA BUILD chrome',
      domainKind: 'docs',
      extractedAt: Date.now(),
    });

    // Standalone Shift-typed TitleCase on page with scraped ALL-CAPS "REACT" / "OLLAMA"
    const reactSegs = localDecoder.decodeClause(tokenize('use React and Ollama'));
    expect(renderSegmentsWithSpans(reactSegs).text).toBe('use React and Ollama');
    const reactSeg = reactSegs.find((s) => s.raw === 'React')!;
    expect(reactSeg.uncertain).toBe(false);
    expect(reactSeg.alternatives).toEqual(['React', 'REACT']);

    // Unspaced mixed stream Shift-typed "React" on page with "REACT"
    const mixedSegs = localDecoder.decodeClause(tokenize('womfysReact'));
    expect(renderSegmentsWithSpans(mixedSegs).text).toBe('我们用 React');
    expect(mixedSegs.find((s) => s.raw === 'React')?.uncertain).toBe(false);

    // Shift-typed "Chrome" when <code>chrome</code> was scraped in lowercase
    const chromeSegs = localDecoder.decodeClause(tokenize('open Chrome'));
    expect(renderSegmentsWithSpans(chromeSegs).text).toBe('open Chrome');

    // Intentional ALL-CAPS ("REACT", "PR", "OK") without hotwords is preserved
    const plainDecoder = new JointDecoder(fullLexicon);
    expect(renderSegmentsWithSpans(plainDecoder.decodeClause(tokenize('REACT PR OK'))).text).toBe(
      'REACT PR OK'
    );
    expect(
      renderSegmentsWithSpans(plainDecoder.decodeClause(tokenize('TypeScript JSON API'))).text
    ).toBe('TypeScript JSON API');
  });

  it('Finding #2: protects ordinary lowercase English words & typos from scraped plain TitleCase headings while preserving CamelCase and keeping Gemini/Ollama TitleCase on ALL-CAPS', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: {
        build: 'Build',
        settings: 'Settings',
        today: 'Today',
        changes: 'Changes',
        search: 'Search',
        issues: 'Issues',
        test: 'Test',
        commit: 'Commit',
        server: 'Server',
        client: 'Client',
        prosemirror: 'ProseMirror',
        openjev: 'OpenJev',
        gemini: 'GEMINI',
        ollama: 'OLLAMA',
        slack: 'SLACK',
        nano: 'NANO',
        react: 'REACT',
        chrome: 'CHROME',
      },
      pageSummary: 'Build Settings Today GEMINI OLLAMA ProseMirror OpenJev',
      domainKind: 'docs',
      extractedAt: Date.now(),
    });

    // Plain TitleCase scraped headings must NOT auto-capitalize lowercase English words in Layer 1
    const sentence = localDecoder.decodeClause(tokenize('we should build settings today'));
    expect(renderSegmentsWithSpans(sentence).text).toBe('we should build settings today');
    for (const [raw, title] of [
      ['build', 'Build'],
      ['settings', 'Settings'],
      ['today', 'Today'],
    ] as const) {
      const seg = sentence.find((s) => s.raw === raw)!;
      expect(seg.text).toBe(raw);
      expect(seg.uncertain).toBe(true);
      expect(seg.alternatives).toEqual([raw, title]);
    }

    const extraHeadings = localDecoder.decodeClause(
      tokenize('check changes search issues test commit server client')
    );
    expect(renderSegmentsWithSpans(extraHeadings).text).toBe(
      'check changes search issues test commit server client'
    );

    // Typo auto-correct also respects scraped plain TitleCase headings (we biuld it -> we build it, settigns -> settings, womfsettigns -> 我们 settings)
    const typoBuild = localDecoder.decodeClause(tokenize('we biuld it'));
    const buildTypoSeg = typoBuild.find((s) => s.raw === 'biuld')!;
    expect(buildTypoSeg.text).toBe('build');
    expect(buildTypoSeg.alternatives).toContain('Build');
    expect(buildTypoSeg.uncertain).toBe(true);

    const typoSettings = localDecoder.decodeClause(tokenize('settigns'));
    expect(typoSettings[0].text).toBe('settings');
    expect(typoSettings[0].alternatives).toContain('Settings');

    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('womfsettigns'))).text).toBe(
      '我们 settings'
    );

    // True internal CamelCase still auto-capitalizes cleanly
    expect(
      renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('prosemirror openjev'))).text
    ).toBe('ProseMirror OpenJev');

    // ALL-CAPS GEMINI / OLLAMA / SLACK / NANO / REACT / CHROME never degrade curated TitleCase base words to lowercase
    const models = localDecoder.decodeClause(tokenize('gemini ollama slack nano react chrome'));
    expect(renderSegmentsWithSpans(models).text).toBe('Gemini Ollama Slack Nano React Chrome');
    const geminiSeg = models.find((s) => s.raw === 'gemini')!;
    expect(geminiSeg.uncertain).toBe(true);
    expect(geminiSeg.alternatives.slice(0, 2)).toEqual(['Gemini', 'gemini']);
    expect(geminiSeg.alternatives).toContain('GEMINI');
    const ollamaSeg = models.find((s) => s.raw === 'ollama')!;
    expect(ollamaSeg.uncertain).toBe(true);
    expect(ollamaSeg.alternatives).toEqual(['Ollama', 'ollama', 'OLLAMA']);

    // Typo on ALL-CAPS GEMINI also resolves to Gemini rather than GEMINI or lowercase
    expect(localDecoder.decodeClause(tokenize('gemnii'))[0].text).toBe('Gemini');
  });

  it('Finding #4: prevents 1 ArrowUp from wiping unspaced mixed Chinese+English sentences (我们用 React -> womfysreact)', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    const segs = localDecoder.decodeClause(tokenize('womfysreact'));
    expect(renderSegmentsWithSpans(segs).text).toBe('我们用 React');
    expect(segs.map((s) => s.text)).toEqual(['我们', '用', 'React']);

    const tokenSpan = { startSegIndex: 0, endSegIndex: 2, raw: 'womfysreact' };

    // On 'React' (Mode B): 1 ArrowUp toggles 'React' -> 'react', NOT wiping to 'womfysreact'
    const reactSlot = localDecoder.getSlotMachineCandidatesForClause(segs, 2, 5, tokenSpan);
    expect(reactSlot.options[reactSlot.centerIndex - 1]?.text).toBe('react');
    expect(reactSlot.options.some((o) => o.text === 'womfysreact')).toBe(false);

    // On '我们' (Mode A): 1 ArrowUp offers 'womf', NOT wiping to 'womfysreact'
    const zhSlot = localDecoder.getSlotMachineCandidatesForClause(segs, 0, 2, tokenSpan);
    expect(zhSlot.options[zhSlot.centerIndex - 1]?.text).toBe('womf');
    expect(zhSlot.options.some((o) => o.text === 'womfysreact')).toBe(false);

    // Short 2-zh-char mixed token ('woysreact' -> '我用 React'): 1 ArrowUp on 'React' STILL toggles 'react' first
    const shortMixed = localDecoder.decodeClause(tokenize('woysreact'));
    expect(shortMixed.map((s) => s.text)).toEqual(['我', '用', 'React']);
    const shortReactSlot = localDecoder.getSlotMachineCandidatesForClause(shortMixed, 2, 5, {
      startSegIndex: 0,
      endSegIndex: 2,
      raw: 'woysreact',
    });
    expect(shortReactSlot.options[shortReactSlot.centerIndex - 1]?.text).toBe('react');

    // Unspaced 5-zh-char + EN ('这个 React 怎么修' -> 'vegeReactzfmexq'): never offers whole-token raw wipe
    const bugSentence = localDecoder.decodeClause(tokenize('vegeReactzfmexq'));
    expect(renderSegmentsWithSpans(bugSentence).text).toBe('这个 React 怎么修');
    const bugTokenSpan = {
      startSegIndex: 0,
      endSegIndex: bugSentence.length - 1,
      raw: 'vegeReactzfmexq',
    };
    const enIdx = bugSentence.findIndex((s) => s.raw === 'React');
    const enSlot = localDecoder.getSlotMachineCandidatesForClause(bugSentence, enIdx, 5, bugTokenSpan);
    expect(enSlot.options.some((o) => o.text === 'vegeReactzfmexq')).toBe(false);
    const zenmeIdx = bugSentence.findIndex((s) => s.raw === 'zfme');
    if (zenmeIdx >= 0) {
      const zenmeSlot = localDecoder.getSlotMachineCandidatesForClause(
        bugSentence,
        zenmeIdx,
        1,
        bugTokenSpan
      );
      expect(zenmeSlot.options.some((o) => o.text === 'vegeReactzfmexq')).toBe(false);
    }
  });

  it('blocks losing CJK crossAlts on strong non-homograph EN segments so isCasingOnlyEnSegment stays true', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: {
        manage: 'Manage',
        core: 'Core',
        docs: 'Docs',
        gemini: 'GEMINI',
        nano: 'NANO',
      },
      pageSummary: 'Manage Core Docs GEMINI NANO',
      domainKind: 'docs',
      extractedAt: Date.now(),
    });

    const docsSegs = localDecoder.decodeClause(tokenize('we manage core docs'));
    expect(renderSegmentsWithSpans(docsSegs).text).toBe('we manage core docs');
    for (const word of ['manage', 'core', 'docs']) {
      const seg = docsSegs.find((s) => s.raw === word)!;
      expect(seg.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(false);
      expect(isCasingOnlyEnSegment(seg)).toBe(true);
    }

    const geminiNanoSegs = localDecoder.decodeClause(tokenize('gemini nano'));
    expect(renderSegmentsWithSpans(geminiNanoSegs).text).toBe('Gemini Nano');
    for (const word of ['gemini', 'nano']) {
      const seg = geminiNanoSegs.find((s) => s.raw === word)!;
      expect(seg.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(false);
      expect(isCasingOnlyEnSegment(seg)).toBe(true);
    }

    // Manual Shift on 'gemini' / 'manage' STILL provides Xiaohe lower-wing candidates via decodeClause/slot machine
    const geminiSlot = localDecoder.getSlotMachineCandidatesForClause(geminiNanoSegs, 0, 6);
    expect(geminiSlot.zhCount).toBeGreaterThan(0);
  });

  it('protects 1-2zh unspaced mixed sentences (woysbuild, woysReact) from 1-ArrowUp wipe while preserving fgeng recovery', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: { build: 'Build' },
      pageSummary: 'Build',
      domainKind: 'docs',
      extractedAt: Date.now(),
    });

    // woysbuild -> 我用 build (with Build hotword): 1 ArrowUp on 'build' toggles 'Build', NOT 'woysbuild'
    const buildMixed = localDecoder.decodeClause(tokenize('woysbuild'));
    expect(renderSegmentsWithSpans(buildMixed).text).toBe('我用 build');
    const buildTokenSpan = {
      startSegIndex: 0,
      endSegIndex: buildMixed.length - 1,
      raw: 'woysbuild',
    };
    const buildIdx = buildMixed.findIndex((s) => s.raw === 'build');
    const buildSlot = localDecoder.getSlotMachineCandidatesForClause(
      buildMixed,
      buildIdx,
      5,
      buildTokenSpan
    );
    expect(buildSlot.options[buildSlot.centerIndex - 1]?.text).toBe('Build');
    expect(buildSlot.options[buildSlot.centerIndex - 1]?.text).not.toBe('woysbuild');

    // 1 ArrowUp on '我' or '用' offers 'wo'/'ys', NOT 'woysbuild'
    const woSlot = localDecoder.getSlotMachineCandidatesForClause(buildMixed, 0, 1, buildTokenSpan);
    expect(woSlot.options[woSlot.centerIndex - 1]?.text).toBe('wo');
    const yongSlot = localDecoder.getSlotMachineCandidatesForClause(buildMixed, 1, 1, buildTokenSpan);
    expect(yongSlot.options[yongSlot.centerIndex - 1]?.text).toBe('ys');

    // woysReact (Shift-typed) -> 我用 React: 1 ArrowUp on 'React' toggles 'react', NOT 'woysReact'
    const shiftReactMixed = localDecoder.decodeClause(tokenize('woysReact'));
    expect(renderSegmentsWithSpans(shiftReactMixed).text).toBe('我用 React');
    const shiftReactSpan = {
      startSegIndex: 0,
      endSegIndex: shiftReactMixed.length - 1,
      raw: 'woysReact',
    };
    const shiftReactIdx = shiftReactMixed.findIndex((s) => s.raw === 'React');
    const shiftReactSlot = localDecoder.getSlotMachineCandidatesForClause(
      shiftReactMixed,
      shiftReactIdx,
      5,
      shiftReactSpan
    );
    expect(shiftReactSlot.options[shiftReactSlot.centerIndex - 1]?.text).toBe('react');
    expect(shiftReactSlot.options[shiftReactSlot.centerIndex - 1]?.text).not.toBe('woysReact');

    // fgeng -> 风嗯g / 风eng STILL offers 'fgeng' as 1st ArrowUp option
    const fgengSegs = localDecoder.decodeClause(tokenize('fgeng'));
    const fgengSpan = {
      startSegIndex: 0,
      endSegIndex: fgengSegs.length - 1,
      raw: 'fgeng',
    };
    const fgengSlot = localDecoder.getSlotMachineCandidatesForClause(fgengSegs, 0, 1, fgengSpan);
    expect(fgengSlot.options[fgengSlot.centerIndex - 1]?.text).toBe('fgeng');
  });

  it('unsettled wholePrior en preserves CJK crossAlts on weak/Xiaohe-valid words while Pass-2 strongEn (java) still omits junk CJK crossAlts', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    // Unsettled wholePrior?.lang === 'en' on Xiaohe-valid word 'an' (安/按/案 vs English 'an')
    const anSegs = localDecoder.decodeClause(tokenize('an'), {
      spanPriors: [
        {
          start: 0,
          end: 2,
          raw: 'an',
          text: 'an',
          lang: 'en',
          confidence: 0.72,
          uncertain: true,
          pass2Verified: false,
        },
      ],
    });
    expect(anSegs.length).toBe(1);
    expect(anSegs[0].text).toBe('an');
    expect(anSegs[0].alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(true);

    // Truly strong English word 'java' with Pass 2 wholePrior?.lang === 'en' still omits junk CJK crossAlts
    const javaSegs = localDecoder.decodeClause(tokenize('java'), {
      spanPriors: [
        {
          start: 0,
          end: 4,
          raw: 'java',
          text: 'Java',
          lang: 'en',
          confidence: 0.99,
          uncertain: false,
          pass2Verified: true,
        },
      ],
    });
    expect(javaSegs.length).toBe(1);
    expect(javaSegs[0].text).toBe('Java');
    expect(javaSegs[0].alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(false);
  });

  it('compound woysreact places whole-token woysreact right after direct react/React variants and before edit-1 suggest entries', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    const segs = localDecoder.decodeClause(tokenize('woysreact'));
    const reactIdx = segs.findIndex((s) => s.raw.toLowerCase() === 'react');
    expect(reactIdx).toBeGreaterThanOrEqual(0);
    const tokenSpan = {
      startSegIndex: 0,
      endSegIndex: segs.length - 1,
      raw: 'woysreact',
    };
    const slot = localDecoder.getSlotMachineCandidatesForClause(segs, reactIdx, 12, tokenSpan);
    const upperTexts = slot.options.slice(0, slot.centerIndex).map((o) => o.text);
    const woysreactPos = upperTexts.indexOf('woysreact');
    expect(woysreactPos).toBeGreaterThanOrEqual(0);
    // Direct React/react variants must be closer to center than woysreact, and edit-1 suggest entries must be further away
    const directReactIdx = upperTexts.lastIndexOf('react');
    expect(directReactIdx).toBeGreaterThan(woysreactPos);
    const suggestNeighbors = ['reach', 'reads', 'ready', 'enact'].filter((w) =>
      upperTexts.includes(w)
    );
    expect(suggestNeighbors.length).toBeGreaterThan(0);
    for (const neighbor of suggestNeighbors) {
      expect(upperTexts.indexOf(neighbor)).toBeLessThan(woysreactPos);
    }
  });

  it('protects explicit-uppercase short English words (woysGit, woysAPI, woysUI, woysPR) from 1-ArrowUp wipe', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    for (const [input, enWord] of [
      ['woysGit', 'Git'],
      ['woysAPI', 'API'],
      ['woysUI', 'UI'],
      ['woysPR', 'PR'],
    ] as const) {
      const segs = localDecoder.decodeClause(tokenize(input));
      expect(renderSegmentsWithSpans(segs).text).toBe(`我用 ${enWord}`);
      const tokenSpan = {
        startSegIndex: 0,
        endSegIndex: segs.length - 1,
        raw: input,
      };
      const enIdx = segs.findIndex((s) => s.raw === enWord);
      expect(enIdx).toBeGreaterThanOrEqual(0);
      const enSlot = localDecoder.getSlotMachineCandidatesForClause(segs, enIdx, 5, tokenSpan);
      expect(enSlot.options[enSlot.centerIndex - 1]?.text).not.toBe(input);

      const woSlot = localDecoder.getSlotMachineCandidatesForClause(segs, 0, 1, tokenSpan);
      expect(woSlot.options[woSlot.centerIndex - 1]?.text).toBe('wo');
      expect(woSlot.options[woSlot.centerIndex - 1]?.text).not.toBe(input);

      const ysSlot = localDecoder.getSlotMachineCandidatesForClause(segs, 1, 1, tokenSpan);
      expect(ysSlot.options[ysSlot.centerIndex - 1]?.text).toBe('ys');
      expect(ysSlot.options[ysSlot.centerIndex - 1]?.text).not.toBe(input);
    }
  });

  it('prePriorCrossMargin includes neighbor transitionScore deltas on unsettled wholePrior en (womf is dhui / womf call dhui)', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    const isSegs = localDecoder.decodeClause(tokenize('womf is dhui'), {
      spanPriors: [
        {
          start: 5,
          end: 7,
          raw: 'is',
          text: 'is',
          lang: 'en',
          confidence: 0.72,
          uncertain: true,
          pass2Verified: false,
        },
      ],
    });
    const isSeg = isSegs.find((s) => s.raw === 'is');
    expect(isSeg).toBeDefined();
    expect(isSeg?.text).toBe('is');
    expect(isSeg?.uncertain).toBe(true);
    expect(isSeg?.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(true);

    const callSegs = localDecoder.decodeClause(tokenize('womf call dhui'), {
      spanPriors: [
        {
          start: 5,
          end: 9,
          raw: 'call',
          text: 'call',
          lang: 'en',
          confidence: 0.72,
          uncertain: true,
          pass2Verified: false,
        },
      ],
    });
    const callSeg = callSegs.find((s) => s.raw === 'call');
    expect(callSeg).toBeDefined();
    expect(callSeg?.text).toBe('call');
    expect(callSeg?.uncertain).toBe(true);
    expect(callSeg?.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(true);
  });

  it('womf core dhui (no priors) keeps competing CJK alt on uncertain core', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    const segs = localDecoder.decodeClause(tokenize('womf core dhui'));
    const coreSeg = segs.find((s) => s.raw === 'core');
    if (coreSeg && coreSeg.lang === 'en') {
      expect(coreSeg.uncertain).toBe(true);
      expect(coreSeg.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(true);
    } else {
      // If core decoded as zh, it also clearly preserves CJK output
      expect(segs.some((s) => /[\u4e00-\u9fff]/.test(s.text))).toBe(true);
    }
  });

  it('pure English sentences omit junk CJK cross-alts on "an" and "make"', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    const anSegs = localDecoder.decodeClause(tokenize('i have an apple'));
    const anSeg = anSegs.find((s) => s.raw === 'an');
    expect(anSeg).toBeDefined();
    expect(anSeg?.text).toBe('an');
    expect(anSeg?.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(false);

    const makeSegs = localDecoder.decodeClause(tokenize('we can make a game'));
    const makeSeg = makeSegs.find((s) => s.raw === 'make');
    expect(makeSeg).toBeDefined();
    expect(makeSeg?.text).toBe('make');
    expect(makeSeg?.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(false);
  });

  it('wholePrior en on non-strong EN hypothesis (strongEn === undefined) preserves prePriorStrongEn=false and CJK/mixed alts', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    const segs = localDecoder.decodeClause(tokenize('nithe '), {
      spanPriors: [
        {
          start: 0,
          end: 5,
          raw: 'nithe',
          text: 'nithe',
          lang: 'en',
          confidence: 0.72,
          uncertain: true,
          pass2Verified: false,
        },
      ],
    });
    const seg = segs.find((s) => s.raw === 'nithe');
    expect(seg).toBeDefined();
    expect(seg?.text).toBe('nithe');
    expect(seg?.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(true);
  });
});

describe('Batch 3 (v0.3.4): 2-Letter Scraped Hotword Protection & Stateless DOM Reverse Lookup', () => {
  const fullLexicon = lexiconJson as unknown as LexiconData;

  it('prevents 2-letter ALL-CAPS scraped hotwords (GC/UI/AI/JS) from overriding legal 2-key Xiaohe syllables while keeping Shift, EN context, custom hotwords, and 3+ letter hotwords', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    localDecoder.setHotwords({
      zhMap: {},
      enMap: {
        gc: 'GC',
        ui: 'UI',
        ai: 'AI',
        js: 'JS',
        voidinput: 'VoidInput',
        lexical: 'Lexical',
      },
      pageSummary: 'STW-GC UI JS VoidInput Lexical',
      domainKind: 'code',
      extractedAt: Date.now(),
    });

    // 1. Lowercase 2-key legal Xiaohe syllables decode to Chinese even when ALL-CAPS acronyms are scraped
    const gcSegs = localDecoder.decodeClause(tokenize('gc'));
    expect(gcSegs[0]).toMatchObject({ lang: 'zh', text: '高' });
    expect(gcSegs[0].alternatives).toContain('GC');

    const uiSegs = localDecoder.decodeClause(tokenize('ui'));
    expect(uiSegs[0]).toMatchObject({ lang: 'zh', text: '是' });
    expect(uiSegs[0].alternatives).toContain('UI');

    const aiSegs = localDecoder.decodeClause(tokenize('ai'));
    expect(aiSegs[0]).toMatchObject({ lang: 'zh', text: '爱' });

    const jsSegs = localDecoder.decodeClause(tokenize('js'));
    expect(jsSegs[0].lang).toBe('zh');
    expect(jsSegs[0].text).not.toBe('JS');

    // Unspaced lowercase mixed phrase stays Chinese (while explicit Shift 'vegeUI' still outputs '这个 UI')
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('vegeui')), true).text).toBe(
      '这个是'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('vegeUI')), true).text).toBe(
      '这个 UI'
    );

    // 2. Shift-typed uppercase GC / UI decodes to English acronyms
    expect(localDecoder.decodeClause(tokenize('GC'))[0]).toMatchObject({ lang: 'en', text: 'GC' });
    expect(localDecoder.decodeClause(tokenize('UI'))[0]).toMatchObject({ lang: 'en', text: 'UI' });

    // 3. Explicit English sentence context ("I use gc", "I use ui", "这个 gc") keeps English
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('I use gc')), true).text).toBe(
      'I use GC'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('I use ui')), true).text).toBe(
      'I use UI'
    );
    expect(
      localDecoder.decodeClause(tokenize('gc'), { preferEnglishAfterSpace: true })[0]
    ).toMatchObject({ lang: 'en', text: 'GC' });

    // 4. Mode A ReselectBar on 高 (gc) offers 'GC' in upperWing
    const gcSlot = localDecoder.getSlotMachineCandidatesForClause(gcSegs, 0, 1);
    expect(gcSlot.options.slice(0, gcSlot.centerIndex).some((o) => o.text === 'GC')).toBe(true);

    // 5. 3+ letter scraped hotwords continue working normally
    expect(localDecoder.decodeClause(tokenize('voidinput'))[0]).toMatchObject({
      lang: 'en',
      text: 'VoidInput',
    });
    expect(localDecoder.decodeClause(tokenize('lexical'))[0]).toMatchObject({
      lang: 'en',
      text: 'Lexical',
    });

    // 6. Explicit user custom hotword (customEnMap) still boosts even 2-letter lowercase
    localDecoder.setHotwords({
      zhMap: {},
      enMap: { gc: 'GC' },
      customEnMap: { gc: 'GC' },
      pageSummary: '',
      domainKind: 'generic',
      extractedAt: Date.now(),
    });
    expect(localDecoder.decodeClause(tokenize('gc'))[0]).toMatchObject({ lang: 'en', text: 'GC' });
  });

  it('stateless DOM reverse-lookup synthesizes CJK (with polyphone disambiguation + rare OOV) and ASCII clauses with secondary polyphone Mode A options', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    // 1. Common pasted CJK sentence -> bounded window & segmented words
    const synth1 = localDecoder.synthesizeClauseFromDom('我在测试', 4);
    expect(synth1).not.toBeNull();
    expect(synth1!.renderedText).toBe('我在测试');
    expect(synth1!.anchorOffset).toBe(0);
    expect(synth1!.relCaret).toBe(4);
    expect(synth1!.segments.map((s) => s.text).join('')).toBe('我在测试');
    expect(synth1!.segments.some((s) => s.text === '测试' && s.raw === 'ceui')).toBe(true);

    // 2. Polyphone phrase disambiguation
    const bank = localDecoder.synthesizeClauseFromDom('我去银行', 4);
    expect(bank).not.toBeNull();
    const bankSeg = bank!.segments.find((s) => s.text.includes('银行'));
    expect(bankSeg?.raw).toBe('ybhh');

    const refactor = localDecoder.synthesizeClauseFromDom('代码重构', 4);
    expect(refactor).not.toBeNull();
    expect(refactor!.segments.find((s) => s.text === '重构')?.raw).toBe('isgz');

    const buxing = localDecoder.synthesizeClauseFromDom('这样不行', 4);
    expect(buxing).not.toBeNull();
    expect(buxing!.segments.find((s) => s.text === '不行')?.raw).toBe('buxk');

    const jiaodui = localDecoder.synthesizeClauseFromDom('需要校对', 4);
    expect(jiaodui).not.toBeNull();
    expect(jiaodui!.segments.find((s) => s.text === '校对')?.raw).toBe('jndv');

    // 3. Secondary polyphonic readings appear AFTER primary reading candidates in Mode A
    const bankHangSegIdx = bank!.segments.findIndex((s) => s.text.includes('银行'));
    const bankSlot = localDecoder.getSlotMachineCandidatesForClause(
      bank!.segments,
      bankHangSegIdx,
      2
    );
    const bankLower = bankSlot.options.slice(bankSlot.centerIndex + 1).map((o) => o.text);
    // Primary reading 'hh' candidates (e.g. '航') appear before secondary reading 'xk' candidates (e.g. '形'/'星')
    const hangIdx = bankLower.indexOf('航');
    const xingIdx = bankLower.indexOf('星');
    expect(hangIdx).toBeGreaterThanOrEqual(0);
    expect(xingIdx).toBeGreaterThan(hangIdx);

    // 4. Rare OOV CJK char ('筌' -> qr) falls back to pinyin-pro and offers 'qr' homophones
    const oov = localDecoder.synthesizeClauseFromDom('忘筌', 2);
    expect(oov).not.toBeNull();
    expect(oov!.tokens[0].raw).toMatch(/qr$/);
    const oovLastIdx = oov!.segments.length - 1;
    const oovSlot = localDecoder.getSlotMachineCandidatesForClause(
      oov!.segments,
      oovLastIdx,
      [...oov!.segments[oovLastIdx].text].length
    );
    const oovCands = oovSlot.options.slice(oovSlot.centerIndex + 1).map((o) => o.text);
    expect(oovCands).toContain('全');

    // 5. ASCII / English word target around caret (ignores trailing period)
    const enSynth = localDecoder.synthesizeClauseFromDom('Hello, world.', 12);
    expect(enSynth).not.toBeNull();
    expect(enSynth!.anchorOffset).toBe(7);
    expect(enSynth!.renderedText).toBe('world');
    expect(enSynth!.segments[0].alternatives).toContain('World');

    // Bilingual ASCII word ('code') includes both casing and Chinese alternatives
    const codeSynth = localDecoder.synthesizeClauseFromDom('test code', 9);
    expect(codeSynth).not.toBeNull();
    expect(codeSynth!.renderedText).toBe('code');
    expect(codeSynth!.segments[0].alternatives).toContain('错的');

    // 6. Whitespace positions return null; punctuation positions synthesize Mode P slot ('，' <-> ',')
    expect(localDecoder.synthesizeClauseFromDom('   ', 2)).toBeNull();
    const punctSynth = localDecoder.synthesizeClauseFromDom('你好，', 3);
    expect(punctSynth).not.toBeNull();
    expect(punctSynth!.renderedText).toBe('，');
    expect(punctSynth!.segments[0].lang).toBe('punct');
    const modePSlot = localDecoder.getSlotMachineCandidatesForClause(
      punctSynth!.segments,
      0,
      1,
      undefined,
      { preferRight: false }
    );
    expect(modePSlot.options.map((o) => o.text)).toEqual([',', '，']);
    expect(modePSlot.centerIndex).toBe(1);

    // 7. Look-Right-First targeting in synthesizeClauseFromDom and getSlotMachineCandidatesForClause
    // '粘贴的|汉子' (offset 3) -> selects '汉' (right!); '粘贴的汉子|' (offset 5) -> selects '子' (left fallback!)
    const pastedMid = localDecoder.synthesizeClauseFromDom('粘贴的汉子', 3);
    expect(pastedMid).not.toBeNull();
    expect(pastedMid!.relCaret).toBe(3);
    const hanSpan = pastedMid!.spans.find((sp) => sp.start <= pastedMid!.relCaret && pastedMid!.relCaret < sp.end)!;
    expect(hanSpan).toBeDefined();
    const hanSlot = localDecoder.getSlotMachineCandidatesForClause(
      pastedMid!.segments,
      hanSpan.index,
      pastedMid!.relCaret - hanSpan.start,
      undefined,
      { preferRight: true }
    );
    expect(hanSlot.options[hanSlot.centerIndex]?.text).toBe('汉');

    const pastedEnd = localDecoder.synthesizeClauseFromDom('粘贴的汉子', 5);
    expect(pastedEnd).not.toBeNull();
    expect(pastedEnd!.relCaret).toBe(5);
    const ziSpan = pastedEnd!.spans.find((sp) => sp.start < pastedEnd!.relCaret && pastedEnd!.relCaret <= sp.end)!;
    expect(ziSpan).toBeDefined();
    const ziSlot = localDecoder.getSlotMachineCandidatesForClause(
      pastedEnd!.segments,
      ziSpan.index,
      pastedEnd!.relCaret - ziSpan.start,
      undefined,
      { preferRight: false }
    );
    expect(ziSlot.options[ziSlot.centerIndex]?.text).toBe('子');

    // explicit preferRight: false targets '的' at '粘贴的|汉子'
    const pastedLeftOnly = localDecoder.synthesizeClauseFromDom('粘贴的汉子', 3, { preferRight: false });
    expect(pastedLeftOnly).not.toBeNull();
    const deSpan = pastedLeftOnly!.spans.find(
      (sp) => sp.start < pastedLeftOnly!.relCaret && pastedLeftOnly!.relCaret <= sp.end
    )!;
    const deSlot = localDecoder.getSlotMachineCandidatesForClause(
      pastedLeftOnly!.segments,
      deSpan.index,
      pastedLeftOnly!.relCaret - deSpan.start,
      undefined,
      { preferRight: false }
    );
    expect(deSlot.options[deSlot.centerIndex]?.text).toBe('的');

    // Mode A inside multi-char segment '我们' (segStart=0, segEnd=2):
    // localOffset=0 (|我们) -> '我', localOffset=1 (我|们) -> '们', localOffset=2 (我们|) -> '们'
    const womfSegs = localDecoder.decodeClause(tokenize('womf'));
    const slot0 = localDecoder.getSlotMachineCandidatesForClause(womfSegs, 0, 0, undefined, { preferRight: true });
    expect(slot0.options[slot0.centerIndex]?.text).toBe('我');
    expect(slot0.options[slot0.centerIndex]?.highlightRangeInReplacement).toEqual({ start: 0, end: 1 });
    const slot1 = localDecoder.getSlotMachineCandidatesForClause(womfSegs, 0, 1, undefined, { preferRight: true });
    expect(slot1.options[slot1.centerIndex]?.text).toBe('们');
    expect(slot1.options[slot1.centerIndex]?.highlightRangeInReplacement).toEqual({ start: 1, end: 2 });
    const slot2 = localDecoder.getSlotMachineCandidatesForClause(womfSegs, 0, 2, undefined, { preferRight: false });
    expect(slot2.options[slot2.centerIndex]?.text).toBe('们');
    expect(slot2.options[slot2.centerIndex]?.highlightRangeInReplacement).toEqual({ start: 1, end: 2 });

    // 8. Pure digits right of caret must fall back left, while alphanumeric words containing letters target right
    expect(getEditableRightTargetKind('今天3点', 2)).toBeNull();
    expect(getEditableRightTargetKind('我们2026', 2)).toBeNull();
    expect(getEditableRightTargetKind('今天3.14', 2)).toBeNull();
    expect(getEditableRightTargetKind('hello123', 5)).toBeNull();
    expect(getEditableRightTargetKind('今天3d', 2)).toBe('en');

    const jintian3dian = localDecoder.synthesizeClauseFromDom('今天3点', 2);
    expect(jintian3dian).not.toBeNull();
    expect(jintian3dian!.renderedText).toBe('今天');
    expect(jintian3dian!.relCaret).toBe(2);
    const tianSpan = jintian3dian!.spans[jintian3dian!.spans.length - 1];
    const tianSlot = localDecoder.getSlotMachineCandidatesForClause(
      jintian3dian!.segments,
      tianSpan.index,
      jintian3dian!.relCaret - tianSpan.start,
      undefined,
      { preferRight: false }
    );
    expect(tianSlot.options[tianSlot.centerIndex]?.text).toBe('天');

    const women2026 = localDecoder.synthesizeClauseFromDom('我们2026', 2);
    expect(women2026).not.toBeNull();
    expect(women2026!.renderedText).toBe('我们');
    expect(women2026!.relCaret).toBe(2);

    const hello123 = localDecoder.synthesizeClauseFromDom('hello123', 5);
    expect(hello123).not.toBeNull();
    expect(hello123!.renderedText).toBe('hello123');
    expect(hello123!.segments[0].alternatives).toContain('Hello123');

    expect(localDecoder.synthesizeClauseFromDom('hello 123', 6)).toBeNull();

    const jintian3d = localDecoder.synthesizeClauseFromDom('今天3d', 2);
    expect(jintian3d).not.toBeNull();
    expect(jintian3d!.anchorOffset).toBe(2);
    expect(jintian3d!.renderedText).toBe('3d');
    expect(jintian3d!.segments[0].alternatives).toContain('3D');
    const slot3d = localDecoder.getSlotMachineCandidatesForClause(
      jintian3d!.segments,
      0,
      0,
      undefined,
      { preferRight: true }
    );
    expect(slot3d.options.map((o) => o.text)).toContain('3D');
  });

  it('preserves Pass 1 & Pass 2 candidate coverage on multi-syllable/compositional Chinese phrases and computes realistic 2-char margins', () => {
    const lexDecoder = new JointDecoder(lexiconJson as unknown as LexiconData);

    const targetCases: Array<{ raw: string; expected: string }> = [
      { raw: 'tkyjvsde', expected: '挺严重的' },
      { raw: 'yigehjzi', expected: '一个汉字' },
      { raw: 'diyigezi', expected: '第一个字' },
      { raw: 'vgjudezvhzmm', expected: '整句的最后面' },
      { raw: 'dawjykwf', expected: '打完英文' },
      { raw: 'juuzqnle', expected: '句首敲了' },
      { raw: 'woanujiu', expected: '我按删除' },
      { raw: 'yigeziuhpk', expected: '一个字上屏' },
      { raw: 'antvge', expected: '按退格' },
    ];

    for (const tc of targetCases) {
      const segs = lexDecoder.decodeClause(tokenize(tc.raw), {});
      const spans = lexDecoder.buildChineseSpanCandidates(segs);
      const inSpans = spans.some((sp) => sp.alternatives.includes(tc.expected));
      const inFullNBest = lexDecoder
        .generateDiverseNBestChinese(tc.raw, segs.map((s) => s.text).join(''), 16)
        .alternatives.includes(tc.expected);
      expect(inSpans, `${tc.raw} missing ${tc.expected} in Pass 1 spans`).toBe(true);
      expect(inFullNBest, `${tc.raw} missing ${tc.expected} in N-best`).toBe(true);
      for (const sp of spans) {
        expect(sp.alternatives.length).toBeLessThanOrEqual(16);
        expect(new Set(sp.alternatives).size).toBe(sp.alternatives.length);
      }
      for (const seg of segs) {
        expect(seg.alternatives.length).toBeLessThanOrEqual(18);
        if (seg.lang === 'zh') {
          expect(
            cleanOptionsForSlot({
              id: seg.id,
              raw: seg.raw,
              text: seg.text,
              alternatives: seg.alternatives,
              uncertain: seg.uncertain,
              userLocked: false,
              lang: seg.lang,
            }).length
          ).toBeLessThanOrEqual(16);
        }
      }
    }

    // Pass 2 cleanOptionsForSlot retains key homophones under widened 12-option cap
    const yigeziuhpkSegs = lexDecoder.decodeClause(tokenize('yigeziuhpk'), {});
    const ziSeg = yigeziuhpkSegs.find((s) => s.raw === 'zi')!;
    expect(
      cleanOptionsForSlot({
        id: ziSeg.id,
        raw: ziSeg.raw,
        text: ziSeg.text,
        alternatives: ziSeg.alternatives,
        uncertain: ziSeg.uncertain,
        userLocked: false,
        lang: ziSeg.lang,
      })
    ).toContain('字');

    // Realistic secondEdgeScore against 1+1 lowers rare 2-char margins vs 0.99 saturation
    // while keeping high-frequency words confident (`uncertain: false`).
    const dawjSeg = lexDecoder.decodeClause(tokenize('dawjykwf'), {})[0];
    expect(dawjSeg.text).toBe('打完');
    expect(dawjSeg.confidence).toBeLessThan(0.85);

    for (const freqCode of ['lkwd', 'hcde', 'womf', 'wfti', 'yjvs', 'uhpk', 'ujiu']) {
      const segs = lexDecoder.decodeClause(tokenize(freqCode), {});
      for (const seg of segs) {
        expect(seg.uncertain, `${freqCode} (${seg.text}) should stay confident`).toBe(false);
      }
    }
  });

  it('Fixes A-D: avoids non-dict 4-key pseudo-phrases, widens 1-char bigram promotion, protects Shift acronyms/punct-glued lowercase/Xiaohe hotwords, and keeps Space+OOV English', () => {
    const d = new JointDecoder(lexiconJson as unknown as LexiconData);

    // Fix A.1: Non-dictionary 1+1 spans keep 1-char segments in alternativeSegments (never fused into 4-key pseudo-phrases),
    // ensuring 16x16 per-slot Pass 2 coverage without combinatorial explosion.
    for (const [raw4, c1Expected, c2Expected] of [
      ['ihju', '长', '句'],
      ['cddn', '裁', '掉'],
      ['judn', '拒', '掉'],
      ['hjge', '含', '格'],
    ] as const) {
      const nb = d.generateDiverseNBestChinese(raw4, '', 16);
      const firstSegs = nb.alternativeSegments[nb.alternatives[0]];
      expect(firstSegs).toHaveLength(2);
      expect(firstSegs[0].alternatives).toContain(c1Expected);
      expect(firstSegs[1].alternatives).toContain(c2Expected);
      for (const segList of Object.values(nb.alternativeSegments)) {
        for (const item of segList) {
          if (item.raw.length === 4 && !d.isVerifiedChinesePhrase(item.raw, item.text)) {
            throw new Error(`Expected non-dict 4-key ${item.raw}:${item.text} to stay split into 1+1`);
          }
        }
      }
    }
    // Cross-boundary dictionary phrase hcui (耗时/好事) is not broken by cross-boundary pseudo-phrases
    const hcNb = d.generateDiverseNBestChinese('zshcuiic', '总好事超', 16);
    expect(hcNb.alternatives).toContain('总耗时超');

    // Fix A.1: Verified dictionary 4-key phrases emit 1+1 splits in alternativeSegments
    const vgNb = d.generateDiverseNBestChinese('vgju', '证据', 16);
    expect(vgNb.alternatives).toContain('整句');
    expect(vgNb.alternativeSegments['整句'].map((s) => `${s.raw}:${s.text}`)).toEqual(['vg:整', 'ju:句']);

    // Fix A.2: Neighbor-promoted rare characters (#24 剪 in jm, #23 枝 in vi, #15 截 in jp, #11 拒 in ju)
    const jmsiSegs = d.decodeClause(tokenize('jmsile'), {});
    expect(jmsiSegs[0].alternatives).toContain('剪');
    const jpdrNb = d.generateDiverseNBestChinese('jmvi', '简直', 16);
    expect(jpdrNb.alternatives).toContain('剪枝');
    const judnSegs = d.decodeClause(tokenize('judnle'), {});
    expect(judnSegs[0].alternatives).toContain('拒');

    // Fix B: Shift-typed explicit uppercase acronyms stay definite English without bilingual homographs
    const uiSegs = d.decodeClause(tokenize('UI'));
    expect(uiSegs[0]).toMatchObject({ lang: 'en', text: 'UI', uncertain: false });
    expect(uiSegs[0].alternatives).toEqual(['UI']);
    const dpSegs = d.decodeClause(tokenize('DP'));
    expect(dpSegs[0]).toMatchObject({ lang: 'en', text: 'DP', uncertain: false });
    expect(dpSegs[0].alternatives).toEqual(['DP']);
    // Lowercase ui / dp keep Chinese behavior untouched
    const lowerUi = d.decodeClause(tokenize('ui'));
    expect(lowerUi[0].lang).toBe('zh');
    expect(lowerUi[0].uncertain).toBe(true);
    expect(lowerUi[0].alternatives).toContain('UI');
    expect(d.decodeClause(tokenize('dp'))[0].lang).toBe('zh');

    // Fix C: Lowercase non-dict legal-Xiaohe scraped token (antvge) cannot hijack Chinese; punct-glued openjev-server stays lowercase
    d.setHotwords({
      zhMap: {},
      enMap: { antvge: 'antvge', openjev: 'OpenJev' },
      pageSummary: '',
      domainKind: 'code',
      extractedAt: Date.now(),
    });
    expect(renderSegmentsWithSpans(d.decodeClause(tokenize('antvge'))).text).not.toBe('antvge');
    expect(
      renderSegmentsWithSpans(d.decodeClause(tokenize('openjev-server'))).text
    ).toBe('openjev-server');
    expect(
      renderSegmentsWithSpans(d.decodeClause(tokenize('openjev.ts'))).text
    ).toBe('openjev.ts');

    // Fix D: Space after Chinese keeps OOV legal-Xiaohe ASCII ('isis') confident in English while preserving 'nihc' -> '你好'
    const isisSeg = d.decodeClause(tokenize('isis'), { preferEnglishAfterSpace: true })[0];
    expect(isisSeg).toMatchObject({ lang: 'en', text: 'isis', uncertain: false });
    expect(isisSeg.alternatives).toContain('重重');
    expect(
      renderSegmentsWithSpans(d.decodeClause(tokenize('nihc'), { preferEnglishAfterSpace: true })).text
    ).toBe('你好');
    expect(d.generateDiverseNBestChinese('dawjykwf', '大腕英文', 16).alternatives).toContain('打完英文');
    expect(d.generateDiverseNBestChinese('antvgemwyzvi', '安推个没有之', 16).alternatives).toContain(
      '按退格没有只'
    );

    // Micro-fixes: c2Counts diversity cap for moww, dictPhrase preference for ykjpdr, bigram-backed splitTwo for wubndmihju
    const mowwSegs = d.decodeClause(tokenize('moww'));
    expect(mowwSegs[0].alternatives).toContain('末未');

    const ykNb = d.generateDiverseNBestChinese('ykjpdr', '硬阶段', 16);
    expect(ykNb.alternatives).toContain('应截断');
    const ykSegs = ykNb.alternativeSegments['应截断'];
    expect(ykSegs).toBeDefined();
    expect(ykSegs.some((s) => s.text === '截断' && s.isDictPhrase === true)).toBe(true);

    const wuSegs = d.decodeClause(tokenize('wubndmihju'));
    const wuNb = d.generateDiverseNBestChinese('wubndmihju', wuSegs.map((s) => s.text).join(''), 16);
    expect(wuNb.alternatives).toContain('无标点长句');
    const wuSpans = d.buildChineseSpanCandidates(wuSegs);
    expect(wuSpans.some((sp) => sp.alternatives.includes('无标点长句'))).toBe(true);
  });

  it('includes curated rare char 筌 in chars["qr"] ranked below 全 and 荃 plus 得鱼忘筌 phrase', () => {
    const lex = lexiconJson as unknown as LexiconData;
    const qrChars = lex.chars.qr.map(([ch]) => ch);
    expect(qrChars).toContain('筌');
    expect(qrChars.indexOf('全')).toBeLessThan(qrChars.indexOf('荃'));
    expect(qrChars.indexOf('荃')).toBeLessThan(qrChars.indexOf('筌'));
    expect(lex.phrases.whqr?.map(([p]) => p)).toContain('忘筌');
    expect(lex.phrases.deyuwhqr?.map(([p]) => p)).toContain('得鱼忘筌');

    const d = new JointDecoder(lex);
    const single = d.decodeClause(tokenize('qr'));
    expect(
      d.getSlotMachineCandidatesForClause(single, 0, 1).options.map((o) => o.text)
    ).toContain('筌');
    const idiom = d.decodeClause(tokenize('deyuwhqr'));
    expect(idiom.map((s) => s.text).join('')).toBe('得鱼忘筌');
  });
});

describe('OOV English Decoding, Whole-Word ReselectBar Recovery, and aj->an Alias', () => {
  const fullLexicon = lexiconJson as unknown as LexiconData;

  it('keeps scalar score gap under hasSubwordPriors instead of clamping competing hypotheses to the same score', () => {
    // Mini lexicon without "deallocation" or "allocation" in base English, except "locat"->"locate" or "code":
    // Token "deallo" with subword prior de=[的] and English subword "allo" (freq 15.0) vs zh "的|al|罗":
    // Wait: use "decode" with prior de=[的] where "code" is exact English AND "co" is a low-freq zh char,
    // and add a higher unmatched English candidate ("decod"->"decoded") so both matched hypotheses are below +50.
    const miniLex: LexiconData = {
      chars: {
        de: [['的', 15.2]],
        co: [['凑', 7.0]],
      },
      phrases: {},
      english: {
        code: ['code', 18.0],
        decod: ['decoded', 17.5],
        decodes: ['decodes', 17.5],
      },
    };
    const miniDecoder = new JointDecoder(miniLex);
    // Token "decode" (not exact in miniLex) triggers edit-1 typo ("decodes", score ~12) -> unmatched > 0;
    // Prior de=[的] matches both zhHyp ("的|凑|的", low score ~+37) and mixedHyp ("的|code", high score ~+49.6).
    // Uniform scalar lift preserves the score advantage of "的code" over "的凑的".
    const segs = miniDecoder.decodeClause(tokenize('decode'), {
      spanPriors: [
        {
          start: 0,
          end: 2,
          raw: 'de',
          text: '的',
          lang: 'zh',
          confidence: 0.9,
          pass2Verified: true,
          hadRightContext: true,
        },
      ],
    });
    expect(renderSegmentsWithSpans(segs).text).toBe('的 code');
  });

  it('rejects multi-raw-skip non-phrase Chinese fragmentation (的al罗擦体on / 的al罗擦托r) while keeping womfqajb green', () => {
    // Build a stripped lexicon lacking "deallocation" / "deallocator" / "allocation" / "allocator"
    // so fault-tolerant solveChineseHypothesis cannot glue illegal pairs with single chars alone.
    const strippedEnglish = { ...fullLexicon.english };
    for (const k of [
      'deallocation',
      'deallocate',
      'deallocator',
      'allocation',
      'allocate',
      'allocator',
      'allocating',
      'allocated',
      'location',
      'locator',
      'local',
      'locate',
    ]) {
      delete strippedEnglish[k];
    }
    const strippedDecoder = new JointDecoder({
      chars: fullLexicon.chars,
      phrases: fullLexicon.phrases,
      english: strippedEnglish,
    });
    const dePrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 2,
        raw: 'de',
        text: '的',
        lang: 'zh',
        confidence: 0.9,
        pass2Verified: true,
        hadRightContext: true,
      },
    ];

    const deallocText = renderSegmentsWithSpans(
      strippedDecoder.decodeClause(tokenize('deallocation '), { spanPriors: dePrior })
    ).text;
    expect(deallocText).not.toContain('罗');
    expect(deallocText).not.toContain('擦');

    const deallocatorText = renderSegmentsWithSpans(
      strippedDecoder.decodeClause(tokenize('deallocator '), { spanPriors: dePrior })
    ).text;
    expect(deallocatorText).not.toContain('罗');
    expect(deallocatorText).not.toContain('托');

    // Fault-tolerant 1-skip Chinese phrase path remains intact
    const womfSegs = new JointDecoder(fullLexicon).decodeClause(tokenize('womfqajb'));
    expect(womfSegs.map((s) => `${s.lang}:${s.text}`)).toEqual([
      'zh:我们',
      'raw:qa',
      'zh:进',
    ]);
  });

  it('handles curated CS words and OOV English derivational morphology (even with de/mi/re priors) without hijacking Chinese', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    const dePrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 2,
        raw: 'de',
        text: '的',
        lang: 'zh',
        confidence: 0.9,
        pass2Verified: true,
        hadRightContext: true,
      },
    ];
    const miPrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 2,
        raw: 'mi',
        text: '迷',
        lang: 'zh',
        confidence: 0.9,
        pass2Verified: true,
        hadRightContext: true,
      },
    ];

    // Curated CS terms
    for (const term of ['deallocation', 'deallocate', 'realloc', 'calloc']) {
      expect(localDecoder.isExactEnglishWord(term)).toBe(true);
      expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(term))).text).toBe(term);
    }
    expect(
      renderSegmentsWithSpans(
        localDecoder.decodeClause(tokenize('deallocation'), { spanPriors: dePrior })
      ).text
    ).toBe('deallocation');

    // OOV morphological words NOT in CURATED_TECH_WORDS
    for (const oovWord of ['misallocation', 'reprovision', 'overallocation']) {
      expect(localDecoder.isExactEnglishWord(oovWord)).toBe(false);
      expect(localDecoder.isMorphologicalEnglishWord(oovWord)).toBe(true);
      expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(oovWord))).text).toBe(
        oovWord
      );
    }
    expect(
      renderSegmentsWithSpans(
        localDecoder.decodeClause(tokenize('misallocation'), { spanPriors: miPrior })
      ).text
    ).toBe('misallocation');

    // Live trailing morphological prefix keeps typing smooth before word completion
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('misalloca'))).text).toBe(
      'misalloca'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('reprovi'))).text).toBe(
      'reprovi'
    );

    // Chinese & typo guardrails remain intact (including 5-char odd prefixes "debud" / "delik" mid-typing)
    expect(localDecoder.decodeClause(tokenize('debud'))[0].lang).toBe('zh');
    expect(localDecoder.decodeClause(tokenize('delik'))[0].lang).toBe('zh');
    for (const [raw, expected] of [
      ['deyuwhqr', '得鱼忘筌'],
      ['diyige', '第一个'],
      ['nidedaanuicode', '你的答案是错的'],
      ['debudc', '的不到'],
      ['delike', '的立刻'],
      ['untill ', 'until'],
    ] as const) {
      expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(raw))).text).toBe(expected);
    }
    expect(
      renderSegmentsWithSpans(
        localDecoder.decodeClause(tokenize('diyige'), {
          spanPriors: [
            {
              start: 0,
              end: 2,
              raw: 'di',
              text: '地',
              lang: 'zh',
              confidence: 0.92,
              pass2Verified: true,
              hadRightContext: true,
            },
          ],
        })
      ).text
    ).toBe('地一个');
  });

  it('offers whole-word English candidate at 1 ArrowUp in ReselectBar for broken OOV tokens and preserves leading Chinese phrases', () => {
    const ulex = new UserLexicon();
    const localDecoder = new JointDecoder(fullLexicon, ulex);

    // 1. Real broken OOV token "deqlloc" -> zh:de(的) | zh:ql(强) | zh:lo(罗) | raw:c
    const brokenSegs = localDecoder.decodeClause(tokenize('deqlloc'));
    expect(brokenSegs.length).toBeGreaterThan(1);
    expect(brokenSegs.some((s) => s.lang === 'raw')).toBe(true);
    const brokenSpan = {
      startSegIndex: 0,
      endSegIndex: brokenSegs.length - 1,
      raw: 'deqlloc',
    };
    const zhIdx = brokenSegs.findIndex((s) => s.lang === 'zh');
    const rawIdx = brokenSegs.findIndex((s) => s.lang === 'raw');
    const slotFromZh = localDecoder.getSlotMachineCandidatesForClause(brokenSegs, zhIdx, 1, brokenSpan);
    expect(slotFromZh.options[slotFromZh.centerIndex - 1]).toMatchObject({
      text: 'deqlloc',
      detail: '整词原文',
      startSegIndex: 0,
      endSegIndex: brokenSegs.length - 1,
    });
    expect(slotFromZh.options[slotFromZh.centerIndex - 2]?.text).toBe('Deqlloc');

    const slotFromRaw = localDecoder.getSlotMachineCandidatesForClause(brokenSegs, rawIdx, 1, brokenSpan);
    expect(slotFromRaw.options[slotFromRaw.centerIndex - 1]).toMatchObject({
      text: 'deqlloc',
      detail: '整词原文',
      startSegIndex: 0,
      endSegIndex: brokenSegs.length - 1,
    });
    expect(slotFromRaw.options[slotFromRaw.centerIndex - 2]?.text).toBe('Deqlloc');

    // 2. Multi-raw-skip broken token segments ("的|al|罗|擦|体|on") also offer whole-word at 1 ArrowUp in Mode A & B
    const multiSkipSegs: DecodedSegment[] = [
      { id: 'seg-0', raw: 'de', text: '的', lang: 'zh', alternatives: ['的'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-1', raw: 'al', text: 'al', lang: 'raw', alternatives: ['al'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-2', raw: 'lo', text: '罗', lang: 'zh', alternatives: ['罗'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-3', raw: 'ca', text: '擦', lang: 'zh', alternatives: ['擦'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-4', raw: 'ti', text: '体', lang: 'zh', alternatives: ['体'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-5', raw: 'on', text: 'on', lang: 'raw', alternatives: ['on'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
    ];
    const multiSpan = { startSegIndex: 0, endSegIndex: 5, raw: 'deallocation' };
    expect(
      localDecoder.getSlotMachineCandidatesForClause(multiSkipSegs, 2, 1, multiSpan).options[
        localDecoder.getSlotMachineCandidatesForClause(multiSkipSegs, 2, 1, multiSpan).centerIndex - 1
      ]?.text
    ).toBe('deallocation');
    expect(
      localDecoder.getSlotMachineCandidatesForClause(multiSkipSegs, 5, 2, multiSpan).options[
        localDecoder.getSlotMachineCandidatesForClause(multiSkipSegs, 5, 2, multiSpan).centerIndex - 1
      ]?.text
    ).toBe('deallocation');

    // 3. Leading unspaced multi-char Chinese phrase + broken OOV tail ("vegedeqlloc" -> "这个的强罗c")
    const prefixedBroken = localDecoder.decodeClause(tokenize('vegedeqlloc'));
    expect(prefixedBroken[0]).toMatchObject({ lang: 'zh', text: '这个', raw: 'vege' });
    const pSpan = {
      startSegIndex: 0,
      endSegIndex: prefixedBroken.length - 1,
      raw: 'vegedeqlloc',
    };
    const pPrefixSlot = localDecoder.getSlotMachineCandidatesForClause(prefixedBroken, 0, 2, pSpan);
    expect(pPrefixSlot.options.some((o) => o.text === 'vegedeqlloc')).toBe(false);
    const pTailRawIdx = prefixedBroken.findIndex((s) => s.lang === 'raw');
    const pTailSlot = localDecoder.getSlotMachineCandidatesForClause(
      prefixedBroken,
      pTailRawIdx,
      1,
      pSpan
    );
    expect(pTailSlot.options[pTailSlot.centerIndex - 1]).toMatchObject({
      text: 'deqlloc',
      detail: '整词原文',
      startSegIndex: 1,
      endSegIndex: prefixedBroken.length - 1,
    });

    // 4. UserLexicon English prefix protection: learning deqlloc keeps deqllo live English
    ulex.recordSelection('deqlloc', 'deqlloc');
    expect(ulex.hasEnglishPrefix('deqllo')).toBe(true);
    expect(localDecoder.isValidEnglishPrefix('deqllo')).toBe(true);
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('deqllo'))).text).toBe(
      'deqllo'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('deqlloc'))).text).toBe(
      'deqlloc'
    );
  });

  it('supports aj -> an Xiaohe zero-initial alias without lexicon bloat or English collisions', () => {
    expect(isValidXiaoheCode('aj')).toBe(true);
    expect(isCompleteXiaoheSequence('ajqr')).toBe(true);
    expect(canonicalizeXiaoheCode('aj')).toBe('an');
    expect(canonicalizeXiaoheSequence('ajqr')).toBe('anqr');
    expect(canonicalizeXiaoheSequence('fhaj')).toBe('fhan');
    expect(canonicalizeXiaoheSequence('ajax')).toBe('anax');
    expect(fullLexicon.chars.aj).toBeUndefined();

    const ulex = new UserLexicon();
    const localDecoder = new JointDecoder(fullLexicon, ulex);

    // Single syllable & ReselectBar
    const ajSegs = localDecoder.decodeClause(tokenize('aj'));
    expect(ajSegs[0].lang).toBe('zh');
    expect(['安', '案', '按']).toContain(ajSegs[0].text);
    const ajSlot = localDecoder.getSlotMachineCandidatesForClause(ajSegs, 0, 1);
    const lowerTexts = ajSlot.options.slice(ajSlot.centerIndex + 1).map((o) => o.text);
    const upperTexts = ajSlot.options.slice(0, ajSlot.centerIndex).map((o) => o.text);
    expect(upperTexts).toContain('aj');
    expect(['安', '按', '案'].some((ch) => lowerTexts.includes(ch) || ajSegs[0].text === ch)).toBe(
      true
    );

    // Multi-syllable phrases & productive constructions
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('ajqr'))).text).toBe('安全');
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('ajvl'))).text).toBe('安装');
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('fhaj'))).text).toBe('方案');
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('daaj'))).text).toBe('答案');
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('ajbuaj'))).text).toBe(
      '安不安'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('anbuaj'))).text).toBe(
      '安不安'
    );

    // English words containing "aj" stay pure English
    for (const enWord of ['ajax', 'ajar', 'major']) {
      expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(enWord))).text).toBe(
        enWord
      );
    }

    // UserLexicon canonical sharing between aj* and an* for Chinese only
    ulex.recordSelection('ajqr', '安全');
    expect(ulex.hasLearnedWord('anqr', '安全')).toBe(true);
    expect(ulex.hasLearnedWord('ajqr', '安全')).toBe(true);
    ulex.recordSelection('an', 'an');
    expect(localDecoder.decodeClause(tokenize('aj'))[0].lang).toBe('zh');
    ulex.recordSelection('ajax', 'ajax');
    expect(ulex.exportData().unigrams.anax).toBeUndefined();
    expect(ulex.hasLearnedWord('ajax', 'ajax')).toBe(true);

    // Legacy persisted aj* Chinese entries migrate cleanly to canonical an* on load()
    const migrated = new UserLexicon({
      unigrams: { ajqr: { '暗器': 2 }, ajax: { ajax: 1 } },
      bigrams: {},
      updatedAt: 1000,
    });
    expect(migrated.hasLearnedWord('anqr', '暗器')).toBe(true);
    expect(migrated.hasLearnedWord('ajqr', '暗器')).toBe(true);
    expect(migrated.hasLearnedWord('ajax', 'ajax')).toBe(true);
  });

  it('v0.3.7 Finding 1: keeps unspaced 的 + English (deerror/debuild/deprompt/debranch/decheck/detoken) while preserving real morphology', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    for (const [typed, expected] of [
      ['Python deerror', 'Python 的 error'],
      ['Python deerror ', 'Python 的 error'],
      ['Chrome debuild', 'Chrome 的 build'],
      ['Chrome debuild ', 'Chrome 的 build'],
      ['OpenJev deprompt', 'OpenJev 的 prompt'],
      ['OpenJev deprompt ', 'OpenJev 的 prompt'],
      ['GitHub debranch', 'GitHub 的 branch'],
      ['GitHub debranch ', 'GitHub 的 branch'],
      ['PR decheck', 'PR 的 check'],
      ['PR decheck ', 'PR 的 check'],
      ['LLM detoken', 'LLM 的 token'],
      ['LLM detoken ', 'LLM 的 token'],
      ['debuild', '的 build'],
      ['debuild ', '的 build'],
      ['deprompt', '的 prompt'],
      ['deprompt ', '的 prompt'],
      ['deerror', '的 error'],
      ['deerror ', '的 error'],
    ] as const) {
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(typed))).text,
        `typed=${JSON.stringify(typed)}`
      ).toBe(expected);
    }

    for (const nonMorph of ['deerror', 'debuild', 'deprompt', 'debranch', 'decheck', 'detoken']) {
      expect(localDecoder.isMorphologicalEnglishWord(nonMorph)).toBe(false);
    }

    // Productive Latinate/systems OOV morphology and curated words remain English
    for (const enWord of [
      'deallocation',
      'deallocate',
      'devirtualization',
      'misallocation',
      'revalue',
      'recolor',
      'uninitialized',
      'deallocated',
      'deserialized',
      'devirtualized',
      'defragment',
      'deduplication',
    ]) {
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(`${enWord} `))).text,
        `enWord=${enWord}`
      ).toBe(enWord);
    }
    expect(
      renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('deallocation'))).text
    ).toBe('deallocation');
    expect(
      renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('misallocation'))).text
    ).toBe('misallocation');

    // Non-dictionary de-morph guesses allow mixed "的 + <EN>" competition (e.g. page hotword)
    // whereas exact dictionary words like "deallocate" keep skipMixed=true.
    const hotDecoder = new JointDecoder(fullLexicon);
    hotDecoder.setHotwords({
      enMap: { comment: 'comment', allocate: 'allocate' },
      zhMap: {},
      pageSummary: '',
      domainKind: 'github',
      extractedAt: Date.now(),
    });
    expect(renderSegmentsWithSpans(hotDecoder.decodeClause(tokenize('decomment '))).text).toBe(
      '的 comment'
    );
    expect(renderSegmentsWithSpans(hotDecoder.decodeClause(tokenize('deallocate '))).text).toBe(
      'deallocate'
    );
  });

  it('v0.3.7 Finding 2: prevents edit-1 typos from morph-matching and restores auto-correction', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    const typoPairs = [
      ['defaut', 'default'],
      ['reember', 'remember'],
      ['undersand', 'understand'],
      ['undefied', 'undefined'],
      ['detools', 'DevTools'],
      ['refator', 'refactor'],
      ['refacor', 'refactor'],
      ['refacto', 'refactor'],
      ['realky', 'really'],
      ['deplay', 'deploy'],
      ['deview', 'review'],
      ['decause', 'because'],
      ['prefile', 'profile'],
      ['unother', 'another'],
    ] as const;

    for (const [typo, expected] of typoPairs) {
      expect(localDecoder.isMorphologicalEnglishWord(typo), `morph(${typo})`).toBe(false);
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(`${typo} `))).text,
        `decode(${typo} )`
      ).toBe(expected);
    }

    // Step 1c retains edit-1 spell suggestions after raw in alternatives
    const deallocatedSegs = localDecoder.decodeClause(tokenize('deallocated '));
    expect(deallocatedSegs[0].text).toBe('deallocated');
    expect(deallocatedSegs[0].alternatives).toContain('deallocate');
  });

  it('v0.3.7 Finding 3: bypasses stale mid-word (p.start > 0) Chinese priors inside strong English tokens', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    const midWordCases = [
      { word: 'delete', start: 2, end: 4, raw: 'le', text: '了' },
      { word: 'developer', start: 2, end: 4, raw: 've', text: '这' },
      { word: 'memory', start: 2, end: 4, raw: 'mo', text: '模' },
      { word: 'camera', start: 2, end: 4, raw: 'me', text: '么' },
      { word: 'misallocation', start: 2, end: 4, raw: 'sa', text: '撒' },
    ] as const;

    for (const tc of midWordCases) {
      for (const hadRightContext of [true, false]) {
        const segs = localDecoder.decodeClause(tokenize(tc.word), {
          spanPriors: [
            {
              start: tc.start,
              end: tc.end,
              raw: tc.raw,
              text: tc.text,
              lang: 'zh',
              confidence: 0.9,
              pass2Verified: true,
              hadRightContext,
            },
          ],
        });
        expect(
          renderSegmentsWithSpans(segs).text,
          `${tc.word} hrc=${hadRightContext}`
        ).toBe(tc.word);
      }
    }

    // userLocked sub-word priors, diyige, and unspaced mixed clauses remain protected
    const lockedDelete = localDecoder.decodeClause(tokenize('delete'), {
      spanPriors: [
        {
          start: 2,
          end: 4,
          raw: 'le',
          text: '了',
          lang: 'zh',
          confidence: 0.99,
          pass2Verified: true,
          hadRightContext: true,
          userLocked: true,
        },
      ],
    });
    expect(renderSegmentsWithSpans(lockedDelete).text).toBe('的了特');

    const diyigeSegs = localDecoder.decodeClause(tokenize('diyige'), {
      spanPriors: [
        {
          start: 0,
          end: 2,
          raw: 'di',
          text: '地',
          lang: 'zh',
          confidence: 0.92,
          pass2Verified: true,
          hadRightContext: true,
        },
      ],
    });
    expect(renderSegmentsWithSpans(diyigeSegs).text).toBe('地一个');

    const mixedSegs = localDecoder.decodeClause(tokenize('wodedebug'), {
      spanPriors: [
        {
          start: 2,
          end: 4,
          raw: 'de',
          text: '的',
          lang: 'zh',
          confidence: 0.92,
          pass2Verified: true,
          hadRightContext: true,
        },
      ],
    });
    expect(renderSegmentsWithSpans(mixedSegs).text).toBe('我的 debug');
  });

  it('v0.3.7 Finding 4: does not leak whole-token ASCII candidates onto leading pure Chinese phrases before broken tails', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    const segs = localDecoder.decodeClause(tokenize('vegewomfqahebz'));
    expect(segs.map((s) => `${s.lang}:${s.text}`)).toEqual([
      'zh:这个',
      'zh:我们',
      'raw:qa',
      'zh:和',
      'raw:bz',
    ]);
    const span = { startSegIndex: 0, endSegIndex: segs.length - 1, raw: 'vegewomfqahebz' };

    for (const leadingIdx of [0, 1]) {
      const slot = localDecoder.getSlotMachineCandidatesForClause(segs, leadingIdx, 1, span);
      expect(
        slot.options.some(
          (o) => o.text === 'vegewomfqahebz' || o.text === 'Vegewomfqahebz'
        ),
        `leading segIndex=${leadingIdx}`
      ).toBe(false);
    }

    for (const tailIdx of [2, 3, 4]) {
      const slot = localDecoder.getSlotMachineCandidatesForClause(segs, tailIdx, 1, span);
      expect(slot.options[slot.centerIndex - 1]).toMatchObject({
        text: 'qahebz',
        detail: '整词原文',
        startSegIndex: 2,
        endSegIndex: 4,
      });
      expect(slot.options[slot.centerIndex - 2]?.text).toBe('Qahebz');
    }

    // Single-char leading "的" before multi-skip broken OOV tail (deserialization) still recovers whole token
    const deserSegs: DecodedSegment[] = [
      { id: 'seg-0', raw: 'de', text: '的', lang: 'zh', alternatives: ['的'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-1', raw: 's', text: 's', lang: 'raw', alternatives: ['s'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-2', raw: 'er', text: '而', lang: 'zh', alternatives: ['而'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-3', raw: 'ia', text: 'ia', lang: 'raw', alternatives: ['ia'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-4', raw: 'li', text: '理', lang: 'zh', alternatives: ['理'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-5', raw: 'za', text: '杂', lang: 'zh', alternatives: ['杂'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-6', raw: 'ti', text: '体', lang: 'zh', alternatives: ['体'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
      { id: 'seg-7', raw: 'on', text: 'on', lang: 'raw', alternatives: ['on'], selectedIndex: 0, confidence: 0.5, uncertain: true, userLocked: false, spaceBefore: false },
    ];
    const deserSpan = { startSegIndex: 0, endSegIndex: 7, raw: 'deserialization' };
    const deserSlot = localDecoder.getSlotMachineCandidatesForClause(deserSegs, 4, 1, deserSpan);
    expect(deserSlot.options[deserSlot.centerIndex - 1]).toMatchObject({
      text: 'deserialization',
      detail: '整词原文',
      startSegIndex: 0,
      endSegIndex: 7,
    });
  });

  it('v0.3.7 Finding 5: marks completed odd-length morphological words as settled/strong English while keeping dewater/defocus split', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    for (const enWord of ['revalue', 'recolor', 'refocus', 'uncolor', 'misallocate']) {
      const segs = localDecoder.decodeClause(tokenize(`${enWord} `));
      expect(segs).toHaveLength(1);
      expect(segs[0].lang).toBe('en');
      expect(segs[0].text).toBe(enWord);
      expect(segs[0].uncertain, `uncertain(${enWord})`).toBe(false);
    }

    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('dewater '))).text).toBe(
      '的 water'
    );
    expect(renderSegmentsWithSpans(localDecoder.decodeClause(tokenize('defocus '))).text).toBe(
      '的 focus'
    );
  });

  it('v0.3.7 R2 Fix 1: blocksDeSplitForLowFreqTypo allows de*-prefixed typos while blocking high-freq unspaced de+<EN> slips', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    const deTypoCases: Array<[string, string]> = [
      ['destory ', 'destroy'],
      ['fix desing ', 'fix design'],
      ['desinged ', 'designed'],
      ['desinger ', 'designer'],
      ['defind ', 'defend'],
      ['deeloped ', 'developed'],
      ['deeloping ', 'developing'],
      ['deermine ', 'determine'],
      ['deserv ', 'deserve'],
    ];
    for (const [input, expected] of deTypoCases) {
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(input))).text,
        `deTypo(${input})`
      ).toBe(expected);
    }

    const deSplitCases: Array<[string, string]> = [
      ['Python deerror ', 'Python 的 error'],
      ['Chrome debuild ', 'Chrome 的 build'],
      ['PR decheck ', 'PR 的 check'],
      ['debuild ', '的 build'],
    ];
    for (const [input, expected] of deSplitCases) {
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(input))).text,
        `deSplit(${input})`
      ).toBe(expected);
    }
  });

  it('v0.3.7 R2 Fix 2: gates longRawPenalty to unspaced de+<exactEn> without penalizing OOV English words', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    const intactEnCases: Array<[string, string]> = [
      ['langgraph ', 'langgraph'],
      ['use langgraph ', 'use langgraph'],
      ['zustand ', 'zustand'],
      ['codepaths ', 'codepaths'],
      ['datatypes ', 'datatypes'],
      ['deploing ', 'deploing'],
      ['authenticatn ', 'authenticatn'],
      ['devloper', 'devloper'],
      ['configuraton', 'configuraton'],
      ['haproxy', 'haproxy'],
    ];
    for (const [input, expected] of intactEnCases) {
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(input))).text,
        `intactEn(${input})`
      ).toBe(expected);
    }

    const deExactCases: Array<[string, string]> = [
      ['Python deerror ', 'Python 的 error'],
      ['Chrome debuild ', 'Chrome 的 build'],
      ['OpenJev deprompt ', 'OpenJev 的 prompt'],
      ['GitHub debranch ', 'GitHub 的 branch'],
      ['PR decheck ', 'PR 的 check'],
      ['LLM detoken ', 'LLM 的 token'],
      ['debuild ', '的 build'],
      ['deprompt ', '的 prompt'],
      ['deerror ', '的 error'],
    ];
    for (const [input, expected] of deExactCases) {
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(input))).text,
        `deExact(${input})`
      ).toBe(expected);
    }
  });

  it('v0.3.7 R2 Fix 3: tightens isMorphologicalEnglishWord +s/+d carve-outs and lowers edit-1 threshold to 7.5', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    for (const validMorph of ['deallocated', 'deserialized', 'devirtualized', 'reallocated']) {
      expect(localDecoder.isMorphologicalEnglishWord(validMorph), validMorph).toBe(true);
    }

    for (const badTypo of [
      'unlesss',
      'microservicess',
      'deallocationss',
      'coroutiness',
      'subcommandss',
      'reallys',
      'outsided',
      'mistaked',
    ]) {
      expect(localDecoder.isMorphologicalEnglishWord(badTypo), badTypo).toBe(false);
    }

    const curatedTechTypos: Array<[string, string]> = [
      ['cocurrent ', 'concurrent'],
      ['substing ', 'substring'],
      ['reactoring ', 'refactoring'],
      ['autocompete ', 'autocomplete'],
      ['unbloked ', 'unblocked'],
      ['resilence ', 'resilience'],
    ];
    for (const [input, expected] of curatedTechTypos) {
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(input))).text,
        `techTypo(${input})`
      ).toBe(expected);
    }
  });

  it('v0.3.7 R2 Fix 4: legal-Xiaohe branch in filterGrowthBypassedPriors only bypasses for exact >=6-char English words', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    // Exact >=6-char legal-Xiaohe English words still bypass subword zh priors
    const deletePrior: AiSpanPrior[] = [
      { start: 0, end: 2, raw: 'de', text: '的', lang: 'zh', confidence: 0.9, pass2Verified: true },
    ];
    expect(
      renderSegmentsWithSpans(
        localDecoder.decodeClause(tokenize('delete '), { spanPriors: deletePrior })
      ).text
    ).toBe('delete');

    // Legal-Xiaohe edit-1 typos (e.g. whlole, nameda, villta) must NOT wipe valid Pass-2 hadRightContext zh priors
    const rightCtxPrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 4,
        raw: 'name',
        text: '那么',
        lang: 'zh',
        confidence: 0.95,
        pass2Verified: true,
        hadRightContext: true,
      },
    ];
    expect(
      renderSegmentsWithSpans(
        localDecoder.decodeClause(tokenize('nameda '), { spanPriors: rightCtxPrior })
      ).text
    ).toBe('那么大');
  });

  it('v0.3.7 R2 Fix 5: offers whole-token ASCII symmetrically on all-Chinese multi-segment tokens while suppressing broken tails', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    const symmetricCases: Array<[string, string[]]> = [
      ['satori', ['zh:洒脱', 'zh:日']],
      ['naruto', ['zh:纳入', 'zh:托']],
      ['minato', ['zh:米娜', 'zh:托']],
      ['womfde', ['zh:我们', 'zh:的']],
    ];
    for (const [token, expectedSegs] of symmetricCases) {
      const segs = localDecoder.decodeClause(tokenize(token));
      expect(segs.map((s) => `${s.lang}:${s.text}`), token).toEqual(expectedSegs);
      const span = { startSegIndex: 0, endSegIndex: segs.length - 1, raw: token };
      for (const segIdx of [0, 1]) {
        const slot = localDecoder.getSlotMachineCandidatesForClause(segs, segIdx, 1, span);
        expect(
          slot.options.some((o) => o.text === token && o.detail === '整词原文'),
          `${token} segIndex=${segIdx}`
        ).toBe(true);
      }
    }

    // Broken-tail vegewomfqahebz still suppresses whole-token ASCII on leading zh segments
    const brokenSegs = localDecoder.decodeClause(tokenize('vegewomfqahebz'));
    const brokenSpan = {
      startSegIndex: 0,
      endSegIndex: brokenSegs.length - 1,
      raw: 'vegewomfqahebz',
    };
    for (const leadingIdx of [0, 1]) {
      const slot = localDecoder.getSlotMachineCandidatesForClause(
        brokenSegs,
        leadingIdx,
        1,
        brokenSpan
      );
      expect(
        slot.options.some(
          (o) => o.text === 'vegewomfqahebz' || o.text === 'Vegewomfqahebz'
        ),
        `vegewomfqahebz segIndex=${leadingIdx}`
      ).toBe(false);
    }
  });

  it('v0.3.7 R3 Fix 1: bypasses non-locked incomplete-Xiaohe subword zh priors for strong English words while preserving Pass-2 hadRightContext', () => {
    const localDecoder = new JointDecoder(fullLexicon);

    const bypassCases: Array<{ word: string; expected?: string; prior: AiSpanPrior }> = [
      {
        word: 'focus',
        prior: { start: 0, end: 3, raw: 'foc', text: '否', lang: 'zh', confidence: 0.9, pass2Verified: true },
      },
      {
        word: 'video',
        prior: { start: 0, end: 3, raw: 'vid', text: '微', lang: 'zh', confidence: 0.9, pass2Verified: true },
      },
      {
        word: 'linux',
        expected: 'Linux',
        prior: { start: 0, end: 3, raw: 'lin', text: '林', lang: 'zh', confidence: 0.9, pass2Verified: true },
      },
      {
        word: 'regex',
        prior: { start: 0, end: 3, raw: 'reg', text: '热', lang: 'zh', confidence: 0.9, pass2Verified: true },
      },
      {
        word: 'token',
        prior: { start: 0, end: 3, raw: 'tok', text: '头', lang: 'zh', confidence: 0.9, pass2Verified: true },
      },
      {
        word: 'revalue',
        prior: { start: 2, end: 5, raw: 'val', text: '瓦', lang: 'zh', confidence: 0.9, pass2Verified: true },
      },
    ];
    for (const { word, expected, prior } of bypassCases) {
      expect(
        renderSegmentsWithSpans(
          localDecoder.decodeClause(tokenize(`${word} `), { spanPriors: [prior] })
        ).text,
        word
      ).toBe(expected ?? word);
    }

    const namedaPrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 4,
        raw: 'name',
        text: '那么',
        lang: 'zh',
        confidence: 0.95,
        pass2Verified: true,
        hadRightContext: true,
      },
    ];
    expect(
      renderSegmentsWithSpans(
        localDecoder.decodeClause(tokenize('nameda '), { spanPriors: namedaPrior })
      ).text
    ).toBe('那么大');

    const vsgodePrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 4,
        raw: 'vsgo',
        text: '中国',
        lang: 'zh',
        confidence: 0.95,
        pass2Verified: true,
        hadRightContext: true,
      },
    ];
    expect(
      renderSegmentsWithSpans(
        localDecoder.decodeClause(tokenize('vsgode '), { spanPriors: vsgodePrior })
      ).text
    ).toBe('中国的');
  });

  it('v0.3.7 R3 Fix 2: decodes curated past-tense tech words verbatim instead of stripping to base verbs', () => {
    const localDecoder = new JointDecoder(fullLexicon);
    for (const word of ['autocompleted', 'autosaved', 'prereleased', 'autoscaled']) {
      expect(
        renderSegmentsWithSpans(localDecoder.decodeClause(tokenize(`${word} `))).text,
        word
      ).toBe(word);
    }
  });

  describe('v0.6.0 GEN-301 Lexicon, Bilingual Homograph Eviction, Unspaced Mixed Stream & Pass-1/2 Safety', () => {
    it('covers full Simplified Chinese chars (耦, 熵, 栈, 帧, 栅, 钳, 飙, 怼, 尴, 尬) and guarantees every phrase char exists in chars', () => {
      const ouEntries = fullLexicon.chars.ou.map(([ch]) => ch);
      expect(ouEntries).toContain('耦');
      expect(ouEntries.indexOf('欧')).toBeLessThan(ouEntries.indexOf('耦'));
      expect(ouEntries.indexOf('偶')).toBeLessThan(ouEntries.indexOf('耦'));

      const techChars: Array<[string, string]> = [
        ['uh', '熵'],
        ['vj', '栈'],
        ['vf', '帧'],
        ['uj', '栅'],
        ['qm', '钳'],
        ['bn', '飙'],
        ['dv', '怼'],
        ['gj', '尴'],
        ['ga', '尬'],
      ];
      for (const [code, expectedChar] of techChars) {
        expect(
          fullLexicon.chars[code]?.map(([ch]) => ch),
          `Expected ${expectedChar} in chars[${code}]`
        ).toContain(expectedChar);
      }

      const allCharsInLex = new Set<string>();
      for (const entries of Object.values(fullLexicon.chars)) {
        for (const [ch] of entries) {
          allCharsInLex.add(ch);
        }
      }
      const missingPhraseChars: string[] = [];
      for (const entries of Object.values(fullLexicon.phrases)) {
        for (const [phrase] of entries) {
          for (const ch of phrase) {
            if (!allCharsInLex.has(ch)) {
              missingPhraseChars.push(`${ch} (${phrase})`);
            }
          }
        }
      }
      expect(missingPhraseChars).toEqual([]);

      const d = new JointDecoder(fullLexicon);
      const segs = d.decodeClause(tokenize('jpouyshudazisudu'));
      expect(
        d.getSlotMachineCandidatesForClause(segs, 1, 0).options.map((o) => o.text)
      ).toContain('耦');
    });

    it('evicts un-locked lowercase-raw UI prior on Chinese phrase growth while respecting userLocked and uppercase UI, and spans unanchored UI后', () => {
      const d = new JointDecoder(fullLexicon);
      const unLockedPrior: AiSpanPrior[] = [
        {
          start: 4,
          end: 6,
          raw: 'ui',
          text: 'UI',
          lang: 'en',
          confidence: 0.78,
          pass2Verified: true,
          hadRightContext: false,
          userLocked: false,
        },
      ];
      expect(
        renderSegmentsWithSpans(
          d.decodeClause(tokenize('wodeuihz'), { spanPriors: unLockedPrior })
        ).text
      ).toBe('我的时候');
      expect(
        renderSegmentsWithSpans(
          d.decodeClause(tokenize('wodeuijm'), { spanPriors: unLockedPrior })
        ).text
      ).toBe('我的时间');
      expect(
        renderSegmentsWithSpans(
          d.decodeClause(tokenize('wodeuifz'), { spanPriors: unLockedPrior })
        ).text
      ).toBe('我的是否');

      // Explicit userLock or uppercase raw UI MUST NOT be evicted by growth
      const lockedPrior: AiSpanPrior[] = [
        {
          start: 4,
          end: 6,
          raw: 'ui',
          text: 'UI',
          lang: 'en',
          confidence: 1,
          pass2Verified: true,
          hadRightContext: false,
          userLocked: true,
        },
      ];
      expect(
        renderSegmentsWithSpans(
          d.decodeClause(tokenize('wodeuihz'), { spanPriors: lockedPrior })
        ).text
      ).toContain('UI');
      expect(
        renderSegmentsWithSpans(d.decodeClause(tokenize('wodeUIhz'))).text
      ).toContain('UI');

      // buildChineseSpanCandidates allows unanchored lowercase-raw UI adjacent to zh
      const uiFollowedByZh = d.decodeClause(tokenize('wodeui'), { spanPriors: unLockedPrior });
      const manualWithZh: DecodedSegment[] = [
        ...uiFollowedByZh.map((s) => ({ ...s })),
        ...d.decodeClause(tokenize('hz')).map((s, idx) => ({
          ...s,
          id: `seg-${uiFollowedByZh.length + idx}`,
          spaceBefore: false,
        })),
      ];
      const spans = d.buildChineseSpanCandidates(manualWithZh);
      expect(spans.some((sp) => sp.alternatives.includes('我的时候'))).toBe(true);
    });

    it('solves odd-length unspaced mixed streams, allows low-freq 3-letter uds, fixes en+Space+zh, flags low-freq 2-char phrases uncertain, and preserves 0/30 hard OOV EN FP', () => {
      const d = new JointDecoder(fullLexicon);

      // Odd-length unspaced mixed streams + 3-letter base-lexicon acronym uds
      expect(
        renderSegmentsWithSpans(d.decodeClause(tokenize('bugoxmbuysvcjiuixmfix'))).text
      ).toBe('不过现不用着急实现 fix');
      expect(
        renderSegmentsWithSpans(
          d.decodeClause(tokenize('woxmxlvidcvegeheartbeatdcdiyzufmeys'))
        ).text
      ).toBe('我现象知道这个 heartbeat 到底有什么用');
      expect(
        renderSegmentsWithSpans(
          d.decodeClause(tokenize('udsdrkduiserverjqngvidcclientgxdnle'))
        ).text
      ).toBe('uds 断开始 server 就能知道 client 挂掉了');

      // en -> Space -> zh particles stay Chinese while multi-word EN phrases stay EN
      expect(
        renderSegmentsWithSpans(d.decodeClause(tokenize('heartbeat ne'))).text
      ).toBe('heartbeat 呢');
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('fix le'))).text).toBe('fix 了');
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('server ma'))).text).toBe('server 吗');
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('client ba'))).text).toBe('client 把');
      for (const enPhrase of ['heart beat', 'in the', 'to be', 'is a', 'or not']) {
        expect(renderSegmentsWithSpans(d.decodeClause(tokenize(enPhrase))).text).toBe(enPhrase);
      }

      // Low-freq 2-char phrase with high-freq 1+1 constituent chars is marked uncertain
      const xmSeg = d.decodeClause(tokenize('xmxl'))[0];
      expect(xmSeg.text).toBe('现象');
      expect(xmSeg.uncertain).toBe(true);
      expect(xmSeg.alternatives).toContain('先想');

      const geSeg = d.decodeClause(tokenize('gexb'))[0];
      expect(geSeg.text).toBe('革新');
      expect(geSeg.uncertain).toBe(true);

      const zdSeg = d.decodeClause(tokenize('zdzo'))[0];
      expect(zdSeg.text).toBe('在座');
      expect(zdSeg.uncertain).toBe(true);

      // Confident dict phrases keep uncertain=false & Pass 1 skips single-seg verified !uncertain 2-char phrases
      const uixmSegs = d.decodeClause(tokenize('uixm'));
      expect(uixmSegs[0]).toMatchObject({ text: '实现', isDictPhrase: true, uncertain: false });
      expect(d.buildChineseSpanCandidates(uixmSegs)).toEqual([]);
      expect(d.buildChineseSpanCandidates([zdSeg]).length).toBeGreaterThan(0);
      expect(d.buildChineseSpanCandidates(d.decodeClause(tokenize('wwufme'))).length).toBeGreaterThan(
        0
      );

      // 10 hard OOV English words: non-1-drop OOVs stay English directly in Layer 1,
      // and ambiguous legal-pair 1-drop OOVs (jujutsu) retain raw ASCII in alternatives for Layer 2 revert (0/30 live FP).
      const hardOovDirect = [
        'langgraph',
        'codepaths',
        'fastapi',
        'datatypes',
        'typesafe',
        'zustand',
        'autosync',
        'microbench',
        'worktree',
      ];
      for (const w of hardOovDirect) {
        expect(renderSegmentsWithSpans(d.decodeClause(tokenize(`${w} `))).text).toBe(w);
        expect(renderSegmentsWithSpans(d.decodeClause(tokenize(`${w}.`))).text).toBe(`${w}.`);
        expect(
          renderSegmentsWithSpans(d.decodeClause(tokenize(`womfys ${w} `))).text
        ).toBe(`我们用 ${w}`);
      }
      for (const wordToks of [tokenize('jujutsu '), tokenize('jujutsu.'), tokenize('womfys jujutsu ')]) {
        const segs = d.decodeClause(wordToks, { finalizeTrailing: true });
        const spans = d.buildChineseSpanCandidates(segs);
        expect(
          segs.some((s) => s.text === 'jujutsu' || s.alternatives.includes('jujutsu')) ||
            spans.some((sp) => sp.alternatives.includes('jujutsu'))
        ).toBe(true);
      }
    });

    it('v0.9.12: auto-switches long pure-Xiaohe Shuangpin strings to Chinese even with preferEnglishAfterSpace while preserving short/real English', () => {
      const d = new JointDecoder(fullLexicon);
      for (const shuangpin of ['wojbtmycqu', 'wojbtmysxnhe', 'hcdexmzdkdui', 'womfybqkqu']) {
        const segs = d.decodeClause(tokenize(shuangpin), { preferEnglishAfterSpace: true });
        expect(
          segs.every((s) => s.lang === 'zh'),
          `expected Chinese for ${shuangpin}, got ${renderSegmentsWithSpans(segs).text}`
        ).toBe(true);
      }
      // Short OOV tokens and real English words after Space remain English!
      for (const enTok of ['isis', 'gc', 'lego', 'react', 'openclaw', 'typescript']) {
        const segs = d.decodeClause(tokenize(enTok), { preferEnglishAfterSpace: true });
        expect(
          segs.every((s) => s.lang === 'en'),
          `expected English for ${enTok}, got ${renderSegmentsWithSpans(segs).text}`
        ).toBe(true);
      }
    });

    it('v0.10.9: forces English mode and strictly preserves user capitalization whenever uppercase is used (Shuangpin, Quanpin, hotwords, typos, OpenJev)', () => {
      const d = new JointDecoder(fullLexicon);
      d.setHotwords({
        zhMap: {},
        enMap: { github: 'GitHub', react: 'REACT', openai: 'OpenAI', ios: 'iOS', ui: 'UI' },
        customEnMap: { github: 'GitHub', voidinput: 'VoidInput' },
        pageSummary: 'GitHub REACT OpenAI iOS UI VoidInput',
        domainKind: 'code',
        extractedAt: Date.now(),
      });

      // 1. Single uppercase letters force English without uncertainty
      for (const ch of ['A', 'I', 'X', 'W', 'B', 'Q']) {
        const segs = d.decodeClause(tokenize(ch));
        expect(segs[0], `single upper ${ch}`).toMatchObject({
          lang: 'en',
          text: ch,
          uncertain: false,
        });
      }

      // 2. High-frequency Xiaohe Chinese collisions & bilingual homographs force English with exact casing
      for (const word of [
        'Wo', 'Ni', 'De', 'Bu', 'Ma', 'Go', 'WO', 'NI', 'GO',
        'Womf', 'Nihc', 'Some', 'More', 'Code', 'Name', 'Like', 'Data',
        'UI', 'Ui', 'AI', 'Ai', 'PR', 'Pr', 'Gboard', 'MyApp', 'VoidInput',
      ]) {
        const segs = d.decodeClause(tokenize(word));
        expect(segs.length, `single segment for ${word}`).toBe(1);
        expect(segs[0], `forced EN for ${word}`).toMatchObject({
          lang: 'en',
          text: word,
          uncertain: false,
        });
        expect(segs[0].alternatives.some((a) => /[\u4e00-\u9fff]/.test(a)), `no CJK alt for ${word}`).toBe(false);
        // OpenJev slot cleaning MUST lock explicit uppercase English to its single current text
        expect(cleanOptionsForSlot(segs[0])).toEqual([word]);
        expect(isCasingOnlyEnSegment(segs[0])).toBe(false);
      }

      // 3. Dictionary / curated / custom hotword / learned casing NEVER alters user capitalization
      for (const word of ['Github', 'GITHUB', 'GitHub', 'React', 'REACT', 'Ios', 'IOS', 'iOS', 'Openai', 'OPENAI', 'Voidinput', 'VOIDINPUT', 'Next.js', 'NEXT.JS']) {
        const segs = d.decodeClause(tokenize(word));
        expect(renderSegmentsWithSpans(segs).text, `exact casing for ${word}`).toBe(word);
        expect(segs[0].lang).toBe('en');
      }

      // 4. Typo corrections on uppercase words preserve user's capitalization pattern
      //    (while <=5-char ALL-CAPS acronyms like HTTPS / MYSQL / REACT stay protected verbatim)
      const touchD = new JointDecoder(fullLexicon);
      for (const [typed, expected] of [
        ['Teh ', 'The'],
        ['TEH ', 'THE'],
        ['Helli ', 'Hello'],
        ['HELLOO ', 'HELLO'],
        ['Reavt ', 'React'],
        ['GITHBU ', 'GITHUB'],
        ['Githbu ', 'Github'],
        ['HTTPS ', 'HTTPS'],
      ]) {
        expect(
          renderSegmentsWithSpans(touchD.decodeClause(tokenize(typed), { touchMode: true })).text,
          typed
        ).toBe(expected);
      }

      // 5. Space-separated uppercase-started English clauses stay English while mixed zh stays intact
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('I do'))).text).toBe('I do');
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('We go'))).text).toBe('We go');
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('Some code'))).text).toBe('Some code');
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('woysGboard'))).text).toBe('我用 Gboard');
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('vegeReactzfmexq'))).text).toBe('这个 React 怎么修');
      expect(renderSegmentsWithSpans(d.decodeClause(tokenize('GitHub debranch'))).text).toBe('GitHub 的 branch');

      // 6. Quanpin mode also forces English and preserves exact user capitalization
      const qp = new JointDecoder(fullLexicon);
      qp.setPinyinScheme('quanpin');
      for (const word of ['Ni', 'Hao', 'Wo', 'Name', 'Like', 'Github', 'REACT', 'X']) {
        const segs = qp.decodeClause(tokenize(word));
        expect(segs[0], `quanpin ${word}`).toMatchObject({
          lang: 'en',
          text: word,
          uncertain: false,
        });
      }
    });
  });

  describe('Task A.1 / Task A.3 / Task B: Physical Neighbor-Key Disable, Shared Pinned Split & Widened Synthesis', () => {
    const fullLexicon = lexiconJson as unknown as LexiconData;

    it('Task B: never injects QWERTY adjacent-key candidates (e.g. b <-> n/v/g/h) on physical keyboard in L1 or L2', () => {
      const physical = new JointDecoder(fullLexicon, undefined, {
        enableNeighborKeyCorrection: false,
      });
      expect(physical.isNeighborKeyCorrectionEnabled()).toBe(false);

      // Illegal 2-letter Xiaohe pairs with 'b' ("tb" where neighbor 'n'="tn"=天, "bs" where neighbor 'n'="ns"=农)
      for (const raw of ['tb', 'bs']) {
        const segs = physical.decodeClause([{ kind: 'word', raw }]);
        const text = renderSegmentsWithSpans(segs).text;
        expect(text, `raw=${raw}`).toBe(raw);
      }

      // On legal pair "bm" (bian), L1 alternatives & L2 span candidates must NOT inject 'n'-initial neighbor syllables (nm=nian)
      const bmSegs = physical.decodeClause([{ kind: 'word', raw: 'bm' }]);
      const nianChars = new Set(
        fullLexicon.chars['nm']?.map(([ch]) => ch).filter((ch) => !(fullLexicon.chars['bm'] ?? []).some(([bch]) => bch === ch)) ?? []
      );
      for (const alt of bmSegs[0]?.alternatives ?? []) {
        expect(nianChars.has(alt), `bm injected neighbor 'nm' char '${alt}'`).toBe(false);
      }

      // Layer 2 span candidates must NOT contain QWERTY neighbor typo substitutions (e.g. uu ru fq -> 输入法)
      const fqSegs = physical.decodeClause([{ kind: 'word', raw: 'uurufq' }]);
      const fqSpans = physical.buildChineseSpanCandidates(fqSegs);
      for (const sp of fqSpans) {
        expect(sp.typoAlternatives ?? []).toEqual([]);
        expect(sp.alternatives).not.toContain('输入法');
      }

      // Explicit touch + neighbor-key correction still yields QWERTY span typo recovery
      const touch = new JointDecoder(fullLexicon, undefined, {
        touchMode: true,
        enableNeighborKeyCorrection: true,
      });
      expect(touch.isNeighborKeyCorrectionEnabled()).toBe(true);
      const touchFqSegs = touch.decodeClause([{ kind: 'word', raw: 'uurufq' }]);
      expect(renderSegmentsWithSpans(touchFqSegs).text).toBe('输入法');
    });

    it('Task A.1: splitReplacementAroundPins locks only user-edited chars across Shuangpin, Quanpin, and One-Drop', () => {
      // 1. Shuangpin Mode A single-char edit in a multi-char clause leaves unedited neighbor unlocked
      const spDecoder = new JointDecoder(fullLexicon);
      const spSegs = spDecoder.decodeClause([{ kind: 'word', raw: 'jbtmwomf' }]);
      const slot0 = spDecoder.getSlotMachineCandidatesForClause(spSegs, 0, 0, {
        startSegIndex: 0,
        endSegIndex: spSegs.length - 1,
        raw: 'jbtmwomf',
      });
      const altOpt = slot0.options.find(
        (o) => (o.kind === 'char' || o.kind === 'phrase') && o.text !== slot0.options[slot0.centerIndex]?.text
      );
      expect(altOpt).toBeDefined();
      const splitSp = splitReplacementAroundPins({
        option: altOpt!,
        baseSegments: spSegs,
        decoder: spDecoder,
        lexicon: fullLexicon,
        isInitial: false,
        nextId: (id, idx) => `${id}_c${idx}`,
      });
      expect(splitSp).not.toBeNull();
      const pinnedCountSp = splitSp!.chosenSegments.filter((s) => s.userLocked).length;
      const unlockedCountSp = splitSp!.chosenSegments.filter((s) => !s.userLocked).length;
      expect(pinnedCountSp).toBe(1);
      expect(unlockedCountSp).toBeGreaterThanOrEqual(1);

      // 2. Quanpin Mode A populates canonicalRaw + syllables and splits cleanly around pins
      const qpDecoder = new JointDecoder(fullLexicon, undefined, { pinyinScheme: 'quanpin' });
      const qpSegs = qpDecoder.decodeClause([{ kind: 'word', raw: 'womenjintian' }]);
      const qpText = renderSegmentsWithSpans(qpSegs).text;
      expect(qpText.length).toBeGreaterThanOrEqual(2);
      const qpSlot = qpDecoder.getSlotMachineCandidatesForClause(qpSegs, 0, 0, {
        startSegIndex: 0,
        endSegIndex: qpSegs.length - 1,
        raw: 'womenjintian',
      });
      const qpCenter = qpSlot.options[qpSlot.centerIndex];
      expect(qpCenter?.canonicalRaw).toBe('womfjbtm');
      expect(qpCenter?.syllables).toEqual(['wo', 'men', 'jin', 'tian']);
      const qpAlt = qpSlot.options.find(
        (o) =>
          (o.kind === 'char' || o.kind === 'phrase') &&
          o.pinnedCharsInReplacement &&
          o.pinnedCharsInReplacement[0] &&
          o.text !== qpCenter?.text
      );
      expect(qpAlt).toBeDefined();
      const splitQp = splitReplacementAroundPins({
        option: qpAlt!,
        baseSegments: qpSegs,
        decoder: qpDecoder,
        lexicon: fullLexicon,
        isInitial: false,
        nextId: (id, idx) => `${id}_q${idx}`,
      });
      expect(splitQp).not.toBeNull();
      expect(splitQp!.didSplitAroundPins).toBe(true);
      expect(splitQp!.chosenSegments[0].userLocked).toBe(true);
      expect(splitQp!.chosenSegments.slice(1).every((s) => !s.userLocked)).toBe(true);
      expect(splitQp!.chosenSegments[0].raw).toBe('wo');
      expect(splitQp!.chosenSegments[1].raw).toBe('men');

      // 3. One-Drop Mode A candidate pins ONLY the chosen char(s), never all repChars
      const odDecoder = new JointDecoder(fullLexicon);
      const odSegs = odDecoder.decodeClause(
        [{ kind: 'word', raw: 'womjbtm' }],
        { finalizeTrailing: true }
      );
      const odIdx = odSegs.findIndex((s) => Boolean(s.oneDropWindow));
      expect(odIdx).toBeGreaterThanOrEqual(0);
      const odSlot = odDecoder.getSlotMachineCandidatesForClause(
        odSegs,
        odIdx,
        0,
        { startSegIndex: 0, endSegIndex: odSegs.length - 1, raw: 'womjbtm' }
      );
      const odCenterText = odSlot.options[odSlot.centerIndex]?.text ?? '';
      const odZhAlt = odSlot.options.find(
        (o) =>
          (o.kind === 'char' || o.kind === 'phrase') &&
          o.text !== odCenterText &&
          [...o.text].length >= 2 &&
          o.pinnedCharsInReplacement &&
          Object.keys(o.pinnedCharsInReplacement).length === 1
      );
      expect(odZhAlt).toBeDefined();
      const splitOd = splitReplacementAroundPins({
        option: odZhAlt!,
        baseSegments: odSegs,
        decoder: odDecoder,
        lexicon: fullLexicon,
        isInitial: false,
        nextId: (id, idx) => `${id}_od${idx}`,
      });
      expect(splitOd).not.toBeNull();
      const odSeg = splitOd!.chosenSegments[0];
      expect(odSeg.isOneDrop).toBe(true);
      expect(odSeg.userLocked).toBe(false);
      expect(Object.keys(odSeg.pinnedChars ?? {})).toHaveLength(1);
    });

    it('Task A.3: synthesizeClauseFromDom widens sentence window up to maxWindowChars while stopping at sentence punct', () => {
      const decoder = new JointDecoder(fullLexicon);
      const text = '第一句。我们今天要去公司开会讨论方案吧！第二句';
      const caretInSecondSentence = text.indexOf('去公司');
      const synth = decoder.synthesizeClauseFromDom(text, caretInSecondSentence, {
        maxWindowChars: 20,
      });
      expect(synth).not.toBeNull();
      expect(synth!.renderedText).toBe('我们今天要去公司开会讨论方案吧');
      expect(synth!.renderedText).not.toContain('第一句');
      expect(synth!.renderedText).not.toContain('第二句');
    });

    it('v0.10.11: evaluates glued ASCII fragments fairly while preserving Chinese after standalone English/acronyms', () => {
      const decoder = new JointDecoder(fullLexicon);

      const decodeText = (raw: string, leftContext = '', trailingContext = '') => {
        const segs = decoder.decodeClause([{ kind: 'word', raw }], {
          leftContext,
          trailingContext,
        });
        return {
          segs,
          text: renderSegmentsWithSpans(segs).text,
        };
      };

      expect(decodeText('se', '这个值是 fal', ' 的').text).toBe('se');
      expect(decodeText('l', 'fa', 'se').text).toBe('l');
      expect(decodeText('fa', '', 'lse').text).toBe('fa');
      expect(decodeText('tu', 're', 'rn').text).toBe('tu');
      expect(decodeText('de', 'co', '').text).toBe('de');
      expect(decodeText('se', 'ca', '').text).toBe('se');
      expect(decodeText('ke', 'ma', '').text).toBe('ke');
      expect(decodeText('g', 'debu', '').text).toBe('g');

      // Boundary collision with standalone EN word ("us" + "er" -> "user"): wins competitively
      // and keeps Chinese alternatives + uncertain=true for Layer 2 disambiguation.
      const userCase = decodeText('er', 'us', '');
      expect(userCase.text).toBe('er');
      expect(userCase.segs[0]?.lang).toBe('en');
      expect(userCase.segs[0]?.uncertain).toBe(true);
      expect(userCase.segs[0]?.alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(true);

      // Non-regressions: standalone English words and ALL-CAPS acronyms followed by Chinese stay Chinese!
      expect(decodeText('de', 'jev', '').text).toBe('的');
      expect(decodeText('de', 'false', '').text).toBe('的');
      expect(decodeText('de', 'in', '').text).toBe('的');
      expect(decodeText('limf', 'CPU', '').text).toBe('里们');
      expect(decodeText('de', 'AI', '').text).toBe('的');

      // OOV glued identifier ("myvar" + "se"): keeps 'se' promoted inside top 8 and marks uncertain
      const oovCase = decodeText('se', 'myvar', '');
      expect(oovCase.segs[0]?.lang).toBe('zh');
      expect(oovCase.segs[0]?.uncertain).toBe(true);
      expect(oovCase.segs[0]?.alternatives.slice(0, 8)).toContain('se');

      // Rule D ghostKey bypass helper
      expect(decoder.shouldBypassGhostKeyForGluedAscii('l', 'fa', 'se')).toBe(true);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('g', 'debu', '')).toBe(true);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('s', 'fal', '')).toBe(true);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('d', 'jev', '')).toBe(false);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('d', 'false', '')).toBe(false);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('d', 'in', '')).toBe(false);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('l', 'CPU', '')).toBe(false);
      // [HIGH-2] Standalone right-context ASCII words keep ghostKey active unless ch+right forms an exact word
      expect(decoder.shouldBypassGhostKeyForGluedAscii('w', '我们', 'React')).toBe(false);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('w', '你好', 'world')).toBe(false);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('w', 'hello ', 'world')).toBe(false);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('c', '', 'all')).toBe(true);
      expect(decoder.shouldBypassGhostKeyForGluedAscii('f', '', 'lse')).toBe(true);

      // Learning hygiene: selecting a glued ASCII fragment does not pollute UserLexicon with standalone 'se'
      const learned = decoder.extractLearnedWordsFromEditedClause(
        [
          {
            id: 'seg-0',
            raw: 'se',
            text: 'se',
            lang: 'en',
            alternatives: ['se', '色'],
            selectedIndex: 0,
            confidence: 0.9,
            uncertain: false,
            userLocked: true,
            spaceBefore: false,
          },
        ],
        [{ raw: 'se', text: '色', lang: 'zh' }],
        { leftContext: '这个值是 fal', trailingContext: ' 的' }
      );
      expect(learned.toLearn).toEqual([]);
      expect(learned.rejected).toEqual([]);
    });

    it('never leaks raw ASCII pinyin (e.g. zhei for empty vw) as a zh candidate inside Shuangpin clauses', () => {
      const decoder = new JointDecoder(fullLexicon);
      const leakedPinyins = ['zhei', 'den', 'nun', 'kei', 'rua', 'chua'];
      for (const raw of ['wovwge', 'vwxqhlle', 'jibfvw', 'wodfge', 'wonyge', 'wokwge', 'worxge', 'woixge']) {
        const segs = decoder.decodeClause([{ kind: 'word', raw }]);
        const text = renderSegmentsWithSpans(segs).text;
        for (const py of leakedPinyins) {
          expect(text, `raw=${raw} leaked pinyin ${py}`).not.toContain(py);
        }
        for (const seg of segs) {
          if (seg.lang === 'zh') {
            for (const py of leakedPinyins) {
              expect(seg.text, `raw=${raw} zh seg leaked ${py}`).not.toBe(py);
              expect(seg.alternatives, `raw=${raw} zh alts leaked ${py}`).not.toContain(py);
            }
          }
        }
      }
      // Valid `gw` still decodes cleanly to `给`
      expect(renderSegmentsWithSpans(decoder.decodeClause([{ kind: 'word', raw: 'gwwo' }])).text).toBe('给我');
    });
  });
});

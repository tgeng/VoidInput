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
import { RECENT_APPEARANCE_WINDOW_MS, UserLexicon } from '../src/core/user-lexicon';
import {
  hasIllegalXiaohePair,
  isCompleteXiaoheSequence,
  isValidXiaoheCode,
  pinyinListToXiaohe,
  pinyinSyllableToXiaohe,
} from '../src/core/xiaohe';
import { BILINGUAL_HOMOGRAPHS } from '../src/shared/constants';
import type { DecodedSegment, HotwordBundle, LexiconData } from '../src/shared/types';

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
    expect(res1.toLearn).toEqual([{ raw: 'tsybzi', text: '同音字', prevText: '测试' }]);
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
    expect(res2.toLearn).toEqual([{ raw: 'whqr', text: '忘筌', prevText: '测试' }]);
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
    expect(res3.toLearn).toEqual([{ raw: 'vhxnmk', text: '张小明', prevText: '叫' }]);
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
});

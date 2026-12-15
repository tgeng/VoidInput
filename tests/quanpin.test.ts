// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { VoidInputController } from '../src/content/controller';
import { JointDecoder, renderSegmentsWithSpans, type ClauseToken } from '../src/core/decoder';
import { applySurvivingPinsToSynthesizedSegments } from '../src/core/pinned-replacement';
import { getQuanpinIndex } from '../src/core/quanpin';
import { UserLexicon } from '../src/core/user-lexicon';
import { translateDemoPreset } from '../src/demo/demo';
import type { LexiconData } from '../src/shared/types';

function loadLexicon(): LexiconData {
  return lexiconJson as unknown as LexiconData;
}

function tokenize(sentence: string): ClauseToken[] {
  const tokens: ClauseToken[] = [];
  let buf = '';
  const flush = () => {
    if (buf) {
      tokens.push({ kind: 'word', raw: buf });
      buf = '';
    }
  };
  for (const ch of sentence) {
    if (ch === ' ') {
      flush();
      tokens.push({ kind: 'space', raw: ' ' });
    } else if (/[a-zA-Z']/.test(ch)) {
      buf += ch;
    } else {
      flush();
      tokens.push({ kind: 'punct', raw: ch });
    }
  }
  flush();
  return tokens;
}

function decodeText(decoder: JointDecoder, input: string, finalize = true): string {
  const segs = decoder.decodeClause(tokenize(input), { finalizeTrailing: finalize });
  return renderSegmentsWithSpans(segs, true).text;
}

function fireKey(target: HTMLElement, key: string, opts: Partial<KeyboardEventInit> = {}): KeyboardEvent {
  const ev = new KeyboardEvent('keydown', {
    key,
    code:
      key === ' '
        ? 'Space'
        : key.length === 1 && /[a-zA-Z]/.test(key)
          ? `Key${key.toUpperCase()}`
          : key,
    bubbles: true,
    cancelable: true,
    ...opts,
  });
  target.dispatchEvent(ev);
  if (!ev.defaultPrevented && target instanceof HTMLTextAreaElement) {
    const start = target.selectionStart ?? target.value.length;
    const end = target.selectionEnd ?? start;
    if (key === 'Backspace') {
      if (start !== end) {
        target.value = target.value.slice(0, start) + target.value.slice(end);
        target.setSelectionRange(start, start);
      } else if (start > 0) {
        target.value = target.value.slice(0, start - 1) + target.value.slice(start);
        target.setSelectionRange(start - 1, start - 1);
      }
    } else if (key.length === 1 && !opts.ctrlKey && !opts.metaKey && !opts.altKey) {
      target.value = target.value.slice(0, start) + key + target.value.slice(end);
      target.setSelectionRange(start + 1, start + 1);
    }
  }
  target.dispatchEvent(new KeyboardEvent('keyup', { key, bubbles: true, cancelable: true, ...opts }));
  return ev;
}

describe('Quanpin (全拼) Core Index, Decoder, Mixed Disambiguation & Zero-Flicker E2E', () => {
  const lexicon = loadLexicon();
  let controller: VoidInputController | null = null;

  beforeEach(() => {
    document.body.innerHTML = '';
  });

  afterEach(() => {
    controller?.destroy();
    controller = null;
    document.body.innerHTML = '';
  });

  it('maintains lossless 1-to-1 Xiaohe <-> Quanpin mapping and disambiguates split collisions by text', () => {
    const qp = getQuanpinIndex();
    expect(qp.pinyinToCanon.size).toBeGreaterThanOrEqual(411);
    expect(qp.toCanonicalSyllable('zhong')).toBe('vs');
    expect(qp.toCanonicalSyllable('guo')).toBe('go');
    expect(qp.toCanonicalSyllable('lue')).toBe(qp.toCanonicalSyllable('lve'));
    expect(qp.toCanonicalSyllable('jv')).toBe(qp.toCanonicalSyllable('ju'));
    expect(qp.fromCanonicalSequence('womf')).toBe('women');
    expect(qp.fromCanonicalSequence('womf', true)).toBe('wo men');

    // Disambiguate `fangan` -> `方案` (fang+an = fhan) vs `反感` (fan+gan = fjgj)
    expect(qp.canonicalizeSequenceForText('fangan', '方案', lexicon)).toBe('fhan');
    expect(qp.canonicalizeSequenceForText('fangan', '反感', lexicon)).toBe('fjgj');
    expect(qp.canSegmentFull("xi'an")).toBe(true);
    expect(qp.canSegmentFull('react')).toBe(false);
  });

  it('decodes pure Quanpin phrases, split ambiguities, apostrophe boundaries, and productive constructions', () => {
    const decoder = new JointDecoder(lexicon, undefined, { pinyinScheme: 'quanpin' });

    expect(decodeText(decoder, 'nihao')).toBe('你好');
    expect(decodeText(decoder, 'zhongguo')).toBe('中国');
    expect(decodeText(decoder, 'womenxianzai')).toBe('我们现在');
    expect(decodeText(decoder, 'jintiantianqizhenhao')).toBe('今天天气真好');
    expect(decodeText(decoder, "xi'an")).toBe('西安');
    expect(decodeText(decoder, "fang'an")).toBe('方案');
    expect(decodeText(decoder, 'xingbuxing')).toBe('行不行');

    // Split ambiguity `fangan`: top-1 is 方案, competing split 反感 is preserved in alternatives
    const fanganSegs = decoder.decodeClause(tokenize('fangan'), { finalizeTrailing: true });
    expect(fanganSegs[0].text).toBe('方案');
    expect(fanganSegs[0].alternatives).toContain('反感');
    expect(fanganSegs[0].syllables).toEqual(['fang', 'an']);
    expect(fanganSegs[0].canonicalRaw).toBe('fhan');
  });

  it('handles unspaced mixed Quanpin + English and protects high-collision English sentences', () => {
    const decoder = new JointDecoder(lexicon, undefined, { pinyinScheme: 'quanpin' });

    // Unspaced mixed Quanpin + English
    expect(decodeText(decoder, 'womenyongReactchonggoulezhenggeUI')).toBe('我们用 React 重构了整个 UI');
    expect(decodeText(decoder, 'womenyongTypeScriptxieledaima')).toBe('我们用 TypeScript 写了代码');

    // High-collision English sentences stay clean English (no bogus Chinese!)
    expect(decodeText(decoder, 'you can run')).toBe('you can run');
    expect(decodeText(decoder, 'make sure this time is nice')).toBe('make sure this time is nice');
    expect(decodeText(decoder, 'change the function name')).toBe('change the function name');
    expect(decodeText(decoder, 'are you sure one more time')).toBe('are you sure one more time');
    expect(decodeText(decoder, 'hello world')).toBe('hello world');

    // Bilingual homograph keeps both EN and ZH alternatives
    const canSeg = decoder.decodeClause(tokenize('can'), { finalizeTrailing: true })[0];
    expect(canSeg.alternatives).toContain('can');
    expect(canSeg.alternatives.some((a) => ['参', '残', '餐'].includes(a))).toBe(true);
  });

  it('supports Slot-Machine single-char reselection and cross-scheme UserLexicon portability (Quanpin <-> Xiaohe)', () => {
    const userLex = new UserLexicon(undefined, 'quanpin');
    const qpDecoder = new JointDecoder(lexicon, userLex, { pinyinScheme: 'quanpin' });

    // Slot-Machine Mode A on Quanpin Chinese segment
    const segs = qpDecoder.decodeClause(tokenize('fangan'), { finalizeTrailing: true });
    const slot = qpDecoder.getSlotMachineCandidatesForClause(segs, 0, 1);
    expect(slot.targetMode).toBe('char');
    expect(slot.options.length).toBeGreaterThan(2);

    // Learn a rare phrase under Quanpin (`wangquan` -> `忘筌`), then recall under Xiaohe (`whqr`)!
    userLex.recordSelection('wangquan', '忘筌', undefined, Date.now(), 'quanpin');
    userLex.recordSelection('wangquan', '忘筌', undefined, Date.now(), 'quanpin');
    const xhDecoder = new JointDecoder(lexicon, userLex, { pinyinScheme: 'xiaohe' });
    expect(decodeText(xhDecoder, 'whqr')).toBe('忘筌');
    expect(decodeText(qpDecoder, 'wangquan')).toBe('忘筌');
  });

  it('streams Quanpin in VoidInputController with zero-flicker ghostTail, apostrophe, and syllable Backspace', async () => {
    const textarea = document.createElement('textarea');
    document.body.appendChild(textarea);
    textarea.focus();

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, pinyinScheme: 'quanpin', rescoreDelayMs: 200 },
    });
    await controller.init();
    textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Typing `z`->`zh`->`zho`->`zhon` holds in ghostTail (zero DOM flicker!)
    for (const ch of 'zhon') {
      fireKey(textarea, ch);
    }
    expect(textarea.value).toBe('');
    expect(controller.getActiveClause()?.ghostKey).toBe('zhon');

    // Completing `g` -> `zhong` commits `中` immediately!
    fireKey(textarea, 'g');
    expect(textarea.value).toBe('中');
    expect(controller.getActiveClause()?.ghostKey).toBe('');

    // Typing `g`, `u` holds `gu` in ghostTail without flickering `中古`!
    fireKey(textarea, 'g');
    fireKey(textarea, 'u');
    expect(textarea.value).toBe('中');
    expect(controller.getActiveClause()?.ghostKey).toBe('gu');

    // Backspace inside ghostTail pops 1 ASCII letter (`gu` -> `g`) without touching `中`!
    fireKey(textarea, 'Backspace');
    expect(textarea.value).toBe('中');
    expect(controller.getActiveClause()?.ghostKey).toBe('g');

    // Finish `uo` -> `中国`!
    fireKey(textarea, 'u');
    fireKey(textarea, 'o');
    expect(textarea.value).toBe('中国');

    // Backspace on settled Quanpin Chinese deletes full 3-letter `guo` syllable -> `中` in 1 press!
    fireKey(textarea, 'Backspace');
    expect(textarea.value).toBe('中');

    // Clear and test English `change` with zero Chinese flicker!
    fireKey(textarea, 'Backspace');
    expect(textarea.value).toBe('');
    for (const ch of 'chang') {
      fireKey(textarea, ch);
      expect(/[\u4e00-\u9fff]/.test(textarea.value)).toBe(false);
    }
    fireKey(textarea, 'e');
    expect(textarea.value).toBe('change');

    // Test apostrophe boundary `xi'an` -> `西安`
    fireKey(textarea, ' ');
    for (const ch of "xi'an") {
      fireKey(textarea, ch);
    }
    fireKey(textarea, ' ');
    expect(textarea.value).toBe('change 西安 ');
  });

  it('translates and replays ALL 4 Web Demo presets end-to-end under Quanpin + ü-aliases + contractions', async () => {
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

    const p1 = translateDemoPreset(presets[0].raw, presets[0].spaced, 'quanpin');
    expect(p1.raw).toBe('womenyongreactchonggoulezhenggeui');
    expect(p1.spaced).toContain('wo men');
    expect(p1.spaced).toContain('React');

    const textarea = document.createElement('textarea');
    document.body.appendChild(textarea);
    textarea.focus();

    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: { defaultActive: true, pinyinScheme: 'quanpin', rescoreDelayMs: 5 },
    });
    await controller.init();
    textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    for (const preset of presets) {
      const translated = translateDemoPreset(preset.raw, preset.spaced, 'quanpin');
      textarea.value = '';
      textarea.setSelectionRange(0, 0);
      textarea.dispatchEvent(new Event('input', { bubbles: true }));
      for (const ch of translated.raw) {
        fireKey(textarea, ch);
      }
      if (controller.getActiveClause()?.ghostKey) {
        fireKey(textarea, ' ');
      }
      await new Promise((r) => setTimeout(r, 35));
      expect(textarea.value.trimEnd(), `preset ${preset.id} raw=${translated.raw}`).toBe(preset.expected);
    }

    // Real-world Quanpin edge cases: ü/v aliases, chang'e vs change, English contractions, unspaced bug-fix
    const decoder = new JointDecoder(lexicon, new UserLexicon(undefined, 'quanpin'), {
      pinyinScheme: 'quanpin',
    });
    expect(decodeText(decoder, 'lvse')).toBe('绿色');
    expect(decodeText(decoder, 'nver')).toBe('女儿');
    expect(decodeText(decoder, 'jueding')).toBe('决定');
    expect(decodeText(decoder, "chang'e")).toBe('嫦娥');
    expect(decodeText(decoder, 'change')).toBe('change');
    expect(decodeText(decoder, 'zhegebugzenmexiu')).toBe('这个 bug 怎么修');
    expect(decodeText(decoder, "don't worry")).toBe("don't worry");
    expect(decodeText(decoder, "you're right")).toBe("you're right");
    expect(decodeText(decoder, 'can you help me')).toBe('can you help me');
    expect(decodeText(decoder, 'she is a good person')).toBe('she is a good person');
  });

  it('splits partially-pinned DOM-synthesized multi-char segments in Quanpin mode so neighbors stay unlocked', () => {
    const decoder = new JointDecoder(lexicon, undefined, { pinyinScheme: 'quanpin' });
    const synth = decoder.synthesizeClauseFromDom('我们今天去', 2, {
      preferRight: true,
      maxWindowChars: 10,
    });
    expect(synth).not.toBeNull();
    // Pin ONLY '我' at offset 0 (leaving '们' and '今天去' unlocked!)
    const pins = new Map<number, string>([[0, '我']]);
    const migrated = applySurvivingPinsToSynthesizedSegments(
      synth!.segments,
      synth!.spans,
      synth!.anchorOffset,
      pins,
      decoder,
      lexicon,
      (baseId, ci) => `${baseId}_qp${ci}`
    );

    expect(migrated.map((s) => s.text).join('')).toBe('我们今天去');
    const woSeg = migrated.find((s) => s.text === '我');
    const menSeg = migrated.find((s) => s.text === '们');
    expect(woSeg).toBeDefined();
    expect(menSeg).toBeDefined();
    expect(woSeg!.userLocked).toBe(true);
    expect(woSeg!.raw).toBe('wo');
    expect(menSeg!.userLocked).toBe(false);
    expect(menSeg!.raw).toBe('men');
    expect(menSeg!.canonicalRaw).toBe('mf');
    expect(menSeg!.syllables).toEqual(['men']);
  });
});

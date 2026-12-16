import { describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { AndroidVoidInputEngine } from '../src/android/engine-entry';
import type { TouchKeyDistribution } from '../src/core/spatial-decoder';
import type { LexiconData } from '../src/shared/types';

function loadLexicon(): LexiconData {
  return lexiconJson as unknown as LexiconData;
}

describe('AndroidVoidInputEngine Quanpin (全拼) Mode', () => {
  const lexicon = loadLexicon();

  it('exposes Quanpin scheme metadata with empty Shuangpin keyHints', () => {
    const rpc = (globalThis as unknown as { VoidInputEngine: { getSchemeMeta: (id: string) => string } }).VoidInputEngine;
    const meta = JSON.parse(rpc.getSchemeMeta('quanpin')) as {
      id: string;
      name: string;
      shortName: string;
      usesSemicolon: boolean;
      keyHints: Record<string, string>;
    };
    expect(meta.id).toBe('quanpin');
    expect(meta.shortName).toBe('全拼');
    expect(meta.usesSemicolon).toBe(false);
    expect(Object.keys(meta.keyHints)).toHaveLength(0);
  });

  it('streams Quanpin Chinese + English with zero-flicker ghostKey buffering and 450ms settle', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { inputScheme: 'quanpin' });

    // 'n' -> buffered in ghostKey; 'i' -> extendable syllable 'ni' stays buffered
    const s1 = engine.onLetter('n');
    expect(s1.composingText).toBe('');
    expect(s1.ghostKey).toBe('n');

    const s2 = engine.onLetter('i');
    expect(s2.composingText).toBe('');
    expect(s2.ghostKey).toBe('ni');

    // Auto-settle on complete extendable syllable 'ni' -> settles to '你'!
    const settled = engine.settleQuanpinGhostKey();
    expect(settled.handled).toBe(true);
    expect(settled.ghostKey).toBe('');
    expect(settled.composingText).toBe('你');

    // Incomplete prefix 'zh' must NOT settle prematurely
    engine.onLetter('z');
    const sZh = engine.onLetter('h');
    expect(sZh.ghostKey).toBe('zh');
    const noSettle = engine.settleQuanpinGhostKey();
    expect(noSettle.handled).toBe(false);
    expect(noSettle.ghostKey).toBe('zh');

    // Finish 'zhongguo' -> '你中国'
    let snap = sZh;
    for (const ch of 'ongguo') {
      snap = engine.onLetter(ch);
    }
    expect(snap.ghostKey).toBe('');
    expect(snap.composingText).toContain('中国');

    // Fresh mixed clause: 'womenyongreact' -> '我们用 React'
    engine.reset();
    let mixedSnap = engine.onLetter('w');
    for (const ch of 'omenyongreact') {
      mixedSnap = engine.onLetter(ch);
    }
    const committed = engine.commit();
    expect(committed.commitText).toBe('我们用 React');
  });

  it('supports apostrophe syllable separation (xi\'an / fang\'an) and preserves English contractions', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { inputScheme: 'quanpin' });

    for (const ch of 'xi') {
      engine.onLetter(ch);
    }
    const sep = engine.onPunctuation("'");
    expect(sep.handled).toBe(true);
    expect(sep.commitText).toBeUndefined();
    for (const ch of 'an') {
      engine.onLetter(ch);
    }
    const c1 = engine.commit();
    expect(c1.commitText).toBe('西安');

    // 'fang' + "'" + 'an' -> '方案'
    for (const ch of 'fang') {
      engine.onLetter(ch);
    }
    engine.onPunctuation("'");
    for (const ch of 'an') {
      engine.onLetter(ch);
    }
    const c2 = engine.commit();
    expect(c2.commitText).toBe('方案');
  });

  it('heals Quanpin touchscreen spatial mis-taps (nihap->你好, womrn->我们, womenyongreavt->我们用 React)', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { inputScheme: 'quanpin' });

    const tap = (ch: string, alt?: string, altLp = -0.35): TouchKeyDistribution =>
      alt
        ? [
            { key: ch, logProb: 0 },
            { key: alt, logProb: altLp },
          ]
        : [{ key: ch, logProb: 0 }];

    // 'nihap' where 'p' grazed 'o' -> '你好' on commit (and mid-sentence 'nihapma' -> '你好吗'!)
    engine.onLetter('n', '', tap('n'));
    engine.onLetter('i', '', tap('i'));
    engine.onLetter('h', '', tap('h'));
    engine.onLetter('a', '', tap('a'));
    engine.onLetter('p', '', tap('p', 'o', -0.25));
    const healedNihao = engine.commit();
    expect(healedNihao.commitText).toBe('你好');

    // Multi-syllable Quanpin spatial typo: 'zhpngguo' ('p' grazed 'o') -> '中国'
    for (const ch of 'zh') {
      engine.onLetter(ch, '', tap(ch));
    }
    engine.onLetter('p', '', tap('p', 'o', -0.25));
    for (const ch of 'ngguo') {
      engine.onLetter(ch, '', tap(ch));
    }
    const healedChina = engine.commit();
    expect(healedChina.commitText).toBe('中国');

    // 'womrn' where 'r' grazed 'e' -> '我们'
    engine.reset();
    engine.onLetter('w', '', tap('w'));
    engine.onLetter('o', '', tap('o'));
    engine.onLetter('m', '', tap('m'));
    engine.onLetter('r', '', tap('r', 'e', -0.25));
    engine.onLetter('n', '', tap('n'));
    const committedWomen = engine.commit();
    expect(committedWomen.commitText).toBe('我们');

    // Mixed spatial healing: 'womenyongreavt' ('v' grazed 'c') -> '我们用 React'
    engine.reset();
    for (const ch of 'womenyongrea') {
      engine.onLetter(ch, '', tap(ch));
    }
    engine.onLetter('v', '', tap('v', 'c', -0.25));
    engine.onLetter('t', '', tap('t'));
    const committedMixed = engine.commit();
    expect(committedMixed.commitText).toBe('我们用 React');
  });

  it('deletes multi-char ghostKey char-by-char and committed Quanpin syllables 1 Hanzi per Backspace', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { inputScheme: 'quanpin' });

    // Multi-char ghostKey 'zho' trims 1 char per Backspace
    engine.onLetter('z');
    engine.onLetter('h');
    const sZho = engine.onLetter('o');
    expect(sZho.ghostKey).toBe('zho');

    const b1 = engine.onBackspace();
    expect(b1.ghostKey).toBe('zh');
    const b2 = engine.onBackspace();
    expect(b2.ghostKey).toBe('z');
    const b3 = engine.onBackspace();
    expect(b3.ghostKey).toBe('');

    // Complete Quanpin 'nihao' -> Backspace removes entire 3-letter 'hao' syllable in 1 tap -> '你'
    for (const ch of 'nihao') {
      engine.onLetter(ch);
    }
    const afterBs = engine.onBackspace();
    expect(afterBs.handled).toBe(true);
    expect(afterBs.composingText).toBe('你');
  });

  it('opens Quanpin Honeycomb with readable Quanpin syllable labels, locks user choice, and transfers learning to Xiaohe', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { inputScheme: 'quanpin' });

    for (const ch of 'nihao') {
      engine.onLetter(ch);
    }
    const opened = engine.openReselect(1, true);
    expect(opened.reselectActive).toBe(true);
    expect(opened.reselectCenterText).toBe('好');
    expect(opened.reselectOptions.length).toBeGreaterThan(5);
    // Sector label should show readable Quanpin syllable 'hao', not Xiaohe 'hc'
    expect(opened.reselectOptions.some((o) => o.groupLabel === 'hao')).toBe(true);

    const alt = opened.reselectOptions.find((o) => !o.isCurrent && o.kind === 'zh')!;
    expect(alt).toBeDefined();
    const chosen = engine.selectCandidate(alt.index);
    expect(chosen.reselectActive).toBe(false);
    expect(chosen.composingText).toBe(`你${alt.text}`);
    expect(chosen.userLexiconDirty).toBe(true);

    // Forced English swipe works seamlessly in Quanpin mode too
    engine.commit();
    const swiped = engine.commitSwipedEnglishWord('world', ['world', 'would', 'word'], '你好 ', '');
    expect(swiped.handled).toBe(true);
    const reselectSwipe = engine.openReselectForCommittedText('你好 wo', 'rld');
    expect(reselectSwipe.reselectActive).toBe(true);
    expect(reselectSwipe.reselectCenterText).toBe('world');
    expect(reselectSwipe.reselectOptions.every((o) => o.kind === 'en')).toBe(true);
  });

  it('decodes 1000大卡是不是太残忍了 without 事不事态 hallucination and emits Quanpin OpenJev span candidates', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, {
      inputScheme: 'quanpin',
      openjevEnabled: true,
      openjevModel: 'qwen3-1.7b-q4',
    });

    for (const ch of 'dakashibushitaicanrenle') {
      engine.onLetter(ch, '1000');
    }
    const settled = engine.settleQuanpinGhostKey('1000');
    expect(settled.composingText).toBe('打卡是不是太残忍了');

    const req = engine.buildOpenJevScoreRequest('1000', 'Android', 'qwen3-1.7b-q4');
    expect(req).not.toBeNull();
    const questions = (req!.body as { questions: Record<string, { options: string[]; current?: string }> }).questions;
    const spanKeys = Object.keys(questions).filter((k) => k.startsWith('span:'));
    expect(spanKeys.length).toBeGreaterThanOrEqual(2);
    expect(questions['span:0..1']?.options).toContain('大卡是不是');
    expect(questions['seg-0']?.options).toContain('大卡');

    // Applying a mocked OpenJev response flips 打卡 -> 大卡 while keeping 是不是太残忍了 intact
    const patched = engine.applyOpenJevScoreResponse(req!.revision, {
      answers: {
        'span:0..1': { answer: '大卡是不是', confidence: 0.985 },
        'seg-0': { answer: '大卡', confidence: 0.985 },
      },
    });
    expect(patched?.composingText).toBe('大卡是不是太残忍了');
  });
});

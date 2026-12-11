import { describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { AndroidVoidInputEngine } from '../src/android/engine-entry';
import type { LexiconData } from '../src/shared/types';

function loadLexicon(): LexiconData {
  return lexiconJson as unknown as LexiconData;
}

describe('AndroidVoidInputEngine (headless QuickJS core bridge)', () => {
  const lexicon = loadLexicon();

  it('holds 1st odd Xiaohe key in ghostKey and streams mixed Chinese + English directly', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // 1st key 'w' held in ghostKey without emitting garbage into composingText
    const s1 = engine.onLetter('w');
    expect(s1.handled).toBe(true);
    expect(s1.ghostKey).toBe('w');
    expect(s1.composingText).toBe('');

    // 2nd key 'o' completes 'wo' -> '我'
    const s2 = engine.onLetter('o');
    expect(s2.ghostKey).toBe('');
    expect(s2.composingText).toBe('我');

    // Type 'mfysreact' -> '我们用 React'
    let snap = s2;
    for (const ch of 'mfysreact') {
      snap = engine.onLetter(ch);
    }
    expect(snap.composingText).toBe('我们用 React');

    // Commit cleanly
    const committed = engine.commit();
    expect(committed.commitText).toBe('我们用 React');
    expect(committed.composingText).toBe('');
  });

  it('handles Backspace syllable deletion, Chinese punctuation, and decimal numbers', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    for (const ch of 'womf') {
      engine.onLetter(ch);
    }
    // Type odd ghost key 'n', backspace clears ghostKey first
    const g = engine.onLetter('n');
    expect(g.ghostKey).toBe('n');
    expect(g.composingText).toBe('我们');

    const b1 = engine.onBackspace();
    expect(b1.handled).toBe(true);
    expect(b1.ghostKey).toBe('');
    expect(b1.composingText).toBe('我们');

    // Next backspace deletes 1 full Xiaohe syllable ('mf' -> '们')
    const b2 = engine.onBackspace();
    expect(b2.handled).toBe(true);
    expect(b2.composingText).toBe('我');

    // Punctuation '.' after Chinese commits with '。'
    const p = engine.onPunctuation('.');
    expect(p.handled).toBe(true);
    expect(p.commitText).toBe('我。');

    // Decimal dot after digit stays ASCII '.'
    const numDot = engine.onPunctuation('.', '圆周率是 3');
    expect(numDot.handled).toBe(false);
  });

  it('supports Slot-Machine candidate reselection, locks choice, and learns into UserLexicon', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    for (const ch of 'nihc') {
      engine.onLetter(ch);
    }
    const opened = engine.openReselect(2, true);
    expect(opened.reselectActive).toBe(true);
    expect(opened.reselectOptions.length).toBeGreaterThan(1);

    const altIdx = opened.reselectOptions.findIndex((o) => !o.isCurrent);
    expect(altIdx).toBeGreaterThanOrEqual(0);
    const chosen = engine.selectCandidate(altIdx);
    expect(chosen.reselectActive).toBe(false);
    expect(chosen.composingText).toBe(opened.reselectOptions[altIdx].text);
    expect(chosen.userLexiconDirty).toBe(true);

    const exported = engine.exportUserLexicon();
    expect(Object.keys(exported.unigrams).length).toBeGreaterThan(0);
  });

  it('builds OpenJev score requests and enforces 0% hallucination on response patches', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    for (const ch of 'qrlide') {
      engine.onLetter(ch);
    }
    const built = engine.buildOpenJevScoreRequest('', 'WeChat');
    if (built) {
      // Stale revision must be ignored cleanly
      const stale = engine.applyOpenJevScoreResponse(built.revision - 1, { answers: [] });
      expect(stale).toBeNull();

      // Hallucinated text outside segment.alternatives must NEVER be applied
      const safe = engine.applyOpenJevScoreResponse(built.revision, {
        answers: [{ id: 'seg_0', best: '完全幻觉词', confidence: 0.99 }],
      });
      expect(safe).not.toBeNull();
      expect(safe!.composingText).not.toContain('完全幻觉词');
    }
  });
});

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

    const alt = opened.reselectOptions.find((o) => !o.isCurrent)!;
    expect(alt).toBeDefined();
    const chosen = engine.selectCandidate(alt.index);
    expect(chosen.reselectActive).toBe(false);
    expect(chosen.composingText).toBe(alt.replacementText);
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

  it('heals mis-tapped adjacent Xiaohe keys using 2D Gaussian spatial distributions + LM', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // User intended "womf" (我们) but tapped near 'p'/'o' border and 'd'/'f' border -> nearest keys "wpmd"!
    engine.onLetter('w', '', [{ key: 'w', logProb: 0 }]);
    engine.onLetter('p', '', [
      { key: 'p', logProb: -0.25 },
      { key: 'o', logProb: -0.45 },
    ]);
    engine.onLetter('m', '', [{ key: 'm', logProb: 0 }]);
    const snap = engine.onLetter('d', '', [
      { key: 'd', logProb: -0.22 },
      { key: 'f', logProb: -0.38 },
      { key: 's', logProb: -1.8 },
    ]);

    expect(snap.composingText).toBe('我们');
    expect(snap.resolvedLastRaw).toBe('womf');
  });

  it('heals mis-tapped English words ("reavt" -> "React") and mixed Chinese+English via spatial model', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // Intended "react" -> tapped 'v' near 'c'/'v' border ("reavt")
    engine.onLetter('r', '', [{ key: 'r', logProb: 0 }]);
    engine.onLetter('e', '', [{ key: 'e', logProb: 0 }]);
    engine.onLetter('a', '', [{ key: 'a', logProb: 0 }]);
    engine.onLetter('v', '', [
      { key: 'v', logProb: -0.2 },
      { key: 'c', logProb: -0.35 },
    ]);
    const snap = engine.onLetter('t', '', [{ key: 't', logProb: 0 }]);

    expect(snap.composingText.toLowerCase()).toBe('react');
  });

  it('supports Honeycomb live preview -> cancel -> preview -> confirm workflow with priority-ranked candidates', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    for (const ch of 'nihc') {
      engine.onLetter(ch);
    }

    const opened = engine.openReselect(2, true);
    expect(opened.reselectActive).toBe(true);
    expect(opened.reselectCenterText.length).toBeGreaterThan(0);
    // Candidates must be ordered descending by probability priority (closest to center first!)
    expect(opened.reselectOptions[0].priority).toBeGreaterThanOrEqual(
      opened.reselectOptions[opened.reselectOptions.length - 1].priority
    );

    const alt = opened.reselectOptions.find((o) => !o.isCurrent)!;
    const previewed = engine.previewCandidate(alt.index);
    expect(previewed.reselectActive).toBe(true);
    expect(previewed.composingText).toBe(alt.replacementText);

    // Dragging back to center / canceling restores original "你好"
    const canceled = engine.cancelPreview();
    expect(canceled.reselectActive).toBe(false);
    expect(canceled.composingText).toBe('你好');

    // Re-open, preview, and confirm on finger release
    const reopened = engine.openReselect(2, true);
    const alt2 = reopened.reselectOptions.find((o) => !o.isCurrent)!;
    engine.previewCandidate(alt2.index);
    const confirmed = engine.confirmPreview();
    expect(confirmed.reselectActive).toBe(false);
    expect(confirmed.composingText).toBe(alt2.replacementText);
    expect(confirmed.userLexiconDirty).toBe(true);
  });

  it('applies aggressive QWERTY-aware English spell-check on touchscreen (3-4 char, 5-char neighbor, >=6 char edit-2) without hurting Chinese or desktop', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    const typeSentence = (input: string): string => {
      engine.commit();
      let composing = '';
      for (const ch of input) {
        const snap = ch === ' ' ? engine.onSpace() : engine.onLetter(ch);
        composing = snap.composingText;
      }
      return composing;
    };

    // 3-char & 4-char QWERTY slips + 5-char neighbor slips + >=6-char edit-2 slips
    expect(typeSentence('tge ')).toBe('the ');
    expect(typeSentence('yiu ')).toBe('you ');
    expect(typeSentence('thst ')).toBe('that ');
    expect(typeSentence('wirh ')).toBe('with ');
    expect(typeSentence('frok ')).toBe('from ');
    expect(typeSentence('jusr ')).toBe('just ');
    expect(typeSentence('helli wirld ')).toBe('hello world ');
    expect(typeSentence('abour woukd rhink ')).toBe('about would think ');
    expect(typeSentence('definatly probaly becasue ')).toBe('definitely probably because ');
    expect(typeSentence('tomorow somthing ')).toBe('tomorrow something ');

    // Protects exact Chinese Xiaohe phrases & live valid prefixes & ALL-CAPS acronyms
    expect(typeSentence('nihc')).toBe('你好');
    expect(typeSentence('womf')).toBe('我们');
    expect(typeSentence('abou')).toBe('abou');
    expect(typeSentence('API ')).toBe('API ');
    expect(typeSentence('SQL ')).toBe('SQL ');

    // Mixed unspaced Chinese + mistyped English heals cleanly on touchscreen!
    expect(typeSentence('womfysreavt')).toBe('我们用 React');
  });
});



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
    const opened = engine.openReselect(1, true);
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

    const opened = engine.openReselect(1, true);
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
    const reopened = engine.openReselect(1, true);
    expect(reopened.reselectCenterText).toBe('好');
    const alt2 = reopened.reselectOptions.find((o) => !o.isCurrent)!;
    engine.previewCandidate(alt2.index);
    const confirmed = engine.confirmPreview();
    expect(confirmed.reselectActive).toBe(false);
    expect(confirmed.composingText).toBe(alt2.replacementText);
    expect(confirmed.userLexiconDirty).toBe(true);
  });

  it('targets the character immediately to the right of the cursor and does NOT pop up Honeycomb at end-of-clause on tap', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // Type "今天天气" (4 chars across 2 two-char words)
    for (const ch of 'jbtmtmqi') {
      engine.onLetter(ch);
    }
    const snap = engine.onLetter('a');
    engine.onBackspace(); // clear ghost key 'a'
    expect(snap.composingText).toBe('今天天气');

    // Look-Right-First: cursor sits to the LEFT of the selected character!
    // |今天天气 -> 今, 今|天天气 -> 天, 今天|天气 -> 天, 今天天|气 -> 气
    expect(engine.openReselect(0, true, false).reselectCenterText).toBe('今');
    expect(engine.openReselect(1, true, false).reselectCenterText).toBe('天');
    expect(engine.openReselect(2, true, false).reselectCenterText).toBe('天');
    expect(engine.openReselect(3, true, false).reselectCenterText).toBe('气');
    // Cursor at very end (今天天气|): tap MUST NOT pop up Honeycomb!
    expect(engine.openReselect(4, true, false).reselectActive).toBe(false);
    // Explicit Shift manual trigger (caretOffset = undefined) still falls back to last char
    expect(engine.openReselect(undefined, true).reselectCenterText).toBe('气');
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

  it('keeps isCurrent anchored on centerIndex across previewCandidate calls so Honeycomb cells never shuffle', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    for (const ch of 'nihc') {
      engine.onLetter(ch);
    }

    const opened = engine.openReselect(1, true);
    expect(opened.reselectActive).toBe(true);
    const initialCurrent = opened.reselectOptions.filter((o) => o.isCurrent);
    expect(initialCurrent).toHaveLength(1);
    const centerOption = initialCurrent[0];
    const initialSurrounding = opened.reselectOptions
      .filter((o) => !o.isCurrent)
      .map((o) => ({
        index: o.index,
        text: o.text,
        replacementText: o.replacementText,
        priority: o.priority,
      }));
    expect(initialSurrounding.length).toBeGreaterThan(1);

    // Preview several surrounding candidates in sequence
    for (const target of initialSurrounding.slice(0, 3)) {
      const previewed = engine.previewCandidate(target.index);
      expect(previewed.reselectActive).toBe(true);
      expect(previewed.reselectCenterText).toBe(opened.reselectCenterText);
      expect(previewed.reselectSelectedIndex).toBe(target.index);
      expect(previewed.composingText).toBe(target.replacementText);

      // isCurrent MUST stay pinned to centerOption.index; surrounding list & order stay identical
      const curAfter = previewed.reselectOptions.filter((o) => o.isCurrent);
      expect(curAfter).toHaveLength(1);
      expect(curAfter[0].index).toBe(centerOption.index);
      expect(
        previewed.reselectOptions
          .filter((o) => !o.isCurrent)
          .map((o) => ({
            index: o.index,
            text: o.text,
            replacementText: o.replacementText,
            priority: o.priority,
          }))
      ).toEqual(initialSurrounding);
    }

    // Releasing on center / canceling restores original composingText cleanly
    const canceled = engine.cancelPreview();
    expect(canceled.reselectActive).toBe(false);
    expect(canceled.composingText).toBe('你好');
  });

  it('applies valid /v1/systemone OpenJev answers and falls back to heuristic-rescorer offline or on failure', () => {
    // 1. Offline mode (openjevEnabled: false): automatic instant 0-MB heuristic Layer-2 polish
    const offlineEngine = new AndroidVoidInputEngine();
    offlineEngine.init(lexicon, null, { openjevEnabled: false });
    for (const ch of 'daanuicode') {
      offlineEngine.onLetter(ch);
    }
    const offlineSnap = offlineEngine.commit();
    expect(offlineSnap.commitText).toBe('答案是错的');

    // 2. OpenJev enabled: forwards openjevModel and builds /v1/systemone payload
    const openjevEngine = new AndroidVoidInputEngine();
    openjevEngine.init(lexicon, null, {
      openjevEnabled: true,
      openjevModel: 'qwen2.5-1.5b',
    });
    for (const ch of 'daanuicode') {
      openjevEngine.onLetter(ch);
    }
    const built = openjevEngine.buildOpenJevScoreRequest('', 'Android');
    expect(built).not.toBeNull();
    expect(built!.body.model).toBe('qwen2.5-1.5b');
    const questions = built!.body.questions as Record<string, { type: string; options: string[] }>;
    const uiEntry = Object.entries(questions).find(([, q]) => q.options.includes('是') && q.options.includes('UI'));
    expect(uiEntry).toBeDefined();
    const [uiSegId, uiQuestion] = uiEntry!;
    expect(uiQuestion.type).toBe('choice');

    // Valid OpenJev /v1/systemone response patches the segment cleanly
    const applied = openjevEngine.applyOpenJevScoreResponse(built!.revision, {
      model: 'qwen2.5-1.5b',
      mode: 'logprob',
      latency_ms: 8.5,
      answers: {
        [uiSegId]: {
          type: 'choice',
          answer: '是',
          confidence: 0.94,
          probabilities: { 是: 0.94, UI: 0.06 },
        },
      },
    });
    expect(applied).not.toBeNull();
    expect(applied!.composingText).toContain('是');

    // 3. OpenJev timeout/404/failure (null response) -> instant heuristic-rescorer fallback
    const fallbackEngine = new AndroidVoidInputEngine();
    fallbackEngine.init(lexicon, null, { openjevEnabled: true });
    for (const ch of 'daanuicode') {
      fallbackEngine.onLetter(ch);
    }
    const reqForTimeout = fallbackEngine.buildOpenJevScoreRequest('', 'Android');
    expect(reqForTimeout).not.toBeNull();
    const fallbackApplied = fallbackEngine.applyOpenJevScoreResponse(reqForTimeout!.revision, null);
    expect(fallbackApplied).not.toBeNull();
    expect(fallbackApplied!.composingText).toBe('答案是错的');

    // Direct rescoreOffline helper also works when OpenJev server is unreachable
    const directEngine = new AndroidVoidInputEngine();
    directEngine.init(lexicon, null, { openjevEnabled: true });
    for (const ch of 'womf ys react he ts') {
      if (ch === ' ') directEngine.onSpace();
      else directEngine.onLetter(ch);
    }
    const offlinePatched = directEngine.rescoreOffline('', 'Android');
    expect(offlinePatched).not.toBeNull();
    expect(offlinePatched!.composingText).toContain('和');
  });

  it('opens Honeycomb on already-committed text via committedHistory with live preview, cancel, confirm, and length-changing replacement', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // Helper simulating Android InputConnection.deleteSurroundingText + commitText(insertText, 1) + commitText(insertAfterText, 0)
    const applyEdit = (
      doc: { text: string; caret: number },
      edit?: { deleteBefore: number; deleteAfter: number; insertText: string; insertAfterText?: string }
    ) => {
      if (!edit) return;
      const start = Math.max(0, doc.caret - edit.deleteBefore);
      const end = Math.min(doc.text.length, doc.caret + edit.deleteAfter);
      const after = edit.insertAfterText ?? '';
      doc.text = doc.text.slice(0, start) + edit.insertText + after + doc.text.slice(end);
      doc.caret = start + edit.insertText.length;
    };

    // Type "我们用 React。" and commit via punctuation
    for (const ch of 'womfysreact') {
      engine.onLetter(ch);
    }
    const punctCommit = engine.onPunctuation('.');
    expect(punctCommit.commitText).toBe('我们用 React。');

    const doc = { text: punctCommit.commitText!, caret: 1 }; // Cursor on LEFT of "们": "我|们用 React。"

    // Open Honeycomb on committed "们" (uses exact committedHistory with original Xiaohe keys!)
    const opened = engine.openReselectForCommittedText(
      doc.text.slice(0, doc.caret),
      doc.text.slice(doc.caret)
    );
    expect(opened.reselectActive).toBe(true);
    expect(opened.committedEdit).toBeUndefined();
    expect(opened.reselectCenterText).toBe('们');
    expect(opened.reselectOptions.length).toBeGreaterThan(2);
    // Zero duplicate display labels in Honeycomb
    const openedLabels = opened.reselectOptions.map((o) => o.text);
    expect(new Set(openedLabels).size).toBe(openedLabels.length);

    // Live-preview an alternate candidate, then cancel -> host text AND caret restored verbatim!
    const alt = opened.reselectOptions.find((o) => !o.isCurrent && o.text !== '们')!;
    expect(alt).toBeDefined();
    const previewed = engine.previewCandidate(alt.index);
    expect(previewed.reselectActive).toBe(true);
    expect(previewed.committedEdit).toBeDefined();
    applyEdit(doc, previewed.committedEdit);
    expect(doc.text).not.toBe('我们用 React。');
    expect(doc.text.endsWith('用 React。')).toBe(true);
    // Cursor MUST stay pinned at index 1 (left of edited char), NEVER jumping +2/+3 chars forward!
    expect(doc.caret).toBe(1);

    const canceled = engine.cancelPreview();
    expect(canceled.reselectActive).toBe(false);
    expect(canceled.committedEdit).toBeDefined();
    applyEdit(doc, canceled.committedEdit);
    expect(doc.text).toBe('我们用 React。');
    expect(doc.caret).toBe(1);

    // Re-open on committed "React" (index 4 = left edge of "React", right before "React。"), preview + confirm
    doc.caret = 4;
    const openedEn = engine.openReselectForCommittedText(
      doc.text.slice(0, doc.caret),
      doc.text.slice(doc.caret)
    );
    expect(openedEn.reselectActive).toBe(true);
    const lowerReact = openedEn.reselectOptions.find(
      (o) => !o.isCurrent && o.replacementText.toLowerCase() === 'react'
    );
    const chosenTarget = lowerReact ?? openedEn.reselectOptions.find((o) => !o.isCurrent)!;
    const prevEn = engine.previewCandidate(chosenTarget.index);
    applyEdit(doc, prevEn.committedEdit);
    const confirmed = engine.confirmPreview();
    // Already previewed -> no duplicate committedEdit emitted!
    expect(confirmed.committedEdit).toBeUndefined();
    expect(confirmed.reselectActive).toBe(false);
    expect(confirmed.userLexiconDirty).toBe(true);
    expect(doc.text).toContain(chosenTarget.replacementText);
    expect(doc.text.endsWith('。')).toBe(true);
    // Caret stays pinned at the exact left edge of the replaced span (never jumping forward to the end!)
    expect(doc.caret).toBe(doc.text.indexOf(chosenTarget.replacementText));
  });

  it('supports stateless tap-to-reselect on arbitrary pre-existing text and ignores whitespace/punctuation positions', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // Never typed in this engine: pre-existing Chinese text (Look-Right-First: "昨|天天气真好" -> "天")
    const preText = '昨天天气真好';
    const openedZh = engine.openReselectForCommittedText(preText.slice(0, 1), preText.slice(1));
    expect(openedZh.reselectActive).toBe(true);
    expect(openedZh.reselectCenterText).toBe('天');
    expect(openedZh.reselectOptions.length).toBeGreaterThan(2);

    const altZh = openedZh.reselectOptions.find((o) => !o.isCurrent && o.kind === 'zh')!;
    const sel = engine.selectCandidate(altZh.index);
    expect(sel.reselectActive).toBe(false);
    expect(sel.committedEdit).toBeDefined();
    expect(sel.userLexiconDirty).toBe(true);

    // Cursor at very end of text ("昨天天气真好|") MUST NOT pop up Honeycomb!
    const openedEnd = engine.openReselectForCommittedText(preText, '');
    expect(openedEnd.reselectActive).toBe(false);

    // Pre-existing English typo word -> spell suggestions available on tap! ("I like |reavt very much")
    const enText = 'I like reavt very much';
    const openedEn = engine.openReselectForCommittedText(enText.slice(0, 7), enText.slice(7));
    expect(openedEn.reselectActive).toBe(true);
    expect(
      openedEn.reselectOptions.some((o) => o.replacementText.toLowerCase() === 'react')
    ).toBe(true);

    // Trailing punctuation, whitespace, digits, or empty field must NOT trigger Honeycomb
    expect(engine.openReselectForCommittedText('现在有个问题是，', '').reselectActive).toBe(false);
    expect(engine.openReselectForCommittedText('你好。', '').reselectActive).toBe(false);
    expect(engine.openReselectForCommittedText('你好 ', '').reselectActive).toBe(false);
    expect(engine.openReselectForCommittedText('12345', '').reselectActive).toBe(false);
    expect(engine.openReselectForCommittedText('', '').reselectActive).toBe(false);
  });

  it('dismisses committed Honeycomb in 1 tap on Backspace or Letter (Plan A zero-friction typing) and preserves composing via clearComposingKeepHistory', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // Active composing clause saved into committedHistory when user taps away
    for (const ch of 'nihc') {
      engine.onLetter(ch);
    }
    const cleared = engine.clearComposingKeepHistory();
    expect(cleared.handled).toBe(false);
    expect(cleared.composingText).toBe('');

    // Tapping on "|你好" (left of 你) finds it in committedHistory; tapping end "你好|" does NOT pop up!
    expect(engine.openReselectForCommittedText('你好', '').reselectActive).toBe(false);
    const opened = engine.openReselectForCommittedText('', '你好');
    expect(opened.reselectActive).toBe(true);

    // 1-tap Backspace while committed Honeycomb is open: closes Honeycomb AND returns handled=false for native KEYCODE_DEL
    const afterBs = engine.onBackspace();
    expect(afterBs.handled).toBe(false);
    expect(afterBs.reselectActive).toBe(false);

    // Re-open, then 1-tap Letter 'w': closes Honeycomb AND starts composing 'w' immediately
    expect(engine.openReselectForCommittedText('', '你好').reselectActive).toBe(true);
    const afterLetter = engine.onLetter('w', '你好');
    expect(afterLetter.handled).toBe(true);
    expect(afterLetter.reselectActive).toBe(false);
    expect(afterLetter.ghostKey).toBe('w');
  });

  it('expands Honeycomb with spatial nearby-key syllables (fa + da) weighted ~50/50 for border taps, with zero duplicate labels', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // Tap right between 'f' and 'd', then tap 'a'
    engine.onLetter('f', '', [
      { key: 'f', logProb: -0.15 },
      { key: 'd', logProb: -0.22 },
      { key: 'g', logProb: -2.4 },
    ]);
    engine.onLetter('a', '', [{ key: 'a', logProb: 0 }]);

    const opened = engine.openReselect(0, true);
    expect(opened.reselectActive).toBe(true);
    const labels = opened.reselectOptions.map((o) => o.text);
    expect(new Set(labels).size).toBe(labels.length);

    const faOpts = opened.reselectOptions.filter((o) => !o.isCurrent && o.groupId === 'zh:fa');
    const daOpts = opened.reselectOptions.filter((o) => !o.isCurrent && o.groupId === 'zh:da');
    expect(faOpts.length).toBeGreaterThanOrEqual(5);
    expect(daOpts.length).toBeGreaterThanOrEqual(5);

    // Near-equal spatial border tap -> near-50/50 angular weight share between fa and da!
    const faWeight = faOpts[0].groupWeight;
    const daWeight = daOpts[0].groupWeight;
    expect(faWeight).toBeGreaterThan(0.3);
    expect(daWeight).toBeGreaterThan(0.3);

    // Selecting a 'da' candidate cleanly replaces composing text and learns into UserLexicon
    const daTarget = daOpts.find((o) => o.text === '打' || o.text === '大') ?? daOpts[0];
    const selected = engine.selectCandidate(daTarget.index);
    expect(selected.reselectActive).toBe(false);
    expect(selected.composingText).toBe(daTarget.text);

    // Now test committed text preserves spatial distributions too!
    engine.commit();
    engine.onLetter('f', '', [
      { key: 'f', logProb: -0.15 },
      { key: 'd', logProb: -0.22 },
    ]);
    engine.onLetter('a', '', [{ key: 'a', logProb: 0 }]);
    const committedSnap = engine.commit();
    const committedChar = committedSnap.commitText!;
    const reopenedCommitted = engine.openReselectForCommittedText('', committedChar);
    expect(reopenedCommitted.reselectActive).toBe(true);
    const committedLabels = reopenedCommitted.reselectOptions.map((o) => o.text);
    expect(new Set(committedLabels).size).toBe(committedLabels.length);
    expect(reopenedCommitted.reselectOptions.some((o) => o.groupId === 'zh:fa')).toBe(true);
    expect(reopenedCommitted.reselectOptions.some((o) => o.groupId === 'zh:da')).toBe(true);
  });

  it('partitions Chinese and English candidates into confidence-weighted sectors with zero duplicate labels and expands rich homophones beyond 15 chars', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // 1. Rich homophone syllable 'ui' (shi) inside 'uijp' (时间) expands past 15 chars for >3-layer organic Honeycomb!
    for (const ch of 'uijp') {
      engine.onLetter(ch);
    }
    const openedRich = engine.openReselect(0, true); // Look-Right-First: |时间 -> 时
    expect(openedRich.reselectActive).toBe(true);
    const richLabels = openedRich.reselectOptions.map((o) => o.text);
    expect(new Set(richLabels).size).toBe(richLabels.length);
    const richZhOpts = openedRich.reselectOptions.filter((o) => !o.isCurrent && o.groupId.startsWith('zh'));
    expect(richZhOpts.length).toBeGreaterThan(15);

    // 2. Real ZH + EN competitor ('daanuicode' -> '答案是错的', '是' at index 2 also has real English option 'UI'!)
    engine.commit();
    for (const ch of 'daanuicode') {
      engine.onLetter(ch);
    }
    const openedMixed = engine.openReselect(2, true); // Look-Right-First: 答案|是错的 -> 是
    expect(openedMixed.reselectActive).toBe(true);
    expect(openedMixed.reselectCenterText).toBe('是');
    const mixedLabels = openedMixed.reselectOptions.map((o) => o.text);
    expect(new Set(mixedLabels).size).toBe(mixedLabels.length);
    const zhOpts = openedMixed.reselectOptions.filter((o) => !o.isCurrent && o.groupId.startsWith('zh'));
    const enOpts = openedMixed.reselectOptions.filter((o) => !o.isCurrent && o.groupId === 'en');
    expect(zhOpts.length).toBeGreaterThan(15);
    expect(enOpts.length).toBeGreaterThanOrEqual(1);
    expect(zhOpts[0].groupWeight).toBeGreaterThan(0.5);
    expect(enOpts[0].groupWeight).toBeGreaterThan(0.25);
    expect(enOpts[0].groupWeight).toBeLessThan(0.5);
  });

  it('treats Space as a strong English signal on Android and boosts English candidates & sector share in Honeycomb around Space', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    const typeAll = (input: string): string => {
      engine.reset();
      let committed = '';
      let composing = '';
      for (const ch of input) {
        const snap = ch === ' ' ? engine.onSpace(committed) : engine.onLetter(ch, committed);
        if (snap.commitText) committed += snap.commitText;
        composing = snap.composingText;
      }
      return committed + composing;
    };

    // Single bilingual homograph followed immediately by Space flips straight to English!
    expect(typeAll('go ')).toBe('go ');
    expect(typeAll('we ')).toBe('we ');
    expect(typeAll('do ')).toBe('do ');
    expect(typeAll('so ')).toBe('so ');
    expect(typeAll('code ')).toBe('code ');
    expect(typeAll('time ')).toBe('time ');
    expect(typeAll('make ')).toBe('make ');
    expect(typeAll('he is')).toBe('he is');
    expect(typeAll('go live')).toBe('go live');
    expect(typeAll('name code')).toBe('name code');
    expect(typeAll('he made me go home')).toBe('he made me go home');

    // Chinese + Space commits Chinese with visible Space and strongly prefers English for the next word!
    expect(typeAll('womfys go')).toBe('我们用 go');
    expect(typeAll('womfys make')).toBe('我们用 make');
    expect(typeAll('vege name')).toBe('这个 name');
    expect(typeAll('vege code')).toBe('这个 code');
    expect(typeAll('vege ui')).toBe('这个 UI');
    expect(typeAll('bfdi ai')).toBe('本地 AI');
    // Genuine Chinese after Space still works with Space preserved verbatim!
    expect(typeAll('womf nihc')).toBe('我们 你好');

    // Honeycomb on a Space-context word surfaces rich English candidates (>= 3) with strong EN sector weight!
    engine.reset();
    for (const ch of 'code ') {
      if (ch === ' ') engine.onSpace('');
      else engine.onLetter(ch, '');
    }
    const hcEn = engine.openReselect(0, true, false);
    expect(hcEn.reselectActive).toBe(true);
    const enCands = hcEn.reselectOptions.filter((o) => !o.isCurrent && o.groupId === 'en');
    expect(enCands.length).toBeGreaterThanOrEqual(3);
    expect(enCands[0].groupWeight).toBeGreaterThanOrEqual(0.5);
  });

  it('triggers OpenJev on Chinese homophones & spans AND heals committed clauses on punctuation via post-commit rescoring', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, {
      openjevEnabled: true,
      openjevModel: 'qwen3-0.6b-q4',
    });

    // Type "试一试" ("uiyiui" -> Layer 1 often outputs "是一是" with confident margin!)
    let lastSnap = engine.onLetter('u');
    for (const ch of 'iyiui') {
      lastSnap = engine.onLetter(ch);
    }
    // Even if Layer 1 wasn't flagged uncertain, openjevEnabled MUST set needsRescore=true on OpenJev slot/span targets!
    expect(lastSnap.needsRescore).toBe(true);

    // Now hit comma `,` immediately (fast typing without pausing!) -> commits AND emits committedRescoreId!
    const punctSnap = engine.onPunctuation(',');
    expect(punctSnap.commitText).toBeTruthy();
    expect(punctSnap.commitText!.endsWith('，')).toBe(true);
    expect(punctSnap.committedRescoreId).toBeDefined();

    const committedReq = engine.buildOpenJevScoreRequestForCommitted(
      punctSnap.committedRescoreId!,
      'Android',
      'qwen3-0.6b-q4'
    );
    expect(committedReq).not.toBeNull();
    const qMap = committedReq!.body.questions as Record<string, { options: string[] }>;
    const spanOrSlotEntry = Object.entries(qMap).find(([, q]) =>
      q.options.some((o) => o === '试一试' || o === '试')
    );
    expect(spanOrSlotEntry).toBeDefined();
    const [qId, qDef] = spanOrSlotEntry!;
    const baseClause = punctSnap.commitText!.slice(0, -1);
    const chosenAns =
      qDef.options.find((o) => o !== baseClause && !baseClause.includes(o)) ??
      qDef.options.find((o) => o !== baseClause)!;
    expect(chosenAns).toBeDefined();

    // Simulate local Qwen3-0.6B returning high-confidence alternative -> emits surgical committedEdit!
    const healed = engine.applyOpenJevResponseForCommitted(
      committedReq!.historyId,
      {
        model: 'qwen3-0.6b-q4',
        mode: 'logprob',
        latency_ms: 42,
        answers: {
          [qId]: {
            type: 'choice',
            answer: chosenAns,
            confidence: 0.93,
            probabilities: { [chosenAns]: 0.93 },
          },
        },
      },
      `你可以${punctSnap.commitText!}`
    );
    expect(healed).not.toBeNull();
    expect(healed!.committedEdit).toBeDefined();
    expect(healed!.committedEdit!.deleteBefore).toBe(punctSnap.commitText!.length);
    expect(healed!.committedEdit!.insertText).toContain(chosenAns);
    expect(healed!.committedEdit!.insertText.endsWith('，')).toBe(true);
    expect(healed!.committedEdit!.insertText).not.toBe(punctSnap.commitText);
  });

  it('decodes expanded modern Chinese & English vocabulary including Lego, 乐高, Ikea, 特斯拉, 英伟达, 宝可梦', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    const typeWord = (raw: string): string => {
      engine.reset();
      let snap = engine.onLetter(raw[0]);
      for (let i = 1; i < raw.length; i++) {
        snap = engine.onLetter(raw[i]);
      }
      return snap.composingText;
    };

    expect(typeWord('lego')).toBe('Lego');
    expect(typeWord('legc')).toBe('乐高');
    expect(typeWord('ikea')).toBe('Ikea');
    expect(typeWord('minecraft')).toBe('Minecraft');
    expect(typeWord('pokemon')).toBe('Pokemon');
    expect(typeWord('nvidia')).toBe('Nvidia');
    expect(typeWord('tesila')).toBe('特斯拉');
    expect(typeWord('ykwwda')).toBe('英伟达');
    expect(typeWord('bckemg')).toBe('宝可梦');
    expect(typeWord('wwxb')).toBe('微信');
  });

  it('converts an entire space-delimited Chinese span to English in ONE tap (composing & committed) with wholeSpanEn pill at Ring-1', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // 1. Composing multi-segment Chinese span ("nihcma" -> "你好吗"): 1 tap converts ENTIRE span to "nihcma"!
    let snap = engine.onLetter('n');
    for (const ch of 'ihcma') {
      snap = engine.onLetter(ch);
    }
    expect(snap.composingText).toMatch(/^[\u4e00-\u9fff]{3}$/);

    // Tap the FIRST character inside the Chinese span (offset 0)
    const opened = engine.openReselect(0, true, false);
    expect(opened.reselectActive).toBe(true);
    expect(opened.wholeSpanEnIndex).toBeDefined();
    expect(opened.wholeSpanEnText).toBe('nihcma');
    expect(opened.wholeSpanAltEnText).toBe('Nihcma');

    // Ring-1 top EN candidate MUST be whole-span "nihcma", NOT partial 1-char "ni"!
    const enOpts = opened.reselectOptions.filter((o) => !o.isCurrent && o.groupId === 'en');
    expect(enOpts.length).toBeGreaterThanOrEqual(2);
    expect(enOpts[0].text).toBe('nihcma');
    expect(enOpts[0].index).toBe(opened.wholeSpanEnIndex);

    // ONE tap on wholeSpanEnIndex replaces the ENTIRE span at once!
    const converted = engine.selectCandidate(opened.wholeSpanEnIndex!);
    expect(converted.reselectActive).toBe(false);
    expect(converted.composingText).toBe('nihcma');
    expect(converted.userLexiconDirty).toBe(true);

    // 2. Space-delimited ALREADY-COMMITTED Chinese span ("我们 大家好 谢谢"):
    //    tapping ANY char in "大家好" converts ONLY the space-delimited span to "dajxhc" in ONE tap!
    engine.reset();
    for (const ch of 'womf') engine.onLetter(ch);
    const c1 = engine.onSpace(); // commits "我们 "
    for (const ch of 'dajxhc') engine.onLetter(ch);
    const c2 = engine.onSpace(); // commits "大家好 "
    for (const ch of 'xpxp') engine.onLetter(ch);
    const c3 = engine.commit(false); // commits "谢谢"
    const fullText = `${c1.commitText ?? ''}${c2.commitText ?? ''}${c3.commitText ?? ''}`;
    expect(fullText).toBe('我们 大家好 谢谢');
    const firstSpace = fullText.indexOf(' ');
    expect(firstSpace).toBeGreaterThan(0);

    // Cursor sits right before the first Chinese char of the middle space-delimited span ("大家好")
    const before = fullText.slice(0, firstSpace + 1);
    const after = fullText.slice(firstSpace + 1);
    const openedCommitted = engine.openReselectForCommittedText(before, after);
    expect(openedCommitted.reselectActive).toBe(true);
    expect(openedCommitted.wholeSpanEnIndex).toBeDefined();
    expect(openedCommitted.wholeSpanEnText).toBe('dajxhc');

    const applied = engine.selectCandidate(openedCommitted.wholeSpanEnIndex!);
    expect(applied.reselectActive).toBe(false);
    expect(applied.committedEdit).toBeDefined();
    const combinedInserted = `${applied.committedEdit!.insertText}${applied.committedEdit!.insertAfterText ?? ''}`;
    expect(combinedInserted).toContain('dajxhc');
  });

  it('splits polyphonic char readings (的: de vs di) into distinct Honeycomb sectors and broadens OpenJev to all unlocked Chinese homophones', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: true, openjevModel: 'qwen3-0.6b-q4' });

    // 1. Polyphonic `的` (de + di) on committed text MUST put `得/地/德` in `zh:de` and `低/底/弟/帝` in `zh:di`!
    const openedDe = engine.openReselectForCommittedText('这是我', '的输入法');
    expect(openedDe.reselectActive).toBe(true);
    const deChar = openedDe.reselectOptions.find((o) => o.text === '得' || o.text === '地');
    const diChar = openedDe.reselectOptions.find(
      (o) => o.text === '低' || o.text === '底' || o.text === '弟' || o.text === '帝'
    );
    expect(deChar).toBeDefined();
    expect(deChar!.groupId).toBe('zh:de');
    if (diChar) {
      expect(diChar.groupId).toBe('zh:di');
      expect(diChar.groupId).not.toBe(deChar!.groupId);
    }

    // 1b. Explicitly typed `xk` ("行" in "这样不行") MUST NOT leak unrelated `hang` chars (`航/夯/杭/沆/笐/吭`)!
    engine.reset();
    for (const ch of 'vdyhbuxk') {
      engine.onLetter(ch);
    }
    const committedXing = engine.onPunctuation('?');
    const xingText = committedXing.commitText ?? '';
    const xingIdx = xingText.indexOf('行');
    expect(xingIdx).toBeGreaterThanOrEqual(0);
    const openedTypedXing = engine.openReselectForCommittedText(
      xingText.slice(0, xingIdx),
      xingText.slice(xingIdx)
    );
    expect(openedTypedXing.reselectActive).toBe(true);
    expect(openedTypedXing.reselectCenterText).toBe('行');
    const typedLabels = openedTypedXing.reselectOptions.map((o) => o.text);
    expect(typedLabels.some((t) => ['星', '兴', '性', '形', '型', '醒'].includes(t))).toBe(true);
    for (const forbiddenHang of ['航', '夯', '杭', '沆', '笐', '吭', '亢', '颃']) {
      expect(typedLabels).not.toContain(forbiddenHang);
    }

    // 2. Broadened OpenJev on Android MUST send unlocked Chinese homophones even when Layer 1 marks them confident
    for (const ch of 'xmdjdjvkkl') {
      engine.onLetter(ch);
    }
    const req = engine.buildOpenJevScoreRequest('', 'WeChat', 'qwen3-0.6b-q4');
    expect(req).not.toBeNull();
    const qKeys = Object.keys((req!.body as { questions: Record<string, unknown> }).questions);
    expect(qKeys.length).toBeGreaterThanOrEqual(2);
  });

  it('re-runs OpenJev on unlocked surrounding words after changing a candidate (composing & mid-clause committed) without moving caret or overwriting userLocked char', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: true, openjevModel: 'qwen3-0.6b-q4' });

    // Type "nihcma" (3-char Chinese clause) and commit it with punctuation "。"
    for (const ch of 'nihcma') {
      engine.onLetter(ch);
    }
    const committed = engine.onPunctuation('。');
    const committedText = committed.commitText ?? '';
    expect(committedText).toMatch(/^[\u4e00-\u9fff]{3}。$/);
    expect(committed.committedRescoreId).toBeDefined();
    const firstChar = committedText[0];

    // Now cursor moves right before the first char (index 0) and user edits it via Honeycomb!
    const opened = engine.openReselectForCommittedText('', committedText);
    expect(opened.reselectActive).toBe(true);
    const altOpt = opened.reselectOptions.find((o) => !o.isCurrent && o.kind === 'zh' && o.text !== firstChar);
    expect(altOpt).toBeDefined();
    const pickedChar = altOpt!.text;

    const selected = engine.selectCandidate(altOpt!.index);
    expect(selected.reselectActive).toBe(false);
    expect(selected.committedEdit).toBeDefined();
    // MUST NOT jump cursor +3 chars forward! Caret stays pinned at offset 0 (left of edited char)!
    expect(selected.committedEdit!.insertText).toBe('');
    expect(selected.committedEdit!.insertAfterText).toBe(pickedChar);
    expect(selected.committedEdit!.deleteBefore).toBe(0);
    expect(selected.committedEdit!.deleteAfter).toBe(1);
    // MUST immediately schedule a follow-up OpenJev rescore on this committed clause!
    expect(selected.committedRescoreId).toBe(committed.committedRescoreId);

    // Build follow-up OpenJev request: MUST include unlocked neighbors, MUST NOT ask to change the userLocked char!
    const followUpReq = engine.buildOpenJevScoreRequestForCommitted(
      selected.committedRescoreId!,
      'WeChat',
      'qwen3-0.6b-q4'
    );
    expect(followUpReq).not.toBeNull();
    const questions = (
      followUpReq!.body as {
        questions: Record<string, { options: string[]; prefix?: string }>;
      }
    ).questions;
    const slotKeys = Object.keys(questions).filter((k) => !k.startsWith('span:'));
    expect(slotKeys.length).toBeGreaterThanOrEqual(1);
    // Request context MUST see the newly chosen `pickedChar` as ground-truth context!
    expect(JSON.stringify(followUpReq!.body)).toContain(pickedChar);

    // Mock OpenJev choosing an alternative for the FIRST unlocked neighbor slot after `pickedChar`!
    const targetSlotKey = slotKeys[0];
    const targetChoices = questions[targetSlotKey].options;
    expect(targetChoices.length).toBeGreaterThanOrEqual(2);
    const newNeighborChar = targetChoices[1];
    const mockOpenJevResp = {
      answers: {
        [targetSlotKey]: {
          type: 'choice',
          answer: newNeighborChar,
          confidence: 0.92,
          probabilities: { [newNeighborChar]: 0.92, [targetChoices[0]]: 0.08 },
        },
      },
    };

    // After selectCandidate applied `edit` (with insertAfterText!), simulate exact host editor state before/after caret!
    const editApplied = selected.committedEdit!;
    const editorBefore = editApplied.insertText;
    const editorAfter = (editApplied.insertAfterText ?? '') + committedText.slice(editApplied.deleteAfter);
    expect(editorBefore).toBe('');
    expect(editorAfter.startsWith(pickedChar)).toBe(true);
    const patched = engine.applyOpenJevResponseForCommitted(
      selected.committedRescoreId!,
      mockOpenJevResp,
      editorBefore,
      editorAfter
    );
    expect(patched).not.toBeNull();
    expect(patched!.committedEdit).toBeDefined();
    const edit = patched!.committedEdit!;

    // Simulate Android InputConnection applying deleteSurroundingText + commitText(insertText, 1) + commitText(insertAfterText, 0):
    const beforeAfterPatch = editorBefore.slice(0, editorBefore.length - edit.deleteBefore) + edit.insertText;
    const afterAfterPatch = (edit.insertAfterText ?? '') + editorAfter.slice(edit.deleteAfter);
    const fullHealed = beforeAfterPatch + afterAfterPatch;
    // User's manually chosen `pickedChar` is 100% intact, and neighbor healed to `newNeighborChar`!
    expect(fullHealed.startsWith(pickedChar)).toBe(true);
    expect(fullHealed).toContain(newNeighborChar);
    expect(fullHealed.endsWith('。')).toBe(true);

    // Also verify mid-clause caret-pinned healing when cursor sits strictly BETWEEN `pickedChar` and unlocked right text!
    const followUpReq2 = engine.buildOpenJevScoreRequestForCommitted(
      selected.committedRescoreId!,
      'WeChat',
      'qwen3-0.6b-q4'
    );
    expect(followUpReq2).not.toBeNull();
    const q2 = (
      followUpReq2!.body as {
        questions: Record<string, { options: string[] }>;
      }
    ).questions;
    const k2 = Object.keys(q2).find((k) => !k.startsWith('span:'))!;
    const c2 = q2[k2].options;
    const pickedBack = c2.find((c) => c !== newNeighborChar) ?? c2[0];
    const midResp = {
      answers: {
        [k2]: {
          type: 'choice',
          answer: pickedBack,
          confidence: 0.95,
          probabilities: { [pickedBack]: 0.95, [newNeighborChar]: 0.05 },
        },
      },
    };
    const midRest = fullHealed.slice(pickedChar.length);
    const midPatched = engine.applyOpenJevResponseForCommitted(
      selected.committedRescoreId!,
      midResp,
      pickedChar,
      midRest
    );
    expect(midPatched).not.toBeNull();
    expect(midPatched!.committedEdit).toBeDefined();
    // Must ONLY touch text AFTER caret, preserving cursor pinned right after `pickedChar`!
    expect(midPatched!.committedEdit!.deleteBefore).toBe(0);
    expect(midPatched!.committedEdit!.insertText).toBe('');
    expect(midPatched!.committedEdit!.deleteAfter).toBeGreaterThan(0);
    expect(midPatched!.committedEdit!.insertAfterText).toBe(pickedBack);

    // Also verify active-composing candidate edit triggers follow-up live OpenJev (`needsRescore === true`)
    engine.reset();
    for (const ch of 'nihcma') {
      engine.onLetter(ch);
    }
    const openComp = engine.openReselect(0, true, false);
    const compAlt = openComp.reselectOptions.find((o) => !o.isCurrent && o.kind === 'zh' && o.text !== '你');
    expect(compAlt).toBeDefined();
    const compSelected = engine.selectCandidate(compAlt!.index);
    expect(compSelected.needsRescore).toBe(true);
    expect(compSelected.composingText.startsWith(compAlt!.text)).toBe(true);
  });

  it('includes 1-key QWERTY adjacent-key typo phrases in OpenJev span candidates (输突发/数突发 uutufa -> 输入法) with strict confidence gating', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: true, openjevModel: 'qwen3-0.6b-q4' });

    // 1. Standalone 3-char mis-tap: uutufa (t is adjacent to r on QWERTY!) -> MUST offer "输入法" to OpenJev!
    let snap = engine.onLetter('u');
    for (const ch of 'utufa') {
      snap = engine.onLetter(ch);
    }
    expect(snap.composingText).toMatch(/突发$/);
    expect(snap.needsRescore).toBe(true);

    const req = engine.buildOpenJevScoreRequest('这个', 'WeChat', 'qwen3-0.6b-q4');
    expect(req).not.toBeNull();
    const questions = (
      req!.body as {
        questions: Record<string, { options: string[] }>;
      }
    ).questions;
    const spanKey = Object.keys(questions).find((k) => k.startsWith('span:'));
    expect(spanKey).toBeDefined();
    const choices = questions[spanKey!].options;
    expect(choices).toContain('输入法');

    // High-confidence OpenJev choice (0.94) MUST heal "数突发"/"输突发" -> "输入法"!
    const highConfResp = {
      answers: {
        [spanKey!]: {
          type: 'choice',
          answer: '输入法',
          confidence: 0.94,
          probabilities: { 输入法: 0.94, [choices[0]]: 0.04 },
        },
      },
    };
    const healed = engine.applyOpenJevScoreResponse(req!.revision, highConfResp);
    expect(healed).not.toBeNull();
    expect(healed!.composingText).toBe('输入法');

    // 2. Embedded inside a longer span: "用数突发" (ysuutufa, ys="用") -> MUST offer "用输入法" to OpenJev!
    engine.reset();
    for (const ch of 'ysuutufa') {
      engine.onLetter(ch);
    }
    const reqLong = engine.buildOpenJevScoreRequest('我平时', 'WeChat', 'qwen3-0.6b-q4');
    expect(reqLong).not.toBeNull();
    const longQuestions = (
      reqLong!.body as {
        questions: Record<string, { options: string[] }>;
      }
    ).questions;
    const longSpanKey = Object.keys(longQuestions).find((k) => k.startsWith('span:'));
    expect(longSpanKey).toBeDefined();
    const longChoices = longQuestions[longSpanKey!].options;
    expect(longChoices).toContain('用输入法');

    // 3. Low-confidence OpenJev typo pick (0.52 vs current 0.40) MUST be rejected by strict typo gate (0% false positives)!
    const lowConfResp = {
      answers: {
        [longSpanKey!]: {
          type: 'choice',
          answer: '用输入法',
          confidence: 0.52,
          probabilities: { 用输入法: 0.52, [longChoices[0]]: 0.40 },
        },
      },
    };
    const rejected = engine.applyOpenJevScoreResponse(reqLong!.revision, lowConfResp);
    expect(rejected!.composingText).not.toBe('用输入法');
  });

  it('iterates OpenJev across multiple neighbor passes until fixpoint and blocks 2-cycle oscillation', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: true, openjevModel: 'qwen3-0.6b-q4' });

    // Type multi-segment Chinese clause "nihcma" -> Pass 1 flips seg 0 -> triggers Pass 2 neighbor convergence!
    for (const ch of 'nihcma') {
      engine.onLetter(ch);
    }
    const req1 = engine.buildOpenJevScoreRequest('', 'WeChat', 'qwen3-0.6b-q4');
    expect(req1).not.toBeNull();
    const q1 = (req1!.body as { questions: Record<string, { options: string[] }> }).questions;
    const slotKeys1 = Object.keys(q1).filter((k) => !k.startsWith('span:'));
    expect(slotKeys1.length).toBeGreaterThanOrEqual(1);
    const k0 = slotKeys1[0];
    const opts0 = q1[k0].options;
    expect(opts0.length).toBeGreaterThanOrEqual(2);
    const orig0 = opts0[0];
    const flip0 = opts0[1];

    // Pass 1 flips k0 -> MUST signal hasMorePasses === true so Android loops to Pass 2!
    const snap1 = engine.applyOpenJevScoreResponse(req1!.revision, {
      answers: {
        [k0]: {
          type: 'choice',
          answer: flip0,
          confidence: 0.93,
          probabilities: { [flip0]: 0.93, [orig0]: 0.05 },
        },
      },
    });
    expect(snap1).not.toBeNull();
    expect(snap1!.composingText).toContain(flip0);
    expect(snap1!.hasMorePasses).toBe(true);

    // Build Pass 2 follow-up request -> MUST see the updated text `flip0` as context!
    const req2 = engine.buildNextOpenJevScoreRequest(req1!.revision, '', 'WeChat', 'qwen3-0.6b-q4');
    expect(req2).not.toBeNull();
    expect(JSON.stringify(req2!.body)).toContain(flip0);

    // Simulate Pass 2 confirming no further change -> reaches FIXPOINT (`hasMorePasses` falsy)!
    const q2 = (req2!.body as { questions: Record<string, { options: string[] }> }).questions;
    const answers2: Record<string, unknown> = {};
    for (const [k, q] of Object.entries(q2)) {
      answers2[k] = {
        type: 'choice',
        answer: q.options[0],
        confidence: 0.96,
        probabilities: { [q.options[0]]: 0.96 },
      };
    }
    const snap2 = engine.applyOpenJevScoreResponse(req2!.revision, { answers: answers2 });
    expect(snap2).not.toBeNull();
    expect(Boolean(snap2!.hasMorePasses)).toBe(false);
    // Subsequent follow-up request MUST return null once fixpoint is reached
    expect(engine.buildNextOpenJevScoreRequest(req1!.revision, '', 'WeChat', 'qwen3-0.6b-q4')).toBeNull();
  });

  it('deletes only the final Shuangpin key (restoring initial ghostKey) on quick Backspace right after a Chinese char lands, matching Chrome', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // 1. Single freshly-landed Chinese char ("uo" -> "说"): Backspace within 1200ms restores ghostKey "u"!
    engine.onLetter('u');
    const landed1 = engine.onLetter('o');
    expect(landed1.composingText).toBe('说');
    expect(landed1.ghostKey).toBe('');

    const split1 = engine.onBackspace(false);
    expect(split1.handled).toBe(true);
    expect(split1.composingText).toBe('');
    expect(split1.ghostKey).toBe('u');

    // Typing 'i' completes "ui" -> "试" in 1 tap instead of retyping 'u'!
    const fixed1 = engine.onLetter('i');
    expect(fixed1.ghostKey).toBe('');
    expect(fixed1.composingText).toMatch(/^[\u4e00-\u9fff]$/);

    // 2. Multi-char clause ("womfuo" -> "我们说"): 1st Backspace -> "我们" + ghostKey "u",
    //    2nd Backspace -> "我们" (clears ghostKey), 3rd Backspace -> "我" (deletes whole char "们")!
    engine.reset();
    for (const ch of 'womfuo') {
      engine.onLetter(ch);
    }
    const bs1 = engine.onBackspace(false);
    expect(bs1.composingText).toBe('我们');
    expect(bs1.ghostKey).toBe('u');

    const bs2 = engine.onBackspace(false);
    expect(bs2.composingText).toBe('我们');
    expect(bs2.ghostKey).toBe('');

    const bs3 = engine.onBackspace(false);
    expect(bs3.composingText).toBe('我');
    expect(bs3.ghostKey).toBe('');

    // 3. Auto-repeat Backspace (isRepeat=true) or expired window (>= 1200ms) deletes the full Chinese char!
    engine.reset();
    for (const ch of 'womf') {
      engine.onLetter(ch);
    }
    const repeatBs = engine.onBackspace(true);
    expect(repeatBs.composingText).toBe('我');
    expect(repeatBs.ghostKey).toBe('');

    engine.reset();
    for (const ch of 'womf') {
      engine.onLetter(ch);
    }
    const staleBs = engine.onBackspace(false, Date.now() + 2000);
    expect(staleBs.composingText).toBe('我');
    expect(staleBs.ghostKey).toBe('');

    // 4. Shrinking an English word ("react" -> "reac" -> "rea" -> "re" -> "r") deletes 1 letter at a time even across Xiaohe-valid "re" ("热")!
    engine.reset();
    for (const ch of 'react') {
      engine.onLetter(ch);
    }
    expect(engine.onBackspace(false).composingText.toLowerCase()).toBe('reac');
    expect(engine.onBackspace(false).composingText.toLowerCase()).toBe('rea');
    engine.onBackspace(false); // "re" (decodes as Chinese "热" in Xiaohe!)
    const afterRe = engine.onBackspace(false);
    // MUST shrink 1 letter to "r" (NOT wipe both letters to "")!
    expect(afterRe.composingText.toLowerCase()).toBe('r');
  });

  it('auto-switches long Shuangpin strings typed after Chinese+Space to Chinese instead of staying raw ASCII (v0.9.12)', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: false });

    // Type "这个" + Space (sets pendingEnglishAfterSpace = true)
    for (const ch of 'vege') {
      engine.onLetter(ch);
    }
    const afterSpace = engine.onSpace('');
    expect(afterSpace.commitText).toBe('这个 ');

    // Continue typing a long pure-Xiaohe Shuangpin sentence after Space ("wojbtmycqu" -> "我今天要去")
    let snap = engine.onLetter('w', '这个 ');
    for (const ch of 'ojbtmycqu') {
      snap = engine.onLetter(ch, '这个 ');
    }
    expect(snap.composingText).toMatch(/[\u4e00-\u9fff]{4,}/);
    expect(snap.composingText).not.toBe('wojbtmycqu');

    // Subsequent Chinese keystroke streams natively with ghostKey!
    const nextOdd = engine.onLetter('u', '这个 ');
    expect(nextOdd.ghostKey).toBe('u');
  });

  it('persists OpenJev patches across keystrokes, drains >16-slot long sentences in batches, and rescores synthesized committed edits (v0.9.12)', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: true, openjevModel: 'qwen3-0.6b-q4' });

    // 1. Live aiOverrides persistence: OpenJev heals a homophone in pass 1, then user keeps typing ->
    //    the healed Chinese choice MUST survive subsequent keystrokes instead of reverting to Layer 1!
    for (const ch of 'womfui') {
      engine.onLetter(ch);
    }
    const req1 = engine.buildOpenJevScoreRequest('', 'WeChat', 'qwen3-0.6b-q4');
    expect(req1).not.toBeNull();
    const q1 = (req1!.body as { questions: Record<string, { options: string[] }> }).questions;
    const firstSlotKey = Object.keys(q1).find((k) => !k.startsWith('span:'))!;
    expect(firstSlotKey).toBeDefined();
    const firstOpts = q1[firstSlotKey].options;
    const altChoice = firstOpts.find((o) => o !== firstOpts[0] && /[\u4e00-\u9fff]/.test(o)) ?? firstOpts[1];
    expect(altChoice).toBeDefined();

    const healed1 = engine.applyOpenJevScoreResponse(req1!.revision, {
      answers: {
        [firstSlotKey]: {
          type: 'choice',
          answer: altChoice,
          confidence: 0.96,
          probabilities: { [altChoice]: 0.96, [firstOpts[0]]: 0.04 },
        },
      },
    });
    expect(healed1).not.toBeNull();
    expect(healed1!.composingText).toContain(altChoice);

    // User types 2 more Chinese syllables -> OpenJev's healed `altChoice` MUST persist!
    for (const ch of 'hcmn') {
      engine.onLetter(ch);
    }
    const afterMoreTyping = engine.onLetter('m');
    expect(afterMoreTyping.composingText).toContain(altChoice);

    // 2. Multi-batch >16-slot draining on a long sentence (24 legal Xiaohe syllables -> Batch 1 has 16 slots, Batch 2 drains remaining!)
    engine.reset();
    // 24 distinct legal Xiaohe syllables separated into 20+ unlocked segments
    const longShuangpin = 'delemabanegehekezesereye'.repeat(2);
    for (const ch of longShuangpin) {
      engine.onLetter(ch);
    }
    const longReq1 = engine.buildOpenJevScoreRequest('', 'WeChat', 'qwen3-0.6b-q4');
    expect(longReq1).not.toBeNull();
    const longQ1 = (longReq1!.body as { questions: Record<string, { options: string[] }> }).questions;
    const longSlotKeys1 = Object.keys(longQ1).filter((k) => !k.startsWith('span:'));
    expect(longSlotKeys1.length).toBe(16);

    // Confirm every slot in Batch 1 with high confidence -> engine MUST still signal hasMorePasses=true to drain Batch 2!
    const batch1Answers: Record<string, unknown> = {};
    for (const k of longSlotKeys1) {
      const top = longQ1[k].options[0];
      batch1Answers[k] = {
        type: 'choice',
        answer: top,
        confidence: 0.95,
        probabilities: { [top]: 0.95 },
      };
    }
    const afterBatch1 = engine.applyOpenJevScoreResponse(longReq1!.revision, { answers: batch1Answers });
    expect(afterBatch1).not.toBeNull();
    expect(afterBatch1!.hasMorePasses).toBe(true);

    const longReq2 = engine.buildNextOpenJevScoreRequest(longReq1!.revision, '', 'WeChat', 'qwen3-0.6b-q4');
    expect(longReq2).not.toBeNull();
    const longQ2 = (longReq2!.body as { questions: Record<string, { options: string[] }> }).questions;
    const longSlotKeys2 = Object.keys(longQ2).filter((k) => !k.startsWith('span:'));
    expect(longSlotKeys2.length).toBeGreaterThan(0);
    // Batch 2 MUST evaluate NEW tail slots that were NOT in Batch 1!
    expect(longSlotKeys2.some((k) => !longSlotKeys1.includes(k))).toBe(true);

    // 3. Post-edit OpenJev on synthesized (non-history / pasted) committed text:
    engine.reset(); // committedHistory is completely empty!
    const synthOpen = engine.openReselectForCommittedText('', '这是一段测试文本');
    expect(synthOpen.reselectActive).toBe(true);
    const synthAlt = synthOpen.reselectOptions.find((o) => !o.isCurrent && o.kind === 'zh');
    expect(synthAlt).toBeDefined();
    const synthSelected = engine.selectCandidate(synthAlt!.index);
    // MUST promote synthesized committed text into committedHistory and return committedRescoreId!
    expect(synthSelected.committedRescoreId).toBeDefined();
    const synthReq = engine.buildOpenJevScoreRequestForCommitted(
      synthSelected.committedRescoreId!,
      'WeChat',
      'qwen3-0.6b-q4'
    );
    expect(synthReq).not.toBeNull();
  });

  it('includes full homophone list including 竖 for uu (数) in Honeycomb candidates (v0.9.13)', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: false });

    for (const ch of 'uu') {
      engine.onLetter(ch);
    }
    const opened = engine.openReselect(0, true, false);
    expect(opened.reselectActive).toBe(true);
    const labels = opened.reselectOptions.map((o) => o.text);
    expect(labels).toContain('竖');
    expect(opened.reselectOptions.filter((o) => o.groupId === 'zh:uu').length).toBeGreaterThanOrEqual(30);
  });

  it('guarantees anchored 1-char homophone mutations (万字 -> 完字) and curated phrases (重排/选完) for OpenJev (v0.10.5)', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: true, openjevModel: 'qwen3-0.6b-q4' });

    // 1. "wjzi" standalone ("万字"): MUST always include 1-char anchored mutation "完字" in OpenJev options!
    for (const ch of 'wjzi') {
      engine.onLetter(ch);
    }
    const wjReq = engine.buildOpenJevScoreRequest('对选', 'WeChat', 'qwen3-0.6b-q4');
    expect(wjReq).not.toBeNull();
    const wjQuestions = (wjReq!.body as { questions: Record<string, { options: string[] }> }).questions;
    const allWjOpts = Object.values(wjQuestions).flatMap((q) => q.options);
    expect(allWjOpts).toContain('完字');

    // 2. "对选完字的句子" (dvxrwjzidejuzi) and "概率重排或者" (gdlvispdhove) decode cleanly in Layer 1!
    engine.reset();
    let snap = engine.onLetter('d');
    for (const ch of 'vxrwjzidejuzi') {
      snap = engine.onLetter(ch);
    }
    expect(snap.composingText).toContain('选完');

    engine.reset();
    for (const ch of 'gdlvispdhove') {
      snap = engine.onLetter(ch);
    }
    expect(snap.composingText).toBe('概率重排或者');
  });

  it('back-patches a committed clause behind newly typed trailing text (e.g. "jev 重评估。") and propagates healed leftContext (v0.10.5)', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: true, openjevModel: 'qwen3-0.6b-q4' });

    // User types Clause 1 ("概率冲盘活这" via typo pj) and presses Space -> commits Clause 1 with rescoreId!
    let snap = engine.onLetter('g');
    for (const ch of 'dlvispjhove') {
      snap = engine.onLetter(ch);
    }
    const committed1 = engine.onSpace('');
    expect(committed1.committedRescoreId).toBeDefined();
    const clause1Id = committed1.committedRescoreId!;
    const clause1Rendered = (committed1.commitText ?? '').trimEnd();
    expect(clause1Rendered.length).toBeGreaterThanOrEqual(4);

    // Build OpenJev request for Clause 1 while user immediately keeps typing "jev 重评估。"!
    const req1 = engine.buildOpenJevScoreRequestForCommitted(clause1Id, 'WeChat', 'qwen3-0.6b-q4');
    expect(req1).not.toBeNull();
    const q1 = (req1!.body as { questions: Record<string, { options: string[]; current?: string }> }).questions;
    const targetEntry = Object.entries(q1).find(
      ([k, q]) => k.startsWith('span:') && q.options.some((o) => o.includes('或者'))
    );
    expect(targetEntry).toBeDefined();
    const [spanKey, spanQ] = targetEntry!;
    const pickedOpt = spanQ.options.find((o) => o.includes('或者'))!;

    // Before Clause 1's OpenJev finishes, user commits Clause 2 ("重评估。") after "jev "!
    const hostAfterTyping = `${clause1Rendered} jev 重评估。`;
    for (const ch of 'ispkgu') {
      engine.onLetter(ch, `${clause1Rendered} jev `);
    }
    const committed2 = engine.onPunctuation('.', `${clause1Rendered} jev `);
    expect(committed2.committedRescoreId).toBeDefined();
    const clause2Id = committed2.committedRescoreId!;

    // Now Clause 1's delayed OpenJev returns `pickedOpt` -> MUST locate Clause 1 behind "jev 重评估。",
    // emit an atomic back-patch preserving "jev 重评估。" verbatim, AND update Clause 2's leftContext!
    const patched1 = engine.applyOpenJevResponseForCommitted(
      clause1Id,
      {
        answers: {
          [spanKey]: {
            type: 'choice',
            answer: pickedOpt,
            confidence: 0.96,
            probabilities: { [pickedOpt]: 0.96, [spanQ.options[0]]: 0.02 },
          },
        },
      },
      hostAfterTyping,
      ''
    );
    expect(patched1).not.toBeNull();
    expect(patched1!.committedEdit).toBeDefined();
    const edit = patched1!.committedEdit!;
    const patchedHostText =
      hostAfterTyping.slice(0, hostAfterTyping.length - edit.deleteBefore) + edit.insertText;
    expect(patchedHostText).toContain('或者 jev 重评估。');
    expect(patchedHostText.endsWith(' jev 重评估。')).toBe(true);

    // Verify Clause 2's OpenJev request now inherits the healed leftContext ("或者")!
    const req2 = engine.buildOpenJevScoreRequestForCommitted(clause2Id, 'WeChat', 'qwen3-0.6b-q4');
    expect(req2).not.toBeNull();
    expect(JSON.stringify(req2!.body)).toContain('或者');
  });

  it('forces English mode and preserves exact user capitalization across spatial taps, batches, Honeycomb, and OpenJev on Android (v0.10.9)', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: true, openjevModel: 'qwen3-0.6b-q4' });

    // 1. Uppercase 1st key NEVER enters ghostKey and "Wo" / "Go" NEVER decode to Chinese ("我" / "过") even with ambiguous touch probs!
    const sW = engine.onLetter('W', '', [
      { key: 'W', logProb: -0.25 },
      { key: 'E', logProb: -1.4 },
    ]);
    expect(sW.ghostKey).toBe('');
    expect(sW.composingText).toBe('W');
    const sWo = engine.onLetter('o', '', [
      { key: 'o', logProb: -0.2 },
      { key: 'i', logProb: -1.6 },
    ]);
    expect(sWo.ghostKey).toBe('');
    expect(sWo.composingText).toBe('Wo');
    expect(sWo.needsRescore).toBe(false);

    // Honeycomb on explicit uppercase "Wo" keeps "Wo" centered and MUST NOT inject nearby-key Chinese syllable groups!
    const hcWo = engine.openReselect(0, true, false);
    expect(hcWo.reselectCenterText).toBe('Wo');
    expect(hcWo.reselectOptions.some((o) => o.groupId.startsWith('zh:') && o.groupId !== 'zh:wo')).toBe(false);

    // 2. Exact dictionary/brand casing collision: "Github" stays "Github", "REACT" stays "REACT", "VoidInput" stays "VoidInput"
    for (const word of ['Github', 'REACT', 'VoidInput', 'Ios', 'Ui']) {
      engine.reset();
      let snap = engine.onLetter(word[0], '', [
        { key: word[0], logProb: -0.2 },
        { key: 'X', logProb: -1.8 },
      ]);
      for (let i = 1; i < word.length; i++) {
        snap = engine.onLetter(word[i], '', [
          { key: word[i], logProb: -0.2 },
          { key: word[i] === 'a' ? 's' : 'a', logProb: -1.8 },
        ]);
      }
      expect(snap.ghostKey).toBe('');
      expect(snap.composingText, `Android spatial casing for ${word}`).toBe(word);
      expect(engine.buildOpenJevScoreRequest('', 'WeChat', 'qwen3-0.6b-q4')).toBeNull();
    }

    // 3. Batch input with uppercase ("World") never leaks ghostKey and keeps exact casing
    engine.reset();
    const batchSnap = engine.onLettersBatch(
      [...'World'].map((ch) => ({ ch, touchDist: [{ key: ch, logProb: 0 }] })),
      ''
    );
    expect(batchSnap.ghostKey).toBe('');
    expect(batchSnap.composingText).toBe('World');

    // 4. Spatial/typo correction on uppercase preserves user's casing pattern ("Helli" -> "Hello", "SYSTWM" -> "SYSTEM")
    engine.reset();
    let typoSnap = engine.onLetter('H');
    for (const ch of 'elli') {
      typoSnap = engine.onLetter(ch, '', [
        { key: ch, logProb: -0.25 },
        { key: ch === 'i' ? 'o' : 'a', logProb: -0.9 },
      ]);
    }
    expect(typoSnap.composingText).toBe('Hello');

    engine.reset();
    let capsTypoSnap = engine.onLetter('S');
    for (const ch of 'YSTWM') {
      capsTypoSnap = engine.onLetter(ch, '', [
        { key: ch, logProb: -0.25 },
        { key: ch === 'W' ? 'E' : 'A', logProb: -0.9 },
      ]);
    }
    expect(capsTypoSnap.composingText).toBe('SYSTEM');
  });
});





import { describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { AndroidVoidInputEngine } from '../src/android/engine-entry';
import type { LexiconData } from '../src/shared/types';

function loadLexicon(): LexiconData {
  return lexiconJson as unknown as LexiconData;
}

describe('AndroidVoidInputEngine English Swipe Typing + Whole-Word Honeycomb + OpenJev', () => {
  const lexicon = loadLexicon();

  it('registers swiped English word and replaces the entire word via Honeycomb without Chinese pollution', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    const committed = engine.commitSwipedEnglishWord(
      'hello',
      ['hello', 'help', 'hero', 'hell', 'halo', 'helo'],
      '请你 ',
      ''
    );
    expect(committed.handled).toBe(true);

    // User double-taps or uses trackpad mouse ON_CHAR on the middle letter 'l' of 'hello'
    const opened = engine.openReselectForCommittedText('请你 he', 'llo');
    expect(opened.reselectActive).toBe(true);
    expect(opened.reselectCenterText).toBe('hello');

    // Options must be pure English swipe alternatives — zero Xiaohe Chinese candidates!
    expect(opened.reselectOptions.length).toBeGreaterThanOrEqual(4);
    expect(opened.reselectOptions.every((o) => o.kind === 'en')).toBe(true);
    expect(opened.reselectOptions.some((o) => o.text === 'help')).toBe(true);

    const helpOpt = opened.reselectOptions.find((o) => o.text === 'help')!;
    const selected = engine.selectCandidate(helpOpt.index);
    expect(selected.reselectActive).toBe(false);
    expect(selected.committedEdit).toBeDefined();

    // Apply committedEdit to the simulated editor text around caret ('请你 he|llo')
    const edit = selected.committedEdit!;
    const before = '请你 he';
    const after = 'llo';
    const resultingText =
      before.slice(0, before.length - edit.deleteBefore) +
      edit.insertText +
      edit.insertAfterText +
      after.slice(edit.deleteAfter);
    expect(resultingText).toBe('请你 help');
  });

  it('sends swiped English candidates (including Shift-capitalized) to Layer 2 OpenJev and back-patches contextually', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { openjevEnabled: true });

    const committed = engine.commitSwipedEnglishWord(
      'Pill',
      ['Pill', 'Pull', 'Full', 'Pool'],
      'git ',
      ''
    );
    const historyId = committed.committedRescoreId!;
    expect(historyId).toBeGreaterThan(0);

    const req = engine.buildOpenJevScoreRequestForCommitted(
      historyId,
      'Android',
      'qwen3-0.6b-q4',
      'git Pill',
      ''
    );
    expect(req).not.toBeNull();
    const qMap = (req!.body as { questions: Record<string, { options: string[] }> }).questions;
    const entries = Object.entries(qMap);
    expect(entries.length).toBe(1);
    const [qId, qDef] = entries[0];
    expect(qDef.options).toContain('Pill');
    expect(qDef.options).toContain('Pull');

    // OpenJev selects 'Pull' given 'git ' context
    const patched = engine.applyOpenJevResponseForCommitted(
      historyId,
      {
        model: 'qwen3-0.6b-q4',
        mode: 'logprob',
        latency_ms: 28,
        answers: {
          [qId]: {
            type: 'choice',
            answer: 'Pull',
            confidence: 0.94,
            probabilities: { Pull: 0.94, Pill: 0.04 },
          },
        },
      },
      'git Pill',
      ''
    );
    expect(patched).not.toBeNull();
    expect(patched!.committedEdit).toBeDefined();
    const openjevEdit = patched!.committedEdit!;
    const beforeOpenJev = 'git Pill';
    const healedText =
      beforeOpenJev.slice(0, beforeOpenJev.length - openjevEdit.deleteBefore) +
      openjevEdit.insertText +
      (openjevEdit.insertAfterText ?? '');
    expect(healedText).toBe('git Pull');

    // Hallucinated OpenJev answer outside swipe alternatives MUST be rejected (0% hallucination)
    const engine2 = new AndroidVoidInputEngine();
    engine2.init(lexicon, undefined, { openjevEnabled: true });
    const c2 = engine2.commitSwipedEnglishWord('pill', ['pill', 'pull', 'full'], 'git ', '');
    const r2 = engine2.buildOpenJevScoreRequestForCommitted(
      c2.committedRescoreId!,
      'Android',
      'qwen3-0.6b-q4',
      'git pill',
      ''
    );
    expect(r2).not.toBeNull();
    const q2Id = Object.keys((r2!.body as { questions: Record<string, unknown> }).questions)[0];
    const hallucinated = engine2.applyOpenJevResponseForCommitted(
      c2.committedRescoreId!,
      {
        model: 'qwen3-0.6b-q4',
        mode: 'logprob',
        latency_ms: 20,
        answers: {
          [q2Id]: {
            type: 'choice',
            answer: 'hallucinatedword',
            confidence: 0.99,
            probabilities: { hallucinatedword: 0.99 },
          },
        },
      },
      'git pill',
      ''
    );
    expect(hallucinated?.committedEdit).toBeUndefined();
  });

  it('permanently user-locks a manually chosen Honeycomb swipe replacement against later OpenJev rescoring', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { openjevEnabled: true });

    const committed = engine.commitSwipedEnglishWord(
      'pill',
      ['pill', 'pull', 'full', 'pool'],
      'take a ',
      ''
    );
    const historyId = committed.committedRescoreId!;

    // User explicitly picks 'full' via Honeycomb
    const opened = engine.openReselectForCommittedText('take a p', 'ill');
    expect(opened.reselectActive).toBe(true);
    const fullOpt = opened.reselectOptions.find((o) => o.text === 'full')!;
    engine.selectCandidate(fullOpt.index);

    // Subsequent OpenJev request for this locked word must return null (0 mutable slots)
    const reqAfterLock = engine.buildOpenJevScoreRequestForCommitted(
      historyId,
      'Android',
      'qwen3-0.6b-q4',
      'take a full',
      ''
    );
    expect(reqAfterLock).toBeNull();
  });

  it('skips OpenJev for geometrically unambiguous swipes while keeping all Honeycomb alternatives', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { openjevEnabled: true });

    const allAlts = ['eyes', 'uses', 'else', 'even', 'yes', 'ever'];
    const committed = engine.commitSwipedEnglishWord(
      'eyes',
      allAlts,
      '比如刚才我要输入 ',
      '',
      ['eyes'] // SwipeDecoder.selectRescoreCandidates found no close geometric competitor
    );
    expect(committed.handled).toBe(true);
    expect(committed.committedRescoreId).toBeUndefined();

    // Honeycomb still exposes all 6 decoded alternatives for manual tap-to-fix
    const opened = engine.openReselectForCommittedText('比如刚才我要输入 ey', 'es');
    expect(opened.reselectActive).toBe(true);
    expect(opened.reselectCenterText).toBe('eyes');
    expect(opened.reselectOptions.some((o) => o.text === 'uses')).toBe(true);
    expect(opened.reselectOptions.some((o) => o.text === 'else')).toBe(true);
  });

  it('restricts OpenJev options to swipeRescoreAlternatives and rejects moderate-confidence swipe rewrites', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { openjevEnabled: true });

    const committed = engine.commitSwipedEnglishWord(
      'eyes',
      ['eyes', 'uses', 'else', 'even', 'yes'],
      '比如刚才我要输入 ',
      '',
      ['eyes', 'uses'] // Only 'uses' survived geometric margin filter
    );
    const historyId = committed.committedRescoreId!;
    expect(historyId).toBeGreaterThan(0);

    const req = engine.buildOpenJevScoreRequestForCommitted(
      historyId,
      'Android',
      'qwen3-0.6b-q4',
      '比如刚才我要输入 eyes',
      ''
    );
    expect(req).not.toBeNull();
    const qMap = (req!.body as { questions: Record<string, { options: string[] }> }).questions;
    const [[qId, qDef]] = Object.entries(qMap);
    // Geometrically distant Honeycomb alternatives ('else', 'even', 'yes') MUST NOT be scored
    expect(qDef.options).toEqual(['eyes', 'uses']);

    // Moderate LLM preference without right context (0.76 vs 0.24) MUST NOT overwrite a swiped word
    const weakRewrite = engine.applyOpenJevResponseForCommitted(
      historyId,
      {
        model: 'qwen3-0.6b-q4',
        mode: 'logprob',
        latency_ms: 25,
        answers: {
          [qId]: {
            type: 'choice',
            answer: 'uses',
            confidence: 0.76,
            probabilities: { uses: 0.76, eyes: 0.24 },
          },
        },
      },
      '比如刚才我要输入 eyes',
      ''
    );
    expect(weakRewrite?.committedEdit).toBeUndefined();

    // Distant option outside swipeRescoreAlternatives MUST be rejected even at 0.99 confidence
    const distantRewrite = engine.applyOpenJevResponseForCommitted(
      historyId,
      {
        model: 'qwen3-0.6b-q4',
        mode: 'logprob',
        latency_ms: 25,
        answers: {
          [qId]: {
            type: 'choice',
            answer: 'else',
            confidence: 0.99,
            probabilities: { else: 0.99, eyes: 0.01 },
          },
        },
      },
      '比如刚才我要输入 eyes',
      ''
    );
    expect(distantRewrite?.committedEdit).toBeUndefined();
  });

  it('deletes the exact Honeycomb target word or character in one tap via deleteReselectTarget', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, undefined, { openjevEnabled: false });

    // 1. Committed swiped English word: caret inside "eyes" -> deletes entire "eyes" cleanly
    engine.commitSwipedEnglishWord('eyes', ['eyes', 'uses', 'else'], '比如刚才我要输入 ', '');
    const openedEn = engine.openReselectForCommittedText('比如刚才我要输入 ey', 'es on me');
    expect(openedEn.reselectActive).toBe(true);
    expect(openedEn.reselectCenterText).toBe('eyes');

    const deletedEn = engine.deleteReselectTarget();
    expect(deletedEn.handled).toBe(true);
    expect(deletedEn.reselectActive).toBe(false);
    expect(deletedEn.committedEdit).toBeDefined();
    const enEdit = deletedEn.committedEdit!;
    const beforeEn = '比如刚才我要输入 ey';
    const afterEn = 'es on me';
    const nextEnBefore = beforeEn.slice(0, beforeEn.length - enEdit.deleteBefore) + enEdit.insertText;
    const nextEnAfter = (enEdit.insertAfterText ?? '') + afterEn.slice(enEdit.deleteAfter);
    expect(nextEnBefore).toBe('比如刚才我要输入 ');
    expect(nextEnAfter).toBe(' on me');

    // 2. Committed Chinese single character inside a clause -> deletes only that char & keeps caret in place
    const openedZh = engine.openReselectForCommittedText('今天天', '汽真好');
    expect(openedZh.reselectActive).toBe(true);
    expect(openedZh.reselectCenterText).toBe('汽');
    const deletedZh = engine.deleteReselectTarget();
    expect(deletedZh.handled).toBe(true);
    expect(deletedZh.reselectActive).toBe(false);
    expect(deletedZh.committedEdit).toBeDefined();
    const zhEdit = deletedZh.committedEdit!;
    const beforeZh = '今天天';
    const afterZh = '汽真好';
    const nextZhBefore = beforeZh.slice(0, beforeZh.length - zhEdit.deleteBefore) + zhEdit.insertText;
    const nextZhAfter = (zhEdit.insertAfterText ?? '') + afterZh.slice(zhEdit.deleteAfter);
    expect(nextZhBefore).toBe('今天天');
    expect(nextZhAfter).toBe('真好');

    // 3. Active composing clause -> deletes only the targeted char in composingText
    for (const ch of 'jmtmtq') {
      engine.onLetter(ch, '');
    }
    const openedComp = engine.openReselect(2, true, false);
    expect(openedComp.reselectActive).toBe(true);
    const targetChar = openedComp.reselectCenterText;
    const fullBefore = openedComp.composingText;
    const deletedComp = engine.deleteReselectTarget();
    expect(deletedComp.handled).toBe(true);
    expect(deletedComp.reselectActive).toBe(false);
    expect(deletedComp.composingText.length).toBe(fullBefore.length - targetChar.length);
  });
});

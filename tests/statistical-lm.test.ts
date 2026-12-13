import { describe, expect, it } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { AndroidVoidInputEngine } from '../src/android/engine-entry';
import {
  getStatisticalBigramStats,
  scoreChineseBigram,
  scoreChineseBos,
} from '../src/core/bigram';
import { JointDecoder, renderSegmentsWithSpans } from '../src/core/decoder';
import { decodeClauseWithSpatialModel, type TouchKeyDistribution } from '../src/core/spatial-decoder';
import type { LexiconData } from '../src/shared/types';

const lexicon = lexiconJson as unknown as LexiconData;

describe('Statistical Chinese Bigram LM, BOS Priors & QWERTY Shuangpin Self-Healing', () => {
  it('initializes JointDecoder rapidly with lazy bigram + lazy SymSpell indexing', () => {
    const t0 = performance.now();
    const decoder = new JointDecoder(lexicon);
    const elapsedMs = performance.now() - t0;

    expect(decoder).toBeTruthy();
    const stats = getStatisticalBigramStats();
    expect(stats.wordGroups).toBeGreaterThan(10_000);
    expect(stats.charGroups).toBeGreaterThan(2_000);
    expect(stats.bosCount).toBeGreaterThanOrEqual(100);
    // Cold construction should stay well under 450ms even under parallel test contention
    expect(elapsedMs).toBeLessThan(450);
  });

  it('scores real-world Chinese word bigrams, BOS priors, and avoids negative multi-char boundary penalties', () => {
    // Initialize statistical tables
    new JointDecoder(lexicon);

    // Non-positive BOS priors: strong sentence starters (0.0) outrank non-starters (< 0) without inflating ZH over EN
    expect(scoreChineseBos('请')).toBeLessThanOrEqual(0);
    expect(scoreChineseBos('请')).toBeGreaterThan(scoreChineseBos('情'));
    expect(scoreChineseBos('这')).toBeGreaterThan(scoreChineseBos('着'));
    expect(scoreChineseBos('高')).toBeGreaterThan(scoreChineseBos('告'));

    // Statistical word-pair bigrams from modern Chinese corpus
    expect(scoreChineseBigram('登录', '账号')).toBeGreaterThan(0.5);
    expect(scoreChineseBigram('如实', '反映')).toBeGreaterThan(0.5);
    expect(scoreChineseBigram('收到', '消息')).toBeGreaterThan(0.5);
    expect(scoreChineseBigram('请', '确保')).toBeGreaterThan(0.5);

    // Multi-char boundaries without an exact entry must never get penalized by char-level negative PMI
    expect(scoreChineseBigram('反馈', '这个')).toBeGreaterThanOrEqual(0);
  });

  it('disambiguates modern Chinese sentences accurately in Layer 1 without LLM', () => {
    const decoder = new JointDecoder(lexicon);

    const check = (tokens: Array<{ kind: 'word' | 'space'; raw: string }>, expected: string) => {
      const segs = decoder.decodeClause(tokens);
      const rendered = renderSegmentsWithSpans(segs, true).text;
      expect(rendered).toBe(expected);
    };

    check(
      [
        { kind: 'word', raw: 'tamfruuifjyklevege' },
        { kind: 'space', raw: ' ' },
        { kind: 'word', raw: 'bug' },
        { kind: 'space', raw: ' ' },
        { kind: 'word', raw: 'deqkkl' },
      ],
      '他们如实反映了这个 bug 的情况'
    );
    check(
      [{ kind: 'word', raw: 'mktmkdhvhvguyixxbfvzdejbdu' }],
      '明天开会回顾一下本周的进度'
    );
    check(
      [{ kind: 'word', raw: 'gcbkfaihjkxxhrcyrsyijiir' }],
      '高并发场景下缓存容易击穿'
    );
  });

  it('heals single QWERTY-adjacent illegal Xiaohe slips on physical keyboards without hurting English', () => {
    const decoder = new JointDecoder(lexicon);

    // "uurufq" (typed 'q' adjacent to 'a' in "uurufa" 输入法; "fq" is illegal in Xiaohe) -> heals to 输入法!
    const healed1 = renderSegmentsWithSpans(
      decoder.decodeClause([{ kind: 'word', raw: 'uurufq' }])
    ).text;
    expect(healed1).toBe('输入法');

    // "womfjbgm" (typed 'g' adjacent to 't' in "jbtm" 今天; "gm" is illegal in Xiaohe) -> heals to 我们今天!
    const healed2 = renderSegmentsWithSpans(
      decoder.decodeClause([{ kind: 'word', raw: 'womfjbgm' }])
    ).text;
    expect(healed2).toBe('我们今天');

    // English typos must remain strictly English (zero Chinese hijack!)
    const enTypo1 = renderSegmentsWithSpans(
      decoder.decodeClause([{ kind: 'word', raw: 'prosemiror' }])
    ).text;
    expect(enTypo1).toBe('ProseMirror');

    const enTypo2 = renderSegmentsWithSpans(
      decoder.decodeClause([{ kind: 'word', raw: 'typescipt' }])
    ).text;
    expect(enTypo2).toBe('TypeScript');
  });

  it('recognizes programmer, Git (worktree), disassembly, and Linux CLI vocabulary seamlessly in mixed typing', () => {
    const decoder = new JointDecoder(lexicon);
    const mixed = renderSegmentsWithSpans(
      decoder.decodeClause([
        { kind: 'word', raw: 'womfyk' },
        { kind: 'space', raw: ' ' },
        { kind: 'word', raw: 'git' },
        { kind: 'space', raw: ' ' },
        { kind: 'word', raw: 'worktree' },
        { kind: 'space', raw: ' ' },
        { kind: 'word', raw: 'he' },
        { kind: 'space', raw: ' ' },
        { kind: 'word', raw: 'systemctl' },
      ]),
      true
    ).text;
    expect(mixed).toContain('git worktree');
    expect(mixed).toContain('systemctl');

    for (const cmd of [
      'worktree',
      'disassembly',
      'disassemble',
      'chmod',
      'chown',
      'rsync',
      'grep',
      'tmux',
      'kubectl',
      'pwd',
      'mkdir',
    ]) {
      const segs = decoder.decodeClause([{ kind: 'word', raw: cmd }]);
      expect(renderSegmentsWithSpans(segs).text, `Expected CLI/dev word ${cmd}`).toBe(cmd);
    }
  });

  it('uses statistical bigrams in SpatialTouchDecoder to recover touchscreen mis-taps', () => {
    const decoder = new JointDecoder(lexicon, undefined, { touchMode: true });
    // Simulate typing "输入法" (uurufa) where tap 3 landed near the boundary between 't' and 'r' ("uutufa" = 输突发)
    const touchStream: TouchKeyDistribution[] = [
      [{ key: 'u', logProb: 0 }, { key: 'i', logProb: -2.4 }],
      [{ key: 'u', logProb: 0 }, { key: 'i', logProb: -2.4 }],
      [{ key: 't', logProb: -0.35 }, { key: 'r', logProb: -0.45 }],
      [{ key: 'u', logProb: 0 }, { key: 'y', logProb: -2.5 }],
      [{ key: 'f', logProb: 0 }, { key: 'g', logProb: -2.2 }],
      [{ key: 'a', logProb: 0 }, { key: 's', logProb: -2.4 }],
    ];
    const res = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'uutufa' }],
      touchStream,
      { touchMode: true }
    );
    const rendered = renderSegmentsWithSpans(res.segments).text;
    expect(rendered).toBe('输入法');
  });

  it('decodes disassembly directly on touch AND always offers semantic-free pure nearest-key OOV candidates in Honeycomb', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon);

    // 1. Typing "disassembly" with realistic neighbor touch noise MUST decode directly as "disassembly"
    let snap = engine.reset();
    for (const ch of 'disassembly') {
      const alt = ch === 'y' ? 't' : ch === 'a' ? 's' : ch === 's' ? 'a' : ch === 'e' ? 'w' : 'e';
      snap = engine.onLetter(ch, '', [
        { key: ch, logProb: 0 },
        { key: alt, logProb: -1.2 },
      ]);
    }
    expect(snap.composingText).toBe('disassembly');

    // 2. Typing a 100% OOV string ("xbyzqw") with spatial noise MUST STILL preserve the exact pure
    //    nearest-key string "xbyzqw" in Ring-1 Honeycomb + 1-tap wholeSpanEn pill!
    snap = engine.reset();
    for (const ch of 'xbyzqw') {
      snap = engine.onLetter(ch, '', [
        { key: ch, logProb: 0 },
        { key: 'e', logProb: -1.2 },
      ]);
    }
    const opened = engine.openReselect(0, true, true);
    expect(opened.reselectActive).toBe(true);
    expect(opened.wholeSpanEnText).toBe('xbyzqw');
    expect(opened.reselectOptions.some((o) => o.text === 'xbyzqw')).toBe(true);
    const chosen = engine.selectCandidate(opened.wholeSpanEnIndex!);
    expect(chosen.composingText).toBe('xbyzqw');
  });
});

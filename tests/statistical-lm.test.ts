import { describe, expect, it } from 'vitest';
// @ts-expect-error Node built-in used in Vitest runtime (tsconfig targets browser DOM)
import fs from 'node:fs';
import lexiconJson from '../src/data/lexicon.generated.json';
import { AndroidVoidInputEngine } from '../src/android/engine-entry';
import { snapPrefixForKvCache } from '../src/ai/openjev';
import {
  getStatisticalBigramStats,
  LM_TABLE_BOS1,
  LM_TABLE_BOS2,
  LM_TABLE_CHAR_PMI,
  LM_TABLE_CHAR_TRIGRAM,
  LM_TABLE_WORD_BIGRAM,
  LM_TABLE_WORD_TRIGRAM,
  scoreChineseBigram,
  scoreChineseBos,
  scoreChineseBos2,
  scoreChineseTrigram,
  setNativeLmBackend,
} from '../src/core/bigram';
import { JointDecoder, renderSegmentsWithSpans } from '../src/core/decoder';
import { decodeClauseWithSpatialModel, type TouchKeyDistribution } from '../src/core/spatial-decoder';
import { UserLexicon } from '../src/core/user-lexicon';
import type { LexiconData } from '../src/shared/types';
// @ts-expect-error ESM helper script without .d.ts
import { buildAndroidLmBin, lookupBinaryLm } from '../scripts/build-android-lm-bin.mjs';

const lexicon = lexiconJson as unknown as LexiconData;

describe('Statistical Chinese Bigram/Trigram LM, BOS-2, Native mmap Parity & Spatial Decoder', () => {
  it('initializes JointDecoder rapidly with lazy 6-section N-gram + lazy SymSpell indexing', () => {
    const t0 = performance.now();
    const decoder = new JointDecoder(lexicon);
    const elapsedMs = performance.now() - t0;

    expect(decoder).toBeTruthy();
    const stats = getStatisticalBigramStats();
    expect(stats.wordGroups).toBeGreaterThan(10_000);
    expect(stats.charGroups).toBeGreaterThan(2_000);
    expect(stats.bosCount).toBeGreaterThanOrEqual(100);
    expect(stats.wordTrigramGroups).toBeGreaterThan(5_000);
    expect(stats.charTrigramGroups).toBeGreaterThan(20_000);
    expect(stats.bos2Groups).toBeGreaterThan(2_000);
    // Cold construction should stay fast even under parallel CI/Gradle CPU contention
    expect(elapsedMs).toBeLessThan(1200);
  });

  it('scores real-world Chinese bigrams, trigrams, BOS-1/BOS-2 priors, and avoids negative multi-char boundary penalties', () => {
    // Initialize statistical tables
    new JointDecoder(lexicon);

    // Non-positive BOS-1 priors: strong sentence starters (0.0) outrank non-starters (< 0) without inflating ZH over EN
    expect(scoreChineseBos('请')).toBeLessThanOrEqual(0);
    expect(scoreChineseBos('请')).toBeGreaterThan(scoreChineseBos('情'));
    expect(scoreChineseBos('这')).toBeGreaterThan(scoreChineseBos('着'));
    expect(scoreChineseBos('高')).toBeGreaterThan(scoreChineseBos('告'));

    // BOS-2 sentence-start 2-char collocations (e.g. 这是, 请先, 我想)
    expect(scoreChineseBos2('这', '是')).toBeGreaterThan(0.1);
    expect(scoreChineseBos2('请', '先')).toBeGreaterThanOrEqual(0.1);

    // Statistical word-pair bigrams & function-word PMI (新的, 做的)
    expect(scoreChineseBigram('登录', '账号')).toBeGreaterThan(0.5);
    expect(scoreChineseBigram('如实', '反映')).toBeGreaterThan(0.5);
    expect(scoreChineseBigram('收到', '消息')).toBeGreaterThan(0.5);
    expect(scoreChineseBigram('请', '确保')).toBeGreaterThan(0.5);
    expect(scoreChineseBigram('新', '的')).toBeGreaterThan(0.2);

    // Statistical Trigram residual gain (e.g. 完全 + 一 + 致)
    expect(scoreChineseTrigram('完全', '一', '致')).toBeGreaterThan(0.5);
    expect(scoreChineseTrigram('', '完全', '一')).toBeGreaterThanOrEqual(0);

    // Multi-char boundaries without an exact entry must never get penalized by char-level negative PMI
    expect(scoreChineseBigram('反馈', '这个')).toBeGreaterThanOrEqual(0);
  });

  it('disambiguates modern Chinese sentences accurately in Layer 1 without LLM (including Trigram & BOS-2)', () => {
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
    // BOS-2 sentence starter: "veui" -> "这是" instead of rare "这时"
    check([{ kind: 'word', raw: 'veui' }], '这是');
    // Char-trigram residual gain: "wjqryivi" -> "完全一致"
    check([{ kind: 'word', raw: 'wjqryivi' }], '完全一致');
  });

  it('verifies bit-identical parity between JS lazy tables and Android zero-copy binary LM (voidinput-lm.bin)', () => {
    new JointDecoder(lexicon);
    const binUrl = new URL('../android/app/src/main/assets/voidinput-lm.bin', import.meta.url);
    if (!fs.existsSync(binUrl)) {
      buildAndroidLmBin();
    }
    const buf = fs.readFileSync(binUrl);

    // Collect JS reference scores first
    const jsScores = {
      bi1: scoreChineseBigram('登录', '账号'),
      bi2: scoreChineseBigram('新', '的'),
      bi3: scoreChineseBigram('的', '子'),
      bos1a: scoreChineseBos('请'),
      bos1b: scoreChineseBos('情'),
      bos2: scoreChineseBos2('这', '是'),
      tri1: scoreChineseTrigram('完全', '一', '致'),
      miss: scoreChineseBigram('量子', '烧烤'),
    };

    try {
      setNativeLmBackend({
        lookup(tableId, left, right) {
          return lookupBinaryLm(buf, tableId, left, right);
        },
        getTableSizes() {
          const sizes: number[] = [];
          for (let ti = 0; ti < 6; ti++) {
            sizes.push(buf.readUInt32LE(32 + ti * 24 + 4));
          }
          return sizes;
        },
      });

      const nativeStats = getStatisticalBigramStats();
      expect(nativeStats.nativeBacked).toBe(true);
      expect(nativeStats.wordGroups).toBeGreaterThan(10_000);
      expect(nativeStats.charTrigramGroups).toBeGreaterThan(20_000);

      // Direct table hits
      expect(lookupBinaryLm(buf, LM_TABLE_WORD_BIGRAM, '登录', '账号')).toBeGreaterThan(0);
      expect(lookupBinaryLm(buf, LM_TABLE_CHAR_PMI, '新', '的')).toBeGreaterThan(0);
      expect(lookupBinaryLm(buf, LM_TABLE_BOS1, '情', '')).toBeLessThan(0);
      expect(lookupBinaryLm(buf, LM_TABLE_CHAR_TRIGRAM, '全一', '致')).toBeGreaterThan(0);
      expect(lookupBinaryLm(buf, LM_TABLE_BOS2, '这', '是')).toBeGreaterThan(0);
      expect(lookupBinaryLm(buf, LM_TABLE_WORD_TRIGRAM, '__missing__', '__x__')).toBeUndefined();

      // Bit-identical score parity between JS lazy maps and binary mmap reader
      expect(scoreChineseBigram('登录', '账号')).toBeCloseTo(jsScores.bi1, 10);
      expect(scoreChineseBigram('新', '的')).toBeCloseTo(jsScores.bi2, 10);
      expect(scoreChineseBigram('的', '子')).toBeCloseTo(jsScores.bi3, 10);
      expect(scoreChineseBos('请')).toBeCloseTo(jsScores.bos1a, 10);
      expect(scoreChineseBos('情')).toBeCloseTo(jsScores.bos1b, 10);
      expect(scoreChineseBos2('这', '是')).toBeCloseTo(jsScores.bos2, 10);
      expect(scoreChineseTrigram('完全', '一', '致')).toBeCloseTo(jsScores.tri1, 10);
      expect(scoreChineseBigram('量子', '烧烤')).toBeCloseTo(jsScores.miss, 10);
    } finally {
      setNativeLmBackend(null);
    }
  });

  it('disables QWERTY-adjacent CJK substitution on physical keyboards while preserving it in touch mode without hurting English', () => {
    const physicalDecoder = new JointDecoder(lexicon);

    // Physical keyboard must NOT guess adjacent-key substitutions ("uurufq" stays literal, no a/q swap)
    const phys1 = renderSegmentsWithSpans(
      physicalDecoder.decodeClause([{ kind: 'word', raw: 'uurufq' }])
    ).text;
    expect(phys1).toBe('uurufq');

    // "gm" is NOT substituted to adjacent-key "tm" (今天): literal raw "gm" stays un-substituted
    const phys2 = renderSegmentsWithSpans(
      physicalDecoder.decodeClause([{ kind: 'word', raw: 'womfjbgm' }]),
      true
    ).text;
    expect(phys2).toBe('我们进 gm');
    expect(phys2).not.toContain('天');

    // Touch keyboard with neighbor-key correction still heals single QWERTY-adjacent Xiaohe slips
    const touchDecoder = new JointDecoder(lexicon, undefined, {
      touchMode: true,
      enableNeighborKeyCorrection: true,
    });
    const healed1 = renderSegmentsWithSpans(
      touchDecoder.decodeClause([{ kind: 'word', raw: 'uurufq' }])
    ).text;
    expect(healed1).toBe('输入法');

    const healed2 = renderSegmentsWithSpans(
      touchDecoder.decodeClause([{ kind: 'word', raw: 'womfjbgm' }])
    ).text;
    expect(healed2).toBe('我们今天');

    // English typos must remain strictly English (zero Chinese hijack!)
    const enTypo1 = renderSegmentsWithSpans(
      physicalDecoder.decodeClause([{ kind: 'word', raw: 'prosemiror' }])
    ).text;
    expect(enTypo1).toBe('ProseMirror');

    const enTypo2 = renderSegmentsWithSpans(
      physicalDecoder.decodeClause([{ kind: 'word', raw: 'typescipt' }])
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

  it('uses statistical bigrams/trigrams & leftContext in SpatialTouchDecoder to recover touchscreen mis-taps', () => {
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
      { touchMode: true, leftContext: '这个' }
    );
    const rendered = renderSegmentsWithSpans(res.segments).text;
    expect(rendered).toBe('输入法');
  });

  it('recovers touchscreen missing-Space and accidental b/n/v-for-Space English splits without harming exact words or Chinese', () => {
    const decoder = new JointDecoder(lexicon, undefined, { touchMode: true });

    const decodeTouch = (raw: string, preferEnglishAfterSpace = true) => {
      const res = decodeClauseWithSpatialModel(
        decoder,
        lexicon,
        [{ kind: 'word', raw }],
        null,
        { touchMode: true, preferEnglishAfterSpace }
      );
      return renderSegmentsWithSpans(res.segments, true).text;
    };

    expect(decodeTouch('thankyou')).toBe('thank you');
    expect(decodeTouch('goodmorning')).toBe('good morning');
    expect(decodeTouch('thisis')).toBe('this is');
    expect(decodeTouch('ofthe')).toBe('of the');
    expect(decodeTouch('thisbis')).toBe('this is');
    expect(decodeTouch('innthe')).toBe('in the');

    // Exact English words and Chinese phrases MUST NOT be split
    expect(decodeTouch('worktree')).toBe('worktree');
    expect(decodeTouch('disassembly')).toBe('disassembly');
    expect(decodeTouch('womf', false)).toBe('我们');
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

  it('permanently locks manually selected chars across subsequent edits on both active and committed text, and promotes 移 into Ring 1 for 自动一动光标', () => {
    const engine = new AndroidVoidInputEngine();
    engine.init(lexicon, null, { openjevEnabled: false });

    // 1. Committed text ("自动一动光标") with OpenJev disabled:
    //    Opening Honeycomb on "一" MUST promote "移" into Ring 1 (top 3 options)
    const openYi = engine.openReselectForCommittedText('自动', '一动光标');
    expect(openYi.reselectActive).toBe(true);
    const yiIdx = openYi.reselectOptions.findIndex((o) => o.text === '移');
    expect(yiIdx).toBeGreaterThan(0);
    expect(yiIdx).toBeLessThanOrEqual(3);

    // Pick "移" -> becomes "自动移动光标" and is promoted into committedHistory with userLocked pin
    const pickedYi = engine.selectCandidate(openYi.reselectOptions[yiIdx].index);
    expect(pickedYi.committedEdit?.insertText || pickedYi.committedEdit?.insertAfterText).toContain('移');

    // Now edit an adjacent char ("动" -> "冻" or another homophone) in the SAME committed sentence:
    // the manually selected "移" MUST NEVER revert back to "一"!
    const openDong = engine.openReselectForCommittedText('自动移', '动光标');
    expect(openDong.reselectActive).toBe(true);
    const altDong = openDong.reselectOptions.find((o) => !o.isCurrent && o.kind === 'zh' && o.text !== '动');
    expect(altDong).toBeTruthy();
    // Every single replacement option for "动" MUST preserve our manually pinned "移"!
    for (const opt of openDong.reselectOptions) {
      if (opt.kind === 'zh' && opt.replacementText.length >= 2) {
        expect(opt.replacementText).not.toContain('一');
      }
    }
    engine.selectCandidate(altDong!.index);

    // 2. Active composing clause: select char #1 manually, then continue typing more Chinese syllables ->
    //    the manually selected char MUST remain permanently locked across redecodeClause!
    engine.reset();
    for (const ch of 'veui') {
      engine.onLetter(ch, '');
    }
    const openActive = engine.openReselect(1, true, true);
    expect(openActive.reselectActive).toBe(true);
    const shiTimeOpt = openActive.reselectOptions.find((o) => o.text === '时');
    expect(shiTimeOpt).toBeTruthy();
    const afterLock = engine.selectCandidate(shiTimeOpt!.index);
    expect(afterLock.composingText).toBe('这时');

    // Continue typing "womf" ("我们") -> locked "时" MUST NOT revert to "是"!
    let snap = afterLock;
    for (const ch of 'womf') {
      snap = engine.onLetter(ch, '');
    }
    expect(snap.composingText).toContain('时');
    expect(snap.composingText.startsWith('这时')).toBe(true);
  });

  it('coalesces rapid keystroke bursts via onLettersBatch identically to onLetter and preserves KV prefix cache alignment across long paragraphs', () => {
    // 1. Burst coalescing: typing a burst via onLettersBatch matches key-by-key onLetter
    const engBatch = new AndroidVoidInputEngine();
    engBatch.init(lexicon, null, { openjevEnabled: true });
    const engSingle = new AndroidVoidInputEngine();
    engSingle.init(lexicon, null, { openjevEnabled: true });

    const burstRaw = 'womfjmtrwjuhqk'; // 我们今天晚上请 (14 valid Xiaohe keys)
    const batchSnap = engBatch.onLettersBatch(
      [...burstRaw].map((ch) => ({ ch, touchDist: [{ key: ch, logProb: 0 }] })),
      ''
    );
    let singleSnap = engSingle.onLetter(burstRaw[0], '');
    for (let i = 1; i < burstRaw.length; i++) {
      singleSnap = engSingle.onLetter(burstRaw[i], '');
    }
    expect(batchSnap.composingText).toBe(singleSnap.composingText);
    expect(batchSnap.ghostKey).toBe(singleSnap.ghostKey);
    expect(batchSnap.needsRescore).toBe(true);

    // Odd trailing letter stays cleanly in ghostKey (both appended AND on a fresh clause!)
    const oddSnap = engBatch.onLettersBatch(
      [
        { ch: 'k', touchDist: [{ key: 'k', logProb: 0 }] },
        { ch: 'j', touchDist: [{ key: 'j', logProb: 0 }] },
        { ch: 'd', touchDist: [{ key: 'd', logProb: 0 }] },
      ],
      ''
    );
    expect(oddSnap.ghostKey).toBe('d');

    engBatch.reset();
    const freshOddSnap = engBatch.onLettersBatch(
      [
        { ch: 'k', touchDist: [{ key: 'k', logProb: 0 }] },
        { ch: 'j', touchDist: [{ key: 'j', logProb: 0 }] },
        { ch: 'd', touchDist: [{ key: 'd', logProb: 0 }] },
      ],
      ''
    );
    expect(freshOddSnap.ghostKey).toBe('d');
    expect(freshOddSnap.composingText).toBe('看');

    // 2. KV prefix cache stability: growing a paragraph past 240 chars keeps the EXACT same prefix start
    //    for 120 consecutive chars instead of sliding char-by-char and causing 0% KV hit rate!
    const base = Array.from({ length: 360 }, (_, i) => String.fromCharCode(0x4e00 + (i % 200))).join('');
    const w245 = snapPrefixForKvCache(base.slice(0, 245), 240, 120);
    const w280 = snapPrefixForKvCache(base.slice(0, 280), 240, 120);
    const w355 = snapPrefixForKvCache(base.slice(0, 355), 240, 120);
    expect(w245.length).toBeLessThanOrEqual(240);
    expect(w355.length).toBeLessThanOrEqual(240);
    // 100% shared KV prefix from 245 -> 280 -> 355!
    expect(w280.startsWith(w245)).toBe(true);
    expect(w355.startsWith(w280)).toBe(true);
  });

  it('feeds general 1-key QWERTY neighbor CJK candidates to OpenJev for glued illegal 2-key slips (ms->吗, je->呢, oe->了, bs->吧) while preserving 10ms and spaced ms (v0.10.7)', () => {
    const decoder = new JointDecoder(lexicon);
    const makeStreamWithBorderA = (raw: string, aLp: number) =>
      [...raw].map((ch, idx) =>
        idx === raw.length - 1
          ? [
              { key: 's', logProb: 0 },
              { key: 'a', logProb: aLp },
            ]
          : [{ key: ch, logProb: 0 }]
      );

    // 1. General 1-key QWERTY neighbor CJK injection across ANY glued illegal 2-key slip (zero hardcoded particle list!)
    const cases: Array<[string, string]> = [
      ['keyims', '吗'],   // s <-> a: 可以 + ms -> OpenJev sees 吗
      ['ngkjdsms', '吗'], // s <-> a: 能看懂 + ms -> OpenJev sees 吗
      ['uims', '吗'],     // s <-> a: 是 + ms -> OpenJev sees 吗
      ['woyeuije', '呢'], // j <-> n: 我也是 + je -> OpenJev sees 呢
      ['keyioe', '了'],   // o <-> l: 可以 + oe -> OpenJev sees 了
      ['ngkjdsbs', '吧'], // s <-> a: 能看懂 + bs -> OpenJev sees 吧
    ];
    for (const [raw, expectedChar] of cases) {
      const segs = decoder.decodeClause([{ kind: 'word', raw }], { touchMode: true });
      const tail = segs[segs.length - 1];
      expect(tail.uncertain, `${raw} tail should be marked uncertain for OpenJev`).toBe(true);
      expect(tail.alternatives, `${raw} tail should include ${expectedChar}`).toContain(expectedChar);
    }

    // 2. Full AndroidVoidInputEngine + OpenJev System One E2E:
    //    Both `raw` ("可以ms") and `en` ("能看懂ms") AND standalone glued "你能看懂" + "ms"
    //    produce an OpenJev question containing "吗", and OpenJev cleanly patches it to "吗" (lang='zh')!
    for (const [typed, leftCtx, expectedResult] of [
      ['keyims', '', '可以吗'],
      ['ngkjdsms', '', '能看懂吗'],
      ['ms', '你能看懂', '吗'],
    ] as const) {
      const eng = new AndroidVoidInputEngine();
      eng.init(lexicon, null, { openjevEnabled: true });
      let snap = eng.onLetter(typed[0], leftCtx);
      for (let i = 1; i < typed.length; i++) {
        snap = eng.onLetter(typed[i], leftCtx);
      }
      expect(snap.needsRescore).toBe(true);
      const req = eng.buildOpenJevScoreRequest(leftCtx, 'Android');
      expect(req).not.toBeNull();
      const questions = req!.body.questions as Record<string, { options: string[]; prefix: string }>;
      const targetEntry = Object.entries(questions).find(
        ([, q]) => q.options.includes('ms') && q.options.includes('吗')
      );
      expect(targetEntry, `OpenJev request for ${typed} must include ms vs 吗`).toBeDefined();
      const [qid] = targetEntry!;
      const mockedResp = {
        answers: {
          [qid]: {
            answer: '吗',
            confidence: 0.96,
            probabilities: { '吗': 0.96, ms: 0.01 },
          },
        },
      };
      const patched = eng.applyOpenJevScoreResponse(req!.revision, mockedResp);
      expect(patched).not.toBeNull();
      expect(patched!.composingText).toBe(expectedResult);
    }

    // 3. Spatial border tap between 's' and 'a' (even a=-2.5!) -> 吗 already wins in Layer 1!
    for (const [raw, expected] of [
      ['uims', '是吗'],
      ['dvms', '对吗'],
      ['ngkjdsms', '能看懂吗'],
      ['keyims', '可以吗'],
    ] as const) {
      const sp = decodeClauseWithSpatialModel(
        decoder,
        lexicon,
        [{ kind: 'word', raw }],
        makeStreamWithBorderA(raw, -2.5),
        { touchMode: true }
      );
      expect(sp.segments.map((s) => s.text).join('')).toBe(expected);
      expect(sp.segments[sp.segments.length - 1].lang).toBe('zh');
    }

    // 4. Genuine English ms contexts MUST stay pure ms (NOT enriched with CJK or marked uncertain)!
    for (const [leftContext, preferEnglishAfterSpace] of [
      ['10', false],
      ['延迟 ', true],
      ['', false],
    ] as const) {
      const segs = decoder.decodeClause([{ kind: 'word', raw: 'ms' }], {
        touchMode: true,
        leftContext,
        preferEnglishAfterSpace,
      });
      expect(segs[0].text).toBe('ms');
      expect(segs[0].lang).toBe('en');
      expect(segs[0].alternatives).not.toContain('吗');
    }

    // 5. Phrase healing like "kjdsvems" -> "看懂这么" remains intact
    const phraseHealed = decoder.decodeClause([{ kind: 'word', raw: 'kjdsvems' }], { touchMode: true });
    expect(phraseHealed.map((s) => s.text).join('')).toBe('看懂这么');
  });

  it('[HIGH-1] prevents glued spatial slips after standalone EN words while preserving true glued repairs and finalized right-glue (v0.10.11)', () => {
    const decoder = new JointDecoder(lexicon, undefined, {
      touchMode: true,
      enableNeighborKeyCorrection: true,
    });

    // 1. Standalone EN leftContext + 1-key spatial slip on 2-key Chinese syllable MUST stay Chinese!
    const safeZhCases: Array<{
      left: string;
      tap: string;
      dist: TouchKeyDistribution[];
      expected: string;
      customLexicon?: LexiconData;
    }> = [
      {
        left: 'program',
        tap: 'ne',
        dist: [
          [{ key: 'n', logProb: 0 }, { key: 'm', logProb: -0.4 }],
          [{ key: 'e', logProb: 0 }],
        ],
        expected: '呢',
      },
      {
        left: 'since',
        tap: 'de',
        dist: [
          [{ key: 'd', logProb: 0 }, { key: 'r', logProb: -0.4 }],
          [{ key: 'e', logProb: 0 }],
        ],
        expected: '的',
      },
      {
        left: 'thin',
        tap: 'ge',
        dist: [
          [{ key: 'g', logProb: 0 }],
          [{ key: 'e', logProb: 0 }, { key: 's', logProb: -0.4 }],
        ],
        expected: '个',
      },
      {
        left: 'deadlock',
        tap: 'er',
        dist: [
          [{ key: 'e', logProb: 0 }],
          [{ key: 'r', logProb: 0 }, { key: 'd', logProb: -0.4 }],
        ],
        expected: '而',
        customLexicon: {
          ...lexicon,
          english: { ...lexicon.english, ed: ['ed', 5.0] },
        },
      },
    ];

    for (const tc of safeZhCases) {
      const dec = tc.customLexicon
        ? new JointDecoder(tc.customLexicon, undefined, {
            touchMode: true,
            enableNeighborKeyCorrection: true,
          })
        : decoder;
      const res = decodeClauseWithSpatialModel(
        dec,
        tc.customLexicon ?? lexicon,
        [{ kind: 'word', raw: tc.tap }],
        tc.dist,
        { leftContext: tc.left }
      );
      expect(res.segments.map((s) => s.text).join(''), `${tc.left}+${tc.tap}`).toBe(tc.expected);
      expect(res.segments[0]?.lang, `${tc.left}+${tc.tap}`).toBe('zh');
    }

    // 2. Genuine glued ASCII repairs (non-standalone left="fal" + "se"/"de") still win cleanly!
    const falSe = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'se' }],
      [
        [{ key: 's', logProb: -0.35 }, { key: 'd', logProb: -0.9 }],
        [{ key: 'e', logProb: -0.1 }],
      ],
      { leftContext: 'fal' }
    );
    expect(falSe.segments.map((s) => s.text).join('')).toBe('se');
    expect(falSe.segments[0]?.lang).toBe('en');

    const falDeToSe = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'de' }],
      [
        [{ key: 'd', logProb: -0.3 }, { key: 's', logProb: -0.5 }],
        [{ key: 'e', logProb: 0 }],
      ],
      { leftContext: 'fal' }
    );
    expect(falDeToSe.segments.map((s) => s.text).join('')).toBe('se');
    expect(falDeToSe.segments[0]?.lang).toBe('en');

    // 3. Finalized right-glue (`finalizeTrailing: true`) still repairs mid-word edits on Android!
    const exAmPle = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'an' }],
      [
        [{ key: 'a', logProb: 0 }],
        [{ key: 'n', logProb: -0.2 }, { key: 'm', logProb: -0.4 }],
      ],
      { leftContext: 'ex', trailingContext: 'ple', finalizeTrailing: true }
    );
    expect(exAmPle.segments.map((s) => s.text).join('')).toBe('am');
    expect(exAmPle.segments[0]?.lang).toBe('en');

    const faLSe = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'l' }],
      [[{ key: 'l', logProb: -0.3 }, { key: 'k', logProb: -0.6 }]],
      { leftContext: 'fa', trailingContext: 'se', finalizeTrailing: true }
    );
    expect(faLSe.segments.map((s) => s.text).join('')).toBe('l');
    expect(faLSe.segments[0]?.lang).toBe('en');
  });

  it('preserves and recovers UserLexicon OOV English words under spatial touch ambiguity (tplink != 铁路宁)', () => {
    const userLex = new UserLexicon(undefined, 'xiaohe');
    userLex.recordSelection('tplink', 'tplink');
    userLex.recordSelection('goodtogo', 'goodtogo');
    userLex.recordSelection('gw', 'gw');
    const decoder = new JointDecoder(lexicon, userLex, { pinyinScheme: 'xiaohe', touchMode: true });

    const exactDist = (s: string, overrides: Record<number, TouchKeyDistribution> = {}): TouchKeyDistribution[] =>
      s.split('').map((key, idx) => overrides[idx] ?? [{ key, logProb: 0 }]);

    // 1. Direct tap on `tplink` with neighbor `u` probability must NOT be hijacked to `铁路宁` (`tplunk`)
    for (const uLp of [-0.05, -0.5, -2.0]) {
      const res = decodeClauseWithSpatialModel(
        decoder,
        lexicon,
        [{ kind: 'word', raw: 'tplink' }],
        exactDist('tplink', { 3: [{ key: 'i', logProb: 0 }, { key: 'u', logProb: uLp }] })
      );
      expect(res.segments.map((s) => s.text).join('')).toBe('tplink');
    }

    // 2. 1-key spatial slip `tplunk` (u=0, i=-0.5) recovers to `tplink` both standalone and glued to Chinese
    const slipped = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'tplunk' }],
      exactDist('tplunk', { 3: [{ key: 'u', logProb: 0 }, { key: 'i', logProb: -0.5 }] })
    );
    expect(slipped.segments.map((s) => s.text).join('')).toBe('tplink');

    const gluedSlipped = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'biruuotplunk' }],
      exactDist('biruuotplunk', { 9: [{ key: 'u', logProb: 0 }, { key: 'i', logProb: -0.5 }] })
    );
    expect(renderSegmentsWithSpans(gluedSlipped.segments).text).toBe('比如说 tplink');

    // 3. Learned compound OOV English word is not split by missing-space recovery
    const compound = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'goodtogo' }],
      exactDist('goodtogo')
    );
    expect(renderSegmentsWithSpans(compound.segments).text).toBe('goodtogo');

    // 4. Learned 2-letter legal Xiaohe code (`gw`) does not hijack adjacent Chinese tap (`ge` -> `个`)
    const geTap = decodeClauseWithSpatialModel(
      decoder,
      lexicon,
      [{ kind: 'word', raw: 'ge' }],
      exactDist('ge', { 1: [{ key: 'e', logProb: 0 }, { key: 'w', logProb: -0.5 }] })
    );
    expect(geTap.segments[0]?.lang).toBe('zh');
  });
});





// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import {
  applyPatchesToRequestInMemory,
  buildOpenJevJointPairRequest,
  buildOpenJevRequest,
  buildOpenJevSpanRequest,
  cleanOptionsForSlot,
  getOpenJevTargetSlots,
  getSlotBoundaryAsciiGlue,
  isSettledAiSegment,
  parseOpenJevJointPairResponse,
  parseOpenJevResponse,
  parseOpenJevResponseDetailed,
  parseOpenJevResponseWithConfirmations,
} from '../src/ai/openjev';
import { rescoreHeuristically } from '../src/ai/heuristic-rescorer';
import { SemanticRescorer, clearOpenJevHealthCache } from '../src/ai/rescorer';
import { handleRuntimeMessage } from '../src/background/service-worker';
import {
  VoidInputController,
  markSingleOptionSegmentsVerified,
} from '../src/content/controller';
import { resetStatisticalBigramScales, setStatisticalBigramScales } from '../src/core/bigram';
import { JointDecoder, renderSegmentsWithSpans, type ClauseToken } from '../src/core/decoder';
import {
  DEFAULT_SETTINGS,
  SENTENCE_STOP_RE,
  applyAiProbsToSegment,
  countSameSentenceTrailingChars,
  sortAlternativesByAiProbs,
} from '../src/shared/constants';
import type {
  AiSpanPrior,
  DecodedSegment,
  LexiconData,
  RescoreRequest,
  RescoreResponse,
  RescoreSegmentInput,
} from '../src/shared/types';

const lexicon = lexiconJson as unknown as LexiconData;

// Shallow lexicon variant with pre-v0.9.14 复制/调试 weights so synthetic Pass-1 re-segmentation
// plumbing tests (`直接颠覆纸条是` -> `直接点复制调试`) continue exercising the full Pass-1 -> Pass-2 pipeline.
const legacyCollapseLexicon: LexiconData = {
  ...lexicon,
  phrases: {
    ...lexicon.phrases,
    fuvi: (lexicon.phrases.fuvi ?? []).map(([w, s]) => [w, w === '复制' ? 7.0 : s] as [string, number]),
    tnui: (lexicon.phrases.tnui ?? []).map(([w, s]) => [w, w === '调试' ? 6.9 : s] as [string, number]),
    diyige: [],
  },
};

async function withNoStatBigrams<T>(fn: () => Promise<T>): Promise<T> {
  setStatisticalBigramScales({
    wordExact: 0,
    wordTail: 0,
    wordHead: 0,
    charPmi1x1: 0,
    charPmiBoundary: 0,
    charNegPmi: 0,
    bos: 0,
  });
  try {
    return await fn();
  } finally {
    resetStatisticalBigramScales();
  }
}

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

function fireKey(target: HTMLElement, key: string, opts: Partial<KeyboardEventInit> = {}): KeyboardEvent {
  const ev = new KeyboardEvent('keydown', {
    key,
    bubbles: true,
    cancelable: true,
    ...opts,
  });
  target.dispatchEvent(ev);
  target.dispatchEvent(
    new KeyboardEvent('keyup', {
      key,
      bubbles: true,
      cancelable: true,
      ...opts,
    })
  );
  return ev;
}

function typeString(target: HTMLElement, keys: string): void {
  for (const ch of keys) {
    fireKey(target, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
  }
}

async function waitFor(predicate: () => boolean, maxAttempts = 40, stepMs = 15): Promise<void> {
  for (let i = 0; i < maxAttempts; i++) {
    if (predicate()) return;
    await new Promise((r) => setTimeout(r, stepMs));
  }
}

function makeReq(
  segments: RescoreRequest['segments'],
  overrides: Partial<RescoreRequest> = {}
): RescoreRequest {
  return {
    requestId: 'req-test',
    pageSummary: '',
    domainKind: 'generic',
    leftContext: '',
    segments,
    settings: {
      aiBackend: 'openjev',
      openjevUrl: 'http://127.0.0.1:8765',
      openjevModel: 'openjev-local',
      openjevMinConfidence: 0.55,
      ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
      ollamaModel: DEFAULT_SETTINGS.ollamaModel,
    },
    ...overrides,
  };
}

describe('OpenJev confirmations, settled-slot skipping, and oscillation hysteresis', () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    clearOpenJevHealthCache();
    vi.restoreAllMocks();
  });

  it('emits RescoreConfirmation when chosen === seg.text and propagates through SemanticRescorer & service-worker', async () => {
    const req = makeReq([
      {
        id: 'seg-0',
        raw: 'womf',
        text: '我们',
        alternatives: ['我们', '沃们'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
      },
      {
        id: 'seg-1',
        raw: 'code',
        text: '错的',
        alternatives: ['错的', 'code', '措辞'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      },
      {
        id: 'seg-2',
        raw: 'ui',
        text: '是',
        alternatives: ['是', 'UI'],
        uncertain: true,
        userLocked: true, // locked -> must NOT confirm or patch
        lang: 'zh',
      },
    ]);

    const detailed = parseOpenJevResponseWithConfirmations(
      {
        answers: {
          'seg-0': { type: 'choice', answer: '我们', confidence: 0.94, probabilities: { 我们: 0.94, 沃们: 0.06 } },
          'seg-1': { type: 'choice', answer: 'code', confidence: 0.89, probabilities: { 错的: 0.09, code: 0.89 } },
          'seg-2': { type: 'choice', answer: '是', confidence: 0.99 },
        },
      },
      req,
      0.55
    );
    expect(detailed).not.toBeNull();
    expect(detailed!.patches).toEqual([
      {
        segmentId: 'seg-1',
        newText: 'code',
        reason: 'openjev-direct-readout',
        confidence: 0.89,
        probabilities: { code: 0.89, 错的: 0.09 },
      },
    ]);
    expect(detailed!.confirmations).toEqual([
      {
        segmentId: 'seg-0',
        text: '我们',
        confidence: 0.94,
        probabilities: { 我们: 0.94, 沃们: 0.06 },
      },
    ]);

    // Propagates through SemanticRescorer and service-worker RESCORE_CLAUSE
    globalThis.fetch = vi.fn(async () => ({
      ok: true,
      json: async () => ({
        answers: {
          'seg-0': { type: 'choice', answer: '我们', confidence: 0.94 },
          'seg-1': { type: 'choice', answer: 'code', confidence: 0.89 },
        },
      }),
    })) as unknown as typeof fetch;

    const rescorer = new SemanticRescorer();
    const res = await rescorer.rescore(req);
    expect(res.confirmations).toEqual([{ segmentId: 'seg-0', text: '我们', confidence: 0.94 }]);

    const swRes = await handleRuntimeMessage({ type: 'RESCORE_CLAUSE', payload: req });
    expect(swRes).toMatchObject({
      backendUsed: 'openjev',
      patches: [{ segmentId: 'seg-1', newText: 'code' }],
      confirmations: [{ segmentId: 'seg-0', text: '我们', confidence: 0.94 }],
    });
  });

  it('skips settled AI segments in getOpenJevTargetSlots while keeping revisable AI segments eligible', () => {
    const req = makeReq([
      {
        id: 'seg-0',
        raw: 'womf',
        text: '我们',
        alternatives: ['我们', '沃们'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.95,
        aiHadRightContext: true, // settled!
      },
      {
        id: 'seg-1',
        raw: 'code',
        text: '错的',
        alternatives: ['错的', 'code'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.72, // < 0.85 -> revisable!
        aiHadRightContext: true,
      },
      {
        id: 'seg-2',
        raw: 'ys',
        text: '用',
        alternatives: ['用', '永'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.91,
        aiHadRightContext: false, // lacked right context previously -> revisable!
      },
      {
        id: 'seg-3',
        raw: 'bug',
        text: 'bug',
        alternatives: ['bug'],
        uncertain: false,
        userLocked: false,
        lang: 'en',
      },
    ]);

    expect(isSettledAiSegment(req.segments[0], 0, req.segments.length)).toBe(true);
    expect(isSettledAiSegment(req.segments[1], 1, req.segments.length)).toBe(false);
    expect(isSettledAiSegment(req.segments[2], 2, req.segments.length)).toBe(false);
    // Tail segment at index === length - 1 is never settled even if metadata claimed hadRightContext
    expect(
      isSettledAiSegment({ ...req.segments[0] }, req.segments.length - 1, req.segments.length)
    ).toBe(false);

    const slots = getOpenJevTargetSlots(req, true);
    expect(slots.map((s) => s.seg.id)).toEqual(['seg-1', 'seg-2']);
    const payload = buildOpenJevRequest(req, 'openjev-local', true);
    expect(Object.keys(payload!.questions)).toEqual(['seg-1', 'seg-2']);
  });

  it('enforces oscillation hysteresis on Pass-2-verified segments while allowing clean flips on new right context', () => {
    // Case A: Already verified WITH right context (conf=0.72) -> reject borderline rival (0.62 or 0.79)
    const reqWithRight = makeReq([
      {
        id: 'seg-0',
        raw: 'code',
        text: '错的',
        alternatives: ['错的', 'code'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.72,
        aiHadRightContext: true,
      },
      { id: 'seg-1', raw: 'yz', text: '有', alternatives: ['有'], uncertain: false, userLocked: false, lang: 'zh' },
    ]);

    // Below 0.65 floor even with strong relative win -> rejected
    expect(
      parseOpenJevResponse(
        { answers: { 'seg-0': { answer: 'code', confidence: 0.62, probabilities: { 错的: 0.10, code: 0.62 } } } },
        reqWithRight,
        0.55
      )
    ).toEqual([]);

    // Below aiConfidence + 0.12 (0.72 + 0.12 = 0.84) -> rejected (prevents ping-pong)
    expect(
      parseOpenJevResponse(
        { answers: { 'seg-0': { answer: 'code', confidence: 0.80, probabilities: { 错的: 0.20, code: 0.80 } } } },
        reqWithRight,
        0.55
      )
    ).toEqual([]);

    // Strong margin >= 0.84 -> allowed
    expect(
      parseOpenJevResponse(
        { answers: { 'seg-0': { answer: 'code', confidence: 0.88, probabilities: { 错的: 0.12, code: 0.88 } } } },
        reqWithRight,
        0.55
      )
    ).toEqual([
      {
        segmentId: 'seg-0',
        newText: 'code',
        reason: 'openjev-direct-readout',
        confidence: 0.88,
        probabilities: { code: 0.88, 错的: 0.12 },
      },
    ]);

    // Case B: Previously verified WITHOUT right context (conf=0.80, hadRightContext=false) ->
    // new right context arrives -> clean flip allowed at >= max(minConf, 0.65) without needing +0.12!
    const reqNewRight = makeReq([
      {
        id: 'seg-0',
        raw: 'code',
        text: '错的',
        alternatives: ['错的', 'code'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.80,
        aiHadRightContext: false,
      },
      { id: 'seg-1', raw: 'bug', text: 'bug', alternatives: ['bug'], uncertain: false, userLocked: false, lang: 'en' },
    ]);
    expect(
      parseOpenJevResponse(
        { answers: { 'seg-0': { answer: 'code', confidence: 0.84, probabilities: { 错的: 0.16, code: 0.84 } } } },
        reqNewRight,
        0.55
      )
    ).toEqual([
      {
        segmentId: 'seg-0',
        newText: 'code',
        reason: 'openjev-direct-readout',
        confidence: 0.84,
        probabilities: { code: 0.84, 错的: 0.16 },
      },
    ]);

    // Medium #9: overwhelming 0.95 flip is allowed on revisable slots with aiConfidence=0.84 (threshold capped at 0.90)
    const reqNearSettled = makeReq([
      {
        id: 'seg-0',
        raw: 'code',
        text: '错的',
        alternatives: ['错的', 'code'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.84,
        aiHadRightContext: true,
      },
      { id: 'seg-1', raw: 'bug', text: 'bug', alternatives: ['bug'], uncertain: false, userLocked: false, lang: 'en' },
    ]);
    expect(
      parseOpenJevResponse(
        { answers: { 'seg-0': { answer: 'code', confidence: 0.88, probabilities: { 错的: 0.12, code: 0.88 } } } },
        reqNearSettled,
        0.55
      )
    ).toEqual([]);
    expect(
      parseOpenJevResponse(
        { answers: { 'seg-0': { answer: 'code', confidence: 0.95, probabilities: { 错的: 0.05, code: 0.95 } } } },
        reqNearSettled,
        0.55
      )
    ).toEqual([
      {
        segmentId: 'seg-0',
        newText: 'code',
        reason: 'openjev-direct-readout',
        confidence: 0.95,
        probabilities: { code: 0.95, 错的: 0.05 },
      },
    ]);
  });
});

describe('Constrained Layer-1 decoding, English word-growth escape hatch, and tail-flexible spans', () => {
  const decoder = new JointDecoder(lexicon);

  it('enforces whole-word and intra-word DP priors while preserving alternatives and stamping AI metadata', () => {
    const priors: AiSpanPrior[] = [
      {
        start: 0,
        end: 4,
        raw: 'vege',
        text: '这个',
        lang: 'zh',
        confidence: 0.96,
        pass2Verified: true,
        hadRightContext: true,
      },
      {
        start: 4,
        end: 8,
        raw: 'code',
        text: 'code',
        lang: 'en',
        confidence: 0.92,
        pass2Verified: true,
        hadRightContext: true,
      },
    ];

    const segs = decoder.decodeClause(tokenize('vegecodeyzhfdo'), { spanPriors: priors });
    expect(renderSegmentsWithSpans(segs, true).text).toBe('这个 code 有很多');
    expect(segs[0]).toMatchObject({
      raw: 'vege',
      text: '这个',
      lang: 'zh',
      userLocked: false,
      patched: true,
      aiResolved: true,
      aiConfidence: 0.96,
      aiPass2Verified: true,
      aiHadRightContext: true,
      uncertain: false,
    });
    expect(segs[1]).toMatchObject({
      raw: 'code',
      text: 'code',
      lang: 'en',
      userLocked: false,
      patched: true,
      aiResolved: true,
      aiConfidence: 0.92,
      aiPass2Verified: true,
      aiHadRightContext: true,
      uncertain: false,
    });
    expect(segs[1].alternatives).toContain('错的');

    // Also validates mixed stream with uppercase English boundary (vegecodeReact)
    const mixedEnSegs = decoder.decodeClause(tokenize('vegecodeReact'), { spanPriors: priors });
    expect(renderSegmentsWithSpans(mixedEnSegs, true).text).toBe('这个 codeReact');
    expect(mixedEnSegs[1]).toMatchObject({ raw: 'code', text: 'code', lang: 'en', aiResolved: true });

    // High #3: mid-stream confirmed Chinese prior stays intact before capitalized English word (vegeuiReact)
    const uiZhPriors: AiSpanPrior[] = [
      { start: 0, end: 4, raw: 'vege', text: '这个', lang: 'zh', confidence: 0.95, pass2Verified: true },
      { start: 4, end: 6, raw: 'ui', text: '是', lang: 'zh', confidence: 0.95, pass2Verified: true },
    ];
    const uiReactSegs = decoder.decodeClause(tokenize('vegeuiReact'), { spanPriors: uiZhPriors });
    expect(renderSegmentsWithSpans(uiReactSegs, true).text).toBe('这个是 React');
    expect(uiReactSegs[1]).toMatchObject({ raw: 'ui', text: '是', lang: 'zh', aiResolved: true });

    // High #4: 2-letter English prior stays pinned on 1st following Chinese keystroke (len === 3)
    const uiEnPrior: AiSpanPrior[] = [
      { start: 0, end: 2, raw: 'ui', text: 'UI', lang: 'en', confidence: 0.93, pass2Verified: true },
    ];
    const uiwSegs = decoder.decodeClause(tokenize('uiw'), { spanPriors: uiEnPrior });
    expect(uiwSegs.map((s) => ({ text: s.text, lang: s.lang }))).toEqual([
      { text: 'UI', lang: 'en' },
      { text: 'w', lang: 'raw' },
    ]);
    const uiwoSegs = decoder.decodeClause(tokenize('uiwo'), { spanPriors: uiEnPrior });
    expect(renderSegmentsWithSpans(uiwoSegs, true).text).toBe('UI 我');

    // High #6: pinned English non-homograph preserves Chinese alternatives & pinned 4-key zh keeps compositional pairs
    const vegeHomePriors: AiSpanPrior[] = [
      { start: 0, end: 4, raw: 'vege', text: '这个', lang: 'zh', confidence: 0.95, pass2Verified: true },
      { start: 4, end: 8, raw: 'home', text: 'home', lang: 'en', confidence: 0.92, pass2Verified: true },
    ];
    const vegeHomeSegs = decoder.decodeClause(tokenize('vegehome'), { spanPriors: vegeHomePriors });
    expect(renderSegmentsWithSpans(vegeHomeSegs, true).text).toBe('这个 home');
    expect(vegeHomeSegs[1].alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(true);

    const vegeCasePriors: AiSpanPrior[] = [
      { start: 0, end: 4, raw: 'vege', text: '这个', lang: 'zh', confidence: 0.95, pass2Verified: true },
      { start: 4, end: 8, raw: 'case', text: 'case', lang: 'en', confidence: 0.92, pass2Verified: true },
    ];
    const vegeCaseSegs = decoder.decodeClause(tokenize('vegecase'), { spanPriors: vegeCasePriors });
    expect(renderSegmentsWithSpans(vegeCaseSegs, true).text).toBe('这个 case');
    expect(vegeCaseSegs[1].alternatives.some((a) => /[\u4e00-\u9fff]/.test(a))).toBe(true);

    const viiuReactPriors: AiSpanPrior[] = [
      { start: 0, end: 4, raw: 'viiu', text: '指出', lang: 'zh', confidence: 0.8, pass2Verified: true },
    ];
    const viiuReactSegs = decoder.decodeClause(tokenize('viiuReact'), { spanPriors: viiuReactPriors });
    expect(viiuReactSegs[0].alternatives).toContain('直出');

    // Also validates Pass-1 unverified prior keeps uncertain: true and pins non-dictionary split
    const pass1Priors: AiSpanPrior[] = [
      { start: 4, end: 6, raw: 'dm', text: '点', lang: 'zh', confidence: 0.9, pass2Verified: false, hadRightContext: true },
      { start: 6, end: 10, raw: 'fuvi', text: '复制', lang: 'zh', confidence: 0.9, pass2Verified: false, hadRightContext: true },
      { start: 10, end: 14, raw: 'tnui', text: '调试', lang: 'zh', confidence: 0.9, pass2Verified: false, hadRightContext: false },
    ];
    const pass1Segs = decoder.decodeClause(tokenize('vijpdmfuvitnui'), { spanPriors: pass1Priors });
    expect(pass1Segs.map((s) => s.text)).toEqual(['直接', '点', '复制', '调试']);
    expect(pass1Segs[1].aiPass2Verified).toBe(false);
    expect(pass1Segs[1].uncertain).toBe(true);

    // Mismatched raw priors are safely ignored
    const badPriors: AiSpanPrior[] = [
      { start: 0, end: 4, raw: 'xxxx', text: '错的', lang: 'zh', confidence: 0.99, pass2Verified: true },
    ];
    const normal = decoder.decodeClause(tokenize('womf'), { spanPriors: badPriors });
    expect(normal.map((s) => s.text).join('')).toBe('我们');
  });

  it('bypasses tail priors on English word growth (go -> good, code -> codes, name -> named) while keeping codewomf intact', () => {
    const goPrior: AiSpanPrior[] = [
      { start: 0, end: 2, raw: 'go', text: '过', lang: 'zh', confidence: 0.85, pass2Verified: true },
    ];
    expect(renderSegmentsWithSpans(decoder.decodeClause(tokenize('good'), { spanPriors: goPrior })).text).toBe(
      'good'
    );

    const namePrior: AiSpanPrior[] = [
      { start: 0, end: 4, raw: 'name', text: '那么', lang: 'zh', confidence: 0.88, pass2Verified: true },
    ];
    expect(renderSegmentsWithSpans(decoder.decodeClause(tokenize('named'), { spanPriors: namePrior })).text).toBe(
      'named'
    );

    const codeEnPrior: AiSpanPrior[] = [
      { start: 0, end: 4, raw: 'code', text: 'code', lang: 'en', confidence: 0.9, pass2Verified: true },
    ];
    expect(renderSegmentsWithSpans(decoder.decodeClause(tokenize('codes'), { spanPriors: codeEnPrior })).text).toBe(
      'codes'
    );
    expect(renderSegmentsWithSpans(decoder.decodeClause(tokenize('codewomf'), { spanPriors: codeEnPrior })).text).toBe(
      'code 我们'
    );

    const codeZhPrior: AiSpanPrior[] = [
      { start: 0, end: 4, raw: 'code', text: '错的', lang: 'zh', confidence: 0.88, pass2Verified: true },
    ];
    expect(renderSegmentsWithSpans(decoder.decodeClause(tokenize('codewomf'), { spanPriors: codeZhPrior })).text).toBe(
      '错的我们'
    );

    expect(renderSegmentsWithSpans(decoder.decodeClause(tokenize('goHome'), { spanPriors: goPrior })).text).toBe(
      'goHome'
    );
  });

  it('skips settled prefix segments in buildChineseSpanCandidates while keeping adjacent tail-boundary segments eligible', () => {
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

    const segments: DecodedSegment[] = [
      makeSeg(0, 'jbtm', '今天', { aiPass2Verified: true, aiConfidence: 0.96, aiHadRightContext: true }),
      makeSeg(1, 'womf', '我们', { aiPass2Verified: true, aiConfidence: 0.95, aiHadRightContext: true }),
      makeSeg(2, 'vijp', '直接', { aiPass2Verified: true, aiConfidence: 0.94, aiHadRightContext: true }),
      makeSeg(3, 'dmfu', '颠覆', { uncertain: true }),
      makeSeg(4, 'vitn', '纸条', { uncertain: true }),
      makeSeg(5, 'ui', '是', { uncertain: false }),
    ];

    const spans = decoder.buildChineseSpanCandidates(segments);
    expect(spans.length).toBeGreaterThan(0);
    // Settled prefix seg-0 ('今天') strictly left of active tail MUST NOT appear in any span
    expect(spans.every((sp) => sp.startSegIndex >= 1)).toBe(true);
    // And no span may consist solely of settled segments
    for (const sp of spans) {
      let hasNonSettled = false;
      for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
        if (!isSettledAiSegment(segments[k], k, segments.length)) {
          hasNonSettled = true;
        }
      }
      expect(hasNonSettled).toBe(true);
    }

    // All-settled + userLocked clause produces 0 span candidates
    const allDone: DecodedSegment[] = [
      makeSeg(0, 'jbtm', '今天', { aiPass2Verified: true, aiConfidence: 0.95, aiHadRightContext: true }),
      makeSeg(1, 'womf', '我们', { userLocked: true }),
    ];
    expect(decoder.buildChineseSpanCandidates(allDone)).toEqual([]);

    // Medium #7: 1-alt English word at index 0 must NOT defeat settled-prefix skipping,
    // and verified tail without new right context emits 0 spans on commit.
    const withLeadingEn: DecodedSegment[] = [
      makeSeg(0, 'React', 'React', { lang: 'en', alternatives: ['React'] }),
      makeSeg(1, 'jbtm', '今天', { aiPass2Verified: true, aiConfidence: 0.96, aiHadRightContext: true }),
      makeSeg(2, 'womf', '我们', { aiPass2Verified: true, aiConfidence: 0.95, aiHadRightContext: true }),
      makeSeg(3, 'vijp', '直接', { aiPass2Verified: true, aiConfidence: 0.94, aiHadRightContext: true }),
      makeSeg(4, 'dmfu', '颠覆', { uncertain: true }),
      makeSeg(5, 'vitn', '纸条', { uncertain: true }),
    ];
    const spansAfterEn = decoder.buildChineseSpanCandidates(withLeadingEn);
    expect(spansAfterEn.length).toBeGreaterThan(0);
    expect(spansAfterEn.every((sp) => sp.startSegIndex >= 2)).toBe(true);

    const verifiedPairTail: DecodedSegment[] = [
      makeSeg(0, 'jbtm', '今天', { aiPass2Verified: true, aiConfidence: 0.96, aiHadRightContext: true }),
      makeSeg(1, 'womf', '我们', { aiPass2Verified: true, aiConfidence: 0.96, aiHadRightContext: false }),
    ];
    expect(decoder.buildChineseSpanCandidates(verifiedPairTail)).toEqual([]);
  });
});

describe('VoidInputController persistent multi-round OpenJev feedback integration', () => {
  let controller: VoidInputController;

  beforeEach(() => {
    document.body.innerHTML = `
      <input id="single-input" type="text" />
      <div id="rich-ed" contenteditable="true"></div>
    `;
  });

  afterEach(() => {
    controller?.destroy();
    document.body.innerHTML = '';
    vi.restoreAllMocks();
  });

  it('Scenario 1 & 6: persists Pass-2 patch across subsequent keystrokes without DOM revert and never learns into UserLexicon', async () => {
    const reqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        reqs.push(req);
        const codeSeg = req.segments.find((s) => s.raw === 'code');
        if (codeSeg && codeSeg.text !== 'code') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.93 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type "vegecode" -> Layer 1 initially produces "这个错的"
    typeString(input, 'vegecode');
    expect(input.value).toBe('这个错的');

    await waitFor(() => input.value === '这个 code');
    expect(input.value).toBe('这个 code');

    // Subsequent keystrokes MUST NOT revert "code" back to "错的" on ANY single keystroke!
    const observedDomValues: string[] = [];
    for (const ch of 'womf') {
      fireKey(input, ch);
      observedDomValues.push(input.value);
    }
    for (const val of observedDomValues) {
      expect(val.startsWith('这个 code')).toBe(true);
      expect(val).not.toContain('错的');
    }
    expect(input.value).toBe('这个 code 我们');

    // Guardrail: UserLexicon MUST NEVER learn from AI overrides
    controller.flushPendingLearnings(true);
    expect(Object.keys(controller.getDecoder().getUserLexicon().exportData().unigrams)).toEqual([]);
  });

  it('Scenario 2: persists Pass-1 span patch across subsequent keystrokes and still allows Pass-2 homophone polish', () =>
    withNoStatBigrams(async () => {
      const reqs: RescoreRequest[] = [];
      controller = new VoidInputController({
        doc: document,
        lexicon: legacyCollapseLexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          reqs.push(req);
          if (!req.skipSpanResegment && req.spanCandidates?.length) {
            const sp = req.spanCandidates.find((s) => s.alternatives.includes('点复制调试'));
            if (sp) {
              return {
                requestId: req.requestId,
                backendUsed: 'openjev',
                latencyMs: 5,
                patches: [],
                spanPatches: [
                  {
                    spanId: sp.spanId,
                    startSegIndex: sp.startSegIndex,
                    endSegIndex: sp.endSegIndex,
                    newText: '点复制调试',
                    newSegments: sp.alternativeSegments?.['点复制调试'],
                    confidence: 0.91,
                  },
                ],
              };
            }
          }
          // Pass 2 polishes '点' -> '电' (demonstrating Pass 1 remains Pass-2 revisable!)
          const dmSeg = req.segments.find((s) => s.raw === 'dm' && s.text === '点');
          if (dmSeg && dmSeg.alternatives.includes('电')) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              patches: [{ segmentId: dmSeg.id, newText: '电', confidence: 0.89 }],
            };
          }
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        },
      });
      await controller.init();

      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(input, 'vijpdmfuvitnui');
      expect(input.value).toBe('直接颠覆纸条是');

      // Wait for Pass 1 then Pass 2
      await waitFor(() => input.value === '直接电复制调试');
      expect(input.value).toBe('直接电复制调试');

      // Continue typing without space -> Pass-1 boundaries & Pass-2 polish stay intact!
      typeString(input, 'womf');
      expect(input.value).toBe('直接电复制调试我们');
    }));

  it('Scenario 3: Round-2 OpenJev sees Round-1 corrected text, triggers 1 bounded follow-up on neighbor patch, un-freezes settled slots when right context grows, and skips stagnant slots on commit', async () => {
    const mockMap = new Map<string, unknown>();
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    const origCSS = (globalThis as unknown as { CSS?: unknown }).CSS;
    const origHighlight = (globalThis as unknown as { Highlight?: unknown }).Highlight;
    (globalThis as unknown as { CSS: unknown }).CSS = { highlights: mockMap };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    try {
      const payloads: Array<{ req: RescoreRequest; oj: ReturnType<typeof buildOpenJevRequest> }> = [];
      let round = 0;

      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          round++;
          const ojReq = buildOpenJevRequest(req, 'openjev-local', true);
          payloads.push({ req, oj: ojReq });
          if (round === 1) {
            // Round 1: confirm '我们' (seg-0) at settled (<0.90) confidence, patch '错的' -> 'code' (seg-1)
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              patches: [{ segmentId: 'seg-1', newText: 'code', confidence: 0.93 }],
              confirmations: [{ segmentId: 'seg-0', text: '我们', confidence: 0.87 }],
            };
          }
          // Subsequent rounds: confirm everything evaluated (DOM text must NOT be rewritten!)
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: Object.keys(ojReq?.questions ?? {}).map((id) => {
              const s = req.segments.find((seg) => seg.id === id)!;
              return { segmentId: id, text: s.text, confidence: 0.94 };
            }),
          };
        },
      });
      await controller.init();

      const ce = document.getElementById('rich-ed') as HTMLDivElement;
      ce.focus();
      ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Round 1: "womfcode" -> Layer 1 "我们错的", 'code' is uncertain -> highlight present
      typeString(ce, 'womfcode');
      expect(ce.textContent).toBe('我们错的');
      expect(mockMap.has('voidinput-uncertain')).toBe(true);

      // Because Round 1 patched seg-1 ('错的' -> 'code'), controller also runs 1 bounded Pass-2
      // neighbor follow-up (skipSpanResegment: true) so seg-0 sees 'code' instead of '错的'.
      await waitFor(
        () =>
          ce.textContent === '我们 code' &&
          round >= 2 &&
          Boolean(controller.getActiveClause()?.segments[0]?.aiPass2Verified)
      );
      expect(ce.textContent).toBe('我们 code');
      expect(payloads[1]!.req.skipSpanResegment).toBe(true);
      expect(payloads[1]!.oj!.questions['seg-1']?.current).toBe('code');
      expect(payloads[1]!.oj!.questions['seg-0']?.suffix).toBe(' code');
      // Unanchored bilingual homograph ('code') without right context keeps uncertain CSS.highlights
      // until trailing context arrives, without adding any <span>!
      expect(mockMap.has('voidinput-uncertain')).toBe(true);
      expect(controller.getActiveClause()!.segments[1].uncertain).toBe(true);
      expect(ce.querySelectorAll('span').length).toBe(0);
      expect(controller.getActiveClause()!.segments[0].aiRightContextLen).toBe(4);

      // Wait briefly to confirm follow-up is strictly bounded to 1 round (does NOT loop)
      await new Promise((r) => setTimeout(r, 35));
      expect(round).toBe(2);

      // Round 3: type "yzhfdo" -> right context of seg-0 grows 4 -> 7, and seg-1 grows 0 -> 3!
      // isSettledAiSegment un-freezes seg-0 so OpenJev re-evaluates it alongside seg-1 ('code') & new tail.
      typeString(ce, 'yzhfdo');
      await waitFor(() => round >= 3 && Boolean(controller.getActiveClause()?.segments[4]?.aiPass2Verified));
      expect(ce.textContent).toBe('我们 code 有很多');

      const r3Payload = payloads[2]!.oj!;
      expect(r3Payload.questions['seg-0']).toBeDefined();
      expect(r3Payload.questions['seg-1']?.current).toBe('code');
      expect(r3Payload.questions['seg-2']?.prefix).toContain('我们 code');
      const segsAfterR3 = controller.getActiveClause()!.segments;
      expect(segsAfterR3[0].aiRightContextLen).toBe(7);
      expect(segsAfterR3[1].aiPass2Verified).toBe(true);
      expect(segsAfterR3[1].aiHadRightContext).toBe(true);
      expect(segsAfterR3[1].aiRightContextLen).toBe(3);
      expect(segsAfterR3[1].uncertain).toBe(false);
      expect(mockMap.has('voidinput-uncertain')).toBe(false);

      // With NO new right context typed, seg-0..4 are all settled -> Enter commit skips redundant OpenJev calls!
      const callsBefore = payloads.length;
      fireKey(ce, 'Enter');
      await new Promise((r) => setTimeout(r, 40));
      expect(payloads.length).toBe(callsBefore);
    } finally {
      (globalThis as unknown as { CSS?: unknown }).CSS = origCSS;
      (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
    }
  });

  it('Scenario 4: keeps Round-1 low-confidence/no-right-context choice stable during typing, then flips bidirectionally on strong new right context', async () => {
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        const codeSeg = req.segments.find((s) => s.raw === 'code');
        if (!codeSeg) {
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        }
        const hasReactRight = req.segments.some((s) => s.raw === 'React');
        if (!hasReactRight) {
          // Round 1: confirm '错的' with moderate confidence (0.72) and no right context
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: [{ segmentId: codeSeg.id, text: '错的', confidence: 0.72 }],
          };
        }
        // Round 2: new right context 'React' arrives -> flip '错的' -> 'code' with 0.95 confidence!
        if (codeSeg.text !== 'code') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.95 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'vegecode');
    expect(input.value).toBe('这个错的');
    await waitFor(() => controller.getActiveClause()?.segments[1]?.aiPass2Verified === true);

    // While typing "Reac", Round-1 choice "错的" stays stable
    typeString(input, 'Reac');
    expect(input.value).toBe('这个错的 Reac');

    // Complete "React" -> Layer 1 MUST keep "错的" stable before Round 2 OpenJev evaluates it with "React"
    typeString(input, 't');
    expect(input.value).toBe('这个错的 React');
    await waitFor(() => input.value === '这个 codeReact');
    expect(input.value).toBe('这个 codeReact');

    // Continuous unspaced Chinese right context ("vegecode" -> "ce" -> "ui") also flips bidirectionally
    // while keeping Round-1 "错的" stable mid-stream and honoring manual userLocked!
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);

    let mode: 'zh' | 'en' = 'zh';
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        const codeSeg = req.segments.find((s) => s.raw === 'code');
        if (!codeSeg) return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        if (mode === 'zh' && !req.segments.some((s) => s.raw === 'ceui')) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: [{ segmentId: codeSeg.id, text: '错的', confidence: 0.7 }],
          };
        }
        mode = 'en';
        if (codeSeg.text !== 'code') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.94 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();
    const input2 = document.getElementById('single-input') as HTMLInputElement;
    input2.focus();
    input2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input2, 'vegecode');
    await waitFor(() => controller.getActiveClause()?.segments[1]?.aiPass2Verified === true);
    typeString(input2, 'ce');
    expect(input2.value).toBe('这个错的策');
    typeString(input2, 'ui');
    await waitFor(() => input2.value === '这个 code 测试');
    expect(input2.value).toBe('这个 code 测试');
  });

  it('Scenario 5: Backspace into a patched segment invalidates only that override while preserving earlier overrides', async () => {
    let allowPatch = true;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        if (!allowPatch) {
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        }
        const patches = [];
        const confirmations = [];
        for (const s of req.segments) {
          if (s.raw === 'name') {
            if (s.text !== '那么') {
              patches.push({ segmentId: s.id, newText: '那么', confidence: 0.95 });
            } else {
              confirmations.push({ segmentId: s.id, text: '那么', confidence: 0.95 });
            }
          } else if (s.raw === 'code' && s.text !== 'code') {
            patches.push({ segmentId: s.id, newText: 'code', confidence: 0.94 });
          }
        }
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches,
          confirmations,
        };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'namecode');
    await waitFor(() => input.value === '那么 code');
    expect(input.value).toBe('那么 code');

    // Disable further AI patches so only persistent aiOverrides guard "那么"
    allowPatch = false;

    // Backspace into "code" (deletes 'e') -> "那么cod" -> invalidates 'code' override, keeps '那么'!
    fireKey(input, 'Backspace');
    expect(controller.getActiveClause()!.aiOverrides.map((o) => o.raw)).toEqual(['name']);
    expect(input.value.startsWith('那么')).toBe(true);
    expect(controller.getActiveClause()!.aiOverrides[0].hadRightContext).toBe(true);

    // Delete rest of "co" -> 2nd Backspace deletes 'd' -> '那么错', 3rd deletes 2-char syllable 'co' -> '那么'!
    // Since 'name' right context disappeared, hadRightContext clears while override remains intact!
    fireKey(input, 'Backspace');
    fireKey(input, 'Backspace');
    expect(input.value).toBe('那么');
    expect(controller.getActiveClause()!.aiOverrides.map((o) => o.raw)).toEqual(['name']);
    expect(controller.getActiveClause()!.aiOverrides[0].hadRightContext).toBe(false);

    // 4th Backspace cuts into 'name' -> invalidates 'name' override too!
    fireKey(input, 'Backspace');
    expect(input.value).toBe('那');
    expect(controller.getActiveClause()!.aiOverrides).toEqual([]);
  });

  it('Scenario 6 (controller): English word growth (go -> good, code -> codes) evicts stale tail override naturally', async () => {
    let allowPatch = true;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        if (!allowPatch) {
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        }
        const patches = [];
        for (const s of req.segments) {
          if (s.raw === 'go' && s.text !== '过') {
            patches.push({ segmentId: s.id, newText: '过', confidence: 0.9 });
          } else if (s.raw === 'code' && s.text !== 'code') {
            patches.push({ segmentId: s.id, newText: 'code', confidence: 0.92 });
          }
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. "go" patched to "过", then user keeps typing "od" -> "good" (evicts stale "go" override!)
    typeString(input, 'go');
    await waitFor(() => input.value === '过');
    expect(controller.getActiveClause()!.aiOverrides.length).toBe(1);

    allowPatch = false;
    typeString(input, 'od');
    expect(input.value).toBe('good');
    expect(controller.getActiveClause()!.aiOverrides).toEqual([]);

    // Commit and test "code" -> "codes"
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    allowPatch = true;

    typeString(input, 'code');
    await waitFor(() => controller.getActiveClause()?.segments[0]?.aiPass2Verified === true);
    expect(input.value).toBe('code');
    expect(controller.getActiveClause()!.aiOverrides.length).toBe(1);

    allowPatch = false;
    fireKey(input, 's');
    expect(input.value).toBe('codes');
    expect(controller.getActiveClause()!.aiOverrides).toEqual([]);
  });

  it('Scenario 7: retains safe non-tail overrides on in-flight revision advance and discards backspaced ranges', async () => {
    let resolveInFlight!: (res: RescoreResponse) => void;
    let reqCount = 0;

    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) => {
        reqCount++;
        if (reqCount === 1) {
          return new Promise<RescoreResponse>((resolve) => {
            resolveInFlight = resolve;
          });
        }
        return Promise.resolve({
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
        });
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Part A: Forward typing while OpenJev request #1 ("codewomf") is in flight
    typeString(input, 'codewomf');
    expect(input.value).toBe('错的我们');
    await waitFor(() => reqCount === 1);

    // User keeps typing "kdui" while request #1 is still in flight (revision advances!)
    typeString(input, 'kdui');
    expect(input.value).toBe('错的我们开始');

    // Now request #1 resolves with patch for non-tail "code" -> "code" (and tail "womf" conf)
    resolveInFlight({
      requestId: 'inflight-1',
      backendUsed: 'openjev',
      latencyMs: 30,
      patches: [{ segmentId: 'seg-0', newText: 'code', confidence: 0.94 }],
      confirmations: [{ segmentId: 'seg-1', text: '我们', confidence: 0.96 }],
    });

    // Wait for idle retained refresh to render retained non-tail override cleanly
    await waitFor(() => input.value === 'code 我们开始');
    expect(input.value).toBe('code 我们开始');
    // Tail 'womf' ended right at the growing stream boundary so only non-tail 'code' was retained
    expect(controller.getActiveClause()!.aiOverrides.map((o) => o.raw)).toEqual(['code']);

    // Part B: Backspace while in flight discards stale backspaced range!
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    reqCount = 0;

    let resolveBackspacedFlight!: (res: RescoreResponse) => void;
    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) => {
        reqCount++;
        if (reqCount === 1) {
          return new Promise<RescoreResponse>((resolve) => {
            resolveBackspacedFlight = resolve;
          });
        }
        return Promise.resolve({
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
        });
      },
    });
    await controller.init();

    const input2 = document.getElementById('single-input') as HTMLInputElement;
    input2.focus();
    input2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input2, 'vegecode');
    await waitFor(() => reqCount === 1);

    // User backspaces "code" completely while in flight -> Option A splits 'de' -> ghost 'd',
    // 2nd Backspace clears ghost 'd', 3rd deletes 'co' whole -> only "vege" ("这个") remains
    fireKey(input2, 'Backspace');
    expect(input2.value).toBe('这个错');
    expect(controller.getActiveClause()!.ghostKey).toBe('d');
    fireKey(input2, 'Backspace');
    expect(controller.getActiveClause()!.ghostKey).toBe('');
    fireKey(input2, 'Backspace');
    expect(input2.value).toBe('这个');

    resolveBackspacedFlight({
      requestId: 'inflight-bs',
      backendUsed: 'openjev',
      latencyMs: 30,
      patches: [{ segmentId: 'seg-1', newText: 'code', confidence: 0.95 }],
      confirmations: [{ segmentId: 'seg-0', text: '这个', confidence: 0.96 }],
    });

    await new Promise((r) => setTimeout(r, 40));
    expect(input2.value).toBe('这个');
    expect(controller.getActiveClause()!.aiOverrides).toEqual([]);
  });

  it('Critical #1: rejects stale out-of-order OpenJev responses that overlap newer AI overrides', async () => {
    const resolvers: Array<(res: RescoreResponse) => void> = [];
    const seenReqs: RescoreRequest[] = [];

    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      serializeOpenJevQueue: false,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) => {
        seenReqs.push(req);
        return new Promise<RescoreResponse>((resolve) => {
          resolvers.push(resolve);
        });
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Step 1: type "name is" (standalone bilingual homograph 'name' stays in-clause across Space) -> req #0
    typeString(input, 'name is');
    await waitFor(() => resolvers.length === 1);

    // Step 2: keep typing " ok" -> advances revision -> req #1
    typeString(input, ' ok');
    await waitFor(() => resolvers.length === 2);

    // Step 3: keep typing " too" -> advances revision -> req #2
    typeString(input, ' too');
    await waitFor(() => resolvers.length === 3);

    // Resolve newer req #1 FIRST (retaining name -> '那么' at sourceRevision of req #1)
    const seg0Req1 = seenReqs[1].segments[0];
    resolvers[1]({
      requestId: seenReqs[1].requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: seg0Req1.text === '那么' ? [] : [{ segmentId: seg0Req1.id, newText: '那么', confidence: 0.95 }],
      confirmations: seg0Req1.text === '那么' ? [{ segmentId: seg0Req1.id, text: '那么', confidence: 0.95 }] : [],
    });
    await waitFor(() => input.value.startsWith('那么'));
    const ovRev = controller.getActiveClause()!.aiOverrides.find((o) => o.raw === 'name')!;
    expect(ovRev.text).toBe('那么');

    // Now resolve stale older req #0 trying to flip 'name' back to 'name' -> MUST be rejected!
    const seg0Req0 = seenReqs[0].segments[0];
    resolvers[0]({
      requestId: seenReqs[0].requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: seg0Req0.text === 'name' ? [] : [{ segmentId: seg0Req0.id, newText: 'name', confidence: 0.99 }],
      confirmations: seg0Req0.text === 'name' ? [{ segmentId: seg0Req0.id, text: 'name', confidence: 0.99 }] : [],
    });
    await new Promise((r) => setTimeout(r, 40));
    expect(input.value.startsWith('那么')).toBe(true);
    expect(controller.getActiveClause()!.aiOverrides.find((o) => o.raw === 'name')?.text).toBe('那么');
    expect(controller.getActiveClause()!.aiOverrides.find((o) => o.raw === 'name')?.sourceRevision).toBe(
      ovRev.sourceRevision
    );
  });

  it('Critical #2: in-flight retention preserves hadRightContext=false from request snapshot so Round 2 flips on new right context', async () => {
    let resolveReq1!: (res: RescoreResponse) => void;
    let reqCount = 0;

    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) => {
        reqCount++;
        if (reqCount === 1) {
          return new Promise<RescoreResponse>((resolve) => {
            resolveReq1 = resolve;
          });
        }
        const nameSeg = req.segments.find((s) => s.raw === 'name');
        const hasIs = req.segments.some((s) => s.raw === 'is');
        if (nameSeg && hasIs && nameSeg.text !== 'name') {
          return Promise.resolve({
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: nameSeg.id, newText: 'name', confidence: 0.95 }],
          });
        }
        return Promise.resolve({
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
        });
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type 'name' -> Layer 1 '那么', req #1 sees ONLY [seg-0('name')] (no right context!)
    typeString(input, 'name');
    expect(input.value).toBe('那么');
    await waitFor(() => reqCount === 1);

    // While req #1 is in flight, type ' is' (standalone homograph stays in-clause across Space)
    typeString(input, ' is');

    // Req #1 resolves confirming '那么' at 0.90 (evaluated WITHOUT right context!)
    resolveReq1({
      requestId: 'inflight-name-1',
      backendUsed: 'openjev',
      latencyMs: 20,
      patches: [],
      confirmations: [{ segmentId: 'seg-0', text: '那么', confidence: 0.9 }],
    });

    // Critical #2: hadRightContext must stay false (from reqSegments), so Round 2 re-evaluates '那么' with 'is' and flips to 'name is'!
    await waitFor(() => input.value === 'name is');
    expect(input.value).toBe('name is');
  });

  it('High #5: confident segment confirmed at 0.65 does NOT sprout uncertain underline on next keystroke', async () => {
    const mockMap = new Map<string, unknown>();
    class MockHighlight {
      ranges: AbstractRange[];
      constructor(...ranges: AbstractRange[]) {
        this.ranges = ranges;
      }
    }
    const origCSS = (globalThis as unknown as { CSS?: unknown }).CSS;
    const origHighlight = (globalThis as unknown as { Highlight?: unknown }).Highlight;
    (globalThis as unknown as { CSS: unknown }).CSS = { highlights: mockMap };
    (globalThis as unknown as { Highlight: unknown }).Highlight = MockHighlight;

    try {
      let confirmed = false;
      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          const wm = req.segments.find((s) => s.raw === 'womf');
          if (!confirmed && wm) {
            confirmed = true;
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              patches: [],
              confirmations: [{ segmentId: wm.id, text: '我们', confidence: 0.65 }],
            };
          }
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        },
      });
      await controller.init();

      const ce = document.getElementById('rich-ed') as HTMLDivElement;
      ce.focus();
      ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(ce, 'womf');
      expect(ce.textContent).toBe('我们');
      expect(controller.getActiveClause()!.segments[0].uncertain).toBe(false);

      await waitFor(() => Boolean(controller?.getActiveClause()?.segments[0]?.aiPass2Verified));
      expect(controller.getActiveClause()!.segments[0].uncertain).toBe(false);
      expect(mockMap.has('voidinput-uncertain')).toBe(false);

      // Next keystroke re-decodes with spanPrior -> MUST remain uncertain: false!
      typeString(ce, 'yz');
      expect(ce.textContent).toBe('我们有');
      expect(controller.getActiveClause()!.segments[0].uncertain).toBe(false);
      expect(mockMap.has('voidinput-uncertain')).toBe(false);
    } finally {
      (globalThis as unknown as { CSS?: unknown }).CSS = origCSS;
      (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
    }
  });

  it('Medium #7: commit of verified 今天我们 and confirmed 错的 React triggers 0 redundant OpenJev calls', async () => {
    let callCount = 0;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        callCount++;
        const confirmations = req.segments
          .filter((s) => !s.userLocked && s.lang === 'zh')
          .map((s) => ({ segmentId: s.id, text: s.text, confidence: 0.96 }));
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
          confirmations,
        };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'jbtmwomf');
    expect(input.value).toBe('今天我们');
    await waitFor(() => Boolean(controller.getActiveClause()?.segments[1]?.aiPass2Verified));

    const callsBeforeCommit = callCount;
    fireKey(input, 'Enter');
    await new Promise((r) => setTimeout(r, 40));
    expect(callCount).toBe(callsBeforeCommit);

    // Also verify 1-alt English neighbor ("错的 React" confirmed at 0.72) does NOT trigger redundant commit call
    input.value = '';
    input.setSelectionRange(0, 0);
    controller.destroy();
    callCount = 0;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        callCount++;
        const codeSeg = req.segments.find((s) => s.raw === 'code');
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
          confirmations: codeSeg ? [{ segmentId: codeSeg.id, text: codeSeg.text, confidence: 0.72 }] : [],
        };
      },
    });
    await controller.init();

    const input2 = document.getElementById('single-input') as HTMLInputElement;
    input2.focus();
    input2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(input2, 'codeReact');
    await waitFor(() => Boolean(controller?.getActiveClause()?.segments[0]?.aiPass2Verified));
    const callsBeforeCommit2 = callCount;
    fireKey(input2, 'Enter');
    await new Promise((r) => setTimeout(r, 40));
    expect(callCount).toBe(callsBeforeCommit2);
  });

  it('Medium #8: skips in-flight span retention when any reqSegment in span is userLocked', () =>
    withNoStatBigrams(async () => {
      let resolveInFlight!: (res: RescoreResponse) => void;
      let reqCount = 0;

      controller = new VoidInputController({
        doc: document,
        lexicon: legacyCollapseLexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 25,
        },
        rescoreTransport: (req) => {
          reqCount++;
          if (reqCount === 1) {
            return new Promise<RescoreResponse>((resolve) => {
              resolveInFlight = resolve;
            });
          }
          return Promise.resolve({ requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] });
        },
      });
      await controller.init();

      const input = document.getElementById('single-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(input, 'vijpdmfuvitnui');
      expect(input.value).toBe('直接颠覆纸条是');
      controller.getActiveClause()!.segments[1].userLocked = true;

      await waitFor(() => reqCount === 1);
      typeString(input, 'womf');
      expect(input.value).toBe('直接颠覆纸条是我们');

      resolveInFlight({
        requestId: 'inflight-locked-span',
        backendUsed: 'openjev',
        latencyMs: 10,
        patches: [],
        spanPatches: [
          {
            spanId: 'span:1..3',
            startSegIndex: 1,
            endSegIndex: 3,
            newText: '点复制调试',
            newSegments: [
              { raw: 'dm', text: '点' },
              { raw: 'fuvi', text: '复制' },
              { raw: 'tnui', text: '调试' },
            ],
            confidence: 0.95,
          },
        ],
      });
      await new Promise((r) => setTimeout(r, 50));
      expect(input.value).toBe('直接颠覆纸条是我们');
      expect(controller.getActiveClause()!.aiOverrides).toEqual([]);
    }));

  it('Low #12: rolls back staged aiOverrides when writeClauseToDom fails', async () => {
    let resolveInFlight!: (res: RescoreResponse) => void;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: () =>
        new Promise<RescoreResponse>((resolve) => {
          resolveInFlight = resolve;
        }),
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'vegecode');
    await waitFor(() => Boolean(resolveInFlight));

    // Simulate editor becoming readOnly right before patch write
    input.readOnly = true;
    resolveInFlight({
      requestId: 'req-readonly',
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [{ segmentId: 'seg-1', newText: 'code', confidence: 0.94 }],
      confirmations: [{ segmentId: 'seg-0', text: '这个', confidence: 0.96 }],
    });

    await new Promise((r) => setTimeout(r, 40));
    expect(input.value).toBe('这个错的');
    expect(controller.getActiveClause()!.aiOverrides).toEqual([]);
    expect(controller.getActiveClause()!.segments[1].text).toBe('错的');
  });

  it('R2 High #1: retains queued pendingPatches across immediate typing and Backspace under default 450ms idlePatchWindowMs', async () => {
    let round = 0;
    let allowR2 = false;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      // Explicitly omit idlePatchWindowMs to exercise default 450ms window!
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        round++;
        if (round === 1) {
          const codeSeg = req.segments.find((s) => s.raw === 'code');
          const wmSeg = req.segments.find((s) => s.raw === 'womf');
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: codeSeg ? [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.94 }] : [],
            confirmations: wmSeg ? [{ segmentId: wmSeg.id, text: '我们', confidence: 0.96 }] : [],
          };
        }
        if (!allowR2) {
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Part A: Type 'codewomf' -> OpenJev responds within ~15ms (< 450ms idlePatchWindowMs), queuing in pendingPatches
    typeString(input, 'codewomf');
    expect(input.value).toBe('错的我们');
    await waitFor(() => round >= 1);
    await new Promise((r) => setTimeout(r, 15));
    // Still inside 450ms idle window: DOM has NOT been idle-flushed yet
    expect(input.value).toBe('错的我们');

    // User immediately keeps typing 'kdui' before 450ms elapses -> Round 1 safe override ('code') MUST retain & render!
    typeString(input, 'kdui');
    expect(input.value).toBe('code 我们开始');
    expect(controller.getActiveClause()!.aiOverrides.map((o) => o.raw)).toEqual(['code']);

    // Part B: Queued pendingPatches followed immediately by Backspace cleanly invalidates only the deleted tail
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    round = 0;

    controller.destroy();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        round++;
        if (round === 1) {
          const vegeSeg = req.segments.find((s) => s.raw === 'vege');
          const codeSeg = req.segments.find((s) => s.raw === 'code');
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: codeSeg ? [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.94 }] : [],
            confirmations: vegeSeg ? [{ segmentId: vegeSeg.id, text: '这个', confidence: 0.96 }] : [],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();
    const input2 = document.getElementById('single-input') as HTMLInputElement;
    input2.focus();
    input2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input2, 'vegecode');
    await waitFor(() => round >= 1);
    await new Promise((r) => setTimeout(r, 15));
    expect(input2.value).toBe('这个错的');

    // Backspace >= 1000ms after landing deletes trailing 'de' of 'code' whole while Round 1 patch was queued ->
    // 'vege' ('这个') retains safely while 'code' touching deleted chars is invalidated!
    const nowSpy1693 = vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 1100);
    try {
      fireKey(input2, 'Backspace');
    } finally {
      nowSpy1693.mockRestore();
    }
    expect(input2.value).toBe('这个错');
    expect(controller.getActiveClause()!.ghostKey).toBe('');
    expect(controller.getActiveClause()!.aiOverrides.map((o) => o.raw)).toEqual(['vege']);
  });

  it('R2 High #2: persists 1-option 3-4 char Chinese phrases across re-decode and skips settled prefix in buildChineseSpanCandidates', async () => {
    const decoder = new JointDecoder(lexicon);

    // 1. Verify decoder handles 6-key and 8-key zh AiSpanPriors cleanly without splitting or degrading alternatives
    const sixKeyPrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 6,
        raw: 'wwufme',
        text: '为什么',
        lang: 'zh',
        confidence: 1,
        pass2Verified: true,
        hadRightContext: true,
        uncertain: false,
      },
    ];
    const segs6 = decoder.decodeClause(tokenize('wwufmejbtmwomf'), { spanPriors: sixKeyPrior });
    expect(segs6.map((s) => s.text)).toEqual(['为什么', '今天', '我们']);
    expect(segs6[0]).toMatchObject({
      raw: 'wwufme',
      text: '为什么',
      aiPass2Verified: true,
      aiHadRightContext: true,
      uncertain: false,
    });

    const eightKeyPrior: AiSpanPrior[] = [
      {
        start: 0,
        end: 8,
        raw: 'buhcyisi',
        text: '不好意思',
        lang: 'zh',
        confidence: 1,
        pass2Verified: true,
        hadRightContext: true,
        uncertain: false,
      },
    ];
    const segs8 = decoder.decodeClause(tokenize('buhcyisiwomf'), { spanPriors: eightKeyPrior });
    expect(segs8.map((s) => s.text)).toEqual(['不好意思', '我们']);
    expect(segs8[0]).toMatchObject({
      raw: 'buhcyisi',
      text: '不好意思',
      aiPass2Verified: true,
      aiHadRightContext: true,
      uncertain: false,
    });

    // 2. End-to-end controller flow: tail 为什么 -> right context arrives -> upgrades & settles -> skips prefix
    let round = 0;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        round++;
        if (req.segments.length === 1) {
          // Tail '为什么' only -> 1 clean option, returns empty response
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        }
        // Once '今天我们' arrives, confirm '今天' and '我们' (no span patches)
        const confirmations = req.segments
          .filter((s) => !s.userLocked && s.raw !== 'wwufme' && s.lang === 'zh')
          .map((s) => ({ segmentId: s.id, text: s.text, confidence: 0.96 }));
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
          confirmations,
        };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Step 1: type 'wwufme' -> '为什么' at clause tail
    typeString(input, 'wwufme');
    expect(input.value).toBe('为什么');
    await waitFor(() => round >= 1 && Boolean(controller.getActiveClause()?.aiOverrides.length));
    expect(controller.getActiveClause()!.segments[0]).toMatchObject({
      raw: 'wwufme',
      text: '为什么',
      aiPass2Verified: true,
      aiHadRightContext: false,
    });
    expect(controller.getActiveClause()!.aiOverrides[0]).toMatchObject({
      raw: 'wwufme',
      text: '为什么',
      pass2Verified: true,
      hadRightContext: false,
    });

    // Step 2: type 'jbtmwomf' -> '为什么今天我们' -> Round 2 evaluates and upgrades 为什么 to hadRightContext: true
    typeString(input, 'jbtmwomf');
    expect(input.value).toBe('为什么今天我们');
    await waitFor(
      () =>
        round >= 2 &&
        controller.getActiveClause()?.aiOverrides.find((o) => o.raw === 'wwufme')?.hadRightContext ===
          true
    );
    expect(controller.getActiveClause()!.segments[0]).toMatchObject({
      raw: 'wwufme',
      text: '为什么',
      aiPass2Verified: true,
      aiHadRightContext: true,
    });

    // Step 3: type 'dmfu' -> '为什么今天我们颠覆' -> 为什么 retains aiPass2Verified + aiHadRightContext across re-decode
    // AND buildChineseSpanCandidates skips settled prefix (no window contains 为什么 at seg-0)!
    typeString(input, 'dmfu');
    expect(input.value).toBe('为什么今天我们颠覆');
    const segsBeforeR3 = controller.getActiveClause()!.segments;
    expect(segsBeforeR3[0]).toMatchObject({
      raw: 'wwufme',
      text: '为什么',
      aiPass2Verified: true,
      aiHadRightContext: true,
    });
    const spans = controller.getDecoder().buildChineseSpanCandidates(segsBeforeR3);
    expect(spans.length).toBeGreaterThan(0);
    expect(spans.every((sp) => sp.startSegIndex >= 1)).toBe(true);

    // Step 4: Backspace (>= 1000ms after last syllable landed) invalidates 为什么 override only when cutting into 为什么 itself
    // '为什么今天我们颠覆' -> 4 Backspaces delete 覆, 颠, 们, 我 -> '为什么今天'
    const nowSpyStep4 = vi.spyOn(Date, 'now').mockReturnValue(Date.now() + 1100);
    try {
      fireKey(input, 'Backspace');
      fireKey(input, 'Backspace');
      fireKey(input, 'Backspace');
      fireKey(input, 'Backspace');
      expect(input.value).toBe('为什么今天');
      expect(controller.getActiveClause()!.aiOverrides.some((o) => o.raw === 'wwufme')).toBe(true);
      // 2 Backspaces delete 天, 今 -> '为什么' (right context gone -> hadRightContext: false)
      fireKey(input, 'Backspace');
      fireKey(input, 'Backspace');
      expect(input.value).toBe('为什么');
      expect(controller.getActiveClause()!.aiOverrides.find((o) => o.raw === 'wwufme')?.hadRightContext).toBe(
        false
      );
      // 1 Backspace cuts into '为什么' -> invalidates override cleanly
      fireKey(input, 'Backspace');
      expect(input.value).toBe('为什');
      expect(controller.getActiveClause()!.aiOverrides.some((o) => o.raw === 'wwufme')).toBe(false);
    } finally {
      nowSpyStep4.mockRestore();
    }
  });

  it('R2 Medium #3: revisable low-confidence segment re-triggers OpenJev when a newly typed 1-option English word arrives', async () => {
    let callCount = 0;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        callCount++;
        const codeSeg = req.segments.find((s) => s.raw === 'code');
        const hasReact = req.segments.some((s) => s.raw === 'React');
        if (!codeSeg) {
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        }
        if (!hasReact) {
          // Round 1: choose/confirm '错的' at 0.72 (< 0.85 settled threshold) with right context 'is'
          if (codeSeg.text !== '错的') {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              patches: [{ segmentId: codeSeg.id, newText: '错的', confidence: 0.72 }],
            };
          }
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: [{ segmentId: codeSeg.id, text: '错的', confidence: 0.72 }],
          };
        }
        // Round 2: 'React' arrived -> flip '错的' -> 'code'
        if (codeSeg.text !== 'code') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.95 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'code is');
    await waitFor(
      () =>
        controller.getActiveClause()?.segments[0]?.text === '错的' &&
        controller.getActiveClause()?.segments[0]?.aiPass2Verified === true
    );
    expect(input.value).toBe('错的 is');
    expect(controller.getActiveClause()!.segments[0]).toMatchObject({
      text: '错的',
      aiConfidence: 0.72,
      aiHadRightContext: true,
      aiPass2Verified: true,
    });

    const callsBeforeReact = callCount;
    // User types ' React' (1-option English word) -> MUST trigger OpenJev and flip '错的' -> 'code'!
    typeString(input, ' React');
    await waitFor(() => callCount > callsBeforeReact && input.value === 'code is React');
    expect(input.value).toBe('code is React');
  });

  it('R2 Medium #4: preserves seg.uncertain across re-decode for confidence-less patches and openjevMinConfidence > 0.75', async () => {
    // Part A: Confidence-less heuristic patch keeps seg.uncertain = true across subsequent keystroke re-decode
    let callsA = 0;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'heuristic',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        callsA++;
        const codeSeg = req.segments.find((s) => s.raw === 'code');
        if (callsA === 1 && codeSeg && codeSeg.text !== 'code') {
          return {
            requestId: req.requestId,
            backendUsed: 'heuristic',
            latencyMs: 3,
            patches: [{ segmentId: codeSeg.id, newText: 'code', reason: 'heuristic-context' }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'heuristic', latencyMs: 3, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'vegecode');
    await waitFor(() => input.value === '这个 code');
    expect(controller.getActiveClause()!.segments[1].uncertain).toBe(true);

    typeString(input, 'womf');
    expect(input.value).toBe('这个 code 我们');
    expect(controller.getActiveClause()!.segments[1].uncertain).toBe(true);

    // Part B: openjevMinConfidence = 0.80 with patch.confidence = 0.78 keeps seg.uncertain = true across re-decode
    // (tested both on direct apply and via queued/in-flight retention!)
    fireKey(input, 'Enter');
    input.value = '';
    input.setSelectionRange(0, 0);
    controller.destroy();

    let callsB = 0;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 450,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        openjevMinConfidence: 0.8,
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        callsB++;
        const codeSeg = req.segments.find((s) => s.raw === 'code');
        if (callsB === 1 && codeSeg && codeSeg.text !== 'code') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.78 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();
    const input2 = document.getElementById('single-input') as HTMLInputElement;
    input2.focus();
    input2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Queued in pendingPatches during burst typing -> retained via retainSafeOverridesFromResponse on 'kdui'
    typeString(input2, 'codewomf');
    await waitFor(() => callsB >= 1);
    await new Promise((r) => setTimeout(r, 15));
    typeString(input2, 'kdui');
    expect(input2.value).toBe('code 我们开始');
    expect(controller.getActiveClause()!.segments[0].uncertain).toBe(true);
    expect(controller.getActiveClause()!.aiOverrides[0].uncertain).toBe(true);

    // Part C: openjevMinConfidence = 0.80 with patch.confidence = 0.78 via direct applyPatchesToClause
    fireKey(input2, 'Enter');
    input2.value = '';
    input2.setSelectionRange(0, 0);
    controller.destroy();

    let callsC = 0;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        openjevMinConfidence: 0.8,
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        callsC++;
        const codeSeg = req.segments.find((s) => s.raw === 'code');
        if (callsC === 1 && codeSeg && codeSeg.text !== 'code') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: codeSeg.id, newText: 'code', confidence: 0.78 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();
    const input3 = document.getElementById('single-input') as HTMLInputElement;
    input3.focus();
    input3.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input3, 'vegecode');
    await waitFor(() => input3.value === '这个 code');
    expect(controller.getActiveClause()!.segments[1].uncertain).toBe(true);
    typeString(input3, 'womf');
    expect(input3.value).toBe('这个 code 我们');
    expect(controller.getActiveClause()!.segments[1].uncertain).toBe(true);
  });

  it('R2 Low #5: evicts stale override on camelCase English growth (go -> goHome) and never resurrects on unspaced Chinese', async () => {
    let allowPatch = true;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        if (!allowPatch) {
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
        }
        const goSeg = req.segments.find((s) => s.raw === 'go');
        if (goSeg && goSeg.text !== '过') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: goSeg.id, newText: '过', confidence: 0.9 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'go');
    await waitFor(() => input.value === '过');
    expect(controller.getActiveClause()!.aiOverrides.map((o) => o.raw)).toEqual(['go']);

    allowPatch = false;
    typeString(input, 'Home');
    expect(input.value).toBe('goHome');
    expect(controller.getActiveClause()!.aiOverrides).toEqual([]);

    typeString(input, 'womf');
    expect(input.value).not.toContain('过');
    expect(input.value).not.toBe('过 Home 我们');
  });

  it('R2 Low #6: prevents same-revision or late non-OpenJev fallback responses from overwriting OpenJev pass2Verified overrides', async () => {
    const resolvers: Array<(res: RescoreResponse) => void> = [];
    const seenReqs: RescoreRequest[] = [];

    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      serializeOpenJevQueue: false,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) => {
        seenReqs.push(req);
        return new Promise<RescoreResponse>((resolve) => {
          resolvers.push(resolve);
        });
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Type 'vegecode' -> req #0 in flight at revision R
    typeString(input, 'vegecode');
    expect(input.value).toBe('这个错的');
    await waitFor(() => resolvers.length === 1);

    // Press Enter while req #0 is in flight -> commitActiveClause schedules req #1 at the SAME revision R!
    fireKey(input, 'Enter');
    await waitFor(() => resolvers.length === 2);

    const clauses = controller.getTrackedClauses(input);
    expect(clauses.length).toBe(1);
    const committed = clauses[0];

    // OpenJev req #0 resolves FIRST -> patches '错的' -> 'code' with pass2Verified: true
    resolvers[0]({
      requestId: seenReqs[0].requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [{ segmentId: 'seg-1', newText: 'code', confidence: 0.94 }],
      confirmations: [{ segmentId: 'seg-0', text: '这个', confidence: 0.96 }],
    });
    await waitFor(() => input.value === '这个 code');
    expect(input.value).toBe('这个 code');
    expect(committed.aiOverrides.find((o) => o.raw === 'code')?.pass2Verified).toBe(true);

    // Concurrent fallback response req #1 at the SAME revision resolves AFTER OpenJev -> MUST NOT overwrite 'code'!
    resolvers[1]({
      requestId: seenReqs[1].requestId,
      backendUsed: 'heuristic',
      latencyMs: 2,
      patches: [{ segmentId: 'seg-1', newText: '错的', reason: 'heuristic-fallback' }],
    });
    await new Promise((r) => setTimeout(r, 40));
    expect(input.value).toBe('这个 code');
    expect(committed.segments[1].text).toBe('code');
    expect(committed.aiOverrides.find((o) => o.raw === 'code')?.text).toBe('code');

    // Part B: Late fallback response arriving while active clause advanced in revision
    // (retainSafeOverridesFromResponse path) must also NOT overwrite OpenJev pass2Verified override!
    input.value = '';
    input.setSelectionRange(0, 0);
    resolvers.length = 0;
    seenReqs.length = 0;

    typeString(input, 'codewomf');
    await waitFor(() => resolvers.length === 1);
    // Advance revision and get OpenJev confirmation/patch on 'code'
    typeString(input, 'kdui');
    await waitFor(() => resolvers.length === 2);

    resolvers[1]({
      requestId: seenReqs[1].requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [{ segmentId: seenReqs[1].segments[0].id, newText: 'code', confidence: 0.95 }],
    });
    await waitFor(() => input.value === 'code 我们开始');
    expect(controller.getActiveClause()!.aiOverrides.find((o) => o.raw === 'code')?.pass2Verified).toBe(
      true
    );

    // Now late req #0 resolves as heuristic trying to flip 'code' -> '错的'
    resolvers[0]({
      requestId: seenReqs[0].requestId,
      backendUsed: 'heuristic',
      latencyMs: 2,
      patches: [{ segmentId: seenReqs[0].segments[0].id, newText: '错的', reason: 'heuristic-fallback' }],
    });
    await new Promise((r) => setTimeout(r, 40));
    expect(input.value).toBe('code 我们开始');
    expect(controller.getActiveClause()!.aiOverrides.find((o) => o.raw === 'code')?.text).toBe('code');
  });

  it('Fix 5: handles pass2Chained single-round OpenJev responses (including bounded 1-round neighbor follow-up on chained Pass 2 patch) and flushes committed Clause 1 without idle starvation from Clause 2', () =>
    withNoStatBigrams(async () => {
    const reqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon: legacyCollapseLexicon,
      idlePatchWindowMs: 250,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        reqs.push(req);
        if (!req.skipSpanResegment && req.spanCandidates?.length) {
          const sp = req.spanCandidates.find((s) => s.alternatives.includes('点复制调试'));
          if (sp) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              pass2Chained: true,
              spanPatches: [
                {
                  spanId: sp.spanId,
                  startSegIndex: sp.startSegIndex,
                  endSegIndex: sp.endSegIndex,
                  newText: '点复制调试',
                  newSegments: sp.alternativeSegments?.['点复制调试'],
                  confidence: 0.92,
                },
              ],
              patches: [{ segmentId: 'seg-1', newText: '电', confidence: 0.90 }],
              confirmations: [{ segmentId: 'seg-2', text: '复制', confidence: 0.95 }],
            };
          }
        }
        // Bounded 1-round neighbor follow-up re-verifies neighbors against '电' without looping
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
          confirmations: req.segments
            .filter((s) => s.id === 'seg-2')
            .map((s) => ({ segmentId: s.id, text: s.text, confidence: 0.95 })),
        };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'vijpdmfuvitnui');
    expect(input.value).toBe('直接颠覆纸条是');

    // pass2Chained applies BOTH Pass 1 span rewrite AND Pass 2 patch in 1 round,
    // and schedules at most 1 bounded neighbor follow-up (skipSpanResegment=true) because seg-1 changed ('点' -> '电').
    await waitFor(
      () =>
        input.value === '直接电复制调试' &&
        Boolean(controller?.getActiveClause()?.segments[2]?.aiPass2Verified),
      60,
      15
    );
    await new Promise((r) => setTimeout(r, 35));
    expect(input.value).toBe('直接电复制调试');
    expect(reqs.filter((r) => r.skipSpanResegment === true).length).toBe(1);
    expect(controller.getActiveClause()!.segments[1]).toMatchObject({
      text: '电',
      aiPass2Verified: true,
    });
    expect(controller.getActiveClause()!.segments[2]).toMatchObject({
      text: '复制',
      aiPass2Verified: true,
    });

    // When pass2Chained has patches: [], ZERO skipSpanResegment follow-up requests are sent!
    controller.destroy();
    const noPatchReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon: legacyCollapseLexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        noPatchReqs.push(req);
        if (!req.skipSpanResegment && req.spanCandidates?.length) {
          const sp = req.spanCandidates.find((s) => s.alternatives.includes('点复制调试'));
          if (sp) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              pass2Chained: true,
              spanPatches: [
                {
                  spanId: sp.spanId,
                  startSegIndex: sp.startSegIndex,
                  endSegIndex: sp.endSegIndex,
                  newText: '点复制调试',
                  newSegments: sp.alternativeSegments?.['点复制调试'],
                  confidence: 0.92,
                },
              ],
              patches: [],
              confirmations: [{ segmentId: 'seg-2', text: '复制', confidence: 0.95 }],
            };
          }
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();
    input.value = '';
    input.setSelectionRange(0, 0);
    typeString(input, 'vijpdmfuvitnui');
    await waitFor(() => input.value === '直接点复制调试', 60, 15);
    await new Promise((r) => setTimeout(r, 35));
    expect(noPatchReqs.some((r) => r.skipSpanResegment === true)).toBe(false);
    expect(controller.getActiveClause()!.segments[2]).toMatchObject({
      text: '复制',
      aiPass2Verified: true,
    });

    // Part B: Committed Clause 1 flushes immediately even while user continuously resets active Clause 2's idle timer!
    controller.destroy();
    const slowReqs: RescoreRequest[] = [];
    const slowResolvers: Array<(r: RescoreResponse) => void> = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 400,
      serializeOpenJevQueue: false,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) => {
        slowReqs.push(req);
        return new Promise<RescoreResponse>((resolve) => {
          slowResolvers.push(resolve);
        });
      },
    });
    await controller.init();
    input.value = '';
    input.setSelectionRange(0, 0);

    typeString(input, 'vegecode');
    await waitFor(() => slowResolvers.length === 1);

    // Commit Clause 1 via Chinese comma and immediately start typing Clause 2 right before Clause 1 finishes rescoring
    fireKey(input, ',');
    typeString(input, 'ni');
    expect(input.value).toBe('这个错的，你');

    await waitFor(() => slowResolvers.length >= 2);
    // Reset Clause 2's lastKeystrokeAt continuously right before resolving committed Clause 1!
    typeString(input, 'hc');
    expect(input.value).toBe('这个错的，你好');

    slowResolvers[1]({
      requestId: slowReqs[1].requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [{ segmentId: 'seg-1', newText: 'code', confidence: 0.94 }],
    });
    // Must flush immediately onto committed Clause 1 (well under 400ms!) despite fresh keystrokes on Clause 2
    await new Promise((r) => setTimeout(r, 25));
    expect(input.value).toBe('这个 code，你好');
  }));

  it('Finding #5 (Controller): never evicts hadRightContext=true Chinese override on phrase growth during re-decode', () =>
    withNoStatBigrams(async () => {
    controller = new VoidInputController({
      doc: document,
      lexicon: legacyCollapseLexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        // Confirm '地' with right context '一个'
        const diSeg = req.segments.find((s) => s.raw === 'di');
        const ygSeg = req.segments.find((s) => s.raw === 'yige');
        if (diSeg && ygSeg) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: [
              { segmentId: diSeg.id, text: diSeg.text, confidence: 0.94 },
              { segmentId: ygSeg.id, text: ygSeg.text, confidence: 0.95 },
            ],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'diyige');
    expect(input.value).toBe('地一个');
    await waitFor(
      () => controller.getActiveClause()?.aiOverrides.find((o) => o.raw === 'di')?.hadRightContext === true
    );

    // Even if subsequent typing triggers re-decode, verified hadRightContext=true '地' is NOT evicted!
    typeString(input, 'zd');
    expect(input.value).toBe('地一个在');
    expect(controller.getActiveClause()!.aiOverrides.find((o) => o.raw === 'di')).toMatchObject({
      text: '地',
      hadRightContext: true,
    });
  }));

  it('Finding #9: filters skipped overlapping spans in rescorer and falls back to standalone Pass 2 when pass2Chained spans misalign', () =>
    withNoStatBigrams(async () => {
    // Part A: SemanticRescorer filters skipped overlapping span from res.spanPatches
    clearOpenJevHealthCache();
    const fetchMock = vi
      .fn()
      // Pass 1 response returns two overlapping span patches (span:1..3 and span:0..2)
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          answers: {
            'span:1..3': { answer: '点复制调试', confidence: 0.92 },
            'span:0..2': { answer: '直接点复', confidence: 0.91 },
          },
        }),
      })
      // Pass 2 chained response
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          answers: {
            'seg-1': { answer: '电', confidence: 0.91 },
          },
        }),
      });
    vi.stubGlobal('fetch', fetchMock);

    try {
      const rescorer = new SemanticRescorer();
      const req = makeReq(
        [
          { id: 'seg-0', raw: 'vijp', text: '直接', alternatives: ['直接'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 'seg-1', raw: 'dmfu', text: '颠覆', alternatives: ['颠覆'], uncertain: true, userLocked: false, lang: 'zh' },
          { id: 'seg-2', raw: 'vitn', text: '纸条', alternatives: ['纸条'], uncertain: true, userLocked: false, lang: 'zh' },
          { id: 'seg-3', raw: 'ui', text: '是', alternatives: ['是'], uncertain: true, userLocked: false, lang: 'zh' },
        ],
        {
          spanCandidates: [
            {
              spanId: 'span:1..3',
              startSegIndex: 1,
              endSegIndex: 3,
              raw: 'dmfuvitnui',
              currentText: '颠覆纸条是',
              alternatives: ['颠覆纸条是', '点复制调试'],
              alternativeSegments: {
                点复制调试: [
                  { raw: 'dm', text: '点', alternatives: ['点', '电'] },
                  { raw: 'fuvi', text: '复制', alternatives: ['复制'] },
                  { raw: 'tnui', text: '调试', alternatives: ['调试'] },
                ],
              },
            },
            {
              spanId: 'span:0..2',
              startSegIndex: 0,
              endSegIndex: 2,
              raw: 'vijpdmfuvitn',
              currentText: '直接颠覆纸条',
              alternatives: ['直接颠覆纸条', '直接点复'],
            },
          ],
        }
      );

      const res = await rescorer.rescore(req);
      expect(res.pass2Chained).toBe(true);
      // Overlapping span:0..2 was skipped by applySpanPatchesToRequest, so ONLY span:1..3 is returned!
      expect(res.spanPatches?.map((sp) => sp.spanId)).toEqual(['span:1..3']);
      expect(res.patches.map((p) => p.segmentId)).toEqual(['seg-1']);
    } finally {
      vi.unstubAllGlobals();
    }

    // Part B: Controller fallback when res.pass2Chained === true AND controller skips a span patch (e.g. pinnedChars)
    const reqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon: legacyCollapseLexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        reqs.push(req);
        if (!req.skipSpanResegment && req.spanCandidates?.length) {
          const sp = req.spanCandidates.find((s) => s.alternatives.includes('点复制调试'));
          if (sp) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              pass2Chained: true,
              spanPatches: [
                {
                  spanId: sp.spanId,
                  startSegIndex: sp.startSegIndex,
                  endSegIndex: sp.endSegIndex,
                  newText: '点复制调试',
                  newSegments: sp.alternativeSegments?.['点复制调试'],
                  confidence: 0.92,
                },
                // Second overlapping/unapplicable span patch simulating mismatch with controller state
                {
                  spanId: 'span:0..0-pinned',
                  startSegIndex: 0,
                  endSegIndex: 0,
                  newText: '之接',
                  confidence: 0.9,
                },
              ],
              patches: [{ segmentId: 'seg-1', newText: '电', confidence: 0.9 }],
            };
          }
        }
        // Standalone Pass 2 fallback runs cleanly with skipSpanResegment: true and fixes '点' -> '电'!
        const slot = req.segments.find((s) => s.raw === 'dm' && s.alternatives.includes('电'));
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: slot ? [{ segmentId: slot.id, newText: '电', confidence: 0.93 }] : [],
        };
      },
    });
    await controller.init();

    const input = document.getElementById('single-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'vijpdmfuvitnui');
    // Pin a char on seg-0 (without setting userLocked) so controller skips span:0..0-pinned
    controller.getActiveClause()!.segments[0].pinnedChars = { 0: '直' };

    await waitFor(() => reqs.some((r) => r.skipSpanResegment === true) && input.value === '直接电复制调试', 80, 15);
    expect(reqs.some((r) => r.skipSpanResegment === true)).toBe(true);
    expect(input.value).toBe('直接电复制调试');
  }));
});

describe('Scraped English casing protection, OpenJev Pass 2 gatekeeping & aiOverrides persistence', () => {
  const originalFetch = globalThis.fetch;
  let controller: VoidInputController | null = null;

  afterEach(() => {
    controller?.destroy();
    controller = null;
    globalThis.fetch = originalFetch;
    clearOpenJevHealthCache();
    document.body.innerHTML = '';
    vi.restoreAllMocks();
  });

  it('prevents chat page "11:19 AM" timestamps from turning "I am trying to do" into "I AM trying to do"', async () => {
    document.body.innerHTML = `
      <div class="msg"><span class="ts">11:19 AM</span> Morning! Check the build logs.</div>
      <div class="msg"><span class="ts">11:20 AM</span> OK sounds good, Mon PST.</div>
      <input id="chat-input" type="text" />
    `;
    const rescorer = new SemanticRescorer();
    const rescoreReqs: RescoreRequest[] = [];
    globalThis.fetch = vi.fn(async () => {
      throw new Error('openjev offline');
    }) as unknown as typeof fetch;

    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        rescoreReqs.push(req);
        return rescorer.rescore(req);
      },
    });
    await controller.init();

    const input = document.getElementById('chat-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'I am trying to do');
    expect(input.value).toBe('I am trying to do');

    const amSeg = controller.getActiveClause()!.segments.find((s) => s.raw === 'am')!;
    expect(amSeg.text).toBe('am');
    expect(amSeg.alternatives).not.toContain('AM');

    await new Promise((r) => setTimeout(r, 40));
    expect(input.value).toBe('I am trying to do');
  });

  it('protects ALL-CAPS scraped hotword ("BUILD") in Layer 1, never flips offline, and lets OpenJev Pass 2 confirm or promote + persist via aiOverrides', async () => {
    document.body.innerHTML = `
      <h1>BUILD Runner</h1>
      <div class="msg"><code>BUILD</code> target failed at step 3; check BUILD logs.</div>
      <input id="build-input" type="text" />
    `;

    // Part A: Offline OpenJev -> heuristic fallback keeps 'build' lowercase without flipping to 'BUILD'
    const offlineRescorer = new SemanticRescorer();
    globalThis.fetch = vi.fn(async () => {
      throw new Error('offline');
    }) as unknown as typeof fetch;

    const offlineReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        offlineReqs.push(req);
        return offlineRescorer.rescore(req);
      },
    });
    await controller.init();

    const input = document.getElementById('build-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'we should build it');
    expect(input.value).toBe('we should build it');
    expect(controller.getActiveClause()!.segments.find((s) => s.raw === 'build')).toMatchObject({
      text: 'build',
      uncertain: true,
      alternatives: ['build', 'BUILD'],
    });

    await waitFor(() => offlineReqs.length >= 1);
    expect(input.value).toBe('we should build it');

    controller.destroy();
    controller = null;
    clearOpenJevHealthCache();

    // Part B: Online OpenJev Pass 2 confirms 'build' in prose AND promotes 'BUILD' when context requires it
    const onlineRescorer = new SemanticRescorer();
    const sentPayloads: Array<{ questions: Record<string, { current: string; options: string[] }> }> = [];
    globalThis.fetch = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body)) as {
        state: string;
        questions: Record<string, { current: string; options: string[] }>;
      };
      sentPayloads.push(body);
      const answers: Record<string, { type: 'choice'; answer: string; confidence: number }> = {};
      for (const [id, q] of Object.entries(body.questions)) {
        if (q.options.includes('BUILD') && body.state.includes('run')) {
          answers[id] = { type: 'choice', answer: 'BUILD', confidence: 0.93 };
        } else {
          answers[id] = { type: 'choice', answer: q.current, confidence: 0.92 };
        }
      }
      return { ok: true, json: async () => ({ answers }) };
    }) as unknown as typeof fetch;

    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => onlineRescorer.rescore(req),
    });
    await controller.init();

    input.value = '';
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Case B1: prose confirms 'build'
    typeString(input, 'we should build it');
    expect(input.value).toBe('we should build it');
    await waitFor(
      () =>
        controller?.getActiveClause()?.segments.find((s) => s.raw === 'build')?.aiPass2Verified ===
        true
    );
    expect(
      sentPayloads.some((p) =>
        Object.values(p.questions).some(
          (q) => q.options.length === 2 && q.options[0] === 'build' && q.options[1] === 'BUILD'
        )
      )
    ).toBe(true);
    typeString(input, ' now');
    expect(input.value).toBe('we should build it now');

    // Commit clause and start new clause: "run build" -> promotes 'BUILD' and persists across subsequent keystrokes!
    fireKey(input, 'Enter');
    input.value = '';
    fireKey(input, 'Backspace'); // ensure fresh cursor state
    input.value = '';

    typeString(input, 'run build');
    expect(input.value).toBe('run build');
    await waitFor(() => input.value === 'run BUILD');
    expect(input.value).toBe('run BUILD');

    // Subsequent typing preserves OpenJev's 'BUILD' override cleanly across every keystroke
    for (const ch of ' target') {
      fireKey(input, ch);
      expect(input.value.startsWith('run BUILD')).toBe(true);
    }
    expect(input.value).toBe('run BUILD target');
  });

  it('reverts mixed-case scraped brand hotword ("React" -> "react") via OpenJev Pass 2 and preserves it via aiOverrides, while confirming "use React hooks"', async () => {
    document.body.innerHTML = `
      <h1>React Guide</h1>
      <p>Use React components cleanly.</p>
      <input id="react-input" type="text" />
    `;
    const rescorer = new SemanticRescorer();
    const sentPayloads: Array<{
      state: string;
      questions: Record<string, { current: string; options: string[]; prefix?: string }>;
    }> = [];
    globalThis.fetch = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body)) as {
        state: string;
        questions: Record<string, { current: string; options: string[]; prefix?: string }>;
      };
      sentPayloads.push(body);
      const answers: Record<string, { type: 'choice'; answer: string; confidence: number }> = {};
      for (const [id, q] of Object.entries(body.questions)) {
        if (q.options.includes('react') && q.prefix?.includes('how did he')) {
          answers[id] = { type: 'choice', answer: 'react', confidence: 0.94 };
        } else {
          answers[id] = { type: 'choice', answer: q.current, confidence: 0.95 };
        }
      }
      return { ok: true, json: async () => ({ answers }) };
    }) as unknown as typeof fetch;

    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => rescorer.rescore(req),
    });
    await controller.init();

    const input = document.getElementById('react-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. Verb sentence: Layer 1 shows "how did he React" (uncertain), OpenJev Pass 2 reverts -> "how did he react"
    typeString(input, 'how did he react');
    expect(input.value).toBe('how did he React');
    expect(controller.getActiveClause()!.segments.find((s) => s.raw === 'react')).toMatchObject({
      text: 'React',
      uncertain: true,
      alternatives: ['React', 'react'],
    });

    await waitFor(() => input.value === 'how did he react');
    expect(input.value).toBe('how did he react');
    expect(
      sentPayloads.some((p) =>
        Object.values(p.questions).some(
          (q) => q.options.length === 2 && q.options[0] === 'React' && q.options[1] === 'react'
        )
      )
    ).toBe(true);

    // Typing more keeps 'react' lowercase via aiOverrides without reverting to 'React'
    for (const ch of ' today') {
      fireKey(input, ch);
      expect(input.value.startsWith('how did he react')).toBe(true);
    }
    expect(input.value).toBe('how did he react today');

    // 2. Framework sentence: Layer 1 keeps "use React hooks" and OpenJev confirms 'React'
    fireKey(input, 'Enter');
    input.value = '';
    typeString(input, 'use react hooks');
    expect(input.value).toBe('use React hooks');
    await waitFor(
      () =>
        controller?.getActiveClause()?.segments.find((s) => s.raw === 'react')?.aiPass2Verified ===
        true
    );
    expect(input.value).toBe('use React hooks');
  });

  it('applies explicit customHotwords ("BUILD") directly in Layer 1 without downgrading', async () => {
    document.body.innerHTML = `
      <p>Notice how build works here.</p>
      <input id="custom-input" type="text" />
    `;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        aiBackend: 'heuristic',
        customHotwords: ['BUILD'],
      },
    });
    await controller.init();

    const input = document.getElementById('custom-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'we build');
    expect(input.value).toBe('we BUILD');
    expect(controller.getActiveClause()!.segments.find((s) => s.raw === 'build')).toMatchObject({
      text: 'BUILD',
      uncertain: false,
    });
  });

  it('un-freezes mid-sentence confirmed 证据 ("vgjude" -> "vgjudezvhzmm") when right context grows and flips to 整句', async () => {
    // 1. Unit check: 证据 confirmed at 0.92 with only '的' (1 char < 2) OR even '的了' (2 chars)
    const segsShort = [
      {
        id: 'seg-0',
        raw: 'vgju',
        text: '证据',
        alternatives: ['证据', '整句', '政局'],
        uncertain: false,
        userLocked: false,
        lang: 'zh' as const,
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.92,
        aiHadRightContext: true,
        aiRightContextLen: 1,
      },
      { id: 'seg-1', raw: 'de', text: '的', alternatives: ['的'], uncertain: false, userLocked: false, lang: 'zh' as const },
    ];
    expect(isSettledAiSegment(segsShort[0], 0, 2, segsShort)).toBe(false);

    // Suppose 2 right chars existed ("的里", rightLen = 2) -> settled while unchanged
    const segs2 = [
      { ...segsShort[0], aiRightContextLen: 2 },
      segsShort[1],
      { id: 'seg-2', raw: 'li', text: '里', alternatives: ['里'], uncertain: false, userLocked: false, lang: 'zh' as const },
    ];
    expect(isSettledAiSegment(segs2[0], 0, 3, segs2)).toBe(true);

    // Now 最后面 arrives (rightLen = 4 > 2): un-frozen AND oscillation hysteresis lets 整句 win at 0.80 < 0.92 + 0.12!
    const segsGrown = [
      { ...segsShort[0], aiRightContextLen: 2 },
      segsShort[1],
      { id: 'seg-2', raw: 'zvhz', text: '最后', alternatives: ['最后'], uncertain: false, userLocked: false, lang: 'zh' as const },
      { id: 'seg-3', raw: 'mm', text: '面', alternatives: ['面'], uncertain: false, userLocked: false, lang: 'zh' as const },
    ];
    expect(isSettledAiSegment(segsGrown[0], 0, 4, segsGrown)).toBe(false);
    const grownReq = makeReq(segsGrown);
    expect(
      parseOpenJevResponse(
        {
          answers: {
            'seg-0': { type: 'choice', answer: '整句', confidence: 0.80, probabilities: { 证据: 0.12, 整句: 0.80 } },
          },
        },
        grownReq,
        0.55
      )
    ).toEqual([
      {
        segmentId: 'seg-0',
        newText: '整句',
        reason: 'openjev-direct-readout',
        confidence: 0.8,
        probabilities: { 整句: 0.8, 证据: 0.12 },
      },
    ]);

    // 2. Controller E2E: pause at "vgjude", then finish "zvhzmm" -> un-freezes & flips to "整句的最后面"
    document.body.innerHTML = `<input id="vg-input" type="text" />`;
    const reqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        reqs.push(req);
        const rawJoined = req.segments.map((s) => s.raw).join('');
        if (rawJoined === 'vgjude') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: [{ segmentId: 'seg-0', text: '证据', confidence: 0.92 }],
          };
        }
        if (req.spanCandidates?.some((sp) => sp.alternatives.includes('整句的最后面'))) {
          const sp = req.spanCandidates.find((s) => s.alternatives.includes('整句的最后面'))!;
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            spanPatches: [
              {
                spanId: sp.spanId,
                startSegIndex: sp.startSegIndex,
                endSegIndex: sp.endSegIndex,
                newText: '整句的最后面',
                newSegments: sp.alternativeSegments?.['整句的最后面'],
                confidence: 0.89,
              },
            ],
            patches: [],
            pass2Chained: true,
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('vg-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(input, 'vgjude');
    expect(input.value).toBe('证据的');
    await waitFor(() => Boolean(controller?.getActiveClause()?.segments[0]?.aiPass2Verified));
    expect(controller.getActiveClause()!.segments[0].aiRightContextLen).toBe(1);

    typeString(input, 'zvhzmm');
    await waitFor(() => input.value === '整句的最后面');
    expect(input.value).toBe('整句的最后面');
  });

  it('triggers at most 1 bounded Pass-2 neighbor follow-up after Pass-2 patch ("安推个" -> "按退格") or manual ReselectBar confirm on committed clause', async () => {
    document.body.innerHTML = `<input id="followup-input" type="text" /><div id="ce-edit" contenteditable="true"></div>`;

    // Part A: Pass 2 patches seg-0 ("安"->"按") -> schedules ONE bounded follow-up (skipSpanResegment=true)
    // which patches seg-1 ("推"->"退"), and does NOT loop even if seg-1 returned a patch!
    const partAReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        partAReqs.push(req);
        if (partAReqs.length === 1) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: 'seg-0', newText: '按', confidence: 0.88 }],
            confirmations: [{ segmentId: 'seg-1', text: '推', confidence: 0.86 }],
          };
        }
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [{ segmentId: 'seg-1', newText: '退', confidence: 0.87 }],
        };
      },
    });
    await controller.init();

    const input = document.getElementById('followup-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(input, 'antvge');
    expect(input.value).toBe('安推个');

    await waitFor(() => input.value === '按退个');
    await new Promise((r) => setTimeout(r, 40));
    expect(input.value).toBe('按退个');
    expect(partAReqs.length).toBe(2);
    expect(partAReqs[1].skipSpanResegment).toBe(true);
    expect(partAReqs[1].segments[0].text).toBe('按');

    // Part B: confirmPreviewSession (dirty manual edit) commits activeClause & schedules 1 bounded Pass-2 follow-up
    // while deferring if user resumes typing immediately on contenteditable.
    controller.destroy();
    const partBReqs: RescoreRequest[] = [];
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 35,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 120,
      },
      rescoreTransport: async (req) => {
        partBReqs.push(req);
        const geSeg = req.segments.find((s) => s.raw === 'ge');
        if (geSeg && geSeg.text === '个') {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: geSeg.id, newText: '格', confidence: 0.89 }],
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const ce = document.getElementById('ce-edit') as HTMLDivElement;
    ce.focus();
    ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(ce, 'antvge');
    expect(ce.textContent).toBe('安推个');

    // Move caret to seg-0 ('安'), open ReselectBar & select next candidate via Alt+ArrowDown, then confirm via Enter
    const sel = window.getSelection()!;
    const textNode = ce.firstChild!;
    sel.collapse(textNode, 0);
    document.dispatchEvent(new Event('selectionchange'));
    fireKey(ce, 'ArrowDown', { altKey: true });
    const chosenText = ce.textContent!;
    expect(chosenText).not.toBe('安推个');
    fireKey(ce, 'Enter'); // confirmPreviewSession (dirty=true) commits activeClause!
    expect(controller.getActiveClause()).toBeNull();

    // Move caret after the committed clause ('案推个'), immediately type 'le' into a fresh clause -> must not hijack typing!
    const afterConfirmNode = ce.firstChild!;
    sel.collapse(afterConfirmNode, chosenText.length);
    document.dispatchEvent(new Event('selectionchange'));
    typeString(ce, 'le');
    expect(ce.textContent).toBe(`${chosenText}了`);

    // Wait for idle deferral & bounded follow-up patch to land on committed clause cleanly (without looping)
    await waitFor(
      () => partBReqs.some((r) => r.skipSpanResegment === true) && (ce.textContent?.includes('格') ?? false),
      80,
      15
    );
    await new Promise((r) => setTimeout(r, 40));
    const followUpReqs = partBReqs.filter((r) => r.skipSpanResegment === true);
    expect(followUpReqs.length).toBe(1);
    expect(followUpReqs[0].segments[0].userLocked).toBe(true);
    expect(ce.textContent).toBe(`${chosenText.slice(0, 2)}格了`);
  });

  it('prunes well-anchored right-growth re-evals (rightLen >= 5), bounds Pass 3 to radius <= 2, and attaches optional clause_id', async () => {
    // 1. isSettledAiSegment right-growth hysteresis: >= 5 right chars at >= 0.90 & !uncertain stays settled
    const baseSeg = {
      id: 'seg-0',
      raw: 'vgju',
      text: '证据',
      alternatives: ['证据', '整句'],
      uncertain: false,
      userLocked: false,
      lang: 'zh' as const,
      aiResolved: true,
      aiPass2Verified: true,
      aiConfidence: 0.94,
      aiHadRightContext: true,
      aiRightContextLen: 5,
    };
    const grownSegs = [
      baseSeg,
      { id: 'seg-1', raw: 'yijb', text: '已经', alternatives: ['已经'], uncertain: false, userLocked: false, lang: 'zh' as const },
      { id: 'seg-2', raw: 'fauv', text: '发生', alternatives: ['发生'], uncertain: false, userLocked: false, lang: 'zh' as const },
      { id: 'seg-3', raw: 'bmhx', text: '变化', alternatives: ['变化'], uncertain: false, userLocked: false, lang: 'zh' as const },
      { id: 'seg-4', raw: 'le', text: '了', alternatives: ['了'], uncertain: false, userLocked: false, lang: 'zh' as const },
    ];
    expect(isSettledAiSegment(baseSeg, 0, grownSegs.length, grownSegs)).toBe(true);
    // Uncertain or < 0.90 confidence still un-freezes on right growth
    expect(isSettledAiSegment({ ...baseSeg, uncertain: true }, 0, grownSegs.length, grownSegs)).toBe(false);
    expect(isSettledAiSegment({ ...baseSeg, aiConfidence: 0.88 }, 0, grownSegs.length, grownSegs)).toBe(false);
    // < 5 previous right chars still un-freezes
    expect(isSettledAiSegment({ ...baseSeg, aiRightContextLen: 4 }, 0, grownSegs.length, grownSegs)).toBe(false);
    // Backspacing below 2 right chars un-freezes even if previously well-anchored
    expect(isSettledAiSegment(baseSeg, 0, 2, [baseSeg, grownSegs[4]])).toBe(false);

    // 2. Optional clause_id: omitted when absent, attached when clauseId present
    const unverifiedSeg1 = { ...grownSegs[1], alternatives: ['已经', '以经'] };
    const reqNoClause = makeReq([baseSeg, unverifiedSeg1]);
    expect(buildOpenJevRequest(reqNoClause, 'openjev-local', true)?.clause_id).toBeUndefined();
    const reqWithClause = makeReq([baseSeg, unverifiedSeg1], {
      clauseId: 'clause_abc_1',
      spanCandidates: [
        {
          spanId: 'span:0..1',
          startSegIndex: 0,
          endSegIndex: 1,
          raw: 'vgjuyijb',
          currentText: '证据已经',
          alternatives: ['证据已经', '整句已经'],
        },
      ],
    });
    expect(buildOpenJevRequest(reqWithClause, 'openjev-local', true)?.clause_id).toBe('clause_abc_1');
    expect(buildOpenJevSpanRequest(reqWithClause, 'openjev-local')?.clause_id).toBe('clause_abc_1');

    // 3. Pass 3 radius <= 2: patching seg-4 leaves settled seg-0 (dist 4) & seg-1 (dist 3) settled,
    //    while resetting settled seg-2 (dist 2) and seg-3 (dist 1) for Pass 3!
    document.body.innerHTML = `<input id="p3-input" type="text" />`;
    const passReqs: Array<{ skipSpan?: boolean; qKeys: string[] }> = [];
    let callCount = 0;
    let patchedIdx = -1;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: async (req) => {
        callCount++;
        const oj = buildOpenJevRequest(req, 'openjev-local', true);
        const qKeys = Object.keys(oj?.questions ?? {});
        passReqs.push({ skipSpan: req.skipSpanResegment, qKeys });
        if (callCount === 1) {
          patchedIdx = req.segments.findIndex((s) => s.raw === 'code');
          expect(patchedIdx).toBeGreaterThanOrEqual(4);
          // Confirm seg-0..seg-(patchedIdx-1) at >= 0.90 (settled!) and patch target seg -> triggers Pass 3!
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [{ segmentId: req.segments[patchedIdx].id, newText: 'code', confidence: 0.92 }],
            confirmations: req.segments.slice(0, patchedIdx).map((s) => ({
              segmentId: s.id,
              text: s.text,
              confidence: 0.87,
            })),
          };
        }
        return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
      },
    });
    await controller.init();

    const input = document.getElementById('p3-input') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(input, 'jbtmwomfvijptclncodewomf');
    await waitFor(() => passReqs.length >= 2);
    await new Promise((r) => setTimeout(r, 40));

    expect(passReqs.length).toBe(2);
    expect(passReqs[1].skipSpan).toBe(true);
    // Settled segments at distance > 2 from patchedIdx were NOT reset/re-queried;
    // settled multi-option neighbors within radius <= 2 WERE reset and re-evaluated!
    for (let i = 0; i < patchedIdx - 2; i++) {
      expect(passReqs[1].qKeys).not.toContain(`seg-${i}`);
    }
    expect(passReqs[1].qKeys).toContain(`seg-${patchedIdx - 2}`);
    expect(passReqs[1].qKeys).toContain(`seg-${patchedIdx - 1}`);
  });

  describe('v0.6.0 GEN-301 Unanchored Homograph Guard, Serialized Queue & Retroactive Cross-Clause Retry', () => {
    it('keeps unanchored UI homograph uncertain=true, unfrozen in isSettledAiSegment, clears stray spaceBefore on UI->是 flip, and skips Pass 3 >= 0.90', async () => {
      document.body.innerHTML = `<input id="hg-input" type="text" />`;
      const payloads: Array<{ oj: ReturnType<typeof buildOpenJevRequest> }> = [];
      let round = 0;

      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          round++;
          const oj = buildOpenJevRequest(req, 'openjev-local', true);
          payloads.push({ oj });
          if (round === 1) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              patches: [{ segmentId: 'seg-1', newText: 'UI', confidence: 0.91 }],
              confirmations: [{ segmentId: 'seg-0', text: '我们', confidence: 0.96 }],
            };
          }
          const uiSeg = req.segments.find((s) => s.raw === 'ui');
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: uiSeg && uiSeg.text === 'UI' ? [{ segmentId: uiSeg.id, newText: '是', confidence: 0.93 }] : [],
          };
        },
      });
      await controller.init();

      const input = document.getElementById('hg-input') as HTMLInputElement;
      input.focus();
      input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Type "womfui" -> Patch seg-1 -> UI without right context; seg-0 >= 0.95 skips Pass 3
      typeString(input, 'womfui');
      await waitFor(() => input.value === '我们 UI' && round === 1);
      await new Promise((r) => setTimeout(r, 35));
      expect(round).toBe(1);
      const seg1AfterR1 = controller.getActiveClause()!.segments[1];
      expect(seg1AfterR1.uncertain).toBe(true);
      expect(seg1AfterR1.aiHadRightContext).toBe(false);
      // Unanchored homograph is NEVER frozen by isSettledAiSegment until rightLen >= 5 && conf >= 0.90
      expect(
        isSettledAiSegment(seg1AfterR1, 1, 2, controller.getActiveClause()!.segments)
      ).toBe(false);

      // Growing right context ("以后") flips UI -> 是 and strips stray spaceBefore on 以后!
      typeString(input, 'yihz');
      await waitFor(() => input.value === '我们是以后' && round >= 2);
      expect(input.value).toBe('我们是以后');
      expect(controller.getActiveClause()!.segments[2].spaceBefore).toBe(false);
    });

    it('serializes OpenJev requests in controller queue reading fresh leftContext at dispatch time, converges partial right context, and stops once well-anchored (>= 5 chars)', async () => {
      document.body.innerHTML = `<textarea id="q-area"></textarea>`;
      const area = document.getElementById('q-area') as HTMLTextAreaElement;
      const recorded: Array<{ clauseId?: string; leftContext: string; trailingContext?: string }> = [];
      let inFlight = 0;
      let maxInFlight = 0;
      let resolveEntered!: () => void;
      const firstCallEntered = new Promise<void>((resolve) => {
        resolveEntered = resolve;
      });
      let releaseFirstCall: (() => void) | undefined;
      const queueController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          inFlight++;
          maxInFlight = Math.max(maxInFlight, inFlight);
          const callIdx = recorded.length;
          recorded.push({
            clauseId: req.clauseId,
            leftContext: req.leftContext,
            trailingContext: req.trailingContext,
          });
          if (callIdx === 0) {
            await new Promise<void>((resolveRelease) => {
              releaseFirstCall = resolveRelease;
              resolveEntered();
            });
          } else {
            await new Promise((r) => setTimeout(r, 10));
          }
          inFlight--;

          const viiuSeg = req.segments.find((s) => s.raw === 'viiu');
          if (viiuSeg && callIdx === 0) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 20,
              patches: [{ segmentId: viiuSeg.id, newText: '直出', confidence: 0.78 }],
            };
          }
          if (viiuSeg && req.trailingContext && req.trailingContext.includes('很多')) {
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 20,
              patches: [{ segmentId: viiuSeg.id, newText: '指出', confidence: 0.94 }],
            };
          }
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 20,
            patches: [],
            confirmations: req.segments.map((s) => ({ segmentId: s.id, text: s.text, confidence: 0.95 })),
          };
        },
      });
      controller = queueController;
      await queueController.init();

      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Type Clause 1 ("viiu ") and hold its OpenJev call in-flight, then commit Clause 2 ("hfdo ")
      typeString(area, 'viiu ');
      await firstCallEntered;
      typeString(area, 'hfdo ');
      // Ensure C2's commit rescore timer has queued behind C1 before releasing C1
      await new Promise((r) => setTimeout(r, 25));
      releaseFirstCall?.();
      await waitFor(() => recorded.length >= 3 && area.value === '指出 很多 ');

      expect(maxInFlight).toBe(1);
      // Clause 2 waited behind in-flight Clause 1 and read patched DOM ("直出 ") as leftContext at dispatch time!
      const c2Call = recorded.find((r) => r.clauseId !== recorded[0].clauseId);
      expect(c2Call).toBeDefined();
      expect(c2Call!.leftContext).toContain('直出');
      // Cross-clause retry ran on Clause 1 with trailingContext containing "很多" and flipped 直出 -> 指出
      expect(recorded.some((r) => r.clauseId === recorded[0].clauseId && r.trailingContext?.includes('很多'))).toBe(true);
      expect(area.value).toBe('指出 很多 ');

      // Partial right context ("很多", len=2 < 5) is not yet well-anchored, so growing to "很多 我们"
      // (len=4 < 5) and "很多 我们 今天" (len=6 >= 5) converges Clause 1 to settled, after which
      // additional clauses do NOT re-retry Clause 1.
      const countBeforeC3 = recorded.length;
      typeString(area, 'womf ');
      await waitFor(() =>
        recorded
          .slice(countBeforeC3)
          .some((r) => r.clauseId === recorded[0].clauseId && (r.trailingContext?.includes('我们') ?? false))
      );
      await new Promise((r) => setTimeout(r, 40));

      const countBeforeC4 = recorded.length;
      typeString(area, 'jbtm ');
      await waitFor(() =>
        recorded
          .slice(countBeforeC4)
          .some((r) => r.clauseId === recorded[0].clauseId && (r.trailingContext?.includes('今天') ?? false))
      );
      await new Promise((r) => setTimeout(r, 40));

      const countAfterAnchored = recorded.length;
      typeString(area, 'kdui ');
      await waitFor(() => recorded.length > countAfterAnchored);
      await new Promise((r) => setTimeout(r, 40));
      const c1RetriesAfterAnchored = recorded
        .slice(countAfterAnchored)
        .filter((r) => r.clauseId === recorded[0].clauseId);
      expect(c1RetriesAfterAnchored.length).toBe(0);
    });

    it('drains newly enqueued jobs after clearRescoreJobQueue() while an old-epoch job is still settling', async () => {
      const area = document.createElement('textarea');
      document.body.appendChild(area);

      let releaseFirstCall: () => void = () => {};
      let firstCallResolveEntered: () => void = () => {};
      const firstCallEntered = new Promise<void>((resolve) => {
        firstCallResolveEntered = resolve;
      });
      const recorded: RescoreRequest[] = [];
      let callCount = 0;

      const queueController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 5,
        },
        rescoreTransport: async (req) => {
          callCount += 1;
          recorded.push(req);
          if (callCount === 1) {
            firstCallResolveEntered();
            await new Promise<void>((resolve) => {
              releaseFirstCall = resolve;
            });
          }
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
          };
        },
      });
      controller = queueController;
      await queueController.init();

      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      typeString(area, 'womf ');
      await firstCallEntered;

      // Clear queue (bumping epoch) while job 1 is still in-flight, then enqueue job 2 before job 1 settles
      (queueController as unknown as { clearRescoreJobQueue: () => void }).clearRescoreJobQueue();
      typeString(area, 'hfdo ');
      await new Promise((r) => setTimeout(r, 25));

      releaseFirstCall();
      await waitFor(() => recorded.some((r) => r.segments.map((s) => s.raw).join('') === 'hfdo'));
      expect(recorded.some((r) => r.segments.map((s) => s.raw).join('') === 'hfdo')).toBe(true);
    });

    it('buildChineseSpanCandidates does not merge segments across suppressedSpaceBefore: true', () => {
      const decoder = new JointDecoder(lexicon);
      const segs = decoder.decodeClause(
        [
          { kind: 'word', raw: 'ui' },
          { kind: 'space', raw: ' ', suppressSpace: true },
          { kind: 'word', raw: 'yihz' },
        ],
        {
          spanPriors: [
            {
              start: 0,
              end: 2,
              raw: 'ui',
              text: '是',
              lang: 'zh',
              confidence: 0.92,
              pass2Verified: true,
            },
          ],
        }
      );

      expect(segs.length).toBe(2);
      expect(segs[0].text).toBe('是');
      expect(segs[1].text).toBe('以后');
      expect(segs[1].spaceBefore).toBe(false);
      expect(segs[1].suppressedSpaceBefore).toBe(true);

      const spans = decoder.buildChineseSpanCandidates(segs);
      expect(spans.some((sp) => sp.startSegIndex <= 0 && sp.endSegIndex >= 1)).toBe(false);
    });

    it('applySettings switching aiBackend from openjev to heuristic clears rescoreJobQueue and lastBackendUsed', async () => {
      const area = document.createElement('textarea');
      document.body.appendChild(area);

      let releaseSecondCall: () => void = () => {};
      let secondCallResolveEntered: () => void = () => {};
      const secondCallEntered = new Promise<void>((resolve) => {
        secondCallResolveEntered = resolve;
      });
      let callCount = 0;

      const queueController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 5,
        },
        rescoreTransport: async (req) => {
          callCount += 1;
          if (callCount === 2) {
            secondCallResolveEntered();
            await new Promise<void>((resolve) => {
              releaseSecondCall = resolve;
            });
          }
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
          };
        },
      });
      controller = queueController;
      await queueController.init();

      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Complete 1st call so lastBackendUsed becomes 'openjev'
      typeString(area, 'womf ');
      await waitFor(() => callCount >= 1);

      // Hold 2nd call in-flight, then queue a 3rd job behind it
      typeString(area, 'hfdo ');
      await secondCallEntered;
      typeString(area, 'yzhf ');
      await new Promise((r) => setTimeout(r, 25));

      const internal = queueController as unknown as {
        rescoreJobQueue: unknown[];
        lastBackendUsed?: string;
      };
      expect(internal.rescoreJobQueue.length).toBeGreaterThan(0);
      expect(internal.lastBackendUsed).toBe('openjev');

      queueController.applySettings({
        ...DEFAULT_SETTINGS,
        defaultActive: true,
        aiBackend: 'heuristic',
      });

      expect(internal.rescoreJobQueue.length).toBe(0);
      expect(internal.lastBackendUsed).toBeUndefined();

      releaseSecondCall();
    });

    it('Task B: Chrome controller never injects QWERTY neighbor substitutions (e.g. b -> n/v/g/h or a/q) into L1 or OpenJev', async () => {
      document.body.innerHTML = `<textarea id="no-nb-area"></textarea>`;
      const area = document.getElementById('no-nb-area') as HTMLTextAreaElement;
      const recordedReqs: RescoreRequest[] = [];
      const noNbController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          recordedReqs.push(req);
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
          };
        },
      });
      controller = noNbController;
      await noNbController.init();

      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Typing "uurufq" on Chrome desktop physical keyboard must NOT inject '输入法'
      typeString(area, 'uurufq');
      await new Promise((r) => setTimeout(r, 30));
      expect(area.value).toBe('uurufq');
      for (const r of recordedReqs) {
        expect(
          r.spanCandidates?.some((sp) => sp.alternatives.includes('输入法')) ?? false
        ).toBe(false);
      }

      // Typing "bm" (bian) + "womf" must NOT inject 'nm' (nian) neighbor alternatives into OpenJev slots
      fireKey(area, 'Enter');
      area.value = '';
      area.setSelectionRange(0, 0);
      recordedReqs.length = 0;
      const nianOnly = new Set(
        (lexicon.chars['nm'] ?? [])
          .map(([c]) => c)
          .filter((c) => !(lexicon.chars['bm'] ?? []).some(([bc]) => bc === c))
      );
      typeString(area, 'bmwomf');
      await waitFor(() => recordedReqs.length >= 1);
      const bmSeg = recordedReqs.flatMap((r) => r.segments).find((s) => s.raw === 'bm');
      if (bmSeg) {
        for (const alt of bmSeg.alternatives) {
          expect(nianOnly.has(alt)).toBe(false);
        }
      }
    });

    it('Task A.1 + A.2: Chrome post-edit pick keeps unedited neighbors unlocked, runs forceFromUserEdit stabilize with trailingContext, and propagates +-2 same-sentence clauses stopping at period', async () => {
      document.body.innerHTML = `<textarea id="prop-area"></textarea>`;
      const area = document.getElementById('prop-area') as HTMLTextAreaElement;
      const recordedReqs: Array<{
        clauseId?: string;
        leftContext: string;
        trailingContext?: string;
        stabilizeMode?: boolean;
        segments: Array<{ id: string; raw: string; text: string; userLocked?: boolean }>;
      }> = [];
      const propController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          recordedReqs.push({
            clauseId: req.clauseId,
            leftContext: req.leftContext,
            trailingContext: req.trailingContext,
            stabilizeMode: req.stabilizeMode,
            segments: req.segments.map((s) => ({
              id: s.id,
              raw: s.raw,
              text: s.text,
              userLocked: s.userLocked,
            })),
          });
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: req.segments.map((s) => ({
              segmentId: s.id,
              text: s.text,
              confidence: 0.96,
            })),
          };
        },
      });
      controller = propController;
      await propController.init();

      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Sentence 1: "我们。" (ends with period -> must NOT be propagated into!)
      // Sentence 2: "womf uijm viui" across 3 space-separated clauses -> "我们 时间 知识"
      typeString(area, 'womf.womf uijm viui ');
      await waitFor(() => recordedReqs.length >= 3);
      await new Promise((r) => setTimeout(r, 40));

      const beforePickCount = recordedReqs.length;
      expect(area.value).toContain('我们。');

      // Place caret at first char of "时间" (C2), pick an alternate char via Shift + ArrowDown + Enter
      const targetPos = area.value.indexOf('时间');
      expect(targetPos).toBeGreaterThan(0);
      area.setSelectionRange(targetPos, targetPos);
      fireKey(area, 'Shift');
      const bar = propController.getReselectBar();
      expect(bar.isVisible()).toBe(true);
      fireKey(area, 'ArrowDown');
      fireKey(area, 'Enter');

      // Wait for post-edit follow-up + bounded same-sentence propagation
      await waitFor(() => recordedReqs.length >= beforePickCount + 2, 60, 20);
      await new Promise((r) => setTimeout(r, 60));

      const postEditReqs = recordedReqs.slice(beforePickCount);
      // Edited clause C2 (containing "时间"'s edited neighbor) ran with stabilizeMode + trailingContext!
      const editedClauseReq = postEditReqs.find(
        (r) =>
          r.stabilizeMode === true &&
          (r.trailingContext?.includes('只是') ?? false) &&
          r.segments.some((s) => s.raw === 'ui' && s.userLocked === true)
      );
      expect(editedClauseReq).toBeDefined();
      // Neighbor char 'jm' in the edited clause was NOT locked by the single-char edit!
      const jmSeg = editedClauseReq!.segments.find((s) => s.raw === 'jm');
      expect(jmSeg).toBeDefined();
      expect(jmSeg!.userLocked).not.toBe(true);

      // Adjacent same-sentence clause C3 ("只是") propagated with refreshed leftContext and NO Sentence-1 C0 leak!
      expect(
        postEditReqs.some(
          (r) =>
            r.segments.some((s) => s.text === '只是' || s.raw === 'viui') &&
            r.stabilizeMode === true
        )
      ).toBe(true);
      // Sentence 1 ("我们。") before '。' was NEVER re-sent because propagation stops at sentence punct
      const s1Resent = postEditReqs.some(
        (r) => r.leftContext === '' && r.segments.some((s) => s.text === '我们')
      );
      expect(s1Resent).toBe(false);
    });

    it('Task A.3: Chrome mid-sentence native Backspace widens sentence window, preserves surviving userLocked pins, and runs stabilize OpenJev', async () => {
      document.body.innerHTML = `<textarea id="mid-del-area"></textarea>`;
      const area = document.getElementById('mid-del-area') as HTMLTextAreaElement;
      const recordedReqs: Array<{
        leftContext: string;
        trailingContext?: string;
        stabilizeMode?: boolean;
        segments: Array<{ raw: string; text: string; userLocked?: boolean }>;
      }> = [];
      const midController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          recordedReqs.push({
            leftContext: req.leftContext,
            trailingContext: req.trailingContext,
            stabilizeMode: req.stabilizeMode,
            segments: req.segments.map((s) => ({
              raw: s.raw,
              text: s.text,
              userLocked: s.userLocked,
            })),
          });
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
            confirmations: req.segments.map((s) => ({
              segmentId: s.id,
              text: s.text,
              confidence: 0.95,
            })),
          };
        },
      });
      controller = midController;
      await midController.init();

      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Type "我们。今天去公司开会 "
      typeString(area, 'womf.jbtmqugssikshk ');
      await waitFor(() => recordedReqs.length >= 2);
      await new Promise((r) => setTimeout(r, 40));

      // Lock first char of "今天" manually via ReselectBar (ArrowDown changes selection so dirty=true locks it)
      const jinIdx = area.value.indexOf('今');
      expect(jinIdx).toBeGreaterThan(0);
      area.setSelectionRange(jinIdx, jinIdx);
      fireKey(area, 'Shift');
      const bar = midController.getReselectBar();
      fireKey(area, 'ArrowDown');
      const lockedText = bar.getState().candidates[bar.getState().selectedIndex];
      fireKey(area, 'Enter');
      await new Promise((r) => setTimeout(r, 40));

      // Move caret after "去" in "今天去公司开会 ", simulate native collapsed Backspace deleting "去"
      const delPos = area.value.indexOf('去') + 1;
      expect(delPos).toBeGreaterThan(jinIdx + 1);
      const countBeforeDel = recordedReqs.length;
      area.setSelectionRange(delPos, delPos);
      fireKey(area, 'Backspace');
      area.value = area.value.slice(0, delPos - 1) + area.value.slice(delPos);
      area.setSelectionRange(delPos - 1, delPos - 1);
      area.dispatchEvent(new Event('input', { bubbles: true }));

      await waitFor(() => recordedReqs.length > countBeforeDel, 60, 20);
      const postDelReqs = recordedReqs.slice(countBeforeDel);
      const winReq = postDelReqs.find((r) => r.segments.length >= 1);
      expect(winReq).toBeDefined();
      expect(winReq!.stabilizeMode).toBe(true);
      // Surviving locked char (from before deletion) stayed userLocked!
      const lockedSeg = winReq!.segments.find((s) => s.text.includes(lockedText) && s.userLocked === true);
      expect(lockedSeg).toBeDefined();
    });

    it('Findings #2a/#2b/#2c/#2d: mid-sentence active rescore expands chained spanPatches, preserves activeClause anchor/caret, keeps downstream clauses on shrink, and preserves surviving pins', async () => {
      document.body.innerHTML = `<textarea id="mid-active-fix-area"></textarea>`;
      const area = document.getElementById('mid-active-fix-area') as HTMLTextAreaElement;

      let sentMidReq: RescoreRequest | null = null;
      const midActiveController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          const joined = req.segments.map((s) => s.text).join('');
          if (joined === '指出我们今天' && !sentMidReq) {
            sentMidReq = req;
            const leftIdx = req.segments.findIndex((s) => s.text === '指出');
            const rightIdx = req.segments.findIndex((s) => s.text === '今天');
            expect(leftIdx).toBeGreaterThanOrEqual(0);
            expect(rightIdx).toBeGreaterThan(leftIdx);
            // #2a: left span expands 1 segment ("指出") -> 2 segments ("直","出") via normalizeSpanPatchItems,
            //      then chained Pass-2 patches seg-1 ("出" -> "处").
            // #2b/#2c: right span ("今天", 2 chars) shrinks to 1 char ("今"), testing totalDelta = -1
            //          while mid ("我们") stays intact and caret excludes rightText length change!
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              pass2Chained: true,
              spanPatches: [
                {
                  spanId: 'span_left',
                  startSegIndex: leftIdx,
                  endSegIndex: leftIdx,
                  newText: '直出',
                  confidence: 0.94,
                  newSegments: [{ raw: 'viiu', text: '直出', isDictPhrase: false }],
                },
                {
                  spanId: 'span_right',
                  startSegIndex: rightIdx,
                  endSegIndex: rightIdx,
                  newText: '今',
                  confidence: 0.92,
                },
              ],
              patches: [{ segmentId: `seg-${leftIdx + 1}`, newText: '处', confidence: 0.96 }],
            };
          }
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches: [],
          };
        },
      });
      controller = midActiveController;
      await midActiveController.init();

      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // Build "指出今天。末尾" with downstream history clause at offset 5..7 ('末尾')
      typeString(area, 'viiujbtm.moww');
      fireKey(area, 'Enter');
      await new Promise((r) => setTimeout(r, 30));
      expect(area.value).toBe('指出今天。末尾');

      // Pin '我' in a surviving pin map inside [0..6) AND verify downstream '末尾' stays at anchor 5 -> 4
      const internal = midActiveController as unknown as {
        clauseHistory: WeakMap<HTMLElement, Array<{ anchorOffset: number; renderedText: string }>>;
        getBlockPinMap: (
          host: HTMLElement,
          block: HTMLElement | null,
          create?: boolean
        ) => Map<number, string> | null;
      };
      const tailClause = internal
        .clauseHistory.get(area)
        ?.find((c) => c.renderedText.includes('末尾'));
      expect(tailClause).toBeDefined();
      const tailAnchorBefore = tailClause!.anchorOffset;

      // Move caret between '指出' (offset 2) and '今天' and type 'womf' -> '我们' (mid activeClause!)
      area.setSelectionRange(2, 2);
      document.dispatchEvent(new Event('selectionchange'));
      typeString(area, 'womf');
      expect(area.value).toBe('指出我们今天。末尾');
      expect(midActiveController.getActiveClause()?.renderedText).toBe('我们');

      // Lock '我' (segment 0 of activeClause, offset 2) so it is a surviving pin inside [winStart..winEnd)
      midActiveController.getActiveClause()!.segments[0].userLocked = true;
      midActiveController.getActiveClause()!.segments[0].pinnedChars = { 0: '我' };
      internal.getBlockPinMap(area, null, true)!.set(2, '我');

      await waitFor(() => area.value === '直处我们今。末尾', 60, 20);
      expect(sentMidReq).not.toBeNull();
      // #2a: Pass-1 normalizeSpanPatchItems + chained Pass-2 segment IDs applied cleanly ('直处')
      expect(area.value).toBe('直处我们今。末尾');
      // #2b: activeClause stayed non-empty at anchorOffset 2 and caret stays right after '我们' (offset 4),
      //      NOT shifted by rightText shrink (-1) or reset to 0!
      const activeAfter = midActiveController.getActiveClause();
      expect(activeAfter).not.toBeNull();
      expect(activeAfter!.renderedText).toBe('我们');
      expect(activeAfter!.segments.length).toBeGreaterThan(0);
      expect(activeAfter!.anchorOffset).toBe(2);
      expect(area.selectionStart).toBe(4);
      // #2c: untouched downstream clause ('末尾') was NOT pruned when window shrank, and shifted by totalDelta (-1)
      const histAfter = internal.clauseHistory.get(area) ?? [];
      expect(histAfter.includes(tailClause!)).toBe(true);
      expect(tailClause!.anchorOffset).toBe(tailAnchorBefore + 2 - 1); // +2 from '我们', -1 from '今天'->'今'
      // #2d: surviving pin '我' at offset 2 inside [winStart..winEnd) was NOT wiped!
      expect(internal.getBlockPinMap(area, null, false)?.get(2)).toBe('我');
    });

    it('Findings #8a/#8b/#8c/#10: Chrome pin tracking avoids double-shift on collapsed delete, avoids re-shifting internal/split pins, prunes partial overlap on deleted-window reconcile, and syncs setTouchMode', async () => {
      document.body.innerHTML = `<textarea id="pin-fix-area"></textarea>`;
      const area = document.getElementById('pin-fix-area') as HTMLTextAreaElement;

      const pinController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'heuristic',
          rescoreDelayMs: 25,
        },
      });
      controller = pinController;
      await pinController.init();

      const internal = pinController as unknown as {
        decoder: JointDecoder;
        clauseHistory: WeakMap<
          HTMLElement,
          Array<{
            anchorOffset: number;
            renderedLength: number;
            renderedText: string;
            segments: DecodedSegment[];
          }>
        >;
        getBlockPinMap: (
          host: HTMLElement,
          block: HTMLElement | null,
          create?: boolean
        ) => Map<number, string> | null;
        scheduleCollapsedDeleteReconcile: (
          host: HTMLElement,
          key: 'Backspace' | 'Delete',
          prePos: { text: string; caretOffset: number },
          preBlock: HTMLElement | null
        ) => void;
        reconcileDeletedMidSentenceWindow: (
          host: HTMLElement,
          block: HTMLElement | null,
          blockText: string,
          caretOffset: number,
          deletedHadCjk: boolean
        ) => void;
      };

      // #10: setTouchMode keeps decoder neighbor-key correction in sync and persists across setLexicon
      expect(internal.decoder.isNeighborKeyCorrectionEnabled()).toBe(false);
      pinController.setTouchMode(true);
      expect(internal.decoder.isNeighborKeyCorrectionEnabled()).toBe(true);
      pinController.setLexicon(lexicon);
      expect(internal.decoder.isNeighborKeyCorrectionEnabled()).toBe(true);
      pinController.setTouchMode(false);
      expect(internal.decoder.isNeighborKeyCorrectionEnabled()).toBe(false);

      area.focus();
      area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      // #8b Part 1: inserting a new clause inside a split history clause extracts & shifts split pins ONCE
      //              (prunes split clause so repeated keystrokes never re-extract/re-shift!)
      typeString(area, 'womfjbtm');
      fireKey(area, 'Enter');
      expect(area.value).toBe('我们今天');
      const hist1 = internal.clauseHistory.get(area)!;
      expect(hist1.length).toBe(1);
      // Pin '天' (index 3 inside '我们今天')
      hist1[0].segments[1].userLocked = true;
      hist1[0].segments[1].pinnedChars = { 1: '天' };

      // Click at offset 2 (between '我们' and '今天') and type 1 syllable ('ni' -> '你'),
      // pin offset 2 ('你'), then continue typing ('hc' -> '你好', 'ba' -> '你好吧')
      area.setSelectionRange(2, 2);
      document.dispatchEvent(new Event('selectionchange'));
      typeString(area, 'ni');
      expect(area.value).toBe('我们你今天');
      // '天' moved from offset 3 -> 4 (3 + 1), NOT corrupted!
      expect(internal.getBlockPinMap(area, null, false)?.get(4)).toBe('天');
      // Original split clause '我们今天' was pruned once extracted
      expect(
        (internal.clauseHistory.get(area) ?? []).some((c) => c.renderedText === '我们今天')
      ).toBe(false);

      // #8b Part 2: typing inside an activeClause that already has an internal pin at offset 2 keeps offset 2 untouched
      internal.getBlockPinMap(area, null, true)!.set(2, '你');
      typeString(area, 'hcba');
      expect(area.value).toBe('我们你好吧今天');
      expect(internal.getBlockPinMap(area, null, false)?.get(2)).toBe('你');
      expect(internal.getBlockPinMap(area, null, false)?.get(6)).toBe('天');

      // #8a: scheduleCollapsedDeleteReconcile with a desynced downstream pinned clause shifts pin ONCE (not twice!)
      fireKey(area, 'Enter');
      area.value = '';
      area.setSelectionRange(0, 0);
      typeString(area, 'womf');
      fireKey(area, 'Enter');
      typeString(area, 'jbtm');
      fireKey(area, 'Enter');
      expect(area.value).toBe('我们今天');
      const hist8a = internal.clauseHistory.get(area)!;
      const jbtmClause = hist8a[hist8a.length - 1];
      jbtmClause.segments[0].userLocked = true;
      jbtmClause.segments[0].pinnedChars = { 0: '今' };
      internal.getBlockPinMap(area, null, true)!.clear();
      internal.getBlockPinMap(area, null, false)!.set(2, '今');

      // Simulate native Backspace deleting '们' (offset 1) AND '天' -> '日' making jbtmClause desynced
      const preText = '我们今天';
      area.value = '我今日';
      area.setSelectionRange(1, 1);
      internal.scheduleCollapsedDeleteReconcile(
        area,
        'Backspace',
        { text: preText, caretOffset: 2 },
        null
      );
      area.dispatchEvent(new Event('input', { bubbles: true }));
      expect(internal.getBlockPinMap(area, null, false)?.get(1)).toBe('今');
      expect(internal.getBlockPinMap(area, null, false)?.has(0)).toBe(false);

      // #8c: reconcileDeletedMidSentenceWindow prunes partially overlapping clauses cleanly
      const segs = pinController['decoder'].decodeClause([{ kind: 'word', raw: 'womfjbtm' }]);
      const partialClause = {
        id: 'partial_test',
        element: area,
        blockElement: null,
        anchorOffset: 2,
        renderedLength: 4,
        renderedText: '今日去公',
        trailingSpace: false,
        tokens: [{ kind: 'word' as const, raw: 'jbriqigs' }],
        segments: segs,
        spans: [{ segmentId: 'seg-0', index: 0, start: 0, end: 4, prefixSpaceLen: 0 }],
        lockedChoices: new Map(),
        ghostKey: '',
        revision: 0,
        aiOverrides: [],
        lastKeystrokeAt: Date.now(),
      };
      const hist8c = internal.clauseHistory.get(area) ?? [];
      hist8c.push(partialClause);
      internal.clauseHistory.set(area, hist8c);
      area.value = '我们去公园';
      internal.reconcileDeletedMidSentenceWindow(area, null, '我们去公园', 2, true);
      const after8c = internal.clauseHistory.get(area) ?? [];
      expect(after8c.some((c) => c.renderedText === '今日去公')).toBe(false);
    });

    it('v0.10.11: preserves glued ASCII options + glueLeft/glueRight flags for OpenJev, updates seg.lang to en on patch, and protects heuristic fallback & UserLexicon', async () => {
      // 1. OOV glued ASCII ("这个值是 myvar" + "se") keeps 'se' in cleanOptionsForSlot & builds glueLeft: true without trailing space
      const dec = new JointDecoder(lexicon);
      const oovSegs = dec.decodeClause([{ kind: 'word', raw: 'se' }], {
        leftContext: '这个值是 myvar',
        trailingContext: ' 的',
      });
      expect(oovSegs[0]?.lang).toBe('zh');
      expect(oovSegs[0]?.uncertain).toBe(true);
      expect(cleanOptionsForSlot(oovSegs[0], 'xiaohe', { allowRawAscii: true })).toContain('se');

      const oovReq: RescoreRequest = {
        requestId: 'glued-oov',
        pageSummary: '',
        domainKind: 'generic',
        leftContext: '这个值是 myvar',
        trailingContext: ' 的',
        segments: oovSegs.map((s) => ({
          id: s.id,
          raw: s.raw,
          text: s.text,
          alternatives: s.alternatives,
          uncertain: s.uncertain,
          userLocked: s.userLocked,
          lang: s.lang,
          spaceBefore: s.spaceBefore,
        })),
        settings: {
          aiBackend: 'openjev',
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
          pinyinScheme: 'xiaohe',
        },
      };
      const ojReq = buildOpenJevRequest(oovReq, 'openjev-local', true);
      expect(ojReq).not.toBeNull();
      const q0 = ojReq!.questions['seg-0'];
      expect(q0).toBeDefined();
      expect(q0.prefix).toBe('这个值是 myvar');
      expect(q0.suffix).toBe('的');
      expect(q0.glueLeft).toBe(true);
      expect(q0.glueRight).toBeUndefined();
      expect(q0.options).toContain('se');

      // Also check "jev" + "的": glueLeft=true and 'de' option retained for OpenJev contrast ("jev 的" vs "jevde")
      const jevDeSegs = dec.decodeClause([{ kind: 'word', raw: 'de' }], {
        leftContext: 'jev',
        trailingContext: '',
      });
      expect(jevDeSegs[0]?.text).toBe('的');
      const jevReq = buildOpenJevRequest(
        {
          ...oovReq,
          requestId: 'glued-jev-de',
          leftContext: 'jev',
          trailingContext: '',
          segments: jevDeSegs.map((s) => ({
            id: s.id,
            raw: s.raw,
            text: s.text,
            alternatives: s.alternatives,
            uncertain: s.uncertain,
            userLocked: s.userLocked,
            lang: s.lang,
            spaceBefore: s.spaceBefore,
          })),
        },
        'openjev-local',
        true
      );
      expect(jevReq?.questions['seg-0']?.prefix).toBe('jev');
      expect(jevReq?.questions['seg-0']?.glueLeft).toBe(true);
      expect(jevReq?.questions['seg-0']?.options).toContain('de');

      // 2. Heuristic rescorer resolves glued "fal" + "se" -> "se" with englishLexicon and NEVER hijacks "jev" + "的" -> "de"
      const falSegs = [
        {
          id: 'seg-0',
          raw: 'se',
          text: '色',
          alternatives: ['色', 'se'],
          uncertain: true,
          userLocked: false,
          lang: 'zh' as const,
          spaceBefore: false,
        },
      ];
      const falPatches = rescoreHeuristically(
        {
          ...oovReq,
          requestId: 'heur-fal',
          leftContext: '这个值是 fal',
          trailingContext: ' 的',
          segments: falSegs,
        },
        { englishLexicon: lexicon.english }
      );
      expect(falPatches).toEqual([
        { segmentId: 'seg-0', newText: 'se', reason: 'heuristic-context' },
      ]);

      const jevHeurPatches = rescoreHeuristically(
        {
          ...oovReq,
          requestId: 'heur-jev',
          leftContext: 'jev',
          trailingContext: '',
          segments: [
            {
              id: 'seg-0',
              raw: 'de',
              text: '的',
              alternatives: ['的', 'de'],
              uncertain: true,
              userLocked: false,
              lang: 'zh',
              spaceBefore: false,
            },
          ],
        },
        { englishLexicon: lexicon.english }
      );
      expect(jevHeurPatches).toEqual([]);

      // 3. Full controller OpenJev pipeline on OOV "这个值是 myvar" + "se": patches '色' -> 'se', sets seg.lang='en', and skips UserLexicon learn
      const ojPayloads: Array<{ req: RescoreRequest; oj: ReturnType<typeof buildOpenJevRequest> }> = [];
      const ojController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          const oj = buildOpenJevRequest(req, 'openjev-local', true);
          ojPayloads.push({ req, oj });
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 4,
            patches: [{ segmentId: 'seg-0', newText: 'se', confidence: 0.96 }],
          };
        },
      });
      await ojController.init();
      const input = document.createElement('input');
      input.type = 'text';
      document.body.appendChild(input);
      try {
        input.value = '这个值是 myvar 的';
        input.setSelectionRange(10, 10);
        input.focus();
        input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        document.dispatchEvent(new Event('selectionchange'));
        typeString(input, 'se');

        await waitFor(() => input.value === '这个值是 myvarse 的');
        expect(ojPayloads.length).toBeGreaterThanOrEqual(1);
        expect(ojPayloads[0]!.oj?.questions['seg-0']?.glueLeft).toBe(true);
        expect(ojPayloads[0]!.oj?.questions['seg-0']?.options).toContain('se');
        expect(ojController.getActiveClause()?.segments[0]?.lang).toBe('en');
        expect(ojController.getActiveClause()?.segments[0]?.isOneDrop).toBeUndefined();
        expect(ojController['userLexicon'].getLearnedCandidates('se')).toEqual([]);
      } finally {
        ojController.destroy();
        input.remove();
      }
    });

    it('[HIGH-3 + HIGH-4] keeps trailingSpace in Chrome OpenJev & flushClauseLearning and prevents false glueLeft on React是 / CPU的 / AI是', async () => {
      // 1. [HIGH-4] getSlotBoundaryAsciiGlue MUST NOT set glueLeft=true on React是, CPU的, AI是,
      //    while keeping glueLeft=true on fal+se and myvar+se.
      const reactShiSegs: RescoreRequest['segments'] = [
        { id: 'seg-0', raw: 'React', text: 'React', lang: 'en', alternatives: ['React'], uncertain: false, userLocked: false, spaceBefore: false },
        { id: 'seg-1', raw: 'ui', text: '是', lang: 'zh', alternatives: ['是', '时', 'UI', 'ui'], uncertain: true, userLocked: false, spaceBefore: false },
      ];
      expect(getSlotBoundaryAsciiGlue(reactShiSegs, '', '', 1)).toEqual({
        glueLeft: false,
        glueRight: false,
      });

      const cpuDeSegs: RescoreRequest['segments'] = [
        { id: 'seg-0', raw: 'CPU', text: 'CPU', lang: 'en', alternatives: ['CPU'], uncertain: false, userLocked: false, spaceBefore: false },
        { id: 'seg-1', raw: 'de', text: '的', lang: 'zh', alternatives: ['的', '得', '地', 'de'], uncertain: false, userLocked: false, spaceBefore: false },
      ];
      expect(getSlotBoundaryAsciiGlue(cpuDeSegs, '', '', 1)).toEqual({
        glueLeft: false,
        glueRight: false,
      });
      expect(
        getSlotBoundaryAsciiGlue(
          [{ raw: 'de', text: '的', lang: 'zh', alternatives: ['的', '得', '地', 'de'], spaceBefore: false }],
          'CPU',
          '',
          0
        )
      ).toEqual({ glueLeft: false, glueRight: false });

      const aiShiIntraSegs: RescoreRequest['segments'] = [
        { id: 'seg-0', raw: 'AI', text: 'AI', lang: 'en', alternatives: ['AI'], uncertain: false, userLocked: false, spaceBefore: false },
        { id: 'seg-1', raw: 'ui', text: '是', lang: 'zh', alternatives: ['是', '时', 'UI', 'ui'], uncertain: false, userLocked: false, spaceBefore: false },
      ];
      expect(getSlotBoundaryAsciiGlue(aiShiIntraSegs, '', '', 1)).toEqual({
        glueLeft: false,
        glueRight: false,
      });
      expect(
        getSlotBoundaryAsciiGlue(
          [{ raw: 'ui', text: '是', lang: 'zh', alternatives: ['是', '时', 'UI', 'ui'], spaceBefore: false }],
          'AI',
          '',
          0
        )
      ).toEqual({ glueLeft: false, glueRight: false });

      // Non-regression: fal+se & myvar+se still set glueLeft=true
      expect(
        getSlotBoundaryAsciiGlue(
          [{ raw: 'se', text: '色', lang: 'zh', alternatives: ['色', 'se', '瑟'], spaceBefore: false }],
          'myvar',
          '',
          0
        )
      ).toEqual({ glueLeft: true, glueRight: false });
      expect(
        getSlotBoundaryAsciiGlue(
          [{ raw: 'se', text: 'se', lang: 'en', alternatives: ['se', '色'], spaceBefore: false }],
          'fal',
          '',
          0
        )
      ).toEqual({ glueLeft: true, glueRight: false });

      // 2. [HIGH-4] markSingleOptionSegmentsVerified marks single-option Chinese slots after CPU cleanly
      const cpuBaSegs: DecodedSegment[] = [
        { id: 'seg-0', raw: 'CPU', text: 'CPU', lang: 'en', alternatives: ['CPU'], selectedIndex: 0, confidence: 1, uncertain: false, userLocked: false, spaceBefore: false },
        { id: 'seg-1', raw: 'ba', text: '把', lang: 'zh', alternatives: ['把', 'ba'], selectedIndex: 0, confidence: 1, uncertain: false, userLocked: false, spaceBefore: false },
      ];
      expect(markSingleOptionSegmentsVerified(cpuBaSegs, 'xiaohe', '', '')).toBe(true);
      expect(cpuBaSegs[1].aiPass2Verified).toBe(true);

      // 3. [HIGH-4] OpenJev prompts for React是 / AI是 preserve boundary space (never ReactUI / AIUI)
      //    and parseOpenJevResponseDetailed preserves the 0.88 homograph floor without right context!
      const baseReq: RescoreRequest = {
        requestId: 'high4-test',
        pageSummary: '',
        domainKind: 'generic',
        leftContext: '',
        segments: reactShiSegs,
        settings: {
          aiBackend: 'openjev',
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
          pinyinScheme: 'xiaohe',
        },
      };
      const reactOj = buildOpenJevRequest(baseReq, 'openjev-local', true);
      expect(reactOj?.questions['seg-1']?.glueLeft).toBeUndefined();
      expect(reactOj?.questions['seg-1']?.prefix).toBe('React ');
      expect(reactOj?.questions['seg-1']?.options).not.toContain('ui');

      const aiReq: RescoreRequest = { ...baseReq, segments: aiShiIntraSegs };
      const aiOj = buildOpenJevRequest(aiReq, 'openjev-local', true);
      expect(aiOj?.questions['seg-1']?.glueLeft).toBeUndefined();
      expect(aiOj?.questions['seg-1']?.prefix).toBe('AI ');
      expect(aiOj?.questions['seg-1']?.options).not.toContain('ui');

      // 0.78 confidence (< 0.88) MUST NOT flip '是' -> 'UI' on React是 / AI是 (both intra-clause and leftContext)
      for (const reqCase of [
        baseReq,
        aiReq,
        {
          ...baseReq,
          leftContext: 'React',
          segments: [{ id: 'seg-0', raw: 'ui', text: '是', lang: 'zh' as const, alternatives: ['是', '时', 'UI', 'ui'], uncertain: false, userLocked: false, spaceBefore: false }],
        },
        {
          ...baseReq,
          leftContext: 'AI',
          segments: [{ id: 'seg-0', raw: 'ui', text: '是', lang: 'zh' as const, alternatives: ['是', '时', 'UI', 'ui'], uncertain: false, userLocked: false, spaceBefore: false }],
        },
      ]) {
        const targetId = reqCase.segments[reqCase.segments.length - 1].id;
        const parsed = parseOpenJevResponseDetailed(
          {
            answers: {
              [targetId]: { answer: 'UI', confidence: 0.78, probabilities: { UI: 0.78, '是': 0.22 } },
            },
          },
          reqCase,
          0.55
        );
        expect(parsed?.patches).toEqual([]);
      }

      // 4. [HIGH-3] Chrome controller OpenJev request + flushClauseLearning on "|world" + "go " / "se "
      const chromePayloads: Array<{ req: RescoreRequest; oj: ReturnType<typeof buildOpenJevRequest> }> = [];
      const chController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          const oj = buildOpenJevRequest(req, 'openjev-local', true);
          chromePayloads.push({ req, oj });
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 4, patches: [] };
        },
      });
      await chController.init();
      const input = document.createElement('input');
      input.type = 'text';
      document.body.appendChild(input);
      try {
        input.value = '这个值是 world';
        input.setSelectionRange(5, 5);
        input.focus();
        input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        document.dispatchEvent(new Event('selectionchange'));
        typeString(input, 'go');
        fireKey(input, ' ', { code: 'Space' });
        expect(input.value).toBe('这个值是 go world');
        expect(chController.getActiveClause()?.trailingSpace).toBe(true);

        await waitFor(() => chromePayloads.some((p) => p.req.trailingContext === ' world'));
        const spaceReq = chromePayloads.find((p) => p.req.trailingContext === ' world')!;
        expect(spaceReq.oj?.questions['seg-0']?.glueRight).toBeUndefined();
        expect(spaceReq.oj?.questions['seg-0']?.suffix).toBe(' world');

        // Also check "fal" + "se " with trailingSpace=true before "world" (e.g. if clause is followed by "world")
        const seClause = chController.getActiveClause()!;
        seClause.segments[0] = {
          ...seClause.segments[0],
          raw: 'se',
          text: 'se',
          lang: 'en',
          alternatives: ['se', '色'],
          uncertain: true,
        };
        const seCtx = chController['getClauseBlockDecodeContext'](seClause);
        expect(seCtx.trailingContext).toBe(' world');

        // Verify flushClauseLearning sees ' world' (not 'world') when trailingSpace=true before 'world'
        const clause = chController.getActiveClause()!;
        expect(clause.trailingSpace).toBe(true);
        // Simulate manual edit on trailingSpace clause before 'world': '过' -> 'go'
        clause.initialSnapshot = [{ raw: 'go', text: '过', lang: 'zh' }];
        clause.segments[0] = {
          ...clause.segments[0],
          raw: 'go',
          text: 'go',
          lang: 'en',
          userLocked: true,
        };
        clause.learningDirty = true;
        chController['pendingLearningClauses'].add(clause);
        chController.flushPendingLearnings(true);
        expect(chController['userLexicon'].getLearnedCandidates('go').some((c) => c.text === 'go')).toBe(true);
      } finally {
        chController.destroy();
        input.remove();
      }
    });

    it('retries high-confidence 0-right-context Chinese clauses ("MiB 左" -> "MiB 做") when trailing buffer/Ctrl+Space/comma context arrives, including non-final clause segments', async () => {
      // 1a. Non-final segment: use a 2-char following segment ('的话', len=2) with aiRightContextLen=2
      //     so WITHOUT external tailChars it IS settled (toBe(true)), proving tailChars un-freezes it!
      const nonFinalLeftSeg: RescoreSegmentInput = {
        id: 'seg-1',
        raw: 'zo',
        text: '左',
        alternatives: ['作', '做', '坐', '左'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.99,
        aiHadRightContext: true,
        aiRightContextLen: 2,
      };
      const nonFinalClauseSegs: RescoreSegmentInput[] = [
        { id: 'seg-0', raw: 'MiB', text: 'MiB', alternatives: ['MiB'], uncertain: false, userLocked: false, lang: 'en' },
        nonFinalLeftSeg,
        { id: 'seg-2', raw: 'dehx', text: '的话', alternatives: ['的话'], uncertain: false, userLocked: false, lang: 'zh' },
      ];
      expect(isSettledAiSegment(nonFinalLeftSeg, 1, 3, nonFinalClauseSegs, 'xiaohe', 0)).toBe(true);
      expect(
        getOpenJevTargetSlots(
          makeReq(nonFinalClauseSegs, { trailingContext: ' buffer 还不够吗？' }),
          true
        ).map((s) => s.seg.id)
      ).toEqual(['seg-1']);
      expect(
        isSettledAiSegment(nonFinalLeftSeg, 1, 3, nonFinalClauseSegs, 'xiaohe', 9)
      ).toBe(false);
      expect(
        isSettledAiSegment(
          { ...nonFinalLeftSeg, aiRightContextLen: 11 },
          1,
          3,
          nonFinalClauseSegs,
          'xiaohe',
          9
        )
      ).toBe(true);

      // 1b. Sentence boundary & batching safeguards:
      // - Bare ASCII '.' inside filenames/decimals must not match SENTENCE_STOP_RE, while '。'/'. ' do
      expect(SENTENCE_STOP_RE.test('foo.ts')).toBe(false);
      expect(SENTENCE_STOP_RE.test('1.5')).toBe(false);
      expect(SENTENCE_STOP_RE.test('done.')).toBe(true);
      expect(SENTENCE_STOP_RE.test('done. Next')).toBe(true);
      expect(countSameSentenceTrailingChars('。下一句很长很长')).toBe(0);
      expect(countSameSentenceTrailingChars(' buffer 还不够吗？下一句很长')).toBe(10);

      // - applyPatchesToRequestInMemory must NOT overwrite aiRightContextLen on unevaluated Batch 2+ slots
      const untouchedSlot: RescoreSegmentInput = {
        id: 'seg-16',
        raw: 'zo',
        text: '左',
        alternatives: ['做', '左'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.95,
        aiHadRightContext: true,
        aiRightContextLen: 1,
      };
      const batchReq = makeReq(
        [
          { id: 'seg-0', raw: 'womf', text: '我们', alternatives: ['我们', '沃们'], uncertain: false, userLocked: false, lang: 'zh' },
          untouchedSlot,
        ],
        { trailingContext: ' buffer 还不够吗？' }
      );
      const batch1Applied = applyPatchesToRequestInMemory(
        batchReq,
        [{ segmentId: 'seg-0', newText: '我们', confidence: 0.99 }],
        []
      );
      expect(batch1Applied.nextReq.segments[1].aiRightContextLen).toBe(1);

      // 2. E2E Chrome cases: pause after zo <Space>, Ctrl+Space around English "buffer ", and comma "MiB 左，"
      const runMixedCase = async (mode: 'spaced' | 'ctrl-space' | 'comma') => {
        const ta = document.createElement('textarea');
        document.body.appendChild(ta);
        const reqs: RescoreRequest[] = [];
        const c = new VoidInputController({
          doc: document,
          lexicon,
          idlePatchWindowMs: 5,
          stabilizeDelayMs: 30,
          settings: {
            defaultActive: true,
            pinyinScheme: 'xiaohe',
            aiBackend: 'openjev',
            openjevUrl: 'http://127.0.0.1:8765',
            rescoreDelayMs: 10,
          },
          rescoreTransport: async (req) => {
            reqs.push(req);
            const zoSeg = req.segments.find((s) => s.raw === 'zo');
            const jiSeg = req.segments.find((s) => s.raw === 'ji');
            const patches: RescoreResponse['patches'] = [];
            const confirmations: NonNullable<RescoreResponse['confirmations']> = [];
            if (zoSeg) {
              if (req.trailingContext && req.trailingContext.includes('buffer')) {
                if (zoSeg.text !== '做') {
                  patches.push({
                    segmentId: zoSeg.id,
                    newText: '做',
                    reason: 'openjev-direct-readout',
                    confidence: 0.99,
                  });
                } else {
                  confirmations.push({ segmentId: zoSeg.id, text: '做', confidence: 0.99 });
                }
              } else if (zoSeg.text !== '左') {
                patches.push({
                  segmentId: zoSeg.id,
                  newText: '左',
                  reason: 'openjev-direct-readout',
                  confidence: 0.99,
                });
              }
            }
            if (jiSeg) {
              const hasFullTail = Boolean(req.trailingContext?.includes('还不够吗'));
              const conf = hasFullTail ? 0.998 : 0.684;
              if (jiSeg.text !== '几') {
                patches.push({ segmentId: jiSeg.id, newText: '几', confidence: conf });
              } else {
                confirmations.push({ segmentId: jiSeg.id, text: '几', confidence: conf });
              }
            }
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 5,
              patches,
              confirmations,
            };
          },
        });
        await c.init();
        try {
          ta.focus();
          ta.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

          typeString(ta, 'vijtuhgjjtji');
          fireKey(ta, ' ', { code: 'Space' });
          typeString(ta, 'MiB');
          fireKey(ta, ' ', { code: 'Space' });
          if (mode === 'comma') {
            typeString(ta, 'zo,');
            await waitFor(() => ta.value === '直觉上感觉几 MiB 左，');
            fireKey(ta, ' ', { code: 'Space', ctrlKey: true });
            for (const ch of ' buffer ') {
              ta.value += ch;
              ta.setSelectionRange(ta.value.length, ta.value.length);
            }
            fireKey(ta, ' ', { code: 'Space', ctrlKey: true });
          } else {
            typeString(ta, 'zo');
            fireKey(ta, ' ', { code: 'Space' });
            await waitFor(() => ta.value === '直觉上感觉几 MiB 左 ');
            if (mode === 'ctrl-space') {
              fireKey(ta, ' ', { code: 'Space', ctrlKey: true });
              // Simulate raw ASCII typing while VoidInput is toggled OFF
              for (const ch of 'buffer ') {
                ta.value += ch;
                ta.setSelectionRange(ta.value.length, ta.value.length);
              }
              fireKey(ta, ' ', { code: 'Space', ctrlKey: true });
            } else {
              typeString(ta, 'buffer');
              fireKey(ta, ' ', { code: 'Space' });
              await waitFor(() => ta.value === '直觉上感觉几 MiB 做 buffer ');
            }
          }
          typeString(ta, 'hdbugzma?');
          const expected =
            mode === 'comma'
              ? '直觉上感觉几 MiB 做， buffer 还不够吗？'
              : '直觉上感觉几 MiB 做 buffer 还不够吗？';
          await waitFor(() => ta.value === expected);
          await new Promise((r) => setTimeout(r, 40));
          expect(ta.value).toBe(expected);

          // Clause 1 ('几') also converged from 0.684 (uncertain) to 0.998 (settled)!
          const c1 = c.getTrackedClauses(ta).find((cl) => cl.renderedText.includes('直觉'));
          const jiFinal = c1?.segments.find((s) => s.raw === 'ji');
          expect(jiFinal?.text).toBe('几');
          expect(jiFinal?.aiConfidence).toBeGreaterThanOrEqual(0.99);
          expect(jiFinal?.uncertain).toBe(false);

          // Further sentence after '？' must not re-retry Clause 1/2
          const beforeNextSentence = reqs.length;
          typeString(ta, 'womf ');
          await waitFor(() => reqs.length > beforeNextSentence);
          await new Promise((r) => setTimeout(r, 40));
          const leaked = reqs
            .slice(beforeNextSentence)
            .filter((r) => r.segments.some((s) => s.raw === 'zo' || s.raw === 'ji'));
          expect(leaked.length).toBe(0);
        } finally {
          c.destroy();
          ta.remove();
        }
      };

      await runMixedCase('spaced');
      await runMixedCase('ctrl-space');
      await runMixedCase('comma');
    });

    it('propagates depth-2 fixes across 4 clauses, handles mid-line inserts and bare decimals/dots, and terminates on 2-cycle ping-pong without heuristic poisoning', async () => {
      // Part A: True 4-clause Depth-2 cascade (C4 -> C3 -> C2 -> C0 where C0 is wellAnchored & 3 clauses left of C3)
      const ta = document.createElement('textarea');
      document.body.appendChild(ta);
      const reqs: RescoreRequest[] = [];
      let simulateHeuristicOnce = false;
      const hopController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        stabilizeDelayMs: 30,
        settings: {
          defaultActive: true,
          pinyinScheme: 'xiaohe',
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          reqs.push(req);
          const zoSeg = req.segments.find((s) => s.raw === 'zo');
          const midSeg = req.segments.find((s) => s.raw === 'vuxi');
          const c1Seg = req.segments.find((s) => s.raw === 'jbtm');
          const jiSeg = req.segments.find((s) => s.raw === 'ji');
          if (simulateHeuristicOnce && midSeg && req.trailingContext?.includes('做')) {
            simulateHeuristicOnce = false;
            return { requestId: req.requestId, backendUsed: 'heuristic', latencyMs: 5, patches: [] };
          }
          const patches: RescoreResponse['patches'] = [];
          const confirmations: NonNullable<RescoreResponse['confirmations']> = [];
          if (zoSeg) {
            const next = req.trailingContext?.includes('buffer') ? '做' : '左';
            if (zoSeg.text !== next) {
              patches.push({ segmentId: zoSeg.id, newText: next, confidence: 0.99 });
            } else {
              confirmations.push({ segmentId: zoSeg.id, text: next, confidence: 0.99 });
            }
          }
          if (midSeg) {
            // Hop 1: C2 ('主席' -> '注视') triggered once C3 flips '左' -> '做'
            const target = req.trailingContext?.includes('做') ? '注视' : '主席';
            if (midSeg.text !== target) {
              patches.push({ segmentId: midSeg.id, newText: target, confidence: 0.95 });
            } else {
              confirmations.push({ segmentId: midSeg.id, text: target, confidence: 0.95 });
            }
          }
          if (c1Seg) {
            confirmations.push({ segmentId: c1Seg.id, text: c1Seg.text, confidence: 0.96 });
          }
          if (jiSeg) {
            // Hop 2 ONLY: C0 (3 clauses left of C3, wellAnchored at >= 5 right chars) flips ONLY once C2 becomes '注视'
            const target = req.trailingContext?.includes('注视') ? '几' : '机';
            if (jiSeg.text !== target) {
              patches.push({ segmentId: jiSeg.id, newText: target, confidence: 0.96 });
            } else {
              confirmations.push({ segmentId: jiSeg.id, text: target, confidence: 0.96 });
            }
          }
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 5,
            patches,
            confirmations,
          };
        },
      });
      await hopController.init();
      try {
        ta.focus();
        ta.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        typeString(ta, 'ji ');
        typeString(ta, 'jbtm ');
        typeString(ta, 'vuxi ');
        typeString(ta, 'zo ');
        await waitFor(() => ta.value === '机 今天 主席 左 ');
        // Settle C0 ('机') with >= 5 same-sentence right chars (' 今天 主席 左')
        await new Promise((r) => setTimeout(r, 60));
        const c0 = hopController.getTrackedClauses(ta).find((c) => c.segments[0]?.raw === 'ji')!;
        expect((c0.segments[0].aiRightContextLen ?? 0) >= 5 || c0.lastCrossClauseRetryTailChars! >= 5).toBe(true);

        typeString(ta, 'buffer ');
        typeString(ta, 'hdbugzma?');
        await waitFor(() => ta.value === '几 今天 注视 做 buffer 还不够吗？');
        await new Promise((r) => setTimeout(r, 60));
        const settledCalls = reqs.length;
        await new Promise((r) => setTimeout(r, 80));
        expect(reqs.length).toBe(settledCalls);

        // Part B: Bare decimal '1.5 ' + mid-line insertion before '，请帮我检查一下' still retries '左' -> '做'
        const ta2 = document.createElement('textarea');
        document.body.appendChild(ta2);
        try {
          ta2.value = '，请帮我检查一下';
          ta2.focus();
          ta2.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
          ta2.setSelectionRange(0, 0);
          typeString(ta2, '1.5 ');
          typeString(ta2, 'zo');
          fireKey(ta2, ' ', { code: 'Space' });
          await waitFor(() => ta2.value.startsWith('1.5 左'));
          await new Promise((r) => setTimeout(r, 50));
          // Mid-line insertion of 'buffer ' directly after '1.5 左 ' invalidates stale right-prefix anchor!
          const insertPos = ta2.value.indexOf('，请帮我检查一下');
          ta2.setSelectionRange(insertPos, insertPos);
          fireKey(ta2, ' ', { code: 'Space', ctrlKey: true });
          ta2.value = ta2.value.slice(0, insertPos) + 'buffer ' + ta2.value.slice(insertPos);
          ta2.setSelectionRange(insertPos + 7, insertPos + 7);
          fireKey(ta2, ' ', { code: 'Space', ctrlKey: true });
          typeString(ta2, 'hdbugzma?');
          await waitFor(() => ta2.value.includes('1.5 做 ') && ta2.value.includes('还不够吗？'));
        } finally {
          ta2.remove();
        }
      } finally {
        hopController.destroy();
        ta.remove();
      }

      // Part C: True adversarial 2-cycle ('MiB 左' <-> '是/时') terminates cleanly under MAX_CROSS_CLAUSE_PROPAGATION_DEPTH + seenPropagationSigs
      const cycleTa = document.createElement('textarea');
      document.body.appendChild(cycleTa);
      const cycleReqs: RescoreRequest[] = [];
      const cycleController = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          pinyinScheme: 'xiaohe',
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          cycleReqs.push(req);
          const zoSeg = req.segments.find((s) => s.raw === 'zo');
          const uiSeg = req.segments.find((s) => s.raw === 'ui');
          const patches: RescoreResponse['patches'] = [];
          if (zoSeg) {
            const want = req.trailingContext?.includes('时') ? '做' : '左';
            if (zoSeg.text !== want) patches.push({ segmentId: zoSeg.id, newText: want, confidence: 0.95 });
          }
          if (uiSeg) {
            const want = req.leftContext.includes('左') ? '时' : '是';
            if (uiSeg.text !== want) patches.push({ segmentId: uiSeg.id, newText: want, confidence: 0.95 });
          }
          return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches };
        },
      });
      await cycleController.init();
      try {
        cycleTa.focus();
        cycleTa.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        typeString(cycleTa, 'MiB ');
        typeString(cycleTa, 'zo ');
        typeString(cycleTa, 'ui.');
        await waitFor(() => cycleReqs.length >= 2);
        await new Promise((r) => setTimeout(r, 120));
        const afterSettle = cycleReqs.length;
        await new Promise((r) => setTimeout(r, 120));
        expect(cycleReqs.length).toBe(afterSettle);
        expect(afterSettle).toBeLessThanOrEqual(12);
      } finally {
        cycleController.destroy();
        cycleTa.remove();
      }
    });

    it('v0.10.15: ranks Chrome Mode A, Mode B, joint-pair, and ReselectBar candidates by OpenJev posterior probabilities and preserves them past Stage-1 skips', async () => {
      const origFetch = globalThis.fetch;
      clearOpenJevHealthCache();

      const isWordChar = (s: string) => s.length > 0 && !/^[0-9a-zA-Z]+$/.test(s);
      let stage1SkipOnly = false;
      let preferSecondJoint = false;

      globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes('/health')) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ status: 'ok', loaded: true }),
          } as unknown as Response;
        }
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          questions?: Record<string, { type?: string; options?: unknown[] }>;
        };
        const answers: Record<string, unknown> = {};
        for (const [qid, q] of Object.entries(body.questions ?? {})) {
          if (qid.startsWith('joint:') && Array.isArray(q.options)) {
            const opts = (q.options as string[]).filter(Boolean);
            const chosen = preferSecondJoint && opts.length >= 3 ? (opts.find((o) => o.startsWith('做')) ?? opts[1]) : opts[0];
            const probs: Record<string, number> = {};
            const others = opts.filter((o) => o !== chosen);
            if (others.length > 0 && opts.includes('做米') && opts.includes('做迷') && opts.includes('左米') && opts.includes('左迷')) {
              probs['做米'] = 0.72;
              probs['做迷'] = 0.16;
              probs['左米'] = 0.09;
              probs['左迷'] = 0.03;
            } else {
              probs[chosen] = 0.72;
              let rem = 0.28;
              others.forEach((o, idx) => {
                const share = idx === others.length - 1 ? rem : Number((rem * 0.6).toFixed(4));
                probs[o] = share;
                rem = Math.max(0.001, Number((rem - share).toFixed(4)));
              });
            }
            answers[qid] = {
              type: 'choice',
              answer: chosen,
              confidence: probs[chosen] ?? 0.72,
              probabilities: probs,
            };
            continue;
          }
          const opts = Array.isArray(q.options) ? (q.options as string[]) : [];
          const cur = opts[0] ?? '';
          if (stage1SkipOnly) {
            answers[qid] = {
              type: 'choice',
              answer: cur,
              confidence: 0.92,
              probabilities: { [cur]: 0.92 },
            };
            continue;
          }
          if (preferSecondJoint) {
            // Near-tie Pass 1 posteriors so Pillar-3 joint pair scoring triggers on both slots
            const alt = opts.find((o) => o !== cur && isWordChar(o)) ?? cur;
            answers[qid] = {
              type: 'choice',
              answer: cur,
              confidence: 0.56,
              probabilities: { [cur]: 0.56, [alt]: 0.44 },
            };
            continue;
          }
          const zhAlts = opts.slice(1).filter((o) => isWordChar(o));
          const reversedZh = [...zhAlts].reverse();
          const probs: Record<string, number> = {};
          if (reversedZh.length >= 2) {
            // Keep current as winner so patch does not flip text, while inverting ZH runner-up ordering
            probs[cur] = 0.55;
            let budget = 0.45;
            reversedZh.forEach((cand, idx) => {
              const share =
                idx === reversedZh.length - 1 ? budget : Number((budget * 0.55).toFixed(4));
              probs[cand] = share;
              budget = Math.max(0.001, Number((budget - share).toFixed(4)));
            });
            for (const o of opts) {
              if (probs[o] === undefined) probs[o] = 0.0;
            }
          } else {
            for (const o of opts) {
              probs[o] = o === cur ? 0.95 : 0.05;
            }
          }
          answers[qid] = {
            type: 'choice',
            answer: cur,
            confidence: 0.55,
            probabilities: probs,
          };
        }
        return {
          ok: true,
          status: 200,
          json: async () => ({
            model: 'qwen3-1.7b',
            mode: 'logprob',
            latency_ms: 4.2,
            answers,
          }),
        } as unknown as Response;
      }) as unknown as typeof fetch;

      // 1. Joint-pair marginalization & slotProbabilities via SemanticRescorer
      const rescorer = new SemanticRescorer();
      const jointReq: RescoreRequest = {
        requestId: 'joint-probs-test',
        pageSummary: '',
        domainKind: 'generic',
        leftContext: '这个',
        stabilizeMode: true,
        segments: [
          {
            id: 'seg-0',
            raw: 'zo',
            text: '左',
            alternatives: ['左', '做'],
            uncertain: true,
            userLocked: false,
            lang: 'zh',
          },
          {
            id: 'seg-1',
            raw: 'mi',
            text: '米',
            alternatives: ['米', '迷'],
            uncertain: true,
            userLocked: false,
            lang: 'zh',
          },
        ],
        settings: {
          aiBackend: 'openjev',
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
          pinyinScheme: 'xiaohe',
        },
      };
      preferSecondJoint = true;
      const jointRes = await rescorer.rescore(jointReq);
      expect(jointRes.backendUsed).toBe('openjev');
      expect(jointRes.jointPairsEvaluated).toBe(1);
      expect(jointRes.slotProbabilities?.['seg-0']).toBeDefined();
      expect(jointRes.slotProbabilities?.['seg-1']).toBeDefined();
      const seg0Probs = jointRes.slotProbabilities!['seg-0'];
      expect(seg0Probs['做']).toBeCloseTo(0.88, 2);
      expect(seg0Probs['左']).toBeCloseTo(0.12, 2);
      const seg0Sum = Object.values(seg0Probs).reduce((a, b) => a + b, 0);
      expect(seg0Sum).toBeCloseTo(1.0, 2);
      preferSecondJoint = false;

      // 2. End-to-end Chrome VoidInputController Mode A + Stage-1 skip preservation + Mode B ranking
      const ta = document.createElement('textarea');
      document.body.appendChild(ta);
      const rescoreHistory: RescoreResponse[] = [];
      const controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        stabilizeDelayMs: 5000,
        settings: {
          defaultActive: true,
          pinyinScheme: 'xiaohe',
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: async (req) => {
          const resp = await rescorer.rescore(req);
          rescoreHistory.push(resp);
          return resp;
        },
      });
      await controller.init();

      try {
        ta.focus();
        ta.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

        // 2a. Mode A ('zo'): active clause stays open; OpenJev assigns highest runner-up probability to the LAST ZH alt
        typeString(ta, 'zo');
        await waitFor(() => rescoreHistory.some((r) => Boolean(r.slotProbabilities?.['seg-0'])));
        const clauseAfterModeA = controller.getActiveClause() ?? controller.getTrackedClauses(ta).at(-1)!;
        expect(clauseAfterModeA).toBeTruthy();
        const zoSeg = clauseAfterModeA.segments[0];
        const zoProbs = zoSeg.aiCandidateProbs;
        expect(zoProbs).toBeDefined();
        const zoRunnerUps = zoSeg.alternatives.filter((a) => a !== zoSeg.text && isWordChar(a));
        expect(zoRunnerUps.length).toBeGreaterThanOrEqual(2);
        expect(zoProbs![zoRunnerUps[0]] ?? 0).toBeGreaterThanOrEqual(zoProbs![zoRunnerUps[1]] ?? 0);

        // Opening Mode A Shift drum puts the OpenJev-highest runner-up directly below center (first in lowerWing)
        ta.setSelectionRange(0, 0);
        document.dispatchEvent(new Event('selectionchange'));
        fireKey(ta, 'Shift');
        expect(controller.getReselectBar().isVisible()).toBe(true);
        const modeAState = controller.getReselectBar().getState();
        const modeACenterIdx = modeAState.enCount;
        expect(modeAState.candidates[modeACenterIdx]).toBe(zoSeg.text);
        expect(modeAState.candidates[modeACenterIdx + 1]).toBe(zoRunnerUps[0]);
        fireKey(ta, 'Escape');
        expect(controller.getReselectBar().isVisible()).toBe(false);

        // 2b. Type 'bf' (zobf -> 左本, avoiding 2-char merge) + Stage-1 healthy skip { cur: 0.92 } MUST preserve rich probs
        const reqsBeforeSkip = rescoreHistory.length;
        stage1SkipOnly = true;
        ta.setSelectionRange(ta.value.length, ta.value.length);
        document.dispatchEvent(new Event('selectionchange'));
        typeString(ta, 'bf');
        await waitFor(() => rescoreHistory.length > reqsBeforeSkip);
        const clauseAfterSkip = controller.getActiveClause() ?? controller.getTrackedClauses(ta).at(-1)!;
        const zoSegAfterSkip = clauseAfterSkip.segments[0];
        expect(Object.keys(zoSegAfterSkip.aiCandidateProbs ?? {}).length).toBeGreaterThanOrEqual(3);
        expect(zoSegAfterSkip.alternatives.filter((a) => a !== zoSegAfterSkip.text && isWordChar(a))[0]).toBe(
          zoRunnerUps[0]
        );

        // 2c. Mode B bilingual homograph ('name '): OpenJev probabilities order ZH options in lowerWing
        stage1SkipOnly = false;
        fireKey(ta, 'Enter');
        const reqsBeforeModeB = rescoreHistory.length;
        typeString(ta, 'name ');
        await waitFor(
          () => {
            const cl = controller.getActiveClause() ?? controller.getTrackedClauses(ta).at(-1);
            return (
              rescoreHistory
                .slice(reqsBeforeModeB)
                .some((r) => Boolean(r.slotProbabilities?.['seg-0'])) &&
              Boolean(cl) &&
              cl!.segments[0]?.raw === 'name' &&
              Object.keys(cl!.segments[0]?.aiCandidateProbs ?? {}).length >= 2
            );
          }
        );
        const nameClause = controller.getActiveClause() ?? controller.getTrackedClauses(ta).at(-1)!;
        expect(nameClause.segments[0].raw).toBe('name');
        const nameSeg = nameClause.segments[0];
        const nameZhRunnerUps = nameSeg.alternatives.filter((a) => a !== nameSeg.text && isWordChar(a));
        expect(nameZhRunnerUps.length).toBeGreaterThanOrEqual(2);
        expect(nameSeg.aiCandidateProbs![nameZhRunnerUps[0]] ?? 0).toBeGreaterThanOrEqual(
          nameSeg.aiCandidateProbs![nameZhRunnerUps[1]] ?? 0
        );

        ta.setSelectionRange(ta.value.length - 2, ta.value.length - 2);
        document.dispatchEvent(new Event('selectionchange'));
        fireKey(ta, 'Shift');
        expect(controller.getReselectBar().isVisible()).toBe(true);
        const modeBState = controller.getReselectBar().getState();
        const modeBZhWing = modeBState.candidates.slice(modeBState.enCount + 1);
        expect(modeBZhWing[0]).toBe(nameZhRunnerUps[0]);
        fireKey(ta, 'Escape');
      } finally {
        controller.destroy();
        ta.remove();
        globalThis.fetch = origFetch;
        clearOpenJevHealthCache();
      }
    });

    it('v0.10.15 regression guards: stabilize skip preservation, stale-rev slotProbabilities guard, raw-tail safety, Mode A whole-word protection, joint partial-subset splicing, and sub-threshold persistence', async () => {
      // 1. Finding 3: promoted EN ('make') and 0.0 raw-tail checks in applyAiProbsToSegment / sortAlternativesByAiProbs
      const promotedEnSeg: DecodedSegment = {
        id: 'seg-0',
        raw: 'make',
        text: '马可',
        lang: 'zh',
        alternatives: ['马可', '马克', 'make', '马科'],
        selectedIndex: 0,
        confidence: 0.7,
        uncertain: true,
        userLocked: false,
        spaceBefore: false,
      };
      applyAiProbsToSegment(promotedEnSeg, { 马可: 0.92 }, 'xiaohe');
      expect(promotedEnSeg.alternatives.indexOf('make')).toBeLessThan(promotedEnSeg.alternatives.length - 1);
      expect(cleanOptionsForSlot(promotedEnSeg, 'xiaohe')).toContain('make');

      const manualTailZeroSeg: DecodedSegment = {
        id: 'seg-0',
        raw: 'zo',
        text: '左',
        lang: 'zh',
        alternatives: ['左', '做', '作', 'zo'],
        selectedIndex: 0,
        confidence: 0.7,
        uncertain: true,
        userLocked: false,
        spaceBefore: false,
      };
      applyAiProbsToSegment(manualTailZeroSeg, { 左: 0.6, 作: 0.4, zo: 0 }, 'xiaohe');
      expect(manualTailZeroSeg.alternatives).toEqual(['左', '作', '做', 'zo']);
      expect(
        sortAlternativesByAiProbs(['左', '做', '作', 'zo'], '左', { 左: 0.6, 作: 0.4, zo: 0 }, 'zo')
      ).toEqual(['左', '作', '做', 'zo']);

      // 2. Finding 4: Mode A upperWing preserves multi-segment whole-token 'lego' at 1-tap ↑ above single-seg 'Go'
      const dec = new JointDecoder(lexicon);
      const woSeg = dec.decodeClause(tokenize('wo'))[0];
      const leSeg = dec.decodeClause(tokenize('le'))[0];
      const goSeg = dec.decodeClause(tokenize('go'))[0];
      const legoSegs: DecodedSegment[] = [
        { ...woSeg, id: 'seg-0' },
        { ...leSeg, id: 'seg-1', spaceBefore: true },
        {
          ...goSeg,
          id: 'seg-2',
          spaceBefore: false,
          aiCandidateProbs: { [goSeg.text]: 0.85, 国: 0.14, Go: 0.01 },
        },
      ];
      const modeASlot = dec.getSlotMachineCandidatesForClause(
        legoSegs,
        2,
        0,
        {
          startSegIndex: 1,
          endSegIndex: 2,
          raw: 'lego',
        }
      );
      expect(modeASlot.enCount).toBeGreaterThanOrEqual(2);
      const oneTapUp = modeASlot.options[modeASlot.centerIndex - 1];
      expect(oneTapUp.text.toLowerCase()).toBe('lego');

      // 3. Finding 6: joint-pair 2-entry marginals preserve Pass-1 #3/#4 candidates AND rejected breaksA emits zero probs
      const dictPhraseReq: RescoreRequest = {
        requestId: 'dict-phrase-joint-guard',
        pageSummary: '',
        domainKind: 'generic',
        leftContext: '我',
        stabilizeMode: true,
        segments: [
          {
            id: 'seg-0',
            raw: 'knhz',
            text: '开会',
            alternatives: ['开会', '开回'],
            uncertain: true,
            userLocked: false,
            lang: 'zh',
            isDictPhrase: true,
            dictPhrases: ['开会'],
          },
          {
            id: 'seg-1',
            raw: 'bf',
            text: '本',
            alternatives: ['本', '笨'],
            uncertain: true,
            userLocked: false,
            lang: 'zh',
          },
        ],
        settings: {
          aiBackend: 'openjev',
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
          pinyinScheme: 'xiaohe',
        },
      };
      const dictTelemetry = new Map([
        ['seg-0', { segmentId: 'seg-0', index: 0, chosen: '开会', top1: '开会', top1Prob: 0.56, top2: '开回', top2Prob: 0.44 }],
        ['seg-1', { segmentId: 'seg-1', index: 1, chosen: '本', top1: '本', top1Prob: 0.56, top2: '笨', top2Prob: 0.44 }],
      ]);
      const builtDictJoint = buildOpenJevJointPairRequest(dictPhraseReq, 'openjev-local', dictTelemetry)!;
      expect(builtDictJoint).not.toBeNull();
      const rejectedJoint = parseOpenJevJointPairResponse(
        {
          answers: {
            'joint:0:1': {
              answer: '开回本',
              confidence: 0.72,
              probabilities: { 开回本: 0.72, 开会本: 0.20, 开会笨: 0.05, 开回笨: 0.03 },
            },
          },
        },
        dictPhraseReq,
        builtDictJoint.pairMetas,
        0.55
      );
      expect(rejectedJoint?.patches).toEqual([]);
      expect(rejectedJoint?.slotProbabilities).toBeUndefined();

      const origFetch = globalThis.fetch;
      clearOpenJevHealthCache();
      globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        if (String(input).includes('/health')) {
          return { ok: true, status: 200, json: async () => ({ status: 'ok', loaded: true }) } as unknown as Response;
        }
        const body = JSON.parse(String(init?.body ?? '{}')) as { questions?: Record<string, { options: string[] }> };
        const answers: Record<string, unknown> = {};
        for (const [qid, q] of Object.entries(body.questions ?? {})) {
          if (qid.startsWith('joint:')) {
            answers[qid] = {
              answer: '做米',
              confidence: 0.72,
              probabilities: { 做米: 0.72, 做迷: 0.16, 左米: 0.09, 左迷: 0.03 },
            };
          } else if (qid === 'seg-0') {
            answers[qid] = {
              answer: '左',
              confidence: 0.45,
              probabilities: { 左: 0.45, 做: 0.35, 作: 0.12, 坐: 0.08 },
            };
          } else {
            answers[qid] = {
              answer: '米',
              confidence: 0.46,
              probabilities: { 米: 0.46, 迷: 0.34, 密: 0.15, 弥: 0.05 },
            };
          }
        }
        return { ok: true, status: 200, json: async () => ({ answers }) } as unknown as Response;
      }) as unknown as typeof fetch;

      try {
        const spliceRescorer = new SemanticRescorer();
        const spliceRes = await spliceRescorer.rescore({
          requestId: 'splice-joint',
          pageSummary: '',
          domainKind: 'generic',
          leftContext: '这',
          stabilizeMode: true,
          segments: [
            { id: 'seg-0', raw: 'zo', text: '左', alternatives: ['左', '做', '作', '坐'], uncertain: true, userLocked: false, lang: 'zh' },
            { id: 'seg-1', raw: 'mi', text: '米', alternatives: ['米', '迷', '密', '弥'], uncertain: true, userLocked: false, lang: 'zh' },
          ],
          settings: {
            aiBackend: 'openjev',
            ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
            ollamaModel: DEFAULT_SETTINGS.ollamaModel,
            pinyinScheme: 'xiaohe',
          },
        });
        expect(spliceRes.jointPairsEvaluated).toBe(1);
        const s0 = spliceRes.slotProbabilities!['seg-0'];
        expect(s0['作']).toBeCloseTo(0.12, 3);
        expect(s0['坐']).toBeCloseTo(0.08, 3);
        expect(s0['做']).toBeGreaterThan(s0['左']);

        // 4. Findings 1, 2, 7: stabilize skip preservation, stale-rev slotProbabilities rejection, & sub-threshold persistence
        let subThresholdFlipMode = true;
        let sendStaleRevResponse = false;
        const seenRequests: RescoreRequest[] = [];
        const ta = document.createElement('textarea');
        document.body.appendChild(ta);
        const controller = new VoidInputController({
          doc: document,
          lexicon,
          idlePatchWindowMs: 5,
          stabilizeDelayMs: 120,
          settings: {
            defaultActive: true,
            pinyinScheme: 'xiaohe',
            aiBackend: 'openjev',
            openjevUrl: 'http://127.0.0.1:8765',
            rescoreDelayMs: 10,
          },
          rescoreTransport: async (req) => {
            seenRequests.push(req);
            const seg0 = req.segments[0];
            const alts0 = seg0?.alternatives ?? [];
            const zhRunners = alts0.filter((a) => a !== seg0?.text && !/^[a-zA-Z0-9]+$/.test(a));
            if (subThresholdFlipMode && seg0 && zhRunners.length >= 2) {
              // Rejected/sub-threshold flip (confidence 0.50 < 0.55): empty patches & confirmations, only slotProbabilities!
              return {
                requestId: req.requestId,
                backendUsed: 'openjev',
                latencyMs: 3,
                patches: [],
                confirmations: [],
                slotProbabilities: {
                  [seg0.id]: { [zhRunners[zhRunners.length - 1]]: 0.50, [seg0.text]: 0.45, [zhRunners[0]]: 0.05 },
                },
              };
            }
            if (req.stabilizeMode) {
              // Simulate Stage-1 healthy skip on seg-0 ({ cur: 0.92 }) while seg-1 gets sub-threshold multi-option probs
              const slotProbabilities: Record<string, Record<string, number>> = {};
              if (seg0) slotProbabilities[seg0.id] = { [seg0.text]: 0.92 };
              if (req.segments[1]) {
                const s1 = req.segments[1];
                const r1 = s1.alternatives.filter((a) => a !== s1.text && !/^[a-zA-Z0-9]+$/.test(a));
                if (r1.length >= 2) {
                  slotProbabilities[s1.id] = { [s1.text]: 0.52, [r1[r1.length - 1]]: 0.35, [r1[0]]: 0.13 };
                }
              }
              return {
                requestId: req.requestId,
                backendUsed: 'openjev',
                latencyMs: 3,
                stabilized: true,
                patches: [],
                confirmations: seg0 ? [{ segmentId: seg0.id, text: seg0.text, confidence: 0.92, probabilities: { [seg0.text]: 0.92 } }] : [],
                slotProbabilities,
              };
            }
            if (sendStaleRevResponse && seg0 && zhRunners.length >= 2) {
              return {
                requestId: req.requestId,
                backendUsed: 'openjev',
                latencyMs: 3,
                patches: [],
                confirmations: [],
                slotProbabilities: {
                  [seg0.id]: { [seg0.text]: 0.45, [zhRunners[0]]: 0.40, [zhRunners[zhRunners.length - 1]]: 0.15 },
                },
              };
            }
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: 3,
              patches: [],
              confirmations: [],
            };
          },
        });
        await controller.init();

        try {
          ta.focus();
          ta.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
          // Type 'zo' (subThresholdFlipMode = true -> zero patches/confirmations, only slotProbabilities!)
          typeString(ta, 'zo');
          await waitFor(() => Boolean(controller.getActiveClause()?.segments[0]?.aiCandidateProbs));
          const cAfterZo = controller.getActiveClause()!;
          const seg0Zo = cAfterZo.segments[0];
          expect(seg0Zo.aiResolved).toBeUndefined();
          const lastZoRunner = seg0Zo.alternatives.filter((a) => !/^[a-zA-Z0-9]+$/.test(a))[0];

          // Type 'bf' BEFORE stabilize: probsOnly AiSpanOverride MUST keep lastZoRunner ranked first across keystroke,
          // and must NOT force aiResolved = true!
          subThresholdFlipMode = false;
          typeString(ta, 'bf');
          const cAfterBf = controller.getActiveClause()!;
          expect(cAfterBf.segments[0].raw).toBe('zo');
          expect(cAfterBf.segments[0].aiResolved).toBeUndefined();
          expect(Object.keys(cAfterBf.segments[0].aiCandidateProbs ?? {}).length).toBeGreaterThanOrEqual(2);
          const bfZoAlts = cAfterBf.segments[0].alternatives.filter((a) => !/^[a-zA-Z0-9]+$/.test(a));
          expect(bfZoAlts[0]).toBe(lastZoRunner);

          // Verify Finding 2 on live in-flight append ('zobf' -> 'zobfma'):
          // staleRev (< ov.sourceRevision) is rejected by Step 3b while newerRev (> ov.sourceRevision) succeeds.
          const preMaTokens = cAfterBf.tokens.map((t) => ({ ...t }));
          const preMaSegs = cAfterBf.segments.map((s) => ({ ...s, alternatives: [...s.alternatives] }));
          const preMaRanges = [
            { segIndex: 0, rawStart: 0, rawEnd: 2, raw: 'zo' },
            { segIndex: 1, rawStart: 2, rawEnd: 4, raw: 'bf' },
          ];
          const curOvRev = cAfterBf.aiOverrides[0]?.sourceRevision ?? cAfterBf.revision;
          typeString(ta, 'ma');
          const cAfterMa = controller.getActiveClause()!;
          const savedBeforeStale = { ...cAfterMa.segments[0].aiCandidateProbs };
          const altMid = bfZoAlts.find((a) => a !== cAfterMa.segments[0].text && a !== lastZoRunner) ?? '作';
          controller['retainSafeOverridesFromResponse'](
            cAfterMa,
            preMaTokens,
            preMaSegs,
            preMaRanges,
            {
              requestId: 'stale-rev-test',
              backendUsed: 'openjev',
              latencyMs: 2,
              patches: [],
              confirmations: [],
              slotProbabilities: {
                [preMaSegs[0].id]: {
                  [cAfterMa.segments[0].text]: 0.70,
                  [altMid]: 0.25,
                  [lastZoRunner]: 0.05,
                },
              },
            },
            curOvRev - 1,
            false,
            '',
            ''
          );
          expect(cAfterMa.segments[0].aiCandidateProbs).toEqual(savedBeforeStale);

          // Wait for stabilizeMode rescore (stabilizeDelayMs = 25ms): Stage-1 skip { cur: 0.92 } MUST preserve rich seg-0 probs
          // AND sub-threshold seg-1 probs must also persist in stabilized clause segments/overrides!
          await waitFor(() => seenRequests.some((r) => Boolean(r.stabilizeMode)));
          await waitFor(() => {
            const cl = controller.getTrackedClauses(ta).find((c) => c.segments[0]?.raw === 'zo');
            return Boolean(cl?.segments[1]?.aiCandidateProbs);
          });
          const stabilizedClause = controller.getTrackedClauses(ta).find((c) => c.segments[0]?.raw === 'zo')!;
          expect(Object.keys(stabilizedClause.segments[0].aiCandidateProbs ?? {}).length).toBeGreaterThanOrEqual(3);
          const stabZoAlts = stabilizedClause.segments[0].alternatives.filter((a) => !/^[a-zA-Z0-9]+$/.test(a));
          expect(stabZoAlts[0]).toBe(lastZoRunner);
          expect(Object.keys(stabilizedClause.segments[1].aiCandidateProbs ?? {}).length).toBeGreaterThanOrEqual(3);
        } finally {
          controller.destroy();
          ta.remove();
        }
      } finally {
        globalThis.fetch = origFetch;
        clearOpenJevHealthCache();
      }
    });

    it('Chrome transport: sends CANCEL_RESCORE on keystroke advance, bypasses 450ms defer after contenteditable commit, caps active maxIterations=2, and collapses commit Clean-Base into 1 pass', async () => {
      const origChrome = (globalThis as unknown as { chrome?: unknown }).chrome;
      const sentMsgs: Array<{ type: string; payload?: unknown }> = [];
      let hangNextRescore = true;
      let stallResolve = null as ((v: RescoreResponse) => void) | null;
      const receivedReqs: RescoreRequest[] = [];

      const mockChrome = {
        runtime: {
          sendMessage: vi.fn(async (msg: { type: string; payload?: unknown }) => {
            sentMsgs.push(msg);
            if (msg.type === 'CANCEL_RESCORE') {
              return { ok: true };
            }
            if (msg.type === 'RESCORE_CLAUSE') {
              const req = msg.payload as RescoreRequest;
              receivedReqs.push(req);
              if (hangNextRescore) {
                hangNextRescore = false;
                return await new Promise<RescoreResponse>((resolve) => {
                  stallResolve = resolve;
                });
              }
              const patches: RescoreResponse['patches'] = [];
              const confirmations: NonNullable<RescoreResponse['confirmations']> = [];
              for (const s of req.segments) {
                if (s.raw === 'zo' && s.text !== '做') {
                  patches.push({ segmentId: s.id, newText: '做', confidence: 0.99 });
                } else {
                  confirmations.push({ segmentId: s.id, text: s.text, confidence: 0.96 });
                }
              }
              return {
                requestId: req.requestId,
                backendUsed: 'openjev',
                latencyMs: 5,
                patches,
                confirmations,
                ...(req.stabilizeMode ? { stabilized: true } : {}),
              } satisfies RescoreResponse;
            }
            return undefined;
          }),
          onMessage: { addListener: vi.fn(), removeListener: vi.fn() },
        },
        storage: {
          local: {
            get: vi.fn(async () => ({})),
            set: vi.fn(async () => {}),
          },
          onChanged: { addListener: vi.fn(), removeListener: vi.fn() },
        },
      };
      (globalThis as unknown as { chrome: unknown }).chrome = mockChrome;

      const ce = document.createElement('div');
      ce.setAttribute('contenteditable', 'true');
      document.body.appendChild(ce);
      const ctrl = new VoidInputController({
        doc: document,
        lexicon,
        // Keep default 450ms idlePatchWindowMs and default 420ms stabilizeDelayMs!
        settings: {
          defaultActive: true,
          pinyinScheme: 'xiaohe',
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
      });
      await ctrl.init();

      try {
        ce.focus();
        ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

        // 1. Type 'zo', wait for RESCORE_CLAUSE to hang, then keep typing 'jbtm' -> must preempt & emit CANCEL_RESCORE!
        typeString(ce, 'zo');
        await waitFor(() => receivedReqs.length === 1);
        expect(receivedReqs[0].maxIterations).toBe(2); // Active lightweight cap

        typeString(ce, 'jbtm');
        await waitFor(() => sentMsgs.some((m) => m.type === 'CANCEL_RESCORE'));
        expect(sentMsgs.filter((m) => m.type === 'CANCEL_RESCORE')).toHaveLength(1);

        // Queue unblocks immediately without waiting for hanging Request #1 -> Request #2 runs!
        await waitFor(() => receivedReqs.length >= 2);
        const midPauseClause = ctrl.getActiveClause()!;
        await waitFor(() => Boolean(midPauseClause.segments[0]?.aiPass2Verified), 60, 15);
        expect(midPauseClause.hadIntermediateAiRescore).toBeFalsy();

        // 2. Keep typing 'hdbu.' (forces hadIntermediateAiRescore=true then commits via '.'!).
        // Even with default 450ms idlePatchWindowMs + default 420ms stabilizeDelayMs,
        // commit MUST collapse into 1 direct Clean-Base Stabilize pass and patch DOM fast (<200ms)!
        const reqsBeforeCommit = receivedReqs.length;
        const tCommitStart = Date.now();
        typeString(ce, 'zohdbu.');
        await waitFor(() => receivedReqs.length > reqsBeforeCommit && ctrl.getActiveClause() === null);
        await waitFor(() => {
          const tracked = ctrl.getTrackedClauses(ce);
          return Boolean(tracked.some((c) => c.stabilizedAtRevision === c.revision));
        });
        const elapsedMs = Date.now() - tCommitStart;
        expect(elapsedMs).toBeLessThan(260);

        const commitReqs = receivedReqs.slice(reqsBeforeCommit);
        expect(commitReqs.length).toBe(1);
        expect(commitReqs[0].stabilizeMode).toBe(true);
        expect(commitReqs[0].maxIterations).toBeUndefined();
        expect(ce.textContent).toContain('做');
      } finally {
        stallResolve?.({ requestId: 'hang', backendUsed: 'openjev', latencyMs: 0, patches: [] });
        ctrl.destroy();
        ce.remove();
        (globalThis as unknown as { chrome?: unknown }).chrome = origChrome;
      }
    });

    it('aiBackend=auto fallback (Chrome builtin/heuristic) never activates OpenJev direct cleanBase or drops trailing patches on commit', async () => {
      const origChrome = (globalThis as unknown as { chrome?: unknown }).chrome;
      const sentReqs: RescoreRequest[] = [];
      (globalThis as unknown as { chrome: unknown }).chrome = {
        runtime: {
          sendMessage: vi.fn(async (msg: { type: string; payload?: unknown }) => {
            if (msg.type === 'RESCORE_CLAUSE') {
              const req = msg.payload as RescoreRequest;
              sentReqs.push(req);
              const patches: Array<{ segmentId: string; newText: string; confidence: number }> = [];
              const unpatchedZo = req.segments.find((s) => s.raw === 'zo' && s.text !== '做');
              if (unpatchedZo) {
                patches.push({ segmentId: unpatchedZo.id, newText: '做', confidence: 0.9 });
              }
              const unpatchedTa = req.segments.find((s) => s.raw === 'ta' && s.text !== '她');
              if (unpatchedTa) {
                patches.push({ segmentId: unpatchedTa.id, newText: '她', confidence: 0.9 });
              }
              return {
                requestId: req.requestId,
                backendUsed: 'heuristic',
                latencyMs: 2,
                patches,
              } satisfies RescoreResponse;
            }
            return { ok: true };
          }),
          onMessage: { addListener: vi.fn(), removeListener: vi.fn() },
        },
        storage: {
          local: { get: vi.fn(async () => ({})), set: vi.fn(async () => {}) },
          onChanged: { addListener: vi.fn(), removeListener: vi.fn() },
        },
      };

      const ce = document.createElement('div');
      ce.setAttribute('contenteditable', 'true');
      document.body.appendChild(ce);
      const ctrl = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        settings: {
          defaultActive: true,
          pinyinScheme: 'xiaohe',
          aiBackend: 'auto',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
      });
      await ctrl.init();
      try {
        ce.focus();
        ce.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
        typeString(ce, 'zo');
        await waitFor(() => sentReqs.length >= 1 && ce.textContent === '做');
        expect(ce.textContent).toBe('做');

        const reqsBeforeCommit = sentReqs.length;
        typeString(ce, 'ta.');
        await waitFor(() => sentReqs.length > reqsBeforeCommit && ctrl.getActiveClause() === null);
        await waitFor(() => ce.textContent === '做她。');
        expect(ce.textContent).toBe('做她。');
        const commitReqs = sentReqs.slice(reqsBeforeCommit);
        expect(commitReqs.length).toBeGreaterThanOrEqual(1);
        expect(commitReqs.every((r) => !r.stabilizeMode)).toBe(true);
      } finally {
        ctrl.destroy();
        ce.remove();
        (globalThis as unknown as { chrome?: unknown }).chrome = origChrome;
      }
    });
  });
});

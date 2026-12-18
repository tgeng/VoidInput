// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  applySpanPatchesToRequest,
  buildOpenJevJointPairRequest,
  buildOpenJevSpanRequest,
  getOpenJevTargetSlotBatches,
  parseOpenJevJointPairResponse,
  parseOpenJevSpanResponse,
  type OpenJevSlotTelemetry,
} from '../src/ai/openjev';
import { JointDecoder } from '../src/core/decoder';
import { clearOpenJevHealthCache, SemanticRescorer } from '../src/ai/rescorer';
import { VoidInputController } from '../src/content/controller';
import lexiconData from '../src/data/lexicon.generated.json';
import type { LexiconData, RescoreRequest, RescoreSegmentInput } from '../src/shared/types';

function loadLexicon(): LexiconData {
  return lexiconData as unknown as LexiconData;
}

function makeSeg(
  index: number,
  raw: string,
  text: string,
  alternatives: string[],
  overrides: Partial<RescoreSegmentInput> = {}
): RescoreSegmentInput {
  return {
    id: `seg-${index}`,
    raw,
    text,
    alternatives,
    uncertain: alternatives.length > 1,
    userLocked: false,
    lang: /^[\x00-\x7F]+$/.test(text) ? 'en' : 'zh',
    ...overrides,
  };
}

function makeReq(
  segments: RescoreSegmentInput[],
  overrides: Partial<RescoreRequest> = {}
): RescoreRequest {
  return {
    requestId: `req-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    pageSummary: '',
    domainKind: 'generic',
    leftContext: '',
    segments,
    settings: {
      aiBackend: 'openjev',
      openjevUrl: 'http://127.0.0.1:8765',
      openjevModel: 'openjev-local',
      openjevMinConfidence: 0.55,
      ollamaUrl: '',
      ollamaModel: '',
      pinyinScheme: 'xiaohe',
    },
    ...overrides,
  };
}

function fireKey(
  target: HTMLElement,
  key: string,
  opts: Partial<KeyboardEventInit> = {}
): KeyboardEvent {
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
  if (!ev.defaultPrevented && (target instanceof HTMLTextAreaElement || target instanceof HTMLInputElement)) {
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

function typeString(target: HTMLElement, text: string): void {
  for (const ch of text) {
    fireKey(target, ch);
  }
}

async function waitFor(pred: () => boolean, timeoutMs = 1500): Promise<void> {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (pred()) return;
    await new Promise((r) => setTimeout(r, 10));
  }
  throw new Error(`waitFor timed out after ${timeoutMs}ms`);
}

describe('Speed-Invariant OpenJev Stabilization, Iterative Convergence & 2-Slot Joint Scoring', () => {
  const lexicon = loadLexicon();
  let controller: VoidInputController | null = null;

  beforeEach(() => {
    clearOpenJevHealthCache();
    document.body.innerHTML = '';
  });

  afterEach(() => {
    controller?.destroy();
    controller = null;
    vi.unstubAllGlobals();
  });

  it('Pillar 2a: batches >16 slots across sequential requests without silently truncating long sentences', async () => {
    // 20 multi-option slots -> must split into 2 batches [16, 4] and evaluate all 20!
    const segments: RescoreSegmentInput[] = [];
    for (let i = 0; i < 20; i++) {
      if (i === 0) {
        segments.push(makeSeg(i, 'ui', '是', ['是', '试']));
      } else if (i === 18) {
        segments.push(makeSeg(i, 'ts', '同', ['同', '通']));
      } else {
        segments.push(makeSeg(i, 'wo', '我', ['我', '握']));
      }
    }
    const req = makeReq(segments, { stabilizeMode: true, maxIterations: 1 });
    const batches = getOpenJevTargetSlotBatches(req, true, { ignoreSettled: true });
    expect(batches.map((b) => b.length)).toEqual([16, 4]);

    const seenQuestionBatches: string[][] = [];
    let batch2PrefixFor18 = '';
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? '{}')) as {
        questions: Record<string, { options: string[]; prefix: string; current: string }>;
      };
      const keys = Object.keys(body.questions);
      seenQuestionBatches.push(keys);
      const answers: Record<string, { answer: string; confidence: number; probabilities: Record<string, number> }> = {};
      for (const [k, q] of Object.entries(body.questions)) {
        if (k === 'seg-0') {
          answers[k] = { answer: '试', confidence: 0.94, probabilities: { 试: 0.94, 是: 0.06 } };
        } else if (k === 'seg-18') {
          batch2PrefixFor18 = q.prefix;
          answers[k] = { answer: '通', confidence: 0.93, probabilities: { 通: 0.93, 同: 0.07 } };
        } else {
          answers[k] = { answer: q.current, confidence: 0.96, probabilities: { [q.current]: 0.96 } };
        }
      }
      return { ok: true, json: async () => ({ answers }) };
    });
    vi.stubGlobal('fetch', fetchMock);

    const rescorer = new SemanticRescorer();
    const res = await rescorer.rescore(req);
    expect(res.backendUsed).toBe('openjev');
    expect(res.stabilized).toBe(true);
    expect(seenQuestionBatches.length).toBe(2);
    expect(seenQuestionBatches[0].length).toBe(16);
    expect(seenQuestionBatches[1].length).toBe(4);
    // Batch 2 saw Batch 1's corrected seg-0 ('试') in its prefix!
    expect(batch2PrefixFor18.startsWith('试')).toBe(true);
    expect(res.patches).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ segmentId: 'seg-0', newText: '试' }),
        expect.objectContaining({ segmentId: 'seg-18', newText: '通' }),
      ])
    );
  });

  it('Pillar 2b: runs multi-step neighbor iteration so Iter 2 fixes downstream errors unlocked by Iter 1', async () => {
    // Coupled errors: seg-1 ('多' -> '同') and seg-2 ('因子' -> '音字').
    // In Iter 1, seg-1 flips '多' -> '同' (0.93), while seg-2 still sees dirty prefix '多' so stays '因子'.
    // In Iter 2, seg-2 sees clean updated prefix '这是同' and flips '因子' -> '音字' (0.95)!
    const req = makeReq(
      [
        makeSeg(0, 'veui', '这是', ['这是'], { uncertain: false }),
        makeSeg(1, 'do', '多', ['多', '同']),
        makeSeg(2, 'ybzi', '因子', ['因子', '音字']),
        makeSeg(3, 'wf', '问', ['问'], { uncertain: false }),
      ],
      { stabilizeMode: true }
    );

    const callLog: Array<{ keys: string[]; seg2Prefix?: string }> = [];
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? '{}')) as {
        questions: Record<string, { options: string[]; prefix: string; suffix: string; current: string }>;
      };
      callLog.push({
        keys: Object.keys(body.questions),
        seg2Prefix: body.questions['seg-2']?.prefix,
      });
      const answers: Record<string, { answer: string; confidence: number; probabilities: Record<string, number> }> = {};
      for (const [k, q] of Object.entries(body.questions)) {
        if (k === 'seg-1') {
          answers[k] = { answer: '同', confidence: 0.93, probabilities: { 同: 0.93, 多: 0.07 } };
        } else if (k === 'seg-2') {
          if (q.prefix.endsWith('同')) {
            answers[k] = { answer: '音字', confidence: 0.95, probabilities: { 音字: 0.95, 因子: 0.05 } };
          } else {
            answers[k] = { answer: '因子', confidence: 0.88, probabilities: { 因子: 0.88, 音字: 0.12 } };
          }
        }
      }
      return { ok: true, json: async () => ({ answers }) };
    });
    vi.stubGlobal('fetch', fetchMock);

    const rescorer = new SemanticRescorer();
    const res = await rescorer.rescore(req);

    expect(res.backendUsed).toBe('openjev');
    expect(res.iterationsRun).toBeGreaterThanOrEqual(2);
    expect(callLog[0].seg2Prefix).toBe('这是多');
    expect(callLog[1].keys).toEqual(['seg-2']);
    expect(callLog[1].seg2Prefix).toBe('这是同');
    expect(res.patches).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ segmentId: 'seg-1', newText: '同' }),
        expect.objectContaining({ segmentId: 'seg-2', newText: '音字' }),
      ])
    );
  });

  it('Pillar 2c: detects and blocks 2-cycle oscillation (A -> B -> A) so iterative refinement always converges', async () => {
    const req = makeReq(
      [
        makeSeg(0, 'ui', '是', ['是', '试']),
        makeSeg(1, 'yi', '一', ['一', '以']),
      ],
      { stabilizeMode: true, maxIterations: 3 }
    );

    let passCalls = 0;
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      passCalls += 1;
      const body = JSON.parse(String(init?.body ?? '{}')) as {
        questions: Record<string, { options: string[]; current: string }>;
      };
      const answers: Record<string, { answer: string; confidence: number; probabilities: Record<string, number> }> = {};
      for (const [k, q] of Object.entries(body.questions)) {
        if (k.startsWith('joint:')) {
          // Joint scoring settles the oscillating pair cleanly to '试一'
          answers[k] = {
            answer: '试一',
            confidence: 0.94,
            probabilities: { 试一: 0.94, 是一: 0.04, 试以: 0.01, 是以: 0.01 },
          };
        } else if (k === 'seg-0') {
          // Pathological flipper: always proposes the opposite option!
          const flipped = q.current === '是' ? '试' : '是';
          answers[k] = { answer: flipped, confidence: 0.90, probabilities: { [flipped]: 0.90, [q.current]: 0.10 } };
        } else if (k === 'seg-1') {
          const flipped = q.current === '一' ? '以' : '一';
          answers[k] = { answer: flipped, confidence: 0.90, probabilities: { [flipped]: 0.90, [q.current]: 0.10 } };
        }
      }
      return { ok: true, json: async () => ({ answers }) };
    });
    vi.stubGlobal('fetch', fetchMock);

    const rescorer = new SemanticRescorer();
    const res = await rescorer.rescore(req);

    // Must terminate cleanly (no infinite loop), escalate oscillating pair to joint scoring, and settle to '试一'
    expect(passCalls).toBeLessThanOrEqual(4);
    expect(res.jointPairsEvaluated).toBe(1);
    expect(res.patches).toEqual([
      expect.objectContaining({ segmentId: 'seg-0', newText: '试' }),
    ]);
  });

  it('Pillar 3: escapes local optima via coupled adjacent 2-slot joint scoring with 0% hallucination and userLocked safety', async () => {
    // Classic local optimum: '是一是' -> '试一试'.
    // Single-slot Pass 2 stays stuck because neither '试一是' nor '是一试' beats '是一是' alone!
    // Joint 2x2 question evaluates ['是一是', '试一试', '试一是', '是一试'] and jumps directly to '试一试'!
    const req = makeReq(
      [
        makeSeg(0, 'wo', '我', ['我'], { uncertain: false }),
        makeSeg(1, 'ui', '是', ['是', '试']),
        makeSeg(2, 'yiui', '一是', ['一是', '一试']),
        makeSeg(3, 'ba', '吧', ['吧'], { uncertain: false }),
      ],
      { stabilizeMode: true }
    );

    const seenJointQuestions: string[] = [];
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? '{}')) as {
        questions: Record<string, { options: string[]; prefix: string; suffix: string; current: string }>;
      };
      const answers: Record<string, { answer: string; confidence: number; probabilities: Record<string, number> }> = {};
      for (const [k, q] of Object.entries(body.questions)) {
        if (k.startsWith('joint:')) {
          seenJointQuestions.push(k);
          expect(q.prefix).toBe('我');
          expect(q.suffix).toBe('吧');
          expect(q.options).toEqual(expect.arrayContaining(['是一是', '试一试', '试一是', '是一试']));
          answers[k] = {
            answer: '试一试',
            confidence: 0.94,
            probabilities: { 试一试: 0.94, 是一是: 0.03, 试一是: 0.02, 是一试: 0.01 },
          };
        } else if (k === 'seg-1') {
          // Local optimum: keeping '一是', '是' (0.56) barely beats '试' (0.44)
          answers[k] = { answer: '是', confidence: 0.56, probabilities: { 是: 0.56, 试: 0.44 } };
        } else if (k === 'seg-2') {
          // Local optimum: keeping '是', '一是' (0.58) barely beats '一试' (0.42)
          answers[k] = { answer: '一是', confidence: 0.58, probabilities: { 一是: 0.58, 一试: 0.42 } };
        }
      }
      return { ok: true, json: async () => ({ answers }) };
    });
    vi.stubGlobal('fetch', fetchMock);

    const rescorer = new SemanticRescorer();
    const res = await rescorer.rescore(req);

    expect(seenJointQuestions).toEqual(['joint:1:2']);
    expect(res.jointPairsEvaluated).toBe(1);
    expect(res.patches).toEqual([
      expect.objectContaining({ segmentId: 'seg-1', newText: '试', reason: 'openjev-joint-pair' }),
      expect.objectContaining({ segmentId: 'seg-2', newText: '一试', reason: 'openjev-joint-pair' }),
    ]);

    // Unit verify 0% hallucination guard & userLocked guard on joint pair parser directly
    const telemetry = new Map<string, OpenJevSlotTelemetry>([
      ['seg-1', { segmentId: 'seg-1', index: 1, chosen: '是', top1: '是', top1Prob: 0.56, top2: '试', top2Prob: 0.44 }],
      ['seg-2', { segmentId: 'seg-2', index: 2, chosen: '一是', top1: '一是', top1Prob: 0.58, top2: '一试', top2Prob: 0.42 }],
    ]);
    const built = buildOpenJevJointPairRequest(req, 'openjev-local', telemetry)!;
    expect(built).not.toBeNull();
    const hallucinated = parseOpenJevJointPairResponse(
      { answers: { 'joint:1:2': { answer: '随便编的词', confidence: 0.99 } } },
      req,
      built.pairMetas,
      0.55
    );
    expect(hallucinated?.patches).toEqual([]);

    // If seg-1 is userLocked, joint pair builder must skip it completely
    const lockedReq = makeReq([
      req.segments[0],
      { ...req.segments[1], userLocked: true },
      req.segments[2],
      req.segments[3],
    ]);
    expect(buildOpenJevJointPairRequest(lockedReq, 'openjev-local', telemetry)).toBeNull();
  });

  it('Pillar 1 + 2 + 3 E2E: Fast typing and Slow typing with stale partial-context overrides converge to 100% identical text while preserving userLocked edits', async () => {
    // Contextual LM that models real-world partial-context drift:
    // - On partial prefix "womfcode" (no Chinese right context yet): picks "code" at high confidence (0.92)!
    // - On full sentence "womfcodeyzhfdo" ("我们错的有很多"): full right context reveals it's Chinese "错的" (0.93)!
    // Without Clean-Base Stabilize, slow typing locks "code" at 0.92 and diverges from fast typing!
    const createContextualFetch = () =>
      vi.fn(async (_url: string, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          questions: Record<string, { options: string[]; prefix: string; suffix: string; current: string }>;
        };
        const answers: Record<string, { answer: string; confidence: number; probabilities: Record<string, number> }> = {};
        for (const [k, q] of Object.entries(body.questions)) {
          if (q.options.includes('code') && q.options.includes('错的')) {
            const hasFullZhRight = q.suffix.includes('有很多');
            if (hasFullZhRight) {
              answers[k] = { answer: '错的', confidence: 0.93, probabilities: { 错的: 0.93, code: 0.07 } };
            } else {
              answers[k] = { answer: 'code', confidence: 0.92, probabilities: { code: 0.92, 错的: 0.08 } };
            }
          } else {
            answers[k] = {
              answer: q.current,
              confidence: 0.95,
              probabilities: { [q.current]: 0.95 },
            };
          }
        }
        return { ok: true, json: async () => ({ answers }) };
      });

    const runTypingPattern = async (chunks: string[], pauseBetweenChunksMs: number): Promise<string> => {
      document.body.innerHTML = '';
      const ta = document.createElement('textarea');
      document.body.appendChild(ta);
      ta.focus();

      const fetchMock = createContextualFetch();
      vi.stubGlobal('fetch', fetchMock);
      const rescorer = new SemanticRescorer();

      controller = new VoidInputController({
        doc: document,
        lexicon,
        idlePatchWindowMs: 5,
        stabilizeDelayMs: 25,
        settings: {
          defaultActive: true,
          pinyinScheme: 'xiaohe',
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          rescoreDelayMs: 10,
        },
        rescoreTransport: (req) => rescorer.rescore(req),
      });
      await controller.init();
      ta.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      for (let i = 0; i < chunks.length; i++) {
        typeString(ta, chunks[i]);
        if (i < chunks.length - 1 && pauseBetweenChunksMs > 0) {
          await new Promise((r) => setTimeout(r, pauseBetweenChunksMs));
        }
      }

      // Wait until Clean-Base Stabilize converges for this revision
      await waitFor(
        () => {
          const cl = controller?.getActiveClause();
          return Boolean(cl && cl.stabilizedAtRevision === cl.revision);
        },
        1500
      );
      const result = ta.value;
      controller.destroy();
      controller = null;
      return result;
    };

    // 1. Fast typing: entire sentence typed in 1 burst
    const fastOut = await runTypingPattern(['womfcodeyzhfdo'], 0);
    // 2. Slow typing: user pauses mid-sentence right after "womfcode" (triggering partial-context "code" @ 0.92!)
    const slowOut = await runTypingPattern(['womfcode', 'yzhfdo'], 55);
    // 3. Very slow typing: multiple pauses across the sentence
    const verySlowOut = await runTypingPattern(['womf', 'code', 'yz', 'hfdo'], 55);

    expect(fastOut).toBe('我们错的有很多');
    expect(slowOut).toBe(fastOut);
    expect(verySlowOut).toBe(fastOut);

    // 4. Verify userLocked manual edit is NEVER overwritten by Clean-Base Stabilize!
    document.body.innerHTML = '';
    const taLock = document.createElement('textarea');
    document.body.appendChild(taLock);
    taLock.focus();
    vi.stubGlobal('fetch', createContextualFetch());
    const rescorerLock = new SemanticRescorer();
    controller = new VoidInputController({
      doc: document,
      lexicon,
      idlePatchWindowMs: 5,
      stabilizeDelayMs: 25,
      settings: {
        defaultActive: true,
        pinyinScheme: 'xiaohe',
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        rescoreDelayMs: 10,
      },
      rescoreTransport: (req) => rescorerLock.rescore(req),
    });
    await controller.init();
    taLock.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(taLock, 'womfcode');
    await waitFor(() => taLock.value === '我们 code');
    // Manually lock seg-1 ('code') as userLocked
    const activeBefore = controller.getActiveClause()!;
    activeBefore.segments[1].userLocked = true;
    activeBefore.lockedChoices.set(`1:${activeBefore.segments[1].raw}`, 'code');

    // Type remaining suffix and wait for Clean-Base Stabilize
    typeString(taLock, 'yzhfdo');
    await waitFor(() => {
      const cl = controller?.getActiveClause();
      return Boolean(cl && cl.stabilizedAtRevision === cl.revision);
    });
    // Because user explicitly locked 'code', Stabilize MUST respect it!
    expect(taLock.value).toBe('我们 code 有很多');
  });

  it('builds per-syllable phonetic constraints, validates beam answers with 0% hallucination, and enriches Pass-2 alternatives', () => {
    const dec = new JointDecoder(lexicon);
    const segs = dec.decodeClause([{ kind: 'word', raw: 'iuheridhwu' }], { leftContext: '' });
    const spans = dec.buildChineseSpanCandidates(segs);
    expect(spans.length).toBeGreaterThan(0);
    const sp0 = spans[0];
    expect(sp0.syllableChars).toBeDefined();
    expect(sp0.syllableChars!.length).toBe(5);
    expect(sp0.syllableRaws).toEqual(['iu', 'he', 'ri', 'dh', 'wu']);
    expect(sp0.syllableChars![0]).toContain('锄');
    expect(sp0.syllableChars![1]).toContain('禾');

    const req = makeReq(
      segs.map((g) => ({
        id: g.id,
        raw: g.raw,
        text: g.text,
        alternatives: g.alternatives,
        uncertain: g.uncertain,
        userLocked: false,
        lang: g.lang,
      })),
      { spanCandidates: spans }
    );
    const spanPayload = buildOpenJevSpanRequest(req, 'qwen3-1.7b')!;
    const q0 = spanPayload.questions[sp0.spanId];
    expect(q0.syllables).toEqual(sp0.syllableChars);

    // Hallucinated out-of-syllable character MUST be rejected cleanly
    const rejected = parseOpenJevSpanResponse(
      { answers: { [sp0.spanId]: { answer: '胡编乱造字', confidence: 0.99 } } },
      req,
      0.55
    );
    expect(rejected).toEqual([]);

    // Valid beam answer NOT in original 16 options MUST be accepted & expanded to 1-char segments with 16 alts
    const accepted = parseOpenJevSpanResponse(
      {
        answers: {
          [sp0.spanId]: {
            answer: '锄禾日当午',
            confidence: 0.995,
            probabilities: { [sp0.currentText]: 0.005, 锄禾日当午: 0.995 },
          },
        },
      },
      req,
      0.55
    );
    expect(accepted).not.toBeNull();
    expect(accepted!.length).toBe(1);
    expect(accepted![0].newText).toBe('锄禾日当午');
    expect(accepted![0].newSegments!.length).toBe(5);
    expect(accepted![0].newSegments![0].alternatives!.length).toBeGreaterThan(1);

    const applied = applySpanPatchesToRequest(req, accepted!);
    expect(applied).not.toBeNull();
    expect(applied!.hasUnenrichedReplacement).toBe(false);

    // Verify existing `alternativeSegments` without pre-attached `alternatives` (e.g. `谁知盘中餐` split)
    // still get hydrated from `syllableChars` so `hasUnenrichedReplacement` remains false!
    const altKey = '楚河日当午';
    const spWithUnenrichedAlt = {
      ...sp0,
      alternatives: [sp0.currentText, altKey],
      alternativeSegments: {
        ...sp0.alternativeSegments,
        [altKey]: [
          { raw: 'iu', text: '楚' },
          { raw: 'he', text: '河' },
          { raw: 'ri', text: '日' },
          { raw: 'dh', text: '当' },
          { raw: 'wu', text: '午' },
        ],
      },
    };
    const reqPre = makeReq(req.segments, { spanCandidates: [spWithUnenrichedAlt] });
    const parsedPre = parseOpenJevSpanResponse(
      { answers: { [sp0.spanId]: { answer: altKey, confidence: 0.96 } } },
      reqPre,
      0.55
    );
    expect(parsedPre).not.toBeNull();
    const appliedPre = applySpanPatchesToRequest(reqPre, parsedPre!);
    expect(appliedPre).not.toBeNull();
    expect(appliedPre!.hasUnenrichedReplacement).toBe(false);
    expect(appliedPre!.nextReq.segments[0].alternatives.length).toBeGreaterThan(1);

    // H2: multi-char item without `dictPhrases` must NOT fabricate singleton [text] (keep hasUnenrichedReplacement true)
    const spMultiUnenriched = {
      ...sp0,
      alternatives: [sp0.currentText, '楚河日当午'],
      alternativeSegments: {
        ...sp0.alternativeSegments,
        楚河日当午: [
          { raw: 'iuhe', text: '楚河' },
          { raw: 'ri', text: '日' },
          { raw: 'dh', text: '当' },
          { raw: 'wu', text: '午' },
        ],
      },
    };
    const reqMulti = makeReq(req.segments, { spanCandidates: [spMultiUnenriched] });
    const parsedMulti = parseOpenJevSpanResponse(
      { answers: { [sp0.spanId]: { answer: '楚河日当午', confidence: 0.96 } } },
      reqMulti,
      0.55
    );
    expect(parsedMulti).not.toBeNull();
    const appliedMulti = applySpanPatchesToRequest(reqMulti, parsedMulti!);
    expect(appliedMulti).not.toBeNull();
    expect(appliedMulti!.hasUnenrichedReplacement).toBe(true);

    // Decoder-retained `alternativeSegments` (including non-top-16 keys) MUST already carry real `alternatives`
    for (const breakdown of Object.values(sp0.alternativeSegments ?? {})) {
      for (const item of breakdown) {
        expect(Array.isArray(item.alternatives) && item.alternatives.length > 0).toBe(true);
      }
    }
  });

  it('refreshes uncertain downstream Pass-1 spans after upstream span rewrites fix dirty left context', async () => {
    const sawPrefixes: string[] = [];
    const fetchMock = vi.fn().mockImplementation(async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? '{}'));
      const qids = Object.keys(body.questions ?? {});
      if (qids.includes('span:0..1') && qids.includes('span:3..4')) {
        return {
          ok: true,
          json: async () => ({
            answers: {
              'span:0..1': { answer: '床前明月', confidence: 0.99, probabilities: { 创签名约: 0.01, 床前明月: 0.99 } },
              'span:3..4': { answer: '一时地上', confidence: 0.78, probabilities: { 一是地上: 0.22, 一时地上: 0.78 } },
            },
          }),
        };
      }
      if (qids.length === 1 && qids[0] === 'span:3..4') {
        const refreshedPrefix = body.questions['span:3..4'].prefix;
        sawPrefixes.push(refreshedPrefix);
        return {
          ok: true,
          json: async () => ({
            answers: {
              'span:3..4': {
                answer: '疑是地上',
                confidence: 0.99,
                probabilities: { 一是地上: 0.01, 疑是地上: 0.99 },
              },
            },
          }),
        };
      }
      // Pass 2 confirmation for remaining segments
      const answers: Record<string, unknown> = {};
      for (const k of qids) {
        const cur = body.questions[k].current;
        answers[k] = { answer: cur, confidence: 0.98, probabilities: { [cur]: 0.98 } };
      }
      return { ok: true, json: async () => ({ answers }) };
    });
    vi.stubGlobal('fetch', fetchMock);

    const dec = new JointDecoder(lexicon);
    const s0 = dec.decodeClause([{ kind: 'word', raw: 'ilqmmkyt' }], { leftContext: '' });
    const req = makeReq(
      [
        makeSeg(0, 'ilqm', '创签', ['创签', '床前']),
        makeSeg(1, 'mkyt', '名月', ['名月', '明月']),
        makeSeg(2, ',', '，', ['，'], { lang: 'punct', uncertain: false }),
        makeSeg(3, 'yiui', '一是', ['一是', '一时']),
        makeSeg(4, 'diuh', '地上', ['地上']),
      ],
      {
        spanCandidates: [
          {
            spanId: 'span:0..1',
            startSegIndex: 0,
            endSegIndex: 1,
            raw: 'ilqmmkyt',
            currentText: '创签名月',
            alternatives: ['创签名月', '床前明月'],
            syllableRaws: ['il', 'qm', 'mk', 'yt'],
            syllableChars: [
              ['创', '床'],
              ['签', '前'],
              ['名', '明'],
              ['月'],
            ],
          },
          {
            spanId: 'span:3..4',
            startSegIndex: 3,
            endSegIndex: 4,
            raw: 'yiuidiuh',
            currentText: '一是地上',
            alternatives: ['一是地上', '一时地上'],
            syllableRaws: ['yi', 'ui', 'di', 'uh'],
            syllableChars: [
              ['一', '疑'],
              ['是', '时'],
              ['地'],
              ['上'],
            ],
          },
        ],
      }
    );
    expect(s0.length).toBeGreaterThan(0);

    const rescorer = new SemanticRescorer();
    const res = await rescorer.rescore(req);
    expect(sawPrefixes).toEqual(['床前明月，']);
    expect(res.spanPatches?.find((s) => s.spanId === 'span:3..4')?.newText).toBe('疑是地上');

    // H1: Downstream span omitted from `answers` by triage (wasSent=true -> conf=0.0) also triggers cascade refresh!
    sawPrefixes.length = 0;
    const omitMock = vi.fn().mockImplementation(async (_url: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? '{}'));
      const qids = Object.keys(body.questions ?? {});
      if (qids.includes('span:0..1') && qids.includes('span:3..4')) {
        return {
          ok: true,
          json: async () => ({
            answers: {
              'span:0..1': { answer: '床前明月', confidence: 0.99, probabilities: { 创签名月: 0.01, 床前明月: 0.99 } },
              // 'span:3..4' intentionally omitted (e.g., Stage-1 triage overflow)
            },
          }),
        };
      }
      if (qids.length === 1 && qids[0] === 'span:3..4') {
        sawPrefixes.push(body.questions['span:3..4'].prefix);
        return {
          ok: true,
          json: async () => ({
            answers: {
              'span:3..4': { answer: '疑是地上', probabilities: { 一是地上: 0.02, 疑是地上: 0.98 } },
            },
          }),
        };
      }
      const answers: Record<string, unknown> = {};
      for (const k of qids) {
        const cur = body.questions[k].current;
        answers[k] = { answer: cur, confidence: 0.98, probabilities: { [cur]: 0.98 } };
      }
      return { ok: true, json: async () => ({ answers }) };
    });
    vi.stubGlobal('fetch', omitMock);
    const resOmit = await new SemanticRescorer().rescore(req);
    expect(sawPrefixes).toEqual(['床前明月，']);
    expect(resOmit.spanPatches?.find((s) => s.spanId === 'span:3..4')?.newText).toBe('疑是地上');
  });

  it('skips redundant Pass-2 on Pass-1 beam/single-dict verified slots and prunes Iter 2+ neighbors outside +-2 or high confidence', async () => {
    clearOpenJevHealthCache();

    // 1. Unchanged Pass-1 single-segment dict phrase (>=0.97) + beam_searched span (>=0.985) skip Pass 2 completely
    const callsUnchanged: string[][] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          questions: Record<string, { current?: string; options: string[] }>;
        };
        callsUnchanged.push(Object.keys(body.questions));
        return {
          ok: true,
          json: async () => ({
            answers: {
              'span:0': {
                answer: '讨论',
                confidence: 0.982,
                probabilities: { 讨论: 0.982, 套论: 0.018 },
              },
              'span:1..2': {
                answer: '千里',
                beam_searched: true,
                confidence: 0.991,
                probabilities: { 千里: 0.991, 前力: 0.009 },
              },
            },
          }),
        };
      })
    );

    const unchangedReq = makeReq(
      [
        makeSeg(0, 'tbly', '讨论', ['讨论', '套论'], { isDictPhrase: true, uncertain: true }),
        makeSeg(1, 'qm', '千', ['千', '前']),
        makeSeg(2, 'li', '里', ['里', '力']),
      ],
      {
        stabilizeMode: true,
        spanCandidates: [
          {
            spanId: 'span:0',
            startSegIndex: 0,
            endSegIndex: 0,
            raw: 'tbly',
            currentText: '讨论',
            alternatives: ['讨论', '套论'],
          },
          {
            spanId: 'span:1..2',
            startSegIndex: 1,
            endSegIndex: 2,
            raw: 'qmli',
            currentText: '千里',
            alternatives: ['千里', '前力'],
            syllableRaws: ['qm', 'li'],
            syllableChars: [['千', '前'], ['里', '力']],
          },
        ],
      }
    );
    const unchangedRes = await new SemanticRescorer().rescore(unchangedReq);
    expect(callsUnchanged).toEqual([['span:0', 'span:1..2']]);
    expect(unchangedRes.iterationsRun).toBe(0);
    expect(unchangedRes.confirmations).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ segmentId: 'seg-0', text: '讨论' }),
        expect.objectContaining({ segmentId: 'seg-1', text: '千' }),
        expect.objectContaining({ segmentId: 'seg-2', text: '里' }),
      ])
    );

    // 2. Patched Pass-1 beam_searched span (>=0.985) sets beamSearched:true & skips Pass-2 on beam segments
    const patchedCalls: string[][] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          questions: Record<string, { current?: string; options: string[] }>;
        };
        const qKeys = Object.keys(body.questions);
        patchedCalls.push(qKeys);
        if (qKeys.includes('span:0..1')) {
          return {
            ok: true,
            json: async () => ({
              answers: {
                'span:0..1': {
                  answer: '万里',
                  beam_searched: true,
                  confidence: 0.992,
                  probabilities: { 万里: 0.992, 万力: 0.008 },
                },
              },
            }),
          };
        }
        return {
          ok: true,
          json: async () => ({
            answers: {
              'seg-2': { answer: '雪', confidence: 0.97, probabilities: { 雪: 0.97, 学: 0.03 } },
            },
          }),
        };
      })
    );
    const patchedReq = makeReq(
      [
        makeSeg(0, 'wj', '万', ['万', '晚']),
        makeSeg(1, 'li', '力', ['力', '里']),
        makeSeg(2, 'xt', '学', ['学', '雪']),
      ],
      {
        stabilizeMode: true,
        spanCandidates: [
          {
            spanId: 'span:0..1',
            startSegIndex: 0,
            endSegIndex: 1,
            raw: 'wjli',
            currentText: '万力',
            alternatives: ['万力', '玩历'],
            syllableRaws: ['wj', 'li'],
            syllableChars: [['万', '晚'], ['力', '里', '利']],
          },
        ],
      }
    );
    const patchedRes = await new SemanticRescorer().rescore(patchedReq);
    expect(patchedRes.spanPatches?.[0]?.beamSearched).toBe(true);
    expect(patchedCalls).toEqual([['span:0..1'], ['seg-2']]);
    expect(patchedRes.confirmations).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ segmentId: 'seg-0', text: '万' }),
        expect.objectContaining({ segmentId: 'seg-1', text: '里' }),
      ])
    );

    // 3. Iter 2 neighbor pruning skips dist>=3 & confident (!uncertain) neighbors (>=0.96 dist1, >=0.92 dist2)
    const iterCalls: string[][] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          questions: Record<string, { current?: string; prefix?: string }>;
        };
        const qKeys = Object.keys(body.questions);
        iterCalls.push(qKeys);
        const answers: Record<string, unknown> = {};
        for (const k of qKeys) {
          if (k === 'seg-3') {
            answers[k] = { answer: '试', confidence: 0.91, probabilities: { 试: 0.91, 是: 0.09 } };
          } else if (k === 'seg-1') {
            answers[k] = { answer: '甲', confidence: 0.94, probabilities: { 甲: 0.94, 假: 0.06 } };
          } else if (k === 'seg-2') {
            answers[k] = { answer: '乙', confidence: 0.98, probabilities: { 乙: 0.98, 以: 0.02 } };
          } else if (k === 'seg-4') {
            answers[k] = { answer: '丙', confidence: 0.85, probabilities: { 丙: 0.85, 饼: 0.15 } };
          } else if (k === 'seg-5') {
            answers[k] = { answer: '丁', confidence: 0.91, probabilities: { 丁: 0.91, 顶: 0.09 } };
          } else if (k === 'seg-0') {
            answers[k] = { answer: '首', confidence: 0.80, probabilities: { 首: 0.80, 手: 0.20 } };
          }
        }
        return { ok: true, json: async () => ({ answers }) };
      })
    );
    const pruneReq = makeReq(
      [
        makeSeg(0, 'uz', '首', ['首', '手'], { uncertain: false }), // dist 3 from seg-3 -> outside +-2
        makeSeg(1, 'jx', '甲', ['甲', '假'], { uncertain: false }), // dist 2, 0.94 >= 0.92 -> skipped
        makeSeg(2, 'yi', '乙', ['乙', '以'], { uncertain: false }), // dist 1, 0.98 >= 0.96 -> skipped
        makeSeg(3, 'ui', '是', ['是', '试'], { uncertain: true }),  // flipped!
        makeSeg(4, 'bk', '丙', ['丙', '饼'], { uncertain: false }), // dist 1, 0.85 < 0.96 -> kept
        makeSeg(5, 'dk', '丁', ['丁', '顶'], { uncertain: false }), // dist 2, 0.91 < 0.92 -> kept
      ],
      { stabilizeMode: true, maxIterations: 2 }
    );
    await new SemanticRescorer().rescore(pruneReq);
    expect(iterCalls.length).toBeGreaterThanOrEqual(2);
    expect(iterCalls[1]).toEqual(['seg-4', 'seg-5']);

    // 4. Fail-closed Pass-1 skip guards:
    // (a) answer without explicit confidence/probabilities must NOT fabricate 1.0 or skip Pass 2
    // (b) single-segment dict phrase with >10 options truncated on Pass-1 wire must NOT skip Pass 2
    const twelveAlts = [
      '讨论', '套论', '逃论', '涛论', '陶论', '淘论',
      '滔论', '韬论', '绦论', '鼗论', '饕论', '讨伦',
    ];
    const failClosedCalls: string[][] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url: string, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as {
          questions: Record<string, { current?: string; options: string[] }>;
        };
        const qKeys = Object.keys(body.questions);
        failClosedCalls.push(qKeys);
        if (qKeys.some((k) => k.startsWith('span:'))) {
          return {
            ok: true,
            json: async () => ({
              answers: {
                'span:0': { type: 'choice', answer: '设计' }, // missing confidence/probabilities!
                'span:1': {
                  answer: '讨论',
                  confidence: 0.99,
                  probabilities: { 讨论: 0.99, 套论: 0.01 },
                },
              },
            }),
          };
        }
        return {
          ok: true,
          json: async () => ({
            answers: {
              'seg-0': { answer: '设计', confidence: 0.95, probabilities: { 设计: 0.95, 涉及: 0.05 } },
              'seg-1': { answer: '讨论', confidence: 0.96, probabilities: { 讨论: 0.96, 饕论: 0.04 } },
            },
          }),
        };
      })
    );
    const failClosedReq = makeReq(
      [
        makeSeg(0, 'uexi', '设计', ['设计', '涉及'], { isDictPhrase: true, uncertain: true }),
        makeSeg(1, 'tbly', '讨论', twelveAlts, { isDictPhrase: true, uncertain: true }),
      ],
      {
        stabilizeMode: true,
        spanCandidates: [
          {
            spanId: 'span:0',
            startSegIndex: 0,
            endSegIndex: 0,
            raw: 'uexi',
            currentText: '设计',
            alternatives: ['设计', '涉及'],
          },
          {
            spanId: 'span:1',
            startSegIndex: 1,
            endSegIndex: 1,
            raw: 'tbly',
            currentText: '讨论',
            alternatives: twelveAlts,
          },
        ],
      }
    );
    await new SemanticRescorer().rescore(failClosedReq);
    expect(failClosedCalls).toEqual([['span:0', 'span:1'], ['seg-0', 'seg-1']]);
  });
});

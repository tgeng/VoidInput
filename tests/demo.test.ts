// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { VoidInputController } from '../src/content/controller';
import { ReselectBar } from '../src/content/reselect-bar';
import { probeChromeBuiltinAvailability } from '../src/ai/rescorer';
import { createFallbackLexicon } from '../src/core/lexicon-loader';
import { XIAOHE_FINAL_TO_PINYIN, XIAOHE_INITIAL_TO_PINYIN } from '../src/core/xiaohe';
import { initDemo } from '../src/demo/demo';
import {
  TouchKeyboard,
  XIAOHE_KEY_HINTS,
  applyNativeKeyFallback,
} from '../src/demo/touch-keyboard';
import {
  WebGpuOpenJevEngine,
  extractLogitsRowFloat32,
  float16ToFloat32,
  probeWebGpuSupport,
  type CausalLmModelLike,
  type ModelOutputLike,
  type TensorLike,
  type TransformersModuleLike,
} from '../src/demo/webgpu-openjev';
import type { DecodedSegment, RescoreRequest } from '../src/shared/types';

function makeDecodedSegment(overrides: Partial<DecodedSegment> = {}): DecodedSegment {
  return {
    id: 'seg-0',
    raw: 'uhkl',
    text: '双拼',
    lang: 'zh',
    alternatives: ['双拼', '爽平', 'uhkl'],
    selectedIndex: 0,
    confidence: 0.6,
    uncertain: true,
    userLocked: false,
    spaceBefore: false,
    ...overrides,
  };
}

class MockTensor implements TensorLike {
  disposed = false;
  constructor(
    public type: string,
    public data: ArrayLike<number>,
    public dims: number[],
    public location: string = 'cpu'
  ) {}

  dispose(): void {
    this.disposed = true;
  }
}

function makeFakeTouchEvent(type: string, clientY: number, bubbles = true): TouchEvent {
  const ev = new Event(type, { bubbles, cancelable: true }) as unknown as TouchEvent;
  const touch = { clientX: 50, clientY } as Touch;
  Object.defineProperty(ev, 'touches', {
    configurable: true,
    value: type === 'touchend' || type === 'touchcancel' ? [] : [touch],
  });
  Object.defineProperty(ev, 'changedTouches', {
    configurable: true,
    value: [touch],
  });
  Object.defineProperty(ev, 'composedPath', {
    configurable: true,
    value: () => [],
  });
  return ev;
}

function makeFakePointerEvent(
  type: string,
  opts: { pointerType?: string; button?: number; bubbles?: boolean } = {}
): PointerEvent {
  const ev = new Event(type, {
    bubbles: opts.bubbles ?? true,
    cancelable: true,
  }) as unknown as PointerEvent;
  Object.defineProperty(ev, 'pointerType', {
    configurable: true,
    value: opts.pointerType ?? 'touch',
  });
  Object.defineProperty(ev, 'button', {
    configurable: true,
    value: opts.button ?? 0,
  });
  return ev;
}

describe('WebGPU OpenJev helper: extractLogitsRowFloat32 & float16 decoding', () => {
  it('decodes IEEE-754 float16 Uint16Array bit patterns accurately (normal, negative, zero, subnormal, inf, NaN)', () => {
    // 1.0 (0x3c00), -2.5 (0xc100), +0.0 (0x0000), -0.0 (0x8000),
    // smallest subnormal 2^-24 (0x0001), +Inf (0x7c00), -Inf (0xfc00), NaN (0x7e00)
    const row0 = [0x3c00, 0xc100, 0x0000, 0x8000, 0x0001, 0x7c00, 0xfc00, 0x7e00];
    // Second row: 1.5 (0x3e00), 65504 (0x7bff), smallest normal 2^-14 (0x0400), -0.5 (0xb800), ...
    const row1 = [0x3e00, 0x7bff, 0x0400, 0xb800, 0x0000, 0x0000, 0x0000, 0x0000];
    const u16 = new Uint16Array([...row0, ...row1]);

    const logits: TensorLike = {
      type: 'float16',
      dims: [1, 2, 8],
      data: u16,
    };

    const extracted0 = extractLogitsRowFloat32(logits, 0);
    expect(extracted0).toBeInstanceOf(Float32Array);
    expect(extracted0[0]).toBeCloseTo(1.0, 5);
    expect(extracted0[1]).toBeCloseTo(-2.5, 5);
    expect(Object.is(extracted0[2], 0)).toBe(true);
    expect(Object.is(extracted0[3], -0)).toBe(true);
    expect(extracted0[4]).toBeCloseTo(Math.pow(2, -24), 12);
    expect(extracted0[5]).toBe(Infinity);
    expect(extracted0[6]).toBe(-Infinity);
    expect(Number.isNaN(extracted0[7])).toBe(true);

    const extracted1 = extractLogitsRowFloat32(logits, 1);
    expect(extracted1[0]).toBeCloseTo(1.5, 5);
    expect(extracted1[1]).toBe(65504);
    expect(extracted1[2]).toBeCloseTo(Math.pow(2, -14), 10);
    expect(extracted1[3]).toBeCloseTo(-0.5, 5);

    expect(float16ToFloat32(0x3c00)).toBe(1.0);
  });

  it('extracts Float32Array slices as independent copies without aliasing the source tensor buffer', () => {
    const f32 = new Float32Array([1.25, -2.5, 3.5, 4.75, 5.5, -6.25]);
    const logits: TensorLike = {
      type: 'float32',
      dims: [1, 2, 3],
      data: f32,
    };

    const row1 = extractLogitsRowFloat32(logits, 1);
    expect(Array.from(row1)).toEqual([4.75, 5.5, -6.25]);
    expect(row1.buffer).not.toBe(f32.buffer);
    f32.fill(0);
    expect(Array.from(row1)).toEqual([4.75, 5.5, -6.25]);
    expect(() => extractLogitsRowFloat32(logits, 2)).toThrow(RangeError);
    expect(() => extractLogitsRowFloat32(logits, -1)).toThrow(RangeError);
  });
});

describe('probeWebGpuSupport', () => {
  it('selects q4f16 only when shader-f16 is present and falls back to q4 otherwise', async () => {
    const fp16Support = await probeWebGpuSupport({
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) Chrome/131.0',
      gpu: {
        requestAdapter: async () => ({
          features: new Set(['shader-f16']),
          limits: { maxBufferSize: 1024 * 1024 * 1024 },
        }),
      },
    });
    expect(fp16Support.supported).toBe(true);
    expect(fp16Support.hasFp16).toBe(true);
    expect(fp16Support.recommendedDtype).toBe('q4f16');
    expect(fp16Support.iosMemoryWarning).toBe(false);

    const noFp16Support = await probeWebGpuSupport({
      userAgent: 'Mozilla/5.0 (Windows NT 10.0) Chrome/131.0',
      gpu: {
        requestAdapter: async () => ({
          features: new Set<string>(),
          limits: { maxBufferSize: 1024 * 1024 * 1024 },
        }),
      },
    });
    expect(noFp16Support.supported).toBe(true);
    expect(noFp16Support.hasFp16).toBe(false);
    expect(noFp16Support.recommendedDtype).toBe('q4');
  });

  it('flags iOS / iPadOS and low maxBufferSize (< 512 MiB) with iosMemoryWarning', async () => {
    const iosInfo = await probeWebGpuSupport({
      userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)',
      gpu: {
        requestAdapter: async () => ({
          features: new Set(['shader-f16']),
          limits: { maxBufferSize: 256 * 1024 * 1024 },
        }),
      },
    });
    expect(iosInfo.supported).toBe(true);
    expect(iosInfo.isIosLike).toBe(true);
    expect(iosInfo.iosMemoryWarning).toBe(true);
    expect(iosInfo.advisory).toBeTruthy();

    const unsupported = await probeWebGpuSupport({
      userAgent: 'Mozilla/5.0',
    });
    expect(unsupported.supported).toBe(false);
  });
});

describe('WebGpuOpenJevEngine shared-prefix KV scoring & tensor lifecycle', () => {
  function createMockEngine(vocabLogitsByTokenPair: (lastToken: number, nextToken: number) => number) {
    // Simple deterministic character-level tokenizer so prefixes & tails are explicit
    const charToId = new Map<string, number>();
    let nextId = 10;
    const idOf = (ch: string): number => {
      let id = charToId.get(ch);
      if (!id) {
        id = nextId++;
        charToId.set(ch, id);
      }
      return id;
    };

    const forwardCalls: Array<{
      inputIds: number[];
      attentionMaskLen: number;
      hasPastKeyValues: boolean;
      pastKeys: string[];
      hasNumLogitsToKeep: boolean;
    }> = [];
    const createdOutputTensors: MockTensor[] = [];
    const prefillLogitTensors: MockTensor[] = [];
    const tailPresentTensors: MockTensor[] = [];
    const prefixPkvTensors: MockTensor[] = [];
    let modelDisposed = false;

    const VOCAB = 128;

    const fakeModel = (async (inputs: Record<string, unknown>): Promise<ModelOutputLike> => {
      const idsTensor = inputs.input_ids as TensorLike;
      const maskTensor = inputs.attention_mask as TensorLike;
      const pkv = inputs.past_key_values as Record<string, MockTensor> | undefined;
      const inputIds = Array.from(idsTensor.data as unknown as BigInt64Array, Number);
      const maskLen = maskTensor.dims[1];
      const hasPkv = Boolean(pkv && Object.keys(pkv).length > 0);
      const pastKeys = pkv ? Object.keys(pkv) : [];
      const hasNumLogitsToKeep = 'num_logits_to_keep' in inputs;

      forwardCalls.push({
        inputIds,
        attentionMaskLen: maskLen,
        hasPastKeyValues: hasPkv,
        pastKeys,
        hasNumLogitsToKeep,
      });

      if (!hasPkv) {
        // Prefill call: return 1 logit row if num_logits_to_keep=1, else full seq
        const seqRows = hasNumLogitsToKeep ? 1 : inputIds.length;
        const rawLogits = new Uint16Array(seqRows * VOCAB);
        // Set logits for the last row based on last token in inputIds
        const prevTok = inputIds[inputIds.length - 1];
        const rowOffset = (seqRows - 1) * VOCAB;
        for (let tok = 0; tok < VOCAB; tok++) {
          // Encode float16 for 0.0, 2.0 (0x4000), or 4.0 (0x4400)
          const score = vocabLogitsByTokenPair(prevTok, tok);
          rawLogits[rowOffset + tok] = score >= 4 ? 0x4400 : score >= 2 ? 0x4000 : 0x0000;
        }
        const logitsTensor = new MockTensor('float16', rawLogits, [1, seqRows, VOCAB], 'gpu-buffer');
        const pk0 = new MockTensor('float16', new Uint16Array(4), [1, 2, inputIds.length, 2], 'gpu-buffer');
        const pv0 = new MockTensor('float16', new Uint16Array(4), [1, 2, inputIds.length, 2], 'gpu-buffer');
        prefillLogitTensors.push(logitsTensor);
        prefixPkvTensors.push(pk0, pv0);
        createdOutputTensors.push(logitsTensor, pk0, pv0);
        return {
          logits: logitsTensor,
          'present.0.key': pk0,
          'present.0.value': pv0,
        };
      }

      // Tail call: verify prefixPkv tensors are NOT disposed while tail runs!
      for (const t of Object.values(pkv!)) {
        if (t.disposed) {
          throw new Error('Attempted to use disposed prefixPkv tensor!');
        }
      }

      const m = inputIds.length;
      const rawLogits = new Float32Array(m * VOCAB);
      for (let r = 0; r < m; r++) {
        const prevTok = inputIds[r];
        for (let tok = 0; tok < VOCAB; tok++) {
          rawLogits[r * VOCAB + tok] = vocabLogitsByTokenPair(prevTok, tok);
        }
      }
      const logitsTensor = new MockTensor('float32', rawLogits, [1, m, VOCAB], 'cpu');
      const tk0 = new MockTensor('float16', new Uint16Array(4), [1, 2, maskLen, 2], 'gpu-buffer');
      const tv0 = new MockTensor('float16', new Uint16Array(4), [1, 2, maskLen, 2], 'gpu-buffer');
      tailPresentTensors.push(tk0, tv0);
      createdOutputTensors.push(logitsTensor, tk0, tv0);
      return {
        logits: logitsTensor,
        'present.0.key': tk0,
        'present.0.value': tv0,
      };
    }) as CausalLmModelLike;

    fakeModel.sessions = { model: { inputNames: ['input_ids', 'attention_mask', 'num_logits_to_keep'] } };
    fakeModel.dispose = async () => {
      modelDisposed = true;
    };

    const fakeModule: TransformersModuleLike = {
      AutoTokenizer: {
        from_pretrained: async () => ({
          encode: (text: string) => [...text].map(idOf),
        }),
      },
      AutoModelForCausalLM: {
        from_pretrained: async () => fakeModel,
      },
      Tensor: MockTensor as unknown as TransformersModuleLike['Tensor'],
      env: {},
    };

    const engine = new WebGpuOpenJevEngine({
      moduleLoader: async () => fakeModule,
    });

    return {
      engine,
      idOf,
      forwardCalls,
      prefillLogitTensors,
      tailPresentTensors,
      prefixPkvTensors,
      createdOutputTensors,
      isModelDisposed: () => modelDisposed,
    };
  }

  it('uses 0 extra forward passes for 1-token tails and disposes all GPU tensors cleanly', async () => {
    const ctx = createMockEngine((_prev, next) => (next === ctx.idOf('完') ? 4.0 : 0.0));
    await ctx.engine.load({
      navigatorOverride: {
        gpu: {
          requestAdapter: async () => ({
            features: new Set(['shader-f16']),
            limits: { maxBufferSize: 1024 * 1024 * 1024 },
          }),
        },
      },
    });

    const res = await ctx.engine.evaluate({
      model: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
      state: 'Page(generic): test',
      questions: {
        'seg-0': {
          type: 'choice',
          instructions: 'pick one',
          prefix: '我打',
          suffix: '',
          options: ['腕', '完'],
        },
      },
    });

    expect(res.answers['seg-0'].answer).toBe('完');
    expect(res.answers['seg-0'].confidence).toBeGreaterThan(0.9);
    // 1 prefill pass only, 0 tail forward passes!
    expect(ctx.forwardCalls.length).toBe(1);
    expect(ctx.forwardCalls[0].hasNumLogitsToKeep).toBe(true);
    expect(ctx.prefillLogitTensors.every((t) => t.disposed)).toBe(true);
    expect(ctx.prefixPkvTensors.every((t) => t.disposed)).toBe(true);

    await ctx.engine.dispose();
    expect(ctx.isModelDisposed()).toBe(true);
  });

  it('reuses remapped prefixPkv for multi-token tails, disposes present.* GPU tensors immediately, and omits num_logits_to_keep on tails', async () => {
    const ctx = createMockEngine((prev, next) => {
      // Reward "是" -> "错" -> "的"
      if (prev === ctx.idOf('是') && next === ctx.idOf('错')) return 3.0;
      if (prev === ctx.idOf('错') && next === ctx.idOf('的')) return 4.0;
      return 0.0;
    });
    await ctx.engine.load({
      navigatorOverride: {
        gpu: {
          requestAdapter: async () => ({
            features: new Set(['shader-f16']),
            limits: { maxBufferSize: 1024 * 1024 * 1024 },
          }),
        },
      },
    });

    const res = await ctx.engine.evaluate({
      model: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
      state: 'Page(generic): test',
      questions: {
        'seg-1': {
          type: 'choice',
          instructions: 'pick one',
          prefix: '答案是',
          suffix: '吧',
          options: ['错的', 'code'],
        },
      },
    });

    expect(res.answers['seg-1'].answer).toBe('错的');
    // 1 prefill + 2 multi-token tail passes (since suffix "吧" makes tails length 3 and 5)
    expect(ctx.forwardCalls.length).toBe(3);
    expect(ctx.forwardCalls[0].hasPastKeyValues).toBe(false);
    expect(ctx.forwardCalls[0].hasNumLogitsToKeep).toBe(true);
    expect(ctx.forwardCalls[1].hasPastKeyValues).toBe(true);
    expect(ctx.forwardCalls[1].pastKeys).toEqual(['past_key_values.0.key', 'past_key_values.0.value']);
    expect(ctx.forwardCalls[1].hasNumLogitsToKeep).toBe(false);
    expect(ctx.forwardCalls[2].hasPastKeyValues).toBe(true);
    expect(ctx.forwardCalls[2].hasNumLogitsToKeep).toBe(false);

    // Verify all tail present.* tensors AND all prefix tensors are disposed after evaluate()
    expect(ctx.tailPresentTensors.length).toBe(4);
    expect(ctx.tailPresentTensors.every((t) => t.disposed)).toBe(true);
    expect(ctx.createdOutputTensors.every((t) => t.disposed)).toBe(true);
  });

  it('respects AbortSignal cancellation between questions and integrates with rescore(RescoreRequest)', async () => {
    const ctx = createMockEngine((prev, next) => {
      if (prev === ctx.idOf('是') && next === ctx.idOf('错')) return 3.0;
      if (prev === ctx.idOf('错') && next === ctx.idOf('的')) return 4.0;
      return 0.0;
    });
    await ctx.engine.load({
      navigatorOverride: {
        gpu: {
          requestAdapter: async () => ({
            features: new Set(['shader-f16']),
            limits: { maxBufferSize: 1024 * 1024 * 1024 },
          }),
        },
      },
    });

    const ac = new AbortController();
    let callCount = 0;
    const origScore = ctx.engine.evaluate.bind(ctx.engine);
    expect(origScore).toBeTypeOf('function');

    // Abort right after first question via a pre-aborted signal
    ac.abort();
    const abortedRes = await ctx.engine.evaluate(
      {
        model: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
        state: 'Page(generic): test',
        questions: {
          'seg-0': {
            type: 'choice',
            instructions: 'pick',
            prefix: '答案',
            suffix: '',
            options: ['是', '时'],
          },
        },
      },
      ac.signal
    );
    expect(abortedRes.aborted).toBe(true);
    expect(ctx.forwardCalls.length).toBe(callCount);

    // Full RescoreRequest adapter returning backendUsed: 'openjev'
    const req: RescoreRequest = {
      requestId: 'req-1',
      pageSummary: '测试',
      domainKind: 'generic',
      leftContext: '',
      segments: [
        {
          id: 'seg-0',
          raw: 'daan',
          text: '答案',
          alternatives: ['答案'],
          uncertain: false,
          userLocked: false,
          lang: 'zh',
        },
        {
          id: 'seg-1',
          raw: 'ui',
          text: '是',
          alternatives: ['是', '时'],
          uncertain: true,
          userLocked: false,
          lang: 'zh',
        },
        {
          id: 'seg-2',
          raw: 'code',
          text: 'code',
          alternatives: ['code', '错的'],
          uncertain: true,
          userLocked: false,
          lang: 'en',
        },
      ],
      settings: {
        aiBackend: 'openjev',
        ollamaUrl: 'http://127.0.0.1:11434',
        ollamaModel: 'qwen2.5:0.5b',
        openjevMinConfidence: 0.55,
      },
    };
    const rescoreOut = await ctx.engine.rescore(req);
    expect(rescoreOut.backendUsed).toBe('openjev');
    expect(rescoreOut.patches.some((p) => p.segmentId === 'seg-2' && p.newText === '错的')).toBe(
      true
    );
  });

  it('clamps lcp when one option is a prefix of another and serializes overlapping evaluate() calls', async () => {
    let activeForwards = 0;
    let maxConcurrentForwards = 0;
    const ctx = createMockEngine((prev, next) => {
      if (prev === ctx.idOf('我') && next === ctx.idOf('们')) return 4.0;
      return 0.0;
    });

    // Spy on concurrent forward execution via moduleLoader wrapper
    const customModule: TransformersModuleLike = {
      AutoTokenizer: {
        from_pretrained: async () => ({
          encode: (text: string) => [...text].map(ctx.idOf),
        }),
      },
      AutoModelForCausalLM: {
        from_pretrained: async () => {
          await ctx.engine.load({
            navigatorOverride: {
              gpu: {
                requestAdapter: async () => ({
                  features: new Set(['shader-f16']),
                  limits: { maxBufferSize: 1024 * 1024 * 1024 },
                }),
              },
            },
          });
          // Return serialized async model wrapper
          const wrapped: CausalLmModelLike = (async (inputs) => {
            activeForwards++;
            maxConcurrentForwards = Math.max(maxConcurrentForwards, activeForwards);
            await new Promise((r) => setTimeout(r, 8));
            try {
              const ids = inputs.input_ids as TensorLike;
              const mask = inputs.attention_mask as TensorLike;
              const arr = Array.from(ids.data as unknown as BigInt64Array, Number);
              const logits = new MockTensor(
                'float32',
                new Float32Array(arr.length * 128),
                [1, arr.length, 128]
              );
              const pk = new MockTensor('float16', new Uint16Array(4), [1, 2, mask.dims[1], 2], 'gpu-buffer');
              const pv = new MockTensor('float16', new Uint16Array(4), [1, 2, mask.dims[1], 2], 'gpu-buffer');
              return { logits, 'present.0.key': pk, 'present.0.value': pv };
            } finally {
              activeForwards--;
            }
          }) as CausalLmModelLike;
          wrapped.sessions = { model: { inputNames: ['input_ids', 'attention_mask'] } };
          return wrapped;
        },
      },
      Tensor: MockTensor as unknown as TransformersModuleLike['Tensor'],
    };

    const serialEngine = new WebGpuOpenJevEngine({
      moduleLoader: async () => customModule,
    });
    await serialEngine.load({
      navigatorOverride: {
        gpu: {
          requestAdapter: async () => ({
            features: new Set(['shader-f16']),
            limits: { maxBufferSize: 1024 * 1024 * 1024 },
          }),
        },
      },
    });

    // Fire two overlapping evaluate() calls with prefix-overlapping options ['我', '我们']
    const [r1, r2] = await Promise.all([
      serialEngine.evaluate({
        model: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
        state: 'Page(generic): test',
        questions: {
          q1: { type: 'choice', instructions: 'pick', prefix: '', suffix: '', options: ['我', '我们'] },
        },
      }),
      serialEngine.evaluate({
        model: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
        state: 'Page(generic): test',
        questions: {
          q2: { type: 'choice', instructions: 'pick', prefix: '', suffix: '', options: ['的', '地'] },
        },
      }),
    ]);

    expect(maxConcurrentForwards).toBe(1);
    expect(r1.answers.q1.answer).toBeTruthy();
    expect(r2.answers.q2.answer).toBeTruthy();
    await serialEngine.dispose();
  });

  it('reads ort_tensor.getData() with proper receiver binding and prevents model disposal / load races', async () => {
    const idOf = (ch: string): number => ch.charCodeAt(0) % 64;
    let ortBoundCorrectly = false;
    let disposedCount = 0;
    let forwardInFlight = false;
    let disposedDuringForward = false;

    const makeOrtTensor = (seqLen: number) => {
      const ortTensor = {
        location: 'gpu-buffer',
        async getData() {
          ortBoundCorrectly = this === ortTensor;
          const arr = new Float32Array(seqLen * 64);
          arr[(seqLen - 1) * 64 + idOf('完')] = 5.0;
          return arr;
        },
      };
      return ortTensor;
    };

    let releaseLoadA!: () => void;
    let loadABlocked = false;
    let modelCount = 0;
    const disposedModels: string[] = [];

    const makeModel = (tag: string, delayForwardMs = 0): CausalLmModelLike => {
      let modelDisposed = false;
      const fn = (async (inputs: Record<string, unknown>): Promise<ModelOutputLike> => {
        forwardInFlight = true;
        if (delayForwardMs > 0) {
          await new Promise((r) => setTimeout(r, delayForwardMs));
        }
        try {
          if (modelDisposed) {
            disposedDuringForward = true;
          }
          const ids = inputs.input_ids as TensorLike;
          const seqLen = ids.dims[1] || 1;
          const logits: TensorLike = {
            type: 'float32',
            dims: [1, seqLen, 64],
            location: 'gpu-buffer',
            ort_tensor: makeOrtTensor(seqLen),
          };
          return { logits };
        } finally {
          forwardInFlight = false;
        }
      }) as CausalLmModelLike;
      fn.sessions = { model: { inputNames: ['input_ids', 'attention_mask'] } };
      fn.dispose = async () => {
        if (forwardInFlight) {
          disposedDuringForward = true;
        }
        modelDisposed = true;
        disposedCount++;
        disposedModels.push(tag);
      };
      return fn;
    };

    const engine = new WebGpuOpenJevEngine({
      moduleLoader: async () => ({
        AutoTokenizer: {
          from_pretrained: async () => ({
            encode: (text: string) => [...text].map(idOf),
          }),
        },
        AutoModelForCausalLM: {
          from_pretrained: async (id: string) => {
            modelCount++;
            if (id === 'onnx-community/Qwen3-0.6B-ONNX-OPT' && !loadABlocked) {
              loadABlocked = true;
              await new Promise<void>((resolve) => {
                releaseLoadA = resolve;
              });
            }
            return makeModel(`${id}#${modelCount}`, 25);
          },
        },
        Tensor: MockTensor as unknown as TransformersModuleLike['Tensor'],
      }),
    });

    const navOverride = {
      gpu: {
        requestAdapter: async () => ({
          features: new Set(['shader-f16']),
          limits: { maxBufferSize: 1024 * 1024 * 1024 },
        }),
      },
    };

    // 1. Start load A, then supersede with load B -> stale load A model is immediately disposed!
    const loadAPromise = engine.load({
      modelId: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
      navigatorOverride: navOverride,
    });
    await new Promise((r) => setTimeout(r, 10));
    const loadBPromise = engine.load({
      modelId: 'onnx-community/Qwen2.5-0.5B-Instruct',
      navigatorOverride: navOverride,
    });
    releaseLoadA();
    await expect(loadAPromise).rejects.toThrow();
    const loadedB = await loadBPromise;
    expect(loadedB.modelId).toBe('onnx-community/Qwen2.5-0.5B-Instruct');
    expect(disposedModels).toContain('onnx-community/Qwen3-0.6B-ONNX-OPT#1');

    // 2. ort_tensor.getData() bound correctly AND switching models serializes disposal behind active evaluate()
    const evalPromise = engine.evaluate({
      model: loadedB.modelId,
      state: 'Page(generic): test',
      questions: {
        q1: { type: 'choice', instructions: 'pick', prefix: '打', suffix: '', options: ['腕', '完'] },
      },
    });
    const reloadPromise = engine.load({
      modelId: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
      navigatorOverride: navOverride,
    });
    const [evalRes, loadedA2] = await Promise.all([evalPromise, reloadPromise]);
    expect(ortBoundCorrectly).toBe(true);
    expect(evalRes.answers.q1.answer).toBe('完');
    expect(disposedDuringForward).toBe(false);
    expect(loadedA2.modelId).toBe('onnx-community/Qwen3-0.6B-ONNX-OPT');
    expect(disposedCount).toBeGreaterThanOrEqual(2);

    await engine.dispose();
  });
});

describe('ReselectBar mobile touchstart tap & vertical touchmove swipe', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
  });

  it('commits child tap selection on touchend (without stopPropagation) and preserves editor focus', () => {
    let capturedShadow: ShadowRoot | null = null;
    const origAttach = HTMLElement.prototype.attachShadow;
    const attachSpy = vi
      .spyOn(HTMLElement.prototype, 'attachShadow')
      .mockImplementation(function (this: HTMLElement, init: ShadowRootInit) {
        const sr = origAttach.call(this, init);
        capturedShadow = sr;
        return sr;
      });

    try {
      const input = document.createElement('input');
      document.body.appendChild(input);
      input.focus();

      const onSelect = vi.fn();
      const onStep = vi.fn();
      const bar = new ReselectBar({ onSelect, onStep });

      bar.show({
        element: input,
        segment: makeDecodedSegment({
          alternatives: ['双拼', '爽平', '双频', 'uhkl'],
          selectedIndex: 1,
        }),
        selectedIndex: 1,
        isMultiline: false,
      });

      expect(bar.isVisible()).toBe(true);
      const barEl = capturedShadow!.querySelector('.vi-bar') as HTMLElement;
      const topBtn = capturedShadow!.querySelector('.vi-step-btn') as HTMLElement;
      const metaEl = capturedShadow!.querySelector('.vi-meta') as HTMLElement;
      const cands = Array.from(capturedShadow!.querySelectorAll('.vi-cand')) as HTMLElement[];
      const targetCand = cands.find((c) => c.getAttribute('data-active') !== 'true')!;

      let barSawChildTouchStart = false;
      barEl.addEventListener('touchstart', () => {
        barSawChildTouchStart = true;
      });

      const stepUpStart = makeFakeTouchEvent('touchstart', 100);
      topBtn.dispatchEvent(stepUpStart);
      expect(stepUpStart.defaultPrevented).toBe(true);
      expect(barSawChildTouchStart).toBe(true);
      expect(onStep).not.toHaveBeenCalled();
      topBtn.dispatchEvent(makeFakeTouchEvent('touchend', 100));
      expect(onStep).toHaveBeenCalledWith(-1);

      const stepDownStart = makeFakeTouchEvent('touchstart', 200);
      metaEl.dispatchEvent(stepDownStart);
      expect(stepDownStart.defaultPrevented).toBe(true);
      expect(onStep).toHaveBeenCalledTimes(1);
      metaEl.dispatchEvent(makeFakeTouchEvent('touchend', 200));
      expect(onStep).toHaveBeenCalledWith(1);

      const candStart = makeFakeTouchEvent('touchstart', 150);
      targetCand.dispatchEvent(candStart);
      expect(candStart.defaultPrevented).toBe(true);
      expect(onSelect).not.toHaveBeenCalled();
      targetCand.dispatchEvent(makeFakeTouchEvent('touchend', 150));
      expect(onSelect).toHaveBeenCalledTimes(1);
      expect(document.activeElement).toBe(input);

      bar.destroy();
    } finally {
      attachSpy.mockRestore();
    }
  });

  it('supports vertical touch-swipe (~24px step threshold) initiated directly on hit-testable children (.vi-cand and .vi-step-btn)', () => {
    let capturedShadow: ShadowRoot | null = null;
    const origAttach = HTMLElement.prototype.attachShadow;
    const attachSpy = vi
      .spyOn(HTMLElement.prototype, 'attachShadow')
      .mockImplementation(function (this: HTMLElement, init: ShadowRootInit) {
        const sr = origAttach.call(this, init);
        capturedShadow = sr;
        return sr;
      });

    try {
      const input = document.createElement('input');
      document.body.appendChild(input);

      const onSelect = vi.fn();
      const bar = new ReselectBar({ onSelect });
      bar.show({
        element: input,
        segment: makeDecodedSegment({
          alternatives: ['双拼', '爽平', '双频', 'uhkl'],
          selectedIndex: 0,
        }),
        selectedIndex: 0,
        isMultiline: false,
      });

      const targetCand = Array.from(capturedShadow!.querySelectorAll<HTMLElement>('.vi-cand')).find(
        (c) => c.getAttribute('data-active') !== 'true'
      )!;
      targetCand.dispatchEvent(makeFakeTouchEvent('touchstart', 200));

      // Small move (<24px) does not step yet
      const smallMove = makeFakeTouchEvent('touchmove', 188);
      targetCand.dispatchEvent(smallMove);
      expect(smallMove.defaultPrevented).toBe(true);
      expect(bar.getState().selectedIndex).toBe(0);

      // Crossing >= 24px swipe up steps +1 (even though renderCandidates detaches targetCand!)
      const stepMove = makeFakeTouchEvent('touchmove', 170);
      targetCand.dispatchEvent(stepMove);
      expect(stepMove.defaultPrevented).toBe(true);
      expect(bar.getState().selectedIndex).toBe(1);
      expect(targetCand.isConnected).toBe(false);

      // Continuing swipe on detached original touch target still steps cleanly
      targetCand.dispatchEvent(makeFakeTouchEvent('touchmove', 142));
      expect(bar.getState().selectedIndex).toBe(2);

      // Swiping down >= 24px (accum starts at -10, +36 -> +26) steps back -1, and touchend after swipe MUST NOT commit tap selection
      targetCand.dispatchEvent(makeFakeTouchEvent('touchmove', 178));
      expect(bar.getState().selectedIndex).toBe(1);
      targetCand.dispatchEvent(makeFakeTouchEvent('touchend', 178));
      expect(onSelect).not.toHaveBeenCalled();

      // Also verify vertical swipe initiated directly on .vi-step-btn
      const topBtn = capturedShadow!.querySelector('.vi-step-btn') as HTMLElement;
      topBtn.dispatchEvent(makeFakeTouchEvent('touchstart', 200));
      topBtn.dispatchEvent(makeFakeTouchEvent('touchmove', 170));
      expect(bar.getState().selectedIndex).toBe(2);
      topBtn.dispatchEvent(makeFakeTouchEvent('touchend', 170));
      expect(bar.getState().selectedIndex).toBe(2);

      bar.destroy();
    } finally {
      attachSpy.mockRestore();
    }
  });
});

describe('TouchKeyboard Xiaohe mapping, synthetic dispatch, and notCanceled fallback', () => {
  beforeEach(() => {
    document.body.innerHTML = '';
  });

  afterEach(() => {
    document.querySelectorAll('[data-voidinput-ui]').forEach((el) => el.remove());
  });

  it('has 100% accurate Xiaohe hints matching src/core/xiaohe.ts for all 26 letters', () => {
    expect(Object.keys(XIAOHE_KEY_HINTS).sort().join('')).toBe('abcdefghijklmnopqrstuvwxyz');
    for (const [k, hint] of Object.entries(XIAOHE_KEY_HINTS)) {
      const expectedFinals = XIAOHE_FINAL_TO_PINYIN[k] ?? [];
      const expectedInit = XIAOHE_INITIAL_TO_PINYIN[k];
      const parts = hint.split('/');
      for (const part of parts) {
        const matchesFinal = expectedFinals.includes(part);
        const matchesInit = expectedInit === part;
        expect(matchesFinal || matchesInit).toBe(true);
      }
    }
    expect(XIAOHE_KEY_HINTS.k).toBe('ing');
    expect(XIAOHE_KEY_HINTS.l).toBe('iang');
  });

  it('dispatches Xiaohe keys into VoidInputController, handles notCanceled native fallbacks, and opens ReselectBar via Shift tap without dismissing on touchstart', async () => {
    const controller = new VoidInputController({
      doc: document,
      lexicon: createFallbackLexicon(),
      settings: { defaultActive: true, aiBackend: 'heuristic' },
    });
    await controller.init();

    const textarea = document.createElement('textarea');
    document.body.appendChild(textarea);

    const kbdWrap = document.createElement('div');
    document.body.appendChild(kbdWrap);

    const kbd = new TouchKeyboard({
      container: kbdWrap,
      getTarget: () => textarea,
      onToggleMode: async () => {
        await controller.handleToggleActivation();
      },
    });

    textarea.focus();
    textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    const keyBtn = (key: string): HTMLElement => {
      const found = Array.from(kbdWrap.querySelectorAll<HTMLElement>('.vi-kbd-key')).find(
        (el) => el.getAttribute('data-key') === key
      );
      if (!found) {
        throw new Error(`Missing key button for ${JSON.stringify(key)}`);
      }
      return found;
    };

    // 1. Tap 'w' then 'o' via touchstart -> VoidInput cancels native and outputs "我"
    const wEv = makeFakeTouchEvent('touchstart', 500);
    keyBtn('w').dispatchEvent(wEv);
    expect(wEv.defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(textarea);

    keyBtn('o').dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(textarea.value).toBe('我');

    // 2. Tap ' ' (Space after Chinese -> VoidInput commits and writes space; check second space fallback)
    keyBtn(' ').dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(textarea.value).toBe('我 ');

    // Outside active clause, Space triggers native notCanceled === true fallback!
    keyBtn(' ').dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(textarea.value).toBe('我  ');

    // Backspace outside active clause triggers native notCanceled === true fallback!
    keyBtn('Backspace').dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(textarea.value).toBe('我 ');

    // Enter triggers native newline fallback in <textarea>
    keyBtn('Enter').dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(textarea.value).toBe('我 \n');

    // Switch to 123/标点 and tap digit '1' (notCanceled === true native insertion)
    const symToggle = kbdWrap.querySelector('[data-action="toggle-symbols"]') as HTMLElement;
    symToggle.dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(kbd.getLayout()).toBe('symbols');
    keyBtn('1').dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(textarea.value).toBe('我 \n1');

    // Switch back to ABC and type "ui" -> tap 选词 (Shift) to open ReselectBar!
    (kbdWrap.querySelector('[data-action="toggle-symbols"]') as HTMLElement).dispatchEvent(
      makeFakeTouchEvent('touchstart', 500)
    );
    keyBtn('u').dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    keyBtn('i').dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(textarea.value).toBe('我 \n1是');

    const reselectBtn = kbdWrap.querySelector('[data-action="reselect"]') as HTMLElement;
    reselectBtn.dispatchEvent(makeFakeTouchEvent('touchstart', 500));
    expect(controller.getReselectBar().isVisible()).toBe(true);

    // Ensure touchstart inside ReselectBar host is NOT dismissed by controller's capture touchstart
    const barHost = controller.getReselectBar().getHostElement()!;
    const touchInBar = new Event('touchstart', { bubbles: true, cancelable: true });
    Object.defineProperty(touchInBar, 'composedPath', {
      configurable: true,
      value: () => [barHost, document.body, document],
    });
    barHost.dispatchEvent(touchInBar);
    expect(controller.getReselectBar().isVisible()).toBe(true);

    kbd.destroy();
    controller.destroy();
  });

  it('prevents hover-out ghost Shift, double-fired onRelease, and long-press self-cancel on shiftBtn', async () => {
    vi.useFakeTimers();
    try {
      const controller = new VoidInputController({
        doc: document,
        lexicon: createFallbackLexicon(),
        settings: { defaultActive: true, aiBackend: 'heuristic' },
      });
      await controller.init();

      const textarea = document.createElement('textarea');
      document.body.appendChild(textarea);

      const kbdWrap = document.createElement('div');
      document.body.appendChild(kbdWrap);
      controller.registerUiContainer(kbdWrap);

      const kbd = new TouchKeyboard({
        container: kbdWrap,
        getTarget: () => textarea,
      });

      textarea.focus();
      textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

      const keyBtn = (key: string): HTMLElement =>
        Array.from(kbdWrap.querySelectorAll<HTMLElement>('.vi-kbd-key')).find(
          (el) => el.getAttribute('data-key') === key
        )!;

      // Type "ui" so ReselectBar can open on Shift tap
      keyBtn('u').dispatchEvent(makeFakePointerEvent('pointerdown', { pointerType: 'touch' }));
      keyBtn('u').dispatchEvent(makeFakePointerEvent('pointerup', { pointerType: 'touch' }));
      keyBtn('i').dispatchEvent(makeFakePointerEvent('pointerdown', { pointerType: 'touch' }));
      keyBtn('i').dispatchEvent(makeFakePointerEvent('pointerup', { pointerType: 'touch' }));
      expect(textarea.value).toBe('是');

      const shiftBtn = kbdWrap.querySelector('[data-action="shift"]') as HTMLElement;
      const shiftSpy = vi.spyOn(kbd, 'dispatchShiftTap');

      // 1. Hover-out (pointerleave without prior press) must NOT fire dispatchShiftTap
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerleave', { pointerType: 'mouse' }));
      expect(shiftSpy).not.toHaveBeenCalled();
      expect(controller.getReselectBar().isVisible()).toBe(false);

      // 2. Non-primary mouse button (right click) must NOT trigger press/release
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerdown', { pointerType: 'mouse', button: 2 }));
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerup', { pointerType: 'mouse', button: 2 }));
      expect(shiftSpy).not.toHaveBeenCalled();

      // 3. Realistic tap (pointerdown + touchstart + pointerup + touchend + mouseup) fires dispatchShiftTap ONCE
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerdown', { pointerType: 'touch' }));
      shiftBtn.dispatchEvent(makeFakeTouchEvent('touchstart', 500));
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerup', { pointerType: 'touch' }));
      shiftBtn.dispatchEvent(makeFakeTouchEvent('touchend', 500));
      shiftBtn.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true }));
      expect(shiftSpy).toHaveBeenCalledTimes(1);
      expect(controller.getReselectBar().isVisible()).toBe(true);

      // 4. Symmetric order (touchstart -> pointerdown -> touchend -> pointerup) also fires ONCE (closing ReselectBar cleanly)
      shiftBtn.dispatchEvent(makeFakeTouchEvent('touchstart', 500));
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerdown', { pointerType: 'touch' }));
      shiftBtn.dispatchEvent(makeFakeTouchEvent('touchend', 500));
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerup', { pointerType: 'touch' }));
      expect(shiftSpy).toHaveBeenCalledTimes(2);
      expect(controller.getReselectBar().isVisible()).toBe(false);

      // 5. Long-press (>= 320ms) followed by pointerup + touchend stays in shiftUpper = 'once' without self-cancelling
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerdown', { pointerType: 'touch' }));
      shiftBtn.dispatchEvent(makeFakeTouchEvent('touchstart', 500));
      vi.advanceTimersByTime(350);
      expect(kbd.getShiftUpperState()).toBe('once');
      shiftBtn.dispatchEvent(makeFakePointerEvent('pointerup', { pointerType: 'touch' }));
      shiftBtn.dispatchEvent(makeFakeTouchEvent('touchend', 500));
      expect(kbd.getShiftUpperState()).toBe('once');
      expect(shiftSpy).toHaveBeenCalledTimes(2);

      shiftSpy.mockRestore();
      kbd.destroy();
      controller.destroy();
    } finally {
      vi.useRealTimers();
    }
  });

  it('rejects spoofed [data-voidinput-ui], trusts registered uiContainers, and clears activeElement on focusout to document.body', async () => {
    const controller = new VoidInputController({
      doc: document,
      lexicon: createFallbackLexicon(),
      settings: { defaultActive: true, aiBackend: 'heuristic' },
    });
    await controller.init();

    const textarea = document.createElement('textarea');
    document.body.appendChild(textarea);

    const spoofEl = document.createElement('button');
    spoofEl.setAttribute('data-voidinput-ui', 'spoof');
    document.body.appendChild(spoofEl);

    const trustedUi = document.createElement('div');
    const trustedBtn = document.createElement('button');
    trustedUi.appendChild(trustedBtn);
    document.body.appendChild(trustedUi);
    controller.registerUiContainer(trustedUi);

    textarea.focus();
    textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    for (const ch of 'ui') {
      textarea.dispatchEvent(new KeyboardEvent('keydown', { key: ch, bubbles: true, cancelable: true }));
    }
    textarea.dispatchEvent(new KeyboardEvent('keydown', { key: 'Shift', code: 'ShiftLeft', bubbles: true, cancelable: true }));
    textarea.dispatchEvent(new KeyboardEvent('keyup', { key: 'Shift', code: 'ShiftLeft', bubbles: true, cancelable: true }));
    expect(controller.getReselectBar().isVisible()).toBe(true);

    // Untrusted [data-voidinput-ui] spoof must NOT keep preview open or preserve activeElement
    spoofEl.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true }));
    expect(controller.getReselectBar().isVisible()).toBe(false);

    // Focus moves from textarea into registered UI container -> activeElement & CaretIndicator stay intact
    textarea.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: trustedBtn }));
    expect(controller.getCaretIndicator().getState().phase).not.toBe('hidden');

    // Focus then leaves registered UI container to document.body -> cleans up activeElement cleanly
    trustedBtn.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: document.body }));
    expect(controller.getCaretIndicator().getState().phase).toBe('hidden');

    // Re-focus and check spoofed [data-voidinput-ui] on focusout DOES clear activeElement
    textarea.focus();
    textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    expect(controller.getCaretIndicator().getState().phase).not.toBe('hidden');
    textarea.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: spoofEl }));
    expect(controller.getCaretIndicator().getState().phase).toBe('hidden');

    controller.destroy();
  });

  it('boots full demo HTML/JS with zero unsolicited 127.0.0.1 fetches, extracts visible Layer 0 hotwords immediately, and checks OpenJev only on click', async () => {
    const origChrome = (globalThis as { chrome?: unknown }).chrome;
    const origFetch = globalThis.fetch;
    delete (globalThis as { chrome?: unknown }).chrome;

    const fallback = createFallbackLexicon();
    const fetchCalls: string[] = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      fetchCalls.push(url);
      if (url.endsWith('/health')) {
        return {
          ok: true,
          status: 200,
          json: async () => ({ service: 'openjev', status: 'ok', model: 'qwen2.5-0.5b' }),
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => fallback,
      };
    }) as unknown as typeof fetch;

    const capturedReselectShadows: ShadowRoot[] = [];
    const origAttachShadow = HTMLElement.prototype.attachShadow;
    HTMLElement.prototype.attachShadow = function (init: ShadowRootInit): ShadowRoot {
      const root = origAttachShadow.call(this, init);
      if ((this as HTMLElement).getAttribute?.('data-voidinput-ui') === 'reselect-bar') {
        capturedReselectShadows.push(root);
      }
      return root;
    };

    try {
      const zeroNetProbe = await probeChromeBuiltinAvailability();
      expect(zeroNetProbe.available).toBe(false);
      expect(fetchCalls).toEqual([]);

      const fsSpec: string = 'node:fs';
      const pathSpec: string = 'node:path';
      const fsMod = (await import(/* @vite-ignore */ fsSpec)) as {
        readFileSync: (path: string, enc: string) => string;
      };
      const pathMod = (await import(/* @vite-ignore */ pathSpec)) as {
        resolve: (...parts: string[]) => string;
      };
      const proc = (globalThis as unknown as { process: { cwd: () => string } }).process;
      const htmlPath = pathMod.resolve(proc.cwd(), 'src/demo/index.html');
      const html = fsMod.readFileSync(htmlPath, 'utf8');
      const bodyMatch = html.match(/<body[^>]*>([\s\S]*)<\/body>/i);
      expect(bodyMatch).toBeTruthy();
      document.body.innerHTML = bodyMatch![1].replace(/<script[\s\S]*?<\/script>/gi, '');

      await initDemo();
      await new Promise((r) => setTimeout(r, 20));

      // Zero unsolicited 127.0.0.1 / localhost fetches on page load!
      expect(fetchCalls).toEqual(['./data/lexicon.json']);

      const dictPill = document.getElementById('dictStatusPill')!;
      expect(dictPill.textContent).toContain('词典');

      // Layer 0 hotwords are extracted immediately BEFORE opening #controlsDrawer
      expect(document.getElementById('controlsDrawer')!.hidden).toBe(true);
      const badgeBefore = document.getElementById('hotwordCountBadge')!.textContent ?? '';
      const countMatch = badgeBefore.match(/热词:\s*(\d+)/);
      expect(countMatch).toBeTruthy();
      expect(Number(countMatch![1])).toBeGreaterThanOrEqual(5);

      // Enable touch keyboard and type 'w' 'o' -> '我', plus hotword 'typescript' -> 'TypeScript'
      const kbdToggle = document.getElementById('toggleKeyboardChk') as HTMLInputElement;
      if (!kbdToggle.checked) {
        kbdToggle.click();
      }
      const textarea = document.getElementById('demoTextarea') as HTMLTextAreaElement;
      expect(textarea.getAttribute('inputmode')).toBe('none');

      const wBtn = Array.from(document.querySelectorAll<HTMLElement>('.vi-kbd-key')).find(
        (el) => el.getAttribute('data-key') === 'w'
      )!;
      const oBtn = Array.from(document.querySelectorAll<HTMLElement>('.vi-kbd-key')).find(
        (el) => el.getAttribute('data-key') === 'o'
      )!;
      wBtn.dispatchEvent(makeFakeTouchEvent('touchstart', 500));
      oBtn.dispatchEvent(makeFakeTouchEvent('touchstart', 500));
      expect(textarea.value).toBe('我');

      // Open collapsible drawer & verify hotwords stay populated
      const drawerBtn = document.getElementById('drawerToggleBtn') as HTMLButtonElement;
      drawerBtn.click();
      expect(document.getElementById('controlsDrawer')!.hidden).toBe(false);
      expect(document.getElementById('hotwordCountBadge')!.textContent).toMatch(/热词:\s*\d+/);

      // Explicit checkOpenJevBtn click fetches ONLY /health (never Ollama :11434)
      const checkBtn = document.getElementById('checkOpenJevBtn') as HTMLButtonElement;
      checkBtn.click();
      await new Promise((r) => setTimeout(r, 20));
      expect(fetchCalls).toEqual(['./data/lexicon.json', 'http://127.0.0.1:8765/health']);

      // Finding 4: clicking triggerReselectBtn while caret is on an uncertain word opens ReselectBar ONCE
      // and does NOT immediately close/reopen via mouse popup trigger
      textarea.value = '';
      textarea.setSelectionRange(0, 0);
      textarea.focus();
      textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      for (const ch of 'ui') {
        textarea.dispatchEvent(new KeyboardEvent('keydown', { key: ch, bubbles: true, cancelable: true }));
        textarea.dispatchEvent(new KeyboardEvent('keyup', { key: ch, bubbles: true, cancelable: true }));
      }
      expect(textarea.value).toBe('是');
      const getBarVisible = () =>
        capturedReselectShadows[capturedReselectShadows.length - 1]
          ?.querySelector('.vi-bar')
          ?.getAttribute('data-visible');
      const triggerBtn = document.getElementById('triggerReselectBtn') as HTMLButtonElement;
      triggerBtn.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, button: 0 }));
      triggerBtn.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, button: 0 }));
      expect(getBarVisible()).not.toBe('true');
      triggerBtn.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, button: 0 }));
      expect(getBarVisible()).toBe('true');

      // Pressing Escape cancels/closes it cleanly
      textarea.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
      textarea.dispatchEvent(new KeyboardEvent('keyup', { key: 'Escape', bubbles: true, cancelable: true }));
      expect(getBarVisible()).toBe('false');

      window.dispatchEvent(new Event('pagehide'));
    } finally {
      HTMLElement.prototype.attachShadow = origAttachShadow;
      globalThis.fetch = origFetch;
      if (origChrome !== undefined) {
        (globalThis as { chrome?: unknown }).chrome = origChrome;
      }
    }
  });

  it('replaces selected text cleanly in applyNativeKeyFallback for both textarea and contentEditable', () => {
    const ta = document.createElement('textarea');
    ta.value = 'abcdef';
    document.body.appendChild(ta);
    ta.focus();
    ta.setSelectionRange(1, 4);
    applyNativeKeyFallback(ta, 'X');
    expect(ta.value).toBe('aXef');
    ta.setSelectionRange(0, 2);
    applyNativeKeyFallback(ta, 'Backspace');
    expect(ta.value).toBe('ef');
    ta.remove();

    const ce = document.createElement('div');
    ce.setAttribute('contenteditable', 'true');
    ce.innerHTML = 'hello <b>world</b>!';
    document.body.appendChild(ce);
    ce.focus();
    const sel = window.getSelection()!;
    const r = document.createRange();
    r.setStart(ce.querySelector('b')!.firstChild as Text, 0);
    r.setEnd(ce.lastChild as Text, 1);
    sel.removeAllRanges();
    sel.addRange(r);
    applyNativeKeyFallback(ce, '!');
    expect(ce.textContent).toBe('hello !');
    ce.remove();
  });
});

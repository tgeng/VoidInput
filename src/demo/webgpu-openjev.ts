import {
  applySpanPatchesToRequest,
  buildOpenJevRequest,
  buildOpenJevSpanRequest,
  getOpenJevTargetSlots,
  parseOpenJevResponse,
  parseOpenJevSpanResponse,
  type OpenJevChoiceAnswer,
  type OpenJevChoiceQuestion,
  type OpenJevSystemOneRequest,
} from '../ai/openjev';
import { DEFAULT_SETTINGS } from '../shared/constants';
import type {
  RescoreConfirmation,
  RescoreRequest,
  RescoreResponse,
} from '../shared/types';

export const TRANSFORMERS_CDN_URL =
  'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

export type WebGpuModelId =
  | 'onnx-community/Qwen3-0.6B-ONNX-OPT'
  | 'onnx-community/Qwen2.5-0.5B-Instruct';

export interface WebGpuModelOption {
  id: WebGpuModelId;
  label: string;
  approxSizeMb: { q4f16: number; q4: number };
  description: string;
}

export const WEBGPU_MODELS: ReadonlyArray<WebGpuModelOption> = [
  {
    id: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
    label: 'Qwen3-0.6B-ONNX-OPT',
    approxSizeMb: { q4f16: 339, q4: 385 },
    description: '推荐默认 · 体积更轻 · 原生 ONNX 图优化',
  },
  {
    id: 'onnx-community/Qwen2.5-0.5B-Instruct',
    label: 'Qwen2.5-0.5B-Instruct',
    approxSizeMb: { q4f16: 461, q4: 750 },
    description: '备选模型 · Qwen2.5 0.5B Instruct',
  },
];

export interface WebGpuSupportInfo {
  supported: boolean;
  hasFp16: boolean;
  recommendedDtype: 'q4f16' | 'q4';
  maxBufferSizeBytes: number;
  isIosLike: boolean;
  iosMemoryWarning: boolean;
  reason?: string;
  advisory?: string;
}

export interface WebGpuLoadProgress {
  status: string;
  file?: string;
  loadedBytes: number;
  totalBytes: number;
  percent: number;
}

export interface TensorLike {
  type?: string;
  dims: number[];
  data?: ArrayLike<number>;
  location?: string;
  getData?: () => Promise<ArrayLike<number>>;
  ort_tensor?: {
    location?: string;
    getData?: () => Promise<ArrayLike<number>>;
    dispose?: () => void;
  };
  dispose?: () => void;
}

export interface TokenizerLike {
  encode: (text: string, options?: { add_special_tokens?: boolean }) => number[];
}

export interface ModelOutputLike {
  logits: TensorLike;
  past_key_values?: Record<string, TensorLike>;
  [key: string]: unknown;
}

export interface CausalLmModelLike {
  (inputs: Record<string, unknown>): Promise<ModelOutputLike>;
  sessions?: {
    model?: {
      inputNames?: string[];
    };
  };
  dispose?: () => Promise<unknown> | void;
}

export type TensorConstructorLike = new (
  type: string,
  data: ArrayLike<number> | ArrayLike<bigint>,
  dims: number[]
) => TensorLike;

export interface TransformersModuleLike {
  AutoTokenizer: {
    from_pretrained: (
      modelId: string,
      options?: Record<string, unknown>
    ) => Promise<TokenizerLike>;
  };
  AutoModelForCausalLM: {
    from_pretrained: (
      modelId: string,
      options?: Record<string, unknown>
    ) => Promise<CausalLmModelLike>;
  };
  Tensor: TensorConstructorLike;
  env?: {
    allowLocalModels?: boolean;
    allowRemoteModels?: boolean;
    useBrowserCache?: boolean;
  };
}

export interface WebGpuOpenJevOptions {
  modelId?: WebGpuModelId;
  nCtx?: number;
  temperature?: number;
  cdnUrl?: string;
  /** Optional module loader injection for unit testing without network access. */
  moduleLoader?: () => Promise<TransformersModuleLike>;
  onProgress?: (progress: WebGpuLoadProgress) => void;
}

interface NavigatorGpuAdapterLike {
  features?: {
    has?: (feature: string) => boolean;
  };
  limits?: {
    maxBufferSize?: number;
  };
}

interface NavigatorLike {
  gpu?: {
    requestAdapter?: () => Promise<NavigatorGpuAdapterLike | null>;
  };
  userAgent?: string;
  platform?: string;
  maxTouchPoints?: number;
}

const LOW_BUFFER_THRESHOLD_BYTES = 512 * 1024 * 1024;
const CJK_RE = /[\u4e00-\u9fff]/;
const ASCII_WORD_RE = /[A-Za-z0-9_]/;

class WebGpuAbortError extends Error {
  constructor() {
    super('WebGPU OpenJev inference aborted');
    this.name = 'AbortError';
  }
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

/**
 * Probe WebGPU availability, `shader-f16` capability, and iOS/low-VRAM safety warnings.
 * Never falls back silently to slow CPU WASM for 0.5B/0.6B inference.
 */
export async function probeWebGpuSupport(
  navOverride?: NavigatorLike | null
): Promise<WebGpuSupportInfo> {
  const nav: NavigatorLike | undefined =
    navOverride !== undefined
      ? navOverride ?? undefined
      : typeof navigator !== 'undefined'
        ? (navigator as unknown as NavigatorLike)
        : undefined;

  const ua = nav?.userAgent ?? '';
  const platform = nav?.platform ?? '';
  const maxTouchPoints = Number(nav?.maxTouchPoints ?? 0);
  const isIosLike =
    /iPad|iPhone|iPod/.test(ua) || (platform === 'MacIntel' && maxTouchPoints > 1);

  if (!nav || !('gpu' in nav) || !nav.gpu || typeof nav.gpu.requestAdapter !== 'function') {
    return {
      supported: false,
      hasFp16: false,
      recommendedDtype: 'q4',
      maxBufferSizeBytes: 0,
      isIosLike,
      iosMemoryWarning: isIosLike,
      reason: '当前浏览器不支持 WebGPU（navigator.gpu 不可用），已保持本地快速启发式解码。',
      ...(isIosLike
        ? { advisory: 'iOS / iPadOS 设备内存限制较严，暂不建议自动下载大模型。' }
        : {}),
    };
  }

  let adapter: NavigatorGpuAdapterLike | null = null;
  try {
    adapter = await nav.gpu.requestAdapter();
  } catch (err) {
    return {
      supported: false,
      hasFp16: false,
      recommendedDtype: 'q4',
      maxBufferSizeBytes: 0,
      isIosLike,
      iosMemoryWarning: isIosLike,
      reason: `WebGPU 初始化失败：${err instanceof Error ? err.message : '无法获取 GPU 适配器'}`,
    };
  }

  if (!adapter) {
    return {
      supported: false,
      hasFp16: false,
      recommendedDtype: 'q4',
      maxBufferSizeBytes: 0,
      isIosLike,
      iosMemoryWarning: isIosLike,
      reason: '未检测到可用的 WebGPU GPU 适配器，已保持本地快速启发式解码。',
    };
  }

  const hasFp16 = Boolean(adapter.features?.has?.('shader-f16'));
  const recommendedDtype: 'q4f16' | 'q4' = hasFp16 ? 'q4f16' : 'q4';
  const maxBufferSizeBytes = Number(adapter.limits?.maxBufferSize ?? 0);
  const lowBuffer = maxBufferSizeBytes > 0 && maxBufferSizeBytes < LOW_BUFFER_THRESHOLD_BYTES;
  const iosMemoryWarning = isIosLike || lowBuffer;

  let advisory: string | undefined;
  if (isIosLike && lowBuffer) {
    const maxMiB = Math.round(maxBufferSizeBytes / (1024 * 1024));
    advisory = `检测到 iOS / iPadOS 且单缓冲区上限仅 ${maxMiB} MiB（< 512 MiB），加载 339–461 MiB 模型可能触发 Safari 内存回收或标签页重载。`;
  } else if (isIosLike) {
    advisory =
      '检测到 iOS / iPadOS 设备：Safari 对单标签页 WebGPU 显存限制较严，加载 339–461 MiB 模型可能触发内存重载，请按需手动启用。';
  } else if (lowBuffer) {
    const maxMiB = Math.round(maxBufferSizeBytes / (1024 * 1024));
    advisory = `当前 GPU maxBufferSize 为 ${maxMiB} MiB（低于 512 MiB），运行大模型时可能受显存限制。`;
  }

  return {
    supported: true,
    hasFp16,
    recommendedDtype,
    maxBufferSizeBytes,
    isIosLike,
    iosMemoryWarning,
    ...(advisory ? { advisory } : {}),
  };
}

/**
 * Convert a single IEEE-754 binary16 (uint16 bit pattern) value to JS number (float32 range).
 */
export function float16ToFloat32(bits: number): number {
  const h = bits & 0xffff;
  const sign = (h & 0x8000) !== 0 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x03ff;

  if (exp === 0) {
    if (frac === 0) {
      return sign === -1 ? -0 : 0;
    }
    // Subnormal: (-1)^s * 2^(-14) * (frac / 1024) = (-1)^s * frac * 2^(-24)
    return sign * frac * 5.960464477539063e-8;
  }

  if (exp === 0x1f) {
    return frac === 0 ? sign * Infinity : Number.NaN;
  }

  // Normal: (-1)^s * 2^(exp - 15) * (1 + frac / 1024)
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

/**
 * Extract one sequence row from a model logits tensor as a `Float32Array`,
 * safely decoding IEEE-754 `float16` stored in `Uint16Array` when native `Float16Array`
 * is absent or not used by the runtime.
 */
export function extractLogitsRowFloat32(logits: TensorLike, rowIndex: number): Float32Array {
  const dims = logits.dims ?? [];
  if (dims.length === 0) {
    throw new Error('Logits tensor has empty dims');
  }
  const vocabSize = dims[dims.length - 1];
  const seqLen = dims.length >= 2 ? dims[dims.length - 2] : 1;
  if (!Number.isInteger(vocabSize) || vocabSize <= 0) {
    throw new Error(`Invalid logits vocabSize: ${vocabSize}`);
  }
  if (!Number.isInteger(rowIndex) || rowIndex < 0 || rowIndex >= seqLen) {
    throw new RangeError(`Logits rowIndex ${rowIndex} out of bounds [0, ${seqLen})`);
  }

  const data = logits.data;
  const start = rowIndex * vocabSize;
  const end = start + vocabSize;
  if (!data || data.length < end) {
    throw new RangeError(
      `Logits data length ${data?.length ?? 0} smaller than required slice [${start}, ${end})`
    );
  }

  const Float16Ctor = (
    globalThis as unknown as {
      Float16Array?: new (...args: never[]) => ArrayLike<number>;
    }
  ).Float16Array;

  const isBinary16Uint16 =
    logits.type === 'float16' &&
    !(typeof Float16Ctor === 'function' && data instanceof Float16Ctor);

  if (data instanceof Float32Array) {
    return data.slice(start, end);
  }

  const out = new Float32Array(vocabSize);
  if (isBinary16Uint16) {
    for (let i = 0; i < vocabSize; i++) {
      out[i] = float16ToFloat32(data[start + i]);
    }
  } else {
    for (let i = 0; i < vocabSize; i++) {
      out[i] = Number(data[start + i]);
    }
  }
  return out;
}

function logSumExpFloat32(row: Float32Array): number {
  let maxVal = -Infinity;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    if (Number.isFinite(v) && v > maxVal) {
      maxVal = v;
    }
  }
  if (!Number.isFinite(maxVal)) {
    return 0;
  }
  let sumExp = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    if (Number.isFinite(v)) {
      sumExp += Math.exp(v - maxVal);
    }
  }
  return maxVal + Math.log(sumExp || 1);
}

function logSoftmaxAtIndexFloat32(
  row: Float32Array,
  tokenId: number,
  precomputedLse?: number
): number {
  if (tokenId < 0 || tokenId >= row.length) {
    return -30;
  }
  const lse = precomputedLse ?? logSumExpFloat32(row);
  const val = row[tokenId];
  if (!Number.isFinite(val)) {
    return -30;
  }
  return val - lse;
}

export function softmaxScores(values: number[], temperature = 1.0): number[] {
  if (values.length === 0) return [];
  const t = Math.max(1e-4, temperature);
  const scaled = values.map((v) => v / t);
  let maxVal = -Infinity;
  for (const v of scaled) {
    if (v > maxVal) maxVal = v;
  }
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const total = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / total);
}

export function buildSharedContextPrefix(state: string): string {
  let pageSummary = '';
  let keywords = '';
  let recentCtx = '';
  for (const line of state.split(/\r?\n/)) {
    if (line.startsWith('Page(') && line.includes(':') && !pageSummary) {
      const val = line.slice(line.indexOf(':') + 1).trim();
      if (val && val !== '(none)') {
        pageSummary = val.slice(0, 140);
      }
    } else if (line.startsWith('Keywords:') && !keywords) {
      const val = line.slice('Keywords:'.length).trim();
      if (val) {
        keywords = val.slice(0, 220);
      }
    } else if (line.startsWith('Context:') && !recentCtx) {
      const val = line.slice('Context:'.length).trim();
      if (val) {
        recentCtx = val.slice(-340);
      }
    }
  }

  const headerLines: string[] = [];
  if (pageSummary) headerLines.push(`[页面: ${pageSummary}]`);
  if (keywords) headerLines.push(`[专有名词: ${keywords}]`);
  if (recentCtx) headerLines.push(`[上文: ${recentCtx}]`);

  if (headerLines.length > 0) {
    return `${headerLines.join('\n')}\n用户输入：`;
  }
  return '用户输入：';
}

const HALFWIDTH_SPACED_RIGHT_PUNCT = new Set([',', '.', '?', '!', ':', ';', ')']);

function joinWithNaturalSpace(
  left: string,
  mid: string,
  right: string,
  suffixHadSpace = false,
  prefixHadSpace = false
): string {
  let out = left;
  if (mid) {
    if (!out) {
      out = mid;
    } else {
      const prevCh = out[out.length - 1];
      const nxtCh = mid[0];
      if (/\s/.test(prevCh) || /\s/.test(nxtCh)) {
        out += mid;
      } else if (prefixHadSpace && (mid === '(' || mid === '[' || mid === '{')) {
        out += ` ${mid}`;
      } else {
        const prevAscii = ASCII_WORD_RE.test(prevCh);
        const nxtAscii = ASCII_WORD_RE.test(nxtCh);
        const prevZh = CJK_RE.test(prevCh);
        const nxtZh = CJK_RE.test(nxtCh);
        const needSpace =
          (prevAscii && nxtAscii) ||
          (prevAscii && nxtZh) ||
          (prevZh && nxtAscii);
        out += needSpace ? ` ${mid}` : mid;
      }
    }
  }
  if (right) {
    if (!out) {
      out = right;
    } else {
      const prevCh = out[out.length - 1];
      const nxtCh = right[0];
      if (/\s/.test(prevCh) || /\s/.test(nxtCh)) {
        out += right;
      } else if (suffixHadSpace && HALFWIDTH_SPACED_RIGHT_PUNCT.has(prevCh)) {
        out += ` ${right}`;
      } else {
        const prevAscii = ASCII_WORD_RE.test(prevCh);
        const nxtAscii = ASCII_WORD_RE.test(nxtCh);
        const prevZh = CJK_RE.test(prevCh);
        const nxtZh = CJK_RE.test(nxtCh);
        const needSpace =
          (prevAscii && nxtAscii) ||
          (prevAscii && nxtZh) ||
          (prevZh && nxtAscii);
        out += needSpace ? ` ${right}` : right;
      }
    }
  }
  return out;
}

export function longestCommonPrefix(sequences: ReadonlyArray<ReadonlyArray<number>>): number {
  if (sequences.length === 0) return 0;
  let commonLen = Infinity;
  for (const seq of sequences) {
    if (seq.length < commonLen) commonLen = seq.length;
  }
  let lcp = 0;
  while (lcp < commonLen) {
    const target = sequences[0][lcp];
    let allMatch = true;
    for (let i = 1; i < sequences.length; i++) {
      if (sequences[i][lcp] !== target) {
        allMatch = false;
        break;
      }
    }
    if (!allMatch) break;
    lcp++;
  }
  return lcp;
}

function isTensorLike(val: unknown): val is TensorLike {
  return Boolean(
    val &&
      typeof val === 'object' &&
      'dims' in val &&
      Array.isArray((val as TensorLike).dims)
  );
}

function disposeTensorSafe(tensor: unknown): void {
  if (isTensorLike(tensor) && typeof tensor.dispose === 'function') {
    try {
      tensor.dispose();
    } catch {
      // Ignore already-disposed tensors
    }
  }
}

async function resolveLogitsTensorSnapshot(logits: TensorLike): Promise<TensorLike> {
  if (typeof logits.getData === 'function') {
    const cpuData = await logits.getData();
    return {
      type: logits.type,
      dims: logits.dims,
      data: cpuData,
    };
  }
  if (logits.ort_tensor && typeof logits.ort_tensor.getData === 'function') {
    const cpuData = await logits.ort_tensor.getData();
    return {
      type: logits.type,
      dims: logits.dims,
      data: cpuData,
    };
  }
  return logits;
}

async function defaultImportTransformers(url: string): Promise<TransformersModuleLike> {
  // Use runtime Function wrapper so bundlers (esbuild/Vite) never attempt to bundle the remote CDN URL.
  const importer = new Function('u', 'return import(u)') as (
    u: string
  ) => Promise<TransformersModuleLike>;
  return importer(url);
}

/**
 * Pure client-side WebGPU OpenJev System One direct-readout engine using
 * `@huggingface/transformers` (`Qwen3-0.6B-ONNX-OPT` / `Qwen2.5-0.5B-Instruct`).
 *
 * Implements shared-prefix KV prefill + candidate tail scoring with zero
 * autoregressive text generation and deterministic GPU tensor disposal.
 */
export class WebGpuOpenJevEngine {
  private modelId: WebGpuModelId;
  private dtype: 'q4f16' | 'q4' = 'q4f16';
  private readonly nCtx: number;
  private readonly temperature: number;
  private readonly cdnUrl: string;
  private readonly moduleLoader: () => Promise<TransformersModuleLike>;
  private readonly defaultOnProgress?: (progress: WebGpuLoadProgress) => void;

  private transformersMod: TransformersModuleLike | null = null;
  private tokenizer: TokenizerLike | null = null;
  private model: CausalLmModelLike | null = null;
  private supportsNumLogitsToKeep = false;
  private loadingPromise: Promise<{ modelId: WebGpuModelId; dtype: 'q4f16' | 'q4' }> | null = null;
  private loadingKey: string | null = null;
  private loadGen = 0;
  private inferenceQueue: Promise<void> = Promise.resolve();
  private disposed = false;

  constructor(options: WebGpuOpenJevOptions = {}) {
    this.modelId = options.modelId ?? 'onnx-community/Qwen3-0.6B-ONNX-OPT';
    this.nCtx = options.nCtx ?? 1024;
    this.temperature = options.temperature ?? 1.0;
    this.cdnUrl = options.cdnUrl ?? TRANSFORMERS_CDN_URL;
    this.moduleLoader =
      options.moduleLoader ?? (() => defaultImportTransformers(this.cdnUrl));
    this.defaultOnProgress = options.onProgress;
  }

  isReady(): boolean {
    return !this.disposed && this.model !== null && this.tokenizer !== null;
  }

  getLoadedInfo(): { modelId: WebGpuModelId; dtype: 'q4f16' | 'q4' } | null {
    if (!this.isReady()) return null;
    return { modelId: this.modelId, dtype: this.dtype };
  }

  async load(options: {
    modelId?: WebGpuModelId;
    dtype?: 'q4f16' | 'q4';
    onProgress?: (progress: WebGpuLoadProgress) => void;
    navigatorOverride?: NavigatorLike | null;
  } = {}): Promise<{ modelId: WebGpuModelId; dtype: 'q4f16' | 'q4' }> {
    const targetModelId = options.modelId ?? this.modelId;
    const requestedKey = `${targetModelId}:${options.dtype ?? 'auto'}`;

    if (this.loadingPromise) {
      if (!this.disposed && this.loadingKey === requestedKey) {
        return this.loadingPromise;
      }
      // Supersede any stale in-flight load for a different model/dtype or after dispose().
      this.loadGen++;
      await this.loadingPromise.catch(() => undefined);
    }

    const loadGen = ++this.loadGen;
    this.loadingKey = requestedKey;
    this.disposed = false;
    const progressCb = options.onProgress ?? this.defaultOnProgress;

    const assertActiveLoad = (): void => {
      if (this.disposed || loadGen !== this.loadGen) {
        throw new WebGpuAbortError();
      }
    };

    const currentPromise = (async () => {
      const support = await probeWebGpuSupport(options.navigatorOverride);
      assertActiveLoad();
      if (!support.supported) {
        throw new Error(support.reason || '当前设备不支持 WebGPU');
      }

      const selectedDtype = options.dtype ?? support.recommendedDtype;
      if (
        this.isReady() &&
        this.modelId === targetModelId &&
        this.dtype === selectedDtype
      ) {
        return { modelId: this.modelId, dtype: this.dtype };
      }

      await this.enqueue(() => this.disposeModelOnly());
      assertActiveLoad();

      if (!this.transformersMod) {
        progressCb?.({
          status: 'import',
          loadedBytes: 0,
          totalBytes: 0,
          percent: 0,
        });
        const mod = await this.moduleLoader();
        assertActiveLoad();
        this.transformersMod = mod;
        if (this.transformersMod.env) {
          this.transformersMod.env.allowLocalModels = false;
          this.transformersMod.env.allowRemoteModels = true;
          this.transformersMod.env.useBrowserCache = true;
        }
      }

      const fileTotals = new Map<string, { loaded: number; total: number }>();
      const handleProgress = (raw: unknown): void => {
        if (this.disposed || loadGen !== this.loadGen) return;
        if (!progressCb || !raw || typeof raw !== 'object') return;
        const p = raw as {
          status?: string;
          file?: string;
          loaded?: number;
          total?: number;
          progress?: number;
        };
        const fileKey = p.file || 'model';
        if (typeof p.total === 'number' && p.total > 0) {
          const prev = fileTotals.get(fileKey);
          const loaded =
            typeof p.loaded === 'number'
              ? p.loaded
              : p.status === 'done'
                ? p.total
                : prev?.loaded ?? 0;
          fileTotals.set(fileKey, {
            loaded: Math.min(p.total, Math.max(prev?.loaded ?? 0, loaded)),
            total: p.total,
          });
        } else if (p.status === 'done' && fileTotals.has(fileKey)) {
          const entry = fileTotals.get(fileKey)!;
          entry.loaded = entry.total;
        }

        let loadedBytes = 0;
        let totalBytes = 0;
        for (const entry of fileTotals.values()) {
          loadedBytes += entry.loaded;
          totalBytes += entry.total;
        }
        const percent =
          totalBytes > 0
            ? Math.min(100, Math.round((loadedBytes / totalBytes) * 1000) / 10)
            : typeof p.progress === 'number'
              ? Math.min(100, Math.round(p.progress * 10) / 10)
              : 0;

        progressCb({
          status: p.status || 'progress',
          file: p.file,
          loadedBytes,
          totalBytes,
          percent,
        });
      };

      const tokenizer = await this.transformersMod.AutoTokenizer.from_pretrained(
        targetModelId,
        { progress_callback: handleProgress }
      );
      assertActiveLoad();

      const model = await this.transformersMod.AutoModelForCausalLM.from_pretrained(
        targetModelId,
        {
          device: 'webgpu',
          dtype: selectedDtype,
          progress_callback: handleProgress,
        }
      );
      if (this.disposed || loadGen !== this.loadGen) {
        if (model && typeof model.dispose === 'function') {
          try {
            await model.dispose();
          } catch {
            // Ignore disposal errors on superseded/disposed model
          }
        }
        throw new WebGpuAbortError();
      }

      this.tokenizer = tokenizer;
      this.model = model;
      this.modelId = targetModelId;
      this.dtype = selectedDtype;
      this.supportsNumLogitsToKeep = Boolean(
        model.sessions?.model?.inputNames?.includes('num_logits_to_keep')
      );

      progressCb?.({
        status: 'ready',
        loadedBytes: 0,
        totalBytes: 0,
        percent: 100,
      });

      return { modelId: this.modelId, dtype: this.dtype };
    })();

    this.loadingPromise = currentPromise;
    try {
      return await currentPromise;
    } finally {
      if (this.loadingPromise === currentPromise) {
        this.loadingPromise = null;
        this.loadingKey = null;
      }
    }
  }

  private async disposeModelOnly(): Promise<void> {
    const prevModel = this.model;
    this.model = null;
    this.tokenizer = null;
    this.supportsNumLogitsToKeep = false;
    if (prevModel && typeof prevModel.dispose === 'function') {
      try {
        await prevModel.dispose();
      } catch {
        // Ignore model session disposal errors
      }
    }
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    this.loadGen++;
    await this.enqueue(async () => {
      await this.disposeModelOnly();
    });
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.inferenceQueue.then(fn, fn);
    this.inferenceQueue = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }

  private makeTensor(
    type: string,
    data: BigInt64Array,
    dims: number[]
  ): TensorLike {
    const Ctor = this.transformersMod?.Tensor;
    if (typeof Ctor === 'function') {
      return new Ctor(type, data, dims);
    }
    return { type, data: data as unknown as ArrayLike<number>, dims };
  }

  private makeInputIdsTensor(tokens: number[]): TensorLike {
    const arr = new BigInt64Array(tokens.length);
    for (let i = 0; i < tokens.length; i++) {
      arr[i] = BigInt(tokens[i]);
    }
    return this.makeTensor('int64', arr, [1, tokens.length]);
  }

  private makeOnesMaskTensor(len: number): TensorLike {
    const arr = new BigInt64Array(len);
    arr.fill(1n);
    return this.makeTensor('int64', arr, [1, len]);
  }

  private makeScalarInt64Tensor(val: bigint): TensorLike {
    return this.makeTensor('int64', BigInt64Array.from([val]), []);
  }

  private encodeIds(text: string): number[] {
    if (!this.tokenizer) {
      throw new Error('Tokenizer is not loaded');
    }
    const ids = this.tokenizer.encode(text, { add_special_tokens: false });
    return Array.from(ids, Number);
  }

  private prepareLogprobCandidates(
    state: string,
    options: string[],
    q: OpenJevChoiceQuestion
  ): { tokenizedOpts: number[][]; lcp: number } {
    const rawPrefix = q.prefix ?? '';
    const rawSuffix = q.suffix ?? '';
    const prefixHadSpace = rawPrefix.length > 0 && /\s/.test(rawPrefix[rawPrefix.length - 1]);
    const suffixHadSpace = rawSuffix.length > 0 && /\s/.test(rawSuffix[0]);
    const prefix = rawPrefix.trimEnd();
    const suffix = rawSuffix.trimStart();
    const basePrefixText = buildSharedContextPrefix(state);
    const maxTokens = Math.max(128, this.nCtx - 8);

    const tokenizeAll = (prefixHeader: string): number[][] =>
      options.map((opt) => {
        const sentence = joinWithNaturalSpace(
          prefix,
          opt,
          suffix,
          suffixHadSpace,
          prefixHadSpace
        );
        return this.encodeIds(`${prefixHeader}${sentence}`);
      });

    let tokenizedOpts = tokenizeAll(basePrefixText);
    let maxLen = Math.max(...tokenizedOpts.map((t) => t.length));
    if (maxLen > maxTokens) {
      tokenizedOpts = tokenizeAll('用户输入：');
      maxLen = Math.max(...tokenizedOpts.map((t) => t.length));
    }
    if (maxLen > maxTokens) {
      const excess = maxLen - maxTokens;
      const rawLcpBeforeTrim = longestCommonPrefix(tokenizedOpts);
      if (rawLcpBeforeTrim > excess) {
        tokenizedOpts = tokenizedOpts.map((t) => t.slice(excess));
      } else {
        tokenizedOpts = tokenizedOpts.map((t) => t.slice(-maxTokens));
      }
    }

    const rawLcp = longestCommonPrefix(tokenizedOpts);
    const minLen = Math.min(...tokenizedOpts.map((t) => t.length));
    // Clamp lcp so EVERY candidate has >= 1 tail token (e.g. when one option is a prefix of another).
    const lcp = Math.min(rawLcp, Math.max(0, minLen - 1));
    return { tokenizedOpts, lcp };
  }

  private formatChoiceResult(
    options: string[],
    rawScores: number[],
    temperature: number
  ): OpenJevChoiceAnswer {
    const probs = softmaxScores(rawScores, temperature);
    let bestIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestIdx]) {
        bestIdx = i;
      }
    }
    const probabilities: Record<string, number> = {};
    for (let i = 0; i < options.length; i++) {
      probabilities[options[i]] = Math.round(probs[i] * 10000) / 10000;
    }
    return {
      type: 'choice',
      answer: options[bestIdx],
      confidence: Math.round(probs[bestIdx] * 10000) / 10000,
      probabilities,
    };
  }

  private extractPrefixPkv(prefixOut: ModelOutputLike): Record<string, TensorLike> {
    const prefixPkv: Record<string, TensorLike> = {};
    let remappedCount = 0;

    for (const [key, val] of Object.entries(prefixOut)) {
      if (key === 'logits' || key === 'past_key_values') continue;
      if (key.startsWith('present.')) {
        const mappedKey = `past_key_values.${key.slice('present.'.length)}`;
        if (isTensorLike(val)) {
          prefixPkv[mappedKey] = val;
          remappedCount++;
        }
      } else if (isTensorLike(val)) {
        // Dispose any unrelated auxiliary tensors returned by the model
        disposeTensorSafe(val);
      }
    }

    if (remappedCount === 0 && prefixOut.past_key_values) {
      for (const [key, val] of Object.entries(prefixOut.past_key_values)) {
        if (isTensorLike(val)) {
          prefixPkv[key] = val;
        }
      }
    }

    return prefixPkv;
  }

  private disposeModelOutputs(
    out: ModelOutputLike | null | undefined,
    preserveSet?: Set<unknown>
  ): void {
    if (!out) return;
    if (!preserveSet?.has(out.logits)) {
      disposeTensorSafe(out.logits);
    }
    for (const [key, val] of Object.entries(out)) {
      if (key === 'logits') continue;
      if (key === 'past_key_values' && val && typeof val === 'object') {
        for (const pkvVal of Object.values(val as Record<string, unknown>)) {
          if (!preserveSet?.has(pkvVal)) {
            disposeTensorSafe(pkvVal);
          }
        }
        continue;
      }
      if (!preserveSet?.has(val)) {
        disposeTensorSafe(val);
      }
    }
  }

  private async scoreCandidateWithoutPrefix(
    toks: number[],
    signal?: AbortSignal
  ): Promise<number> {
    if (signal?.aborted) throw new WebGpuAbortError();
    if (!this.model) throw new Error('Model is not loaded');
    if (toks.length <= 1) return 0;

    const feedTokens = toks.slice(0, -1);
    const out = await this.model({
      input_ids: this.makeInputIdsTensor(feedTokens),
      attention_mask: this.makeOnesMaskTensor(feedTokens.length),
    });

    try {
      const logitsSnap = await resolveLogitsTensorSnapshot(out.logits);
      const seqLen = logitsSnap.dims.length >= 2 ? logitsSnap.dims[logitsSnap.dims.length - 2] : 1;
      const rowsToScore = Math.min(feedTokens.length, seqLen);
      let sumLp = 0;
      for (let r = 0; r < rowsToScore; r++) {
        const row = extractLogitsRowFloat32(logitsSnap, r);
        sumLp += logSoftmaxAtIndexFloat32(row, toks[r + 1]);
      }
      return sumLp;
    } finally {
      this.disposeModelOutputs(out);
    }
  }

  private async scoreChoiceLogprobUnlocked(
    state: string,
    q: OpenJevChoiceQuestion,
    temperature: number,
    signal?: AbortSignal
  ): Promise<OpenJevChoiceAnswer> {
    if (signal?.aborted) throw new WebGpuAbortError();
    if (!this.model || !this.tokenizer) {
      throw new Error('WebGPU model is not loaded');
    }

    const options = Array.from(q.options);
    if (options.length === 1) {
      return {
        type: 'choice',
        answer: options[0],
        confidence: 1.0,
        probabilities: { [options[0]]: 1.0 },
      };
    }

    const { tokenizedOpts, lcp } = this.prepareLogprobCandidates(state, options, q);

    if (lcp === 0) {
      const rawScores: number[] = [];
      for (const toks of tokenizedOpts) {
        if (signal?.aborted) throw new WebGpuAbortError();
        rawScores.push(await this.scoreCandidateWithoutPrefix(toks, signal));
      }
      return this.formatChoiceResult(options, rawScores, temperature);
    }

    const sharedPrefix = tokenizedOpts[0].slice(0, lcp);
    const prefillInputs: Record<string, unknown> = {
      input_ids: this.makeInputIdsTensor(sharedPrefix),
      attention_mask: this.makeOnesMaskTensor(lcp),
    };
    if (this.supportsNumLogitsToKeep) {
      prefillInputs.num_logits_to_keep = this.makeScalarInt64Tensor(1n);
    }

    const prefixOut = await this.model(prefillInputs);
    let prefixLastRow: Float32Array;
    let prefixLse: number;
    let prefixPkv: Record<string, TensorLike> = {};

    try {
      const prefixLogitsSnap = await resolveLogitsTensorSnapshot(prefixOut.logits);
      const seqLen =
        prefixLogitsSnap.dims.length >= 2
          ? prefixLogitsSnap.dims[prefixLogitsSnap.dims.length - 2]
          : 1;
      const lastRowIdx = Math.max(0, seqLen - 1);
      prefixLastRow = extractLogitsRowFloat32(prefixLogitsSnap, lastRowIdx);
      prefixLse = logSumExpFloat32(prefixLastRow);
      disposeTensorSafe(prefixOut.logits);
      prefixPkv = this.extractPrefixPkv(prefixOut);
    } catch (err) {
      this.disposeModelOutputs(prefixOut);
      throw err;
    }

    const prefixTensorSet = new Set<unknown>(Object.values(prefixPkv));

    try {
      const rawScores: number[] = [];
      for (const toks of tokenizedOpts) {
        if (signal?.aborted) throw new WebGpuAbortError();

        const tail = toks.slice(lcp);
        const firstLp = logSoftmaxAtIndexFloat32(prefixLastRow, tail[0], prefixLse);

        if (tail.length <= 1) {
          rawScores.push(firstLp);
          continue;
        }

        const m = tail.length - 1;
        const tailFeed = tail.slice(0, m);
        // Intentionally omit `num_logits_to_keep` so ONNX returns all `m` logit rows
        const tailOut = await this.model({
          input_ids: this.makeInputIdsTensor(tailFeed),
          attention_mask: this.makeOnesMaskTensor(lcp + m),
          past_key_values: prefixPkv,
        });

        try {
          const tailLogitsSnap = await resolveLogitsTensorSnapshot(tailOut.logits);
          const availRows =
            tailLogitsSnap.dims.length >= 2
              ? tailLogitsSnap.dims[tailLogitsSnap.dims.length - 2]
              : 1;
          const scoreRows = Math.min(m, availRows);
          let tailSum = 0;
          for (let r = 0; r < scoreRows; r++) {
            const row = extractLogitsRowFloat32(tailLogitsSnap, r);
            tailSum += logSoftmaxAtIndexFloat32(row, tail[r + 1]);
          }
          rawScores.push(firstLp + tailSum);
        } finally {
          this.disposeModelOutputs(tailOut, prefixTensorSet);
        }
      }

      return this.formatChoiceResult(options, rawScores, temperature);
    } finally {
      for (const tensor of Object.values(prefixPkv)) {
        disposeTensorSafe(tensor);
      }
    }
  }

  async evaluate(
    req: OpenJevSystemOneRequest & { temperature?: number },
    signal?: AbortSignal
  ): Promise<{
    model: string;
    mode: 'logprob';
    latency_ms: number;
    answers: Record<string, OpenJevChoiceAnswer>;
    aborted?: boolean;
  }> {
    return this.enqueue(async () => {
      const t0 = performance.now();
      const temp = req.temperature ?? this.temperature;
      const answers: Record<string, OpenJevChoiceAnswer> = {};

      if (this.disposed || signal?.aborted || !this.isReady()) {
        return {
          model: this.modelId,
          mode: 'logprob',
          latency_ms: 0,
          answers,
          ...(signal?.aborted ? { aborted: true } : {}),
        };
      }

      try {
        for (const [qid, q] of Object.entries(req.questions)) {
          if (signal?.aborted) {
            return {
              model: this.modelId,
              mode: 'logprob',
              latency_ms: Math.round((performance.now() - t0) * 10) / 10,
              answers,
              aborted: true,
            };
          }
          if (q.type === 'choice' && q.options.length > 0) {
            answers[qid] = await this.scoreChoiceLogprobUnlocked(req.state, q, temp, signal);
          }
        }
      } catch (err) {
        if (isAbortError(err) || signal?.aborted) {
          return {
            model: this.modelId,
            mode: 'logprob',
            latency_ms: Math.round((performance.now() - t0) * 10) / 10,
            answers,
            aborted: true,
          };
        }
        throw err;
      }

      return {
        model: this.modelId,
        mode: 'logprob',
        latency_ms: Math.round((performance.now() - t0) * 10) / 10,
        answers,
      };
    });
  }

  async rescore(req: RescoreRequest, signal?: AbortSignal): Promise<RescoreResponse> {
    const start = performance.now();
    const elapsed = () => Math.max(0, Math.round(performance.now() - start));

    if (signal?.aborted) {
      return {
        requestId: req.requestId,
        backendUsed: 'openjev',
        latencyMs: 0,
        patches: [],
        aborted: true,
      };
    }

    if (!this.isReady()) {
      throw new Error('WebGPU OpenJev engine is not loaded');
    }

    const modelName = this.modelId;
    const minConfidence =
      typeof req.settings?.openjevMinConfidence === 'number'
        ? req.settings.openjevMinConfidence
        : DEFAULT_SETTINGS.openjevMinConfidence;

    const hasSpans = !req.skipSpanResegment && Boolean(req.spanCandidates?.length);
    if (!hasSpans && getOpenJevTargetSlots(req, true).length === 0) {
      return {
        requestId: req.requestId,
        backendUsed: 'openjev',
        latencyMs: elapsed(),
        patches: [],
      };
    }

    // Pass 1: Cross-boundary N-Best Chinese lattice re-segmentation
    if (hasSpans) {
      const spanPayload = buildOpenJevSpanRequest(req, modelName);
      if (spanPayload) {
        const spanResult = await this.evaluate(spanPayload, signal);
        if (spanResult.aborted || signal?.aborted) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: elapsed(),
            patches: [],
            aborted: true,
          };
        }

        const spanPatches = parseOpenJevSpanResponse(spanResult, req, minConfidence);
        if (spanPatches && spanPatches.length > 0) {
          const applied = applySpanPatchesToRequest(req, spanPatches);
          if (applied) {
            if (!applied.hasUnenrichedReplacement) {
              const pass2Payload = buildOpenJevRequest(applied.nextReq, modelName, true);
              if (pass2Payload) {
                const pass2Result = await this.evaluate(pass2Payload, signal);
                if (pass2Result.aborted || signal?.aborted) {
                  return {
                    requestId: req.requestId,
                    backendUsed: 'openjev',
                    latencyMs: elapsed(),
                    patches: [],
                    aborted: true,
                  };
                }
                const confirmations: RescoreConfirmation[] = [];
                const pass2Patches = parseOpenJevResponse(
                  pass2Result,
                  applied.nextReq,
                  minConfidence,
                  confirmations
                );
                if (pass2Patches !== null) {
                  return {
                    requestId: req.requestId,
                    backendUsed: 'openjev',
                    latencyMs: elapsed(),
                    patches: pass2Patches,
                    spanPatches: applied.appliedSpans,
                    ...(confirmations.length > 0 ? { confirmations } : {}),
                    pass2Chained: true,
                  };
                }
              }
              return {
                requestId: req.requestId,
                backendUsed: 'openjev',
                latencyMs: elapsed(),
                patches: [],
                spanPatches: applied.appliedSpans,
                pass2Chained: applied.hasRichAlternatives,
              };
            }
            return {
              requestId: req.requestId,
              backendUsed: 'openjev',
              latencyMs: elapsed(),
              patches: [],
              spanPatches: applied.appliedSpans,
              pass2Chained: false,
            };
          }
        }
      }
    }

    // Pass 2: per-slot homophone / bilingual disambiguation
    const pass2Payload = buildOpenJevRequest(req, modelName, true);
    if (!pass2Payload) {
      return {
        requestId: req.requestId,
        backendUsed: 'openjev',
        latencyMs: elapsed(),
        patches: [],
      };
    }

    const pass2Result = await this.evaluate(pass2Payload, signal);
    if (pass2Result.aborted || signal?.aborted) {
      return {
        requestId: req.requestId,
        backendUsed: 'openjev',
        latencyMs: elapsed(),
        patches: [],
        aborted: true,
      };
    }

    const confirmations: RescoreConfirmation[] = [];
    const patches = parseOpenJevResponse(pass2Result, req, minConfidence, confirmations);
    return {
      requestId: req.requestId,
      backendUsed: 'openjev',
      latencyMs: elapsed(),
      patches: patches ?? [],
      ...(confirmations.length > 0 ? { confirmations } : {}),
    };
  }
}

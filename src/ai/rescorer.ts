import { DEFAULT_SETTINGS, isBilingualHomographRaw } from '../shared/constants';
import type {
  AIBackendUsed,
  BackendHealthStatus,
  InputSchemeId,
  RescoreConfirmation,
  RescorePatch,
  RescoreRequest,
  RescoreResponse,
  RescoreSpanCandidate,
  RescoreSpanPatch,
} from '../shared/types';
import { rescoreHeuristically } from './heuristic-rescorer';
import {
  MAX_OPENJEV_WIRE_SLOT_OPTIONS,
  applyPatchesToRequestInMemory,
  applySpanPatchesToRequest,
  buildOpenJevJointPairRequest,
  buildOpenJevRequestForSlots,
  buildOpenJevSpanRequest,
  capWireScoringOptions,
  cleanOptionsForSlot,
  getOpenJevTargetSlotBatches,
  getOpenJevTargetSlots,
  getSlotBoundaryAsciiGlue,
  mergeCandidateProbs,
  parseOpenJevJointPairResponse,
  parseOpenJevResponseDetailed,
  parseOpenJevSpanResponse,
  type OpenJevSlotTelemetry,
} from './openjev';
import {
  buildRescorePrompt,
  extractJsonFromModelOutput,
  hasAmbiguousSegments,
  parseAndValidatePatches,
} from './prompt';

const DEFAULT_CHROME_TIMEOUT_MS = 1800;
const DEFAULT_OPENJEV_TIMEOUT_MS = 15000;
const DEFAULT_OLLAMA_TIMEOUT_MS = 1200;
const DEFAULT_HEALTH_TIMEOUT_MS = 2000;
const DEFAULT_OLLAMA_COOLDOWN_MS = 30_000;
const DEFAULT_OPENJEV_COOLDOWN_MS = 5_000;
const OPENJEV_CASCADE_REFRESH_CONFIDENCE = 0.85;
const MAX_OPENJEV_CASCADE_REFRESH_SPANS = 2;
const MAX_OPENJEV_QUEUE_SIZE = 24;
const OPENJEV_CONSECUTIVE_TIMEOUT_THRESHOLD = 3;

interface ChromeLanguageModelSession {
  prompt: (input: string, options?: { signal?: AbortSignal }) => Promise<string>;
  clone?: (options?: { signal?: AbortSignal }) => Promise<ChromeLanguageModelSession>;
  destroy?: () => void;
}

interface ChromeLanguageModelAPI {
  availability?: (options?: Record<string, unknown>) => Promise<string>;
  capabilities?: () => Promise<{ available?: string }>;
  create: (options?: Record<string, unknown>) => Promise<ChromeLanguageModelSession>;
}

const CHROME_LM_OPTIONS: Record<string, unknown> = {
  expectedOutputs: [{ type: 'text', languages: ['en'] }],
};

export interface SemanticRescorerOptions {
  chromeTimeoutMs?: number;
  openjevTimeoutMs?: number;
  openjevCooldownMs?: number;
  ollamaTimeoutMs?: number;
  ollamaCooldownMs?: number;
}

/** Shared negative-cache maps: normalized base URL -> cooldown expiry timestamp (ms). */
const ollamaNegativeCache = new Map<string, number>();
const openjevNegativeCache = new Map<string, number>();
const openjevConsecutiveTimeouts = new Map<string, number>();

export function clearOllamaHealthCache(): void {
  ollamaNegativeCache.clear();
  openjevNegativeCache.clear();
  openjevConsecutiveTimeouts.clear();
}

export function clearOpenJevHealthCache(): void {
  openjevNegativeCache.clear();
  openjevConsecutiveTimeouts.clear();
}

function normalizeBaseUrl(url?: string, fallback: string = DEFAULT_SETTINGS.ollamaUrl): string {
  const raw = (url || fallback).trim();
  return raw.replace(/\/+$/, '');
}

function isOllamaInCooldown(baseUrl: string): boolean {
  const until = ollamaNegativeCache.get(baseUrl);
  if (until === undefined) return false;
  if (Date.now() < until) return true;
  ollamaNegativeCache.delete(baseUrl);
  return false;
}

function markOllamaOffline(baseUrl: string, cooldownMs: number): void {
  ollamaNegativeCache.set(baseUrl, Date.now() + cooldownMs);
}

function markOllamaOnline(baseUrl: string): void {
  ollamaNegativeCache.delete(baseUrl);
}

function isOpenJevInCooldown(baseUrl: string): boolean {
  const until = openjevNegativeCache.get(baseUrl);
  if (until === undefined) return false;
  if (Date.now() < until) return true;
  openjevNegativeCache.delete(baseUrl);
  return false;
}

function markOpenJevOffline(baseUrl: string, cooldownMs: number): void {
  openjevNegativeCache.set(baseUrl, Date.now() + cooldownMs);
}

function markOpenJevOnline(baseUrl: string): void {
  openjevNegativeCache.delete(baseUrl);
  openjevConsecutiveTimeouts.delete(baseUrl);
}

function isTimeoutError(err: unknown): boolean {
  return (
    err instanceof Error &&
    (/^Timeout after \d+ms$/.test(err.message) || err.name === 'TimeoutError')
  );
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === 'AbortError';
}

function getChromeLanguageModel(): ChromeLanguageModelAPI | null {
  const g = globalThis as Record<string, unknown>;
  const direct = g.LanguageModel as ChromeLanguageModelAPI | undefined;
  if (direct && typeof direct.create === 'function') return direct;

  // Fallback for Chrome builds exposing `self.ai.languageModel` / `window.ai.languageModel`
  const aiNs =
    (g.ai as { languageModel?: ChromeLanguageModelAPI } | undefined) ??
    (typeof window !== 'undefined'
      ? ((window as unknown as { ai?: { languageModel?: ChromeLanguageModelAPI } }).ai ?? undefined)
      : undefined);
  if (aiNs?.languageModel && typeof aiNs.languageModel.create === 'function') {
    return aiNs.languageModel;
  }
  return null;
}

/**
 * Zero-network capability probe for Chrome Built-in AI (`LanguageModel` / `window.ai`).
 * Performs no `fetch()` calls so static web demos never trigger local-network prompts.
 */
export async function probeChromeBuiltinAvailability(): Promise<{
  available: boolean;
  detail: string;
}> {
  const lm = getChromeLanguageModel();
  if (!lm) {
    return {
      available: false,
      detail: 'Chrome LanguageModel API unavailable',
    };
  }

  try {
    if (typeof lm.availability === 'function') {
      const status = await lm.availability(CHROME_LM_OPTIONS);
      if (status === 'available' || status === 'readily') {
        return { available: true, detail: `Chrome Built-in ready (${status})` };
      }
      return {
        available: false,
        detail: `Chrome Built-in status: ${status}`,
      };
    }

    if (typeof lm.capabilities === 'function') {
      const caps = await lm.capabilities();
      const avail = caps?.available;
      if (avail === 'readily' || avail === 'available') {
        return { available: true, detail: `Chrome Built-in ready (${avail})` };
      }
      return {
        available: false,
        detail: `Chrome Built-in status: ${avail ?? 'unavailable'}`,
      };
    }

    return { available: true, detail: 'Chrome LanguageModel API present' };
  } catch (err) {
    return {
      available: false,
      detail: err instanceof Error ? err.message : 'Chrome LanguageModel probe failed',
    };
  }
}

/**
 * Read-only health check for a custom/local OpenJev server (`GET /health`).
 * Never blacklists live `rescore()` requests on failure.
 */
export async function probeOpenJevHealth(
  openjevUrl: string = DEFAULT_SETTINGS.openjevUrl
): Promise<{ reachable: boolean; detail: string }> {
  const baseOpenJevUrl = normalizeBaseUrl(openjevUrl, DEFAULT_SETTINGS.openjevUrl);
  if (typeof fetch !== 'function') {
    return { reachable: false, detail: 'fetch unavailable' };
  }
  const controller = new AbortController();
  try {
    const res = await withTimeout(
      fetch(`${baseOpenJevUrl}/health`, {
        method: 'GET',
        signal: controller.signal,
      }),
      DEFAULT_HEALTH_TIMEOUT_MS,
      controller
    );
    if (!res.ok) {
      return { reachable: false, detail: `HTTP ${res.status}` };
    }
    const data = (await res.json()) as {
      status?: string;
      service?: string;
      model?: string;
      mode?: string;
      ready?: boolean;
    };
    const isOpenJev =
      data?.service === 'openjev' ||
      data?.status === 'ok' ||
      data?.ready === true;
    if (!isOpenJev) {
      return { reachable: false, detail: 'Not an OpenJev endpoint' };
    }
    markOpenJevOnline(baseOpenJevUrl);
    const modelLabel = data.model ? `${data.model}` : 'ready';
    const modeLabel = data.mode ? ` · ${data.mode}` : '';
    return { reachable: true, detail: `OpenJev ready (${modelLabel}${modeLabel})` };
  } catch (err) {
    return {
      reachable: false,
      detail: err instanceof Error ? err.message : 'Unreachable',
    };
  }
}

function withTimeout<T>(
  promise: Promise<T>,
  timeoutMs: number,
  controller?: AbortController
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      controller?.abort();
      reject(new Error(`Timeout after ${timeoutMs}ms`));
    }, timeoutMs);

    promise.then(
      (val) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve(val);
      },
      (err) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

function isValidModelJson(raw: string): boolean {
  const parsed = extractJsonFromModelOutput(raw);
  return parsed !== undefined && parsed !== null && typeof parsed === 'object';
}

function doesModelMatch(installedName: string, targetModel: string): boolean {
  const a = installedName.toLowerCase();
  const b = targetModel.toLowerCase();
  if (a === b) return true;
  const aBase = a.split(':')[0];
  const bBase = b.split(':')[0];
  if (!b.includes(':') && aBase === bBase) return true;
  return a.startsWith(b);
}

/**
 * Probe Chrome Built-in Gemini Nano (`LanguageModel`), local OpenJev System One server,
 * and local Ollama server health. The read-only OpenJev probe never blacklists live `rescore()`.
 */
export async function checkBackendHealth(
  ollamaUrl: string = DEFAULT_SETTINGS.ollamaUrl,
  ollamaModel: string = DEFAULT_SETTINGS.ollamaModel,
  openjevUrl: string = DEFAULT_SETTINGS.openjevUrl
): Promise<BackendHealthStatus> {
  const baseOllamaUrl = normalizeBaseUrl(ollamaUrl, DEFAULT_SETTINGS.ollamaUrl);

  const [chromeProbe, openjevProbe, ollamaProbe] = await Promise.all([
    probeChromeBuiltinAvailability(),
    probeOpenJevHealth(openjevUrl),
    (async (): Promise<{ reachable: boolean; detail: string }> => {
      if (typeof fetch !== 'function') {
        return { reachable: false, detail: 'fetch unavailable' };
      }
      const controller = new AbortController();
      try {
        const res = await withTimeout(
          fetch(`${baseOllamaUrl}/api/tags`, {
            method: 'GET',
            signal: controller.signal,
          }),
          DEFAULT_HEALTH_TIMEOUT_MS,
          controller
        );
        if (!res.ok) {
          markOllamaOffline(baseOllamaUrl, DEFAULT_OLLAMA_COOLDOWN_MS);
          return { reachable: false, detail: `HTTP ${res.status}` };
        }
        const data = (await res.json()) as {
          models?: Array<{ name?: string; model?: string }>;
        };
        markOllamaOnline(baseOllamaUrl);
        const models = data?.models ?? [];
        const hasModel = models.some((m) =>
          doesModelMatch(m.name || m.model || '', ollamaModel)
        );
        if (hasModel) {
          return { reachable: true, detail: `Reachable (${ollamaModel} ready)` };
        }
        if (models.length > 0) {
          return {
            reachable: true,
            detail: `Reachable (${ollamaModel} not pulled)`,
          };
        }
        return { reachable: true, detail: 'Reachable (no models installed)' };
      } catch (err) {
        markOllamaOffline(baseOllamaUrl, DEFAULT_OLLAMA_COOLDOWN_MS);
        return {
          reachable: false,
          detail: err instanceof Error ? err.message : 'Unreachable',
        };
      }
    })(),
  ]);

  let activePreferred: AIBackendUsed = 'heuristic';
  if (openjevProbe.reachable) {
    activePreferred = 'openjev';
  } else if (chromeProbe.available) {
    activePreferred = 'chrome-builtin';
  } else if (ollamaProbe.reachable) {
    activePreferred = 'ollama';
  }

  return {
    chromeBuiltinAvailable: chromeProbe.available,
    chromeBuiltinDetail: chromeProbe.detail,
    openjevReachable: openjevProbe.reachable,
    openjevDetail: openjevProbe.detail,
    ollamaReachable: ollamaProbe.reachable,
    ollamaDetail: ollamaProbe.detail,
    activePreferred,
  };
}

/**
 * Layer 2 Unified Semantic Rescorer with pluggable local backends:
 * - `chrome-builtin` (Chrome LanguageModel / Gemini Nano with stateless `clone()` reuse)
 * - `openjev` (local OpenJev System One direct-readout `/v1/systemone` with calibrated confidence)
 * - `ollama` (local Ollama `/api/generate`)
 * - `heuristic` (zero-dependency instant bidirectional rules)
 */
type OpenJevRunResult =
  | {
      aborted?: false;
      patches: RescorePatch[];
      spanPatches: RescoreSpanPatch[];
      confirmations: RescoreConfirmation[];
      slotProbabilities?: Record<string, Record<string, number>>;
      pass2Chained?: boolean;
      stabilized?: boolean;
      iterationsRun?: number;
      jointPairsEvaluated?: number;
    }
  | { aborted: true }
  | null;

function buildOpenJevRescoreResponse(
  requestId: string,
  latencyMs: number,
  openjevRes: Exclude<OpenJevRunResult, { aborted: true } | null>
): RescoreResponse {
  return {
    requestId,
    backendUsed: 'openjev',
    latencyMs,
    patches: openjevRes.patches,
    ...(openjevRes.spanPatches.length > 0 ? { spanPatches: openjevRes.spanPatches } : {}),
    ...(openjevRes.confirmations.length > 0 ? { confirmations: openjevRes.confirmations } : {}),
    ...(openjevRes.slotProbabilities ? { slotProbabilities: openjevRes.slotProbabilities } : {}),
    ...(openjevRes.pass2Chained !== undefined ? { pass2Chained: openjevRes.pass2Chained } : {}),
    ...(openjevRes.stabilized ? { stabilized: true } : {}),
    ...(openjevRes.iterationsRun !== undefined ? { iterationsRun: openjevRes.iterationsRun } : {}),
    ...(openjevRes.jointPairsEvaluated !== undefined
      ? { jointPairsEvaluated: openjevRes.jointPairsEvaluated }
      : {}),
  };
}

interface QueuedOpenJevJob {
  queueKey: string;
  req: RescoreRequest;
  bypassCooldown: boolean;
  broadenToMultiAlt: boolean;
  externalSignal?: AbortSignal;
  abortCleanup?: () => void;
  resolve: (result: OpenJevRunResult) => void;
}

export class SemanticRescorer {
  private readonly chromeTimeoutMs: number;
  private readonly openjevTimeoutMs: number;
  private readonly openjevCooldownMs: number;
  private readonly ollamaTimeoutMs: number;
  private readonly ollamaCooldownMs: number;
  private chromeSession: ChromeLanguageModelSession | null = null;
  private chromeSessionApi: ChromeLanguageModelAPI | null = null;
  private readonly openJevQueue: QueuedOpenJevJob[] = [];
  private openJevInFlight = false;
  private readonly activeOpenJevJobs = new Map<AbortController, string>();
  private disposed = false;

  constructor(options: SemanticRescorerOptions = {}) {
    this.chromeTimeoutMs = options.chromeTimeoutMs ?? DEFAULT_CHROME_TIMEOUT_MS;
    this.openjevTimeoutMs = options.openjevTimeoutMs ?? DEFAULT_OPENJEV_TIMEOUT_MS;
    this.openjevCooldownMs = options.openjevCooldownMs ?? DEFAULT_OPENJEV_COOLDOWN_MS;
    this.ollamaTimeoutMs = options.ollamaTimeoutMs ?? DEFAULT_OLLAMA_TIMEOUT_MS;
    this.ollamaCooldownMs = options.ollamaCooldownMs ?? DEFAULT_OLLAMA_COOLDOWN_MS;
  }

  resetNegativeCache(): void {
    clearOllamaHealthCache();
    clearOpenJevHealthCache();
  }

  private cancelOpenJevMatching(predicate: (key: string) => boolean, abortInFlight = true): void {
    for (let i = this.openJevQueue.length - 1; i >= 0; i--) {
      if (predicate(this.openJevQueue[i].queueKey)) {
        const dropped = this.openJevQueue.splice(i, 1)[0];
        dropped.abortCleanup?.();
        dropped.resolve({ aborted: true });
      }
    }
    if (abortInFlight) {
      for (const [ctrl, key] of Array.from(this.activeOpenJevJobs.entries())) {
        if (predicate(key)) {
          this.activeOpenJevJobs.delete(ctrl);
          ctrl.abort();
        }
      }
    }
  }

  cancelQueuedOpenJev(abortInFlight = false): void {
    this.cancelOpenJevMatching(() => true, abortInFlight);
  }

  cancelOpenJevByKey(queueKey: string): void {
    if (!queueKey) return;
    this.cancelOpenJevMatching((key) => key === queueKey, true);
  }

  cancelOpenJevByPrefix(prefix: string): void {
    if (!prefix) return;
    this.cancelOpenJevMatching((key) => key.startsWith(prefix), true);
  }

  private disposeChromeSession(): void {
    if (this.chromeSession) {
      try {
        this.chromeSession.destroy?.();
      } catch {
        // ignore cleanup error
      }
      this.chromeSession = null;
      this.chromeSessionApi = null;
    }
  }

  dispose(): void {
    this.disposed = true;
    this.cancelQueuedOpenJev(true);
    this.disposeChromeSession();
  }

  private async runChromeBuiltin(
    prompt: string,
    req: RescoreRequest,
    externalSignal?: AbortSignal
  ): Promise<RescorePatch[] | null> {
    if (externalSignal?.aborted) return null;
    const probe = await probeChromeBuiltinAvailability();
    const lm = getChromeLanguageModel();
    if (!probe.available || !lm || externalSignal?.aborted) return null;

    const controller = new AbortController();
    const onAbort = () => controller.abort();
    externalSignal?.addEventListener('abort', onAbort, { once: true });
    let clonedTurnSession: ChromeLanguageModelSession | null = null;
    try {
      if (!this.chromeSession || this.chromeSessionApi !== lm) {
        this.disposeChromeSession();
        this.chromeSession = await withTimeout(
          lm.create(CHROME_LM_OPTIONS),
          this.chromeTimeoutMs,
          controller
        );
        this.chromeSessionApi = lm;
      }

      // Use stateless clone() when available so Gemini Nano does not accumulate multi-clause history bloat
      let activeSession = this.chromeSession;
      if (typeof this.chromeSession.clone === 'function') {
        clonedTurnSession = await withTimeout(
          this.chromeSession.clone({ signal: controller.signal }),
          this.chromeTimeoutMs,
          controller
        );
        activeSession = clonedTurnSession;
      }

      const rawOutput = await withTimeout(
        activeSession.prompt(prompt, { signal: controller.signal }),
        this.chromeTimeoutMs,
        controller
      );

      if (externalSignal?.aborted || !isValidModelJson(rawOutput)) {
        return null;
      }
      return parseAndValidatePatches(rawOutput, req);
    } catch {
      if (!externalSignal?.aborted) {
        // Reset base session on failure/timeout so next invocation creates a fresh session.
        this.dispose();
      }
      return null;
    } finally {
      externalSignal?.removeEventListener('abort', onAbort);
      if (clonedTurnSession) {
        try {
          clonedTurnSession.destroy?.();
        } catch {
          // ignore cleanup error
        }
      }
    }
  }

  private async runOllama(
    prompt: string,
    req: RescoreRequest,
    bypassCooldown: boolean,
    externalSignal?: AbortSignal
  ): Promise<RescorePatch[] | null> {
    if (typeof fetch !== 'function' || externalSignal?.aborted) return null;

    const baseUrl = normalizeBaseUrl(req.settings?.ollamaUrl);
    const model = req.settings?.ollamaModel || DEFAULT_SETTINGS.ollamaModel;

    if (!bypassCooldown && isOllamaInCooldown(baseUrl)) {
      return null;
    }

    const controller = new AbortController();
    const onAbort = () => controller.abort();
    externalSignal?.addEventListener('abort', onAbort, { once: true });
    try {
      const response = await withTimeout(
        fetch(`${baseUrl}/api/generate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: controller.signal,
          body: JSON.stringify({
            model,
            prompt,
            stream: false,
            format: 'json',
            options: {
              temperature: 0,
              num_predict: 96,
            },
          }),
        }),
        this.ollamaTimeoutMs,
        controller
      );

      if (externalSignal?.aborted) {
        return null;
      }
      if (!response.ok) {
        markOllamaOffline(baseUrl, this.ollamaCooldownMs);
        return null;
      }

      const data = (await response.json()) as { response?: string };
      markOllamaOnline(baseUrl);

      if (externalSignal?.aborted) {
        return null;
      }
      const rawOutput = typeof data?.response === 'string' ? data.response : '';
      if (!isValidModelJson(rawOutput)) {
        return null;
      }
      return parseAndValidatePatches(rawOutput, req);
    } catch {
      if (!externalSignal?.aborted) {
        markOllamaOffline(baseUrl, this.ollamaCooldownMs);
      }
      return null;
    } finally {
      externalSignal?.removeEventListener('abort', onAbort);
    }
  }

  private async postOpenJev(
    baseUrl: string,
    payload: unknown,
    externalSignal?: AbortSignal,
    queueKey?: string
  ): Promise<{ aborted?: false; data: unknown } | { aborted: true } | null> {
    if (externalSignal?.aborted) {
      return { aborted: true };
    }
    const controller = new AbortController();
    this.activeOpenJevJobs.set(controller, queueKey ?? '');
    const onAbort = () => controller.abort();
    externalSignal?.addEventListener('abort', onAbort, { once: true });
    try {
      const response = await withTimeout(
        fetch(`${baseUrl}/v1/systemone`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: controller.signal,
          body: JSON.stringify(payload),
        }),
        this.openjevTimeoutMs,
        controller
      );

      if (externalSignal?.aborted || this.disposed) {
        return { aborted: true };
      }
      if (response.status === 499) {
        return { aborted: true };
      }
      if (!response.ok) {
        if (response.status >= 500) {
          markOpenJevOffline(baseUrl, this.openjevCooldownMs);
        }
        return null;
      }

      const data = (await response.json()) as unknown;
      markOpenJevOnline(baseUrl);
      if (externalSignal?.aborted || this.disposed) {
        return { aborted: true };
      }
      return { data };
    } catch (err) {
      if (externalSignal?.aborted || this.disposed || isAbortError(err)) {
        return { aborted: true };
      }
      if (isTimeoutError(err)) {
        const nextCount = (openjevConsecutiveTimeouts.get(baseUrl) ?? 0) + 1;
        openjevConsecutiveTimeouts.set(baseUrl, nextCount);
        if (nextCount >= OPENJEV_CONSECUTIVE_TIMEOUT_THRESHOLD) {
          markOpenJevOffline(baseUrl, this.openjevCooldownMs);
        }
        return null;
      }
      markOpenJevOffline(baseUrl, this.openjevCooldownMs);
      return null;
    } finally {
      this.activeOpenJevJobs.delete(controller);
      externalSignal?.removeEventListener('abort', onAbort);
    }
  }

  private runOpenJev(
    req: RescoreRequest,
    bypassCooldown: boolean,
    broadenToMultiAlt: boolean,
    externalSignal?: AbortSignal,
    queueKey?: string
  ): Promise<OpenJevRunResult> {
    if (this.disposed || externalSignal?.aborted) {
      return Promise.resolve({ aborted: true });
    }
    if (typeof fetch !== 'function') {
      return Promise.resolve(null);
    }
    const baseUrl = normalizeBaseUrl(req.settings?.openjevUrl, DEFAULT_SETTINGS.openjevUrl);
    if (!bypassCooldown && isOpenJevInCooldown(baseUrl)) {
      return Promise.resolve(null);
    }

    const effectiveKey = queueKey || req.clauseId || req.requestId;
    return new Promise<OpenJevRunResult>((resolve) => {
      const job: QueuedOpenJevJob = {
        queueKey: effectiveKey,
        req,
        bypassCooldown,
        broadenToMultiAlt,
        externalSignal,
        resolve,
      };
      if (externalSignal) {
        const onQueuedAbort = () => {
          const qIdx = this.openJevQueue.indexOf(job);
          if (qIdx >= 0) {
            this.openJevQueue.splice(qIdx, 1);
            job.abortCleanup = undefined;
            resolve({ aborted: true });
          }
        };
        externalSignal.addEventListener('abort', onQueuedAbort, { once: true });
        job.abortCleanup = () => externalSignal.removeEventListener('abort', onQueuedAbort);
      }

      const existingIdx = this.openJevQueue.findIndex((item) => item.queueKey === effectiveKey);
      if (existingIdx >= 0) {
        const superseded = this.openJevQueue[existingIdx];
        superseded.abortCleanup?.();
        superseded.resolve({ aborted: true });
        this.openJevQueue[existingIdx] = job;
      } else {
        if (this.openJevQueue.length >= MAX_OPENJEV_QUEUE_SIZE) {
          const dropped = this.openJevQueue.shift()!;
          dropped.abortCleanup?.();
          dropped.resolve({ aborted: true });
        }
        this.openJevQueue.push(job);
      }

      if (!this.openJevInFlight) {
        this.drainOpenJevQueue();
      }
    });
  }

  private drainOpenJevQueue(): void {
    while (!this.openJevInFlight && this.openJevQueue.length > 0) {
      const job = this.openJevQueue.shift()!;
      job.abortCleanup?.();
      job.abortCleanup = undefined;
      if (this.disposed || job.externalSignal?.aborted) {
        job.resolve({ aborted: true });
        continue;
      }
      this.openJevInFlight = true;
      void this.executeOpenJevJob(
        job.req,
        job.bypassCooldown,
        job.broadenToMultiAlt,
        job.externalSignal,
        job.queueKey
      )
        .then((res) => job.resolve(res))
        .catch(() => job.resolve(null))
        .finally(() => {
          this.openJevInFlight = false;
          this.drainOpenJevQueue();
        });
      break;
    }
  }

  /**
   * Run Pass-2 OpenJev direct-readout with:
   * 1. Full-sentence batched slot coverage (no 16-slot silent truncation on long sentences),
   * 2. Multi-step neighbor-propagated coordinate ascent (up to `maxIterations`, default 3)
   *    with 2-cycle oscillation detection, and
   * 3. Coupled adjacent 2-slot joint scoring (`2 × 2 = 4` options) to escape local optima
   *    and settle oscillating or mutually low-confidence adjacent pairs.
   *
   * Returns a single deduplicated diff against `baseReq.segments` (zero intermediate DOM flicker).
   */
  private async runIterativeOpenJevPass2(
    baseReq: RescoreRequest,
    baseUrl: string,
    model: string,
    minConfidence: number,
    broadenToMultiAlt: boolean,
    externalSignal?: AbortSignal,
    queueKey?: string,
    skipPass2Indices?: ReadonlySet<number>,
    preConfirmedSegs?: ReadonlyArray<RescoreConfirmation>
  ): Promise<
    | {
        aborted?: false;
        patches: RescorePatch[];
        confirmations: RescoreConfirmation[];
        slotProbabilities?: Record<string, Record<string, number>>;
        iterationsRun: number;
        jointPairsEvaluated: number;
      }
    | { aborted: true }
    | null
  > {
    const isStabilize = Boolean(baseReq.stabilizeMode);
    const maxIterations = Math.max(1, Math.min(4, baseReq.maxIterations ?? (isStabilize ? 3 : 1)));
    const scheme: InputSchemeId = baseReq.settings?.pinyinScheme ?? 'xiaohe';
    const preConfirmedMap = new Map<string, RescoreConfirmation>();
    if (preConfirmedSegs) {
      for (const c of preConfirmedSegs) {
        preConfirmedMap.set(c.segmentId, c);
      }
    }

    let workingReq: RescoreRequest = {
      ...baseReq,
      segments: baseReq.segments.map((s) => ({ ...s, alternatives: [...s.alternatives] })),
    };

    const baseTextById = new Map<string, string>();
    const slotHistory = new Map<string, Set<string>>();
    for (const seg of baseReq.segments) {
      baseTextById.set(seg.id, seg.text);
      slotHistory.set(seg.id, new Set([seg.text]));
    }

    const oscillatingSlotIds = new Set<string>();
    const latestPatchInfo = new Map<string, { confidence?: number; reason?: string }>();
    const latestConfirmConf = new Map<string, number>();
    const telemetryMap = new Map<string, OpenJevSlotTelemetry>();
    const slotProbMap: Record<string, Record<string, number>> = {};
    const recordSlotProbs = (
      segId: string,
      probs: Readonly<Record<string, number>> | undefined,
      alts: ReadonlyArray<string>,
      subsetMerge = false
    ): void => {
      const merged = mergeCandidateProbs(slotProbMap[segId], probs, alts, subsetMerge);
      if (merged) slotProbMap[segId] = merged;
    };

    let iterationsRun = 0;
    let jointPairsEvaluated = 0;

    // Iteration 1: full-sentence batched evaluation (chunked into <=16-slot batches)
    const initialBatches = getOpenJevTargetSlotBatches(workingReq, broadenToMultiAlt, {
      ignoreSettled: isStabilize,
      skipIndices: skipPass2Indices,
    });
    if (initialBatches.length === 0) {
      return {
        patches: [],
        confirmations: preConfirmedSegs ? [...preConfirmedSegs] : [],
        iterationsRun: 0,
        jointPairsEvaluated: 0,
      };
    }

    iterationsRun = 1;
    const iter1Changed = new Set<number>();
    let sawAnySuccessfulBatch = false;

    for (let bIdx = 0; bIdx < initialBatches.length; bIdx++) {
      // Refresh slot references from latest workingReq so Batch 2+ sees Batch 1 updates
      const batchSlots = initialBatches[bIdx].map((slot) => ({
        seg: workingReq.segments[slot.index],
        index: slot.index,
        options: slot.options,
      }));
      const payload = buildOpenJevRequestForSlots(workingReq, model, batchSlots);
      if (!payload) continue;

      const post = await this.postOpenJev(baseUrl, payload, externalSignal, queueKey);
      if (post === null) {
        if (!sawAnySuccessfulBatch) return null;
        break;
      }
      if ('aborted' in post && post.aborted) return { aborted: true };

      const detailed = parseOpenJevResponseDetailed(post.data, workingReq, minConfidence, {
        ignoreHysteresis: isStabilize,
      });
      if (!detailed) {
        if (!sawAnySuccessfulBatch) return null;
        break;
      }
      sawAnySuccessfulBatch = true;

      for (const [id, tel] of detailed.telemetry) {
        telemetryMap.set(id, tel);
        const seg = workingReq.segments[tel.index];
        if (seg) recordSlotProbs(id, tel.probabilities, seg.alternatives);
      }
      for (const p of detailed.patches) {
        latestPatchInfo.set(p.segmentId, { confidence: p.confidence, reason: p.reason });
        slotHistory.get(p.segmentId)?.add(p.newText);
      }
      for (const c of detailed.confirmations) {
        latestConfirmConf.set(c.segmentId, c.confidence);
      }

      const applied = applyPatchesToRequestInMemory(
        workingReq,
        detailed.patches,
        detailed.confirmations
      );
      workingReq = applied.nextReq;
      for (const idx of applied.changedIndices) {
        iter1Changed.add(idx);
      }
    }

    if (!sawAnySuccessfulBatch) {
      return { patches: [], confirmations: [], iterationsRun: 0, jointPairsEvaluated: 0 };
    }

    // Iterations 2..maxIterations: neighbor-window propagation (±2 radius) with high-conf & 2-cycle guards
    let prevChanged = iter1Changed;
    while (prevChanged.size > 0 && iterationsRun < maxIterations) {
      const minDistByIdx = new Map<number, number>();
      for (const cIdx of prevChanged) {
        const lo = Math.max(0, cIdx - 2);
        const hi = Math.min(workingReq.segments.length - 1, cIdx + 2);
        for (let k = lo; k <= hi; k++) {
          if (k === cIdx) continue; // Only re-evaluate neighbors whose prefix/suffix actually changed
          const dist = Math.abs(k - cIdx);
          const prevDist = minDistByIdx.get(k);
          if (prevDist === undefined || dist < prevDist) {
            minDistByIdx.set(k, dist);
          }
        }
      }
      const neighborIndexSet = new Set<number>();
      for (const [k, dist] of minDistByIdx) {
        const segK = workingReq.segments[k];
        if (!segK || segK.userLocked || segK.lang === 'raw' || oscillatingSlotIds.has(segK.id)) {
          continue;
        }
        const tel = telemetryMap.get(segK.id);
        const preConf = preConfirmedMap.get(segK.id);
        const skipThreshold = dist === 1 ? 0.96 : 0.92;
        if (
          tel &&
          tel.top1Prob !== undefined &&
          !segK.uncertain &&
          !isBilingualHomographRaw(segK.raw, scheme) &&
          tel.top1Prob >= skipThreshold
        ) {
          continue;
        }
        if (
          preConf &&
          preConf.confidence >= 0.985 &&
          !isBilingualHomographRaw(segK.raw, scheme)
        ) {
          continue;
        }
        neighborIndexSet.add(k);
      }
      if (neighborIndexSet.size === 0) break;

      const neighborBatches = getOpenJevTargetSlotBatches(workingReq, broadenToMultiAlt, {
        ignoreSettled: true,
        targetIndexSet: neighborIndexSet,
      });
      if (neighborBatches.length === 0) break;

      iterationsRun += 1;
      const nextChanged = new Set<number>();
      let batchFailed = false;

      for (let bIdx = 0; bIdx < neighborBatches.length; bIdx++) {
        const batchSlots = neighborBatches[bIdx].map((slot) => ({
          seg: workingReq.segments[slot.index],
          index: slot.index,
          options: slot.options,
        }));
        const payload = buildOpenJevRequestForSlots(workingReq, model, batchSlots);
        if (!payload) continue;

        const post = await this.postOpenJev(baseUrl, payload, externalSignal, queueKey);
        if (post === null) {
          batchFailed = true;
          break;
        }
        if ('aborted' in post && post.aborted) return { aborted: true };

        const detailed = parseOpenJevResponseDetailed(post.data, workingReq, minConfidence, {
          ignoreHysteresis: true,
        });
        if (!detailed) {
          batchFailed = true;
          break;
        }

        for (const [id, tel] of detailed.telemetry) {
          telemetryMap.set(id, tel);
          const seg = workingReq.segments[tel.index];
          if (seg) recordSlotProbs(id, tel.probabilities, seg.alternatives);
        }

        // Detect 2-cycle oscillation (A -> B -> A): block blind bounce-back and defer to joint scoring / tie-break
        const acceptedPatches: RescorePatch[] = [];
        for (const p of detailed.patches) {
          const visited = slotHistory.get(p.segmentId);
          if (visited && visited.has(p.newText)) {
            oscillatingSlotIds.add(p.segmentId);
            continue;
          }
          visited?.add(p.newText);
          latestPatchInfo.set(p.segmentId, { confidence: p.confidence, reason: p.reason });
          acceptedPatches.push(p);
        }
        for (const c of detailed.confirmations) {
          latestConfirmConf.set(c.segmentId, c.confidence);
        }

        const applied = applyPatchesToRequestInMemory(
          workingReq,
          acceptedPatches,
          detailed.confirmations
        );
        workingReq = applied.nextReq;
        for (const idx of applied.changedIndices) {
          nextChanged.add(idx);
        }
      }

      if (batchFailed) break;
      prevChanged = nextChanged;
    }

    // Pillar 3: Coupled adjacent 2-slot joint scoring for mutually low-confidence or oscillating pairs
    if (maxIterations >= 2) {
      const jointBuilt = buildOpenJevJointPairRequest(
        workingReq,
        model,
        telemetryMap,
        oscillatingSlotIds
      );
      if (jointBuilt) {
        const jointPost = await this.postOpenJev(
          baseUrl,
          jointBuilt.payload,
          externalSignal,
          queueKey
        );
        if (jointPost && 'aborted' in jointPost && jointPost.aborted) {
          return { aborted: true };
        }
        if (jointPost !== null) {
          jointPairsEvaluated = jointBuilt.pairMetas.length;
          const jointParsed = parseOpenJevJointPairResponse(
            jointPost.data,
            workingReq,
            jointBuilt.pairMetas,
            minConfidence
          );
          if (jointParsed) {
            if (jointParsed.slotProbabilities) {
              for (const [segId, probs] of jointParsed.slotProbabilities) {
                const seg = workingReq.segments.find((s) => s.id === segId);
                if (seg) recordSlotProbs(segId, probs, seg.alternatives, true);
              }
            }
            for (const p of jointParsed.patches) {
              latestPatchInfo.set(p.segmentId, { confidence: p.confidence, reason: p.reason });
            }
            for (const c of jointParsed.confirmations) {
              latestConfirmConf.set(c.segmentId, c.confidence);
            }
            const applied = applyPatchesToRequestInMemory(
              workingReq,
              jointParsed.patches,
              jointParsed.confirmations
            );
            workingReq = applied.nextReq;
          }
        }
      }
    }

    // Build clean deduplicated diff against baseReq.segments
    const finalPatches: RescorePatch[] = [];
    const finalConfirmations: RescoreConfirmation[] = [];
    for (const seg of workingReq.segments) {
      const origText = baseTextById.get(seg.id);
      const segProbs = slotProbMap[seg.id];
      if (origText !== undefined && seg.text !== origText) {
        const info = latestPatchInfo.get(seg.id);
        finalPatches.push({
          segmentId: seg.id,
          newText: seg.text,
          reason: info?.reason ?? 'openjev-direct-readout',
          ...(info?.confidence !== undefined ? { confidence: info.confidence } : {}),
          ...(segProbs ? { probabilities: segProbs } : {}),
        });
      } else {
        const conf = latestConfirmConf.get(seg.id);
        if (conf !== undefined) {
          finalConfirmations.push({
            segmentId: seg.id,
            text: seg.text,
            confidence: conf,
            ...(segProbs ? { probabilities: segProbs } : {}),
          });
        } else {
          const preConf = preConfirmedMap.get(seg.id);
          if (preConf && preConf.text === seg.text) {
            finalConfirmations.push(preConf);
          }
        }
      }
    }

    return {
      patches: finalPatches,
      confirmations: finalConfirmations,
      ...(Object.keys(slotProbMap).length > 0 ? { slotProbabilities: slotProbMap } : {}),
      iterationsRun,
      jointPairsEvaluated,
    };
  }

  private static extractSpanAnswersMap(rawJson: unknown): Record<string, unknown> {
    const obj = rawJson && typeof rawJson === 'object' ? (rawJson as Record<string, unknown>) : null;
    return (
      (obj?.answers && typeof obj.answers === 'object' ? (obj.answers as Record<string, unknown>) : null) ??
      (obj?.results && typeof obj.results === 'object' ? (obj.results as Record<string, unknown>) : null) ??
      obj ??
      {}
    );
  }

  private static resolveOptionalSpanConfidence(ansObj: unknown): number | undefined {
    if (!ansObj || typeof ansObj !== 'object') {
      return undefined;
    }
    const rec = ansObj as {
      confidence?: unknown;
      answer?: unknown;
      choice?: unknown;
      value?: unknown;
      probabilities?: unknown;
    };
    if (typeof rec.confidence === 'number' && Number.isFinite(rec.confidence)) {
      return rec.confidence;
    }
    const ans =
      typeof rec.answer === 'string'
        ? rec.answer
        : typeof rec.choice === 'string'
          ? rec.choice
          : typeof rec.value === 'string'
            ? rec.value
            : null;
    if (
      ans &&
      rec.probabilities &&
      typeof rec.probabilities === 'object' &&
      typeof (rec.probabilities as Record<string, unknown>)[ans] === 'number'
    ) {
      const p = (rec.probabilities as Record<string, number>)[ans];
      if (Number.isFinite(p)) return p;
    }
    return undefined;
  }

  private static resolveSpanAnswerConfidence(ansObj: unknown, wasSent: boolean): number {
    const explicit = SemanticRescorer.resolveOptionalSpanConfidence(ansObj);
    if (explicit !== undefined) {
      return explicit;
    }
    if (!ansObj || typeof ansObj !== 'object') {
      return wasSent ? 0.0 : 1.0;
    }
    return 1.0;
  }

  private static collectVerifiedPass1Slots(
    req: RescoreRequest,
    spanData: unknown,
    sentQuestionOptions: ReadonlyMap<string, ReadonlyArray<string>>
  ): { skipIndices: Set<number>; confirmations: RescoreConfirmation[] } {
    const skipIndices = new Set<number>();
    const confirmations: RescoreConfirmation[] = [];
    const candidates = req.spanCandidates;
    if (!candidates || candidates.length === 0) {
      return { skipIndices, confirmations };
    }

    const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
    const answers = SemanticRescorer.extractSpanAnswersMap(spanData);
    const verifiedConfByIndex = new Map<number, number>();

    for (const cand of candidates) {
      const sentOpts = sentQuestionOptions.get(cand.spanId);
      if (!sentOpts || cand.isOneDropSpan) continue;
      const ansObj = answers[cand.spanId];
      if (!ansObj || typeof ansObj !== 'object') continue;
      const rec = ansObj as {
        answer?: unknown;
        choice?: unknown;
        value?: unknown;
        beam_searched?: unknown;
      };
      const chosen =
        typeof rec.answer === 'string'
          ? rec.answer
          : typeof rec.choice === 'string'
            ? rec.choice
            : typeof rec.value === 'string'
              ? rec.value
              : null;
      if (!chosen || chosen !== cand.currentText) continue;

      // Fail closed when Pass-1 confidence is absent rather than trusting default 1.0
      const conf = SemanticRescorer.resolveOptionalSpanConfidence(ansObj);
      if (conf === undefined) continue;
      const isBeamVerified = rec.beam_searched === true && conf >= 0.985;

      let isSingleDictCovered = false;
      if (!isBeamVerified && cand.startSegIndex === cand.endSegIndex && conf >= 0.97) {
        const singleSeg = req.segments[cand.startSegIndex];
        if (
          singleSeg &&
          !singleSeg.userLocked &&
          singleSeg.lang === 'zh' &&
          singleSeg.isDictPhrase === true &&
          [...singleSeg.text].length >= 2 &&
          !singleSeg.isOneDrop &&
          !isBilingualHomographRaw(singleSeg.raw, scheme)
        ) {
          const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
            req.segments,
            req.leftContext,
            req.trailingContext,
            cand.startSegIndex
          );
          const cappedOpts = capWireScoringOptions(
            cleanOptionsForSlot(singleSeg, scheme, { allowRawAscii: glueLeft || glueRight }),
            [singleSeg.text, glueLeft || glueRight ? singleSeg.raw : undefined],
            MAX_OPENJEV_WIRE_SLOT_OPTIONS
          );
          if (cappedOpts.every((opt) => sentOpts.includes(opt))) {
            isSingleDictCovered = true;
          }
        }
      }

      if (!isBeamVerified && !isSingleDictCovered) continue;

      for (let k = cand.startSegIndex; k <= cand.endSegIndex; k++) {
        const seg = req.segments[k];
        if (
          !seg ||
          seg.userLocked ||
          seg.lang !== 'zh' ||
          seg.isOneDrop ||
          isBilingualHomographRaw(seg.raw, scheme)
        ) {
          continue;
        }
        const prev = verifiedConfByIndex.get(k);
        if (prev === undefined || conf > prev) {
          verifiedConfByIndex.set(k, conf);
        }
      }
    }

    for (const [idx, conf] of verifiedConfByIndex) {
      const seg = req.segments[idx];
      if (!seg) continue;
      skipIndices.add(idx);
      confirmations.push({
        segmentId: seg.id,
        text: seg.text,
        confidence: Math.round(conf * 1000) / 1000,
      });
    }

    return { skipIndices, confirmations };
  }

  /**
   * When Pass-1 parallel span evaluation rewrites an upstream span (fixing dirty Layer-1 prefix)
   * while a downstream span scored below `OPENJEV_CASCADE_REFRESH_CONFIDENCE`, re-score that
   * uncertain downstream span once under the cleaned context before running Pass 2.
   */
  private async refreshStaleDownstreamSpans(
    req: RescoreRequest,
    spanData: unknown,
    spanPatches: RescoreSpanPatch[],
    sentQuestionIds: Set<string>,
    baseUrl: string,
    model: string,
    minConfidence: number,
    externalSignal?: AbortSignal,
    queueKey?: string
  ): Promise<RescoreSpanPatch[] | { aborted: true }> {
    const candidates = req.spanCandidates;
    if (!candidates || candidates.length < 2 || spanPatches.length === 0) {
      return spanPatches;
    }

    const earliestPatchedEnd = Math.min(...spanPatches.map((p) => p.endSegIndex));
    const answers = SemanticRescorer.extractSpanAnswersMap(spanData);

    const stalePool: Array<{ cand: RescoreSpanCandidate; conf: number }> = [];
    for (const cand of candidates) {
      if (cand.startSegIndex <= earliestPatchedEnd) continue;
      const conf = SemanticRescorer.resolveSpanAnswerConfidence(
        answers[cand.spanId],
        sentQuestionIds.has(cand.spanId)
      );
      if (conf < OPENJEV_CASCADE_REFRESH_CONFIDENCE) {
        stalePool.push({ cand, conf });
      }
    }
    if (stalePool.length === 0) return spanPatches;

    stalePool.sort((a, b) => a.conf - b.conf || a.cand.startSegIndex - b.cand.startSegIndex);
    const selected = stalePool.slice(0, MAX_OPENJEV_CASCADE_REFRESH_SPANS).map((item) => item.cand);
    const staleIds = new Set(selected.map((c) => c.spanId));
    const cleanPatches = spanPatches.filter((p) => !staleIds.has(p.spanId));
    if (cleanPatches.length === 0) return spanPatches;

    const ctxApplied = applySpanPatchesToRequest(req, cleanPatches);
    if (!ctxApplied) return spanPatches;

    const reanchored: RescoreSpanCandidate[] = [];
    const byId = new Map<string, RescoreSpanCandidate>();
    for (const cand of selected) {
      const newStart = ctxApplied.origSegmentIndices.indexOf(cand.startSegIndex);
      const spanLen = cand.endSegIndex - cand.startSegIndex;
      const newEnd = newStart >= 0 ? newStart + spanLen : -1;
      if (newStart < 0 || newEnd >= ctxApplied.nextReq.segments.length) continue;
      let contiguous = true;
      for (let k = 0; k <= spanLen; k++) {
        if (ctxApplied.origSegmentIndices[newStart + k] !== cand.startSegIndex + k) {
          contiguous = false;
          break;
        }
      }
      if (!contiguous) continue;
      reanchored.push({ ...cand, startSegIndex: newStart, endSegIndex: newEnd });
      byId.set(cand.spanId, cand);
    }
    if (reanchored.length === 0) return spanPatches;

    const refreshReq: RescoreRequest = { ...ctxApplied.nextReq, spanCandidates: reanchored };
    const refreshPayload = buildOpenJevSpanRequest(refreshReq, model);
    if (!refreshPayload) return spanPatches;
    const sentRefreshIds = new Set(Object.keys(refreshPayload.questions));

    const refreshPost = await this.postOpenJev(baseUrl, refreshPayload, externalSignal, queueKey);
    if (refreshPost === null) return spanPatches;
    if ('aborted' in refreshPost && refreshPost.aborted) return { aborted: true };

    const refreshed = parseOpenJevSpanResponse(refreshPost.data, refreshReq, minConfidence);
    if (refreshed === null) return spanPatches;

    const refreshedById = new Map<string, RescoreSpanPatch>();
    for (const rp of refreshed) {
      const origCand = byId.get(rp.spanId);
      if (!origCand) continue;
      refreshedById.set(rp.spanId, {
        ...rp,
        startSegIndex: origCand.startSegIndex,
        endSegIndex: origCand.endSegIndex,
      });
    }

    const rAnswers = SemanticRescorer.extractSpanAnswersMap(refreshPost.data);

    const merged: RescoreSpanPatch[] = [];
    for (const p of spanPatches) {
      if (!sentRefreshIds.has(p.spanId)) {
        merged.push(p);
        continue;
      }
      const upd = refreshedById.get(p.spanId);
      if (upd) {
        merged.push(upd);
        refreshedById.delete(p.spanId);
      } else if (!(p.spanId in rAnswers)) {
        // Answer missing or invalid -> keep original provisional patch
        merged.push(p);
      }
      // Otherwise refreshed answer agreed with `currentText` -> drop provisional stale patch
    }
    for (const upd of refreshedById.values()) {
      merged.push(upd);
    }
    merged.sort((a, b) => a.startSegIndex - b.startSegIndex);
    return merged;
  }

  private async executeOpenJevJob(
    req: RescoreRequest,
    bypassCooldown: boolean,
    broadenToMultiAlt: boolean,
    externalSignal?: AbortSignal,
    queueKey?: string
  ): Promise<OpenJevRunResult> {
    if (externalSignal?.aborted) return { aborted: true };
    if (typeof fetch !== 'function') return null;

    const baseUrl = normalizeBaseUrl(req.settings?.openjevUrl, DEFAULT_SETTINGS.openjevUrl);
    const model = req.settings?.openjevModel || DEFAULT_SETTINGS.openjevModel;
    const minConfidence =
      typeof req.settings?.openjevMinConfidence === 'number'
        ? req.settings.openjevMinConfidence
        : DEFAULT_SETTINGS.openjevMinConfidence;

    if (!bypassCooldown && isOpenJevInCooldown(baseUrl)) {
      return null;
    }

    let pass1SkipIndices: ReadonlySet<number> | undefined;
    let pass1PreConfirmed: ReadonlyArray<RescoreConfirmation> | undefined;

    // Pass 1: Cross-boundary N-Best Chinese lattice re-segmentation (fixes e.g. 颠覆纸条是 -> 点复制调试)
    if (!req.skipSpanResegment && req.spanCandidates && req.spanCandidates.length > 0) {
      const spanPayload = buildOpenJevSpanRequest(req, model);
      if (spanPayload) {
        const sentQuestionOptions = new Map<string, ReadonlyArray<string>>(
          Object.entries(spanPayload.questions).map(([id, q]) => [id, q.options])
        );
        const sentSpanIds = new Set(sentQuestionOptions.keys());
        const spanPost = await this.postOpenJev(baseUrl, spanPayload, externalSignal, queueKey);
        if (spanPost === null) return null;
        if ('aborted' in spanPost && spanPost.aborted) return { aborted: true };
        const rawSpanPatches = parseOpenJevSpanResponse(spanPost.data, req, minConfidence);
        if (rawSpanPatches === null) return null;
        if (rawSpanPatches.length > 0) {
          const refreshed = await this.refreshStaleDownstreamSpans(
            req,
            spanPost.data,
            rawSpanPatches,
            sentSpanIds,
            baseUrl,
            model,
            minConfidence,
            externalSignal,
            queueKey
          );
          if ('aborted' in refreshed) return refreshed;
          const spanPatches = refreshed;
          // Chain Pass 2 immediately in-flight over rewritten segments when all replacements
          // carry pre-attached alternatives; otherwise let controller hydrate single-char options first.
          const applied = applySpanPatchesToRequest(req, spanPatches);
          if (applied) {
            if (!applied.hasUnenrichedReplacement) {
              const beamPreConfirmed: RescoreConfirmation[] = [];
              for (const idx of applied.beamVerifiedIndices) {
                const seg = applied.nextReq.segments[idx];
                if (seg) {
                  beamPreConfirmed.push({
                    segmentId: seg.id,
                    text: seg.text,
                    confidence: seg.aiConfidence ?? 0.985,
                  });
                }
              }
              const pass2Res = await this.runIterativeOpenJevPass2(
                applied.nextReq,
                baseUrl,
                model,
                minConfidence,
                broadenToMultiAlt,
                externalSignal,
                queueKey,
                applied.beamVerifiedIndices.size > 0 ? applied.beamVerifiedIndices : undefined,
                beamPreConfirmed.length > 0 ? beamPreConfirmed : undefined
              );
              if (pass2Res !== null) {
                if ('aborted' in pass2Res && pass2Res.aborted) {
                  return { aborted: true };
                }
                if (
                  pass2Res.iterationsRun > 0 ||
                  pass2Res.confirmations.length > 0 ||
                  applied.hasRichAlternatives
                ) {
                  return {
                    patches: pass2Res.patches,
                    spanPatches: applied.appliedSpans,
                    confirmations: pass2Res.confirmations,
                    ...(pass2Res.slotProbabilities
                      ? { slotProbabilities: pass2Res.slotProbabilities }
                      : {}),
                    pass2Chained: true,
                    ...(req.stabilizeMode ? { stabilized: true } : {}),
                    iterationsRun: pass2Res.iterationsRun,
                    jointPairsEvaluated: pass2Res.jointPairsEvaluated,
                  };
                }
              }
              return {
                patches: [],
                spanPatches: applied.appliedSpans,
                confirmations: [],
                pass2Chained: false,
                ...(req.stabilizeMode ? { stabilized: true } : {}),
              };
            }
            return {
              patches: [],
              spanPatches: applied.appliedSpans,
              confirmations: [],
              pass2Chained: false,
              ...(req.stabilizeMode ? { stabilized: true } : {}),
            };
          }
        } else {
          const verified = SemanticRescorer.collectVerifiedPass1Slots(
            req,
            spanPost.data,
            sentQuestionOptions
          );
          if (verified.skipIndices.size > 0) {
            pass1SkipIndices = verified.skipIndices;
            pass1PreConfirmed = verified.confirmations;
          }
        }
      }
    }

    // Pass 2 (or standalone when boundaries are already optimal): iterative multi-slot + joint polish
    const pass2Res = await this.runIterativeOpenJevPass2(
      req,
      baseUrl,
      model,
      minConfidence,
      broadenToMultiAlt,
      externalSignal,
      queueKey,
      pass1SkipIndices,
      pass1PreConfirmed
    );
    if (pass2Res === null) return null;
    if ('aborted' in pass2Res && pass2Res.aborted) return { aborted: true };
    return {
      patches: pass2Res.patches,
      spanPatches: [],
      confirmations: pass2Res.confirmations,
      ...(pass2Res.slotProbabilities ? { slotProbabilities: pass2Res.slotProbabilities } : {}),
      ...(req.stabilizeMode ? { stabilized: true } : {}),
      iterationsRun: pass2Res.iterationsRun,
      jointPairsEvaluated: pass2Res.jointPairsEvaluated,
    };
  }

  async rescore(
    req: RescoreRequest,
    signal?: AbortSignal,
    queueKey?: string
  ): Promise<RescoreResponse> {
    const start = performance.now();
    if (this.disposed || signal?.aborted) {
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: 0,
        patches: [],
        aborted: true,
      };
    }
    const preference = req.settings?.aiBackend ?? 'auto';
    const hasSpans = !req.skipSpanResegment && Boolean(req.spanCandidates?.length);
    const hasOpenJevSlots =
      getOpenJevTargetSlots(req, true, {
        ignoreSettled: Boolean(req.stabilizeMode),
        maxSlots: Number.POSITIVE_INFINITY,
      }).length > 0;

    if (preference === 'openjev') {
      if (!hasSpans && !hasOpenJevSlots) {
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches: [],
          ...(req.stabilizeMode ? { stabilized: true } : {}),
        };
      }
      const openjevRes = await this.runOpenJev(req, true, true, signal, queueKey);
      if (openjevRes !== null) {
        if ('aborted' in openjevRes && openjevRes.aborted) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: Math.max(0, Math.round(performance.now() - start)),
            patches: [],
            aborted: true,
          };
        }
        return buildOpenJevRescoreResponse(
          req.requestId,
          Math.max(0, Math.round(performance.now() - start)),
          openjevRes
        );
      }
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: hasAmbiguousSegments(req) ? rescoreHeuristically(req) : [],
      };
    }

    const openjevConfigured = Boolean(req.settings?.openjevUrl);
    const openjevBaseUrl = openjevConfigured
      ? normalizeBaseUrl(req.settings?.openjevUrl, DEFAULT_SETTINGS.openjevUrl)
      : '';
    const autoCanTryOpenJev =
      preference === 'auto' && openjevConfigured && !isOpenJevInCooldown(openjevBaseUrl);

    if (autoCanTryOpenJev && (hasSpans || hasOpenJevSlots)) {
      const openjevRes = await this.runOpenJev(req, false, true, signal, queueKey);
      if (openjevRes !== null) {
        if ('aborted' in openjevRes && openjevRes.aborted) {
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: Math.max(0, Math.round(performance.now() - start)),
            patches: [],
            aborted: true,
          };
        }
        return buildOpenJevRescoreResponse(
          req.requestId,
          Math.max(0, Math.round(performance.now() - start)),
          openjevRes
        );
      }
    }

    if (signal?.aborted) {
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: [],
        aborted: true,
      };
    }

    // Fast path: if no unlocked uncertain slots exist, avoid SLM latency completely.
    if (!hasAmbiguousSegments(req) || preference === 'heuristic') {
      const patches = hasAmbiguousSegments(req) ? rescoreHeuristically(req) : [];
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches,
      };
    }

    const prompt = buildRescorePrompt(req);

    if (preference === 'chrome-builtin') {
      const patches = await this.runChromeBuiltin(prompt, req, signal);
      if (signal?.aborted) {
        return {
          requestId: req.requestId,
          backendUsed: 'chrome-builtin',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches: [],
          aborted: true,
        };
      }
      if (patches !== null) {
        return {
          requestId: req.requestId,
          backendUsed: 'chrome-builtin',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches,
        };
      }
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: rescoreHeuristically(req),
      };
    }

    if (preference === 'ollama') {
      const patches = await this.runOllama(prompt, req, true, signal);
      if (signal?.aborted) {
        return {
          requestId: req.requestId,
          backendUsed: 'ollama',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches: [],
          aborted: true,
        };
      }
      if (patches !== null) {
        return {
          requestId: req.requestId,
          backendUsed: 'ollama',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches,
        };
      }
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: rescoreHeuristically(req),
      };
    }

    // 'auto' fallback chain (after OpenJev): chrome-builtin -> ollama -> heuristic
    const chromePatches = await this.runChromeBuiltin(prompt, req, signal);
    if (signal?.aborted) {
      return {
        requestId: req.requestId,
        backendUsed: 'chrome-builtin',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: [],
        aborted: true,
      };
    }
    if (chromePatches !== null) {
      return {
        requestId: req.requestId,
        backendUsed: 'chrome-builtin',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: chromePatches,
      };
    }

    const ollamaPatches = await this.runOllama(prompt, req, false, signal);
    if (signal?.aborted) {
      return {
        requestId: req.requestId,
        backendUsed: 'ollama',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: [],
        aborted: true,
      };
    }
    if (ollamaPatches !== null) {
      return {
        requestId: req.requestId,
        backendUsed: 'ollama',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: ollamaPatches,
      };
    }

    return {
      requestId: req.requestId,
      backendUsed: 'heuristic',
      latencyMs: Math.max(0, Math.round(performance.now() - start)),
      patches: rescoreHeuristically(req),
    };
  }
}

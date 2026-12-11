import { DEFAULT_SETTINGS } from '../shared/constants';
import type {
  AIBackendUsed,
  BackendHealthStatus,
  RescoreConfirmation,
  RescorePatch,
  RescoreRequest,
  RescoreResponse,
  RescoreSpanPatch,
} from '../shared/types';
import { rescoreHeuristically } from './heuristic-rescorer';
import {
  applySpanPatchesToRequest,
  buildOpenJevRequest,
  buildOpenJevSpanRequest,
  getOpenJevTargetSlots,
  parseOpenJevResponseWithConfirmations,
  parseOpenJevSpanResponse,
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
      pass2Chained?: boolean;
    }
  | { aborted: true }
  | null;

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
  private readonly activeOpenJevAborts = new Set<AbortController>();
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

  cancelQueuedOpenJev(abortInFlight = false): void {
    while (this.openJevQueue.length > 0) {
      const dropped = this.openJevQueue.shift()!;
      dropped.abortCleanup?.();
      dropped.resolve({ aborted: true });
    }
    if (abortInFlight) {
      for (const ctrl of this.activeOpenJevAborts) {
        ctrl.abort();
      }
      this.activeOpenJevAborts.clear();
    }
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
    externalSignal?: AbortSignal
  ): Promise<{ aborted?: false; data: unknown } | { aborted: true } | null> {
    if (externalSignal?.aborted) {
      return { aborted: true };
    }
    const controller = new AbortController();
    this.activeOpenJevAborts.add(controller);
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
      this.activeOpenJevAborts.delete(controller);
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
        job.externalSignal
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

  private async executeOpenJevJob(
    req: RescoreRequest,
    bypassCooldown: boolean,
    broadenToMultiAlt: boolean,
    externalSignal?: AbortSignal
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

    // Pass 1: Cross-boundary N-Best Chinese lattice re-segmentation (fixes e.g. 颠覆纸条是 -> 点复制调试)
    if (!req.skipSpanResegment && req.spanCandidates && req.spanCandidates.length > 0) {
      const spanPayload = buildOpenJevSpanRequest(req, model);
      if (spanPayload) {
        const spanPost = await this.postOpenJev(baseUrl, spanPayload, externalSignal);
        if (spanPost === null) return null;
        if ('aborted' in spanPost && spanPost.aborted) return { aborted: true };
        const spanPatches = parseOpenJevSpanResponse(spanPost.data, req, minConfidence);
        if (spanPatches === null) return null;
        if (spanPatches.length > 0) {
          // Chain Pass 2 immediately in-flight over rewritten segments when all replacements
          // carry pre-attached alternatives; otherwise let controller hydrate single-char options first.
          const applied = applySpanPatchesToRequest(req, spanPatches);
          if (applied) {
            if (!applied.hasUnenrichedReplacement) {
              const pass2Payload = buildOpenJevRequest(applied.nextReq, model, broadenToMultiAlt);
              if (pass2Payload) {
                const pass2Post = await this.postOpenJev(baseUrl, pass2Payload, externalSignal);
                if (pass2Post !== null) {
                  if ('aborted' in pass2Post && pass2Post.aborted) {
                    return { aborted: true };
                  }
                  const parsedPass2 = parseOpenJevResponseWithConfirmations(
                    pass2Post.data,
                    applied.nextReq,
                    minConfidence
                  );
                  if (parsedPass2) {
                    return {
                      patches: parsedPass2.patches,
                      spanPatches: applied.appliedSpans,
                      confirmations: parsedPass2.confirmations,
                      pass2Chained: true,
                    };
                  }
                }
                return {
                  patches: [],
                  spanPatches: applied.appliedSpans,
                  confirmations: [],
                  pass2Chained: false,
                };
              }
              if (applied.hasRichAlternatives) {
                return {
                  patches: [],
                  spanPatches: applied.appliedSpans,
                  confirmations: [],
                  pass2Chained: true,
                };
              }
            }
            return {
              patches: [],
              spanPatches: applied.appliedSpans,
              confirmations: [],
              pass2Chained: false,
            };
          }
        }
      }
    }

    // Pass 2 (or standalone when boundaries are already optimal): per-slot multi-option homophone polish
    const payload = buildOpenJevRequest(req, model, broadenToMultiAlt);
    if (!payload) return { patches: [], spanPatches: [], confirmations: [] };

    const pass2Post = await this.postOpenJev(baseUrl, payload, externalSignal);
    if (pass2Post === null) return null;
    if ('aborted' in pass2Post && pass2Post.aborted) return { aborted: true };
    const parsed = parseOpenJevResponseWithConfirmations(pass2Post.data, req, minConfidence);
    if (!parsed) return null;
    return { patches: parsed.patches, spanPatches: [], confirmations: parsed.confirmations };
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

    if (preference === 'openjev') {
      if (!hasSpans && getOpenJevTargetSlots(req, true).length === 0) {
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches: [],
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
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches: openjevRes.patches,
          ...(openjevRes.spanPatches.length > 0 ? { spanPatches: openjevRes.spanPatches } : {}),
          ...(openjevRes.confirmations.length > 0
            ? { confirmations: openjevRes.confirmations }
            : {}),
          ...(openjevRes.pass2Chained !== undefined ? { pass2Chained: openjevRes.pass2Chained } : {}),
        };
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

    if (autoCanTryOpenJev && (hasSpans || getOpenJevTargetSlots(req, true).length > 0)) {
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
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches: openjevRes.patches,
          ...(openjevRes.spanPatches.length > 0 ? { spanPatches: openjevRes.spanPatches } : {}),
          ...(openjevRes.confirmations.length > 0
            ? { confirmations: openjevRes.confirmations }
            : {}),
          ...(openjevRes.pass2Chained !== undefined ? { pass2Chained: openjevRes.pass2Chained } : {}),
        };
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

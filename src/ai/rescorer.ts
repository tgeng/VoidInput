import { DEFAULT_SETTINGS } from '../shared/constants';
import type {
  AIBackendUsed,
  BackendHealthStatus,
  RescorePatch,
  RescoreRequest,
  RescoreResponse,
  RescoreSpanPatch,
} from '../shared/types';
import { rescoreHeuristically } from './heuristic-rescorer';
import {
  buildOpenJevRequest,
  buildOpenJevSpanRequest,
  getOpenJevTargetSlots,
  parseOpenJevResponse,
  parseOpenJevSpanResponse,
} from './openjev';
import {
  buildRescorePrompt,
  extractJsonFromModelOutput,
  hasAmbiguousSegments,
  parseAndValidatePatches,
} from './prompt';

const DEFAULT_CHROME_TIMEOUT_MS = 1800;
const DEFAULT_OPENJEV_TIMEOUT_MS = 4500;
const DEFAULT_OLLAMA_TIMEOUT_MS = 1200;
const DEFAULT_HEALTH_TIMEOUT_MS = 600;
const DEFAULT_OLLAMA_COOLDOWN_MS = 30_000;
const DEFAULT_OPENJEV_COOLDOWN_MS = 30_000;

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

export function clearOllamaHealthCache(): void {
  ollamaNegativeCache.clear();
  openjevNegativeCache.clear();
}

export function clearOpenJevHealthCache(): void {
  openjevNegativeCache.clear();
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
}

function getChromeLanguageModel(): ChromeLanguageModelAPI | null {
  const g = globalThis as Record<string, unknown>;
  const direct = g.LanguageModel as ChromeLanguageModelAPI | undefined;
  if (direct && typeof direct.create === 'function') return direct;

  // Fallback for Chrome builds exposing `self.ai.languageModel`
  const aiNs = g.ai as { languageModel?: ChromeLanguageModelAPI } | undefined;
  if (aiNs?.languageModel && typeof aiNs.languageModel.create === 'function') {
    return aiNs.languageModel;
  }
  return null;
}

async function probeChromeBuiltin(): Promise<{ available: boolean; detail: string }> {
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
 * and local Ollama server health. Populates negative caches when servers are unreachable.
 */
export async function checkBackendHealth(
  ollamaUrl: string = DEFAULT_SETTINGS.ollamaUrl,
  ollamaModel: string = DEFAULT_SETTINGS.ollamaModel,
  openjevUrl: string = DEFAULT_SETTINGS.openjevUrl
): Promise<BackendHealthStatus> {
  const baseOllamaUrl = normalizeBaseUrl(ollamaUrl, DEFAULT_SETTINGS.ollamaUrl);
  const baseOpenJevUrl = normalizeBaseUrl(openjevUrl, DEFAULT_SETTINGS.openjevUrl);

  const [chromeProbe, openjevProbe, ollamaProbe] = await Promise.all([
    probeChromeBuiltin(),
    (async (): Promise<{ reachable: boolean; detail: string }> => {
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
          markOpenJevOffline(baseOpenJevUrl, DEFAULT_OPENJEV_COOLDOWN_MS);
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
        markOpenJevOffline(baseOpenJevUrl, DEFAULT_OPENJEV_COOLDOWN_MS);
        return {
          reachable: false,
          detail: err instanceof Error ? err.message : 'Unreachable',
        };
      }
    })(),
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
  if (chromeProbe.available) {
    activePreferred = 'chrome-builtin';
  } else if (openjevProbe.reachable) {
    activePreferred = 'openjev';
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
export class SemanticRescorer {
  private readonly chromeTimeoutMs: number;
  private readonly openjevTimeoutMs: number;
  private readonly openjevCooldownMs: number;
  private readonly ollamaTimeoutMs: number;
  private readonly ollamaCooldownMs: number;
  private chromeSession: ChromeLanguageModelSession | null = null;
  private chromeSessionApi: ChromeLanguageModelAPI | null = null;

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

  dispose(): void {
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

  private async runChromeBuiltin(
    prompt: string,
    req: RescoreRequest
  ): Promise<RescorePatch[] | null> {
    const probe = await probeChromeBuiltin();
    const lm = getChromeLanguageModel();
    if (!probe.available || !lm) return null;

    const controller = new AbortController();
    let clonedTurnSession: ChromeLanguageModelSession | null = null;
    try {
      if (!this.chromeSession || this.chromeSessionApi !== lm) {
        this.dispose();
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

      if (!isValidModelJson(rawOutput)) {
        return null;
      }
      return parseAndValidatePatches(rawOutput, req);
    } catch {
      // Reset base session on failure/timeout so next invocation creates a fresh session.
      this.dispose();
      return null;
    } finally {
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
    bypassCooldown: boolean
  ): Promise<RescorePatch[] | null> {
    if (typeof fetch !== 'function') return null;

    const baseUrl = normalizeBaseUrl(req.settings?.ollamaUrl);
    const model = req.settings?.ollamaModel || DEFAULT_SETTINGS.ollamaModel;

    if (!bypassCooldown && isOllamaInCooldown(baseUrl)) {
      return null;
    }

    const controller = new AbortController();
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

      if (!response.ok) {
        markOllamaOffline(baseUrl, this.ollamaCooldownMs);
        return null;
      }

      const data = (await response.json()) as { response?: string };
      markOllamaOnline(baseUrl);

      const rawOutput = typeof data?.response === 'string' ? data.response : '';
      if (!isValidModelJson(rawOutput)) {
        return null;
      }
      return parseAndValidatePatches(rawOutput, req);
    } catch {
      markOllamaOffline(baseUrl, this.ollamaCooldownMs);
      return null;
    }
  }

  private async postOpenJev(
    baseUrl: string,
    payload: unknown
  ): Promise<unknown | null> {
    const controller = new AbortController();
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

      if (!response.ok) {
        markOpenJevOffline(baseUrl, this.openjevCooldownMs);
        return null;
      }

      const data = (await response.json()) as unknown;
      markOpenJevOnline(baseUrl);
      return data;
    } catch {
      markOpenJevOffline(baseUrl, this.openjevCooldownMs);
      return null;
    }
  }

  private async runOpenJev(
    req: RescoreRequest,
    bypassCooldown: boolean,
    broadenToMultiAlt: boolean
  ): Promise<{ patches: RescorePatch[]; spanPatches: RescoreSpanPatch[] } | null> {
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
        const spanData = await this.postOpenJev(baseUrl, spanPayload);
        if (spanData === null) return null;
        const spanPatches = parseOpenJevSpanResponse(spanData, req, minConfidence);
        if (spanPatches === null) return null;
        if (spanPatches.length > 0) {
          return { patches: [], spanPatches };
        }
      }
    }

    // Pass 2 (or standalone when boundaries are already optimal): per-slot 8-option homophone polish
    const payload = buildOpenJevRequest(req, model, broadenToMultiAlt);
    if (!payload) return { patches: [], spanPatches: [] };

    const data = await this.postOpenJev(baseUrl, payload);
    if (data === null) return null;
    const patches = parseOpenJevResponse(data, req, minConfidence);
    if (patches === null) return null;
    return { patches, spanPatches: [] };
  }

  async rescore(req: RescoreRequest): Promise<RescoreResponse> {
    const start = performance.now();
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
      const openjevRes = await this.runOpenJev(req, true, true);
      if (openjevRes !== null) {
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches: openjevRes.patches,
          ...(openjevRes.spanPatches.length > 0 ? { spanPatches: openjevRes.spanPatches } : {}),
        };
      }
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: rescoreHeuristically(req),
      };
    }

    const openjevConfigured = Boolean(req.settings?.openjevUrl);
    const openjevBaseUrl = openjevConfigured
      ? normalizeBaseUrl(req.settings?.openjevUrl, DEFAULT_SETTINGS.openjevUrl)
      : '';
    const autoCanTryOpenJev =
      preference === 'auto' && openjevConfigured && !isOpenJevInCooldown(openjevBaseUrl);

    if (autoCanTryOpenJev && (hasSpans || getOpenJevTargetSlots(req, true).length > 0)) {
      const openjevRes = await this.runOpenJev(req, false, true);
      if (openjevRes !== null) {
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: Math.max(0, Math.round(performance.now() - start)),
          patches: openjevRes.patches,
          ...(openjevRes.spanPatches.length > 0 ? { spanPatches: openjevRes.spanPatches } : {}),
        };
      }
    }

    // Fast path: if no unlocked uncertain slots exist, avoid SLM latency completely.
    if (!hasAmbiguousSegments(req) || preference === 'heuristic') {
      const patches = rescoreHeuristically(req);
      return {
        requestId: req.requestId,
        backendUsed: 'heuristic',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches,
      };
    }

    const prompt = buildRescorePrompt(req);

    if (preference === 'chrome-builtin') {
      const patches = await this.runChromeBuiltin(prompt, req);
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
      const patches = await this.runOllama(prompt, req, true);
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
    const chromePatches = await this.runChromeBuiltin(prompt, req);
    if (chromePatches !== null) {
      return {
        requestId: req.requestId,
        backendUsed: 'chrome-builtin',
        latencyMs: Math.max(0, Math.round(performance.now() - start)),
        patches: chromePatches,
      };
    }

    const ollamaPatches = await this.runOllama(prompt, req, false);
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

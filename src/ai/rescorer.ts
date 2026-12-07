import { DEFAULT_SETTINGS } from '../shared/constants';
import type {
  AIBackendUsed,
  BackendHealthStatus,
  RescorePatch,
  RescoreRequest,
  RescoreResponse,
} from '../shared/types';
import { rescoreHeuristically } from './heuristic-rescorer';
import {
  buildRescorePrompt,
  extractJsonFromModelOutput,
  hasAmbiguousSegments,
  parseAndValidatePatches,
} from './prompt';

const DEFAULT_CHROME_TIMEOUT_MS = 1800;
const DEFAULT_OLLAMA_TIMEOUT_MS = 1200;
const DEFAULT_HEALTH_TIMEOUT_MS = 600;
const DEFAULT_OLLAMA_COOLDOWN_MS = 30_000;

interface ChromeLanguageModelSession {
  prompt: (input: string, options?: { signal?: AbortSignal }) => Promise<string>;
  clone?: (options?: { signal?: AbortSignal }) => Promise<ChromeLanguageModelSession>;
  destroy?: () => void;
}

interface ChromeLanguageModelAPI {
  availability?: () => Promise<string>;
  capabilities?: () => Promise<{ available?: string }>;
  create: (options?: Record<string, unknown>) => Promise<ChromeLanguageModelSession>;
}

export interface SemanticRescorerOptions {
  chromeTimeoutMs?: number;
  ollamaTimeoutMs?: number;
  ollamaCooldownMs?: number;
}

/** Shared negative-cache map: normalized ollama base URL -> cooldown expiry timestamp (ms). */
const ollamaNegativeCache = new Map<string, number>();

export function clearOllamaHealthCache(): void {
  ollamaNegativeCache.clear();
}

function normalizeBaseUrl(url?: string): string {
  const raw = (url || DEFAULT_SETTINGS.ollamaUrl).trim();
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
      const status = await lm.availability();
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
 * Probe Chrome Built-in Gemini Nano (`LanguageModel`) and local Ollama server health.
 * Populates the Ollama negative cache when Ollama is unreachable so `auto` mode
 * incurs zero delay on subsequent clauses.
 */
export async function checkBackendHealth(
  ollamaUrl: string = DEFAULT_SETTINGS.ollamaUrl,
  ollamaModel: string = DEFAULT_SETTINGS.ollamaModel
): Promise<BackendHealthStatus> {
  const baseUrl = normalizeBaseUrl(ollamaUrl);

  const [chromeProbe, ollamaProbe] = await Promise.all([
    probeChromeBuiltin(),
    (async (): Promise<{ reachable: boolean; detail: string }> => {
      if (typeof fetch !== 'function') {
        return { reachable: false, detail: 'fetch unavailable' };
      }
      const controller = new AbortController();
      try {
        const res = await withTimeout(
          fetch(`${baseUrl}/api/tags`, {
            method: 'GET',
            signal: controller.signal,
          }),
          DEFAULT_HEALTH_TIMEOUT_MS,
          controller
        );
        if (!res.ok) {
          markOllamaOffline(baseUrl, DEFAULT_OLLAMA_COOLDOWN_MS);
          return { reachable: false, detail: `HTTP ${res.status}` };
        }
        const data = (await res.json()) as {
          models?: Array<{ name?: string; model?: string }>;
        };
        markOllamaOnline(baseUrl);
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
        markOllamaOffline(baseUrl, DEFAULT_OLLAMA_COOLDOWN_MS);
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
  } else if (ollamaProbe.reachable) {
    activePreferred = 'ollama';
  }

  return {
    chromeBuiltinAvailable: chromeProbe.available,
    chromeBuiltinDetail: chromeProbe.detail,
    ollamaReachable: ollamaProbe.reachable,
    ollamaDetail: ollamaProbe.detail,
    activePreferred,
  };
}

/**
 * Layer 2 Unified Semantic Rescorer with pluggable local backends:
 * - `chrome-builtin` (Chrome LanguageModel / Gemini Nano with stateless `clone()` reuse)
 * - `ollama` (local Ollama `/api/generate`)
 * - `heuristic` (zero-dependency instant bidirectional rules)
 */
export class SemanticRescorer {
  private readonly chromeTimeoutMs: number;
  private readonly ollamaTimeoutMs: number;
  private readonly ollamaCooldownMs: number;
  private chromeSession: ChromeLanguageModelSession | null = null;
  private chromeSessionApi: ChromeLanguageModelAPI | null = null;

  constructor(options: SemanticRescorerOptions = {}) {
    this.chromeTimeoutMs = options.chromeTimeoutMs ?? DEFAULT_CHROME_TIMEOUT_MS;
    this.ollamaTimeoutMs = options.ollamaTimeoutMs ?? DEFAULT_OLLAMA_TIMEOUT_MS;
    this.ollamaCooldownMs = options.ollamaCooldownMs ?? DEFAULT_OLLAMA_COOLDOWN_MS;
  }

  resetNegativeCache(): void {
    clearOllamaHealthCache();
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
          lm.create(),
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

  async rescore(req: RescoreRequest): Promise<RescoreResponse> {
    const start = performance.now();
    const preference = req.settings?.aiBackend ?? 'auto';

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

    // 'auto': chrome-builtin -> ollama (skip if in negative cooldown) -> heuristic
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

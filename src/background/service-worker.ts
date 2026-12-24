import {
  getHeuristicEnglishLexicon,
  rescoreHeuristically,
  setHeuristicEnglishLexicon,
} from '../ai/heuristic-rescorer';
import { SemanticRescorer, checkBackendHealth } from '../ai/rescorer';
import type { LexiconData } from '../shared/types';
import type { RuntimeMessage, RuntimeResponseMap } from '../shared/messages';
import { loadSettings } from '../shared/storage';

export const rescorer = new SemanticRescorer();
const inFlightByClauseKey = new Map<string, AbortController>();

let heuristicLexiconLoadPromise: Promise<LexiconData['english'] | undefined> | null = null;

async function ensureHeuristicEnglishLexicon(): Promise<LexiconData['english'] | undefined> {
  const existing = getHeuristicEnglishLexicon();
  if (existing) return existing;
  if (!heuristicLexiconLoadPromise) {
    heuristicLexiconLoadPromise = (async () => {
      try {
        if (
          typeof chrome !== 'undefined' &&
          typeof chrome.runtime?.id === 'string' &&
          typeof chrome.runtime?.getURL === 'function' &&
          typeof fetch === 'function'
        ) {
          const lexiconUrl = chrome.runtime.getURL('data/lexicon.json');
          if (typeof lexiconUrl === 'string' && lexiconUrl.startsWith('chrome-extension://')) {
            const res = await fetch(lexiconUrl);
            if (res.ok) {
              const data = (await res.json()) as Partial<LexiconData>;
              if (data.english) {
                setHeuristicEnglishLexicon(data.english);
                return data.english;
              }
            }
          }
        }
      } catch {
        // Ignore unavailable lexicon in non-extension test environments
      }
      return undefined;
    })();
  }
  return heuristicLexiconLoadPromise;
}

export function clearInFlightRescores(): void {
  for (const controller of inFlightByClauseKey.values()) {
    controller.abort();
  }
  inFlightByClauseKey.clear();
  rescorer.cancelQueuedOpenJev(true);
}

const HANDLED_MESSAGE_TYPES = new Set<RuntimeMessage['type']>([
  'RESCORE_CLAUSE',
  'CANCEL_RESCORE',
  'LOG_CORRECTION',
  'GET_BACKEND_STATUS',
  'SETTINGS_UPDATED',
]);

function buildLoopbackCorrectionsUrl(rawUrl: string): string | null {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:') return null;
    const host = parsed.hostname.toLowerCase();
    if (host !== '127.0.0.1' && host !== 'localhost' && host !== '::1' && host !== '[::1]') {
      return null;
    }
    return new URL('/v1/corrections', parsed.origin).toString();
  } catch {
    return null;
  }
}

function getSenderScopePrefix(sender?: chrome.runtime.MessageSender): string {
  const tabPart = typeof sender?.tab?.id === 'number' ? sender.tab.id : 'default';
  const framePart = typeof sender?.frameId === 'number' ? sender.frameId : 0;
  return `${tabPart}:${framePart}:`;
}

function isHandledRuntimeMessage(msg: unknown): msg is RuntimeMessage {
  if (!msg || typeof msg !== 'object') return false;
  const type = (msg as { type?: unknown }).type;
  return typeof type === 'string' && HANDLED_MESSAGE_TYPES.has(type as RuntimeMessage['type']);
}

async function broadcastToTabs(message: RuntimeMessage): Promise<void> {
  if (typeof chrome === 'undefined' || !chrome.tabs?.query || !chrome.tabs?.sendMessage) {
    return;
  }
  const tabs = await chrome.tabs.query({});
  await Promise.allSettled(
    tabs.map((tab) => {
      if (typeof tab.id !== 'number') return Promise.resolve();
      return Promise.resolve(chrome.tabs.sendMessage(tab.id, message)).catch(() => undefined);
    })
  );
}

/** Handle background-targeted runtime messages from content scripts and UI pages. */
export async function handleRuntimeMessage(
  message: RuntimeMessage,
  sender?: chrome.runtime.MessageSender
): Promise<
  | RuntimeResponseMap['RESCORE_CLAUSE']
  | RuntimeResponseMap['CANCEL_RESCORE']
  | RuntimeResponseMap['LOG_CORRECTION']
  | RuntimeResponseMap['GET_BACKEND_STATUS']
  | RuntimeResponseMap['SETTINGS_UPDATED']
  | null
> {
  switch (message.type) {
    case 'RESCORE_CLAUSE': {
      const clauseId = message.payload.clauseId;
      const clauseKey = clauseId ? `${getSenderScopePrefix(sender)}${clauseId}` : null;
      let controller: AbortController | undefined;
      if (clauseKey) {
        const prev = inFlightByClauseKey.get(clauseKey);
        if (prev) {
          prev.abort();
        }
        rescorer.cancelOpenJevByKey(clauseKey);
        controller = new AbortController();
        inFlightByClauseKey.set(clauseKey, controller);
      }
      try {
        if (message.payload.settings?.aiBackend === 'heuristic') {
          await ensureHeuristicEnglishLexicon();
        }
        const res = await rescorer.rescore(
          message.payload,
          controller?.signal,
          clauseKey ?? undefined
        );
        if (res.backendUsed === 'heuristic' && !getHeuristicEnglishLexicon()) {
          const englishLexicon = await ensureHeuristicEnglishLexicon();
          if (englishLexicon) {
            return {
              ...res,
              patches: rescoreHeuristically(message.payload, { englishLexicon }),
            };
          }
        }
        return res;
      } catch {
        if (controller?.signal.aborted) {
          return {
            requestId: message.payload.requestId,
            backendUsed: 'openjev',
            latencyMs: 0,
            patches: [],
            aborted: true,
          };
        }
        const englishLexicon = await ensureHeuristicEnglishLexicon();
        return {
          requestId: message.payload.requestId,
          backendUsed: 'heuristic',
          latencyMs: 0,
          patches: rescoreHeuristically(message.payload, { englishLexicon }),
        };
      } finally {
        if (clauseKey && controller && inFlightByClauseKey.get(clauseKey) === controller) {
          inFlightByClauseKey.delete(clauseKey);
        }
      }
    }

    case 'CANCEL_RESCORE': {
      const clauseId = message.payload?.clauseId;
      const prefix = getSenderScopePrefix(sender);
      if (clauseId) {
        const clauseKey = `${prefix}${clauseId}`;
        const prev = inFlightByClauseKey.get(clauseKey);
        if (prev) {
          inFlightByClauseKey.delete(clauseKey);
          prev.abort();
        }
        rescorer.cancelOpenJevByKey(clauseKey);
      } else {
        for (const [k, ctrl] of Array.from(inFlightByClauseKey.entries())) {
          if (k.startsWith(prefix)) {
            inFlightByClauseKey.delete(k);
            ctrl.abort();
          }
        }
        rescorer.cancelOpenJevByPrefix(prefix);
      }
      return { ok: true };
    }

    case 'LOG_CORRECTION': {
      if (sender?.tab?.incognito) {
        return { ok: false };
      }
      const settings = await loadSettings();
      if (!settings.logCorrections) {
        return { ok: false };
      }
      const correctionsUrl = buildLoopbackCorrectionsUrl((settings.openjevUrl || '').trim());
      if (!correctionsUrl || typeof fetch !== 'function') {
        return { ok: false };
      }
      try {
        const res = await fetch(correctionsUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(message.payload),
          redirect: 'error',
          credentials: 'omit',
          signal:
            typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function'
              ? AbortSignal.timeout(1500)
              : undefined,
        });
        return { ok: res.ok };
      } catch {
        return { ok: false };
      }
    }

    case 'GET_BACKEND_STATUS': {
      let ollamaUrl = message.payload?.ollamaUrl;
      let ollamaModel = message.payload?.ollamaModel;
      let openjevUrl = message.payload?.openjevUrl;
      if (!ollamaUrl || !ollamaModel || !openjevUrl) {
        const settings = await loadSettings();
        ollamaUrl = ollamaUrl || settings.ollamaUrl;
        ollamaModel = ollamaModel || settings.ollamaModel;
        openjevUrl = openjevUrl || settings.openjevUrl;
      }
      return checkBackendHealth(ollamaUrl, ollamaModel, openjevUrl);
    }

    case 'SETTINGS_UPDATED': {
      rescorer.resetNegativeCache();
      await broadcastToTabs(message);
      return { ok: true };
    }

    default:
      return null;
  }
}

/** Handle Chrome keyboard command shortcuts declared in manifest.json. */
export async function handleCommand(command: string): Promise<void> {
  if (command !== 'toggle_ime') return;
  if (typeof chrome === 'undefined' || !chrome.tabs?.query || !chrome.tabs?.sendMessage) {
    return;
  }
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  const activeTab = tabs[0];
  if (typeof activeTab?.id !== 'number') return;

  let nextActive: boolean | undefined;
  try {
    const state = (await chrome.tabs.sendMessage(activeTab.id, {
      type: 'GET_TAB_IME_STATE',
    })) as { active?: unknown } | undefined;
    if (typeof state?.active === 'boolean') {
      nextActive = !state.active;
    }
  } catch {
    // Fall back to implicit toggle if querying active frame fails
  }

  const msg: RuntimeMessage =
    nextActive !== undefined
      ? { type: 'TOGGLE_TAB_IME_STATE', payload: { active: nextActive } }
      : { type: 'TOGGLE_TAB_IME_STATE' };
  await Promise.resolve(chrome.tabs.sendMessage(activeTab.id, msg)).catch(() => undefined);
}

/** Register Manifest V3 event listeners when running inside a Chrome extension context. */
export function registerServiceWorkerListeners(): void {
  if (typeof chrome === 'undefined') return;

  chrome.runtime?.onMessage?.addListener((message, sender, sendResponse) => {
    if (!isHandledRuntimeMessage(message)) {
      return false;
    }
    void handleRuntimeMessage(message, sender).then((response) => {
      sendResponse(response);
    });
    return true;
  });

  chrome.commands?.onCommand?.addListener((command) => {
    void handleCommand(command);
  });
}

registerServiceWorkerListeners();

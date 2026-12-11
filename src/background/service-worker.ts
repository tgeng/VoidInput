import { rescoreHeuristically } from '../ai/heuristic-rescorer';
import { SemanticRescorer, checkBackendHealth } from '../ai/rescorer';
import type { RuntimeMessage, RuntimeResponseMap } from '../shared/messages';
import { loadSettings } from '../shared/storage';

export const rescorer = new SemanticRescorer();
const inFlightByClauseKey = new Map<string, AbortController>();

export function clearInFlightRescores(): void {
  for (const controller of inFlightByClauseKey.values()) {
    controller.abort();
  }
  inFlightByClauseKey.clear();
  rescorer.cancelQueuedOpenJev(true);
}

const HANDLED_MESSAGE_TYPES = new Set<RuntimeMessage['type']>([
  'RESCORE_CLAUSE',
  'GET_BACKEND_STATUS',
  'SETTINGS_UPDATED',
]);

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
  | RuntimeResponseMap['GET_BACKEND_STATUS']
  | RuntimeResponseMap['SETTINGS_UPDATED']
  | null
> {
  switch (message.type) {
    case 'RESCORE_CLAUSE': {
      const clauseId = message.payload.clauseId;
      const clauseKey = clauseId
        ? `${typeof sender?.tab?.id === 'number' ? sender.tab.id : 'default'}:${typeof sender?.frameId === 'number' ? sender.frameId : 0}:${clauseId}`
        : null;
      let controller: AbortController | undefined;
      if (clauseKey) {
        const prev = inFlightByClauseKey.get(clauseKey);
        if (prev) {
          prev.abort();
        }
        controller = new AbortController();
        inFlightByClauseKey.set(clauseKey, controller);
      }
      try {
        return await rescorer.rescore(
          message.payload,
          controller?.signal,
          clauseKey ?? undefined
        );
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
        return {
          requestId: message.payload.requestId,
          backendUsed: 'heuristic',
          latencyMs: 0,
          patches: rescoreHeuristically(message.payload),
        };
      } finally {
        if (clauseKey && controller && inFlightByClauseKey.get(clauseKey) === controller) {
          inFlightByClauseKey.delete(clauseKey);
        }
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
  if (command !== '_execute_toggle') return;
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

import { rescoreHeuristically } from '../ai/heuristic-rescorer';
import { SemanticRescorer, checkBackendHealth } from '../ai/rescorer';
import type { RuntimeMessage, RuntimeResponseMap } from '../shared/messages';
import { loadSettings } from '../shared/storage';

export const rescorer = new SemanticRescorer();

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
  message: RuntimeMessage
): Promise<
  | RuntimeResponseMap['RESCORE_CLAUSE']
  | RuntimeResponseMap['GET_BACKEND_STATUS']
  | RuntimeResponseMap['SETTINGS_UPDATED']
  | null
> {
  switch (message.type) {
    case 'RESCORE_CLAUSE': {
      try {
        return await rescorer.rescore(message.payload);
      } catch {
        return {
          requestId: message.payload.requestId,
          backendUsed: 'heuristic',
          latencyMs: 0,
          patches: rescoreHeuristically(message.payload),
        };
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

  const msg: RuntimeMessage = { type: 'TOGGLE_TAB_IME_STATE' };
  await Promise.resolve(chrome.tabs.sendMessage(activeTab.id, msg)).catch(() => undefined);
}

/** Register Manifest V3 event listeners when running inside a Chrome extension context. */
export function registerServiceWorkerListeners(): void {
  if (typeof chrome === 'undefined') return;

  chrome.runtime?.onMessage?.addListener((message, _sender, sendResponse) => {
    if (!isHandledRuntimeMessage(message)) {
      return false;
    }
    void handleRuntimeMessage(message).then((response) => {
      sendResponse(response);
    });
    return true;
  });

  chrome.commands?.onCommand?.addListener((command) => {
    void handleCommand(command);
  });
}

registerServiceWorkerListeners();

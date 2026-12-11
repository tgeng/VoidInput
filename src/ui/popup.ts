import { SHUANGPIN_SCHEMES, isShuangpinSchemeId } from '../core/shuangpin';
import type { RuntimeMessage, RuntimeResponseMap, TabImeStateSnapshot } from '../shared/messages';
import { getSiteState, loadSettings, saveSettings, setSiteState } from '../shared/storage';
import type { ActivationMode, BackendHealthStatus, VoidInputSettings } from '../shared/types';

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing DOM element #${id}`);
  }
  return el as T;
}

const modePillEl = byId<HTMLSpanElement>('modePill');
const scopeKindTagEl = byId<HTMLSpanElement>('scopeKindTag');
const scopeKeyTextEl = byId<HTMLDivElement>('scopeKeyText');
const pageTitleTextEl = byId<HTMLDivElement>('pageTitleText');
const scopeNoticeEl = byId<HTMLDivElement>('scopeNotice');
const toggleSwitchEl = byId<HTMLInputElement>('toggleSwitch');
const schemeBadgeEl = byId<HTMLSpanElement>('schemeBadge');
const popupSchemeSelectEl = byId<HTMLSelectElement>('popupSchemeSelect');
const hotwordCountEl = byId<HTMLSpanElement>('hotwordCount');
const hotwordDetailEl = byId<HTMLDivElement>('hotwordDetail');
const backendDotEl = byId<HTMLSpanElement>('backendDot');
const backendLabelEl = byId<HTMLSpanElement>('backendLabel');
const backendDetailEl = byId<HTMLDivElement>('backendDetail');
const openOptionsBtn = byId<HTMLButtonElement>('openOptionsBtn');
const toggleTipsBtn = byId<HTMLButtonElement>('toggleTipsBtn');
const copyDebugLogBtn = byId<HTMLButtonElement>('copyDebugLogBtn');
const tipsDrawerEl = byId<HTMLElement>('tipsDrawer');

let currentTabId: number | null = null;
let currentScopeKey: string | null = null;
let currentIsPwa = false;
let currentTitle = '';
let contentConnected = false;

function formatModeLabel(mode: ActivationMode): string {
  switch (mode) {
    case 'active':
      return '中文 · 混输';
    case 'bypassed':
      return '🔒 密码绕过';
    case 'inactive':
    default:
      return 'EN 直通';
  }
}

function formatBackendName(name?: string): string {
  switch (name) {
    case 'chrome-builtin':
      return 'Gemini Nano';
    case 'openjev':
      return '本地 OpenJev';
    case 'ollama':
      return '本地 Ollama';
    case 'heuristic':
      return '本地启发式';
    default:
      return '未知';
  }
}

function deriveScopeFromUrl(rawUrl?: string): { scopeKey: string; injectable: boolean } {
  if (!rawUrl) {
    return { scopeKey: 'unavailable://unknown', injectable: false };
  }
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return { scopeKey: parsed.origin, injectable: true };
    }
    if (parsed.protocol === 'file:') {
      return { scopeKey: `file://${parsed.pathname}`, injectable: true };
    }
    return { scopeKey: `${parsed.protocol}//${parsed.host || 'restricted'}`, injectable: false };
  } catch {
    return { scopeKey: 'unavailable://invalid', injectable: false };
  }
}

async function sendTabMessage<
  T extends 'GET_TAB_IME_STATE' | 'TOGGLE_TAB_IME_STATE' | 'GET_DEBUG_LOG'
>(
  tabId: number,
  message: Extract<RuntimeMessage, { type: T }>
): Promise<RuntimeResponseMap[T]> {
  return chrome.tabs.sendMessage(tabId, message) as Promise<RuntimeResponseMap[T]>;
}

async function sendRuntimeMessage<T extends 'GET_BACKEND_STATUS'>(
  message: Extract<RuntimeMessage, { type: T }>
): Promise<RuntimeResponseMap[T]> {
  return chrome.runtime.sendMessage(message) as Promise<RuntimeResponseMap[T]>;
}

function applySnapshot(snapshot: TabImeStateSnapshot): void {
  currentScopeKey = snapshot.scopeKey;
  currentIsPwa = snapshot.isPwa;
  currentTitle = snapshot.pageTitle;

  modePillEl.dataset.mode = snapshot.mode;
  modePillEl.textContent = formatModeLabel(snapshot.mode);

  const isPwaScope = snapshot.isPwa || snapshot.scopeKey.startsWith('pwa://');
  scopeKindTagEl.textContent = isPwaScope ? '独立 PWA' : '当前网页';
  scopeKeyTextEl.textContent = snapshot.scopeKey;
  scopeKeyTextEl.title = snapshot.scopeKey;
  pageTitleTextEl.textContent = snapshot.pageTitle || '未命名页面';
  pageTitleTextEl.title = snapshot.pageTitle || '';

  toggleSwitchEl.disabled = false;
  toggleSwitchEl.checked = snapshot.active;

  hotwordCountEl.textContent = String(snapshot.hotwordCount ?? 0);
  hotwordDetailEl.textContent =
    snapshot.hotwordCount > 0 ? '已注入 Layer 0/1 词表' : '当前页面暂无新增专有词';

  if (snapshot.lastBackend) {
    const latency =
      typeof snapshot.lastLatencyMs === 'number' ? ` · ${Math.round(snapshot.lastLatencyMs)}ms` : '';
    backendDetailEl.textContent = `最近推理: ${formatBackendName(snapshot.lastBackend)}${latency}`;
  }
}

function renderBackendHealth(health: BackendHealthStatus, settings: VoidInputSettings): void {
  const preferred = settings.aiBackend === 'auto' ? health.activePreferred : settings.aiBackend;
  backendLabelEl.textContent = formatBackendName(preferred);

  if (preferred === 'chrome-builtin') {
    backendDotEl.dataset.state = health.chromeBuiltinAvailable ? 'ok' : 'warn';
    backendDetailEl.textContent = health.chromeBuiltinDetail || 'Chrome 内置 AI';
  } else if (preferred === 'openjev') {
    backendDotEl.dataset.state = health.openjevReachable ? 'ok' : 'warn';
    backendDetailEl.textContent = health.openjevDetail || settings.openjevModel;
  } else if (preferred === 'ollama') {
    backendDotEl.dataset.state = health.ollamaReachable ? 'ok' : 'warn';
    backendDetailEl.textContent = health.ollamaDetail || settings.ollamaModel;
  } else {
    backendDotEl.dataset.state = 'ok';
    backendDetailEl.textContent = '纯本地词法与同形词启发式';
  }
}

async function initPopup(): Promise<void> {
  const versionBadgeEl = document.getElementById('versionBadge');
  if (versionBadgeEl && typeof chrome !== 'undefined' && chrome.runtime?.getManifest) {
    versionBadgeEl.textContent = `v${chrome.runtime.getManifest().version}`;
  }
  const settings = await loadSettings();
  const activeScheme = isShuangpinSchemeId(settings.pinyinScheme)
    ? settings.pinyinScheme
    : 'xiaohe';
  popupSchemeSelectEl.value = activeScheme;
  schemeBadgeEl.textContent = SHUANGPIN_SCHEMES[activeScheme].shortName;

  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  const activeTab = tabs[0];
  currentTabId = activeTab?.id ?? null;

  if (currentTabId !== null) {
    try {
      const snapshot = await sendTabMessage(currentTabId, { type: 'GET_TAB_IME_STATE' });
      contentConnected = true;
      scopeNoticeEl.hidden = true;
      applySnapshot(snapshot);
    } catch {
      contentConnected = false;
      const derived = deriveScopeFromUrl(activeTab?.url);
      currentScopeKey = derived.scopeKey;
      currentTitle = activeTab?.title ?? '';

      scopeKindTagEl.textContent = derived.injectable ? '网页域（未就绪）' : '受限页面';
      scopeKeyTextEl.textContent = derived.scopeKey;
      pageTitleTextEl.textContent = currentTitle;

      if (derived.injectable) {
        const storedActive = await getSiteState(derived.scopeKey, settings.defaultActive);
        toggleSwitchEl.disabled = false;
        toggleSwitchEl.checked = storedActive;
        modePillEl.dataset.mode = storedActive ? 'active' : 'inactive';
        modePillEl.textContent = storedActive ? '中文 · 混输' : 'EN 直通';
        scopeNoticeEl.hidden = false;
        scopeNoticeEl.textContent =
          '内容脚本尚未在此标签页激活（可能刚安装或需刷新页面），开关将先写入本地站点记忆。';
      } else {
        toggleSwitchEl.disabled = true;
        toggleSwitchEl.checked = false;
        modePillEl.dataset.mode = 'inactive';
        modePillEl.textContent = '不可注入';
        scopeNoticeEl.hidden = false;
        scopeNoticeEl.textContent =
          '浏览器内置页或扩展页受安全策略限制，请在普通网页或本地测试场中使用忘筌。';
      }
    }
  }

  // Query service worker for Layer 2 backend health
  try {
    const health = await sendRuntimeMessage({
      type: 'GET_BACKEND_STATUS',
      payload: {
        ollamaUrl: settings.ollamaUrl,
        ollamaModel: settings.ollamaModel,
        openjevUrl: settings.openjevUrl,
        openjevModel: settings.openjevModel,
      },
    });
    renderBackendHealth(health, settings);
  } catch {
    backendDotEl.dataset.state = 'warn';
    backendLabelEl.textContent = formatBackendName(settings.aiBackend === 'auto' ? 'heuristic' : settings.aiBackend);
    backendDetailEl.textContent = '后台服务暂未响应（可进入设置页检测）';
  }
}

popupSchemeSelectEl.addEventListener('change', async () => {
  const scheme = isShuangpinSchemeId(popupSchemeSelectEl.value)
    ? popupSchemeSelectEl.value
    : 'xiaohe';
  schemeBadgeEl.textContent = SHUANGPIN_SCHEMES[scheme].shortName;
  const next = await saveSettings({ pinyinScheme: scheme });
  if (typeof chrome !== 'undefined' && chrome.runtime?.sendMessage) {
    try {
      const msg: RuntimeMessage = { type: 'SETTINGS_UPDATED', payload: next };
      await chrome.runtime.sendMessage(msg);
    } catch {
      // Ignore if background worker is unavailable
    }
  }
});

toggleSwitchEl.addEventListener('change', async () => {
  const nextActive = toggleSwitchEl.checked;

  if (currentTabId !== null && contentConnected) {
    try {
      const updated = await sendTabMessage(currentTabId, {
        type: 'TOGGLE_TAB_IME_STATE',
        payload: { active: nextActive },
      });
      applySnapshot(updated);
      return;
    } catch {
      // Fallback to direct storage persistence below
    }
  }

  if (currentScopeKey) {
    await setSiteState(currentScopeKey, {
      active: nextActive,
      title: currentTitle || undefined,
      isPwa: currentIsPwa || currentScopeKey.startsWith('pwa://'),
    });
    modePillEl.dataset.mode = nextActive ? 'active' : 'inactive';
    modePillEl.textContent = nextActive ? '中文 · 混输' : 'EN 直通';
  }
});

openOptionsBtn.addEventListener('click', () => {
  void chrome.runtime.openOptionsPage();
});

toggleTipsBtn.addEventListener('click', () => {
  tipsDrawerEl.hidden = !tipsDrawerEl.hidden;
});

copyDebugLogBtn.addEventListener('click', async () => {
  const defaultLabel = '复制调试日志（反馈光标/选词问题）';
  if (currentTabId === null || !contentConnected) {
    copyDebugLogBtn.textContent = '当前页面未激活内容脚本（请先刷新页面）';
    setTimeout(() => {
      copyDebugLogBtn.textContent = defaultLabel;
    }, 2200);
    return;
  }
  try {
    const log = await sendTabMessage(currentTabId, { type: 'GET_DEBUG_LOG' });
    const header = [
      `VoidInput Debug Log v${log.version}`,
      `scope: ${log.scopeKey}`,
      `editor: ${log.editorTag} (contentEditable=${log.isContentEditable}) active=${log.active}`,
      `events (${log.events.length}):`,
      ...(log.events.length > 0 ? log.events : ['(empty — 请先复现问题后再点复制)']),
    ].join('\n');
    await navigator.clipboard.writeText(header);
    copyDebugLogBtn.textContent = `已复制 ${log.events.length} 条调试轨迹 ✓`;
  } catch {
    copyDebugLogBtn.textContent = '复制失败（请检查剪贴板权限或刷新页面）';
  }
  setTimeout(() => {
    copyDebugLogBtn.textContent = defaultLabel;
  }, 2200);
});

void initPopup();

import type { RuntimeMessage, RuntimeResponseMap } from '../shared/messages';
import {
  deleteSiteState,
  loadSettings,
  loadSiteStates,
  saveSettings,
  setSiteState,
} from '../shared/storage';
import { isInputSchemeId } from '../core/shuangpin';
import {
  FUZZY_PINYIN_RULES,
  normalizeFuzzyPinyinRules,
  type FuzzyPinyinRuleId,
} from '../core/fuzzy-pinyin';
import type {
  AIBackendPreference,
  BackendHealthStatus,
  CaretIndicatorStyle,
  InputSchemeId,
  SiteStateMap,
  ToggleHotkey,
  VoidInputSettings,
} from '../shared/types';

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing DOM element #${id}`);
  }
  return el as T;
}

const saveBadgeEl = byId<HTMLSpanElement>('saveBadge');
const pinyinSchemeEl = byId<HTMLSelectElement>('pinyinScheme');
const fuzzyPinyinGridEl = byId<HTMLDivElement>('fuzzyPinyinGrid');
const clearFuzzyPinyinBtnEl = byId<HTMLButtonElement>('clearFuzzyPinyinBtn');
const defaultActiveEl = byId<HTMLInputElement>('defaultActive');
const enableGoogleDocsEl = byId<HTMLInputElement>('enableGoogleDocs');
const toggleHotkeyEl = byId<HTMLSelectElement>('toggleHotkey');
const secondaryHotkeyEl = byId<HTMLSelectElement>('secondaryHotkey');
const reselectHotkeyEl = byId<HTMLInputElement>('reselectHotkey');
const resetReselectHotkeyBtn = byId<HTMLButtonElement>('resetReselectHotkeyBtn');
const caretIndicatorStyleEl = byId<HTMLSelectElement>('caretIndicatorStyle');
const autoSpaceCjkLatinEl = byId<HTMLInputElement>('autoSpaceCjkLatin');
const autoPunctuationEl = byId<HTMLInputElement>('autoPunctuation');
const aiBackendEl = byId<HTMLSelectElement>('aiBackend');
const openjevUrlEl = byId<HTMLInputElement>('openjevUrl');
const openjevModelEl = byId<HTMLInputElement>('openjevModel');
const openjevMinConfidenceEl = byId<HTMLInputElement>('openjevMinConfidence');
const logCorrectionsEl = byId<HTMLInputElement>('logCorrections');
const ollamaUrlEl = byId<HTMLInputElement>('ollamaUrl');
const ollamaModelEl = byId<HTMLInputElement>('ollamaModel');
const rescoreDelayMsEl = byId<HTMLInputElement>('rescoreDelayMs');
const customHotwordsEl = byId<HTMLTextAreaElement>('customHotwords');
const saveHotwordsBtn = byId<HTMLButtonElement>('saveHotwordsBtn');
const checkBackendBtn = byId<HTMLButtonElement>('checkBackendBtn');
const chromeAiBadgeEl = byId<HTMLSpanElement>('chromeAiBadge');
const chromeAiDetailEl = byId<HTMLDivElement>('chromeAiDetail');
const openjevBadgeEl = byId<HTMLSpanElement>('openjevBadge');
const openjevDetailEl = byId<HTMLDivElement>('openjevDetail');
const ollamaBadgeEl = byId<HTMLSpanElement>('ollamaBadge');
const ollamaDetailEl = byId<HTMLDivElement>('ollamaDetail');
const refreshSitesBtn = byId<HTMLButtonElement>('refreshSitesBtn');
const siteStatesBodyEl = byId<HTMLTableSectionElement>('siteStatesBody');
const siteStatesEmptyEl = byId<HTMLDivElement>('siteStatesEmpty');

let saveToastTimer: number | undefined;

function showSavedToast(label = '已保存'): void {
  saveBadgeEl.textContent = label;
  saveBadgeEl.classList.add('visible');
  if (saveToastTimer !== undefined) {
    window.clearTimeout(saveToastTimer);
  }
  saveToastTimer = window.setTimeout(() => {
    saveBadgeEl.classList.remove('visible');
  }, 1800);
}

async function broadcastSettingsUpdated(settings: VoidInputSettings): Promise<void> {
  if (typeof chrome === 'undefined' || !chrome.runtime?.sendMessage) {
    return;
  }
  try {
    const msg: RuntimeMessage = { type: 'SETTINGS_UPDATED', payload: settings };
    await chrome.runtime.sendMessage(msg);
  } catch {
    // Background worker may be asleep or absent in standalone preview
  }
}

function parseHotwords(raw: string): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (trimmed && !seen.has(trimmed)) {
      seen.add(trimmed);
      result.push(trimmed);
    }
  }
  return result;
}

function renderFuzzyPinyinGrid(activeRules: readonly FuzzyPinyinRuleId[]): void {
  const activeSet = new Set(activeRules);
  fuzzyPinyinGridEl.innerHTML = '';
  for (const rule of FUZZY_PINYIN_RULES) {
    const label = document.createElement('label');
    label.style.cssText =
      'display:inline-flex;align-items:center;gap:5px;padding:5px 10px;border-radius:8px;border:1px solid var(--border, #d0d7de);font-size:12px;cursor:pointer;user-select:none;';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.value = rule.id;
    cb.checked = activeSet.has(rule.id);
    cb.addEventListener('change', () => {
      const checkedIds = Array.from(
        fuzzyPinyinGridEl.querySelectorAll<HTMLInputElement>('input[type="checkbox"]:checked')
      ).map((el) => el.value);
      void persistPatch({ fuzzyPinyin: normalizeFuzzyPinyinRules(checkedIds) });
    });
    const text = document.createElement('span');
    text.textContent = rule.label;
    text.title = rule.example;
    label.appendChild(cb);
    label.appendChild(text);
    fuzzyPinyinGridEl.appendChild(label);
  }
}

function populateSettingsForm(settings: VoidInputSettings): void {
  pinyinSchemeEl.value = isInputSchemeId(settings.pinyinScheme)
    ? settings.pinyinScheme
    : 'xiaohe';
  renderFuzzyPinyinGrid(normalizeFuzzyPinyinRules(settings.fuzzyPinyin));
  defaultActiveEl.checked = settings.defaultActive;
  enableGoogleDocsEl.checked = settings.enableGoogleDocs;
  toggleHotkeyEl.value = settings.toggleHotkey;
  secondaryHotkeyEl.value = settings.secondaryHotkey;
  reselectHotkeyEl.value = settings.reselectHotkey || 'Shift';
  caretIndicatorStyleEl.value = settings.caretIndicatorStyle;
  autoSpaceCjkLatinEl.checked = settings.autoSpaceCjkLatin;
  autoPunctuationEl.checked = settings.autoPunctuation;
  aiBackendEl.value = settings.aiBackend;
  openjevUrlEl.value = settings.openjevUrl;
  openjevModelEl.value = settings.openjevModel;
  openjevMinConfidenceEl.value = String(settings.openjevMinConfidence);
  logCorrectionsEl.checked = Boolean(settings.logCorrections);
  ollamaUrlEl.value = settings.ollamaUrl;
  ollamaModelEl.value = settings.ollamaModel;
  rescoreDelayMsEl.value = String(settings.rescoreDelayMs);
  customHotwordsEl.value = settings.customHotwords.join('\n');
}

async function persistPatch(patch: Partial<VoidInputSettings>, toast = '已保存'): Promise<VoidInputSettings> {
  const next = await saveSettings(patch);
  await broadcastSettingsUpdated(next);
  showSavedToast(toast);
  return next;
}

function formatTimestamp(ts: number): string {
  if (!ts) return '—';
  try {
    return new Date(ts).toLocaleString('zh-CN', {
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return String(ts);
  }
}

function renderSiteStates(map: SiteStateMap): void {
  const entries = Object.entries(map).sort((a, b) => b[1].updatedAt - a[1].updatedAt);
  siteStatesBodyEl.innerHTML = '';

  if (entries.length === 0) {
    siteStatesEmptyEl.hidden = false;
    return;
  }

  siteStatesEmptyEl.hidden = true;

  for (const [scopeKey, entry] of entries) {
    const tr = document.createElement('tr');

    // Scope Key cell
    const scopeTd = document.createElement('td');
    const keySpan = document.createElement('span');
    keySpan.className = 'mono';
    keySpan.textContent = scopeKey;
    scopeTd.appendChild(keySpan);
    if (entry.isPwa || scopeKey.startsWith('pwa://')) {
      const pwaBadge = document.createElement('span');
      pwaBadge.className = 'pwa-badge';
      pwaBadge.textContent = 'PWA';
      scopeTd.appendChild(pwaBadge);
    }

    // Page title cell
    const titleTd = document.createElement('td');
    titleTd.textContent = entry.title || '—';

    // Active switch cell
    const statusTd = document.createElement('td');
    const label = document.createElement('label');
    label.className = 'switch';
    label.title = entry.active ? '当前启用（点击改为英文直通）' : '当前停用（点击改为启用忘筌）';

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = entry.active;
    checkbox.addEventListener('change', async () => {
      const updatedMap = await setSiteState(scopeKey, {
        active: checkbox.checked,
        title: entry.title,
        isPwa: entry.isPwa,
      });
      showSavedToast('站点记忆已更新');
      renderSiteStates(updatedMap);
    });

    const slider = document.createElement('span');
    slider.className = 'slider';
    label.appendChild(checkbox);
    label.appendChild(slider);
    statusTd.appendChild(label);

    // Updated time cell
    const timeTd = document.createElement('td');
    timeTd.textContent = formatTimestamp(entry.updatedAt);

    // Delete button cell
    const actionTd = document.createElement('td');
    const deleteBtn = document.createElement('button');
    deleteBtn.type = 'button';
    deleteBtn.className = 'danger';
    deleteBtn.textContent = '删除';
    deleteBtn.addEventListener('click', async () => {
      const updatedMap = await deleteSiteState(scopeKey);
      showSavedToast('已移除站点记录');
      renderSiteStates(updatedMap);
    });
    actionTd.appendChild(deleteBtn);

    tr.appendChild(scopeTd);
    tr.appendChild(titleTd);
    tr.appendChild(statusTd);
    tr.appendChild(timeTd);
    tr.appendChild(actionTd);
    siteStatesBodyEl.appendChild(tr);
  }
}

async function checkBackendConnectivity(): Promise<void> {
  checkBackendBtn.disabled = true;
  checkBackendBtn.textContent = '检测中...';
  chromeAiBadgeEl.className = 'pill';
  chromeAiBadgeEl.textContent = '检测中';
  openjevBadgeEl.className = 'pill';
  openjevBadgeEl.textContent = '检测中';
  ollamaBadgeEl.className = 'pill';
  ollamaBadgeEl.textContent = '检测中';

  try {
    const msg: Extract<RuntimeMessage, { type: 'GET_BACKEND_STATUS' }> = {
      type: 'GET_BACKEND_STATUS',
      payload: {
        openjevUrl: openjevUrlEl.value.trim(),
        openjevModel: openjevModelEl.value.trim(),
        ollamaUrl: ollamaUrlEl.value.trim(),
        ollamaModel: ollamaModelEl.value.trim(),
      },
    };
    const health = (await chrome.runtime.sendMessage(
      msg
    )) as RuntimeResponseMap['GET_BACKEND_STATUS'] | undefined;

    if (!health) {
      throw new Error('未收到后台 Service Worker 响应');
    }

    renderBackendHealth(health);
  } catch (err) {
    const message = err instanceof Error ? err.message : '扩展后台暂不可用';
    chromeAiBadgeEl.className = 'pill';
    chromeAiBadgeEl.textContent = '不可用';
    chromeAiDetailEl.textContent = message;
    openjevBadgeEl.className = 'pill';
    openjevBadgeEl.textContent = '不可用';
    openjevDetailEl.textContent = message;
    ollamaBadgeEl.className = 'pill';
    ollamaBadgeEl.textContent = '不可用';
    ollamaDetailEl.textContent = message;
  } finally {
    checkBackendBtn.disabled = false;
    checkBackendBtn.textContent = '检测后端连通性';
  }
}

function renderBackendHealth(health: BackendHealthStatus): void {
  chromeAiBadgeEl.className = health.chromeBuiltinAvailable ? 'pill ok' : 'pill';
  chromeAiBadgeEl.textContent = health.chromeBuiltinAvailable ? '可用' : '不可用';
  chromeAiDetailEl.textContent =
    health.chromeBuiltinDetail ||
    (health.chromeBuiltinAvailable ? 'Gemini Nano 已就绪' : '当前浏览器未开启 Prompt API');

  openjevBadgeEl.className = health.openjevReachable ? 'pill ok' : 'pill';
  openjevBadgeEl.textContent = health.openjevReachable ? '已连接' : '未连接';
  openjevDetailEl.textContent =
    health.openjevDetail ||
    (health.openjevReachable ? '本地 OpenJev 服务响应正常' : '未检测到本地 OpenJev 服务');

  ollamaBadgeEl.className = health.ollamaReachable ? 'pill ok' : 'pill';
  ollamaBadgeEl.textContent = health.ollamaReachable ? '已连接' : '未连接';
  ollamaDetailEl.textContent =
    health.ollamaDetail ||
    (health.ollamaReachable ? '本地 Ollama 响应正常' : '无法连接到本地 Ollama 服务');
}

function bindEvents(): void {
  pinyinSchemeEl.addEventListener('change', () => {
    const scheme = isInputSchemeId(pinyinSchemeEl.value)
      ? pinyinSchemeEl.value
      : ('xiaohe' as InputSchemeId);
    void persistPatch({ pinyinScheme: scheme });
  });

  clearFuzzyPinyinBtnEl.addEventListener('click', () => {
    renderFuzzyPinyinGrid([]);
    void persistPatch({ fuzzyPinyin: [] });
  });

  defaultActiveEl.addEventListener('change', () => {
    void persistPatch({ defaultActive: defaultActiveEl.checked });
  });

  enableGoogleDocsEl.addEventListener('change', () => {
    void persistPatch({ enableGoogleDocs: enableGoogleDocsEl.checked });
  });

  toggleHotkeyEl.addEventListener('change', () => {
    void persistPatch({ toggleHotkey: toggleHotkeyEl.value as ToggleHotkey });
  });

  secondaryHotkeyEl.addEventListener('change', () => {
    void persistPatch({ secondaryHotkey: secondaryHotkeyEl.value as ToggleHotkey });
  });

  let pendingShiftBind = false;
  reselectHotkeyEl.addEventListener('keydown', (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.key === 'Shift' && !e.ctrlKey && !e.altKey && !e.metaKey && !e.repeat) {
      pendingShiftBind = true;
      return;
    }
    pendingShiftBind = false;
    if (e.key === 'Control' || e.key === 'Shift' || e.key === 'Alt' || e.key === 'Meta') {
      return;
    }
    const parts: string[] = [];
    if (e.ctrlKey) parts.push('Ctrl');
    if (e.altKey) parts.push('Alt');
    if (e.shiftKey) parts.push('Shift');
    if (e.metaKey) parts.push('Meta');

    let keyName = e.code === 'Space' || e.key === ' ' ? 'Space' : e.key;
    if (keyName.length === 1) {
      keyName = keyName.toUpperCase();
    }
    // Require Shift tap, a modifier chord, or a function key (F1..F12)
    if (parts.length === 0 && !/^F([1-9]|1[0-2])$/i.test(keyName)) {
      showSavedToast('请轻按 Shift 或配合 Ctrl/Alt/Meta/功能键使用');
      return;
    }
    parts.push(keyName);
    const chord = parts.join('+');
    reselectHotkeyEl.value = chord;
    void persistPatch({ reselectHotkey: chord }, `已绑定 ${chord}`);
  });

  reselectHotkeyEl.addEventListener('keyup', (e) => {
    if (e.key === 'Shift' && pendingShiftBind) {
      pendingShiftBind = false;
      reselectHotkeyEl.value = 'Shift';
      void persistPatch({ reselectHotkey: 'Shift' }, '已绑定 Shift');
    }
  });

  resetReselectHotkeyBtn.addEventListener('click', () => {
    reselectHotkeyEl.value = 'Shift';
    void persistPatch({ reselectHotkey: 'Shift' }, '已恢复默认 Shift');
  });

  caretIndicatorStyleEl.addEventListener('change', () => {
    void persistPatch({
      caretIndicatorStyle: caretIndicatorStyleEl.value as CaretIndicatorStyle,
    });
  });

  autoSpaceCjkLatinEl.addEventListener('change', () => {
    void persistPatch({ autoSpaceCjkLatin: autoSpaceCjkLatinEl.checked });
  });

  autoPunctuationEl.addEventListener('change', () => {
    void persistPatch({ autoPunctuation: autoPunctuationEl.checked });
  });

  aiBackendEl.addEventListener('change', () => {
    void persistPatch({ aiBackend: aiBackendEl.value as AIBackendPreference });
  });

  openjevUrlEl.addEventListener('change', () => {
    const val = openjevUrlEl.value.trim() || 'http://127.0.0.1:8765';
    openjevUrlEl.value = val;
    void persistPatch({ openjevUrl: val });
  });

  openjevModelEl.addEventListener('change', () => {
    const val = openjevModelEl.value.trim() || 'openjev-local';
    openjevModelEl.value = val;
    void persistPatch({ openjevModel: val });
  });

  openjevMinConfidenceEl.addEventListener('change', () => {
    const num = Number(openjevMinConfidenceEl.value);
    const clamped = Number.isFinite(num)
      ? Math.round(Math.min(0.99, Math.max(0.1, num)) * 100) / 100
      : 0.55;
    openjevMinConfidenceEl.value = String(clamped);
    void persistPatch({ openjevMinConfidence: clamped });
  });

  logCorrectionsEl.addEventListener('change', () => {
    void persistPatch({ logCorrections: logCorrectionsEl.checked });
  });

  ollamaUrlEl.addEventListener('change', () => {
    const val = ollamaUrlEl.value.trim() || 'http://127.0.0.1:11434';
    ollamaUrlEl.value = val;
    void persistPatch({ ollamaUrl: val });
  });

  ollamaModelEl.addEventListener('change', () => {
    const val = ollamaModelEl.value.trim() || 'qwen2.5:0.5b';
    ollamaModelEl.value = val;
    void persistPatch({ ollamaModel: val });
  });

  rescoreDelayMsEl.addEventListener('change', () => {
    const num = Number(rescoreDelayMsEl.value);
    const clamped = Number.isFinite(num) ? Math.min(1000, Math.max(50, Math.round(num))) : 150;
    rescoreDelayMsEl.value = String(clamped);
    void persistPatch({ rescoreDelayMs: clamped });
  });

  saveHotwordsBtn.addEventListener('click', () => {
    const customHotwords = parseHotwords(customHotwordsEl.value);
    customHotwordsEl.value = customHotwords.join('\n');
    void persistPatch({ customHotwords }, `已保存 ${customHotwords.length} 个热词`);
  });

  checkBackendBtn.addEventListener('click', () => {
    void checkBackendConnectivity();
  });

  refreshSitesBtn.addEventListener('click', async () => {
    const states = await loadSiteStates();
    renderSiteStates(states);
    showSavedToast('列表已刷新');
  });
}

async function initOptions(): Promise<void> {
  bindEvents();
  const [settings, siteStates] = await Promise.all([loadSettings(), loadSiteStates()]);
  populateSettingsForm(settings);
  renderSiteStates(siteStates);
}

void initOptions();

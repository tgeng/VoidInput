import { rescoreHeuristically } from '../ai/heuristic-rescorer';
import {
  SemanticRescorer,
  probeChromeBuiltinAvailability,
  probeOpenJevHealth,
} from '../ai/rescorer';
import { VoidInputController } from '../content/controller';
import { loadLexiconFromUrl } from '../core/lexicon-loader';
import { getQuanpinIndex } from '../core/quanpin';
import {
  INPUT_SCHEME_META,
  getShuangpinAdapter,
  isInputSchemeId,
  type InputSchemeId,
} from '../core/shuangpin';
import { DEFAULT_SETTINGS } from '../shared/constants';
import type {
  AIBackendPreference,
  LexiconData,
  RescoreRequest,
  RescoreResponse,
  VoidInputSettings,
} from '../shared/types';
import { TouchKeyboard } from './touch-keyboard';
import {
  WEBGPU_MODELS,
  WebGpuOpenJevEngine,
  probeWebGpuSupport,
  type WebGpuModelId,
  type WebGpuSupportInfo,
} from './webgpu-openjev';

const PREFS_STORAGE_KEY = 'voidinput_demo_prefs';

type DemoBackendChoice = 'heuristic' | 'webgpu' | 'openjev' | 'chrome-builtin';

interface DemoPrefs {
  scheme: InputSchemeId;
  backend: DemoBackendChoice;
  webgpuModelId: WebGpuModelId;
  openjevUrl: string;
  showTouchKeyboard: boolean;
  showXiaoheHints: boolean;
  ctxTechEnabled: boolean;
  ctxMeetingEnabled: boolean;
}

const PRESET_ENGLISH_TOKENS = new Set([
  'react',
  'user',
  'name',
  'code',
  'typescript',
  'debug',
  'type',
]);

const PRESET_EXACT_CASE_ENGLISH_TOKENS = new Set(['UI']);

export function translateDemoPreset(
  baseRaw: string,
  baseSpaced: string,
  scheme: InputSchemeId
): { raw: string; spaced: string } {
  if (scheme === 'xiaohe') {
    return { raw: baseRaw, spaced: baseSpaced };
  }
  const isQp = scheme === 'quanpin';
  const qp = isQp ? getQuanpinIndex() : null;
  const adapter = getShuangpinAdapter(scheme);
  const tokens = baseSpaced.trim().split(/\s+/);
  const spacedOut: string[] = [];
  const rawOut: string[] = [];
  for (const tok of tokens) {
    if (!tok) continue;
    const lower = tok.toLowerCase();
    if (PRESET_EXACT_CASE_ENGLISH_TOKENS.has(tok) || PRESET_ENGLISH_TOKENS.has(lower)) {
      if (isQp && lower === 'code' && baseRaw === 'daanuicode') {
        // In Quanpin, "错的" is `cuode` (not the Xiaohe homograph `code`)
        spacedOut.push('cuo de');
        rawOut.push('cuode');
        continue;
      }
      spacedOut.push(tok);
      const rawTok = tok === 'TypeScript' ? 'TypeScript' : lower;
      if (isQp && (lower === 'user' || lower === 'name')) {
        rawOut.push(` ${rawTok} `);
      } else if (
        !isQp &&
        tok === lower &&
        lower === 'user' &&
        adapter.isValidPair(lower.slice(0, 2)) &&
        rawOut.length > 0
      ) {
        rawOut.push(` ${rawTok} `);
      } else {
        rawOut.push(rawTok);
      }
      continue;
    }
    const translated = isQp
      ? (qp!.fromCanonicalSequence(lower, false) ?? lower)
      : (adapter.fromCanonicalSequence(lower) ?? lower);
    const spacedTranslated = isQp
      ? (qp!.fromCanonicalSequence(lower, true) ?? lower)
      : translated;
    spacedOut.push(spacedTranslated);
    rawOut.push(translated);
  }
  return {
    raw: rawOut.join('').replace(/\s+/g, ' ').trim(),
    spaced: spacedOut.join(' '),
  };
}

function detectTouchMobileDevice(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    if (window.matchMedia?.('(pointer: coarse)').matches) {
      return true;
    }
  } catch {
    // Ignore matchMedia errors
  }
  const hasTouch =
    'ontouchstart' in window ||
    (typeof navigator !== 'undefined' && navigator.maxTouchPoints > 0);
  return hasTouch && window.innerWidth <= 960;
}

function loadDemoPrefs(): DemoPrefs {
  const defaults: DemoPrefs = {
    scheme: 'xiaohe',
    backend: 'heuristic',
    webgpuModelId: 'onnx-community/Qwen3-0.6B-ONNX-OPT',
    openjevUrl: DEFAULT_SETTINGS.openjevUrl,
    showTouchKeyboard: detectTouchMobileDevice(),
    showXiaoheHints: true,
    ctxTechEnabled: true,
    ctxMeetingEnabled: true,
  };
  try {
    const raw = window.localStorage?.getItem(PREFS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as Partial<DemoPrefs>;
    const validScheme: InputSchemeId = isInputSchemeId(parsed.scheme)
      ? parsed.scheme
      : defaults.scheme;
    const validModel = WEBGPU_MODELS.some((m) => m.id === parsed.webgpuModelId)
      ? parsed.webgpuModelId!
      : defaults.webgpuModelId;
    const validBackend: DemoBackendChoice =
      parsed.backend === 'webgpu' ||
      parsed.backend === 'openjev' ||
      parsed.backend === 'chrome-builtin' ||
      parsed.backend === 'heuristic'
        ? parsed.backend
        : defaults.backend;
    return {
      scheme: validScheme,
      backend: validBackend,
      webgpuModelId: validModel,
      openjevUrl:
        typeof parsed.openjevUrl === 'string' && parsed.openjevUrl.trim()
          ? parsed.openjevUrl.trim()
          : defaults.openjevUrl,
      showTouchKeyboard:
        typeof parsed.showTouchKeyboard === 'boolean'
          ? parsed.showTouchKeyboard
          : defaults.showTouchKeyboard,
      showXiaoheHints:
        typeof parsed.showXiaoheHints === 'boolean'
          ? parsed.showXiaoheHints
          : defaults.showXiaoheHints,
      ctxTechEnabled:
        typeof parsed.ctxTechEnabled === 'boolean'
          ? parsed.ctxTechEnabled
          : defaults.ctxTechEnabled,
      ctxMeetingEnabled:
        typeof parsed.ctxMeetingEnabled === 'boolean'
          ? parsed.ctxMeetingEnabled
          : defaults.ctxMeetingEnabled,
    };
  } catch {
    return defaults;
  }
}

function saveDemoPrefs(prefs: DemoPrefs): void {
  try {
    window.localStorage?.setItem(PREFS_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage quota / private-mode errors
  }
}

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing demo element #${id}`);
  }
  return el as T;
}

function formatPatchSummary(req: RescoreRequest, res: RescoreResponse): string | null {
  if (res.spanPatches && res.spanPatches.length > 0) {
    const sp = res.spanPatches[0];
    const orig = req.segments
      .slice(sp.startSegIndex, sp.endSegIndex + 1)
      .map((s) => s.text)
      .join('');
    if (orig && sp.newText && orig !== sp.newText) {
      return `${orig} → ${sp.newText} · ${res.latencyMs}ms`;
    }
  }
  if (res.patches && res.patches.length > 0) {
    const p = res.patches[0];
    const origSeg = req.segments.find((s) => s.id === p.segmentId);
    const orig = origSeg?.text ?? p.segmentId;
    if (orig !== p.newText) {
      return `${orig} → ${p.newText} · ${res.latencyMs}ms`;
    }
  }
  return null;
}

function mapControllerAiBackend(choice: DemoBackendChoice, webgpuReady: boolean): AIBackendPreference {
  if (choice === 'webgpu') {
    return webgpuReady ? 'openjev' : 'heuristic';
  }
  if (choice === 'openjev') {
    return 'openjev';
  }
  if (choice === 'chrome-builtin') {
    return 'chrome-builtin';
  }
  return 'heuristic';
}

function describeBackendLabel(
  choice: DemoBackendChoice,
  webgpuEngine: WebGpuOpenJevEngine,
  modelId: WebGpuModelId
): string {
  if (choice === 'webgpu') {
    const loaded = webgpuEngine.getLoadedInfo();
    const shortName = (loaded?.modelId ?? modelId).replace('onnx-community/', '').replace('-ONNX-OPT', '');
    return loaded
      ? `WebGPU ${shortName} (${loaded.dtype})`
      : `WebGPU ${shortName} (未加载 · 暂用启发式)`;
  }
  if (choice === 'openjev') return '自定义 OpenJev';
  if (choice === 'chrome-builtin') return 'Chrome Built-in AI';
  return 'Layer 1 · Heuristic';
}

export async function initDemo(): Promise<void> {
  const prefs = loadDemoPrefs();
  // Never auto-enable/download WebGPU on page load if user previously chose webgpu (require explicit click to load model)
  let activeBackendChoice: DemoBackendChoice = prefs.backend;

  const dictStatusPill = byId<HTMLSpanElement>('dictStatusPill');
  const backendStatusPill = byId<HTMLSpanElement>('backendStatusPill');
  const modeToggleBtn = byId<HTMLButtonElement>('modeToggleBtn');
  const tabTextarea = byId<HTMLButtonElement>('tabTextarea');
  const tabRich = byId<HTMLButtonElement>('tabRich');
  const demoTextarea = byId<HTMLTextAreaElement>('demoTextarea');
  const demoRichEditor = byId<HTMLDivElement>('demoRichEditor');
  const insertSampleTextBtn = byId<HTMLButtonElement>('insertSampleTextBtn');
  const triggerReselectBtn = byId<HTMLButtonElement>('triggerReselectBtn');
  const clearEditorBtn = byId<HTMLButtonElement>('clearEditorBtn');
  const presetHintBar = byId<HTMLDivElement>('presetHintBar');
  const presetHintCode = byId<HTMLSpanElement>('presetHintCode');
  const presetHintExpected = byId<HTMLSpanElement>('presetHintExpected');
  const replayPresetBtn = byId<HTMLButtonElement>('replayPresetBtn');
  const telemetryClause = byId<HTMLSpanElement>('telemetryClause');
  const telemetryBackend = byId<HTMLSpanElement>('telemetryBackend');
  const telemetryPatch = byId<HTMLSpanElement>('telemetryPatch');
  const drawerToggleBtn = byId<HTMLButtonElement>('drawerToggleBtn');
  const drawerSummaryMeta = byId<HTMLSpanElement>('drawerSummaryMeta');
  const controlsDrawer = byId<HTMLDivElement>('controlsDrawer');
  const schemeSelect = byId<HTMLSelectElement>('schemeSelect');
  const toggleKeyboardChk = byId<HTMLInputElement>('toggleKeyboardChk');
  const toggleHintsChk = byId<HTMLInputElement>('toggleHintsChk');
  const toggleHintsLabel = byId<HTMLSpanElement>('toggleHintsLabel');
  const webgpuModelSelect = byId<HTMLSelectElement>('webgpuModelSelect');
  const webgpuCapBadge = byId<HTMLSpanElement>('webgpuCapBadge');
  const loadWebgpuBtn = byId<HTMLButtonElement>('loadWebgpuBtn');
  const webgpuIosWarning = byId<HTMLDivElement>('webgpuIosWarning');
  const webgpuProgressWrap = byId<HTMLDivElement>('webgpuProgressWrap');
  const webgpuProgressFill = byId<HTMLDivElement>('webgpuProgressFill');
  const webgpuProgressText = byId<HTMLDivElement>('webgpuProgressText');
  const openjevUrlInput = byId<HTMLInputElement>('openjevUrlInput');
  const checkOpenJevBtn = byId<HTMLButtonElement>('checkOpenJevBtn');
  const openjevHealthText = byId<HTMLDivElement>('openjevHealthText');
  const chromeBuiltinOption = byId<HTMLLabelElement>('chromeBuiltinOption');
  const chromeBuiltinDetail = byId<HTMLDivElement>('chromeBuiltinDetail');
  const hotwordCountBadge = byId<HTMLSpanElement>('hotwordCountBadge');
  const ctxTechToggle = byId<HTMLInputElement>('ctxTechToggle');
  const ctxMeetingToggle = byId<HTMLInputElement>('ctxMeetingToggle');
  const ctxCardTech = byId<HTMLElement>('ctxCardTech');
  const ctxCardMeeting = byId<HTMLElement>('ctxCardMeeting');
  const kbdDock = byId<HTMLDivElement>('kbdDock');

  let activeEditorTab: 'textarea' | 'rich' = 'textarea';
  let webgpuSupport: WebGpuSupportInfo | null = null;
  let replayAbort: AbortController | null = null;
  let lastSelectedPreset: {
    baseRaw: string;
    baseSpaced: string;
    raw: string;
    spaced: string;
    expected: string;
  } | null = null;

  const semanticRescorer = new SemanticRescorer();
  const webgpuEngine = new WebGpuOpenJevEngine({
    modelId: prefs.webgpuModelId,
    onProgress: (progress) => {
      webgpuProgressWrap.hidden = false;
      webgpuProgressFill.style.width = `${progress.percent}%`;
      if (progress.totalBytes > 0) {
        const loadedMb = (progress.loadedBytes / (1024 * 1024)).toFixed(1);
        const totalMb = (progress.totalBytes / (1024 * 1024)).toFixed(1);
        webgpuProgressText.textContent = `正在拉取权重 (${progress.percent.toFixed(0)}%) · ${loadedMb} / ${totalMb} MB`;
      } else if (progress.status === 'import') {
        webgpuProgressText.textContent = '正在按需加载 Transformers.js 运行时…';
      } else if (progress.status === 'ready') {
        webgpuProgressText.textContent = '模型已加载就绪（已缓存至浏览器）';
      } else {
        webgpuProgressText.textContent = `准备模型中 (${progress.percent.toFixed(0)}%)…`;
      }
    },
  });

  const inFlightByClause = new Map<string, AbortController>();
  let activeWebGpuAbort: AbortController | null = null;

  const getActiveEditorEl = (): HTMLElement =>
    activeEditorTab === 'textarea' ? demoTextarea : demoRichEditor;

  const buildSettings = (): VoidInputSettings => ({
    ...DEFAULT_SETTINGS,
    pinyinScheme: prefs.scheme,
    aiBackend: mapControllerAiBackend(activeBackendChoice, webgpuEngine.isReady()),
    openjevUrl: openjevUrlInput.value.trim() || DEFAULT_SETTINGS.openjevUrl,
    openjevModel:
      activeBackendChoice === 'webgpu'
        ? (webgpuEngine.getLoadedInfo()?.modelId ?? prefs.webgpuModelId)
        : DEFAULT_SETTINGS.openjevModel,
    rescoreDelayMs: activeBackendChoice === 'webgpu' ? 180 : 120,
  });

  const controller = new VoidInputController({
    doc: document,
    settings: buildSettings(),
    rescoreTransport: async (req: RescoreRequest): Promise<RescoreResponse> => {
      const clauseKey = req.clauseId || req.requestId;
      const prevAbort = inFlightByClause.get(clauseKey);
      if (prevAbort) prevAbort.abort();
      const abortCtrl = new AbortController();
      inFlightByClause.set(clauseKey, abortCtrl);

      let res: RescoreResponse;
      try {
        if (activeBackendChoice === 'webgpu' && webgpuEngine.isReady()) {
          if (activeWebGpuAbort && activeWebGpuAbort !== abortCtrl) {
            activeWebGpuAbort.abort();
          }
          activeWebGpuAbort = abortCtrl;
          res = await webgpuEngine.rescore(req, abortCtrl.signal);
        } else if (activeBackendChoice === 'openjev') {
          res = await semanticRescorer.rescore(
            {
              ...req,
              settings: {
                ...req.settings,
                aiBackend: 'openjev',
                openjevUrl: openjevUrlInput.value.trim() || DEFAULT_SETTINGS.openjevUrl,
              },
            },
            abortCtrl.signal
          );
        } else if (activeBackendChoice === 'chrome-builtin') {
          res = await semanticRescorer.rescore(
            {
              ...req,
              settings: {
                ...req.settings,
                aiBackend: 'chrome-builtin',
              },
            },
            abortCtrl.signal
          );
        } else {
          const t0 = performance.now();
          const patches = rescoreHeuristically(req);
          res = {
            requestId: req.requestId,
            backendUsed: 'heuristic',
            latencyMs: Math.max(0, Math.round(performance.now() - t0)),
            patches,
          };
        }
      } catch (err) {
        if (abortCtrl.signal.aborted) {
          res = {
            requestId: req.requestId,
            backendUsed: activeBackendChoice === 'webgpu' ? 'openjev' : 'heuristic',
            latencyMs: 0,
            patches: [],
            aborted: true,
          };
        } else {
          const t0 = performance.now();
          res = {
            requestId: req.requestId,
            backendUsed: 'heuristic',
            latencyMs: Math.max(0, Math.round(performance.now() - t0)),
            patches: rescoreHeuristically(req),
          };
          console.warn('[VoidInput Demo] Layer 2 fallback to heuristic:', err);
        }
      } finally {
        if (inFlightByClause.get(clauseKey) === abortCtrl) {
          inFlightByClause.delete(clauseKey);
        }
        if (activeWebGpuAbort === abortCtrl) {
          activeWebGpuAbort = null;
        }
      }

      if (!res.aborted) {
        const backendTag =
          activeBackendChoice === 'webgpu' && res.backendUsed === 'openjev'
            ? 'WebGPU OpenJev'
            : res.backendUsed;
        telemetryBackend.textContent = `${backendTag} · ${res.latencyMs}ms`;
        const patchSummary = formatPatchSummary(req, res);
        if (patchSummary) {
          telemetryPatch.textContent = patchSummary;
        }
        queueMicrotask(refreshTelemetryClause);
        setTimeout(refreshTelemetryClause, 30);
      }

      return res;
    },
  });

  function refreshTelemetryClause(): void {
    const editor = getActiveEditorEl();
    const active = controller.getActiveClause();
    const clauses = controller.getTrackedClauses(editor);
    const clause =
      active && active.element === editor
        ? active
        : clauses.length > 0
          ? clauses[0]
          : null;

    if (!clause || clause.segments.length === 0) {
      if (active?.ghostKey) {
        telemetryClause.textContent = `[键入中: ${active.ghostKey}]`;
      } else {
        telemetryClause.textContent = '等待输入…';
      }
      return;
    }

    const doc = telemetryClause.ownerDocument;
    if (!doc) return;
    telemetryClause.textContent = '';
    clause.segments.forEach((seg, idx) => {
      if (idx > 0) {
        telemetryClause.appendChild(doc.createTextNode(' | '));
      }
      const span = doc.createElement('span');
      span.textContent = seg.text;
      if (seg.uncertain && !seg.userLocked) {
        span.className = 'telemetry-seg-uncertain';
      }
      telemetryClause.appendChild(span);
    });
    if (clause.ghostKey) {
      telemetryClause.appendChild(doc.createTextNode(` [+${clause.ghostKey}]`));
    }
  }

  function refreshStatusHeader(): void {
    const snap = controller.getStateSnapshot();
    modeToggleBtn.setAttribute('data-mode', snap.mode);
    modeToggleBtn.textContent =
      snap.mode === 'active'
        ? '中文 · 混输'
        : snap.mode === 'bypassed'
          ? '🔒 密码绕过'
          : 'EN 直通';
    touchKeyboard.setMode(snap.mode);

    const backendDesc = describeBackendLabel(
      activeBackendChoice,
      webgpuEngine,
      webgpuModelSelect.value as WebGpuModelId
    );
    backendStatusPill.textContent = `当前后端: ${backendDesc}`;
    drawerSummaryMeta.textContent = backendDesc;
    hotwordCountBadge.textContent = `热词: ${snap.hotwordCount}`;
  }

  function syncEditorInputMode(): void {
    const useVirtual = prefs.showTouchKeyboard;
    for (const ed of [demoTextarea, demoRichEditor]) {
      if (useVirtual) {
        ed.setAttribute('inputmode', 'none');
      } else {
        ed.removeAttribute('inputmode');
      }
    }
  }

  function updateViewportDockMetrics(): void {
    const rootStyle = document.documentElement.style;
    const dockHeight = kbdDock.hidden ? 0 : kbdDock.offsetHeight;
    rootStyle.setProperty('--kbd-dock-h', `${dockHeight}px`);

    const vv = window.visualViewport;
    if (vv) {
      const bottomInset = Math.max(0, Math.round(window.innerHeight - (vv.height + vv.offsetTop)));
      rootStyle.setProperty('--vv-offset-bottom', `${bottomInset}px`);
    } else {
      rootStyle.setProperty('--vv-offset-bottom', '0px');
    }
  }

  function applyTouchKeyboardVisibility(show: boolean): void {
    prefs.showTouchKeyboard = show;
    toggleKeyboardChk.checked = show;
    kbdDock.hidden = !show;
    touchKeyboard.setVisible(show);
    controller.setTouchMode(show);
    syncEditorInputMode();
    updateViewportDockMetrics();
    saveDemoPrefs(prefs);
  }

  const touchKeyboard = new TouchKeyboard({
    container: kbdDock,
    scheme: prefs.scheme,
    showHints: prefs.showXiaoheHints,
    initialMode: 'active',
    getTarget: () => getActiveEditorEl(),
    onToggleMode: async () => {
      await controller.handleToggleActivation();
      refreshStatusHeader();
    },
    onCollapse: () => {
      applyTouchKeyboardVisibility(false);
    },
    onToggleHints: (show) => {
      prefs.showXiaoheHints = show;
      toggleHintsChk.checked = show;
      saveDemoPrefs(prefs);
    },
    onAfterKey: () => {
      refreshTelemetryClause();
      refreshStatusHeader();
    },
  });
  controller.registerUiContainer(kbdDock);
  const touchKbdRoot = touchKeyboard.getRootElement();
  if (touchKbdRoot) {
    controller.registerUiContainer(touchKbdRoot);
  }

  const syncSchemeUiLabels = (): void => {
    const spec = INPUT_SCHEME_META[prefs.scheme];
    toggleHintsLabel.textContent = prefs.scheme === 'quanpin' ? '全拼键盘' : `${spec.shortName}助记`;
    if (lastSelectedPreset) {
      const translated = translateDemoPreset(
        lastSelectedPreset.baseRaw,
        lastSelectedPreset.baseSpaced,
        prefs.scheme
      );
      lastSelectedPreset.raw = translated.raw;
      lastSelectedPreset.spaced = translated.spaced;
      presetHintCode.textContent = `${translated.raw}（${spec.shortName}拆分: ${translated.spaced}）`;
    }
  };

  // Restore saved UI controls state
  schemeSelect.value = prefs.scheme;
  webgpuModelSelect.value = prefs.webgpuModelId;
  openjevUrlInput.value = prefs.openjevUrl;
  toggleHintsChk.checked = prefs.showXiaoheHints;
  ctxTechToggle.checked = prefs.ctxTechEnabled;
  ctxMeetingToggle.checked = prefs.ctxMeetingEnabled;
  ctxCardTech.hidden = !prefs.ctxTechEnabled;
  ctxCardMeeting.hidden = !prefs.ctxMeetingEnabled;
  syncSchemeUiLabels();

  const backendRadio = document.querySelector<HTMLInputElement>(
    `input[name="aiBackend"][value="${activeBackendChoice}"]`
  );
  if (backendRadio) backendRadio.checked = true;

  // Bind UI event listeners
  schemeSelect.addEventListener('change', () => {
    const nextScheme: InputSchemeId = isInputSchemeId(schemeSelect.value)
      ? schemeSelect.value
      : 'xiaohe';
    prefs.scheme = nextScheme;
    saveDemoPrefs(prefs);
    controller.applySettings(buildSettings());
    touchKeyboard.setScheme(nextScheme);
    syncSchemeUiLabels();
    refreshStatusHeader();
    refreshTelemetryClause();
  });
  drawerToggleBtn.addEventListener('click', () => {
    const expanded = drawerToggleBtn.getAttribute('aria-expanded') === 'true';
    drawerToggleBtn.setAttribute('aria-expanded', expanded ? 'false' : 'true');
    controlsDrawer.hidden = expanded;
    controller.applySettings(buildSettings());
    controller.refreshContextNow();
    refreshStatusHeader();
  });

  toggleKeyboardChk.addEventListener('change', () => {
    applyTouchKeyboardVisibility(toggleKeyboardChk.checked);
  });

  toggleHintsChk.addEventListener('change', () => {
    prefs.showXiaoheHints = toggleHintsChk.checked;
    touchKeyboard.setShowHints(prefs.showXiaoheHints);
    saveDemoPrefs(prefs);
  });

  modeToggleBtn.addEventListener('click', async () => {
    await controller.handleToggleActivation();
    refreshStatusHeader();
    getActiveEditorEl().focus({ preventScroll: true });
  });

  function switchEditorTab(tab: 'textarea' | 'rich'): void {
    activeEditorTab = tab;
    const isTextarea = tab === 'textarea';
    tabTextarea.classList.toggle('is-active', isTextarea);
    tabTextarea.setAttribute('aria-selected', isTextarea ? 'true' : 'false');
    tabRich.classList.toggle('is-active', !isTextarea);
    tabRich.setAttribute('aria-selected', !isTextarea ? 'true' : 'false');
    demoTextarea.hidden = !isTextarea;
    demoRichEditor.hidden = isTextarea;
    const target = getActiveEditorEl();
    target.focus({ preventScroll: true });
    target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    refreshTelemetryClause();
  }

  tabTextarea.addEventListener('click', () => switchEditorTab('textarea'));
  tabRich.addEventListener('click', () => switchEditorTab('rich'));

  clearEditorBtn.addEventListener('click', () => {
    replayAbort?.abort();
    const target = getActiveEditorEl();
    if (activeEditorTab === 'textarea') {
      demoTextarea.value = '';
      demoTextarea.setSelectionRange(0, 0);
    } else {
      demoRichEditor.textContent = '';
    }
    target.focus({ preventScroll: true });
    target.dispatchEvent(new Event('input', { bubbles: true }));
    refreshTelemetryClause();
  });

  insertSampleTextBtn.addEventListener('click', () => {
    replayAbort?.abort();
    const sample = '今天用 React 和 WebGPU 在本地测试忘筌双拼，打完这句可以直接选词修改。';
    const caretTarget = sample.indexOf('打完') + 2;
    const target = getActiveEditorEl();
    target.focus({ preventScroll: true });
    target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    if (activeEditorTab === 'textarea') {
      demoTextarea.value = sample;
      demoTextarea.setSelectionRange(caretTarget, caretTarget);
    } else {
      demoRichEditor.textContent = sample;
      const tn = demoRichEditor.firstChild;
      const sel = window.getSelection();
      if (tn && sel) {
        const range = document.createRange();
        range.setStart(tn, Math.min(caretTarget, sample.length));
        range.collapse(true);
        sel.removeAllRanges();
        sel.addRange(range);
      }
    }
    document.dispatchEvent(new Event('selectionchange'));
    setTimeout(() => {
      touchKeyboard.dispatchShiftTap();
      refreshTelemetryClause();
    }, 20);
  });

  triggerReselectBtn.addEventListener('mousedown', (e) => {
    e.preventDefault();
  });
  triggerReselectBtn.addEventListener('click', () => {
    touchKeyboard.dispatchShiftTap();
    refreshTelemetryClause();
  });

  document.querySelectorAll<HTMLButtonElement>('.preset-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      document.querySelectorAll('.preset-chip').forEach((c) => c.classList.remove('is-active'));
      chip.classList.add('is-active');
      const baseRaw = chip.dataset.raw || '';
      const baseSpaced = chip.dataset.spaced || baseRaw;
      const expected = chip.dataset.expected || '';
      const translated = translateDemoPreset(baseRaw, baseSpaced, prefs.scheme);
      const spec = INPUT_SCHEME_META[prefs.scheme];
      lastSelectedPreset = {
        baseRaw,
        baseSpaced,
        raw: translated.raw,
        spaced: translated.spaced,
        expected,
      };
      presetHintCode.textContent = `${translated.raw}（${spec.shortName}拆分: ${translated.spaced}）`;
      presetHintExpected.textContent = expected;
      presetHintBar.hidden = false;
      getActiveEditorEl().focus({ preventScroll: true });
    });
  });

  replayPresetBtn.addEventListener('click', async () => {
    if (!lastSelectedPreset) return;
    replayAbort?.abort();
    const abortCtrl = new AbortController();
    replayAbort = abortCtrl;

    const target = getActiveEditorEl();
    if (activeEditorTab === 'textarea') {
      demoTextarea.value = '';
      demoTextarea.setSelectionRange(0, 0);
    } else {
      demoRichEditor.textContent = '';
    }
    target.focus({ preventScroll: true });
    target.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    for (const ch of lastSelectedPreset.raw) {
      if (abortCtrl.signal.aborted) return;
      const isUpper = ch >= 'A' && ch <= 'Z';
      touchKeyboard.dispatchKey(ch, { shiftKey: isUpper });
      refreshTelemetryClause();
      await new Promise((r) => setTimeout(r, 42));
    }
  });

  const runOpenJevHealthProbe = async (autoSwitchOnSuccess: boolean): Promise<void> => {
    const url = openjevUrlInput.value.trim() || DEFAULT_SETTINGS.openjevUrl;
    prefs.openjevUrl = url;
    saveDemoPrefs(prefs);
    checkOpenJevBtn.disabled = true;
    openjevHealthText.textContent = '正在检测连通性…';
    try {
      const health = await probeOpenJevHealth(url);
      openjevHealthText.textContent = health.reachable
        ? `✓ ${health.detail}`
        : `未连通：${health.detail}`;
      if (autoSwitchOnSuccess && health.reachable) {
        activeBackendChoice = 'openjev';
        prefs.backend = 'openjev';
        const radio = document.querySelector<HTMLInputElement>(
          'input[name="aiBackend"][value="openjev"]'
        );
        if (radio) radio.checked = true;
        saveDemoPrefs(prefs);
        controller.applySettings(buildSettings());
        refreshStatusHeader();
      }
    } finally {
      checkOpenJevBtn.disabled = false;
    }
  };

  document.querySelectorAll<HTMLInputElement>('input[name="aiBackend"]').forEach((radio) => {
    radio.addEventListener('change', () => {
      if (!radio.checked) return;
      activeBackendChoice = radio.value as DemoBackendChoice;
      prefs.backend = activeBackendChoice;
      saveDemoPrefs(prefs);
      controller.applySettings(buildSettings());
      refreshStatusHeader();
      if (activeBackendChoice === 'openjev') {
        void runOpenJevHealthProbe(false);
      }
    });
  });

  webgpuModelSelect.addEventListener('change', () => {
    prefs.webgpuModelId = webgpuModelSelect.value as WebGpuModelId;
    saveDemoPrefs(prefs);
    const loaded = webgpuEngine.getLoadedInfo();
    if (loaded) {
      if (loaded.modelId !== prefs.webgpuModelId) {
        loadWebgpuBtn.textContent = '切换并加载模型';
        loadWebgpuBtn.disabled = false;
      } else {
        loadWebgpuBtn.textContent = `已就绪 (${loaded.dtype}) ✓`;
        loadWebgpuBtn.disabled = true;
      }
    }
    refreshStatusHeader();
  });

  loadWebgpuBtn.addEventListener('click', async () => {
    const modelId = webgpuModelSelect.value as WebGpuModelId;
    prefs.webgpuModelId = modelId;
    loadWebgpuBtn.disabled = true;
    webgpuModelSelect.disabled = true;
    loadWebgpuBtn.textContent = '正在加载模型…';
    webgpuProgressWrap.hidden = false;
    try {
      const loaded = await webgpuEngine.load({
        modelId,
        ...(webgpuSupport ? { dtype: webgpuSupport.recommendedDtype } : {}),
      });
      activeBackendChoice = 'webgpu';
      prefs.backend = 'webgpu';
      const webgpuRadio = document.querySelector<HTMLInputElement>(
        'input[name="aiBackend"][value="webgpu"]'
      );
      if (webgpuRadio) webgpuRadio.checked = true;
      saveDemoPrefs(prefs);
      controller.applySettings(buildSettings());
      loadWebgpuBtn.textContent = `已就绪 (${loaded.dtype}) ✓`;
      webgpuCapBadge.className = 'cap-badge ok';
      webgpuCapBadge.textContent = `WebGPU 已加载 · ${loaded.dtype}`;
      refreshStatusHeader();
    } catch (err) {
      loadWebgpuBtn.disabled = false;
      loadWebgpuBtn.textContent = '重试加载 WebGPU AI';
      webgpuProgressText.textContent = `加载失败：${err instanceof Error ? err.message : String(err)}`;
      controller.applySettings(buildSettings());
      refreshStatusHeader();
    } finally {
      webgpuModelSelect.disabled = false;
    }
  });

  openjevUrlInput.addEventListener('change', () => {
    prefs.openjevUrl = openjevUrlInput.value.trim() || DEFAULT_SETTINGS.openjevUrl;
    saveDemoPrefs(prefs);
    controller.applySettings(buildSettings());
  });

  checkOpenJevBtn.addEventListener('click', () => {
    void runOpenJevHealthProbe(true);
  });

  const refreshContextCards = (): void => {
    prefs.ctxTechEnabled = ctxTechToggle.checked;
    prefs.ctxMeetingEnabled = ctxMeetingToggle.checked;
    ctxCardTech.hidden = !prefs.ctxTechEnabled;
    ctxCardMeeting.hidden = !prefs.ctxMeetingEnabled;
    saveDemoPrefs(prefs);
    controller.applySettings(buildSettings());
    controller.refreshContextNow();
    refreshStatusHeader();
  };
  ctxTechToggle.addEventListener('change', refreshContextCards);
  ctxMeetingToggle.addEventListener('change', refreshContextCards);

  for (const ed of [demoTextarea, demoRichEditor]) {
    ed.addEventListener('input', () => {
      refreshTelemetryClause();
    });
    ed.addEventListener('keyup', () => {
      refreshTelemetryClause();
      refreshStatusHeader();
    });
    ed.addEventListener('focus', () => {
      refreshStatusHeader();
    });
  }

  if (typeof ResizeObserver === 'function') {
    const ro = new ResizeObserver(() => updateViewportDockMetrics());
    ro.observe(kbdDock);
  }
  window.addEventListener('resize', updateViewportDockMetrics);
  window.visualViewport?.addEventListener('resize', updateViewportDockMetrics);
  window.visualViewport?.addEventListener('scroll', updateViewportDockMetrics);

  // Initialize controller immediately with fallback lexicon so page is interactive at 0ms
  await controller.init();
  applyTouchKeyboardVisibility(prefs.showTouchKeyboard);
  refreshStatusHeader();

  // Probe WebGPU & Chrome Built-in AI capabilities (read-only, 0 MB download)
  void probeWebGpuSupport().then((info) => {
    webgpuSupport = info;
    if (!info.supported) {
      webgpuCapBadge.className = 'cap-badge warn';
      webgpuCapBadge.textContent = 'WebGPU 不可用';
      loadWebgpuBtn.disabled = true;
      loadWebgpuBtn.textContent = '当前浏览器不支持 WebGPU';
      webgpuIosWarning.hidden = false;
      webgpuIosWarning.textContent = info.reason || '当前设备不支持 WebGPU，已使用本地启发式引擎。';
    } else {
      webgpuCapBadge.className = 'cap-badge ok';
      webgpuCapBadge.textContent = info.hasFp16
        ? 'WebGPU + shader-f16 (q4f16)'
        : 'WebGPU fp32 (q4)';
      if (info.iosMemoryWarning && info.advisory) {
        webgpuIosWarning.hidden = false;
        webgpuIosWarning.textContent = info.advisory;
      }
    }
  });

  void probeChromeBuiltinAvailability().then((probe) => {
    if (probe.available) {
      chromeBuiltinOption.hidden = false;
      chromeBuiltinDetail.textContent = probe.detail;
    }
  });

  // Load full compiled lexicon JSON once (prefer inline standalone payload when present so file:// / Downloads works offline)
  const loadDemoLexicon = async (): Promise<LexiconData> => {
    const inlineEl = document.getElementById('voidinput-inline-lexicon');
    const inlineRaw = inlineEl?.textContent?.trim();
    if (inlineRaw) {
      try {
        const parsed = JSON.parse(inlineRaw) as Partial<LexiconData>;
        if (parsed && typeof parsed === 'object' && parsed.chars && parsed.phrases && parsed.english) {
          return parsed as LexiconData;
        }
      } catch {
        // Fall through to URL fetch
      }
    }
    return loadLexiconFromUrl('./data/lexicon.json');
  };

  void loadDemoLexicon().then((lexicon) => {
    controller.setLexicon(lexicon);
    let totalEntries = Object.keys(lexicon.english).length;
    for (const arr of Object.values(lexicon.chars)) totalEntries += arr.length;
    for (const arr of Object.values(lexicon.phrases)) totalEntries += arr.length;
    const totalK = Math.round(totalEntries / 1000);
    dictStatusPill.textContent = `词典 ${totalK}K 词条`;
    refreshStatusHeader();
  });

  // Clean up test/demo hooks safely on page unload
  window.addEventListener('pagehide', () => {
    replayAbort?.abort();
    void webgpuEngine.dispose();
  });
}

if (typeof document !== 'undefined') {
  const autoStart = (): void => {
    if (document.getElementById('demoTextarea')) {
      void initDemo();
    }
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', autoStart);
  } else {
    autoStart();
  }
}

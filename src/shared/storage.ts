import { isInputSchemeId } from '../core/shuangpin';
import { normalizeFuzzyPinyinRules } from '../core/fuzzy-pinyin';
import {
  DEFAULT_SETTINGS,
  STORAGE_KEY_SETTINGS,
  STORAGE_KEY_SITE_STATES,
  STORAGE_KEY_USER_LEXICON,
} from './constants';
import type {
  AppScopeKey,
  SiteStateEntry,
  SiteStateMap,
  UserLexiconData,
  VoidInputSettings,
} from './types';

function hasChromeStorage(): boolean {
  return typeof chrome !== 'undefined' && Boolean(chrome.storage?.local);
}

export async function loadSettings(): Promise<VoidInputSettings> {
  if (!hasChromeStorage()) {
    return { ...DEFAULT_SETTINGS };
  }
  const result = await chrome.storage.local.get(STORAGE_KEY_SETTINGS);
  const raw = result[STORAGE_KEY_SETTINGS] as Partial<VoidInputSettings> | undefined;
  const merged: VoidInputSettings = { ...DEFAULT_SETTINGS, ...(raw ?? {}) };
  merged.enableGoogleDocs = Boolean(merged.enableGoogleDocs);
  merged.logCorrections = Boolean(merged.logCorrections);
  merged.fuzzyPinyin = normalizeFuzzyPinyinRules(merged.fuzzyPinyin);
  if (!isInputSchemeId(merged.pinyinScheme)) {
    merged.pinyinScheme = DEFAULT_SETTINGS.pinyinScheme;
  }
  // Auto-migrate legacy untouched v0.2.5/v0.2.6 defaults to the new v0.2.7 hotkey layout
  // (Ctrl+Space toggles VoidInput on/off; single Shift tap opens the inline Slot-Machine drum).
  if (
    raw &&
    raw.toggleHotkey === 'shift-tap' &&
    (!raw.reselectHotkey || raw.reselectHotkey === 'Ctrl+Space')
  ) {
    merged.toggleHotkey = 'ctrl-space';
    merged.reselectHotkey = 'Shift';
    await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: merged });
  }
  return merged;
}

export async function saveSettings(
  patch: Partial<VoidInputSettings>
): Promise<VoidInputSettings> {
  const current = await loadSettings();
  const next: VoidInputSettings = { ...current, ...patch };
  next.enableGoogleDocs = Boolean(next.enableGoogleDocs);
  next.logCorrections = Boolean(next.logCorrections);
  next.fuzzyPinyin = normalizeFuzzyPinyinRules(next.fuzzyPinyin);
  if (hasChromeStorage()) {
    await chrome.storage.local.set({ [STORAGE_KEY_SETTINGS]: next });
  }
  return next;
}

export async function loadSiteStates(): Promise<SiteStateMap> {
  if (!hasChromeStorage()) {
    return {};
  }
  const result = await chrome.storage.local.get(STORAGE_KEY_SITE_STATES);
  return (result[STORAGE_KEY_SITE_STATES] as SiteStateMap | undefined) ?? {};
}

export async function getSiteState(
  scopeKey: AppScopeKey,
  defaultActive: boolean
): Promise<boolean> {
  const states = await loadSiteStates();
  const entry = states[scopeKey];
  return entry ? entry.active : defaultActive;
}

export async function setSiteState(
  scopeKey: AppScopeKey,
  entry: Omit<SiteStateEntry, 'updatedAt'>
): Promise<SiteStateMap> {
  const states = await loadSiteStates();
  const next: SiteStateMap = {
    ...states,
    [scopeKey]: {
      ...entry,
      updatedAt: Date.now(),
    },
  };
  if (hasChromeStorage()) {
    await chrome.storage.local.set({ [STORAGE_KEY_SITE_STATES]: next });
  }
  return next;
}

export async function deleteSiteState(scopeKey: AppScopeKey): Promise<SiteStateMap> {
  const states = await loadSiteStates();
  const next = { ...states };
  delete next[scopeKey];
  if (hasChromeStorage()) {
    await chrome.storage.local.set({ [STORAGE_KEY_SITE_STATES]: next });
  }
  return next;
}

export async function loadUserLexicon(): Promise<UserLexiconData> {
  const empty: UserLexiconData = { unigrams: {}, bigrams: {}, meta: {}, updatedAt: 0 };
  if (!hasChromeStorage()) {
    return empty;
  }
  try {
    const result = await chrome.storage.local.get(STORAGE_KEY_USER_LEXICON);
    const raw = result[STORAGE_KEY_USER_LEXICON] as Partial<UserLexiconData> | undefined;
    return {
      unigrams: raw?.unigrams && typeof raw.unigrams === 'object' ? raw.unigrams : {},
      bigrams: raw?.bigrams && typeof raw.bigrams === 'object' ? raw.bigrams : {},
      meta: raw?.meta && typeof raw.meta === 'object' ? raw.meta : {},
      updatedAt: typeof raw?.updatedAt === 'number' ? raw.updatedAt : 0,
    };
  } catch {
    return empty;
  }
}

export async function saveUserLexicon(data: UserLexiconData): Promise<void> {
  if (!hasChromeStorage()) {
    return;
  }
  try {
    await chrome.storage.local.set({ [STORAGE_KEY_USER_LEXICON]: data });
  } catch {
    // Ignore storage quota errors gracefully
  }
}

import { DEFAULT_SETTINGS } from '../shared/constants';
import { getSiteState, loadSettings, setSiteState } from '../shared/storage';
import type { ActivationMode, AppScopeKey, ToggleHotkey } from '../shared/types';
import { getDeepActiveElement } from './editor-adapter';

export type ScopeLocation = Pick<
  Location,
  'origin' | 'protocol' | 'host' | 'hostname' | 'pathname'
> & {
  href?: string;
};

/**
 * Origins hosting genuinely distinct web apps under their first URL path segment.
 * For example, docs.google.com/document vs docs.google.com/spreadsheets.
 */
export const MULTI_APP_HOSTNAMES = new Set<string>(['docs.google.com']);

const BYPASSED_INPUT_TYPES = new Set<string>([
  'password',
  'email',
  'url',
  'number',
  'tel',
  'hidden',
  'date',
  'time',
  'datetime-local',
  'month',
  'week',
  'color',
  'range',
  'file',
  'checkbox',
  'radio',
  'button',
  'submit',
  'reset',
  'image',
]);

const BYPASSED_INPUT_MODES = new Set<string>([
  'numeric',
  'decimal',
  'tel',
  'email',
  'url',
]);

function resolveOrigin(loc: ScopeLocation): string {
  if (loc.origin && loc.origin !== 'null') {
    return loc.origin;
  }
  if (loc.protocol && loc.host) {
    return `${loc.protocol}//${loc.host}`;
  }
  return loc.host || '';
}

function resolveHostname(loc: ScopeLocation, origin: string): string {
  if (loc.hostname) {
    return loc.hostname.toLowerCase();
  }
  if (origin) {
    try {
      return new URL(origin).hostname.toLowerCase();
    } catch {
      return '';
    }
  }
  return '';
}

/**
 * Detect whether the current page is running inside an installed standalone PWA window.
 */
export function detectStandalonePwa(): boolean {
  if (typeof window === 'undefined') {
    return false;
  }
  try {
    if (
      typeof window.matchMedia === 'function' &&
      (window.matchMedia('(display-mode: standalone)').matches ||
        window.matchMedia('(display-mode: window-controls-overlay)').matches)
    ) {
      return true;
    }
  } catch {
    // Ignore matchMedia failures in restricted contexts
  }
  if (typeof navigator !== 'undefined') {
    const nav = navigator as Navigator & { standalone?: boolean };
    if (nav.standalone === true) {
      return true;
    }
  }
  return false;
}

/**
 * Compute an independent persistence scope key for the current webpage or installed PWA.
 *
 * - Standalone PWAs: `pwa://${origin}${scopePath}`
 * - Known multi-app origins (e.g. docs.google.com): `${origin}/${firstSegment}`
 * - Standard web origins: `${origin}`
 */
export function computeAppScopeKey(
  loc: ScopeLocation,
  opts?: { isPwa?: boolean; manifestScope?: string | null }
): AppScopeKey {
  const origin = resolveOrigin(loc);
  const hostname = resolveHostname(loc, origin);
  const isPwa = opts?.isPwa !== undefined ? opts.isPwa : detectStandalonePwa();

  if (isPwa) {
    let scopePath = '/';
    if (opts?.manifestScope) {
      try {
        const base = origin || 'https://localhost';
        const resolved = new URL(opts.manifestScope, base);
        scopePath = resolved.pathname || '/';
      } catch {
        scopePath = opts.manifestScope.startsWith('/')
          ? opts.manifestScope
          : `/${opts.manifestScope}`;
      }
    } else if (MULTI_APP_HOSTNAMES.has(hostname)) {
      const firstSeg = loc.pathname.split('/').filter(Boolean)[0];
      if (firstSeg) {
        scopePath = `/${firstSeg}`;
      }
    }
    return `pwa://${origin}${scopePath}`;
  }

  if (MULTI_APP_HOSTNAMES.has(hostname)) {
    const firstSeg = loc.pathname.split('/').filter(Boolean)[0];
    if (firstSeg) {
      return `${origin}/${firstSeg}`;
    }
  }

  return origin;
}

function closestAcrossShadow(el: Element, selector: string): Element | null {
  let cur: Element | null = el;
  const visited = new Set<Element>();
  while (cur && !visited.has(cur)) {
    visited.add(cur);
    const matched = cur.closest?.(selector) ?? null;
    if (matched) {
      return matched;
    }
    const root = cur.getRootNode?.();
    if (!root || root.nodeType !== 11) {
      break;
    }
    cur = (root as ShadowRoot).host ?? null;
  }
  return null;
}

/**
 * Layer 3 temporary field-level security / non-text / terminal bypass check.
 * Note: `<input type="search">` intentionally stays ACTIVE.
 */
export function isBypassedField(el: Element | null): boolean {
  if (!el) {
    return false;
  }

  // Explicit opt-out on element or ancestor (including across ShadowRoot hosts)
  const ignored = closestAcrossShadow(el, '[data-voidinput-ignore]');
  if (ignored && ignored.getAttribute('data-voidinput-ignore') !== 'false') {
    return true;
  }

  // Disabled or read-only fields
  if (
    el.hasAttribute('disabled') ||
    el.hasAttribute('readonly') ||
    el.getAttribute('aria-disabled') === 'true' ||
    el.getAttribute('aria-readonly') === 'true'
  ) {
    return true;
  }

  const formControl = el as HTMLInputElement | HTMLTextAreaElement;
  if (formControl.disabled === true || formControl.readOnly === true) {
    return true;
  }

  // Terminal emulators (xterm.js, etc.)
  if (
    el.classList?.contains('xterm') ||
    el.classList?.contains('xterm-helper-textarea') ||
    closestAcrossShadow(
      el,
      '.xterm, .xterm-screen, .xterm-viewport, [data-terminal="true"], [role="terminal"]'
    )
  ) {
    return true;
  }

  // Sensitive / structured autocomplete tokens
  const autocomplete = (el.getAttribute('autocomplete') ?? '').trim().toLowerCase();
  if (autocomplete) {
    const tokens = autocomplete.split(/\s+/);
    for (const token of tokens) {
      if (
        token === 'one-time-code' ||
        token === 'current-password' ||
        token === 'new-password' ||
        token.startsWith('cc-')
      ) {
        return true;
      }
    }
  }

  // <input> type & inputmode filtering (keep 'text' and 'search' active)
  if (el.tagName.toUpperCase() === 'INPUT') {
    const rawType = (
      el.getAttribute('type') ??
      (el as HTMLInputElement).type ??
      'text'
    )
      .trim()
      .toLowerCase();
    if (BYPASSED_INPUT_TYPES.has(rawType)) {
      return true;
    }

    const inputMode = (el.getAttribute('inputmode') ?? '').trim().toLowerCase();
    if (BYPASSED_INPUT_MODES.has(inputMode)) {
      return true;
    }
  }

  return false;
}

export interface AppStateChangeEvent {
  active: boolean;
  scopeKey: AppScopeKey;
  mode: ActivationMode;
}

export type AppStateListener = (event: AppStateChangeEvent) => void;

export interface AppStateManagerOptions {
  loc?: ScopeLocation;
  defaultActive?: boolean;
  isPwa?: boolean;
  manifestScope?: string | null;
  title?: string;
  onChange?: AppStateListener;
}

/**
 * Manages independent per-tab / per-PWA IME activation state across:
 * - L1: isolated in-memory runtime boolean per tab / PWA instance
 * - L2: persisted site/app preference via chrome.storage.local (`storage.ts`)
 * - L3: dynamic field-level security/terminal bypass via `isBypassedField`
 */
export class AppStateManager {
  readonly scopeKey: AppScopeKey;
  readonly isPwa: boolean;

  private _active: boolean;
  private defaultActive: boolean;
  private defaultTitle?: string;
  private listeners = new Set<AppStateListener>();

  constructor(options: AppStateManagerOptions = {}) {
    const loc: ScopeLocation =
      options.loc ??
      (typeof window !== 'undefined' && window.location
        ? window.location
        : {
            origin: '',
            protocol: 'https:',
            host: '',
            hostname: '',
            pathname: '/',
          });

    this.isPwa = options.isPwa !== undefined ? options.isPwa : detectStandalonePwa();
    this.scopeKey = computeAppScopeKey(loc, {
      isPwa: this.isPwa,
      manifestScope: options.manifestScope,
    });
    this.defaultActive = options.defaultActive ?? DEFAULT_SETTINGS.defaultActive;
    this._active = this.defaultActive;
    this.defaultTitle = options.title;
    if (options.onChange) {
      this.listeners.add(options.onChange);
    }
  }

  get active(): boolean {
    return this._active;
  }

  isActive(): boolean {
    return this._active;
  }

  getScopeKey(): AppScopeKey {
    return this.scopeKey;
  }

  setDefaultActive(defaultActive: boolean): void {
    this.defaultActive = defaultActive;
  }

  /**
   * Hydrate L1 runtime state from L2 site/PWA persistence (falling back to global defaultActive).
   */
  async init(defaultActive?: boolean): Promise<boolean> {
    if (defaultActive !== undefined) {
      this.defaultActive = defaultActive;
    } else {
      const settings = await loadSettings();
      this.defaultActive = settings.defaultActive;
    }
    this._active = await getSiteState(this.scopeKey, this.defaultActive);
    return this._active;
  }

  /**
   * Update L1 tab runtime state synchronously and optionally persist to L2 storage.
   * Other open tabs keep their own L1 runtime state independently.
   */
  async setActive(
    nextActive: boolean,
    opts?: { persist?: boolean; title?: string; activeElement?: Element | null }
  ): Promise<boolean> {
    const changed = this._active !== nextActive;
    this._active = nextActive;

    if (changed) {
      const mode = this.getEffectiveMode(opts?.activeElement);
      const evt: AppStateChangeEvent = {
        active: this._active,
        scopeKey: this.scopeKey,
        mode,
      };
      for (const listener of this.listeners) {
        listener(evt);
      }
    }

    if (opts?.persist !== false) {
      const title =
        opts?.title ??
        this.defaultTitle ??
        (typeof document !== 'undefined' ? document.title : undefined);
      await setSiteState(this.scopeKey, {
        active: nextActive,
        title: title || undefined,
        isPwa: this.isPwa,
      });
    }

    return this._active;
  }

  async toggle(opts?: {
    persist?: boolean;
    title?: string;
    activeElement?: Element | null;
  }): Promise<boolean> {
    return this.setActive(!this._active, opts);
  }

  /**
   * Compute L3 effective mode for the current active element.
   */
  getEffectiveMode(
    activeElement: Element | null = typeof document !== 'undefined'
      ? getDeepActiveElement(document)
      : null
  ): ActivationMode {
    if (!this._active) {
      return 'inactive';
    }
    if (activeElement && isBypassedField(activeElement)) {
      return 'bypassed';
    }
    return 'active';
  }

  onStateChange(listener: AppStateListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }
}

export interface ShiftTapDetectorOptions {
  /** Maximum press duration in ms to count as a standalone Shift tap (default 350ms). */
  maxTapMs?: number;
  /** Clock provider for deterministic testing (default Date.now). */
  now?: () => number;
  /** Enabled toggle hotkeys (default all three). */
  enabledHotkeys?: ToggleHotkey[];
  /** Optional callback fired when a toggle hotkey triggers. */
  onToggle?: (hotkey: ToggleHotkey, event: KeyboardEvent) => void;
}

/**
 * Clean Shift-tap detector with zero false positives on Shift+Letter, Shift+Click,
 * held Shift repeats, or modifier combos, plus secondary `Ctrl+Space` and `Alt+Shift+V`.
 */
export class ShiftTapDetector {
  private readonly maxTapMs: number;
  private readonly now: () => number;
  private enabledHotkeys: Set<ToggleHotkey>;
  private readonly onToggle?: (hotkey: ToggleHotkey, event: KeyboardEvent) => void;

  private pendingShift = false;
  private shiftDirty = false;
  private shiftDownAt = 0;

  constructor(options: ShiftTapDetectorOptions = {}) {
    this.maxTapMs = options.maxTapMs ?? 350;
    this.now = options.now ?? (() => Date.now());
    this.enabledHotkeys = new Set(
      options.enabledHotkeys ?? ['shift-tap', 'ctrl-space', 'alt-shift-v']
    );
    this.onToggle = options.onToggle;
  }

  setEnabledHotkeys(hotkeys: ToggleHotkey[]): void {
    this.enabledHotkeys = new Set(hotkeys);
  }

  cancel(): void {
    this.pendingShift = false;
    this.shiftDirty = false;
    this.shiftDownAt = 0;
  }

  reset(): void {
    this.cancel();
  }

  handleKeyDown(event: KeyboardEvent): ToggleHotkey | null {
    if (event.isComposing) {
      this.cancel();
      return null;
    }

    // Check secondary combo hotkeys first
    const isSpace = event.code === 'Space' || event.key === ' ';
    if (
      this.enabledHotkeys.has('ctrl-space') &&
      event.ctrlKey &&
      !event.altKey &&
      !event.metaKey &&
      !event.shiftKey &&
      !event.repeat &&
      isSpace
    ) {
      this.cancel();
      this.onToggle?.('ctrl-space', event);
      return 'ctrl-space';
    }

    const isKeyV = event.code === 'KeyV' || event.key.toLowerCase() === 'v';
    if (
      this.enabledHotkeys.has('alt-shift-v') &&
      event.altKey &&
      event.shiftKey &&
      !event.ctrlKey &&
      !event.metaKey &&
      !event.repeat &&
      isKeyV
    ) {
      this.cancel();
      this.onToggle?.('alt-shift-v', event);
      return 'alt-shift-v';
    }

    if (event.key === 'Shift') {
      if (event.repeat || event.ctrlKey || event.altKey || event.metaKey) {
        this.shiftDirty = true;
        this.pendingShift = false;
        return null;
      }
      // Pressing a second Shift key while one is already held invalidates clean tap
      if (this.pendingShift) {
        this.shiftDirty = true;
        return null;
      }
      this.pendingShift = true;
      this.shiftDirty = false;
      this.shiftDownAt = this.now();
      return null;
    }

    // Any non-Shift keydown invalidates an in-flight Shift tap
    if (this.pendingShift) {
      this.shiftDirty = true;
    }
    return null;
  }

  handleKeyUp(event: KeyboardEvent): ToggleHotkey | null {
    if (event.key !== 'Shift') {
      return null;
    }

    const isClean =
      this.enabledHotkeys.has('shift-tap') &&
      this.pendingShift &&
      !this.shiftDirty &&
      !event.ctrlKey &&
      !event.altKey &&
      !event.metaKey &&
      this.now() - this.shiftDownAt < this.maxTapMs;

    this.cancel();

    if (isClean) {
      this.onToggle?.('shift-tap', event);
      return 'shift-tap';
    }
    return null;
  }
}

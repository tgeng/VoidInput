import type { ReselectOption } from '../core/decoder';
import type { DecodedSegment } from '../shared/types';
import { getCaretClientRect } from './caret-indicator';
import {
  getGoogleDocsTopDocument,
  isGoogleDocsInputElement,
} from './google-docs-adapter';

export interface ReselectBarOptions {
  /** Number of visible drum rows on each side of the transparent center window (default 2). */
  reelRadius?: number;
  /** Default selection callback when user clicks a candidate. */
  onSelect?: (candidateIndex: number, candidateText: string) => void;
  /** Callback when user scrolls mouse wheel or clicks the up/down step arrows. */
  onStep?: (delta: number) => void;
}

export interface ReselectBarShowOptions {
  element: Element;
  segment: DecodedSegment;
  /** Optional rich slot-machine options (falls back to segment.alternatives) */
  options?: ReselectOption[];
  selectedIndex?: number;
  /** Number of English/raw options placed above the initial center slot */
  enCount?: number;
  /** Number of Chinese options placed below the initial center slot */
  zhCount?: number;
  /** 'char' for single-character Chinese drum; 'word' for English/raw token */
  targetMode?: 'char' | 'word';
  /** Raw Xiaohe syllable or English token currently targeted */
  targetRaw?: string;
  isMultiline: boolean;
  /** Exact screen rect of the target character/word in the input box */
  rect?: DOMRect | null;
  onSelect?: (candidateIndex: number, candidateText: string) => void;
}

export interface ReselectBarState {
  visible: boolean;
  raw: string;
  candidates: string[];
  selectedIndex: number;
  enCount: number;
  zhCount: number;
  targetMode: 'char' | 'word';
  hint: string;
  layout: 'vertical';
}

type PopoverHostElement = HTMLDivElement & {
  popover?: string;
  showPopover?: () => void;
  hidePopover?: () => void;
};

function detectDarkSurfaceFromTextColor(colorStr?: string): boolean {
  if (!colorStr) return false;
  const match = colorStr.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i);
  if (!match) return false;
  const r = Number(match[1]);
  const g = Number(match[2]);
  const b = Number(match[3]);
  // High text luminance => light text on a dark surface
  const luminance = 0.299 * r + 0.587 * g + 0.114 * b;
  return luminance >= 150;
}

function segmentToOptions(segment: DecodedSegment): ReselectOption[] {
  return segment.alternatives.map((alt) => {
    const kind: ReselectOption['kind'] =
      alt === segment.raw && segment.lang !== 'en'
        ? 'raw'
        : /^[A-Za-z0-9_.'/-]+$/.test(alt)
          ? 'en'
          : [...alt].length >= 2
            ? 'phrase'
            : 'char';
    return {
      text: alt,
      replacementText: alt,
      startSegIndex: 0,
      endSegIndex: 0,
      raw: segment.raw,
      kind,
      learnRaw: segment.raw,
      learnText: alt,
    };
  });
}

/**
 * Borderless Direct-Overlay Inline Slot-Machine Drum mounted in `#top-layer`
 * (`popover="manual"` + closed Shadow DOM).
 *
 * - **Center slot (current selected char/word)**: 100% transparent, click-through window
 *   aligned over the real character in the input box — NEVER covers or duplicates the typed text!
 * - **Upper & Lower candidate slots**: borderless, subtle contrast-tinted frosted chips floating
 *   directly above (English/raw) and below (unlimited Chinese) the target character, automatically
 *   adapting to light/dark editors and inheriting input typography.
 */
export class ReselectBar {
  private readonly reelRadius: number;
  private readonly defaultOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;
  private readonly onStep?: (delta: number) => void;

  private host: PopoverHostElement | null = null;
  private shadow: ShadowRoot | null = null;
  private barEl: HTMLDivElement | null = null;
  private topArrowEl: HTMLDivElement | null = null;
  private listEl: HTMLDivElement | null = null;
  private metaEl: HTMLDivElement | null = null;

  private visible = false;
  private popoverOpen = false;
  private currentRaw = '';
  private currentOptions: ReselectOption[] = [];
  private currentSelectedIndex = -1;
  private currentEnCount = 0;
  private currentZhCount = 0;
  private currentTargetMode: 'char' | 'word' = 'char';
  private currentOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;
  private wheelAccumY = 0;
  private lastWheelAt = 0;
  private lastWheelStepAt = 0;
  private touchSwipeActive = false;
  private touchStartY = 0;
  private touchLastY = 0;
  private touchAccumY = 0;
  private touchMoved = false;
  private pendingTouchAction:
    | { kind: 'candidate'; index: number }
    | { kind: 'step'; delta: number }
    | null = null;
  private readonly handledTouchEvents = new WeakSet<Event>();

  constructor(options: ReselectBarOptions = {}) {
    this.reelRadius = Math.max(1, Math.min(4, options.reelRadius ?? 2));
    this.defaultOnSelect = options.onSelect;
    this.onStep = options.onStep;
  }

  isVisible(): boolean {
    return this.visible;
  }

  getHostElement(): HTMLDivElement | null {
    return this.host;
  }

  getState(): ReselectBarState {
    return {
      visible: this.visible,
      raw: this.currentRaw,
      candidates: this.currentOptions.map((o) => o.text),
      selectedIndex: this.currentSelectedIndex,
      enCount: this.currentEnCount,
      zhCount: this.currentZhCount,
      targetMode: this.currentTargetMode,
      hint: '↑/↓',
      layout: 'vertical',
    };
  }

  private ensureMounted(doc: Document): void {
    if (this.host && this.host.isConnected) {
      return;
    }
    this.popoverOpen = false;

    const host = doc.createElement('div') as PopoverHostElement;
    host.setAttribute('data-voidinput-ui', 'reselect-bar');
    try {
      host.setAttribute('popover', 'manual');
    } catch {
      // Ignore if popover attribute is unsupported
    }

    host.style.cssText = [
      'position: fixed',
      'inset: 0',
      'width: 0',
      'height: 0',
      'margin: 0',
      'padding: 0',
      'border: 0',
      'overflow: visible',
      'background: transparent',
      'pointer-events: none',
      'user-select: none',
      '-webkit-user-select: none',
      'z-index: 2147483647',
    ].join('; ');

    const shadow = host.attachShadow({ mode: 'closed' });

    const styleEl = doc.createElement('style');
    styleEl.textContent = `
      :host {
        position: fixed !important;
        inset: 0 !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        border: 0 !important;
        overflow: visible !important;
        background: transparent !important;
        pointer-events: none !important;
        user-select: none !important;
        -webkit-user-select: none !important;
        z-index: 2147483647 !important;
      }
      .vi-bar {
        --vi-chip-bg: rgba(226, 232, 240, 0.88);
        --vi-chip-hover-bg: rgba(203, 213, 225, 0.96);
        --vi-chip-fg: #1e293b;
        --vi-chip-en-fg: #2563eb;
        --vi-meta-fg: #64748b;
        position: fixed;
        top: 0;
        left: 0;
        display: none;
        flex-direction: column;
        align-items: center;
        gap: 2px;
        padding: 0;
        background: transparent;
        border: none;
        box-shadow: none;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", system-ui, sans-serif;
        font-size: 14px;
        line-height: 1.25;
        pointer-events: none;
        user-select: none;
        -webkit-user-select: none;
        touch-action: none;
        opacity: 0;
        transition: opacity 80ms ease;
      }
      .vi-bar[data-theme="dark"] {
        --vi-chip-bg: rgba(54, 59, 76, 0.84);
        --vi-chip-hover-bg: rgba(74, 81, 104, 0.95);
        --vi-chip-fg: #e2e8f0;
        --vi-chip-en-fg: #93c5fd;
        --vi-meta-fg: #94a3b8;
      }
      .vi-bar[data-visible="true"] {
        display: flex;
        opacity: 1;
      }
      .vi-step-btn {
        height: 12px;
        min-width: 22px;
        padding: 0 5px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 999px;
        border: none;
        font-size: 9px;
        line-height: 1;
        color: var(--vi-chip-en-fg);
        background: var(--vi-chip-bg);
        pointer-events: auto;
        cursor: pointer;
        touch-action: none;
        opacity: 0.68;
        transition: opacity 70ms ease, background-color 70ms ease;
      }
      .vi-step-btn:hover {
        opacity: 1;
        background: var(--vi-chip-hover-bg);
      }
      .vi-step-btn[data-empty="true"] {
        visibility: hidden;
        pointer-events: none;
      }
      .vi-cands {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 2px;
        pointer-events: none;
      }
      .vi-slot-empty {
        height: 22px;
        min-width: 26px;
        pointer-events: none;
      }
      .vi-cand {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 28px;
        max-width: 168px;
        height: 22px;
        padding: 0 6px;
        border-radius: 5px;
        border: none;
        box-shadow: none;
        background: var(--vi-chip-bg);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        color: var(--vi-chip-fg);
        pointer-events: auto;
        cursor: pointer;
        touch-action: none;
        transform-origin: center center;
        transition: background-color 70ms ease, opacity 70ms ease, transform 70ms ease;
      }
      .vi-cand[data-kind="en"],
      .vi-cand[data-kind="raw"] {
        color: var(--vi-chip-en-fg);
      }
      .vi-cand[data-dist="1"] {
        opacity: 0.88;
        transform: scale(0.96);
      }
      .vi-cand[data-dist="2"] {
        opacity: 0.48;
        transform: scale(0.86);
      }
      .vi-cand[data-active="false"]:hover {
        background: var(--vi-chip-hover-bg);
        opacity: 1;
        transform: scale(1);
      }
      /* Center slot: 100% transparent click-through window so the real character inside the input box stays unobstructed */
      .vi-cand[data-active="true"] {
        height: var(--vi-center-h, 24px);
        min-width: var(--vi-center-w, 24px);
        padding: 0;
        background: transparent !important;
        backdrop-filter: none !important;
        -webkit-backdrop-filter: none !important;
        border: none !important;
        box-shadow: none !important;
        pointer-events: none !important;
        cursor: default;
        opacity: 1;
        transform: none;
      }
      .vi-cand[data-active="true"] .vi-text {
        visibility: hidden;
        color: transparent;
      }
      .vi-text {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
      }
      .vi-meta {
        display: inline-flex;
        align-items: center;
        gap: 3px;
        height: 13px;
        padding: 0 5px;
        border-radius: 999px;
        border: none;
        background: var(--vi-chip-bg);
        color: var(--vi-meta-fg);
        font-size: 9px;
        line-height: 1;
        font-variant-numeric: tabular-nums;
        pointer-events: auto;
        cursor: pointer;
        touch-action: none;
        opacity: 0.68;
        white-space: nowrap;
        transition: opacity 70ms ease, background-color 70ms ease;
      }
      .vi-meta:hover {
        opacity: 1;
        background: var(--vi-chip-hover-bg);
      }
    `;

    const barEl = doc.createElement('div');
    barEl.className = 'vi-bar';
    barEl.setAttribute('role', 'listbox');
    barEl.setAttribute('data-visible', 'false');
    barEl.addEventListener('mousedown', (e) => {
      e.preventDefault();
    });
    barEl.addEventListener(
      'touchstart',
      (e) => {
        this.handleTouchStart(e, null);
      },
      { passive: false }
    );
    barEl.addEventListener(
      'touchmove',
      (e) => {
        this.handleTouchMove(e);
      },
      { passive: false }
    );
    barEl.addEventListener('touchend', (e) => {
      this.handleTouchEnd(e);
    });
    barEl.addEventListener('touchcancel', (e) => {
      this.handleTouchCancel(e);
    });
    barEl.addEventListener(
      'wheel',
      (e) => {
        if (!this.visible || this.currentOptions.length <= 1) return;
        e.preventDefault();
        e.stopPropagation();

        const dy =
          e.deltaMode === 1
            ? e.deltaY * 24
            : e.deltaMode === 2
              ? e.deltaY * 240
              : e.deltaY;
        if (Math.abs(dy) < 0.5) return;

        const now = Date.now();
        if (
          now - this.lastWheelAt > 220 ||
          (this.wheelAccumY !== 0 && Math.sign(dy) !== Math.sign(this.wheelAccumY))
        ) {
          this.wheelAccumY = 0;
        }
        this.lastWheelAt = now;
        this.wheelAccumY += dy;

        if (Math.abs(this.wheelAccumY) >= 40 && now - this.lastWheelStepAt >= 45) {
          const delta = this.wheelAccumY > 0 ? 1 : -1;
          this.wheelAccumY = 0;
          this.lastWheelStepAt = now;
          this.stepBy(delta);
        }
      },
      { passive: false }
    );

    const topArrowEl = doc.createElement('div');
    topArrowEl.className = 'vi-step-btn';
    topArrowEl.textContent = '▲';
    topArrowEl.addEventListener('mousedown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.stepBy(-1);
    });
    topArrowEl.addEventListener(
      'touchstart',
      (e) => {
        this.handleTouchStart(e, { kind: 'step', delta: -1 });
      },
      { passive: false }
    );

    const listEl = doc.createElement('div');
    listEl.className = 'vi-cands';

    const metaEl = doc.createElement('div');
    metaEl.className = 'vi-meta';
    metaEl.addEventListener('mousedown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.stepBy(1);
    });
    metaEl.addEventListener(
      'touchstart',
      (e) => {
        this.handleTouchStart(e, { kind: 'step', delta: 1 });
      },
      { passive: false }
    );

    barEl.appendChild(topArrowEl);
    barEl.appendChild(listEl);
    barEl.appendChild(metaEl);

    shadow.appendChild(styleEl);
    shadow.appendChild(barEl);

    const mountPoint = doc.documentElement ?? doc.body;
    mountPoint?.appendChild(host);

    this.host = host;
    this.shadow = shadow;
    this.barEl = barEl;
    this.topArrowEl = topArrowEl;
    this.listEl = listEl;
    this.metaEl = metaEl;
  }

  private getTouchClientY(e: TouchEvent): number | null {
    const t = e.touches?.[0] ?? e.changedTouches?.[0];
    return t && typeof t.clientY === 'number' ? t.clientY : null;
  }

  private resetTouchState(): void {
    this.touchSwipeActive = false;
    this.touchStartY = 0;
    this.touchLastY = 0;
    this.touchAccumY = 0;
    this.touchMoved = false;
    this.pendingTouchAction = null;
  }

  private handleTouchStart(
    e: TouchEvent,
    pendingAction:
      | { kind: 'candidate'; index: number }
      | { kind: 'step'; delta: number }
      | null
  ): void {
    if (this.handledTouchEvents.has(e)) return;
    this.handledTouchEvents.add(e);
    if (!this.visible || this.currentOptions.length <= 1) return;
    e.preventDefault();
    const y = this.getTouchClientY(e);
    if (y === null) return;
    this.touchSwipeActive = true;
    this.touchStartY = y;
    this.touchLastY = y;
    this.touchAccumY = 0;
    this.touchMoved = false;
    this.pendingTouchAction = pendingAction;
  }

  private handleTouchMove(e: TouchEvent): void {
    if (this.handledTouchEvents.has(e)) return;
    this.handledTouchEvents.add(e);
    if (!this.visible || this.currentOptions.length <= 1 || !this.touchSwipeActive) return;
    const y = this.getTouchClientY(e);
    if (y === null) return;
    e.preventDefault();

    const dy = y - this.touchLastY;
    this.touchLastY = y;
    if (!this.touchMoved && Math.abs(y - this.touchStartY) >= 8) {
      this.touchMoved = true;
    }
    this.touchAccumY += dy;
    if (!this.touchMoved) {
      return;
    }

    e.stopPropagation();
    const STEP_PX = 24;
    let steps = 0;
    const maxSteps = this.currentOptions.length;
    while (Math.abs(this.touchAccumY) >= STEP_PX && steps < maxSteps) {
      const delta = this.touchAccumY < 0 ? 1 : -1;
      this.touchAccumY -= Math.sign(this.touchAccumY) * STEP_PX;
      this.stepBy(delta);
      steps++;
    }
  }

  private handleTouchEnd(e: TouchEvent): void {
    if (this.handledTouchEvents.has(e)) return;
    this.handledTouchEvents.add(e);
    const action =
      this.touchSwipeActive && !this.touchMoved ? this.pendingTouchAction : null;
    this.resetTouchState();
    if (!action || !this.visible) return;
    e.preventDefault();
    if (action.kind === 'candidate') {
      this.selectCandidate(action.index);
    } else {
      this.stepBy(action.delta);
    }
  }

  private handleTouchCancel(e: TouchEvent): void {
    if (this.handledTouchEvents.has(e)) return;
    this.handledTouchEvents.add(e);
    this.resetTouchState();
  }

  private stepBy(delta: number): void {
    if (!this.visible || this.currentOptions.length <= 1) return;
    if (this.onStep) {
      this.onStep(delta);
      return;
    }
    const next = Math.max(
      0,
      Math.min(this.currentOptions.length - 1, this.currentSelectedIndex + delta)
    );
    if (next !== this.currentSelectedIndex) {
      this.updateSelection(next);
    }
  }

  private isPopoverCurrentlyOpen(): boolean {
    if (!this.host) {
      return false;
    }
    try {
      if (typeof this.host.matches === 'function' && this.host.matches(':popover-open')) {
        return true;
      }
    } catch {
      // Ignore if :popover-open selector is unsupported
    }
    return this.popoverOpen;
  }

  private openTopLayer(): void {
    if (!this.host || typeof this.host.showPopover !== 'function') {
      return;
    }
    if (this.isPopoverCurrentlyOpen()) {
      return;
    }
    try {
      this.host.showPopover();
      this.popoverOpen = true;
    } catch {
      // Fallback to fixed z-index positioning
    }
  }

  private closeTopLayer(): void {
    if (!this.host || typeof this.host.hidePopover !== 'function') {
      return;
    }
    if (!this.isPopoverCurrentlyOpen()) {
      return;
    }
    try {
      this.host.hidePopover();
    } catch {
      // Ignore if already closed
    }
    this.popoverOpen = false;
  }

  private syncTypographyAndTheme(el: Element | null): void {
    if (!this.barEl || !el) return;
    const isGdocs = isGoogleDocsInputElement(el);
    const topDoc = isGdocs ? getGoogleDocsTopDocument(el) ?? el.ownerDocument : el.ownerDocument;
    const win = topDoc?.defaultView;
    const styleEl = isGdocs ? topDoc?.body ?? el : el;
    const cs = win?.getComputedStyle?.(styleEl);
    if (!cs) return;
    if (!isGdocs) {
      if (cs.fontFamily) this.barEl.style.fontFamily = cs.fontFamily;
      if (cs.fontSize) this.barEl.style.fontSize = cs.fontSize;
    } else {
      this.barEl.style.fontFamily =
        '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", sans-serif';
      this.barEl.style.fontSize = '15px';
    }
    const isDark = isGdocs ? false : detectDarkSurfaceFromTextColor(cs.color);
    this.barEl.setAttribute('data-theme', isDark ? 'dark' : 'light');
    if (cs.color && !isGdocs) {
      this.barEl.style.setProperty('--vi-chip-fg', cs.color);
    } else {
      this.barEl.style.setProperty('--vi-chip-fg', '#1f2328');
    }
  }

  private renderCandidates(): void {
    if (!this.topArrowEl || !this.listEl || !this.metaEl) {
      return;
    }
    const doc = this.listEl.ownerDocument;
    if (!doc) {
      return;
    }

    const total = this.currentOptions.length;
    const selectedIndex = Math.max(0, Math.min(this.currentSelectedIndex, total - 1));
    const hasMoreAbove = selectedIndex > this.reelRadius;
    const hasAbove = selectedIndex > 0;
    const hasBelow = selectedIndex < total - 1;

    this.topArrowEl.textContent = hasMoreAbove ? `▲ ${selectedIndex - this.reelRadius}` : '▲';
    this.topArrowEl.setAttribute('data-empty', hasAbove ? 'false' : 'true');

    this.metaEl.textContent = `${selectedIndex + 1}/${total}${hasBelow ? ' ▼' : ''}`;
    this.metaEl.title = `[${this.currentRaw}] ↑ 英文 · ↓ 中文 · 滚轮/点击选词 · Esc 取消`;

    this.listEl.textContent = '';

    // Centered 5-slot inline overlay drum:
    // offset = 0 is a transparent window over the real character in the input box;
    // only candidate offsets (-2, -1, +1, +2) render borderless subtle-contrast chips!
    for (let offset = -this.reelRadius; offset <= this.reelRadius; offset++) {
      const idx = selectedIndex + offset;
      if (idx < 0 || idx >= total) {
        const spacer = doc.createElement('div');
        spacer.className = 'vi-slot-empty';
        spacer.setAttribute('aria-hidden', 'true');
        this.listEl.appendChild(spacer);
        continue;
      }

      const opt = this.currentOptions[idx];
      const dist = Math.abs(offset);
      const isActive = offset === 0;

      const item = doc.createElement('div');
      item.className = 'vi-cand';
      item.setAttribute('role', 'option');
      item.setAttribute('data-index', String(idx));
      item.setAttribute('data-dist', String(dist));
      item.setAttribute('data-kind', opt.kind);
      item.setAttribute('data-active', isActive ? 'true' : 'false');
      item.setAttribute('aria-selected', isActive ? 'true' : 'false');

      const textSpan = doc.createElement('span');
      textSpan.className = 'vi-text';
      textSpan.textContent = opt.text;
      item.appendChild(textSpan);

      if (!isActive) {
        item.addEventListener('mousedown', (e) => {
          e.preventDefault();
          e.stopPropagation();
          this.selectCandidate(idx);
        });
        item.addEventListener(
          'touchstart',
          (e) => {
            this.handleTouchStart(e, { kind: 'candidate', index: idx });
          },
          { passive: false }
        );
        // Attach move/end/cancel on the item directly too because stepping mid-swipe
        // re-renders listEl and detaches the original touch target from barEl.
        item.addEventListener(
          'touchmove',
          (e) => {
            this.handleTouchMove(e);
          },
          { passive: false }
        );
        item.addEventListener('touchend', (e) => {
          this.handleTouchEnd(e);
        });
        item.addEventListener('touchcancel', (e) => {
          this.handleTouchCancel(e);
        });
      }

      this.listEl.appendChild(item);
    }
  }

  /**
   * Align the transparent center window directly over `rect` so upper candidates float
   * right above the character and lower candidates float right below it, never covering it.
   */
  private positionAtRect(doc: Document, rect: DOMRect | null): void {
    if (!this.barEl || !rect) {
      return;
    }
    const win = doc.defaultView;
    const vw = win?.innerWidth || 1024;

    const targetW = Math.max(20, Math.min(168, Math.round(rect.width || 16)));
    const targetH = Math.max(20, Math.min(40, Math.round((rect.height || 20) + 2)));
    this.barEl.style.setProperty('--vi-center-w', `${targetW}px`);
    this.barEl.style.setProperty('--vi-center-h', `${targetH}px`);

    const barWidth = this.barEl.offsetWidth || Math.max(30, targetW);

    // Exact vertical offset of the transparent center window's midpoint from the top of `.vi-bar`:
    // Prefer measured DOM layout when rendered; fall back to CSS geometry
    // (topArrow 12px + 2px gap + reelRadius slots * 24px + targetH / 2) in jsdom.
    const activeEl = this.listEl?.querySelector<HTMLElement>(
      '.vi-cand[data-active="true"]'
    );
    const centerSlotCenterOffsetTop =
      activeEl && activeEl.offsetHeight > 0
        ? activeEl.offsetTop + activeEl.offsetHeight / 2
        : 14 + this.reelRadius * 24 + targetH / 2;
    const targetCenterY = rect.top + (rect.height || targetH) / 2;
    const rawTop = targetCenterY - centerSlotCenterOffsetTop;

    const targetCenterX = rect.left + (rect.width || 0) / 2;
    const rawLeft = targetCenterX - barWidth / 2;

    // Never vertically clamp: clamping pushes upper/lower candidate chips onto the edited text.
    const top = rawTop;
    const left = Math.max(4, Math.min(rawLeft, Math.max(4, vw - barWidth - 4)));

    this.barEl.style.top = `${Math.round(top)}px`;
    this.barEl.style.left = `${Math.round(left)}px`;
  }

  /**
   * Show the borderless inline Slot-Machine drum aligned around the target character/word.
   * Automatically hides if `options.length <= 1`.
   */
  show(options: ReselectBarShowOptions): void {
    const { element, segment } = options;
    const resolvedOptions =
      options.options && options.options.length > 0
        ? options.options
        : segment
          ? segmentToOptions(segment)
          : [];

    if (resolvedOptions.length <= 1) {
      this.hide();
      return;
    }

    const doc = isGoogleDocsInputElement(element)
      ? getGoogleDocsTopDocument(element) ?? element.ownerDocument
      : element.ownerDocument;
    if (!doc) {
      return;
    }

    this.ensureMounted(doc);
    this.openTopLayer();

    this.currentRaw = options.targetRaw || segment?.raw || resolvedOptions[0]?.raw || '';
    this.currentOptions = resolvedOptions;
    this.currentSelectedIndex =
      options.selectedIndex !== undefined
        ? Math.max(0, Math.min(options.selectedIndex, resolvedOptions.length - 1))
        : Math.max(0, Math.min(segment?.selectedIndex ?? 0, resolvedOptions.length - 1));
    this.currentEnCount = options.enCount ?? 0;
    this.currentZhCount =
      options.zhCount ?? Math.max(0, resolvedOptions.length - 1 - this.currentEnCount);
    this.currentTargetMode = options.targetMode ?? 'word';
    this.currentOnSelect = options.onSelect ?? this.defaultOnSelect;
    this.wheelAccumY = 0;
    this.resetTouchState();
    this.visible = true;

    this.syncTypographyAndTheme(element);
    this.renderCandidates();

    if (this.barEl) {
      this.barEl.setAttribute('data-visible', 'true');
    }

    const rect =
      options.rect !== undefined ? options.rect : getCaretClientRect(element);
    this.positionAtRect(doc, rect);
  }

  updateSelection(selectedIndex: number): void {
    if (!this.visible || this.currentOptions.length === 0) {
      return;
    }
    const clamped = Math.max(0, Math.min(selectedIndex, this.currentOptions.length - 1));
    this.currentSelectedIndex = clamped;
    this.renderCandidates();
  }

  updatePosition(target: Element | DOMRect): void {
    if (!this.visible || !this.host?.ownerDocument) {
      return;
    }
    const isDomElement =
      typeof Element !== 'undefined' && target instanceof Element;
    const rect = isDomElement ? getCaretClientRect(target) : (target as DOMRect);
    this.positionAtRect(this.host.ownerDocument, rect);
  }

  selectCandidate(index: number): void {
    const opt = this.currentOptions[index];
    if (!opt) {
      return;
    }
    this.updateSelection(index);
    this.currentOnSelect?.(index, opt.text);
  }

  hide(): void {
    this.visible = false;
    this.wheelAccumY = 0;
    this.lastWheelAt = 0;
    this.lastWheelStepAt = 0;
    this.resetTouchState();
    this.currentRaw = '';
    this.currentOptions = [];
    this.currentSelectedIndex = -1;
    this.currentEnCount = 0;
    this.currentZhCount = 0;
    this.currentOnSelect = undefined;
    if (this.barEl) {
      this.barEl.setAttribute('data-visible', 'false');
    }
    this.closeTopLayer();
  }

  destroy(): void {
    this.hide();
    this.host?.remove();
    this.host = null;
    this.shadow = null;
    this.barEl = null;
    this.topArrowEl = null;
    this.listEl = null;
    this.metaEl = null;
  }
}

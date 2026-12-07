import type { ReselectOption } from '../core/decoder';
import type { DecodedSegment } from '../shared/types';
import { getCaretClientRect } from './caret-indicator';

export interface ReselectBarOptions {
  /** Number of visible rows on each side of the centered focus slot (default 3 => 7-slot reel). */
  reelRadius?: number;
  /** Default selection callback when user clicks a candidate. */
  onSelect?: (candidateIndex: number, candidateText: string) => void;
  /** Callback when user scrolls mouse wheel or clicks the up/down wing indicators. */
  onStep?: (delta: number) => void;
}

export interface ReselectBarShowOptions {
  element: Element;
  segment: DecodedSegment;
  /** Optional rich mixed/slot-machine options (falls back to segment.alternatives) */
  options?: ReselectOption[];
  selectedIndex?: number;
  /** Number of English/raw options placed above the initial center slot */
  enCount?: number;
  /** Number of Chinese options placed below the initial center slot */
  zhCount?: number;
  isMultiline: boolean;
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
  hint: string;
  layout: 'vertical';
}

type PopoverHostElement = HTMLDivElement & {
  popover?: string;
  showPopover?: () => void;
  hidePopover?: () => void;
};

function kindBadgeLabel(kind: ReselectOption['kind'], detail?: string): string {
  if (detail) return detail;
  if (kind === 'phrase') return '词';
  if (kind === 'char') return '字';
  if (kind === 'en') return 'EN';
  return '原文';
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
 * Slot-Machine (老虎机) vertical candidate reel mounted in `#top-layer`
 * (`popover="manual"` + closed Shadow DOM).
 * - Upper wing (`↑`): English / raw / spell-check options.
 * - Center focus slot (`▶`): current active selection with live in-editor preview.
 * - Lower wing (`↓`): unlimited Chinese phrases, cross-boundary merges, and single-char splices.
 * Clicking or wheel-scrolling never steals focus from the host editor.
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
  private rawEl: HTMLSpanElement | null = null;
  private countEl: HTMLSpanElement | null = null;
  private topRailEl: HTMLDivElement | null = null;
  private listEl: HTMLDivElement | null = null;
  private bottomRailEl: HTMLDivElement | null = null;
  private hintEl: HTMLDivElement | null = null;

  private visible = false;
  private popoverOpen = false;
  private currentRaw = '';
  private currentOptions: ReselectOption[] = [];
  private currentSelectedIndex = -1;
  private currentEnCount = 0;
  private currentZhCount = 0;
  private currentOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;

  constructor(options: ReselectBarOptions = {}) {
    this.reelRadius = Math.max(1, Math.min(5, options.reelRadius ?? 3));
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
      hint: '↑/↓ 英文·中文 · 滚轮/点击选词 · Esc 取消',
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
        position: fixed;
        top: 0;
        left: 0;
        display: none;
        flex-direction: column;
        min-width: 196px;
        max-width: 300px;
        padding: 6px;
        border-radius: 12px;
        background: rgba(18, 20, 27, 0.96);
        color: #f4f4f5;
        border: 1px solid rgba(148, 163, 184, 0.28);
        box-shadow: 0 14px 34px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", system-ui, sans-serif;
        font-size: 13px;
        line-height: 1.3;
        pointer-events: auto;
        user-select: none;
        -webkit-user-select: none;
        opacity: 0;
        transform: translate3d(0, 4px, 0);
        transition: opacity 100ms ease, transform 100ms ease;
      }
      .vi-bar[data-visible="true"] {
        display: flex;
        opacity: 1;
        transform: translate3d(0, 0, 0);
      }
      .vi-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        padding: 2px 6px 5px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
      }
      .vi-raw {
        color: #c7d2fe;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 11px;
        font-weight: 600;
        padding: 1px 5px;
        border-radius: 4px;
        background: rgba(99, 102, 241, 0.22);
      }
      .vi-count {
        color: #94a3b8;
        font-size: 10.5px;
        font-variant-numeric: tabular-nums;
      }
      .vi-rail {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 3px 6px;
        font-size: 10px;
        letter-spacing: 0.02em;
        color: #94a3b8;
        cursor: pointer;
        border-radius: 5px;
        transition: background-color 80ms ease, color 80ms ease;
      }
      .vi-rail:hover {
        background: rgba(255, 255, 255, 0.06);
        color: #e2e8f0;
      }
      .vi-rail[data-empty="true"] {
        opacity: 0.42;
        cursor: default;
      }
      .vi-rail-top {
        margin-top: 2px;
        color: #93c5fd;
      }
      .vi-rail-bottom {
        margin-bottom: 2px;
        color: #a5b4fc;
      }
      .vi-cands {
        display: flex;
        flex-direction: column;
        gap: 2px;
        padding: 2px 0;
      }
      .vi-slot-empty {
        height: 26px;
        border-radius: 6px;
        pointer-events: none;
      }
      .vi-cand {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        min-height: 26px;
        padding: 4px 8px;
        border-radius: 7px;
        color: #e4e4e7;
        cursor: pointer;
        border: 1px solid transparent;
        transform-origin: center center;
        transition: background-color 80ms ease, color 80ms ease, opacity 80ms ease, transform 80ms ease;
      }
      .vi-cand[data-dist="1"] {
        opacity: 0.8;
        transform: scale(0.975);
      }
      .vi-cand[data-dist="2"] {
        opacity: 0.54;
        transform: scale(0.945);
      }
      .vi-cand[data-dist="3"] {
        opacity: 0.32;
        transform: scale(0.915);
      }
      .vi-cand:hover {
        background: rgba(255, 255, 255, 0.11);
        color: #ffffff;
        opacity: 1;
        transform: scale(1);
      }
      .vi-cand[data-active="true"] {
        background: linear-gradient(90deg, rgba(99, 102, 241, 0.46), rgba(79, 70, 229, 0.34));
        border-color: rgba(129, 140, 248, 0.65);
        color: #ffffff;
        font-weight: 650;
        opacity: 1;
        transform: scale(1);
        box-shadow: 0 2px 10px rgba(79, 70, 229, 0.28);
      }
      .vi-cand-left {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        min-width: 0;
      }
      .vi-marker {
        color: #71717a;
        font-size: 10px;
        width: 12px;
        text-align: center;
        flex-shrink: 0;
        font-variant-numeric: tabular-nums;
      }
      .vi-cand[data-active="true"] .vi-marker {
        color: #e0e7ff;
        font-size: 11px;
      }
      .vi-text {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
      }
      .vi-tag {
        flex-shrink: 0;
        font-size: 10px;
        color: #94a3b8;
        padding: 1px 5px;
        border-radius: 4px;
        background: rgba(255, 255, 255, 0.06);
      }
      .vi-tag[data-kind="en"] {
        color: #93c5fd;
        background: rgba(59, 130, 246, 0.16);
      }
      .vi-tag[data-kind="raw"] {
        color: #fcd34d;
        background: rgba(245, 158, 11, 0.15);
      }
      .vi-cand[data-active="true"] .vi-tag {
        color: #eef2ff;
        background: rgba(255, 255, 255, 0.18);
      }
      .vi-hint {
        color: #94a3b8;
        font-size: 10px;
        padding: 4px 6px 1px;
        margin-top: 2px;
        border-top: 1px solid rgba(148, 163, 184, 0.16);
        white-space: nowrap;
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
      'wheel',
      (e) => {
        if (!this.visible || this.currentOptions.length <= 1) return;
        e.preventDefault();
        e.stopPropagation();
        const delta = e.deltaY > 0 ? 1 : -1;
        this.stepBy(delta);
      },
      { passive: false }
    );

    const headerEl = doc.createElement('div');
    headerEl.className = 'vi-header';

    const rawEl = doc.createElement('span');
    rawEl.className = 'vi-raw';

    const countEl = doc.createElement('span');
    countEl.className = 'vi-count';

    headerEl.appendChild(rawEl);
    headerEl.appendChild(countEl);

    const topRailEl = doc.createElement('div');
    topRailEl.className = 'vi-rail vi-rail-top';
    topRailEl.addEventListener('mousedown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.stepBy(-1);
    });

    const listEl = doc.createElement('div');
    listEl.className = 'vi-cands';

    const bottomRailEl = doc.createElement('div');
    bottomRailEl.className = 'vi-rail vi-rail-bottom';
    bottomRailEl.addEventListener('mousedown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.stepBy(1);
    });

    const hintEl = doc.createElement('div');
    hintEl.className = 'vi-hint';

    barEl.appendChild(headerEl);
    barEl.appendChild(topRailEl);
    barEl.appendChild(listEl);
    barEl.appendChild(bottomRailEl);
    barEl.appendChild(hintEl);

    shadow.appendChild(styleEl);
    shadow.appendChild(barEl);

    const mountPoint = doc.documentElement ?? doc.body;
    mountPoint?.appendChild(host);

    this.host = host;
    this.shadow = shadow;
    this.barEl = barEl;
    this.rawEl = rawEl;
    this.countEl = countEl;
    this.topRailEl = topRailEl;
    this.listEl = listEl;
    this.bottomRailEl = bottomRailEl;
    this.hintEl = hintEl;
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
      // Ignore if :popover-open selector is unsupported in DOM engine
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

  private renderCandidates(): void {
    if (
      !this.rawEl ||
      !this.countEl ||
      !this.topRailEl ||
      !this.listEl ||
      !this.bottomRailEl ||
      !this.hintEl
    ) {
      return;
    }
    const doc = this.listEl.ownerDocument;
    if (!doc) {
      return;
    }

    const total = this.currentOptions.length;
    const selectedIndex = Math.max(0, Math.min(this.currentSelectedIndex, total - 1));
    this.rawEl.textContent = `[${this.currentRaw}]`;
    this.countEl.textContent = `${selectedIndex + 1} / ${total}`;
    this.hintEl.textContent = '↑/↓ 英文·中文 · 滚轮/点击选词 · Esc 取消';

    const aboveRemaining = selectedIndex;
    const belowRemaining = Math.max(0, total - 1 - selectedIndex);

    this.topRailEl.textContent =
      aboveRemaining > 0 ? `▲ 英文 / 原文（上方 ${aboveRemaining} 项）` : '▲ 已到顶部（英文 / 原文）';
    this.topRailEl.setAttribute('data-empty', aboveRemaining === 0 ? 'true' : 'false');

    this.bottomRailEl.textContent =
      belowRemaining > 0 ? `▼ 中文候选（下方 ${belowRemaining} 项）` : '▼ 已到底部（中文候选）';
    this.bottomRailEl.setAttribute('data-empty', belowRemaining === 0 ? 'true' : 'false');

    this.listEl.textContent = '';

    // Centered Slot-Machine Reel: offsets [-reelRadius .. +reelRadius]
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
      item.setAttribute('data-active', isActive ? 'true' : 'false');
      item.setAttribute('aria-selected', isActive ? 'true' : 'false');

      const leftWrap = doc.createElement('span');
      leftWrap.className = 'vi-cand-left';

      const markerSpan = doc.createElement('span');
      markerSpan.className = 'vi-marker';
      markerSpan.textContent = isActive ? '▶' : offset < 0 ? '↑' : '↓';

      const textSpan = doc.createElement('span');
      textSpan.className = 'vi-text';
      textSpan.textContent = opt.text;

      leftWrap.appendChild(markerSpan);
      leftWrap.appendChild(textSpan);

      const tagSpan = doc.createElement('span');
      tagSpan.className = 'vi-tag';
      tagSpan.setAttribute('data-kind', opt.kind);
      tagSpan.textContent = kindBadgeLabel(opt.kind, opt.detail);

      item.appendChild(leftWrap);
      item.appendChild(tagSpan);

      item.addEventListener('mousedown', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.selectCandidate(idx);
      });

      this.listEl.appendChild(item);
    }
  }

  private positionAtRect(doc: Document, rect: DOMRect | null): void {
    if (!this.barEl || !rect) {
      return;
    }
    const win = doc.defaultView;
    const vw = win?.innerWidth || 1024;
    const vh = win?.innerHeight || 768;
    const barWidth = this.barEl.offsetWidth || 220;
    const barHeight = this.barEl.offsetHeight || 270;

    // Prefer opening below the caret for vertical slot-machine reel; flip above if near bottom edge
    const spaceBelow = vh - rect.bottom - 8;
    const preferBelow = spaceBelow >= barHeight || rect.top < barHeight + 12;
    const rawTop = preferBelow ? rect.bottom + 6 : rect.top - barHeight - 6;
    const top = Math.max(4, Math.min(rawTop, Math.max(4, vh - barHeight - 4)));
    const left = Math.max(4, Math.min(rect.left, Math.max(4, vw - barWidth - 4)));

    this.barEl.style.top = `${Math.round(top)}px`;
    this.barEl.style.left = `${Math.round(left)}px`;
  }

  /**
   * Show the Slot-Machine candidate reel for a segment or rich option list.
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

    const doc = element.ownerDocument;
    if (!doc) {
      return;
    }

    this.ensureMounted(doc);
    this.openTopLayer();

    this.currentRaw = segment?.raw || resolvedOptions[0]?.raw || '';
    this.currentOptions = resolvedOptions;
    this.currentSelectedIndex =
      options.selectedIndex !== undefined
        ? Math.max(0, Math.min(options.selectedIndex, resolvedOptions.length - 1))
        : Math.max(0, Math.min(segment?.selectedIndex ?? 0, resolvedOptions.length - 1));
    this.currentEnCount = options.enCount ?? 0;
    this.currentZhCount =
      options.zhCount ?? Math.max(0, resolvedOptions.length - 1 - this.currentEnCount);
    this.currentOnSelect = options.onSelect ?? this.defaultOnSelect;
    this.visible = true;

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
    this.rawEl = null;
    this.countEl = null;
    this.topRailEl = null;
    this.listEl = null;
    this.bottomRailEl = null;
    this.hintEl = null;
  }
}

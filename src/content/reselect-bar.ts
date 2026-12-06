import type { DecodedSegment } from '../shared/types';
import { getCaretClientRect } from './caret-indicator';

export interface ReselectBarOptions {
  /** Maximum number of candidates shown at once in the micro-bar (default 6). */
  maxCandidates?: number;
  /** Default selection callback when user clicks a candidate. */
  onSelect?: (candidateIndex: number, candidateText: string) => void;
}

export interface ReselectBarShowOptions {
  element: Element;
  segment: DecodedSegment;
  isMultiline: boolean;
  rect?: DOMRect | null;
  onSelect?: (candidateIndex: number, candidateText: string) => void;
}

export interface ReselectBarState {
  visible: boolean;
  raw: string;
  candidates: string[];
  selectedIndex: number;
  hint: string;
}

type PopoverHostElement = HTMLDivElement & {
  popover?: string;
  showPopover?: () => void;
  hidePopover?: () => void;
};

/**
 * Subtle 1% post-hoc reselection micro-bar mounted in `#top-layer`
 * (`popover="manual"` + closed Shadow DOM).
 * Only appears when the user moves the caret back into a multi-candidate segment.
 * Clicking candidates never steals focus from the active editor (`mousedown` prevents default).
 */
export class ReselectBar {
  private readonly maxCandidates: number;
  private readonly defaultOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;

  private host: PopoverHostElement | null = null;
  private shadow: ShadowRoot | null = null;
  private barEl: HTMLDivElement | null = null;
  private rawEl: HTMLSpanElement | null = null;
  private listEl: HTMLDivElement | null = null;
  private hintEl: HTMLSpanElement | null = null;

  private visible = false;
  private popoverOpen = false;
  private currentSegment: DecodedSegment | null = null;
  private currentIsMultiline = false;
  private currentOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;

  constructor(options: ReselectBarOptions = {}) {
    this.maxCandidates = Math.max(2, options.maxCandidates ?? 6);
    this.defaultOnSelect = options.onSelect;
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
      raw: this.currentSegment?.raw ?? '',
      candidates: this.currentSegment?.alternatives ?? [],
      selectedIndex: this.currentSegment?.selectedIndex ?? -1,
      hint: this.currentIsMultiline ? 'Alt+↑/↓' : '↑/↓',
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
        align-items: center;
        gap: 6px;
        padding: 4px 8px;
        border-radius: 8px;
        background: rgba(24, 24, 27, 0.92);
        color: #e4e4e7;
        border: 1px solid rgba(161, 161, 170, 0.24);
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
        font-size: 12px;
        line-height: 1.2;
        white-space: nowrap;
        pointer-events: auto;
        user-select: none;
        -webkit-user-select: none;
        opacity: 0;
        transform: translate3d(0, 3px, 0);
        transition: opacity 120ms ease, transform 120ms ease;
      }
      .vi-bar[data-visible="true"] {
        display: inline-flex;
        opacity: 1;
        transform: translate3d(0, 0, 0);
      }
      .vi-raw {
        color: #a1a1aa;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 11px;
        padding: 1px 4px;
        border-radius: 4px;
        background: rgba(255, 255, 255, 0.06);
      }
      .vi-cands {
        display: inline-flex;
        align-items: center;
        gap: 2px;
      }
      .vi-cand {
        display: inline-flex;
        align-items: center;
        padding: 1px 5px;
        border-radius: 4px;
        color: #d4d4d8;
        cursor: pointer;
        transition: background-color 100ms ease, color 100ms ease;
      }
      .vi-cand:hover {
        background: rgba(255, 255, 255, 0.1);
        color: #ffffff;
      }
      .vi-cand[data-active="true"] {
        background: rgba(99, 102, 241, 0.34);
        color: #eef2ff;
        font-weight: 600;
      }
      .vi-sep {
        color: #52525b;
        font-size: 11px;
        padding: 0 1px;
      }
      .vi-hint {
        color: #71717a;
        font-size: 10.5px;
        padding-left: 6px;
        border-left: 1px solid rgba(161, 161, 170, 0.22);
      }
    `;

    const barEl = doc.createElement('div');
    barEl.className = 'vi-bar';
    barEl.setAttribute('role', 'listbox');
    barEl.setAttribute('data-visible', 'false');
    barEl.addEventListener('mousedown', (e) => {
      e.preventDefault();
    });

    const rawEl = doc.createElement('span');
    rawEl.className = 'vi-raw';

    const listEl = doc.createElement('div');
    listEl.className = 'vi-cands';

    const hintEl = doc.createElement('span');
    hintEl.className = 'vi-hint';

    barEl.appendChild(rawEl);
    barEl.appendChild(listEl);
    barEl.appendChild(hintEl);

    shadow.appendChild(styleEl);
    shadow.appendChild(barEl);

    const mountPoint = doc.documentElement ?? doc.body;
    mountPoint?.appendChild(host);

    this.host = host;
    this.shadow = shadow;
    this.barEl = barEl;
    this.rawEl = rawEl;
    this.listEl = listEl;
    this.hintEl = hintEl;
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
    if (!this.currentSegment || !this.rawEl || !this.listEl || !this.hintEl) {
      return;
    }
    const doc = this.listEl.ownerDocument;
    if (!doc) {
      return;
    }

    const { raw, alternatives, selectedIndex } = this.currentSegment;
    this.rawEl.textContent = `[${raw}]`;
    this.hintEl.textContent = this.currentIsMultiline ? 'Alt+↑/↓' : '↑/↓';

    this.listEl.textContent = '';

    const total = alternatives.length;
    const count = Math.min(total, this.maxCandidates);
    let startIdx = 0;
    if (total > count && selectedIndex >= count) {
      startIdx = Math.min(selectedIndex - count + 1, total - count);
    }
    const endIdx = Math.min(total, startIdx + count);

    for (let idx = startIdx; idx < endIdx; idx++) {
      if (idx > startIdx) {
        const sep = doc.createElement('span');
        sep.className = 'vi-sep';
        sep.textContent = '·';
        this.listEl.appendChild(sep);
      }

      const candText = alternatives[idx];
      const item = doc.createElement('span');
      item.className = 'vi-cand';
      item.setAttribute('role', 'option');
      item.setAttribute('data-index', String(idx));
      const isActive = idx === selectedIndex;
      item.setAttribute('data-active', isActive ? 'true' : 'false');
      item.setAttribute('aria-selected', isActive ? 'true' : 'false');
      item.textContent = candText;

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
    const barWidth = this.barEl.offsetWidth || 180;
    const barHeight = this.barEl.offsetHeight || 28;

    const preferAbove = rect.top > barHeight + 12;
    const rawTop = preferAbove ? rect.top - barHeight - 8 : rect.bottom + 8;
    const top = Math.max(4, Math.min(rawTop, Math.max(4, vh - barHeight - 4)));
    const left = Math.max(4, Math.min(rect.left, Math.max(4, vw - barWidth - 4)));

    this.barEl.style.top = `${Math.round(top)}px`;
    this.barEl.style.left = `${Math.round(left)}px`;
  }

  /**
   * Show the subtle reselection micro-bar for a multi-candidate segment.
   * Automatically hides if `segment.alternatives.length <= 1`.
   */
  show(options: ReselectBarShowOptions): void {
    const { element, segment, isMultiline } = options;
    if (!segment || segment.alternatives.length <= 1) {
      this.hide();
      return;
    }

    const doc = element.ownerDocument;
    if (!doc) {
      return;
    }

    this.ensureMounted(doc);
    this.openTopLayer();

    this.currentSegment = segment;
    this.currentIsMultiline = isMultiline;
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
    if (!this.visible || !this.currentSegment) {
      return;
    }
    this.currentSegment = {
      ...this.currentSegment,
      selectedIndex,
      text:
        this.currentSegment.alternatives[selectedIndex] ??
        this.currentSegment.text,
    };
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
    if (!this.currentSegment) {
      return;
    }
    const candidate = this.currentSegment.alternatives[index];
    if (candidate === undefined) {
      return;
    }
    this.updateSelection(index);
    this.currentOnSelect?.(index, candidate);
  }

  hide(): void {
    this.visible = false;
    this.currentSegment = null;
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
    this.listEl = null;
    this.hintEl = null;
  }
}

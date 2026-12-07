import type { ReselectOption } from '../core/decoder';
import type { DecodedSegment } from '../shared/types';
import { getCaretClientRect } from './caret-indicator';

export interface ReselectBarOptions {
  /** Maximum number of candidates shown at once in the vertical menu (default 9). */
  maxCandidates?: number;
  /** Default selection callback when user clicks a candidate. */
  onSelect?: (candidateIndex: number, candidateText: string) => void;
}

export interface ReselectBarShowOptions {
  element: Element;
  segment: DecodedSegment;
  /** Optional rich mixed phrase/single-char options (falls back to segment.alternatives) */
  options?: ReselectOption[];
  selectedIndex?: number;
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
        : /^[A-Za-z0-9_.-]+$/.test(alt)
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
 * Vertical 1% post-hoc reselection menu mounted in `#top-layer`
 * (`popover="manual"` + closed Shadow DOM).
 * Only auto-appears when the caret enters an uncertain word (or on explicit `Ctrl+Space` shortcut).
 * Supports vertical `↑/↓` keyboard selection with live in-editor preview; clicking never steals focus.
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
  private countEl: HTMLSpanElement | null = null;
  private listEl: HTMLDivElement | null = null;
  private hintEl: HTMLDivElement | null = null;

  private visible = false;
  private popoverOpen = false;
  private currentRaw = '';
  private currentOptions: ReselectOption[] = [];
  private currentSelectedIndex = -1;
  private currentOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;

  constructor(options: ReselectBarOptions = {}) {
    this.maxCandidates = Math.max(2, options.maxCandidates ?? 9);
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
      raw: this.currentRaw,
      candidates: this.currentOptions.map((o) => o.text),
      selectedIndex: this.currentSelectedIndex,
      hint: '↑/↓ 选词 · 移开确认 · Esc 取消',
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
        min-width: 164px;
        max-width: 280px;
        padding: 5px;
        border-radius: 10px;
        background: rgba(20, 22, 28, 0.96);
        color: #f4f4f5;
        border: 1px solid rgba(148, 163, 184, 0.28);
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.34);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", system-ui, sans-serif;
        font-size: 13px;
        line-height: 1.3;
        pointer-events: auto;
        user-select: none;
        -webkit-user-select: none;
        opacity: 0;
        transform: translate3d(0, 4px, 0);
        transition: opacity 110ms ease, transform 110ms ease;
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
        margin-bottom: 4px;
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
      .vi-cands {
        display: flex;
        flex-direction: column;
        gap: 2px;
      }
      .vi-cand {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding: 5px 8px;
        border-radius: 6px;
        color: #e4e4e7;
        cursor: pointer;
        transition: background-color 80ms ease, color 80ms ease;
      }
      .vi-cand:hover {
        background: rgba(255, 255, 255, 0.09);
        color: #ffffff;
      }
      .vi-cand[data-active="true"] {
        background: rgba(99, 102, 241, 0.44);
        color: #ffffff;
        font-weight: 600;
      }
      .vi-cand-left {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        min-width: 0;
      }
      .vi-num {
        color: #71717a;
        font-size: 10.5px;
        font-variant-numeric: tabular-nums;
        min-width: 12px;
      }
      .vi-cand[data-active="true"] .vi-num {
        color: #c7d2fe;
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
      .vi-cand[data-active="true"] .vi-tag {
        color: #e0e7ff;
        background: rgba(255, 255, 255, 0.16);
      }
      .vi-hint {
        color: #94a3b8;
        font-size: 10.5px;
        padding: 5px 6px 1px;
        margin-top: 4px;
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

    const headerEl = doc.createElement('div');
    headerEl.className = 'vi-header';

    const rawEl = doc.createElement('span');
    rawEl.className = 'vi-raw';

    const countEl = doc.createElement('span');
    countEl.className = 'vi-count';

    headerEl.appendChild(rawEl);
    headerEl.appendChild(countEl);

    const listEl = doc.createElement('div');
    listEl.className = 'vi-cands';

    const hintEl = doc.createElement('div');
    hintEl.className = 'vi-hint';

    barEl.appendChild(headerEl);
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
    this.countEl = countEl;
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
    if (!this.rawEl || !this.countEl || !this.listEl || !this.hintEl) {
      return;
    }
    const doc = this.listEl.ownerDocument;
    if (!doc) {
      return;
    }

    const total = this.currentOptions.length;
    const selectedIndex = this.currentSelectedIndex;
    this.rawEl.textContent = `[${this.currentRaw}]`;
    this.countEl.textContent = `${Math.max(1, selectedIndex + 1)}/${total}`;
    this.hintEl.textContent = '↑/↓ 选词 · 移开确认 · Esc 取消';

    this.listEl.textContent = '';

    const count = Math.min(total, this.maxCandidates);
    let startIdx = 0;
    if (total > count && selectedIndex >= count) {
      startIdx = Math.min(selectedIndex - count + 1, total - count);
    }
    const endIdx = Math.min(total, startIdx + count);

    for (let idx = startIdx; idx < endIdx; idx++) {
      const opt = this.currentOptions[idx];
      const item = doc.createElement('div');
      item.className = 'vi-cand';
      item.setAttribute('role', 'option');
      item.setAttribute('data-index', String(idx));
      const isActive = idx === selectedIndex;
      item.setAttribute('data-active', isActive ? 'true' : 'false');
      item.setAttribute('aria-selected', isActive ? 'true' : 'false');

      const leftWrap = doc.createElement('span');
      leftWrap.className = 'vi-cand-left';

      const numSpan = doc.createElement('span');
      numSpan.className = 'vi-num';
      numSpan.textContent = String(idx - startIdx + 1);

      const textSpan = doc.createElement('span');
      textSpan.className = 'vi-text';
      textSpan.textContent = opt.text;

      leftWrap.appendChild(numSpan);
      leftWrap.appendChild(textSpan);

      const tagSpan = doc.createElement('span');
      tagSpan.className = 'vi-tag';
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
    const barWidth = this.barEl.offsetWidth || 190;
    const barHeight = this.barEl.offsetHeight || 220;

    // Prefer opening below the caret for vertical menus; flip above if near bottom edge
    const spaceBelow = vh - rect.bottom - 8;
    const preferBelow = spaceBelow >= barHeight || rect.top < barHeight + 12;
    const rawTop = preferBelow ? rect.bottom + 6 : rect.top - barHeight - 6;
    const top = Math.max(4, Math.min(rawTop, Math.max(4, vh - barHeight - 4)));
    const left = Math.max(4, Math.min(rect.left, Math.max(4, vw - barWidth - 4)));

    this.barEl.style.top = `${Math.round(top)}px`;
    this.barEl.style.left = `${Math.round(left)}px`;
  }

  /**
   * Show the vertical reselection menu for a multi-candidate segment or mixed option list.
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
    this.listEl = null;
    this.hintEl = null;
  }
}

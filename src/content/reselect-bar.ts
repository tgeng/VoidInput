import type { ReselectOption } from '../core/decoder';
import type { ReselectFilterMatch } from '../core/reselect-filter';
import type { DecodedSegment } from '../shared/types';
import { getCaretClientRect } from './caret-indicator';
import {
  getGoogleDocsTopDocument,
  isGoogleDocsInputElement,
} from './google-docs-adapter';

export const RESELECT_GRID_PAGE_SIZE = 9;

export interface ReselectBarOptions {
  /** Number of visible drum rows on each side of the transparent center window in word mode (default 2). */
  reelRadius?: number;
  /** Default selection callback when user clicks a candidate. */
  onSelect?: (candidateIndex: number, candidateText: string) => void;
  /** Callback when user scrolls mouse wheel or clicks the up/down step arrows. */
  onStep?: (delta: number) => void;
  /** Optional callback when user switches between Chinese 3x3 grid and English vertical list. */
  onPaneChange?: (pane: 'zh' | 'en') => void;
  /** Optional callback when user clicks/taps the grid footer pager. */
  onPageChange?: (pageDelta: number) => void;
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
  /** 'char' for single-character Chinese 3x3 grid + English vertical list; 'word' for English/raw drum */
  targetMode?: 'char' | 'word';
  /** Raw Xiaohe syllable or English token currently targeted */
  targetRaw?: string;
  isMultiline: boolean;
  /** Exact screen rect of the target character/word in the input box */
  rect?: DOMRect | null;
  onSelect?: (candidateIndex: number, candidateText: string) => void;
  onPaneChange?: (pane: 'zh' | 'en') => void;
  onPageChange?: (pageDelta: number) => void;
}

export interface ReselectBarState {
  visible: boolean;
  raw: string;
  candidates: string[];
  selectedIndex: number;
  enCount: number;
  zhCount: number;
  targetMode: 'char' | 'word';
  activePane: 'zh' | 'en';
  placement: 'below' | 'above';
  hint: string;
  layout: 'vertical';
  filterQuery: string;
  filteredCandidates: Array<{ optionIndex: number; text: string; badge: string }>;
  activeFilteredIndex: number;
  pageIndex: number;
  pageSize: number;
  visiblePickOptionIndices: number[];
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
 * Borderless Direct-Overlay Inline Reselect UI mounted in `#top-layer`
 * (`popover="manual"` + closed Shadow DOM).
 *
 * - **Center slot**: 100% transparent, click-through window aligned directly over the real
 *   character in the input box — NEVER covers or duplicates the typed text.
 * - **Upper wing**: compact English/raw pills floating cleanly above the target character (`↑`).
 * - **Lower wing**:
 *   - For Chinese single-char reselect (`targetMode === 'char'`): high-density **3×3 Glass Grid**
 *     (9 candidates per page) with `1–9` direct-pick key badges, page flipping (`Tab`/`=`/`-`),
 *     and live unified **Association Phrase + Radical/Component** direct filtering (`a–z`) showing
 *     explanation badges (e.g. `依赖`, `立早`, `弓长`, `扌手`, `口`).
 *   - For English/word reselect (`targetMode === 'word'`): compact centered vertical drum.
 */
export class ReselectBar {
  private readonly reelRadius: number;
  private readonly defaultOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;
  private readonly onStep?: (delta: number) => void;
  private readonly defaultOnPaneChange?: (pane: 'zh' | 'en') => void;
  private readonly defaultOnPageChange?: (pageDelta: number) => void;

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
  private activePane: 'zh' | 'en' = 'zh';
  private currentPlacement: 'below' | 'above' = 'below';
  private currentOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;
  private currentOnPaneChange?: (pane: 'zh' | 'en') => void;
  private currentOnPageChange?: (pageDelta: number) => void;

  /** Unified direct-filter state (active when user types a-z inside char reselect) */
  private filterQuery = '';
  private filterMatches: ReselectFilterMatch[] = [];
  private activeFilteredIndex = 0;
  /** Explicit page override when user flips pages via Tab / = / - without stepping selection */
  private currentPageIndex = 0;
  /** Exact 1..9 -> optionIndex mapping for the currently rendered grid page */
  private visiblePickOptionIndices: number[] = [];
  private lastAnchorRect: DOMRect | null = null;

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
    | { kind: 'pane'; pane: 'zh' | 'en' }
    | { kind: 'nextPage' }
    | null = null;
  private readonly handledTouchEvents = new WeakSet<Event>();

  constructor(options: ReselectBarOptions = {}) {
    this.reelRadius = Math.max(1, Math.min(4, options.reelRadius ?? 2));
    this.defaultOnSelect = options.onSelect;
    this.onStep = options.onStep;
    this.defaultOnPaneChange = options.onPaneChange;
    this.defaultOnPageChange = options.onPageChange;
  }

  isVisible(): boolean {
    return this.visible;
  }

  getHostElement(): HTMLDivElement | null {
    return this.host;
  }

  getVisiblePickOptionIndices(): number[] {
    return [...this.visiblePickOptionIndices];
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
      activePane: this.activePane,
      placement: this.currentPlacement,
      hint: this.currentTargetMode === 'char' ? '1-9 / a-z / ↑↓翻页 / Tab中英' : '↑/↓',
      layout: 'vertical',
      filterQuery: this.filterQuery,
      filteredCandidates: this.filterMatches.map((m) => ({
        optionIndex: m.optionIndex,
        text: m.text,
        badge: m.badge,
      })),
      activeFilteredIndex: this.activeFilteredIndex,
      pageIndex: this.currentPageIndex,
      pageSize: RESELECT_GRID_PAGE_SIZE,
      visiblePickOptionIndices: [...this.visiblePickOptionIndices],
    };
  }

  private isGridMode(): boolean {
    return this.currentTargetMode === 'char' || this.filterQuery.length > 0;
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
        --vi-chip-bg: rgba(241, 245, 249, 0.90);
        --vi-chip-hover-bg: rgba(219, 234, 254, 0.96);
        --vi-chip-highlight-bg: rgba(37, 99, 235, 0.14);
        --vi-chip-highlight-ring: rgba(37, 99, 235, 0.58);
        --vi-grid-bg: rgba(248, 250, 252, 0.88);
        --vi-grid-border: rgba(148, 163, 184, 0.34);
        --vi-chip-fg: #0f172a;
        --vi-chip-en-fg: #2563eb;
        --vi-meta-fg: #64748b;
        --vi-num-fg: #64748b;
        --vi-badge-fg: #475569;
        --vi-filter-bg: rgba(37, 99, 235, 0.12);
        --vi-filter-border: rgba(37, 99, 235, 0.38);
        --vi-filter-fg: #1d4ed8;
        position: fixed;
        top: 0;
        left: 0;
        display: none;
        flex-direction: column;
        align-items: center;
        gap: 3px;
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
        --vi-chip-bg: rgba(38, 43, 58, 0.88);
        --vi-chip-hover-bg: rgba(59, 69, 94, 0.96);
        --vi-chip-highlight-bg: rgba(96, 165, 250, 0.22);
        --vi-chip-highlight-ring: rgba(147, 197, 253, 0.68);
        --vi-grid-bg: rgba(24, 28, 40, 0.88);
        --vi-grid-border: rgba(148, 163, 184, 0.24);
        --vi-chip-fg: #f1f5f9;
        --vi-chip-en-fg: #93c5fd;
        --vi-meta-fg: #94a3b8;
        --vi-num-fg: #94a3b8;
        --vi-badge-fg: #cbd5e1;
        --vi-filter-bg: rgba(59, 130, 246, 0.22);
        --vi-filter-border: rgba(147, 197, 253, 0.45);
        --vi-filter-fg: #bfdbfe;
      }
      .vi-bar[data-visible="true"] {
        display: flex;
        opacity: 1;
      }
      .vi-step-btn {
        height: 13px;
        min-width: 24px;
        padding: 0 6px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        border-radius: 999px;
        border: 1px solid var(--vi-grid-border);
        font-size: 9px;
        line-height: 1;
        color: var(--vi-chip-en-fg);
        background: var(--vi-chip-bg);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        pointer-events: auto;
        cursor: pointer;
        touch-action: none;
        opacity: 0.78;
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
        gap: 3px;
        pointer-events: none;
      }
      .vi-bar[data-mode="grid"] > .vi-step-btn,
      .vi-bar[data-mode="grid"] > .vi-meta {
        display: none;
      }
      .vi-bar[data-mode="grid"][data-placement="above"] .vi-cands {
        flex-direction: column-reverse;
      }
      .vi-panel {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 4px;
        pointer-events: none;
      }
      .vi-en-list,
      .vi-grid {
        scrollbar-width: thin;
      }
      .vi-bar[data-mode="drum"][data-placement="above"] .vi-cand[data-active="true"] {
        padding: 0 8px;
        background: var(--vi-chip-highlight-bg) !important;
        border: 1px solid var(--vi-chip-highlight-ring) !important;
      }
      .vi-bar[data-mode="drum"][data-placement="above"] .vi-cand[data-active="true"] .vi-text {
        visibility: visible;
        color: var(--vi-chip-fg);
      }
      .vi-tabs {
        display: inline-flex;
        align-items: center;
        gap: 2px;
        padding: 2px;
        border-radius: 999px;
        border: 1px solid var(--vi-grid-border);
        background: var(--vi-grid-bg);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        pointer-events: auto;
      }
      .vi-tab {
        height: 19px;
        padding: 0 9px;
        border: none;
        border-radius: 999px;
        background: transparent;
        color: var(--vi-meta-fg);
        font-family: inherit;
        font-size: 10.5px;
        font-weight: 600;
        line-height: 1;
        cursor: pointer;
        white-space: nowrap;
        pointer-events: auto;
        transition: background-color 70ms ease, color 70ms ease;
      }
      .vi-tab:hover {
        color: var(--vi-chip-fg);
        background: var(--vi-chip-hover-bg);
      }
      .vi-tab[data-active="true"] {
        color: var(--vi-filter-fg);
        background: var(--vi-chip-highlight-bg);
        box-shadow: inset 0 0 0 1px var(--vi-chip-highlight-ring);
      }
      .vi-en-list {
        display: flex;
        flex-direction: column;
        align-items: stretch;
        gap: 2px;
        min-width: 132px;
        max-width: 220px;
        padding: 4px;
        border-radius: 10px;
        border: 1px solid var(--vi-grid-border);
        background: var(--vi-grid-bg);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
        pointer-events: auto;
      }
      .vi-cand.vi-en-item {
        position: relative;
        justify-content: flex-start;
        gap: 6px;
        height: 24px;
        min-width: 116px;
        max-width: 212px;
        padding: 0 8px 0 18px;
        border-radius: 6px;
        font-size: 13px;
        color: var(--vi-chip-en-fg);
        background: var(--vi-chip-bg);
      }
      .vi-cand.vi-en-item .vi-num {
        top: 50%;
        left: 6px;
        transform: translateY(-50%);
      }
      .vi-cand.vi-en-item .vi-badge {
        margin-left: auto;
        font-size: 9px;
      }
      .vi-cand.vi-en-item:hover {
        background: var(--vi-chip-hover-bg);
        border-color: var(--vi-chip-highlight-ring);
      }
      .vi-cand.vi-en-item[data-highlight="true"] {
        background: var(--vi-chip-highlight-bg);
        border-color: var(--vi-chip-highlight-ring);
      }
      .vi-upper-row {
        display: flex;
        flex-direction: row;
        align-items: center;
        justify-content: center;
        flex-wrap: nowrap;
        gap: 3px;
        min-height: 22px;
        pointer-events: none;
      }
      .vi-upper-row[data-empty="true"] {
        visibility: hidden;
        height: 2px;
        min-height: 2px;
      }
      .vi-filter-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        height: 20px;
        padding: 0 8px;
        border-radius: 999px;
        border: 1px solid var(--vi-filter-border);
        background: var(--vi-filter-bg);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        color: var(--vi-filter-fg);
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.02em;
        white-space: nowrap;
        pointer-events: auto;
      }
      .vi-filter-count {
        font-weight: 500;
        opacity: 0.82;
        font-size: 10px;
      }
      .vi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(46px, auto));
        gap: 3px;
        padding: 4px;
        border-radius: 10px;
        border: 1px solid var(--vi-grid-border);
        background: var(--vi-grid-bg);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.16);
        pointer-events: auto;
      }
      .vi-grid[data-filtered="true"] {
        grid-template-columns: repeat(3, minmax(66px, auto));
      }
      .vi-grid-empty {
        padding: 6px 10px;
        border-radius: 8px;
        border: 1px solid var(--vi-grid-border);
        background: var(--vi-grid-bg);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        color: var(--vi-meta-fg);
        font-size: 11px;
        white-space: nowrap;
        pointer-events: auto;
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
        border-radius: 6px;
        border: 1px solid transparent;
        box-shadow: none;
        background: var(--vi-chip-bg);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        color: var(--vi-chip-fg);
        pointer-events: auto;
        cursor: pointer;
        touch-action: none;
        transform-origin: center center;
        transition: background-color 70ms ease, border-color 70ms ease, opacity 70ms ease, transform 70ms ease;
      }
      .vi-cand.vi-grid-cell {
        position: relative;
        flex-direction: column;
        gap: 1px;
        height: auto;
        min-height: 30px;
        min-width: 44px;
        max-width: 112px;
        padding: 3px 7px 3px 15px;
        border-radius: 7px;
        background: var(--vi-chip-bg);
      }
      .vi-cand.vi-grid-cell[data-has-badge="true"] {
        min-height: 36px;
        padding: 3px 7px 3px 15px;
      }
      .vi-cand.vi-grid-cell:hover {
        background: var(--vi-chip-hover-bg);
        border-color: var(--vi-chip-highlight-ring);
      }
      .vi-cand.vi-grid-cell[data-highlight="true"],
      .vi-cand.vi-upper-pill[data-highlight="true"] {
        background: var(--vi-chip-highlight-bg);
        border-color: var(--vi-chip-highlight-ring);
      }
      .vi-cand.vi-upper-pill {
        height: 21px;
        padding: 0 7px;
        font-size: 12px;
        border-color: var(--vi-grid-border);
      }
      .vi-num {
        position: absolute;
        top: 2px;
        left: 4px;
        font-size: 9px;
        line-height: 1;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
        color: var(--vi-num-fg);
        opacity: 0.85;
      }
      .vi-badge {
        font-size: 9px;
        line-height: 1.1;
        color: var(--vi-badge-fg);
        opacity: 0.86;
        max-width: 84px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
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
        gap: 4px;
        height: 16px;
        padding: 0 7px;
        border-radius: 999px;
        border: 1px solid var(--vi-grid-border);
        background: var(--vi-chip-bg);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        color: var(--vi-meta-fg);
        font-size: 9.5px;
        line-height: 1;
        font-variant-numeric: tabular-nums;
        pointer-events: auto;
        cursor: pointer;
        touch-action: none;
        opacity: 0.82;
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
        const dy =
          e.deltaMode === 1
            ? e.deltaY * 24
            : e.deltaMode === 2
              ? e.deltaY * 240
              : e.deltaY;
        const scrollable = this.listEl?.querySelector<HTMLElement>('.vi-en-list, .vi-grid');
        if (scrollable && scrollable.scrollHeight > scrollable.clientHeight + 1) {
          const canScrollDown =
            dy > 0 && scrollable.scrollTop + scrollable.clientHeight < scrollable.scrollHeight - 1;
          const canScrollUp = dy < 0 && scrollable.scrollTop > 1;
          if (canScrollDown || canScrollUp) {
            e.stopPropagation();
            return;
          }
        }
        e.preventDefault();
        e.stopPropagation();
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
      | { kind: 'pane'; pane: 'zh' | 'en' }
      | { kind: 'nextPage' }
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
    } else if (action.kind === 'pane') {
      this.triggerPaneChange(action.pane);
    } else if (action.kind === 'nextPage') {
      this.triggerNextPage();
    } else {
      this.stepBy(action.delta);
    }
  }

  private triggerPaneChange(pane: 'zh' | 'en'): void {
    if (this.activePane === pane) return;
    if (this.currentOnPaneChange) {
      this.currentOnPaneChange(pane);
    } else {
      this.setActivePane(pane);
    }
  }

  private triggerNextPage(): void {
    if (this.currentOnPageChange) {
      this.currentOnPageChange(1);
      return;
    }
    const isFiltering = this.filterQuery.length > 0;
    const enEnd = Math.max(0, Math.min(this.currentEnCount, this.currentOptions.length));
    const showEnPane = !isFiltering && enEnd > 0 && this.activePane === 'en';
    const itemCount = isFiltering
      ? this.filterMatches.length
      : showEnPane
        ? enEnd
        : Math.max(0, this.currentOptions.length - enEnd);
    const totalPages = Math.max(1, Math.ceil(itemCount / RESELECT_GRID_PAGE_SIZE));
    if (totalPages > 1) {
      this.setPage((this.currentPageIndex + 1) % totalPages);
    }
  }

  private repositionIfAnchored(): void {
    if (this.host?.ownerDocument && this.lastAnchorRect) {
      this.positionAtRect(this.host.ownerDocument, this.lastAnchorRect);
    }
  }

  private syncHighlightedScroll(): void {
    const innerList = this.listEl?.querySelector<HTMLElement>('.vi-en-list, .vi-grid');
    if (!innerList || innerList.scrollHeight <= innerList.clientHeight + 1) return;
    const highlighted = innerList.querySelector<HTMLElement>('[data-highlight="true"]');
    if (!highlighted) return;
    const itemTop = highlighted.offsetTop;
    const itemBottom = itemTop + highlighted.offsetHeight;
    if (itemTop < innerList.scrollTop) {
      innerList.scrollTop = itemTop;
    } else if (itemBottom > innerList.scrollTop + innerList.clientHeight) {
      innerList.scrollTop = itemBottom - innerList.clientHeight;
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
      this.barEl.style.setProperty('--vi-chip-fg', '#0f172a');
    }
  }

  private attachInteractiveItemHandlers(item: HTMLElement, optionIndex: number): void {
    item.addEventListener('mousedown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.selectCandidate(optionIndex);
    });
    item.addEventListener(
      'touchstart',
      (e) => {
        this.handleTouchStart(e, { kind: 'candidate', index: optionIndex });
      },
      { passive: false }
    );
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

  private renderGridCandidates(doc: Document): void {
    if (!this.barEl || !this.listEl) return;

    this.barEl.setAttribute('data-mode', 'grid');
    this.barEl.setAttribute('data-placement', this.currentPlacement);

    const total = this.currentOptions.length;
    const selectedIndex = Math.max(0, Math.min(this.currentSelectedIndex, total - 1));
    const isFiltering = this.filterQuery.length > 0;
    const enEnd = Math.max(0, Math.min(this.currentEnCount, total));
    const showEnPane = !isFiltering && enEnd > 0 && this.activePane === 'en';

    this.listEl.textContent = '';
    this.visiblePickOptionIndices = [];

    // 1. Transparent center window aligned directly over the target character in the editor
    const centerOpt = this.currentOptions[selectedIndex];
    const centerWin = doc.createElement('div');
    centerWin.className = 'vi-cand';
    centerWin.setAttribute('role', 'option');
    centerWin.setAttribute('data-index', String(selectedIndex));
    centerWin.setAttribute('data-dist', '0');
    centerWin.setAttribute('data-kind', centerOpt?.kind ?? 'char');
    centerWin.setAttribute('data-active', 'true');
    centerWin.setAttribute('aria-selected', 'true');
    const centerText = doc.createElement('span');
    centerText.className = 'vi-text';
    centerText.textContent = centerOpt?.text ?? '';
    centerWin.appendChild(centerText);
    this.listEl.appendChild(centerWin);

    // 2. Unified popup panel (auto-flipped cleanly above or below centerWin)
    const panelEl = doc.createElement('div');
    panelEl.className = 'vi-panel';

    // 2a. Explicit ZH / EN active mode switcher (only when English options exist and not filtering)
    if (!isFiltering && enEnd > 0) {
      const tabsEl = doc.createElement('div');
      tabsEl.className = 'vi-tabs';
      tabsEl.setAttribute('role', 'tablist');

      const zhTab = doc.createElement('button');
      zhTab.type = 'button';
      zhTab.className = 'vi-tab';
      zhTab.setAttribute('role', 'tab');
      zhTab.setAttribute('data-pane', 'zh');
      zhTab.setAttribute('data-active', showEnPane ? 'false' : 'true');
      zhTab.setAttribute('aria-selected', showEnPane ? 'false' : 'true');
      zhTab.textContent = '中文';
      zhTab.addEventListener('mousedown', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.triggerPaneChange('zh');
      });
      zhTab.addEventListener(
        'touchstart',
        (e) => {
          this.handleTouchStart(e, { kind: 'pane', pane: 'zh' });
        },
        { passive: false }
      );

      const enTab = doc.createElement('button');
      enTab.type = 'button';
      enTab.className = 'vi-tab';
      enTab.setAttribute('role', 'tab');
      enTab.setAttribute('data-pane', 'en');
      enTab.setAttribute('data-active', showEnPane ? 'true' : 'false');
      enTab.setAttribute('aria-selected', showEnPane ? 'true' : 'false');
      enTab.textContent = `EN · ${enEnd}`;
      enTab.addEventListener('mousedown', (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.triggerPaneChange('en');
      });
      enTab.addEventListener(
        'touchstart',
        (e) => {
          this.handleTouchStart(e, { kind: 'pane', pane: 'en' });
        },
        { passive: false }
      );

      tabsEl.appendChild(zhTab);
      tabsEl.appendChild(enTab);
      panelEl.appendChild(tabsEl);
    }

    const footerMeta = doc.createElement('div');
    footerMeta.className = 'vi-meta';
    footerMeta.addEventListener('mousedown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.triggerNextPage();
    });
    footerMeta.addEventListener(
      'touchstart',
      (e) => {
        this.handleTouchStart(e, { kind: 'nextPage' });
      },
      { passive: false }
    );

    // 2b. English 9-item vertical list pane
    if (showEnPane) {
      const totalPages = Math.max(1, Math.ceil(enEnd / RESELECT_GRID_PAGE_SIZE));
      const page = Math.max(0, Math.min(this.currentPageIndex, totalPages - 1));
      this.currentPageIndex = page;
      const startRank = page * RESELECT_GRID_PAGE_SIZE;
      const endRank = Math.min(enEnd, startRank + RESELECT_GRID_PAGE_SIZE);

      const enList = doc.createElement('div');
      enList.className = 'vi-en-list';

      for (let rank = startRank; rank < endRank; rank++) {
        // upperWing is stored reversed so index `enEnd - 1` is the #1 highest-ranked English option
        const optIdx = enEnd - 1 - rank;
        const opt = this.currentOptions[optIdx];
        const keyNum = rank - startRank + 1;
        this.visiblePickOptionIndices.push(optIdx);

        const row = doc.createElement('div');
        row.className = 'vi-cand vi-en-item';
        row.setAttribute('role', 'option');
        row.setAttribute('data-index', String(optIdx));
        row.setAttribute('data-kind', opt.kind);
        row.setAttribute('data-active', 'false');
        row.setAttribute('data-highlight', optIdx === selectedIndex ? 'true' : 'false');
        row.setAttribute('aria-selected', optIdx === selectedIndex ? 'true' : 'false');

        const numSpan = doc.createElement('span');
        numSpan.className = 'vi-num';
        numSpan.textContent = String(keyNum);
        row.appendChild(numSpan);

        const textSpan = doc.createElement('span');
        textSpan.className = 'vi-text';
        textSpan.textContent = opt.text;
        row.appendChild(textSpan);

        if (opt.detail) {
          const detailSpan = doc.createElement('span');
          detailSpan.className = 'vi-badge';
          detailSpan.textContent = opt.detail;
          row.appendChild(detailSpan);
        }

        this.attachInteractiveItemHandlers(row, optIdx);
        enList.appendChild(row);
      }

      panelEl.appendChild(enList);
      footerMeta.textContent =
        totalPages > 1
          ? `1-${endRank - startRank} 直选 · ↑↓ 翻页 ${page + 1}/${totalPages} · Tab 中文`
          : `1-${endRank - startRank} 直选 · Tab 中文`;
      footerMeta.title = `[${this.currentRaw}] 1-9 直选英文 · ↑/↓ 翻页 · Tab 切中文 · Esc 取消`;
      panelEl.appendChild(footerMeta);
      this.listEl.appendChild(panelEl);
      return;
    }

    // 2c. Filter status pill (only while user is typing direct-filter letters)
    if (isFiltering) {
      const pill = doc.createElement('div');
      pill.className = 'vi-filter-pill';
      pill.setAttribute('data-voidinput-filter', this.filterQuery);
      pill.textContent = `🔍 ${this.filterQuery}`;
      const countSpan = doc.createElement('span');
      countSpan.className = 'vi-filter-count';
      countSpan.textContent =
        this.filterMatches.length > 0 ? `· ${this.filterMatches.length}` : '· 无匹配';
      pill.appendChild(countSpan);
      panelEl.appendChild(pill);
    }

    // 2d. Chinese 3x3 Glass Grid
    if (isFiltering) {
      const matchTotal = this.filterMatches.length;
      if (matchTotal === 0) {
        const emptyEl = doc.createElement('div');
        emptyEl.className = 'vi-grid-empty';
        emptyEl.textContent = '无匹配 · Backspace 修改 · Esc 取消';
        panelEl.appendChild(emptyEl);
        this.currentPageIndex = 0;
        footerMeta.textContent = '0 匹配 · ⌫ 修改';
        footerMeta.title = 'Backspace 修改筛选 · Esc 恢复原字';
        panelEl.appendChild(footerMeta);
        this.listEl.appendChild(panelEl);
        return;
      }

      const clampedActive = Math.max(0, Math.min(this.activeFilteredIndex, matchTotal - 1));
      this.activeFilteredIndex = clampedActive;
      const totalPages = Math.max(1, Math.ceil(matchTotal / RESELECT_GRID_PAGE_SIZE));
      const page = Math.max(
        0,
        Math.min(Math.floor(clampedActive / RESELECT_GRID_PAGE_SIZE), totalPages - 1)
      );
      this.currentPageIndex = page;
      const start = page * RESELECT_GRID_PAGE_SIZE;
      const end = Math.min(matchTotal, start + RESELECT_GRID_PAGE_SIZE);

      const grid = doc.createElement('div');
      grid.className = 'vi-grid';
      grid.setAttribute('data-filtered', 'true');

      for (let mi = start; mi < end; mi++) {
        const match = this.filterMatches[mi];
        const keyNum = mi - start + 1;
        this.visiblePickOptionIndices.push(match.optionIndex);

        const cell = doc.createElement('div');
        cell.className = 'vi-cand vi-grid-cell';
        cell.setAttribute('role', 'option');
        cell.setAttribute('data-index', String(match.optionIndex));
        cell.setAttribute('data-kind', 'char');
        cell.setAttribute('data-active', 'false');
        cell.setAttribute('data-highlight', mi === clampedActive ? 'true' : 'false');
        cell.setAttribute('data-has-badge', match.badge ? 'true' : 'false');
        cell.setAttribute('aria-selected', mi === clampedActive ? 'true' : 'false');

        const numSpan = doc.createElement('span');
        numSpan.className = 'vi-num';
        numSpan.textContent = String(keyNum);
        cell.appendChild(numSpan);

        const textSpan = doc.createElement('span');
        textSpan.className = 'vi-text';
        textSpan.textContent = match.text;
        cell.appendChild(textSpan);

        if (match.badge) {
          const badgeSpan = doc.createElement('span');
          badgeSpan.className = 'vi-badge';
          badgeSpan.textContent = match.badge;
          cell.appendChild(badgeSpan);
        }

        this.attachInteractiveItemHandlers(cell, match.optionIndex);
        grid.appendChild(cell);
      }
      panelEl.appendChild(grid);

      footerMeta.textContent =
        totalPages > 1
          ? `1-${end - start} 直选 · ↑↓ 翻页 ${page + 1}/${totalPages}`
          : `1-${end - start} 直选 · Space 确认`;
      footerMeta.title = '数字 1-9 直选 · ↑/↓ 翻页 · Space/Enter 确认高亮 · Backspace 修改 · Esc 取消';
      panelEl.appendChild(footerMeta);
      this.listEl.appendChild(panelEl);
      return;
    }

    // Unfiltered Chinese 3x3 grid (indices enEnd .. total - 1)
    const zhTotal = Math.max(0, total - enEnd);
    if (zhTotal === 0) {
      this.currentPageIndex = 0;
      footerMeta.textContent = `${selectedIndex + 1}/${total}`;
      panelEl.appendChild(footerMeta);
      this.listEl.appendChild(panelEl);
      return;
    }

    const totalPages = Math.max(1, Math.ceil(zhTotal / RESELECT_GRID_PAGE_SIZE));
    const page = Math.max(0, Math.min(this.currentPageIndex, totalPages - 1));
    this.currentPageIndex = page;
    const pageStart = enEnd + page * RESELECT_GRID_PAGE_SIZE;
    const pageEnd = Math.min(total, pageStart + RESELECT_GRID_PAGE_SIZE);

    const grid = doc.createElement('div');
    grid.className = 'vi-grid';
    grid.setAttribute('data-filtered', 'false');

    for (let idx = pageStart; idx < pageEnd; idx++) {
      const opt = this.currentOptions[idx];
      const keyNum = idx - pageStart + 1;
      this.visiblePickOptionIndices.push(idx);

      const cell = doc.createElement('div');
      cell.className = 'vi-cand vi-grid-cell';
      cell.setAttribute('role', 'option');
      cell.setAttribute('data-index', String(idx));
      cell.setAttribute('data-kind', opt.kind);
      cell.setAttribute('data-active', 'false');
      cell.setAttribute('data-highlight', idx === selectedIndex ? 'true' : 'false');
      cell.setAttribute('aria-selected', idx === selectedIndex ? 'true' : 'false');

      const numSpan = doc.createElement('span');
      numSpan.className = 'vi-num';
      numSpan.textContent = String(keyNum);
      cell.appendChild(numSpan);

      const textSpan = doc.createElement('span');
      textSpan.className = 'vi-text';
      textSpan.textContent = opt.text;
      cell.appendChild(textSpan);

      this.attachInteractiveItemHandlers(cell, idx);
      grid.appendChild(cell);
    }
    panelEl.appendChild(grid);

    const hasMorePages = totalPages > 1;
    const tabHint = enEnd > 0 ? ' · Tab 英文' : '';
    footerMeta.textContent = hasMorePages
      ? `a-z 组词/拆字 · ↑↓ ${page + 1}/${totalPages}${tabHint}`
      : `1-${pageEnd - pageStart} 直选 · a-z 组词/拆字${tabHint}`;
    footerMeta.title = `[${this.currentRaw}] 1-9 直选 · 直接敲拼音组词或拆字筛选 · ↑/↓/滚轮翻页 · Tab 切英文 · Esc 取消`;
    panelEl.appendChild(footerMeta);
    this.listEl.appendChild(panelEl);
  }

  private renderDrumCandidates(doc: Document): void {
    if (!this.barEl || !this.topArrowEl || !this.listEl || !this.metaEl) return;

    this.barEl.setAttribute('data-mode', 'drum');
    this.barEl.setAttribute('data-placement', this.currentPlacement);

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
    this.visiblePickOptionIndices = [];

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
        this.attachInteractiveItemHandlers(item, idx);
      }

      this.listEl.appendChild(item);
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

    if (this.isGridMode()) {
      this.renderGridCandidates(doc);
    } else {
      this.renderDrumCandidates(doc);
    }
  }

  /**
   * Align the transparent center window directly over `rect` so upper candidates float
   * right above the character and the lower 3x3 grid floats cleanly below it, never covering text.
   */
  private positionAtRect(doc: Document, rect: DOMRect | null): void {
    if (!this.barEl || !rect) {
      return;
    }
    this.lastAnchorRect = rect;
    const win = doc.defaultView;
    const vw = win?.innerWidth || 1024;
    const vh = win?.innerHeight || 768;

    const targetW = Math.max(20, Math.min(168, Math.round(rect.width || 16)));
    const targetH = Math.max(20, Math.min(40, Math.round((rect.height || 20) + 2)));
    this.barEl.style.setProperty('--vi-center-w', `${targetW}px`);
    this.barEl.style.setProperty('--vi-center-h', `${targetH}px`);

    const spaceBelow = vh - rect.bottom;
    const spaceAbove = rect.top;
    const panelEl = this.listEl?.querySelector<HTMLElement>('.vi-panel');
    const innerList = panelEl?.querySelector<HTMLElement>('.vi-en-list, .vi-grid');
    if (innerList) {
      innerList.style.maxHeight = '';
      innerList.style.overflowY = '';
    }

    if (this.isGridMode()) {
      const estPanelH = this.activePane === 'en' && !this.filterQuery ? 312 : 172;
      const panelH = panelEl && panelEl.offsetHeight > 0 ? panelEl.offsetHeight : estPanelH;
      const needed = panelH + 8;
      const placement: 'below' | 'above' =
        spaceBelow < needed && spaceAbove > spaceBelow ? 'above' : 'below';
      this.currentPlacement = placement;
      this.barEl.setAttribute('data-placement', placement);

      const availSpace = placement === 'above' ? spaceAbove : spaceBelow;
      if (innerList && panelH + 8 > availSpace && availSpace > 80) {
        const innerH = innerList.offsetHeight > 0 ? innerList.offsetHeight : panelH - 48;
        const chromeH = Math.max(0, panelH - innerH);
        innerList.style.maxHeight = `${Math.max(48, Math.floor(availSpace - chromeH - 12))}px`;
        innerList.style.overflowY = 'auto';
      }

      const barWidth = this.barEl.offsetWidth || Math.max(120, targetW);
      const effectivePanelH =
        panelEl && panelEl.offsetHeight > 0 ? panelEl.offsetHeight : Math.min(panelH, Math.max(72, availSpace - 10));
      const activeEl = this.listEl?.querySelector<HTMLElement>('.vi-cand[data-active="true"]');
      const centerSlotCenterOffsetTop =
        activeEl && activeEl.offsetHeight > 0
          ? activeEl.offsetTop + activeEl.offsetHeight / 2
          : placement === 'above'
            ? effectivePanelH + 3 + targetH / 2
            : targetH / 2;
      const targetCenterY = rect.top + (rect.height || targetH) / 2;
      const top = targetCenterY - centerSlotCenterOffsetTop;

      const targetCenterX = rect.left + (rect.width || 0) / 2;
      const rawLeft = targetCenterX - barWidth / 2;
      const left = Math.max(4, Math.min(rawLeft, Math.max(4, vw - barWidth - 4)));

      this.barEl.style.top = `${Math.round(top)}px`;
      this.barEl.style.left = `${Math.round(left)}px`;
      this.syncHighlightedScroll();
      return;
    }

    const barWidth = this.barEl.offsetWidth || Math.max(30, targetW);
    const activeEl = this.listEl?.querySelector<HTMLElement>(
      '.vi-cand[data-active="true"]'
    );
    const fallbackOffset = 14 + this.reelRadius * 24 + targetH / 2;
    const centerSlotCenterOffsetTop =
      activeEl && activeEl.offsetHeight > 0
        ? activeEl.offsetTop + activeEl.offsetHeight / 2
        : fallbackOffset;
    const targetCenterY = rect.top + (rect.height || targetH) / 2;
    const rawTop = targetCenterY - centerSlotCenterOffsetTop;
    const barHeight = this.barEl.offsetHeight || (14 + (this.reelRadius * 2 + 1) * 24 + 20);
    const lowerNeeded = Math.max(0, rawTop + barHeight - rect.bottom) + 6;
    const placement: 'below' | 'above' =
      spaceBelow < lowerNeeded && spaceAbove > spaceBelow ? 'above' : 'below';
    this.currentPlacement = placement;
    this.barEl.setAttribute('data-placement', placement);

    const top =
      placement === 'above' ? Math.round(rect.top - barHeight - 4) : rawTop;
    const targetCenterX = rect.left + (rect.width || 0) / 2;
    const rawLeft = targetCenterX - barWidth / 2;
    const left = Math.max(4, Math.min(rawLeft, Math.max(4, vw - barWidth - 4)));

    this.barEl.style.top = `${Math.round(top)}px`;
    this.barEl.style.left = `${Math.round(left)}px`;
  }

  /**
   * Show the borderless inline Reselect UI aligned around the target character/word.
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
    this.activePane =
      this.currentTargetMode === 'char' &&
      this.currentEnCount > 0 &&
      this.currentSelectedIndex < this.currentEnCount
        ? 'en'
        : 'zh';
    this.currentPlacement = 'below';
    this.currentOnSelect = options.onSelect ?? this.defaultOnSelect;
    this.currentOnPaneChange = options.onPaneChange ?? this.defaultOnPaneChange;
    this.currentOnPageChange = options.onPageChange ?? this.defaultOnPageChange;
    this.filterQuery = '';
    this.filterMatches = [];
    this.activeFilteredIndex = 0;
    this.currentPageIndex =
      this.activePane === 'en'
        ? Math.floor((this.currentEnCount - 1 - this.currentSelectedIndex) / RESELECT_GRID_PAGE_SIZE)
        : this.currentSelectedIndex >= this.currentEnCount
          ? Math.floor((this.currentSelectedIndex - this.currentEnCount) / RESELECT_GRID_PAGE_SIZE)
          : 0;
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

  /** Update active filter query & ranked matches inside an open char reselect popup. */
  setFilter(
    query: string,
    matches: ReselectFilterMatch[],
    activeFilteredIndex = 0
  ): void {
    if (!this.visible) return;
    this.filterQuery = query;
    this.filterMatches = matches;
    this.activeFilteredIndex =
      matches.length > 0 ? Math.max(0, Math.min(activeFilteredIndex, matches.length - 1)) : 0;
    if (!query) {
      this.currentPageIndex =
        this.currentSelectedIndex >= this.currentEnCount
          ? Math.floor((this.currentSelectedIndex - this.currentEnCount) / RESELECT_GRID_PAGE_SIZE)
          : 0;
    }
    this.renderCandidates();
    if (this.host?.ownerDocument && this.lastAnchorRect) {
      this.positionAtRect(this.host.ownerDocument, this.lastAnchorRect);
    }
  }

  /** Move the highlighted cell inside an active filtered match list. */
  setActiveFilteredIndex(index: number): void {
    if (!this.visible || !this.filterQuery || this.filterMatches.length === 0) return;
    this.activeFilteredIndex = Math.max(0, Math.min(index, this.filterMatches.length - 1));
    this.renderCandidates();
    this.repositionIfAnchored();
  }

  /** Switch between Chinese 3x3 grid and English 9-item vertical list inside char reselect mode. */
  setActivePane(pane: 'zh' | 'en'): void {
    if (!this.visible || !this.isGridMode()) return;
    if (pane === 'en' && this.currentEnCount <= 0) return;
    if (this.activePane === pane) return;
    this.activePane = pane;
    this.currentPageIndex = 0;
    this.renderCandidates();
    this.repositionIfAnchored();
  }

  /** Flip the visible 3x3 grid or 9-item English list page (clamps cleanly to available pages). */
  setPage(pageIndex: number): void {
    if (!this.visible || !this.isGridMode()) return;
    if (this.filterQuery.length > 0) {
      const totalPages = Math.max(1, Math.ceil(this.filterMatches.length / RESELECT_GRID_PAGE_SIZE));
      const clampedPage = Math.max(0, Math.min(pageIndex, totalPages - 1));
      this.activeFilteredIndex = clampedPage * RESELECT_GRID_PAGE_SIZE;
      this.currentPageIndex = clampedPage;
      this.renderCandidates();
      this.repositionIfAnchored();
      return;
    }
    const itemCount =
      this.activePane === 'en'
        ? this.currentEnCount
        : Math.max(0, this.currentOptions.length - this.currentEnCount);
    const totalPages = Math.max(1, Math.ceil(itemCount / RESELECT_GRID_PAGE_SIZE));
    this.currentPageIndex = Math.max(0, Math.min(pageIndex, totalPages - 1));
    this.renderCandidates();
    this.repositionIfAnchored();
  }

  updateSelection(selectedIndex: number): void {
    if (!this.visible || this.currentOptions.length === 0) {
      return;
    }
    const clamped = Math.max(0, Math.min(selectedIndex, this.currentOptions.length - 1));
    this.currentSelectedIndex = clamped;
    if (!this.filterQuery && this.isGridMode()) {
      const nextPane: 'zh' | 'en' =
        this.currentEnCount > 0 && clamped < this.currentEnCount ? 'en' : 'zh';
      this.activePane = nextPane;
      if (nextPane === 'en') {
        this.currentPageIndex = Math.floor(
          (this.currentEnCount - 1 - clamped) / RESELECT_GRID_PAGE_SIZE
        );
      } else {
        this.currentPageIndex = Math.floor((clamped - this.currentEnCount) / RESELECT_GRID_PAGE_SIZE);
      }
    }
    this.renderCandidates();
    if (this.isGridMode()) {
      this.repositionIfAnchored();
    }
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
    this.activePane = 'zh';
    this.currentPlacement = 'below';
    this.filterQuery = '';
    this.filterMatches = [];
    this.activeFilteredIndex = 0;
    this.currentPageIndex = 0;
    this.visiblePickOptionIndices = [];
    this.lastAnchorRect = null;
    this.currentOnSelect = undefined;
    this.currentOnPaneChange = undefined;
    this.currentOnPageChange = undefined;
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

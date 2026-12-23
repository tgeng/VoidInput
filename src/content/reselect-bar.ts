import type { ReselectOption } from '../core/decoder';
import type { ReselectFilterMatch } from '../core/reselect-filter';
import type { DecodedSegment } from '../shared/types';
import { getCaretClientRect } from './caret-indicator';
import {
  getGoogleDocsTopDocument,
  isGoogleDocsInputElement,
} from './google-docs-adapter';

export const RESELECT_GRID_PAGE_SIZE = 10;
const TAPE_UPPER_MAX_ROWS = 5;
const TAPE_LOWER_MAX_ROWS = 1;

export interface ReselectTapeRow {
  kind: 'en' | 'zh' | 'filter';
  /** Flat option indices (for `en` and `zh`) or match indices (for `filter`). */
  indices: number[];
}

/**
 * Single source of truth partitioning reselect candidates into the sliding vertical tape:
 * - While filtering Chinese (`filterQuery.length > 0`): ONLY filtered ZH rows (10 per row).
 * - In `word` mode: 1 candidate per row.
 * - In unfiltered `char` mode: EN options first (1 word per row, highest-ranked EN closest
 *   to ZH), followed by ZH options packed 10 per horizontal row.
 */
export function buildReselectTapeRows(params: {
  targetMode: 'char' | 'word';
  optionCount: number;
  enCount: number;
  filterQuery: string;
  filterMatchCount: number;
  pageSize?: number;
}): ReselectTapeRow[] {
  const pageSize = Math.max(1, params.pageSize ?? RESELECT_GRID_PAGE_SIZE);
  const rows: ReselectTapeRow[] = [];

  if (params.filterQuery.length > 0) {
    for (let i = 0; i < params.filterMatchCount; i += pageSize) {
      const indices: number[] = [];
      const end = Math.min(params.filterMatchCount, i + pageSize);
      for (let j = i; j < end; j++) {
        indices.push(j);
      }
      rows.push({ kind: 'filter', indices });
    }
    return rows;
  }

  if (params.targetMode === 'word') {
    for (let i = 0; i < params.optionCount; i++) {
      rows.push({ kind: 'en', indices: [i] });
    }
    return rows;
  }

  const enEnd = Math.max(0, Math.min(params.enCount, params.optionCount));
  for (let i = 0; i < enEnd; i++) {
    rows.push({ kind: 'en', indices: [i] });
  }
  for (let i = enEnd; i < params.optionCount; i += pageSize) {
    const indices: number[] = [];
    const end = Math.min(params.optionCount, i + pageSize);
    for (let j = i; j < end; j++) {
      indices.push(j);
    }
    rows.push({ kind: 'zh', indices });
  }
  return rows;
}

/** Return the row index containing `activeIndex` (0 when empty or not found). */
export function getActiveTapeRowIndex(rows: ReselectTapeRow[], activeIndex: number): number {
  if (rows.length === 0) return 0;
  for (let r = 0; r < rows.length; r++) {
    if (rows[r].indices.includes(activeIndex)) {
      return r;
    }
  }
  return Math.max(0, Math.min(rows.length - 1, activeIndex < 0 ? 0 : rows.length - 1));
}

function digitLabelForSlot(slot: number): string {
  return slot === 9 ? '0' : String(slot + 1);
}

export interface ReselectBarOptions {
  /** Number of visible drum rows on each side of the transparent center window in word mode (default 2). */
  reelRadius?: number;
  /** Default selection callback when user clicks a candidate. */
  onSelect?: (candidateIndex: number, candidateText: string) => void;
  /** Callback when user scrolls mouse wheel, clicks ▲/▼, or presses ↑/↓. */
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
  /** 'char' for sliding tape (1-per-row EN + 10-per-row ZH); 'word' for English/raw drum */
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
 * Borderless Direct-Overlay Sliding-Tape Reselect UI mounted in `#top-layer`
 * (`popover="manual"` + closed Shadow DOM).
 *
 * - **Center anchor**: 100% transparent, click-through window aligned directly over the real
 *   character in the input box — NEVER covers or duplicates the typed text.
 * - **Sliding vertical tape (`targetMode === 'char'`)**:
 *   - EN options sit above ZH, 1 word per row (highest-ranked EN closest to ZH row 0).
 *   - ZH options are packed horizontally, up to 10 candidates per row (`1–9`, `0` badges).
 *   - Moving ↑/↓ shifts the entire tape row-by-row past the center anchor so earlier ZH rows
 *     move above the input line and gradually push EN rows out of view.
 *   - Typing Chinese direct-filter keys (`a–z` / `;`) resets to filtered row 0 (10 per row).
 * - **Word drum (`targetMode === 'word'`)**: compact centered vertical drum (1 word per row).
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
  private currentPlacement: 'below' | 'above' = 'below';
  private currentOnSelect?: (
    candidateIndex: number,
    candidateText: string
  ) => void;

  /** Unified direct-filter state (active when user types a-z inside char reselect) */
  private filterQuery = '';
  private filterMatches: ReselectFilterMatch[] = [];
  private activeFilteredIndex = 0;
  private currentPageIndex = 0;
  /** Exact 1..9,0 -> optionIndex mapping for the currently active horizontal ZH/filter row */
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

  getVisiblePickOptionIndices(): number[] {
    return [...this.visiblePickOptionIndices];
  }

  private getDerivedActivePane(): 'zh' | 'en' {
    if (this.filterQuery.length > 0) {
      return 'zh';
    }
    if (
      this.currentEnCount > 0 &&
      this.currentSelectedIndex >= 0 &&
      this.currentSelectedIndex < this.currentEnCount
    ) {
      return 'en';
    }
    if (this.currentTargetMode === 'word') {
      const opt = this.currentOptions[this.currentSelectedIndex];
      if (!opt || opt.kind === 'en' || opt.kind === 'raw') {
        return 'en';
      }
    }
    return 'zh';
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
      activePane: this.getDerivedActivePane(),
      placement: this.currentPlacement,
      hint:
        this.currentTargetMode === 'char'
          ? '←→ 选词 / ↑↓ 翻页 / 1-9,0 / a-z / Shift·Space·Enter'
          : '↑/↓',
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

  private isTapeMode(): boolean {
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
      .vi-bar[data-mode="drum"][data-placement="above"] .vi-cand[data-active="true"],
      .vi-bar[data-mode="tape"][data-placement="above"] .vi-cand[data-active="true"][data-en-active="true"] {
        padding: 0 8px;
        background: var(--vi-chip-highlight-bg) !important;
        border: 1px solid var(--vi-chip-highlight-ring) !important;
        pointer-events: none;
      }
      .vi-bar[data-mode="drum"][data-placement="above"] .vi-cand[data-active="true"] .vi-text,
      .vi-bar[data-mode="tape"][data-placement="above"] .vi-cand[data-active="true"][data-en-active="true"] .vi-text {
        visibility: visible;
        color: var(--vi-chip-fg);
      }
      .vi-bar[data-mode="tape"][data-placement="above"] .vi-cand[data-active="true"][data-en-active="false"] {
        display: none;
      }
      .vi-tape-upper {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: flex-end;
        gap: 3px;
        overflow: hidden;
        pointer-events: none;
      }
      .vi-tape-lower {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: flex-start;
        gap: 3px;
        overflow: hidden;
        pointer-events: none;
      }
      .vi-tape-row {
        flex: 0 0 auto;
        display: flex;
        flex-direction: row;
        flex-wrap: nowrap;
        align-items: stretch;
        justify-content: flex-start;
        gap: 3px;
        max-width: calc(100vw - 16px);
        overflow-x: auto;
        scrollbar-width: none;
        padding: 3px 4px;
        border-radius: 10px;
        border: 1px solid var(--vi-grid-border);
        background: var(--vi-grid-bg);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
        pointer-events: auto;
      }
      .vi-tape-row::-webkit-scrollbar {
        display: none;
      }
      .vi-tape-row[data-active="false"] {
        padding: 2px 4px;
        border-radius: 8px;
        box-shadow: none;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
      }
      .vi-tape-row[data-dist="1"] {
        opacity: 0.78;
        transform: scale(0.97);
      }
      .vi-tape-row[data-dist="2"] {
        opacity: 0.56;
        transform: scale(0.93);
      }
      .vi-tape-row[data-dist="3"] {
        opacity: 0.40;
        transform: scale(0.90);
      }
      .vi-tape-en-row {
        flex: 0 0 auto;
        display: flex;
        flex-direction: row;
        align-items: center;
        justify-content: center;
        pointer-events: none;
      }
      .vi-tape-en-pill {
        height: 21px;
        padding: 0 8px;
        font-size: 12px;
        border-color: var(--vi-grid-border);
      }
      .vi-tape-en-row[data-dist="1"] .vi-tape-en-pill {
        opacity: 0.90;
      }
      .vi-tape-en-row[data-dist="2"] .vi-tape-en-pill {
        opacity: 0.68;
        transform: scale(0.95);
      }
      .vi-tape-en-row[data-dist="3"] .vi-tape-en-pill {
        opacity: 0.48;
        transform: scale(0.91);
      }
      .vi-cand.vi-tape-cell {
        position: relative;
        flex: 0 0 auto;
        flex-direction: column;
        gap: 1px;
        height: auto;
        min-height: 28px;
        min-width: 34px;
        max-width: 96px;
        padding: 3px 6px 3px 14px;
        border-radius: 7px;
        background: var(--vi-chip-bg);
      }
      .vi-cand.vi-tape-cell[data-compact="true"] {
        min-height: 22px;
        min-width: 28px;
        padding: 1px 5px;
        font-size: 12.5px;
      }
      .vi-cand.vi-tape-cell[data-has-badge="true"] {
        min-height: 36px;
        min-width: 48px;
      }
      .vi-cand.vi-tape-cell:hover {
        background: var(--vi-chip-hover-bg);
        border-color: var(--vi-chip-highlight-ring);
      }
      .vi-cand.vi-tape-cell[data-highlight="true"] {
        background: var(--vi-chip-highlight-bg);
        border-color: var(--vi-chip-highlight-ring);
      }
      .vi-filter-pill {
        flex: 0 0 auto;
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
        const scrollable = this.listEl?.querySelector<HTMLElement>('.vi-tape-row[data-active="true"]');
        if (scrollable && scrollable.scrollWidth > scrollable.clientWidth + 1 && Math.abs(e.deltaX) > Math.abs(dy)) {
          e.stopPropagation();
          return;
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

  private syncHighlightedScrollHorizontal(): void {
    const rowEl = this.listEl?.querySelector<HTMLElement>('.vi-tape-row[data-active="true"]');
    if (!rowEl || rowEl.scrollWidth <= rowEl.clientWidth + 1) return;
    const highlighted = rowEl.querySelector<HTMLElement>('[data-highlight="true"]');
    if (!highlighted) return;
    const itemLeft = highlighted.offsetLeft;
    const itemRight = itemLeft + highlighted.offsetWidth;
    if (itemLeft < rowEl.scrollLeft) {
      rowEl.scrollLeft = itemLeft;
    } else if (itemRight > rowEl.scrollLeft + rowEl.clientWidth) {
      rowEl.scrollLeft = itemRight - rowEl.clientWidth;
    }
  }

  private repositionIfAnchored(): void {
    if (this.host?.ownerDocument && this.lastAnchorRect) {
      this.positionAtRect(this.host.ownerDocument, this.lastAnchorRect);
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

  private renderTapeRowElement(
    doc: Document,
    row: ReselectTapeRow,
    opts: { isActive: boolean; dist: number; selectedIndex: number; activeFilteredIndex: number }
  ): HTMLElement {
    if (row.kind === 'en') {
      const optIdx = row.indices[0];
      const opt = this.currentOptions[optIdx];
      const wrapper = doc.createElement('div');
      wrapper.className = 'vi-tape-en-row';
      wrapper.setAttribute('data-dist', String(Math.min(3, opts.dist)));

      const pill = doc.createElement('div');
      pill.className = 'vi-cand vi-tape-en-pill';
      pill.setAttribute('role', 'option');
      pill.setAttribute('data-index', String(optIdx));
      pill.setAttribute('data-kind', opt.kind);
      pill.setAttribute('data-active', 'false');
      pill.setAttribute('aria-selected', 'false');

      const textSpan = doc.createElement('span');
      textSpan.className = 'vi-text';
      textSpan.textContent = opt.text;
      pill.appendChild(textSpan);

      this.attachInteractiveItemHandlers(pill, optIdx);
      wrapper.appendChild(pill);
      return wrapper;
    }

    const rowEl = doc.createElement('div');
    rowEl.className = 'vi-tape-row';
    rowEl.setAttribute('data-kind', row.kind);
    rowEl.setAttribute('data-active', opts.isActive ? 'true' : 'false');
    if (!opts.isActive) {
      rowEl.setAttribute('data-dist', String(Math.min(3, opts.dist)));
    }

    for (let slot = 0; slot < row.indices.length; slot++) {
      const rawIdx = row.indices[slot];
      const isFilter = row.kind === 'filter';
      const match = isFilter ? this.filterMatches[rawIdx] : undefined;
      const optIdx = isFilter ? match!.optionIndex : rawIdx;
      const opt = this.currentOptions[optIdx];
      const text = isFilter ? match!.text : opt.text;
      const badge = isFilter ? match!.badge : '';
      const isHighlighted =
        opts.isActive &&
        (isFilter ? rawIdx === opts.activeFilteredIndex : optIdx === opts.selectedIndex);

      if (opts.isActive) {
        this.visiblePickOptionIndices.push(optIdx);
      }

      const cell = doc.createElement('div');
      cell.className = 'vi-cand vi-tape-cell';
      cell.setAttribute('role', 'option');
      cell.setAttribute('data-index', String(optIdx));
      cell.setAttribute('data-kind', isFilter ? 'char' : opt.kind);
      cell.setAttribute('data-active', 'false');
      cell.setAttribute('data-compact', opts.isActive ? 'false' : 'true');
      cell.setAttribute('data-highlight', isHighlighted ? 'true' : 'false');
      cell.setAttribute('data-has-badge', opts.isActive && badge ? 'true' : 'false');
      cell.setAttribute('aria-selected', isHighlighted ? 'true' : 'false');

      if (opts.isActive) {
        const numSpan = doc.createElement('span');
        numSpan.className = 'vi-num';
        numSpan.textContent = digitLabelForSlot(slot);
        cell.appendChild(numSpan);
      }

      const textSpan = doc.createElement('span');
      textSpan.className = 'vi-text';
      textSpan.textContent = text;
      cell.appendChild(textSpan);

      if (opts.isActive && badge) {
        const badgeSpan = doc.createElement('span');
        badgeSpan.className = 'vi-badge';
        badgeSpan.textContent = badge;
        cell.appendChild(badgeSpan);
      }

      this.attachInteractiveItemHandlers(cell, optIdx);
      rowEl.appendChild(cell);
    }

    return rowEl;
  }

  private renderTapeCandidates(doc: Document): void {
    if (!this.barEl || !this.topArrowEl || !this.listEl || !this.metaEl) return;

    this.barEl.setAttribute('data-mode', 'tape');
    this.barEl.setAttribute('data-placement', this.currentPlacement);

    const total = this.currentOptions.length;
    const selectedIndex = Math.max(0, Math.min(this.currentSelectedIndex, total - 1));
    const isFiltering = this.filterQuery.length > 0;
    const enEnd = Math.max(0, Math.min(this.currentEnCount, total));

    const rows = buildReselectTapeRows({
      targetMode: this.currentTargetMode,
      optionCount: total,
      enCount: enEnd,
      filterQuery: this.filterQuery,
      filterMatchCount: this.filterMatches.length,
      pageSize: RESELECT_GRID_PAGE_SIZE,
    });

    const clampedActiveFilter =
      this.filterMatches.length > 0
        ? Math.max(0, Math.min(this.activeFilteredIndex, this.filterMatches.length - 1))
        : 0;
    this.activeFilteredIndex = clampedActiveFilter;

    const activeRowIdx = getActiveTapeRowIndex(
      rows,
      isFiltering ? clampedActiveFilter : selectedIndex
    );
    const activeRow = rows[activeRowIdx];

    if (!activeRow) {
      this.currentPageIndex = 0;
    } else if (isFiltering) {
      this.currentPageIndex = activeRowIdx;
    } else if (activeRow.kind === 'en') {
      this.currentPageIndex = Math.max(0, enEnd - 1 - selectedIndex);
    } else {
      const firstZhRow = rows.findIndex((r) => r.kind === 'zh');
      this.currentPageIndex = Math.max(0, activeRowIdx - (firstZhRow >= 0 ? firstZhRow : 0));
    }

    this.listEl.textContent = '';
    this.visiblePickOptionIndices = [];

    const upperStart = Math.max(0, activeRowIdx - TAPE_UPPER_MAX_ROWS);
    const lowerEnd = Math.min(rows.length, activeRowIdx + 1 + TAPE_LOWER_MAX_ROWS);
    const hasMoreAbove = upperStart > 0;
    const hasAbove = activeRowIdx > 0;
    const hasBelow = activeRowIdx < rows.length - 1;

    this.topArrowEl.textContent = hasMoreAbove ? `▲ ${upperStart}` : '▲';
    this.topArrowEl.setAttribute('data-empty', hasAbove ? 'false' : 'true');

    // 1. Upper sliding tape (rows above the center anchor; closest row sits flush at bottom)
    const upperEl = doc.createElement('div');
    upperEl.className = 'vi-tape-upper';
    for (let r = upperStart; r < activeRowIdx; r++) {
      upperEl.appendChild(
        this.renderTapeRowElement(doc, rows[r], {
          isActive: false,
          dist: activeRowIdx - r,
          selectedIndex,
          activeFilteredIndex: clampedActiveFilter,
        })
      );
    }
    this.listEl.appendChild(upperEl);

    // 2. Transparent center anchor aligned directly over the target character in the editor
    const centerOpt = this.currentOptions[selectedIndex];
    const isEnActive = activeRow?.kind === 'en';
    const centerWin = doc.createElement('div');
    centerWin.className = 'vi-cand';
    centerWin.setAttribute('role', 'option');
    centerWin.setAttribute('data-index', String(selectedIndex));
    centerWin.setAttribute('data-dist', '0');
    centerWin.setAttribute('data-kind', centerOpt?.kind ?? 'char');
    centerWin.setAttribute('data-active', 'true');
    centerWin.setAttribute('data-en-active', isEnActive ? 'true' : 'false');
    centerWin.setAttribute('aria-selected', 'true');
    const centerText = doc.createElement('span');
    centerText.className = 'vi-text';
    centerText.textContent = centerOpt?.text ?? '';
    centerWin.appendChild(centerText);
    this.listEl.appendChild(centerWin);

    // 2b. Filter pill stays outside `.vi-tape-upper` so it remains visible even when rect.top is near 0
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
      this.listEl.appendChild(pill);
    }

    // 3. Active horizontal ZH / filtered row (10 per row, 1–9/0 badges)
    if (isFiltering && this.filterMatches.length === 0) {
      const emptyEl = doc.createElement('div');
      emptyEl.className = 'vi-grid-empty';
      emptyEl.textContent = '无匹配 · Backspace 修改 · Esc 取消';
      this.listEl.appendChild(emptyEl);
    } else if (activeRow && activeRow.kind !== 'en') {
      this.listEl.appendChild(
        this.renderTapeRowElement(doc, activeRow, {
          isActive: true,
          dist: 0,
          selectedIndex,
          activeFilteredIndex: clampedActiveFilter,
        })
      );
    }

    // 4. Lower sliding tape preview rows (below active row)
    if (activeRowIdx + 1 < lowerEnd) {
      const lowerEl = doc.createElement('div');
      lowerEl.className = 'vi-tape-lower';
      for (let r = activeRowIdx + 1; r < lowerEnd; r++) {
        lowerEl.appendChild(
          this.renderTapeRowElement(doc, rows[r], {
            isActive: false,
            dist: r - activeRowIdx,
            selectedIndex,
            activeFilteredIndex: clampedActiveFilter,
          })
        );
      }
      this.listEl.appendChild(lowerEl);
    }

    // 5. Compact footer hint & pager indicator (click steps +1 row)
    if (isFiltering) {
      const totalPages = Math.max(1, rows.length);
      this.metaEl.textContent =
        this.filterMatches.length === 0
          ? '0 匹配 · ⌫ 修改'
          : `${clampedActiveFilter + 1}/${this.filterMatches.length} · ←→ 选 · ↑↓ ${activeRowIdx + 1}/${totalPages}${hasBelow ? ' ▼' : ''}`;
      this.metaEl.title = '←→ 选词 · ↑↓ 翻页 · 1-9/0 直选 · Shift/Space/Enter 确认 · ⌫ 修改 · Esc 取消';
    } else if (isEnActive) {
      const enPos = enEnd - selectedIndex;
      this.metaEl.textContent = `EN ${enPos}/${enEnd} · ↑↓ 换词 · Shift/Space/Enter 确认${hasBelow ? ' ▼' : ''}`;
      this.metaEl.title = `[${this.currentRaw}] ↑↓ 切换英文/中文 · Shift/Space/Enter 确认 · Esc 取消`;
    } else {
      const firstZhRow = rows.findIndex((r) => r.kind === 'zh');
      const zhTotalPages = Math.max(1, rows.length - (firstZhRow >= 0 ? firstZhRow : 0));
      const zhPage = this.currentPageIndex + 1;
      const enHint = enEnd > 0 ? ' · ↑ 英文' : '';
      this.metaEl.textContent = `←→ 选 · ↑↓ ${zhPage}/${zhTotalPages} · 1-9/0 · a-z 筛${enHint}${hasBelow ? ' ▼' : ''}`;
      this.metaEl.title = `[${this.currentRaw}] ←→ 选词 · ↑↓ 整页平移 · 1-9/0 直选 · a-z 组词/拆字筛选 · Shift/Space/Enter 确认 · Esc 取消`;
    }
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

    if (this.isTapeMode()) {
      this.renderTapeCandidates(doc);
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

    // Reset position before measuring so CSS shrink-to-fit never clamps width to the prior left offset
    this.barEl.style.left = '0px';
    this.barEl.style.top = '0px';

    const targetW = Math.max(20, Math.min(168, Math.round(rect.width || 16)));
    const targetH = Math.max(20, Math.min(40, Math.round((rect.height || 20) + 2)));
    this.barEl.style.setProperty('--vi-center-w', `${targetW}px`);
    this.barEl.style.setProperty('--vi-center-h', `${targetH}px`);

    const spaceBelow = vh - rect.bottom;
    const spaceAbove = rect.top;
    const upperEl = this.listEl?.querySelector<HTMLElement>('.vi-tape-upper');
    const lowerEl = this.listEl?.querySelector<HTMLElement>('.vi-tape-lower');
    const filterPillEl = this.listEl?.querySelector<HTMLElement>('.vi-filter-pill');
    if (upperEl) upperEl.style.maxHeight = '';
    if (lowerEl) lowerEl.style.maxHeight = '';

    if (this.isTapeMode()) {
      const activeRowEl = this.listEl?.querySelector<HTMLElement>(
        '.vi-tape-row[data-active="true"], .vi-grid-empty'
      );
      const activeWinEl = this.listEl?.querySelector<HTMLElement>('.vi-cand[data-active="true"]');
      const isEnActive = activeWinEl?.getAttribute('data-en-active') === 'true';
      const measuredFilterH =
        filterPillEl ? (filterPillEl.offsetHeight > 0 ? filterPillEl.offsetHeight + 3 : 23) : 0;
      const measuredActiveH =
        activeRowEl && activeRowEl.offsetHeight > 0 ? activeRowEl.offsetHeight : activeRowEl ? 42 : 0;
      const measuredMetaH = this.metaEl && this.metaEl.offsetHeight > 0 ? this.metaEl.offsetHeight : 22;
      const measuredLowerPreviewH =
        !activeRowEl && lowerEl ? (lowerEl.offsetHeight > 0 ? Math.min(lowerEl.offsetHeight, 34) : 28) : 0;
      const estLowerH = measuredFilterH + (activeRowEl ? 42 : measuredLowerPreviewH) + 22;
      const lowerNeeded = Math.max(
        estLowerH,
        measuredFilterH + measuredActiveH + measuredLowerPreviewH + measuredMetaH + 10
      );
      const placement: 'below' | 'above' =
        spaceBelow < lowerNeeded && spaceAbove > spaceBelow ? 'above' : 'below';
      this.currentPlacement = placement;
      this.barEl.setAttribute('data-placement', placement);

      if (placement === 'below') {
        if (upperEl) {
          upperEl.style.maxHeight = `${Math.max(0, Math.floor(spaceAbove - 22))}px`;
        }
        if (lowerEl) {
          const remBelow = spaceBelow - measuredFilterH - measuredActiveH - measuredMetaH - 16;
          lowerEl.style.maxHeight = `${Math.max(0, Math.floor(remBelow))}px`;
        }
      } else {
        if (lowerEl) {
          lowerEl.style.maxHeight = '0px';
        }
        if (upperEl) {
          const visibleAnchorH = isEnActive ? targetH : 0;
          const remAbove =
            spaceAbove - measuredFilterH - measuredActiveH - measuredMetaH - visibleAnchorH - 38;
          upperEl.style.maxHeight = `${Math.max(0, Math.floor(remAbove))}px`;
        }
      }

      const barWidth = this.barEl.offsetWidth || Math.max(120, targetW);
      const barHeight =
        this.barEl.offsetHeight ||
        (measuredFilterH + measuredActiveH + measuredMetaH + (isEnActive || placement === 'below' ? targetH : 0) + 20);
      const centerSlotCenterOffsetTop =
        activeWinEl && activeWinEl.offsetHeight > 0
          ? activeWinEl.offsetTop + activeWinEl.offsetHeight / 2
          : targetH / 2;
      const targetCenterY = rect.top + (rect.height || targetH) / 2;
      const top =
        placement === 'above'
          ? Math.round(rect.top - barHeight - 4)
          : targetCenterY - centerSlotCenterOffsetTop;

      const targetCenterX = rect.left + (rect.width || 0) / 2;
      const rawLeft = targetCenterX - barWidth / 2;
      const left = Math.max(4, Math.min(rawLeft, Math.max(4, vw - barWidth - 4)));

      this.barEl.style.top = `${Math.round(top)}px`;
      this.barEl.style.left = `${Math.round(left)}px`;
      this.syncHighlightedScrollHorizontal();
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
    this.currentPlacement = 'below';
    this.currentOnSelect = options.onSelect ?? this.defaultOnSelect;
    this.filterQuery = '';
    this.filterMatches = [];
    this.activeFilteredIndex = 0;
    this.currentPageIndex = 0;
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

  updateSelection(selectedIndex: number): void {
    if (!this.visible || this.currentOptions.length === 0) {
      return;
    }
    this.currentSelectedIndex = Math.max(
      0,
      Math.min(selectedIndex, this.currentOptions.length - 1)
    );
    this.renderCandidates();
    if (this.isTapeMode()) {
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
    this.currentPlacement = 'below';
    this.filterQuery = '';
    this.filterMatches = [];
    this.activeFilteredIndex = 0;
    this.currentPageIndex = 0;
    this.visiblePickOptionIndices = [];
    this.lastAnchorRect = null;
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

import type { ActivationMode, CaretIndicatorStyle } from '../shared/types';
import {
  getSelectionRangeForHost,
  isContentEditableElement,
  resolveContentEditableDomRange,
} from './editor-adapter';
import {
  getGoogleDocsCaretRect,
  getGoogleDocsRangeRect,
  getGoogleDocsTopDocument,
  isGoogleDocsInputElement,
} from './google-docs-adapter';

export type CaretIndicatorPhase = 'hidden' | 'pulse' | 'dot' | 'caret-tinted';

export interface CaretIndicatorOptions {
  /** Duration in ms before the initial pill transitions to dot / fades out (default 1100ms). */
  pulseDurationMs?: number;
  /** Accent color used for the active 4.5px dot and `caret-color` tinting. */
  accentColor?: string;
}

export interface CaretIndicatorState {
  phase: CaretIndicatorPhase;
  mode: ActivationMode | null;
  style: CaretIndicatorStyle;
  ghostText: string;
}

const MIRROR_STYLE_PROPS = [
  'direction',
  'boxSizing',
  'width',
  'height',
  'overflowX',
  'overflowY',
  'borderTopWidth',
  'borderRightWidth',
  'borderBottomWidth',
  'borderLeftWidth',
  'borderTopStyle',
  'borderRightStyle',
  'borderBottomStyle',
  'borderLeftStyle',
  'paddingTop',
  'paddingRight',
  'paddingBottom',
  'paddingLeft',
  'fontStyle',
  'fontVariant',
  'fontWeight',
  'fontStretch',
  'fontSize',
  'fontSizeAdjust',
  'lineHeight',
  'fontFamily',
  'textAlign',
  'textTransform',
  'textIndent',
  'textDecoration',
  'letterSpacing',
  'wordSpacing',
  'tabSize',
  'MozTabSize',
] as const;

type PopoverHostElement = HTMLDivElement & {
  popover?: string;
  showPopover?: () => void;
  hidePopover?: () => void;
};

function makeDOMRect(x: number, y: number, width: number, height: number): DOMRect {
  if (typeof DOMRect === 'function') {
    return new DOMRect(x, y, width, height);
  }
  return {
    x,
    y,
    width,
    height,
    top: y,
    left: x,
    right: x + width,
    bottom: y + height,
    toJSON() {
      return { x, y, width, height, top: y, left: x, right: x + width, bottom: y + height };
    },
  } as DOMRect;
}

function getLineHeightFallback(cs: CSSStyleDeclaration | null): number {
  if (!cs) {
    return 18;
  }
  const parsedLineHeight = parseFloat(cs.lineHeight);
  if (Number.isFinite(parsedLineHeight) && parsedLineHeight > 0) {
    return parsedLineHeight;
  }
  const fontSize = parseFloat(cs.fontSize);
  if (Number.isFinite(fontSize) && fontSize > 0) {
    return Math.round(fontSize * 1.25);
  }
  return 18;
}

function getElementPaddedRect(el: Element): DOMRect {
  const doc = el.ownerDocument;
  const win = doc?.defaultView;
  const rect = el.getBoundingClientRect();
  const cs = win?.getComputedStyle?.(el) ?? null;
  const padLeft = cs ? parseFloat(cs.paddingLeft) || 0 : 0;
  const padTop = cs ? parseFloat(cs.paddingTop) || 0 : 0;
  const borderLeft = cs ? parseFloat(cs.borderLeftWidth) || 0 : 0;
  const borderTop = cs ? parseFloat(cs.borderTopWidth) || 0 : 0;
  const height = getLineHeightFallback(cs);
  return makeDOMRect(
    rect.left + borderLeft + padLeft,
    rect.top + borderTop + padTop,
    0,
    height
  );
}

/**
 * Dual-path caret coordinate locator returning viewport coordinates (`DOMRect`)
 * for `<input>`, `<textarea>`, and `contenteditable` editors.
 */
export function getCaretClientRect(el: Element): DOMRect | null {
  if (!el || !el.ownerDocument) {
    return null;
  }

  if (isGoogleDocsInputElement(el)) {
    return getGoogleDocsCaretRect(el);
  }

  const doc = el.ownerDocument;
  const win = doc.defaultView;
  const tag = el.tagName.toUpperCase();

  // Path 1: <input> and <textarea> via offscreen mirror div
  if (tag === 'INPUT' || tag === 'TEXTAREA') {
    const inputEl = el as HTMLInputElement | HTMLTextAreaElement;
    const cs = win?.getComputedStyle?.(inputEl) ?? null;
    const mirror = doc.createElement('div');
    mirror.setAttribute('aria-hidden', 'true');
    mirror.style.position = 'fixed';
    mirror.style.top = '-9999px';
    mirror.style.left = '-9999px';
    mirror.style.visibility = 'hidden';
    mirror.style.pointerEvents = 'none';
    mirror.style.margin = '0';

    if (cs) {
      for (const prop of MIRROR_STYLE_PROPS) {
        try {
          (mirror.style as unknown as Record<string, string>)[prop] =
            (cs as unknown as Record<string, string>)[prop] ?? '';
        } catch {
          // Ignore unsupported vendor properties
        }
      }
    }

    if (tag === 'INPUT') {
      mirror.style.whiteSpace = 'pre';
      mirror.style.wordWrap = 'normal';
      mirror.style.overflowWrap = 'normal';
    } else {
      mirror.style.whiteSpace = 'pre-wrap';
      mirror.style.wordWrap = 'break-word';
      mirror.style.overflowWrap = 'break-word';
      if (inputEl.scrollHeight > inputEl.clientHeight) {
        mirror.style.overflowY = 'scroll';
      }
    }

    const value = inputEl.value ?? '';
    const caretOffset =
      typeof inputEl.selectionStart === 'number'
        ? Math.max(0, Math.min(inputEl.selectionStart, value.length))
        : value.length;

    mirror.textContent = value.slice(0, caretOffset);
    const marker = doc.createElement('span');
    marker.textContent = '\u200b';
    mirror.appendChild(marker);

    const mountTarget = doc.body ?? doc.documentElement;
    if (!mountTarget) {
      return getElementPaddedRect(el);
    }

    mountTarget.appendChild(mirror);
    try {
      const elRect = inputEl.getBoundingClientRect();
      const mirrorRect = mirror.getBoundingClientRect();
      const markerRect = marker.getBoundingClientRect();

      const relX = markerRect.left - mirrorRect.left;
      const relY = markerRect.top - mirrorRect.top;

      const rawLeft = elRect.left + relX - (inputEl.scrollLeft || 0);
      const rawTop = elRect.top + relY - (inputEl.scrollTop || 0);
      const height =
        markerRect.height > 0 ? markerRect.height : getLineHeightFallback(cs);

      const left =
        elRect.width > 0
          ? Math.max(elRect.left, Math.min(rawLeft, elRect.right))
          : rawLeft;
      const top =
        elRect.height > 0
          ? Math.max(
              elRect.top,
              Math.min(rawTop, Math.max(elRect.top, elRect.bottom - Math.min(height, elRect.height)))
            )
          : rawTop;

      return makeDOMRect(left, top, 0, height);
    } finally {
      mirror.remove();
    }
  }

  // Path 2: contenteditable via Selection / collapsed Range + empty-paragraph fallback
  const htmlEl = el as HTMLElement;
  if (!isContentEditableElement(htmlEl)) {
    return null;
  }

  const selInfo = getSelectionRangeForHost(htmlEl);
  if (selInfo) {
    const { range, isCollapsed, focusNode, focusOffset } = selInfo;
    const collapsed = range.cloneRange();
    if (
      !isCollapsed &&
      focusNode &&
      (focusNode === el || el.contains(focusNode))
    ) {
      collapsed.setStart(focusNode, focusOffset);
      collapsed.collapse(true);
    } else {
      collapsed.collapse(false);
    }

    const clientRects = Array.from(collapsed.getClientRects?.() ?? []);
    const validCollapsedRect = clientRects.find((r) => r.height > 0);
    if (validCollapsedRect) {
      return makeDOMRect(
        validCollapsedRect.left,
        validCollapsedRect.top,
        validCollapsedRect.width,
        validCollapsedRect.height
      );
    }

    const rangeRect = collapsed.getBoundingClientRect?.();
    if (rangeRect && rangeRect.height > 0) {
      return makeDOMRect(
        rangeRect.left,
        rangeRect.top,
        rangeRect.width,
        rangeRect.height
      );
    }

    // Empty-paragraph / <br>-adjacent fallback (read-only, zero DOM mutation)
    if (collapsed.startContainer.nodeType === 1) {
      const container = collapsed.startContainer as Element;
      const padded = getElementPaddedRect(container);
      const offset = collapsed.startOffset;
      const childAt = container.childNodes[offset] ?? null;
      if (
        childAt &&
        childAt.nodeType === 1 &&
        (childAt as Element).tagName.toUpperCase() === 'BR'
      ) {
        const brRect = (childAt as Element).getBoundingClientRect?.();
        if (brRect && brRect.height > 0) {
          return makeDOMRect(brRect.left, brRect.top, 0, brRect.height);
        }
      }
      const prevChild = offset > 0 ? container.childNodes[offset - 1] ?? null : null;
      if (
        prevChild &&
        prevChild.nodeType === 1 &&
        (prevChild as Element).tagName.toUpperCase() === 'BR'
      ) {
        const prevBrRect = (prevChild as Element).getBoundingClientRect?.();
        if (prevBrRect && prevBrRect.height > 0) {
          return makeDOMRect(
            padded.left,
            prevBrRect.bottom,
            0,
            prevBrRect.height || padded.height
          );
        }
      }
      return padded;
    }

    const containerEl = collapsed.startContainer.parentElement;
    if (containerEl) {
      const padded = getElementPaddedRect(containerEl);
      const prevSib = collapsed.startContainer.previousSibling;
      if (
        prevSib &&
        prevSib.nodeType === 1 &&
        (prevSib as Element).tagName.toUpperCase() === 'BR'
      ) {
        const prevBrRect = (prevSib as Element).getBoundingClientRect?.();
        if (prevBrRect && prevBrRect.height > 0) {
          return makeDOMRect(
            padded.left,
            prevBrRect.bottom,
            0,
            prevBrRect.height || padded.height
          );
        }
      }
      return padded;
    }
  }

  return getElementPaddedRect(el);
}

/**
 * Compute the exact screen `DOMRect` of the UTF-16 range `[startOffset, endOffset)` inside
 * an `<input>`, `<textarea>`, or `contenteditable` active block so the Slot-Machine drum
 * can overlay pixel-for-pixel directly on top of the character/word being adjusted.
 */
export function getRangeClientRect(
  el: Element | null,
  startOffset: number,
  endOffset: number,
  targetBlock?: HTMLElement | null
): DOMRect | null {
  if (!el || !el.ownerDocument) {
    return null;
  }
  if (isGoogleDocsInputElement(el)) {
    return getGoogleDocsRangeRect(el, startOffset, endOffset);
  }
  const doc = el.ownerDocument;
  const win = doc.defaultView;
  const tag = el.tagName.toUpperCase();

  // Path 1: <input> and <textarea> via offscreen mirror span around [startOffset, endOffset)
  if (tag === 'INPUT' || tag === 'TEXTAREA') {
    const inputEl = el as HTMLInputElement | HTMLTextAreaElement;
    const value = inputEl.value ?? '';
    const s = Math.max(0, Math.min(startOffset, value.length));
    const e = Math.max(s, Math.min(endOffset, value.length));
    if (e <= s) {
      return getCaretClientRect(el);
    }

    const cs = win?.getComputedStyle?.(inputEl) ?? null;
    const mirror = doc.createElement('div');
    mirror.setAttribute('aria-hidden', 'true');
    mirror.style.position = 'fixed';
    mirror.style.top = '-9999px';
    mirror.style.left = '-9999px';
    mirror.style.visibility = 'hidden';
    mirror.style.pointerEvents = 'none';
    mirror.style.margin = '0';

    if (cs) {
      for (const prop of MIRROR_STYLE_PROPS) {
        try {
          (mirror.style as unknown as Record<string, string>)[prop] =
            (cs as unknown as Record<string, string>)[prop] ?? '';
        } catch {
          // Ignore unsupported vendor properties
        }
      }
    }

    if (tag === 'INPUT') {
      mirror.style.whiteSpace = 'pre';
      mirror.style.wordWrap = 'normal';
      mirror.style.overflowWrap = 'normal';
    } else {
      mirror.style.whiteSpace = 'pre-wrap';
      mirror.style.wordWrap = 'break-word';
      mirror.style.overflowWrap = 'break-word';
      if (inputEl.scrollHeight > inputEl.clientHeight) {
        mirror.style.overflowY = 'scroll';
      }
    }

    mirror.textContent = value.slice(0, s);
    const targetSpan = doc.createElement('span');
    targetSpan.textContent = value.slice(s, e);
    mirror.appendChild(targetSpan);
    if (e < value.length) {
      mirror.appendChild(doc.createTextNode(value.slice(e)));
    }

    const mountTarget = doc.body ?? doc.documentElement;
    if (!mountTarget) {
      return getCaretClientRect(el);
    }
    mountTarget.appendChild(mirror);
    try {
      const elRect = inputEl.getBoundingClientRect();
      const mirrorRect = mirror.getBoundingClientRect();
      const spanRect = targetSpan.getBoundingClientRect();
      const relX = spanRect.left - mirrorRect.left;
      const relY = spanRect.top - mirrorRect.top;
      const left = elRect.left + relX - (inputEl.scrollLeft || 0);
      const top = elRect.top + relY - (inputEl.scrollTop || 0);
      const height =
        spanRect.height > 0 ? spanRect.height : getLineHeightFallback(cs);
      const width = spanRect.width > 0 ? spanRect.width : Math.max(14, (e - s) * 14);
      return makeDOMRect(left, top, width, height);
    } finally {
      mirror.remove();
    }
  }

  // Path 2: contenteditable active block Range measurement (shares <br>-aware offset mapping)
  const htmlEl = el as HTMLElement;
  if (!isContentEditableElement(htmlEl)) {
    return getCaretClientRect(el);
  }

  const range = resolveContentEditableDomRange(
    htmlEl,
    startOffset,
    endOffset,
    targetBlock
  );
  if (range) {
    try {
      const rects = Array.from(range.getClientRects?.() ?? []);
      const r =
        rects.find((item) => item.width > 0 && item.height > 0) ??
        rects.find((item) => item.height > 0) ??
        range.getBoundingClientRect?.();
      if (r && r.height > 0) {
        return makeDOMRect(r.left, r.top, r.width, r.height);
      }
    } catch {
      // Fall through to caret rect
    }
  }

  return getCaretClientRect(el);
}

/**
 * Caret-following 3-beat breathing micro-indicator + odd-keystroke ghost tail.
 * Mounted inside a closed Shadow DOM `<div popover="manual">` in Chromium `#top-layer`
 * (gracefully falling back to `position: fixed; z-index: 2147483647`).
 */
export class CaretIndicator {
  private readonly pulseDurationMs: number;
  private readonly accentColor: string;

  private host: PopoverHostElement | null = null;
  private shadow: ShadowRoot | null = null;
  private pillEl: HTMLDivElement | null = null;
  private dotEl: HTMLDivElement | null = null;
  private ghostEl: HTMLSpanElement | null = null;

  private pulseTimer: ReturnType<typeof setTimeout> | null = null;
  private targetEl: Element | null = null;
  private phase: CaretIndicatorPhase = 'hidden';
  private mode: ActivationMode | null = null;
  private style: CaretIndicatorStyle = 'pill-dot';
  private ghostText = '';
  private popoverOpen = false;

  private tintedTarget: {
    el: HTMLElement;
    prevValue: string;
    prevPriority: string;
  } | null = null;

  constructor(options: CaretIndicatorOptions = {}) {
    this.pulseDurationMs = options.pulseDurationMs ?? 1100;
    this.accentColor = options.accentColor ?? '#6366f1';
  }

  getState(): CaretIndicatorState {
    return {
      phase: this.phase,
      mode: this.mode,
      style: this.style,
      ghostText: this.ghostText,
    };
  }

  getHostElement(): HTMLDivElement | null {
    return this.host;
  }

  getGhostElement(): HTMLSpanElement | null {
    return this.ghostEl;
  }

  private ensureMounted(doc: Document): void {
    if (this.host && this.host.isConnected) {
      return;
    }
    this.popoverOpen = false;

    const host = doc.createElement('div') as PopoverHostElement;
    host.setAttribute('data-voidinput-ui', 'caret-indicator');
    host.setAttribute('aria-hidden', 'true');
    try {
      host.setAttribute('popover', 'manual');
    } catch {
      // Ignore if popover attribute isn't accepted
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
      .vi-pill {
        position: fixed;
        top: 0;
        left: 0;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 3px;
        padding: 3px 7px;
        border-radius: 999px;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
        font-size: 11px;
        font-weight: 600;
        line-height: 1.1;
        letter-spacing: 0.01em;
        white-space: nowrap;
        pointer-events: none;
        user-select: none;
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.16);
        opacity: 0;
        transform: translate3d(0, 3px, 0) scale(0.92);
        transition: opacity 180ms ease, transform 180ms ease;
      }
      .vi-pill[data-visible="true"] {
        opacity: 1;
        transform: translate3d(0, 0, 0) scale(1);
      }
      .vi-pill[data-mode="active"] {
        background: rgba(24, 24, 27, 0.88);
        color: #f4f4f5;
        border: 1px solid rgba(129, 140, 248, 0.5);
      }
      .vi-pill[data-mode="inactive"] {
        background: rgba(39, 39, 42, 0.8);
        color: #a1a1aa;
        border: 1px solid rgba(161, 161, 170, 0.32);
      }
      .vi-pill[data-mode="bypassed"] {
        background: rgba(39, 39, 42, 0.86);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.36);
      }
      .vi-dot {
        position: fixed;
        top: 0;
        left: 0;
        width: 4.5px;
        height: 4.5px;
        border-radius: 999px;
        background: ${this.accentColor};
        opacity: 0;
        pointer-events: none;
        user-select: none;
        transition: opacity 220ms ease;
      }
      .vi-dot[data-visible="true"] {
        opacity: 0.72;
      }
      .vi-ghost {
        position: fixed;
        top: 0;
        left: 0;
        display: inline-block;
        padding: 0;
        margin: 0;
        border: none;
        border-radius: 0;
        background: transparent;
        box-shadow: none;
        color: currentColor;
        opacity: 0;
        pointer-events: none;
        user-select: none;
        white-space: pre;
        font-family: inherit;
        font-size: inherit;
        font-weight: inherit;
        line-height: inherit;
        letter-spacing: inherit;
        transition: opacity 60ms ease;
      }
      .vi-ghost[data-visible="true"] {
        opacity: 0.62;
      }
    `;

    const pillEl = doc.createElement('div');
    pillEl.className = 'vi-pill';
    pillEl.setAttribute('data-visible', 'false');

    const dotEl = doc.createElement('div');
    dotEl.className = 'vi-dot';
    dotEl.setAttribute('data-visible', 'false');

    const ghostEl = doc.createElement('span');
    ghostEl.className = 'vi-ghost';
    ghostEl.setAttribute('data-visible', 'false');

    shadow.appendChild(styleEl);
    shadow.appendChild(pillEl);
    shadow.appendChild(dotEl);
    shadow.appendChild(ghostEl);

    const mountPoint = doc.documentElement ?? doc.body;
    mountPoint?.appendChild(host);

    this.host = host;
    this.shadow = shadow;
    this.pillEl = pillEl;
    this.dotEl = dotEl;
    this.ghostEl = ghostEl;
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

  private closeTopLayerIfIdle(): void {
    if (
      this.phase !== 'hidden' ||
      this.ghostText !== '' ||
      !this.host ||
      typeof this.host.hidePopover !== 'function'
    ) {
      return;
    }
    if (!this.isPopoverCurrentlyOpen()) {
      return;
    }
    try {
      this.host.hidePopover();
    } catch {
      // Ignore if already closed or unsupported
    }
    this.popoverOpen = false;
  }

  private clearPulseTimer(): void {
    if (this.pulseTimer !== null) {
      clearTimeout(this.pulseTimer);
      this.pulseTimer = null;
    }
  }

  private restoreCaretColor(): void {
    if (!this.tintedTarget) {
      return;
    }
    const { el, prevValue, prevPriority } = this.tintedTarget;
    if (prevValue) {
      el.style.setProperty('caret-color', prevValue, prevPriority);
    } else {
      el.style.removeProperty('caret-color');
    }
    this.tintedTarget = null;
  }

  private applyCaretColorTint(el: Element): void {
    const htmlEl = el as HTMLElement;
    if (!htmlEl.style) {
      return;
    }
    if (this.tintedTarget && this.tintedTarget.el === htmlEl) {
      htmlEl.style.setProperty('caret-color', this.accentColor, 'important');
      return;
    }
    this.restoreCaretColor();
    this.tintedTarget = {
      el: htmlEl,
      prevValue: htmlEl.style.getPropertyValue('caret-color'),
      prevPriority: htmlEl.style.getPropertyPriority('caret-color'),
    };
    htmlEl.style.setProperty('caret-color', this.accentColor, 'important');
  }

  private getOverlayDocument(el: Element): Document | null {
    return isGoogleDocsInputElement(el)
      ? getGoogleDocsTopDocument(el) ?? el.ownerDocument
      : el.ownerDocument;
  }

  private positionIndicators(el: Element): void {
    const rect = getCaretClientRect(el);
    if (!rect) {
      return;
    }

    const isGdocs = isGoogleDocsInputElement(el);
    const overlayDoc = this.getOverlayDocument(el);
    const win = overlayDoc?.defaultView;
    const vw = win?.innerWidth || 1024;
    const vh = win?.innerHeight || 768;

    if (this.pillEl) {
      const pillWidth = this.pillEl.offsetWidth || 32;
      const pillHeight = this.pillEl.offsetHeight || 20;
      const preferAbove = rect.top > pillHeight + 10;
      const rawTop = preferAbove ? rect.top - pillHeight - 6 : rect.bottom + 6;
      const clampedTop = Math.max(4, Math.min(rawTop, Math.max(4, vh - pillHeight - 4)));
      const clampedLeft = Math.max(
        4,
        Math.min(rect.left - 4, Math.max(4, vw - pillWidth - 4))
      );
      this.pillEl.style.top = `${Math.round(clampedTop)}px`;
      this.pillEl.style.left = `${Math.round(clampedLeft)}px`;
    }

    if (this.dotEl) {
      const dotLeft = Math.max(2, Math.min(rect.left - 2.25, vw - 8));
      const dotTop = Math.max(2, Math.min(rect.bottom + 2, vh - 8));
      this.dotEl.style.left = `${dotLeft.toFixed(1)}px`;
      this.dotEl.style.top = `${dotTop.toFixed(1)}px`;
    }

    if (this.ghostEl && this.ghostText) {
      if (isGdocs) {
        this.ghostEl.style.fontFamily =
          '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
        this.ghostEl.style.fontSize = `${Math.max(12, Math.min(24, Math.round(rect.height * 0.78)))}px`;
        this.ghostEl.style.fontWeight = '400';
        this.ghostEl.style.lineHeight = '1.2';
        this.ghostEl.style.letterSpacing = 'normal';
        this.ghostEl.style.color = '#1f2328';
      } else {
        let styleTarget: Element = el;
        const tag = el.tagName.toUpperCase();
        if (tag !== 'INPUT' && tag !== 'TEXTAREA' && isContentEditableElement(el as HTMLElement)) {
          const selInfo = getSelectionRangeForHost(el as HTMLElement);
          const anchorNode = selInfo?.anchorNode ?? selInfo?.range.startContainer ?? null;
          const anchorEl =
            anchorNode && anchorNode.nodeType === 1
              ? (anchorNode as Element)
              : anchorNode?.parentElement ?? null;
          if (anchorEl && el.contains(anchorEl)) {
            styleTarget = anchorEl;
          }
        }
        const cs = win?.getComputedStyle?.(styleTarget);
        const fallbackCs = styleTarget !== el ? win?.getComputedStyle?.(el) : null;
        if (cs || fallbackCs) {
          this.ghostEl.style.fontFamily =
            cs?.fontFamily || fallbackCs?.fontFamily || 'inherit';
          this.ghostEl.style.fontSize =
            cs?.fontSize || fallbackCs?.fontSize || '14px';
          this.ghostEl.style.fontWeight =
            cs?.fontWeight || fallbackCs?.fontWeight || '400';
          this.ghostEl.style.lineHeight =
            cs?.lineHeight || fallbackCs?.lineHeight || '1.2';
          this.ghostEl.style.letterSpacing =
            cs?.letterSpacing || fallbackCs?.letterSpacing || 'normal';
          this.ghostEl.style.color =
            cs?.color || fallbackCs?.color || 'inherit';
        }
      }
      const ghostLeft = Math.max(2, Math.min(rect.left + 1, vw - 24));
      const ghostHeight = this.ghostEl.getBoundingClientRect?.().height || rect.height;
      const ghostTop = Math.max(
        2,
        Math.min(rect.top + (rect.height - ghostHeight) / 2, vh - Math.max(24, ghostHeight))
      );
      this.ghostEl.style.left = `${Math.round(ghostLeft)}px`;
      this.ghostEl.style.top = `${ghostTop.toFixed(1)}px`;
    }
  }

  /**
   * Beat 1 -> Beat 2 transition:
   * Shows ultra-compact pill (`忘` / `EN` / `🔒 EN`) near caret for ~1100ms,
   * then either fades out completely (`inactive` / `bypassed` / `pill-only`)
   * or transitions into a subtle 4.5px dot (or tinted `caret-color`).
   */
  showPulse(
    el: Element,
    mode: ActivationMode,
    style: CaretIndicatorStyle = 'pill-dot'
  ): void {
    const doc = this.getOverlayDocument(el);
    if (!doc) {
      return;
    }

    this.clearPulseTimer();
    if (this.targetEl && this.targetEl !== el) {
      this.restoreCaretColor();
    }

    this.ensureMounted(doc);
    this.openTopLayer();

    this.targetEl = el;
    this.mode = mode;
    this.style = style;
    this.phase = 'pulse';

    if (mode !== 'active' || style !== 'pill-caret-color') {
      this.restoreCaretColor();
    }

    if (this.pillEl) {
      this.pillEl.textContent =
        mode === 'active' ? '忘' : mode === 'bypassed' ? '🔒 EN' : 'EN';
      this.pillEl.setAttribute('data-mode', mode);
      this.pillEl.setAttribute('data-visible', 'true');
    }

    if (this.dotEl) {
      this.dotEl.setAttribute('data-visible', 'false');
    }

    this.positionIndicators(el);

    this.pulseTimer = setTimeout(() => {
      this.pulseTimer = null;
      if (!this.targetEl) {
        return;
      }

      this.pillEl?.setAttribute('data-visible', 'false');

      if (this.mode === 'active') {
        if (this.style === 'pill-dot') {
          this.phase = 'dot';
          this.dotEl?.setAttribute('data-visible', 'true');
          this.positionIndicators(this.targetEl);
        } else if (this.style === 'pill-caret-color') {
          this.phase = 'caret-tinted';
          this.dotEl?.setAttribute('data-visible', 'false');
          this.applyCaretColorTint(this.targetEl);
        } else {
          this.phase = 'hidden';
          this.dotEl?.setAttribute('data-visible', 'false');
          this.closeTopLayerIfIdle();
        }
      } else {
        this.phase = 'hidden';
        this.dotEl?.setAttribute('data-visible', 'false');
        this.restoreCaretColor();
        this.closeTopLayerIfIdle();
      }
    }, this.pulseDurationMs);
  }

  updatePosition(el: Element): void {
    this.targetEl = el;
    if (this.phase === 'hidden' && !this.ghostText) {
      return;
    }
    this.positionIndicators(el);
  }

  /**
   * Render a tiny translucent odd-keystroke ghost tail right at the caret
   * in the closed shadow top layer (zero DOM mutation in the target editor).
   */
  showGhostKey(el: Element, ch: string): void {
    if (!ch) {
      this.hideGhostKey();
      return;
    }
    const doc = this.getOverlayDocument(el);
    if (!doc) {
      return;
    }

    this.ensureMounted(doc);
    this.openTopLayer();
    this.targetEl = el;
    this.ghostText = ch;

    if (this.ghostEl) {
      this.ghostEl.textContent = ch;
      this.ghostEl.setAttribute('data-visible', 'true');
    }
    this.positionIndicators(el);
  }

  hideGhostKey(): void {
    this.ghostText = '';
    if (this.ghostEl) {
      this.ghostEl.textContent = '';
      this.ghostEl.setAttribute('data-visible', 'false');
    }
    this.closeTopLayerIfIdle();
  }

  hide(): void {
    this.clearPulseTimer();
    this.phase = 'hidden';
    this.targetEl = null;
    this.ghostText = '';

    this.pillEl?.setAttribute('data-visible', 'false');
    this.dotEl?.setAttribute('data-visible', 'false');
    if (this.ghostEl) {
      this.ghostEl.textContent = '';
      this.ghostEl.setAttribute('data-visible', 'false');
    }

    this.restoreCaretColor();
    this.closeTopLayerIfIdle();
  }

  destroy(): void {
    this.hide();
    this.host?.remove();
    this.host = null;
    this.shadow = null;
    this.pillEl = null;
    this.dotEl = null;
    this.ghostEl = null;
  }
}

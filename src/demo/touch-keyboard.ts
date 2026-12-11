import { EditorAdapter, isContentEditableElement, resolveContentEditableDomRange } from '../content/editor-adapter';
import {
  SHUANGPIN_SCHEMES,
  getShuangpinAdapter,
  type ShuangpinSchemeId,
} from '../core/shuangpin';
import type { ActivationMode } from '../shared/types';

/**
 * Verified Xiaohe Shuangpin (小鹤双拼) key hints matching `src/core/xiaohe.ts`.
 */
export const XIAOHE_KEY_HINTS: Record<string, string> = {
  ...SHUANGPIN_SCHEMES.xiaohe.keyHints,
};

const ALPHA_ROWS: ReadonlyArray<ReadonlyArray<string>> = [
  ['q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p'],
  ['a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l'],
  ['z', 'x', 'c', 'v', 'b', 'n', 'm'],
];

const SYMBOL_ROWS: ReadonlyArray<ReadonlyArray<string>> = [
  ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0'],
  ['，', '。', '？', '！', '；', '：', '、', '(', ')'],
  ['"', "'", '“', '”', '-', '_', '.', '/'],
];

const PUNCT_CODE_MAP: Record<string, string> = {
  ',': 'Comma',
  '.': 'Period',
  '/': 'Slash',
  ';': 'Semicolon',
  "'": 'Quote',
  '-': 'Minus',
  _: 'Minus',
  '(': 'Digit9',
  ')': 'Digit0',
  '"': 'Quote',
  '\\': 'Backslash',
};

function keyToCode(key: string): string {
  if (/^[a-zA-Z]$/.test(key)) return `Key${key.toUpperCase()}`;
  if (/^[0-9]$/.test(key)) return `Digit${key}`;
  if (key === ' ') return 'Space';
  if (key === 'Backspace' || key === 'Enter' || key === 'ArrowLeft' || key === 'ArrowRight') {
    return key;
  }
  if (key === 'Shift') return 'ShiftLeft';
  return PUNCT_CODE_MAP[key] ?? '';
}

function isInputOrTextarea(el: HTMLElement): el is HTMLInputElement | HTMLTextAreaElement {
  const tag = el.tagName.toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA';
}

function prevCodePointOffset(text: string, offset: number): number {
  if (offset <= 0) return 0;
  if (offset >= 2) {
    const low = text.charCodeAt(offset - 1);
    const high = text.charCodeAt(offset - 2);
    if (low >= 0xdc00 && low <= 0xdfff && high >= 0xd800 && high <= 0xdbff) {
      return offset - 2;
    }
  }
  return offset - 1;
}

function moveCaretHorizontal(el: HTMLElement, delta: -1 | 1): void {
  const doc = el.ownerDocument;
  if (!doc) return;

  if (isInputOrTextarea(el)) {
    const value = el.value ?? '';
    const cur =
      delta < 0
        ? el.selectionStart ?? value.length
        : el.selectionEnd ?? value.length;
    const next = Math.max(0, Math.min(value.length, cur + delta));
    el.setSelectionRange?.(next, next);
    doc.dispatchEvent(new Event('selectionchange'));
    return;
  }

  if (!isContentEditableElement(el)) return;
  const sel = doc.getSelection?.() ?? doc.defaultView?.getSelection?.() ?? null;
  if (!sel) return;

  const pos = EditorAdapter.getTextAndCaret(el);
  if (!pos) return;
  const nextOffset = Math.max(0, Math.min(pos.text.length, pos.caretOffset + delta));
  const block = EditorAdapter.getActiveBlock(el);
  if (nextOffset === 0 && block) {
    const r = doc.createRange();
    r.setStart(block, 0);
    r.collapse(true);
    sel.removeAllRanges();
    sel.addRange(r);
    doc.dispatchEvent(new Event('selectionchange'));
    return;
  }
  const range = resolveContentEditableDomRange(el, Math.max(0, nextOffset - 1), nextOffset, block);
  if (range) {
    range.collapse(false);
    sel.removeAllRanges();
    sel.addRange(range);
    doc.dispatchEvent(new Event('selectionchange'));
  }
}

export function applyNativeKeyFallback(target: HTMLElement, key: string): void {
  const doc = target.ownerDocument;
  if (!doc) return;

  if (key === 'ArrowLeft') {
    moveCaretHorizontal(target, -1);
    return;
  }
  if (key === 'ArrowRight') {
    moveCaretHorizontal(target, 1);
    return;
  }

  if (key === 'Backspace') {
    if (isInputOrTextarea(target)) {
      const value = target.value ?? '';
      const start = target.selectionStart ?? value.length;
      const end = target.selectionEnd ?? start;
      if (start !== end) {
        EditorAdapter.replaceRange(target, start, end, '', start);
      } else if (start > 0) {
        const prev = prevCodePointOffset(value, start);
        EditorAdapter.replaceRange(target, prev, start, '', prev);
      }
      return;
    }

    if (isContentEditableElement(target)) {
      const sel = doc.getSelection?.() ?? doc.defaultView?.getSelection?.() ?? null;
      if (sel && sel.rangeCount > 0 && !sel.isCollapsed) {
        sel.deleteFromDocument();
        target.dispatchEvent(new Event('input', { bubbles: true }));
        return;
      }
      const pos = EditorAdapter.getTextAndCaret(target);
      const block = EditorAdapter.getActiveBlock(target);
      if (pos && pos.caretOffset > 0) {
        const prev = prevCodePointOffset(pos.text, pos.caretOffset);
        EditorAdapter.replaceRange(target, prev, pos.caretOffset, '', prev, block);
      } else if (typeof doc.execCommand === 'function') {
        try {
          doc.execCommand('delete', false);
        } catch {
          // Ignore unsupported execCommand in stripped DOM envs
        }
      }
    }
    return;
  }

  if (key === 'Enter') {
    if (target.tagName.toUpperCase() === 'TEXTAREA') {
      const ta = target as HTMLTextAreaElement;
      const value = ta.value ?? '';
      const start = ta.selectionStart ?? value.length;
      const end = ta.selectionEnd ?? start;
      EditorAdapter.replaceRange(ta, start, end, '\n', start + 1);
    } else if (isContentEditableElement(target)) {
      let inserted = false;
      if (typeof doc.execCommand === 'function') {
        try {
          inserted = doc.execCommand('insertParagraph', false);
        } catch {
          inserted = false;
        }
      }
      if (!inserted) {
        const pos = EditorAdapter.getTextAndCaret(target);
        const block = EditorAdapter.getActiveBlock(target);
        if (pos) {
          EditorAdapter.replaceRange(
            target,
            pos.caretOffset,
            pos.caretOffset,
            '\n',
            pos.caretOffset + 1,
            block
          );
        }
      }
    }
    return;
  }

  if (key.length === 1) {
    if (isInputOrTextarea(target)) {
      const value = target.value ?? '';
      const start = target.selectionStart ?? value.length;
      const end = target.selectionEnd ?? start;
      EditorAdapter.replaceRange(target, start, end, key, start + key.length);
      return;
    }
    if (isContentEditableElement(target)) {
      const sel = doc.getSelection?.() ?? doc.defaultView?.getSelection?.() ?? null;
      if (sel && sel.rangeCount > 0 && !sel.isCollapsed) {
        sel.deleteFromDocument();
      }
      const pos = EditorAdapter.getTextAndCaret(target);
      const block = EditorAdapter.getActiveBlock(target);
      if (pos) {
        EditorAdapter.replaceRange(
          target,
          pos.caretOffset,
          pos.caretOffset,
          key,
          pos.caretOffset + key.length,
          block
        );
      }
    }
  }
}

export interface TouchKeyboardOptions {
  container: HTMLElement;
  /** Returns the target editable element (defaults to active editable or fallback). */
  getTarget?: () => HTMLElement | null;
  /** Called when the user taps the 中/EN mode button. */
  onToggleMode?: () => Promise<void> | void;
  /** Called when the user taps the collapse keyboard button. */
  onCollapse?: () => void;
  /** Called when the user toggles Xiaohe key hints. */
  onToggleHints?: (showHints: boolean) => void;
  /** Called after any key dispatch finishes (for telemetry UI refresh). */
  onAfterKey?: (key: string) => void;
  showHints?: boolean;
  initialMode?: ActivationMode;
  scheme?: ShuangpinSchemeId;
}

export class TouchKeyboard {
  private readonly container: HTMLElement;
  private readonly doc: Document;
  private readonly getTarget: () => HTMLElement | null;
  private readonly onToggleMode?: () => Promise<void> | void;
  private readonly onCollapse?: () => void;
  private readonly onToggleHints?: (showHints: boolean) => void;
  private readonly onAfterKey?: (key: string) => void;

  private rootEl: HTMLDivElement | null = null;
  private modeBtn: HTMLButtonElement | null = null;
  private hintsBtn: HTMLButtonElement | null = null;
  private shiftBtn: HTMLButtonElement | null = null;
  private rowsWrapEl: HTMLDivElement | null = null;

  private layout: 'alpha' | 'symbols' = 'alpha';
  private showHints: boolean;
  private shiftUpper: 'off' | 'once' | 'locked' = 'off';
  private mode: ActivationMode;
  private scheme: ShuangpinSchemeId;
  private visible = true;

  private repeatTimer: ReturnType<typeof setTimeout> | null = null;
  private repeatInterval: ReturnType<typeof setInterval> | null = null;
  private shiftHoldTimer: ReturnType<typeof setTimeout> | null = null;
  private shiftHeldTriggered = false;
  private letterKeyButtons = new Map<string, { btn: HTMLButtonElement; mainEl: HTMLSpanElement }>();

  constructor(options: TouchKeyboardOptions) {
    this.container = options.container;
    this.doc = options.container.ownerDocument;
    this.getTarget =
      options.getTarget ??
      (() => {
        const active = this.doc.activeElement;
        return EditorAdapter.isEditableElement(active) ? active : null;
      });
    this.onToggleMode = options.onToggleMode;
    this.onCollapse = options.onCollapse;
    this.onToggleHints = options.onToggleHints;
    this.onAfterKey = options.onAfterKey;
    this.showHints = options.showHints ?? true;
    this.mode = options.initialMode ?? 'active';
    this.scheme = options.scheme ? getShuangpinAdapter(options.scheme).id : 'xiaohe';

    this.render();
  }

  getScheme(): ShuangpinSchemeId {
    return this.scheme;
  }

  setScheme(scheme: ShuangpinSchemeId): void {
    const next = getShuangpinAdapter(scheme).id;
    if (this.scheme === next && this.rowsWrapEl) return;
    this.scheme = next;
    const spec = SHUANGPIN_SCHEMES[this.scheme];
    if (this.rootEl) {
      this.rootEl.setAttribute('aria-label', `${spec.name}触控键盘`);
    }
    if (this.hintsBtn) {
      this.hintsBtn.textContent = `显示${spec.shortName}助记`;
    }
    this.renderRows();
  }

  getRootElement(): HTMLDivElement | null {
    return this.rootEl;
  }

  getLayout(): 'alpha' | 'symbols' {
    return this.layout;
  }

  getShiftUpperState(): 'off' | 'once' | 'locked' {
    return this.shiftUpper;
  }

  setVisible(visible: boolean): void {
    this.visible = visible;
    if (this.rootEl) {
      this.rootEl.hidden = !visible;
    }
    if (!visible) {
      this.clearRepeatTimers();
      this.clearShiftHoldTimer();
    }
  }

  isVisible(): boolean {
    return this.visible;
  }

  setShowHints(show: boolean): void {
    this.showHints = show;
    if (this.rootEl) {
      this.rootEl.setAttribute('data-hints', show ? 'on' : 'off');
    }
    if (this.hintsBtn) {
      this.hintsBtn.setAttribute('aria-pressed', show ? 'true' : 'false');
    }
  }

  setMode(mode: ActivationMode): void {
    this.mode = mode;
    if (!this.modeBtn) return;
    this.modeBtn.setAttribute('data-mode', mode);
    if (mode === 'active') {
      this.modeBtn.textContent = '中/EN';
    } else if (mode === 'bypassed') {
      this.modeBtn.textContent = '🔒 EN';
    } else {
      this.modeBtn.textContent = 'EN';
    }
  }

  private clearRepeatTimers(): void {
    if (this.repeatTimer !== null) {
      clearTimeout(this.repeatTimer);
      this.repeatTimer = null;
    }
    if (this.repeatInterval !== null) {
      clearInterval(this.repeatInterval);
      this.repeatInterval = null;
    }
  }

  private clearShiftHoldTimer(): void {
    if (this.shiftHoldTimer !== null) {
      clearTimeout(this.shiftHoldTimer);
      this.shiftHoldTimer = null;
    }
  }

  private bindNonFocusingPress(
    el: HTMLElement,
    onPress: () => void,
    onRelease?: () => void
  ): void {
    let pressed = false;
    let suppressPointerDown = false;
    let suppressTouchStart = false;
    let suppressMouseDown = false;

    const startPress = (): void => {
      pressed = true;
      el.classList.add('is-pressed');
      onPress();
    };

    const handlePointerDown = (e: PointerEvent): void => {
      if (e.pointerType === 'mouse' && typeof e.button === 'number' && e.button !== 0) {
        return;
      }
      e.preventDefault();
      e.stopPropagation();
      if (suppressPointerDown) {
        suppressPointerDown = false;
        return;
      }
      if (e.pointerType === 'touch') {
        suppressTouchStart = true;
        suppressMouseDown = true;
      } else if (e.pointerType === 'mouse') {
        suppressMouseDown = true;
      } else {
        suppressTouchStart = true;
        suppressMouseDown = true;
      }
      startPress();
    };

    const handleTouchStart = (e: TouchEvent): void => {
      e.preventDefault();
      e.stopPropagation();
      if (suppressTouchStart) {
        suppressTouchStart = false;
        return;
      }
      suppressPointerDown = true;
      suppressMouseDown = true;
      startPress();
    };

    const handleMouseDown = (e: MouseEvent): void => {
      if (typeof e.button === 'number' && e.button !== 0) {
        return;
      }
      e.preventDefault();
      e.stopPropagation();
      if (suppressMouseDown) {
        suppressMouseDown = false;
        return;
      }
      suppressPointerDown = true;
      startPress();
    };

    const handleRelease = (): void => {
      el.classList.remove('is-pressed');
      suppressPointerDown = false;
      suppressTouchStart = false;
      suppressMouseDown = false;
      if (!pressed) {
        return;
      }
      pressed = false;
      onRelease?.();
    };

    el.addEventListener('pointerdown', handlePointerDown);
    el.addEventListener('touchstart', handleTouchStart, { passive: false });
    el.addEventListener('mousedown', handleMouseDown);
    el.addEventListener('pointerup', handleRelease);
    el.addEventListener('pointercancel', handleRelease);
    el.addEventListener('pointerleave', handleRelease);
    el.addEventListener('touchend', handleRelease);
    el.addEventListener('touchcancel', handleRelease);
    el.addEventListener('mouseup', handleRelease);
  }

  private ensureTargetFocused(): HTMLElement | null {
    const target = this.getTarget();
    if (!target) return null;
    if (this.doc.activeElement !== target && !target.contains(this.doc.activeElement)) {
      target.focus({ preventScroll: true });
    }
    return target;
  }

  dispatchKey(
    key: string,
    opts?: {
      code?: string;
      shiftKey?: boolean;
      repeat?: boolean;
    }
  ): void {
    const target = this.ensureTargetFocused();
    if (!target) return;

    const code = opts?.code ?? keyToCode(key);
    const shiftKey = Boolean(opts?.shiftKey);
    const downEv = new KeyboardEvent('keydown', {
      key,
      code,
      shiftKey,
      repeat: Boolean(opts?.repeat),
      bubbles: true,
      cancelable: true,
    });
    const notCanceled = target.dispatchEvent(downEv) && !downEv.defaultPrevented;
    if (notCanceled) {
      applyNativeKeyFallback(target, key);
    }
    target.dispatchEvent(
      new KeyboardEvent('keyup', {
        key,
        code,
        shiftKey,
        bubbles: true,
        cancelable: true,
      })
    );
    this.onAfterKey?.(key);
  }

  dispatchShiftTap(): void {
    const target = this.ensureTargetFocused();
    if (!target) return;

    const downEv = new KeyboardEvent('keydown', {
      key: 'Shift',
      code: 'ShiftLeft',
      shiftKey: true,
      bubbles: true,
      cancelable: true,
    });
    target.dispatchEvent(downEv);

    const upEv = new KeyboardEvent('keyup', {
      key: 'Shift',
      code: 'ShiftLeft',
      shiftKey: false,
      bubbles: true,
      cancelable: true,
    });
    target.dispatchEvent(upEv);
    this.onAfterKey?.('Shift');
  }

  private updateShiftUi(): void {
    if (this.shiftBtn) {
      this.shiftBtn.setAttribute('data-shift', this.shiftUpper);
      this.shiftBtn.textContent =
        this.shiftUpper === 'locked'
          ? '⇪ 大写锁定'
          : this.shiftUpper === 'once'
            ? '⇧ 大写'
            : '⇧';
    }
    const isUpper = this.shiftUpper !== 'off';
    for (const [lower, { mainEl }] of this.letterKeyButtons.entries()) {
      const isAlphaLetter = lower >= 'a' && lower <= 'z';
      mainEl.textContent = isUpper && isAlphaLetter ? lower.toUpperCase() : lower;
    }
  }

  private createKeyButton(
    className: string,
    label: string,
    attrs?: Record<string, string>
  ): HTMLButtonElement {
    const btn = this.doc.createElement('button');
    btn.type = 'button';
    btn.className = className;
    btn.tabIndex = -1;
    btn.textContent = label;
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        btn.setAttribute(k, v);
      }
    }
    return btn;
  }

  private renderRows(): void {
    if (!this.rowsWrapEl) return;
    this.clearRepeatTimers();
    this.clearShiftHoldTimer();
    this.rowsWrapEl.textContent = '';
    this.letterKeyButtons.clear();
    this.shiftBtn = null;
    this.modeBtn = null;

    if (this.layout === 'alpha') {
      const adapter = getShuangpinAdapter(this.scheme);
      // Row 1 & Row 2 (append `;` after `l` for Microsoft/Sogou/Ziguang schemes)
      for (let r = 0; r < 2; r++) {
        const rowEl = this.doc.createElement('div');
        const keys = r === 1 && adapter.usesSemicolon ? [...ALPHA_ROWS[1], ';'] : ALPHA_ROWS[r];
        rowEl.className =
          r === 1
            ? adapter.usesSemicolon
              ? 'vi-kbd-row vi-kbd-row-10'
              : 'vi-kbd-row vi-kbd-row-offset'
            : 'vi-kbd-row';
        for (const ch of keys) {
          rowEl.appendChild(this.buildAlphaKey(ch));
        }
        this.rowsWrapEl.appendChild(rowEl);
      }

      // Row 3: Shift + z..m + Backspace
      const row3 = this.doc.createElement('div');
      row3.className = 'vi-kbd-row';
      const shiftBtn = this.createKeyButton('vi-kbd-key vi-kbd-fn vi-kbd-shift', '⇧', {
        'data-key': 'Shift',
        'data-action': 'shift',
        'aria-label': 'Shift（轻按选词，长按切换大写）',
        title: '轻按打开候选词滚轮 · 长按切换大写字母',
      });
      this.shiftBtn = shiftBtn;
      this.bindNonFocusingPress(
        shiftBtn,
        () => {
          this.shiftHeldTriggered = false;
          this.clearShiftHoldTimer();
          this.shiftHoldTimer = setTimeout(() => {
            this.shiftHeldTriggered = true;
            this.shiftUpper =
              this.shiftUpper === 'off'
                ? 'once'
                : this.shiftUpper === 'once'
                  ? 'locked'
                  : 'off';
            this.updateShiftUi();
          }, 320);
        },
        () => {
          this.clearShiftHoldTimer();
          if (this.shiftHeldTriggered) {
            this.shiftHeldTriggered = false;
            return;
          }
          if (this.shiftUpper !== 'off') {
            this.shiftUpper = 'off';
            this.updateShiftUi();
            return;
          }
          if (this.mode === 'inactive') {
            this.shiftUpper = 'once';
            this.updateShiftUi();
            return;
          }
          this.dispatchShiftTap();
        }
      );
      row3.appendChild(shiftBtn);

      for (const ch of ALPHA_ROWS[2]) {
        row3.appendChild(this.buildAlphaKey(ch));
      }

      row3.appendChild(this.buildBackspaceKey());
      this.rowsWrapEl.appendChild(row3);
    } else {
      // Symbol / Number layout
      for (let r = 0; r < SYMBOL_ROWS.length; r++) {
        const rowEl = this.doc.createElement('div');
        rowEl.className = 'vi-kbd-row';
        for (const sym of SYMBOL_ROWS[r]) {
          const btn = this.createKeyButton('vi-kbd-key', sym, {
            'data-key': sym,
            'aria-label': sym,
          });
          this.bindNonFocusingPress(btn, () => {
            this.dispatchKey(sym);
          });
          rowEl.appendChild(btn);
        }
        if (r === 2) {
          rowEl.appendChild(this.buildBackspaceKey());
        }
        this.rowsWrapEl.appendChild(rowEl);
      }
    }

    // Row 4: 123/标点 | 中/EN | 空格 | 选词 (Shift) | ↵ 换行
    const row4 = this.doc.createElement('div');
    row4.className = 'vi-kbd-row vi-kbd-row-bottom';

    const symToggleBtn = this.createKeyButton(
      'vi-kbd-key vi-kbd-fn vi-kbd-sym-toggle',
      this.layout === 'alpha' ? '123/标点' : 'ABC',
      {
        'data-action': 'toggle-symbols',
        'aria-label': '切换数字与标点键盘',
      }
    );
    this.bindNonFocusingPress(symToggleBtn, () => {
      this.layout = this.layout === 'alpha' ? 'symbols' : 'alpha';
      this.renderRows();
    });
    row4.appendChild(symToggleBtn);

    const modeBtn = this.createKeyButton('vi-kbd-key vi-kbd-fn vi-kbd-mode', '中/EN', {
      'data-action': 'toggle-mode',
      'aria-label': '切换中文混输 / 英文直通',
    });
    this.modeBtn = modeBtn;
    this.setMode(this.mode);
    this.bindNonFocusingPress(modeBtn, () => {
      void this.onToggleMode?.();
    });
    row4.appendChild(modeBtn);

    const spaceBtn = this.createKeyButton('vi-kbd-key vi-kbd-space', 'Space 空格', {
      'data-key': ' ',
      'aria-label': '空格',
    });
    this.bindNonFocusingPress(spaceBtn, () => {
      this.dispatchKey(' ', { code: 'Space' });
    });
    row4.appendChild(spaceBtn);

    const reselectBtn = this.createKeyButton(
      'vi-kbd-key vi-kbd-fn vi-kbd-reselect',
      '选词 (Shift)',
      {
        'data-action': 'reselect',
        'data-key': 'Shift',
        'aria-label': '弹出光标处候选词滚轮',
      }
    );
    this.bindNonFocusingPress(reselectBtn, () => {
      this.dispatchShiftTap();
    });
    row4.appendChild(reselectBtn);

    const enterBtn = this.createKeyButton('vi-kbd-key vi-kbd-enter', '↵ 换行', {
      'data-key': 'Enter',
      'aria-label': '换行或确认',
    });
    this.bindNonFocusingPress(enterBtn, () => {
      this.dispatchKey('Enter', { code: 'Enter' });
    });
    row4.appendChild(enterBtn);

    this.rowsWrapEl.appendChild(row4);
    this.updateShiftUi();
  }

  private buildAlphaKey(ch: string): HTMLButtonElement {
    const spec = SHUANGPIN_SCHEMES[this.scheme];
    const hint = spec.keyHints[ch] ?? '';
    const isAlphaLetter = ch >= 'a' && ch <= 'z';
    const btn = this.doc.createElement('button');
    btn.type = 'button';
    btn.className = 'vi-kbd-key vi-kbd-alpha';
    btn.tabIndex = -1;
    btn.setAttribute('data-key', ch);
    btn.setAttribute('aria-label', hint ? `${ch} ${spec.shortName} ${hint}` : ch);

    const mainSpan = this.doc.createElement('span');
    mainSpan.className = 'vi-kbd-main';
    mainSpan.textContent = isAlphaLetter && this.shiftUpper !== 'off' ? ch.toUpperCase() : ch;

    const hintSpan = this.doc.createElement('span');
    hintSpan.className = 'vi-kbd-hint';
    hintSpan.textContent = hint;

    btn.appendChild(mainSpan);
    btn.appendChild(hintSpan);

    this.letterKeyButtons.set(ch, { btn, mainEl: mainSpan });

    this.bindNonFocusingPress(btn, () => {
      const upper = isAlphaLetter && this.shiftUpper !== 'off';
      const sendKey = upper ? ch.toUpperCase() : ch;
      this.dispatchKey(sendKey, {
        code: isAlphaLetter ? `Key${ch.toUpperCase()}` : keyToCode(ch),
        shiftKey: upper,
      });
      if (isAlphaLetter && this.shiftUpper === 'once') {
        this.shiftUpper = 'off';
        this.updateShiftUi();
      }
    });

    return btn;
  }

  private buildBackspaceKey(): HTMLButtonElement {
    const bsBtn = this.createKeyButton('vi-kbd-key vi-kbd-fn vi-kbd-bs', '⌫', {
      'data-key': 'Backspace',
      'data-action': 'backspace',
      'aria-label': '退格删除',
    });
    this.bindNonFocusingPress(
      bsBtn,
      () => {
        this.clearRepeatTimers();
        this.dispatchKey('Backspace', { code: 'Backspace', repeat: false });
        this.repeatTimer = setTimeout(() => {
          this.repeatInterval = setInterval(() => {
            this.dispatchKey('Backspace', { code: 'Backspace', repeat: true });
          }, 70);
        }, 420);
      },
      () => {
        this.clearRepeatTimers();
      }
    );
    return bsBtn;
  }

  private render(): void {
    this.container.textContent = '';

    const spec = SHUANGPIN_SCHEMES[this.scheme];
    const root = this.doc.createElement('div');
    root.className = 'vi-kbd';
    root.setAttribute('data-voidinput-ui', 'touch-keyboard');
    root.setAttribute('data-hints', this.showHints ? 'on' : 'off');
    root.setAttribute('role', 'group');
    root.setAttribute('aria-label', `${spec.name}触控键盘`);

    // Compact utility bar above QWERTY rows: caret left/right + hints toggle + collapse
    const toolbar = this.doc.createElement('div');
    toolbar.className = 'vi-kbd-toolbar';

    const leftNavGroup = this.doc.createElement('div');
    leftNavGroup.className = 'vi-kbd-toolbar-group';

    const leftBtn = this.createKeyButton('vi-kbd-tool-btn', '◀ 左移', {
      'data-key': 'ArrowLeft',
      'aria-label': '光标左移',
    });
    this.bindNonFocusingPress(leftBtn, () => {
      this.dispatchKey('ArrowLeft', { code: 'ArrowLeft' });
    });

    const rightBtn = this.createKeyButton('vi-kbd-tool-btn', '右移 ▶', {
      'data-key': 'ArrowRight',
      'aria-label': '光标右移',
    });
    this.bindNonFocusingPress(rightBtn, () => {
      this.dispatchKey('ArrowRight', { code: 'ArrowRight' });
    });

    leftNavGroup.appendChild(leftBtn);
    leftNavGroup.appendChild(rightBtn);

    const rightToolGroup = this.doc.createElement('div');
    rightToolGroup.className = 'vi-kbd-toolbar-group';

    const hintsBtn = this.createKeyButton('vi-kbd-tool-btn', `显示${spec.shortName}助记`, {
      'data-action': 'toggle-hints',
      'aria-pressed': this.showHints ? 'true' : 'false',
    });
    this.hintsBtn = hintsBtn;
    this.bindNonFocusingPress(hintsBtn, () => {
      this.setShowHints(!this.showHints);
      this.onToggleHints?.(this.showHints);
    });

    const collapseBtn = this.createKeyButton('vi-kbd-tool-btn', '收起 ⌄', {
      'data-action': 'collapse-keyboard',
      'aria-label': '收起触控键盘',
    });
    this.bindNonFocusingPress(collapseBtn, () => {
      this.onCollapse?.();
    });

    rightToolGroup.appendChild(hintsBtn);
    rightToolGroup.appendChild(collapseBtn);

    toolbar.appendChild(leftNavGroup);
    toolbar.appendChild(rightToolGroup);

    const rowsWrap = this.doc.createElement('div');
    rowsWrap.className = 'vi-kbd-rows';

    root.appendChild(toolbar);
    root.appendChild(rowsWrap);
    this.container.appendChild(root);

    this.rootEl = root;
    this.rowsWrapEl = rowsWrap;
    this.renderRows();
  }

  destroy(): void {
    this.clearRepeatTimers();
    this.clearShiftHoldTimer();
    this.rootEl?.remove();
    this.rootEl = null;
    this.rowsWrapEl = null;
    this.letterKeyButtons.clear();
  }
}
